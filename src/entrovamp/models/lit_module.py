"""Lightning module for the per-site VAMPnet: :class:`PerSiteVAMPNetModule`, :class:`FeatureHeadModule`.

Loss: ``sum_e w_e * (-VAMP2_e)``, each element's atoms independent samples of one local Markov chain.
Joint training (``docs/joint_model.md``) adds ``lambda_ce`` times a cross-entropy on a partition of one
head's states into phase classes: per block on dict batches from :class:`~entrovamp.data.JointDataModule`
(``mean_b [-VAMP2_b + lambda_ce * CE_b]``), or pooled over mixed tuple batches (``loss.vamp2: pooled``).
"""

import warnings
from typing import Any, Dict, List, Optional

import torch
from lightning import LightningModule
from torch.nn import ModuleDict
from torchmetrics import MeanMetric

from .vampnet import PerSiteVAMPNet


def _vamp2_torch(p_t: torch.Tensor, p_tlag: torch.Tensor, eps: float) -> torch.Tensor:
    """Differentiable VAMP-2 score (with the trivial mode) of one (N, K) stream, in float64.

    ``sum sigma_i^2 + 1``, the eigenvalues of ``(C00+eps)^-1 C01 (C11+eps)^-1 C01^T`` clamped to [0, 1]:
    unclamped, a near-empty state inflates the score and the optimizer collapses states to win it.
    """
    # float64: with imbalanced populations the smallest eigenvalues are ~1e-15, below float32's resolution
    orig_dtype = p_t.dtype
    p_t = p_t.double()
    p_tlag = p_tlag.double()

    N, K = p_t.shape[0], p_t.shape[1]
    mu_t = p_t.mean(dim=0)
    mu_tlag = p_tlag.mean(dim=0)
    p_t_c = p_t - mu_t
    p_tlag_c = p_tlag - mu_tlag
    eye = eps * torch.eye(K, device=p_t.device, dtype=p_t.dtype)

    C_00 = (p_t_c.T @ p_t_c) / N + eye
    C_01 = (p_t_c.T @ p_tlag_c) / N
    C_11 = (p_tlag_c.T @ p_tlag_c) / N + eye

    A = torch.linalg.solve(C_00, C_01)
    B = torch.linalg.solve(C_11, C_01.T)
    ev = torch.linalg.eigvals(A @ B).real
    ev = torch.clamp(ev, min=0.0, max=1.0)
    score = ev.sum() + 1.0
    return score.to(orig_dtype)


def phase_class_ce(probs: torch.Tensor, class_states: torch.Tensor,
                   eps: float = 1e-8) -> torch.Tensor:
    """``-mean log sum_{k in class_states} p_k`` over the (M, K) per-atom rows ``probs``, floored at ``eps``.

    The clamp runs in ``probs``' dtype: in float16 (``precision: 16-true``) BOTH conventions' floors,
    1e-30 and 1e-8, round to 0 and an underflowed class mass gives CE = inf; a one-time warning says so.
    ``16-mixed`` is unaffected (autocast runs the softmax in float32).
    """
    if probs.is_floating_point() and eps < torch.finfo(probs.dtype).tiny \
            and probs.dtype not in _CE_EPS_WARNED:
        _CE_EPS_WARNED.add(probs.dtype)
        warnings.warn(
            f"phase CE floor eps={eps:g} is below the smallest normal {probs.dtype} "
            f"({torch.finfo(probs.dtype).tiny:g}); the clamp runs in that dtype, so the "
            f"floor is not what was asked for (below float16's smallest subnormal it is 0, and an underflowed "
            f"class mass gives CE = inf). Train in 32-bit or 16-mixed precision.",
            stacklevel=2)
    mass = probs.index_select(-1, class_states.to(probs.device)).sum(-1).clamp_min(eps)
    return -mass.log().mean()


#: dtypes :func:`phase_class_ce` has already warned about (once each, per process)
_CE_EPS_WARNED: set = set()


class PerSiteVAMPNetModule(LightningModule):
    """LightningModule for per-element VAMP-2 metastable state learning.

    ``loss`` keys: ``vamp2_eps`` (1e-6), ``loss_weights`` (default N_e, normalised), and for joint training
    ``lambda_ce`` (0), ``phase_partition`` (classes of ``ce_element``'s states, a disjoint cover),
    ``phase_by_block`` (identity), ``ce_endpoints`` ('both' or 't'), ``ce_eps`` (1e-8; a clamp, so below it
    the gradient is zero), ``vamp2`` ('per_block' or 'pooled'). A tuple batch is the single-supercell path
    (or the pooled one); a dict batch ``{block: sub_batch}`` the per-block joint path.
    """

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.save_hyperparameters(config)

        self.model = self._build_model(config)

        loss_config = config.get('loss', {})
        self.vamp2_eps = float(loss_config.get('vamp2_eps', 1e-6))

        n_per_e = self.model.n_atoms_per_element()
        user_weights = loss_config.get('loss_weights', None)
        weights: Dict[str, float] = {}
        for symbol in self.model.element_symbols:
            if user_weights is not None and symbol in user_weights:
                weights[symbol] = float(user_weights[symbol])
            else:
                weights[symbol] = float(n_per_e[symbol])
        # normalised: the loss magnitude does not depend on the system size
        total = sum(weights.values()) or 1.0
        self.loss_weights = {k: v / total for k, v in weights.items()}

        self.lag = config.get('lag', None)

        train_config = config.get('training', {})
        self.learning_rate = float(train_config.get('learning_rate', 1e-3))
        self.weight_decay = float(train_config.get('weight_decay', 0.0))
        self.lr_warmup_epochs = train_config.get('lr_warmup_epochs', 10)
        self.anneal_epochs = train_config.get('anneal_epochs', 190)
        self.eta_min = float(train_config.get('eta_min', 1e-6))

        self.train_metrics = ModuleDict({'loss': MeanMetric()})
        self.val_metrics = ModuleDict({'loss': MeanMetric()})

        # the joint extension: all of it off at lambda_ce = 0
        self.lambda_ce = float(loss_config.get('lambda_ce', 0.0))
        partition = loss_config.get('phase_partition')
        by_block = loss_config.get('phase_by_block')
        self.phase_partition: Optional[List[List[int]]] = None
        self.phase_by_block: List[int] = []
        symbols = list(self.model.element_symbols)
        ce_element = loss_config.get('ce_element')
        if ce_element is None and len(symbols) == 1:
            ce_element = symbols[0]
        self.ce_element = ce_element
        self.ce_endpoints = str(loss_config.get('ce_endpoints', 'both'))
        if self.ce_endpoints not in ('both', 't'):
            raise ValueError(
                f"loss.ce_endpoints must be 'both' or 't', got {self.ce_endpoints!r}")
        self.ce_eps = float(loss_config.get('ce_eps', 1e-8))
        if not self.ce_eps > 0.0:
            raise ValueError(f"loss.ce_eps must be > 0, got {self.ce_eps!r}")
        self.vamp2_mode = str(loss_config.get('vamp2', 'per_block'))
        if self.vamp2_mode not in ('per_block', 'pooled'):
            raise ValueError(
                f"loss.vamp2 must be 'per_block' or 'pooled', got {self.vamp2_mode!r}")
        if self.lambda_ce != 0.0 or partition is not None:
            if partition is None:
                raise ValueError("lambda_ce != 0 requires loss.phase_partition")
            if self.ce_element is None or self.ce_element not in symbols:
                raise ValueError(
                    f"ce_element {self.ce_element!r} must name a head; heads exist "
                    f"for {symbols}")
            k_ce = self.model.num_states_per_element[self.ce_element]
            classes = [sorted(int(st) for st in c) for c in partition]
            if any(len(c) == 0 for c in classes):
                raise ValueError(
                    f"phase_partition has an empty class: {classes}; every class "
                    f"needs at least one state")
            flat = [st for c in classes for st in c]
            if len(flat) != len(set(flat)):
                raise ValueError(f"phase_partition classes must be disjoint: {classes}")
            if sorted(flat) != list(range(k_ce)):
                raise ValueError(
                    f"phase_partition must cover the '{self.ce_element}' head's "
                    f"states 0..{k_ce - 1} exactly: {classes}")
            if by_block is None:
                by_block = list(range(len(classes)))
            by_block = [int(c) for c in by_block]
            if any(not 0 <= c < len(classes) for c in by_block):
                raise ValueError(
                    f"phase_by_block {by_block} indexes {len(classes)} partition classes")
            self.phase_partition = classes
            self.phase_by_block = by_block
            for i, c in enumerate(classes):
                self.register_buffer(f'_class_{i}', torch.tensor(c, dtype=torch.long),
                                     persistent=False)

    def _build_model(self, config: dict) -> torch.nn.Module:
        """The state model: the GNN here, a feature head in :class:`FeatureHeadModule`."""
        return PerSiteVAMPNet(config)

    def _per_element_vamp2_loss(
        self,
        p_t_dict: Dict[str, torch.Tensor],
        p_tlag_dict: Dict[str, torch.Tensor],
    ) -> tuple:
        """``(sum_e w_e * (-VAMP2_e), {symbol: VAMP2_e})``, each (B, N_e, K_e) flattened to (B*N_e, K_e)."""
        per_elem: Dict[str, torch.Tensor] = {}
        loss = torch.zeros((), device=self.device)
        for symbol, p_t in p_t_dict.items():
            p_tlag = p_tlag_dict[symbol]
            p_t_flat = p_t.reshape(-1, p_t.shape[-1])
            p_tlag_flat = p_tlag.reshape(-1, p_tlag.shape[-1])
            v2 = _vamp2_torch(p_t_flat, p_tlag_flat, self.vamp2_eps)
            per_elem[symbol] = v2
            loss = loss + self.loss_weights[symbol] * (-v2)
        return loss, per_elem

    @staticmethod
    def _unpack_batch(batch):
        """Accept (x_t, x_tlag, traj_id) or (x_t, x_tlag, traj_id, box_t, box_tlag)."""
        if len(batch) == 3:
            x_t, x_tlag, traj_ids = batch
            box_t = box_tlag = None
        elif len(batch) == 5:
            x_t, x_tlag, traj_ids, box_t, box_tlag = batch
        else:
            raise ValueError(f"unexpected batch arity {len(batch)}")
        return x_t, x_tlag, traj_ids, box_t, box_tlag

    def _tuple_loss(self, batch) -> torch.Tensor:
        """The original path: one supercell, the registered buffer, no CE."""
        if self.lambda_ce != 0.0:
            raise ValueError(
                "lambda_ce != 0 needs dict batches from a JointDataModule: a tuple "
                "batch carries no block, so there is no phase class to supervise")
        x_t, x_tlag, _, box_t, box_tlag = self._unpack_batch(batch)
        p_t = self.model(x_t, box=box_t)
        p_tlag = self.model(x_tlag, box=box_tlag)
        loss, self._last_per_elem = self._per_element_vamp2_loss(p_t, p_tlag)
        return loss

    def _pooled_ce(self, p_t: Dict[str, torch.Tensor], p_tlag: Dict[str, torch.Tensor],
                   traj_ids: torch.Tensor) -> torch.Tensor:
        """The phase CE of a mixed batch, each pair's atoms labelled ``phase_by_block[traj_id]``.

        Labels use ``repeat_interleave``: the (B, N, K) -> (B*N, K) flatten runs the atom axis fastest.
        """
        n_classes = len(self.phase_partition)
        by_block = torch.as_tensor(self.phase_by_block, dtype=torch.long,
                                   device=traj_ids.device)
        tids = traj_ids.long()
        if tids.numel() and (int(tids.min()) < 0 or int(tids.max()) >= len(by_block)):
            raise ValueError(
                f"traj_id {sorted(set(tids.tolist()))} indexes phase_by_block "
                f"{self.phase_by_block}: a pooled batch's traj_id is its block")
        p0 = p_t[self.ce_element]
        n_e, k = p0.shape[1], p0.shape[2]
        labels = by_block[tids].repeat_interleave(n_e)
        probs = p0.reshape(-1, k)
        if self.ce_endpoints == 'both':
            probs = torch.cat([probs, p_tlag[self.ce_element].reshape(-1, k)], dim=0)
            labels = torch.cat([labels, labels], dim=0)
        mass = torch.stack(
            [probs.index_select(-1, getattr(self, f'_class_{c}').to(probs.device)).sum(-1)
             for c in range(n_classes)], dim=-1)
        mass = mass.gather(-1, labels.to(probs.device).unsqueeze(-1)).squeeze(-1)
        return -mass.clamp_min(self.ce_eps).log().mean()

    def _pooled_combine(self, p_t: Dict[str, torch.Tensor],
                        p_tlag: Dict[str, torch.Tensor],
                        traj_ids: torch.Tensor) -> torch.Tensor:
        """``-VAMP2 + lambda_ce * CE`` over one pooled sample set (a batch or a split), one VAMP-2 over all
        pairs whatever their block; the CE is measured whenever a partition is configured."""
        vamp_loss, per_elem = self._per_element_vamp2_loss(p_t, p_tlag)
        loss, ce = vamp_loss, None
        if self.phase_partition is not None:
            ce = self._pooled_ce(p_t, p_tlag, traj_ids)
            if self.lambda_ce != 0.0:
                loss = vamp_loss + self.lambda_ce * ce
        self._last_pooled = {'vamp2': -vamp_loss, 'ce': ce, 'per_elem': per_elem}
        return loss

    def _pooled_loss(self, batch) -> torch.Tensor:
        """The pooled objective on one mixed tuple batch ``(x, x_lag, traj_id, box, box_lag)``."""
        x_t, x_tlag, traj_ids, box_t, box_tlag = self._unpack_batch(batch)
        p_t = self.model(x_t, box=box_t)
        p_tlag = self.model(x_tlag, box=box_tlag)
        return self._pooled_combine(p_t, p_tlag, traj_ids)

    def _log_pooled(self, split: str) -> None:
        """``{split}/vamp2``, ``/ce`` and the tuple path's per-element keys."""
        parts = self._last_pooled
        on_step = split == 'train'
        self.log(f'{split}/vamp2', parts['vamp2'].detach(),
                 on_step=False, on_epoch=True, prog_bar=False)
        if parts['ce'] is not None:
            self.log(f'{split}/ce', parts['ce'].detach(),
                     on_step=False, on_epoch=True, prog_bar=True)
        for symbol, v2 in parts['per_elem'].items():
            self.log(f'{split}/vamp2_{symbol}', v2.detach(),
                     on_step=False, on_epoch=True, prog_bar=False)
            self.log(f'{split}/loss_{symbol}', (-v2).detach(),
                     on_step=on_step, on_epoch=True, prog_bar=True)

    def _refuse_dict_if_pooled(self) -> None:
        if self.vamp2_mode == 'pooled':
            raise ValueError(
                "loss.vamp2 is 'pooled': it scores mixed TUPLE batches from "
                "JointDataModule(mix_blocks=True), not dict batches {block: sub_batch}")

    def _block_ce(self, p_t: Dict[str, torch.Tensor], p_tlag: Dict[str, torch.Tensor],
                  block: int) -> torch.Tensor:
        """The phase CE of one block, over the t frames' atoms (and the lag frames' under 'both')."""
        if block >= len(self.phase_by_block):
            raise ValueError(
                f"block {block} has no class: phase_by_block is {self.phase_by_block}")
        p0 = p_t[self.ce_element]
        k = p0.shape[-1]
        probs = p0.reshape(-1, k)
        if self.ce_endpoints == 'both':
            probs = torch.cat([probs, p_tlag[self.ce_element].reshape(-1, k)], dim=0)
        states = getattr(self, f'_class_{self.phase_by_block[block]}')
        return phase_class_ce(probs, states, eps=self.ce_eps)

    def _combine_blocks(self, probs_by_block: Dict[int, tuple]) -> torch.Tensor:
        """``mean_b [-VAMP2_b + lambda_ce * CE_b]`` from ``{b: (p_t, p_tlag)}``, VAMP-2 per block.

        The CE is measured whenever a partition is configured, so the unsupervised control reports it too.
        """
        terms, vamp2, ce, per_elem = [], {}, {}, {}
        for b in sorted(probs_by_block):
            p_t, p_tlag = probs_by_block[b]
            vamp_loss, per_elem[b] = self._per_element_vamp2_loss(p_t, p_tlag)
            vamp2[b] = -vamp_loss
            term = vamp_loss
            if self.phase_partition is not None:
                ce[b] = self._block_ce(p_t, p_tlag, b)
                if self.lambda_ce != 0.0:
                    term = term + self.lambda_ce * ce[b]
            terms.append(term)
        self._last_joint = {'vamp2': vamp2, 'ce': ce, 'per_elem': per_elem}
        return torch.stack(terms).mean()

    def _block_probs(self, sub_batch, z: torch.Tensor) -> tuple:
        x_t, x_tlag, _, box_t, box_tlag = self._unpack_batch(sub_batch)
        return (self.model.encode_z(x_t, box_t, z),
                self.model.encode_z(x_tlag, box_tlag, z))

    def _joint_loss(self, batch: dict, z_by_block: dict) -> torch.Tensor:
        """``mean_b [-VAMP2_b + lambda_ce * CE_b]`` over a dict batch; a ``None`` sub-batch is skipped."""
        self._refuse_dict_if_pooled()
        probs = {b: self._block_probs(sub, z_by_block[b])
                 for b, sub in batch.items() if sub is not None}
        if not probs:
            raise ValueError("a dict batch with no sub-batches has nothing to score")
        return self._combine_blocks(probs)

    def _z_by_block_from_trainer(self) -> dict:
        dm = getattr(self.trainer, 'datamodule', None)
        if dm is None or not hasattr(dm, 'z_by_block'):
            raise RuntimeError("a dict batch needs a JointDataModule (for z_by_block)")
        return {b: z.to(self.device) for b, z in dm.z_by_block.items()}

    def _log_joint(self, split: str) -> None:
        """``{split}/vamp2``, ``/ce``, per-block ``*_b{b}`` and the tuple path's per-element keys.

        Logged with ``batch_size=1``, so an epoch value is the mean over steps.
        """
        parts = self._last_joint
        blocks = sorted(parts['vamp2'])
        kw = dict(on_step=False, on_epoch=True, batch_size=1)
        self.log(f'{split}/vamp2', torch.stack([parts['vamp2'][b] for b in blocks]).mean().detach(),
                 prog_bar=False, **kw)
        if parts['ce']:
            self.log(f'{split}/ce', torch.stack([parts['ce'][b] for b in blocks]).mean().detach(),
                     prog_bar=True, **kw)
        for b in blocks:
            self.log(f'{split}/vamp2_b{b}', parts['vamp2'][b].detach(), prog_bar=False, **kw)
            if parts['ce']:
                self.log(f'{split}/ce_b{b}', parts['ce'][b].detach(), prog_bar=False, **kw)
        for symbol in self.model.element_symbols:
            v2 = torch.stack([parts['per_elem'][b][symbol] for b in blocks]).mean().detach()
            self.log(f'{split}/vamp2_{symbol}', v2, prog_bar=False, **kw)
            self.log(f'{split}/loss_{symbol}', -v2, prog_bar=True,
                     on_step=(split == 'train'), on_epoch=True, batch_size=1)

    def training_step(self, batch, batch_idx):
        if isinstance(batch, dict):
            loss = self._joint_loss(batch, self._z_by_block_from_trainer())
            self.train_metrics['loss'](loss.detach())
            self.log('train/loss', self.train_metrics['loss'],
                     on_step=True, on_epoch=True, prog_bar=True)
            self._log_joint('train')
            return loss
        if self.vamp2_mode == 'pooled':
            loss = self._pooled_loss(batch)
            self.train_metrics['loss'](loss.detach())
            self.log('train/loss', self.train_metrics['loss'],
                     on_step=True, on_epoch=True, prog_bar=True)
            self._log_pooled('train')
            return loss
        loss = self._tuple_loss(batch)
        per_elem = self._last_per_elem

        self.train_metrics['loss'](loss.detach())
        self.log('train/loss', self.train_metrics['loss'],
                 on_step=True, on_epoch=True, prog_bar=True)
        for symbol, v2 in per_elem.items():
            self.log(f'train/vamp2_{symbol}', v2.detach(),
                     on_step=False, on_epoch=True, prog_bar=False)
            self.log(f'train/loss_{symbol}', (-v2).detach(),
                     on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        if isinstance(batch, dict):
            # whole-split scoring per block: accumulate, score at epoch end
            self._refuse_dict_if_pooled()
            z_by_block = self._z_by_block_from_trainer()
            for b, sub in batch.items():
                if sub is None:
                    continue
                p_t, p_tlag = self._block_probs(sub, z_by_block[b])
                acc = self._val_block_probs.setdefault(
                    b, ({s: [] for s in p_t}, {s: [] for s in p_tlag}))
                for symbol in p_t:
                    acc[0][symbol].append(p_t[symbol].detach())
                    acc[1][symbol].append(p_tlag[symbol].detach())
            return
        x_t, x_tlag, traj_ids, box_t, box_tlag = self._unpack_batch(batch)
        p_t = self.model(x_t, box=box_t)
        p_tlag = self.model(x_tlag, box=box_tlag)
        for symbol, v in p_t.items():
            self._val_p_t_lists[symbol].append(v.detach())
            self._val_p_tlag_lists[symbol].append(p_tlag[symbol].detach())
        if self.vamp2_mode == 'pooled':
            self._val_traj_ids.append(traj_ids.detach())

    def on_train_epoch_start(self) -> None:
        for metric in self.train_metrics.values():
            metric.reset()

    def on_validation_epoch_start(self) -> None:
        for metric in self.val_metrics.values():
            metric.reset()
        self._val_p_t_lists: Dict[str, list] = {
            s: [] for s in self.model.element_symbols
        }
        self._val_p_tlag_lists: Dict[str, list] = {
            s: [] for s in self.model.element_symbols
        }
        self._val_block_probs: Dict[int, tuple] = {}
        self._val_traj_ids: list = []

    def on_validation_epoch_end(self) -> None:
        if self._val_block_probs:
            # `_joint_loss` over each block's whole split (VAMP-2 is not batch-additive)
            probs = {b: ({s: torch.cat(v, dim=0) for s, v in acc[0].items()},
                         {s: torch.cat(v, dim=0) for s, v in acc[1].items()})
                     for b, acc in self._val_block_probs.items()}
            loss = self._combine_blocks(probs)
            self._log_joint('val')
        elif self.vamp2_mode == 'pooled' and self._val_traj_ids:
            # `_pooled_loss` once over the whole split, all blocks in one covariance
            p_t_dict = {s: torch.cat(self._val_p_t_lists[s], dim=0)
                        for s in self.model.element_symbols}
            p_tlag_dict = {s: torch.cat(self._val_p_tlag_lists[s], dim=0)
                           for s in self.model.element_symbols}
            loss = self._pooled_combine(p_t_dict, p_tlag_dict,
                                        torch.cat(self._val_traj_ids, dim=0))
            self._log_pooled('val')
        elif any(self._val_p_t_lists[s] for s in self.model.element_symbols):
            p_t_dict = {s: torch.cat(self._val_p_t_lists[s], dim=0)
                        for s in self.model.element_symbols}
            p_tlag_dict = {s: torch.cat(self._val_p_tlag_lists[s], dim=0)
                           for s in self.model.element_symbols}
            loss, per_elem = self._per_element_vamp2_loss(p_t_dict, p_tlag_dict)
            for symbol, v2 in per_elem.items():
                self.log(f'val/vamp2_{symbol}', v2,
                         on_step=False, on_epoch=True, prog_bar=False)
                self.log(f'val/loss_{symbol}', -v2,
                         on_step=False, on_epoch=True, prog_bar=True)
        else:
            loss = torch.tensor(0.0, device=self.device)

        self.val_metrics['loss'](loss)
        self.log('val/loss', loss, on_step=False, on_epoch=True, prog_bar=True)

        del self._val_p_t_lists, self._val_p_tlag_lists, self._val_block_probs, \
            self._val_traj_ids

    def configure_optimizers(self) -> Dict[str, Any]:
        total_steps = self.trainer.estimated_stepping_batches
        warmup_steps = (
            self.lr_warmup_epochs * total_steps // self.trainer.max_epochs
        )
        anneal_steps = (
            self.anneal_epochs * total_steps // self.trainer.max_epochs
        )

        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1e-6,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=anneal_steps,
            eta_min=self.eta_min,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_steps],
        )

        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'step',
            },
        }

    def get_num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class FeatureHeadModule(PerSiteVAMPNetModule):
    """The joint module on precomputed per-atom features (``model.encoder_type: features``).

    Everything but the state model (:class:`~entrovamp.models.feature_head.FeatureStateModel`) is
    :class:`PerSiteVAMPNetModule`'s; a sub-batch is ``(f_t, f_lag)`` from ``FeatureJointDataModule``.
    """

    def _build_model(self, config: dict) -> torch.nn.Module:
        from .feature_head import FeatureStateModel
        return FeatureStateModel(config)

    def _block_probs(self, sub_batch, z: torch.Tensor) -> tuple:
        f_t, f_lag = sub_batch[0], sub_batch[1]
        return (self.model.encode_z(f_t, None, z),
                self.model.encode_z(f_lag, None, z))

    def _tuple_loss(self, batch) -> torch.Tensor:
        raise ValueError("a feature head trains on dict batches {block: (f_t, f_lag)} "
                         "from a FeatureJointDataModule")
