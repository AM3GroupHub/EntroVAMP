"""Vibrational densities of states on an energy axis in eV: :func:`read_dos` reads a two-column file and applies
the Jacobian of the axis change (int g dE stays the file's mode count, phonopy's 3 x natom); :func:`vacf_vdos`
builds one from velocities (the mass-weighted velocity power spectrum, one Hann window over the record, or a
segment average with ``segment_frames``), normalized per atom to int g dE = 3."""
from __future__ import annotations

from pathlib import Path

import numpy as np

PLANCK_EVS: float = 4.135667696e-15  # h, eV s
HC_EV_CM: float = 1.239841984e-4  # h c, eV cm

# Vibrational modes per atom: the area vacf_vdos normalizes to (3N, not 3N - 3, by convention).
MODES_PER_ATOM: int = 3

# dE/dx for each supported abscissa x, in eV per unit of x; it scales the axis up and the density down.
_AXIS_TO_EV: dict[str, float] = {
    "ev": 1.0,
    "mev": 1.0e-3,
    "thz": PLANCK_EVS * 1.0e12,
    "hz": PLANCK_EVS,
    "cm-1": HC_EV_CM,
    "cm^-1": HC_EV_CM,
    "1/cm": HC_EV_CM,
}

_WINDOWS = ("hann", "none")


def _read_two_columns(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """The first two numeric columns, skipping comment and header lines; Fortran ``D`` exponents are read."""
    xs: list[float] = []
    ys: list[float] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith(("#", "!")):
                continue
            parts = s.split()
            if len(parts) < 2:
                continue
            try:
                x = float(parts[0].replace("D", "E").replace("d", "e"))
                y = float(parts[1].replace("D", "E").replace("d", "e"))
            except ValueError:
                continue  # a non-numeric header line such as "E_eV  VDOS"
            xs.append(x)
            ys.append(y)
    if len(xs) < 2:
        raise ValueError(f"{path}: expected at least two rows of 'x  g(x)', got {len(xs)}")
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def read_dos(path: str | Path, unit: str = "THz") -> tuple[np.ndarray, np.ndarray]:
    """``(E_eV, g per eV)`` of a two-column ``x  g(x)`` file, sorted by energy, with int g dE = the file's int g dx.
    ``unit`` of x: "eV", "meV", "THz", "Hz" or "cm-1". Negative energies are kept (see ``s_vib``'s ``on_negative``)."""
    key = str(unit).strip().lower()
    if key not in _AXIS_TO_EV:
        raise ValueError(
            f"unsupported DOS axis unit {unit!r}; expected one of "
            "'eV', 'meV', 'THz', 'Hz', 'cm-1'"
        )
    jac = _AXIS_TO_EV[key]
    x, g_x = _read_two_columns(path)
    E = x * jac
    g = g_x / jac  # Jacobian: keeps the area, hence the mode count, invariant
    order = np.argsort(E, kind="stable")
    return E[order], g[order]


def _time_window(window: str | None, n: int) -> np.ndarray:
    """The (n,) taper applied along time before the FFT: "hann" or "none"/None."""
    if window is None:
        key = "none"
    else:
        key = str(window).strip().lower()
    if key not in _WINDOWS:
        raise ValueError(f"window must be one of {_WINDOWS} or None, got {window!r}")
    if key == "none":
        return np.ones(n, dtype=np.float64)
    return np.hanning(n)  # symmetric Hann, zero at both ends


def _power_density(v: np.ndarray, m: np.ndarray, window: str | None,
                   dt_fs: float) -> tuple[np.ndarray, np.ndarray]:
    """``(E_eV, g)`` of one (T, N, 3) record with masses (N,), before the area normalization."""
    n_frames = v.shape[0]
    vw = v * _time_window(window, n_frames)[:, None, None]

    # mass-weighted power spectrum per atom, m |v(w)|^2, averaged over atoms
    spec = np.fft.rfft(vw, axis=0)  # (F, N, 3)
    power = (np.abs(spec) ** 2).sum(axis=2) * m[None, :]  # (F, N)
    p_avg = power.mean(axis=1)  # (F,)

    # one-sided density per Hz; DC and (for even T) Nyquist are not doubled
    dt_s = float(dt_fs) * 1.0e-15
    s_f = p_avg / (n_frames * (1.0 / dt_s))
    if n_frames % 2 == 0:
        s_f[1:-1] *= 2.0
    else:
        s_f[1:] *= 2.0

    freqs = np.fft.rfftfreq(n_frames, d=dt_s)  # Hz
    E = PLANCK_EVS * freqs  # eV
    g = s_f / PLANCK_EVS  # per eV: another density, another Jacobian
    return E, g


def vacf_vdos(
    velocities: np.ndarray,
    dt_fs: float,
    masses: np.ndarray | None = None,
    window: str | None = "hann",
    remove_com: bool = True,
    segment_frames: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-atom DOS ``(E_eV, g)``, int g dE = 3, from (T, N, 3) velocities (any unit) at ``dt_fs`` fs per frame:
    the mass-weighted velocity power spectrum (masses (N,), None: all equal), centre of mass removed. ``segment_frames``
    n averages the spectra of T // n non-overlapping windowed segments and normalizes the mean once."""
    v = np.asarray(velocities, dtype=np.float64)
    if v.ndim != 3 or v.shape[2] != 3:
        raise ValueError(f"velocities must have shape (T, N, 3), got {v.shape}")
    n_frames, n_atoms, _ = v.shape
    if n_frames < 2:
        raise ValueError(f"need at least two frames for a spectrum, got {n_frames}")
    if not (dt_fs > 0.0):
        raise ValueError(f"dt_fs must be positive, got {dt_fs!r}")

    if masses is None:
        m = np.ones(n_atoms, dtype=np.float64)
    else:
        m = np.asarray(masses, dtype=np.float64).ravel()
        if m.shape != (n_atoms,):
            raise ValueError(f"masses must have shape ({n_atoms},), got {m.shape}")
        if not np.all(m > 0.0):
            raise ValueError("masses must be positive")

    if remove_com:
        v = v - (v * m[None, :, None]).sum(axis=1, keepdims=True) / m.sum()

    if segment_frames is not None:
        n_seg_frames = int(segment_frames)
        if n_seg_frames != segment_frames or not 2 <= n_seg_frames <= n_frames:
            raise ValueError(
                f"segment_frames must be an integer in 2..{n_frames} (the record's "
                f"length), got {segment_frames!r}")
        n_seg = n_frames // n_seg_frames
        acc = None
        for i in range(n_seg):
            E, g = _power_density(v[i * n_seg_frames:(i + 1) * n_seg_frames],
                                  m, window, dt_fs)
            acc = g if acc is None else acc + g
        # the un-normalized densities are averaged, then normalized once
        g = acc / n_seg
    else:
        E, g = _power_density(v, m, window, dt_fs)

    area = float(np.trapezoid(g, E))
    if not (area > 0.0):
        raise ValueError("velocity spectrum has non-positive area; velocities are all zero?")
    # per atom, not per mode
    return E, g * (MODES_PER_ATOM / area)


class SegmentedSpectrum:
    """:func:`vacf_vdos` with ``segment_frames``, fed one ``(N, 3)`` frame at a time with ``push`` and read with
    ``result()``, holding one segment in memory. Counts ``n_frames``, ``n_segments`` and ``n_frames_dropped``."""

    def __init__(self, segment_frames: int, dt_fs: float,
                 masses: np.ndarray | None = None, window: str | None = "hann",
                 remove_com: bool = True):
        n = int(segment_frames)
        if n != segment_frames or isinstance(segment_frames, bool) or n < 2:
            raise ValueError(f"segment_frames must be an integer >= 2, got "
                             f"{segment_frames!r}")
        if not (dt_fs > 0.0):
            raise ValueError(f"dt_fs must be positive, got {dt_fs!r}")
        _time_window(window, 2)                     # refuse an unknown window now
        self.segment_frames, self.dt_fs = n, float(dt_fs)
        self.window, self.remove_com = window, bool(remove_com)
        self.masses = None if masses is None else np.asarray(masses, dtype=np.float64).ravel()
        if self.masses is not None and not np.all(self.masses > 0.0):
            raise ValueError("masses must be positive")
        self._buf = None
        self._k = 0
        self._acc = None
        self._E = None
        self.n_frames = 0
        self.n_segments = 0

    @property
    def n_frames_dropped(self) -> int:
        return self._k

    def push(self, velocities: np.ndarray) -> None:
        """Add one frame, ``(N, 3)``; a full segment is transformed and released."""
        v = np.asarray(velocities)
        if self._buf is None:
            if v.ndim != 2 or v.shape[1] != 3:
                raise ValueError(f"a frame's velocities must have shape (N, 3), got "
                                 f"{v.shape}")
            n_atoms = v.shape[0]
            if self.masses is None:
                self.masses = np.ones(n_atoms, dtype=np.float64)
            if self.masses.shape != (n_atoms,):
                raise ValueError(f"masses must have shape ({n_atoms},), got "
                                 f"{self.masses.shape}")
            self._buf = np.empty((self.segment_frames, n_atoms, 3), dtype=np.float64)
        self._buf[self._k] = v
        self._k += 1
        self.n_frames += 1
        if self._k == self.segment_frames:
            self._flush()

    def _flush(self) -> None:
        m = self.masses
        v = self._buf
        if self.remove_com:
            # vacf_vdos's expression, per frame, so the same floating-point result
            v = v - (v * m[None, :, None]).sum(axis=1, keepdims=True) / m.sum()
        E, g = _power_density(v, m, self.window, self.dt_fs)
        self._acc = g if self._acc is None else self._acc + g
        self._E = E
        self.n_segments += 1
        self._k = 0

    def result(self) -> tuple[np.ndarray, np.ndarray]:
        """``(E_eV, g)``, per atom, as :func:`vacf_vdos` returns it."""
        if self.n_frames < 2:
            raise ValueError(f"need at least two frames for a spectrum, got "
                             f"{self.n_frames}")
        if self.n_segments == 0:
            raise ValueError(
                f"segment_frames must be an integer in 2..{self.n_frames} (the record's "
                f"length), got {self.segment_frames!r}")
        g = self._acc / self.n_segments
        area = float(np.trapezoid(g, self._E))
        if not (area > 0.0):
            raise ValueError("velocity spectrum has non-positive area; velocities are "
                             "all zero?")
        return self._E, g * (MODES_PER_ATOM / area)


def vacf_vdos_stream(frames, dt_fs: float, segment_frames: int,
                     masses: np.ndarray | None = None, window: str | None = "hann",
                     remove_com: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """:func:`vacf_vdos` with ``segment_frames`` over an iterable of ``(N, 3)`` frames, through :class:`SegmentedSpectrum`."""
    acc = SegmentedSpectrum(segment_frames, dt_fs, masses=masses, window=window,
                            remove_com=remove_com)
    for v in frames:
        acc.push(v)
    return acc.result()
