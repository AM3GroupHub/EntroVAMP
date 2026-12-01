"""The PLUMED COLVAR reader, keyed on the ``#! FIELDS`` header (nothing positional), and the half unit of a
printed value. A restart's repeated header is accepted; one that changes the fields is refused.
The HILLS reader is :func:`entrovamp.cv.metad.read_hills`."""
from pathlib import Path

import numpy as np


def read_colvar(path) -> dict[str, np.ndarray]:
    """``{field: float64 column}`` for every field of the ``#! FIELDS`` header; a malformed file is
    refused, naming the file and line."""
    path = Path(path)
    fields = None
    rows = []
    with open(path) as fh:
        for n, line in enumerate(fh, 1):
            if line.startswith("#! FIELDS"):
                new = line.split()[2:]
                if fields is not None and new != fields:
                    raise ValueError(f"{path}:{n}: FIELDS changes mid-file, {fields} -> {new}")
                fields = new
                continue
            if line.startswith("#") or not line.strip():
                continue
            if fields is None:
                raise ValueError(f"{path}:{n}: a row before the '#! FIELDS' header")
            v = line.split()
            if len(v) != len(fields):
                raise ValueError(f"{path}:{n}: {len(v)} columns, FIELDS has {len(fields)}")
            rows.append([float(x) for x in v])
    if fields is None:
        raise ValueError(f"{path} has no '#! FIELDS' header")
    if not rows:
        raise ValueError(f"{path}: a '#! FIELDS' header and no rows")
    arr = np.asarray(rows, dtype=np.float64).reshape(-1, len(fields))
    return {f: arr[:, i].copy() for i, f in enumerate(fields)}


def half_unit(fmt: str, x) -> np.ndarray:
    """Half a unit in the last place of ``x`` printed with the PRINT FMT ``fmt`` (``%f``, ``%g`` or ``%e``,
    precision 6 when absent); for ``%g`` at exactly 0 it is about 1e-305."""
    import re

    x = np.asarray(x, dtype=float)
    mt = re.fullmatch(r"%-?\d*(?:\.(\d+))?([fge])", fmt.strip())
    if mt is None:
        raise ValueError(f"PRINT FMT {fmt!r}: only %f, %g and %e formats are understood")
    p = int(mt.group(1)) if mt.group(1) is not None else 6
    if mt.group(2) == "f":
        return np.full_like(x, 0.5 * 10.0 ** -p)
    sig = max(p, 1) if mt.group(2) == "g" else p + 1
    e = np.floor(np.log10(np.maximum(np.abs(x), 1e-300)))
    return 0.5 * 10.0 ** (e - sig + 1)


def column(data: dict[str, np.ndarray], name: str) -> np.ndarray:
    """One named column, or a ``KeyError`` that lists the fields that do exist."""
    if name not in data:
        raise KeyError(f"COLVAR has no field {name!r}; it has {sorted(data)}")
    return data[name]
