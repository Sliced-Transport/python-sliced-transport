# SPDX-License-Identifier: MIT
"""Precomputed QMC point sets shipped with the package (``data/qmc``).

Layout: one ``<method>.npz`` per construction holding float64 arrays named
``d{d}_L{L}`` of shape (L, d), and ``manifest.json`` listing every array with
its construction options and the SHA-256 of its bytes (C order, little-endian
float64). ``scripts/gen_qmc_sets.py`` regenerates the files.
"""

from __future__ import annotations

import functools
import hashlib
import io
import json
from importlib.resources import files

import numpy as np

DATA_DIR = files(__name__.partition(".")[0]) / "data" / "qmc"
MANIFEST = "manifest.json"
FORMAT_VERSION = 1


def array_key(d: int, L: int) -> str:
    return f"d{int(d)}_L{int(L)}"


def checksum(x: np.ndarray) -> str:
    """SHA-256 of the C-order little-endian float64 bytes of x."""
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


@functools.cache
def manifest() -> dict:
    return json.loads((DATA_DIR / MANIFEST).read_text(encoding="utf-8"))


def _entries() -> dict:
    return {(e["method"], e["d"], e["L"]): e for e in manifest()["sets"]}


def available_qmc_sets(method: str | None = None, d: int | None = None) -> list[tuple[str, int, int]]:
    """Precomputed point sets as sorted ``(method, d, L)`` tuples, optionally filtered by method and d.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> [L for method, d, L in st.available_qmc_sets("coulomb", d=3)]
    [16, 32, 64, 128, 256, 512, 1024, 2048]
    """
    keys = _entries().keys()
    return sorted(k for k in keys if (method is None or k[0] == method) and (d is None or k[1] == int(d)))


@functools.cache
def _load_file(name: str) -> dict:
    with np.load(io.BytesIO((DATA_DIR / name).read_bytes())) as z:
        return {k: z[k] for k in z.files}


@functools.cache
def _load_verified(method: str, d: int, L: int) -> np.ndarray:
    e = _entries().get((method, d, L))
    if e is None:
        have = sorted(k[2] for k in _entries() if k[:2] == (method, d))
        hint = f"stored L for ({method!r}, d={d}): {have}" if have else \
            f"stored (method, d): {sorted({k[:2] for k in _entries()})}"
        raise KeyError(f"no precomputed QMC set ({method!r}, d={d}, L={L}); {hint}. "
                       "Use sliced_transport.samplers.generate_qmc_set to compute it.")
    x = _load_file(e["file"])[e["key"]]
    if x.shape != (L, d) or checksum(x) != e["sha256"]:
        raise OSError(f"QMC set {e['file']}:{e['key']} does not match its manifest checksum (corrupted install?)")
    x = np.array(x, dtype=np.float64)
    x.setflags(write=False)
    return x


def load_qmc_set(method: str, d: int, L: int) -> np.ndarray:
    """Precomputed QMC point set: a new float64 numpy array (L, d) of unit vectors.

    The stored bytes are checked against the manifest's SHA-256 on first use.
    Raises ``KeyError`` (listing the stored sizes) if the set is not shipped;
    :func:`sliced_transport.samplers.available_qmc_sets` lists what is.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> theta = st.load_qmc_set("coulomb", 3, 64)
    >>> theta.shape, np.allclose(np.linalg.norm(theta, axis=1), 1)
    ((64, 3), True)
    """
    return _load_verified(str(method), int(d), int(L)).copy()


def stored_options(method: str, d: int, L: int) -> dict | None:
    """Construction options recorded in the manifest for a stored set, or None if not stored."""
    e = _entries().get((str(method), int(d), int(L)))
    return None if e is None else dict(e.get("options", {}))
