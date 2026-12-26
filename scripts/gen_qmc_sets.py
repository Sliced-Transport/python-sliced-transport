# SPDX-License-Identifier: MIT
"""Generate the precomputed QMC point sets shipped in the package (``data/qmc``).

The sets follow Nguyen, Bariletto and Ho, "Quasi-Monte Carlo for 3D Sliced
Wasserstein", ICLR 2024 (arXiv:2309.11713). Every array is computed in float64
by the package's own ``generate_qmc_set`` (deterministic: no random numbers),
stored as ``<method>.npz`` (arrays ``d{d}_L{L}``, shape (L, d)) and listed in
``manifest.json`` with its construction options and SHA-256.

Grid:

- d = 3, L in {16, 32, ..., 2048}: all constructions (gaussian_sobol,
  gaussian_halton, equal_area_sobol, equal_area_halton, spiral, distance,
  coulomb);
- d in {4, 5, 6, 8, 10, 16, 32}, L in {16, 32, ..., 1024}: coulomb.

Usage::

    python scripts/gen_qmc_sets.py                 # regenerate everything (about 30 min, energy sets)
    python scripts/gen_qmc_sets.py --check         # recompute and compare with the stored sets, write nothing
    python scripts/gen_qmc_sets.py --check --max-L 64 --methods spiral coulomb
    python scripts/gen_qmc_sets.py --out /tmp/qmc  # write somewhere else

Needs numpy and scipy (Sobol points). Uses the in-repo package under ``src/sliced_transport``
(no install needed).
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GENERATOR_VERSION = 1
D3_METHODS = ["gaussian_sobol", "gaussian_halton", "equal_area_sobol", "equal_area_halton", "spiral", "distance",
              "coulomb"]
D3_LS = [16, 32, 64, 128, 256, 512, 1024, 2048]
GENERAL_DS = [4, 5, 6, 8, 10, 16, 32]
GENERAL_LS = [16, 32, 64, 128, 256, 512, 1024]
ENERGY_OPTIONS = {"metric": "euclidean", "n_iter": 2000, "lr": 1.0}


def import_package():
    """Put the in-repo ``src`` on ``sys.path``; returns (package name, package directory)."""
    src, name = ROOT / "src", "sliced_transport"
    if not (src / name).is_dir():
        sys.exit("package not found under src/sliced_transport")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    return name, src / name


def modules():
    """The package's (point constructions, fixed-set data) modules."""
    name, _ = import_package()
    return (importlib.import_module(f"{name}.samplers._qmc_points"),
            importlib.import_module(f"{name}.samplers._qmc_data"))


def grid() -> list[tuple[str, int, int]]:
    out = [(m, 3, L) for m in D3_METHODS for L in D3_LS]
    out += [("coulomb", d, L) for d in GENERAL_DS for L in GENERAL_LS]
    return out


def options_for(method: str, d: int) -> dict:
    if method not in ("coulomb", "distance"):
        return {}
    return {**ENERGY_OPTIONS, "init": modules()[0].default_energy_init(d)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=None, help="output directory (default: the package's data/qmc)")
    ap.add_argument("--check", action="store_true", help="recompute and compare with the stored sets; write nothing")
    ap.add_argument("--methods", nargs="*", default=None, help="restrict to these methods")
    ap.add_argument("--max-L", type=int, default=None, help="restrict to L <= max-L")
    ap.add_argument("--atol", type=float, default=1e-10, help="--check tolerance (max abs difference)")
    args = ap.parse_args(argv)

    _, pkg_dir = import_package()
    points, data = modules()
    out_dir = args.out or (pkg_dir / "data" / "qmc")
    todo = [g for g in grid() if (args.methods is None or g[0] in args.methods)
            and (args.max_L is None or g[2] <= args.max_L)]

    if args.check:
        bad = 0
        for method, d, L in todo:
            x = points.generate_qmc_set(method, d, L, **options_for(method, d))
            ref = data.load_qmc_set(method, d, L)
            err = float(np.abs(x - ref).max())
            ok = err <= args.atol
            bad += not ok
            print(f"{'ok ' if ok else 'BAD'} {method:18s} d={d:<3d} L={L:<5d} max|diff|={err:.2e}")
        return 1 if bad else 0

    if args.methods is not None or args.max_L is not None:
        sys.exit("a partial grid cannot be written (the manifest lists the full grid); use --check")
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, dict[str, np.ndarray]] = {}
    entries = []
    for method, d, L in todo:
        t0 = time.perf_counter()
        opts = options_for(method, d)
        x = np.ascontiguousarray(points.generate_qmc_set(method, d, L, **opts), dtype="<f8")
        key = data.array_key(d, L)
        arrays.setdefault(method, {})[key] = x
        entries.append({"method": method, "d": d, "L": L, "file": f"{method}.npz", "key": key, "dtype": "float64",
                        "options": opts, "sha256": data.checksum(x)})
        print(f"{method:18s} d={d:<3d} L={L:<5d} {time.perf_counter() - t0:7.1f} s", flush=True)
    for method, arrs in arrays.items():
        np.savez_compressed(out_dir / f"{method}.npz", **arrs)
    try:
        import scipy
        scipy_version = scipy.__version__
    except ImportError:
        scipy_version = None
    manifest = {
        "format": data.FORMAT_VERSION,
        "generator": "scripts/gen_qmc_sets.py",
        "generator_version": GENERATOR_VERSION,
        "reference": "K. Nguyen, N. Bariletto, N. Ho. Quasi-Monte Carlo for 3D Sliced Wasserstein. ICLR 2024. "
                     "arXiv:2309.11713",
        "environment": {"numpy": np.__version__, "scipy": scipy_version, "python": platform.python_version()},
        "layout": "<method>.npz holds float64 arrays 'd{d}_L{L}' of shape (L, d), unit rows; sha256 of the "
                  "C-order little-endian float64 bytes",
        "sets": entries,
    }
    with open(out_dir / data.MANIFEST, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")
    total = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    print(f"wrote {len(entries)} sets to {out_dir} ({total / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
