# SPDX-License-Identifier: MIT
"""Execute the tutorial notebooks in ``docs/tutorials`` with nbclient.

Used by maintainers to refresh the stored outputs that the website
renders (the docs build never executes notebooks).

Each notebook runs top to bottom in a fresh kernel with its own directory as
the working directory. The run fails on the first cell error or cell timeout,
and, unless ``--allow-stderr`` is given, if any cell writes to stderr (the
tutorials are expected to show no warnings).

Usage::

    python scripts/run_notebooks.py                 # smoke run: execute all, write nothing
    python scripts/run_notebooks.py --write         # execute and store the outputs in place
    python scripts/run_notebooks.py docs/tutorials/02_one_dimensional_ot.ipynb --write
    python scripts/run_notebooks.py --timeout 300 --kernel python3

Requirements: ``nbclient``, ``nbformat`` and ``ipykernel`` in the interpreter
that runs this script (the kernel ``python3`` is that interpreter), plus the
packages the tutorials import (numpy, torch, jax, POT, scipy, scikit-learn,
matplotlib). No pytest needed. Exit status 0 if every notebook succeeds.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = ROOT / "docs" / "tutorials"


def stderr_outputs(nb) -> list[str]:
    """Text of every stderr stream output, prefixed with its cell index."""
    found = []
    for k, cell in enumerate(nb.cells):
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream" and out.get("name") == "stderr":
                found.append(f"cell {k}: {out.get('text', '').strip()[:300]}")
    return found


def run_one(path: Path, timeout: int, kernel: str, write: bool, allow_stderr: bool) -> tuple[bool, str]:
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError, CellTimeoutError

    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=timeout, kernel_name=kernel, allow_errors=False,
                            record_timing=False, resources={"metadata": {"path": str(path.parent)}})
    t0 = time.perf_counter()
    try:
        client.execute()
    except (CellExecutionError, CellTimeoutError) as exc:
        return False, f"FAILED after {time.perf_counter() - t0:.1f} s\n{exc}"
    elapsed = time.perf_counter() - t0
    problems = [] if allow_stderr else stderr_outputs(nb)
    if write:
        nbformat.write(nb, path)
    size = path.stat().st_size if write else len(nbformat.writes(nb).encode())
    msg = f"ok in {elapsed:.1f} s, {size / 1e6:.2f} MB"
    if problems:
        return False, msg + " but stderr output found:\n  " + "\n  ".join(problems)
    return True, msg


def main(argv=None) -> int:
    if sys.platform == "win32":
        import asyncio

        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("notebooks", nargs="*", type=Path, help="notebooks to run (default: all in docs/tutorials)")
    ap.add_argument("--write", action="store_true", help="store the executed outputs in place")
    ap.add_argument("--timeout", type=int, default=600, help="per-cell timeout in seconds (default 600)")
    ap.add_argument("--kernel", default="python3", help="kernel name (default python3: this interpreter)")
    ap.add_argument("--allow-stderr", action="store_true", help="do not fail on stderr output (warnings)")
    args = ap.parse_args(argv)

    paths = [p.resolve() for p in args.notebooks] or sorted(TUTORIALS.glob("*.ipynb"))
    if not paths:
        print(f"no notebooks found in {TUTORIALS}")
        return 1
    failed = 0
    for p in paths:
        print(f"{p.name}: ", end="", flush=True)
        ok, msg = run_one(p, args.timeout, args.kernel, args.write, args.allow_stderr)
        print(msg, flush=True)
        failed += not ok
    note = " (outputs of passing notebooks written)" if args.write else ""
    print(f"\n{len(paths) - failed}/{len(paths)} notebook(s) passed{note}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
