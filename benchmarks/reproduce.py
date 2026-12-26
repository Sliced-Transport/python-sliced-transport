# SPDX-License-Identifier: MIT
"""Runs the examples again and compares their numbers with the ones of the documentation.

The expected numbers are in ``expected_results.json``, next to this script. The scripts run in a temporary copy, so the
figures and results of this folder do not change. Times depend on the computer, so only their order is compared: the method that
is faster in the documentation must be faster here. With other versions, another GPU, or a CPU instead of a GPU, the random
numbers can differ, and then the results agree only up to their random error.

Usage::

    python benchmarks/reproduce.py --small               # the short scripts that need no GPU, about 5 minutes
    python benchmarks/reproduce.py --jobs 2              # all, more than an hour with a GPU
    python benchmarks/reproduce.py partial_matching guide_numbers.py:line       # the ones whose name contains a word
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import PackageNotFoundError, version
from itertools import chain
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = Path(__file__).with_name("expected_results.json")
PARTS = {"guide_numbers.py": "split_table split_weight batch_size fair_barycenter equal_law line orlicz average_plan "
                             "geodesic_rounding sinkhorn_iterations cdf_error groups half_torus triangle high_dimension",
         "example_seeds.py": "mixtures manifold partial drift batches srot spherical flow monitoring color power chains",
         "bench_qmc.py": "", "summary_tables.py": "projections speed", "bench_memory.py": ""}
GPU_PARTS = ("spherical", "flow", "speed")
ALONE = ("benchmarks/summary_tables.py:speed", "benchmarks/bench_memory.py")
FASTER = {
    "examples/abc/abc_sw.py": [("/results.json/results/1/main/*/ms_per_1000_disc", "sw", "wass")],
    "examples/amortized_ot/amortized.py": [
        ("/results.json/blobs/*/ms", "predicted, objective, 5 iterations", "from zero, 50 iterations")],
    "examples/dataset_distance/dataset_distance.py": [
        ("/dataset_distance.json/seconds for n images per dataset/4000/*", "s-OTDD", "OTDD")],
    "examples/distribution_classification/distribution_classification.py": [
        ("/results.json/against_exact/*/seconds", "sliced", "exact")],
    "examples/image_convolution/convolution.py": [
        ("/results.json/cost_of_a_loss/32/milliseconds/*", "convolution", "linear"),
        ("/results.json/cost_of_a_loss/128/milliseconds/*", "convolution", "linear")],
    "examples/learned_slicer/learned_slicer.py": [
        ("/results.json/new pairs/*/4000/ms", "shared network", "line optimized for each pair"),
        ("/results.json/new pairs/*/4000/ms", "line optimized for each pair", "exact OT")],
    "examples/optimized_slicing/nonlinear.py": [("/nonlinear.json/rings/*/seconds", "OSW", "nonlinear OSW, net")],
    "examples/uniform_embeddings/uniform_embeddings.py": [
        ("/results.json/terms/*/ms per step/0", "Gaussian kernel", "SSW to uniform"),
        ("/results.json/terms/*/ms per step/0", "SSW to uniform", "LSSOT")],
    "benchmarks/summary_tables.py:speed": [(f"/{row}/*", "0", "1") for row in range(4)],
}
TIME = re.compile(r"(^|[_ ])(m?s|secs?|seconds?|time|times|timings?|runtime|speedup|equal_time|milliseconds)$|(^|[_ ])(ms|(milli)?seconds)[_ ]"
                  r"|^(timings|bench|step_seconds|equal_time|model_time)|_ms_|total_s$|\(seconds\)$", re.I)
NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", re.I)


def scripts():
    """Names of everything to run: the scripts of the examples, and the parts of the benchmarks."""
    names = [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "examples").glob("*/*.py"))
             if not p.name.startswith("test_") and '__name__ == "__main__"' in p.read_text(encoding="utf-8")]
    for name, parts in PARTS.items():
        names += [f"benchmarks/{name}:{part}" for part in parts.split()] or [f"benchmarks/{name}"]
    return names


def needs_gpu(name):
    """Whether a script uses a GPU when there is one; its results on a CPU come from other random numbers."""
    path, _, part = name.partition(":")
    return part in GPU_PARTS if part else "cuda" in (ROOT / path).read_text(encoding="utf-8")


def numbers(x, name="", times=False):
    """The numbers of nested lists and dictionaries, by the path to them, without times."""
    if isinstance(x, dict):
        x = {k: y for k, y in x.items() if times or not TIME.search(str(k))}
    if isinstance(x, (dict, list)):
        items = x.items() if isinstance(x, dict) else enumerate(x)
        return {k: v for key, y in items for k, v in numbers(y, f"{name}/{key}", times).items()}
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        return {}
    return {name: float(f"{x:.6g}")}


def nested(flat):
    """The inverse of ``numbers``, a shorter form for the file."""
    if not isinstance(flat, dict):
        return flat
    tree = {}
    for name, value in flat.items():
        head, _, rest = name.removeprefix("/").partition("/")
        if rest:
            tree.setdefault(head, {})[rest] = value
        else:
            tree[head] = value
    tree = {k: nested(v) for k, v in tree.items()}
    return list(tree.values()) if list(tree) == [str(i) for i in range(len(tree))] else tree


PRINTED_TIME = re.compile(r"(\d[\d.]*) ?(?:ms|s|seconds|min)\b")


def printed(text):
    """The numbers of a printed text, line by line, without the times."""
    lines = [PRINTED_TIME.sub("", line) for line in text.splitlines() if not re.search(r"jitc|Warning|[Tt]orch|numpy \d", line)]
    return {f"/{i}/{j}": float(z) for i, line in enumerate(lines) for j, z in enumerate(NUMBER.findall(line))}


def printed_times(text):
    """The times of a printed text, by the line among the lines with times."""
    lines = [found for line in text.splitlines() if (found := PRINTED_TIME.findall(line))]
    return {f"/{i}/{j}": float(z) for i, found in enumerate(lines) for j, z in enumerate(found)}


def table(text, times=False):
    """The numbers of a CSV file, by row and column."""
    rows = csv.DictReader(io.StringIO(text))
    return numbers([{k: float(v) for k, v in row.items() if NUMBER.fullmatch(v)} for row in rows], times=times)


def written(outputs):
    """The time of the last change of each file of a folder."""
    return {p: p.stat().st_mtime_ns for p in outputs.glob("*")} if outputs.is_dir() else {}


def collect(outputs, text, before=(), times=False):
    """The numbers of the result files that changed since ``before``; without such files, those of the printed text."""
    found = {}
    for p in sorted(p for p, changed in written(outputs).items() if (p, changed) not in before):
        read = {".json": lambda text: numbers(json.loads(text), times=times), ".csv": lambda text: table(text, times),
                ".md": printed}.get(p.suffix)
        if read is None or p.stem in ("config", "timing", "runtime"):
            continue
        if p.suffix == ".md" and any(p.with_suffix(s).exists() for s in (".json", ".csv")):
            continue
        found |= {f"/{p.name}{k}": v for k, v in read(p.read_text(encoding="utf-8")).items()}
    return found or (printed_times if times else printed)(text)


def ratios(name, times):
    """How many times faster the first method of each pair of ``FASTER`` is."""
    return [times[place.replace("*", slow)] / times[place.replace("*", fast)] for place, fast, slow in FASTER.get(name, ())]


def compare(expected, found, tolerance):
    """Numbers that agree, all numbers, and the largest relative difference with its place.

    For numbers below 0.001 the difference is taken relative to 0.001, so rounding errors do not count.
    """
    if expected.keys() != found.keys():
        missing = sorted(expected.keys() ^ found.keys())
        return 0, len(expected), math.inf, f"other entries: {', '.join(missing[:3])}"
    gaps = {k: abs(x - found[k]) / max(abs(x), abs(found[k]), 1e-3) for k, x in expected.items()}
    worst = max(gaps, key=gaps.get, default="")
    return sum(g <= tolerance for g in gaps.values()), len(gaps), gaps.get(worst, 0.0), worst


FOLDERS = defaultdict(Lock)


def run(name, copy):
    """Runs one script in the copy. Returns its exit code, seconds, numbers, ratios of times and last error."""
    path, _, part = name.partition(":")
    script = copy / path
    env = os.environ | {"PYTHONPATH": str(copy / "src"), "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}
    example = path.startswith("examples")
    with FOLDERS[script.parent if example else name]:
        outputs = script.parent / "outputs" if example else script.parent / "none"
        before, start = set(written(outputs).items()), time.perf_counter()
        done = subprocess.run([sys.executable, script.name, *part.split()], cwd=script.parent, env=env, encoding="utf-8",
                              errors="replace", capture_output=True)
        seconds = time.perf_counter() - start
        if done.returncode:
            return done.returncode, seconds, {}, [], done.stderr.strip().splitlines()[-1:]
        found, times = (collect(outputs, done.stdout, before, times=t) for t in (False, True))
    return 0, seconds, found, ratios(name, times), []


def skip(folder, names):
    """Leaves out caches, and the results of earlier runs."""
    old = [n for n in names if n == "quick" or n.endswith((".json", ".csv", ".md"))] if Path(folder).name == "outputs" else []
    return ["__pycache__", *old]


def environment():
    """Versions of Python and of the libraries, and the GPU."""
    found = {"python": platform.python_version(), "system": platform.system()}
    for package in ("numpy", "scipy", "torch", "jax", "pot", "scikit-learn"):
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            pass
    if "torch" in found:
        import torch
        found["gpu"] = torch.cuda.get_device_name() if torch.cuda.is_available() else "none"
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="run only the scripts whose name contains one of these words")
    parser.add_argument("--small", action="store_true", help="only the short scripts that need no GPU")
    parser.add_argument("--jobs", type=int, default=1, help="scripts at the same time")
    parser.add_argument("--tolerance", type=float, default=0.01, help="relative difference that counts as equal")
    parser.add_argument("--save", type=Path, help="write the new numbers to this file")
    args = parser.parse_args(argv)
    expected = json.loads(EXPECTED.read_text(encoding="utf-8")) if EXPECTED.exists() else {"scripts": {}}
    names = [n for n in scripts() if not args.names or any(word in n for word in args.names)]
    if args.small:
        names = [n for n in names if expected["scripts"].get(n, {"seconds": 99})["seconds"] < 40 and not needs_gpu(n)]
    print("here:    ", environment())
    print("expected:", expected.get("environment"), flush=True)
    results, agree = {"environment": environment(), "scripts": {}}, []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        copy = Path(folder)
        for part in ("src", "examples", "benchmarks"):
            shutil.copytree(ROOT / part, copy / part, ignore=skip)
        names = [n for n in names if n not in ALONE] + (alone := [n for n in names if n in ALONE])
        with ThreadPoolExecutor(args.jobs) as pool:
            done = pool.map(lambda n: run(n, copy), names[:len(names) - len(alone)])
            for name, (code, seconds, found, speed, error) in zip(names, chain(done, (run(n, copy) for n in alone)), strict=True):
                results["scripts"][name] = {"seconds": round(seconds), "numbers": nested(found),
                                            "times faster": [round(r, 2) for r in speed]}
                if code:
                    print(f"FAILED   {name}: {' '.join(error)}", flush=True)
                    continue
                if name not in expected["scripts"]:
                    print(f"new      {name}: {len(found)} numbers in {seconds:.0f} s", flush=True)
                    continue
                same, total, gap, place = compare(numbers(expected["scripts"][name]["numbers"], times=True), found,
                                                  args.tolerance)
                agree.append(same == total)
                status = "same     " if same == total else "differs  "
                print(f"{status}{name}: {same} of {total} numbers agree; largest difference {100 * gap:.2g}% {place if gap else ''}",
                      flush=True)
                documented = expected["scripts"][name].get("times faster", [])
                for (place, fast, slow), here, there in zip(FASTER.get(name, ()), speed, documented, strict=True):
                    print(f"  {'same order' if here > 1 else 'OTHER ORDER'}: in {place}, {fast} is {here:.1f} times faster than {slow} "
                          f"(documentation: {there:.1f})", flush=True)
    print(f"All numbers agree within {100 * args.tolerance:g}% in {sum(agree)} of {len(names)} scripts.")
    if args.save:
        args.save.write_text(json.dumps(results, separators=(",", ":")) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    main()
