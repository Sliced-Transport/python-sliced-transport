# SPDX-License-Identifier: MIT
"""The statements of the example pages about other seeds: runs the examples again with these seeds.

The scripts of the examples write the numbers of one run to ``outputs/`` in their folder. This script gives the ones
of the sentences such as "with four other seeds". It needs the packages of the examples, and an NVIDIA GPU for a
reasonable time in ``spherical`` and ``flow``.

Usage::

    python benchmarks/example_seeds.py partial manifold      # some parts, a few minutes each at most
    python benchmarks/example_seeds.py                       # all parts, about half an hour; writes outputs/example_seeds.md
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent / "examples"
sys.path[:0] = [str(HERE.parent / "src"), str(EXAMPLES)]

import sliced_transport as st


def load(path):
    """The module of an example, from its path in ``examples``."""
    path = EXAMPLES / path
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def rerun(path, seeds, *options, file="results.json", out="--out"):
    """The results that an example writes, for every seed."""
    module = load(path)
    for seed in seeds:
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            module.main([*options, "--seed", str(seed), out, folder])
            result = json.loads((Path(folder) / file).read_text(encoding="utf-8"))
        yield result


def span(x, digits=2):
    return f"{min(x):.{digits}f} to {max(x):.{digits}f} (mean {np.mean(x):.{digits}f})"


def mixtures():
    """gaussian_mixtures: seeds 0 to 7."""
    runs = list(rerun("gaussian_mixtures/mixtures.py", range(8)))
    yield "one projection over the exact cost, before the search: " + span([r["optimized_slice"]["start_over_exact"] for r in runs], 3)
    yield "after the search: " + span([r["optimized_slice"]["end_over_exact"] for r in runs], 3)
    yield "exact W_2 to the target after mapping: " + span([r["exact_W2_to_target"]["mapped source"] for r in runs])
    yield "SW_2 between the palettes after the transfer: " + span([r["color_transfer"]["SW2_after"] for r in runs], 3)


def manifold():
    """manifold_data: seeds 1 to 15."""
    runs = [r["sessions"] for r in rerun("manifold_data/manifolds.py", range(1, 16))]
    for name in runs[0]["sliced_distance"]:
        grows = sum(r["sliced_distance"][name][1] > r["sliced_distance"][name][0] for r in runs)
        yield f"{name}: the distance grows for the smallest change in {grows} of {len(runs)} pairs"
    for name in runs[0]["lifted_cost_over_exact"]:
        yield f"{name}: cost of the plan over the exact cost " + span([r["lifted_cost_over_exact"][name] for r in runs])


def partial():
    """partial_matching: seeds 0 to 8."""
    runs = list(rerun("partial_matching/partial.py", range(9)))
    yield f"largest weight kept by a noise point: {100 * max(r['largest_weight_ratio_of_noise'] for r in runs):.2f}%"
    yield f"smallest weight kept by a point of the shape: {100 * min(r['smallest_weight_ratio_of_shape'] for r in runs):.0f}%"


def drift():
    """tabular_drift: seeds 1 to 3."""
    for seed, r in enumerate(rerun("tabular_drift/tabular_drift.py", range(1, 4)), 1):
        rates = r["detection"]["alarm_rates"]
        drifts = [d for d in rates if d != "none"]
        worst = {m: min(rates[d][m]["rate"] for d in drifts) for m in rates["none"]}
        yield f"seed {seed}, lowest detection rate over the four drifts: " + ", ".join(f"{m} {w:.2f}" for m, w in worst.items())


def batches():
    """batch_effect: 80 other seeds (20 to 99), four features."""
    runs = [r["features"]["4"] for r in rerun("batch_effect/batch_effect.py", (20, 40, 60, 80))]
    for bend in runs[0]:
        a, b = (np.mean([r[bend][m]["accuracy"] for r in runs]) for m in ("IDT", "linear OT map"))
        yield f"bend {bend}: accuracy {a:.3f} with IDT, {b:.3f} with the linear map"


def srot():
    """Notebook on sliced regularized OT: five other draws of its data, 13 values of eps / mean(C) from 0.001 to 1."""
    import ot

    for seed in range(1, 6):
        rng = np.random.default_rng(seed)
        noise = 0.25 * rng.standard_normal((2, 30, 2))
        X = np.concatenate([noise[0] + [-1.6, 0.6], noise[1] + [-1.4, -0.9]])
        a = np.concatenate([0.65 * rng.dirichlet(np.ones(30)), 0.35 * rng.dirichlet(np.ones(30))])
        angle, b = rng.uniform(0, 2 * np.pi, 80), np.full(80, 1 / 80)
        Y = 1.1 * np.stack([np.cos(angle), np.sin(angle)], 1) + 0.07 * rng.standard_normal((80, 2)) + [1.0, 0.0]
        C = st.sqeuclidean_cost(X, Y)
        grid, wins, rest = np.geomspace(1e-3, 1, 13), [], []
        for share in grid:
            eps = share * C.mean()
            entropic = np.sum(C * ot.sinkhorn(a, b, C, eps, method="sinkhorn_log", numItermax=50_000, warn=False))
            ours = np.sum(C * st.sliced_regularized_ot(X, Y, a, b, eps=eps, n_projections=50, rng=0, n_iter=50_000,
                                                       return_plan=True)[1])
            wins.append(ours < entropic)
            rest.append(ours / entropic - 1)
        first = max((i + 1 for i, w in enumerate(wins) if not w), default=0)
        more = max(rest[:first], default=0.0)
        yield (f"draw {seed}: SROT has the lower transport cost from {grid[first]:.3f} mean(C) upwards; "
               f"below, its cost is at most {100 * more:.2f}% larger")


def spherical():
    """spherical_density_fitting: seeds 1 to 4."""
    for seed, r in enumerate(rerun("spherical_density_fitting/spherical_flow.py", range(1, 5)), 1):
        final = {name: h[-1]["W2_fit"] for name, h in r["histories"].items()}
        same, new = final.pop("coulomb-fixed"), list(final.values())
        yield (f"seed {seed}: the same circles {same:.3f}, new circles {span(new, 3)}, "
               f"ratio {same / max(new):.1f} to {same / min(new):.1f}")


def flow():
    """gradient_flow: seeds 0 to 2."""
    methods = {"st-mean": "average", "st-mean-step3": "average, step 3", "st-max": "max", "st-energy": "energy weights"}
    module, ratio, steps = load("gradient_flow/flow_3d.py"), {m: [] for m in methods}, {m: [] for m in methods}
    for seed in range(3):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            module.main(["--methods", *methods, "--bench-devices", "--seed", str(seed), "--out", folder])
            header, *rows = (Path(folder) / "results.csv").read_text(encoding="utf-8").splitlines()
        for row in rows:
            r = dict(zip(header.split(","), row.split(","), strict=True))
            ratio[r["method"]].append(float(r["W2_final"]) / float(r["floor"]))
            steps[r["method"]].append(float(r["iters_to_2x_floor"]))
    yield "final distance over the floor, all methods: " + span(sum(ratio.values(), []))
    for m, name in methods.items():
        yield f"{name}: final distance over the floor {span(ratio[m])}, steps {min(steps[m]):.0f} to {max(steps[m]):.0f}"


def monitoring():
    """streaming: the stream as a reference, seeds 1 to 10."""
    module, detected, alarms = load("streaming/streaming.py"), [], []
    for seed in range(1, 11):
        _, values, threshold = module.monitor(60, 300, 5, 50, np.random.default_rng(seed))
        changed = np.array([module.change(t) != (0.0, 1.0) for t in range(60)])
        detected.append(int((values[changed] > threshold).sum()))
        alarms.append(int((values[~changed] > threshold).sum()))
    yield f"changed batches detected, of {changed.sum()}: {detected}; normal batches flagged, of {(~changed).sum()}: {alarms}"


def color():
    """color_transfer, small script: ten random generators."""
    module, after = load("color_transfer/minimal_color_transfer.py"), []
    source, target = (np.asarray(module.Image.open(EXAMPLES / "color_transfer" / "images" / name)) / 255.0
                      for name in ("mountain.jpg", "sunset.jpg"))
    theta = st.SphereIID().sample(100, 3, rng=1, like=source)
    for seed in range(1, 11):
        moved = module.transfer_colors(source, target, steps=10, n_fit=50_000, rng=np.random.default_rng(seed))
        after.append(st.sliced_wasserstein(moved.reshape(-1, 3), target.reshape(-1, 3), theta=theta))
    yield "distance between the colors after the transfer: " + span(after, 4)


def power(repeats=500):
    """two_sample_test, small script: rejection rates at level 0.05, with 199 shuffles."""
    test = load("two_sample_test/minimal_two_sample.py").permutation_test
    reject = np.zeros(3)
    for seed in range(repeats):
        rng = np.random.default_rng([1, seed])
        X, same, shifted, wider = rng.standard_normal((4, 200, 10))
        shifted[:, 0] += 0.3
        reject += [test(X, Y, 199, rng)[2] <= 0.05 for Y in (same, shifted, 1.15 * wider)]
    a, b, c = 100 * reject / repeats
    yield f"{repeats} samples of each kind: rejects {a:.0f}% of the equal pairs, {b:.0f}% of the shifts, {c:.0f}% of the larger spreads"


def chains(pairs=100, draws=1000, rho=0.9, n_perm=199):
    """two_sample_test: pairs of dependent chains with the same distribution, shuffled by single draws or by blocks of 100."""
    from scipy.signal import lfilter
    for d in (2, 5):
        reject = {1: 0, 100: 0}
        for seed in range(pairs):
            rng = np.random.default_rng([2, d, seed])
            noise = rng.standard_normal((2, draws + 200, d)) * np.sqrt(1 - rho ** 2)
            Z = lfilter([1], [1, -rho], noise, axis=1)[:, 200:].reshape(2 * draws, d)
            P = np.asarray(st.Linear()(Z, st.SphereIID().sample(50, d, rng=seed, like=Z)))
            for block in reject:
                groups = np.arange(2 * draws).reshape(-1, block)
                orders = np.stack([np.arange(2 * draws)] + [rng.permutation(groups).ravel() for _ in range(n_perm)])
                costs = [np.mean((np.sort(P[:, o[:draws]]) - np.sort(P[:, o[draws:]])) ** 2) for o in orders]
                reject[block] += np.mean(np.array(costs) >= costs[0] - 1e-12) <= 0.05
        yield f"d = {d}, {pairs} pairs: rejects {reject[1]} with single draws, {reject[100]} with blocks of 100 draws"


PARTS = {f.__name__: f for f in (
    mixtures, manifold, partial, drift, batches, srot, spherical, flow, monitoring, color, power, chains)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parts", nargs="*", help=", ".join(PARTS) + " (default: all, and write the results)")
    names = parser.parse_args(argv).parts
    text = "# The examples with other seeds\n"
    for name in names or PARTS:
        part = PARTS[name]
        text += f"\n## {name}\n\n{part.__doc__.strip()}\n\n"
        print(f"\n{name}", flush=True)
        for row in part():
            print(row, flush=True)
            text += f"- {row}\n"
    if not names:
        (HERE / "outputs" / "example_seeds.md").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
