# SPDX-License-Identifier: MIT
"""Do two samples come from the same distribution? A permutation test with the sliced Wasserstein distance.

If they do, shuffling the points between the two samples changes nothing. We compare the distance between the samples
with the distances after many shuffles.

Usage: python minimal_two_sample.py [--quick]
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sliced_transport as st


def permutation_test(X, Y, n_shuffles, rng):
    """Distance between X and Y, distances after shuffles, and the p-value."""
    Z = np.concatenate([X, Y])
    theta = st.SphereIID().sample(100, Z.shape[1], rng=0, like=Z)
    shuffles = [rng.permutation(len(Z)) for _ in range(n_shuffles)]
    A = np.stack([Z[s[:len(X)]] for s in shuffles])
    B = np.stack([Z[s[len(X):]] for s in shuffles])
    observed = float(st.sliced_wasserstein(X, Y, theta=theta))
    shuffled = np.asarray(st.sliced_wasserstein(A, B, theta=theta))
    p_value = (1 + np.sum(shuffled >= observed)) / (1 + n_shuffles)
    return observed, shuffled, p_value


def main(quick=False, out=HERE / "outputs"):
    """One test on two equal distributions and one on two different ones."""
    rng = np.random.default_rng(0)
    n, d, n_shuffles = 200, 10, 99 if quick else 999
    X = rng.standard_normal((n, d))
    same = rng.standard_normal((n, d))
    shifted = rng.standard_normal((n, d)) + 0.3 * np.eye(d)[0]
    wider = 1.15 * rng.standard_normal((n, d))

    results = {name: permutation_test(X, Y, n_shuffles, rng)
               for name, Y in (("same distribution", same), ("shift of 0.3", shifted), ("spread x 1.15", wider))}
    for name, (observed, _, p_value) in results.items():
        print(f"{name}: distance {observed:.4f}, p-value {p_value:.3f}")
    plot(results, out)
    return {name: r[2] for name, r in results.items()}


def plot(results, out):
    """Distances after shuffles (histogram) and the observed distance (line)."""
    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 3.4), sharex=True, sharey=True)
    for ax, (name, (observed, shuffled, p_value)) in zip(axes, results.items()):
        ax.hist(shuffled, bins=30, color="#9CC4E4", label="after a shuffle")
        ax.axvline(observed, color="#D55E00", lw=2.5, label="observed")
        ax.set(title=f"{name}: p = {p_value:.3f}", xlabel="sliced Wasserstein distance", yticks=[],
               xticks=[0.15, 0.2, 0.25])
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "minimal.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="small smoke test, written to outputs/quick")
    args = parser.parse_args()
    main(args.quick, HERE / "outputs" / ("quick" if args.quick else ""))
