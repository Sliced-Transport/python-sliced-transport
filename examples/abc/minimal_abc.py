# SPDX-License-Identifier: MIT
"""Bayesian inference without a likelihood, in a few lines: keep the simulations that look like the data.

The data are 100 points of N(mu, I) in the plane, and mu is unknown. We draw many values of mu from the prior, simulate
a dataset for each, and keep the values whose dataset is closest to the observed one in sliced Wasserstein distance.

Usage: python minimal_abc.py [--quick]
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


def distances(observed, simulated):
    """Sliced Wasserstein distance from the observed dataset (n, d) to each simulated one (N, n, d)."""
    theta = st.SphereIID().sample(50, observed.shape[1], rng=0, like=observed)
    return st.sliced_wasserstein(observed, simulated, theta=theta, chunk_size=5)


def main(quick=False, out=HERE / "outputs"):
    """Simulate, compare, keep the closest; then compare with the exact posterior."""
    rng = np.random.default_rng(0)
    n, n_sims, keep = 100, 2_000 if quick else 40_000, 40 if quick else 200
    truth = np.array([1.0, -0.5])
    observed = truth + rng.standard_normal((n, 2))

    mu = 3 * rng.standard_normal((n_sims, 2))
    simulated = mu[:, None] + rng.standard_normal((n_sims, n, 2))
    accepted = mu[np.argsort(distances(observed, simulated))[:keep]]

    variance = 1 / (n + 1 / 9)
    exact = variance * n * observed.mean(0) + variance**0.5 * rng.standard_normal((2000, 2))
    print(f"posterior mean: exact {exact.mean(0).round(3)}, accepted {accepted.mean(0).round(3)}")
    print(f"posterior standard deviation: exact {variance**0.5:.3f}, accepted {accepted.std(0).mean():.3f}")
    plot(mu, accepted, exact, truth, out)
    return exact, accepted


def plot(mu, accepted, exact, truth, out):
    """Prior and accepted values, then a zoom on the accepted values and the exact posterior."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4.2))
    left.scatter(*mu[:3000].T, s=3, color="0.75", label="prior")
    left.scatter(*accepted.T, s=8, color="#0072B2", label="accepted")
    right.scatter(*exact.T, s=5, color="#D55E00", alpha=0.25, lw=0, label="exact posterior")
    right.scatter(*accepted.T, s=12, color="#0072B2", label="accepted")
    for ax, title in ((left, "all simulations"), (right, "zoom")):
        ax.plot(*truth, "*", ms=12, color="#F0C000", mec="0.3", label="true mean")
        ax.set(xlabel="first mean", ylabel="second mean", title=title, aspect="equal")
        legend = ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=3, frameon=False)
        legend.legend_handles[0].set(alpha=1, sizes=[25])
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "minimal.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="small smoke test, written to outputs/quick")
    args = parser.parse_args()
    main(args.quick, HERE / "outputs" / ("quick" if args.quick else ""))
