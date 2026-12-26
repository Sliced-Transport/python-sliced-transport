# SPDX-License-Identifier: MIT
"""A first sliced Wasserstein distance between two point clouds."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
import sliced_transport as st

BLUE, ORANGE = "#0072B2", "#D55E00"


def main(out=HERE / "outputs"):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2)) * [1.5, 0.5]
    Y = rng.normal(size=(400, 2)) * [0.5, 1.0] + [3, 1]

    distance = st.sliced_wasserstein(X, Y, n_projections=200, rng=0)

    angles = np.array([0, 60, 120])
    theta = np.stack([np.cos(np.radians(angles)), np.sin(np.radians(angles))], axis=1)
    x, y = st.Linear()(X, theta), st.Linear()(Y, theta)
    each = st.solve_line(x, y).cost ** 0.5

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    axes[0].scatter(*X.T, s=8, color=BLUE, label="X")
    axes[0].scatter(*Y.T, s=8, color=ORANGE, label="Y")
    axes[0].set(title=f"SW = {distance:.2f}", aspect="equal", ylim=(-5, 4.5))
    axes[0].legend(frameon=False, loc="lower left", ncols=2)
    for l, ax in enumerate(axes[1:]):
        ax.hist(x[l], 30, density=True, color=BLUE, alpha=0.7)
        ax.hist(y[l], 30, density=True, color=ORANGE, alpha=0.7)
        ax.set(title=f"direction {angles[l]}°: distance {each[l]:.2f}", yticks=[], xlabel="projected points")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "distance.png", dpi=130)
    plt.close(fig)
    return {"SW": round(float(distance), 3), "directions": each.round(3).tolist()}


if __name__ == "__main__":
    print(main())
