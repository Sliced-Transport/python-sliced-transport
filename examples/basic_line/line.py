# SPDX-License-Identifier: MIT
"""One-dimensional optimal transport: cost, map and plan."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
import sliced_transport as st

BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"


def main(out=HERE / "outputs"):
    rng = np.random.default_rng(0)
    x, y = rng.normal(0, 1, 300), rng.gamma(2, 1, 200) + 3

    result = st.solve_line(x, y, return_plan=True)
    distance = result.cost ** 0.5
    i, j, mass = result.plan.i, result.plan.j, result.plan.w

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
    left.hist(x, 30, density=True, color=BLUE, alpha=0.7, label="x")
    left.hist(y, 30, density=True, color=ORANGE, alpha=0.7, label="y")
    left.set(title="two samples", xlabel="value", ylabel="density")
    left.legend(frameon=False)
    right.scatter(x[i], y[j], s=3000 * mass, color=GREEN)
    right.set(title="the plan: the points are matched in order", xlabel="x", ylabel="matched y")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "line.png", dpi=130)
    plt.close(fig)
    return {"W2": round(float(distance), 3), "pairs": int((mass > 0).sum())}


if __name__ == "__main__":
    print(main())
