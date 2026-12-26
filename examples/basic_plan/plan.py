# SPDX-License-Identifier: MIT
"""A first transport plan: which point goes to which?"""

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
    X = rng.normal(size=(40, 2)) * 0.4
    angle = rng.uniform(0, 2 * np.pi, 40)
    Y = 2 * np.stack([np.cos(angle), np.sin(angle)], axis=1)

    distance, plan = st.min_swgg(X, Y, n_projections=200, rng=0, return_plan=True)
    P = plan.to_dense()

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4.2))
    for i, j in zip(plan.i, plan.j):
        left.plot(*np.stack([X[i], Y[j]]).T, color="0.45", lw=1.2, zorder=1)
    left.scatter(*X.T, s=28, color=BLUE, label="X")
    left.scatter(*Y.T, s=28, color=ORANGE, marker="s", label="Y")
    left.set(title=f"the plan, distance {distance:.2f}", aspect="equal", xticks=[], yticks=[])
    left.legend(frameon=False, loc="upper right")
    right.imshow(P, cmap="Greens")
    right.set(title="the same plan as a matrix", xlabel="point of Y", ylabel="point of X")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "plan.png", dpi=130)
    plt.close(fig)
    return {"distance": round(float(distance), 3), "pairs": len(plan.w), "total mass": round(float(P.sum()), 6)}


if __name__ == "__main__":
    print(main())
