# SPDX-License-Identifier: MIT
"""Change one piece of a sliced distance: the reducer, the 1D solver, the quantiles or the projection."""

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
    X, Y = rng.normal(size=(300, 2)), rng.normal(size=(300, 2)) + [1.5, 0]
    Y[:15] = rng.normal(size=(15, 2)) * 0.3 + [0, 12]

    linear = st.Linear()
    distances = {
        "Sliced(Linear(), Mean())": st.Sliced(linear, st.Mean()),
        "reducer: Max()": st.Sliced(linear, st.Max()),
        "projection: Circular()": st.Sliced(st.projections.Circular(), st.Mean()),
        "quantile: TrimmedQuantile(0.1)": st.Sliced(linear, st.Mean(), quantile=st.TrimmedQuantile(0.1)),
        "solver: match 270 of 300 points": st.Sliced(linear, st.Mean(), solver=st.PartialLineSolver(n_matched=270)),
    }
    values = {name: float(distance(X, Y, rng=0)) for name, distance in distances.items()}

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.6), width_ratios=[1, 1.6])
    left.scatter(*X.T, s=8, color=BLUE, label="X")
    left.scatter(*Y.T, s=8, color=ORANGE, label="Y, with 5% far away")
    left.set(title="two clouds")
    left.legend(frameon=False, loc="center")
    bars = right.barh(list(values), list(values.values()), color=GREEN)
    right.bar_label(bars, fmt="%.2f", padding=3)
    right.invert_yaxis()
    right.spines[["top", "right"]].set_visible(False)
    right.set(title="one piece changed at a time", xlabel="distance", xlim=(0, 1.15 * max(values.values())))
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "pieces.png", dpi=130)
    plt.close(fig)
    return {name: round(value, 3) for name, value in values.items()}


if __name__ == "__main__":
    print(main())
