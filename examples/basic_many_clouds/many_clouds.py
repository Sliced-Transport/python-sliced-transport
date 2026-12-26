# SPDX-License-Identifier: MIT
"""Compare several point clouds: a table of distances and a map."""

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
    clouds, labels = [], []
    for name, scale, shift in [("round", [1, 1], 0), ("wide", [3, 0.5], 0), ("shifted", [1, 1], 4)]:
        for _ in range(6):
            n = rng.integers(100, 300)
            clouds.append(rng.normal(size=(n, 2)) * scale + shift + rng.normal(size=2) * 0.3)
            labels.append(name)

    D = st.pairwise_sliced_wasserstein(clouds, n_projections=100, rng=0)
    E = st.sliced_wasserstein_embedding(clouds, n_projections=100, rng=0)
    centered = E - E.mean(0)
    position = centered @ np.linalg.svd(centered, full_matrices=False)[2][:2].T

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4))
    picture = left.imshow(D, cmap="Blues")
    left.set(title="distances between the 18 clouds", xticks=[2.5, 8.5, 14.5], yticks=[2.5, 8.5, 14.5])
    left.set_xticklabels(["round", "wide", "shifted"])
    left.set_yticklabels(["round", "wide", "shifted"])
    fig.colorbar(picture, ax=left)
    for name, color, marker in [("round", BLUE, "o"), ("wide", ORANGE, "s"), ("shifted", GREEN, "^")]:
        chosen = np.array(labels) == name
        right.scatter(*position[chosen].T, s=50, color=color, marker=marker, label=name)
    right.set(title="map of the clouds: one point per cloud", xlabel="component 1", ylabel="component 2")
    right.legend(frameon=False)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "clouds.png", dpi=130)
    plt.close(fig)
    same = np.array(labels)[:, None] == np.array(labels)
    return {"largest distance within a group": round(float(D[same].max()), 2),
            "smallest distance between groups": round(float(D[~same].min()), 2)}


if __name__ == "__main__":
    print(main())
