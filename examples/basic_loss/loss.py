# SPDX-License-Identifier: MIT
"""The sliced Wasserstein distance as a training loss in PyTorch."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
import sliced_transport as st

BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"


def main(out=HERE / "outputs"):
    generator = torch.Generator().manual_seed(0)
    angle = 2 * torch.pi * torch.rand(300, generator=generator)
    target = torch.stack([torch.cos(angle), torch.sin(angle)], dim=1)
    x = (0.3 * torch.randn(300, 2, generator=generator)).requires_grad_()

    optimizer = torch.optim.Adam([x], lr=0.02)
    losses, pictures = [], {}
    for step in range(201):
        optimizer.zero_grad()
        loss = st.sliced_cost(x, target, n_projections=50, rng=generator)
        loss.backward()
        if step in (0, 20, 200):
            pictures[step] = x.detach().clone()
        optimizer.step()
        losses.append(float(loss.detach()))

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
    for ax, (step, points) in zip(axes, pictures.items()):
        ax.scatter(*target.T, s=8, color=ORANGE, label="target")
        ax.scatter(*points.T, s=8, color=BLUE, label="x")
        ax.set(title=f"step {step}", aspect="equal", xticks=[], yticks=[], xlim=(-1.3, 1.3), ylim=(-1.7, 1.3))
    axes[0].legend(frameon=False, loc="lower center", ncols=2)
    axes[3].semilogy(losses, color=GREEN, lw=2)
    axes[3].set(title="loss", xlabel="step")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "loss.png", dpi=130)
    plt.close(fig)
    return {"first loss": round(losses[0], 4), "last loss": round(losses[-1], 6)}


if __name__ == "__main__":
    print(main())
