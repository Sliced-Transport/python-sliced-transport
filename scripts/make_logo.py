# SPDX-License-Identifier: MIT
"""Draw the PST logo (SVG and PDF) in docs/_static.

The icon is a sliced OT problem: two point clouds, a slicing line, the projections of the points onto
it and the optimal 1D matching of the projected points (computed with the library), drawn as arcs, inside the
circle of directions. The favicon keeps one point of each cloud.
The letters are converted to outlines, so the files need no font.

Usage: python scripts/make_logo.py      (needs matplotlib)
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Arc, Circle, PathPatch
from matplotlib.textpath import TextPath

import sliced_transport as st

THEMES = {"": dict(source="#7A1024", target="#1F7FC4", line="#2F4358", text="#2F4358", sub="#4A6078"),
          "-dark": dict(source="#F0857C", target="#6CB6F0", line="#E3EAF1", text="#F2F6FA", sub="#C3CFDB")}
ANGLE = np.deg2rad(32)
SOURCE = np.array([[-0.64, 0.42], [-0.18, 0.66], [0.27, 0.40]])
TARGET = np.array([[-0.35, -0.42], [0.11, -0.66], [0.64, -0.40]])


def icon(ax, c, source=SOURCE, target=TARGET, bold=1.0):
    e, f = np.array([np.cos(ANGLE), np.sin(ANGLE)]), np.array([-np.sin(ANGLE), np.cos(ANGLE)])

    def at(p):
        return p[0] * e + p[1] * f

    ax.add_patch(Circle((0, 0), 1.03, fill=False, color=c["line"], lw=4.4 * bold, zorder=2))
    ax.plot(*np.array([at((-1.03, 0)), at((1.03, 0))]).T, color=c["line"], lw=3.6 * bold, solid_capstyle="butt",
            zorder=2)
    dashes = (0, (1.5, 0.9)) if bold == 1 else "-"
    for pts, color in ((source, c["source"]), (target, c["target"])):
        for p in pts:
            ax.plot(*np.array([at(p), at((p[0], 0))]).T, color=color, lw=2.6 * bold, ls=dashes, zorder=1)
            ax.add_patch(Circle(at(p), 0.125 * bold, color=color, lw=0, zorder=4))
            ax.add_patch(Circle(at((p[0], 0)), 0.078 * bold, color=color, lw=0, zorder=5))
    plan = st.solve_line(source[None, :, 0], target[None, :, 0], return_plan=True).plan
    for i, j, w in zip(plan.i[0], plan.j[0], plan.w[0]):
        if w > 0:
            s, t = source[i, 0], target[j, 0]
            ax.add_patch(Arc(at(((s + t) / 2, 0)), abs(t - s), 1.25 * abs(t - s), angle=np.rad2deg(ANGLE), theta1=0,
                             theta2=180, color=c["line"], lw=2.6 * bold, zorder=3))


def letters(ax, text, x, y, size, color, weight, lw=0.0):
    path = TextPath((x, y), text, size=size, prop=FontProperties(family="DejaVu Sans", weight=weight))
    ax.add_patch(PathPatch(path, color=color, lw=lw))
    return path.get_extents()


def save(fig, name):
    for ext in ("svg", "pdf") if not name.endswith("-dark") else ("svg",):
        meta = {"Date": None} if ext == "svg" else {"CreationDate": None}
        fig.savefig(ROOT / "docs" / "_static" / f"{name}.{ext}", transparent=True, metadata=meta)
    plt.close(fig)


def canvas(x0, x1, y0, y1, scale=1.0):
    fig = plt.figure(figsize=((x1 - x0) * scale, (y1 - y0) * scale))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
    ax.axis("off")
    return fig, ax


def main():
    plt.rcParams["svg.hashsalt"] = "pst"
    (ROOT / "docs" / "_static").mkdir(exist_ok=True)
    for suffix, c in THEMES.items():
        fig, ax = canvas(-1.12, 1.12, -1.12, 1.12)
        icon(ax, c)
        save(fig, f"pst-icon{suffix}")
        fig, ax = canvas(-1.12, 4.65, -1.12, 1.12)
        icon(ax, c)
        box = letters(ax, "PST", 1.28, -0.22, 1.5, c["text"], "bold")
        sub = TextPath((0, 0), "Python Sliced Transport", size=1, prop=FontProperties(family="DejaVu Sans"))
        size = (box.x1 - box.x0) / sub.get_extents().width
        letters(ax, "Python Sliced Transport", box.x0, -0.68, size, c["sub"], "normal", lw=0.7)
        save(fig, f"pst-logo{suffix}")
    fig, ax = canvas(-1.12, 1.12, -1.12, 1.12)
    icon(ax, THEMES[""], np.array([[-0.42, 0.5]]), np.array([[0.42, -0.5]]), bold=2.0)
    save(fig, "pst-favicon")


if __name__ == "__main__":
    main()
