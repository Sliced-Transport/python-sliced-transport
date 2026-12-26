# SPDX-License-Identifier: MIT
"""Reusable matplotlib helpers to draw (sliced) optimal transport plans in 2D.

Self-contained: depends only on numpy and matplotlib, so the file can be copied
into another project. Plans may be given as

- a dense (n, m) array (numpy, or anything ``np.asarray`` accepts, e.g. a CPU
  torch tensor);
- an object with COO fields ``i, j, w`` and sizes ``n, m`` such as
  ``sliced_transport.SlicedPlan`` or an *unbatched* ``sliced_transport.Plan1D`` (duplicates and zero
  entries are fine; they are merged here);
- a tuple ``(i, j, w)``.

Main entry points:

``draw_plan(ax, X, Y, plan, ...)``
    Points of both clouds (area proportional to mass) and one segment
    X[i] -- Y[j] per plan entry, alpha (and optionally width) proportional to
    the entry's mass. Returns a :class:`DrawnPlan` with exactly what was drawn.
``draw_projection(ax, X, Y, theta, plan1d, ...)``
    "Anatomy" of one projection: the projection axis (direction theta, shifted
    beside the data), the projected points on two rails along it, the 1D
    monotone matching between the rails (never crosses) and the induced 2D
    coupling X[i] -- Y[j] (which may cross).
``plan_stats(P, C, P_ref)``
    Cost <P, C>, L1 distance to a reference plan, entropy and the number of
    entries carrying 99% of the mass.

Colors default to the Okabe-Ito colorblind-safe palette (source blue, target
vermillion).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from matplotlib import colors as mcolors
from matplotlib.collections import LineCollection

SOURCE_COLOR = "#0072B2"
TARGET_COLOR = "#D55E00"
PLAN_COLOR = "#2F4358"
AXIS_COLOR = "#009E73"


def _np(x):
    """Array-like (numpy, torch incl. CUDA, jax) -> numpy."""
    if hasattr(x, "detach"):
        x = x.detach().cpu()
    return np.asarray(x)


def plan_coo(plan, n: int | None = None, m: int | None = None):
    """Coalesced COO triplets ``(i, j, w, n, m)`` of a plan (dense, COO object or (i, j, w) tuple).

    Duplicate (i, j) entries are summed and zero-mass entries dropped; output is
    sorted by (i, j). For a tuple, ``n`` and ``m`` default to ``max(index) + 1``.
    """
    if isinstance(plan, tuple):
        i, j, w = (_np(t) for t in plan)
    elif hasattr(plan, "i") and hasattr(plan, "w"):
        if np.ndim(plan.i) != 1:
            raise ValueError("batched Plan1D: select one projection first (see select_slice)")
        i, j, w = _np(plan.i), _np(plan.j), _np(plan.w)
        n, m = plan.n, plan.m
    else:
        P = _np(plan)
        if P.ndim != 2:
            raise ValueError(f"dense plan must have shape (n, m), got {P.shape}")
        n, m = P.shape
        i, j = np.nonzero(P)
        return i, j, P[i, j].astype(float), n, m
    i = i.astype(np.int64).ravel()
    j = j.astype(np.int64).ravel()
    w = w.astype(float).ravel()
    n = int(i.max()) + 1 if n is None else int(n)
    m = int(j.max()) + 1 if m is None else int(m)
    key, inv = np.unique(i * m + j, return_inverse=True)
    ws = np.bincount(inv.ravel(), weights=w, minlength=len(key))
    keep = ws != 0
    return key[keep] // m, key[keep] % m, ws[keep], n, m


def plan_dense(plan, n: int | None = None, m: int | None = None) -> np.ndarray:
    """Dense (n, m) numpy array of a plan given in any accepted form."""
    i, j, w, n, m = plan_coo(plan, n, m)
    P = np.zeros((n, m))
    np.add.at(P, (i, j), w)
    return P


def select_slice(plan1d, l: int):
    """``(i, j, w)`` of projection ``l`` of a batched ``sliced_transport.Plan1D`` (fields of shape (L, K))."""
    return _np(plan1d.i)[l], _np(plan1d.j)[l], _np(plan1d.w)[l]


@dataclass
class DrawnPlan:
    """What :func:`draw_plan` / :func:`draw_projection` put on the axes.

    ``i, j, w`` are the drawn segments (after thresholding); ``dropped_mass`` is
    the plan mass of entries below the drawing threshold (not drawn).
    """

    i: np.ndarray
    j: np.ndarray
    w: np.ndarray
    dropped_mass: float
    collection: LineCollection


def _sizes(w, k, base):
    if w is None:
        return np.full(k, base)
    w = _np(w).astype(float)
    return base * k * w / w.sum()


def draw_points(ax, X, Y, a=None, b=None, *, size=18.0, labels=("source X", "target Y"), zorder=3):
    """Scatter both clouds; marker area proportional to mass (uniform -> ``size``)."""
    X, Y = _np(X), _np(Y)
    kw = dict(edgecolors="white", linewidths=0.4, zorder=zorder)
    ax.scatter(X[:, 0], X[:, 1], s=_sizes(a, len(X), size), c=SOURCE_COLOR, marker="o", label=labels[0], **kw)
    ax.scatter(Y[:, 0], Y[:, 1], s=_sizes(b, len(Y), size), c=TARGET_COLOR, marker="s", label=labels[1], **kw)


def _segment_style(w, wmax, alpha_max, alpha_min, lw, lw_max, color):
    """RGBA colors (alpha ~ mass) and widths (~ mass if lw_max) for segments of mass w."""
    frac = w / wmax if wmax > 0 else np.zeros_like(w)
    rgba = np.tile(mcolors.to_rgba(color), (len(w), 1))
    rgba[:, 3] = alpha_min + (alpha_max - alpha_min) * frac
    widths = lw if lw_max is None else lw + (lw_max - lw) * frac
    return rgba, widths


def draw_plan(ax, X, Y, plan, a=None, b=None, *, color=PLAN_COLOR, alpha_max=0.9, alpha_min=0.0, lw=0.8,
              lw_max=None, min_mass=1e-3, wmax=None, points=True, point_size=18.0, zorder=2) -> DrawnPlan:
    """Draw a coupling between 2D clouds as segments X[i] -- Y[j].

    Parameters
    ----------
    X, Y : (n, 2), (m, 2) arrays.
    plan : dense (n, m), COO object (``sliced_transport.SlicedPlan``, unbatched ``Plan1D``) or (i, j, w).
    a, b : optional point masses (marker area); uniform if None.
    alpha_max, alpha_min : alpha of the heaviest / a vanishing entry (alpha linear in mass).
    lw, lw_max : line width; if ``lw_max`` is given, width grows linearly from ``lw`` to ``lw_max``.
    min_mass : entries with mass < ``min_mass * max entry`` are not drawn (their total is
        returned as ``dropped_mass``). Use 0 to draw everything.
    wmax : mass mapped to ``alpha_max`` (default: the largest entry). Pass the same value
        to several panels to make their alphas comparable.
    """
    X, Y = _np(X), _np(Y)
    i, j, w, _, _ = plan_coo(plan, len(X), len(Y))
    wmax = float(w.max()) if wmax is None else float(wmax)
    keep = w >= min_mass * wmax
    dropped = float(w[~keep].sum())
    i, j, w = i[keep], j[keep], w[keep]
    order = np.argsort(w)
    i, j, w = i[order], j[order], w[order]
    rgba, widths = _segment_style(np.minimum(w, wmax), wmax, alpha_max, alpha_min, lw, lw_max, color)
    segs = np.stack([X[i, :2], Y[j, :2]], axis=1)
    lc = LineCollection(segs, colors=rgba, linewidths=widths, zorder=zorder, capstyle="round")
    ax.add_collection(lc)
    if points:
        draw_points(ax, X, Y, a, b, size=point_size)
    ax.set_aspect("equal")
    ax.autoscale_view()
    return DrawnPlan(i, j, w, dropped, lc)


def draw_projection(ax, X, Y, theta, plan1d, a=None, b=None, *, shift=None, rail_gap=None, color=PLAN_COLOR,
                    alpha_max=0.9, lw_max=2.5, show_drop_lines=True, point_size=18.0) -> DrawnPlan:
    """Anatomy of one projection: projection axis, projected points, 1D matching and induced 2D coupling.

    The 1D coordinates are ``<theta, x>`` (as ``sliced_transport.Linear``). The axis is drawn
    parallel to ``theta`` but shifted by ``shift`` along the normal so that it
    sits beside the data; orthogonal projection onto a parallel line gives the
    same coordinates. Source projections sit on one rail and target
    projections on another (``rail_gap`` apart); ladder rungs between the rails
    are the monotone 1D matching, the segments X[i] -- Y[j] are the 2D coupling
    it induces (width and alpha ~ mass).

    ``plan1d`` is the projection's 1D plan in any form accepted by :func:`plan_coo`
    (e.g. ``select_slice(res.plan, l)`` for ``res = sliced_transport.solve_line(..., return_plan=True)``).
    """
    X, Y = _np(X), _np(Y)
    theta = _np(theta).astype(float)
    theta = theta / np.linalg.norm(theta)
    normal = np.array([-theta[1], theta[0]])
    Z = np.concatenate([X, Y])
    span = np.ptp(Z @ theta)
    if shift is None:
        shift = (Z @ normal).max() + 0.25 * span
    if rail_gap is None:
        rail_gap = 0.12 * span
    u, v = X @ theta, Y @ theta
    base = shift * normal
    px = u[:, None] * theta + base + 0.5 * rail_gap * normal
    py = v[:, None] * theta + base - 0.5 * rail_gap * normal
    lo, hi = min(u.min(), v.min()), max(u.max(), v.max())
    pad = 0.05 * span
    ends = np.array([(lo - pad) * theta + base, (hi + pad) * theta + base])
    ax.plot(ends[:, 0], ends[:, 1], color=AXIS_COLOR, lw=1.2, zorder=1)
    ax.annotate("", xy=ends[1], xytext=ends[1] - 0.08 * span * theta,
                arrowprops=dict(arrowstyle="-|>", color=AXIS_COLOR, lw=1.2))
    if show_drop_lines:
        drops = np.concatenate([np.stack([X, px], 1), np.stack([Y, py], 1)])
        ax.add_collection(LineCollection(drops, colors="0.75", linewidths=0.4, linestyles=":", zorder=0))
    sx, sy = _sizes(a, len(X), point_size * 0.6), _sizes(b, len(Y), point_size * 0.6)
    ax.scatter(px[:, 0], px[:, 1], s=sx, c=SOURCE_COLOR, marker="o", zorder=3, linewidths=0)
    ax.scatter(py[:, 0], py[:, 1], s=sy, c=TARGET_COLOR, marker="s", zorder=3, linewidths=0)
    i, j, w, _, _ = plan_coo(plan1d, len(X), len(Y))
    wmax = float(w.max())
    rgba, widths = _segment_style(w, wmax, alpha_max, 0.15, 0.4, lw_max, color)
    ax.add_collection(LineCollection(np.stack([px[i], py[j]], 1), colors=rgba, linewidths=widths, zorder=2))
    drawn = draw_plan(ax, X, Y, (i, j, w), a, b, color=color, alpha_max=alpha_max, alpha_min=0.15, lw=0.4,
                      lw_max=lw_max, min_mass=0.0, point_size=point_size)
    return drawn


def support_size(P, mass: float = 0.99) -> int:
    """Smallest number of entries carrying a fraction ``mass`` of the total."""
    w = np.sort(plan_dense(P).ravel())[::-1]
    return int(np.searchsorted(np.cumsum(w), mass * w.sum()) + 1)


def plan_stats(P, C, P_ref=None) -> dict:
    """Cost <P, C>, L1 to ``P_ref``, entropy -sum P log P and 99%-mass support size."""
    P = plan_dense(P)
    pos = P[P > 0]
    out = dict(cost=float(np.sum(P * C)), entropy=float(-np.sum(pos * np.log(pos))), support99=support_size(P))
    if P_ref is not None:
        out["l1_to_exact"] = float(np.abs(P - plan_dense(P_ref)).sum())
    return out
