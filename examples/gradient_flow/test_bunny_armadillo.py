# SPDX-License-Identifier: MIT
"""Checks of bunny_armadillo.py on small synthetic meshes (no download; the rendering needs mitsuba)."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bunny_armadillo as B
import matplotlib.pyplot as plt

CUBE = np.array([[x, y, z] for x in (0.0, 1) for y in (0.0, 1) for z in (0.0, 1)])
FACES = np.array([[0, 1, 3], [0, 3, 2], [4, 7, 5], [4, 6, 7], [0, 5, 1], [0, 4, 5], [2, 3, 7], [2, 7, 6], [0, 2, 6],
                  [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def test_samples_lie_uniformly_on_the_surface():
    P = B.sample_surface(CUBE, FACES, 6000, np.random.default_rng(0))
    on_side = np.isclose(P[:, :, None], [0.0, 1.0])
    assert on_side.any((1, 2)).all() and P.min() > -1e-12 and P.max() < 1 + 1e-12
    np.testing.assert_allclose(on_side.mean(0), 1 / 6, atol=0.02)
    Q = B.upright(P * [1, 2, 1])
    assert abs(Q[:, 2].min()) < 1e-12 and abs((Q.max(0) - Q.min(0)).max() - 1.5) < 1e-12


def test_flow_reaches_the_target():
    rng = np.random.default_rng(0)
    X = B.upright(B.sample_surface(CUBE, FACES, 600, rng))
    T = B.upright(B.sample_surface(CUBE * [1, 1, 3], FACES, 1200, rng))
    frames = B.flow(X, T[:600], 300, {10, 300})
    floor = B.w2(T[600:], T[:600])
    assert B.w2(frames[300], T[:600]) < min(1.3 * floor, 0.6 * B.w2(X, T[:600]))
    np.testing.assert_allclose(frames[0], X, rtol=1e-6)


def test_render():
    pytest.importorskip("mitsuba")
    P = B.upright(B.sample_surface(CUBE, FACES, 50, np.random.default_rng(0)))
    image = B.render3d.render(P, np.tile([0.8, 0.1, 0.1], (50, 1)), size=48, spp=8, radius=0.05)
    assert image.shape == (48, 48, 3) and image.dtype == np.uint8 and image.std() > 5


def test_place_and_draw():
    rng = np.random.default_rng(0)
    clouds = [rng.normal(size=(40, 3)), 3 + 2 * rng.normal(size=(30, 3))]
    place = B.render3d.place(clouds, size=1.3, turn=0.7)
    A, C = map(place, clouds)
    both = np.concatenate([A, C])
    assert np.isclose(both[:, 2].min(), 0) and np.isclose(np.ptp(both, axis=0).max(), 1.3)
    ratios = [np.linalg.norm(Q[1:] - Q[:-1], axis=1) / np.linalg.norm(P[1:] - P[:-1], axis=1)
              for P, Q in zip(clouds, (A, C), strict=True)]
    assert np.allclose(np.concatenate(ratios), ratios[0][0])
    fig, ax = plt.subplots()
    B.render3d.draw(ax, C, "tab:blue", plain=True)
    assert len(ax.collections[0].get_offsets()) == 30
    points = place(np.concatenate([np.eye(3), -np.eye(3)]))
    center, radius = place(np.zeros((1, 3)))[0], np.linalg.norm(points[0] - points[3]) / 2
    fig, ax = plt.subplots()
    B.render3d.draw(ax, points, "tab:blue", globe=(center, radius), plain=True)
    assert 0 < len(ax.collections[0].get_offsets()) < 6
    plt.close("all")
