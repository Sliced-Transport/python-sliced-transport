# SPDX-License-Identifier: MIT
"""Precision for close points, large penalties and degenerate problems, against values known in closed form."""

import math

import numpy as np
import pytest

import sliced_transport as st


def _kl(a):
    return a * math.log(a) - a + 1


@pytest.mark.parametrize("rho", [(np.inf, 10.0), (10.0, np.inf)])
def test_unbalanced_with_one_forced_plan(rho):
    rng = np.random.default_rng(0)
    for _ in range(40):
        x, y, mass = rng.normal(), rng.normal(), rng.uniform(0.1, 2.0)
        cloud, single = (np.array([[x], [x + 1]]), np.array([mass / 4, mass * 3 / 4])), (np.array([[y]]), np.array([1.0]))
        (X, a), (Y, b) = (cloud, single) if rho[0] == np.inf else (single, cloud)
        value = st.sliced_unbalanced_ot(X, Y, a, b, reg_m=rho, theta=np.ones((1, 1)))
        move = mass * ((x - y) ** 2 + 3 * (x + 1 - y) ** 2) / 4
        np.testing.assert_allclose(value, move + 10 * _kl(mass), rtol=1e-9)


def test_unbalanced_with_many_projections_of_two_points():
    X, Y = np.array([[-1.3, 0.2]]), np.array([[-1.1, 0.4]])
    theta = np.random.default_rng(0).normal(size=(200, 2))
    theta /= np.linalg.norm(theta, axis=1, keepdims=True)
    value = st.sliced_unbalanced_ot(X, Y, np.array([0.2]), np.array([1.0]), reg_m=(np.inf, 10.0), theta=theta)
    np.testing.assert_allclose(value, 0.2 * np.mean(((X - Y) @ theta.T) ** 2) + 10 * _kl(0.2), rtol=1e-9)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_partial_with_a_large_penalty(dtype):
    x, y = np.random.default_rng(0).normal(size=(2, 49, 1)).astype(dtype)
    theta = np.ones((1, 1), dtype)
    full = st.sliced_cost(x, y, theta=theta)
    np.testing.assert_allclose(st.sliced_partial_ot(x, y, penalty=1e6, theta=theta), full, rtol=1e-4)
    value, _ = st.lifted_partial_ot(x, y, penalty=1e6, theta=theta)
    np.testing.assert_allclose(value, full, rtol=1e-4)


@pytest.mark.parametrize("angle", [1e-7, 1e-4, 0.3, math.pi - 1e-3])
def test_sphere_geodesic(angle):
    for dtype in (np.float32, np.float64):
        x = np.array([[0.0, 0.0, 1.0]], dtype)
        y = np.array([[math.sin(angle), 0.0, math.cos(angle)]], dtype)
        np.testing.assert_allclose(st.lifted.SphereGeodesic(1.0)(x, y), angle, rtol=1e-6)
    assert st.lifted.SphereGeodesic(1.0)(x, x)[0] == 0.0
    np.testing.assert_allclose(st.lifted.SphereGeodesic(1.0)(x, -x), math.pi)


def test_stereographic_near_the_pole():
    projection = st.projections.Stereographic(pole=[0.0, 0.0, 1.0])
    for angle in (1e-5, 3e-4, 1e-2):
        X = np.array([[-math.sin(angle), 0.0, math.cos(angle)]], np.float32)
        u = projection(X, np.array([[1.0, 0.0, 0.0]], np.float32))
        np.testing.assert_allclose(u, -(1 - angle / math.pi), rtol=1e-6)
