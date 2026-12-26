# SPDX-License-Identifier: MIT
import numpy as np
from small_pairs import bounds, circle_pair, crossing_pair, gaussian_pair, main, triangle_pair


def test_gaussian_pair_needs_two_orthogonal_projections():
    b = bounds(*gaussian_pair(400))
    assert b["max-SW"] < b["orthogonal projections"] <= b["W2 squared"] + 1e-9


def test_triangle_needs_three_directions():
    b = bounds(*triangle_pair())
    np.testing.assert_allclose([b["W2 squared"], b["max-SW"], b["orthogonal projections"]], [1, 0.5, 0.5])
    assert 0.98 < b["OSW"] <= 1 + 1e-9


def test_crossing_pair_needs_two_projections():
    b = bounds(*crossing_pair())
    np.testing.assert_allclose([b["W2 squared"], b["max-SW"], b["orthogonal projections"]], [160, 144, 160])


def test_circle_needs_a_nonlinear_projection():
    b = bounds(*circle_pair())
    np.testing.assert_allclose([b["W2 squared"], b["best radius"]], [0.1, 0.1])
    assert b["OSW"] < 0.02


def test_script_writes_the_figure():
    main(["--quick"])
