# SPDX-License-Identifier: MIT
"""Features whose reference tests need torch, checked with NumPy alone (the CI job without torch and jax)."""

import numpy as np
import pytest

import sliced_transport as st

RNG = np.random.default_rng(0)
X, Y = RNG.normal(size=(20, 2)), RNG.normal(size=(15, 2)) + 1
A, B = RNG.dirichlet(np.ones(20)), RNG.dirichlet(np.ones(15))


@pytest.mark.parametrize("solve", [st.sliced_regularized_ot, st.sparse_sliced_regularized_ot])
def test_regularized_plans_have_the_right_marginals(solve):
    value, plan = solve(X, Y, A, B, eps=0.5, n_projections=20, rng=0, n_iter=5000, tol=1e-10, return_plan=True)
    assert np.isfinite(value)
    plan = plan.to_dense() if hasattr(plan, "to_dense") else np.asarray(plan)
    np.testing.assert_allclose(plan.sum(1), A, atol=1e-7)
    np.testing.assert_allclose(plan.sum(0), B, atol=1e-7)
    assert (plan >= 0).all()


def test_convolution_of_images():
    images, others = RNG.normal(size=(6, 3, 16, 16)), RNG.normal(size=(6, 3, 16, 16)) + 0.5
    value = st.convolution_sliced_wasserstein(images, others, n_projections=20, rng=0)
    assert np.isfinite(value) and value > 0
    assert st.convolution_sliced_wasserstein(images, images[::-1], n_projections=20, rng=0) == pytest.approx(0, abs=1e-7)
    sliced = st.Sliced(st.projections.Convolution(), n_projections=20)
    assert sliced(images, others, rng=0) == pytest.approx(value)


def test_no_array_library_is_imported():
    import os
    import subprocess
    import sys
    from pathlib import Path
    code = "import sys, sliced_transport; print('torch' in sys.modules or 'jax' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={**os.environ, "PYTHONPATH": str(Path(st.__file__).parents[1])})
    assert out.stdout.strip() == "False"


@pytest.mark.parametrize("call", ["st.nonlinear", "st.LearnedSlicer().fit([(np.eye(3), np.eye(3))])"])
def test_missing_torch_says_how_to_install_it(call):
    import os
    import subprocess
    import sys
    from pathlib import Path
    code = f"import sys; sys.modules['torch'] = None; import numpy as np, sliced_transport as st; {call}"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": str(Path(st.__file__).parents[1])})
    assert out.returncode == 1 and "sliced-transport[torch]" in out.stderr
