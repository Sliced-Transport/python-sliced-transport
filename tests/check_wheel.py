# SPDX-License-Identifier: MIT
"""Run by CI against the installed wheel, with numpy and scipy only (not collected by pytest)."""

import sys
from pathlib import Path

import numpy as np

import sliced_transport as st

root = Path(st.__file__).parent
assert "site-packages" in str(root), root
assert (root / "py.typed").exists()
X, Y = np.random.default_rng(0).normal(size=(2, 50, 3)) + np.array([0.0, 1.0])[:, None, None]
distance, plan = st.min_swgg(X, Y, rng=0, return_plan=True)
assert distance >= st.sliced_wasserstein(X, Y, rng=0) > 0
np.testing.assert_allclose(plan.to_dense().sum(1), 1 / 50)
assert st.solve_circle([0.1, 0.9], [0.2, 0.8]).cost > 0
for sampler in (st.GaussianQMC(), st.EnergyQMC()):
    assert st.sliced_wasserstein(X, Y, n_projections=128, sampler=sampler, rng=0) > 0
assert st.gmm.GaussianMixture(np.ones(2) / 2, X[:2], np.stack([np.eye(3)] * 2)).points.shape[0] == 2
assert not {"torch", "jax"} & set(sys.modules)
print("sliced_transport", st.__version__, "works from", root)
