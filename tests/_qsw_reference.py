# SPDX-License-Identifier: MIT
"""Reference QMC point sets transcribed from the official Quasi-SW code.

Source: https://github.com/khainb/Quasi-SW (``GradientFlow/main_point.py``,
``PointcloudAE/loss/sw_variants.py``), MIT License, Copyright (c) 2024 Khai
Nguyen; paper: K. Nguyen, N. Bariletto, N. Ho, "Quasi-Monte Carlo for 3D
Sliced Wasserstein", ICLR 2024. Only the point-set constructions are kept,
in float64 and with the number of optimization steps as a parameter; the
Euclidean energy variants (torch autograd) check the analytic gradients of
``sliced_transport.samplers._qmc_points``.
"""

import numpy as np
import torch
from scipy.stats import norm


def gaussian_sobol(L, d=3):
    soboleng = torch.quasirandom.SobolEngine(dimension=d, scramble=False)
    theta = soboleng.draw(L, dtype=torch.float64)
    theta = torch.clamp(theta, min=1e-6, max=1 - 1e-6)
    theta = torch.from_numpy(norm.ppf(theta) + 1e-6)
    return (theta / torch.sqrt(torch.sum(theta ** 2, dim=1, keepdim=True))).numpy()


def equal_area_sobol(L):
    soboleng = torch.quasirandom.SobolEngine(dimension=2, scramble=False)
    net = soboleng.draw(L, dtype=torch.float64)
    alpha = net[:, [0]]
    tau = net[:, [1]]
    theta = torch.cat([2 * torch.sqrt(tau - tau ** 2) * torch.cos(2 * np.pi * alpha),
                       2 * torch.sqrt(tau - tau ** 2) * torch.sin(2 * np.pi * alpha), 1 - 2 * tau], dim=1)
    return theta.numpy()


def spiral(L):
    Z = (1 - (2 * np.arange(1, L + 1) - 1) / L).reshape(-1, 1)
    theta1 = np.arccos(Z)
    theta2 = np.mod(1.8 * np.sqrt(L) * theta1, 2 * np.pi)
    return np.concatenate([np.sin(theta1) * np.cos(theta2), np.sin(theta1) * np.sin(theta2), np.cos(theta1)], axis=1)


def _loss(thetas, kind, metric):
    if metric == "l1":
        r = torch.cdist(thetas, thetas, p=1)
        return (1 / (r + 1e-6)).mean() if kind == "coulomb" else -r.mean()
    L = thetas.shape[0]
    diff = thetas[:, None, :] - thetas[None, :, :]
    off = ~torch.eye(L, dtype=torch.bool)
    r = torch.sqrt((diff[off] ** 2).sum(-1))
    return (1 / r).sum() / L ** 2 if kind == "coulomb" else -r.sum() / L ** 2


def energy(L, kind="coulomb", metric="l1", n_iter=2000, init=None):
    """Projected SGD (lr = 1) on the mean pairwise loss from the spiral points (official schedule)."""
    thetas = torch.tensor(spiral(L) if init is None else init, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.SGD([thetas], lr=1)
    for _ in range(n_iter):
        loss = _loss(thetas, kind, metric)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        thetas.data = thetas.data / torch.sqrt(torch.sum(thetas.data ** 2, dim=1, keepdim=True))
    return thetas.detach().numpy()
