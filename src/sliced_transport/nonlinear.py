# SPDX-License-Identifier: MIT
r"""Nonlinear Optimal Sliced Wasserstein (OSW) and the observable Wasserstein distance (PyTorch only, experimental).

A map :math:`G = (G_1, ..., G_L): R^d \to R^L` that is 1-Lipschitz from :math:`(R^d, \|.\|_2)` to
:math:`(R^L, \|.\|_2)` gives a lower bound of the squared 2-Wasserstein distance: for the optimal coupling
:math:`\pi` of :math:`(\mu, \nu)`,

.. math::

    \sum_l \mathrm{W}_2^2(G_l \sharp \mu, G_l \sharp \nu) \le \int \|G(x) - G(y)\|_2^2 \, d\pi(x, y)
    \le \mathrm{W}_2^2(\mu, \nu).

The output norm must be the l2 norm: L functions that are 1-Lipschitz one by one can exceed :math:`\mathrm{W}_2^2` by a
factor L. Nonlinear OSW maximizes the left side over a class of such maps with Adam. Two classes are provided:

``"dist"`` (:class:`DistanceToPoint`)
    Distance-to-point functions composed with one contraction,
    :math:`G_l(z) = \min_i \sigma(s_{l,i}) \|A_l z / \|A\|_{op} - a_{l,i}\|`. The map is 1-Lipschitz for every
    parameter value. With one function and :math:`A = I` fixed the value is a lower bound of the observable
    Wasserstein distance (:func:`observable_wasserstein`).
``"net"`` (:class:`LipschitzNet`)
    Networks with GroupSort (MaxMin) activations and orthonormalized layers. In eval mode the output is
    divided by the exact product of the spectral norms of the layers times a safety factor, so the eval-mode map
    is certified 1-Lipschitz. Only eval-mode values are reported.

Training. The data are centred and scaled to unit mean squared norm (the value is scaled back). Every
``check_every`` steps of Adam the value is evaluated in eval mode; a check is calm if the value is at most
``1 + rtol`` times that of the last check that was not calm; training stops after ``patience`` calm checks or at
``max_iter``, and the best parameters are restored. Every value is a lower bound, so several trainings can be run
and the largest value kept:

``"random"`` start
    Random parameters. Models with L > 1 functions are trained progressively: the one-function model first, then
    L - 1 new functions are added and all are trained together.
``"linear"`` start
    The map starts as a linear map found by :func:`sliced_transport.optimize_slices`, so the result is not
    noticeably below the value of this map.

In dimension d > 10 only ``n_nonlinear = 10`` functions are nonlinear by default. They act on the 10 most costly
directions of an orthonormal basis (o-OSW), and the other d - 10 functions are the other directions of the basis.

Each 1D cost is computed by :func:`sliced_transport.sliced_cost_from_projections`, so weights and unequal sample
sizes are handled exactly and the value is differentiable in the points.

This module needs PyTorch and is not imported by ``import sliced_transport``; use
``import sliced_transport.nonlinear``. The API is experimental and may change.

References
----------
K. Nguyen, Optimal Sliced Wasserstein via Slicing Measures (arXiv:2612.38371).

Lopes dos Santos, Mauri, Mio, Needham, arXiv:2605.09916 (the observable Wasserstein distance).
"""

from __future__ import annotations

import copy
import functools
from collections.abc import Callable
from dataclasses import dataclass

try:
    import torch
    from torch import nn
except ImportError as error:
    raise ImportError('sliced_transport.nonlinear needs PyTorch: pip install "sliced-transport[torch]"') from error

from ._options import takes_options_of
from .backends import get_backend
from .backends._torch import full_precision
from .metric import sliced_cost_from_projections
from .optimal import optimize_slices
from .solvers._common import _as_seed, _cast_like, _check_points

__all__ = [
    "DistanceToPoint",
    "GroupSort",
    "LipschitzNet",
    "NonlinearOSWResult",
    "PartialMap",
    "StandardizedMap",
    "nonlinear_osw",
    "observable_wasserstein",
]

_LR_DIST_ANCHORS = 0.15
_LR_DIST_MAP = 0.03
_LR_NET = 1e-3
_LR_MODULE = 1e-3
_BJORCK_ITERS = 20
_STARTS = ("random", "linear")


def _is_double(dtype) -> bool:
    return dtype == torch.float64


def _randn(shape, generator, like, divisor=1.0):
    """Normal draws over ``divisor``, cast and moved like ``like``: the same for every default type and device."""
    draws = torch.randn(*shape, generator=generator, device=generator.device if generator else "cpu",
                        dtype=torch.float32)
    return (draws / divisor).to(like)


def _at_full_precision(forward):
    """``forward(self, X)`` outside ``torch.autocast``, with points in half precision computed in float32."""
    run = full_precision(forward)
    return functools.wraps(forward)(
        lambda self, X: run(self, X.float() if X.dtype in (torch.float16, torch.bfloat16) else X))


class DistanceToPoint(nn.Module):
    r"""L distance-to-point functions composed with one contraction; 1-Lipschitz for every parameter value.

    .. math::

        G_l(z) = \min_{i \le K} \sigma(s_{l,i}) \, \|A_l z / \|A\|_{op} - a_{l,i}\|_2, \qquad A = (A_1; ...; A_L),

    with anchors :math:`a_{l,i} \in R^d`, scales :math:`\sigma(s_{l,i}) \in (0, 1)` and linear maps
    :math:`A_l \in R^{d \times d}`. Since
    :math:`\|G(z) - G(z')\|_2 \le \|A (z - z')\|_2 / \|A\|_{op} \le \|z - z'\|_2`, the map is 1-Lipschitz from l2
    to l2. With one function and the linear map fixed to the identity, G is the projection function of the
    observable Wasserstein distance.

    Parameters
    ----------
    d : int
        Dimension of the points.
    n_functions : int
        Number L of functions.
    n_anchors : int
        Number K of anchors per function.
    train_map : bool, optional
        Whether the linear maps A are trained. Default: ``n_functions > 1``.

    Attributes
    ----------
    linear : parameter (L, d, d)
        The maps A, started at ``I / sqrt(L)``.
    anchors : parameter (L, K, d)
        Started at standard normal points (fixed seed); call :meth:`init_anchors` to place them at sample points.
    log_scales : parameter (L, K)
        The logits s, started at 2.
    """

    def __init__(self, d, n_functions=1, n_anchors=5, train_map=None):
        super().__init__()
        d, L, K = int(d), int(n_functions), int(n_anchors)
        if min(d, L, K) < 1:
            raise ValueError(f"d, n_functions and n_anchors must be positive, got {d}, {L}, {K}")
        self.d, self.n_functions, self.n_anchors = d, L, K
        self.train_map = L > 1 if train_map is None else bool(train_map)
        g = torch.Generator().manual_seed(0)
        self.linear = nn.Parameter((torch.eye(d) / L ** 0.5).expand(L, d, d).clone(), requires_grad=self.train_map)
        self.anchors = nn.Parameter(_randn((L, K, d), g, self.linear))
        self.log_scales = nn.Parameter(torch.full((L, K), 2.0))

    @torch.no_grad()
    def init_anchors(self, Z, generator):
        """Put the anchors at random rows of Z (m, d) and draw the logits ``s ~ 2 + 0.5 N(0, 1)``.

        Parameters
        ----------
        Z : tensor (m, d)
            Sample points, in the coordinates the module is applied to.
        generator : torch.Generator
            CPU generator of the draws.

        Returns
        -------
        DistanceToPoint
            The module itself.
        """
        L, K = self.n_functions, self.n_anchors
        device = generator.device if generator else "cpu"
        idx = torch.randint(Z.shape[0], (L * K,), generator=generator, device=device).to(Z.device)
        self.anchors.copy_(Z[idx].reshape(L, K, self.d))
        self.log_scales.copy_(2.0 + 0.5 * _randn((L, K), generator, self.log_scales))
        return self

    @torch.no_grad()
    def expand(self, n_functions, Z, generator):
        """A new module with the functions of this one, then ``n_functions - L`` new ones (progressive training).

        The new linear maps are close to 0 and the new anchors are at random rows of Z, so the functions already
        trained are changed very little and every new function adds a non-negative term to the value.

        Parameters
        ----------
        n_functions : int
            Number of functions of the new module (larger than that of this one).
        Z : tensor (m, d)
            Sample points for the new anchors.
        generator : torch.Generator
            CPU generator of the draws.

        Returns
        -------
        DistanceToPoint
            The expanded module, with a trainable linear map.
        """
        extra = int(n_functions) - self.n_functions
        if extra < 1:
            raise ValueError(f"n_functions must be larger than {self.n_functions}, got {n_functions}")
        d = self.d
        new = DistanceToPoint(d, extra, self.n_anchors).to(self.anchors).init_anchors(Z, generator)
        out = DistanceToPoint(d, n_functions, self.n_anchors, train_map=True).to(self.anchors)
        small = 1e-3 * _randn((extra, d, d), generator, self.linear) / d ** 0.5
        out.linear.copy_(torch.cat([self.linear, small]))
        out.anchors.copy_(torch.cat([self.anchors, new.anchors]))
        out.log_scales.copy_(torch.cat([self.log_scales, new.log_scales]))
        return out

    @classmethod
    @torch.no_grad()
    def from_linear(cls, A, Z, n_anchors=5):
        """The module equal to ``z -> -A z`` plus a constant on the rows of Z (up to rounding).

        Each function is the distance to an anchor beyond the projected points: ``|R - t| = R - t`` for ``t <= R``.
        The other anchors are on the other side, just too far to be the closest one for any row of Z.

        Parameters
        ----------
        A : tensor (L, d)
            Matrix with operator norm at most 1.
        Z : tensor (m, d)
            Sample points.
        n_anchors : int
            Number of anchors per function.

        Returns
        -------
        DistanceToPoint
        """
        L, d = A.shape
        out = cls(d, L, n_anchors, train_map=True).to(Z)
        norm = torch.linalg.matrix_norm(A, 2).clamp(1e-12, 1.0)
        t = Z @ A.T / norm
        high, low = t.amax(0), t.amin(0)
        out.linear.zero_()
        out.linear[:, 0] = A
        out.anchors.zero_()
        out.anchors[:, 0, 0] = high
        out.anchors[:, 1:, 0] = (2 * low - high)[:, None]
        out.log_scales.fill_(float(torch.logit(norm.double()).clamp_max(12.0)))
        return out

    @_at_full_precision
    def forward(self, Z):
        """Function values (m, L) at the rows of Z (m, d)."""
        L, d = self.n_functions, self.d
        M = self.linear.reshape(L * d, d)
        safety = 1.0 + (1e-6 if _is_double(M.dtype) else 1e-5)
        norm = torch.linalg.eigvalsh(M.T @ M)[-1].clamp_min(1e-30).sqrt() * safety
        U = torch.einsum("nd,led->lne", Z, self.linear / norm)
        D = torch.cdist(U, self.anchors, compute_mode="donot_use_mm_for_euclid_dist")
        return (torch.sigmoid(self.log_scales)[:, None, :] * D).min(2).values.T


class GroupSort(nn.Module):
    """Sort within consecutive groups of ``group_size`` features (``group_size = 2``: MaxMin); 1-Lipschitz in l2."""

    def __init__(self, group_size=2):
        super().__init__()
        self.group_size = int(group_size)

    def forward(self, x):
        if self.group_size == 2:
            a, b = x[..., 0::2], x[..., 1::2]
            return torch.cat([torch.maximum(a, b), torch.minimum(a, b)], dim=-1)
        shape = x.shape
        return torch.sort(x.reshape(*shape[:-1], -1, self.group_size), dim=-1).values.reshape(shape)


def _orthonormal_bjorck(W):
    """The steps ``W <- 1.5 W - 0.5 W W^T W`` from ``W / ||W||_F``; they converge to the closest orthonormal matrix."""
    W = W / (W.norm() + 1e-30)
    tall = W.shape[0] >= W.shape[1]
    for _ in range(_BJORCK_ITERS):
        W = 1.5 * W - 0.5 * (W @ (W.T @ W) if tall else (W @ W.T) @ W)
    return W


def _orthonormal_cholesky(W):
    """Gram-Schmidt on the shorter side, from one Cholesky factorization: a few operations instead of 20 products."""
    if W.shape[0] > W.shape[1]:
        return _orthonormal_cholesky(W.T).T
    S = W @ W.T
    jitter = 10 * torch.finfo(W.dtype).eps * S.diagonal().mean()
    R = torch.linalg.cholesky_ex(S + jitter * torch.eye(len(S), dtype=W.dtype, device=W.device)).L
    return torch.linalg.solve_triangular(R, W, upper=False)


_ORTHONORMAL = {"cholesky": _orthonormal_cholesky, "bjorck": _orthonormal_bjorck}


class _OrthonormalLinear(nn.Module):
    """Linear layer whose weight is orthonormalized at every call."""

    def __init__(self, d_in, d_out, generator=None, orthonormalize="cholesky"):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(d_out))
        self.weight = nn.Parameter(_randn((d_out, d_in), generator, self.bias, d_in ** 0.5))
        self.orthonormalize = orthonormalize

    def weight_hat(self):
        return _ORTHONORMAL[self.orthonormalize](self.weight)


class LipschitzNet(nn.Module):
    """GroupSort (MaxMin) network R^d -> R^L with orthonormalized layers; certified 1-Lipschitz in eval mode.

    In eval mode the output is divided by the exact product of the spectral norms of the layer weights times a
    safety factor (``1 + 1e-12`` in float64, ``1 + 1e-5`` in float32) that covers the round-off of the singular
    values. The eval-mode map is therefore 1-Lipschitz from l2 to l2 whatever the accuracy of the orthonormalization. In
    train mode the layers are taken as orthonormal (bound 1); train-mode outputs carry no guarantee.

    Parameters
    ----------
    d : int
        Dimension of the points.
    n_functions : int
        Number L of outputs.
    depth : int
        Number of linear layers (``depth = 2`` is one hidden GroupSort layer).
    width : int
        Hidden width (even).
    generator : torch.Generator, optional
        CPU generator of the initial weights (the global generator if None).
    orthonormalize : {"cholesky", "bjorck"}
        How the weights are made orthonormal. ``"cholesky"`` is faster, ``"bjorck"`` uses 20 matrix iterations.
    """

    def __init__(self, d, n_functions=1, depth=3, width=64, generator=None, orthonormalize="cholesky"):
        super().__init__()
        d, L, depth, width = int(d), int(n_functions), int(depth), int(width)
        if min(d, L, depth) < 1:
            raise ValueError(f"d, n_functions and depth must be positive, got {d}, {L}, {depth}")
        if width < 2 or width % 2:
            raise ValueError(f"width must be a positive even number, got {width}")
        if orthonormalize not in _ORTHONORMAL:
            raise ValueError(f"orthonormalize must be one of {sorted(_ORTHONORMAL)}, got {orthonormalize!r}")
        self.d, self.n_functions, self.depth, self.width = d, L, depth, width
        self.orthonormalize = orthonormalize
        dims = [d] + [width] * (depth - 1) + [L]
        self.layers = nn.ModuleList([_OrthonormalLinear(dims[k], dims[k + 1], generator, orthonormalize)
                                     for k in range(depth)])
        self.act = GroupSort(2)

    @_at_full_precision
    def forward(self, x):
        """Outputs (m, L) at the rows of x (m, d)."""
        exact = not self.training
        h, bound = x, None
        for k, layer in enumerate(self.layers):
            W = layer.weight_hat()
            if exact:
                s = torch.linalg.matrix_norm(W, ord=2)
                bound = s if bound is None else bound * s
            h = h @ W.T + layer.bias
            if k < len(self.layers) - 1:
                h = self.act(h)
        if exact:
            h = h / (bound * (1.0 + (1e-12 if _is_double(x.dtype) else 1e-5)))
        return h

    @classmethod
    @torch.no_grad()
    def from_linear(cls, A, Z, depth=3, width=64, generator=None, orthonormalize="cholesky"):
        """The network equal to ``z -> A z`` plus a constant on the rows of Z (up to rounding).

        The biases separate the two features of every group, so that GroupSort does not change their order at the
        rows of Z. The network is then linear there, and becomes nonlinear during the training. With ``depth=1`` there
        are no hidden features to complete the rows, so all the singular values of A must be 1.

        Parameters
        ----------
        A : tensor (L, d)
            Matrix with operator norm at most 1.
        Z : tensor (m, d)
            Sample points.
        depth, width : int
            As in the constructor, with ``width >= d + L`` if ``depth > 1``.
        generator : torch.Generator, optional
            CPU generator of the hidden weights.
        orthonormalize : {"cholesky", "bjorck"}
            As in the constructor.

        Returns
        -------
        LipschitzNet
        """
        L, d = A.shape
        out = cls(d, L, depth, width, generator, orthonormalize).to(Z)
        if depth > 1 and out.width < d + L:
            raise ValueError(f"the linear start needs width >= {d + L}, got {out.width}")
        h, M = Z, torch.eye(d, dtype=Z.dtype, device=Z.device)
        for layer in out.layers[:-1]:
            W = layer.weight_hat()
            h, M = h @ W.T, W @ M
            offset = (h[:, 1::2] - h[:, 0::2]).amax(0) / 2
            layer.bias[0::2], layer.bias[1::2] = offset, -offset
            h, M = out.act(h + layer.bias), torch.cat([M[0::2], M[1::2]])
        w, U = torch.linalg.eigh(torch.eye(L, dtype=Z.dtype, device=Z.device) - A @ A.T)
        rest = U * w.clamp_min(0).sqrt()
        if depth > 1:
            last = A @ M.T + rest @ torch.linalg.svd(M)[0][:, d:d + L].T
        else:
            last = A
        out.layers[-1].weight.copy_(last)
        return out

    @torch.no_grad()
    def expand(self, n_functions, generator=None):
        """A new network with the hidden layers of this one and ``n_functions - L`` new output rows.

        The new rows of the last layer are small and random; its orthonormalization makes them full functions of
        the same hidden features (progressive training).

        Parameters
        ----------
        n_functions : int
            Number of outputs of the new network (larger than that of this one).
        generator : torch.Generator, optional
            CPU generator of the draws.

        Returns
        -------
        LipschitzNet
        """
        extra = int(n_functions) - self.n_functions
        if extra < 1:
            raise ValueError(f"n_functions must be larger than {self.n_functions}, got {n_functions}")
        last = self.layers[-1]
        W, bias = last.weight, last.bias
        out = LipschitzNet(self.d, n_functions, self.depth, self.width, generator, self.orthonormalize).to(W)
        for new, old in zip(out.layers[:-1], self.layers[:-1]):
            new.weight.copy_(old.weight)
            new.bias.copy_(old.bias)
        rows = 1e-3 * W.norm() * _randn((extra, W.shape[1]), generator, W)
        out.layers[-1].weight.copy_(torch.cat([W, rows]))
        out.layers[-1].bias.copy_(torch.cat([bias, torch.zeros(extra, dtype=W.dtype, device=W.device)]))
        return out


class PartialMap(nn.Module):
    r"""The map :math:`x \mapsto (H(\Theta_k x), \langle\theta_{k+1}, x\rangle, ..., \langle\theta_d, x\rangle)`.

    It is 1-Lipschitz if H is and the rows of :math:`\Theta` are orthonormal.

    Parameters
    ----------
    map : torch.nn.Module
        The map H, (m, k) -> (m, L).
    basis : tensor (d, d)
        The orthonormal rows.
    k : int
        Number of directions given to H.
    """

    def __init__(self, map, basis, k):
        super().__init__()
        self.map, self.k = map, int(k)
        self.register_buffer("basis", basis.detach().clone())

    @_at_full_precision
    def forward(self, X):
        T = X @ self.basis.T
        return torch.cat([self.map(T[:, :self.k]), T[:, self.k:]], dim=1)


class StandardizedMap(nn.Module):
    """The map ``x -> scale * G((x - center) / scale)`` on raw points.

    It has the Lipschitz constant of ``G``: the division of the inputs by the scale and the multiplication of the
    outputs by the scale cancel.

    Parameters
    ----------
    map : torch.nn.Module
        The map G, (m, d) -> (m, L), on centred and scaled points.
    center : tensor (1, d)
        The centre.
    scale : tensor ()
        The positive scale.
    """

    def __init__(self, map, center, scale):
        super().__init__()
        self.map = map
        self.register_buffer("center", center.detach().clone())
        self.register_buffer("scale", scale.detach().clone())

    @_at_full_precision
    def forward(self, X):
        return self.scale * self.map((X - self.center) / self.scale)


@dataclass(frozen=True, eq=False)
class NonlinearOSWResult:
    """Result of :func:`nonlinear_osw`.

    Attributes
    ----------
    value : tensor ()
        The sum over the L functions of ``W_2^2(G_l # mu, G_l # nu)``, a lower bound of ``W_2^2(mu, nu)`` when the
        model is 1-Lipschitz. Differentiable in X and Y with the model fixed (no gradient reaches its parameters).
    costs : tensor (L,)
        The 1D cost of each function, detached.
    model : StandardizedMap
        The trained map in eval mode. It takes raw points (m, d) and returns (m, L); the centring and the scaling
        are part of it.
    n_iter : int
        Number of steps of the kept training (both stages for progressive training).
    converged : bool
        Whether its (last) training stage stopped by the stopping rule before ``max_iter``.
    trials : tuple of dict
        One entry per training: ``init``, ``lr`` (None for the default), ``value`` and ``n_iter``.
    """

    value: torch.Tensor
    costs: torch.Tensor
    model: nn.Module
    n_iter: int
    converged: bool
    trials: tuple = ()


def _costs(P, Q, a, b):
    """(L,): W_2^2 between the columns of P (n, L) and Q (m, L); each function is a batch of one slice."""
    return sliced_cost_from_projections(P.T[:, None, :], Q.T[:, None, :], a, b, cost=2.0, reduce="mean")


def _value(model, Z, n, a, b):
    """Sum of the 1D costs of the model on the pooled points Z = (X; Y), X the first n rows (one forward)."""
    P = model(Z)
    if P.ndim != 2 or P.shape[0] != Z.shape[0]:
        raise ValueError(f"the model must map (m, d) to (m, L), got shape {tuple(P.shape)} for points of shape "
                         f"{tuple(Z.shape)}; for one function, return (m, 1)")
    return sliced_cost_from_projections(P[:n].T, P[n:].T, a, b, cost=2.0, reduce="mean") * P.shape[1]


def _eval_value(model, Z, n, a, b):
    model.eval()
    with torch.no_grad():
        return float(_value(model, Z, n, a, b))


def _optimizer(model, lr, factory):
    """The optimizer of the trainable parameters with the default learning rates (None if nothing is trainable)."""
    if isinstance(model, DistanceToPoint):
        groups = [dict(params=[model.anchors, model.log_scales], lr=_LR_DIST_ANCHORS if lr is None else lr),
                  dict(params=[model.linear], lr=_LR_DIST_MAP if lr is None else lr)]
    else:
        default = _LR_NET if isinstance(model, LipschitzNet) else _LR_MODULE
        groups = [dict(params=list(model.parameters()), lr=default if lr is None else lr)]
    groups = [dict(g, params=[p for p in g["params"] if p.requires_grad]) for g in groups]
    groups = [g for g in groups if g["params"]]
    return factory(groups) if groups else None


def _train(model, Z, n, a, b, lr, max_iter, check_every, rtol, patience, optimizer=torch.optim.Adam):
    """Optimizer steps until the eval-mode value stops improving; the best parameters are restored.

    Returns ``(value, n_steps, converged)``; the model is left in eval mode.
    """
    opt = _optimizer(model, lr, optimizer)
    best = _eval_value(model, Z, n, a, b)
    if opt is None:
        return best, 0, True
    state, calm, step, mark = copy.deepcopy(model.state_dict()), 0, 0, best
    while calm < patience and step < max_iter:
        model.train()
        k = min(check_every, max_iter - step)
        for _ in range(k):
            loss = -_value(model, Z, n, a, b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        step += k
        v = _eval_value(model, Z, n, a, b)
        if v > best:
            best, state = v, copy.deepcopy(model.state_dict())
        if v > mark * (1 + rtol):
            mark, calm = v, 0
        else:
            calm += 1
    opt.zero_grad(set_to_none=True)
    model.load_state_dict(state)
    model.eval()
    return best, step, calm >= patience


def _weights(w, n, like, name):
    if w is None:
        return None
    w = _cast_like(get_backend(like), w, like)
    if w.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {tuple(w.shape)}")
    return w


def _row_mean(Z, w):
    """Mean over the first axis, weighted by w (n,) if given."""
    return Z.mean(0) if w is None else (w.reshape((-1,) + (1,) * (Z.ndim - 1)) * Z).sum(0) / w.sum()


def _standardize(X, Y, a, b):
    """Centre (1, d) and scale () of the pooled measure (mu + nu) / 2: its mean and root mean squared norm."""
    with torch.no_grad():
        center = 0.5 * (_row_mean(X, a) + _row_mean(Y, b))[None]
        sx, sy = (_row_mean(((Z - center) ** 2).sum(1), w) for Z, w in ((X, a), (Y, b)))
        scale = (0.5 * (sx + sy)).sqrt().clamp_min(1e-12)
    return center, scale


def _random_start(kind, Z, L, progressive, g, train, options):
    """Train from random parameters; progressively for L > 1. Returns ``(model, value, n_steps, converged)``."""
    d = Z.shape[1]
    first = 1 if progressive and L > 1 else L
    if kind == "dist":
        model = DistanceToPoint(d, first, **options).to(Z).init_anchors(Z, g)
    else:
        model = LipschitzNet(d, first, generator=g, **options).to(Z)
    value, steps, converged = train(model)
    if first < L:
        model = model.expand(L, Z, g) if kind == "dist" else model.expand(L, g)
        value, more, converged = train(model)
        steps += more
    return model, value, steps, converged


def _linear_start(kind, Z, A, g, train, options):
    """Train from the linear map A. Returns ``(model, value, n_steps, converged)``."""
    model = (DistanceToPoint.from_linear(A, Z, **options) if kind == "dist"
             else LipschitzNet.from_linear(A, Z, generator=g, **options))
    return (model, *train(model))


def _sorted_basis(Z, n, a, b):
    """The orthonormal basis (d, d) of o-OSW, the most costly directions first."""
    res = optimize_slices(Z[:n], Z[n:], a, b, constraint="orthonormal")
    return res.theta[torch.argsort(res.costs, descending=True)]


def _as_tuple(value):
    return tuple(value) if isinstance(value, (tuple, list)) else (value,)


def _outside_inference_mode(f):
    """Run f(X, Y, a, b, ...), which trains a model, also when it is called in ``torch.inference_mode()``."""
    @functools.wraps(f)
    def run(*args, **kwargs):
        if not torch.is_inference_mode_enabled():
            return f(*args, **kwargs)
        with torch.inference_mode(False), torch.no_grad():
            def copied(z):
                return z.clone() if torch.is_tensor(z) else z

            return f(*map(copied, args), **{name: copied(z) for name, z in kwargs.items()})
    return run


@full_precision
@_outside_inference_mode
def nonlinear_osw(X, Y, a=None, b=None, *, model="net", n_functions=None, n_nonlinear=None, init=_STARTS, n_starts=1,
                  n_anchors=5, depth=3, width=64, orthonormalize="cholesky", optimizer: Callable = torch.optim.Adam,
                  lr=None, max_iter=500, progressive=True, check_every=50, rtol=1e-3, patience=4, rng=0):
    r"""Nonlinear Optimal Sliced Wasserstein: maximize the sum of squared distances over 1-Lipschitz maps.

    The value is the maximum of :math:`\sum_l \mathrm{W}_2^2(G_l \sharp \mu, G_l \sharp \nu)`.

    For every map :math:`G: R^d \to R^L` that is 1-Lipschitz from l2 to l2 the value is a lower bound of
    :math:`\mathrm{W}_2^2(\mu, \nu)`; the maps of ``model="net"`` and ``model="dist"`` have this property by
    construction.
    The model is trained once per start and per learning rate, and the largest value is kept.

    Parameters
    ----------
    X, Y : tensors (n, d), (m, d)
        Support points.
    a, b : tensors (n,), (m,), optional
        Weights with equal total mass (uniform if None).
    model : {"net", "dist"} or torch.nn.Module
        ``"net"``: :class:`LipschitzNet`; ``"dist"``: :class:`DistanceToPoint`. A module mapping (m, d) to (m, L)
        is trained as is, in place, on the centred and scaled points, from its current parameters, with the precision
        and device of the points. The lower bound
        then holds only if the module is 1-Lipschitz from l2 to l2 (in eval mode) for every parameter value; this
        is not checked. ``init``, ``n_starts``, ``progressive`` and ``rng`` have no effect on a module.
    n_functions : int, optional
        Number L of functions of the built-in models, all nonlinear and on the whole space. Default:
        ``min(2 d, 10)`` for d <= 10, and the construction of ``n_nonlinear`` for d > 10.
    n_nonlinear : int, optional
        Make only k < d functions nonlinear. They act on the k most costly directions of the orthonormal basis of
        o-OSW, and the d - k other directions stay linear. Default: 10 if d > 10 and ``n_functions`` is not given.
    init : {"random", "linear"} or tuple of them
        Where the training starts: at random parameters, or at the solution of linear OSW. The default runs both.
    n_starts : int
        Number of random starts (``"random"``).
    n_anchors : int
        Anchors per function (``"dist"``).
    depth, width : int
        Number of linear layers and hidden width (``"net"``). The width used is at least ``2 * L``, and at least
        ``d + L`` for the linear start.
    orthonormalize : {"cholesky", "bjorck"}
        How the layers are made orthonormal (``"net"``), see :class:`LipschitzNet`.
    optimizer : callable
        Called with the parameter groups, it returns a ``torch.optim.Optimizer`` that minimizes. The groups have
        their learning rate.
    lr : float or tuple of floats, optional
        Learning rate of all parameters; the model is trained with each value of a tuple. Default: 1e-3
        (``"net"`` and modules), and 0.15 for the anchors and scales and 0.03 for the linear map (``"dist"``).
    max_iter : int
        Maximum number of steps of each training stage.
    progressive : bool
        For the random starts with L > 1: train the one-function model first, then add L - 1 functions and train
        all of them; each stage has ``max_iter`` steps.
    check_every : int
        Number of steps between two evaluations of the value.
    rtol : float
        A check is calm if the value is at most ``1 + rtol`` times that of the last check that was not calm.
    patience : int
        Training stops after this number of calm checks.
    rng : int or generator
        Randomness of all the draws, which are made on the CPU. An integer, 0 by default, gives the same result at every
        call.

    Returns
    -------
    NonlinearOSWResult
        ``value``, ``costs``, ``model``, ``n_iter``, ``converged``, ``trials``.

    Notes
    -----
    The value is the eval-mode value of the best parameters seen at the checks, on the fitted samples. Its
    gradient in X and Y is taken with the model held fixed. In a loop that needs speed more than a tight bound, use
    one start, such as ``init="linear"``, and fewer steps.

    Examples
    --------
    >>> import torch
    >>> import sliced_transport.nonlinear as nl
    >>> X, Y = torch.randn(200, 3, dtype=torch.float64), torch.randn(200, 3, dtype=torch.float64) + 1.0
    >>> res = nl.nonlinear_osw(X, Y, n_functions=3, width=16, max_iter=10)
    >>> res.model(X).shape
    torch.Size([200, 3])
    """
    if not (torch.is_tensor(X) and torch.is_tensor(Y)):
        raise TypeError("nonlinear_osw is implemented for torch tensors only")
    if X.ndim != 2 or Y.ndim != 2 or X.shape[1] != Y.shape[1]:
        raise ValueError(f"X and Y must have shapes (n, d) and (m, d), got {tuple(X.shape)}, {tuple(Y.shape)}")
    if not X.is_floating_point():
        X = X.to(torch.get_default_dtype())
    elif X.dtype in (torch.float16, torch.bfloat16):
        X = X.float()
    Y = Y.to(X)
    n, d = X.shape
    a, b = _weights(a, n, X, "a"), _weights(b, Y.shape[0], X, "b")
    for Z, name in ((X, "X"), (Y, "Y")):
        if not len(Z):
            raise ValueError(f"{name} has no points, got shape {tuple(Z.shape)}")
        _check_points(get_backend(Z), Z, name)
    max_iter, check_every, patience, n_starts = int(max_iter), int(check_every), int(patience), int(n_starts)
    if max_iter < 0 or check_every < 1 or patience < 1 or n_starts < 1:
        raise ValueError("max_iter must be non-negative; check_every, patience and n_starts positive")
    starts, rates = _as_tuple(init), _as_tuple(lr)
    if not starts or not set(starts) <= set(_STARTS):
        raise ValueError(f"init must be 'random', 'linear' or a tuple of them, got {init!r}")
    if not rates:
        raise ValueError("lr must have at least one value")

    seed = _as_seed(get_backend(X), rng)
    center, scale = _standardize(X, Y, a, b)
    Z = ((torch.cat([X, Y]) - center) / scale).detach()
    wa, wb = (None if w is None else w.detach() for w in (a, b))

    def trainer(points, rate):
        def train(module):
            with torch.enable_grad():
                return _train(module, points, n, wa, wb, rate, max_iter, check_every, rtol, patience, optimizer)
        return train

    fits = []
    if isinstance(model, nn.Module):
        if n_functions is not None or n_nonlinear is not None:
            raise ValueError("n_functions and n_nonlinear are for the built-in models, 'net' and 'dist'")
        model.to(Z)
        initial = copy.deepcopy(model.state_dict())
        for rate in rates:
            model.load_state_dict(initial)
            value, steps, converged = trainer(Z, rate)(model)
            fits.append(("module", rate, (copy.deepcopy(model.state_dict()), value, steps, converged)))
    elif model in ("dist", "net"):
        basis = None
        if n_nonlinear is None and n_functions is None and d > 10:
            n_nonlinear = 10
        if n_nonlinear is not None:
            k = int(n_nonlinear)
            if n_functions is not None or not 1 <= k <= d:
                raise ValueError(f"n_nonlinear must be between 1 and d = {d}, without n_functions, got {n_nonlinear}")
            basis = _sorted_basis(Z, n, wa, wb)
        T = Z if basis is None else Z @ basis[:k].T
        L = (min(2 * d, 10) if n_functions is None else int(n_functions)) if basis is None else k
        if L < 1:
            raise ValueError(f"n_functions must be positive, got {n_functions}")
        if model == "dist":
            options = dict(n_anchors=n_anchors)
        else:
            room = T.shape[1] + L if "linear" in starts else 0
            width = max(int(width), 2 * L, room + room % 2)
            options = dict(depth=depth, width=width, orthonormalize=orthonormalize)
        A = optimize_slices(T[:n], T[n:], wa, wb, n_projections=L, rng=seed).theta if "linear" in starts else None
        for rate in rates:
            train = trainer(T, rate)
            for name in starts:
                for i in range(n_starts if name == "random" else 1):
                    g = torch.Generator().manual_seed(seed + i)
                    fits.append((name, rate, _linear_start(model, T, A, g, train, options) if name == "linear"
                                 else _random_start(model, T, L, progressive, g, train, options)))
    else:
        raise ValueError(f"model must be 'net', 'dist' or a torch.nn.Module, got {model!r}")

    inner, _, steps, converged = max((fit for _, _, fit in fits), key=lambda fit: fit[1])
    linear_part = 0.0
    if isinstance(model, nn.Module):
        model.load_state_dict(inner)
        inner = model
    elif basis is not None:
        inner = PartialMap(inner, basis, k)
        if k < d:
            rest = Z @ basis[k:].T
            linear_part = float(_costs(rest[:n], rest[n:], wa, wb).sum())
    trials = tuple(dict(init=name, lr=rate, value=(fit[1] + linear_part) * float(scale) ** 2, n_iter=fit[2])
                   for name, rate, fit in fits)

    fitted = StandardizedMap(inner, center, scale).eval()
    frozen = {name: p.detach() for name, p in fitted.named_parameters()}
    P, Q = (torch.func.functional_call(fitted, frozen, (T,)) for T in (X, Y))
    if P.ndim != 2 or P.shape[0] != n:
        raise ValueError(f"the model must map (m, d) to (m, L), got an output of shape {tuple(P.shape)}")
    costs = _costs(P, Q, a, b)
    return NonlinearOSWResult(value=costs.sum(), costs=costs.detach(), model=fitted, n_iter=steps,
                              converged=bool(converged), trials=trials)


_NOT_OBSERVABLE = ("model", "n_functions", "n_nonlinear", "init", "depth", "width", "orthonormalize",
                   "progressive")


@takes_options_of(nonlinear_osw, *_NOT_OBSERVABLE)
def observable_wasserstein(X, Y, a=None, b=None, **kw):
    """Observable Wasserstein distance (squared), searched over minima of ``n_anchors`` distances to points.

    The value ``max_f W_2^2(f # mu, f # nu)`` over ``f(z) = min_i sigma(s_i) ||z - a_i||`` is a lower bound of the
    squared observable Wasserstein distance (Lopes dos Santos, Mauri, Mio, Needham, arXiv:2605.09916), which takes all
    the 1-Lipschitz functions, and so of ``W_2^2(mu, nu)``.

    Parameters
    ----------
    X, Y : tensors (n, d), (m, d)
        Support points.
    a, b : tensors (n,), (m,), optional
        Weights with equal total mass (uniform if None).
    **kw
        Keyword arguments of :func:`nonlinear_osw` except those of its networks
        (e.g. ``n_anchors``, ``n_starts``, ``max_iter``, ``lr``, ``rng``).

    Returns
    -------
    NonlinearOSWResult
        With L = 1 function.
    """
    for name in _NOT_OBSERVABLE:
        if name in kw:
            raise TypeError(f"observable_wasserstein does not take {name}; use nonlinear_osw")
    return nonlinear_osw(X, Y, a, b, model="dist", n_functions=1, init="random", **kw)
