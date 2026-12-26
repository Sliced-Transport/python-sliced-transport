# SPDX-License-Identifier: MIT
r"""Learned slicers: one function whose order of the points gives cheap transport plans, also for new pairs.

A slicer :math:`f: R^d \to R` puts the points of two clouds on a line. The 1D plan between :math:`f(X)` and :math:`f(Y)`
is a coupling of the clouds, and f is trained to make its cost in the original space small. This cost only depends on
the order of the values of f, so it has no useful gradient. The values are perturbed with Gaussian noise, and Stein's
lemma gives the gradient of the average cost with respect to the values. The chain rule gives that of the parameters.

Experimental: the interface may change. PyTorch is imported at the first fit.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from ._options import all_or_nothing
from .backends import get_backend
from .costs import as_cost
from .lifted import as_lifted
from .metric import _lifted_costs
from .plan import lifted_sliced_ot
from .solvers import LineSolver
from .solvers._common import _as_float, _as_seed, _check_points, _prepare_clouds, _unit_weights

Array = Any

__all__ = ["LearnedSlicer"]


def _torch():
    """The torch module, or an error that says how to install it."""
    try:
        import torch
    except ImportError as error:
        raise ImportError('LearnedSlicer needs PyTorch: pip install "sliced-transport[torch]"') from error
    return torch


def _full_precision(fn):
    from .backends._torch import full_precision

    return full_precision(fn)


class LearnedSlicer:
    """A linear or neural network slicer, learned on some pairs of clouds, that gives plans for new pairs.

    Parameters
    ----------
    network : {"mlp", "linear"} or torch.nn.Module
        ``"mlp"``: a linear function plus a network with ReLU units. ``"linear"``: one direction, as in Min-SWGG. A
        module takes points (n, d), centered and scaled, and returns their values (n,) or (n, 1). It is trained
        in place, with the precision and device of the points.
    hidden : tuple of int
        Widths of the hidden layers of ``"mlp"``.
    ground_cost : "euclidean" or callable
        Cost of the original space, as in :func:`~sliced_transport.lifted_sliced_ot`. With the defaults it is
        ``|x - y|^2``.
    cost : float or cost
        Power of the ground cost ``"euclidean"``, and cost of the 1D problems.
    rng : int or generator
        Randomness of the first parameters and of the training, 0 by default. A generator is used once,
        at the first fit.

    Attributes
    ----------
    network : torch.nn.Module
        The network, after the first fit.
    history : numpy array
        Mean cost of the training pairs at regular steps of the last fit, starting with the initial one.

    Notes
    -----
    The clouds can have weights, any numbers of points, and come from NumPy, PyTorch or JAX. The plan is a coupling of
    the two clouds for every slicer, so its cost is an upper bound of the OT cost.

    References
    ----------
    G. Mahey, L. Chapel, G. Gasso, C. Bonet, N. Courty. Fast optimal transport through sliced generalized
    Wasserstein geodesics. NeurIPS 2023, arXiv:2307.01770.

    L. Chapel, R. Tavenard, S. Vaiter. Differentiable generalized sliced Wasserstein plans. NeurIPS 2025,
    arXiv:2505.22049. (Network slicers, and smoothing with Stein's lemma.)

    X. Liu, E. Akbari, R. Diaz Martin, N. NaderiAlizadeh, S. Kolouri. Efficient transferable optimal transport via
    min-sliced transport plans. NeurIPS 2026, arXiv:2511.19741. (One slicer for many pairs, noise on the values,
    minibatches.)

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> rng = np.random.default_rng(0)
    >>> pairs = [(rng.normal(size=(60, 2)), rng.normal(size=(50, 2)) + 3) for _ in range(4)]
    >>> slicer = st.LearnedSlicer("linear").fit(pairs[:3], n_steps=50)
    >>> slicer.plan(*pairs[3]).to_dense().shape
    (60, 50)
    """

    def __init__(self, network="mlp", *, hidden=(64, 64), ground_cost="euclidean", cost=2.0, rng=0) -> None:
        if isinstance(network, str) and network not in ("mlp", "linear"):
            raise ValueError(f"network must be 'mlp', 'linear' or a torch.nn.Module, got {network!r}")
        if not isinstance(network, str) and (isinstance(network, type) or not hasattr(network, "parameters")):
            raise TypeError(f"network must be 'mlp', 'linear' or a torch.nn.Module object, got {network!r}")
        self.network: Any = network
        self._built_in = isinstance(network, str)
        self.hidden = tuple(int(h) for h in hidden)
        self.ground_cost, self.cost, self.rng = as_lifted(ground_cost, cost), as_cost(cost), rng
        self.history: Any = None
        self._center = self._seed = None

    @all_or_nothing
    def fit(self, pairs, *, n_steps=1000, lr=0.01, n_samples=20, noise=(0.5, 0.05), batch_size=None) -> LearnedSlicer:
        """Train the slicer. A second call continues from the current one, for example with new pairs.

        Parameters
        ----------
        pairs : sequence of (X, Y) or (X, Y, a, b)
            The training pairs; ``[(X, Y)]`` for one pair.
        n_steps : int
            Steps of Adam. Every step uses one pair, drawn at random.
        lr : float
            Learning rate at the start; it decreases to 0.
        n_samples : int
            Number of perturbations per step, each used with both signs.
        noise : (float, float)
            Size of the noise at the first and at the last step, relative to the standard deviation of the values.
        batch_size : int, optional
            Use this number of random points of each cloud at every step (all by default).

        Returns
        -------
        LearnedSlicer
            The slicer itself, with the best parameters found for the mean cost of the training pairs.
        """
        torch = _torch()

        if not isinstance(noise, (tuple, list)) or len(noise) != 2:
            raise TypeError(f"noise must be a pair (first, last), such as (0.5, 0.05), got {noise!r}")
        first, last = (float(size) for size in noise)
        if n_steps < 1 or n_samples < 1 or not min(lr, first, last) > 0 or (batch_size is not None and batch_size < 2):
            raise ValueError("need n_steps >= 1, n_samples >= 1, batch_size >= 2, and positive lr and noise")
        pairs = list(pairs)
        if any(not isinstance(pair, (tuple, list)) or len(pair) not in (2, 4) for pair in pairs):
            raise TypeError("pairs must be a list of (X, Y) or (X, Y, a, b); for one pair, pass [(X, Y)]")
        with torch.inference_mode(False), torch.enable_grad():
            return self._fit(torch, pairs, n_steps, lr, n_samples, first, last, batch_size)

    def _fit(self, torch, pairs, n_steps, lr, n_samples, first, last, batch_size):
        pairs = [self._pair(torch, *pair) for pair in pairs]
        for pair in pairs:
            for z, name in zip(pair[:2], "XY"):
                _check_points(get_backend(z), z, name)
        if not pairs:
            raise ValueError("fit needs at least one pair")
        if len({z.shape[1] for pair in pairs for z in pair[:2]}) > 1:
            raise ValueError("all the clouds must have the same dimension")
        if self._center is None:
            self._start(torch, torch.cat([z for pair in pairs for z in pair[:2]]))
        elif pairs[0][0].shape[1] != len(self._center):
            raise ValueError(f"the slicer was fitted in dimension {len(self._center)}, got points of dimension "
                             f"{pairs[0][0].shape[1]}; use a new slicer")
        pairs = [tuple(None if z is None else z.to(self._center) for z in pair) for pair in pairs]
        if not any(p.requires_grad for p in self.network.parameters()):
            raise ValueError("the network has no trainable parameter")
        if self._built_in:
            self.network = copy.deepcopy(self.network)
        before = copy.deepcopy(self.network.state_dict())
        try:
            _full_precision(self._train)(self._center, pairs, n_steps, lr, n_samples, first, last, batch_size)
        except BaseException:
            self.network.load_state_dict(before)
            raise
        finally:
            self.network.eval()
        return self

    def _train(self, center, pairs, n_steps, lr, n_samples, first, last, batch_size):
        """Steps of Adam on the device of ``center``; keeps the best parameters and the history of the mean cost."""
        torch = _torch()
        net, generator = self.network, torch.Generator().manual_seed(self._seed)
        optimizer = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_steps)
        best, best_state, history = math.inf, None, []
        every = max(1, n_steps // 20)
        for step in range(n_steps + 1):
            if step % every == 0 or step == n_steps:
                net.eval()
                history.append(float(np.mean([self._mean_cost(torch, *pair) for pair in pairs])))
                if not math.isfinite(history[0]):
                    raise ValueError("the costs of the training pairs are not finite: check ground_cost, or divide the "
                                     "points by their standard deviation")
                if history[-1] < best:
                    best, best_state = history[-1], copy.deepcopy(net.state_dict())
            if step == n_steps:
                break
            pair = pairs[int(torch.randint(len(pairs), (), generator=generator, device="cpu"))]
            X, Y, a, b = pair if batch_size is None else _minibatch(torch, *pair, batch_size, generator)
            net.train()
            values = self._values(torch.cat([X, Y]))
            values = (values - values.mean()) / values.std().clamp_min(1e-12)
            eps = first * (last / first) ** (step / n_steps)
            with torch.no_grad():
                noise = torch.randn(n_samples, len(values), generator=generator, device="cpu",
                                    dtype=torch.float32).to(values)
                costs = self._costs(X, Y, a, b, torch.cat([values + eps * noise, values - eps * noise]))
                half = (costs[:n_samples] - costs[n_samples:])[:, None] / (2 * eps)
                grad = (half * noise).mean(0) / costs.mean().clamp_min(1e-30)
            optimizer.zero_grad()
            values.backward(grad)
            optimizer.step()
            schedule.step()
        if best_state is None:
            raise ValueError("the costs of the training pairs are not finite")
        optimizer.zero_grad()
        net.load_state_dict(best_state)
        self.history = np.asarray(history)

    def values(self, X):
        """Values f(X) of the points X (n, d), an array (n,) of the library of X, without gradient."""
        if self._center is None:
            raise ValueError("call fit first")
        torch = _torch()

        nx = get_backend(X)
        X = _as_float(nx, X)
        if len(X.shape) != 2 or X.shape[1] != len(self._center):
            raise ValueError(f"X must have shape (n, {len(self._center)}), got {tuple(X.shape)}")

        def evaluate(points):
            with torch.no_grad():
                return self._values(points.to(self._center)).to(points)

        if isinstance(X, torch.Tensor):
            return evaluate(X)
        if hasattr(nx, "host_map"):
            return nx.host_map(lambda z: evaluate(torch.as_tensor(z)).cpu().numpy(), X, X.shape[:1])
        return nx.asarray(evaluate(_tensor(torch, X)).cpu().numpy(), like=X)

    def plan(self, X, Y, a=None, b=None):
        """The plan of a pair, a :class:`~sliced_transport.SlicedPlan`. The weights need the same sum, unlike in fit,
        which divides them by their sums."""
        return self._lift(X, Y, a, b)[1]

    def transport_cost(self, X, Y, a=None, b=None):
        """Cost of :meth:`plan` in the original space, without a root, differentiable in X and Y with the plan fixed."""
        return self._lift(X, Y, a, b)[0]

    def _lift(self, X, Y, a, b):
        nx, X, Y = _prepare_clouds(X, Y, a, b)
        return lifted_sliced_ot(X, Y, a, b, ground_cost=self.ground_cost, cost=self.cost, projection=_Values(self),
                                theta=nx.zeros((1, 1), like=X))

    def _pair(self, torch, X, Y, a=None, b=None):
        nx, X, Y = _prepare_clouds(X, Y, a, b)
        a, b = (_unit_weights(nx, w, Z[:, 0], name) for w, Z, name in ((a, X, "a"), (b, Y, "b")))
        if not isinstance(X, torch.Tensor):
            X, Y, a, b = (None if z is None else _tensor(torch, nx.to_numpy(z)) for z in (X, Y, a, b))
        (X, a), (Y, b) = ((Z, w) if w is None else (Z[w > 0], w[w > 0]) for Z, w in ((X, a), (Y, b)))
        return tuple(None if z is None else z.detach().clone() for z in (X, Y, a, b))

    def _start(self, torch, Z):
        """Center and scale of the points, and the network."""
        center, d = Z.mean(0), Z.shape[1]
        self._seed = _as_seed(get_backend(Z), self.rng)
        if isinstance(self.network, str):
            from ._slicer_network import SlicerNetwork

            with torch.device("meta"):
                network = SlicerNetwork(d, self.hidden if self.network == "mlp" else ())
            network = network.to_empty(device="cpu").float()
            generator = torch.Generator().manual_seed(self._seed)
            with torch.no_grad():
                for layer in network.modules():
                    if isinstance(layer, torch.nn.Linear):
                        for p in layer.parameters():
                            p.uniform_(-layer.in_features ** -0.5, layer.in_features ** -0.5, generator=generator)
            self.network = network
        self.network.to(Z)
        self._center, self._scale = center, (Z - center).std().clamp_min(1e-12)

    def _values(self, Z):
        out = _full_precision(self.network)((Z - self._center) / self._scale)
        if out.shape not in ((len(Z),), (len(Z), 1)):
            raise ValueError(f"the network must return one value per point, got shape {tuple(out.shape)}")
        return out.reshape(-1)

    def _costs(self, X, Y, a, b, values):
        """Costs (S,) in the original space of the plans of ``values`` (S, n + m)."""
        plan = LineSolver(self.cost).solve(values[:, :len(X)], values[:, len(X):], a, b, return_plan=True).plan
        return _lifted_costs(get_backend(X), self.ground_cost, X, Y, plan)

    def _mean_cost(self, torch, X, Y, a, b):
        with torch.no_grad():
            return float(self._costs(X, Y, a, b, self._values(torch.cat([X, Y]))[None])[0])

    def __repr__(self):
        name = self.network if isinstance(self.network, str) else type(self.network).__name__
        if name == "SlicerNetwork":
            name = "linear" if self.network.net is None else "mlp"
        return f"LearnedSlicer({name!r}, ground_cost={self.ground_cost!r})"


class _Values:
    """The values of a slicer as a projection with one projection."""

    topology = "line"

    def __init__(self, slicer):
        self.slicer = slicer

    def param_shape(self, d):
        return (1,)

    def __call__(self, X, theta):
        return self.slicer.values(X)[None]


def _minibatch(torch, X, Y, a, b, size, generator):
    """Random points of the two clouds, with their weights."""
    out = []
    for Z, w in ((X, a), (Y, b)):
        k = torch.randperm(len(Z), generator=generator, device="cpu")[:size].to(Z.device)
        out.append((Z[k], None if w is None else w[k] / w[k].sum()))
    (X, a), (Y, b) = out
    return X, Y, a, b


def _tensor(torch, z):
    """A CPU tensor with a copy of a NumPy array, in the byte order of the machine."""
    return torch.as_tensor(np.array(z, dtype=z.dtype.newbyteorder("=")))
