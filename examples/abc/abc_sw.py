# SPDX-License-Identifier: MIT
"""Sliced-Wasserstein approximate Bayesian computation (SW-ABC, Nadjahi et al. 2020).

Rejection ABC where the discrepancy between the observed dataset and a
simulated dataset is a sliced Wasserstein distance between the two empirical
measures (no summary statistics). Compared discrepancies:

- ``sw``      : SW_2 with the mean reducer (``sliced_transport.sliced_cost``, reduce="mean");
- ``maxsw``   : max over the same L random projections (reduce="max"; no direction
                optimization, so this is a random-projection approximation of max-SW);
- ``ebsw``    : energy-based SW (reduce="softmax", softmax projection weights);
- ``wass``    : exact W_2 via ``ot.emd2`` (CPU loop, only on a smaller budget);
- ``summary`` : classical ABC on standardized summary statistics.

Models:

- ``gaussian``: x_i ~ N(mu, sigma2 I_2), conjugate normal-inverse-gamma prior,
  so the exact posterior over (mu1, mu2, sigma2) is known;
- ``gk``      : bivariate g-and-k distribution (intractable likelihood), known
  ground-truth (A, B, g, k) = (3, 1, 2, 0.5), correlation rho = 0.5 known.

Discrepancies for all simulated datasets are computed in batches: one PST call takes the
observed dataset and a batch of simulations (default, ``--batch batch``). The same values come from
the batched 1D solver ``sliced_transport.solve_line`` called directly (``--batch manual``), or from a Python
loop (``--batch loop``, reference). The L projection directions are drawn once and shared
by all simulations (common random numbers), so distances are comparable.

``minimal_abc.py`` is a short version that shows the idea.

Run ``python abc_sw.py --quick`` for a < 30 s smoke test and ``python abc_sw.py``
for the full experiment (outputs in ``outputs/``).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import ot
from scipy.stats import gaussian_kde

import sliced_transport as st

METHODS = ("sw", "maxsw", "ebsw", "wass", "summary")
NAMES = {"sw": "SW", "maxsw": "Max-SW", "ebsw": "EBSW", "wass": "exact $W_2$", "summary": "summaries"}
SOT_REDUCERS = {"sw": "mean", "maxsw": "max", "ebsw": "softmax"}
COLORS = {"sw": "#0072B2", "maxsw": "#E69F00", "ebsw": "#009E73", "wass": "#D55E00", "summary": "#CC79A7",
          "exact": "0.5"}
LINES = {"sw": dict(lw=7, ls="-"), "maxsw": dict(lw=2.6, ls="-"), "ebsw": dict(lw=2.6, ls="--"),
         "wass": dict(lw=2.6, ls="-"), "summary": dict(lw=2.6, ls="-.")}
MARKERS = {"sw": "o", "maxsw": "s", "ebsw": "^", "wass": "D", "summary": "v"}
FIGURE_STYLE = {"font.size": 13, "axes.titlesize": 14, "legend.fontsize": 13}

MATH = {"mu1": r"$\mu_1$", "mu2": r"$\mu_2$", "sigma2": r"$\sigma^2$", "A": "$A$", "B": "$B$", "g": "$g$", "k": "$k$",
        "w2_exact": "$W_2$ to the exact posterior", "mean_err": "error of the posterior mean", "rmse": "RMSE",
        "cover90": "coverage of the 90% intervals"}
MODEL_TITLES = {"gaussian": "Gaussian", "gk": "g-and-k"}

DEFAULTS = {
    "gaussian": dict(full=dict(n_sims=200_000, n_obs=100, reps=20, n_wass=4_000, reps_wass=20, q=0.001, k_curve=100),
                     quick=dict(n_sims=4_000, n_obs=50, reps=3, n_wass=400, reps_wass=1, q=0.02, k_curve=20)),
    "gk": dict(full=dict(n_sims=100_000, n_obs=200, reps=10, n_wass=3_000, reps_wass=10, q=0.002, k_curve=100),
               quick=dict(n_sims=8_000, n_obs=100, reps=2, n_wass=400, reps_wass=1, q=0.01, k_curve=20)),
}
K_MATCHED = 40
PMC = dict(full=dict(n_gen=10, pop=500, reps=10), quick=dict(n_gen=4, pop=100, reps=1))
PMC_METHODS = ("sw", "summary")
CURVE_QUANTILES = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def cuda_generator(seed, device):
    return torch.Generator(device=device).manual_seed(int(seed))


def standardized_distance(s_obs, S, scale):
    """Euclidean distance between summaries scaled by a per-coordinate scale (MAD over the table)."""
    return torch.linalg.vector_norm((S - s_obs) / scale, dim=-1)


def mad_scale(S):
    med = S.median(dim=0).values
    mad = (S - med).abs().median(dim=0).values
    return torch.where(mad > 0, mad, torch.ones_like(mad))


class GaussianNIG:
    """x_i ~ N(mu, sigma2 I_d), prior sigma2 ~ InvGamma(a0, b0), mu | sigma2 ~ N(m0, sigma2 / kappa0 I_d)."""

    name = "gaussian"
    param_names = ("mu1", "mu2", "sigma2")

    def __init__(self, d=2, m0=0.0, kappa0=0.25, a0=3.0, b0=2.0):
        self.d, self.m0, self.kappa0, self.a0, self.b0 = d, m0, kappa0, a0, b0

    def sample_prior(self, N, rng):
        sigma2 = 1.0 / rng.gamma(self.a0, 1.0 / self.b0, size=N)
        mu = self.m0 + rng.standard_normal((N, self.d)) * np.sqrt(sigma2 / self.kappa0)[:, None]
        return np.column_stack([mu, sigma2])

    def log_prior(self, params):
        """Log NIG prior density (up to a constant) of params (N, d + 1); -inf unless sigma2 > 0."""
        mu, s2 = params[:, : self.d], params[:, self.d]
        out = np.full(len(params), -np.inf)
        ok = s2 > 0
        s2o = s2[ok]
        out[ok] = (-(self.a0 + 1) * np.log(s2o) - self.b0 / s2o - 0.5 * self.d * np.log(s2o)
                   - 0.5 * self.kappa0 * ((mu[ok] - self.m0) ** 2).sum(1) / s2o)
        return out

    def simulate(self, params, n, gen):
        """params (B, d + 1) tensor -> datasets (B, n, d)."""
        B = params.shape[0]
        z = torch.randn((B, n, self.d), generator=gen, device=params.device, dtype=params.dtype)
        return params[:, None, : self.d] + params[:, None, self.d:].sqrt() * z

    def summaries(self, x):
        """Sufficient statistics (sample mean, log pooled variance), shape (B, d + 1)."""
        xbar = x.mean(dim=1)
        s2 = ((x - xbar[:, None]) ** 2).mean(dim=(1, 2))
        return torch.cat([xbar, s2.log()[:, None]], dim=1)

    def posterior_params(self, x):
        """Normal-inverse-gamma posterior (m_n, kappa_n, a_n, b_n) for one dataset x (n, d)."""
        x = np.asarray(x, dtype=np.float64)
        n, d = x.shape
        xbar = x.mean(axis=0)
        kn = self.kappa0 + n
        mn = (self.kappa0 * self.m0 + n * xbar) / kn
        an = self.a0 + n * d / 2
        bn = (self.b0 + 0.5 * ((x - xbar) ** 2).sum()
              + 0.5 * self.kappa0 * n / kn * ((xbar - self.m0) ** 2).sum())
        return mn, kn, an, bn

    def posterior_sample(self, x, k, rng):
        mn, kn, an, bn = self.posterior_params(x)
        sigma2 = 1.0 / rng.gamma(an, 1.0 / bn, size=k)
        mu = mn + rng.standard_normal((k, len(mn))) * np.sqrt(sigma2 / kn)[:, None]
        return np.column_stack([mu, sigma2])

    def posterior_mean(self, x):
        mn, kn, an, bn = self.posterior_params(x)
        return np.concatenate([mn, [bn / (an - 1)]])


class GandK:
    """Bivariate g-and-k: z ~ N(0, [[1, rho], [rho, 1]]), x = A + B (1 + 0.8 tanh(g z / 2)) (1 + z^2)^k z."""

    name = "gk"
    param_names = ("A", "B", "g", "k")
    truth = np.array([3.0, 1.0, 2.0, 0.5])
    low = np.array([0.0, 0.0, 0.0, 0.0])
    high = np.array([5.0, 5.0, 5.0, 1.0])

    def __init__(self, rho=0.5):
        self.rho, self.d = rho, 2

    def sample_prior(self, N, rng):
        return self.low + (self.high - self.low) * rng.random((N, 4))

    def log_prior(self, params):
        inside = np.all((params >= self.low) & (params <= self.high), axis=1)
        return np.where(inside, 0.0, -np.inf)

    def simulate(self, params, n, gen):
        B = params.shape[0]
        e = torch.randn((B, n, 2), generator=gen, device=params.device, dtype=params.dtype)
        z = torch.stack([e[..., 0], self.rho * e[..., 0] + (1 - self.rho ** 2) ** 0.5 * e[..., 1]], dim=-1)
        A, Bs, g, k = (params[:, i, None, None] for i in range(4))
        return A + Bs * (1 + 0.8 * torch.tanh(g * z / 2)) * (1 + z * z) ** k * z

    def summaries(self, x):
        """Robust octile summaries per marginal (Drovandi & Pettitt 2011), shape (B, 4 d)."""
        xs = x.sort(dim=1).values
        n = xs.shape[1]
        E = [xs[:, int(round(j / 8 * (n - 1)))] for j in range(1, 8)]
        SB = E[5] - E[1]
        out = [E[3], SB, (E[5] + E[1] - 2 * E[3]) / SB, (E[6] - E[4] + E[2] - E[0]) / SB]
        return torch.cat(out, dim=1)


MODELS = {"gaussian": GaussianNIG, "gk": GandK}


def slice_costs(obs, sims, theta, batch="batch", chunk=2048, p=2.0):
    """Per-projection W_p^p between ``obs`` (n, d) and every simulated dataset in ``sims`` (N, n, d) -> (N, L).

    ``batch`` selects how the N problems are solved:
    - "batch":  one ``sliced_transport.sliced_cost_details`` call per ``chunk`` simulations;
    - "manual": project all simulations at once and call the batched 1D solver ``sliced_transport.solve_line``;
    - "loop":   one ``sliced_transport.sliced_cost_details`` call per simulation (reference).
    """
    if batch == "batch":
        return torch.cat([st.sliced_cost_details(obs, sims[i:i + chunk], theta=theta, cost=p).costs
                          for i in range(0, sims.shape[0], chunk)])
    if batch == "manual":
        u = theta @ obs.T
        out = []
        for i in range(0, sims.shape[0], chunk):
            v = (sims[i:i + chunk] @ theta.T).transpose(1, 2)
            out.append(st.solve_line(u, v, cost=p).cost)
        return torch.cat(out)
    if batch == "loop":
        return torch.stack([st.sliced_cost_details(obs, Y, theta=theta, cost=p).costs for Y in sims])
    raise ValueError(f"unknown batch mode {batch!r}")


def reduce_sw(costs, method, p=2.0):
    """SW-type distance (reduce(W_p^p over projections))^(1/p) from per-projection costs (N, L)."""
    return st.reducers.as_reducer(SOT_REDUCERS[method])(costs).clamp_min(0) ** (1.0 / p)


def wasserstein_exact(obs, sims, p=2.0):
    """Exact W_p via ot.emd2 for each simulated dataset (CPU loop over pairs)."""
    X = obs.detach().cpu().double().numpy()
    Ys = sims.detach().cpu().double().numpy()
    w = [ot.emd2([], [], ot.dist(X, Y, metric="euclidean") ** p) for Y in Ys]
    return np.maximum(w, 0.0) ** (1.0 / p)


def accept(dist, k):
    """Rejection ABC with epsilon = k-th smallest distance (an empirical quantile): indices, epsilon."""
    k = int(max(1, min(k, len(dist))))
    idx = np.argpartition(dist, k - 1)[:k]
    return idx, float(dist[idx].max())


def posterior_metrics(model, samples, theta_true, x_obs, exact_samples):
    """Accuracy of an ABC sample: posterior-mean error, 90% CI coverage/width and (Gaussian) W2 to exact."""
    lo, hi = np.quantile(samples, [0.05, 0.95], axis=0)
    out = dict(cover90=float(np.mean((lo <= theta_true) & (theta_true <= hi))), ci_width=float(np.mean(hi - lo)))
    if exact_samples is not None:
        ref = model.posterior_mean(x_obs)
        out["mean_err"] = float(np.linalg.norm(samples.mean(0) - ref))
        out["w2_exact"] = w2_samples(samples, exact_samples)
    else:
        out["mean_err"] = float(np.linalg.norm(samples.mean(0) - theta_true))
        out["rmse"] = float(np.sqrt(np.mean(np.sum((samples - theta_true) ** 2, axis=1))))
        for name, e in zip(model.param_names, np.abs(samples.mean(0) - theta_true)):
            out[f"err_{name}"] = float(e)
    return out


def w2_samples(A, B, max_a=300, max_b=600, seed=0):
    """Exact W2 between two parameter samples, each capped (fixed-seed subsample) to keep ot.emd2 cheap."""
    rng = np.random.default_rng(seed)
    if len(A) > max_a:
        A = A[rng.choice(len(A), max_a, replace=False)]
    if len(B) > max_b:
        B = B[rng.choice(len(B), max_b, replace=False)]
    return float(np.sqrt(max(ot.emd2([], [], ot.dist(A, B)), 0.0)))


def abc_pmc(model, distance, n_total, n_gen, pop, rng):
    """Population Monte Carlo ABC (Beaumont et al. 2009) with quantile-based epsilons.

    Each of the ``n_gen`` generations draws M = n_total // n_gen candidates (generation 0
    from the prior, later ones from the weighted previous population moved by a Gaussian
    kernel with twice its weighted covariance), scores them all in one batched
    ``distance(params)`` call and keeps the ``pop`` closest (epsilon_t = their largest
    distance). Weights are prior / mixture proposal. Returns (particles, weights, epsilons).
    """
    M = n_total // n_gen
    cand = model.sample_prior(M, rng)
    d = distance(cand)
    keep = np.argsort(d)[:pop]
    th, w, eps = cand[keep], np.full(pop, 1.0 / pop), [float(d[keep].max())]
    for _ in range(1, n_gen):
        cov = 2 * np.cov(th.T, aweights=w) + 1e-12 * np.eye(th.shape[1])
        cand = np.empty((0, th.shape[1]))
        while len(cand) < M:
            prop = th[rng.choice(pop, size=2 * M, p=w)] + rng.multivariate_normal(np.zeros(th.shape[1]), cov, 2 * M)
            cand = np.concatenate([cand, prop[np.isfinite(model.log_prior(prop))]])
        cand = cand[:M]
        d = distance(cand)
        keep = np.argsort(d)[:pop]
        new = cand[keep]
        diff = new[:, None] - th[None]
        logk = -0.5 * np.einsum("ijk,kl,ijl->ij", diff, np.linalg.inv(cov), diff)
        logq = np.log(w)[None] + logk
        top = logq.max(1, keepdims=True)
        logw = model.log_prior(new) - (top[:, 0] + np.log(np.exp(logq - top).sum(1)))
        w = np.exp(logw - logw.max())
        w /= w.sum()
        th = new
        eps.append(float(d[keep].max()))
    return th, w, eps


def cpu_cost(obs, sims, theta, args):
    """Milliseconds per 1000 datasets for SW and exact W2, both on one CPU thread (``ot.emd2`` uses one)."""
    obs, sims, theta = obs.cpu(), sims.cpu(), theta.cpu()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    out = {}
    for name, fn in (("sw", lambda: slice_costs(obs, sims, theta, args.batch, args.chunk, args.p)),
                     ("wass", lambda: wasserstein_exact(obs, sims, args.p))):
        t0 = time.perf_counter()
        fn()
        out[name] = 1e6 * (time.perf_counter() - t0) / len(sims)
    torch.set_num_threads(threads)
    return out


def average(rows):
    keys = rows[0].keys()
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def run_model(model, cfg, args, device, outdir):
    t_run = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    gen = cuda_generator(args.seed + 1, device)
    dtype = torch.float32
    R, N, n = cfg["reps"], cfg["n_sims"], cfg["n_obs"]
    Nw, Rw = min(cfg["n_wass"], N), min(cfg["reps_wass"], R)
    log(f"[{model.name}] n_obs={n} n_sims={N} reps={R} wass: n_sims={Nw} reps={Rw} L={args.n_projections}")

    if model.name == "gaussian":
        truths = model.sample_prior(R, rng)
    else:
        truths = np.tile(model.truth, (R, 1))
    obs = model.simulate(torch.as_tensor(truths, dtype=dtype, device=device), n, gen)

    params = model.sample_prior(N, rng)
    sync(device)
    t0 = time.perf_counter()
    sims = model.simulate(torch.as_tensor(params, dtype=dtype, device=device), n, gen)
    sync(device)
    t_sim = time.perf_counter() - t0
    theta = st.SphereIID().sample(args.n_projections, model.d, rng=args.seed + 2, like=sims)
    model.summaries(sims[:64])
    sync(device)
    t0 = time.perf_counter()
    S = model.summaries(sims)
    sync(device)
    t_summaries = time.perf_counter() - t0
    scale = mad_scale(S)
    S_obs = model.summaries(obs)

    def discrepancy(method, P, r):
        """Distances between observed dataset r and fresh simulations at parameters P (numpy)."""
        x = model.simulate(torch.as_tensor(P, dtype=dtype, device=device), n, gen)
        if method == "summary":
            return standardized_distance(S_obs[r], model.summaries(x), scale).cpu().numpy()
        costs = slice_costs(obs[r], x, theta, args.batch, args.chunk, args.p)
        return reduce_sw(costs, method, args.p).cpu().numpy()

    slice_costs(obs[0], sims[:64], theta, args.batch, args.chunk)
    sync(device)

    dists = {m: [] for m in METHODS}
    times = {m: [] for m in METHODS}
    for r in range(R):
        t0 = time.perf_counter()
        costs = slice_costs(obs[r], sims, theta, args.batch, args.chunk, args.p)
        sync(device)
        t_costs = time.perf_counter() - t0
        for m in SOT_REDUCERS:
            t0 = time.perf_counter()
            dists[m].append(reduce_sw(costs, m, args.p).cpu().numpy())
            times[m].append((t_costs + time.perf_counter() - t0) / N * 1000)
        t0 = time.perf_counter()
        dists["summary"].append(standardized_distance(S_obs[r], S, scale).cpu().numpy())
        times["summary"].append((t_summaries + time.perf_counter() - t0) / N * 1000)
        if r < Rw:
            t0 = time.perf_counter()
            dists["wass"].append(wasserstein_exact(obs[r], sims[:Nw], args.p))
            times["wass"].append((time.perf_counter() - t0) / Nw * 1000)
        log(f"  rep {r + 1}/{R} done")

    obs_np = obs.cpu().double().numpy()
    exact = [model.posterior_sample(obs_np[r], 2000, rng) if model.name == "gaussian" else None for r in range(R)]

    def evaluate(method, n_budget, k, reps):
        rows, eps = [], []
        for r in range(reps):
            idx, e = accept(dists[method][r][:n_budget], k)
            rows.append(posterior_metrics(model, params[idx], truths[r], obs_np[r], exact[r]))
            eps.append(e)
        out = average(rows)
        out["per_dataset"] = [row["w2_exact" if model.name == "gaussian" else "rmse"] for row in rows]
        out.update(eps=float(np.mean(eps)), accept_rate=k / n_budget, n_sims=n_budget, n_accepted=k, reps=reps)
        return out

    def budget(m):
        return (Nw, Rw) if m == "wass" else (N, R)

    main = {}
    for m in METHODS:
        Nm, Rm = budget(m)
        main[m] = evaluate(m, Nm, round(cfg["q"] * Nm), Rm)
        main[m]["ms_per_1000_disc"] = 1000 * float(np.mean(times[m]))
    if model.name == "gaussian":
        exact_rows = [posterior_metrics(model, exact[r], truths[r], obs_np[r], exact[r]) for r in range(R)]
        main["exact posterior"] = average(exact_rows)
    matched = {m: evaluate(m, Nw, K_MATCHED, Rw) for m in METHODS}
    for m in METHODS:
        diff = np.subtract(matched[m]["per_dataset"], matched["wass"]["per_dataset"])
        matched[m]["minus_wass"] = float(diff.mean())
        matched[m]["minus_wass_se"] = float(diff.std(ddof=1) / Rw ** 0.5) if Rw > 1 else float("nan")
    cpu_ms = cpu_cost(obs[0], sims[:min(Nw, 1000)], theta, args)

    log(f"  distances + main tables done ({time.perf_counter() - t_run:.1f} s); evaluating")
    vs_q = {m: [evaluate(m, budget(m)[0], max(2, round(q * budget(m)[0])), budget(m)[1]) for q in CURVE_QUANTILES]
            for m in METHODS}
    k = cfg["k_curve"]
    grid = np.unique(np.geomspace(5 * k, N, 8).astype(int))
    vs_n = {m: [evaluate(m, int(nb), k, budget(m)[1]) for nb in grid if nb <= budget(m)[0]] for m in METHODS}

    pmc_cfg = PMC["quick" if args.quick else "full"]
    pmc, pmc_samples = {}, {}
    if not args.no_pmc:
        pop, Rp = pmc_cfg["pop"], min(pmc_cfg["reps"], R)
        for m in PMC_METHODS:
            pmc[f"{m} rejection"] = evaluate(m, N, pop, Rp)
            rows, eps_final, ess = [], [], []
            t0 = time.perf_counter()
            for r in range(Rp):
                th, w, eps = abc_pmc(model, lambda P: discrepancy(m, P, r), N, pmc_cfg["n_gen"], pop, rng)
                samples = th[rng.choice(pop, size=pop, p=w)]
                if r == 0:
                    pmc_samples[m] = samples
                rows.append(posterior_metrics(model, samples, truths[r], obs_np[r], exact[r]))
                eps_final.append(eps[-1])
                ess.append(1.0 / np.sum(w ** 2))
            key = "w2_exact" if model.name == "gaussian" else "rmse"
            pmc[f"{m} PMC"] = dict(average(rows), per_dataset=[row[key] for row in rows],
                                   eps=float(np.mean(eps_final)), ess=float(np.mean(ess)),
                                   n_sims=N, n_accepted=pop, reps=Rp, wall_s=(time.perf_counter() - t0) / Rp)
        log(f"  PMC done ({time.perf_counter() - t_run:.1f} s)")

    res = dict(model=model.name, config=dict(cfg, n_projections=args.n_projections, p=args.p, seed=args.seed,
                                             batch=args.batch, device=str(device), pmc=pmc_cfg),
               sim_ms_per_1000=1000 * t_sim / N * 1000, cpu_ms_per_1000=cpu_ms, main=main, matched=matched, pmc=pmc,
               vs_quantile=vs_q, vs_nsims=vs_n, quantiles=list(CURVE_QUANTILES))
    log(f"  evaluation done ({time.perf_counter() - t_run:.1f} s)")
    plot_posteriors(model, params, dists, truths, exact, cfg, Nw, outdir)
    plot_curves(model, res, outdir)
    if pmc_samples:
        plot_pmc(model, params, dists, pmc_samples, truths, exact, pmc_cfg["pop"], outdir)
    return res


def benchmark_batching(args, device, n_bench):
    """Time the ways of computing SW for many (obs, sim) pairs with PST; check they agree."""
    model = GandK()
    rng = np.random.default_rng(args.seed)
    n = 100 if args.quick else 200
    rows = []
    for dev in dict.fromkeys([str(device), "cpu"]):
        gen = cuda_generator(args.seed, dev)
        params = torch.as_tensor(model.sample_prior(n_bench + 1, rng), dtype=torch.float32, device=dev)
        x = model.simulate(params, n, gen)
        obs, sims = x[0], x[1:]
        theta = st.SphereIID().sample(args.n_projections, 2, rng=0, like=obs)
        ref = None
        for mode in ("loop", "batch", "manual"):
            nb = min(n_bench, 300) if mode == "loop" else n_bench
            slice_costs(obs, sims[:8], theta, mode, args.chunk)
            sync(dev)
            t0 = time.perf_counter()
            c = slice_costs(obs, sims[:nb], theta, mode, args.chunk)
            sync(dev)
            dt = time.perf_counter() - t0
            d = reduce_sw(c, "sw")
            ref = d if ref is None else ref
            rows.append(dict(backend=f"torch-{dev}", mode=mode, n_pairs=nb, ms_per_1000=1000 * dt / nb * 1000,
                             max_abs_diff_vs_loop=float((d[: ref.shape[0]] - ref[: d.shape[0]]).abs().max())))
        if not args.no_jax and dev == "cpu":
            rows.append(_bench_jax(obs.numpy(), sims.numpy(), theta.numpy(), ref.numpy()))
    for r in rows:
        log(f"  bench {r['backend']:>12s} {r['mode']:>7s}: {r['ms_per_1000']:9.1f} ms / 1000 pairs "
            f"(diff vs loop {r['max_abs_diff_vs_loop']:.1e})")
    return rows


def _bench_jax(obs, sims, theta, ref):
    import jax
    import jax.numpy as jnp

    X, Ys, th = jnp.asarray(obs), jnp.asarray(sims), jnp.asarray(theta)
    f = jax.jit(jax.vmap(lambda X, Y, th: st.sliced_wasserstein(X, Y, theta=th), in_axes=(None, 0, None)))
    f(X, Ys, th).block_until_ready()
    t0 = time.perf_counter()
    d = np.asarray(f(X, Ys, th).block_until_ready())
    dt = time.perf_counter() - t0
    m = min(len(ref), len(d))
    return dict(backend="jax-cpu", mode="jit+vmap", n_pairs=len(d), ms_per_1000=1000 * dt / len(d) * 1000,
                max_abs_diff_vs_loop=float(np.abs(d[:m] - ref[:m]).max()))


def smooth_density(x, low=-np.inf, high=np.inf, points=400):
    """Kernel density of the values x on a grid. The mass that the kernel puts outside [low, high] is reflected."""
    kernel = gaussian_kde(x)
    pad = 4 * x.std() * kernel.factor
    grid = np.linspace(max(low, x.min() - pad), min(high, x.max() + pad), points)
    density = kernel(grid)
    for bound in (low, high):
        if np.isfinite(bound):
            density = density + kernel(2 * bound - grid)
    return grid, density


def parameter_panels(model, title):
    """Two panels per row, one panel per parameter; returns the figure, the panels and the prior bounds."""
    import matplotlib.pyplot as plt

    p = len(model.param_names)
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.6 if p < 4 else 8.4))
    fig.suptitle(title, fontsize=14)
    for ax in axes.flat[p:]:
        ax.axis("off")
    if hasattr(model, "low"):
        bounds = list(zip(model.low, model.high))
    else:
        bounds = [(0, np.inf) if name == "sigma2" else (-np.inf, np.inf) for name in model.param_names]
    return fig, axes.flat[:p], bounds


def finish_panels(model, fig, axes, bounds, exact, truth, path):
    """The exact posterior (gray area), the true value, the titles and the legend: in the free panel, or below."""
    import matplotlib.pyplot as plt

    for j, ax in enumerate(axes):
        if exact is not None:
            ax.fill_between(*smooth_density(exact[:, j], *bounds[j]), color="0.8", lw=0, zorder=0, label="exact posterior")
        ax.axvline(truth[j], color="0.25", ls=":", lw=2.4, label="true value")
        ax.set(title=MATH[model.param_names[j]], yticks=[])
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("density")
    axes[2].set_ylabel("density")
    handles, labels = axes[0].get_legend_handles_labels()
    if len(axes) < 4:
        fig.tight_layout()
        fig.legend(handles, labels, loc="center", bbox_to_anchor=(0.76, 0.24), frameon=False, handlelength=3)
    else:
        fig.tight_layout(rect=(0, 0.09, 1, 1))
        fig.legend(handles, labels, loc="lower center", ncols=3, frameon=False, handlelength=3)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_posteriors(model, params, dists, truths, exact, cfg, Nw, outdir):
    import matplotlib.pyplot as plt

    N = params.shape[0]
    with plt.rc_context(FIGURE_STYLE):
        fig, axes, bounds = parameter_panels(model, f"{MODEL_TITLES[model.name]}: posterior of each parameter (one dataset)")
        for m in METHODS:
            nb = Nw if m == "wass" else N
            idx, _ = accept(dists[m][0][:nb], round(cfg["q"] * nb))
            for j, ax in enumerate(axes):
                label = f"{NAMES[m]} ({len(idx)} kept)"
                if m == "wass":
                    ax.plot(params[idx, j], np.full(len(idx), -0.06), "|", ms=15, mew=3, color=COLORS[m], label=label,
                            transform=ax.get_xaxis_transform(), clip_on=False, zorder=5)
                    ax.tick_params(axis="x", pad=16)
                else:
                    ax.plot(*smooth_density(params[idx, j], *bounds[j]), color=COLORS[m], label=label, **LINES[m])
        finish_panels(model, fig, axes, bounds, exact[0], truths[0], outdir / f"{model.name}_posterior_marginals.png")

    if model.name == "gaussian":
        fig, axes = plt.subplots(1, len(METHODS), figsize=(2.4 * len(METHODS), 2.9), sharex=True, sharey=True)
        for ax, m in zip(axes, METHODS):
            nb = Nw if m == "wass" else N
            idx, _ = accept(dists[m][0][:nb], round(cfg["q"] * nb))
            ax.scatter(exact[0][:, 0], exact[0][:, 1], s=3, color=COLORS["exact"], alpha=0.3, label="exact")
            ax.scatter(params[idx, 0], params[idx, 1], s=8, color=COLORS[m], label=NAMES[m])
            ax.plot(*truths[0, :2], "k*", ms=10)
            ax.set_title(NAMES[m])
            ax.set_xlabel(MATH["mu1"])
            ax.locator_params(axis="x", nbins=4)
        axes[0].set_ylabel(MATH["mu2"])
        fig.tight_layout()
        fig.savefig(outdir / "gaussian_posterior_scatter.png", dpi=120)
        plt.close(fig)


def plot_pmc(model, params, dists, pmc_samples, truths, exact, pop, outdir):
    import matplotlib.pyplot as plt

    curves = [(m, "rejection", params[accept(dists[m][0], pop)[0]]) for m in pmc_samples]
    curves += [(m, "PMC", s) for m, s in pmc_samples.items()]
    with plt.rc_context(FIGURE_STYLE):
        fig, axes, bounds = parameter_panels(
            model, f"{MODEL_TITLES[model.name]}: ABC-PMC and rejection with the same number of simulations\n({pop} draws, one dataset)")
        for m, algorithm, draws in curves:
            for j, ax in enumerate(axes):
                ax.plot(*smooth_density(draws[:, j], *bounds[j]), color=COLORS[m], label=f"{NAMES[m]}, {algorithm}",
                        lw=5.5 if m == "sw" else 2.6, ls="-" if algorithm == "PMC" else (0, (3, 1.5)))
        finish_panels(model, fig, axes, bounds, exact[0], truths[0], outdir / f"{model.name}_pmc_marginals.png")


def plot_curves(model, res, outdir):
    """One row per measure: against the acceptance rate (left) and against the number of simulations (right)."""
    import matplotlib.pyplot as plt

    metrics = ["w2_exact", "mean_err", "cover90"] if model.name == "gaussian" else ["rmse", "mean_err", "cover90"]
    with plt.rc_context(FIGURE_STYLE):
        fig, axes = plt.subplots(len(metrics), 2, figsize=(9, 11), sharex="col", sharey="row")
        for m in METHODS:
            for column, x, rows in ((axes[:, 0], "accept_rate", res["vs_quantile"][m]),
                                    (axes[:, 1], "n_sims", res["vs_nsims"][m])):
                for ax, key in zip(column, metrics):
                    ax.plot([r[x] for r in rows], [r[key] for r in rows], marker=MARKERS[m], color=COLORS[m],
                            label=NAMES[m], ms=11 if m == "sw" else 7, **LINES[m])
        for row, key in zip(axes, metrics):
            row[0].set_ylabel(MATH[key])
        for ax in axes[2]:
            ax.axhline(0.9, color="0.25", ls=":", lw=2)
        axes[2, 0].set(xscale="log", xlabel="acceptance rate")
        axes[2, 1].set(xscale="log", xlabel=f"number of simulations ({res['config']['k_curve']} kept)")
        fig.suptitle(f"{MODEL_TITLES[model.name]}: mean over the datasets (exact $W_2$ with fewer simulations)", fontsize=14)
        fig.tight_layout(rect=(0, 0.045, 1, 1))
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncols=5, frameon=False, handlelength=2.6)
        fig.savefig(outdir / f"{model.name}_accuracy_curves.png", dpi=160)
        plt.close(fig)


def table(rows, keys, title):
    lines = [f"**{title}**", "", "| method | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for name, r in rows.items():
        cells = []
        for k in keys:
            v = r.get(k, float("nan"))
            cells.append(f"{v:d}" if isinstance(v, int) else f"{v:.4g}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_report(results, bench, outdir):
    parts = []
    for res in results:
        acc = (["w2_exact", "mean_err"] if res["model"] == "gaussian"
               else ["rmse", "mean_err", "err_A", "err_B", "err_g", "err_k"])
        keys = ["n_sims", "reps", "n_accepted", "accept_rate", "eps"] + acc + ["cover90", "ci_width",
                                                                              "ms_per_1000_disc"]
        parts.append(f"### {res['model']} (simulation: {res['sim_ms_per_1000']:.2f} ms / 1000 datasets)\n")
        parts.append(table(res["main"], keys, "Main (each method at its budget)"))
        parts.append(table(res["matched"], keys[:-1] + ["minus_wass", "minus_wass_se"],
                           "Matched budget (all methods on the wass budget; minus_wass: paired difference of "
                           f"{acc[0]} with exact W2, and its standard error)"))
        parts.append("On one CPU thread, 1000 comparisons take "
                     f"{res['cpu_ms_per_1000']['sw']:.0f} ms (sw) and {res['cpu_ms_per_1000']['wass']:.0f} ms (wass).\n")
        if res["pmc"]:
            parts.append(table(res["pmc"], ["n_sims", "reps", "n_accepted", "eps"] + acc + ["cover90", "ci_width"],
                               "ABC-PMC vs rejection (same simulation budget, same number of particles)"))
    if bench:
        parts.append("### Batching many (obs, sim) pairs with PST\n")
        parts.append("| backend | mode | pairs | ms / 1000 pairs | max diff vs loop |\n|---|---|---|---|---|")
        parts.extend(f"| {b['backend']} | {b['mode']} | {b['n_pairs']} | {b['ms_per_1000']:.1f} | "
                     f"{b['max_abs_diff_vs_loop']:.1e} |" for b in bench)
    text = "\n".join(parts) + "\n"
    (outdir / "results.md").write_text(text)
    return text


def log(msg):
    print(msg, flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", choices=["gaussian", "gk", "all"], default="all")
    p.add_argument("--quick", action="store_true", help="small smoke run (< 30 s), writes to outputs/quick")
    p.add_argument("--n-sims", type=int, help="reference-table size (prior simulations)")
    p.add_argument("--n-obs", type=int, help="observations per dataset")
    p.add_argument("--reps", type=int, help="number of observed datasets")
    p.add_argument("--n-wass", type=int, help="simulations scored with exact W2 (ot.emd2)")
    p.add_argument("--reps-wass", type=int, help="observed datasets scored with exact W2")
    p.add_argument("--q", type=float, help="acceptance quantile defining epsilon in the main table")
    p.add_argument("--k-curve", type=int, help="accepted samples in the accuracy-vs-simulations curve")
    p.add_argument("--n-projections", type=int, default=100)
    p.add_argument("--p", type=float, default=2.0, help="order p of SW_p / W_p (1D cost |z|^p)")
    p.add_argument("--batch", choices=["batch", "manual", "loop"], default="batch")
    p.add_argument("--chunk", type=int, default=2048, help="simulations per batched PST call")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-pmc", action="store_true", help="skip ABC-PMC")
    p.add_argument("--no-bench", action="store_true", help="skip the batching benchmark")
    p.add_argument("--no-jax", action="store_true", help="skip the jax vmap benchmark")
    p.add_argument("--out", type=Path, help="output directory (default outputs/ or outputs/quick/)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    outdir = args.out or (HERE / "outputs" / ("quick" if args.quick else ""))
    outdir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    t_start = time.perf_counter()
    results = []
    for name in (["gaussian", "gk"] if args.model == "all" else [args.model]):
        cfg = dict(DEFAULTS[name]["quick" if args.quick else "full"])
        for key in cfg:
            if getattr(args, key) is not None:
                cfg[key] = getattr(args, key)
        results.append(run_model(MODELS[name](), cfg, args, device, outdir))
    bench = None if args.no_bench else benchmark_batching(args, device, 500 if args.quick else 4000)
    (outdir / "results.json").write_text(json.dumps(dict(results=results, bench=bench), indent=1))
    log(write_report(results, bench, outdir))
    log(f"total wall time {time.perf_counter() - t_start:.1f} s; outputs in {outdir}")


if __name__ == "__main__":
    main()
