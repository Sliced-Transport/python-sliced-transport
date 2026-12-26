# Amortized optimal transport

Many tasks solve the same kind of transport problem again and again, for example between many pairs of images. Amortized OT
learns from some of the pairs, then predicts the plan of a new pair almost at once. `st.AmortizedOT` learns from the
potentials of the projections, as proposed by Truong and Nguyen [^truong2026amortized]. It is experimental: its interface may change.

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
cloud = lambda: rng.normal(size=(50, 2)) + rng.normal(size=2)
pairs = [(cloud(), cloud()) for _ in range(20)]           # also (X, Y, a, b) with weights; sizes can differ

model = st.AmortizedOT(eps=0.5).fit(pairs)
X, Y = cloud(), cloud()                                   # a new pair
P = model.plan(X, Y)                                      # its predicted plan
P = model.plan(X, Y, n_iter=5)                            # a better one, after 5 Sinkhorn iterations
```

## How it works

The entropic problem [^cuturi2013sinkhorn] $\min_\pi \langle \pi, C\rangle + \varepsilon\,\mathrm{KL}(\pi \,\|\, a b^\top)$ is solved
by a potential $f$, one number per source point. The other potential and the plan follow from $f$.

1. Draw $L$ projections, the same for every pair. Each projection has an exact 1D potential $f_l$, which costs only a sort.
2. Predict $\hat f = \sum_l \omega_l f_l$. Only the $L$ numbers $\omega_l$ are learned, so clouds can have any number of points.
3. Recover the plan from $\hat f$, then round it so that both marginals are exact [^altschuler2017near].

## Two ways to learn

| `fit(pairs, method=...)` | what it does | needs solved problems? |
|---|---|---|
| `"objective"` (default) | maximizes the dual value of the predictions with L-BFGS | no |
| `"regression"` | solves every pair with Sinkhorn, then fits its potentials by least squares | yes, PST solves them |

Both have a small penalty on the weights $\omega$, `ridge=1e-3` in `st.AmortizedOT`. They gave about the same error in
{doc}`our example <../examples/amortized_ot>`. The regression takes longer when Sinkhorn needs
many iterations.

## When to use it

- **Many similar pairs.** New pairs should look like the training pairs.
- **As a start for Sinkhorn.** On the blobs of the example, the prediction followed by 5 iterations was about as accurate as
  50 iterations from zero. With many iterations (`n_iter`), the result approaches the exact entropic plan.
- **For a cheap plan without entropy**, see {doc}`learned`.
- **Not for one pair**: use {doc}`regularized` or an exact solver.

The options of the projections (`projection`, `sampler`, `n_projections`) and the ground cost are those of the other functions. The plan
is a dense array, so its memory grows with the product of the two numbers of points. The model does not return gradients through the
potentials of the projections, and it does not run inside `jax.jit`.

## References

[^truong2026amortized]: M.-P. Truong, K. Nguyen. [Amortized Optimal Transport from Sliced Potentials](https://arxiv.org/abs/2604.15114). NeurIPS 2026.
[^cuturi2013sinkhorn]: M. Cuturi. [Sinkhorn Distances: Lightspeed Computation of Optimal Transport](https://arxiv.org/abs/1306.0895). NeurIPS 2013.
[^altschuler2017near]: J. Altschuler, J. Weed, P. Rigollet. [Near-linear time approximation algorithms for optimal transport via Sinkhorn iteration](https://arxiv.org/abs/1705.09634). NeurIPS 2017.
