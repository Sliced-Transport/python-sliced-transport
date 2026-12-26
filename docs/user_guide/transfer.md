# Iterative distribution transfer (IDT)

Iterative distribution transfer (IDT) [^pitie2007automated] moves a cloud onto another one by a sequence of 1D matchings. Each
step draws random orthogonal axes and matches the two distributions along each axis.
{class}`~sliced_transport.SliceMatchingMap` does this and stores the steps, so the map can be used on new points:

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
A = rng.normal(size=(300, 2))
B = rng.normal(size=(300, 2)) * [2.0, 0.5] + [6, 0]

T = st.SliceMatchingMap(n_steps=20, rng=0).fit(A, B)
moved = T.transform(A)                   # close to the distribution of B
T.transform(rng.normal(size=(5, 2)))     # the same map, applied to new points
back = T.inverse_transform(moved)        # approximately A

st.sliced_wasserstein(A, B, rng=1), st.sliced_wasserstein(moved, B, rng=1)      # before and after
```

- **If the columns have different units** (age and income), divide each one by its standard deviation before `fit`, and multiply
  back after. Otherwise the columns with small numbers are badly matched.
- To move new points later, leave some rows out of `fit` and check the distance on them: with few source points it is larger
  than on the fitted ones.
- More `n_steps` usually bring the result closer to the target. With `step` below 1, each step moves the points only part of
  the way.
- `n_quantiles` is the number of points that store each 1D map: 256 by default. Without weights, and with fewer source
  points than this, it is lowered to a multiple of their number. Each map stores the quantiles of both clouds at the levels
  $(k - 1/2) / Q$, with $Q$ = `n_quantiles`, and is linear between them. A repeated source value goes to the mean of its targets.
- Weights are optional: `fit(X, Y, a, b)`. They are divided by their sum. Negative weights and points with NaN or infinite
  values raise an error.
- The map does not know bounds: rain amounts, for example, can become negative. Clip the result, or fit the map on a
  transformed variable such as the logarithm.
- For images, look at the result and try several seeds: the same distance to the target can come with different colors.
- Points outside the range of the source move like its nearest extreme point.
- `transform` is differentiable in the points it moves, and runs inside `jax.jit`. For gradients, fit with few quantiles, such
  as `n_quantiles=16`: with many quantiles and steps the map is very steep at some points, and the gradients can explode. `fit`
  has no gradient and does not run inside `jax.jit`.
- The inverse is approximate. Where a step sends an interval to almost one point, it cannot separate the points of the interval
  again. This happens when the target has fewer points than `n_quantiles`, or with weights: then use fewer quantiles, such as
  `n_quantiles=32`, and check `T.inverse_transform(T.transform(A))` against `A`.
- In a scikit-learn `Pipeline`, fit the map first and add `FunctionTransformer(T.transform)`. The second argument of `fit` is the
  target cloud, not the labels.
- For one variable or a histogram, see [Details](#one-variable-or-a-histogram).

```{note}
The map brings the source close to the target, but it is not the optimal transport map in general. For a plan with a cost in
the original space, see {doc}`plans`. The convergence of such iterations is studied in [^li2023measure], for decreasing step
sizes.
```

Two examples: give an image the colors of another one ([color transfer](../examples/color_transfer.md)), and correct a batch
effect in a table ([batch effect](../examples/batch_effect.md)).

## Groups in different proportions

The map moves the whole distribution. If the two clouds contain the same groups in different proportions, for example cell
types, some points are moved into another group. Reweight the points first with unbalanced OT [^bonet2025slicing]
({doc}`unbalanced`), and fit the map with these weights:

```python
_, wa, wb = st.unbalanced_sliced_ot(A, B, reg_m=1.0, rng=0, return_weights=True)
T = st.SliceMatchingMap(n_steps=10, n_quantiles=20, rng=0).fit(A, B, wa, wb)
moved = T.transform(A)
```

Check the result on your data: `reg_m` sets how much the weights may change. It is compared with squared distances, so bring the
columns to a scale of about 1 first. If `reg_m` is much too small, almost no mass is left and PST gives a warning.

## Details

### One variable, or a histogram

Pass the values as one column, `x[:, None]`. For a histogram, use the centers of the bins as points and the counts as weights.
One step is enough in 1D:

```python
centers = np.linspace(0, 10, 50)
site, reference = np.exp(-(centers - 4) ** 2), np.exp(-(centers - 6) ** 2 / 2)          # counts of two histograms
T = st.SliceMatchingMap(n_steps=1, rng=0).fit(centers[:, None], centers[:, None], site, reference)
T.transform(np.array([[4.0]]))                                   # about 6: new values of the site, on the scale of the reference
```

### A simulation with groups

Two clouds of 1,000 points in dimension 30 contain the same 4 groups, in proportions 10/20/30/40% against 40/30/20/10%. The
centers are drawn from $\mathcal{N}(0, 4I)$, each group is $\mathcal{N}(\text{center}, I)$, the second cloud is shifted by 0.5 in every
column, and the columns are divided by their standard deviations. With the settings of the code above, 64% of the moved points had a
nearest neighbor of their own group with the map alone, 86% after reweighting with `reg_m=1.0`, and 99.7% with `reg_m=0.1`
(averages of 5 runs).

## References

[^pitie2007automated]: F. Pitié, A. C. Kokaram, R. Dahyot. [Automated Colour Grading Using Colour Distribution Transfer](https://doi.org/10.1016/j.cviu.2006.11.011). Computer Vision and Image Understanding 107(1-2), 2007.

[^li2023measure]: S. Li, C. Moosmüller, Y. Wang. [Measure Transfer via Stochastic Slicing and Matching](https://arxiv.org/abs/2307.05705). arXiv:2307.05705, 2023. A study of the iterations with decreasing step sizes.

[^bonet2025slicing]: C. Bonet, K. Nadjahi, T. Séjourné, K. Fatras, N. Courty. [Slicing Unbalanced Optimal Transport](https://arxiv.org/abs/2306.07176). Transactions on Machine Learning Research, 2025.
