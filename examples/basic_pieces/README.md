# Change one piece of a distance

How do you adapt a distance to your data? A sliced distance is built from pieces: a projection, a 1D solver and a reducer. Here one piece
changes at a time.
The reducer combines the values of the projections into one number.

![Two clouds, one with far points, and five distances](outputs/pieces.png)

In the second cloud, 5% of the points are far away. Trimming the quantiles, or matching only 270 of the 300 points, reduces their effect. `Max()`
keeps the direction with the largest difference.

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(300, 2)), rng.normal(size=(300, 2)) + [1.5, 0]

plain = st.Sliced(st.Linear(), st.Mean())                # the same as st.sliced_wasserstein
largest = st.Sliced(st.Linear(), st.Max())
nonlinear = st.Sliced(st.projections.Circular(), st.Mean())
trimmed = st.Sliced(st.Linear(), st.Mean(), quantile=st.TrimmedQuantile(0.1))
partial = st.Sliced(st.Linear(), st.Mean(), solver=st.PartialLineSolver(n_matched=270))
print([float(distance(X, Y, rng=0)) for distance in (plain, largest, nonlinear, trimmed, partial)])
```

## When to change a piece

- **Reducer** `st.Max()`: the difference shows in a few directions only. `st.Mean()` is the usual choice.
- **Projection** `st.projections.Circular()`: compare along circles instead of straight lines, for curved data.
- **Quantiles** `st.TrimmedQuantile(0.1)`: a few rows may be wrong.
- **Solver** `st.PartialLineSolver`: only a part of the points should be matched.

## Good to know

- **The values answer different questions**, so compare each one with itself, for example between pairs of datasets.
- **The common choices have a name**, such as `st.max_sliced_wasserstein` and `st.sliced_partial_ot`.
- **For a plan between the points**, use `st.Lifted` in place of `st.Sliced`.

**Next:** [Choose a quantile estimator](../robust_quantiles/README.md), or [match only a part of the points](../partial_matching/README.md).

## Run it

```bash
pip install matplotlib
cd examples/basic_pieces
python pieces.py            # a few seconds on a CPU
```

## Methods and papers

- **Sliced Wasserstein distance** (`st.Sliced`): J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011. N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.
- **Circular projection** (`st.projections.Circular`): S. Kolouri, K. Nadjahi, U. Simsekli, R. Badeau, G. K. Rohde. [Generalized Sliced Wasserstein Distances](https://arxiv.org/abs/1902.00434). NeurIPS 2019.
- **Maximum over the directions** (`st.Max`): I. Deshpande, Y.-T. Hu, R. Sun, A. Pyrros, N. Siddiqui, S. Koyejo, Z. Zhao, D. Forsyth, A. Schwing. [Max-Sliced Wasserstein Distance and Its Use for GANs](https://arxiv.org/abs/1904.05877). CVPR 2019.
- **Trimmed quantiles** (`st.TrimmedQuantile`): A. Munk, C. Czado. [Nonparametric Validation of Similar Distributions and Assessment of Goodness of Fit](https://doi.org/10.1111/1467-9868.00121). Journal of the Royal Statistical Society B 60, 1998.
- **Partial OT** (`st.PartialLineSolver`): N. Bonneel, D. Coeurjolly. [SPOT: Sliced Partial Optimal Transport](https://doi.org/10.1145/3306346.3323021). ACM Transactions on Graphics 38(4), 2019. L. Chapel, R. Tavenard. [One for All and All for One: Efficient Computation of Partial Wasserstein Distances on the Line](https://openreview.net/forum?id=kzEPsHbJDv). ICLR 2025.
