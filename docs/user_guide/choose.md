# Which method should I use?

Find your task in the first table and call the function. If you know the name of a method, look at the
[ready-made distances](#ready-made-distances). For a combination without a name, see {doc}`workflow`.

| I want | Use |
|---|---|
| a fast distance between point clouds | `st.sliced_wasserstein` |
| a training loss | `st.sliced_cost` (no root) with new directions at each step ([how](backends.md#new-projections-at-every-training-step)) |
| to test if two samples have the same distribution | a permutation test with `st.sliced_wasserstein` ([example](../examples/two_sample_test.md)). With a few points far away in both samples, `st.sliced_orlicz_wasserstein` with the Huber function ([example](../examples/orlicz_tails.md)) |
| a matching between the points | `st.min_swgg(..., return_plan=True)`, then {doc}`plans`. For a few thousand points, the optimal plan is [often affordable too](#before-you-compute) |
| the directions where two samples differ most | `st.max_sliced_wasserstein` for one direction, `st.max_k_sliced_wasserstein` or `st.optimal_sliced_wasserstein` for several ({doc}`optimal`) |
| bounds of the Wasserstein distance (they can be loose in high dimension) | `st.optimal_sliced_wasserstein` (lower, `p = 2`), `st.min_swgg` (upper) |
| to detect a few outliers | `st.sliced_orlicz_wasserstein`, or a larger exponent, `st.sliced_wasserstein(X, Y, p=4)` |
| to ignore a few bad rows | `st.sliced_wasserstein(X, Y, quantile=st.TrimmedQuantile(0.1))`, trimming more than the share of bad rows ([example](../examples/robust_quantiles.md)) |
| partial or unbalanced OT, for outliers or missing parts | `st.sliced_partial_ot` if you know how many points to match, `st.unbalanced_sliced_ot` if not. Their [lifted versions](unbalanced.md) give the pairs |
| Gromov-Wasserstein, for clouds of different dimensions | `st.sliced_gromov_wasserstein` |
| one number for how far apart several point clouds are | `st.sliced_multimarginal_wasserstein` ({doc}`multimarginal`) |
| the average of several point clouds | `st.sliced_wasserstein_barycenter` ({doc}`barycenters`) |
| to move a cloud onto another, and new points too | `st.SliceMatchingMap` ({doc}`transfer`) |
| to solve many similar transport problems | `st.AmortizedOT` [^truong2026amortized] ({doc}`amortized`), `st.LearnedSlicer` [^chapel2025differentiable] [^liu2025transferable] ({doc}`learned`) |
| to compare many distributions | `st.pairwise_sliced_wasserstein`, `st.sliced_wasserstein_embedding` [^kolouri2016sliced] [^naderializadeh2021pooling] ({doc}`kernels`) |
| one distance between two collections of clouds | `st.vertical_sliced_wasserstein` [^akbari2026vertical] ({doc}`kernels`) |

```{note}
SW is on a smaller scale than the Wasserstein distance $\mathrm{W}_2$, since a projection sees one direction only: in dimension $d$, SW is at most
$\mathrm{W}_2 / \sqrt d$ (for `p = 2`) [^bonnotte2013unidimensional]. Compare SW values with other SW values of the same dimension.
```

## Before you compute

- **For small clouds, the optimal plan may be affordable.** With 1,000 points per cloud in dimension 10, an exact solver such as `ot.emd2`
  of POT [^flamary2021pot] takes about 0.1 s on our computer, and with 3,000 points about 1 s. Use one when you need the best matching.
- **Scale your features.** Columns in large units dominate every direction. If the columns have different units, divide each one
  by its standard deviation, computed once and used for both clouds. With a few extreme values, which hide the rest of a column,
  divide by the interquartile range or take logarithms.
- **Remove or fill missing values.** Filling many entries with one number changes the distance. NaN and infinite values raise an error on
  the CPU, and on a GPU after [`st.check_values(True)`](backends.md#check-the-values-on-a-gpu).
- **DataFrames work, by position.** The columns of the two tables must be in the same order: names are not compared. Weights are also
  read by position: the index of a pandas Series is ignored, so pass `w.loc[df.index]`.
- **Two samples of the same distribution are not at distance 0.** For two samples of $\mathcal{N}(0, I)$ in dimension 10, SW is about
  0.23 with 100 points each, 0.08 with 1,000 and 0.03 with 10,000. To decide, use a [permutation test](../examples/two_sample_test.md).
- **Draws from MCMC and time series are not independent.** Then two random halves of a sample, or a permutation of single points, make the
  noise look much smaller than it is. Shuffle [whole blocks or chains](../examples/two_sample_test.md#dependent-points-mcmc-and-time-series) instead.
- **Center float32 data that is far from 0**, such as map coordinates around $10^6$: subtract the same point from both clouds. The
  distance does not change, and the projections keep their digits.
- **Use the same projection parameters to rank clouds.** With the same `rng` seed, or the same `theta`, the difference between two
  distances does not come from different random parameters.
- **The value is a random approximation.** More projections make it more accurate ({doc}`accuracy`). For the concepts, see the tutorial
  [^nguyen2025introduction].

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(500, 3)), rng.normal(size=(400, 3)) + 2

scale = np.concatenate([X, Y]).std(axis=0)
st.sliced_wasserstein(X / scale, Y / scale, rng=0)

half = rng.permutation(len(X))
st.sliced_wasserstein(X[half[:250]], X[half[250:]], rng=0)       # what sampling noise alone gives
```

(ready-made)=

## Ready-made distances

Each of these functions is the method of a paper. The last column writes it with the pieces of {doc}`workflow`: a projection, a reducer
and a version.

| Method | Call | The same, written out |
|---|---|---|
| Sliced Wasserstein (SW) [^rabin2011wasserstein] [^bonneel2015sliced] | `st.sliced_wasserstein(X, Y)` | `st.Sliced(st.Linear(), st.Mean())(X, Y)` |
| Energy-based SW (EBSW) [^nguyen2023energy] | `st.energy_based_sliced_wasserstein(X, Y)` | `st.Sliced(st.Linear(), st.Softmax())(X, Y)` |
| Spherical SW [^bonet2023spherical] | `st.spherical_sliced_wasserstein(X, Y)` | `st.Sliced(st.SphereToCircle(), st.Mean())(X, Y)` |
| Linear spherical sliced OT (LSSOT) [^liu2025linear] | `st.linear_spherical_sliced_ot(X, Y)` | `st.Sliced(st.SphereToCircle(), st.Mean(), solver=st.LinearCircleSolver())(X, Y)` |
| Stereographic spherical SW (S3W) [^tran2024stereographic] | `st.stereographic_sliced_wasserstein(X, Y)` | `st.Sliced(st.projections.Stereographic(), st.Mean())(X, Y)` |
| Min-SWGG [^mahey2023fast] | `st.min_swgg(X, Y)` | `st.Lifted(st.Linear(), st.Min(), "euclidean")(X, Y)` |
| Expected sliced transport (EST) [^liu2025expected] [^rowland2019orthogonal] | `st.expected_sliced_transport(X, Y)` | `st.Lifted(st.Linear(), st.Mean(), "euclidean")(X, Y)` |
| EST that prefers cheap projections [^liu2025expected] | `st.expected_sliced_transport(X, Y, tau=5)` | `st.Lifted(st.Linear(), st.Softmin(1 / 5), "euclidean")(X, Y)` |

Written as recipes, without a function of their own:

| Method | Written out |
|---|---|
| Generalized SW, circular [^kolouri2019generalized] | `st.Sliced(st.projections.Circular(1.0))(X, Y)` |
| Hyperbolic SW [^bonet2025hadamard] | `st.Sliced(st.projections.Poincare())(X, Y)` |
| Quasi-Monte Carlo SW [^nguyen2024quasimonte] | `st.Sliced(sampler=st.GaussianQMC())(X, Y)` |
| SW with orthogonal directions [^rowland2019orthogonal] | `st.Sliced(sampler=st.SphereOrthogonal())(X, Y)` |

Other functions change one more step:

| Method | Call | What changes |
|---|---|---|
| Max-SW [^deshpande2019max] | `st.max_sliced_wasserstein(X, Y)` | one optimized direction |
| Optimal Sliced Wasserstein (OSW) [^nguyen2026optimal] | `st.optimal_sliced_wasserstein(X, Y)` | the slicing measure is optimized instead of random ({doc}`optimal`) |
| Max-K-SW [^dai2021sliced] | `st.max_k_sliced_wasserstein(X, Y, k=2)` | k orthogonal directions are optimized |
| Sliced Orlicz-Wasserstein [^tran2026sliced] | `st.sliced_orlicz_wasserstein(X, Y)` | the 1D cost is an Orlicz norm |
| Sliced partial OT [^bonneel2019spot] [^bai2023sliced] [^chapel2025one] | `st.sliced_partial_ot(X, Y, n_matched=50)` | only some points are matched ({doc}`unbalanced`) |
| Sliced unbalanced OT [^bonet2025slicing] | `st.sliced_unbalanced_ot(X, Y, reg_m=1.0)` | the mass can change on each projection |
| Unbalanced sliced OT [^bonet2025slicing] | `st.unbalanced_sliced_ot(X, Y, reg_m=1.0)` | the points are reweighted once |
| Sliced Gromov-Wasserstein [^gong2026sliced] [^vayer2019sliced] | `st.sliced_gromov_wasserstein(X, Y)` | the clouds can have different dimensions ({doc}`gromov`) |
| Their lifted versions, with a plan | `st.lifted_partial_ot`, `st.lifted_unbalanced_ot`, `st.lifted_gromov_wasserstein` | each projection's plan is priced in the original space |
| Convolution SW [^nguyen2022revisiting] | `st.convolution_sliced_wasserstein(images1, images2)` | the projection is a stack of convolutions ({doc}`projections`) |
| Stream-SW [^nguyen2026streaming] | `st.stream_sliced_wasserstein(mu, nu)` | the inputs are summaries of streams ({doc}`streaming`) |
| SW between sketches [^akbari2026sketches] | `st.sketch_sliced_wasserstein(mu, nu)` | the inputs are small summaries, with error bounds ({doc}`kernels`) |
| SW from distribution functions [^vauthier2026highly] | `st.cdf_sliced_wasserstein(X, Y)` | no sorting; summaries of several machines combine ({doc}`streaming_cdf`) |
| Fast SW [^nadjahi2021fast] | `st.fast_sliced_wasserstein(X, Y)` | a formula for high dimension, without projections ({doc}`distances`) |
| Mixture SW [^nguyen2026summarizing] [^bonet2026busemann] | `st.gmm.sliced_mixture_wasserstein(g, h)` | the inputs are Gaussian mixtures |
| Lifted Sliced Mixture Transport (LSMT) [^truong2026lifted] | `st.gmm.lifted_sliced_mixture_transport(g, h)` | the same, with a plan between the components |
| SW barycenter [^rabin2011wasserstein] [^bonneel2015sliced] | `st.sliced_wasserstein_barycenter([X, Y])` | returns the average of several clouds ({doc}`barycenters`) |
| Iterative distribution transfer (IDT) [^pitie2007automated] | `st.SliceMatchingMap().fit(X, Y)` | returns a map that moves `X` onto `Y` ({doc}`transfer`) |
| Spherical SW to the uniform measure [^bonet2023spherical] | `st.spherical_sliced_wasserstein_uniform(X)` | the second measure is the uniform one on the sphere, in closed form on each circle ({doc}`circle`) |

The [API reference](../api.rst) lists every function.

## References

[^rabin2011wasserstein]: J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011.

[^bonneel2015sliced]: N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.

[^kolouri2019generalized]: S. Kolouri, K. Nadjahi, U. Simsekli, R. Badeau, G. K. Rohde. [Generalized Sliced Wasserstein Distances](https://arxiv.org/abs/1902.00434). NeurIPS 2019.

[^bonet2025hadamard]: C. Bonet, L. Drumetz, N. Courty. [Sliced-Wasserstein Distances and Flows on Cartan-Hadamard Manifolds](https://arxiv.org/abs/2403.06560). Journal of Machine Learning Research 26(32), 2025.

[^liu2025linear]: X. Liu, Y. Bai, R. Díaz Martín, K. Shi, A. Shahbazi, B. A. Landman, C. Chang, S. Kolouri. [Linear Spherical Sliced Optimal Transport: A Fast Metric for Comparing Spherical Data](https://arxiv.org/abs/2411.06055). ICLR 2025.

[^tran2024stereographic]: H. Tran, Y. Bai, A. Kothapalli, A. Shahbazi, X. Liu, R. Diaz Martin, S. Kolouri. [Stereographic Spherical Sliced Wasserstein Distances](https://arxiv.org/abs/2402.02345). ICML 2024.

[^bonet2023spherical]: C. Bonet, P. Berg, N. Courty, F. Septier, L. Drumetz, M.-T. Pham. [Spherical Sliced-Wasserstein](https://arxiv.org/abs/2206.08780). ICLR 2023.

[^nguyen2022revisiting]: K. Nguyen, N. Ho. [Revisiting Sliced Wasserstein on Images: From Vectorization to Convolution](https://arxiv.org/abs/2204.01188). NeurIPS 2022.

[^deshpande2019max]: I. Deshpande, Y.-T. Hu, R. Sun, A. Pyrros, N. Siddiqui, S. Koyejo, Z. Zhao, D. Forsyth, A. Schwing. [Max-Sliced Wasserstein Distance and Its Use for GANs](https://arxiv.org/abs/1904.05877). CVPR 2019.

[^nguyen2023energy]: K. Nguyen, N. Ho. [Energy-Based Sliced Wasserstein Distance](https://arxiv.org/abs/2304.13586). NeurIPS 2023.

[^mahey2023fast]: G. Mahey, L. Chapel, G. Gasso, C. Bonet, N. Courty. [Fast Optimal Transport through Sliced Generalized Wasserstein Geodesics](https://arxiv.org/abs/2307.01770). NeurIPS 2023.

[^liu2025expected]: X. Liu, R. Díaz Martín, Y. Bai, A. Shahbazi, M. Thorpe, A. Aldroubi, S. Kolouri. [Expected Sliced Transport Plans](https://arxiv.org/abs/2410.12176). ICLR 2025.

[^rowland2019orthogonal]: M. Rowland, J. Hron, Y. Tang, K. Choromanski, T. Sarlos, A. Weller. [Orthogonal Estimation of Wasserstein Distances](https://arxiv.org/abs/1903.03784). AISTATS 2019. Also the average cost of the plans of the projections, which is EST with equal weights.

[^nguyen2024quasimonte]: K. Nguyen, N. Bariletto, N. Ho. [Quasi-Monte Carlo for 3D Sliced Wasserstein](https://arxiv.org/abs/2309.11713). ICLR 2024.

[^nguyen2026optimal]: K. Nguyen. [Optimal Sliced Wasserstein via Slicing Measures](https://arxiv.org/abs/2612.38371). arXiv:2612.38371, 2026.

[^dai2021sliced]: B. Dai, U. Seljak. [Sliced Iterative Normalizing Flows](https://arxiv.org/abs/2007.00674). ICML 2021.

[^tran2026sliced]: B. T. Tran, K. Nguyen. [Sliced Orlicz-Wasserstein](https://arxiv.org/abs/2609.32847). arXiv:2609.32847, 2026.

[^bonneel2019spot]: N. Bonneel, D. Coeurjolly. [SPOT: Sliced Partial Optimal Transport](https://doi.org/10.1145/3306346.3323021). ACM Transactions on Graphics 38(4), 2019.

[^bai2023sliced]: Y. Bai, B. Schmitzer, M. Thorpe, S. Kolouri. [Sliced Optimal Partial Transport](https://arxiv.org/abs/2212.08049). CVPR 2023.

[^chapel2025one]: L. Chapel, R. Tavenard. [One for All and All for One: Efficient Computation of Partial Wasserstein Distances on the Line](https://openreview.net/forum?id=kzEPsHbJDv). ICLR 2025.

[^bonet2025slicing]: C. Bonet, K. Nadjahi, T. Séjourné, K. Fatras, N. Courty. [Slicing Unbalanced Optimal Transport](https://arxiv.org/abs/2306.07176). Transactions on Machine Learning Research, 2025.

[^gong2026sliced]: X. Gong, G. Rioux, Z. Goldfeld. [Sliced Inner Product Gromov-Wasserstein Distances](https://arxiv.org/abs/2605.08546). NeurIPS 2026.

[^vayer2019sliced]: T. Vayer, R. Flamary, N. Courty, R. Tavenard, L. Chapel. [Sliced Gromov-Wasserstein](https://arxiv.org/abs/1905.10124). NeurIPS 2019.

[^nguyen2026streaming]: K. Nguyen. [Streaming Sliced Optimal Transport](https://arxiv.org/abs/2505.06835). ICML 2026.

[^truong2026lifted]: M.-P. Truong, K. Nguyen. Lifted Sliced Optimal Transport for Mixtures of Gaussians. In preparation.

[^nguyen2026summarizing]: K. Nguyen, P. Mueller. [Summarizing Nonparametric Bayesian Mixture Posteriors - Sliced Optimal Transport Metrics for Gaussian Mixtures](https://arxiv.org/abs/2411.14674). Journal of Computational and Graphical Statistics 35(4), 2026.

[^bonet2026busemann]: C. Bonet, E. Cazelles, L. Drumetz, N. Courty. [Busemann Functions in the Wasserstein Space: Existence, Closed-Forms, and Applications to Slicing](https://arxiv.org/abs/2510.04579). AISTATS 2026.

[^pitie2007automated]: F. Pitié, A. C. Kokaram, R. Dahyot. [Automated Colour Grading Using Colour Distribution Transfer](https://doi.org/10.1016/j.cviu.2006.11.011). Computer Vision and Image Understanding 107(1-2), 2007.

[^kolouri2016sliced]: S. Kolouri, Y. Zou, G. K. Rohde. [Sliced Wasserstein Kernels for Probability Distributions](https://arxiv.org/abs/1511.03198). CVPR 2016.

[^naderializadeh2021pooling]: N. Naderializadeh, J. Comer, R. Andrews, H. Hoffmann, S. Kolouri. [Pooling by Sliced-Wasserstein Embedding](https://papers.nips.cc/paper_files/paper/2021/hash/1bc2029a8851ad344a8d503930dfd7f7-Abstract.html). NeurIPS 2021.

[^chapel2025differentiable]: L. Chapel, R. Tavenard, S. Vaiter. [Differentiable Generalized Sliced Wasserstein Plans](https://arxiv.org/abs/2505.22049). NeurIPS 2025.

[^liu2025transferable]: X. Liu, E. Akbari, R. Diaz Martin, N. NaderiAlizadeh, S. Kolouri. [Efficient Transferable Optimal Transport via Min-Sliced Transport Plans](https://arxiv.org/abs/2511.19741). NeurIPS 2026.

[^truong2026amortized]: M.-P. Truong, K. Nguyen. [Amortized Optimal Transport from Sliced Potentials](https://arxiv.org/abs/2604.15114). NeurIPS 2026.

[^akbari2026vertical]: E. Akbari, A. Moradipari, K. Han, H. Pirsiavash, Y. Bai, R. Diaz Martin, S. Kolouri. [Vertical Sliced Wasserstein Distances for Meta-Measures](https://arxiv.org/abs/2610.20743). arXiv:2610.20743, 2026.

[^bonnotte2013unidimensional]: N. Bonnotte. [Unidimensional and Evolution Methods for Optimal Transportation](https://theses.hal.science/tel-00946781). PhD thesis, 2013. Proposition 5.1.3.

[^nguyen2025introduction]: K. Nguyen. [An Introduction to Sliced Optimal Transport: Foundations, Advances, Extensions, and Applications](https://www.emerald.com/ftcgv/article/17/3-4/171/1338199/An-introduction-to-sliced-optimal-transport). Foundations and Trends in Computer Graphics and Vision 17(3-4), 2025.

[^flamary2021pot]: R. Flamary et al. [POT: Python Optimal Transport](https://www.jmlr.org/papers/v22/20-451.html). Journal of Machine Learning Research 22(78), 2021.

[^akbari2026sketches]: E. Akbari, J. Liu, K. Hamm, S. Kolouri. [Sliced Wasserstein Sketches with Error Certificates](https://arxiv.org/abs/2610.20788). arXiv:2610.20788, 2026.

[^vauthier2026highly]: C. Vauthier, Q. Mérigot, A. Korba. [Highly Data Parallelizable Estimation of the Sliced-Wasserstein Distance Using Cumulative Distribution Functions](https://arxiv.org/abs/2606.30310). arXiv:2606.30310, 2026.

[^nadjahi2021fast]: K. Nadjahi, A. Durmus, P. E. Jacob, R. Badeau, U. Şimşekli. [Fast Approximation of the Sliced-Wasserstein Distance Using Concentration of Random Projections](https://arxiv.org/abs/2106.15427). NeurIPS 2021.
