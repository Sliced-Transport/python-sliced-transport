# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Before 1.0.0, minor releases may contain breaking changes; they are listed under
"Changed" or "Removed".

## [Unreleased]

## [0.1.0] - 2026-12-26

First release.

### Added

- **1D optimal transport** on the line and on the circle, with exact costs, plans and gradients, for weighted points and
  convex costs (`solve_line`, `solve_circle`), quantiles and dual potentials (`quantile`, `line_potentials`,
  `circle_potentials`).
- **Sliced and lifted distances** in two classes, `Sliced` and `Lifted`, and ready-made distances: sliced Wasserstein,
  energy-based, max-sliced, spherical (also linear and stereographic), convolution and sliced Orlicz-Wasserstein, Min-SWGG and expected sliced transport.
- **Checks of the inputs**, with clear errors for wrong shapes, options and weights: on the CPU by default, and on a GPU on
  request (`check_values`).
- **Optimizing the slicing measure**: max-sliced, max-K-sliced and Optimal Sliced Wasserstein (`optimize_slices`), a nonlinear version
  in PyTorch (`nonlinear_osw`, experimental), and `optimize_lifted_slice` (experimental).
- **Projections** for vectors, spheres, hyperbolic spaces, covariance matrices, Gaussians, Gaussian mixtures (`gmm`), images
  and points with several components, with the ground costs of the original spaces.
- **Directions**: independent, orthogonal, quasi-Monte Carlo (with stored point sets) and minimal-variance, and an automatic
  number of projections for a target error (`n_projections="auto"`).
- **Plans and maps**: sliced plans, barycentric maps, sliced-regularized OT (dense and sparse), iterative distribution transfer
  (`SliceMatchingMap`), amortized OT (`AmortizedOT`, experimental) and learned slicers (`LearnedSlicer`, experimental).
- **Other problems**: partial, unbalanced and Gromov-Wasserstein OT, each sliced and lifted, and sliced Wasserstein
  barycenters, with a fair version. Gromov-Wasserstein and partial OT on the circle are experimental.
- **Many distributions**: multi-marginal OT, pairwise distances, kernels and embeddings, for any projection on the line, and vertical sliced Wasserstein (experimental).
- **Summaries**: sketches of clouds with error bounds (`sliced_sketch`), and distribution functions that combine across
  machines (`CDFStream`, `cdf_sliced_wasserstein`), also for Gaussian mixtures.
- **Without projections**: `fast_sliced_wasserstein`, a formula for high dimension.
- **Quantile estimators**: trimmed, grid, linear, kernel, spline and k-means ones for point clouds (`quantile=`), and streams
  (`SlicedStream`) with KLL sketches or random samples. All of them give distances and plans (`stream_sliced_plan`).
- **Backends**: NumPy, PyTorch and JAX, on CPU and GPU, with batches and automatic differentiation.
- **Seeds**: an integer `rng` never repeats the random numbers of data made with the same seed.
- **Less memory** with many projections (`chunk_size=`), for distances, plans, pairwise distances, kernels and embeddings.
- **Extension interfaces** for new projections, reducers, costs, solvers, samplers and quantile estimators.
- Documentation with guides, notebooks and an examples gallery.

[Unreleased]: https://github.com/sliced-transport/python-sliced-transport/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/sliced-transport/python-sliced-transport/releases/tag/v0.1.0
