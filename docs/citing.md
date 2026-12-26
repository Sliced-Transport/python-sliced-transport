# How to cite

```{index} ! citation, ! bibtex
```

## The library

If you use PST in published work, please cite the software:

```bibtex
@software{sliced_transport,
  author  = {Khai Nguyen},
  title   = {PST: Python Sliced Transport},
  year    = {2026},
  url     = {https://github.com/sliced-transport/python-sliced-transport},
  version = {0.1.0}
}
```

## The tutorial

For sliced optimal transport in general, please cite the tutorial
[*An Introduction to Sliced Optimal Transport: Foundations, Advances, Extensions, and Applications*](https://www.emerald.com/ftcgv/article/17/3-4/171/1338199/An-introduction-to-sliced-optimal-transport):

```bibtex
@article{nguyen2025introduction,
  author  = {Khai Nguyen},
  title   = {An Introduction to Sliced Optimal Transport: Foundations, Advances, Extensions, and Applications},
  journal = {Foundations and Trends in Computer Graphics and Vision},
  volume  = {17},
  number  = {3-4},
  pages   = {171--406},
  year    = {2025},
  doi     = {10.1561/0600000119}
}
```

## The methods

Please also cite the papers behind the methods you use. The docstrings of the methods and the
guide pages also give their references. [Differences from the papers](differences.md) lists the choices of PST that can
change a value.

### Sliced distances

- **Sliced Wasserstein**: J. Rabin, G. Peyré, J. Delon, M. Bernot.
  *Wasserstein barycenter and its application to texture mixing.* SSVM 2011;
  N. Bonneel, J. Rabin, G. Peyré, H. Pfister. *Sliced and Radon Wasserstein
  barycenters of measures.* Journal of Mathematical Imaging and Vision, 51,
  2015.
- **Energy-based sliced Wasserstein** (`energy_based_sliced_wasserstein`, `Softmax`): K. Nguyen, N. Ho. *Energy-based sliced
  Wasserstein distance.* NeurIPS 2023.
- **Spherical sliced Wasserstein, semidiscrete $\mathrm{W}_2$ on the circle** (`spherical_sliced_wasserstein`, `SphereToCircle`):
  C. Bonet, P. Berg, N. Courty, F. Septier, L. Drumetz, M.-T. Pham.
  *Spherical sliced-Wasserstein.* ICLR 2023.
- **Linear spherical sliced OT**: X. Liu, Y. Bai, R. Díaz Martín, K. Shi, A. Shahbazi, B. A. Landman, C. Chang,
  S. Kolouri. *Linear spherical sliced optimal transport: A fast metric for comparing spherical data.* ICLR 2025. The
  linear circular OT cost is from R. Diaz Martin, I. Medri, Y. Bai, X. Liu, K. Yan, G. K. Rohde, S. Kolouri.
  *LCOT: Linear circular optimal transport.* ICLR 2024, arXiv:2310.06002.
- **Stereographic spherical sliced Wasserstein**: H. Tran, Y. Bai, A. Kothapalli, A. Shahbazi, X. Liu,
  R. Diaz Martin, S. Kolouri. *Stereographic spherical sliced Wasserstein distances.* ICML 2024.
- **Generalized sliced Wasserstein** (`Circular`): S. Kolouri, K. Nadjahi,
  U. Simsekli, R. Badeau, G. K. Rohde. *Generalized Sliced Wasserstein
  Distances.* NeurIPS 2019, arXiv:1902.00434.
- **Convolution sliced Wasserstein** (`Convolution`,
  `convolution_sliced_wasserstein`): K. Nguyen, N. Ho. *Revisiting Sliced
  Wasserstein on Images: From Vectorization to Convolution.* NeurIPS 2022,
  arXiv:2204.01188.
- **Sliced Orlicz-Wasserstein** (`Orlicz`, `sliced_orlicz_wasserstein`):
  B. T. Tran, K. Nguyen. *Sliced Orlicz-Wasserstein.* arXiv:2609.32847, 2026.
- **Sliced partial OT** (`sliced_partial_ot`, `PartialLineSolver`): N. Bonneel,
  D. Coeurjolly. *SPOT: Sliced partial optimal transport.* ACM Transactions on
  Graphics 38(4), 2019. Y. Bai, B. Schmitzer, M. Thorpe, S. Kolouri. *Sliced
  optimal partial transport.* CVPR 2023. L. Chapel, R. Tavenard. *One for all and
  all for one: Efficient computation of partial Wasserstein distances on the
  line.* ICLR 2025.
- **Partial OT on the circle** (`PartialCircleSolver`): S. Kolouri. *Partial
  optimal transport on the circle for all transported masses in O(N log N).*
  arXiv:2608.23910, 2026.
- **Sliced unbalanced OT** (`sliced_unbalanced_ot`, `unbalanced_sliced_ot`):
  C. Bonet, K. Nadjahi, T. Séjourné, K. Fatras, N. Courty. *Slicing unbalanced
  optimal transport.* TMLR 2025. The 1D solver (`UnbalancedLineSolver`) extends
  T. Séjourné, F.-X. Vialard, G. Peyré. *Faster unbalanced optimal transport:
  Translation invariant Sinkhorn and 1-D Frank-Wolfe.* AISTATS 2022.
- **Sliced Gromov-Wasserstein** (`sliced_gromov_wasserstein`): X. Gong, G. Rioux,
  Z. Goldfeld. *Sliced inner product Gromov-Wasserstein distances.* NeurIPS 2026,
  [arXiv:2605.08546](https://arxiv.org/abs/2605.08546). It builds on T. Vayer,
  R. Flamary, N. Courty, R. Tavenard, L. Chapel. *Sliced Gromov-Wasserstein.*
  NeurIPS 2019. The lifted version (`lifted_gromov_wasserstein`) keeps the best
  projection, as in A. Shahbazi, X. Liu, P. He, S. Kolouri. *Min generalized sliced
  Gromov Wasserstein: A scalable path to Gromov Wasserstein.* 2026,
  [arXiv:2605.13753](https://arxiv.org/abs/2605.13753), who also learn nonlinear
  projections.
- **Max-sliced Wasserstein** (`max_sliced_wasserstein`): I. Deshpande, Y.-T. Hu, R. Sun, A. Pyrros,
  N. Siddiqui, S. Koyejo, Z. Zhao, D. Forsyth, A. Schwing. *Max-sliced
  Wasserstein distance and its use for GANs.* CVPR 2019.
- **Max-K-sliced Wasserstein** (`max_k_sliced_wasserstein`): B. Dai, U. Seljak.
  *Sliced Iterative Normalizing Flows.* ICML 2021.
- **Optimal Sliced Wasserstein** (`optimal_sliced_wasserstein`,
  `sliced_transport.nonlinear`): K. Nguyen. *Optimal Sliced Wasserstein via
  Slicing Measures.* [arXiv:2612.38371](https://arxiv.org/abs/2612.38371), 2026.
- **Distributional sliced Wasserstein**, which optimizes the distribution of the directions (not in PST, for reference):
  K. Nguyen, N. Ho, T. Pham, H. Bui. *Distributional Sliced-Wasserstein and Applications to Generative Modeling.*
  ICLR 2021, [arXiv:2002.07367](https://arxiv.org/abs/2002.07367).
- **Observable Wasserstein distance** (`nonlinear.observable_wasserstein`):
  E. Lopes dos Santos, L. V. Mauri, W. Mio, T. Needham. *The Observable
  Wasserstein Distance.* arXiv:2605.09916, 2026.

### Transport plans

- **Sliced and lifted transport plans** (`sliced_plan`, `lifted_sliced_ot`,
  `Min`, `Softmin`): M. Rowland, J. Hron, Y. Tang, K. Choromanski, T. Sarlos,
  A. Weller. *Orthogonal Estimation of Wasserstein Distances.* AISTATS 2019,
  arXiv:1903.03784 (average cost of the projections' plans); G. Mahey, L. Chapel, G. Gasso, C. Bonet, N. Courty.
  *Fast Optimal Transport through Sliced Generalized Wasserstein Geodesics.*
  NeurIPS 2023, arXiv:2307.01770; L. Chapel, R. Tavenard, S. Vaiter. *Differentiable Generalized Sliced
  Wasserstein Plans.* NeurIPS 2025, arXiv:2505.22049 (nonlinear and hyperbolic projections,
  and the search over directions of `min_swgg(n_steps=...)` and `optimize_lifted_slice`); X. Liu, R. Díaz Martín, Y. Bai, A. Shahbazi,
  M. Thorpe, A. Aldroubi, S. Kolouri. *Expected Sliced Transport Plans.* ICLR
  2025, arXiv:2410.12176. For general measures: E. Tanguy, L. Chapel, J. Delon.
  *Sliced Transport Plans.* 2025, arXiv:2508.01243.
- **Sliced potentials and amortized OT** (`sliced_potentials`, `AmortizedOT`): M.-P. Truong, K. Nguyen. *Amortized
  Optimal Transport from Sliced Potentials.* NeurIPS 2026, arXiv:2604.15114.
- **Learned slicers** (`LearnedSlicer`): L. Chapel, R. Tavenard, S. Vaiter (2025), above, for network slicers and their training;
  X. Liu, E. Akbari, R. Diaz Martin, N. NaderiAlizadeh, S. Kolouri. *Efficient Transferable Optimal Transport via Min-Sliced
  Transport Plans.* NeurIPS 2026, arXiv:2511.19741, for one slicer shared by many pairs.
- **Sliced-regularized optimal transport** (`sliced_regularized_ot`,
  `sparse_sliced_regularized_ot`): K. Nguyen. *Sliced-Regularized
  Optimal Transport.* arXiv:2604.23944, 2026.

  ```bibtex
  @article{nguyen2026srot,
    title   = {Sliced-Regularized Optimal Transport},
    author  = {Khai Nguyen},
    journal = {arXiv preprint arXiv:2604.23944},
    year    = {2026},
    url     = {https://arxiv.org/abs/2604.23944}
  }
  ```

### Barycenters

- **Sliced Wasserstein barycenter** (`sliced_wasserstein_barycenter`):
  N. Bonneel, J. Rabin, G. Peyré, H. Pfister. *Sliced and Radon Wasserstein
  Barycenters of Measures.* Journal of Mathematical Imaging and Vision, 51, 2015.
- **Fair barycenter** (`fair=True`): K. Nguyen, H. Nguyen, N. Ho. *Towards
  Marginal Fairness Sliced Wasserstein Barycenter.* ICLR 2025, arXiv:2405.07482.

### Sliced multi-marginal OT

- **Sliced multi-marginal Wasserstein** (`sliced_multimarginal_wasserstein`):
  S. Cohen, A. Terenin, Y. Pitcan, B. Amos, M. P. Deisenroth, K. S. Sesh Kumar. *Sliced
  Multi-Marginal Optimal Transport.* NeurIPS Workshop on Optimal Transport and Machine Learning, 2021, arXiv:2102.07115.

### Iterative distribution transfer

- **IDT** (`SliceMatchingMap`): F. Pitié,
  A. C. Kokaram, R. Dahyot. *Automated colour grading using colour distribution
  transfer.* Computer Vision and Image Understanding, 107(1-2), 2007. Convergence for decreasing step sizes:
  S. Li, C. Moosmüller, Y. Wang. *Measure transfer via stochastic slicing and
  matching.* arXiv:2307.05705, 2023.

### Projections

- **Projections of hyperbolic spaces, positive definite matrices and products**:
  C. Bonet, L. Drumetz, N. Courty. *Sliced-Wasserstein Distances and Flows on
  Cartan-Hadamard Manifolds.* Journal of Machine Learning Research, 26(32),
  2025, arXiv:2403.06560. Hyperbolic spaces: also C. Bonet, L. Chapel, L. Drumetz, N. Courty. *Hyperbolic
  Sliced-Wasserstein via Geodesic and Horospherical Projections.* TAG-ML workshop at ICML 2023, PMLR 221,
  arXiv:2211.10066. Positive definite matrices: also C. Bonet, B. Malézieux, A. Rakotomamonjy, L. Drumetz,
  T. Moreau, M. Kowalski, N. Courty. *Sliced-Wasserstein on Symmetric Positive Definite Matrices for M/EEG
  Signals.* ICML 2023, arXiv:2303.05798.
- **Busemann projections of Gaussians** (`GaussianBusemann`,
  `GaussianBusemann1D`): C. Bonet, E. Cazelles, L. Drumetz, N. Courty.
  *Busemann Functions in the Wasserstein Space: Existence, Closed-Forms, and
  Applications to Slicing.* AISTATS 2026, arXiv:2510.04579.
- **Mixed and sliced-mixture projections of Gaussians** (`GaussianMix`,
  `GaussianSMix`): K. Nguyen, P. Mueller. *Summarizing Nonparametric Bayesian
  Mixture Posteriors - Sliced Optimal Transport Metrics for Gaussian Mixtures.*
  Journal of Computational and Graphical Statistics, 35(4), 2026,
  arXiv:2411.14674.
- **Slicing of Gaussian mixtures**: M. Piening, R. Beinert. *Slicing the Gaussian Mixture Wasserstein Distance.*
  TMLR 2025, arXiv:2504.08544.
- **Lifted sliced transport of Gaussian mixtures** (`gmm`): M.-P. Truong, K. Nguyen. *Lifted Sliced
  Optimal Transport for Mixtures of Gaussians.* In preparation. Code: https://github.com/tmp0810/LSOT_GMM. Mixture-Wasserstein distance:
  J. Delon, A. Desolneux. *A Wasserstein-Type Distance in the Space of Gaussian
  Mixture Models.* SIAM Journal on Imaging Sciences, 13(2), 2020.
- **Hierarchical hybrid sliced Wasserstein** (`HierarchicalHybrid`):
  K. Nguyen, N. Ho. *Hierarchical Hybrid Sliced Wasserstein: A Scalable Metric
  for Heterogeneous Joint Distributions.* NeurIPS 2024, arXiv:2404.15378.

### Projections and accuracy

- **Quasi-Monte Carlo sliced Wasserstein** (`GaussianQMC`, `EqualAreaQMC`,
  `SpiralQMC`, `EnergyQMC`, `FixedQMC`, randomized QMC): K. Nguyen,
  N. Bariletto, N. Ho. *Quasi-Monte Carlo for 3D Sliced Wasserstein.* ICLR
  2024.

  ```bibtex
  @inproceedings{nguyen2024quasi,
    title     = {Quasi-Monte Carlo for {3D} Sliced {W}asserstein},
    author    = {Khai Nguyen and Nicola Bariletto and Nhat Ho},
    booktitle = {International Conference on Learning Representations},
    year      = {2024},
    url       = {https://arxiv.org/abs/2309.11713}
  }
  ```
- **Minimal-variance directions** (`EnergyQMC("variance")`): X. S. Ni, X. Huo.
  *Certified Optimal Designs for Randomized Projection Estimators.*
  arXiv:2612.35792, 2026.
- **Orthogonal directions** (`SphereOrthogonal`): M. Rowland, J. Hron, Y. Tang,
  K. Choromanski, T. Sarlos, A. Weller. *Orthogonal estimation of Wasserstein
  distances.* AISTATS 2019.
- **Exact mean term** (`split_mean`) and **SW without projections** (`fast_sliced_wasserstein`, Eq. 14): K. Nadjahi, A. Durmus, P. E. Jacob, R. Badeau, U. Şimşekli.
  *Fast Approximation of the Sliced-Wasserstein Distance Using Concentration of Random Projections.*
  NeurIPS 2021, arXiv:2106.15427 (Proposition 2).
- **Control variate with an estimated weight** (LCV-SW, the default `split_mean="auto"`): K. Nguyen, N. Ho.
  *Sliced Wasserstein Estimation with Control Variates.* ICLR 2024, arXiv:2305.00402.

### Kernels, embeddings and streams

- **Kernels and embeddings**: S. Kolouri, Y. Zou, G. K. Rohde. *Sliced
  Wasserstein Kernels for Probability Distributions.* CVPR 2016; M. Carrière,
  M. Cuturi, S. Oudot. *Sliced Wasserstein Kernel for Persistence Diagrams.*
  ICML 2017; N. Naderializadeh, J. Comer, R. Andrews, H. Hoffmann, S. Kolouri.
  *Pooling by Sliced-Wasserstein Embedding.* NeurIPS 2021; D. Meunier,
  M. Pontil, C. Ciliberto. *Distribution Regression with Sliced Wasserstein
  Kernels.* ICML 2022, arXiv:2202.03926.
- **Vertical SW** (`vertical_sliced_wasserstein`): E. Akbari, A. Moradipari,
  K. Han, H. Pirsiavash, Y. Bai, R. Diaz Martin, S. Kolouri. *Vertical sliced
  Wasserstein distances for meta-measures.* arXiv:2610.20743, 2026.
- **Sketches with error bounds** (`sliced_sketch`, `KMeansQuantile`): E. Akbari, J. Liu, K. Hamm,
  S. Kolouri. *Sliced Wasserstein Sketches with Error Certificates.* arXiv:2610.20788, 2026.
- **Distribution functions** (`cdf_sliced_wasserstein`, `CDFStream`): C. Vauthier, Q. Mérigot, A. Korba. *Highly
  Data Parallelizable Estimation of the Sliced-Wasserstein Distance Using Cumulative Distribution Functions.*
  arXiv:2606.30310, 2026.
- **Streaming sliced Wasserstein** (`SlicedStream`, `KLL`): K. Nguyen. *Streaming
  Sliced Optimal Transport.* ICML 2026, arXiv:2505.06835; the sketch: Z. Karnin,
  K. Lang, E. Liberty. *Optimal Quantile Approximation in Streams.* FOCS 2016,
  arXiv:1603.05346. `Reservoir`: J. S. Vitter. *Random Sampling with a Reservoir.* ACM Transactions on Mathematical
  Software 11(1), 1985.
- **Linear interpolation of the quantiles** (`LinearQuantile`): R. Carpintero Perez, S. da Veiga, J. Garnier, B. Staber.
  *Gaussian Process Regression with Sliced Wasserstein Weisfeiler-Lehman Graph Kernels.* AISTATS 2024.

### Quantile estimators

- **Trimmed** (`TrimmedQuantile`): A. Munk, C. Czado. *Nonparametric validation of similar distributions and assessment of
  goodness of fit.* JRSS-B 60, 1998; T. Manole, S. Balakrishnan, L. Wasserman. *Minimax confidence intervals for the sliced
  Wasserstein distance.* EJS 16, 2022, arXiv:1909.07862.
- **Kernel** (`KernelQuantile`): S. J. Sheather, J. S. Marron. *Kernel quantile estimators.* JASA 85, 1990; M. C. Jones.
  *Estimating densities, quantiles, quantile densities and density quantiles.* AISM 44, 1992.
- **Spline** (`SplineQuantile`): J. A. Gregory, R. Delbourgo. *Piecewise rational quadratic interpolation to monotonic data.*
  IMA Journal of Numerical Analysis 2, 1982; B. Dai, U. Seljak. *Sliced iterative normalizing flows.* ICML 2021,
  arXiv:2007.00674.

### 1D transport on the circle

- **Circle, cut search (DSS)**: J. Delon, J. Salomon, A. Sobolevski. *Fast
  transport optimization for Monge costs on the circle.* SIAM Journal on
  Applied Mathematics, 70(7), 2010.
- **Circle, level median for $\mathrm{W}_1$**: S. Hundrieser, M. Klatt, A. Munk.
  *The statistics of circular optimal transport.* In Directional Statistics for
  Innovative Applications, pages 57-82, Springer, 2022.

### Examples and tests

- **Distance between labeled datasets** (example `dataset_distance`): K. Nguyen, H. Nguyen, T. Pham, N. Ho.
  *Lightspeed Geometric Dataset Distance via Sliced Optimal Transport.* ICML 2025, PMLR 267.
- **Determinantal point processes of distributions** (example): K. Nguyen, Y. Ni,
  E. Juarez-Colunga, P. Mueller. *Distributional Determinantal Point Process for
  Repulsive Clustering of Distributions.* arXiv:2607.21847, 2026.
- **POT**, used as the reference implementation in the tests: R. Flamary et al.
  *POT: Python Optimal Transport.* Journal of Machine Learning Research,
  22(78), 2021.
