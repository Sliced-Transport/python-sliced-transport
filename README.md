<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/_static/pst-logo-dark.svg">
  <img alt="PST: Python Sliced Transport" src="docs/_static/pst-logo.svg" width="420">
</picture>

# PST: Python Sliced Transport

[![Tests](https://github.com/sliced-transport/python-sliced-transport/actions/workflows/tests.yml/badge.svg)](https://github.com/sliced-transport/python-sliced-transport/actions/workflows/tests.yml)
[![Docs](https://github.com/sliced-transport/python-sliced-transport/actions/workflows/docs.yml/badge.svg)](https://sliced-transport.github.io/python-sliced-transport/)
[![PyPI](https://img.shields.io/pypi/v/sliced-transport.svg)](https://pypi.org/project/sliced-transport/)
[![Python](https://img.shields.io/pypi/pyversions/sliced-transport.svg)](https://pypi.org/project/sliced-transport/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/sliced-transport/python-sliced-transport/blob/main/LICENSE)

**PST** (Python Sliced Transport) compares and matches point clouds with sliced optimal transport, with **NumPy**, **PyTorch** or **JAX**.
A point cloud is an array with one point per row. The Wasserstein distance is the smallest average cost of moving one cloud
onto the other. The sliced distance averages it over random 1D projections.

<img alt="Animation: a direction turns, the points of two clouds are projected on it and matched in order, and the squared distances are averaged" src="docs/_static/sliced_wasserstein.gif" width="100%">

The main distances run on a GPU and give gradients. For `jit` and `vmap`, see the [backend guide](https://sliced-transport.github.io/python-sliced-transport/user_guide/backends.html).

## Installation

```bash
pip install sliced-transport
```

Python >= 3.10. If PyTorch or JAX is installed, PST uses it when you pass its arrays.
`pip install "sliced-transport[all]"` installs both. The [API reference](https://sliced-transport.github.io/python-sliced-transport/api.html) says what
can change between versions.

## Simple usage

For most distances, pick a projection, pick a reducer, and choose the sliced version or the lifted one. Lifted means: match the
points with their 1D order, then pay the cost in the original space, which needs a ground cost and also gives a transport plan.

```python
import numpy as np
import sliced_transport as st

X, Y = np.random.default_rng(0).normal(size=(2, 500, 3))
st.Sliced(st.Linear(), st.Mean())(X, Y)
distance, plan = st.Lifted(st.Linear(), st.Min(), "euclidean")(X, Y, return_plan=True)
```

The usual distances are already implemented this way:

| Method | Call | The same, written out |
|---|---|---|
| Sliced Wasserstein (SW) | `st.sliced_wasserstein(X, Y)` | `st.Sliced(st.Linear(), st.Mean())(X, Y)` |
| Energy-based SW (EBSW) | `st.energy_based_sliced_wasserstein(X, Y)` | `st.Sliced(st.Linear(), st.Softmax())(X, Y)` |
| Spherical SW (rows of norm 1) | `st.spherical_sliced_wasserstein(X, Y)` | `st.Sliced(st.SphereToCircle(), st.Mean())(X, Y)` |
| Min-SWGG | `st.min_swgg(X, Y)` | `st.Lifted(st.Linear(), st.Min(), "euclidean")(X, Y)` |
| Expected sliced transport (EST) | `st.expected_sliced_transport(X, Y)` | `st.Lifted(st.Linear(), st.Mean(), "euclidean")(X, Y)` |

**New to sliced optimal transport?** For a tutorial on the methods and their applications, read
[*An Introduction to Sliced Optimal Transport: Foundations, Advances, Extensions, and Applications*](https://www.emerald.com/ftcgv/article/17/3-4/171/1338199/An-introduction-to-sliced-optimal-transport)
(Khai Nguyen, Foundations and Trends in Computer Graphics and Vision, 17(3-4), 2025).

## Fast, with little memory

- **One sort per cloud**: many clouds are sorted once each, not once per pair. The plan of one projection has at most `n + m` entries.
- **Chunks**: `chunk_size=100` gives the same result up to rounding; on a GPU, SW used 0.12 GB instead of 1.77 GB in about the same time.
- **Training**: `loss.backward()` with `chunk_size` took 0.16 GB instead of 2.09 GB, and twice the time. See [Save time and memory](https://sliced-transport.github.io/python-sliced-transport/user_guide/efficiency.html).

## Features

- **1D optimal transport** [[1]](#references) on the [line](https://sliced-transport.github.io/python-sliced-transport/user_guide/line.html) and the [circle](https://sliced-transport.github.io/python-sliced-transport/user_guide/circle.html) [[2]](#references) [[3]](#references) [[4]](#references), with exact costs and plans.
- **[Sliced and lifted distances](https://sliced-transport.github.io/python-sliced-transport/user_guide/distances.html)**: SW [[5]](#references) [[6]](#references), energy-based SW [[7]](#references), spherical SW [[4]](#references), lifted costs [[8]](#references) [[9]](#references), sliced Orlicz-Wasserstein [[10]](#references) and a formula without projections [[11]](#references).
- **[Projections](https://sliced-transport.github.io/python-sliced-transport/user_guide/projections.html)** for matrices and hyperbolic space [[12]](#references), Gaussian mixtures [[13]](#references) [[14]](#references) [[15]](#references), images [[16]](#references), mixed data [[17]](#references) and nonlinear circular ones [[18]](#references).
- **[Optimized](https://sliced-transport.github.io/python-sliced-transport/user_guide/optimal.html) and [quasi-Monte Carlo](https://sliced-transport.github.io/python-sliced-transport/user_guide/qmc.html) projections**: OSW [[19]](#references), Max-SW [[20]](#references), Max-K-SW [[21]](#references), QMC [[22]](#references), orthogonal directions [[23]](#references), and an automatic number of projections.
- **Other problems**: sliced [partial and unbalanced OT](https://sliced-transport.github.io/python-sliced-transport/user_guide/unbalanced.html) [[24]](#references) [[25]](#references) [[26]](#references) [[27]](#references) [[28]](#references), [Gromov-Wasserstein](https://sliced-transport.github.io/python-sliced-transport/user_guide/gromov.html) [[29]](#references), [sliced-regularized OT](https://sliced-transport.github.io/python-sliced-transport/user_guide/regularized.html) [[30]](#references) and [multi-marginal OT](https://sliced-transport.github.io/python-sliced-transport/user_guide/multimarginal.html) [[31]](#references).
- **[Plans](https://sliced-transport.github.io/python-sliced-transport/user_guide/plans.html) and learning**: average plans [[23]](#references) [[9]](#references), [learned slicers](https://sliced-transport.github.io/python-sliced-transport/user_guide/learned.html) [[32]](#references) [[33]](#references), [amortized OT](https://sliced-transport.github.io/python-sliced-transport/user_guide/amortized.html) [[34]](#references) (both experimental).
- **Many clouds**: [kernels and embeddings](https://sliced-transport.github.io/python-sliced-transport/user_guide/kernels.html) [[35]](#references) [[36]](#references) [[37]](#references) [[38]](#references) [[39]](#references), [sketches](https://sliced-transport.github.io/python-sliced-transport/user_guide/kernels.html) [[40]](#references), [barycenters](https://sliced-transport.github.io/python-sliced-transport/user_guide/barycenters.html) [[6]](#references) [[41]](#references), [distribution transfer](https://sliced-transport.github.io/python-sliced-transport/user_guide/transfer.html) [[42]](#references).
- **Data in batches or on several machines**: [Stream-SW](https://sliced-transport.github.io/python-sliced-transport/user_guide/streaming.html) [[43]](#references) [[44]](#references) and [distribution functions](https://sliced-transport.github.io/python-sliced-transport/user_guide/streaming_cdf.html) [[45]](#references).

## What PST adds

We did not find these in POT 0.9.7, OTT 0.6.0 or GeomLoss 0.3.1 (December 2026): [optimized sliced plans](https://sliced-transport.github.io/python-sliced-transport/user_guide/plans.html),
[sliced partial OT](https://sliced-transport.github.io/python-sliced-transport/user_guide/unbalanced.html), [sliced Gromov-Wasserstein](https://sliced-transport.github.io/python-sliced-transport/user_guide/gromov.html),
[sliced distances for matrices, hyperbolic space, images and Gaussian mixtures](https://sliced-transport.github.io/python-sliced-transport/user_guide/projections.html),
[learned slicers](https://sliced-transport.github.io/python-sliced-transport/user_guide/learned.html), [optimized slicing measures](https://sliced-transport.github.io/python-sliced-transport/user_guide/optimal.html),
[plans from estimated distribution functions](https://sliced-transport.github.io/python-sliced-transport/user_guide/streaming.html) and [amortized OT from sliced potentials](https://sliced-transport.github.io/python-sliced-transport/user_guide/amortized.html).

## More examples

Sliced Wasserstein distance with gradients (PyTorch):

```python
import torch
import sliced_transport as st

X = torch.randn(500, 3, requires_grad=True)
Y = torch.randn(400, 3) + 2.0
loss = st.sliced_wasserstein(X, Y, p=2, n_projections=200)      # new directions at every call
loss.backward()        # X.grad has shape (500, 3)
```

Exact 1D optimal transport between weighted measures (NumPy):

```python
import numpy as np
import sliced_transport as st

u, a = np.array([0.0, 1.0, 3.0]), np.array([0.2, 0.5, 0.3])
v, b = np.array([0.5, 2.0]), np.array([0.6, 0.4])
res = st.solve_line(u, v, a, b, cost=2.0, return_plan=True)
res.cost                          # W_2^2 = 0.55
res.plan.to_dense()               # (3, 2) optimal plan
st.quantile(u, [0.1, 0.5, 0.9], a)  # left-continuous quantiles: [0., 1., 3.]
```

See the
[documentation](https://sliced-transport.github.io/python-sliced-transport/).
AI agents can start from [`AGENTS.md`](https://github.com/sliced-transport/python-sliced-transport/blob/main/AGENTS.md).

## Related libraries

For general optimal transport, use [POT](https://pythonot.github.io/) [[46]](#references) or [OTT-JAX](https://ott-jax.readthedocs.io/), which
cover far more than sliced OT. PST focuses on the 1D and sliced case. The features that other libraries also provide are tested
against POT, and the benchmarks page of the docs has the timings.

## Citation

If you use PST in your research, please cite it (see
[`CITATION.cff`](https://github.com/sliced-transport/python-sliced-transport/blob/main/CITATION.cff); GitHub shows a "Cite this repository" button):

```bibtex
@software{sliced_transport,
  author  = {Khai Nguyen},
  title   = {PST: Python Sliced Transport},
  year    = {2026},
  url     = {https://github.com/sliced-transport/python-sliced-transport},
  version = {0.1.0}
}
```

For sliced optimal transport in general, please cite the tutorial:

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

Please also cite the papers behind the algorithms you use; see the [references](#references) and
the "How to cite" page of the documentation.

## Contributing

Contributions are welcome: bug reports, papers we should cover, examples and new methods, yours or from other papers. Start with
[Contribute](https://sliced-transport.github.io/python-sliced-transport/contribute.html). The detailed rules are in [CONTRIBUTING.md](https://github.com/sliced-transport/python-sliced-transport/blob/main/CONTRIBUTING.md) and the
[Code of Conduct](https://github.com/sliced-transport/python-sliced-transport/blob/main/CODE_OF_CONDUCT.md).

<!-- acknowledgments -->

## Acknowledgments

PST collects existing methods and resources on sliced optimal transport. [Khai Nguyen](https://khainb.com/) designed the library,
made the decisions and reviewed the contents. The code, tests, documentation and examples were prepared with
[Claude Code](https://claude.com/claude-code).
We thank the authors of the methods in PST and everyone who has contributed to the literature on sliced optimal transport.
We also thank the authors of [POT](https://pythonot.github.io/), which the tests use as a reference.

We welcome feedback: please report errors, missing references and suggestions in the
[issues](https://github.com/sliced-transport/python-sliced-transport/issues).

<!-- end acknowledgments -->

## References

1. G. Peyré, M. Cuturi. [Computational Optimal Transport](https://arxiv.org/abs/1803.00567). Foundations and Trends in Machine Learning 11(5-6), 2019.
2. S. Hundrieser, M. Klatt, A. Munk. [The Statistics of Circular Optimal Transport](https://arxiv.org/abs/2103.15426). Directional Statistics for Innovative Applications, pages 57-82, Springer, 2022.
3. J. Delon, J. Salomon, A. Sobolevski. [Fast Transport Optimization for Monge Costs on the Circle](https://arxiv.org/abs/0902.3527). SIAM Journal on Applied Mathematics 70(7), 2010.
4. C. Bonet, P. Berg, N. Courty, F. Septier, L. Drumetz, M.-T. Pham. [Spherical Sliced-Wasserstein](https://arxiv.org/abs/2206.08780). ICLR 2023.
5. J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011.
6. N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.
7. K. Nguyen, N. Ho. [Energy-Based Sliced Wasserstein Distance](https://arxiv.org/abs/2304.13586). NeurIPS 2023.
8. G. Mahey, L. Chapel, G. Gasso, C. Bonet, N. Courty. [Fast Optimal Transport through Sliced Generalized Wasserstein Geodesics](https://arxiv.org/abs/2307.01770). NeurIPS 2023.
9. X. Liu, R. Díaz Martín, Y. Bai, A. Shahbazi, M. Thorpe, A. Aldroubi, S. Kolouri. [Expected Sliced Transport Plans](https://arxiv.org/abs/2410.12176). ICLR 2025.
10. B. T. Tran, K. Nguyen. [Sliced Orlicz-Wasserstein](https://arxiv.org/abs/2609.32847). arXiv:2609.32847, 2026.
11. K. Nadjahi, A. Durmus, P. E. Jacob, R. Badeau, U. Şimşekli. [Fast Approximation of the Sliced-Wasserstein Distance Using Concentration of Random Projections](https://arxiv.org/abs/2106.15427). NeurIPS 2021.
12. C. Bonet, L. Drumetz, N. Courty. [Sliced-Wasserstein Distances and Flows on Cartan-Hadamard Manifolds](https://arxiv.org/abs/2403.06560). Journal of Machine Learning Research 26(32), 2025.
13. C. Bonet, E. Cazelles, L. Drumetz, N. Courty. [Busemann Functions in the Wasserstein Space: Existence, Closed-Forms, and Applications to Slicing](https://arxiv.org/abs/2510.04579). AISTATS 2026.
14. K. Nguyen, P. Mueller. [Summarizing Nonparametric Bayesian Mixture Posteriors - Sliced Optimal Transport Metrics for Gaussian Mixtures](https://arxiv.org/abs/2411.14674). Journal of Computational and Graphical Statistics 35(4), 2026.
15. M.-P. Truong, K. Nguyen. Lifted Sliced Optimal Transport for Mixtures of Gaussians. In preparation.
16. K. Nguyen, N. Ho. [Revisiting Sliced Wasserstein on Images: From Vectorization to Convolution](https://arxiv.org/abs/2204.01188). NeurIPS 2022.
17. K. Nguyen, N. Ho. [Hierarchical Hybrid Sliced Wasserstein: A Scalable Metric for Heterogeneous Joint Distributions](https://arxiv.org/abs/2404.15378). NeurIPS 2024.
18. S. Kolouri, K. Nadjahi, U. Simsekli, R. Badeau, G. K. Rohde. [Generalized Sliced Wasserstein Distances](https://arxiv.org/abs/1902.00434). NeurIPS 2019.
19. K. Nguyen. [Optimal Sliced Wasserstein via Slicing Measures](https://arxiv.org/abs/2612.38371). arXiv:2612.38371, 2026.
20. I. Deshpande, Y.-T. Hu, R. Sun, A. Pyrros, N. Siddiqui, S. Koyejo, Z. Zhao, D. Forsyth, A. Schwing. [Max-Sliced Wasserstein Distance and Its Use for GANs](https://arxiv.org/abs/1904.05877). CVPR 2019.
21. B. Dai, U. Seljak. [Sliced Iterative Normalizing Flows](https://arxiv.org/abs/2007.00674). ICML 2021.
22. K. Nguyen, N. Bariletto, N. Ho. [Quasi-Monte Carlo for 3D Sliced Wasserstein](https://arxiv.org/abs/2309.11713). ICLR 2024.
23. M. Rowland, J. Hron, Y. Tang, K. Choromanski, T. Sarlos, A. Weller. [Orthogonal Estimation of Wasserstein Distances](https://arxiv.org/abs/1903.03784). AISTATS 2019.
24. N. Bonneel, D. Coeurjolly. [SPOT: Sliced Partial Optimal Transport](https://doi.org/10.1145/3306346.3323021). ACM Transactions on Graphics 38(4), 2019.
25. Y. Bai, B. Schmitzer, M. Thorpe, S. Kolouri. [Sliced Optimal Partial Transport](https://arxiv.org/abs/2212.08049). CVPR 2023.
26. L. Chapel, R. Tavenard. [One for All and All for One: Efficient Computation of Partial Wasserstein Distances on the Line](https://openreview.net/forum?id=kzEPsHbJDv). ICLR 2025.
27. S. Kolouri. [Partial Optimal Transport on the Circle for All Transported Masses in O(N log N)](https://arxiv.org/abs/2608.23910). arXiv:2608.23910, 2026.
28. C. Bonet, K. Nadjahi, T. Séjourné, K. Fatras, N. Courty. [Slicing Unbalanced Optimal Transport](https://arxiv.org/abs/2306.07176). Transactions on Machine Learning Research, 2025.
29. X. Gong, G. Rioux, Z. Goldfeld. [Sliced Inner Product Gromov-Wasserstein Distances](https://arxiv.org/abs/2605.08546). NeurIPS 2026.
30. K. Nguyen. [Sliced-Regularized Optimal Transport](https://arxiv.org/abs/2604.23944). arXiv:2604.23944, 2026.
31. S. Cohen, A. Terenin, Y. Pitcan, B. Amos, M. P. Deisenroth, K. S. Sesh Kumar. [Sliced Multi-Marginal Optimal Transport](https://arxiv.org/abs/2102.07115). NeurIPS Workshop on Optimal Transport and Machine Learning, 2021.
32. L. Chapel, R. Tavenard, S. Vaiter. [Differentiable Generalized Sliced Wasserstein Plans](https://arxiv.org/abs/2505.22049). NeurIPS 2025.
33. X. Liu, E. Akbari, R. Diaz Martin, N. NaderiAlizadeh, S. Kolouri. [Efficient Transferable Optimal Transport via Min-Sliced Transport Plans](https://arxiv.org/abs/2511.19741). NeurIPS 2026.
34. M.-P. Truong, K. Nguyen. [Amortized Optimal Transport from Sliced Potentials](https://arxiv.org/abs/2604.15114). NeurIPS 2026.
35. S. Kolouri, Y. Zou, G. K. Rohde. [Sliced Wasserstein Kernels for Probability Distributions](https://arxiv.org/abs/1511.03198). CVPR 2016.
36. M. Carrière, M. Cuturi, S. Oudot. [Sliced Wasserstein Kernel for Persistence Diagrams](https://arxiv.org/abs/1706.03358). ICML 2017.
37. D. Meunier, M. Pontil, C. Ciliberto. [Distribution Regression with Sliced Wasserstein Kernels](https://arxiv.org/abs/2202.03926). ICML 2022.
38. N. Naderializadeh, J. Comer, R. Andrews, H. Hoffmann, S. Kolouri. [Pooling by Sliced-Wasserstein Embedding](https://papers.nips.cc/paper_files/paper/2021/hash/1bc2029a8851ad344a8d503930dfd7f7-Abstract.html). NeurIPS 2021.
39. E. Akbari, A. Moradipari, K. Han, H. Pirsiavash, Y. Bai, R. Diaz Martin, S. Kolouri. [Vertical Sliced Wasserstein Distances for Meta-Measures](https://arxiv.org/abs/2610.20743). arXiv:2610.20743, 2026.
40. E. Akbari, J. Liu, K. Hamm, S. Kolouri. [Sliced Wasserstein Sketches with Error Certificates](https://arxiv.org/abs/2610.20788). arXiv:2610.20788, 2026.
41. K. Nguyen, H. Nguyen, N. Ho. [Towards Marginal Fairness Sliced Wasserstein Barycenter](https://arxiv.org/abs/2405.07482). ICLR 2025.
42. F. Pitié, A. C. Kokaram, R. Dahyot. [Automated Colour Grading Using Colour Distribution Transfer](https://doi.org/10.1016/j.cviu.2006.11.011). Computer Vision and Image Understanding 107(1-2), 2007.
43. K. Nguyen. [Streaming Sliced Optimal Transport](https://arxiv.org/abs/2505.06835). ICML 2026.
44. Z. Karnin, K. Lang, E. Liberty. [Optimal Quantile Approximation in Streams](https://arxiv.org/abs/1603.05346). FOCS 2016.
45. C. Vauthier, Q. Mérigot, A. Korba. [Highly Data Parallelizable Estimation of the Sliced-Wasserstein Distance Using Cumulative Distribution Functions](https://arxiv.org/abs/2606.30310). arXiv:2606.30310, 2026.
46. R. Flamary et al. [POT: Python Optimal Transport](https://www.jmlr.org/papers/v22/20-451.html). Journal of Machine Learning Research 22(78), 2021.

## License

MIT; see [LICENSE](https://github.com/sliced-transport/python-sliced-transport/blob/main/LICENSE). Some pictures of the examples have
other terms, listed in [THIRD_PARTY_NOTICES.md](https://github.com/sliced-transport/python-sliced-transport/blob/main/THIRD_PARTY_NOTICES.md).
