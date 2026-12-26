# Embeddings of digits, spread on the sphere

A network learns without labels to send two distorted copies of an image to nearby points of the sphere $\mathbb{S}^2$. Alone,
this loss sends all images to one point. Which term keeps the points spread?

![Embeddings with and without a uniformity term, and the accuracy with every term](outputs/uniform_embeddings.png)

Left: 500 new digits on a map of the sphere, each point drawn as its digit (unseen by the network). Alignment alone puts all points at
one place; a uniformity term spreads them. Right: the accuracy with every term.

## The key code

`st.spherical_sliced_wasserstein_uniform` compares points of the sphere with the uniform law. It has a closed form on each great
circle (a circle on the sphere as large as the sphere), so no uniform sample is drawn:

```python
import torch
import sliced_transport as st

torch.manual_seed(0)
X = torch.randn(256, 10)                                              # any data
network = torch.nn.Linear(10, 3)
optimizer = torch.optim.Adam(network.parameters(), lr=0.01)

for step in range(300):
    A, B = (torch.nn.functional.normalize(network(X + 0.1 * torch.randn_like(X)), dim=1) for _ in range(2))
    alignment = ((A - B) ** 2).sum(1).mean()                          # the two copies go to the same place
    spread = sum(st.spherical_sliced_wasserstein_uniform(Z, n_projections=32) ** 2 for Z in (A, B)) / 2
    loss = alignment + 20 * spread
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

Two other distances take a uniform sample as the second cloud. LSSOT (linear spherical sliced OT) compares linear embeddings
of the points on great circles, and S3W (stereographic sliced Wasserstein) maps the sphere to a flat space first:

```python
U = torch.nn.functional.normalize(torch.randn(256, 3), dim=1)
st.linear_spherical_sliced_ot(A, U, n_projections=32)
st.stereographic_sliced_wasserstein(A, U, n_projections=32)
```

## What we see

The results are means over 5 seeds on 500 new digits, with the best of four weights for each term ([table](#results)). The
accuracy is that of the 20 nearest neighbors on the sphere.

- **A uniformity term is needed.** Without it, the points collapse and the accuracy falls below that of an untrained network.
- **The four terms reach about the same accuracy**, 0.74 to 0.76. The differences are smaller than the spread between seeds.
- **More uniform is not better.** A weight four times the best one gives more uniform points but a lower accuracy (about 0.70
  with the largest weights). The weight matters more than the choice of the term.
- **All four terms can spread the points well.** With its best weight for that, each reaches a distance to uniform of 0.17 to
  0.22, close to the 0.14 of a uniform sample.
- **The closed form is the fastest sliced term** and needs no uniform sample. The Gaussian kernel uses all pairs, and takes 15 ms
  per step for 256 points, against 19 for SSW.

**The limit: three dimensions are few for ten digits.** The 20 nearest neighbors of the raw pixels have an accuracy of 0.97. We use
$\mathbb{S}^2$ because we can draw it, and the digits of scikit-learn are easy without any learning.

## Run it

```bash
pip install torch pot scikit-learn matplotlib
cd examples/uniform_embeddings
python uniform_embeddings.py            # about 2 min on an RTX 3060
```

## Details

### Results

Mean ± standard deviation of 5 seeds (first weights of the network), accuracy of the 20 nearest neighbors:

| uniformity term | weight | accuracy | distance $\mathrm{W}_2$ to uniform | ms per step (CPU) |
|---|---|---|---|---|
| none (alignment alone) |  | 0.21 ± 0.04 | 1.71 ± 0.00 | 11 |
| spherical SW to uniform (SSW) | 20 | 0.76 ± 0.01 | 0.27 ± 0.01 | 19 |
| LSSOT to a uniform sample | 20 | 0.75 ± 0.01 | 0.26 ± 0.02 | 30 |
| S3W to a uniform sample | 5 | 0.74 ± 0.02 | 0.26 ± 0.01 | 22 |
| Gaussian kernel | 0.25 | 0.76 ± 0.02 | 0.24 ± 0.02 | 15 |
| untrained network | | 0.35 ± 0.02 | 1.02 ± 0.37 | |
| uniform sample | | | 0.14 ± 0.01 | |

### The weight of the term

Accuracy, and distance to uniform in parentheses, for four weights of each term:

| uniformity term | smallest weight | second | third | largest |
|---|---|---|---|---|
| SSW (5, 20, 80, 320) | 0.73 (0.53) | 0.76 (0.27) | 0.72 (0.21) | 0.71 (0.20) |
| LSSOT (5, 20, 80, 320) | 0.73 (0.53) | 0.75 (0.26) | 0.72 (0.22) | 0.70 (0.25) |
| S3W (1, 5, 20, 80) | 0.72 (0.61) | 0.74 (0.26) | 0.72 (0.21) | 0.69 (0.23) |
| Gaussian kernel (0.12, 0.25, 1, 4) | 0.71 (0.52) | 0.76 (0.24) | 0.73 (0.18) | 0.69 (0.17) |

### Settings

- 1,797 digits of scikit-learn, 500 held out. The two copies are moved by up to one pixel, with noise of standard deviation 0.1.
- Two hidden layers of 256 units, Adam with step size 0.001, 400 steps, batches of 256, 32 projections.
- The loss is the alignment plus the weight times the term (sliced distances squared; for the kernel, the log of the mean of
  $\exp(-2 \|x - y\|^2)$).
- The best weight is picked with the labels of the same 500 digits, so the accuracies are slightly optimistic.
- Distance to uniform: exact $\mathrm{W}_2$, angle as distance, to 500 evenly spread points.

## Methods and papers

- **Self-supervised learning with a spherical sliced distance** (`st.spherical_sliced_wasserstein_uniform`): C. Bonet, P. Berg,
  N. Courty, F. Septier, L. Drumetz, M.-T. Pham. [Spherical Sliced-Wasserstein](https://arxiv.org/abs/2206.08780). ICLR 2023.
  Their Appendix C.7 has this experiment on CIFAR10, with a ResNet18 and the sphere $\mathbb{S}^2$.
- **LSSOT** (`st.linear_spherical_sliced_ot`): X. Liu, Y. Bai, R. Díaz Martín, K. Shi, A. Shahbazi, B. A. Landman, C. Chang,
  S. Kolouri. [Linear Spherical Sliced Optimal Transport: A Fast Metric for Comparing Spherical Data](https://arxiv.org/abs/2411.06055).
  ICLR 2025.
- **S3W** (`st.stereographic_sliced_wasserstein`): H. Tran, Y. Bai, A. Kothapalli, A. Shahbazi, X. Liu, R. Diaz Martin,
  S. Kolouri. [Stereographic Spherical Sliced Wasserstein Distances](https://arxiv.org/abs/2402.02345). ICML 2024.
- **Alignment and Gaussian kernel** (in the script): T. Wang, P. Isola.
  [Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere](https://arxiv.org/abs/2005.10242).
  ICML 2020.
- **Exact distance for the evaluation** (`ot.emd2`): R. Flamary et al.
  [POT: Python Optimal Transport](https://www.jmlr.org/papers/v22/20-451.html). Journal of Machine Learning Research 22(78), 2021.
