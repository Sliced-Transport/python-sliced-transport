# A learned slicer for transport plans

A slicer learned once gives cheap transport plans for new pairs. `st.LearnedSlicer` trains a small network that puts the
points of both clouds on a line.

![Plans of exact OT, of the best line and of the learned network, and the learned function](outputs/learned_slicer.png)

Eight groups (blue) are matched with two moons (vermillion). A line mixes opposite groups. The plan of the network is close to
the exact one.

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
cloud = lambda n: rng.normal(size=(n, 2)) + 3 * rng.integers(0, 2, size=(n, 1))
pairs = [(cloud(100), cloud(100)) for _ in range(5)]        # one pair, or many similar ones

slicer = st.LearnedSlicer().fit(pairs, n_steps=200)         # "mlp" by default, or "linear", or your own PyTorch network
X, Y = cloud(1000), cloud(800)                              # a new pair, of any size
plan = slicer.plan(X, Y)                                    # its plan, without training
cost = slicer.transport_cost(X, Y)                          # sum of P_ij |x_i - y_j|^2
```

## What we see

**One pair.** Mean cost of 5 pairs of 256 points, each with its own slicer:

| exact OT | best line | learned network |
|---|---|---|
| 7.29 | 13.34 | 7.90 |

**New pairs**, turned by a small random angle. Slicers trained on 30 pairs of 256 points are used on 30 new pairs, and on 3
pairs of 4,000 points:

| slicer | cost, 256 points | time | cost, 4,000 points | time |
|---|---|---|---|---|
| one random projection | 23.06 | 0.2 ms | 23.95 | 0.5 ms |
| line, shared by all pairs | 15.04 | 0.3 ms | 14.77 | 0.8 ms |
| line optimized for each pair | 13.76 | 17 ms | 14.05 | 290 ms |
| **network, shared by all pairs** | **8.98** | 0.7 ms | **7.78** | 2.4 ms |
| exact OT (POT) | 7.52 | 3.8 ms | 7.18 | 1,800 ms |

![Transport cost on new pairs](outputs/new_pairs.png)

- **The network transfers:** with 4,000 points, its cost is 8% above the exact one (8% to 12% over three trainings).
- **For one small pair, use exact OT.** Training pays off with many pairs or many points.
- **New pairs must look like the training pairs.** Check a few against exact OT, or call `fit` again to continue training.

## Run it

```bash
pip install torch pot matplotlib
cd examples/learned_slicer
python learned_slicer.py            # about 1 min
```

## Methods and papers

- **Network slicers, trained on a smoothed cost** (`st.LearnedSlicer`): L. Chapel, R. Tavenard, S. Vaiter. [Differentiable Generalized Sliced Wasserstein Plans](https://arxiv.org/abs/2505.22049). NeurIPS 2025. The pair of the first figure is also from this paper.
- **One slicer for many pairs** (`fit` with several pairs, `batch_size`): X. Liu, E. Akbari, R. Diaz Martin, N. NaderiAlizadeh, S. Kolouri. [Efficient Transferable Optimal Transport via Min-Sliced Transport Plans](https://arxiv.org/abs/2511.19741). NeurIPS 2026. The paper trains with a smoothed sort. PST adds the noise to the values of the slicer and estimates the gradient as in the first paper.
- **Min-SWGG and its search** (`st.min_swgg`, `st.optimize_lifted_slice`): G. Mahey, L. Chapel, G. Gasso, C. Bonet, N. Courty. [Fast Optimal Transport through Sliced Generalized Wasserstein Geodesics](https://arxiv.org/abs/2307.01770). NeurIPS 2023.
