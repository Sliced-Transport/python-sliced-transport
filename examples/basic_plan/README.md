# A first transport plan

Which point of one cloud goes to which point of the other? Each projection on a line gives a matching by sorting. The method
Min-SWGG (`st.min_swgg`) keeps the matching with the lowest cost among many projections.

![A plan between a blob and a circle, drawn as lines and as a matrix](outputs/plan.png)

Left: one line per matched pair. Right: the same plan as a matrix, with one entry in every row and column because the clouds have the same size.

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, angle = rng.normal(size=(40, 2)) * 0.4, rng.uniform(0, 2 * np.pi, 40)
Y = 2 * np.stack([np.cos(angle), np.sin(angle)], axis=1)

distance, plan = st.min_swgg(X, Y, n_projections=200, rng=0, return_plan=True)
print(plan.i[:3], plan.j[:3], plan.w[:3])               # source, target and mass (share of the weight) of the first pairs
P = plan.to_dense()                                     # the matrix (40, 40)
```

## Good to know

- **The plan is stored as a list of pairs**, which stays small for large clouds. Use `to_dense()` only for small ones.
- **The rows of `P` sum to the weights of `X`**, and its columns to the weights of `Y`.
- **The distance is an upper bound** of the Wasserstein distance, because the plan is one of the possible plans.

**Next:** [Compare several kinds of plans](../matching_2d/README.md).

## Run it

```bash
pip install matplotlib
cd examples/basic_plan
python plan.py            # a few seconds on a CPU
```

## Methods and papers

- **Min-SWGG** (`st.min_swgg`): G. Mahey, L. Chapel, G. Gasso, C. Bonet, N. Courty. [Fast Optimal Transport through Sliced Generalized Wasserstein Geodesics](https://arxiv.org/abs/2307.01770). NeurIPS 2023.
