# One-dimensional optimal transport

How far apart are two samples of numbers, and which point goes to which? In one dimension the answer is exact and only needs a sort.

![Two samples and their transport plan](outputs/line.png)

Left: a sample `x` of 300 numbers and a sample `y` of 200 numbers. Right: each dot is a matched pair, and its size is the mass, the share of the total weight it carries. The smallest
values go together, then the next ones, so the pairs always increase.

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
x, y = rng.normal(0, 1, 300), rng.gamma(2, 1, 200) + 3

result = st.solve_line(x, y, return_plan=True)          # cost |x - y|^2
distance = result.cost ** 0.5                           # the 2-Wasserstein distance
plan = result.plan                                      # x[plan.i[k]] sends the mass plan.w[k] to y[plan.j[k]]
```

## Good to know

- **The samples can have different sizes.** A point can then be split between several others: here 400 pairs for 300 and 200 points.
- **Weights** are the next arguments: `st.solve_line(x, y, a, b)`.
- **Another cost:** `cost=1` for $|x - y|$, or any convex (curving upward) function of the difference.

**Next:** [Compute a first sliced distance](../basic_distance/README.md), which averages this 1D problem over many directions.

## Run it

```bash
pip install matplotlib
cd examples/basic_line
python line.py            # a few seconds on a CPU
```

## Methods and papers

- **1D optimal transport** (`st.solve_line`): F. Santambrogio. [Optimal Transport for Applied Mathematicians](https://doi.org/10.1007/978-3-319-20828-2). Birkhäuser, 2015, chapter 2.
