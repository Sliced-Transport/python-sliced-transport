# Learn to transport: amortized OT

The plan of a new pair of clouds can be predicted from past pairs, and Sinkhorn then starts close to the answer. The model
combines the 1D potentials of 100 projections, with weights learned from 50 pairs.

![Exact and predicted plans of a new pair of digits and a new pair of blobs, and the error after some Sinkhorn iterations](outputs/amortized.png)

Gray lines: the mass that moves. Right: mean error on 50 new pairs, from zero (gray) or from the prediction (blue).

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
pairs = [(rng.normal(size=(100, 2)), rng.normal(size=(120, 2)) + rng.normal(size=2)) for _ in range(10)]      # past pairs
X, Y = rng.normal(size=(100, 2)), rng.normal(size=(120, 2)) + rng.normal(size=2)                              # a new pair

model = st.AmortizedOT(eps=0.1).fit(pairs)          # a list of (X, Y) or (X, Y, a, b)
P = model.plan(X, Y)                                # the plan of a new pair
P = model.plan(X, Y, n_iter=5)                      # the same, improved by 5 Sinkhorn iterations
```

## What we see

Mean L1 distance to the exact entropic plan (0 is exact, 2 is the worst):

| Sinkhorn iterations | digits, from zero | digits, from the prediction | blobs, from zero | blobs, from the prediction |
|---|---|---|---|---|
| 0 | 0.69 | **0.27** | 1.52 | **0.82** |
| 5 | 0.30 | **0.04** | 1.14 | **0.28** |
| 50 | 0.01 | **0.00** | 0.29 | **0.05** |

- **The prediction is a good start:** its error is 1.7 to 2.9 times smaller than from zero (two seeds).
- **A few iterations finish:** on the blobs, 5 after the prediction are about as accurate as 50 from zero, in 4 ms instead of
  16 ms per pair.
- Before any iteration, predicted plans cost 1.82 (digits) and 1.36 (blobs) times the exact ones.

## Run it

```bash
pip install matplotlib scikit-learn pot
cd examples/amortized_ot
python amortized.py            # about 30 s
```

## Details

- Digits: 8 x 8 images of scikit-learn as weights on a grid in the unit square, `eps = 0.02`. Blobs: mixtures of three blobs
  with 100 to 200 points, `eps = 0.1`.
- 10 training pairs were almost enough: errors 0.28 (digits) and 0.81 (blobs).
- On blobs with 4 times more points than in training, the error is similar, 0.72.
- Averaging the plans of the projections, without training, is much less accurate (0.89 and 1.25).
- The experiments of the paper are larger and compare with neural amortized OT.

## Methods and papers

- **Amortized OT from sliced potentials** (`st.AmortizedOT`): M.-P. Truong, K. Nguyen. [Amortized Optimal Transport from Sliced Potentials](https://arxiv.org/abs/2604.15114). NeurIPS 2026.
- **Sinkhorn, for comparison**: M. Cuturi. [Sinkhorn Distances: Lightspeed Computation of Optimal Transport](https://arxiv.org/abs/1306.0895). NeurIPS 2013.
