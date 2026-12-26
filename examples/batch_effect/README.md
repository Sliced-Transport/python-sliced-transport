# Batch effect: correct a table, then apply the same map to new rows

Can we learn a correction between two batches without paired rows, and use it on later rows? The second batch is distorted in
a way that mixes the columns. A linear map is best for mild distortions, IDT for strong ones.

![New rows before and after the correction, and the error of four methods](outputs/batch_effect.png)

Left and middle: two of four features, bend 0.8. New rows (blue) move back onto the clean batch (vermillion). Right: their
distance to the true values (lower is better).

## The key code

`st.SliceMatchingMap` is iterative distribution transfer (IDT). Each step picks random orthogonal axes and matches the two
batches along each axis. The steps are stored, so the map applies to new rows:

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
mix = np.array([[1.5, 0.5], [0.5, 0.8]])
clean = rng.standard_normal((400, 2)) + 2 * rng.integers(0, 2, (400, 1))        # rows of the clean batch
truth = rng.standard_normal((450, 2)) + 2 * rng.integers(0, 2, (450, 1))
batch, new = np.split(np.tanh(truth / 3) @ mix + 1, [400])                      # distorted batch, and 50 later rows

idt = st.SliceMatchingMap(n_steps=10, n_quantiles=20, rng=0).fit(batch, clean)  # no labels, no pairs
fixed = idt.transform(new)                                                      # the same map on the new rows

print(np.sqrt(np.mean((new - truth[400:]) ** 2)), np.sqrt(np.mean((fixed - truth[400:]) ** 2)))    # 1.06 -> 0.31
```

## What we see

Error (RMSE) on the held-out rows / accuracy of a classifier trained on the clean batch. Breast cancer table, 4 features,
mean of 20 seeds. A bend of 0 is a linear distortion:

| method | bend 0 | bend 0.6 | bend 0.8 | bend 0.9 |
|---|---|---|---|---|
| no correction | 1.04 / 0.711 | 1.11 / 0.630 | 1.18 / 0.602 | 1.22 / 0.593 |
| quantiles per feature | 0.31 / 0.912 | 0.35 / 0.901 | 0.42 / 0.891 | 0.48 / 0.884 |
| linear OT map | **0.15 / 0.930** | **0.28 / 0.925** | 0.39 / 0.907 | 0.46 / 0.893 |
| IDT | 0.27 / 0.914 | 0.31 / 0.905 | **0.38** / 0.899 | **0.44** / 0.891 |
| true values | 0 / 0.933 | 0 / 0.933 | 0 / 0.933 | 0 / 0.933 |

- **Any correction is much better than none.**
- **Try the linear map (between Gaussians) first.** At bend 0 it has a smaller error than IDT for all 20 seeds.
- **IDT has the smaller error for strong bends** (15 of the 20 seeds at bend 0.8, 14 at bend 0.9), by little. At these
  bends, the accuracies of the two differ by at most 0.01, also with 80 other seeds.
- **IDT needs many rows per feature** (see [Details](#details)).

**The limit: the two batches must have the same mix of classes.** All these maps make the two distributions equal, so
they also remove real differences. If we keep only a quarter of the benign rows in the distorted batch, the accuracy at
bend 0 falls from 0.914 to 0.800 for IDT, and from 0.930 to 0.845 for the linear map.

## Run it

```bash
pip install pot scikit-learn matplotlib
cd examples/batch_effect
python batch_effect.py            # about 10 s on a CPU
```

## Details

- **Data.** The breast cancer table of scikit-learn (569 rows): 40 % clean batch, 40 % distorted batch, 20 % held out. The 4
  features are the mean radius, texture, smoothness and concavity, scaled with the clean batch.
- **Distortion.** Along random orthogonal axes, values are multiplied by a factor between 0.5 and 2, positive values also by
  1 - bend, and everything is shifted.
- **Baselines.** The linear map is the optimal map between Gaussians fitted to the batches. Quantile matching uses 20 quantiles
  per feature, as IDT does. If the distortion acts on each column alone, it is the simplest tool.
- **Rows per feature.** The batches have about 227 rows. With 2 features, IDT beats the linear map from bend 0.6 on. With 10
  features, the linear map has the smaller mean error for every bend.
- **Settings of IDT.** We chose 10 steps and 20 quantiles after looking at errors on this table, so its numbers are slightly
  optimistic. With the default of 256 quantiles, IDT does not beat the linear map here.

## Methods and papers

- **Iterative distribution transfer (IDT)** (`st.SliceMatchingMap`): F. Pitié, A. C. Kokaram, R. Dahyot. [Automated Colour Grading Using Colour Distribution Transfer](https://doi.org/10.1016/j.cviu.2006.11.011). Computer Vision and Image Understanding 107(1-2), 2007.
- **Linear OT map, for comparison**: M. Gelbrich. [On a Formula for the L2 Wasserstein Metric between Measures on Euclidean and Hilbert Spaces](https://doi.org/10.1002/mana.19901470121). Mathematische Nachrichten 147(1), 1990.
