# Compare patients from small summaries of their cells

A small summary of each cloud of cells can replace the cells, to find the most similar patient or to compare data that cannot
leave its hospitals.

![Error of the sketches, search of the nearest patient, and error of the pooled distance](outputs/summaries.png)

Left: largest error over all pairs of patients. Middle: nearest patients found and excluded. Right: distance between three
hospitals together and a reference.

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
patient1, patient2 = rng.normal(size=(2000, 5)), rng.normal(size=(1500, 5)) + 0.5

mu = st.sliced_sketch(patient1, n_atoms=16, n_projections=50, rng=0)
nu = st.sliced_sketch(patient2, n_atoms=16, theta=mu.theta)              # the same projections
value, lower, upper = st.sketch_sliced_wasserstein(mu, nu, return_bounds=True)
print(f"{lower:.2f} <= distance <= {upper:.2f}, sketch: {value:.2f}")     # 0.51 <= distance <= 0.57, sketch: 0.56

hospital1 = st.CDFStream(5, radius=8.0,  n_projections=10000, rng=0)     # all the cells are in a ball of radius 8
hospital2, reference = hospital1.twin(), hospital1.twin()
hospital1.update(patient1[:1000])
hospital2.update(patient1[1000:])
reference.update(patient2)
hospital1.merge(hospital2)                                               # adds the cells of hospital 2 to hospital 1
pooled = st.cdf_sliced_wasserstein(hospital1, reference)
print(f"{pooled:.2f}")                                                    # 0.49
```

The code splits one patient between two hospitals; the experiment uses three. For `CDFStream`, use the smallest radius that
contains the data: a larger one adds noise. Both distances above estimate the same number, about 0.50, with different
projections.

## What we see

30 patients with about 1500 cells of five measurements, 50 projections. Errors are against the distances from all cells with
the same projections (median between two patients: 1.00).

| points per projection | numbers stored per patient | largest error | the same, equal levels | mean width of the bounds | nearest patient correct | excluded by the bounds |
|---|---|---|---|---|---|---|
| 2 | 200 | 0.88 | 0.70 | 2.26 | 60% | 0% |
| 4 | 400 | 0.44 | 0.61 | 1.09 | 73% | 8% |
| 8 | 800 | 0.22 | 0.42 | 0.43 | 77% | 46% |
| 16 | 1600 | 0.089 | 0.27 | 0.13 | 97% | 81% |

- **From 4 points per projection, sketches have the smaller largest error**, with the same storage. In seven other sets of
  patients with 16 points, it is 0.09 for sketches and 0.23 for equal levels on average. The mean error over the pairs is
  smaller for equal levels with 4 points, and for sketches with 16.
- **The bounds contained every distance.** With 16 points they exclude 81% of the other patients.
- **Sketches pay off for large or many clouds.** Here all exact distances take 0.7 s and building the 30 sketches with 16 points 11 s, so the gain
  is storage: 1600 numbers instead of 7650 per patient.
- **Averages from the hospitals are enough** for the pooled distance: the error is 27% with 300, 5% with 10,000 and 2% with
  30,000 projections.

## Run it

```bash
pip install matplotlib
cd examples/cloud_summaries
python summaries.py            # about 2 min on a CPU
```

## Details

- Synthetic data: four kinds of cells in different proportions and places, one of them rare (at most 6%).
- Equal levels: `st.GridQuantile(2 * n_atoms)`, the same storage as the sketch.
- Hospital errors are root mean squares over 20 seeds, relative to all cells with 5000 projections.
- Sending averages instead of cells does not by itself guarantee privacy.

## Methods and papers

- **Sketches with bounds** (`st.sliced_sketch`, `st.sketch_sliced_wasserstein`): E. Akbari, J. Liu, K. Hamm, S. Kolouri. [Sliced Wasserstein Sketches with Error Certificates](https://arxiv.org/abs/2610.20788). arXiv:2610.20788, 2026.
- **Distances from distribution functions** (`st.CDFStream`, `st.cdf_sliced_wasserstein`): C. Vauthier, Q. Mérigot, A. Korba. [Highly Data Parallelizable Estimation of the Sliced-Wasserstein Distance Using Cumulative Distribution Functions](https://arxiv.org/abs/2606.30310). arXiv:2606.30310, 2026.
- **Sliced Wasserstein distance** (`st.sliced_wasserstein`): N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.
