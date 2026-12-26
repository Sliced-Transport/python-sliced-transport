# Examples

Examples of `sliced_transport`, grouped by task. The Wasserstein distance is the smallest average cost of moving one point cloud
onto the other, and the sliced Wasserstein distance averages it over random 1D projections. A point cloud is a table with one
sample per row.

**Start here:** the six short scripts of [basic usage](#basic-usage), then [how to run an example](#running-an-example). The
other sections are complete applications, from common tasks to special topics.

Each application has **the key code**, **What we see** and **Run it**. Five folders also have a short
`minimal_*.py` script, a good first read: `abc`, `color_transfer`, `gradient_flow`, `matching_2d` and `two_sample_test`.

## Basic usage

| example | what it shows |
|---|---|
| [`basic_distance/`](basic_distance/) | A distance between two clouds, also by hand |
| [`basic_plan/`](basic_plan/) | Which point goes to which |
| [`basic_loss/`](basic_loss/) | Points that move to a target in PyTorch |
| [`basic_line/`](basic_line/) | Two samples of numbers: distance and plan |
| [`basic_pieces/`](basic_pieces/) | Change the reducer, projection, solver or quantiles |
| [`basic_many_clouds/`](basic_many_clouds/) | Distances between many clouds, and a map of them |

## Move and average shapes

| example | what it shows |
|---|---|
| [`gradient_flow/`](gradient_flow/) | Gradient flows of 3D clouds (bunny -> Armadillo and others); reducers, lifted cost, POT / JAX |
| [`barycenters_interpolation/`](barycenters_interpolation/) | Barycenters of 2D shapes, 3D clouds and 1D laws, fair barycenter, interpolation vs exact OT |
| [`points_with_normals/`](points_with_normals/) | Deforming a sphere into the Stanford bunny together with its normals |

## Train and fit models

| example | what it shows |
|---|---|
| [`sw_generative/`](sw_generative/) | A digit generator trained with the SW loss only |
| [`image_convolution/`](image_convolution/) | Convolution projections against linear ones as image losses |
| [`abc/`](abc/) | Approximate Bayesian computation with SW (Gaussian, g-and-k), rejection and sequential |

## Match points

| example | what it shows |
|---|---|
| [`matching_2d/`](matching_2d/) | Sliced plans in 2D and on the sphere, and combinations, up to 100,000 points |
| [`domain_adaptation_2d/`](domain_adaptation_2d/) | Carry labels to rotated two moons: exact OT, Sinkhorn, SROT, sliced plans |
| [`gromov_spaces/`](gromov_spaces/) | Shapes in spaces of different dimensions, and their matching |

## Learn a map

| example | what it shows |
|---|---|
| [`color_transfer/`](color_transfer/) | Color transfer with iterative distribution transfer (IDT), against other methods |
| [`batch_effect/`](batch_effect/) | Correct a distorted batch, also on new rows |
| [`gaussian_mixtures/`](gaussian_mixtures/) | Coupling and map between mixtures, color transfer |

## Test and monitor data

| example | what it shows |
|---|---|
| [`two_sample_test/`](two_sample_test/) | Two-sample tests with sliced statistics, against energy distance, MMD, exact W2 |
| [`tabular_drift/`](tabular_drift/) | Drift in a table: when to raise an alarm, and which column |
| [`streaming/`](streaming/) | Distances between streams that are never stored, change detection |

## Many measures

| example | what it shows |
|---|---|
| [`distribution_classification/`](distribution_classification/) | 3D objects as point clouds: recognize and map them |
| [`cloud_summaries/`](cloud_summaries/) | Small summaries of large clouds, with error bounds, and data in several hospitals |
| [`dataset_distance/`](dataset_distance/) | Distance between labeled datasets: s-OTDD (ICML 2025) and vertical SW against the exact OTDD |
| [`dpp_distributions/`](dpp_distributions/) | Exact DPP samples of diverse distributions |

## Handle outliers

| example | what it shows |
|---|---|
| [`orlicz_tails/`](orlicz_tails/) | Two-sample tests with the Huber function, with a few points far away |
| [`robust_quantiles/`](robust_quantiles/) | Estimate a distance with outliers or few points |
| [`partial_matching/`](partial_matching/) | Align a shape with missing parts and noise; plans that leave points out |

## Spheres and manifolds

| example | what it shows |
|---|---|
| [`spherical_density_fitting/`](spherical_density_fitting/) | Fit a density on the sphere S^2 with a flow; random vs quasi-Monte Carlo great circles |
| [`uniform_embeddings/`](uniform_embeddings/) | Spreading embeddings evenly on the sphere with a spherical distance as the loss |
| [`circular_times/`](circular_times/) | Daily schedules compared on the circle, test of uniformity |
| [`manifold_data/`](manifold_data/) | Flow in the Poincaré disk, covariance matrices of two sessions |

## Optimizing the slicing measure

| example | what it shows |
|---|---|
| [`optimized_slicing/`](optimized_slicing/) | Optimized projections against other lower bounds, and on new samples |
| [`changed_directions/`](changed_directions/) | Which directions changed: learned on one half, tested on the other |

## Speed and accuracy

| example | what it shows |
|---|---|
| [`projection_accuracy/`](projection_accuracy/) | Error of the automatic number of projections, and of samplers |
| [`learned_slicer/`](learned_slicer/) | A neural network slicer, trained on one pair or on many, against the best line and exact OT |
| [`amortized_ot/`](amortized_ot/) | Learn from some pairs of clouds, predict the plans of new ones, and use them to start Sinkhorn |

## Running an example

```bash
git clone https://github.com/sliced-transport/python-sliced-transport.git
cd python-sliced-transport
cd examples/<name>
python <script>.py --quick          # smoke test, writes to outputs/quick/ (not for basic usage)
python <script>.py                  # full run, about 8 min or less each on an RTX 3060
python -m pytest -q                 # tests of that example
```

- Each page lists what to `pip install`. PST itself is not needed: the scripts use the library of the repository (`src/`).
- Many applications take `--seed`, the first random seed. `benchmarks/example_seeds.py` gives the numbers about other seeds.
- `python benchmarks/reproduce.py <name>`, from the main folder, runs an example again and compares its numbers with the ones
  of these pages.
- The repository keeps the figures. The scripts write the tables of results (`outputs/*.json`, `*.md`) when you run them, and
  the numbers on the pages come from these tables.
- The data are synthetic, come with scikit-learn, or are photographs kept in `color_transfer/images/`. Only `gradient_flow/bunny_armadillo.py` and
  `points_with_normals` download something (Stanford meshes). All random numbers are seeded.
- In the figures, the source is blue (`#0072B2`) and the target vermillion (`#D55E00`).
