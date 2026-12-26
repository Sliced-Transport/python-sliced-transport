# Benchmarks

The scripts are in `benchmarks/` (`bench_torch.py`, `bench_numpy.py`,
`bench_jax.py`, `bench_circle.py`, `bench_sliced.py`, `bench_qmc.py`,
`bench_regularized.py`, `bench_memory.py`) and print their
configuration with the results. `summary_tables.py` prints two tables: the number of
projections that a target error needs, and the time and memory of the line solver. `guide_numbers.py` recomputes the numbers
quoted in the user guide, and `example_seeds.py` repeats the examples with other seeds. Both write their tables to
`benchmarks/outputs/`. `reproduce.py` runs the examples and these scripts again and compares the results with the numbers of the
documentation ([below](#check-the-numbers-on-your-computer)). Timings below are medians; numbers depend on
hardware, library versions and problem sizes, so rerun the scripts on your
machine for decisions.

## Line solver (PyTorch, GPU)

NVIDIA RTX 3060, float32, forward + backward (gradient with respect to the
points) of the summed 1D cost over $L$ projections. "PST" is
`solve_line(U, V, a, b, cost=p).cost.sum()`, "POT" is
`ot.wasserstein_1d(U.T, V.T, a, b, p=p).sum()` with POT's torch backend [^flamary2021pot]. These
times and peaks of memory are with POT 0.9.7 and PyTorch 2.5.1.

| case | PST | POT |
|---|---|---|
| uniform, $L = 1000$, $n = m = 10\,000$ | 16.2 ms, 0.44 GB | 98.2 ms, 1.44 GB |
| uniform, $L = 500$, $n = m = 50\,000$ | 40.6 ms, 1.10 GB | 325.5 ms, 3.60 GB |
| weighted, $L = 1000$, $n = 10\,000$, $m = 8\,000$ | 33.6 ms, 0.94 GB | 89.0 ms, 1.30 GB |
| weighted, $L = 500$, $n = 50\,000$, $m = 40\,000$ | 85.8 ms, 2.34 GB | 292.4 ms, 3.24 GB |

With uniform weights and $n = m$, PST uses a shortcut that only sorts the points. `solve_line` also returns
plans on request.

## Memory with `chunk_size` (PyTorch, GPU)

Peak memory beyond the inputs and median time on an NVIDIA RTX 3060, in float32, with 2,000 projections in dimension 50. The
clouds have 20,000 points, and 2,000 points in the last row. The values are the same with and without chunks. The script is
`benchmarks/bench_memory.py`.

| | all at once | `chunk_size=100` |
|---|---|---|
| SW | 1.77 GB, 0.05 s | 0.12 GB, 0.06 s |
| SW and its gradient | 2.09 GB, 0.06 s | 0.16 GB, 0.12 s |
| Min-SWGG with its plan | 2.08 GB, 0.38 s | 0.13 GB, 0.40 s |
| Distances between 20 clouds | 1.26 GB, 0.08 s | 0.07 GB, 0.10 s |

A gradient takes longer in chunks, because every chunk is computed again in the backward pass.

## Circle solver

float64, forward only, against POT (`ot.wasserstein_circle`,
`ot.binary_search_circle`, `wasserstein1_circle`) on the
same inputs. Speed-up of PST over POT, by method, on two computers:

| method | speed-up over POT |
|---|---|
| DSS bisection (general weights) [^delon2010fast] | 1.4x to 3.9x |
| exact integer shift (uniform weights, $n = m$) | 13x to 34x |
| level median ($\mathrm{W}_1$) [^hundrieser2022statistics] | 15x to 118x |

See `benchmarks/bench_circle.py` for the sizes and devices.

## Quasi-Monte Carlo directions (accuracy)

`benchmarks/bench_qmc.py` measures the error of $\mathrm{SW}_2^2$ estimates with `split_mean=False` against the number of projections $L$, for
i.i.d. directions, orthogonal directions [^rowland2019orthogonal] and the QMC point sets of Nguyen, Bariletto and Ho
[^nguyen2024quasimonte] with their randomized versions, in $d = 3$ and $d = 10$. It writes a Markdown table and a figure to
`benchmarks/outputs/`. See the [QMC guide](user_guide/qmc.md#accuracy) for the results.

## Check the numbers on your computer

```bash
python benchmarks/reproduce.py --small         # the short scripts, no GPU needed
python benchmarks/reproduce.py --jobs 2        # all the scripts, with a GPU
```

The scripts run in a temporary copy, and their results are compared with `benchmarks/expected_results.json`. With the same
versions and seeds the numbers agree. With other versions, or a CPU instead of a GPU, the random numbers can differ, and
the results agree up to their random error. Times are not compared one by one, only which method is faster.

## References

[^flamary2021pot]: R. Flamary et al. [POT: Python Optimal Transport](https://www.jmlr.org/papers/v22/20-451.html). Journal of Machine Learning Research 22(78), 2021.

[^delon2010fast]: J. Delon, J. Salomon, A. Sobolevski. [Fast Transport Optimization for Monge Costs on the Circle](https://arxiv.org/abs/0902.3527). SIAM Journal on Applied Mathematics 70(7), 2010.

[^hundrieser2022statistics]: S. Hundrieser, M. Klatt, A. Munk. [The Statistics of Circular Optimal Transport](https://arxiv.org/abs/2103.15426). Directional Statistics for Innovative Applications, pages 57-82, Springer, 2022.

[^rowland2019orthogonal]: M. Rowland, J. Hron, Y. Tang, K. Choromanski, T. Sarlos, A. Weller. [Orthogonal Estimation of Wasserstein Distances](https://arxiv.org/abs/1903.03784). AISTATS 2019.

[^nguyen2024quasimonte]: K. Nguyen, N. Bariletto, N. Ho. [Quasi-Monte Carlo for 3D Sliced Wasserstein](https://arxiv.org/abs/2309.11713). ICLR 2024.
