# Times of day on the circle

How to compare daily schedules when midnight is not a border? 23:50 and 00:10 are twenty minutes apart, but transport on
the line [0, 24) sees almost a full day between them. On the circle they are close.

![Matching of two schedules on the clock and on the line, and distance against delay](outputs/circular_times.png)

Left and middle: the same night schedule and its copy two hours later, matched on the clock and on the line. On the
line, events that pass midnight are matched across the whole day. Right: a day with two rush hours against the same day
delayed. The line gives a larger distance when the delay pushes events past midnight: for a delay of 17 hours, 6.9 hours
on the line and 4.4 on the circle.
(The dip in the middle is real: with a delay near 12 hours, one rush hour falls close to the other.)

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
night = rng.normal(23, 1, 1000) % 24           # hours
later = rng.normal(1, 1, 1000) % 24            # the same schedule, two hours later

on_circle = 24 * st.solve_circle(night / 24, later / 24, cost=1).cost      # the circle has length 1
on_line = 24 * st.solve_line(night / 24, later / 24, cost=1).cost
print(on_circle, on_line)                      # mean move in hours: about 2, and about 14
```

## What we see

- A night schedule moved by two hours: the mean move is 2.06 hours on the circle and 14.4 on the line.
- The same tool tests whether events are uniform over the day. With 50 events, p = 0.17 for uniform times, 0.047 for one
  sample with a weak evening peak, and 0.0001 for two rush hours. Over 2,000 samples, the test at level 0.05 finds the weak evening
  peak in 68% and two rush hours in all of them, and rejects 5.5% of the uniform ones.

## Run it

```bash
pip install matplotlib
cd examples/circular_times
python times.py            # about 1 s
```

## Details

- The data are simulated times of events, in hours.
- The statistic of the uniformity test is `semidiscrete_w2_uniform_circle`, the squared distance to the uniform law on
  the circle in closed form. Its p-value comes from samples of uniform times.

## Methods and papers

- **OT on the circle** (`st.solve_circle`): J. Delon, J. Salomon, A. Sobolevski. [Fast Transport Optimization for Monge Costs on the Circle](https://arxiv.org/abs/0902.3527). SIAM Journal on Applied Mathematics 70(7), 2010. S. Hundrieser, M. Klatt, A. Munk. [The Statistics of Circular Optimal Transport](https://arxiv.org/abs/2103.15426). Directional Statistics for Innovative Applications, pages 57-82, Springer, 2022.
- **Closed-form distance to the uniform law** (`st.semidiscrete_w2_uniform_circle`): C. Bonet, P. Berg, N. Courty, F. Septier, L. Drumetz, M.-T. Pham. [Spherical Sliced-Wasserstein](https://arxiv.org/abs/2206.08780). ICLR 2023.
