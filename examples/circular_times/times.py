# SPDX-License-Identifier: MIT
"""Times of day live on a circle: optimal transport between daily schedules.

23:50 and 00:10 are twenty minutes apart, but transport on the line [0, 24) does not see it. This script

1. moves a night schedule by two hours, and matches both with ``solve_circle`` and ``solve_line``;
2. delays a day schedule by 0 to 24 hours, and draws both distances;
3. tests whether events are uniform over the day.

The data are simulated times of events, in hours.

Usage: python times.py [--quick]
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sliced_transport as st

BLUE, RED = "#0072B2", "#D55E00"
RUSH_HOURS = [(8.5, 0.7, 0.5), (18.0, 1.0, 0.5)]
EVENING_PEAK = [(12.0, 40.0, 0.7), (20.0, 2.0, 0.3)]


def events(n, peaks, rng):
    """Hours in [0, 24): a mixture of (hour, spread in hours, share)."""
    hour, spread, share = np.array(peaks).T
    k = rng.choice(len(hour), n, p=share)
    return (hour[k] + spread[k] * rng.standard_normal(n)) % 24


def hours(cost):
    """Transport cost with p = 1 on the unit circle or interval -> mean move in hours."""
    return 24 * float(cost)


def uniformity_p_value(t, reps, rng):
    """Monte Carlo test that events are uniform over the day, with the closed-form W_2 to the uniform measure."""
    stat = float(st.semidiscrete_w2_uniform_circle(t / 24))
    null = st.semidiscrete_w2_uniform_circle(rng.random((reps, len(t))))
    return stat, float((1 + np.sum(null >= stat)) / (reps + 1))


def rejection_rates(n, reps, rng, samples=2000):
    """Share of the samples of n events that the test at level 0.05 rejects."""
    limit = np.quantile(st.semidiscrete_w2_uniform_circle(rng.random((reps, n))), 0.95)
    times = {"uniform": 24 * rng.random(samples * n), "weak evening peak": events(samples * n, EVENING_PEAK, rng),
             "two rush hours": events(samples * n, RUSH_HOURS, rng)}
    return {name: float(np.mean(st.semidiscrete_w2_uniform_circle(t.reshape(samples, n) / 24) > limit))
            for name, t in times.items()}


def two_hours_later(n, rng):
    """A night schedule and the same one two hours later, with the optimal plan on the circle and on the line."""
    night = events(n, [(23.0, 1.0, 1.0)], rng)
    later = events(n, [(1.0, 1.0, 1.0)], rng)
    circle = st.solve_circle(night / 24, later / 24, cost=1, return_plan=True)
    line = st.solve_line(night / 24, later / 24, cost=1, return_plan=True)
    return night, later, circle, line


def delayed_schedule(day, delays):
    """Mean move (hours) from a schedule to the same schedule after each delay; one batched call per geometry."""
    shifted = (day[None] + delays[:, None]) % 24
    on_circle = 24 * st.solve_circle(day / 24, shifted / 24, cost=1).cost
    on_line = 24 * st.solve_line(day / 24, shifted / 24, cost=1).cost
    return on_circle, on_line


def run(quick, seed, out):
    """The three experiments and the figure; returns the numbers."""
    n, reps = (200, 199) if quick else (1000, 9999)
    rng = np.random.default_rng(seed)
    night, later, circle, line = two_hours_later(n, rng)
    results = {"n": n, "two_hours_later": {"circle_mean_move_hours": hours(circle.cost),
                                           "line_mean_move_hours": hours(line.cost)}}

    day = events(n, RUSH_HOURS, rng)
    delays = np.arange(0, 24.5, 1.0)
    on_circle, on_line = delayed_schedule(day, delays)
    results["delayed_schedule"] = {"delay_hours": delays[::6].tolist(), "circle": on_circle[::6].tolist(),
                                   "line": on_line[::6].tolist()}

    samples = {"uniform": 24 * rng.random(50),
               "weak evening peak": events(50, EVENING_PEAK, rng),
               "two rush hours": day[:50]}
    results["uniform_over_the_day"] = {}
    for name, t in samples.items():
        stat, p = uniformity_p_value(t, reps, rng)
        results["uniform_over_the_day"][name] = {"W2_squared": stat, "p_value": p}
    results["rejection_rates_at_level_0.05"] = rejection_rates(50, reps, np.random.default_rng(seed + 1))

    pick = rng.permutation(len(circle.plan.i))[:60]
    plot(night, later, circle.plan, line.plan, pick, delays, on_circle, on_line, out / "circular_times.png")
    return results


def draw_circle_plan(ax, night, later, plan, pick):
    """Clock with the two schedules and the matched pairs, each drawn along the shorter arc."""
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_xticks(np.arange(0, 2 * np.pi, np.pi / 4), [f"{h}:00" for h in range(0, 24, 3)])
    ax.set_yticks([])
    a, b = 2 * np.pi * night / 24, 2 * np.pi * later / 24
    for i, j in zip(plan.i[pick], plan.j[pick]):
        move = (b[j] - a[i] + np.pi) % (2 * np.pi) - np.pi
        t = np.linspace(0, 1, 20)
        ax.plot(a[i] + t * move, 0.75 + 0.25 * t, color="0.5", lw=0.5)
    ax.scatter(a[:200], np.full(len(a[:200]), 0.75), s=8, color=BLUE, label="schedule")
    ax.scatter(b[:200], np.full(len(b[:200]), 1.0), s=8, color=RED, label="two hours later")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower center", fontsize=8)
    ax.set_title("optimal plan on the circle")


def draw_line_plan(ax, night, later, plan, pick):
    """The same schedules matched on the line [0, 24)."""
    for i, j in zip(plan.i[pick], plan.j[pick]):
        ax.plot([night[i], later[j]], [1, 0], color="0.5", lw=0.5)
    ax.scatter(night[:200], np.ones(len(night[:200])), s=8, color=BLUE)
    ax.scatter(later[:200], np.zeros(len(later[:200])), s=8, color=RED)
    ax.set(title="plan on the line [0, 24)", xlabel="hour", yticks=[], xlim=(0, 24))


def plot(night, later, circle_plan, line_plan, pick, delays, on_circle, on_line, path):
    """Both plans, and the distances against the delay."""
    fig = plt.figure(figsize=(14, 4.6), layout="constrained")
    draw_circle_plan(fig.add_subplot(1, 3, 1, projection="polar"), night, later, circle_plan, pick)
    draw_line_plan(fig.add_subplot(1, 3, 2), night, later, line_plan, pick)
    ax = fig.add_subplot(1, 3, 3)
    ax.plot(delays, on_circle, "o-", color=BLUE, label="circle")
    ax.plot(delays, on_line, "o-", color="0.5", label="line")
    ax.set(title="distance to the same schedule, delayed", xlabel="delay (hours)", ylabel="mean move (hours)")
    ax.legend()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="small smoke test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: outputs, or outputs/quick)")
    cfg = ap.parse_args(argv)
    out = cfg.out or HERE / "outputs" / ("quick" if cfg.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    results = run(cfg.quick, cfg.seed, out)
    results["seconds"] = round(time.perf_counter() - start, 1)
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1))
    return results


if __name__ == "__main__":
    main()
