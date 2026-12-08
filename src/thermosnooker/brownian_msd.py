"""Run a seeded mean-square displacement experiment on the heavy tracer."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from thermosnooker.simulations import BrownianSimulation


SAMPLE_INTERVAL = 0.02
BURN_IN = 12.0
DURATION = 64.0
DIFFUSION_WINDOW = (4.0, 8.0)
FIT_WINDOWS = (
    ("Short lags", (0.02, 0.10)),
    ("Intermediate lags", DIFFUSION_WINDOW),
    ("Long lags", (16.0, 32.0)),
)


def _resample_positions(event_times, positions, sample_times):
    """Interpolate exactly along the straight segments between events."""
    x, y = np.asarray(positions).T
    return np.column_stack((
        np.interp(sample_times, event_times, x),
        np.interp(sample_times, event_times, y),
    ))


def _sample_tracer(sample_times, seed):
    """Return equally spaced tracer positions in the recoiling container's frame."""
    simulation = BrownianSimulation(seed=seed, collision_search="quadtree")
    positions = [simulation.bb_positions()[0] - simulation.container().pos()]
    while simulation.time() < sample_times[-1]:
        simulation.next_collision()
        positions.append(simulation.bb_positions()[-1] - simulation.container().pos())
    return _resample_positions(simulation.bb_times(), positions, sample_times)


def _mean_square_displacement(positions, lag_steps):
    """Average squared 2D displacements over all time origins for each lag."""
    return np.array([
        np.square(positions[lag:] - positions[:-lag]).sum(axis=1).mean()
        for lag in lag_steps
    ])


def _lag_steps():
    """Use roughly logarithmic lags up to half the observation time."""
    max_steps = round(DURATION / (2 * SAMPLE_INTERVAL))
    return np.unique(np.rint(np.geomspace(1, max_steps, 120)).astype(int))


def _run_trial(seed):
    num_samples = round(DURATION / SAMPLE_INTERVAL) + 1
    sample_times = BURN_IN + SAMPLE_INTERVAL * np.arange(num_samples)
    return _mean_square_displacement(_sample_tracer(sample_times, seed), _lag_steps())


def _bootstrap_means(trials):
    """Resample independent trajectories as units to retain time-origin correlations."""
    count = len(trials)
    rng = np.random.default_rng(0)
    weights = rng.multinomial(count, np.full(count, 1 / count), size=2000)
    return (weights @ trials) / count


def _print_fit(label, values, unit=""):
    """Format the estimate followed by its percentile interval over resamples."""
    low, high = np.percentile(values[1:], (2.5, 97.5))
    print(f"{label} = {values[0]:.3f}{unit} (95% interval {low:.3f} to {high:.3f}{unit})")


def _report_fits(lags, mean, resamples):
    mean_and_resamples = np.vstack((mean, resamples))
    for label, (start, end) in FIT_WINDOWS:
        window = (lags >= start) & (lags <= end)
        exponent = np.polyfit(np.log(lags[window]), np.log(mean_and_resamples[:, window]).T, 1)[0]
        _print_fit(f"{label} ({start:g}–{end:g} s), exponent", exponent)

    start, end = DIFFUSION_WINDOW
    window = (lags >= start) & (lags <= end)
    slope = np.polyfit(lags[window], mean_and_resamples[:, window].T, 1)[0]
    _print_fit(f"Effective diffusivity over {start:g}–{end:g} s", slope / 4, " m²/s")


def _write_csv(path, lags, seeds, trials):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("seed", "lag_seconds", "msd_square_metres"))
        for seed, trial in zip(seeds, trials):
            writer.writerows((seed, lag, msd) for lag, msd in zip(lags, trial))


def _plot(path, lags, mean, resamples, repeats):
    import matplotlib.pyplot as plt

    low, high = np.percentile(resamples, (2.5, 97.5), axis=0)
    fig, ax = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    ax.loglog(lags, mean, color="#164e86", linewidth=2.4, label=f"Mean of {repeats} seeded runs")
    ax.fill_between(lags, low, high, color="#75aed9", alpha=0.42, label="95% pointwise bootstrap band")

    short_lags = np.array([0.02, 0.24])
    short_guide = 2 * mean[0] * (short_lags / lags[0]) ** 2
    ax.loglog(short_lags, short_guide, "--", color="#a85216", label=r"Ballistic guide $\propto \tau^2$")
    mid_lags = np.array([3, 12])
    mid_guide = 0.55 * np.interp(6, lags, mean) * mid_lags / 6
    ax.loglog(mid_lags, mid_guide, "--", color="#34734f", label=r"Diffusive guide $\propto \tau$")
    ax.set(
        xlabel=r"Lag $\tau$ (s)", ylabel="Mean-square displacement (m²)",
        title="Mean-square displacement of the heavy tracer",
    )
    ax.grid(which="major", alpha=0.25)
    ax.legend(loc="upper left", frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main(argv=None):
    """Run the reference experiment and optionally export the data and figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repeats", type=int, default=24, help="number of independent runs (default: 24)",
    )
    parser.add_argument("--seed", type=int, default=12345, help="first seed, incremented for each run")
    parser.add_argument(
        "--workers", type=int, default=1, help="parallel simulation processes (default: 1)",
    )
    parser.add_argument("--csv", type=Path, help="save MSD for every seed and lag")
    parser.add_argument("--plot", type=Path, help="save a log–log MSD figure")
    args = parser.parse_args(argv)
    if args.repeats < 2 or args.seed < 0 or args.workers < 1:
        parser.error("use at least two repeats, a nonnegative seed, and at least one worker")

    import matplotlib

    matplotlib.use("Agg")
    seeds = range(args.seed, args.seed + args.repeats)
    print(
        f"Running {args.repeats} seeded trajectories for {DURATION:g} s each after burn-in",
        flush=True,
    )
    if args.workers == 1:
        trials = np.array([_run_trial(seed) for seed in seeds])
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, args.repeats)) as executor:
            trials = np.array(list(executor.map(_run_trial, seeds)))

    lags = SAMPLE_INTERVAL * _lag_steps()
    mean = trials.mean(axis=0)
    resamples = _bootstrap_means(trials)
    _report_fits(lags, mean, resamples)
    if args.csv:
        _write_csv(args.csv, lags, seeds, trials)
    if args.plot:
        _plot(args.plot, lags, mean, resamples, args.repeats)


if __name__ == "__main__":
    main()
