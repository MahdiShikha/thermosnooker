# Thermosnooker

A 2D thermodynamic billiards simulation with multi-ball collisions, designed for exploring OOP, kinetic theory, and Brownian-like behaviour.


## Features
- Elastic collisions between many balls with accurate kinematics
- Wall collisions and energy/momentum tracking
- Analysis of divergence from Ideal Gas Law
- Mean-square displacement analysis of a heavy tracer
- Quadtree collision search [benchmarked against brute force](optimisations/README.md)
- Small, readable Python codebase

## Brownian tracer experiment

The table reports power-law fits $\mathrm{MSD}\propto\tau^\alpha$ to the mean of
24 runs. The fit windows were chosen using eight separate pilot runs with seeds
21000–21007.

| Lag range | Fitted exponent $\alpha$ | 95% bootstrap interval | Interpretation |
| --- | ---: | ---: | --- |
| 0.02–0.10 s | 1.981 | 1.980–1.982 | Near-ballistic motion |
| 4–8 s | 1.04 | 0.97–1.11 | Growth consistent with diffusion |
| 16–32 s | 0.31 | 0.11–0.49 | Slower growth consistent with confinement |

Fitting a straight line with a free intercept over 4–8 s gives an effective
diffusivity of **3.26 m²/s** (95% interval 2.73–3.91 m²/s), using one quarter of
the MSD slope in two dimensions. The estimate applies to this container and
lag window.

![Log–log plot of mean-square displacement across 24 runs with bootstrap intervals and slope guides](examples/brownian_msd.png)

The simulation tracks a tracer of mass 10 and radius 2 among 36 bath particles
of mass 1 and radius 1 in a circular container of radius 15. Each run starts
with the tracer at rest in the centre and independently seeded bath velocity
directions at a speed of 10.

The analysis discards the first 12 s and samples the next 64 s every 0.02 s.
Positions relative to the container centre are linearly interpolated between
collision events, when both the tracer and the container move at constant
velocity. For each lag $\tau$, the mean-square displacement (MSD) averages
$|\mathbf x(t+\tau)-\mathbf x(t)|^2$ over every available time origin $t$ and
then over the runs. Confidence intervals bootstrap whole trajectories because
overlapping time origins within a run are correlated.

Run from the repository root with NumPy and Matplotlib installed.

```bash
PYTHONPATH=src python -m thermosnooker.brownian_msd \
  --repeats 24 --seed 12345 --workers 4 \
  --csv /tmp/thermosnooker-msd.csv --plot /tmp/thermosnooker-msd.png
```


## Roadmap
- ~~Use a quadtree to prune collision pairs~~
- Use a JIT compiler such as Numba to accelerate runtime when calculating next collisions
- ~~Measure the mean-square displacement of the Brownian tracer~~

## Acknowledgements
This project originated as part of the Advanced Classic Physics module at Imperial College London 2024-25 taught by Alexander Richards.
