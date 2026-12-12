# When to Certify Two Outlet Fluxes in Three-Dimensional Diffusion Solves

A heat solver can check both outlet fluxes at every iteration, or wait until the residual reaches a threshold. How much does checking early cost, and does it let the solver stop sooner?

On nine sandstone volumes at **96³ cells**, checking at the residual trigger instead of every step reduced median paired monitoring time by **85.7%** and total cold time by **6.3%**. The first deferred certificate passed in all 27 runs. Both schedules and the fixed residual rule returned the same solution within each matched group. Deferral was faster overall on eight rocks. On S9 it took **11.4% longer**.

![An isometric view of S1 beside the per-cell reference flux on its cold wall. Windows A and B mark the two outlets.](figures/outlets.png)

The two windows split the central strip of the cold wall. The map shows the contribution of each cell to the reference flux. Dark areas on the cube show pore-rich material.

## Following a solve

![All four schedules on the first S8 solve. Every step tests both outlets 17 times and Deferred does so once, at the same stopping step.](figures/schedule.png)

For S8, the two-adjoint policy stops after 13 primal steps. The next plot includes the time spent solving its two additional systems.

![Cold time and primal stopping step for four PCG policies, showing the median and range of three runs on each of nine rocks. The three primal-only policies agree in step count.](figures/cost_steps.png)

## How much time did waiting save?

![Paired percentage changes on nine rocks. The largest drop in cold time was 13.7 percent on S8. The one increase was 11.4 percent on S9.](figures/rock_cost.png)

Each time ratio divides two three-run medians for the same rock. The summary takes the median of the nine ratios. The fixed rule has no online certificate. A matching stop in these measurements does not guarantee that the rule certifies either outlet.

## When does the tighter bound save a step?

![Unsigned and signed bounds at the same iterate on each rock. Underlined rocks cross the threshold and stop one step earlier.](figures/threshold.png)

The shaded region marks a pass. On S2, both bounds already pass at step 17. On S8, only the signed bound passes then. The unsigned bound takes one more step. Both cases are offline replays.

The sandstone cube and sections use volume-averaged micro-CT data from the Imperial College Consortium on Pore-scale Imaging and Modelling, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [sources and transformations](data/ATTRIBUTION.md).

## Check the evidence

From the repository root, use Python 3.12. The first command needs only the standard library. The second also writes all six CSV files, the summary, the timing ratios and bound comparison in LaTeX and the norm-bound calculation in a new directory.

```sh
python -I -B reproduce.py --verify
python -I -B reproduce.py --output results --tables-only
```

To also rebuild the figures, install the plotting stack and choose a new destination.

```sh
python -m pip install matplotlib==3.11.0
python reproduce.py --output results-with-figures
```

The replay uses the measured data. It launches no new PCG solves. Timings cover assembly, fresh multigrid setup, all iterations, checks and delivery on a single Windows host. Both outputs have absolute algebraic error budget 2.5 × 10⁻⁶ for the stored binary64 system.

## What was measured?

| Grid | Timed solves | Design |
| --- | ---: | --- |
| 24³ | 27 | Every step, three runs per rock |
| 32³ | 27 | Every step, three runs per rock |
| 96³ | 108 | Fixed, Every step, Deferred and Two adjoints, three runs each per rock |

All 162 solves met the independent accuracy criteria. The 27 offline trajectories cover 54 first-repetition stops. At 96³ the signed certificate passed 3–5 steps after the independent reference first confirmed both fluxes. Bounds here concern algebraic error. Model and discretization errors are separate.

| Question | Files |
| --- | --- |
| Which work was planned and charged? | [Protocol](PROTOCOL.md) · [Frozen registration](data/registration.json) |
| Which timings support the comparison? | [Individual solves](tables/attempts.csv) · [Paired comparisons](tables/paired.csv) · [All recorded checks](tables/checkpoints.csv) |
| How tight were the bounds? | [First passes](tables/passages.csv) · [Trajectories](tables/trajectories.csv) · [Bound/error intervals](tables/tightness_intervals.csv) |
| How were the five figures made? | [Vector PDFs and PNG files](figures/) · [Plotted data](figures/visual_data.json) · [Rendering](analysis/figures.py) · [Geometry](analysis/geometry.py) · [Comparisons](analysis/panels.py) |
| How were the paper values calculated? | [Table calculations](analysis/paper_tables.py) · [Additional diagnostics](REPRODUCE.md) |
| Which guarantees were checked? | [Numerical implementation](study/numerics.py) · [Lean proof and assumptions](formal/) · [Independent checks](data/audit.json) |
| How can I repeat the measurements? | [Reproduction guide](REPRODUCE.md) · [Measurement archive](data/measurements.zip) · [Input bundle](https://github.com/skcKenneth/two-outlet-flux/releases/latest) |

The Imperial College Consortium on Pore-scale Imaging and Modelling provides the nine source images under CC BY 4.0. See [attribution and individual dataset DOIs](data/ATTRIBUTION.md).
