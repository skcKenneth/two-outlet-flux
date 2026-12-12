# When to Certify Two Outlet Fluxes in Three-Dimensional Diffusion Solves

A heat solver can check both outlet fluxes at every iteration, or wait until the residual reaches a threshold. How much does checking early cost, and does it let the solver stop sooner?

On nine sandstone volumes at **96³ cells**, checking at the residual trigger instead of every step reduced median paired monitoring time by **85.7%** and total cold time by **6.3%**. The first deferred certificate passed in all 27 runs. Both schedules and the fixed residual rule returned the same solution within each matched group. Deferral was faster overall on eight rocks. On S9 it took **11.4% longer**.

![Cold time and primal stopping step for four PCG policies, showing the median and range of three runs on each of nine rocks. The three primal-only policies agree in step count.](figures/cost_steps.png)

Each time ratio divides two three-run medians for the same rock. The summary takes the median of the nine ratios. The fixed rule has no online certificate. A matching stop in these measurements does not guarantee that the rule certifies either outlet.

## Check the evidence

From the repository root, use Python 3.12. The first command needs only the standard library. The second also writes all six CSV files, the summary, the two manuscript tables and the norm-bound calculation in a new directory.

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
| How were the tables and figure made? | [Table calculations](analysis/paper_tables.py) · [Plotting code](analysis/figures.py) · [Vector figure](figures/cost_steps.pdf) |
| Which guarantees were checked? | [Numerical implementation](study/numerics.py) · [Lean proof and assumptions](formal/) · [Independent checks](data/audit.json) |
| How can I repeat the measurements? | [Reproduction guide](REPRODUCE.md) · [Measurement archive](data/measurements.zip) · [Input bundle](https://github.com/skcKenneth/two-outlet-flux/releases/latest) |

The Imperial College Consortium on Pore-scale Imaging and Modelling provides the nine source images under CC BY 4.0. See [attribution and individual dataset DOIs](data/ATTRIBUTION.md).
