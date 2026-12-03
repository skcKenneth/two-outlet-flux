# Two outlet fluxes in diffusion solves

Computations for *The Cost of Certifying Two Outlet Fluxes in Diffusion Solves*. The comparison measures how long each solver takes to deliver two fluxes of the same finite-volume system. The main absolute algebraic error budget is 0.0000025 per outlet. The December follow-up varies the budget, grid size, thread setting and method for computing the two adjoints.

## Rebuild the figures and tables

Use Python 3.12 in a fresh environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python reproduce.py --output results
```

The command rebuilds figures and CSV tables from the recorded measurements. It checks the evidence files and the frozen crossover schedule. No image downloads are needed for this replay.

| Output under `results/` | Contents |
| --- | --- |
| `cost.pdf`, `transfer.pdf`, `paired_costs.csv` | Original cold timings and comparison of absolute and outlet-scaled budgets |
| `round5/crossover/` | Qualified specimen pairs, coverage of each grid and budget, grid-size and thread figures, and a comparison of the same three rocks against the number of unknowns |
| `round5/adjoints/` | Adjoint costs against a same-session fixed residual control, individual checkpoint delays and a cost–delay figure |
| `round5/reliability/` | Unique-trajectory decision counts, outlet-level conservative rejections and a manufactured test of the eigenvalue assumption |

The original timing series preserves 651 scheduled attempts. Across nine sandstones, certified PCG took 0.39, 0.20 and 0.08 times the geometric Cholesky time at 48³, 64³ and 96³. It took 1.85 times the fixed 10⁻¹⁰ PCG time at 96³. Each ratio takes three cold times per policy and specimen, then pairs the specimen medians. The reliability audit reduces 6,894 checkpoint visits to 2,299 distinct checks on 44 trajectories from 17 materials. Independent scoring agreed with all 44 joint acceptances and all 2,255 joint rejections.

In the follow-up, geometric Cholesky was faster on all nine 24³ volumes and certified PCG was faster on all nine 32³ volumes at each of the three budgets. At the main budget their median certified/direct time ratio fell from 1.55 to 0.78. At 262,144 unknowns the same three sandstones gave a ratio of 4.36 on slices (512²) and 0.18 on volumes (64³), with identical solver backends and one thread. Increasing the native thread limit to eight raised the volume ratio to 0.47. All 648 cold calls returned. Of the 918 target-specific evaluations, 36 on the two largest slice grids at the tightest budget had insufficiently precise independent references. The direct solve is counted once per cold call even when its output is evaluated against three budgets.

`data/` holds the original per-attempt and checkpoint records. The split-outlet prediction table and earlier figures remain available as supplementary outputs. `round5/evidence/` holds the three compressed follow-up datasets, with member checksums. The published protocols and `round5/registrations.sha256` identify the frozen schedules.

In the separate adjoint comparison on S1, S5 and S9, all 90 runs qualified independently. At 96³, the sequential 10⁻¹⁰ certificate cost 1.77 times its same-session fixed PCG control. Refining each adjoint against the remaining outlet budget reduced that ratio to 1.48. All 72 certified runs stopped at the first independently passing checkpoint. Checkpoints were five primal iterations apart.

## Run a fresh solve

```sh
python -m solver.slice R2_channel_K100_center_M04_N128 --policy fixed9
python -m solver.volume --verify
python -m round5.adjoints_public solve --policy adaptive --grid 48 --verify
```

The first command runs one of eight synthetic 128² cases. The second and third use the bundled 48³ S1 conductivity field and compute a separate same-grid reference to score the delivered fluxes and energy error. The original certificate returned lower and upper fluxes of 17.34908476 and 20.89949992 after 10 primal iterations. The study used CPython 3.12.13 on Windows x64, an AMD Ryzen AI 7 445 with 31.07 GiB RAM, MKL 2026.1 and OpenBLAS 0.3.31.

For other sandstone cases, download the corresponding original Figshare archive and keep its original name. The solver checks the SHA-256 of the archive and voxels before assembling the system. Reading 7z files requires libarchive's `bsdtar` or Windows `tar`. For example, with `S2.7z` in the current directory, run

```sh
python -m solver.slice S2.7z --policy direct
python -m solver.volume S2.7z --grid 64 --policy fixed10
```

Both commands accept `--help` for the policy choices. The 96³ Cholesky command monitors the worker against 10 GiB and 300 seconds and prints a completed primary solve before attempting factor reuse. The archived 20 GiB sensitivity is available in the measurement replay.

To repeat the full matched-backend and thread schedule on a different machine, place the nine original archives in one directory. The freeze command records the code, environment and slot order in a new output directory. The run charges offline references separately and can take up to three hours of worker time.

```sh
python -m round5.crossover freeze --output fresh
python -m round5.crossover run --output fresh --sources path/to/archives
python -m round5.crossover plot --output fresh
```

## Image credit

The Imperial College Consortium on Pore-scale Imaging and Modelling deposited the original segmented sandstone images under CC BY 4.0. The bundled field averages assigned conductivities (pore 1, solid 100) over 4³ blocks in the central 192³ voxels of S1. The slice code uses 4 × 4 majority blocks on a 256² crop of the middle slice and assigns ties to solid. The source and field hashes for each grid are in `solver/sources.json`. [Image catalogue](https://www.imperial.ac.uk/earth-science/research/research-groups/pore-scale-modelling/micro-ct-images-and-networks/) · [Original publication](https://doi.org/10.1103/PhysRevE.80.036307) · [Image licence](https://creativecommons.org/licenses/by/4.0/)

Versioned downloads for [S1](https://doi.org/10.6084/m9.figshare.1189274.v1), [S2](https://doi.org/10.6084/m9.figshare.1189275.v1), [S3](https://doi.org/10.6084/m9.figshare.1189276.v1), [S4](https://doi.org/10.6084/m9.figshare.1189280.v1), [S5](https://doi.org/10.6084/m9.figshare.1189281.v1), [S6](https://doi.org/10.6084/m9.figshare.1189282.v1), [S7](https://doi.org/10.6084/m9.figshare.1189284.v1), [S8](https://doi.org/10.6084/m9.figshare.1189285.v1) and [S9](https://doi.org/10.6084/m9.figshare.1189286.v1).
