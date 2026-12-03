# Two outlet fluxes in diffusion solves

Computations for *The Cost of Certifying Two Outlet Fluxes in Diffusion Solves*. The main budget is an absolute algebraic error of 0.0000025 per outlet of a finite-volume system. The final comparison times both AMG-PCG and geometric Cholesky through delivery of the two fluxes and their error bounds. Cholesky reuses its factors to solve both adjoint systems.

## Rebuild the figures and tables

Use Python 3.12 in a fresh environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python reproduce.py --output results
```

This replay uses the bundled measurements and verifies their hashes and schedules. Fresh sandstone runs use the original images linked below.

| Output under `results/` | Contents |
| --- | --- |
| `cost.pdf`, `transfer.pdf`, `paired_costs.csv` | Original cold timings and comparison of absolute and outlet-scaled budgets |
| `round5/crossover/` | Qualified specimen pairs, coverage of each grid and budget, grid-size and thread figures, and a comparison of the same three rocks against the number of unknowns |
| `round5/adjoints/` | Adjoint costs against a same-session fixed residual control, individual checkpoint delays and a cost–delay figure |
| `round5/reliability/` | Unique-trajectory decision counts, outlet-level conservative rejections and a manufactured test of the eigenvalue assumption |
| `round6/v4_endpoints.csv` | Stop iterations, identical iterates across three budgets and median setup and delivery times near the original crossover |
| `round6/equal_assurance/` | The final paired comparison, with separate times for Cholesky through primal delivery and through certification of both outlets |

In the final single-thread experiment, all 216 solves qualified on the nine sandstone specimens. When both solvers delivered certified fluxes, the median PCG/Cholesky time ratio was 1.50 at 24³ and 0.76 at 32³. Using the direct time through primal delivery in those same runs gave 1.72 and 0.83. All nine specimens reversed the cost ordering between the two grids under both timing definitions.

Each paired ratio uses the median of three cold times per policy on one specimen. We then report the median across the eligible specimens. At the original 24³ and 32³ endpoints, all 162 certified runs stopped at iteration ten. All 54 specimen–grid–repeat groups returned the same iterate across the three budgets. Median Cholesky setup grew from 0.041 to 0.201 s across those grids, while total certified PCG time grew from 0.070 to 0.165 s.

`data/` holds the original measurements, including unsuccessful attempts. The protocols and compressed measurements for the follow-ups are in `round5/` and `round6/`. At the tightest slice budget, 36 of the 918 target-specific evaluations in the earlier crossover study had insufficient reference precision.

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

To repeat the final four-grid comparison, place the nine original archives in one directory. Freeze the environment and schedule in a new output directory before running the workers. The protocol allows 45 minutes of total worker time.

```sh
python -m round6.equal_assurance freeze --output fresh-v5
python -m round6.equal_assurance run --output fresh-v5 --sources path/to/archives
python -m round6.equal_assurance export --output fresh-v5 --bundle fresh-v5/equal_assurance.zip
```

The earlier matched-backend and thread schedule allows three hours of worker time.

```sh
python -m round5.crossover freeze --output fresh
python -m round5.crossover run --output fresh --sources path/to/archives
python -m round5.crossover plot --output fresh
```

## Image credit

The Imperial College Consortium on Pore-scale Imaging and Modelling deposited the original segmented sandstone images under CC BY 4.0. The bundled field averages assigned conductivities (pore 1, solid 100) over 4³ blocks in the central 192³ voxels of S1. The slice code uses 4 × 4 majority blocks on a 256² crop of the middle slice and assigns ties to solid. The source and field hashes for each grid are in `solver/sources.json`. [Image catalogue](https://www.imperial.ac.uk/earth-science/research/research-groups/pore-scale-modelling/micro-ct-images-and-networks/) · [Original publication](https://doi.org/10.1103/PhysRevE.80.036307) · [Image licence](https://creativecommons.org/licenses/by/4.0/)

Versioned downloads for [S1](https://doi.org/10.6084/m9.figshare.1189274.v1), [S2](https://doi.org/10.6084/m9.figshare.1189275.v1), [S3](https://doi.org/10.6084/m9.figshare.1189276.v1), [S4](https://doi.org/10.6084/m9.figshare.1189280.v1), [S5](https://doi.org/10.6084/m9.figshare.1189281.v1), [S6](https://doi.org/10.6084/m9.figshare.1189282.v1), [S7](https://doi.org/10.6084/m9.figshare.1189284.v1), [S8](https://doi.org/10.6084/m9.figshare.1189285.v1) and [S9](https://doi.org/10.6084/m9.figshare.1189286.v1).
