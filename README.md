# Two outlet fluxes in diffusion solves

Computation for *When Is It Cheaper to Certify Two Outlet Fluxes Than to Solve Directly?* (V3, 2 December 2026). The paper compares the cost of delivering two outlet fluxes for a finite-volume diffusion system with the cost of certifying both to an absolute algebraic error of 0.0000025.

## Rebuild the figures and tables

Use Python 3.12 in a fresh environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python reproduce.py --output results
```

The command writes the four manuscript figures as PDFs, the numeric contents of Tables 2 and 3 as CSVs, per-comparison timing and transfer tables, and `results/summary.json`. This calculation uses the recorded measurements and needs no data download.

All 651 scheduled attempts are represented, including nine memory-limit stops and nine prelaunch exclusions. The analysis takes the median of three repeats per specimen, then the median of the paired specimen ratios. Across nine sandstones, certificate/geometric-Cholesky time ratios were 0.39, 0.20 and 0.08 on the 48³, 64³ and 96³ grids. No tested grid pair bracketed a crossover. With fixed-tolerance PCG as comparator, certification cost 1.85 times as much at 96³ for a residual tolerance of 10⁻¹⁰. These are cold timings on the study workstation.

`data/` contains per-attempt measurements, recorded checkpoint bounds and independent verdicts, and the inputs to the plots. The checkpoint calculation rechecks the common target at 6,894 visits. The threshold plot uses retained counts from the earlier tolerance sweep. The full reference vectors and earlier campaign archives are held separately.

## Run a fresh solve

```sh
python -m solver.slice R2_channel_K100_center_M04_N128 --policy fixed9
python -m solver.volume --verify
```

The first command runs one of eight synthetic 128² cases. The second uses the bundled 48³ S1 conductivity field, solves the primal and two adjoints, then computes a separate same-grid reference to score the fluxes and energy error. On the study environment it returned lower and upper fluxes of 17.34908476 and 20.89949992 after 10 primal iterations. The recorded timings used CPython 3.12.13 on Windows x64, an AMD Ryzen AI 7 445 with 31.07 GiB of RAM, and one native thread per library (MKL 2026.1 and OpenBLAS 0.3.31).

For other sandstone cases, download the corresponding original Figshare archive and keep its original name. The solver checks the SHA-256 of the archive and voxels before assembling the system. Reading 7z files requires libarchive's `bsdtar` or Windows `tar`. For example, with `S2.7z` in the current directory, run

```sh
python -m solver.slice S2.7z --policy direct
python -m solver.volume S2.7z --grid 64 --policy fixed10
```

Both commands accept `--help` for the policy choices. The 96³ Cholesky command monitors the worker against 10 GiB and 300 seconds and prints a completed primary solve before attempting factor reuse. The archived 20 GiB sensitivity is available in the measurement replay.

## Image credit

The Imperial College Consortium on Pore-scale Imaging and Modelling deposited the original segmented sandstone images under CC BY 4.0. The bundled field averages assigned conductivities (pore 1, solid 100) over 4³ blocks in the central 192³ voxels of S1. The slice code uses 4 × 4 majority blocks on a 256² crop of the middle slice and assigns ties to solid. The source and field hashes for each grid are in `solver/sources.json`. [Image catalogue](https://www.imperial.ac.uk/earth-science/research/research-groups/pore-scale-modelling/micro-ct-images-and-networks/) · [Original publication](https://doi.org/10.1103/PhysRevE.80.036307) · [Image licence](https://creativecommons.org/licenses/by/4.0/)

Versioned downloads for [S1](https://doi.org/10.6084/m9.figshare.1189274.v1), [S2](https://doi.org/10.6084/m9.figshare.1189275.v1), [S3](https://doi.org/10.6084/m9.figshare.1189276.v1), [S4](https://doi.org/10.6084/m9.figshare.1189280.v1), [S5](https://doi.org/10.6084/m9.figshare.1189281.v1), [S6](https://doi.org/10.6084/m9.figshare.1189282.v1), [S7](https://doi.org/10.6084/m9.figshare.1189284.v1), [S8](https://doi.org/10.6084/m9.figshare.1189285.v1) and [S9](https://doi.org/10.6084/m9.figshare.1189286.v1).
