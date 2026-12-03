# Reproducing the outlet-flux study

## Read the replay outputs

Run the commands in the [repository quickstart](../README.md#reproduce-the-figures-and-tables) from the checkout root. The published measurements are bundled, so rebuilding the figures requires no image download.

`python reproduce.py --verify` checks the sealed measurement archive and comparator data, then matches all 15 source hashes to the registration recorded before timing. The original registration is inside the measurement archive. Four orchestration files have since been reorganized, so their registered source bytes are also included for offline verification. [Measurement archive](../data/measurements.zip) · [Registration digest](../data/registration.sha256) · [Registered source files](../data/registered_sources.zip)

| File in `results/` | What it contains |
| --- | --- |
| `summary.json` | Paired time ratios, observed crossover interval and stopping-step counts |
| `cases.csv` | The median of three fresh timings per method on each specimen and grid, and the within-specimen ratio |
| `attempts.csv`, `checkpoints.csv` | All enrolled attempts with their qualification status, and all observed residual checks |
| `adjoint_specimens.csv`, `adjoint_comparison.json` | Per-specimen and aggregate comparisons from the separately timed two-adjoint method |
| `geometry.pdf`, `crossover.pdf`, `checkpoints.pdf`, `overhead.pdf` | S1 and the two outlets, solver crossover, convergence histories, and 96³ costs and stopping steps |

Each timing ratio divides one method's three-repeat median by the comparator's median **on the same rock**. The reported cross-specimen summary is the median of those nine ratios. At 96³ the comparator is fixed-tolerance PCG. An overhead of 11.4% corresponds to a time ratio of 1.114.

## Run one specimen

The repository includes the S1 conductivity field at 48³. This example constructs a fresh system and reports the iteration, fluxes and bounds for the two outlets. Use the same environment as for the replay.

```python
from threadpoolctl import threadpool_limits
from solver.inputs import volume_field
from study.numerics import cold

_, conductivity = volume_field(None, 48)
with threadpool_limits(limits=1):
    _, _, run = cold(conductivity, "pcg")
print(run["iterations"], run["delivered"], run["upper_bounds"])
```

To exercise the uniform-cube, overly tight budget and solver-recurrence checks, run `python -m study.checks`.

## Repeat the timing experiment

Download the nine original Figshare archives and keep their names `S1.7z` through `S9.7z`. The manifest gives each versioned DOI and SHA-256. Install libarchive's `bsdtar` with 7z support, or use a 7z-capable Windows `tar`. Replace `path/to/archives` with the directory containing the nine archives and choose a new directory for `fresh`. [Specimen manifest](../solver/sources.json)

```sh
python -m study.runner prepare --output fresh --sources path/to/archives
python -m study.runner freeze --output fresh
python -m study.runner run --output fresh --sources path/to/archives
python -m study.runner export --output fresh --bundle fresh/measurements.zip
```

Preparation builds or verifies the independent references. Freezing records the code, reference identities and exact schedule before the workers start. Each worker runs two cold methods on one rock and grid using one native thread per pool. The original measurements used CPython 3.12.13 on Windows x64 with an AMD Ryzen AI 7 445 and 31.1 GiB RAM. Image loading, reference preparation and offline scoring are outside the solver delivery clocks. The evidence records the numerical libraries and thread limits used for each pair. [Experimental protocol](../study/PROTOCOL.md)

The study uses the central 192³ voxels of each image. Pore and solid conductivities are 1 and 100, respectively, and each mesh cell takes the average over its voxel overlaps. The source images and the bundled S1 field use the Imperial College Consortium on Pore-scale Imaging and Modelling data under CC BY 4.0. [Image data and attribution](https://figshare.com/articles/dataset/S1_sandstone/1189274) · [Image licence](https://creativecommons.org/licenses/by/4.0/)
