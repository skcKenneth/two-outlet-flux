# The cost of certifying two outlet fluxes in three-dimensional diffusion solves

This companion contains the measurements and solver code for nine sandstone volumes. Each certified method starts from fresh matrix assembly and returns two outlet fluxes, each with an absolute algebraic error bound of at most 0.0000025 for the stored FP64 system. The residual-only check uses a finite-volume maximum principle and a rounding allowance. It requires no adjoint solves.

All 432 cold solves passed independent scoring. Certified PCG took 1.36 times the certified Cholesky time at 24³ and 0.66 times at 32³. All nine rocks changed winner between those two grids. At 96³ certified PCG stopped at checkpoint 20 on every rock. Fixed-tolerance PCG stopped at steps 15–17. The median paired cost of certification was 11.4% above the fixed control, with specimen ratios from 0.988 to 1.297.

## Rebuild the paper results

Use Python 3.12 in a clean environment and run the following from the repository root.

```sh
python -m pip install -r requirements.txt
python reproduce.py --output results
```

| Output | Contents |
| --- | --- |
| `results/summary.json` | Time ratios, reversal intervals, qualification counts and stopping iterations |
| `results/cases.csv` | Per-specimen three-repeat timing comparisons |
| `results/checkpoints.csv` | Recorded residual checks at each tested iteration |
| `results/geometry.pdf` and `results/crossover.pdf` | S1 material section and outlet supports; cold times and per-specimen crossover ratios |
| `results/checkpoints.pdf` and `results/overhead.pdf` | Stopping histories; 96³ certification overhead and paired stopping steps by rock |
| `results/attempts.csv` | Timing and qualification of every scheduled method call |
| `results/adjoint_comparison.json` and `adjoint_specimens.csv` | Earlier dual-weighted measurements reported for comparison |

The replay checks the public registration digest and the evidence bundle. Raw measurements, including the offline checks, are in `round7/evidence/residual.zip`. The earlier comparator CSV contains the 270 trials used for the manuscript's historical comparisons, with record hashes. Within each specimen we divide the median time of three cold runs by its comparator's median time, then report the median of these ratios over specimens.

## Run the numerical tests or new timings

The small manufactured checks exercise the exact uniform-grid outlet flux, rounding guards and a refused certificate.

```sh
python -m round7.check_residual
```

For one sandstone solve without downloading the nine image archives, the repository includes the 48³ conductivity field from S1.

```python
from threadpoolctl import threadpool_limits
from round7.residual_numerics import cold
from solver.inputs import volume_field

_, field = volume_field(None, 48)
with threadpool_limits(limits=1):
    _, _, run = cold(field, "pcg")
print(run["iterations"], run["delivered"], run["upper_bounds"])
```

To repeat the timed schedule, download the original archives `S1.7z` through `S9.7z` into one directory. Each archive and its decompressed voxel array are checked before use. Install a 7z-capable libarchive `bsdtar` (Windows `tar` is also supported). Start from a clean checkout of `v6.1-final`. Use a new output directory for each run.

```sh
python -m round7.residual_study prepare --output fresh --sources path/to/archives
python -m round7.residual_study freeze --output fresh
python -m round7.residual_study run --output fresh --sources path/to/archives
python -m round7.residual_study export --output fresh --bundle fresh/residual.zip
```

Reference preparation and accuracy scoring run outside the delivery clocks. Each paired worker runs one native thread per pool and starts both methods from fresh setup. The registered experiment used CPython 3.12.13, Windows x64, a Ryzen AI 7 445 and 31.1 GiB of RAM. The recorded BLAS implementations and effective thread limits are included with the attempts. Wall times depend on the host. [Prospective protocol](round7/RESIDUAL_PROTOCOL.md)

## Image data

The Imperial College Consortium on Pore-Scale Imaging and Modelling published the segmented sandstone images under CC BY 4.0. The study uses the central 192³ crop and assigns conductivities of 1 to pore and 100 to solid. The repository records the versioned dataset DOIs and image hashes for each specimen. [Imperial College image catalogue](https://www.imperial.ac.uk/earth-science/research/research-groups/pore-scale-modelling/micro-ct-images-and-networks/) · [Specimen DOIs and checksums](solver/sources.json) · [Image licence](https://creativecommons.org/licenses/by/4.0/)
