# Certifying two outlet fluxes in 3D diffusion solves

When a solver must bound the error in two heat fluxes before returning them, which method delivers first? We compared multigrid-preconditioned conjugate gradients (PCG) with geometrically ordered Cholesky on nine sandstone volumes. Each cold solve included matrix assembly, solver setup and delivery of both fluxes. Each outlet had an absolute algebraic error budget of 2.5 × 10⁻⁶.

**Cholesky was faster on all nine rocks at 24³. PCG was faster on all nine at 32³.** The median paired PCG/Cholesky time ratio moved from 1.36 to 0.66. Both solvers used the same residual-only certificate and one native thread.

![Cold solve times by grid size and nine within-rock PCG/Cholesky time ratios at each crossover endpoint. All residual-only ratios are above one at 24 cubed and below one at 32 cubed.](docs/crossover.png)

The shaded band brackets the two measured endpoints. Each symbol on the right represents one rock. Open diamonds show a separate timing session in which each solver computed two adjoints.

### What did certification cost at 96³?

Residual-certified PCG took **11.4% longer** than PCG with a fixed relative residual tolerance of 10⁻¹⁰, measured by the median of nine within-rock ratios. The certificate passed at iteration 20 on every rock. Fixed PCG stopped at iterations 15–17 and both outlet fluxes passed independent checks on all nine. Every one of the 432 scheduled solves passed the study's independent accuracy checks.

## Reproduce the figures and tables

From the repository root, use Python 3.12. The first command verifies the archived inputs using the standard library. The next two install the numerical stack and rebuild all four figures and their underlying tables in `results/`.

```sh
python reproduce.py --verify
python -m pip install -r requirements.txt
python reproduce.py --output results
```

| To inspect | Open |
| --- | --- |
| What was fixed before timing | [Experimental protocol](study/PROTOCOL.md) |
| Raw timings, stop histories and independent accuracy checks | [Registered measurements](data/measurements.zip) |
| How each manuscript figure was drawn | [Figure sources](figures/) |
| The certificate and solver implementations | [Study methods](study/numerics.py) · [Finite-volume solver](solver/) |
| How to check one solve or repeat all cold timings | [Reproduction guide](docs/reproduction.md) |

The sandstone images are by the Imperial College Consortium on Pore-scale Imaging and Modelling. The study assigns conductivities to the pore and solid phases of the segmented images. The specimen manifest identifies the versioned source images and their checksums. [Specimen manifest](solver/sources.json) · [S1 dataset](https://doi.org/10.6084/m9.figshare.1189274.v1) · [Image licence, CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
