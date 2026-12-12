# Reproduction guide

## Inspect the recorded study

Use the [quick start](README.md#check-the-evidence) on Python 3.12. The standard-library replay verifies the registration and code digests, the 81 worker receipts, 162 timed records, 27 reference receipts and 27 offline replays. It rebuilds and byte-compares the six CSVs and summary, independently recomputes paired costs, checks ratio intervals using rational division, and matches the underlying time ratios and bound comparison. It checks [the proof log](formal/audit.txt) against the Lean sources. Follow the [Lean instructions](formal/README.md) to recompile the proof.

The [measurements archive](data/measurements.zip) contains attempt starts, raw results, monitor receipts, replayed iterates' checks and hashes, and the nine 96³ conductivity arrays for the residual threshold calculation. All records retain their original bytes. The file [data/registration.json](data/registration.json) pins the numerical sources and reference identities. Its source commit identifies the research checkout at registration. The public release has its own commit ID. Source hashes in the registration make the check independent of Git history.

For each 96³ array, the left-wall right-hand side is twice its inlet conductivity divided by 96. The maximum possible leading signed term in the residual norm ball is the square root of the cell count times the relative tolerance times the norm of that right-hand side. Dividing by the flux budget gives 6.04–7.02. This worst case is a property of the ball. It is not an observed outlet error.

The exported `diagnostics.json` includes the paired monitor and cold-time ratios and the calculation above. The five paper figures use 122 mm canvases. The style and scale follow the [ICCS template](https://www.iccs-meeting.org/iccs2027/call-for-papers/). The output includes the plotted data in `visual_data.json`, an inventory in `figures.json` and two extra diagnostics. Rendering can vary with Matplotlib and font versions.

| Figure | Source and encoding |
| --- | --- |
| [Outlets](figures/outlets.pdf) | S1 faces and the archived reference solution. A and B are lower and upper halves in y. Darkness indicates pores on the cube. The map uses its own linear flux scale. |
| [Schedule](figures/schedule.pdf) | First S8 run per policy at 96³ in `checkpoints.csv`. Circles are residual-only tests. Squares count each paired check once, including a check that reuses the residual. Vertical bars mark delivery. |
| [Time and steps](figures/cost_steps.pdf) | Three per-rock repetitions in `attempts.csv`. Charcoal, rust, blue and violet identify the four methods in the same order as the schedule. |
| [Cost changes](figures/rock_cost.pdf) | 100 times the ratio of medians minus 100, for cold and monitoring time separately. Negative bars show reductions. Each thumbnail is the full (z,y) plane at zero-based x index 48 from the archived field. |
| [Threshold](figures/threshold.pdf) | Each pair uses one iterate in `trajectories.csv`. The triangle shows the unsigned bound and the square the signed one. A line under a rock marks one step saved. |

The isometric S1 cube uses three exposed faces of the volume-averaged solid fraction with separate lighting per face. The cold-wall map multiplies the stored right-wall conductance by the archived reference solution cell by cell. The nine square sections use the same conversion to solid fraction, the same colour scale and the same x index. These visualisations adapt the credited images. The solution and the time changes were calculated in this study.

To independently reconstruct the three S1 faces and reference map after installing the numerical dependencies below, run `python -m analysis.geometry sandstone-inputs.zip` from the repository root. This refreshes `data/geometry.npz` after checking the field, reference vector and both outlet sums. Rendering the published arrays only needs the plotting stack.

## Repeat the solves in a new directory

The registration describes a particular computer and run. A fresh schedule records its own environment and cannot replace the archived timings. Use 64-bit CPython 3.12, a 7zip-capable Windows tar or bsdtar, and a clean checkout. Download `sandstone-inputs.zip` from the [release](https://github.com/skcKenneth/two-outlet-flux/releases/tag/v7.1.0) into the root. The optional 75 MB file contains nine original archives and 27 primal reference vectors. Verify it before use.

```powershell
python -I -B reproduce.py --verify --inputs sandstone-inputs.zip
Expand-Archive -LiteralPath sandstone-inputs.zip -DestinationPath inputs
Copy-Item -LiteralPath inputs/data/sources -Destination data -Recurse
Copy-Item -Path inputs/data/references/*.npy -Destination data/references/
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run.ps1 -m unittest -v tests.test_design study.checks tests.test_reporting
.\run.ps1 -m study.runner prepare --output fresh
.\run.ps1 -m study.preflight fresh/profile.json
.\run.ps1 -m study.runner freeze --output fresh
.\run.ps1 -m study.runner run --output fresh
.\run.ps1 -m study.runner replay --output fresh
.\run.ps1 -m study.runner export --output fresh
.\run.ps1 -m study.runner verify --output fresh
.\run.ps1 -m analysis.crosscheck --campaign fresh --results fresh/results --out fresh/audit.json
.\run.ps1 -m analysis.interval_audit --campaign fresh --results fresh/results --out fresh/intervals.json
.\run.ps1 -m analysis.figures --input fresh/results --output fresh/figures
```

Use a Git checkout so that the freeze step can record the commit, or pass its exact identifier via `--commit` for a matching source archive. The wrapper sets one thread per numerical library. The 48³ preflight is outside the experiment. Run the timing step in isolation from other computational work. Pinned Python packages alone cannot reproduce hardware or BLAS timings. The verification scripts for the reported results require a complete, qualified study. Preserve all raw records if a new run misses a threshold or reaches a limit.
