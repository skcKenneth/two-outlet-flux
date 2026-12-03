"""Plot cold time across grids and paired time ratios at the crossover endpoints."""
import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator


GRIDS = (8, 12, 16, 24, 32, 40, 48)
ENDPOINTS = (24, 32)
ROCKS = tuple(f"S{i}" for i in range(1, 10))
BROWN = "#98511e"  # Residual-certified PCG in the stopping-history figure.
TEAL = "#256679"
SLATE = "#414955"


def load_cases(path, comparator, grids):
    by_grid = defaultdict(dict)
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            n, rock = int(row["n"]), row["specimen"]
            if n not in grids or row["comparator"] != comparator:
                continue
            if rock in by_grid[n] or row.get("complete", "true").lower() != "true":
                raise ValueError(f"Repeated or incomplete pair for {rock} at {n}")
            by_grid[n][rock] = row
    if any(set(by_grid[n]) != set(ROCKS) for n in grids):
        raise ValueError("Expected all nine paired sandstone specimens on each plotted grid")
    return by_grid


def values(cases, n, column):
    items = [float(cases[n][rock][column]) for rock in ROCKS]
    if not all(isfinite(v) and v > 0 for v in items):
        raise ValueError(f"Invalid {column} in the paired measurements at {n}")
    return items


def make_figure(cases_csv: Path, adjoint_specimens_csv: Path, output_pdf: Path):
    """Take medians of reported specimen times and ratios separately."""
    residual = load_cases(cases_csv, "direct", GRIDS)
    dual = load_cases(adjoint_specimens_csv, "dual_direct", ENDPOINTS)
    style = {"font.size": 8.3, "axes.linewidth": .65, "pdf.fonttype": 42,
             "axes.spines.top": False, "axes.spines.right": False}
    with plt.rc_context(style):
        fig, (clock, ratios) = plt.subplots(1, 2, figsize=(122/25.4, 58/25.4))
        fig.subplots_adjust(left=.13, right=.985, bottom=.24, top=.85, wspace=.54)
        clock.set_title("(a)  Cold delivery", loc="left", fontsize=9.1)
        ratios.set_title("(b)  Crossover endpoints", loc="left", fontsize=9.1)
        clock.set_yscale("log")
        clock.yaxis.set_minor_locator(NullLocator())
        clock.set_yticks([.01, .1, 1], labels=["0.01", "0.1", "1"])
        # Shading identifies the interval between the two sampled endpoints.
        clock.axvspan(*ENDPOINTS, color="#e6e6e6", linewidth=0, zorder=0)
        for label, column, marker, linestyle, color in (
                ("PCG", "pcg_seconds", "o", "-", BROWN),
                ("Cholesky", "comparator_seconds", "s", "--", TEAL)):
            medians = [median(values(residual, n, column)) for n in GRIDS]
            clock.plot(GRIDS, medians, linestyle=linestyle, color=color, lw=1.15,
                       marker=marker, ms=3.5, markeredgewidth=.8,
                       markerfacecolor=color if marker=="o" else "white", label=label)
        clock.set_xscale("log")
        clock.set(xlim=(7.4, 52), ylim=(.002, 5.5), ylabel="Cold time (s)", xlabel="Grid side length, N")
        clock.set_xticks(GRIDS, labels=[str(n) for n in GRIDS])
        clock.xaxis.set_minor_locator(NullLocator())
        clock.legend(loc="upper left", frameon=False, fontsize=7.5,
                     borderaxespad=.15, handlelength=1.35, handletextpad=.45)

        ratios.axhline(1, color=".4", lw=.8, ls=(0, (3.5, 2.5)), zorder=0)
        for cases, label, color, marker, shift, filled in (
                (residual, "Residual only", BROWN, "o", -.135, True),
                (dual, "Two adjoints", SLATE, "D", .135, False)):
            for index, n in enumerate(ENDPOINTS):
                sample = values(cases, n, "ratio")
                # Offsets index rock identity within a categorical grid group.
                # The short horizontal bars mark the median of those nine ratios.
                center = index + shift
                xs = [center + (i - 4)*.019 for i in range(len(sample))]
                ratios.plot(xs, sample, ls="none", marker=marker, color=color,
                            markeredgewidth=.65, markerfacecolor=color if filled else "white",
                            ms=3, label=label if index == 0 else None)
                ratios.plot([center-.095, center+.095], [median(sample)]*2,
                            lw=1.45, color=color, solid_capstyle="butt")
        ratios.set(xlim=(-.43, 1.43), ylim=(.47, 1.82), ylabel="PCG / Cholesky time",
                   xlabel="Grid size")
        ratios.set_xticks([0, 1], labels=[r"$24^3$", r"$32^3$"])
        ratios.set_yticks([.6, .8, 1, 1.2, 1.4, 1.6])
        ratios.legend(loc="upper right", frameon=False, fontsize=7.5,
                      borderaxespad=.05, handlelength=1.0, handletextpad=.25)
        for ax in (clock, ratios):
            ax.tick_params(length=3, pad=2, labelsize=7.7)
        output_pdf = Path(output_pdf)
        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_pdf, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
