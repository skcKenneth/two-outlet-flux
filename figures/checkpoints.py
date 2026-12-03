"""Plot measured stopping histories for the three manuscript grids."""
import csv
from collections import defaultdict
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator


def make_figure(checkpoints_csv: Path, output_pdf: Path):
    """Use first-repeat certified PCG records, one trajectory per specimen and grid."""
    grids = (24, 32, 96)
    curves = defaultdict(list)
    with Path(checkpoints_csv).open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            n = int(row["n"])
            if n not in grids or row["method"] != "pcg" or int(row["repeat"]) != 1:
                continue
            ratio = max(float(row["lower_bound"]), float(row["upper_bound"])) / float(row["target"])
            if not math.isfinite(ratio) or ratio <= 0:
                raise ValueError("The checkpoint figure requires a finite positive bound")
            curves[n, row["specimen"]].append((int(row["step"]), ratio, row["accepted"].lower() == "true"))
    if not all(any(key[0] == grid for key in curves) for grid in grids):
        raise ValueError("Missing all first-repeat checkpoints for one of the three reported grids")
    largest_step = max(step for points in curves.values() for step, _, _ in points)
    ratios = [value for points in curves.values() for _, value, _ in points] + [1]
    lower = math.floor(math.log10(min(ratios)))
    upper = math.ceil(math.log10(max(ratios)))
    tick_step = max(1, math.ceil((upper - lower) / 5))
    powers = range(math.ceil(lower / tick_step) * tick_step, upper + 1, tick_step)

    # The LNCS page has 122 mm of text width. Hue denotes one measured policy;
    # a square distinguishes a passing checkpoint even in a grayscale print.
    style = {"font.size": 8.3, "axes.linewidth": 0.65, "pdf.fonttype": 42,
             "axes.spines.top": False, "axes.spines.right": False}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(122 / 25.4, 2.13), sharey=True, sharex=True)
        fig.subplots_adjust(left=.145, right=.982, top=.84, bottom=.24, wspace=.16)
        for axis, n in zip(axes, grids):
            axis.set_title(f"{n}" + r"$^3$ cells", fontsize=9.3)
            axis.set_yscale("log")
            axis.axhline(1, lw=1.0, color=".23", ls=(0, (4, 2.5)), zorder=1)
            for (grid, _), points in sorted(curves.items()):
                if grid != n:
                    continue
                ordered = sorted(points)
                axis.plot([p[0] for p in ordered], [p[1] for p in ordered],
                          color="#98511e", alpha=.64, lw=.7, marker=".", ms=3)
                for step, value, accepted in ordered:
                    if accepted:
                        axis.plot(step, value, marker="s", color="#6b3517", ms=3,
                                  markerfacecolor="white", markeredgewidth=.7)
            axis.set_xlim(4, largest_step + 1)
            axis.set_xticks(range(5, largest_step + 1, 5))
            axis.set_ylim(10.**(lower - .12), 10.**(upper + .12))
            axis.yaxis.set_major_locator(FixedLocator([10.**p for p in powers]))
            axis.yaxis.set_major_formatter(LogFormatterMathtext())
            axis.yaxis.set_minor_locator(NullLocator())
            axis.tick_params(length=3, pad=2)
        axes[0].set_ylabel("Larger flux bound / budget")
        fig.text(.56, .036, "Primal PCG iteration", ha="center")
        output_pdf = Path(output_pdf)
        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_pdf, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
