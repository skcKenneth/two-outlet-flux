"""Plot the paired timing premium and stopping iteration of each 96³ specimen."""
import csv
import math
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


def stopping_step(value):
    steps = [int(step) for step in value.split("|")]
    if len(steps) != 3 or len(set(steps)) != 1:
        raise ValueError("The stopping-step plot requires agreement across the three repeats")
    return steps[0]


def make_figure(cases_csv: Path, output_pdf: Path):
    """Use each rock's two median-of-three times and the two observed stop steps."""
    with Path(cases_csv).open(encoding="utf8", newline="") as stream:
        rows = sorted((row for row in csv.DictReader(stream) if int(row["n"]) == 96),
                      key=lambda row: int(row["specimen"][1:]))
    rocks = [row["specimen"] for row in rows]
    if rocks != [f"S{i}" for i in range(1, 10)]:
        raise ValueError("The 96³ comparison requires all nine registered specimens")
    premiums, cert_steps, fixed_steps = [], [], []
    for row in rows:
        if row["comparator"] != "fixed10" or row["complete"].lower() != "true":
            raise ValueError("Expected a complete fixed-tolerance pair on each specimen")
        ratio = float(row["pcg_seconds"]) / float(row["comparator_seconds"])
        if not math.isfinite(ratio) or ratio <= 0 or not math.isclose(ratio, float(row["ratio"])):
            raise ValueError("Invalid paired time ratio")
        premiums.append(100 * (ratio - 1))
        cert_steps.append(stopping_step(row["pcg_steps"]))
        fixed_steps.append(stopping_step(row["comparator_steps"]))

    rust, neutral = "#98511e", "#343434"
    y = list(range(len(rocks)))
    style = {"font.size": 8.3, "pdf.fonttype": 42, "axes.linewidth": .65,
             "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False}
    with plt.rc_context(style):
        fig, (cost, steps) = plt.subplots(
            1, 2, figsize=(122 / 25.4, 60 / 25.4), sharey=True,
            gridspec_kw={"width_ratios": [1.28, 1]})
        fig.subplots_adjust(left=.074, right=.976, bottom=.185, top=.795, wspace=.23)
        for ax, title in ((cost, "(a)  Certification overhead"), (steps, "(b)  Stopping step")):
            ax.set_title(title, fontsize=9.1, loc="left", pad=17)
            ax.tick_params(axis="y", length=0, pad=4)
            ax.tick_params(axis="x", length=3, pad=2.5)
        cost.set_yticks(y, rocks)
        cost.set_ylim(len(rocks)-.35, -.65)
        # One mark per rock. The zero line retains signed premiums at nearly tied cases.
        midpoint = median(premiums)
        cost.axvline(0, color=neutral, lw=.8, zorder=1)
        cost.axvline(midpoint, color=neutral, lw=.8, ls=(0, (3, 2)), zorder=1)
        cost.hlines(y, 0, premiums, color=rust, lw=1.0, zorder=2)
        cost.scatter(premiums, y, s=15, marker="o", color=rust, zorder=3)
        lo, hi = min(0., *premiums), max(0., *premiums)
        pad = max(1., (hi-lo)*.05)
        cost.set_xlim(lo - pad, hi + pad)
        cost.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, steps=[1, 2, 5, 10]))
        cost.set_xlabel("Time change from fixed PCG (%)", labelpad=3)
        cost.text(midpoint, 1.015, f"Median {midpoint:+.1f}%", ha="center", va="bottom",
                  transform=cost.get_xaxis_transform(), fontsize=7.5, color=neutral)

        # Light connectors pair the open fixed marker and filled certificate marker by rock.
        steps.hlines(y, fixed_steps, cert_steps, color="#969696", lw=.9, zorder=1)
        steps.scatter(fixed_steps, y, marker="o", facecolors="white", edgecolors=neutral,
                      linewidths=.9, s=17, zorder=2)
        steps.scatter(cert_steps, y, marker="s", color=rust, s=15, zorder=2)
        first, last = min(fixed_steps+cert_steps), max(fixed_steps+cert_steps)
        steps.set_xlim(first-.45, last+.45)
        steps.set_xticks(range(first, last+1))
        steps.set_xlabel("Primal PCG iteration", labelpad=3)
        handles = [Line2D([], [], ls="", marker="o", ms=4.4, mfc="white",
                          mec=neutral, mew=.9, label="Fixed"),
                   Line2D([], [], ls="", marker="s", ms=4.1, color=rust, label="Certified")]
        steps.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.005),
                     borderaxespad=0, borderpad=0, frameon=False, ncol=2,
                     handlelength=.8, handletextpad=.35, columnspacing=1.1, fontsize=7.4)
        path = Path(output_pdf)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
