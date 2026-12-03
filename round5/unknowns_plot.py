"""Compare the same three materials and solver backends against system size."""
import csv
from math import nan
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter


PANEL = ("S1", "S5", "S9")
BUDGETS = (2.5e-7, 2.5e-6, 2.5e-5)


def plot(folder):
    with (folder / "pairs.csv").open(encoding="utf8", newline="") as stream:
        pairs = list(csv.DictReader(stream))
    with (folder / "cells.csv").open(encoding="utf8", newline="") as stream:
        enrolled = list(csv.DictReader(stream))
    rows = []
    for cell in enrolled:
        if int(cell["threads"]) != 1:
            continue
        selected = [r for r in pairs if r["specimen"] in PANEL
                    and all(r[key] == cell[key] for key in ("stage", "n", "threads", "budget"))]
        if len(selected) != len({r["specimen"] for r in selected}):
            raise ValueError("Duplicate specimen in the size comparison")
        dim, edge = int(cell["dim"]), int(cell["n"])
        rows.append(dict(dimension=dim, edge=edge, unknowns=edge**dim, budget=float(cell["budget"]),
                         enrolled=len(PANEL), qualifying_pairs=len(selected),
                         specimen_ids=",".join(sorted(r["specimen"] for r in selected)),
                         median_ratio=median(float(r["ratio"]) for r in selected) if selected else None))
    with (folder / "panel_costs_by_unknowns.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    series = ((2, "2D slice", "s", "#9A4927"), (3, "3D volume", "o", "#176B78"))
    with plt.rc_context({"font.size": 7.5, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(4.8, 2.22),
                                 layout="constrained")
        for axis, budget, exponent in zip(axes, BUDGETS, (7, 6, 5)):
            axis.set(xscale="log", yscale="log", xlim=(3000, 1.5e6))
            axis.set_title(r"$\epsilon=2.5\times10^{-%d}$" % exponent, fontsize=8)
            axis.axhline(1, color="#777777", lw=.7, ls="--", zorder=0)
            for dim, label, marker, color in series:
                branch = sorted((r for r in rows if r["dimension"] == dim and r["budget"] == budget),
                                key=lambda r: r["unknowns"])
                x = [r["unknowns"] for r in branch]
                y = [r["median_ratio"] if r["qualifying_pairs"] == len(PANEL) else nan for r in branch]
                axis.plot(x, y, color=color, lw=1.05, marker=marker, ms=3.6, label=label)
                for r in branch:
                    if 0 < r["qualifying_pairs"] < len(PANEL):
                        axis.plot(r["unknowns"], r["median_ratio"], marker=marker, ms=4, mfc="white",
                                  mec=color, linestyle="none")
                    elif r["qualifying_pairs"] == 0:
                        axis.plot(r["unknowns"], .025 if dim == 2 else .07, marker="x", color=color,
                                  ms=3.2, transform=axis.get_xaxis_transform(), linestyle="none")
            axis.set_xticks([1e4, 1e5, 1e6])
        axes[0].set_yticks([.2, .5, 1, 2, 4], labels=["0.2", "0.5", "1", "2", "4"])
        axes[0].yaxis.set_minor_formatter(NullFormatter())
        axes[0].set_ylabel("Certified PCG / direct time")
        axes[1].set_xlabel("Number of unknowns")
        handles = [Line2D([], [], color=c, marker=m, lw=1, label=label)
                   for _, label, m, c in series]
        fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
        fig.savefig(folder / "cost_by_unknowns.pdf", metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
