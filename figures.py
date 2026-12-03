"""Generate the two new manuscript figures from distributions and specimen-paired costs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

COHORTS = ("synthetic", "sandstone")
COLORS = {"synthetic": "#12615f", "sandstone": "#98511e"}
MARKERS = {"synthetic": "o", "sandstone": "s"}
POLICY_ORDER = ("fixed8", "fixed9", "fixed10", "certificate", "direct")
POLICY_LABELS = (r"PCG $10^{-8}$", r"PCG $10^{-9}$", r"PCG $10^{-10}$", "Certificate", "Direct")
GRIDS = (48, 64, 96)


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate":None, "ModDate":None})
    plt.close(fig)


def records(path, rows):
    """Preserve all graph coordinates, including unavailable and non-qualifying cases."""
    with Path(path).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def transfer_figure(retro, dest):
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.12), sharey=True, layout="constrained")
    points = []
    for ax, scale, title in zip(axes, ("common", "own"),
                                ("A   Common absolute budget", "B   Each outlet's own scale")):
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        for cohort in COHORTS:
            group = sorted((r for r in retro["first_hit"] if (r["scale"], r["cohort"]) == (scale, cohort)),
                           key=lambda r: r["exponent"])
            xs = [r["exponent"] for r in group]
            if xs != [6, 7, 8, 9, 10]:
                raise ValueError(f"Incomplete tolerance series for {scale}/{cohort}")
            lo = [100*r["confirmed_by_rung"]/r["planned"] for r in group]
            hi = [100*r["possible_by_rung"]/r["planned"] for r in group]
            if lo != hi:
                ax.fill_between(xs, lo, hi, step="post", alpha=.14, color=COLORS[cohort])
            ax.step(xs, lo, where="post", color=COLORS[cohort], lw=1.65,
                    ls="-" if cohort == "synthetic" else "--")
            ax.plot(xs, lo, ls="none", color=COLORS[cohort], marker=MARKERS[cohort], ms=5,
                    fillstyle="full" if cohort == "synthetic" else "none",
                    label=f"{cohort.capitalize()} ({group[0]['planned']})")
            points.extend(dict(scale=scale, cohort=cohort, exponent=r["exponent"],
                               confirmed=r["confirmed_by_rung"], possible=r["possible_by_rung"],
                               planned=r["planned"]) for r in group)
        ax.set(xlim=(5.85,10.15), ylim=(-4,105), xticks=[6,7,8,9,10], yticks=[0,25,50,75,100],
               xlabel=r"Tolerance $10^{-m}$, exponent $m$")
        for exponent in (6,8):
            ax.axvline(exponent, lw=.75, ls=":", color=".5", zorder=0)
        ax.grid(axis="y", color=".9", lw=.6)
    axes[0].set_ylabel("Cases ever qualified (%)")
    axes[1].legend(loc="lower right", frameon=False, fontsize=8)
    save(fig, dest/"transfer.pdf")
    records(dest/"transfer_points.csv", points)


def _ratio_axis(ax, axis):
    set_scale = ax.set_xscale if axis == "x" else ax.set_yscale
    set_scale("log", base=2)
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_locator(LogLocator(base=2, numticks=9))
    target.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    target.set_minor_locator(NullLocator())


def cost_figure(summary, dest):
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.8), layout="constrained",
                                     gridspec_kw={"width_ratios":[1.2, 1]})
    left.set_title(r"A   2D solves at $128^2$", loc="left", fontsize=10, fontweight="bold")
    right.set_title("B   3D sandstone volumes", loc="left", fontsize=10, fontweight="bold")
    points = []
    groups = summary["groups"]
    _ratio_axis(left, "x")
    left.axvline(1, color=".5", lw=.8, ls=":", zorder=0)
    for cohort, offset in (("synthetic",-.14),("sandstone",.14)):
        g = groups[f"2D_{cohort}_128"]
        labelled = False
        for i, policy in enumerate(POLICY_ORDER):
            stats = g["policies"][policy]
            r = g["ratios"][policy+"/fixed8"]["all_completed"]
            if r["median"] is not None:
                mid = r["median"]
                left.errorbar(mid,i+offset,xerr=[[mid-r["q25"]],[r["q75"]-mid]],
                              fmt=MARKERS[cohort],color=COLORS[cohort],ms=4.3,capsize=2,
                              mfc=COLORS[cohort] if cohort=="synthetic" else "white",lw=1,
                              label=None if labelled else cohort.capitalize())
                labelled=True
            points.append(dict(panel="A",cohort=cohort,n=128,policy=policy,denominator="fixed8",pairs=r["pairs"],
                               qualified=stats["qualified"],planned=g["planned"],median=r["median"],
                               q25=r["q25"],q75=r["q75"]))
    labels = []
    for label, p in zip(POLICY_LABELS,POLICY_ORDER):
        qualified = [groups[f"2D_{k}_128"]["policies"][p]["qualified"] for k in COHORTS]
        labels.append(f"{label}  ({qualified[0]}, {qualified[1]})")
    left.set(yticks=range(len(labels)),yticklabels=labels,xlabel=r"Cold cost / fixed $10^{-8}$ cost")
    left.invert_yaxis()
    if left.get_legend_handles_labels()[0]:
        left.legend(loc="upper right",frameon=False,fontsize=8)
    right.axhline(1,color=".45",lw=.85,ls=":",zorder=0)
    _ratio_axis(right,"y")
    coverage={n:[] for n in GRIDS}
    for policy, colour, marker, style in (("default","#244f71","o","-"),("geometric","#905920","D","--")):
        last_ids = last_xy = None
        labelled = False
        for n in GRIDS:
            g = groups["3D_"+str(n)]
            r = g["ratios"].get("certificate/"+policy)
            if r is None or policy not in g["policies"]:
                # The primary experiment scheduled default CHOLMOD on the two smaller grids.
                coverage[n].append("–")
                continue
            coverage[n].append(str(r["pairs"]))
            pts = r["by_specimen"]
            points.append(dict(panel="B",cohort="sandstone",n=n,policy="certificate",denominator=policy,
                               pairs=r["pairs"],qualified=r["pairs"],planned=g["planned"],median=r["median"],
                               q25=r["q25"],q75=r["q75"]))
            if r["median"] is None:
                last_ids=last_xy=None
                continue
            x=float(n) + (-1.15 if policy=="default" else 1.15)
            mid=r["median"]
            right.errorbar(x,mid,yerr=[[mid-r["q25"]],[r["q75"]-mid]],fmt=marker,
                           color=colour,mfc=colour if policy=="default" else "white",
                           ms=4.6,lw=1,capsize=2,label=None if labelled else policy.capitalize())
            labelled=True
            ids=tuple(sorted(pts))
            if last_ids == ids:
                right.plot([last_xy[0],x],[last_xy[1],mid],ls=style,color=colour,lw=1,zorder=0)
            last_ids, last_xy = ids, (x,mid)
    right.set(xticks=GRIDS,xticklabels=[f"{n}\n({', '.join(coverage[n])})" for n in GRIDS],
              xlim=(42,102),xlabel="Cells per axis (paired counts)",ylabel="Certificate cost / direct cost")
    if right.get_legend_handles_labels()[0]:
        right.legend(loc="upper right",bbox_to_anchor=(1,.95),frameon=False,fontsize=8)
    save(fig,dest/"cost.pdf")
    records(dest/"cost_points.csv",points)
