"""Build the 122 mm LNCS figures from the audited tables and image fields.

    python -m analysis.figures --input results --output figures

Only the first repeat is replayed. Bounds and error endpoints in trajectories
are maxima over the two outlets, never averages over outlets or timed repeats.
The 96³ timing comparison uses the four policies within each rock.
Template and author instructions: https://www.iccs-meeting.org/iccs2027/call-for-papers/
"""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, MaxNLocator, NullLocator


GRIDS = (24, 32, 96)
ROCKS = tuple(f"S{i}" for i in range(1, 10))
REPEATS = (1, 2, 3)
BUDGET = 2.5e-6
BOUNDS = ("b1", "babs", "b2")
METHODS = ("fixed10", "b1", "deferred", "adjoint")

# Match the earlier rust square and teal diamond. Marker shape, line pattern
# and vertical position distinguish the data series in black-and-white print.
INK, RUST, TEAL, VIOLET, BLUE = "#24313B", "#A34E17", "#136B7D", "#66508B", "#255C99"
POLICIES = (
    ("Fixed", INK, "o"),
    ("Every step", RUST, "s"),
    ("Deferred", BLUE, "^"),
    ("Two adjoints", VIOLET, "D"),
)
REPLAY = {
    "b2": (r"$B_2$", TEAL, "D", "--"),
    "babs": (r"$B_{\mathrm{abs}}$", VIOLET, "^", (0, (1, 1.4))),
    "b1": (r"$B_1$", RUST, "s", "-"),
    "error_hi": ("Error upper limit", INK, "o", "-."),
}
WIDTH_MM = 122
DPI = 450
# Fixed local settings from the academic-plotting journal profile. Only the
# bundled Matplotlib faces are used, so replay needs no external font or style.
STYLE = {
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "font.size": 8, "axes.titlesize": 8.7, "legend.fontsize": 8,
    "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": .6, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": .6, "ytick.major.width": .6,
    "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "text.usetex": False,
    "savefig.bbox": None, "figure.facecolor": "white", "axes.facecolor": "white",
}


def _rows(data):
    return csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))


def read_study(sources):
    """Reject incomplete comparisons instead of silently dropping workers or rocks."""
    runs = {}
    expected = {(n, rock, rep, method) for n in GRIDS for rock in ROCKS
                for rep in REPEATS for method in (METHODS if n == 96 else ("b1",))}
    for row in _rows(sources["attempts.csv"]):
        key = int(row["n"]), row["specimen"], int(row["repeat"]), row["method"]
        if key in runs or key not in expected or row["verdict"] != "qualified":
            raise ValueError(f"Duplicate, unexpected or unqualified attempt {key}")
        seconds, steps = float(row["seconds"]), int(row["iterations"])
        if not math.isfinite(seconds) or seconds <= 0 or steps <= 0:
            raise ValueError(f"Invalid time or iteration count {key}")
        runs[key] = seconds, steps
    if expected - runs.keys():
        raise ValueError(f"Missing attempts {sorted(expected - runs.keys())}")

    traces = {(n, rock): {} for n in GRIDS for rock in ROCKS}
    for row in _rows(sources["trajectories.csv"]):
        case, k = (int(row["n"]), row["specimen"]), int(row["step"])
        if case not in traces or k in traces[case] or k < 1 or float(row["target"]) != BUDGET:
            raise ValueError(f"Unexpected or repeated checkpoint {case} at step {k}")
        values = {key: float(row[key]) for key in (*BOUNDS, "error_lo", "error_hi", "error_nominal")}
        if (not all(math.isfinite(v) for v in values.values())
                or any(values[key] <= 0 for key in BOUNDS)
                or not 0 <= values["error_lo"] <= values["error_nominal"] <= values["error_hi"]):
            raise ValueError(f"Invalid bound or error interval {case} at step {k}")
        traces[case][k] = values

    stops = {}
    for case, trace in traces.items():
        if not trace or sorted(trace) != list(range(1, len(trace) + 1)):
            raise ValueError(f"Missing replay steps for {case}")
        stops[case] = {}
        for field in BOUNDS:
            first = next((k for k in range(1, len(trace) + 1) if trace[k][field] <= BUDGET), None)
            if first is None:
                raise ValueError(f"No {field} passage in replay for {case}")
            stops[case][field] = first
        if stops[case]["b1"] != runs[(*case, 1, "b1")][1]:
            raise ValueError(f"Replay disagrees with first timed B1 stop for {case}")
    return runs, traces, stops


def _canvas(height_mm):
    fig = Figure(figsize=(WIDTH_MM / 25.4, height_mm / 25.4), dpi=120)
    FigureCanvasAgg(fig)
    return fig


def _legend(fig, symbols, y=.985, width=1.25):
    fig.legend(handles=symbols, ncols=len(symbols), loc="upper center",
               bbox_to_anchor=(.5, y), frameon=False, borderaxespad=0, borderpad=.15,
               handlelength=width, handletextpad=.45, columnspacing=1.45)


def _marker(label, color, marker, line="none", size=4):
    return Line2D([], [], label=label, color=color, marker=marker, linestyle=line,
                  markersize=size, markeredgewidth=.85, linewidth=1.05,
                  markerfacecolor="white" if marker in ("o", "D") else color)


def _rock_panels(height, titles, widths):
    fig = _canvas(height)
    axes = fig.subplots(1, 2, sharey=True, width_ratios=widths)
    fig.subplots_adjust(left=.065, right=.977, wspace=.16, bottom=27 / (height * 72 / 25.4),
                        top=1 - 32 / (height * 72 / 25.4))
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", pad=4)
        ax.set_yticks(range(len(ROCKS)), ROCKS)
        ax.set_ylim(len(ROCKS) - .35, -.65)
        ax.tick_params(axis="y", length=0, pad=4)
        ax.spines["left"].set_visible(False)
        for i in range(1, len(ROCKS)):
            ax.axhline(i - .5, color="#DDE2E6", linewidth=.45, zorder=0)
    return fig, axes


def cost_steps(runs):
    fig, axes = _rock_panels(67, ("(a) Cold time (s)", "(b) Primal stopping step"), (1.32, 1))
    _legend(fig, [_marker(*style) for style in POLICIES], width=.75)
    for i, ax in enumerate(axes):
        for lane, (method, (_, color, marker)) in enumerate(zip(METHODS, POLICIES)):
            for j, rock in enumerate(ROCKS):
                values = [runs[96, rock, rep, method][i] for rep in REPEATS]
                y = j + (lane - 1.5) * .228
                ax.hlines(y, min(values), max(values), color=color, lw=.75)
                ax.plot(median(values), y, marker=marker, ms=2.7, color=color, mew=.65,
                        mfc="white" if marker in ("o", "D") else color)
        ax.margins(x=.06)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=(i == 1)))
    fig.text(.5, .012, "96³ cells   ·   Median and range of three runs per rock and policy",
             ha="center", va="bottom", fontsize=7.6)
    return fig


def bounds_replay(traces, stops):
    """Align on each rock's own first B1 pass, retaining all nine cases per point."""
    fig = _canvas(57)
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=.14, bottom=.202, right=.986, top=.794, wspace=.13)
    _legend(fig, [_marker(*style, size=3.5) for style in REPLAY.values()], width=2)
    offsets = range(-min(3, min(s["b1"] for s in stops.values()) - 1), 1)
    for ax, n in zip(axes, GRIDS):
        ax.set_title(f"{n}³ cells", pad=3)
        ax.set_yscale("log")
        ax.axhline(1, lw=.75, color="#7D878D", zorder=0)
        ax.set_xticks(offsets)
        ax.margins(x=.1, y=.055)
        for key, (_, color, marker, line) in REPLAY.items():
            ratios = [median(traces[n, rock][stops[n, rock]["b1"] + d][key] / BUDGET
                             for rock in ROCKS) for d in offsets]
            if any(v <= 0 or not math.isfinite(v) for v in ratios):
                raise ValueError(f"Nonpositive or nonfinite median {key} at N={n}")
            ax.plot(offsets, ratios, color=color, ls=line, lw=1.05, marker=marker,
                    ms=3.1, mew=.75, mfc="white" if marker in ("o", "D") else color)
    lo, hi = map(math.log10, axes[0].get_ylim())
    stride = max(1, math.ceil((hi - lo) / 5))
    ticks = range(math.ceil(lo / stride) * stride, math.floor(hi) + 1, stride)
    axes[0].set_yticks([10. ** p for p in ticks])
    axes[0].yaxis.set_major_formatter(LogFormatterMathtext())
    axes[0].yaxis.set_minor_locator(NullLocator())
    axes[0].set_ylabel("Median / budget", labelpad=2)
    fig.text(.56, .017, r"Step $k-k_1$   ·   Replay of repeat 1, nine rocks per grid",
             ha="center", va="bottom", fontsize=7.6)
    return fig


def mechanism(traces, stops):
    """Distinguish the two multiplicative gains from changes in first passes."""
    fig, (ratio, steps) = _rock_panels(
        52, (r"(a) Bound ratio at $k_1$", "(b) Steps saved"), (1.25, 1))
    transitions = (
        ("b2", "babs", TEAL, "D", r"Norm change   $B_2 \rightarrow B_{\mathrm{abs}}$"),
        ("babs", "b1", RUST, "s", r"Sign split   $B_{\mathrm{abs}} \rightarrow B_1$"),
    )
    _legend(fig, [_marker(label, color, mark) for _, _, color, mark, label in transitions])
    for ax, baseline in ((ratio, 1), (steps, 0)):
        ax.axvline(baseline, lw=.7, color="#929BA2", zorder=1)
        ax.margins(x=.1)
    for i, (before, after, color, marker, _) in enumerate(transitions):
        for j, rock in enumerate(ROCKS):
            first = stops[96, rock]
            matched = traces[96, rock][first["b1"]]
            gain = matched[before] / matched[after]
            saved = first[before] - first[after]
            y = j + (i - .5) * .43
            for ax, value, base in ((ratio, gain, 1), (steps, saved, 0)):
                ax.hlines(y, base, value, lw=.7, color=color)
                ax.plot(value, y, marker=marker, ms=3.3, mew=.85,
                        mfc="white" if marker == "D" else color, color=color)
    ratio.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    steps.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    fig.text(.5, .012, "96³ cells   ·   Replay of repeat 1   ·   Each arrow compares two bounds",
             ha="center", va="bottom", fontsize=7.6)
    return fig


CAPTIONS = {
    "outlets": "S1 at 96³. The cube shows solid fraction, dark for pores. The map gives "
               "reference flux per cold-wall cell, scaled by 10³. Outlets A and B split "
               "the central strip. Derived from Imperial College data, CC BY 4.0.",
    "schedule": "S8, first repeat at 96³. Each flux test checks both outlets. "
                "Primal steps only. The two preceding adjoint solves are charged in cold time.",
    "rock_cost": "Change from Every step to Deferred in percent of the three-run Every step "
                 "median per rock. Bars show total cold time and the final row shows monitoring. "
                 "Central sections (x index 48) show solid fraction, dark for pores. "
                 "Derived from Imperial College data, CC BY 4.0.",
    "threshold": "First replayed signed pass per rock at 96³. Each segment joins two "
                 "bounds at one iterate. Underlines mark rocks saving one step. Shading denotes passage.",
    "cost_steps": "Cold time and primal stopping step at 96³. Markers give medians and "
                  "horizontal spans give observed ranges for three timed runs per policy "
                  "and rock (108 solves). Rows within each rock follow legend order.",
    "bounds_replay": "The first timed repeat of each rock is replayed offline. Each point "
                     "is the median over nine rocks of the larger of two outlet values "
                     "divided by the absolute budget. The origin k₁ is each rock's first "
                     "B₁ pass. The grey line denotes the budget. The error curve uses "
                     "the upper endpoint of the reference interval.",
    "mechanism": "Offline replay at 96³, first repeat, nine rocks. Each arrow compares "
                 "the starting bound with the next one. Panel (a) divides their values "
                 "at the same first B₁ pass. Panel (b) subtracts the second bound's "
                 "first passing step from the first bound's first passing step.",
}


def render(input_dir, output_dir):
    from analysis import panels, geometry
    sources = {name: (input_dir / name).read_bytes() for name in ("attempts.csv", "trajectories.csv", "checkpoints.csv")}
    runs, traces, stops = read_study(sources)
    plotted, sections = panels.extract(sources, traces, stops, ROCKS, BUDGET, METHODS)
    metadata = {
        "source_sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in sources.items()},
        "timed_attempts": len(runs), "replayed_cases": len(traces), "target": BUDGET,
        "matplotlib": mpl.__version__, "width_mm": WIDTH_MM, "png_dpi": DPI,
        "captions": CAPTIONS,
        "geometry_sha256": hashlib.sha256(geometry.CACHE.read_bytes()).hexdigest(),
        "data_credit": "Imperial College Consortium on Pore-scale Imaging and Modelling, CC BY 4.0 (data/ATTRIBUTION.md)",
    }
    with mpl.rc_context(STYLE):
        plots = {"cost_steps": cost_steps(runs), "bounds_replay": bounds_replay(traces, stops),
                 "mechanism": mechanism(traces, stops), "outlets": geometry.figure(),
                 "schedule": panels.schedule(_canvas, plotted["schedule"], dict(zip(METHODS, POLICIES))),
                 "rock_cost": panels.costs(_canvas, plotted["cost"], sections),
                 "threshold": panels.threshold(_canvas, plotted["threshold"], RUST, VIOLET)}
        output_dir.mkdir(exist_ok=True, parents=True)
        for name, fig in plots.items():
            fig.savefig(output_dir / f"{name}.pdf", metadata={"CreationDate": None,
                        "Title": name.replace("_", " "), "Subject": CAPTIONS[name]})
            fig.savefig(output_dir / f"{name}.png", dpi=DPI)
    (output_dir / "visual_data.json").write_text(
        json.dumps(plotted, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    (output_dir / "figures.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.input, args.output)
