"""Recreate the two earlier figures retained in the current article."""
import hashlib
import json
import math

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


WINDOWS = ("center", "lower")


PATCH_LIMITS = {"center": (3 / 8, 5 / 8), "lower": (1 / 16, 5 / 16)}


INK = "#233440"


GRID = "#e0e5ea"


CENTER = "#136f84"


LOWER = "#b54d28"


WINDOW_COLORS = {"center": CENTER, "lower": LOWER}


def _patch_marks(ax):
    for window, (y0, y1) in PATCH_LIMITS.items():
        ax.plot([1.017, 1.017], [y0, y1], color=WINDOW_COLORS[window], linewidth=2.2,
                linestyle="-" if window == "center" else "--", solid_capstyle="butt", clip_on=False)


def _field(ax, field, *, cmap="Greys", norm=None, mark_windows=True):
    pic = ax.imshow(field, origin="lower", extent=(0, 1, 0, 1), cmap=cmap, norm=norm,
                    interpolation="nearest", rasterized=True)
    if mark_windows:
        _patch_marks(ax)
    ax.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1), aspect="equal")
    for spine in ax.spines.values():
        spine.set(color="#bbc6cd", linewidth=.55)
    return pic


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bec9d1")
    ax.tick_params(color="#a9b8c3", labelcolor=INK, length=2.5)
    ax.set_axisbelow(True)


def _mechanism_figure(plt, mechanism, output):
    from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
    from matplotlib.lines import Line2D
    receipt = json.loads((mechanism / "mechanism.json").read_bytes())
    payload = mechanism / "mechanism.npz"
    if hashlib.sha256(payload.read_bytes()).hexdigest() != receipt["fields_sha256"]:
        raise ValueError("Mechanism arrays differ from the recorded archive")
    with np.load(payload, allow_pickle=False) as evidence:
        field, maps = evidence["field"], evidence["signed_contributions"]
        ordinals, fluxes, residuals = (evidence[key] for key in ("ordinals", "signed_flux_errors", "relative_residuals"))
    if (maps.shape != (2, *field.shape) or not np.isfinite(maps).all()
            or field.shape != (receipt["n"], receipt["n"]) or np.max(np.abs(maps)) <= 0):
        raise ValueError("Mechanism projection maps have invalid shape or values")
    fig = plt.figure(figsize=(4.78, 3.6))
    layout = fig.add_gridspec(2, 1, height_ratios=(1.12, 1), hspace=.69)
    top = layout[0].subgridspec(2, 3, height_ratios=(1, .06), hspace=.15, wspace=.34)
    geometry, centre, lower = [fig.add_subplot(top[0, j]) for j in range(3)]
    k_cmap = LinearSegmentedColormap.from_list("conductivity", ["#edf2f5", "#2f6275"])
    _field(geometry, field, cmap=k_cmap)
    geometry.set_title("(a) Conductivity", loc="left")
    geometry.text(.05, .08, "$k=1$", transform=geometry.transAxes, fontsize=8, color=INK)
    rows, cols = np.nonzero(field > field.min())
    geometry.text(float(cols.mean() + .5) / field.shape[1], float(rows.mean() + .5) / field.shape[0],
                  f"$k={int(field.max())}$", color="white", fontsize=6.8, ha="center", va="center")
    symmetric = float(np.max(np.abs(maps)))
    norm = SymLogNorm(linthresh=symmetric / 100, vmin=-symmetric, vmax=symmetric, base=10)
    cmap = LinearSegmentedColormap.from_list("signed_projection", ["#305880", "#f4f3ef", "#b44d35"])
    for i, (window, ax) in enumerate(zip(WINDOWS, (centre, lower))):
        picture = _field(ax, maps[i], cmap=cmap, norm=norm)
        label = "Centre" if window == "center" else "Lower"
        ax.set_title(f"({chr(ord('b') + i)}) {label} $z_{{j,i}} r_i$", loc="left", color=WINDOW_COLORS[window])
    cax = fig.add_subplot(top[1, 1:])
    colorbar = fig.colorbar(picture, cax=cax, orientation="horizontal", ticks=[-symmetric, 0, symmetric])
    exponent = math.floor(math.log10(symmetric))
    magnitude = symmetric / 10 ** exponent
    colorbar.ax.set_xticklabels([f"−{magnitude:.1f}", "0", f"{magnitude:.1f}"])
    colorbar.ax.set_xlabel(rf"Cell contribution ($\times 10^{{{exponent}}}$)", fontsize=6.7, labelpad=1.15)
    colorbar.ax.tick_params(labelsize=6.7, length=1.4, pad=.7)
    colorbar.ax.minorticks_off()
    colorbar.outline.set_visible(False)
    bottom = layout[1].subgridspec(1, 2, wspace=.38)
    for ax, title in zip([fig.add_subplot(bottom[0, i]) for i in range(2)],
                         ["(d) True residual / $\\tau$", "(e) Flux error / target"]):
        _clean(ax)
        ax.set(yscale="log", xlabel="PCG step", xlim=(0, int(ordinals[-1]) * 1.02))
        ax.set_title(title, loc="left")
        ax.axhline(1, color="#737a82", ls="--", lw=.8, zorder=0)
        ax.axvline(ordinals[-1], color="#a5acb5", lw=.65, ls=":", zorder=0)
        ax.grid(axis="y", color=GRID, lw=.6)
    ax_residual, ax_flux = fig.axes[-2:]
    floor = np.finfo(float).tiny
    ax_residual.plot(ordinals, np.maximum(residuals / receipt["tau"], floor), color=INK, lw=1)
    ax_residual.plot(ordinals[-1], residuals[-1] / receipt["tau"], "o", color=INK, ms=3)
    for i, window in enumerate(WINDOWS):
        ratios = np.maximum(np.abs(fluxes[:, i]) / receipt["terminal_window_thresholds"][window], floor)
        ax_flux.plot(ordinals, ratios, color=WINDOW_COLORS[window], lw=.8, ls="-" if i == 0 else "--")
        ax_flux.plot(ordinals[-1], ratios[-1], "o" if i == 0 else "s", color=WINDOW_COLORS[window], ms=3)
    labels = [Line2D([], [], color=WINDOW_COLORS[v], ls="-" if i == 0 else "--",
                     marker="o" if i == 0 else "s", ms=3, label="Centre" if i == 0 else "Lower")
              for i, v in enumerate(WINDOWS)]
    ax_flux.legend(handles=labels, loc="upper right", fontsize=6.8, frameon=False, handlelength=1.55)
    fig.subplots_adjust(left=.105, right=.972, top=.94, bottom=.105)
    fig.savefig(output / "mechanism.pdf", dpi=220, metadata={"CreationDate": None, "ModDate": None}, facecolor="white")
    plt.close(fig)


STATES = (
    ("Both pass", ("both_pass",), "#15766a"),
    ("One passes", ("center_pass", "lower_pass"), "#5b548a"),
    ("Both fail", ("both_fail",), "#a14924"),
)


STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": "#29353d",
    "axes.edgecolor": "#88949b",
    "xtick.color": "#29353d",
    "ytick.color": "#29353d",
    "pdf.fonttype": 42,
}


PURPLE = "#51487b"


TAU_LABELS = [rf"$10^{{-{i}}}$" for i in range(5, 11)]


def annotate_axis(ax, prefix, title):
    ax.set_title(f"({prefix})  {title}", loc="left", fontweight="bold", fontsize=7.6, pad=4)
    ax.tick_params(length=2.2, pad=2, width=.55)


def threshold_comparison(data, archive, output):
    with mpl.rc_context(STYLE):
        fig = plt.figure(figsize=(4.8, 2.64))
        grid = fig.add_gridspec(2, 3, height_ratios=(1.0, 1.25), left=.14, right=.98,
                               bottom=.17, top=.91, hspace=.82, wspace=.14)
        x = np.log10(data["flux_targets"])
        panels = {row["exponent"]: row for row in data["panels"] if
                  row["n"] == 128 and row["configuration"] == "pcg64/jacobi"}
        for j, (title, states, color) in enumerate(STATES):
            ax = fig.add_subplot(grid[0, j])
            values = [[sum(row.get(k, 0) for k in states) for row in panels[t]["counts_by_target"]]
                      for t in range(5, 9)]
            palette = mpl.colors.LinearSegmentedColormap.from_list(title, ("#f2f1ee", color))
            ax.imshow(values, extent=(-8.125, -1.875, 8.5, 4.5), aspect="auto",
                      vmin=0, vmax=24, cmap=palette, interpolation="nearest")
            ax.axvline(-5, color="#313336", lw=.65, ls=":")
            ticks = ((-8, -5), (-5,), (-5, -2))[j]
            ax.set_xticks(ticks, [rf"$10^{{{v}}}$" for v in ticks])
            ax.set_yticks(range(5, 9), TAU_LABELS[:4] if j == 0 else [""] * 4)
            if j == 0:
                ax.set_ylabel(r"Residual $\tau$")
            annotate_axis(ax, chr(97 + j), title)
        fig.text(.98, .575, "Shade  0 to 24 materials", ha="right", va="center", color="#465057", fontsize=6.5)
        ax = fig.add_subplot(grid[1, :])
        rows = archive["curve"]
        found = np.array([r["confirmed"] for r in rows])
        unresolved = np.array([r["unresolved"] for r in rows])
        ax.plot(x, found, "-o", color=PURPLE, ms=2.1, lw=1.25, label="Confirmed")
        ax.fill_between(x, found, found + unresolved, where=unresolved > 0, interpolate=True,
                        color="#d9d6e5", label="Allowing all unresolved")
        ax.axvline(-5, color="#525c61", lw=.8, ls=":")
        fixed = archive["fixed_point"]["confirmed"]
        ax.scatter([-5], [fixed], color=PURPLE, edgecolor="white", lw=.7, s=31, zorder=4)
        ax.annotate(f"{fixed}/{rows[0]['planned']}", (-5, fixed), xytext=(5, 2),
                    textcoords="offset points", color=PURPLE, fontweight="bold")
        ax.set(xlim=(-8.125, -1.875), ylim=(-1, 54), ylabel="Materials",
               xlabel=r"Flux target $\epsilon$")
        ax.set_xticks(range(-8, -1), [rf"$10^{{{v}}}$" for v in range(-8, -1)])
        ax.set_yticks((0, 20, 40))
        ax.grid(axis="y", alpha=.24, lw=.52)
        ax.legend(loc="upper right", frameon=False, fontsize=6.0, handlelength=1.5)
        annotate_axis(ax, "d", "Same-window recurrence across the two grids")
        fig.savefig(output, metadata={"Creator": "Round 2 computational study", "CreationDate": None, "ModDate": None})
        plt.close(fig)


def earlier_figures(data, output):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 7.6, "axes.titlesize": 8.1,
                         "axes.labelsize": 7.5, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
                         "pdf.fonttype": 42, "axes.labelcolor": INK, "text.color": INK}):
        _mechanism_figure(plt, data, output)
    counts = json.loads((data / "thresholds.json").read_bytes())
    threshold_comparison(counts, counts, output / "thresholds.pdf")
