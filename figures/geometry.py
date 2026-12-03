"""Show the measured S1 material section and the two registered outlet supports."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from solver.fv import WINDOWS, assemble
from solver.inputs import volume_field


def make_figure(output_pdf: Path):
    _, field = volume_field(None, 48)
    n = field.shape[0]
    system = assemble(field)
    style = {"font.size": 8, "axes.linewidth": .6, "pdf.fonttype": 42}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(122 / 25.4, 53 / 25.4))
        material = fig.add_axes((.093, .20, .275, .635))
        scale = fig.add_axes((.398, .20, .019, .635))
        wall = fig.add_axes((.64, .20, .275, .635))
        section = material.imshow(field[:, :, n // 2], origin="lower", extent=(0, 1, 0, 1),
                                  interpolation="none", cmap="cividis", vmin=1, vmax=100)
        bar = fig.colorbar(section, cax=scale, ticks=(1, 50, 100))
        bar.set_label("Conductivity $k$", labelpad=2)
        bar.ax.tick_params(length=2, pad=2)
        fig.text(.048, .905, "(a)  S1 conductivity section", fontsize=8.7)
        fig.text(.604, .905, "(b)  Outlets on the cold wall", fontsize=8.7)
        for ax in (material, wall):
            ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="$y$", ylabel="$z$")
            ax.set_xticks((0, .5, 1), ("0", "0.5", "1"))
            ax.set_yticks((0, .5, 1), ("0", "0.5", "1"))
            ax.tick_params(length=2.4, pad=2)
            ax.xaxis.labelpad = 0
            ax.yaxis.labelpad = 1.5

        for j, (name, color) in enumerate(zip(WINDOWS, ("#efdac4", "#c5dede"), strict=True), 1):
            cells = system.goals[name].reshape(field.shape)
            mask = cells[:, :, -1] > 0
            zz, yy = np.nonzero(mask)
            z0, z1 = int(zz.min()), int(zz.max()) + 1
            y0, y1 = int(yy.min()), int(yy.max()) + 1
            if mask.sum() != (z1-z0)*(y1-y0) or mask.sum() != n*n//4 or np.any(cells[:, :, :-1]):
                raise ValueError(f"Unexpected outlet support for {name}")
            wall.add_patch(Rectangle((y0/n, z0/n), (y1-y0)/n, (z1-z0)/n,
                                     facecolor=color, edgecolor="#34434a", linewidth=.8))
            wall.text((y0+y1)/(2*n), (z0+z1)/(2*n), f"$J_{j}$",
                      ha="center", va="center", fontsize=10)
        output_pdf = Path(output_pdf)
        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_pdf, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
