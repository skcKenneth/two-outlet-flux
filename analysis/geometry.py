"""Isometric S1 geometry and per-cell reference contributions on the cold wall.

From the project root, regenerate data/geometry.npz from the optional bundle:
    python -m analysis.geometry sandstone-inputs.zip
The extraction uses solver.inputs.load_labels and requires bsdtar with 7z
support. Drawing from the included arrays only needs Matplotlib and NumPy.

Image data: Imperial College Consortium on Pore-scale Imaging and Modelling,
https://doi.org/10.6084/m9.figshare.1189274.v1 (CC BY 4.0, data/ATTRIBUTION.md).
The three exposed faces count solid voxels in each 2 x 2 x 2 block of the
central 192-cube. Axes in the solver are ordered (z, y, x). Wall contributions
use the archived same-grid reference, independently of all online methods.
"""
import hashlib
import io
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from matplotlib.transforms import Affine2D


DATA = Path(__file__).resolve().parents[1] / "data"
CACHE = DATA / "geometry.npz"
INK, TEAL, ORANGE = "#203143", "#006D6C", "#B94918"


def regenerate(bundle, dest=CACHE):
    """Recover the exact three faces and reference field for this figure."""
    from solver.inputs import SOURCES, load_labels
    with ZipFile(bundle) as z, tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "S1.7z"
        raw.write_bytes(z.read("data/sources/S1.7z"))
        crop = load_labels(raw)[54:246, 54:246, 54:246]
        vector = z.read("data/references/3d_S1_N96.npy")
    counts = crop.reshape(96, 2, 96, 2, 96, 2).sum(axis=(1, 3, 5), dtype=np.uint8)
    field = 1. + 99. * counts.astype(float) / 8
    signature = hashlib.sha256(str((field.dtype.str, field.shape)).encode("ascii"))
    signature.update(field.view(np.uint8))
    receipt = json.loads((DATA / "references/3d_S1_N96.json").read_bytes())
    if (signature.hexdigest() != SOURCES["S1"]["fields"]["96"] or
            signature.hexdigest() != receipt["field_sha256"] or
            hashlib.sha256(vector).hexdigest() != receipt["vector_sha256"]):
        raise ValueError("S1 field or reference vector differs from registration")
    ref = np.load(io.BytesIO(vector), allow_pickle=False).reshape(96, 96, 96)
    flux = (2 * field[:, :, -1] / 96) * ref[:, :, -1]
    check_flux(flux)
    np.savez_compressed(dest, front=counts[:, 0, :], top=counts[-1, :, :],
                        cold=counts[:, :, -1], flux=flux)


def check_flux(flux):
    receipt = json.loads((DATA / "references/3d_S1_N96.json").read_bytes())
    if flux.shape != (96, 96) or not np.all((flux >= 0) & (flux <= .027)):
        raise ValueError("Reference field outside S1 display range")
    for window, y in zip(("lower", "upper"), (slice(0, 48), slice(48, 96))):
        if abs(flux[24:72, y].sum() - receipt["flux"][window]["J_ref"]) > 1e-12:
            raise ValueError("Incorrect reference wall contribution for " + window)


def figure():
    """Use a true isometric projection with a face-on (y,z) view at right."""
    with np.load(CACHE, allow_pickle=False) as data:
        top, front, cold, flux = (data[key] for key in ("top", "front", "cold", "flux"))
    check_flux(flux)
    fig = Figure(figsize=(122/25.4, 46/25.4), dpi=600)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 122), ylim=(0, 46), aspect="equal")
    ax.axis("off")

    def label(x, y, text, size=7.6, color=INK, **kw):
        ax.text(x, y, text, fontsize=size, color=color, ha=kw.pop("ha", "center"),
                va="center", zorder=9, **kw)

    def line(a, b, col=INK, width=.6, **kw):
        ax.plot(*zip(a, b), color=col, lw=width, zorder=5, **kw)

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=.7,
                    color=INK, mutation_scale=7, shrinkA=0, shrinkB=0), zorder=6)

    o = np.array([11.5, 12.3])
    x = np.array([np.sqrt(3)*10.6, -10.6])
    y = x * [1, -1]
    z = np.array([0, 21.2])

    def face(origin, horiz, vert, grid, solid):
        # Face-specific illumination. No depth interpolation across voxels.
        tr = Affine2D.from_values(*horiz, *vert, *origin) + ax.transData
        t = grid[..., None] / 8
        rgb = (1-t) * np.array(to_rgb("#162C3B")) + t * np.array(to_rgb(solid))
        ax.imshow(rgb, origin="lower", extent=(0, 1, 0, 1), interpolation="nearest",
                  transform=tr, zorder=1)
        ax.add_patch(Polygon([origin, origin+horiz, origin+horiz+vert, origin+vert],
                             fill=False, edgecolor=INK, lw=.65, zorder=2))

    face(o + z, x, y, top, "#F4E8CB")
    face(o, x, z, front, "#CCB48B")
    face(o + x, y, z, cold, "#97A9AB")
    label(.5, 43.4, "S1  ·  96³ cells", 8.3, ha="left", weight="bold")
    label(.5, 37.4, r"$u=1$", 8, ORANGE, ha="left")
    line((8.5, 37.4), o + z + .18*y, ORANGE, .8)
    line(o + z, o + z + y, ORANGE, 1.55)
    arrow(o + [0, -1.7], o + .72*x + [0, -1.7])
    label(17, 4.4, r"$x$", 8.3)
    arrow(o + x + [3.3, 0], o + x + .72*y + [3.3, 0])
    label(41, 4.3, r"$y$", 8.3)
    arrow(o + [-2, 0], o + .72*z + [-2, 0])
    label(7.2, 20, r"$z$", 8.3)
    label(53.2, 39, r"$u=0$", 8.2, TEAL)
    line(o+x+y+z, (51, 37.2), TEAL, .8)

    # The map and projected labels share the same window split.
    left, bottom, side = 71, 6, 34
    for start, target in ((o+x+y+z, (left, bottom+side)), (o+x+y, (left, bottom))):
        line(start, start + .74*(target-start), "#7D8E98", .55, ls=(0, (3, 2)))
    cmap = LinearSegmentedColormap.from_list("wall", ["#14223D", "#0B575E", "#188D81",
                     "#7BC1A5", "#EAD979", "#FFF5D1"])
    ax.imshow(1000*flux, origin="lower", extent=(left, left+side, bottom, bottom+side),
              cmap=cmap, vmin=0, vmax=27, interpolation="nearest", zorder=1)
    ax.add_patch(Polygon([(71, 6), (105, 6), (105, 40), (71, 40)], fill=False,
                         edgecolor=INK, lw=.65, zorder=4))

    for origin, h, v in ((o+x, y, z), (np.array([left, bottom]),
                                       np.array([side, 0]), np.array([0, side]))):
        for j, (letter, color) in enumerate((("A", ORANGE), ("B", TEAL))):
            p = origin + .5*j*h + .25*v
            vs = [p, p+.5*h, p+.5*(h+v), p+.5*v]
            for c, w in ((INK, 2.0), ("white", 1.05)):
                ax.add_patch(Polygon(vs, fill=False, edgecolor=c, lw=w, zorder=5))
            pos = p + .25*(h+v)
            ax.plot(*pos, "o", color=color, ms=11.6, mec="white", mew=.8, zorder=8)
            label(*pos, letter, 7.5, "white", weight="bold")
    label(88, 43.2, "Cold-wall flux per cell", 8, weight="bold")
    label(62, 23, r"$z$", 8.4)
    for i, s in enumerate(("0", "¼", "½", "¾", "1")):
        yy = bottom + side*i/4
        line((70, yy), (71, yy))
        label(68.9, yy, s, 7.4, ha="right")
    for i, s in enumerate(("0", "½", "1")):
        xx = left + side*i/2
        line((xx, 5), (xx, 6))
        label(xx, 2.8, s, 7.4)
    label(109, 2.8, r"$y$", 8.4)
    ax.imshow(np.linspace(0, 27, 256)[:, None], origin="lower", cmap=cmap, vmin=0, vmax=27,
              extent=(109, 112, bottom, bottom+side), interpolation="nearest")
    for i in (0, 9, 18, 27):
        yy = bottom + side*i/27
        line((112, yy), (112.9, yy))
        label(113.7, yy, str(i), 7.4, ha="left")
    label(114, 43.2, r"$\times10^{-3}$", 7.4)
    return fig


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    regenerate(args.bundle)
