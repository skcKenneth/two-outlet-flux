"""Rebuild the final comparisons and four paper figures from the study inputs."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from round7.checkpoint_figure import make_figure as plot_checkpoints
from round7.crossover_figure import make_figure as plot_crossover
from round7.geometry_figure import make_figure as plot_geometry
from round7.overhead_figure import make_figure as plot_overhead
from round7.residual_study import replay


HERE = Path(__file__).resolve().parent / "round7"
COMPARATOR_SHA256 = "552c071610c5d9e08dd9415c23f1e01261079ee6d2f55380801c471c2f50dfb0"


def earlier_comparison(out):
    path = HERE / "adjoint_comparators.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != COMPARATOR_SHA256:
        raise ValueError("The earlier measurement extract differs from the published input")
    groups = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["grid"]), row["specimen"], row["policy"])
            repeat = int(row["repeat"])
            if repeat in groups[key] or row["qualified"] != "1":
                raise ValueError(f"Unexpected earlier trial {key}, repeat {repeat}")
            groups[key][repeat] = row
    cells, by_grid = [], []
    for n in (16, 24, 32, 40, 96):
        other = "fixed10" if n == 96 else "dual_direct"
        ratios, costs, steps = [], defaultdict(list), Counter()
        for i in range(1, 10):
            specimen = f"S{i}"
            arm = groups[n, specimen, "dual_pcg"]
            control = groups[n, specimen, other]
            if set(arm) != {1, 2, 3} or set(control) != {1, 2, 3}:
                raise ValueError(f"Incomplete earlier comparison for {specimen} on {n}")
            top = median(float(r["seconds"]) for r in arm.values())
            base = median(float(r["seconds"]) for r in control.values())
            ratio = top / base
            ratios.append(ratio)
            costs["dual_pcg_seconds"].append(top)
            costs["comparator_seconds"].append(base)
            steps.update(int(r["iterations"]) for r in arm.values() if r["iterations"])
            for name in ("setup_seconds", "primal_seconds", "adjoint_seconds", "monitor_seconds"):
                if all(r[name] for r in arm.values()):
                    costs[name].append(median(float(r[name]) for r in arm.values()))
            cells.append((n, specimen, other, top, base, ratio))
        by_grid.append(dict(n=n, comparator=other, pairs=len(ratios),
                            median_ratio=median(ratios), min_ratio=min(ratios),
                            max_ratio=max(ratios), dual_pcg_steps=dict(sorted(steps.items())),
                            **{k: median(v) for k,v in costs.items()}))
    with (out / "adjoint_specimens.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("n", "specimen", "comparator", "dual_pcg_seconds", "comparator_seconds", "ratio"))
        writer.writerows(cells)
    (out / "adjoint_comparison.json").write_text(
        json.dumps(by_grid, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rebuild(out):
    bundle = HERE / "evidence/residual.zip"
    manifest = (HERE / "registration.sha256").read_text(encoding="ascii").split()
    with ZipFile(bundle) as z:
        frozen = z.read("registration.json")
    if manifest != [hashlib.sha256(frozen).hexdigest(), "registration.json"]:
        raise ValueError("The measurements do not use the registration published before timing")
    out.mkdir(parents=True, exist_ok=True)
    report = replay(bundle, out)
    earlier_comparison(out)
    plot_geometry(out / "geometry.pdf")
    plot_crossover(out / "cases.csv", out / "adjoint_specimens.csv", out / "crossover.pdf")
    plot_checkpoints(out / "checkpoints.csv", out / "checkpoints.pdf")
    plot_overhead(out / "cases.csv", out / "overhead.pdf")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    report = rebuild(parser.parse_args().output)
    print(f"{report['slots']} enrolled solves, {report['qualification']}; brackets {report['brackets']}")
