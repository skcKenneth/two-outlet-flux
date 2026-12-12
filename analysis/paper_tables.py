"""Reconstruct the paper's tables and norm-ball diagnostic without a solver."""

import ast
import csv
import hashlib
import io
import json
import math
import struct
from pathlib import Path
from statistics import median


def _rows(results, summary, name):
    data = (results / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != summary["csv_sha256"][name]:
        raise ValueError(f"Result digest mismatch: {name}")
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")))


def _measurements(campaign, results):
    raw = (campaign / "registration.json").read_bytes()
    registration = json.loads(raw)
    summary = json.loads((results / "summary.json").read_bytes())
    digest = hashlib.sha256(raw).hexdigest()
    if digest != summary["registration_sha256"]:
        raise ValueError("Results and registration do not match")

    schedule = registration["schedule"]
    rocks = sorted({g["specimen"] for g in schedule}, key=lambda s: int(s[1:]))
    grids = sorted({g["n"] for g in schedule})
    repeats = sorted({g["repeat"] for g in schedule})
    expected = {(g["n"], g["specimen"], g["repeat"], method)
                for g in schedule for method in g["methods"]}
    attempts = _rows(results, summary, "attempts.csv")
    runs = {(int(r["n"]), r["specimen"], int(r["repeat"]), r["method"]): r
            for r in attempts}
    if len(attempts) != len(expected) or runs.keys() != expected:
        raise ValueError("Expected exactly one attempt per registered slot")
    if any(r["verdict"] != "qualified" for r in attempts):
        raise ValueError("Paper summaries require the complete qualified cohort")

    large = max(grids)
    matches = 0
    for rock in rocks:
        for rep in repeats:
            group = [runs[large, rock, rep, m] for m in ("fixed10", "b1", "deferred")]
            stops = {(r["iterations"], r["x_sha256"]) for r in group}
            matches += len(stops) == 1 and bool(group[0]["x_sha256"])

    def within(rock, method, column):
        return median(float(runs[large, rock, rep, method][column]) for rep in repeats)

    pairs = {}
    for column in ("seconds", "monitor_seconds"):
        ratios = [within(s, "deferred", column) / within(s, "b1", column) for s in rocks]
        pairs[column] = dict(ratios=ratios, median_change_pct=100 * (median(ratios) - 1),
                             lower=sum(r < 1 for r in ratios))

    passages = _rows(results, summary, "passages.csv")
    cells = {(int(p["n"]), p["specimen"]): p for p in passages}
    if len(cells) != len(passages) or cells.keys() != {(n, s) for n in grids for s in rocks}:
        raise ValueError("Incomplete or duplicated first-passage records")
    first_pass = {}
    for n in grids:
        rows = [cells[n, rock] for rock in rocks]
        first_pass[str(n)] = dict(
            gains=[median(float(r[key]) for r in rows)
                   for key in ("norm_gain", "sign_gain", "total_gain")],
            sign_earlier=sum(int(r["sign_steps"]) > 0 for r in rows),
            lag=[int(r["b1_lag"]) for r in rows],
        )
    return registration, dict(registration=digest, rocks=rocks, matching_groups=matches,
                              pairs=pairs, first_pass=first_pass)


def paper_tables(campaign: Path, results: Path) -> str:
    """Return LF-terminated TeX for the paired costs and first-passage comparisons."""
    _, data = _measurements(campaign, results)
    lines = ["% Derived from the frozen first cohort. All numbers are displayed at paper precision.",
             r"\newcommand{\CostRows}{%"]
    for heading, column in (("Cold", "seconds"), ("Monitor", "monitor_seconds")):
        ratios = data["pairs"][column]["ratios"]
        lines.append(" & ".join([heading, *(f"{x:.3f}" for x in ratios)]) + r" \\")
    lines.extend(["}", r"\newcommand{\PassRows}{%"])
    for grid, row in data["first_pass"].items():
        lag = row["lag"]
        values = [grid, *(f"{x:.2f}" for x in row["gains"]),
                  f"{row['sign_earlier']}/{len(lag)}", f"{min(lag)}--{max(lag)}"]
        lines.append(" & ".join(values) + r" \\")
    return "\n".join([*lines, "}", ""])


def _inlet_norm(path, n, field_digest):
    """Check the complete registered field before reading its nonzero RHS plane."""
    with path.open("rb") as stream:
        if stream.read(8) != b"\x93NUMPY\x01\x00":
            raise ValueError(f"Expected a version 1 NPY file: {path}")
        length = int.from_bytes(stream.read(2), "little")
        if not 0 < length <= 4096:
            raise ValueError(f"Invalid NPY header length: {path}")
        header = ast.literal_eval(stream.read(length).decode("ascii"))
        if header != dict(descr="<f8", fortran_order=False, shape=(n, n, n)):
            raise ValueError(f"Unexpected field layout: {path}")
        payload = stream.read(8 * n**3 + 1)
    # The registered array digest includes dtype and shape, but excludes NPY padding.
    sha = hashlib.sha256(str((header["descr"], header["shape"])).encode("ascii"))
    sha.update(payload)
    if len(payload) != 8 * n**3 or sha.hexdigest() != field_digest:
        raise ValueError(f"Field digest mismatch: {path}")
    # In C order each (z,y) row starts at x=0, with hot-wall weight 2*k/N.
    inlet = struct.iter_unpack(f"<d{8 * (n - 1)}x", payload)
    return math.sqrt(math.fsum((2 * k / n)**2 for (k,) in inlet))


def diagnostics(campaign: Path, results: Path) -> dict:
    """Return the paired changes, identical-stop count and per-rock norm-ball factors."""
    reg, data = _measurements(campaign, results)
    n = max(map(int, data["first_pass"]))
    factors = {}
    for rock in data["rocks"]:
        key = f"3d_{rock}_N{n}"
        norm = _inlet_norm(campaign / "fields" / f"{key}.npy", n,
                           reg["reference_inputs"][key]["field_sha256"])
        ratio = n**1.5 * reg["rtol"] * norm / reg["target"]
        factors[rock] = dict(norm_b=norm, worst_main_term_in_budgets=ratio)
    ratios = [r["worst_main_term_in_budgets"] for r in factors.values()]
    data["input_norm_diagnostic"] = factors
    data["norm_ball_budget_range"] = [round(min(ratios), 2), round(max(ratios), 2)]
    return data
