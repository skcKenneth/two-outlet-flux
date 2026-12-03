"""Recheck the V4 stopping iterations and cost components at the crossover endpoints."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from round5.crossover import TARGETS, tag, verdict


def write_endpoints(output):
    legacy = Path(__file__).resolve().parents[1] / "round5"
    hashes = (legacy / "registrations.sha256").read_text(encoding="ascii").splitlines()
    registration = next(digest for digest, name in (line.split() for line in hashes)
                        if name == "crossover/registration.json")
    main_target = 2.5e-6
    rows = []
    with ZipFile(legacy / "evidence/crossover.zip") as bundle:
        manifest = json.loads(bundle.read("SHA256SUMS.json"))
        if sha256(bundle.read("registration.json")).hexdigest() != registration:
            raise ValueError("V4 registration differs from the archived schedule")

        def receipt(group, target):
            path = f"raw/{group}_{tag(target)}.json"
            data = bundle.read(path)
            row = json.loads(data)
            if (sha256(data).hexdigest() != manifest[path] or row["registration"] != registration
                    or row["group"] != group or row["target"] != target
                    or verdict(row, main_target if target is None else target) != "qualified"):
                raise ValueError(f"Unverified V4 endpoint receipt: {path}")
            return row

        for n in (24, 32):
            setup_times, direct_times, pcg_times, ratios = [], [], [], []
            certificate_count = same_iterate = at_step_ten = 0
            for specimen in range(1, 10):
                direct, certified = [], []
                for repeat in range(1, 4):
                    group = f"small_S{specimen}_N{n}_T1_R{repeat}"
                    primal = receipt(group, None)
                    direct.append(primal)
                    budgets = [receipt(group, target) for target in TARGETS]
                    if any(r["system_sha256"] != primal["system_sha256"] for r in budgets):
                        raise ValueError(f"Mixed matrices in {group}")
                    certified.append(next(r for r in budgets if r["target"] == main_target))
                    certificate_count += len(budgets)
                    at_step_ten += sum(r["iterations"] == 10 for r in budgets)
                    same_iterate += len({r["x_sha256"] for r in budgets}) == 1
                setup_times.append(median(r["setup_seconds"] for r in direct))
                direct_times.append(median(r["seconds"] for r in direct))
                pcg_times.append(median(r["seconds"] for r in certified))
                ratios.append(pcg_times[-1] / direct_times[-1])
            rows.append(dict(
                cells_per_axis=n, specimens=len(ratios), specimen_repeat_triplets=3 * len(ratios),
                certified_runs=certificate_count, stopped_at_step_10=at_step_ten,
                identical_iterate_triplets=same_iterate, main_target=main_target,
                direct_setup_seconds=median(setup_times), direct_delivery_seconds=median(direct_times),
                certified_pcg_seconds=median(pcg_times), median_paired_ratio=median(ratios),
                min_paired_ratio=min(ratios), max_paired_ratio=max(ratios)))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "v4_endpoints.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
