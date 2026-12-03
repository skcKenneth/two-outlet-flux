"""Rebuild the paper figures and tables from recorded measurements."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
from math import comb
from pathlib import Path
from statistics import median, quantiles
from zipfile import ZipFile

from figures import cost_figure, records, transfer_figure
from earlier_figures import earlier_figures
import matplotlib.pyplot as plt

DATA = Path(__file__).resolve().parent / "data"
TARGET = 2.5e-6


def read_csv(name):
    opener = gzip.open if name.endswith(".gz") else open
    with opener(DATA / name, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def complete_median(repeats, column):
    if sorted(int(r["session"]) for r in repeats) != [1, 2, 3]:
        raise ValueError("Each case and policy requires three registered repeat slots")
    if any(r[column] == "" for r in repeats):
        return None
    return median(float(r[column]) for r in repeats)


def paired(top, base, qualified):
    ratios = {}
    for specimen in sorted(top.keys() & base.keys()):
        a, b = top[specimen], base[specimen]
        if qualified and not (a["qualified"] and b["qualified"]):
            continue
        if a["seconds"] is not None and b["seconds"] is not None:
            ratios[specimen] = a["seconds"] / b["seconds"]
    vals = list(ratios.values())
    quart = quantiles(vals, n=4, method="inclusive") if len(vals) > 1 else vals * 3
    return dict(by_specimen=ratios, pairs=len(vals), median=median(vals) if vals else None,
                q25=quart[0] if vals else None, q75=quart[2] if vals else None)


def cost_groups(rows):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        policy = row["policy"]
        if row.get("phase") == "relaxed":
            policy += row["rss_gib"]
        groups[row["group"]][policy][row["specimen"]].append(row)
    result = {}
    for group, policies in groups.items():
        cases, stats = {}, {}
        populations = {frozenset(pop) for pop in policies.values()}
        if len(populations) != 1:
            raise ValueError(f"Non-matching specimen sets within {group}")
        for policy, specimens in policies.items():
            cases[policy] = {
                s: dict(seconds=complete_median(reps, "cold_seconds"),
                        qualified=all(r["qualified"] == "True" for r in reps))
                for s, reps in specimens.items()
            }
            timed = [r["seconds"] for r in cases[policy].values() if r["seconds"] is not None]
            slots = [r for reps in specimens.values() for r in reps]
            peaks = [int(r["peak_tree_rss_bytes"]) for r in slots if r.get("peak_tree_rss_bytes")]
            components = {}
            for name in ("assembly", "setup", "primal", "adjoint", "monitor", "delivery"):
                col = name + "_seconds"
                if col in slots[0]:
                    vals = [complete_median(reps, col) for s, reps in specimens.items()
                            if cases[policy][s]["seconds"] is not None]
                    observed = [v for v in vals if v is not None]
                    if observed:
                        components[col] = median(observed)
            stats[policy] = dict(timed=len(timed), seconds=median(timed) if timed else None,
                                 peak_gib=max(peaks)/2**30 if peaks else None,
                                 qualified=sum(c["qualified"] for c in cases[policy].values()),
                                 statuses=dict(Counter(r["status"] for r in slots)), components=components)
        ratios = {}
        for a, b in product(cases, repeat=2):
            qualified = paired(cases[a], cases[b], True)
            ratios[f"{a}/{b}"] = dict(**qualified, all_completed=paired(cases[a], cases[b], False))
        for ordering in ("geometric", "default"):
            if ordering not in policies or "certificate" not in policies:
                continue
            certified_direct = {}
            for specimen, reps in policies[ordering].items():
                totals = [float(r["cold_seconds"])+float(r["addon_seconds"]) for r in reps
                          if r["cold_seconds"] and r["addon_seconds"] and r["addon_status"] == "complete"]
                certified_direct[specimen] = dict(
                    seconds=median(totals) if len(totals) == 3 else None,
                    qualified=cases[ordering][specimen]["qualified"] and all(r["addon_certified"] == "True" for r in reps))
            ratios[f"certificate/{ordering}_certified"] = dict(
                **paired(cases["certificate"], certified_direct, True),
                all_completed=paired(cases["certificate"], certified_direct, False))
        result[group] = dict(planned=len(next(iter(populations))), policies=stats, ratios=ratios)
    return result


def transfer():
    outcomes = defaultdict(dict)
    for r in read_csv("transfer.csv"):
        group = outcomes[r["scale"], r["cohort"], r["case_id"]]
        e = int(r["exponent"])
        if e in group:
            raise ValueError("Duplicate tolerance rung")
        group[e] = r["outcome"]
    if any(set(g) != set(range(6, 11)) for g in outcomes.values()):
        raise ValueError("Missing tolerance rung")
    first_hits, fixed = [], []
    for scale, cohort, e in product(("common", "own"), ("synthetic", "sandstone"), range(6, 11)):
        group = [g for (s, c, _), g in outcomes.items() if (s, c) == (scale, cohort)]
        base = dict(scale=scale, cohort=cohort, exponent=e, planned=len(group))
        fixed.append(dict(**base, qualified=sum(g[e] == "both_pass" for g in group)))
        through = [[g[k] for k in range(6, e+1)] for g in group]
        first_hits.append(dict(**base, confirmed_by_rung=sum("both_pass" in v for v in through),
                               possible_by_rung=sum(any(x in ("both_pass", "unresolved", "not_observed")
                                                        for x in v) for v in through)))
    return first_hits, fixed


def predictions():
    configs = defaultdict(list)
    for r in read_csv("predictions.csv"):
        if r["observed"]:
            configs[r["configuration"]].append(r)
    result = []
    for name, rows in configs.items():
        counts = Counter((r["rho"] == r["observed"], r["aligned"] == r["observed"]) for r in rows)
        a, b = counts[True, False], counts[False, True]
        total = a + b
        p = min(1., 2 * sum(comb(total, k) for k in range(min(a,b)+1)) / 2**total)
        result.append(dict(configuration=name, splits=len(rows), rho_correct=counts[True, True]+a,
                           aligned_correct=counts[True, True]+b, rho_only=a, aligned_only=b,
                           p_two_sided=p))
    last = 0.
    for i, row in enumerate(sorted(result, key=lambda r: r["p_two_sided"])):
        last = max(last, min(1., (len(result)-i)*row["p_two_sided"]))
        row["p_holm"] = last
    return result


def checkpoints():
    checks = read_csv("checkpoints.csv.gz")
    cases = defaultdict(list)
    joint = Counter()
    for r in checks:
        accepted = max(float(r["a_online_upper"]), float(r["b_online_upper"])) <= TARGET
        labels = (r["a_offline_label"], r["b_offline_label"])
        offline = "pass" if labels == ("pass", "pass") else "fail" if "fail" in labels else "unresolved"
        if accepted:
            joint[offline] += 1
        cases[r["case"], int(r["session"])].append((int(r["step"]), accepted, offline))
    lags = defaultdict(set)
    for (case, _), steps in cases.items():
        steps.sort()
        certified = next((s for s, online, _ in steps if online), None)
        first_pass = next((s for s, _, offline in steps if offline == "pass"), None)
        first_possible = next((s for s, _, offline in steps if offline != "fail"), None)
        lag = certified-first_pass if certified is not None and first_pass == first_possible and first_pass is not None else None
        lags[case].add(lag)
    return dict(cases=len(lags), returned_runs=len(cases), visits=len(checks), jointly_accepted=joint.total(),
                independently_passing=joint["pass"], false=joint["fail"], unresolved=joint["unresolved"],
                cases_with_zero_lag=sum(values == {0} for values in lags.values()))


def rebuild(out):
    out.mkdir(parents=True, exist_ok=True)
    rows = read_csv("attempts.csv")
    counts = Counter(r["phase"] for r in rows)
    if counts != {"core2":255, "core3":378, "relaxed":18} or len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Incomplete or repeated V3 attempt")
    groups = cost_groups(rows)
    history = cost_groups([dict(**r, group="earlier_96") for r in read_csv("earlier_96.csv")])["earlier_96"]
    first_hits, fixed = transfer()
    earlier_figures(DATA, out)
    with plt.rc_context({"font.size":9, "axes.titlesize":10, "axes.labelsize":9,
                         "axes.spines.top":False, "axes.spines.right":False, "pdf.fonttype":42}):
        transfer_figure({"first_hit":first_hits}, out)
        cost_figure({"groups":groups}, out)
    records(out/"table2_predictions.csv", predictions())
    resources = []
    for group in ("3D_48", "3D_64", "3D_96", "relaxed_96"):
        for policy, stats in groups[group]["policies"].items():
            if policy != "fixed8":
                resources.append(dict(group=group, policy=policy, planned=groups[group]["planned"],
                                      timed=stats["timed"], qualified=stats["qualified"], seconds=stats["seconds"],
                                      peak_gib=stats["peak_gib"], status_counts=json.dumps(stats["statuses"], sort_keys=True)))
    records(out/"table3_resources.csv", resources)
    records(out/"transfer_fixed_rung.csv", fixed)
    ratios = []
    for group, data in groups.items():
        for label, ratio in data["ratios"].items():
            for population, subset in (("qualified", ratio), ("all_completed", ratio["all_completed"])):
                ratios.append(dict(group=group, policies=label, population=population, pairs=subset["pairs"],
                                   median=subset["median"], q25=subset["q25"], q75=subset["q75"]))
    records(out/"paired_costs.csv", ratios)
    old = history["ratios"]["certificate/fixed8"]["all_completed"]
    geometric = {n:groups[f"3D_{n}"]["ratios"]["certificate/geometric"] for n in (48, 64, 96)}
    nine = {f"S{i}" for i in range(1, 10)}
    brackets = [[a, b] for a, b in ((48, 64), (64, 96))
                if set(geometric[a]["by_specimen"]) == set(geometric[b]["by_specimen"]) == nine
                and (geometric[a]["median"]-1)*(geometric[b]["median"]-1) < 0]
    six = {n:[v for s, v in r["by_specimen"].items() if s not in {"S1", "S5", "S9"}]
           for n, r in geometric.items()}
    headline = dict(attempts_by_phase=dict(counts), checkpoints=checkpoints(),
                    earlier_96=dict(fixed8_qualified=history["policies"]["fixed8"]["qualified"],
                                    certificate_over_fixed8=old["median"], pairs=old["pairs"]),
                    terminal_audit=dict(iterative=sum(r["iterative_certified"]=="True" for r in rows),
                                        factor_reuse=sum(r["addon_certified"]=="True" for r in rows),
                                        false=sum(int(r["joint_false"]) for r in rows),
                                        unresolved=sum(int(r["joint_unresolved"]) for r in rows)),
                    certificate_components_96=groups["3D_96"]["policies"]["certificate"]["components"],
                    certificate_over_geometric={n:r["median"] for n,r in geometric.items()},
                    crossover_brackets=brackets,
                    six_outside_pilot={n:dict(pairs=len(v), median=median(v) if v else None)
                                       for n, v in six.items()},
                    certificate_over_certified_geometric_96=groups["3D_96"]["ratios"]["certificate/geometric_certified"]["median"],
                    certificate_over_fixed10_96=groups["3D_96"]["ratios"]["certificate/fixed10"]["all_completed"]["median"])
    report = json.dumps(headline, indent=2, allow_nan=False)
    (out / "summary.json").write_text(report+"\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    output = parser.parse_args().output
    rebuild(output)
    from round5.replay import replay as replay_followup
    from round6.equal_assurance import replay as replay_equal_assurance
    from round6.v4_endpoints import write_endpoints
    replay_followup(output / "round5")
    write_endpoints(output / "round6")
    followup = Path(__file__).resolve().parent / "round6"
    bundle = followup / "evidence/equal_assurance.zip"
    digest, filename = (followup / "registrations.sha256").read_text(encoding="ascii").split()
    with ZipFile(bundle) as evidence:
        if filename != "registration.json" or sha256(evidence.read(filename)).hexdigest() != digest:
            raise ValueError("The final comparison differs from its published registration")
    replay_equal_assurance(bundle, output / "round6/equal_assurance")
