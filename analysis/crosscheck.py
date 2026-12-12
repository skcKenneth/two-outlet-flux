"""Independent stdlib audit of frozen records and exported claims, without a new solve."""
import argparse
import csv
import hashlib
import json
import math
import random
from decimal import Decimal as D
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
ROCKS = [f"S{i}" for i in range(1, 10)]
GRIDS, METHODS = (24, 32, 96), ("fixed10", "b1", "deferred", "adjoint")
OUTLETS, BOUNDS = ("lower", "upper"), ("b1", "babs", "b2")
PAIRS = ("deferred/b1", "b1/fixed10", "deferred/fixed10", "adjoint/fixed10",
         "b1/adjoint", "deferred/adjoint")
TARGET, RTOL, SEED = 2.5e-6, 1.e-10, 7062027


def require(ok, context):
    if not ok:
        raise ValueError(f"Audit failed: {context}")


def near(value, expected):
    return math.isclose(float(value), float(expected), rel_tol=2.e-12)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def index(path, *fields):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    result = {tuple(r[k] for k in fields): r for r in rows}
    require(len(result) == len(rows), f"duplicate key in {path.name}")
    return result


def schedule():
    rank = ROCKS.copy()
    random.Random(SEED).shuffle(rank)
    for rep in range(1, 4):
        cases = [(n, s) for n in GRIDS for s in ROCKS]
        random.Random(SEED+rep).shuffle(cases)
        for n, s in cases:
            order = [METHODS[(rank.index(s)+rep-1+i) % 4] for i in (0, 1, 3, 2)]
            yield dict(n=n, specimen=s, repeat=rep, id=f"{s}_N{n}_R{rep}",
                       methods=order if n == 96 else ["b1"])


def fixed_gate(checks, k, name):
    steps = [c["step"] for c in checks]
    require(steps == sorted(set(steps)) and steps[-1] == k and steps[0] > 0
            and set(range(5, k+1, 5)) <= set(steps), name+" threshold schedule")
    for c in checks:
        v = c["relative_residual"]
        require(0 <= v < math.inf and (v <= RTOL) == (c["step"] == k), name+" fixed gate")


def signed(c, errors, name):
    p, q, s, t, e = (c[key] for key in ("P", "Q", "S", "T", "epsilon_z"))
    extra = t + e*(s+t)
    require(min(p, q, s, t, e) >= 0 and near(s, p+q) and near(c["extra"], extra), name)
    for j in OUTLETS:
        v = (c["b1"] if "b1" in c else c["upper_bounds"])[j]
        require(near(v, max(p, q)+extra+errors[j]), name+" signed bound")
        if "babs" in c:
            require(near(c["babs"][j], s+extra+errors[j]) and c["b2"][j] > 0, name+" unsigned")


def stop(r, name):
    m, k, checks = r["method"], r["iterations"], r["checkpoints"]
    require(1 <= k <= 250 and [c["accepted"] for c in checks] == [False]*(len(checks)-1)+[True],
            name+" acceptance")
    if m in ("fixed10", "deferred"):
        trigger = r["trigger_step"]
        fixed_gate([c for c in checks if c["step"] <= trigger], trigger, name)
        if m == "fixed10":
            require(trigger == k and not r["upper_bounds"] and checks[-1]["step"] == k, name)
            return
        checks = [c for c in checks if c["step"] >= trigger]
    else:
        trigger = 1
    require([c["step"] for c in checks] == list(range(trigger, k+1))
            and r["upper_bounds"] == checks[-1]["upper_bounds"], name+" continuity")
    for c in checks:
        b = c["upper_bounds"]
        require(set(b) == set(OUTLETS) and all(0 < v < math.inf for v in b.values())
                and c["accepted"] == (max(b.values()) <= TARGET), name+" joint gate")
        if m != "adjoint":
            signed(c, c["delivery_roundoff"], name)
        else:
            for j in OUTLETS:
                price = sum(abs(v) for v in c["projection_terms"][j].values())
                require(near(b[j], price+c["delivery_roundoff"][j]), name+" projection")
    if m == "adjoint":
        for j in OUTLETS:
            d = r["adjoint"][j]
            require(d["status"] == "accepted" and 1 <= d["iterations"] <= 250
                    and 0 < d["defect_upper"] < math.inf, name+" dual")
            fixed_gate(d["checkpoints"], d["iterations"], name)


def score(row, flux, ref, name):
    for j in OUTLETS:
        f, a = flux[j], ref["flux"][j]
        centre = abs(D.from_float(row["delivered"][j]) - D.from_float(a["J_ref"]))
        delta = D.from_float(a["delta"])
        require(0 <= a["delta"] <= f["uncertainty"] <= .05*TARGET
                and 0 <= D.from_float(f["lower"]) <= max(D(0), centre-delta)
                and D.from_float(f["upper"]) >= centre+delta
                and near(f["lower"], max(0., float(centre)-f["uncertainty"]))
                and near(f["upper"], float(centre)+f["uncertainty"])
                and near(f.get("nominal", float(centre)), centre), name+" reference interval "+j)


def audit(campaign, results):
    reg, done = (load(campaign/f"{key}.json") for key in ("registration", "complete"))
    rid = digest(campaign/"registration.json")
    seal = load(campaign/"replayed.json")
    require(seal["registration"] == rid and seal["matched_first_repeat"] == 54
            and len(seal["sha256"]) == 27, "replay inventory")
    require(reg["schedule"] == list(schedule()) and reg["seed"] == SEED and reg["target"] == TARGET
            and reg["rtol"] == RTOL and reg["maxiter"] == 250 and done["registration"] == rid
            and all(reg[k+"_sha256"] == fingerprint(reg[k]) for k in ("schedule", "environment"))
            and reg["prepared_sha256"] == digest(campaign/"prepared.json")
            and reg["reference_inputs"] == load(campaign/"prepared.json")["reference_inputs"]
            and all(digest(ROOT/p) == h for p, h in reg["code"].items()), "registration")
    require(reg["environment"]["pools"] and all(p["threads"] == 1 for p in reg["environment"]["pools"])
            and reg["limits"] == dict(worker_seconds=300, total_worker_seconds=2700, rss_bytes=10*2**30,
                                      threads=1), "limits")
    attempts = index(results/"attempts.csv", "n", "specimen", "repeat", "method")
    pairs = index(results/"paired.csv", "specimen", "numerator", "denominator")
    passages = index(results/"passages.csv", "n", "specimen")
    traces = index(results/"trajectories.csv", "n", "specimen", "step")
    summary = load(results/"summary.json")
    require(summary["registration_sha256"] == rid and summary["source_commit"] == reg["source_commit"]
            and summary["csv_sha256"] == {p.name:digest(p) for p in results.glob("*.csv")}, "export binding")
    raw, refs, lags, contrasts = {}, {}, {}, {}
    charged = 0.
    for g in reg["schedule"]:
        n, s, rep, group = (g[k] for k in ("n", "specimen", "repeat", "id"))
        monitor = campaign/"monitor"/(group+".json")
        w = load(monitor)
        require(done["monitors"][group] == digest(monitor) and w["group"] == group
                and w["registration"] == rid and w["status"] == "OK" and w["peak_rss_bytes"] < 10*2**30
                and 0 < w["wall_seconds"] <= 300 and set(w["raw_sha256"]) == set(g["methods"]), group)
        charged += w["wall_seconds"]
        key = f"3d_{s}_N{n}"
        ids = reg["reference_inputs"][key]
        if rep == 1:
            receipt = ROOT/"data"/"references"/(key+".json")
            refs[n, s] = load(receipt)
            require(digest(receipt) == ids["receipt_sha256"]
                    and refs[n, s]["system_sha256"] == ids["system_sha256"], key)
        spent = 0.
        for pos, m in enumerate(g["methods"], 1):
            name = f"{group}_{m}.json"
            file = campaign/"raw"/name
            first, r = load(campaign/"started"/name), load(file)
            require(digest(file) == w["raw_sha256"][m] and all(r[k] == v for k, v in first.items())
                    and all(r[k] == v for k, v in ids.items()) and r["case_sha256"] == fingerprint(g)
                    and r["registration"] == rid and r["group"] == group and r["method"] == m
                    and r["position"] == pos and r["source_commit"] == reg["source_commit"]
                    and r["environment_sha256"] == reg["environment_sha256"]
                    and r["pools"] == reg["environment"]["pools"] and r["status"] == "accepted", name)
            stop(r, name)
            parts = [r[k+"_seconds"] for k in ("assembly","setup","primal","monitor","delivery","adjoint")]
            require(min(parts) >= 0 and sum(parts) <= r["seconds"] + 1.e-9
                    and 0 < r["seconds"] == r["total_seconds"] <= r["attempt_seconds"]
                    and near(r["adjoint_seconds"], sum(d["seconds"] for d in r["adjoint"].values()))
                    and (r["adjoint_seconds"] > 0) == (m == "adjoint"), name+" clocks")
            spent += r["attempt_seconds"]
            a, f = attempts.pop((str(n), s, str(rep), m)), r["score"]
            score(r, f["flux"], refs[n, s], name)
            require(0 <= f["energy_upper"] <= .001 and 0 <= f["energy_reference"] <= 5.e-5
                    and all(f["flux"][j]["lower"] <= r["upper_bounds"].get(j, TARGET)
                            and f["flux"][j]["upper"] <= TARGET for j in OUTLETS)
                    and a["verdict"] == "qualified" and float(a["seconds"]) == r["seconds"]
                    and all(float(a[k]) == v for k,v in r.items() if k.endswith("_seconds") and k in a)
                    and int(a["iterations"]) == r["iterations"], name+" score or export")
            raw[n, s, rep, m] = r
        require(spent <= w["wall_seconds"], group+" worker clock")
        if rep == 1:
            path = campaign/"replay"/(group+".json")
            replay = load(path)
            require(replay["registration"] == rid and replay["group"] == group
                    and digest(path) == seal["sha256"][path.name]
                    and all(replay[k] == v for k,v in ids.items()), group+" replay")
            rows = replay["rows"]
            for m in g["methods"]:
                x = raw[n, s, 1, m]
                y = rows[x["iterations"]-1]
                require(y["solution_sha256"] == x["x_sha256"] and y["delivered"] == x["delivered"]
                        and (m not in ("b1","deferred") or y["b1"] == x["upper_bounds"]), group+" replay "+m)
            lags[group] = passages_check(n, s, rows, refs[n, s], passages, traces, raw[n, s, 1, "b1"])
    require(len(done["monitors"]) == summary["workers"] == 81 and near(done["charged_seconds"], charged)
            and charged <= 2700 and len(raw) == summary["slots"] == summary["qualification"]["qualified"] == 162
            and not (attempts or traces or passages), "enrolment, export or budget")
    extra = []
    for rock in ROCKS:
        for rep in (1, 2, 3):
            x = raw[96, rock, rep, "deferred"]
            require(x["trigger_step"] == raw[96, rock, rep, "fixed10"]["iterations"], rock+" trigger")
            extra.append(x["iterations"]-x["trigger_step"])
    require(summary["deferred"]["passed_immediately"] == extra.count(0), "deferred trigger count")
    for pair in PAIRS:
        a, b = pair.split("/")
        ratios = []
        for rock in ROCKS:
            times = {m: median(D.from_float(raw[96, rock, r, m]["seconds"]) for r in (1,2,3)) for m in (a,b)}
            ratios.append(times[a]/times[b])
            record = pairs.pop((rock,a,b))
            require(near(record["ratio"], ratios[-1]) and near(record["numerator_seconds"], times[a])
                    and near(record["denominator_seconds"], times[b]), rock+" "+pair)
        contrasts[pair] = dict(median=float(median(ratios)), minimum=float(min(ratios)),
                               maximum=float(max(ratios)), below_one=sum(x < 1 for x in ratios), n=len(ratios))
        require(all(near(summary["contrasts"][pair][k], v) for k,v in contrasts[pair].items()), pair)
    require(not pairs, "unexpected pairs")
    return dict(status="PASS", registration=rid, slots=len(raw), qualified=len(raw), workers=81,
                charged_seconds=charged, contrasts=contrasts, first_trigger_success=extra.count(0),
                additional_steps=extra, lags=lags)


def passages_check(n, s, rows, ref, passages, traces, timed):
    name = f"{s}_N{n}"
    data = passages.pop((str(n), s))
    first = {}
    for k, r in enumerate(rows, 1):
        require(r["step"] == k <= 250, name+" replay order")
        signed(r, r["delivery_roundoff"], name)
        score(r, r["flux"], ref, name)
        flat = traces.pop((str(n), s, str(k)))
        values = {b:max(r[b].values()) for b in BOUNDS}
        for col, field in (("error_lo","lower"), ("error_hi","upper"), ("error_nominal","nominal")):
            values[col] = max(v[field] for v in r["flux"].values())
        require(float(flat["target"]) == TARGET and all(near(flat[key], v) for key,v in values.items())
                and all(r["flux"][j]["lower"] <= r[b][j] for b in BOUNDS for j in OUTLETS), name+" trace")
        for b in (*BOUNDS, "confirmed"):
            if values["error_hi" if b == "confirmed" else b] <= TARGET:
                first.setdefault(b, k)
    require(all(b in first for b in BOUNDS) and first["b1"] == timed["iterations"]
            and all(data[key] == str(first.get(key, "")) for key in (*BOUNDS, "confirmed")), name+" first pass")
    row = rows[first["b1"]-1]
    b1, unsigned, b2 = [max(row[key].values()) for key in BOUNDS]
    require(near(data["norm_gain"], b2/unsigned) and near(data["sign_gain"], unsigned/b1)
            and near(data["total_gain"], b2/b1), name+" same-step gains")
    gaps = {b:first[b]-first["confirmed"] if "confirmed" in first else None for b in BOUNDS}
    require(all(data[b+"_lag"] == ("" if lag is None else str(lag)) for b,lag in gaps.items()), name+" lags")
    return gaps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--campaign", "--results", "--out"):
        parser.add_argument(flag, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.campaign, args.results)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(result["status"], result["qualified"], "qualified attempts,", len(result["lags"]), "replay cases")
