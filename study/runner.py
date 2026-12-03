"""Freeze, execute and replay the cold residual-only certificate experiment."""
import argparse
from collections import Counter, defaultdict
from contextlib import suppress
import hashlib
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
import time
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from study import support
from study.provenance import DATA, validate_registration_sources
from study.support import save_csv, scheduler_lock, utc

GRIDS = (8, 12, 16, 24, 32, 40, 48, 96)
ROCKS = tuple(f"S{i}" for i in range(1, 10))
TARGET = 2.5e-6
SEED = 7062027
THREAD_VARS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
               "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def schedule():
    cases = [(n, s) for n in GRIDS for s in ROCKS]
    sequence = cases.copy()
    random.Random(SEED).shuffle(sequence)
    first = {case: i % 2 for i, case in enumerate(sequence)}
    rows = []
    for repeat in (1, 2, 3):
        order = cases.copy()
        random.Random(SEED + repeat).shuffle(order)
        for n, s in order:
            pair = ["pcg", "fixed10" if n == 96 else "direct"]
            if (first[n, s] + repeat - 1) % 2:
                pair.reverse()
            rows.append(dict(n=n, specimen=s, repeat=repeat, id=f"{s}_N{n}_R{repeat}", methods=pair))
    return rows


def code_hashes():
    files = [HERE / name for name in ("PROTOCOL.md", "runner.py", "support.py", "provenance.py",
                                      "reference.py", "numerics.py")]
    files += [ROOT / "solver" / name for name in ("certificate.py", "direct.py", "fixed.py",
              "fv.py", "inputs.py", "policies.py", "reference.py", "sources.json", "monitor.py")]
    return {path.relative_to(ROOT).as_posix(): support.sha(path) for path in files}


def prepare(sources, refs):
    """Validate or generate independent references before freezing the measurement."""
    import pyamg
    from threadpoolctl import threadpool_limits
    from study.reference import reference_files, field_from_archive
    from solver.fv import assemble
    with threadpool_limits(limits=1):
        for n in GRIDS:
            for s in ROCKS:
                group = dict(n=n, specimen=s)
                field = field_from_archive(sources / (s + ".7z"), n)
                _, _, ids = reference_files(refs, {}, group, field)
                if ids["system_sha256"] != assemble(field).signature():
                    raise ValueError(f"Reference operator differs on {s} at {n}")
            print(f"Verified reference inputs for nine {n}^3 cases", flush=True)


def freeze(out, refs, commit):
    inputs = {}
    for n in GRIDS:
        for s in ROCKS:
            key = f"3d_{s}_N{n}"
            receipt = refs / (key + ".json")
            ref = support.read(receipt)
            vector = support.sha(refs / (key + ".npy"))
            if vector != ref["vector_sha256"]:
                raise ValueError("Mismatched independent reference " + key)
            inputs[key] = dict(receipt_sha256=support.sha(receipt), vector_sha256=vector,
                               field_sha256=ref["field_sha256"], system_sha256=ref["system_sha256"])
    reg = dict(schedule=schedule(), frozen_utc=utc(), source_commit=commit, code=code_hashes(),
               environment=support.environment(), reference_inputs=inputs, target=TARGET,
               limits=dict(threads=1, worker_seconds=300, total_worker_seconds=2700, rss_bytes=10*2**30))
    support.write_new(out / "registration.json", reg)
    print("Registration", support.sha(out / "registration.json"), flush=True)


def worker(out, sources, refs, group, reg, rid):
    import pyamg
    from threadpoolctl import threadpool_limits
    from study.reference import reference_files, field_from_archive, offline_score
    from study.numerics import cold
    from solver.fv import array_hash
    with threadpool_limits(limits=1):
        pools = support.pool_record()
        if any(p["threads"] != 1 for p in pools if p["api"] in ("mkl", "openblas")):
            raise RuntimeError("A native pool failed to take the one-thread limit")
        field = field_from_archive(sources / (group["specimen"] + ".7z"), group["n"])
        xref, ref, ids = reference_files(refs, reg["reference_inputs"], group, field)
        common = dict(group=group["id"], registration=rid, pools=pools, **ids)
        for method in group["methods"]:
            name = group["id"] + "_" + method + ".json"
            row = dict(method=method, **common)
            support.write_new(out / "started" / name, dict(**row, started_utc=utc()))
            start = time.perf_counter()
            try:
                system, x, result = cold(field, method, TARGET)
                row.update(result)
                if system.signature() != ids["system_sha256"]:
                    raise ValueError("Timed matrix differs from independent reference")
                if x is not None:
                    row["x_sha256"] = array_hash(x)
                    if set(row["delivered"]) == {"lower", "upper"}:
                        tick = time.perf_counter()
                        row["score"] = offline_score(system, x, row["delivered"], xref, ref)
                        row["offline_seconds"] = time.perf_counter() - tick
                del system, x
            except (MemoryError, ValueError, RuntimeError, ArithmeticError) as error:
                row.update(status="error", error=type(error).__name__, detail=str(error))
            row["attempt_seconds"] = time.perf_counter() - start
            support.write_new(out / "raw" / name, row)


def supervise(out, sources, refs, group, rid, limits, remaining):
    import psutil
    from solver.monitor import _stop
    base = out / "monitor" / group["id"]
    end, start, pidfile = [base.with_suffix(s) for s in (".json", ".start.json", ".pid.json")]
    if end.exists():
        row = support.read(end)
        if row["registration"] != rid:
            raise ValueError("Mixed worker registrations")
        return row["wall_seconds"]
    cap = min(remaining, limits["worker_seconds"])
    if start.exists():
        if pidfile.exists():
            pid = support.read(pidfile)
            with suppress(psutil.NoSuchProcess):
                if psutil.Process(pid["pid"]).create_time() == pid["created"]:
                    raise RuntimeError("An earlier worker is active on this matched pair")
        elapsed, status, peak = support.read(start)["limit"], "interrupted", None
    elif cap <= 0:
        elapsed, status, peak = 0., "budget_censored", None
    else:
        support.write_new(start, dict(utc=utc(), limit=cap, registration=rid))
        env = dict(os.environ, **{name: "1" for name in THREAD_VARS})
        env.update(MKL_DYNAMIC="FALSE", OMP_DYNAMIC="FALSE", PYTHONDONTWRITEBYTECODE="1")
        env.pop("MKL_THREADING_LAYER", None)
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "worker", "--output", str(out),
               "--sources", str(sources), "--references", str(refs), "--group", group["id"]]
        tick = time.perf_counter()
        proc = psutil.Popen(cmd, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        children = set()
        peak, status = 0, "OK"
        try:
            support.write_new(pidfile, dict(pid=proc.pid, created=proc.create_time()))
            while proc.poll() is None:
                with suppress(psutil.NoSuchProcess):
                    children.update(proc.children(recursive=True))
                rss = 0
                for child in (proc, *children):
                    with suppress(psutil.NoSuchProcess):
                        rss += child.memory_info().rss
                peak = max(peak, rss)
                if peak >= limits["rss_bytes"] or time.perf_counter() - tick >= cap:
                    status = "rss_limit" if peak >= limits["rss_bytes"] else "time_limit"
                    break
                time.sleep(.025)
            if status == "OK" and proc.poll() != 0:
                status = "worker_error"
        finally:
            if proc.poll() is None:
                _stop(proc, children)
        elapsed = time.perf_counter() - tick
    support.write_new(end, dict(group=group["id"], registration=rid, status=status,
                                  peak_rss_bytes=peak, wall_seconds=elapsed, ended_utc=utc()))
    return elapsed


def run(out, sources, refs):
    reg = support.read(out / "registration.json")
    rid = support.sha(out / "registration.json")
    if reg["code"] != code_hashes() or reg["environment"] != support.environment() or reg["schedule"] != schedule():
        raise ValueError("Frozen code, environment or schedule changed")
    with scheduler_lock(out):
        charged = 0.
        for i, group in enumerate(reg["schedule"], 1):
            charged += supervise(out, sources, refs, group, rid, reg["limits"],
                                 reg["limits"]["total_worker_seconds"] - charged)
            if i % 10 == 0 or i == len(reg["schedule"]):
                print(f"{i}/{len(reg['schedule'])} paired workers, {charged:.1f}s charged", flush=True)


def verdict(row):
    if row["status"] != "accepted":
        return row["status"]
    score = row.get("score")
    if score is None:
        return "unresolved_reference"
    outlets = {"lower", "upper"}
    if set(score["flux"]) != outlets or set(row["delivered"]) != outlets:
        raise ValueError("Outlet identity mismatch")
    checks = row["checkpoints"]
    if not checks or [c["accepted"] for c in checks] != [False]*(len(checks)-1) + [True]:
        raise ValueError("A completed method stopped after an invalid checkpoint")
    if row["iterations"] != checks[-1]["step"]:
        raise ValueError("Stopping iteration differs from accepted checkpoint")
    if row["method"] == "fixed10":
        if checks[-1]["relative_residual"] > 1e-10:
            raise ValueError("Failed fixed tolerance")
    else:
        bounds = row["upper_bounds"]
        if set(bounds) != outlets or bounds != checks[-1]["upper_bounds"]:
            raise ValueError("Missing or mismatched certificate")
        if any(not math.isfinite(v) or v < 0 or v > TARGET for v in bounds.values()):
            raise ValueError("Certificate outside registered accuracy budget")
        if any(score["flux"][k]["lower"] > bounds[k] for k in outlets):
            raise ValueError("Independent evidence contradicts online certificate")
    if score["energy_reference"] > .00005 or any(x["uncertainty"] > .05*TARGET for x in score["flux"].values()):
        return "unresolved_reference"
    if score["energy_upper"] > .001:
        return "energy_unqualified"
    return "qualified" if all(x["upper"] <= TARGET for x in score["flux"].values()) else "unresolved_flux"


def analyze(reg, rid, rows, workers, dest):
    validate_registration_sources(reg, rid, code_hashes())
    if reg["schedule"] != schedule() or reg["target"] != TARGET:
        raise ValueError("Evidence disagrees with registered study")
    if [g["id"] for g in reg["schedule"]] != [w["group"] for w in workers] or any(w["registration"] != rid for w in workers):
        raise ValueError("Incomplete worker inventory")
    if [(g["id"], m) for g in reg["schedule"] for m in g["methods"]] != [(r["group"], r["method"]) for r in rows]:
        raise ValueError("Incomplete enrolled method inventory")
    slots, checks, cases, grids = [], [], [], []
    grouped = defaultdict(list)
    for g, w in zip(reg["schedule"], workers, strict=True):
        for method in g["methods"]:
            r = rows[len(slots)]
            if r["registration"] != rid or r["monitor_status"] != w["status"]:
                raise ValueError("Unmatched method and worker")
            if r.get("score") and any(r.get(k) != v for k, v in reg["reference_inputs"][f"3d_{g['specimen']}_N{g['n']}"].items()):
                raise ValueError("Unmatched solution operator or independent reference")
            result = verdict(r)
            if result == "qualified" and not (math.isfinite(r["seconds"]) and r["seconds"] > 0):
                raise ValueError("Qualified solution lacks cold time")
            idx = dict(n=g["n"], specimen=g["specimen"], repeat=g["repeat"], method=method)
            slot = dict(**idx, status=r["status"], verdict=result, monitor_status=w["status"],
                        seconds=r.get("seconds"), iterations=r.get("iterations"),
                        setup_seconds=r.get("setup_seconds"), primal_seconds=r.get("primal_seconds"),
                        monitor_seconds=r.get("monitor_seconds"), attempt_seconds=r.get("attempt_seconds"))
            grouped[g["n"], g["specimen"], method].append(slot)
            slots.append(slot)
            for c in r.get("checkpoints", []):
                b = c.get("upper_bounds", {})
                checks.append(dict(**idx, step=c["step"], accepted=c["accepted"],
                                   relative_residual=c.get("relative_residual"), residual_upper=c.get("residual_upper"),
                                   lower_bound=b.get("lower"), upper_bound=b.get("upper"), target=TARGET))
    for n in GRIDS:
        comparator = "fixed10" if n == 96 else "direct"
        block = []
        for s in ROCKS:
            p, d = [sorted(grouped[n,s,m], key=lambda z:z["repeat"]) for m in ("pcg",comparator)]
            ok = len(p) == len(d) == 3 and all(r["verdict"]=="qualified" for r in (*p,*d))
            a, b = [median(r["seconds"] for r in group) if ok else None for group in (p,d)]
            steps = lambda records: "|".join(str(r["iterations"]) if r["iterations"] is not None else "" for r in records)
            block.append(dict(n=n, specimen=s, comparator=comparator, complete=ok,
                              pcg_seconds=a, comparator_seconds=b, ratio=a/b if ok else None,
                              pcg_steps=steps(p), comparator_steps=steps(d)))
        eligible = [r for r in block if r["complete"]]
        ratios = [r["ratio"] for r in eligible]
        counts = lambda method: dict(sorted(Counter(row["iterations"] for row in slots
                          if row["n"]==n and row["method"]==method and row["verdict"]=="qualified"
                          and row["iterations"] is not None).items()))
        grids.append(dict(n=n, comparator=comparator, pairs=len(eligible), enrolled=len(ROCKS),
                          median_ratio=median(ratios) if ratios else None, min_ratio=min(ratios,default=None),
                          max_ratio=max(ratios,default=None), below_one=sum(r<1 for r in ratios),
                          pcg_seconds=median(r["pcg_seconds"] for r in eligible) if eligible else None,
                          comparator_seconds=median(r["comparator_seconds"] for r in eligible) if eligible else None,
                          pcg_step_counts=counts("pcg"), comparator_step_counts=counts(comparator)))
        cases.extend(block)
    brackets = []
    for a,b in zip(grids[:-2], grids[1:-1]):
        if a["pairs"] == b["pairs"] == len(ROCKS) and (a["median_ratio"]-1)*(b["median_ratio"]-1) < 0:
            low, high = a["n"], b["n"]
            crossed = sum((x["ratio"]-1)*(y["ratio"]-1) < 0 for x,y in zip(
                [v for v in cases if v["n"]==low], [v for v in cases if v["n"]==high], strict=True))
            brackets.append(dict(low=low, high=high, specimens_crossing=crossed))
    result = dict(registration_sha256=rid, slots=len(slots), workers=len(workers),
                  worker_status=dict(Counter(w["status"] for w in workers)),
                  qualification=dict(Counter(s["verdict"] for s in slots)),
                  worker_wall_seconds=sum(w["wall_seconds"] for w in workers), grids=grids, brackets=brackets)
    dest.mkdir(parents=True,exist_ok=True)
    save_csv(dest/"attempts.csv", slots)
    save_csv(dest/"cases.csv", cases)
    if checks:
        save_csv(dest/"checkpoints.csv", checks)
    (dest/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    return result


def replay(bundle, dest):
    with ZipFile(bundle) as archive:
        names = sorted(archive.namelist())
        if names != ["SHA256.json", "attempts.jsonl", "registration.json", "workers.jsonl"]:
            raise ValueError("Unexpected residual evidence archive members")
        manifest = json.loads(archive.read(names[0]))
        payloads = {name:archive.read(name) for name in names[1:]}
    if manifest != {k:hashlib.sha256(v).hexdigest() for k,v in payloads.items()}:
        raise ValueError("Evidence member hash mismatch")
    return analyze(json.loads(payloads["registration.json"]), manifest["registration.json"],
                   [json.loads(x) for x in payloads["attempts.jsonl"].splitlines()],
                   [json.loads(x) for x in payloads["workers.jsonl"].splitlines()], Path(dest))


def export(out, bundle):
    regfile = out/"registration.json"
    reg, rid = support.read(regfile), support.sha(regfile)
    rows, workers = [], []
    for g in reg["schedule"]:
        w = support.read(out/"monitor"/(g["id"]+".json"))
        workers.append(w)
        for method in g["methods"]:
            name = g["id"] + "_" + method + ".json"
            path = out/"raw"/name
            if path.exists():
                row = support.read(path)
            elif w["status"] == "OK":
                raise ValueError("Completed worker lost a result: " + name)
            else:
                status = w["status"] if (out/"started"/name).exists() else "unstarted_" + w["status"]
                row = dict(method=method, group=g["id"], registration=rid, status=status)
            rows.append(dict(**row,monitor_status=w["status"]))
    analyze(reg, rid, rows, workers, out/"analysis")
    def lines(records):
        return b"".join((json.dumps(v,separators=(",",":"),allow_nan=False)+"\n").encode() for v in records)
    files = {"attempts.jsonl":lines(rows), "workers.jsonl":lines(workers), "registration.json":regfile.read_bytes()}
    files["SHA256.json"] = json.dumps({k:hashlib.sha256(v).hexdigest() for k,v in files.items()},sort_keys=True).encode()
    bundle.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(bundle,"x") as z:
        for name, data in files.items():
            info = ZipInfo(name,(2026,12,3,0,0,0))
            info.compress_type = ZIP_DEFLATED
            z.writestr(info,data)
    return replay(bundle,out/"analysis")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","freeze","run","worker","export","replay"))
    p.add_argument("--output",type=Path,default=Path("results"))
    p.add_argument("--bundle",type=Path,default=None)
    p.add_argument("--sources",type=Path)
    p.add_argument("--references",type=Path)
    p.add_argument("--group")
    p.add_argument("--commit",help="public source revision for the scheduled kernels and procedure")
    a = p.parse_args()
    out = a.output.resolve()
    refs = (a.references or out/"references").resolve()
    if a.action in ("run","worker","prepare") and not a.sources:
        p.error("--sources must name the directory of nine sandstone archives")
    if a.action == "prepare":
        prepare(a.sources.resolve(),refs)
    elif a.action == "freeze":
        commit = a.commit or subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
        freeze(out,refs,commit)
    elif a.action=="run":
        run(out,a.sources.resolve(),refs)
    elif a.action=="worker":
        reg = support.read(out/"registration.json")
        group = next(g for g in reg["schedule"] if g["id"]==a.group)
        worker(out,a.sources.resolve(),refs,group,reg,support.sha(out/"registration.json"))
    elif a.action=="export":
        export(out, a.bundle or out / "measurements.zip")
    else:
        replay(a.bundle or DATA / "measurements.zip", out)


if __name__=="__main__":
    main()
