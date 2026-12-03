"""Freeze, run and replay the matched two-outlet certificate comparison."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, suppress
import csv
from datetime import datetime, timezone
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
PUBLIC = ROOT / "github-release-outlet-flux" if (ROOT / "github-release-outlet-flux/solver").exists() else ROOT
sys.path.insert(0, str(PUBLIC))
from round5 import crossover


TARGET = 2.5e-6
GRIDS = (16, 24, 32, 40)
ROCKS = tuple(f"S{i}" for i in range(1, 10))
METHODS = ("pcg", "direct")
SEED = 6142027
PROTOCOL_COMMIT = "bd83fa3347e667d328dd75883788a4e629362b53"


def utc():
    return datetime.now(timezone.utc).isoformat()


def schedule():
    cases = [(s, n) for n in GRIDS for s in ROCKS]
    first_order = cases.copy()
    random.Random(SEED).shuffle(first_order)
    first = {case: i % 2 for i, case in enumerate(first_order)}
    rows = []
    for repeat in (1, 2, 3):
        order = cases.copy()
        random.Random(SEED + repeat).shuffle(order)
        for s, n in order:
            methods = METHODS if (first[s, n] + repeat - 1) % 2 == 0 else METHODS[::-1]
            rows.append(dict(id=f"{s}_N{n}_R{repeat}", specimen=s, n=n, repeat=repeat, methods=list(methods)))
    return rows


def code_hashes():
    files = {f"round6/{f}": HERE / f for f in ("equal_assurance.py", "EQUAL_ASSURANCE.md")}
    for name in ("crossover.py", "crossover_numerics.py"):
        files["round5/" + name] = PUBLIC / "round5" / name
    for name in (*crossover.KERNEL_FILES, "monitor.py", "inputs.py"):
        files["solver/" + name] = PUBLIC / "solver" / name
    return {name: crossover.sha(path) for name, path in files.items()}


def freeze(out, references):
    inputs = {}
    if references:
        for n in GRIDS:
            for s in ROCKS:
                key = f"3d_{s}_N{n}"
                path = references / (key + ".json")
                record = crossover.read(path)
                vector = crossover.sha(references / (key + ".npy"))
                if record["vector_sha256"] != vector:
                    raise ValueError("Unmatched independent reference for " + key)
                inputs[key] = dict(receipt_sha256=crossover.sha(path), vector_sha256=vector,
                                   field_sha256=record["field_sha256"], system_sha256=record["system_sha256"])
    reg = dict(schedule=schedule(), frozen_utc=utc(), code=code_hashes(), environment=crossover.environment(),
               reference_inputs=inputs, target=TARGET, published_design_commit=PROTOCOL_COMMIT,
               limits=dict(threads=1, worker_seconds=300, total_worker_seconds=2700, rss_bytes=10 * 2**30))
    crossover.write_new(out / "registration.json", reg)
    print("registration", crossover.sha(out / "registration.json"), flush=True)


def reference_files(where, pinned, group, field):
    import numpy as np
    from round5 import crossover_numerics as numerics
    from solver.fv import array_hash
    key = '3d_{specimen}_N{n}'.format(**group)
    base = where / key
    receipt_file, vector_file = base.with_suffix(".json"), base.with_suffix(".npy")
    if not receipt_file.exists() and not pinned:
        where.mkdir(parents=True, exist_ok=True)
        system = numerics.assemble(field)
        vector, reference = numerics.make_reference(system)
        with vector_file.open("xb") as stream:
            np.save(stream, vector, allow_pickle=False)
        reference.update(vector_sha256=crossover.sha(vector_file), field_sha256=array_hash(field))
        crossover.write_new(receipt_file, reference)
    ref = crossover.read(receipt_file)
    refs = dict(receipt_sha256=crossover.sha(receipt_file), vector_sha256=crossover.sha(vector_file),
                field_sha256=ref["field_sha256"], system_sha256=ref["system_sha256"])
    if (ref["vector_sha256"] != refs["vector_sha256"] or refs["field_sha256"] != array_hash(field)
            or (pinned and pinned[key] != refs)):
        raise ValueError("Reference identity failed for " + key)
    return np.load(vector_file, mmap_mode="r", allow_pickle=False), ref, refs


def direct_cold(field, preserve):
    import numpy as np
    from solver import policies
    from solver.certificate import dot_with_error
    from solver.direct import SparseCholesky
    from solver.fv import assemble

    class GeometricFactor(SparseCholesky):
        def __init__(self, system):
            self.factor, _ = policies.geometric_factor(system.A, system.n)

    start = time.perf_counter()
    system = assemble(field)
    assembled = time.perf_counter()
    factor = GeometricFactor(system)
    factored = time.perf_counter()
    x = factor.solve(system.b)
    solved = time.perf_counter()
    rho = float(np.linalg.norm(system.b - system.A @ x) / np.linalg.norm(system.b))
    delivered = {}
    for outlet, c in system.goals.items():
        support = np.flatnonzero(c)
        delivered[outlet] = dot_with_error(c[support], x[support])[0]
    delivered_at = time.perf_counter()
    primary = dict(primary_seconds=delivered_at-start, assembly_seconds=assembled-start,
                   setup_seconds=factored-assembled, primal_seconds=solved-factored,
                   delivery_check_seconds=delivered_at-solved, residual=rho, delivered=delivered)
    preserve(primary)
    start_reuse = time.perf_counter()
    try:
        result = policies.direct_check(system, factor, x)
        elapsed = time.perf_counter() - start_reuse
        return system, x, dict(**primary, status="accepted" if result["accepted"] and rho <= 1e-8 else "gate_failure",
                               seconds=primary["primary_seconds"] + elapsed, addon_seconds=elapsed,
                               adjoint_seconds=result["adjoint_seconds"], bounds=result["bounds"])
    except (ArithmeticError, ValueError, RuntimeError, MemoryError) as error:
        elapsed = time.perf_counter() - start_reuse
        return system, x, dict(**primary, seconds=None, addon_seconds=elapsed,
                               status="addon_error", error=type(error).__name__)


def worker(out, sources, references, reg, group):
    import numpy as np
    import pyamg  # Load the solver and native libraries before observing thread limits.
    from threadpoolctl import threadpool_limits
    from round5 import crossover_numerics as numerics
    from solver import fv
    rid = crossover.sha(out / "registration.json")
    with threadpool_limits(limits=1):
        pools = crossover.pool_record()
        if any(p["threads"] != 1 for p in pools if p["api"] in ("mkl", "openblas")):
            raise ValueError("Native pool did not take single-thread setting")
        field = numerics.field_from_archive(sources / (group["specimen"] + ".7z"), 3, group["n"])
        xref, ref, ids = reference_files(references or out / "references", reg["reference_inputs"], group, field)
        common = dict(group=group["id"], registration=rid, pools=pools, **ids)
        for method in group["methods"]:
            path = out / "raw" / (group["id"] + "_" + method + ".json")
            crossover.write_new(out/"started"/path.name, dict(method=method, started_utc=utc(), **common))
            row = dict(method=method, **common)
            started = time.perf_counter()
            try:
                if method == "direct":
                    def preserve(primary):
                        crossover.write_new(out / "primary" / path.name, dict(**common, **primary))
                    system, x, data = direct_cold(field, preserve)
                else:
                    system, x, data = numerics.cold(field, TARGET)
                row.update(data)
                if system.signature() != ids["system_sha256"]:
                    raise ValueError("Returned matrix differs from independent reference")
                row["x_sha256"] = fv.array_hash(x) if x is not None else None
                if x is not None and len(row["delivered"]) == 2:
                    at = time.perf_counter()
                    row["score"] = numerics.offline_score(system, x, row["delivered"], xref, ref)
                    row["offline_seconds"] = time.perf_counter() - at
                del x, system
            except (ArithmeticError, ValueError, RuntimeError, MemoryError) as error:
                row.update(status="error", error=type(error).__name__)
            row["attempt_seconds"] = time.perf_counter() - started
            crossover.write_new(path, row)


@contextmanager
def scheduler_lock(out):
    with (out / "scheduler.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def supervise(out, sources, references, group, rid, limit):
    import psutil
    from solver.monitor import _stop
    folder = out / "monitor"
    end = folder / (group["id"] + ".json")
    start = folder / (group["id"] + ".start.json")
    pidfile = folder / (group["id"] + ".pid.json")
    if end.exists():
        record = crossover.read(end)
        if record["registration"] != rid:
            raise ValueError("Mixed monitoring registrations")
        return record["wall_seconds"]
    if start.exists():
        if pidfile.exists():
            prior = crossover.read(pidfile)
            with suppress(psutil.NoSuchProcess):
                if psutil.Process(prior["pid"]).create_time() == prior["created"]:
                    raise RuntimeError("Prior matched worker still exists")
        elapsed = crossover.read(start)["limit"]
        status, peak = "interrupted", None
    elif limit <= 0:
        elapsed, status, peak = 0., "budget_censored", None
    else:
        crossover.write_new(start, dict(utc=utc(), limit=limit, registration=rid))
        env = os.environ.copy()
        for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[name] = "1"
        env.update(MKL_DYNAMIC="FALSE", OMP_DYNAMIC="FALSE", PYTHONDONTWRITEBYTECODE="1")
        env.pop("MKL_THREADING_LAYER", None)
        cmd = [sys.executable, "-B", str(HERE / "equal_assurance.py"), "worker", "--output", str(out),
               "--sources", str(sources), "--group", group["id"]]
        if references:
            cmd.extend(["--references", str(references)])
        then = time.perf_counter()
        proc = psutil.Popen(cmd, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        family = set()
        status, peak = "OK", 0
        try:
            crossover.write_new(pidfile, dict(pid=proc.pid, created=proc.create_time()))
            while proc.poll() is None:
                with suppress(psutil.NoSuchProcess):
                    family.update(proc.children(recursive=True))
                rss = 0
                for child in (proc, *family):
                    with suppress(psutil.NoSuchProcess):
                        rss += child.memory_info().rss
                peak = max(peak, rss)
                if peak >= 10 * 2**30 or time.perf_counter()-then >= limit:
                    status = "rss_limit" if peak >= 10 * 2**30 else "time_limit"
                    break
                time.sleep(.025)
            if status == "OK" and proc.poll() != 0:
                status = "worker_error"
        finally:
            if proc.poll() is None:
                _stop(proc, family)
        elapsed = time.perf_counter() - then
    crossover.write_new(end, dict(group=group["id"], registration=rid, status=status, peak_rss_bytes=peak,
                                  wall_seconds=elapsed, ended_utc=utc()))
    return elapsed


def run(out, sources, references):
    reg = crossover.read(out / "registration.json")
    rid = crossover.sha(out / "registration.json")
    if reg["code"] != code_hashes() or reg["environment"] != crossover.environment() or reg["schedule"] != schedule():
        raise ValueError("Frozen source, environment or schedule changed")
    if bool(reg["reference_inputs"]) != bool(references):
        raise ValueError("Use the frozen reference source or generate fresh references as registered")
    with scheduler_lock(out):
        charged = 0.
        for index, group in enumerate(reg["schedule"], 1):
            charged += supervise(out, sources, references, group, rid, min(300., 2700.-charged))
            if index % 10 == 0 or index == len(reg["schedule"]):
                print(f"{index}/{len(reg['schedule'])} matched workers, {charged:.1f}s charged", flush=True)


def verdict(row, certificate):
    score = row.get("score")
    if certificate and row["status"] != "accepted":
        return row["status"]
    if not certificate and (row.get("primary_seconds") is None or row.get("residual", math.inf) > 1.e-8):
        return row["status"] if row["status"] != "accepted" else "primal_failure"
    if score is None:
        return "unresolved_reference"
    outlets = {"lower", "upper"}
    if set(score["flux"]) != outlets or set(row["delivered"]) != outlets:
        raise ValueError("Outlet identity mismatch")
    if certificate:
        bounds = (row["upper_bounds"] if row["method"] == "pcg" else
                  {name: parts["upper"] for name, parts in row["bounds"].items()})
        if (set(bounds) != outlets or any(not math.isfinite(v) or v < 0 or v > TARGET for v in bounds.values())
                or any(score["flux"][name]["lower"] > bounds[name] for name in outlets)):
            raise ValueError("Online certificate contradicted by the recorded evidence")
    if score["energy_reference"] > 5.e-5 or any(item["uncertainty"] > .05*TARGET for item in score["flux"].values()):
        return "unresolved_reference"
    if score["energy_upper"] > 1.e-3:
        return "energy_unqualified"
    return "qualified" if all(item["upper"] <= TARGET for item in score["flux"].values()) else "unresolved_flux"


def save_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def analyze(reg, rid, observations, monitors, dest):
    if reg["schedule"] != schedule() or reg["code"] != code_hashes() or reg["target"] != TARGET:
        raise ValueError("Archive does not match the frozen experiment")
    if {m["group"] for m in monitors} != {g["id"] for g in reg["schedule"]} or len(monitors) != len(reg["schedule"]):
        raise ValueError("Unreconciled worker inventory")
    if any(m["registration"] != rid for m in monitors):
        raise ValueError("Wrong worker registration")
    expected = [(g["id"], m) for g in reg["schedule"] for m in g["methods"]]
    if [(r["group"], r["method"]) for r in observations] != expected:
        raise ValueError("Unreconciled or reordered enrolled calls")
    slots = []
    grouped = defaultdict(list)
    for g in reg["schedule"]:
        for method in g["methods"]:
            r = observations[len(slots)]
            if r["registration"] != rid:
                raise ValueError("Wrong method registration")
            if "score" in r and reg["reference_inputs"]:
                required = reg["reference_inputs"][f"3d_{g['specimen']}_N{g['n']}"]
                if any(r.get(k) != value for k, value in required.items()):
                    raise ValueError("Different matrix or reference receipt")
            cert = verdict(r, True)
            primary = verdict(r, False) if method == "direct" else None
            if cert == "qualified" and not (math.isfinite(r["seconds"]) and r["seconds"] > 0):
                raise ValueError("Missing certified time")
            if method == "direct" and cert == "qualified" and (not math.isclose(
                    r["seconds"], r["primary_seconds"] + r["addon_seconds"], rel_tol=1.e-14) or primary != "qualified"):
                raise ValueError("Inconsistent direct cost decomposition or primary return")
            row = dict(n=g["n"], specimen=g["specimen"], repeat=g["repeat"], method=method,
                       monitor_status=r["monitor_status"], status=r["status"], certified=cert, primary=primary,
                       seconds=r.get("seconds"), primary_seconds=r.get("primary_seconds"),
                       addon_seconds=r.get("addon_seconds"), setup_seconds=r.get("setup_seconds"),
                       primal_iterations=r.get("iterations"), attempt_seconds=r.get("attempt_seconds"))
            grouped[g["n"], g["specimen"], method].append(row)
            slots.append(row)
    case_rows = []
    grids = []
    for n in GRIDS:
        block = []
        for s in ROCKS:
            p, d = grouped[n, s, "pcg"], grouped[n, s, "direct"]
            def qualified_time(arms, field, label):
                return median(r[field] for r in arms) if all(r[label] == "qualified" for r in arms) else None
            pcg = qualified_time(p, "seconds", "certified")
            direct = qualified_time(d, "seconds", "certified")
            primary = qualified_time(d, "primary_seconds", "primary")
            addon = qualified_time(d, "addon_seconds", "certified")
            block.append(dict(n=n, specimen=s, pcg_seconds=pcg, direct_cert_seconds=direct,
                              direct_primary_seconds=primary, direct_addon_seconds=addon,
                              equal_ratio=pcg/direct if pcg and direct else None,
                              primary_ratio=pcg/primary if pcg and primary else None))
        grid = dict(n=n, enrolled=len(block))
        for key, direct_column in (("primary", "direct_primary_seconds"), ("equal", "direct_cert_seconds")):
            keep = [r for r in block if r[key + "_ratio"] is not None]
            vals = [r[key + "_ratio"] for r in keep]
            grid[key] = dict(pairs=len(keep), ids=[r["specimen"] for r in keep], below_one=sum(v<1 for v in vals),
                             median_ratio=median(vals) if vals else None, min_ratio=min(vals, default=None),
                             max_ratio=max(vals, default=None),
                             pcg_seconds=median(r["pcg_seconds"] for r in keep) if keep else None,
                             direct_seconds=median(r[direct_column] for r in keep) if keep else None)
            if key == "equal":
                grid[key]["addon_seconds"] = median(r["direct_addon_seconds"] for r in keep) if keep else None
        case_rows.extend(block)
        grids.append(grid)
    brackets = {}
    for key in ("equal", "primary"):
        brackets[key] = []
        for left, right in zip(grids, grids[1:]):
            a, b = left[key], right[key]
            if a["pairs"] == b["pairs"] == len(ROCKS) and (a["median_ratio"]-1)*(b["median_ratio"]-1) < 0:
                across = sum((x[key+"_ratio"]-1)*(y[key+"_ratio"]-1)<0 for x,y in zip(
                    (r for r in case_rows if r["n"]==left["n"]), (r for r in case_rows if r["n"]==right["n"])))
                brackets[key].append(dict(low=left["n"], high=right["n"], specimens_crossing=across))
    result = dict(registration_sha256=rid, slots=len(slots), workers=len(monitors),
                  worker_status=dict(Counter(m["status"] for m in monitors)),
                  certified_status=dict(Counter(s["certified"] for s in slots)),
                  worker_wall_seconds=sum(r["wall_seconds"] for r in monitors), grids=grids, brackets=brackets)
    dest.mkdir(parents=True, exist_ok=True)
    save_csv(dest/"attempts.csv", slots)
    save_csv(dest/"cases.csv", case_rows)
    (dest/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    return result


def export(out, bundle):
    regfile = out / "registration.json"
    reg, rid = crossover.read(regfile), crossover.sha(regfile)
    rows, monitors = [], []
    for g in reg["schedule"]:
        watch = crossover.read(out / "monitor" / (g["id"] + ".json"))
        monitors.append(watch)
        for method in g["methods"]:
            name = g["id"] + "_" + method + ".json"
            path = out / "raw" / name
            if path.exists():
                r = crossover.read(path)
            else:
                if watch["status"] == "OK":
                    raise ValueError("A completed worker silently lost an enrolled slot")
                entered = (out / "started" / name).exists()
                primary = out / "primary" / name
                r = crossover.read(primary) if primary.exists() else {}
                r.update(group=g["id"], method=method, registration=rid,
                         status=watch["status"] if entered else "unstarted_" + watch["status"])
            rows.append(dict(**r, monitor_status=watch["status"]))
    def lines(items):
        return "".join(json.dumps(x, separators=(",", ":"), allow_nan=False)+"\n" for x in items).encode()
    members = {"registration.json": regfile.read_bytes(), "attempts.jsonl": lines(rows), "workers.jsonl": lines(monitors)}
    manifest = {k: hashlib.sha256(v).hexdigest() for k, v in members.items()}
    members["SHA256.json"] = json.dumps(manifest, sort_keys=True).encode()
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(bundle, "x") as z:
        for name, data in members.items():
            info = ZipInfo(name, (2026, 12, 3, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            z.writestr(info, data)
    return replay(bundle, out/"analysis")


def replay(bundle, dest):
    with ZipFile(bundle) as z:
        names = ["SHA256.json", "attempts.jsonl", "registration.json", "workers.jsonl"]
        if sorted(z.namelist()) != names:
            raise ValueError("Unexpected evidence members")
        manifest = json.loads(z.read("SHA256.json"))
        payloads = {name: z.read(name) for name in names[1:]}
    if manifest != {k: hashlib.sha256(v).hexdigest() for k, v in payloads.items()}:
        raise ValueError("Evidence member digest mismatch")
    reg = json.loads(payloads["registration.json"])
    rows = [json.loads(line) for line in payloads["attempts.jsonl"].splitlines()]
    monitors = [json.loads(line) for line in payloads["workers.jsonl"].splitlines()]
    return analyze(reg, manifest["registration.json"], rows, monitors, Path(dest))


def smoke():
    import numpy as np
    import pyamg
    from round5 import crossover_numerics as numerics
    from solver.certificate import dot_with_error
    from threadpoolctl import threadpool_limits
    field = np.where(np.indices((8,8,8)).sum(axis=0) % 4 == 0, 100., 1.)
    with threadpool_limits(limits=1):
        system, x, direct = direct_cold(field, lambda p: None)
        pcg_system, pcg_x, pcg = numerics.cold(field, TARGET)
        ref_x, ref = numerics.make_reference(system)
        for method, s, u, data in (("direct", system, x, direct), ("pcg", pcg_system, pcg_x, pcg)):
            data.update(method=method, score=numerics.offline_score(s, u, data["delivered"], ref_x, ref))
            if verdict(data, True) != "qualified":
                raise ValueError("Smoke test did not qualify " + method)
        for name, c in system.goals.items():
            support = np.flatnonzero(c)
            exact_same, err = dot_with_error(c[support], x[support])
            if exact_same != direct["delivered"][name] or err != direct["bounds"][name]["delivery_roundoff"]:
                raise ValueError("Direct certificate evaluated another flux")
    print("8^3 manufactured comparison passed both certificates and both independent checks.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "run", "worker", "export", "replay", "smoke"))
    p.add_argument("--output", type=Path, default=HERE/"results")
    p.add_argument("--bundle", type=Path, default=HERE/"evidence/equal_assurance.zip")
    p.add_argument("--sources", type=Path)
    p.add_argument("--references", type=Path)
    p.add_argument("--group")
    a = p.parse_args()
    out = a.output.resolve()
    refs = a.references.resolve() if a.references else None
    if a.action == "smoke":
        smoke()
    elif a.action == "freeze":
        freeze(out, refs)
    elif a.action in ("run", "worker"):
        if a.sources is None:
            p.error("--sources must point to the nine original sandstone archives")
        if a.action == "run":
            run(out, a.sources.resolve(), refs)
        else:
            reg = crossover.read(out / "registration.json")
            g = next(g for g in reg["schedule"] if g["id"] == a.group)
            worker(out, a.sources.resolve(), refs, reg, g)
    elif a.action == "export":
        export(out, a.bundle)
    else:
        replay(a.bundle, out)


if __name__ == "__main__":
    main()
