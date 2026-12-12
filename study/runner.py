"""Prepare, freeze and monitor immutable matched cold solves. Run from the package root."""
import argparse
from contextlib import suppress
import os
from pathlib import Path
import subprocess
import sys
import time
import gc

from study import design as d, support as io


def registration(out):
    path = out/'registration.json'
    reg = io.read(path)
    d.validate_design(reg)
    if d.fingerprint(reg['schedule'])!=reg['schedule_sha256'] or io.sha(out/'prepared.json')!=reg['prepared_sha256']:
        raise ValueError('Registration mismatch')
    if d.runtime()!=reg['environment'] or d.fingerprint(reg['environment'])!=reg['environment_sha256']:
        raise ValueError('Environment differs from frozen record')
    return reg, io.sha(path)


def worker(out,data,reg,rid,group):
    from solver import fv
    from study import numerics, reference
    if numerics.METHODS!=d.METHODS or numerics.RTOL!=d.RTOL:
        raise ValueError('Inconsistent policy definitions')
    field,xref,ref,ids = d.inputs(data,out,group,reg['reference_inputs'])
    pools = sorted(io.pool_record(),key=lambda p:p['library'])
    if pools!=reg['environment']['pools']:
        raise RuntimeError('Library pool mismatch')
    common = dict(group=group['id'],registration=rid,source_commit=reg['source_commit'],
                  environment_sha256=reg['environment_sha256'],case_sha256=d.fingerprint(group),
                  **ids,pools=pools)
    for position,method in enumerate(group['methods'],1):
        name = group['id']+'_'+method+'.json'
        row = dict(method=method,position=position,started_utc=io.utc(),**common)
        io.write_new(out/'started'/name,row)
        tick = time.perf_counter()
        system = x = result = None
        try:
            system,x,result = numerics.cold(field,method,target=d.TARGET,maxiter=d.CAP)
            row.update(result)
            if system.signature()!=ids['system_sha256']:
                raise ArithmeticError('Timed operator does not match the reference')
            if x is not None:
                row['x_sha256'] = fv.array_hash(x)
                if set(row['delivered'])==set(d.WINDOWS):
                    score_start = time.perf_counter()
                    row['score'] = reference.offline_score(system,x,row['delivered'],xref,ref)
                    row['offline_seconds'] = time.perf_counter()-score_start
                    if any(row['score']['flux'][j]['lower']>b for j,b in row['upper_bounds'].items()):
                        row['status']='contradiction'
        except Exception as exc:
            row.update(status='error', error=type(exc).__name__, detail=str(exc))
        row.update(attempt_seconds=time.perf_counter()-tick, ended_utc=io.utc())
        io.write_new(out/'raw'/name,row)
        del system,x,result
        gc.collect()
        if row['status']=='contradiction':
            raise ArithmeticError('Certified upper bound contradicted by independent scoring')


def supervise(out, data, group, rid, limits, remaining):
    import psutil
    from solver.monitor import _stop
    base = out / "monitor" / group["id"]
    end, start, pidfile = [base.with_suffix(s) for s in (".json", ".start.json", ".pid.json")]
    if end.exists():
        row = io.read(end)
        if row["registration"] != rid:
            raise ValueError("Mixed worker registrations")
        return row["wall_seconds"]
    cap = min(remaining, limits["worker_seconds"])
    if start.exists():
        if io.read(start)["registration"] != rid:
            raise ValueError("Earlier start from a different registration")
        if pidfile.exists():
            pid = io.read(pidfile)
            with suppress(psutil.NoSuchProcess):
                if psutil.Process(pid["pid"]).create_time() == pid["created"]:
                    raise RuntimeError("An earlier worker is active on this group")
        elapsed, status, peak = io.read(start)["limit"], "interrupted", None
    elif cap <= 0:
        elapsed, status, peak = 0., "budget_censored", None
    else:
        io.write_new(start, dict(utc=io.utc(), limit=cap, registration=rid))
        env = dict(os.environ, **{name: "1" for name in d.VARS})
        env.update(MKL_DYNAMIC="FALSE", OMP_DYNAMIC="FALSE", PYTHONDONTWRITEBYTECODE="1")
        env.pop("MKL_THREADING_LAYER", None)
        cmd = [sys.executable, "-B", "-X", "utf8", "-m", "study.runner", "worker", "--output", str(out),
               "--data", str(data), "--group", group["id"]]
        tick = time.perf_counter()
        proc = psutil.Popen(cmd, cwd=d.ROOT, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        children = set()
        peak, status = 0, "OK"
        try:
            io.write_new(pidfile, dict(pid=proc.pid, created=proc.create_time()))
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
    digests = {}
    for method in group['methods']:
        path = out/'raw'/(group['id']+'_'+method+'.json')
        if path.exists():
            digests[method] = io.sha(path)
    io.write_new(end, dict(raw_sha256=digests,group=group["id"], registration=rid, status=status,
                                  peak_rss_bytes=peak, wall_seconds=elapsed, ended_utc=io.utc()))
    return elapsed



def run(out,data):
    reg,rid = registration(out)
    charged = 0.
    with io.scheduler_lock(out):
        for i,g in enumerate(reg['schedule'],1):
            charged += supervise(out,data,g,rid,reg['limits'],reg['limits']['total_worker_seconds']-charged)
            stamp = io.read(out/'monitor'/(g['id']+'.json'))
            if stamp['status']=='worker_error':
                raise RuntimeError('Worker error, inspect before resuming: '+g['id'])
            if i%5==0 or i==1 or i==len(reg['schedule']) or stamp['status']!='OK':
                print(i,'/',len(reg['schedule']),g['id'],stamp['status'],round(charged,2),'s charged',flush=True)
        registration(out)
        if not (out/'complete.json').exists():
            io.write_new(out/'complete.json',dict(registration=rid,utc=io.utc(),charged_seconds=charged,
                      monitors={g['id']:io.sha(out/'monitor'/(g['id']+'.json')) for g in reg['schedule']}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','freeze','run','worker','export','replay','verify'])
    parser.add_argument('--data',type=Path,default=d.ROOT/'data')
    parser.add_argument('--output',type=Path,default=d.ROOT/'campaign')
    parser.add_argument('--group')
    parser.add_argument('--commit')
    parser.add_argument('--dest',type=Path)
    a=parser.parse_args()
    data,out = a.data.resolve(),a.output.resolve()
    if a.action=='prepare':
        d.prepare(data,out)
    elif a.action=='freeze':
        commit = a.commit or subprocess.check_output(['git','-C',str(d.ROOT),'rev-parse','HEAD'],text=True).strip()
        d.freeze(data,out,commit)
    elif a.action=='worker':
        reg,rid = registration(out)
        group = next(g for g in reg['schedule'] if g['id']==a.group)
        worker(out,data,reg,rid,group)
    elif a.action=='run':
        run(out,data)
    else:
        from analysis import evidence
        if a.action=='replay':
            evidence.replay(out,data)
        elif a.action=='export':
            evidence.export(out,a.dest or out/'results')
        else:
            evidence.verify(out)


if __name__=='__main__':
    main()
