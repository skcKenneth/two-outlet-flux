"""Verify frozen files, reconstruct per-checkpoint data and export audit tables.

A field projection cache is optional for replay. All timing and signed bound
records stay immutable. Summary and figure regeneration need no new CG solve.
"""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import math
import time

from study import design as d, support as io

BOUNDS = ('b1','babs','b2')
CONTRASTS = (('deferred','b1'),('b1','fixed10'),('deferred','fixed10'),
             ('adjoint','fixed10'),('b1','adjoint'),('deferred','adjoint'))
STAGES = ('assembly','setup','primal','adjoint','monitor','delivery')
ROCKS, GRIDS, TARGET, WINDOWS = d.ROCKS, d.GRIDS, d.TARGET, d.WINDOWS


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest_files(folder):
    return {p.name:io.sha(p) for p in sorted(folder.glob('*.json'))}


def collect(out):
    """Keep placeholders for censored and unstarted attempts in the denominator."""
    regpath = out/'registration.json'
    reg,rid = io.read(regpath),io.sha(regpath)
    d.validate_design(reg)
    done = io.read(out/'complete.json')
    require(done['registration']==rid and reg['prepared_sha256']==io.sha(out/'prepared.json')
            and d.fingerprint(reg['schedule'])==reg['schedule_sha256']
            and d.fingerprint(reg['environment'])==reg['environment_sha256'],'Broken registration')
    require(set(done['monitors'])=={g['id'] for g in reg['schedule']},'Wrong worker set')
    raw, workers, observed = {}, [], set()
    for g in reg['schedule']:
        ident=g['id']
        path=out/'monitor'/(ident+'.json')
        require(io.sha(path)==done['monitors'][ident], 'Altered worker receipt '+ident)
        w=io.read(path)
        require(w['group']==ident and w['registration']==rid, 'Wrong worker identity')
        workers.append(w)
        ids=reg['reference_inputs'][d.reference_key(g)]
        for position,method in enumerate(g['methods'],1):
            name=ident+'_'+method+'.json'
            source=out/'raw'/name
            start=out/'started'/name
            if not source.exists():
                require(w['status']!='OK' and method not in w['raw_sha256'], 'Lost attempt '+name)
                status=('' if start.exists() else 'unstarted_')+w['status']
                row=dict(method=method,group=ident,position=position,status=status)
            else:
                observed.add(name)
                require(w['raw_sha256'].get(method)==io.sha(source), 'Altered raw record '+name)
                row=io.read(source)
                started=io.read(start)
                require(all(row[k]==v for k,v in started.items()) and row['registration']==rid
                        and row['source_commit']==reg['source_commit'] and row['case_sha256']==d.fingerprint(g)
                        and row['environment_sha256']==reg['environment_sha256']
                        and row['pools']==reg['environment']['pools'] and row['group']==ident
                        and row['method']==method and row['position']==position
                        and all(row[k]==v for k,v in ids.items()), 'Wrong raw binding '+name)
            raw[ident,method]=row
    require(observed=={p.name for p in (out/'raw').glob('*.json')},'Unexpected raw record')
    require(sum(w['wall_seconds'] for w in workers)==done['charged_seconds'],'Worker debit differs')
    return reg,rid,workers,raw


def check_trace(g,pack,raw,rid):
    require(pack['registration']==rid and pack['group']==g['id'],'Wrong replay identity')
    rows=pack['rows']
    require([r['step'] for r in rows]==list(range(1,len(rows)+1)) and len(rows)<=d.CAP,'Replay gap')
    for row in rows:
        for j in WINDOWS:
            f=row['flux'][j]
            require(0<=f['lower']<=f['nominal']<=f['upper'] and math.isfinite(f['upper']),
                    'Invalid independent interval')
            for bound in BOUNDS:
                require(f['lower']<=row[bound][j]<math.inf, 'Replay certificate contradicted')
    matched=0
    for method in g['methods']:
        r=raw[g['id'],method]
        if r['status']!='accepted':
            continue
        t=rows[r['iterations']-1]
        require(t['solution_sha256']==r['x_sha256'] and t['delivered']==r['delivered'],
                'Replayed vector or delivery mismatch '+g['id']+' '+method)
        if method in ('b1','deferred'):
            require(t['b1']==r['upper_bounds'],'Replay B1 mismatch')
        matched+=1
    return matched


def replay(out,data):
    reg,rid,workers,raw=collect(out)
    require(d.runtime()==reg['environment'],'Replay the measured trajectory in its locked runtime')
    from study import numerics
    from analysis.trajectory import compute
    replay_dir=out/'replay'
    matched=0
    for g in reg['schedule']:
        if g['repeat']!=1:
            continue
        path=replay_dir/(g['id']+'.json')
        if not path.exists():
            start=time.perf_counter()
            pack=compute(data,out,g,reg,rid,raw,numerics)
            pack['replay_seconds']=time.perf_counter()-start
            io.write_new(path,pack)
        matched+=check_trace(g,io.read(path),raw,rid)
        print(g['id'],'verified, cumulative matched stops',matched, flush=True)
    seal=dict(registration=rid,sha256=digest_files(replay_dir),matched_first_repeat=matched)
    seal_path=out/'replayed.json'
    if seal_path.exists():
        require(io.read(seal_path)==seal,'Replay seal has changed')
    else:
        io.write_new(seal_path,seal)


def load_replay(out,reg,rid,raw):
    seal=io.read(out/'replayed.json')
    folder=out/'replay'
    require(seal['registration']==rid and seal['sha256']==digest_files(folder) and len(seal['sha256'])==27,
            'Invalid replay manifest')
    packs={}
    matched=0
    for g in reg['schedule']:
        if g['repeat']==1:
            pack=io.read(folder/(g['id']+'.json'))
            matched+=check_trace(g,pack,raw,rid)
            packs[g['n'],g['specimen']]=pack
    require(seal['matched_first_repeat']==matched,'Replay count mismatch')
    return packs,matched


def verdict(row):
    if row['status']!='accepted':
        return row['status']
    trace=row['checkpoints']
    require(trace and row['iterations']==trace[-1]['step'] and trace[-1]['accepted']
            and not any(t['accepted'] for t in trace[:-1]),'Wrong first acceptance')
    require(0<row['seconds']<math.inf and set(row['delivered'])==set(WINDOWS),'Invalid completed record')
    if row['method']=='fixed10':
        require(trace[-1]['relative_residual']<=d.RTOL and not row['upper_bounds'],'Invalid fixed stop')
    else:
        require(set(row['upper_bounds'])==set(WINDOWS) and row['upper_bounds']==trace[-1]['upper_bounds']
                and all(0<=b<=TARGET for b in row['upper_bounds'].values()),'Invalid certificate')
    score=row.get('score')
    if not score or score['energy_reference']>5.e-5:
        return 'unresolved_reference'
    if score['energy_upper']>1.e-3:
        return 'energy_unqualified'
    for j in WINDOWS:
        f=score['flux'][j]
        require(0<=f['lower']<=f['upper']<math.inf and f['lower']<=row['upper_bounds'].get(j,math.inf),
                'Independent interval contradicts the online certificate')
        if not 0<=f['uncertainty']<=.05*TARGET:
            return 'unresolved_reference'
        if f['upper']>TARGET:
            return 'flux_unqualified' if f['lower']>TARGET else 'unresolved_flux'
    return 'qualified'


def verify(out):
    reg,rid,workers,raw=collect(out)
    q=Counter(map(verdict,raw.values()))
    packs,matched=load_replay(out,reg,rid,raw)
    print(rid,len(raw),'slots',dict(q),len(workers),'workers',len(packs),'replays',matched,'matched stops')


def export(out,dest):
    from analysis.summarize import write_tables
    reg,rid,workers,raw=collect(out)
    packs,matched=load_replay(out,reg,rid,raw)
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    write_tables(dest,reg,rid,workers,raw,packs,matched)
    print('Exported',dest)
