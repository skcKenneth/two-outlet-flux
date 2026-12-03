"""Freeze, execute and replay the prespecified crossover and thread experiments."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from statistics import median

import psutil


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KERNEL = ROOT / 'github-release-outlet-flux'
if not (KERNEL/'solver').is_dir():
    KERNEL = ROOT
sys.path.insert(0,str(KERNEL))
sys.path.insert(0,str(HERE))
TARGETS = (2.5e-7, 2.5e-6, 2.5e-5)
PANEL = ('S1','S5','S9')
SEED = 5072027
WORKER_CAP = 300.
TOTAL_CAP = 3*3600
RSS_CAP = 10*2**30
KERNEL_FILES = ('certificate.py','direct.py','fixed.py','fv.py','inputs.py','policies.py','reference.py','sources.json')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write_new(path, record):
    path.parent.mkdir(parents=True,exist_ok=True)
    data = (json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(data)
        temp = Path(f.name)
    try:
        if os.name == 'nt':
            # Windows rename fails if the destination already exists.
            os.rename(temp,path)
        else:
            os.link(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def replace_json(path, data):
    f = path.with_suffix('.tmp')
    f.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf8')
    os.replace(f,path)


def schedule():
    cases = []
    for stage,dim,grids,specimens,threads in [
        ('small',3,(16,24,32,40),tuple('S'+str(i) for i in range(1,10)),(1,)),
        ('slices',2,(256,512,1024),PANEL,(1,)),
        ('threads',3,(48,64),PANEL,(1,4,8))]:
        for n in grids:
            for s in specimens:
                for t in threads:
                    cases.append((stage,dim,n,s,t))
    groups = []
    for repeat in (1,2,3):
        items = cases.copy()
        random.Random(SEED+repeat).shuffle(items)
        for st,dim,n,s,t in items:
            key = f'{st}_{s}_N{n}_T{t}_R{repeat}'
            policies = [None, TARGETS[1]] if st=='threads' else [None,*TARGETS]
            # Repeat rotations make the two thread-arm methods alternate first position.
            rng = random.Random(f'{SEED}_{st}_{s}_{n}_{t}')
            rng.shuffle(policies)
            k = (repeat-1)%len(policies)
            policies = policies[k:] + policies[:k]
            groups.append(dict(id=key,stage=st,dim=dim,n=n,specimen=s,threads=t,repeat=repeat,
                               reference_id=f'{dim}d_{s}_N{n}', targets=policies))
    return groups


def frozen_inputs():
    files = {'round5/'+name:HERE/name for name in ('CROSSOVER_PROTOCOL.md','crossover.py','crossover_numerics.py',
                                                   'crossover_plots.py')}
    files.update({'solver/'+name:KERNEL/'solver'/name for name in KERNEL_FILES})
    return {name:sha(path) for name,path in files.items()}


def environment():
    from importlib.metadata import version
    return dict(python=platform.python_version(),os=platform.system(),os_release=platform.release(),
                architecture=platform.machine(),cpu=platform.processor(),
                physical_ram_bytes=psutil.virtual_memory().total,logical_cpus=psutil.cpu_count(),
                packages={name:version(name) for name in ('numpy','scipy','pyamg','cvxopt','psutil','threadpoolctl')})


def freeze(out):
    record = dict(code=frozen_inputs(),environment=environment(),schedule=schedule(),
                  limits=dict(rss_bytes=RSS_CAP,worker_seconds=WORKER_CAP,total_seconds=TOTAL_CAP),
                  frozen_utc=datetime.now(timezone.utc).isoformat())
    write_new(out/'registration.json',record)
    return record


def tag(target):
    return 'direct' if target is None else 'cert_'+format(target,'.1e')


def pool_record():
    from threadpoolctl import threadpool_info
    pools = []
    for record in threadpool_info():
        file = Path(record['filepath'])
        parts = [x.lower() for x in file.parts]
        package = next((x for x in ('cvxopt','cvxopt.libs','numpy.libs','scipy.libs','numpy','scipy')
                        if x in parts),'runtime')
        pools.append(dict(library=file.name,package=package,api=record.get('internal_api'),
                          version=record.get('version'),threads=record['num_threads']))
    return pools


def worker(out,sources,group,kind,registration):
    import numpy as np
    import pyamg  # Load all solver libraries before applying/recording native limits.
    from threadpoolctl import threadpool_limits
    import crossover_numerics as numerics
    from solver.fv import array_hash

    threads = 1 if kind=='ref' else group['threads']
    with threadpool_limits(limits=threads):
        pools = pool_record()
        inconsistent = [p for p in pools if p['api'] in ('mkl','openblas') and p['threads']!=threads]
        if inconsistent:
            raise RuntimeError(f"Requested thread count differs from native pools: {inconsistent}")
        field = numerics.field_from_archive(sources/(group['specimen']+'.7z'), group['dim'],group['n'])
        field_hash = array_hash(field)
        refbase = out/'references'/group['reference_id']
        if kind=='ref':
            start = time.perf_counter()
            system = numerics.assemble(field)
            xref, receipt = numerics.make_reference(system)
            refbase.parent.mkdir(exist_ok=True)
            npy = refbase.with_suffix('.npy')
            with npy.open('xb') as stream:
                np.save(stream,xref,allow_pickle=False)
            receipt.update(registration=registration,field_sha256=field_hash,pools=pools,
                           vector_sha256=sha(npy),reference_seconds=time.perf_counter()-start)
            write_new(refbase.with_suffix('.json'),receipt)
            return
        receipt = None
        xref = None
        if refbase.with_suffix('.json').exists():
            receipt=read(refbase.with_suffix('.json'))
            path=refbase.with_suffix('.npy')
            if (receipt['field_sha256']!=field_hash or receipt['registration']!=registration
                    or sha(path)!=receipt['vector_sha256']):
                raise ValueError("Reference identity mismatch")
            xref=np.load(path,mmap_mode='r',allow_pickle=False)
        for target in group['targets']:
            path=out/'raw'/(group['id']+'_'+tag(target)+'.json')
            if path.exists():
                raise FileExistsError('Unexpected pre-existing cold slot')
            write_new(out/'started'/path.name,dict(group=group['id'],target=target,registration=registration,
                                                   started_utc=datetime.now(timezone.utc).isoformat()))
            record=dict(group=group['id'],registration=registration,target=target,field_sha256=field_hash,
                        measured_pools=pools,cvxopt_pool_identified=any(
                            p['package'].startswith('cvxopt') for p in pools))
            stage='solve'
            t0=time.perf_counter()
            cpu=time.process_time()
            try:
                s,x,cold=numerics.cold(field,target)
                record.update(cold)
                record['process_cpu_seconds']=time.process_time()-cpu
                record['system_sha256']=s.signature()
                record['x_sha256']=None if x is None else array_hash(x)
                stage='scoring'
                mark=time.perf_counter()
                if x is not None and receipt is not None and len(cold['delivered'])==2:
                    record['score']=numerics.offline_score(s,x,cold['delivered'],xref,receipt)
                record['offline_seconds']=time.perf_counter()-mark
                del s,x
            except (MemoryError,RuntimeError,ArithmeticError,ValueError) as error:
                record['error_stage']=stage
                record['error_class']=type(error).__name__
                record.setdefault('status','ALLOCATION_ERROR' if isinstance(error,MemoryError) else 'NUMERICAL_FAILURE')
            record['attempt_seconds']=time.perf_counter()-t0
            write_new(path,record)


def monitor(out,sources,group,kind,budget,reg):
    key = group['reference_id'] if kind=='ref' else group['id']
    stem=kind+'_'+key
    directory=out/'monitor'
    finished=directory/(stem+'.json')
    started=directory/(stem+'.started.json')
    if finished.exists():
        return 0.
    if started.exists():
        prev=read(started)
        if prev['registration']!=reg:
            raise RuntimeError("Stale registration")
        pid_record=directory/(stem+'.pid.json')
        if pid_record.exists():
            child=read(pid_record)
            if psutil.pid_exists(child['pid']):
                try:
                    if psutil.Process(child['pid']).create_time()==child['created']:
                        raise RuntimeError("Earlier measurement worker is still active")
                except psutil.NoSuchProcess:
                    pass
        write_new(finished,dict(status='INTERRUPTED',wall_seconds=prev['cap_seconds'],registration=reg))
        return prev['cap_seconds']
    if budget<=0:
        write_new(finished,dict(status='BUDGET_CENSORED',wall_seconds=0.,registration=reg))
        return 0.
    cap=min(WORKER_CAP,budget)
    write_new(started,dict(cap_seconds=cap,registration=reg,started_utc=datetime.now(timezone.utc).isoformat()))
    env=os.environ.copy()
    t=str(1 if kind=='ref' else group['threads'])
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[name]=t
    env.update(MKL_DYNAMIC='FALSE',OMP_DYNAMIC='FALSE',PYTHONDONTWRITEBYTECODE='1')
    env.pop('MKL_THREADING_LAYER',None)
    cmd=[sys.executable,'-B',str(HERE/'crossover.py'),'worker','--output',str(out),'--sources',
         str(sources),'--group',group['id'],'--kind',kind]
    proc=None
    clock=time.perf_counter()
    peak=0
    status='OK'
    with tempfile.TemporaryFile() as log:
        try:
            proc=psutil.Popen(cmd,env=env,stdout=log,stderr=log,
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            write_new(directory/(stem+'.pid.json'),dict(pid=proc.pid,created=proc.create_time()))
            while proc.poll() is None:
                try:
                    family=[proc,*proc.children(recursive=True)]
                    peak=max(peak,sum(p.memory_info().rss for p in family if p.is_running()))
                except psutil.NoSuchProcess:
                    pass
                if peak>=RSS_CAP or time.perf_counter()-clock>=cap:
                    status='RSS_LIMIT' if peak>=RSS_CAP else 'TIME_LIMIT'
                    break
                time.sleep(.025)
            if status=='OK' and proc.poll()!=0:
                status='WORKER_ERROR'
        finally:
            if proc is not None and proc.poll() is None:
                for p in [*proc.children(recursive=True),proc]:
                    try: p.kill()
                    except psutil.NoSuchProcess: pass
                proc.wait()
        elapsed=time.perf_counter()-clock
        log.seek(0)
        lines=log.read().decode(errors='replace').splitlines()
        # Avoid leaking absolute local paths from tracebacks into release records.
        err=lines[-1].split(':')[0][:80] if lines and status=='WORKER_ERROR' else None
    write_new(finished,dict(status=status,wall_seconds=elapsed,peak_rss_bytes=peak,
                            error_class=err,registration=reg))
    return elapsed


def run(out,sources,record,reg,stage,deadline):
    if record['environment']!=environment() or record['code']!=frozen_inputs():
        raise RuntimeError("Environment or research code changed after registration")
    done=sum(read(p)['wall_seconds'] for p in (out/'monitor').glob('*.json')
             if not (p.name.endswith('.started.json') or p.name.endswith('.pid.json')))
    for no,g in enumerate(record['schedule'],1):
        if stage not in ('all',g['stage']):
            continue
        for kind in ('ref','run'):
            budget=TOTAL_CAP-done
            if deadline is not None:
                budget=min(budget,deadline-time.time())
            done+=monitor(out,sources,g,kind,budget,reg)
        print(f"{no}/{len(record['schedule'])} {g['id']} charged {done:.1f}s",flush=True)


def verdict(row,target):
    if row.get('status')!='accepted':
        return row.get('status','NOT_LAUNCHED')
    s=row.get('score')
    if not s or len(s['flux'])!=2:
        return 'UNRESOLVED_REFERENCE'
    if row['target'] is not None:
        bounds=row.get('upper_bounds',{})
        if len(bounds)!=2 or max(bounds.values())>target:
            return 'CERTIFICATE_CONTRADICTION'
    if s['energy_reference']>5.e-5 or any(f['uncertainty']>.05*target for f in s['flux'].values()):
        return 'UNRESOLVED_REFERENCE'
    if s['energy_upper']<=1.e-3 and all(f['upper']<=target for f in s['flux'].values()):
        return 'qualified'
    if any(f['lower']>target for f in s['flux'].values()):
        return 'CERTIFICATE_CONTRADICTION' if row['target'] is not None else 'OUTLET_FAILURE'
    return 'UNRESOLVED_ACCURACY'


def records_csv(path,rows,columns):
    with path.open('w',newline='',encoding='utf8') as stream:
        w=csv.DictWriter(stream,fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def summarize(out,record,reg):
    from collections import Counter,defaultdict
    rows=[]
    groups=defaultdict(dict)
    cells=defaultdict(dict)
    for g in record['schedule']:
        monitor_file=out/'monitor'/('run_'+g['id']+'.json')
        status=read(monitor_file)['status'] if monitor_file.exists() else 'PENDING'
        common={k:g[k] for k in ('stage','dim','n','specimen','threads','repeat')}
        for target in g['targets']:
            path=out/'raw'/(g['id']+'_'+tag(target)+'.json')
            if path.exists():
                a=read(path)
            else:
                slot_started=(out/'started'/path.name).exists()
                missing=status if slot_started or status in ('PENDING','BUDGET_CENSORED') else 'NOT_STARTED_AFTER_'+status
                a={'status':'MISSING_SLOT' if status=='OK' else missing}
            if path.exists() and (a['target']!=target or a['registration']!=reg or a['group']!=g['id']):
                raise ValueError("Registered slot identity mismatch")
            row=dict(**common,policy=tag(target),status=a['status'],seconds=a.get('seconds'),
                     cpu_seconds=a.get('process_cpu_seconds'),peak_worker_status=status)
            for budget in ([TARGETS[1]] if g['stage']=='threads' else TARGETS):
                if target is not None and target!=budget: continue
                decision=verdict(a,budget)
                rows.append(dict(**row,budget=budget,verdict=decision))
                key=(g['stage'],g['dim'],g['n'],g['threads'],budget)
                specimen=cells[key].setdefault(g['specimen'],{})
                case=specimen.setdefault('direct' if target is None else 'certificate',{})
                case[g['repeat']]=(decision,a.get('seconds'))
                if decision=='CERTIFICATE_CONTRADICTION':
                    print('Independent-score contradiction in '+g['id'],flush=True)
    ratios=[]
    stats=[]
    for key,specimens in sorted(cells.items()):
        stage,dim,n,t,target=key
        paired=[]
        for name,methods in sorted(specimens.items()):
            q = {}
            for m,reps in methods.items():
                if len(reps)==3 and all(v[0]=='qualified' for v in reps.values()):
                    q[m]=median(v[1] for v in reps.values())
            groups[(stage,dim,n,target,name,t)]=q
            if len(q)==2:
                r=q['certificate']/q['direct']
                paired.append((name,r))
                ratios.append(dict(stage=stage,dim=dim,n=n,threads=t,budget=target,specimen=name,
                                  direct=q['direct'],certificate=q['certificate'],ratio=r))
        vals=sorted(v for _,v in paired)
        stats.append(dict(stage=stage,dim=dim,n=n,threads=t,budget=target,planned=len(specimens),
                          pairs=len(vals),ids=','.join(s for s,_ in paired),median_ratio=median(vals) if vals else None,
                          min_ratio=min(vals,default=None),max_ratio=max(vals,default=None)))
    scaling=[]
    for (stage,dim,n,target,s,t),qm in sorted(groups.items()):
        if stage!='threads' or t==1: continue
        base=groups.get((stage,dim,n,target,s,1),{})
        for method in sorted(qm.keys() & base.keys()):
            scaling.append(dict(n=n,specimen=s,threads=t,method=method,seconds_1=base[method],
                                seconds_t=qm[method],speedup=base[method]/qm[method]))
    brackets=[]
    for stage in ('small','slices'):
        for target in TARGETS:
            series=[s for s in stats if s['stage']==stage and s['budget']==target]
            for a,b in zip(series,series[1:]):
                if a['pairs']==b['pairs']==a['planned']==b['planned'] and a['ids']==b['ids'] and (a['median_ratio']-1)*(b['median_ratio']-1)<0:
                    brackets.append(dict(stage=stage,budget=target,lower=a['n'],upper=b['n'],pairs=a['pairs']))
    dest=out/'analysis';dest.mkdir(exist_ok=True)
    for name,items,cols in [('attempts',rows,list(rows[0])),('cells',stats,list(stats[0])),
         ('pairs',ratios,['stage','dim','n','threads','budget','specimen','direct','certificate','ratio']),
         ('thread_scaling',scaling,['n','specimen','threads','method','seconds_1','seconds_t','speedup'])]:
        records_csv(dest/(name+'.csv'),items,cols)
    result=dict(registration=reg,physical_slots=sum(len(g['targets']) for g in record['schedule']),
                qualified_comparison_rows=sum(r['verdict']=='qualified' for r in rows),
                planned_comparison_rows=len(rows),verdicts=dict(Counter(r['verdict'] for r in rows)),
                brackets=brackets,cells=stats,analysis_inputs={p.name:sha(p) for p in sorted(dest.glob('*.csv'))})
    replace_json(dest/'summary.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('cells','analysis_inputs')}))
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('freeze','run','worker','summarize','verify','plot'))
    cli.add_argument('--output',type=Path,default=HERE/'results/crossover')
    cli.add_argument('--sources',type=Path,default=ROOT/'round2/external/output/sources')
    cli.add_argument('--stage',choices=('all','small','slices','threads'),default='all')
    cli.add_argument('--deadline-utc',help='ISO 8601 with timezone; can shorten the frozen local budget')
    cli.add_argument('--group')
    cli.add_argument('--kind',choices=('ref','run'))
    a=cli.parse_args()
    out=a.output.resolve();src=a.sources.resolve()
    if a.action=='freeze':
        r=freeze(out)
        print(len(r['schedule']),'repeat-level batches frozen',sum(len(g['targets']) for g in r['schedule']),'cold slots')
        return
    record=read(out/'registration.json');reg=sha(out/'registration.json')
    if a.action=='worker':
        g=next(g for g in record['schedule'] if g['id']==a.group)
        worker(out,src,g,a.kind,reg)
    elif a.action=='run':
        # An advisory kernel lock survives scheduler errors and releases on process exit.
        lock=out/'execution.lock'
        with lock.open('a+b') as f:
            if f.tell()==0: f.write(b'0');f.flush()
            f.seek(0)
            if sys.platform=='win32':
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            deadline=None
            if a.deadline_utc:
                dt=datetime.fromisoformat(a.deadline_utc.replace('Z','+00:00'))
                if dt.tzinfo is None: raise ValueError('Supply time zone')
                deadline=dt.timestamp()
            run(out,src,record,reg,a.stage,deadline)
    else:
        result=summarize(out,record,reg)
        if a.action=='verify':
            if record['code']!=frozen_inputs() or record['schedule']!=schedule():
                raise RuntimeError('Frozen design/source mismatch')
            if set(result['verdicts']) & {'MISSING_SLOT','PENDING','CERTIFICATE_CONTRADICTION'}:
                raise RuntimeError('Unreconciled slots or scientific contradiction')
        if a.action=='plot':
            from crossover_plots import plot
            plot(out/'analysis')


if __name__=='__main__':
    main()
