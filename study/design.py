"""Frozen design, source fingerprints, reference qualification and field cache."""
from pathlib import Path
import random
import os
import sys
import json
import hashlib

from study import support as io

ROOT = Path(__file__).resolve().parents[1]
ROCKS = tuple(f"S{i}" for i in range(1, 10))
GRIDS = (24, 32, 96)
METHODS = ('fixed10','b1','deferred','adjoint')
TARGET, RTOL, CAP, SEED = 2.5e-6, 1.e-10, 250, 7062027
LIMITS = dict(worker_seconds=300, total_worker_seconds=2700, rss_bytes=10*2**30, threads=1)
VARS = ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS',
        'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')
WINDOWS = ('lower','upper')


def schedule():
    # Four Williams rows balance the 12 directed predecessor pairs per cycle.
    rank = list(ROCKS)
    random.Random(SEED).shuffle(rank)
    rows = []
    for repeat in (1,2,3):
        cases = [(n,s) for n in GRIDS for s in ROCKS]
        random.Random(SEED+repeat).shuffle(cases)
        for n,s in cases:
            offset = (rank.index(s) + (repeat-1)*len(rank)) % 4
            methods = [METHODS[(i+offset)%4] for i in (0,1,3,2)] if n==96 else ['b1']
            rows.append(dict(n=n,specimen=s,repeat=repeat,id=f'{s}_N{n}_R{repeat}',methods=methods))
    return rows


def source_hashes():
    files = [ROOT/k for k in ('PROTOCOL.md','requirements.txt','run.ps1','solver/sources.json','data/origin.json')]
    for name in ('solver','study'):
        files.extend(sorted((ROOT/name).glob('*.py')))
    return {f.relative_to(ROOT).as_posix():io.sha(f) for f in files}


def runtime():
    import cvxopt, pyamg
    from importlib.metadata import version
    if sys.version_info[:2] not in ((3,11),(3,12)):
        raise RuntimeError('Use Python 3.11 or 3.12')
    info = io.environment()
    info['packages'].update({k:version(k) for k in ('matplotlib','packaging','pillow','fonttools',
                               'cycler','python-dateutil','pyparsing','contourpy','kiwisolver','six')})
    info['pools'] = sorted(io.pool_record(),key=lambda p:p['library'])
    info['thread_settings'] = {key:os.environ.get(key) for key in VARS}
    info['python_build'] = sys.version
    info['python_binary_sha256'] = io.sha(Path(sys.executable))
    if not info['pools'] or any(p['threads']!=1 for p in info['pools']) or set(info['thread_settings'].values())!={'1'}:
        raise RuntimeError('Set numerical libraries to one thread via run.ps1 before Python starts')
    return info


def fingerprint(record):
    return hashlib.sha256(json.dumps(record,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def reference_key(group):
    return '3d_{specimen}_N{n}'.format(**group)


def prepare(data, out):
    """Reconstruct all 27 fields and stored systems from the archived images."""
    import numpy as np
    import time
    from solver import fv
    from study.reference import field_from_archive, reference_files
    start = time.perf_counter()
    env = runtime()
    origin = io.read(data/'origin.json')
    refs = {}
    (out/'fields').mkdir(parents=True, exist_ok=True)
    for n in GRIDS:
        for s in ROCKS:
            key = f'3d_{s}_N{n}'
            field = field_from_archive(data/'sources'/(s+'.7z'),n)
            x, ref, ids = reference_files(data/'references',origin['reference_inputs'],dict(specimen=s,n=n),field)
            system = fv.assemble(field)
            if (system.signature()!=ids['system_sha256'] or x.shape!=system.b.shape or x.dtype!=np.float64
                    or field.dtype!=np.float64 or not np.isfinite(x).all() or ref['status']!='complete'
                    or not 0 <= ref['delta_energy'] <= 5.e-5 or ref['energy_scale_lower']<=0
                    or not all(0<=ref['flux'][j]['delta']<=.05*TARGET for j in WINDOWS)
                    or system.lambda_lower<=0):
                raise ArithmeticError('Unqualified input '+key)
            # Recheck the actual reference outputs, rather than trusting their labels.
            from solver.reference import flux_value
            for j in WINDOWS:
                val, err = flux_value(system.goals[j],x)
                if abs(val-ref['flux'][j]['J_ref'])>err+ref['flux'][j]['delta']:
                    raise ArithmeticError('Wrong reference flux '+key)
            cache = out/'fields'/(key+'.npy')
            if not cache.exists():
                with cache.open('xb') as stream:
                    np.save(stream,field,allow_pickle=False)
            if fv.array_hash(np.load(cache,allow_pickle=False))!=ids['field_sha256']:
                raise ValueError('Cached projection changed '+key)
            refs[key] = ids
            del x, system, field
        print(f'Checked {len(refs)}/27 reference pairs and reconstructed fields',flush=True)
    io.write_new(out/'prepared.json',dict(reference_inputs=refs,environment=env,origin_sha256=io.sha(data/'origin.json'),
                preparation_seconds=time.perf_counter()-start,verified_utc=io.utc()))


def inputs(data, out, group, pinned):
    import numpy as np
    from study.reference import reference_files
    key = reference_key(group)
    field = np.load(out/'fields'/(key+'.npy'),allow_pickle=False)
    x,ref,ids = reference_files(data/'references',pinned,group,field)
    field.flags.writeable = False
    return field,x,ref,ids


def validate_design(reg):
    if (reg['schedule']!=schedule() or reg['limits']!=LIMITS or reg['target']!=TARGET
            or reg['rtol']!=RTOL or reg['maxiter']!=CAP or reg['seed']!=SEED
            or set(reg['reference_inputs'])!={reference_key(g) for g in schedule()}):
        raise ValueError('Unexpected schedule, target, budget or reference inventory')
    if reg['code']!=source_hashes():
        raise ValueError('Frozen source differs from this checkout')


def freeze(data, out, commit):
    env = runtime()
    prep = io.read(out/'prepared.json')
    if (env!=prep['environment'] or io.sha(data/'origin.json')!=prep['origin_sha256']
            or prep['reference_inputs']!=io.read(data/'origin.json')['reference_inputs']):
        raise ValueError('Inputs changed after preparation')
    if not commit.strip():
        raise ValueError('Provide source commit')
    rows = schedule()
    reg = dict(schema='wall-flux/1', seed=SEED,target=TARGET,rtol=RTOL,maxiter=CAP,limits=LIMITS,
               source_commit=commit.strip(), code=source_hashes(),prepared_sha256=io.sha(out/'prepared.json'),
               reference_inputs=prep['reference_inputs'], environment=env,environment_sha256=fingerprint(env),
               schedule=rows, schedule_sha256=fingerprint(rows),frozen_utc=io.utc())
    validate_design(reg)
    io.write_new(out/'registration.json',reg)
    print('Frozen',len(rows),'workers',sum(len(g['methods']) for g in rows),'slots',
          io.sha(out/'registration.json'))
