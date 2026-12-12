"""Deterministic tables from checked measurements and first-repeat replay."""
import math
from collections import Counter,defaultdict
from statistics import median

from study import design as d, support as io
from analysis.evidence import BOUNDS, CONTRASTS, STAGES, ROCKS, GRIDS, TARGET, WINDOWS, verdict, require


def describe(values):
    v=list(values)
    return dict(n=len(v),median=median(v) if v else None,minimum=min(v,default=None),
                maximum=max(v,default=None))


def interval_summary(values, direction):
    # A median with even n uses the average of its two central order statistics.
    # All endpoints have been rounded outward. Guard the last average as well.
    if not values:
        return None
    val=median(values)
    if math.isinf(val):
        return 'inf'
    return max(0.,math.nextafter(val,direction))


def first(rows,accepted):
    return next((row['step'] for row in rows if accepted(row)),None)


def q(row,bound):
    return max(row[bound].values())


def attempts(reg,workers,raw):
    slots,checkpoints=[],[]
    for g,w in zip(reg['schedule'],workers,strict=True):
        for method in g['methods']:
            row=raw[g['id'],method]
            key=dict(n=g['n'],specimen=g['specimen'],repeat=g['repeat'],method=method)
            status=verdict(row)
            score=row.get('score',{})
            slot=dict(**key,verdict=status,status=row['status'],monitor_status=w['status'],
                position=row['position'],seconds=row.get('seconds'),iterations=row.get('iterations'),
                trigger_step=row.get('trigger_step'),checks=len(row.get('checkpoints',[])),
                certifications=sum('upper_bounds' in c for c in row.get('checkpoints',[])),
                **{k+'_seconds':row.get(k+'_seconds') for k in (*STAGES,'attempt','offline')},
                energy_upper=score.get('energy_upper'),energy_reference=score.get('energy_reference'),
                x_sha256=row.get('x_sha256'))
            for j in WINDOWS:
                for k in ('lower','upper','uncertainty'):
                    slot[f'{j}_error_{k}']=score.get('flux',{}).get(j,{}).get(k)
                slot[j+'_delivered']=row.get('delivered',{}).get(j)
                slot[j+'_bound']=row.get('upper_bounds',{}).get(j)
                slot[j+'_dual_steps']=row.get('adjoint',{}).get(j,{}).get('iterations')
            slots.append(slot)
            for c in row.get('checkpoints',[]):
                checkpoints.append(dict(**key,step=c['step'],accepted=c['accepted'],
                    relative_residual=c.get('relative_residual'),
                    **{j+'_bound':c.get('upper_bounds',{}).get(j) for j in WINDOWS},
                    **{k:c.get(k) for k in ('P','Q','S','T','epsilon_z','extra')}))
    require(len(slots)==162 and len(workers)==81,'Enrollment changed')
    return slots,checkpoints


def compare(slots):
    paired,contrasts={},{}
    byrock=defaultdict(list)
    for r in slots:
        if r['n']==96:
            byrock[r['specimen'],r['method']].append(r)
    comparisons=[]
    for (s,m),group in byrock.items():
        ok=len(group)==3 and all(r['verdict']=='qualified' and r['monitor_status']=='OK' for r in group)
        paired[s,m]=median(r['seconds'] for r in group) if ok else None
    for a,b in CONTRASTS:
        ratios=[]
        for s in ROCKS:
            t1,t2=paired[s,a],paired[s,b]
            ratio=t1/t2 if t1 and t2 else None
            if ratio is not None:
                ratios.append(ratio)
            comparisons.append(dict(n=96,specimen=s,numerator=a,denominator=b,
                                    numerator_seconds=t1,denominator_seconds=t2,ratio=ratio,
                                    change_pct=None if ratio is None else 100*(ratio-1)))
        contrasts[a+'/'+b]=dict(**describe(ratios),complete=len(ratios)==9,
                                 below_one=sum(x<1 for x in ratios),above_one=sum(x>1 for x in ratios))
    methods={}
    for method in d.METHODS:
        group=[r for r in slots if r['method']==method and r['n']==96 and r['verdict']=='qualified']
        methods[method]=dict(qualified=len(group),enrolled=27,seconds=describe(r['seconds'] for r in group),
            iterations=describe(r['iterations'] for r in group),certifications=describe(r['certifications'] for r in group),
            stage_medians={k:median(r[k+'_seconds'] for r in group) if group else None for k in STAGES})
    triggers=[r for r in slots if r['method']=='deferred' and r['trigger_step'] is not None]
    extra_steps=[r['iterations']-r['trigger_step'] for r in triggers if r['verdict']=='qualified']
    return comparisons,contrasts,methods,dict(enrolled=27,triggered=len(triggers),passed_immediately=extra_steps.count(0),
                                           additional_steps=describe(extra_steps))


def trajectory_tables(packs):
    trajectory,passages,tightness=[],[],[]
    for (n,s),pack in sorted(packs.items()):
        rows=pack['rows']
        key=dict(n=n,specimen=s)
        for row in rows:
            item=dict(**key,step=row['step'],target=TARGET,**{b:q(row,b) for b in BOUNDS},
                error_lo=max(f['lower'] for f in row['flux'].values()),
                error_hi=max(f['upper'] for f in row['flux'].values()),
                error_nominal=max(f['nominal'] for f in row['flux'].values()),
                **{k:row[k] for k in ('P','Q','S','T','epsilon_z','extra','relative_residual','solution_sha256')})
            trajectory.append(item)
        stops={b:first(rows,lambda t:q(t,b)<=TARGET) for b in BOUNDS}
        confirmed=first(rows,lambda t:all(f['upper']<=TARGET and f['uncertainty']<=.05*TARGET
                                         for f in t['flux'].values()))
        possible=first(rows,lambda t:all(f['lower']<=TARGET for f in t['flux'].values()))
        gaps={b+'_lag':k-confirmed if k and confirmed else None for b,k in stops.items()}
        t=rows[stops['b1']-1] if stops['b1'] else None
        passages.append(dict(**key,**stops,confirmed=confirmed,possible=possible,**gaps,
            norm_gain=q(t,'b2')/q(t,'babs') if t else None,
            sign_gain=q(t,'babs')/q(t,'b1') if t else None,
            total_gain=q(t,'b2')/q(t,'b1') if t else None,
            b1_over_b2=q(t,'b1')/q(t,'b2') if t else None,
            sign_steps=stops['babs']-stops['b1'] if t and stops['babs'] else None,
            total_steps=stops['b2']-stops['b1'] if t and stops['b2'] else None))
        for b,k in stops.items():
            if not k:
                continue
            r=rows[k-1]
            for j in WINDOWS:
                f=r['flux'][j]
                v=r[b][j]
                tightness.append(dict(**key,bound=b,outlet=j,step=k,value=v,
                    **f,nominal_ratio=v/f['nominal'] if f['nominal'] else math.inf,
                    ratio_lower=math.nextafter(v/f['upper'],-math.inf) if f['upper'] else math.inf,
                    ratio_upper=math.nextafter(v/f['lower'],math.inf) if f['lower'] else math.inf))
    return trajectory,passages,tightness


def by_grid(passages,tightness):
    grids={}
    for n in GRIDS:
        p=[r for r in passages if r['n']==n]
        rec={k:describe(r[k] for r in p if r[k] is not None)
             for k in ('possible','confirmed',*BOUNDS,'b1_lag','babs_lag','b2_lag','sign_steps','total_steps',
                       'norm_gain','sign_gain','total_gain','b1_over_b2')}
        rec.update(sign_earlier=sum((r['sign_steps'] or 0)>0 for r in p),
                   total_earlier=sum((r['total_steps'] or 0)>0 for r in p),
                   ambiguous_passages=sum(r['possible']!=r['confirmed'] for r in p),
                   tightness={})
        for b in BOUNDS:
            t=[r for r in tightness if r['n']==n and r['bound']==b]
            nominal=describe(r['nominal_ratio'] for r in t)
            rec['tightness'][b]=dict(enrolled=18,observed=len(t),
                nominal={k:'inf' if v is not None and math.isinf(v) else v for k,v in nominal.items()},
                median_lower=interval_summary([r['ratio_lower'] for r in t],-math.inf),
                median_upper=interval_summary([r['ratio_upper'] for r in t],math.inf),
                finite_upper=sum(math.isfinite(r['ratio_upper']) for r in t))
        grids[n]=rec
    return grids


def write_tables(dest,reg,rid,workers,raw,packs,matched):
    slots,checks=attempts(reg,workers,raw)
    pairs,contrasts,methods,deferred=compare(slots)
    trajectory,passages,tightness=trajectory_tables(packs)
    tables={'attempts':slots,'checkpoints':checks,'paired':pairs,'trajectories':trajectory,
            'passages':passages,'tightness_intervals':tightness}
    for name,rows in tables.items():
        if rows:
            io.save_csv(dest/(name+'.csv'),rows)
    summary=dict(registration_sha256=rid,source_commit=reg['source_commit'],slots=len(slots),
        workers=len(workers),worker_status=dict(Counter(w['status'] for w in workers)),
        worker_seconds=sum(w['wall_seconds'] for w in workers),
        max_worker_seconds=max(w['wall_seconds'] for w in workers),
        peak_rss_bytes=max(w['peak_rss_bytes'] or 0 for w in workers),
        qualification=dict(Counter(r['verdict'] for r in slots)),replayed=len(packs),
        replay_seconds=sum(p['replay_seconds'] for p in packs.values()),
        matched_first_repeat=matched,trajectory_points=len(trajectory),methods=methods,
        contrasts=contrasts,deferred=deferred,diagnostics=by_grid(passages,tightness),
        csv_sha256={x.name:io.sha(x) for x in sorted(dest.glob('*.csv'))})
    io.write_new(dest/'summary.json',summary)
