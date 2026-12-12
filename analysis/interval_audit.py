"""Check reported bound/error ratios by exact division of binary64 inputs."""
from pathlib import Path
import json, csv, math, argparse, statistics
from fractions import Fraction as F
from collections import defaultdict


def check(ok,label):
    if not ok:
        raise ArithmeticError(label)


def audit(root, results):
    summary=json.loads((results/'summary.json').read_bytes())
    data=defaultdict(list)
    with (results/'tightness_intervals.csv').open(encoding='utf8',newline='') as f:
        records=list(csv.DictReader(f))
    idx={(r['n'],r['specimen'],r['bound'],r['outlet']):r for r in records}
    check(len(idx)==len(records)==162,'expected one row per output per case and rule')
    reg=json.loads((root/'registration.json').read_bytes())
    for g in reg['schedule']:
        if g['repeat']!=1:
            continue
        rows=json.loads((root/'replay'/(g['id']+'.json')).read_bytes())['rows']
        n,s=str(g['n']),g['specimen']
        for b in ('b1','babs','b2'):
            t=next(z for z in rows if max(z[b].values())<=2.5e-6)
            for j in ('lower','upper'):
                key=(n,s,b,j)
                a=idx.pop(key)
                v=t[b][j]
                f=t['flux'][j]
                check(int(a['step'])==t['step'] and float(a['value'])==v and
                      all(float(a[k])==u for k,u in f.items()),key)
                def ratio(x):
                    return F(v)/F(x) if x else math.inf
                lo,hi,nom=[ratio(f[k]) for k in ('upper','lower','nominal')]
                l,h,c=[float(a[k]) for k in ('ratio_lower','ratio_upper','nominal_ratio')]
                check(0<=l<=lo<=nom<=hi<=h and c==float(nom) and
                      math.isinf(h)==(f['lower']==0),key)
                data[n,b].append((lo,hi,c))
    check(not idx and len(data)==9,'unexpected grouping')
    report={}
    for (n,b),triples in sorted(data.items()):
        d=summary['diagnostics'][n]['tightness'][b]
        lo,hi,nom=(statistics.median(x) for x in zip(*triples))
        finite=sum(not math.isinf(t[1]) for t in triples)
        check(18==len(triples)==d['observed'] and float(d['median_lower'])<=lo and
              hi<=float(d['median_upper']) and math.isinf(hi)==math.isinf(float(d['median_upper']))
              and float(d['nominal']['median'])==nom and finite==d['finite_upper'],(n,b))
        report[n+'_'+b]=dict(finite_upper=finite,observed=len(triples))
    return dict(status='PASS',rows=len(records),groups=report,registration=summary['registration_sha256'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--campaign',type=Path,default=Path('campaign'))
    p.add_argument('--results',type=Path,default=Path('campaign/results'))
    p.add_argument('--out',type=Path,default=Path('campaign/qa/intervals.json'))
    args=p.parse_args()
    result=audit(args.campaign,args.results)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2,sort_keys=True)
    print('PASS',result['rows'],'output intervals,',len(result['groups']),'median enclosures')
