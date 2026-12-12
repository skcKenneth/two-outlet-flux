"""One uninterrupted, untimed path at each of 27 grids/specimens."""
import numpy as np

from study import design as d
from solver import fv,reference
from study.reference import offline_score,field_from_archive,reference_files


def compute(data,out,group,reg,rid,raw,numerics):
    key=d.reference_key(group)
    if (out/'fields'/(key+'.npy')).exists():
        field,xref,ref,ids=d.inputs(data,out,group,reg['reference_inputs'])
    else:
        field=field_from_archive(data/'sources'/(group['specimen']+'.7z'),group['n'])
        xref,ref,ids=reference_files(data/'references',reg['reference_inputs'],group,field)
    latest=max(raw[group['id'],m].get('iterations',0) or 0 for m in group['methods'])

    def score(system,x,row):
        # Match the subtraction allowance of the independent scorer. Scoring every
        # flux checkpoint needs no energy pass over all volume faces.
        row['flux']={}
        for name,y in row['delivered'].items():
            v=ref['flux'][name]
            nominal=abs(y-v['J_ref'])
            dr=reference.up(v['delta']+reference.up(reference.EPS*(abs(y)+abs(v['J_ref']))))
            row['flux'][name]=dict(nominal=nominal,uncertainty=dr,
                lower=max(0.,float(np.nextafter(nominal-dr,-np.inf))),
                upper=reference.up(nominal+dr))
        if row['step']==latest:
            independently=offline_score(system,x,row['delivered'],xref,ref)['flux']
            if not all(row['flux'][j][k]==v for j in d.WINDOWS for k,v in independently[j].items()):
                raise ArithmeticError('Offline scoring mismatch')

    s,_,rows=numerics.trace(field,target=d.TARGET,maxiter=d.CAP,on_step=score,min_steps=latest)
    if s.signature()!=ids['system_sha256']:
        raise ArithmeticError('Replay reconstructed the wrong system')
    return dict(registration=rid,group=group['id'],rows=rows,**ids)
