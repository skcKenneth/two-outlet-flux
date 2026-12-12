"""Integrity and interval tests with synthetic scalars, never measured rows."""
from copy import deepcopy
import math
import unittest

from analysis.summarize import compare, interval_summary
from analysis.evidence import check_trace
from study.design import ROCKS,METHODS


class Reporting(unittest.TestCase):
    def test_pairing_before_aggregation_and_censoring(self):
        # One rock's paired ratio must not be recoverable from pooled medians.
        rows=[]
        for i,s in enumerate(ROCKS):
            scale=(1,2,3,4,5,6,7,8,9)[i]
            ratio=(1,2,3,4,9,8,7,6,5)[i]
            for r in range(3):
                for m in METHODS:
                    v=scale*(ratio if m=='deferred' else 1)
                    rows.append(dict(n=96,specimen=s,method=m,repeat=r+1,
                        seconds=.1*v,iterations=10,certifications=1,trigger_step=10,
                        monitor_status='OK',verdict='qualified',assembly_seconds=.01,setup_seconds=.01,
                        primal_seconds=.01,monitor_seconds=.01,delivery_seconds=.01,adjoint_seconds=0.))
        _,out,_,_=compare(rows)
        self.assertAlmostEqual(out['deferred/b1']['median'],5.)
        rows[1]['verdict']='unresolved_reference'
        paired,out,_,_=compare(rows)
        self.assertFalse(out['deferred/b1']['complete'])
        self.assertEqual(out['deferred/b1']['n'],8)
        self.assertEqual(len(paired),54)
        self.assertIsNone(paired[0]['ratio'])
        self.assertEqual(out['deferred/adjoint']['n'],9)

    def test_zero_denominators_are_not_dropped(self):
        values=[5.]*9+[math.inf]*9
        self.assertEqual(interval_summary(values,math.inf),'inf')
        values[9]=11.
        self.assertAlmostEqual(interval_summary(values,math.inf),8.)

    def test_coincident_steps_do_not_excuse_a_wrong_solution(self):
        bounds={'lower':1.e-7,'upper':1.e-7}
        delivered={'lower':10.,'upper':11.}
        flux={k:dict(lower=0.,nominal=1.e-9,upper=1.e-8) for k in bounds}
        g=dict(id='unit',methods=['b1'])
        raw={('unit','b1'):dict(status='accepted',x_sha256='a',iterations=1,
                                delivered=delivered,upper_bounds=bounds)}
        p=dict(registration='reg',group='unit',rows=[dict(step=1,solution_sha256='a',
               flux=flux,b1=bounds,babs=bounds,b2=bounds,delivered=delivered)])
        self.assertEqual(check_trace(g,p,raw,'reg'),1)
        bad=deepcopy(p)
        bad['rows'][0]['solution_sha256']='b'
        with self.assertRaisesRegex(ValueError,'mismatch'):
            check_trace(g,bad,raw,'reg')
        bad=deepcopy(p)
        bad['rows'][0]['flux']['lower'].update(lower=2.e-7,nominal=2.e-7,upper=3.e-7)
        with self.assertRaisesRegex(ValueError,'contradicted'):
            check_trace(g,bad,raw,'reg')
