"""Ordering, worker receipts and resume invariants. No enrolled specimen is solved."""
import unittest
from unittest.mock import patch
from pathlib import Path
from collections import Counter
import tempfile

from study import design as d, runner, support as io


class Design(unittest.TestCase):
    def test_orders(self):
        rows=d.schedule()
        self.assertEqual(len(set(r['id'] for r in rows)),81)
        self.assertEqual(Counter(m for r in rows for m in r['methods']),
                         dict(b1=81,fixed10=27,adjoint=27,deferred=27))
        orders=[r['methods'] for r in rows if r['n']==96]
        for col in zip(*orders,strict=True):
            self.assertEqual(sorted(Counter(col).values()),[6,7,7,7])
        pairs=Counter((x,y) for order in orders for x,y in zip(order,order[1:]))
        self.assertEqual(len(pairs),12)
        self.assertTrue(all(6<=n<=7 for n in pairs.values()))

    def test_atomic_censor_and_resume(self):
        g=d.schedule()[0]
        with tempfile.TemporaryDirectory(dir=d.ROOT) as temp:
            base=Path(temp)
            path=base/'monitor'/(g['id']+'.json')
            self.assertEqual(runner.supervise(base,None,g,'reg',d.LIMITS,0),0)
            self.assertEqual(io.read(path)['status'],'budget_censored')
            self.assertEqual(runner.supervise(base,None,g,'reg',d.LIMITS,300),0)
            with self.assertRaises(FileExistsError):
                io.write_new(path,{})
            with self.assertRaises(ValueError):
                runner.supervise(base,None,g,'wrong',d.LIMITS,300)
            self.assertEqual(io.read(path)['status'],'budget_censored')

    def test_worker(self):
        env=d.runtime()
        import numpy as np
        from solver import fv,reference
        field=np.ones((8,)*3)
        system=fv.assemble(field)
        x,ref=reference.build_reference(system)
        g=dict(id='synthetic',specimen='synthetic',n=8,methods=d.METHODS,repeat=1)
        reg=dict(reference_inputs={},source_commit='fixture',environment=env,environment_sha256=d.fingerprint(env))
        with tempfile.TemporaryDirectory(dir=d.ROOT) as temp:
            base=Path(temp)
            with patch.object(d,'inputs',return_value=(field,x,ref,dict(system_sha256=system.signature()))):
                runner.worker(base,None,reg,'test',g)
            for method in d.METHODS:
                row=io.read(base/'raw'/('synthetic_'+method+'.json'))
                self.assertEqual(row['status'],'accepted',row.get('detail'))
                self.assertLess(row['score']['energy_upper'],.001)
                self.assertEqual(row['case_sha256'],d.fingerprint(g))
