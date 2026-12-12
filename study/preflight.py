"""Check the real entry point at an out-of-schedule 48³ specimen."""
import cProfile
from pathlib import Path
from statistics import median
import pstats
import io
import sys

from study import support, design


def main(dest):
    env = design.runtime()
    from study import numerics
    from study.reference import field_from_archive
    from solver.fv import array_hash
    # Use the measured rock geometry, but a level absent from the registered run.
    field = field_from_archive(design.ROOT/'data/sources/S1.7z',48)
    results = []
    for method in design.METHODS:
        _,x,row = numerics.cold(field,method)
        if row['status']!='accepted':
            raise ArithmeticError('Smoke failed: '+method)
        results.append({**{k:row[k] for k in ('method','status','iterations','seconds','monitor_seconds','trigger_step')},
                        'solution_sha256':array_hash(x)})
    profile = cProfile.Profile()
    profile.enable()
    timings = [numerics.cold(field,'b1')[2] for _ in range(3)]
    profile.disable()
    assert all(r['status']=='accepted' for r in timings)
    out = io.StringIO()
    pstats.Stats(profile,stream=out).strip_dirs().sort_stats('time').print_stats(28)
    print(out.getvalue())
    ratio=median(r['monitor_seconds']/r['seconds'] for r in timings)
    report=dict(utc=support.utc(),specimen='S1',n=48,environment=env,cold_smoke=results,
                profile_stats=out.getvalue(),median_monitor_fraction=ratio,
                sources=design.source_hashes(),profiled_seconds=[r['seconds'] for r in timings])
    print('Median monitor share',ratio)
    support.write_new(dest,report)


if __name__=='__main__':
    main(Path(sys.argv[1]))
