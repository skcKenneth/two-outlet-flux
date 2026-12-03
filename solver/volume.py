"""Solve a single measured volume with the paper's original 3D policies."""
import argparse
import json
from pathlib import Path
import sys

from threadpoolctl import threadpool_limits

from .inputs import volume_field
from .policies import physics_trial
from .reference import build_reference, score


def run(archive, grid, policy, verify, *, report_primary=False):
    specimen, field = volume_field(archive, grid)
    primary = {}

    def capture(system, result):
        primary.update(system=system, result=result)
        if report_primary:
            delivered = dict(stage='primary', specimen=specimen, grid=grid, policy=policy,
                             status=result['status'], delivered=result['delivered'],
                             cold_seconds=result['times']['total_seconds'])
            print(json.dumps(delivered, allow_nan=False), file=sys.stderr, flush=True)

    addon = physics_trial(field, policy, capture)
    system, result = primary['system'], primary['result']
    output = dict(specimen=specimen, grid=grid, policy=policy, status=result['status'],
                  system_sha256=system.signature(), iterations=result['iterations'],
                  delivered=result['delivered'], cold_seconds=result['times']['total_seconds'])
    if result['checks']:
        output['relative_residual'] = result['checks'][-1]['relative_residual']
    if policy == 'certificate' and result['accepted']:
        output['absolute_error_bounds'] = {j: row['upper'] for j, row in result['checks'][-1]['bounds'].items()}
    if addon is not None:
        output['factor_reuse_status'] = addon['status']
        if addon['status'] == 'complete':
            output['factor_reuse_accepted'] = addon['accepted']
            output['factor_reuse_bounds'] = {j: row['upper'] for j, row in addon['bounds'].items()}
            output['factor_reuse_seconds'] = addon['incremental_seconds']
    if verify and result['accepted']:
        xref, ref = build_reference(system)
        checked = score(system, result['x'], result['delivered'], xref, ref)
        output['independent_energy_upper'] = float(checked['energy_upper'])
        output['independent_flux_verdicts'] = {j: row['public'] for j, row in checked['flux'].items()}
        output['independently_qualified'] = bool(checked['energy_qualified'] and
                                                 all(v == 'pass' for v in output['independent_flux_verdicts'].values()))
    return output


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive', nargs='?', type=Path, help='Figshare S1.7z through S9.7z; default uses bundled S1 at 48 cubed')
    cli.add_argument('--grid', type=int, default=48, choices=(48, 64, 96))
    cli.add_argument('--policy', default='certificate', choices=('certificate', 'fixed8', 'fixed10', 'default', 'geometric'))
    cli.add_argument('--verify', action='store_true', help='Compute a separate same-grid reference and check both fluxes and the energy error')
    cli.add_argument('--limited-worker', action='store_true', help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.grid == 96 and args.policy in ('default', 'geometric') and not args.limited_worker:
        from .monitor import monitor
        raise SystemExit(monitor([sys.executable, '-m', 'solver.volume', *sys.argv[1:], '--limited-worker']))
    with threadpool_limits(limits=1):
        outcome = run(args.archive, args.grid, args.policy, args.verify, report_primary=args.limited_worker)
    print(json.dumps(outcome, indent=2, allow_nan=False))
    if outcome['status'] != 'accepted':
        raise SystemExit(1)
