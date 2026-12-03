"""Fixed true-residual policy on the same FP64 recurrence used by the certificate."""
from time import perf_counter

import numpy as np

from .certificate import _pcg, dot_with_error


def fixed_policy(A, b, goals, apply, rtol):
    """Return a timed primal solve and the two delivered fluxes, without a reference."""
    start = perf_counter()
    if A.format != 'csr' or A.dtype != np.float64 or b.dtype != np.float64:
        raise ValueError('Fixed PCG requires the stored FP64 CSR system')
    if not np.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError('Expected a positive relative residual tolerance below one')
    supports = {name: np.flatnonzero(c) for name,c in goals.items()}
    weights = {name: c[supports[name]] for name,c in goals.items()}
    checks = []
    monitoring = 0.

    def observe(step, candidate, rho):
        nonlocal monitoring
        mark = perf_counter()
        checks.append({'step':step, 'relative_residual':rho})
        accepted = rho <= rtol
        monitoring += perf_counter()-mark
        return accepted

    mark = perf_counter()
    x, iterations, status = _pcg(A, b, apply, 5000, 5, rtol, observe, None)
    primal = perf_counter()-mark-monitoring
    mark = perf_counter()
    delivered = {name: dot_with_error(weights[name], x[idx])[0] for name,idx in supports.items()}
    delivery = perf_counter()-mark
    return dict(x=x, accepted=status=='accepted', status=status, iterations=iterations,
                checks=checks, adjoint={}, delivered=delivered, times=dict(
                    primal_seconds=primal, monitor_seconds=monitoring, delivery_seconds=delivery,
                    adjoint_seconds=0., oracle_scoring_seconds=0., total_seconds=perf_counter()-start))
