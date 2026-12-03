"""Uninterrupted FP64 PCG and online linear-output certificates for stored CSR systems."""

import math
from time import perf_counter

import numpy as np


U = np.finfo(np.float64).eps / 2
TINY = np.finfo(np.float64).tiny


def gamma(operations):
    product = operations * U
    if product >= .25:
        raise ArithmeticError("unsupported rounding-error accumulation length")
    return product / (1 - product)


def upper(value):
    result = float(np.nextafter(value * (1 + 16 * U) + TINY, np.inf))
    if not math.isfinite(result):
        raise ArithmeticError("nonfinite bound")
    return result


def norm_upper(vector):
    scale = float(np.max(np.abs(vector), initial=0.))
    if scale == 0:
        return 0.
    return upper(scale * np.linalg.norm(vector / scale) / (1 - gamma(2 * vector.size + 8)))


def dot_with_error(left, right, abs_left=None):
    n = left.size
    value = float(np.dot(left, right))
    absolute = np.abs(left) if abs_left is None else abs_left
    absolute_sum = float(np.dot(absolute, np.abs(right)))
    g = gamma(2 * n + 2)
    err = upper((g * absolute_sum + (2 * n + 4) * TINY) / (1 - g))
    if not math.isfinite(value):
        raise ArithmeticError("nonfinite outlet or dual dot product")
    return value, err


class ResidualGuard:
    """Entrywise rounding bound for b-Ax using actual maximum CSR row width."""

    def __init__(self, matrix):
        self.matrix = matrix
        self.magnitude = abs(matrix)
        self.width = int(np.max(np.diff(matrix.indptr), initial=0))
        self.g = gamma(2 * self.width + 4)

    def evaluate(self, rhs, x):
        residual = rhs - self.matrix @ x
        magnitude = np.abs(rhs) + self.magnitude @ np.abs(x)
        # Each row has at most width products and width additions. Inflate the
        # computed positive majorant as well as its later norm evaluation.
        allowance = norm_upper((self.g * magnitude + (2*self.width+6)*TINY) / (1 - self.g))
        return residual, upper(norm_upper(residual) + allowance), allowance


def _pcg(A, b, precondition, maxiter, period, rtol, observe, stop):
    x = np.zeros_like(b)
    r = b.copy()
    scale = float(np.linalg.norm(b))
    if not math.isfinite(scale) or scale == 0:
        return x, 0, "invalid_rhs"
    p, previous = None, 0.
    for step in range(maxiter + 1):
        if stop is not None and stop():
            return x, step, "resource_limit"
        native = float(np.linalg.norm(r)) / scale
        scheduled = step > 0 and (step % period == 0 or step == maxiter)
        if scheduled or (rtol is not None and native <= rtol) or native == 0:
            rho = float(np.linalg.norm(b - A @ x)) / scale
            if not math.isfinite(rho):
                return x, step, "nonfinite_residual"
            if observe(step, x, rho):
                return x, step, "accepted"
            if native == 0:
                return x, step, "exact_recurrence_exhausted"
        if step == maxiter:
            break
        z = precondition(r)
        rz = float(np.dot(r, z))
        if not math.isfinite(rz) or rz <= 0:
            return x, step, "preconditioner_breakdown"
        p = z.copy() if p is None else z + (rz / previous) * p
        q = A @ p
        curvature = float(np.dot(p, q))
        if not math.isfinite(curvature) or curvature <= 0:
            return x, step, "curvature_breakdown"
        alpha = rz / curvature
        x += alpha * p
        r -= alpha * q
        previous = rz
    return x, maxiter, "maxiter"


def solve_policy(A, b, goals, lambda_lower, target, apply_preconditioner, policy, *,
                 period=5, maxiter=5000, dual_rtol=1e-10, stop=None, on_check=None,
                 return_dual_witnesses=False):
    """Caller assembles A and builds one fixed SPD preconditioner per cold run.

    An oracle callback is legal only with policy='oracle'. Its work is measured
    separately. Certificates and fixed policies never see reference vectors.
    lambda_lower is the caller's independently justified stored-operator bound.
    """
    started = perf_counter()
    if policy not in {'fixed6', 'fixed7', 'fixed8', 'certificate', 'oracle'}:
        raise ValueError('unknown policy')
    if (policy == 'oracle') != (on_check is not None):
        raise ValueError('only offline oracle runs may supply an oracle callback')
    if A.dtype != np.float64 or b.dtype != np.float64 or A.format != 'csr':
        raise ValueError('expected original FP64 CSR operator and FP64 right hand side')
    if A.shape != (b.size, b.size) or b.ndim != 1 or period < 1 or maxiter < 1 or dual_rtol <= 0:
        raise ValueError('invalid PCG input shape or stop configuration')
    targets = {j: float(target[j] if isinstance(target, dict) else target) for j in goals}
    if not goals or any(v.dtype != np.float64 or v.shape != b.shape for v in goals.values()):
        raise ValueError('expected nonempty FP64 goal vectors with the shape of b')
    if any(not math.isfinite(t) or t <= 0 for t in targets.values()):
        raise ValueError('invalid target')
    if policy == 'certificate' and (not math.isfinite(lambda_lower) or lambda_lower <= 0):
        raise ValueError('no positive certified eigenvalue lower bound')
    costs = dict(adjoint_seconds=0., primal_seconds=0., monitor_seconds=0., delivery_seconds=0., oracle_scoring_seconds=0.)
    checks, duals, adjoint = [], {}, {}
    x, iterations, status = None, 0, 'ready'
    rtol = {'fixed6': 1e-6, 'fixed7': 1e-7, 'fixed8': 1e-8}.get(policy)
    supports = {j: np.flatnonzero(c) for j, c in goals.items()}
    weights = {j: goals[j][idx] for j, idx in supports.items()}
    if policy == 'certificate':
        t = perf_counter()
        guard = ResidualGuard(A)
        costs['monitor_seconds'] += perf_counter() - t
        for j, goal in goals.items():
            t = perf_counter()
            z, count, dual_status = _pcg(A, goal, apply_preconditioner, maxiter, period, dual_rtol,
                                        lambda _, __, rho: rho <= dual_rtol, stop)
            costs['adjoint_seconds'] += perf_counter() - t
            adjoint[j] = dict(iterations=count, status=dual_status)
            if dual_status != 'accepted':
                status = 'dual_' + dual_status
                break
            t = perf_counter()
            _, defect, _ = guard.evaluate(goal, z)
            duals[j] = z, np.abs(z), norm_upper(z), defect
            adjoint[j]['defect_upper'] = defect
            costs['monitor_seconds'] += perf_counter() - t

    def observe(step, candidate, rho):
        t = perf_counter()
        row = {'step': step, 'relative_residual': rho}
        if policy == 'certificate':
            residual, primal_defect, allowance = guard.evaluate(b, candidate)
            bounds = {}
            for j, (z, abs_z, length, dual_defect) in duals.items():
                projection, dot_err = dot_with_error(z, residual, abs_z)
                _, output_err = dot_with_error(weights[j], candidate[supports[j]])
                remainder = upper(dual_defect * primal_defect / lambda_lower)
                bound = upper(abs(projection) + dot_err + length * allowance + remainder + output_err)
                bounds[j] = dict(upper=bound, dual_remainder=remainder, projection=projection,
                                 projection_roundoff=dot_err, residual_roundoff=upper(length * allowance),
                                 delivery_roundoff=output_err)
            row['bounds'] = bounds
            accepted = all(bounds[j]['upper'] <= threshold for j, threshold in targets.items())
        elif policy == 'oracle':
            accepted = bool(on_check(step, candidate))
        else:
            accepted = rho <= rtol
        checks.append(row)
        costs['oracle_scoring_seconds' if policy == 'oracle' else 'monitor_seconds'] += perf_counter() - t
        return accepted

    if status == 'ready':
        t = perf_counter()
        before = costs['monitor_seconds']
        x, iterations, status = _pcg(A, b, apply_preconditioner, maxiter, period, rtol, observe, stop)
        costs['primal_seconds'] = perf_counter() - t - (costs['monitor_seconds']-before) - costs['oracle_scoring_seconds']
    t = perf_counter()
    delivered = {j: dot_with_error(weights[j], x[idx])[0] for j, idx in supports.items()} if x is not None else {}
    costs['delivery_seconds'] = perf_counter() - t
    costs['total_seconds'] = perf_counter() - started
    result = dict(x=x, accepted=status=='accepted', status=status, iterations=iterations, checks=checks,
                  adjoint=adjoint, delivered=delivered, times=costs)
    if return_dual_witnesses:
        result['dual_vectors'] = {j: data[0] for j, data in duals.items()}
    return result
