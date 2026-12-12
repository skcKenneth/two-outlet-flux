"""Cold PCG policies and separate, untimed common-iterate comparisons.

The target is the *stored* binary64 CSR system. The wall comparison uses
the exact sum of its stored positive face conductances only in the proof.
Assumptions: round to nearest, gradual underflow, no overflow, and binary64
sum/product reductions (including FMA and arbitrary reduction trees).
"""

import math
from time import perf_counter

import numpy as np
import pyamg  # Load the backend before starting any cold policy clock.
from scipy.linalg.blas import dnrm2

from solver import fv, policies


U = 2.0 ** -53
TINY = float(np.finfo(np.float64).tiny)
RTOL = 1.e-10
METHODS = ("fixed10", "b1", "deferred", "adjoint")


def _up(x):
    y = math.nextafter(float(x), math.inf)
    if not math.isfinite(y) or x < 0:
        raise ArithmeticError("Invalid nonnegative enclosure")
    return y


def _gamma(k):
    ku = k * U
    if not 0 <= ku < .25:
        raise ArithmeticError("Unsupported reduction length")
    return _up(ku / (1. - ku))


def _margin(g):
    return math.nextafter(1. - g, 0.)


def _sum_upper(values):
    """Upper enclosure for a nonnegative sum, including its reduction error."""
    n = values.size
    approx = float(np.sum(values, dtype=np.float64))
    return _up(_up(approx + (2*n + 4)*TINY) / _margin(_gamma(2*n + 2)))


def _norm_upper(v):
    """Scale before squaring. Bound both the scaled dot and scaling divisions."""
    scale = float(np.max(np.abs(v), initial=0.))
    if scale == 0:
        return 0.
    if not math.isfinite(scale):
        raise ArithmeticError("Nonfinite vector in norm")
    scaled = v / scale
    n = v.size
    ss = _up(_up(float(np.dot(scaled, scaled)) + (2*n+4)*TINY)
             / _margin(_gamma(2*n+2)))
    norm = _up(_up(_up(math.sqrt(ss)) + n*TINY) / _margin(U))
    return _up(scale * norm)


def _dot(left, right, abs_left):
    """A computed dot and its error using a rounded absolute-product majorant."""
    n = left.size
    value = float(np.dot(left, right))
    if not math.isfinite(value):
        raise ArithmeticError("Nonfinite delivered flux or projection")
    magnitude = float(np.dot(abs_left, np.abs(right)))
    g = _gamma(2*n + 2)
    # Both dot errors are <= g * exact_absolute_sum + underflow.
    err = _up(_up(_up(g*magnitude) + (2*n + 4)*TINY) / _margin(g))
    return value, err


class ResidualGuard:
    """Componentwise error of b-Ax given the already computed residual."""

    def __init__(self, A):
        if A.format != "csr" or A.dtype != np.float64:
            raise TypeError("Expected the stored binary64 CSR matrix")
        self.magnitude = abs(A)
        q = int(np.diff(A.indptr).max())
        g = _gamma(2*q + 4)
        # A computed magnitude M bounds the residual rounding by
        # (g*M + (2q+6)*TINY)/(1-g). Preinflate for the two final vector
        # operations, allowing an extra TINY for each underflow.
        self.factor = _up(_up(g / _margin(g)) * (1. + 8*U))
        self.pad = _up(_up((2*q + 10)*TINY / _margin(g)) * (1. + 8*U))

    def rho(self, rhs, x):
        magnitude = self.magnitude @ np.abs(x)
        magnitude += np.abs(rhs)
        magnitude *= self.factor
        magnitude += self.pad
        return magnitude


def _outlets(system):
    support = {}
    for name, c in system.goals.items():
        idx = np.flatnonzero(c)
        weights = c[idx]
        n = system.n
        if (not idx.size or np.any(idx % n != n - 1)
                or not np.all((weights > 0.) & (weights <= system.right.ravel()[idx // n]))):
            raise ValueError("Output outside the nonnegative cold-wall class")
        support[name] = idx, weights
    if not support:
        raise ValueError("No outlets")
    return support


def _deliver(outlets, x):
    delivered, errors = {}, {}
    for name, (idx, weights) in outlets.items():
        delivered[name], errors[name] = _dot(weights, x[idx], weights)
    return delivered, errors


def _with_delivery(common, errors):
    return {name: _up(common + delta) for name, delta in errors.items()}


def _sensitivity(system):
    eta, lower = system.diagonal_allowance, system.lambda_lower
    if not (0 <= eta < math.inf and 0 < lower < math.inf):
        raise ArithmeticError("Invalid stored-matrix perturbation or spectral bound")
    return _up(_up(math.sqrt(system.b.size)) * _up(eta / lower))


def _signed(r, rho, eps_z, errors):
    """P and Q are upward enclosures. Their upward sum also encloses S."""
    positive = _sum_upper(np.maximum(r, 0.))
    negative = _sum_upper(np.maximum(-r, 0.))
    S = _up(positive + negative)
    T = _sum_upper(rho)
    extra = _up(T + _up(eps_z * _up(S + T)))
    return dict(P=positive, Q=negative, S=S, T=T, epsilon_z=eps_z, extra=extra,
                b1=_with_delivery(_up(max(positive, negative) + extra), errors))


def _euclidean(system, r, rho, errors):
    scale = _up(_up(math.sqrt(r.size)) *
                _up(1. + _up(system.diagonal_allowance / system.lambda_lower)))
    rr = _up(_norm_upper(r) + _norm_upper(rho))
    return _with_delivery(_up(scale * rr), errors)


def _project(duals, lower, r, rho, errors):
    allowance = _norm_upper(rho)
    rr = _up(_norm_upper(r) + allowance)
    bounds, detail = {}, {}
    for name, (z, abs_z, norm, defect) in duals.items():
        projection, rounding = _dot(z, r, abs_z)
        residual_error = _up(norm * allowance)
        remainder = _up(_up(rr * defect) / lower)
        common = _up(_up(abs(projection) + rounding) + _up(residual_error + remainder))
        bounds[name] = _up(common + errors[name])
        detail[name] = dict(projection=projection, projection_roundoff=rounding,
                            residual_roundoff=residual_error, dual_remainder=remainder)
    return dict(upper_bounds=bounds, projection_terms=detail, residual_upper=rr)


def _relative(residual, scale):
    value = dnrm2(residual) / scale
    if not math.isfinite(value):
        raise ArithmeticError("Nonfinite true residual")
    return value


def _iterate(A, rhs, precondition, maxiter, every_step, observe):
    """One uninterrupted recurrence. Only observe() recomputes true residuals."""
    x, r = np.zeros_like(rhs), rhs.copy()
    scale = dnrm2(rhs)
    if not 0. < scale < math.inf:
        return x, 0, "invalid_rhs"
    p, previous = None, 0.
    for step in range(1, maxiter + 1):
        z = precondition(r)
        rz = float(np.dot(r, z))
        if not 0. < rz < math.inf:
            return x, step-1, "preconditioner_breakdown"
        p = z.copy() if p is None else z + (rz / previous) * p
        q = A @ p
        curvature = float(np.dot(p, q))
        if not 0. < curvature < math.inf:
            return x, step-1, "curvature_breakdown"
        alpha = rz / curvature
        x += alpha * p
        r -= alpha * q
        previous = rz
        if every_step() or step % 5 == 0 or step == maxiter or dnrm2(r)/scale <= RTOL:
            if observe(step, x, scale):
                return x, step, "accepted"
    return x, maxiter, "maxiter"


def _dual(system, goal, precondition, maxiter, guard):
    """Reuse the true residual of the accepted dual gate to bound its defect."""
    records = []
    last = None

    def check(step, z, scale):
        nonlocal last
        last = goal - system.A @ z
        relative = _relative(last, scale)
        records.append(dict(step=step, relative_residual=relative, accepted=relative <= RTOL))
        return relative <= RTOL

    start = perf_counter()
    z, count, status = _iterate(system.A, goal, precondition, maxiter, lambda: False, check)
    seconds = perf_counter() - start
    row = dict(status=status, iterations=count, checkpoints=records, seconds=seconds)
    if status != "accepted":
        return row, None
    defect = _up(_norm_upper(last) + _norm_upper(guard.rho(goal, z)))
    row["defect_upper"] = defect
    return row, (z, np.abs(z), _norm_upper(z), defect)


def _validate(target, maxiter):
    if not (0 < target < math.inf and isinstance(maxiter, int) and maxiter > 0):
        raise ValueError("Expected positive finite budget and positive iteration cap")


def cold(field, method, target=2.5e-6, maxiter=250):
    """Measure assembly through delivery. No oracle or replay work enters here."""
    _validate(target, maxiter)
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    start = perf_counter()
    system = fv.assemble(field)
    assembled = perf_counter()
    preconditioner, metadata = policies.amg(system.A)
    precondition = preconditioner.matvec
    outlets = _outlets(system)
    setup = perf_counter()
    guard = ResidualGuard(system.A) if method in ("b1", "adjoint") else None
    eps_z = _sensitivity(system) if method == "b1" else None
    adjoint, duals = {}, {}
    adjoint_seconds = 0.
    status = "ready"
    if method == "adjoint":
        for name, goal in system.goals.items():
            record, dual = _dual(system, goal, precondition, maxiter, guard)
            adjoint_seconds += record["seconds"]
            adjoint[name] = record
            if dual is None:
                status = "dual_" + record["status"]
                break
            duals[name] = dual

    trigger_step = None
    checkpoints = []
    check_seconds = delivery_seconds = 0.
    delivered = {}

    def every_step():
        return method in ("b1", "adjoint") or trigger_step is not None

    def observe(step, x, scale):
        nonlocal trigger_step, guard, eps_z, check_seconds, delivery_seconds, delivered
        mark = perf_counter()
        r = system.b - system.A @ x
        row = dict(step=step, relative_residual=None, accepted=False)
        if not every_step():
            relative = _relative(r, scale)
            row["relative_residual"] = relative
            if relative <= RTOL:
                trigger_step = step
                if method == "deferred":
                    guard, eps_z = ResidualGuard(system.A), _sensitivity(system)
                else:
                    row["accepted"] = True
        if guard is not None:
            rho = guard.rho(system.b, x)
            before = perf_counter()
            candidate, errors = _deliver(outlets, x)
            spent = perf_counter() - before
            row["delivery_roundoff"] = errors
            if method == "adjoint":
                row.update(_project(duals, system.lambda_lower, r, rho, errors))
            else:
                row.update(_signed(r, rho, eps_z, errors))
                row["upper_bounds"] = row.pop("b1")
            row["accepted"] = max(row["upper_bounds"].values()) <= target
            if row["accepted"]:
                delivered, delivery_seconds = candidate, spent
        checkpoints.append(row)
        check_seconds += perf_counter() - mark
        return row["accepted"]

    before_primal = perf_counter()
    x, iterations = None, 0
    if status == "ready":
        x, iterations, status = _iterate(system.A, system.b, precondition, maxiter,
                                         every_step, observe)
        if method == "deferred" and status == "maxiter" and trigger_step is None:
            status = "no_trigger"
    after_primal = perf_counter()
    # The last accepted dot products are the delivered values. Unsuccessful
    # checks (including their outlet sums) stay charged to the monitor.
    monitor = before_primal - setup - adjoint_seconds + check_seconds - delivery_seconds
    if status == "accepted" and method == "fixed10":
        delivered = {k: float(np.dot(weights, x[idx])) for k, (idx, weights) in outlets.items()}
        if not all(map(math.isfinite, delivered.values())):
            raise ArithmeticError("Nonfinite fixed-policy output")
        delivery_seconds = perf_counter() - after_primal
    finished = perf_counter()
    terminal = checkpoints[-1] if checkpoints and checkpoints[-1]["step"] == iterations else {}
    result = dict(method=method, status=status, iterations=iterations, delivered=delivered,
                  upper_bounds=terminal.get("upper_bounds", {}), trigger_step=trigger_step,
                  checkpoints=checkpoints, adjoint=adjoint, solver_setup=metadata,
                  assembly_seconds=assembled-start, setup_seconds=setup-assembled,
                  monitor_seconds=monitor, delivery_seconds=delivery_seconds,
                  primal_seconds=after_primal-before_primal-check_seconds,
                  adjoint_seconds=adjoint_seconds, total_seconds=finished-start,
                  seconds=finished-start)
    return system, x, result


def trace(field, target=2.5e-6, maxiter=250, on_step=None, min_steps=0):
    """Untimed replay. The callback may annotate a row, never change the iterate."""
    _validate(target, maxiter)
    if not isinstance(min_steps, int) or not 0 <= min_steps <= maxiter:
        raise ValueError("Invalid minimum replay length")
    system = fv.assemble(field)
    preconditioner, _ = policies.amg(system.A)
    guard, eps_z = ResidualGuard(system.A), _sensitivity(system)
    outlets = _outlets(system)
    rows, passed = [], set()

    def observe(step, x, scale):
        r = system.b - system.A @ x
        rho = guard.rho(system.b, x)
        delivered, errors = _deliver(outlets, x)
        row = _signed(r, rho, eps_z, errors)
        row.update(step=step, relative_residual=_relative(r, scale), delivered=delivered,
                   delivery_roundoff=errors, solution_sha256=fv.array_hash(x),
                   babs=_with_delivery(_up(row["S"] + row["extra"]), errors),
                   b2=_euclidean(system, r, rho, errors))
        for key in ("b1", "babs", "b2"):
            if max(row[key].values()) <= target:
                passed.add(key)
        if on_step is not None:
            view = x.view()
            view.flags.writeable = False
            on_step(system, view, row)
        rows.append(row)
        return len(passed) == 3 and step >= min_steps

    x, _, status = _iterate(system.A, system.b, preconditioner.matvec, maxiter,
                            lambda: True, observe)
    if status not in ("accepted", "maxiter"):
        raise ArithmeticError(f"Replay failed: {status}")
    return system, x, rows
