"""Cold 3D solves with one guarded primal residual and no computed adjoints.

Let A0 sum the stored face weights exactly on the diagonal. Its connected
positive-weight stencil with Dirichlet faces obeys the maximum principle.
For each of the two outlet load vectors, 0 <= c <= A0 1 componentwise.
Therefore z0 = A0^{-1}c lies between zero and one. The stored matrix is
A = A0 + D, with ||D||_2 <= eta. Its adjoint satisfies
z = z0 - A^{-1}Dz0, hence ||z||_2 <= sqrt(m)(1+eta/lambda_lower).
Here m=N^3, and the lower bound belongs to the *stored* matrix. Thus
|c^T(A^{-1}b-x)| <= sqrt(m)(1+eta/lambda_lower)||b-Ax||_2.
Each delivered dot product also gets its own floating-point allowance.
"""

import math
from time import perf_counter

import numpy as np
import pyamg  # Import both native backends before any policy clock starts.
from cvxopt import cholmod, matrix

from solver import certificate, fv, policies


def harmonic_norm_bound(system):
    """Outward-rounded common dual norm bound for the two built-in volume goals."""
    eta, lower = system.diagonal_allowance, system.lambda_lower
    if not (math.isfinite(eta) and eta >= 0 and math.isfinite(lower) and lower > 0):
        raise ArithmeticError("Invalid stored-matrix perturbation or spectral bound")
    inflate = certificate.upper
    correction = inflate(1.0 + inflate(eta / lower))
    return inflate(inflate(math.sqrt(system.b.size)) * correction)


def _iterate(system, precondition, maxiter, fixed_rtol, observe):
    """The existing PCG recurrence with a single true-residual pass per checkpoint."""
    operator, rhs = system.A, system.b
    x, r = np.zeros_like(rhs), rhs.copy()
    scale = float(np.linalg.norm(rhs))
    if not math.isfinite(scale) or scale <= 0:
        return x, 0, "invalid_rhs"
    p, previous = None, None
    for step in range(maxiter + 1):
        native = float(np.linalg.norm(r)) / scale
        scheduled = step > 0 and (step % 5 == 0 or step == maxiter)
        if scheduled or (fixed_rtol is not None and native <= fixed_rtol) or native == 0:
            if observe(step, x, scale):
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
        q = operator @ p
        curvature = float(np.dot(p, q))
        if not math.isfinite(curvature) or curvature <= 0:
            return x, step, "curvature_breakdown"
        alpha = rz / curvature
        x += alpha * p
        r -= alpha * q
        previous = rz
    return x, maxiter, "maxiter"


def cold(field, method, target=2.5e-6, maxiter=250):
    """Time fresh assembly, solver setup, solve and delivery on the supplied field."""
    if method not in ("pcg", "direct", "fixed10"):
        raise ValueError(f"Unknown method: {method}")
    if not math.isfinite(target) or target <= 0 or maxiter < 1:
        raise ValueError("Expected a positive finite budget and a positive iteration cap")
    certified = method != "fixed10"
    start = perf_counter()
    system = fv.assemble(field)
    assembled = perf_counter()
    if method == "direct":
        factor, _ = policies.geometric_factor(system.A, system.n)
    else:
        preconditioner, _ = policies.amg(system.A)
    setup_done = perf_counter()
    outlets = {}
    for name, c in system.goals.items():
        idx = np.flatnonzero(c)
        outlets[name] = (idx, c[idx])
    guard = certificate.ResidualGuard(system.A) if certified else None
    norm_bound = harmonic_norm_bound(system) if certified else None
    checkpoints = []
    delivered = {}
    monitor_seconds = perf_counter() - setup_done

    def observe(step, x, rhs_norm):
        nonlocal monitor_seconds
        mark = perf_counter()
        if certified:
            residual, residual_upper, _ = guard.evaluate(system.b, x)
            rho = float(np.linalg.norm(residual)) / rhs_norm
            shared = certificate.upper(norm_bound * residual_upper)
            bounds, roundoff = {}, {}
            for name, (idx, weights) in outlets.items():
                delivered[name], roundoff[name] = certificate.dot_with_error(weights, x[idx])
                bounds[name] = certificate.upper(shared + roundoff[name])
            accepted = all(value <= target for value in bounds.values())
            if method == "direct":
                accepted = accepted and rho <= 1.e-8
            row = dict(residual_upper=residual_upper, upper_bounds=bounds,
                       delivery_roundoff=roundoff)
        else:
            rho = float(np.linalg.norm(system.b - system.A @ x)) / rhs_norm
            accepted = rho <= 1.e-10
            row = {}
        if not math.isfinite(rho):
            raise ArithmeticError("Nonfinite recomputed relative residual")
        row.update(step=step, relative_residual=rho, accepted=accepted)
        checkpoints.append(row)
        monitor_seconds += perf_counter() - mark
        return accepted

    if method == "direct":
        mark = perf_counter()
        solution = matrix(system.b)
        cholmod.solve(factor, solution)
        x = np.asarray(solution).reshape(-1)
        primal_seconds = perf_counter() - mark
        iterations = None
        accepted = observe(None, x, float(np.linalg.norm(system.b)))
        status = "accepted" if accepted else "gate_failure"
    else:
        monitor_before = monitor_seconds
        mark = perf_counter()
        x, iterations, status = _iterate(system, preconditioner.matvec, maxiter,
                                          None if certified else 1.e-10, observe)
        primal_seconds = perf_counter() - mark - (monitor_seconds - monitor_before)

    terminal = checkpoints[-1] if checkpoints and checkpoints[-1]["step"] == iterations else {}
    if not certified or not terminal:
        delivered = {name: certificate.dot_with_error(weights, x[idx])[0]
                     for name, (idx, weights) in outlets.items()}
    finished = perf_counter()
    result = dict(status=status, iterations=iterations, delivered=delivered,
                  upper_bounds=terminal.get("upper_bounds", {}), checkpoints=checkpoints,
                  seconds=finished-start, assembly_seconds=assembled-start,
                  setup_seconds=setup_done-assembled, primal_seconds=primal_seconds,
                  monitor_seconds=monitor_seconds, adjoint_seconds=0., dual_norm_upper=norm_bound)
    return system, x, result
