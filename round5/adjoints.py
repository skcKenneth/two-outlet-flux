"""Four dual-solve policies sharing one primal trajectory and one arithmetic guard."""
from time import perf_counter

import numpy as np

try:
    from round3.certificate import ResidualGuard, _pcg, dot_with_error, norm_upper, upper
    from round3.volume_reference import PUBLIC_TARGET
except ModuleNotFoundError as exc:
    if exc.name != "round3":
        raise
    # The compact companion exposes these same numerical kernels under solver/.
    from solver.certificate import ResidualGuard, _pcg, dot_with_error, norm_upper, upper
    from solver.reference import PUBLIC_TARGET

POLICIES = ("seq10", "seq8", "block8", "adaptive")
CAP = 5000


def scalar(A, rhs, apply, tolerance):
    return _pcg(A, rhs, apply, CAP, 5, tolerance,
                lambda step, x, rho: rho <= tolerance, None)


def gram_solve(matrix, rhs):
    gram = (matrix + matrix.T) * .5
    ev = np.linalg.eigvalsh(gram)
    if not np.all(np.isfinite(ev)) or ev[0] <= 64 * np.finfo(float).eps * ev[-1]:
        raise np.linalg.LinAlgError("rank-deficient block")
    return np.linalg.solve(gram, rhs)


def block(A, goals, apply):
    """Classical left-preconditioned block CG with block Galerkin steps."""
    B = np.column_stack(list(goals.values()))
    scales = np.linalg.norm(B, axis=0)
    X = np.zeros_like(B)
    R = B.copy()
    G = P = None
    for k in range(CAP + 1):
        native = np.linalg.norm(R, axis=0) / scales
        if k and (k % 5 == 0 or k == CAP or np.any(native <= 1e-8)):
            actual = np.linalg.norm(B - A @ X, axis=0) / scales
            if np.all(actual <= 1e-8):
                return X, dict(status="accepted", block_iterations=k, fallback_steps=[0, 0])
        if k == CAP:
            return X, dict(status="maxiter", block_iterations=k, fallback_steps=[0, 0])
        Z = np.column_stack([apply(np.ascontiguousarray(r)) for r in R.T])
        next_G = R.T @ Z
        try:
            P = Z if G is None else Z + P @ gram_solve(G, next_G)
            Q = A @ P
            alpha = gram_solve(P.T @ Q, next_G)
        except np.linalg.LinAlgError:
            steps = []
            for j in range(B.shape[1]):
                residual = B[:, j] - A @ np.ascontiguousarray(X[:, j])
                rho = np.linalg.norm(residual) / scales[j]
                if rho <= 1e-8:
                    steps.append(0)
                    continue
                delta, count, status = scalar(A, residual, apply, .5e-8/rho)
                X[:, j] += delta
                steps.append(count)
                if status != "accepted":
                    return X, dict(status="correction_"+status, block_iterations=k, fallback_steps=steps)
            actual = np.linalg.norm(B-A@X, axis=0)/scales
            status = "accepted" if np.all(actual <= 1e-8) else "correction_above_target"
            return X, dict(status=status, block_iterations=k, fallback_steps=steps,
                           fallback_reason="rank_loss")
        X += P @ alpha
        R -= Q @ alpha
        G = next_G


def dual_info(guard, goal, z):
    _, defect, _ = guard.evaluate(goal, z)
    return z, np.abs(z), norm_upper(z), defect


def one_bound(dual, residual, rr, dr, lower, delivery_error):
    z, az, zn, rz = dual
    projection, dot_error = dot_with_error(z, residual, az)
    remainder = upper(rz * rr / lower)
    bound = upper(abs(projection) + dot_error + zn*dr + remainder + delivery_error)
    return dict(upper=bound, projection=projection, projection_roundoff=dot_error,
                residual_roundoff=upper(zn*dr), dual_remainder=remainder, delivery_roundoff=delivery_error)


def certificate(system, apply, policy):
    A, b, goals, lower = system.A, system.b, system.goals, system.lambda_lower
    if policy not in POLICIES:
        raise ValueError(policy)
    t = perf_counter()
    guard = ResidualGuard(A)
    support = {j: np.flatnonzero(c) for j, c in goals.items()}
    weights = {j: c[support[j]] for j, c in goals.items()}
    monitor = perf_counter()-t
    dual_seconds = 0.
    info, adjoints, history = {}, {}, []
    t = perf_counter()
    vectors = {}
    if policy == "block8":
        X, stats = block(A, goals, apply)
        for i, j in enumerate(goals):
            vectors[j] = np.ascontiguousarray(X[:, i])
            adjoints[j] = dict(stats)
    else:
        tol = {"seq10":1e-10, "seq8":1e-8, "adaptive":1e-4}[policy]
        for j, c in goals.items():
            z, k, status = scalar(A, c, apply, tol)
            adjoints[j] = dict(iterations=k, status=status, corrections=[])
            vectors[j] = z
    dual_seconds += perf_counter()-t
    for j in goals:
        if adjoints[j]["status"] != "accepted":
            return None, dict(status="dual_"+adjoints[j]["status"], adjoints=adjoints, checks=[],
                              dual_seconds=dual_seconds, monitor_seconds=monitor,
                              primal_seconds=0., delivery_seconds=0.)
    t = perf_counter()
    for j, c in goals.items():
        info[j] = dual_info(guard, c, vectors[j])
        adjoints[j]["initial_defect_upper"] = info[j][3]
    monitor += perf_counter()-t

    def observe(step, x, rho):
        nonlocal monitor, dual_seconds
        check_start = perf_counter()
        correction_seconds = 0.
        residual, rr, dr = guard.evaluate(b, x)
        row = dict(step=step, relative_residual=rho, bounds={}, delivered={})
        for j, c in goals.items():
            value, dv = dot_with_error(weights[j], x[support[j]])
            terms = one_bound(info[j], residual, rr, dr, lower, dv)
            if policy == "adaptive" and terms["upper"] > PUBLIC_TARGET:
                base = abs(terms["projection"])+terms["projection_roundoff"]+terms["residual_roundoff"]+dv
                headroom = PUBLIC_TARGET-base
                if headroom > 0 and rr > 0:
                    start = perf_counter()
                    z = info[j][0]
                    defect = c - A@z
                    norm = np.linalg.norm(defect)
                    wanted = .5*headroom*lower/rr
                    if norm > wanted > 0:
                        dz, count, status = scalar(A, defect, apply, wanted/norm)
                        candidate = dual_info(guard, c, z+dz)
                        used = candidate[3] < info[j][3]
                        if used:
                            info[j] = candidate
                        adjoints[j]["corrections"].append(dict(step=step, iterations=count, status=status,
                            requested_defect=wanted, attained_defect=candidate[3], used=bool(used)))
                    correction_seconds += perf_counter()-start
                    terms = one_bound(info[j], residual, rr, dr, lower, dv)
            row["bounds"][j] = terms
            row["delivered"][j] = value
        history.append(row)
        dual_seconds += correction_seconds
        monitor += perf_counter()-check_start-correction_seconds
        return all(v["upper"] <= PUBLIC_TARGET for v in row["bounds"].values())

    t = perf_counter()
    old_dual, old_monitor = dual_seconds, monitor
    x, k, status = _pcg(A, b, apply, CAP, 5, None, observe, None)
    primal = perf_counter()-t-(dual_seconds-old_dual)-(monitor-old_monitor)
    t = perf_counter()
    delivered = {j: dot_with_error(weights[j], x[indices])[0] for j, indices in support.items()}
    delivery = perf_counter()-t
    for j in goals:
        adjoints[j]["final_defect_upper"] = info[j][3]
    return x, dict(status=status, iterations=k, checks=history, delivered=delivered, adjoints=adjoints,
                   dual_seconds=dual_seconds, primal_seconds=primal, monitor_seconds=monitor,
                   delivery_seconds=delivery)
