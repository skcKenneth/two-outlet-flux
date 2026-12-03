"""Cold AMG-PCG and sparse Cholesky policies on a single sandstone volume."""
import hashlib
import time
from time import perf_counter

import numpy as np
from scipy.sparse import tril

from .certificate import ResidualGuard, dot_with_error, norm_upper, solve_policy, upper
from .direct import SparseCholesky, factor_spd
from .fixed import fixed_policy
from .fv import WINDOWS, assemble
from .reference import PUBLIC_TARGET, flux_value


def permutation(n):
    """One-cell balanced separators, z/y/x tie order, x-fastest voxel numbering."""
    if n < 1:
        raise ValueError('Expected positive grid size')
    indices = np.arange(n**3,dtype=np.int32).reshape(n,n,n)
    blocks = []
    def visit(box):
        axis = int(np.argmax(box.shape))
        length = box.shape[axis]
        if length <= 8:
            blocks.append(box.ravel())
            return
        middle = length//2
        cuts = [slice(None)]*3
        for interval in (slice(None,middle),slice(middle+1,None)):
            cuts[axis] = interval
            visit(box[tuple(cuts)])
        cuts[axis] = slice(middle,middle+1)
        blocks.append(box[tuple(cuts)].ravel())
    visit(indices)
    return np.concatenate(blocks)


def geometric_factor(operator,n):
    from cvxopt import cholmod,matrix,spmatrix
    order=permutation(n)
    lower=tril(operator,format='coo')
    sparse=spmatrix(matrix(lower.data),matrix(lower.row,tc='i'),matrix(lower.col,tc='i'),lower.shape)
    previous=cholmod.options.get('nmethods')
    cholmod.options['nmethods']=1
    try:
        factor=cholmod.symbolic(sparse,p=matrix(order,tc='i'),uplo='L')
        cholmod.numeric(sparse,factor,uplo='L')
    finally:
        if previous is None:
            del cholmod.options['nmethods']
        else:
            cholmod.options['nmethods']=previous
    return factor,order


def amg(A):
    import pyamg
    hierarchy = pyamg.ruge_stuben_solver(
        A, strength=("classical", {"theta": .25}), CF=("RS", {"second_pass": False}),
        interpolation="classical", presmoother=("gauss_seidel", {"sweep": "forward"}),
        postsmoother=("gauss_seidel", {"sweep": "backward"}),
        max_levels=30, max_coarse=32, coarse_solver="cholesky")
    return hierarchy.aspreconditioner(cycle="V"), {
        "algorithm": "Ruge-Stuben Galerkin SPD V-cycle", "levels": len(hierarchy.levels),
        "grid_complexity": float(hierarchy.grid_complexity()),
        "operator_complexity": float(hierarchy.operator_complexity())}


def direct_check(system, factor, x, keep_duals=False):
    t = time.perf_counter()
    guard = ResidualGuard(system.A)
    residual, rr, dr = guard.evaluate(system.b, x)
    adjoint_seconds, outputs, duals = 0., {}, {}
    for name, c in system.goals.items():
        started = time.perf_counter()
        z = factor.solve(c)
        adjoint_seconds += time.perf_counter()-started
        if keep_duals:
            duals[name]=z
        _, rz, _ = guard.evaluate(c, z)
        d, dd = dot_with_error(z, residual)
        support = np.flatnonzero(c)
        _, output_eval = dot_with_error(c[support], x[support])
        remainder = upper(rz*rr/system.lambda_lower)
        projection_error = upper(norm_upper(z)*dr)
        bound = upper(abs(d)+dd+projection_error+remainder+output_eval)
        outputs[name] = {"upper":bound,"primal_residual_upper":rr,"dual_residual_upper":rz,
                         "projection":d,"dot_allowance":dd,"roundoff":projection_error,
                         "dual_remainder":remainder,"delivery_roundoff":output_eval}
    elapsed = time.perf_counter()-t
    result={"status":"complete","accepted":all(o["upper"]<=PUBLIC_TARGET for o in outputs.values()),
            "bounds":outputs,"adjoint_seconds":adjoint_seconds,"monitor_seconds":elapsed-adjoint_seconds,
            "incremental_seconds":elapsed}
    if keep_duals:
        result["dual_vectors"]=duals
    return result


def physics_trial(field,policy,preserve_primary):
    """Time assembly through delivery. Persist the bare primal before factor reuse."""
    import pyamg

    class GeometricCholesky(SparseCholesky):
        def __init__(self,operator,n):
            self.factor,self.order = geometric_factor(operator,n)

    start = perf_counter()
    system = assemble(field)
    assembled = perf_counter()
    if policy in ('default','geometric'):
        order = None
        if policy == 'default':
            factor = factor_spd(system.A)
        else:
            # The shared solve interface applies CHOLMOD's stored permutation.
            factor = GeometricCholesky(system.A,system.n)
            order = factor.order
        factored = perf_counter()
        x = factor.solve(system.b)
        solved = perf_counter()
        rho = float(np.linalg.norm(system.b-system.A@x)/np.linalg.norm(system.b))
        checked = perf_counter()
        delivered = {name: flux_value(system.goals[name],x)[0] for name in WINDOWS}
        finished = perf_counter()
        result = dict(x=x, status='accepted' if rho<=1.e-8 else 'residual_gate_failure',
                      accepted=bool(rho<=1.e-8), iterations=None, checks=[{'relative_residual':rho}],
                      solver_setup={'algorithm':'CVXOPT supernodal CHOLMOD','ordering':policy},
                      delivered=delivered, adjoint={}, times=dict(assembly_seconds=assembled-start,
                          setup_seconds=factored-assembled, primal_seconds=solved-factored,
                          monitor_seconds=checked-solved, delivery_seconds=finished-checked,
                          total_seconds=finished-start, adjoint_seconds=0.))
        if order is not None:
            result['solver_setup']['permutation_sha256'] = hashlib.sha256(order.tobytes()).hexdigest()
        preserve_primary(system,result)
        extra_start = perf_counter()
        try:
            extra = direct_check(system,factor,x,keep_duals=True)
        except (MemoryError,RuntimeError,ArithmeticError,ValueError) as exc:
            # Factorization precedes this block. An allocation failure here is in the add-on.
            extra = dict(status='ALLOCATION_ERROR' if isinstance(exc, MemoryError) else 'WORKER_ERROR',
                         accepted=False, diagnostic=type(exc).__name__,
                         incremental_seconds=perf_counter()-extra_start)
        return extra

    preconditioner,meta = amg(system.A)
    setup_done = perf_counter()
    if policy == 'certificate':
        result = solve_policy(system.A,system.b,system.goals,system.lambda_lower,PUBLIC_TARGET,
                              preconditioner.matvec,policy,period=5,return_dual_witnesses=True)
    elif policy in ('fixed8','fixed10'):
        result = fixed_policy(system.A,system.b,system.goals,preconditioner.matvec,
                              10.**-int(policy[5:]))
    else:
        raise ValueError('Unknown 3D policy: '+policy)
    finished = perf_counter()
    result['times'].update(assembly_seconds=assembled-start,setup_seconds=setup_done-assembled,
                           total_seconds=finished-start)
    result['solver_setup'] = meta
    preserve_primary(system,result)
    return None
