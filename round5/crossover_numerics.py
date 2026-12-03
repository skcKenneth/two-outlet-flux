"""Numerical arms for the expanded 2D/3D cold comparisons."""
from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from cvxopt import cholmod, matrix, spmatrix

from solver import certificate, fv, policies, reference
from solver.inputs import SOURCES, load_labels


def field_from_archive(archive, dim, n):
    labels = load_labels(archive)
    if dim == 2:
        native = labels[150, 22:278, 22:278]
        votes = native.reshape(64, 4, 64, 4).sum(axis=(1, 3))
        field = np.where(votes >= 8, 100., 1.)
        return field.repeat(n // 64, axis=0).repeat(n // 64, axis=1)
    cube = labels[54:246, 54:246, 54:246]
    if 192 % n == 0:
        k = 192 // n
        solid = cube.reshape(n, k, n, k, n, k).sum(axis=(1, 3, 5), dtype=np.int32)
        field = (k**3 + 99 * solid) / float(k**3)
    else:
        # Work in integer units of 1/n input voxels along each axis.
        cell = 192 * np.arange(n)[:, None]
        voxel = n * np.arange(192)[None, :]
        length = np.maximum(0, np.minimum(cell+192, voxel+n) - np.maximum(cell, voxel))
        weights = sparse.csr_matrix(length)
        counts = cube
        for axis in range(3):
            arr = np.moveaxis(counts, axis, 0)
            acc = weights @ arr.reshape(192, -1)
            counts = np.moveaxis(acc.reshape(n, *arr.shape[1:]), 0, axis)
        if counts.sum(dtype=np.int64) != cube.sum(dtype=np.int64) * n**3:
            raise ArithmeticError("Voxel-overlap projection did not conserve the solid phase")
        field = (192**3 + 99 * counts) / float(192**3)
    field = np.ascontiguousarray(field)
    expected = SOURCES[archive.stem]['fields'].get(str(n))
    if expected and fv.array_hash(field) != expected:
        raise ValueError("Volume grid differs from its historical registration")
    return field


@dataclass
class Slice:
    n: int
    A: object
    b: np.ndarray
    goals: dict
    gx: np.ndarray
    gy: np.ndarray
    left: np.ndarray
    right: np.ndarray
    lambda_lower: float
    diagonal_allowance: float

    def energy(self, x, boundary_left=0.):
        x = x.reshape(self.n, self.n)
        total = ((self.left * (x[:, 0] - boundary_left)**2).sum() +
                 (self.right * x[:, -1]**2).sum() +
                 (self.gx * np.diff(x, axis=1)**2).sum() +
                 (self.gy * np.diff(x, axis=0)**2).sum())
        return math.sqrt(total)

    def signature(self):
        return fv.array_hash(self.A.indptr, self.A.indices, self.A.data, self.b, *self.goals.values())


def assemble(field):
    if field.ndim == 3:
        return fv.assemble(field)
    n = field.shape[0]
    if field.shape != (n, n) or n % 16 or np.min(field) <= 0:
        raise ValueError("Invalid resolved 2D coefficient field")
    gx = 2 / (1/field[:, :-1] + 1/field[:, 1:])
    gy = 2 / (1/field[:-1] + 1/field[1:])
    left, right = 2*field[:, 0], 2*field[:, -1]
    diag = np.zeros_like(field)
    diag[:, :-1] += gx
    diag[:, 1:] += gx
    diag[:-1] += gy
    diag[1:] += gy
    diag[:, 0] += left
    diag[:, -1] += right
    h = np.zeros_like(field)
    h[:, :-1] = -gx
    hor, ver = h.ravel()[:-1], -gy.ravel()
    op = sparse.diags([ver, hor, diag.ravel(), hor, ver], [-n,-1,0,1,n], format='csr')
    rhs = np.zeros_like(field)
    rhs[:, 0] = left
    goals = {}
    for name, lo, hi in [('center',6,10), ('lower',1,5)]:
        goal = np.zeros_like(field)
        sel = slice(lo*n//16, hi*n//16)
        goal[sel, -1] = right[sel]
        goals[name] = goal.ravel()
    eps = np.finfo(float).eps
    eta = float(np.nextafter(8*eps*diag.max(), np.inf))
    g = min(gx.min(), left.min()/2, right.min()/2)
    lower = float(np.nextafter((4*g/n**2)*(1-4*eps)-eta, -np.inf))
    if lower <= 0:
        raise ArithmeticError("Unresolved lower bound on the original matrix")
    return Slice(n, op, rhs.ravel(), goals, gx, gy, left, right, lower, eta)


def slice_defect(A, b, x):
    """Independent padded per-row summation with allowances for five-point rows."""
    if np.diff(A.indptr).max() != 5:
        raise ValueError("Expected a five-point matrix")
    r, dr = np.empty_like(x), np.empty_like(x)
    g = reference.gamma(14)
    for start in range(0, x.size, 16384):
        stop = min(start + 16384, x.size)
        ptr = A.indptr[start:stop+1]
        nn = np.diff(ptr)
        block = np.zeros((stop-start, 6))
        rows = np.repeat(np.arange(stop-start), nn)
        cols = np.arange(ptr[-1]-ptr[0])-np.repeat(ptr[:-1]-ptr[0], nn)+1
        ids = slice(ptr[0], ptr[-1])
        block[:, 0] = b[start:stop]
        block[rows, cols] = -A.data[ids] * x[A.indices[ids]]
        r[start:stop] = block.sum(axis=1)
        dr[start:stop] = (g*np.abs(block).sum(axis=1)+16*reference.TINY)/(1-g)
    slack = reference.norm_upper(dr)
    return r, reference.up(reference.norm_upper(r)+slack), slack


def make_reference(s):
    if not isinstance(s, Slice):
        return reference.build_reference(s)
    factor = splu(s.A.tocsc(), permc_spec='COLAMD')
    x = factor.solve(s.b)
    r, rr, dr = slice_defect(s.A, s.b, x)
    scale = float(np.nextafter(s.energy(x, 1.)*(1-reference.gamma(8*x.size+64)), 0.))
    goals = {}
    for key,c in s.goals.items():
        z = factor.solve(c)
        _, rz, _ = slice_defect(s.A,c,z)
        projected, slack = reference.dot_error(z,r)
        value, delivery = reference.flux_value(c,x)
        allowance = reference.up(abs(projected)+slack+reference.norm_upper(z)*dr+rz*rr/s.lambda_lower+delivery)
        goals[key] = dict(J_ref=value, delta=allowance)
    return x, dict(system_sha256=s.signature(), source='SuperLU COLAMD with independent row sums',
                   energy_scale_lower=scale, delta_energy=reference.up(rr/math.sqrt(s.lambda_lower)/scale),
                   flux=goals)


def offline_score(s, x, delivered, xref, ref):
    if x is None or not np.isfinite(x).all() or s.signature() != ref['system_sha256']:
        raise ArithmeticError("Missing candidate or mismatched reference")
    e = x-xref
    extra = (reference.EPS * reference.norm_upper(np.abs(x)+np.abs(xref)) *
             math.sqrt(2*s.A.diagonal().max()+s.diagonal_allowance))
    energy = ((math.hypot(s.energy(e), math.sqrt(s.diagonal_allowance)*reference.norm_upper(e))
              *(1+reference.gamma(8*x.size+64))+extra)/ref['energy_scale_lower']+ref['delta_energy'])
    flux = {}
    for key, value in delivered.items():
        v = ref['flux'][key]
        delta = reference.up(v['delta'] + reference.up(reference.EPS*(abs(value)+abs(v['J_ref']))))
        flux[key] = dict(uncertainty=delta, upper=reference.up(abs(value-v['J_ref'])+delta),
                         lower=max(0., float(np.nextafter(abs(value-v['J_ref'])-delta,-np.inf))))
    return dict(energy_upper=reference.up(energy), energy_reference=ref['delta_energy'], flux=flux)


def factor_slice(A,n):
    order = []
    def split(box):
        axis = int(np.argmax(box.shape))
        if box.shape[axis] <= 8:
            order.append(box.ravel())
            return
        middle = box.shape[axis]//2
        for interval in (slice(None,middle),slice(middle+1,None),slice(middle,middle+1)):
            idx = [slice(None)]*2
            idx[axis] = interval
            part = box[tuple(idx)]
            if interval.start == middle:
                order.append(part.ravel())
            else:
                split(part)
    split(np.arange(n*n,dtype=np.int32).reshape(n,n))
    p = np.concatenate(order)
    a = sparse.tril(A, format='coo')
    cv = spmatrix(matrix(a.data),matrix(a.row,tc='i'),matrix(a.col,tc='i'),A.shape)
    old = cholmod.options.get('nmethods')
    cholmod.options['nmethods'] = 1
    try:
        f = cholmod.symbolic(cv, p=matrix(p,tc='i'), uplo='L')
        cholmod.numeric(cv,f,uplo='L')
    finally:
        if old is None:
            del cholmod.options['nmethods']
        else:
            cholmod.options['nmethods'] = old
    return f


def cold(field, target):
    t0 = perf_counter()
    s = assemble(field)
    t1 = perf_counter()
    if target is None:
        f = factor_slice(s.A,s.n) if isinstance(s, Slice) else policies.geometric_factor(s.A,s.n)[0]
        t2 = perf_counter()
        x = matrix(s.b)
        cholmod.solve(f,x)
        x = np.asarray(x).reshape(-1)
        prim = perf_counter()-t2
        rho = float(np.linalg.norm(s.b-s.A@x)/np.linalg.norm(s.b))
        values = {k:reference.flux_value(c,x)[0] for k,c in s.goals.items()}
        t3 = perf_counter()
        row = dict(status='accepted' if rho <= 1.e-8 else 'residual_gate_failure', delivered=values,
                   residual=rho, iterations=None, primal_seconds=prim, adjoint_seconds=0.)
    else:
        pre,_ = policies.amg(s.A)
        t2 = perf_counter()
        result = certificate.solve_policy(s.A,s.b,s.goals,s.lambda_lower,target,
                                          pre.matvec,'certificate',period=5,maxiter=250)
        t3 = perf_counter()
        x = result['x']
        checks = result['checks']
        bounds = checks[-1].get('bounds',{}) if checks else {}
        row = dict(status=result['status'], delivered=result['delivered'], iterations=result['iterations'],
                   upper_bounds={k:v['upper'] for k,v in bounds.items()},
                   primal_seconds=result['times']['primal_seconds'], adjoint_seconds=result['times']['adjoint_seconds'])
    row.update(seconds=t3-t0, assembly_seconds=t1-t0, setup_seconds=t2-t1)
    return s,x,row
