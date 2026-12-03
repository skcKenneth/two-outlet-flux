"""Independently accumulated residuals and certified same-grid 3D scores."""

import math

import numpy as np
from scipy.sparse.linalg import cg

from .fv import WINDOWS, homogeneous_inverse


EPS = np.finfo(np.float64).eps
TINY = np.finfo(np.float64).tiny
FLUX_TARGET = 1.e-5
PUBLIC_TARGET = .25 * FLUX_TARGET
ENERGY_TARGET = 1.e-3


def up(x):
    value = float(np.nextafter(float(x) * (1. + 8*EPS) + TINY, np.inf))
    if not math.isfinite(value):
        raise ArithmeticError("Nonfinite offline enclosure")
    return value


def gamma(n):
    q = n * EPS / 2
    if q >= .25:
        raise ValueError("Unsupported reduction size")
    return q / (1. - q)


def norm_upper(x):
    return up(np.linalg.norm(x) / (1. - gamma(2*x.size+8)))


def independent_defect(A, b, x):
    """Row-wise padded sums; no timed SpMV or certificate implementation reused."""
    result = np.empty_like(x)
    allowance = np.empty_like(x)
    width = int(np.diff(A.indptr).max())
    if width != 7:
        raise ValueError("Expected seven-point CSR")
    g = gamma(2*width+4)
    for start in range(0, x.size, 16384):
        stop = min(start+16384, x.size)
        ptr = A.indptr[start:stop+1]
        counts = np.diff(ptr)
        rows = np.repeat(np.arange(stop-start), counts)
        slots = np.arange(int(ptr[-1])-int(ptr[0])) - np.repeat(ptr[:-1]-ptr[0], counts)
        cells = slice(ptr[0], ptr[-1])
        products = A.data[cells] * x[A.indices[cells]]
        terms = np.zeros((stop-start, width+1), dtype=np.float64)
        terms[:, 0] = b[start:stop]
        terms[rows, slots+1] = -products
        result[start:stop] = np.sum(terms, axis=1)
        scale = np.sum(np.abs(terms), axis=1)
        allowance[start:stop] = (g * scale + (2*width+6)*TINY) / (1.-g)
    dr = norm_upper(allowance)
    return result, up(norm_upper(result)+dr), dr


def dot_error(a, b):
    terms = a*b
    g = gamma(2*terms.size+4)
    value = float(np.sum(terms))
    err = up((g*np.sum(np.abs(terms)) + (2*terms.size+6)*TINY)/(1.-g))
    return value, err


def flux_value(c, x):
    use = np.flatnonzero(c)
    return dot_error(c[use], x[use])


def build_reference(system, *, return_duals=False):
    """A different preconditioner, PCG implementation, and residual summation order."""
    preconditioner = homogeneous_inverse(system.n)
    counts = {}

    def solve(rhs, name):
        iterations = 0
        def count(_):
            nonlocal iterations
            iterations += 1
        x, info = cg(system.A, rhs, M=preconditioner, rtol=2.e-13, atol=0.,
                     maxiter=1500, callback=count)
        counts[name] = {"iterations": iterations, "scipy_info": int(info)}
        if info or not np.isfinite(x).all():
            raise ArithmeticError(f"Offline solve {name} unresolved (info={info}, iterations={iterations})")
        return x

    x = solve(system.b, "primal")
    r, rr, dr = independent_defect(system.A, system.b, x)
    energy_scale = system.energy(x, boundary_left=1.)
    # Positive-sum face dissipation includes rounded differences/products and
    # <=3N^3+2N^2 terms. This makes the reference scale conservative in ratios.
    energy_scale_lower = np.nextafter(energy_scale*(1.-gamma(8*x.size+64)), 0.)
    delta_energy = up(rr / math.sqrt(system.lambda_lower) / energy_scale_lower)
    outputs = {}
    duals = {}
    for name in WINDOWS:
        c = system.goals[name]
        z = solve(c, name)
        if return_duals:
            duals[name] = z
        _, rz, _ = independent_defect(system.A, c, z)
        projection, dot_allowance = dot_error(z, r)
        value, evaluation = flux_value(c, x)
        bound = up(abs(projection) + dot_allowance + norm_upper(z)*dr
                   + rz*rr/system.lambda_lower + evaluation)
        outputs[name] = {"J_ref": value, "s": max(.25, abs(value)),
                         "delta": bound, "adjoint_residual_upper": rz}
    data = {"status": "complete", "source": "SciPy CG with homogeneous box FFT inverse",
            "counts": counts, "primal_residual_upper": rr, "residual_roundoff": dr,
            "energy_scale_lower": float(energy_scale_lower), "delta_energy": delta_energy,
            "flux": outputs, "system_sha256": system.signature(),
            "lambda_lower": system.lambda_lower, "diagonal_allowance": system.diagonal_allowance}
    if return_duals:
        data["dual_vectors"] = duals
    return x, data


def score(system, x, delivered, xref, reference):
    """Score only after method return; each label includes reference uncertainty."""
    if x is None or not np.isfinite(x).all():
        return {"status": "unresolved", "reason": "missing finite returned vector"}
    if system.signature() != reference["system_sha256"]:
        raise ValueError("Offline reference operator mismatch")
    error = x - xref
    # The stored diagonal is only a rounded sum of the face contributions.
    # Also bound FP64 formation of the vector difference by ||d||_2 times
    # sqrt(||A||_infty), where ||A||_infty <= 2max(diag)+eta.
    form = EPS * norm_upper(np.abs(x) + np.abs(xref))
    rounding = math.sqrt(2*system.A.diagonal().max()+system.diagonal_allowance) * form
    energy = (math.hypot(system.energy(error), math.sqrt(system.diagonal_allowance)*norm_upper(error))
              * (1.+gamma(8*x.size+64)) + rounding) / reference["energy_scale_lower"]
    e_upper = up(energy + reference["delta_energy"])
    energy_ok = reference["delta_energy"] <= .05*ENERGY_TARGET and e_upper <= ENERGY_TARGET
    labels = {}
    for name in WINDOWS:
        ref = reference["flux"][name]
        value = float(delivered[name])
        absolute = abs(value-ref["J_ref"])
        eround = up(EPS*(abs(value)+abs(ref["J_ref"])))
        uncertainty = up(ref["delta"]+eround)
        upper = up(absolute + uncertainty)
        lower = max(0., float(np.nextafter(absolute - uncertainty, -np.inf)))
        scale = ref["s"]
        label = {"value": value, "lower_abs": lower, "upper_abs": upper,
                 "s": scale, "uncertainty": uncertainty}
        for flavor, target in (("own", FLUX_TARGET*scale), ("public", PUBLIC_TARGET)):
            label[flavor] = ("unresolved" if uncertainty > .05*target else "pass" if upper <= target
                             else "fail" if lower > target else "unresolved")
        labels[name] = label
    return {"status": "complete", "energy_upper": e_upper, "energy_qualified": energy_ok,
            "flux": labels}
