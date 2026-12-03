"""Stored FP64 finite-volume system, conservative energy and reference preconditioner."""
from dataclasses import dataclass
import hashlib
import math

import numpy as np
from scipy import fft, sparse
from scipy.sparse.linalg import LinearOperator


WINDOWS = ("lower", "upper")


def array_hash(*arrays):
    sha = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        sha.update(str((a.dtype.str, a.shape)).encode("ascii"))
        sha.update(a.view(np.uint8))
    return sha.hexdigest()


@dataclass
class VolumeSystem:
    n: int
    A: sparse.csr_matrix
    b: np.ndarray
    goals: dict
    faces: tuple
    left: np.ndarray
    right: np.ndarray
    lambda_lower: float
    diagonal_allowance: float

    def signature(self):
        return array_hash(self.A.indptr, self.A.indices, self.A.data, self.b,
                          *(self.goals[name] for name in WINDOWS))

    def energy(self, values, boundary_left=0.):
        v = np.asarray(values).reshape((self.n,) * 3)
        total = float(np.sum(self.left * (v[:, :, 0] - boundary_left)**2)
                      + np.sum(self.right * v[:, :, -1]**2))
        for axis, conductance in enumerate(self.faces):
            total += float(np.sum(conductance * np.diff(v, axis=axis)**2))
        return math.sqrt(total)


def assemble(field):
    k = np.asarray(field, dtype=np.float64)
    if k.ndim != 3 or len(set(k.shape)) != 1 or k.shape[0] < 4 or k.shape[0] % 4:
        raise ValueError("Use a cubic grid divisible by four to resolve the two outlets")
    if not np.isfinite(k).all() or np.min(k) <= 0:
        raise ValueError("Invalid voxel conductivity")
    n = k.shape[0]
    diagonal = np.zeros_like(k)
    faces = []
    bands = {}
    least_x = None
    for axis, stride in enumerate((n*n, n, 1)):
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        conductance = (2. / n) / (1. / k[lo] + 1. / k[hi])
        diagonal[lo] += conductance
        diagonal[hi] += conductance
        padded = np.zeros_like(k)
        padded[lo] = -conductance
        bands[-stride] = bands[stride] = padded.ravel()[:-stride]
        faces.append(conductance)
        if axis == 2:
            least_x = float(conductance.min())
    left = 2. * k[:, :, 0] / n
    right = 2. * k[:, :, -1] / n
    diagonal[:, :, 0] += left
    diagonal[:, :, -1] += right
    bands[0] = diagonal.ravel()
    offsets = sorted(bands)
    matrix = sparse.diags([bands[offset] for offset in offsets], offsets, format="csr")
    matrix.sort_indices()
    rhs = np.zeros_like(k)
    rhs[:, :, 0] = left
    goals = {}
    for name, y in zip(WINDOWS, (slice(None, n//2), slice(n//2, None)), strict=True):
        goal = np.zeros_like(k)
        z = slice(n//4, 3*n//4)
        goal[z, y, -1] = right[z, y]
        goals[name] = goal.ravel()
    # Compare the face quadratic to independent one-dimensional x lines.
    # Each stored x coefficient is >= g. A unit line with half-cell Dirichlet
    # ends has lambda_min=4 sin(pi/(2n))^2 >= 4/n^2. y,z add PSD terms.
    # The stored diagonal differs from exact addition of <=7 positive entries.
    # 16u comfortably dominates gamma_7/(1-gamma_7); directed padding below
    # also covers FP64 formation of the scalar lower bound and subtraction.
    g = min(least_x, float(left.min()) / 2, float(right.min()) / 2)
    eps = np.finfo(np.float64).eps
    eta = float(np.nextafter(8 * eps * float(diagonal.max()), np.inf))
    lower = float(np.nextafter((4. * g / n**2) * (1. - 4*eps) - eta, -np.inf))
    if not (np.isfinite(lower) and lower > 0):
        raise ArithmeticError("Unresolved stored-CSR positive eigenvalue lower bound")
    return VolumeSystem(n, matrix, rhs.ravel(), goals, tuple(faces), left, right, lower, eta)


def homogeneous_inverse(n):
    """Inverse of the unit-coefficient 7-point Laplacian, independent of AMG."""
    neumann = 4 * np.sin(np.pi * np.arange(n) / (2*n))**2
    dirichlet = 4 * np.sin(np.pi * np.arange(1, n+1) / (2*n))**2
    inverse = n / (neumann[:, None, None] + neumann[None, :, None] + dirichlet[None, None, :])

    def action(rhs):
        v = np.asarray(rhs).reshape(n, n, n)
        w = fft.dst(v, type=2, axis=2, norm="ortho", workers=1)
        w = fft.dctn(w, type=2, axes=(0, 1), norm="ortho", workers=1)
        w *= inverse
        w = fft.idctn(w, type=2, axes=(0, 1), norm="ortho", workers=1)
        return fft.idst(w, type=2, axis=2, norm="ortho", workers=1).ravel()

    return LinearOperator((n**3, n**3), matvec=action, dtype=np.float64)
