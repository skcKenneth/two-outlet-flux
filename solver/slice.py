"""Run one of the 17 registered 128-by-128 slice problems."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

from .certificate import dot_with_error, solve_policy
from .fixed import fixed_policy
from .inputs import load_labels


N = 128
TARGET = 2.5e-6
FIXED_TOLERANCES = {"fixed8": 1e-8, "fixed9": 1e-9, "fixed10": 1e-10}
CASES = json.loads(Path(__file__).with_name("slice_cases.json").read_bytes())


def load_field(source):
    if source in CASES and "rectangles_64" in CASES[source]:
        case = CASES[source]
        field = np.ones((N, N))
        for x0, x1, y0, y1 in case["rectangles_64"]:
            field[2*y0:2*y1, 2*x0:2*x1] = case["contrast"]
        return source, field

    path = Path(source)
    case_id = path.stem + "_N128"
    if path.suffix.lower() != ".7z" or case_id not in CASES:
        raise ValueError("Supply a sandstone archive S1.7z–S9.7z or a listed synthetic case ID")
    crop = load_labels(path)[150, 22:278, 22:278]
    votes = crop.reshape(64, 4, 64, 4).sum(axis=(1, 3))
    coarse = np.where(votes >= 8, 100., 1.)
    return case_id, coarse.repeat(2, axis=0).repeat(2, axis=1)


def assemble_slice(field):
    """Original FP64 face assembly with unit left and zero right Dirichlet data."""
    gx = 2 / (1 / field[:, :-1] + 1 / field[:, 1:])
    gy = 2 / (1 / field[:-1, :] + 1 / field[1:, :])
    left, right = 2 * field[:, 0], 2 * field[:, -1]
    diag = np.zeros_like(field)
    diag[:, :-1] += gx
    diag[:, 1:] += gx
    diag[:-1] += gy
    diag[1:] += gy
    diag[:, 0] += left
    diag[:, -1] += right
    horizontal = np.zeros_like(field)
    horizontal[:, :-1] = -gx
    hband, vband = horizontal.ravel()[:-1], -gy.ravel()
    matrix = sparse.diags([vband, hband, diag.ravel(), hband, vband],
                          [-N, -1, 0, 1, N], format="csr")
    rhs = np.zeros_like(field)
    rhs[:, 0] = left
    goals = {}
    for name, start, end in (("center", 6, 10), ("lower", 1, 5)):
        rows = slice(start * N // 16, end * N // 16)
        goal = np.zeros_like(field)
        goal[rows, -1] = right[rows]
        goals[name] = goal.ravel()

    unit = np.finfo(float).eps / 2
    gamma5 = 5 * unit / (1 - 5 * unit)
    eta = gamma5 * diag.max() / (1 - gamma5)
    kmin = min(gx.min(), gy.min(), left.min() / 2, right.min() / 2)
    lambda_lower = float(kmin * 4 * np.sin(np.pi / (2 * N))**2 - eta)
    return matrix, rhs.ravel(), goals, lambda_lower


def system_hash(matrix, rhs):
    """Historical 2D fingerprint includes dtype and shape before each byte array."""
    digest = hashlib.sha256()
    for value in (matrix.indptr, matrix.indices, matrix.data, rhs):
        array = np.ascontiguousarray(value)
        digest.update(f"{array.dtype.str}/{array.shape}/".encode("ascii"))
        digest.update(array.view(np.uint8))
    return digest.hexdigest()


def solve(source, policy):
    case_id, field = load_field(source)
    matrix, rhs, goals, lambda_lower = assemble_slice(field)
    signature = system_hash(matrix, rhs)
    if signature != CASES[case_id]["system_sha256"]:
        raise ValueError(f"Stored matrix or RHS differs from the registered system for {case_id}")
    result = {"case": case_id, "n": N, "policy": policy, "system_sha256": signature}
    if policy == "direct":
        factor = splu(matrix.tocsc(), permc_spec="COLAMD")
        x = factor.solve(rhs)
        rho = float(np.linalg.norm(rhs - matrix @ x) / np.linalg.norm(rhs))
        delivered = {}
        for name, goal in goals.items():
            indices = np.flatnonzero(goal)
            delivered[name] = dot_with_error(goal[indices], x[indices])[0]
        result.update(status="accepted" if rho <= 1e-8 else "direct_failed",
                      iterations=0, delivered=delivered, relative_residual=rho)
    else:
        inverse = 1. / matrix.diagonal()
        def apply(vector):
            return inverse * vector

        if policy == "certificate":
            trial = solve_policy(matrix, rhs, goals, lambda_lower, TARGET, apply, policy)
        else:
            trial = fixed_policy(matrix, rhs, goals, apply, FIXED_TOLERANCES[policy])
        x = trial["x"]
        result.update(status=trial["status"], iterations=trial["iterations"],
                      delivered=trial["delivered"])
        if x is not None:
            result["relative_residual"] = float(np.linalg.norm(rhs - matrix @ x) / np.linalg.norm(rhs))
        if trial["checks"] and policy == "certificate":
            result["absolute_target"] = TARGET
            result["absolute_error_upper"] = {
                name: term["upper"] for name, term in trial["checks"][-1]["bounds"].items()
            }
    if x is not None:
        result["x_sha256"] = hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").view("u1")).hexdigest()
    return result


def main():
    choices = [name for name, case in CASES.items() if "rectangles_64" in case]
    cli = argparse.ArgumentParser(description=__doc__, epilog="Synthetic case IDs: " + ", ".join(choices))
    cli.add_argument("source", help="Original S1.7z–S9.7z archive path or a synthetic case ID")
    cli.add_argument("--policy", choices=["certificate", "direct", *FIXED_TOLERANCES], default="certificate")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        result = solve(args.source, args.policy)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "accepted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
