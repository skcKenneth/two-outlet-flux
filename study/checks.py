"""Numerical checks on tiny independent fixtures. Run python -m study.checks."""

from fractions import Fraction
import itertools
import math
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg, spsolve

from solver import fv, policies
from study import numerics as num


def exact(x):
    return Fraction.from_float(float(x))


def exact_dot(a, b):
    return sum(exact(x)*exact(y) for x, y in zip(a, b, strict=True))


def field(n=8):
    return np.random.default_rng(42).uniform(1., 100., (n,)*3)


class Arithmetic(unittest.TestCase):
    def test_exact_stored_assembly_and_row_residuals(self):
        s = fv.assemble(field(4))
        x = np.linspace(-.68, 1.14, s.b.size)
        guard = num.ResidualGuard(s.A)
        for v in (x, x*num.TINY, x*2.**280):
            r = s.b - s.A @ v
            rho = guard.rho(s.b, v)
            for i, ri in enumerate(r):
                row = s.A.getrow(i)
                true = exact(s.b[i]) - exact_dot(row.data, v[row.indices])
                self.assertLessEqual(abs(exact(ri) - true), exact(rho[i]))
                right = exact(s.right.ravel()[i // s.n]) if i % s.n == s.n-1 else 0
                diagonal_defect = sum(map(exact, row.data)) - exact(s.b[i]) - right
                self.assertLessEqual(abs(diagonal_defect), exact(s.diagonal_allowance))
        g = min(exact(s.faces[2].min()), exact(s.left.min())/2, exact(s.right.min())/2)
        self.assertLessEqual(exact(s.lambda_lower), 4*g/s.n**2 - exact(s.diagonal_allowance))

    def test_cancellation_and_subnormal_products(self):
        tiny = num.TINY
        smallest = math.ulp(0.)
        for a, b in (
            ([1., -1., 3., -7.], [2.**62, 2.**62, .1, .3]),
            ([tiny, -tiny, smallest, .5], [.1, .75, .5, smallest]),
            ([1., 1., -1.], [1.e200, .1, 1.e200]),
        ):
            a, b = np.array(a), np.array(b)
            value, error = num._dot(a, b, np.abs(a))
            self.assertLessEqual(abs(exact_dot(a, b) - exact(value)), exact(error))
            for v in (a, b):
                self.assertGreaterEqual(exact(num._norm_upper(v))**2, exact_dot(v, v))
        v = np.full(8192, 2.**-54)
        v[::128] = 1.
        self.assertGreaterEqual(exact(num._sum_upper(v)), sum(map(exact, v)))

    def test_opposite_outlets_and_every_subset_of_wall(self):
        # The constant-coefficient grid has an exact affine solution. Altering
        # opposite windows equally leaves the sum unchanged but both goals wrong.
        s = fv.assemble(np.ones((4,)*3))
        truth = 1. - (np.arange(s.b.size) % s.n + .5)/s.n
        np.testing.assert_array_equal(s.A @ truth, s.b)
        x = truth.copy()
        for name, sign in zip(fv.WINDOWS, (1, -1), strict=True):
            x[np.flatnonzero(s.goals[name])[0]] += sign * 2.**-7
        delivered, errors = num._deliver(num._outlets(s), x)
        self.assertEqual(sum(delivered.values()), .5)
        self.assertNotEqual(delivered["lower"], .25)
        r = s.b - s.A @ x
        rho = num.ResidualGuard(s.A).rho(s.b, x)
        parts = num._signed(r, rho, num._sensitivity(s), errors)
        self.assertAlmostEqual(parts["P"], parts["Q"], places=14)
        self.assertLess(parts["b1"]["lower"], .51*parts["S"])
        # Enumerate 2^16 masks by doubling the array of partial sums. The
        # products and sums on this binary fixture are dyadic and exact.
        values = np.zeros(1)
        for d in (s.right.ravel() * (truth-x)[s.n-1::s.n]):
            values = np.concatenate((values, values+d))
        self.assertEqual(values.size, 65536)
        self.assertLessEqual(np.max(abs(values)), max(parts["P"], parts["Q"]))

    def test_rejects_wrong_class_and_invalid_guards(self):
        s = fv.assemble(field(4))
        for i, value in [(0, .01), (3, -1.), (3, 1.e6)]:
            s.goals["bad"] = np.zeros_like(s.b)
            s.goals["bad"][i] = value
            with self.assertRaises(ValueError):
                num._outlets(s)
        s.lambda_lower = 0.
        with self.assertRaises(ArithmeticError):
            num._sensitivity(s)
        with self.assertRaises(ArithmeticError):
            num._sum_upper(np.array([1., math.inf]))


class Policies(unittest.TestCase):
    def test_exact_affine_outputs_including_computed_duals(self):
        for method in ("b1", "deferred", "adjoint"):
            s, x, row = num.cold(np.ones((4,)*3), method)
            self.assertEqual(row["status"], "accepted")
            for key in fv.WINDOWS:
                diff = abs(exact(row["delivered"][key]) - Fraction(1, 4))
                self.assertLessEqual(diff, exact(row["upper_bounds"][key]))
                self.assertLessEqual(row["upper_bounds"][key], 2.5e-6)

    def test_scipy_and_replay_at_identical_iterates(self):
        material = field()
        s = fv.assemble(material)
        oracle = spsolve(s.A, s.b)
        preconditioner, _ = policies.amg(s.A)
        snapshots = {}

        def score(system, x, row):
            self.assertFalse(x.flags.writeable)
            snapshots[row["step"]] = x.copy()
            for name, c in system.goals.items():
                diff = abs(float(c @ oracle) - row["delivered"][name])
                for policy in ("b1", "babs", "b2"):
                    self.assertLessEqual(diff, row[policy][name] + 1.e-11)

        _, _, rows = num.trace(material, min_steps=12, on_step=score)
        self.assertGreaterEqual(len(rows), 12)
        for method in num.METHODS:
            system, x, rec = num.cold(material, method)
            self.assertEqual(rec["status"], "accepted")
            self.assertEqual(system.signature(), s.signature())
            k = rec["iterations"]
            scipy_x, _ = cg(s.A, s.b, M=preconditioner, rtol=0., atol=0., maxiter=k)
            np.testing.assert_allclose(x, scipy_x, rtol=1.e-13, atol=2.e-15)
            np.testing.assert_array_equal(x, snapshots[k])
            self.assertEqual(rec["delivered"], rows[k-1]["delivered"])
            if method == "fixed10":
                self.assertLessEqual(np.linalg.norm(s.b - s.A @ x), 1.e-10*np.linalg.norm(s.b))
                self.assertFalse(rec["upper_bounds"])
            else:
                for key, bound in rec["upper_bounds"].items():
                    diff = abs(s.goals[key] @ oracle - rec["delivered"][key])
                    self.assertLessEqual(diff, bound + 1.e-11)
                    self.assertLessEqual(bound, 2.5e-6)
                if method in ("b1", "deferred"):
                    self.assertEqual(rec["upper_bounds"], rows[k-1]["b1"])
                if method == "b1":
                    self.assertTrue(all(max(r["b1"].values()) > 2.5e-6 for r in rows[:k-1]))
            components = [rec[name+"_seconds"] for name in
                          ("assembly", "setup", "monitor", "delivery", "primal", "adjoint")]
            self.assertGreaterEqual(min(components), 0.)
            self.assertLessEqual(sum(components), rec["total_seconds"] + 1.e-9)

    def test_trigger_failure_continues_without_restart(self):
        material = field()
        _, _, fixed = num.cold(material, "fixed10")
        k = fixed["iterations"]
        _, _, rows = num.trace(material, min_steps=k+2)
        high, low = (max(rows[i]["b1"].values()) for i in (k-1, k))
        self.assertGreater(high, low)
        target = (high + low) / 2
        _, x, row = num.cold(material, "deferred", target)
        self.assertEqual(row["trigger_step"], k)
        self.assertFalse(row["checkpoints"][-2]["accepted"])
        self.assertEqual(row["status"], "accepted")
        self.assertEqual(row["iterations"], k+1)
        self.assertEqual(fv.array_hash(x), rows[k]["solution_sha256"])
        _, _, insufficient = num.cold(material, "deferred", target, maxiter=k)
        self.assertEqual(insufficient["status"], "maxiter")
        self.assertFalse(insufficient["delivered"])
        _, _, no_gate = num.cold(material, "deferred", 1.e12, maxiter=1)
        self.assertEqual(no_gate["status"], "no_trigger")
        self.assertIsNone(no_gate["trigger_step"])
        self.assertFalse(no_gate["upper_bounds"])
        self.assertFalse(no_gate["delivered"])

    def test_one_true_residual_per_check(self):
        # Count only the original operator, avoiding AMG's separate matrices.
        material = field(4)
        for method in num.METHODS:
            system = fv.assemble(material)
            preconditioner, meta = policies.amg(system.A.copy())
            original = sparse.csr_matrix.__matmul__
            calls = []

            def count(matrix, vector):
                if matrix is system.A:
                    calls.append(1)
                return original(matrix, vector)

            with patch.object(fv, "assemble", return_value=system), \
                    patch.object(policies, "amg", return_value=(preconditioner, meta)), \
                    patch.object(sparse.csr_matrix, "__matmul__", count):
                _, _, rec = num.cold(material, method)
            self.assertEqual(rec["status"], "accepted")
            expected = sum(r["iterations"] + len(r["checkpoints"])
                           for r in itertools.chain([rec], rec["adjoint"].values()))
            self.assertEqual(len(calls), expected)
            if method == "adjoint":
                self.assertEqual(set(rec["adjoint"]), set(fv.WINDOWS))
                for dual in rec["adjoint"].values():
                    self.assertLessEqual(dual["checkpoints"][-1]["relative_residual"], 1.e-10)
                    self.assertGreater(dual["defect_upper"], 0.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
