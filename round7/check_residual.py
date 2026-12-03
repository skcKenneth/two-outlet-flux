"""Manufactured and cross-solver checks for the residual-only delivery policies."""

from fractions import Fraction

import numpy as np
from threadpoolctl import threadpool_limits

from round7.residual_numerics import cold, harmonic_norm_bound
from solver import certificate, fv, policies


def rational_dot(c, x):
    return sum((Fraction(float(a)) * Fraction(float(b)) for a, b in zip(c, x)),
               start=Fraction(0))


def check_uniform_cube():
    n = 4
    field = np.ones((n, n, n))
    s = fv.assemble(field)
    exact = np.broadcast_to(1.0 - (np.arange(n) + .5) / n, field.shape).ravel()
    np.testing.assert_array_equal(s.A @ exact, s.b)
    expected = Fraction(1, 4)
    erred = exact.copy()
    erred[s.goals["lower"] > 0] += 2.0**-12
    for name, c in s.goals.items():
        assert rational_dot(c, exact) == expected
        error = abs(rational_dot(c, erred) - expected)
        if name == "lower":
            assert error == Fraction(1, 2048)
        _, rr, _ = certificate.ResidualGuard(s.A).evaluate(s.b, erred)
        assert error <= harmonic_norm_bound(s) * rr
    for method in ("direct", "pcg", "fixed10"):
        _, x, row = cold(field, method)
        assert row["status"] == "accepted"
        assert row["checkpoints"][-1]["accepted"]
        for name, c in s.goals.items():
            actual = abs(Fraction(float(row["delivered"][name])) - expected)
            if method != "fixed10":
                assert actual <= Fraction(float(row["upper_bounds"][name]))
                assert row["upper_bounds"][name] <= 2.5e-6
            assert abs(rational_dot(c, x) - expected) <= 2.5e-6
    # Exact primal or tiny residual still needs an allowance for the returned flux.
    _, _, failed = cold(field, "direct", target=1.e-30)
    assert failed["status"] == "gate_failure" and not failed["checkpoints"][-1]["accepted"]


def check_heterogeneous_cube():
    shape = (12, 12, 12)
    rng = np.random.default_rng(281)
    field = np.exp(rng.uniform(0, np.log(100.), shape))
    s, x, row = cold(field, "fixed10")
    pre, _ = policies.amg(s.A)
    y, steps, status = certificate._pcg(s.A, s.b, pre.matvec, 250, 5, 1.e-10,
                                         lambda step, candidate, rho: rho <= 1.e-10, None)
    assert status == row["status"] and steps == row["iterations"]
    np.testing.assert_array_equal(y, x)
    _, _, refused = cold(field, "pcg", maxiter=1)
    assert refused["status"] == "maxiter" and refused["checkpoints"][-1]["step"] == 1
    _, _, iterative = cold(field, "pcg")
    _, direct_x, direct = cold(field, "direct")
    assert direct["status"] == iterative["status"] == "accepted"
    assert all(not step["accepted"] for step in iterative["checkpoints"][:-1])
    for name in s.goals:
        difference = abs(iterative["delivered"][name] - direct["delivered"][name])
        assert difference <= iterative["upper_bounds"][name] + direct["upper_bounds"][name]
    assert np.isfinite(direct_x).all()


if __name__ == "__main__":
    with threadpool_limits(1):
        check_uniform_cube()
        check_heterogeneous_cube()
    print("Passed uniform exact-flux, refusal, stored-residual and PCG recurrence checks.")
