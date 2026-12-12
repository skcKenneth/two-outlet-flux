"""Identical symmetric V-cycle for every policy, retained from the registered implementation."""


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
