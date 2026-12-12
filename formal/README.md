# Mechanical check of the wall-flux bound

This reconstruction uses Lean 4.36.0 and Mathlib v4.36.0 at
`fc4f59e577feb1a4956671bc04ac18aaaf8cd842`. It formalizes the conditional
real-arithmetic result in the accompanying study.

## Statement and assumptions

`WallFluxCertificate.rounding_aware_cold_wall_certificate` applies to real
vectors indexed by any finite type of size $m$. The definitions of matrix
action, dot product and norms are explicit finite sums. Given

- an ideal matrix $A_0$ with nonpositive off-diagonals, strictly positive
  quadratic form and $A_0\mathbf 1=d_L+d_R$, with $d_L\ge0$ and $0\le c\le d_R$,
- symmetric $A=A_0+D$, $\eta\ge0$, $\mu>0$ and the inequalities
  $\|Dv\|_2\le\eta\|v\|_2$ and $\mu\|v\|_2\le\|Av\|_2$ for all $v$,
- solutions $A_0 z_0=c$, $Az=c$, $Ax_*=b$, any iterate $x$, and enclosures
  $|(b-Ax)_i-\widehat r_i|\le\rho_i$ and $|c^\top x-\widehat J|\le\delta$,

the theorem proves

$$
|c^\top x_*-\widehat J|\le
\max(P,Q)+\|\rho\|_1+
\frac{\eta\sqrt m}{\mu}\left(\|\widehat r\|_1+\|\rho\|_1\right)+\delta.
$$

Here $P=\sum_i\max(\widehat r_i,0)$ and $Q=\sum_i\max(-\widehat r_i,0)$.
Each output has its own $\delta$. A threshold test for two outputs gives
a pass for those two. Simultaneous acceptance of all allowed outputs would
require a valid uniform delivery allowance and the corresponding test.

## Proof map

1. The independent lemma `grounded_positive_form` derives the required
   quadratic positivity for a symmetric nonnegative conductance graph with
   nonnegative wall weights. Each cell must reach a positive wall through
   positive edges. Twice the quadratic form equals twice the wall energy
   plus the ordered edge sum of weighted squared differences. If both
   vanish, zero wall values propagate to every cell along these paths.
2. `inverse_positive` tests $A_0v\ge0$ against $n_i=\min(v_i,0)$. Off-diagonal
   signs give $n^\top A_0n\le n^\top A_0v\le0$, forcing $n=0$.
   `ideal_box` applies this to $z_0$ and $\mathbf1-z_0$.
3. `perturbation` uses $A(z-z_0)=-Dz_0$ and $\|z_0\|_2\le\sqrt m$.
   Each component of the difference is bounded by its Euclidean norm.
   `projection` gives $c^\top(x_*-x)=z^\top(b-Ax)$.
4. `box_bound` bounds the ideal projection by $\max(P,Q)$.
   `box_attained` proves equality is possible over the full unit box by
   selecting a sign mask. Physical adjoints can form a strict subset of
   that box. `sign_gain` proves
   $\max(P,Q)\le\|\widehat r\|_1\le2\max(P,Q)$.
5. The main theorem combines the projection with the supplied local
   error bounds and the triangle inequality. The graph lemma can supply
   its positivity premise whenever the graph representation is available.

The solution equations are mathematical witnesses. No online adjoint solve
is required to evaluate the bound. Construction of those witnesses, the
mapping from CSR data to the ideal graph, the spectral lower-bound formula,
the floating-point formulas for the local enclosures, reductions, software
execution, and physical discretization error lie outside this proof.

## Reproduce the check

Use an existing Git checkout of Mathlib at the exact revision above with its
dependencies and compiled caches, and a Lean 4.36.0 executable. For a new
checkout, inside that Mathlib directory obtain the required compiled imports
with `lake exe cache get Mathlib/Analysis/Real/Sqrt.lean Mathlib/Tactic/Linarith.lean Mathlib/Tactic/Ring.lean`.
Then run the following from this directory using Python 3.11 or newer.

```text
python -X utf8 -B audit.py --mathlib /path/to/mathlib4
```

The optional `--lean /absolute/path/to/lean` selects a specific executable.
The script reports SHA-256 digests, compiles the module in a fresh temporary
directory, imports it independently from `Audit.lean`, and checks the axiom
lists. It uses a single Lean thread. It leaves the supplied Mathlib checkout
unchanged.

The captured local run in [audit.txt](audit.txt) records exit code zero
for both Lean invocations and prints the definitions, exported types and
transitive axiom lists for nine named results. All use only `propext`,
`Classical.choice` and `Quot.sound`. This check rebuilt the local proof against
existing dependency caches.
