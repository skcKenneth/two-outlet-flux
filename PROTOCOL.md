# Monitoring frequency and the cost of two certified wall outputs

## Registration and scope

This is a new prospective measurement on previously studied specimens. No held-out
population or attempt to recover missing timings is implied. Fix every case,
source digest, reference, environment, order and rule before timing. Archive the
registration hash with all linked raw and monitoring records. An implementation
failure requires diagnosis, a dated amendment and a new evidence directory. Keep
all original records and exclude post-hoc adjustments from confirmatory claims.

Use the original stored FP64 cell-centred finite-volume system and RHS on the
unit cube. The nine S1–S9 Imperial College sandstones are cropped to the central
192³ voxels. Pore and solid coefficients are 1 and 100, volume averaged onto
24³, 32³ and 96³. The two outlets have cold-face conductance weights on the
opposite y halves of x=1, z in [1/4,3/4). The absolute algebraic budget is
2.5e-6 per delivered outlet. No continuum, discretization, class-wide delivery,
AMG reuse or general hardware claim is made.

## Design

At 96³, compare four policies on each specimen in each of three repetitions.
At 24³ and 32³ run only B1, three times per specimen, for the bound diagnostic.
This yields 81 independent worker launches and 162 timed slots (108 + 54).
The unit of the paired comparison is a rock. Repeats measure timing variation.
The same rock at three sizes does not count as three independent rocks.

Order: Python random.Random(7062027+repeat) shuffles the 27 grid–rock pairs
within each repetition (repeat 1, 2, 3). A seeded permutation of nine rocks
(seed 7062027) indexes the four rows of a Williams square. On the largest grid,
offset the row (0,1,3,2) by rock rank plus 9 times the zero-based repeat modulo
four, using (fixed10,b1,deferred,adjoint). Each policy occupies each position
six or seven times in 27 groups. Workers run serially with one thread per native
pool. No other study, profile, plot, or formal build may run during measurement.

## Execution

A slot starts at fresh assembly, includes fresh symmetric Ruge–Stüben AMG
setup, guard setup, all primal and dual steps and checks, and ends with both
delivered outputs. Charge failed work. Reuse a hierarchy only within a slot.
Image processing, importing libraries, loading pinned reference inputs, scoring,
archival and offline replay are outside the cold clock. Release prior slot
objects before the next slot. Record assembly, AMG and support setup, primal,
dual, monitor, final delivery, elapsed attempt, method position and status.

Use uninterrupted zero-start FP64 PCG, cap 250 steps per linear solve. Recomputed
residuals never overwrite recurrence state. No online policy reads the reference.
A relative threshold means a recomputed 2-norm residual divided by the RHS norm.
Check the fixed criterion every fifth step, on a recurrence trigger and at cap.

* fixed10 returns at the first true relative threshold of 1e-10. It has no
  online error certificate.
* b1 checks both sign-separated bounds after every positive primal step.
* deferred checks the same fixed gate, forms both B1 bounds at its first pass
  using the existing residual, then checks B1 after every subsequent step until
  both pass. No threshold by cap is a failure. Never return unverified outputs.
* adjoint computes both cold adjoints to the fixed threshold with the same
  hierarchy and bounds both output errors every primal step. Include the dual
  residual defect, residual rounding, projection rounding and output allowances.

Use one true residual per checkpoint. Do not compute B2 or the unsigned
diagnostic on the timed path. For P,Q the positive and negative residual masses,
S=P+Q, T the sum of row allowances and E=eta sqrt(m)/lambda_lower, the B1
bound uses max(P,Q)+T+E(S+T)+delta per delivered output. All certificate
operations use conservative enclosures. Assume finite binary64 arithmetic,
round-to-nearest, gradual underflow and conventional bounded-depth reductions.

Each worker has 300 s and a sampled 10 GiB process-tree RSS ceiling, with a
combined 2700 s worker wall budget. Count starts, failures, interruptions and
censoring. Interrupted groups retain charged work and never silently respawn.
Receipt-based resume skips completed groups, conservatively debits the full
allocated cap for an interrupted worker, and lists all unstarted slots.

## Verification and analysis

Use pinned independent same-grid SciPy CG and homogeneous-box inverse references
when operator, field, receipt and vector hashes agree. For each output, add
reference and subtraction uncertainty to the absolute centre difference and
clip the lower endpoint at zero. Require an upper error at most the budget,
reference uncertainty at most 5% of the budget, relative energy upper error at
most 1e-3 and reference energy uncertainty at most 5e-5. Normalize by the lower
bound on the square root of reference face dissipation with imposed wall values.
A certified success also requires both finite on-line bounds within budget.
Any independent lower error above a certificate is a validation failure.

The primary cost contrast at 96³ is deferred / every-step B1. Also report each
policy versus fixed10, and both B1 schedules versus the two-adjoint policy.
For each rock take the ratio of policy medians across three matched, complete,
qualified repetitions. Report all nine ratios, their median, observed range,
counts below one, first-trigger successes and additional steps. No pooling of
times for paired ratios. Mark a comparison incomplete if a rock is missing.
No population inference or preassigned speedup threshold.

Replay one uninterrupted primal path per rock and grid (repeat 1, 27 cases)
after timing. Continue until the latest observed first-repeat stop and the first
passes of B1, Babs and B2 have all occurred, or the cap. Check solution hashes
and delivered values at the recorded stops. Evaluate Babs by replacing max(P,Q)
with S and holding allowances fixed. B2 uses the guarded Euclidean norm and
sqrt(m)(1+eta/lambda_lower). At the first joint B1 pass compare the maximum
over the two outlets for each bound at that same step. Report B2/Babs and
Babs/B1 as well as the combined ratio separately per case. Report each rule's
first passing step and lag from the first independent joint upper-error pass,
including unresolved cases. First independently confirmed passage need not be
the earliest actual passage. At each bound's own first passing step record both
nominal and interval bound/error ratios for all 18 outlets per grid. Use
infinity when the lower error endpoint is zero. Report the median of the lower
and upper endpoints separately with unresolved endpoints retained. No time
saving follows directly from an offline step count.
