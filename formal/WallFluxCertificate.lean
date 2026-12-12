import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# A conditional wall-flux certificate

Real vectors are functions on a finite type; no inverse, norm comparison,
maximum principle or other conclusion is assumed. The hypotheses of the main
theorem are the two operator bounds, exact linear systems, sign/row conditions
on the ideal matrix, and local error enclosures. The graph construction below
also gives a sufficient condition for strict positivity of the quadratic form.
-/

noncomputable section
namespace WallFluxCertificate
open Finset

variable {ι : Type*} [Fintype ι]

def mv (A : ι → ι → ℝ) (v : ι → ℝ) (i : ι) : ℝ := ∑ j, A i j * v j
def dot (x y : ι → ℝ) : ℝ := ∑ i, x i * y i
def l2 (v : ι → ℝ) : ℝ := Real.sqrt (∑ i, v i ^ 2)
def l1 (v : ι → ℝ) : ℝ := ∑ i, |v i|
def P (v : ι → ℝ) : ℝ := ∑ i, max (v i) 0
def Q (v : ι → ℝ) : ℝ := ∑ i, max (-v i) 0
def positiveForm (A : ι → ι → ℝ) : Prop :=
  ∀ v : ι → ℝ, v ≠ 0 → 0 < dot v (mv A v)

theorem mv_sub (A : ι → ι → ℝ) (x y : ι → ℝ) :
    mv A (x - y) = mv A x - mv A y := by
  funext i
  simp only [mv, Pi.sub_apply, mul_sub, sum_sub_distrib]

theorem dot_sub_left (x y v : ι → ℝ) :
    dot (x - y) v = dot x v - dot y v := by
  simp only [dot, Pi.sub_apply, sub_mul, sum_sub_distrib]

theorem dot_sub_right (x y v : ι → ℝ) :
    dot v (x - y) = dot v x - dot v y := by
  simp only [dot, Pi.sub_apply, mul_sub, sum_sub_distrib]

/-- Test the nonpositive part against the system. On the diagonal either
the test vector is zero or the two entries agree. -/
theorem inverse_positive {A : ι → ι → ℝ}
    (hOff : ∀ i j, i ≠ j → A i j ≤ 0) (hPos : positiveForm A)
    {v : ι → ℝ} (h : ∀ i, 0 ≤ mv A v i) : ∀ i, 0 ≤ v i := by
  let n : ι → ℝ := fun i => min (v i) 0
  have hn (i : ι) : n i ≤ 0 := min_le_right _ _
  have hm : dot n (mv A n) ≤ 0 := by
    apply sum_nonpos
    intro i _
    refine le_trans ?_ (mul_nonpos_of_nonpos_of_nonneg (hn i) (h i))
    unfold mv
    rw [mul_sum, mul_sum]
    apply sum_le_sum
    intro j _
    by_cases he : i = j
    · subst j
      rcases le_total (v i) 0 with hi | hi
      · simp only [n, min_eq_left hi, le_refl]
      · simp only [n, min_eq_right hi, zero_mul, le_refl]
    · rw [← mul_assoc, ← mul_assoc]
      exact mul_le_mul_of_nonneg_left (min_le_left _ _)
        (mul_nonneg_of_nonpos_of_nonpos (hn i) (hOff i j he))
  have hz : n = 0 := by
    by_contra hne
    exact (hPos n hne).not_ge hm
  intro i
  exact (congrFun hz i).ge.trans (show n i ≤ v i from min_le_left _ _)

/-- The interval holds for the ideal sensitivity; it need not hold exactly
for the solution at the rounded matrix. -/
theorem ideal_box {A₀ : ι → ι → ℝ} {dL dR c z₀ : ι → ℝ}
    (hOff : ∀ i j, i ≠ j → A₀ i j ≤ 0) (hPos : positiveForm A₀)
    (hRow : mv A₀ 1 = dL + dR) (hL : ∀ i, 0 ≤ dL i)
    (hc : ∀ i, 0 ≤ c i ∧ c i ≤ dR i) (hz₀ : mv A₀ z₀ = c) :
    ∀ i, 0 ≤ z₀ i ∧ z₀ i ≤ 1 := by
  have hl : ∀ i, 0 ≤ mv A₀ z₀ i := by rw [hz₀]; exact fun i => (hc i).1
  have hu : ∀ i, 0 ≤ mv A₀ (1 - z₀) i := by
    rw [mv_sub, hRow, hz₀]
    intro i
    simp only [Pi.sub_apply, Pi.add_apply]
    exact sub_nonneg.mpr ((hc i).2.trans (le_add_of_nonneg_left (hL i)))
  exact fun i => ⟨inverse_positive hOff hPos hl i,
    sub_nonneg.mp (inverse_positive hOff hPos hu i)⟩


/-- Each cell has a path of strictly positive conductances to a cell
carrying positive Dirichlet conductance. Zero-weight edges do not count. -/
inductive Grounded {α : Type*} (g : α → α → ℝ) (d : α → ℝ) : α → Prop
  | wall {i} (hd : 0 < d i) : Grounded g d i
  | step {i j} (hg : 0 < g i j) (rest : Grounded g d j) : Grounded g d i

/-- The ideal graph stencil has a strictly positive quadratic form.
The matrix action is stated as the sum of wall and interior face fluxes. -/
theorem grounded_positive_form {A₀ g : ι → ι → ℝ} {d : ι → ℝ}
    (hg : ∀ i j, 0 ≤ g i j) (hs : ∀ i j, g i j = g j i)
    (hd : ∀ i, 0 ≤ d i) (path : ∀ i, Grounded g d i)
    (stencil : ∀ (v : ι → ℝ) i, mv A₀ v i =
      d i * v i + ∑ j, g i j * (v i - v j)) : positiveForm A₀ := by
  intro v hv
  let F (i j : ι) := v i * (g i j * (v i - v j))
  let E (i j : ι) := g i j * (v i - v j) ^ 2
  let W (i : ι) := d i * v i ^ 2
  have henergy : 2 * dot v (mv A₀ v) = 2 * ∑ i, W i + ∑ i, ∑ j, E i j := by
    have he : (∑ i, ∑ j, E i j) = 2 * ∑ i, ∑ j, F i j := by
      calc
        _ = ∑ i, ∑ j, (F i j + F j i) := by
          apply sum_congr rfl
          intro i _
          apply sum_congr rfl
          intro j _
          unfold E F
          rw [hs j i]
          ring
        _ = _ := by
          simp only [sum_add_distrib]
          rw [sum_comm (f := fun i j => F j i), two_mul]
    rw [he, ← mul_add, ← sum_add_distrib]
    congr 1
    apply sum_congr rfl
    intro i _
    rw [stencil v i, mul_add, mul_sum]
    unfold W F
    ring
  have hE (i j : ι) : 0 ≤ E i j := mul_nonneg (hg i j) (sq_nonneg _)
  have hW (i : ι) : 0 ≤ W i := mul_nonneg (hd i) (sq_nonneg _)
  have H (i : ι) : 0 ≤ ∑ j, E i j := sum_nonneg fun _ _ => hE _ _
  have he : 0 ≤ ∑ i, ∑ j, E i j := sum_nonneg fun _ _ => H _
  have hw : 0 ≤ ∑ i, W i := sum_nonneg fun _ _ => hW _
  by_contra! h
  have hw0 : ∑ i, W i = 0 := by linarith
  have he0 : ∑ i, ∑ j, E i j = 0 := by linarith
  have hzero (i : ι) (p : Grounded g d i) : v i = 0 := by
    induction p with
    | @wall i hi =>
      have hi0 := (sum_eq_zero_iff_of_nonneg (fun i _ => hW i)).mp hw0 i (mem_univ _)
      exact sq_eq_zero_iff.mp ((mul_eq_zero.mp hi0).resolve_left hi.ne')
    | @step i j hij _ ih =>
      have hi0 := (sum_eq_zero_iff_of_nonneg (fun i _ => H i)).mp he0 i (mem_univ _)
      have hj0 := (sum_eq_zero_iff_of_nonneg (fun j _ => hE i j)).mp hi0 j (mem_univ _)
      have eq : v i - v j = 0 :=
        sq_eq_zero_iff.mp ((mul_eq_zero.mp hj0).resolve_left hij.ne')
      exact (sub_eq_zero.mp eq).trans ih
  exact hv (funext fun i => hzero i (path i))


theorem component_le_l2 (v : ι → ℝ) (i : ι) : |v i| ≤ l2 v := by
  rw [← Real.sqrt_sq_eq_abs]
  exact Real.sqrt_le_sqrt (single_le_sum (f := fun j => v j ^ 2)
    (fun j _ => sq_nonneg (v j)) (mem_univ i))

theorem box_l2 {v : ι → ℝ} (h : ∀ i, 0 ≤ v i ∧ v i ≤ 1) :
    l2 v ≤ Real.sqrt (Fintype.card ι : ℝ) := by
  apply Real.sqrt_le_sqrt
  calc
    _ ≤ ∑ _ : ι, (1 : ℝ) := by
      apply sum_le_sum
      intro i _
      simpa using (sq_le_sq₀ (h i).1 zero_le_one).mpr (h i).2
    _ = _ := by simp

def epsilon (ι : Type*) [Fintype ι] (η μ : ℝ) : ℝ :=
  η * Real.sqrt (Fintype.card ι : ℝ) / μ

/-- No positivity of the stored inverse is needed. The perturbation can even
be nondiagonal if the stated operator inequalities still hold. -/
theorem perturbation {A₀ D A : ι → ι → ℝ} {c z₀ z : ι → ℝ} {η μ : ℝ}
    (hA : A = A₀ + D) (hη : 0 ≤ η) (hμ : 0 < μ)
    (hLow : ∀ v, μ * l2 v ≤ l2 (mv A v)) (hD : ∀ v, l2 (mv D v) ≤ η * l2 v)
    (hz₀ : mv A₀ z₀ = c) (hz : mv A z = c)
    (hbox : ∀ i, 0 ≤ z₀ i ∧ z₀ i ≤ 1) :
    l2 (z - z₀) ≤ epsilon ι η μ := by
  have heq : mv A z₀ = mv A₀ z₀ + mv D z₀ := by
    rw [hA]
    funext i
    simp only [mv, Pi.add_apply, add_mul, sum_add_distrib]
  have hdiff : mv A (z - z₀) = -mv D z₀ := by
    rw [mv_sub, hz, heq, hz₀, sub_add_eq_sub_sub, sub_self, zero_sub]
  apply (le_div_iff₀ hμ).mpr
  rw [mul_comm]
  refine (hLow (z - z₀)).trans ?_
  rw [hdiff]
  have hneg (v : ι → ℝ) : l2 (-v) = l2 v := by simp [l2]
  rw [hneg]
  exact (hD z₀).trans (mul_le_mul_of_nonneg_left (box_l2 hbox) hη)

/-- Symmetry transfers the stored equation to the primal residual. -/
theorem projection {A : ι → ι → ℝ} {c z b xstar : ι → ℝ}
    (hSym : ∀ i j, A i j = A j i) (hz : mv A z = c) (hx : mv A xstar = b)
    (x : ι → ℝ) : dot c xstar - dot c x = dot z (b - mv A x) := by
  rw [← dot_sub_right, ← hx, ← mv_sub, ← hz]
  simp only [dot, mv, sum_mul, mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  apply sum_congr rfl
  intro j _
  rw [hSym j i]
  ring


/-- The negative and positive parts can each be attained by a sign mask. -/
theorem box_bound {w : ι → ℝ} (hw : ∀ i, 0 ≤ w i ∧ w i ≤ 1) (v : ι → ℝ) :
    |dot w v| ≤ max (P v) (Q v) := by
  have upper (u : ι → ℝ) : dot w u ≤ P u := by
    apply sum_le_sum
    intro i _
    calc
      _ ≤ w i * max (u i) 0 := mul_le_mul_of_nonneg_left (le_max_left _ _) (hw i).1
      _ ≤ max (u i) 0 := mul_le_of_le_one_left (le_max_right _ _) (hw i).2
  have low : -dot w v ≤ Q v := by
    simpa only [dot, P, Q, Pi.neg_apply, mul_neg, sum_neg_distrib] using upper (-v)
  exact abs_le.mpr ⟨neg_le.mp (low.trans (le_max_right _ _)),
    (upper v).trans (le_max_left _ _)⟩

theorem box_attained (v : ι → ℝ) :
    ∃ w : ι → ℝ, (∀ i, 0 ≤ w i ∧ w i ≤ 1) ∧ |dot w v| = max (P v) (Q v) := by
  let mask (u : ι → ℝ) := fun i => if 0 ≤ u i then (1 : ℝ) else 0
  have hb (u : ι → ℝ) (i : ι) : 0 ≤ mask u i ∧ mask u i ≤ 1 := by
    unfold mask
    split <;> simp
  have hp (u : ι → ℝ) : dot (mask u) u = P u := by
    apply sum_congr rfl
    intro i _
    by_cases hi : 0 ≤ u i
    · simp [mask, hi]
    · simp [mask, hi, max_eq_right (le_of_not_ge hi)]
  rcases le_total (Q v) (P v) with h | h
  · exact ⟨mask v, hb v, (box_bound (hb v) v).antisymm
      (by rw [max_eq_left h, hp]; exact le_abs_self _)⟩
  · refine ⟨mask (-v), hb (-v), (box_bound (hb (-v)) v).antisymm ?_⟩
    have hq : -dot (mask (-v)) v = Q v := by
      simpa only [dot, P, Q, Pi.neg_apply, mul_neg, sum_neg_distrib] using hp (-v)
    rw [max_eq_right h, ← hq]
    exact neg_le_abs _

/-- The sign gain alone cannot exceed two relative to the unsigned sum. -/
theorem sign_gain (v : ι → ℝ) :
    max (P v) (Q v) ≤ l1 v ∧ l1 v ≤ 2 * max (P v) (Q v) := by
  have h : l1 v = P v + Q v := by
    unfold l1 P Q
    rw [← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    rcases le_total 0 (v i) with hi | hi
    · rw [abs_of_nonneg hi, max_eq_left hi, max_eq_right (neg_nonpos.mpr hi), add_zero]
    · rw [abs_of_nonpos hi, max_eq_right hi, max_eq_left (neg_nonneg.mpr hi), zero_add]
  have hp : 0 ≤ P v := sum_nonneg fun _ _ => le_max_right _ _
  have hq : 0 ≤ Q v := sum_nonneg fun _ _ => le_max_right _ _
  rw [h, two_mul]
  exact ⟨max_le (le_add_of_nonneg_right hq) (le_add_of_nonneg_left hp),
    add_le_add (le_max_left _ _) (le_max_right _ _)⟩

theorem dot_bound {w : ι → ℝ} {E : ℝ} (h : ∀ i, |w i| ≤ E) (v : ι → ℝ) :
    |dot w v| ≤ E * l1 v := by
  unfold dot l1
  rw [mul_sum]
  apply (abs_sum_le_sum_abs _ _).trans
  apply sum_le_sum
  intro i _
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_right (h i) (abs_nonneg _)


/-- Conditional exact-real version of the delivered-output certificate.
The conclusion is uniform in a stored, nonnegative load dominated by the
right wall. The delivery bound δ belongs to the selected output. -/
theorem rounding_aware_cold_wall_certificate
    {A₀ D A : ι → ι → ℝ} {dL dR c z₀ z b xstar x rhat ρ : ι → ℝ}
    {η μ Jhat δ : ℝ}
    (hOff : ∀ i j, i ≠ j → A₀ i j ≤ 0) (hPos : positiveForm A₀)
    (hRow : mv A₀ 1 = dL + dR) (hL : ∀ i, 0 ≤ dL i)
    (hc : ∀ i, 0 ≤ c i ∧ c i ≤ dR i)
    (hA : A = A₀ + D) (hSym : ∀ i j, A i j = A j i)
    (hη : 0 ≤ η) (hμ : 0 < μ)
    (hLow : ∀ v, μ * l2 v ≤ l2 (mv A v)) (hD : ∀ v, l2 (mv D v) ≤ η * l2 v)
    (hz₀ : mv A₀ z₀ = c) (hz : mv A z = c) (hx : mv A xstar = b)
    (hr : ∀ i, |(b - mv A x) i - rhat i| ≤ ρ i)
    (hJ : |dot c x - Jhat| ≤ δ) :
    |dot c xstar - Jhat| ≤
      max (P rhat) (Q rhat) + l1 ρ + epsilon ι η μ * (l1 rhat + l1 ρ) + δ := by
  let r := b - mv A x
  have hb := ideal_box hOff hPos hRow hL hc hz₀
  have he := perturbation hA hη hμ hLow hD hz₀ hz hb
  have hd : l1 (r - rhat) ≤ l1 ρ :=
    sum_le_sum fun i _ => (hr i).trans (le_abs_self _)
  have hnorm : l1 r ≤ l1 rhat + l1 ρ := by
    refine le_trans ?_ (add_le_add_right hd (l1 rhat))
    unfold l1
    rw [← sum_add_distrib]
    apply sum_le_sum
    intro i _
    rw [Pi.sub_apply, add_comm]
    exact (by simpa using abs_add_le (r i - rhat i) (rhat i))
  have hbox : ∀ i, |z₀ i| ≤ 1 := fun i => by
    rw [abs_of_nonneg (hb i).1]; exact (hb i).2
  have ht : |dot z₀ r| ≤ max (P rhat) (Q rhat) + l1 ρ := by
    have hd' := dot_bound hbox (r - rhat)
    rw [dot_sub_right, one_mul] at hd'
    have h := add_le_add (hd'.trans hd) (box_bound hb rhat)
    rw [add_comm (l1 ρ)] at h
    exact (by simpa using (abs_add_le (dot z₀ r - dot z₀ rhat) (dot z₀ rhat)).trans h)
  have hchange : |dot z r - dot z₀ r| ≤ epsilon ι η μ * (l1 rhat + l1 ρ) := by
    rw [← dot_sub_left]
    exact (dot_bound (fun i => (component_le_l2 (z - z₀) i).trans he) r).trans
      (mul_le_mul_of_nonneg_left hnorm ((Real.sqrt_nonneg _).trans he))
  refine (abs_sub_le _ (dot c x) _).trans (add_le_add ?_ hJ)
  rw [projection hSym hz hx x]
  have ht' := add_le_add hchange ht
  rw [add_comm (epsilon ι η μ * _)] at ht'
  simpa using (abs_add_le (dot z r - dot z₀ r) (dot z₀ r)).trans ht'

end WallFluxCertificate
