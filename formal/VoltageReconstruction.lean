import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Algebraic properties of located-event reconstruction, in exact real arithmetic. -/
namespace VoltageReconstruction
open scoped InnerProductSpace BigOperators

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- Difference between any fitted prediction and truth on the same evaluation rows. -/
theorem fixed_rows (prediction oracle truth : E)
    (orth : ⟪prediction - oracle, oracle - truth⟫_ℝ = 0) :
    ‖prediction - truth‖ ^ 2 = ‖prediction - oracle‖ ^ 2 + ‖oracle - truth‖ ^ 2 := by
  have h := norm_add_sq_eq_norm_sq_add_norm_sq_real orth
  rw [sub_add_sub_cancel] at h
  simpa only [pow_two] using h

/-- The least-squares normal equations make every fitted direction orthogonal
    to the residual on the fixed scoring rows. -/
theorem fitted_rows (A : F →ₗ[ℝ] E) (c oracle : F) (truth : E)
    (normal : ∀ z, ⟪A z, A oracle - truth⟫_ℝ = 0) :
    ‖A c - truth‖ ^ 2 = ‖A c - A oracle‖ ^ 2 + ‖A oracle - truth‖ ^ 2 := by
  apply fixed_rows
  simpa only [map_sub] using normal (c - oracle)

/-- Finite-law bias/variance split. The cross term is zero for centered predictions. -/
theorem finite_risk {ι : Type*} [Fintype ι] (w : ι → ℝ) (p : ι → E)
    (mean oracle truth : E) (mass : ∑ i, w i = 1)
    (orth : ∀ i, ⟪p i - oracle, oracle - truth⟫_ℝ = 0)
    (centered : ∑ i, w i • (p i - mean) = 0) :
    ∑ i, w i * ‖p i - truth‖ ^ 2 =
      ‖oracle - truth‖ ^ 2 + ‖mean - oracle‖ ^ 2 + ∑ i, w i * ‖p i - mean‖ ^ 2 := by
  have center := congrArg (fun x : E => ⟪x, mean - oracle⟫_ℝ) centered
  simp only [sum_inner, real_inner_smul_left, inner_zero_left] at center
  have h (i : ι) : w i * ‖p i - truth‖ ^ 2 =
      w i * ‖p i - mean‖ ^ 2 + 2 * (w i * ⟪p i - mean, mean - oracle⟫_ℝ) +
      w i * ‖mean - oracle‖ ^ 2 + w i * ‖oracle - truth‖ ^ 2 := by
    rw [fixed_rows _ _ _ (orth i)]
    have a := norm_add_sq_real (p i - mean) (mean - oracle)
    rw [sub_add_sub_cancel] at a
    rw [a]
    ring
  simp_rw [h]
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, center, mass]
  ring

/-- Coordinate form of tr(A Cov Aᵀ). Each d i is a centered coefficient vector.
    The left side sums the squared prediction deviations over scoring rows. -/
theorem covariance_trace {ι row col : Type*} [Fintype ι] [Fintype row] [Fintype col]
    (w : ι → ℝ) (A : row → col → ℝ) (d : ι → col → ℝ) :
    (∑ i, w i * ∑ r, (∑ j, A r j * d i j)^2) =
    ∑ r, ∑ j, ∑ k, (A r j * A r k) * (∑ i, w i * (d i j * d i k)) := by
  simp_rw [pow_two, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro r _
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro k _
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- A two-row constant fit has minimum 1/2; the remaining zero row fits exactly. -/
theorem changing_rows :
    (∀ c : ℝ, 1/2 ≤ c^2 + (c-1)^2) ∧
    ((1/2 : ℝ)^2 + (1/2-1)^2 = 1/2) ∧ ((0:ℝ)^2 < 1/2) := by
  refine ⟨?_, by norm_num, by norm_num⟩
  intro c
  nlinarith [sq_nonneg (c - 1/2)]

theorem kcl_residual (C : E →ₗ[ℝ] F) (base dx : E) (h : C dx = 0) :
    C (base + dx) = C base := by simp [h]

/-- For b=A p=(A+D) q, compare the two inverse quadratic forms at b. -/
theorem inverse_precision (A D : E →ₗ[ℝ] E) (p q b : E)
    (hA : ∀ x, 0 ≤ ⟪x, A x⟫_ℝ) (hD : ∀ x, 0 ≤ ⟪x, D x⟫_ℝ)
    (symm : ∀ x y, ⟪x, A y⟫_ℝ = ⟪y, A x⟫_ℝ)
    (hp : A p = b) (hq : A q + D q = b) : ⟪q,b⟫_ℝ ≤ ⟪p,b⟫_ℝ := by
  have v := hA (p-q)
  simp only [map_sub, inner_sub_left, inner_sub_right] at v
  rw [symm p q, hp] at v
  have t := congrArg (fun x : E => ⟪q,x⟫_ℝ) hq
  simp only [inner_add_right] at t
  linarith [hD q]

/-- One additional measurement contributes the nonnegative squared response. -/
theorem measurement_precision (B : E →ₗ[ℝ] F) (x : E) :
    0 ≤ ⟪B x,B x⟫_ℝ := by rw [real_inner_self_eq_norm_sq]; positivity

/-- An interpolant which reproduces the selected basis acts only on its residual. -/
theorem interpolation_error (I P : E →ₗ[ℝ] E) (v : E)
    (reproduce : I (P v) = P v) : v - I v = (v - P v) - I (v - P v) := by
  rw [map_sub, reproduce]
  abel

/-- The implemented scalar modal update minimizes its frozen quadratic objective. -/
theorem modal_minimum (h b x : ℝ) (hh : 0 < h) :
    h * (b / h)^2 - 2*b*(b/h) ≤ h*x^2 - 2*b*x := by
  have e : h * (b / h) = b := by field_simp
  nlinarith [mul_nonneg (le_of_lt hh) (sq_nonneg (x - b/h)),
    congrArg (fun t : ℝ => t * x) e, congrArg (fun t : ℝ => t * (b/h)) e]

/-- A whitening factor changes only a constant mode annihilated by the edge Laplacian;
    the Laplacian's output is orthogonal to that mode. -/
theorem whitening_invariance (J L : E →ₗ[ℝ] E) (a : ℝ)
    (kill : ∀ x, L (J x) = 0) (zeroMean : ∀ x, J (L x) = 0) (v : E) :
    let W := fun x : E => x + a • J x
    W (L (W v)) = L v := by simp [kill, zeroMean]

omit [InnerProductSpace ℝ E] in
/-- A closed residual gate restores the original voltage-coordinate estimate. -/
theorem closed_gate (base correction : E) (ρ : ℝ) (closed : ρ ≤ 0) :
    base + (if 0 < ρ then correction else 0) = base := by
  simp [not_lt.mpr closed]

/-- Unlike the historical mixed row/column contraction, the Rayleigh coefficient is
    invariant under independent sign flips of the participating eigenvector. -/
theorem modal_energy_sign (L : E →ₗ[ℝ] E) (q : E) :
    ⟪-q, L (-q)⟫_ℝ = ⟪q, L q⟫_ℝ := by simp

end VoltageReconstruction

