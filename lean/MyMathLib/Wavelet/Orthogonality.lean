/-
Copyright (c) 2026 Kao, En-Tsai. All rights reserved.
Released under the MIT license as described in the file LICENSE.
Authors: Kao, En-Tsai
-/
import MyMathLib.Wavelet.Defs
import MyMathLib.Wavelet.ChebyshevU
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

/-!
# Orthogonality of second-kind Chebyshev wavelets

Orthogonality splits into two cases.

*Across cells* (`n ≠ n'`) it is a support argument and is proved here
unconditionally: distinct dyadic cells are disjoint, so the product of the two
wavelets vanishes identically and the weighted inner product is the integral of
zero.

*Within a cell* (`n = n'`, `m ≠ m'`) it reduces to the classical relation

  ∫_{-1}^{1} U_i(x) U_j(x) √(1 - x²) dx = (π/2) · δ_{ij},

which is **not** in Mathlib — `Mathlib/Analysis/SpecialFunctions/Trigonometric/
Chebyshev/Orthogonality.lean` covers the *first*-kind polynomials against the
weight `1/√(1-x²)`. It is proved here as `chebyshevU_orthogonality`, by the
substitution `x = cos θ`: the weight becomes `sin θ`, each `U_m(cos θ) · sin θ`
becomes `sin ((m+1) θ)` via `Polynomial.Chebyshev.U_real_cos`, and the statement
reduces to orthogonality of sines on `[0, π]`.

Both halves are now theorems. `withinCellOrthonormal` transports the relation
from `[-1, 1]` to a dyadic cell by the affine change of variables
`x = cellCoordinate J n t`, whose Jacobian `2^(J+1)` cancels exactly against
`waveletScale J ^ 2 = 2^(J+2)/π`, leaving `(2/π) · (π/2) = 1` on the diagonal.

The only side condition left for `WeightedOrthonormalBasisContract` is the
`InWeightedL2` membership of each basis function.
-/

namespace MyMathLib.Wavelet

open MeasureTheory Set

variable {J n n' m m' : ℕ}

/-- A wavelet is supported inside its own dyadic cell. -/
theorem support_wavelet_subset (J n m : ℕ) :
    Function.support (wavelet J n m) ⊆ cell J n := by
  intro t ht
  by_contra hc
  exact ht (wavelet_eq_zero_of_notMem J n m hc)

/-- Wavelets attached to distinct cells have disjoint supports. -/
theorem wavelet_support_disjoint (h : n ≠ n') (m m' : ℕ) :
    Disjoint (Function.support (wavelet J n m)) (Function.support (wavelet J n' m')) :=
  (cell_disjoint h).mono (support_wavelet_subset J n m) (support_wavelet_subset J n' m')

/-- **Orthogonality across cells.** If the cells differ the weighted inner
product vanishes, for every degree pair and against any cell's weight. -/
theorem wavelet_orthog_of_cell_ne (h : n ≠ n') (m m' : ℕ) (N : ℕ) :
    weightedInner J N (wavelet J n m) (wavelet J n' m') = 0 := by
  have hzero : ∀ t : ℝ, wavelet J n m t * wavelet J n' m' t * weight J N t = 0 := by
    intro t
    rw [wavelet_mul_wavelet_of_ne h t, zero_mul]
  unfold weightedInner
  simp only [hzero, integral_zero]

/-- The classical orthogonality relation for second-kind Chebyshev polynomials
on `[-1, 1]` against the weight `√(1 - x²)`. Proved below as
`chebyshevU_orthogonality`; kept as a named `Prop` because downstream
statements read more clearly against it. -/
def ChebyshevUOrthogonality : Prop :=
  ∀ i j : ℕ,
    (∫ x in (-1 : ℝ)..1, chebyshevU i x * chebyshevU j x * Real.sqrt (1 - x ^ 2)) =
      if i = j then Real.pi / 2 else 0

/-- **The classical second-kind orthogonality relation, proved.**

The substitution `x = cos θ` turns the weight `√(1-x²)` into `sin θ` and each
`U_m(cos θ) · sin θ` into `sin ((m+1) θ)` by `Polynomial.Chebyshev.U_real_cos`,
reducing the statement to orthogonality of sines on `[0, π]`. -/
theorem chebyshevU_orthogonality : ChebyshevUOrthogonality := by
  intro i j
  have hg : Continuous
      fun x : ℝ => chebyshevU i x * chebyshevU j x * Real.sqrt (1 - x ^ 2) :=
    ((continuous_chebyshevU i).mul (continuous_chebyshevU j)).mul
      (Real.continuous_sqrt.comp (by fun_prop))
  rw [integral_neg_one_to_one_eq _ hg]
  have step : Set.EqOn
      (fun θ : ℝ => Real.sin θ *
        (chebyshevU i (Real.cos θ) * chebyshevU j (Real.cos θ) *
          Real.sqrt (1 - Real.cos θ ^ 2)))
      (fun θ : ℝ => Real.sin ((i + 1 : ℕ) * θ) * Real.sin ((j + 1 : ℕ) * θ))
      (Set.uIcc 0 Real.pi) := by
    intro θ hθ
    have hi := Polynomial.Chebyshev.U_real_cos (θ := θ) (n := (i : ℤ))
    have hj := Polynomial.Chebyshev.U_real_cos (θ := θ) (n := (j : ℤ))
    have hci : (((i : ℤ) : ℝ) + 1) * θ = ((i + 1 : ℕ) : ℝ) * θ := by push_cast; ring
    have hcj : (((j : ℤ) : ℝ) + 1) * θ = ((j + 1 : ℕ) : ℝ) * θ := by push_cast; ring
    rw [hci] at hi
    rw [hcj] at hj
    dsimp only
    rw [sqrt_one_sub_cos_sq hθ, chebyshevU_eq_eval, chebyshevU_eq_eval, ← hi, ← hj]
    ring
  rw [intervalIntegral.integral_congr step,
    integral_sin_mul_sin_pi (Nat.succ_ne_zero i) (Nat.succ_ne_zero j)]
  simp

/-- Orthonormality of the degree family on a single cell. Proved below as
`withinCellOrthonormal`; together with `wavelet_orthog_of_cell_ne` it is what
`WeightedOrthonormalBasisContract` needs beyond `InWeightedL2`. -/
def WithinCellOrthonormal (J n : ℕ) : Prop :=
  ∀ i j : ℕ, weightedInner J n (wavelet J n i) (wavelet J n j) = if i = j then 1 else 0

/-- An in-range cell sits inside the unit interval. -/
theorem cell_subset_Ico {J n : ℕ} (hn : n < 2 ^ J) : cell J n ⊆ Set.Ico (0 : ℝ) 1 := by
  intro t ht
  have hpow : (0 : ℝ) < 2 ^ J := by positivity
  simp only [cell, cellLower, cellUpper, Set.mem_Ico] at ht ⊢
  refine ⟨le_trans ?_ ht.1, lt_of_lt_of_le ht.2 ?_⟩
  · positivity
  · rw [div_le_one hpow]
    have hn' : (n + 1 : ℕ) ≤ 2 ^ J := hn
    exact_mod_cast hn'

/-- The `weightedInner` integrand for two wavelets on the same cell, written as
a single indicator so that `integral_indicator` applies. -/
theorem wavelet_mul_wavelet_weight (J n i j : ℕ) (t : ℝ) :
    wavelet J n i t * wavelet J n j t * weight J n t
      = (cell J n).indicator (fun s => waveletScale J ^ 2 *
          (chebyshevU i (cellCoordinate J n s) * chebyshevU j (cellCoordinate J n s)
            * weight J n s)) t := by
  by_cases ht : t ∈ cell J n
  · simp only [wavelet, Set.indicator_of_mem ht]
    ring
  · simp only [wavelet, Set.indicator_of_notMem ht, zero_mul]

/-- **Orthonormality within a cell.**

The change of variables `x = cellCoordinate J n t` carries the cell onto
`[-1, 1]`; its Jacobian `2^(J+1)` cancels against
`waveletScale J ^ 2 = 2^(J+2)/π`, leaving `(2/π) · (π/2) · δ_ij = δ_ij`. -/
theorem withinCellOrthonormal {J n : ℕ} (hn : n < 2 ^ J) :
    WithinCellOrthonormal J n := by
  intro i j
  have hpow : (0 : ℝ) < 2 ^ (J + 1) := by positivity
  have hpow' : (2 : ℝ) ^ (J + 1) ≠ 0 := ne_of_gt hpow
  have hJ : (0 : ℝ) < 2 ^ J := by positivity
  have hle : cellLower J n ≤ cellUpper J n := by
    simp only [cellLower, cellUpper]
    gcongr
    linarith
  have hms : MeasurableSet (cell J n) := measurableSet_Ico
  unfold weightedInner
  simp_rw [wavelet_mul_wavelet_weight]
  rw [MeasureTheory.integral_indicator hms,
    MeasureTheory.Measure.restrict_restrict hms,
    Set.inter_eq_self_of_subset_left (cell_subset_Ico hn), cell,
    MeasureTheory.integral_Ico_eq_integral_Ioc,
    ← intervalIntegral.integral_of_le hle]
  have haff : ∀ t : ℝ, cellCoordinate J n t = 2 ^ (J + 1) * t + (-(2 * n + 1)) := by
    intro t; simp only [cellCoordinate]; ring
  simp_rw [weight, haff]
  rw [intervalIntegral.integral_comp_mul_add
      (fun x => waveletScale J ^ 2 *
        (chebyshevU i x * chebyshevU j x * Real.sqrt (1 - x ^ 2))) hpow' (-(2 * n + 1))]
  have hlo : 2 ^ (J + 1) * cellLower J n + -(2 * (n : ℝ) + 1) = -1 := by
    have h := cellCoordinate_cellLower J n
    simp only [cellCoordinate] at h
    linarith
  have hhi : 2 ^ (J + 1) * cellUpper J n + -(2 * (n : ℝ) + 1) = 1 := by
    have h := cellCoordinate_cellUpper J n
    simp only [cellCoordinate] at h
    linarith
  rw [hlo, hhi, intervalIntegral.integral_const_mul, chebyshevU_orthogonality i j]
  have hsq : waveletScale J ^ 2 = 2 ^ (J + 2) / Real.pi := by
    have hnn : (0 : ℝ) ≤ 2 ^ (J + 2) / Real.pi := by positivity
    simpa [waveletScale] using Real.sq_sqrt hnn
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  by_cases hEq : i = j
  · simp only [hEq, smul_eq_mul, hsq]
    rw [pow_succ, pow_succ]
    field_simp
    simp
    rw [pow_succ]
    ring
  · simp [hEq, hsq]

/-- The two cases above are jointly what the basis contract asks for on a fixed
cell: within-cell behaviour is `WithinCellOrthonormal`, and every cross-cell
pair already vanishes by `wavelet_orthog_of_cell_ne`. -/
theorem orthonormalBasisContract_of_withinCell (J n : ℕ)
    (hL2 : ∀ m, InWeightedL2 J n (wavelet J n m)) (hw : WithinCellOrthonormal J n) :
    WeightedOrthonormalBasisContract J n (wavelet J n) :=
  ⟨hL2, hw⟩

end MyMathLib.Wavelet
