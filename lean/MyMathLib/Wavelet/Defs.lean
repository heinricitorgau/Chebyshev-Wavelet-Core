/-
Copyright (c) 2026 Kao, En-Tsai. All rights reserved.
Released under the MIT license as described in the file LICENSE.
Authors: Kao, En-Tsai
-/
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Chebyshev.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic

/-!
# Second-kind Chebyshev wavelets

The analytic boundary shared with the numerical MATLAB implementation in
`core/build_chebyshev_matrices.m`.

## Conventions

These definitions deliberately mirror the MATLAB implementation exactly; a
formalisation of a *different* basis would say nothing about that code.
MATLAB uses a one-based resolution level `k ≥ 1` and a one-based cell index
`1 ≤ n ≤ 2^(k-1)`:

  ψ_{n,m}(t) = 2^(k/2) √(2/π) U_m(2^k t - 2n + 1)  on  [(n-1)/2^(k-1), n/2^(k-1))

Here we write `J = k - 1` for the number of dyadic splits and use a zero-based
cell index, which avoids truncated `ℕ` subtraction in every downstream proof.
The dictionary is

  `J = k - 1`,  Lean cell `n`  =  MATLAB cell `n + 1`,

so cell `n` is `[n / 2^J, (n+1) / 2^J)` and the affine coordinate is
`2^(J+1) t - 2n - 1`, which carries that cell onto `[-1, 1)`.
-/

namespace MyMathLib.Wavelet

open MeasureTheory Set

/-- The second-kind Chebyshev polynomials, defined by their scalar recurrence. -/
noncomputable def chebyshevU : ℕ → ℝ → ℝ
  | 0, _ => 1
  | 1, x => 2 * x
  | m + 2, x => 2 * x * chebyshevU (m + 1) x - chebyshevU m x

@[simp] theorem chebyshevU_zero (x : ℝ) : chebyshevU 0 x = 1 := rfl

@[simp] theorem chebyshevU_one (x : ℝ) : chebyshevU 1 x = 2 * x := rfl

/-- The recurrence in the conventional `m + 1` form. -/
theorem chebyshevU_succ_succ (m : ℕ) (x : ℝ) :
    chebyshevU (m + 2) x = 2 * x * chebyshevU (m + 1) x - chebyshevU m x := rfl

/-- Lower endpoint of the `n`-th dyadic cell (`J` splits, zero-based `n`). -/
noncomputable def cellLower (J n : ℕ) : ℝ := (n : ℝ) / 2 ^ J

/-- Upper endpoint of the `n`-th dyadic cell. -/
noncomputable def cellUpper (J n : ℕ) : ℝ := ((n : ℝ) + 1) / 2 ^ J

/-- The `n`-th dyadic cell, half-open as in the MATLAB implementation. -/
noncomputable def cell (J n : ℕ) : Set ℝ := Ico (cellLower J n) (cellUpper J n)

/-- The affine coordinate carrying cell `n` onto `[-1, 1)`. -/
noncomputable def cellCoordinate (J n : ℕ) (t : ℝ) : ℝ := 2 ^ (J + 1) * t - 2 * n - 1

/-- The Chebyshev weight of the second kind, pulled back to cell `n`. -/
noncomputable def weight (J n : ℕ) (t : ℝ) : ℝ :=
  Real.sqrt (1 - cellCoordinate J n t ^ 2)

/-- The MATLAB normalisation `2^(k/2) √(2/π)` with `k = J + 1`, written as a
single square root: `2^((J+1)/2) √(2/π) = √(2^(J+2)/π)`. -/
noncomputable def waveletScale (J : ℕ) : ℝ := Real.sqrt (2 ^ (J + 2) / Real.pi)

/-- The second-kind Chebyshev wavelet, matching the MATLAB convention. -/
noncomputable def wavelet (J n m : ℕ) (t : ℝ) : ℝ :=
  (cell J n).indicator (fun s => waveletScale J * chebyshevU m (cellCoordinate J n s)) t

/-- Weighted inner product against cell `n`'s Chebyshev weight, over the unit
interval. Integrating over all of `[0,1)` is harmless: every wavelet vanishes
off its own cell, so the integrand is supported inside that cell anyway. -/
noncomputable def weightedInner (J n : ℕ) (f g : ℝ → ℝ) : ℝ :=
  ∫ t : ℝ, f t * g t * weight J n t ∂(volume.restrict (Ico (0 : ℝ) 1))

/-- A lightweight contract for the weighted `L²` domain used by this module. -/
def InWeightedL2 (J n : ℕ) (f : ℝ → ℝ) : Prop :=
  AEStronglyMeasurable f (volume.restrict (Ico (0 : ℝ) 1)) ∧
    Integrable (fun t => f t ^ 2 * weight J n t) (volume.restrict (Ico (0 : ℝ) 1))

/-- The weight is nonnegative, as required for a weighted `L²` structure. -/
theorem weight_nonneg (J n : ℕ) (t : ℝ) : 0 ≤ weight J n t :=
  Real.sqrt_nonneg _

/-- The normalisation constant is positive. -/
theorem waveletScale_pos (J : ℕ) : 0 < waveletScale J := by
  have hpi : 0 < Real.pi := Real.pi_pos
  have : (0 : ℝ) < 2 ^ (J + 2) / Real.pi := by positivity
  exact Real.sqrt_pos.mpr this

/-- The affine coordinate sends the lower endpoint of cell `n` to `-1`. -/
theorem cellCoordinate_cellLower (J n : ℕ) :
    cellCoordinate J n (cellLower J n) = -1 := by
  have h : (2 : ℝ) ^ J ≠ 0 := by positivity
  unfold cellCoordinate cellLower
  rw [pow_succ]
  field_simp
  ring

/-- The affine coordinate sends the upper endpoint of cell `n` to `1`. -/
theorem cellCoordinate_cellUpper (J n : ℕ) :
    cellCoordinate J n (cellUpper J n) = 1 := by
  have h : (2 : ℝ) ^ J ≠ 0 := by positivity
  unfold cellCoordinate cellUpper
  rw [pow_succ]
  field_simp
  ring

/-- The zero-order wavelet is the constant basis function on its cell. -/
theorem wavelet_zero (J n : ℕ) (t : ℝ) :
    wavelet J n 0 t = (cell J n).indicator (fun _ => waveletScale J) t := by
  simp [wavelet]

/-- Outside its dyadic cell, the wavelet vanishes. -/
theorem wavelet_eq_zero_of_notMem (J n m : ℕ) {t : ℝ} (ht : t ∉ cell J n) :
    wavelet J n m t = 0 := by
  simp [wavelet, Set.indicator_of_notMem ht]

/-- Distinct dyadic cells at the same level are disjoint. -/
theorem cell_disjoint {J n n' : ℕ} (h : n ≠ n') : Disjoint (cell J n) (cell J n') := by
  have hpow : (0 : ℝ) < 2 ^ J := by positivity
  -- A cell with the smaller index ends no later than the larger one begins.
  have key : ∀ a b : ℕ, a < b → ∀ t : ℝ, t ∈ cell J a → t ∈ cell J b → False := by
    intro a b hab t hta htb
    simp only [cell, cellLower, cellUpper, Set.mem_Ico] at hta htb
    have hab' : (a + 1 : ℕ) ≤ b := hab
    have hle : ((a : ℝ) + 1) ≤ (b : ℝ) := by exact_mod_cast hab'
    have hdiv : ((a : ℝ) + 1) / 2 ^ J ≤ (b : ℝ) / 2 ^ J := by gcongr
    linarith [hta.2, htb.1]
  -- The statement is symmetric, so both orderings reduce to `key`.
  rcases lt_or_gt_of_ne h with hlt | hlt
  · exact Set.disjoint_left.mpr fun t hta htb => key n n' hlt t hta htb
  · exact Set.disjoint_left.mpr fun t hta htb => key n' n hlt t htb hta

/-- Wavelets on distinct cells have pointwise-vanishing product. -/
theorem wavelet_mul_wavelet_of_ne {J n n' m m' : ℕ} (h : n ≠ n') (t : ℝ) :
    wavelet J n m t * wavelet J n' m' t = 0 := by
  by_cases ht : t ∈ cell J n
  · have ht' : t ∉ cell J n' := Set.disjoint_left.mp (cell_disjoint h) ht
    simp [wavelet_eq_zero_of_notMem J n' m' ht']
  · simp [wavelet_eq_zero_of_notMem J n m ht]

/-- Contract for the eventual orthonormal-basis theorem. -/
def WeightedOrthonormalBasisContract (J n : ℕ) (basis : ℕ → ℝ → ℝ) : Prop :=
  (∀ m, InWeightedL2 J n (basis m)) ∧
  (∀ i j, weightedInner J n (basis i) (basis j) = if i = j then 1 else 0)

end MyMathLib.Wavelet
