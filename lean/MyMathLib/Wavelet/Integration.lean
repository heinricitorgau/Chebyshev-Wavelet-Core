/-
Copyright (c) 2026 Kao, En-Tsai. All rights reserved.
Released under the MIT license as described in the file LICENSE.
Authors: Kao, En-Tsai
-/
import MyMathLib.Wavelet.ChebyshevU
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.Calculus.Deriv.Polynomial

/-!
# Integrals of second-kind Chebyshev wavelets

Groundwork for the operational matrix of integration (OMI) of Nigam & Alam
(2026), which the MATLAB implementation in `core/build_chebyshev_matrices.m`
builds as

  P = kron(I, Mblk) + kron(strictly upper triangular ones, Nblk).

The two blocks have different analytic content:

* `Nblk` records the integral of a wavelet over the **whole** of its cell. Once
  `t` has passed cell `n` entirely, `∫₀ᵗ ψ_{n,m}` is that constant, which is
  why the block is constant along each row. This is `integral_wavelet_cell`
  below, and it is fully proved: the value is `waveletScale J / 2^J / (m+1)`
  for even `m` and `0` for odd `m`.

* `Mblk` records the *partial* integral `∫_{cellLower}^{t} ψ_{n,m}` for `t`
  inside cell `n`, re-expanded in the cell-`n` basis. This is
  `integral_wavelet_partial` below; `integral_chebyshevU` supplies its analytic input.

The antiderivative used throughout is
`∫_{-1}^{x} U_m = (T_{m+1}(x) - (-1)^{m+1}) / (m+1)`, which follows from
Mathlib's `T_derivative_eq_U`.
-/

namespace MyMathLib.Wavelet

open Real intervalIntegral Polynomial.Chebyshev

/-- The value of `T_{m+1}` at `-1`. -/
theorem T_eval_neg_one_succ (m : ℕ) :
    (T ℝ ((m : ℤ) + 1)).eval (-1) = (-1 : ℝ) ^ (m + 1) := by
  have hc : ((m : ℤ) + 1).natAbs = m + 1 := by omega
  rw [T_eval_neg_one]
  simp [hc]

/-- `U_m` has antiderivative `T_{m+1} / (m+1)`. -/
theorem hasDerivAt_chebyshevT_div (m : ℕ) (x : ℝ) :
    HasDerivAt (fun y : ℝ => (T ℝ ((m : ℤ) + 1)).eval y / (m + 1)) (chebyshevU m x) x := by
  have hm : ((m : ℝ) + 1) ≠ 0 := by positivity
  have hpoly : HasDerivAt (fun y : ℝ => (T ℝ ((m : ℤ) + 1)).eval y)
      ((Polynomial.derivative (T ℝ ((m : ℤ) + 1))).eval x) x := (T ℝ ((m : ℤ) + 1)).hasDerivAt x
  have hd : (Polynomial.derivative (T ℝ ((m : ℤ) + 1))).eval x = ((m : ℝ) + 1) * chebyshevU m x := by
    rw [T_derivative_eq_U]
    simp only [add_sub_cancel_right, Polynomial.eval_mul, Polynomial.eval_intCast]
    rw [chebyshevU_eq_eval]
    push_cast
    ring
  rw [hd] at hpoly
  simpa [mul_div_assoc, mul_div_cancel_left₀ _ hm] using hpoly.div_const ((m : ℝ) + 1)

/-- **The antiderivative of `U_m`.** -/
theorem integral_chebyshevU (m : ℕ) (x : ℝ) :
    (∫ u in (-1 : ℝ)..x, chebyshevU m u)
      = ((T ℝ ((m : ℤ) + 1)).eval x - (-1 : ℝ) ^ (m + 1)) / (m + 1) := by
  have h := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (f := fun y : ℝ => (T ℝ ((m : ℤ) + 1)).eval y / (m + 1))
    (f' := chebyshevU m) (a := (-1 : ℝ)) (b := x)
    (fun y _ => hasDerivAt_chebyshevT_div m y)
    ((continuous_chebyshevU m).intervalIntegrable _ _)
  rw [h, T_eval_neg_one_succ]
  ring

/-- `∫_{-1}^{1} U_m` is `2/(m+1)` at even `m` and `0` at odd `m`.

This is the entry appearing in the `Nblk` block of the OMI. -/
theorem integral_chebyshevU_neg_one_one (m : ℕ) :
    (∫ u in (-1 : ℝ)..1, chebyshevU m u)
      = if Even m then (2 : ℝ) / ((m : ℝ) + 1) else 0 := by
  rw [integral_chebyshevU m 1, T_eval_one]
  rcases Nat.even_or_odd m with hm | hm
  · rw [ite_eq_left hm, (hm.add_one).neg_one_pow]
    ring
  · rw [ite_eq_right (Nat.not_even_iff_odd.mpr hm), (hm.add_one).neg_one_pow]
    ring

/-- **The `Nblk` entry of the OMI.**

The integral of a wavelet over the whole of its own cell. Once `t` has passed
cell `n` entirely, `∫₀ᵗ ψ_{n,m}` is frozen at this constant, which is what makes
the off-diagonal blocks of `P` constant along each row.

The value is `waveletScale J / 2^J / (m+1)` at even `m` and `0` at odd `m`,
matching `Nblk(1:2:M,1) = 2^(-k) * 2 ./ ((0:2:M-1)' + 1)` in the MATLAB
implementation once `k = J + 1` and `waveletScale J = √(2^(J+2)/π)`. -/
theorem integral_wavelet_cell (J n m : ℕ) :
    (∫ t in cell J n, wavelet J n m t)
      = if Even m then waveletScale J / 2 ^ J / ((m : ℝ) + 1) else 0 := by
  have hpow : (0 : ℝ) < 2 ^ (J + 1) := by positivity
  have hpow' : (2 : ℝ) ^ (J + 1) ≠ 0 := ne_of_gt hpow
  have hJ : (0 : ℝ) < 2 ^ J := by positivity
  have hle : cellLower J n ≤ cellUpper J n := by
    simp only [cellLower, cellUpper]
    gcongr
    linarith
  have hEq : Set.EqOn (wavelet J n m)
      (fun t => waveletScale J * chebyshevU m (cellCoordinate J n t)) (cell J n) := by
    intro t ht
    simp only [wavelet, Set.indicator_of_mem ht]
  have hms : MeasurableSet (cell J n) := measurableSet_Ico
  rw [MeasureTheory.setIntegral_congr_fun hms hEq, cell,
    MeasureTheory.integral_Ico_eq_integral_Ioc,
    ← intervalIntegral.integral_of_le hle]
  have haff : ∀ t : ℝ, cellCoordinate J n t = 2 ^ (J + 1) * t + (-(2 * n + 1)) := by
    intro t; simp only [cellCoordinate]; ring
  simp_rw [haff]
  rw [intervalIntegral.integral_comp_mul_add
      (fun x => waveletScale J * chebyshevU m x) hpow' (-(2 * n + 1))]
  have hlo : 2 ^ (J + 1) * cellLower J n + -(2 * (n : ℝ) + 1) = -1 := by
    have h := cellCoordinate_cellLower J n
    simp only [cellCoordinate] at h
    linarith
  have hhi : 2 ^ (J + 1) * cellUpper J n + -(2 * (n : ℝ) + 1) = 1 := by
    have h := cellCoordinate_cellUpper J n
    simp only [cellCoordinate] at h
    linarith
  rw [hlo, hhi, intervalIntegral.integral_const_mul, integral_chebyshevU_neg_one_one]
  rcases Nat.even_or_odd m with hm | hm
  · rw [ite_eq_left hm, ite_eq_left hm, smul_eq_mul, pow_succ]
    have hm1 : ((m : ℝ) + 1) ≠ 0 := by positivity
    field_simp
  · rw [ite_eq_right (Nat.not_even_iff_odd.mpr hm), ite_eq_right (Nat.not_even_iff_odd.mpr hm)]
    simp

/-- **The `Nblk` coefficient, in the form the OMI actually stores.**

For `t` past cell `n`, `∫₀ᵗ ψ_{n,m}` is constant, and on cell `n'` the constant
function is `ψ_{n',0} = waveletScale J`. The OMI entry is therefore the integral
divided by that scale, which is scale-free:

  `Nblk[m, 0] = 1 / (2^J (m+1))` for even `m`, and `0` for odd `m`.

This is exactly `2^(-k) * 2 / (m+1)` with `k = J + 1`, the expression the MATLAB
implementation uses - so the two constructions agree on the whole block, the
normalisation cancelling out as it must. -/
theorem nblk_coeff (J n m : ℕ) :
    (∫ t in cell J n, wavelet J n m t) / waveletScale J
      = if Even m then 1 / (2 ^ J * ((m : ℝ) + 1)) else 0 := by
  have hs : waveletScale J ≠ 0 := ne_of_gt (waveletScale_pos J)
  rw [integral_wavelet_cell]
  rcases Nat.even_or_odd m with hm | hm
  · rw [ite_eq_left hm, ite_eq_left hm]
    field_simp
  · rw [ite_eq_right (Nat.not_even_iff_odd.mpr hm), ite_eq_right (Nat.not_even_iff_odd.mpr hm)]
    simp

/-- `U_{m-1}` with the convention `U_{-1} = 0`, which is what Mathlib's
`U_neg_one` gives and what makes the antiderivative expansion below uniform in
`m` rather than needing a separate case at `m = 0`. -/
noncomputable def chebyshevUPrev : ℕ → ℝ → ℝ
  | 0, _ => 0
  | (m + 1), x => chebyshevU m x

@[simp] theorem chebyshevUPrev_zero (x : ℝ) : chebyshevUPrev 0 x = 0 := rfl

@[simp] theorem chebyshevUPrev_succ (m : ℕ) (x : ℝ) :
    chebyshevUPrev (m + 1) x = chebyshevU m x := rfl

theorem chebyshevUPrev_eq_eval (m : ℕ) (x : ℝ) :
    chebyshevUPrev m x = (U ℝ ((m : ℤ) - 1)).eval x := by
  cases m with
  | zero => simp [U_neg_one]
  | succ m =>
      have hc : ((m + 1 : ℕ) : ℤ) - 1 = (m : ℤ) := by push_cast; ring
      rw [chebyshevUPrev_succ, hc, chebyshevU_eq_eval]

/-- **`T_{m+1}` re-expanded in the `U` basis**, uniformly in `m`.

`2 T_{m+1} = U_{m+1} - U_{m-1}`, which at `m = 0` degenerates correctly to
`2 T_1 = U_1` because `U_{-1} = 0`. -/
theorem two_mul_T_succ_eq (m : ℕ) (x : ℝ) :
    2 * (T ℝ ((m : ℤ) + 1)).eval x = chebyshevU (m + 1) x - chebyshevUPrev m x := by
  have h := two_mul_T_eq_U_sub_U (R := ℝ) ((m : ℤ) - 1)
  have hc : ((m : ℤ) - 1 + 2) = (m : ℤ) + 1 := by ring
  rw [hc] at h
  have := congrArg (Polynomial.eval x) h
  simp only [Polynomial.eval_mul, Polynomial.eval_sub, Polynomial.eval_ofNat] at this
  rw [this, chebyshevUPrev_eq_eval]
  congr 1
  have hc2 : ((m + 1 : ℕ) : ℤ) = (m : ℤ) + 1 := by push_cast; ring
  rw [chebyshevU_eq_eval, hc2]

/-- **The `Mblk` expansion at polynomial level.**

`∫_{-1}^{x} U_m`, written in the `U` basis rather than via `T`. The three terms
are exactly the three nonzero entries of a row of `Mblk`: a `U_{m+1}` term, a
`U_{m-1}` term, and a constant `U_0` term. -/
theorem integral_chebyshevU_expansion (m : ℕ) (x : ℝ) :
    (∫ u in (-1 : ℝ)..x, chebyshevU m u)
      = ((chebyshevU (m + 1) x - chebyshevUPrev m x) / 2 - (-1 : ℝ) ^ (m + 1))
        / ((m : ℝ) + 1) := by
  rw [integral_chebyshevU m x]
  congr 1
  have h := two_mul_T_succ_eq m x
  linarith

/-- The degree-`(m-1)` wavelet on cell `n`, with the `m = 0` case being the
zero function. Mirrors `chebyshevUPrev`. -/
noncomputable def waveletPrev (J n m : ℕ) (t : ℝ) : ℝ :=
  (cell J n).indicator
    (fun s => waveletScale J * chebyshevUPrev m (cellCoordinate J n s)) t

@[simp] theorem waveletPrev_zero (J n : ℕ) (t : ℝ) : waveletPrev J n 0 t = 0 := by
  simp [waveletPrev]

@[simp] theorem waveletPrev_succ (J n m : ℕ) (t : ℝ) :
    waveletPrev J n (m + 1) t = wavelet J n m t := by
  simp [waveletPrev, wavelet]

/-- **The `Mblk` identity.**

For `t` inside cell `n`, the partial integral `∫_{cellLower}^{t} ψ_{n,m}`
expanded in the cell-`n` basis. The three terms on the right are exactly the
three nonzero entries of row `m` of `Mblk`:

* `1 / (2^(J+2) (m+1))` on `ψ_{n,m+1}`,
* `-1 / (2^(J+2) (m+1))` on `ψ_{n,m-1}` (absent at `m = 0`, where
  `waveletPrev` is zero),
* `(-1)^m / (2^(J+1) (m+1))` on `ψ_{n,0}`.

With `k = J + 1` these are MATLAB's `2^(-k)/(2(m+1))`, `-2^(-k)/(2(m+1))` and
`2^(-k)(-1)^m/(m+1)`.

Note this is an *exact* identity between functions. The matrix `Mblk`
truncates it by dropping the `ψ_{n,M}` term at `m = M-1`, which is why the
last row of `P·D = I` deviates by exactly one. -/
theorem integral_wavelet_partial {J n m : ℕ} {t : ℝ} (ht : t ∈ cell J n) :
    (∫ τ in cellLower J n..t, wavelet J n m τ)
      = ((wavelet J n (m + 1) t - waveletPrev J n m t) / 2
          - (-1 : ℝ) ^ (m + 1) * wavelet J n 0 t) / (2 ^ (J + 1) * ((m : ℝ) + 1)) := by
  have hpow : (0 : ℝ) < 2 ^ (J + 1) := by positivity
  have hpow' : (2 : ℝ) ^ (J + 1) ≠ 0 := ne_of_gt hpow
  have hm1 : ((m : ℝ) + 1) ≠ 0 := by positivity
  obtain ⟨htl, htu⟩ := ht
  -- On `[cellLower, t]` the indicator is identically one.
  have hsub : Set.uIcc (cellLower J n) t ⊆ cell J n := by
    rw [Set.uIcc_of_le htl]
    intro s hs
    exact ⟨hs.1, lt_of_le_of_lt hs.2 htu⟩
  have hEq : Set.EqOn (wavelet J n m)
      (fun s => waveletScale J * chebyshevU m (cellCoordinate J n s))
      (Set.uIcc (cellLower J n) t) := by
    intro s hs
    simp only [wavelet, Set.indicator_of_mem (hsub hs)]
  rw [intervalIntegral.integral_congr hEq]
  -- Affine substitution onto `[-1, cellCoordinate J n t]`.
  have haff : ∀ s : ℝ, cellCoordinate J n s = 2 ^ (J + 1) * s + (-(2 * n + 1)) := by
    intro s; simp only [cellCoordinate]; ring
  simp_rw [haff]
  rw [intervalIntegral.integral_comp_mul_add
      (fun x => waveletScale J * chebyshevU m x) hpow' (-(2 * n + 1))]
  have hlo : 2 ^ (J + 1) * cellLower J n + -(2 * (n : ℝ) + 1) = -1 := by
    have h := cellCoordinate_cellLower J n
    simp only [cellCoordinate] at h
    linarith
  have hhi : 2 ^ (J + 1) * t + -(2 * (n : ℝ) + 1) = cellCoordinate J n t := by
    simp only [cellCoordinate]; ring
  rw [hlo, hhi, intervalIntegral.integral_const_mul,
    integral_chebyshevU_expansion m (cellCoordinate J n t)]
  -- Evaluate the wavelets at `t`, which lies in the cell.
  have htmem : t ∈ cell J n := ⟨htl, htu⟩
  simp only [wavelet, waveletPrev, Set.indicator_of_mem htmem, chebyshevU_zero,
    mul_one, smul_eq_mul]
  field_simp

end MyMathLib.Wavelet
