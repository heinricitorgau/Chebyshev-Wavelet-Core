/-
Copyright (c) 2026 Kao, En-Tsai. All rights reserved.
Released under the MIT license as described in the file LICENSE.
Authors: Kao, En-Tsai
-/
import MyMathLib.Wavelet.Defs
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Topology.Algebra.Polynomial

/-!
# Bridging to Mathlib's Chebyshev polynomials, and sine orthogonality

Two ingredients for `ChebyshevUOrthogonality`.

`chebyshevU_eq_eval` identifies this development's scalar recurrence with
`Polynomial.Chebyshev.U`, which unlocks `Polynomial.Chebyshev.U_real_cos`:
`U n (cos θ) * sin θ = sin ((n+1) θ)`.

`integral_sin_mul_sin_pi` is the classical orthogonality of sines on `[0, π]`,
obtained from the product-to-sum identity and `∫₀^π cos (kθ) dθ = 0` for
nonzero integer `k`.
-/

namespace MyMathLib.Wavelet

open Real intervalIntegral

/-- The scalar recurrence in `Defs` agrees with Mathlib's Chebyshev
polynomials of the second kind. -/
theorem chebyshevU_eq_eval :
    ∀ (m : ℕ) (x : ℝ), chebyshevU m x = (Polynomial.Chebyshev.U ℝ (m : ℤ)).eval x
  | 0, x => by simp [chebyshevU, Polynomial.Chebyshev.U_zero]
  | 1, x => by simp [chebyshevU, Polynomial.Chebyshev.U_one]
  | (m + 2), x => by
      have hcast : ((m : ℤ) + 2) = ((m + 2 : ℕ) : ℤ) := by push_cast; ring
      have hrec := Polynomial.Chebyshev.U_add_two (R := ℝ) (n := (m : ℤ))
      rw [chebyshevU_succ_succ, chebyshevU_eq_eval (m + 1) x, chebyshevU_eq_eval m x,
        ← hcast, hrec]
      push_cast
      simp [Polynomial.eval_sub, Polynomial.eval_mul, Polynomial.eval_ofNat]

/-- `∫₀^π cos (k θ) dθ = 0` for a nonzero natural `k`. -/
theorem integral_cos_nat_mul_pi {k : ℕ} (hk : k ≠ 0) :
    (∫ θ in (0 : ℝ)..π, Real.cos (k * θ)) = 0 := by
  have hk' : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk
  rw [integral_comp_mul_left (fun x => Real.cos x) hk']
  rw [integral_cos]
  simp [Real.sin_nat_mul_pi]

/-- `∫₀^π cos (k θ) dθ = 0` for a nonzero integer `k`. -/
theorem integral_cos_int_mul_pi {k : ℤ} (hk : k ≠ 0) :
    (∫ θ in (0 : ℝ)..π, Real.cos (k * θ)) = 0 := by
  have hk' : (k : ℝ) ≠ 0 := Int.cast_ne_zero.mpr hk
  rw [integral_comp_mul_left (fun x => Real.cos x) hk', integral_cos]
  simp [Real.sin_int_mul_pi]

/-- Orthogonality of sines on `[0, π]`: for positive naturals `a` and `b`,
`∫₀^π sin (a θ) sin (b θ) dθ = (π/2) δ_{ab}`. -/
theorem integral_sin_mul_sin_pi {a b : ℕ} (ha : a ≠ 0) (hb : b ≠ 0) :
    (∫ θ in (0 : ℝ)..π, Real.sin (a * θ) * Real.sin (b * θ)) =
      if a = b then π / 2 else 0 := by
  have key : ∀ θ : ℝ, Real.sin (a * θ) * Real.sin (b * θ)
      = (Real.cos ((a - b : ℤ) * θ) - Real.cos ((a + b : ℕ) * θ)) / 2 := by
    intro θ
    have h1 : ((a - b : ℤ) : ℝ) * θ = (a : ℝ) * θ - (b : ℝ) * θ := by push_cast; ring
    have h2 : ((a + b : ℕ) : ℝ) * θ = (a : ℝ) * θ + (b : ℝ) * θ := by push_cast; ring
    rw [h1, h2, Real.cos_sub, Real.cos_add]
    ring
  have hI1 : IntervalIntegrable (fun θ : ℝ => Real.cos ((a - b : ℤ) * θ))
      MeasureTheory.volume 0 π := (by fun_prop : Continuous _).intervalIntegrable _ _
  have hI2 : IntervalIntegrable (fun θ : ℝ => Real.cos ((a + b : ℕ) * θ))
      MeasureTheory.volume 0 π := (by fun_prop : Continuous _).intervalIntegrable _ _
  have hsum : (a + b : ℕ) ≠ 0 := fun h => ha (by omega)
  simp_rw [key]
  rw [integral_div, integral_sub hI1 hI2, integral_cos_nat_mul_pi hsum]
  by_cases hEq : a = b
  · -- the difference frequency is zero, leaving `∫₀^π 1 dθ = π`
    subst hEq
    simp
  · -- both frequencies are nonzero, so both integrals vanish
    have hne : ((a : ℤ) - (b : ℤ)) ≠ 0 := by
      simpa [sub_eq_zero, Nat.cast_inj] using hEq
    rw [integral_cos_int_mul_pi hne]
    simp [hEq]

/-- `chebyshevU m` is continuous, via the identification with a polynomial. -/
theorem continuous_chebyshevU (m : ℕ) : Continuous (chebyshevU m) := by
  have h : chebyshevU m = fun x => (Polynomial.Chebyshev.U ℝ (m : ℤ)).eval x := by
    funext x; exact chebyshevU_eq_eval m x
  rw [h]
  exact Polynomial.continuous _

/-- The substitution `x = cos θ` on `[-1, 1]`.

This takes the forward direction of `integral_comp_smul_deriv` with `f = cos`
and `f' = -sin`, which is shorter than routing through `arccos` as Mathlib's
first-kind development does. -/
theorem integral_neg_one_to_one_eq (g : ℝ → ℝ) (hg : Continuous g) :
    (∫ x in (-1 : ℝ)..1, g x) = ∫ θ in (0 : ℝ)..π, Real.sin θ * g (Real.cos θ) := by
  have hderiv : ∀ θ ∈ Set.uIcc (0 : ℝ) π, HasDerivAt Real.cos (-Real.sin θ) θ :=
    fun θ _ => Real.hasDerivAt_cos θ
  have hcont : ContinuousOn (fun θ : ℝ => -Real.sin θ) (Set.uIcc 0 π) :=
    (continuous_neg.comp Real.continuous_sin).continuousOn
  have hsub := intervalIntegral.integral_deriv_smul_comp hderiv hcont hg
  simp only [Real.cos_zero, Real.cos_pi, Function.comp_apply, smul_eq_mul] at hsub
  -- `hsub : ∫ θ in 0..π, -sin θ * g (cos θ) = ∫ u in 1..-1, g u`
  have hflip : (∫ u in (1 : ℝ)..(-1), g u) = -∫ u in (-1 : ℝ)..1, g u :=
    intervalIntegral.integral_symm _ _
  rw [hflip] at hsub
  have hneg : (∫ θ in (0 : ℝ)..π, -Real.sin θ * g (Real.cos θ))
      = -∫ θ in (0 : ℝ)..π, Real.sin θ * g (Real.cos θ) := by
    rw [← intervalIntegral.integral_neg]
    exact intervalIntegral.integral_congr fun θ _ => by ring
  rw [hneg] at hsub
  linarith [hsub]

/-- On `[0, π]` the Chebyshev weight pulls back to `sin θ`. -/
theorem sqrt_one_sub_cos_sq {θ : ℝ} (h : θ ∈ Set.uIcc (0 : ℝ) π) :
    Real.sqrt (1 - Real.cos θ ^ 2) = Real.sin θ := by
  rw [Set.uIcc_of_le Real.pi_pos.le] at h
  have hsin : 0 ≤ Real.sin θ := Real.sin_nonneg_of_mem_Icc h
  have hid : 1 - Real.cos θ ^ 2 = Real.sin θ ^ 2 := by
    have := Real.sin_sq_add_cos_sq θ
    linarith
  rw [hid, Real.sqrt_sq hsin]

end MyMathLib.Wavelet
