/-
Copyright (c) 2026 Kao, En-Tsai. All rights reserved.
Released under the MIT license as described in the file LICENSE.
Authors: Kao, En-Tsai
-/
import MyMathLib.Wavelet.Orthogonality
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.MeasureTheory.Function.LocallyIntegrable

/-!
# The product operational matrix (POM)

For a fixed `f`, the POM is the matrix of the multiplication-by-`f` operator in
the wavelet basis:

  `F̃[a, b] = ⟨f · ψ_b, ψ_a⟩_w`.

The MATLAB implementation reaches these entries through the linearisation
`U_l U_j = Σ_r U_{l+j-2r}`, encoded as the `Λ` tensor. That is a *computational*
route; the entries themselves are the inner products above, and the structural
facts below follow from the inner product directly.

Two of these are exactly what `build_chebyshev_matrices(..., 'Verify', true)`
checks numerically as `pomSymmetry` (measured 0, exactly) and `pomProjection`
(measured 5e-15).

`pom_eq_zero_of_cell_ne` also explains *why* the assembled POM is
block-diagonal: it is not an implementation choice but a consequence of the
wavelets on distinct cells having disjoint support.
-/

namespace MyMathLib.Wavelet

open MeasureTheory Set

variable {J n n' : ℕ}

/-- The POM entry for a fixed multiplier `f`: the weighted inner product of
`f · ψ_{n',b}` against `ψ_{n,a}`. -/
noncomputable def pomEntry (J N : ℕ) (f : ℝ → ℝ) (n a n' b : ℕ) : ℝ :=
  weightedInner J N (fun t => f t * wavelet J n' b t) (wavelet J n a)

/-- **The POM is symmetric.**

Immediate from commutativity of multiplication inside the integral. This is the
property MATLAB's `Verify` reports as `pomSymmetry`, measured as exactly `0`. -/
theorem pomEntry_symm (J N : ℕ) (f : ℝ → ℝ) (n a n' b : ℕ) :
    pomEntry J N f n a n' b = pomEntry J N f n' b n a := by
  unfold pomEntry weightedInner
  congr 1
  funext t
  ring

/-- **The POM is block-diagonal.**

Entries linking distinct cells vanish, because the two wavelets have disjoint
support. The block structure of the assembled matrix is therefore forced by the
basis, not chosen by the implementation. -/
theorem pomEntry_eq_zero_of_cell_ne (J N : ℕ) (f : ℝ → ℝ) {n n' : ℕ} (h : n ≠ n')
    (a b : ℕ) : pomEntry J N f n a n' b = 0 := by
  have hzero : ∀ t : ℝ,
      (f t * wavelet J n' b t) * wavelet J n a t * weight J N t = 0 := by
    intro t
    have := wavelet_mul_wavelet_of_ne (J := J) (m := b) (m' := a) (Ne.symm h) t
    calc (f t * wavelet J n' b t) * wavelet J n a t * weight J N t
        = f t * (wavelet J n' b t * wavelet J n a t) * weight J N t := by ring
      _ = f t * 0 * weight J N t := by rw [this]
      _ = 0 := by ring
  unfold pomEntry weightedInner
  simp only [hzero, integral_zero]

/-- The POM entry against a wavelet outside the multiplier's own cell also
vanishes, for the same reason. -/
theorem pomEntry_self_eq_zero_of_cell_ne (J N : ℕ) (f : ℝ → ℝ) {n n' : ℕ}
    (h : n ≠ n') (a b : ℕ) : pomEntry J N f n' b n a = 0 :=
  pomEntry_eq_zero_of_cell_ne J N f (Ne.symm h) b a

section Integrability

/-- `weight` is continuous: `Real.sqrt` is, and so is the affine coordinate. -/
theorem continuous_weight (J n : ℕ) : Continuous (weight J n) := by
  unfold weight cellCoordinate
  fun_prop

/-- The product of two same-cell wavelets against the weight is integrable.

The integrand is an indicator of a continuous function on a bounded cell, so
integrability is just continuity plus boundedness of the cell. This discharges
the side condition needed to move a finite sum through `weightedInner`. -/
theorem integrable_wavelet_mul_wavelet (J n a b : ℕ) :
    Integrable (fun t => wavelet J n a t * wavelet J n b t * weight J n t)
      (volume.restrict (Set.Ico (0 : ℝ) 1)) := by
  have hms : MeasurableSet (cell J n) := measurableSet_Ico
  have hcont : Continuous (fun s : ℝ => waveletScale J ^ 2 *
      (chebyshevU a (cellCoordinate J n s) * chebyshevU b (cellCoordinate J n s)
        * weight J n s)) := by
    have h1 : Continuous (cellCoordinate J n) := by unfold cellCoordinate; fun_prop
    exact continuous_const.mul
      ((((continuous_chebyshevU a).comp h1).mul ((continuous_chebyshevU b).comp h1)).mul
        (continuous_weight J n))
  have hfun : (fun t => wavelet J n a t * wavelet J n b t * weight J n t)
      = (cell J n).indicator (fun s => waveletScale J ^ 2 *
          (chebyshevU a (cellCoordinate J n s) * chebyshevU b (cellCoordinate J n s)
            * weight J n s)) := by
    funext t
    exact wavelet_mul_wavelet_weight J n a b t
  rw [hfun, integrable_indicator_iff hms, IntegrableOn,
    Measure.restrict_restrict hms]
  -- `IntegrableOn` on a bounded cell, from continuity on the closed interval.
  have hIcc : IntegrableOn (fun s : ℝ => waveletScale J ^ 2 *
      (chebyshevU a (cellCoordinate J n s) * chebyshevU b (cellCoordinate J n s)
        * weight J n s)) (Set.Icc (cellLower J n) (cellUpper J n)) volume :=
    hcont.integrableOn_Icc
  exact hIcc.mono_set fun t ht => Set.Ico_subset_Icc_self ht.1

/-- `weightedInner` is homogeneous in its first argument. -/
theorem weightedInner_const_mul (J N : ℕ) (k : ℝ) (F g : ℝ → ℝ) :
    weightedInner J N (fun t => k * F t) g = k * weightedInner J N F g := by
  unfold weightedInner
  rw [← MeasureTheory.integral_const_mul]
  congr 1
  funext t
  ring

/-- `weightedInner` is additive in its first argument over a finite sum. -/
theorem weightedInner_finset_sum (J N : ℕ) (s : Finset ℕ) (F : ℕ → ℝ → ℝ) (g : ℝ → ℝ)
    (hint : ∀ a ∈ s, Integrable (fun t => F a t * g t * weight J N t)
      (volume.restrict (Set.Ico (0 : ℝ) 1))) :
    weightedInner J N (fun t => ∑ a ∈ s, F a t) g
      = ∑ a ∈ s, weightedInner J N (F a) g := by
  unfold weightedInner
  rw [← MeasureTheory.integral_finsetSum s hint]
  congr 1
  funext t
  simp [Finset.sum_mul]

end Integrability

section Projection

/-- **The projection characterisation of the POM.**

Against every retained basis function `ψ_c`, the POM's expansion
`Σ_a F̃[a,b] ψ_a` has the same weighted inner product as `f · ψ_b` itself. That
is exactly the statement that the expansion is the orthogonal projection of
`f · ψ_b` onto the retained span - the residual is orthogonal to every `ψ_c`
with `c` in the index set.

Two things make this work, and both were open until now: `withinCellOrthonormal`
supplies `⟨ψ_a, ψ_c⟩ = δ_{ac}`, and `integrable_wavelet_mul_wavelet` lets the
finite sum move through the integral.

The restriction `c ∈ Finset.range M` is not a technicality but the content of
the truncation: orthogonality of the residual holds for retained degrees only,
which is why `pomProjection` in the MATLAB `Verify` is checked against the
projection integrals rather than against `f · ψ` pointwise. -/
theorem pom_projection {J n : ℕ} (hn : n < 2 ^ J) (f : ℝ → ℝ) (M b c : ℕ)
    (hc : c ∈ Finset.range M) :
    weightedInner J n
        (fun t => ∑ a ∈ Finset.range M, pomEntry J n f n a n b * wavelet J n a t)
        (wavelet J n c)
      = weightedInner J n (fun t => f t * wavelet J n b t) (wavelet J n c) := by
  have hint : ∀ a ∈ Finset.range M,
      Integrable (fun t => (pomEntry J n f n a n b * wavelet J n a t) *
        wavelet J n c t * weight J n t) (volume.restrict (Set.Ico (0 : ℝ) 1)) := by
    intro a _
    have h := (integrable_wavelet_mul_wavelet J n a c).const_mul (pomEntry J n f n a n b)
    refine h.congr ?_
    filter_upwards with t
    ring
  rw [weightedInner_finset_sum J n (Finset.range M)
        (fun a t => pomEntry J n f n a n b * wavelet J n a t) (wavelet J n c) hint]
  have hstep : ∀ a ∈ Finset.range M,
      weightedInner J n (fun t => pomEntry J n f n a n b * wavelet J n a t)
          (wavelet J n c)
        = pomEntry J n f n a n b * (if a = c then 1 else 0) := by
    intro a _
    rw [weightedInner_const_mul, withinCellOrthonormal hn a c]
  rw [Finset.sum_congr rfl hstep]
  simp only [mul_ite, mul_one, mul_zero]
  rw [Finset.sum_ite_eq' (Finset.range M) c (fun a => pomEntry J n f n a n b)]
  rw [ite_eq_left hc]
  rfl

end Projection

section Linearisation

open Polynomial Polynomial.Chebyshev

variable {R : Type*} [CommRing R]

/-- `2X U_k = U_{k+1} + U_{k-1}`, a rearrangement of Mathlib's `U_add_one`. -/
theorem two_X_mul_U (k : ℤ) :
    2 * X * U R k = U R (k + 1) + U R (k - 1) := by
  have h := U_add_one (R := R) k
  rw [h]; ring

/-- **The linearisation of a product of second-kind Chebyshev polynomials.**

`U_l · U_j = Σ_{r=0}^{j} U_{l+j-2r}`.

The usual statement caps the sum at `min l j`. That cap is unnecessary here
because Mathlib indexes `U` over `ℤ` with `U_{-1} = 0` and `U_{-n} = -U_{n-2}`,
so the terms past `min l j` cancel in pairs on their own. Checking `l = 0`,
`j = 3`: `U₃ + U₁ + U₋₁ + U₋₃ = U₃ + U₁ + 0 - U₁ = U₃`, which is `U₀ · U₃`.

This is the identity the MATLAB implementation encodes as the `Λ` tensor,
`Lambda(i+1,j+1,l+1) = 1` for `i = |l-j| : 2 : min(l+j, M-1)`. -/
theorem U_mul_U (l : ℤ) : ∀ j : ℕ,
    (U R l) * (U R (j : ℤ)) = ∑ r ∈ Finset.range (j + 1), U R (l + (j : ℤ) - 2 * (r : ℤ))
  | 0 => by simp
  | 1 => by
      have h := two_X_mul_U (R := R) l
      rw [Finset.sum_range_succ, Finset.sum_range_one]
      push_cast
      rw [U_one]
      calc U R l * (2 * X) = 2 * X * U R l := by ring
        _ = U R (l + 1) + U R (l - 1) := h
        _ = U R (l + 1 - 2 * (0 : ℤ)) + U R (l + 1 - 2 * (1 : ℤ)) := by
              rw [show l + 1 - 2 * (0 : ℤ) = l + 1 by ring,
                  show l + 1 - 2 * (1 : ℤ) = l - 1 by ring]
  | (j + 2) => by
      have hrec : U R ((j : ℤ) + 2) = 2 * X * U R ((j : ℤ) + 1) - U R (j : ℤ) :=
        U_add_two R (j : ℤ)
      have ih1 := U_mul_U l (j + 1)
      have ih0 := U_mul_U l j
      have hcast2 : (((j + 2 : ℕ) : ℤ)) = (j : ℤ) + 2 := by push_cast; ring
      have hcast1 : (((j + 1 : ℕ) : ℤ)) = (j : ℤ) + 1 := by push_cast; ring
      rw [hcast2, hrec]
      rw [hcast1] at ih1
      -- expand `2X · (U_l U_{j+1})` termwise
      have hexp : 2 * X * ((U R l) * (U R ((j : ℤ) + 1)))
          = ∑ r ∈ Finset.range (j + 2),
              (U R (l + (j : ℤ) + 2 - 2 * (r : ℤ)) + U R (l + (j : ℤ) - 2 * (r : ℤ))) := by
        rw [show 2 * X * ((U R l) * (U R ((j : ℤ) + 1)))
              = ∑ r ∈ Finset.range (j + 2), 2 * X * U R (l + ((j : ℤ) + 1) - 2 * (r : ℤ)) by
          rw [← Finset.mul_sum, ← ih1]]
        refine Finset.sum_congr rfl fun r _ => ?_
        rw [two_X_mul_U,
          show l + ((j : ℤ) + 1) - 2 * (r : ℤ) + 1 = l + (j : ℤ) + 2 - 2 * (r : ℤ) by ring,
          show l + ((j : ℤ) + 1) - 2 * (r : ℤ) - 1 = l + (j : ℤ) - 2 * (r : ℤ) by ring]
      calc (U R l) * (2 * X * U R ((j : ℤ) + 1) - U R (j : ℤ))
          = 2 * X * ((U R l) * (U R ((j : ℤ) + 1))) - (U R l) * (U R (j : ℤ)) := by ring
        _ = (∑ r ∈ Finset.range (j + 2),
                (U R (l + (j : ℤ) + 2 - 2 * (r : ℤ)) + U R (l + (j : ℤ) - 2 * (r : ℤ))))
              - ∑ r ∈ Finset.range (j + 1), U R (l + (j : ℤ) - 2 * (r : ℤ)) := by
              rw [hexp, ih0]
        _ = ∑ r ∈ Finset.range (j + 3), U R (l + ((j : ℤ) + 2) - 2 * (r : ℤ)) := by
              rw [Finset.sum_add_distrib, Finset.sum_range_succ
                    (fun r : ℕ => U R (l + (j : ℤ) - 2 * (r : ℤ))) (j + 1)]
              rw [Finset.sum_range_succ
                    (fun r : ℕ => U R (l + ((j : ℤ) + 2) - 2 * (r : ℤ))) (j + 2)]
              have : ∀ r : ℕ, U R (l + (j : ℤ) + 2 - 2 * (r : ℤ))
                  = U R (l + ((j : ℤ) + 2) - 2 * (r : ℤ)) := by
                intro r; congr 1; ring
              simp only [this]
              have hlast : U R (l + (j : ℤ) - 2 * ((j : ℤ) + 1))
                  = U R (l + ((j : ℤ) + 2) - 2 * ((j : ℤ) + 2)) := by
                congr 1; ring
              push_cast at hlast ⊢
              rw [← hlast]
              ring

end Linearisation

end MyMathLib.Wavelet
