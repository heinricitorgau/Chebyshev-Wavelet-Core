/-
Copyright (c) 2026 Kao, En-Tsai. All rights reserved.
Released under the MIT license as described in the file LICENSE.
Authors: Kao, En-Tsai
-/
import MyMathLib.Wavelet.Integration
import MyMathLib.Wavelet.Product

/-!
# Axiom check

Compiling this file fails if a theorem the README cites depends on anything beyond
Lean's three standard axioms: a `sorry` (reported as `sorryAx`) or a custom axiom.
-/

open MyMathLib.Wavelet

/-- info: 'MyMathLib.Wavelet.nblk_coeff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms nblk_coeff

/-- info: 'MyMathLib.Wavelet.integral_chebyshevU_neg_one_one' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms integral_chebyshevU_neg_one_one

/-- info: 'MyMathLib.Wavelet.integral_wavelet_partial' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms integral_wavelet_partial

/-- info: 'MyMathLib.Wavelet.withinCellOrthonormal' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms withinCellOrthonormal

/-- info: 'MyMathLib.Wavelet.U_mul_U' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms U_mul_U

/-- info: 'MyMathLib.Wavelet.pomEntry_symm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms pomEntry_symm

/-- info: 'MyMathLib.Wavelet.pom_projection' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms pom_projection

/-- info: 'MyMathLib.Wavelet.chebyshevU_orthogonality' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms chebyshevU_orthogonality

/-- info: 'MyMathLib.Wavelet.wavelet_orthog_of_cell_ne' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms wavelet_orthog_of_cell_ne
