/-
Same-expiry static dominance, three-point counterexample,
and analytic Bermudan / midcurve outer bounds (Sections 4, 6, 7).
-/

import Swaptions.Basic

namespace Swaptions

/-- Same-expiry static dominance: for unit accruals and `Q > 0`,
    `[1 - (1 + x) P - (2 + x) Q]^+ ≤ [1 - (1 + x) P]^+`, so `C_L(1 + x) ≤ C_S(x)`. -/
theorem sameExpiry_dominance {P Q x : Rat} (hQ : 0 < Q) (hx : 0 ≤ x) :
    posPart (1 - (1 + x) * P - (2 + x) * Q) ≤ posPart (1 - (1 + x) * P) := by
  apply posPart_mono
  have h2x : 0 ≤ (2 + x) * Q := Rat.mul_nonneg (by grind) (Rat.le_of_lt hQ)
  grind

/-- Exact rational verification of the two-option same-expiry violation (`3.50208 bp` at `x = 5%`). -/
theorem sameExpiry_credit_exact :
    let r : Rat := 24 / 25
    let f : Rat := 1 / r - 1
    let hS : Rat := 6 / 100
    let hF : Rat := 11 / 10
    let bS : Rat := (100 * f - hS) / 99
    let bF : Rat := (100 * f - hF) / 99
    let x : Rat := 5 / 100
    let cS_x : Rat := 10000 * r * r * ((1 / 100) * (hS - x))
    let cL_1x : Rat := 10000 * r * r * r * ((1 / 100) * (hF - (1 + x)))
    0 < bS ∧ bS < f ∧ 0 < bF ∧ bF < f ∧
    cS_x = 92160 / 100000 ∧
    cL_1x = 442368 / 100000 ∧
    cL_1x - cS_x = 350208 / 100000 := by
  refine ⟨by grind, by grind, by grind, by grind, by grind, by grind, by grind⟩

/-- Exact rational verification of the Section 4 three-point counterexample:
    marginal means, later payer `9.8 bp`, and sharp floor `19.6 bp`. -/
theorem threePoint_counterexample_exact :
    let r : Rat := 24 / 25
    let d : Rat := 1 / 500
    let k0 : Rat := 1 + r
    let n : Rat := r * (1 + r)
    let x1 : Rat := (95 / 100) / k0
    let x2 : Rat := (96 / 100) / k0
    let x3 : Rat := (97 / 100) / k0
    let y1 : Rat := 948 / 1000
    let y2 : Rat := 962 / 1000
    let y3 : Rat := 968 / 1000
    let xbar : Rat := (1 / 4) * x1 + (1 / 2) * x2 + (1 / 4) * x3
    let ybar : Rat := (1 / 4) * y1 + (1 / 2) * y2 + (1 / 4) * y3
    let H : Rat := d / x1
    let w : Rat := x1 / (4 * xbar)
    let a : Rat := 1 / r
    let laterBp : Rat := 10000 * (r * r) * a * w * H
    let floorBp : Rat := 10000 * n * a * ((1 / 4) * d + (1 / 4) * d)
    n * xbar = r * r ∧
    n * ybar = r * r + r * r * r ∧
    laterBp = 98 / 10 ∧
    floorBp = 196 / 10 ∧
    floorBp - laterBp = 98 / 10 := by
  refine ⟨by grind, by grind, by grind, by grind, by grind⟩

/-- Pathwise analytic outer bounds for midcurve `M` and Bermudan `B` at a common strike:
    `(U + D)^+ - U^+ ≤ D^+ ≤ W` and `(U + D)^+ ≤ max(U + D, W) ≤ U^+ + W`. -/
theorem bermudan_midcurve_outer_bounds {U D W : Rat} (hW : posPart D ≤ W) :
    posPart (U + D) - posPart U ≤ posPart D ∧
    posPart D ≤ W ∧
    posPart (U + D) ≤ (if U + D ≥ W then U + D else W) ∧
    (if U + D ≥ W then U + D else W) ≤ posPart U + W := by
  have hsub := posPart_add_le U D
  have hU0 : 0 ≤ posPart U := posPart_nonneg U
  have hW0 : 0 ≤ W := Rat.le_trans (posPart_nonneg D) hW
  have hleU : U ≤ posPart U := le_posPart U
  have hleD : D ≤ posPart D := le_posPart D
  refine ⟨by grind, hW, ?_, ?_⟩
  · unfold posPart
    split <;> split <;> grind
  · split <;> grind

end Swaptions
