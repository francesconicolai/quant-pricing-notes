/-
Related algebraic bounds (Section 6):
1. Compounded SOFR daily collar identity:
   `U * D = B * R` with `0 < D ≤ B ≤ U` implies `U + D - R - B = (U - B) * (B - D) / B ≥ 0`.
2. Five-currency FX cut inequality (3 vs 2):
   for any five rationals `a1, a2, a3, b1, b2`,
   `∑_{i,j} |a_i - b_j| ≥ |a1 - a2| + |a1 - a3| + |a2 - a3| + |b1 - b2|`.
-/

import AsianSeasoning.Basic

namespace AsianSeasoning

/-- Compounded SOFR daily collar identity and nonnegativity. -/
theorem sofr_collar_identity {U D B R : Rat}
    (hB : 0 < B) (hUB : B ≤ U) (hBD : D ≤ B) (hprod : U * D = B * R) :
    U + D - R - B = (U - B) * (B - D) / B ∧ 0 ≤ U + D - R - B := by
  have hBne : B ≠ 0 := Rat.ne_of_gt hB
  have hinv : 0 < B⁻¹ := Rat.inv_pos.mpr hB
  have heq : U + D - R - B = (U - B) * (B - D) / B := by
    have hnum : (U + D - R - B) * B = (U - B) * (B - D) := by grind
    rw [Rat.div_def, ← hnum, Rat.mul_assoc, Rat.mul_inv_cancel _ hBne, Rat.mul_one]
  refine ⟨heq, ?_⟩
  rw [heq, Rat.div_def]
  exact Rat.mul_nonneg (Rat.mul_nonneg (by grind) (by grind)) (Rat.le_of_lt hinv)

private theorem absRat_triangle (x y z : Rat) :
    absRat (x - z) ≤ absRat (x - y) + absRat (y - z) := by
  unfold absRat
  split <;> split <;> split <;> grind

private theorem absRat_symm (x y : Rat) : absRat (x - y) = absRat (y - x) := by
  unfold absRat
  split <;> split <;> grind

private theorem fx_five_currency_cut_sorted {a1 a2 a3 b1 b2 : Rat}
    (ha12 : a1 ≤ a2) (ha23 : a2 ≤ a3) (_hb12 : b1 ≤ b2) :
    absRat (a1 - a2) + absRat (a1 - a3) + absRat (a2 - a3) + absRat (b1 - b2) ≤
      absRat (a1 - b1) + absRat (a1 - b2) +
      absRat (a2 - b1) + absRat (a2 - b2) +
      absRat (a3 - b1) + absRat (a3 - b2) := by
  have ht1 : absRat (a1 - a3) ≤ absRat (a1 - b1) + absRat (b1 - a3) := absRat_triangle a1 b1 a3
  have ht2 : absRat (a1 - a3) ≤ absRat (a1 - b2) + absRat (b2 - a3) := absRat_triangle a1 b2 a3
  have ht3 : absRat (b1 - b2) ≤ absRat (b1 - a2) + absRat (a2 - b2) := absRat_triangle b1 a2 b2
  rw [absRat_symm b1 a3] at ht1
  rw [absRat_symm b2 a3] at ht2
  rw [absRat_symm b1 a2] at ht3
  have hsum_a : absRat (a1 - a2) + absRat (a2 - a3) = absRat (a1 - a3) := by
    unfold absRat
    have h1 : a1 - a2 ≤ 0 := by grind
    have h2 : a2 - a3 ≤ 0 := by grind
    have h3 : a1 - a3 ≤ 0 := by grind
    split <;> split <;> split <;> grind
  grind

/-- Five-currency FX cut inequality (3 vs 2):
    buying the six cross-group absolute differences and selling the four
    within-group absolute differences is nonnegative for every 5-tuple of rates. -/
theorem fx_five_currency_cut (a1 a2 a3 b1 b2 : Rat) :
    absRat (a1 - a2) + absRat (a1 - a3) + absRat (a2 - a3) + absRat (b1 - b2) ≤
      absRat (a1 - b1) + absRat (a1 - b2) +
      absRat (a2 - b1) + absRat (a2 - b2) +
      absRat (a3 - b1) + absRat (a3 - b2) := by
  have hsym : ∀ x1 x2 x3 y1 y2 : Rat, x1 ≤ x2 → x2 ≤ x3 →
      absRat (x1 - x2) + absRat (x1 - x3) + absRat (x2 - x3) + absRat (y1 - y2) ≤
        absRat (x1 - y1) + absRat (x1 - y2) +
        absRat (x2 - y1) + absRat (x2 - y2) +
        absRat (x3 - y1) + absRat (x3 - y2) := by
    intro x1 x2 x3 y1 y2 h12 h23
    by_cases hy : y1 ≤ y2
    · exact fx_five_currency_cut_sorted h12 h23 hy
    · have hy' : y2 ≤ y1 := by grind
      have h := fx_five_currency_cut_sorted h12 h23 hy'
      rw [absRat_symm y2 y1] at h
      grind
  by_cases h12 : a1 ≤ a2
  · by_cases h23 : a2 ≤ a3
    · exact hsym a1 a2 a3 b1 b2 h12 h23
    · by_cases h13 : a1 ≤ a3
      · have h := hsym a1 a3 a2 b1 b2 h13 (by grind)
        rw [absRat_symm a3 a2] at h; grind
      · have h := hsym a3 a1 a2 b1 b2 (by grind) h12
        rw [absRat_symm a3 a1, absRat_symm a3 a2] at h; grind
  · by_cases h13 : a1 ≤ a3
    · have h := hsym a2 a1 a3 b1 b2 (by grind) h13
      rw [absRat_symm a2 a1] at h; grind
    · by_cases h23 : a2 ≤ a3
      · have h := hsym a2 a3 a1 b1 b2 h23 (by grind)
        rw [absRat_symm a2 a1, absRat_symm a3 a1] at h; grind
      · have h := hsym a3 a2 a1 b1 b2 (by grind) (by grind)
        rw [absRat_symm a3 a2, absRat_symm a3 a1, absRat_symm a2 a1] at h; grind

end AsianSeasoning
