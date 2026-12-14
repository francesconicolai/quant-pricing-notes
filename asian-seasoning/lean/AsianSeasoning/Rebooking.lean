/-
Exact rebooking (Proposition 1), pathwise vanilla upper hedge,
one-node sharp range inequality (Proposition 2), and uniform cap `alpha * (1 - alpha) <= 1/4`.
-/

import AsianSeasoning.Basic

namespace AsianSeasoning

/-- Proposition 1 (Exact rebooking):
    for `m > 0`, `n > 0`, `alpha = n / m`, and `k = (m * K - P) / n`,
    `((P + sumX) / m - K)^+ = alpha * (sumX / n - k)^+` on every path. -/
theorem exact_rebooking {m n P sumX K : Rat} (hm : 0 < m) (hn : 0 < n) :
    let alpha := n / m
    let k := (m * K - P) / n
    posPart ((P + sumX) / m - K) = alpha * posPart (sumX / n - k) := by
  intro alpha k
  have hm_ne : m ≠ 0 := Rat.ne_of_gt hm
  have hn_ne : n ≠ 0 := Rat.ne_of_gt hn
  have halpha : 0 ≤ alpha := by
    dsimp [alpha]
    rw [Rat.div_def]
    exact Rat.mul_nonneg (Rat.le_of_lt hn) (Rat.le_of_lt (Rat.inv_pos.mpr hm))
  rw [← posPart_mul_nonneg halpha]
  congr 1
  have h1 : alpha * (sumX / n) = sumX / m := by
    dsimp [alpha]
    rw [Rat.div_def, Rat.div_def, Rat.div_def]
    have : n * m⁻¹ * (sumX * n⁻¹) = (n * n⁻¹) * (sumX * m⁻¹) := by grind
    rw [this, Rat.mul_inv_cancel _ hn_ne, Rat.one_mul]
  have h2 : alpha * k = K - P / m := by
    dsimp [alpha, k]
    rw [Rat.div_def, Rat.div_def, Rat.div_def]
    have : n * m⁻¹ * ((m * K - P) * n⁻¹) = (n * n⁻¹) * ((m * K - P) * m⁻¹) := by grind
    rw [this, Rat.mul_inv_cancel _ hn_ne, Rat.one_mul]
    have hdist : (m * K - P) * m⁻¹ = (K * (m * m⁻¹)) - P * m⁻¹ := by grind
    rw [hdist, Rat.mul_inv_cancel _ hm_ne, Rat.mul_one]
  have h3 : (P + sumX) / m - K = P / m + sumX / m - K := by
    rw [Rat.div_def, Rat.div_def, Rat.div_def, Rat.add_mul]
  have h4 : alpha * (sumX / n - k) = alpha * (sumX / n) - alpha * k := by grind
  rw [h4, h1, h2, h3]
  grind

/-- Pathwise vanilla upper hedge for arbitrary finite lists of future fixings:
    `(∑ (X_i - l_i))^+ ≤ ∑ (X_i - l_i)^+`. -/
def sumList : List Rat → Rat
  | [] => 0
  | x :: xs => x + sumList xs

theorem vanilla_upper_hedge (diffs : List Rat) :
    posPart (sumList diffs) ≤ sumList (diffs.map posPart) := by
  induction diffs with
  | nil =>
    simp [sumList, posPart]
  | cons d ds ih =>
    simp only [List.map_cons, sumList]
    have hsub := posPart_add_le d (sumList ds)
    grind

/-- Pointwise inequality behind the one-node sharp range `ℓ(c) = max(0, 1 - (1 - c)/alpha)`:
    for `0 < alpha ≤ 1`, `y = alpha * x`, and `Y ≥ 0`,
    `(Y - y)^+ ≤ alpha * (Y - x)^+ + (1 - alpha) * Y`. -/
theorem oneNode_pointwise_bound {alpha x Y : Rat}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1) (hY : 0 ≤ Y) :
    posPart (Y - alpha * x) ≤ alpha * posPart (Y - x) + (1 - alpha) * Y := by
  unfold posPart
  by_cases h1 : 0 ≤ Y - alpha * x
  · by_cases h2 : 0 ≤ Y - x
    · simp only [h1, h2, ↓reduceIte]
      grind
    · simp only [h1, h2, ↓reduceIte]
      have hprod : 0 ≤ alpha * (x - Y) := Rat.mul_nonneg ha0 (by grind)
      grind
  · by_cases h2 : 0 ≤ Y - x
    · simp only [h1, h2, ↓reduceIte]
      have hterm1 : 0 ≤ alpha * (Y - x) := Rat.mul_nonneg ha0 h2
      have hterm2 : 0 ≤ (1 - alpha) * Y := Rat.mul_nonneg (by grind) hY
      grind
    · simp only [h1, h2, ↓reduceIte]
      have hterm2 : 0 ≤ (1 - alpha) * Y := Rat.mul_nonneg (by grind) hY
      grind

/-- Uniform sharp cap: for `0 ≤ alpha ≤ 1`, `alpha * (1 - alpha) ≤ 1 / 4`. -/
theorem uniform_bound_quarter (alpha : Rat) :
    alpha * (1 - alpha) ≤ (1 : Rat) / 4 := by
  have hsq : 0 ≤ (alpha - (1 : Rat) / 2) * (alpha - (1 : Rat) / 2) := by
    by_cases h : 0 ≤ alpha - (1 : Rat) / 2
    · exact Rat.mul_nonneg h h
    · have hneg : 0 ≤ -(alpha - (1 : Rat) / 2) := by grind
      have := Rat.mul_nonneg hneg hneg
      grind
  grind

end AsianSeasoning
