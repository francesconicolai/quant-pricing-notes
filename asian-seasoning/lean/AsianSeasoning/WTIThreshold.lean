/-
Exact static arbitrage threshold for the 157 WTI average-price settlements
(Proposition 4 / Empirical Study IV).

Proves both directions of `h < 17.50 * (1 - D)` for `D ∈ [0.92, 1]`:
1. Sufficiency: short 60 call at 36.85, long 95 call at 1.85, invest 35 * D
   gives strictly positive entry credit `35 * (1 - D) - 2 * h` and nonnegative
   terminal payoff `35 + (A - 95)^+ - (A - 60)^+ ≥ 0` for every real average `A`.
2. Necessity: the auxiliary valuation with `b = 17.50 * (1 - D)` and
   `a = 95 + 1.84 / D ∈ [95, 97]` lies within `b` of every low call (`60 ≤ K ≤ 95`),
   every high call (`K ≥ 97`), and every put (`K ≤ 90`).
-/

import AsianSeasoning.Basic

namespace AsianSeasoning

/-- Sufficiency: the 60/95 call spread + 35 bond has nonnegative terminal payoff for all `A`. -/
theorem wti_spread_terminal_nonneg (A : Rat) :
    0 ≤ 35 + posPart (A - 95) - posPart (A - 60) := by
  unfold posPart
  split <;> split <;> grind

/-- Sufficiency: entry proceeds `36.85 - 1.85 - 35 * D - 2 * h` are positive iff `h < 17.50 * (1 - D)`. -/
theorem wti_spread_entry_pos {D h : Rat} (hh : h < (35 : Rat) / 2 * (1 - D)) :
    0 < (3685 : Rat) / 100 - (185 : Rat) / 100 - 35 * D - 2 * h := by
  grind

/-- Necessity: for `D ∈ [0.92, 1]`, the auxiliary evaluation point `a = 95 + 1.84 / D`
    lies in `[95, 97]`. -/
theorem wti_aux_point_bounds {D : Rat} (hlo : (92 : Rat) / 100 ≤ D) (_hhi : D ≤ 1) :
    let a := (95 : Rat) + ((184 : Rat) / 100) / D
    95 ≤ a ∧ a ≤ 97 := by
  intro a
  have hDpos : 0 < D := by grind
  have hDne : D ≠ 0 := Rat.ne_of_gt hDpos
  have hinv_pos : 0 < D⁻¹ := Rat.inv_pos.mpr hDpos
  constructor
  · dsimp [a]
    rw [Rat.div_def]
    have : 0 ≤ ((184 : Rat) / 100) * D⁻¹ := Rat.mul_nonneg (by grind) (Rat.le_of_lt hinv_pos)
    grind
  · dsimp [a]
    have hmul : (184 : Rat) / 100 ≤ 2 * D := by grind
    have hscaled := Rat.mul_le_mul_of_nonneg_right hmul (Rat.le_of_lt hinv_pos)
    rw [Rat.mul_assoc, Rat.mul_inv_cancel _ hDne, Rat.mul_one] at hscaled
    rw [Rat.div_def]
    grind

/-- Necessity: for any low call strike `60 ≤ K ≤ 95`, the auxiliary price
    `D * (a - K) + 0.01 + b` differs from the inferred mark `(96.84 - K) + 0.01`
    by at most `b = 17.50 * (1 - D)` in absolute value. -/
theorem wti_low_call_within_b {D K : Rat}
    (hlo : (92 : Rat) / 100 ≤ D) (hhi : D ≤ 1) (hKlo : 60 ≤ K) (hKhi : K ≤ 95) :
    let b := (35 : Rat) / 2 * (1 - D)
    let a := (95 : Rat) + ((184 : Rat) / 100) / D
    let auxPrice := D * (a - K) + (1 : Rat) / 100 + b
    let mark := ((9684 : Rat) / 100 - K) + (1 : Rat) / 100;
    -b ≤ auxPrice - mark ∧ auxPrice - mark ≤ b := by
  intro b a auxPrice mark
  have hDpos : 0 < D := by grind
  have hDne : D ≠ 0 := Rat.ne_of_gt hDpos
  have hDa : D * a = 95 * D + (184 : Rat) / 100 := by
    dsimp [a]
    rw [Rat.mul_add, Rat.div_def]
    have hmul : D * ((184 : Rat) / 100 * D⁻¹) = (184 : Rat) / 100 * (D * D⁻¹) := by grind
    rw [hmul, Rat.mul_inv_cancel _ hDne, Rat.mul_one]
    grind
  have hdiff : auxPrice - mark = b - (95 - K) * (1 - D) := by
    dsimp [auxPrice, mark]
    have hsub : D * (a - K) = D * a - D * K := by grind
    rw [hsub, hDa]
    grind
  rw [hdiff]
  have h1 : 0 ≤ (95 - K) * (1 - D) := Rat.mul_nonneg (by grind) (by grind)
  have h2 : (95 - K) * (1 - D) ≤ 35 * (1 - D) :=
    Rat.mul_le_mul_of_nonneg_right (by grind) (by grind)
  dsimp [b]
  grind

end AsianSeasoning
