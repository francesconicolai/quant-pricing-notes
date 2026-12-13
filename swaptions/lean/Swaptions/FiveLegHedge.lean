/-
Five-option pathwise superhedge, contingent bond liquidation,
coupon settlement check, and exact payment-delay residual (Sections 3-5).
-/

import Swaptions.Basic

namespace Swaptions

/-- Exact pathwise five-leg dominance inequality:
    for thresholds `tL ≤ tS`, `uL ≤ uS`, and `tL ≤ uL`, the normalized early
    four-option liability is bounded above by `(kX - Y)^+` for all `kX, Y`. -/
theorem fiveLeg_pathwise_dominance {kX Y tL tS uL uS : Rat}
    (ht : tL ≤ tS) (hu : uL ≤ uS) (hdisj : tL ≤ uL) :
    posPart (tL - Y) - posPart (tS - kX) + posPart (kX - uS) - posPart (Y - uL)
      ≤ posPart (kX - Y) := by
  have h1 : posPart (tL - kX) ≤ posPart (tS - kX) := posPart_mono (by grind)
  have h2 : posPart (kX - uS) ≤ posPart (kX - uL) := posPart_mono (by grind)
  suffices htight :
      posPart (tL - Y) - posPart (tL - kX) + posPart (kX - uL) - posPart (Y - uL)
        ≤ posPart (kX - Y) by
    grind
  unfold posPart
  split <;> split <;> split <;> split <;> split <;> grind

/-- Contingent bond-hedge liquidation at `T_1` is always nonnegative. -/
theorem bond_hedge_liquidation (a V : Rat) :
    0 ≤ -1 + a * V + posPart (1 - a * V) := by
  unfold posPart
  split <;> grind

/-- Coupon-level settlement check: `G2 * H1 + H2 = a * (s - t) * (G1 + c) * G2 ≥ 0`. -/
theorem coupon_settlement_nonneg {a s t G1 G2 c : Rat}
    (ha : 0 ≤ a) (hst : t ≤ s) (hG1 : 0 ≤ G1) (hG2 : 0 ≤ G2) (hc : 0 ≤ c) :
    let H1 := a * (s - t) * (G1 + c) - 1 + a * t
    let H2 := (1 - a * t) * G2
    G2 * H1 + H2 = a * (s - t) * (G1 + c) * G2 ∧ 0 ≤ G2 * H1 + H2 := by
  intro H1 H2
  have heq : G2 * H1 + H2 = a * (s - t) * (G1 + c) * G2 := by
    dsimp [H1, H2]; grind
  refine ⟨heq, ?_⟩
  rw [heq]
  have h1 : 0 ≤ s - t := by grind
  have h2 : 0 ≤ G1 + c := Rat.add_nonneg hG1 hc
  exact Rat.mul_nonneg (Rat.mul_nonneg (Rat.mul_nonneg ha h1) h2) hG2

/-- Exact payment-delay residual identity:
    `m * S_x - l * L_y + R_z = (m - l) * (J1 + c * D1) + (1 - l) * (J2 - D1)`. -/
theorem payment_delay_residual {α β x y a J1 J2 D1 D2 : Rat}
    (hβ : β ≠ 0) (hd1 : 1 + α / β + α * x ≠ 0) (hd2 : 1 + β * y ≠ 0) :
    let c := α / β
    let m := (1 + a * c) / (1 + c + α * x)
    let l := a / (1 + β * y)
    let Sx := J1 - (1 + α * x) * D1
    let Ly := J1 - (1 + α * y) * D1 + J2 - (1 + β * y) * D2
    let Rz := J2 - a * D2
    m * Sx - l * Ly + Rz = (m - l) * (J1 + c * D1) + (1 - l) * (J2 - D1) := by
  intro c m l Sx Ly Rz
  have hβc : β * c = α := by
    dsimp [c]
    rw [Rat.div_def, Rat.mul_comm β (α * β⁻¹), Rat.mul_assoc, Rat.inv_mul_cancel _ hβ, Rat.mul_one]
  have hm : m * (1 + c + α * x) = 1 + a * c := by
    dsimp [m]
    rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ hd1, Rat.mul_one]
  have hl : l * (1 + β * y) = a := by
    dsimp [l]
    rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ hd2, Rat.mul_one]
  have hl_alpha : l * (1 + α * y) = l * (1 + c * (β * y)) := by
    have : α * y = c * (β * y) := by rw [← hβc]; grind
    rw [this]
  have hl_c : l * (α * y) = c * (a - l) := by
    have : l * (α * y) = c * (l * (β * y)) := by rw [← hβc]; grind
    rw [this]
    have hly : l * (β * y) = a - l := by grind
    rw [hly]
  have hm_x : m * (1 + α * x) = 1 + a * c - m * c := by grind
  dsimp [Sx, Ly, Rz]
  grind

/-- Exact rational checks for the 25 bp ticket's receiver weights and payment-delay threshold. -/
theorem ticket_weights_exact :
    let m : Rat := 817 / 813
    let l : Rat := 417 / 415
    (m - l) / (l - 1) = 17 / 813 ∧
    m * (2 + 325 / 10000) = 2 + 425 / 10000 ∧
    l * (1 + 375 / 10000) = 1 + 425 / 10000 := by
  refine ⟨by grind, by grind, by grind⟩

end Swaptions
