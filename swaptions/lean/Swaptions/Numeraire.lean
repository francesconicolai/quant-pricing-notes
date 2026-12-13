/-
Common-numeraire reduction (Section 1 & Theorem 1).

With `c = α / β`, `N = 1 + c P > 0`, `X = P / N`, `Y = (Q + c P) / N`,
and `k = c + 1 / a` (`a > 0`), proves the exact algebraic identities:
1. Short payer `[1 - (1 + α x) P]^+ = N * [1 - (1 + c + α x) X]^+`.
2. Long payer `[1 - α y P - (1 + β y) Q]^+ = N * [1 - (1 + β y) Y]^+`.
3. Forward swap spread `N * a * (k X - Y)^+ = (P - a Q)^+`.
-/

import Swaptions.Basic

namespace Swaptions

theorem shortSwap_numeraire {P α β x : Rat}
    (_hβ : β ≠ 0) (hN : 0 < 1 + (α / β) * P) :
    let c := α / β
    let N := 1 + c * P
    let X := P / N
    posPart (1 - (1 + α * x) * P) = N * posPart (1 - (1 + c + α * x) * X) := by
  intro c N X
  have hN_ne : N ≠ 0 := Rat.ne_of_gt hN
  rw [← posPart_mul_nonneg (Rat.le_of_lt hN)]
  congr 1
  have hNX : N * X = P := by
    dsimp [X]
    rw [Rat.div_def, Rat.mul_comm N (P * N⁻¹), Rat.mul_assoc, Rat.inv_mul_cancel _ hN_ne, Rat.mul_one]
  have hstep : N * (1 - (1 + c + α * x) * X) = N - (1 + c + α * x) * (N * X) := by grind
  rw [hstep, hNX]
  dsimp [N]
  grind

theorem longSwap_numeraire {P Q α β y : Rat}
    (hβ : β ≠ 0) (hN : 0 < 1 + (α / β) * P) :
    let c := α / β
    let N := 1 + c * P
    let Y := (Q + c * P) / N
    posPart (1 - α * y * P - (1 + β * y) * Q) = N * posPart (1 - (1 + β * y) * Y) := by
  intro c N Y
  have hN_ne : N ≠ 0 := Rat.ne_of_gt hN
  rw [← posPart_mul_nonneg (Rat.le_of_lt hN)]
  congr 1
  have hNY : N * Y = Q + c * P := by
    dsimp [Y]
    rw [Rat.div_def, Rat.mul_comm N ((Q + c * P) * N⁻¹), Rat.mul_assoc,
        Rat.inv_mul_cancel _ hN_ne, Rat.mul_one]
  have hβc : β * c = α := by
    dsimp [c]
    rw [Rat.div_def, Rat.mul_comm β (α * β⁻¹), Rat.mul_assoc, Rat.inv_mul_cancel _ hβ, Rat.mul_one]
  have hstep : N * (1 - (1 + β * y) * Y) = N - (1 + β * y) * (N * Y) := by grind
  rw [hstep, hNY]
  dsimp [N]
  have h1 : β * y * (c * P) = (β * c) * y * P := by grind
  grind

theorem forwardSpread_identity {P Q c a : Rat}
    (ha : 0 < a) (hN : 0 < 1 + c * P) :
    let N := 1 + c * P
    let X := P / N
    let Y := (Q + c * P) / N
    let k := c + 1 / a
    N * a * posPart (k * X - Y) = posPart (P - a * Q) := by
  intro N X Y k
  have hNa_pos : 0 < N * a := Rat.mul_pos hN ha
  have hN_ne : N ≠ 0 := Rat.ne_of_gt hN
  have ha_ne : a ≠ 0 := Rat.ne_of_gt ha
  rw [← posPart_mul_nonneg (Rat.le_of_lt hNa_pos)]
  congr 1
  have hNX : N * X = P := by
    dsimp [X]
    rw [Rat.div_def, Rat.mul_comm N (P * N⁻¹), Rat.mul_assoc, Rat.inv_mul_cancel _ hN_ne, Rat.mul_one]
  have hNY : N * Y = Q + c * P := by
    dsimp [Y]
    rw [Rat.div_def, Rat.mul_comm N ((Q + c * P) * N⁻¹), Rat.mul_assoc,
        Rat.inv_mul_cancel _ hN_ne, Rat.mul_one]
  have hak : a * k = a * c + 1 := by
    dsimp [k]
    rw [Rat.mul_add, Rat.div_def, Rat.one_mul, Rat.mul_inv_cancel _ ha_ne]
  have hstep : N * a * (k * X - Y) = (a * k) * (N * X) - a * (N * Y) := by grind
  rw [hstep, hak, hNX, hNY]
  grind

end Swaptions
