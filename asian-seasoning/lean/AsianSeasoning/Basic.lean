/-
Basic positive-part and absolute-value helpers over `Rat`.
-/

namespace AsianSeasoning

/-- Positive part `x^+ = max(x, 0)`. -/
def posPart (x : Rat) : Rat :=
  if 0 ≤ x then x else 0

/-- Absolute value `|x|`. -/
def absRat (x : Rat) : Rat :=
  if 0 ≤ x then x else -x

theorem posPart_nonneg (x : Rat) : 0 ≤ posPart x := by
  unfold posPart
  split
  · next h => exact h
  · exact Rat.le_refl

theorem posPart_add_le (x y : Rat) : posPart (x + y) ≤ posPart x + posPart y := by
  unfold posPart
  split <;> split <;> split <;> grind

theorem posPart_mul_nonneg {c x : Rat} (hc : 0 ≤ c) :
    posPart (c * x) = c * posPart x := by
  unfold posPart
  by_cases hx : 0 ≤ x
  · have hcx : 0 ≤ c * x := Rat.mul_nonneg hc hx
    simp only [hx, hcx, ↓reduceIte]
  · by_cases hcx : 0 ≤ c * x
    · have hc0 : c = 0 := by
        by_cases hcpos : 0 < c
        · have : c * x < 0 := by
            have := Rat.mul_pos hcpos (show 0 < -x by grind)
            grind
          exact False.elim (Rat.not_lt.mpr hcx this)
        · grind
      simp [hx, hc0]
    · simp only [hx, hcx, ↓reduceIte, Rat.mul_zero]

end AsianSeasoning
