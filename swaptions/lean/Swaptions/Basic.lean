/-
Basic positive-part and ordered-field helpers over `Rat`.
-/

namespace Swaptions

/-- Positive part `x^+ = max(x, 0)`. -/
def posPart (x : Rat) : Rat :=
  if 0 ≤ x then x else 0

theorem posPart_nonneg (x : Rat) : 0 ≤ posPart x := by
  unfold posPart
  split
  · next h => exact h
  · exact Rat.le_refl

theorem le_posPart (x : Rat) : x ≤ posPart x := by
  unfold posPart
  split <;> grind

theorem posPart_mono {x y : Rat} (h : x ≤ y) : posPart x ≤ posPart y := by
  unfold posPart
  split <;> split <;> grind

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
        · have hxneg : x < 0 := by grind
          have : c * x < 0 := by
            have := Rat.mul_pos hcpos (show 0 < -x by grind)
            grind
          exact False.elim (Rat.not_lt.mpr hcx this)
        · grind
      simp [hx, hc0]
    · simp only [hx, hcx, ↓reduceIte, Rat.mul_zero]

end Swaptions
