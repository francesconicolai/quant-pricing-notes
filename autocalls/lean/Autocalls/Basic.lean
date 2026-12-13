/-
Basic ordered-field helpers over `Rat`, call payoff `(x - k)^+`,
and two-point interval moment realization.
-/

namespace Autocalls

theorem rat_sub_nonneg {a b : Rat} : 0 ≤ b - a ↔ a ≤ b := by
  have h := Rat.add_le_add_right (a := 0) (b := b - a) (c := a)
  rw [Rat.zero_add, Rat.sub_add_cancel] at h
  exact h.symm

theorem rat_sub_pos {a b : Rat} : 0 < b - a ↔ a < b := by
  have h := Rat.add_lt_add_right (a := 0) (b := b - a) (c := a)
  rw [Rat.zero_add, Rat.sub_add_cancel] at h
  exact h.symm

theorem rat_div_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by
  rw [Rat.div_def]
  exact Rat.mul_nonneg ha (Rat.le_of_lt (Rat.inv_pos.mpr hb))

theorem rat_div_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [Rat.div_def]
  exact Rat.mul_pos ha (Rat.inv_pos.mpr hb)

theorem rat_add_div (a b c : Rat) : (a + b) / c = a / c + b / c := by
  rw [Rat.div_def, Rat.div_def, Rat.div_def, Rat.add_mul]

theorem rat_mul_div_assoc (a b c : Rat) : a * (b / c) = (a * b) / c := by
  rw [Rat.div_def, Rat.div_def, Rat.mul_assoc]

theorem rat_mul_div_cancel_left {a b : Rat} (ha : a ≠ 0) : (a * b) / a = b := by
  rw [Rat.div_def, Rat.mul_comm a b, Rat.mul_assoc, Rat.mul_inv_cancel _ ha, Rat.mul_one]

/-- Call payoff `(x - k)^+`. -/
def callPayoff (x k : Rat) : Rat :=
  if x ≥ k then x - k else 0

theorem callPayoff_nonneg (x k : Rat) : 0 ≤ callPayoff x k := by
  unfold callPayoff
  split
  · next h => exact rat_sub_nonneg.mpr h
  · exact Rat.le_refl

theorem callPayoff_eq_zero_of_le {x k : Rat} (h : x ≤ k) : callPayoff x k = 0 := by
  unfold callPayoff
  split
  · next hge =>
    have heq : x = k := Rat.le_antisymm h hge
    rw [heq, Rat.sub_self]
  · rfl

theorem callPayoff_eq_sub_of_ge {x k : Rat} (h : k ≤ x) : callPayoff x k = x - k := by
  unfold callPayoff
  simp [h]

/-- Two-point weights on endpoints `u < v` matching mass `p` and first moment `m`. -/
def twoPointLeft (u v p m : Rat) : Rat := (v * p - m) / (v - u)
def twoPointRight (u v p m : Rat) : Rat := (m - u * p) / (v - u)

/-- The two-point weights sum to the prescribed mass `p`. -/
theorem twoPoint_sum_eq_mass {u v p m : Rat} (huv : u < v) :
    twoPointLeft u v p m + twoPointRight u v p m = p := by
  have hne : v - u ≠ 0 := Rat.ne_of_gt (rat_sub_pos.mpr huv)
  unfold twoPointLeft twoPointRight
  rw [← rat_add_div]
  have hnum : (v * p - m) + (m - u * p) = (v - u) * p := by grind
  rw [hnum, rat_mul_div_cancel_left hne]

/-- The two-point weights reproduce the prescribed first moment `m`. -/
theorem twoPoint_moment_eq {u v p m : Rat} (huv : u < v) :
    u * twoPointLeft u v p m + v * twoPointRight u v p m = m := by
  have hne : v - u ≠ 0 := Rat.ne_of_gt (rat_sub_pos.mpr huv)
  unfold twoPointLeft twoPointRight
  rw [rat_mul_div_assoc, rat_mul_div_assoc, ← rat_add_div]
  have hnum : u * (v * p - m) + v * (m - u * p) = (v - u) * m := by grind
  rw [hnum, rat_mul_div_cancel_left hne]

/-- Nonnegativity of the two-point weights when `u * p ≤ m ≤ v * p`. -/
theorem twoPoint_nonneg {u v p m : Rat} (huv : u < v) (hlo : u * p ≤ m) (hhi : m ≤ v * p) :
    0 ≤ twoPointLeft u v p m ∧ 0 ≤ twoPointRight u v p m := by
  have hpos : 0 < v - u := rat_sub_pos.mpr huv
  exact ⟨rat_div_nonneg (rat_sub_nonneg.mpr hhi) hpos,
         rat_div_nonneg (rat_sub_nonneg.mpr hlo) hpos⟩

/-- Linear interpolation on `[u, v]` preserves nonnegativity. -/
theorem linear_nonneg_on_segment {u v x fu fv : Rat}
    (huv : u < v) (hxlo : u ≤ x) (hxhi : x ≤ v)
    (hfu : 0 ≤ fu) (hfv : 0 ≤ fv) :
    0 ≤ ((v - x) / (v - u)) * fu + ((x - u) / (v - u)) * fv := by
  have hpos : 0 < v - u := rat_sub_pos.mpr huv
  have w1 : 0 ≤ (v - x) / (v - u) := rat_div_nonneg (rat_sub_nonneg.mpr hxhi) hpos
  have w2 : 0 ≤ (x - u) / (v - u) := rat_div_nonneg (rat_sub_nonneg.mpr hxlo) hpos
  exact Rat.add_nonneg (Rat.mul_nonneg w1 hfu) (Rat.mul_nonneg w2 hfv)

end Autocalls
