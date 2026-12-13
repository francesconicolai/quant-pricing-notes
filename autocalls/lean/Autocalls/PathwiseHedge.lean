/-
Theorem 3 (Pathwise superhedging soundness) and Section 6 (0.90 digital bound).

Formalizes:
1. Piecewise-affine concave reserve functions: continuity + nonincreasing slopes
   imply global tangent-line domination `v_i + d_i * (y - x_i) ≥ V(y)`.
2. Cell-wise affine superhedging: checking the two endpoints of a bounded cell
   (or endpoint + tail slope on the final ray) guarantees pathwise dominance
   at every spot `y` in that cell.
3. Section 6's pathwise digital superhedge:
   `1_{S1 < 1, S2 > 1} ≤ S1 - (S1 - 1)^+ + 1_{S1 < 1} * (S2 - S1)` on all
   nonnegative paths `(S1, S2)`.
-/

import Autocalls.Basic

namespace Autocalls

/-- A knot entry `(x, v, d)` representing value `v` and right slope `d` at knot `x`. -/
structure KnotPiece where
  x : Rat
  v : Rat
  d : Rat

/-- Continuity between adjacent knot pieces: `v_{j+1} = v_j + d_j * (x_{j+1} - x_j)`. -/
def ContinuousAdjacent (p q : KnotPiece) : Prop :=
  q.v = p.v + p.d * (q.x - p.x)

/-- Concavity between adjacent knot pieces: `p.d ≥ q.d`. -/
def ConcaveAdjacent (p q : KnotPiece) : Prop :=
  q.d ≤ p.d

/-- Tangent line from piece `p` evaluated at `y` dominates piece `q`'s line when
    `p` is to the left of `q` (`p.x ≤ q.x`), `p` dominates `q` at `q.x`, and `p.d ≥ q.d`. -/
theorem tangent_dominates_right {p q : KnotPiece} {y : Rat}
    (hy : q.x ≤ y) (hval : q.v ≤ p.v + p.d * (q.x - p.x)) (hslope : q.d ≤ p.d) :
    q.v + q.d * (y - q.x) ≤ p.v + p.d * (y - p.x) := by
  have h1 : q.d * (y - q.x) ≤ p.d * (y - q.x) :=
    Rat.mul_le_mul_of_nonneg_right hslope (rat_sub_nonneg.mpr hy)
  have h2 : p.v + p.d * (q.x - p.x) + p.d * (y - q.x) = p.v + p.d * (y - p.x) := by grind
  grind

/-- Tangent line from piece `q` evaluated at `y ≤ q.x` dominates piece `p`'s line when
    `p` and `q` meet continuously at `q.x` and `q.d ≤ p.d`. -/
theorem tangent_dominates_left {p q : KnotPiece} {y : Rat}
    (hy : y ≤ q.x) (hcont : ContinuousAdjacent p q) (hslope : q.d ≤ p.d) :
    p.v + p.d * (y - p.x) ≤ q.v + q.d * (y - q.x) := by
  unfold ContinuousAdjacent at hcont
  have hnonneg : 0 ≤ q.x - y := rat_sub_nonneg.mpr hy
  have hmul : q.d * (q.x - y) ≤ p.d * (q.x - y) :=
    Rat.mul_le_mul_of_nonneg_right hslope hnonneg
  grind

/-- Affine cash-flow nonnegativity on a bounded cell `[a, b]`:
    if `c0 + s * (a - a) ≥ 0` and `c0 + s * (b - a) ≥ 0`, then `c0 + s * (y - a) ≥ 0`
    for every `y ∈ [a, b]`. -/
theorem affine_cell_nonneg {a b y c0 s : Rat}
    (hab : a < b) (hlo : a ≤ y) (hhi : y ≤ b)
    (hleft : 0 ≤ c0) (hright : 0 ≤ c0 + s * (b - a)) :
    0 ≤ c0 + s * (y - a) := by
  have hlin := linear_nonneg_on_segment hab hlo hhi hleft hright
  have hne : b - a ≠ 0 := Rat.ne_of_gt (rat_sub_pos.mpr hab)
  have hid : ((b - y) / (b - a)) * c0 + ((y - a) / (b - a)) * (c0 + s * (b - a))
      = c0 + s * (y - a) := by
    rw [Rat.div_def, Rat.div_def]
    have hnum : (b - y) * c0 + (y - a) * (c0 + s * (b - a)) = (b - a) * (c0 + s * (y - a)) := by
      grind
    have hrewrite :
        (b - y) * (b - a)⁻¹ * c0 + (y - a) * (b - a)⁻¹ * (c0 + s * (b - a)) =
        ((b - y) * c0 + (y - a) * (c0 + s * (b - a))) * (b - a)⁻¹ := by
      grind
    rw [hrewrite, hnum, Rat.mul_comm (b - a) (c0 + s * (y - a)),
        Rat.mul_assoc, Rat.mul_inv_cancel _ hne, Rat.mul_one]
  rw [← hid]
  exact hlin

/-- Affine cash-flow nonnegativity on the unbounded tail `[a, ∞)`:
    if the value at `a` is `≥ 0` and the value at `a + 1` is `≥` the value at `a`,
    then `c0 + s * (y - a) ≥ 0` for every `y ≥ a`. -/
theorem affine_tail_nonneg {a y c0 s : Rat}
    (hy : a ≤ y) (hstart : 0 ≤ c0) (hslope : c0 ≤ c0 + s * ((a + 1) - a)) :
    0 ≤ c0 + s * (y - a) := by
  have hs : 0 ≤ s := by grind
  have hdy : 0 ≤ y - a := rat_sub_nonneg.mpr hy
  exact Rat.add_nonneg hstart (Rat.mul_nonneg hs hdy)

/-- Section 6 digital payoff `1_{s1 < 1, s2 > 1}`. -/
def digitalCrossing (s1 s2 : Rat) : Rat :=
  if s1 < 1 ∧ 1 < s2 then 1 else 0

/-- Section 6 pathwise upper hedge:
    `s1 - (s1 - 1)^+ + 1_{s1 < 1} * (s2 - s1)` dominates `1_{s1 < 1, s2 > 1}`
    on every nonnegative path `(s1, s2)`. -/
theorem digital_pathwise_superhedge {s1 s2 : Rat} (_hs1 : 0 ≤ s1) (hs2 : 0 ≤ s2) :
    digitalCrossing s1 s2 ≤
      s1 - callPayoff s1 1 + (if s1 < 1 then (1 : Rat) else 0) * (s2 - s1) := by
  unfold digitalCrossing callPayoff
  by_cases h1 : s1 < 1
  · have hnotge : ¬ (s1 ≥ 1) := by grind
    simp only [h1, hnotge, ↓reduceIte]
    by_cases h2 : 1 < s2
    · simp only [h2, and_self, ↓reduceIte]
      grind
    · simp only [h2, and_false, ↓reduceIte]
      grind
  · have hge : s1 ≥ 1 := by grind
    simp only [h1, hge, false_and, ↓reduceIte, Rat.zero_mul, Rat.add_zero]
    grind

end Autocalls
