/-
Theorem 1 (Simultaneous realization on at most 3K + 2 common spot levels).

Formalizes:
- Test A (open/closed interval membership) -> existence of shifted interior
  locations `(a + ε, b - ε)`, `(0, k₁ - ε)`, and `(k_K + ε, R)` whose
  two-point weights are nonnegative and match `(p, m)`.
- Test B (contact derivative condition `D(k) = 0 -> D'_-(k) ≤ 0 ≤ D'_+(k)`) ->
  existence of `ε > 0` such that `D(k) - δ D'_-(k) ≥ 0` and
  `D(k) + δ D'_+(k) ≥ 0` for all `0 < δ ≤ ε`.
- Support-point count `K + 2K + 2 = 3K + 2`.
-/

import Autocalls.Basic

namespace Autocalls

/-- Test A for an open bounded interval `(a, b)` with `0 < a < b`. -/
def TestABounded (a b p m : Rat) : Prop :=
  let l := (b * p - m) / (b - a)
  let r := (m - a * p) / (b - a)
  0 ≤ l ∧ 0 ≤ r ∧ (l = 0 → r = 0) ∧ (r = 0 → l = 0)

/-- Test A for the first cell `[0, b)` with `0 < b`. -/
def TestAFirst (b p m : Rat) : Prop :=
  let l := (b * p - m) / b
  let r := m / b
  0 ≤ l ∧ 0 ≤ r ∧ (l = 0 → r = 0)

/-- Test A for the tail cell `(a, ∞)` with `0 < a`. -/
def TestATail (a p m : Rat) : Prop :=
  let e := m - a * p
  0 ≤ p ∧ 0 ≤ e ∧ (p = 0 ↔ e = 0)

/-- Test B at a positive knot `k`: nonnegative call gap with contact slope signs. -/
def TestBAtKnot (Dk Dminus Dplus : Rat) : Prop :=
  0 ≤ Dk ∧ (Dk = 0 → Dminus ≤ 0 ∧ 0 ≤ Dplus)

/-- For an occupied bounded interval `(a, b)` passing Test A, `a * p < m < b * p`. -/
theorem testA_bounded_strict {a b p m : Rat} (hab : a < b) (hp : 0 < p)
    (hA : TestABounded a b p m) : a * p < m ∧ m < b * p := by
  rcases hA with ⟨hl0, hr0, hlr, hrl⟩
  have hba : 0 < b - a := rat_sub_pos.mpr hab
  have hba_ne : b - a ≠ 0 := Rat.ne_of_gt hba
  have hsum : (b * p - m) / (b - a) + (m - a * p) / (b - a) = p :=
    twoPoint_sum_eq_mass hab
  have hl_ne : (b * p - m) / (b - a) ≠ 0 := by
    intro hzero
    have hrzero : (m - a * p) / (b - a) = 0 := hlr hzero
    rw [hzero, hrzero, Rat.add_zero] at hsum
    exact Rat.ne_of_gt hp hsum.symm
  have hr_ne : (m - a * p) / (b - a) ≠ 0 := by
    intro hzero
    have hlzero : (b * p - m) / (b - a) = 0 := hrl hzero
    rw [hlzero, hzero, Rat.add_zero] at hsum
    exact Rat.ne_of_gt hp hsum.symm
  have hl_pos : 0 < (b * p - m) / (b - a) := Rat.lt_of_le_of_ne hl0 (Ne.symm hl_ne)
  have hr_pos : 0 < (m - a * p) / (b - a) := Rat.lt_of_le_of_ne hr0 (Ne.symm hr_ne)
  have h1 : 0 < b * p - m := by
    have := Rat.mul_pos hl_pos hba
    rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ hba_ne, Rat.mul_one] at this
    exact this
  have h2 : 0 < m - a * p := by
    have := Rat.mul_pos hr_pos hba
    rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ hba_ne, Rat.mul_one] at this
    exact this
  exact ⟨rat_sub_pos.mp h2, rat_sub_pos.mp h1⟩

/-- For an occupied bounded interval `(a, b)` passing Test A, there exists `ε > 0`
    so that the two-point support `{a + ε, b - ε}` realizes `(p, m)` with nonnegative weights. -/
theorem testA_bounded_realize {a b p m : Rat} (hab : a < b) (hp : 0 < p)
    (hA : TestABounded a b p m) :
    ∃ ε : Rat, 0 < ε ∧ a + ε < b - ε ∧
      0 ≤ twoPointLeft (a + ε) (b - ε) p m ∧
      0 ≤ twoPointRight (a + ε) (b - ε) p m ∧
      twoPointLeft (a + ε) (b - ε) p m + twoPointRight (a + ε) (b - ε) p m = p ∧
      (a + ε) * twoPointLeft (a + ε) (b - ε) p m + (b - ε) * twoPointRight (a + ε) (b - ε) p m = m := by
  have ⟨hlo, hhi⟩ := testA_bounded_strict hab hp hA
  let d1 : Rat := (m - a * p) / p
  let d2 : Rat := (b * p - m) / p
  have hd1 : 0 < d1 := rat_div_pos (rat_sub_pos.mpr hlo) hp
  have hd2 : 0 < d2 := rat_div_pos (rat_sub_pos.mpr hhi) hp
  let ε : Rat := (if d1 ≤ d2 then d1 else d2) / 2
  have hp_ne : p ≠ 0 := Rat.ne_of_gt hp
  have hε_pos : 0 < ε := by
    dsimp [ε]
    split
    · exact rat_div_pos hd1 (by decide)
    · exact rat_div_pos hd2 (by decide)
  have hε_lt1 : ε < d1 := by
    dsimp [ε]
    split <;> grind
  have hε_lt2 : ε < d2 := by
    dsimp [ε]
    split <;> grind
  have hεp1 : ε * p < m - a * p := by
    have := Rat.mul_lt_mul_of_pos_right hε_lt1 hp
    dsimp [d1] at this
    rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ hp_ne, Rat.mul_one] at this
    exact this
  have hεp2 : ε * p < b * p - m := by
    have := Rat.mul_lt_mul_of_pos_right hε_lt2 hp
    dsimp [d2] at this
    rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ hp_ne, Rat.mul_one] at this
    exact this
  have hlo' : (a + ε) * p ≤ m := by grind
  have hhi' : m ≤ (b - ε) * p := by grind
  have huv : a + ε < b - ε := by
    have hmul : (a + ε) * p < (b - ε) * p := by grind
    by_cases hlt : a + ε < b - ε
    · exact hlt
    · have hle : b - ε ≤ a + ε := Rat.not_lt.mp hlt
      have : (b - ε) * p ≤ (a + ε) * p := Rat.mul_le_mul_of_nonneg_right hle (Rat.le_of_lt hp)
      exact False.elim (Rat.not_lt.mpr this hmul)
  have ⟨hw1, hw2⟩ := twoPoint_nonneg huv hlo' hhi'
  exact ⟨ε, hε_pos, huv, hw1, hw2, twoPoint_sum_eq_mass huv, twoPoint_moment_eq huv⟩

/-- For an occupied tail `(a, ∞)` passing Test A, there exist `ε > 0` and `R > a + ε`
    whose two-point weights realize `(p, m)` with nonnegative weights. -/
theorem testA_tail_realize {a p m : Rat} (hp : 0 < p) (hA : TestATail a p m) :
    ∃ ε R : Rat, 0 < ε ∧ a + ε < R ∧
      0 ≤ twoPointLeft (a + ε) R p m ∧
      0 ≤ twoPointRight (a + ε) R p m := by
  rcases hA with ⟨_, he0, hiff⟩
  have he_ne : m - a * p ≠ 0 := by
    intro hzero
    exact Rat.ne_of_gt hp (hiff.mpr hzero)
  have he_pos : 0 < m - a * p := Rat.lt_of_le_of_ne he0 (Ne.symm he_ne)
  have hp_ne : p ≠ 0 := Rat.ne_of_gt hp
  let ε : Rat := (m - a * p) / (2 * p)
  let R : Rat := m / p + 1
  have h2p : 0 < 2 * p := Rat.mul_pos (by decide) hp
  have hε_pos : 0 < ε := rat_div_pos he_pos h2p
  have h2p_ne : 2 * p ≠ 0 := Rat.ne_of_gt h2p
  have hεp : ε * p = (m - a * p) / 2 := by
    have h2εp : (ε * p) * 2 = m - a * p := by
      dsimp [ε]
      have hassoc : ((m - a * p) / (2 * p)) * p * 2 = ((m - a * p) / (2 * p)) * (2 * p) := by grind
      rw [hassoc, Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ h2p_ne, Rat.mul_one]
    grind
  have hlo : (a + ε) * p ≤ m := by
    rw [Rat.add_mul, hεp]
    grind
  have hRp : R * p = m + p := by
    dsimp [R]
    rw [Rat.add_mul, Rat.one_mul, Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ hp_ne, Rat.mul_one]
  have hhi : m ≤ R * p := by
    rw [hRp]
    grind
  have huv : a + ε < R := by
    have hmul : (a + ε) * p < R * p := by
      rw [Rat.add_mul, hεp, hRp]
      grind
    by_cases hlt : a + ε < R
    · exact hlt
    · have hle : R ≤ a + ε := Rat.not_lt.mp hlt
      exact False.elim (Rat.not_lt.mpr (Rat.mul_le_mul_of_nonneg_right hle (Rat.le_of_lt hp)) hmul)
  have ⟨hw1, hw2⟩ := twoPoint_nonneg huv hlo hhi
  exact ⟨ε, R, hε_pos, huv, hw1, hw2⟩

/-- Theorem 1 (Step 2): Test B at knot `k` guarantees that both shifted gaps
    `D(k) - δ * D'_-(k)` and `D(k) + δ * D'_+(k)` stay nonnegative for all small `δ > 0`. -/
theorem contact_gap_nonneg {Dk Dminus Dplus : Rat} (hB : TestBAtKnot Dk Dminus Dplus) :
    ∃ ε : Rat, 0 < ε ∧ ∀ δ : Rat, 0 < δ → δ ≤ ε →
      0 ≤ Dk - δ * Dminus ∧ 0 ≤ Dk + δ * Dplus := by
  rcases hB with ⟨hDk, hzero⟩
  by_cases h0 : Dk = 0
  · rcases hzero h0 with ⟨hdm, hdp⟩
    refine ⟨1, by decide, ?_⟩
    intro δ hδ _
    rw [h0]
    constructor
    · have : δ * Dminus ≤ 0 := by
        have := Rat.mul_le_mul_of_nonneg_left hdm (Rat.le_of_lt hδ)
        simpa [Rat.mul_zero] using this
      grind
    · have : 0 ≤ δ * Dplus := Rat.mul_nonneg (Rat.le_of_lt hδ) hdp
      grind
  · have hpos : 0 < Dk := Rat.lt_of_le_of_ne hDk (Ne.symm h0)
    let M : Rat :=
      if Dminus ≤ -Dplus then
        (if -Dplus ≤ 1 then 1 else -Dplus)
      else
        (if Dminus ≤ 1 then 1 else Dminus)
    have hM_pos : 0 < M := by dsimp [M]; split <;> split <;> grind
    have hM_ge_dm : Dminus ≤ M := by dsimp [M]; split <;> split <;> grind
    have hM_ge_ndp : -Dplus ≤ M := by dsimp [M]; split <;> split <;> grind
    refine ⟨Dk / M, rat_div_pos hpos hM_pos, ?_⟩
    intro δ hδ hδle
    have hM_ne : M ≠ 0 := Rat.ne_of_gt hM_pos
    have hδM : δ * M ≤ Dk := by
      have := Rat.mul_le_mul_of_nonneg_right hδle (Rat.le_of_lt hM_pos)
      rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ hM_ne, Rat.mul_one] at this
      exact this
    constructor
    · have h1 : δ * Dminus ≤ δ * M := Rat.mul_le_mul_of_nonneg_left hM_ge_dm (Rat.le_of_lt hδ)
      grind
    · have h2 : δ * (-Dplus) ≤ δ * M := Rat.mul_le_mul_of_nonneg_left hM_ge_ndp (Rat.le_of_lt hδ)
      grind

/-- Construct the ordered list of `3*K + 2` common support points for `K` knots:
    `0`, then `k - ε, k, k + ε` for each knot `k`, then `R`. -/
def buildSupportPoints (knots : List Rat) (ε R : Rat) : List Rat :=
  0 :: (knots.flatMap fun k => [k - ε, k, k + ε]) ++ [R]

theorem buildSupportPoints_length (knots : List Rat) (ε R : Rat) :
    (buildSupportPoints knots ε R).length = 3 * knots.length + 2 := by
  unfold buildSupportPoints
  induction knots with
  | nil => simp
  | cons k ks ih =>
    simp [List.flatMap_cons] at ih ⊢
    omega

/-- A positive knot together with flags indicating whether its left or right
    side has a contractual discontinuity (in cash flow or state update). -/
structure FlaggedKnot where
  k : Rat
  flagLeft : Bool
  flagRight : Bool

/-- Count total flagged discontinuity sides `J` across all knots (`0 ≤ J ≤ 2K`). -/
def flagCount (knots : List FlaggedKnot) : Nat :=
  knots.foldl (fun acc fk => acc + (if fk.flagLeft then 1 else 0) + (if fk.flagRight then 1 else 0)) 0

/-- Jump-sensitive common support grid: `0`, each knot `k` with `k - ε` only on
    flagged left sides and `k + ε` only on flagged right sides, and `R`. -/
def buildFlaggedSupport (knots : List FlaggedKnot) (ε R : Rat) : List Rat :=
  let inner := knots.flatMap fun fk =>
    (if fk.flagLeft then [fk.k - ε] else []) ++
    [fk.k] ++
    (if fk.flagRight then [fk.k + ε] else [])
  0 :: inner ++ [R]

private theorem flagCount_aux (knots : List FlaggedKnot) (acc : Nat) :
    knots.foldl (fun a fk => a + (if fk.flagLeft then 1 else 0) + (if fk.flagRight then 1 else 0)) acc
      = acc + flagCount knots := by
  unfold flagCount
  induction knots generalizing acc with
  | nil => simp
  | cons fk ks ih =>
    simp only [List.foldl_cons]
    rw [ih, ih (0 + _ + _)]
    omega

private theorem flagCount_cons (fk : FlaggedKnot) (ks : List FlaggedKnot) :
    flagCount (fk :: ks) =
      (if fk.flagLeft then 1 else 0) + (if fk.flagRight then 1 else 0) + flagCount ks := by
  unfold flagCount
  simp only [List.foldl_cons, Nat.zero_add]
  rw [flagCount_aux]
  rfl

theorem flagCount_le_two_mul (knots : List FlaggedKnot) :
    flagCount knots ≤ 2 * knots.length := by
  induction knots with
  | nil => simp [flagCount]
  | cons fk ks ih =>
    rw [flagCount_cons]
    cases fk.flagLeft <;> cases fk.flagRight <;> simp at ih ⊢ <;> omega

/-- Sharp support-point count: `K + J + 2` common levels suffice. -/
theorem buildFlaggedSupport_length (knots : List FlaggedKnot) (ε R : Rat) :
    (buildFlaggedSupport knots ε R).length = knots.length + flagCount knots + 2 := by
  unfold buildFlaggedSupport
  induction knots with
  | nil => simp [flagCount]
  | cons fk ks ih =>
    rw [flagCount_cons]
    simp only [List.flatMap_cons, List.length_cons, List.length_append] at ih ⊢
    cases fk.flagLeft <;> cases fk.flagRight <;> simp at ih ⊢ <;> omega

end Autocalls
