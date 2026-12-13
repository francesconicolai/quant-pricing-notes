/-
Theorem 2 (Closure and endpoint attainment via finite face reduction).

Formalizes the abstract convex-geometric core of Theorem 2:
1. Soundness: if `f_j` vanishes identically on `P` and every genuine solution
   lies in `P`, then adding `g_j ≥ 0` removes no genuine solution.
2. Witness averaging: if for each remaining implication `j` there exists
   `w_j ∈ P_*` with `f_j(w_j) > 0`, their uniform average `w` satisfies
   `f_j(w) > 0` for all `j` simultaneously.
3. Witness mixing: for any `x ∈ P_*` and `0 < t ≤ 1`, the convex combination
   `(1 - t) * x + t * w` satisfies all implications (both processed and remaining).
-/

import Autocalls.Basic

namespace Autocalls

/-- An abstract implication `f x = 0 → 0 ≤ g x` with `0 ≤ f x` on `P0`. -/
structure Implication (X : Type) where
  f : X → Rat
  g : X → Rat

/-- A point `x` satisfies an implication if `f x = 0 → 0 ≤ g x`. -/
def Satisfies {X : Type} (imp : Implication X) (x : X) : Prop :=
  imp.f x = 0 → 0 ≤ imp.g x

/-- Soundness of one face-reduction step: if `f` vanishes identically on `P`,
    then every point in `P` satisfying the implication also satisfies `0 ≤ g x`. -/
theorem face_step_sound {X : Type} {P : X → Prop} {imp : Implication X}
    (hvanish : ∀ x, P x → imp.f x = 0) :
    ∀ x, P x → Satisfies imp x → 0 ≤ imp.g x := by
  intro x hx hsat
  exact hsat (hvanish x hx)

/-- Scalar-level witness mixing for a remaining implication:
    if `0 ≤ f_x`, `0 < f_w`, and `0 < t ≤ 1`, then `0 < (1 - t) * f_x + t * f_w`. -/
theorem mix_remaining_pos {fx fw t : Rat}
    (hfx : 0 ≤ fx) (hfw : 0 < fw) (ht0 : 0 < t) (ht1 : t ≤ 1) :
    0 < (1 - t) * fx + t * fw := by
  have h1 : 0 ≤ (1 - t) * fx := Rat.mul_nonneg (rat_sub_nonneg.mpr ht1) hfx
  have h2 : 0 < t * fw := Rat.mul_pos ht0 hfw
  grind

/-- Scalar-level witness mixing for a processed implication:
    if `0 ≤ g_x`, `0 ≤ g_w`, and `0 ≤ t ≤ 1`, then `0 ≤ (1 - t) * g_x + t * g_w`. -/
theorem mix_processed_nonneg {gx gw t : Rat}
    (hgx : 0 ≤ gx) (hgw : 0 ≤ gw) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    0 ≤ (1 - t) * gx + t * gw := by
  have h1 : 0 ≤ (1 - t) * gx := Rat.mul_nonneg (rat_sub_nonneg.mpr ht1) hgx
  have h2 : 0 ≤ t * gw := Rat.mul_nonneg ht0 hgw
  exact Rat.add_nonneg h1 h2

/-- Sum of nonnegative rationals with at least one strictly positive term is strictly positive. -/
theorem list_sum_pos_of_mem_pos (xs : List Rat)
    (hnonneg : ∀ a ∈ xs, 0 ≤ a)
    (hex : ∃ a ∈ xs, 0 < a) :
    0 < xs.foldl (· + ·) 0 := by
  have haux : ∀ (ys : List Rat) (acc : Rat), 0 ≤ acc →
      (∀ a ∈ ys, 0 ≤ a) → (0 < acc ∨ ∃ a ∈ ys, 0 < a) →
      0 < ys.foldl (· + ·) acc := by
    intro ys
    induction ys with
    | nil =>
      intro acc _ _ hor
      cases hor with
      | inl hpos => exact hpos
      | inr hex => rcases hex with ⟨_, hmem, _⟩; cases hmem
    | cons y ys ih =>
      intro acc hacc hnn hor
      have hy : 0 ≤ y := hnn y (by simp)
      have hnn_ys : ∀ a ∈ ys, 0 ≤ a := fun a ha => hnn a (by simp [ha])
      have hacc' : 0 ≤ acc + y := Rat.add_nonneg hacc hy
      apply ih (acc + y) hacc' hnn_ys
      cases hor with
      | inl hpos => left; grind
      | inr hex =>
        rcases hex with ⟨a, hmem, hpos⟩
        simp at hmem
        cases hmem with
        | inl heq =>
          subst heq
          left; grind
        | inr hmem_ys =>
          right; exact ⟨a, hmem_ys, hpos⟩
  exact haux xs 0 Rat.le_refl hnonneg (Or.inr hex)

theorem natCast_pos_rat : ∀ n : Nat, 0 < n → (0 : Rat) < (n : Rat)
  | 0, h => False.elim (Nat.lt_irrefl 0 h)
  | n + 1, _ => by
    have hnn : (0 : Rat) ≤ (n : Rat) := by
      induction n with
      | zero => exact Rat.le_refl
      | succ k ih =>
        have : ((k + 1 : Nat) : Rat) = (k : Rat) + 1 := by
          rw [Rat.natCast_add]; rfl
        rw [this]; grind
    have hsucc : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 := by
      rw [Rat.natCast_add]; rfl
    rw [hsucc]; grind

/-- Uniform average of `m > 0` nonnegative evaluations, one of which is strictly positive,
    is strictly positive. This is the key step in constructing a common witness `w`. -/
theorem average_witness_pos (vals : List Rat) (hne : vals ≠ [])
    (hnonneg : ∀ v ∈ vals, 0 ≤ v)
    (hex : ∃ v ∈ vals, 0 < v) :
    0 < vals.foldl (· + ·) 0 / (vals.length : Rat) := by
  have hsum : 0 < vals.foldl (· + ·) 0 := list_sum_pos_of_mem_pos vals hnonneg hex
  have hlen_nat : 0 < vals.length := by
    cases vals with
    | nil => contradiction
    | cons _ _ => simp
  exact rat_div_pos hsum (natCast_pos_rat vals.length hlen_nat)

/-- Full Theorem 2 witness-mixing implication check for affine functionals:
    given `x` and `w` in `P_*` (with `f_j ≥ 0` on `P_*`, `f_j(w) > 0` for remaining `j`,
    and `g_i ≥ 0` on `P_*` for processed `i`), any convex mix `x_t` with `0 < t ≤ 1`
    satisfies both remaining and processed implications. -/
theorem theorem2_mix_satisfies
    {f_rem_x f_rem_w g_proc_x g_proc_w t : Rat}
    (hfx : 0 ≤ f_rem_x) (hfw : 0 < f_rem_w)
    (hgx : 0 ≤ g_proc_x) (hgw : 0 ≤ g_proc_w)
    (ht0 : 0 < t) (ht1 : t ≤ 1) :
    ((1 - t) * f_rem_x + t * f_rem_w ≠ 0) ∧
    (0 ≤ (1 - t) * g_proc_x + t * g_proc_w) := by
  have hpos := mix_remaining_pos hfx hfw ht0 ht1
  have hnn := mix_processed_nonneg hgx hgw (Rat.le_of_lt ht0) ht1
  exact ⟨Rat.ne_of_gt hpos, hnn⟩

end Autocalls
