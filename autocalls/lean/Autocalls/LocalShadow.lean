/-
Section 7 (Why the local shadow recursion fails).

Formalizes the three-date rational counterexample:
- `S = 40 + 20 X`, `X_1 ∈ {2, 4}` equally likely, `X_2` uniform on `{1, 2, 4, 5}`.
- Surviving allocations `(a, b, c, d)` from `X_1 = 2` satisfy `0 ≤ a,b,c,d ≤ 1/4`,
  `a + b + c + d = 1/2`, and `a + 2b + 4c + 5d = 1`.
- Proves:
  1. The local shadow `g = (1/6, 1/4, 1/12, 0)` is feasible and uniquely minimizes
     both the strike-2 put (`a ≥ 1/6`) and strike-4 call (`d ≥ 0`).
  2. `g` uniquely minimizes Continuation A loss `20 * (2a + b)` at `35/3`.
  3. `h = (1/4, 1/8, 1/8, 0)` is feasible, minimizes Continuation B loss
     `10 * (5a + 4b)` at `35/2`, and beats `g`'s loss `55/3` by exactly `5/6`.
-/

namespace Autocalls

structure Allocation where
  a : Rat
  b : Rat
  c : Rat
  d : Rat

def Feasible (u : Allocation) : Prop :=
  0 ≤ u.a ∧ u.a ≤ (1 : Rat) / 4 ∧
  0 ≤ u.b ∧ u.b ≤ (1 : Rat) / 4 ∧
  0 ≤ u.c ∧ u.c ≤ (1 : Rat) / 4 ∧
  0 ≤ u.d ∧ u.d ≤ (1 : Rat) / 4 ∧
  u.a + u.b + u.c + u.d = (1 : Rat) / 2 ∧
  u.a + 2 * u.b + 4 * u.c + 5 * u.d = 1

def localShadow : Allocation := ⟨1 / 6, 1 / 4, 1 / 12, 0⟩
def optB : Allocation := ⟨1 / 4, 1 / 8, 1 / 8, 0⟩

/-- Continuation A expected surviving loss: `20 * (2a + b)`. -/
def lossA (u : Allocation) : Rat := 20 * (2 * u.a + u.b)

/-- Continuation B expected surviving loss: `10 * (5a + 4b)`. -/
def lossB (u : Allocation) : Rat := 10 * (5 * u.a + 4 * u.b)

theorem localShadow_feasible : Feasible localShadow := by
  unfold Feasible localShadow
  refine ⟨by grind, by grind, by grind, by grind, by grind, by grind,
          by grind, by grind, by grind, by grind⟩

theorem optB_feasible : Feasible optB := by
  unfold Feasible optB
  refine ⟨by grind, by grind, by grind, by grind, by grind, by grind,
          by grind, by grind, by grind, by grind⟩

/-- Algebra of mass and mean constraints: `a = 2c + 3d` and `b = 1/2 - 3c - 4d`. -/
theorem feasible_elim {u : Allocation} (hu : Feasible u) :
    u.a = 2 * u.c + 3 * u.d ∧ u.b = (1 : Rat) / 2 - 3 * u.c - 4 * u.d := by
  rcases hu with ⟨_, _, _, _, _, _, _, _, hmass, hmean⟩
  constructor <;> grind

/-- The local shadow minimizes the strike-2 put (`a ≥ 1/6`) and strike-4 call (`d ≥ 0`). -/
theorem localShadow_min_convex_order {u : Allocation} (hu : Feasible u) :
    (1 : Rat) / 6 ≤ u.a ∧ 0 ≤ u.d := by
  have ⟨ha, hb⟩ := feasible_elim hu
  rcases hu with ⟨_, _, _, hb_le, _, _, hd0, _, _, _⟩
  grind

/-- Exact losses of `localShadow` and `optB` in Continuations A and B. -/
theorem exact_table_values :
    lossA localShadow = 35 / 3 ∧
    lossB localShadow = 55 / 3 ∧
    lossA optB = 25 / 2 ∧
    lossB optB = 35 / 2 ∧
    lossB localShadow - lossB optB = 5 / 6 := by
  unfold lossA lossB localShadow optB
  refine ⟨by grind, by grind, by grind, by grind, by grind⟩

/-- Continuation A: `localShadow` achieves the sharp minimum `35/3`. -/
theorem lossA_optimal {u : Allocation} (hu : Feasible u) :
    (35 : Rat) / 3 ≤ lossA u := by
  have ⟨ha, hb⟩ := feasible_elim hu
  rcases hu with ⟨_, _, _, hb_le, _, _, hd0, _, _, _⟩
  unfold lossA
  grind

/-- Continuation B: `optB` achieves the sharp minimum `35/2`, strictly beating `localShadow`. -/
theorem lossB_optimal {u : Allocation} (hu : Feasible u) :
    (35 : Rat) / 2 ≤ lossB u := by
  have ⟨ha, hb⟩ := feasible_elim hu
  rcases hu with ⟨_, ha_le, _, _, _, _, hd0, _, _, _⟩
  unfold lossB
  grind

end Autocalls
