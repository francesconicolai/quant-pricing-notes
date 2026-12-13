/-
Matching lower bound from European options and one autocallable price (Theorem 2).

Formalizes:
1. The autocall payoff decomposition and the probability-cap inequality
   `Q(A) ≤ (V - 1 + P_T(1)) / c`.
2. The exact two-strike, six-level example (`K = 2, J = 2, V = 49/160`):
   - `Q(A) ≤ 9/40`, forcing mass `≥ 3/4` in `(0, 1)` at date 2 and a level in `(1, 2)` at date 3.
   - Exact verification of the attaining six-level martingale on `{0, 37/38, 1, 3/2, 2, 4}`.
3. The general vertical-spread upper bound used to force left-side levels for arbitrary `K`.
-/

import Autocalls.Basic

namespace Autocalls

/-- Autocallable payoff: `1 + c` if called early, `min(sT, 1)` otherwise. -/
def autocallPayoff (c sT : Rat) (called : Bool) : Rat :=
  if called then 1 + c else (if sT ≤ 1 then sT else 1)

/-- Put payoff `(1 - sT)^+ = callPayoff 1 sT`. -/
def putAtOne (sT : Rat) : Rat := callPayoff 1 sT

/-- Exact payoff decomposition:
    `X = 1 - (1 - sT)^+ + c * 1_A + (1 - sT)^+ * 1_A`. -/
theorem autocallPayoff_decomp (c sT : Rat) (called : Bool) :
    autocallPayoff c sT called =
      1 - putAtOne sT + (if called then c else 0) + (if called then putAtOne sT else 0) := by
  unfold autocallPayoff putAtOne callPayoff
  cases called <;> by_cases h : sT ≤ 1 <;> grind

/-- Key probability-cap inequality:
    from `V = 1 - P_T + c * q + extra` with `0 < c` and `0 ≤ extra`,
    we obtain `q ≤ (V - 1 + P_T) / c`. -/
theorem call_prob_cap {V P_T c q extra : Rat}
    (hc : 0 < c) (hextra : 0 ≤ extra)
    (hV : V = 1 - P_T + c * q + extra) :
    q ≤ (V - 1 + P_T) / c := by
  have hcq : c * q ≤ V - 1 + P_T := by grind
  have hinv : 0 ≤ c⁻¹ := Rat.le_of_lt (Rat.inv_pos.mpr hc)
  have hc_ne : c ≠ 0 := Rat.ne_of_gt hc
  have hmul := Rat.mul_le_mul_of_nonneg_right hcq hinv
  rw [Rat.mul_comm c q, Rat.mul_assoc, Rat.mul_inv_cancel _ hc_ne, Rat.mul_one] at hmul
  rw [Rat.div_def]
  exact hmul

/-- Two-strike example: `V = 49/160`, `P_5(1) = 3/4`, `c = 1/4` force `Q(A) ≤ 9/40`. -/
theorem sixLevel_prob_cap {q extra : Rat} (hextra : 0 ≤ extra)
    (hV : (49 : Rat) / 160 = 1 - (3 : Rat) / 4 + ((1 : Rat) / 4) * q + extra) :
    q ≤ (9 : Rat) / 40 := by
  have h := call_prob_cap (c := (1 : Rat) / 4) (by grind) hextra hV
  have heq : ((49 : Rat) / 160 - 1 + (3 : Rat) / 4) / ((1 : Rat) / 4) = (9 : Rat) / 40 := by grind
  rw [heq] at h
  exact h

/-- Two-strike example: at date 2, `Q(S_2 = 0) ≤ 1/40` and `Q(S_2 ≥ 1) ≤ 9/40`
    force `Q(0 < S_2 < 1) ≥ 3/4`. -/
theorem sixLevel_forces_fifth {pZero pGeOne pMid : Rat}
    (hsum : pZero + pMid + pGeOne = 1)
    (hzero : pZero ≤ (1 : Rat) / 40)
    (hge : pGeOne ≤ (9 : Rat) / 40) :
    (3 : Rat) / 4 ≤ pMid := by
  grind

/-- Two-strike example: at date 3, `C_3(1) = 61/180 > 9/40`, so `C_3(1) ≤ q ≤ 9/40`
    is impossible; hence `(1, 2)` must carry positive probability. -/
theorem sixLevel_forces_sixth {q : Rat} (hq : q ≤ (9 : Rat) / 40) :
    ¬ ((61 : Rat) / 180 ≤ q) := by
  grind

/-- Exact verification of the attaining six-level martingale on `{0, 37/38, 1, 3/2, 2, 4}`:
    date-2 mass/mean/call, date-3 transition from `37/38`, date-3 call `61/180`,
    and autocallable price `49/160`. -/
theorem sixLevel_attaining_law :
    let p2_hi : Rat := 1 / 20
    let p2_lo : Rat := 19 / 20
    let m3_2 : Rat := 1 / 60
    let m3_32 : Rat := 29 / 45 - 1 / 20
    let m3_0 : Rat := 19 / 20 - m3_2 - m3_32
    p2_hi + p2_lo = 1 ∧
    p2_hi * (3 / 2) + p2_lo * (37 / 38) = 1 ∧
    p2_hi * ((3 / 2) - 1) = 1 / 40 ∧
    0 ≤ m3_2 ∧ 0 ≤ m3_32 ∧ 0 ≤ m3_0 ∧
    m3_2 * 2 + m3_32 * (3 / 2) + m3_0 * 0 = p2_lo * (37 / 38) ∧
    m3_2 * (2 - 1) + (p2_hi + m3_32) * ((3 / 2) - 1) = 61 / 180 ∧
    (1 : Rat) / 4 + ((7 : Rat) / 8) * p2_hi + ((3 : Rat) / 4) * m3_2 = 49 / 160 := by
  refine ⟨by grind, by grind, by grind, by grind, by grind, by grind,
          by grind, by grind, by grind⟩

/-- General vertical spread `g_i(x) = (x - (i - 1))^+ - (x - i)^+` is bounded above by `1`. -/
theorem verticalSpread_le_one (i x : Rat) :
    callPayoff x (i - 1) - callPayoff x i ≤ 1 := by
  unfold callPayoff
  split <;> split <;> grind

/-- General vertical spread bound below the missing interval `(i - 1/4, i)`:
    for `i ≥ 2` and `0 ≤ x ≤ i - 1/4`, `g_i(x) ≤ ((3/4) / (i - 1/4)) * x`. -/
theorem verticalSpread_bound_below {i x : Rat}
    (hi : 2 ≤ i) (hx0 : 0 ≤ x) (hxhi : x ≤ i - (1 : Rat) / 4) :
    callPayoff x (i - 1) - callPayoff x i ≤ (((3 : Rat) / 4) / (i - (1 : Rat) / 4)) * x := by
  have hden_pos : 0 < i - (1 : Rat) / 4 := by grind
  have hden_ne : i - (1 : Rat) / 4 ≠ 0 := Rat.ne_of_gt hden_pos
  have hnotge_i : ¬ (x ≥ i) := by grind
  unfold callPayoff
  simp only [hnotge_i, ↓reduceIte]
  by_cases hge : x ≥ i - 1
  · simp only [hge, ↓reduceIte]
    -- Need `x - (i - 1) ≤ ((3/4) / (i - 1/4)) * x`, i.e., `(x - (i - 1)) * (i - 1/4) ≤ (3/4) * x`.
    have hmul : (x - (i - 1)) * (i - (1 : Rat) / 4) ≤ ((3 : Rat) / 4) * x := by
      have hdiff : ((3 : Rat) / 4) * x - (x - (i - 1)) * (i - (1 : Rat) / 4)
          = (i - 1) * ((i - (1 : Rat) / 4) - x) := by grind
      have hprod : 0 ≤ (i - 1) * ((i - (1 : Rat) / 4) - x) :=
        Rat.mul_nonneg (by grind) (rat_sub_nonneg.mpr hxhi)
      grind
    have hinv : 0 ≤ (i - (1 : Rat) / 4)⁻¹ := Rat.le_of_lt (Rat.inv_pos.mpr hden_pos)
    have hscaled := Rat.mul_le_mul_of_nonneg_right hmul hinv
    rw [Rat.mul_assoc, Rat.mul_inv_cancel _ hden_ne, Rat.mul_one] at hscaled
    have hrhs : ((3 : Rat) / 4) * x * (i - (1 : Rat) / 4)⁻¹ = (((3 : Rat) / 4) / (i - (1 : Rat) / 4)) * x := by
      rw [Rat.div_def]; grind
    rw [hrhs] at hscaled
    grind
  · simp only [hge, ↓reduceIte]
    have hcoef : 0 ≤ ((3 : Rat) / 4) / (i - (1 : Rat) / 4) :=
      rat_div_nonneg (by grind) hden_pos
    have := Rat.mul_nonneg hcoef hx0
    grind

end Autocalls
