/-
Algebraic and no-arbitrage invariants violated in QuantLib 1.44:
- R1: Bond-option parity lower bound (call = 0 with P_S > K * P_t forces put < 0).
- R3: Exact CIR Feller condition 2 * kappa * theta > sigma^2 on both test triples.
- R6: Exact G2 instantaneous covariance matrix (true vs buggy rho * sigma entry).
- O1/O5: Zero-volatility put payoff for F > K is zero.
- C1/C5: Frechet-Hoeffding copula bounds on [0, 1]^2 and violation at (0.01, 0.01).
-/

namespace QuantLibAudit

def posPart (x : Rat) : Rat :=
  if 0 ≤ x then x else 0

/-- R1: By bond-option parity `put = call - (P_S - K * P_t)`,
    nonnegativity of `put` and `call` requires `call ≥ max(P_S - K * P_t, 0)`. -/
theorem bond_option_lower_bound {call put P_S P_t K : Rat}
    (hparity : put = call - (P_S - K * P_t)) (hcall : 0 ≤ call) (hput : 0 ≤ put) :
    posPart (P_S - K * P_t) ≤ call := by
  unfold posPart
  split <;> grind

/-- R1 consequence: if `call = 0` while `K * P_t < P_S`, parity forces a strictly negative put. -/
theorem zero_call_forces_negative_put {put P_S P_t K : Rat}
    (hparity : put = 0 - (P_S - K * P_t)) (hitm : K * P_t < P_S) :
    put < 0 := by
  grind

/-- R3: Exact CIR Feller condition `2 * kappa * theta > sigma^2` on the two audit triples. -/
theorem cir_feller_audit_triples :
    let t1 := (1 : Rat) / 100
    let k1 := (5 : Rat) / 100
    let s1 := (15 : Rat) / 100
    let t2 := (10 : Rat) / 100
    let k2 := (1 : Rat)
    let s2 := (25 : Rat) / 100;
    2 * k1 * t1 < s1 * s1 ∧ s2 * s2 < 2 * k2 * t2 := by
  refine ⟨by grind, by grind⟩

/-- R6: Exact G2 instantaneous covariance matrix `B * B^T`.
    With `sigma = 1%`, `eta = 3%`, `rho = 0.5`:
    true `(1,2)` covariance is `rho * sigma * eta = 0.00015` and `(2,2)` variance is `eta^2 = 0.0009`,
    whereas buggy entry `rho * sigma` yields `0.00005` and `0.0007`. -/
theorem g2_instantaneous_cov_discrepancy :
    let sigma : Rat := 1 / 100
    let eta : Rat := 3 / 100
    let rho : Rat := 1 / 2
    let trueCov12 := sigma * (rho * eta)
    let trueVar2 := (rho * eta) * (rho * eta) + (1 - rho * rho) * (eta * eta)
    let bugCov12 := sigma * (rho * sigma)
    let bugVar2 := (rho * sigma) * (rho * sigma) + (1 - rho * rho) * (eta * eta);
    trueCov12 = 15 / 100000 ∧
    trueVar2 = 9 / 10000 ∧
    bugCov12 = 5 / 100000 ∧
    bugVar2 = 7 / 10000 := by
  refine ⟨by grind, by grind, by grind, by grind⟩

/-- O1 & O5: At zero volatility, an out-of-the-money put (`F > K`) has value `0`. -/
theorem zero_vol_otm_put {F K D : Rat} (hotm : K < F) :
    D * posPart (K - F) = 0 := by
  unfold posPart
  have hneg : ¬ (0 ≤ K - F) := by grind
  simp [hneg]

/-- C1 & C5: Frechet-Hoeffding bounds are well-ordered on `[0, 1]^2`,
    and Clayton's `0.64` at `(0.01, 0.01)` violates `C(u, v) ≤ min(u, v)`. -/
theorem frechet_bounds_and_clayton_violation {u v : Rat}
    (hu0 : 0 ≤ u) (hu1 : u ≤ 1) (hv0 : 0 ≤ v) (hv1 : v ≤ 1) :
    posPart (u + v - 1) ≤ (if u ≤ v then u else v) ∧
    (1 : Rat) / 100 < (64 : Rat) / 100 := by
  unfold posPart
  constructor
  · split <;> split <;> grind
  · grind

end QuantLibAudit
