/-
An exact obstruction to identifying a triggered VIX call from vanillas.

Let r = 21/20 and c = 40/41. The normalized index at the early date
is c*r^i for i in {0,1}. At the late date it is c*r^j with j in {-1,0,2}.
Express the variance constraint in units of 2*log(r) per window. The two
variance levels are 1/32 and 9/200. All quantities below are rational.
The conversion to quoted VIX points is checked by the Python example.
-/

namespace SpxVix

structure Kernel where
  lo : Rat
  mid : Rat
  hi : Rat

def Kernel.eval (q : Kernel) (a b c : Rat) : Rat := q.lo*a + q.mid*b + q.hi*c

/-- Probability, martingale, and conditional scaled log-contract identities. -/
def Valid (q : Kernel) (x i w : Rat) : Prop :=
  0 ≤ q.lo ∧ 0 ≤ q.mid ∧ 0 ≤ q.hi ∧ q.lo + q.mid + q.hi = 1 ∧
  q.eval (800/861) (40/41) (441/410) = x ∧ i + q.lo - 2*q.hi = w

def ll : Kernel := ⟨861/1952, 691/1952, 25/122⟩
def lh : Kernel := ⟨7749/12200, 851/12200, 18/61⟩
def hl : Kernel := ⟨189/1952, 723/1952, 65/122⟩
def hh : Kernel := ⟨3549/12200, 1051/12200, 38/61⟩

theorem levels :
    (40/41 : Rat) / (21/20) = 800/861 ∧
    (40/41 : Rat) * (21/20) = 42/41 ∧
    (40/41 : Rat) * (21/20) * (21/20) = 441/410 ∧
    ((40/41 : Rat) + 42/41)/2 = 1 := by grind

theorem conditional_laws :
    Valid ll (40/41) 0 (1/32) ∧ Valid lh (40/41) 0 (9/200) ∧
    Valid hl (42/41) 1 (1/32) ∧ Valid hh (42/41) 1 (9/200) := by
  simp only [Valid, Kernel.eval, ll, lh, hl, hh]
  repeat' apply And.intro
  all_goals grind

/-- Price using p as the mass on (low SPX, high VIX). -/
def mix (p a b c d : Rat) := (1/2-p)*a + p*b + p*c + (1/2-p)*d

theorem cell_masses (p : Rat) (h : 0 ≤ p) (u : p ≤ 1/2) :
    0 ≤ p ∧ 0 ≤ 1/2-p ∧ (1/2-p) + p + p + (1/2-p) = 1 := by grind

theorem all_couplings (a b c d : Rat) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (xlo : a+b = 1/2) (xhi : c+d = 1/2) (vlo : a+c = 1/2) :
    0 ≤ b ∧ b ≤ 1/2 ∧ a = 1/2-b ∧ c = b ∧ d = 1/2-b := by grind

theorem early_index (p a b : Rat) : mix p a a b b = (a+b)/2 := by
  unfold mix
  grind

theorem volatility (p a b : Rat) : mix p a b a b = (a+b)/2 := by
  unfold mix
  grind

/-- The coefficients of all three late payoffs are the same for every coupling. -/
theorem late_index (p a b c : Rat) :
    mix p (ll.eval a b c) (lh.eval a b c) (hl.eval a b c) (hh.eval a b c) =
      (35721/97600)*a + (21479/97600)*b + (101/244)*c := by
  simp only [mix, Kernel.eval, ll, lh, hl, hh]
  grind

/-- If the strike is between the two VIX levels, d is the high-state payoff. -/
theorem triggered (p d : Rat) (h : 0 ≤ p) (u : p ≤ 1/2) (hd : 0 ≤ d) :
    0 ≤ mix p 0 d 0 0 ∧ mix p 0 d 0 0 ≤ mix p 0 d 0 d := by
  have h1 := Rat.mul_nonneg h hd
  have h2 := Rat.mul_nonneg (show 0 ≤ 1/2-p by grind) hd
  unfold mix
  grind

theorem endpoints (d : Rat) :
    mix 0 0 d 0 0 = 0 ∧ mix (1/2) 0 d 0 0 = d/2 ∧ mix (1/2) 0 d 0 d = d/2 := by
  unfold mix
  grind

end SpxVix
