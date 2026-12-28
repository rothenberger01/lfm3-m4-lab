/- Split counts for the six projection shapes of the pinned LFM3 Q4 g64
   prefill implementation. No floating-point or GPU correctness assumptions.
   m = original chunk length. w = ceil(output rows / 32).
   g = inner dimension / 64. The implementation selects the greatest
   divisor of g no larger than max(1, floor(512 / (ceil(m/32)*w))). -/
namespace SliceSchedule

def allowed (m w g d : Nat) : Prop :=
  1 ≤ d ∧ d ≤ g ∧ g % d = 0 ∧ (d = 1 ∨ ((m + 31) / 32) * w * d ≤ 512)

def best (m w g d : Nat) : Prop :=
  allowed m w g d ∧ ∀ a, allowed m w g a → a ≤ d

def gate (m : Nat) : Nat := if m ≤ 512 then 32 else if m ≤ 1024 then 16 else 8
def kv (m : Nat) : Nat :=
  if m ≤ 128 then 8 else if m ≤ 256 then 4 else if m ≤ 512 then 2 else 1
def out (m : Nat) : Nat := if m ≤ 128 then 2 else 1

private theorem divisors (a : Nat) (p : 1 ≤ a) (q : a ≤ 32) (r : 32 % a = 0) :
    a = 1 ∨ a = 2 ∨ a = 4 ∨ a = 8 ∨ a = 16 ∨ a = 32 := by
  have h : ∀ d : Fin 33, 1 ≤ d.val → 32 % d.val = 0 →
      d.val = 1 ∨ d.val = 2 ∨ d.val = 4 ∨ d.val = 8 ∨ d.val = 16 ∨ d.val = 32 := by
    decide
  exact h ⟨a, by omega⟩ p r

theorem gateBest (m : Nat) (lo : 128 ≤ m) (hi : m ≤ 2048) :
    best m 1 32 (gate m) := by
  constructor
  · unfold allowed gate
    split <;> first | omega | (split <;> omega)
  · rintro a ⟨p,q,r,s⟩
    rcases divisors a p q r with h|h|h|h|h|h <;> subst a <;>
      unfold gate <;> split <;> first | omega | (split <;> omega)

theorem kvBest (m : Nat) (lo : 128 ≤ m) :
    best m 16 32 (kv m) := by
  constructor
  · unfold allowed kv
    split <;> first | omega | (split <;> first | omega | (split <;> omega))
  · rintro a ⟨p,q,r,s⟩
    rcases divisors a p q r with h|h|h|h|h|h <;> subst a <;>
      unfold kv <;> split <;> first | omega | (split <;> first | omega | (split <;> omega))

theorem outBest (m g : Nat) (lo : 128 ≤ m) (kind : g = 32 ∨ g = 120) :
    best m 64 g (out m) := by
  constructor
  · unfold allowed out
    rcases kind with h|h <;> subst g <;> split <;> omega
  · rintro a ⟨_,_,_,h|h⟩
    · unfold out
      split <;> omega
    · unfold out
      split
      · have b : 256 * a ≤ (m + 31) / 32 * 64 * a := Nat.mul_le_mul_right a (by omega)
        omega
      · have b : 320 * a ≤ (m + 31) / 32 * 64 * a := Nat.mul_le_mul_right a (by omega)
        omega

theorem wideBest (m w : Nat) (lo : 128 ≤ m) (hw : 192 ≤ w) :
    best m w 32 1 := by
  constructor
  · unfold allowed
    omega
  · rintro a ⟨p,_,_,h|h⟩
    · omega
    · have b : 4 * 192 ≤ (m+31)/32 * w := Nat.mul_le_mul (by omega) hw
      have := Nat.mul_le_mul b p
      omega

/-- Exact classification of all 1,921 supported row counts. -/
theorem schedule (m : Nat) (lo : 128 ≤ m) (hi : m ≤ 2048) :
    best m 240 32 1 ∧ best m 64 120 (out m) ∧ best m 1 32 (gate m) ∧
    best m 64 32 (out m) ∧ best m 16 32 (kv m) ∧ best m 192 32 1 :=
  ⟨wideBest m 240 lo (by decide), outBest m 120 lo (by decide),
    gateBest m lo hi, outBest m 32 lo (by decide), kvBest m lo,
    wideBest m 192 lo (by decide)⟩

#print axioms schedule
end SliceSchedule
