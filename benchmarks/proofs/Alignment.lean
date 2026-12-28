/- Reusing a prefix of a sliding attention calculation.
   All indices are relative to the original start of the key array.
   Only the integer mask and the residue of a live key are formalized. -/
namespace Alignment

def oldStart (p w : Nat) := p - (w-1)
def origin (p w b : Nat) := oldStart p w / b * b
def kept (p w b : Nat) := p - origin p w b

theorem upper (p w b : Nat) (hb : 0 < b) :
    origin p w b ≤ oldStart p w ∧ oldStart p w < origin p w b + b := by
  have h := Nat.mod_add_div (oldStart p w) b
  have m := Nat.mod_lt (oldStart p w) hb
  rw [Nat.mul_comm b] at h
  unfold origin
  omega

theorem least (p w b start : Nat) (_hb : 0 < b)
    (covers : start ≤ oldStart p w) (phase : start % b = 0) :
    start ≤ origin p w b ∧ kept p w b ≤ p - start := by
  have h := Nat.mod_add_div start b
  rw [phase, Nat.zero_add, Nat.mul_comm b] at h
  have q : start / b ≤ oldStart p w / b := Nat.div_le_div_right covers
  have g := Nat.mul_le_mul_right b q
  rw [h] at g
  exact ⟨g, Nat.sub_le_sub_left g p⟩

theorem extra (p w b : Nat) (hb : 0 < b) :
    min p (w-1) ≤ kept p w b ∧ kept p w b < min p (w-1) + b := by
  obtain ⟨a,d⟩ := upper p w b hb
  unfold oldStart at a d
  unfold kept
  omega

theorem live (p w b q k : Nat) (hb : 0 < b) (hq : p ≤ q) (valid : q < k+w) :
    origin p w b ≤ k ∧ (k-origin p w b) % b = k % b := by
  have a := (upper p w b hb).1
  unfold oldStart at a
  have here : origin p w b ≤ k := by omega
  refine ⟨here, ?_⟩
  have h : (k-origin p w b + origin p w b) % b = k % b := by rw [Nat.sub_add_cancel here]
  unfold origin at *
  rw [Nat.add_mul_mod_self_right] at h
  exact h

theorem masked (p w q k : Nat) (hq : p ≤ q) (left : k < oldStart p w) :
    k+w ≤ q := by
  unfold oldStart at left
  omega

theorem first (p : Nat) (hp : p % 32 = 0) :
    kept p 256 32 = min p 256 := by
  unfold kept origin oldStart
  omega

theorem later (p : Nat) (hp : p % 32 = 0) :
    kept (255+p) 256 32 = 255 := by
  unfold kept origin oldStart
  omega

#print axioms Alignment.least
#print axioms Alignment.live
#print axioms Alignment.first
#print axioms Alignment.later
end Alignment
