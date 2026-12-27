import Periodic
import Mathlib.SetTheory.Cardinal.Finite
import Mathlib.Data.Fintype.Pi
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
namespace Periodic

def go (q : ℕ) (s : Fin q) (a : Bool) : Fin q :=
  ⟨(2*s.val + a.toNat) % q, Nat.mod_lt _ (Nat.zero_lt_of_lt s.isLt)⟩

def succSet {q : ℕ} (S : Finset (Fin q)) (f : S → Bool) : Finset (Fin q) :=
  Finset.univ.image (fun i : S => go q i.val (f i))

def num (q : ℕ) : ℕ → Finset (Fin q) → ℕ
  | 0, _ => 1
  | n+1, S => ∑ f : S → Bool, num q n (succSet S f)

end Periodic
