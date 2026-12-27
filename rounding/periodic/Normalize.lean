import Counting
import Row
import Block
import Tail

namespace Periodic
noncomputable section
open Finset

/-- Number of extensionally distinct functions on all integers, at length k. -/
def N (q k : ℕ) : ℕ :=
  Nat.card {F : ℤ → ℤ // ∃ w : Program, w.length = k ∧ run q w = F}

def u (q k : ℕ) : ℝ := (N q k : ℝ) / ((2 : ℝ)^(q / 2))^k

variable {m : ℕ}

theorem num_rec (H : Holes m) (n : ℕ) :
    num (2*m) (n+1) Hᶜ = ∑ J : Holes m, ways Hᶜ Jᶜ * num (2*m) n Jᶜ := by
  rw [num, ← sum_fiberwise univ (fun f : (Hᶜ : Holes m) → Bool => (succSet Hᶜ f)ᶜ)]
  refine sum_congr rfl fun J _ => ?_
  have he (f : (Hᶜ : Holes m) → Bool) : (succSet Hᶜ f)ᶜ = J ↔ succSet Hᶜ f = Jᶜ :=
    by
      constructor <;> intro h
      · rw [← h,compl_compl]
      · rw [h,compl_compl]
  simp only [he,ways]
  rw [← smul_eq_mul _ (num (2*m) n Jᶜ),← sum_const]
  exact sum_congr rfl fun i hi => by rw [(mem_filter.mp hi).2]

theorem norm_num_orbit (n : ℕ) (H : Holes m) :
    (num (2*m) n Hᶜ : ℝ) / ((2:ℝ)^m)^n = orbit (wt m) n H := by
  induction n generalizing H with
  | zero => simp [orbit,num]
  | succ n ih =>
    rw [num_rec,orbit,mat,pow_succ,Nat.cast_sum,div_eq_mul_inv,sum_mul]
    refine sum_congr rfl fun J _ => ?_
    rw [← ih,wt,Nat.cast_mul]
    ring

theorem u_orbit (hm : 2 ≤ m) (n : ℕ) : u (2*m) n = orbit (wt m) n ∅ := by
  rw [u,N,Counting.count_outputs (by omega),Nat.mul_div_cancel_left _ (by decide),
    ← norm_num_orbit,compl_empty]

def ratStep (m : ℕ) : Module.End ℚ (Holes m → ℚ) where
  toFun f H := ∑ J, (ways Hᶜ Jᶜ : ℚ) / 2^m * f J
  map_add' f g := by ext; simp [mul_add,sum_add_distrib]
  map_smul' c f := by
    ext H
    simp [mul_sum,mul_left_comm]

theorem ratOrbit (n : ℕ) (H : Holes m) :
    orbit (wt m) n H = ↑(((ratStep m)^n) (fun _ => (1:ℚ)) H) := by
  induction n generalizing H with
  | zero => simp [orbit]
  | succ n ih =>
    rw [orbit,mat,pow_succ',Module.End.mul_apply]
    change _ = ((∑ J, (ways Hᶜ Jᶜ : ℚ) / 2^m * (((ratStep m)^n) (fun _ => (1:ℚ)) J) : ℚ) : ℝ)
    push_cast
    simp only [wt,ih]

theorem ratU (hm : 2 ≤ m) (n : ℕ) :
    u (2*m) n = ↑((LinearMap.proj (R := ℚ) (φ := fun _ : Holes m => ℚ) ∅)
      (((ratStep m)^n) (fun _ => (1:ℚ)))) := by
  rw [u_orbit hm,ratOrbit]
  rfl

end
end Periodic
