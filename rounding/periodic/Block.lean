import Trans
namespace Periodic
noncomputable section
open Finset
abbrev State (m : ℕ) := { H : Holes m // 2 ≤ H.card }
variable {m : ℕ}
def block (m : ℕ) (i j : State m) : ℝ := wt m i.1 j.1
def scaled (m : ℕ) (ρ : ℝ) (i j : State m) : ℝ := block m i j / ρ

theorem scaled_nn {ρ : ℝ} (hr : 0 < ρ) (i j : State m) :
    0 ≤ scaled m ρ i j := div_nonneg (wt_nn i.1 j.1) hr.le

theorem mat_iter {ι : Type} [Fintype ι] (t : ι → ι → ℝ) (n : ℕ) :
    (mat t)^[n] (fun _ => 1) = orbit t n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [Function.iterate_succ_apply',ih,orbit]
end
end Periodic
