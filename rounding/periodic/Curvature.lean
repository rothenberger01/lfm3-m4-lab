import Normalize
import Collision

namespace Periodic
noncomputable section
open Finset
variable {m : ℕ}

theorem sum_state (f : Holes m → ℝ) :
    (∑ i : State m, f i.val) = ∑ H : Holes m, if 2 ≤ H.card then f H else 0 := by
  rw [← sum_filter]
  exact (sum_subtype _ (fun _ => by simp) f).symm

theorem high_card (f : Holes m → ℝ) (h : ∀ H, H.card < 2 → f H = 0) :
    (∑ H, f H) = ∑ i : State m, f i.val := by
  rw [sum_state]
  exact sum_congr rfl fun H _ => by split <;> [rfl; exact h H (by omega)]

theorem block_orbit (n : ℕ) (i : State m) :
    orbit (wt m) n i.val = orbit (block m) n i := by
  induction n generalizing i with
  | zero => rfl
  | succ n ih =>
    rw [orbit,orbit,mat,mat,high_card _ (fun H hh => by
      rw [wt_zero _ _ (hh.trans_le i.property),zero_mul])]
    exact sum_congr rfl fun j _ => by rw [ih]; rfl

theorem scale_orbit {ρ : ℝ} (hr : 0 < ρ) (n : ℕ) (i : State m) :
    orbit (block m) n i = ρ^n * orbit (scaled m ρ) n i := by
  induction n generalizing i with
  | zero => simp [orbit]
  | succ n ih =>
    rw [orbit,orbit,mat,mat,mul_sum]
    refine sum_congr rfl fun j _ => ?_
    rw [scaled,ih,pow_succ]
    field_simp
    ring

def singles (f : Holes m → ℝ) := (1/2 : ℝ) * ∑ s : Fin (2*m), f {s}

theorem first_row (f : Holes m → ℝ) :
    mat (wt m) f ∅ = f ∅ + singles f + ∑ i : State m, wt m ∅ i.val * f i.val := by
  have e (H : Holes m) :
      wt m ∅ H * f H = (if H = ∅ then f ∅ else 0)
        + (1/2 : ℝ) * (∑ s : Fin (2*m), if H = {s} then f {s} else 0)
        + (if 2 ≤ H.card then wt m ∅ H * f H else 0) := by
    by_cases he : H = ∅
    · have hn (s : Fin (2*m)) : (∅ : Holes m) ≠ {s} := (singleton_ne_empty _).symm
      simp [he,Low.zero,hn]
    by_cases ho : H.card = 1
    · obtain ⟨s,rfl⟩ := card_eq_one.mp ho
      simp [Low.single]
    have hh : 2 ≤ H.card := by
      have := card_pos.mpr (nonempty_iff_ne_empty.mpr he)
      omega
    have hn (s : Fin (2*m)) : H ≠ {s} := fun eq => ho (by simp [eq])
    simp [hh,he,hn]
  rw [mat,sum_congr rfl (fun H _ => e H),sum_add_distrib,sum_add_distrib,
    ← mul_sum, sum_comm (s := univ) (t := (univ : Finset (Fin (2*m)))),
    sum_state (fun H => wt m ∅ H * f H)]
  simp [singles]

theorem single_row (f : Holes m → ℝ) :
    singles (mat (wt m) f) - (mat (wt m) f ∅ - f ∅) =
    ∑ i : State m, wt m ∅ i.val * ((i.val.card - 1 : ℝ) * f i.val) := by
  have e : f ∅ = ∑ H : Holes m, if H = ∅ then f ∅ else 0 := by simp
  unfold singles mat
  rw [sum_comm,mul_sum,sub_sub_eq_add_sub, e,← sum_add_distrib,← sum_sub_distrib,
    sum_state (fun H => wt m ∅ H * ((H.card - 1 : ℝ) * f H))]
  refine sum_congr rfl fun H _ => ?_
  rw [← sum_mul, Low.row]
  by_cases he : H = ∅
  · simp [he,Low.zero]
  by_cases ho : H.card = 1
  · simp [he,ho]; ring
  have hh : 2 ≤ H.card := by
    have := card_pos.mpr (nonempty_iff_ne_empty.mpr he)
    omega
  rw [if_pos hh,if_neg he]
  ring

theorem curvature (hm : 2 ≤ m) (n : ℕ) :
    secondDiff (u (2*m)) n = ∑ i : State m, wt m ∅ i.val *
        (((i.val.card : ℝ)-1)*orbit (block m) n i + orbit (block m) (n+1) i) := by
  let f := orbit (wt m) n
  have e : secondDiff (u (2*m)) n =
      mat (wt m) (mat (wt m) f) ∅ - 2*mat (wt m) f ∅ + f ∅ := by
    simp only [secondDiff,u_orbit hm,orbit,f]
  rw [e,first_row (mat (wt m) f)]
  have h := single_row f
  simp only [← block_orbit,mul_add,sum_add_distrib]
  change _ = (∑ i : State m, wt m ∅ i.val * (((i.val.card:ℝ)-1)*f i.val)) +
      ∑ i : State m, wt m ∅ i.val * mat (wt m) f i.val
  rw [← h]
  ring


theorem num_pos {q : ℕ} (n : ℕ) (S : Finset (Fin q)) : 0 < num q n S := by
  induction n generalizing S with
  | zero => exact Nat.zero_lt_one
  | succ n ih =>
    rw [num]
    exact sum_pos (fun _ _ => ih _) univ_nonempty

theorem block_pos (n : ℕ) (i : State m) : 0 < orbit (block m) n i := by
  rw [← block_orbit,← norm_num_orbit]
  exact div_pos (Nat.cast_pos.mpr (num_pos _ _)) (by positivity)

theorem state_one (i : State m) : 0 < (i.val.card : ℝ) - 1 :=
  sub_pos.mpr (by exact_mod_cast (show 1 < i.val.card from i.property))

theorem increase (hm : 2 ≤ m) : u (2*m) 0 < u (2*m) 1 := by
  rw [u_orbit hm,u_orbit hm]
  change orbit (wt m) 0 ∅ < mat (wt m) (orbit (wt m) 0) ∅
  rw [first_row]
  have hs : 0 < singles (orbit (wt m) 0) := by
    simp [singles,orbit]
    positivity
  have hp : 0 ≤ ∑ i : State m, wt m ∅ i.val * orbit (wt m) 0 i.val :=
    sum_nonneg fun i _ => by rw [orbit,mul_one]; exact wt_nn _ _
  linarith

theorem strict_curvature (hm : 2 ≤ m) (n : ℕ) : 0 < secondDiff (u (2*m)) n := by
  rw [curvature hm]
  have hp (i : State m) : 0 < ((i.val.card:ℝ)-1)*orbit (block m) n i + orbit (block m) (n+1) i :=
    add_pos (mul_pos (state_one i) (block_pos _ _)) (block_pos _ _)
  obtain ⟨i,_,hi⟩ := access hm
  exact sum_pos' (fun j _ => mul_nonneg (wt_nn _ _) (hp j).le) ⟨i,mem_univ _,mul_pos hi (hp _)⟩

end
end Periodic
