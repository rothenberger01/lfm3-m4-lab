import Defs
import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.Powerset
import Mathlib.Algebra.BigOperators.Group.Finset.Pi
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.GCongr

namespace Periodic
abbrev Holes (m : ℕ) := Finset (Fin (2*m))

def ways {q : ℕ} (S T : Finset (Fin q)) : ℕ :=
  (Finset.univ.filter (fun f : S → Bool => succSet S f = T)).card

noncomputable def wt (m : ℕ) (H J : Holes m) : ℝ :=
  (ways Hᶜ Jᶜ : ℝ) / (2:ℝ)^m

theorem wt_nn {m : ℕ} (H J : Holes m) : 0 ≤ wt m H J := by
  unfold wt
  positivity

theorem succ_card {q : ℕ} (S : Finset (Fin q)) (f : S → Bool) :
    (succSet S f).card ≤ S.card := by
  unfold succSet
  exact Finset.card_image_le.trans (by simp)

theorem wt_zero {m : ℕ} (H J : Holes m) (hj : J.card < H.card) :
    wt m H J = 0 := by
  have hn (f : (Hᶜ : Holes m) → Bool) : succSet Hᶜ f ≠ Jᶜ := by
    intro h
    have h' := succ_card _ f
    rw [h] at h'
    have ha := Finset.card_compl_add_card H
    have hb := Finset.card_compl_add_card J
    omega
  simp [wt, ways, hn]

noncomputable def mat {ι : Type} [Fintype ι] (t : ι → ι → ℝ) (f : ι → ℝ) (i : ι) : ℝ :=
  ∑ j, t i j * f j

noncomputable def orbit {ι : Type} [Fintype ι] (t : ι → ι → ℝ) : ℕ → ι → ℝ
  | 0 => fun _ => 1
  | n+1 => mat t (orbit t n)

end Periodic
