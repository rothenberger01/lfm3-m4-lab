import Low
import Diagonal
import Mathlib.Algebra.BigOperators.Ring.Finset
namespace Periodic.Low
open Finset
variable {m : ℕ}
local notation "V" => Fin (2*m)
def gap (s : V) (f : del s → Bool) := !(f ⟨twin s,mem_del.mpr (twin_ne s)⟩)

theorem gap_miss (s : V) (f : del s → Bool) :
    go _ s (gap s f) ∉ succSet (del s) f := by
  simp only [succSet,mem_image,mem_univ,true_and,go_eq,not_exists]
  intro x he
  have hx : x = ⟨twin s,mem_del.mpr (twin_ne s)⟩ :=
    Subtype.ext (he.2.resolve_left (mem_del.mp x.property))
  subst x
  simpa [gap] using he.1

theorem gap_inv (s : V) (p : full m → Bool) (a : Bool)
    (h : go _ s a ∉ succSet (full m) p) :
    extRow s (rest s p) = p ∧ gap s (rest s p) = a := by
  have hn (x : full m) (hx : x.val = s ∨ x.val = twin s) : p x = !a := by
    have hne : p x ≠ a := by
      intro he
      exact h (mem_image.mpr ⟨x,mem_univ _,(go_eq s _ a _).mpr ⟨he,hx⟩⟩)
    cases a <;> cases hpx : p x <;> simp_all
  have ht := hn ⟨twin s,mem_univ _⟩ (Or.inr rfl)
  constructor
  · funext x
    by_cases hd : x.val ∈ del s
    · simp [extRow,hd,rest]
    · rw [hn x (Or.inl (not_not.mp (mt mem_del.mpr hd)))]
      simp [extRow,hd,rest,ht]
  · simp [gap,rest,ht]

theorem missing_ways (s : V) (J : Holes m) :
    ways (del s) Jᶜ = ways (full m) Jᶜ * (univ.filter (fun a : Bool => go _ s a ∈ J)).card := by
  unfold ways
  rw [← card_product]
  refine card_bij' (fun f _ => (extRow s f,gap s f)) (fun p _ => rest s p.1) ?_ ?_ ?_ ?_
  · intro f h
    have he := (mem_filter.mp h).2
    have hx := gap_miss s f
    rw [he,mem_compl,not_not] at hx
    simp [ext_image,he,hx]
  · rintro ⟨p,a⟩ h
    simp only [mem_product,mem_filter,mem_univ,true_and] at h
    have hi := gap_inv s p a (by rw [h.1,mem_compl,not_not]; exact h.2)
    simp only [mem_filter,mem_univ,true_and]
    rw [← ext_image,hi.1,h.1]
  · intro f _
    funext x
    simp [rest,extRow,x.property]
  · rintro ⟨p,a⟩ h
    simp only [mem_product,mem_filter,mem_univ,true_and] at h
    have hi := gap_inv s p a (by rw [h.1,mem_compl,not_not]; exact h.2)
    exact Prod.ext hi.1 hi.2

theorem twice (J : Holes m) :
    ∑ s : V, (univ.filter (fun a : Bool => go _ s a ∈ J)).card = 2 * J.card := by
  have h := sum_card_fiberwise_eq_card_filter (univ : Finset (V × Bool)) J
    (fun p => go _ p.1 p.2)
  simp only [fiber,sum_const,smul_eq_mul,Nat.mul_comm J.card] at h
  rw [h]
  simp only [card_eq_sum_ones,sum_filter,Fintype.sum_prod_type]

theorem row (J : Holes m) :
    ∑ s : V, wt m {s} J = 2 * J.card * wt m ∅ J := by
  have ee (s : V) : ways ({s} : Holes m)ᶜ Jᶜ =
      ways (full m) Jᶜ * (univ.filter (fun a : Bool => go _ s a ∈ J)).card := missing_ways s J
  simp only [wt,ee,div_eq_mul_inv,← sum_mul,← Nat.cast_sum,← mul_sum,twice,compl_empty,full]
  push_cast
  ring


theorem zero : wt m ∅ ∅ = 1 := by
  rw [diagonal _ _ rfl]
  have hu : ways (∅ : Holes m) ∅ = 1 := by
    have h (f : (∅ : Holes m) → Bool) : succSet ∅ f = ∅ :=
      card_eq_zero.mp (Nat.eq_zero_of_le_zero (succ_card _ f))
    simp [ways,h]
  simp [hu]

theorem one_ways (s y : V) :
    ways {s} {y} = (univ.filter (fun a : Bool => go _ s a ∈ ({y} : Holes m))).card := by
  let i : ({s} : Holes m) := ⟨s,mem_singleton_self _⟩
  have hi (j : ({s} : Holes m)) : j = i := Subtype.ext (mem_singleton.mp j.property)
  have hw (f : ({s} : Holes m) → Bool) : succSet {s} f = {go _ s (f i)} := by
    ext z
    simp only [succSet,mem_image,mem_univ,true_and,mem_singleton]
    constructor
    · rintro ⟨j,rfl⟩
      rw [hi j]
    · intro hz
      exact ⟨i,hz.symm⟩
  unfold ways
  refine card_bij' (fun f _ => f i) (fun a _ _ => a) ?_ ?_ ?_ (fun a _ => rfl)
  · intro f h
    simpa [hw] using h
  · intro a h
    simpa [hw] using h
  · intro f _
    funext x
    exact congrArg f (hi x).symm

theorem single (y : V) : wt m ∅ {y} = 1/2 := by
  have h := row ({y} : Holes m)
  have hw (s : V) : wt m {s} {y} =
      ((univ.filter (fun a : Bool => go _ s a ∈ ({y} : Holes m))).card : ℝ) / 2 := by
    rw [diagonal _ _ (by simp),one_ways]
    simp
  simp only [hw,div_eq_mul_inv,← sum_mul,← Nat.cast_sum,twice,card_singleton] at h
  norm_num at h
  linarith


end Periodic.Low
