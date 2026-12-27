import Reach

/-!
# Collision in closed classes and access from the empty set

If all assignments preserve the cardinality, a pair of marked holes can follow
arbitrary bits inside the closed class. Since two arbitrary trajectories can
both reach zero, this forces every pair of holes to coincide.
-/

namespace Periodic

/-- Every nonempty family in the high layers closed under transitions of the
same size contains a state admitting a collision. -/
theorem collision {m : ℕ} (hm : 2 ≤ m) {ρ : ℝ} (hr : 0 < ρ) (S : Set (State m))
    (hne : S.Nonempty) (hbig : ∀ i ∈ S, 3 ≤ i.val.card)
    (hcl : ∀ i ∈ S, ∀ j : State m, j.val.card = i.val.card → 0 < scaled m ρ i j → j ∈ S) :
    ∃ i ∈ S, ∃ f : i.val → Bool, (succSet i.val f).card < i.val.card := by
  by_contra hn
  have same (i : State m) (hi : i ∈ S) (f : i.val → Bool) :
      (succSet i.val f).card = i.val.card :=
    le_antisymm (succ_card i.val f) (le_of_not_gt fun h => hn ⟨i,hi,f,h⟩)
  let P (x y : Fin (2*m)) := ∀ i ∈ S, x ∈ i.val → y ∈ i.val → x = y
  have step : ∀ (x y : Fin (2*m)) (a b : Bool), P (go _ x a) (go _ y b) → P x y := by
    intro x y a b hp i hi hx hy
    by_contra hne'
    let f : i.val → Bool := fun z => if z.val = x then a else b
    have he := same i hi f
    let j : State m := ⟨succSet i.val f, he.symm ▸ i.property⟩
    have hj : j ∈ S := by
      apply hcl i hi j he
      apply div_pos _ hr
      rw [block, diagonal i.val j.val he.symm]
      refine div_pos (Nat.cast_pos.mpr (Finset.card_pos.mpr ?_)) (by positivity)
      exact ⟨f,Finset.mem_filter.mpr ⟨Finset.mem_univ _,rfl⟩⟩
    have e := hp j hj (Finset.mem_image.mpr ⟨⟨x,hx⟩,Finset.mem_univ _,by simp [f]⟩)
      (Finset.mem_image.mpr ⟨⟨y,hy⟩,Finset.mem_univ _,by simp [f,Ne.symm hne']⟩)
    have hc : (succSet i.val f).card = (Finset.univ : Finset i.val).card := by rw [he]; simp
    have eq : (⟨x,hx⟩ : i.val) = ⟨y,hy⟩ :=
      Finset.card_image_iff.mp hc (Finset.mem_univ _) (Finset.mem_univ _)
        (by simpa [f,Ne.symm hne'] using e)
    exact hne' (congrArg Subtype.val eq)
  obtain ⟨i,hi⟩ := hne
  have hb := hbig i hi
  obtain ⟨x,hx,y,hy,hxy⟩ := Finset.one_lt_card.mp (show 1 < i.val.card by omega)
  exact hxy (Reach.back_from_origin (by omega) P (fun _ _ _ _ => rfl) step x y i hi hx hy)

open Diag in
/-- Start from a permutation and redirect only the inputs hitting either of
the two chosen odd outputs. Their new outputs are even and already covered. -/
theorem access {m : ℕ} (hm : 2 ≤ m) :
    ∃ i : State m, i.val.card = 2 ∧ 0 < wt m ∅ i.val := by
  let x : Fin m := ⟨0,by omega⟩
  let y : Fin m := ⟨1,by omega⟩
  let H : Holes m := {out x true, out y true}
  have hc : H.card = 2 := Finset.card_pair (by rw [Ne,out_eq_iff]; simp [x,y,Fin.ext_iff])
  let c : Fin m → Bool := fun _ => false
  let f : ↥(Finset.univ : Holes m) → Bool :=
    fun i => if perm c i.val ∈ H then false else bit c i.val
  have hf : succSet Finset.univ f = Hᶜ := by
    ext z
    rw [Finset.mem_compl]
    constructor
    · intro hz
      obtain ⟨i,_,rfl⟩ := Finset.mem_image.mp hz
      by_cases hi : perm c i.val ∈ H
      · simp only [f,if_pos hi]; simp [H,go_eq_out]
      · simp only [f,if_neg hi]; exact hi
    · intro hz
      obtain ⟨s,rfl⟩ := Finite.surjective_of_injective (perm_inj c) z
      exact Finset.mem_image.mpr ⟨⟨s,Finset.mem_univ _⟩, Finset.mem_univ _,
        by simp only [f,if_neg hz]; rfl⟩
  refine ⟨⟨H,hc.ge⟩,hc,?_⟩
  rw [wt,Finset.compl_empty]
  refine div_pos (Nat.cast_pos.mpr (Finset.card_pos.mpr ?_)) (by positivity)
  exact ⟨f,Finset.mem_filter.mpr ⟨Finset.mem_univ _,hf⟩⟩

end Periodic

#print axioms Periodic.collision
#print axioms Periodic.access
