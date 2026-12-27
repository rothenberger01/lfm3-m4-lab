import Block
import Pair
import Diagonal

/-!
# Pair energies on the diagonal blocks

Attach to a set of holes the sum of the potential over all ordered pairs.
Each pair evolves with the two-walk law until a collision. On a larger set,
rejecting even a single collision discards strictly positive energy because
no output can receive three different inputs.
-/
namespace Periodic
open Finset
noncomputable section
namespace Energy
variable {m : ℕ} {z : ℝ}
local notation "V" => Fin (2*m)

private def cost (z : ℝ) (x y : V) : ℝ :=
  Pair.potential (2*m) z ((x.val:ℤ)-y.val)

private theorem d_ne {x y : V} (hxy : x ≠ y) :
    ((x.val:ℤ)-y.val) % ((2*m:ℕ):ℤ) ≠ 0 := by
  intro h
  have e := Int.emod_eq_emod_iff_emod_sub_eq_zero.mpr h
  rw [← Int.natCast_emod, ← Int.natCast_emod, Nat.mod_eq_of_lt x.isLt, Nat.mod_eq_of_lt y.isLt] at e
  exact hxy (Fin.ext (Int.ofNat_inj.mp e))

private theorem cost_pos (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2) {x y : V}
    (hxy : x ≠ y) : 0 < cost z x y :=
  Pair.potential_pos (by omega) hz _ (d_ne hxy)

private theorem cost_self (hm : 2 ≤ m) (z : ℝ) (x : V) : cost z x x = 0 := by
  rw [cost,sub_self,Pair.potential_zero (by omega)]

private theorem cost_nn (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2) (x y : V) :
    0 ≤ cost z x y := by
  by_cases hxy : x = y
  · rw [hxy,cost_self hm]
  exact (cost_pos hm hz hxy).le

private theorem cost_go (z : ℝ) (x y : V) (a b : Bool) :
    cost z (go _ x a) (go _ y b) =
      Pair.potential (2*m) z (2*((x.val:ℤ)-y.val)+a.toNat-b.toNat) := by
  unfold cost go
  dsimp only
  rw [Int.natCast_emod,Int.natCast_emod, ← Pair.potential_mod (2*m),
    ← Int.sub_emod, Pair.potential_mod]
  push_cast
  congr 1
  ring

private theorem cost_step (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2)
    (hf : Pair.F (2*m) z = 1) {x y : V} (hxy : x ≠ y) :
    cost z (go _ x false) (go _ y false) + cost z (go _ x true) (go _ y false) +
      cost z (go _ x false) (go _ y true) + cost z (go _ x true) (go _ y true) =
        4 * ((1/z)*cost z x y) := by
  have h := Pair.potential_eq (q := 2*m) (by omega) hz hf _ (d_ne hxy)
  simp only [cost_go,Bool.toNat_true,Bool.toNat_false,Int.natCast_one,Int.natCast_zero,
    add_zero,sub_zero,add_sub_cancel_right]
  unfold cost
  linarith

private def flip {α : Type} [DecidableEq α] (x : α) (f : α → Bool) : α → Bool :=
  fun i => if i = x then !(f i) else f i

private theorem flip_sum {α : Type} [Fintype α] [DecidableEq α] (x : α)
    (B : (α → Bool) → ℝ) : (∑ f, B (flip x f)) = ∑ f, B f := by
  have e (f : α → Bool) : flip x (flip x f) = f := by
    funext i
    by_cases hi : i = x <;> simp [flip,hi]
  exact sum_nbij' (flip x) (flip x) (fun _ _ => mem_univ _) (fun _ _ => mem_univ _)
    (fun f _ => e f) (fun f _ => e f) (fun _ _ => rfl)

private theorem bit_sum {α : Type} [Fintype α] [DecidableEq α] {x y : α} (hxy : x ≠ y)
    (B : Bool → Bool → ℝ) (c : ℝ)
    (hB : B false false + B true false + B false true + B true true = 4*c) :
    (∑ f : α → Bool, B (f x) (f y)) = 2^Fintype.card α * c := by
  let P := fun f : α → Bool => B (f x) (f y)
  have h (f : α → Bool) : P f + P (flip x f) + P (flip y f) + P (flip x (flip y f)) = 4*c := by
    simp only [P,flip,if_true,if_neg hxy,if_neg hxy.symm]
    cases f x <;> cases f y <;> simp only [Bool.not_true,Bool.not_false] <;> linarith
  have he := sum_congr (s₁ := univ) rfl (fun f _ => h f)
  rw [sum_add_distrib,sum_add_distrib,sum_add_distrib,flip_sum x P,flip_sum y P,
    flip_sum y (fun f => P (flip x f)),flip_sum x P,
    sum_const,card_univ,Fintype.card_fun,Fintype.card_bool,nsmul_eq_mul] at he
  push_cast at he
  change (∑ f, P f) = _
  linarith

private def total (z : ℝ) (S : Holes m) := ∑ x ∈ S, ∑ y ∈ S, cost z x y
private def pay (z : ℝ) (S : Holes m) (f : S → Bool) :=
  ∑ x : S, ∑ y : S, cost z (go _ x.val (f x)) (go _ y.val (f y))

private theorem pair_sum (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2)
    (hf : Pair.F (2*m) z = 1) {S : Holes m} (x y : S) :
    (∑ f : S → Bool, cost z (go _ x.val (f x)) (go _ y.val (f y))) =
        2^S.card * ((1/z)*cost z x.val y.val) := by
  by_cases hxy : x = y
  · simp [hxy,cost_self hm]
  rw [← Fintype.card_coe S]
  exact bit_sum hxy (fun a b => cost z (go _ x.val a) (go _ y.val b)) _
    (cost_step hm hz hf (fun e => hxy (Subtype.ext e)))

private theorem pay_sum (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2)
    (hf : Pair.F (2*m) z = 1) (S : Holes m) :
    (∑ f : S → Bool, pay z S f) = (2^S.card * (1/z)) * total z S := by
  unfold pay total
  rw [sum_comm, ← sum_coe_sort S (fun x => ∑ y ∈ S, cost z x y),mul_sum]
  apply sum_congr rfl
  intro x _
  rw [sum_comm, ← sum_coe_sort S (fun y => cost z x.val y),mul_sum]
  apply sum_congr rfl
  intro y _
  rw [pair_sum hm hz hf,mul_assoc]

private theorem total_pos (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2) (i : State m) :
    0 < total z i.val := by
  obtain ⟨x,hx,y,hy,hne⟩ := one_lt_card.mp i.property
  unfold total
  exact sum_pos' (fun _ _ => sum_nonneg (fun _ _ => cost_nn hm hz _ _))
    ⟨x,hx,sum_pos' (fun _ _ => cost_nn hm hz _ _) ⟨y,hy,cost_pos hm hz hne⟩⟩

private theorem pay_nn (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2) {S : Holes m} (f : S → Bool) :
    0 ≤ pay z S f :=
  sum_nonneg (fun _ _ => sum_nonneg (fun _ _ => cost_nn hm hz _ _))

private theorem pay_pos (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2) {S : Holes m}
    (hs : 3 ≤ S.card) (f : S → Bool) : 0 < pay z S f := by
  have ex : ∃ x y : S, go _ x.val (f x) ≠ go _ y.val (f y) := by
    by_contra! he
    have hinj : Function.Injective (fun x : S => Diag.side x.val) := by
      intro x y e
      have h := he x y
      rw [Diag.go_eq_out,Diag.go_eq_out,Diag.out_eq_iff] at h
      exact Subtype.ext (Diag.input_eq h.1 e)
    have h := Fintype.card_le_of_injective _ hinj
    rw [Fintype.card_coe,Fintype.card_bool] at h
    omega
  obtain ⟨x,y,hne⟩ := ex
  unfold pay
  exact sum_pos' (fun _ _ => sum_nonneg (fun _ _ => cost_nn hm hz _ _))
    ⟨x,mem_univ _,sum_pos' (fun _ _ => cost_nn hm hz _ _) ⟨y,mem_univ _,cost_pos hm hz hne⟩⟩

private theorem pay_zero (hm : 2 ≤ m) (z : ℝ) {S : Holes m} (f : S → Bool)
    (hs : (succSet S f).card ≤ 1) : pay z S f = 0 := by
  have h (x : S) : go _ x.val (f x) ∈ succSet S f :=
    mem_image.mpr ⟨x,mem_univ _,rfl⟩
  apply sum_eq_zero
  intro x _
  apply sum_eq_zero
  intro y _
  rw [card_le_one.mp hs _ (h x) _ (h y),cost_self hm]

private theorem pay_eq (z : ℝ) {S : Holes m} (f : S → Bool) (hs : (succSet S f).card = S.card) :
    total z (succSet S f) = pay z S f := by
  have hi : Set.InjOn (fun i : S => go _ i.val (f i)) ↑(univ : Finset S) := by
    apply card_image_iff.mp
    rw [card_univ,Fintype.card_coe]
    exact hs
  unfold total succSet pay
  rw [sum_image hi]
  exact sum_congr rfl (fun _ _ => sum_image hi)

private def kept (z : ℝ) (S : Holes m) (f : S → Bool) :=
  if (succSet S f).card = S.card then pay z S f else 0

private theorem kept_le (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2) {S : Holes m} (f : S → Bool) :
    kept z S f ≤ pay z S f := by
  unfold kept
  split
  · exact le_rfl
  · exact pay_nn hm hz f

private theorem kept_two (hm : 2 ≤ m) (z : ℝ) {S : Holes m} (hs : S.card = 2) (f : S → Bool) :
    kept z S f = pay z S f := by
  unfold kept
  split
  · rfl
  · have := succ_card S f
    exact (pay_zero hm z f (by omega)).symm

private def row (z : ℝ) (i : State m) : ℝ :=
  ∑ j : State m, if j.val.card = i.val.card then scaled m (1/z) i j * total z j.val else 0

private theorem sum_target (z : ℝ) (i : State m) (f : i.val → Bool) :
    (∑ j : State m, if j.val.card = i.val.card then
      (if succSet i.val f = j.val then total z j.val else 0) else 0) = kept z i.val f := by
  by_cases hc : (succSet i.val f).card = i.val.card
  · let k : State m := ⟨succSet i.val f,hc.symm ▸ i.property⟩
    calc
      _ = ∑ j : State m, if k = j then total z j.val else 0 := by
        apply sum_congr rfl
        intro j _
        by_cases h : k = j
        · subst j
          simp [k,hc]
        · have hn : succSet i.val f ≠ j.val := fun e => h (Subtype.ext e)
          simp [h,hn]
      _ = total z k.val := Fintype.sum_ite_eq k (fun j => total z j.val)
      _ = _ := by rw [kept,if_pos hc,← pay_eq z f hc]
  · rw [kept,if_neg hc]
    apply sum_eq_zero
    intro j _
    split
    · rename_i hj
      have hn : succSet i.val f ≠ j.val := fun e => hc ((congrArg Finset.card e).trans hj)
      rw [if_neg hn]
    · rfl

private theorem row_sum (hz : 1 < z) (i : State m) :
    (2^i.val.card * (1/z)) * row z i = ∑ f : i.val → Bool, kept z i.val f := by
  have hz0 : 0 < z := by linarith
  simp_rw [← sum_target z i]
  rw [sum_comm, row, mul_sum]
  apply sum_congr rfl
  intro j _
  by_cases he : j.val.card = i.val.card
  · simp only [if_pos he,scaled,block,diagonal _ _ he.symm]
    rw [← sum_filter, sum_const,nsmul_eq_mul]
    unfold ways
    field_simp
    ring
  · simp [he]

theorem certificate (hm : 2 ≤ m) (hz : 1 < z) (hz' : z < 2) (hf : Pair.F (2*m) z = 1) :
    (∀ i : State m, 0 < total z i.val) ∧
    (∀ i : State m, row z i ≤ total z i.val) ∧
    (∀ i : State m, i.val.card = 2 → row z i = total z i.val) ∧
    (∀ i : State m, 3 ≤ i.val.card →
      (∃ f : i.val → Bool, (succSet i.val f).card < i.val.card) → row z i < total z i.val) := by
  have hzI : z ∈ Set.Icc (1:ℝ) 2 := ⟨hz.le,hz'.le⟩
  have pos (i : State m) : 0 < (2:ℝ)^i.val.card * (1/z) := by
    have : 0 < z := by linarith
    positivity
  refine ⟨total_pos hm hzI, ?_, ?_, ?_⟩
  · intro i
    apply le_of_mul_le_mul_left _ (pos i)
    rw [row_sum hz, ← pay_sum hm hzI hf]
    exact sum_le_sum (fun f _ => kept_le hm hzI f)
  · intro i hi
    apply mul_left_cancel₀ (pos i).ne'
    rw [row_sum hz, ← pay_sum hm hzI hf]
    exact sum_congr rfl (fun f _ => kept_two hm z hi f)
  · rintro i hi ⟨f, hf'⟩
    apply lt_of_mul_lt_mul_left _ (pos i).le
    rw [row_sum hz, ← pay_sum hm hzI hf]
    refine sum_lt_sum (fun g _ => kept_le hm hzI g) ⟨f,mem_univ _,?_⟩
    rw [kept,if_neg hf'.ne]
    exact pay_pos hm hzI hi f

end Energy

/-- A positive energy preserved on the pair block, decreasing on larger
blocks and strictly decreasing wherever a collision is possible. -/
theorem energy {m : ℕ} (hm : 2 ≤ m) {z : ℝ} (hz : 1 < z) (hz' : z < 2)
    (hf : Pair.F (2*m) z = 1) :
    ∃ W : State m → ℝ, (∀ i, 0 < W i) ∧
      (∀ i : State m, (∑ j : State m, if j.val.card = i.val.card then
        scaled m (1/z) i j * W j else 0) ≤ W i) ∧
      (∀ i : State m, i.val.card = 2 → (∑ j : State m, if j.val.card = i.val.card then
        scaled m (1/z) i j * W j else 0) = W i) ∧
      (∀ i : State m, 3 ≤ i.val.card → (∃ f : i.val → Bool, (succSet i.val f).card < i.val.card) →
        (∑ j : State m, if j.val.card = i.val.card then
          scaled m (1/z) i j * W j else 0) < W i) := by
  exact ⟨fun i => Energy.total z i.val,Energy.certificate hm hz hz' hf⟩

#print axioms energy

end
end Periodic
