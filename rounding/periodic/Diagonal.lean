import Trans

/-!
# Complementation on each diagonal block

Group the inputs into pairs `(i, i+m)`. A single coin at each pair specifies a
permutation sending these inputs to `2i, 2i+1` in one of the two possible orders.
Whenever no collision occurs, the bit assignment on a subset extends uniquely
to such a permutation once we choose coins on the pairs missing from the subset.
-/

namespace Periodic
namespace Diag
variable {m : ℕ}

def lo (i : Fin m) : Fin (2*m) := ⟨i.val, by omega⟩
def hi (i : Fin m) : Fin (2*m) := ⟨i.val + m, by omega⟩
def idx (s : Fin (2*m)) : Fin m :=
  ⟨if s.val < m then s.val else s.val - m, by split <;> omega⟩
def side (s : Fin (2*m)) : Bool := decide (m ≤ s.val)
def out (i : Fin m) (a : Bool) : Fin (2*m) :=
  ⟨2*i.val+a.toNat, by cases a <;> simp; omega⟩

@[simp] theorem idx_lo (i : Fin m) : idx (lo i) = i := by
  ext
  simp [lo, idx]
@[simp] theorem idx_hi (i : Fin m) : idx (hi i) = i := by
  ext
  simp [hi, idx, Nat.not_lt.mpr (Nat.le_add_left m i.val)]
@[simp] theorem side_lo (i : Fin m) : side (lo i) = false := by
  simp [lo, side]
@[simp] theorem side_hi (i : Fin m) : side (hi i) = true := by
  simp [hi, side]
theorem lo_inj : Function.Injective (@lo m) := Function.LeftInverse.injective idx_lo
theorem hi_inj : Function.Injective (@hi m) := Function.LeftInverse.injective idx_hi

theorem lo_or_hi (s : Fin (2*m)) : s = lo (idx s) ∨ s = hi (idx s) := by
  simp only [Fin.ext_iff, lo, hi, idx]
  split <;> omega

theorem go_eq_out (s : Fin (2*m)) (a : Bool) : go (2*m) s a = out (idx s) a := by
  have ha : a.toNat ≤ 1 := by cases a <;> decide
  simp only [Fin.ext_iff, go, out, idx]
  split
  · exact Nat.mod_eq_of_lt (by omega)
  · rw [show 2*s.val + a.toNat = 2*(s.val - m)+a.toNat+2*m by omega, Nat.add_mod_right]
    exact Nat.mod_eq_of_lt (by omega)

@[simp] theorem out_eq_iff {i j : Fin m} {a b : Bool} :
    out i a = out j b ↔ i = j ∧ a = b := by
  cases a <;> cases b <;> simp [Fin.ext_iff, out] <;> omega

theorem input_eq {s t : Fin (2*m)} (h : idx s = idx t) (h' : side s = side t) :
    s = t := by
  rcases lo_or_hi s with hs|hs <;> rcases lo_or_hi t with ht|ht <;>
    rw [hs, ht] at h' ⊢ <;> simp [h] at h' ⊢

/-- Assign complementary bits on the two sides of each input pair. -/
def bit (c : Fin m → Bool) (s : Fin (2*m)) := side s ^^ c (idx s)

def perm (c : Fin m → Bool) (s : Fin (2*m)) := go (2*m) s (bit c s)

theorem perm_inj (c : Fin m → Bool) : Function.Injective (perm c) := by
  intro s t e
  simp only [perm, go_eq_out, out_eq_iff, bit] at e
  apply input_eq e.1
  have h := e.2
  rw [e.1] at h
  exact Bool.xor_left_inj.mp h

theorem perm_compl (c : Fin m → Bool) (S : Holes m) :
    Sᶜ.image (perm c) = (S.image (perm c))ᶜ := by
  ext z
  obtain ⟨s,rfl⟩ := Finite.surjective_of_injective (perm_inj c) z
  simp [Finset.mem_image, (perm_inj c).eq_iff]

theorem perm_restrict (c : Fin m → Bool) (S : Holes m) :
    succSet S (fun i => bit c i.val) = S.image (perm c) := by
  ext y
  simp [succSet, perm, Finset.mem_image]

/-- The indices of the pairs on which the bit assignment is unconstrained. -/
def free (S : Holes m) : Finset (Fin m) := (S.image idx)ᶜ

private abbrev Coins (S T : Holes m) := {c : Fin m → Bool // S.image (perm c) = T}
private abbrev Covers (S T : Holes m) := {f : S → Bool // succSet S f = T}

private def project (S T : Holes m) (c : Coins S T) : Covers S T × (free S → Bool) :=
  (⟨fun i => bit c.val i.val, (perm_restrict c.val S).trans c.property⟩, fun j => c.val j.val)

private theorem project_inj (S T : Holes m) : Function.Injective (project S T) := by
  intro c d h
  apply Subtype.ext
  funext i
  by_cases hi : i ∈ S.image idx
  · obtain ⟨s,hs,rfl⟩ := Finset.mem_image.mp hi
    exact Bool.xor_right_inj.mp
      (congrFun (congrArg Subtype.val (congrArg Prod.fst h)) ⟨s,hs⟩)
  · exact congrFun (congrArg Prod.snd h) ⟨i,Finset.mem_compl.mpr hi⟩

private theorem complementary {a b c d : Bool} (hab : a ≠ b) (hcd : c ≠ d) :
    (a ^^ c) = (b ^^ d) := by
  cases a <;> cases b <;> cases c <;> cases d <;> simp_all

/-- A collision-free assignment uniquely determines the coin on every pair it meets. -/
private theorem factors {S T : Holes m} (he : S.card = T.card)
    (f : S → Bool) (hf : succSet S f = T) :
    Function.FactorsThrough (fun i : S => side i.val ^^ f i) (fun i : S => idx i.val) := by
  have hcard : (succSet S f).card = (Finset.univ : Finset S).card := by rw [hf, ← he]; simp
  have inj : Function.Injective (fun i : S => go (2*m) i.val (f i)) := by
    intro i j hij
    exact Finset.card_image_iff.mp hcard (Finset.mem_univ i) (Finset.mem_univ j) hij
  intro i j hij
  by_cases e : i = j
  · rw [e]
  apply complementary
  · exact fun h => e (Subtype.ext (input_eq hij h))
  · intro h
    apply e
    apply inj
    dsimp only at hij ⊢
    rw [go_eq_out,go_eq_out,hij,h]

private theorem project_surj (S T : Holes m) (he : S.card = T.card) :
    Function.Surjective (project S T) := by
  rintro ⟨⟨f,hf⟩,d⟩
  let e : Fin m → Bool := fun j => if h : j ∈ free S then d ⟨j,h⟩ else false
  let c := Function.extend (fun i : S => idx i.val) (fun i : S => side i.val ^^ f i) e
  have hc (i : S) : c (idx i.val) = (side i.val ^^ f i) :=
    (factors he f hf).extend_apply e i
  have hbits : (fun i : S => bit c i.val) = f := by
    funext i
    simp [bit, hc]
  have hperm : S.image (perm c) = T := by rw [← perm_restrict,hbits,hf]
  refine ⟨⟨c,hperm⟩,Prod.ext (Subtype.ext hbits) ?_⟩
  funext j
  have hj : ¬∃ i : S, idx i.val = j.val := by
    rintro ⟨i,h⟩
    exact Finset.mem_compl.mp j.property (Finset.mem_image.mpr ⟨i.val,i.property,h⟩)
  change c j.val = d j
  unfold c
  rw [Function.extend_apply' _ _ _ hj]
  simp [e, j.property]

def coinCount (S T : Holes m) :=
  (Finset.univ.filter (fun c : Fin m → Bool => S.image (perm c) = T)).card

theorem coinCount_eq (S T : Holes m) (he : S.card = T.card) :
    coinCount S T = ways S T * 2^(free S).card := by
  have h := Fintype.card_congr (Equiv.ofBijective _ ⟨project_inj S T,project_surj S T he⟩)
  rw [Fintype.card_prod, Fintype.card_fun, Fintype.card_bool, Fintype.card_coe] at h
  unfold Coins Covers at h
  rw [Fintype.card_subtype,Fintype.card_subtype] at h
  exact h

theorem coinCount_compl (S T : Holes m) : coinCount Sᶜ Tᶜ = coinCount S T := by
  simp [coinCount,perm_compl]

private def left (S : Holes m) := Finset.univ.filter (fun i : Fin m => lo i ∈ S)
private def right (S : Holes m) := Finset.univ.filter (fun i : Fin m => hi i ∈ S)

private theorem split_pairs (S : Holes m) : S = (left S).image lo ∪ (right S).image hi := by
  ext s
  simp only [Finset.mem_union,Finset.mem_image, left, right, Finset.mem_filter,
    Finset.mem_univ, true_and]
  constructor
  · intro hs
    rcases lo_or_hi s with h|h
    · exact Or.inl ⟨idx s, h ▸ hs, h.symm⟩
    · exact Or.inr ⟨idx s, h ▸ hs, h.symm⟩
  · rintro (⟨i,hi',rfl⟩|⟨i,hi',rfl⟩) <;> exact hi'

private theorem split_card (S : Holes m) : S.card = (left S).card + (right S).card := by
  have hd : Disjoint ((left S).image lo) ((right S).image hi) := by
    apply Finset.disjoint_left.mpr
    intro s hs ht
    obtain ⟨i,_,rfl⟩ := Finset.mem_image.mp hs
    obtain ⟨j,_,h⟩ := Finset.mem_image.mp ht
    have := congrArg side h
    simp at this
  calc
    S.card = ((left S).image lo ∪ (right S).image hi).card := congrArg _ (split_pairs S)
    _ = _ := by rw [Finset.card_union_of_disjoint hd,
      Finset.card_image_of_injective _ lo_inj,Finset.card_image_of_injective _ hi_inj]

private theorem pairs_image (S : Holes m) : S.image idx = left S ∪ right S := by
  calc
    S.image idx = ((left S).image lo ∪ (right S).image hi).image idx :=
      congrArg _ (split_pairs S)
    _ = _ := by simp [Finset.image_union,Finset.image_image, Function.comp_def]

theorem free_card (S : Holes m) : S.card + (free S).card = m + (free Sᶜ).card := by
  have h : free Sᶜ = left S ∩ right S := by
    ext i
    simp [free,pairs_image,left,right]
  have he := Finset.card_compl_add_card (S.image idx)
  rw [Fintype.card_fin, ← show free S = (S.image idx)ᶜ from rfl,
    pairs_image] at he
  rw [h,split_card S, ← Finset.card_union_add_card_inter]
  omega

theorem ways_compl (S T : Holes m) (he : S.card = T.card) :
    ways Sᶜ Tᶜ * 2^S.card = ways S T * 2^m := by
  have he' : Sᶜ.card = Tᶜ.card := by rw [Finset.card_compl,Finset.card_compl,he]
  apply Nat.mul_right_cancel (m := 2^(free S).card) (by positivity)
  calc
    ways Sᶜ Tᶜ * 2^S.card * 2^(free S).card = ways Sᶜ Tᶜ * 2^(m+(free Sᶜ).card) := by
      rw [Nat.mul_assoc, ← pow_add,free_card]
    _ = coinCount Sᶜ Tᶜ * 2^m := by
      rw [coinCount_eq _ _ he', Nat.add_comm, pow_add, Nat.mul_assoc]
    _ = ways S T * 2^m * 2^(free S).card := by
      rw [coinCount_compl,coinCount_eq _ _ he,Nat.mul_right_comm]

end Diag

/-- With the number of holes fixed, the normalized transition coefficient
equals the probability that independent fair bits send `H` onto `J`. -/
theorem diagonal {m : ℕ} (H J : Holes m) (he : H.card = J.card) :
    wt m H J = (ways H J : ℝ) / 2^H.card := by
  rw [wt,div_eq_div_iff (by positivity) (by positivity)]
  exact_mod_cast Diag.ways_compl H J he

end Periodic

#print axioms Periodic.diagonal
