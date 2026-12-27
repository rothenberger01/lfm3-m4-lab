import Trans
namespace Periodic.Low
open Finset
variable {m : ℕ}
local notation "V" => Fin (2*m)
def twin (x : V) : V := ⟨if x.val < m then x.val + m else x.val - m, by
  have := x.isLt
  split <;> omega⟩

theorem twin_ne (x : V) : twin x ≠ x := by
  have := x.isLt
  intro he
  have h := congrArg Fin.val he
  simp only [twin] at h
  split at h <;> omega

theorem go_val (x : V) (a : Bool) :
    (go _ x a).val = 2*(if x.val < m then x.val else x.val-m)+a.toNat := by
  have := x.isLt
  simp only [go]
  cases a <;> simp only [Bool.toNat_false,Bool.toNat_true] <;> split
  all_goals first | rw [Nat.mod_eq_of_lt (by omega)] | rw [Nat.mod_eq_sub_mod (by omega),Nat.mod_eq_of_lt (by omega)]; omega

theorem go_eq (x y : V) (a b : Bool) :
    go _ y b = go _ x a ↔ b = a ∧ (y = x ∨ y = twin x) := by
  have := x.isLt
  have := y.isLt
  rw [Fin.ext_iff,go_val,go_val,Fin.ext_iff (a := y) (b := x),Fin.ext_iff (a := y) (b := twin x)]
  cases a <;> cases b <;> simp only [twin, Bool.toNat_false, Bool.toNat_true] <;>
    split_ifs <;> simp <;> omega

theorem go_twin (x : V) (a : Bool) : go _ (twin x) a = go _ x a :=
  (go_eq x _ a a).mpr ⟨rfl,Or.inr rfl⟩

theorem fiber (y : V) :
    (univ.filter (fun p : V × Bool => go _ p.1 p.2 = y)).card = 2 := by
  have := y.isLt
  let x : V := ⟨y.val/2,by omega⟩
  let a := decide (y.val%2=1)
  have h : go _ x a = y := by
    rw [Fin.ext_iff,go_val, if_pos (show x.val < m by dsimp [x]; omega)]
    dsimp [x,a]
    by_cases h : y.val%2=1 <;> simp [h] <;> omega
  have he : univ.filter (fun p : V × Bool => go _ p.1 p.2 = y) =
      {(x,a),(twin x,a)} := by
    ext ⟨s,b⟩
    simp only [mem_filter,mem_univ,true_and,← h,go_eq,mem_insert,mem_singleton,
      Prod.mk.injEq]
    tauto
  rw [he,card_pair (by intro e; exact twin_ne x (congrArg Prod.fst e.symm))]

def del (s : V) : Holes m := {s}ᶜ
def full (m : ℕ) : Holes m := univ

theorem mem_del {s x : V} : x ∈ del s ↔ x ≠ s := by simp [del]

def extRow (s : V) (f : del s → Bool) : full m → Bool :=
  fun x => if h : x.val ∈ del s then f ⟨x,h⟩ else f ⟨twin s,mem_del.mpr (twin_ne s)⟩

def rest (s : V) (p : full m → Bool) : del s → Bool :=
  fun x => p ⟨x.val,mem_univ _⟩

theorem ext_image (s : V) (f : del s → Bool) :
    succSet (full m) (extRow s f) = succSet (del s) f := by
  ext j
  simp only [succSet,mem_image,mem_univ,true_and]
  constructor
  · rintro ⟨x,rfl⟩
    by_cases h : x.val ∈ del s
    · exact ⟨⟨x.val,h⟩,by simp [extRow,h]⟩
    · have hx : x.val = s := not_not.mp (mt mem_del.mpr h)
      exact ⟨⟨twin s,mem_del.mpr (twin_ne s)⟩,by simp [extRow,hx,go_twin,mem_del]⟩
  · rintro ⟨x,rfl⟩
    exact ⟨⟨x.val,mem_univ _⟩,by simp [extRow,x.property]⟩

end Periodic.Low
