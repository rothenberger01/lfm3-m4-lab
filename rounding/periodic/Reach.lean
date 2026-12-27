import Block
import Diagonal

namespace Periodic
namespace Reach

def code {q : ℕ} (hq : 0 < q) (n : ℕ) : Fin q := ⟨n%q,Nat.mod_lt _ hq⟩

theorem code_eq {q : ℕ} (hq : 0 < q) (x : Fin q) : code hq x.val = x :=
  Fin.ext (Nat.mod_eq_of_lt x.isLt)

theorem code_step {q : ℕ} (hq : 0 < q) (n : ℕ) (a : Bool) :
    code hq (2*n + a.toNat) = go q (code hq n) a := by
  apply Fin.ext
  change (2*n + a.toNat) % q = (2*(n % q) + a.toNat) % q
  rw [← Nat.mod_add_mod (2*(n%q)) q _,Nat.mul_mod_mod,Nat.mod_add_mod]

def lastBit (n : ℕ) : Bool := decide (n % 2 = 1)
theorem lastBit_eq (n : ℕ) : 2 * (n/2) + (lastBit n).toNat = n := by
  by_cases h : n % 2 = 1 <;> simp [lastBit,h] <;> omega

theorem back_from_zero {q : ℕ} (hq : 0 < q) (P : Fin q → Prop)
    (h0 : P (code hq 0)) (hp : ∀ x a, P (go q x a) → P x) (x : Fin q) : P x := by
  have push (k : ℕ) : ∀ i < 2^k, P (code hq (2^k*x.val + i)) → P x := by
    induction k with
    | zero =>
      intro i hi
      have : i = 0 := by simp at hi; exact hi
      subst i
      simp [code_eq]
    | succ k ih =>
      intro i hi he
      rw [Nat.pow_succ'] at hi he
      have e : 2*2^k*x.val + i = 2*(2^k*x.val + i/2) + (lastBit i).toNat := by
        rw [Nat.mul_add, ← Nat.mul_assoc, Nat.add_assoc,lastBit_eq]
      rw [e,code_step] at he
      exact ih (i/2) (by omega) (hp _ _ he)
  let a := 2^q*x.val
  apply push q (q - a%q) (lt_of_le_of_lt (Nat.sub_le _ _) Nat.lt_two_pow_self)
  have he : code hq (a + (q - a%q)) = code hq 0 := by
    apply Fin.ext
    change (a + (q - a%q)) % q = 0 % q
    rw [← Nat.mod_add_mod, Nat.add_sub_of_le (Nat.mod_lt a hq).le, Nat.mod_self, Nat.zero_mod]
  exact he.symm ▸ h0

/-- Every ordered pair can be driven to the origin, allowing collisions. -/
theorem back_from_origin {q : ℕ} (hq : 0 < q) (P : Fin q → Fin q → Prop)
    (h0 : P (code hq 0) (code hq 0))
    (hp : ∀ x y a b, P (go q x a) (go q y b) → P x y) :
    ∀ x y : Fin q, P x y := by
  apply back_from_zero hq (fun x => ∀ y, P x y)
  · apply back_from_zero hq (P (code hq 0)) h0
    intro y b hy
    apply hp _ _ false b
    rw [← code_step]
    exact hy
  · intro x a hx y
    exact hp _ _ a false (hx _)

theorem code_pos {q : ℕ} (hq : 0 < q) {n : ℕ} (hn : 0 < n) (hlt : n < q) :
    code hq 0 ≠ code hq n := by
  simp [code,Fin.ext_iff,Nat.mod_eq_of_lt hlt,ne_of_lt hn]

/-- Starting from 1, append the low bits of a positive residue in order.
No intermediate prefix drops to zero. -/
theorem from_one {q : ℕ} (hq : 0 < q) (P : Fin q → Prop)
    (hp : ∀ y b, code hq 0 ≠ y → code hq 0 ≠ go q y b → P (go q y b) → P y)
    (n : ℕ) (hn : 0 < n) (hlt : n < q) (hend : P (code hq n)) : P (code hq 1) := by
  induction n using Nat.strong_induction_on with
  | h n ih =>
    by_cases e : n = 1
    · exact e ▸ hend
    apply ih (n/2) (by omega) (by omega) (by omega)
    apply hp _ (lastBit n) (code_pos hq (by omega) (by omega))
    · rw [← code_step,lastBit_eq]
      exact code_pos hq hn hlt
    · rw [← code_step,lastBit_eq]
      exact hend

variable {m : ℕ}
local notation "V" => Fin (2*m)

theorem opposite (x y : V) (a : Bool) : go _ x a ≠ go _ y (!a) := by
  simp [Diag.go_eq_out]

/-- With the first coordinate fixed at zero, route the second one toward zero.
Just before its first collision, flip its last bit to arrive at 1. -/
theorem through_one (hq : 0 < 2*m) (P : V → Prop)
    (hp : ∀ y b, code hq 0 ≠ y → code hq 0 ≠ go _ y b → P (go _ y b) → P y)
    (h1 : P (code hq 1)) : ∀ y, code hq 0 ≠ y → P y := by
  apply back_from_zero hq (fun y => code hq 0 ≠ y → P y) (fun h => (h rfl).elim)
  intro y b hy hne
  by_cases he : code hq 0 = go _ y b
  · have he' : go _ y (!b) = code hq 1 := by
      have h0 : code hq 0 = go _ (code hq 0) false := (code_step hq 0 false)
      have h1' : code hq 1 = go _ (code hq 0) true := (code_step hq 0 true)
      rw [h0, Diag.go_eq_out, Diag.go_eq_out,Diag.out_eq_iff] at he
      rw [h1', Diag.go_eq_out, Diag.go_eq_out,Diag.out_eq_iff]
      exact ⟨he.1.symm,by rw [← he.2]; rfl⟩
    apply hp y (!b) hne
    · rw [he]
      exact opposite y y b
    · rw [he']
      exact h1
  exact hp y b hne he (hy he)

/-- Prove a property on all distinct pairs by propagating it backwards from
a single positive destination paired with zero. -/
theorem back_from_distinct (hq : 0 < 2*m) (P : V → V → Prop)
    (hp : ∀ x y a b, x ≠ y → go _ x a ≠ go _ y b →
      P (go _ x a) (go _ y b) → P x y)
    (n : ℕ) (hn : 0 < n) (hlt : n < 2*m) (hend : P (code hq 0) (code hq n)) :
    ∀ x y, x ≠ y → P x y := by
  apply back_from_zero hq (fun x => ∀ y, x ≠ y → P x y)
  · have hp' : ∀ y b, code hq 0 ≠ y → code hq 0 ≠ go _ y b →
        P (code hq 0) (go _ y b) → P (code hq 0) y := by
      intro y b
      have h := hp (code hq 0) y false b
      rw [← code_step] at h
      exact h
    exact through_one hq _ hp' (from_one hq _ hp' n hn hlt hend)
  · intro x a hx y hne
    exact hp _ _ a (!a) hne (opposite x y a) (hx _ (opposite x y a))

def pair {x y : V} (h : x ≠ y) : State m := ⟨{x,y},(Finset.card_pair h).ge⟩

theorem pair_pos {ρ : ℝ} (hr : 0 < ρ) {x y : V} (h : x ≠ y) (a b : Bool)
    (h' : go _ x a ≠ go _ y b) : 0 < scaled m ρ (pair h) (pair h') := by
  let f : ({x,y} : Holes m) → Bool := fun i => if i.val = x then a else b
  have hf : succSet {x,y} f = {go _ x a, go _ y b} := by
    ext z
    simp only [succSet,Finset.mem_image, Finset.mem_univ,true_and,Finset.mem_insert,
      Finset.mem_singleton]
    constructor
    · rintro ⟨⟨i,hi⟩,rfl⟩
      rcases Finset.mem_insert.mp hi with rfl|hi'
      · exact Or.inl (by simp [f])
      · obtain rfl := Finset.mem_singleton.mp hi'
        exact Or.inr (by simp [f,h.symm])
    · rintro (rfl|rfl)
      · exact ⟨⟨x,by simp⟩,by simp [f]⟩
      · exact ⟨⟨y,by simp⟩,by simp [f,h.symm]⟩
  apply div_pos _ hr
  change 0 < wt m {x,y} {go _ x a, go _ y b}
  rw [diagonal _ _ ((Finset.card_pair h).trans (Finset.card_pair h').symm)]
  refine div_pos (Nat.cast_pos.mpr (Finset.card_pos.mpr ?_)) (by positivity)
  exact ⟨f,Finset.mem_filter.mpr ⟨Finset.mem_univ _,hf⟩⟩

variable {ρ : ℝ}

private def hit (ρ : ℝ) (j : State m) (n : ℕ) (i : State m) : Prop :=
  0 < ((mat (scaled m ρ))^[n] (fun k => if k=j then 1 else 0)) i

private theorem hit_step (hr : 0 < ρ) {i j k : State m} (hij : 0 < scaled m ρ i j)
    {n : ℕ} (h : hit ρ k n j) : hit ρ k (n+1) i := by
  have hn (l : ℕ) (u : State m) :
      0 ≤ ((mat (scaled m ρ))^[l] (fun z => if z=k then 1 else 0)) u := by
    induction l generalizing u with
    | zero =>
      rw [Function.iterate_zero_apply]
      split <;> norm_num
    | succ l ih =>
      rw [Function.iterate_succ_apply',mat]
      exact Finset.sum_nonneg (fun v _ => mul_nonneg (scaled_nn hr u v) (ih v))
  rw [hit,Function.iterate_succ_apply',mat]
  exact Finset.sum_pos' (fun v _ => mul_nonneg (scaled_nn hr i v) (hn n v))
    ⟨j,Finset.mem_univ _,mul_pos hij h⟩

private theorem self_hits (hr : 0 < ρ) {j : State m} (hj : 0 < scaled m ρ j j) :
    ∀ n, hit ρ j n j := by
  intro n
  induction n with
  | zero => simp [hit]
  | succ n ih => exact hit_step hr hj ih

private theorem loop_top {q : ℕ} (hq : 0 < q) :
    go _ (code hq (q-1)) true = code hq (q-1) := by
  rw [← code_step]
  have e : 2*(q-1)+Bool.toNat true = (q-1)+q := by simp; omega
  rw [e,Fin.ext_iff]
  exact Nat.add_mod_right _ _

private theorem eventual_hit (hr : 0 < ρ) (hq : 0 < 2*m)
    (hne : code hq 0 ≠ code hq (2*m-1)) (i : State m) :
    ∃ k, ∀ n ≥ k, i.val.card = 2 → hit ρ (pair hne) n i := by
  by_cases he : i.val.card = 2
  · let P : V → V → Prop := fun x y =>
      ∀ h : x ≠ y, ∃ k, ∀ n ≥ k, hit ρ (pair hne) n (pair h)
    have hp : ∀ (x y : V) (a b : Bool), x ≠ y → go _ x a ≠ go _ y b →
        P (go _ x a) (go _ y b) → P x y := by
      intro x y a b _ h' h hxy
      obtain ⟨k,hk⟩ := h h'
      refine ⟨k+1,?_⟩
      rintro (_|n) hn
      · omega
      exact hit_step hr (pair_pos hr hxy a b h') (hk n (by omega))
    have hend : P (code hq 0) (code hq (2*m-1)) := by
      intro h
      have hp0 : go _ (code hq 0) false ≠ go _ (code hq (2*m - 1)) true := by
        rw [loop_top, ← code_step]
        exact hne
      have hloop := pair_pos hr h false true hp0
      have hh : pair hp0 = pair h := by
        apply Subtype.ext
        simp only [pair]
        rw [loop_top, ← code_step]
        rfl
      rw [hh] at hloop
      exact ⟨0, fun n _ => self_hits hr hloop n⟩
    obtain ⟨x,y,hxy,hset⟩ := Finset.card_eq_two.mp he
    obtain ⟨k,hk⟩ := back_from_distinct hq P hp (2*m-1) (by omega) (by omega) hend x y hxy hxy
    have hi : i = pair hxy := Subtype.ext hset
    exact ⟨k,fun n hn _ => hi.symm ▸ hk n hn⟩
  exact ⟨0, fun _ _ h => (he h).elim⟩

end Reach

open Reach in
/-- A single two-hole column is positive in every sufficiently large power,
uniformly over all two-hole rows. -/
theorem reach {m : ℕ} (hm : 2 ≤ m) {ρ : ℝ} (hr : 0 < ρ) :
    ∃ (i₀ : State m) (N₀ : ℕ), i₀.val.card = 2 ∧ ∀ N ≥ N₀, ∀ i : State m,
      i.val.card=2 → 0 < ((mat (scaled m ρ))^[N] (fun j => if j=i₀ then 1 else 0)) i := by
  have hq : 0 < 2*m := by omega
  have hne := code_pos hq (n := 2*m-1) (by omega) (by omega)
  let k (i : State m) := (eventual_hit hr hq hne i).choose
  refine ⟨pair hne,Finset.univ.sup k,Finset.card_pair hne, ?_⟩
  intro N hN i hi
  exact (eventual_hit hr hq hne i).choose_spec N
    (le_trans (Finset.le_sup (f := k) (Finset.mem_univ i)) hN) hi

end Periodic

#print axioms Periodic.reach
