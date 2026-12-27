import Asymptotic
import Ratio

/-!
# The meeting time of two independent walks

The starting vertices are inspected at time zero. Independent fair bits
then choose the next vertex of each walk. The transition matrix below
kills a path at the beginning of a step, so its (n+1)-st power counts
survival through time n. Dividing by the leading rate gives a matrix
fixing the explicit circular potential.
-/
namespace Periodic
open Finset Filter
noncomputable section

/-- Probability that the two walks stay different at times 0,...,n. -/
def survival {q : ℕ} : ℕ → Fin q → Fin q → ℝ
  | 0, x, y => if x = y then 0 else 1
  | n+1, x, y => if x = y then 0 else
      (∑ a : Bool, ∑ b : Bool, survival n (go q x a) (go q y b)) / 4

namespace Survival
variable {m : ℕ} {z : ℝ}
local notation "V" => Fin (2*m)
local notation "P" => (V × V)

private def K (m : ℕ) (z : ℝ) (i j : Fin (2*m) × Fin (2*m)) : ℝ :=
  if i.1 = i.2 then 0 else
    ∑ a : Bool, ∑ b : Bool, if (go _ i.1 a, go _ i.2 b) = j then z/4 else 0

private theorem K_nn (hz : 0 < z) (i j : P) : 0 ≤ K m z i j := by
  unfold K
  split
  · exact le_rfl
  exact sum_nonneg fun _ _ => sum_nonneg fun _ _ => by split <;> positivity

private theorem K_mat (z : ℝ) (f : P → ℝ) (x y : V) :
    mat (K m z) f (x,y) = if x = y then 0 else
       (z/4) * ∑ a : Bool, ∑ b : Bool, f (go _ x a, go _ y b) := by
  by_cases h : x = y
  · simp [mat,K,h]
  simp only [mat,K,if_neg h,sum_mul,ite_mul,zero_mul]
  rw [sum_comm,mul_sum]
  apply sum_congr rfl
  intro a _
  rw [sum_comm,mul_sum]
  apply sum_congr rfl
  intro b _
  exact Fintype.sum_ite_eq _ (fun j => z/4 * f j)

private theorem K_orbit (z : ℝ) (n : ℕ) (x y : V) :
    orbit (K m z) (n+1) (x,y) = z^(n+1) * survival n x y := by
  induction n generalizing x y with
  | zero =>
    rw [orbit,K_mat,survival]
    by_cases h : x = y <;> simp [h,orbit]; ring
  | succ n ih =>
    rw [orbit,K_mat,survival]
    by_cases h : x = y
    · simp [h]
    simp only [if_neg h,ih,← mul_sum]
    ring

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

private def v (z : ℝ) (p : P) := cost z p.1 p.2
private theorem K_fix (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2) (hf : Pair.F (2*m) z = 1) :
    mat (K m z) (v z) = v z := by
  funext p
  obtain ⟨x,y⟩ := p
  rw [K_mat]
  by_cases h : x = y
  · simp [h,v,cost_self hm]
  simp only [if_neg h,Fintype.sum_bool,v]
  have e := cost_step hm hz hf h
  have hz0 : 0 < z := by linarith [hz.1]
  rw [show cost z (go _ x true) (go _ y true) + cost z (go _ x true) (go _ y false) +
      (cost z (go _ x false) (go _ y true) + cost z (go _ x false) (go _ y false))
      = 4*((1/z)*cost z x y) by linarith]
  field_simp
  ring

private def hit (z : ℝ) (j : P) (n : ℕ) (i : P) : Prop :=
  0 < ((mat (K m z))^[n] (fun k => if k = j then 1 else 0)) i

private theorem hit_step (hz : 0 < z) {x y : V} (hxy : x ≠ y)
    (a b : Bool) {j : P} {n : ℕ}
    (h : hit z j n (go _ x a,go _ y b)) : hit z j (n+1) (x,y) := by
  have hn (l : ℕ) (i : P) :
      0 ≤ ((mat (K m z))^[l] (fun k => if k = j then 1 else 0)) i := by
    induction l generalizing i with
    | zero =>
      rw [Function.iterate_zero_apply]
      split <;> norm_num
    | succ l ih =>
      rw [Function.iterate_succ_apply',mat]
      exact sum_nonneg (fun k _ => mul_nonneg (K_nn hz i k) (ih k))
  rw [hit,Function.iterate_succ_apply',K_mat,if_neg hxy]
  apply mul_pos (by positivity)
  exact sum_pos' (fun _ _ => sum_nonneg (fun _ _ => hn _ _))
    ⟨a,mem_univ _,sum_pos' (fun _ _ => hn _ _) ⟨b,mem_univ _,h⟩⟩

open Reach in
private theorem access (hm : 2 ≤ m) (hz : 0 < z) :
    ∃ (j : P) (N : ℕ), j.1 ≠ j.2 ∧ 0 < N ∧ ∀ i : P, i.1 ≠ i.2 → hit z j N i := by
  have hq : 0 < 2*m := by omega
  let s := code hq 0
  let t := code hq (2*m-1)
  have hst : s ≠ t := code_pos hq (by omega) (by omega)
  have hs : go _ s false = s := (code_step hq 0 false).symm
  have ht : go _ t true = t := by
    unfold t
    rw [← code_step]
    have e : 2*(2*m-1)+Bool.toNat true = (2*m-1)+2*m := by simp; omega
    rw [e,Fin.ext_iff]
    exact Nat.add_mod_right _ _
  let j := (s,t)
  have loop (n : ℕ) : hit z j n (s,t) := by
    induction n with
    | zero => simp [hit,j]
    | succ n ih =>
      apply hit_step hz hst false true
      rw [hs,ht]
      exact ih
  let A := fun x y : V => ∃ k : ℕ, ∀ n ≥ k, hit z j n (x,y)
  have hp : ∀ x y : V, ∀ a b, x ≠ y → go _ x a ≠ go _ y b →
      A (go _ x a) (go _ y b) → A x y := by
    rintro x y a b hxy _ ⟨k,hk⟩
    refine ⟨k+1,?_⟩
    rintro (_|n) hn
    · omega
    exact hit_step hz hxy a b (hk n (by omega))
  have hall : ∀ i : P, ∃ k : ℕ, ∀ n ≥ k, i.1 ≠ i.2 → hit z j n i := by
    rintro ⟨x,y⟩
    by_cases h : x = y
    · exact ⟨0,fun _ _ h' => (h' h).elim⟩
    obtain ⟨k,hk⟩ := back_from_distinct hq A hp (2*m-1) (by omega) (by omega)
      ⟨0,fun n _ => loop n⟩ x y h
    exact ⟨k,fun n hn _ => hk n hn⟩
  let k (i : P) := (hall i).choose
  refine ⟨j,univ.sup k + 1,hst,by omega,?_⟩
  intro i
  exact (hall i).choose_spec _ ((le_sup (f := k) (mem_univ i)).trans (Nat.le_succ _))

private theorem scaled_survival (hm : 2 ≤ m) (hz : 1 < z) (hz' : z < 2)
    (hf : Pair.F (2*m) z = 1) :
    ∃ C r B : ℝ, 0 < C ∧ 0 < r ∧ r < 1 ∧ 0 ≤ B ∧
      ∀ n (x y : V), |z^(n+1) * survival n x y - C * cost z x y| ≤ B * r^(n+1) := by
  have hz0 : 0 < z := by linarith
  have hzI : z ∈ Set.Icc (1:ℝ) 2 := ⟨hz.le,hz'.le⟩
  obtain ⟨j,N,hj,hN,ha⟩ := access hm hz0
  have ha' (i : P) (hi : 0 < v z i) : hit z j N i := by
    apply ha i
    intro he
    simp [v,he,cost_self hm] at hi
  have hb (i : P) (hi : v z i = 0) :
      ((mat (K m z))^[N] (fun _ => 1)) i ≤ 1/2 := by
    obtain ⟨x,y⟩ := i
    have e : x = y := by
      by_contra h
      exact (cost_pos hm hzI h).ne' hi
    obtain ⟨n,rfl⟩ := Nat.exists_eq_succ_of_ne_zero hN.ne'
    rw [Function.iterate_succ_apply', K_mat,if_pos e]
    norm_num
  obtain ⟨C,r,B,hC,hr,hr',hB,h⟩ := mix (K m z) (v z) j N (K_nn hz0)
    (fun _ => cost_nn hm hzI _ _) (K_fix hm hzI hf) (cost_pos hm hzI hj) hN ha' hb
  refine ⟨C,r,B,hC,hr,hr',hB,?_⟩
  intro n x y
  rw [← K_orbit]
  exact h _ _

end Survival

variable {m : ℕ} {z : ℝ}
local notation "V" => Fin (2*m)

theorem survival_bounds {q : ℕ} (n : ℕ) (x y : Fin q) : survival n x y ∈ Set.Icc (0:ℝ) 1 := by
  induction n generalizing x y with
  | zero => by_cases h : x = y <;> simp [survival,h]
  | succ n ih =>
    rw [survival]
    split
    · simp
    constructor
    · exact div_nonneg (sum_nonneg fun _ _ => sum_nonneg fun _ _ => (ih _ _).1) (by norm_num)
    · apply (div_le_iff₀ (by norm_num : (0:ℝ) < 4)).mpr
      calc
        _ ≤ ∑ _a : Bool, ∑ _b : Bool, (1:ℝ) :=
          sum_le_sum fun _ _ => sum_le_sum fun _ _ => (ih _ _).2
        _ = _ := by norm_num

theorem survival_pos {x y : V} (h : x ≠ y) (n : ℕ) : 0 < survival n x y := by
  induction n generalizing x y with
  | zero => simp [survival,h]
  | succ n ih =>
    rw [survival,if_neg h]
    apply div_pos _ (by norm_num)
    exact sum_pos' (fun _ _ => sum_nonneg (fun _ _ => (survival_bounds _ _ _).1))
      ⟨false,mem_univ _,sum_pos' (fun _ _ => (survival_bounds _ _ _).1)
        ⟨true,mem_univ _,ih (Reach.opposite x y false)⟩⟩

open Survival in
/-- Uniform asymptotics of the probability of avoiding a meeting, with
a strictly positive leading coefficient for each distinct starting pair. -/
theorem survival_rate (hm : 2 ≤ m) (hz : 1 < z) (hz' : z < 2) (hf : Pair.F (2*m) z = 1) :
    ∃ (c : V → V → ℝ) (θ K : ℝ), 0 < θ ∧ θ < 1/z ∧ 0 ≤ K ∧
      (∀ x y, x ≠ y → 0 < c x y) ∧ ∀ n x y,
        |survival n x y - c x y * (1/z)^n| ≤ K * θ^n := by
  have hz0 : 0 < z := by linarith
  have hp : 0 < 1/z := one_div_pos.mpr hz0
  obtain ⟨C,r,B,hC,hr,hr',hB,h⟩ := scaled_survival hm hz hz' hf
  refine ⟨fun x y => (C * cost z x y) * (1/z),r * (1/z),B * (r * (1/z)),mul_pos hr hp,
    mul_lt_of_lt_one_left hp hr',mul_nonneg hB (mul_pos hr hp).le,?_,?_⟩
  · exact fun _ _ hxy => mul_pos (mul_pos hC (cost_pos hm ⟨hz.le,hz'.le⟩ hxy)) hp
  · intro n x y
    have e := mul_le_mul_of_nonneg_right (h n x y) (pow_pos hp (n+1)).le
    have hid : z^(n+1)*(1/z)^(n+1) = 1 := by
      rw [one_div,inv_pow,mul_inv_cancel₀ (pow_ne_zero _ hz0.ne')]
    dsimp only
    rw [mul_assoc (C * cost z x y),← pow_succ',mul_assoc B,← pow_succ' (r*(1/z)),
      mul_pow,← mul_assoc B]
    have hmul := abs_mul (z^(n+1) * survival n x y - C * cost z x y) ((1/z)^(n+1))
    rw [abs_of_pos (pow_pos hp (n+1))] at hmul
    rw [← hmul,sub_mul,mul_right_comm _ (survival n x y),hid,one_mul] at e
    exact e

/-- The decay rate from the counting law is exactly the limiting ratio of
survival probabilities for two independent walks, for every distinct start. -/
theorem survival_ratio (hm : 2 ≤ m) (hz : 1 < z) (hz' : z < 2) (hf : Pair.F (2*m) z = 1)
    {x y : V} (hxy : x ≠ y) :
    Tendsto (fun n => survival (n+1) x y / survival n x y) atTop (nhds (1/z)) := by
  obtain ⟨c,θ,K,ht,htr,hK,hc,h⟩ := survival_rate hm hz hz' hf
  exact geometric_ratio (v := fun n => survival n x y) ht htr (hc x y hxy) hK (fun n => h n x y)

#print axioms survival_rate
#print axioms survival_ratio
#print axioms survival_pos
end
end Periodic
