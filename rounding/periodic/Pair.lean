import Mathlib.Analysis.NormedSpace.FunctionSeries
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.GCongr

/-!
# The killed difference walk and an explicit root

For the operator of two independent paths modulo q, their difference moves
from d to 2d+b with b=-1,0,+1 of probabilities 1/4,1/2,1/4.  Distances
below are circular distances to the collision state 0.

The proof builds an eigenfunction directly by superposing truncated distance
profiles. It uses neither a spectral-radius axiom nor a numerical solver.
-/

namespace Periodic.Pair

def Δ (q : ℕ) (d : ℤ) : ℤ := min (d % q) ((q:ℤ) - d % q)

variable {q : ℕ}

theorem delta_bounds (hq : 4 ≤ q) (d : ℤ) :
    0 ≤ Δ q d ∧ 2 * Δ q d ≤ (q:ℤ) := by
  have := Int.emod_nonneg d (by omega : (q:ℤ) ≠ 0)
  have := Int.emod_lt_of_pos d (by omega : 0 < (q:ℤ))
  unfold Δ
  omega

theorem delta_neg (_hq : 4 ≤ q) (d : ℤ) : Δ q (-d) = Δ q d := by
  unfold Δ
  rw [Int.neg_emod, Int.natAbs_natCast]
  split
  · rename_i hd
    rw [Int.emod_eq_zero_of_dvd hd]
  · omega

theorem delta_mod (q : ℕ) (d : ℤ) : Δ q (d % q) = Δ q d := by
  simp only [Δ,Int.emod_emod]

theorem delta_small (_hq : 4 ≤ q) {d : ℤ} (h : 0 ≤ d) (hd : d ≤ (q:ℤ)) :
    Δ q d = min d ((q:ℤ)-d) := by
  by_cases he : d = (q:ℤ)
  · subst d
    simp [Δ]
  unfold Δ
  rw [Int.emod_eq_of_lt h (by omega : d < (q:ℤ))]

private theorem fold_delta {g : ℤ → ℤ} (d : ℤ)
    (per : ∀ x : ℤ, g (x+q) = g x)
    (symm : ∀ x : ℤ, g (-x) = g x)
    (rem : ∀ x : ℤ, g (x%q) = g x) :
    g (Δ q d) = g d := by
  unfold Δ
  rcases min_choice (d % q) ((q:ℤ)-d%q) with he|he
  · rw [he,rem]
  · rw [he,show (q:ℤ)-d%q = -(d%q)+q by omega,per,symm,rem]

private def both (q : ℕ) (x a r : ℤ) : ℤ :=
  min (Δ q (x-a)) r + min (Δ q (x+a)) r

private theorem both_fold (hq : 4 ≤ q) (x a r : ℤ) :
    both q (Δ q x) (Δ q a) r = both q x a r := by
  have hn (x y : ℤ) : Δ q (x-y) = Δ q (y-x) := by
    rw [← delta_neg hq, neg_sub]
  have flip (x y : ℤ) : both q x y r = both q y x r := by
    unfold both
    rw [hn x y, add_comm x y]
  have fold (x y : ℤ) : both q (Δ q x) y r = both q x y r := by
    apply fold_delta (g := fun u => both q u y r)
    · intro z
      dsimp [both,Δ]
      rw [show z+(q:ℤ)-y=z-y+q by omega, show z+(q:ℤ)+y=z+y+q by omega]
      simp only [Int.add_emod_right]
    · intro z
      dsimp [both]
      rw [show -z-y=-(z+y) by omega,show -z+y=-(z-y) by omega,delta_neg hq,delta_neg hq,add_comm]
    · intro z
      dsimp [both,Δ]
      simp only [sub_eq_add_neg,Int.emod_add_emod]
  rw [fold,flip,fold,flip]

private theorem double_fold (hq : 4 ≤ q) (a : ℤ) :
    Δ q (2*Δ q a) = Δ q (2*a) := by
  apply fold_delta (g := fun u => Δ q (2*u))
  · intro z
    dsimp [Δ]
    rw [show 2*(z+(q:ℤ))=2*z+q+q by omega]
    simp only [Int.add_emod_right]
  · intro z
    rw [mul_neg,delta_neg hq]
  · intro z
    dsimp [Δ]
    rw [Int.mul_emod 2 (z%q) q,Int.emod_emod,← Int.mul_emod]

private theorem circular_triangle (hq : 4 ≤ q) (x a : ℤ)
    (hx : 0 ≤ x ∧ 2*x ≤ q) (ha : 0 ≤ a ∧ 2*a ≤ q) :
    both q x a a + 2*min x a = min x (Δ q (2*a)) + 2*a := by
  unfold both
  rw [delta_small hq (d := x+a) (by omega) (by omega),
      delta_small hq (d := 2*a) (by omega) (by omega)]
  by_cases h : x < a
  · rw [← delta_neg hq (x-a), neg_sub,delta_small hq (d := a-x) (by omega) (by omega)]
    omega
  · rw [delta_small hq (d := x-a) (by omega) (by omega)]
    omega

theorem tent_step (hq : 4 ≤ q) (x a : ℤ) :
    min (Δ q (x-a)) (Δ q a) + min (Δ q (x+a)) (Δ q a) +
      2 * min (Δ q x) (Δ q a) = min (Δ q x) (Δ q (2*a)) + 2 * Δ q a := by
  have h := circular_triangle hq _ _ (delta_bounds hq x) (delta_bounds hq a)
  rw [both_fold hq,double_fold hq] at h
  exact h

private def coefficient (q j : ℕ) : ℝ := Δ q ((2:ℤ)^j)
private noncomputable def term (q j : ℕ) (z : ℝ) : ℝ := coefficient q j / 2 * (z/4)^j * z

/-- The power series with j-th summand Δ(2^j) z^(j+1)/(2·4^j). -/
noncomputable def F (q : ℕ) (z : ℝ) : ℝ := ∑' j : ℕ, term q j z

theorem F_formula (q : ℕ) (z : ℝ) :
    F q z = ∑' j : ℕ, (Δ q ((2:ℤ)^j) : ℝ) * z^(j+1) / (2*4^j) := by
  apply tsum_congr
  intro j
  rw [term,coefficient,div_pow, pow_succ]
  ring

private theorem coeff_le (hq : 4 ≤ q) (j : ℕ) :
    0 ≤ coefficient q j ∧ coefficient q j ≤ (q:ℝ) := by
  have ⟨ha,hb⟩ := delta_bounds hq ((2:ℤ)^j)
  unfold coefficient
  have hc : Δ q ((2:ℤ)^j) ≤ (q:ℤ) := by omega
  exact ⟨by exact_mod_cast ha, by exact_mod_cast hc⟩

private theorem coeff_zero (hq : 4 ≤ q) : coefficient q 0 = 1 := by
  unfold coefficient
  rw [pow_zero,delta_small hq (by omega) (by omega),min_eq_left (by omega),Int.cast_one]

private theorem summable_half (q : ℕ) :
    Summable (fun j : ℕ => (q:ℝ)*(1/2:ℝ)^j) :=
  (summable_geometric_of_lt_one (by norm_num : (0:ℝ) ≤ 1/2) (by norm_num)).mul_left _

private theorem term_bound (hq : 4 ≤ q) {z : ℝ} (hz : z ∈ Set.Icc (1:ℝ) 2) (j : ℕ) :
    0 ≤ term q j z ∧ term q j z ≤ (q:ℝ)*(1/2:ℝ)^j := by
  have ⟨zc,zd⟩ := hz
  have zn : 0 ≤ z := by linarith
  have ⟨ha,hb⟩ := coeff_le hq j
  unfold term
  refine ⟨by positivity, ?_⟩
  calc
    _ ≤ (q:ℝ)/2*(1/2:ℝ)^j * 2 := by
      have hsmall : z/4 ≤ (1/2:ℝ) := by linarith
      have hp := pow_le_pow_left₀ (by positivity : 0 ≤ z/4) hsmall j
      gcongr
    _ = _ := by ring

private theorem term_sum (hq : 4 ≤ q) {z : ℝ} (hz : z ∈ Set.Icc (1:ℝ) 2) :
    Summable (fun j : ℕ => term q j z) :=
  (summable_half q).of_nonneg_of_le
    (fun j => (term_bound hq hz j).1) (fun j => (term_bound hq hz j).2)

/-- Convergence of the explicit series, including both endpoints. -/
theorem F_hasSum (hq : 4 ≤ q) {z : ℝ} (hz : z ∈ Set.Icc (1:ℝ) 2) :
    HasSum (fun j : ℕ => (Δ q ((2:ℤ)^j) : ℝ) * z^(j+1) / (2*4^j)) (F q z) := by
  have e : (fun j : ℕ => (Δ q ((2:ℤ)^j) : ℝ) * z^(j+1) / (2*4^j)) = (fun j => term q j z) := by
    funext j
    rw [term,coefficient,div_pow,pow_succ]
    ring
  rw [e]
  exact (term_sum hq hz).hasSum

theorem continuous_F (hq : 4 ≤ q) :
    ContinuousOn (F q) (Set.Icc (1:ℝ) 2) := by
  apply continuousOn_tsum (f := term q) _ (summable_half q)
  · intro j z hz
    rw [Real.norm_eq_abs,abs_of_nonneg (term_bound hq hz j).1]
    exact (term_bound hq hz j).2
  · intro j
    unfold term
    exact (continuous_const.mul ((continuous_id.div_const 4).pow j) |>.mul continuous_id).continuousOn

theorem strict_F (hq : 4 ≤ q) :
    StrictMonoOn (F q) (Set.Icc (1:ℝ) 2) := by
  intro x hx y hy hxy
  have xn : 0 ≤ x := le_trans zero_le_one hx.1
  refine Summable.tsum_lt_tsum (i := 0) ?_ ?_ (term_sum hq hx) (term_sum hq hy)
  · intro j
    have yn : 0 ≤ y := xn.trans hxy.le
    have ha := (coeff_le hq j).1
    dsimp [term]
    gcongr
  · simp only [term,coeff_zero hq,pow_zero,mul_one]
    linarith

private theorem F_one (hq : 4 ≤ q) : F q 1 < 1 := by
  have H : Summable (fun j : ℕ => (1/2:ℝ) * (1/2:ℝ)^j) :=
    (summable_geometric_of_lt_one (by norm_num : (0:ℝ) ≤ 1/2) (by norm_num)).mul_left _
  have hmul (j : ℕ) : (1/2:ℝ)*(1/2)^j = (2:ℝ)^j/2*(1/4)^j*1 := by
    rw [div_mul_eq_mul_div ((2:ℝ)^j),← mul_pow,show (2:ℝ) * (1/4) = 1/2 by norm_num]
    ring
  calc
    F q 1 < ∑' j : ℕ, (1/2:ℝ)*(1/2)^j := by
      refine Summable.tsum_lt_tsum (i := q) ?_ ?_ (term_sum hq ⟨le_rfl,by norm_num⟩) H
      · intro j
        change term q j 1 ≤ (1/2:ℝ)*(1/2)^j
        rw [hmul,term]
        have hp : ((2:ℤ)^j) % q ≤ (2:ℤ)^j :=
          by
            have hm : 0 ≤ (2:ℤ)^j := by positivity
            by_cases hh : (2:ℤ)^j < (q:ℤ)
            · rw [Int.emod_eq_of_lt hm hh]
            · exact (Int.emod_lt_of_pos _ (show 0 < (q:ℤ) by omega)).le.trans (le_of_not_gt hh)
        have hle : coefficient q j ≤ (2:ℝ)^j := by
          unfold coefficient
          exact_mod_cast (min_le_left _ _).trans hp
        gcongr
      · change term q q 1 < (1/2:ℝ)*(1/2)^q
        rw [hmul,term]
        have hlt : coefficient q q < (2:ℝ)^q :=
          lt_of_le_of_lt (coeff_le hq q).2 (by exact_mod_cast Nat.lt_two_pow_self)
        gcongr
    _ = 1 := by
      rw [Summable.tsum_mul_left _ (summable_geometric_of_lt_one (by norm_num : (0:ℝ) ≤ 1/2) (by norm_num)),
        tsum_geometric_of_lt_one (by norm_num : (0:ℝ) ≤ 1/2) (by norm_num)]
      norm_num

private theorem F_two (hq : 4 ≤ q) : 1 < F q 2 := by
  have ht : (2:ℝ) ∈ Set.Icc (1:ℝ) 2 := ⟨by norm_num, le_rfl⟩
  have hs := term_sum hq ht
  have h1 : coefficient q 1 = 2 := by
    unfold coefficient
    rw [pow_one,delta_small hq (by omega) (by omega),min_eq_left (by omega)]
    norm_num
  have hshift : Summable (fun j : ℕ => term q (j+1) 2) :=
    (summable_nat_add_iff 1).2 hs
  have hpos : 0 < ∑' j : ℕ, term q (j+1) 2 := by
    refine hshift.tsum_pos (fun j => (term_bound hq ht (j+1)).1) 0 ?_
    norm_num [term,h1]
  unfold F
  rw [hs.tsum_eq_zero_add,term,coeff_zero hq]
  linarith

theorem unique_root (hq : 4 ≤ q) :
    ∃ z : ℝ, 1 < z ∧ z < 2 ∧ F q z = 1 ∧
      ∀ y : ℝ, 1 < y → y < 2 → F q y = 1 → y = z := by
  obtain ⟨z, hz, hzF⟩ := intermediate_value_Ioo (by norm_num : (1:ℝ) ≤ 2)
    (continuous_F hq) (show (1:ℝ) ∈ Set.Ioo (F q 1) (F q 2) from ⟨F_one hq, F_two hq⟩)
  exact ⟨z,hz.1,hz.2,hzF,fun y hy1 hy2 hyF =>
    (strict_F hq).injOn (Set.Ioo_subset_Icc_self ⟨hy1,hy2⟩) (Set.Ioo_subset_Icc_self hz)
      (hyF.trans hzF.symm)⟩

/-- Capped circular distance, at the scale of a word of length j. -/
private def h (q : ℕ) (d : ℤ) (j : ℕ) : ℤ :=
  min (Δ q (2^j * d)) (Δ q (2^j))

private noncomputable def wt (q : ℕ) (z : ℝ) (d : ℤ) (j : ℕ) : ℝ :=
  (h q d j : ℝ) * (z/4)^j

/-- The unnormalised positive eigenfunction of the difference walk killed at zero. -/
noncomputable def potential (q : ℕ) (z : ℝ) (d : ℤ) : ℝ := ∑' j, wt q z d j

private theorem wt_bound (hq : 4 ≤ q) {z : ℝ} (hz : z ∈ Set.Icc (1:ℝ) 2) (d : ℤ) (j : ℕ) :
    0 ≤ wt q z d j ∧ wt q z d j ≤ (q:ℝ)*(1/2:ℝ)^j := by
  have ha := delta_bounds hq ((2:ℤ)^j*d)
  have hb := delta_bounds hq ((2:ℤ)^j)
  have hnat : 0 ≤ h q d j ∧ h q d j ≤ (q:ℤ) := by
    unfold h
    omega
  have hlow : 0 ≤ (h q d j : ℝ) := by exact_mod_cast hnat.1
  have hhigh : (h q d j : ℝ) ≤ (q:ℝ) := by exact_mod_cast hnat.2
  have zn : 0 ≤ z := le_trans zero_le_one hz.1
  have hz' : z/4 ≤ (1/2:ℝ) := by linarith [hz.2]
  have hp := pow_le_pow_left₀ (by positivity : 0 ≤ z/4) hz' j
  unfold wt
  exact ⟨by positivity, by gcongr⟩

private theorem wt_sum (hq : 4 ≤ q) {z : ℝ} (hz : z ∈ Set.Icc (1:ℝ) 2) (d : ℤ) :
    Summable (wt q z d) :=
  (summable_half q).of_nonneg_of_le
    (fun j => (wt_bound hq hz d j).1) (fun j => (wt_bound hq hz d j).2)

theorem potential_zero (hq : 4 ≤ q) (z : ℝ) : potential q z 0 = 0 := by
  have ht (j : ℕ) : wt q z 0 j = 0 := by
    have hd : Δ q 0 = 0 := by simp [Δ]
    simp only [wt,h,mul_zero,hd,min_eq_left (delta_bounds hq ((2:ℤ)^j)).1,Int.cast_zero,zero_mul]
  simp only [potential,ht,tsum_zero]

theorem potential_mod (q : ℕ) (z : ℝ) (d : ℤ) :
    potential q z (d%q) = potential q z d := by
  apply tsum_congr
  intro j
  have hmod : Δ q (2 ^ j * (d%q)) = Δ q (2 ^ j * d) := by
    unfold Δ
    rw [Int.mul_emod ((2:ℤ)^j) (d%q) q,Int.emod_emod,← Int.mul_emod]
  simp only [wt,h,hmod]

theorem potential_neg (hq : 4 ≤ q) (z : ℝ) (d : ℤ) :
    potential q z (-d) = potential q z d := by
  apply tsum_congr
  intro j
  simp only [wt,h,mul_neg,delta_neg hq]

private theorem wt_first (hq : 4 ≤ q) (z : ℝ) {d : ℤ} (hd : d % (q:ℤ) ≠ 0) :
    wt q z d 0 = 1 := by
  have hd0 := Int.emod_nonneg d (show (q:ℤ) ≠ 0 by omega)
  have hd1 := Int.emod_lt_of_pos d (show 0 < (q:ℤ) by omega)
  have he : h q d 0 = 1 := by
    simp only [h,pow_zero,one_mul]
    rw [delta_small hq (d := 1) (by omega) (by omega)]
    unfold Δ
    omega
  simp only [wt,he,pow_zero,mul_one,Int.cast_one]

theorem potential_pos (hq : 4 ≤ q) {z : ℝ} (hz : z ∈ Set.Icc (1:ℝ) 2)
    (d : ℤ) (hd : d % (q:ℤ) ≠ 0) : 0 < potential q z d := by
  exact (wt_sum hq hz d).tsum_pos (fun j => (wt_bound hq hz d j).1) 0
    (by rw [wt_first hq _ hd]; norm_num)

private theorem h_step (hq : 4 ≤ q) (d : ℤ) (j : ℕ) :
    h q (2*d-1) j + h q (2*d+1) j + 2*h q (2*d) j =
      h q d (j+1) + 2*Δ q (2^j) := by
  unfold h
  have H := tent_step hq ((2:ℤ)^j * (2*d)) ((2:ℤ)^j)
  rw [mul_sub,mul_one,mul_add,mul_one,pow_succ',
    show (2:ℤ) * 2^j * d = 2^j * (2*d) by ring]
  exact H

/-- The normalised circular distance profile at scale j. -/
noncomputable def g (q j : ℕ) (d : ℤ) : ℝ :=
  (min (Δ q (2^j*d)) (Δ q (2^j)) : ℤ) / (4:ℝ)^j

theorem g_step (hq : 4 ≤ q) (j : ℕ) (d : ℤ) :
    (g q j (2*d-1) + 2*g q j (2*d) + g q j (2*d+1)) / 4 =
      g q (j+1) d + (Δ q (2^j):ℝ) / (2*4^j) := by
  have e := congrArg (fun n : ℤ => (n:ℝ)) (h_step hq d j)
  simp only [Int.cast_add,Int.cast_mul,Int.cast_ofNat] at e
  unfold g
  unfold h at e
  rw [pow_succ (4:ℝ)]
  rw [← mul_div_assoc,← add_div,← add_div,add_right_comm, e]
  ring

theorem potential_hasSum (hq : 4 ≤ q) {z : ℝ} (hz : z ∈ Set.Icc (1:ℝ) 2) (d : ℤ) :
    HasSum (fun j : ℕ => g q j d * z^j) (potential q z d) := by
  have e : (fun j : ℕ => g q j d * z^j) = wt q z d := by
    funext j
    rw [g,wt,h,div_pow]
    ring
  rw [e]
  exact (wt_sum hq hz d).hasSum

private theorem wt_step (hq : 4 ≤ q) (z : ℝ) (d : ℤ) (j : ℕ) :
    z * (wt q z (2*d-1) j + wt q z (2*d+1) j + 2*wt q z (2*d) j) =
      4 * (wt q z d (j+1) + term q j z) := by
  have e := congrArg (fun n : ℤ => (n:ℝ)) (h_step hq d j)
  simp only [Int.cast_add,Int.cast_mul,Int.cast_ofNat] at e
  unfold wt term coefficient
  rw [pow_succ]
  rw [← add_mul,← mul_assoc 2 (↑(h q (2*d) j):ℝ),← add_mul,e]
  ring

theorem potential_eq (hq : 4 ≤ q) {z : ℝ} (hz : z ∈ Set.Icc (1:ℝ) 2)
    (hf : F q z = 1) (d : ℤ) (hd : d % (q:ℤ) ≠ 0) :
    (potential q z (2*d-1) + 2*potential q z (2*d) + potential q z (2*d+1)) / 4 =
       (1/z)*potential q z d := by
  have h0 := wt_sum hq hz d
  have h1 := wt_sum hq hz (2*d-1)
  have h2 := wt_sum hq hz (2*d+1)
  have h3 := wt_sum hq hz (2*d)
  have hs : Summable (fun j : ℕ => wt q z d (j+1)) := (summable_nat_add_iff 1).2 h0
  have ht := term_sum hq hz
  have heq := tsum_congr (wt_step hq z d)
  rw [Summable.tsum_mul_left z ((h1.add h2).add (h3.mul_left 2)),
    (h1.add h2).tsum_add (h3.mul_left 2), h1.tsum_add h2,
    h3.tsum_mul_left, Summable.tsum_mul_left 4 (hs.add ht),
    hs.tsum_add ht, show (∑' j : ℕ, term q j z) = 1 from hf,
    add_comm _ (1:ℝ),← wt_first hq z hd, ← h0.tsum_eq_zero_add] at heq
  have hz0 : z ≠ 0 := ne_of_gt (lt_of_lt_of_le zero_lt_one hz.1)
  unfold potential
  field_simp
  linarith

/-- Existence and uniqueness of the root and the corresponding positive eigenfunction. -/
theorem eigen (hq : 4 ≤ q) :
    ∃ (z : ℝ) (v : ℤ → ℝ), 1 < z ∧ z < 2 ∧ F q z = 1 ∧
      (∀ y : ℝ, 1 < y → y < 2 → F q y = 1 → y = z) ∧
      v 0 = 0 ∧ (∀ d, v (d % (q:ℤ)) = v d) ∧ (∀ d, v (-d) = v d) ∧
      (∀ d : ℤ, d % (q:ℤ) ≠ 0 → 0 < v d) ∧
      ∀ d : ℤ, d % (q:ℤ) ≠ 0 →
        (v (2*d-1)+2*v (2*d)+v (2*d+1))/4 = (1/z)*v d := by
  obtain ⟨z,h1,h2,hf,hu⟩ := unique_root hq
  have hz : z ∈ Set.Icc (1:ℝ) 2 := ⟨h1.le,h2.le⟩
  exact ⟨z,potential q z,h1,h2,hf,hu,potential_zero hq z,potential_mod q z,
    potential_neg hq z,potential_pos hq hz,potential_eq hq hz hf⟩

#print axioms F_hasSum
#print axioms g_step
#print axioms potential_hasSum
#print axioms F_formula
#print axioms eigen

end Periodic.Pair
