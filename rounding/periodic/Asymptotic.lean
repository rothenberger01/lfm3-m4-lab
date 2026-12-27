import Curvature
import Mixing
import Extinction
import Energy

/-!
# The dominant rate of the second difference
Use a positive potential on every set of size at least two. After scaling,
the potential is preserved on pairs and lost on larger layers. One common
accessible pair suffices. No diagonalizability hypothesis is needed.
-/

namespace Periodic
noncomputable section
open Finset
variable {m : ℕ}

theorem scaled_limit (hm : 2 ≤ m) {z : ℝ} (hz : 1 < z) (hz' : z < 2)
    (hf : Pair.F (2*m) z = 1) :
    ∃ (v : State m → ℝ) (r K : ℝ), (∀ i, 0 ≤ v i) ∧
      (∀ i : State m, i.val.card = 2 → 0 < v i) ∧ 0 < r ∧ r < 1 ∧ 0 ≤ K ∧
      ∀ n i, |orbit (scaled m (1/z)) n i - v i| ≤ K * r^n := by
  have hr : 0 < 1/z := by have : 0 < z := by linarith
                          positivity
  let M := scaled m (1/z)
  have hn : ∀ i j, 0 ≤ M i j := scaled_nn hr
  have htri (i j : State m) (h : j.val.card < i.val.card) : M i j = 0 := by
    simp only [M,scaled,block,wt_zero _ _ h,zero_div]
  obtain ⟨W,hw,hle,heq,hloss⟩ := energy hm hz hz' hf
  obtain ⟨N₁,hN₁⟩ := extinction M W hn htri hw hle (by
    intro S hne hbig hcl
    obtain ⟨i,hi,hi'⟩ := collision hm hr S hne hbig hcl
    exact ⟨i,hi,hloss i (hbig i hi) hi'⟩)
  obtain ⟨i₀,N₂,hi₀,hN₂⟩ := reach hm hr
  let v (i : State m) := if i.val.card = 2 then W i else 0
  have hv (i : State m) : 0 ≤ v i := by
    dsimp only [v]
    split <;> [exact (hw i).le; exact le_rfl]
  have hvp (i : State m) (hi : i.val.card = 2) : 0 < v i := by
    simpa [v,hi] using hw i
  have hfix : mat M v = v := by
    funext i
    rw [mat]
    by_cases hi : i.val.card = 2
    · have e := heq i hi
      rw [hi] at e
      simpa only [v,hi,if_true,mul_ite,mul_zero,M] using e
    · have := i.property
      rw [show v i = 0 from if_neg hi]
      refine sum_eq_zero fun j _ => ?_
      by_cases hj : j.val.card = 2
      · rw [htri i j (by omega),zero_mul]
      · rw [show v j = 0 from if_neg hj,mul_zero]
  let L := N₁ + N₂ + 1
  have ha (i : State m) (hi : 0 < v i) :
      0 < ((mat M)^[L] (fun j => if j=i₀ then 1 else 0)) i := by
    refine hN₂ L (by unfold L; omega) i ?_
    by_contra h
    simp [v,h] at hi
  have hb (i : State m) (hi : v i = 0) :
      ((mat M)^[L] (fun _ => 1)) i ≤ 1/2 := by
    refine hN₁ L (by unfold L; omega) i ?_
    have := i.property
    by_contra h
    exact (hvp i (by omega)).ne' hi
  obtain ⟨C,r,K,hC,hrp,hrl,hK,h⟩ :=
    mix M v i₀ L hn hv hfix (hvp i₀ hi₀) (by unfold L; omega) ha hb
  exact ⟨fun i => C * v i,r,K,fun i => mul_nonneg hC.le (hv i),
    fun i hi => mul_pos hC (hvp i hi),hrp,hrl,hK,h⟩

theorem approx_orbit {ρ r K : ℝ} (hr : 0 < ρ) {v : State m → ℝ}
    (h : ∀ n i, |orbit (scaled m ρ) n i - v i| ≤ K * r^n) (n : ℕ) (i : State m) :
    |orbit (block m) n i - v i * ρ^n| ≤ K * (r*ρ)^n := by
  rw [scale_orbit hr,mul_comm (ρ^n),← sub_mul,abs_mul,abs_of_pos (pow_pos hr n),
    mul_pow,← mul_assoc]
  exact mul_le_mul_of_nonneg_right (h n i) (pow_pos hr n).le


theorem approx_two {ρ θ K x y b d : ℝ} (hd : 0 < d) {n : ℕ}
    (hx : |x - b*ρ^n| ≤ K*θ^n) (hy : |y - b*ρ^(n+1)| ≤ K*θ^(n+1)) :
    |d*x + y - (d+ρ)*b*ρ^n| ≤ (d+θ)*K*θ^n := by
  calc
    _ = |d*(x-b*ρ^n)+(y-b*ρ^(n+1))| := by rw [pow_succ]; congr 1; ring
    _ ≤ |d*(x-b*ρ^n)|+|y-b*ρ^(n+1)| := abs_add_le _ _
    _ ≤ d*(K*θ^n)+K*θ^(n+1) := by
      rw [abs_mul,abs_of_pos hd]
      exact add_le_add (mul_le_mul_of_nonneg_left hx hd.le) hy
    _ = _ := by ring

theorem curvature_rate (hm : 2 ≤ m) {z : ℝ} (hz : 1 < z) (hz' : z < 2)
    (hf : Pair.F (2*m) z = 1) :
    ∃ θ c K : ℝ, 0 < θ ∧ θ < 1/z ∧ 0 < c ∧ 0 ≤ K ∧
      ∀ n, |secondDiff (u (2*m)) n - c * (1/z)^n| ≤ K * θ^n := by
  have hz0 : 0 < z := by linarith
  let ρ := 1/z
  have hr : 0 < ρ := one_div_pos.mpr hz0
  obtain ⟨v,r,K,hv,hvp,hrp,hrl,hK,h⟩ := scaled_limit hm hz hz' hf
  let θ := r * ρ
  have ht : 0 < θ := mul_pos hrp hr
  let d (i : State m) := (i.val.card:ℝ)-1
  let w (i : State m) := wt m ∅ i.val
  have hw (i : State m) : 0 ≤ w i := wt_nn _ _
  have hd (i : State m) : 0 < d i := state_one _
  let c := ∑ i, w i * ((d i + ρ) * v i)
  let B := ∑ i, w i * ((d i + θ) * K)
  have hc : 0 < c := by
    obtain ⟨i,hi,hi'⟩ := access hm
    exact sum_pos' (fun j _ => mul_nonneg (hw j)
      (mul_nonneg (add_pos (hd j) hr).le (hv j)))
      ⟨i,mem_univ _,mul_pos hi' (mul_pos (add_pos (hd i) hr) (hvp i hi))⟩
  have hB : 0 ≤ B := sum_nonneg fun i _ => mul_nonneg (hw i)
    (mul_nonneg (add_pos (hd i) ht).le hK)
  refine ⟨θ,c,B,ht,mul_lt_of_lt_one_left hr hrl,hc,hB,fun n => ?_⟩
  rw [curvature hm]
  unfold c B
  rw [sum_mul,sum_mul,← sum_sub_distrib]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
  rw [mul_assoc (w i),← mul_sub,abs_mul,abs_of_nonneg (hw i),mul_assoc (w i)]
  exact mul_le_mul_of_nonneg_left (approx_two (hd i) (approx_orbit hr h n i)
    (approx_orbit hr h (n+1) i)) (hw i)
end
end Periodic
