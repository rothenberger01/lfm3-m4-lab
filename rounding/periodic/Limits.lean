import Tail

/-!
# Recovering the affine and exponential coefficients

Each coefficient in the asymptotic law can be read off as a limit.
The proof only uses the geometric error estimate.
-/

namespace Periodic
open Filter

theorem limits {u : ℕ → ℝ} {a d c θ ρ K : ℝ}
    (ht : 0 < θ) (htr : θ < ρ) (hr : ρ < 1) (hK : 0 ≤ K)
    (h : ∀ n, |u n - (a*n + d + c*ρ^n)| ≤ K*θ^n) :
    Tendsto (fun n => u (n+1) - u n) atTop (nhds a) ∧
    Tendsto (fun n => u n - a*n) atTop (nhds d) ∧
    Tendsto (fun n => (u n - (a*n + d))/ρ^n) atTop (nhds c) := by
  have hρ := ht.trans htr
  have hratio := tendsto_pow_atTop_nhds_zero_of_lt_one (div_nonneg ht.le hρ.le)
    ((div_lt_one hρ).mpr htr)
  have he : Tendsto (fun n : ℕ => |K| * (θ / ρ)^n) atTop (nhds 0) := by
    simpa only [mul_zero] using hratio.const_mul |K|
  have hc : Tendsto (fun n => (u n - (a*n + d))/ρ^n) atTop (nhds c) := by
    apply tendsto_iff_norm_sub_tendsto_zero.mpr
    refine squeeze_zero (fun _ => norm_nonneg _) (fun n => ?_) he
    have hp : 0 < ρ^n := pow_pos hρ n
    rw [Real.norm_eq_abs, div_sub' hp.ne', mul_comm _ c, ← sub_add_eq_sub_sub,
      abs_div, abs_of_pos hp, abs_of_nonneg hK, div_pow, ← mul_div_assoc]
    exact div_le_div_of_nonneg_right (h n) hp.le
  have hd : Tendsto (fun n => u n - a*n) atTop (nhds d) := by
    have h' := (hc.mul (tendsto_pow_atTop_nhds_zero_of_lt_one hρ.le hr)).add_const d
    rw [mul_zero, zero_add] at h'
    refine h'.congr' (Eventually.of_forall fun n => ?_)
    rw [div_mul_cancel₀ _ (pow_ne_zero n hρ.ne')]
    ring
  refine ⟨?_, hd, hc⟩
  have hd' := (((tendsto_add_atTop_iff_nat 1).mpr hd).sub hd).add_const a
  rw [sub_self, zero_add] at hd'
  refine hd'.congr' (Eventually.of_forall fun n => ?_)
  rw [Nat.cast_succ]
  ring

end Periodic
