import Tail

/-!
# Consecutive ratios

The same geometric estimate controls both second differences and the
distance from the asymptotic line. Dividing by the leading rate gives a
nonzero limit. The next-term ratio then converges to the rate itself.
-/

namespace Periodic

open Filter

theorem geometric_ratio {v : ℕ → ℝ} {θ ρ c K : ℝ}
    (ht : 0 < θ) (htr : θ < ρ) (hc : 0 < c) (_hK : 0 ≤ K)
    (h : ∀ n, |v n - c * ρ ^ n| ≤ K * θ ^ n) :
    Tendsto (fun n => v (n+1) / v n) atTop (nhds ρ) := by
  have hr := ht.trans htr
  have hsmall := tendsto_pow_atTop_nhds_zero_of_lt_one (div_nonneg ht.le hr.le)
    ((div_lt_one hr).mpr htr)
  have hKθ : Tendsto (fun n : ℕ => K * (θ / ρ)^n) atTop (nhds 0) := by
    simpa only [mul_zero] using hsmall.const_mul K
  have hlim : Tendsto (fun n : ℕ => v n / ρ^n) atTop (nhds c) := by
    apply tendsto_iff_norm_sub_tendsto_zero.mpr
    refine squeeze_zero (fun _ => norm_nonneg _) (fun n => ?_) hKθ
    have hpow : 0 < ρ^n := pow_pos hr _
    rw [Real.norm_eq_abs, div_sub' hpow.ne',mul_comm _ c,abs_div,abs_of_pos hpow,
      div_pow,← mul_div_assoc]
    exact div_le_div_of_nonneg_right (h n) hpow.le
  have hn := (((tendsto_add_atTop_iff_nat 1).mpr hlim).div hlim hc.ne').const_mul ρ
  rw [div_self hc.ne',mul_one] at hn
  refine hn.congr' (Eventually.of_forall fun n => ?_)
  change ρ * (v (n+1) / ρ^(n+1) / (v n / ρ^n)) = v (n+1) / v n
  rw [div_div_div_comm,pow_succ,mul_div_cancel_left₀ _ (pow_ne_zero n hr.ne'),
    ← mul_div_assoc,mul_div_cancel_left₀ _ hr.ne']

theorem diff_ratio {u : ℕ → ℝ} {θ ρ c K : ℝ}
    (ht : 0 < θ) (htr : θ < ρ) (hc : 0 < c) (hK : 0 ≤ K)
    (h : ∀ n, |secondDiff u n - c * ρ ^ n| ≤ K * θ ^ n) :
    Tendsto (fun n => secondDiff u (n+1) / secondDiff u n) atTop (nhds ρ) :=
  geometric_ratio ht htr hc hK h

theorem deviation_ratio {u : ℕ → ℝ} {A D θ ρ c K : ℝ}
    (ht : 0 < θ) (htr : θ < ρ) (hc : 0 < c) (hK : 0 ≤ K)
    (h : ∀ n, |u n - (A*n + D + c*ρ^n)| ≤ K * θ^n) :
    Tendsto (fun n => (u (n+1) - (A*((n+1:ℕ):ℝ) + D)) / (u n - (A*n + D)))
      atTop (nhds ρ) := by
  apply geometric_ratio (v := fun n => u n - (A*n + D)) ht htr hc hK
  intro n
  simpa only [sub_add_eq_sub_sub] using h n

end Periodic

#print axioms Periodic.diff_ratio
#print axioms Periodic.deviation_ratio
