import Asymptotic
import RationalF
import Ratio
import Limits
import Survival

/-!
# General law for periodic binary rounding, every even q ≥ 4

`N q k` is the cardinality of the set of functions on all integers computed
by length-k lists of policies. The period of every policy divides q.
`u q k = N q k / (2^(q/2))^k`. See Normalize.lean for both definitions.

`general_law` includes the finite-length inequalities as well as the limits.
`Pair.finite_formula` evaluates the scalar equation with at most q summands.
-/
namespace Periodic
open Filter

theorem outputs_finite {q : ℕ} (hq : 4 ≤ q) (k : ℕ) :
    Finite {F : ℤ → ℤ // ∃ w : Program, w.length = k ∧ run q w = F} :=
  Counting.finite_outputs (by omega : 0 < q) k

theorem gap_decreases {w : ℕ → ℝ} {a : ℝ}
    (hd : ∀ k, 0 < secondDiff w k)
    (ha : Tendsto (fun k => w (k+1) - w k) atTop (nhds a)) (d : ℝ) :
    StrictAnti (fun k : ℕ => w k - (a*k + d)) := by
  have h : StrictMono (fun k => w (k+1) - w k) := by
    apply strictMono_nat_of_lt_succ
    intro k
    have he := hd k
    unfold secondDiff at he
    linarith
  apply strictAnti_nat_of_succ_lt
  intro k
  have hi := (h (Nat.lt_succ_self k)).trans_le (h.monotone.ge_of_tendsto ha (k+1))
  dsimp at hi ⊢
  push_cast
  linarith

/-- Strict curvature, unique root, rational affine part, positive leading
correction, uniform geometric error, and limits recovering the constants. -/
theorem general_law (q : ℕ) (hq : 4 ≤ q) (he : Even q) :
    (∀ k, 0 < secondDiff (u q) k) ∧
    ∃ z : ℝ, 1 < z ∧ z < 2 ∧ Pair.F q z = 1 ∧
      (∀ y : ℝ, 1 < y → y < 2 → Pair.F q y = 1 → y = z) ∧
      HasSum (fun j : ℕ => (Pair.Δ q ((2:ℤ)^j) : ℝ) * z^(j+1) / (2*4^j)) 1 ∧
      (∀ x y : Fin q, x ≠ y →
        Tendsto (fun k => survival (k+1) x y / survival k x y) atTop (nhds (1/z))) ∧
      ∃ (A D : ℚ) (C θ K : ℝ),
        0 < A ∧ 0 < C ∧ 0 < θ ∧ θ < 1/z ∧ 1/z < 1 ∧ 0 ≤ K ∧
        (∀ k : ℕ, 0 < u q k - ((A:ℝ)*k + D) ∧
          |u q k - ((A:ℝ)*k + D + C*(1/z)^k)| ≤ K*θ^k) ∧
        StrictAnti (fun k : ℕ => u q k - ((A:ℝ)*k + D)) ∧
        Tendsto (fun k => u q (k+1) - u q k) atTop (nhds (A:ℝ)) ∧
        Tendsto (fun k => u q k - (A:ℝ)*k) atTop (nhds (D:ℝ)) ∧
        Tendsto (fun k => (u q k - ((A:ℝ)*k + D))/(1/z)^k) atTop (nhds C) ∧
        Tendsto (fun k => secondDiff (u q) (k+1) / secondDiff (u q) k) atTop (nhds (1/z)) ∧
        Tendsto (fun k => (u q (k+1) - ((A:ℝ)*((k+1:ℕ):ℝ) + D)) /
          (u q k - ((A:ℝ)*k + D))) atTop (nhds (1/z)) := by
  obtain ⟨m, hm'⟩ := he
  rw [← two_mul] at hm'
  subst q
  have hm : 2 ≤ m := by omega
  obtain ⟨z,hz,hz',hf,hu⟩ := Pair.unique_root hq
  have hs := Pair.F_hasSum hq (z := z) ⟨hz.le,hz'.le⟩
  rw [hf] at hs
  refine ⟨strict_curvature hm,z,hz,hz',hf,hu,hs,fun _ _ hxy => survival_ratio hm hz hz' hf hxy,?_⟩
  have hr : 1/z < 1 := (div_lt_one (by linarith)).mpr hz
  obtain ⟨θ,c,B,ht,htr,hc,hB,h⟩ := curvature_rate hm hz hz' hf
  obtain ⟨A,D,C,K,hA,hC,hK,herr⟩ :=
    tailAsymptoticOfOrbit _ (strict_curvature hm) (increase hm) ht htr hr hc hB h
      (ratStep m) (LinearMap.proj (R := ℚ) (φ := fun _ : Holes m => ℚ) ∅)
      (fun _ => 1) (ratU hm)
  have hb := fun n => (herr n).2
  obtain ⟨ha,hd,hl⟩ := limits (a := (A:ℝ)) (d := (D:ℝ)) ht htr hr hK hb
  exact ⟨A,D,C,θ,K,hA,hC,ht,htr,hr,hK,herr,gap_decreases (strict_curvature hm) ha D,
    ha,hd,hl,diff_ratio ht htr hc hB h,
    deviation_ratio (A := (A:ℝ)) (D := (D:ℝ)) ht htr hC hK hb⟩

end Periodic

#print axioms Periodic.outputs_finite
#print axioms Periodic.general_law
#print axioms Periodic.Pair.finite_formula

