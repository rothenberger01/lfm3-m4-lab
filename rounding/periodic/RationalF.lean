import Pair

/-!
# The scalar equation has a finite rational form

Among q+1 consecutive powers of two modulo q a residue repeats. Every
later coefficient then repeats with the same gap. Splitting off the
initial terms and one full period gives an explicit rational expression.
-/

namespace Periodic.Pair
open Finset

variable {q : ℕ}

theorem periodic_residues (hq : 4 ≤ q) :
    ∃ a b : ℕ, 0 < b ∧ a+b ≤ q ∧ ∀ j : ℕ,
      ((2:ℤ)^(a+j+b)) % q = ((2:ℤ)^(a+j)) % q := by
  let r : Fin (q+1) → Fin q := fun i => ⟨(2:ℕ)^i.val % q, Nat.mod_lt _ (by omega)⟩
  obtain ⟨i,k,hik,e⟩ := Fintype.exists_ne_map_eq_of_card_lt r (by simp)
  have ex : ∃ s t : ℕ, s < t ∧ t ≤ q ∧ (2:ℕ)^t % q = (2:ℕ)^s % q := by
    have hv : i.val ≠ k.val := fun h => hik (Fin.ext h)
    rcases lt_or_gt_of_ne hv with h|h
    · exact ⟨i.val,k.val,h,by omega,congrArg Fin.val e.symm⟩
    · exact ⟨k.val,i.val,h,by omega,congrArg Fin.val e⟩
  obtain ⟨s,t,hst,ht,he⟩ := ex
  refine ⟨s,t-s,by omega,by omega,?_⟩
  intro j
  have hs : ((2:ℤ)^t) % q = ((2:ℤ)^s) % q := by
    have hc := congrArg (fun n : ℕ => (n:ℤ)) he
    simpa only [Int.natCast_emod,Int.natCast_pow] using hc
  rw [show s+j+(t-s) = t+j by omega,pow_add,pow_add,
      Int.mul_emod,hs,← Int.mul_emod]

/-- Each coefficient is an integer distance divided by twice a power of four. -/
noncomputable def summand (q j : ℕ) (z : ℝ) : ℝ :=
  (Δ q ((2:ℤ)^j) : ℝ) * z^(j+1) / (2*4^j)

private theorem shift_summand {a b : ℕ}
    (he : ∀ j : ℕ, ((2:ℤ)^(a+j+b)) % q = ((2:ℤ)^(a+j)) % q) (z : ℝ) (j : ℕ) :
    summand q (a+(j+b)) z = summand q (a+j) z * (z/4)^b := by
  unfold summand Δ
  rw [← Nat.add_assoc a j b, he,
    show a+j+b+1 = a+j+1+b by omega,pow_add z (a+j+1) b,pow_add (4:ℝ) (a+j) b,div_pow]
  ring

/-- Evaluate the infinite series on the whole closed root bracket.
At most q terms, counting both the preperiod and the period, are needed. -/
theorem finite_formula (hq : 4 ≤ q) :
    ∃ a b : ℕ, 0 < b ∧ a+b ≤ q ∧ ∀ z : ℝ, 1 ≤ z → z ≤ 2 →
      F q z = (∑ j ∈ range a, summand q j z) +
        (∑ j ∈ range b, summand q (a+j) z) / (1-(z/4)^b) := by
  obtain ⟨a,b,hb,hab,he⟩ := periodic_residues hq
  refine ⟨a,b,hb,hab,?_⟩
  intro z hz hz'
  have hs : HasSum (fun j : ℕ => summand q j z) (F q z) := F_hasSum hq ⟨hz,hz'⟩
  have htail : Summable (fun j : ℕ => summand q (a+j) z) := by
    simpa only [Nat.add_comm _ a] using (summable_nat_add_iff a).mpr hs.summable
  have hsub : 0 < 1-(z/4)^b := sub_pos.mpr
    (pow_lt_one₀ (by linarith : 0 ≤ z/4) (by linarith) hb.ne')
  rw [← hs.tsum_eq, ← hs.summable.sum_add_tsum_nat_add a]
  congr 1
  simp_rw [Nat.add_comm _ a]
  apply (eq_div_iff hsub.ne').mpr
  have hr := htail.sum_add_tsum_nat_add b
  simp only [shift_summand he z,htail.tsum_mul_right] at hr
  linarith

#print axioms periodic_residues
#print axioms finite_formula
end Periodic.Pair
