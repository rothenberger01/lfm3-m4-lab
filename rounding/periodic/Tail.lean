import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.LinearAlgebra.FiniteDimensional.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
# Two discrete antiderivatives of an exponentially small sequence

A real sequence with strictly positive second differences
`c * ρ ^ n + O(θ ^ n)`, where `0 < θ < ρ < 1`, lies strictly above an
asymptotic affine function. We give a pointwise bound on the remainder.

When the original data are rational and the translates of the second
differences span a finite-dimensional rational vector space, the affine
part has rational coefficients. The essential argument is that taking
tail sums preserves such a space of summable sequences.
-/

noncomputable section
namespace Periodic

/-- The forward second difference, with no shift at zero. -/
def secondDiff (u : ℕ → ℝ) (n : ℕ) : ℝ :=
  u (n+2) - 2*u (n+1) + u n

namespace Tails

/-- The nth tail includes the term at n. -/
def total (x : ℕ → ℝ) (n : ℕ) : ℝ := ∑' i : ℕ, x (i+n)

theorem split {x : ℕ → ℝ} (hx : Summable x) (n : ℕ) :
    total x n = x n + total x (n+1) := by
  have hs : Summable (fun i => x (i+n)) := (summable_nat_add_iff n).2 hx
  simpa only [total, zero_add, Nat.add_assoc, Nat.add_comm 1 n] using hs.tsum_eq_zero_add

theorem pos {x : ℕ → ℝ} (hx : Summable x) (h : ∀ n, 0 < x n) (n : ℕ) :
    0 < total x n := by
  have hs : Summable (fun i => x (i+n)) := (summable_nat_add_iff n).2 hx
  exact (h (0+n)).trans_le (hs.le_tsum 0 (fun j _ => (h _).le))

private theorem geomSum {r : ℝ} (a : ℝ) (h₀ : 0 ≤ r) (h₁ : r < 1) (n : ℕ) :
    HasSum (fun i : ℕ => a * r ^ (i+n)) (a * (1-r)⁻¹ * r ^ n) := by
  simpa only [pow_add, mul_assoc] using
    (((hasSum_geometric_of_lt_one h₀ h₁).mul_left a).mul_right (r ^ n))

/-- Tail summation multiplies the principal coefficient by 1/(1-ρ)
and the error bound by 1/(1-θ). -/
theorem sumEstimate (x : ℕ → ℝ) {θ ρ c K : ℝ}
    (ht : 0 < θ) (htr : θ < ρ) (hr : ρ < 1)
    (h : ∀ n, |x n - c * ρ ^ n| ≤ K * θ ^ n) :
    Summable x ∧ ∀ n, |total x n - c * (1-ρ)⁻¹ * ρ ^ n| ≤ K * (1-θ)⁻¹ * θ ^ n := by
  have hρ := ht.trans htr
  have hθ := htr.trans hr
  have he : Summable (fun n : ℕ => x n - c * ρ ^ n) :=
    Summable.of_norm_bounded ((summable_geometric_of_lt_one ht.le hθ).mul_left K)
      (fun n => by simpa only [Real.norm_eq_abs] using h n)
  have hx : Summable x := by
    simpa only [sub_add_cancel] using he.add
      ((summable_geometric_of_lt_one hρ.le hr).mul_left c)
  refine ⟨hx, fun n => ?_⟩
  have hxs : HasSum (fun i : ℕ => x (i+n)) (total x n) :=
    ((summable_nat_add_iff n).2 hx).hasSum
  rw [← Real.norm_eq_abs]
  exact (hxs.sub (geomSum c hρ.le hr n)).norm_le_of_bounded (geomSum K ht.le hθ n)
    (fun i => by simpa only [Real.norm_eq_abs] using h (i+n))

def slope (u : ℕ → ℝ) := u 1 - u 0 + total (secondDiff u) 0
def intercept (u : ℕ → ℝ) := u 0 - total (total (secondDiff u)) 0

/-- Exact reconstruction of the sequence by two tails. -/
theorem reconstruct (u : ℕ → ℝ) (h : Summable (secondDiff u))
    (h' : Summable (total (secondDiff u))) (n : ℕ) :
    u n = slope u * n + intercept u + total (total (secondDiff u)) n := by
  have step (j : ℕ) : u (j+1) - u j = slope u - total (secondDiff u) j := by
    induction j with
    | zero => simp only [slope, add_sub_cancel_right]
    | succ j ih =>
      have e := split h j
      unfold secondDiff at e ih ⊢
      linarith only [e, ih]
  induction n with
  | zero => simp [intercept]
  | succ n ih =>
    rw [Nat.cast_succ, mul_add, mul_one]
    linarith only [step n, split h' n, ih]

theorem estimate (u : ℕ → ℝ) {θ ρ c K : ℝ}
    (hd : ∀ n, 0 < secondDiff u n) (hu : u 0 < u 1)
    (ht : 0 < θ) (htr : θ < ρ) (hr : ρ < 1) (hc : 0 < c) (hK : 0 ≤ K)
    (h : ∀ n, |secondDiff u n - c * ρ ^ n| ≤ K * θ ^ n) :
    0 < slope u ∧ 0 < c * (1-ρ)⁻¹ * (1-ρ)⁻¹ ∧ 0 ≤ K * (1-θ)⁻¹ * (1-θ)⁻¹ ∧
    ∀ n : ℕ, 0 < u n - (slope u * n + intercept u) ∧
      |u n - (slope u * n + intercept u + c * (1-ρ)⁻¹ * (1-ρ)⁻¹ * ρ ^ n)| ≤
        K * (1-θ)⁻¹ * (1-θ)⁻¹ * θ ^ n := by
  obtain ⟨hs, he⟩ := sumEstimate _ ht htr hr h
  obtain ⟨hs', he'⟩ := sumEstimate _ ht htr hr he
  have hp := pos hs hd
  have hp' := pos hs' hp
  have pρ := sub_pos.mpr hr
  have pθ := sub_pos.mpr (htr.trans hr)
  refine ⟨add_pos (sub_pos.mpr hu) (hp 0), by positivity, by positivity, fun n => ?_⟩
  rw [reconstruct u hs hs' n, add_sub_cancel_left, add_sub_add_left_eq_sub]
  exact ⟨hp' n, he' n⟩

end Tails

theorem tailAsymptotic (u : ℕ → ℝ) {θ ρ c K : ℝ}
    (hd : ∀ n, 0 < secondDiff u n) (hu : u 0 < u 1)
    (ht : 0 < θ) (htr : θ < ρ) (hr : ρ < 1) (hc : 0 < c) (hK : 0 ≤ K)
    (h : ∀ n, |secondDiff u n - c * ρ ^ n| ≤ K * θ ^ n) :
    ∃ A D C L : ℝ, 0 < A ∧ 0 < C ∧ 0 ≤ L ∧
      ∀ n : ℕ, 0 < u n - (A*n + D) ∧ |u n - (A*n + D + C*ρ^n)| ≤ L*θ^n :=
  ⟨_, _, _, _, Tails.estimate u hd hu ht htr hr hc hK h⟩

end Periodic

namespace Periodic
namespace Tails

/-- Rational span of all nonnegative translates. -/
def shifts (x : ℕ → ℝ) : Submodule ℚ (ℕ → ℝ) :=
  Submodule.span ℚ (Set.range (fun k : ℕ => fun n : ℕ => x (n+k)))

theorem translate_mem (x : ℕ → ℝ) (k : ℕ) : (fun n => x (n+k)) ∈ shifts x :=
  Submodule.subset_span (Set.mem_range_self k)

theorem self_mem (x : ℕ → ℝ) : x ∈ shifts x := translate_mem x 0

theorem shift_mem {x y : ℕ → ℝ} (hy : y ∈ shifts x) :
    (fun n => y (n+1)) ∈ shifts x := by
  induction hy using Submodule.span_induction with
  | mem z hz =>
    obtain ⟨k, rfl⟩ := hz
    simpa only [Nat.add_assoc] using translate_mem x (1+k)
  | zero => exact (shifts x).zero_mem
  | add _ _ _ _ ha hb => exact (shifts x).add_mem ha hb
  | smul a _ _ ha => exact (shifts x).smul_mem a ha

theorem summable_mem {x y : ℕ → ℝ} (hx : Summable x) (hy : y ∈ shifts x) : Summable y := by
  induction hy using Submodule.span_induction with
  | mem z hz =>
    obtain ⟨k, rfl⟩ := hz
    exact (summable_nat_add_iff k).2 hx
  | zero => exact summable_zero
  | add _ _ _ _ ha hb => exact ha.add hb
  | smul a z _ hz =>
    change Summable (fun i => a • z i)
    simpa only [Rat.smul_def] using hz.mul_left (a : ℝ)

theorem rational_mem {x y : ℕ → ℝ} (hx : ∀ n, ∃ t : ℚ, x n = t)
    (hy : y ∈ shifts x) (n : ℕ) : ∃ t : ℚ, y n = t := by
  induction hy using Submodule.span_induction with
  | mem z hz =>
    obtain ⟨k, rfl⟩ := hz
    exact hx (n+k)
  | zero => exact ⟨0, by simp⟩
  | add _ _ _ _ ha hb =>
    obtain ⟨a, ha⟩ := ha
    obtain ⟨b, hb⟩ := hb
    exact ⟨a+b, by rw [Pi.add_apply, ha, hb, Rat.cast_add]⟩
  | smul a _ _ hb =>
    obtain ⟨b, hb⟩ := hb
    exact ⟨a*b, by rw [Pi.smul_apply, hb, Rat.smul_def, Rat.cast_mul]⟩

/-- Forward subtraction preserves the translate space. -/
def diffOn (x : ℕ → ℝ) : Module.End ℚ (shifts x) where
  toFun y := ⟨y.val - (fun n => y.val (n+1)), (shifts x).sub_mem y.property (shift_mem y.property)⟩
  map_add' a b := by
    apply Subtype.ext
    funext n
    change (a.val n + b.val n) - (a.val (n+1) + b.val (n+1)) =
      (a.val n - a.val (n+1)) + (b.val n - b.val (n+1))
    ring
  map_smul' r a := by
    apply Subtype.ext
    funext n
    change r • a.val n - r • a.val (n+1) = r • (a.val n - a.val (n+1))
    exact (smul_sub ..).symm

/-- The tail is a left inverse of forward subtraction on summable sequences. -/
theorem total_diff {x : ℕ → ℝ} (hx : Summable x) (y : shifts x) :
    total (diffOn x y).val = y.val := by
  have hy := summable_mem hx y.property
  funext n
  have s₀ : Summable (fun i => y.val (i+n)) := (summable_nat_add_iff n).2 hy
  have s₁ : Summable (fun i => y.val (i+n+1)) := by
    simpa only [Nat.add_assoc] using (summable_nat_add_iff (n+1)).2 hy
  change (∑' i : ℕ, (y.val (i+n) - y.val (i+n+1))) = y.val n
  rw [s₀.tsum_sub s₁]
  simp only [Nat.add_assoc]
  change total y.val n - total y.val (n+1) = y.val n
  rw [split hy n, add_sub_cancel_right]

/-- Injectivity of forward subtraction becomes surjectivity by finite dimensionality.
This proves closure under a single infinite tail sum over ℚ, without assuming that
ℚ is closed under limits in ℝ. -/
theorem total_mem {x y : ℕ → ℝ} (hx : Summable x)
    (hfin : Module.Finite ℚ (shifts x)) (hy : y ∈ shifts x) :
    total y ∈ shifts x := by
  letI : Module.Finite ℚ (shifts x) := hfin
  have hinj : Function.Injective (diffOn x) := by
    intro a b hab
    apply Subtype.ext
    rw [← total_diff hx a, ← total_diff hx b, hab]
  obtain ⟨a, ha⟩ := LinearMap.injective_iff_surjective.mp hinj ⟨y, hy⟩
  have he : (diffOn x a).val = y := congrArg Subtype.val ha
  rw [← he, total_diff hx]
  exact a.property

theorem rationalDiff {u : ℕ → ℝ} (hq : ∀ n, ∃ t : ℚ, u n = t) (n : ℕ) :
    ∃ t : ℚ, secondDiff u n = t := by
  obtain ⟨a, ha⟩ := hq (n+2)
  obtain ⟨b, hb⟩ := hq (n+1)
  obtain ⟨d, hd⟩ := hq n
  exact ⟨a - (b+b) + d, by rw [secondDiff, ha, hb, hd, Rat.cast_add, Rat.cast_sub,
    Rat.cast_add, two_mul]⟩

theorem rationalAffine (u : ℕ → ℝ) (hq : ∀ n, ∃ t : ℚ, u n = t)
    (hfin : Module.Finite ℚ (shifts (secondDiff u))) (hs : Summable (secondDiff u)) :
    ∃ A D : ℚ, slope u = A ∧ intercept u = D := by
  have h₁ := total_mem hs hfin (self_mem _)
  have h₂ := total_mem hs hfin h₁
  obtain ⟨a, ha⟩ := rational_mem (rationalDiff hq) h₁ 0
  obtain ⟨b, hb⟩ := rational_mem (rationalDiff hq) h₂ 0
  obtain ⟨m, hm⟩ := hq 0
  obtain ⟨n, hn⟩ := hq 1
  exact ⟨n-m+a, m-b, by rw [slope, hn, hm, ha, Rat.cast_add, Rat.cast_sub],
    by rw [intercept, hm, hb, Rat.cast_sub]⟩

end Tails

/-- The asymptotic affine part is rational if the data are rational and
the translates of the second differences have finite rank over ℚ. -/
theorem tailAsymptoticRat (u : ℕ → ℝ) {θ ρ c K : ℝ}
    (hd : ∀ n, 0 < secondDiff u n) (hu : u 0 < u 1)
    (ht : 0 < θ) (htr : θ < ρ) (hr : ρ < 1) (hc : 0 < c) (hK : 0 ≤ K)
    (h : ∀ n, |secondDiff u n - c * ρ ^ n| ≤ K * θ ^ n)
    (hq : ∀ n, ∃ t : ℚ, u n = t) (hfin : Module.Finite ℚ (Tails.shifts (secondDiff u))) :
    ∃ A D : ℚ, ∃ C L : ℝ, 0 < A ∧ 0 < C ∧ 0 ≤ L ∧
      ∀ n : ℕ, 0 < u n - ((A:ℝ)*n + D) ∧ |u n - ((A:ℝ)*n + D + C*ρ^n)| ≤ L*θ^n := by
  obtain ⟨A,D,hA,hD⟩ := Tails.rationalAffine u hq hfin (Tails.sumEstimate _ ht htr hr h).1
  have he := Tails.estimate u hd hu ht htr hr hc hK h
  rw [hA, hD, Rat.cast_pos] at he
  exact ⟨A, D, _, _, he⟩

end Periodic

namespace Periodic
variable {V : Type*} [AddCommGroup V] [Module ℚ V] [FiniteDimensional ℚ V]

/-- A finite rational linear representation controls the entire translate space. -/
theorem Tails.shiftsFiniteOfOrbit (u : ℕ → ℝ) (T : Module.End ℚ V)
    (g : V →ₗ[ℚ] ℚ) (v : V) (hv : ∀ n : ℕ, u n = ↑(g ((T ^ n) v))) :
    Module.Finite ℚ (Tails.shifts u) := by
  let E : V →ₗ[ℚ] (ℕ → ℝ) :=
    { toFun := fun y n => (g ((T ^ n) y) : ℝ)
      map_add' := by
        intro a b
        funext i
        simp only [map_add, Pi.add_apply, Rat.cast_add]
      map_smul' := by
        intro a b
        funext i
        simp [Pi.smul_apply, map_smul, Rat.smul_def] }
  have hr : Tails.shifts u ≤ LinearMap.range E := by
    apply Submodule.span_le.mpr
    rintro _ ⟨k,rfl⟩
    refine ⟨(T^k) v, ?_⟩
    funext n
    change (g ((T^n) ((T^k) v)) : ℝ) = u (n+k)
    rw [hv, pow_add, Module.End.mul_apply]
  exact Submodule.finiteDimensional_of_le hr

theorem Tails.shiftsFiniteSecond (u : ℕ → ℝ) (hs : Module.Finite ℚ (shifts u)) :
    Module.Finite ℚ (shifts (secondDiff u)) := by
  letI := hs
  have hle : shifts (secondDiff u) ≤ shifts u := by
    apply Submodule.span_le.mpr
    rintro _ ⟨k,rfl⟩
    have E : (fun n => secondDiff u (n+k)) = (fun n => u (n+(k+2))) -
        ((fun n => u (n+(k+1))) + (fun n => u (n+(k+1)))) + (fun n => u (n+k)) := by
      funext n
      simp only [secondDiff, Pi.add_apply, Pi.sub_apply, Nat.add_assoc, two_mul]
    change (fun n => secondDiff u (n+k)) ∈ shifts u
    rw [E]
    exact (shifts u).add_mem ((shifts u).sub_mem (translate_mem _ _)
      ((shifts u).add_mem (translate_mem _ _) (translate_mem _ _))) (translate_mem _ _)
  exact Submodule.finiteDimensional_of_le hle

/-- Rational affine coefficients for a rational transfer operator. -/
theorem tailAsymptoticOfOrbit (u : ℕ → ℝ) {θ ρ c K : ℝ}
    (hd : ∀ n, 0 < secondDiff u n) (hu : u 0 < u 1)
    (ht : 0 < θ) (htr : θ < ρ) (hr : ρ < 1) (hc : 0 < c) (hK : 0 ≤ K)
    (h : ∀ n, |secondDiff u n - c * ρ ^ n| ≤ K * θ ^ n)
    (T : Module.End ℚ V) (g : V →ₗ[ℚ] ℚ) (v : V) (hv : ∀ n : ℕ, u n = ↑(g ((T ^ n) v))) :
    ∃ A D : ℚ, ∃ C L : ℝ, 0 < A ∧ 0 < C ∧ 0 ≤ L ∧
      ∀ n : ℕ, 0 < u n - ((A:ℝ)*n + D) ∧ |u n - ((A:ℝ)*n + D + C*ρ^n)| ≤ L*θ^n :=
  tailAsymptoticRat u hd hu ht htr hr hc hK h (fun n => ⟨_,hv n⟩)
    (Tails.shiftsFiniteSecond u (Tails.shiftsFiniteOfOrbit u T g v hv))
end Periodic
