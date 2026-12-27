import Trans
import Tail

/-!
# Geometric convergence with transient coordinates

Let a nonnegative matrix fix a nonnegative vector v. Suppose some power
has a column which is strictly positive on the support of v, and has row
sums at most 1/2 off that support. We split that power into a nonnegative
rank-one operator with range in ℝv and a positive operator R. A weight
of the form 1 + λv makes R a strict contraction. Iterating the splitting
gives a convergent series for the positive coefficient of v.
-/

noncomputable section
namespace Periodic
namespace Mixing

variable {ι : Type}

private theorem upper [Fintype ι] (x : ι → ℝ) : ∃ B : ℝ, 0 < B ∧ ∀ i, x i ≤ B := by
  have hs : 0 ≤ ∑ i, |x i| := Finset.sum_nonneg (fun i _ => abs_nonneg _)
  refine ⟨(∑ i, |x i|) + 1, by positivity, fun i => ?_⟩
  have h := Finset.single_le_sum (f := fun i => |x i|)
    (fun j _ => abs_nonneg _) (Finset.mem_univ i)
  exact (le_abs_self _).trans (h.trans (le_add_of_nonneg_right zero_le_one))

/-- A matrix acts on column vectors. -/
def lin [Fintype ι] (M : ι → ι → ℝ) : Module.End ℝ (ι → ℝ) where
  toFun := mat M
  map_add' := by
    intro x y
    funext i
    simp only [mat, Pi.add_apply, mul_add, Finset.sum_add_distrib]
  map_smul' := by
    intro r x
    funext i
    simp only [mat, Pi.smul_apply, RingHom.id_apply, smul_eq_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl (fun _ _ => mul_left_comm ..)

theorem lin_mono [Fintype ι] {M : ι → ι → ℝ} (hM : ∀ i j, 0 ≤ M i j) :
    Monotone (lin M) := by
  intro x y h i
  exact Finset.sum_le_sum (fun j _ => mul_le_mul_of_nonneg_left (h j) (hM i j))

theorem pow_mono {Q : Module.End ℝ (ι → ℝ)} (hm : Monotone Q) (n : ℕ) :
    Monotone (Q^n) := by
  intro x y h
  rw [Module.End.pow_apply, Module.End.pow_apply]
  exact hm.iterate n h

theorem pow_fix {Q : Module.End ℝ (ι → ℝ)} {v : ι → ℝ} (h : Q v = v) (n : ℕ) :
    (Q^n) v = v := by
  rw [Module.End.pow_apply]
  exact Function.iterate_fixed h n

theorem pow_one [Fintype ι] (M : ι → ι → ℝ) (n : ℕ) :
    (lin M ^ n) 1 = orbit M n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [pow_succ', Module.End.mul_apply, ih, orbit]
    rfl

def remainder (Q : Module.End ℝ (ι → ℝ)) (v : ι → ℝ) (i₀ : ι) (a : ℝ) :
    Module.End ℝ (ι → ℝ) :=
  Q - ((a • (LinearMap.proj i₀ : (ι → ℝ) →ₗ[ℝ] ℝ)).smulRight v)

theorem remainder_apply (Q : Module.End ℝ (ι → ℝ)) (v : ι → ℝ) (i₀ : ι) (a : ℝ)
    (x : ι → ℝ) :
    remainder Q v i₀ a x = Q x - (a * x i₀) • v := rfl

private theorem minorize [Fintype ι] {v y : ι → ℝ}
    (hv : ∀ i, 0 ≤ v i) (hy : ∀ i, 0 ≤ y i) (ha : ∀ i, 0 < v i → 0 < y i) :
    ∃ a : ℝ, 0 < a ∧ ∀ i, a * v i ≤ y i := by
  obtain ⟨B, hB, h⟩ := upper (fun i => v i / y i)
  refine ⟨B⁻¹, by positivity, fun i => ?_⟩
  rcases (hv i).eq_or_lt with hz | hp
  · rw [← hz, mul_zero]
    exact hy i
  rw [inv_mul_eq_div]
  exact (div_le_iff₀ hB).mpr (by rw [mul_comm]; exact (div_le_iff₀ (ha i hp)).mp (h i))

/-- Remove a sufficiently small multiple of one column. -/
private theorem split [Fintype ι] [DecidableEq ι]
    (Q : Module.End ℝ (ι → ℝ)) (v : ι → ℝ) (i₀ : ι)
    (hm : Monotone Q) (hv : ∀ i, 0 ≤ v i)
    (ha : ∀ i, 0 < v i → 0 < Q (fun j => if j = i₀ then 1 else 0) i) :
    ∃ a : ℝ, 0 < a ∧ Monotone (remainder Q v i₀ a) := by
  let e : ι → ℝ := fun j => if j = i₀ then 1 else 0
  have he : 0 ≤ e := by intro j; simp [e]; split <;> simp
  have hy : 0 ≤ Q e := (map_zero Q).symm.le.trans (hm he)
  obtain ⟨a, hpos, hsmall⟩ := minorize hv hy ha
  have hnon : ∀ x : ι → ℝ, 0 ≤ x → 0 ≤ remainder Q v i₀ a x := by
    intro x hx i
    have hle : x i₀ • e ≤ x := by
      intro j
      by_cases hj : j = i₀
      · simp [e, hj]
      · simpa only [Pi.smul_apply, e, if_neg hj, smul_eq_mul, mul_zero] using
          (show 0 ≤ x j from hx j)
    have h := hm hle
    rw [map_smul] at h
    change 0 ≤ Q x i - (a * x i₀) * v i
    apply sub_nonneg.mpr
    rw [mul_comm a, mul_assoc]
    exact (mul_le_mul_of_nonneg_left (hsmall i) (hx i₀)).trans (h i)
  refine ⟨a, hpos, fun x y h => ?_⟩
  have h := hnon (y-x) (fun i => sub_nonneg.mpr (h i))
  rw [map_sub] at h
  exact fun i => sub_nonneg.mp (h i)

/-- A uniform upper bound on row sums that retains the strict gap off the support. -/
private theorem rows [Fintype ι] {v y : ι → ℝ}
    (hv : ∀ i, 0 ≤ v i) (hb : ∀ i, v i = 0 → y i ≤ 1/2) :
    ∃ B : ℝ, 0 < B ∧ ∀ i, y i ≤ 1/2 + B * v i := by
  obtain ⟨B, hB, h⟩ := upper (fun i => y i / v i)
  refine ⟨B, hB, fun i => ?_⟩
  rcases (hv i).eq_or_lt with hz | hp
  · rw [← hz, mul_zero, add_zero]
    exact hb i hz.symm
  exact ((div_le_iff₀ hp).mp (h i)).trans (le_add_of_nonneg_left (by norm_num))

/-- A positive weight that contracts uniformly for the remainder. -/
private theorem weight [Fintype ι]
    (Q : Module.End ℝ (ι → ℝ)) (v : ι → ℝ) (i₀ : ι) (a : ℝ) (ha : 0 < a)
    (hm : Monotone (remainder Q v i₀ a)) (hv : ∀ i, 0 ≤ v i)
    (hfix : Q v = v) (hi : 0 < v i₀)
    (hb : ∀ i, v i = 0 → Q 1 i ≤ 1/2) :
    ∃ (r : ℝ) (z : ι → ℝ), 0 < r ∧ r < 1 ∧ 1 ≤ z ∧
      remainder Q v i₀ a z ≤ r • z := by
  obtain ⟨B, hB, hrow⟩ := rows hv hb
  have he := mul_pos ha hi
  have he' : a * v i₀ ≤ 1 := by
    have h : 0 ≤ remainder Q v i₀ a v :=
      (map_zero _).symm.le.trans (hm (show 0 ≤ v from hv))
    rw [remainder_apply, hfix] at h
    have hk : 0 ≤ v i₀ - a * v i₀ * v i₀ := h i₀
    exact le_of_mul_le_mul_right (by rw [one_mul]; exact sub_nonneg.mp hk) hi
  let r := 1 - a * v i₀ / 2
  let b := 2 * B / (a * v i₀)
  have hb' : 0 < b := by unfold b; positivity
  have heq : b * (a * v i₀) = 2 * B := div_mul_cancel₀ _ he.ne'
  have hr : 1/2 ≤ r := by unfold r; linarith only [he']
  refine ⟨r, 1 + b • v, by linarith only [hr], by unfold r; linarith only [he], ?_, ?_⟩
  · exact fun i => le_add_of_nonneg_right (mul_nonneg hb'.le (hv i))
  · intro i
    rw [map_add, map_smul, remainder_apply, remainder_apply, hfix]
    simp only [Pi.add_apply, Pi.smul_apply, Pi.sub_apply, Pi.one_apply, smul_eq_mul]
    have key : B + b * (1 - a * v i₀) = r * b := by unfold r; linarith only [heq]
    have ha' := mul_nonneg ha.le (hv i)
    linarith only [hrow i, hr, ha', congrArg (fun t => t * v i) key]

private theorem iter_bounds {R : Module.End ℝ (ι → ℝ)} {z : ι → ℝ} {r : ℝ}
    (hm : Monotone R) (hr : 0 < r) (hz : 1 ≤ z) (hw : R z ≤ r • z) (n : ℕ) :
    0 ≤ (R ^ n) 1 ∧ (R ^ n) 1 ≤ r ^ n • z := by
  constructor
  · exact (map_zero _).symm.le.trans (pow_mono hm n (fun _ => zero_le_one))
  induction n with
  | zero => simpa using hz
  | succ n ih =>
    rw [pow_succ', Module.End.mul_apply, pow_succ, mul_smul]
    have h := hm ih
    rw [map_smul] at h
    exact h.trans (fun i => mul_le_mul_of_nonneg_left (hw i) (pow_nonneg hr.le n))

private theorem tail_bounds {x : ℕ → ℝ} {r B : ℝ} (hr : 0 < r) (hr' : r < 1)
    (hx : ∀ n : ℕ, 0 ≤ x n ∧ x n ≤ B * r ^ n) :
    Summable x ∧ ∀ n, |Tails.total x n| ≤ B * (1-r)⁻¹ * r ^ n := by
  have h : ∀ n : ℕ, |x n - 0 * ((r+1)/2)^n| ≤ B * r ^ n := by
    intro n
    rw [zero_mul, sub_zero, abs_of_nonneg (hx n).1]
    exact (hx n).2
  obtain ⟨hs,he⟩ := Tails.sumEstimate x hr (ρ := (r+1)/2) (by linarith) (by linarith) h
  simpa only [zero_mul, sub_zero] using And.intro hs he

/-- Iterating a rank-one splitting separates the eigenvector term from the remainder. -/
private theorem powers {Q R : Module.End ℝ (ι → ℝ)} {v : ι → ℝ} {b : ℕ → ℝ}
    (hfix : Q v = v) (hs : Summable b)
    (hstep : ∀ n : ℕ, R ((R ^ n) 1) = Q ((R ^ n) 1) - b n • v) (n : ℕ) :
    (Q ^ n) 1 - Tails.total b 0 • v = (R ^ n) 1 - Tails.total b n • v := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have h := congrArg Q ih
    rw [map_sub, map_smul, hfix, map_sub, map_smul, hfix] at h
    rw [pow_succ', pow_succ' R, Module.End.mul_apply, Module.End.mul_apply, h, hstep n,
      Tails.split hs n, add_smul, sub_sub]

/-- A geometric bound on the block subsequence, in each coordinate. -/
private theorem blocks [Fintype ι] [DecidableEq ι]
    (Q : Module.End ℝ (ι → ℝ)) (v : ι → ℝ) (i₀ : ι)
    (hm : Monotone Q) (hv : ∀ i, 0 ≤ v i) (hfix : Q v = v) (hi : 0 < v i₀)
    (ha : ∀ i, 0 < v i → 0 < Q (fun j => if j = i₀ then 1 else 0) i)
    (hb : ∀ i, v i = 0 → Q 1 i ≤ 1/2) :
    ∃ (C r : ℝ) (w : ι → ℝ), 0 < C ∧ 0 < r ∧ r < 1 ∧
      ∀ n : ℕ, -(r ^ n • w) ≤ (Q ^ n) 1 - C • v ∧ (Q ^ n) 1 - C • v ≤ r ^ n • w := by
  obtain ⟨a, hpos, hmon⟩ := split Q v i₀ hm hv ha
  obtain ⟨r, z, hr, hr', hz, hw⟩ := weight Q v i₀ a hpos hmon hv hfix hi hb
  let R := remainder Q v i₀ a
  let b : ℕ → ℝ := fun n => a * (R ^ n) 1 i₀
  let B := a * z i₀
  have hiter : ∀ n : ℕ, 0 ≤ (R ^ n) 1 ∧ (R ^ n) 1 ≤ r ^ n • z :=
    iter_bounds hmon hr hz hw
  have hbound (n : ℕ) : 0 ≤ b n ∧ b n ≤ B * r ^ n := by
    refine ⟨mul_nonneg hpos.le ((hiter n).1 i₀), ?_⟩
    change a * (R ^ n) 1 i₀ ≤ a * z i₀ * r ^ n
    rw [mul_assoc, mul_comm (z i₀)]
    exact mul_le_mul_of_nonneg_left ((hiter n).2 i₀) hpos.le
  obtain ⟨hs, ht⟩ := tail_bounds hr hr' hbound
  have hstep : ∀ n : ℕ, R ((R ^ n) 1) = Q ((R ^ n) 1) - b n • v := fun _ => rfl
  have hc : 0 < Tails.total b 0 := by
    have h0 : 0 < b 0 := by simpa [b] using hpos
    exact h0.trans_le (hs.le_tsum 0 (fun j _ => (hbound j).1))
  let D := B * (1-r)⁻¹
  refine ⟨Tails.total b 0, r, z + D • v, hc, hr, hr', fun n => ?_⟩
  rw [powers hfix hs hstep]
  have h (i : ι) : |(R ^ n) 1 i - Tails.total b n * v i| ≤ r ^ n * (z i + D * v i) := by
    calc
      _ ≤ |(R ^ n) 1 i| + |Tails.total b n * v i| := abs_sub _ _
      _ ≤ r ^ n * z i + D * r ^ n * v i := by
          rw [abs_of_nonneg ((hiter n).1 i), abs_mul, abs_of_nonneg (hv i)]
          exact add_le_add ((hiter n).2 i) (mul_le_mul_of_nonneg_right (ht n) (hv i))
      _ = _ := by ring
  exact ⟨fun i => (abs_le.mp (h i)).1, fun i => (abs_le.mp (h i)).2⟩

/-- Convert a per-block rate into a per-step rate via Bernoulli's inequality. -/
private theorem rate {N : ℕ} {r : ℝ} (hN : 0 < N) (hr : 0 < r) (hr' : r < 1) :
    ∃ θ : ℝ, 0 < θ ∧ θ < 1 ∧ ∀ n : ℕ, r ^ (n / N) * θ ^ N ≤ θ ^ n := by
  have hN₀ : 0 < (N : ℝ) := by exact_mod_cast hN
  have hN₁ : 1 ≤ (N : ℝ) := by exact_mod_cast hN
  let d := (1-r) / N
  have hd : 0 < d := div_pos (sub_pos.mpr hr') hN₀
  have hd' : d < 1 := (div_lt_iff₀ hN₀).mpr (by linarith)
  let θ := 1 + -d
  have ht : 0 < θ := by unfold θ; linarith
  have ht' : θ < 1 := by unfold θ; linarith
  have hrate : r ≤ θ ^ N := by
    have he : (N : ℝ) * d = 1-r := mul_div_cancel₀ _ hN₀.ne'
    exact (show r ≤ 1 + N * -d by linarith).trans
      (one_add_mul_le_pow (a := -d) (by linarith) N)
  refine ⟨θ, ht, ht', fun n => ?_⟩
  calc
    _ ≤ (θ ^ N) ^ (n / N) * θ ^ N := mul_le_mul_of_nonneg_right
        (pow_le_pow_left₀ hr.le hrate _) (by positivity)
    _ = θ ^ (N * (n / N) + N) := by rw [pow_add, pow_mul]
    _ ≤ θ ^ n := by
      apply pow_le_pow_of_le_one ht.le ht'.le
      have h₁ := Nat.mod_add_div n N
      have h₂ := Nat.mod_lt n hN
      omega

private theorem lift_bounds [Fintype ι]
    (P : Module.End ℝ (ι → ℝ)) (v w : ι → ℝ) (N : ℕ) (C r : ℝ)
    (hm : Monotone P) (hfix : P v = v) (hN : 0 < N) (hr : 0 < r) (hr' : r < 1)
    (hb : ∀ k : ℕ, -(r ^ k • w) ≤ ((P ^ N) ^ k) 1 - C • v ∧
      ((P ^ N) ^ k) 1 - C • v ≤ r ^ k • w) :
    ∃ θ K : ℝ, 0 < θ ∧ θ < 1 ∧ 0 ≤ K ∧ ∀ (n : ℕ) (i : ι),
      |(P ^ n) 1 i - C * v i| ≤ K * θ ^ n := by
  obtain ⟨θ, ht, ht', hrate⟩ := rate hN hr hr'
  obtain ⟨B, hB, hw⟩ := upper (fun p : Fin N × ι => (P ^ p.1.val) w p.2)
  refine ⟨θ, B / θ ^ N, ht, ht', by positivity, fun n i => ?_⟩
  have hdecomp : (P ^ (n % N)) (((P ^ N) ^ (n / N)) 1 - C • v) =
      (P ^ n) 1 - C • v := by
    rw [map_sub, map_smul, pow_fix hfix, ← pow_mul, ← Module.End.mul_apply, ← pow_add,
        Nat.mod_add_div]
  have hlo := pow_mono hm (n % N) (hb (n/N)).1
  have hhi := pow_mono hm (n % N) (hb (n/N)).2
  rw [hdecomp, map_neg, map_smul] at hlo
  rw [hdecomp, map_smul] at hhi
  calc
    _ ≤ r ^ (n / N) * (P ^ (n % N)) w i := abs_le.mpr ⟨hlo i, hhi i⟩
    _ ≤ r ^ (n / N) * B := mul_le_mul_of_nonneg_left
        (hw (⟨n % N, Nat.mod_lt n hN⟩, i)) (by positivity)
    _ ≤ B / θ ^ N * θ ^ n := by
      rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity), mul_comm _ B, mul_assoc]
      exact mul_le_mul_of_nonneg_left (hrate n) hB.le

end Mixing

/-- Uniform geometric convergence to a strictly positive multiple of the fixed vector.
The fixed vector may have zero coordinates. -/
theorem mix {ι : Type} [Fintype ι] [DecidableEq ι] (M : ι → ι → ℝ)
    (v : ι → ℝ) (i₀ : ι) (N : ℕ)
    (hM : ∀ i j, 0 ≤ M i j) (hv : ∀ i, 0 ≤ v i)
    (hfix : mat M v = v) (hi : 0 < v i₀) (hN : 0 < N)
    (ha : ∀ i, 0 < v i → 0 < ((mat M)^[N] (fun j => if j = i₀ then 1 else 0)) i)
    (hb : ∀ i, v i = 0 → ((mat M)^[N] (fun _ => 1)) i ≤ 1/2) :
    ∃ C θ K : ℝ, 0 < C ∧ 0 < θ ∧ θ < 1 ∧ 0 ≤ K ∧
      ∀ n i, |orbit M n i - C * v i| ≤ K * θ^n := by
  let P := Mixing.lin M
  have hm : Monotone P := Mixing.lin_mono hM
  have hf : P v = v := hfix
  obtain ⟨C, r, w, hC, hr, hr', hblocks⟩ :=
    Mixing.blocks (P ^ N) v i₀ (Mixing.pow_mono hm N) hv (Mixing.pow_fix hf N) hi
      (by intro i h; rw [Module.End.pow_apply]; exact ha i h)
      (by intro i h; rw [Module.End.pow_apply]; exact hb i h)
  obtain ⟨θ, K, hθ, hθ', hK, h⟩ :=
    Mixing.lift_bounds P v w N C r hm hf hN hr hr' hblocks
  refine ⟨C, θ, K, hC, hθ, hθ', hK, fun n i => ?_⟩
  rw [← Mixing.pow_one]
  exact h n i

end Periodic
