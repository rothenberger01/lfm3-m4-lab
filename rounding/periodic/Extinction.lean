import Block
import Mixing

/-!
# Decay on the strictly subdominant layers

The diagonal blocks have a positive superharmonic vector W. If each
nonempty closed set in the upper layers contains a row with strict
inequality, a finite sum of iterates of W is strictly superharmonic
there. Multiplication by ε to the power of the layer number absorbs
the off-diagonal blocks. A uniform geometric bound follows.
-/

noncomputable section
namespace Periodic
namespace Extinction

variable {ι : Type} [Fintype ι]

/-- Simultaneously make finitely many products small. -/
private theorem small (s : ι → Prop) (x y : ι → ℝ) (hy : ∀ i, s i → 0 < y i) :
    ∃ ε : ℝ, 0 < ε ∧ ε < 1 ∧ ∀ i, s i → ε * x i < y i := by
  let z (i : ι) := |x i / y i|
  let B := (∑ i, z i) + 2
  have hs : 0 ≤ ∑ i, z i := Finset.sum_nonneg (fun _ _ => abs_nonneg _)
  have hB : 1 < B := by unfold B; linarith
  have hB' : 0 < B := zero_lt_one.trans hB
  refine ⟨B⁻¹, by positivity, inv_lt_one_of_one_lt₀ hB, fun i hi => ?_⟩
  have h : z i ≤ ∑ j, z j := Finset.single_le_sum (f := z)
    (fun _ _ => abs_nonneg _) (Finset.mem_univ i)
  have h' : x i / y i < B :=
    (le_abs_self _).trans_lt (show z i < B by unfold B; linarith)
  rw [inv_mul_eq_div, div_lt_iff₀ hB', mul_comm]
  exact (div_lt_iff₀ (hy i hi)).mp h'

/-- Some power has strict inequality throughout the specified set. -/
private theorem strictPower (D : ι → ι → ℝ) (W : ι → ℝ) (s : ι → Prop)
    (hD : ∀ i j, 0 ≤ D i j) (hle : mat D W ≤ W)
    (hclosed : ∀ i j, s i → 0 < D i j → s j)
    (hstrict : ∀ S : Set ι, S.Nonempty → (∀ i ∈ S, s i) →
      (∀ i ∈ S, ∀ j, 0 < D i j → j ∈ S) → ∃ i ∈ S, mat D W i < W i) :
    ∃ n : ℕ, 0 < n ∧ ∀ i, s i → (Mixing.lin D ^ n) W i < W i := by
  let f (n : ℕ) := (Mixing.lin D ^ n) W
  have hanti : Antitone f := by
    apply antitone_nat_of_succ_le
    intro n
    unfold f
    rw [pow_succ, Module.End.mul_apply]
    exact Mixing.pow_mono (Mixing.lin_mono hD) n hle
  have hb (n : ℕ) : f n ≤ W := hanti (Nat.zero_le n)
  have hrec (n : ℕ) : f (n+1) = mat D (f n) := by
    unfold f
    rw [pow_succ', Module.End.mul_apply]
    rfl
  let S : Set ι := {i | s i ∧ ∀ n, f n i = W i}
  have hS : ¬ S.Nonempty := by
    intro hne
    have hc : ∀ i ∈ S, ∀ j, 0 < D i j → j ∈ S := by
      intro i hi j hj
      refine ⟨hclosed i j hi.1 hj, fun n => ?_⟩
      by_contra h
      have hlt := (hb n j).lt_of_ne h
      have htt : mat D (f n) i < mat D W i :=
        Finset.sum_lt_sum
          (fun k _ => mul_le_mul_of_nonneg_left (hb n k) (hD i k))
          ⟨j, Finset.mem_univ j, mul_lt_mul_of_pos_left hlt hj⟩
      rw [← hrec, hi.2] at htt
      exact htt.not_ge (hle i)
    obtain ⟨i, hi, hlt⟩ := hstrict S hne (fun _ h => h.1) hc
    have he := hi.2 1
    rw [hrec 0] at he
    exact hlt.ne he
  have hex (i : ι) : ∃ n, s i → f n i < W i := by
    by_cases hi : s i
    · have h : ¬ ∀ n, f n i = W i := fun he => hS ⟨i, hi, he⟩
      obtain ⟨n, hn⟩ := not_forall.mp h
      exact ⟨n, fun _ => (hb n i).lt_of_ne hn⟩
    · exact ⟨0, fun h => (hi h).elim⟩
  choose k hk using hex
  refine ⟨Finset.univ.sup k + 1, Nat.succ_pos _, fun i hi => ?_⟩
  have hl : k i ≤ Finset.univ.sup k := Finset.le_sup (Finset.mem_univ i)
  exact (hanti (hl.trans (Nat.le_succ _)) i).trans_lt (hk i hi)

/-- Sum a finite orbit to turn strict decay at a common power into one-step decay. -/
private theorem strictWeight (D : ι → ι → ℝ) (W : ι → ℝ) (s : ι → Prop)
    (hD : ∀ i j, 0 ≤ D i j) (hw : ∀ i, 0 < W i)
    (n : ℕ) (hn : 0 < n) (hd : ∀ i, s i → (Mixing.lin D ^ n) W i < W i) :
    ∃ P : ι → ℝ, (∀ i, 0 < P i) ∧ ∀ i, s i → mat D P i < P i := by
  let f (k : ℕ) := (Mixing.lin D ^ k) W
  let P := ∑ k ∈ Finset.range n, f k
  refine ⟨P, fun i => ?_, fun i hi => ?_⟩
  · unfold P
    rw [Finset.sum_apply]
    have hpos (k : ℕ) : 0 ≤ f k :=
      (map_zero _).symm.le.trans (Mixing.pow_mono (Mixing.lin_mono hD) k
        (show 0 ≤ W from fun i => (hw i).le))
    exact (show 0 < f 0 i from hw i).trans_le
      (Finset.single_le_sum (fun k _ => hpos k i) (Finset.mem_range.mpr hn))
  · have he : P - Mixing.lin D P = W - f n := by
      unfold P
      rw [map_sum, ← Finset.sum_sub_distrib]
      have hstep (k : ℕ) : Mixing.lin D (f k) = f (k+1) := by
        unfold f
        rw [pow_succ', Module.End.mul_apply]
      simp only [hstep, Finset.sum_range_sub']
      rfl
    have h : P i - mat D P i = W i - f n i := congrFun he i
    exact sub_pos.mp (h.symm ▸ (sub_pos.mpr (hd i hi) : 0 < W i - f n i))

/-- The part that preserves the layer number. -/
def diag (level : ι → ℕ) (M : ι → ι → ℝ) (i j : ι) : ℝ :=
  if level j = level i then M i j else 0

private theorem upperWeight (level : ι → ℕ) (M : ι → ι → ℝ) (P : ι → ℝ)
    (s : ι → Prop) (hM : ∀ i j, 0 ≤ M i j)
    (htri : ∀ i j, level j < level i → M i j = 0) (hp : ∀ i, 0 < P i)
    (hd : ∀ i, s i → mat (diag level M) P i < P i) :
    ∃ z : ι → ℝ, (∀ i, 0 < z i) ∧ ∀ i, s i → mat M z i < z i := by
  let D := diag level M
  obtain ⟨ε, hε, hε', hsmall⟩ := small s (mat M P) (fun i => P i - mat D P i)
    (fun i hi => sub_pos.mpr (hd i hi))
  let z (i : ι) := ε ^ level i * P i
  refine ⟨z, fun i => mul_pos (pow_pos hε _) (hp i), fun i hi => ?_⟩
  calc
    mat M z i ≤ ε ^ level i * (mat D P i + ε * mat M P i) := by
      simp only [mat, Finset.mul_sum, ← Finset.sum_add_distrib]
      apply Finset.sum_le_sum
      intro j _
      rcases lt_trichotomy (level j) (level i) with h | h | h
      · simp [D, diag, h.ne, htri i j h]
      · have hh := mul_nonneg hε.le (mul_nonneg (hM i j) (hp j).le)
        simp only [z, D, diag, h]
        rw [mul_left_comm]
        exact mul_le_mul_of_nonneg_left (le_add_of_nonneg_right hh) (pow_nonneg hε.le _)
      · have hh := pow_le_pow_of_le_one hε.le hε'.le (show level i + 1 ≤ level j from h)
        rw [pow_succ] at hh
        simp only [z, D, diag, if_neg h.ne', zero_mul, zero_add]
        calc
          _ ≤ M i j * ((ε ^ level i * ε) * P j) :=
            mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hh (hp j).le) (hM i j)
          _ = _ := by ring
    _ < z i := mul_lt_mul_of_pos_left
      (by have h := hsmall i hi; linarith only [h]) (pow_pos hε _)

/-- Uniform geometric comparison on a closed set. -/
private theorem decay (M : ι → ι → ℝ) (z : ι → ℝ) (s : ι → Prop)
    (hM : ∀ i j, 0 ≤ M i j) (hz : ∀ i, 0 < z i)
    (hc : ∀ i j, s i → 0 < M i j → s j)
    (hdec : ∀ i, s i → mat M z i < z i) :
    ∃ N₀ : ℕ, ∀ N ≥ N₀, ∀ i, s i → ((mat M)^[N] (fun _ => 1)) i ≤ 1/2 := by
  obtain ⟨δ, hδ, hδ', hd⟩ := small s z (fun i => z i - mat M z i)
    (fun i hi => sub_pos.mpr (hdec i hi))
  obtain ⟨c, hc₀, _, hc'⟩ := small s (fun _ => 1) z (fun i _ => hz i)
  let r := 1 - δ
  have hr : 0 < r := sub_pos.mpr hδ'
  have hr' : r < 1 := sub_lt_self _ hδ
  have hb (n : ℕ) (i : ι) (hi : s i) : c * orbit M n i ≤ r ^ n * z i := by
    induction n generalizing i with
    | zero => simpa [orbit] using (hc' i hi).le
    | succ n ih =>
      calc
        c * orbit M (n+1) i ≤ r ^ n * mat M z i := by
          rw [orbit]
          simp only [mat, Finset.mul_sum]
          apply Finset.sum_le_sum
          intro j _
          rcases (hM i j).eq_or_lt with hj | hj
          · simp [← hj]
          · rw [mul_left_comm, mul_left_comm (r ^ n)]
            exact mul_le_mul_of_nonneg_left (ih j (hc i j hi hj)) hj.le
        _ ≤ r ^ (n+1) * z i := by
          rw [pow_succ, mul_assoc]
          apply mul_le_mul_of_nonneg_left _ (pow_nonneg hr.le _)
          unfold r
          linarith only [hd i hi]
  obtain ⟨ε, hε, _, hu⟩ := small s z (fun _ => c/2) (fun _ _ => by positivity)
  obtain ⟨N₀, hN₀⟩ := exists_pow_lt_of_lt_one hε hr'
  refine ⟨N₀, fun N hN i hi => ?_⟩
  rw [mat_iter]
  apply le_of_mul_le_mul_left _ hc₀
  calc
    _ ≤ r ^ N * z i := hb N i hi
    _ ≤ ε * z i := mul_le_mul_of_nonneg_right
      ((pow_le_pow_of_le_one hr.le hr'.le hN).trans hN₀.le) (hz i).le
    _ ≤ c * (1/2) := by simpa only [mul_one_div] using (hu i hi).le

end Extinction

/-- On layers with at least three holes, every sufficiently high power
has row sums at most one half. -/
theorem extinction {m : ℕ} (M : State m → State m → ℝ) (W : State m → ℝ)
    (hM : ∀ i j, 0 ≤ M i j)
    (htri : ∀ i j : State m, j.val.card < i.val.card → M i j = 0)
    (hw : ∀ i, 0 < W i)
    (hle : ∀ i : State m, (∑ j : State m, if j.val.card = i.val.card then M i j * W j else 0) ≤ W i)
    (hstrict : ∀ S : Set (State m), S.Nonempty → (∀ i ∈ S, 3 ≤ i.val.card) →
      (∀ i ∈ S, ∀ j : State m, j.val.card = i.val.card → 0 < M i j → j ∈ S) →
      ∃ i ∈ S, (∑ j : State m, if j.val.card = i.val.card then M i j * W j else 0) < W i) :
    ∃ N₀ : ℕ, ∀ N ≥ N₀, ∀ i : State m, 3 ≤ i.val.card →
      ((mat M)^[N] (fun _ => 1)) i ≤ 1/2 := by
  let level := fun i : State m => i.val.card
  let D := Extinction.diag level M
  let s := fun i => 3 ≤ level i
  have hD (i j : State m) : 0 ≤ D i j := by
    unfold D Extinction.diag
    split
    · exact hM i j
    · exact le_rfl
  have he (i : State m) : mat D W i =
      ∑ j : State m, if j.val.card = i.val.card then M i j * W j else 0 := by
    simp only [mat, D, Extinction.diag, level, ite_mul, zero_mul]
  have hle' : mat D W ≤ W := fun i => (he i).le.trans (hle i)
  have hs (i j : State m) (h : 0 < D i j) : level j = level i ∧ 0 < M i j := by
    unfold D Extinction.diag at h
    split at h
    · exact ⟨by assumption, h⟩
    · exact (lt_irrefl _ h).elim
  have hclosed : ∀ i j, s i → 0 < D i j → s j :=
    fun i j hi h => hi.trans (hs i j h).1.ge
  have hstrict' : ∀ S : Set (State m), S.Nonempty → (∀ i ∈ S, s i) →
      (∀ i ∈ S, ∀ j, 0 < D i j → j ∈ S) → ∃ i ∈ S, mat D W i < W i := by
    intro S hne hsub hc
    obtain ⟨i, hi, hlt⟩ := hstrict S hne hsub (fun i hi j hj h => hc i hi j
      (by simpa [D, Extinction.diag, level, hj] using h))
    exact ⟨i, hi, (he i).trans_lt hlt⟩
  obtain ⟨n, hn, hd⟩ := Extinction.strictPower D W s hD hle' hclosed hstrict'
  obtain ⟨P, hp, hP⟩ := Extinction.strictWeight D W s hD hw n hn hd
  obtain ⟨z, hz, hdec⟩ := Extinction.upperWeight level M P s hM htri hp hP
  apply Extinction.decay M z s hM hz _ hdec
  intro i j hi h
  exact hi.trans (le_of_not_gt (fun hlt => h.ne' (htri i j hlt)))

end Periodic
