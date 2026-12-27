import Defs

/-!
# Counting functions by occupied residues

A policy outside the occupied residues is irrelevant. For a nonempty word, its
observable table splits uniquely into a bit for each occupied residue and a
table on the image of the transition. Different selections of the first bits
remain distinguishable even if their images are equal.

At the full set of residues the classification on signed integers identifies
observable tables with the output functions themselves.
-/
noncomputable section
namespace Periodic
namespace Counting

variable {q : ℕ}

def addr {S : Finset (Fin q)} (s : S) : ℤ := s.val.val

private theorem addr_inj (S : Finset (Fin q)) : Function.Injective (addr (S := S)) := by
  intro a b h
  apply Subtype.ext
  apply Fin.ext
  exact Int.ofNat_inj.mp h

/-- The observable tables on a set of occupied residues. -/
def Table (S : Finset (Fin q)) (k : ℕ) :=
  {t : S → Bits // ∃ w : Program, w.length = k ∧ ∀ i : S, trace q w (addr i) = t i}

private def ofWord (S : Finset (Fin q)) {k : ℕ} (w : Program) (hk : w.length = k) :
    Table S k := ⟨fun i => trace q w (addr i), w, hk, fun _ => rfl⟩

private theorem card_zero (S : Finset (Fin q)) : Nat.card (Table S 0) = 1 := by
  apply Nat.card_eq_one_iff_exists.mpr
  refine ⟨ofWord S [] rfl, ?_⟩
  rintro ⟨t,w,hw,ht⟩
  obtain rfl := List.length_eq_zero_iff.mp hw
  exact Subtype.ext (funext fun i => (ht i).symm)

variable {S : Finset (Fin q)}

private def dest (f : S → Bool) (i : S) : succSet S f :=
  ⟨go q i.val (f i), Finset.mem_image.mpr ⟨i,Finset.mem_univ _,rfl⟩⟩

private theorem dest_onto (f : S → Bool) : Function.Surjective (dest f) := by
  intro y
  obtain ⟨i,_,hi⟩ := Finset.mem_image.mp y.property
  exact ⟨i, Subtype.ext hi⟩

private theorem addr_dest (f : S → Bool) (i : S) :
    addr (dest f i) = step q (addr i) (f i) := by
  change (((2*i.val.val + (f i).toNat) % q : ℕ) : ℤ) = _
  unfold addr step
  cases f i <;> simp [digit,Int.natCast_emod]

variable {k : ℕ}

/-- Restrict the first policy to S and count the continuation only once at a
residue where several incoming trajectories meet. -/
private def combine (x : Σ f : S → Bool, Table (succSet S f) k) : Table S (k+1) := by
  refine ⟨fun i => x.1 i :: x.2.val (dest x.1 i), ?_⟩
  let p : Policy := Function.extend addr x.1 (fun _ => false)
  have hp (i : S) : p (addr i) = x.1 i :=
    (addr_inj S).extend_apply _ _ _
  obtain ⟨w,hw,ht⟩ := x.2.property
  refine ⟨p :: w, by rw [List.length_cons,hw], ?_⟩
  intro i
  rw [trace,hp,← addr_dest,ht]

private theorem combine_bij (S : Finset (Fin q)) (k : ℕ) :
    Function.Bijective (combine (S := S) (k := k)) := by
  constructor
  · rintro ⟨a,t⟩ ⟨b,u⟩ he
    have cols (i : S) : a i :: t.val (dest a i) = b i :: u.val (dest b i) :=
      congrFun (congrArg Subtype.val he) i
    have h : a = b := funext fun i => (List.cons.inj (cols i)).1
    subst b
    have tu : t = u := by
      apply Subtype.ext
      funext j
      obtain ⟨i,rfl⟩ := dest_onto a j
      exact (List.cons.inj (cols i)).2
    subst u
    rfl
  · rintro ⟨v,w,hw,hv⟩
    cases w with
    | nil => simp at hw
    | cons p w =>
      let a : S → Bool := fun i => p (addr i)
      have hw' : w.length = k := Nat.succ.inj hw
      refine ⟨⟨a,ofWord (succSet S a) w hw'⟩,?_⟩
      apply Subtype.ext
      funext i
      change a i :: trace q w (addr (dest a i)) = v i
      rw [addr_dest,← hv]
      rfl

def splitTable (S : Finset (Fin q)) (k : ℕ) :
    Table S (k+1) ≃ (Σ f : S → Bool, Table (succSet S f) k) :=
  (Equiv.ofBijective _ (combine_bij S k)).symm

theorem count_table (S : Finset (Fin q)) (k : ℕ) :
    Finite (Table S k) ∧ Nat.card (Table S k) = num q k S := by
  induction k generalizing S with
  | zero =>
    have h := card_zero S
    exact ⟨Nat.finite_of_card_ne_zero (by rw [h]; decide), by rw [h,num]⟩
  | succ k ih =>
    letI : ∀ f : S → Bool, Finite (Table (succSet S f) k) := fun f => (ih _).1
    letI : ∀ f : S → Bool, Fintype (Table (succSet S f) k) := fun _ => Fintype.ofFinite _
    refine ⟨Finite.of_equiv _ (splitTable S k).symm, ?_⟩
    rw [Nat.card_congr (splitTable S k), Nat.card_sigma, num]
    apply Finset.sum_congr rfl
    intro f _
    exact (ih (succSet S f)).2

/-- Values of all programs of the specified length on the entire signed domain. -/
def Outputs (q k : ℕ) := {F : ℤ → ℤ // ∃ w : Program, w.length = k ∧ run q w = F}

private abbrev full (q : ℕ) : Finset (Fin q) := Finset.univ

private theorem addr_start (s : Start q) : ∃ i : full q, addr i = s.val := by
  rcases s with ⟨z,hz,hq⟩
  refine ⟨⟨⟨z.toNat,by omega⟩,Finset.mem_univ _⟩,?_⟩
  exact Int.toNat_of_nonneg hz

private theorem run_eq_iff (hq : 0 < q) (u v : Program) (hu : u.length = k)
    (hv : v.length = k) :
    run q u = run q v ↔ ofWord (full q) u hu = ofWord (full q) v hv := by
  have C := classify (q := (q : ℤ)) (by omega) u v (hu.trans hv.symm)
  constructor
  · intro h
    apply Subtype.ext
    funext i
    have hi : i.val.val < q := i.val.isLt
    exact C.mp (congrFun h) ⟨addr i,by unfold addr; omega⟩
  · intro h
    apply funext
    apply C.mpr
    intro s
    obtain ⟨i,hi⟩ := addr_start s
    rw [← hi]
    exact congrFun (congrArg Subtype.val h) i

private def encode (f : Outputs q k) : Table (full q) k :=
  ofWord (full q) f.property.choose f.property.choose_spec.1

private theorem encode_run (hq : 0 < q) (w : Program) (hw : w.length = k) :
    encode (q := q) (k := k) ⟨run q w,w,hw,rfl⟩ = ofWord (full q) w hw := by
  let f : Outputs q k := ⟨run q w,w,hw,rfl⟩
  exact (run_eq_iff hq _ _ f.property.choose_spec.1 hw).mp f.property.choose_spec.2

def outputsEquiv (hq : 0 < q) (k : ℕ) : Outputs q k ≃ Table (full q) k := by
  apply Equiv.ofBijective encode
  constructor
  · intro a b h
    apply Subtype.ext
    have ha := a.property.choose_spec
    have hb := b.property.choose_spec
    exact ha.2.symm.trans (((run_eq_iff hq _ _ ha.1 hb.1).mpr h).trans hb.2)
  · rintro ⟨t,w,hw,ht⟩
    refine ⟨⟨run q w,w,hw,rfl⟩,?_⟩
    rw [encode_run hq w hw]
    exact Subtype.ext (funext ht)

theorem finite_outputs (hq : 0 < q) (k : ℕ) : Finite (Outputs q k) := by
  haveI := (count_table (full q) k).1
  exact Finite.of_equiv _ (outputsEquiv hq k).symm

theorem count_outputs (hq : 0 < q) (k : ℕ) :
    Nat.card {F : ℤ → ℤ // ∃ w : Program, w.length = k ∧ run q w = F} =
      num q k Finset.univ :=
  (Nat.card_congr (outputsEquiv hq k)).trans (count_table (full q) k).2

end Counting
end Periodic

#print axioms Periodic.Counting.count_outputs
