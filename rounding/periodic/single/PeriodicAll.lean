import Mathlib.SetTheory.Cardinal.Finite
import Mathlib.Data.Fintype.Pi
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.Powerset
import Mathlib.Algebra.BigOperators.Group.Finset.Pi
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.GCongr
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.LinearAlgebra.FiniteDimensional.Basic
import Mathlib.Analysis.NormedSpace.FunctionSeries
import Mathlib.Topology.Order.IntermediateValue

/- All local proofs bundled into one file. Lean 4.22.0 and Mathlib v4.22.0. -/

/- ================== Periodic.lean ================== -/
/-!
Uniform binary nearest rounding with arbitrary periodic ties.
No external library is required. Inputs and decision indices may be negative.
A policy maps a residue class in [0,q) to a bit. Only those entries are used.
Lists run from coarsest to finest; the rounded function runs right to left.
-/
namespace Periodic
abbrev Policy := Int → Bool
abbrev Program := List Policy
abbrev Bits := List Bool

def digit (b : Bool) : Int := if b then 1 else 0
def half (q : Int) (p : Policy) (x : Int) :=
  let j := x / 2
  if x % 2 = 0 ∨ p (j % q) = true then j else j + 1
def step (q s : Int) (b : Bool) := (2*s + digit b) % q
def edge (q : Int) (p : Policy) (y : Int) := 2*y + digit (p (y % q))
def run (q : Int) : Program → Int → Int
  | [], x => x
  | p::w, x => half q p (run q w x)
def cut (q : Int) : Program → Int → Int
  | [], y => y
  | p::w, y => cut q w (edge q p y)
def trace (q : Int) : Program → Int → Bits
  | [], _ => []
  | p::w, s => p s :: trace q w (step q s (p s))
def evaluate : Bits → Int → Int
  | [], z => z
  | b::w, z => evaluate w (2*z+digit b)

theorem half_le (q : Int) (p : Policy) (x y : Int) :
    half q p x ≤ y ↔ x ≤ edge q p y := by
  by_cases h : x/2 = y
  · unfold half edge
    dsimp only
    rw [h]
    cases p (y % q) <;> simp [digit]
    · split <;> omega
    · omega
  · have b : 0 ≤ digit (p (y % q)) ∧ digit (p (y % q)) ≤ 1 := by
      cases p (y % q) <;> decide
    unfold half edge
    dsimp only
    split <;> omega

theorem run_le (q : Int) (w : Program) (x y : Int) :
    run q w x ≤ y ↔ x ≤ cut q w y := by
  induction w generalizing y with
  | nil => rfl
  | cons p w ih => rw [run,cut,half_le,ih]

theorem step_edge (q : Int) (p : Policy) (y : Int) :
    edge q p y % q = step q (y%q) (p (y%q)) := by
  unfold edge step
  rw [Int.add_emod,Int.add_emod (2*(y%q)),Int.mul_emod 2 y,Int.mul_emod 2 (y%q)]
  simp only [Int.emod_emod]

theorem trace_evaluates (q : Int) (w : Program) (y : Int) :
    cut q w y = evaluate (trace q w (y % q)) y := by
  induction w generalizing y with
  | nil => rfl
  | cons p w ih =>
    rw [cut,ih,step_edge,trace,evaluate,edge]

theorem trace_length (q : Int) (w : Program) (s : Int) :
    (trace q w s).length = w.length := by
  induction w generalizing s with
  | nil => rfl
  | cons p w ih => simp [trace,ih]

theorem evaluate_injective (u v : Bits) (x y : Int)
    (e : u.length = v.length) (h : evaluate u x = evaluate v y) :
    u = v ∧ x = y := by
  induction u generalizing v x y with
  | nil => cases v with
    | nil => exact ⟨rfl,h⟩
    | cons b v => simp at e
  | cons a u ih =>
    cases v with
    | nil => simp at e
    | cons b v =>
      simp only [List.length_cons,Nat.succ.injEq] at e
      rw [evaluate,evaluate] at h
      obtain ⟨rfl,g⟩ := ih v _ _ e h
      cases a <;> cases b <;> simp [digit] at g ⊢ <;> omega

theorem cuts_eq (q : Int) (u v : Program) :
    (∀ x, run q u x = run q v x) ↔ ∀ y, cut q u y = cut q v y := by
  constructor
  · intro ok y
    have h (x : Int) : x ≤ cut q u y ↔ x ≤ cut q v y := by
      rw [← run_le,← run_le,ok]
    exact Int.le_antisymm ((h _).mp (Int.le_refl _)) ((h _).mpr (Int.le_refl _))
  · intro ok x
    have h (y : Int) : run q u x ≤ y ↔ run q v x ≤ y := by
      rw [run_le,run_le,ok]
    exact Int.le_antisymm ((h _).mpr (Int.le_refl _)) ((h _).mp (Int.le_refl _))

abbrev Start (q : Int) := {x : Int // 0 ≤ x ∧ x < q}

theorem classify {q : Int} (hq : 0 < q) (u v : Program) (h : u.length = v.length) :
    (∀ x, run q u x = run q v x) ↔
      ∀ s : Start q, trace q u s.val = trace q v s.val := by
  rw [cuts_eq]
  constructor
  · intro eq s
    have hd := eq s.val
    rw [trace_evaluates,trace_evaluates, Int.emod_eq_of_lt s.property.1 s.property.2] at hd
    exact (evaluate_injective _ _ _ _ (by rw [trace_length,trace_length,h]) hd).1
  · intro ok y
    let s : Start q := ⟨y%q,Int.emod_nonneg y (by omega),Int.emod_lt_of_pos y hq⟩
    have hit : trace q u (y%q) = trace q v (y%q) := ok s
    rw [trace_evaluates,trace_evaluates,hit]

/- A column gives the next desired bit for every initial trajectory.
   Coherence only tests pairs currently in the same state. -/
variable {I : Type}
abbrev Columns (I : Type) := List (I → Bool)
def move (q : Int) (s : I → Int) (b : I → Bool) := fun i => step q (s i) (b i)
def coherent (q : Int) : Columns I → (I → Int) → Prop
  | [], _ => True
  | b::bs, s => (∀ i j, s i = s j → b i = b j) ∧ coherent q bs (move q s b)

def matchesRows (q : Int) (bs : Columns I) (s : I → Int) (w : Program) :=
  w.length = bs.length ∧ ∀ i, trace q w (s i) = bs.map (fun b => b i)

theorem realizable (q : Int) (bs : Columns I) (s : I → Int) :
    (∃ w, matchesRows q bs s w) ↔ coherent q bs s := by
  induction bs generalizing s with
  | nil =>
    constructor
    · intro _; trivial
    · intro _; exact ⟨[],rfl,fun _ => rfl⟩
  | cons b bs ih =>
    rw [coherent,← ih]
    constructor
    · rintro ⟨w,e,h⟩
      cases w with
      | nil => simp at e
      | cons p w =>
        simp only [List.length_cons,Nat.succ.injEq] at e
        have head (i : I) : p (s i) = b i := by
          have hi := h i
          rw [trace,List.map_cons] at hi
          exact (List.cons.inj hi).1
        constructor
        · intro i j hx
          rw [← head i,← head j,hx]
        · refine ⟨w,e,?_⟩
          intro i
          have hi := h i
          rw [trace,List.map_cons,head i] at hi
          exact (List.cons.inj hi).2
    · rintro ⟨valid,w,e,h⟩
      classical
      let p : Policy := fun x => decide (∃ i, s i = x ∧ b i = true)
      have head (i : I) : p (s i) = b i := by
        apply Bool.eq_iff_iff.mpr
        change decide (∃ j, s j = s i ∧ b j = true) = true ↔ _
        rw [decide_eq_true_iff]
        constructor
        · rintro ⟨j,hj,hit⟩
          exact (valid j i hj).symm.trans hit
        · intro hit; exact ⟨i,rfl,hit⟩
      refine ⟨p::w,by simp [e],?_⟩
      intro i
      rw [trace,head,List.map_cons]
      exact congrArg (List.cons (b i)) (h i)

theorem distinct {q : Int} (hq : 0 < q) (bs cs : Columns (Start q))
    (u v : Program) (hu : matchesRows q bs Subtype.val u)
    (hv : matchesRows q cs Subtype.val v) (len : bs.length = cs.length) :
    (∀ x, run q u x = run q v x) ↔ bs = cs := by
  rw [classify hq u v (by rw [hu.1,hv.1,len])]
  simp only [hu.2,hv.2]
  clear hu hv
  constructor
  · intro hit
    induction bs generalizing cs with
    | nil => cases cs <;> simp_all
    | cons b bs ih =>
      cases cs with
      | nil => simp at len
      | cons c cs =>
        simp only [List.length_cons,Nat.succ.injEq] at len
        simp only [List.map_cons,List.cons.injEq] at hit
        have hh : b = c := funext (fun i => (hit i).1)
        rw [hh,ih cs len (fun i => (hit i).2)]
  · intro e; rw [e]; exact fun _ => rfl

#print axioms classify
#print axioms realizable
#print axioms distinct

/- Closed count recurrence for the four-residue case. A state stores the
   occupied residues. A table with a bit set in an unoccupied place is
   redundant, so we count only tables with zero there. -/
namespace Four
abbrev Mask := Bool × Bool × Bool × Bool
def all : Mask := (true,true,true,true)
def none : Mask := (false,false,false,false)
def usable (s b : Mask) : Bool :=
  (!b.1 || s.1) && (!b.2.1 || s.2.1) && (!b.2.2.1 || s.2.2.1) && (!b.2.2.2 || s.2.2.2)
def targets (s b : Mask) : Mask :=
  ((s.1 && !b.1) || (s.2.2.1 && !b.2.2.1), (s.1 && b.1) || (s.2.2.1 && b.2.2.1),
   (s.2.1 && !b.2.1) || (s.2.2.2 && !b.2.2.2), (s.2.1 && b.2.1) || (s.2.2.2 && b.2.2.2))
def both (g : Bool → Int) := g false + g true
def advance (f : Mask → Int) (s : Mask) : Int :=
  both fun a => both fun b => both fun c => both fun d =>
    if usable s (a,b,c,d) then f (targets s (a,b,c,d)) else 0

def count : Nat → Mask → Int
  | 0, _ => 1
  | n+1, s => advance (count n) s

structure Profile where
  full : Int
  three : Int
  split : Int
  together : Int
  one : Int
  empty : Int

def lift (v : Profile) (s : Mask) : Int :=
  let a := s.1 && s.2.2.1
  let b := s.2.1 && s.2.2.2
  let c := s.1 || s.2.2.1
  let d := s.2.1 || s.2.2.2
  if a && b then v.full
  else if (a && d) || (b && c) then v.three
  else if c && d then v.split
  else if a || b then v.together
  else if c || d then v.one
  else v.empty

def next (v : Profile) : Profile :=
  ⟨4*v.full + 8*v.three + 2*v.split + 2*v.together,
   4*v.three + 2*v.split + 2*v.together,
   2*v.split + 2*v.together, 2*v.split + 2*v.one,
   2*v.one, v.empty⟩

theorem collapse (v : Profile) (s : Mask) :
    advance (lift v) s = lift (next v) s := by
  rcases s with ⟨a,b,c,d⟩
  cases a <;> cases b <;> cases c <;> cases d <;>
    simp [advance,both,usable,targets,lift,next] <;> omega

def iterate : Nat → Profile
  | 0 => ⟨1,1,1,1,1,1⟩
  | n+1 => next (iterate n)
theorem count_profile (k : Nat) : count k = lift (iterate k) := by
  induction k with
  | zero =>
    funext s
    rcases s with ⟨a,b,c,d⟩
    cases a <;> cases b <;> cases c <;> cases d <;> rfl
  | succ k ih =>
    funext s
    rw [count,ih,collapse]; rfl

def number (k : Nat) : Int := count k all

theorem number_eq (k : Nat) : number k = (iterate k).full := by
  rw [number,count_profile]; rfl

theorem recurrence (n : Nat) :
    number (n+5) + 48 * number (n+3) + 128 * number n =
    12 * number (n+4) + 56 * number (n+2) + 64 * number (n+1) := by
  simp only [number_eq,iterate,next]
  omega

theorem init_values :
    number 0 = 1 ∧ number 1 = 16 ∧ number 2 = 144 ∧ number 3 = 1016 ∧
    number 4 = 6240 ∧ number 5 = 35072 ∧ number 6 = 185408 := by
  simp only [number_eq]
  decide

#print axioms collapse
#print axioms recurrence
#print axioms init_values
end Four

end Periodic

/- ================== Defs.lean ================== -/
namespace Periodic

def go (q : ℕ) (s : Fin q) (a : Bool) : Fin q :=
  ⟨(2*s.val + a.toNat) % q, Nat.mod_lt _ (Nat.zero_lt_of_lt s.isLt)⟩

def succSet {q : ℕ} (S : Finset (Fin q)) (f : S → Bool) : Finset (Fin q) :=
  Finset.univ.image (fun i : S => go q i.val (f i))

def num (q : ℕ) : ℕ → Finset (Fin q) → ℕ
  | 0, _ => 1
  | n+1, S => ∑ f : S → Bool, num q n (succSet S f)

end Periodic

/- ================== Counting.lean ================== -/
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
end

/- ================== Trans.lean ================== -/
namespace Periodic
abbrev Holes (m : ℕ) := Finset (Fin (2*m))

def ways {q : ℕ} (S T : Finset (Fin q)) : ℕ :=
  (Finset.univ.filter (fun f : S → Bool => succSet S f = T)).card

noncomputable def wt (m : ℕ) (H J : Holes m) : ℝ :=
  (ways Hᶜ Jᶜ : ℝ) / (2:ℝ)^m

theorem wt_nn {m : ℕ} (H J : Holes m) : 0 ≤ wt m H J := by
  unfold wt
  positivity

theorem succ_card {q : ℕ} (S : Finset (Fin q)) (f : S → Bool) :
    (succSet S f).card ≤ S.card := by
  unfold succSet
  exact Finset.card_image_le.trans (by simp)

theorem wt_zero {m : ℕ} (H J : Holes m) (hj : J.card < H.card) :
    wt m H J = 0 := by
  have hn (f : (Hᶜ : Holes m) → Bool) : succSet Hᶜ f ≠ Jᶜ := by
    intro h
    have h' := succ_card _ f
    rw [h] at h'
    have ha := Finset.card_compl_add_card H
    have hb := Finset.card_compl_add_card J
    omega
  simp [wt, ways, hn]

noncomputable def mat {ι : Type} [Fintype ι] (t : ι → ι → ℝ) (f : ι → ℝ) (i : ι) : ℝ :=
  ∑ j, t i j * f j

noncomputable def orbit {ι : Type} [Fintype ι] (t : ι → ι → ℝ) : ℕ → ι → ℝ
  | 0 => fun _ => 1
  | n+1 => mat t (orbit t n)

end Periodic

/- ================== Block.lean ================== -/
namespace Periodic
noncomputable section
open Finset
abbrev State (m : ℕ) := { H : Holes m // 2 ≤ H.card }
variable {m : ℕ}
def block (m : ℕ) (i j : State m) : ℝ := wt m i.1 j.1
def scaled (m : ℕ) (ρ : ℝ) (i j : State m) : ℝ := block m i j / ρ

theorem scaled_nn {ρ : ℝ} (hr : 0 < ρ) (i j : State m) :
    0 ≤ scaled m ρ i j := div_nonneg (wt_nn i.1 j.1) hr.le

theorem mat_iter {ι : Type} [Fintype ι] (t : ι → ι → ℝ) (n : ℕ) :
    (mat t)^[n] (fun _ => 1) = orbit t n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [Function.iterate_succ_apply',ih,orbit]
end
end Periodic

/- ================== Diagonal.lean ================== -/
/-!
# Complementation on each diagonal block

Group the inputs into pairs `(i, i+m)`. A single coin at each pair specifies a
permutation sending these inputs to `2i, 2i+1` in one of the two possible orders.
Whenever no collision occurs, the bit assignment on a subset extends uniquely
to such a permutation once we choose coins on the pairs missing from the subset.
-/

namespace Periodic
namespace Diag
variable {m : ℕ}

def lo (i : Fin m) : Fin (2*m) := ⟨i.val, by omega⟩
def hi (i : Fin m) : Fin (2*m) := ⟨i.val + m, by omega⟩
def idx (s : Fin (2*m)) : Fin m :=
  ⟨if s.val < m then s.val else s.val - m, by split <;> omega⟩
def side (s : Fin (2*m)) : Bool := decide (m ≤ s.val)
def out (i : Fin m) (a : Bool) : Fin (2*m) :=
  ⟨2*i.val+a.toNat, by cases a <;> simp; omega⟩

@[simp] theorem idx_lo (i : Fin m) : idx (lo i) = i := by
  ext
  simp [lo, idx]
@[simp] theorem idx_hi (i : Fin m) : idx (hi i) = i := by
  ext
  simp [hi, idx, Nat.not_lt.mpr (Nat.le_add_left m i.val)]
@[simp] theorem side_lo (i : Fin m) : side (lo i) = false := by
  simp [lo, side]
@[simp] theorem side_hi (i : Fin m) : side (hi i) = true := by
  simp [hi, side]
theorem lo_inj : Function.Injective (@lo m) := Function.LeftInverse.injective idx_lo
theorem hi_inj : Function.Injective (@hi m) := Function.LeftInverse.injective idx_hi

theorem lo_or_hi (s : Fin (2*m)) : s = lo (idx s) ∨ s = hi (idx s) := by
  simp only [Fin.ext_iff, lo, hi, idx]
  split <;> omega

theorem go_eq_out (s : Fin (2*m)) (a : Bool) : go (2*m) s a = out (idx s) a := by
  have ha : a.toNat ≤ 1 := by cases a <;> decide
  simp only [Fin.ext_iff, go, out, idx]
  split
  · exact Nat.mod_eq_of_lt (by omega)
  · rw [show 2*s.val + a.toNat = 2*(s.val - m)+a.toNat+2*m by omega, Nat.add_mod_right]
    exact Nat.mod_eq_of_lt (by omega)

@[simp] theorem out_eq_iff {i j : Fin m} {a b : Bool} :
    out i a = out j b ↔ i = j ∧ a = b := by
  cases a <;> cases b <;> simp [Fin.ext_iff, out] <;> omega

theorem input_eq {s t : Fin (2*m)} (h : idx s = idx t) (h' : side s = side t) :
    s = t := by
  rcases lo_or_hi s with hs|hs <;> rcases lo_or_hi t with ht|ht <;>
    rw [hs, ht] at h' ⊢ <;> simp [h] at h' ⊢

/-- Assign complementary bits on the two sides of each input pair. -/
def bit (c : Fin m → Bool) (s : Fin (2*m)) := side s ^^ c (idx s)

def perm (c : Fin m → Bool) (s : Fin (2*m)) := go (2*m) s (bit c s)

theorem perm_inj (c : Fin m → Bool) : Function.Injective (perm c) := by
  intro s t e
  simp only [perm, go_eq_out, out_eq_iff, bit] at e
  apply input_eq e.1
  have h := e.2
  rw [e.1] at h
  exact Bool.xor_left_inj.mp h

theorem perm_compl (c : Fin m → Bool) (S : Holes m) :
    Sᶜ.image (perm c) = (S.image (perm c))ᶜ := by
  ext z
  obtain ⟨s,rfl⟩ := Finite.surjective_of_injective (perm_inj c) z
  simp [Finset.mem_image, (perm_inj c).eq_iff]

theorem perm_restrict (c : Fin m → Bool) (S : Holes m) :
    succSet S (fun i => bit c i.val) = S.image (perm c) := by
  ext y
  simp [succSet, perm, Finset.mem_image]

/-- The indices of the pairs on which the bit assignment is unconstrained. -/
def free (S : Holes m) : Finset (Fin m) := (S.image idx)ᶜ

private abbrev Coins (S T : Holes m) := {c : Fin m → Bool // S.image (perm c) = T}
private abbrev Covers (S T : Holes m) := {f : S → Bool // succSet S f = T}

private def project (S T : Holes m) (c : Coins S T) : Covers S T × (free S → Bool) :=
  (⟨fun i => bit c.val i.val, (perm_restrict c.val S).trans c.property⟩, fun j => c.val j.val)

private theorem project_inj (S T : Holes m) : Function.Injective (project S T) := by
  intro c d h
  apply Subtype.ext
  funext i
  by_cases hi : i ∈ S.image idx
  · obtain ⟨s,hs,rfl⟩ := Finset.mem_image.mp hi
    exact Bool.xor_right_inj.mp
      (congrFun (congrArg Subtype.val (congrArg Prod.fst h)) ⟨s,hs⟩)
  · exact congrFun (congrArg Prod.snd h) ⟨i,Finset.mem_compl.mpr hi⟩

private theorem complementary {a b c d : Bool} (hab : a ≠ b) (hcd : c ≠ d) :
    (a ^^ c) = (b ^^ d) := by
  cases a <;> cases b <;> cases c <;> cases d <;> simp_all

/-- A collision-free assignment uniquely determines the coin on every pair it meets. -/
private theorem factors {S T : Holes m} (he : S.card = T.card)
    (f : S → Bool) (hf : succSet S f = T) :
    Function.FactorsThrough (fun i : S => side i.val ^^ f i) (fun i : S => idx i.val) := by
  have hcard : (succSet S f).card = (Finset.univ : Finset S).card := by rw [hf, ← he]; simp
  have inj : Function.Injective (fun i : S => go (2*m) i.val (f i)) := by
    intro i j hij
    exact Finset.card_image_iff.mp hcard (Finset.mem_univ i) (Finset.mem_univ j) hij
  intro i j hij
  by_cases e : i = j
  · rw [e]
  apply complementary
  · exact fun h => e (Subtype.ext (input_eq hij h))
  · intro h
    apply e
    apply inj
    dsimp only at hij ⊢
    rw [go_eq_out,go_eq_out,hij,h]

private theorem project_surj (S T : Holes m) (he : S.card = T.card) :
    Function.Surjective (project S T) := by
  rintro ⟨⟨f,hf⟩,d⟩
  let e : Fin m → Bool := fun j => if h : j ∈ free S then d ⟨j,h⟩ else false
  let c := Function.extend (fun i : S => idx i.val) (fun i : S => side i.val ^^ f i) e
  have hc (i : S) : c (idx i.val) = (side i.val ^^ f i) :=
    (factors he f hf).extend_apply e i
  have hbits : (fun i : S => bit c i.val) = f := by
    funext i
    simp [bit, hc]
  have hperm : S.image (perm c) = T := by rw [← perm_restrict,hbits,hf]
  refine ⟨⟨c,hperm⟩,Prod.ext (Subtype.ext hbits) ?_⟩
  funext j
  have hj : ¬∃ i : S, idx i.val = j.val := by
    rintro ⟨i,h⟩
    exact Finset.mem_compl.mp j.property (Finset.mem_image.mpr ⟨i.val,i.property,h⟩)
  change c j.val = d j
  unfold c
  rw [Function.extend_apply' _ _ _ hj]
  simp [e, j.property]

def coinCount (S T : Holes m) :=
  (Finset.univ.filter (fun c : Fin m → Bool => S.image (perm c) = T)).card

theorem coinCount_eq (S T : Holes m) (he : S.card = T.card) :
    coinCount S T = ways S T * 2^(free S).card := by
  have h := Fintype.card_congr (Equiv.ofBijective _ ⟨project_inj S T,project_surj S T he⟩)
  rw [Fintype.card_prod, Fintype.card_fun, Fintype.card_bool, Fintype.card_coe] at h
  unfold Coins Covers at h
  rw [Fintype.card_subtype,Fintype.card_subtype] at h
  exact h

theorem coinCount_compl (S T : Holes m) : coinCount Sᶜ Tᶜ = coinCount S T := by
  simp [coinCount,perm_compl]

private def left (S : Holes m) := Finset.univ.filter (fun i : Fin m => lo i ∈ S)
private def right (S : Holes m) := Finset.univ.filter (fun i : Fin m => hi i ∈ S)

private theorem split_pairs (S : Holes m) : S = (left S).image lo ∪ (right S).image hi := by
  ext s
  simp only [Finset.mem_union,Finset.mem_image, left, right, Finset.mem_filter,
    Finset.mem_univ, true_and]
  constructor
  · intro hs
    rcases lo_or_hi s with h|h
    · exact Or.inl ⟨idx s, h ▸ hs, h.symm⟩
    · exact Or.inr ⟨idx s, h ▸ hs, h.symm⟩
  · rintro (⟨i,hi',rfl⟩|⟨i,hi',rfl⟩) <;> exact hi'

private theorem split_card (S : Holes m) : S.card = (left S).card + (right S).card := by
  have hd : Disjoint ((left S).image lo) ((right S).image hi) := by
    apply Finset.disjoint_left.mpr
    intro s hs ht
    obtain ⟨i,_,rfl⟩ := Finset.mem_image.mp hs
    obtain ⟨j,_,h⟩ := Finset.mem_image.mp ht
    have := congrArg side h
    simp at this
  calc
    S.card = ((left S).image lo ∪ (right S).image hi).card := congrArg _ (split_pairs S)
    _ = _ := by rw [Finset.card_union_of_disjoint hd,
      Finset.card_image_of_injective _ lo_inj,Finset.card_image_of_injective _ hi_inj]

private theorem pairs_image (S : Holes m) : S.image idx = left S ∪ right S := by
  calc
    S.image idx = ((left S).image lo ∪ (right S).image hi).image idx :=
      congrArg _ (split_pairs S)
    _ = _ := by simp [Finset.image_union,Finset.image_image, Function.comp_def]

theorem free_card (S : Holes m) : S.card + (free S).card = m + (free Sᶜ).card := by
  have h : free Sᶜ = left S ∩ right S := by
    ext i
    simp [free,pairs_image,left,right]
  have he := Finset.card_compl_add_card (S.image idx)
  rw [Fintype.card_fin, ← show free S = (S.image idx)ᶜ from rfl,
    pairs_image] at he
  rw [h,split_card S, ← Finset.card_union_add_card_inter]
  omega

theorem ways_compl (S T : Holes m) (he : S.card = T.card) :
    ways Sᶜ Tᶜ * 2^S.card = ways S T * 2^m := by
  have he' : Sᶜ.card = Tᶜ.card := by rw [Finset.card_compl,Finset.card_compl,he]
  apply Nat.mul_right_cancel (m := 2^(free S).card) (by positivity)
  calc
    ways Sᶜ Tᶜ * 2^S.card * 2^(free S).card = ways Sᶜ Tᶜ * 2^(m+(free Sᶜ).card) := by
      rw [Nat.mul_assoc, ← pow_add,free_card]
    _ = coinCount Sᶜ Tᶜ * 2^m := by
      rw [coinCount_eq _ _ he', Nat.add_comm, pow_add, Nat.mul_assoc]
    _ = ways S T * 2^m * 2^(free S).card := by
      rw [coinCount_compl,coinCount_eq _ _ he,Nat.mul_right_comm]

end Diag

/-- With the number of holes fixed, the normalized transition coefficient
equals the probability that independent fair bits send `H` onto `J`. -/
theorem diagonal {m : ℕ} (H J : Holes m) (he : H.card = J.card) :
    wt m H J = (ways H J : ℝ) / 2^H.card := by
  rw [wt,div_eq_div_iff (by positivity) (by positivity)]
  exact_mod_cast Diag.ways_compl H J he

end Periodic

#print axioms Periodic.diagonal

/- ================== Low.lean ================== -/
namespace Periodic.Low
open Finset
variable {m : ℕ}
local notation "V" => Fin (2*m)
def twin (x : V) : V := ⟨if x.val < m then x.val + m else x.val - m, by
  have := x.isLt
  split <;> omega⟩

theorem twin_ne (x : V) : twin x ≠ x := by
  have := x.isLt
  intro he
  have h := congrArg Fin.val he
  simp only [twin] at h
  split at h <;> omega

theorem go_val (x : V) (a : Bool) :
    (go _ x a).val = 2*(if x.val < m then x.val else x.val-m)+a.toNat := by
  have := x.isLt
  simp only [go]
  cases a <;> simp only [Bool.toNat_false,Bool.toNat_true] <;> split
  all_goals first | rw [Nat.mod_eq_of_lt (by omega)] | rw [Nat.mod_eq_sub_mod (by omega),Nat.mod_eq_of_lt (by omega)]; omega

theorem go_eq (x y : V) (a b : Bool) :
    go _ y b = go _ x a ↔ b = a ∧ (y = x ∨ y = twin x) := by
  have := x.isLt
  have := y.isLt
  rw [Fin.ext_iff,go_val,go_val,Fin.ext_iff (a := y) (b := x),Fin.ext_iff (a := y) (b := twin x)]
  cases a <;> cases b <;> simp only [twin, Bool.toNat_false, Bool.toNat_true] <;>
    split_ifs <;> simp <;> omega

theorem go_twin (x : V) (a : Bool) : go _ (twin x) a = go _ x a :=
  (go_eq x _ a a).mpr ⟨rfl,Or.inr rfl⟩

theorem fiber (y : V) :
    (univ.filter (fun p : V × Bool => go _ p.1 p.2 = y)).card = 2 := by
  have := y.isLt
  let x : V := ⟨y.val/2,by omega⟩
  let a := decide (y.val%2=1)
  have h : go _ x a = y := by
    rw [Fin.ext_iff,go_val, if_pos (show x.val < m by dsimp [x]; omega)]
    dsimp [x,a]
    by_cases h : y.val%2=1 <;> simp [h] <;> omega
  have he : univ.filter (fun p : V × Bool => go _ p.1 p.2 = y) =
      {(x,a),(twin x,a)} := by
    ext ⟨s,b⟩
    simp only [mem_filter,mem_univ,true_and,← h,go_eq,mem_insert,mem_singleton,
      Prod.mk.injEq]
    tauto
  rw [he,card_pair (by intro e; exact twin_ne x (congrArg Prod.fst e.symm))]

def del (s : V) : Holes m := {s}ᶜ
def full (m : ℕ) : Holes m := univ

theorem mem_del {s x : V} : x ∈ del s ↔ x ≠ s := by simp [del]

def extRow (s : V) (f : del s → Bool) : full m → Bool :=
  fun x => if h : x.val ∈ del s then f ⟨x,h⟩ else f ⟨twin s,mem_del.mpr (twin_ne s)⟩

def rest (s : V) (p : full m → Bool) : del s → Bool :=
  fun x => p ⟨x.val,mem_univ _⟩

theorem ext_image (s : V) (f : del s → Bool) :
    succSet (full m) (extRow s f) = succSet (del s) f := by
  ext j
  simp only [succSet,mem_image,mem_univ,true_and]
  constructor
  · rintro ⟨x,rfl⟩
    by_cases h : x.val ∈ del s
    · exact ⟨⟨x.val,h⟩,by simp [extRow,h]⟩
    · have hx : x.val = s := not_not.mp (mt mem_del.mpr h)
      exact ⟨⟨twin s,mem_del.mpr (twin_ne s)⟩,by simp [extRow,hx,go_twin,mem_del]⟩
  · rintro ⟨x,rfl⟩
    exact ⟨⟨x.val,mem_univ _⟩,by simp [extRow,x.property]⟩

end Periodic.Low

/- ================== Row.lean ================== -/
namespace Periodic.Low
open Finset
variable {m : ℕ}
local notation "V" => Fin (2*m)
def gap (s : V) (f : del s → Bool) := !(f ⟨twin s,mem_del.mpr (twin_ne s)⟩)

theorem gap_miss (s : V) (f : del s → Bool) :
    go _ s (gap s f) ∉ succSet (del s) f := by
  simp only [succSet,mem_image,mem_univ,true_and,go_eq,not_exists]
  intro x he
  have hx : x = ⟨twin s,mem_del.mpr (twin_ne s)⟩ :=
    Subtype.ext (he.2.resolve_left (mem_del.mp x.property))
  subst x
  simpa [gap] using he.1

theorem gap_inv (s : V) (p : full m → Bool) (a : Bool)
    (h : go _ s a ∉ succSet (full m) p) :
    extRow s (rest s p) = p ∧ gap s (rest s p) = a := by
  have hn (x : full m) (hx : x.val = s ∨ x.val = twin s) : p x = !a := by
    have hne : p x ≠ a := by
      intro he
      exact h (mem_image.mpr ⟨x,mem_univ _,(go_eq s _ a _).mpr ⟨he,hx⟩⟩)
    cases a <;> cases hpx : p x <;> simp_all
  have ht := hn ⟨twin s,mem_univ _⟩ (Or.inr rfl)
  constructor
  · funext x
    by_cases hd : x.val ∈ del s
    · simp [extRow,hd,rest]
    · rw [hn x (Or.inl (not_not.mp (mt mem_del.mpr hd)))]
      simp [extRow,hd,rest,ht]
  · simp [gap,rest,ht]

theorem missing_ways (s : V) (J : Holes m) :
    ways (del s) Jᶜ = ways (full m) Jᶜ * (univ.filter (fun a : Bool => go _ s a ∈ J)).card := by
  unfold ways
  rw [← card_product]
  refine card_bij' (fun f _ => (extRow s f,gap s f)) (fun p _ => rest s p.1) ?_ ?_ ?_ ?_
  · intro f h
    have he := (mem_filter.mp h).2
    have hx := gap_miss s f
    rw [he,mem_compl,not_not] at hx
    simp [ext_image,he,hx]
  · rintro ⟨p,a⟩ h
    simp only [mem_product,mem_filter,mem_univ,true_and] at h
    have hi := gap_inv s p a (by rw [h.1,mem_compl,not_not]; exact h.2)
    simp only [mem_filter,mem_univ,true_and]
    rw [← ext_image,hi.1,h.1]
  · intro f _
    funext x
    simp [rest,extRow,x.property]
  · rintro ⟨p,a⟩ h
    simp only [mem_product,mem_filter,mem_univ,true_and] at h
    have hi := gap_inv s p a (by rw [h.1,mem_compl,not_not]; exact h.2)
    exact Prod.ext hi.1 hi.2

theorem twice (J : Holes m) :
    ∑ s : V, (univ.filter (fun a : Bool => go _ s a ∈ J)).card = 2 * J.card := by
  have h := sum_card_fiberwise_eq_card_filter (univ : Finset (V × Bool)) J
    (fun p => go _ p.1 p.2)
  simp only [fiber,sum_const,smul_eq_mul,Nat.mul_comm J.card] at h
  rw [h]
  simp only [card_eq_sum_ones,sum_filter,Fintype.sum_prod_type]

theorem row (J : Holes m) :
    ∑ s : V, wt m {s} J = 2 * J.card * wt m ∅ J := by
  have ee (s : V) : ways ({s} : Holes m)ᶜ Jᶜ =
      ways (full m) Jᶜ * (univ.filter (fun a : Bool => go _ s a ∈ J)).card := missing_ways s J
  simp only [wt,ee,div_eq_mul_inv,← sum_mul,← Nat.cast_sum,← mul_sum,twice,compl_empty,full]
  push_cast
  ring


theorem zero : wt m ∅ ∅ = 1 := by
  rw [diagonal _ _ rfl]
  have hu : ways (∅ : Holes m) ∅ = 1 := by
    have h (f : (∅ : Holes m) → Bool) : succSet ∅ f = ∅ :=
      card_eq_zero.mp (Nat.eq_zero_of_le_zero (succ_card _ f))
    simp [ways,h]
  simp [hu]

theorem one_ways (s y : V) :
    ways {s} {y} = (univ.filter (fun a : Bool => go _ s a ∈ ({y} : Holes m))).card := by
  let i : ({s} : Holes m) := ⟨s,mem_singleton_self _⟩
  have hi (j : ({s} : Holes m)) : j = i := Subtype.ext (mem_singleton.mp j.property)
  have hw (f : ({s} : Holes m) → Bool) : succSet {s} f = {go _ s (f i)} := by
    ext z
    simp only [succSet,mem_image,mem_univ,true_and,mem_singleton]
    constructor
    · rintro ⟨j,rfl⟩
      rw [hi j]
    · intro hz
      exact ⟨i,hz.symm⟩
  unfold ways
  refine card_bij' (fun f _ => f i) (fun a _ _ => a) ?_ ?_ ?_ (fun a _ => rfl)
  · intro f h
    simpa [hw] using h
  · intro a h
    simpa [hw] using h
  · intro f _
    funext x
    exact congrArg f (hi x).symm

theorem single (y : V) : wt m ∅ {y} = 1/2 := by
  have h := row ({y} : Holes m)
  have hw (s : V) : wt m {s} {y} =
      ((univ.filter (fun a : Bool => go _ s a ∈ ({y} : Holes m))).card : ℝ) / 2 := by
    rw [diagonal _ _ (by simp),one_ways]
    simp
  simp only [hw,div_eq_mul_inv,← sum_mul,← Nat.cast_sum,twice,card_singleton] at h
  norm_num at h
  linarith


end Periodic.Low

/- ================== Tail.lean ================== -/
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
end

/- ================== Normalize.lean ================== -/
namespace Periodic
noncomputable section
open Finset

/-- Number of extensionally distinct functions on all integers, at length k. -/
def N (q k : ℕ) : ℕ :=
  Nat.card {F : ℤ → ℤ // ∃ w : Program, w.length = k ∧ run q w = F}

def u (q k : ℕ) : ℝ := (N q k : ℝ) / ((2 : ℝ)^(q / 2))^k

variable {m : ℕ}

theorem num_rec (H : Holes m) (n : ℕ) :
    num (2*m) (n+1) Hᶜ = ∑ J : Holes m, ways Hᶜ Jᶜ * num (2*m) n Jᶜ := by
  rw [num, ← sum_fiberwise univ (fun f : (Hᶜ : Holes m) → Bool => (succSet Hᶜ f)ᶜ)]
  refine sum_congr rfl fun J _ => ?_
  have he (f : (Hᶜ : Holes m) → Bool) : (succSet Hᶜ f)ᶜ = J ↔ succSet Hᶜ f = Jᶜ :=
    by
      constructor <;> intro h
      · rw [← h,compl_compl]
      · rw [h,compl_compl]
  simp only [he,ways]
  rw [← smul_eq_mul _ (num (2*m) n Jᶜ),← sum_const]
  exact sum_congr rfl fun i hi => by rw [(mem_filter.mp hi).2]

theorem norm_num_orbit (n : ℕ) (H : Holes m) :
    (num (2*m) n Hᶜ : ℝ) / ((2:ℝ)^m)^n = orbit (wt m) n H := by
  induction n generalizing H with
  | zero => simp [orbit,num]
  | succ n ih =>
    rw [num_rec,orbit,mat,pow_succ,Nat.cast_sum,div_eq_mul_inv,sum_mul]
    refine sum_congr rfl fun J _ => ?_
    rw [← ih,wt,Nat.cast_mul]
    ring

theorem u_orbit (hm : 2 ≤ m) (n : ℕ) : u (2*m) n = orbit (wt m) n ∅ := by
  rw [u,N,Counting.count_outputs (by omega),Nat.mul_div_cancel_left _ (by decide),
    ← norm_num_orbit,compl_empty]

def ratStep (m : ℕ) : Module.End ℚ (Holes m → ℚ) where
  toFun f H := ∑ J, (ways Hᶜ Jᶜ : ℚ) / 2^m * f J
  map_add' f g := by ext; simp [mul_add,sum_add_distrib]
  map_smul' c f := by
    ext H
    simp [mul_sum,mul_left_comm]

theorem ratOrbit (n : ℕ) (H : Holes m) :
    orbit (wt m) n H = ↑(((ratStep m)^n) (fun _ => (1:ℚ)) H) := by
  induction n generalizing H with
  | zero => simp [orbit]
  | succ n ih =>
    rw [orbit,mat,pow_succ',Module.End.mul_apply]
    change _ = ((∑ J, (ways Hᶜ Jᶜ : ℚ) / 2^m * (((ratStep m)^n) (fun _ => (1:ℚ)) J) : ℚ) : ℝ)
    push_cast
    simp only [wt,ih]

theorem ratU (hm : 2 ≤ m) (n : ℕ) :
    u (2*m) n = ↑((LinearMap.proj (R := ℚ) (φ := fun _ : Holes m => ℚ) ∅)
      (((ratStep m)^n) (fun _ => (1:ℚ)))) := by
  rw [u_orbit hm,ratOrbit]
  rfl

end
end Periodic

/- ================== Reach.lean ================== -/
namespace Periodic
namespace Reach

def code {q : ℕ} (hq : 0 < q) (n : ℕ) : Fin q := ⟨n%q,Nat.mod_lt _ hq⟩

theorem code_eq {q : ℕ} (hq : 0 < q) (x : Fin q) : code hq x.val = x :=
  Fin.ext (Nat.mod_eq_of_lt x.isLt)

theorem code_step {q : ℕ} (hq : 0 < q) (n : ℕ) (a : Bool) :
    code hq (2*n + a.toNat) = go q (code hq n) a := by
  apply Fin.ext
  change (2*n + a.toNat) % q = (2*(n % q) + a.toNat) % q
  rw [← Nat.mod_add_mod (2*(n%q)) q _,Nat.mul_mod_mod,Nat.mod_add_mod]

def lastBit (n : ℕ) : Bool := decide (n % 2 = 1)
theorem lastBit_eq (n : ℕ) : 2 * (n/2) + (lastBit n).toNat = n := by
  by_cases h : n % 2 = 1 <;> simp [lastBit,h] <;> omega

theorem back_from_zero {q : ℕ} (hq : 0 < q) (P : Fin q → Prop)
    (h0 : P (code hq 0)) (hp : ∀ x a, P (go q x a) → P x) (x : Fin q) : P x := by
  have push (k : ℕ) : ∀ i < 2^k, P (code hq (2^k*x.val + i)) → P x := by
    induction k with
    | zero =>
      intro i hi
      have : i = 0 := by simp at hi; exact hi
      subst i
      simp [code_eq]
    | succ k ih =>
      intro i hi he
      rw [Nat.pow_succ'] at hi he
      have e : 2*2^k*x.val + i = 2*(2^k*x.val + i/2) + (lastBit i).toNat := by
        rw [Nat.mul_add, ← Nat.mul_assoc, Nat.add_assoc,lastBit_eq]
      rw [e,code_step] at he
      exact ih (i/2) (by omega) (hp _ _ he)
  let a := 2^q*x.val
  apply push q (q - a%q) (lt_of_le_of_lt (Nat.sub_le _ _) Nat.lt_two_pow_self)
  have he : code hq (a + (q - a%q)) = code hq 0 := by
    apply Fin.ext
    change (a + (q - a%q)) % q = 0 % q
    rw [← Nat.mod_add_mod, Nat.add_sub_of_le (Nat.mod_lt a hq).le, Nat.mod_self, Nat.zero_mod]
  exact he.symm ▸ h0

/-- Every ordered pair can be driven to the origin, allowing collisions. -/
theorem back_from_origin {q : ℕ} (hq : 0 < q) (P : Fin q → Fin q → Prop)
    (h0 : P (code hq 0) (code hq 0))
    (hp : ∀ x y a b, P (go q x a) (go q y b) → P x y) :
    ∀ x y : Fin q, P x y := by
  apply back_from_zero hq (fun x => ∀ y, P x y)
  · apply back_from_zero hq (P (code hq 0)) h0
    intro y b hy
    apply hp _ _ false b
    rw [← code_step]
    exact hy
  · intro x a hx y
    exact hp _ _ a false (hx _)

theorem code_pos {q : ℕ} (hq : 0 < q) {n : ℕ} (hn : 0 < n) (hlt : n < q) :
    code hq 0 ≠ code hq n := by
  simp [code,Fin.ext_iff,Nat.mod_eq_of_lt hlt,ne_of_lt hn]

/-- Starting from 1, append the low bits of a positive residue in order.
No intermediate prefix drops to zero. -/
theorem from_one {q : ℕ} (hq : 0 < q) (P : Fin q → Prop)
    (hp : ∀ y b, code hq 0 ≠ y → code hq 0 ≠ go q y b → P (go q y b) → P y)
    (n : ℕ) (hn : 0 < n) (hlt : n < q) (hend : P (code hq n)) : P (code hq 1) := by
  induction n using Nat.strong_induction_on with
  | h n ih =>
    by_cases e : n = 1
    · exact e ▸ hend
    apply ih (n/2) (by omega) (by omega) (by omega)
    apply hp _ (lastBit n) (code_pos hq (by omega) (by omega))
    · rw [← code_step,lastBit_eq]
      exact code_pos hq hn hlt
    · rw [← code_step,lastBit_eq]
      exact hend

variable {m : ℕ}
local notation "V" => Fin (2*m)

theorem opposite (x y : V) (a : Bool) : go _ x a ≠ go _ y (!a) := by
  simp [Diag.go_eq_out]

/-- With the first coordinate fixed at zero, route the second one toward zero.
Just before its first collision, flip its last bit to arrive at 1. -/
theorem through_one (hq : 0 < 2*m) (P : V → Prop)
    (hp : ∀ y b, code hq 0 ≠ y → code hq 0 ≠ go _ y b → P (go _ y b) → P y)
    (h1 : P (code hq 1)) : ∀ y, code hq 0 ≠ y → P y := by
  apply back_from_zero hq (fun y => code hq 0 ≠ y → P y) (fun h => (h rfl).elim)
  intro y b hy hne
  by_cases he : code hq 0 = go _ y b
  · have he' : go _ y (!b) = code hq 1 := by
      have h0 : code hq 0 = go _ (code hq 0) false := (code_step hq 0 false)
      have h1' : code hq 1 = go _ (code hq 0) true := (code_step hq 0 true)
      rw [h0, Diag.go_eq_out, Diag.go_eq_out,Diag.out_eq_iff] at he
      rw [h1', Diag.go_eq_out, Diag.go_eq_out,Diag.out_eq_iff]
      exact ⟨he.1.symm,by rw [← he.2]; rfl⟩
    apply hp y (!b) hne
    · rw [he]
      exact opposite y y b
    · rw [he']
      exact h1
  exact hp y b hne he (hy he)

/-- Prove a property on all distinct pairs by propagating it backwards from
a single positive destination paired with zero. -/
theorem back_from_distinct (hq : 0 < 2*m) (P : V → V → Prop)
    (hp : ∀ x y a b, x ≠ y → go _ x a ≠ go _ y b →
      P (go _ x a) (go _ y b) → P x y)
    (n : ℕ) (hn : 0 < n) (hlt : n < 2*m) (hend : P (code hq 0) (code hq n)) :
    ∀ x y, x ≠ y → P x y := by
  apply back_from_zero hq (fun x => ∀ y, x ≠ y → P x y)
  · have hp' : ∀ y b, code hq 0 ≠ y → code hq 0 ≠ go _ y b →
        P (code hq 0) (go _ y b) → P (code hq 0) y := by
      intro y b
      have h := hp (code hq 0) y false b
      rw [← code_step] at h
      exact h
    exact through_one hq _ hp' (from_one hq _ hp' n hn hlt hend)
  · intro x a hx y hne
    exact hp _ _ a (!a) hne (opposite x y a) (hx _ (opposite x y a))

def pair {x y : V} (h : x ≠ y) : State m := ⟨{x,y},(Finset.card_pair h).ge⟩

theorem pair_pos {ρ : ℝ} (hr : 0 < ρ) {x y : V} (h : x ≠ y) (a b : Bool)
    (h' : go _ x a ≠ go _ y b) : 0 < scaled m ρ (pair h) (pair h') := by
  let f : ({x,y} : Holes m) → Bool := fun i => if i.val = x then a else b
  have hf : succSet {x,y} f = {go _ x a, go _ y b} := by
    ext z
    simp only [succSet,Finset.mem_image, Finset.mem_univ,true_and,Finset.mem_insert,
      Finset.mem_singleton]
    constructor
    · rintro ⟨⟨i,hi⟩,rfl⟩
      rcases Finset.mem_insert.mp hi with rfl|hi'
      · exact Or.inl (by simp [f])
      · obtain rfl := Finset.mem_singleton.mp hi'
        exact Or.inr (by simp [f,h.symm])
    · rintro (rfl|rfl)
      · exact ⟨⟨x,by simp⟩,by simp [f]⟩
      · exact ⟨⟨y,by simp⟩,by simp [f,h.symm]⟩
  apply div_pos _ hr
  change 0 < wt m {x,y} {go _ x a, go _ y b}
  rw [diagonal _ _ ((Finset.card_pair h).trans (Finset.card_pair h').symm)]
  refine div_pos (Nat.cast_pos.mpr (Finset.card_pos.mpr ?_)) (by positivity)
  exact ⟨f,Finset.mem_filter.mpr ⟨Finset.mem_univ _,hf⟩⟩

variable {ρ : ℝ}

private def hit (ρ : ℝ) (j : State m) (n : ℕ) (i : State m) : Prop :=
  0 < ((mat (scaled m ρ))^[n] (fun k => if k=j then 1 else 0)) i

private theorem hit_step (hr : 0 < ρ) {i j k : State m} (hij : 0 < scaled m ρ i j)
    {n : ℕ} (h : hit ρ k n j) : hit ρ k (n+1) i := by
  have hn (l : ℕ) (u : State m) :
      0 ≤ ((mat (scaled m ρ))^[l] (fun z => if z=k then 1 else 0)) u := by
    induction l generalizing u with
    | zero =>
      rw [Function.iterate_zero_apply]
      split <;> norm_num
    | succ l ih =>
      rw [Function.iterate_succ_apply',mat]
      exact Finset.sum_nonneg (fun v _ => mul_nonneg (scaled_nn hr u v) (ih v))
  rw [hit,Function.iterate_succ_apply',mat]
  exact Finset.sum_pos' (fun v _ => mul_nonneg (scaled_nn hr i v) (hn n v))
    ⟨j,Finset.mem_univ _,mul_pos hij h⟩

private theorem self_hits (hr : 0 < ρ) {j : State m} (hj : 0 < scaled m ρ j j) :
    ∀ n, hit ρ j n j := by
  intro n
  induction n with
  | zero => simp [hit]
  | succ n ih => exact hit_step hr hj ih

private theorem loop_top {q : ℕ} (hq : 0 < q) :
    go _ (code hq (q-1)) true = code hq (q-1) := by
  rw [← code_step]
  have e : 2*(q-1)+Bool.toNat true = (q-1)+q := by simp; omega
  rw [e,Fin.ext_iff]
  exact Nat.add_mod_right _ _

private theorem eventual_hit (hr : 0 < ρ) (hq : 0 < 2*m)
    (hne : code hq 0 ≠ code hq (2*m-1)) (i : State m) :
    ∃ k, ∀ n ≥ k, i.val.card = 2 → hit ρ (pair hne) n i := by
  by_cases he : i.val.card = 2
  · let P : V → V → Prop := fun x y =>
      ∀ h : x ≠ y, ∃ k, ∀ n ≥ k, hit ρ (pair hne) n (pair h)
    have hp : ∀ (x y : V) (a b : Bool), x ≠ y → go _ x a ≠ go _ y b →
        P (go _ x a) (go _ y b) → P x y := by
      intro x y a b _ h' h hxy
      obtain ⟨k,hk⟩ := h h'
      refine ⟨k+1,?_⟩
      rintro (_|n) hn
      · omega
      exact hit_step hr (pair_pos hr hxy a b h') (hk n (by omega))
    have hend : P (code hq 0) (code hq (2*m-1)) := by
      intro h
      have hp0 : go _ (code hq 0) false ≠ go _ (code hq (2*m - 1)) true := by
        rw [loop_top, ← code_step]
        exact hne
      have hloop := pair_pos hr h false true hp0
      have hh : pair hp0 = pair h := by
        apply Subtype.ext
        simp only [pair]
        rw [loop_top, ← code_step]
        rfl
      rw [hh] at hloop
      exact ⟨0, fun n _ => self_hits hr hloop n⟩
    obtain ⟨x,y,hxy,hset⟩ := Finset.card_eq_two.mp he
    obtain ⟨k,hk⟩ := back_from_distinct hq P hp (2*m-1) (by omega) (by omega) hend x y hxy hxy
    have hi : i = pair hxy := Subtype.ext hset
    exact ⟨k,fun n hn _ => hi.symm ▸ hk n hn⟩
  exact ⟨0, fun _ _ h => (he h).elim⟩

end Reach

open Reach in
/-- A single two-hole column is positive in every sufficiently large power,
uniformly over all two-hole rows. -/
theorem reach {m : ℕ} (hm : 2 ≤ m) {ρ : ℝ} (hr : 0 < ρ) :
    ∃ (i₀ : State m) (N₀ : ℕ), i₀.val.card = 2 ∧ ∀ N ≥ N₀, ∀ i : State m,
      i.val.card=2 → 0 < ((mat (scaled m ρ))^[N] (fun j => if j=i₀ then 1 else 0)) i := by
  have hq : 0 < 2*m := by omega
  have hne := code_pos hq (n := 2*m-1) (by omega) (by omega)
  let k (i : State m) := (eventual_hit hr hq hne i).choose
  refine ⟨pair hne,Finset.univ.sup k,Finset.card_pair hne, ?_⟩
  intro N hN i hi
  exact (eventual_hit hr hq hne i).choose_spec N
    (le_trans (Finset.le_sup (f := k) (Finset.mem_univ i)) hN) hi

end Periodic

#print axioms Periodic.reach

/- ================== Collision.lean ================== -/
/-!
# Collision in closed classes and access from the empty set

If all assignments preserve the cardinality, a pair of marked holes can follow
arbitrary bits inside the closed class. Since two arbitrary trajectories can
both reach zero, this forces every pair of holes to coincide.
-/

namespace Periodic

/-- Every nonempty family in the high layers closed under transitions of the
same size contains a state admitting a collision. -/
theorem collision {m : ℕ} (hm : 2 ≤ m) {ρ : ℝ} (hr : 0 < ρ) (S : Set (State m))
    (hne : S.Nonempty) (hbig : ∀ i ∈ S, 3 ≤ i.val.card)
    (hcl : ∀ i ∈ S, ∀ j : State m, j.val.card = i.val.card → 0 < scaled m ρ i j → j ∈ S) :
    ∃ i ∈ S, ∃ f : i.val → Bool, (succSet i.val f).card < i.val.card := by
  by_contra hn
  have same (i : State m) (hi : i ∈ S) (f : i.val → Bool) :
      (succSet i.val f).card = i.val.card :=
    le_antisymm (succ_card i.val f) (le_of_not_gt fun h => hn ⟨i,hi,f,h⟩)
  let P (x y : Fin (2*m)) := ∀ i ∈ S, x ∈ i.val → y ∈ i.val → x = y
  have step : ∀ (x y : Fin (2*m)) (a b : Bool), P (go _ x a) (go _ y b) → P x y := by
    intro x y a b hp i hi hx hy
    by_contra hne'
    let f : i.val → Bool := fun z => if z.val = x then a else b
    have he := same i hi f
    let j : State m := ⟨succSet i.val f, he.symm ▸ i.property⟩
    have hj : j ∈ S := by
      apply hcl i hi j he
      apply div_pos _ hr
      rw [block, diagonal i.val j.val he.symm]
      refine div_pos (Nat.cast_pos.mpr (Finset.card_pos.mpr ?_)) (by positivity)
      exact ⟨f,Finset.mem_filter.mpr ⟨Finset.mem_univ _,rfl⟩⟩
    have e := hp j hj (Finset.mem_image.mpr ⟨⟨x,hx⟩,Finset.mem_univ _,by simp [f]⟩)
      (Finset.mem_image.mpr ⟨⟨y,hy⟩,Finset.mem_univ _,by simp [f,Ne.symm hne']⟩)
    have hc : (succSet i.val f).card = (Finset.univ : Finset i.val).card := by rw [he]; simp
    have eq : (⟨x,hx⟩ : i.val) = ⟨y,hy⟩ :=
      Finset.card_image_iff.mp hc (Finset.mem_univ _) (Finset.mem_univ _)
        (by simpa [f,Ne.symm hne'] using e)
    exact hne' (congrArg Subtype.val eq)
  obtain ⟨i,hi⟩ := hne
  have hb := hbig i hi
  obtain ⟨x,hx,y,hy,hxy⟩ := Finset.one_lt_card.mp (show 1 < i.val.card by omega)
  exact hxy (Reach.back_from_origin (by omega) P (fun _ _ _ _ => rfl) step x y i hi hx hy)

open Diag in
/-- Start from a permutation and redirect only the inputs hitting either of
the two chosen odd outputs. Their new outputs are even and already covered. -/
theorem access {m : ℕ} (hm : 2 ≤ m) :
    ∃ i : State m, i.val.card = 2 ∧ 0 < wt m ∅ i.val := by
  let x : Fin m := ⟨0,by omega⟩
  let y : Fin m := ⟨1,by omega⟩
  let H : Holes m := {out x true, out y true}
  have hc : H.card = 2 := Finset.card_pair (by rw [Ne,out_eq_iff]; simp [x,y,Fin.ext_iff])
  let c : Fin m → Bool := fun _ => false
  let f : ↥(Finset.univ : Holes m) → Bool :=
    fun i => if perm c i.val ∈ H then false else bit c i.val
  have hf : succSet Finset.univ f = Hᶜ := by
    ext z
    rw [Finset.mem_compl]
    constructor
    · intro hz
      obtain ⟨i,_,rfl⟩ := Finset.mem_image.mp hz
      by_cases hi : perm c i.val ∈ H
      · simp only [f,if_pos hi]; simp [H,go_eq_out]
      · simp only [f,if_neg hi]; exact hi
    · intro hz
      obtain ⟨s,rfl⟩ := Finite.surjective_of_injective (perm_inj c) z
      exact Finset.mem_image.mpr ⟨⟨s,Finset.mem_univ _⟩, Finset.mem_univ _,
        by simp only [f,if_neg hz]; rfl⟩
  refine ⟨⟨H,hc.ge⟩,hc,?_⟩
  rw [wt,Finset.compl_empty]
  refine div_pos (Nat.cast_pos.mpr (Finset.card_pos.mpr ?_)) (by positivity)
  exact ⟨f,Finset.mem_filter.mpr ⟨Finset.mem_univ _,hf⟩⟩

end Periodic

#print axioms Periodic.collision
#print axioms Periodic.access

/- ================== Curvature.lean ================== -/
namespace Periodic
noncomputable section
open Finset
variable {m : ℕ}

theorem sum_state (f : Holes m → ℝ) :
    (∑ i : State m, f i.val) = ∑ H : Holes m, if 2 ≤ H.card then f H else 0 := by
  rw [← sum_filter]
  exact (sum_subtype _ (fun _ => by simp) f).symm

theorem high_card (f : Holes m → ℝ) (h : ∀ H, H.card < 2 → f H = 0) :
    (∑ H, f H) = ∑ i : State m, f i.val := by
  rw [sum_state]
  exact sum_congr rfl fun H _ => by split <;> [rfl; exact h H (by omega)]

theorem block_orbit (n : ℕ) (i : State m) :
    orbit (wt m) n i.val = orbit (block m) n i := by
  induction n generalizing i with
  | zero => rfl
  | succ n ih =>
    rw [orbit,orbit,mat,mat,high_card _ (fun H hh => by
      rw [wt_zero _ _ (hh.trans_le i.property),zero_mul])]
    exact sum_congr rfl fun j _ => by rw [ih]; rfl

theorem scale_orbit {ρ : ℝ} (hr : 0 < ρ) (n : ℕ) (i : State m) :
    orbit (block m) n i = ρ^n * orbit (scaled m ρ) n i := by
  induction n generalizing i with
  | zero => simp [orbit]
  | succ n ih =>
    rw [orbit,orbit,mat,mat,mul_sum]
    refine sum_congr rfl fun j _ => ?_
    rw [scaled,ih,pow_succ]
    field_simp
    ring

def singles (f : Holes m → ℝ) := (1/2 : ℝ) * ∑ s : Fin (2*m), f {s}

theorem first_row (f : Holes m → ℝ) :
    mat (wt m) f ∅ = f ∅ + singles f + ∑ i : State m, wt m ∅ i.val * f i.val := by
  have e (H : Holes m) :
      wt m ∅ H * f H = (if H = ∅ then f ∅ else 0)
        + (1/2 : ℝ) * (∑ s : Fin (2*m), if H = {s} then f {s} else 0)
        + (if 2 ≤ H.card then wt m ∅ H * f H else 0) := by
    by_cases he : H = ∅
    · have hn (s : Fin (2*m)) : (∅ : Holes m) ≠ {s} := (singleton_ne_empty _).symm
      simp [he,Low.zero,hn]
    by_cases ho : H.card = 1
    · obtain ⟨s,rfl⟩ := card_eq_one.mp ho
      simp [Low.single]
    have hh : 2 ≤ H.card := by
      have := card_pos.mpr (nonempty_iff_ne_empty.mpr he)
      omega
    have hn (s : Fin (2*m)) : H ≠ {s} := fun eq => ho (by simp [eq])
    simp [hh,he,hn]
  rw [mat,sum_congr rfl (fun H _ => e H),sum_add_distrib,sum_add_distrib,
    ← mul_sum, sum_comm (s := univ) (t := (univ : Finset (Fin (2*m)))),
    sum_state (fun H => wt m ∅ H * f H)]
  simp [singles]

theorem single_row (f : Holes m → ℝ) :
    singles (mat (wt m) f) - (mat (wt m) f ∅ - f ∅) =
    ∑ i : State m, wt m ∅ i.val * ((i.val.card - 1 : ℝ) * f i.val) := by
  have e : f ∅ = ∑ H : Holes m, if H = ∅ then f ∅ else 0 := by simp
  unfold singles mat
  rw [sum_comm,mul_sum,sub_sub_eq_add_sub, e,← sum_add_distrib,← sum_sub_distrib,
    sum_state (fun H => wt m ∅ H * ((H.card - 1 : ℝ) * f H))]
  refine sum_congr rfl fun H _ => ?_
  rw [← sum_mul, Low.row]
  by_cases he : H = ∅
  · simp [he,Low.zero]
  by_cases ho : H.card = 1
  · simp [he,ho]; ring
  have hh : 2 ≤ H.card := by
    have := card_pos.mpr (nonempty_iff_ne_empty.mpr he)
    omega
  rw [if_pos hh,if_neg he]
  ring

theorem curvature (hm : 2 ≤ m) (n : ℕ) :
    secondDiff (u (2*m)) n = ∑ i : State m, wt m ∅ i.val *
        (((i.val.card : ℝ)-1)*orbit (block m) n i + orbit (block m) (n+1) i) := by
  let f := orbit (wt m) n
  have e : secondDiff (u (2*m)) n =
      mat (wt m) (mat (wt m) f) ∅ - 2*mat (wt m) f ∅ + f ∅ := by
    simp only [secondDiff,u_orbit hm,orbit,f]
  rw [e,first_row (mat (wt m) f)]
  have h := single_row f
  simp only [← block_orbit,mul_add,sum_add_distrib]
  change _ = (∑ i : State m, wt m ∅ i.val * (((i.val.card:ℝ)-1)*f i.val)) +
      ∑ i : State m, wt m ∅ i.val * mat (wt m) f i.val
  rw [← h]
  ring


theorem num_pos {q : ℕ} (n : ℕ) (S : Finset (Fin q)) : 0 < num q n S := by
  induction n generalizing S with
  | zero => exact Nat.zero_lt_one
  | succ n ih =>
    rw [num]
    exact sum_pos (fun _ _ => ih _) univ_nonempty

theorem block_pos (n : ℕ) (i : State m) : 0 < orbit (block m) n i := by
  rw [← block_orbit,← norm_num_orbit]
  exact div_pos (Nat.cast_pos.mpr (num_pos _ _)) (by positivity)

theorem state_one (i : State m) : 0 < (i.val.card : ℝ) - 1 :=
  sub_pos.mpr (by exact_mod_cast (show 1 < i.val.card from i.property))

theorem increase (hm : 2 ≤ m) : u (2*m) 0 < u (2*m) 1 := by
  rw [u_orbit hm,u_orbit hm]
  change orbit (wt m) 0 ∅ < mat (wt m) (orbit (wt m) 0) ∅
  rw [first_row]
  have hs : 0 < singles (orbit (wt m) 0) := by
    simp [singles,orbit]
    positivity
  have hp : 0 ≤ ∑ i : State m, wt m ∅ i.val * orbit (wt m) 0 i.val :=
    sum_nonneg fun i _ => by rw [orbit,mul_one]; exact wt_nn _ _
  linarith

theorem strict_curvature (hm : 2 ≤ m) (n : ℕ) : 0 < secondDiff (u (2*m)) n := by
  rw [curvature hm]
  have hp (i : State m) : 0 < ((i.val.card:ℝ)-1)*orbit (block m) n i + orbit (block m) (n+1) i :=
    add_pos (mul_pos (state_one i) (block_pos _ _)) (block_pos _ _)
  obtain ⟨i,_,hi⟩ := access hm
  exact sum_pos' (fun j _ => mul_nonneg (wt_nn _ _) (hp j).le) ⟨i,mem_univ _,mul_pos hi (hp _)⟩

end
end Periodic

/- ================== Pair.lean ================== -/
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

/- ================== Energy.lean ================== -/
/-!
# Pair energies on the diagonal blocks

Attach to a set of holes the sum of the potential over all ordered pairs.
Each pair evolves with the two-walk law until a collision. On a larger set,
rejecting even a single collision discards strictly positive energy because
no output can receive three different inputs.
-/
namespace Periodic
open Finset
noncomputable section
namespace Energy
variable {m : ℕ} {z : ℝ}
local notation "V" => Fin (2*m)

private def cost (z : ℝ) (x y : V) : ℝ :=
  Pair.potential (2*m) z ((x.val:ℤ)-y.val)

private theorem d_ne {x y : V} (hxy : x ≠ y) :
    ((x.val:ℤ)-y.val) % ((2*m:ℕ):ℤ) ≠ 0 := by
  intro h
  have e := Int.emod_eq_emod_iff_emod_sub_eq_zero.mpr h
  rw [← Int.natCast_emod, ← Int.natCast_emod, Nat.mod_eq_of_lt x.isLt, Nat.mod_eq_of_lt y.isLt] at e
  exact hxy (Fin.ext (Int.ofNat_inj.mp e))

private theorem cost_pos (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2) {x y : V}
    (hxy : x ≠ y) : 0 < cost z x y :=
  Pair.potential_pos (by omega) hz _ (d_ne hxy)

private theorem cost_self (hm : 2 ≤ m) (z : ℝ) (x : V) : cost z x x = 0 := by
  rw [cost,sub_self,Pair.potential_zero (by omega)]

private theorem cost_nn (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2) (x y : V) :
    0 ≤ cost z x y := by
  by_cases hxy : x = y
  · rw [hxy,cost_self hm]
  exact (cost_pos hm hz hxy).le

private theorem cost_go (z : ℝ) (x y : V) (a b : Bool) :
    cost z (go _ x a) (go _ y b) =
      Pair.potential (2*m) z (2*((x.val:ℤ)-y.val)+a.toNat-b.toNat) := by
  unfold cost go
  dsimp only
  rw [Int.natCast_emod,Int.natCast_emod, ← Pair.potential_mod (2*m),
    ← Int.sub_emod, Pair.potential_mod]
  push_cast
  congr 1
  ring

private theorem cost_step (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2)
    (hf : Pair.F (2*m) z = 1) {x y : V} (hxy : x ≠ y) :
    cost z (go _ x false) (go _ y false) + cost z (go _ x true) (go _ y false) +
      cost z (go _ x false) (go _ y true) + cost z (go _ x true) (go _ y true) =
        4 * ((1/z)*cost z x y) := by
  have h := Pair.potential_eq (q := 2*m) (by omega) hz hf _ (d_ne hxy)
  simp only [cost_go,Bool.toNat_true,Bool.toNat_false,Int.natCast_one,Int.natCast_zero,
    add_zero,sub_zero,add_sub_cancel_right]
  unfold cost
  linarith

private def flip {α : Type} [DecidableEq α] (x : α) (f : α → Bool) : α → Bool :=
  fun i => if i = x then !(f i) else f i

private theorem flip_sum {α : Type} [Fintype α] [DecidableEq α] (x : α)
    (B : (α → Bool) → ℝ) : (∑ f, B (flip x f)) = ∑ f, B f := by
  have e (f : α → Bool) : flip x (flip x f) = f := by
    funext i
    by_cases hi : i = x <;> simp [flip,hi]
  exact sum_nbij' (flip x) (flip x) (fun _ _ => mem_univ _) (fun _ _ => mem_univ _)
    (fun f _ => e f) (fun f _ => e f) (fun _ _ => rfl)

private theorem bit_sum {α : Type} [Fintype α] [DecidableEq α] {x y : α} (hxy : x ≠ y)
    (B : Bool → Bool → ℝ) (c : ℝ)
    (hB : B false false + B true false + B false true + B true true = 4*c) :
    (∑ f : α → Bool, B (f x) (f y)) = 2^Fintype.card α * c := by
  let P := fun f : α → Bool => B (f x) (f y)
  have h (f : α → Bool) : P f + P (flip x f) + P (flip y f) + P (flip x (flip y f)) = 4*c := by
    simp only [P,flip,if_true,if_neg hxy,if_neg hxy.symm]
    cases f x <;> cases f y <;> simp only [Bool.not_true,Bool.not_false] <;> linarith
  have he := sum_congr (s₁ := univ) rfl (fun f _ => h f)
  rw [sum_add_distrib,sum_add_distrib,sum_add_distrib,flip_sum x P,flip_sum y P,
    flip_sum y (fun f => P (flip x f)),flip_sum x P,
    sum_const,card_univ,Fintype.card_fun,Fintype.card_bool,nsmul_eq_mul] at he
  push_cast at he
  change (∑ f, P f) = _
  linarith

private def total (z : ℝ) (S : Holes m) := ∑ x ∈ S, ∑ y ∈ S, cost z x y
private def pay (z : ℝ) (S : Holes m) (f : S → Bool) :=
  ∑ x : S, ∑ y : S, cost z (go _ x.val (f x)) (go _ y.val (f y))

private theorem pair_sum (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2)
    (hf : Pair.F (2*m) z = 1) {S : Holes m} (x y : S) :
    (∑ f : S → Bool, cost z (go _ x.val (f x)) (go _ y.val (f y))) =
        2^S.card * ((1/z)*cost z x.val y.val) := by
  by_cases hxy : x = y
  · simp [hxy,cost_self hm]
  rw [← Fintype.card_coe S]
  exact bit_sum hxy (fun a b => cost z (go _ x.val a) (go _ y.val b)) _
    (cost_step hm hz hf (fun e => hxy (Subtype.ext e)))

private theorem pay_sum (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2)
    (hf : Pair.F (2*m) z = 1) (S : Holes m) :
    (∑ f : S → Bool, pay z S f) = (2^S.card * (1/z)) * total z S := by
  unfold pay total
  rw [sum_comm, ← sum_coe_sort S (fun x => ∑ y ∈ S, cost z x y),mul_sum]
  apply sum_congr rfl
  intro x _
  rw [sum_comm, ← sum_coe_sort S (fun y => cost z x.val y),mul_sum]
  apply sum_congr rfl
  intro y _
  rw [pair_sum hm hz hf,mul_assoc]

private theorem total_pos (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2) (i : State m) :
    0 < total z i.val := by
  obtain ⟨x,hx,y,hy,hne⟩ := one_lt_card.mp i.property
  unfold total
  exact sum_pos' (fun _ _ => sum_nonneg (fun _ _ => cost_nn hm hz _ _))
    ⟨x,hx,sum_pos' (fun _ _ => cost_nn hm hz _ _) ⟨y,hy,cost_pos hm hz hne⟩⟩

private theorem pay_nn (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2) {S : Holes m} (f : S → Bool) :
    0 ≤ pay z S f :=
  sum_nonneg (fun _ _ => sum_nonneg (fun _ _ => cost_nn hm hz _ _))

private theorem pay_pos (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2) {S : Holes m}
    (hs : 3 ≤ S.card) (f : S → Bool) : 0 < pay z S f := by
  have ex : ∃ x y : S, go _ x.val (f x) ≠ go _ y.val (f y) := by
    by_contra! he
    have hinj : Function.Injective (fun x : S => Diag.side x.val) := by
      intro x y e
      have h := he x y
      rw [Diag.go_eq_out,Diag.go_eq_out,Diag.out_eq_iff] at h
      exact Subtype.ext (Diag.input_eq h.1 e)
    have h := Fintype.card_le_of_injective _ hinj
    rw [Fintype.card_coe,Fintype.card_bool] at h
    omega
  obtain ⟨x,y,hne⟩ := ex
  unfold pay
  exact sum_pos' (fun _ _ => sum_nonneg (fun _ _ => cost_nn hm hz _ _))
    ⟨x,mem_univ _,sum_pos' (fun _ _ => cost_nn hm hz _ _) ⟨y,mem_univ _,cost_pos hm hz hne⟩⟩

private theorem pay_zero (hm : 2 ≤ m) (z : ℝ) {S : Holes m} (f : S → Bool)
    (hs : (succSet S f).card ≤ 1) : pay z S f = 0 := by
  have h (x : S) : go _ x.val (f x) ∈ succSet S f :=
    mem_image.mpr ⟨x,mem_univ _,rfl⟩
  apply sum_eq_zero
  intro x _
  apply sum_eq_zero
  intro y _
  rw [card_le_one.mp hs _ (h x) _ (h y),cost_self hm]

private theorem pay_eq (z : ℝ) {S : Holes m} (f : S → Bool) (hs : (succSet S f).card = S.card) :
    total z (succSet S f) = pay z S f := by
  have hi : Set.InjOn (fun i : S => go _ i.val (f i)) ↑(univ : Finset S) := by
    apply card_image_iff.mp
    rw [card_univ,Fintype.card_coe]
    exact hs
  unfold total succSet pay
  rw [sum_image hi]
  exact sum_congr rfl (fun _ _ => sum_image hi)

private def kept (z : ℝ) (S : Holes m) (f : S → Bool) :=
  if (succSet S f).card = S.card then pay z S f else 0

private theorem kept_le (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2) {S : Holes m} (f : S → Bool) :
    kept z S f ≤ pay z S f := by
  unfold kept
  split
  · exact le_rfl
  · exact pay_nn hm hz f

private theorem kept_two (hm : 2 ≤ m) (z : ℝ) {S : Holes m} (hs : S.card = 2) (f : S → Bool) :
    kept z S f = pay z S f := by
  unfold kept
  split
  · rfl
  · have := succ_card S f
    exact (pay_zero hm z f (by omega)).symm

private def row (z : ℝ) (i : State m) : ℝ :=
  ∑ j : State m, if j.val.card = i.val.card then scaled m (1/z) i j * total z j.val else 0

private theorem sum_target (z : ℝ) (i : State m) (f : i.val → Bool) :
    (∑ j : State m, if j.val.card = i.val.card then
      (if succSet i.val f = j.val then total z j.val else 0) else 0) = kept z i.val f := by
  by_cases hc : (succSet i.val f).card = i.val.card
  · let k : State m := ⟨succSet i.val f,hc.symm ▸ i.property⟩
    calc
      _ = ∑ j : State m, if k = j then total z j.val else 0 := by
        apply sum_congr rfl
        intro j _
        by_cases h : k = j
        · subst j
          simp [k,hc]
        · have hn : succSet i.val f ≠ j.val := fun e => h (Subtype.ext e)
          simp [h,hn]
      _ = total z k.val := Fintype.sum_ite_eq k (fun j => total z j.val)
      _ = _ := by rw [kept,if_pos hc,← pay_eq z f hc]
  · rw [kept,if_neg hc]
    apply sum_eq_zero
    intro j _
    split
    · rename_i hj
      have hn : succSet i.val f ≠ j.val := fun e => hc ((congrArg Finset.card e).trans hj)
      rw [if_neg hn]
    · rfl

private theorem row_sum (hz : 1 < z) (i : State m) :
    (2^i.val.card * (1/z)) * row z i = ∑ f : i.val → Bool, kept z i.val f := by
  have hz0 : 0 < z := by linarith
  simp_rw [← sum_target z i]
  rw [sum_comm, row, mul_sum]
  apply sum_congr rfl
  intro j _
  by_cases he : j.val.card = i.val.card
  · simp only [if_pos he,scaled,block,diagonal _ _ he.symm]
    rw [← sum_filter, sum_const,nsmul_eq_mul]
    unfold ways
    field_simp
    ring
  · simp [he]

theorem certificate (hm : 2 ≤ m) (hz : 1 < z) (hz' : z < 2) (hf : Pair.F (2*m) z = 1) :
    (∀ i : State m, 0 < total z i.val) ∧
    (∀ i : State m, row z i ≤ total z i.val) ∧
    (∀ i : State m, i.val.card = 2 → row z i = total z i.val) ∧
    (∀ i : State m, 3 ≤ i.val.card →
      (∃ f : i.val → Bool, (succSet i.val f).card < i.val.card) → row z i < total z i.val) := by
  have hzI : z ∈ Set.Icc (1:ℝ) 2 := ⟨hz.le,hz'.le⟩
  have pos (i : State m) : 0 < (2:ℝ)^i.val.card * (1/z) := by
    have : 0 < z := by linarith
    positivity
  refine ⟨total_pos hm hzI, ?_, ?_, ?_⟩
  · intro i
    apply le_of_mul_le_mul_left _ (pos i)
    rw [row_sum hz, ← pay_sum hm hzI hf]
    exact sum_le_sum (fun f _ => kept_le hm hzI f)
  · intro i hi
    apply mul_left_cancel₀ (pos i).ne'
    rw [row_sum hz, ← pay_sum hm hzI hf]
    exact sum_congr rfl (fun f _ => kept_two hm z hi f)
  · rintro i hi ⟨f, hf'⟩
    apply lt_of_mul_lt_mul_left _ (pos i).le
    rw [row_sum hz, ← pay_sum hm hzI hf]
    refine sum_lt_sum (fun g _ => kept_le hm hzI g) ⟨f,mem_univ _,?_⟩
    rw [kept,if_neg hf'.ne]
    exact pay_pos hm hzI hi f

end Energy

/-- A positive energy preserved on the pair block, decreasing on larger
blocks and strictly decreasing wherever a collision is possible. -/
theorem energy {m : ℕ} (hm : 2 ≤ m) {z : ℝ} (hz : 1 < z) (hz' : z < 2)
    (hf : Pair.F (2*m) z = 1) :
    ∃ W : State m → ℝ, (∀ i, 0 < W i) ∧
      (∀ i : State m, (∑ j : State m, if j.val.card = i.val.card then
        scaled m (1/z) i j * W j else 0) ≤ W i) ∧
      (∀ i : State m, i.val.card = 2 → (∑ j : State m, if j.val.card = i.val.card then
        scaled m (1/z) i j * W j else 0) = W i) ∧
      (∀ i : State m, 3 ≤ i.val.card → (∃ f : i.val → Bool, (succSet i.val f).card < i.val.card) →
        (∑ j : State m, if j.val.card = i.val.card then
          scaled m (1/z) i j * W j else 0) < W i) := by
  exact ⟨fun i => Energy.total z i.val,Energy.certificate hm hz hz' hf⟩

#print axioms energy

end
end Periodic

/- ================== Mixing.lean ================== -/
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
end

/- ================== Extinction.lean ================== -/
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
end

/- ================== Asymptotic.lean ================== -/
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

/- ================== RationalF.lean ================== -/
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

/- ================== Ratio.lean ================== -/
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

/- ================== Limits.lean ================== -/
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

/- ================== Survival.lean ================== -/
/-!
# The meeting time of two independent walks

The starting vertices are inspected at time zero. Independent fair bits
then choose the next vertex of each walk. The transition matrix below
kills a path at the beginning of a step, so its (n+1)-st power counts
survival through time n. Dividing by the leading rate gives a matrix
fixing the explicit circular potential.
-/
namespace Periodic
open Finset Filter
noncomputable section

/-- Probability that the two walks stay different at times 0,...,n. -/
def survival {q : ℕ} : ℕ → Fin q → Fin q → ℝ
  | 0, x, y => if x = y then 0 else 1
  | n+1, x, y => if x = y then 0 else
      (∑ a : Bool, ∑ b : Bool, survival n (go q x a) (go q y b)) / 4

namespace Survival
variable {m : ℕ} {z : ℝ}
local notation "V" => Fin (2*m)
local notation "P" => (V × V)

private def K (m : ℕ) (z : ℝ) (i j : Fin (2*m) × Fin (2*m)) : ℝ :=
  if i.1 = i.2 then 0 else
    ∑ a : Bool, ∑ b : Bool, if (go _ i.1 a, go _ i.2 b) = j then z/4 else 0

private theorem K_nn (hz : 0 < z) (i j : P) : 0 ≤ K m z i j := by
  unfold K
  split
  · exact le_rfl
  exact sum_nonneg fun _ _ => sum_nonneg fun _ _ => by split <;> positivity

private theorem K_mat (z : ℝ) (f : P → ℝ) (x y : V) :
    mat (K m z) f (x,y) = if x = y then 0 else
       (z/4) * ∑ a : Bool, ∑ b : Bool, f (go _ x a, go _ y b) := by
  by_cases h : x = y
  · simp [mat,K,h]
  simp only [mat,K,if_neg h,sum_mul,ite_mul,zero_mul]
  rw [sum_comm,mul_sum]
  apply sum_congr rfl
  intro a _
  rw [sum_comm,mul_sum]
  apply sum_congr rfl
  intro b _
  exact Fintype.sum_ite_eq _ (fun j => z/4 * f j)

private theorem K_orbit (z : ℝ) (n : ℕ) (x y : V) :
    orbit (K m z) (n+1) (x,y) = z^(n+1) * survival n x y := by
  induction n generalizing x y with
  | zero =>
    rw [orbit,K_mat,survival]
    by_cases h : x = y <;> simp [h,orbit]; ring
  | succ n ih =>
    rw [orbit,K_mat,survival]
    by_cases h : x = y
    · simp [h]
    simp only [if_neg h,ih,← mul_sum]
    ring

private def cost (z : ℝ) (x y : V) : ℝ :=
  Pair.potential (2*m) z ((x.val:ℤ)-y.val)

private theorem d_ne {x y : V} (hxy : x ≠ y) :
    ((x.val:ℤ)-y.val) % ((2*m:ℕ):ℤ) ≠ 0 := by
  intro h
  have e := Int.emod_eq_emod_iff_emod_sub_eq_zero.mpr h
  rw [← Int.natCast_emod, ← Int.natCast_emod, Nat.mod_eq_of_lt x.isLt, Nat.mod_eq_of_lt y.isLt] at e
  exact hxy (Fin.ext (Int.ofNat_inj.mp e))

private theorem cost_pos (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2) {x y : V}
    (hxy : x ≠ y) : 0 < cost z x y :=
  Pair.potential_pos (by omega) hz _ (d_ne hxy)

private theorem cost_self (hm : 2 ≤ m) (z : ℝ) (x : V) : cost z x x = 0 := by
  rw [cost,sub_self,Pair.potential_zero (by omega)]

private theorem cost_nn (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2) (x y : V) :
    0 ≤ cost z x y := by
  by_cases hxy : x = y
  · rw [hxy,cost_self hm]
  exact (cost_pos hm hz hxy).le

private theorem cost_go (z : ℝ) (x y : V) (a b : Bool) :
    cost z (go _ x a) (go _ y b) =
      Pair.potential (2*m) z (2*((x.val:ℤ)-y.val)+a.toNat-b.toNat) := by
  unfold cost go
  dsimp only
  rw [Int.natCast_emod,Int.natCast_emod, ← Pair.potential_mod (2*m),
    ← Int.sub_emod, Pair.potential_mod]
  push_cast
  congr 1
  ring

private theorem cost_step (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2)
    (hf : Pair.F (2*m) z = 1) {x y : V} (hxy : x ≠ y) :
    cost z (go _ x false) (go _ y false) + cost z (go _ x true) (go _ y false) +
      cost z (go _ x false) (go _ y true) + cost z (go _ x true) (go _ y true) =
        4 * ((1/z)*cost z x y) := by
  have h := Pair.potential_eq (q := 2*m) (by omega) hz hf _ (d_ne hxy)
  simp only [cost_go,Bool.toNat_true,Bool.toNat_false,Int.natCast_one,Int.natCast_zero,
    add_zero,sub_zero,add_sub_cancel_right]
  unfold cost
  linarith

private def v (z : ℝ) (p : P) := cost z p.1 p.2
private theorem K_fix (hm : 2 ≤ m) (hz : z ∈ Set.Icc (1:ℝ) 2) (hf : Pair.F (2*m) z = 1) :
    mat (K m z) (v z) = v z := by
  funext p
  obtain ⟨x,y⟩ := p
  rw [K_mat]
  by_cases h : x = y
  · simp [h,v,cost_self hm]
  simp only [if_neg h,Fintype.sum_bool,v]
  have e := cost_step hm hz hf h
  have hz0 : 0 < z := by linarith [hz.1]
  rw [show cost z (go _ x true) (go _ y true) + cost z (go _ x true) (go _ y false) +
      (cost z (go _ x false) (go _ y true) + cost z (go _ x false) (go _ y false))
      = 4*((1/z)*cost z x y) by linarith]
  field_simp
  ring

private def hit (z : ℝ) (j : P) (n : ℕ) (i : P) : Prop :=
  0 < ((mat (K m z))^[n] (fun k => if k = j then 1 else 0)) i

private theorem hit_step (hz : 0 < z) {x y : V} (hxy : x ≠ y)
    (a b : Bool) {j : P} {n : ℕ}
    (h : hit z j n (go _ x a,go _ y b)) : hit z j (n+1) (x,y) := by
  have hn (l : ℕ) (i : P) :
      0 ≤ ((mat (K m z))^[l] (fun k => if k = j then 1 else 0)) i := by
    induction l generalizing i with
    | zero =>
      rw [Function.iterate_zero_apply]
      split <;> norm_num
    | succ l ih =>
      rw [Function.iterate_succ_apply',mat]
      exact sum_nonneg (fun k _ => mul_nonneg (K_nn hz i k) (ih k))
  rw [hit,Function.iterate_succ_apply',K_mat,if_neg hxy]
  apply mul_pos (by positivity)
  exact sum_pos' (fun _ _ => sum_nonneg (fun _ _ => hn _ _))
    ⟨a,mem_univ _,sum_pos' (fun _ _ => hn _ _) ⟨b,mem_univ _,h⟩⟩

open Reach in
private theorem access (hm : 2 ≤ m) (hz : 0 < z) :
    ∃ (j : P) (N : ℕ), j.1 ≠ j.2 ∧ 0 < N ∧ ∀ i : P, i.1 ≠ i.2 → hit z j N i := by
  have hq : 0 < 2*m := by omega
  let s := code hq 0
  let t := code hq (2*m-1)
  have hst : s ≠ t := code_pos hq (by omega) (by omega)
  have hs : go _ s false = s := (code_step hq 0 false).symm
  have ht : go _ t true = t := by
    unfold t
    rw [← code_step]
    have e : 2*(2*m-1)+Bool.toNat true = (2*m-1)+2*m := by simp; omega
    rw [e,Fin.ext_iff]
    exact Nat.add_mod_right _ _
  let j := (s,t)
  have loop (n : ℕ) : hit z j n (s,t) := by
    induction n with
    | zero => simp [hit,j]
    | succ n ih =>
      apply hit_step hz hst false true
      rw [hs,ht]
      exact ih
  let A := fun x y : V => ∃ k : ℕ, ∀ n ≥ k, hit z j n (x,y)
  have hp : ∀ x y : V, ∀ a b, x ≠ y → go _ x a ≠ go _ y b →
      A (go _ x a) (go _ y b) → A x y := by
    rintro x y a b hxy _ ⟨k,hk⟩
    refine ⟨k+1,?_⟩
    rintro (_|n) hn
    · omega
    exact hit_step hz hxy a b (hk n (by omega))
  have hall : ∀ i : P, ∃ k : ℕ, ∀ n ≥ k, i.1 ≠ i.2 → hit z j n i := by
    rintro ⟨x,y⟩
    by_cases h : x = y
    · exact ⟨0,fun _ _ h' => (h' h).elim⟩
    obtain ⟨k,hk⟩ := back_from_distinct hq A hp (2*m-1) (by omega) (by omega)
      ⟨0,fun n _ => loop n⟩ x y h
    exact ⟨k,fun n hn _ => hk n hn⟩
  let k (i : P) := (hall i).choose
  refine ⟨j,univ.sup k + 1,hst,by omega,?_⟩
  intro i
  exact (hall i).choose_spec _ ((le_sup (f := k) (mem_univ i)).trans (Nat.le_succ _))

private theorem scaled_survival (hm : 2 ≤ m) (hz : 1 < z) (hz' : z < 2)
    (hf : Pair.F (2*m) z = 1) :
    ∃ C r B : ℝ, 0 < C ∧ 0 < r ∧ r < 1 ∧ 0 ≤ B ∧
      ∀ n (x y : V), |z^(n+1) * survival n x y - C * cost z x y| ≤ B * r^(n+1) := by
  have hz0 : 0 < z := by linarith
  have hzI : z ∈ Set.Icc (1:ℝ) 2 := ⟨hz.le,hz'.le⟩
  obtain ⟨j,N,hj,hN,ha⟩ := access hm hz0
  have ha' (i : P) (hi : 0 < v z i) : hit z j N i := by
    apply ha i
    intro he
    simp [v,he,cost_self hm] at hi
  have hb (i : P) (hi : v z i = 0) :
      ((mat (K m z))^[N] (fun _ => 1)) i ≤ 1/2 := by
    obtain ⟨x,y⟩ := i
    have e : x = y := by
      by_contra h
      exact (cost_pos hm hzI h).ne' hi
    obtain ⟨n,rfl⟩ := Nat.exists_eq_succ_of_ne_zero hN.ne'
    rw [Function.iterate_succ_apply', K_mat,if_pos e]
    norm_num
  obtain ⟨C,r,B,hC,hr,hr',hB,h⟩ := mix (K m z) (v z) j N (K_nn hz0)
    (fun _ => cost_nn hm hzI _ _) (K_fix hm hzI hf) (cost_pos hm hzI hj) hN ha' hb
  refine ⟨C,r,B,hC,hr,hr',hB,?_⟩
  intro n x y
  rw [← K_orbit]
  exact h _ _

end Survival

variable {m : ℕ} {z : ℝ}
local notation "V" => Fin (2*m)

theorem survival_bounds {q : ℕ} (n : ℕ) (x y : Fin q) : survival n x y ∈ Set.Icc (0:ℝ) 1 := by
  induction n generalizing x y with
  | zero => by_cases h : x = y <;> simp [survival,h]
  | succ n ih =>
    rw [survival]
    split
    · simp
    constructor
    · exact div_nonneg (sum_nonneg fun _ _ => sum_nonneg fun _ _ => (ih _ _).1) (by norm_num)
    · apply (div_le_iff₀ (by norm_num : (0:ℝ) < 4)).mpr
      calc
        _ ≤ ∑ _a : Bool, ∑ _b : Bool, (1:ℝ) :=
          sum_le_sum fun _ _ => sum_le_sum fun _ _ => (ih _ _).2
        _ = _ := by norm_num

theorem survival_pos {x y : V} (h : x ≠ y) (n : ℕ) : 0 < survival n x y := by
  induction n generalizing x y with
  | zero => simp [survival,h]
  | succ n ih =>
    rw [survival,if_neg h]
    apply div_pos _ (by norm_num)
    exact sum_pos' (fun _ _ => sum_nonneg (fun _ _ => (survival_bounds _ _ _).1))
      ⟨false,mem_univ _,sum_pos' (fun _ _ => (survival_bounds _ _ _).1)
        ⟨true,mem_univ _,ih (Reach.opposite x y false)⟩⟩

open Survival in
/-- Uniform asymptotics of the probability of avoiding a meeting, with
a strictly positive leading coefficient for each distinct starting pair. -/
theorem survival_rate (hm : 2 ≤ m) (hz : 1 < z) (hz' : z < 2) (hf : Pair.F (2*m) z = 1) :
    ∃ (c : V → V → ℝ) (θ K : ℝ), 0 < θ ∧ θ < 1/z ∧ 0 ≤ K ∧
      (∀ x y, x ≠ y → 0 < c x y) ∧ ∀ n x y,
        |survival n x y - c x y * (1/z)^n| ≤ K * θ^n := by
  have hz0 : 0 < z := by linarith
  have hp : 0 < 1/z := one_div_pos.mpr hz0
  obtain ⟨C,r,B,hC,hr,hr',hB,h⟩ := scaled_survival hm hz hz' hf
  refine ⟨fun x y => (C * cost z x y) * (1/z),r * (1/z),B * (r * (1/z)),mul_pos hr hp,
    mul_lt_of_lt_one_left hp hr',mul_nonneg hB (mul_pos hr hp).le,?_,?_⟩
  · exact fun _ _ hxy => mul_pos (mul_pos hC (cost_pos hm ⟨hz.le,hz'.le⟩ hxy)) hp
  · intro n x y
    have e := mul_le_mul_of_nonneg_right (h n x y) (pow_pos hp (n+1)).le
    have hid : z^(n+1)*(1/z)^(n+1) = 1 := by
      rw [one_div,inv_pow,mul_inv_cancel₀ (pow_ne_zero _ hz0.ne')]
    dsimp only
    rw [mul_assoc (C * cost z x y),← pow_succ',mul_assoc B,← pow_succ' (r*(1/z)),
      mul_pow,← mul_assoc B]
    have hmul := abs_mul (z^(n+1) * survival n x y - C * cost z x y) ((1/z)^(n+1))
    rw [abs_of_pos (pow_pos hp (n+1))] at hmul
    rw [← hmul,sub_mul,mul_right_comm _ (survival n x y),hid,one_mul] at e
    exact e

/-- The decay rate from the counting law is exactly the limiting ratio of
survival probabilities for two independent walks, for every distinct start. -/
theorem survival_ratio (hm : 2 ≤ m) (hz : 1 < z) (hz' : z < 2) (hf : Pair.F (2*m) z = 1)
    {x y : V} (hxy : x ≠ y) :
    Tendsto (fun n => survival (n+1) x y / survival n x y) atTop (nhds (1/z)) := by
  obtain ⟨c,θ,K,ht,htr,hK,hc,h⟩ := survival_rate hm hz hz' hf
  exact geometric_ratio (v := fun n => survival n x y) ht htr (hc x y hxy) hK (fun n => h n x y)

#print axioms survival_rate
#print axioms survival_ratio
#print axioms survival_pos
end
end Periodic

/- ================== GeneralLaw.lean ================== -/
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
