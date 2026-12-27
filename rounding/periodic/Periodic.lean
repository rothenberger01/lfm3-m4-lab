import Init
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
