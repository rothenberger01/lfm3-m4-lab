import Init

/-!
  Normal forms for repeated round-to-nearest, ties-to-even, on integer grids.
  No external library.  The word is stored *coarsest step first*:
  a letter d means that the step size grows by 2^(d+1).
  The result of 'run' is the index on the final grid.
  We first handle nonnegative integers.  Signed rounding follows by symmetry.
-/
namespace GridWords

abbrev Word := List Nat

def step (d : Nat) := 2 * 2^d

-- Half-way remainders belong to the lower cell exactly when its index is even.
def one (d x : Nat) : Nat :=
  let q := x / step d
  let r := x % step d
  if r + q % 2 ≤ 2^d then q else q+1

def run : Word → Nat → Nat
  | [], x => x
  | d :: w, x => one d (run w x)

def scale : Word → Nat
  | [] => 1
  | d :: w => step d * scale w

-- Index of the last input whose output index is ≤ y.
def edge (d y : Nat) := step d * y + 2^d - y%2

def cut : Word → Nat → Nat
  | [], y => y
  | d :: w, y => cut w (edge d y)

theorem step_ge (d : Nat) : 2 ≤ step d := by
  have h : 0 < 2^d := Nat.pow_pos (by decide)
  unfold step
  omega

theorem one_le (d x y : Nat) : one d x ≤ y ↔ x ≤ edge d y := by
  have hp : 0 < step d := by have := step_ge d; omega
  have ht : 0 < 2^d := Nat.pow_pos (by decide)
  have hr := Nat.mod_lt x hp
  have hi := Nat.mod_add_div x (step d)
  have hs : step d = 2 * 2^d := rfl
  rcases Nat.lt_trichotomy (x / step d) y with h | h | h
  · have hm := Nat.mul_le_mul_left (step d) (show x / step d + 1 ≤ y from h)
    rw [Nat.mul_add,Nat.mul_one] at hm
    unfold one edge
    dsimp only
    split <;> omega
  · subst y
    unfold one edge
    dsimp only
    split <;> omega
  · have hm := Nat.mul_le_mul_left (step d) (show y + 1 ≤ x / step d from h)
    rw [Nat.mul_add,Nat.mul_one] at hm
    unfold one edge
    dsimp only
    split <;> omega

theorem run_le (w : Word) (x y : Nat) : run w x ≤ y ↔ x ≤ cut w y := by
  induction w generalizing y with
  | nil => simp [run,cut]
  | cons d w ih => rw [run,cut,one_le,ih]

theorem edge_even (d c y : Nat) :
    edge d (2*c+y) = 2*(step d*c) + edge d y := by
  have h : (2*c+y)%2 = y%2 := by omega
  have hp : 0 < 2^d := Nat.pow_pos (by decide)
  unfold edge
  rw [h,Nat.mul_add,Nat.mul_left_comm (step d) 2 c]
  omega

theorem edge_mirror (d y z : Nat) (h : (y+z)%2=1) :
    edge d y + edge d z + 1 = step d * (y+z+1) := by
  have hp : 0 < 2^d := Nat.pow_pos (by decide)
  have hs : step d = 2 * 2^d := rfl
  unfold edge
  rw [Nat.mul_add (step d) (y+z),Nat.mul_one,Nat.mul_add]
  omega

theorem cut_even (w : Word) (c y : Nat) :
    cut w (2*c+y) = scale w * (2*c) + cut w y := by
  induction w generalizing c y with
  | nil => simp [cut,scale]
  | cons d w ih =>
    rw [cut,edge_even,ih,cut,scale]
    have h : scale w * (2 * (step d * c)) = step d * scale w * (2*c) := by
      ac_rfl
    rw [h]

theorem cut_mirror (w : Word) (y z : Nat) (h : (y+z)%2=1) :
    cut w y + cut w z + 1 = scale w * (y+z+1) := by
  induction w generalizing y z with
  | nil => simp [cut,scale]
  | cons d w ih =>
    have h1 := edge_mirror d y z h
    have h2 : step d * (y+z+1) = 2 * (2^d * (y+z+1)) := by
      unfold step
      rw [Nat.mul_assoc]
    have h3 : (edge d y + edge d z)%2=1 := by omega
    rw [cut,cut,ih _ _ h3,h1,scale]
    ac_rfl

def radius (w : Word) := cut w 0

theorem r_small (w : Word) : radius (0 :: w) + radius w + 1 = 2 * scale w := by
  have h := cut_mirror w 1 0 (by decide)
  change cut w 1 + cut w 0 + 1 = 2 * scale w
  omega

theorem r_large (d : Nat) (w : Word) :
    2 * radius ((d+1) :: w) = scale ((d+1) :: w) + 2 * radius w := by
  have h : edge (d+1) 0 = 2 * 2^d + 0 := by
    simp [edge,Nat.pow_succ,Nat.mul_comm]
  unfold radius
  rw [cut,h,cut_even,scale,step,Nat.pow_succ,Nat.mul_add]
  have hn : 2 * (scale w * (2 * 2^d)) = 2 * (2^d * 2) * scale w := by ac_rfl
  rw [hn]

theorem scale_pos (w : Word) : 0 < scale w := by
  induction w with
  | nil => decide
  | cons d w ih =>
    rw [scale]
    exact Nat.mul_pos (by have := step_ge d; omega) ih

theorem scale_double (d : Nat) (w : Word) : 2 * scale w ≤ scale (d::w) :=
  Nat.mul_le_mul_right (scale w) (step_ge d)

theorem scale_quad (d : Nat) (w : Word) : 4 * scale w ≤ scale ((d+1)::w) := by
  rw [scale]
  apply Nat.mul_le_mul_right
  have h := step_ge d
  unfold step at *
  rw [Nat.pow_succ]
  omega

theorem scale_eight (d : Nat) (w : Word) : 8 * scale w ≤ scale ((d+1+1)::w) := by
  rw [scale]
  apply Nat.mul_le_mul_right
  have h := step_ge d
  unfold step at *
  rw [Nat.pow_succ,Nat.pow_succ]
  omega

theorem scale_small (w : Word) : scale (0::w) = 2 * scale w := rfl

theorem bounds (w : Word) :
    radius w < scale w ∧ 4 * radius w < 3 * scale w ∧
    (scale w = 1 ∨ scale w ≤ 2 * radius w) := by
  induction w with
  | nil => decide
  | cons d w ih =>
    have ha := scale_pos w
    cases d with
    | zero =>
      have h := r_small w
      rw [scale_small]
      omega
    | succ d =>
      have h := r_large d w
      have hs := scale_quad d w
      omega

-- The only local collapse needed is 2 binary levels = 1 followed by 1.
theorem pair (x : Nat) : one 1 x = one 0 (one 0 x) := by
  simp only [one,step,Nat.pow_zero,Nat.pow_one]
  split <;> split <;> split <;> omega

def norm : Word → Word
  | [] => []
  | 1 :: w => 0 :: 0 :: norm w
  | d :: w => d :: norm w

def canonical (w : Word) : Prop := 1 ∉ w

theorem norm_ok (w : Word) : canonical (norm w) := by
  induction w with
  | nil => simp [norm,canonical]
  | cons d w ih =>
    unfold canonical at *
    rcases d with _ | _ | d <;> simp [norm,ih]

theorem norm_run (w : Word) (x : Nat) : run (norm w) x = run w x := by
  induction w with
  | nil => rfl
  | cons d w ih =>
    rcases d with _ | _ | d <;> simp [norm,run,ih,pair]

theorem scale_pow (w : Word) : scale w = 2 ^ (w.map Nat.succ).sum := by
  induction w with
  | nil => rfl
  | cons d w ih =>
    simp only [scale,step,ih,List.map_cons,List.sum_cons,Nat.pow_add,Nat.pow_succ]
    ac_rfl

theorem scale_sep (u v : Word) (h : scale u < scale v) : 2*scale u ≤ scale v := by
  rw [scale_pow,scale_pow] at *
  have h1 : (u.map Nat.succ).sum < (v.map Nat.succ).sum := by
    apply Nat.lt_of_not_ge
    intro h2
    have hm := Nat.pow_le_pow_right (show 0 < 2 by decide) h2
    omega
  have hm := Nat.pow_le_pow_right (show 0 < 2 by decide)
     (show (u.map Nat.succ).sum + 1 ≤ (v.map Nat.succ).sum from h1)
  rw [Nat.pow_succ] at hm
  omega

theorem same_radius_scale (u v : Word) (h : radius u = radius v) : scale u = scale v := by
  have h1 := bounds u
  have h2 := bounds v
  rcases Nat.lt_trichotomy (scale u) (scale v) with hm | hm | hm
  · have := scale_sep _ _ hm; omega
  · exact hm
  · have := scale_sep _ _ hm; omega

theorem different_last (d : Nat) (u v : Word)
    (hs : scale (0::u) = scale ((d+1+1)::v)) :
    radius ((d+1+1)::v) < radius (0::u) := by
  have h0 := bounds u
  have h1 := bounds v
  have h2 := scale_eight d v
  have h3 := r_large (d+1) v
  have h4 := r_small u
  rw [scale_small] at hs
  -- Scale u is a multiple of four here.
  have h5 : ∃ q, scale u = 4*q := by
    rw [scale,step,Nat.pow_succ,Nat.pow_succ] at hs
    refine ⟨2^d * scale v, ?_⟩
    have hn : 2 * (2^d * 2 * 2) * scale v = 8 * (2^d * scale v) := by
      change 2 * (2^d * 2 * 2) * scale v = (2*2*2) * (2^d * scale v)
      ac_rfl
    omega
  obtain ⟨q,hq⟩ := h5
  omega

theorem canonical_unique (u v : Word) (hu : canonical u) (hv : canonical v)
    (hr : radius u = radius v) : u = v := by
  induction u generalizing v with
  | nil =>
    cases v with
    | nil => rfl
    | cons d v =>
      have hs := same_radius_scale _ _ hr
      have := scale_double d v
      have := scale_pos v
      change 1 = _ at hs
      omega
  | cons d u ih =>
    have hp := scale_pos u
    have hd := scale_double d u
    cases v with
    | nil =>
      have hs := same_radius_scale _ _ hr
      change _ = 1 at hs
      omega
    | cons e v =>
      have hs := same_radius_scale _ _ hr
      unfold canonical at hu hv
      simp only [List.mem_cons,not_or] at hu hv
      rcases d with _ | _ | d <;> rcases e with _ | _ | e
      · rw [scale_small,scale_small] at hs
        have hu' := r_small u
        have hv' := r_small v
        have he : radius u = radius v := by omega
        rw [ih v hu.2 hv.2 he]
      · exact (hv.1 rfl).elim
      · have h := different_last e u v hs; omega
      · exact (hu.1 rfl).elim
      · exact (hu.1 rfl).elim
      · exact (hu.1 rfl).elim
      · have h := different_last d v u hs.symm; omega
      · exact (hv.1 rfl).elim
      · have h1 := r_large (d+1) u
        have h2 := r_large (e+1) v
        have he : radius u = radius v := by omega
        have hw := ih v hu.2 hv.2 he
        subst v
        have hmul : step (d+2) = step (e+2) :=
          Nat.eq_of_mul_eq_mul_right hp hs
        unfold step at hmul
        have ht := Nat.eq_of_mul_eq_mul_left (by decide : 0 < 2) hmul
        have hde := (Nat.pow_right_inj (by decide : 1 < 2)).mp ht
        rw [hde]

theorem equal_radius (u v : Word) (h : ∀ x, run u x = run v x) : radius u = radius v := by
  have aux (a b : Word) (ab : ∀ x, run a x = run b x) : radius a ≤ radius b := by
    apply (run_le b (radius a) 0).mp
    rw [← ab]
    exact (run_le a (radius a) 0).mpr (Nat.le_refl _)
  exact Nat.le_antisymm (aux u v h) (aux v u (fun x => (h x).symm))

/-- Decidable equivalence for unbounded binary rounding chains. -/
theorem normal_form (u v : Word) :
    (∀ x, run u x = run v x) ↔ norm u = norm v := by
  constructor
  · intro h
    apply canonical_unique _ _ (norm_ok u) (norm_ok v)
    apply equal_radius
    intro x
    simpa only [norm_run] using h x
  · intro h x
    rw [← norm_run u x,← norm_run v x,h]

/-- Separation by the first input outside the smaller zero cell. -/
theorem witness (u v : Word) (h : norm u ≠ norm v) :
    let x := min (radius u) (radius v) + 1
    run u x ≠ run v x := by
  have ne : radius u ≠ radius v := by
    intro heq
    have hu := equal_radius (norm u) u (norm_run u)
    have hv := equal_radius (norm v) v (norm_run v)
    exact h (canonical_unique _ _ (norm_ok u) (norm_ok v) (by omega))
  dsimp only
  let x := min (radius u) (radius v) + 1
  have hx : x = min (radius u) (radius v) + 1 := rfl
  have ht := run_le u x 0
  have hs := run_le v x 0
  change (run u x ≤ 0 ↔ x ≤ radius u) at ht
  change (run v x ≤ 0 ↔ x ≤ radius v) at hs
  change run u x ≠ run v x
  omega

def signed (w : Word) (x : Int) : Int :=
  if x < 0 then -(run w x.natAbs : Int) else (run w x.natAbs : Int)

theorem signed_normal_form (u v : Word) :
    (∀ x, signed u x = signed v x) ↔ norm u = norm v := by
  constructor
  · intro h
    apply (normal_form u v).mp
    intro x
    have := h (x : Int)
    have hpos : ¬ (x : Int) < 0 := by omega
    simp [signed,hpos] at this
    omega
  · intro h x
    simp [signed,(normal_form _ _).mpr h]

/-- Read out in units of the original integer grid. -/
def value (w : Word) (x : Nat) := scale w * run w x

theorem value_zero (w : Word) (x : Nat) :
    value w x = 0 ↔ x ≤ radius w := by
  have hp := scale_pos w
  have hi := run_le w x 0
  change run w x ≤ 0 ↔ x ≤ radius w at hi
  unfold value
  rw [Nat.mul_eq_zero]
  omega

def first (u v : Word) := min (radius u) (radius v) + 1

theorem before (u v : Word) (x : Nat) (hx : x < first u v) :
    value u x = 0 ∧ value v x = 0 := by
  rw [value_zero,value_zero]
  unfold first at hx
  omega

theorem value_witness (u v : Word) (h : norm u ≠ norm v) :
    value u (first u v) ≠ value v (first u v) := by
  have ne : radius u ≠ radius v := by
    intro heq
    have hu := equal_radius (norm u) u (norm_run u)
    have hv := equal_radius (norm v) v (norm_run v)
    exact h (canonical_unique _ _ (norm_ok u) (norm_ok v) (by omega))
  intro bad
  have h1 := value_zero u (first u v)
  have h2 := value_zero v (first u v)
  rw [bad] at h1
  have hx : first u v = min (radius u) (radius v) + 1 := rfl
  omega

theorem value_normal_form (u v : Word) :
    (∀ x, value u x = value v x) ↔ norm u = norm v := by
  constructor
  · intro e
    by_cases h : norm u = norm v
    · exact h
    · exact (value_witness u v h (e _)).elim
  · intro h x
    have e := (normal_form u v).mpr h
    have s := same_radius_scale u v (equal_radius u v e)
    unfold value
    rw [s,e]

theorem first_disagreement (u v : Word) (h : norm u ≠ norm v) :
    value u (first u v) ≠ value v (first u v) ∧
    (∀ x, x < first u v → value u x = value v x) := by
  refine ⟨value_witness u v h, ?_⟩
  intro x hx
  obtain ⟨h1,h2⟩ := before u v x hx
  rw [h1,h2]

def signedValue (w : Word) (x : Int) : Int :=
  if x < 0 then -(value w x.natAbs : Int) else (value w x.natAbs : Int)

theorem signed_value_normal_form (u v : Word) :
    (∀ x, signedValue u x = signedValue v x) ↔ norm u = norm v := by
  constructor
  · intro h
    apply (value_normal_form u v).mp
    intro x
    have hx := h (x : Int)
    have hpos : ¬ (x : Int) < 0 := by omega
    simp [signedValue,hpos] at hx
    omega
  · intro h x
    simp [signedValue,(value_normal_form _ _).mpr h]

#print axioms normal_form
#print axioms witness
#print axioms signed_normal_form
#print axioms value_normal_form
#print axioms first_disagreement
#print axioms signed_value_normal_form

end GridWords
/-!
  Full radix classification. The gap alphabet still uses d for d+1 digits.
  The base b now need not be a power of two.
-/
namespace GridWords.General
abbrev Word := List Nat

def step (b d : Nat) := b^(d+1)

def one (b d x : Nat) : Nat :=
  let n := step b d
  let q := x / n
  let r := x % n
  if 2*r + q%2 ≤ n then q else q+1

def run (b : Nat) : Word → Nat → Nat
  | [], x => x
  | d :: w, x => one b d (run b w x)

def scale (b : Nat) : Word → Nat
  | [] => 1
  | d :: w => step b d * scale b w

def edge (b d y : Nat) := step b d * y + (step b d - y%2)/2

def cut (b : Nat) : Word → Nat → Nat
  | [], y => y
  | d :: w, y => cut b w (edge b d y)

def radius (b : Nat) (w : Word) := cut b w 0
def value (b : Nat) (w : Word) (x : Nat) := scale b w * run b w x
def zvalue (b : Nat) (w : Word) (x : Int) : Int :=
  if x < 0 then -(value b w x.natAbs : Int) else (value b w x.natAbs : Int)

variable {b : Nat}

theorem step_pos (hb : 0<b) (d : Nat) : 0 < step b d := Nat.pow_pos hb

theorem scale_pos (hb : 0<b) (w : Word) : 0 < scale b w := by
  induction w with
  | nil => exact Nat.zero_lt_one
  | cons d w ih => exact Nat.mul_pos (step_pos hb d) ih

theorem one_le (hb : 0<b) (d x y : Nat) : one b d x ≤ y ↔ x ≤ edge b d y := by
  have hp := step_pos hb d
  have hr := Nat.mod_lt x hp
  have hi := Nat.mod_add_div x (step b d)
  rcases Nat.lt_trichotomy (x / step b d) y with h | h | h
  · have hm := Nat.mul_le_mul_left (step b d) (show x / step b d + 1 ≤ y from h)
    rw [Nat.mul_add,Nat.mul_one] at hm
    unfold one edge
    dsimp only
    split <;> omega
  · subst y
    unfold one edge
    dsimp only
    split <;> omega
  · have hm := Nat.mul_le_mul_left (step b d) (show y + 1 ≤ x / step b d from h)
    rw [Nat.mul_add,Nat.mul_one] at hm
    unfold one edge
    dsimp only
    split <;> omega

theorem run_le (hb : 0<b) (w : Word) (x y : Nat) :
    run b w x ≤ y ↔ x ≤ cut b w y := by
  induction w generalizing y with
  | nil => simp [run,cut]
  | cons d w ih => rw [run,cut,one_le hb,ih]

theorem zero_iff (hb : 0<b) (w : Word) (x : Nat) :
    value b w x = 0 ↔ x ≤ radius b w := by
  have hp := scale_pos hb w
  have h := run_le hb w x 0
  change run b w x ≤ 0 ↔ x ≤ radius b w at h
  unfold value
  rw [Nat.mul_eq_zero]
  omega

theorem radius_eq (hb : 0<b) (u v : Word)
    (h : ∀ x, value b u x = value b v x) : radius b u = radius b v := by
  have aux (p q : Word) (e : ∀ x, value b p x = value b q x) :
      radius b p ≤ radius b q := by
    apply (zero_iff hb q _).mp
    rw [← e]
    exact (zero_iff hb p _).mpr (Nat.le_refl _)
  exact Nat.le_antisymm (aux u v h) (aux v u (fun x => (h x).symm))

theorem signed_iff (b : Nat) (u v : Word) :
    (∀ x, zvalue b u x = zvalue b v x) ↔ (∀ x, value b u x = value b v x) := by
  constructor
  · intro h x
    have t := h (x : Int)
    have hp : ¬(x : Int) < 0 := by omega
    simp [zvalue,hp] at t
    omega
  · intro h x
    simp [zvalue,h]

theorem scale_pow (b : Nat) (w : Word) : scale b w = b ^ (w.map Nat.succ).sum := by
  induction w with
  | nil => rfl
  | cons d w ih =>
    simp only [scale,step,ih,List.map_cons,List.sum_cons,Nat.pow_add,Nat.pow_succ]

theorem parity (d : Nat) : step b d % 2 = b%2 := by
  induction d with
  | zero => simp [step]
  | succ d ih =>
    have hp : step b (d+1) = step b d * b := Nat.pow_succ b (d+1)
    rw [hp,Nat.mul_mod,ih]
    have : b%2 = 0 ∨ b%2 = 1 := by omega
    rcases this with h|h <;> rw [h] <;> decide

-- Odd radices: all chains with the same final scale agree.
theorem odd_cut (odd : b%2=1) (w : Word) (y : Nat) :
    2*cut b w y + 1 = scale b w * (2*y+1) := by
  induction w generalizing y with
  | nil => simp [cut,scale]
  | cons d w ih =>
    have h1 : step b d%2=1 := (parity d).trans odd
    have aux : 2*edge b d y + 1 = step b d * (2*y+1) := by
      unfold edge
      rw [Nat.mul_add (step b d),Nat.mul_one,Nat.mul_left_comm (step b d) 2 y]
      omega
    rw [cut,ih,aux,scale]
    ac_rfl

theorem odd_normal_form (odd : b%2=1) (u v : Word) :
    (∀ x, zvalue b u x = zvalue b v x) ↔ scale b u = scale b v := by
  have hb : 0<b := by omega
  rw [signed_iff]
  constructor
  · intro h
    have a := odd_cut odd u 0
    have d := odd_cut odd v 0
    have e := radius_eq hb u v h
    unfold radius at e
    simp only [Nat.mul_zero, Nat.zero_add, Nat.mul_one] at a d
    omega
  · intro h x
    have cuts (y : Nat) : cut b u y = cut b v y := by
      have a := odd_cut odd u y
      have d := odd_cut odd v y
      rw [h] at a
      omega
    have eq : run b u x = run b v x := by
      apply Nat.le_antisymm
      · rw [run_le hb,cuts,← run_le hb]
        exact Nat.le_refl _
      · rw [run_le hb,← cuts,← run_le hb]
        exact Nat.le_refl _
    unfold value
    rw [eq,h]

-- Two symmetries of the right boundary of the preimage.
theorem edge_even (b d c y : Nat) :
    edge b d (2*c+y) = 2*(step b d*c) + edge b d y := by
  have h : (2*c+y)%2 = y%2 := by omega
  unfold edge
  rw [h,Nat.mul_add,Nat.mul_left_comm (step b d) 2 c]
  omega

theorem edge_mirror (hb : 0<b) (d y z : Nat) (h : (y+z)%2=1) :
    edge b d y + edge b d z + 1 = step b d * (y+z+1) := by
  have hp := step_pos hb d
  unfold edge
  rw [Nat.mul_add (step b d) (y+z),Nat.mul_one,Nat.mul_add]
  omega

theorem cut_even (b : Nat) (w : Word) (c y : Nat) :
    cut b w (2*c+y) = scale b w * (2*c) + cut b w y := by
  induction w generalizing c y with
  | nil => simp [cut,scale]
  | cons d w ih =>
    rw [cut,edge_even,ih,cut,scale]
    have h : scale b w * (2 * (step b d * c)) = step b d * scale b w * (2*c) := by
      ac_rfl
    rw [h]

theorem cut_mirror (hb : 0<b) (w : Word) (y z : Nat) (h : (y+z)%2=1) :
    cut b w y + cut b w z + 1 = scale b w * (y+z+1) := by
  induction w generalizing y z with
  | nil => simp [cut,scale]
  | cons d w ih =>
    have h1 := edge_mirror hb d y z h
    have h2 : ∃ p, step b d * (y+z+1) = 2*p := by
      have e : y+z+1 = 2*((y+z+1)/2) := by omega
      refine ⟨step b d * ((y+z+1)/2), ?_⟩
      conv => lhs; rw [e]
      ac_rfl
    obtain ⟨p,hp⟩ := h2
    have h3 : (edge b d y + edge b d z)%2=1 := by omega
    rw [cut,cut,ih _ _ h3,h1,scale]
    ac_rfl

theorem even_radius (hb : 0<b) (even : b%2=0) (d : Nat) (w : Word) :
    if (step b d / 2)%2 = 0 then
      2*radius b (d::w) = scale b (d::w) + 2*radius b w
    else
      2*radius b (d::w) + 2*radius b w + 2 = scale b (d::w) + 2*scale b w := by
  have h1 : step b d % 2 = 0 := (parity d).trans even
  have h2 : 2 * (step b d / 2) = step b d := by omega
  have h3 : radius b (d::w) = cut b w (step b d / 2) := by
    simp [radius,cut,edge]
  have h4 : 2 * (scale b w * (step b d / 2)) = scale b (d::w) := by
    rw [scale, Nat.mul_left_comm, h2, Nat.mul_comm]
  split
  next h =>
    have e : cut b w (step b d / 2) =
        scale b w * (step b d / 2) + radius b w := by
      have m : step b d / 2 = 2*(step b d / 2 / 2)+0 := by omega
      have a := cut_even b w (step b d / 2 / 2) 0
      simp only [Nat.add_zero] at a m
      rw [← m] at a
      exact a
    omega
  next h =>
    have a := cut_mirror hb w (step b d / 2) 0 (by omega)
    simp only [Nat.add_zero,Nat.mul_add,Nat.mul_one] at a
    unfold radius at *
    omega

theorem scale_ge (hb : 4≤b) (d : Nat) (w : Word) :
    4*scale b w ≤ scale b (d::w) := by
  rw [scale]
  apply Nat.mul_le_mul_right
  have h := Nat.pow_le_pow_right (by omega : 0<b) (show 1≤d+1 by omega)
  rw [Nat.pow_one] at h
  exact Nat.le_trans hb h

theorem scale_sep (hb : 4≤b) (u v : Word) (h : scale b u < scale b v) :
    4*scale b u ≤ scale b v := by
  rw [scale_pow,scale_pow] at *
  have h1 : (u.map Nat.succ).sum < (v.map Nat.succ).sum := by
    apply Nat.lt_of_not_ge
    intro h2
    have := Nat.pow_le_pow_right (by omega : 0<b) h2
    omega
  have hm := Nat.pow_le_pow_right (by omega : 0<b)
     (show (u.map Nat.succ).sum + 1 ≤ (v.map Nat.succ).sum from h1)
  rw [Nat.pow_succ,Nat.mul_comm] at hm
  exact Nat.le_trans (Nat.mul_le_mul_right _ hb) hm

theorem bounds (hb : 4≤b) (even : b%2=0) (w : Word) :
    radius b w < scale b w ∧ 4*radius b w < 3*scale b w ∧
    (scale b w = 1 ∨ scale b w ≤ 2*radius b w) := by
  induction w with
  | nil => simp [radius,cut,scale]
  | cons d w ih =>
    have hr := even_radius (by omega : 0<b) even d w
    have hs := scale_ge hb d w
    split at hr <;> omega

theorem previous_bounds (hb : 4≤b) (even : b%2=0) (d : Nat) (w : Word) :
    2*radius b (d::w) + 2 ≤ scale b (d::w) + 2*scale b w ∧
    2*scale b (d::w) + scale b w ≤ 4*radius b (d::w) + 3 := by
  have a := bounds hb even w
  have h := even_radius (by omega : 0<b) even d w
  split at h <;> omega

theorem same_scale (hb : 4≤b) (even : b%2=0) (u v : Word)
    (hr : radius b u = radius b v) : scale b u = scale b v := by
  have a := bounds hb even u
  have c := bounds hb even v
  rcases Nat.lt_trichotomy (scale b u) (scale b v) with h|h|h
  · have := scale_sep hb u v h; omega
  · exact h
  · have := scale_sep hb v u h; omega

theorem restore_scale (hb : 4≤b) (even : b%2=0) (u v : Word) (d e : Nat)
    (hr : radius b (d::u) = radius b (e::v))
    (hs : scale b (d::u) = scale b (e::v)) : scale b u = scale b v := by
  have a := previous_bounds hb even d u
  have c := previous_bounds hb even e v
  rcases Nat.lt_trichotomy (scale b u) (scale b v) with h|h|h
  · have := scale_sep hb u v h; omega
  · exact h
  · have := scale_sep hb v u h; omega

theorem even_unique (hb : 4≤b) (even : b%2=0) (u v : Word)
    (hr : radius b u = radius b v) : u = v := by
  have pos : 0<b := by omega
  induction u generalizing v with
  | nil =>
    cases v with
    | nil => rfl
    | cons d v =>
      have h := same_scale hb even _ _ hr
      have := scale_ge hb d v
      have := scale_pos pos v
      rw [scale] at h
      omega
  | cons d u ih =>
    have hp := scale_pos pos u
    have hd := scale_ge hb d u
    cases v with
    | nil =>
      have h := same_scale hb even _ _ hr
      change scale b (d::u) = 1 at h
      omega
    | cons e v =>
      have hs := same_scale hb even _ _ hr
      have k := restore_scale hb even u v d e hr hs
      have de : d=e := by
        have e1 := hs
        rw [scale,scale,k] at e1
        have e2 := Nat.eq_of_mul_eq_mul_right (scale_pos pos v) e1
        unfold step at e2
        have h := (Nat.pow_right_inj (by omega : 1<b)).mp e2
        omega
      subst e
      have a := even_radius pos even d u
      have c := even_radius pos even d v
      have h : radius b u = radius b v := by
        split at a <;> split at c <;> omega
      rw [ih v h]

theorem even_normal_form (hb : 4≤b) (even : b%2=0) (u v : Word) :
    (∀ x, zvalue b u x = zvalue b v x) ↔ u=v := by
  rw [signed_iff]
  constructor
  · intro h
    exact even_unique hb even _ _ (radius_eq (by omega) _ _ h)
  · intro h x
    rw [h]

theorem binary_agrees (w : Word) (x : Nat) :
    value 2 w x = GridWords.value w x := by
  have step2 (d : Nat) : step 2 d = GridWords.step d := by
    simp [step,GridWords.step,Nat.pow_succ,Nat.mul_comm]
  have a : scale 2 w = GridWords.scale w := by
    induction w with
    | nil => rfl
    | cons d w ih => rw [scale,GridWords.scale,step2,ih]
  have c : run 2 w x = GridWords.run w x := by
    clear a
    induction w with
    | nil => rfl
    | cons d w ih =>
      rw [run,GridWords.run,ih]
      unfold one GridWords.one
      dsimp only
      rw [step2]
      have h : GridWords.step d = 2 * 2^d := rfl
      split <;> split <;> omega
  unfold value GridWords.value
  rw [a,c]

theorem classification (hb : 2≤b) (u v : Word) :
    (∀ x, zvalue b u x = zvalue b v x) ↔
      if b%2=1 then scale b u = scale b v
      else if b=2 then GridWords.norm u = GridWords.norm v
      else u=v := by
  split
  next odd => exact odd_normal_form odd u v
  next h =>
    split
    next h2 =>
      subst b
      rw [signed_iff,← GridWords.value_normal_form]
      simp only [binary_agrees]
    next h2 =>
      exact even_normal_form (by omega) (by omega) u v


theorem binary_radius (w : Word) : radius 2 w = GridWords.radius w := by
  apply Nat.le_antisymm
  · apply (GridWords.value_zero w _).mp
    rw [← binary_agrees]
    exact (zero_iff (by decide) w _).mpr (Nat.le_refl _)
  · apply (zero_iff (by decide : 0<2) w _).mp
    rw [binary_agrees]
    exact (GridWords.value_zero w _).mpr (Nat.le_refl _)

theorem complete_invariant (hb : 2≤b) (u v : Word) :
    (∀ x, zvalue b u x = zvalue b v x) ↔ radius b u = radius b v := by
  constructor
  · intro h
    exact radius_eq (by omega) _ _ ((signed_iff _ _ _).mp h)
  · intro h
    apply (classification hb u v).mpr
    split
    next odd =>
      have a := odd_cut odd u 0
      have d := odd_cut odd v 0
      unfold radius at h
      simp only [Nat.mul_zero, Nat.zero_add, Nat.mul_one] at a d
      omega
    next even =>
      split
      next eq =>
        subst b
        rw [binary_radius,binary_radius] at h
        have hu := GridWords.equal_radius _ _ (GridWords.norm_run u)
        have hv := GridWords.equal_radius _ _ (GridWords.norm_run v)
        exact GridWords.canonical_unique _ _ (GridWords.norm_ok u) (GridWords.norm_ok v) (by omega)
      next ne =>
        exact even_unique (by omega) (by omega) _ _ h

def first (b : Nat) (u v : Word) := min (radius b u) (radius b v) + 1

theorem first_disagreement (hb : 2≤b) (u v : Word)
    (h : ¬ (∀ x, zvalue b u x = zvalue b v x)) :
    value b u (first b u v) ≠ value b v (first b u v) ∧
    (∀ x, x < first b u v → value b u x = value b v x) := by
  have ne : radius b u ≠ radius b v := fun eq => h ((complete_invariant hb u v).mpr eq)
  have pos : 0<b := by omega
  constructor
  · intro bad
    have a := zero_iff pos u (first b u v)
    have c := zero_iff pos v (first b u v)
    rw [bad] at a
    have hx : first b u v = min (radius b u) (radius b v) + 1 := rfl
    omega
  · intro x hx
    unfold first at hx
    have a := (zero_iff pos u x).mpr (by omega)
    have c := (zero_iff pos v x).mpr (by omega)
    rw [a,c]

#print axioms classification
#print axioms complete_invariant
#print axioms first_disagreement

end GridWords.General
