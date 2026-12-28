/- An assignment of d field positions to d observed columns.
   A completion of d-1 exact bindings is unique when the first row is
   injective. No assumption is made about whether an assignment is true in
   the model, or whether the model will continue the pattern. -/
namespace Slots
variable {d : Nat} {Value : Type}
def Assignment (p : Fin d → Fin d) : Prop :=
    (∀ i j, p i = p j → i = j) ∧ (∀ y, ∃ i, p i = y)

/-- Two assignments that match the same completed d-1 field values
    agree also at the remaining field. -/
theorem unique {val : Fin d → Value} (different : ∀ i j, val i = val j → i = j)
    {p q : Fin d → Fin d} (hp : Assignment p) (hq : Assignment q)
    (last : Fin d) (bound : ∀ i, i ≠ last → val (p i) = val (q i)) :
    p = q := by
  have atOther : ∀ i, i ≠ last → p i = q i := by
    intro i h
    exact different _ _ (bound i h)
  funext i
  by_cases hi : i = last
  · subst i
    obtain ⟨j, hj⟩ := hq.2 (p last)
    have eq : j = last := by
      by_cases h : j = last
      · exact h
      · exact hp.1 _ _ ((atOther j h).trans hj)
    subst j
    exact hj.symm
  · exact atOther i hi

/-- Under the same hypothesis, both assignments pick the same sequence
    from every subsequent row, even a row with repeated values. -/
theorem remaining {val : Fin d → Value} (different : ∀ i j, val i = val j → i = j)
    {p q : Fin d → Fin d} (hp : Assignment p) (hq : Assignment q)
    (last : Fin d) (bound : ∀ i, i ≠ last → val (p i) = val (q i))
    (row : Fin d → Value) : (fun i => row (p i)) = (fun i => row (q i)) := by
  rw [unique different hp hq last bound]

/-- Without distinct observations, two orders really can agree on the
    first row and disagree on the next one. -/
theorem ambiguous :
    let p : Fin 2 → Fin 2 := fun i => i
    let q : Fin 2 → Fin 2 := fun i => if i = 0 then 1 else 0
    let first : Fin 2 → Nat := fun _ => 7
    let second : Fin 2 → Nat := fun i => i.val
    Assignment p ∧ Assignment q ∧
    (∀ i, first (p i) = first (q i)) ∧ second (p 0) ≠ second (q 0) := by
  dsimp [Assignment]
  decide
end Slots
