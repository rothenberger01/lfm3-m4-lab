/- Snapshots of verified rows must not alias speculative scratch rows.
   Positions denote absolute token indices. These lemmas concern indexing,
   not the numerical implementation or the accuracy of draft proposals. -/
namespace Window

private theorem closeQuot (a b p : Nat) (near : b < a + p)
    (same : a % p = b % p) : b / p ≤ a / p := by
  apply Classical.byContradiction
  intro bad
  have h : a / p + 1 ≤ b / p := by omega
  have m := Nat.mul_le_mul_left p h
  rw [Nat.mul_add, Nat.mul_one] at m
  have ha := Nat.div_add_mod a p
  have hb := Nat.div_add_mod b p
  omega

theorem unique (a b p : Nat) (u : a < b + p) (v : b < a + p)
    (eq : a % p = b % p) : a = b := by
  have q := Nat.le_antisymm (closeQuot a b p v eq) (closeQuot b a p u eq.symm)
  have x := Nat.div_add_mod a p
  have y := Nat.div_add_mod b p
  rw [q] at y
  omega

/-- The union of the last w target positions and m speculative positions
    consists of at most w+m consecutive integers. -/
theorem keep (w m pitch pos a b : Nat) (fits : w + m ≤ pitch)
    (ha : pos - w ≤ a ∧ a < pos + m) (hb : pos - w ≤ b ∧ b < pos + m)
    (eq : a % pitch = b % pitch) : a = b := by
  apply unique a b pitch _ _ eq <;> omega

def loc (sink pitch t : Nat) : Nat :=
  if t < sink then t else sink + (t - sink) % pitch

theorem bound (s p i : Nat) (hp : p > 0) : loc s p i < s + p := by
  have h := Nat.mod_lt (i - s) hp
  unfold loc
  split <;> omega

/-- The draft cache retains an initial range and an independent rolling band.
    The extra m slots keep temporary draft rows disjoint from live history. -/
theorem prefixRing (s w m pos a b : Nat)
    (ha : a < s ∨ (pos - w ≤ a ∧ a < pos + m))
    (hb : b < s ∨ (pos - w ≤ b ∧ b < pos + m))
    (eq : loc s (w+m) a = loc s (w+m) b) : a = b := by
  unfold loc at eq
  split at eq
  · split at eq <;> omega
  · split at eq
    · omega
    · have e := Nat.add_left_cancel eq
      have u := unique (a-s) (b-s) (w+m) (by omega) (by omega) e
      omega

theorem tooSmall (p : Nat) (hp : 0 < p) : 0 ≠ p ∧ 0 % p = p % p := by
  simp [Nat.ne_of_gt hp |>.symm]

#print axioms unique
#print axioms keep
#print axioms bound
#print axioms prefixRing
#print axioms tooSmall
end Window
