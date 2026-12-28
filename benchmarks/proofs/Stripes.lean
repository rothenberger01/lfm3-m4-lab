/- Integer schedule for stripe.transform. All sizes below are abstract.
   An item is one threadgroup. It computes a pack of queries and one
   stripe group. 'c' nearby packs visit a stripe group consecutively.
   A final slot of width 'lanes' selects an individual stripe. -/
namespace Stripes

def join (q r b : Nat) := r + q*b

private theorem high {q r b : Nat} (h : r < b) : join q r b / b = q := by
  unfold join
  rw [Nat.add_mul_div_right _ _ (by omega : 0 < b), Nat.div_eq_of_lt h, Nat.zero_add]

private theorem low {q r b : Nat} (h : r < b) : join q r b % b = r := by
  unfold join
  rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt h]

private theorem rebuild (i b : Nat) : join (i/b) (i%b) b = i := by
  unfold join
  rw [Nat.mul_comm, Nat.mod_add_div]

private theorem fits {q r b top : Nat} (h : r < b) :
    join q r b < top*b ↔ q < top := by
  rw [← Nat.div_lt_iff_lt_mul (by omega : 0 < b), high h]

def pack (i c b : Nat) := join (i/(c*b)) (i%c) c
def band (i c b : Nat) := (i/c)%b
def index (p s c b : Nat) := join (join (p/c) s b) (p%c) c

theorem recover (i c b : Nat) (hc : 0 < c) :
    index (pack i c b) (band i c b) c b = i := by
  unfold index pack band
  rw [high (Nat.mod_lt i hc), low (Nat.mod_lt i hc), ← Nat.div_div_eq_div_mul, rebuild, rebuild]

theorem place (p s c b : Nat) (hc : 0 < c) (hs : s < b) :
    pack (index p s c b) c b = p ∧ band (index p s c b) c b = s := by
  unfold pack index band
  rw [← Nat.div_div_eq_div_mul, high (Nat.mod_lt p hc), high hs, low (Nat.mod_lt p hc), rebuild, low hs]
  exact ⟨rfl, rfl⟩

theorem bounds (i groups c b : Nat) (hc : 0 < c) (hb : 0 < b)
    (hi : i < groups*c*b) :
    pack i c b < groups*c ∧ band i c b < b := by
  constructor
  · apply (fits (Nat.mod_lt i hc)).mpr
    apply (Nat.div_lt_iff_lt_mul (Nat.mul_pos hc hb)).mpr
    rwa [← Nat.mul_assoc]
  · exact Nat.mod_lt _ hb

theorem complete (groups c b lanes p s : Nat) (hc : 0 < c)
    (hl : 0 < lanes) (hp : p < groups*c) (hs : s < b*lanes) :
    ∃ i j, i < groups*c*b ∧ j < lanes ∧ pack i c b = p ∧
      join (band i c b) j lanes = s ∧
      ∀ i' j', j' < lanes → pack i' c b = p → join (band i' c b) j' lanes = s →
        i' = i ∧ j' = j := by
  have sb := (Nat.div_lt_iff_lt_mul hl).mpr hs
  have pc := (Nat.div_lt_iff_lt_mul hc).mpr hp
  have lim : index p (s/lanes) c b < groups*c*b := by
    rw [Nat.mul_right_comm groups c b]
    exact (fits (Nat.mod_lt p hc)).mpr ((fits sb).mpr pc)
  have f := place p (s/lanes) c b hc sb
  refine ⟨index p (s/lanes) c b, s%lanes, lim, Nat.mod_lt _ hl, f.1, ?_, ?_⟩
  · rw [f.2, rebuild]
  · intro x y hy xp key
    have xb : s/lanes = band x c b := by rw [← key, high hy]
    have yb : s%lanes = y := by rw [← key, low hy]
    rw [← xp, xb, yb, recover x c b hc]
    exact ⟨rfl, rfl⟩

#print axioms bounds
#print axioms complete
end Stripes
