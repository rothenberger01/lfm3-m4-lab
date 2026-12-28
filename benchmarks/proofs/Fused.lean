/- An integer rounding witness. Measure values in units of 2^(-(p+1))
   for even significand precision p=2*k+2. The p-bit grid immediately
   above 1 has spacing four in those units. No assumption about Metal. -/
namespace Fused

def unit (k : Nat) := 8 * 4^k
def coeff (k : Nat) := (unit k + 1) / 3

theorem power (k : Nat) : unit k = 2^(2*k+3) := by
  induction k with
  | zero => decide
  | succ k ih =>
    have h : 2*(k+1)+3=2*k+3+2 := by omega
    rw [h,Nat.pow_add,← ih]
    unfold unit
    rw [Nat.pow_succ,Nat.mul_assoc]

theorem product (k : Nat) : 3 * coeff k = unit k + 1 := by
  induction k with
  | zero => decide
  | succ k ih =>
    have h : unit (k+1) = unit k * 4 := by
      unfold unit
      rw [Nat.pow_succ,Nat.mul_assoc]
    unfold coeff
    rw [h]
    omega

theorem spacing (k : Nat) : unit k % 4 = 0 := by
  unfold unit
  omega

-- The lower endpoint is distance 1, the higher is distance 3.
-- The direct difference has value one unit. No tie occurs.
theorem distinct (k : Nat) :
    let u := unit k
    let v := 3*coeff k
    v-u=1 ∧ u+4-v=3 ∧ ((v+2)/4)*4-u=0 := by
  have a := product k
  have b := spacing k
  dsimp
  omega

theorem binary32 :
    unit 11 = 33554432 ∧ coeff 11 = 11184811 ∧
    (3*coeff 11 - unit 11) = 1 ∧
    ((3*coeff 11+2)/4)*4 - unit 11 = 0 := by decide

#print axioms power
#print axioms product
#print axioms spacing
#print axioms distinct
#print axioms binary32
end Fused
