# Counting distinct rounding functions

[Worked example](../README.md) · [Main theorem](GeneralLaw.lean) · [Combined Lean source](single/PeriodicAll.lean) · [Verification log](verification.txt) · [Russian notes](README.ru.md)

Each step divides an integer by two. Even inputs $2j$ map to $j$. For an odd input $2j+1$, the bit at index $j\bmod q$ of a table selects either $j$ or $j+1$. Every step has its own table. A table may have a smaller fundamental period dividing $q$.

Let $N(q,k)$ count the distinct functions from integers to integers that can be expressed in $k$ steps. Two programs represent the same function if they agree on **every integer**, including negative inputs. At $q=4$, six steps give 16,777,216 programs and 185,408 distinct functions.

## The general law

For any fixed even $q\ge 4$, set $R=2^{q/2}$ and $u_k=N(q,k)/R^k$. There are rational numbers $A,D$ and real numbers $C,\theta,K,\rho$ with $A>0$, $C>0$, $K\ge0$ and $0<\theta<\rho<1$ such that for every $k\ge0$,

$$
\left|u_k-(Ak+D+C\rho^k)\right|\le K\theta^k,
\qquad u_{k+2}-2u_{k+1}+u_k>0.
$$

The gap $e_k=u_k-(Ak+D)$ stays positive and strictly decreases. Its leading term is $C\rho^k$. In particular, $e_k/\rho^k$ tends to $C$.

## Where the rate comes from

Write $r_j=2^j\bmod q$. The rate is $\rho=1/z$, where $z$ is the unique solution in $(1,2)$ of

$$
\sum_{j=0}^{\infty}
\frac{\min(r_j,q-r_j)\,z^{j+1}}{2\cdot 4^j}=1.
$$

[RationalF.lean](RationalF.lean) reduces the sum to a finite prefix and a repeating tail. For example, with $q=4$ the residues are $1,2,0,0,\ldots$. The equation reduces to $z/2+z^2/4=1$, giving $\rho=(1+\sqrt{5})/4$.

The same rate describes two independent walks that start at distinct residues. Each walk updates $s$ to $(2s+b)\bmod q$ using a fresh fair bit $b$. The ratio of successive probabilities that the walks have never met tends to $\rho$. So do the ratios of successive gaps and successive second differences.

## Reading the proof

1. [Counting](Counting.lean) and [Normalize](Normalize.lean) connect functions on all integers to finite counts.
2. [Pair](Pair.lean), [Energy](Energy.lean) and [Collision](Collision.lean) describe pairs of residues and the loss from collisions.
3. [Mixing](Mixing.lean), [Asymptotic](Asymptotic.lean) and [Tail](Tail.lean) give the leading term and the error bound.
4. [Ratio](Ratio.lean), [Survival](Survival.lean) and [GeneralLaw](GeneralLaw.lean) establish the limits and combine the conclusions.

## Checking the proof

The project pins Lean 4.22.0 and Mathlib v4.22.0. With Elan installed, run the following from this directory. Downloading dependencies can take several GB.

~~~sh
lake update
lake exe cache get
lake env bash verify.sh
~~~

The [archived verification](verification.txt) used an existing Lean and Mathlib environment. The script checks the modules and the combined file. The main theorem assumes that $q$ is even and at least four. It makes no claim about $q=2$ or odd periods. The repository's Python checks verify archived hashes and finite counts separately from the Lean build.
