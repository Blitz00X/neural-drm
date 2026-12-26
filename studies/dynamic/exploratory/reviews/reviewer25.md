## Verification result

**The proof is sound in its intended setting \(0<e,q\le 1\), subject to two important clarifications in the lower certificate.** I find no error in the grid-convergence argument under that budget assumption. As written for arbitrary \(e,q>0\), however, the stated \(\delta\)-error bound needs correction.

### Reverse-time lower certificate

Let \(e=(x,i)\) be a display edge and \(t=T_i x\). Flow balance gives
\[
\Pr(e\mid X_{t+1}=t)=\frac{d(x,i)}{M(t)}.
\]
Condition 2 is exactly equivalent to
\[
\Pr(e,\,\text{destination rank }z\mid X_{t+1}=t)
=\frac{d(x,i)}{M(t)}\frac{M(t,z)}{M(t)}.
\]
Thus the previous display edge and destination reference rank are independent conditional on the destination display state.

Iterating this backward, using the Markov property of the chain on \((x,y)\), shows that the current reference rank is independent of the **entire display-edge past**, conditional on the current display state. Consequently, for the forward chain,
\[
\begin{aligned}
\Pr(I_t=i\mid \text{display past},X_t=x)
&=\sum_y\frac{M(x,y)}{M(x)}
       \frac{\sum_zW(x,i,y,z)}{M(x,y)}\\
&=\frac{d(x,i)}{M(x)}.
\end{aligned}
\]
This proves the claimed forward display-edge law.

The permutation step is also valid **if** the initial uniform permutation is independent of the whole graph/rank process, not merely independent of the rank at the origin. Stable sorting makes every edge permutation \(\pi\) a function of the rank edge alone. Transporting the uniform permutation by these \(\pi\)’s therefore preserves the preceding conditional law when the current category ordering is also supplied. The named-report past is reconstructible from that augmented information by transporting orderings backward, so it is coarser. Hence
\[
R_{\mathrm{report\ only}}
\ge 1-\sum_x\max_i d(x,i).
\]
The cost indicators are permutation-invariant with the stated timing: mismatch is \(y\ne i\), and the next reference has old rank \(\pi(z)\), so change is \(y\ne\pi(z)\).

**Necessary clarification:** Condition 2 controls the column sums \(\sum_yW(x,i,y,z)\), not the row sums \(\sum_zW(x,i,y,z)\). Conditional on the current reference rank \(y\), the forward report probability is
\[
\frac{\sum_zW(x,i,y,z)}{M(x,y)},
\]
which need not equal \(d(x,i)/M(x)\). Therefore “whole graph past” must mean the **display-edge past**, excluding the rank annotations. If it includes the current reference rank, the claimed forward statement does not follow.

### Duality and LP convergence

The full-past error is concave as an infimum of linear predictor-error functionals and upper semicontinuous as an infimum of continuous finite-window errors. Thus the comprehensive achievable hypograph is convex and closed. For \(e,q>0\), the zero-cost accurate law rules out a vertical supporting hyperplane, giving the stated strong duality.

Write
\[
h(\alpha,\beta)=\rho(\alpha,\beta)+\alpha e+\beta q.
\]
Since \(\rho\) is a maximum of functions linear in the prices, coordinate slopes of \(h\) have the form \(e-E\) and \(q-Q\), where \(E,Q\in[0,1]\) are mismatch and change probabilities. For \(0<e,q\le1\), both coordinates are therefore 1-Lipschitz. The price rectangle is valid because \(\rho\ge0\), \(F_m\le1-1/m\), and any price beyond the stated cap gives value strictly greater than \(h(0,0)=1-1/m\).

Rounding a minimizer to nearest grid coordinates changes each price by at most \(\delta/2\). Hence the grid minimum \(G_\delta\) satisfies
\[
F_m(e,q)\le G_\delta\le F_m(e,q)+\delta .
\]
The finite-LP lower direction is also valid: blocked references add only \(O(1/N)\) boundary cost, all blocked laws have the same report marginal, and weak convergence preserves both that marginal and the limiting one-time cost bound.

### Precise remaining gap

For general \(e,q>0\), the coordinate Lipschitz constants are at most \(L_e=\max(1,e)\) and \(L_q=\max(1,q)\), so the grid guarantee is
\[
G_\delta-F_m(e,q)\le \frac{\delta}{2}(L_e+L_q),
\]
not necessarily \(\delta\). This is fixed by assuming \(e,q\le1\), capping redundant budgets at \(1\), or using the larger constant. With that fix and the display-past/independent-permutation interpretation above, no fundamental gap remains.
