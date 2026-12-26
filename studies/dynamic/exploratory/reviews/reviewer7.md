Let \(C_t=\mathbf 1\{Y_t\ne Y_{t-1}\}\) (natural change) and \(E_t=\mathbf 1\{D_t\ne Y_t\}\) (visible error). The score \(A_t\) is only the Bayes accuracy for forecasting \(D_t\) from previous displays. It is neither a state-identification accuracy nor a measure of what caused a display jump.

### Compact counterexamples

**1. The same displays can mean natural change or visible error.**  
Take the binary uniform-one-error witness: \(S\) is fair, \(Y_t=S\); with probability \(1-4e\) there is no error, and with probability \(e\) for each \(s=1,\dots,4\), only \(D_s\) is flipped. Direct enumeration gives, for \(e\le0.2\),
\[
(A_2,A_3,A_4)=(1-2e,\;1-2e,\;1-e),
\]
so the average is \(1-5e/3\).

Now keep exactly the same display law but define \(\widetilde Y_t=D_t\). Every \(A_t\) is unchanged, but now \(\widetilde e=0\): there are no visible errors, only natural changes. Moreover,
\[
\Pr(\widetilde Y_t\ne\widetilde Y_{t-1})=2e,\qquad t=2,3,4,
\]
because a display jump occurs when the single flipped display starts or ends. Thus, whenever the common bound satisfies \(q\ge2e\), both laws are feasible. No display-only test can distinguish them.

**2. Identical marginal rates do not imply identical predictability.**  
Let \(0<q\le1/2\), \(Y_1\) be fair, and
\[
Y_t=Y_{t-1}\oplus X_t,\qquad D_t=Y_t .
\]
In law \(B\), \(X_2,X_3,X_4\) are iid Bernoulli\((q)\). In law \(C\), \(X_2,X_4\) are iid Bernoulli\((q)\), but \(X_3=X_2\).

Both laws have \(e=0\), change probability \(q\) at every step, and fair one-time marginals. Nevertheless:
\[
A_2^B=A_3^B=A_4^B=1-q,
\]
whereas in law \(C\), \(D_3=D_1\), so \(A_3^C=1\), while \(A_2^C=A_4^C=1-q\). Therefore
\[
\bar A^B=1-q,\qquad \bar A^C=1-\frac{2q}{3}.
\]
Besides proving that marginal rates are insufficient, both averages are strictly below \(1\) when \(e=0<q\); hence the fixed-state value \(1-5e/3\) cannot simply be carried over.

### Interpretation and required tests

- **Natural change versus error:** use paired ground-truth audits \((Y_t,D_t)\), or an intervention on the display channel. Estimate the joint table of \((C_t,E_t)\) around display jumps. Persistence or run-length tests require additional assumptions; they are not assumption-free.
- **Predictability:** at fixed \(e,q\), test whether change/error indicators depend on earlier history and compare held-out conditional predictive scores. Marginal change rates alone are insufficient, as law \(B\) versus \(C\) shows.
- **State identification versus next observation:** these targets must be reported separately. For example, let \(S\sim\mathrm{Bernoulli}(e)\), \(Y_t=S\), and \(D_t=0\). Then \(q=0\), the error probability is \(e\), and \(A_t=1\), yet the displays leave \(S\) uncertain; state Bayes accuracy is only \(1-e\). Conversely, \(D_t=Y_t\) iid fair gives error-free current observation but \(A_{t+1}=1/2\).
- **Side information:** if \(H_{t-1}\subseteq G_{t-1}\) are prediction-time information sets, then
  \[
  \mathbb E\!\left[\max_d\Pr(D_t=d\mid G_{t-1})\right]
  \ge
  \mathbb E\!\left[\max_d\Pr(D_t=d\mid H_{t-1})\right],
  \]
  by the tower property and \(\max_d\mathbb E[X_d\mid H]\le\mathbb E[\max_dX_d\mid H]\). Side information must therefore be timestamped and included in the score definition; including \(D_t\) itself would be leakage.

A valid generic bound is \(A_t\ge\Pr(D_t=D_{t-1})\ge1-q-2e\), but it says nothing about mechanism or state identification. Sharp time-varying conclusions require a finite-horizon optimization over allowed dependence structures and a specified information set; stationarity, Markovity, or ergodicity cannot be assumed for a finite process.
