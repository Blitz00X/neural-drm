### Exact display-tree flow LP

Fix horizon \(T\). Include a root variable \(Y_0\) if an initial transition constraint is present; otherwise it can be omitted. For every display history \(h\in[m]^{t-1}\), current display \(d\), and hidden pair \(a,b\), define the unnormalized variable
\[
u_{h,d}(a,b)=\Pr(D_{1:t-1}=h,\ D_t=d,\ Y_{t-1}=a,\ Y_t=b).
\]
Also define \(w_{h,d}=\sum_{a,b}u_{h,d}(a,b)\), the joint display-branch probability.

Let \(v_h(a)\) be the incoming mass at display-tree node \(h\): at the root, \(v_\varnothing(a)=\Pr(Y_0=a)\); for \(h=(h',d')\),
\[
v_h(b)=\sum_a u_{h',d'}(a,b).
\]
Impose nonnegativity, \(\sum_a v_\varnothing(a)=1\), and flow conservation
\[
\sum_{d,b}u_{h,d}(a,b)=v_h(a)\qquad\forall h,a.
\]
The marginal constraints become, separately for each \(t\),
\[
\sum_{h,d,a,b:\,b\ne d}u_{h,d}(a,b)\le e,\qquad
\sum_{h,d,a,b:\,a\ne b}u_{h,d}(a,b)\le q .
\]

Crucially,
\[
A_t=\sum_{h\in[m]^{t-1}}\max_d \Pr(h,D_t=d)
   =\sum_h\max_d w_{h,d}.
\]
Thus introduce \(z_{t,h}\ge w_{h,d}\) for every \(d\), and minimize
\[
\frac1{T-1}\sum_{t=2}^T\sum_h z_{t,h}.
\]
At an optimum, \(z_{t,h}=\max_d w_{h,d}\). This is an LP with \(O\!\left(m^3\sum_{s=0}^{T-1}m^s\right)\) principal variables: display histories remain, but hidden histories are never enumerated.

This is exact, not a Markov restriction. Every original law induces feasible \(u\)'s. Conversely, at node \(h\), conditional on \(Y_{t-1}=a\), sample \((d,b)\) with probability \(u_{h,d}(a,b)/v_h(a)\), and recurse. The resulting law may depend on the entire display history.

### Certificates

- **Upper:** any feasible flow gives an explicit law by the recursion above. Its certified value is
  \[
  U=\frac1{T-1}\sum_{t=2}^T\sum_h\max_d w_{h,d},
  \]
  using the actual maxima, not possibly slack \(z\)'s.
- **Lower:** any feasible solution of the LP dual gives \(L\le\mathrm{OPT}\) by weak duality.

Hence \(L\le\mathrm{OPT}\le U\); equality certifies sharpness. Small instances can be checked with exact rational arithmetic.

### Symmetrization and choice of law

Use only **simultaneous** symbol permutations \(Y_t,D_t\mapsto\pi(Y_t),\pi(D_t)\). Independent permutations do not preserve \(Y_t\ne D_t\). Both constraints are invariant, and \(A_t(p)=\sum_h\max_d p(h,d)\) is convex in the display law. Therefore averaging a law over \(S_m\) preserves feasibility and cannot increase its score. An invariant optimizer exists, and LP variables can be aggregated by permutation orbits—equivalently, equality patterns of symbols.

Do not impose independent errors or a hidden Markov law when computing lower bounds; those restrictions can miss the optimum. They are useful only as upper witnesses. Correlated “at most one event” laws are often stronger.

### Sharp small time-varying check

For \(T=2\), put \(\delta=2e+q\) and \(r=1-\delta\). Since
\[
A_2\ge \Pr(D_2=D_1)\ge 1-2e-q=r,
\]
and \(A_2\ge1/m\), we get \(A_2\ge\max(1/m,r)\).

If \(r\ge1/m\), this is sharp. Take \(Y_1\) uniform and four exclusive events of probabilities \(r,e,q,e\): no event; only a \(D_1\) error; only a \(Y_1\to Y_2\) transition; only a \(D_2\) error. Choose incorrect/new symbols uniformly among the other \(m-1\) symbols. The display law is
\[
\Pr(D_1=a,D_2=a)=\frac r m,\qquad
\Pr(D_1=a,D_2=b)=\frac{\delta}{m(m-1)}\quad(a\ne b),
\]
so \(A_2=\max(r,\delta/(m-1))=r\). Thus
\[
\boxed{\min A_2=1-2e-q\quad\text{when }2e+q\le1-1/m.}
\]
For \(m=2,e=q=0.1\), the display matrix is \(\begin{pmatrix}.35&.15\\.15&.35\end{pmatrix}\), and the certified optimum is \(0.7\).

Finally, as a four-time regression test, the stated binary fixed-state witness gives \(A_2=A_3=1-2e\) and \(A_4=1-e\) for \(e\le0.2\), hence \((A_2+A_3+A_4)/3=1-5e/3\). The LP should reproduce this value, with its dual supplying the lower certificate.
