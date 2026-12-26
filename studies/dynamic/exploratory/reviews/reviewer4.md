Yes. In the binary symmetric case there is an exact **sign criterion**: older history can change confidence without changing the Bayes decision, and then it adds information but zero accuracy.

Assume \(0\le q\le \tfrac12\), \(0<e<\tfrac12\). Put
\[
S_t=(-1)^{Y_t},\qquad X_t=(-1)^{D_t},\qquad a=1-2q,\quad b=1-2e .
\]
Let \(r_t=\mathbb E[S_t\mid D_{1:t}]\), with \(r_0=0\). The filter is
\[
u_t=ar_{t-1},\qquad
r_t=\frac{u_t+bX_t}{1+bX_tu_t}.
\]
Compare the full history \(D_{1:t}\) with using only the last display \(D_t\).

For the **current label** \(Y_t\),
\[
C_{\rm full}=\frac{1+\mathbb E|r_t|}{2},\qquad
C_{\rm last}=\frac{1+b}{2}=1-e .
\]
For the **next label** \(Y_{t+1}\),
\[
N_{\rm full}=\frac{1+a\mathbb E|r_t|}{2},\qquad
N_{\rm last}=\frac{1+ab}{2}.
\]
Thus
\[
\Delta C=\frac{\mathbb E|r_t|-b}{2},\qquad
\Delta N=a\,\frac{\mathbb E|r_t|-b}{2}.
\]

By the tower property, \(\mathbb E[r_t\mid X_t]=bX_t\). Consequently,
\[
\boxed{\ \mathbb E|r_t|=b\iff X_tr_t\ge0\ \text{almost surely}. \ }
\]
So zero accuracy gain occurs exactly when older history never overturns the last display’s MAP sign. Any positive-probability sign reversal gives a strict accuracy gain.

If \(r_t\) nevertheless varies with the older history conditional on \(X_t\), then
\[
I(Y_t;D_{1:t-1}\mid D_t)>0,
\]
and, when \(a>0\),
\[
I(Y_{t+1};D_{1:t-1}\mid D_t)>0,
\]
while both accuracy gains above are zero.

### Sharp parameter criterion

Define
\[
R_0=0,\qquad
R_s=\frac{aR_{s-1}+b}{1+abR_{s-1}} .
\]
Here \(R_s\) is the largest possible \(|r_s|\) after \(s\) displays, attained by a constant display run. The exact zero-gap condition at time \(t\) is
\[
\boxed{aR_{t-1}\le b.}
\]
Since \(R_s\uparrow R\), where
\[
abR^2+(1-a)R-b=0,
\]
the condition for **every** \(t\), equivalently for the infinite-past stationary filter, is
\[
aR\le b
\iff a\le\frac{1+b^2}{2}
\iff \boxed{q\ge e(1-e).}
\]
If \(q<e(1-e)\), a sufficiently long constant run followed by the opposite display eventually reverses the posterior sign, producing a strict accuracy gain. If \(q\ge e(1-e)\), that never happens.

### Sharp examples

- **Two-display example:** At \(t=2\), \(aR_1=ab\le b\) for every \(q\). Hence for every \(0\le q<\tfrac12\) and \(0<e<\tfrac12\), \(D_1\) adds positive mutual information about both \(Y_2\) and \(Y_3\), but zero accuracy beyond \(D_2\) alone. The accuracies remain \(1-e\) and \(1-q-e+2qe\), respectively.

- **All-times example:** Take \(e=q=0.2\). Since \(0.2\ge e(1-e)=0.16\), older history never improves accuracy: current-label accuracy stays \(0.8\), and next-label accuracy stays \(0.68\). Nevertheless, its conditional mutual information is strictly positive. By contrast, \(e=0.2,q=0.1<0.16\) gives eventual strict improvement, showing sharpness.

For the original **display score**, the same criterion applies:
\[
A_t^{\rm full}-A_t^{\rm last}
=\frac{ab}{2}\bigl(\mathbb E|r_{t-1}|-b\bigr),
\]
with \(r_t\) replacing \(r_{t-1}\) for next-display prediction.
