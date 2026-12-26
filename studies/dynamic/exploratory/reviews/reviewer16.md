I find no flaw in the accounting or in the claimed high-accuracy sharpness. In the regime \(s\ge s_+\), no necessary bound depending only on long-run average accuracy can be sharper, because the bound is attained.

**Accounting.** Conditional on \(X_{t-1}=p\), the Markov and report channels give
\[
\mathbb E[H(B_t)\mid X_{t-1}=p]
=H(Pp)+h_m(e)-H(EPp)=L(p).
\]
Consequently,
\[
\mathbb E r_t=\mathbb E L(X_{t-1})-\mathbb E H(X_t),
\]
and telescoping yields exactly
\[
\sum_{t=1}^N r_t
=\sum_{t=1}^N\mathbb E\Psi(X_t)
+\mathbb E[L(X_0)-L(X_N)].
\]
Since \(L\) is a conditional entropy, \(0\le L\le\log_2m\); thus the boundary contribution vanishes after division by \(N\).

**Necessary bound.** The Hessian is diagonal, and its diagonal entries are positive because
\[
\frac1x-\frac{a^2}{u+ax}
=\frac{u+a(1-a)x}{x(u+ax)}>0,
\]
while \((ac)^2/(v+acx)>0\). Hence \(\Psi\) is symmetric and strictly convex. If \(x\) has largest coordinate \(s\), convexity and symmetry give
\[
\Psi(x)\ge G(s):=\Psi(p_s),\qquad
p_s=\Bigl(s,\frac{1-s}{m-1},\ldots,\frac{1-s}{m-1}\Bigr).
\]
Moreover, \(G\) is convex and has its minimum at \(s=1/m\), so it is nondecreasing on \([1/m,1]\). Jensen’s inequality across histories and time therefore gives the long-run bound
\[
\bar r\ge \max\{0,G(\bar s)\}.
\]

**Perfect accuracy.** At \(s=1\), \(Pp_s\) has error mass \(q\), while \(EPp_s\) has error mass \(q+ae\). Thus
\[
G(1)=h_m(q)+h_m(e)-h_m(q+ae).
\]
Revealing \(Y_t\) each step, with \(Y_{t-1}\) already known from the previous revelation, costs
\[
H(Y_t\mid Y_{t-1},D_t)
=h_m(q)+h_m(e)-h_m(q+ae),
\]
so the perfect-accuracy bound is sharp.

**High-accuracy achievability.** Put \(\ell=(1-s)/(m-1)\). The convex hull of the permutations of \(p_s\) is precisely
\[
\{z:\textstyle\sum_i z_i=1,\ z_i\ge\ell\ \forall i\}.
\]
Let \(A=u+as\) and \(C=u+a\ell\). If the public report repeats the previous winner, the new posterior peak is
\[
f(s)=\frac{dA}{b+cA},
\]
and all other coordinates equal \((1-f(s))/(m-1)\). The minimum-coordinate condition is therefore equivalent to \(f(s)\le s\), which holds exactly when \(s\ge s_+\). For any other report, the denominator is \(b+cC\le b+cA\), and every unnormalized posterior coordinate is at least \(bC\); hence this case is no worse than repeating the previous winner.

Initialization also works: the first post-report belief has coordinates \(d\) and \(b\), and \(s_+>d\), implying \(b\ge\ell\) for every \(s\ge s_+\).

Splitting each belief into permutations of \(p_s\) therefore gives accuracy exactly \(s\) and long-run rate exactly \(G(s)\). Entropy concavity also implies \(G(s)\ge0\) throughout this regime. Below \(s_+\), sharpness is not established by the argument, but no counterexample to the stated claims is apparent.
