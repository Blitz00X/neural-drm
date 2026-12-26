Let  
\[
\mathcal E_T:=1-\frac1T\sum_{t=1}^T A_t ,\qquad 
\mathcal E_\infty:=\sup_{P}\limsup_{T\to\infty}\mathcal E_T ,
\]
where the supremum is over all laws satisfying the two marginal constraints. Starting the average at \(t=2\) changes nothing asymptotically. Logs below are natural.

Define \(b_m(0)=0\) and, for \(0<q\le1\),
\[
b_m(q):=\log(1+q)+q\log\!\frac{(m-1)(1+q)}{q}.
\]
A explicit universal-prediction bound is
\[
\boxed{\;
\mathcal E_T\le \inf_{0<\delta\le1/2}
\left[(1+\delta)e+\frac{\log m/T+b_m(q)}{\delta}\right].
\;}
\]
Consequently,
\[
\boxed{\;
\mathcal E_\infty\le \min\!\left\{
1-\frac1m,\quad 2e+q,\quad
\inf_{0<\delta\le1/2}\left[(1+\delta)e+\frac{b_m(q)}{\delta}\right]
\right\}.
\;}
\]

**Derivation.** Use experts indexed by state sequences \(s\in[m]^T\); expert \(s\) predicts \(s_t\) at time \(t\). Give \(s\) the tracking prior
\[
\pi_\alpha(s)=\frac1m(1-\alpha)^{T-1-k_s}
\left(\frac{\alpha}{m-1}\right)^{k_s},
\]
where \(k_s\) is its number of switches. Run randomized multiplicative weights with factor \(\beta=1-\delta\). The standard weight inequality gives, for every \(s\),
\[
L_{\rm alg}
\le \frac{-\log\pi_\alpha(s)+L_s\log(1/\beta)}{\delta}
\le \frac{-\log\pi_\alpha(s)}{\delta}+(1+\delta)L_s ,
\]
because \(-\log(1-\delta)\le\delta+\delta^2\) for \(\delta\le1/2\).

Take \(s=Y^T\). Then \(\mathbb E L_{Y^T}\le eT\) and \(\mathbb E k_{Y^T}\le q(T-1)). Moreover,
\[
\frac1T\mathbb E[-\log\pi_\alpha(Y^T)]
\le \frac{\log m}{T}-\log(1-\alpha)
+q\log\frac{m-1}{\alpha}.
\]
Choosing \(\alpha=q/(1+q)\) minimizes the last two terms and yields \(b_m(q)\). Finally, \(A_t\) is the optimal accuracy attainable from the same display history, so every predictor’s error is at least \(1-A_t\); thus the algorithm’s error upper-bounds \(\mathcal E_T\). The separate cap \(2e+q\) follows from predicting \(D_t\) by \(D_{t-1}\) and the triangle inequality.

For \(e>0\) and \(b_m(q)\le e/4\), the optimal choice is \(\delta=\sqrt{b_m(q)/e}\), giving the fully explicit small-\(q\) bound
\[
\mathcal E_\infty\le
\min\!\left\{1-\frac1m,\;2e+q,\;
e+2\sqrt{e\,b_m(q)}\right\}.
\]
Since
\[
b_m(q)=q\left[1+\log\frac{m-1}{q}\right]+O(q^2),
\]
the excess over \(e\) is \(O\!\left(\sqrt{e\,q\log(1/q)}\right)\), with no singularity as \(q\downarrow0\).

**Independent checks.**
- **\(q=0\), \(e\le0.2\):** the bound tends to \(e\). This is sharp: fix a uniform \(Y\), and generate \(D_t\) independently with probability \(1-e\) of equaling \(Y\) and \(e/(m-1)\) for each other value. Then \(A_t\to1-e\). The supplied four-time error \(5e/3\) is therefore a finite-horizon effect; it also satisfies \(5e/3\le2e\).
- **\(e=0\), \(q\le1/2\):** the cap gives \(\mathcal E_\infty\le q\). A binary Markov state flipping independently with probability \(q\), with \(D_t=Y_t\), has \(A_t=1-q\), so the value is exactly \(q\).

Sharpness in the intermediate \(e,q\) regime does not follow from tracking regret alone.
