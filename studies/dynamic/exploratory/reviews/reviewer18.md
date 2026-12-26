Let  
\[
f_\pm(x)=\left|\frac{ax\pm c}{1\pm acx}\right|,\qquad   
p_\pm(x)=\frac{1\pm acx}{2},
\]
and define the binary entropy, in bits, of a posterior with magnetization \(x\) by
\[
H(x)=h_2\!\left(\frac{1+x}{2}\right),\qquad H'(x)<0\quad(0<x<1).
\]
Assume the nondegenerate case \(ac<1\), so all denominators are bounded away from zero.

### Stationary quantities

Let \(R\) be the raw post-report magnitude before the private split. The same formulation covers both uses of the split:

- **Feedback:** the split magnitude becomes the next input, so put \(\phi(r)=\max(r,\tau)\).
- **Readout only:** the public chain is unaffected, so put \(\phi(r)=r\).

The raw-magnitude transition kernel is therefore
\[
K(r,\cdot)=\sum_{s=\pm}p_s(\phi(r))\,
\delta_{f_s(\phi(r))}(\cdot).
\]
Let \(\nu\) be its stationary law. Since posterior peak probability is \((1+x)/2\),
\[
\boxed{A_{\rm raw}=\frac{1+\mathbb E_\nu[R]}2},\qquad
\boxed{A_\tau=\frac{1+\mathbb E_\nu[\max(R,\tau)]}2}.
\]
Consequently,
\[
A_\tau-A_{\rm raw}=\frac12\mathbb E_\nu[(\tau-R)_+].
\]

For the conditional information rate, suppose \(r<\tau\) and the public signed magnetization is \(m\), \(|m|=r\). A Bayesian-consistent split into private signed magnetizations \(\pm\tau\) has probabilities \((1\pm m/\tau)/2\); its mean is \(m\). Thus the private entropy is \(H(\tau)\), while the public entropy is \(H(r)\). Averaging the conditional mutual information gives
\[
\boxed{
C_\tau=\mathbb E_\nu\!\left[H(R)-H(\max(R,\tau))\right]
=\mathbb E_\nu\!\left[\mathbf 1_{\{R<\tau\}}
\bigl(H(R)-H(\tau)\bigr)\right]
}
\]
in bits per step. In particular, \(C_0=0\), and \(C_\tau\ge0\).

### Certified numerical computation

Partition \([0,1]\) into disjoint cells \(I_i\), splitting at \(\tau\) and at the kink \(x=c/a\) of \(f_-\), when it lies in \([0,1]\). For \(0\le q,e\le \tfrac12\), \(f_+\) is increasing, while \(f_-\) is monotone on either side of that kink; \(p_\pm\) are linear. Hence endpoint and kink evaluations give tight range enclosures, with interval arithmetic used for roundoff.

On cell \(I_i\), compute intervals
\[
F_{is}\supseteq f_s(\phi(I_i)),\qquad
[p_{is}^-,p_{is}^+]\supseteq p_s(\phi(I_i)).
\]
For every target cell \(I_j\), define conservative bounds
\[
L_{ij}=\sum_s p_{is}^-\mathbf 1_{\{F_{is}\subseteq I_j\}},\qquad
U_{ij}=\sum_s p_{is}^+\mathbf 1_{\{F_{is}\cap I_j\ne\varnothing\}}.
\]
If \(m_i=\nu(I_i)\), stationarity implies the verifiable constraints
\[
\sum_i m_iL_{ij}\le m_j\le\sum_i m_iU_{ij},\qquad
m_i\ge0,\qquad \sum_i m_i=1.
\]

For each readout \(g\)—raw accuracy, split accuracy, or information—compute cell bounds \(g_i^-\le g\le g_i^+\). Solve two sparse linear programs:
\[
G^-=\min_m\sum_i m_i g_i^-,\qquad
G^+=\max_m\sum_i m_i g_i^+,
\]
subject to the constraints above. Then rigorously \(G^-\le G\le G^+\). Reporting \((G^-+G^+)/2\) has **worst-case error**
\[
\boxed{\left|\widehat G-G\right|\le \frac{G^+-G^-}{2}}.
\]
This bound includes discretization error, not merely eigensolver residual. Use exact rational or directed-rounding LP arithmetic, and adaptively refine the cells contributing most to the interval widths. Each source cell has only two branch images, so the constraint matrices remain sparse.
