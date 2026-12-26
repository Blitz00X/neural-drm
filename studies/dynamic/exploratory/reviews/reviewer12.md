## Referee assessment

No counterexample to the HMM table emerges. The convex-hull induction is essentially sound, but the state-advantage and list arguments need tighter quantifiers and one additional ordering lemma.

### 1. Finite-suffix convex-hull induction

Write \(p_{v,w}\) for the posterior after prefix \(v\) and suffix \(w\). The equality hypothesis has the quantifier structure
\[
A_{h+r}=A_h\quad\Longrightarrow\quad
\forall w\in\Sigma^h\ \ \exists c_w\ \ \forall v\in\Sigma^r:\ 
c_w\in\arg\max p_{v,w}.
\]
Here “wins” must mean **is a maximizer**, with ties allowed; uniqueness cannot be assumed at this stage.

For every \(r\ge L\), the hull \(K_r\) must be used, not just \(K_L\). This is legitimate because \(T^r(1/m)\) is increasing and remains above \(d\). Consequently, \(K_r\) is full-dimensional, contains the uniform prior in its relative interior, and its constant-\(i\) vertex has coordinate ratio greater than \(d/b\). The stated coordinate-swap construction then gives an open overlap between the images associated with two different first suffix reports.

If \(c_{iz}\ne c_{jz}\), both categories maximize throughout that open overlap. Hence their posterior coordinates are equal on an open subset of the simplex. This is impossible because their difference is a nonzero linear functional. Therefore \(c_{iz}=c_{jz}\). Dropping the first suffix report correctly changes \(r\) to \(r+1\), and the argument iterates.

After \(h\) drops, one category would maximize after every word of length \(L+h\). But on the constant word \(i^{L+h}\), the prior peak before the last report is \(T^{L+h-1}(1/m)>d\), so the final posterior has unique maximizer \(i\). Different \(i\) give the required contradiction.

**Repair:** state the preceding quantifiers and the use of \(K_r\) for every \(r\ge L\) explicitly.

### 2. Strict state advantage

For \(q<q_*\), the correct quantifier flip is
\[
\neg\Big[\forall w\ \exists c_w\ \forall j:\ c_w\in\arg\max p_{j,w}\Big],
\]
where \(p_{j,w}\) conditions on \(Y_0=j\) and window \(w\). Otherwise, every history posterior
\[
p_{v,w}=\sum_j\lambda_j(v,w)p_{j,w}
\]
would also have \(c_w\) as a maximizer, reigniting the convex-hull contradiction.

Thus some \(w\) has no common optimizer across initial states. Given any finite earlier history, all \(\lambda_j(v,w)\) are strictly positive. If \(c^*\) is the history observer’s choice, its conditional deficit is
\[
\sum_j\lambda_j\bigl(M_j-p_{j,w}(c^*)\bigr)>0,
\qquad M_j=\max_c p_{j,w}(c),
\]
because at least one summand is strictly positive. This proves \(S_h>A_\infty\).

Two qualifications are necessary:

* This mixture argument is for \(q<q_*\). At \(q=q_*\), \(T^r(1/m)\uparrow d\) from below, so the open-overlap construction is unavailable. The separate iterate bound \(T^{h-1}(1-q_*)>d\) must carry that case.
* When \(T^{h-1}(1-q)>d\), beating the last-report rule directly implies \(S_h>A_\infty\) only when \(q\ge q_*\), where that rule is history-optimal. For \(q<q_*\), the mixture argument above is still needed.

### 3. Lists and log score

The list proof needs an explicit **top-two lemma**. For suffix \(i^h\), with either \(Y_0=j\) or one earlier report \(j\):

* if \(j\ne i\), then \(i\) and \(j\), in some order, are strictly above every other symbol;
* if \(j=i\), then \(i\) is the unique maximum.

Indeed, \(a>0\) makes transitions order-preserving, while an update on \(i\) multiplies \(i\) by \(d\) and every other coordinate by \(b\), with \(d>b\).

Therefore, for \(k\ge2\), every optimal \(k\)-list contains \(i\) and \(j\) when \(j\ne i\), and contains \(i\) when \(j=i\). A fixed list optimal for all \(j\) would have to contain all \(m\) symbols, impossible when \(k<m\). Strict positivity of every \(j\) conditional on the coarse data is essential.

For log score, strictness additionally requires distinct fine posteriors with positive conditional probability; injectivity through the suffix and strictly positive model entries supply exactly that.

With these clarifications, the proof supports its claims.
