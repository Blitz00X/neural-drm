# How much uncertainty can a changing label sustain?

## Variables and scope

At time \(t\) the intended category is \(Y_t\), the reported one \(D_t\), both in an alphabet of size \(m\). The observer forecasts \(D_t\) from earlier reports alone. The optimal probability of a mistake for a specified law is

\[
 R_t=1-\mathbb E\max_d P(D_t=d\mid D_1,\ldots,D_{t-1}).
\]

An increase in this number means *worse forecasting*. We constrain \(P(D_t\ne Y_t)\le e\) and \(P(Y_t\ne Y_{t-1})\le q\) at every applicable time. We ask for the largest sustainable average of \(R_t\), the supremum over joint laws of the limsup of its time average. This allows dependence between current errors and future changes. A specified, autonomous Markov chain with fresh observation noise is a more restricted problem.

Write \(\alpha_j=1+1/j\), \(\beta_j=(j+1)/2\) and

\[
 B(e,q)=\inf_{j=1,2,\ldots}\{\alpha_j e+\beta_j q\}.
\]

For \(q>0\) an optimal index satisfies \(j(j-1)q\le 2e\le j(j+1)q\). This follows by taking successive differences. For \(q=0\) the infimum is \(e\). The first line, \(2e+q\), follows by repeating the last report. At small positive \(q\) and fixed positive \(e\), the envelope is \(e+\sqrt{2eq}+O(q)\).

## A sharp binary answer

For two categories the largest sustainable error equals

\[
 \boxed{\min\{1/2,B(e,q)\}.}
\]

Taking the average starting at the second prediction gives the same limit. The proof works for average expected budgets as well as the pointwise probability bounds. The attaining processes below are stationary. No assertion about a per-realization limit or independent observation noise is needed.

### Observer's bound, for every path

Keep an integer \(k\in[0,j]\). Forecast one with probability \(k/j\), then move one unit toward the observed report, clipping at the endpoints. The forecast coin is independent. For a reference category \(y\) let \(r=|k-jy|\) and \(V(k,y)=r(r+1)/(2j)\). For a single update \(k\to k'\), writing \(\ell\) for the probability of a forecast error on the observed symbol \(d\),

\[
 \ell+V(k',y)-V(k,y)\le\alpha_j\mathbf 1\{d\ne y\}.
\]

If \(d=y\), the decrease in the potential equals \(r/j\), exactly the expected loss. If \(d\ne y\) and \(r<j\), the sum is \(1-r/j+(r+1)/j=\alpha_j\). At the saturated endpoint it is zero. Changing the reference costs at most the range \(\beta_j\) of the potential.

Let \(M\) count the reference's disagreements with reports, \(S\) its changes. Summing yields \(\sum_t\ell_t\le\alpha_j M+\beta_j S+\beta_j\). A Bayes observer does at least as well on average as this particular rule. Take expectations, divide by time, let the horizon grow for each fixed \(j\), then take the infimum. A fair coin also ensures error at most one half.

### Matching laws

For each integer \(s\ge0\), put \(n=s+1\). Generate independent fair reports in two categories. Drive a walk \(H_t\) on \(0,\ldots,n\) up on a one and down on a zero, clipping at both ends. Its stationary distribution is uniform by symmetry of transition probabilities. Start it in stationarity. Label time \(t\) by the first boundary the walk hits **at or after** that time, with zero for the lower boundary and one for the upper boundary. A hit is almost sure. Starting at height \(h\) the chance of the upper boundary is \(h/n\), the linear solution to the two-boundary recurrence.

* A label change is possible only following a boundary visit. Its probability is \(2/(n+1)\) times the chance \(1/2\) of an inward step and the chance \(1/n\) of reaching the other boundary before returning.
* Conditional on a report of one, average \(1-\min(h+1,n)/n\) over the uniform previous height. A report of zero gives the same mismatch by symmetry.

Thus the error and change coordinates of this law are

\[
 (e_s,q_s)=\left(\frac{s}{2(s+2)},\ \frac{1}{(s+1)(s+2)}\right).
\]

The reports are still independent fair coins. The future enters the *definition of the hidden label*. In particular, these calculations do not prove attainability under an exogenous, independently moving label and memoryless reporting.

The slopes \(e_s/q_s=s(s+1)/2\) increase from zero without bound. For a minimizing \(j\), the budget pair is a nonnegative linear combination of the vertices \(j-1,j\). Both vertices satisfy \(\alpha_j e_s+\beta_j q_s=1/2\). The coefficients sum to \(2B\). When their sum is below one, fill the remaining probability with a constant, perfectly reported label. When above one, normalize to sum one, using at most the two budgets. At zero turnover use an independent constant label with fair reports for the limiting vertex \((1/2,0)\), again mixing with a constant, accurate branch as required.

Even told the branch, the observer errs half the time on the fair branch. Repeating the last report achieves the resulting mixture risk from time two on. This proves sharpness. Choosing the pair of categories uniformly before starting also gives this lower witness for any larger alphabet, with uniform one-time marginals.

### Numerical examples

For \(e=.05\), the envelope at \(q=.001\) is .0605 (index 10), at \(q=.01\) it is .0866667 (index 3), and at \(q=.05\) it is .15 (indices 1 and 2). Under the middle budgets an informed binary observer must average at least 91.33% correct asymptotically. A single-step union bound only guarantees 89%. Neither number estimates the performance of a particular trained model.
