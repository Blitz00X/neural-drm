# A second exact frontier, including errors above one half

The [alphabet-independent formula](TRACKING.md) is sharp at low budgets. Higher up it may overestimate sustainable error. Here is a complementary upper bound at every budget and an exact answer along the entire line **mismatch budget = change budget**, for every finite alphabet. The setting again permits arbitrary joint laws.

## Computing the answer

Let \(x=e+q\) and define

\[
 t_1=1,\quad t_{k+1}=(1-k/m)t_k,\quad
 L=\sum_{k=1}^m t_k,\quad x_* = 1-1/L .
\]

If \(x\ge x_*\), set \(G_m(x)=1-1/m\). Otherwise fill a vector \(v\) with total mass one, in order from the first through the last entry, with caps \((1-x)t_k\). Thus \(v_1=1-x\), then \(v_2=\min(x,(1-x)t_2)\), and so on until the remaining mass is zero. Put \(v_{m+1}=0\) and

\[
 G_m(x)=1-\sum_{k=1}^m\frac{v_k-v_{k+1}}{k}.
\]

The supremum of the long-run mean Bayes error for the next report is at most \(G_m(e+q)\), and **equals** this expression when \(e=q\). It is piecewise linear. Its first segment is \(3(e+q)/2\).

For \(m=3,e=q=2/9\), the caps give \(v=(5/9,10/27,2/27)\). The exact worst error is \(52/81\), leaving accuracy \(29/81\approx35.8025\%\). The union bound and the uniform-guess limit both permit accuracy as low as one third, which is impossible here.

## Upper bound

Maintain a set of reports. Begin with the first one. A report outside the set is new and joins it. A report already in the set ends a round and resets the set to that singleton. Its size before any new report is the level \(k\).

The number of new reports after initialization is at most the sum of the comparator's mismatches and switches. To see this, give those two costs one unit each and compute the best reference path as in the tracking proof. Among the possible categories just before a report, the current set consists exactly of the zero-excess categories. Others have excess one. An old report leaves the optimum unchanged and singles out its category. A new report raises the optimum by one and adds its category to the tied optima. The initial report has minimum cost zero.

Take a subsequence of horizons approaching the limsup error and, if necessary, refine it so all mean level frequencies converge. Denote the limits by \(u_k\), with \(u_{m+1}=0\). Flow into level \(k+1\) is exactly the frequency of new reports at level \(k\), up to endpoint terms. Hence \(1-u_1\le x\). Even if the observer uses only the known set, guessing uniformly inside it yields success from the old reports, and guessing uniformly outside it yields success from new ones. The full Bayes observer achieves limiting mean accuracy at least

\[
 \sum_{k=1}^m\max\left\{\frac{u_k-u_{k+1}}k,\frac{u_{k+1}}{m-k}\right\},
\]

where at \(m\) only the first term applies. Define \(\epsilon_k=[u_{k+1}-(1-k/m)u_k]_+\) for \(k<m\), and \(d_j=1/[j(j-1)]\) for \(j\ge2\). This lower bound becomes

\[
 u_1-\sum_{j=2}^m d_j u_j+
 \sum_{k=1}^{m-1}\frac{m\epsilon_k}{k(m-k)}. \tag{1}
\]

Assume \(x<x_*\), since the other case follows from uniform guessing. First keep \(u_1\) fixed, and define \(v\) by filling the caps \(u_1 t_j\) in order. The recursion for \(\epsilon\) gives \(u_j\le u_1t_j+\sum_{k<j}\epsilon_k\). Let \(J\) be the last occupied bin of \(v\). Subtracting \(d_J\) from the weights in the difference of the two weighted sums, the contribution from \(j>J\) is nonpositive. When \(J=1\) both vectors are identical. Otherwise,

\[
 \sum_{j=2}^m d_j(u_j-v_j)
 \le\sum_{k<m}\epsilon_k\sum_{j>k}d_j
 =\sum_{k<m}\epsilon_k(1/k-1/m).
\]

The last sum is covered by the penalty in (1). Thus the filled vector is optimal for this first coordinate. As the first coordinate increases, the expression \(u_1-\sum_{j=2}^m d_j v_j\) increases. On a segment with last bin \(J\) the derivative is at least \(1-\sum_{j=2}^{J-1}d_j>0\), since the last bin loses mass and all earlier caps have slopes \(t_j\le1\). The expression is continuous at the breaks. Taking \(u_1=1-x\) proves the stated bound.

## Matching equal budgets

Use the filled vector at \(x'=\min(e+q,x_*)\). At level \(k\) with positive mass, choose a new report with probability \(v_{k+1}/v_k\), uniformly among unseen categories. Otherwise draw uniformly inside the set. This probability is at most \(1-k/m\) by the fill rule. Individual old categories are therefore at least as likely as new ones. The level process has invariant masses \(v_k\) by construction. Even an observer told the set before forecasting cannot do better than the score calculated above. The last report always belongs to the set, so repeating it achieves that score from the second prediction.

To assign the true labels, consider a completed round. It starts with the last report of the preceding round, denoted \(a_0\). It adds distinct new reports \(a_1,\ldots,a_{k-1}\), then repeats \(a_i\) for an index \(i\) uniform on \(0,\ldots,k-1\). Track the reports through the first appearance of \(a_i\) and hold that label through the final repeat. The boundary reports are accurate. The round comprises \(k\) fresh time steps and contributes \(i\) switches and \(k-1-i\) mismatches. The two expected counts are equal and together account for every new report. The long-run rates are each \((1-v_1)/2\), as required.

For pointwise constraints, initialize the process in stationarity. Equivalently, sample a round at a renewal boundary by its ordinary law, then use length-biased sampling and a uniform location for the round containing the time origin. The boundary label is uniform by permutation symmetry. All durations are bounded by \(m\). One may preselect the final level and repeated index when generating a round because the probabilities depend only on level. During prediction these future choices are unavailable. At the cap the reports can be independent and uniform. At zero budget a constant label suffices.

This calculation gives an explicit family in which using more than two categories is essential. It does not determine every off-diagonal point in the high-error regime.
