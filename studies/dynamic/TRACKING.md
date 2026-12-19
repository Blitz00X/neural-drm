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

## A bound that does not grow with alphabet size

For **any** finite \(m\ge2\), the same \(B(e,q)\) is an upper bound on the largest sustainable error. Consequently, whenever \(B(e,q)\le1/2\), the preceding construction is sharp on every such alphabet. This regime includes the low-error examples of this study. Beyond one half the binary construction alone gives no matching argument.

Here is a proof with a finite-horizon cost. The line with \(j=1\) follows immediately from repeating the last report. Fix an integer \(j\ge2\) and abbreviate \(b=j+1\), \(a=b/(2j)\). Charge two integer units per disagreement and \(j\) per comparator change, multiplying by \(a\) at the end. These reproduce the coefficients \(\alpha_j,\beta_j\).

### Accounting for the best reference path

Keep the minimum past cost for each possible category at the current time, allowing a change into that category just before the current report. Subtract the global minimum. The resulting integer vector \(x\) has minimum zero and maximum at most \(j\). Initially it is zero. For report \(i\) form

\[
 z=x-2\mathbf e_i,\qquad c=2+\min z=\min(x_i,2),\qquad
 x'_h=\min(j,z_h-\min z).
\]

Indeed, add two to every non-matching coordinate and allow a change from the cheapest coordinate for \(j\) units. The running minimum increases by \(c\). Thus \(\sum c\) is the minimum path cost in integer units. This recurrence is only an accounting device. It uses no access to the hidden categories.

### Forecast and potential

For any vector \(x\), choose the unique level \(\lambda\) so the positive parts \(w_h=(\lambda-x_h)_+\) sum to \(b\). Let \(K\) be the set of positive coordinates and \(k=|K|\). The prediction distribution on a normalized integer vector is

\[
 p_h=\begin{cases}(w_h-1/k)/j&h\in K,\\0&h\notin K.\end{cases}
\]

The smallest positive \(w_h\) is at least \(1/k\), since \(k\lambda=b+\sum_{h\in K}x_h\) is integral. The probabilities sum to one. Define

\[
 F(x)=\tfrac12 b^2+\max_{u\ge0,\ \sum u_h=b}
   \{-x\cdot u-\tfrac12\|u\|^2\}
 =\tfrac12 b^2-x\cdot w-\tfrac12\|w\|^2 .
\]

The identity follows by completing the square or the optimality conditions. Adding a constant \(v\) to all coordinates subtracts \(bv\) from \(F\).

For a normalized, clipped vector, write \(g\) for its second smallest entry, counting ties. Use a small correction

\[
 C(x)=\begin{cases}
 (1-1/m)/2 &g=j,\\
 1/4 & g<j,\ k=2,\ j-g\text{ even},\\
 0 &\text{otherwise}.
 \end{cases}
 \qquad U(x)=\frac{F(x)-C(x)}{2j}.
\]

We prove the one-step bound

\[
 1-p_i+U(x')-U(x)\le a c. \tag{1}
\]

For a nonnegative vector with minimum zero, \(F\ge0\) by putting all the mass at a minimum. If \(g=j\), the corrected potential is exactly zero. With two positive masses and even \(j-g\), the smaller mass is at least \(3/2\) when \(g<j\). The uncorrected value is \((b-g)^2/4\) there. Hence \(U\ge0\) always.

### Proof of the step bound

Let \(z^0=z-\min z\). If its second entry in sorted order is at most \(j-1\), its level is at most \(j\), since the two lowest coordinates already supply at least \(b\) at that level. Clipping above \(j\) leaves \(F\) unchanged. Otherwise clipping gives a vector with \(g'=j\), whose corrected value is zero. In all cases the quantity \(L=F(z^0)-2jU(x')\) is nonnegative. Translation of \(F\) makes (1) equivalent to

\[
 F(z)-F(x)+C(x)-L\le 2+2jp_i. \tag{2}
\]

Consider the path \(x-r\mathbf e_i\) for \(0\le r\le2\). Along it the derivative of \(F\) with respect to \(r\) is \(w_i\), directly from the unique maximizer. Once positive, \(w_i\) has slope \(1-1/k(r)\) between consecutive changes of the positive set. The level is nonincreasing so the other positive coordinates can only leave.

* If \(i\in K\), integration gives \(F(z)-F(x)\le 2w_i+2(1-1/k)=2+2jp_i\).
* If \(i\notin K\), the positive part starts at zero and its slope is at most one. The increase is at most two.

This proves (2) for zero correction. If \(C=1/4\) in the second case of its definition, the two masses are half-integers with smaller mass at least \(3/2\). For \(i\in K\) the two remain positive during the entire move and the level drops by one. The new gap has the same parity as \(j\). Below \(j\) the same correction is paid at the end. If the gap reaches \(j\), the raw two-coordinate value is \(1/4\) and the clipped corrected value is zero. Thus \(L\ge1/4\) either way. For \(i\notin K\), its integer coordinate is at least half a unit above the half-integer level. The increase is at most \((3/2)^2/2=9/8\), leaving more than enough room for the correction.

Finally, when \(g=j\), the rule forecasts the unique leader with certainty. A matching report costs zero and leaves the state unchanged. Another report costs two units. The next gap is \(j-2\), the two positive masses are \(j-1/2,3/2\), and the next corrected numerator is \(9/4-1/4=2\). Hence \(1+1/j=2a\) gives (1) with equality. This covers all cases.

Summing (1) proves that for every sequence, the expected number of mistakes is at most

\[
 \min_{y_{1:T}}\{\alpha_j M(y)+\beta_j S(y)\}
 + \frac{(j+1)^2}{4j}(1-1/m).
\]

The second term bounds \(U(0)\). Taking the reference to be the true sequence and averaging proves the claim. This proof does not assume a bound on the number of categories used by the reference, or independence of any of the reports.

## Removing the global mixture and the look-ahead

The stationary mixture proves the lower bound as stated. For positive turnover, the same value up to the half-error boundary can also be attained with a single stationary, ergodic finite-state generator. Its internal state is richer than the label alone.

Start a round at a boundary with label \(y\). A quiet round emits \(y\) once and stops. For a round of type \(s\) pick a second category uniformly among the other \(m-1\) categories, use the pair as the endpoints of a walk of width \(n=s+1\), start at the endpoint \(y\), and toss fair reports until the first boundary visit **after at least one toss**. Assign the reached endpoint as the intended label throughout this round and as the starting boundary for the next round. Every round ends with an accurate report. The duration has mean \(d_s=(n+1)/2\) since the first step inward has probability one half and the remaining mean from height one is \(n-1\). The latter follows from the quadratic solution \(h(n-h)\) of the hitting-time recurrence. The probability of changing the label at the start of this round is \(1/(2n)\).

To see the error rate, the expected numbers of visits to the successive pre-toss heights in a round starting at zero are one at zero and \((n-h)/n\) at each interior height \(h\). These solve the flow balance with a half-unit injection at height one. The conditional mismatch at zero is \((n-1)/(2n)\), and at every interior height it is \((n-2)/(2n)\) by averaging the two next-step hitting probabilities. This gives \((n-1)/4\) expected errors per round, including the width-one case by direct inspection. Dividing by the duration recovers \(e_s,q_s\).

For desired **time fractions** \(w_s\) from the mixture, choose types independently at round starts with probabilities proportional to \(w_s/d_s\), using duration one for the quiet type. The renewal reward formula then gives exactly the prescribed time fractions. An equivalent proof assigns each round's expected occupation counts, divided by mean duration, as stationary masses. Start the boundary label uniformly. The finite-state process on its recurrent support is irreducible because each pair can be chosen and crossed, and aperiodic because an immediate return is possible. This assertion requires positive weight on a moving type. With zero turnover a fixed label and independent reports suffice for the small-error range.

There are two useful views of the same process.

* For scoring, use the fair toss representation. Conditional on all earlier tosses, boundaries, pairs and the type in force, a new toss in an active round is fair. This conditioning excludes the unrevealed destination. No forecast from earlier reports can have error below one half of the active time fraction. The last report always belongs to the current pair, including at the start of a new round, so repeating it attains that value. A quiet step is also predicted correctly.
* For generation, first draw the destination at the round start using the crossing probability \(1/(2n)\). Generate each next step conditional on this destination. At an interior height \(h\), for destination \(b\), multiply each ordinary step probability by \(f_b(h')/f_b(h)\), where \(f_n(h)=h/n\), \(f_0(h)=1-h/n\), and \(h'\) is the new height. At the starting endpoint replace the denominator by the probability of that destination after a positive number of steps. The two weights sum to one. Their product telescopes, giving the same law of completed rounds. This uses only finite current state and fresh randomness.

The second representation is causal in an augmented state. The probability of a change, conditional on everything in the generator, generally depends on whether a round just ended. The stronger assumption of a fixed transition kernel on the label even given all past reports remains a separate question.
