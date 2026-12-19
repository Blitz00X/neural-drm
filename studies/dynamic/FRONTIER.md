# Computing the remaining budget surface

[The first proof](TRACKING.md) settles small budgets, and [the diagonal proof](DIAGONAL.md) includes some large budgets. Here is a general characterization by finite linear programs, with independently checkable exact answers at selected off-diagonal points. The number of states can grow quickly.

## 1. Moving to stationary laws

Write \(F_m(e,q)\) for the largest sustainable error in the arbitrary joint-law model. Its value equals the maximum over stationary joint laws of the error from predicting the present report using the entire report past, subject to the two one-time probability budgets.

To justify this, for any one-sided law take horizons approaching its limsup average error. Choose a time uniformly in each horizon and place it at the origin. Extend outside the sample in any consistent fashion. By compactness of probability laws on the finite-alphabet sequence space a subsequence converges weakly to a stationary law. The budgets pass to the limit, since endpoints cost a vanishing fraction. For any fixed window, the optimal error is a continuous concave function of its block probabilities. It is a sum over histories of the branch mass minus the largest next-symbol mass. Mixing time origins and shortening the observable past can only raise this error on average. Hence the limiting law has at least the original limsup error for every finite window. Taking increasing windows gives the full-past result by bounded martingale convergence. Conversely, for any stationary law the growing-history errors converge to that same full-past value. The stationary objective is an infimum of continuous functions and is upper semicontinuous, so its maximum is attained.

This also shows why the two marginal constraints can be enforced at every step even though the value is an asymptotic average. The construction does not give a pathwise bound on the number of changes in every short interval.

## 2. Finite supporting problems

For nonnegative prices \(\alpha,\beta\), let \(\rho(\alpha,\beta)\) be the maximum stationary value of

\[
 R-\alpha P(Y_t\ne D_t)-\beta P(Y_t\ne Y_{t-1}).
\]

For \(e,q>0\), concavity and separation of the closed achievable hypograph give

\[
 F_m(e,q)=\inf_{\alpha,\beta\ge0}\{\rho(\alpha,\beta)+\alpha e+\beta q\}.
\]

Indeed one may mix laws, raise their allowed budgets and lower their claimed error. The resulting hypograph is convex, closed by compactness and bounded above. The constant accurate law gives \(\rho\ge0\), so minimization may be limited to prices at most \((1-1/m)/e\) and \((1-1/m)/q\), respectively. Each coordinate of the minimized expression is 1-Lipschitz as a function of its price, since the corresponding slope is a budget minus a probability. Rational prices suffice. A rectangular rational grid covering both ranges with spacing \(\delta\) therefore gives an upper estimate within \(\delta\) of the optimum by rounding each price to the nearest grid coordinate. This is a convergence guarantee, not a claim that fine grids are cheap. On the axes, the answers are \(\min(q,1-1/m)\) for perfect reports and \(\min(e,1-1/m)\) for a fixed label, by the tracking bound and symmetric examples.

Factor two positive rational prices as \((\alpha,\beta)=\lambda(A,B)\) with positive integers \(A,B\). If either price is zero the support is simply \(1-1/m\), by independent uniform reports and a reference with zero cost in the priced coordinate. For positive prices, track the best reference with integer charges \(A\) per error and \(B\) per change. From normalized integer gaps \(x\) and report \(i\), use

\[
 C_i=\min(x_i,A),\quad
 T_i(x)_j=\min(B,x_j+A\mathbf1_{j\ne i}-C_i).
\]

The initial all-zero state corresponds to a freely chosen reference. The sum of increments \(C_i\) is the minimum reference cost for the block. The attainable state set is finite. It suffices to work with sorted gaps and keep the reordering of categories after every report. Sorting ties stably fixes the convention.

At each state the optimization can choose a nonempty subset of ranks \(J\), with a uniform next report among them. The stage reward is

\[
 1-1/|J| - \frac{\lambda}{|J|}\sum_{i\in J} C_i.
\]

Transitions follow the corresponding \(T_i\). Maximize expected reward over nonnegative state-action masses of total one with equal incoming and outgoing masses at each state. This finite stationary linear program has value \(\rho\).

**Upper direction.** Each conditional next-report distribution decomposes into a mixture of uniforms on nested sets of its largest components. With sorted probabilities \(p_i\), the prefix of length \(k\) gets weight \(k(p_k-p_{k+1})\), with final \(p_{m+1}=0\). This preserves the error as well as expected cost. Time-averaged masses in the finite graph obey flow balance in the limit. The actual reference incurs at least the block minimum, establishing the upper direction.

**Lower direction.** Sample a stationary state-action law from the graph and keep a uniform starting permutation of the labels. The representation lifts to actual reports because each reordering is a permutation. Even told the graph state, permutation and chosen subset before each report, a forecaster incurs the displayed uniform-subset error. The report-only observer can have no smaller error. A matching reference cost can be obtained by a limiting argument. Divide a stationary two-sided report realization into blocks of length \(N\), using an independent uniform phase. Choose a minimum-cost reference inside each block. Starting that block with all gaps zero can only lower its minimum relative to the graph's actual nonnegative initial costs. Joining blocks costs at most \(B/N\) per step. The joint laws are stationary and all have the same report marginal. A weak limit as \(N\to\infty\) preserves that marginal and costs at most the graph mean. Together with the upper direction this proves equality. A particular optimal graph flow need not meet separate budgets until a suitable reference is found.

## 3. Exact verification without trusting a numerical optimizer

The files [frontier.csv](results/frontier.csv) and [machine.csv](results/machine.csv) have a matching pair of certificates for each row. The data in [frontier_witnesses.json](results/frontier_witnesses.json) and [machine_witnesses.json](results/machine_witnesses.json) are rational. The [standard-library checker](frontier.py) rebuilds the graph, computes the inequalities and verifies the stationary joint law. Optimization is optional for verification.

For an upper certificate, a scalar \(g\), a nonnegative price factor \(\lambda\) and a potential \(V\) must satisfy, at each state,

\[
 \sum_i [1-g-\lambda C_i+V(T_i x)-V(x)]_+\le1.
\]

Forecasting each category with at least the indicated probability and summing the step inequalities gives the upper bound \(g+\lambda(Ae+Bq)\). Equivalently these are all the subset inequalities for the preceding stationary program. The numerical solver picks a candidate basis. The equalities of that basis are solved with fractions. Only the resulting inequalities and a separate matching law serve as certificates.

For a lower certificate, store a probability flow \(W(x,i,y,z)\) on each sorted graph edge \((x,i)\) and two reference ranks. The edge goes to \(t=T_i x\). The permutation \(\pi\) maps the new ranks back to the old ones. In the first file \(y\) is the current reference rank and \(z\) the next one. The checker enforces the following properties.

1. Total mass is one. State-rank masses \(M(x,y)=\sum_{i,z}W(x,i,y,z)\) equal incoming masses. Write \(M(x)=\sum_y M(x,y)\) and \(d(x,i)=\sum_{y,z}W(x,i,y,z)\).
2. For every positive edge and destination rank,
\[
 M(t)\sum_y W(x,i,y,z)=d(x,i)M(t,z).
\]
Thus when the stationary chain is run backwards, the previous display edge conditional on the destination state has a distribution independent of the destination reference rank. Successive backward sampling therefore projects to the ordinary reversed display-edge chain. In forward time, even given its whole graph past and category ordering, the next rank has probability \(d(x,i)/M(x)\). A uniform permutation independent of the rank process at the origin, transported both ways by the edge permutations, realizes the labeled process. Consequently \(1-\sum_x\max_i d(x,i)\) is a lower bound on the optimal report-only error.
3. Charge a mismatch for \(y\ne i\) and a change for \(y\ne\pi(z)\). Their weighted frequencies meet both budgets. Each positive edge also attains its minimum path recurrence, and the lower score equals the upper score.

Condition 2 matters. Merely balancing the average frequencies of single reports could hide information in earlier reports that an optimal observer would exploit.

## 4. A smaller machine than the price denominators suggest

In the last example the integer update weights are used solely to define a finite forecast memory. The proof prices are optimized independently. If the old reference rank is \(y\) and the new one is \(z\), require for every edge and both ranks

\[
 1-p_i(x)+V(t,z)-V(x,y)\le
 g+\alpha\mathbf1_{\pi(z)\ne i}+\beta\mathbf1_{\pi(z)\ne y}.
\]

Here \(p(x)\) is a probability vector. The potential telescopes along any reference path. In this convention the stored ranks mean **previous and current**, so the mismatch uses \(\pi(z)\). The lower-flow test uses the same timing. No minimum-reference recurrence needs to be assumed in this proof.

For \(m=3,e=3/10,q=1/10\), a search with small integer weights suggested a normal near \(11/15\). Keeping this update graph but freeing the two prices gives a 60-state upper certificate. The exact price ratio becomes \(5522727/7519108\). A stationary witness on 29 of the states attains the upper bound

\[
 F_3(3/10,1/10)=836116183/1409006920\approx0.5934081452 .
\]

The state counts describe sorted costs. Implementing the predictions on named categories also requires the current ordering. This is an example of a finite exact certificate discovered by exploration, not a theorem that a small graph always suffices.
