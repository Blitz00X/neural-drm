# How much private context sustains a decision advantage?

This section uses the exogenous symmetric hidden Markov model of [the finite-memory analysis](MEMORY.md). The chain and the report channel are fixed. Both observers know the model, see all the same public reports and have the same objective. A private signal can only reveal information about the current and earlier states. Its randomization is independent of future state and report innovations. It cannot alter the chain. All rates below are statistical information in bits. A fractional rate does not prescribe a message length, price or implementation.

## Accounting for a stream of signals

At step \(t\), after report \(D_t\), a private signal \(Z_t\) is received. Let \(B_t\) be the probability vector for the current state given all reports through \(t\) and all **earlier** signals. Let \(X_t\) be the posterior after the new signal. Its conditional mean is \(B_t\). Conversely, any chosen distribution on posteriors \(x_j\) with weights \(w_j\) and mean \(B_t\) is feasible. In state \(i\), send symbol \(j\) with probability \(w_j x_{j,i}/B_{t,i}\). Zero-probability coordinates may be ignored.

We count the conditional information

\[
 r_t=I(Y_t;Z_t\mid D_{\le t},Z_{<t})=\mathbb E[H(B_t)-H(X_t)] .
\]

The optimal single-guess accuracy is \(s_t=\mathbb E\max_i X_{t,i}\). A signal that also transmits irrelevant history could cost more under a full path information measure. The constructions here draw the signal from the current state and the shared and private records known to the receiver, so conditioning on those records the signal carries no further information about earlier states once the current state is known. The same minimum therefore holds if one charges for state history rather than just the current state.

Use \(Pp=u\mathbf1+a p\) for the transition, \(Ep=b\mathbf1+c p\) for the report distribution, and \(h_m(x)=h_2(x)+x\log_2(m-1)\) for the entropy of one mass \(1-x\) and \(m-1\) equal alternatives. Conditional on \(X_{t-1}=p\), the expected entropy of \(B_t\) is

\[
 L(p)=H(Pp)+h_m(e)-H(EPp)
\]

by the chain rule for state and report. It follows exactly that

\[
 \sum_{t=1}^{N} r_t
 = \sum_{t=1}^{N}\mathbb E\Psi(X_t)
   +\mathbb E[L(X_0)-L(X_N)],\quad
 \Psi(p)=L(p)-H(p).
\]

The boundary term is bounded in absolute value by \(\log_2 m\). The cost \(\Psi\) at a single posterior can be negative. Only its long-run mean has the interpretation above.

### A dimension-independent argument for the high-accuracy end

Put \(v=b+c u\). The cost is symmetric and strictly convex. In the interior its diagonal second derivatives, multiplied by \(\ln 2\), are

\[
 1/x-a^2/(u+a x)+(ac)^2/(v+ac x)>0 .
\]

For a fixed largest coordinate \(s\), averaging over permutations of the other coordinates gives the smallest possible cost at \(p_s=(s,(1-s)/(m-1),\ldots)\). Jensen's inequality in time and across histories therefore gives

\[
 \bar r\ge\max\{0,\Psi(p_{\bar s})\}.
\]

Here and below use long-run averages when they exist, or any joint subsequential limit. The function on the right is nondecreasing for \(s\ge 1/m\). At perfect accuracy this is sharp, with cost
\(h_m(q)+h_m(e)-h_m(q+ae)\). Reveal the state at each step and use the previous state and the current report as context.

More generally let \(s_+\) be the fixed posterior peak after an indefinitely repeated public report, the unique solution above \(1/m\) of

\[
 s_+=\frac{d(u+a s_+)}{b+c(u+a s_+)}.
\]

For \(s\ge s_+\) the bound \(\Psi(p_s)\) is sharp. If the last posterior was a permutation of \(p_s\), the minimum coordinate after the next transition and public report is at least \((1-s)/(m-1)\). The worst case is reporting the previous winner, and the stated fixed point is precisely the threshold for this inequality. Hence the new belief is in the convex hull of the permutations of \(p_s\). Split the belief into these posteriors at every step. The same condition holds at initialization from a uniform prior. The boundary term vanishes on averaging.

## Binary case, all sustainable accuracies

For two labels use signs and write \(x=2p_1-1\in[-1,1]\). A guess is correct with probability \(s(x)=(1+|x|)/2\). Use \(\Psi(x)\) to mean the preceding cost at the corresponding posterior. The next public belief from a post-signal value \(x\) has kernel \(K\),

\[
 f_\pm(x)=\frac{a x\pm c}{1\pm acx},\qquad
 w_\pm(x)=\frac{1\pm acx}{2},\qquad
 Kv(x)=\sum_{\sigma=\pm} w_\sigma(x)v(f_\sigma(x)).
\]

### Optimal rule

There is an optimal **confidence threshold** for each attainable mean accuracy above the public baseline. For a number \(\tau\in[0,1]\), if the signed public update including previous private records is \(y\), do the following.

* For \(|y|\ge\tau\), send no information. The posterior remains \(y\).
* For \(|y|<\tau\), split it into \(+\tau,-\tau\) with weights \((1+y/\tau)/2,(1-y/\tau)/2\). The actual conditional signal probabilities follow the mean-preserving formula above.

The magnitude after the signal thus evolves by replacing each \(|f_\pm(x)|\) with \(\max(\tau,|f_\pm(x)|)\), using \(x\ge0\) for the old magnitude and measuring agreement relative to its favored category. Every threshold is optimal at its own stationary accuracy. This allows an exact one-parameter description of the entire tradeoff. The transition law of the source stays fixed throughout.

### Proof by a bounded relative value function

For a finite multiplier \(\lambda\ge0\) maximize mean \(\lambda s-\Psi\). This differs from the desired mean \(\lambda s-r\) only by the boundary term already identified. For discount \(0<\gamma<1\), the value at a belief before private splitting is the fixed point

\[
 V_\gamma=\operatorname{cav}\,[g+\gamma K V_\gamma],
 \qquad g(x)=\lambda s(x)-\Psi(x),
\]

where \(\operatorname{cav}\) is the least concave majorant. Indeed, take the maximum expected continuation over all splits of that mean. The operator is a sup-norm contraction with factor \(\gamma\). The solution is even and concave. The kernel preserves concavity by the perspective identity, since each probability and its product with the signed posterior are affine in the input. Symmetry is also preserved.

On \([0,1]\) the function inside the concavification is strictly concave, by strict convexity of \(\Psi\) and linearity of \(s\) there. It has a unique maximum at some \(\tau_\gamma\). The concave majorant of its even extension is constant between the two symmetric maxima, following the original function outside. This is exactly the threshold rule.

For clarity, the passage to average reward needs no assumption that all policies mix uniformly. All outputs of \(K\) lie in \([-M,M]\) with \(M=(a+c)/(1+ac)<1\). For an even concave \(V\), its oscillation on that interval is at most \(M\) times its oscillation on \([-1,1]\), by the chord from zero to one. Hence \(\operatorname{osc} V_\gamma\le\operatorname{osc} g/(1-M)\). Subtract \(V_\gamma(0)\). The centered functions are uniformly bounded and uniformly Lipschitz on \([-M,M]\) by interior concavity. Applying \(K\) gives an equicontinuous family on the full interval. Adding \(g\) and applying the threshold form preserves a common modulus of continuity. A uniformly convergent subsequence as \(\gamma\uparrow1\) gives a continuous even concave \(V\) and a scalar \(\rho\) satisfying

\[
 \rho+V=\operatorname{cav}\,[g+KV].
\]

Here the scalar is a subsequential limit of \((1-\gamma)V_\gamma(0)\), bounded by the reward extremes. Summing this identity as an inequality for any chosen splits bounds mean reward by \(\rho\). The maximizing threshold attains equality, since the bounded value difference disappears on averaging.

### Why this traces the whole frontier

For ordered signed inputs the two updates \(f_\pm\) are increasing, the plus update is larger and has increasing probability. A common uniform draw therefore couples the two output beliefs in order. Their expectations are the corresponding \(a x\), so the mean distance in this coupling is exactly \(a\) times the original distance. Taking absolute values and applying a common floor can only decrease it. Consequently the magnitude kernel contracts the Wasserstein distance of order one by at most \(a<1\). Every threshold has a unique invariant magnitude law and the law varies continuously with the threshold, with distance at most \(|\tau-\tau'|/(1-a)\).

For a fixed multiplier every maximizing stationary threshold gives the same magnitude law. In the average-reward equation above, at a fixed pre-signal belief an optimal split must have the prescribed post-signal magnitude almost surely. This follows from the unique maximum on the positive half and strict concavity outside the constant portion. Any other optimal stationary threshold has zero expected slack in this same equation, and therefore its invariant law is also invariant under the prescribed magnitude rule. Uniqueness proves the assertion.

The optimal accuracy as a function of the multiplier is thus continuous. For any convergent sequence of finite multipliers take a convergent subsequence of their maximizing thresholds. Continuity of stationary scores makes its limit optimal, and all optimal thresholds at that multiplier have the same score. At multiplier zero the silent rule is optimal since information has nonnegative mean. As the multiplier grows without bound, the score approaches one by comparison with the finite cost of perfect accuracy. Every intermediate accuracy is therefore supported by some multiplier.

Finally, increasing the floor increases the stationary magnitude in increasing convex order. For a convex nondecreasing function on magnitudes, taking the absolute value with a floor gives an even convex function on signed beliefs, and the perspective argument shows that \(K\) preserves this property. Iterate from the same start and pass to stationarity. If two floors give the same mean magnitude, the lower floor's process must already have raw magnitudes at least as large as the higher floor almost surely. Indeed, applying the higher floor for just one step to the lower stationary law can only raise its mean, and the result is bounded above by the higher stationary mean in this order. Equality forces zero one-step increment. The invariant laws then coincide. Thus every threshold traces optimal points, including any flat portions of the parametrization. At the endpoint accuracy one use the perfect-revelation formula.

For a next-label or next-report target, multiply the achievable excess accuracy by \(a\) or \(ac\) respectively. This rescaling applies to signals about the current or earlier states without access to future innovations.

## The cost of the first small improvement

Let \(R(s)\) be the minimum sustainable information rate for accuracy \(s\), and let \(s_0\) be the accuracy using only public reports. In the binary model write \(r\) for the positive fixed point of \(f_+\), the largest stationary magnitude from public reports. The relevant scale for small gains is the least possible confidence of an optimal public decision. For \(q>q_*\) put \(l=(c-ar)/(1-acr)>0\). Then

\[
 \lim_{\Delta\downarrow0}\frac{R(s_0+\Delta)}{\Delta}
 =\begin{cases}
 0,&q\le q_*,\\
 \log_2[(1+l)/(1-l)],&q>q_* .
 \end{cases}
\]

At the boundary we can say more. With \(q=q_*=e(1-e)\), put \(\theta=q/a\) and \(\kappa=\log(a)/\log(\theta)\). For fixed \(0<e<1/2\),

\[
 \boxed{R(s_0+\Delta)=\Theta\!\left(\Delta^{(2+\kappa)/(1+\kappa)}\right)
 \quad\text{as }\Delta\downarrow0.}
\]

The constants can depend on the process. This is a two-sided order of growth. It does not assert a limiting prefactor or a straight line over every finite plotting range.

### Marginal cost

For a stationary threshold \(\tau\), denote the magnitude just before the new signal by \(U\). The immediate gain is \(G=\mathbb E(\tau-U)_+/2\), and the rate is

\[
 \mathbb E\left[\{H_2(U)-H_2(\tau)\}\mathbf1_{U<\tau}\right],
 \qquad H_2(x)=h_2((1+x)/2).
\]

The total gain in stationary accuracy is at least \(G\), since the higher floor's input law is larger in increasing convex order and the expected raw magnitude is the increasing convex function \(\max(c,ax)\). For \(q\ge q_*\) and \(\tau\le r\), the stationary law is supported on \([0,r]\), with \(ar\le c\). Then the raw mean is exactly \(c\), the total gain is \(G\), and \(s_0=1-e\).

The signed public-only kernel has stationary support \([-r,r]\) when \(q\le q_*\). In fact its two increasing images cover that interval because \(ar\ge c\). Their probabilities are positive everywhere. In the coordinate \(\operatorname{atanh}(x)\) both maps have Lipschitz constant at most \(a\), since the transition is \(x\mapsto ax\) followed by a translation in that coordinate. Iterating inverse choices inside the interval and shrinking the resulting image intervals proves the support assertion. If a positive floor were inactive almost surely under its own stationary law, that law would be invariant for the public-only magnitude kernel. Uniqueness would force the public law, on which the floor activates with positive probability. Hence every positive floor improves accuracy. Its rate divided by its immediate gain is at most \(\log_2[(1+\tau)/(1-\tau)]\) by differentiation of \(H_2\). Letting \(\tau\downarrow0\) proves the first line.

For \(q>q_*\), all raw magnitudes on the stationary support are at least \(l\). Values approach \(l\) after long agreement runs followed by a disagreement, each such word having positive probability. A floor up to \(l\) leaves the public process unchanged. Every higher floor strictly increases accuracy by the increasing convex order argument. As \(\tau\downarrow l\), the derivative bound for the rate per immediate gain is squeezed between the log odds at \(l\) and at \(\tau\), proving the second line.

To pass from thresholds to the rate function, recall that stationary accuracy is continuous and nondecreasing in the floor and every intermediate accuracy is supported. In the first case any sequence of floors attaining positive gains decreasing to zero must tend to zero. In the second case such a sequence must tend to \(l\) from above. Otherwise a fixed floor strictly beyond the boundary would still have zero gain, contradicting strict improvement. This also justifies the elimination of the floor in the scaling result below.

### Critical scaling

At \(q=q_*\) we have \(a=(1+c^2)/2\), \(r=c/a\), and \(f_+'(r)=q/a=\theta\). For floors below \(c\), an agreement cannot trigger a signal. Immediately after a disagreement the post-signal magnitude belongs to \([0,c]\). Write \(k\) for the number of agreements since the last disagreement, counting only steps before the new report. From any starting magnitude \(x\in[0,c]\),

\[
 r-f_+^k(x)\asymp\theta^k.
\]

Indeed the second fixed point of \(f_+\) is \(-1/c\). The ratio \((r-x)/(x+1/c)\) is multiplied by \(\theta\) on each agreement. The magnitude at the following disagreement is \((c-a f_+^k(x))/(1-ac f_+^k(x))\), also comparable to \(\theta^k\) with constants independent of the floor.

The probability of at least \(k\) consecutive agreements immediately before the new report is comparable to \(a^k\). Each agreement probability is at most \(w_+(r)=a\). Starting anywhere in \([0,r]\), its relative shortfall after \(j\) agreements is bounded by a constant times \(\theta^j\). The product of the probability ratios is therefore bounded below by a positive constant uniformly in the run length. The chance of a subsequent disagreement is at least \(1-a>0\). An infinite preceding run has probability zero.

Combining the two comparisons shows \(P(U\le x)\asymp x^\kappa\) for small \(x>0\), uniformly over small floors in stationarity. Restricting to \(U\le\tau/2\) gives a lower bound, and using \(U<\tau\) gives the corresponding upper bound. The gain is of order \(\tau^{1+\kappa}\), while the rate is of order \(\tau^{2+\kappa}\) by the quadratic expansion of binary entropy at one half. Elimination of \(\tau\) proves the exponent.

## Computing stationary values with enclosures

[The integer program](stationary.py) bounds the invariant magnitude law in increasing convex order. Begin with mass at the floor below and mass at one above. Apply the exact threshold kernel. At each step merge the lower distribution in each grid cell to its conditional mean. Spread each upper atom over its two enclosing endpoints with the same mean. Jensen's inequality and preservation of increasing convex order keep the exact invariant distribution between the two. Both the hit function and \(\Psi\) are convex and nondecreasing in magnitude, so the resulting two expectations enclose the stationary scores at **any** iteration count. These are deterministic bounds, independent of simulation uncertainty.

The dyadic cells are finer near one. Store each atom as integer mass and integer first moment in common units. For rational inputs the update and both rounding operations use only integers. The entropy calculation encloses each logarithm too. After range reduction to \(1\le z\le2\), expand

\[
 \ln z=2\sum_{j\ge0}\frac{v^{2j+1}}{2j+1},\qquad v=(z-1)/(z+1)\le1/3.
\]

At scale \(S=2^{84}\), rounding \(Sv\) down and squaring with downward rounding gives an error below two units for \(Sv^2\). In successive powers the error stays below two units by the recurrence \(E'\le E/9+2/3+1\). Each of 28 terms therefore loses at most five units. The remaining scaled series is at most \(2S(1/3)^{57}/[57(1-1/9)]<1\). The code permits 256 units, uses opposite bounds in the denominator when dividing by \(\ln 2\), and rounds the exported decimals outward. A separate high-precision check and exact finite distribution comparisons are in [the audit](certify_context.py).

## Paying for precision at the same accuracy

A natural comparison reveals the exact state periodically, once every \(h\) turns. Between revelations it uses all reports. The long-run accuracy is \((1+\sum_{k=1}^{h-1} S_k)/h\) and the average conditional information charge is \(H(Y_h\mid Y_0,D_{1:h})/h\). The initial phase can be randomized. The comparison uses the same state chain, report law and decision target. The adaptive policy is free to send a partial signal after any public observation.

In the binary example with 5% reporting error and 1% turnover, a full update every three turns gives current-state accuracy \(59543/60000\) and next-report accuracy **93.42821%**. The information charge is about 0.01949535 bit per turn. An adaptive floor \(522310/657179\) delivers the very same two accuracies at about 0.01437082 bit per turn, a **26.29% reduction**. The public-only next-report score is about 92.86364%. This is a difference in conditional information under the model, with no allowance for packet size, computation or delay.

The [matched comparison](results/context_matched.csv) includes all 30 combinations of six process settings and periods 2, 3, 4, 6 and 8. The program checks equality in two ways.

* For 18 settings the selected threshold makes every disagreement reset the magnitude to the floor and every agreement leave the public update intact. Starting with confidence \(p=(1+\tau)/2\) after a reset, the unnormalized masses along a run of agreements advance by the matrix with rows \((d(1-q),dq)\) and \((eq,e(1-q))\). Sum its geometric series on the starting vector \((p,1-p)\), then divide the first component by the sum of the two components to obtain
\[
 s=\frac{(d+eq)p+dq(1-p)}{(d+2eq)p+(e+2dq)(1-p)}.
\]
Invert this expression and verify the required branch inequalities. This determines the threshold exactly.
* For the other 12 settings, bisection finds floors with certified hit intervals below and above the target. Continuity ensures an equal-accuracy point in between. Monotonicity of the optimal rate bounds its information cost by those of the two enclosing floors. The two threshold columns indicate whether an exact fraction or a bracket was used.

The stationary and periodic charges both use outward-rounded enclosures in this comparison. Savings are most pronounced among the tested settings when turnover is at or near the critical value and updates are sparse. This observation describes this panel, without claiming a universal numerical percentage.
