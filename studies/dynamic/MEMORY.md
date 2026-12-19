# When can an old fact still change a decision?

## Model and comparisons

Consider a stationary uniform label on \(m\ge2\) symbols. It changes with probability \(q\) each step, equally to any other label. The report is wrong with probability \(e\), again uniformly over the alternatives, with independent noise at every step. The transition and report draws are independent conditional on the current label. Assume \(0<q,e<(m-1)/m\) unless noted. Put

\[
 d=1-e,\quad b=e/(m-1),\quad u=q/(m-1),\quad
 a=1-mu,\quad c=d-b.
\]

The transition maps a posterior \(p\) to the prior \(P(p)=u\mathbf 1+a p\). Write \(F_i(p)\) for updating this prior on a report of \(i\), multiplying its \(i\) coordinate by \(d\), all others by \(b\), and normalizing. All words have positive probability. Each \(F_i\) is an injective projective map and takes segments onto segments.

A window of length \(h\) contains \(D_1,\ldots,D_h\). Compare three observers predicting \(Y_h\) with the same loss.

* The **window** observer sees just those reports.
* The **history** observer also sees every report through time zero.
* The **state** observer additionally knows the exact value of \(Y_0\). Earlier reports can then be discarded by the Markov property.

Write \(A_h,A_\infty,S_h\) for their optimal mean accuracies. \(A_\infty\) is independent of the choice of time origin. Knowing the full state at time zero is the most informative cue available from any source confined to the past and independent of future innovations given that state. All results concern expected performance over histories.

Two further targets are immediate. One-step prediction of the next label scales all accuracy differences by \(a\). Prediction of the next report scales them by \(ac\). This follows because the new probability of each candidate is a common constant plus that positive factor times its current posterior. It applies to lists of a fixed size too.

## The critical parameter

Define

\[
 q_* = \frac{de}{d+b},\qquad
 T(x)=u+a\frac{dx}{dx+b(1-x)} .
\]

The threshold for an optimal last-report rule has a literature history. See [Ordentlich and Weissman](https://web.stanford.edu/~tsachy/pdf_files/On%20the%20optimality%20of%20symbol-by-symbol%20filtering%20and%20denoising.pdf) for the binary setting and [Lathouwers and Bechhoefer, Appendix C](https://arxiv.org/pdf/1704.08719) for symmetric multiple states. The analysis below distinguishes finite windows, a perfectly known old state and the choice of loss. It makes no priority claim.

| Transition probability | Do older reports improve the window's best single guess? | Does the state observer beat the history observer? |
|---|---|---|
| \(0<q<q_*\) | Yes, for every finite \(h\) | Yes, for every finite \(h\) |
| \(q=q_*\) | No, even one report suffices | Yes, for every finite \(h\) |
| \(q_*<q<e\) | No | Only for \(h<h_0\) |
| \(e\le q<(m-1)/m\) | No | No, including at lag one |

The cutoff \(h_0\) is the first \(h\ge1\) for which \(T^{h-1}(1-q)\le d\). Successive applications are iterates, not powers. In the third row \(h_0\) is finite. In the last row it equals one. An equality in the cutoff criterion can give ties but no gain.

For a list of \(k\) distinct guesses with \(2\le k<m\), both comparisons are **strictly positive for every finite window** throughout the open parameter range. The same strictness holds for the gain in optimal expected log score for all \(m\). A change in the number of acceptable guesses can remove the finite cutoff entirely.

## Proof

### A bound on posterior coordinates

If every prior component lies in \([(1-x)/(m-1),x]\), with \(x\ge1/m\), the prior for the following step lies in the corresponding interval with upper endpoint \(T(x)\). The updated coordinate at the report increases and is at most \(dx/[dx+b(1-x)]\). Each unreported coordinate is at least \(b(1-x)/[(m-1)(dx+b(1-x))]\). Transition preserves these bounds. All are sharp on a constant run starting from a symmetric prior favoring that symbol.

When \(x\le d\), the largest ratio of coordinates in this interval is at most \(d/b\), so the report is always a maximizer after updating. The function \(T\) is increasing and strictly concave, with a unique fixed point in \((1/m,1)\). Its value at \(d\) is at most \(d\) exactly when \(q\ge q_*\). Iteration from the uniform prior increases to the fixed point. Iteration from \(1-q=T(1)\) decreases to it.

For \(q\ge q_*\), the history observer can always choose the last report, including with an infinite past by convergence of the finite conditional probabilities. For the state observer the sharp bound before the final report is \(T^{h-1}(1-q)\), attained after knowing \(Y_0=i\) and observing \(h-1\) copies of \(i\). If this exceeds \(d\), following it with any other report makes \(i\) strictly better than the last report. This proves a positive advantage. If the bound is at most \(d\), no word gives an improvement. At equality of the model parameter \(q=q_*\), iteration from above approaches \(d\) strictly from above at every finite lag.

### Why no finite window suffices below the threshold

A useful principle for a single guess is that conditioning on more data gives equal expected accuracy exactly when a maximizer based on the coarser data remains a maximizer almost surely after the finer data. Indeed, the gap is the expectation of the nonnegative difference between the new maximum and the new probability of the old choice. The same principle holds for lists.

Suppose \(q<q_*\). Choose a finite prefix length \(L\) so that the prior after a constant prefix of \(L\) reports, just before the following report, has a peak \(T^L(1/m)>d\). The same holds at every longer prefix length. Let \(K\) be the convex hull of the possible priors after such a fixed prefix length, considering all words of that length. It is invariant under permutations and contains a full-dimensional simplex spanned by its constant-run points. Dimensions and interiors below are relative to the probability simplex.

For any two reports \(i\ne j\), the images of \(K\) under the two observation updates have **overlapping interiors**. In fact, the uniform prior lies in the interior and has ratio one. The constant-\(i\) point has ratio \(p_i/p_j>d/b\). On the intervening open segment there is an interior point with ratio exactly \(d/b\). Updating it on \(j\) gives the very same posterior as updating its coordinate swap on \(i\). Both images contain an open neighborhood of this posterior, since positive diagonal rescaling and normalization are invertible on the interior. Appending a common suffix of reports preserves the open overlap. The transition is nonsingular on the simplex, and both transition and observation map relative interiors of full-dimensional convex hulls to relative interiors of their images. These maps take convex hulls to convex hulls. For normalized linear updates the convex weights are simply reweighted by the positive normalizing factors.

Now suppose the last \(h\) observations were as good as \(h+L\). For every word of length \(h\), some one category wins on every posterior obtained by varying the earlier \(L\) reports, hence on their entire convex hull by linearity. Two words differing only in the earliest of those \(h\) reports must have the **same** winning category. Otherwise two distinct categories would tie on an open set, which is impossible. Drop the earliest report and repeat with prefix length \(L+1\). Iterating shows that a single category must win on all words of length \(h+L\), contradicting the different unique winners on constant runs. In particular \(A_{h+L}>A_h\) for every \(h\). The extra prefix length \(L\) need not grow with the window.

For the second comparison, the same contradiction supplies a word of length \(h\) for which no one choice is optimal for all initial states. Otherwise those choices would also be optimal under every posterior mixture from the earlier reports. Given even the entire earlier report history, all states at time zero have positive probability, since the transition and observation have strictly positive entries. All remain possible given the window. In detail, if the history choice is \(c_0\) and the state-conditioned posteriors are \(p_j\), the conditional gain is \(\sum_j w_j[\max_i p_j(i)-p_j(c_0)]\). Each weight is positive and at least one bracket is strictly positive for any choice of \(c_0\). This gives \(S_h>A_\infty\).

### Lists and log score

Fix a suffix comprising only symbol \(i\). Knowing \(Y_0=j\ne i\) makes \(j\) strictly more probable than every other unreported symbol after that suffix, since each update and transition preserves this ordering. An earlier single report of \(j\) does the same relative to observing the suffix alone. The first report of \(i\) also makes it strictly more probable than all symbols outside \(\{i,j\}\), since it breaks their initial tie by a factor \(d/b>1\). Thus both \(i\) and \(j\) are in the top two. With \(j=i\), the unique maximum is \(i\). For \(k\ge2\), any optimal list must include the favored \(j\), whatever its identity. No list of fewer than \(m\) categories works for all these possibilities. The equality criterion therefore gives both strict comparisons. For optimal log score, distinct posteriors give strict improvement by strict concavity of entropy. Injectivity preserves their distinction through any fixed finite suffix.

## How small is a strictly positive advantage?

In the last-report region, let \(G_h=S_h-A_\infty\). For a useful range of observation errors we can compute the entire curve without enumerating words. Put \(z=d/b\). A sufficient condition for the formula below is \(z\ge1+\sqrt m\). This includes \(e=.05\) with two or eight categories.

Set \(A=1-q\) and \(B=u\), then perform the following simultaneous update \(h-1\) times.

\[
 \begin{pmatrix} A'\\B'\end{pmatrix}
 =
 \begin{pmatrix}
 (1-q)d & q b\\
 ud & (1-u)b
 \end{pmatrix}
 \begin{pmatrix} A\\B\end{pmatrix}.
\]

These are the unnormalized masses for the initial label and each other label before the final report, along a prefix matching the known starting state. Then

\[
 G_h=(m-1)\,[bA-dB]_+,\qquad q\ge q_*.
\]

To prove the formula, the set of priors with maximum ratio at most \(z\) is invariant under a report and transition in this region. The report \(j\) becomes a maximizer. To bound its next ratio to any \(k\), it suffices that

\[
 a d(p_j-p_k)\le(z-1)u[b+(d-b)p_j].
\]

Use \(p_k\ge p_j/z\) and \(p_j\le d\). The strongest remaining condition is at \(p_j=d\), where it reduces to \(T(d)\le d\).

Starting from a known state, before the first different report the prior has one peak \(p\) and \(m-1\) equal alternatives \(v\ge u\). If the peak is at most \(d\) the prior is already in the invariant region. Otherwise a different report leaves the original category in first place. After transition, a sufficient condition for the ratio to any alternative to be at most \(z\) is

\[
 a(p-zv)\le(z-1)u[1+(z-1)v].
\]

Here \(p-zv=1-(m-1+z)v\le1/(z+1)\), using \(u\ge z/[(z+m-1)(z+1)]\). The sufficient inequality follows from \(z(z-1)\ge z+m-1\), equivalent to the stated noise condition. Thus only a first disagreement at the very last report can yield an advantage. Summing its unnormalized gains over the alternatives proves the formula.

At the critical point the row vector \((b,-d)\) is a left eigenvector of the displayed matrix with eigenvalue \(u\). Consequently,

\[
 \boxed{G_h=(e-q_*)\left(\frac{q_*}{m-1}\right)^{h-1}.}
\]

For eight categories and 5% error, the first step gives an advantage of about 0.0373 percentage points. Each additional step multiplies it by about 0.00709. Exact positivity and practical relevance are separate questions. The noise condition is sufficient, and the geometric formula should not be applied outside it without a new proof.

## A two-report check

Keep only the present report and one report \(h\) steps earlier. Conditional on the current state, the older report is a mixture of copying it with weight \(a^h c\) and an independent uniform draw otherwise. This follows by time reversal of the symmetric chain. The present report has copy weight \(c\) and is conditionally independent of the older one. Including the older report leaves the best single guess unchanged. For \(2\le k<m\), include both reports if distinct, filling the remaining places uniformly. Relative to a list based on the latest report alone, the exact gain is

\[
 e\,a^h c\,\frac{m-k}{m-1}.
\]

On an incorrect current report the older report supplies a correct candidate on its copy branch, improving on random filling by \((m-k)/(m-1)\). The uniform branch gives no gain. This comparison excludes intervening reports, unlike the window theorem above.

At \(q=0\) the label is constant and an infinite sequence of informative reports identifies it almost surely. At full independent refresh \(q=(m-1)/m\) all earlier state information is irrelevant. Perfect reporting makes the current answer certain. At fully uninformative reporting \(e=(m-1)/m\) no history of reports teaches the state. These endpoints are outside the strict-comparison table.

## Computed checks

[The exact window table](results/memory_windows.csv) brackets the accuracy of the history observer between the window and the state observers. Each row sums over every report word, grouping equivalent continuations by their permutation symmetry. The program computes all hit probabilities as fractions, then prints decimals for readability. The column `width_exact` is \(S_h-A_h\), an upper bound on the value of reports older than the window. It equals the value of the old state over full history only in the last-report region. The entropy columns use floating-point arithmetic.

For eight categories, \(e=.05\) and \(q=.01\), nine reports bound the next-report accuracy with full history between 92.98793398% and 92.98793873% (outward rounding). One report gives 89.3967%. The worst joint law with the same budgets in [the tracking analysis](TRACKING.md) gives 91.3333% with full history. The process assumptions therefore matter even after the observer receives the entire past.

At the eight-category critical point \(q=133/2680\), the additional accuracy from knowing the old state is \((1/2680)(19/2680)^{h-1}\). At lag nine this is about \(2.38\times10^{-21}\) in probability, invisible in a subtraction of two ordinary double-precision scores near .95. Adding one older report instead of an exact state leaves the single-guess score unchanged, yet raises two-guess coverage from 95.7143% to 99.5259% at lag one.

**A failed extension.** At high observation noise, a first disagreement can leave the earlier state relevant to a later disagreement. For two categories, \(e=.49\), \(q=.2499=q_*\), and \(h=2\), the first-disagreement term gives .06000099 while the true gain is .11510002. The summed word calculation supplies the counterexample. The strict-comparison table remains valid there.
