# When matching observations cannot settle the question

Suppose a researcher knows the full probability law of every report sequence. They also have arbitrarily many independent labeled examples up to some fixed window length. Could these still be insufficient to find the value of a longer memory? Yes, even for an autonomous binary Markov state, with the same fidelity, the same rate of change, and causal reports.

## A pair with arbitrarily long agreement

Choose \(0<q\le e<1/2\) and a positive integer \(L\). Write \(B_t=\mathbf1\{D_t\ne D_{t-1}\}\) for visible changes and \(E_t=\mathbf1\{Y_t\ne D_t\}\) for errors. On every step independently refresh with probability \(2q\). Without a refresh hold the state and report. At a refresh draw a fresh fair state, choose an error flag, then report the state with that flag applied. The current fair state draw is independent of the flag. The two models differ only in the error draw on a refresh.

* **Independent draw.** Draw an error with probability \(e\), independently of all earlier data.
* **Lag-dependent draw.** Use probability one when \(B_{t-L}=1\), and probability \(r_0=(e-q)/(1-q)\) otherwise. Use fresh randomness when needed.

Every step is causal. Even given the entire model past, both states and reports individually have conditional change probability \(q\), since a refresh supplies a fair bit in either role. The displayed change indicators are independent Bernoulli variables with parameter \(q\) in both models. The state process is the same symmetric Markov chain in both. The marginal error probability is \(e\), because the lag bit has probability \(q\), refreshing is independent, and the flag is held between refreshes. A refresh is not always noticeable. On half of them the report happens to repeat.

For a useful equivalent sampling order take independent refresh flags. At each refresh draw a fair report independent of the past, draw the indicated error, then recover the state. This reorders independent fair randomization and leaves the same joint law. Equivalently choose a fair initial sign and generate the change bits as independent fair flips at refreshes and zero otherwise. This representation also supplies a stationary construction with independent old randomness.

### The joint blocks agree, including all labels

Consider observations and labels at times \(0,\ldots,L\). At time zero the state of the system can be described by the uniform report, the current error and the register \(B_{1-L},\ldots,B_0\). These components have a product distribution, with error probability \(e\) and independent register bits of probability \(q\).

To verify the only delicate independence, condition on the last refresh time \(J\le0\) and the register. The seed \(B_{J-L}\) lies strictly before the register and before that refresh. Specifying the last refresh constrains refreshes only at and after \(J\), so this seed still has its original distribution. The error at time zero is the one drawn at \(J\). The sign remains uniform by symmetry. Equivalently one can verify directly that the product distribution is invariant under shifting the register and drawing the flag from its departing bit.

During the next \(L\) steps the lag-dependent mechanism consumes these independent register bits once apiece. They have not appeared among the change indicators observable within this block. After averaging them out, the joint block distribution agrees exactly with that of independent refresh errors. This gives equality for **all lengths through \(L+1\)**. No amount of independent training at those lengths resolves which rule is used. Overlapping blocks with recoverable ordering, or longer labeled sequences, provide different data.

At length \(L+2\) the last refresh decision can depend on the first visible change within the block. Conditional on the preceding joint block, the last transition kernels differ only in the refresh mixture of weight \(2q\). At a refresh the total variation distance is the absolute difference of the two error probabilities. Averaging gives the exact block distance

\[
 2q\{q(1-e)+(1-q)(e-r_0)\}=4q^2(1-e).
\]

The same distance holds if only the final true label is retained along with the reports. The common non-refresh component cancels and the two error outcomes correspond to disjoint final state/report pairs. The [explicit chain check](results/delayed_blocks.csv) sums the joint block laws for small lags.

## What a longer history buys

In the independent model even the entire report history leaves error probability \(e\). In the lag-dependent model, conditioning on a display change makes refresh certain. On a repeat, the probability of no refresh is

\[
 \theta=(1-2q)/(1-q).
\]

Write \(r(1)=1,r(0)=r_0\). The posterior probability of a current error evolves as

\[
 z_t=\begin{cases}
 r(B_{t-L})&B_t=1,\\
 \theta z_{t-1}+(1-\theta)r(B_{t-L})&B_t=0.
 \end{cases}
\]

For any finite report window start with \(z=e\) through the first \(L+1\) reports, then apply this recurrence. The best current-state decision flips the last report if \(z_t>1/2\). Its gain over using that report is \(\mathbb E(2z_t-1)_+\). When only one more report beyond the common block is available, the event \(B_t=B_{t-L}=1\) alone guarantees gain at least \(q^2\). The gain for predicting the next state is multiplied by \(1-2q\). The next **report** still has accuracy \(1-q\) in both models, regardless of the length of the report past.

The effect need not vanish as the common block gets longer. Consider the age \(k\) of the most recent visible change. If its seed bit is one, the posterior is at least \(r_0+\theta^k(1-r_0)\), even without using intervening seeds to improve that lower bound. The seed precedes the change and is independent of the event specifying its age. A simple decision rule therefore guarantees the following advantage with full history, uniformly in \(L\).

\[
 q^2\sum_{k\ge0}(1-q)^k[2(r_0+\theta^k(1-r_0))-1]_+ .
\]

For \(q=e=.05\) this is about **1.296 percentage points** for every lag. This lower bound concerns current-state inference. It does not increase the predictability of future reports.

### A finite upper limit on the history needed for a single choice

After a visible change of age \(k\ge L\), the last \(k-L\) seed bits are zero. The current posterior is then at most \(r_0+\theta^{k-L}(1-r_0)\). Let \(K\) be \(L\) plus the smallest nonnegative integer \(j\) for which \(r_0+\theta^j(1-r_0)\le1/2\). If there has been no visible change for \(K\) steps, a single guess can safely use the last report. Otherwise the window of \(L+1+K\) reports contains the latest visible change and all the seeds needed since that step. Thus that window attains full-history single-guess accuracy. This is a sufficient length. It need not be the shortest. Posterior probabilities can still change beyond it.

The [exact window table](results/delayed_windows.csv) groups words by the age of the latest change. For age \(k\), earlier seed bits are independent until they reach the known change and its following run of zeros. The remaining sum is a weighted sum of at most \(L\) Bernoulli variables. The [calculation](delayed.py) splits that sum in two, sorts the partial sums and integrates the positive part with integers. It checks the case with no change inside the available update range separately. The [audit](certify_delayed.py) compares against direct report-word enumeration and against an explicit stationary joint chain.

| Error | Change | Lag | Indistinguishable labeled length | Sufficient report length | Current accuracy with independent errors | Current accuracy with lag-dependent errors |
|---:|---:|---:|---:|---:|---:|---:|
| 5% | 5% | 8 | 9 | 30 | 95% | 96.4310% |
| 5% | 5% | 24 | 25 | 62 | 95% | 96.3630% |
| 5% | 1% | 24 | 25 | 122 | 95% | 95.2684% |
| 20% | 20% | 24 | 25 | 52 | 80% | 87.4349% |

The independent-error column here draws errors at refreshes and holds them between refreshes. The independent observation noise in [the symmetric filter](MEMORY.md) is redrawn on every step. These differ even if the two reported marginal percentages coincide.
