# How unpredictable can a faithful display be?

[Back to the experiment](README.md) · [Question before measurement](LIMIT_PLAN.md) · [All finite bounds](results/finite_limits.csv) · [Checks](verify_limits.py)

Suppose a hidden label stays fixed. On every visit the display agrees with it at least 95% of the time. An observer remembers the previous displays and tries to predict the next one. **Even if we choose any pattern of dependent errors, the best observer must average at least 91.67% on visits 2, 3 and 4.** A concrete distribution achieves exactly this value. Over visits 2 through 8 the corresponding minimum is about 92.895%.

These numbers concern the **next display**. They say nothing about a new location the observer has never seen. The assumptions and the direction of the optimization matter.

* Each probability averages over the latent state and the display mechanism. The fidelity requirement applies to each visit separately. Some individual histories can be much worse.
* The intended label is fixed for the sequence. The observer knows the joint law, recognizes the state and has all previous displays, with no private feedback. Scores are optimal single guesses under exact match. Earlier observations can always be ignored.
* The system chooses the joint law to minimize prediction accuracy subject to fidelity. It may use arbitrary dependencies and change its behavior over time. No keep-or-redraw assumption is imposed. The law cannot depend on the observer's private random choices.

## A four-visit result that fits on paper

Write the four displays as $a,b,c,d$ and the hidden label as $y$. Let $e_i$ be one if display $i$ is wrong and zero otherwise. Consider this simple predictor.

1. For $b$, repeat $a$.
2. For $c$, choose uniformly between the first two displays.
3. For $d$, take the majority of the first three. If all three differ, choose uniformly between the first two.

Let $L$ be the expected number of mistakes in the three guesses for a **fixed** sequence, averaging just the predictor's coins. Every sequence obeys

$$
L \leq \tfrac32(e_1+e_2)+e_3+e_4.
$$

Here is the complete case check.

| First two displays | Third display | Why the bound holds |
|---|---|---|
| Both correct | Any | The first prediction is correct, the second misses exactly when $c$ is wrong and the last predicts $y$. |
| Both wrong | Any | The right side already allows three mistakes. |
| Exactly one wrong | Correct | The first prediction misses, the next loses one half in expectation and the last predicts $y$. |
| Exactly one wrong | Repeats the wrong one | The first two predictions lose 1.5 together. The last can lose at most one more. |
| Exactly one wrong | A third distinct label | The first two predictions miss. The last loses one half if $d$ is correct and at most one otherwise. |

If each display has marginal error at most $e$, the expected number of misses is at most $5e$. A Bayes predictor can match or improve on this policy. Its mean accuracy over three predictions is at least $1-5e/3$. The predictor above does not need the joint law to obtain this guarantee.

### Why this cannot be improved under those assumptions

Choose $y$ uniformly and an alternative uniformly among the other labels. With probability $1-4e$ show the correct answer all four times. Otherwise make exactly one mistake, assigning probability $e$ to each possible position. Each display has fidelity $1-e$.

For $0 \leq e \leq 0.2$ and at least two labels, the optimal predictions score $1-2e$, $1-2e$ and $1-e$. After two different displays either one is equally likely to be true. By the fourth visit the first three always have a correct majority. At 5% error these scores are 90%, 90% and 95%. Their average equals the bound. This witness has **at most one error**. Its negative dependence is allowed by the stated marginal constraints.

The [independent checks](verify_limits.py) cover all 32,768 assignments of five eight-way labels and evaluate the witness with fractions on 2, 3 and 8 labels. The case argument covers any alphabet size. A different bound would be needed if every conditional history had to remain 95% faithful.

## Finite horizons via linear programming

We minimized two quantities separately. The mean objective asks how low the average accuracy across return visits can go. The peak objective asks how low the **largest** accuracy on any return visit can go. A lower bound on a peak guarantees that at least one visit reaches the stated value. The two objectives can use different minimizing distributions.

| Total visits including the first | Minimum mean | Minimum peak |
|---:|---:|---:|
| 2 | 90.000% | 90.000% |
| 3 | 90.000% | 90.000% |
| 4 | 91.667% | 91.667% |
| 5 | 91.875% | 92.000% |
| 6 | 92.444% | 92.533% |
| 7 | 92.580% | 92.727% |
| 8 | 92.895% | 93.027% |

These are eight-label results at 95% fidelity, rounded to three decimals. [The data](results/finite_limits.csv) also include two labels and the 80% and 99% conditions.

### What was optimized

Let $p_w$ be the probability of a complete word of displays and a final hidden label. It must sum to one and be nonnegative. For each visit the total weight of words where that display is wrong is at most $e$. For each nonempty history $h$ before the last visit, introduce $u_h$ at least as large as the joint mass of $h$ and any one possible next symbol. The Bayes score at that depth is the sum of those maxima. Minimizing their sum or an upper bound on each depth's sum gives a linear program.

All constraints are invariant under simultaneous relabeling. The Bayes score is convex in the word probabilities, since each history takes the maximum of linear functions. Averaging a law over all permutations therefore cannot increase either objective. An optimum exists among symmetric laws. Store words as equality patterns in order of first appearance. After $k$ distinct labels have appeared, a new-symbol branch is divided equally among $m-k$ remaining labels. The eight-visit, eight-label case uses 21,146 patterns including the hidden coordinate.

### How to verify the optimization

[limits.py](limits.py) computes two witnesses per instance. A feasible distribution supplies an upper bound. To compensate for rounding, the code adds enough mass to an all-correct word before normalizing. The lower bound uses nonnegative penalties for display errors and a weighted prediction rule. For every word, add the weights assigned to its correct next displays and the penalties for its actual display errors. Take the minimum over all words, then subtract the maximum allowed expected penalty. The result is a lower bound because the weights for each history sum to at most its prediction budget. For a mean, divide the total by the number of return visits. For a peak, the depth budgets sum to at most one.

The [stored integer witnesses](results/certificates.json.gz) bracket each optimum without trusting a floating-point solver status. The largest gap among 84 instances is below $3\times10^{-11}$ as a probability. The optional full check compares 28 small problems to unreduced, explicitly labeled optimization. These bounds do not require extrapolation from a neural fit.

## What happens over many visits?

There is also a general information bound. Let $H_t$ be all displays through time $t$, let $F$ be the minimum per-visit fidelity, and let $A_t$ be the optimal probability of predicting the next display given $H_t$, averaged over histories. Use bits throughout. Define $d_+(F,a)$ as binary relative entropy $d(F\Vert a)$ if $a<F$ and zero otherwise.

$$
\sum_{t=1}^n d_+(F,A_t) \leq H(Y\mid D_1) \leq h_2(1-F)+(1-F)\log_2(m-1).
$$

The last inequality assumes $F\geq 1/m$. Here $m$ is the alphabet size and $h_2$ denotes binary entropy.

**Proof.** Compare the true joint distribution of history, intended label and next display with a second distribution that keeps the history and draws the last two variables independently given that history, preserving both conditional marginals. Their relative entropy is the new conditional mutual information. In the first law the event that the two labels agree has probability at least $F$. In the second it has probability

$$
q=\mathbb E\sum_y P(Y=y\mid H_t)P(D_{t+1}=y\mid H_t) \leq A_t.
$$

Keeping only this yes/no event cannot increase relative entropy. When $A_t<F$, monotonicity of binary relative entropy on opposite sides of the two arguments gives a cost of at least $d(F\Vert A_t)$. Otherwise zero is a valid floor. The chain rule sums these costs to at most the uncertainty remaining after the first display. Encoding whether the first display is wrong and, if necessary, which of the other labels is correct gives the entropy ceiling.

The function $d_+(F,a)$ is convex in $a$. Jensen's inequality therefore gives a bound on average accuracy. For eight labels and 95% fidelity the first display leaves at most 0.426765 bits. The mean over 100 return visits must reach at least 93.144%, and over 1,000 at least 94.452%. For any fixed threshold below fidelity, the number of visits whose **history-averaged** Bayes score stays at or below that threshold is finite. For instance at most 42 return visits can score 92% or less, even when they are scattered through a longer run. This does not limit how many errors an individual observer may make.

The entropy bound need not be tight. The finite programs are more informative over short horizons. The infinite-horizon mean floor approaches the fidelity itself, and an independent symmetric redraw with that fidelity caps the next-display accuracy at the same value even if the hidden label is known. This establishes the limiting minimum average under these assumptions. [Entropy calculations](results/entropy_limits.csv)

### Scope and prior work

The ingredients are standard. See [MIT 6.441, chapters 2, 3 and 5](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/pages/lecture-notes/) for conditional mutual information, data processing and Fano-type bounds. [Prediction with expert advice](https://www.microsoft.com/en-us/research/publication/towards-optimal-algorithms-prediction-expert-advice/) is related to competing against a constant label. Our constraint is an expected fidelity floor on each visit, and our objective is exact next-display accuracy. This is a derivation for the present model. Priority in the literature has not been established.
