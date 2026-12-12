# Original decision-study proposal

[Completed study and results](decision/README.md) · The text below preserves the proposal as it stood before the runs. · [Open research directions](RESUME.md)

## Research checkpoint · 12 December 2026

**Proposed only.** The last completed experiment varied the magnitude of a hidden feature. The next question is whether its *role* can change the best achievable score when magnitude stays fixed.

## First check whether the comparison is possible

Let Y be the desired output, X the observations and L the loss. The minimum expected loss is

`R* = E_X [ min_action E[ L(action, Y) | X ] ]`.

If two systems induce exactly the same joint distribution of X and Y under the same loss, their optimal risks are identical. Rewiring an internal representation alone cannot change this quantity. Holding the **marginal** distributions fixed still allows the conditional distributions to change. Equal mutual information by itself also leaves room for different decisions.

## Proposed experiment

1. Start with 16 independent fair bits. Enumerate the 65,536 possible states. Use the same observation masks, task, loss and bit amplitudes in every comparison.
2. Compare dependency patterns under matched resource budgets. Match the target distribution, observed information and fully informed performance. Report any mismatch before interpreting a difference.
3. Group states that yield identical observations. For classification, use the most frequent target in each group. For squared error, use the conditional mean. Weight groups by probability.
4. Include controls that merely rename the bits or reorder equivalent calculations. Their optimal risks must agree. Exclude experiments where the scoring rule directly penalizes a missing bit.
5. Only after this comparison, test learned models and measure the gap between their loss and the optimal risk.

**Stop** if the apparent effect vanishes under the matched controls or comes entirely from a weaker learning algorithm. Establish prior work in Bayesian decision theory, value of information and Boolean function analysis before claiming novelty.
