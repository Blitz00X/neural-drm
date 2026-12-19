# When the label itself moves

19 December 2026. Local working plan for a mathematical follow-up to [the fixed-label study](../revisits/LIMITS.md). All data in the core experiment are synthetic. The object of study is finite-state prediction, with no interaction with deployed systems.

## Questions

1. Can an observer infer as much from the last reading as from the whole past? Separate exact current prediction, next state, next report, list accuracy and conditional information. Start with a stationary symmetric hidden Markov chain, then vary the process while preserving the marginal change rate.
2. If only the mean frequency of true changes and display errors is known, what optimal next-display accuracy is unavoidable? Distinguish marginal constraints at every time, sequence-average constraints, a fully specified stochastic law and a causal observation mechanism. Avoid silently assuming their answers coincide.
3. Can identical observed histories arise from different hidden histories at equal fidelity and turnover? If so, how much does old evidence or additional context matter to a decision? Explicitly check equal-information controls. Compare against an informed decision maker on the same loss.
4. Does any observed effect survive finite training, or is it a property of exact inference in an idealized model? Use independent process seeds, a last-observation baseline and an analytic reference.

## Design and status

* Let Y_t be the intended state, D_t the display, e a bound on P(D_t ≠ Y_t), q a bound on P(Y_t ≠ Y_{t-1}). An observer sees past displays, including the present one only when the task calls for it. With m classes the best uninformative exact guess under a uniform prior scores 1/m.
* Use m = 2 and 8 as reference values. The previous quality example uses e = .05. Use independent uniform initial labels for symmetric processes. Treat endpoints such as a constant world, perfect observations and independent refresh as checks. No claims about typical games, human participants or deployed controls.
* Existing references already address memoryless filtering and tracking experts. Label reproductions clearly. Additional ideas developed during exploration will be dated in the log before expensive validation. Numerical optimization should be checked against exact lower and upper witnesses when possible.
* Preserve all supporting code, test inputs or seeds, results and constraints on interpretation locally. The two separate projects in [the backlog](../RESUME.md) remain separate.
