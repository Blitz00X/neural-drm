# Where to resume the research

**12 December 2026** · The [six phases](decision/README.md) are complete. The current [Neural DRM revisit study](revisits/README.md) asks how repeatability, fidelity and task success interact. The two directions below are parked. Each has an independent first test and a stopping rule.

Before either project, run `python -B studies/decision/verify.py` from the repository root. Keep new results in a new folder so that an exploratory observation cannot silently become its own confirmation. See the [original proposal](NEXT.md) for the starting hypothesis.

## Direction 2 · How task choice changes the value of information

**Question.** Given sensors with matched information about the same target, when can we predict a change in their ordering as the permitted decision or loss changes?

**Evidence so far.** With a uniform eight-state target, A and B both reveal one bit on the first observation. Both have a 25% error rate for each bit. A and B score 25% and 50% with one guess, tie at 75% with three, and score 100% and 87.5% with four. Another pair matches all pairwise error distributions but has top-one scores of 18.75% and 25%. The fixed-rank linear control found no effect. These are finite examples. The general distinction between information and decision value is established in prior work, discussed in the [literature section](decision/README.md#1-what-the-literature-already-establishes).

**Resume with** [matched laws](decision/results/matched.csv), [pairwise controls](decision/results/pairwise.csv), [repeated observations](decision/results/dynamics.csv) and [model fits](decision/results/neural.csv). The original calculations are in [exact.py](decision/exact.py) and [higher.py](decision/higher.py).

1. Start with the five matched laws under the uniform prior. For every observation sort the posterior masses and sum the largest k for k from 1 to 8. Average under the observation distribution. Remove pairs equivalent up to relabeling.
2. Specify two nonuniform prior families before inspecting new scores. Recalculate information after every change to a prior. Equality on the first uniform observation need not persist.
3. Evaluate exact class loss, Hamming loss, lists and abstention costs separately. The full joint law and the loss together fix the Bayes risk. Keep a pure relabeling as a negative control.
4. Freeze an ordering prediction and test it on a new family. Archive the full curves, counterexamples and an independent calculation.

**Continue only if** a condition predicts a new reversal beyond what the existing decision curves already describe. Otherwise close with a worked teaching example.

## Direction 3 · The smallest observation set that preserves a task

**Question.** Can we select a low-cost subset of observations whose score stays within two percentage points of full observation, without exhaustive search at scale? Check tolerances of one and five points separately. Record acquisition and search costs separately.

**Evidence so far.** On common terrain, [100 samples along three paths](transfer/results/coverage_summary.csv) passed 93/96 trials while 300 along one path passed 71/96. With exactly 32 pixels the [Optdigits SVM](decision/results/fixed_pixels.csv) averaged 89.59% to 96.02% across complementary layouts. The best observed [PenDigits nearest-neighbor split](decision/results/pen.csv) among 35 pairs, 0346 versus 1257, averaged 93.84%. It was identified after inspecting test results. Equal observation counts alone do not match information or acquisition cost.

**Resume with** [application.py](decision/application.py), [controls.py](decision/controls.py), [pen.py](decision/pen.py) and the [data checks](decision/README.md#reproduction).

1. Treat each PenDigits coordinate pair as one observation. Check the provenance of the writer metadata. Use a writer-disjoint validation design when identities are verifiable. Keep official test labels outside all subset and hyperparameter decisions.
2. Enumerate all 255 nonempty subsets of eight positions on the development split to establish a small-problem reference. Compare equal spacing, random selection, greedy addition, pair contributions and backward elimination with the same model, seeds and k from 1 through 8.
3. Report score loss relative to the optimum, saved measurements, search evaluations, time and uncertainty across writers. Since earlier research examined the official test set, use reserved writers or fresh data for a new confirmation.
4. If there is a useful gap, test eight Optdigits blocks, then 64 individual pixels. Restrict exhaustive comparisons to tractable sizes. Leave applications to longer context selection for later.

**Continue only if** a method saves measurements on new writers or a new task under the chosen tolerance and improves on simple baselines after accounting for search cost.
