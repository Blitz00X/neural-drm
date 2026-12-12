# Repeated observations in Neural DRM
Local analysis plan, 12 December 2026. This is a prospective lab note, not a public preregistration. This work extends the six-phase decision study. It uses synthetic models and self-generated observations only.

## Question

Can a system keep its intended state difficult to infer across visits while remaining faithful to that state, stable for a player and hard to predict on the next display? Distinguish this from generalization to a new location, or a change in the intended world itself.

## Exact experiment

Use the prior three-bit additive error laws A and B, uniform target, one guess and equal first-read budget. For a static target, at each step keep the last error with probability r and draw a fresh independent error otherwise. Hidden refresh decisions are never provided. Enumerate observation histories up to six visits. Use r in {0,.25,.5,.75,.9,.95,.99,1}. Primary measures: Bayes accuracy on the underlying symbol, Bayes accuracy on the next displayed symbol, repeat consistency, and per-visit fidelity to the clean state. Include normalized information and whole-symbol vs bit accuracy. Negative controls reproduce the archived fully frozen and fully fresh results. Add a quality control distribution with 95% correct symbols and residual mass spread uniformly among the seven alternatives. A 95% fidelity / 95% repeatability operating point is illustrative, not industry practice.

A correlated sequence has fewer independent views than a fresh one. Condition on a public session break in a separate analysis. If the target stays the same and only the displayed error refreshes at known boundaries, distinct sessions are fresh measurements. If the target is independently redrawn, old sessions should not improve the posterior for the current state. Never pool stable and changed ground truth.

## Learned terrain experiment

Use the archived 3-octave smooth procedural world. Train one small network per world on clean labels for a 2D grid. Freeze it before measuring observability. Convert its outputs into an eight-state terrain label. Both utility and observer accuracy refer to this frozen model, with agreement to the procedural source reported separately. The observer has no training labels for the underlying terrain in its own fit. Repeated observations are synthetic. No real product or hidden credentials.

Compare identical coordinates and teacher seeds across clean, permanently perturbed, session-persistent, and independently perturbed displays. Measure fidelity and consistency for the legitimate player, the error on previously visited coordinates and accuracy on disjoint coordinates, both inside and outside the observed region. Use a memory-only reference and a learned coordinate model. Record the share of cells visited separately. Compare fixed and changed worlds separately. Include a high-fidelity condition. Separate independent held-out worlds from development probes. No filtering of poor runs by score. Use world-level paired summaries; intervals here are descriptive.

## Decision

A reduction in prediction of the hidden state is insufficient when visible output remains easily predictable. Any reduction obtained by corrupting player-visible task labels must be costed against the same clean baseline. A predictor's failure on unseen regions is not evidence of protection. Report the analytic bound even if the neural estimates differ. Negative results are deliverables. Preserve minimally sufficient reproducible data, seeds, code and checks without credentials, machine paths, or private logs.
