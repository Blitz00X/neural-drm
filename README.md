# Neural DRM

**Can a model imitate a world without learning what was hidden?**

In one experiment, a model passed the prediction test on **all 512 maps** while learning **zero bits** about 16 hidden terrain details. When we made those same details larger, it passed on **none** of the maps. The model knew the underlying terrain in both cases.

This research began with a question about embedding license checks in neural networks. It now studies how observations, prior knowledge and the scoring rule affect what a model can reproduce.

[Original paper](NOTE.md) · [Transfer experiments](studies/transfer/README.md) · [Information experiments](studies/information/README.md) · [Next experiment](#where-we-stopped)

> **Reading the scores.** A pass means the **imitating model** succeeded. Higher counts mean easier imitation. All experiments use synthetic systems. The December studies use mathematical models of terrain, with no commercial game or deployed DRM involved.

## What does a high score tell us?

Start with a known landscape. Divide a hidden patch into 16 cells and add a small hill or hollow to each. The model knows the base elevation and moisture, but it may be missing the sign of every change.

![At zero bits learned, passes fall from 512 to 0 as relief increases from 1% to 20%. With all 16 bits, every map passes.](figures/information.png)

At 5% relief, knowing eight signs raised the pass count from **241 to 428** at the same observation budget. At 1%, the scoring rule could barely distinguish the models. A pass required both elevation R² ≥ 0.90 and at least 95% accuracy on four terrain classes.

[How we counted bits](studies/information/README.md) · [512-map measurements](studies/information/results/confirmation.csv)

## Why the placement of observations matters

We also tested a simpler world. A known terrain was rotated, scaled and shifted. The model saw one small patch and had to predict a distant one. Following three different paths gave it more useful evidence than sampling one path three times as densely.

![On shared terrain, three paths with 100 total observations passed 93 of 96 trials. One path with 300 passed 71. On varied terrain, the counts were 87 and 71.](figures/paths.png)

The second comparison reuses the same paths and transformations with a different base terrain in each trial. We measured sample counts, not the travel cost of reaching those paths.

[Study design and uncertainty](studies/transfer/README.md) · [Paired results](studies/transfer/results/coverage_paired.csv)

## How the evidence changed

| Experiment | What we measured | What we learned |
|---|---|---|
| [Learned license check](VERDICT.md) | A keyless student reached R² 0.9926 and 96.69% terrain accuracy. | The student received exact labels from the generator. This measured task learning under privileged supervision. |
| [Cellular automaton](VERDICT_EXPANSIVE.md) | The small rule survived 128 steps in all three runs at 10,000 samples. | The harder rule failed the one-step calibration. We could not isolate exponential growth in sample cost. |
| [Tent map](VERDICT_TENT.md) | All nine main runs reached the error threshold at step six. | Increasing sample counts did not resolve the mechanism. The result remains inconclusive. |
| [Session changes](VERDICT_PRACTICAL.md) | Both groups reached mean R² 0.9999 inside the observed patch at 10,000 samples per session. | The original test established local prediction only. |
| [Unseen regions](studies/transfer/results/legacy.csv) | On identical observations, the generic model passed 0/18 region tests. The model given the terrain structure passed 18/18. | A failed learner alone cannot establish that a task is hard. |
| [Hidden detail](studies/information/README.md) | A fixed amount of missing information produced very different scores. | Report what the model knows and what the task requires separately. |

The [original Phase 0 guide](PHASE0.md) preserves the early experiments, run commands and publication context. The [claim ledger](CLAIMS.md) traces the November paper to its measurements.

## Where we stopped

**12 December 2026 · Exploratory follow-up complete · No peer review**

We stopped pursuing simple terrain transformations as a protection mechanism. The latest experiment changed how large the hidden features were. That leaves a sharper question open.

> If hidden information, physical magnitude, observation budget and task all stay fixed, can changing only the dependencies between features increase the minimum achievable prediction error?

The proposed next study would enumerate small systems, compare the best possible decisions under each observation and check that the fully informed baseline stays equally accurate. [Design notes and stopping criteria](studies/NEXT.md). No results for that study exist yet.

## Check the evidence

For the December studies, use Python 3.12 and a fresh virtual environment.

```bash
python -m pip install -r studies/transfer/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B studies/verify.py
```

The check reruns the information experiments, reconstructs transfer results from the archived CSVs and replays one example per model family in a temporary directory. To redraw the figures, install Matplotlib and run `python studies/figures.py`.

For the earlier PyTorch experiments, use the [Phase 0 instructions](PHASE0.md). Cite the [original publication](CITATION.cff) for Phase 0 and the exact commit for the December follow-up.

[Code · MIT](LICENSE) · [Text, figures and results · CC BY 4.0](LICENSE-CC-BY-4.0.txt) · [Change history](CHANGELOG.md)
