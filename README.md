# Neural DRM

**Can a model imitate a world without learning what was hidden?**

In one experiment, a model passed the prediction test on **all 512 maps** while learning **zero bits** about 16 hidden terrain details. When we made those same details larger, it passed on **none** of the maps. The model knew the underlying terrain in both cases.

This research began with a question about embedding license checks in neural networks. It now studies how observations, prior knowledge and the scoring rule affect what a model can reproduce.

[Original paper](NOTE.md) · [Transfer experiments](studies/transfer/README.md) · [Information experiments](studies/information/README.md) · [Six-phase decision study](studies/decision/README.md) · [Revisits and player utility](studies/revisits/README.md)

> **Reading the scores.** A high observer score means easier prediction. A high player score means better playability. These studies use synthetic systems and public handwriting benchmarks. No commercial game or deployed DRM was tested.

## What if the player comes back?

On an unchanged tile, the previous display is already a prediction. If the display repeats 99% of the time, someone who remembers it has a 99% baseline.

Even when errors can follow any schedule, a display that is at least 95% faithful at each visit lets the best observer average at least **91.67%** on the next three visits after the first. [Proof and exact limits](studies/revisits/LIMITS.md) · [Interactive English and Turkish example](studies/revisits/demo.html)

We also asked what display errors cost a player. In a controlled example two layouts have the same number of open tiles, the same 48-step trips and the same counts of incorrect openings and closures. With replanning, one gives **8.79% completion** and the other **99.59%**. The difference is whether a valid detour exists.

![Matched routes and their completion rates](studies/revisits/routes.png)

**Did the changes make the same task harder for the observer?** On 256 independent synthetic terrains, the full player already had a 7.36-point lead over a neural observer that saw one quarter of the grid. With three collisions permitted, scattered changes increased that lead by 2.83 points. With no collisions permitted, they reduced it by 7.18. A five-neighbor predictor showed little change in the gap. These outcomes depend on the available observations, policy and budget.

[Same-task replication](studies/revisits/TASK.md) · [Experiment and bounds](studies/revisits/README.md) · [Check the results](studies/revisits/REPRODUCE.md) · [Two directions to revisit later](studies/RESUME.md)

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

## Equal information, different decisions

Two systems revealed one bit about an eight-way target. Each flipped each bit 25% of the time. Yet the best single guess succeeded 25% of the time for A and 50% for B. With four guesses the ranking reversed.

![Same information, different decisions](studies/decision/choices.png)

The [six-phase study](studies/decision/README.md) covers exact enumeration, dependency controls, repeated observations, neural estimates and two handwriting benchmarks. Pure linear rewiring at fixed rank showed no effect. The handwriting studies equalized observation counts, with no claim of equal information about the digit.

[Original proposal](studies/NEXT.md) · [Decision study checks](studies/decision/README.md#reproduction)

## Check the evidence

For the December studies, use Python 3.12 and a fresh virtual environment.

```bash
python -m pip install -r studies/transfer/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B studies/verify.py
```

The check reruns the information experiments, reconstructs transfer results from the archived CSVs and replays one example per model family in a temporary directory. To redraw the figures, install Matplotlib and run `python studies/figures.py`.

For the earlier PyTorch experiments, use the [Phase 0 instructions](PHASE0.md). Cite the [original publication](CITATION.cff) for Phase 0 and the exact commit for the December follow-up.

[Code · MIT](LICENSE) · [Text, figures and results · CC BY 4.0](LICENSE-CC-BY-4.0.txt) · [Change history](CHANGELOG.md)
