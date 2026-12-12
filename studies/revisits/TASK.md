# The same goal for both players

[Main report](README.md) · [First protocol](SAME_TASK_PLAN.md) · [Replication protocol](CONFIRM_PLAN.md) · [Measurements](results/task_summary.csv)

A complete player and a partial observer should be compared on the **same trip**. A percentage for tile classification and a percentage for completing a route measure different events.

## What information does each policy get?

Both policies receive the same start and goal, know these two tiles are open, know which terrain bit means open, and receive identical feedback upon stepping into a blocked tile. Both plan on a four-neighbor grid and can revise a mistaken opening after a collision. Each trip starts independently. The clean shortest path has 48 steps. **Success requires arrival within 60 actions, including at most three collisions.**

* The full player sees all 4,096 displayed cells. The partial player observes 1,024 uniformly sampled cells and fits a coordinate model that predicts passability. These inputs stay fixed across treatments. Neither model observes the intended clean map in a noisy condition.
* The full player's displayed map is also computed independently with integer votes. All identical-input replays agree. With identical information and the same action policy, equal scores are expected. This control checks the implementation.
* The alternatives learn eight categories, average five neighbors, leave unobserved cells open, or ignore the map entirely. Every policy receives the same movement feedback, including the last one.

Let the **gap** be the full score minus the partial score. The main comparison subtracts the clean gap from the gap after exactly 205 passability changes. This difference removes the measured lead that existed before introducing errors.

## Initial 96 worlds

There were 2,304 distinct trips and 69,120 policy outcomes. We average over trips within each world and use paired world intervals.

| Policy | Clean | Cosmetic | 20 gate changes | 205 gate changes | 205 redrawn 16 times |
|---|---:|---:|---:|---:|---:|
| Full | 100% | 100% | 100% | 99.61% | 100% |
| Partial binary network | 91.80% | 91.80% | 90.97% | 90.19% | 91.41% |
| Partial eight-class network | 91.41% | 90.15% | 91.75% | 89.24% | 91.54% |
| Five neighbors | 87.11% | 87.11% | 87.02% | 86.28% | 87.11% |
| Observed cells, others open | 68.62% | 68.62% | 68.84% | 69.36% | 68.62% |
| No map, all open | 61.33% | 61.33% | 61.33% | 61.33% | 61.33% |

The first comparison gave 8.20 points of initial lead and 9.42 after 205 gate changes, an increase of **1.22 percentage points**. Its paired 95% interval was **−0.91 to +3.30**. This sample alone leaves the direction uncertain. The partial network's accuracy on unseen passability fell from 97.39% to 90.42%, a much larger change than its route result.

The map-free player illustrates why budget assumptions matter. With unlimited travel and unlimited retries it reaches 100% in these connected missions. Treating every tile as open leaves no false closure, so the player can eventually discover a viable route. With the actual time and feedback limits the same policy reaches 61.33%. This control adds no evidence about human navigation.

[Per-world data](results/task_by_world.csv.gz) · [Initial comparisons](results/task_effects.csv) · [Full trip records](results/task_trials.csv.gz)

## Independent replication on 256 new worlds

The predeclared contrast was repeated on **6,144 new trips**. We first reproduced one world from the previous study, including all four relevant maps and all 96 trip outcomes. The replication then used new teacher seeds and the same action budget. The separate clustered condition uses the same number of changes and spatially smoothed ranking scores.

| Map shown | Full player | Partial binary model | Full lead | Change from clean |
|---|---:|---:|---:|---:|
| Clean | 6,144 / 6,144 · 100% | 5,692 / 6,144 · 92.64% | 7.36 points | Reference |
| 205 scattered changes | 6,127 / 6,144 · 99.72% | 5,501 / 6,144 · 89.53% | 10.19 points | **+2.83 points** |
| 205 clustered changes | 5,626 / 6,144 · 91.57% | 5,230 / 6,144 · 85.12% | 6.45 points | −0.91 points |

With scattered changes the full player lost 17 completions. The partial model lost 191. Their difference is 174 trips, or **2.83 percentage points** with a paired 95% interval of **+1.77 to +3.92**. The difference was positive in 131 worlds, zero in 66 and negative in 59. The two identically specified samples together give **+2.39 points** across 352 worlds, with a paired interval of +1.43 to +3.37.

![Change in the full player's lead in the first study, replication, combined sample and clustered condition](task.png)

Clustering changed both the utility cost and how well the partial model could predict an erroneous display. Of the altered, previously unobserved cells, the binary model reproduced the wrong passability value on 9.62% with scattered changes and **86.10%** with clustered ones, averaging within each world. This is a binary, full-grid task. The earlier [eight-category quadrant experiment](SPATIAL.md) used different observations and labels.

The full player's 91.57% with clusters fell below the illustrative 95% reference. In 7.52% of all trips the intersection had no usable path, and in another 0.91% the time limit was exceeded after applying the collision criterion. The estimated change in the full player's lead was −0.91 points with interval −1.84 to 0.00. The lower absolute observer score here comes with a substantial player cost.

[Protocol](CONFIRM_PLAN.md) · [Means](results/confirm_summary.csv) · [World-level contrasts](results/confirm_effects.csv) · [All 36,864 outcomes](results/confirm_trials.csv.gz)

## A policy decision reverses the sign

Suppose we keep the same 60-action allowance but change what happens when the player reaches a displayed opening that is actually closed. The table uses the same replication worlds and policies throughout. A positive value means the gap grew after adding the scattered errors.

| Collisions allowed | Full player after changes | Partial model after changes | Change in lead |
|---:|---:|---:|---:|
| 0 | 93.00% | 70.80% | **−7.18 points** |
| 1 | 99.14% | 79.83% | +0.37 points |
| 2 | 99.72% | 86.10% | +1.89 points |
| 3 | 99.72% | 89.53% | **+2.83 points** |
| 5 | 99.72% | 93.31% | +3.43 points |

With no collisions allowed, clean scores were 100% and 70.62%. Scattered changes cost the full player nearly seven points and barely changed the partial score. With three collisions allowed, the full player typically recovered. A trip cannot absorb a single extra move under the tightest 48-action limit. The outcome in that column is therefore the same across collision budgets.

![Two budget sensitivity grids on the same worlds with scattered and clustered changes](budgets.png)

This is an exploratory sensitivity check. The policies were fixed and did not optimize for each budget. The 30 cells per condition are correlated re-scorings of the same trips. [Plan](BUDGET_PLAN.md) · [All 90 comparisons including the initial sample](results/budget_sensitivity.csv)

## How much depends on the predictor and shortest-path ties?

We rotated and reflected each grid and trip together eight ways. This preserves movement rules, obstacles and reachability. The solver still tries directions in its original order, so equally short routes can be resolved differently. We also reran the five-neighbor policy from the initial study without selecting a new neighborhood size.

| Partial predictor · 256 worlds | Clean completion | Scattered completion | Change in full lead | Paired 95% interval |
|---|---:|---:|---:|---:|
| Binary network, original order | 92.64% | 89.53% | +2.83 points | +1.77 to +3.92 |
| Binary network, eight-order mean | 93.21% | 90.30% | +2.63 points | +1.76 to +3.48 |
| Five neighbors, original order | 86.96% | 86.34% | +0.34 points | −0.44 to +1.09 |
| Five neighbors, eight-order mean | 88.12% | 87.73% | +0.11 points | −0.58 to +0.76 |

The change for the binary network ranged from +2.46 to +2.88 points across the eight orders. For the neighbor method it ranged from −0.15 to +0.44 points. The neighbor method had lower absolute completion but was much less affected by the extra errors. That distinction matters when interpreting an incremental effect as a property of a system.

All identity replays matched the stored trip outcomes, and the alternative orientations preserved intersection availability. The same observations and trips were reused. These are model and tie-order checks on the original samples.

[Policy plan](POLICY_PLAN.md) · [Contrasts](results/orientation_effects.csv) · [All orders](results/orientation_means.csv)

## Independent check

A second path implementation using only the Python standard library replayed **46,080** stored full and binary outcomes. The two distances, collision count and movement count matched in every case. The replay checks the navigation procedure on the saved maps. Training reproduction is checked separately on selected worlds. [Replay code](audit_trips.py) · [Run instructions](REPRODUCE.md)

## What to take away

A small gain in the full player's lead is measurable in this particular configuration. It depends on unequal input coverage, error geometry, the observer's learning rule and what a failed movement costs. This study establishes neither practical DRM nor a lower bound on the cost of imitating an entire system. It does indicate what a serious comparison has to hold fixed.
