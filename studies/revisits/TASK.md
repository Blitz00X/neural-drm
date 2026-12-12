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
