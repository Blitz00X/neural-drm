# Can the same world stay predictable for a player and difficult for an observer?

**Neural DRM · Repeated observations · 12 December 2026**

[Interactive example in English and Turkish](demo.html) · [Measurements](results) · [Reproduction](REPRODUCE.md) · [Prior six phases](../decision/README.md) · [Two parked directions](../RESUME.md)

A player comes back to the same place. If the display repeats exactly, anyone who remembers the previous display can also predict it exactly. They might still be wrong about what the underlying model intended.

Two questions follow. **Which behavior are we trying to keep hard to predict? How much does a change to that behavior cost the player?** We tested both on synthetic labels, neural terrain and simulated trips. No commercial game, protection mechanism or human player was evaluated.

| Score | Who benefits from a higher score? | What counts as correct? |
|---|---|---|
| Fidelity | Player | The displayed label agrees with the intended one |
| Repeatability | Anyone remembering a previous visit | The next display matches the previous one |
| Hidden-label accuracy | Observer | The prediction agrees with the underlying model |
| Next-display accuracy | Observer | The prediction agrees with what will be shown next |
| Route completion | The policy being tested | It reaches the target under the actual rules and stated budget |

## 1. A limit that needs no neural network

Let $Y_t$ be the intended label at a location and $D_t$ the displayed label. The observer sees $D_t$, recognizes the location on its return and may choose any label. Write $A^*$ for the best possible accuracy using the available history. One valid prediction is simply $D_t$. Therefore

$$
A^*_{\mathrm{current}} \geq \Pr(D_t=Y_t), \qquad
A^*_{\mathrm{next}} \geq \Pr(D_{t+1}=D_t).
$$

If the intended label stays fixed and each display is at least 95% faithful, the two displays must agree at least 90% of the time. Disagreement requires at least one error. Adding the two error probabilities gives this bound without an independence assumption. If intended behavior changes with probability $u$, subtract at most another $u$ from the bound. When measured repeatability is 99%, the second inequality gives the stronger 99% floor directly.

The argument applies to the **same recognized state and scoring rule**. A new coordinate, missing context or a different target changes the question. Remembering a label does not reconstruct a whole program. More generally, if two parties have identical observations, feedback, actions and costs, the best possible expected score for either is at least the score of any policy available to the other. An information advantage requires a difference in what the parties can use.

### Even arbitrary error timing has a limit

Allow any joint law of display errors. Keep a fixed hidden label and require at least 95% fidelity on each visit. The best observer must average **at least 91.67%** when predicting displays two, three and four. This value is attainable. With eight labels and eight total visits the minimum mean over the seven return visits is **92.895%**. These are average probabilities under the distribution, so an individual visit can score lower.

![A four-visit distribution attaining the bound and finite optimization through eight visits](floor.png)

[Four-visit proof, finite optimization and long-run entropy bound](LIMITS.md) · [Numerical certificates](results/finite_limits.csv)

To try the controls offline, download [demo.html](demo.html) and open it in a browser. The language button switches between English and Turkish. It includes the first six visits of the example laws, the four-visit bound the paired maps below and the measured same-task budget grid.

## 2. A hidden label and a visible display can give opposite answers

Take eight equally likely labels. On each visit keep the previous error with probability $r$ and otherwise draw an independent error. The observer sees no refresh indicator. The following are exact optimal single-guess probabilities after six observations.

| Error law | Retention | Fidelity per visit | Underlying label | Next display |
|---|---:|---:|---:|---:|
| A | Fixed | 25% | 25% | 100% |
| A | Fresh | 25% | 95.386% | 25% |
| B | Fixed | 50% | 50% | 100% |
| B | Fresh | 50% | 97.448% | 48.897% |
| Q95 | Fixed | 95% | 95% | 100% |
| Q95 | 50% | 95% | 98.098% | 95.143% |
| Q95 | Fresh | 95% | 99.995% | 94.995% |

![Opposite effects of retention on underlying and displayed labels](repeat.png)

A and B come from [the previous finite example](../decision/README.md). Each reveals one bit on the first reading. These severe distortions are stress tests. Q95 keeps the intended label with probability 0.95 and spreads the rest uniformly over seven alternatives. In this case both predictions remain easy.

At a known session boundary an independent error with an unchanged target gives another measurement of that target. If the target itself is independently redrawn from the uniform prior, the best guess **before the first new reading** returns to 12.5%. Old evidence cannot predict that draw. [Exact probabilities](results/exact.csv) · [Session controls](results/sessions.csv) · [Integer check](verify_exact.py)

## 3. What carries over to unseen terrain?

We trained and froze a separate eight-category coordinate network on each of **64 synthetic worlds**. On a 64 × 64 grid these teachers averaged 98.82% agreement with the source terrain. The frozen teacher defines the score. A second network saw displayed labels at 256 of the 1,024 positions in one quadrant. No training observations came from the opposite quadrant.

| Display after 16 visits | Accuracy on unseen neighbors | 5-neighbor baseline | Accuracy in opposite quadrant |
|---|---:|---:|---:|
| Clean | 91.33% | 88.78% | 12.56% |
| Q95 fixed per tile | 84.70% | 88.29% | 12.52% |
| Q95 refreshed every four visits | 85.68% | 88.77% | 12.12% |
| Q95 refreshed every visit | 87.40% | 88.74% | 12.11% |

The neural model gained **2.69 percentage points** on neighboring cells after fresh versus fixed errors. The paired 95% interval across worlds was 2.11 to 3.30 points. The simpler neighbor average recovered much of this gap. The low distant scores already appear on clean terrain. They give no evidence of an effect caused by perturbation there.

Changing the entire teacher also changes the task. On the 768 neighboring cells, training with a previous independent world's clean labels gave 13.93%, compared with 13.42% from its majority class and 91.33% after refitting to current clean observations. [Protocol](TERRAIN_PLAN.md) · [Means](results/terrain_summary.csv) · [Contrasts](results/terrain_effects.csv) · [Changed worlds](results/changed_worlds.csv)

### What if the errors form a pattern?

Two independent groups of 128 maps varied the locations and types of errors. In the stricter experiment we fixed the number of errors separately in both observed and unobserved cells. Among the **altered, unvisited** cells, the network predicted the wrong displayed label in 2.16% of cases with scattered random changes and 27.63% with clustered, spatially ordered changes. A single consistent kind of change in clusters reached 74.55%.

[How to distinguish learning the terrain from learning its errors](SPATIAL.md)

## 4. What happens to the player?

On 64 further learned worlds, one bit determines whether a tile is open. The player plans a shortest path on the displayed map. The underlying world determines where movement succeeds. We changed exactly 205 of 4,096 labels, approximately 5%. For trips of 48 clean steps, a one-shot player completed 100% after purely cosmetic changes, 92.81% after random nonzero label changes, and 88.19% after flipping passability. The cosmetic case is a built-in control.

The breakdown matters. Of all trips under the passability change, 9.94% had an endpoint displayed as closed, 0.06% had no displayed route despite open endpoints and 1.81% ran into an obstacle. The full design included 737,280 simulated outcomes on 4,608 distinct missions across rates, lengths and conditions. The independent unit is a world.

We then kept each trip's endpoints open and moved any errors there to other tiles. In the follow-up the shortest-path tie order was fixed explicitly. Without endpoint correction this policy completed 83.68% on the same 5% trials, compared with 88.19% for the original solver. **Tie order matters for one attempt.** Within the new solver, correcting endpoints raised completion to 93.01%, a paired increase of 9.33 points. One allowed collision raised it to 99.22%. [First study](NAVIGATION_PLAN.md) · [Outcomes](results/nav_summary.csv) · [Replanning](ROUTE_CONTROL_PLAN.md) · [Feedback results](results/feedback_summary.csv)

### Why a detour changes the result

After a collision the player marks only that tile closed and tries again. It never attempts a tile still shown as closed. With unlimited retries this player succeeds exactly when a path exists through tiles that are **both actually open and shown open**. Each collision removes a distinct incorrect opening. Every successful step can be reversed on this undirected grid. Thus a path in the intersection stays reachable, and a finite number of replans suffices. A different player could question apparent closures.

![Completion vs passability errors on mazes with increasing numbers of additional links](dose.png)

In 64 new maze seeds, a spanning tree gave 8.88% completion at 5% gate changes, while fully connected room grids gave 99.92%. Extra links also added floor area. We therefore constructed a stricter comparison.

### Same area, same mission, same error counts

![Matched boards with 1,955 open tiles, 205 errors and 48-step routes yield 8.79% and 99.59% completion](routes.png)

A side room with one entrance supplies floor tiles for new links between columns. All layouts keep a single connected component with 1,955 open tiles. Every trip retains its start, goal and 48-step vertical route. For each paired draw we move error status with exchanged tiles. The numbers of falsely closed and falsely open cells match exactly. All changes on the original path stay identical. Repeating the study with the same physical error locations gives a similar result.

| Layout | First attempt | Up to 3 collisions | Unlimited retries | Required interior tiles, mean |
|---|---:|---:|---:|---:|
| Unique path | 8.79% | 8.79% | 8.79% | 47 |
| 10% of additional links | 18.24% | 28.14% | 29.21% | 16.04 |
| 40% of additional links | 54.88% | 80.56% | 81.38% | 2.56 |
| All links except endpoint rows | 66.71% | 81.05% | 81.06% | 4 |
| All links | 87.35% | 99.58% | 99.59% | 0 |

The matched full-minus-unique contrast was **90.80 points** with a paired 95% interval of 90.39 to 91.20. Keeping error locations fixed gave 90.75 points. The 64 seeds randomize errors and the order of opening links in one constructed family. This comparison establishes that accuracy and open area alone cannot determine route utility. It does not estimate a typical effect in a game. [Plan](MATCHED_MAP_PLAN.md) · [Means](results/matched_summary.csv) · [All paired contrasts](results/matched_effects.csv)

### An exact check for the single route

There are $N=4094$ possible error locations after protecting two endpoints. Draw $K$ different tiles uniformly. If $r$ particular interior tiles must be spared, the exact probability of missing them all is

$$
P_0(r)=\frac{\binom{N-r}{K}}{\binom{N}{K}}.
$$

For a clean shortest path of length $d$, let $m$ be the number of interior tiles common to every feasible route. Avoiding all interiors of one path is sufficient. Avoiding the mandatory tiles is necessary. With the replanning policy above,

$$
P_0(d-1) \leq P(\text{completion}) \leq P_0(m).
$$

On a unique 48-step path both sides equal **8.8174%** for 205 errors. For four mandatory tiles the ceiling is 81.4192%, close to the 81.06% observed with endpoint neighborhoods held fixed. With no mandatory tiles the upper bound can be loose because several errors together may cut every route.

To obtain at least 95% on a unique 48-step route under these assumptions, **four errors** give 95.485% and **five** give 94.388%. The calculation applies to random gate changes, reliable endpoints and the specified policy. Correlated errors, presentation-only changes, different legal moves and new feedback need their own model. [Integer calculation](bounds.py) · [Thresholds and bounds](results/route_bounds.csv)

## 5. Do the errors actually widen the player's lead?

The full player saw the whole displayed grid. A partial observer saw one quarter and trained a network to predict passability elsewhere. Both received the same 48-step trips, the same feedback and up to 60 actions with three collisions allowed.

On 256 new worlds, the full player led by 7.36 points on clean maps and by 10.19 with scattered errors. Subtracting the existing lead gives **+2.83 percentage points**. When the first collision ended the trip, the same calculation gave **−7.18 points**. A five-neighbor control showed a much smaller change of +0.34 points with the original budget. Neither change applies to every policy.

![Full-minus-partial changes with paired intervals in the study and its replication](task.png)

[Full comparison, decision budgets and limitations](TASK.md) · [Initial protocol](SAME_TASK_PLAN.md) · [Independent replication](CONFIRM_PLAN.md)

## Decision

The most defensible result is a limit on predictability when a state is revisited. The route experiments also show exactly why raw label accuracy cannot tell us the cost of a distortion. A small change in the score gap under unequal observation does not establish a general protection mechanism. **Keep the mathematical question. Do not advance fixed display errors as a practical DRM proposal on this evidence.**

## Context and limitations

[RAPPOR](https://research.google/pubs/rappor-randomized-aggregatable-privacy-preserving-ordinal-response/) is prior work on repeated randomized reporting. [Learning with corrupted labels](https://jmlr.org/papers/v18/16-315.html) and [Noise2Noise](https://proceedings.mlr.press/v80/lehtinen18a.html) provide related examples of what can be learned from noisy data under stated assumptions. This experiment provides no differential privacy guarantee.

[Two-terminal reliability](https://arxiv.org/abs/2006.09908) studies connection between endpoints. The cited model uses independent edges. Here a fixed number of tiles changes without replacement. [Replanning in unknown terrain](https://idm-lab.org/bib/abstracts/Koen05d.html) is also established. We use simple breadth-first replanning. We claim no new general theorem.

The [study plan](PLAN.md) and follow-up protocols describe the sequence of decisions. The first observation motivated later controls. All intervals are descriptive percentile bootstraps with 10,000 draws, paired where applicable. We preserve negative outcomes and make no multiplicity-adjusted significance claims.
