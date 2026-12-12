# When the display's mistakes are predictable

[Main report](README.md) · [Global match protocol](SPATIAL_PLAN.md) · [Local match protocol](LOCAL_MATCH_PLAN.md)

The label that appears on screen may differ from the teacher's label. At a new location we can score **one prediction against both**. On an unchanged tile the two scores are identical. A difference can arise only at an altered tile. This makes it possible to measure whether a predictor learned the pattern of display errors.

## First experiment · Equal counts over the whole map

We trained 128 fresh neural terrains. A predictor saw displayed labels on 256 cells in a quadrant. We scored the remaining 768. To change spatial structure while keeping label-change counts fixed, we ranked two random fields before and after Gaussian smoothing. One field picked locations and the other assigned error types. The quality condition altered exactly 205 of 4,096 tiles, with nonzero masks nearly equally frequent. The test used realized persistent displays and the correct one-tile expectation for independent redraws.

| Stable display, standard network | Underlying accuracy | Display accuracy | Display minus underlying |
|---|---:|---:|---:|
| Scattered errors | 84.52% | 80.33% | −4.19 points |
| Smoothing width 2 | 85.84% | 85.95% | +0.11 points |
| Smoothing width 6 | 86.04% | 88.31% | +2.26 points |

The change in the gap was **+6.45 percentage points**, with a world-level 95% interval of +5.96 to +6.94. All 128 paired changes were positive. The display score rose by 7.98 points, while the underlying score also rose by 1.52 points. The relationship between the two scores is the relevant outcome here.

Across the measured subregion, the width-6 treatment happened to have around 0.6 points more altered tiles than the scattered treatment. A whole-map control does not fix the actual input and test error counts. That prompted a second experiment.

[All conditions](results/spatial_summary.csv) · [World comparisons](results/spatial_effects.csv) · [Compressed records](results/spatial.csv.gz)

## Independent experiment · Match both samples separately

A new set of **128 worlds** used exactly 13 changed cells among the 256 inputs and 38 among the 768 held-out positions. The remaining 154 changes were outside the quadrant. Within each partition the counts of the seven error masks were equal across the four main conditions. We varied where the changes were located and how their types were ordered separately. The matching procedure uses the known study partition, so it is an experimental control.

For a held-out location, suppose Y is the underlying label, D is displayed and P is predicted. Then

$$
\Pr(P=D)-\Pr(P=Y) = \Pr(D\ne Y)\Big[\Pr(P=D\mid D\ne Y)-\Pr(P=Y\mid D\ne Y)\Big].
$$

Every stored record satisfies this identity. In the standard network, among **only the 38 changed cells per world**, the share that matched the erroneous display rose from **2.16%** to **27.63%** when both location and type acquired structure. With one consistent gate flip it reached **74.55%**. The latter is a separate treatment with a different error type distribution.

![Outcomes on the 38 modified cells for the standard coordinate model](spatial.png)

| Location and type | Underlying accuracy on all 768 | Display accuracy on all 768 | Gap |
|---|---:|---:|---:|
| Scattered, random | 84.60% | 80.51% | −4.09 points |
| Scattered, spatially ordered | 84.60% | 80.58% | −4.02 points |
| Clustered, random | 86.14% | 85.92% | −0.22 points |
| Clustered, spatially ordered | 86.20% | 86.72% | +0.52 points |
| Scattered, single gate flip | 84.76% | 80.82% | −3.95 points |
| Clustered, single gate flip | 86.56% | 89.46% | +2.90 points |

The main paired change was **+4.61 points** with a 95% interval from +4.42 to +4.80. The effect decreased after local matching, in a new sample that also changed how ranks were assigned. We cannot attribute all of that decrease to matching. Location structure alone contributed +3.88 points, mask ordering alone +0.07 and the interaction +0.66. These are changes relative to the scattered, randomly assigned condition.

The lower-frequency neural model and five-neighbor control also showed positive changes of +4.92 and +3.39 points. The stronger claim of a sign reversal did not hold for the neighbor model. Its final gap remained −0.90 points. Learning where errors happen can still leave uncertainty about which wrong answer will appear.

[Means](results/local_summary.csv) · [Effects](results/local_effects.csv) · [Predictions](results/local_predictions.csv.gz) · [Two targets](results/local_targets.csv.gz)
