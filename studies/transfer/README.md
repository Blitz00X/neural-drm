# Does knowledge transfer between sessions?

[Overview](../../README.md) · [Earlier verdict](../../VERDICT_PRACTICAL.md) · [Next study](../information/README.md)

The current session samples a small square A. Two older sessions sample neighboring squares B and C. D is diagonally opposite A and is never used for training. Each patch covers 1/16 of the full map. The role of A rotates across physical positions.

## Revisiting the December 2 result

The [original protocol](../../PRACTICAL_IMPOSSIBILITY.md) listed 1,024 random Fourier features. The [actual configuration](source/config.json) used 768. Both the training and test samples came from A. Increasing the sample budget also changed the test coordinates and the rotated map.

We reproduced all six original within-patch scores at 100 samples per session. On three other patches per condition, the random Fourier model passed **0 of 18** tests. A model that knew the terrain generator passed **18 of 18**. These are six conditions measured in three regions each. [Replayed measurements](results/legacy.csv)

## Paired study · 48 transformations

The new comparison holds the target, coordinates, evaluation samples and model seed fixed within each pair. Each session provides 100 points, with 2,000 independent test points per region. The two current-only arms are identical and were computed once.

| Training evidence | Mean height RMSE in B and C | RMSE in D |
|---|---:|---:|
| Current observations only | 0.10374 | 0.10627 |
| Add previous observations of the same map | 0.00103 | 0.10420 |
| Add previous observations of different maps | 0.11885 | 0.10777 |

For this Matérn model, the mean paired difference between pooling changed and unchanged maps was 0.11782 in B/C (95% interval 0.10698 to 0.12849). In D it was 0.00356 (−0.00227 to 0.00942). A model can ignore stale data. The loss from blindly pooling it is avoidable. [Paired estimates](results/paired.csv) · [Validation-based selection](results/policy.csv)

The [geometry model](geometry.py) fits a rotation, scale and two translations to observed heights on the public terrain. It receives no session key or true transform. Using only 100 current samples, it passed on D in 48/48 trials, above the pilot stopping threshold of 43. Ten scattered full-precision points also sufficed in these trials. We stopped investigating this transformation as a protection mechanism. [Decision](results/decision.json) · [Fits](results/geometry_summary.csv)

## Exploratory checks after the decision

Success requires height R² ≥ 0.90 and four-class accuracy ≥ 95% in the same trial.

- **Precision.** On 96 fresh transformations, 100 eight-bit readings passed 96/96 times when scattered inside A and 67/96 along one narrow path. Shuffled heights passed 0/96. [Sensitivity](results/sensitivity_summary.csv)
- **Coverage.** A separate 96 transformations compared one path and three paths inside A. Three paths with 100 points total beat one path with 300 by 22.9 percentage points (95% paired bootstrap interval 13.5 to 32.3). The direction persisted across [16 exploratory threshold pairs](results/thresholds.csv).
- **Terrain.** Reusing those paths and poses on 96 distinct public terrains gave a 16.7-point advantage (7.3 to 26.0). This comparison shares poses with the coverage study. [Paired results](results/landscape_paired.csv)

Intervals resample whole worlds 10,000 times. These descriptive comparisons have no multiplicity adjustment. The paths are synthetic and do not model travel time. Results depend on access to the public terrain and exact coordinates.

## Reproduction

Run [the verification script](../verify.py) from the repository root. The six raw CSVs combine per-seed rows for [Matérn](results/raw_matern.csv), [Fourier](results/raw_rff.csv), [geometry](results/raw_geometry.csv), [sensitivity](results/raw_sensitivity.csv), [coverage](results/raw_coverage.csv) and [varied terrain](results/raw_landscapes.csv). Verification splits them in a temporary directory. The raw model field `use_history` records the validation decision. The policy table applies that decision to the predictions.

To train all models again, copy this directory to a scratch folder and run the following there. The scripts write under the local results directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiment.py
python analyze.py
python compare_legacy.py
python sensitivity.py
python summarize_sensitivity.py
python route_control.py
python robustness.py
python landscapes.py
```
