# What can a model know about a hidden patch?

[Overview](../../README.md) · [Previous study](../transfer/README.md) · [Open question](../NEXT.md)

Imagine two observed patches, A and B, and a hidden patch D. Each has 16 cells. In A and B, each cell independently receives a hill or hollow with equal probability. D follows a known rule. Matching signs produce a hollow, and different signs produce a hill.

![Sixteen observations give zero bits when the two patches cover separate halves, or eight bits when they cover matching halves.](../../figures/overlap.png)

## Counting the possibilities

There are 65,536 possible sign patterns in D. Seeing A alone leaves every one equally likely because B is independent. With *k* matching positions observed in both patches, exactly 2^(16−k) possibilities remain. Every matched pair resolves one bit.

This is a terrain illustration of the [standard XOR example of information synergy](https://pmc.ncbi.nlm.nih.gov/articles/PMC11353286/). We imposed the rule. We did not discover it in natural landscapes. The [eight-cell check](results/xor.csv) enumerates all 65,536 input pairs for that smaller case.

## Does the missing information matter to the task?

The predictor knows the base height and moisture. Each sign adds or subtracts a smooth bump with shape sin²(πu) sin²(πv) in local cell coordinates. Its value and slope vanish at cell edges. Heights are clipped to [0, 1]. An unknown cell keeps its base height. The height and moisture thresholds determine one of four terrain classes.

We count a pass when **both** height R² ≥ 0.90 and class accuracy ≥ 95% on D. The table reports successful maps. Every row uses the same worlds within each study.

| Peak change | 256 maps, 0 bits | 8 bits | 16 bits | 512 maps, 0 bits | 8 bits | 16 bits |
|---|---:|---:|---:|---:|---:|---:|
| 1% | 256 | 256 | 256 | 512 | 512 | 512 |
| 2.5% | 212 | 244 | 256 | 469 | 505 | 512 |
| **5%** | **60** | **166** | **256** | **241** | **428** | **512** |
| 10% | 2 | 28 | 256 | 11 | 128 | 512 |
| 20% | 0 | 0 | 256 | 0 | 0 | 512 |

- [Initial study](study.py) used 256 transformed maps, direct signs and 2,000 test points per map. The main setting was 5%. [All measurements](results/maps.csv)
- [Independent check](check.py) used 512 other base terrains, quantized height readings at cell centers and a 64 × 64 evaluation grid. The code checks that the two possible elevations remain distinguishable after rounding. [All measurements](results/confirmation.csv)
- The zero-bit conditions observe A alone or disjoint halves of A and B. The eight-bit condition observes matching halves. All three use 16 observations. The fully informed control uses 32. Eight-bit sensor precision and eight bits of information about D describe different things.

**Scope.** Zero bits means no additional information about the hidden *signs*, conditional on the public base and sampling locations. The predictor already knows much of the terrain. Its pass rate is specific to this decision rule. We did not calculate the best possible pass rate across all estimators.

## Continuous cross-check

In a separate Gaussian model, two 16-dimensional standard normal vectors have cross-covariance ρI. Observations are X = Fa + noise, using 100 fixed locations, sine features and independent Gaussian noise with standard deviation 0.5. The posterior covariance for the hidden vector is C = (1−ρ²)I + ρ²(I + 4FᵀF)⁻¹.

| Coupling ρ | Mutual information in bits | Theoretical MSE | Simulated MSE |
|---:|---:|---:|---:|
| 0 | 0 | 1.0000 | 1.0005 |
| 0.5 | 3.28 | 0.7527 | 0.7531 |
| 0.9 | 18.65 | 0.1988 | 0.1989 |
| 1 | 52.93 | 0.0109 | 0.0109 |

Information is −log₂(det C)/2. Mean squared error per coefficient is tr(C)/16. The [100,000-draw check](results/gaussian.csv) uses continuous coefficients, so the 16-bit limit of the sign experiment does not apply.
