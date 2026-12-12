# Equal information, different decisions

**Research checkpoint · 12 December 2026 · Six phases complete · Exploratory**

Can two observation systems reveal the same amount about a target and still yield different best possible decisions? **Yes.** With the same one bit of mutual information and the same error rate on every bit, the best single guess succeeds 25% of the time in A and 50% in B. Allow four candidates and A wins, 100% to 87.5%.

![Two error patterns with the same marginal bit error but opposite rankings for one and four guesses](choices.png)

These are exact probabilities for a constructed example. The dots are probability masses, not a sample of eight subjects. A pass measures the observer's success. No license, game, or commercial protection system was tested.

[Interactive Turkish example](demo-tr.html) · [Plan](PLAN.md) · [Checks](verify.py) · [Reproduction](#reproduction) · [Measurements](results)

## 1. What the literature already establishes

- [Feder and Merhav, Relations Between Entropy and Error Probability](https://www.eng.tau.ac.il/~meir/articles/16%20Relations%20Between%20Entropy%20and%20Error%20Probability.pdf) give bounds connecting conditional entropy and minimum classification error. Entropy alone need not determine the error.
- [Blackwell’s informativeness theorem](https://henriquedeoliveira.com/wp-content/uploads/2020/12/blackwells-informativeness-theorem-using-diagrams.pdf) compares experiments across decision problems. [Coarse-graining and the Blackwell order](https://arxiv.org/abs/1701.07602) distinguishes that order from comparisons based on mutual information. Our two rankings rule out either channel dominating the other for all decisions.
- [Value of information](https://web.stanford.edu/~jdlevin/Papers/VOI.pdf) connects evidence to the choices it improves. [Rate distortion](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/aaa8d18ddecde45f97134d3f3dcee4a3_MIT6_441S16_chapter_24.pdf) optimizes under a specified distortion measure. [Information bottleneck](https://arxiv.org/abs/physics/0004057) asks how to retain relevant information under compression. Here we evaluate two fixed channels under multiple losses.
- [Analysis of Boolean Functions](https://www.cs.cmu.edu/~odonnell/papers/Analysis-of-Boolean-Functions-by-Ryan-ODonnell.pdf) motivates the influence control. Two circuits may agree on individual input sensitivities while their output errors occur together in different ways.

This was a targeted literature review. The general separation is known. We make no priority claim for the example.

## 2. Exact calculation on 65,536 states

The first three of 16 independent fair bits form a uniform symbol Y from 0 to 7. The remaining 13 bits are split cyclically into groups of 5, 4 and 4. Taking parity within each group produces three independent fair bits u, v and w. Each system reports X = Y XOR E, where E is a three-bit error pattern.

Both circuits use the same triangle of input pairs and three two-input pattern detectors. A detector outputs 1 when its inputs match the specified pair. The detectors differ only in which pair values they match.

| System | (u,v) | (v,w) | (w,u) | Possible error patterns and probabilities |
|---|---|---|---|---|
| A | 11 | 01 | 00 | 000, 001, 010, 100 each with probability 1/4 |
| B | 11 | 11 | 11 | 000 with probability 1/2, each single flip and 111 with probability 1/8 |

A never flips two bits together. In B, errors can occur together. In either case the expected number of flipped bits is 0.75. The observation is uniform. Both noise distributions have entropy 2 bits. Because Y is uniform and independent of E, the posterior on Y is just a relabeling of E. Thus H(Y | X) = 2 and I(X;Y) = 3 − 2 = 1 bit.

For an observation x, the best single guess picks the most probable target. With four guesses it picks the four most probable. For bitwise loss the optimal choice is made separately at each position.

| Best possible score | A | B |
|---|---:|---:|
| Exact symbol, no observation | 12.5% | 12.5% |
| Exact symbol, one observation | 25% | 50% |
| Correctness per bit | 75% | 75% |
| True answer in four candidates | 100% | 87.5% |
| Exact symbol with the error mask supplied | 100% | 100% |

The single-guess value of the observation over guessing blindly is 12.5 percentage points in A and 37.5 in B. The difference survives an optimal observer. [Exact counts](results/states.csv)

## 3. What actually changed?

The detectors have the same fan-in, same input pairs and same individual Boolean influences. Resource matching here means an equal number of pattern detectors or equal lookup table shapes. We did not measure physical gate cost. The conditional law of the output changed. Purely renaming bits or implementing the same joint law differently cannot change Bayes risk.

- **Negative control.** All 216 ordered linear designs use three pairwise XORs drawn with replacement from the six edges on four random bits. At fixed binary rank r, the noise is uniform on a subspace. Exact success always equals 2⁻ʳ. No within-rank effect appeared. [Linear results](results/linear.csv)
- **All detector settings.** Of 64 settings, 40 gave exactly one bit. Eight of those gave 25% accuracy and 32 gave 50%. [Settings](results/orientations.csv)
- **All eight-event histograms.** Among 6,435 possible integer count vectors, exactly five had noise entropy 2 and 25% flips on each bit. One gave 25% success and four gave 50%. This exhausts that discrete family only. [Histograms](results/matched.csv)
- **Stronger, post hoc control.** We searched a separate family with 16 equal events. In mask order 000 through 111 the counts are C = (3,2,3,0,2,2,2,2) and D = (4,1,2,1,1,3,3,1). Adding one to each even-parity cell and subtracting one from each odd cell preserves all one-bit and two-bit marginals. The two products of count-to-its-own-power are identical, proving equal entropy. Both reveal about 0.21936 bits. The best single guess still differs, 18.75% versus 25%. This pair has different parameters from A/B. [Verification](higher.py) · [Results](results/pairwise.csv)

## 4. Does the gap survive repeated observation?

![Bayes accuracy versus observations under frozen noise, fresh noise and a changing target](time.png)

| Six observations | A | B |
|---|---:|---:|
| Fixed target, same error reused | 25.00% | 50.00% |
| Fixed target, independent errors | 95.39% | 97.45% |
| Changing target, independent errors | 62.42% | 65.41% |

In the last condition the target stays unchanged with probability 0.75, otherwise it is redrawn uniformly and may repeat. The observer predicts the current symbol using all readings. We enumerated observation histories, then checked them independently using integer probability weights. Only the first reading is constrained to equal information. At six fresh readings the information values are about 2.907 and 2.925 bits. [All 36 conditions](results/dynamics.csv)

## 5. Can a trained model approach the optimum?

A two-layer MLP with 32 units per hidden layer trained for 40 epochs on 8,192 examples per fit. Each of five seeds was shared across systems. The score integrates over the full distribution of observation histories and labels, including possible histories absent from the training sample. This is finite-distribution estimation, not a test of generalization to new domains.

| Fixed target | Bayes | MLP mean | Frequency table mean |
|---|---:|---:|---:|
| A, one reading | 25.00% | 25.00% | 25.00% |
| B, one reading | 50.00% | 50.00% | 50.00% |
| A, three fresh readings | 67.19% | 67.19% | 67.19% |
| B, three fresh readings | 81.05% | 80.81% | 81.02% |

All five clean controls reached 100%. Independent noise gave 12.5%. A simple frequency table matched or slightly exceeded the neural mean. [All 30 fits](results/neural.csv)

## 6. Application tests

### Sending a digit prediction

We trained on digits 0–7 from [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical%2Brecognit), using the official split (3,061 training and 1,443 test examples after filtering). We encoded the predicted digit in three bits, applied synthetic noise and read the received symbol directly. Averaging over every mask gave SVM accuracy of 99.38% clean, 24.90% under A and 49.71% under B. We also evaluated all 40,320 assignments of digits to codes. The ranges do not overlap. This test applies the channel to real predictions, and much of the result follows mechanically from the channel. [Code assignment check](results/transmit.csv)

### Removing image regions

On all ten digits (3,823 training and 1,797 test images), the same three mask bits now select missing image regions. We trained a separate classifier for each visible subset. Each pixel disappears 25% of the time under either law. For three vertical bands, the SVM scored 96.15% under A and 86.07% under B. B erases the entire image one time in eight. We use the training majority label on blank images. That event accounts for much of the reversal. With the three other matched laws that never erase all regions, A still led by 1.28 to 4.13 percentage points across 24 model, layout and law combinations. [All layouts](results/images.csv) · [Masks](results/masks.csv) · [Other matched laws](results/all_laws.csv)

![Optdigits accuracy with 32 visible pixels, using top or bottom, left or right, opposite corners and a checkerboard](pixels.png)

The **post hoc fixed-area control** gives each image exactly 32 visible pixels. Every pixel is equally likely to be shown. We averaged both complementary masks for each image. The top/bottom split versus checkerboard improved from 89.59% to 96.02% for an SVM and from 85.48% to 94.94% for 3-nearest neighbors. We tried six layouts, so these are descriptive comparisons. [Full results](results/fixed_pixels.csv) · [Class breakdown](results/fixed_classes.csv)

### Independent pen trajectories

[UCI PenDigits](https://archive.ics.uci.edu/dataset/81/pen%2Bbased%2Brecognition%2Bof%2Bhandwritten%2Bdigits) provides eight spatially resampled pen positions per example. We trained on 7,494 traces and evaluated on 3,498 from different writers. Keeping the first or last four positions gave 89.77% accuracy with the SVM. Alternating positions gave 92.71%. The 3-nearest-neighbor scores were 87.88% and 92.87%. Both complementary halves received equal weight.

Alternation was better in 11 of 14 file metadata groups for SVM and 12 of 14 for nearest neighbors. The best observed nearest-neighbor split among all 35 complementary pairs was 0346 versus 1257, at 93.84%. That is a test-set description, not a validated selection rule. [All splits](results/pen.csv) · [Groups](results/pen_groups.csv)

**Boundary of the evidence.** The image and pen comparisons hold the number of observations fixed. They do not establish equal mutual information about the digit or globally optimal performance. Real measurements illustrate why placement matters. The exact proof belongs to the synthetic experiment.

## Decision

The narrow claim survives. Equal Shannon information, equal marginal error and even matched pairwise error statistics can coexist with different optimal whole-symbol scores. The stronger claim that graph wiring alone dictates risk failed in the linear control. The December terrain studies and these results give no basis to claim practical DRM protection. We close the six-phase study here. A future project should specify the downstream loss and observation process before designing a sensor policy.

## Reproduction

Python 3.12.3 on CPU. Run from this directory. Use a fresh copy to preserve the archived CSVs. The commands regenerate measurements and overwrite the corresponding files. The verifier alone reads the stored results.

```bash
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python verify.py
python exact.py
python higher.py
python neural.py
python application.py /path/to/digits.zip
python controls.py /path/to/digits.zip
python pen.py /path/to/pendigits.zip
python verify.py
python plots.py
```

The two UCI archives are external inputs. Download [Optdigits ZIP](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip) and [PenDigits ZIP](https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip). The loaders verify SHA-256. Pen metadata requires gzip with .Z support. Optdigits was collected by E. Alpaydin and C. Kaynak. PenDigits was collected by F. Alimoglu and E. Alpaydin. Both datasets are credited to the UCI Machine Learning Repository. The archive contains derived scores only.

The [local plan](PLAN.md) predates the first runs. Subsequent additions include the C/D search, fixed-area masks and PenDigits. This was an exploratory study. Two DeepSeek V4.1 Flash Max sessions via Mistral Vibe reviewed the mathematical setup and application controls. No model output served as a measurement.
