# Finite training check, locked before running it

19 December 2026, 14:59 Istanbul. The [delayed-pair construction](delayed.py) and exact curves already informed the design. This is a controlled synthetic prediction test. All parameter choices below are fixed before fitting the models.

## Question

The two processes have identical public observations and matching short joint blocks. If the decision maker has some independent labeled examples of longer blocks, can a fitted predictor actually exploit the difference? How much depends on knowing what form of dependence to expect?

* Primary case: binary, reporting error and turnover both .05, lag 24. Supporting cases use the same two probabilities with lag 8, and lag 24 with .05 error and .01 turnover.
* There are two laws in each case. Both have the same reports, marginal fidelity and exogenous transition probabilities. In one a refresh draws its error independently of the report past. In the other it depends on one past report change. Pair the change histories and random coins between the two laws.
* Both windows end on the current report. The short one has \(L+1\) reports. The long one has \(L+17\) reports. A model uses only the window during evaluation, with no previous trials or labeled feedback. Forecast whether the final label differs from the final report. Because the process is invariant under flipping both signs, the successive change indicators and a final sign conversion are sufficient. Never supply the true previous state, refresh flags, lag features, future observations or sequence ID as training inputs.
* Train on 128, 1,024, 8,192 and 65,536 independent labeled windows from each condition. Use nested sizes within each of 16 training seeds. Test on 65,536 new independent windows per seed and condition. Use independent pseudorandom streams for train and test. Generate labels from a refresh process in training and by conditioning on the most recent refresh in the test. Cross-check test averages against the known conditional probabilities and the exact finite-window gain.

## Predictors and information

1. Repeat the current report. Estimate its score analytically. A positive gain means the state was easier to infer.
2. Memorize a majority error flag separately per exact change history. Use the current report on ties and unseen inputs.
3. Logistic regression with the default unit inverse penalty and up to 200 L-BFGS iterations. A decision tree with maximum depth 5 and minimum 16 examples per leaf.
4. A one-hidden-layer network with 32 ReLU units, Adam, learning rate .005, batch size at most 256, 30 epochs, no early stopping. Treat the training limit as a fixed budget. Use a constant class when the training labels are all identical.
5. A model-aware estimator given the correct error and transition rates, with a half prior on independent errors and the remaining mass spread uniformly over all positive candidate lags below the number of visible changes. Integrate over these alternatives using only the labeled training rows. It has privileged model assumptions. Keep it separate from general-purpose learners.
6. The Bayes reference knows the law and the lag. A further control repeats each model's comparison on the independent law. For the next-report task the analytic optimum is identical in both laws.

## Reporting

Use mean **conditional** gain relative to repeating the current report as primary, in percentage points. Given an observable window with mismatch probability \(p\), an override has expected gain \(2p-1\). Use sampled labels as a separate check. Report the number of training seeds, paired gains and a 95% percentile bootstrap interval of the mean over seeds using 10,000 resamples. The intervals describe this finite experiment, with no population inference about real users. Preserve negative results. Do not select seeds, architectures, training sizes or windows using test outcomes. Store a row per fitted condition, including predicted override frequency, and all random seeds needed to reproduce the experiment.
