# Six phases · decision experiment

Local plan, 12 December 2026. Exploratory study. The constructed pair was chosen analytically before running the comparisons. No claim of public preregistration or novelty.

1. Separate optimal task loss from entropy using Feder and Merhav, Blackwell and Boolean influence. Fixed joint distributions imply identical Bayes risk.
2. Enumerate all 65,536 fair 16-bit states. Use a 3-bit target, three parity summaries of the other 13 bits, a fixed 8×3 lookup and XOR. Compare noise counts A=(2,2,2,0,2,0,0,0), B=(4,1,1,0,1,0,0,1). Exact symbol accuracy is primary. Also measure information, per-bit errors, Hamming loss, best list of four, and full observation. Reject unequal single-read budgets, bit errors or information.
3. Check linear graphs with equal rank and resources, relabeling and exhaustive integer noise laws with eight equally probable masks, 25% marginal bit error and two bits of noise entropy. Separate correlations of errors from internal wiring.
4. Static hidden state, 1..6 repeated views, frozen vs fresh noise. Also compare a changing state with a known symmetric transition (75% stay, 25% uniform reset). Exact filtering over observation histories. Do not assume multi-step information is equal.
5. CPU MLP on observed binary sequences, lengths 1 and 3, static target and fresh noise. Five paired seeds, identical hidden sizes and training budgets. Test on the entire weighted observation distribution. Compare against Bayes and a frequency baseline. Full state and no observation controls. Neural approximation is supporting evidence.
6. Official UCI Optdigits split. Application A transmits a clean classifier prediction for digits 0..7 over each synthetic channel. Average exactly over noise. Application B drops three real image regions according to the same mask laws, all ten digits, refitting separate classifiers per retained subset on training data only. Compare contiguous and interleaved regions, equal expected erased pixels. Inspect per-mask results and a nearest-neighbor control. Report model-specific performance, no equal target-information claim on images. No tuning on test.

Stop after phase 6. Preserve negative outcomes and separate exact, simulated and measured claims.
