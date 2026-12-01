# FC.2 evaluation protocol

Can chronological review history improve a word-specific recall estimate beyond pre-review counts and engineered historical summaries at a practical CPU cost? The feasibility criteria in [audit_config.json](audit_config.json) were set before measuring sequence coverage. The [model and scoring configuration](protocol.json) was set before preparing model targets and training. The runner checks the dataset manifest and deployment artifact hash. Selection binds each checkpoint and the manifest before any test predictions are scored.

## Cohorts and feature availability

Use the audited first million rows for development. Keep the FC.1 learner-disjoint train and validation assignments, then use a seeded hash to sample each cohort before examining outcomes. Use rows 1,000,001–2,000,000 only for test, with IDs absent from **all** first-million rows. Preserve every in-slice row of selected learners. If acquisition fails or coverage is inadequate, the registered historical test fallback yields diagnostic estimates. Learner freshness refers to FC.1 and the present run. The source extract remains an older, geographically and linguistically specific sample.

Group by learner, learning language and lexeme ID. Sort by second-resolution timestamp, discard ties, and break observed histories if gap or count increments disagree. A target must be a prior-exposed session with positive recorded elapsed time and a valid label. Every model receives the same eligible targets. The most recent 12 verified prior sessions make up the observed history. Length zero uses prior counts and elapsed time where available. New words with no exposure are outside the source support.

Use prior counts and elapsed time for both logistic architectures, and add history presence, capped count, latest and mean correctness fraction, most recent historical gap, observed frequency, and perfect/imperfect streaks to the history-enhanced baseline. Recurrent features per prior event are the previous fraction, log-transformed prior gap, and log-transformed previous attempt count. Compute every feature before the target outcome. Train means and standard deviations are also applied to validation and test. Fold membership, item identifiers, and learner identifiers are excluded from predictors.

## Models and selection

Treat the exported logistic artifact as a fixed deployment reference. Refit the same four-coefficient logistic form and the enhanced baseline with matched eligibility. Compare logit heads with a learned shared coefficient multiplying `log1p(days)`, one-layer vanilla RNN, GRU and LSTM with eight units, standard log-linear HLR, and GRU with a half-life head. The recurrent initial state uses the same pre-review exposure counts; the LSTM cell state starts at zero. The recurrent prediction heads use the final valid hidden state or the initialized state when observed history is empty.

For the half-life link, bound `log2(half_life_days)` to `[-12, 16]`, exponentiate base two, and predict `2^(-days / half_life_days)`. The zero-day probability is one. An alternative initial-recall parameter is outside this experiment. Classic HLR is fitted directly for session log loss under the same scoring objective. Both recurrent heads are evaluated on the fixed gap grid with each history held constant.

Train on CPU with seeded AdamW, a fixed eight-unit architecture, up to eight epochs, and early stopping after two epochs without a lower validation BCE. Pick the recurrent family with the lowest overall validation BCE. Then train two matched controls for that family from the same initialization protocol. Shuffle the valid history events within each example with independent fixed seeds per split. Keep the target interval, prior counts, learner and mask. Last-event-only retains the most recent observed event. Report the paired control comparisons for original histories of length two or greater. All candidate rows are reported after one test opening. They do not override the validation selection.

## Scoring and acceptance

Use equal weight per session with fractional Bernoulli log loss and a probability clip of `1e-6`. Report MAE, MSE against the session fraction and separate Brier score on one-attempt rows. Define a forgotten session and predicted forgotten session at fractions/probabilities at or below 0.5. Report ROC-AUC, F1, ten fixed-width calibration bins, and ECE. Show per-learner macro BCE and quantiles, history-length bins `0`, `1`, `2–3`, `4–7`, `8+`, and fixed gap bins. Score cold start as zero verified prior sessions. Resample whole learners for 1,000 paired 95% percentile intervals on mean session loss differences. The scorer tests include deliberately inverted, constant, and oracle predictions, and a deliberate target mutation to test feature leakage.

To pass, the validation-selected recurrent family must meet all of these test gates.

- Overall BCE improvement of at least **0.005** over the history-enhanced logistic refit with the paired 95% interval entirely positive.
- At least **0.002** BCE improvement over its shuffled control on the order-eligible subset with the paired interval entirely positive.
- At most **0.005** additional BCE against the history-enhanced logistic baseline for zero observed history.
- No increases greater than **1e-6** on adjacent fixed elapsed-time grid points with history held constant.
- Batch-one CPU p95 at most **2 ms**, serialized model artifact at most **128 KiB**, and increment in sampled process RSS at most **32 MiB**.

Batch-one latency excludes file I/O and review feature construction, with 50 warmup requests and 450 timed requests on the same sampled targets. RSS describes whole-process memory and can reflect a warmed allocator, runtime, prepared tensors and weights. Training RSS is sampled once per epoch. These limits apply to measured offline inference in this environment. Any recurrent model would remain a research candidate pending deployment-specific evidence.
