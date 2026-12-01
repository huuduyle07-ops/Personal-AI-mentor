# FC.2 model card

## Intended use

Offline research on the probability of correct recall within a Duolingo lesson or practice session for a previously seen vocabulary item. The benchmark evaluates whether sequence order offers enough additional predictive value over engineered summaries to warrant recurrent inference. See the [measured report](REPORT.md) for the selected candidate and deployment decision.

## Inputs and output

A model returns a recall probability in `[0, 1]` from prior correct and incorrect exposures, elapsed time at prediction, and up to 12 observed historical sessions where supported. A history contains observed fractions, intervals, and prior session attempt counts. Recurrent parameters are shared across learners and items. The ordinary recurrent head learns a weight on log elapsed time; GRU–HLR outputs a positive bounded half-life and starts at probability one at time zero.

## Data and evaluation

Models learn from anonymized 2013 Duolingo traces for six course languages. Sessions may aggregate multiple exercises. Learner-disjoint evaluation, matched eligibility, order ablations, calibration, fixed-history time sweeps and whole-learner bootstrap intervals follow the [frozen protocol](PROTOCOL.md). Dataset provenance and CC BY-NC 4.0 terms are in the [audit](DATASET_AUDIT.md).

## Limitations

The earliest observed session is generally left-censored. Zero-history measurements apply to students with prior exposures recorded as totals. They do not establish performance for brand-new words. Duolingo schedules and repeats items, so the check on predicted decay is a model behavior test. It does not identify causal decay. The 30-day curve grid includes elapsed times outside the span of the observed sequences. Group-wise scores do not establish fairness across demographics, course stages, language pairs or quiz formats. The bot’s Korean recall workflow has no directly comparable evaluation in this dataset.

## Release

FC.2 publishes code, protocol, and aggregate results for noncommercial research. Candidate weights and raw cohort files are local artifacts. The historical logistic JSON remains the production recall model.
