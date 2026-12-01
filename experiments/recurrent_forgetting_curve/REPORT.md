# FC.2 results — retain the deployed logistic model

The validation-selected GRU improved session log loss over history-enhanced logistic regression by **0.00008** on held-out learners. The paired 95% interval was **−0.00051 to +0.00066**, and the predeclared minimum gain was **0.005**. The chronology comparison also fell short of its threshold. Keep the current logistic recall model for the vocabulary quiz.

## Study design

FC.2 asked whether a lightweight recurrent model could use observed review order to better predict time-dependent recall for a vocabulary item. We verified learner–lexeme sessions by timestamp, using elapsed gaps and counter increments to check continuity. The prediction target was the fraction correct within the current lesson or practice session. All comparisons use identical targets, prior-only input, and a single test opening after validation selection. Test learners were absent from all rows in the FC.1 sample. [Dataset audit](DATASET_AUDIT.md) · [Frozen protocol](PROTOCOL.md)

| Split | Learners | Eligible sessions | Sessions with 2+ prior sessions | 2+ prior sessions and a target gap ≥1 hour |
|---|---:|---:|---:|---:|
| Train | 2,029 | 100,318 | 15,802 | 1,365 |
| Validation | 869 | 45,681 | 7,404 | 636 |
| Test | 2,664 | 112,095 | 16,561 | 1,418 |

## Model comparison

GRU had the lowest validation log loss among recurrent families, at 0.336301. The shuffled and last-session controls were then fitted for GRU. Vanilla RNN and last-session GRU had slightly lower overall test loss than chronological GRU. Candidate selection followed the frozen validation rule. [Selection and epoch traces](results/selection.json) · [Complete test results](results/test.json)

| Model | Session log loss ↓ | Fraction MSE ↓ | MAE ↓ | Forgotten AUC ↑ | Parameters | Size (KiB) | CPU p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Deployed logistic | 0.331683 | 0.072283 | 0.174326 | 0.581 | 4 | 0.87 | 0.019 / 0.033 |
| Matched logistic refit | 0.331436 | 0.072271 | 0.171470 | 0.585 | 4 | 2.17 | 0.062 / 0.152 |
| History-enhanced logistic | 0.331061 | 0.072183 | 0.170132 | 0.587 | 12 | 2.24 | 0.068 / 0.312 |
| HLR | 0.664412 | 0.106474 | 0.175156 | 0.548 | 3 | 1.88 | 0.071 / 0.403 |
| Vanilla RNN | 0.330839 | 0.072119 | 0.173537 | 0.591 | 138 | 3.83 | 0.628 / 1.977 |
| GRU | 0.330980 | 0.072173 | 0.177226 | 0.594 | 346 | 4.64 | 0.956 / 4.355 |
| LSTM | 0.331022 | 0.072174 | 0.176479 | 0.592 | 450 | 5.03 | 0.553 / 1.829 |
| GRU–HLR | 0.519614 | 0.100536 | 0.171055 | 0.550 | 345 | 4.58 | 1.146 / 4.439 |
| GRU with shuffled history | 0.330984 | 0.072173 | 0.177147 | 0.593 | 346 | 5.02 | 0.809 / 4.096 |
| GRU with last session only | 0.330801 | 0.072102 | 0.172740 | 0.589 | 346 | 4.90 | 0.446 / 0.689 |

The GRU had slightly better single-attempt Brier score than history logistic (0.10251 versus 0.10282) and higher calibration error (ECE 0.00812 versus 0.00369). Per-learner macro BCE was 0.33669 versus 0.33609. The frozen forgotten threshold identified 10.9% of sessions as forgotten. Forgotten F1 was zero for the logistic and ordinary recurrent heads and 0.105 for HLR and 0.098 for GRU–HLR. Mean probability scoring was decisive for this task.

## Chronology and time behavior

Gains are reference log loss minus chronological GRU log loss. The intervals resample whole learners. The three order comparisons use the same 16,561 targets with at least two verified sessions.

| Comparison | Targets | GRU BCE gain | 95% learner-bootstrap interval |
|---|---:|---:|---:|
| History logistic, all sessions | 112,095 | +0.00008 | [−0.00051, +0.00066] |
| History logistic, 2+ sessions | 16,561 | +0.00114 | [−0.00043, +0.00266] |
| Shuffled GRU, 2+ sessions | 16,561 | +0.00016 | [−0.00019, +0.00051] |
| Last-session GRU, 2+ sessions | 16,561 | +0.00029 | [−0.00047, +0.00120] |
| History logistic, zero observed history | 74,636 | −0.00031 | [−0.00100, +0.00037] |

The breakdowns below are descriptive. About two thirds of the test sessions had zero verified local history despite prior exposure in the source counters. History length and elapsed time can both reflect the platform’s review scheduling.

| Prior verified sessions | Targets | History logistic BCE | GRU BCE |
|---|---:|---:|---:|
| 0 | 74,636 | 0.34768 | 0.34799 |
| 1 | 20,898 | 0.31138 | 0.31075 |
| 2–3 | 12,164 | 0.28821 | 0.28746 |
| 4–7 | 3,647 | 0.26965 | 0.26817 |
| 8+ | 750 | 0.21913 | 0.21316 |

| Target elapsed time | Targets | History logistic BCE | GRU BCE |
|---|---:|---:|---:|
| Under 5 minutes | 18,607 | 0.28229 | 0.28156 |
| 5 minutes to under 1 hour | 27,150 | 0.30734 | 0.30691 |
| 1 to under 6 hours | 3,950 | 0.30535 | 0.30554 |
| 6 hours to under 1 day | 5,586 | 0.33492 | 0.33365 |
| 1 day to under 1 week | 29,699 | 0.34723 | 0.34726 |
| 1 week or more | 27,103 | 0.37354 | 0.37434 |

All model curves were nonincreasing on the fixed-history grid. The half-life link starts at probability one and made a much weaker fit in both the cumulative HLR and GRU–HLR variants. The GRU passed the cold-start tolerance, monotonicity check, and artifact size and sampled RSS limits. Its p95 latency of 4.355 ms exceeded the 2 ms cap. The whole inference process reached 797.2 MiB RSS for GRU, with a warmed allocator and no measured incremental increase in that run. This process-level measurement includes the runtime and data, so it does not estimate the standalone memory footprint of a deployed GRU.

![Model comparison, learning curves, forgetting curves and calibration](results/performance.png)

![History ablations, history groups, size and CPU latency](results/history_and_cost.png)

## Scope and decision

History-enhanced logistic regression provided a small descriptive improvement over the matched cumulative-only refit. The evidence for useful chronological order was inconclusive under the prespecified margin. The constrained half-life head gave sensible curve behavior and lower predictive quality. The overall gains did not justify the measured cost. Production retains its existing logistic weights and personalization workflow.

The experiment covers a bounded slice of an older source dataset, one eight-unit architecture per recurrent family, and a single Windows CPU environment. A source gap can extend beyond the observed review history, and within-session answer order is unavailable. The results characterize an offline session-recall benchmark, including a fresh cohort relative to FC.1. They do not establish accuracy for new words, causal forgetting, or recall on the bot’s Korean quiz.
