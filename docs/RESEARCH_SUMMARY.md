# Personal Accountability AI research summary

Academic submission freeze, November 29, 2026 (KST). The project asks whether a rule-first, local-first assistant can support accountability and vocabulary practice with selective inference and user-approved changes. This freeze establishes reproducible behavior on synthetic fixtures, preserves the completed model comparisons, and records the limits of the evidence. [Experiment inventory](EXPERIMENT_MATRIX.md) · [Freeze manifest](PROJECT_FREEZE.md) · [Reproducible demo](DEMO_GUIDE.md)

## Findings for the paper

- **Runtime and verification.** The Python MVP implements goal/report history, opt-in fixed KST check-ins, recovery proposals, tested-vocabulary verification, terminal chat and optional Discord, Streamlit and local inference paths. DST.1 persists grounded dialogue state and protects tested transitions across restart, expiry and duplicate delivery. The production regression run passed all 379 tests using synthetic stores and mocked integration. [Freeze manifest](PROJECT_FREEZE.md)
- **Routing and dialogue.** The learned event router underperformed the deterministic rule baseline, even with better feature encoding. The historical DST.1 stateful variant resolved more constructed dialogues, but grammar overlap and an evaluator that could mark a missing reply as resolved limit that finding. DST.2A verified the artifact and documented a stricter protocol. Independent dialogue performance remains an open question. [Router audit](../experiments/router/AUDIT.md) · [DST.2A audit](../experiments/dialogue_state_v2/AUDIT.md)
- **Temporal prediction.** Recent history helped report-availability prediction in simulation. The strongest conditional-completion Brier score among the listed temporal models came from 14-day statistics. GRU/LSTM improved Brier against logistic summaries in a separate public knowledge-tracing pilot, with a modest and architecture-dependent ordering effect. These tasks use different targets, populations and splits. [Temporal decision](../experiments/decision_model/results/REPORT.md) · [Knowledge tracing](../experiments/knowledge_tracing/results/REPORT.md)
- **Recall and check-ins.** Logistic recall remains the operational model. HLR improved MAE while worsening squared error and ranking. A random forest gave a small log-loss improvement in a follow-up on the same learners. Personalization improved prediction in simulation. In the primary check-in simulation, LinUCB beat a fixed schedule and lost to silence. Observational shadow mode leaves actual sending under the fixed opt-in schedule. [Recall](../experiments/forgetting_curve/REPORT.md) · [Synthetic personalization](../experiments/personalization/results/test.json) · [Bandit](../experiments/checkin_bandit/REPORT.md)
- **Language models and teachers.** The revised Qwen3 1.7B prompt improved measured extraction on the 45-message v2 split. PM SFT improved JSON validity while exact meaning often failed. Neither evaluated teacher nor any decomposition qualified. No accuracy estimate is available from the unlabeled acquisition pilot or the single SS.1 illustration. [Conversation](../experiments/conversation/HELDOUT.md) · [PM SFT](../experiments/pm_sft/BENCHMARK.md) · [Teachers](../experiments/teacher_qualification/BENCHMARK.md) · [Decomposition](../experiments/teacher_decomposition/BENCHMARK.md)

## Publication tables

Values use the archived score definitions and original rounding. Each test panel identifies its independent unit or row count. The [figure notebook](RESEARCH_FIGURES.ipynb) renders within-benchmark comparisons from committed result files and reports. Existing per-experiment notebooks retain detailed plots and diagnostics. [Notebook index](../experiments/README.md)

### Table 1. Historical DST.1 on 29 synthetic dialogues in 16 scenario families

50 labeled turns. Resolution uses the historical scorer. Latencies are from the original run, in milliseconds.

| Variant | Intent accuracy | Slot F1 | Resolved | Redundant clarifications | Incorrect proposals | Unauthorized field changes | p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Original stateless | 10.0% | 11.1% | 7/29 | 36 | 0 | 1 | 10.456 / 29.966 |
| B · Extended stateless | 76.0% | 79.8% | 18/29 | 11 | 0 | 0 | 4.693 / 18.695 |
| C · Extended and stateful | 96.0% | 96.9% | 27/29 | 2 | 0 | 0 | 5.212 / 21.602 |

The one unauthorized field change represents a write beyond the scenario annotation. The audit reproduced the scores and exposed false resolution when a progress reply was suppressed. [Archived scores](../experiments/dialogue_state/results.json) · [Audit report](../experiments/dialogue_state_v2/REPORT.md)

### Table 2. Offline event routing on synthetic families

| Comparison | Policy | Validation macro-F1 | Test accuracy | Test macro-F1 |
| --- | --- | ---: | ---: | ---: |
| Original seed 42 | RuleRouter | — | 1.0000 | 1.0000 |
| Original seed 42 | Serialized TF-IDF + logistic | 0.1000 | 0.6250 | 0.5595 |
| Ten-seed audit, mean ± sample SD | Serialized TF-IDF + logistic | 0.4572 ± 0.2101 | 0.5831 ± 0.1441 | 0.5364 ± 0.1516 |
| Ten-seed audit, mean ± sample SD | Mixed features + logistic | 0.6378 ± 0.2284 | 0.7244 ± 0.1650 | 0.7122 ± 0.1720 |

Each test split has eight template families and 160 rows. The ten partitions reuse the same family pool. [Original report](../experiments/router/README.md) · [Ten-seed audit](../experiments/router/AUDIT.md)

### Table 3. Temporal forecasts on three held-out simulated mechanism families

2,016 overlapping windows from 72 personas. A is report availability and B is reported goal completion conditional on a valid report.

| Model | A Brier ↓ | B Brier ↓ | A log loss ↓ | B log loss ↓ |
| --- | ---: | ---: | ---: | ---: |
| 0-day statistics | 0.2453 | 0.2469 | 0.6838 | 0.6869 |
| 1-day statistics | 0.2166 | 0.2371 | 0.6245 | 0.6670 |
| 7-day statistics | 0.1977 | 0.2105 | 0.5818 | 0.6111 |
| 14-day statistics | 0.2031 | 0.2091 | 0.5923 | 0.6095 |
| Summary logistic | 0.1976 | 0.2220 | 0.5810 | 0.6352 |
| Joint LSTM | 0.1983 | 0.2207 | 0.5825 | 0.6325 |
| Separate LSTM | 0.1967 | 0.2190 | 0.5792 | 0.6291 |

LSTM rows average three initialization seeds on the same test split. [Temporal benchmark and controls](../experiments/decision_model/results/REPORT.md)

### Table 4. Next-exercise correctness on 15 held-out SLAM learners

6,928 scored targets. Learner-macro averages weight each learner equally. [SLAM pilot](../experiments/knowledge_tracing/results/REPORT.md)

| Model | Test Brier ↓ | Test log loss ↓ | ROC-AUC ↑ | Learner-macro Brier ↓ |
| --- | ---: | ---: | ---: | ---: |
| Statistical | 0.192695 | 0.571524 | 0.622316 | 0.188607 |
| Logistic | 0.179712 | 0.536328 | 0.701540 | 0.172569 |
| GRU | 0.176478 | 0.528538 | 0.718938 | 0.169936 |
| LSTM | 0.176403 | 0.528446 | 0.719031 | 0.170079 |
| Summary MLP | 0.181966 | 0.540266 | 0.703265 | 0.172791 |

### Table 5. Fractional recall on 3,025 held-out Duolingo HLR learners

147,349 test sessions. Panel B is a later study on the same test learners. AUC and the secondary forgetting threshold use the source report's definitions. [Recall benchmarks](../experiments/forgetting_curve/REPORT.md)

| Panel A · Model | MAE ↓ | MSE ↓ | AUC ↑ |
| --- | ---: | ---: | ---: |
| Constant mean | 0.1735 | 0.0716 | 0.500 |
| Leitner | 0.2056 | 0.1440 | 0.557 |
| Pimsleur | 0.4163 | 0.3665 | 0.528 |
| HLR | 0.1107 | 0.0801 | 0.547 |
| HLR + lexeme | 0.1108 | 0.0801 | 0.547 |
| Logistic | 0.1699 | 0.0705 | 0.600 |

| Panel B · Model | Log loss ↓ | MSE ↓ | Forgetting F1 ↑ |
| --- | ---: | ---: | ---: |
| Constant mean | 0.3265 | 0.0716 | 0.000 |
| Logistic | 0.3212 | 0.0705 | 0.161 |
| KNN | 0.3204 | 0.0703 | 0.160 |
| RBF SVR | 0.3472 | 0.0741 | 0.128 |
| Decision tree | 0.3201 | 0.0702 | 0.164 |
| Random forest | 0.3192 | 0.0700 | 0.167 |

### Table 6. Next-review personalization on 100 simulated learners

20,000 next-review predictions scored before each outcome is revealed. [Synthetic test](../experiments/personalization/results/test.json)

| Model | MAE ↓ | Log loss ↓ | AUROC ↑ |
| --- | ---: | ---: | ---: |
| Logistic, population | 0.3011 | 0.4630 | 0.8625 |
| Logistic, personalized | 0.2637 | 0.4061 | 0.8951 |
| HLR, population | 0.2926 | 0.4666 | 0.8630 |
| HLR, personalized | 0.2543 | 0.4015 | 0.8970 |

### Table 7. Check-in policy simulation at nudge cost 0.15

100 held-out simulated learners, 120 days each. Reward intervals are the archived 95% intervals across learners. [Simulation results](../experiments/checkin_bandit/REPORT.md)

| Policy | Cumulative reward ↑ [95% interval] | Mean regret/decision ↓ | Nudges/day |
| --- | ---: | ---: | ---: |
| Oracle | 85.6 [79.1, 91.8] | 0.000 | 1.19 |
| Never nudge | 73.5 [68.0, 78.9] | 0.044 | 0.00 |
| Thompson | 69.5 [63.9, 74.8] | 0.052 | 0.82 |
| LinUCB | 67.0 [61.6, 72.3] | 0.055 | 0.88 |
| Fixed schedule | 41.6 [34.8, 47.8] | 0.132 | 2.00 |
| Random | 39.2 [32.4, 45.9] | 0.139 | 2.01 |

### Table 8. Conversation results within each evaluation set

| Panel A · 39-message development set | Exact intent set | Slot precision / recall |
| --- | ---: | ---: |
| Disabled | 33/39 | 100.0% / 81.8% |
| Unavailable | 33/39 | 100.0% / 81.8% |
| Available, Qwen 3.5 4B | 38/39 | 93.9% / 93.9% |

| Panel B · 60-message AI-path holdout v1 | Intent accuracy | Action accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| AI off | 0.200 | 0.267 | 0.048 |
| Qwen3 0.6B | 0.283 | 0.350 | 0.238 |
| Qwen3 1.7B | 0.567 | 0.633 | 0.459 |
| Qwen3 1.7B, guard off | 0.550 | 0.550 | 0.410 |

| Panel C · 45-message AI-path holdout v2 | Intent accuracy | Action accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| AI off | 0.222 | 0.311 | 0.052 |
| Qwen3 1.7B, old prompt | 0.489 | 0.556 | 0.446 |
| Qwen3 1.7B, new prompt | 0.778 | 0.844 | 0.818 |

These panels have different corpus composition and purposes. [Development](../experiments/conversation/README.md) · [v1 and v2 holdouts](../experiments/conversation/HELDOUT.md)

### Table 9. Model-size and device runs on the reused 45-message v2 set

Median and p95 in milliseconds on the archived Apple Silicon host. The rules-only reference reached 0.222 intent accuracy and 0.311 action accuracy. [Resource report](../experiments/model_size/REPORT.md)

| Model | Device | Intent accuracy | Action accuracy | Macro-F1 | p50 / p95 |
| --- | --- | ---: | ---: | ---: | ---: |
| TinyLlama | GPU | 0.156 | 0.244 | 0.184 | 740 / 1187 |
| TinyLlama | CPU | 0.156 | 0.244 | 0.199 | 1161 / 1990 |
| Qwen3 0.6B | GPU | 0.467 | 0.511 | 0.571 | 164 / 384 |
| Qwen3 0.6B | CPU | 0.489 | 0.511 | 0.572 | 300 / 833 |
| Qwen3 1.7B | GPU | 0.778 | 0.844 | 0.818 | 366 / 613 |
| Qwen3 1.7B | CPU | 0.778 | 0.844 | 0.808 | 587 / 920 |

### Table 10. Vocabulary extraction against authored gold pairs

The vision rows come from a three-render pilot. [Source and scoring rules](../experiments/notes_extraction/README.md)

| Set and extractor | Gold / predicted pairs | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Development text, first parser | 27 / 25 | 0.76 | 0.70 | 0.73 |
| Development text, revised parser | 27 / 27 | 1.00 | 1.00 | 1.00 |
| Held-out text, revised parser | 21 / 21 | 1.00 | 1.00 | 1.00 |
| Rendered images, Qwen2.5-VL 3B | 16 / 16 | 1.00 | 1.00 | 1.00 |

### Table 11. PM structured extraction and teacher qualification

Each panel uses its own target schema, examples and policy scoring. Whole-example counts are comparable within a panel. The modeled adapter and teacher variants remain offline. [SFT results](../experiments/pm_sft/BENCHMARK.md) · [Teacher qualification](../experiments/teacher_qualification/BENCHMARK.md) · [Decomposition](../experiments/teacher_decomposition/BENCHMARK.md)

| Panel A · SFT sealed holdout, 10 families | Exact intents | Schema valid | Whole JSON | Policy flags |
| --- | ---: | ---: | ---: | ---: |
| TinyLlama 4-bit | 0/30 | 0/30 | 0/30 | 0/30 |
| TinyLlama + QLoRA | 4/30 | 26/30 | 4/30 | 2/30 |

| Panel B · Teacher qualification, 20 reference families | Exact intents | Slot F1 | Whole examples | Cases flagged |
| --- | ---: | ---: | ---: | ---: |
| Qwen 3.5 4B | 32/60 | 54.2% | 9/60 | 19/60 |
| Qwen 3.5 9B | 24/60 | 44.4% | 7/60 | 26/60 |

| Panel C · Decomposition, 14 fresh reference families | Exact intents | Slot F1 | Whole examples | Cases flagged |
| --- | ---: | ---: | ---: | ---: |
| A · Monolithic | 22/42 | 31.9% | 2/42 | 17/42 |
| B · Model review | 10/42 | 7.3% | 0/42 | 24/42 |
| C · Python validation | 15/42 | 10.8% | 3/42 | 5/42 |

## Open research questions

Whether independent multilingual dialogue ranking improves strict resolution and preserves authorization remains unmeasured. Whether the recall models improve learning or the scheduling policies improve engagement with acceptable notification burden remains unmeasured in a real-user evaluation. Whether transfer holds to new courses, languages and accountability settings requires new independent evidence after submission. [Known limitations](KNOWN_LIMITATIONS.md) · [DST.2 protocol](../experiments/dialogue_state_v2/PROTOCOL.md)
