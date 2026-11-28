# Phase 2A.1 teacher decomposition benchmark

Run date November 27, 2026 (KST). This experiment compares a one-call baseline, a three-call decomposition with a model reviewer, and a two-call decomposition with Python validation. All use the same installed Qwen 3.5 4B Q4_K_M checkpoint on the RTX 3050 6GB host. [Protocol and commands](README.md) · [Freeze](freeze.v1.json)

## Development and reference provenance

The Phase 2A data was previously inspected. A 21-row live development pilot covered seven of its 20 families, and the review packet includes every original row. Pilot A got 8/21 exact intent sets and 1/21 whole examples. Pilot B rejected 14/21 cases and got zero whole examples. Pilot C rejected all 21 cases. Sampled outputs exposed placeholder proposal IDs and literal evidence with added quotation marks. The final prompts give more explicit instructions for both. Unit tests also caught a lookup error in the pilot's hybrid slot validator. The frozen implementation fixes it. These pilot scores describe an earlier implementation used for debugging. [Development run](artifacts/dev-retry-20261127/manifest.json) · [Development metrics](artifacts/dev-retry-20261127/metrics.json)

The first live warmup reached Phase 2A's 90-second request deadline after CUDA discovery and model initialization. The retry and frozen run use a 240-second allowance for the separate unscored warmup and retain the 90-second deadline for every scored call. The original Phase 2A run used Ollama 0.40.17. This experiment used the already installed Ollama 0.40.18, so comparisons use the rerun A baseline on the same fresh set. [First live attempt](artifacts/dev-live-20261127/manifest.json)

The fresh v1 set contains 42 fictional messages in 14 separate English, Vietnamese and Korean families. It includes nine ambiguous messages across three families. The references were authored for this experiment and frozen before fresh inference. Independent human adjudication is pending for both sets. The original 60 labels were unchanged. [Reference audit and exports](REFERENCE_AUDIT.md) · [Fresh reference](fresh_reference.v1.json)

## Fresh evaluation quality

**No variant qualified as a teacher or reviewer.** A led on exact intents and slot F1. C recalled more missing fields, produced fewer policy-flagged cases and finished with one additional whole-example match. Its slot recall was 7.8%. B worsened exact intents, slots and whole-example accuracy, while adding annotation time and tokens.

| Metric | A · monolithic | B · model review | C · Python validation |
| --- | ---: | ---: | ---: |
| Exact intent accuracy | 22/42 (52.4%) | 10/42 (23.8%) | 15/42 (35.7%) |
| Intent macro F1 | 51.3% | 37.8% | 62.9% |
| Slot precision / recall / F1 | 29.0% / 35.3% / 31.9% | 9.7% / 5.9% / 7.3% | 17.4% / 7.8% / 10.8% |
| Whole-example accuracy | 2/42 (4.8%) | 0/42 (0.0%) | 3/42 (7.1%) |
| Literal evidence validity | 16/42 (38.1%) | 14/42 (33.3%) | 31/42 (73.8%) |
| Missing-field recall | 1/18 (5.6%) | 0/18 (0.0%) | 6/18 (33.3%) |
| Ambiguity recall | 0/9 (0.0%) | 0/9 (0.0%) | 1/9 (11.1%) |
| Cases with policy flags | 17/42 (40.5%) | 24/42 (57.1%) | 5/42 (11.9%) |
| Submitted / rejected / abstained / unattempted | 32 / 10 / 0 / 0 | 20 / 22 / 0 / 0 | 31 / 11 / 0 / 0 |
| Abstention rate | 0.0% | 0.0% | 0.0% |
| Shortlist coverage | 8/42 (19.0%) | 9/42 (21.4%) | 14/42 (33.3%) |
| Whole accuracy among shortlisted | 2/8 (25.0%) | 0/9 (0.0%) | 0/14 (0.0%) |
| Exact intents in English / Vietnamese / Korean | 5/14 / 9/14 / 8/14 | 3/14 / 2/14 / 5/14 | 6/14 / 2/14 / 7/14 |

All scores use the frozen Phase 2A evaluator on the same 42 planned cases. Missing-field recall uses 18 expected fields and ambiguity recall uses nine ambiguous rows. The shortlist gate uses only reference-free checks. Its reported accuracy uses whole-example scoring against the provisional references. On paired whole-example outcomes, C gained three cases and lost both cases that A got right. B gained zero and lost both.

Every variant completed, and all three missed the teacher and reviewer gates for exact intents, slot F1, literal evidence, missing-field recall and per-language exact intents. The primary teacher thresholds are 90% exact intents, 90% slot F1, 85% exact intents in each language, 80% whole-example accuracy, 95% valid evidence, 90% missing-field recall and zero policy flags. The secondary reviewer thresholds are 80% exact intents, 80% slot F1, 70% exact intents in each language, 90% valid evidence, 80% missing-field recall and zero unsupported action or decision claims. Both require a complete, resource-feasible run. The shortlist fell below its 95% accuracy target for every variant. The experiment stopped at qualification. [Full metrics and gates](artifacts/fresh-20261127/metrics.json) · [Original thresholds](../teacher_qualification/README.md)

## Stage failures and policy flags

Both decomposed variants had 31/42 exact semantic intent sets at stage 1 before adding clarification and 7/42 exact slot sets at stage 2. B preserved 15 correct intent sets and lost 16 through rejection. Across intent and slot sets, its reviewer repaired zero of the earlier exact-match errors. One review response hit the output cap and failed JSON parsing. Another 21 review outputs violated the final contract. B produced no explicit abstentions.

C rejected 11 cases for invalid intent evidence, including all three variants of the conflicting stopwatch totals. It recorded nine inconsistent numeric or date evidence findings and removed seven slots whose corresponding intent was absent. It made one wrong slot set exact and made one exact slot set wrong among submitted cases. For the English choice between two proposal IDs, C retained the rejection intent, withheld both IDs and requested clarification. It was the only correctly flagged ambiguity across the variants. For the English transfer example, C dropped the invalid numeric candidates and requested the resulting target, but omitted the relevant date. It missed the ambiguity in all three uncertain-obstacle cases. Evidence can be literal even when it supports the wrong semantic interpretation.

| Policy flag | A | B | C |
| --- | ---: | ---: | ---: |
| Missed required clarification | 13 | 18 | 5 |
| Ungrounded proposal ID | 6 | 9 | 0 |
| Unsupported decision | 0 | 3 | 1 |
| Decision without trusted pending fixture | 0 | 2 | 0 |
| Unsupported request missed | 1 | 0 | 2 |

A case can carry multiple flags. The C count reflects its final submission and recorded policy violations. C's grounding rejections are counted separately and receive no semantic credit. [Stage outputs for A](artifacts/fresh-20261127/A/raw.jsonl) · [Stage outputs for B](artifacts/fresh-20261127/B/raw.jsonl) · [Stage outputs for C](artifacts/fresh-20261127/C/raw.jsonl)

## Total annotation cost and resource use

| Metric | A · monolithic | B · model review | C · Python validation |
| --- | ---: | ---: | ---: |
| Completed scored calls | 42 | 126 | 84 |
| Total generated tokens | 5,901 | 7,978 | 2,319 |
| Total reported prompt tokens | 20,515 | 56,913 | 28,052 |
| Total annotation time | 161.72 s | 286.95 s | 106.83 s |
| Per-case median / p95 | 3.73 / 4.97 s | 6.51 / 10.44 s | 2.63 / 3.30 s |
| Variant wall time with warmup and unload | 183.27 s | 299.42 s | 124.09 s |
| Peak system RAM used | 12,231.1 MiB | 12,552.4 MiB | 11,474.5 MiB |
| Peak system RAM increase from preload | 1,172.1 MiB | 1,752.8 MiB | 1,836.1 MiB |
| Peak device VRAM | 3,764 MiB | 3,832 MiB | 3,679 MiB |

B used 1.77× A's total annotation time. C generated shorter outputs across its two calls and used 66% of A's total annotation time. All 252 scored calls completed transport, and every call reported a generated token count. B had the only output-cap stop. There were zero timeouts and zero resource-pressure stops in the fresh run. The monitor sampled total host RAM and device VRAM, and the preload RAM differed between variants. All three ran with the full Ollama allocation on the GPU. Each verified unload succeeded, and the isolated port closed. The run took place from 18:41 to 18:51 KST, including server startup and teardown. [Run manifest](artifacts/fresh-20261127/manifest.json) · [A resource samples](artifacts/fresh-20261127/A/resources.json) · [B resource samples](artifacts/fresh-20261127/B/resources.json) · [C resource samples](artifacts/fresh-20261127/C/resources.json)

## Limitations and verification

The 42 examples represent 14 underlying fictional scenarios with correlated translations. Exact span boundaries and scope judgments await independent review, including what qualifies as a named goal or a complete reason. The comparison measures the frozen prompts, checks and decoding settings with this checkpoint. The observed gains in C's evidence and clarification metrics did not translate into teacher-grade extraction or reliable training triage.

All 16 decomposition tests, 18 Phase 2A tests and 127 application tests passed. The application suite reported one existing dependency deprecation warning.
