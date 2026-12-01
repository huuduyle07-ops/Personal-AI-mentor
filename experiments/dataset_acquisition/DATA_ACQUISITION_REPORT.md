# Phase 2B data acquisition report

The review pilot has **60 candidate messages across 20 families**, with 20 messages each in English, Vietnamese and Korean. It contains no human adjudications or training-ready rows. Its intended use is annotation calibration and independent review. [Candidate manifest and validation](pilot/validation.json) · [Source audit](DATA_SOURCE_AUDIT.md)

| Origin | Families | Messages | Material |
| --- | ---: | ---: | --- |
| Human-authored | 5 | 15 | Verbatim MASSIVE 1.0 text elicited for assistant scenarios and adapted by human localizers |
| Human-conversation-derived | 0 | 0 | Real tutoring transcripts excluded from the pilot |
| Synthetic | 15 | 45 | New fictional PM cases drafted and rendered in three locales by Codex |
| Total | 20 | 60 | Parallel scenarios, with one row per locale and shared family IDs |

## Selection and transformation

- **MASSIVE.** Selected train IDs 43, 94, 203, 6470 and 6756 for conversational language, timing, alarms, calendar scope and reminder language. These are adjacent assistant prompts, useful for checking when an utterance falls within PM. Kept the release's wording and aligned locale IDs, discarded worker metadata and upstream slot annotations, and attached a fixed pilot date and blank pending context. The official archive download matched the archived Phase 1 copy byte-for-byte. The builder verified all 15 excerpts against the existing archive. The temporary duplicate copy was removed. [Source excerpts](massive_source.v1.json) · [Attribution and license](DATA_SOURCE_AUDIT.md#massive)
- **Fictional PM scenarios.** Drafted 15 new families to represent completed totals, missing durations, recovery deltas and transfers, corrections, obstacles, verification, proposal decisions, and social messages. They use a fixed Asia/Seoul calendar anchor and three explicit fictional proposal fixtures. There were no conversation donors or model-labeled real outcomes. [Versioned scenario material](synthetic_families.v1.json)
- **Other audited sources.** Google Education Dialogue and Schema-Guided Dialogue contributed documentation about simulation and dialogue structure. MathMentorDB and Eedi informed the review of privacy and provenance risks for real tutoring data. None of the four contributed candidate wording, participant information or outcome labels. The source audit records release-specific reasons.

The human-authored and fictional components have separate canonical files. Each row records a revision, source locator, ordered transformation history and SHA-256 of its UTF-8 text. The combined ordered dataset hash is `1ea40b1f9da13681b9f9bd266d9f804b3c527fed59996375de8ab64e6e71ee77`. Project-authored material has no assigned public release terms in this pilot. The MASSIVE attribution travels with any redistribution of its records. [Human-authored records](pilot/candidates.human_authored.jsonl) · [Synthetic records](pilot/candidates.synthetic.jsonl)

## Validation and review safeguards

Validation confirmed all 60 source locators and row IDs are unique, the locale siblings stay together, the worksheet text contains no detected links or email addresses, and the blind worksheet matches the existing Phase 2A.1 headers with all review fields empty. Row-level privacy screening looked for names and context that would identify an individual in the sampled source text. This is a small, purposeful sample. It does not estimate the frequencies of real PM messages or student behavior. [Blind worksheet](pilot/blind_review.csv)

The validator found zero exact or near-duplicate pairs within the pilot or against the 102 Phase 2A and Phase 2A.1 references. The separate local audit screened 152 distinct locale/text pairs from available Phase 1 datasets and also found zero matches. The exact check normalizes Unicode, case, spacing and punctuation. The near-duplicate check uses same-language character similarity of at least 0.85 for normalized strings of at least 15 characters. Earlier MASSIVE source IDs are excluded explicitly. Related ideas, paraphrases below the threshold and cross-language semantic overlap require human judgment. The pilot and all earlier benchmarks have been inspected and are excluded from any future untouched final evaluation.

The optional suggestion run used the already installed `qwen3.5:4b` checkpoint on Ollama 0.40.18 and returned all 60 responses. The worksheet has 15 `suggestion_unreviewed` entries with clean deterministic checks and 45 `flagged_output` entries. It contains 44 structurally valid JSON suggestions in total, including flagged entries with usable JSON and grounding or policy diagnostics. Empty JSON cells indicate that the output failed schema or PM contract validation. These checks measure conformance only. Phase 2B produced no semantic quality scores, approved labels or qualification decisions. The model was unloaded and the isolated port closed. [Suggestion worksheet](pilot/model_suggestions.csv) · [Local run manifest](artifacts/suggestions-20261127/manifest.json)

Five Phase 2B tests and 34 earlier qualification and decomposition tests passed. The original Phase 2A.1 freeze fingerprints still match its sources and configuration.

## Decisions requiring people

1. Assign reviewers fluent in the relevant locales and record blind annotations. Decide whether each paired rendering preserves the same intent and whether its voice and wording are suitable for PM.
2. Adjudicate boundary cases, including the goal or reason span, whether the preceding duration or date pertains to the stated action, and whether unresolved split efforts or conditional proposals can be represented in one annotation. Record approved canonical values, acceptable equivalents, exclusions and reasons.
3. Confirm intended downstream usage and distribution rights before marking any adjudicated record training-ready. Decide whether to pursue any restricted tutoring source after resolving its release terms, access conditions and privacy safeguards.

The phase ends with this review-ready pilot. [Adjudication instructions](ANNOTATION_GUIDELINES.md#independent-review-and-adjudication) · [Reproduction](README.md)
