# PM teacher task decomposition

Phase 2A.1 tests whether breaking annotation into smaller tasks, with or without deterministic checks, improves extraction using the same local Qwen 3.5 4B checkpoint. It runs on fictional messages through the Phase 2A Windows resource monitor and disposable Ollama server. [Reference audit](REFERENCE_AUDIT.md) · [Benchmark](BENCHMARK.md)

## Reproduce

Run from the repository root with its existing Python environment, Windows performance counters, and the checkpoint installed locally. For comparable device measurements, keep other inference and GPU workloads idle. The runner checks the model digest, the reported context length, a separate idle desktop endpoint, and available RAM. It enables one request slot on loopback, disables cloud and Vulkan, sends requests serially, and stops the isolated process on resource or transport failures. The live commands need permission to bind and connect on loopback. A retry uses a fresh output directory.

```powershell
$decompPython = '.venv/Scripts/python.exe'
$decompArtifacts = 'experiments/teacher_decomposition/artifacts'

& $decompPython -m pytest -q tests experiments/teacher_qualification experiments/teacher_decomposition
& $decompPython -m experiments.teacher_decomposition.references --output "$decompArtifacts/review-reproduction"
& $decompPython -m experiments.teacher_decomposition.run dev --output "$decompArtifacts/dev-reproduction"
& $decompPython -m experiments.teacher_decomposition.evaluate --run "$decompArtifacts/dev-reproduction"
& $decompPython -m experiments.teacher_decomposition.run fresh --output "$decompArtifacts/fresh-reproduction"
& $decompPython -m experiments.teacher_decomposition.evaluate --run "$decompArtifacts/fresh-reproduction"
```

The checked-in freeze pins configuration, prompts, schemas, references, code and scoring files. The fresh runner verifies it before starting. The `freeze` analysis command originally created the lock and refuses to overwrite it. A new protocol would need its own version and fresh evaluation before drawing new conclusions. The score replay works offline on complete and partial runs. [Experiment configuration](config.json) · [Frozen fingerprints](freeze.v1.json) · [Phase 2A configuration](../teacher_qualification/config.json)

## Variants

| Variant | Per-example path |
| --- | --- |
| A | Use the original Phase 2A prompt, JSON schema and scored-call configuration in one call. |
| B | Extract applicable semantic intents with literal evidence, extract slots from the source with the previous intent candidate as a hint, then review the source and both candidates. The reviewer can replace any field or abstain. A failed early parse or stage schema is preserved and passed downstream as a null candidate. |
| C | Use the same first two model stages as B. Assemble the final contract with Python rules for valid slots, literal evidence, numeric units, normalized explicit days, required fields, unsupported requests indicated by the intent stage, and synthetic proposal fixtures. Withhold unresolved explicit alternatives and add clarification. |

The shared slot prompt treats a transfer amount, a reduction delta and an earlier target as distinct from a completed duration and the new target. Python verifies a supported number or day token and detects a narrow set of conflicts and correction cues. It leaves attribution to the language model when there are several semantic roles, and can miss ambiguities in goals, causes or other nuances. When it removes an invalid required value it asks for clarification. It never copies the synthetic pending fixture into an unspoken slot. Authorization-shaped output is invalid. A reviewed annotation describes the message and carries no execution authority.

All submitted variants use the Phase 2A `i/s/m/a/e` annotation contract. The unscored warmup uses the Phase 2A prompt and a 240-second transport deadline to allow CUDA initialization. The scored calls retain the original 90-second timeout, 2,048-token context, 256-token output cap, temperature 0, seed 42, disabled thinking and schema-constrained generation. The runner verifies the isolated model unload after each variant.

## Scoring and artifacts

- The Phase 2A evaluator supplies exact intent and per-language accuracy, observed-label macro F1, exact slot key/value precision, recall and F1, whole-example accuracy, literal evidence validity, missing-field and ambiguity recall and policy flags. Rejected, abstained and unattempted cases stay in the planned denominator. They earn zero exact or whole-example credit, and their gold labels count as false negatives. Submitted cases with imperfect grounding can still earn intent or slot credit under the original rules.
- The predeclared selection accepts a submitted case when it has clean reference-free checks, a single intent, no ambiguity or missing fields, and no approval or rejection intent. Accuracy among accepted rows uses the original whole-example criterion. The experimental target is 95% accuracy at the resulting coverage. The gate measures candidate triage against provisional labels. Training eligibility requires independent human approval.
- Case latency begins before the first guard check and ends after aggregation and validation. Total annotation time and the median and p95 include all stages and attempted outcomes. Token counts sum Ollama's reported values across calls and record unavailable counts. Startup, warmup and teardown are tracked separately. Peak RAM and VRAM are sampled system and GPU totals.
- Each run preserves `manifest.json`, `ollama.log`, the per-variant `raw.jsonl`, `resources.json` and `run.json`, and replayed `validation.json` and `metrics.json`. Raw rows include stage text, parsed candidates or failure reasons, timing and token metadata, dispositions, deterministic decisions and the final annotation. Ollama's token-ID context arrays are omitted. Stage flow compares early intent and slot correctness with the final fields, tracking repairs, regressions and cases with no submission. Raw runs and review exports live locally in the ignored `artifacts/` directory.

The development pilot uses 21 already-inspected rows across seven families. The fresh set has 42 rows across 14 different scenario families. Both sets have provisional labels and exported review worksheets. [Review status and procedure](REFERENCE_AUDIT.md)
