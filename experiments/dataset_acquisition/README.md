# PM Phase 2B review pilot

The pilot contains 60 unlabeled candidates in 20 English, Vietnamese and Korean families. It is ready for independent human annotation. Every row is `unreviewed`, and zero rows are training-ready. All calendar anchors and proposal fixtures are fictional. The earlier qualification experiments and their frozen negative results are part of the research record. [Phase 2A results](../teacher_qualification/BENCHMARK.md) · [Phase 2A.1 results](../teacher_decomposition/BENCHMARK.md)

| File | Use |
| --- | --- |
| [Blind review CSV](pilot/blind_review.csv) | Copy for independent review. It uses the Phase 2A.1 columns with empty annotation, notes and reviewer fields. |
| [Model-suggestion CSV](pilot/model_suggestions.csv) | Optional Qwen 4B outputs keyed by row ID. Open after recording the blind decisions. |
| [Human-authored candidates](pilot/candidates.human_authored.jsonl) | Fifteen attributed, verbatim MASSIVE text records. |
| [Synthetic candidates](pilot/candidates.synthetic.jsonl) | Forty-five fictional PM messages drafted by Codex for this pilot. |
| [Validation report](pilot/validation.json) | Fingerprint, coverage and duplicate scan. |
| [Annotation guidelines](ANNOTATION_GUIDELINES.md) | Intent and slot boundaries, evidence, equivalent spans and human adjudication. |
| [Source audit](DATA_SOURCE_AUDIT.md) | Release pins, terms, privacy, attribution and pilot decisions for the five requested sources. |
| [Data acquisition report](DATA_ACQUISITION_REPORT.md) | Selection, validation and outstanding human decisions. |

The CSVs use UTF-8 with BOM for the original worksheet workflow. Preserve the `id`, `family`, message, locale and fixture columns when returning a copy. The suggestion sheet carries statuses, model and prompt/schema provenance, and diagnostics. A structurally valid suggestion may contain a semantic error. [Review protocol](ANNOTATION_GUIDELINES.md#independent-review-and-adjudication)

## Reproduce and validate

Run from the repository root with the existing Python environment. The selected source excerpts and the fictional family source are versioned alongside the builder. Offline validation needs no Ollama server. Rebuilding writes a new directory. [MASSIVE source excerpt](massive_source.v1.json) · [Fictional family source](synthetic_families.v1.json)

```powershell
$phase2bPython = '.venv/Scripts/python.exe'
$phase2bOut = 'experiments/dataset_acquisition/artifacts/reproduction'
$phase2bRun = 'experiments/dataset_acquisition/artifacts/reproduction-suggestions'

& $phase2bPython -m experiments.dataset_acquisition.pilot validate
& $phase2bPython -m experiments.dataset_acquisition.pilot build --directory $phase2bOut
& $phase2bPython -m experiments.dataset_acquisition.pilot validate --directory $phase2bOut
& $phase2bPython -m pytest -q experiments/dataset_acquisition
```

To verify every MASSIVE row against the original archive, add `--massive-archive experiments/pm_sft/artifacts/massive-1.0.tar.gz` to a build or validate command. The validator checks its SHA-256 before reading the three locale members. The official archive URL and attribution are in the source audit.

Optional suggestions use the pinned installed `qwen3.5:4b` checkpoint, the original annotation prompt/schema, the existing local Ollama server and the Windows monitor. Generation is serial and intentionally has no quality score, qualification decision, or path to training-ready status. It checks that the blind export already exists with empty review fields. Loopback access is needed for this optional step. Keep the desktop Ollama endpoint idle.

```powershell
& $phase2bPython -m experiments.dataset_acquisition.suggestions collect --pilot $phase2bOut --run $phase2bRun
& $phase2bPython -m experiments.dataset_acquisition.suggestions export --pilot $phase2bOut --run $phase2bRun
```

Export can show a partial run with explicit row statuses. Use a fresh output directory or worksheet path to preserve existing copies. Raw local diagnostics stay in the ignored `artifacts/` directory. The durable candidate dataset, blank review worksheet, and model-suggestion worksheet are under `pilot/`.
