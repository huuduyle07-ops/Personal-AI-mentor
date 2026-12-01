# Experiment notebooks

The [academic research figures](../docs/RESEARCH_FIGURES.ipynb) read committed results and reports for the [publication tables](../docs/RESEARCH_SUMMARY.md). The [freeze manifest](../docs/PROJECT_FREEZE.md) identifies the exact source revision and current verification. DST.2B and DST.2C are on hold until after academic submission.

Open a **Review notebook** below to see the hypothesis, split, metrics, plots, limitations, and links to the original protocol. Run all cells with the repository's `.venv` kernel. Start the kernel from the repository root or the notebook folder.

```powershell
uv sync --locked --extra notebooks
```

Use `.venv/Scripts/python.exe` on Windows or `.venv/bin/python` on Unix. Open notebooks in a Jupyter-compatible editor. The review cells read committed reports or result files. They run offline after setup, with no model training, test-set opening, app database access, or local inference. Phase 2B shows data coverage and SS.1 documents the demonstration. Both have limited evidence for model-performance comparison.

## Review and reproduction map

| Topic | Review notebook | Existing implementation and reproduction |
| --- | --- | --- |
| Offline router | [Confusion matrices and class metrics](router/review.ipynb) | [Protocol and CLI](router/README.md) · [Multi-seed audit](router/AUDIT.md) |
| Temporal decision model | [Statistics, logistic and LSTM](decision_model/review.ipynb) | [Prepare/train/evaluate commands and seal rules](decision_model/README.md) |
| Knowledge tracing | [Statistical, logistic, GRU, LSTM and MLP](knowledge_tracing/review.ipynb) | [Benchmark, configs and holdout protocol](knowledge_tracing/README.md) |
| Forgetting curve | [HLR, logistic and course baselines](forgetting_curve/review.ipynb) | [Report and CLI](forgetting_curve/REPORT.md) · [Core Python modules](forgetting_curve/) |
| Personalization | [Population and personalized recall](personalization/review.ipynb) | [Report and CLI](personalization/REPORT.md) · [Runner](personalization/run.py) |
| Check-in timing | [LinUCB and simulated alternatives](checkin_bandit/review.ipynb) | [Report and CLI](checkin_bandit/REPORT.md) · [Simulator](checkin_bandit/simulator.py) |
| Conversation | [Model and prompt comparisons](conversation/review.ipynb) | [Evaluator](conversation/evaluate.ipynb) · [Frozen protocol and historical results](conversation/HELDOUT.md) |
| Dialogue state | [Historical DST.1 comparisons](dialogue_state/comparison.ipynb) | [DST.1 report](dialogue_state/REPORT.md) · [DST.2A audit and review gate](dialogue_state_v2/REVIEW_GATE.md) |
| Model size | [CPU and GPU accuracy, latency and memory](model_size/review.ipynb) | [Report and resource measurements](model_size/REPORT.md) · [Shell runner](model_size/run.sh) |
| Notes extraction | [Text parser and vision pilot](notes_extraction/review.ipynb) | [Protocol and CLI](notes_extraction/README.md) · [Python evaluator](notes_extraction/evaluate.py) |
| PM SFT | [TinyLlama and QLoRA](pm_sft/review.ipynb) | [Dataset, train and evaluation protocol](pm_sft/README.md) · [Benchmark](pm_sft/BENCHMARK.md) |
| Teacher qualification | [Qwen 4B and 9B](teacher_qualification/review.ipynb) | [Phase 2A protocol and CLI](teacher_qualification/README.md) |
| Teacher decomposition | [Single call, model review and Python validation](teacher_decomposition/review.ipynb) | [Phase 2A.1 protocol and CLI](teacher_decomposition/README.md) · [Freeze](teacher_decomposition/freeze.v1.json) |
| Dataset acquisition | [Phase 2B provenance and coverage](dataset_acquisition/review.ipynb) | [Pilot builder, validation and blind annotation protocol](dataset_acquisition/README.md) |
| Semantic specialization | [SS.1 scope and archived-output check](semantic_specialization/review.ipynb) | [Hidden states](semantic_specialization/inspect_model.ipynb) · [SwiGLU intervention](semantic_specialization/interventions.ipynb) · [CUDA setup](semantic_specialization/README.md) |

## Running the original experiments

The original fit commands are documented for historical reproducibility. During the academic freeze, use the review notebooks and archived reports to inspect the measured results.

Choose the environment described by the topic's protocol. Use one PyTorch build per environment. The CUDA option targets Windows x86-64 and needs a driver compatible with CUDA 13.2.

```powershell
# Lightweight research commands
uv sync --locked --extra research

# CPU experiments, including temporal modeling and knowledge tracing
uv sync --locked --extra experiments --extra cpu

# Windows CUDA experiments, including PM SFT and SS.1
uv sync --locked --extra notebooks --extra experiments --extra cuda
```

Add `--extra notebooks` to a CPU or lightweight setup if you also want a notebook kernel. The existing `.py` files remain importable. Some existing command and test notebooks also back Python imports and `python -m experiments.…` through their `module`-tagged cells. Keep those tags and the raw CLI cells intact. In command notebooks, set `arguments = ["--help"]` to inspect options before launching a run.

Use an explicit new output directory for reproduction where the topic supports it. Follow each protocol's selection, source fingerprint, holdout, and replay rules. Historical results stay tied to their recorded environment and source hashes. A seal created before the notebook migration or lockfile update may require the original checkout and environment. Reports remain available even when the raw datasets, weights or run directories were intentionally kept local.

## Offline regression checks

```powershell
uv run --locked --offline --extra research python -m pytest tests/ -q
uv run --locked --offline --extra research python -m pytest experiments/router experiments/forgetting_curve -q
```

These commands use the installed environment and synthetic fixtures. Add `--extra dashboard` to the application command if dashboard dependencies are installed and you want it to include the Streamlit rendering test. The other experiment guides list their targeted test commands and prerequisites.
