# Experiment notebooks

Run these commands from the repository root. Every option uses the root `pyproject.toml`, `uv.lock`, and `.venv`.

```powershell
# Notebook kernel and lightweight experiments
uv sync --locked --extra notebooks --extra research

# All CPU experiments, including decision modeling and knowledge tracing
uv sync --locked --extra notebooks --extra experiments --extra cpu

# Windows x86-64 with an NVIDIA GPU, including PM SFT and model inspection
uv sync --locked --extra notebooks --extra experiments --extra cuda
```

Choose one command. The CPU and CUDA options install different PyTorch builds into the same environment. The CUDA option requires a driver compatible with CUDA 13.2.

Open a notebook with the repository’s `.venv` as its Python kernel. The interpreter is `.venv/Scripts/python.exe` on Windows and `.venv/bin/python` on Unix. Start the kernel in the repo or a notebook’s folder. Run the setup and definition cells, then set `arguments` in the run cell. Use `["--help"]` to list options. Test notebooks have a run cell that invokes pytest.

The notebooks are the source for existing `python -m experiments.…` commands and Python imports. Keep the `module` tag on shared Python cells. The raw cell in each command notebook holds the terminal entry point, and the final run cell lets you choose when to launch it.

Run the application and experiment tests using the shared CPU environment.

```powershell
uv run --locked --extra experiments --extra cpu python -m pytest -q
```

| Experiment | Entry notebooks |
| --- | --- |
| Conversation | [Evaluate](conversation/evaluate.ipynb) |
| Dataset acquisition | [Pilot](dataset_acquisition/pilot.ipynb), [suggestions](dataset_acquisition/suggestions.ipynb) |
| Decision model | [Prepare](decision_model/prepare.ipynb), [train](decision_model/train.ipynb), [evaluate](decision_model/evaluate.ipynb) |
| Knowledge tracing | [Benchmark](knowledge_tracing/benchmark.ipynb) |
| PM SFT | [Dataset](pm_sft/dataset.ipynb), [train](pm_sft/train.ipynb), [evaluate](pm_sft/evaluate.ipynb) |
| Router | [Run](router/run.ipynb), [audit](router/audit.ipynb) |
| Semantic specialization | [Inspect model](semantic_specialization/inspect_model.ipynb) |
| Teacher decomposition | [References](teacher_decomposition/references.ipynb), [run](teacher_decomposition/run.ipynb), [evaluate](teacher_decomposition/evaluate.ipynb) |
| Teacher qualification | [Run](teacher_qualification/run.ipynb), [evaluate](teacher_qualification/evaluate.ipynb) |
