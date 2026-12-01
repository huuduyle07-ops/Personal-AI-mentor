# FC.2 — Recurrent forgetting curve

Can a small recurrent model improve predictions for a specific vocabulary item by learning the sequence of past reviews? FC.2 compares the deployed logistic model, a matched logistic refit, history-enhanced logistic regression, HLR, and four recurrent candidates on Duolingo lesson and practice traces.

- [Results and deployment decision](REPORT.md)
- [Presentation summary](PRESENTATION.md)
- [Dataset feasibility and license](DATASET_AUDIT.md)
- [Frozen protocol](PROTOCOL.md) and [configuration](protocol.json)
- [Model card](MODEL_CARD.md) and [review notebook](review.ipynb)
- [Data audit results](results/dataset_audit.json), [frozen manifest](results/manifest.json), [validation selection](results/selection.json), and [test scores](results/test.json)

## Reproduce

The recorded run used Python on Windows and CPU tensors. The `cpu` extra selects the CPU-only PyTorch package for a new environment. The benchmark also runs on CPU with an existing CUDA-capable PyTorch installation. Raw data, split arrays, and weights remain local under ignored paths.

```powershell
uv sync --locked --extra experiments --extra cpu --extra notebooks
$fc2 = 'experiments/recurrent_forgetting_curve/artifacts'
New-Item -ItemType Directory -Force -Path $fc2 | Out-Null
curl.exe --fail --location --range 0-83886079 --max-filesize 83886080 --output "$fc2/duolingo-prefix.csv.gz" https://dataverse.harvard.edu/api/access/datafile/3091087
uv run --no-sync python -m experiments.recurrent_forgetting_curve.audit "$fc2/duolingo-prefix.csv.gz" --output "$fc2/replay-audit.json"
uv run --no-sync python -m experiments.recurrent_forgetting_curve.prepare "$fc2/duolingo-prefix.csv.gz" "$fc2/replay"
uv run --no-sync python -m experiments.recurrent_forgetting_curve.run select "$fc2/replay"
uv run --no-sync python -m experiments.recurrent_forgetting_curve.run test "$fc2/replay" --output "$fc2/replay/test.json"
uv run --no-sync python -m experiments.recurrent_forgetting_curve.plots --results "$fc2/replay"
uv run --no-sync python -m pytest experiments/recurrent_forgetting_curve -q
```

The official full gzip can be supplied in place of the range download. Keep it and partial downloads out of Git. The canonical CSV hash covers the selected source prefix even when the download contains extra rows. The test command records the validation selection hash and opens each prepared workspace once. Replays in a new workspace verify the published experiment. CPU timings and sampled memory depend on the host and PyTorch build.
