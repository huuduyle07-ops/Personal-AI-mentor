# DST.2 independent evaluation and lightweight decision models

DST.2A review-gate work is complete on `develop`. The audit explains how benchmark construction, coverage and scoring affected the historical evaluation. The review gate records the audited Git revision, freeze verification, evaluator tests and later prerequisites. [Audit](AUDIT.md) · [Historical results](REPORT.md) · [Review gate](REVIEW_GATE.md)

For later independent authoring, share only the [detached author handoff](dst2-author-handoff.zip). The evaluator and custodian use the [protocol](PROTOCOL.md). The [model card](MODEL_CARD.md) describes the candidates proposed for DST.2B.

## Reproduce DST.2A

From the repository root, use the environment recorded in the [freeze manifest](DST1_FREEZE.json). The commands verify the archive against the manifest and run from freshly extracted sources and temporary databases. `replay` requires a new output path. Windows Python asyncio uses a local loopback socket even with Discord delivery mocked and Ollama disabled.

```powershell
& .venv/Scripts/python.exe -I -B experiments/dialogue_state_v2/audit_replay.py verify
& .venv/Scripts/python.exe -B -m experiments.dialogue_state_v2.verify_dst1_revision
& .venv/Scripts/python.exe -I -B experiments/dialogue_state_v2/audit_replay.py test
& .venv/Scripts/python.exe -I -B experiments/dialogue_state_v2/audit_replay.py replay --output experiments/dialogue_state_v2/dst2a-reproduction.json
```

The [archive](dst1-baseline.zip) contains `pre_dst` for the original stateless source and `dst1` for the audited working-tree files. The latter includes the original historical corpus, results, evaluator and notebook. The [`dst2a-results.json` replay](dst2a-results.json) records the original trace comparison, known regressions, coverage audit and scorer verification. Use the [known regression fixture](known_regressions.json) for disclosed cases and keep it outside the blind authoring packet.

The audit-time `--worktree` option also checks the 70 frozen files in the checkout for exact byte equality. The academic documentation update changes the frozen root README in the current worktree. The default verifier checks the reconstructed Git blobs through the bundle. [Academic freeze manifest](../../docs/PROJECT_FREEZE.md)
