# RELEASE.FREEZE.1 manifest

Prepared November 29, 2026 in Asia/Seoul for the November 30, 2026 development deadline. The DST.2A review gate is provisionally accepted. DST.2B and DST.2C are on hold until after the academic submission. This manifest records a local academic evidence package. This was a documentation and evidence freeze.

## Revision and scope

| Item | Recorded identity |
| --- | --- |
| Application and research source tested | `20cafc3e3f1542957f2aa691ecf2f1c795f60ab0` on `develop`. The working tree was clean at the start of verification. |
| Audited DST.1 reconstructed commit | `540b6ff01943ab5cca1cf9995499977fd9273873` |
| Annotated tag object | `dst1-audited` → `b9c8a3db2e099f07fc0d70158d6d0432c326a49c` |
| Reconstructed commit parent and archived pre-DST source | `7a8bb6d0b4620dcbeb2e55a7de89a816c43f7e68` |
| Historical DST.1 run | The exact original revision and full runtime were unrecorded. The tag identifies the reconstructed audited snapshot. |
| Academic package | Tested source revision plus the working-tree documentation and notebook edits. The package is uncommitted. |

Package entry points are [research summary and publication tables](RESEARCH_SUMMARY.md), [experiment inventory](EXPERIMENT_MATRIX.md), [known limitations](KNOWN_LIMITATIONS.md), [demo guide](DEMO_GUIDE.md), and [figure notebook](RESEARCH_FIGURES.ipynb). English, Korean, Vietnamese and Indonesian READMEs and research roadmaps were checked and updated with the same freeze status, the distinction between DST and teacher-data phases, and the archived negative results. The experiment index links to the freeze and both dialogue reports. The architecture drafts remain historical proposals. [README](../README.md) · [Roadmap](RESEARCH_ROADMAP.md) · [Experiment index](../experiments/README.md)

The package contains paper-facing aggregates from synthetic cases and published research sources. Personal history and live databases, dotenv values, credentials, local run logs, ignored raw datasets and model outputs are outside the academic package. The repository's historical personal-history artifact is also outside the package. The figures read only committed, selected aggregate sources. The research benchmarks were audited from existing results. Current execution covered regression, artifact verification, historical replay, a synthetic demo and figure rendering.

## Verification environment

Windows x64 `10.0.26300`, AMD64, Intel64 Family 6 Model 154 Stepping 3, 12 logical CPUs. CPython `3.11.9` (MSC v.1929), SQLite `3.46.0`, Git `2.55.0.windows.3`, uv `0.11.29`, app package version `0.1.0`. The direct `.venv` interpreter was used for verification. Ollama was disabled and Discord delivery mocked. No GPU or live model was used for verification.

| Scope | Exact installed versions used or present |
| --- | --- |
| Application and test | `aiohttp==3.14.5`, `discord.py==2.7.1`, `python-dotenv==1.2.4`, `pytest==9.2.0`, `tzdata==2026.6` |
| Optional application coverage | `numpy==2.4.6`, `scikit-learn==1.9.1`, `scipy==1.17.1`, `streamlit==1.67.0`, `faster-whisper==1.2.1` |
| Schema and figures | `jsonschema==4.26.0`, `matplotlib==3.11.2`, `ipykernel==7.4.0`, `jupyter_client==8.10.0`, `ipython==9.19.1` |
| Other research packages present | `torch==2.15.0+cu132`, `transformers==5.24.1`, `peft==0.22.0`, `accelerate==1.16.0`, `bitsandbytes==0.50.2`, `pyarrow==23.0.1`, `psutil==7.2.2` |

All 119 installed distribution names and versions matched `runtime.installed_distributions` in [DST1_FREEZE.json](../experiments/dialogue_state_v2/DST1_FREEZE.json) exactly. That object is the full resolved runtime inventory for these runs. The tested `uv.lock` raw SHA-256 is `0c06bc6f09297b0f4bd883969ebcb995eb4639833b84d7bc6fcebb29187bb9d6`. [Lockfile](../uv.lock)

The separate default CI dependency profile was resolved offline from the same lockfile with Python `3.11.9`, SQLite `3.46.0` and no extras. Its 18 installed distributions were `aiohappyeyeballs==2.7.1`, `aiohttp==3.14.5`, `aiosignal==1.4.0`, `attrs==26.1.0`, `colorama==0.4.6`, `discord.py==2.7.1`, `frozenlist==1.8.0`, `idna==3.20`, `iniconfig==2.3.1`, `multidict==7.2.1`, `packaging==26.3`, `pluggy==1.7.0`, `propcache==0.5.4`, `Pygments==2.21.0`, `pytest==9.2.0`, `python-dotenv==1.2.4`, `typing_extensions==4.16.0` and `yarl==1.25.1`.

The archived temporal and SLAM runs report PyTorch `2.15.0+cpu`, NumPy `2.4.6` and scikit-learn `1.9.1` on Windows. The PM SFT benchmark reports Python `3.12.10`, Torch `2.15.0+cu132`, Transformers `5.22.0` and PEFT `0.22.0`. The teacher qualification run used Ollama `0.40.17` and the decomposition run `0.40.18`. The model-size benchmark used Apple Silicon CPU and Metal runs. Refer to the source reports for each run's hardware, checkpoint and inference settings. [Temporal environment](../experiments/decision_model/results/results.json) · [SLAM environment](../experiments/knowledge_tracing/results/results.json) · [SFT](../experiments/pm_sft/BENCHMARK.md) · [Qualification](../experiments/teacher_qualification/BENCHMARK.md) · [Decomposition](../experiments/teacher_decomposition/BENCHMARK.md) · [Model size](../experiments/model_size/REPORT.md)

## Actual test and verification results

| Check | Result in this freeze |
| --- | --- |
| Application test target with research and dashboard extras | **379 passed, 0 failed, 0 skipped, 1 warning**, 27.62 s. Exit 0. |
| Application test target with default locked CI dependencies on Windows | **376 passed, 0 failed, 3 skipped, 1 warning**, 9.65 s. Exit 0. Two skips were Streamlit app tests (`tests/test_dashboard.py` lines 170 and 191). One skip was the optional scikit-learn router test (`tests/test_experiment.py` line 20). |
| Frozen extracted DST.1 application suite | **379 passed, 0 failed, 0 skipped, 1 warning**, 11.57 s. Exit 0. Newly extracted source and temporary synthetic stores. |
| DST.2A scorer integrity | **15 passed, 0 failed, 0 skipped, 0 warnings**, 1.43 s. Exit 0. Controlled defects include suppressed answers and unauthorized same-value writes. |
| DST.1 archive, bundle and Git reconstruction | Verified 98 ZIP members, 70 reconstructed DST.1 blobs and 28 pre-DST entries. All 70 worktree files matched before the documentation edits. A post-edit check verified the archive and Git blobs. The only DST.1 worktree hash difference after the academic package was added is `README.md`. |
| DST.2A detached author handoff | ZIP held exactly `BEHAVIOR.md`, `dataset.schema.json` and `DATASET_CARD.md`, each matching the corresponding source bytes. Draft 2020-12 metaschema check passed. The 38 in-memory acceptance/rejection checks are recorded in the earlier gate report. |
| DST.2A historical trace replay | Exit 0 with exact frozen-runtime match. Zero case trace differences for A, B and C, including the two development conversations. Non-timing metrics and all other audit sections matched the archived DST.2A result. The fresh output digest is `0edff9a28fa85c43ba6c9ff30cf9db69c7b8a174efade6d344e870b56ec89ca4`. Timing values vary. |
| Conversation corpus and Python source | Both v1 and v2 frozen corpus checksums matched their Git bytes. All 74 tracked Python sources parsed. |
| Terminal demo | Passed on a fresh synthetic SQLite store. Verified restart, idempotent repeat approval, today's self-report of 20 minutes, effective targets 20/40/30 for today/tomorrow/later, and a separate quiz verification. |
| Figures | All six code cells executed from the repository root and `docs`. Eleven figures rendered each time. A Jupyter kernel also displayed all eleven and issued a TCP encryption warning for the local connection. PNG/SVG outputs used for verification are temporary. |

The one warning in each application suite was `DeprecationWarning: 'audioop' is deprecated and slated for removal in Python 3.13`, from `discord/player.py:30`. The default environment setup also reported that uv used file copies after a hardlink attempt failed. Initial sandbox runs stalled when Windows asyncio attempted to open its loopback connection. A socket probe returned `WinError 10013`. The completed runs used escalation for local loopback, with synthetic SQLite and mocked external integration. Linux CI and a live Discord/Ollama session were outside the freeze run. [CI workflow](../.github/workflows/ci.yml) · [DST.2A review gate](../experiments/dialogue_state_v2/REVIEW_GATE.md)

The full suites exercised the existing optional router round-trip test. It fits and reloads a tiny synthetic fixture under pytest's temporary directory. The default CI dependency profile skipped that test. The research results and package models are the existing archived ones. [Router regression fixture](../tests/test_experiment.py)

From the repository root in Windows PowerShell with the recorded environment installed:

```powershell
$env:OLLAMA_ENABLED = 'false'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
& .venv/Scripts/python.exe -B -m pytest tests/ -q -ra -p no:cacheprovider
& .venv/Scripts/python.exe -I -B experiments/dialogue_state_v2/audit_replay.py verify
& .venv/Scripts/python.exe -B -m experiments.dialogue_state_v2.verify_dst1_revision
& .venv/Scripts/python.exe -I -B experiments/dialogue_state_v2/audit_replay.py test
& .venv/Scripts/python.exe -B -m pytest experiments/dialogue_state_v2/test_evaluator_integrity.py -q -ra
$replay = Join-Path ([System.IO.Path]::GetTempPath()) ('pm-dst2a-' + [guid]::NewGuid() + '.json')
& .venv/Scripts/python.exe -I -B experiments/dialogue_state_v2/audit_replay.py replay --output $replay
```

Use the verifier's `--worktree` check for the byte-for-byte archived worktree, or verify the bundle without that flag when reading the documentation overlay. The archive commands extract their own temporary copy. [Replay instructions](../experiments/dialogue_state_v2/README.md#reproduce-dst2a)

For the default CI dependency profile, sync the base lockfile without extras in a fresh environment and run the application test target above. The freeze used `uv sync --locked --offline` with an already populated cache and an isolated `UV_PROJECT_ENVIRONMENT`.

## DST artifact fingerprints

SHA-256 digests here are for the bytes as verified in the freeze environment. The archive and artifact files were preserved.

| Evidence | SHA-256 |
| --- | --- |
| [DST.1 freeze ZIP](../experiments/dialogue_state_v2/dst1-baseline.zip) | `311373063ec2afcb72f82c80823d137b00282fb1483fde9a603f2b7f579c836c` |
| [DST.1 freeze manifest](../experiments/dialogue_state_v2/DST1_FREEZE.json) | `145fd01176a47bc80042421e9501668f55d68ef9f0411a2ed82dc9f9cff36a85` |
| [DST.1 Git bundle](../experiments/dialogue_state_v2/dst1-audited.bundle) | `7e1b55846feab39a7d85a63b79bdfae9974302844b08ca2f40c98c8db736d691` |
| [DST.1 historical scores](../experiments/dialogue_state/results.json) | `03573df3e1122f0b1a6a78c2820fea1c05f16cda758cc9b55b22048b755d66f9` |
| [DST.2A detached author ZIP](../experiments/dialogue_state_v2/dst2-author-handoff.zip) | `5ac8ecea16bf8941b8207edd59c8f3fd44a784334308f776b0dcf77af11def8c` |
| [DST.2A archived audit results](../experiments/dialogue_state_v2/dst2a-results.json) | `8c8500347920baa810677d589f34a88c26f833cb36fe82939ed2bc7e1537b49c` |
| [Known regression fixture](../experiments/dialogue_state_v2/known_regressions.json) | `87fd5d3271ab368f67bd5eff1bae8f2724c344115453efcce14b46ff66c23043` |
| [Production recall weights](../models/recall_model.json) | `b6283e1c31ee40adcd46812e31cd540b3bd5fb98e57a0b6d408e29cd70ab49d4` |

## Committed research evidence

The exact Git revision identifies companion configs, result variants, reports, schemas and corpus files listed in the [experiment inventory](EXPERIMENT_MATRIX.md) and [notebook index](../experiments/README.md). The following SHA-256 values use committed Git bytes, so Windows checkout newline conversion can affect filesystem checks of text files.

| Evidence | SHA-256 |
| --- | --- |
| [Router seed 42](../experiments/router/results_seed42.json) | `2f2df7dc068740d0697eb3472dbb6f0676a5849d3974d3cfb6318bf26edcd53e` |
| [Router audit](../experiments/router/audit_results.json) | `9bafe19d7c37fcaafa69f1b22025fe012d1de8c9f1a00aebc9979a35c2606e09` |
| [Temporal results](../experiments/decision_model/results/results.json) | `3484837724633e75b87ea39bce690a5940579d983d5d8c2f11919a641f150c17` |
| [Knowledge-tracing results](../experiments/knowledge_tracing/results/results.json) | `39f5205129986e9d3a6e511e5e15573df4313789bca30251b194f094378bb895` |
| [Forgetting-curve results](../experiments/forgetting_curve/results/results.json) | `e65f23f0f83f669cddccdc7286d11543c61a7fc5b2210332ae3332370a030c61` |
| [Classic recall results](../experiments/forgetting_curve/results/classic_test.json) | `975042001b60b2efeca942d0f973a4f846ffef437c67375424a698551d1ca448` |
| [Synthetic personalization results](../experiments/personalization/results/test.json) | `765709ed49a6baffd50d963f1f5373ed88358a59526a96dc405de11ee2914d9d` |
| [Bandit test results](../experiments/checkin_bandit/results/test.json) | `33811ca410c24259c9b583d2cd697a4b033a15c1d401a30718b8e002296cdec2` |
| [DM development corpus](../experiments/conversation/scenarios.jsonl) | `1c1bb278de6f3ceb95a17d62fc99802f59ffb6fd1e17eeaba320c7bf547dbbe9` |
| [Conversation holdout v1](../experiments/conversation/heldout.jsonl) | `5575f809586cdb68e1095b596b69a92ea83773aec9b5c3898c8bf85cea4b2928` |
| [Conversation holdout v2](../experiments/conversation/heldout_v2.jsonl) | `38ba6eea42c760ba6a32a151cc2b61c47fb7d54ff47623a24301480661bc0f36` |
| [Model-size report](../experiments/model_size/REPORT.md) | `dfbff997b15660cae94e282ee1927ac613066c7954db490fa5fd98374d2af926` |
| [Note extraction text holdout](../experiments/notes_extraction/results_heldout.json) | `26575f6465de329dd1a1911b54da227e2c02cc8fc21154a04481b573eee792c5` |
| [Note extraction vision pilot](../experiments/notes_extraction/results_images.json) | `9ec046714c31338eeec0bf408e8f242aa228fba82be53d1f04b78281c18eb7c4` |
| [PM SFT report](../experiments/pm_sft/BENCHMARK.md) | `8dded8b3af498b86639a882b319bba9d7975c0d3bd15bcc409bfbe57bcde5ee9` |
| [Teacher qualification report](../experiments/teacher_qualification/BENCHMARK.md) | `6ef377b4a00c809f201e5660d440e468d70c2c45406bf11c6cd5337ba2f8f98b` |
| [Teacher decomposition report](../experiments/teacher_decomposition/BENCHMARK.md) | `4b81b5b50c195a4c5d86bb3d96a5553fafa75b9c7a0654cb7d842418fc86254f` |
| [Teacher decomposition freeze](../experiments/teacher_decomposition/freeze.v1.json) | `cbec2a02bed87b34ff17b9e3d33f6e75eb6855c0d8e41488df62798fa7dca595` |
| [Data acquisition coverage](../experiments/dataset_acquisition/pilot/validation.json) | `10f498bff020b0dae2575180080c2c96422235450f3fb85da0e71eef21bb4d25` |
| [SS.1 archived review](../experiments/semantic_specialization/review.ipynb) | `547af615bd522635a1d687b2b7a54fd57eacfb47843048cd2e67c0e43a4fd046` |

The archived SFT, teacher qualification and decomposition reports are the portable evidence for those runs. Their detailed local manifests and metrics are Git-ignored and absent from a clean checkout. Temporal and SLAM have committed results and data/model provenance, while exact model replay additionally needs the historical selections, checkpoints and prepared data. Shared paper figures and the terminal demo use committed assets. [Temporal manifest](../experiments/decision_model/results/manifest.json) · [Temporal model selection](../experiments/decision_model/results/selection.json) · [SLAM provenance](../experiments/knowledge_tracing/results/provenance.json) · [SLAM verification](../experiments/knowledge_tracing/results/verification.json)

For local archival identification, the following existing files were present and hashed. These paths are relative to `experiments/`. The freeze package uses their committed summary reports.

| Local artifact | SHA-256 |
| --- | --- |
| `pm_sft/artifacts/dataset-sealed/manifest.json` | `fc8730d3265ee03ae53f7b94c8872b9d48ff3aa6b4a4838be99d8e8be98e4be5` |
| `pm_sft/artifacts/compare.json` | `e2a796edf71ff13f7ca80e284986729aa9f3b07172e01472e2f299595fafdf75` |
| `teacher_qualification/artifacts/phase2a-20261124-cuda/manifest.json` | `7ec597de166c56cce0b6d742c00a9a1854f906ac764d20d4c38e5b30f5db9d39` |
| `teacher_qualification/artifacts/phase2a-20261124-cuda/metrics.json` | `13d6a6873dc951d9bdbe91e9272fcad1b9b3f9e581159f950006c737ef043675` |
| `teacher_decomposition/artifacts/fresh-20261127/manifest.json` | `b6204eb6d4f3d1de614949fdaadf95e7bbafc78d4bc0924b7287e7e3f540ad4e` |
| `teacher_decomposition/artifacts/fresh-20261127/metrics.json` | `7d94f01c09a3f2fccf4786657257761bc84780e8021564bcb30eb2bdde866684` |
