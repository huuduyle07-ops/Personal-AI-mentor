# HOTFIX.2 semantic fallback verification

The hotfix was developed on `develop` at base revision `20cafc3e3f1542957f2aa691ecf2f1c795f60ab0`, with HOTFIX.1 already in the working tree. The comparison uses independently authored scenarios with synthetic SQLite, a fixed KST clock, and mocked Discord delivery. The local-model run sends only those synthetic inputs to loopback Ollama. The frozen research replays and scores are outside this comparison.

## Local backend

Ollama 0.40.19 served `qwen3:1.7b` on `127.0.0.1:11434`. The installed model digest was `8f68893c685c3ddff2aa3fffce2aa60a30bb2da65ca488b61fff134a4d1730e7` (1,359,293,444 bytes). The initial automatic-runner structured probe exceeded 55 seconds. A separate CPU-only short prompt then completed in 6.38 seconds, including 6.04 seconds of model loading. The paired comparison and demo use the CPU configuration below.

PM treats the model output as a candidate. Exact amounts can come from the original utterance when the model omits them. Conflicting amounts or dates are rejected, and a target with no evidenced day stays incomplete. Changed plans and pending state invalidate in-flight state-dependent interpretations. Progress replies use SQLite facts, and numbered confirmation remains the only way to approve a plan change in this mode.

## Paired comparison

Both modes received the same 27 independently authored scenarios and 35 delivered or replayed turns. Grounding is scored on the 23 turns with an expected date, duration, or plan or report effect. The model-call count covers classification. End-to-end latency covers the handler and mocked Discord delivery, including a second Ollama call when PM generates a chat reply.

| Measure | A · Deterministic only | B · With local Qwen |
| --- | ---: | ---: |
| Resolved scenarios | 7/27 | 26/27 |
| Correct intent | 14/35 | 34/35 |
| Correct grounded slots | 1/23 | 22/23 |
| Correct substantive reply | 11/35 | 34/35 |
| Incorrect proposals | 0 | 0 |
| Unauthorized plan or report mutations | 0 | 0 |
| Semantic classification calls | 0/35 | 22/35 |
| Median end-to-end latency | 3.86 ms | 1,050.72 ms |
| 95th-percentile end-to-end latency | 5.93 ms | 4,617.11 ms |
| Maximum end-to-end latency | 13.97 ms | 4,631.24 ms |

All four reported phrasings reached the intended read-only path with local Qwen. Each reply displayed the seeded 25-minute report and 90-minute target. “Did I reach my goal today?” also received an explicit answer that the target had not been reached.

The initial real-model run resolved 19/27 scenarios. Omitted numeric slots, unsupported date claims, and incorrect labels triggered clarification. The final adjustments let deterministic evidence supply a single exact amount the model omitted, keep a missing date open, constrain each candidate's allowed scope, and give the model examples of completed reports, transfers, and contextual turns. The [failure log](HOTFIX_2_FAILURES.json) records every failed turn in both actual runs and both modes, including the observed replies and SQLite effects. Simulated connection failure and timeout both returned the relevant `/summary` alternative, while the deterministic status query still worked and the plan and reports stayed unchanged.

The one unresolved final case was “For the current KST day, please.” PM had retained 46 minutes in a pending target request, but the model failed to interpret the follow-up as its date. PM offered generic help, created no proposal, and left the target at 90. A literal “today” can complete that slot. The measured gains are confined to these scenarios and this installed model. Multilingual quantity forms remain bounded, and CPU inference adds latency.

The full application regression suite passed all 416 tests on Windows with Python 3.11.9. Its one warning was the existing Discord.py `audioop` deprecation. Verification ran Windows asyncio outside the workspace sandbox for local loopback.

## Startup and demo

From the repository root in PowerShell, with the locked dependencies installed, check that `ollama list` shows `qwen3:1.7b`. Use `ollama pull qwen3:1.7b` if the tag is absent. Start `ollama serve` in a separate terminal if the Ollama service is down. The following commands start the terminal demo with a disposable database.

```powershell
$env:PYTHON_DOTENV_DISABLED = '1'
$env:PYTHONUTF8 = '1'
$env:OLLAMA_SEMANTIC_ENABLED = 'true'
$env:OLLAMA_ENABLED = 'true'
$env:OLLAMA_URL = 'http://127.0.0.1:11434'
$env:OLLAMA_MODEL = 'qwen3:1.7b'
$env:OLLAMA_TIMEOUT = '30'
$env:OLLAMA_CPU_ONLY = 'true'
$demoDb = Join-Path ([System.IO.Path]::GetTempPath()) ('pm-hotfix2-' + [guid]::NewGuid() + '.db')
& .venv/Scripts/python.exe -B chat.py --db $demoDb --user 101
```

For parser-only comparison, set `OLLAMA_ENABLED=false` and keep `OLLAMA_SEMANTIC_ENABLED=true`. The second flag selects the hotfix parser, safety gates, and local help in both modes. With both flags false, the existing deterministic-only configuration is available. With just `OLLAMA_ENABLED=true`, the existing optional Ollama behavior remains available.

The following walkthrough passed using two actual terminal processes, the installed local model, and the same synthetic database. Complete it on one KST day within the proposal window.

| Input | Observed outcome |
| --- | --- |
| `/setgoal Korean 90` | Saved the recurring 90-minute goal. |
| `Show me the report today` and `Show me today's summary` | Both showed the 90-minute target and that no total had been reported for December 2. |
| `Could you cap my study goal at 30 minutes for today?` | Displayed proposal `#1` to change 90 to 30 minutes. |
| `/quit`, restart with the same command and database, then `yes` | Proposal `#1` stayed pending and PM still asked for `approve #1`. |
| `approve #1` | Approved the proposal and set December 2 to 30 minutes. |
| `I studied for 20 minutes today` | Recorded 20 self-reported minutes. |
| `How much have I studied today?` and `Did I reach my goal today?` | Both showed 20 of 30 minutes, and the reply said the daily target had not been reached. |
| `quiz me` | Asked for the English meaning of `물`. |

SQLite held a daily target of 30, an original target of 90, one reported total of 20, approved proposal `#1`, and pending quiz `#1`.

Run the full application suite and the paired comparison from the repository root. The report records each failed check along with the observed reply, inferred intent, SQLite effects, and elapsed time.

```powershell
$env:PYTHONUTF8 = '1'
& .venv/Scripts/python.exe -B -m pytest tests/ -q -rs
$comparison = Join-Path ([System.IO.Path]::GetTempPath()) 'pm-hotfix2-comparison.json'
& .venv/Scripts/python.exe -B tests/test_hotfix_semantic.py --backend local --cpu-only --timeout 30 --output $comparison
```
