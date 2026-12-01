# Reproducible academic demonstration

Use the terminal path for the main demo. It runs the existing conversation, recovery, quiz and SQLite code with a synthetic user and a fresh database. The freeze run completed this walkthrough on Windows with CPython 3.11.9 and Ollama disabled. [Environment and revision](PROJECT_FREEZE.md)

## Set up a fresh session

Use the audited source revision in the manifest and run from the repository root in PowerShell. Install locked dependencies before the offline session. A clean checkout needs the base environment for the terminal demo and the `notebooks` extra only for the figures.

```powershell
uv sync --locked --python 3.11.9
$env:PYTHON_DOTENV_DISABLED = '1'
$env:OLLAMA_ENABLED = 'false'
$env:PYTHONUTF8 = '1'
$demoDb = Join-Path ([System.IO.Path]::GetTempPath()) ('pm-academic-' + [guid]::NewGuid() + '.db')
if (Test-Path -LiteralPath $demoDb) { throw 'Choose an unused database path.' }
& .venv/Scripts/python.exe -B chat.py --db $demoDb --user 101
```

The explicit file and user arguments isolate the data from application defaults. Dotenv loading is disabled and the terminal path needs no Discord token, gateway connection or model. Windows Python uses a loopback socket for its local event loop. Complete both phases on the same Asia/Seoul calendar day and restart promptly, within the proposal window.

## Run the demo

| Step | Type in the terminal chat | Expected observation |
| --- | --- | --- |
| 1 | `/setgoal Korean 30`, then `/summary` | Recurring target 30 minutes. Today is unreported. |
| 2 | `I studied Korean for 20 minutes today, but I am tired and want to finish tomorrow.` | A draft names 20 self-reported minutes, tiredness and a proposal to move the remaining 10. `/summary` still shows no report and a 30-minute target. |
| 3 | `confirm #1`, then `/summary` | 20 self-reported minutes and a pending carryover proposal. Today still targets 30. In a fresh store both draft and proposal counters begin at 1. Use the numbers actually shown. |
| 4 | `/quit`, then rerun the same `chat.py --db $demoDb --user 101` command | `/summary` still shows 20/30 and the pending proposal. |
| 5 | `approve #1`, then `/summary` | Today is 20/20 and the original target remains 30. The proposal preview showed 40 for tomorrow. Repeating `approve #1` reports no pending proposal. |
| 6 | `/quiz`, then `/answer 1 water` | On this fresh deck the first prompt is the meaning of `물`. Use the displayed quiz ID. `/summary` now shows tested vocabulary as verified and keeps time as self-reported. |
| 7 | `/policy`, `/history`, then `/quit` | The LinUCB preview reports zero outcomes and cold-start silence. History records typed events for the synthetic session. |

The carryover example uses the legacy workflow. For the new DST.1 daily-target path, use the fixed-clock demo below to show numbered approval, interruption, restart, owner authorization and duplicate event handling.

### Verify the stored targets

After quitting, run this in the same PowerShell session and on the same KST day. The check opens only the named synthetic demo store.

```powershell
if (-not (Test-Path -LiteralPath $demoDb -PathType Leaf)) { throw 'Demo database is missing.' }
$env:FREEZE_DEMO_DATABASE = $demoDb
@'
import os
from datetime import timedelta
from core import GoalStore
from time_utils import now_kst

store = GoalStore(os.environ['FREEZE_DEMO_DATABASE'])
day = now_kst().date()
summaries = [store.summary(101, (day + timedelta(days=i)).isoformat()) for i in range(3)]
assert [row['target'] for row in summaries] == [20, 40, 30]
assert summaries[0]['minutes'] == 20
print('Verified synthetic targets today/tomorrow/later (20/40/30) and reported minutes (20).')
'@ | & .venv/Scripts/python.exe -B -
```

### Run dialogue and delivery checks at a fixed clock

These existing tests create and discard independent temporary SQLite databases. The first test covers interrupted restoration, restart and explicit approval. The second exercises the real private-message handler with simulated Discord transport and Korean messages. No gateway delivery occurs.

```powershell
& .venv/Scripts/python.exe -B -m pytest -q `
  tests/test_dialogue_state.py::test_live_restoration_restart_interrupt_replay_and_identity `
  tests/test_dialogue_state.py::test_discord_delivery_restart_and_duplicate_approval
```

### Show the historical replay and paper figures

Use the archived [DST.2A replay](../experiments/dialogue_state_v2/README.md#reproduce-dst2a) with a new output filename outside the historical evidence. The historical traces and scorer controls support an evaluation-method demonstration. [Freeze findings](PROJECT_FREEZE.md)

```powershell
uv sync --locked --python 3.11.9 --extra notebooks
```

Open [Research figures](RESEARCH_FIGURES.ipynb) in a Jupyter-compatible editor using the repository `.venv` kernel. Run all cells from the repository root or the `docs` directory. The cells read committed aggregate files and reports and use no application DB, external service or training run. [Publication tables](RESEARCH_SUMMARY.md#publication-tables)

For recordings and screenshots use only the synthetic session output. Keep the temporary database and replay output out of the submission. A new walkthrough should start with a new path. For a live Discord extension, the separate [DM guide](DISCORD_DM_DEMO.md) requires a configured test bot and test account and involves external message delivery. That extension was outside this freeze verification.
