# HOTFIX.1 verification

The baseline replay used `develop` at `20cafc3e3f1542957f2aa691ecf2f1c795f60ab0`. It ran the Discord `on_message` and scheduler entry points with mocked delivery, an isolated SQLite database, and Ollama disabled. The clock was fixed at December 2, 2026, 00:38 KST for the live-message replay.

## Baseline reproduction

| Input | Observed baseline reply |
| --- | --- |
| `Can we reduced my target to 30 minutes?` | Asked whether to record a daily total or move time to tomorrow. |
| `yep, reduce my target to 30 minutes today` | Said it could not identify a single study-time request. |
| `hi, how is the status today?` | Offered to log study time, check progress, or change the plan. |
| `maybe 20 minutes for today's target?` | Asked whether to record a daily total or move time to tomorrow. |
| `yes, today will be 20 minutes` | Asked whether to record a daily total or move time to tomorrow. |

The stored review day was December 1. The delivered message showed the 90-minute target under “Evening review (KST)” and asked “How did today go?” The replay left the target at 90 and created zero proposals or reports.

## Verified synthetic demo

| Input | Observed reply excerpt |
| --- | --- |
| `/setgoal Korean 90` | “Goal saved: Korean — 90 min/day” |
| `hi, how is the status today?` | “You haven't reported a total for Korean on 2026-12-02. The target is 90 minutes (originally 90).” |
| `Can we reduced my target to 30 minutes?` | “Which day is this for? Reply ‘today’ to specify today's target (KST).” |
| `yep, reduce my target to 30 minutes today` | “Proposal #1. Change today's target from 90 to 30 minutes?” The reply asks for `approve #1`. |
| `yes` after restart | “Proposal #1 is waiting.” |
| `approve #1` | “Proposal #1 approved.” |
| `How am I doing today?` | “The target is 30 minutes (originally 90).” |
| `I studied for 20 minutes today` | “Recorded 20 self-reported minutes for today.” |
| `How am I doing today?` | “You reported 20 minutes for Korean on 2026-12-02. The target is 30 minutes (originally 90).” |
| `quiz me` | “What does 물 mean in English? Just reply with the English meaning.” |

The target stayed at 90 minutes while proposal `#1` was pending. An unauthorized approval had no effect. After the authorized numbered approval, the proposal was `approved`, the daily target was 30, and the original and following day's targets were both 90. One report stored 20 minutes, and quiz `#1` was `pending`. Replaying the approval and report event IDs produced no extra reply or write.

The separate live-message replay also verified that `maybe 20 minutes for today's target?` supersedes a pending 30-minute proposal and creates proposal `#2` for 20. The next turn, `yes, today will be 20 minutes`, repeats the approval instructions for `#2`. The earlier `#1` is cancelled and the target stays at 90 until numbered approval.

The rollover check delivered “Evening review for 2026-12-01 (KST)” at 00:38 on December 2. The notification showed the 90-minute December 1 target and explained the current-day scope of writes. A request to reduce yesterday's target and a stale approval left both daily plans unchanged. A read-only query for yesterday still showed December 1.

## Regression results and limits

The full `tests/` suite passed all 406 tests on Windows with Python 3.11.9. Its one warning came from Discord.py importing the deprecated standard-library `audioop` module. The two-process terminal walkthrough also passed with a disposable SQLite database. Windows asyncio required local loopback outside the workspace sandbox during verification.

The deterministic grammar asks for clarification when wording or amounts leave multiple plausible actions. A target request without an established day asks for that day. Reports and target changes apply to the current KST plan, and carryover moves today's remaining time to tomorrow. This verification covers the reported failures and synthetic behavioral controls. It makes no generalization claim.

## Verify or restart the demo

From the repository root on `develop`, with the locked environment installed, run the fixed-clock Discord replay and application tests. Both commands use temporary databases and mocked external services. The first prints the demo replies and final database state.

```powershell
& .venv/Scripts/python.exe -B -m pytest -q -s tests/test_hotfix_pm.py::test_synthetic_demo
& .venv/Scripts/python.exe -B -m pytest tests/ -q
```

For a manually operated local demo, run the terminal client below. Keep the same PowerShell session and database path across the restart, and complete both phases on the same KST day within the 30-minute proposal window.

```powershell
$env:PYTHON_DOTENV_DISABLED = '1'
$env:OLLAMA_ENABLED = 'false'
$env:PYTHONUTF8 = '1'
$demoDb = Join-Path ([System.IO.Path]::GetTempPath()) ('pm-hotfix-' + [guid]::NewGuid() + '.db')
& .venv/Scripts/python.exe -B chat.py --db $demoDb --user 101
```

Enter `/setgoal Korean 90`, `hi, how is the status today?`, `Can we reduced my target to 30 minutes?`, and `yep, reduce my target to 30 minutes today`. Enter `/quit` once the numbered proposal appears. Restart with the same file and user.

```powershell
& .venv/Scripts/python.exe -B chat.py --db $demoDb --user 101
```

Enter the displayed numbered approval (for a fresh fixture, `approve #1`), then `How am I doing today?`, `I studied for 20 minutes today`, `How am I doing today?`, and `quiz me`. The status should show a 30-minute target, an original target of 90 minutes, and 20 self-reported minutes after the report. The quiz should ask for the meaning of `물`.
