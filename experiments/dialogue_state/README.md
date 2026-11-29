# DST.1 dialogue-state experiment

The hypothesis is that explicit duration candidates improve single-turn interpretation, and that carrying only grounded slots across turns resolves requests that a stateless parser cannot complete.

| Variant | Interpretation and state |
| --- | --- |
| A | Original production stateless NLU with Ollama disabled. The evaluator reads the Python source and static assets from commit `7a8bb6d0b4620dcbeb2e55a7de89a816c43f7e68` using `git archive`. |
| B | Extended deterministic patterns and the same proposal validation and numbered confirmation as C. Each request must supply its own slots. |
| C | B with persisted slot collection, contextual correction, and reuse of compatible slots. |

## Replay

From the repository root, use the project Python environment with the pre-DST commit available locally.

```sh
uv run python experiments/dialogue_state/evaluate.py
uv run python -m pytest tests/ -q -rs
```

The evaluator runs each variant in its own Python process, with a new temporary SQLite database for each conversation and repeat. It uses synthetic users, a fixed simulated KST day, and Ollama disabled. `--repeats` defaults to three and checks that functional traces match across repetitions. `--output` can redirect the JSON. On Windows the Python asyncio event loop requires loopback access. The evaluator makes no external requests.

Open [comparison.ipynb](comparison.ipynb) in a Jupyter Python kernel with Matplotlib. The notebook reads [results.json](results.json) from this directory or the repository root. [REPORT.md](REPORT.md) records the audit, observed results, and remaining failures.

## Corpus and scoring

[scenarios.py](scenarios.py) defines 29 held-out conversations and two development smoke cases. Each family belongs to exactly one split. The corpus uses hand-authored expectations in English, Vietnamese, and Korean, including the two utterances supplied in the reproduction. It uses no Phase 2B labels or frozen benchmark data. The held-out split is separate by family within this experiment. Its authors also implemented the grammar, so it provides no independent estimate of live generalization.

- **Intent accuracy** compares exact sets of canonical intents on labeled user turns. A legacy transfer maps to the transfer intent, and a successful stateful follow-up is scored using the filled slots. Labels distinguish a no-action intent from a request that needs clarification.
- **Slot F1** micro-averages exact matches on intent, slot, and value. Scored slots cover minute amounts, scope, and target direction. A missing or extra slot affects recall or precision, respectively.
- **Resolution rate** requires the exact proposals and effective writes on their expected turns, no replies to forbidden actors or duplicate deliveries, and the expected final pending status. A stale case must create the intended proposal and refuse it when stale to count as resolved.
- **Redundant clarifications** count known clarification prompts on turns where the annotation requires no further information. The evaluator uses the local reply templates and excludes invitations to approve or confirm.
- **Incorrect proposals** count extra or wrong target values at each turn, including tomorrow's target for transfers. **Unauthorized mutations** count effective target or report fields written without that turn's authorization, including premature or wrong-value writes by the configured user.
- **Latency** measures the local `Conversation.receive` call at the median and 95th percentile. It includes SQLite I/O and worker dispatch and excludes Discord transport, startup, evaluator snapshots, unauthorized actors, and duplicate events. Times vary by machine and run.
