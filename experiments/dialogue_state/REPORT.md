# DST.1 evaluation report

## Production audit

| Existing component | Reuse |
| --- | --- |
| `dm_intents.py`, `llm_adapter.py` | The existing exact grammar, literal controls, model schema, and numeric evidence check still handle their existing routes. The extended candidates have a separate deterministic path and add no model calls or schema permissions. |
| `conversation.py`, `dm_replies.py` | The configured-user gate and current KST day check precede dispatch. Inside the existing SQLite transaction, the Discord receipt deduplicates state transitions and proposal creation. Existing revision-checked drafts handle newly recognized completed totals. |
| `core.py`, `memory.py` | The stored dialogue uses one additive SQLite row per user. It contains the operation, grounded slots, day, plan revision, recurring-goal revision, expiry, and proposal ID when available. Missing fields are derived from those slots and the report prerequisite. The dialogue row and receipts contain no message text. |
| `recovery.py` | The existing proposal and resolution transaction handles explicit daily targets. The proposed absolute value is stored at proposal time. Numbered approval checks owner, day, pending status, expiry, and revision before applying it. Transfer approval also checks the report and tomorrow's plan. |

The collection and confirmation windows each allow 30 minutes of inactivity, bounded by KST midnight. Unrelated questions leave the slots alone. Corrections that replace a proposal invalidate its old number. The new proposal path requires numbered approval in DM and also works with the existing numbered `/adjust` command. The first message in the reported exchange now asks which day to restore. “Today would be 30 minutes” opens a proposal to restore the previously reduced daily target to 30. Approval writes today's target.

I used the original daily snapshot as the restoration reference. An explicit target edit is refused if approved transfer records show inbound or outbound carryover on that day. This policy covers both proposal and approval. It leaves reconciliation of transferred minutes outside the feature.

## Held-out synthetic results

| Metric | A · Existing | B · Extended patterns | C · Patterns and state |
| --- | ---: | ---: | ---: |
| Intent accuracy, 50 labeled turns | 10.0% | 76.0% | 96.0% |
| Slot F1 | 11.1% | 79.8% | 96.9% |
| Conversations resolved | 7/29 (24.1%) | 18/29 (62.1%) | 27/29 (93.1%) |
| Redundant clarification turns | 36 | 11 | 2 |
| Incorrect proposals | 0 | 0 | 0 |
| Unauthorized field changes | 1 | 0 | 0 |
| Replies to unauthorized actors or duplicate events | 0 | 0 | 0 |
| Latency p50, ms | 10.456 | 4.693 | 5.212 |
| Latency p95, ms | 29.966 | 18.695 | 21.602 |

C resolved nine more conversations than B. The gain includes the original restoration, interruptions, operator and scope completion, correction, and restart during collection. A recorded “15 minutes today” as completed study in an ambiguous exchange. The author had left it unlabeled as either a target or a completed total, so that write counts against the scenario's authorization. No variant applied a test action from an unauthorized Discord user.

These measurements reflect three repeats and 240 latency samples per variant on the local Windows environment. The corpus concentrates on duration ambiguities. The replay ran the baseline with its optional model disabled. The latency observations include filesystem and scheduling variation and are insufficient for a production speed claim.

## Remaining failures and limits

- C did not propose the intended value for “Dial today's study quota back to 23 minutes” or “Set today's target to twenty minutes.” Its new adjustment grammar accepts digit-based whole minutes and a limited set of verbs, scopes, and grammatical forms. These two cases supplied both redundant prompts in C.
- The new target path supports today. For a recurring goal, the reply directs the user to `/setgoal`. A restoration request must name the original daily target and the current target must be below it. Binding targets to other dates and reconciling carryover remain outside the contract.
- Transfers cover today's entire unfilled remainder and require a recorded completed total. If the total is missing, PM asks for a report and an explicit return to the transfer request. For more complex corrections, restating the full request is necessary.
- There is one active duration dialogue per user. It survives restart. Expiry is enforced at approval and reconciled with the saved status on the next relevant interaction. Numbered confirmations and SQLite receipts protect local writes. Discord delivery and transactional writes are separate operations.
- The corpus is small and hand-authored. Language coverage is uneven, and the synthetic replay does not estimate production accuracy, rare delayed-event behavior, or outcomes with optional inference enabled.

## Regression verification

The CI application test target, `python -m pytest tests/ -q -rs`, completed with 379 passing tests and one dependency deprecation warning from discord.py. The 30 new tests exercise semantic grammar, transaction safety, stale approval, approved carryover, replay, restart, and the private Discord path with synthetic stores and mocked delivery.
