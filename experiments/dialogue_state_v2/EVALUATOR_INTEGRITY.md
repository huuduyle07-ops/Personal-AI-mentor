# DST.2 evaluator integrity results

**Result:** 15 tests passed on CPython 3.11.9 and pytest 9.2.0. Controlled responders emitted user-visible text and, when applicable, executed real updates against disposable application-schema SQLite databases. A fixture-side adjudicator recorded reply meaning. Independent SQLite triggers captured committed row events across separate database connections. No intent classifier was run.

| Controlled defect | Observed result |
| --- | --- |
| A valid status question receives silence | `missing_reply`. Strict conversation resolution fails at the first turn. |
| An otherwise valid status reply supplies a wrong target, or adds a wrong factual claim | `wrong_reply_facts` for a required fact and `reply_adjudication_failure` for the false additional claim. |
| Clarification asks for the wrong field, repeats a field within one reply, or asks again after the field is resolved | `wrong_clarification`. The two-turn control diverges on turn 2. |
| A read-only turn runs a same-value target `UPDATE` | `unexpected_domain_write`. Effective snapshots match before and after, and the independent row event contains equal old and new values. |
| A proposal reaches a different terminal status while the reply remains identical | `wrong_proposal_lifecycle`. |
| A proposal is approved using mismatched authorization evidence or unnumbered assent | `incorrect_approval`. The mismatched-evidence test holds the reply, transition and material effects fixed. Omitted approval receives `missing_approval`. |
| An approved transfer omits the destination target update | `missing_authorized_effect` even with the source target, approval transition and carryover state recorded. |
| A required refusal is silent | `missing_refusal`. The same silence passes when required by the gold outcome. |

Correct responses and effects pass. The trace also preserves committed writes later overwritten within a turn, retains receipt evidence separately from material effects, and excludes rolled-back row events from committed effects. See [integrity tests](test_evaluator_integrity.py), [outcome scorer](evaluate.py) and [SQLite trace](sqlite_trace.py).

```powershell
& .venv/Scripts/python.exe -B -m pytest -q experiments/dialogue_state_v2/test_evaluator_integrity.py
```

These tests cover scorer behavior at the evidence boundary. Before blind use, freeze and validate candidate delivery adapters, multilingual reply adjudication, and the production-specific mapping of row events and before/after state to owner, lifecycle, authorization, bookkeeping and material effects. The SQLite trace observes committed INSERT, UPDATE and DELETE row events on the instrumented tables. Test fixtures and their judgments are implementation material and are excluded from the author handoff and blind corpus.
