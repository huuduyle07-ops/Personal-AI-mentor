# PM annotation guidelines

Label the user's message in its original language. Use the displayed date anchor, zone and pending proposal fixture. A literal statement about practice is evidence that the speaker reported it. The pilot has no measurement of practice, attainment or learning.

## Annotate the existing contract

The Phase 2A research envelope wraps the existing PM intents, slots and missing fields in the same evidence and ambiguity fields. Enter one JSON object in `reviewer_reference_json`. Use `reviewer_notes` for alternative readings, equivalent slot spans, unresolved questions and any reason to defer a row. [Phase 2A schema and validator](../teacher_qualification/annotation.ipynb) · [Underlying PM research contract](../pm_sft/contract.ipynb)

| Field | What to annotate |
| --- | --- |
| `i` | All applicable intents, including `CLARIFY` when follow-up is required. Intent order may vary if the evidence order matches. |
| `s` | Explicitly supported slots only. Use a JSON object, including an empty one when appropriate. |
| `m` | The fields that require follow-up. Allowed keys are the six slot keys plus `request` and `pending`. Use an empty list when the request is sufficiently specified. |
| `a` | `true` when the message leaves competing plausible readings or conflicting candidates unresolved. Include the corresponding information in `m`. |
| `e` | An object with `i` and `s`. Provide a literal quotation per intent in intent order and a literal quotation for each emitted slot. Copy spelling, spaces, accents and punctuation from the message. |

```json
{"i":["REPORT_PROGRESS"],"s":{"minutes":17,"date":"today","goal":"swimming"},"m":[],"a":false,"e":{"i":["swam for 17 minutes"],"s":{"minutes":"17 minutes","date":"today","goal":"swimming"}}}
```

This example labels the fictional message “I went swimming and swam for 17 minutes today.”

| Intent | Boundary |
| --- | --- |
| `REPORT_PROGRESS` | A report or request to log completed effort. Plans, predicted durations, breaks and counts of unrelated units are outside the completed-minutes slot. If completion is explicit and a log entry is requested, retain the intent and ask for the duration when necessary. |
| `REPORT_OBSTACLE` | The user describes what prevented or interrupted progress. A negative feeling or incidental event without a stated connection may need a reviewer note. |
| `REQUEST_RECOVERY` | The user asks to change a target or recover missed effort. Ordinary calendar changes and assistant alarms lie outside the scope. |
| `QUERY_PROGRESS` | The user asks for recorded PM progress. A question about a third-party calendar, reminders or alarms may resemble a query but has a different scope. |
| `REQUEST_VERIFICATION` | The user asks for a quiz or a check of their own learning or progress. A request for an answer or general tutoring may need `CLARIFY` with `m:["request"]`. |
| `APPROVE_ADJUSTMENT` / `REJECT_ADJUSTMENT` | A stated decision about an adjustment. Quote or conditional language alone usually lacks a current decision. The annotation describes intent. Authorization depends on production state outside the pilot. |
| `GENERAL_CONVERSATION` | Social or conversational language without a task request. Keep it alongside applicable task intents when independent clauses support both. |
| `CLARIFY` | A required item is missing, the request is out of scope, or competing interpretations prevent a definite annotation. Keep any other supported intents. |

## Slots, evidence and equivalent readings

- **Completed duration and new target.** `minutes` is completed duration and `target` is an explicitly requested resulting target. Use integer minutes from 1 to 1440. A single whole hour converts to 60 minutes and retains the original hour phrase in evidence. A transfer amount, difference, old target and timer setting have different roles. If a new target remains unstated, leave it out and use `m:["target"]` for recovery. If a correction clearly replaces a value, use the corrected one with its own evidence. If two values remain plausible for the same role, omit that slot, request it and mark ambiguity.
- **Date and event scope.** Use `today`, `yesterday` or `tomorrow` when stated, including their Vietnamese and Korean equivalents. Use ISO `YYYY-MM-DD` for an explicit calendar date or an anchored supported relative expression such as “the day before yesterday.” Resolve that phrase using the given anchor and quote it in full. Select the day that belongs to the represented action. If date is optional and unstated, omit it. A calendar date equivalent to `today` can be noted as semantically equivalent, while the canonical annotation follows Phase 2A normalization. The existing hard checker recognizes explicit ISO dates and a narrow set of relative phrases. Record other grounded expressions or unsupported duration formats for adjudication when the checker cannot verify them.
- **Named goal and stated reason.** Use short literal spans. `goal` names the activity or learning topic, and `reason` explains the obstacle. For these fields the evidence equals the slot text. A bare activity noun and a slightly longer activity phrase can be equivalent if they refer to the same activity. A cause span with or without articles or grammatical particles can be equivalent if it preserves the cause. A span that adds a consequence, changes the scope of the activity, drops a necessary qualifier or translates the original wording can change the label. Write defensible alternatives in reviewer notes and pick a canonical literal span during adjudication. The existing exact scorer still treats unequal strings as different.
- **Proposal and pending fixture.** Copy the spoken `P-…` ID as `s.proposal` when grounded. If a stated decision lacks a spoken ID, use `m:["proposal"]`. If its spoken ID lacks a matching pending fixture, retain the spoken ID and use `m:["pending"]`. A pending fixture cannot supply a spoken ID. If two IDs compete for one decision and neither is selected, omit `s.proposal`, ask which with `m:["proposal"]` and mark ambiguity. A clearly superseded ID may be omitted. Treat a quote or a hypothetical action distinctly from a direct decision.
- **Missing versus ambiguous.** An absent value, unsupported request or explicit correction does not by itself make `a` true. If the writer has not specified a value, list only the field actually needed. If two causes, targets or dates are plausible and unresolved, record the disputed field. Include `CLARIFY` exactly when `m` is nonempty. A slot cannot both be emitted and be listed as missing. For entirely unsupported requests, use `CLARIFY` and `m:["request"]`, with evidence copied from the request.
- **Literal evidence and deferral.** Quote the shortest span that still supports the intent or the complete numeric or temporal expression. For an unmatched pending fixture, use the original spoken proposal span as clarification evidence and keep the fixture in the row context. Literal overlap alone cannot establish semantic correctness. If the contract cannot faithfully represent the message, leave the annotation blank and explain the issue for the adjudicator.

## Independent review and adjudication

1. Give the reviewer a copy of [the blind worksheet](pilot/blind_review.csv) and these guidelines. Ask for independent judgments in the languages they can review. The worksheet contains candidate text and fixture fields plus blank annotation, notes and reviewer fields. The reviewer can use a project pseudonym or identifier.
2. Save the completed blind worksheet before opening the optional model-suggestion worksheet. Record literal span alternatives, locale-specific readings, missing context and contract limits in the notes. A flagged suggestion or a suggestion that passes deterministic checks has the same unreviewed status for human decision-making.
3. A human adjudicator reviews disagreements and any deferred case, resolves policy or localization questions where possible, and records the source row ID, reviewer and adjudicator identifiers, date, canonical annotation, alternate annotations if accepted, decision and reason. Create a new version linked to this pilot and keep the original candidate and blind artifacts available. Rows with unresolved semantics, provenance or usage rights remain out of training.
4. Where additional reviewers are available, have them label independently before discussion. Keep each translation family together in any later partition. Use newly collected and sequestered families for final evaluation. These pilot messages and earlier benchmark examples have already been inspected.
