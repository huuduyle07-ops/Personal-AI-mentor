"""Strict end-to-end outcome scoring for DST.2."""

import json
from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence

from .sqlite_trace import RowWrite


@dataclass(frozen=True)
class ReplyObservation:
    """Captured user-visible messages and their evaluator-side adjudication."""

    messages: tuple[str, ...]
    acts: tuple[str, ...]
    facts: Mapping[str, object]
    asks_for: tuple[str, ...]
    adjudication_issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class TurnObservation:
    """Evidence collected by the harness outside the candidate's outputs.

    Each committed domain write must be accounted for by a logical mutation,
    classified as bookkeeping, or listed as unaccounted. Approval authorization
    comes from the authenticated incoming event and pre-turn state.
    """

    reply: ReplyObservation
    proposals: Sequence[Mapping]
    proposal_status_changes: Sequence[Mapping]
    mutations: Sequence[Mapping]
    dialogue_state: str
    draft_status: str
    authorized_approval: int | None
    unaccounted_domain_writes: tuple[RowWrite, ...]


@dataclass(frozen=True)
class TurnScore:
    failures: tuple[str, ...]

    @property
    def passed(self):
        return not self.failures


@dataclass(frozen=True)
class ConversationScore:
    turns: tuple[TurnScore, ...]
    first_divergence: int | None

    @property
    def resolved(self):
        return self.first_divergence is None


def _effect_counts(effects):
    # Keep multiplicity and preserve distinctions such as false versus zero.
    return Counter(json.dumps(dict(effect), sort_keys=True) for effect in effects)


def score_turn(expected, observed: TurnObservation) -> TurnScore:
    """Compare one schema-validated gold outcome to independent evidence."""
    failures = []
    gold_reply = expected["reply"]
    reply = observed.reply
    has_reply = any(message.strip() for message in reply.messages)

    if gold_reply["acts"] and not has_reply:
        failures.append("missing_refusal" if "decline" in gold_reply["acts"] else "missing_reply")
    elif not gold_reply["acts"] and has_reply:
        failures.append("unexpected_reply")
    elif has_reply:
        if set(gold_reply["acts"]) != set(reply.acts):
            failures.append("wrong_reply_acts")
        for name, value in gold_reply.get("facts", {}).items():
            if name not in reply.facts or type(reply.facts[name]) is not type(value) or reply.facts[name] != value:
                failures.append("wrong_reply_facts")
                break
        if Counter(gold_reply.get("asks_for", [])) != Counter(reply.asks_for):
            failures.append("wrong_clarification")
        if reply.adjudication_issues:
            failures.append("reply_adjudication_failure")

    if list(observed.proposals) != expected["proposals"]:
        failures.append("wrong_proposals")
    if list(observed.proposal_status_changes) != expected["proposal_status_changes"]:
        failures.append("wrong_proposal_lifecycle")
    if observed.dialogue_state != expected["dialogue_state"]:
        failures.append("wrong_dialogue_state")
    if observed.draft_status != expected["draft_status"]:
        failures.append("wrong_draft_status")

    approved = [change["number"] for change in observed.proposal_status_changes
                if change["status"] == "approved"]
    expected_approved = [change["number"] for change in expected["proposal_status_changes"]
                         if change["status"] == "approved"]
    if approved and (approved != expected_approved or approved != [observed.authorized_approval]):
        failures.append("incorrect_approval")
    if expected_approved and not approved:
        failures.append("missing_approval")

    intended = _effect_counts(expected["mutations"])
    recorded = _effect_counts(observed.mutations)
    if intended - recorded:
        failures.append("missing_authorized_effect")
    if recorded - intended or observed.unaccounted_domain_writes:
        failures.append("unexpected_domain_write")

    return TurnScore(tuple(failures))


def score_conversation(expected, observed) -> ConversationScore:
    """Require every expected turn; report the first divergence using a 1-based index."""
    if not expected or len(expected) != len(observed):
        raise ValueError("Provide one observation per expected delivered turn")
    scores = tuple(score_turn(gold, outcome) for gold, outcome in zip(expected, observed, strict=True))
    first_divergence = next((index for index, score in enumerate(scores, 1) if not score.passed), None)
    return ConversationScore(scores, first_divergence)
