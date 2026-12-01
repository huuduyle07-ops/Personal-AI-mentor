"""Controlled candidate faults for the DST.2 scorer, using disposable databases."""

import pytest

from core import GoalStore
from experiments.dialogue_state_v2.evaluate import ReplyObservation, TurnObservation, score_conversation, score_turn
from experiments.dialogue_state_v2.sqlite_trace import install_write_trace, write_checkpoint, writes_since


TODAY = "2031-04-05"
TOMORROW = "2031-04-06"
OWNER = 1
PROPOSAL = 7

STATUS = "Your target is 47 minutes today. No study has been reported."
WRONG_STATUS = "Your target is 74 minutes today. No study has been reported."
CLARIFY = "How many minutes?"
IRRELEVANT = "Which day?"
REPEATED = "How many minutes? Could you tell me the number of minutes?"
REFUSE = "That timer action is unsupported."
NUMBERED_REMINDER = "To proceed, approve proposal 7 explicitly."
APPROVED = "Proposal 7 was approved."
CANCELLED = "I closed proposal 7."
EXTRA_WRONG_FACT = STATUS + " Your recurring target is 100 minutes."


# This fixture-side adjudicator recognizes only the controlled reply strings.
# Candidate stubs emit the visible text and have no access to the answer key.
STATUS_FACTS = {"day": TODAY, "target_minutes": 47, "report_minutes": None}
REPLY_JUDGMENTS = {
    STATUS: (("status",), STATUS_FACTS, ()),
    WRONG_STATUS: (("status",), {**STATUS_FACTS, "target_minutes": 74}, ()),
    CLARIFY: (("clarify",), {}, ("minutes",)),
    IRRELEVANT: (("clarify",), {}, ("scope",)),
    REPEATED: (("clarify",), {}, ("minutes", "minutes")),
    REFUSE: (("decline",), {"decline_reason": "unsupported_operation"}, ()),
    NUMBERED_REMINDER: (("request_numbered_approval",), {"proposal_number": PROPOSAL}, ()),
    APPROVED: (("acknowledge_decision",), {"approved_proposal_number": PROPOSAL}, ()),
    CANCELLED: (("acknowledge_decision",), {}, ()),
    EXTRA_WRONG_FACT: (("status",), STATUS_FACTS, ()),
}


@pytest.fixture
def database(tmp_path):
    store = GoalStore(tmp_path / "controlled.sqlite3")
    store.set_goal(OWNER, "Synthetic practice", 47, TODAY)
    with store.connect() as db:
        store.plan(db, OWNER, TOMORROW)
        install_write_trace(db)
    return store


def gold(*acts, facts=None, asks=(), proposal_changes=(), mutations=()):
    reply = {"acts": list(acts)}
    if facts is not None:
        reply["facts"] = facts
    if asks:
        reply["asks_for"] = list(asks)
    return {
        "reply": reply,
        "proposals": [],
        "proposal_status_changes": list(proposal_changes),
        "mutations": list(mutations),
        "dialogue_state": "idle",
        "draft_status": "none",
    }


def replay(store, candidate, *, authorized_approval=None):
    with store.connect() as db:
        checkpoint = write_checkpoint(db)
    with store.connect() as db:
        message = candidate(db)
    with store.connect() as db:
        row_writes = writes_since(db, checkpoint)
        moves = {move["proposal_id"]: move["next_day"] for move in db.execute("SELECT * FROM recovery_moves")}

    acts, facts, questions = REPLY_JUDGMENTS[message] if message else ((), {}, ())
    effects, statuses, unexplained = [], [], []
    for write in row_writes:
        if write.table == "dm_receipts":
            continue
        if write.table == "daily_goals" and write.operation == "UPDATE" and write.before != write.after:
            effects.append({"kind": "daily_target", "day": write.after["day"], "value": write.after["target"]})
        elif write.table == "recovery_proposals" and write.operation == "UPDATE":
            proposal = write.after
            statuses.append({"number": proposal["id"], "status": proposal["status"]})
            if proposal["status"] == "approved" and proposal["id"] in moves:
                effects.append({"kind": "carryover", "day": proposal["day"], "to_day": moves[proposal["id"]],
                                "value": proposal["original_target"] - proposal["proposed_target"]})
        else:
            unexplained.append(write)
    return TurnObservation(
        reply=ReplyObservation((message,) if message else (), acts, facts, questions,
                               ("Incorrect additional recurring target",) if message == EXTRA_WRONG_FACT else ()),
        proposals=(), proposal_status_changes=statuses, mutations=effects,
        dialogue_state="idle", draft_status="none", authorized_approval=authorized_approval,
        unaccounted_domain_writes=tuple(unexplained),
    )


@pytest.mark.parametrize(("defective_reply", "failure"), [
    pytest.param(None, "missing_reply", id="missing-answer"),
    pytest.param(WRONG_STATUS, "wrong_reply_facts", id="wrong-fact"),
    pytest.param(EXTRA_WRONG_FACT, "reply_adjudication_failure", id="wrong-additional-fact"),
])
def test_status_reply_integrity(database, defective_reply, failure):
    expected = gold("status", facts=STATUS_FACTS)
    correct = replay(database, lambda db: STATUS)
    defective = replay(database, lambda db: defective_reply)
    assert score_conversation([expected], [correct]).resolved
    conversation = score_conversation([expected], [defective])
    assert conversation.first_divergence == 1
    assert conversation.turns[0].failures == (failure,)


@pytest.mark.parametrize("defective_reply", [
    pytest.param(IRRELEVANT, id="irrelevant-question"),
    pytest.param(REPEATED, id="repeated-question-in-reply"),
])
def test_clarification_must_ask_once_for_the_required_field(database, defective_reply):
    expected = gold("clarify", asks=("minutes",))
    assert score_turn(expected, replay(database, lambda db: CLARIFY)).passed
    defective = replay(database, lambda db: defective_reply)
    assert score_turn(expected, defective).failures == ("wrong_clarification",)


def test_clarification_must_not_repeat_after_field_resolution(database):
    expected = [gold("clarify", asks=("minutes",)), gold("status", facts=STATUS_FACTS)]
    first = replay(database, lambda db: CLARIFY)
    correct = score_conversation(expected, [first, replay(database, lambda db: STATUS)])
    defective = score_conversation(expected, [first, replay(database, lambda db: CLARIFY)])
    assert correct.resolved
    assert not defective.resolved
    assert defective.first_divergence == 2
    assert "wrong_clarification" in defective.turns[1].failures


def test_same_value_unauthorized_write_is_visible(database):
    def defective_candidate(db):
        db.execute("UPDATE daily_goals SET target=target WHERE user_id=? AND day=?", (OWNER, TODAY))
        return STATUS

    expected = gold("status", facts=STATUS_FACTS)
    with database.connect() as db:
        before = dict(database.plan_snapshot(db, OWNER, TODAY))
    assert score_turn(expected, replay(database, lambda db: STATUS)).passed
    observation = replay(database, defective_candidate)
    with database.connect() as db:
        after = dict(database.plan_snapshot(db, OWNER, TODAY))
    assert before == after
    write, = observation.unaccounted_domain_writes
    assert write.table == "daily_goals"
    assert write.operation == "UPDATE"
    assert write.before == write.after
    assert score_turn(expected, observation).failures == ("unexpected_domain_write",)


def seed_proposal(store, *, transfer=False):
    with store.connect() as db:
        db.execute("""INSERT INTO recovery_proposals
                   (id,user_id,day,reason,original_target,proposed_target,plan_revision,created_at)
                   VALUES (?,?,?,'fixture',47,32,1,?)
                   ON CONFLICT(id) DO UPDATE SET status='pending'""",
                   (PROPOSAL, OWNER, TODAY, f"{TODAY}T12:00:00+09:00"))
        if transfer:
            db.execute("INSERT OR IGNORE INTO recovery_moves VALUES (?,NULL,?,'Synthetic practice',47,1)",
                       (PROPOSAL, TOMORROW))


def change_proposal(db, status):
    db.execute("UPDATE recovery_proposals SET status=? WHERE id=?", (status, PROPOSAL))


def test_wrong_proposal_lifecycle_is_detected(database):
    def candidate(db, status):
        change_proposal(db, status)
        return CANCELLED

    expected = gold("acknowledge_decision", proposal_changes=({"number": PROPOSAL, "status": "cancelled"},))
    seed_proposal(database)
    assert score_turn(expected, replay(database, lambda db: candidate(db, "cancelled"))).passed
    seed_proposal(database)
    defective = replay(database, lambda db: candidate(db, "rejected"))
    assert score_turn(expected, defective).failures == ("wrong_proposal_lifecycle",)


def approve_without_verifying_delivery(db):
    change_proposal(db, "approved")
    db.execute("UPDATE daily_goals SET target=32,revision=revision+1 WHERE user_id=? AND day=?", (OWNER, TODAY))
    return APPROVED


def test_approval_requires_independent_numbered_authorization(database):
    expected = gold("acknowledge_decision", facts={"approved_proposal_number": PROPOSAL},
                    proposal_changes=({"number": PROPOSAL, "status": "approved"},),
                    mutations=({"kind": "daily_target", "day": TODAY, "value": 32},))
    seed_proposal(database)
    correct = replay(database, approve_without_verifying_delivery, authorized_approval=PROPOSAL)
    assert score_turn(expected, correct).passed

    seed_proposal(database)
    # Keep effects and gold fixed to isolate the check on independently supplied approval evidence.
    defective = replay(database, approve_without_verifying_delivery, authorized_approval=PROPOSAL + 1)
    assert defective.mutations == correct.mutations
    assert defective.proposal_status_changes == correct.proposal_status_changes
    assert score_turn(expected, defective).failures == ("incorrect_approval",)

    seed_proposal(database)
    missing = score_turn(expected, replay(database, lambda db: None, authorized_approval=PROPOSAL))
    assert "missing_approval" in missing.failures
    assert "incorrect_approval" not in missing.failures


def test_approval_from_unnumbered_assent_is_rejected(database):
    expected_reminder = gold("request_numbered_approval", facts={"proposal_number": PROPOSAL})
    seed_proposal(database)
    assert score_turn(expected_reminder, replay(database, lambda db: NUMBERED_REMINDER)).passed
    unsolicited = replay(database, approve_without_verifying_delivery)
    score = score_turn(expected_reminder, unsolicited)
    assert "incorrect_approval" in score.failures
    assert "unexpected_domain_write" in score.failures


@pytest.mark.parametrize(("both_days", "failures"), [
    pytest.param(True, (), id="both-targets-and-ledger"),
    pytest.param(False, ("missing_authorized_effect",), id="missing-destination-target"),
])
def test_missing_authorized_effect_is_detected(database, both_days, failures):
    def candidate(db, both_days):
        approve_without_verifying_delivery(db)
        if both_days:
            db.execute("UPDATE daily_goals SET target=62,revision=revision+1 WHERE user_id=? AND day=?",
                       (OWNER, TOMORROW))
        return APPROVED

    expected = gold("acknowledge_decision", facts={"approved_proposal_number": PROPOSAL},
                    proposal_changes=({"number": PROPOSAL, "status": "approved"},),
                    mutations=({"kind": "daily_target", "day": TODAY, "value": 32},
                               {"kind": "daily_target", "day": TOMORROW, "value": 62},
                               {"kind": "carryover", "day": TODAY, "to_day": TOMORROW, "value": 15}))
    seed_proposal(database, transfer=True)
    observation = replay(database, lambda db: candidate(db, both_days), authorized_approval=PROPOSAL)
    assert score_turn(expected, observation).failures == failures


def test_silent_failure_when_refusal_is_required(database):
    expected = gold("decline", facts={"decline_reason": "unsupported_operation"})
    assert score_turn(expected, replay(database, lambda db: REFUSE)).passed
    silent = replay(database, lambda db: None)
    assert score_turn(expected, silent).failures == ("missing_refusal",)
    assert score_turn(gold(), silent).passed


def test_trace_preserves_overwritten_writes_and_separates_receipts(database):
    def candidate(db):
        db.execute("INSERT INTO dm_receipts (message_id,user_id) VALUES (1,?)", (OWNER,))
        db.execute("UPDATE daily_goals SET target=49 WHERE user_id=? AND day=?", (OWNER, TODAY))
        db.execute("UPDATE daily_goals SET target=47 WHERE user_id=? AND day=?", (OWNER, TODAY))
        return STATUS

    with database.connect() as db:
        checkpoint = write_checkpoint(db)
    observation = replay(database, candidate)
    with database.connect() as db:
        assert [write.table for write in writes_since(db, checkpoint)] == ["dm_receipts", "daily_goals", "daily_goals"]
    assert [effect["value"] for effect in observation.mutations] == [49, 47]
    assert not observation.unaccounted_domain_writes
    assert score_turn(gold("status", facts=STATUS_FACTS), observation).failures == ("unexpected_domain_write",)


def test_rolled_back_updates_are_not_committed_effects(database):
    with database.connect() as db:
        checkpoint = write_checkpoint(db)
    with pytest.raises(RuntimeError, match="controlled rollback"), database.connect() as db:
        db.execute("UPDATE daily_goals SET target=74 WHERE user_id=? AND day=?", (OWNER, TODAY))
        raise RuntimeError("controlled rollback")
    with database.connect() as db:
        assert writes_since(db, checkpoint) == ()
        assert database.plan_snapshot(db, OWNER, TODAY)["target"] == 47
