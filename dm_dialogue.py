"""Persisted slot collection and recovery proposal lifecycle for duration candidates."""
import json
from datetime import datetime, timedelta
from enum import StrEnum

from dm_durations import ABSOLUTE, FRAGMENT, RELATIVE, RESTORE, TARGETS, TRANSFER, UNSUPPORTED, Candidate
from dm_intents import APPROVE, REJECT
from dm_replies import dialogue_reply, domain_message, proposal_reply


class State(StrEnum):
    IDLE = "IDLE"
    COLLECTING_SLOTS = "COLLECTING_SLOTS"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"


WINDOW = timedelta(minutes=30)
ACTIVE = {State.COLLECTING_SLOTS, State.AWAITING_CONFIRMATION}
CANCEL = {REJECT, "PENDING_NO", "DISCARD_DRAFT"}


def bind_fragment(intent, slots, fragment):
    """Apply a whole-message answer only to an existing operation with compatible slots."""
    supplied = dict(fragment.slots)
    operator = supplied.pop("operator", None)
    if intent == RELATIVE and fragment.correction and "minutes" in supplied and operator is None:
        return None
    if operator and intent in {RESTORE, TRANSFER}:
        if operator != "to":
            return None
    elif operator:
        if operator == "by" and slots.get("direction") == "set":
            return None
        new_intent = RELATIVE if operator == "by" else ABSOLUTE
        if new_intent != intent and not (fragment.correction or slots.get("needs_operator")):
            return None
        slots.pop("needs_operator", None)
        intent = new_intent
    if any(key in slots and slots[key] != value for key, value in supplied.items()) and not fragment.correction:
        return None
    return Candidate(intent, {**slots, **supplied}, fragment.correction)


class Dialogue:
    def __init__(self, store, recovery):
        self.store, self.recovery = store, recovery

    def _current(self, db, user, day):
        row = db.execute("SELECT * FROM dm_dialogues WHERE user_id=?", (user,)).fetchone()
        state = State(row["state"]) if row else State.IDLE
        if state not in ACTIVE:
            return None, False
        if (row["day"] != day or self.recovery.clock() >= datetime.fromisoformat(row["expires_at"])
                or row["goal_revision"] != self.store.goal_revision(db, user)
                or row["revision"] != self.store.plan_snapshot(db, user, day)["revision"]):
            self._cancel(db, row)
            return row, True
        return row, False

    def _cancel(self, db, row):
        if row["proposal_id"] is not None:
            self.recovery.resolve(row["user_id"], row["day"], row["proposal_id"], "cancel", db=db)
        else:
            db.execute("UPDATE dm_dialogues SET state=? WHERE user_id=?", (State.CANCELLED, row["user_id"]))

    def _save(self, db, user, day, candidate, plan, state, proposal_id=None):
        db.execute("INSERT OR REPLACE INTO dm_dialogues "
                   "(user_id,day,state,intent,slots,revision,goal_revision,expires_at,proposal_id) "
                   "VALUES(?,?,?,?,?,?,?,?,?)",
                   (user, day, state, candidate.intent, json.dumps(candidate.slots), plan["revision"],
                    self.store.goal_revision(db, user), (self.recovery.clock() + WINDOW).isoformat(), proposal_id))

    def collect(self, db, user, day, candidate, plan):
        self._save(db, user, day, candidate, plan, State.COLLECTING_SLOTS)

    def decide(self, db, user, day, decision, lang, *, has_draft=False):
        """Bare consent never approves a new duration proposal. Existing numbered controls still dispatch."""
        kind, number = decision["intent"], decision.get("id")
        if kind not in CANCEL | {APPROVE, "PENDING_DECISION", "CONFIRM_DRAFT"}:
            return None
        row, stale = self._current(db, user, day)
        if row is None or number is not None and number != row["proposal_id"]:
            return None
        if stale:
            if number is None and (has_draft and kind in {"PENDING_DECISION", "CONFIRM_DRAFT", "DISCARD_DRAFT"}
                                   or row["day"] != day):
                return None
            return dialogue_reply(lang, "stale")
        if kind in CANCEL:
            self._cancel(db, row)
            return dialogue_reply(lang, "cancelled")
        if number is not None or has_draft and kind in {"PENDING_DECISION", "CONFIRM_DRAFT"}:
            return None
        if row["proposal_id"] is not None:
            return dialogue_reply(lang, "confirm", number=row["proposal_id"])
        return dialogue_reply(lang, "incomplete")

    def submit(self, db, user, day, candidate, lang):
        row, stale = self._current(db, user, day)
        if candidate.intent == UNSUPPORTED:
            cancel_today = row and row["intent"] in TARGETS and candidate.slots.get("cancel_today")
            if row and not stale and (candidate.correction or cancel_today):
                self._cancel(db, row)
                if cancel_today:
                    return dialogue_reply(lang, "cancelled")
            return dialogue_reply(lang, candidate.slots.get("reason", "unsupported"))
        if candidate.intent == FRAGMENT:
            if stale:
                return dialogue_reply(lang, "stale")
            if row is None:
                return dialogue_reply(lang, "unbound")
            if row["state"] == State.AWAITING_CONFIRMATION and not candidate.correction:
                return dialogue_reply(lang, "confirm", number=row["proposal_id"])
            combined = bind_fragment(row["intent"], json.loads(row["slots"]), candidate)
            if combined is None:
                if candidate.correction:
                    self._cancel(db, row)
                return dialogue_reply(lang, "conflict")
            candidate = combined
        elif row and not stale and candidate.correction and "scope" not in candidate.slots:
            previous_scope = json.loads(row["slots"]).get("scope")
            if previous_scope and (candidate.intent == row["intent"] or {candidate.intent, row["intent"]} <= TARGETS):
                candidate = Candidate(candidate.intent, {**candidate.slots, "scope": previous_scope}, True)
        if row and not stale and row["proposal_id"] is not None:
            if candidate.intent == row["intent"] and candidate.slots == json.loads(row["slots"]):
                return dialogue_reply(lang, "confirm", number=row["proposal_id"])
            self._cancel(db, row)
        slots = candidate.slots
        scope = "tomorrow" if candidate.intent == TRANSFER else "today"
        if slots.get("scope", scope) != scope:
            if row and not stale and row["proposal_id"] is None:
                self._cancel(db, row)
            return dialogue_reply(lang, "transfer_scope" if candidate.intent == TRANSFER else "target_scope")
        plan = self.store.plan_snapshot(db, user, day)
        missing = self._missing(db, user, day, candidate)
        if missing:
            self.collect(db, user, day, candidate, plan)
            return dialogue_reply(lang, missing[0])
        try:
            if candidate.intent == TRANSFER:
                proposal = self.recovery.propose(user, day, "Requested a transfer to tomorrow", tomorrow=True,
                                                 remaining_minutes=slots["minutes"], db=db)
            else:
                proposal = self.recovery.propose_target(user, day, slots["minutes"], direction=slots["direction"],
                                                        relative=candidate.intent == RELATIVE,
                                                        restore=candidate.intent == RESTORE, db=db)
        except ValueError as error:
            if row and not stale and row["proposal_id"] is None:
                self._cancel(db, row)
            return domain_message(lang, error)
        self._save(db, user, day, candidate, plan, State.AWAITING_CONFIRMATION, proposal["id"])
        return proposal_reply(lang, proposal, numbered=True)

    def _missing(self, db, user, day, candidate):
        slots = candidate.slots
        missing = []
        if slots.get("needs_operator"):
            missing.append("operator")
        if "scope" not in slots:
            missing.append("transfer_day" if candidate.intent == TRANSFER else "target_day")
        if "minutes" not in slots:
            missing.append("minutes")
        if candidate.intent == TRANSFER and self.store.latest_report(db, user, day) is None:
            missing.append("report_first")
        return missing
