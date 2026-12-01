"""Persisted slot collection and recovery proposal lifecycle for duration candidates."""
import json
from datetime import date, datetime, timedelta
from enum import StrEnum

from dm_durations import ABSOLUTE, FRAGMENT, RELATIVE, RESTORE, TARGETS, TRANSFER, UNSUPPORTED, Candidate
from dm_intents import APPROVE, RECOVER, REJECT, REPORT
from dm_replies import dialogue_reply, domain_message, proposal_reply
from time_utils import following_day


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
    supplied.pop("bare", None)
    target_predicate = supplied.pop("target_predicate", False)
    operator = supplied.pop("operator", None)
    if (target_predicate and intent not in TARGETS) or (intent == REPORT and operator):
        return None
    if intent == RELATIVE and fragment.correction and "minutes" in supplied and operator is None:
        return Candidate(ABSOLUTE, {**slots, **supplied, "needs_operator": True}, True)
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


def complete_request(previous, candidate):
    """Preserve slots across compatible formulations of the same pending request."""
    prior, supplied = previous.slots, candidate.slots
    same_intent = candidate.intent == previous.intent
    compatible_target = {candidate.intent, previous.intent} <= TARGETS
    if ((same_intent or (compatible_target and prior.get("needs_operator")))
            and supplied.get("direction") == prior.get("direction")):
        if candidate.correction or all(key not in prior or prior[key] == value for key, value in supplied.items()
                                       if key != "needs_operator"):
            merged = {**prior, **supplied}
            established_operator = not supplied.get("needs_operator") or (
                not prior.get("needs_operator") and "minutes" not in supplied)
            if established_operator:
                merged.pop("needs_operator", None)
            return Candidate(candidate.intent, merged, candidate.correction)
    if candidate.correction and "scope" in prior and "scope" not in supplied:
        if same_intent or compatible_target:
            return Candidate(candidate.intent, {**supplied, "scope": prior["scope"]}, True)
    return candidate


def scoped_request(candidate, intent, day):
    scope = candidate.slots.get("scope")
    if scope is None:
        return candidate, None
    if intent == TRANSFER or (intent == RECOVER and scope == "tomorrow"):
        valid_scope = "tomorrow"
        valid_date = (date.fromisoformat(day) + timedelta(days=1)).isoformat()
        rejection = "transfer_scope"
    else:
        valid_scope, valid_date = "today", day
        rejection = "report_scope" if intent == REPORT else "recurring_scope" if scope == "recurring" else "target_scope"
    if scope == valid_scope:
        return candidate, None
    if scope == valid_date:
        return Candidate(candidate.intent, {**candidate.slots, "scope": valid_scope}, candidate.correction), None
    return candidate, rejection


def unsupported_correction(candidate, intent):
    if not candidate.correction:
        return False
    reason = candidate.slots.get("reason")
    if reason in {"out_of_scope", "planned"}:
        return False
    if candidate.slots.get("report") or reason == "report_scope":
        return intent == REPORT
    if reason == "transfer_scope":
        return intent == TRANSFER
    return True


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

    def semantic_state(self, db, user, day):
        """Model context and a separate, local-only optimistic concurrency check."""
        row = db.execute("SELECT * FROM dm_dialogues WHERE user_id=?", (user,)).fetchone()
        next_day = following_day(day)
        revisions = dict(db.execute("SELECT day,revision FROM daily_goals WHERE user_id=? AND day IN (?,?)",
                                    (user, day, next_day)))
        today_revision = revisions.get(day, 1)
        goal_revision = self.store.goal_revision(db, user)
        prior = self.store.latest_report(db, user, day)
        proposal = db.execute("SELECT id,status FROM recovery_proposals WHERE user_id=? AND day=? "
                              "ORDER BY id DESC LIMIT 1", (user, day)).fetchone()
        draft = db.execute("SELECT MAX(receipt_id) FROM dm_drafts WHERE user_id=? AND day=?", (user, day)).fetchone()[0]
        context = None
        if (row and row["state"] in ACTIVE and row["day"] == day and row["revision"] == today_revision
                and row["goal_revision"] == goal_revision
                and self.recovery.clock() < datetime.fromisoformat(row["expires_at"])):
            pending = Candidate(row["intent"], json.loads(row["slots"]))
            missing = "correction" if row["proposal_id"] is not None else self._missing(db, user, day, pending)
            context = {"intent": pending.intent, "missing": missing or "transfer_continue"}
        stamp = (today_revision, revisions.get(next_day, 1), goal_revision, prior["id"] if prior else None,
                 tuple(row) if row else None, tuple(proposal) if proposal else None, draft, context)
        return context, stamp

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

    def accepts_short_fragment(self, user, day, *, operator_only):
        # A hint for routing only. Submission rechecks day, expiry and revisions in its write transaction.
        with self.store.connect() as db:
            row = db.execute("SELECT intent, slots FROM dm_dialogues WHERE user_id=? AND day=? AND state=?",
                             (user, day, State.COLLECTING_SLOTS)).fetchone()
            if row is None:
                return False
            pending = Candidate(row["intent"], json.loads(row["slots"]))
            if operator_only:
                return pending.slots.get("needs_operator", False)
            return "minutes" not in pending.slots or self._missing(db, user, day, pending) == "report_first"

    @staticmethod
    def finish_report(db, user, day):
        db.execute("UPDATE dm_dialogues SET state=? WHERE user_id=? AND day=? AND state=? AND intent=?",
                   (State.COMPLETED, user, day, State.COLLECTING_SLOTS, REPORT))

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
        candidate = Candidate(row["intent"], json.loads(row["slots"]))
        missing = self._missing(db, user, day, candidate)
        return dialogue_reply(lang, missing or "transfer_continue", minutes=candidate.slots.get("minutes"))

    def submit(self, db, user, day, candidate, lang):
        row, stale = self._current(db, user, day)
        if candidate.intent == UNSUPPORTED:
            cancel_today = row and row["intent"] in TARGETS and candidate.slots.get("cancel_today")
            if row and not stale and (cancel_today or unsupported_correction(candidate, row["intent"])):
                self._cancel(db, row)
                if cancel_today:
                    return dialogue_reply(lang, "cancelled")
            return dialogue_reply(lang, candidate.slots.get("reason", "unsupported"))
        if candidate.intent == FRAGMENT:
            if stale:
                return dialogue_reply(lang, "stale")
            if row is None:
                return dialogue_reply(lang, "unbound")
        intent = row["intent"] if candidate.intent == FRAGMENT else candidate.intent
        candidate, scope_error = scoped_request(candidate, intent, day)
        if scope_error:
            if row and not stale and candidate.correction:
                self._cancel(db, row)
            return dialogue_reply(lang, scope_error)
        if candidate.intent == FRAGMENT:
            previous = Candidate(row["intent"], json.loads(row["slots"]))
            if candidate.slots.get("bare"):
                if self._missing(db, user, day, previous) == "report_first":
                    return Candidate(REPORT, {"minutes": candidate.slots["minutes"]})
                if row["state"] != State.COLLECTING_SLOTS or "minutes" in previous.slots:
                    return dialogue_reply(lang, "conflict")
            if candidate.slots.get("resume_transfer"):
                if row["intent"] == RECOVER and previous.slots.get("scope") == "tomorrow":
                    candidate = previous
                elif row["intent"] == TRANSFER:
                    candidate = Candidate(FRAGMENT, {})
                else:
                    return dialogue_reply(lang, "conflict")
            if candidate.intent == FRAGMENT:
                if previous.intent == RECOVER:
                    return dialogue_reply(lang, "conflict")
                combined = bind_fragment(previous.intent, previous.slots, candidate)
                if combined is None:
                    if candidate.correction:
                        self._cancel(db, row)
                    return dialogue_reply(lang, "conflict")
                candidate = combined
        elif row and not stale:
            candidate = complete_request(Candidate(row["intent"], json.loads(row["slots"])), candidate)

        slots = candidate.slots
        if candidate.intent == REPORT:
            if "minutes" in slots:
                return candidate
            if row and not stale and row["intent"] != REPORT:
                return dialogue_reply(lang, "report_minutes_explicit")
            plan = self.store.plan_snapshot(db, user, day)
            self.collect(db, user, day, candidate, plan)
            return dialogue_reply(lang, "report_minutes")

        if row and not stale and row["proposal_id"] is not None:
            if candidate.intent == row["intent"] and candidate.slots == json.loads(row["slots"]):
                return dialogue_reply(lang, "confirm", number=row["proposal_id"])
            self._cancel(db, row)
        plan = self.store.plan_snapshot(db, user, day)
        missing = self._missing(db, user, day, candidate)
        if missing:
            self.collect(db, user, day, candidate, plan)
            return dialogue_reply(lang, missing, minutes=slots.get("minutes"))
        try:
            if candidate.intent in {TRANSFER, RECOVER}:
                tomorrow = slots["scope"] == "tomorrow"
                reason = "Requested a transfer to tomorrow" if tomorrow else "Requested a smaller daily target"
                proposal = self.recovery.propose(user, day, reason, tomorrow=tomorrow,
                                                 remaining_minutes=slots.get("minutes"), db=db)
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
        if candidate.intent == REPORT:
            return "report_minutes"
        if candidate.intent == RECOVER:
            if slots.get("scope") == "tomorrow" and self.store.latest_report(db, user, day) is None:
                return "report_first"
            return None
        if slots.get("needs_operator"):
            return "operator_with_minutes" if "minutes" in slots else "operator"
        if "scope" not in slots:
            return "transfer_day" if candidate.intent == TRANSFER else "target_day"
        if "minutes" not in slots:
            return "minutes"
        if candidate.intent == TRANSFER and self.store.latest_report(db, user, day) is None:
            return "report_first"
        return None
