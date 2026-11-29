"""Explicit approval applies a daily target or a one-off move to tomorrow."""
from datetime import datetime

from memory import record
from time_utils import following_day, now_kst, valid_day, valid_minutes

EXPLICIT_TARGET = "Requested an explicit daily target"
RESTORED_TARGET = "Requested restoration of the daily target"


class Recovery:
    def __init__(self, store, *, clock=now_kst):
        self.store = store
        self.clock = clock

    @staticmethod
    def remaining_minutes(target, reported):
        return max(0, target - reported)

    def propose(self, user_id, day, reason, *, tomorrow=False, remaining_minutes=None, db=None):
        valid_day(day)
        if remaining_minutes is not None:
            valid_minutes(remaining_minutes, 1, 1440)
            if not tomorrow:
                raise ValueError("A transfer amount requires a move to tomorrow.")
        if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 300:
            raise ValueError("Describe the obstacle in 1 to 300 characters")
        with self.store.transaction(db) as db:
            plan = self.store.plan_snapshot(db, user_id, day)
            if plan["target"] == 0:
                raise ValueError("Today's plan has no remaining target to reduce.")
            target = max(1, plan["target"] // 2)
            if tomorrow:
                report = db.execute("SELECT id,minutes FROM progress_events WHERE user_id=? AND day=? "
                                    "ORDER BY id DESC LIMIT 1", (user_id, day)).fetchone()
                if report is None:
                    raise ValueError("How many minutes have you studied today? Send today's total first.")
                target = report["minutes"]
                remaining = self.remaining_minutes(plan["target"], target)
                if remaining_minutes is not None and remaining_minutes != remaining:
                    raise ValueError("The requested minutes differ from the remaining target.")
                if remaining <= 0:
                    raise ValueError("Today's reported total already meets the target. There are no minutes left to move.")
                next_day = following_day(day)
                future = self.store.plan_snapshot(db, user_id, next_day)
                if future["title"] != plan["title"] or future["target"] + remaining > 600:
                    raise ValueError("The remaining minutes do not fit tomorrow's goal. Choose a smaller plan.")
            number = self._insert(db, user_id, day, reason.strip(), plan, target)
            if tomorrow:
                db.execute("INSERT INTO recovery_moves VALUES(?,?,?,?,?,?)",
                           (number, report["id"], next_day, future["title"], future["target"], future["revision"]))
                explanation = (f"Move the remaining {remaining} minutes to {next_day}? "
                               f"Today's target would be {target} minutes and tomorrow's would be "
                               f"{future['target'] + remaining}. Your recurring goal stays the same.")
            else:
                explanation = (f"Reduce today's target from {plan['target']} to {target} minutes to make room for the obstacle. "
                               "Your recurring goal stays the same. Approval is required.")
        proposal = {"id": number, "original_target": plan["target"], "proposed_target": target,
                    "explanation": explanation}
        if tomorrow:
            proposal.update(remaining=remaining, next_day=next_day, next_target=future["target"] + remaining)
        return proposal

    def propose_target(self, user_id, day, minutes, *, direction="set", relative=False, restore=False, db=None):
        valid_day(day)
        valid_minutes(minutes, 1, 600)
        if direction not in {"set", "up", "down"} or (relative and (restore or direction == "set")):
            raise ValueError("Invalid daily target adjustment.")
        with self.store.transaction(db) as db:
            plan = self.store.plan_snapshot(db, user_id, day)
            current = plan["target"]
            target = current + (minutes if direction == "up" else -minutes) if relative else minutes
            valid_minutes(target, 1, 600)
            self._check_carryover(db, user_id, day)
            if restore and not current < target == plan["original_target"]:
                raise ValueError("Restoration requires today's reduced target and its original daily value.")
            if target == current or (direction == "down" and target > current) or (direction == "up" and target < current):
                raise ValueError("That amount does not make the requested change to today's target.")
            reason = RESTORED_TARGET if restore else EXPLICIT_TARGET
            number = self._insert(db, user_id, day, reason, plan, target)
        return {"id": number, "original_target": current, "proposed_target": target, "explicit_target": True,
                "explanation": f"Change today's target from {current} to {target} minutes? Your recurring goal stays the same."}

    @staticmethod
    def _check_carryover(db, user_id, day):
        # Approved moves are the ledger for both outgoing and incoming minutes.
        if db.execute(
                """SELECT 1 FROM recovery_proposals p JOIN recovery_moves m ON m.proposal_id=p.id
                   WHERE p.user_id=? AND p.status='approved' AND (p.day=? OR m.next_day=?) LIMIT 1""",
                (user_id, day, day)).fetchone():
            raise ValueError("Today's plan has approved carryover. Changing its target would affect transferred minutes.")

    def _insert(self, db, user_id, day, reason, plan, target):
        stamp = self.clock().isoformat()
        db.execute("UPDATE dm_dialogues SET state='CANCELLED' WHERE user_id=? AND day=? "
                   "AND state IN ('COLLECTING_SLOTS','AWAITING_CONFIRMATION')", (user_id, day))
        db.execute("UPDATE recovery_proposals SET status='cancelled',resolved_at=? "
                   "WHERE user_id=? AND day=? AND status='pending'", (stamp, user_id, day))
        result = db.execute(
            """INSERT INTO recovery_proposals(user_id,day,reason,original_target,proposed_target,plan_revision,created_at)
               VALUES(?,?,?,?,?,?,?)""", (user_id, day, reason, plan["target"], target, plan["revision"], stamp))
        record(db, user_id, day, "recovery_proposed", {"proposal_id": result.lastrowid, "reason": reason,
               "from": plan["target"], "to": target})
        return result.lastrowid

    def resolve(self, user_id, day, proposal_id, decision, *, db=None):
        valid_day(day)
        if decision not in {"approve", "reject", "cancel"}:
            raise ValueError("Choose approve, reject, or cancel")
        with self.store.transaction(db) as db:
            proposal = db.execute(
                "SELECT * FROM recovery_proposals WHERE id=? AND user_id=? AND day=?",
                (proposal_id, user_id, day),
            ).fetchone()
            if proposal is None or proposal["status"] != "pending":
                raise ValueError("No pending proposal found for you today")
            status = {"approve": "approved", "reject": "rejected", "cancel": "cancelled"}[decision]
            if decision == "approve":
                dialogue = db.execute("SELECT expires_at,goal_revision FROM dm_dialogues WHERE user_id=? AND proposal_id=?",
                                      (user_id, proposal_id)).fetchone()
                if dialogue and self.clock() >= datetime.fromisoformat(dialogue["expires_at"]):
                    raise ValueError("That proposal expired. Please send the request again.")
                plan = self.store.plan_snapshot(db, user_id, day)
                if (plan["revision"] != proposal["plan_revision"] or plan["target"] != proposal["original_target"]
                        or dialogue and dialogue["goal_revision"] != self.store.goal_revision(db, user_id)):
                    raise ValueError("Your plan changed; request a new proposal with /recover")
                if proposal["reason"] in {EXPLICIT_TARGET, RESTORED_TARGET}:
                    self._check_carryover(db, user_id, day)
                move = db.execute("SELECT * FROM recovery_moves WHERE proposal_id=?", (proposal_id,)).fetchone()
                if move:
                    latest = db.execute("SELECT MAX(id) FROM progress_events WHERE user_id=? AND day=?",
                                        (user_id, day)).fetchone()[0]
                    future = self.store.plan_snapshot(db, user_id, move["next_day"])
                    if (latest != move["report_id"] or future["title"] != move["next_title"]
                            or future["target"] != move["next_target"] or future["revision"] != move["next_revision"]):
                        raise ValueError("Progress or tomorrow's plan changed. Please request a new proposal.")
                    self.store.plan(db, user_id, move["next_day"])
                    remaining = proposal["original_target"] - proposal["proposed_target"]
                    db.execute("UPDATE daily_goals SET target=target+?,revision=revision+1 WHERE user_id=? AND day=?",
                               (remaining, user_id, move["next_day"]))
                    record(db, user_id, move["next_day"], "minutes_rescheduled",
                           {"proposal_id": proposal_id, "from_day": day, "minutes": remaining})
                self.store.plan(db, user_id, day)
                db.execute("UPDATE daily_goals SET target=?,revision=revision+1 WHERE user_id=? AND day=?",
                           (proposal["proposed_target"], user_id, day))
            db.execute("UPDATE recovery_proposals SET status=?,resolved_at=? WHERE id=?",
                       (status, self.clock().isoformat(), proposal_id))
            db.execute("UPDATE dm_dialogues SET state=? WHERE user_id=? AND proposal_id=?",
                       ("COMPLETED" if decision == "approve" else "CANCELLED", user_id, proposal_id))
            record(db, user_id, day, "recovery_" + status,
                   {"proposal_id": proposal_id, "from": proposal["original_target"], "to": proposal["proposed_target"]})
        return status
