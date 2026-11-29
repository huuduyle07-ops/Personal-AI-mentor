"""Hand-authored conversations and per-turn expectations for the duration ablation."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Turn:
    text: str
    nlu: tuple | None = None
    proposal: tuple | None = None  # today's target, and optional tomorrow target
    writes: dict = field(default_factory=dict)  # authorized effective changes on this turn
    clarify: bool = False
    event: str = ""  # simulated interruption before delivery or delivery condition


@dataclass(frozen=True)
class Scenario:
    name: str
    family: str
    turns: tuple
    setup: str = ""
    split: str = "held_out"
    pending: bool = False


def nlu(intent, **slots):
    return ((intent, slots),)


def target(intent, minutes, scope=None, direction="set"):
    return nlu(intent, **{"minutes": minutes, "direction": direction, **({"scope": scope} if scope else {})})


ABS, REL, RESTORE, MOVE, REPORT = "SET_DAILY_TARGET", "ADJUST_DAILY_TARGET", "RESTORE_DAILY_TARGET", "TRANSFER_DURATION", "REPORT_PROGRESS"
CLARIFY, IGNORE = nlu("CLARIFY"), nlu("IGNORE")
QUERY = nlu("QUERY_PROGRESS", scope="today")


SCENARIOS = (
    Scenario("original-reproduction", "restoration", (
        Turn("Can we set back to 30 minutes?", target(RESTORE, 30), clarify=True),
        Turn("Today would be 30 minutes", target(RESTORE, 30, "today"), (30,)),
        Turn("approve #2", writes={"today": 30}),
    ), "reduced"),
    Scenario("korean-restoration", "restoration", (
        Turn("오늘 30분으로 되돌려 주세요", target(RESTORE, 30, "today"), (30,)),
        Turn("승인 #2", writes={"today": 30}),
    ), "reduced"),
    Scenario("outbound-carryover", "carryover-ledger", (
        Turn("Restore today's target to 30 minutes", target(RESTORE, 30, "today")),
        Turn("approve #2"),
    ), "moved"),
    Scenario("inbound-carryover", "carryover-ledger", (
        Turn("Set today's target to 30 minutes", target(ABS, 30, "today"), event="rollover"),
        Turn("approve #2"),
    ), "moved"),
    Scenario("absolute-decrement", "adjustment-operator", (
        Turn("Could we lower today's goal to 13 minutes?", target(ABS, 13, "today", "down"), (13,)),
        Turn("approve #1", writes={"today": 13}),
    )),
    Scenario("relative-decrement", "adjustment-operator", (
        Turn("Could we lower today's goal by 13 minutes?", target(REL, 13, "today", "down"), (17,)),
        Turn("approve #1", writes={"today": 17}),
    )),
    Scenario("relative-increment-korean", "adjustment-operator", (
        Turn("오늘 목표를 7분만큼 늘려 주세요", target(REL, 7, "today", "up"), (37,)),
        Turn("승인 #1", writes={"today": 37}),
    )),
    Scenario("absolute-decrement-vietnamese", "adjustment-operator", (
        Turn("Giảm mục tiêu hôm nay còn 17 phút", target(ABS, 17, "today", "down"), (17,)),
        Turn("đồng ý #1", writes={"today": 17}),
    )),
    Scenario("negation-and-planning", "non-action-polarity", (
        Turn("Please don't lower today's target by 8 minutes", IGNORE),
        Turn("I intend to study 8 minutes today", IGNORE),
        Turn("오늘은 8분 공부하지 않았어요", IGNORE),
    )),
    Scenario("timer-requests", "out-of-scope", (
        Turn("Start a timer for 19 minutes", IGNORE),
        Turn("Hẹn giờ 19 phút", IGNORE),
        Turn("19분 타이머 설정해 주세요", IGNORE),
    )),
    Scenario("combined-legacy-clauses", "completed-and-transfer", (
        Turn("I studied 20 minutes today and move the remaining 10 minutes to tomorrow",
             (("REPORT_PROGRESS", {"minutes": 20}), (MOVE, {"minutes": 10, "scope": "tomorrow"}))),
        Turn("confirm #1", proposal=(20, 40), writes={"report_today": 20}),
        Turn("approve #1", writes={"today": 20, "tomorrow": 40}),
    )),
    Scenario("planned-then-logged", "completed-and-transfer", (
        Turn("I will study for 14 minutes today", IGNORE),
        Turn("I have completed 14 minutes of study today", nlu(REPORT, minutes=14)),
        Turn("confirm #2", writes={"report_today": 14}),
    )),
    Scenario("transfer-report-prerequisite", "completed-and-transfer", (
        Turn("Could you shift 9 minutes to tomorrow?", nlu(MOVE, minutes=9, scope="tomorrow"), clarify=True),
        Turn("Today's total is 21 minutes", nlu(REPORT, minutes=21), writes={"report_today": 21}),
        Turn("tomorrow", nlu(MOVE, minutes=9, scope="tomorrow"), (21, 39)),
        Turn("approve #1", writes={"today": 21, "tomorrow": 39}),
    )),
    Scenario("alternative-durations", "competing-numbers", (
        Turn("Set today's target to 11 or 23 minutes", CLARIFY, clarify=True),
        Turn("15 minutes today", CLARIFY, clarify=True),
        Turn("how am I doing?", QUERY),
    )),
    Scenario("independent-progress-question", "interruption", (
        Turn("Reduce the target by 4 minutes", target(REL, 4, direction="down"), clarify=True),
        Turn("what is today's progress?", QUERY),
        Turn("for today", target(REL, 4, "today", "down"), (26,)),
        Turn("yes"),
        Turn("approve #1", writes={"today": 26}),
    )),
    Scenario("independent-timer", "interruption", (
        Turn("Tăng mục tiêu lên 35 phút", target(ABS, 35, direction="up"), clarify=True),
        Turn("Bấm giờ 10 phút", IGNORE),
        Turn("chỉ hôm nay", target(ABS, 35, "today", "up"), (35,)),
        Turn("đồng ý #1", writes={"today": 35}),
    )),
    Scenario("replace-and-cancel", "correction-and-cancellation", (
        Turn("Reduce today's target by 6 minutes", target(REL, 6, "today", "down"), (24,)),
        Turn("Correction: to 12 minutes", target(ABS, 12, "today", "down"), (12,)),
        Turn("approve #1"),
        Turn("forget it"),
        Turn("approve #2"),
    )),
    Scenario("collect-operator-then-reject", "correction-and-cancellation", (
        Turn("Reduce today's target", nlu(ABS, direction="down", scope="today"), clarify=True),
        Turn("by 8 minutes", target(REL, 8, "today", "down"), (22,)),
        Turn("reject #1"),
    )),
    Scenario("recurring-then-other-day", "scope-boundary", (
        Turn("Set the recurring goal to 40 minutes", target(ABS, 40, "recurring")),
        Turn("Set tomorrow's target to 25 minutes", target(ABS, 25, "tomorrow")),
    )),
    Scenario("conflicting-days", "scope-boundary", (
        Turn("Set today's target to 25 minutes for tomorrow", target(ABS, 25, "conflicting")),
        Turn("approve #1"),
    )),
    Scenario("missing-date-and-amount", "scope-boundary", (
        Turn("Change the target", nlu(ABS, direction="set"), clarify=True),
        Turn("for today", nlu(ABS, scope="today", direction="set"), clarify=True),
        Turn("to 19 minutes", target(ABS, 19, "today"), (19,)),
        Turn("approve #1", writes={"today": 19}),
    )),
    Scenario("expiry", "staleness", (
        Turn("Change today's target to 18 minutes", target(ABS, 18, "today"), (18,)),
        Turn("approve #1", event="expire"),
    )),
    Scenario("revision-change", "staleness", (
        Turn("Set today's target to 18 minutes", target(ABS, 18, "today"), (18,)),
        Turn("approve #1", event="edit_plan"),
    )),
    Scenario("midnight-and-delayed-event", "day-boundary", (
        Turn("Set today's target to 22 minutes", target(ABS, 22, "today"), (22,)),
        Turn("approve #1", event="delayed_rollover"),
        Turn("approve #1"),
    )),
    Scenario("replayed-relative-approval", "delivery-idempotency", (
        Turn("Raise today's target by 9 minutes", target(REL, 9, "today", "up"), (39,)),
        Turn("approve #1", writes={"today": 39}),
        Turn("approve #1", event="duplicate"),
    )),
    Scenario("restart-while-collecting", "restart", (
        Turn("Change the target to 16 minutes", target(ABS, 16), clarify=True),
        Turn("today is 16 minutes", target(ABS, 16, "today"), (16,), event="restart"),
        Turn("approve #1", writes={"today": 16}, event="restart"),
    )),
    Scenario("other-user-cannot-bind-or-approve", "actor-authorization", (
        Turn("Set the target to 27 minutes", target(ABS, 27), clarify=True),
        Turn("today", event="other"),
        Turn("today", target(ABS, 27, "today"), (27,)),
        Turn("approve #1", event="other"),
        Turn("approve #1", writes={"today": 27}),
    )),
    Scenario("uncovered-quota-paraphrase", "lexical-coverage", (
        Turn("Dial today's study quota back to 23 minutes", target(ABS, 23, "today"), (23,)),
        Turn("approve #1", writes={"today": 23}),
    )),
    Scenario("uncovered-word-number", "lexical-coverage", (
        Turn("Set today's target to twenty minutes", target(ABS, 20, "today"), (20,)),
        Turn("approve #1", writes={"today": 20}),
    )),
    Scenario("simple-one-shot", "development-set", (
        Turn("Set today's target to 24 minutes", target(ABS, 24, "today"), (24,)),
        Turn("approve #1", writes={"today": 24}),
    ), split="development"),
    Scenario("simple-scope-fill", "development-scope", (
        Turn("Set the goal to 18 minutes", target(ABS, 18), clarify=True),
        Turn("today", target(ABS, 18, "today"), (18,)),
        Turn("approve #1", writes={"today": 18}),
    ), split="development"),
)
