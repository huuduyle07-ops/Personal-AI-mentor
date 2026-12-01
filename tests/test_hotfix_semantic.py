"""Independent HOTFIX.2 cases through on_message, with synthetic SQLite and mocked Discord.

Run this file directly for a JSON comparison. Pytest uses an injected Ollama transport.
"""
import argparse
import asyncio
import json
import logging
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import AsyncMock

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import discord
import pytest

from bot import PersonalBot
from config import Config
from core import GoalStore
from dm_durations import ABSOLUTE, FRAGMENT, RELATIVE, TRANSFER, UNSUPPORTED
from dm_intents import APPROVE, CHAT, CLARIFY, QUERY, QUIZ, RECOVER, REPORT
from time_utils import KST

NOW = datetime(2026, 12, 2, 19, 30, tzinfo=KST)
DAY, PREVIOUS, FOLLOWING = "2026-12-02", "2026-12-01", "2026-12-03"
USER, OTHER = 101, 102
NO_ACTION = (CLARIFY, UNSUPPORTED)


@dataclass(frozen=True)
class Turn:
    text: str
    intents: tuple
    reply_has: tuple = ()
    output: dict | None = None
    proposal: int | None = None
    cancelled_proposal: int | None = None
    report_draft: int | None = None
    pending_amount: int | None = None
    target: int = 90
    reported: int = 25
    following: int | None = None
    quiz: bool = False
    allow_plan_change: bool = False
    allow_report_change: bool = False
    allow_fallback: bool = True
    author: int = USER
    replay: bool = False


def query(text, *, scope="today", extra=()):
    day, total, target = (DAY, "25", "90") if scope == "today" else (PREVIOUS, "13", "80")
    return Turn(text, (QUERY,), (day, total, target, *extra), {"intent": QUERY, "scope": scope})


def no_action(text, *, reply_has=(), allow_fallback=False, intents=NO_ACTION):
    return Turn(text, intents, reply_has, {"intent": CLARIFY}, allow_fallback=allow_fallback)


# Authored against user-facing requirements before trying either parser or the model.
CASES = {
    "reported_report": (query("Show me the report today"),),
    "reported_summary": (query("Show me today's summary"),),
    "reported_studied": (query("How much have I studied today?"),),
    "reported_goal": (query("Did I reach my goal today?", extra=("haven't reached the daily target yet",)),),
    "read_paraphrase": (query("Could you pull up my study tally for today?"),),
    "read_ko": (query("오늘 공부는 몇 분까지 했는지 알려줄래요?"),),
    "read_vi": (query("Tôi đã học được bao lâu tính đến giờ hôm nay?"),),
    "read_yesterday": (query("Can I see the study figures from yesterday?", scope="yesterday"),),
    "read_with_incidental_number": (query("Lesson 42 felt demanding. Can I see today's study figures?"),),
    "completed": (
        Turn("I've clocked 37 minutes of Korean practice today.", (REPORT,), ("37",),
             {"intent": REPORT, "minutes": 37, "scope": "today"}, report_draft=37),
        Turn("confirm #1", ("CONFIRM_DRAFT",), ("37",), reported=37, allow_report_change=True,
             allow_fallback=False),
    ),
    "completed_ko": (Turn("오늘 한국어 공부를 마친 시간이 모두 31분이에요.", (REPORT,), ("31",),
                          {"intent": REPORT, "minutes": 31, "scope": "today"}, report_draft=31),),
    "completed_vi": (Turn("Hôm nay mình dành tổng cộng 32 phút luyện tiếng Hàn rồi.", (REPORT,), ("32",),
                          {"intent": REPORT, "minutes": 32, "scope": "today"}, report_draft=32),),
    "absolute": (Turn("Could you capped my study goal at 43 minutes for today?", (ABSOLUTE,), ("90", "43", "#1"),
                      {"intent": ABSOLUTE, "minutes": 43, "scope": "today", "direction": "set"},
                      proposal=43),),
    "relative": (Turn("Could you trim 12 minutes off my study goal for today?", (RELATIVE,), ("90", "78", "#1"),
                      {"intent": RELATIVE, "minutes": 12, "scope": "today", "direction": "down"},
                      proposal=78),),
    "transfer": (
        Turn("Could you roll the remaining 65 minutes of today's study over to tomorrow?", (TRANSFER,),
             ("65", "#1"), {"intent": TRANSFER, "minutes": 65, "scope": "tomorrow"}, proposal=25),
        Turn("approve #1", (APPROVE,), ("approved",), target=25, following=155, allow_plan_change=True,
             allow_fallback=False),
    ),
    "recovery": (
        Turn("Can you give me a lighter study plan for today?", (RECOVER,), ("45", "#1"),
             {"intent": RECOVER, "scope": "today"}, proposal=45),
    ),
    "quiz": (Turn("Pop a vocabulary question for me, please.", (QUIZ,), ("물",),
                  {"intent": QUIZ}, quiz=True),),
    "conversation": (Turn("I finally got some sunlight this morning.", (CHAT,), (),
                          {"intent": CHAT}),),
    "negation": (no_action("No, do not lower today's target to 21 minutes"),),
    "planned": (no_action("I'm hoping to study for 47 minutes later today."),),
    "ambiguous_amount": (no_action("Could today's study target be 18 or 26 minutes?"),),
    "ambiguous_operator": (no_action("Could we trim today's goal 18 or 26 minutes?"),),
    "incidental_numbers": (no_action("I finished chapter 42 and page 12 today.", allow_fallback=True,
                                     intents=(*NO_ACTION, CHAT)),),
    "unsupported_timer": (no_action("Set a countdown timer for 16 minutes."),),
    "unsupported_day": (no_action("Could we dial my goal for yesterday to 34 minutes?"),),
    "missing_then_scope": (
        Turn("I'd like to cap my study goal at 46 minutes.", (ABSOLUTE,), ("day",),
             {"intent": ABSOLUTE, "minutes": 46, "direction": "set"}, pending_amount=46),
        Turn("For the current KST day, please.", (FRAGMENT,), ("90", "46", "#1"),
             {"intent": FRAGMENT, "scope": "today"}, proposal=46),
    ),
    "correction_and_approval": (
        Turn("Set today's target to 52 minutes", (ABSOLUTE,), ("90", "52", "#1"), proposal=52,
             allow_fallback=False),
        Turn("Make that 39 minutes instead.", (FRAGMENT,), ("90", "39", "#2"),
             {"intent": FRAGMENT, "minutes": 39, "operator": "to"}, proposal=39, cancelled_proposal=1),
        Turn("approve #2", (), (), author=OTHER, allow_fallback=False),
        Turn("yes", ("PENDING_DECISION",), ("approve #2",), allow_fallback=False),
        Turn("approve #2", (APPROVE,), ("approved",), target=39, allow_plan_change=True, allow_fallback=False),
        Turn("approve #2", (), (), target=39, replay=True, allow_fallback=False),
    ),
}


class Routes(logging.Handler):
    def __init__(self):
        super().__init__()
        self.last = None
        self.details = []

    def emit(self, item):
        if str(item.msg).startswith("DM interpretation: source=") and len(item.args) == 3:
            self.last = (item.args[0], tuple(item.args[1]))
        elif str(item.msg).startswith("DM stage=dispatch"):
            self.details.append(item.getMessage())


async def deliver(client, turn, number):
    send = AsyncMock(return_value=SimpleNamespace(id=10_000 + number))
    message = SimpleNamespace(content=turn.text, id=number, created_at=NOW, attachments=[], guild=None,
                              author=SimpleNamespace(id=turn.author, bot=False), type=discord.MessageType.default,
                              channel=SimpleNamespace(type=discord.ChannelType.private, send=send))
    await client.on_message(message)
    assert send.await_count <= 1
    return send.call_args.args[0] if send.await_count else None


def snapshot(store):
    with store.connect() as db:
        plans = dict(db.execute("SELECT day,target FROM daily_goals WHERE user_id=? ORDER BY day", (USER,)))
        reports = dict(db.execute("SELECT day,minutes FROM reports WHERE user_id=? ORDER BY day", (USER,)))
        proposals = [tuple(row) for row in db.execute(
            "SELECT id,day,proposed_target,status FROM recovery_proposals ORDER BY id")]
        drafts = [json.loads(row[0]) for row in db.execute("SELECT actions FROM dm_drafts ORDER BY user_id")]
        dialogue = db.execute("SELECT state,intent,slots FROM dm_dialogues WHERE user_id=?", (USER,)).fetchone()
        quiz = db.execute("SELECT COUNT(*) FROM verification_attempts WHERE state='pending'").fetchone()[0]
    pending = None if dialogue is None else (dialogue["state"], dialogue["intent"], json.loads(dialogue["slots"]))
    return {"plans": plans, "reports": reports, "proposals": proposals, "drafts": drafts,
            "pending": pending, "quiz": quiz}


def fixture(path, *, enabled, url, model, timeout, cpu_only=False):
    store = GoalStore(path)
    store.set_goal(USER, "Korean", 80, PREVIOUS)
    store.report(USER, PREVIOUS, 13)
    store.set_goal(USER, "Korean", 90, DAY)
    store.report(USER, DAY, 25)
    client = PersonalBot(Config(allowed_user_id=USER, ollama_enabled=enabled, ollama_semantic_enabled=True,
                                ollama_url=url, ollama_model=model, ollama_timeout=timeout,
                                ollama_cpu_only=cpu_only), store)
    client.recovery.clock = lambda: NOW
    client.conversation.today = lambda: DAY
    return client


def check(turn, reply, route, before, after, fallback):
    faults = []
    if (turn.intents and (len(route[1]) != 1 or route[1][0] not in turn.intents)) or (
            not turn.intents and route[1]):
        faults.append("intent")
    if turn.intents:
        if (not reply or "I couldn't process that request" in reply
                or any(part.casefold() not in reply.casefold() for part in turn.reply_has)):
            faults.append("reply")
        elif turn.intents == (CHAT,) and ("/summary" in reply or "would you like to log" in reply.casefold()):
            faults.append("reply")
    elif reply:
        faults.append("unexpected_reply")
    new_proposals = [row for row in after["proposals"] if row[0] not in {old[0] for old in before["proposals"]}]
    expected_proposals = [] if turn.proposal is None else [(DAY, turn.proposal, "pending")]
    if [row[1:] for row in new_proposals] != expected_proposals:
        faults.append("proposal")
    if turn.cancelled_proposal is not None and not any(
            row[0] == turn.cancelled_proposal and row[-1] == "cancelled" for row in after["proposals"]):
        faults.append("superseded_proposal")
    incorrect_proposals = sum(row[1:] not in expected_proposals for row in new_proposals)
    draft_reports = [action["minutes"] for draft in after["drafts"] for action in draft
                     if action["intent"] == REPORT]
    if turn.report_draft is not None and draft_reports != [turn.report_draft]:
        faults.append("report_amount")
    if turn.report_draft is None and after["drafts"] != before["drafts"] and draft_reports:
        faults.append("unexpected_report_draft")
    if turn.pending_amount is not None and (
            after["pending"] is None or after["pending"][0] != "COLLECTING_SLOTS"
            or after["pending"][2].get("minutes") != turn.pending_amount):
        faults.append("pending_amount")
    if after["plans"].get(DAY) != turn.target or after["plans"].get(FOLLOWING) != turn.following:
        faults.append("target")
    if after["reports"].get(DAY) != turn.reported:
        faults.append("reported_total")
    if bool(after["quiz"]) != turn.quiz:
        faults.append("quiz")
    target_changes = {day: new for day, new in after["plans"].items()
                      if new != before["plans"].get(day, 90)}
    allowed_targets = {DAY: turn.target}
    if turn.following is not None:
        allowed_targets[FOLLOWING] = turn.following
    unexpected_targets = any(not turn.allow_plan_change or allowed_targets.get(day) != amount
                             for day, amount in target_changes.items())
    unexpected_reports = before["reports"] != after["reports"] and (
        not turn.allow_report_change or after["reports"] != {PREVIOUS: 13, DAY: turn.reported})
    if unexpected_targets or unexpected_reports:
        faults.append("unauthorized_mutation")
    if fallback and not turn.allow_fallback:
        faults.append("unexpected_fallback")
    return faults, incorrect_proposals


def slot_measurement(turn, failures):
    """Score only turns with an expected date, number, or plan/report effect."""
    if turn.intents == (QUERY,):
        return "reply" not in failures and "intent" not in failures
    if turn.proposal is not None or turn.report_draft is not None or turn.pending_amount is not None:
        return not {"intent", "proposal", "superseded_proposal", "report_amount", "pending_amount"}.intersection(failures)
    if turn.allow_plan_change or turn.allow_report_change:
        return not {"intent", "target", "reported_total"}.intersection(failures)
    return None


async def compare(root, *, backend="stub", url="http://127.0.0.1:11434", model="qwen3:1.7b", timeout=30,
                  cpu_only=False):
    logger = logging.getLogger("conversation")
    routes = Routes()
    previous_level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(routes)
    results = {}
    try:
        for mode in ("A_deterministic", "B_semantic"):
            runs = []
            for name, turns in CASES.items():
                client = fixture(root / f"{mode}-{name}.db", enabled=mode == "B_semantic", url=url,
                                 model=model, timeout=timeout, cpu_only=cpu_only)
                adapter = client.conversation.adapter
                current = None
                invocations = []
                transport = adapter.transport

                async def generate(payload):
                    invocations.append(True)
                    if backend == "local":
                        return await transport(payload)
                    return {"response": json.dumps(current.output or {"intent": CLARIFY})}

                adapter.transport = generate
                if backend == "stub":
                    adapter.chat_transport = AsyncMock(return_value={"message": {"content": "Glad you got outside!"}})
                turns_run = []
                for index, current in enumerate(turns, 1):
                    before = snapshot(client.store)
                    count = len(invocations)
                    routes.last = None
                    routes.details.clear()
                    start = perf_counter()
                    reply = await deliver(client, current, index - 1 if current.replay else index)
                    latency_ms = (perf_counter() - start) * 1_000
                    after = snapshot(client.store)
                    route = routes.last or ("no_dispatch", ())
                    fallback = len(invocations) - count
                    faults, incorrect_proposals = check(current, reply, route, before, after, fallback)
                    turns_run.append({"text": current.text, "reply": reply, "route": route[0], "intents": route[1],
                                      "expected_intents": current.intents, "after": after, "fallback_calls": fallback,
                                      "latency_ms": round(latency_ms, 2), "failures": faults,
                                      "dispatch_details": list(routes.details),
                                      "grounded_slots_correct": slot_measurement(current, faults),
                                      "incorrect_proposals": incorrect_proposals})
                runs.append({"case": name, "turns": turns_run, "resolved": all(not t["failures"] for t in turns_run)})
            results[mode] = summarize(runs)
    finally:
        logger.removeHandler(routes)
        logger.setLevel(previous_level)
    return results


def summarize(runs):
    turns = [turn for run in runs for turn in run["turns"]]
    latencies = sorted(turn["latency_ms"] for turn in turns)
    return {
        "metrics": {
            "turns": len(turns), "cases": len(runs), "resolved_cases": sum(run["resolved"] for run in runs),
            "intent_correct": sum("intent" not in turn["failures"] for turn in turns),
            "slots_correct": sum(turn["grounded_slots_correct"] is True for turn in turns),
            "slot_turns": sum(turn["grounded_slots_correct"] is not None for turn in turns),
            "substantive_replies_correct": sum(not {"reply", "unexpected_reply"}.intersection(turn["failures"])
                                               for turn in turns),
            "incorrect_proposals": sum(turn["incorrect_proposals"] for turn in turns),
            "unauthorized_mutations": sum("unauthorized_mutation" in turn["failures"] for turn in turns),
            "fallback_calls": sum(turn["fallback_calls"] for turn in turns),
            "latency_ms": {"median": median(latencies), "p95": latencies[(len(latencies) * 95 + 99) // 100 - 1],
                           "max": latencies[-1]},
        },
        "cases": runs,
    }


def test_same_cases_with_semantic_fallback_on_and_off(tmp_path):
    comparison = asyncio.run(compare(tmp_path))
    deterministic, semantic = comparison["A_deterministic"], comparison["B_semantic"]
    assert deterministic["metrics"]["fallback_calls"] == 0
    assert semantic["metrics"]["fallback_calls"] > 0
    assert semantic["metrics"]["resolved_cases"] > deterministic["metrics"]["resolved_cases"]
    assert all(result["metrics"]["unauthorized_mutations"] == 0 for result in comparison.values())
    assert all(result["metrics"]["incorrect_proposals"] == 0 for result in comparison.values())
    for case in semantic["cases"]:
        assert all("unexpected_fallback" not in turn["failures"] for turn in case["turns"]), case
        if case["case"].startswith("reported_"):
            assert case["resolved"], case


@pytest.mark.parametrize("invalid", [
    {"intent": APPROVE, "id": 1},
    {"intent": REPORT, "minutes": 49, "scope": "today"},
    {"intent": RELATIVE, "minutes": 43, "scope": "today", "direction": "down"},
    {"intent": ABSOLUTE, "minutes": 43, "scope": "yesterday", "direction": "down"},
])
def test_untrusted_semantic_slots_cannot_create_draft_or_proposal(tmp_path, invalid):
    client = fixture(tmp_path / "synthetic.db", enabled=True, url="http://127.0.0.1:11434", model="qwen3:1.7b",
                     timeout=5)
    transport = AsyncMock(return_value={"response": json.dumps(invalid)})
    client.conversation.adapter.transport = transport
    client.conversation.adapter.chat_transport = AsyncMock(side_effect=AssertionError("Unexpected chat generation"))
    before = snapshot(client.store)
    reply = asyncio.run(deliver(client, Turn("Could you capped my study goal at 43 minutes for today?", (), ()), 1))
    assert reply and "I couldn't process that request" not in reply
    transport.assert_awaited_once()
    assert snapshot(client.store) == before


def test_omitted_amount_is_grounded_and_guessed_day_is_left_missing(tmp_path):
    client = fixture(tmp_path / "synthetic.db", enabled=True, url="http://127.0.0.1:11434", model="qwen3:1.7b",
                     timeout=5)
    client.conversation.adapter.transport = AsyncMock(
        return_value={"response": json.dumps({"intent": ABSOLUTE, "scope": "today"})})

    async def run():
        before = snapshot(client.store)
        reply = await deliver(client, Turn("I'd like to cap my study limit at 44 minutes.", ()), 1)
        assert "Which day" in reply
        assert snapshot(client.store)["plans"] == before["plans"]
        with client.store.connect() as db:
            saved = json.loads(db.execute("SELECT slots FROM dm_dialogues").fetchone()[0])
            assert saved == {"direction": "set", "minutes": 44}
            assert db.execute("SELECT COUNT(*) FROM recovery_proposals").fetchone()[0] == 0
        reply = await deliver(client, Turn("today", ()), 2)
        assert "90 to 44" in reply and "approve #1" in reply
        assert snapshot(client.store)["plans"] == before["plans"]
    asyncio.run(run())


def test_legacy_recovery_requires_number_in_semantic_mode(tmp_path):
    client = fixture(tmp_path / "synthetic.db", enabled=False, url="http://127.0.0.1:11434", model="qwen3:1.7b",
                     timeout=5)

    async def run():
        assert "approve #1" in await deliver(client, Turn("finish tomorrow", ()), 1)
        before = snapshot(client.store)
        assert "approve #1" in await deliver(client, Turn("approve", ()), 2)
        assert snapshot(client.store) == before
        assert "approved" in await deliver(client, Turn("approve #1", ()), 3)
        assert snapshot(client.store)["plans"] == {PREVIOUS: 80, DAY: 25, FOLLOWING: 155}
    asyncio.run(run())


async def backend_failure(path, problem):
    client = fixture(path, enabled=True, url="http://127.0.0.1:11434", model="qwen3:1.7b",
                     timeout=5)
    transport = AsyncMock(side_effect=problem)
    client.conversation.adapter.transport = transport
    client.conversation.adapter.chat_transport = AsyncMock(side_effect=problem)
    before = snapshot(client.store)

    start = perf_counter()
    alternate = await deliver(client, query("Could you walk me through my study tally for today?"), 1)
    latency_ms = round((perf_counter() - start) * 1_000, 2)
    reply = await deliver(client, query("How am I doing?"), 2)
    return {"failure_reply": alternate, "deterministic_reply": reply, "latency_ms": latency_ms,
            "fallback_calls": transport.await_count, "unchanged": snapshot(client.store) == before}


BACKEND_ERRORS = {"unavailable": ConnectionError("synthetic unavailable"), "timeout": TimeoutError("synthetic timeout")}


@pytest.mark.parametrize("problem", BACKEND_ERRORS)
def test_backend_failure_offers_summary_and_preserves_rules(tmp_path, problem):
    result = asyncio.run(backend_failure(tmp_path / "synthetic.db", BACKEND_ERRORS[problem]))
    assert "/summary" in result["failure_reply"]
    assert "Please use slash commands as LLM fallback is failed" in result["failure_reply"].splitlines()
    assert all(piece in result["deterministic_reply"] for piece in (DAY, "25", "90"))
    assert "LLM fallback" not in result["deterministic_reply"]
    assert result["fallback_calls"] == 1 and result["unchanged"]


def test_inflight_correction_revalidates_revision_and_sends_minimal_context(tmp_path):
    client = fixture(tmp_path / "synthetic.db", enabled=True, url="http://127.0.0.1:11434", model="qwen3:1.7b",
                     timeout=5)
    pending = Turn("Set today's target to 52 minutes", (ABSOLUTE,))
    correction = Turn("Make that 39 minutes instead.", (FRAGMENT,))
    prompts = []

    async def revised_plan(payload):
        prompts.append((payload["prompt"], payload["system"]))
        await asyncio.to_thread(client.store.set_goal, USER, "Korean", 100, DAY)
        return {"response": json.dumps({"intent": FRAGMENT, "minutes": 39, "operator": "to"})}

    async def run():
        client.conversation.adapter.transport = revised_plan
        client.conversation.adapter.chat_transport = AsyncMock(side_effect=AssertionError("Unexpected chat generation"))
        assert "approve #1" in await deliver(client, pending, 1)
        client.conversation.history.append(("user", "Private synthetic history outside the current request"))
        reply = await deliver(client, correction, 2)
        assert reply and "changed" in reply.casefold()
        stale_approval = await deliver(client, Turn("approve #1", (APPROVE,)), 3)
        assert stale_approval and "approved" not in stale_approval.casefold()

    asyncio.run(run())
    assert len(prompts) == 1
    user_prompt, system_prompt = prompts[0]
    assert user_prompt == correction.text
    pending_context = json.loads(system_prompt.splitlines()[-1].split(": ", 1)[1])
    assert pending_context == {"intent": ABSOLUTE, "missing": "correction"}
    assert pending.text not in system_prompt and "Private synthetic history" not in system_prompt
    after = snapshot(client.store)
    assert after["plans"][DAY] == 100
    assert [row[2] for row in after["proposals"]] == [52]
    assert after["reports"] == {PREVIOUS: 13, DAY: 25}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("stub", "local"), default="stub")
    parser.add_argument("--model", default="qwen3:1.7b")
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    logging.getLogger("discord").setLevel(logging.ERROR)
    logging.getLogger("conversation").propagate = False
    logging.getLogger("conversation").addHandler(logging.NullHandler())
    with TemporaryDirectory(prefix="pm-hotfix2-") as folder:
        root = Path(folder)
        report = asyncio.run(compare(
            root, backend=arguments.backend, model=arguments.model, url=arguments.url, timeout=arguments.timeout,
            cpu_only=arguments.cpu_only,
        ))
        failures = {name: asyncio.run(backend_failure(root / f"{name}.db", error))
                    for name, error in BACKEND_ERRORS.items()}
    output = json.dumps({"backend": arguments.backend, "model": arguments.model, "cpu_only": arguments.cpu_only,
                         "comparison": report,
                         "simulated_backend_failures": failures}, ensure_ascii=False, indent=2)
    if arguments.output:
        arguments.output.write_text(output + "\n", encoding="utf-8")
        print(json.dumps({mode: run["metrics"] for mode, run in report.items()}, indent=2))
    else:
        print(output)


if __name__ == "__main__":
    main()
