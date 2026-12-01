import asyncio
import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import discord
import pytest

from bot import PersonalBot
from config import Config
from conversation import Conversation
from core import GoalStore
from dm_dialogue import State, WINDOW
from dm_durations import ABSOLUTE, FRAGMENT, RELATIVE, RESTORE, TRANSFER, UNSUPPORTED, duration_candidate
from dm_intents import REPORT, SCHEMA, rule_actions
from llm_adapter import OllamaAdapter
from recovery import Recovery
from time_utils import KST
from verification import Verification

USER, OTHER = 101, 102
DAY, NEXT = "2026-11-29", "2026-11-30"
START = datetime(2026, 11, 29, 23, 20, tzinfo=KST)


@pytest.mark.parametrize("text,intent,slots", [
    ("Can we set back to 30 minutes?", RESTORE, {"minutes": 30, "direction": "set"}),
    ("Today would be 30 minutes", FRAGMENT, {"minutes": 30, "scope": "today", "operator": "to"}),
    ("Reduce today's target by 10 minutes", RELATIVE, {"minutes": 10, "direction": "down", "scope": "today"}),
    ("Reduce today's target to 10 minutes", ABSOLUTE, {"minutes": 10, "direction": "down", "scope": "today"}),
    ("Giảm mục tiêu hôm nay đi 10 phút", RELATIVE, {"minutes": 10, "direction": "down", "scope": "today"}),
    ("Đặt lại mục tiêu hôm nay về 30 phút được không?", RESTORE,
     {"minutes": 30, "direction": "set", "scope": "today"}),
    ("오늘 목표를 10분만큼 줄여 주세요", RELATIVE, {"minutes": 10, "direction": "down", "scope": "today"}),
    ("오늘 목표를 10분으로 줄여 주세요", ABSOLUTE, {"minutes": 10, "direction": "down", "scope": "today"}),
    ("오늘 30분으로 되돌려 주세요", RESTORE, {"minutes": 30, "direction": "set", "scope": "today"}),
    ("Shift 10 minutes from today to tomorrow", TRANSFER, {"minutes": 10, "scope": "tomorrow"}),
    ("내일로 10분", FRAGMENT, {"minutes": 10, "scope": "tomorrow"}),
    ("I have studied 25 minutes today", REPORT, {"minutes": 25}),
    ("I plan to study 25 minutes today", UNSUPPORTED, {"reason": "planned"}),
    ("Don't reduce today's target to 10 minutes", UNSUPPORTED, {"reason": "negated"}),
    ("목표를 10분으로 바꾸지 마세요", UNSUPPORTED, {"reason": "negated"}),
    ("Đừng đổi mục tiêu hôm nay thành 10 phút", UNSUPPORTED, {"reason": "negated"}),
    ("Set a 30 minute timer", UNSUPPORTED, {"reason": "out_of_scope"}),
    ("Set today's target to 20 minutes or 25 minutes", UNSUPPORTED, {}),
    ("Set the daily goal to 25 minutes", ABSOLUTE, {"minutes": 25, "scope": "recurring", "direction": "set"}),
    ("Set today's target to 25 minutes for tomorrow", ABSOLUTE,
     {"minutes": 25, "scope": "conflicting", "direction": "set"}),
])
def test_duration_grammar(text, intent, slots):
    parsed = duration_candidate(text, rule_actions(text))
    assert (parsed.intent, parsed.slots) == (intent, slots)


@pytest.fixture
def runtime(store):
    clock = SimpleNamespace(now=START)
    store.set_goal(USER, "Korean", 30, DAY)
    transport = AsyncMock(side_effect=AssertionError("Deterministic turns must skip the backend"))

    def start():
        fresh = GoalStore(store.path)
        recovery = Recovery(fresh, clock=lambda: clock.now)
        adapter = OllamaAdapter(Config(ollama_enabled=True), transport)
        return Conversation(fresh, USER, adapter, recovery, Verification(fresh), lambda: clock.now.date().isoformat())

    return SimpleNamespace(clock=clock, store=store, transport=transport, start=start)


def row(store):
    with store.connect() as db:
        return db.execute("SELECT * FROM dm_dialogues WHERE user_id=?", (USER,)).fetchone()


def reduce(store, recovery):
    old = recovery.propose(USER, DAY, "synthetic obstacle")
    recovery.resolve(USER, DAY, old["id"], "approve")


def test_live_restoration_restart_interrupt_replay_and_identity(runtime):
    async def run():
        pm = runtime.start()
        reduce(runtime.store, pm.recovery)
        assert "Which day" in await pm.receive(USER, 1, "Can we set back to 30 minutes?", DAY)
        saved = row(runtime.store)
        assert saved["state"] == State.COLLECTING_SLOTS
        assert json.loads(saved["slots"]) == {"minutes": 30, "direction": "set"}
        assert saved["day"] == DAY and saved["revision"] == 2
        assert "15" in await pm.receive(USER, 2, "how am I doing?", DAY)
        assert dict(row(runtime.store)) == dict(saved)
        pm = runtime.start()
        assert await pm.receive(OTHER, 3, "Today would be 30 minutes", DAY) is None
        assert "from 15 to 30" in await pm.receive(USER, 3, "Today would be 30 minutes", DAY)
        assert await pm.receive(USER, 3, "Today would be 30 minutes", DAY) is None
        assert "approve #2" in await pm.receive(USER, 4, "yes", DAY)
        assert "approve #2" in await pm.receive(USER, 5, "approve", DAY)
        assert runtime.store.summary(USER, DAY)["target"] == 15
        assert await pm.receive(OTHER, 6, "approve #2", DAY) is None
        assert "approved" in await pm.receive(USER, 6, "approve #2", DAY)
        assert await pm.receive(USER, 6, "approve #2", DAY) is None
        assert row(runtime.store)["state"] == State.COMPLETED
        assert runtime.store.summary(USER, DAY)["target"] == 30
        assert runtime.store.summary(USER, DAY)["minutes"] is None
    asyncio.run(run())
    runtime.transport.assert_not_called()


def test_correction_and_cancel_reject_superseded_numbers(runtime):
    async def run():
        pm = runtime.start()
        assert "approve #1" in await pm.receive(USER, 1, "Reduce today's target by 10 minutes", DAY)
        assert "from 30 to 12" in await pm.receive(USER, 2, "Actually, to 12 minutes", DAY)
        assert "No pending" in await pm.receive(USER, 3, "approve #1", DAY)
        assert "cancelled" in await pm.receive(USER, 4, "never mind", DAY)
        assert "No pending" in await pm.receive(USER, 5, "approve #2", DAY)
        assert "today's target or" in await pm.receive(USER, 6, "Today would be 12 minutes", DAY)
        assert row(runtime.store)["state"] == State.CANCELLED
        assert runtime.store.summary(USER, DAY)["target"] == 30
    asyncio.run(run())


def test_explicit_negation_cancels_today_target_proposal(runtime):
    async def run():
        pm = runtime.start()
        await pm.receive(USER, 1, "Set today's target to 18 minutes", DAY)
        assert "cancelled" in await pm.receive(USER, 2, "Don't change today's target", DAY)
        assert "No pending" in await pm.receive(USER, 3, "approve #1", DAY)
        assert runtime.store.summary(USER, DAY)["target"] == 30
    asyncio.run(run())


def test_report_and_transfer_keep_separate_grounded_amounts(runtime):
    async def run():
        pm = runtime.start()
        assert "record today's completed" in await pm.receive(USER, 1, "Shift 10 minutes to tomorrow", DAY)
        assert "record 20 minutes" in await pm.receive(USER, 2, "I have studied 20 minutes today", DAY)
        assert "Recorded 20" in await pm.receive(USER, 3, "yes", DAY)
        assert "would be 20" in await pm.receive(USER, 4, "tomorrow", DAY)
        number = row(runtime.store)["proposal_id"]
        assert runtime.store.summary(USER, DAY)["target"] == 30
        assert "approved" in await pm.receive(USER, 5, f"approve #{number}", DAY)
        assert runtime.store.summary(USER, DAY)["target"] == 20
        assert runtime.store.summary(USER, NEXT)["target"] == 40
        assert "approved carryover" in await pm.receive(USER, 6, "Restore today's target to 30 minutes", DAY)
        assert runtime.store.summary(USER, DAY)["target"] == 20
        assert runtime.store.summary(USER, NEXT)["target"] == 40
        runtime.clock.now += timedelta(hours=1)
        assert "approved carryover" in await pm.receive(USER, 7, "Set today's target to 30 minutes", NEXT)
        assert runtime.store.summary(USER, NEXT)["target"] == 40
    asyncio.run(run())
    runtime.transport.assert_not_called()


@pytest.mark.parametrize("invalidated", ["expiry", "plan", "rollover"])
def test_stale_proposals_through_dm_and_domain(runtime, invalidated):
    async def run():
        pm = runtime.start()
        assert "approve #1" in await pm.receive(USER, 1, "Set today's target to 18 minutes", DAY)
        if invalidated == "expiry":
            runtime.clock.now += WINDOW
            with pytest.raises(ValueError, match="expired"):
                pm.recovery.resolve(USER, DAY, 1, "approve")
        elif invalidated == "plan":
            runtime.store.set_goal(USER, "Korean", 32, DAY)
            with pytest.raises(ValueError, match="plan changed"):
                pm.recovery.resolve(USER, DAY, 1, "approve")
        else:
            runtime.clock.now += timedelta(hours=1)
            assert "KST day changed" in await pm.receive(USER, 2, "approve #1", DAY)
        day = runtime.clock.now.date().isoformat()
        assert "approved" not in await pm.receive(USER, 3, "approve #1", day)
        assert row(runtime.store)["state"] == State.CANCELLED
        assert runtime.store.summary(USER, DAY)["target"] == (32 if invalidated == "plan" else 30)
    asyncio.run(run())


def test_fresh_day_proposal_does_not_materialize_a_plan_and_remains_applicable(runtime):
    async def run():
        pm = runtime.start()
        runtime.clock.now += timedelta(hours=1)
        assert "approve #1" in await pm.receive(USER, 1, "Set today's target to 21 minutes", NEXT)
        with runtime.store.connect() as db:
            assert db.execute("SELECT COUNT(*) FROM daily_goals WHERE day=?", (NEXT,)).fetchone()[0] == 0
        assert "30" in await pm.receive(USER, 2, "how am I doing?", NEXT)
        assert "approved" in await pm.receive(USER, 3, "approve #1", NEXT)
        assert runtime.store.summary(USER, NEXT)["target"] == 21
    asyncio.run(run())


def test_ambiguous_and_unrelated_requests_do_not_reach_inference_or_propose(runtime):
    async def run():
        pm = runtime.start()
        await pm.receive(USER, 1, "Reduce the target by 10 minutes", DAY)
        saved = dict(row(runtime.store))
        for number, text in enumerate((
                "Set a 30 minute timer", "Don't change the goal to 30 minutes",
                "I will study for 25 minutes today", "Set today's target to 10 or 20 minutes",
                "Today would be 10 minutes"), 2):
            assert await pm.receive(USER, number, text, DAY)
            assert dict(row(runtime.store)) == saved
        assert "from 30 to 20" in await pm.receive(USER, 7, "today", DAY)
        assert runtime.store.summary(USER, DAY)["target"] == 30
    asyncio.run(run())
    runtime.transport.assert_not_called()
    assert ABSOLUTE not in repr(SCHEMA)


def test_discord_delivery_restart_and_duplicate_approval(runtime):
    def start():
        pm = PersonalBot(Config(allowed_user_id=USER), GoalStore(runtime.store.path))
        pm.recovery.clock = lambda: runtime.clock.now
        pm.conversation.today = lambda: DAY
        return pm

    def incoming(text, number, user=USER):
        return SimpleNamespace(id=number, content=text, created_at=START, attachments=[], guild=None,
                               author=SimpleNamespace(id=user, bot=False), type=discord.MessageType.default,
                               channel=SimpleNamespace(type=discord.ChannelType.private, send=AsyncMock()))

    async def run():
        pm = start()
        await pm.on_message(incoming("오늘 목표를 5분만큼 줄여 주세요", 1))
        pm = start()
        intruder = incoming("승인 #1", 2, OTHER)
        await pm.on_message(intruder)
        intruder.channel.send.assert_not_called()
        answer = incoming("승인 #1", 2)
        await pm.on_message(answer)
        await pm.on_message(answer)
        assert answer.channel.send.await_count == 1
        assert runtime.store.summary(USER, DAY)["target"] == 25
    asyncio.run(run())
