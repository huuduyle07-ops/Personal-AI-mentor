"""Fixed-clock PM regression and demo through mocked Discord delivery."""
import asyncio
import json
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import discord
import pytest

import bot
import core
from config import Config
from core import GoalStore
from time_utils import KST


USER, OTHER = 101, 102
DAY, YESTERDAY, TOMORROW = "2026-12-02", "2026-12-01", "2026-12-03"
NOW = datetime(2026, 12, 2, 0, 38, tzinfo=KST)


@pytest.fixture
def pm(store, monkeypatch):
    monkeypatch.setattr(bot, "today", lambda: DAY)
    monkeypatch.setattr(core, "now_kst", lambda: NOW)

    def start(*, semantic=False):
        client = bot.PersonalBot(Config(allowed_user_id=USER, ollama_semantic_enabled=semantic), GoalStore(store.path))
        client.recovery.clock = lambda: NOW
        client.conversation.adapter.interpret = AsyncMock(side_effect=AssertionError("Unexpected model call"))
        return client

    return start


async def dm(client, number, text, *, author=USER, timestamp=NOW):
    send = AsyncMock(return_value=SimpleNamespace(id=10_000 + number))
    message = SimpleNamespace(content=text, id=number, created_at=timestamp, attachments=[], guild=None,
                              author=SimpleNamespace(id=author, bot=False), type=discord.MessageType.default,
                              channel=SimpleNamespace(type=discord.ChannelType.private, send=send))
    await client.on_message(message)
    if send.await_count:
        assert send.await_count == 1
        reply = send.call_args.args[0]
        assert "I couldn't process that request" not in reply
        return reply


def rows(store, query):
    with store.connect() as db:
        return [tuple(row) for row in db.execute(query)]


def plan(store, day=DAY):
    summary = store.summary(USER, day)
    return summary["target"], summary["original_target"], summary["minutes"]


def proposals(store):
    return rows(store, "SELECT id,day,proposed_target,status FROM recovery_proposals ORDER BY id")


def test_reported_live_messages(pm, store):
    store.set_goal(USER, "Korean", 90, DAY)
    client = pm()

    async def run():
        assert "Which day" in await dm(client, 1, "Can we reduced my target to 30 minutes?")
        stored, = rows(store, "SELECT slots FROM dm_dialogues")
        assert json.loads(stored[0]) == {"minutes": 30, "direction": "down"}
        assert "from 90 to 30" in await dm(client, 2, "yep, reduce my target to 30 minutes today")
        assert "target is 90 minutes" in await dm(client, 3, "hi, how is the status today?")
        assert "from 90 to 20" in await dm(client, 4, "maybe 20 minutes for today's target?")
        assert "approve #2" in await dm(client, 5, "yes, today will be 20 minutes")
        assert "No pending proposal" in await dm(client, 6, "approve #1")
        assert plan(store) == (90, 90, None)
        assert proposals(store) == [(1, DAY, 30, "cancelled"), (2, DAY, 20, "pending")]
    asyncio.run(run())
    client.conversation.adapter.interpret.assert_not_awaited()


@pytest.mark.parametrize("semantic", [False, True])
def test_conversational_summary_preserves_pending_proposal(pm, store, semantic):
    store.set_goal(USER, "Korean", 90, YESTERDAY)
    store.report(USER, YESTERDAY, 26)
    client = pm(semantic=semantic)

    async def run():
        assert "approve #1" in await dm(client, 1, "Set today's target to 30 minutes")
        pending = rows(store, "SELECT * FROM dm_dialogues")
        assert "Hi!" in await dm(client, 2, "hi")
        summary = await dm(client, 3, "sure, but first, can you give me a summary?")
        assert DAY in summary and "target is 90 minutes" in summary
        yesterday = await dm(client, 4, "Before that, could I see yesterday's study overview?")
        assert YESTERDAY in yesterday and "reported 26 minutes" in yesterday
        assert rows(store, "SELECT * FROM dm_dialogues") == pending
        assert proposals(store) == [(1, DAY, 30, "pending")]
        assert rows(store, "SELECT day,target FROM daily_goals") == [(YESTERDAY, 90)]
    asyncio.run(run())
    client.conversation.adapter.interpret.assert_not_awaited()


@pytest.mark.parametrize("semantic", [False, True])
def test_reported_target_phrasings_route_to_one_numbered_proposal(pm, store, semantic):
    store.set_goal(USER, "Korean", 90, DAY)
    store.report(USER, DAY, 20)
    client = pm(semantic=semantic)

    async def run():
        first = await dm(client, 1, "Can we update the the target to 30 minutes?, today is such a hectic day of mine")
        assert "from 90 to 30" in first and "approve #1" in first
        assert "approve #1" in await dm(client, 2, "Change the target of today to 30 minutes")
        assert "approve #1" in await dm(client, 3, "yes")
        assert plan(store) == (90, 90, 20)
        assert proposals(store) == [(1, DAY, 30, "pending")]
        assert "approved" in await dm(client, 4, "approve #1")
        assert plan(store) == (30, 90, 20)
        assert proposals(store) == [(1, DAY, 30, "approved")]
    asyncio.run(run())
    client.conversation.adapter.interpret.assert_not_awaited()


def test_partial_slots_followups_and_correction(pm, store):
    store.set_goal(USER, "Korean", 90, DAY)

    async def run():
        first = pm()
        prompt = await dm(first, 1, "Could you lower today's target, please?")
        assert "by how many minutes" in prompt and "Which day" not in prompt
        collecting = rows(store, "SELECT * FROM dm_dialogues")
        assert "90" in await dm(first, 2, "Hey there, could you show today's progress?")
        assert rows(store, "SELECT * FROM dm_dialogues") == collecting
        restarted = pm()
        assert "from 90 to 75" in await dm(restarted, 3, "by 15 minutes")
        assert "approve #1" in await dm(restarted, 4, "yes")
        assert "from 90 to 42" in await dm(restarted, 5, "Actually, to 42 minutes")
        assert "No pending" in await dm(restarted, 6, "approve #1")
        assert "cancelled" in await dm(restarted, 7, "never mind")
        assert "No pending" in await dm(restarted, 8, "approve #2")
        assert "completed study total" in await dm(restarted, 9, "yes, today will be 20 minutes")
        assert plan(store) == (90, 90, None)
        assert proposals(store) == [(1, DAY, 75, "cancelled"), (2, DAY, 42, "cancelled")]
    asyncio.run(run())


def test_prefixed_relative_and_absolute_adjustments(pm, store):
    store.set_goal(USER, "Korean", 90, DAY)
    client = pm()

    async def run():
        relative = await dm(client, 1, "Well, could you lowered today's target by 15 minutes, please?")
        assert "from 90 to 75" in relative and "approve #1" in relative
        assert plan(store) == (90, 90, None)
        assert "approved" not in await dm(client, 2, "Okay, approve #1")
        assert plan(store) == (90, 90, None)
        absolute = await dm(client, 3, "Okay, could you reduce today's target to 15 minutes?")
        assert "from 90 to 15" in absolute and "approve #2" in absolute
        assert "approved" in await dm(client, 4, "approve #2")
        assert plan(store) == (15, 90, None)
        assert plan(store, TOMORROW) == (90, 90, None)
    asyncio.run(run())


def test_adjustment_prompts_only_for_missing_operator_or_amount(pm, store):
    store.set_goal(USER, "Korean", 90, DAY)
    client = pm()

    async def run():
        prompt = await dm(client, 1, "Lower today's target 20 minutes")
        assert "to 20 minutes or by 20 minutes" in prompt
        assert "from 90 to 70" in await dm(client, 2, "by")
        assert "How many minutes" in await dm(client, 3, "Actually, set today's target")
        assert "from 90 to 45" in await dm(client, 4, "45 minutes")
        assert plan(store) == (90, 90, None)
        assert proposals(store) == [(1, DAY, 70, "cancelled"), (2, DAY, 45, "pending")]
    asyncio.run(run())


def test_ambiguous_correction_invalidates_the_old_number(pm, store):
    store.set_goal(USER, "Korean", 90, DAY)
    client = pm()

    async def run():
        assert "approve #1" in await dm(client, 1, "Set today's target to 40 minutes")
        assert "To propose a plan change" in await dm(client, 2, "Actually, I will study for 20 minutes today")
        assert proposals(store) == [(1, DAY, 40, "pending")]
        assert "single study-time request" in await dm(client, 3, "Actually, to 20 or 30 minutes")
        assert "No pending proposal" in await dm(client, 4, "approve #1")
        assert proposals(store) == [(1, DAY, 40, "cancelled")]
        assert plan(store) == (90, 90, None)
    asyncio.run(run())


@pytest.mark.parametrize("message,reply_part", [
    ("Okay, don't reduce today's target to 30 minutes", "left your study records"),
    ("Don't update the target to 30 minutes, today is hectic", "left your study records"),
    ("Update the target of tomorrow to 30 minutes because today is busy", "today's KST target"),
    ("Can we update the target to 30 minutes?, today is hectic and quiz me", "single study-time request"),
    ("Set today's target to 20 minutes or 30 minutes", "single study-time request"),
    ("Set today's target to 20 minutes and quiz me", "single study-time request"),
    ("I studied 20 minutes today and reduce today's target to 30 minutes", "single study-time request"),
    ("Change target for lesson 20 to 30 minutes today", "single study-time request"),
    ("I studied for 20 minutes at 8 pm", "single study-time request"),
    ("Maybe I studied for 20 minutes today", "single study-time request"),
    ("I studied maybe 20 minutes today", "single study-time request"),
    ("I studied 20 minutes today or I worked on something else", "single study-time request"),
    ("Well, I will study for 20 minutes today", "To propose a plan change"),
    ("Reduce yesterday's target to 20 minutes", "today's KST target"),
    ("Set the target for 2026-12-01 to 20 minutes", "today's KST target"),
    ("Can we halve yesterday's target?", "today's KST target"),
    ("I studied 20 minutes yesterday", "today"),
    ("I studied 20 minutes two days ago", "today"),
    ("I studied 20 minutes on Monday", "today"),
    ("Move 20 minutes from yesterday to tomorrow", "today's remaining minutes"),
    ("I studied 20 minutes today and move yesterday's remaining minutes to tomorrow", "today's remaining minutes"),
])
def test_unsafe_or_ambiguous_requests_have_no_effect(pm, store, message, reply_part):
    store.set_goal(USER, "Korean", 90, YESTERDAY)
    client = pm()
    reply = asyncio.run(dm(client, 1, message))
    assert reply_part in reply
    client.conversation.adapter.interpret.assert_not_awaited()
    assert proposals(store) == []
    assert rows(store, "SELECT * FROM dm_dialogues") == []
    assert rows(store, "SELECT * FROM verification_attempts") == []
    assert rows(store, "SELECT day,target FROM daily_goals") == [(YESTERDAY, 90)]
    assert plan(store, YESTERDAY) == plan(store) == (90, 90, None)


def test_completed_report_fills_only_missing_duration(pm, store):
    store.set_goal(USER, "Korean", 90, DAY)
    client = pm()

    async def run():
        assert "How many minutes did you complete today?" in await dm(client, 1, "I studied today")
        collecting = rows(store, "SELECT * FROM dm_dialogues")
        assert "target is 90 minutes" in await dm(client, 2, "Hey, could you show today's progress?")
        assert rows(store, "SELECT * FROM dm_dialogues") == collecting
        assert plan(store) == (90, 90, None)
        draft = await dm(client, 3, "20 minutes")
        assert "record 20 minutes" in draft and "confirm #3" in draft
        assert plan(store) == (90, 90, None)
        assert "Recorded 20" in await dm(client, 4, "confirm #3")
        assert plan(store) == (90, 90, 20)
        assert rows(store, "SELECT day,minutes FROM progress_events") == [(DAY, 20)]
        assert proposals(store) == []
    asyncio.run(run())


def test_transfer_keeps_its_amount_separate_from_study_report(pm, store):
    store.set_goal(USER, "Korean", 90, DAY)
    client = pm()

    async def run():
        assert "continue transfer" in await dm(client, 1, "Move 70 minutes to tomorrow")
        draft = await dm(client, 2, "Well, 20 minutes")
        assert "record 20 minutes" in draft and "confirm #2" in draft
        assert plan(store) == (90, 90, None)
        assert "Recorded 20" in await dm(client, 3, "confirm #2")
        assert plan(store) == (90, 90, 20)
        assert plan(store, TOMORROW) == (90, 90, None)
        preview = await dm(client, 4, "continue transfer")
        assert "remaining 70 minutes" in preview and "approve #1" in preview
        assert plan(store) == (90, 90, 20)
        assert "approved" in await dm(client, 5, "approve #1")
        assert plan(store) == (20, 90, 20)
        assert plan(store, TOMORROW) == (160, 90, None)
        assert rows(store, "SELECT proposal_id,next_day FROM recovery_moves") == [(1, TOMORROW)]
    asyncio.run(run())


def test_midnight_discards_old_scope_and_stale_approval(pm, store):
    store.set_goal(USER, "Korean", 90, YESTERDAY)
    stale_stamp = datetime(2026, 12, 1, 23, 59, tzinfo=KST)
    before_midnight = pm()
    before_midnight.conversation.today = lambda: YESTERDAY
    before_midnight.recovery.clock = lambda: stale_stamp
    client = pm()
    send_review = AsyncMock()
    client.scheduler.send = send_review
    client.scheduler.configure(USER, evening="23:30", now=datetime(2026, 12, 1, 23, tzinfo=KST))

    async def run():
        assert "approve #1" in await dm(before_midnight, 1, "Set today's target to 40 minutes", timestamp=stale_stamp)
        await client.scheduler.tick(NOW)
        assert send_review.await_count == 1
        review = send_review.call_args.args[1]
        assert "Evening review" in review and YESTERDAY in review and "90" in review
        reply = await dm(client, 2, "Reduce yesterday's target to 30 minutes")
        assert "today's KST target" in reply
        assert "KST day changed" in await dm(client, 3, "approve #1", timestamp=stale_stamp)
        assert "No pending proposal" in await dm(client, 4, "approve #1")
        yesterday = await dm(client, 5, "Hey, yesterday's progress?")
        assert YESTERDAY in yesterday and "target is 90 minutes" in yesterday
        assert plan(store, YESTERDAY) == plan(store) == (90, 90, None)
        assert proposals(store) == [(1, YESTERDAY, 40, "cancelled")]
    asyncio.run(run())


def test_synthetic_demo(pm, store):
    transcript = []

    async def say(client, number, message):
        reply = await dm(client, number, message)
        transcript.append((message, reply))
        return reply

    async def run():
        client = pm()
        response = AsyncMock()
        interaction = SimpleNamespace(user=SimpleNamespace(id=USER), response=response)
        await client.tree.get_command("setgoal").callback(interaction, "Korean", 90)
        response.send_message.assert_awaited_once()
        transcript.append(("/setgoal Korean 90", response.send_message.call_args.args[0]))
        assert plan(store) == (90, 90, None)
        assert "90" in await say(client, 1, "hi, how is the status today?")
        assert "Which day" in await say(client, 2, "Can we reduced my target to 30 minutes?")
        preview = await say(client, 3, "yep, reduce my target to 30 minutes today")
        assert "from 90 to 30" in preview and "approve #1" in preview
        assert proposals(store) == [(1, DAY, 30, "pending")]
        assert plan(store) == (90, 90, None)
        client = pm()
        assert "approve #1" in await say(client, 4, "yes")
        assert await dm(client, 5, "approve #1", author=OTHER) is None
        assert plan(store) == (90, 90, None)
        assert "approved" in await say(client, 5, "approve #1")
        assert await dm(client, 5, "approve #1") is None
        assert plan(store) == (30, 90, None)
        assert plan(store, TOMORROW) == (90, 90, None)
        assert "target is 30 minutes" in await say(client, 6, "How am I doing today?")
        assert "Recorded 20" in await say(client, 7, "I studied for 20 minutes today")
        assert await dm(client, 7, "I studied for 20 minutes today") is None
        assert "reported 20 minutes" in await say(client, 8, "How am I doing today?")
        assert "물" in await say(client, 9, "quiz me")
        assert plan(store) == (30, 90, 20)
        assert proposals(store) == [(1, DAY, 30, "approved")]
        assert rows(store, "SELECT day,minutes FROM progress_events") == [(DAY, 20)]
        assert rows(store, "SELECT id,state FROM verification_attempts") == [(1, "pending")]
        assert rows(store, "SELECT message_id,user_id FROM dm_receipts ORDER BY message_id") == [
            (number, USER) for number in range(1, 10)
        ]
        client.conversation.adapter.interpret.assert_not_awaited()

    asyncio.run(run())
    for message, reply in transcript:
        print(f"{message}\n{reply}\n")
    print(f"Daily target, original target, reported minutes: {plan(store)}")
    print(f"Stored proposals: {proposals(store)}")
    print(f"Pending quiz: {rows(store, 'SELECT id,state FROM verification_attempts')}")
