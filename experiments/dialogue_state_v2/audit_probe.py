"""Internal worker for the DST.2A audit. Run through audit_replay.py."""

import asyncio
import json
import logging
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock


def coverage(scenarios, rule_actions, duration_candidate, language):
    scenarios = [case for case in scenarios if case.split == "held_out"]
    turns = [turn for case in scenarios for turn in case.turns]
    labeled = [turn for turn in turns if turn.nlu is not None]
    routes = Counter()
    for turn in labeled:
        legacy = rule_actions(turn.text)
        candidate = duration_candidate(turn.text, legacy)
        if candidate is None:
            routes["legacy_full_clause_match" if legacy else "both_parsers_miss"] += 1
        elif candidate.intent == "DURATION_FRAGMENT":
            routes["whole_message_fragment_pattern"] += 1
        elif candidate.intent == "UNSUPPORTED_DURATION":
            routes["deterministic_guard_or_unresolved"] += 1
        else:
            routes["direct_whole_message_action_pattern"] += 1
    return {
        "held_out_conversations": len(scenarios),
        "held_out_families": len({case.family for case in scenarios}),
        "held_out_transcript_turns": len(turns),
        "labeled_turns": len(labeled),
        "labeled_language_heuristic": dict(Counter(language(turn.text) for turn in labeled)),
        "labeled_intents": dict(Counter(intent for turn in labeled for intent, _ in turn.nlu)),
        "routes_on_labeled_turns": dict(routes),
    }


async def probes(temp, fixture):
    import discord
    import conversation
    from bot import PersonalBot
    from config import Config
    from core import GoalStore
    from dm_durations import duration_candidate
    from dm_intents import rule_actions
    from dm_replies import language
    from evaluate import replay, snapshot, USER
    from scenarios import SCENARIOS

    initial = fixture["initial_state"]
    day = initial["day"]
    clock = datetime.fromisoformat(f"{day}T23:15:00+09:00")
    observations = []
    for case in fixture["cases"]:
        store = GoalStore(temp / f"{case['id']}.db")
        store.set_goal(USER, "Korean", initial["target_minutes"], day)
        if initial["reported_minutes"] is not None:
            store.report(USER, day, initial["reported_minutes"])
        bot = PersonalBot(Config(allowed_user_id=USER, ollama_enabled=False), store)
        bot.recovery.clock = lambda: clock
        bot.conversation.today = lambda: day
        bot.inference.transport = AsyncMock(side_effect=AssertionError("Unexpected outbound NLU"))
        bot.inference.chat_transport = AsyncMock(side_effect=AssertionError("Unexpected outbound chat"))
        trace = []
        for number, turn in enumerate(case["turns"], 1):
            send = AsyncMock(return_value=SimpleNamespace(id=10_000 + number))
            event = SimpleNamespace(id=number, content=turn["text"], created_at=clock, attachments=[], guild=None,
                                    author=SimpleNamespace(id=USER, bot=False), type=discord.MessageType.default,
                                    channel=SimpleNamespace(type=discord.ChannelType.private, send=send))
            await bot.on_message(event)
            totals, proposals, state = snapshot(store)
            with store.connect() as db:
                drafts = db.execute("SELECT count(*) FROM dm_drafts").fetchone()[0]
                receipts = db.execute("SELECT count(*) FROM dm_receipts").fetchone()[0]
            trace.append({**turn, "reply": send.await_args.args[0] if send.await_args else None,
                          "totals": totals, "proposals": proposals, "dialogue": state,
                          "draft_count": drafts, "receipt_count": receipts})
        bot.inference.transport.assert_not_called()
        bot.inference.chat_transport.assert_not_called()
        observations.append({"id": case["id"], "turns": trace})

    # Change the counterfactual reply only, without changing a source file or historical expectations.
    scenario = next(case for case in SCENARIOS if case.name == "independent-progress-question")
    normal, _ = await replay(scenario, "C", temp / "scoring-control.db")
    original = conversation.Conversation

    class SuppressProgress(original):
        def _progress(self, db, user, day, period, lang):
            return None

    conversation.Conversation = SuppressProgress
    try:
        counterfactual, _ = await replay(scenario, "C", temp / "scoring-counterfactual.db")
    finally:
        conversation.Conversation = original
    return {
        "known_regression_replay": observations,
        "historical_coverage": coverage(SCENARIOS, rule_actions, duration_candidate, language),
        "historical_scoring_probe": {
            "case": scenario.name, "suppressed_progress_reply_on_turn": 2,
            "resolved_original": normal["resolved"], "resolved_with_reply_suppressed": counterfactual["resolved"],
            "identical_scored_trace": normal == counterfactual,
        },
    }


if __name__ == "__main__":
    source, regressions = map(Path, sys.argv[1:])
    sys.path[:0] = [str(source), str(source / "experiments/dialogue_state")]
    logging.disable(logging.CRITICAL)
    with TemporaryDirectory(prefix="pm-dst2a-probes-") as temp:
        print(json.dumps(asyncio.run(probes(Path(temp), json.loads(regressions.read_bytes())))))
