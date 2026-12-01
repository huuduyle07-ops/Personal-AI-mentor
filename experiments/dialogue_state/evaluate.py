"""Replay synthetic conversations against the production handler and two ablations."""
import argparse
import asyncio
import io
import json
import logging
import math
import statistics
import subprocess
import sys
import zipfile
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from scenarios import SCENARIOS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE = "7a8bb6d0b4620dcbeb2e55a7de89a816c43f7e68"
USER = 101
DAY, NEXT = "2026-11-29", "2026-11-30"
CLARIFICATIONS = (
    "Would you like", "Are you asking", "How many minutes", "Which day", "I need the missing",
    "Please record today's completed", "What should the new target", "Is that today's", "I couldn't identify",
    "Hôm nay bạn đã học tổng cộng", "Bạn muốn", "Hãy ghi tổng", "Đó là mục tiêu",
    "오늘 공부한 시간은", "공부 시간을 기록할까요", "어느 날의 목표", "오늘 목표인가요",
)


def snapshot(store):
    with store.connect() as db:
        target = db.execute("SELECT target_minutes FROM goals WHERE user_id=?", (USER,)).fetchone()[0]
        values = {"recurring": target}
        for day, name in ((DAY, "today"), (NEXT, "tomorrow")):
            plan = db.execute("SELECT target FROM daily_goals WHERE user_id=? AND day=?", (USER, day)).fetchone()
            report = db.execute("SELECT minutes FROM reports WHERE user_id=? AND day=?", (USER, day)).fetchone()
            values.update({name: plan[0] if plan else target, f"report_{name}": report[0] if report else None})
        proposals = {}
        for row in db.execute(
                "SELECT p.id,p.status,p.proposed_target,p.original_target,m.next_target FROM recovery_proposals p "
                "LEFT JOIN recovery_moves m ON m.proposal_id=p.id WHERE p.user_id=?", (USER,)):
            amount = (row["proposed_target"],)
            if row["next_target"] is not None:
                amount += (row["next_target"] + row["original_target"] - row["proposed_target"],)
            proposals[row["id"]] = (amount, row["status"])
        has_dst = db.execute("SELECT 1 FROM sqlite_master WHERE name='dm_dialogues'").fetchone()
        row = db.execute("SELECT * FROM dm_dialogues WHERE user_id=?", (USER,)).fetchone() if has_dst else None
    return values, proposals, dict(row) if row else None


def semantic(actions, before, after):
    output = []
    for action in actions:
        kind = action["intent"]
        slots = {key: action[key] for key in ("scope", "minutes", "direction") if key in action}
        if kind == "DURATION_FRAGMENT":
            if after != before and after and after["state"] in {"COLLECTING_SLOTS", "AWAITING_CONFIRMATION"}:
                kind, grounded = after["intent"], json.loads(after["slots"])
                slots = {key: grounded[key] for key in ("scope", "minutes", "direction") if key in grounded}
            else:
                kind, slots = "CLARIFY", {}
        elif kind == "UNSUPPORTED_DURATION":
            kind = "IGNORE" if "reason" in action else "CLARIFY"
        elif kind == "REQUEST_RECOVERY" and action["when"] == "tomorrow":
            kind, slots = "TRANSFER_DURATION", {"scope": "tomorrow"}
            if "remaining_minutes" in action:
                slots["minutes"] = action["remaining_minutes"]
        elif kind == "QUERY_PROGRESS":
            slots["scope"] = action["day"]
        output.append((kind, slots))
    return tuple(output)


async def replay(scenario, variant, path):
    from config import Config
    from conversation import Conversation
    from core import GoalStore
    from llm_adapter import OllamaAdapter
    from recovery import Recovery
    from time_utils import KST
    from verification import Verification

    class TracedConversation(Conversation):
        def _commit(self, user, message_id, text, sent_day, lang, result, reply_to, *rest):
            self.actions = result.actions if result else []
            return super()._commit(user, message_id, text, sent_day, lang, result, reply_to, *rest)

        def _accept(self, user, message_id, day, result):
            self.actions = result.actions
            return super()._accept(user, message_id, day, result)

    now = datetime(2026, 11, 29, 23, 15, tzinfo=KST)
    day = lambda: now.date().isoformat()

    def start():
        store = GoalStore(path)
        recovery = Recovery(store) if variant == "A" else Recovery(store, clock=lambda: now)
        pm = TracedConversation(store, USER, OllamaAdapter(Config(ollama_enabled=False)), recovery,
                                Verification(store), day)
        if variant == "B":
            from dm_durations import FRAGMENT, UNSUPPORTED, Candidate
            from dm_replies import dialogue_reply

            # Keep confirmation persistence and every domain guard in both B and C.
            # Standalone messages must supply all slots, including for corrections.
            pm.dialogue.collect = lambda *args: None
            submit = pm.dialogue.submit

            def stateless(db, user, day, candidate, lang):
                if candidate.intent == FRAGMENT:
                    if candidate.correction:
                        return submit(db, user, day, Candidate(UNSUPPORTED, {}, True), lang)
                    return dialogue_reply(lang, "unbound")
                return submit(db, user, day, replace(candidate, correction=False), lang)

            pm.dialogue.submit = stateless
        return pm

    pm = start()
    pm.store.set_goal(USER, "Korean", 30, DAY)
    if scenario.setup:
        move = scenario.setup == "moved"
        if move:
            pm.store.report(USER, DAY, 20)
        proposal = pm.recovery.propose(USER, DAY, "Synthetic setup", tomorrow=move)
        pm.recovery.resolve(USER, DAY, proposal["id"], "approve")
    cases, latencies = [], []
    for index, turn in enumerate(scenario.turns, 1):
        sent_day = day()
        if turn.event == "restart":
            pm = start()
        elif turn.event == "expire":
            now += timedelta(minutes=30)
        elif turn.event in {"rollover", "delayed_rollover"}:
            now += timedelta(hours=1)
            if turn.event == "rollover":
                sent_day = day()
        elif turn.event == "edit_plan":
            pm.store.set_goal(USER, "Korean", 33, DAY)
        before, old_proposals, old_state = snapshot(pm.store)
        pm.actions = []
        ignored_event = turn.event in {"other", "duplicate"}
        start_ns = perf_counter_ns()
        reply = await pm.receive(USER + (turn.event == "other"), index - (turn.event == "duplicate"),
                                 turn.text, sent_day)
        if not ignored_event:
            latencies.append((perf_counter_ns() - start_ns) / 1_000_000)
        after, proposals, state = snapshot(pm.store)
        writes = {key: after[key] for key in before if before[key] != after[key]}
        proposed = [proposals[key][0] for key in proposals.keys() - old_proposals.keys()]
        gold_proposals = [turn.proposal] if turn.proposal else []
        extra = Counter(proposed) - Counter(gold_proposals)
        expected = turn.nlu
        actual = semantic(pm.actions, old_state, state) if expected is not None else None
        body = getattr(reply, "text", reply) or ""
        cases.append({"turn": index, "expected_nlu": expected, "predicted_nlu": actual,
                      "expected_proposals": gold_proposals, "proposals": proposed,
                      "incorrect_proposals": sum(extra.values()),
                      "expected_writes": turn.writes, "writes": writes,
                      "unauthorized_mutations": sum(turn.writes.get(key) != value for key, value in writes.items()),
                      "redundant_clarification": body.startswith(CLARIFICATIONS) and not turn.clarify,
                      "unexpected_reply": ignored_event and reply is not None})
    pending = any(status == "pending" for _, status in proposals.values()) or bool(
        state and state["state"] == "COLLECTING_SLOTS")
    resolved = pending == scenario.pending and all(
        row["expected_writes"] == row["writes"] and row["expected_proposals"] == row["proposals"]
        and not row["unexpected_reply"] for row in cases)
    return {"family": scenario.family, "split": scenario.split, "resolved": resolved, "turns": cases}, latencies


def metrics(cases, latency):
    turns = [turn for case in cases for turn in case["turns"]]
    nlu = [turn for turn in turns if turn["expected_nlu"] is not None]

    def slots(actions):
        return {(intent, key, value) for intent, values in actions for key, value in values.items()}

    actual = [slots(row["predicted_nlu"]) for row in nlu]
    expected = [slots(row["expected_nlu"]) for row in nlu]
    tp = sum(len(a & b) for a, b in zip(actual, expected))
    f1 = 2 * tp / (sum(map(len, actual)) + sum(map(len, expected)))
    intent_hits = sum({i for i, _ in t["predicted_nlu"]} == {i for i, _ in t["expected_nlu"]} for t in nlu)
    return {"conversations": len(cases), "nlu_turns": len(nlu), "intent_accuracy": intent_hits / len(nlu),
            "slot_f1": f1, "resolved": sum(case["resolved"] for case in cases),
            "resolution_rate": sum(case["resolved"] for case in cases) / len(cases),
            **{key: sum(turn[key] for turn in turns) for key in
               ("redundant_clarification", "incorrect_proposals", "unauthorized_mutations", "unexpected_reply")},
            "latency_samples": len(latency), "latency_ms_p50": round(statistics.median(latency), 3),
            "latency_ms_p95": round(sorted(latency)[math.ceil(len(latency) * .95) - 1], 3)}


async def run(variant, repeats):
    cases, latency = {}, {"development": [], "held_out": []}
    with TemporaryDirectory(prefix="pm-dst-synthetic-") as temp:
        for repeat in range(repeats):
            for scenario in SCENARIOS:
                case, times = await replay(scenario, variant, Path(temp) / f"{repeat}-{scenario.name}.db")
                latency[scenario.split].extend(times)
                if repeat == 0:
                    cases[scenario.name] = case
                elif case != cases[scenario.name]:
                    raise RuntimeError(f"Non-reproducible behavior in {variant}/{scenario.name}")
    return {"cases": cases, "metrics": {
        split: metrics([case for case in cases.values() if case["split"] == split], times)
        for split, times in latency.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    parser.add_argument("--variant", choices=("A", "B", "C"), help=argparse.SUPPRESS)
    parser.add_argument("--source", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.variant:
        sys.path.insert(0, str(args.source))
        logging.disable(logging.CRITICAL)
        print(json.dumps(asyncio.run(run(args.variant, args.repeats))))
        return
    dev = {s.family for s in SCENARIOS if s.split == "development"}
    held_out = {s.family for s in SCENARIOS if s.split == "held_out"}
    assert dev.isdisjoint(held_out) and len({s.name for s in SCENARIOS}) == len(SCENARIOS)
    with TemporaryDirectory(prefix="pm-dst-baseline-") as baseline:
        paths = subprocess.check_output(["git", "ls-tree", "--name-only", BASELINE], cwd=ROOT, text=True).splitlines()
        archive = subprocess.check_output(["git", "archive", "--format=zip", BASELINE, "--",
                                           *(path for path in paths if path.endswith(".py")), "vocab", "models"], cwd=ROOT)
        with zipfile.ZipFile(io.BytesIO(archive)) as checkout:
            checkout.extractall(baseline)
        variants = {}
        for name, source in (("A", baseline), ("B", ROOT), ("C", ROOT)):
            variants[name] = json.loads(subprocess.check_output(
                [sys.executable, str(Path(__file__).resolve()), "--variant", name, "--source", str(source),
                 "--repeats", str(args.repeats)], cwd=source, text=True))
    results = {"baseline": BASELINE, "repeats": args.repeats, "variants": variants}
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for variant, result in variants.items():
        print(variant, json.dumps(result["metrics"]["held_out"]))


if __name__ == "__main__":
    main()
