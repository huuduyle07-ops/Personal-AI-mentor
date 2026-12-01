"""Freeze learner-disjoint Duolingo targets and keep the raw records local."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.forgetting_curve.data import SPLITS, split_of
from recall_model import WEIGHTS

from .audit import AUDIT_CONFIG, ROOT, read_sequences, segments


PROTOCOL = ROOT / "protocol.json"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, payload):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(payload, out, indent=2, allow_nan=False)
        out.write("\n")


class Cohort:
    def __init__(self, config, diagnostic):
        self.config = config
        self.diagnostic = diagnostic
        self.prefix_learners = set()
        self.members = {}

    def admit(self, index, row):
        user = row["user_id"]
        if index <= self.config["prefix_rows"]:
            self.prefix_learners.add(user)
            split = split_of(user)
            if split == "test" and not self.diagnostic:
                return False
            sample_key = "diagnostic_test" if split == "test" else split
        else:
            if user in self.prefix_learners:
                return False
            split = sample_key = "test"
        if user not in self.members:
            rate = self.config["learner_sampling_rates"][sample_key]
            token = hashlib.sha256(f"fc2:{self.config['seed']}:{sample_key}:{user}".encode()).digest()
            self.members[user] = split if int.from_bytes(token[:8], "big") / 2**64 < rate else None
        return self.members[user] is not None


def features(target, history, cap):
    when, gap, seen, correct, _, _ = target
    recent = history[-cap:]
    events = np.zeros((cap, 3), dtype=np.float32)
    for i, (_, delta, _, _, n, k) in enumerate(recent):
        events[i] = (k / n, np.log1p(delta / 86400), np.log1p(n))
    rates = events[:len(recent), 0]
    successes = failures = 0
    for rate in reversed(rates):
        if rate == 1 and failures == 0:
            successes += 1
        elif rate < 1 and successes == 0:
            failures += 1
        else:
            break
    frequency = 86400 * max(len(recent) - 1, 0) / max(when - recent[0][0], 1) if recent else 0
    static = (np.sqrt(1 + correct), np.sqrt(1 + seen - correct))
    summary = (bool(recent), np.log1p(len(recent)), rates[-1] if recent else 0,
               rates.mean() if recent else 0, events[len(recent) - 1, 1] if recent else 0,
               np.log1p(frequency), successes, failures)
    return static, summary, events, len(recent), gap


def pack(rows):
    static, summary, history, length, gap, k, n, user = zip(*rows, strict=True)
    return {"static": np.array(static, np.float32), "summary": np.array(summary, np.float32),
            "history": np.stack(history), "length": np.array(length, np.int64), "gap": np.array(gap, np.int64),
            "correct": np.array(k, np.int64), "attempts": np.array(n, np.int64),
            "learner": np.array(user, np.int64)}


def prepare(source, output, config, diagnostic):
    audit_config = json.loads(AUDIT_CONFIG.read_text(encoding="utf-8"))
    _, prefix = read_sequences(source, config["prefix_rows"], admit=lambda *_: False)
    if prefix["sha256"] != audit_config["source_sha256"]:
        raise ValueError("Prefix differs from the audited historical source")
    cohort = Cohort(config, diagnostic)
    count = config["prefix_rows"] if diagnostic else config["fresh_source_rows"]
    sequences, provenance = read_sequences(source, count, admit=cohort.admit)
    rows = {split: [] for split in SPLITS}
    learner_numbers = {}
    for (user, _, _), events in sequences.items():
        split = cohort.members[user]
        learner = learner_numbers.setdefault(user, len(learner_numbers))
        for chain in segments(events):
            for index, target in enumerate(chain):
                if target[1] > 0 and target[2] > 0:
                    recent = chain[max(0, index - config["history_cap"]):index]
                    attempts, correct = target[4:6]
                    rows[split].append((*features(target, recent, config["history_cap"]), correct, attempts, learner))
    manifest = {"protocol_sha256": digest(PROTOCOL), "deployment_reference_sha256": digest(WEIGHTS),
                "source_prefix_sha256": prefix["sha256"], "source_rows": count,
                "source_canonical_sha256": provenance["sha256"],
                "holdout": "historical_diagnostic" if diagnostic else "fresh_relative_to_FC1", "splits": {}}
    arrays = {split: pack(rows[split]) for split in SPLITS}
    for split, data in arrays.items():
        order = data["length"] >= audit_config["minimum_prior_sessions_for_order"]
        long = order & (data["gap"] >= audit_config["long_gap_seconds"])
        coverage = {"order_targets": int(order.sum()), "order_learners": len(set(data["learner"][order])),
                    "long_gap_order_targets": int(long.sum()), "long_gap_order_learners": len(set(data["learner"][long]))}
        if any(value < audit_config[f"minimum_{key}_per_partition"] for key, value in coverage.items()):
            raise ValueError(f"{split} failed the predeclared coverage gate: {coverage}")
        manifest["splits"][split] = {**coverage, "targets": len(data["gap"]), "learners": len(set(data["learner"]))}
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            if np.intersect1d(arrays[left]["learner"], arrays[right]["learner"]).size:
                raise ValueError("Learners crossed split boundaries")
    output.mkdir(parents=True, exist_ok=False)
    for split, data in arrays.items():
        path = output / f"{split}.npz"
        np.savez_compressed(path, **data)
        manifest["splits"][split]["sha256"] = digest(path)
    write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--diagnostic", action="store_true", help="Use the predeclared historical holdout fallback")
    args = parser.parse_args()
    prepare(args.source, args.output, json.loads(PROTOCOL.read_text(encoding="utf-8")), args.diagnostic)


if __name__ == "__main__":
    main()
