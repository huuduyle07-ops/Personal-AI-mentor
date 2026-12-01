"""Audit the timestamped FC.1 Duolingo prefix, emitting aggregate data only."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from experiments.forgetting_curve.data import COLUMNS, SPLITS, split_of


ROOT = Path(__file__).resolve().parent
AUDIT_CONFIG = ROOT / "audit_config.json"
MISSING = {"", "na", "nan", "null", "none"}
KEY_FIELDS = ("user_id", "learning_language", "lexeme_id", "timestamp", "delta")
PERCENTILES = (0, 25, 50, 75, 90, 95, 99, 100)


def percentiles(values):
    if not values:
        return None
    return dict(zip(map(str, PERCENTILES), np.percentile(values, PERCENTILES).tolist()))


def utc(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def read_sequences(path, count, admit=None):
    opener = gzip.open if path.suffix == ".gz" else open
    sequences = defaultdict(list)
    diagnostics = Counter({"columns_malformed": 0, "non_integer_numeric": 0,
                           "numeric_out_of_range": 0, "fraction_disagrees_with_counts_gt_0_005": 0,
                           "source_timestamp_reversals": 0})
    missing = Counter(dict.fromkeys(KEY_FIELDS, 0))
    canonical = hashlib.sha256()
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)

    def hash_rows():
        canonical.update(buffer.getvalue().encode("utf-8"))
        buffer.seek(0)
        buffer.truncate()

    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != COLUMNS:
            raise ValueError("Unexpected Duolingo source header")
        writer.writerow(COLUMNS)
        last_timestamp = 0
        for index in range(1, count + 1):
            row = next(reader, None)
            if row is None:
                raise ValueError(f"Expected {count} rows, found {index - 1}")
            if None in row or None in row.values():
                diagnostics["columns_malformed"] += 1
                continue
            writer.writerow(row[field] for field in COLUMNS)
            if index % 4096 == 0:
                hash_rows()
            if admit is not None and not admit(index, row):
                continue
            absent = [field for field in KEY_FIELDS if row[field].strip().lower() in MISSING]
            missing.update(absent)
            if absent:
                continue
            try:
                when, delta, seen, correct, n, k = (int(row[field]) for field in
                    ("timestamp", "delta", "history_seen", "history_correct", "session_seen", "session_correct"))
                fraction = float(row["p_recall"])
            except ValueError:
                diagnostics["non_integer_numeric"] += 1
                continue
            if not (when > 0 and delta >= 0 and seen >= correct >= 0 and n >= k >= 0 and n > 0
                    and 0 <= fraction <= 1):
                diagnostics["numeric_out_of_range"] += 1
                continue
            diagnostics["source_timestamp_reversals"] += when < last_timestamp
            last_timestamp = when
            diagnostics["fraction_disagrees_with_counts_gt_0_005"] += abs(fraction - k / n) > 0.005
            key = tuple(row[field] for field in KEY_FIELDS[:3])
            sequences[key].append((when, delta, seen, correct, n, k))
        hash_rows()
    return sequences, {"rows": count, "sha256": canonical.hexdigest(), "missing": dict(missing),
                       "diagnostics": dict(diagnostics)}


def segments(events, diagnostics=None):
    """Yield contiguous sessions. A tie discards every tied row and breaks continuity."""
    if diagnostics is None:
        diagnostics = Counter()
    events.sort(key=lambda event: event[0])
    chain = []
    index = 0
    while index < len(events):
        row = events[index]
        next_index = index + 1
        while next_index < len(events) and events[next_index][0] == row[0]:
            next_index += 1
        if next_index - index > 1:
            diagnostics["tied_timestamp_groups"] += 1
            diagnostics["tied_timestamp_rows"] += next_index - index
            if chain:
                yield chain
            chain = []
        else:
            if chain:
                previous = chain[-1]
                timestamp_agrees = row[0] - previous[0] == row[1]
                counts_agree = (row[2], row[3]) == (previous[2] + previous[4], previous[3] + previous[5])
                diagnostics["adjacent_links_checked"] += 1
                diagnostics["adjacent_gap_mismatches"] += not timestamp_agrees
                diagnostics["adjacent_counter_mismatches"] += not counts_agree
                if not (timestamp_agrees and counts_agree):
                    yield chain
                    chain = []
            chain.append(row)
        index = next_index
    if chain:
        yield chain


def audit(sequences, source, config):
    diagnostics = Counter(dict.fromkeys(("tied_timestamp_groups", "tied_timestamp_rows", "adjacent_links_checked",
                                        "adjacent_gap_mismatches", "adjacent_counter_mismatches"), 0))
    lengths = Counter()
    segment_lengths = Counter()
    users = set()
    items = set()
    observed_intervals, source_intervals = [], []
    first, last = float("inf"), 0
    grouped = {split: {"targets_by_prior_sessions": Counter(), "known_interval_targets": 0,
                       "order_targets": 0, "order_learners": set(), "long_gap_order_targets": 0,
                       "long_gap_order_learners": set()} for split in SPLITS}
    target_kinds = Counter(dict.fromkeys(("single_attempt", "multiple_attempts", "partial_recall",
                                         "prior_exposure", "zero_delta_with_prior_exposure"), 0))
    for (user, language, lexeme), events in sequences.items():
        lengths[len(events)] += 1
        users.add(user)
        items.add((language, lexeme))
        stats = grouped[split_of(user)]
        for when, delta, seen, _, n, k in events:
            first, last = min(first, when), max(last, when)
            target_kinds["single_attempt"] += n == 1
            target_kinds["multiple_attempts"] += n > 1
            target_kinds["partial_recall"] += 0 < k < n
            if seen > 0:
                target_kinds["prior_exposure"] += 1
                target_kinds["zero_delta_with_prior_exposure"] += delta == 0
                source_intervals.append(delta)
        for chain in segments(events, diagnostics):
            segment_lengths[len(chain)] += 1
            for history_length, (_, delta, seen, _, _, _) in enumerate(chain):
                if history_length:
                    observed_intervals.append(delta)
                if seen == 0 or delta <= 0:
                    continue
                stats["known_interval_targets"] += 1
                stats["targets_by_prior_sessions"][history_length] += 1
                if history_length >= config["minimum_prior_sessions_for_order"]:
                    stats["order_targets"] += 1
                    stats["order_learners"].add(user)
                    if delta >= config["long_gap_seconds"]:
                        stats["long_gap_order_targets"] += 1
                        stats["long_gap_order_learners"].add(user)
    failed = []
    for split, stats in grouped.items():
        for key in ("order_learners", "long_gap_order_learners"):
            stats[key] = len(stats[key])
        for key in ("order_targets", "order_learners", "long_gap_order_targets", "long_gap_order_learners"):
            if stats[key] < config[f"minimum_{key}_per_partition"]:
                failed.append(f"{split}.{key}")
    covered = len(users) > 0
    return {"source": source, "learners": len(users), "vocabulary_items": len(items),
            "learner_item_sequences": len(sequences), "raw_sequence_lengths": dict(sorted(lengths.items())),
            "strict_segment_lengths": dict(sorted(segment_lengths.items())),
            "collection_window": {"first_utc": utc(first) if covered else None,
                                  "last_utc": utc(last) if covered else None,
                                  "hours": (last - first) / 3600 if covered else None},
            "target_kinds": dict(target_kinds), "ordering_diagnostics": dict(diagnostics),
            "source_delta_seconds_percentiles_after_prior_exposure": percentiles(source_intervals),
            "strict_observed_gap_seconds_percentiles": percentiles(observed_intervals),
            "partition_coverage": grouped, "gate": {"passed": not failed, "failed_checks": failed}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original CSV, complete gzip, or gzip prefix holding one million rows")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(AUDIT_CONFIG.read_text(encoding="utf-8"))
    sequences, source = read_sequences(args.source, config["source_rows"])
    if source["sha256"] != config["source_sha256"]:
        raise SystemExit(f"Source prefix SHA-256 mismatch ({source['sha256']})")
    results = audit(sequences, source, config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(results, handle, indent=2)
        handle.write("\n")
    print(f"Feasibility gate passed: {results['gate']['passed']}")


if __name__ == "__main__":
    main()
