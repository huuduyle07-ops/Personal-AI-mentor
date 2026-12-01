from collections import Counter

import numpy as np
import pytest

from .audit import segments
from .models import Predictor, controlled_history
from .prepare import Cohort, features
from .scoring import bce, paired_gain, scores


def test_ties_and_missing_links_do_not_create_history():
    first = (100, 9, 5, 3, 2, 1)
    second = (110, 10, 7, 4, 1, 1)
    tied = (120, 10, 8, 5, 1, 1)
    restart = (130, 10, 10, 7, 1, 1)
    broken = (150, 9, 11, 8, 1, 1)
    diagnostics = Counter()
    assert list(segments([broken, tied, second, restart, tied, first], diagnostics)) == [
        [first, second], [restart], [broken],
    ]
    assert diagnostics["tied_timestamp_rows"] == 2
    assert diagnostics["adjacent_gap_mismatches"] == 1


def test_target_session_attempts_and_outcome_cannot_change_features():
    previous = (100, 9, 5, 3, 2, 1)
    target = (110, 10, 7, 4, 1, 1)
    contaminated_target = (*target[:4], 6, 0)
    for history in ([], [previous]):
        a = features(target, history, 12)
        b = features(contaminated_target, history, 12)
        assert a[:2] == b[:2]
        np.testing.assert_array_equal(a[2], b[2])
        assert a[3:] == b[3:]
        assert a[3] == len(history)
    assert [len(chain) for chain in segments([previous, target])] == [2]
    assert [len(chain) for chain in segments([previous, contaminated_target])] == [2]


def test_holdout_excludes_every_prefix_learner_even_if_unsampled():
    cfg = {"prefix_rows": 2, "seed": 1, "learner_sampling_rates": {"train": 0, "validation": 0, "test": 1}}
    cohort = Cohort(cfg, diagnostic=False)
    assert not cohort.admit(1, {"user_id": "prior-a"})
    assert not cohort.admit(2, {"user_id": "prior-b"})
    assert not cohort.admit(3, {"user_id": "prior-a"})
    assert not cohort.admit(4, {"user_id": "prior-b"})
    assert cohort.admit(5, {"user_id": "fresh"})
    assert cohort.members["fresh"] == "test"


def test_history_controls_preserve_valid_events_and_padding():
    history = np.array([[[1], [2], [3], [0]], [[6], [0], [0], [0]], [[0], [0], [0], [0]]])
    lengths = np.array([3, 1, 0])
    shuffled, shuffled_lengths = controlled_history(history, lengths, "shuffled", 3)
    np.testing.assert_array_equal(shuffled_lengths, lengths)
    np.testing.assert_array_equal(np.sort(shuffled[0, :3], axis=0), history[0, :3])
    assert not np.array_equal(shuffled[0, :3], history[0, :3])
    np.testing.assert_array_equal(shuffled[0, 3:], history[0, 3:])
    np.testing.assert_array_equal(shuffled[1:], history[1:])
    last, last_lengths = controlled_history(history, lengths, "last", 3)
    np.testing.assert_array_equal(last[:, 0, 0], [3, 6, 0])
    np.testing.assert_array_equal(last_lengths, [1, 1, 0])


def test_scorer_penalizes_confident_errors_and_exposes_oracle_leakage():
    data = {"correct": np.array([0, 1, 1, 4]), "attempts": np.array([1, 1, 4, 5]),
            "gap": np.array([12, 6, 9, 10000]), "length": np.array([2, 1, 0, 3]),
            "learner": np.array([0, 0, 0, 1])}
    cfg = {"probability_clip": 1e-6, "forgotten_target_max": 0.5, "forgotten_prediction_max": 0.5,
           "gap_breaks_seconds": [300], "bootstrap_replicates": 100, "seed": 1}
    fraction = data["correct"] / data["attempts"]
    oracle = scores(data, fraction, cfg)
    uninformed = scores(data, np.full(4, 0.5), cfg)
    inverted = scores(data, 1 - fraction, cfg)
    assert oracle["bce"] < uninformed["bce"] < inverted["bce"]
    assert oracle["forgotten_auc"] == oracle["forgotten_f1"] == 1
    assert oracle["single_attempt_brier"] == 0
    np.testing.assert_allclose(oracle["fraction_mse"], 0)
    assert paired_gain(fraction, fraction, fraction, data["learner"], cfg)["ci95"] == [0, 0]
    with pytest.raises(ValueError, match="aligned finite"):
        bce(fraction, [1, 0, np.nan, 0], 1e-6)


@pytest.mark.parametrize("family", ["hlr", "gru_hlr"])
def test_half_life_is_finite_monotone_and_starts_at_one(family):
    import torch

    model = Predictor(family, 8).eval()
    gap = torch.tensor([0.0, 1e-10, 1.0, 10000.0])
    with torch.inference_mode():
        p = model(torch.zeros(4, 2), torch.zeros(4, 8), torch.zeros(4, 3, 3), torch.ones(4, dtype=torch.long), gap)
    assert p[0] == 1 and p.isfinite().all()
    assert (p.diff() <= 0).all()
