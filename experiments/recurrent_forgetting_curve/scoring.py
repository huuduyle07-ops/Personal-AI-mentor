"""Session-weighted probability scores and paired learner bootstrap."""

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def fraction(data):
    return data["correct"] / data["attempts"]


def bce(target, prediction, clip):
    target, prediction = np.asarray(target, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    if target.shape != prediction.shape or not np.all(np.isfinite(prediction)):
        raise ValueError("Scores require aligned finite predictions")
    if not (np.all((0 <= prediction) & (prediction <= 1)) and np.all((0 <= target) & (target <= 1))):
        raise ValueError("Probabilities and recall fractions must lie in [0, 1]")
    p = np.clip(prediction, clip, 1 - clip)
    return -(target * np.log(p) + (1 - target) * np.log1p(-p))


def basic(target, prediction, clip):
    return {"targets": len(target), "bce": float(bce(target, prediction, clip).mean()),
            "fraction_mse": float(np.mean((target - prediction) ** 2)),
            "mae": float(np.mean(np.abs(target - prediction)))}


def per_learner_losses(target, prediction, learner, clip):
    _, index = np.unique(learner, return_inverse=True)
    return np.bincount(index, weights=bce(target, prediction, clip)), np.bincount(index)


def paired_gain(target, baseline, candidate, learner, config):
    _, index = np.unique(learner, return_inverse=True)
    clip = config["probability_clip"]
    differences = bce(target, baseline, clip) - bce(target, candidate, clip)
    totals, counts = np.bincount(index, weights=differences), np.bincount(index)
    rng = np.random.default_rng(config["seed"])
    samples = rng.integers(len(counts), size=(config["bootstrap_replicates"], len(counts)))
    gains = totals[samples].sum(axis=1) / counts[samples].sum(axis=1)
    return {"bce_gain": float(differences.mean()), "ci95": np.quantile(gains, [0.025, 0.975]).tolist(),
            "learners": len(counts), "targets": len(target)}


def scores(data, prediction, config):
    target = fraction(data)
    clip = config["probability_clip"]
    result = basic(target, prediction, clip)
    forgotten = target <= config["forgotten_target_max"]
    result["forgotten_rate"] = float(forgotten.mean())
    result["forgotten_auc"] = float(roc_auc_score(forgotten, 1 - prediction)) if len(set(forgotten)) > 1 else None
    result["forgotten_f1"] = float(f1_score(forgotten, prediction <= config["forgotten_prediction_max"], zero_division=0))
    single = data["attempts"] == 1
    result["single_attempt_brier"] = float(np.mean((target[single] - prediction[single]) ** 2)) if single.any() else None
    bins = np.minimum((prediction * 10).astype(int), 9)
    result["calibration"] = [{"bin": i, "targets": int(mask.sum()), "predicted": float(prediction[mask].mean()),
                              "observed": float(target[mask].mean())}
                             for i in range(10) if (mask := bins == i).any()]
    result["ece"] = sum(row["targets"] * abs(row["predicted"] - row["observed"])
                        for row in result["calibration"]) / len(target)
    learner_loss, counts = per_learner_losses(target, prediction, data["learner"], clip)
    per_learner = learner_loss / counts
    result["learner_bce"] = {"macro": float(per_learner.mean()), "p10_median_p90": np.quantile(per_learner, [0.1, 0.5, 0.9]).tolist()}
    length = data["length"]
    history_masks = {"0": length == 0, "1": length == 1, "2-3": (length >= 2) & (length <= 3),
                     "4-7": (length >= 4) & (length <= 7), "8+": length >= 8}
    boundaries = [0, *config["gap_breaks_seconds"], float("inf")]
    gap_masks = {f"[{lo}, {hi})": (data["gap"] >= lo) & (data["gap"] < hi)
                 for lo, hi in zip(boundaries[:-1], boundaries[1:], strict=True)}
    for section, masks in (("by_history", history_masks), ("by_gap_seconds", gap_masks)):
        result[section] = {name: basic(target[mask], prediction[mask], clip) if mask.any() else None
                           for name, mask in masks.items()}
    return result
