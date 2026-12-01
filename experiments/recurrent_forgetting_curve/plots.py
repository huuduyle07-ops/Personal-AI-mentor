"""Render the frozen FC.2 results into two presentation figures."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


NAMES = {"deployment_reference": "Deployed logistic", "logistic": "Refit logistic", "history_logistic": "History logistic",
         "hlr": "HLR", "rnn": "RNN", "gru": "GRU", "lstm": "LSTM", "gru_hlr": "GRU–HLR"}
INK, BLUE, GREEN, RED, GREY = "#15263a", "#3158bc", "#087967", "#af5547", "#8594a7"


def style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, loc="left", fontsize=13, color=INK, weight="bold", pad=13)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dce4ee", lw=0.7)
    ax.set_axisbelow(True)


def draw(results, selection, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 160})
    records = results["models"]
    picked = results["selected_recurrent"]
    emphasis = dict.fromkeys(NAMES, GREY) | {"history_logistic": GREEN, "hlr": RED, "gru_hlr": RED, picked: BLUE}
    fig, ((comparison, training), (curve, calibration)) = plt.subplots(2, 2, figsize=(12.0, 8.2), layout="constrained")
    fig.suptitle("FC.2  |  Predictive performance and recall behavior", fontsize=20, weight="bold")
    order = sorted(NAMES, key=lambda key: records[key]["test"]["bce"])
    comparison.scatter([records[key]["test"]["bce"] for key in order], np.arange(len(order)),
                       c=[emphasis[key] for key in order], s=48)
    for index, key in enumerate(order):
        value = records[key]["test"]["bce"]
        comparison.annotate(f"{value:.5f}", (value, index), xytext=(8, 0), textcoords="offset points",
                            va="center", fontsize=8)
    comparison.margins(x=0.13)
    comparison.set_yticks(np.arange(len(order)), [NAMES[key] for key in order])
    comparison.invert_yaxis()
    style(comparison, "Model comparison", "Test log loss (lower is better)")

    for key in ("history_logistic", picked):
        trace = selection["candidates"][key]["learning_curve"]
        for split, line in (("train", "--"), ("validation", "-")):
            training.plot([row["epoch"] for row in trace], [row[f"{split}_bce"] for row in trace],
                          line, color=emphasis[key], label=f"{NAMES[key]} · {split}")
    training.legend(fontsize=8, frameon=False, ncol=2)
    training.xaxis.set_major_locator(MaxNLocator(integer=True))
    style(training, "Training and validation loss", "Epoch", "Log loss")

    curve_keys = list(dict.fromkeys(("deployment_reference", "history_logistic", picked, "gru_hlr")))
    for key in curve_keys:
        data = records[key]["forgetting_curve"]
        curve.plot(data["grid_days"], data["mean_by_history"]["2+"], marker="o", ms=3,
                   color=emphasis[key], label=NAMES[key])
    curve.set_xscale("symlog", linthresh=0.01)
    curve.legend(fontsize=8, frameon=False)
    style(curve, "Predicted forgetting with history held fixed", "Days since review (symlog)", "Mean predicted recall")

    calibration.plot([0, 1], [0, 1], color=GREY, ls=":")
    for key in curve_keys:
        bins = records[key]["test"]["calibration"]
        calibration.plot([row["predicted"] for row in bins], [row["observed"] for row in bins],
                         marker="o", ms=3, color=emphasis[key], label=NAMES[key])
    calibration.set(xlim=(0, 1), ylim=(0, 1))
    calibration.legend(fontsize=8, frameon=False)
    style(calibration, "Calibration on the test cohort", "Mean predicted recall", "Observed session fraction")
    fig.savefig(output / "performance.png", facecolor="white")
    plt.close(fig)

    fig, ((control, length), (size, latency)) = plt.subplots(2, 2, figsize=(12.0, 8.2), layout="constrained")
    fig.suptitle("FC.2  |  Chronology, history length and CPU cost", fontsize=20, weight="bold")
    pairs = results["paired_bce_gains"]
    control.axvline(0, color=GREY, ls=":")
    for index, (key, label) in enumerate((("vs_shuffled_order_eligible", "vs shuffled"),
                                          ("vs_last_order_eligible", "vs last session"),
                                          ("vs_history_logistic_order_eligible", "vs history logistic"))):
        val, (lo, hi) = pairs[key]["bce_gain"], pairs[key]["ci95"]
        control.hlines(index, lo, hi, color=BLUE, lw=2)
        control.scatter(val, index, color=BLUE)
        control.text(0.02, index + 0.16, f"{val:+.4f}", transform=control.get_yaxis_transform(), fontsize=8)
    control.set_yticks(range(3), ["vs shuffled", "vs last session", "vs history logistic"])
    control.set_ylim(-0.35, 2.45)
    style(control, f"Chronological {NAMES[picked]} and controls", "Paired log-loss gain, 2+ sessions (95% CI)")

    for key in ("deployment_reference", "history_logistic", picked):
        groups = records[key]["test"]["by_history"]
        length.plot(list(groups), [x["bce"] if x else np.nan for x in groups.values()],
                    marker="o", label=NAMES[key], color=emphasis[key])
    length.legend(fontsize=8, frameon=False)
    style(length, "Performance by observed history length", "Prior verified sessions", "Test log loss")

    for key in NAMES:
        row = records[key]
        size.scatter(row["cost"]["serialized_bytes"] / 1024, row["test"]["bce"],
                     label=NAMES[key], color=emphasis[key], marker={"gru_hlr": "v", "lstm": "^", "gru": "s", "rnn": "D"}.get(key, "o"))
    size.set_xscale("log")
    size.legend(fontsize=7, frameon=False, ncol=2)
    style(size, "Artifact size versus predictive quality", "Serialized model (KiB, log scale)", "Test log loss")

    positions = np.arange(len(NAMES))
    latency.barh(positions, [records[key]["cost"]["p95_ms"] for key in NAMES], color=GREY, label="p95")
    latency.scatter([records[key]["cost"]["p50_ms"] for key in NAMES], positions, color=INK, s=15, label="p50")
    latency.axvline(results["latency_limit_ms"], color=RED, ls="--", lw=1.2, label="p95 limit")
    latency.set_yticks(positions, list(NAMES.values()))
    latency.invert_yaxis()
    latency.legend(fontsize=8, frameon=False)
    style(latency, "Batch-one CPU inference latency", "Milliseconds per prediction")
    fig.savefig(output / "history_and_cost.png", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).with_name("results"))
    options = parser.parse_args()
    directory = options.results
    results = json.loads((directory / "test.json").read_text(encoding="utf-8"))
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))
    results["latency_limit_ms"] = protocol["gates"]["max_p95_ms"]
    draw(results,
         json.loads((directory / "selection.json").read_text(encoding="utf-8")), directory)


if __name__ == "__main__":
    main()
