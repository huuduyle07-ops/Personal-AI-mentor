"""Select FC.2 predictors on validation data, then score the frozen test once."""

import argparse
import json
import math
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import psutil
import torch
from torch.nn import functional as F

from recall_model import RecallModel, WEIGHTS

from .models import FAMILIES, RECURRENT, Predictor, fit_scaling, probabilities, tensors
from .prepare import PROTOCOL, digest, write_json
from .scoring import bce, fraction, paired_gain, scores


def checked_load(path, checksum):
    if digest(path) != checksum:
        raise ValueError(f"Frozen artifact changed: {path.name}")
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def select(workspace, manifest, config):
    if (workspace / "selection.json").exists() or (workspace / "weights").exists():
        raise FileExistsError("Selection or weights already exist")
    train = checked_load(workspace / "train.npz", manifest["splits"]["train"]["sha256"])
    validation = checked_load(workspace / "validation.npz", manifest["splits"]["validation"]["sha256"])
    scaling = fit_scaling(train)
    weights = workspace / "weights"
    weights.mkdir()
    records = {}

    def run(family, control):
        name = family if control == "chronological" else f"{family}_{control}"
        model, record = fit(family, tensors(train, scaling, control, config["seed"]), fraction(train),
                            tensors(validation, scaling, control, config["seed"] + 1), fraction(validation), config)
        path = weights / f"{name}.pt"
        torch.save(model.state_dict(), path)
        records[name] = {"family": family, "control": control, **record, "weights_sha256": digest(path)}
        print(f"{name}: validation BCE {record['validation_bce']:.6f}", flush=True)

    for family in FAMILIES:
        run(family, "chronological")
    champion = min(RECURRENT, key=lambda family: records[family]["validation_bce"])
    for control in ("shuffled", "last"):
        run(champion, control)
    selection = {"manifest_sha256": digest(workspace / "manifest.json"), "scaling": scaling,
                 "selected_recurrent": champion, "candidates": records}
    write_json(workspace / "selection.json", selection)


def fit(family, train, target, validation, validation_target, config):
    torch.manual_seed(config["seed"])
    generator = torch.Generator().manual_seed(config["seed"])
    model = Predictor(family, config["hidden_size"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    target = torch.tensor(target, dtype=torch.float32)
    clip = config["probability_clip"]
    best, best_epoch, checkpoint = math.inf, 0, None
    trace = []
    started = perf_counter()
    rss = psutil.Process()
    peak_rss = rss.memory_info().rss
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(target), generator=generator).split(config["batch_size"]):
            prediction = model(*(value[batch] for value in train)).clamp(clip, 1 - clip)
            loss = F.binary_cross_entropy(prediction, target[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        model.eval()
        value = float(bce(validation_target, probabilities(model, validation), clip).mean())
        trace.append({"epoch": epoch, "train_bce": total / len(target), "validation_bce": value})
        peak_rss = max(peak_rss, rss.memory_info().rss)
        if value < best:
            best, best_epoch = value, epoch
            checkpoint = {name: value.detach().clone() for name, value in model.state_dict().items()}
        if epoch - best_epoch >= config["patience"]:
            break
    model.load_state_dict(checkpoint)
    return model, {"best_epoch": best_epoch, "validation_bce": best, "learning_curve": trace,
                   "training_seconds": perf_counter() - started, "sampled_training_rss_mib": peak_rss / 2**20,
                   "parameters": sum(value.numel() for value in model.parameters())}


def deployment_scores(reference, data):
    counts = np.rint(data["static"].astype(np.float64) ** 2 - 1).astype(np.int64)
    return np.array([reference.recall(right, wrong, gap / 86400) for (right, wrong), gap in zip(counts, data["gap"], strict=True)])


def forget_curve(predict, data, config):
    grid = config["curve_days"]
    all_curves = np.column_stack([predict(round(days * 86400)) for days in grid])
    violations = np.diff(all_curves, axis=1) > config["gates"]["monotonic_tolerance"]
    lengths = data["length"]
    groups = {name: all_curves[mask].mean(axis=0).tolist() for name, mask in
              (("0", lengths == 0), ("1", lengths == 1), ("2+", lengths >= 2)) if mask.any()}
    return {"grid_days": grid, "mean_by_history": groups, "fraction_of_histories_with_increase": float(violations.any(1).mean()),
            "fraction_of_grid_steps_increasing": float(violations.mean())}


def benchmark(predict_one, count, config, rss_before):
    process = psutil.Process()
    for i in range(min(count, 50)):
        predict_one(i)
    laps = []
    rss = [rss_before, process.memory_info().rss]
    with torch.inference_mode():
        for index in range(count):
            started = perf_counter()
            predict_one(index)
            laps.append((perf_counter() - started) * 1000)
            if index % 25 == 0:
                rss.append(process.memory_info().rss)
    median, p95 = np.quantile(laps, [0.5, 0.95]).tolist()
    return {"p50_ms": median, "p95_ms": p95, "predictions": count, "sampled_process_rss_mib": max(rss) / 2**20,
            "incremental_rss_mib": (max(rss) - rss_before) / 2**20}


def evaluate(workspace, manifest, config, output):
    if output.exists() or (workspace / "test_opened.json").exists():
        raise FileExistsError("The test is already open or the result path already exists")
    selection_path = workspace / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection["manifest_sha256"] != digest(workspace / "manifest.json"):
        raise ValueError("Selection belongs to a different frozen manifest")
    for name, record in selection["candidates"].items():
        if digest(workspace / "weights" / f"{name}.pt") != record["weights_sha256"]:
            raise ValueError(f"Selected weights changed: {name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(workspace / "test_opened.json", {"selection_sha256": digest(selection_path)})
    test = checked_load(workspace / "test.npz", manifest["splits"]["test"]["sha256"])
    result = {"manifest": manifest, "selection_sha256": digest(selection_path), "runtime": {
        "python": platform.python_version(), "os": platform.platform(), "processor": platform.processor(),
        "torch": str(torch.__version__), "numpy": np.__version__, "threads": config["threads"]}, "models": {}}
    predictions = {}
    process = psutil.Process()
    reference = RecallModel()
    if reference.weights is None:
        raise ValueError("The original deployment model could not be loaded")
    count = min(len(test["gap"]), config["inference_repetitions"])
    positions = np.random.default_rng(config["seed"]).choice(len(test["gap"]), count, replace=False)
    counts = np.rint(test["static"][positions].astype(np.float64) ** 2 - 1).astype(np.int64)
    days = test["gap"][positions] / 86400

    def reference_one(index):
        return reference.recall(*counts[index], days[index])

    for name in ("deployment_reference", *selection["candidates"]):
        rss = process.memory_info().rss
        if name == "deployment_reference":
            performance = benchmark(reference_one, count, config, rss)
            curve = forget_curve(lambda gap: deployment_scores(reference, {**test, "gap": np.full_like(test["gap"], gap)}), test, config)
            prediction = deployment_scores(reference, test)
            complexity = {"serialized_bytes": WEIGHTS.stat().st_size, "parameters": len(reference.weights)}
        else:
            record = selection["candidates"][name]
            path = workspace / "weights" / f"{name}.pt"
            model = Predictor(record["family"], config["hidden_size"])
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            model.eval()
            inputs = tensors(test, selection["scaling"], record["control"], config["seed"] + 2)
            benchmark_inputs = [tuple(value[i:i + 1] for value in inputs) for i in positions]
            performance = benchmark(lambda i: model(*benchmark_inputs[i]), count, config, rss)
            curve = forget_curve(lambda gap: probabilities(model, (*inputs[:-1], torch.full_like(inputs[-1], gap / 86400))), test, config)
            prediction = probabilities(model, inputs)
            complexity = {"serialized_bytes": path.stat().st_size, "parameters": record["parameters"]}
        predictions[name] = prediction
        result["models"][name] = {"test": scores(test, prediction, config), "forgetting_curve": curve,
                                  "cost": {**complexity, **performance}}
        print(f"{name}: test scoring complete", flush=True)

    best = selection["selected_recurrent"]
    ordered = test["length"] >= 2
    cold = test["length"] == 0
    y, users = fraction(test), test["learner"]
    pairs = {"vs_history_logistic_all": ("history_logistic", np.ones(len(y), dtype=bool)),
             "vs_history_logistic_order_eligible": ("history_logistic", ordered),
             "vs_history_logistic_cold": ("history_logistic", cold),
             "vs_shuffled_order_eligible": (f"{best}_shuffled", ordered), "vs_last_order_eligible": (f"{best}_last", ordered)}
    gains = {label: paired_gain(y[mask], predictions[baseline][mask], predictions[best][mask], users[mask], config)
             for label, (baseline, mask) in pairs.items()}
    gates = config["gates"]
    gain, shuffle = (gains[key] for key in ("vs_history_logistic_all", "vs_shuffled_order_eligible"))
    best_result = result["models"][best]
    cost = best_result["cost"]
    checks = {"quality": gain["bce_gain"] >= gates["bce_gain"] and gain["ci95"][0] > 0,
              "chronological_benefit": shuffle["bce_gain"] >= gates["shuffle_bce_gain"] and shuffle["ci95"][0] > 0,
              "cold_start": gains["vs_history_logistic_cold"]["bce_gain"] >= -gates["cold_start_max_bce_increase"],
              "monotonic": best_result["forgetting_curve"]["fraction_of_histories_with_increase"] == 0,
              "lightweight": cost["p95_ms"] <= gates["max_p95_ms"] and cost["serialized_bytes"] <= gates["max_size_bytes"]
              and cost["incremental_rss_mib"] <= gates["max_incremental_rss_mib"]}
    result["selected_recurrent"] = best
    result["paired_bce_gains"] = gains
    result["acceptance"] = {"checks": checks, "passed": all(checks.values()), "deployment": "retain_production_logistic"}
    write_json(output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "test"))
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    manifest = json.loads((args.workspace / "manifest.json").read_text(encoding="utf-8"))
    if manifest["protocol_sha256"] != digest(PROTOCOL) or manifest["deployment_reference_sha256"] != digest(WEIGHTS):
        raise ValueError("Protocol or deployment reference differs from the frozen manifest")
    torch.set_num_threads(config["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.phase == "select":
        select(args.workspace, manifest, config)
    elif args.output is None:
        parser.error("test requires --output")
    else:
        evaluate(args.workspace, manifest, config, args.output)


if __name__ == "__main__":
    main()
