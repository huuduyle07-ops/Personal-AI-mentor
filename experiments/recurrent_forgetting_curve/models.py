"""CPU logistic, half-life, and recurrent recall predictors."""

import math

import numpy as np
import torch
from torch import nn


FAMILIES = ("logistic", "history_logistic", "hlr", "rnn", "gru", "lstm", "gru_hlr")
RECURRENT = ("rnn", "gru", "lstm", "gru_hlr")


def controlled_history(history, length, control, seed):
    if control == "chronological":
        return history, length
    if control == "last":
        last = np.zeros_like(history[:, :1])
        used = length > 0
        last[used, 0] = history[used, length[used] - 1]
        return last, used.astype(np.int64)
    if control != "shuffled":
        raise ValueError(f"Unknown history control {control!r}")
    rng = np.random.default_rng(seed)
    output = history.copy()
    for row in np.flatnonzero(length > 1):
        original = np.arange(length[row])
        order = rng.permutation(original)
        if np.array_equal(original, order):
            order = np.roll(order, 1)
        output[row, original] = history[row, order]
    return output, length


def fit_scaling(data):
    values = {key: data[key] for key in ("static", "summary")}
    valid_steps = np.arange(data["history"].shape[1]) < data["length"][:, None]
    values["history"] = data["history"][valid_steps]
    return {name: {"mean": matrix.mean(axis=0).tolist(), "std": np.maximum(matrix.std(axis=0), 1e-6).tolist()}
            for name, matrix in values.items()}


def tensors(data, scaling, control="chronological", seed=0):
    history, length = controlled_history(data["history"], data["length"], control, seed)
    values = {"static": data["static"], "summary": data["summary"], "history": history}
    normalized = [torch.tensor((values[key] - scaling[key]["mean"]) / scaling[key]["std"], dtype=torch.float32)
                  for key in ("static", "summary", "history")]
    return (*normalized, torch.from_numpy(length), torch.tensor(data["gap"] / 86400, dtype=torch.float32))


class Predictor(nn.Module):
    def __init__(self, family, hidden):
        super().__init__()
        self.family = family
        self.half_life = family in ("hlr", "gru_hlr")
        if family in RECURRENT:
            cell = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM, "gru_hlr": nn.GRU}[family]
            self.initial = nn.Linear(2, hidden)
            self.recurrent = cell(3, hidden, batch_first=True)
            head_width = hidden
        else:
            head_width = 10 if family == "history_logistic" else 2
        self.head = nn.Linear(head_width, 1)
        if self.half_life:
            nn.init.constant_(self.head.bias, 3.0)
        else:
            nn.init.constant_(self.head.bias, 2.0)
            self.time_weight = nn.Parameter(torch.tensor(-0.1))

    def forward(self, static, summary, history, length, days):
        state = static
        if self.family in RECURRENT:
            initial = self.initial(static).tanh().unsqueeze(0)
            initial_state = (initial, torch.zeros_like(initial)) if self.family == "lstm" else initial
            outputs, _ = self.recurrent(history, initial_state)
            latest = outputs[torch.arange(len(length)), (length - 1).clamp(min=0)]
            state = torch.where(length[:, None] > 0, latest, initial[0])
        elif self.family == "history_logistic":
            state = torch.cat((static, summary), dim=1)
        score = self.head(state).squeeze(-1)
        if self.half_life:
            half_life = torch.exp2(score.clamp(-12, 16))
            return torch.exp(-math.log(2) * days / half_life)
        return torch.sigmoid(score + self.time_weight * torch.log1p(days))


def probabilities(model, inputs, batch=1024):
    with torch.inference_mode():
        return torch.cat([model(*(value[start:start + batch] for value in inputs))
                          for start in range(0, len(inputs[0]), batch)]).numpy()
