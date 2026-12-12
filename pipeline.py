import json
from pathlib import Path

import joblib
import pandas as pd
import torch
import torch.nn as nn


folder = Path(__file__).parent
artifacts = folder / "artifacts"
preprocessing = joblib.load(artifacts / "preprocessing.joblib")
paper_artifacts = artifacts / "paper"
baseline_artifacts = artifacts / "baseline"
feature_count = len(preprocessing["feature_columns"])

with open(paper_artifacts / "threshold.json", encoding="utf-8") as file:
    paper_threshold = float(json.load(file)["threshold"])
with open(baseline_artifacts / "baseline_threshold.json", encoding="utf-8") as file:
    baseline_threshold = float(json.load(file)["threshold"])


class PaperMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 300),
            nn.Tanh(),
            nn.Linear(300, 300),
            nn.Tanh(),
            nn.Linear(300, 300),
            nn.Tanh(),
            nn.Linear(300, 1),
            nn.Sigmoid(),
        )

    def forward(self, values):
        return self.network(values)


paper_model = PaperMLP(feature_count)
paper_model.load_state_dict(
    torch.load(paper_artifacts / "model_weights.pt", map_location="cpu", weights_only=True)
)
paper_model.eval()

baseline_weights = torch.load(
    baseline_artifacts / "baseline_weights.pt", map_location="cpu", weights_only=True
)
baseline_units = baseline_weights["0.weight"].shape[0]
baseline_model = nn.Sequential(
    nn.Linear(feature_count, baseline_units),
    nn.ReLU(),
    nn.Linear(baseline_units, 1),
    nn.Sigmoid(),
)
baseline_model.load_state_dict(baseline_weights)
baseline_model.eval()

models = {"paper": paper_model, "baseline": baseline_model}
thresholds = {"paper": paper_threshold, "baseline": baseline_threshold}
threshold = paper_threshold


def predict_probability(raw_values, model_name="paper"):
    values = pd.DataFrame([raw_values], columns=preprocessing["feature_columns"])
    values = pd.DataFrame(
        preprocessing["imputer"].transform(values),
        columns=preprocessing["feature_columns"],
    )
    for column, (lower, upper) in preprocessing["iqr_bounds"].items():
        values[column] = values[column].clip(lower, upper)
    columns = preprocessing["continuous_columns"]
    values.loc[:, columns] = preprocessing["scaler"].transform(values[columns])
    tensor = torch.tensor(values.to_numpy(dtype="float32"))
    with torch.no_grad():
        probability = models[model_name](tensor).item()
    return float(probability)


def get_threshold(model_name="paper"):
    return thresholds[model_name]


def predict_decision(probability, model_name="paper"):
    return probability >= get_threshold(model_name)
