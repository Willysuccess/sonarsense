from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent
TRAINING_DATA = ROOT / "data" / "Copyofsonardata.csv"
MODEL_PATH = ROOT / "model" / "sonar_svc_pipeline.joblib"
OUTPUT_DIR = ROOT / "synthetic_validation"
FEATURES = [f"feature_{i}" for i in range(1, 61)]
REPLICATES = 5

CONDITIONS = {
    "clean_reference": {"noise_sigma": 0.0, "dropout_rate": 0.0},
    "low_noise_sigma_0.005": {"noise_sigma": 0.005, "dropout_rate": 0.0},
    "moderate_noise_sigma_0.02": {"noise_sigma": 0.02, "dropout_rate": 0.0},
    "high_noise_sigma_0.05": {"noise_sigma": 0.05, "dropout_rate": 0.0},
    "feature_dropout_10pct": {"noise_sigma": 0.0, "dropout_rate": 0.10},
    "combined_noise_0.02_dropout_10pct": {"noise_sigma": 0.02, "dropout_rate": 0.10},
}


def load_training_data():
    df = pd.read_csv(TRAINING_DATA, header=None)
    X = df.iloc[:, :60].astype(float).to_numpy()
    y = df.iloc[:, 60].astype(str).map({"R": 0, "M": 1}).to_numpy()
    return X, y


def transform(X, noise_sigma, dropout_rate, rng):
    result = X.copy()
    if noise_sigma:
        result = result + rng.normal(0.0, noise_sigma, size=result.shape)
    result = np.clip(result, 0.0, 1.0)
    if dropout_rate:
        mask = rng.random(result.shape) < dropout_rate
        result[mask] = 0.0
    return result


def evaluate(model, X, y):
    predictions = model.predict(X).astype(int)
    probabilities = model.predict_proba(X)[:, 1]
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "false_rock_rate": float(confusion_matrix(y, predictions).ravel()[1] / max((y == 0).sum(), 1)),
        "false_mine_rate": float(confusion_matrix(y, predictions).ravel()[2] / max((y == 1).sum(), 1)),
    }


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    X, y = load_training_data()
    model = joblib.load(MODEL_PATH)
    all_rows = []
    result_rows = []

    for condition_index, (condition, settings) in enumerate(CONDITIONS.items()):
        for replicate in range(REPLICATES):
            seed = 20261208 + condition_index * 100 + replicate
            rng = np.random.default_rng(seed)
            X_variant = transform(X, settings["noise_sigma"], settings["dropout_rate"], rng)
            metrics = evaluate(model, X_variant, y)
            metrics.update({
                "condition": condition,
                "replicate": replicate + 1,
                "seed": seed,
                "noise_sigma": settings["noise_sigma"],
                "dropout_rate": settings["dropout_rate"],
                "mean_absolute_change": float(np.abs(X_variant - X).mean()),
            })
            result_rows.append(metrics)
            rows = pd.DataFrame(X_variant, columns=FEATURES)
            rows["label"] = np.where(y == 1, "M", "R")
            rows["condition"] = condition
            rows["replicate"] = replicate + 1
            rows["source_row"] = np.arange(len(rows))
            all_rows.append(rows)

            if replicate == 0:
                rows.drop(columns=["condition", "replicate", "source_row"]).to_csv(
                    OUTPUT_DIR / f"{condition}.csv", index=False
                )

    results = pd.DataFrame(result_rows)
    results.to_csv(OUTPUT_DIR / "synthetic_validation_results.csv", index=False)
    pd.concat(all_rows, ignore_index=True).to_csv(OUTPUT_DIR / "synthetic_robustness_dataset.csv", index=False)

    summary = (
        results.groupby("condition", sort=False)
        .agg({
            "accuracy": ["mean", "std"],
            "balanced_accuracy": ["mean", "std"],
            "precision": ["mean", "std"],
            "recall": ["mean", "std"],
            "f1": ["mean", "std"],
            "roc_auc": ["mean", "std"],
            "false_rock_rate": ["mean", "std"],
            "false_mine_rate": ["mean", "std"],
            "mean_absolute_change": "mean",
        })
    )
    summary.columns = ["_".join(col).strip("_") for col in summary.columns.to_flat_index()]
    summary = summary.reset_index()
    summary.to_csv(OUTPUT_DIR / "synthetic_validation_summary.csv", index=False)
    (OUTPUT_DIR / "synthetic_validation_summary.json").write_text(
        json.dumps(summary.to_dict(orient="records"), indent=2)
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
