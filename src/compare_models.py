import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score

from train_svm import load_features

MODELS = {
    "baseline_linear": Path("models/pedestrian_svm_baseline.joblib"),
    "optimized_linear": Path("models/pedestrian_svm_optimized.joblib"),
    "linear_flip": Path("models/pedestrian_svm_linear_flip.joblib"),
    "rbf_flip": Path("models/pedestrian_svm_rbf.joblib"),
}


def metrics(y_true, scores, threshold, groups):
    predictions = np.where(scores >= threshold, 1, -1)
    matrix = confusion_matrix(y_true, predictions, labels=[-1, 1])
    result = {
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "average_precision": float(average_precision_score(y_true == 1, scores)),
        "threshold": float(threshold),
        "counts": {
            "tn": int(matrix[0, 0]),
            "fp": int(matrix[0, 1]),
            "fn": int(matrix[1, 0]),
            "tp": int(matrix[1, 1]),
            "predicted_positive": int(matrix[0, 1] + matrix[1, 1]),
            "actual_positive": int(matrix[1, 0] + matrix[1, 1]),
        },
        "false_positive_rate_by_group": {},
    }
    for group in ("person-like", "background"):
        mask = (y_true == -1) & (groups == group)
        result["false_positive_rate_by_group"][group] = (
            float(np.mean(predictions[mask] == 1)) if np.any(mask) else None
        )
    return result


def main():
    X_train, y_train, _, train_groups = load_features("train")
    X_val, y_val, _, val_groups = load_features("val")
    X_test, y_test, test_paths, test_groups = load_features("test")
    output = {}
    for name, path in MODELS.items():
        info = joblib.load(path)
        model = info["model"]
        threshold = float(info["threshold"])
        entry = {
            "path": str(path),
            "model_type": type(model).__name__,
            "kernel": "rbf" if not hasattr(model, "coef_") else "linear",
            "threshold": threshold,
            "C": info.get("C"),
            "gamma": info.get("gamma"),
            "augmentation": info.get("augmentation"),
            "feature_dim": info.get("feature_dim", 3780),
            "test": metrics(y_test, model.decision_function(X_test), threshold, test_groups),
            "validation": metrics(y_val, model.decision_function(X_val), threshold, val_groups),
        }
        output[name] = entry
        print(name, "test", {k: entry["test"][k] for k in ("precision", "recall", "f1", "average_precision")}, flush=True)
    path = Path("data/evaluation/model_comparison.json")
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()
