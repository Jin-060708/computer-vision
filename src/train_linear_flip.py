import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import LinearSVC

from train_svm import find_best_threshold, load_features

C_VALUES = (0.001, 0.003, 0.01, 0.03)
FINAL_C = 0.003
MODEL_PATH = Path("models/pedestrian_svm_linear_flip.joblib")
REPORT_PATH = Path("data/evaluation/linear_flip_metrics.json")


def summarize(y_true, scores, threshold, groups):
    predictions = np.where(scores >= threshold, 1, -1)
    matrix = confusion_matrix(y_true, predictions, labels=[-1, 1])
    result = {
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "average_precision": float(average_precision_score(y_true == 1, scores)),
        "threshold": float(threshold),
        "confusion_matrix": {
            "labels": ["negative", "positive"],
            "tn": int(matrix[0, 0]),
            "fp": int(matrix[0, 1]),
            "fn": int(matrix[1, 0]),
            "tp": int(matrix[1, 1]),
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
    parser = argparse.ArgumentParser(description="训练线性 SVM（HOG + 水平翻转增强），兼容 OpenCV HOG 检测器")
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--C", type=float, default=FINAL_C)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    args = parser.parse_args()

    X_train, y_train, _, train_groups = load_features("train")
    X_val, y_val, _, val_groups = load_features("val")
    X_test, y_test, _, test_groups = load_features("test")
    flipped_path = Path("data/features/train_flipped.npz")
    if not flipped_path.exists():
        raise FileNotFoundError(f"找不到翻转特征: {flipped_path}，请先运行 python src/make_flip_features.py")
    flipped = np.load(flipped_path, allow_pickle=False)
    X_train = np.vstack([X_train, flipped["X"].astype(np.float32)])
    y_train = np.concatenate([y_train, y_train])
    print(f"水平翻转增强后训练集: {X_train.shape}", flush=True)

    search_results = []
    best = None
    C_values = C_VALUES if args.search else (args.C,)
    for C in C_values:
        started = time.perf_counter()
        model = LinearSVC(C=C, class_weight="balanced", max_iter=30000, random_state=42)
        model.fit(X_train, y_train)
        val_scores = model.decision_function(X_val)
        threshold, val_f1 = find_best_threshold(y_val, val_scores)
        row = {
            "C": float(C),
            "validation_f1": float(val_f1),
            "threshold": float(threshold),
            "fit_seconds": round(time.perf_counter() - started, 1),
        }
        search_results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if best is None or val_f1 > best["validation_f1"]:
            best = {**row, "model": model, "val_scores": val_scores}

    model = best["model"]
    threshold = best["threshold"]
    validation_metrics = summarize(y_val, best["val_scores"], threshold, val_groups)
    test_scores = model.decision_function(X_test)
    test_metrics = summarize(y_test, test_scores, threshold, test_groups)

    model_info = {
        "model": model,
        "threshold": float(threshold),
        "C": float(best["C"]),
        "feature_dim": 3780,
        "window_size": (64, 128),
        "class_weight": "balanced",
        "augmentation": "horizontal_flip",
        "experiment": "linear_svm_plus_flip_augmentation",
    }
    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_info, args.model)
    report = {
        "model": "HOG + LinearSVM",
        "selected_parameters": {"C": float(best["C"]), "threshold": float(threshold)},
        "training_data": {
            "original_samples": int(len(y_train) // 2),
            "effective_samples": int(len(y_train)),
            "augmentation": "horizontal_flip",
            "feature_dimension": 3780,
            "class_weight": "balanced",
        },
        "validation": validation_metrics,
        "test": test_metrics,
        "search": search_results,
        "note": "超参数按验证集 F1 选择；翻转增强只用于训练。该模型可直接转换为 OpenCV HOGDetector 的 SVM 权重。",
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Validation:", json.dumps(validation_metrics, ensure_ascii=False))
    print("Test:", json.dumps(test_metrics, ensure_ascii=False))
    print(f"model: {args.model}")
    print(f"report: {args.report}")


if __name__ == "__main__":
    main()
