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
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.svm import SVC

from train_svm import find_best_threshold, load_features

C_VALUES = (0.5, 1.0, 3.0)
GAMMA_MULTIPLIERS = (1.0, 2.0)
FINAL_C = 3.0
FINAL_GAMMA_MULTIPLIER = 2.0
MODEL_PATH = Path("models/pedestrian_svm_rbf.joblib")
REPORT_PATH = Path("data/evaluation/rbf_metrics.json")
CURVE_PATH = Path("data/evaluation/rbf_test_scores.npz")


def summarize(y_true, scores, threshold, groups, groups_for_report=("person-like", "background")):
    predictions = np.where(scores >= threshold, 1, -1)
    precision = float(precision_score(y_true, predictions, zero_division=0))
    recall = float(recall_score(y_true, predictions, zero_division=0))
    f1 = float(f1_score(y_true, predictions, zero_division=0))
    matrix = confusion_matrix(y_true, predictions, labels=[-1, 1])
    result = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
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
    for group in groups_for_report:
        mask = (y_true == -1) & (groups == group)
        result["false_positive_rate_by_group"][group] = (
            float(np.mean(predictions[mask] == 1)) if np.any(mask) else None
        )
    return result


def main():
    parser = argparse.ArgumentParser(description="训练 RBF 核 SVM（HOG 特征 + 水平翻转增强）")
    parser.add_argument("--search", action="store_true", help="在验证集上搜索 C 与 gamma，而不是使用默认最佳参数")
    parser.add_argument("--C", type=float, default=None)
    parser.add_argument("--gamma-multiplier", type=float, default=None)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--curve", type=Path, default=CURVE_PATH)
    parser.add_argument("--no-flip", action="store_true", help="不使用水平翻转增强")
    args = parser.parse_args()

    X_train, y_train, _, train_groups = load_features("train")
    X_val, y_val, _, val_groups = load_features("val")
    X_test, y_test, test_paths, test_groups = load_features("test")

    if not args.no_flip:
        flipped_path = Path("data/features/train_flipped.npz")
        if not flipped_path.exists():
            raise FileNotFoundError(
                f"找不到翻转特征: {flipped_path}，请先运行 python src/make_flip_features.py"
            )
        flipped = np.load(flipped_path, allow_pickle=False)
        X_train = np.vstack([X_train, flipped["X"].astype(np.float32)])
        y_train = np.concatenate([y_train, y_train])
        print(f"水平翻转增强后训练集: {X_train.shape}", flush=True)

    base_gamma = float(1.0 / (X_train.shape[1] * X_train.var()))
    print(f"base_gamma={base_gamma:.12f}", flush=True)

    search_results = []
    if args.search:
        best = None
        for C in C_VALUES:
            for multiplier in GAMMA_MULTIPLIERS:
                gamma = base_gamma * multiplier
                started = time.perf_counter()
                model = SVC(
                    kernel="rbf", C=C, gamma=gamma, class_weight="balanced", cache_size=1000
                )
                model.fit(X_train, y_train)
                val_scores = model.decision_function(X_val)
                threshold, val_f1 = find_best_threshold(y_val, val_scores)
                row = {
                    "C": C,
                    "gamma_multiplier": multiplier,
                    "gamma": float(gamma),
                    "validation_f1": float(val_f1),
                    "threshold": float(threshold),
                    "n_support": int(len(model.support_)),
                    "fit_seconds": round(time.perf_counter() - started, 1),
                }
                search_results.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                if best is None or val_f1 > best["validation_f1"]:
                    best = {**row, "model": model}
        model = best["model"]
        C = best["C"]
        gamma_multiplier = best["gamma_multiplier"]
        threshold = best["threshold"]
        gamma = best["gamma"]
    else:
        C = args.C if args.C is not None else FINAL_C
        gamma_multiplier = (
            args.gamma_multiplier
            if args.gamma_multiplier is not None
            else FINAL_GAMMA_MULTIPLIER
        )
        gamma = base_gamma * gamma_multiplier
        started = time.perf_counter()
        model = SVC(
            kernel="rbf", C=C, gamma=gamma, class_weight="balanced", cache_size=1000
        )
        model.fit(X_train, y_train)
        print(f"fit done in {time.perf_counter() - started:.1f}s, nSV={len(model.support_)}", flush=True)
        val_scores = model.decision_function(X_val)
        threshold, val_f1 = find_best_threshold(y_val, val_scores)

    validation_metrics = summarize(y_val, val_scores, threshold, val_groups)
    test_scores = model.decision_function(X_test)
    test_metrics = summarize(y_test, test_scores, threshold, test_groups)

    model_info = {
        "model": model,
        "threshold": float(threshold),
        "C": float(C),
        "gamma": float(gamma),
        "gamma_multiplier": float(gamma_multiplier),
        "base_gamma": float(base_gamma),
        "feature_dim": 3780,
        "window_size": (64, 128),
        "class_weight": "balanced",
        "augmentation": None if args.no_flip else "horizontal_flip",
        "experiment": "rbf_kernel_plus_flip_augmentation",
    }
    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.curve.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_info, args.model, compress=3)

    precision, recall, thresholds = precision_recall_curve(y_test == 1, test_scores)
    np.savez_compressed(
        args.curve,
        test_scores=test_scores,
        y_test=y_test,
        groups=test_groups,
        paths=test_paths,
        threshold=float(threshold),
        precision=precision,
        recall=recall,
        thresholds=thresholds,
    )

    report = {
        "model": "HOG + RBF-SVM",
        "selected_parameters": {
            "C": float(C),
            "gamma": float(gamma),
            "gamma_multiplier": float(gamma_multiplier),
            "threshold": float(threshold),
        },
        "training_data": {
            "original_samples": int(len(y_train) // (2 if not args.no_flip else 1)),
            "effective_samples": int(len(y_train)),
            "n_support_vectors": int(len(model.support_)),
            "augmentation": None if args.no_flip else "horizontal_flip",
            "feature_dimension": 3780,
            "kernel": "rbf",
        },
        "validation": validation_metrics,
        "test": test_metrics,
        "search": search_results,
        "note": "超参数按验证集 F1 选择，测试集只用于最终报告；翻转增强只用于训练，验证/测试集保持原图。",
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Validation:", json.dumps(validation_metrics, ensure_ascii=False))
    print("Test:", json.dumps(test_metrics, ensure_ascii=False))
    print(f"model: {args.model}")
    print(f"report: {args.report}")
    print(f"curve: {args.curve}")


if __name__ == "__main__":
    main()
