import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.svm import SVC

from train_svm import find_best_threshold, load_features
from train_rbf import summarize

MODEL_PATH = Path("models/pedestrian_svm_rbf_texture.joblib")
REPORT_PATH = Path("data/evaluation/rbf_texture_metrics.json")
SCORES_PATH = Path("data/evaluation/rbf_texture_test_scores.npz")


def load_texture(split):
    path = Path("data/features") / f"{split}_texture.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"找不到纹理特征: {path}，请先运行 python src/extract_texture.py"
        )
    data = np.load(path, allow_pickle=False)
    return data["T"].astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="训练 HOG + LBP 纹理特征的 RBF SVM")
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--gamma-multiplier", type=float, default=2.0)
    parser.add_argument("--flip", action="store_true", help="同时使用水平翻转训练样本（训练会慢很多）")
    parser.add_argument("--cache-size", type=int, default=1000)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--scores", type=Path, default=SCORES_PATH)
    args = parser.parse_args()

    X_train, y_train, _, _ = load_features("train")
    X_val, y_val, _, val_groups = load_features("val")
    X_test, y_test, test_paths, test_groups = load_features("test")
    texture_train = load_texture("train")
    texture_val = load_texture("val")
    texture_test = load_texture("test")

    X_train = np.hstack([X_train, texture_train]).astype(np.float32)
    X_val = np.hstack([X_val, texture_val]).astype(np.float32)
    X_test = np.hstack([X_test, texture_test]).astype(np.float32)

    if args.flip:
        flipped_hog = np.load("data/features/train_flipped.npz", allow_pickle=False)["X"].astype(np.float32)
        flipped_texture = np.load("data/features/train_texture.npz", allow_pickle=False)["T_flipped"].astype(np.float32)
        X_train = np.vstack([X_train, np.hstack([flipped_hog, flipped_texture]).astype(np.float32)])
        y_train = np.concatenate([y_train, y_train])
        print(f"水平翻转后训练样本数: {len(y_train)}", flush=True)

    print(f"特征维数: {X_train.shape[1]}（HOG 3780 + LBP 1888）", flush=True)
    base_gamma = float(1.0 / (X_train.shape[1] * X_train.var()))
    gamma = float(base_gamma * args.gamma_multiplier)
    print(f"base_gamma={base_gamma:.12f} gamma={gamma:.12f}", flush=True)

    started = time.perf_counter()
    model = SVC(
        kernel="rbf",
        C=args.C,
        gamma=gamma,
        class_weight="balanced",
        cache_size=args.cache_size,
    ).fit(X_train, y_train)
    print(f"训练完成: {time.perf_counter() - started:.1f}s，支持向量 {len(model.support_)}", flush=True)

    val_scores = model.decision_function(X_val)
    threshold, val_f1 = find_best_threshold(y_val, val_scores)
    validation_metrics = summarize(y_val, val_scores, threshold, val_groups)
    test_scores = model.decision_function(X_test)
    test_metrics = summarize(y_test, test_scores, threshold, test_groups)

    model_info = {
        "model": model,
        "threshold": float(threshold),
        "C": float(args.C),
        "gamma": float(gamma),
        "gamma_multiplier": float(args.gamma_multiplier),
        "base_gamma": float(base_gamma),
        "feature_dim": int(X_train.shape[1]),
        "feature_type": "hog_lbp",
        "texture_dim": 1888,
        "texture_method": "uniform_lbp_8_1_59bins_4x8cells_sqrt",
        "window_size": (64, 128),
        "class_weight": "balanced",
        "augmentation": "horizontal_flip" if args.flip else None,
        "experiment": "rbf_kernel_hog_plus_lbp_texture",
    }
    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_info, args.model, compress=3)

    np.savez_compressed(
        args.scores,
        test_scores=test_scores,
        y_test=y_test,
        groups=test_groups,
        paths=test_paths,
        threshold=float(threshold),
    )

    report = {
        "model": "HOG + LBP texture + RBF-SVM",
        "selected_parameters": {
            "C": float(args.C),
            "gamma": float(gamma),
            "gamma_multiplier": float(args.gamma_multiplier),
            "threshold": float(threshold),
        },
        "training_data": {
            "original_samples": 4072,
            "effective_samples": int(len(y_train)),
            "n_support_vectors": int(len(model.support_)),
            "augmentation": "horizontal_flip" if args.flip else None,
            "feature_dimension": int(X_train.shape[1]),
            "hog_dimension": 3780,
            "texture_dimension": 1888,
            "texture": "8-neighbor radius-1 uniform LBP, 59 bins per 16x16 block, 4x8 grid, sqrt-normalized",
        },
        "validation": validation_metrics,
        "test": test_metrics,
        "note": "阈值按验证集 F1 最大化选择；测试集只用于最终报告。gamma = gamma_multiplier / (特征维数 × 训练特征方差)。",
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Validation:", json.dumps(validation_metrics, ensure_ascii=False))
    print("Test:", json.dumps(test_metrics, ensure_ascii=False))
    print("model:", args.model)
    print("report:", args.report)


if __name__ == "__main__":
    main()
