import json
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

from detection import detect_image, draw_detections, load_hog_detector, read_person_boxes

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_LABELS = {
    "baseline_linear": "Linear baseline",
    "optimized_linear": "Linear + person-like weight",
    "linear_flip": "Linear + flip augmentation",
    "rbf_flip": "RBF + flip augmentation",
}
MODEL_PATHS = {
    "baseline_linear": ROOT / "models" / "pedestrian_svm_baseline.joblib",
    "optimized_linear": ROOT / "models" / "pedestrian_svm_optimized.joblib",
    "linear_flip": ROOT / "models" / "pedestrian_svm_linear_flip.joblib",
    "rbf_flip": ROOT / "models" / "pedestrian_svm_rbf.joblib",
}


def main():
    data = np.load(ROOT / "data" / "features" / "test.npz", allow_pickle=False)
    X_test = data["X"]
    y_test = data["y"]
    comparison = json.loads((ROOT / "data" / "evaluation" / "model_comparison.json").read_text(encoding="utf-8"))

    curves = {}
    for name, path in MODEL_PATHS.items():
        info = joblib.load(path)
        scores = info["model"].decision_function(X_test)
        precision, recall, _ = precision_recall_curve(y_test == 1, scores)
        curves[name] = (precision, recall)
        print("loaded", name, flush=True)

    plt.figure(figsize=(7.2, 5.2))
    colors = {"baseline_linear": "#7f7f7f", "optimized_linear": "#bcbd22", "linear_flip": "#1f77b4", "rbf_flip": "#d62728"}
    for name in MODEL_PATHS:
        precision, recall = curves[name]
        ap = comparison[name]["test"]["average_precision"]
        plt.plot(recall, precision, label=f"{MODEL_LABELS[name]} (AP={ap:.3f})", color=colors[name], linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Test set precision-recall curves (64x128 windows)")
    plt.xlim(0, 1.02)
    plt.ylim(0, 1.02)
    plt.grid(alpha=0.3)
    plt.legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "pr_curves_test.png", dpi=160)
    plt.close()

    names = list(MODEL_PATHS)
    metrics = ["precision", "recall", "f1", "average_precision"]
    metric_labels = ["Precision", "Recall", "F1", "AP"]
    values = np.array([[comparison[name]["test"][key] for key in metrics] for name in names])
    x = np.arange(len(names))
    width = 0.2
    plt.figure(figsize=(9, 5))
    for index, (metric_label, _) in enumerate(zip(metric_labels, metrics)):
        plt.bar(x + (index - 1.5) * width, values[:, index], width, label=metric_label)
    plt.xticks(x, [MODEL_LABELS[name] for name in names], rotation=12, ha="right", fontsize=8)
    plt.ylim(0, 1.0)
    plt.ylabel("Score")
    plt.title("Test set window classification comparison")
    plt.legend(ncol=4, fontsize=8)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "model_comparison_test.png", dpi=160)
    plt.close()

    rbf_counts = comparison["rbf_flip"]["test"]["counts"]
    matrix = np.array([[rbf_counts["tn"], rbf_counts["fp"]], [rbf_counts["fn"], rbf_counts["tp"]]])
    plt.figure(figsize=(5, 4.4))
    image = plt.imshow(matrix, cmap="Blues")
    plt.xticks([0, 1], ["Predicted negative", "Predicted positive"])
    plt.yticks([0, 1], ["Actual negative", "Actual positive"])
    for row in range(2):
        for column in range(2):
            plt.text(column, row, str(matrix[row, column]), ha="center", va="center",
                     color="white" if matrix[row, column] > matrix.max() / 2 else "black", fontsize=14)
    plt.title("RBF + flip: test confusion matrix")
    plt.colorbar(image)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "rbf_confusion_matrix_test.png", dpi=160)
    plt.close()

    detection = json.loads((ROOT / "output" / "eval_test_linear_flip" / "test_metrics.json").read_text(encoding="utf-8"))
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    labels = ["Precision", "Recall", "F1", "Mean IoU"]
    values = [detection["precision"], detection["recall"], detection["f1"], detection["mean_iou"]]
    bars = axes[0].bar(labels, values, color=["#4c72b0", "#dd8452", "#55a868", "#c44e52"])
    axes[0].set_ylim(0, 1.0)
    axes[0].set_title("End-to-end detection on Test (IoU@0.5)")
    for bar, value in zip(bars, values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.3f}", ha="center", fontsize=9)
    counts = detection["box_counts"]
    labels = ["Predicted", "Ground truth", "TP", "FP", "FN"]
    values = [counts["predicted"], counts["ground_truth"], counts["true_positive"], counts["false_positive"], counts["false_negative"]]
    bars = axes[1].bar(labels, values, color=["#8c8c8c", "#8c8c8c", "#55a868", "#c44e52", "#4c72b0"])
    axes[1].set_yscale("log")
    axes[1].set_title("Bounding-box counts on Test")
    for bar, value in zip(bars, values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value * 1.05 if value > 0 else 0.5, str(value), ha="center", fontsize=9)
    figure.tight_layout()
    figure.savefig(FIG_DIR / "detection_metrics_test.png", dpi=160)
    plt.close(figure)

    info = joblib.load(MODEL_PATHS["linear_flip"])
    hog = load_hog_detector(info)
    for name in ("image (13)", "image (106)"):
        image = cv2.imread(str(ROOT / "archive" / "Test" / "JPEGImages" / f"{name}.jpg"))
        annotation = ROOT / "archive" / "Test" / "Annotations" / f"{name}.xml"
        truth = read_person_boxes(annotation, image.shape)
        detections = detect_image(image, hog, float(info["threshold"]), 1.05, 8, 0.45, 1000)
        visual = draw_detections(image, detections, truth)
        output = FIG_DIR / f"detection_example_{name.replace(' ', '_').replace('(', '').replace(')', '')}.jpg"
        cv2.imwrite(str(output), visual)
        print(name, "gt", len(truth), "pred", len(detections), "output", output, flush=True)
    print("figures saved", FIG_DIR)


if __name__ == "__main__":
    main()
