"""VOC-style evaluation for pedestrian bounding-box detections."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .data import Box, DatasetRecord, box_iou, parse_annotation, read_image
from .model import Detection, PedestrianDetector


def evaluate_predictions(
    predictions: list[tuple[str, Detection]],
    ground_truth: dict[str, list[Box]],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute detection precision, recall, F1, and interpolated AP."""
    if not 0 < iou_threshold <= 1:
        raise ValueError("Evaluation IoU threshold must be in (0, 1].")
    matchable = {
        image_id: [box for box in boxes if not box.difficult]
        for image_id, boxes in ground_truth.items()
    }
    ignored = {
        image_id: [box for box in boxes if box.difficult]
        for image_id, boxes in ground_truth.items()
    }
    matched = {image_id: [False] * len(boxes) for image_id, boxes in matchable.items()}
    positive_count = sum(map(len, matchable.values()))
    ordered = sorted(predictions, key=lambda item: item[1].score, reverse=True)
    true_positives: list[int] = []
    false_positives: list[int] = []

    for image_id, detection in ordered:
        boxes = matchable.get(image_id, [])
        overlaps = [box_iou(detection.xyxy, box) for box in boxes]
        best = int(np.argmax(overlaps)) if overlaps else -1
        if best >= 0 and overlaps[best] >= iou_threshold and not matched[image_id][best]:
            matched[image_id][best] = True
            true_positives.append(1)
            false_positives.append(0)
        elif any(box_iou(detection.xyxy, box) >= iou_threshold for box in ignored.get(image_id, [])):
            continue
        else:
            true_positives.append(0)
            false_positives.append(1)

    tp = np.cumsum(true_positives, dtype=np.float64)
    fp = np.cumsum(false_positives, dtype=np.float64)
    final_tp = int(tp[-1]) if tp.size else 0
    final_fp = int(fp[-1]) if fp.size else 0
    false_negative = positive_count - final_tp
    precision = final_tp / (final_tp + final_fp) if final_tp + final_fp else 0.0
    recall = final_tp / positive_count if positive_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    if positive_count and tp.size:
        cumulative_precision = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
        cumulative_recall = tp / positive_count
        recall_points = np.linspace(0.0, 1.0, 101)
        ap = float(np.mean([
            np.max(cumulative_precision[cumulative_recall >= point], initial=0.0)
            for point in recall_points
        ]))
    else:
        ap = 0.0

    return {
        "images": len(ground_truth),
        "ground_truth": positive_count,
        "detections": len(true_positives),
        "tp": final_tp,
        "fp": final_fp,
        "fn": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ap50": ap,
        "iou_threshold": iou_threshold,
    }


def evaluate_detector(
    detector: PedestrianDetector,
    records: list[DatasetRecord],
    *,
    threshold: float = -1.0,
    scale: float = 1.25,
    max_dimension: int = 800,
    iou_threshold: float = 0.5,
    max_images: int | None = None,
) -> dict[str, Any]:
    """Run the detector on a labeled split and calculate box detection metrics."""
    if max_images is not None and max_images < 1:
        raise ValueError("max_images must be greater than zero.")
    selected = records[:max_images] if max_images is not None else records
    predictions: list[tuple[str, Detection]] = []
    ground_truth: dict[str, list[Box]] = {}
    inference_seconds = 0.0
    for index, record in enumerate(selected, 1):
        image = read_image(record.image_path)
        start = time.perf_counter()
        detections = detector.detect(image, threshold=threshold, scale=scale, max_dimension=max_dimension)
        inference_seconds += time.perf_counter() - start
        predictions.extend((record.image_id, detection) for detection in detections)
        labels = detector.metadata.get("target_labels", detector.metadata.get("labels"))
        ground_truth[record.image_id] = parse_annotation(
            record.annotation_path,
            labels=frozenset(labels) if labels else None,
        )
        if index % 25 == 0 or index == len(selected):
            print(f"Evaluated {index}/{len(selected)} {record.image_path.parent.parent.name} images.")
    metrics = evaluate_predictions(predictions, ground_truth, iou_threshold=iou_threshold)
    metrics["threshold"] = threshold
    metrics["scale"] = scale
    metrics["max_dimension"] = max_dimension
    metrics["mean_inference_ms"] = 1000.0 * inference_seconds / len(selected) if selected else 0.0
    thresholds = (0.0, 0.5, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
    metrics["threshold_sweep"] = []
    for candidate_threshold in thresholds:
        operating_predictions = [
            (image_id, detection)
            for image_id, detection in predictions
            if detection.score >= candidate_threshold
        ]
        point = evaluate_predictions(operating_predictions, ground_truth, iou_threshold=iou_threshold)
        metrics["threshold_sweep"].append(
            {
                "threshold": candidate_threshold,
                "detections": point["detections"],
                "tp": point["tp"],
                "fp": point["fp"],
                "fn": point["fn"],
                "precision": point["precision"],
                "recall": point["recall"],
                "f1": point["f1"],
                "ap50": point["ap50"],
            }
        )
    return metrics
