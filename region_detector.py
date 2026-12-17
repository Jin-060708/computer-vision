"""Traditional region proposal + SVM + box regression pedestrian detector.

The detector accepts a complete image, proposes variable-size regions, scores
them with HOG/LBP/HSV features, regresses each accepted region to a tighter
box, and applies NMS. It is a classical machine-learning detector with the
same box-oriented interface users expect from YOLO.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import cv2
import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.svm import LinearSVC

from pedestrian_detector.data import Box, DatasetRecord, box_iou, load_split, parse_annotation, read_image
from pedestrian_detector.metrics import evaluate_predictions
from pedestrian_detector.model import Detection, FUSION_FEATURE_SIZE, extract_fusion_features


MODEL_VERSION = 1
DEFAULT_LABELS = frozenset({"person"})
VIDEO_SUFFIXES = frozenset({".avi", ".mkv", ".mov", ".mp4", ".m4v", ".webm"})


def region_proposals(image: np.ndarray, *, max_dimension: int = 800, max_proposals: int = 1500) -> list[tuple[int, int, int, int]]:
    """Generate variable-size candidates from a pyramid grid and edge regions."""
    if image is None or image.size == 0:
        return []
    height, width = image.shape[:2]
    factor = max(height, width) / max_dimension if max(height, width) > max_dimension else 1.0
    scan = cv2.resize(image, (max(64, round(width / factor)), max(128, round(height / factor))), interpolation=cv2.INTER_AREA) if factor > 1 else image
    scan_height, scan_width = scan.shape[:2]
    candidates: set[tuple[int, int, int, int]] = set()

    for box_height in (64, 88, 112, 144, 184, 240, 320):
        for aspect in (0.45, 0.6, 0.8, 1.0, 1.25):
            box_width = max(24, round(box_height * aspect))
            if box_width > scan_width or box_height > scan_height:
                continue
            stride_x = max(12, box_width // 4)
            stride_y = max(12, box_height // 4)
            for y in range(0, scan_height - box_height + 1, stride_y):
                for x in range(0, scan_width - box_width + 1, stride_x):
                    candidates.add((x, y, x + box_width, y + box_height))

    gray = cv2.cvtColor(scan, cv2.COLOR_BGR2GRAY) if scan.ndim == 3 else scan
    edges = cv2.Canny(gray, 60, 150)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w >= 20 and h >= 40:
            candidates.add((x, y, min(scan_width, x + w), min(scan_height, y + h)))

    # Keep a deterministic spatially distributed subset when the grid is dense.
    ordered = sorted(candidates, key=lambda box: (box[1], box[0], box[2] - box[0], box[3] - box[1]))
    if len(ordered) > max_proposals:
        indices = np.linspace(0, len(ordered) - 1, max_proposals, dtype=int)
        ordered = [ordered[index] for index in indices]
    return [
        (
            max(0, round(x * factor)),
            max(0, round(y * factor)),
            min(width, round(x2 * factor)),
            min(height, round(y2 * factor)),
        )
        for x, y, x2, y2 in ordered
    ]


def _crop(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray | None:
    x1, y1, x2, y2 = box
    crop = image[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
    return crop if crop.size else None


@dataclass
class RegionDetector:
    classifier: LinearSVC
    regressor: Ridge
    labels: frozenset[str] = DEFAULT_LABELS
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.classifier.coef_.shape != (1, FUSION_FEATURE_SIZE):
            raise ValueError(f"Expected a fused feature SVM with {FUSION_FEATURE_SIZE} inputs.")
        self.labels = frozenset(self.labels)
        self.metadata = self.metadata or {}

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": MODEL_VERSION, "classifier": self.classifier, "regressor": self.regressor, "labels": sorted(self.labels), "metadata": self.metadata}
        temporary: str | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as file:
                temporary = file.name
            joblib.dump(payload, temporary, compress=3)
            os.replace(temporary, destination)
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "RegionDetector":
        payload = joblib.load(path)
        if payload.get("version") != MODEL_VERSION:
            raise ValueError(f"Unsupported region-detector model: {path}")
        return cls(payload["classifier"], payload["regressor"], frozenset(payload.get("labels", DEFAULT_LABELS)), payload.get("metadata", {}))

    def detect(self, image: np.ndarray, *, threshold: float = 1.5, max_dimension: int = 800, nms_threshold: float = 0.35, max_detections: int = 20, max_proposals: int = 900) -> list[Detection]:
        proposals = region_proposals(image, max_dimension=max_dimension, max_proposals=max_proposals)
        features: list[np.ndarray] = []
        valid: list[tuple[int, int, int, int]] = []
        for proposal in proposals:
            crop = _crop(image, proposal)
            if crop is not None:
                valid.append(proposal)
                features.append(extract_fusion_features(crop))
        if not features:
            return []
        scores = self.classifier.decision_function(np.asarray(features, dtype=np.float32))
        selected = [index for index, score in enumerate(scores) if score >= threshold]
        if not selected:
            return []
        selected.sort(key=lambda index: float(scores[index]), reverse=True)
        selected = selected[:300]
        deltas = self.regressor.predict(np.asarray(features, dtype=np.float32)[selected])
        height, width = image.shape[:2]
        detections: list[Detection] = []
        for index, delta in zip(selected, deltas):
            x1, y1, x2, y2 = valid[index]
            box_width, box_height = x2 - x1, y2 - y1
            center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
            dx, dy, dw, dh = np.clip(delta, [-0.5, -0.5, -0.6, -0.6], [0.5, 0.5, 0.6, 0.6])
            new_width = max(24, round(box_width * np.exp(dw)))
            new_height = max(48, round(box_height * np.exp(dh)))
            center_x += dx * box_width
            center_y += dy * box_height
            rx1 = max(0, round(center_x - new_width / 2))
            ry1 = max(0, round(center_y - new_height / 2))
            rx2 = min(width, rx1 + new_width)
            ry2 = min(height, ry1 + new_height)
            if rx2 > rx1 and ry2 > ry1:
                detections.append(Detection(rx1, ry1, rx2 - rx1, ry2 - ry1, float(scores[index])))
        return _nms(detections, nms_threshold)[:max_detections]


def _nms(detections: list[Detection], threshold: float) -> list[Detection]:
    kept: list[Detection] = []
    for detection in sorted(detections, key=lambda item: item.score, reverse=True):
        if all(box_iou(detection.xyxy, previous.xyxy) <= threshold for previous in kept):
            kept.append(detection)
    return kept


def train_region_detector(records: list[DatasetRecord], *, labels: frozenset[str] = DEFAULT_LABELS, negatives_per_image: int = 80, seed: int = 42) -> RegionDetector:
    rng = np.random.default_rng(seed)
    positive_features: list[np.ndarray] = []
    negative_features: list[np.ndarray] = []
    regression_features: list[np.ndarray] = []
    regression_targets: list[tuple[float, float, float, float]] = []
    for count, record in enumerate(records, 1):
        image = read_image(record.image_path)
        truth = parse_annotation(record.annotation_path, labels=labels)
        proposals = region_proposals(image, max_dimension=640, max_proposals=900)
        proposal_pairs = [(proposal, max((box_iou(proposal, box) for box in truth), default=0.0)) for proposal in proposals]
        positives = [item for item in proposal_pairs if item[1] >= 0.45]
        negatives = [item for item in proposal_pairs if item[1] <= 0.10]
        if len(negatives) > negatives_per_image:
            negatives = [negatives[index] for index in rng.choice(len(negatives), negatives_per_image, replace=False)]
        for proposal, overlap in positives:
            crop = _crop(image, proposal)
            if crop is None:
                continue
            positive_features.append(extract_fusion_features(crop))
            x1, y1, x2, y2 = proposal
            truth_box = max(truth, key=lambda box: box_iou(proposal, box))
            w, h = x2 - x1, y2 - y1
            regression_features.append(extract_fusion_features(crop))
            proposal_center_x, proposal_center_y = (x1 + x2) / 2, (y1 + y2) / 2
            truth_center_x, truth_center_y = (truth_box.x1 + truth_box.x2) / 2, (truth_box.y1 + truth_box.y2) / 2
            regression_targets.append(((truth_center_x - proposal_center_x) / w, (truth_center_y - proposal_center_y) / h, np.log(truth_box.width / w), np.log(truth_box.height / h)))
        for proposal, overlap in negatives:
            crop = _crop(image, proposal)
            if crop is not None:
                negative_features.append(extract_fusion_features(crop))
        if count % 50 == 0 or count == len(records):
            print(f"Region proposals {count}/{len(records)} images: {len(positive_features)} positives, {len(negative_features)} negatives.")
    if len(positive_features) < 2 or len(negative_features) < 2:
        raise ValueError("Region proposal training did not produce enough positive and negative examples.")
    features = np.vstack((positive_features, negative_features))
    target = np.concatenate((np.ones(len(positive_features)), np.zeros(len(negative_features))))
    classifier = LinearSVC(C=0.03, class_weight="balanced", dual="auto", max_iter=10000, random_state=seed).fit(features, target)
    regressor = Ridge(alpha=5.0).fit(np.asarray(regression_features, dtype=np.float32), np.asarray(regression_targets, dtype=np.float32))
    metadata = {"method": "region proposals + HOG/LBP/HSV SVM + box regression", "images": len(records), "positives": len(positive_features), "negatives": len(negative_features), "labels": sorted(labels), "proposals": "grid pyramid + Canny edge regions"}
    return RegionDetector(classifier, regressor, labels, metadata)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Traditional region-based pedestrian detector.")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--dataset", type=Path, default=Path("archive"))
    train.add_argument("--output", type=Path, default=Path("models/region_hog_lbp.joblib"))
    train.add_argument("--max-images", type=int, default=0)
    detect = sub.add_parser("detect")
    detect.add_argument("--model", type=Path, default=Path("models/region_hog_lbp.joblib"))
    detect.add_argument("--input", type=Path, required=True, help="Input image or video.")
    detect.add_argument("--output", type=Path, help="Output image/video; defaults to outputs/<input>_region.<ext>.")
    detect.add_argument("--threshold", type=float, default=1.5, help="SVM score threshold; lower it to favor recall.")
    detect.add_argument("--max-detections", type=int, default=20)
    detect.add_argument("--max-frames", type=int, default=0, help="Stop after N video frames (0 reads to the end).")
    detect.add_argument("--show", action="store_true", help="Display a preview; press q to stop a video.")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--model", type=Path, default=Path("models/region_hog_lbp_person.joblib"))
    evaluate.add_argument("--dataset", type=Path, default=Path("archive"))
    evaluate.add_argument("--split", choices=("val", "test"), default="val")
    evaluate.add_argument("--threshold", type=float, default=0.0)
    evaluate.add_argument("--max-images", type=int, default=0)
    evaluate.add_argument("--max-detections", type=int, default=100)
    evaluate.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "train":
        records = load_split(args.dataset, "train")
        model = train_region_detector(records[:args.max_images] if args.max_images else records)
        model.save(args.output)
        print(f"Saved {args.output.resolve()}")
        return 0
    model = RegionDetector.load(args.model)
    if args.command == "evaluate":
        records = load_split(args.dataset, args.split)
        if args.max_images:
            records = records[:args.max_images]
        predictions: list[tuple[str, Detection]] = []
        ground_truth: dict[str, list[Box]] = {}
        covered = {0.3: 0, 0.5: 0, 0.7: 0}
        truth_total = 0
        for index, record in enumerate(records, 1):
            image = read_image(record.image_path)
            truth_boxes = parse_annotation(record.annotation_path, labels=model.labels)
            proposals = region_proposals(image, max_dimension=640, max_proposals=900)
            for truth in truth_boxes:
                truth_total += 1
                best_overlap = max((box_iou(proposal, truth) for proposal in proposals), default=0.0)
                for overlap in covered:
                    covered[overlap] += int(best_overlap >= overlap)
            predictions.extend((record.image_id, detection) for detection in model.detect(image, threshold=-5.0, max_detections=args.max_detections))
            ground_truth[record.image_id] = truth_boxes
            if index % 10 == 0 or index == len(records):
                print(f"Evaluated {index}/{len(records)} {args.split} images.", flush=True)
        ranked_report = evaluate_predictions(predictions, ground_truth)
        report = evaluate_predictions(
            [(image_id, detection) for image_id, detection in predictions if detection.score >= args.threshold],
            ground_truth,
        )
        report["threshold_sweep"] = []
        for threshold in (-1.0, 0.0, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25):
            point = evaluate_predictions(
                [(image_id, detection) for image_id, detection in predictions if detection.score >= threshold],
                ground_truth,
            )
            point["ap50"] = ranked_report["ap50"]
            report["threshold_sweep"].append({key: point[key] for key in ("detections", "tp", "fp", "fn", "precision", "recall", "f1", "ap50")} | {"threshold": threshold})
        report["ap50"] = ranked_report["ap50"]
        report.update(
            {
                "split": args.split,
                "threshold": args.threshold,
                "max_images": len(records),
                "max_detections_per_image": args.max_detections,
                "ap_score_pool_detections": ranked_report["detections"],
                "proposal_recall": {str(key): value / truth_total if truth_total else 0.0 for key, value in covered.items()},
                "model": model.metadata,
            }
        )
        rendered = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0
    if args.max_frames < 0:
        parser.error("--max-frames must be zero or greater.")
    output = args.output or Path("outputs") / f"{args.input.stem}_region{args.input.suffix or '.jpg'}"
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.input.suffix.lower() in VIDEO_SUFFIXES:
        if args.input.resolve() == output.resolve():
            parser.error("The output video must not replace the input video.")
        capture = cv2.VideoCapture(str(args.input))
        if not capture.isOpened():
            parser.error(f"Cannot open video: {args.input}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps < 1 or fps > 240:
            fps = 25.0
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            capture.release()
            parser.error(f"Cannot write video: {output}")
        frame_index = 0
        try:
            while args.max_frames == 0 or frame_index < args.max_frames:
                ok, frame = capture.read()
                if not ok:
                    break
                detections = model.detect(frame, threshold=args.threshold, max_detections=args.max_detections)
                _draw_detections(frame, detections)
                writer.write(frame)
                frame_index += 1
                if args.show:
                    cv2.imshow("Traditional region pedestrian detector", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                if frame_index % 25 == 0:
                    print(f"Processed {frame_index} frames.", flush=True)
        finally:
            capture.release()
            writer.release()
            if args.show:
                cv2.destroyAllWindows()
        print(f"Processed {frame_index} frames; video saved to {output.resolve()}")
    else:
        image = read_image(args.input)
        detections = model.detect(image, threshold=args.threshold, max_detections=args.max_detections)
        _draw_detections(image, detections)
        encoded_ok, encoded = cv2.imencode(output.suffix or ".jpg", image)
        if not encoded_ok:
            parser.error(f"Cannot encode image output: {output}")
        output.write_bytes(encoded.tobytes())
        print(f"Detected {len(detections)} pedestrians; saved {output.resolve()}")
        if args.show:
            try:
                cv2.imshow("Traditional region pedestrian detector", image)
                cv2.waitKey(0)
            finally:
                cv2.destroyAllWindows()
    return 0


def _draw_detections(image: np.ndarray, detections: list[Detection]) -> None:
    for detection in detections:
        cv2.rectangle(image, detection.xyxy[:2], detection.xyxy[2:], (0, 220, 80), 2)
        cv2.putText(image, f"person {detection.score:.2f}", (detection.x, max(16, detection.y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 80), 1, cv2.LINE_AA)


if __name__ == "__main__":
    raise SystemExit(main())
