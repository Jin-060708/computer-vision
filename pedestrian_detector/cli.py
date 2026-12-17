"""Command line entry points for training and using the detector."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time
from typing import Any
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from . import __version__
from .data import PERSON_LABELS, DatasetRecord, load_split, parse_annotation, read_image
from .metrics import evaluate_detector
from .model import Detection, PedestrianDetector, train_detector


DEFAULT_MODEL = Path("models/pedestrian_hog_svm.joblib")
VIDEO_SUFFIXES = frozenset({".avi", ".mkv", ".mov", ".mp4", ".m4v", ".webm"})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pedestrian-detector",
        description="Traditional HOG + linear SVM pedestrian detector.",
    )
    parser.add_argument("--version", action="version", version=f"pedestrian-detector {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    info = commands.add_parser("dataset-info", help="Inspect image counts and VOC pedestrian annotations.")
    info.add_argument("--dataset", type=Path, default=Path("archive"), help="Dataset root (default: archive).")

    train = commands.add_parser("train", help="Train a HOG + linear SVM model.")
    train.add_argument("--dataset", type=Path, default=Path("archive"), help="Dataset root (default: archive).")
    train.add_argument("--output", type=Path, default=DEFAULT_MODEL, help=f"Model output (default: {DEFAULT_MODEL}).")
    train.add_argument("--max-train-images", type=int, default=0, help="Limit training images (0 uses the full split).")
    train.add_argument("--negatives-per-image", type=int, default=3, help="Random background windows per image.")
    train.add_argument("--hard-negative-rounds", type=int, default=1, help="Extra mining passes (0 disables mining).")
    train.add_argument("--hard-negative-images", type=int, default=120, help="Training images sampled per mining pass.")
    train.add_argument("--hard-negatives-per-image", type=int, default=5, help="Maximum mined background windows per image.")
    train.add_argument("--seed", type=int, default=42, help="Reproducible sampling seed.")
    train.add_argument("--c", type=float, default=0.01, help="Linear SVM regularization strength.")
    train.add_argument("--verifier-c", type=float, default=0.01, help="Linear SVM regularization for the HOG + LBP verifier.")
    train.add_argument(
        "--target-labels",
        nargs="+",
        choices=("person", "person-like"),
        default=["person"],
        help="Positive XML labels; all other human-like labels become hard negatives (default: person).",
    )

    detect = commands.add_parser("detect", help="Detect pedestrians in an image, video, or camera feed.")
    detect.add_argument("--model", type=Path, default=DEFAULT_MODEL, help=f"Trained model (default: {DEFAULT_MODEL}).")
    source = detect.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Image or video file to process.")
    source.add_argument("--camera", type=int, help="Camera device index (usually 0).")
    detect.add_argument("--output", type=Path, help="Annotated output path; sensible defaults are chosen when omitted.")
    detect.add_argument("--threshold", type=float, default=1.25, help="Minimum HOG + SVM decision score (default: 1.25; lower it to favor recall).")
    detect.add_argument("--scale", type=float, default=1.1, help="Image pyramid scale (values closer to 1 find more sizes).")
    detect.add_argument("--max-dimension", type=int, default=960, help="Resize larger images/frames so their longest edge is at most N pixels.")
    detect.add_argument("--nms-iou", type=float, default=0.5, help="Overlap threshold for duplicate box suppression.")
    detect.add_argument("--show", action="store_true", help="Display a live preview; press q to close it.")
    detect.add_argument("--max-frames", type=int, default=0, help="Stop video after N frames (0 reads to the end).")

    evaluate = commands.add_parser("evaluate", help="Evaluate localization and classification on a labeled split.")
    evaluate.add_argument("--model", type=Path, default=DEFAULT_MODEL, help=f"Trained model (default: {DEFAULT_MODEL}).")
    evaluate.add_argument("--dataset", type=Path, default=Path("archive"), help="Dataset root (default: archive).")
    evaluate.add_argument("--split", choices=("val", "test"), default="val", help="Evaluation split (default: val).")
    evaluate.add_argument("--threshold", type=float, default=-1.0, help="Score threshold; default -1 keeps more boxes for AP calculation.")
    evaluate.add_argument("--scale", type=float, default=1.25, help="Image pyramid scale used during evaluation (default: 1.25).")
    evaluate.add_argument("--max-dimension", type=int, default=800, help="Resize large evaluation images to this longest edge (default: 800).")
    evaluate.add_argument("--iou-threshold", type=float, default=0.5, help="IoU required for a correct detection.")
    evaluate.add_argument("--max-images", type=int, default=0, help="Limit images (0 evaluates the full split).")
    return parser


def dataset_summary(dataset_root: str | Path) -> dict[str, Any]:
    """Count split files, annotations, categories, and bounding boxes."""
    summary: dict[str, Any] = {"dataset": str(dataset_root), "splits": {}}
    for split in ("train", "val", "test"):
        records = load_split(dataset_root, split)
        labels: Counter[str] = Counter()
        objects = 0
        for record in records:
            try:
                boxes = parse_annotation(record.annotation_path)
                objects += len(boxes)
                if boxes:
                    xml_root = ET.parse(record.annotation_path).getroot()
                    labels.update(
                        (obj.findtext("name") or "").strip().lower()
                        for obj in xml_root.findall("object")
                        if (obj.findtext("name") or "").strip().lower() in PERSON_LABELS
                    )
            except ValueError as exc:
                raise ValueError(f"Invalid {split} annotation: {record.annotation_path}: {exc}") from exc
        summary["splits"][split] = {"images": len(records), "pedestrian_boxes": objects, "labels": dict(sorted(labels.items()))}
    return summary


def draw_detections(image: np.ndarray, detections: list[Detection], *, fps: float | None = None) -> np.ndarray:
    """Draw labeled detection boxes on a copy of the input frame."""
    canvas = image.copy()
    for detection in detections:
        x1, y1, x2, y2 = detection.xyxy
        color = (57, 220, 155)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        label = f"person {detection.score:.2f}"
        baseline = max(y1 - 7, 16)
        cv2.putText(canvas, label, (x1, baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
    header = f"Pedestrians: {len(detections)}"
    if fps is not None and math.isfinite(fps):
        header += f"  |  {fps:.1f} FPS"
    cv2.rectangle(canvas, (8, 8), (min(canvas.shape[1] - 1, 255), 38), (24, 27, 32), -1)
    cv2.putText(canvas, header, (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (245, 247, 249), 1, cv2.LINE_AA)
    return canvas


def _default_output(input_path: Path | None, camera: int | None) -> Path:
    output_root = Path("outputs")
    if camera is not None:
        return output_root / f"camera_{camera}_detected.mp4"
    assert input_path is not None
    suffix = input_path.suffix.lower()
    if suffix in VIDEO_SUFFIXES:
        return output_root / f"{input_path.stem}_detected.mp4"
    return output_root / f"{input_path.stem}_detected{suffix or '.jpg'}"


def _write_image(path: Path, image: np.ndarray) -> None:
    extension = path.suffix or ".jpg"
    success, encoded = cv2.imencode(extension, image)
    if not success:
        raise ValueError(f"Cannot encode annotated image as {extension!r}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def _process_image(args: argparse.Namespace, detector: PedestrianDetector, output_path: Path) -> None:
    assert args.input is not None
    image = read_image(args.input)
    detections = detector.detect(image, threshold=args.threshold, scale=args.scale, max_dimension=args.max_dimension, nms_threshold=args.nms_iou)
    annotated = draw_detections(image, detections)
    _write_image(output_path, annotated)
    print(f"Detected {len(detections)} pedestrians in {args.input}.")
    print(f"Annotated image saved to {output_path.resolve()}")
    if args.show:
        try:
            cv2.imshow("HOG + SVM pedestrian detection", annotated)
            cv2.waitKey(0)
        finally:
            cv2.destroyAllWindows()


def _process_video(args: argparse.Namespace, detector: PedestrianDetector, output_path: Path) -> None:
    source: int | str = args.camera if args.camera is not None else str(args.input.resolve())
    if args.input is not None and args.input.resolve() == output_path.resolve():
        raise ValueError("Video output must not replace the input video.")
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Cannot open video source: {source}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps < 1 or fps > 240:
        fps = 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width < 1 or height < 1:
        capture.release()
        raise ValueError("Video source did not report a valid frame size.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    codec = cv2.VideoWriter_fourcc(*("MJPG" if output_path.suffix.lower() == ".avi" else "mp4v"))
    writer = cv2.VideoWriter(str(output_path), codec, fps, (width, height))
    if not writer.isOpened():
        capture.release()
        writer.release()
        raise ValueError(f"Cannot create video output {output_path}; try an .avi filename or install an MP4V-capable OpenCV codec.")

    frame_count = 0
    detection_count = 0
    last_report = time.perf_counter()
    measured_fps = fps
    try:
        while args.max_frames == 0 or frame_count < args.max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            frame_start = time.perf_counter()
            detections = detector.detect(frame, threshold=args.threshold, scale=args.scale, max_dimension=args.max_dimension, nms_threshold=args.nms_iou)
            frame_count += 1
            detection_count += len(detections)
            now = time.perf_counter()
            elapsed = now - frame_start
            measured_fps = 1.0 / elapsed if elapsed > 0 else fps
            annotated = draw_detections(frame, detections, fps=measured_fps)
            writer.write(annotated)
            if args.show:
                cv2.imshow("HOG + SVM pedestrian detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if frame_count % 100 == 0 or now - last_report >= 10:
                print(f"Processed {frame_count} frames; detector speed {measured_fps:.1f} FPS.")
                last_report = now
    finally:
        capture.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()
    if frame_count == 0:
        raise ValueError("The video source did not contain any readable frames.")
    mean_detections = detection_count / frame_count
    print(f"Processed {frame_count} frames ({measured_fps:.1f} detector FPS, {mean_detections:.2f} detections/frame).")
    print(f"Annotated video saved to {output_path.resolve()}")


def _print_report(report: dict[str, Any]) -> None:
    print(json.dumps(report, ensure_ascii=False, indent=2))


def run(args: argparse.Namespace) -> int:
    if args.command == "dataset-info":
        _print_report(dataset_summary(args.dataset))
        return 0
    if args.command == "train":
        if args.max_train_images < 0:
            raise ValueError("--max-train-images must be zero or greater.")
        records = load_split(args.dataset, "train")
        if args.max_train_images:
            records = records[: args.max_train_images]
        detector = train_detector(
            records,
            negatives_per_image=args.negatives_per_image,
            hard_negative_rounds=args.hard_negative_rounds,
            hard_negative_images=args.hard_negative_images,
            hard_negatives_per_image=args.hard_negatives_per_image,
            seed=args.seed,
            c=args.c,
            verifier_c=args.verifier_c,
            target_labels=frozenset(args.target_labels),
        )
        detector.save(args.output)
        print(f"Model saved to {args.output.resolve()}")
        _print_report(detector.metadata)
        print("Run `python -m pedestrian_detector evaluate --model " + str(args.output) + "` to measure validation performance.")
        return 0
    if args.command == "detect":
        if args.max_frames < 0:
            raise ValueError("--max-frames must be zero or greater.")
        detector = PedestrianDetector.load(args.model)
        output_path = args.output or _default_output(args.input, args.camera)
        if args.input is not None and args.input.suffix.lower() in VIDEO_SUFFIXES:
            _process_video(args, detector, output_path)
        elif args.camera is not None or args.input is not None and args.input.suffix.lower() not in VIDEO_SUFFIXES:
            _process_image(args, detector, output_path) if args.camera is None else _process_video(args, detector, output_path)
        return 0
    if args.command == "evaluate":
        if args.max_images < 0:
            raise ValueError("--max-images must be zero or greater.")
        detector = PedestrianDetector.load(args.model)
        records = load_split(args.dataset, args.split)
        report = evaluate_detector(
            detector,
            records,
            threshold=args.threshold,
            scale=args.scale,
            max_dimension=args.max_dimension,
            iou_threshold=args.iou_threshold,
            max_images=args.max_images or None,
        )
        _print_report(report)
        return 0
    raise ValueError(f"Unknown command: {args.command}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (FileNotFoundError, ValueError, OSError, cv2.error) as exc:
        parser.exit(2, f"Error: {exc}\n")
    return 2
