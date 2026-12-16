import argparse
import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np

from detection import (
    detect_image,
    intersection_over_union,
    load_hog_detector,
    read_person_boxes,
)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def find_image(annotation, image_dir):
    for extension in IMAGE_EXTENSIONS:
        path = image_dir / f"{annotation.stem}{extension}"
        if path.is_file():
            return path
    return None


def extract_window_feature(hog, crop):
    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if crop.shape != (128, 64):
        crop = cv2.resize(crop, (64, 128), interpolation=cv2.INTER_AREA)
    feature = hog.compute(crop, winStride=(8, 8), padding=(0, 0))
    return feature.reshape(-1).astype(np.float32)


def clip_box(box, width, height):
    x, y, w, h = [int(round(value)) for value in box]
    x1 = max(0, min(width - 1, x))
    y1 = max(0, min(height - 1, y))
    x2 = max(x1 + 1, min(width, x + w))
    y2 = max(y1 + 1, min(height, y + h))
    return x1, y1, x2, y2


def main():
    parser = argparse.ArgumentParser(description="用当前线性 HOG 检测器在训练图上挖掘难负样本")
    parser.add_argument("--split", default="Train", choices=("Train", "Val", "Test"))
    parser.add_argument("--model", type=Path, default=Path("models/pedestrian_svm_optimized.joblib"))
    parser.add_argument("--dataset", type=Path, default=Path("archive"))
    parser.add_argument("--output", type=Path, default=Path("data/features/train_hard_negatives.npz"))
    parser.add_argument("--threshold", type=float, default=0.3, help="提案窗口的线性 SVM 分数阈值")
    parser.add_argument("--group-threshold", type=int, default=0)
    parser.add_argument("--nms", type=float, default=0.45)
    parser.add_argument("--exclude-iou", type=float, default=0.5, help="与真实 person 框 IoU 达到该值的候选不当作负样本")
    parser.add_argument("--max-per-image", type=int, default=3)
    parser.add_argument("--max-side", type=int, default=1000)
    parser.add_argument("--scale", type=float, default=1.05)
    parser.add_argument("--stride", type=int, default=8)
    args = parser.parse_args()

    model_info = joblib.load(args.model)
    hog = load_hog_detector(model_info)
    image_dir = args.dataset / args.split / "JPEGImages"
    annotation_dir = args.dataset / args.split / "Annotations"

    features = []
    scores = []
    images = []
    boxes = []
    overlaps = []
    selected_per_image = []
    started = time.perf_counter()

    for index, annotation in enumerate(sorted(annotation_dir.glob("*.xml")), start=1):
        image_path = find_image(annotation, image_dir)
        if image_path is None:
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        truth = read_person_boxes(annotation, image.shape)
        detections = detect_image(
            image,
            hog,
            args.threshold,
            args.scale,
            args.stride,
            args.nms,
            args.max_side,
            group_threshold=args.group_threshold,
        )
        candidates = []
        for detection in detections:
            max_iou = max(
                (intersection_over_union(detection["box"], box) for box in truth),
                default=0.0,
            )
            if max_iou >= args.exclude_iou:
                continue
            candidates.append((detection, max_iou))
        candidates.sort(key=lambda item: item[0]["score"], reverse=True)
        candidates = candidates[: args.max_per_image]

        height, width = image.shape[:2]
        for detection, max_iou in candidates:
            x1, y1, x2, y2 = clip_box(detection["box"], width, height)
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            features.append(extract_window_feature(hog, crop))
            scores.append(float(detection["score"]))
            images.append(image_path.name)
            boxes.append([int(value) for value in detection["box"]])
            overlaps.append(float(max_iou))
        selected_per_image.append(len(candidates))
        if index % 50 == 0:
            print(f"processed {index} images, mined {len(features)} negative windows", flush=True)

    if features:
        X = np.stack(features).astype(np.float32)
    else:
        X = np.empty((0, 3780), dtype=np.float32)
    y = -np.ones(len(X), dtype=np.int32)
    groups = np.asarray(["hard-negative"] * len(X), dtype=str)
    paths = np.asarray(images, dtype=str)
    metadata = {
        "proposal_model": str(args.model),
        "proposal_threshold": args.threshold,
        "group_threshold": args.group_threshold,
        "nms": args.nms,
        "exclude_iou": args.exclude_iou,
        "max_per_image": args.max_per_image,
        "max_side": args.max_side,
        "scale": args.scale,
        "stride": args.stride,
        "images_with_candidates": int(sum(1 for count in selected_per_image if count > 0)),
        "windows": int(len(X)),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        X=X,
        y=y,
        groups=groups,
        paths=paths,
        images=np.asarray(images, dtype=str),
        boxes=np.asarray(boxes, dtype=np.int32),
        scores=np.asarray(scores, dtype=np.float32),
        overlaps=np.asarray(overlaps, dtype=np.float32),
        metadata=json.dumps(metadata, ensure_ascii=False),
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
