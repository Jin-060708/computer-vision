"""HOG feature extraction, linear SVM training, and multiscale inference."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from typing import Any

import cv2
import joblib
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.linear_model import Ridge

from .data import Box, DatasetRecord, PERSON_LABELS, box_iou, parse_annotation, read_image


WINDOW = (64, 128)  # width, height
BLOCK = (16, 16)
BLOCK_STRIDE = (8, 8)
CELL = (8, 8)
HOG_BINS = 9
FEATURE_SIZE = 3780
LBP_BINS = 59
LBP_GRID = (4, 2)
LBP_FEATURE_SIZE = LBP_BINS * LBP_GRID[0] * LBP_GRID[1]
COLOR_BINS = (12, 4, 4)
COLOR_GRID = (4, 2)
COLOR_FEATURE_SIZE = int(np.prod(COLOR_BINS)) * COLOR_GRID[0] * COLOR_GRID[1]
FUSION_FEATURE_SIZE = FEATURE_SIZE + LBP_FEATURE_SIZE + COLOR_FEATURE_SIZE
LBP_WEIGHT = 4.0
COLOR_WEIGHT = 1.5
MODEL_VERSION = 3


@dataclass(frozen=True)
class Detection:
    x: int
    y: int
    width: int
    height: int
    score: float

    @property
    def xyxy(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.x + self.width, self.y + self.height)


def make_hog() -> cv2.HOGDescriptor:
    return cv2.HOGDescriptor(
        WINDOW,
        BLOCK,
        BLOCK_STRIDE,
        CELL,
        HOG_BINS,
        1,
        -1.0,
        cv2.HOGDescriptor_L2Hys,
        0.2,
        True,
        64,
        False,
    )


_FEATURE_EXTRACTOR = make_hog()


def _uniform_lbp_lookup() -> np.ndarray:
    lookup = np.full(256, LBP_BINS - 1, dtype=np.uint8)
    uniform_index = 0
    for pattern in range(256):
        bits = [(pattern >> index) & 1 for index in range(8)]
        transitions = sum(bits[index] != bits[(index + 1) % 8] for index in range(8))
        if transitions <= 2:
            lookup[pattern] = uniform_index
            uniform_index += 1
    if uniform_index != LBP_BINS - 1:
        raise RuntimeError(f"Expected 58 uniform LBP patterns, found {uniform_index}.")
    return lookup


_LBP_LOOKUP = _uniform_lbp_lookup()


def extract_features(image: np.ndarray) -> np.ndarray:
    """Extract the standard 3,780-value HOG descriptor for one detection window."""
    if image is None or image.size == 0:
        raise ValueError("Cannot extract HOG features from an empty image.")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("HOG feature input must be a grayscale or BGR image.")
    resized = cv2.resize(gray, WINDOW, interpolation=cv2.INTER_LINEAR)
    features = _FEATURE_EXTRACTOR.compute(resized, (8, 8), (0, 0))
    if features is None or features.size != FEATURE_SIZE:
        raise RuntimeError(f"HOG produced {0 if features is None else features.size} features; expected {FEATURE_SIZE}.")
    return features.reshape(-1).astype(np.float32, copy=False)


def extract_lbp_features(image: np.ndarray) -> np.ndarray:
    """Extract an 8-neighbor uniform LBP histogram in an 8-cell spatial grid."""
    if image is None or image.size == 0:
        raise ValueError("Cannot extract LBP features from an empty image.")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("LBP feature input must be a grayscale or BGR image.")
    gray = cv2.resize(gray, WINDOW, interpolation=cv2.INTER_LINEAR)
    height, width = gray.shape
    y_grid, x_grid = np.indices((height, width), dtype=np.float32)
    codes = np.zeros((height, width), dtype=np.uint8)
    neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))
    for bit, (dy, dx) in enumerate(neighbors):
        shifted = cv2.remap(
            gray,
            x_grid + dx,
            y_grid + dy,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        codes |= (shifted >= gray).astype(np.uint8) << bit
    quantized = _LBP_LOOKUP[codes]
    result: list[np.ndarray] = []
    for y_cell in np.array_split(np.arange(height), LBP_GRID[0]):
        for x_cell in np.array_split(np.arange(width), LBP_GRID[1]):
            cell = quantized[np.ix_(y_cell, x_cell)]
            histogram = np.bincount(cell.ravel(), minlength=LBP_BINS).astype(np.float32)
            histogram /= max(float(histogram.sum()), 1.0)
            result.append(histogram)
    return np.concatenate(result)


def extract_fusion_features(image: np.ndarray) -> np.ndarray:
    """Fuse HOG shape, uniform-LBP texture, and spatial HSV color features."""
    hog_features = extract_features(image)
    lbp_features = extract_lbp_features(image) * LBP_WEIGHT
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3:
        bgr = image
    else:
        raise ValueError("Color feature input must be a grayscale or BGR image.")
    hsv = cv2.cvtColor(cv2.resize(bgr, WINDOW, interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2HSV)
    color_features: list[np.ndarray] = []
    for y_cell in np.array_split(np.arange(hsv.shape[0]), COLOR_GRID[0]):
        for x_cell in np.array_split(np.arange(hsv.shape[1]), COLOR_GRID[1]):
            cell = hsv[np.ix_(y_cell, x_cell)]
            histogram = cv2.calcHist([cell], [0, 1, 2], None, COLOR_BINS, [0, 180, 0, 256, 0, 256])
            histogram = histogram.reshape(-1).astype(np.float32)
            histogram /= max(float(histogram.sum()), 1.0)
            color_features.append(histogram * COLOR_WEIGHT)
    return np.concatenate((hog_features, lbp_features, *color_features)).astype(np.float32, copy=False)


def sample_negative_windows(
    image: np.ndarray,
    ignored_boxes: list[Box],
    rng: np.random.Generator,
    count: int,
    *,
    attempts_per_window: int = 30,
) -> list[np.ndarray]:
    """Sample background crops whose overlap with any person is below 5%."""
    image_height, image_width = image.shape[:2]
    if image_height < 48 or image_width < 24 or count <= 0:
        return []
    result: list[np.ndarray] = []
    for _ in range(count):
        for _attempt in range(attempts_per_window):
            window_height = int(rng.integers(max(48, image_height // 4), image_height + 1))
            window_width = max(24, int(round(window_height * 0.5)))
            if window_width > image_width:
                window_width = image_width
                window_height = min(image_height, max(48, window_width * 2))
            if window_height > image_height:
                window_height = image_height
                window_width = min(image_width, max(24, int(round(window_height * 0.5))))
            if window_width < 24 or window_height < 48:
                continue
            x = int(rng.integers(0, image_width - window_width + 1))
            y = int(rng.integers(0, image_height - window_height + 1))
            candidate = (x, y, x + window_width, y + window_height)
            if any(box_iou(candidate, box) > 0.05 for box in ignored_boxes):
                continue
            crop = image[y : y + window_height, x : x + window_width]
            result.append(cv2.resize(crop, WINDOW, interpolation=cv2.INTER_LINEAR))
            break
    return result


class PedestrianDetector:
    """A trained HOG + linear SVM pedestrian detector."""

    def __init__(
        self,
        classifier: LinearSVC,
        *,
        verifier: LinearSVC | None = None,
        box_regressor: Ridge | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        if classifier.coef_.shape != (1, FEATURE_SIZE):
            raise ValueError(f"Proposal classifier must have one SVM vector of size {FEATURE_SIZE}.")
        if verifier is not None and verifier.coef_.shape != (1, FUSION_FEATURE_SIZE):
            raise ValueError(f"HOG + LBP verifier must have one SVM vector of size {FUSION_FEATURE_SIZE}.")
        self.classifier = classifier
        self.verifier = verifier
        self.box_regressor = box_regressor
        self.metadata = metadata or {}
        self.hog = make_hog()
        detector = np.concatenate((classifier.coef_.reshape(-1), classifier.intercept_.reshape(-1))).astype(np.float32)
        self.hog.setSVMDetector(detector)

    @classmethod
    def load(cls, path: str | Path) -> "PedestrianDetector":
        model_path = Path(path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Trained model not found: {model_path}. Train one first with the 'train' command.")
        try:
            saved = joblib.load(model_path)
        except Exception as exc:
            raise ValueError(f"Cannot load model {model_path}: {exc}") from exc
        if not isinstance(saved, dict) or saved.get("model_version") not in {1, 2, MODEL_VERSION}:
            raise ValueError(f"Unsupported or invalid model file: {model_path}")
        verifier = saved.get("verifier") if saved.get("model_version") == MODEL_VERSION else None
        return cls(
            saved["classifier"],
            verifier=verifier,
            box_regressor=saved.get("box_regressor"),
            metadata=saved.get("metadata", {}),
        )

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        saved = {
            "model_version": MODEL_VERSION,
            "classifier": self.classifier,
            "verifier": self.verifier,
            "box_regressor": self.box_regressor,
            "metadata": self.metadata,
        }
        tmp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as tmp:
                tmp_name = tmp.name
            joblib.dump(saved, tmp_name, compress=3)
            os.replace(tmp_name, destination)
        finally:
            if tmp_name is not None and os.path.exists(tmp_name):
                os.unlink(tmp_name)
        return destination

    def detect(
        self,
        image: np.ndarray,
        *,
        threshold: float = 0.0,
        scale: float = 1.1,
        max_dimension: int = 960,
        minimum_size: tuple[int, int] = (32, 64),
        nms_threshold: float = 0.50,
    ) -> list[Detection]:
        """Run OpenCV's multiscale HOG scanner and suppress duplicate boxes."""
        if image is None or image.size == 0:
            raise ValueError("Cannot detect pedestrians in an empty image.")
        if scale <= 1.0:
            raise ValueError("Pyramid scale must be greater than 1.")
        if image.ndim == 2:
            gray = image
        elif image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError("Detection input must be a grayscale or BGR image.")
        if max_dimension < max(WINDOW):
            raise ValueError(f"Maximum image dimension must be at least {max(WINDOW)} pixels.")
        image_height, image_width = image.shape[:2]
        image_scale = max(image_height, image_width) / max_dimension
        if image_scale > 1.0:
            scan_width = max(WINDOW[0], int(round(image_width / image_scale)))
            scan_height = max(WINDOW[1], int(round(image_height / image_scale)))
            base_image = cv2.resize(gray, (scan_width, scan_height), interpolation=cv2.INTER_AREA)
        else:
            base_image = gray
        if base_image.shape[0] < minimum_size[1] or base_image.shape[1] < minimum_size[0]:
            return []
        scan_threshold = -1.0 if self.verifier is not None else min(float(threshold), 0.0)
        aspect_factors = (0.75, 1.0, 1.3) if self.verifier is not None else (1.0,)
        proposals: list[tuple[np.ndarray, tuple[int, int, int, int], float]] = []
        for aspect_factor in aspect_factors:
            scan_width = max(WINDOW[0], int(round(base_image.shape[1] * aspect_factor)))
            scan_image = cv2.resize(
                base_image,
                (scan_width, base_image.shape[0]),
                interpolation=cv2.INTER_LINEAR if aspect_factor > 1 else cv2.INTER_AREA,
            ) if scan_width != base_image.shape[1] else base_image
            boxes, weights = self.hog.detectMultiScale(
                scan_image,
                hitThreshold=scan_threshold,
                winStride=BLOCK_STRIDE,
                padding=(8, 8),
                scale=float(scale),
                groupThreshold=0,
                useMeanshiftGrouping=False,
            )
            if len(boxes) == 0:
                continue
            weights_array = np.asarray(weights, dtype=np.float32).reshape(-1)
            box_list = [tuple(int(value) for value in box) for box in boxes]
            eligible = [index for index, score in enumerate(weights_array) if score >= scan_threshold]
            if self.verifier is None:
                eligible = [index for index in eligible if weights_array[index] >= threshold]
            if not eligible:
                continue
            local_boxes = [box_list[index] for index in eligible]
            local_scores = [float(weights_array[index] - scan_threshold) for index in eligible]
            keep = cv2.dnn.NMSBoxes(
                local_boxes,
                local_scores,
                score_threshold=0.0,
                nms_threshold=0.85 if self.verifier is not None else float(nms_threshold),
                top_k=180 if self.verifier is not None else 300,
            )
            for local_index in np.asarray(keep).reshape(-1).tolist() if len(keep) else []:
                x, y, width, height = local_boxes[local_index]
                patch = scan_image[y : y + height, x : x + width]
                if patch.size == 0:
                    continue
                x_scale = image_width / scan_image.shape[1]
                y_scale = image_height / scan_image.shape[0]
                x1 = max(0, int(round(x * x_scale)))
                y1 = max(0, int(round(y * y_scale)))
                x2 = min(image_width, int(round((x + width) * x_scale)))
                y2 = min(image_height, int(round((y + height) * y_scale)))
                if x2 > x1 and y2 > y1:
                    feature = extract_fusion_features(patch) if self.verifier is not None else None
                    proposals.append((feature, (x1, y1, x2, y2), float(weights_array[eligible[local_index]])))
        if not proposals:
            return []

        if self.verifier is not None:
            features = np.asarray([proposal[0] for proposal in proposals], dtype=np.float32)
            verifier_scores = self.verifier.decision_function(features)
        else:
            verifier_scores = np.asarray([proposal[2] for proposal in proposals], dtype=np.float32)
        passed = [index for index, score in enumerate(verifier_scores) if score >= threshold]
        candidates: list[Detection] = []
        candidate_scores: list[float] = []
        for index in passed:
            x1, y1, x2, y2 = proposals[index][1]
            width, height = x2 - x1, y2 - y1
            score = float(verifier_scores[index])
            if self.box_regressor is not None and self.verifier is not None:
                delta_x, delta_y, delta_w, delta_h = self.box_regressor.predict(features[index : index + 1])[0]
                delta_x, delta_y = float(np.clip(delta_x, -0.5, 0.5)), float(np.clip(delta_y, -0.5, 0.5))
                delta_w, delta_h = float(np.clip(delta_w, -0.6, 0.6)), float(np.clip(delta_h, -0.6, 0.6))
                new_width = max(minimum_size[0], int(round(width * np.exp(delta_w))))
                new_height = max(minimum_size[1], int(round(height * np.exp(delta_h))))
                center_x = (x1 + x2) / 2 + delta_x * width
                center_y = (y1 + y2) / 2 + delta_y * height
                x1 = max(0, int(round(center_x - new_width / 2)))
                y1 = max(0, int(round(center_y - new_height / 2)))
                x2 = min(image_width, x1 + new_width)
                y2 = min(image_height, y1 + new_height)
            if x2 - x1 >= minimum_size[0] and y2 - y1 >= minimum_size[1]:
                candidates.append(Detection(x1, y1, x2 - x1, y2 - y1, score))
                candidate_scores.append(score - threshold)
        if self.verifier is not None and candidates:
            candidate_boxes = [tuple(int(value) for value in detection.xyxy[:2] + (detection.width, detection.height)) for detection in candidates]
            final_keep = cv2.dnn.NMSBoxes(
                candidate_boxes,
                candidate_scores,
                score_threshold=0.0,
                nms_threshold=float(nms_threshold),
                top_k=100,
            )
            return [candidates[index] for index in np.asarray(final_keep).reshape(-1).tolist()] if len(final_keep) else []
        return candidates


def non_max_suppression(detections: list[Detection], threshold: float = 0.35) -> list[Detection]:
    """Greedily retain the highest scoring boxes and suppress duplicates."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("NMS IoU threshold must be between 0 and 1.")
    ordered = sorted(detections, key=lambda item: item.score, reverse=True)
    kept: list[Detection] = []
    for candidate in ordered:
        if all(box_iou(candidate.xyxy, previous.xyxy) <= threshold for previous in kept):
            kept.append(candidate)
    return kept


def train_detector(
    records: list[DatasetRecord],
    *,
    negatives_per_image: int = 3,
    hard_negative_rounds: int = 1,
    hard_negative_images: int = 120,
    hard_negatives_per_image: int = 5,
    seed: int = 42,
    c: float = 0.01,
    verifier_c: float = 0.01,
    target_labels: frozenset[str] | set[str] = frozenset({"person"}),
    max_iter: int = 10000,
) -> PedestrianDetector:
    """Fit a linear SVM to HOG descriptors and optionally mine hard negatives."""
    if not records:
        raise ValueError("Cannot train the detector without training images.")
    if negatives_per_image < 1 or hard_negative_rounds < 0 or hard_negative_images < 1 or hard_negatives_per_image < 1:
        raise ValueError("Negative sampling, mining images, and mined backgrounds must be positive (rounds may be zero).")
    target_labels = frozenset(label.strip().lower() for label in target_labels)
    if not target_labels or not target_labels.issubset(PERSON_LABELS):
        raise ValueError(f"Target labels must be a nonempty subset of {sorted(PERSON_LABELS)}.")
    negative_labels = PERSON_LABELS - target_labels
    rng = np.random.default_rng(seed)
    positive_features: list[np.ndarray] = []
    negative_features: list[np.ndarray] = []
    positive_windows: list[np.ndarray] = []
    negative_windows: list[np.ndarray] = []
    regression_features: list[np.ndarray] = []
    regression_targets: list[tuple[float, float, float, float]] = []
    successful_images = 0

    for index, record in enumerate(records, 1):
        image = read_image(record.image_path)
        annotated = parse_annotation(record.annotation_path)
        positive_boxes = parse_annotation(record.annotation_path, labels=target_labels)
        non_target_boxes = parse_annotation(record.annotation_path, labels=negative_labels) if negative_labels else []
        image_height, image_width = image.shape[:2]
        valid_boxes = [
            Box(
                min(max(box.x1, 0), image_width),
                min(max(box.y1, 0), image_height),
                min(max(box.x2, 0), image_width),
                min(max(box.y2, 0), image_height),
                box.difficult,
            )
            for box in annotated
        ]
        positive_valid = [
            Box(
                min(max(box.x1, 0), image_width),
                min(max(box.y1, 0), image_height),
                min(max(box.x2, 0), image_width),
                min(max(box.y2, 0), image_height),
                box.difficult,
            )
            for box in positive_boxes
        ]
        non_target_valid = [
            Box(
                min(max(box.x1, 0), image_width),
                min(max(box.y1, 0), image_height),
                min(max(box.x2, 0), image_width),
                min(max(box.y2, 0), image_height),
                box.difficult,
            )
            for box in non_target_boxes
        ]
        for box in positive_valid:
            if box.difficult or box.width < 24 or box.height < 48:
                continue
            crop = image[box.y1 : box.y2, box.x1 : box.x2]
            if crop.size:
                window = cv2.resize(crop, WINDOW, interpolation=cv2.INTER_LINEAR)
                positive_windows.append(window)
                positive_features.append(extract_features(window))
                flipped = cv2.flip(window, 1)
                positive_windows.append(flipped)
                positive_features.append(extract_features(flipped))
                ground_width, ground_height = box.width, box.height
                ground_center_x = (box.x1 + box.x2) / 2
                ground_center_y = (box.y1 + box.y2) / 2
                for _ in range(4):
                    candidate_width = max(24, int(round(ground_width * np.exp(rng.normal(0.0, 0.12)))))
                    candidate_height = max(48, int(round(ground_height * np.exp(rng.normal(0.0, 0.12)))))
                    candidate_center_x = ground_center_x + rng.normal(0.0, 0.08) * ground_width
                    candidate_center_y = ground_center_y + rng.normal(0.0, 0.08) * ground_height
                    cx1 = max(0, int(round(candidate_center_x - candidate_width / 2)))
                    cy1 = max(0, int(round(candidate_center_y - candidate_height / 2)))
                    cx2 = min(image_width, cx1 + candidate_width)
                    cy2 = min(image_height, cy1 + candidate_height)
                    if cx2 - cx1 < 24 or cy2 - cy1 < 48:
                        continue
                    candidate_crop = image[cy1:cy2, cx1:cx2]
                    if not candidate_crop.size:
                        continue
                    regression_features.append(extract_fusion_features(candidate_crop))
                    actual_center_x = (cx1 + cx2) / 2
                    actual_center_y = (cy1 + cy2) / 2
                    regression_targets.append(
                        (
                            (ground_center_x - actual_center_x) / (cx2 - cx1),
                            (ground_center_y - actual_center_y) / (cy2 - cy1),
                            float(np.log(ground_width / (cx2 - cx1))),
                            float(np.log(ground_height / (cy2 - cy1))),
                        )
                    )
        windows = sample_negative_windows(image, valid_boxes, rng, negatives_per_image)
        negative_windows.extend(windows)
        negative_features.extend(extract_features(window) for window in windows)
        for box in non_target_valid:
            if box.difficult or box.width < 24 or box.height < 48:
                continue
            crop = image[box.y1 : box.y2, box.x1 : box.x2]
            if crop.size:
                window = cv2.resize(crop, WINDOW, interpolation=cv2.INTER_LINEAR)
                negative_windows.append(window)
                negative_features.append(extract_features(window))
        successful_images += 1
        if index % 100 == 0 or index == len(records):
            print(f"Read {index}/{len(records)} training images; extracted {len(positive_features)} positives and {len(negative_features)} backgrounds.")

    if len(positive_features) < 2 or len(negative_features) < 2:
        raise ValueError(
            f"Not enough training samples ({len(positive_features)} positives, {len(negative_features)} negatives). "
            "Check the dataset annotations and image sizes."
        )

    classifier = _fit_classifier(positive_features, negative_features, c, max_iter)
    for round_index in range(hard_negative_rounds):
        mining_records = records if len(records) <= hard_negative_images else [records[i] for i in rng.choice(len(records), hard_negative_images, replace=False)]
        miner = PedestrianDetector(classifier)
        hard_features: list[np.ndarray] = []
        for index, record in enumerate(mining_records, 1):
            image = read_image(record.image_path)
            annotated = parse_annotation(record.annotation_path)
            ignored_boxes = [
                Box(
                    min(max(box.x1, 0), image.shape[1]),
                    min(max(box.y1, 0), image.shape[0]),
                    min(max(box.x2, 0), image.shape[1]),
                    min(max(box.y2, 0), image.shape[0]),
                    box.difficult,
                )
                for box in annotated
            ]
            for candidate in miner.detect(image, threshold=-0.5, scale=1.1, nms_threshold=0.35)[:hard_negatives_per_image]:
                if any(box_iou(candidate.xyxy, box) > 0.05 for box in ignored_boxes):
                    continue
                crop = image[candidate.y : candidate.y + candidate.height, candidate.x : candidate.x + candidate.width]
                if crop.size:
                    window = cv2.resize(crop, WINDOW, interpolation=cv2.INTER_LINEAR)
                    hard_features.append(extract_features(window))
                    negative_windows.append(window)
            if index % 50 == 0 or index == len(mining_records):
                print(f"Hard-negative pass {round_index + 1}/{hard_negative_rounds}: {index}/{len(mining_records)} images, {len(hard_features)} candidates.")
        if not hard_features:
            print(f"Hard-negative pass {round_index + 1}: no additional candidates; keeping the current model.")
            break
        negative_features.extend(hard_features)
        classifier = _fit_classifier(positive_features, negative_features, c, max_iter)
        print(f"Retrained on {len(positive_features)} positives and {len(negative_features)} backgrounds.")

    print(f"Extracting fused HOG + uniform-LBP features for {len(positive_windows) + len(negative_windows)} training windows.")
    fusion_positives = [extract_fusion_features(window) for window in positive_windows]
    fusion_negatives = [extract_fusion_features(window) for window in negative_windows]
    verifier = _fit_classifier(fusion_positives, fusion_negatives, verifier_c, max_iter)
    box_regressor = Ridge(alpha=10.0)
    box_regressor.fit(
        np.asarray(regression_features, dtype=np.float32),
        np.asarray(regression_targets, dtype=np.float32),
    )

    metadata = {
        "method": "multi-aspect HOG proposals + HOG/LBP/HSV SVM + box regression",
        "hog_window": list(WINDOW),
        "hog_features": FEATURE_SIZE,
        "lbp_features": LBP_FEATURE_SIZE,
        "color_features": COLOR_FEATURE_SIZE,
        "fused_features": FUSION_FEATURE_SIZE,
        "training_images": successful_images,
        "positive_windows": len(positive_features),
        "background_windows": len(negative_features),
        "hard_negative_rounds": hard_negative_rounds,
        "seed": seed,
        "target_labels": sorted(target_labels),
        "negative_labels": sorted(negative_labels),
        "box_regression_samples": len(regression_features),
        "aspect_factors": [0.75, 1.0, 1.3],
    }
    return PedestrianDetector(classifier, verifier=verifier, box_regressor=box_regressor, metadata=metadata)


def _fit_classifier(positives: list[np.ndarray], negatives: list[np.ndarray], c: float, max_iter: int) -> LinearSVC:
    if c <= 0 or max_iter < 1:
        raise ValueError("SVM regularization C and max_iter must be positive.")
    features = np.vstack((np.asarray(positives, dtype=np.float32), np.asarray(negatives, dtype=np.float32)))
    labels = np.concatenate((np.ones(len(positives), dtype=np.int32), np.zeros(len(negatives), dtype=np.int32)))
    classifier = LinearSVC(C=c, class_weight="balanced", dual="auto", max_iter=max_iter, random_state=42)
    classifier.fit(features, labels)
    return classifier
