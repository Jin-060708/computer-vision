"""Readers for the project's VOC-style person detection dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np


PERSON_LABELS = frozenset({"person", "person-like"})
SPLIT_FILES = {"train": "train.txt", "val": "val.txt", "test": "test.txt"}


@dataclass(frozen=True)
class Box:
    """A VOC box converted to zero-based, exclusive-end xyxy coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    difficult: bool = False

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


@dataclass(frozen=True)
class DatasetRecord:
    image_path: Path
    annotation_path: Path
    image_id: str


def load_split(dataset_root: str | Path, split: str) -> list[DatasetRecord]:
    """Read an image split and resolve its images and matching annotations."""
    split = split.lower()
    if split not in SPLIT_FILES:
        raise ValueError(f"Unknown data split {split!r}; choose train, val, or test.")
    split_root = Path(dataset_root) / split.capitalize()
    index_path = split_root / SPLIT_FILES[split]
    if not index_path.is_file():
        raise FileNotFoundError(f"Split list not found: {index_path}")

    records: list[DatasetRecord] = []
    image_root = split_root / "JPEGImages"
    annotation_root = split_root / "Annotations"
    for image_id in index_path.read_text(encoding="utf-8-sig").splitlines():
        image_id = image_id.strip()
        if not image_id:
            continue
        image_path = image_root / f"{image_id}.jpg"
        annotation_path = annotation_root / f"{image_id}.xml"
        if not image_path.is_file() or not annotation_path.is_file():
            missing = image_path if not image_path.is_file() else annotation_path
            raise FileNotFoundError(f"Dataset entry {image_id!r} is missing: {missing}")
        records.append(DatasetRecord(image_path, annotation_path, image_id))
    if not records:
        raise ValueError(f"The {split} split in {split_root} has no image entries.")
    return records


def parse_annotation(path: str | Path, *, labels: frozenset[str] | set[str] | None = None) -> list[Box]:
    """Read boxes for the selected VOC labels, all human-like labels by default."""
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise ValueError(f"Cannot read annotation {path}: {exc}") from exc

    boxes: list[Box] = []
    selected_labels = PERSON_LABELS if labels is None else frozenset(label.strip().lower() for label in labels)
    for obj in root.findall("object"):
        label = (obj.findtext("name") or "").strip().lower()
        if label not in selected_labels:
            continue
        bounds = obj.find("bndbox")
        if bounds is None:
            continue
        try:
            xmin = int(float(bounds.findtext("xmin", "0")))
            ymin = int(float(bounds.findtext("ymin", "0")))
            xmax = int(float(bounds.findtext("xmax", "0")))
            ymax = int(float(bounds.findtext("ymax", "0")))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid bounding box in {path}: {ET.tostring(bounds, encoding='unicode')}") from exc
        size = root.find("size")
        if size is not None:
            try:
                width = int(size.findtext("width", "0"))
                height = int(size.findtext("height", "0"))
                xmax = min(xmax, width) if width > 0 else xmax
                ymax = min(ymax, height) if height > 0 else ymax
            except (TypeError, ValueError):
                pass
        box = Box(
            max(xmin - 1, 0),
            max(ymin - 1, 0),
            max(xmax, 0),
            max(ymax, 0),
            difficult=(obj.findtext("difficult", "0").strip() == "1"),
        )
        if box.width > 0 and box.height > 0:
            boxes.append(box)
    return boxes


def read_image(path: str | Path) -> np.ndarray:
    """Decode an image, including filenames containing non-ASCII characters."""
    path = Path(path)
    try:
        encoded = np.fromfile(path, dtype=np.uint8)
    except OSError as exc:
        raise ValueError(f"Cannot read image {path}: {exc}") from exc
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def box_iou(first: Box | tuple[int, int, int, int], second: Box | tuple[int, int, int, int]) -> float:
    """Compute IoU for xyxy boxes with exclusive end coordinates."""
    first_values = (first.x1, first.y1, first.x2, first.y2) if isinstance(first, Box) else first[:4]
    second_values = (second.x1, second.y1, second.x2, second.y2) if isinstance(second, Box) else second[:4]
    x1, y1, x2, y2 = first_values
    a1, b1, a2, b2 = second_values
    width = max(0, min(x2, a2) - max(x1, a1))
    height = max(0, min(y2, b2) - max(y1, b1))
    intersection = width * height
    union = max(0, (x2 - x1) * (y2 - y1)) + max(0, (a2 - a1) * (b2 - b1)) - intersection
    return intersection / union if union > 0 else 0.0
