import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np


def read_image(path, flags=cv2.IMREAD_COLOR):
    """支持 Windows 中文路径的图片读取。"""
    try:
        with open(path, "rb") as stream:
            data = stream.read()
    except OSError:
        return None
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags)


def write_image(path, image):
    """支持 Windows 中文路径的图片写入。"""
    path = Path(path)
    suffix = path.suffix or ".jpg"
    success, encoded = cv2.imencode(suffix, image)
    if not success:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "wb") as stream:
            stream.write(encoded.tobytes())
    except OSError:
        return False
    return True


def load_hog_detector(model_info):
    model = model_info["model"]
    if not hasattr(model, "coef_"):
        raise ValueError(
            "OpenCV HOGDescriptor 检测需要线性 SVM；"
            "RBF 核模型不能转换为 HOG 检测器，请使用 --model 指定线性模型，"
            "或使用 predict_image.py 做单窗口分类。"
        )
    detector = np.append(model.coef_.reshape(-1), model.intercept_[0]).astype(np.float32)
    hog = cv2.HOGDescriptor((64, 128), (16, 16), (8, 8), (8, 8), 9)
    hog.setSVMDetector(detector)
    return hog


def intersection_over_union(box_a, box_b):
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, right - left) * max(0, bottom - top)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def non_max_suppression(detections, threshold=0.45):
    kept = []
    for item in sorted(detections, key=lambda value: value["score"], reverse=True):
        if all(intersection_over_union(item["box"], old["box"]) <= threshold for old in kept):
            kept.append(item)
    return kept


def detect_image(image, hog, threshold, scale=1.05, stride=8, nms_threshold=0.45, max_side=0, group_threshold=2):
    if image is None or image.size == 0:
        raise ValueError("输入图片为空或无法读取")
    original_height, original_width = image.shape[:2]
    resize_ratio = 1.0
    detection_image = image
    if max_side and max(original_height, original_width) > max_side:
        resize_ratio = max_side / max(original_height, original_width)
        detection_image = cv2.resize(
            image,
            (max(1, round(original_width * resize_ratio)), max(1, round(original_height * resize_ratio))),
            interpolation=cv2.INTER_AREA,
        )
    gray = cv2.cvtColor(detection_image, cv2.COLOR_BGR2GRAY) if detection_image.ndim == 3 else detection_image
    # OpenCV 4.13 的 Python 绑定把参数名从 finalThreshold 改成了 groupThreshold；
    # 这里用位置参数，兼容新旧版本。
    rectangles, weights = hog.detectMultiScale(
        gray,
        float(threshold),
        (stride, stride),
        (8, 8),
        float(scale),
        group_threshold,
    )
    detections = []
    for (x, y, width, height), score in zip(rectangles, np.asarray(weights).reshape(-1)):
        box = [x, y, width, height]
        if resize_ratio != 1.0:
            box = [value / resize_ratio for value in box]
        detections.append({
            "box": [int(round(value)) for value in box],
            "score": float(score),
            "label": "person",
        })
    return non_max_suppression(detections, nms_threshold)


def read_person_boxes(annotation, image_shape):
    height, width = image_shape[:2]
    root = ET.parse(annotation).getroot()
    size = root.find("size")
    source_width = int(size.findtext("width", str(width))) if size is not None else width
    source_height = int(size.findtext("height", str(height))) if size is not None else height
    source_width, source_height = source_width or width, source_height or height
    boxes = []
    for obj in root.findall("object"):
        if obj.findtext("name", "").lower() != "person" or obj.findtext("difficult", "0") == "1":
            continue
        bounds = obj.find("bndbox")
        if bounds is None:
            continue
        xmin, ymin, xmax, ymax = [
            int(bounds.findtext(key, "0")) for key in ("xmin", "ymin", "xmax", "ymax")
        ]
        x1 = max(0, min(width, round((xmin - 1) * width / source_width)))
        y1 = max(0, min(height, round((ymin - 1) * height / source_height)))
        x2 = max(0, min(width, round(xmax * width / source_width)))
        y2 = max(0, min(height, round(ymax * height / source_height)))
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2 - x1, y2 - y1])
    return boxes


def match_detections(detections, ground_truth, iou_threshold=0.5):
    matched = set()
    true_positives = 0
    matched_ious = []
    for detection in sorted(detections, key=lambda value: value["score"], reverse=True):
        candidates = [
            (index, intersection_over_union(detection["box"], box))
            for index, box in enumerate(ground_truth) if index not in matched
        ]
        best_index, best_iou = max(candidates, key=lambda pair: pair[1], default=(None, 0.0))
        if best_index is not None and best_iou >= iou_threshold:
            matched.add(best_index)
            true_positives += 1
            matched_ious.append(best_iou)
    return true_positives, matched_ious


def calculate_metrics(predicted, ground_truth, true_positives, matched_ious, iou_threshold=0.5):
    precision = true_positives / predicted if predicted else 0.0
    recall = true_positives / ground_truth if ground_truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "iou_threshold": iou_threshold,
        "box_counts": {
            "predicted": predicted,
            "ground_truth": ground_truth,
            "true_positive": true_positives,
            "false_positive": predicted - true_positives,
            "false_negative": ground_truth - true_positives,
        },
    }


def draw_detections(image, detections, ground_truth=None):
    output = image.copy()
    for x, y, width, height in ground_truth or []:
        cv2.rectangle(output, (x, y), (x + width, y + height), (0, 0, 255), 2)
    for detection in detections:
        x, y, width, height = detection["box"]
        cv2.rectangle(output, (x, y), (x + width, y + height), (0, 220, 0), 2)
        cv2.putText(
            output, f"person {detection['score']:.2f}", (x, max(18, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1, cv2.LINE_AA,
        )
    return output
