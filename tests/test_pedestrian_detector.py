from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from sklearn.svm import LinearSVC

from pedestrian_detector.data import Box, box_iou, load_split, parse_annotation
from pedestrian_detector.metrics import evaluate_predictions
from pedestrian_detector.model import (
    FEATURE_SIZE,
    Detection,
    FUSION_FEATURE_SIZE,
    LBP_FEATURE_SIZE,
    PedestrianDetector,
    extract_features,
    extract_fusion_features,
    extract_lbp_features,
    make_hog,
    non_max_suppression,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PedestrianDetectorTests(unittest.TestCase):
    def test_hog_has_standard_descriptor_dimensions(self) -> None:
        image = np.zeros((128, 64, 3), dtype=np.uint8)
        feature = extract_features(image)
        self.assertEqual(feature.shape, (FEATURE_SIZE,))
        self.assertEqual(make_hog().getDescriptorSize(), FEATURE_SIZE)

    def test_uniform_lbp_texture_descriptor_and_fusion_dimensions(self) -> None:
        solid = np.full((128, 64), 127, dtype=np.uint8)
        checkerboard = np.indices((128, 64)).sum(axis=0) % 2 * 255
        solid_features = extract_lbp_features(solid)
        texture_features = extract_lbp_features(checkerboard.astype(np.uint8))
        self.assertEqual(solid_features.shape, (LBP_FEATURE_SIZE,))
        self.assertEqual(extract_fusion_features(solid).shape, (FUSION_FEATURE_SIZE,))
        self.assertFalse(np.allclose(solid_features, texture_features))

    def test_voc_parser_and_split_resolve_real_dataset(self) -> None:
        records = load_split(PROJECT_ROOT / "archive", "val")
        self.assertEqual(len(records), 160)
        boxes = parse_annotation(records[0].annotation_path)
        self.assertTrue(boxes)
        self.assertGreater(boxes[0].width, 0)
        self.assertGreater(boxes[0].height, 0)
        self.assertAlmostEqual(box_iou(boxes[0], boxes[0]), 1.0)

    def test_non_maximum_suppression_keeps_best_duplicate(self) -> None:
        detections = [
            Detection(0, 0, 64, 128, 0.8),
            Detection(3, 3, 64, 128, 0.7),
            Detection(150, 10, 64, 128, 0.6),
        ]
        remaining = non_max_suppression(detections, threshold=0.35)
        self.assertEqual(len(remaining), 2)
        self.assertIs(remaining[0], detections[0])
        self.assertIs(remaining[1], detections[2])

    def test_detection_resizes_large_frames_and_maps_boxes_back(self) -> None:
        rng = np.random.default_rng(11)
        features = rng.normal(size=(20, FEATURE_SIZE)).astype(np.float32)
        labels = np.array([0] * 10 + [1] * 10)
        detector = PedestrianDetector(LinearSVC(dual="auto", random_state=11).fit(features, labels))
        detections = detector.detect(np.zeros((640, 1280, 3), dtype=np.uint8), max_dimension=512)
        self.assertIsInstance(detections, list)
        with self.assertRaises(ValueError):
            detector.detect(np.zeros((160, 160, 3), dtype=np.uint8), max_dimension=32)

    def test_average_precision_uses_one_to_one_iou_matching(self) -> None:
        truth = {"frame": [Box(10, 20, 30, 60)]}
        detections = [
            ("frame", Detection(10, 20, 20, 40, 0.9)),
            ("frame", Detection(10, 20, 20, 40, 0.5)),
            ("frame", Detection(70, 80, 15, 30, 0.2)),
        ]
        report = evaluate_predictions(detections, truth)
        self.assertEqual((report["tp"], report["fp"], report["fn"]), (1, 2, 0))
        self.assertEqual(report["detections"], 3)
        self.assertAlmostEqual(report["precision"], 1 / 3)
        self.assertAlmostEqual(report["recall"], 1.0)
        self.assertAlmostEqual(report["ap50"], 1.0)

    def test_both_human_labels_and_model_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            annotation = Path(directory) / "labels.xml"
            annotation.write_text(
                """<annotation><size><width>100</width><height>120</height></size>
                <object><name>person</name><bndbox><xmin>5</xmin><ymin>6</ymin><xmax>35</xmax><ymax>75</ymax></bndbox></object>
                <object><name>person-like</name><bndbox><xmin>50</xmin><ymin>9</ymin><xmax>90</xmax><ymax>115</ymax></bndbox></object>
                <object><name>dog</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>99</xmax><ymax>119</ymax></bndbox></object>
                </annotation>""",
                encoding="utf-8",
            )
            annotations = parse_annotation(annotation)
            self.assertEqual(len(annotations), 2)
            self.assertEqual(len(parse_annotation(annotation, labels={"person"})), 1)
            self.assertEqual(annotations[0], Box(4, 5, 35, 75))
        rng = np.random.default_rng(7)
        features = rng.normal(size=(24, FEATURE_SIZE)).astype(np.float32)
        labels = np.array([0] * 12 + [1] * 12)
        classifier = LinearSVC(dual="auto", random_state=7).fit(features, labels)
        detector = PedestrianDetector(classifier, metadata={"test": True})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            detector.save(path)
            loaded = PedestrianDetector.load(path)
            self.assertEqual(loaded.metadata, {"test": True})
            frame = np.zeros((180, 160, 3), dtype=np.uint8)
            self.assertIsInstance(loaded.detect(frame), list)


if __name__ == "__main__":
    unittest.main()
