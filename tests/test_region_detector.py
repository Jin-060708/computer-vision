from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.svm import LinearSVC

from pedestrian_detector.model import FUSION_FEATURE_SIZE
from region_detector import RegionDetector, region_proposals


class RegionDetectorTests(unittest.TestCase):
    def test_region_proposals_have_multiple_window_shapes(self) -> None:
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        proposals = region_proposals(image, max_dimension=320, max_proposals=200)
        self.assertGreater(len(proposals), 1)
        shapes = {(x2 - x1, y2 - y1) for x1, y1, x2, y2 in proposals}
        self.assertGreater(len(shapes), 1)
        self.assertTrue(all(0 <= x1 < x2 <= 320 and 0 <= y1 < y2 <= 240 for x1, y1, x2, y2 in proposals))

    def test_variable_box_detector_serialization_and_full_image_prediction(self) -> None:
        rng = np.random.default_rng(19)
        features = rng.normal(size=(32, FUSION_FEATURE_SIZE)).astype(np.float32)
        labels = np.asarray([0] * 16 + [1] * 16)
        classifier = LinearSVC(dual="auto", random_state=19).fit(features, labels)
        regression_targets = rng.normal(0.0, 0.05, size=(32, 4)).astype(np.float32)
        detector = RegionDetector(classifier, Ridge(alpha=1.0).fit(features, regression_targets))
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "region.joblib"
            detector.save(model_path)
            loaded = RegionDetector.load(model_path)
            image = np.zeros((200, 240, 3), dtype=np.uint8)
            detections = loaded.detect(image, threshold=-100, max_detections=10, max_proposals=20)
            self.assertLessEqual(len(detections), 10)
            self.assertTrue(all(detection.width > 0 and detection.height > 0 for detection in detections))
            self.assertTrue(all(detection.xyxy[2] <= 240 and detection.xyxy[3] <= 200 for detection in detections))


if __name__ == "__main__":
    unittest.main()
