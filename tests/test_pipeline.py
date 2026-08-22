import unittest
import numpy as np
import cv2
from pathlib import Path

from models.material_router import MaterialRouter
from morphology.feature_extractor import MorphologicalFeatureExtractor
from inference.pipeline import InferencePipeline

ROOT = Path(__file__).resolve().parent.parent


class TestDefectDetectionPipeline(unittest.TestCase):
    """Unit tests for the Strawhats Defect Detection System."""

    def setUp(self):
        # Create a synthetic 100x100 BGR test image with a dark rectangle (simulated defect)
        self.test_img = np.full((100, 100, 3), 200, dtype=np.uint8)
        cv2.rectangle(self.test_img, (30, 30), (70, 70), (20, 20, 20), -1)
        self.extractor = MorphologicalFeatureExtractor()

    def test_material_router_initialization(self):
        """Test material router initialization with valid parameters."""
        classifier_path = ROOT / 'runs' / 'classifier' / 'best_material_classifier.pth'
        weights_map = {'steel': 'runs/detect/steel/weights/best.pt'}
        if classifier_path.exists():
            router = MaterialRouter(str(classifier_path), weights_map, device="cpu")
            material, conf = router.classify_material(self.test_img)
            self.assertIn(material, ["steel", "wood", "aluminum"])
            self.assertGreater(conf, 0.0)

    def test_morphology_feature_extraction(self):
        """Test extraction of 11 morphological descriptors from binary mask."""
        binary_mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.rectangle(binary_mask, (30, 30), (70, 70), 255, -1)

        features = self.extractor.extract_all(binary_mask)
        self.assertIsNotNone(features)
        self.assertIn("area", features)
        self.assertGreater(features["area"], 1000)

    def test_pipeline_instantiation(self):
        """Test end-to-end inference pipeline instantiation."""
        pipeline = InferencePipeline(device="cpu")
        self.assertIsNotNone(pipeline.device)


if __name__ == "__main__":
    unittest.main()
