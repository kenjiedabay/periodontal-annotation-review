import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.gingivitis_detection.dataset import GingivitisDetectionDataset
from app.gingivitis_detection.metrics import detection_metrics
from app.gingivitis_detection.ordinal import ordinal_distance_loss
from app.gingivitis_detection.train import validate_frozen_manifest


class GingivitisDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = ROOT / "dataset/gingivitis_clean_v1/cleaned/Dataset"

    def test_split_counts(self):
        self.assertEqual(len(GingivitisDetectionDataset(self.root, "Training")), 707)
        self.assertEqual(len(GingivitisDetectionDataset(self.root, "Validation")), 180)
        self.assertEqual(len(GingivitisDetectionDataset(self.root, "Test")), 174)

    def test_remap_and_geometry(self):
        image, target = GingivitisDetectionDataset(self.root, "Training")[0]
        self.assertEqual(tuple(image.shape)[0], 3)
        self.assertEqual(len(target["boxes"]), 12)
        self.assertTrue(((target["labels"] >= 1) & (target["labels"] <= 5)).all())
        self.assertTrue((target["boxes"][:, 2:] > target["boxes"][:, :2]).all())

    def test_training_augmentation_preserves_box_geometry(self):
        import torch
        torch.manual_seed(42)
        image, target = GingivitisDetectionDataset(self.root, "Training", augment=True)[0]
        self.assertEqual(tuple(image.shape)[0], 3)
        self.assertTrue((target["boxes"][:, :2] >= 0).all())
        self.assertTrue((target["boxes"][:, 2:] > target["boxes"][:, :2]).all())
        self.assertTrue((target["boxes"][:, 2] <= image.shape[2]).all())
        self.assertTrue((target["boxes"][:, 3] <= image.shape[1]).all())

    def test_validation_augmentation_is_rejected(self):
        with self.assertRaises(ValueError):
            GingivitisDetectionDataset(self.root, "Validation", augment=True)

    def test_frozen_split_manifest_matches_clean_view(self):
        prepared = ROOT / "datasets/prepared/project_dataset/gingivitis_clean_v1/cleaned/Dataset"
        manifest = ROOT / "artifacts/gingivitis-image-level-split-v2/split_manifest.csv"
        digest = validate_frozen_manifest(prepared, manifest)
        self.assertEqual(len(digest), 64)

    def test_metrics_are_perfect_for_perfect_predictions(self):
        _, target = GingivitisDetectionDataset(self.root, "Training")[0]
        sample = {"gt_boxes": target["boxes"], "gt_labels": target["labels"],
                  "pred_boxes": target["boxes"], "pred_labels": target["labels"],
                  "pred_scores": __import__("torch").ones(len(target["labels"]))}
        metrics = detection_metrics([sample])
        present = set(target["labels"].tolist())
        self.assertTrue(all(metrics["per_class"][str(c)]["f1"] == 1 for c in present))
        self.assertEqual(metrics["matched_grade_mae"], 0.0)
        self.assertEqual(metrics["matched_localization_coverage"], 1.0)

    def test_ordinal_loss_penalizes_farther_error(self):
        import torch
        true_mgi4 = torch.tensor([5])
        adjacent = torch.tensor([[0.0, -5.0, -5.0, -5.0, 5.0, -5.0]])
        distant = torch.tensor([[0.0, 5.0, -5.0, -5.0, -5.0, -5.0]])
        self.assertLess(ordinal_distance_loss(adjacent, true_mgi4), ordinal_distance_loss(distant, true_mgi4))


if __name__ == "__main__": unittest.main()
