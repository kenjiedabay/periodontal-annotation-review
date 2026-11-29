from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from data_readiness_audit import dataset_validation_layers, local_annotation_audit, readiness_matrix, run_audit, split_overlap_counts, summarize_images


def _image(path: Path, value: int = 20) -> None:
    Image.new("L", (8, 6), value).save(path)


class DataReadinessAuditTests(unittest.TestCase):
    def test_summary_counts_decode_dimensions_and_exact_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw); first = root / "a.png"; second = root / "b.png"
            _image(first); second.write_bytes(first.read_bytes())
            result = summarize_images([first, second], root)
            self.assertEqual(result["files"], 2); self.assertEqual(result["decoded"], 2)
            self.assertEqual(result["dimensions"], {"8x6": 2}); self.assertEqual(result["exact_duplicate_groups"], 1)

    def test_local_annotation_audit_marks_missing_malformed_and_validated(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw); image_dir = root / "images"; annotation_dir = root / "annotations"
            image_dir.mkdir(); annotation_dir.mkdir(); _image(image_dir / "valid.png"); _image(image_dir / "missing.png")
            (annotation_dir / "valid.json").write_text(json.dumps({"image_id": "valid", "disease_status": "present", "severity": "mild", "expert_validated": True}), encoding="utf-8")
            (annotation_dir / "bad.json").write_text("{not json", encoding="utf-8")
            result = local_annotation_audit(list(sorted(image_dir.glob("*.png"))), annotation_dir, root)
            self.assertEqual(result["record_status_counts"]["missing"], 1); self.assertEqual(result["expert_validated_count"], 1)
            self.assertEqual(result["disease_label_distribution"], {"present": 1})

    def test_readiness_matrix_blocks_unverified_targets(self) -> None:
        local = {"decoded": 0, "files": 0, "expert_validated_count": 0, "disease_label_distribution": {}}
        components = {"tooth_masks": 0, "bone_line_annotations": 0, "landmark_annotations": 0}
        denpar = {"partitions": {name: {"images": {"files": 0}, "annotation_component_counts": components} for name in ("Training", "Validation", "Testing")}}
        matrix = readiness_matrix(local, denpar, {"metadata_rows": 0, "level_distribution": {}}, {"status": "BLOCKED", "verified_periodontal_fields": []}, {"status": "BLOCKED", "verified_eligible_pairs": 0})
        statuses = {item["objective"]: item["status"] for item in matrix}
        self.assertEqual(statuses["Expert-validated periodontal disease classification labels"], "BLOCKED")
        self.assertEqual(statuses["Progression prediction may be trained and tested"], "BLOCKED")

    def test_split_overlap_counts_detects_group_and_pixel_leakage(self) -> None:
        groups, pixels = split_overlap_counts({"train": {"a", "b"}, "validation": {"b", "c"}, "test": {"d"}}, {"train": {"p1"}, "validation": {"p2"}, "test": {"p1"}})
        self.assertEqual(groups["train_vs_validation"], 1); self.assertEqual(pixels["test_vs_train"], 1)

    def test_validation_layers_keep_structural_checks_separate_from_missing_cal_pd(self) -> None:
        local = {"files": 2, "decoded": 2, "decode_failures": 0, "record_status_counts": {}}
        denpar = {"partitions": {"Training": {"annotation_component_counts": {"tooth_masks": 1, "bone_line_annotations": 1, "landmark_annotations": 1}}}}
        clinical = {"status": "BLOCKED", "cal_available": False, "probing_depth_available": False, "reason": "not available"}
        layers = dataset_validation_layers(local, denpar, clinical, {"status": "PARTIAL"})
        statuses = {layer["layer"]: layer["status"] for layer in layers}
        self.assertEqual(statuses["source_integrity"], "SUPPORTED")
        self.assertEqual(statuses["structural_annotation_validity"], "PARTIAL")
        self.assertEqual(statuses["clinical_reference_standard"], "BLOCKED")
        self.assertEqual(statuses["clinical_task_readiness"], "BLOCKED")

    def test_run_audit_writes_privacy_safe_reports_without_training(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw); (root / "dataset" / "cleaned").mkdir(parents=True); (root / "dataset" / "annotations").mkdir(parents=True)
            _image(root / "dataset" / "cleaned" / "one.png"); report = run_audit(root, root / "reports")
            self.assertFalse(report["model_training_performed"]); self.assertTrue((root / "reports" / "report.json").exists())
            self.assertNotIn(str(root), (root / "reports" / "report.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
