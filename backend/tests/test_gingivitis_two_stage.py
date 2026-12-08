from pathlib import Path

import torch
from PIL import Image

from app.gingivitis_detection.two_stage import (
    GingivaRegionDetectionDataset,
    MGIRegionCropDataset,
    OrdinalMGIClassifier,
    balanced_focal_ordinal_loss,
    effective_class_weights,
    ordinal_targets,
)
from app.gingivitis_detection.two_stage_smoke import fixed_crop_indices
from app.gingivitis_detection.two_stage_pilot import classification_metrics, parser
from app.gingivitis_detection.inference import _crop_regions, _grade_fields
from app.gingivitis_detection.connected_error_audit import greedy_iou_matches


ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "datasets/prepared/project_dataset/gingivitis_clean_v1/cleaned/Dataset"


def test_detector_view_collapses_mgi_classes_without_changing_boxes():
    image, target = GingivaRegionDetectionDataset(DATASET, "Training")[0]
    assert image.shape[0] == 3
    assert len(target["boxes"]) == len(target["mgi_grades"])
    assert set(target["labels"].tolist()) == {1}
    assert target["mgi_grades"].min() >= 0 and target["mgi_grades"].max() <= 4


def test_crop_dataset_keeps_expected_clean_dataset_counts_and_geometry():
    dataset = MGIRegionCropDataset(DATASET, "Training", size=96)
    assert len(dataset) == 8484
    assert dataset.class_counts().tolist() == [232, 1201, 2112, 3254, 1685]
    image, grade, metadata = dataset[0]
    assert image.shape == (3, 96, 96)
    assert 0 <= int(grade) <= 4
    left, top, right, bottom = metadata["crop_xyxy"]
    assert right > left and bottom > top


def test_ordinal_targets_encode_order():
    result = ordinal_targets(torch.tensor([0, 2, 4]))
    assert result.tolist() == [[0, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1]]


def test_class_weights_prioritize_mgi0():
    weights = effective_class_weights(torch.tensor([232, 1201, 2112, 3254, 1685]))
    assert torch.isfinite(weights).all()
    assert weights[0] == weights.max()
    assert torch.isclose(weights.mean(), torch.tensor(1.0))


def test_fixed_smoke_crops_include_two_of_every_grade():
    dataset = MGIRegionCropDataset(DATASET, "Training", size=96)
    indices = fixed_crop_indices(dataset, 2)
    assert len(indices) == 10
    assert [dataset.records[index].grade for index in indices] == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_classifier_loss_and_gradients_are_finite():
    model = OrdinalMGIClassifier(pretrained=False)
    images, grades = torch.rand(3, 3, 96, 96), torch.tensor([0, 1, 4])
    output = model(images)
    weights = effective_class_weights(torch.tensor([232, 1201, 2112, 3254, 1685]))
    loss, parts = balanced_focal_ordinal_loss(output, grades, weights)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in parts.values())
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
    decoded = model.decode(output)
    assert decoded.shape == grades.shape
    assert ((decoded >= 0) & (decoded <= 4)).all()


def test_efficientnet_classifier_forward_shapes():
    model = OrdinalMGIClassifier(pretrained=False, backbone_name="efficientnet_b0")
    output = model(torch.rand(2, 3, 96, 96))
    assert output["category_logits"].shape == (2, 5)
    assert output["ordinal_logits"].shape == (2, 4)


def test_crop_cache_matches_uncached_crop(tmp_path):
    root = tmp_path / "Dataset"
    image_dir = root / "Training" / "Images"
    label_dir = root / "Training" / "Labels"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    Image.new("RGB", (80, 60), color=(140, 70, 90)).save(image_dir / "sample.jpg")
    (label_dir / "sample.txt").write_text("2 0.5 0.5 0.4 0.3\n", encoding="utf-8")
    direct = MGIRegionCropDataset(root, "Training", size=32, augment=False)
    cached = MGIRegionCropDataset(
        root, "Training", size=32, augment=False,
        cache_path=tmp_path / "training.npy",
    )
    cached.build_cache(progress_every=0)
    direct_image, direct_grade, direct_metadata = direct[0]
    cached_image, cached_grade, cached_metadata = cached[0]
    assert torch.equal(direct_image, cached_image)
    assert direct_grade.item() == cached_grade.item()
    assert direct_metadata == cached_metadata


def test_context_cache_supports_paired_control_and_reproducible_box_jitter(tmp_path):
    root = tmp_path / "Dataset"
    image_dir = root / "Training" / "Images"
    label_dir = root / "Training" / "Labels"
    image_dir.mkdir(parents=True); label_dir.mkdir(parents=True)
    Image.new("RGB", (160, 120), color=(140, 70, 90)).save(image_dir / "sample.jpg")
    (label_dir / "sample.txt").write_text("2 0.5 0.5 0.4 0.3\n", encoding="utf-8")
    cache = tmp_path / "context.npy"
    control = MGIRegionCropDataset(root, "Training", size=32, augment=True, cache_path=cache,
                                   context_padding=0.30, context_size=64, box_jitter=False, jitter_seed=42)
    control.build_cache(progress_every=0)
    image, _, _ = control[0]
    assert image.shape == (3, 32, 32)
    jitter_a = MGIRegionCropDataset(root, "Training", size=32, augment=True, cache_path=cache,
                                    context_padding=0.30, context_size=64, box_jitter=True,
                                    jitter_center_fraction=0.10, jitter_scale_fraction=0.10, jitter_seed=77)
    jitter_b = MGIRegionCropDataset(root, "Training", size=32, augment=True, cache_path=cache,
                                    context_padding=0.30, context_size=64, box_jitter=True,
                                    jitter_center_fraction=0.10, jitter_scale_fraction=0.10, jitter_seed=77)
    # Disable the shared color/flip stream so this isolates the dedicated jitter generator.
    jitter_a.augment = jitter_b.augment = False
    jitter_a.box_jitter = jitter_b.box_jitter = True
    first_a, _, _ = jitter_a[0]; first_b, _, _ = jitter_b[0]
    assert torch.equal(first_a, first_b)


def test_two_stage_classification_metrics_are_perfect_for_exact_predictions():
    metrics = classification_metrics([0, 1, 2, 3, 4], [0, 1, 2, 3, 4])
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["mean_absolute_grade_error"] == 0.0


def test_two_stage_parser_accepts_classifier_warm_start_checkpoint():
    args = parser().parse_args([
        "--output", "candidate",
        "--classifier-initial-checkpoint", "previous/classifier_best.pt",
    ])
    assert str(args.classifier_initial_checkpoint) == "previous\\classifier_best.pt"


def test_two_stage_parser_accepts_trained_epoch_only_selection():
    args = parser().parse_args([
        "--output", "candidate",
        "--classifier-select-trained-epochs-only",
    ])
    assert args.classifier_select_trained_epochs_only is True


def test_inference_crop_geometry_matches_connected_evaluation_padding():
    image = torch.zeros((3, 100, 200))
    crops, geometry = _crop_regions(image, torch.tensor([[50.0, 20.0, 150.0, 80.0]]), size=32)
    assert crops.shape == (1, 3, 32, 32)
    assert geometry == [(40, 14, 160, 86)]


def test_grade_fields_withhold_low_confidence_grade_without_hiding_candidate():
    fields = _grade_fields(2, 0.9, [0.1, 0.2, 0.4, 0.2, 0.1], threshold=0.5)
    assert fields["grade_status"] == "uncertain"
    assert fields["class_id"] is None
    assert fields["label"] is None
    assert fields["candidate_label"] == "MGI2"
    assert fields["region_confidence"] == 0.9
    assert fields["grade_confidence"] == 0.4


def test_grade_fields_expose_separate_region_and_grade_confidence():
    fields = _grade_fields(1, 0.8, [0.05, 0.6, 0.2, 0.1, 0.05], threshold=0.5)
    assert fields["grade_status"] == "available"
    assert fields["class_id"] == 1
    assert fields["label"] == "MGI1"
    assert fields["confidence"] == 0.48


def test_connected_audit_matching_is_one_to_one_and_descending_iou():
    ground_truth = torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
    predictions = torch.tensor([[1.0, 1.0, 9.0, 9.0], [20.0, 20.0, 30.0, 30.0], [0.0, 0.0, 10.0, 10.0]])
    assert greedy_iou_matches(ground_truth, predictions) == [(1, 1, 1.0), (0, 2, 1.0)]


