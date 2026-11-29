import numpy as np
import torch

from app.perio_kpt_landmarks.anatomical_features import anatomical_feature_vector
from app.perio_kpt_landmarks.training_data import PerioCropDataset
from app.perio_kpt_landmarks.auxiliary import PerioLandmarkAuxNet, anatomical_auxiliary_loss, anatomical_consistency_loss, target_guided_anatomical_consistency_loss


ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "artifacts/perio-kpt-landmarks/gate1/five_fold_manifest.json"


def _points():
    points = [None] * 11
    points[0] = (100.0, 70.0); points[1] = (100.0, 120.0); points[2] = (100.0, 220.0)
    points[3] = (150.0, 70.0); points[4] = (150.0, 120.0); points[5] = (150.0, 220.0)
    points[6] = (125.0, 220.0)
    return points


def test_anatomical_features_are_finite_and_fixed_length():
    features = anatomical_feature_vector(_points(), 1)
    assert features.shape == (43,)
    assert np.isfinite(features).all()
    assert features[:3].tolist() == [0.0, 1.0, 0.0]


def test_anatomical_features_mask_missing_landmarks():
    features = anatomical_feature_vector(_points(), 0)
    assert features[3:14].sum() == 7
    assert np.isfinite(features).all()


def test_perio_augmentation_is_deterministic_and_point_consistent():
    manifest = __import__("json").loads(MANIFEST.read_text(encoding="utf-8"))
    ids = [manifest["folds"][0]["train_image_ids"][0]]
    first = PerioCropDataset(MANIFEST, ids, augment=True, augmentation_seed=123)[0]
    second = PerioCropDataset(MANIFEST, ids, augment=True, augmentation_seed=123)[0]
    assert torch.equal(first["image"], second["image"])
    assert torch.equal(first["target"], second["target"])
    assert first["augmentation"] == second["augmentation"]
    assert first["image"].shape == (3, 256, 256)


def test_auxiliary_head_and_loss_are_finite():
    model = PerioLandmarkAuxNet()
    output = model(torch.rand(1, 3, 256, 256))
    target = torch.rand_like(output["anatomical_features"])
    loss = anatomical_auxiliary_loss(output["anatomical_features"], target)
    loss.backward()
    assert output["anatomical_features"].shape == (1, 43)
    assert torch.isfinite(loss)


def test_anatomical_consistency_loss_is_finite_and_differentiable():
    logits = torch.randn(2, 11, 32, 32, requires_grad=True)
    availability = torch.ones(2, 11)
    classes = torch.tensor([0, 1])
    loss = anatomical_consistency_loss(logits, availability, classes)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()


def test_target_guided_geometry_loss_is_finite_and_differentiable():
    logits = torch.randn(2, 11, 32, 32, requires_grad=True)
    points = torch.full((2, 11, 2), 16.0)
    points[:, 0] = torch.tensor([8.0, 8.0])
    points[:, 2] = torch.tensor([24.0, 24.0])
    availability = torch.ones(2, 11)
    classes = torch.tensor([0, 1])
    valid = torch.ones(2, 32, 32, dtype=torch.bool)
    loss = target_guided_anatomical_consistency_loss(logits, points, availability, classes, valid)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()
