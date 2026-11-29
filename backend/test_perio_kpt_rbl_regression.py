import torch

from app.perio_kpt_landmarks.rbl_regression import (categorized_rbl,
    masked_rbl_loss, radiographic_bone_loss_category, rbl_targets)


def test_rbl_targets_mask_missing_and_keep_valid_surfaces():
    points = torch.full((1, 11, 2), float("nan"))
    availability = torch.zeros((1, 11))
    # Single-root uses RL-c (6) for both surfaces.
    for index, value in {0:(10,10), 1:(10,30), 3:(30,10), 4:(30,30), 6:(20,90)}.items():
        points[0, index] = torch.tensor(value); availability[0, index] = 1
    target, mask = rbl_targets(points, availability, torch.tensor([0]))
    assert mask.tolist() == [[True, True]]
    assert torch.all((target > 0) & (target < 100))


def test_masked_rbl_loss_ignores_unavailable_surface():
    prediction = torch.tensor([[20.0, 90.0]], requires_grad=True)
    target = torch.tensor([[10.0, 10.0]])
    loss = masked_rbl_loss(prediction, target, torch.tensor([[True, False]]))
    loss.backward()
    assert prediction.grad[0, 0] != 0
    assert prediction.grad[0, 1] == 0


def test_radiographic_categories_are_not_clinical_stages():
    assert radiographic_bone_loss_category(14.99) == "mild_radiographic_bone_loss"
    assert radiographic_bone_loss_category(15) == "moderate_radiographic_bone_loss"
    assert radiographic_bone_loss_category(33) == "moderate_radiographic_bone_loss"
    assert radiographic_bone_loss_category(33.01) == "advanced_radiographic_bone_loss"
    result = categorized_rbl(16, 3)
    assert result["status"] == "uncertain"
    assert result["category"] is None
    assert result["best_guess_category"] == "moderate_radiographic_bone_loss"
    assert result["clinical_stage"] is None
