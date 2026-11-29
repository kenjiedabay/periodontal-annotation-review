"""CPU-only smoke validation for all frozen Perio-KPT folds."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .anatomical_features import anatomical_feature_vector
from .auxiliary import PerioLandmarkAuxNet, anatomical_auxiliary_loss
from .training_data import PerioCropDataset


def run(manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fold_reports = []
    for fold in manifest["folds"]:
        train_ids = fold["train_image_ids"]
        validation_ids = fold["validation_image_ids"]
        dataset = PerioCropDataset(manifest_path, train_ids[:1], augment=True, augmentation_seed=42)
        sample = dataset[0]
        features = anatomical_feature_vector(
            [tuple(point) if np.isfinite(point).all() else None for point in sample["points"].numpy()],
            int(sample["class_id"]),
        )
        model = PerioLandmarkAuxNet()
        image = sample["image"].unsqueeze(0)
        output = model(image)
        target = torch.from_numpy(features).float().unsqueeze(0)
        loss = anatomical_auxiliary_loss(output["anatomical_features"], target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite auxiliary loss in {fold['fold']}")
        fold_reports.append({"fold": fold["fold"], "train_images": len(train_ids),
                             "validation_images": len(validation_ids), "crop_records": len(dataset),
                             "feature_dim": int(features.shape[0]), "loss": float(loss.detach())})
    return {"status": "passed", "device": "cpu", "folds": fold_reports,
            "source_data_modified": False, "training_performed": False}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    manifest = root / "artifacts/perio-kpt-landmarks/gate1/five_fold_manifest.json"
    print(json.dumps(run(manifest), indent=2))
