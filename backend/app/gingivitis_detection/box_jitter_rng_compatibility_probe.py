"""Read-only control-path compatibility probe for the jitter protocol.

Compares the former direct 10%-padding crop path with the new shared-context
control path.  It runs on CPU only and does not touch queued training state.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .two_stage import (MGIRegionCropDataset, OrdinalMGIClassifier,
                        balanced_focal_ordinal_loss, effective_class_weights)
from .two_stage_pilot import seed_all


def batch_key(metadata) -> str:
    if isinstance(metadata, dict):
        rows = zip(metadata["source_id"], metadata["region_index"], metadata["grade"])
    else:
        rows = ((item["source_id"], item["region_index"], item["grade"]) for item in metadata)
    text = "|".join(f"{source_id}:{int(region_index)}:{int(grade)}" for source_id, region_index, grade in rows)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@torch.no_grad()
def trace(dataset: MGIRegionCropDataset, checkpoint: Path, seed: int, batches: int) -> tuple[list[str], list[float]]:
    seed_all(seed)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=16, shuffle=True, generator=generator, num_workers=0)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = OrdinalMGIClassifier(False, payload.get("config", {}).get("classifier_backbone", "resnet18"))
    model.load_state_dict(payload["model_state"], strict=True); model.train()
    weights = effective_class_weights(dataset.class_counts())
    keys, losses = [], []
    for index, (images, grades, metadata) in enumerate(loader):
        if index >= batches:
            break
        outputs = model(images)
        loss, _ = balanced_focal_ordinal_loss(outputs, grades, weights)
        keys.append(batch_key(metadata)); losses.append(float(loss))
    return keys, losses


def run(args: argparse.Namespace) -> dict:
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    legacy = MGIRegionCropDataset(args.dataset, "Training", size=160, augment=True)
    control = MGIRegionCropDataset(args.dataset, "Training", size=160, augment=True,
                                   cache_path=args.cache / "training.npy", context_padding=.30,
                                   context_size=224, box_jitter=False, jitter_seed=args.seed + 1_000_003)
    old_keys, old_losses = trace(legacy, args.classifier_checkpoint, args.seed, args.batches)
    control_keys, control_losses = trace(control, args.classifier_checkpoint, args.seed, args.batches)
    relative = [abs(a-b)/max(abs(a), 1e-12) for a, b in zip(old_losses, control_losses)]
    report = {
        "status": "completed", "device": "cpu", "source_labels_modified": False,
        "test_split_used": False, "seed": args.seed, "batches": args.batches,
        "batch_index_hashes_identical": old_keys == control_keys,
        "first_50_batch_index_hashes": old_keys,
        "mean_relative_initial_loss_difference": float(np.mean(relative)),
        "max_relative_initial_loss_difference": float(np.max(relative)),
        "direct_path_losses": old_losses, "context_control_losses": control_losses,
        "notes": ["Losses are same-initialization forward-pass traces, not a competing training run.",
                  "Both datasets use the same seeded sampler and augmentation streams."],
    }
    (output / "compatibility_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if "losses" not in key and "hashes" not in key}, indent=2))
    return report


def parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[3]
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dataset", type=Path, default=root / "datasets/prepared/project_dataset/gingivitis_clean_v1/cleaned/Dataset")
    value.add_argument("--cache", type=Path, required=True)
    value.add_argument("--classifier-checkpoint", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--seed", type=int, default=42); value.add_argument("--batches", type=int, default=50)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
