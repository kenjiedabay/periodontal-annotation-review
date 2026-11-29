"""One-epoch isolated smoke test for the two-stage gingivitis design."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from app.perio_kpt_landmarks.thermal import ThermalMonitor
from .dataset import collate_detection
from .train import move_target, validate_frozen_manifest
from .two_stage import (
    GingivaRegionDetectionDataset,
    MGIRegionCropDataset,
    OrdinalMGIClassifier,
    balanced_focal_ordinal_loss,
    create_region_detector,
    effective_class_weights,
)


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def fixed_crop_indices(dataset: MGIRegionCropDataset, per_grade: int = 2) -> list[int]:
    chosen = []
    for grade in range(5):
        grade_indices = [index for index, record in enumerate(dataset.records) if record.grade == grade]
        chosen.extend(grade_indices[:per_grade])
    return chosen


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024*1024): value.update(chunk)
    return value.hexdigest()


def run(args) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; refusing accidental CPU training")
    seed_all(args.seed)
    # Keep pretrained-weight access offline and inside the project workspace.
    torch.hub.set_dir(str(args.torch_cache.resolve() / "hub"))
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    manifest_hash = validate_frozen_manifest(args.dataset, args.split_manifest)
    device = torch.device("cuda:0")
    monitor = ThermalMonitor(output / "gpu_telemetry.csv", 72, 65, 78, 30, 2)
    started = time.perf_counter(); monitor.start()
    detector_losses, classifier_losses = [], []
    try:
        detector_data = Subset(GingivaRegionDetectionDataset(args.dataset, "Training", augment=False), range(4))
        detector_loader = DataLoader(detector_data, batch_size=1, shuffle=False, num_workers=0,
                                     collate_fn=collate_detection)
        detector = create_region_detector(True, 512, 768).to(device).train()
        detector_optimizer = torch.optim.SGD(detector.parameters(), lr=0.0025, momentum=0.9, weight_decay=5e-4)
        detector_scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
        for images, targets in detector_loader:
            if not monitor.wait_if_hot(): raise RuntimeError("thermal_stop")
            images = [image.to(device) for image in images]
            targets = [move_target(target, device) for target in targets]
            detector_optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss = sum(detector(images, targets).values())
            if not torch.isfinite(loss): raise FloatingPointError("non-finite detector loss")
            detector_scaler.scale(loss).backward(); detector_scaler.unscale_(detector_optimizer)
            if not all(torch.isfinite(p.grad).all() for p in detector.parameters() if p.grad is not None):
                raise FloatingPointError("non-finite detector gradient")
            detector_scaler.step(detector_optimizer); detector_scaler.update()
            detector_losses.append(float(loss.detach())); time.sleep(0.1)
        detector_state = {key: value.detach().cpu() for key, value in detector.state_dict().items()}
        detector_optimizer_state = detector_optimizer.state_dict()
        del detector; torch.cuda.empty_cache()

        full_crops = MGIRegionCropDataset(args.dataset, "Training", size=160, augment=False)
        crop_data = Subset(full_crops, fixed_crop_indices(full_crops, 2))
        crop_loader = DataLoader(crop_data, batch_size=5, shuffle=False, num_workers=0)
        classifier = OrdinalMGIClassifier(True, args.classifier_backbone).to(device).train()
        classifier_optimizer = torch.optim.AdamW(classifier.parameters(), lr=1e-4, weight_decay=1e-4)
        classifier_scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
        class_weights = effective_class_weights(full_crops.class_counts()).to(device)
        predictions, truths = [], []
        for images, grades, _ in crop_loader:
            if not monitor.wait_if_hot(): raise RuntimeError("thermal_stop")
            images, grades = images.to(device), grades.to(device)
            classifier_optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                values = classifier(images)
                loss, _ = balanced_focal_ordinal_loss(values, grades, class_weights)
            if not torch.isfinite(loss): raise FloatingPointError("non-finite classifier loss")
            classifier_scaler.scale(loss).backward(); classifier_scaler.unscale_(classifier_optimizer)
            if not all(torch.isfinite(p.grad).all() for p in classifier.parameters() if p.grad is not None):
                raise FloatingPointError("non-finite classifier gradient")
            classifier_scaler.step(classifier_optimizer); classifier_scaler.update()
            classifier_losses.append(float(loss.detach()))
            predictions.extend(classifier.decode(values).detach().cpu().tolist()); truths.extend(grades.cpu().tolist())
        classifier_state = {key: value.detach().cpu() for key, value in classifier.state_dict().items()}
        classifier_optimizer_state = classifier_optimizer.state_dict()
    finally:
        monitor.close()

    config = {"experiment": "gingivitis_two_stage_v5_smoke", "seed": args.seed,
              "source_labels_modified": False, "detector_classes": ["background", "gingival_region"],
              "classifier_classes": ["MGI0", "MGI1", "MGI2", "MGI3", "MGI4"],
              "classifier_loss": "effective-number-balanced focal CE + 0.25 cumulative ordinal BCE",
              "detector_samples": 4, "classifier_crops": len(crop_data), "epochs": 1,
              "classifier_backbone": args.classifier_backbone,
              "split_manifest_sha256": manifest_hash, "test_split_used": False}
    payload = {"config": config, "detector_state": detector_state,
               "classifier_state": classifier_state, "detector_optimizer_state": detector_optimizer_state,
               "classifier_optimizer_state": classifier_optimizer_state,
               "detector_loss": float(np.mean(detector_losses)),
               "classifier_loss": float(np.mean(classifier_losses))}
    checkpoint = output / "smoke.pt"; torch.save(payload, checkpoint)
    restored = torch.load(checkpoint, map_location="cpu", weights_only=False)
    detector_reload = create_region_detector(False, 512, 768); detector_reload.load_state_dict(restored["detector_state"], strict=True)
    classifier_reload = OrdinalMGIClassifier(False, args.classifier_backbone); classifier_reload.load_state_dict(restored["classifier_state"], strict=True)
    report = {"status": "passed", **config, "detector_loss": payload["detector_loss"],
              "classifier_loss": payload["classifier_loss"],
              "tiny_classifier_accuracy": sum(a == b for a, b in zip(predictions, truths))/len(truths),
              "checkpoint_reload": True, "checkpoint_sha256": digest(checkpoint),
              "max_temperature_c": monitor.maximum_temperature,
              "max_vram_mib": monitor.maximum_memory_mib, "thermal_events": monitor.events,
              "runtime_seconds": time.perf_counter()-started}
    (output / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "smoke.pt.sha256").write_text(report["checkpoint_sha256"]+"  smoke.pt\n", encoding="utf-8")
    print(json.dumps(report, indent=2)); return report


def parser():
    root = Path(__file__).resolve().parents[3]; value = argparse.ArgumentParser()
    value.add_argument("--dataset", type=Path, default=root / "datasets/prepared/project_dataset/gingivitis_clean_v1/cleaned/Dataset")
    value.add_argument("--split-manifest", type=Path, default=root / "artifacts/gingivitis-image-level-split-v2/split_manifest.csv")
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--torch-cache", type=Path, default=root / ".torch-cache")
    value.add_argument("--classifier-backbone", choices=("resnet18", "efficientnet_b0"), default="resnet18")
    value.add_argument("--seed", type=int, default=42)
    return value


if __name__ == "__main__": run(parser().parse_args())
