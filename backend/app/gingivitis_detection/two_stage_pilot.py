"""Controlled frozen-split pilot for the two-stage gingivitis v5 design."""
from __future__ import annotations
#two_stage_pilot.py/gingivitis_detection 
import argparse
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from app.perio_kpt_landmarks.thermal import ThermalMonitor
from .dataset import GingivitisDetectionDataset, collate_detection
from .metrics import detection_metrics
from .model import create_model
from .train import move_target, validate_frozen_manifest
from .two_stage import (GingivaRegionDetectionDataset, MGIRegionCropDataset,
                        OrdinalMGIClassifier, balanced_focal_ordinal_loss,
                        create_region_detector, effective_class_weights)


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024*1024): value.update(chunk)
    return value.hexdigest()


def classification_metrics(truth: list[int], prediction: list[int]) -> dict:
    matrix = np.zeros((5, 5), dtype=np.int64)
    for actual, proposed in zip(truth, prediction): matrix[actual, proposed] += 1
    per_class, f1s = {}, []
    for grade in range(5):
        tp = int(matrix[grade, grade]); fp = int(matrix[:, grade].sum()-tp); fn = int(matrix[grade].sum()-tp)
        precision = tp/(tp+fp) if tp+fp else 0.0; recall = tp/(tp+fn) if tp+fn else 0.0
        f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
        per_class[f"MGI{grade}"] = {"precision": precision, "recall": recall, "f1": f1,
                                    "support": int(matrix[grade].sum())}
        f1s.append(f1)
    return {"accuracy": float(np.trace(matrix)/max(1, matrix.sum())),
            "macro_f1": float(np.mean(f1s)),
            "mean_absolute_grade_error": float(np.mean(np.abs(np.asarray(truth)-np.asarray(prediction)))),
            "per_class": per_class, "confusion_matrix_rows_truth": matrix.tolist()}


def region_metrics(samples: list[dict], score_threshold: float) -> dict:
    collapsed = [{**sample, "gt_labels": torch.ones(len(sample["gt_boxes"]), dtype=torch.long),
                  "pred_labels": torch.ones(len(sample["pred_boxes"]), dtype=torch.long)} for sample in samples]
    return detection_metrics(collapsed, class_ids=range(1, 2), score_threshold=score_threshold)


@torch.no_grad()
def detector_predictions(model, loader, device, monitor) -> list[dict]:
    model.eval(); samples = []
    for images, targets in loader:
        if not monitor.wait_if_hot(): raise RuntimeError("thermal_stop")
        outputs = model([image.to(device, non_blocking=True) for image in images])
        for output, target in zip(outputs, targets):
            samples.append({"source_id": target["source_id"], "gt_boxes": target["boxes"].cpu(),
                            "gt_labels": target.get("mgi_grades", target["labels"]).cpu()+1,
                            "pred_boxes": output["boxes"].cpu(), "pred_scores": output["scores"].cpu(),
                            "pred_labels": output["labels"].cpu()})
    return samples


def select_region_threshold(samples: list[dict]) -> tuple[float, dict, list[dict]]:
    rows = []
    for threshold in (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
        metrics = region_metrics(samples, threshold)
        rows.append({"threshold": threshold, **metrics})
    selected = max(rows, key=lambda row: (row["macro_f1"], row["per_class"]["1"]["precision"]))
    return float(selected["threshold"]), selected, rows


@torch.no_grad()
def evaluate_classifier(model, loader, device, monitor) -> dict:
    model.eval(); truth, prediction = [], []
    for images, grades, _ in loader:
        if not monitor.wait_if_hot(): raise RuntimeError("thermal_stop")
        output = model(images.to(device, non_blocking=True))
        truth.extend(grades.tolist()); prediction.extend(model.decode(output).cpu().tolist())
    return classification_metrics(truth, prediction)


def crop_predictions(image: torch.Tensor, boxes: torch.Tensor, size: int = 160,
                     padding: float = 0.10) -> torch.Tensor:
    _, height, width = image.shape; crops = []
    for raw in boxes:
        x1, y1, x2, y2 = (float(value) for value in raw)
        pad_x, pad_y = (x2-x1)*padding, (y2-y1)*padding
        left, top = max(0, int(x1-pad_x)), max(0, int(y1-pad_y))
        right, bottom = min(width, int(np.ceil(x2+pad_x))), min(height, int(np.ceil(y2+pad_y)))
        if right <= left or bottom <= top: continue
        crop = image[:, top:bottom, left:right].unsqueeze(0)
        crops.append(F.interpolate(crop, (size, size), mode="bilinear", align_corners=False)[0])
    return torch.stack(crops) if crops else torch.empty((0, 3, size, size), dtype=image.dtype)


@torch.no_grad()
def connected_evaluation(detector, classifier, loader, device, monitor, threshold: float) -> dict:
    detector.eval(); classifier.eval(); samples = []
    for images, targets in loader:
        if not monitor.wait_if_hot(): raise RuntimeError("thermal_stop")
        outputs = detector([image.to(device, non_blocking=True) for image in images])
        for image, target, output in zip(images, targets, outputs):
            keep = output["scores"].cpu() >= threshold
            boxes, scores = output["boxes"].cpu()[keep], output["scores"].cpu()[keep]
            crops = crop_predictions(image, boxes)
            if len(crops):
                values = classifier(crops.to(device, non_blocking=True))
                labels = classifier.decode(values).cpu()+1
            else: labels = torch.empty(0, dtype=torch.long)
            samples.append({"source_id": target["source_id"], "gt_boxes": target["boxes"].cpu(),
                            "gt_labels": target["mgi_grades"].cpu()+1, "pred_boxes": boxes,
                            "pred_labels": labels, "pred_scores": scores})
    return detection_metrics(samples, score_threshold=0.0)


@torch.no_grad()
def legacy_region_evaluation(checkpoint: Path, loader, device, monitor, threshold: float) -> dict:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = payload["config"]
    model = create_model(False, config["min_size"], config["max_size"])
    model.load_state_dict(payload["model_state"], strict=True); model.to(device).eval()
    samples = []
    for images, targets in loader:
        if not monitor.wait_if_hot(): raise RuntimeError("thermal_stop")
        outputs = model([image.to(device, non_blocking=True) for image in images])
        for output, target in zip(outputs, targets):
            samples.append({"gt_boxes": target["boxes"].cpu(), "gt_labels": target["labels"].cpu(),
                            "pred_boxes": output["boxes"].cpu(), "pred_labels": output["labels"].cpu(),
                            "pred_scores": output["scores"].cpu()})
    result = region_metrics(samples, threshold); del model; torch.cuda.empty_cache(); return result


def run(args) -> dict:
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required; refusing accidental CPU pilot")
    seed_all(args.seed); torch.hub.set_dir(str(args.torch_cache.resolve()/"hub"))
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    manifest_hash = validate_frozen_manifest(args.dataset, args.split_manifest)
    config = vars(args).copy(); config.update({"dataset": str(args.dataset.resolve()),
        "split_manifest": str(args.split_manifest.resolve()), "split_manifest_sha256": manifest_hash,
        "architecture": f"class-agnostic Faster R-CNN + {args.classifier_backbone} dual-head ordinal classifier",
        "classifier_backbone": args.classifier_backbone,
        "test_split_used": False, "source_labels_modified": False})
    (output/"config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    device = torch.device("cuda:0"); generator = torch.Generator().manual_seed(args.seed)
    monitor = ThermalMonitor(output/"gpu_telemetry.csv", 72, 65, 78, 30, 2); monitor.start()
    started = time.perf_counter(); detector_history, classifier_history = [], []
    loader_args = {"num_workers": args.workers, "pin_memory": True,
                   "persistent_workers": args.workers > 0,
                   "timeout": 120 if args.workers > 0 else 0}
    train_regions = GingivaRegionDetectionDataset(args.dataset, "Training", augment=True)
    val_regions = GingivaRegionDetectionDataset(args.dataset, "Validation")
    train_region_loader = DataLoader(train_regions, batch_size=1, shuffle=True, generator=generator,
                                     collate_fn=collate_detection, **loader_args)
    val_region_loader = DataLoader(val_regions, batch_size=1, shuffle=False,
                                   collate_fn=collate_detection, **loader_args)
    try:
        detector = create_region_detector(args.detector_checkpoint is None, 512, 768).to(device)
        optimizer = torch.optim.SGD(detector.parameters(), lr=0.0025, momentum=0.9, weight_decay=5e-4)
        scaler = torch.amp.GradScaler("cuda", init_scale=128.0); best, stale = -1.0, 0
        if args.detector_checkpoint is not None:
            source_detector = args.detector_checkpoint.resolve()
            best_detector = torch.load(source_detector, map_location=device, weights_only=False)
            detector.load_state_dict(best_detector["model_state"], strict=True)
            detector_history = list(best_detector.get("history", []))
            shutil.copy2(source_detector, output/"detector_best.pt")
            shutil.copy2(source_detector, output/"detector_latest.pt")
            config["reused_detector_checkpoint"] = str(source_detector)
            config["reused_detector_sha256"] = sha256(source_detector)
            (output/"config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
        detector_epochs = [] if args.detector_checkpoint is not None else range(1, args.detector_epochs+1)
        for epoch in detector_epochs:
            detector.train(); losses = []
            for images, targets in train_region_loader:
                if not monitor.wait_if_hot(): raise RuntimeError("thermal_stop")
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    loss = sum(detector([image.to(device) for image in images],
                                        [move_target(target, device) for target in targets]).values())
                if not torch.isfinite(loss): raise FloatingPointError("non-finite detector loss")
                scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                if not all(torch.isfinite(p.grad).all() for p in detector.parameters() if p.grad is not None):
                    raise FloatingPointError("non-finite detector gradient")
                torch.nn.utils.clip_grad_norm_(detector.parameters(), 10); scaler.step(optimizer); scaler.update()
                losses.append(float(loss.detach())); time.sleep(args.cooldown)
            samples = detector_predictions(detector, val_region_loader, device, monitor)
            threshold, metrics, sweep = select_region_threshold(samples)
            row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "threshold": threshold,
                   "region_precision": metrics["per_class"]["1"]["precision"],
                   "region_recall": metrics["per_class"]["1"]["recall"], "region_f1": metrics["macro_f1"]}
            detector_history.append(row); print(json.dumps({"stage": "detector", **row}), flush=True)
            state = {"epoch": epoch, "model_state": detector.state_dict(), "optimizer_state": optimizer.state_dict(),
                     "scaler_state": scaler.state_dict(), "history": detector_history, "threshold": threshold,
                     "threshold_sweep": sweep, "config": config}
            torch.save(state, output/"detector_latest.pt")
            if metrics["macro_f1"] > best+1e-4:
                best, stale = metrics["macro_f1"], 0; torch.save(state, output/"detector_best.pt")
            else: stale += 1
            if stale >= args.patience: break
        best_detector = torch.load(output/"detector_best.pt", map_location=device, weights_only=False)
        detector.load_state_dict(best_detector["model_state"], strict=True)

        # Paired experiments may explicitly share this immutable cache so cache
        # construction/interpolation cannot become a hidden treatment effect.
        cache_dir = (args.classifier_crop_cache_dir.resolve()
                     if args.classifier_crop_cache_dir is not None else output/"crop_cache")
        train_crops = MGIRegionCropDataset(
            args.dataset, "Training", size=160, augment=True, cache_path=cache_dir/"training.npy",
            context_padding=args.classifier_context_padding,
            context_size=args.classifier_context_size,
            box_jitter=args.classifier_box_jitter,
            jitter_center_fraction=args.classifier_jitter_center_fraction,
            jitter_scale_fraction=args.classifier_jitter_scale_fraction,
            # Isolated from model/sampler/global augmentation draws for paired arms.
            jitter_seed=args.seed + 1_000_003,
        )
        val_crops = MGIRegionCropDataset(args.dataset, "Validation", size=160,
                                         cache_path=cache_dir/"validation.npy")
        train_crops.build_cache(); val_crops.build_cache()
        # Persist the shared-cache identity and frozen detector policy in every
        # arm's own provenance record before classifier fitting begins.
        config["fixed_detector_threshold"] = float(best_detector["threshold"])
        config["crop_cache"] = {
            "directory": str(cache_dir.resolve()),
            "training_metadata_sha256": sha256(train_crops.cache_metadata_path),
            "validation_metadata_sha256": sha256(val_crops.cache_metadata_path),
            "training_context_padding": args.classifier_context_padding,
            "training_context_size": args.classifier_context_size,
        }
        (output/"config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
        crop_sampler = train_crops.balanced_sampler(generator) if args.classifier_balanced_sampling else None
        train_crop_loader = DataLoader(
            train_crops,
            batch_size=args.classifier_batch,
            shuffle=crop_sampler is None,
            sampler=crop_sampler,
            generator=generator,
            **loader_args,
        )
        val_crop_loader = DataLoader(val_crops, batch_size=args.classifier_batch, shuffle=False, **loader_args)
        classifier = OrdinalMGIClassifier(True, args.classifier_backbone).to(device)
        warm_start_payload = None
        if args.classifier_initial_checkpoint is not None and args.classifier_backbone_initial_checkpoint is not None:
            raise ValueError("Choose either a full classifier warm-start or an auxiliary backbone warm-start, not both")
        if args.classifier_backbone_initial_checkpoint is not None:
            source_backbone = args.classifier_backbone_initial_checkpoint.resolve()
            if not source_backbone.is_file():
                raise FileNotFoundError(source_backbone)
            backbone_payload = torch.load(source_backbone, map_location="cpu", weights_only=False)
            source_config = backbone_payload.get("config", {})
            if source_config.get("task") != "MIO three-class whole-image encoder pretraining":
                raise ValueError("Auxiliary backbone checkpoint is not an MIO pretraining checkpoint")
            classifier.backbone.load_state_dict(backbone_payload["backbone_state"], strict=True)
            config["classifier_backbone_warm_start_checkpoint"] = str(source_backbone)
            config["classifier_backbone_warm_start_sha256"] = sha256(source_backbone)
            config["classifier_backbone_warm_start_task"] = source_config["task"]
            (output/"config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
        if args.classifier_initial_checkpoint is not None:
            source_classifier = args.classifier_initial_checkpoint.resolve()
            if not source_classifier.is_file():
                raise FileNotFoundError(source_classifier)
            warm_start_payload = torch.load(source_classifier, map_location=device, weights_only=False)
            source_config = warm_start_payload.get("config", {})
            source_backbone = source_config.get("classifier_backbone")
            if source_backbone is not None and source_backbone != args.classifier_backbone:
                raise ValueError(
                    f"Classifier warm-start backbone mismatch: {source_backbone!r} != {args.classifier_backbone!r}"
                )
            if source_config.get("test_split_used") is True or source_config.get("source_labels_modified") is True:
                raise ValueError("Classifier warm-start checkpoint does not meet the frozen-evaluation provenance gate")
            source_manifest = source_config.get("split_manifest_sha256")
            if source_manifest is not None and source_manifest != manifest_hash:
                raise ValueError("Classifier warm-start checkpoint was trained against a different split manifest")
            classifier.load_state_dict(warm_start_payload["model_state"], strict=True)
            config["classifier_warm_start_checkpoint"] = str(source_classifier)
            config["classifier_warm_start_sha256"] = sha256(source_classifier)
            config["classifier_warm_start_optimizer_reused"] = False
            (output/"config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
        classifier_optimizer = torch.optim.AdamW(classifier.parameters(), lr=1e-4, weight_decay=1e-4)
        classifier_scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
        # Use either balanced sampling or effective-number loss weights as the
        # primary imbalance control. Combining both would over-emphasize MGI0.
        weights = (torch.ones(5) if args.classifier_balanced_sampling
                   else effective_class_weights(train_crops.class_counts())).to(device)
        best, stale = -1.0, 0
        if warm_start_payload is not None:
            initial_metrics = evaluate_classifier(classifier, val_crop_loader, device, monitor)
            classifier_history.append({"epoch": 0, "train_loss": None,
                                       "accuracy": initial_metrics["accuracy"], "macro_f1": initial_metrics["macro_f1"],
                                       "grade_mae": initial_metrics["mean_absolute_grade_error"], "warm_start": True})
            initial_state = {"epoch": 0, "model_state": classifier.state_dict(),
                             "optimizer_state": classifier_optimizer.state_dict(), "scaler_state": classifier_scaler.state_dict(),
                             "history": classifier_history, "validation": initial_metrics, "config": config}
            torch.save(initial_state, output/"classifier_initial.pt")
            # The amendment keeps the incumbent as evidence but makes it
            # ineligible for best-checkpoint selection and patience.
            if not args.classifier_select_trained_epochs_only:
                torch.save(initial_state, output/"classifier_best.pt")
                best = initial_metrics["macro_f1"]
            print(json.dumps({"stage": "classifier", "epoch": 0, "warm_start": True,
                              "accuracy": initial_metrics["accuracy"], "macro_f1": best,
                              "grade_mae": initial_metrics["mean_absolute_grade_error"]}), flush=True)
        for epoch in range(1, args.classifier_epochs+1):
            classifier.train(); losses = []
            for images, grades, _ in train_crop_loader:
                if not monitor.wait_if_hot(): raise RuntimeError("thermal_stop")
                images, grades = images.to(device, non_blocking=True), grades.to(device, non_blocking=True)
                classifier_optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    values = classifier(images); loss, _ = balanced_focal_ordinal_loss(values, grades, weights)
                if not torch.isfinite(loss): raise FloatingPointError("non-finite classifier loss")
                classifier_scaler.scale(loss).backward(); classifier_scaler.unscale_(classifier_optimizer)
                if not all(torch.isfinite(p.grad).all() for p in classifier.parameters() if p.grad is not None):
                    raise FloatingPointError("non-finite classifier gradient")
                classifier_scaler.step(classifier_optimizer); classifier_scaler.update()
                losses.append(float(loss.detach())); time.sleep(args.cooldown/2)
            metrics = evaluate_classifier(classifier, val_crop_loader, device, monitor)
            row = {"epoch": epoch, "train_loss": float(np.mean(losses)),
                   "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                   "grade_mae": metrics["mean_absolute_grade_error"]}
            classifier_history.append(row); print(json.dumps({"stage": "classifier", **row}), flush=True)
            state = {"epoch": epoch, "model_state": classifier.state_dict(),
                     "optimizer_state": classifier_optimizer.state_dict(), "scaler_state": classifier_scaler.state_dict(),
                     "history": classifier_history, "validation": metrics, "config": config}
            torch.save(state, output/"classifier_latest.pt")
            if metrics["macro_f1"] > best+1e-4:
                best, stale = metrics["macro_f1"], 0; torch.save(state, output/"classifier_best.pt")
            else: stale += 1
            if stale >= args.patience: break
        best_classifier = torch.load(output/"classifier_best.pt", map_location=device, weights_only=False)
        classifier.load_state_dict(best_classifier["model_state"], strict=True)
        classifier_metrics = best_classifier["validation"]
        connected = connected_evaluation(detector, classifier, val_region_loader, device, monitor,
                                         float(best_detector["threshold"]))
        legacy_report = json.loads(args.legacy_analysis.read_text(encoding="utf-8"))
        legacy_macro_f1 = float(legacy_report["selected_metrics"]["macro_f1"])
        legacy_threshold = float(legacy_report["selected_global_threshold"])
        legacy_region = legacy_region_evaluation(args.legacy_checkpoint, val_region_loader, device, monitor,
                                                 legacy_threshold)
        detector_recall = float(best_detector["threshold_sweep"][[x["threshold"] for x in best_detector["threshold_sweep"]].index(best_detector["threshold"])]["per_class"]["1"]["recall"])
        legacy_recall = float(legacy_region["per_class"]["1"]["recall"])
        gate = {"region_recall_improved": detector_recall > legacy_recall,
                "macro_f1_improved": connected["macro_f1"] > legacy_macro_f1}
        gate["promote_to_frontend"] = all(gate.values())
    finally:
        monitor.close()
    for name in ("detector_best.pt", "classifier_best.pt"):
        (output/f"{name}.sha256").write_text(sha256(output/name)+f"  {name}\n", encoding="utf-8")
    (output/"config.json.sha256").write_text(sha256(output/"config.json")+"  config.json\n", encoding="utf-8")
    # Strict reload verification on CPU.
    restored_detector = create_region_detector(False, 512, 768)
    restored_detector.load_state_dict(torch.load(output/"detector_best.pt", map_location="cpu", weights_only=False)["model_state"], strict=True)
    restored_classifier = OrdinalMGIClassifier(False, args.classifier_backbone)
    restored_classifier.load_state_dict(torch.load(output/"classifier_best.pt", map_location="cpu", weights_only=False)["model_state"], strict=True)
    report = {"status": "completed", "detector_history": detector_history,
              "classifier_history": classifier_history,
              "best_detector": {"epoch": best_detector["epoch"], "threshold": best_detector["threshold"],
                                "region_recall": detector_recall},
              "best_classifier": {"epoch": best_classifier["epoch"], "metrics": classifier_metrics},
              "connected_validation": connected,
              "legacy_frontend": {"macro_f1": legacy_macro_f1, "region_recall": legacy_recall,
                                  "threshold": legacy_threshold},
              "promotion_gate": gate, "checkpoint_reload": True,
              "max_temperature_c": monitor.maximum_temperature,
              "max_vram_mib": monitor.maximum_memory_mib, "thermal_events": monitor.events,
              "runtime_seconds": time.perf_counter()-started, "test_split_used": False,
              "source_labels_modified": False}
    (output/"pilot_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"best_detector": report["best_detector"], "best_classifier": report["best_classifier"],
                      "connected_macro_f1": connected["macro_f1"], "legacy": report["legacy_frontend"],
                      "promotion_gate": gate, "thermal": {"max_temperature_c": monitor.maximum_temperature,
                      "max_vram_mib": monitor.maximum_memory_mib, "events": monitor.events},
                      "runtime_seconds": report["runtime_seconds"]}, indent=2))
    return report


def parser():
    root = Path(__file__).resolve().parents[3]; value = argparse.ArgumentParser()
    value.add_argument("--dataset", type=Path, default=root/"datasets/prepared/project_dataset/gingivitis_clean_v1/cleaned/Dataset")
    value.add_argument("--split-manifest", type=Path, default=root/"artifacts/gingivitis-image-level-split-v2/split_manifest.csv")
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--torch-cache", type=Path, default=root/".torch-cache")
    value.add_argument("--legacy-checkpoint", type=Path, default=root/"artifacts/gingivitis-detection/pilot-20260930-01/best.pt")
    value.add_argument("--legacy-analysis", type=Path, default=root/"artifacts/gingivitis-detection/pilot-20260930-01/validation_analysis_v1/analysis_report.json")
    value.add_argument("--detector-epochs", type=int, default=5)
    value.add_argument("--detector-checkpoint", type=Path)
    value.add_argument("--classifier-epochs", type=int, default=5)
    value.add_argument("--classifier-initial-checkpoint", type=Path,
                       help="fine-tune from a compatible classifier_best.pt; optimizer state is intentionally reset")
    value.add_argument("--classifier-select-trained-epochs-only", action="store_true",
                       help="record a warm-start epoch 0 reference but select only epoch >=1 checkpoints")
    value.add_argument("--classifier-backbone-initial-checkpoint", type=Path,
                       help="initialize only the MGI visual backbone from an audited MIO encoder checkpoint")
    value.add_argument("--classifier-batch", type=int, default=16)
    value.add_argument("--classifier-backbone", choices=("resnet18", "efficientnet_b0"), default="resnet18")
    value.add_argument("--classifier-balanced-sampling", action="store_true",
                       help="sample MGI crop classes approximately evenly; mutually exclusive in spirit with loss weighting")
    value.add_argument("--classifier-context-padding", type=float, default=0.10,
                       help="Training-only cached context padding; use the same value in paired control/jitter arms")
    value.add_argument("--classifier-context-size", type=int, default=224,
                       help="Cached context side length before resampling to the 160px classifier crop")
    value.add_argument("--classifier-crop-cache-dir", type=Path,
                       help="optional shared immutable crop-cache directory for paired control/jitter arms")
    value.add_argument("--classifier-box-jitter", action="store_true",
                       help="Jitter only Training crop geometry inside the cached context")
    value.add_argument("--classifier-jitter-center-fraction", type=float, default=0.10)
    value.add_argument("--classifier-jitter-scale-fraction", type=float, default=0.10)
    value.add_argument("--workers", type=int, default=2); value.add_argument("--seed", type=int, default=42)
    value.add_argument("--patience", type=int, default=2); value.add_argument("--cooldown", type=float, default=0.05)
    return value


if __name__ == "__main__": run(parser().parse_args())
