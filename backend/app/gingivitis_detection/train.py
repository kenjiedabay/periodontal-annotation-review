from __future__ import annotations
#train.py/gingivitis_detection
import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from app.perio_kpt_landmarks.thermal import ThermalMonitor
from .dataset import GingivitisDetectionDataset, balanced_sampler, collate_detection
from .metrics import detection_metrics
from .model import create_model
from .ordinal import install_ordinal_loss


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024): digest.update(chunk)
    return digest.hexdigest()


def move_target(target, device):
    return {key: (value.to(device) if isinstance(value, torch.Tensor) else value) for key, value in target.items()}


def validate_frozen_manifest(dataset: Path, manifest: Path) -> str:
    """Fail closed if the frozen image-level split no longer matches the dataset view."""
    with manifest.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {(row["frozen_split"], row["image_id"]): row for row in rows}
    actual = {
        (split, path.stem)
        for split in ("Training", "Validation", "Test")
        for path in (dataset / split / "Images").glob("*.jpg")
    }
    if set(expected) != actual:
        missing = sorted(set(expected) - actual)[:5]
        unexpected = sorted(actual - set(expected))[:5]
        raise ValueError(f"Frozen split mismatch; missing={missing}, unexpected={unexpected}")
    for (split, image_id), row in expected.items():
        image = dataset / split / "Images" / f"{image_id}.jpg"
        label = dataset / split / "Labels" / f"{image_id}.txt"
        if sha256(image) != row["image_sha256"] or sha256(label) != row["label_sha256"]:
            raise ValueError(f"Frozen source hash mismatch: {split}:{image_id}")
    return sha256(manifest)


def run(args) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; refusing an accidental CPU training run")
    seed_all(args.seed)
    install_ordinal_loss(args.ordinal_weight)
    output = args.output.resolve()
    if args.resume:
        output.mkdir(parents=True, exist_ok=True)
    else:
        output.mkdir(parents=True, exist_ok=False)
    manifest_hash = validate_frozen_manifest(args.dataset, args.split_manifest)
    device = torch.device("cuda:0")
    train_data = GingivitisDetectionDataset(args.dataset, "Training", args.decode_max_side, augment=args.augment)
    val_data = GingivitisDetectionDataset(args.dataset, "Validation", args.decode_max_side)
    if args.smoke:
        train_data = Subset(train_data, list(range(min(args.smoke_train_samples, len(train_data)))))
        val_data = Subset(val_data, list(range(min(args.smoke_val_samples, len(val_data)))))
    generator = torch.Generator().manual_seed(args.seed)
    loader_args = dict(batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate_detection,
                       pin_memory=True, persistent_workers=args.workers > 0)
    sampler = None if args.smoke or not args.balanced_sampling else balanced_sampler(train_data, generator)
    train_loader = DataLoader(train_data, shuffle=args.smoke or not args.balanced_sampling, sampler=sampler, generator=generator, **loader_args)
    val_loader = DataLoader(val_data, shuffle=False, **loader_args)
    model = create_model(pretrained=True, min_size=args.min_size, max_size=args.max_size).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=True, init_scale=128.0)
    monitor = ThermalMonitor(output / "gpu_telemetry.csv", args.pause_c, args.resume_c, args.stop_c, 30, 2)
    config = vars(args).copy(); config["dataset"] = str(args.dataset.resolve()); config["output"] = str(output)
    config["split_manifest"] = str(args.split_manifest.resolve()); config["split_manifest_sha256"] = manifest_hash
    (output / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    history, started, thermal_stop, best_score, stale, start_epoch = [], time.perf_counter(), False, -1.0, 0, 1
    if args.resume:
        resume_path = args.resume.resolve()
        resume = torch.load(resume_path, map_location=device, weights_only=False)
        saved_config = resume["config"]
        immutable = ("dataset", "batch_size", "accumulation", "workers", "seed", "min_size", "max_size",
                     "decode_max_side", "lr", "pause_c", "resume_c", "stop_c", "ordinal_weight", "augment",
                     "balanced_sampling", "split_manifest_sha256",
                     "selection_metric")
        for key in immutable:
            current = str(config[key]) if key == "dataset" else config[key]
            saved = str(saved_config[key]) if key == "dataset" else saved_config[key]
            if current != saved:
                raise ValueError(f"Resume configuration mismatch for {key}: {current!r} != {saved!r}")
        model.load_state_dict(resume["model_state"], strict=True)
        optimizer.load_state_dict(resume["optimizer_state"])
        scaler.load_state_dict(resume["scaler_state"])
        random.setstate(resume["python_rng"]); np.random.set_state(resume["numpy_rng"])
        torch.set_rng_state(resume["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([state.cpu() for state in resume["cuda_rng"]])
        generator.set_state(resume["loader_generator"].cpu())
        history = resume["history"]
        start_epoch = int(resume["epoch"]) + 1
        best_score = max(item["validation"][args.selection_metric] for item in history)
        best_index = max(range(len(history)), key=lambda index: history[index]["validation"][args.selection_metric])
        stale = len(history) - best_index - 1
    monitor.start()
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            model.train(); optimizer.zero_grad(set_to_none=True); losses = []
            for step, (images, targets) in enumerate(train_loader, start=1):
                if not monitor.wait_if_hot(): thermal_stop = True; break
                images = [image.to(device, non_blocking=True) for image in images]
                targets = [move_target(target, device) for target in targets]
                with torch.amp.autocast("cuda", enabled=True):
                    components = model(images, targets)
                    loss = sum(components.values()) / args.accumulation
                if not torch.isfinite(loss): raise FloatingPointError("Non-finite training loss")
                scaler.scale(loss).backward()
                if step % args.accumulation == 0 or step == len(train_loader):
                    scaler.unscale_(optimizer)
                    if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                        raise FloatingPointError("Non-finite gradient")
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                    scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
                losses.append(float(loss.detach()) * args.accumulation)
                time.sleep(args.batch_cooldown)
            if thermal_stop: break
            model.train(); val_losses = []
            with torch.no_grad():
                for images, targets in val_loader:
                    if not monitor.wait_if_hot(): thermal_stop = True; break
                    images = [image.to(device, non_blocking=True) for image in images]
                    targets = [move_target(target, device) for target in targets]
                    with torch.amp.autocast("cuda", enabled=True): total = sum(model(images, targets).values())
                    if not torch.isfinite(total): raise FloatingPointError("Non-finite validation loss")
                    val_losses.append(float(total))
            model.eval(); predictions = []
            with torch.no_grad():
                for images, targets in val_loader:
                    if not monitor.wait_if_hot(): thermal_stop = True; break
                    outputs = model([image.to(device, non_blocking=True) for image in images])
                    for output_item, target in zip(outputs, targets):
                        predictions.append({"pred_boxes": output_item["boxes"].cpu(), "pred_labels": output_item["labels"].cpu(),
                                            "pred_scores": output_item["scores"].cpu(), "gt_boxes": target["boxes"].cpu(),
                                            "gt_labels": target["labels"].cpu()})
            metrics = detection_metrics(predictions)
            entry = {"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_loss": float(np.mean(val_losses)),
                     "validation": metrics}
            history.append(entry)
            payload = {"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                       "scaler_state": scaler.state_dict(), "config": config, "history": history, "thermal_stop": thermal_stop,
                       "python_rng": random.getstate(), "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                       "cuda_rng": torch.cuda.get_rng_state_all(), "loader_generator": generator.get_state()}
            torch.save(payload, output / "latest.pt")
            score = metrics[args.selection_metric]
            if score > best_score + args.min_delta:
                best_score, stale = score, 0
                torch.save(payload, output / "best.pt")
            else:
                stale += 1
            print(json.dumps({"epoch": epoch, "train_loss": entry["train_loss"], "validation_loss": entry["validation_loss"],
                              "map50": metrics["map50"], "map50_95": metrics["map50_95"], "macro_f1": metrics["macro_f1"]}), flush=True)
            if stale >= args.patience: break
            if thermal_stop: break
    finally:
        monitor.close()
    checkpoint = output / ("latest.pt" if thermal_stop else "best.pt")
    checkpoint_hash = sha256(checkpoint); (output / f"{checkpoint.name}.sha256").write_text(checkpoint_hash + f"  {checkpoint.name}\n")
    restored = create_model(pretrained=False, min_size=args.min_size, max_size=args.max_size)
    restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state"], strict=True)
    report = {"status": "thermal_stop" if thermal_stop else "completed", "history": history,
              "checkpoint_reload": True, "selected_checkpoint": checkpoint.name, "checkpoint_sha256": checkpoint_hash,
              "best_epoch": max(history, key=lambda item: item["validation"][args.selection_metric])["epoch"] if history else None,
              "selection_metric": args.selection_metric,
              "max_temperature_c": monitor.maximum_temperature, "max_vram_mib": monitor.maximum_memory_mib,
              "thermal_events": monitor.events, "runtime_seconds": time.perf_counter() - started,
              "test_split_used": False, "research_prototype": True}
    (output / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2)); return report


def parser():
    root = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=root / "dataset/gingivitis_clean_v1/cleaned/Dataset")
    p.add_argument("--split-manifest", type=Path, default=root / "artifacts/gingivitis-image-level-split-v2/split_manifest.csv")
    p.add_argument("--output", type=Path, required=True); p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=1); p.add_argument("--accumulation", type=int, default=2)
    p.add_argument("--workers", type=int, default=2); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-size", type=int, default=512); p.add_argument("--max-size", type=int, default=768)
    p.add_argument("--decode-max-side", type=int, default=1024)
    p.add_argument("--lr", type=float, default=0.0025); p.add_argument("--batch-cooldown", type=float, default=0.1)
    p.add_argument("--pause-c", type=int, default=72); p.add_argument("--resume-c", type=int, default=65)
    p.add_argument("--stop-c", type=int, default=78); p.add_argument("--smoke", action="store_true")
    p.add_argument("--patience", type=int, default=3); p.add_argument("--min-delta", type=float, default=1e-4)
    p.add_argument("--ordinal-weight", type=float, default=0.0,
                   help="Auxiliary expected-MGI-rank Smooth-L1 weight; zero is the categorical baseline")
    p.add_argument("--augment", action="store_true",
                   help="Use conservative horizontal flip, colour jitter, and occasional blur on training only")
    p.add_argument("--balanced-sampling", action=argparse.BooleanOptionalAction, default=True,
                   help="Use image-level class-balanced sampling for full training runs")
    p.add_argument("--selection-metric", choices=("macro_f1", "map50_95"), default="macro_f1",
                   help="Validation metric used for best-checkpoint selection and early stopping")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--smoke-train-samples", type=int, default=8); p.add_argument("--smoke-val-samples", type=int, default=4)
    return p


if __name__ == "__main__": run(parser().parse_args())
