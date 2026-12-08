#!/usr/bin/env python3
"""Train a Validation-selected paired CNN on synthetic DenPAR image edits.

The target is the generator's ``abs_delta_px`` field.  This study does not
predict clinical periodontal progression, untreated change, or treatment
response.  It excludes all DenPAR Testing rows from loading, training,
selection, and written predictions.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch import nn
from torch.utils.data import DataLoader, Dataset

from train_denpar_synthetic_change_ridge import (
    DATASET_STATUS,
    MODEL_VERSION as RIDGE_VERSION,
    TARGET_NAME,
    load_pairs,
    records_for,
    validate_partitioning,
)


MODEL_VERSION = "denpar-synthetic-paired-change-siamese-cnn-v1"
RIDGE_MAE_PIXELS = 27.4628
IMPROVEMENT_THRESHOLD = 0.10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("datasets/sources/denpar_periodontitis_longitudinal_synthetic"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts") / MODEL_VERSION)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=10,
        help="Stop after this many consecutive epochs without a Validation-MAE improvement.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--focus-change-crop",
        action="store_true",
        help="Use a paired, difference-derived crop before CNN encoding (synthetic paired-image experiment only).",
    )
    parser.add_argument("--crop-size", type=int, default=32)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolved(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if root.resolve() not in path.parents or not path.is_file():
        raise FileNotFoundError(path)
    return path


class PairedSyntheticDenpar(Dataset):
    def __init__(self, rows: list[dict[str, str]], root: Path, size: int, target_mean: float, target_std: float, focus_change_crop: bool, crop_size: int):
        self.rows, self.root, self.size = rows, root, size
        self.target_mean, self.target_std = target_mean, target_std
        self.focus_change_crop, self.crop_size = focus_change_crop, crop_size

    def __len__(self) -> int:
        return len(self.rows)

    def _image(self, relative: str) -> np.ndarray:
        with Image.open(resolved(self.root, relative)) as image:
            image = image.convert("L").resize((self.size, self.size), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.float32) / 255.0

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        row = self.rows[index]
        baseline = self._image(row["baseline_file"])
        followup = self._image(row["followup_file"])
        if self.focus_change_crop:
            baseline, followup = self._change_focused_crop(baseline, followup)
        # The third channel explicitly represents paired change, not a future forecast.
        image = np.stack((baseline, followup, followup - baseline), axis=0)
        target = (float(row["abs_delta_px"]) - self.target_mean) / self.target_std
        return torch.from_numpy(image), torch.tensor(target, dtype=torch.float32), index

    def _change_focused_crop(self, baseline: np.ndarray, followup: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Select the highest mean absolute-difference cell, then enlarge its context."""
        difference = np.abs(followup - baseline)
        grid = 8
        block = self.size // grid
        scores = difference.reshape(grid, block, grid, block).mean(axis=(1, 3))
        cell_y, cell_x = np.unravel_index(np.argmax(scores), scores.shape)
        center_y = cell_y * block + block // 2
        center_x = cell_x * block + block // 2
        half = self.crop_size // 2
        pad = half
        padded_baseline = np.pad(baseline, pad, mode="reflect")
        padded_followup = np.pad(followup, pad, mode="reflect")
        crop_baseline = padded_baseline[center_y:center_y + 2 * half, center_x:center_x + 2 * half]
        crop_followup = padded_followup[center_y:center_y + 2 * half, center_x:center_x + 2 * half]
        def resize(array: np.ndarray) -> np.ndarray:
            image = Image.fromarray(np.clip(array * 255, 0, 255).astype(np.uint8))
            return np.asarray(image.resize((self.size, self.size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        return resize(crop_baseline), resize(crop_followup)


class SiameseChangeRegressor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.BatchNorm2d(24), nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.BatchNorm2d(48), nn.ReLU(inplace=True),
            nn.Conv2d(48, 96, 3, stride=2, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.Conv2d(96, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128, 64), nn.ReLU(inplace=True), nn.Linear(64, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(images)).squeeze(1)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, mean: float, std: float) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    targets, predictions = [], []
    with torch.no_grad():
        for images, target, _ in loader:
            estimate = model(images.to(device)).cpu().numpy() * std + mean
            predictions.extend(estimate.tolist())
            targets.extend((target.numpy() * std + mean).tolist())
    return np.asarray(targets), np.asarray(predictions)


def metric_summary(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {
        "mae_pixels": round(float(mean_absolute_error(target, prediction)), 4),
        "rmse_pixels": round(float(mean_squared_error(target, prediction) ** 0.5), 4),
    }


def main() -> int:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {args.output_dir}")
    if (
        args.epochs < 1
        or args.early_stopping_patience < 1
        or args.batch_size < 1
        or args.size < 32
        or args.crop_size < 16
        or args.crop_size > args.size
        or args.crop_size % 2
        or args.learning_rate <= 0
    ):
        raise ValueError("invalid training arguments")
    set_seed(args.seed)
    # Windows CPU oversubscription made the initial run impractically slow.
    # Four threads are enough for this small fixed-size baseline.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    rows, pairs_sha256 = load_pairs(args.source_dir)
    training, validation = records_for(rows, "Training"), records_for(rows, "Validation")
    validate_partitioning(training, validation)
    # Deliberately only count Testing rows; their image paths are never opened.
    testing_count = len(records_for(rows, "Testing"))
    train_values = np.asarray([float(row["abs_delta_px"]) for row in training], dtype=np.float32)
    target_mean, target_std = float(train_values.mean()), float(train_values.std())
    if target_std == 0:
        raise ValueError("training targets have zero variance")
    train_set = PairedSyntheticDenpar(training, args.source_dir, args.size, target_mean, target_std, args.focus_change_crop, args.crop_size)
    validation_set = PairedSyntheticDenpar(validation, args.source_dir, args.size, target_mean, target_std, args.focus_change_crop, args.crop_size)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    validation_loader = DataLoader(validation_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    model = SiameseChangeRegressor().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()
    args.output_dir.mkdir(parents=True)
    history: list[dict[str, float | int]] = []
    best_mae, best_epoch, stale_epochs = float("inf"), 0, 0
    checkpoint_path = args.output_dir / "best_checkpoint.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_total, count = 0.0, 0
        for images, target, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(images.to(device))
            loss = loss_fn(prediction, target.to(device))
            loss.backward()
            optimizer.step()
            loss_total += float(loss.item()) * len(images)
            count += len(images)
        validation_target, validation_prediction = evaluate(model, validation_loader, device, target_mean, target_std)
        validation_metrics = metric_summary(validation_target, validation_prediction)
        entry = {"epoch": epoch, "train_smooth_l1": round(loss_total / count, 6), **validation_metrics}
        history.append(entry)
        if validation_metrics["mae_pixels"] < best_mae:
            best_mae, best_epoch = validation_metrics["mae_pixels"], epoch
            stale_epochs = 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "target_mean": target_mean, "target_std": target_std, "size": args.size}, checkpoint_path)
        else:
            stale_epochs += 1
        print(json.dumps(entry), flush=True)
        if stale_epochs >= args.early_stopping_patience:
            print(
                json.dumps({
                    "early_stopping": "triggered",
                    "epoch": epoch,
                    "best_epoch": best_epoch,
                    "patience": args.early_stopping_patience,
                }),
                flush=True,
            )
            break
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    validation_target, validation_prediction = evaluate(model, validation_loader, device, target_mean, target_std)
    selected_metrics = metric_summary(validation_target, validation_prediction)
    threshold_mae = round(RIDGE_MAE_PIXELS * (1 - IMPROVEMENT_THRESHOLD), 4)
    meets_threshold = selected_metrics["mae_pixels"] <= threshold_mae
    with (args.output_dir / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ("pair_id", "baseline_id", "sev_from", "sev_to", "target_simulated_abs_delta_px", "predicted_simulated_abs_delta_px", "record_provenance", "evaluation_status")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row, estimate in zip(validation, validation_prediction):
            writer.writerow({
                "pair_id": row["pair_id"], "baseline_id": row["baseline_id"], "sev_from": row["sev_from"], "sev_to": row["sev_to"],
                "target_simulated_abs_delta_px": row["abs_delta_px"], "predicted_simulated_abs_delta_px": f"{float(estimate):.4f}",
                "record_provenance": "SYNTHETIC_PSEUDO_LONGITUDINAL", "evaluation_status": "SYNTHETIC_DEMONSTRATION_ONLY",
            })
    report = {
        "model_version": MODEL_VERSION,
        "model_status": "SYNTHETIC_DEMONSTRATION_ONLY",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset_status": DATASET_STATUS,
        "source_pairs_csv_sha256": pairs_sha256,
        "task": "paired image regression of generated bone-level drop",
        "input": "baseline image + synthetic follow-up image; not a baseline-only forecast",
        "target": TARGET_NAME,
        "architecture": "three-channel paired-change CNN (baseline, follow-up, signed difference)",
        "configuration": {"max_epochs": args.epochs, "early_stopping_patience": args.early_stopping_patience, "epochs_completed": len(history), "batch_size": args.batch_size, "size": args.size, "focused_change_crop": args.focus_change_crop, "crop_size": args.crop_size if args.focus_change_crop else None, "seed": args.seed, "learning_rate": args.learning_rate, "device": str(device)},
        "partitioning": {"training_pairs": len(training), "validation_pairs": len(validation), "testing_pairs_untouched": testing_count, "grouping_key": "baseline_id"},
        "selection": {"best_validation_epoch": best_epoch, "selected_validation_metrics": selected_metrics, "ridge_baseline_mae_pixels": RIDGE_MAE_PIXELS, "precommitted_improvement_threshold": f"at least {int(IMPROVEMENT_THRESHOLD * 100)} percent (MAE <= {threshold_mae} pixels)", "threshold_met": meets_threshold, "decision": "CANDIDATE_FOR_SYNTHETIC_FOLLOWUP" if meets_threshold else "RETAIN_RIDGE_BASELINE"},
        "epoch_history": history,
        "interpretation": "This measures only recovery of procedural synthetic edits. It is not clinical progression, prognosis, treatment response, diagnosis, or validation.",
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["selection"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
