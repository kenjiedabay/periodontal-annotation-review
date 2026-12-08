"""Experimental MIO whole-image encoder pretraining.

MIO folder names are three whole-image classes only.  They are never converted
to MGI grades or region boxes.  The saved ``backbone_state`` can be used to
initialize, but not replace, the MGI region classifier.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import functional as TF

from app.perio_kpt_landmarks.thermal import ThermalMonitor


CLASSES = ("gingivitis", "periodontitis", "healthy")
FOLDERS = {"gingivitis": ("GINGIVITIS", "GINGIVITIS"),
           "periodontitis": ("PERIODONTITIS (1)", "PERIODONTITIS"),
           "healthy": ("SANO", "SANO")}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def build_records(root: Path, seed: int, validation_fraction: float) -> tuple[list[dict], dict]:
    records: list[dict] = []
    for label, pieces in FOLDERS.items():
        files = sorted((root / Path(*pieces)).glob("*"))
        files = [path for path in files if path.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if not files:
            raise FileNotFoundError(root / Path(*pieces))
        for path in files:
            records.append({"path": str(path.resolve()), "label": label, "sha256": digest(path)})
    by_hash: dict[str, list[dict]] = {}
    for row in records: by_hash.setdefault(row["sha256"], []).append(row)
    duplicate_groups = [rows for rows in by_hash.values() if len(rows) > 1]
    conflicting = [rows for rows in duplicate_groups if len({row["label"] for row in rows}) > 1]
    conflict_hashes = {rows[0]["sha256"] for rows in conflicting}
    retained = []
    for image_hash, rows in by_hash.items():
        if image_hash in conflict_hashes: continue
        retained.append(sorted(rows, key=lambda row: row["path"])[0])
    audit = {
        "source_files": len(records), "exact_duplicate_hashes": len(duplicate_groups),
        "cross_label_duplicate_hashes": len(conflicting),
        "same_label_duplicate_copies_excluded": sum(len(rows)-1 for rows in duplicate_groups if rows not in conflicting),
        "cross_label_files_excluded": sum(len(rows) for rows in conflicting),
        "retained_unique_files": len(retained),
        "policy": "retain one deterministic path per same-label hash; exclude every cross-label duplicate hash",
    }
    records = retained
    for label in CLASSES:
        rows = sorted((row for row in records if row["label"] == label), key=lambda row: row["sha256"])
        rng = random.Random(f"mio-v1:{seed}:{label}"); rng.shuffle(rows)
        validation_count = max(1, round(len(rows) * validation_fraction))
        for index, row in enumerate(rows): row["split"] = "Validation" if index < validation_count else "Training"
    return sorted(records, key=lambda row: (row["split"], row["label"], row["sha256"])), audit


class MIODataset(Dataset):
    def __init__(self, records: list[dict], training: bool, size: int = 224):
        self.records, self.training, self.size = records, training, size

    def __len__(self): return len(self.records)

    def __getitem__(self, index: int):
        row = self.records[index]
        with Image.open(row["path"]) as opened: image = opened.convert("RGB")
        image = TF.resize(image, [self.size, self.size], antialias=True)
        if self.training and random.random() < 0.5: image = TF.hflip(image)
        tensor = TF.normalize(TF.to_tensor(image), MEAN, STD)
        return tensor, torch.tensor(CLASSES.index(row["label"]), dtype=torch.long)


def metrics(truth: list[int], predicted: list[int]) -> dict:
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for actual, proposed in zip(truth, predicted): matrix[actual, proposed] += 1
    f1 = []
    for index in range(len(CLASSES)):
        tp = matrix[index, index]; fp = matrix[:, index].sum() - tp; fn = matrix[index, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp else 0.0; recall = tp / (tp + fn) if tp + fn else 0.0
        f1.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return {"accuracy": float(np.trace(matrix) / max(1, matrix.sum())), "macro_f1": float(np.mean(f1)),
            "confusion_matrix_rows_truth": matrix.tolist()}


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval(); truth, predicted = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device)); truth.extend(labels.tolist()); predicted.extend(logits.argmax(1).cpu().tolist())
    return metrics(truth, predicted)


def run(args) -> dict:
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required; refusing accidental CPU experiment")
    seed_all(args.seed); output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    records, duplicate_audit = build_records(args.dataset.resolve(), args.seed, args.validation_fraction)
    with (output / "mio_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("path", "label", "sha256", "split")); writer.writeheader(); writer.writerows(records)
    (output / "duplicate_audit.json").write_text(json.dumps(duplicate_audit, indent=2), encoding="utf-8")
    provenance = {"research_only": True, "task": "MIO three-class whole-image encoder pretraining",
                  "labels": list(CLASSES), "label_limit": "Folder labels are not MGI grades or region annotations.",
                  "dataset": str(args.dataset.resolve()), "seed": args.seed, "validation_fraction": args.validation_fraction,
                  "records": len(records), "duplicate_audit": duplicate_audit,
                  "training_permitted_for_mgi_grades": False}
    (output / "config.json").write_text(json.dumps({**vars(args), **provenance}, indent=2, default=str), encoding="utf-8")
    train = [row for row in records if row["split"] == "Training"]; validation = [row for row in records if row["split"] == "Validation"]
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(MIODataset(train, True), batch_size=args.batch_size, shuffle=True, generator=generator, num_workers=args.workers, pin_memory=True)
    validation_loader = DataLoader(MIODataset(validation, False), batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    device = torch.device("cuda:0"); model = resnet18(weights=ResNet18_Weights.DEFAULT).to(device)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES)).to(device)
    counts = Counter(CLASSES.index(row["label"]) for row in train)
    weights = torch.tensor([len(train) / (len(CLASSES) * counts[index]) for index in range(len(CLASSES))], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=weights); best, stale, history = -1.0, 0, []
    monitor = ThermalMonitor(output / "gpu_telemetry.csv", args.pause_c, args.resume_c, args.stop_c, 30, 2); monitor.start()
    try:
        for epoch in range(1, args.epochs + 1):
            model.train(); losses = []
            for images, labels in train_loader:
                if not monitor.wait_if_hot(): raise RuntimeError("thermal_stop")
                optimizer.zero_grad(set_to_none=True); logits = model(images.to(device)); loss = loss_fn(logits, labels.to(device))
                loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
            validation_metrics = evaluate(model, validation_loader, device)
            row = {"epoch": epoch, "train_loss": float(np.mean(losses)), **validation_metrics}; history.append(row); print(json.dumps(row), flush=True)
            state = {"epoch": epoch, "model_state": model.state_dict(),
                     "backbone_state": {key: value.cpu() for key, value in model.state_dict().items() if not key.startswith("fc.")},
                     "validation": validation_metrics, "config": provenance, "history": history}
            torch.save(state, output / "mio_encoder_latest.pt")
            if validation_metrics["macro_f1"] > best + 1e-4:
                best, stale = validation_metrics["macro_f1"], 0; torch.save(state, output / "mio_encoder_best.pt")
            else: stale += 1
            if stale >= args.patience: break
    finally:
        monitor.close()
    report = {**provenance, "best_validation_macro_f1": best, "history": history, "test_split_used": False,
              "max_temperature_c": monitor.maximum_temperature, "thermal_events": monitor.events}
    (output / "mio_pretrain_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    root = Path(__file__).resolve().parents[3]; parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=root / "MIO Dataset")
    parser.add_argument("--output", type=Path, required=True); parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5); parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4); parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42); parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--pause-c", type=int, default=72); parser.add_argument("--resume-c", type=int, default=65)
    parser.add_argument("--stop-c", type=int, default=78)
    print(json.dumps(run(parser.parse_args()), indent=2))


if __name__ == "__main__": main()
