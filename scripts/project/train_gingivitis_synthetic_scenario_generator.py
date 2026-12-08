#!/usr/bin/env python3
"""Train a synthetic-only gingivitis education scenario image generator.

This intentionally is not an MGI classifier, prognosis model, or treatment
response model.  Its two directions reconstruct the paired synthetic edit:
real baseline -> synthetic worsening and synthetic worsening -> real baseline.
The latter is labelled "lower inflammation" rather than recovery.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.gingivitis_synthetic_model import ScenarioGenerator
SOURCE = ROOT / "datasets" / "sources" / "gingivitis_longitudinal_synthetic"
PAIR_CSV = SOURCE / "pairs.csv"
DEFAULT_OUTPUT = ROOT / "artifacts" / "gingivitis-synthetic-scenario-generator-v1"


@dataclass(frozen=True)
class SplitRow:
    pair_id: str
    baseline_id: str
    baseline_file: str
    followup_file: str
    split: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_grouped_split(rows: list[dict[str, str]], seed: int) -> list[SplitRow]:
    """Assign each baseline image to exactly one split (70/15/15)."""
    groups = sorted({row["baseline_id"] for row in rows})
    rng = random.Random(seed)
    rng.shuffle(groups)
    train_end, val_end = round(len(groups) * 0.70), round(len(groups) * 0.85)
    assignment = {
        group: "Training" if index < train_end else "Validation" if index < val_end else "HeldOut"
        for index, group in enumerate(groups)
    }
    return [
        SplitRow(row["pair_id"], row["baseline_id"], row["baseline_file"], row["followup_file"], assignment[row["baseline_id"]])
        for row in rows
    ]


class ScenarioPairs(Dataset):
    def __init__(self, rows: list[SplitRow], size: tuple[int, int]) -> None:
        self.items = [(row, 1.0) for row in rows] + [(row, 0.0) for row in rows]
        self.size = size

    def __len__(self) -> int:
        return len(self.items)

    def _read(self, relative_path: str) -> np.ndarray:
        with Image.open(SOURCE / relative_path) as image:
            resized = image.convert("RGB").resize(self.size, Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row, worsening = self.items[index]
        source_file, target_file = (row.baseline_file, row.followup_file) if worsening else (row.followup_file, row.baseline_file)
        source = self._read(source_file)
        condition = np.full((1, source.shape[1], source.shape[2]), worsening, dtype=np.float32)
        return torch.from_numpy(np.concatenate([source, condition])), torch.from_numpy(self._read(target_file))


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for source, target in loader:
            value = nn.functional.l1_loss(model(source.to(device)), target.to(device), reduction="sum")
            total += float(value.item())
            count += int(target.numel())
    return total / max(count, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=160)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--allow-cpu", action="store_true", help="Permit slow CPU training when CUDA is unavailable.")
    args = parser.parse_args()
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA is unavailable. Run on the local GPU, or pass --allow-cpu only for a smoke test.")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {args.output}")
    if not PAIR_CSV.is_file():
        raise FileNotFoundError(PAIR_CSV)

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    rows = list(csv.DictReader(PAIR_CSV.open(encoding="utf-8", newline="")))
    split_rows = make_grouped_split(rows, args.seed)
    train_rows = [row for row in split_rows if row.split == "Training"]
    validation_rows = [row for row in split_rows if row.split == "Validation"]
    heldout_rows = [row for row in split_rows if row.split == "HeldOut"]
    if {row.baseline_id for row in train_rows} & {row.baseline_id for row in validation_rows}:
        raise RuntimeError("baseline_id leakage between Training and Validation")

    args.output.mkdir(parents=True)
    (args.output / "split_manifest.json").write_text(json.dumps([asdict(row) for row in split_rows], indent=2) + "\n", encoding="utf-8")
    metadata = {
        "status": "SYNTHETIC_EDUCATION_ONLY",
        "task": "paired synthetic appearance editing, not prognosis or treatment-response prediction",
        "scenarios": {"1": "worsening_inflammation", "0": "lower_inflammation_reference"},
        "source": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
        "source_pairs_sha256": sha256_file(PAIR_CSV),
        "image_size": [args.width, args.height],
        "seed": args.seed,
        "counts": {"source_pairs": len(rows), "training_pairs": len(train_rows), "validation_pairs": len(validation_rows), "heldout_pairs_untouched": len(heldout_rows)},
        "limitations": [
            "All source images depict gingivitis; severity labels are relative redness tertiles.",
            "The lower-inflammation direction reverses a synthetic edit and is not evidence of patient recovery.",
            "Generated outputs require expert visual review before any patient-facing use.",
        ],
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ScenarioGenerator().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    size = (args.width, args.height)
    train_loader = DataLoader(ScenarioPairs(train_rows, size), batch_size=args.batch_size, shuffle=True, num_workers=0)
    validation_loader = DataLoader(ScenarioPairs(validation_rows, size), batch_size=args.batch_size, shuffle=False, num_workers=0)
    best, stale, history = float("inf"), 0, []
    for epoch in range(1, args.epochs + 1):
        model.train(); train_total, train_count = 0.0, 0
        for source, target in train_loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(source.to(device))
            loss = nn.functional.l1_loss(prediction, target.to(device))
            loss.backward(); optimizer.step()
            train_total += float(loss.item()) * len(source); train_count += len(source)
        validation_l1 = evaluate(model, validation_loader, device)
        record = {"epoch": epoch, "training_l1": train_total / max(train_count, 1), "validation_l1": validation_l1}
        history.append(record); print(json.dumps(record), flush=True)
        if validation_l1 < best:
            best, stale = validation_l1, 0
            torch.save({"state_dict": model.state_dict(), "metadata": metadata}, args.output / "best.pt")
        else:
            stale += 1
        if stale >= args.patience:
            break
    metadata.update({"device": str(device), "best_validation_l1": best, "epochs_completed": len(history), "history": history, "heldout_evaluated": False})
    (args.output / "report.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
