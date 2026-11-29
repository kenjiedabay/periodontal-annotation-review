#!/usr/bin/env python
"""Read-only heatmap probe for one saved Perio-KPT CV checkpoint.

Runs fold 0 / seed 42 by default on its validation crops and an equal-size,
deterministic sample of augmentation-off training crops.  It never trains or
loads holdout image IDs.  ``--numpy-only`` runs the label audit, mean-shape
baseline, and saved-prediction width check without loading a checkpoint/GPU.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

import train_perio_kpt_cv as cv
from app.perio_kpt_landmarks.cv_data import CVPerioCropDataset
from app.perio_kpt_landmarks.schema import LANDMARK_INDEX, LANDMARK_NAMES, TOOTH_CLASSES

KEY_NAMES = ("CEJ-m", "CEJ-d", "BL-m", "BL-d")
KEY_INDICES = tuple(LANDMARK_INDEX[name] for name in KEY_NAMES)


def root_scale(points: np.ndarray, available: np.ndarray, class_id: int) -> float | None:
    lengths = []
    for surface in cv.RBL_SURFACES:
        cej, _, apex = cv.rbl_indices(class_id, surface)
        if available[cej] and available[apex]:
            value = float(np.linalg.norm(points[apex] - points[cej]))
            if value >= cv.MIN_ROOT_PIXELS:
                lengths.append(value)
    return float(np.mean(lengths)) if lengths else None


def _summary(values: list[float]) -> dict:
    values = np.asarray(values, dtype=float)
    return {"n": int(values.size), "mean": float(values.mean()) if values.size else None,
            "median": float(np.median(values)) if values.size else None,
            "p95": float(np.quantile(values, .95)) if values.size else None}


def label_audit(dataset) -> dict:
    invalid, available = [], {name: 0 for name in KEY_NAMES}
    for index in range(len(dataset)):
        sample = dataset[index]
        content = sample["valid_content"].numpy().astype(bool)
        points, visible = sample["points"].numpy(), sample["availability"].numpy().astype(bool)
        for landmark in KEY_INDICES:
            if not visible[landmark]:
                continue
            available[LANDMARK_NAMES[landmark]] += 1
            x, y = np.rint(points[landmark]).astype(int)
            if not (0 <= x < content.shape[1] and 0 <= y < content.shape[0] and content[y, x]):
                invalid.append({"record_id": sample["record_id"], "landmark": LANDMARK_NAMES[landmark]})
    return {"objects": len(dataset), "visible_key_landmarks": available, "key_landmarks_outside_valid_content": invalid}


def mean_shape_baseline(train, validation) -> dict:
    sums = np.zeros((len(LANDMARK_NAMES), 2), dtype=float); counts = np.zeros(len(LANDMARK_NAMES), dtype=int)
    for index in range(len(train)):
        sample = train[index]; points, available = sample["points"].numpy(), sample["availability"].numpy().astype(bool)
        for landmark in KEY_INDICES:
            if available[landmark]:
                sums[landmark] += points[landmark]; counts[landmark] += 1
    mean = np.divide(sums, counts[:, None], out=np.full_like(sums, np.nan), where=counts[:, None] > 0)
    errors = {name: [] for name in KEY_NAMES}
    for index in range(len(validation)):
        sample = validation[index]; points, available = sample["points"].numpy(), sample["availability"].numpy().astype(bool)
        scale = root_scale(points, available, int(sample["class_id"]))
        if not scale:
            continue
        for landmark in KEY_INDICES:
            if available[landmark] and np.isfinite(mean[landmark]).all():
                errors[LANDMARK_NAMES[landmark]].append(float(np.linalg.norm(mean[landmark] - points[landmark]) / scale))
    return {"definition": "per-landmark mean crop coordinate from sampled augmentation-off training objects",
            "mean_points_xy": {LANDMARK_NAMES[i]: mean[i].tolist() for i in KEY_INDICES},
            "validation_nme_root": {name: _summary(values) for name, values in errors.items()}}


def width_check(rows: list[dict]) -> dict:
    output = {}
    for name, left, right in (("CEJ", 0, 3), ("BL", 1, 4)):
        truth, predicted = [], []
        for row in rows:
            if row["avail"][left] and row["avail"][right]:
                truth.append(float(np.linalg.norm(row["target"][left] - row["target"][right])))
                predicted.append(float(np.linalg.norm(row["prediction"][left] - row["prediction"][right])))
        truth, predicted = np.asarray(truth), np.asarray(predicted)
        slope = float(np.polyfit(truth, predicted, 1)[0]) if len(truth) >= 2 and np.ptp(truth) else None
        corr = float(np.corrcoef(truth, predicted)[0, 1]) if len(truth) >= 2 and np.ptp(truth) and np.ptp(predicted) else None
        output[name] = {"n": int(len(truth)), "true_width_px": _summary(truth.tolist()),
                        "predicted_width_px": _summary(predicted.tolist()), "predicted_on_true_slope": slope,
                        "pearson_r": corr}
    return output


def preflight(train, validation, saved_rows: list[dict]) -> dict:
    return {"label_audit": {"train": label_audit(train), "validation": label_audit(validation)},
            "mean_shape_baseline": mean_shape_baseline(train, validation),
            "predicted_vs_true_width_saved_validation": width_check(saved_rows)}


def channel_probe(probability: np.ndarray, valid: np.ndarray, target: np.ndarray, scale: float | None, radius: int) -> dict:
    values = np.where(valid, probability, -np.inf)
    first = int(np.argmax(values)); py, px = np.unravel_index(first, values.shape); peak = float(probability[py, px])
    yy, xx = np.ogrid[:values.shape[0], :values.shape[1]]
    suppressed = values.copy(); suppressed[(xx - px) ** 2 + (yy - py) ** 2 <= radius ** 2] = -np.inf
    second = int(np.argmax(suppressed)); sy, sx = np.unravel_index(second, values.shape)
    local = valid & ((xx - px) ** 2 + (yy - py) ** 2 <= radius ** 2)
    weights = np.where(local, probability, 0.0); total = float(weights.sum())
    centroid = np.array([(weights * xx).sum() / total, (weights * yy).sum() / total]) if total > 0 else np.array([px, py], float)
    global_weights = np.where(valid, probability, 0.0); global_total = float(global_weights.sum())
    mx, my = (float((global_weights * xx).sum() / global_total), float((global_weights * yy).sum() / global_total))
    spread_x = float(np.sqrt((global_weights * (xx - mx) ** 2).sum() / global_total))
    spread_y = float(np.sqrt((global_weights * (yy - my) ** 2).sum() / global_total))
    tx, ty = target; gx, gy = np.rint(target).astype(int)
    gt_value = float(probability[np.clip(gy, 0, probability.shape[0] - 1), np.clip(gx, 0, probability.shape[1] - 1)])
    def error(point):
        pixels = float(np.linalg.norm(np.asarray(point) - target))
        return {"pixels": pixels, "root_lengths": pixels / scale if scale else None}
    return {"peak_probability": peak, "peak_xy": [int(px), int(py)],
            "second_peak_probability": float(probability[sy, sx]), "second_peak_xy": [int(sx), int(sy)],
            "local_centroid_xy": centroid.tolist(), "spread_sd_xy": [spread_x, spread_y],
            "ground_truth_probability_nearest": gt_value, "argmax_error": error([px, py]),
            "centroid_error": error(centroid), "second_peak_error": error([sx, sy])}


def overlay(sample: dict, probabilities: np.ndarray, rows: list[dict], destination: Path) -> None:
    gray = (sample["image"][0].numpy() * 255).clip(0, 255).astype(np.uint8); points = sample["points"].numpy()
    tiles = []
    for row in rows:
        index = LANDMARK_INDEX[row["landmark"]]; heat = cv2.applyColorMap((probabilities[index] * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        tile = cv2.addWeighted(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), .60, heat, .40, 0)
        tx, ty = np.rint(points[index]).astype(int); ax, ay = row["peak_xy"]; sx, sy = row["second_peak_xy"]
        cv2.circle(tile, (tx, ty), 4, (0, 220, 0), -1); cv2.drawMarker(tile, (ax, ay), (0, 0, 255), cv2.MARKER_CROSS, 10, 1)
        cv2.drawMarker(tile, (sx, sy), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 8, 1); cv2.putText(tile, row["landmark"], (6, 16), 0, .45, (255, 255, 255), 1)
        tiles.append(tile)
    destination.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(destination), np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:]))))


def main() -> int:
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=root / "artifacts/perio-kpt-landmarks/gate1/five_fold_manifest.json")
    parser.add_argument("--run", type=Path, default=root / "artifacts/perio-kpt-landmarks/cv/v1-5fold-3seed-2026-10-31")
    parser.add_argument("--numpy-only", action="store_true"); parser.add_argument("--radius", type=int, default=15)
    args = parser.parse_args()
    if args.output.exists() and (args.output / "heatmap_probe.json").exists():
        raise FileExistsError(f"heatmap result already exists: {args.output}")
    manifest = json.loads(args.manifest.read_text()); fold = next(item for item in manifest["folds"] if item["fold"] == 0)
    validation = CVPerioCropDataset(args.manifest, fold["validation_image_ids"], 256, TOOTH_CLASSES, augment=False)
    train_all = CVPerioCropDataset(args.manifest, fold["train_image_ids"], 256, TOOTH_CLASSES, augment=False)
    indices = np.random.default_rng(42).choice(len(train_all), size=len(validation), replace=False)
    train = [train_all[int(i)] for i in sorted(indices)]
    # Lightweight list adapter lets the same CPU preflight work on a deterministic train subset.
    class Samples:
        def __init__(self, samples): self.samples = samples
        def __len__(self): return len(self.samples)
        def __getitem__(self, index): return self.samples[index]
    saved = json.loads("[]")
    import pickle
    saved = pickle.loads((args.run / "fold0_seed42" / "val_rows.pkl").read_bytes())["rows"]
    report = {"scope": "fold 0 seed 42; validation plus equal-size augmentation-off training sample; no training; no holdout",
              "checkpoint": str(args.run / "fold0_seed42" / "best.pt"), "preflight": preflight(Samples(train), validation, saved)}
    args.output.mkdir(parents=True, exist_ok=True)
    if args.numpy_only:
        (args.output / "preflight.json").write_text(json.dumps(report, indent=2)); print(json.dumps(report, indent=2)); return 0
    import torch
    from app.perio_kpt_landmarks.model import PerioLandmarkNet
    payload = torch.load(args.run / "fold0_seed42" / "best.pt", map_location="cpu", weights_only=False)
    model = PerioLandmarkNet(11); model.load_state_dict(payload["model_state_dict"]); device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); model.to(device).eval()
    rows, visuals = [], []
    for split, dataset in (("validation", validation), ("train_sample", Samples(train))):
        for sample in dataset:
            image = sample["image"].unsqueeze(0).to(device); content = sample["valid_content"].numpy().astype(bool)
            with torch.inference_mode(): probabilities = model(image).float().sigmoid()[0].cpu().numpy()
            points, available = sample["points"].numpy(), sample["availability"].numpy().astype(bool); scale = root_scale(points, available, int(sample["class_id"]))
            object_rows = []
            for landmark in KEY_INDICES:
                if available[landmark]:
                    item = {"split": split, "record_id": sample["record_id"], "class_id": int(sample["class_id"]), "landmark": LANDMARK_NAMES[landmark]}
                    item.update(channel_probe(probabilities[landmark], content, points[landmark], scale, args.radius)); rows.append(item); object_rows.append(item)
            if split == "validation" and object_rows:
                visuals.append((max(r["argmax_error"]["root_lengths"] or 0 for r in object_rows), sample, probabilities, object_rows))
    failures = sorted((v for v in visuals if v[0] > .3), key=lambda v: -v[0])[:12]
    used = {v[1]["record_id"] for v in failures}; successes = sorted((v for v in visuals if v[1]["record_id"] not in used), key=lambda v: v[0])[:12]
    selected = []
    for kind, entries in (("failure", failures), ("success", successes)):
        for number, (_, sample, probabilities, object_rows) in enumerate(entries, 1):
            path = args.output / "overlays" / f"{kind}_{number:02d}_{sample['record_id'].replace(':', '_')}.png"; overlay(sample, probabilities, object_rows, path)
            selected.append({"kind": kind, "record_id": sample["record_id"], "max_argmax_error_root_lengths": max(r["argmax_error"]["root_lengths"] or 0 for r in object_rows), "overlay": str(path.name)})
    with (args.output / "heatmap_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in rows for key in row})); writer.writeheader(); writer.writerows(rows)
    report.update({"device": str(device), "radius_pixels": args.radius, "rows": rows, "overlay_selection": selected})
    (args.output / "heatmap_probe.json").write_text(json.dumps(report, indent=2)); print(json.dumps({"objects": {"validation": len(validation), "train_sample": len(train)}, "channels": len(rows), "overlays": len(selected), "output": str(args.output)}, indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
