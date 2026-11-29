#!/usr/bin/env python
"""5-fold x multi-seed cross-validation runner for the Perio-KPT landmark models.

Reuses your own code unchanged (PerioCropDataset, PerioLandmarkNet / ClassAwarePerioLandmarkNet,
balanced_masked_heatmap_loss, class_aware_loss, decode_heatmaps) and replaces what the fold-0 pilots
could not give you:

  * all 5 folds x several seeds, one fixed configuration, mean +/- SD (pilots: fold 0, seed 42 only);
  * FRESH augmentation every epoch (the dataset seeds its RNG with `seed + index`, so by default every
    sample gets the same perturbation each epoch) - done by bumping `augmentation_seed` per epoch and
    re-creating workers each epoch; optional box jitter to approximate detector noise;
  * model selection on validation landmark error NORMALISED BY ROOT LENGTH (not loss);
  * structural research metrics: NME / PCK relative to root length, RBL MAE and bias,
    unassessable rate, band agreement at 15% / 33% (accuracy, macro-F1, quadratic-weighted kappa), and a
    confidence-rejection sweep (coverage vs RBL error);
  * leakage awareness: validation images with a byte-identical twin in the training fold (e.g.
    Image92/Image96) are scored with and without;
  * a Condition-B PROXY (validation boxes randomly jittered). A real detector is still needed for the true
    Condition B (predicted boxes);
  * the 18-image holdout is touched ONLY by a separate checkpoint-only pass (--final-holdout), once (lock file);
  * resumable per (fold, seed): finished runs are skipped on restart (laptop-friendly).

Run from backend/:

  python train_perio_kpt_cv.py --output ../artifacts/perio-kpt-landmarks/cv/v1_run1 --arch v1 --amp --thermal
  python train_perio_kpt_cv.py --output ../artifacts/perio-kpt-landmarks/cv/v2_run1 --arch v2 --batch 2 --accum 2 --amp
  python train_perio_kpt_cv.py --output ... --smoke --amp           # pipeline check, NOT a result

The numpy logic (metrics, manifest helpers) is unit-tested in test_train_perio_kpt_cv.py. The torch
training path reuses your modules but has not been executed against your data: run --smoke first.
Note: v1 is not class-aware, so its RBL uses the GROUND-TRUTH root class (known-class assumption); v2 uses
its predicted class (with a ground-truth-class diagnostic).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

LANDMARKS = ("CEJ-m", "BL-m", "RL-m", "CEJ-d", "BL-d", "RL-d", "RL-c", "FA", "FBL-m", "FBL-d", "ARR")
TOOTH_CLASSES = (0, 1, 2)
RBL_SURFACES = {"mesial": (0, 1, 2), "distal": (3, 4, 5)}
BANDS = (15.0, 33.0)
MIN_ROOT_PIXELS, MAX_PROJECTION = 5.0, 1.25
REJECTION_THRESHOLDS = (0.0, 0.2, 0.3, 0.4, 0.5)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
HEADLINE = {
    "nme_root": ("landmarks", "nme_root_mean"), "pck_root_0.10": ("landmarks", "pck_root_0.10"),
    "pck_root_0.20": ("landmarks", "pck_root_0.20"), "rbl_mae_pp": ("rbl", "mae_pp"),
    "rbl_bias_pp": ("rbl", "bias_pp"), "unassessable_rate": ("rbl", "unassessable_rate"),
    "band_accuracy_all": ("bands", "accuracy_all"), "band_macro_f1": ("bands", "macro_f1"),
    "band_qwk": ("bands", "qwk_assessable"), "class_accuracy": ("class", "accuracy"),
}


# ------------------------------------------------------------------ manifest helpers
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_sources(manifest: dict, root: Path) -> list[str]:
    """Hash every image and label the manifest references. Returns a list of problems (empty = OK)."""
    problems = []
    for source in manifest["sources"]:
        for kind in ("image", "label"):
            path = Path(root) / source[f"{kind}_path"]
            if not path.is_file():
                problems.append(f"missing {kind}: {path}")
            elif sha256_file(path) != source[f"{kind}_sha256"]:
                problems.append(f"hash mismatch {kind}: {path}")
    return problems


def _hash_groups(manifest: dict) -> list[list[str]]:
    owners: dict[str, list[str]] = {}
    for source in manifest["sources"]:
        owners.setdefault(source["image_sha256"], []).append(source["image_id"])
    return [ids for ids in owners.values() if len(ids) > 1]


def leaky_validation_images(manifest: dict, fold_index: int) -> set[str]:
    """Validation images that have a byte-identical twin in the same fold's training set."""
    fold = manifest["folds"][fold_index]
    train, val = set(fold["train_image_ids"]), set(fold["validation_image_ids"])
    leaky = set()
    for ids in _hash_groups(manifest):
        for image_id in ids:
            if image_id in val and any(other in train for other in ids if other != image_id):
                leaky.add(image_id)
    return leaky


def holdout_twin_images(manifest: dict) -> set[str]:
    """Holdout images that have a byte-identical twin in the development set."""
    holdout, dev = set(manifest["holdout_image_ids"]), set(manifest["development_image_ids"])
    return {i for ids in _hash_groups(manifest) for i in ids if i in holdout and any(o in dev for o in ids)}


def jitter_box(box: tuple, magnitude: float, rng: np.random.Generator) -> tuple:
    """Shift the centre by up to +/-magnitude*size and rescale each side by up to +/-magnitude; clip to the image."""
    cx, cy, w, h = box
    if magnitude <= 0:
        return box
    dx, dy = rng.uniform(-magnitude, magnitude, 2) * (w, h)
    sw, sh = 1.0 + rng.uniform(-magnitude, magnitude, 2)
    ncx, ncy, nw, nh = cx + dx, cy + dy, w * sw, h * sh
    x1, y1, x2, y2 = max(0.0, ncx - nw / 2), max(0.0, ncy - nh / 2), min(1.0, ncx + nw / 2), min(1.0, ncy + nh / 2)
    if x2 - x1 < 1e-3 or y2 - y1 < 1e-3:
        return box
    return ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)


# ----------------------------------------------------------------------- geometry/bands
def rbl_indices(class_id: int, surface: str) -> tuple[int, int, int]:
    cej, bone, root = RBL_SURFACES[surface]
    return cej, bone, (6 if class_id == 0 else root)


def rbl_from_points(points: np.ndarray, available: np.ndarray, class_id: int, surface: str) -> dict:
    """Same gates as geometry.calculate_rbl, on (11, 2) crop-pixel arrays."""
    cej_i, bone_i, apex_i = rbl_indices(class_id, surface)
    if not (available[cej_i] and available[bone_i] and available[apex_i]):
        return {"status": "not_assessable", "reason": "missing_landmarks"}
    cej, bone, apex = (np.asarray(points[i], dtype=np.float64) for i in (cej_i, bone_i, apex_i))
    root, bone_vec = apex - cej, bone - cej
    root_length = float(np.linalg.norm(root))
    if not np.isfinite(root_length) or root_length < MIN_ROOT_PIXELS:
        return {"status": "not_assessable", "reason": "invalid_root_length"}
    bone_distance = float(np.linalg.norm(bone_vec))
    projection = float(np.dot(bone_vec, root) / root_length ** 2)
    rbl = 100.0 * bone_distance / root_length
    if not all(np.isfinite(v) for v in (bone_distance, projection, rbl)):
        return {"status": "not_assessable", "reason": "non_finite_geometry"}
    if projection < 0 or projection > MAX_PROJECTION:
        return {"status": "not_assessable", "reason": "implausible_bone_projection"}
    return {"status": "assessable", "rbl_percent": rbl, "root_length": root_length}


def band_index(rbl_percent: float) -> int:
    return 0 if rbl_percent < BANDS[0] else (1 if rbl_percent <= BANDS[1] else 2)


# ---------------------------------------------------------------------------- metrics
def make_row(record_id, true_class, pred_class, target, available, prediction, confidence, scale) -> dict:
    return {"record_id": record_id, "image_id": str(record_id).split(":")[0], "true_class": int(true_class),
            "pred_class": int(pred_class), "target": np.asarray(target, dtype=np.float64),
            "avail": np.asarray(available, dtype=bool), "prediction": np.asarray(prediction, dtype=np.float64),
            "confidence": np.asarray(confidence, dtype=np.float64), "scale": float(scale)}


def object_stats(row: dict) -> dict:
    target, avail, pred, conf = row["target"], row["avail"], row["prediction"], row["confidence"]
    surfaces, roots = {}, []
    for name in RBL_SURFACES:
        gt = rbl_from_points(target, avail, row["true_class"], name)
        cej_i, _, apex_i = rbl_indices(row["true_class"], name)
        if avail[cej_i] and avail[apex_i]:
            roots.append(float(np.linalg.norm(target[apex_i] - target[cej_i])))
        used = rbl_indices(row["pred_class"], name)
        surfaces[name] = {"gt": gt, "pred": rbl_from_points(pred, np.ones(len(LANDMARKS), bool), row["pred_class"], name),
                          "min_conf": float(min(conf[i] for i in used))}
    root_scale = float(np.mean(roots)) if roots and np.mean(roots) > 0 else None
    errors = {i: float(np.linalg.norm(pred[i] - target[i])) for i in range(len(LANDMARKS)) if avail[i]}
    return {"root_scale": root_scale, "errors": errors, "surfaces": surfaces}


def _qwk(confusion: np.ndarray) -> float:
    n, total = confusion.shape[0], confusion.sum()
    if total == 0:
        return 0.0
    i, j = np.indices((n, n))
    weights = ((i - j) ** 2) / float((n - 1) ** 2)
    expected = np.outer(confusion.sum(1), confusion.sum(0)) / total
    denominator = (weights * expected).sum()
    return 0.0 if denominator == 0 else float(1.0 - (weights * confusion).sum() / denominator)


def band_metrics(truth: np.ndarray, pred: np.ndarray) -> dict:
    """truth in {0,1,2}; pred in {0,1,2} or -1 (surface not assessable on the prediction)."""
    truth, pred = np.asarray(truth, dtype=int), np.asarray(pred, dtype=int)
    if truth.size == 0:
        return {"n": 0, "accuracy_all": None, "accuracy_assessable": None, "macro_f1": None, "qwk_assessable": None,
                "per_band_recall": None, "confusion_rows_truth": None}
    f1 = []
    for c in range(3):
        tp = int(((truth == c) & (pred == c)).sum())
        fp = int(((truth != c) & (pred == c)).sum())
        fn = int(((truth == c) & (pred != c)).sum())
        precision, recall = (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)
        f1.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    assessable = pred >= 0
    confusion = np.zeros((3, 3), dtype=int)
    for t, p in zip(truth[assessable], pred[assessable]):
        confusion[t, p] += 1
    support = np.bincount(truth, minlength=3)
    return {"n": int(truth.size), "accuracy_all": float((truth == pred).mean()),
            "accuracy_assessable": float((truth[assessable] == pred[assessable]).mean()) if assessable.any() else None,
            "macro_f1": float(np.mean(f1)), "qwk_assessable": _qwk(confusion) if assessable.any() else None,
            "per_band_recall": [float(((truth == c) & (pred == c)).sum() / support[c]) if support[c] else None for c in range(3)],
            "confusion_rows_truth": confusion.tolist(), "support": support.tolist()}


def summarize_rows(rows: list[dict], thresholds=REJECTION_THRESHOLDS) -> dict:
    nme, pck10, pck20, px_crop, px_orig = [], [], [], [], []
    per_landmark: dict[str, list[float]] = defaultdict(list)
    truth_bands, pred_bands, errors_signed, min_confs = [], [], [], []
    gt_assessable = invalid = 0
    for row in rows:
        stats = object_stats(row)
        for index, err in stats["errors"].items():
            px_crop.append(err)
            px_orig.append(err / row["scale"] if row["scale"] > 0 else np.nan)
            if stats["root_scale"]:
                rel = err / stats["root_scale"]
                nme.append(rel)
                per_landmark[LANDMARKS[index]].append(rel)
                pck10.append(rel <= 0.10)
                pck20.append(rel <= 0.20)
        for surface in stats["surfaces"].values():
            gt, pr = surface["gt"], surface["pred"]
            if gt["status"] != "assessable":
                continue
            gt_assessable += 1
            truth_bands.append(band_index(gt["rbl_percent"]))
            min_confs.append(surface["min_conf"])
            if pr["status"] == "assessable":
                pred_bands.append(band_index(pr["rbl_percent"]))
                errors_signed.append(pr["rbl_percent"] - gt["rbl_percent"])
            else:
                invalid += 1
                pred_bands.append(-1)
                errors_signed.append(np.nan)
    err = np.asarray(errors_signed, dtype=float)
    paired = ~np.isnan(err)
    sweep = []
    truth_arr, pred_arr, conf_arr = np.asarray(truth_bands, int), np.asarray(pred_bands, int), np.asarray(min_confs, float)
    for tau in thresholds:
        accepted = paired & (conf_arr >= tau)
        sweep.append({"min_confidence": tau, "coverage": float(accepted.sum() / max(1, gt_assessable)),
                      "rbl_mae_pp": float(np.abs(err[accepted]).mean()) if accepted.any() else None,
                      "band_accuracy": float((truth_arr[accepted] == pred_arr[accepted]).mean()) if accepted.any() else None})
    class_hits = [r["true_class"] == r["pred_class"] for r in rows]
    return {
        "n_objects": len(rows),
        "landmarks": {"n": len(px_crop), "mean_px_crop": float(np.mean(px_crop)) if px_crop else None,
                      "mean_px_original": float(np.nanmean(px_orig)) if px_orig else None,
                      "nme_root_mean": float(np.mean(nme)) if nme else None,
                      "pck_root_0.10": float(np.mean(pck10)) if pck10 else None,
                      "pck_root_0.20": float(np.mean(pck20)) if pck20 else None,
                      "nme_root_per_landmark": {k: float(np.mean(v)) for k, v in per_landmark.items()}},
        "rbl": {"gt_assessable_surfaces": gt_assessable, "paired_assessable": int(paired.sum()),
                "mae_pp": float(np.abs(err[paired]).mean()) if paired.any() else None,
                "rmse_pp": float(np.sqrt((err[paired] ** 2).mean())) if paired.any() else None,
                "bias_pp": float(err[paired].mean()) if paired.any() else None,
                "unassessable_rate": float(invalid / gt_assessable) if gt_assessable else None},
        "bands": band_metrics(truth_arr, pred_arr),
        "rejection_sweep": sweep,
        "class": {"accuracy": float(np.mean(class_hits)) if class_hits else None},
    }


def rbl_abs_errors_by_image(rows: list[dict]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for surface in object_stats(row)["surfaces"].values():
            if surface["gt"]["status"] == "assessable" and surface["pred"]["status"] == "assessable":
                out[row["image_id"]].append(abs(surface["pred"]["rbl_percent"] - surface["gt"]["rbl_percent"]))
    return out


def bootstrap_rbl_mae(rows: list[dict], boot: int = 1000, seed: int = 42) -> list[float] | None:
    """95% CI of RBL MAE, resampling whole IMAGES (objects of one radiograph are not independent)."""
    per_image = rbl_abs_errors_by_image(rows)
    keys = [k for k, v in per_image.items() if v]
    if not keys:
        return None
    sums = np.array([sum(per_image[k]) for k in keys])
    counts = np.array([len(per_image[k]) for k in keys])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(boot):
        pick = rng.integers(0, len(keys), len(keys))
        draws.append(sums[pick].sum() / counts[pick].sum())
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def mean_sd(values: list) -> dict | None:
    values = np.asarray([v for v in values if v is not None and not np.isnan(v)], dtype=float)
    if values.size == 0:
        return None
    return {"mean": float(values.mean()), "sd": float(values.std(ddof=1)) if values.size > 1 else 0.0, "n": int(values.size)}


def pick(summary: dict, path: tuple[str, str]):
    return summary.get(path[0], {}).get(path[1])


def aggregate_runs(summaries: list[dict]) -> dict:
    return {name: mean_sd([pick(s, path) for s in summaries]) for name, path in HEADLINE.items()}


def selection_value(summary: dict, which: str) -> float:
    value = pick(summary, HEADLINE["nme_root"] if which == "nme_root" else HEADLINE["rbl_mae_pp"])
    return float("inf") if value is None else float(value)


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


# ----------------------------------------------------------------------------- torch
def make_dataset_class():
    """PerioCropDataset + per-epoch augmentation seed + optional box jitter (reuses all project geometry)."""
    from app.perio_kpt_landmarks.cv_data import CVPerioCropDataset
    return CVPerioCropDataset


def prep(images, normalize: bool):
    if not normalize:
        return images
    mean = images.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (images - mean) / std


def predict_rows(model, loader, device, args, monitor=None, use_gt_class=False, max_batches=0) -> list[dict]:
    import torch
    from app.perio_kpt_landmarks.evaluation import decode_heatmaps
    from app.perio_kpt_landmarks.model_v2 import select_class_heatmaps
    model.eval()
    rows = []
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            if max_batches and batch_index >= max_batches:
                break
            if monitor is not None and not monitor.wait_if_hot():
                raise RuntimeError("thermal_stop")
            images = prep(batch["image"].to(device, non_blocking=True), args.imagenet_normalize)
            content = batch["valid_content"].to(device, non_blocking=True)
            true_class = batch["class_id"].to(device)
            with torch.autocast("cuda", enabled=bool(args.amp and device.type == "cuda")):
                output = model(images)
            if args.arch == "v1":
                logits, pred_class = output, true_class
            else:
                all_logits, class_logits = output
                pred_class = true_class if use_gt_class else class_logits.argmax(1)
                logits = select_class_heatmaps(all_logits, pred_class)
            points, confidence = decode_heatmaps(logits.float().sigmoid(), content)
            points, confidence = points.cpu().numpy(), confidence.cpu().numpy()
            targets, available = batch["points"].numpy(), batch["availability"].numpy() > 0.5
            scales = [float(s) for s in batch["transform"]["scale"]]
            for i, record_id in enumerate(batch["record_id"]):
                rows.append(make_row(record_id, int(true_class[i]), int(pred_class[i]), np.nan_to_num(targets[i]),
                                     available[i], points[i], confidence[i], scales[i]))
    return rows


def train_epoch(model, loader, device, args, optimizer, scaler, monitor, max_batches=0) -> float:
    import torch
    from app.perio_kpt_landmarks.auxiliary import target_guided_anatomical_consistency_loss
    from app.perio_kpt_landmarks.model import balanced_masked_heatmap_loss
    from app.perio_kpt_landmarks.model_v2 import class_aware_loss
    model.train()
    optimizer.zero_grad(set_to_none=True)
    use_amp = bool(args.amp and device.type == "cuda")
    losses = []
    total_batches = min(len(loader), max_batches) if max_batches else len(loader)
    for step, batch in enumerate(loader, 1):
        if max_batches and step > max_batches:
            break
        if monitor is not None and not monitor.wait_if_hot():
            raise RuntimeError("thermal_stop")
        images = prep(batch["image"].to(device, non_blocking=True), args.imagenet_normalize)
        targets, available = batch["target"].to(device), batch["availability"].to(device)
        content, classes, points = batch["valid_content"].to(device), batch["class_id"].to(device), batch["points"].to(device)
        with torch.autocast("cuda", enabled=use_amp):
            if args.arch == "v1":
                logits = model(images)
                channel_weights = torch.ones(logits.shape[1], device=logits.device, dtype=logits.dtype)
                # RL-m and RL-d are the least accurate annotated landmarks in the fold-0 audit.
                # This is an opt-in, bounded loss-only ablation; all other channels remain weight 1.
                root_endpoint_weight = getattr(args, "root_endpoint_weight", 1.0)
                channel_weights[2] = root_endpoint_weight
                channel_weights[5] = root_endpoint_weight
                loss, _ = balanced_masked_heatmap_loss(logits, targets, available, content,
                                                        channel_weights=channel_weights)
                if args.geometry:
                    loss = loss + target_guided_anatomical_consistency_loss(logits, points, available, classes, content)
            else:
                all_logits, class_logits = model(images)
                loss, _ = class_aware_loss(all_logits, class_logits, targets, points, available, content, classes)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        group_start = ((step - 1) // args.accum) * args.accum
        group_size = min(args.accum, total_batches - group_start)
        scaler.scale(loss / group_size).backward()
        if step % args.accum == 0 or step == total_batches or (max_batches and step == max_batches):
            scaler.unscale_(optimizer)
            if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                raise FloatingPointError("non-finite gradient")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        if args.cooldown:
            time.sleep(args.cooldown)
    return float(np.mean(losses)) if losses else float("nan")


def run_one(fold_index, seed, args, manifest, manifest_path, out_dir, device, monitor, ctx) -> dict:
    import torch
    from torch.utils.data import DataLoader
    from app.perio_kpt_landmarks.model import PerioLandmarkNet
    from app.perio_kpt_landmarks.model_v2 import ClassAwarePerioLandmarkNet
    from app.perio_kpt_landmarks.schema import TOOTH_CLASSES as PROJECT_TOOTH_CLASSES
    from app.perio_kpt_landmarks.train import DEFAULT_ENCODER, seed_everything
    Dataset = ctx["dataset_class"]
    seed_everything(seed)
    fold = manifest["folds"][fold_index]
    run_dir = out_dir / f"fold{fold_index}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    train_set = Dataset(manifest_path, fold["train_image_ids"], args.image_size, PROJECT_TOOTH_CLASSES, augment=True,
                        augmentation_seed=seed, box_jitter=args.box_jitter_train, jitter_seed=seed)
    val_set = Dataset(manifest_path, fold["validation_image_ids"], args.image_size, PROJECT_TOOTH_CLASSES)
    val_jitter = Dataset(manifest_path, fold["validation_image_ids"], args.image_size, PROJECT_TOOTH_CLASSES,
                         box_jitter=args.box_jitter_eval, jitter_seed=12345)
    generator = torch.Generator().manual_seed(seed)
    options = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=False)
    train_loader = DataLoader(train_set, shuffle=True, generator=generator, **options)   # workers re-created each epoch
    val_loader = DataLoader(val_set, shuffle=False, **options)
    model = (PerioLandmarkNet(11) if args.arch == "v1" else ClassAwarePerioLandmarkNet())
    model.load_encoder(DEFAULT_ENCODER)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(args.amp and device.type == "cuda"),
                                  init_scale=128 if args.arch == "v2" else 65536,
                                  growth_interval=1000 if args.arch == "v2" else 2000)
    max_batches, epochs = (5, 1) if args.smoke else (0, args.epochs)
    leaky = ctx["leaky"][fold_index]
    history, best, best_epoch, stale = [], float("inf"), 0, 0
    checkpoint = run_dir / "best.pt"
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, epochs + 1):
        train_set.augmentation_seed = seed + 100003 * epoch       # fresh perturbations every epoch
        train_set.epoch_offset = epoch
        loss = train_epoch(model, train_loader, device, args, optimizer, scaler, monitor, max_batches)
        rows = predict_rows(model, val_loader, device, args, monitor, max_batches=max_batches)
        summary = summarize_rows(rows)
        value = selection_value(summary, args.select)
        history.append({"epoch": epoch, "train_loss": loss, "select": args.select, "select_value": value,
                        "nme_root": pick(summary, HEADLINE["nme_root"]), "rbl_mae_pp": pick(summary, HEADLINE["rbl_mae_pp"])})
        print(f"[fold {fold_index} seed {seed}] epoch {epoch:02d} loss={loss:.4f} nme_root={history[-1]['nme_root']} "
              f"rbl_mae={history[-1]['rbl_mae_pp']}", flush=True)
        if value < best - args.min_delta:
            best, best_epoch, stale = value, epoch, 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "fold": fold_index, "seed": seed,
                        "arch": args.arch, "config": jsonable(vars(args)), "manifest_sha256": manifest.get("manifest_sha256"),
                        "input_normalization": "imagenet" if args.imagenet_normalize else "none"}, checkpoint)
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False)["model_state_dict"])
    rows = predict_rows(model, val_loader, device, args, monitor, max_batches=max_batches)
    result: dict[str, Any] = {
        "fold": fold_index, "seed": seed, "arch": args.arch, "best_epoch": best_epoch, "history": history,
        "validation": summarize_rows(rows),
        "validation_excluding_leaky_images": summarize_rows([r for r in rows if r["image_id"] not in leaky]),
        "leaky_validation_images": sorted(leaky),
        "validation_rbl_mae_ci95_by_image": bootstrap_rbl_mae(rows, args.bootstrap, seed) if args.bootstrap else None,
        "condition_b_proxy_box_jitter": {"magnitude": args.box_jitter_eval,
                                         "validation": summarize_rows(predict_rows(model, DataLoader(val_jitter, shuffle=False, **options),
                                                                                    device, args, monitor, max_batches=max_batches))},
        "smoke": bool(args.smoke), "runtime_seconds": time.perf_counter() - started,
        "peak_vram_mib": torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == "cuda" else None,
    }
    if args.arch == "v2":
        result["validation_with_gt_class_diagnostic"] = summarize_rows(
            predict_rows(model, val_loader, device, args, monitor, use_gt_class=True, max_batches=max_batches))
    (run_dir / "result.json").write_text(json.dumps(jsonable(result), indent=2), encoding="utf-8")
    return result


def evaluate_holdout(args, manifest, manifest_path, out_dir, device, monitor, ctx) -> dict:
    """Score every saved (fold, seed) checkpoint on the 18-image holdout. No training happens here."""
    import torch
    from torch.utils.data import DataLoader
    from app.perio_kpt_landmarks.model import PerioLandmarkNet
    from app.perio_kpt_landmarks.model_v2 import ClassAwarePerioLandmarkNet
    from app.perio_kpt_landmarks.schema import TOOTH_CLASSES as PROJECT_TOOTH_CLASSES
    holdout_set = ctx["dataset_class"](manifest_path, manifest["holdout_image_ids"], args.image_size, PROJECT_TOOTH_CLASSES)
    loader = DataLoader(holdout_set, shuffle=False, batch_size=args.batch, num_workers=0, persistent_workers=False)
    summaries, per_run = [], []
    for checkpoint in sorted(out_dir.glob("fold*_seed*/best.pt")):
        payload = torch.load(checkpoint, map_location=device, weights_only=False)
        run_args = argparse.Namespace(**{**vars(args), "arch": payload["arch"],
                                         "imagenet_normalize": payload.get("input_normalization") == "imagenet"})
        model = PerioLandmarkNet(11) if payload["arch"] == "v1" else ClassAwarePerioLandmarkNet()
        model.load_state_dict(payload["model_state_dict"])
        model.to(device)
        rows = predict_rows(model, loader, device, run_args, monitor)
        twins = ctx["holdout_twins"]
        entry = {"fold": payload["fold"], "seed": payload["seed"], "arch": payload["arch"],
                 "holdout": summarize_rows(rows),
                 "holdout_excluding_dev_twins": summarize_rows([r for r in rows if r["image_id"] not in twins]),
                 "rbl_mae_ci95_by_image": bootstrap_rbl_mae(rows, args.bootstrap, payload["seed"]) if args.bootstrap else None}
        (checkpoint.parent / "holdout.json").write_text(json.dumps(jsonable(entry), indent=2), encoding="utf-8")
        summaries.append(entry["holdout"])
        per_run.append({"fold": entry["fold"], "seed": entry["seed"]})
    if not summaries:
        raise RuntimeError(f"no fold*_seed*/best.pt checkpoints found in {out_dir}; run the cross-validation first")
    return {"n_models": len(summaries), "models": per_run, "holdout_images": len(manifest["holdout_image_ids"]),
            "dev_twin_images": sorted(ctx["holdout_twins"]), "aggregate": aggregate_runs(summaries)}


def format_summary(summary: dict) -> str:
    lines = [f"=== {summary['arch']}: {summary['n_runs']} runs (folds x seeds); validation, mean +/- SD across runs ==="]
    for name, value in summary["validation"]["aggregate"].items():
        lines.append(f"  {name:18s} " + ("n/a" if value is None else f"{value['mean']:.4f} +/- {value['sd']:.4f}"))
    lines.append("  (leaky validation images excluded):")
    for name in ("nme_root", "rbl_mae_pp", "band_macro_f1"):
        value = summary["validation_excluding_leaky"]["aggregate"][name]
        lines.append(f"  {name:18s} " + ("n/a" if value is None else f"{value['mean']:.4f} +/- {value['sd']:.4f}"))
    return "\n".join(lines)


def guard_run_configuration(out_dir, args, manifest_path):
    """Prevent mixing smoke/full runs, changed configurations, or changed manifests."""
    ignored = {"output", "final_holdout", "thermal", "thermal_pause_c", "thermal_resume_c",
               "thermal_stop_c", "cooldown", "allow_cpu", "workers", "bootstrap", "manifest", "project_root"}
    config = {k: v for k, v in jsonable(vars(args)).items() if k not in ignored}
    config["manifest_file_sha256"] = sha256_file(manifest_path)
    path = out_dir / "run_config.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError("Output configuration differs; use a new output directory (including for smoke vs full runs)")
    elif args.final_holdout or any(out_dir.glob("fold*_seed*/best.pt")):
        raise ValueError("Existing checkpoints lack a frozen run_config.json; use a new output directory")
    else:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--manifest", type=Path, default=root / "artifacts/perio-kpt-landmarks/gate1/five_fold_manifest.json")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arch", choices=("v1", "v2"), default="v1")
    parser.add_argument("--image-size", type=int, choices=(256, 384), default=256,
                        help="Square crop size. Use a separate output for every resolution.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--select", choices=("nme_root", "rbl_mae"), default="nme_root")
    parser.add_argument("--geometry", action="store_true", help="v1 only: add the target-guided anatomical term")
    parser.add_argument("--root-endpoint-weight", type=float, default=1.0,
                        help="v1 only: loss weight for RL-m/RL-d; use 1.0 for the unchanged baseline")
    parser.add_argument("--box-jitter-train", type=float, default=0.08)
    parser.add_argument("--box-jitter-eval", type=float, default=0.10)
    parser.add_argument("--imagenet-normalize", action="store_true",
                        help="ablation; the checkpoint then REQUIRES the same normalisation at inference")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--cooldown", type=float, default=0.0)
    parser.add_argument("--thermal", action="store_true")
    parser.add_argument("--thermal-pause-c", type=int, default=75)
    parser.add_argument("--thermal-resume-c", type=int, default=68)
    parser.add_argument("--thermal-stop-c", type=int, default=80)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--skip-hash-check", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="1 epoch, 5 batches, first fold/seed: pipeline check, NOT a result")
    parser.add_argument("--final-holdout", action="store_true", help="score the saved fold/seed checkpoints on the 18-image holdout ONCE (no training; lock file)")
    args = parser.parse_args(argv)

    if args.smoke and args.final_holdout:
        parser.error("--smoke and --final-holdout are mutually exclusive")
    if min(args.batch, args.accum, args.epochs, args.patience) < 1 or args.workers < 0:
        parser.error("batch, accum, epochs and patience must be positive; workers must be nonnegative")
    if args.root_endpoint_weight <= 0:
        parser.error("root-endpoint-weight must be positive")
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.allow_cpu:
        print("CUDA not available; pass --allow-cpu to run on CPU", file=sys.stderr)
        return 2
    out_dir = Path(args.output)
    lock = out_dir / "final_holdout.lock"
    if args.final_holdout and lock.exists():
        print(f"{lock} exists: the holdout was already scored for this output. Refusing to score it again.", file=sys.stderr)
        return 3
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    project_root = Path(args.project_root) if args.project_root else Path(args.manifest).resolve().parents[3]
    if not args.skip_hash_check:
        problems = verify_sources(manifest, project_root)
        if problems:
            print("manifest source verification FAILED:\n  " + "\n  ".join(problems[:10]), file=sys.stderr)
            return 4
    guard_run_configuration(out_dir, args, Path(args.manifest))
    ctx = {"dataset_class": make_dataset_class(),
           "leaky": {k: leaky_validation_images(manifest, k) for k in range(len(manifest["folds"]))},
           "holdout_twins": holdout_twin_images(manifest)}
    if any(ctx["leaky"].values()):
        print("NOTE: validation images with a byte-identical twin in training:", {k: sorted(v) for k, v in ctx["leaky"].items() if v})
    monitor = None
    if args.thermal:
        from app.perio_kpt_landmarks.thermal import ThermalMonitor
        ThermalMonitor.query()  # raises if nvidia-smi is unavailable: do not run with a silent guard
        monitor = ThermalMonitor(out_dir / "gpu_telemetry.csv", args.thermal_pause_c, args.thermal_resume_c, args.thermal_stop_c, 30, 2)
        monitor.start()
    if args.final_holdout:
        expected = {f"fold{fold}_seed{seed}" for fold in args.folds for seed in args.seeds}
        actual = {p.parent.name for p in out_dir.glob("fold*_seed*/best.pt")}
        if expected != actual:
            raise ValueError("Final holdout requires exactly the configured fold/seed checkpoints")
        for run in expected:
            result = json.loads((out_dir / run / "result.json").read_text(encoding="utf-8"))
            if result.get("smoke"):
                raise ValueError("Smoke checkpoints cannot be used for final holdout")
        # Reserve before inference. A failure remains locked because exposure may have occurred.
        with lock.open("x", encoding="utf-8") as handle:
            json.dump({"status": "started", "models": sorted(expected)}, handle)
        try:
            holdout = evaluate_holdout(args, manifest, Path(args.manifest), out_dir, device, monitor, ctx)
        finally:
            if monitor is not None:
                monitor.close()
        lock.write_text(json.dumps({"models": holdout["n_models"], "time": time.strftime("%Y-%m-%dT%H:%M:%S")}), encoding="utf-8")
        (out_dir / "holdout_summary.json").write_text(json.dumps(jsonable(holdout), indent=2), encoding="utf-8")
        print(f"=== HOLDOUT (final, run once): {holdout['n_models']} models x {holdout['holdout_images']} images; mean +/- SD across models ===")
        for name, value in holdout["aggregate"].items():
            print(f"  {name:18s} " + ("n/a" if value is None else f"{value['mean']:.4f} +/- {value['sd']:.4f}"))
        return 0
    folds, seeds = (args.folds[:1], args.seeds[:1]) if args.smoke else (args.folds, args.seeds)
    results = []
    try:
        for fold_index in folds:
            for seed in seeds:
                done = out_dir / f"fold{fold_index}_seed{seed}" / "result.json"
                if done.exists() and not args.smoke:
                    print(f"skip fold {fold_index} seed {seed}: result.json exists")
                    results.append(json.loads(done.read_text()))
                    continue
                results.append(run_one(fold_index, seed, args, manifest, Path(args.manifest), out_dir, device, monitor, ctx))
    finally:
        if monitor is not None:
            monitor.close()
    summary: dict[str, Any] = {
        "arch": args.arch, "n_runs": len(results), "smoke": bool(args.smoke), "config": jsonable(vars(args)),
        "manifest_sha256": manifest.get("manifest_sha256"),
        "validation": {"aggregate": aggregate_runs([r["validation"] for r in results])},
        "validation_excluding_leaky": {"aggregate": aggregate_runs([r["validation_excluding_leaky_images"] for r in results])},
        "condition_b_proxy": {"aggregate": aggregate_runs([r["condition_b_proxy_box_jitter"]["validation"] for r in results])},
        "runs": [{"fold": r["fold"], "seed": r["seed"], "best_epoch": r["best_epoch"]} for r in results],
    }
    if args.arch == "v2":
        summary["validation_with_gt_class_diagnostic"] = {"aggregate": aggregate_runs([r["validation_with_gt_class_diagnostic"] for r in results])}
    (out_dir / "cv_summary.json").write_text(json.dumps(jsonable(summary), indent=2), encoding="utf-8")
    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
