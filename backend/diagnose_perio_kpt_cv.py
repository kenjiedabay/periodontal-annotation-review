#!/usr/bin/env python
"""Diagnose WHY the Perio-KPT cross-validation results are weak, without retraining anything.

Two steps (run from backend/, next to train_perio_kpt_cv.py):

  1) dump    - re-score every saved fold*_seed*/best.pt on its own validation fold and save the raw
               per-object predictions (val_rows.pkl) plus the training fold's ground-truth RBL values.
               It also checks that the re-score reproduces the numbers already in result.json.
  2) analyze - pure numpy, no GPU: reads the val_rows.pkl files and answers

     a. Signed errors: is each landmark predicted too apical / coronal? (the CV output only has |error|)
     b. Mesial/distal swap test: is the model putting 'mesial' landmarks on the distal side (laterality
        confusion)? Compares direct error with swap-corrected error for CEJ/BL/RL pairs.
     c. Explicit constant-RBL baseline per fold (train-fold median / mean as the prediction) vs the model.
     d. RBL bias by ground-truth band (constant offset, or regression to the mean?).
     f. Oracle substitution, prediction information and orientation split (see below)
     e. Seed-ensemble: does averaging the 3 seeds of a fold help, and does inter-seed disagreement
        separate reliable from unreliable objects (peak heat-map confidence did not)?

  python diagnose_perio_kpt_cv.py dump    --output ../artifacts/perio-kpt-landmarks/cv/<run> --amp
  python diagnose_perio_kpt_cv.py analyze --output ../artifacts/perio-kpt-landmarks/cv/<run>

Only out-of-fold predictions are used: every validation image is scored by models that never trained on it.
The numpy analysis is unit-tested (test_diagnose_perio_kpt_cv.py); the dump step reuses train_perio_kpt_cv.py
and has not been executed against your data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from datetime import datetime, timezone
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

import train_perio_kpt_cv as cv

LM_SURFACE = {0: "mesial", 1: "mesial", 2: "mesial", 3: "distal", 4: "distal", 5: "distal"}
PAIRS = ((0, 3), (1, 4), (2, 5))                      # CEJ, BL, RL: mesial vs distal
AXIS_LANDMARKS = range(7)                              # landmarks with a defined root axis


# -------------------------------------------------------------------------- helpers
def spearman(x, y) -> float | None:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    rx, ry = np.argsort(np.argsort(x)).astype(float), np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def root_axes(row: dict) -> dict[str, tuple[np.ndarray, float]]:
    """Unit vector CEJ -> apex (ground truth) and root length, per surface."""
    out = {}
    for name in cv.RBL_SURFACES:
        cej_i, _, apex_i = cv.rbl_indices(row["true_class"], name)
        if row["avail"][cej_i] and row["avail"][apex_i]:
            v = row["target"][apex_i] - row["target"][cej_i]
            length = float(np.linalg.norm(v))
            if length > 0:
                out[name] = (v / length, length)
    return out


def object_root_scale(row: dict) -> float | None:
    axes = root_axes(row)
    return float(np.mean([length for _, length in axes.values()])) if axes else None


def axial_rbl(points: np.ndarray, class_id: int, surface: str, available: np.ndarray | None = None) -> float | None:
    """RBL using the CEJ-to-apex axis as the measurement direction.

    This is an experimental sensitivity analysis.  It does not replace the
    repository's Euclidean RBL definition.
    """
    cej_i, bone_i, apex_i = cv.rbl_indices(class_id, surface)
    if available is not None and not all(available[index] for index in (cej_i, bone_i, apex_i)):
        return None
    cej, bone, apex = points[cej_i], points[bone_i], points[apex_i]
    root = apex - cej
    length = float(np.linalg.norm(root))
    if not np.isfinite(length) or length < cv.MIN_ROOT_PIXELS:
        return None
    value = 100.0 * float(np.dot(bone - cej, root)) / (length * length)
    return value if np.isfinite(value) else None


# ------------------------------------------------------------------ a. signed errors
def signed_error_table(rows: list[dict]) -> dict[str, dict]:
    """Per landmark: error along the root axis (+ = toward the apex) and perpendicular to it, in root lengths."""
    along: dict[int, list[float]] = defaultdict(list)
    perp: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        axes, scale = root_axes(row), object_root_scale(row)
        if not axes or not scale:
            continue
        for index in AXIS_LANDMARKS:
            if not row["avail"][index]:
                continue
            u = _axis_for(index, axes)
            if u is None:
                continue
            error = row["prediction"][index] - row["target"][index]
            along[index].append(float(np.dot(error, u)) / scale)
            perp[index].append(abs(float(u[0] * error[1] - u[1] * error[0])) / scale)
    table = {}
    for index in sorted(along):
        a, p = np.asarray(along[index]), np.asarray(perp[index])
        table[cv.LANDMARKS[index]] = {
            "n": int(a.size), "mean_along_root": float(a.mean()), "sd_along_root": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "mean_abs_along": float(np.abs(a).mean()), "mean_abs_perp": float(p.mean()),
            "fraction_apical": float((a > 0).mean()),
            "reading": "predicted too apical" if a.mean() > 0.02 else "predicted too coronal" if a.mean() < -0.02 else "no consistent axial bias"}
    return table


# ------------------------------------------------------------- b. mesial/distal swap
def swap_diagnostic(rows: list[dict]) -> dict:
    direct, corrected, swapped_better, clearly_swapped, total = [], [], 0, 0, 0
    per_pair: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        scale = object_root_scale(row)
        if not scale:
            continue
        for a, b in PAIRS:
            if not (row["avail"][a] and row["avail"][b]):
                continue
            t, p = row["target"], row["prediction"]
            d = np.linalg.norm(p[a] - t[a]) + np.linalg.norm(p[b] - t[b])
            s = np.linalg.norm(p[a] - t[b]) + np.linalg.norm(p[b] - t[a])
            total += 1
            direct.append(d / (2 * scale))
            corrected.append(min(d, s) / (2 * scale))
            swapped_better += int(s < d)
            clearly_swapped += int(s < 0.5 * d)
            per_pair[cv.LANDMARKS[a].split("-")[0]].append(s < 0.5 * d)
    if not total:
        return {"n_pairs": 0}
    reduction = 1.0 - float(np.mean(corrected)) / float(np.mean(direct)) if np.mean(direct) > 0 else 0.0
    return {"n_pairs": total, "swapped_better_rate": swapped_better / total, "clearly_swapped_rate": clearly_swapped / total,
            "nme_direct": float(np.mean(direct)), "nme_swap_corrected": float(np.mean(corrected)),
            "relative_nme_reduction_if_swaps_were_fixed": reduction,
            "clearly_swapped_rate_by_landmark_type": {k: float(np.mean(v)) for k, v in per_pair.items()},
            "reading": "laterality confusion is a major error source" if clearly_swapped / total > 0.15 else
                       "swaps are not the main error source"}


# -------------------------------------------------------------------- c. baselines
def constant_baseline(rows: list[dict], train_gt_rbl: list[float]) -> dict:
    """Predict the training fold's median (or mean) RBL for every ground-truth-assessable validation surface."""
    truth = []
    for row in rows:
        for surface in cv.object_stats(row)["surfaces"].values():
            if surface["gt"]["status"] == "assessable":
                truth.append(surface["gt"]["rbl_percent"])
    truth = np.asarray(truth)
    if truth.size == 0 or not train_gt_rbl:
        return {"n": int(truth.size)}
    out: dict[str, Any] = {"n_surfaces": int(truth.size), "truth_mean": float(truth.mean()), "truth_median": float(np.median(truth))}
    truth_bands = np.array([cv.band_index(v) for v in truth])
    for name, constant in (("median", float(np.median(train_gt_rbl))), ("mean", float(np.mean(train_gt_rbl)))):
        pred_band = np.full(truth.shape, cv.band_index(constant))
        out[f"constant_{name}"] = {"value": constant, "mae_pp": float(np.abs(truth - constant).mean()),
                                   "bias_pp": float((constant - truth).mean()),
                                   "band_accuracy": float((truth_bands == pred_band).mean()),
                                   "band_macro_f1": cv.band_metrics(truth_bands, pred_band)["macro_f1"]}
    return out


def axial_constant_baseline(rows: list[dict], train_axial_rbl: list[float]) -> dict:
    """Fold-local constant baseline on the same axial target as the ensemble."""
    truth, predicted = [], []
    for row in rows:
        for surface in cv.RBL_SURFACES:
            euclidean = cv.rbl_from_points(row["prediction"], np.ones(len(cv.LANDMARKS), bool), row["pred_class"], surface)
            target = axial_rbl(row["target"], row["true_class"], surface, row["avail"])
            value = axial_rbl(row["prediction"], row["pred_class"], surface)
            if euclidean["status"] == "assessable" and target is not None and value is not None:
                truth.append(target)
                predicted.append(value)
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    if not truth.size or not train_axial_rbl:
        return {"n": int(truth.size)}
    median = float(np.median(train_axial_rbl))
    return {"n": int(truth.size),
            "ensemble_axial": {"mae_pp": float(np.abs(predicted - truth).mean()),
                                "bias_pp": float((predicted - truth).mean())},
            "constant_median_axial": {"value": median, "mae_pp": float(np.abs(median - truth).mean()),
                                        "bias_pp": float((median - truth).mean())}}


def annotation_variability(audit: dict | None) -> dict:
    """Describe duplicate-image annotation disagreement without calling it a noise floor."""
    pairs = [] if not audit else audit.get("duplicate_pair_annotation_variability", [])
    if not pairs:
        return {"n_pairs": 0, "interpretation": "NOT_AVAILABLE: no matched exact-duplicate annotation pairs"}
    return {"n_pairs": len(pairs),
            "pairs": pairs,
            "interpretation": "DESCRIPTIVE_ONLY: duplicate-image annotation disagreement is not a general annotation-noise floor or inter-rater reliability estimate"}


def bias_by_band(rows: list[dict]) -> dict:
    by_band: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        for surface in cv.object_stats(row)["surfaces"].values():
            if surface["gt"]["status"] == "assessable" and surface["pred"]["status"] == "assessable":
                by_band[cv.band_index(surface["gt"]["rbl_percent"])].append(surface["pred"]["rbl_percent"] - surface["gt"]["rbl_percent"])
    names = {0: "mild(<15)", 1: "moderate(15-33)", 2: "advanced(>33)"}
    return {names[b]: {"n": len(v), "mean_signed_error_pp": float(np.mean(v)), "mean_abs_error_pp": float(np.mean(np.abs(v)))}
            for b, v in sorted(by_band.items())}


# ------------------------------------------------------------------- e. ensembles
def ensemble_rows(runs: list[list[dict]]) -> tuple[list[dict], np.ndarray]:
    """Average the predictions of several seeds for the same validation objects; also return inter-seed disagreement."""
    base = runs[0]
    ids = [r["record_id"] for r in base]
    for other in runs[1:]:
        if [r["record_id"] for r in other] != ids:
            raise ValueError("seed runs do not cover the same validation objects in the same order")
    merged, disagreement = [], []
    for i, row in enumerate(base):
        stack = np.stack([run[i]["prediction"] for run in runs])               # (S, 11, 2)
        mean_pred = stack.mean(0)
        scale = object_root_scale(row)
        visible = np.flatnonzero(row["avail"])
        spread = np.sqrt(stack.var(0, ddof=0).sum(-1))                         # (11,) per-landmark std in px
        disagreement.append(float(spread[visible].mean() / scale) if scale and len(visible) else np.nan)
        merged.append(cv.make_row(row["record_id"], row["true_class"], row["pred_class"], row["target"], row["avail"],
                                  mean_pred, np.mean([run[i]["confidence"] for run in runs], axis=0), row["scale"]))
    return merged, np.asarray(disagreement)


def ensemble_analysis(runs_by_fold: dict[int, list[list[dict]]], quantiles=(0.5, 0.7, 0.9, 1.0)) -> dict:
    singles, ensembles, all_merged, all_dis, all_err = [], [], [], [], []
    for fold, runs in runs_by_fold.items():
        if len(runs) < 2:
            continue
        merged, disagreement = ensemble_rows(runs)
        singles.extend(row for run in runs for row in run)
        ensembles.extend(merged)
        for row, d in zip(merged, disagreement):
            nme = cv.summarize_rows([row])["landmarks"]["nme_root_mean"]
            all_merged.append(row)
            all_dis.append(d)
            all_err.append(np.nan if nme is None else nme)
    if not ensembles:
        return {"note": "need at least 2 seeds per fold"}
    single, ens = cv.summarize_rows(singles), cv.summarize_rows(ensembles)
    dis, err = np.asarray(all_dis), np.asarray(all_err)
    ok = ~np.isnan(dis) & ~np.isnan(err)
    order = np.argsort(dis[ok])
    kept_rows = [all_merged[i] for i in np.flatnonzero(ok)]
    sweep = []
    for q in quantiles:
        keep = order[: max(1, int(round(q * order.size)))]
        subset = [kept_rows[i] for i in keep]
        s = cv.summarize_rows(subset)
        sweep.append({"keep_fraction": q, "n_objects": len(subset), "rbl_mae_pp": s["rbl"]["mae_pp"],
                      "band_accuracy_all": s["bands"]["accuracy_all"], "nme_root": s["landmarks"]["nme_root_mean"]})
    return {"single_model_information": prediction_information(singles),
            "seed_ensemble_information": prediction_information(ensembles),
            "single_model": {k: single[k] for k in ("landmarks", "rbl")} | {"bands": {"accuracy_all": single["bands"]["accuracy_all"]}},
            "seed_ensemble": {k: ens[k] for k in ("landmarks", "rbl")} | {"bands": {"accuracy_all": ens["bands"]["accuracy_all"]}},
            "spearman_disagreement_vs_object_nme": spearman(dis[ok], err[ok]),
            "reject_by_disagreement_sweep": sweep}


def _fold_surface_table(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Paired predicted/true surfaces and all assessable ground-truth surfaces.

    Prediction assessability uses the repository Euclidean gates for both
    definitions. This makes the model and constant score the identical samples.
    """
    paired, gt_only = [], []
    available_prediction = np.ones(len(cv.LANDMARKS), dtype=bool)
    for row in rows:
        for surface in cv.RBL_SURFACES:
            gt = cv.rbl_from_points(row["target"], row["avail"], row["true_class"], surface)
            if gt["status"] != "assessable":
                continue
            truth_axial = axial_rbl(row["target"], row["true_class"], surface, row["avail"])
            if truth_axial is None:
                continue
            record = {"image_id": row["image_id"], "truth_euclidean": gt["rbl_percent"], "truth_axial": truth_axial}
            gt_only.append(record)
            pred = cv.rbl_from_points(row["prediction"], available_prediction, row["pred_class"], surface)
            predicted_axial = axial_rbl(row["prediction"], row["pred_class"], surface)
            if pred["status"] == "assessable" and predicted_axial is not None:
                paired.append(record | {"pred_euclidean": pred["rbl_percent"], "pred_axial": predicted_axial})
    return paired, gt_only


def skill_vs_constant(rows_by_fold: dict[int, list[dict]], boot: int = 5000, seed: int = 20261119) -> dict:
    """Compare model to a cross-fold-median constant in matched definitions.

    The constant for each validation fold is the median ground truth across all
    other folds. Intervals resample complete images, retaining all surfaces in
    each sampled image.
    """
    tables = {fold: _fold_surface_table(rows) for fold, rows in rows_by_fold.items()}
    output: dict[str, Any] = {}
    for definition in ("euclidean", "axial"):
        truth_key, pred_key = f"truth_{definition}", f"pred_{definition}"
        per_fold, image_units, band_image_units = [], [], []
        truth_bands_all, model_bands_all, constant_bands_all = [], [], []
        for fold, (paired, _) in sorted(tables.items()):
            reference = [item[truth_key] for other, (_, ground_truth) in tables.items() if other != fold for item in ground_truth]
            if not paired or not reference:
                continue
            constant = float(np.median(reference))
            model_errors = np.asarray([abs(item[pred_key] - item[truth_key]) for item in paired])
            constant_errors = np.asarray([abs(constant - item[truth_key]) for item in paired])
            truth_bands = np.asarray([cv.band_index(item[truth_key]) for item in paired])
            model_bands = np.asarray([cv.band_index(item[pred_key]) for item in paired])
            constant_bands = np.full(truth_bands.shape, cv.band_index(constant), dtype=int)
            model_band_metrics = cv.band_metrics(truth_bands, model_bands)
            constant_band_metrics = cv.band_metrics(truth_bands, constant_bands)
            per_fold.append({"fold": fold, "n_surfaces": len(paired), "constant_pp": constant,
                             "mae_model_pp": float(model_errors.mean()), "mae_constant_pp": float(constant_errors.mean()),
                             "constant_minus_model_mae_pp": float((constant_errors - model_errors).mean()),
                             "band_accuracy_model": model_band_metrics["accuracy_all"],
                             "band_accuracy_constant": constant_band_metrics["accuracy_all"],
                             "model_minus_constant_band_accuracy": float(model_band_metrics["accuracy_all"] - constant_band_metrics["accuracy_all"]),
                             "band_macro_f1_model": model_band_metrics["macro_f1"],
                             "band_macro_f1_constant": constant_band_metrics["macro_f1"],
                             "band_recall_model": model_band_metrics["per_band_recall"],
                             "band_recall_constant": constant_band_metrics["per_band_recall"]})
            truth_bands_all.extend(truth_bands)
            model_bands_all.extend(model_bands)
            constant_bands_all.extend(constant_bands)
            by_image: dict[tuple[int, str], list[float]] = defaultdict(list)
            band_by_image: dict[tuple[int, str], list[float]] = defaultdict(list)
            for item, model_error, constant_error in zip(paired, model_errors, constant_errors):
                by_image[(fold, item["image_id"])].append(float(constant_error - model_error))
            for item, model_band, constant_band, truth_band in zip(paired, model_bands, constant_bands, truth_bands):
                model_correct = int(model_band == truth_band)
                constant_correct = int(constant_band == truth_band)
                band_by_image[(fold, item["image_id"])].append(float(model_correct - constant_correct))
            image_units.extend(by_image.values())
            band_image_units.extend(band_by_image.values())
        if not per_fold:
            output[definition] = {"note": "need at least two folds"}
            continue
        pooled_model = sum(row["mae_model_pp"] * row["n_surfaces"] for row in per_fold) / sum(row["n_surfaces"] for row in per_fold)
        pooled_constant = sum(row["mae_constant_pp"] * row["n_surfaces"] for row in per_fold) / sum(row["n_surfaces"] for row in per_fold)
        sums = np.asarray([sum(unit) for unit in image_units])
        counts = np.asarray([len(unit) for unit in image_units])
        rng = np.random.default_rng(seed)
        picks = rng.integers(0, len(image_units), size=(boot, len(image_units)))
        differences = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
        ci = [float(np.quantile(differences, 0.025)), float(np.quantile(differences, 0.975))]
        band_sums = np.asarray([sum(unit) for unit in band_image_units])
        band_counts = np.asarray([len(unit) for unit in band_image_units])
        band_differences = band_sums[picks].sum(axis=1) / band_counts[picks].sum(axis=1)
        band_ci = [float(np.quantile(band_differences, 0.025)), float(np.quantile(band_differences, 0.975))]
        wins = sum(row["mae_model_pp"] < row["mae_constant_pp"] for row in per_fold)
        output[definition] = {
            "n_surfaces": int(sum(row["n_surfaces"] for row in per_fold)), "n_images": len(image_units),
            "mae_model_pooled_pp": float(pooled_model), "mae_constant_pooled_pp": float(pooled_constant),
            "mae_model_fold_balanced_pp": float(np.mean([row["mae_model_pp"] for row in per_fold])),
            "mae_constant_fold_balanced_pp": float(np.mean([row["mae_constant_pp"] for row in per_fold])),
            "band_accuracy_model_fold_balanced": float(np.mean([row["band_accuracy_model"] for row in per_fold])),
            "band_accuracy_constant_fold_balanced": float(np.mean([row["band_accuracy_constant"] for row in per_fold])),
            "band_macro_f1_model_fold_balanced": float(np.mean([row["band_macro_f1_model"] for row in per_fold])),
            "band_macro_f1_constant_fold_balanced": float(np.mean([row["band_macro_f1_constant"] for row in per_fold])),
            "band_metrics_model_pooled": cv.band_metrics(np.asarray(truth_bands_all), np.asarray(model_bands_all)),
            "band_metrics_constant_pooled": cv.band_metrics(np.asarray(truth_bands_all), np.asarray(constant_bands_all)),
            "model_minus_constant_band_accuracy_ci95_by_image": band_ci,
            "skill_pooled": float(1.0 - pooled_model / pooled_constant),
            "constant_minus_model_mae_pp_ci95_by_image": ci,
            "fold_wins_model_over_constant": {"wins": wins, "total": len(per_fold)}, "per_fold": per_fold,
            "reading": "model beats the constant (CI excludes 0)" if ci[0] > 0 else
                       "model is worse than the constant (CI excludes 0)" if ci[1] < 0 else
                       "no demonstrated difference from the constant (CI includes 0)"}
    return output



# --------------------------------------------------------------- attribution + information
def _axis_for(index: int, axes: dict):
    """Unit root axis to use for a landmark (None if it has no defined axis)."""
    if index in LM_SURFACE and LM_SURFACE[index] in axes:
        picked = [axes[LM_SURFACE[index]]]
    elif index == 6:
        picked = list(axes.values())
    else:
        return None
    if not picked:
        return None
    u = np.mean([a for a, _ in picked], axis=0)
    return u / np.linalg.norm(u)


ORACLE_NAMES = {(1, 0, 0): "predicted CEJ only", (0, 1, 0): "predicted BL only", (0, 0, 1): "predicted apex only",
                (1, 1, 0): "predicted CEJ+BL", (1, 0, 1): "predicted CEJ+apex", (0, 1, 1): "predicted BL+apex",
                (1, 1, 1): "all predicted (the model)"}


def oracle_substitution(rows: list[dict]) -> dict:
    """Which landmark's error drives the RBL error? Replace the other landmarks by ground truth and re-measure.

    Uses the true root class for both ground truth and prediction, so it isolates localisation error."""
    errors: dict[tuple, list[float]] = {combo: [] for combo in ORACLE_NAMES}
    invalid: dict[tuple, int] = {combo: 0 for combo in ORACLE_NAMES}
    total = 0
    for row in rows:
        for surface in cv.RBL_SURFACES:
            gt = cv.rbl_from_points(row["target"], row["avail"], row["true_class"], surface)
            if gt["status"] != "assessable":
                continue
            total += 1
            cej_i, bone_i, apex_i = cv.rbl_indices(row["true_class"], surface)
            for combo in ORACLE_NAMES:
                pts = row["target"].copy()
                for use_pred, index in zip(combo, (cej_i, bone_i, apex_i)):
                    if use_pred:
                        pts[index] = row["prediction"][index]
                r = cv.rbl_from_points(pts, np.ones(len(cv.LANDMARKS), bool), row["true_class"], surface)
                if r["status"] == "assessable":
                    errors[combo].append(r["rbl_percent"] - gt["rbl_percent"])
                else:
                    invalid[combo] += 1
    out = {}
    for combo, name in ORACLE_NAMES.items():
        e = np.asarray(errors[combo])
        out[name] = {"n": int(e.size), "mae_pp": float(np.abs(e).mean()) if e.size else None,
                     "bias_pp": float(e.mean()) if e.size else None,
                     "unassessable_rate": invalid[combo] / total if total else None}
    return out


def prediction_information(rows: list[dict]) -> dict:
    """How much does the predicted RBL track the true RBL? Plus an axial-projection RBL alternative."""
    truth, pred, t_axial, p_axial = [], [], [], []
    for row in rows:
        for surface in cv.RBL_SURFACES:
            gt = cv.rbl_from_points(row["target"], row["avail"], row["true_class"], surface)
            pr = cv.rbl_from_points(row["prediction"], np.ones(len(cv.LANDMARKS), bool), row["pred_class"], surface)
            if gt["status"] != "assessable" or pr["status"] != "assessable":
                continue
            truth.append(gt["rbl_percent"])
            pred.append(pr["rbl_percent"])
            for points, idx, store in ((row["target"], cv.rbl_indices(row["true_class"], surface), t_axial),
                                       (row["prediction"], cv.rbl_indices(row["pred_class"], surface), p_axial)):
                cej, bone, apex = points[idx[0]], points[idx[1]], points[idx[2]]
                root = apex - cej
                length = float(np.linalg.norm(root))
                store.append(100.0 * max(0.0, float(np.dot(bone - cej, root)) / length) / length)
    if len(truth) < 3:
        return {"n": len(truth)}
    truth, pred, t_axial, p_axial = (np.asarray(v) for v in (truth, pred, t_axial, p_axial))
    out: dict[str, Any] = {
        "n": int(truth.size), "mean_true_rbl": float(truth.mean()), "mean_predicted_rbl": float(pred.mean()),
        "euclidean": {"mae_pp": float(np.abs(pred - truth).mean()), "bias_pp": float((pred - truth).mean())},
        "axial_projection_same_definition": {"mae_pp": float(np.abs(p_axial - t_axial).mean()), "bias_pp": float((p_axial - t_axial).mean())},
        "axial_projection_vs_euclidean_truth": {"mae_pp": float(np.abs(p_axial - truth).mean()), "bias_pp": float((p_axial - truth).mean())},
    }
    if np.ptp(pred) == 0 or np.ptp(truth) == 0:                  # only the regression/correlation parts are undefined
        out["note"] = "no variation in predicted or true RBL; slope and correlation are undefined"
        return out
    slope, intercept = np.polyfit(pred, truth, 1)
    out.update({
        "spearman_pred_vs_truth": dg_spearman(pred, truth),
        "truth_on_pred_slope": float(slope), "truth_on_pred_intercept_pp": float(intercept),
        "r_squared": float(np.corrcoef(pred, truth)[0, 1] ** 2),
        "reading_slope": "predictions carry little information about true RBL" if slope < 0.3 else
                         "predictions track true RBL only partly" if slope < 0.7 else "predictions track true RBL well",
    })
    return out


def dg_spearman(x, y):
    return spearman(x, y)


def signed_by_orientation(rows: list[dict]) -> dict:
    """Axial and lateral signed error split by whether the mesial side is on the image left or right."""
    acc: dict[str, dict[int, dict[str, list[float]]]] = {"mesial_left": defaultdict(lambda: defaultdict(list)),
                                                         "mesial_right": defaultdict(lambda: defaultdict(list))}
    for row in rows:
        axes, scale = root_axes(row), object_root_scale(row)
        if not axes or not scale:
            continue
        pair = next(((a, b) for a, b in ((0, 3), (1, 4)) if row["avail"][a] and row["avail"][b]), None)
        if pair is None:
            continue
        side = "mesial_left" if row["target"][pair[0]][0] < row["target"][pair[1]][0] else "mesial_right"
        for index in AXIS_LANDMARKS:
            u = _axis_for(index, axes)
            if u is None or not row["avail"][index]:
                continue
            error = row["prediction"][index] - row["target"][index]
            acc[side][index]["along"].append(float(np.dot(error, u)) / scale)
            acc[side][index]["dx"].append(float(error[0]) / scale)
    return {side: {cv.LANDMARKS[i]: {"n": len(v["along"]), "mean_along_root": float(np.mean(v["along"])),
                                     "mean_dx_image_right_positive": float(np.mean(v["dx"]))}
                   for i, v in sorted(table.items())} for side, table in acc.items()}


# --------------------------------------------------------------------------- driver
def assert_validation_partition(runs_by_fold: dict[int, list[list[dict]]], expected_image_ids: set[str] | None = None) -> None:
    """Defend the cross-fold-median assumption used by skill_vs_constant."""
    image_sets = {fold: {row["image_id"] for row in rows[0]} for fold, rows in runs_by_fold.items() if rows}
    seen: set[str] = set()
    for fold, image_ids in sorted(image_sets.items()):
        overlap = seen & image_ids
        if overlap:
            raise ValueError(f"validation images occur in more than one fold (fold {fold}): {sorted(overlap)}")
        seen |= image_ids
    if expected_image_ids is not None and seen != expected_image_ids:
        missing, extra = sorted(expected_image_ids - seen), sorted(seen - expected_image_ids)
        raise ValueError(f"validation image union does not equal manifest development set; missing={missing}, extra={extra}")


def analyze_runs(runs: list[dict], audit: dict | None = None, expected_image_ids: set[str] | None = None) -> dict:
    """runs: list of {"fold", "seed", "rows", "train_gt_rbl"}."""
    pooled = [row for run in runs for row in run["rows"]]
    by_fold: dict[int, list[list[dict]]] = defaultdict(list)
    for run in sorted(runs, key=lambda r: (r["fold"], r["seed"])):
        by_fold[run["fold"]].append(run["rows"])
    assert_validation_partition(by_fold, expected_image_ids)
    train_axial_by_fold = {run["fold"]: run.get("train_gt_axial_rbl", []) for run in runs}
    baselines = {}
    for run in runs:
        if run["seed"] == min(r["seed"] for r in runs if r["fold"] == run["fold"]):
            baselines[run["fold"]] = constant_baseline(run["rows"], run["train_gt_rbl"])
    model_summary = cv.summarize_rows(pooled)
    constants = [b for b in baselines.values() if "constant_median" in b]
    return {
        "n_runs": len(runs), "n_objects_pooled": len(pooled),
        "model_pooled": {"nme_root": model_summary["landmarks"]["nme_root_mean"], "rbl_mae_pp": model_summary["rbl"]["mae_pp"],
                        "rbl_bias_pp": model_summary["rbl"]["bias_pp"], "band_accuracy_all": model_summary["bands"]["accuracy_all"]},
        "signed_errors_root_lengths": signed_error_table(pooled),
        "mesial_distal_swap_test": swap_diagnostic(pooled),
        "constant_rbl_baseline_by_fold": baselines,
        "constant_median_mean_across_folds": {
            "mae_pp": float(np.mean([b["constant_median"]["mae_pp"] for b in constants])) if constants else None,
            "band_accuracy": float(np.mean([b["constant_median"]["band_accuracy"] for b in constants])) if constants else None},
        "rbl_bias_by_ground_truth_band": bias_by_band(pooled),
        "oracle_substitution": oracle_substitution(pooled),
        "prediction_information": prediction_information(pooled),
        "signed_error_by_image_orientation": signed_by_orientation(pooled),
        "seed_ensemble": ensemble_analysis(by_fold),
        "skill_vs_constant": {
            "seed_ensemble": skill_vs_constant({fold: ensemble_rows(fold_runs)[0] for fold, fold_runs in by_fold.items() if len(fold_runs) > 1}),
            "single_model_first_seed": skill_vs_constant({fold: fold_runs[0] for fold, fold_runs in by_fold.items()}),
        },
        "duplicate_annotation_variability": annotation_variability(audit),
    }


def print_report(report: dict) -> None:
    m = report["model_pooled"]
    print(f"pooled out-of-fold: NME_root {m['nme_root']:.3f} | RBL MAE {m['rbl_mae_pp']:.1f} pp | bias {m['rbl_bias_pp']:+.1f} pp | band acc {m['band_accuracy_all']:.3f}")
    c = report["constant_median_mean_across_folds"]
    if c["mae_pp"] is not None:
        print(f"CONSTANT-MEDIAN BASELINE (train-fold median RBL): MAE {c['mae_pp']:.1f} pp | band accuracy {c['band_accuracy']:.3f}"
              f"  -> model is {'WORSE' if m['rbl_mae_pp'] > c['mae_pp'] else 'better'} than a constant on RBL MAE")
    print("signed error along the root axis (root lengths; + = toward apex):")
    for name, row in report["signed_errors_root_lengths"].items():
        print(f"  {name:6s} along {row['mean_along_root']:+.3f} (|.| {row['mean_abs_along']:.3f}, perp {row['mean_abs_perp']:.3f}) {row['reading']}")
    s = report["mesial_distal_swap_test"]
    if s.get("n_pairs"):
        print(f"swap test: clearly swapped {s['clearly_swapped_rate']:.1%} of {s['n_pairs']} pairs; NME {s['nme_direct']:.3f} -> {s['nme_swap_corrected']:.3f} "
              f"if fixed ({s['relative_nme_reduction_if_swaps_were_fixed']:.0%} lower): {s['reading']}")
    print("RBL bias by ground-truth band:", {k: round(v['mean_signed_error_pp'], 1) for k, v in report["rbl_bias_by_ground_truth_band"].items()})
    print("oracle substitution (error of RBL when ONLY these landmarks are predicted, the rest ground truth):")
    for name, row in report["oracle_substitution"].items():
        if row["mae_pp"] is not None:
            print(f"  {name:28s} MAE {row['mae_pp']:5.1f} pp | bias {row['bias_pp']:+5.1f} pp | unassessable {row['unassessable_rate']:.1%}")
    info = report["prediction_information"]
    if info.get("n", 0) >= 3 and "spearman_pred_vs_truth" in info:
        print(f"predicted vs true RBL: Spearman {info['spearman_pred_vs_truth']:.2f} | truth = {info['truth_on_pred_slope']:.2f} x pred "
              f"{info['truth_on_pred_intercept_pp']:+.1f} | R^2 {info['r_squared']:.2f} | mean pred {info['mean_predicted_rbl']:.1f} vs true {info['mean_true_rbl']:.1f}"
              f" -> {info['reading_slope']}")
        a = info["axial_projection_same_definition"]
        print(f"axial-projection RBL (bone level measured along the root axis): MAE {a['mae_pp']:.1f} pp, bias {a['bias_pp']:+.1f} pp "
              f"(Euclidean: MAE {info['euclidean']['mae_pp']:.1f}, bias {info['euclidean']['bias_pp']:+.1f})")
    print("signed error by image orientation (along-root, lateral dx; root lengths):")
    for side, table in report["signed_error_by_image_orientation"].items():
        print("  " + side + ": " + "; ".join(f"{k} {v['mean_along_root']:+.3f}/{v['mean_dx_image_right_positive']:+.3f} (n={v['n']})" for k, v in table.items()))
    e = report["seed_ensemble"]
    if "seed_ensemble" in e:
        print(f"seed ensemble: NME {e['single_model']['landmarks']['nme_root_mean']:.3f} -> {e['seed_ensemble']['landmarks']['nme_root_mean']:.3f}; "
              f"RBL MAE {e['single_model']['rbl']['mae_pp']:.1f} -> {e['seed_ensemble']['rbl']['mae_pp']:.1f}; "
              f"Spearman(disagreement, error) = {e['spearman_disagreement_vs_object_nme']}")
        for label, key in (("single model", "single_model_information"), ("seed ensemble", "seed_ensemble_information")):
            info = e.get(key, {})
            if info.get("n", 0) >= 3:
                print(f"   {label:13s}: Euclidean MAE {info['euclidean']['mae_pp']:.1f} / bias {info['euclidean']['bias_pp']:+.1f} pp | "
                      f"axial MAE {info['axial_projection_same_definition']['mae_pp']:.1f} / bias {info['axial_projection_same_definition']['bias_pp']:+.1f} pp")
        for row in e["reject_by_disagreement_sweep"]:
            print(f"   keep lowest-disagreement {row['keep_fraction']:.0%}: RBL MAE {row['rbl_mae_pp']:.1f} pp, band acc {row['band_accuracy_all']:.3f}")
    print("MODEL vs CONSTANT, same definition and surfaces (constant = median truth of the other folds):")
    for label, comparison in report["skill_vs_constant"].items():
        for definition, result in comparison.items():
            if "mae_model_pooled_pp" not in result:
                continue
            lo, hi = result["constant_minus_model_mae_pp_ci95_by_image"]
            band_lo, band_hi = result["model_minus_constant_band_accuracy_ci95_by_image"]
            wins = result["fold_wins_model_over_constant"]
            print(f"  {label:24s} {definition:9s} model {result['mae_model_pooled_pp']:.1f} vs constant {result['mae_constant_pooled_pp']:.1f} pp "
                  f"(fold-balanced {result['mae_model_fold_balanced_pp']:.1f} vs {result['mae_constant_fold_balanced_pp']:.1f}); "
                  f"skill {result['skill_pooled']:+.1%}; constant-minus-model 95% CI {lo:+.2f}..{hi:+.2f}; "
                  f"model better in {wins['wins']}/{wins['total']} folds; bands acc {result['band_accuracy_model_fold_balanced']:.3f} vs "
                  f"{result['band_accuracy_constant_fold_balanced']:.3f}, macro-F1 {result['band_macro_f1_model_fold_balanced']:.3f} vs "
                  f"{result['band_macro_f1_constant_fold_balanced']:.3f}; paired band-accuracy CI {band_lo:+.3f}..{band_hi:+.3f} -> {result['reading']}")
            model_band = result["band_metrics_model_pooled"]
            constant_band = result["band_metrics_constant_pooled"]
            print(f"     per-class recall mild/moderate/advanced: model {model_band['per_band_recall']}; constant {constant_band['per_band_recall']}")
            print("     per-fold constant-minus-model MAE / model-minus-constant band accuracy: "
                  + "; ".join(f"f{row['fold']} {row['constant_minus_model_mae_pp']:+.2f} pp / {row['model_minus_constant_band_accuracy']:+.3f}" for row in result["per_fold"]))
    variability = report["duplicate_annotation_variability"]
    print(f"duplicate-image annotation variability: {variability['n_pairs']} pair(s); {variability['interpretation']}")


def cmd_dump(args) -> int:
    import torch
    from torch.utils.data import DataLoader
    from app.perio_kpt_landmarks.model import PerioLandmarkNet
    from app.perio_kpt_landmarks.model_v2 import ClassAwarePerioLandmarkNet
    from app.perio_kpt_landmarks.schema import TOOTH_CLASSES
    out_dir = Path(args.output)
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Dataset = cv.make_dataset_class()
    train_rbl_cache: dict[int, list[float]] = {}
    train_axial_rbl_cache: dict[int, list[float]] = {}
    checkpoints = sorted(out_dir.glob("fold*_seed*/best.pt"))
    if not checkpoints:
        print(f"no fold*_seed*/best.pt in {out_dir}", file=sys.stderr)
        return 2
    worst = 0.0
    for checkpoint in checkpoints:
        payload = torch.load(checkpoint, map_location=device, weights_only=False)
        fold, seed = payload["fold"], payload["seed"]
        run_args = argparse.Namespace(arch=payload["arch"], amp=args.amp, imagenet_normalize=payload.get("input_normalization") == "imagenet")
        model = PerioLandmarkNet(11) if payload["arch"] == "v1" else ClassAwarePerioLandmarkNet()
        model.load_state_dict(payload["model_state_dict"])
        model.to(device)
        val_set = Dataset(manifest_path, manifest["folds"][fold]["validation_image_ids"], 256, TOOTH_CLASSES)
        loader = DataLoader(val_set, shuffle=False, batch_size=args.batch, num_workers=0)
        rows = cv.predict_rows(model, loader, device, run_args)
        if fold not in train_rbl_cache:
            train_set = Dataset(manifest_path, manifest["folds"][fold]["train_image_ids"], 256, TOOTH_CLASSES)
            values = []
            axial_values = []
            for i in range(len(train_set)):
                item = train_set[i]
                points = np.nan_to_num(item["points"].numpy())
                avail = item["availability"].numpy() > 0.5
                for surface in cv.RBL_SURFACES:
                    r = cv.rbl_from_points(points, avail, int(item["class_id"]), surface)
                    if r["status"] == "assessable":
                        values.append(r["rbl_percent"])
                    axial = axial_rbl(points, int(item["class_id"]), surface, avail)
                    if axial is not None:
                        axial_values.append(axial)
            train_rbl_cache[fold] = values
            train_axial_rbl_cache[fold] = axial_values
        (checkpoint.parent / "val_rows.pkl").write_bytes(pickle.dumps({"fold": fold, "seed": seed, "rows": rows,
                                                                          "train_gt_rbl": train_rbl_cache[fold],
                                                                          "train_gt_axial_rbl": train_axial_rbl_cache[fold]}))
        saved = json.loads((checkpoint.parent / "result.json").read_text())["validation"]
        now = cv.summarize_rows(rows)
        diff = max(abs(now["landmarks"]["nme_root_mean"] - saved["landmarks"]["nme_root_mean"]),
                   abs(now["rbl"]["mae_pp"] - saved["rbl"]["mae_pp"]) / 100.0)
        worst = max(worst, diff)
        print(f"fold {fold} seed {seed}: {len(rows)} objects dumped; reproduces result.json to {diff:.2e}", flush=True)
    if worst > 1e-3:
        print(f"WARNING: re-scored numbers differ from result.json by up to {worst:.2e}; check --amp / normalization settings", file=sys.stderr)
    return 0


def cmd_analyze(args) -> int:
    out_dir = Path(args.output)
    runs = [pickle.loads(p.read_bytes()) for p in sorted(out_dir.glob("fold*_seed*/val_rows.pkl"))]
    if not runs:
        print(f"no val_rows.pkl in {out_dir}; run the dump step first", file=sys.stderr)
        return 2
    audit = json.loads(args.audit.read_text(encoding="utf-8")) if args.audit and args.audit.is_file() else None
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    report = analyze_runs(runs, audit, set(manifest["development_image_ids"]))
    report_path = out_dir / "diagnostics.json"
    previous_sha256 = hashlib.sha256(report_path.read_bytes()).hexdigest() if report_path.is_file() else None
    report_path.write_text(json.dumps(cv.jsonable(report), indent=2), encoding="utf-8")
    provenance = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "report": str(report_path),
        "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
        "previous_report_sha256": previous_sha256,
        "diagnostic_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "manifest": str(args.manifest),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "holdout_predictions_scored": False,
        "method_notes": [
            "Constants are fit from assessable ground-truth surfaces in the other validation folds, then scored only on matched truth-and-model-assessable surfaces.",
            "Confidence intervals are paired image-cluster bootstrap intervals; patient-level clustering is unavailable because patient identifiers are unavailable.",
            "Axial projection is exploratory and does not replace the repository Euclidean RBL definition.",
        ],
    }
    (out_dir / "diagnostics_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print_report(report)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    root = Path(__file__).resolve().parent.parent
    dump = sub.add_parser("dump")
    dump.add_argument("--output", type=Path, required=True)
    dump.add_argument("--manifest", type=Path, default=root / "artifacts/perio-kpt-landmarks/gate1/five_fold_manifest.json")
    dump.add_argument("--batch", type=int, default=4)
    dump.add_argument("--amp", action="store_true")
    dump.set_defaults(func=cmd_dump)
    analyze = sub.add_parser("analyze")
    analyze.add_argument("--output", type=Path, required=True)
    analyze.add_argument("--manifest", type=Path, default=root / "artifacts/perio-kpt-landmarks/gate1/five_fold_manifest.json",
                         help="manifest used to assert a disjoint, exhaustive validation partition")
    analyze.add_argument("--audit", type=Path, default=root / "artifacts/perio-kpt-landmarks/audit/fold_audit_2026-10-31.json",
                         help="optional audit JSON for descriptive duplicate-annotation variability")
    analyze.set_defaults(func=cmd_analyze)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
