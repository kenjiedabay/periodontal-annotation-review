#!/usr/bin/env python
"""Audit the Perio-KPT five-fold manifest before (re)training anything on it.

It answers, mechanically, the questions that decide whether fold results can be trusted:

  1. Is the manifest internally consistent (fold sizes, every dev image validated exactly once,
     holdout disjoint from development)?
  2. Do any images share file bytes (exact SHA-256 duplicates) or look alike (perceptual hash) across
     train/validation of a fold, or between the development set and the 18-image holdout?
  3. Do the files on disk still match the recorded SHA-256 hashes?
  4. What do the labels look like: objects per class per fold, visibility of every landmark,
     malformed rows, and the ground-truth RBL% distribution (assessable, >100%, band shares)?
  5. For exact-duplicate image pairs that carry DIFFERENT label files: how far apart are the two
     annotations? This measures disagreement between matched annotations, not a validated model-error floor.

Standalone: needs only numpy + the standard library. Pillow is used to read image sizes (for RBL) and
OpenCV (cv2) only for --phash.

  python audit_perio_kpt_folds.py \
      --manifest ../artifacts/perio-kpt-landmarks/gate1/five_fold_manifest.json --phash \
      --output ../artifacts/perio-kpt-landmarks/audit/fold_audit.json

Exit code: 0 = clean, 1 = leakage / structural problem / hash mismatch found.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

LANDMARKS = ("CEJ-m", "BL-m", "RL-m", "CEJ-d", "BL-d", "RL-d", "RL-c", "FA", "FBL-m", "FBL-d", "ARR")
ROW_VALUES = 5 + 3 * len(LANDMARKS)  # 38
TOOTH_CLASSES = (0, 1, 2)
CLASS_NAMES = {0: "single_root", 1: "double_root", 2: "triple_root", 3: "arr_region", 4: "pls_region"}
RBL_SURFACES = {"mesial": (0, 1, 2), "distal": (3, 4, 5)}
BANDS = (15.0, 33.0)  # same cut points as rbl_regression.RBL_CATEGORY_THRESHOLDS
MIN_ROOT_PIXELS, MAX_PROJECTION = 5.0, 1.25  # same gates as geometry.calculate_rbl


# ------------------------------------------------------------------------------ helpers
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rbl_indices(class_id: int, surface: str) -> tuple[int, int, int]:
    cej, bone, root = RBL_SURFACES[surface]
    return cej, bone, (6 if class_id == 0 else root)  # single-root teeth use RL-c as the apex


def band(rbl_percent: float) -> str:
    if rbl_percent < BANDS[0]:
        return "mild"
    return "moderate" if rbl_percent <= BANDS[1] else "advanced"


def parse_label_text(text: str) -> tuple[list[dict], list[dict]]:
    """Mirror of perio_kpt_landmarks.data.parse_row: returns (objects, rejected rows)."""
    objects, rejected = [], []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        values = line.split()
        if len(values) != ROW_VALUES:
            rejected.append({"line": line_number, "reason": "unexpected_value_count", "count": len(values)})
            continue
        try:
            numbers = [float(v) for v in values]
        except ValueError:
            rejected.append({"line": line_number, "reason": "non_numeric_value"})
            continue
        class_id = numbers[0]
        if not class_id.is_integer() or int(class_id) not in CLASS_NAMES:
            rejected.append({"line": line_number, "reason": "invalid_class_id"})
            continue
        cx, cy, w, h = numbers[1:5]
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
            rejected.append({"line": line_number, "reason": "invalid_normalized_box"})
            continue
        if cx - w / 2 < 0 or cy - h / 2 < 0 or cx + w / 2 > 1 or cy + h / 2 > 1:
            rejected.append({"line": line_number, "reason": "box_outside_image"})
            continue
        landmarks, reason = [], None
        for index in range(len(LANDMARKS)):
            x, y, v = numbers[5 + 3 * index: 8 + 3 * index]
            if not v.is_integer() or int(v) not in (0, 1, 2):
                reason = "invalid_visibility"
                break
            if int(v) == 0 and (x != 0 or y != 0):
                reason = "unavailable_landmark_has_coordinates"
                break
            if int(v) > 0 and not (0 <= x <= 1 and 0 <= y <= 1):
                reason = "landmark_outside_image"
                break
            landmarks.append((x, y, int(v)))
        if reason:
            rejected.append({"line": line_number, "reason": reason})
            continue
        objects.append({"class_id": int(class_id), "box": (cx, cy, w, h), "landmarks": landmarks})
    return objects, rejected


def rbl_from_object(obj: dict, surface: str, size: tuple[int, int]) -> dict:
    """Same geometry and validity gates as geometry.calculate_rbl, in original pixel coordinates."""
    width, height = size
    cej_i, bone_i, apex_i = rbl_indices(obj["class_id"], surface)
    points = []
    for index in (cej_i, bone_i, apex_i):
        x, y, v = obj["landmarks"][index]
        points.append(None if v == 0 else np.array([x * width, y * height], dtype=np.float64))
    if any(p is None for p in points):
        return {"status": "not_assessable", "reason": "missing_landmarks"}
    cej, bone, apex = points
    root, bone_vec = apex - cej, bone - cej
    root_length = float(np.linalg.norm(root))
    if root_length < MIN_ROOT_PIXELS:
        return {"status": "not_assessable", "reason": "invalid_root_length"}
    projection = float(np.dot(bone_vec, root) / root_length ** 2)
    if projection < 0 or projection > MAX_PROJECTION:
        return {"status": "not_assessable", "reason": "implausible_bone_projection", "projection_ratio": projection}
    return {"status": "assessable", "rbl_percent": 100.0 * float(np.linalg.norm(bone_vec)) / root_length,
            "projection_ratio": projection, "root_length_pixels": root_length}


def box_iou(a: tuple, b: tuple) -> float:
    def xyxy(box):
        cx, cy, w, h = box
        return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    ax1, ay1, ax2, ay2 = xyxy(a)
    bx1, by1, bx2, by2 = xyxy(b)
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def percentiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    return {"n": int(arr.size), "mean": float(arr.mean()), "median": float(np.median(arr)),
            "p05": float(np.percentile(arr, 5)), "p95": float(np.percentile(arr, 95)), "max": float(arr.max())}


# ---------------------------------------------------------------- manifest / structure
def reproduce_manifest_hash(manifest: dict) -> bool:
    """Best-effort: sha256 of canonical JSON without 'manifest_sha256'. False means 'rule unknown', not tampering."""
    unsigned = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    blob = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return sha256_bytes(blob) == manifest.get("manifest_sha256")


def check_structure(m: dict) -> list[str]:
    problems: list[str] = []
    dev, hold = list(m["development_image_ids"]), list(m["holdout_image_ids"])
    if len(dev) != m.get("development_image_count", len(dev)) or len(set(dev)) != len(dev):
        problems.append("development_image_count / duplicate ids in development_image_ids")
    if len(hold) != m.get("holdout_image_count", len(hold)) or len(set(hold)) != len(hold):
        problems.append("holdout_image_count / duplicate ids in holdout_image_ids")
    if set(dev) & set(hold):
        problems.append(f"holdout overlaps development: {sorted(set(dev) & set(hold))}")
    source_ids = {s["image_id"] for s in m["sources"]}
    for name, ids in (("development", dev), ("holdout", hold)):
        missing = sorted(set(ids) - source_ids)
        if missing:
            problems.append(f"{name} ids without a source entry: {missing[:5]}")
    for s in m["sources"]:
        expected = "holdout" if s["image_id"] in set(hold) else "development"
        if s["partition"] != expected:
            problems.append(f"{s['image_id']} partition {s['partition']!r} != {expected!r}")
    val_seen: dict[str, int] = {}
    for fold in m["folds"]:
        train, val = set(fold["train_image_ids"]), set(fold["validation_image_ids"])
        if train & val:
            problems.append(f"fold {fold['fold']}: train and validation overlap {sorted(train & val)[:5]}")
        if (train | val) != set(dev):
            problems.append(f"fold {fold['fold']}: train+validation != development set")
        if len(train) != fold.get("train_count", len(train)) or len(val) != fold.get("validation_count", len(val)):
            problems.append(f"fold {fold['fold']}: recorded counts differ from the id lists")
        for image_id in val:
            val_seen[image_id] = val_seen.get(image_id, 0) + 1
    not_once = sorted(i for i in dev if val_seen.get(i, 0) != 1)
    if not_once:
        problems.append(f"development images not validated exactly once across folds: {not_once[:5]}")
    return problems


def exact_groups(m: dict, key: str) -> list[list[str]]:
    owners: dict[str, list[str]] = {}
    for s in m["sources"]:
        owners.setdefault(s[key], []).append(s["image_id"])
    return sorted(sorted(ids) for ids in owners.values() if len(ids) > 1)


def union_groups(pairs: list[tuple[str, str]]) -> list[list[str]]:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in pairs:
        parent[find(a)] = find(b)
    groups: dict[str, list[str]] = {}
    for x in list(parent):
        groups.setdefault(find(x), []).append(x)
    return sorted(sorted(g) for g in groups.values() if len(g) > 1)


def find_leakage(m: dict, groups: list[list[str]], kind: str) -> tuple[list[dict], list[dict]]:
    fold_leaks, holdout_leaks = [], []
    hold, dev = set(m["holdout_image_ids"]), set(m["development_image_ids"])
    for group in groups:
        for fold in m["folds"]:
            train, val = set(fold["train_image_ids"]), set(fold["validation_image_ids"])
            in_val, in_train = [i for i in group if i in val], [i for i in group if i in train]
            if in_val and in_train:
                fold_leaks.append({"fold": fold["fold"], "kind": kind, "validation": in_val, "train": in_train})
        if any(i in hold for i in group) and any(i in dev for i in group):
            holdout_leaks.append({"kind": kind, "holdout": [i for i in group if i in hold],
                                  "development": [i for i in group if i in dev]})
    return fold_leaks, holdout_leaks


# ------------------------------------------------------------------ perceptual hashing
def phash64(gray: np.ndarray) -> int:
    import cv2
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].flatten()
    bits = low[1:] > np.median(low[1:])
    value = 0
    for bit in np.concatenate([[False], bits]):
        value = (value << 1) | int(bit)
    return value


def near_pairs(hashes: dict[str, int], max_distance: int) -> list[dict]:
    ids = sorted(hashes)
    out = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            distance = bin(hashes[a] ^ hashes[b]).count("1")
            if distance <= max_distance:
                out.append({"a": a, "b": b, "distance": distance})
    return out


# ------------------------------------------------------------------- label statistics
def compare_annotations(a_objs: list[dict], b_objs: list[dict], size: tuple[int, int]) -> dict:
    width, height = size
    used: set[int] = set()
    matches = []
    for i, oa in enumerate(a_objs):
        if oa["class_id"] not in TOOTH_CLASSES:
            continue
        best = None
        for j, ob in enumerate(b_objs):
            if j in used or ob["class_id"] != oa["class_id"]:
                continue
            iou = box_iou(oa["box"], ob["box"])
            if best is None or iou > best[0]:
                best = (iou, j)
        if best and best[0] >= 0.5:
            used.add(best[1])
            matches.append((i, best[1]))
    displacement: dict[str, list[float]] = {name: [] for name in LANDMARKS}
    rbl_diff: list[float] = []
    # Express the second annotation's CEJ/crest displacement in the first
    # annotation's local root frame.  This is descriptive duplicate-label
    # disagreement, not inter-rater reliability or an error floor.
    root_frame: dict[str, dict[str, list[float]]] = {
        "CEJ": {"axial": [], "perpendicular": []},
        "BL": {"axial": [], "perpendicular": []},
    }
    for i, j in matches:
        la, lb = a_objs[i]["landmarks"], b_objs[j]["landmarks"]
        for index, name in enumerate(LANDMARKS):
            if la[index][2] > 0 and lb[index][2] > 0:
                displacement[name].append(float(np.hypot((la[index][0] - lb[index][0]) * width,
                                                         (la[index][1] - lb[index][1]) * height)))
        for surface in RBL_SURFACES:
            ra, rb = rbl_from_object(a_objs[i], surface, size), rbl_from_object(b_objs[j], surface, size)
            if ra["status"] == "assessable" and rb["status"] == "assessable":
                rbl_diff.append(abs(ra["rbl_percent"] - rb["rbl_percent"]))
            cej_i, bone_i, root_i = rbl_indices(a_objs[i]["class_id"], surface)
            if not (la[cej_i][2] > 0 and la[root_i][2] > 0):
                continue
            # Work in pixel aspect ratio before normalising by root length.
            cej = np.array((la[cej_i][0] * width, la[cej_i][1] * height), dtype=float)
            root = np.array((la[root_i][0] * width, la[root_i][1] * height), dtype=float)
            axis = root - cej
            root_length = float(np.linalg.norm(axis))
            if root_length < MIN_ROOT_PIXELS:
                continue
            unit = axis / root_length
            for label, landmark_i in (("CEJ", cej_i), ("BL", bone_i)):
                if not (la[landmark_i][2] > 0 and lb[landmark_i][2] > 0):
                    continue
                delta = np.array(((lb[landmark_i][0] - la[landmark_i][0]) * width,
                                  (lb[landmark_i][1] - la[landmark_i][1]) * height), dtype=float)
                # Magnitude is intentional: signed axial displacement can cancel
                # across annotations and is not an annotation-disagreement size.
                axial = float(abs(np.dot(delta, unit)) / root_length)
                perpendicular = float(abs(delta[0] * unit[1] - delta[1] * unit[0]) / root_length)
                root_frame[label]["axial"].append(axial)
                root_frame[label]["perpendicular"].append(perpendicular)
    all_disp = [v for values in displacement.values() for v in values]
    return {"tooth_objects_a": sum(o["class_id"] in TOOTH_CLASSES for o in a_objs),
            "tooth_objects_b": sum(o["class_id"] in TOOTH_CLASSES for o in b_objs),
            "matched_objects": len(matches),
            "landmark_displacement_pixels_all": percentiles(all_disp),
            "landmark_displacement_pixels_by_landmark": {k: percentiles(v) for k, v in displacement.items() if v},
            "cej_bl_disagreement_root_lengths": {
                landmark: {component: percentiles(values) for component, values in components.items()}
                for landmark, components in root_frame.items()
            },
            "rbl_abs_difference_percentage_points": percentiles(rbl_diff)}


def read_size(path: Path) -> tuple[int, int] | None:
    try:
        from PIL import Image
        with Image.open(path) as image:
            return image.size
    except Exception:  # noqa: BLE001 - report as unavailable instead of crashing the audit
        return None


def audit(manifest_path: Path, project_root: Path | None, use_phash: bool, phash_distance: int) -> dict:
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = Path(project_root) if project_root else manifest_path.resolve().parents[3]
    report: dict[str, Any] = {
        "manifest": {"path": str(manifest_path), "file_sha256": sha256_file(manifest_path),
                     "recorded_manifest_sha256": m.get("manifest_sha256"),
                     "manifest_hash_reproduced": reproduce_manifest_hash(m),
                     "patient_grouping_available": m.get("patient_grouping_available")},
        "project_root": str(root),
    }
    report["structure_problems"] = check_structure(m)

    image_groups = exact_groups(m, "image_sha256")
    label_groups = exact_groups(m, "label_sha256")
    report["exact_duplicate_image_groups"] = image_groups
    report["exact_duplicate_label_groups"] = label_groups

    # ---- file presence / hash verification
    missing, mismatched, images_ok = [], [], {}
    for s in m["sources"]:
        for kind in ("image", "label"):
            path = root / s[f"{kind}_path"]
            if not path.is_file():
                missing.append(str(path))
                continue
            if sha256_file(path) != s[f"{kind}_sha256"]:
                mismatched.append(str(path))
            elif kind == "image":
                images_ok[s["image_id"]] = path
    report["files"] = {"missing": missing, "hash_mismatch": mismatched, "verified_images": len(images_ok)}

    # ---- near duplicates
    near: list[dict] = []
    if use_phash:
        import cv2
        hashes = {}
        for image_id, path in images_ok.items():
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if gray is not None:
                hashes[image_id] = phash64(gray)
        near = near_pairs(hashes, phash_distance)
        report["near_duplicate_pairs"] = {"method": "64-bit DCT pHash", "max_hamming_distance": phash_distance,
                                          "images_hashed": len(hashes), "pairs": near}
    pair_edges = [(a, b) for g in image_groups for a in g for b in g if a < b] + [(p["a"], p["b"]) for p in near]
    fold_leaks, holdout_leaks = find_leakage(m, union_groups(pair_edges), "exact_or_near_duplicate")
    exact_fold, exact_hold = find_leakage(m, image_groups, "exact")
    report["leakage"] = {"fold_leaks_exact": exact_fold, "fold_leaks_exact_or_near": fold_leaks,
                         "holdout_vs_development_exact": exact_hold, "holdout_vs_development_exact_or_near": holdout_leaks}

    # ---- labels: class balance, visibility, RBL ground truth
    objects_by_image: dict[str, list[dict]] = {}
    bad_rows: dict[str, list[dict]] = {}
    sizes: dict[str, tuple[int, int] | None] = {}
    for s in m["sources"]:
        label_path = root / s["label_path"]
        if not label_path.is_file():
            continue
        objects, rejected = parse_label_text(label_path.read_text(encoding="utf-8"))
        objects_by_image[s["image_id"]] = objects
        if rejected:
            bad_rows[s["image_id"]] = rejected
        sizes[s["image_id"]] = read_size(root / s["image_path"])
    report["rejected_label_rows"] = bad_rows

    def class_counts(ids) -> dict[str, int]:
        counts = {CLASS_NAMES[c]: 0 for c in CLASS_NAMES}
        for image_id in ids:
            for obj in objects_by_image.get(image_id, []):
                counts[CLASS_NAMES[obj["class_id"]]] += 1
        return counts

    report["objects_by_class"] = {
        "development": class_counts(m["development_image_ids"]), "holdout": class_counts(m["holdout_image_ids"]),
        "per_fold": [{"fold": f["fold"], "train": class_counts(f["train_image_ids"]),
                      "validation": class_counts(f["validation_image_ids"])} for f in m["folds"]]}
    visibility: dict[str, dict[str, dict[str, int]]] = {}
    for image_id in m["development_image_ids"]:
        for obj in objects_by_image.get(image_id, []):
            if obj["class_id"] not in TOOTH_CLASSES:
                continue
            cls = visibility.setdefault(CLASS_NAMES[obj["class_id"]], {n: {"0": 0, "1": 0, "2": 0} for n in LANDMARKS})
            for index, name in enumerate(LANDMARKS):
                cls[name][str(obj["landmarks"][index][2])] += 1
    report["landmark_visibility_development_tooth_objects"] = visibility

    rbl_rows = []
    for image_id, objects in objects_by_image.items():
        size = sizes.get(image_id)
        if size is None:
            continue
        for obj in objects:
            if obj["class_id"] in TOOTH_CLASSES:
                for surface in RBL_SURFACES:
                    result = rbl_from_object(obj, surface, size)
                    rbl_rows.append({"image_id": image_id, "class": CLASS_NAMES[obj["class_id"]], "surface": surface, **result})
    assessable = [r for r in rbl_rows if r["status"] == "assessable"]
    reasons: dict[str, int] = {}
    for r in rbl_rows:
        if r["status"] != "assessable":
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    values = [r["rbl_percent"] for r in assessable]

    def band_counts(rows) -> dict[str, int]:
        out = {"mild": 0, "moderate": 0, "advanced": 0}
        for r in rows:
            out[band(r["rbl_percent"])] += 1
        return out
    dev_ids, per_fold_bands = set(m["development_image_ids"]), []
    for f in m["folds"]:
        val = set(f["validation_image_ids"])
        per_fold_bands.append({"fold": f["fold"], "validation_surfaces": band_counts([r for r in assessable if r["image_id"] in val])})
    report["rbl_ground_truth"] = {
        "surfaces_total": len(rbl_rows), "assessable": len(assessable), "not_assessable_reasons": reasons,
        "rbl_over_100_percent": int(sum(v > 100 for v in values)),
        "distribution": percentiles(values), "band_cut_points": list(BANDS),
        "bands_development": band_counts([r for r in assessable if r["image_id"] in dev_ids]),
        "bands_holdout": band_counts([r for r in assessable if r["image_id"] not in dev_ids]),
        "bands_by_fold_validation": per_fold_bands,
        "note": "computed in original pixel coordinates with the same validity gates as geometry.calculate_rbl",
    }

    # ---- annotation variability between exact-duplicate images with different labels
    variability = []
    for group in image_groups:
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                if a in objects_by_image and b in objects_by_image and sizes.get(a):
                    entry = {"a": a, "b": b, "same_label_file": any(a in g and b in g for g in label_groups)}
                    entry.update(compare_annotations(objects_by_image[a], objects_by_image[b], sizes[a]))
                    variability.append(entry)
    report["duplicate_pair_annotation_variability"] = variability
    report["clean"] = not (report["structure_problems"] or mismatched or missing or fold_leaks or exact_fold
                           or holdout_leaks or exact_hold)
    return report


def print_summary(report: dict) -> None:
    print("manifest hash reproduced:", report["manifest"]["manifest_hash_reproduced"], "(False = rule unknown, not proof of tampering)")
    print("structure problems:", report["structure_problems"] or "none")
    print("files: verified images", report["files"]["verified_images"], "| missing", len(report["files"]["missing"]),
          "| hash mismatch", len(report["files"]["hash_mismatch"]))
    print("exact duplicate image groups:", report["exact_duplicate_image_groups"] or "none")
    leaks = report["leakage"]
    print("FOLD LEAKS (exact):", [(l["fold"], l["validation"], l["train"]) for l in leaks["fold_leaks_exact"]] or "none")
    exact_keys = {(l["fold"], tuple(l["validation"]), tuple(l["train"])) for l in leaks["fold_leaks_exact"]}
    extra = [l for l in leaks["fold_leaks_exact_or_near"]
             if (l["fold"], tuple(l["validation"]), tuple(l["train"])) not in exact_keys]
    print("additional fold leaks via near-duplicates:", [(l["fold"], l["validation"], l["train"]) for l in extra] or "none")
    print("holdout vs development:", leaks["holdout_vs_development_exact_or_near"] or "none")
    print("rejected label rows:", {k: [r["reason"] for r in v] for k, v in report["rejected_label_rows"].items()} or "none")
    oc = report["objects_by_class"]["development"]
    print("development objects by class:", oc, "| holdout:", report["objects_by_class"]["holdout"])
    rbl = report["rbl_ground_truth"]
    print(f"GT RBL: {rbl['assessable']}/{rbl['surfaces_total']} surfaces assessable, "
          f">100%: {rbl['rbl_over_100_percent']}, bands (dev): {rbl['bands_development']}, reasons: {rbl['not_assessable_reasons']}")
    for entry in report["duplicate_pair_annotation_variability"]:
        disp = entry["landmark_displacement_pixels_all"]
        print(f"duplicate pair {entry['a']}/{entry['b']}: matched {entry['matched_objects']} of "
              f"{entry['tooth_objects_a']}/{entry['tooth_objects_b']} tooth objects; landmark displacement "
              + (f"p05 {disp['p05']:.1f}px, median {disp['median']:.1f}px, p95 {disp['p95']:.1f}px" if disp else "n/a"))
        frame = entry["cej_bl_disagreement_root_lengths"]
        def describe(name: str) -> str:
            axes = frame[name]
            axial, perpendicular = axes["axial"], axes["perpendicular"]
            if not axial or not perpendicular:
                return f"{name} n/a"
            return (f"{name} axial median {axial['median']:.3f}, "
                    f"perpendicular median {perpendicular['median']:.3f} root lengths")
        print("CEJ/BL annotation disagreement in root lengths: "
              + describe("CEJ") + "; " + describe("BL")
              + " [DESCRIPTIVE_ONLY; one duplicate pair is not an inter-rater estimate]")
    print("RESULT:", "CLEAN" if report["clean"] else "PROBLEMS FOUND")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=None, help="default: manifest.parents[3], as in PerioCropDataset")
    parser.add_argument("--phash", action="store_true", help="also look for near-duplicates (needs cv2)")
    parser.add_argument("--phash-distance", type=int, default=6)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    report = audit(args.manifest, args.project_root, args.phash, args.phash_distance)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_summary(report)
    return 0 if report["clean"] else 1


if __name__ == "__main__":
    sys.exit(main())
