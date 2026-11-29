"""Tests for audit_perio_kpt_folds, on a synthetic project with planted problems."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import audit_perio_kpt_folds as au

W, H = 300, 200


def smooth_image(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.full((H, W), 128.0)
    for _ in range(4):
        fx, fy, amp, phase = rng.uniform(0, 4), rng.uniform(0, 4), rng.uniform(10, 40), rng.uniform(0, 2 * np.pi)
        img += amp * np.sin(2 * np.pi * (fx * xx / W + fy * yy / H) + phase)
    return np.clip(img, 0, 255).astype(np.uint8)


def label_line(class_id, box, landmarks) -> str:
    flat = [class_id, *box]
    for x, y, v in landmarks:
        flat += [x, y, v]
    return " ".join(str(v) for v in flat)


def default_landmarks(shift=(0.0, 0.0)):
    sx, sy = shift
    pts = {0: (0.5, 0.3), 1: (0.5, 0.45), 3: (0.6, 0.3), 4: (0.6, 0.5), 6: (0.55, 0.9)}
    out = []
    for index in range(11):
        if index in pts:
            out.append((round(pts[index][0] + sx, 6), round(pts[index][1] + sy, 6), 2))
        else:
            out.append((0, 0, 0))
    return out


BOX = (0.5, 0.5, 0.4, 0.9)
OVER_100 = [(0.5, 0.3, 2), (0.5, 0.54, 2), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0.5, 0.5, 2),
            (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)]  # mesial RBL = 120%, distal missing


def build_project(tmp_path: Path, *, exact_dups=True, near_dup=True, holdout_dup=False):
    root = tmp_path / "proj"
    (root / "data/images").mkdir(parents=True)
    (root / "data/labels").mkdir(parents=True)
    ids = [f"Image{i}" for i in range(12)]
    dev, hold = ids[:10], ids[10:]
    pixels = {i: smooth_image(100 + n) for n, i in enumerate(ids)}
    if exact_dups:
        pixels["Image2"] = pixels["Image0"].copy()                     # exact twin (fold 0 / fold 1 leak)
    if near_dup:
        noise = np.random.default_rng(0).normal(0, 1.5, (H, W))
        pixels["Image6"] = np.clip(pixels["Image5"].astype(float) + 3 + noise, 0, 255).astype(np.uint8)
    if holdout_dup:
        pixels["Image11"] = pixels["Image3"].copy()
    labels = {i: [label_line(0, BOX, default_landmarks())] for i in ids}
    if exact_dups:
        labels["Image2"] = [label_line(0, BOX, default_landmarks(shift=(0.01, 0.01)))]  # different annotation
    labels["Image7"] = [label_line(0, BOX, OVER_100)]
    labels["Image9"].append("0 " + " ".join(["0.5"] * 40))              # 41 values: malformed row
    sources = []
    for image_id in ids:
        image_path, label_path = root / f"data/images/{image_id}.png", root / f"data/labels/{image_id}.txt"
        assert cv2.imwrite(str(image_path), pixels[image_id])
        label_path.write_text("\n".join(labels[image_id]) + "\n")
        sources.append({"image_id": image_id, "partition": "holdout" if image_id in hold else "development",
                        "image_path": f"data/images/{image_id}.png", "image_sha256": au.sha256_file(image_path),
                        "label_path": f"data/labels/{image_id}.txt", "label_sha256": au.sha256_file(label_path)})
    folds = []
    for k in range(5):
        val = dev[2 * k: 2 * k + 2]
        folds.append({"fold": k, "train_image_ids": [i for i in dev if i not in val], "validation_image_ids": val,
                      "train_count": 8, "validation_count": 2})
    manifest = {"manifest_version": "test", "patient_grouping_available": False,
                "development_image_count": 10, "holdout_image_count": 2,
                "development_image_ids": sorted(dev), "holdout_image_ids": sorted(hold),
                "folds": folds, "sources": sources}
    blob = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    manifest["manifest_sha256"] = au.sha256_bytes(blob)
    manifest_path = root / "artifacts/perio-kpt-landmarks/gate1/five_fold_manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(json.dumps(manifest))
    return manifest_path, root


# ---------------------------------------------------------------------- clean baseline
def test_clean_project_passes_and_default_root_is_parents3(tmp_path):
    path, _ = build_project(tmp_path, exact_dups=False, near_dup=False)
    report = au.audit(path, None, use_phash=True, phash_distance=6)
    assert report["structure_problems"] == []
    assert report["manifest"]["manifest_hash_reproduced"] is True
    assert report["files"]["missing"] == [] and report["files"]["hash_mismatch"] == []
    assert report["exact_duplicate_image_groups"] == []
    assert report["near_duplicate_pairs"]["pairs"] == []           # unrelated images are not flagged
    assert report["clean"] is True
    assert au.main(["--manifest", str(path), "--phash"]) == 0


# --------------------------------------------------------------------------- leakage
def test_exact_duplicate_leaks_are_found_in_exactly_the_right_folds(tmp_path):
    path, root = build_project(tmp_path, near_dup=False)
    report = au.audit(path, root, use_phash=False, phash_distance=6)
    assert report["exact_duplicate_image_groups"] == [["Image0", "Image2"]]
    leaks = report["leakage"]["fold_leaks_exact"]
    assert sorted((l["fold"], tuple(l["validation"]), tuple(l["train"])) for l in leaks) == \
        [(0, ("Image0",), ("Image2",)), (1, ("Image2",), ("Image0",))]
    assert report["clean"] is False


def test_near_duplicate_leaks_need_phash(tmp_path):
    path, root = build_project(tmp_path, exact_dups=False)
    without = au.audit(path, root, use_phash=False, phash_distance=6)
    assert without["leakage"]["fold_leaks_exact_or_near"] == []
    with_hash = au.audit(path, root, use_phash=True, phash_distance=6)
    pairs = [(p["a"], p["b"]) for p in with_hash["near_duplicate_pairs"]["pairs"]]
    assert pairs == [("Image5", "Image6")]                         # nothing else flagged
    found = sorted((l["fold"], tuple(l["validation"]), tuple(l["train"])) for l in with_hash["leakage"]["fold_leaks_exact_or_near"])
    assert found == [(2, ("Image5",), ("Image6",)), (3, ("Image6",), ("Image5",))]


def test_holdout_duplicate_of_a_development_image_is_flagged(tmp_path):
    path, root = build_project(tmp_path, exact_dups=False, near_dup=False, holdout_dup=True)
    report = au.audit(path, root, use_phash=False, phash_distance=6)
    assert report["leakage"]["holdout_vs_development_exact"] == [
        {"kind": "exact", "holdout": ["Image11"], "development": ["Image3"]}]
    assert report["clean"] is False


def test_duplicate_images_on_the_same_side_of_every_fold_are_not_leaks():
    manifest = {"holdout_image_ids": [], "development_image_ids": ["a", "b", "c"],
                "folds": [{"fold": 0, "train_image_ids": ["a", "b"], "validation_image_ids": ["c"]}]}
    assert au.find_leakage(manifest, [["a", "b"]], "exact") == ([], [])
    assert au.find_leakage(manifest, [["a", "c"]], "exact")[0][0]["validation"] == ["c"]


# -------------------------------------------------------------- files and structure
def test_tampered_and_missing_files_are_detected(tmp_path):
    path, root = build_project(tmp_path, exact_dups=False, near_dup=False)
    (root / "data/labels/Image4.txt").write_text("tampered\n")
    (root / "data/images/Image8.png").unlink()
    report = au.audit(path, root, use_phash=False, phash_distance=6)
    assert any("Image4.txt" in p for p in report["files"]["hash_mismatch"])
    assert any("Image8.png" in p for p in report["files"]["missing"])
    assert report["clean"] is False


def test_structure_problems_are_reported(tmp_path):
    path, root = build_project(tmp_path, exact_dups=False, near_dup=False)
    manifest = json.loads(path.read_text())
    manifest["folds"][0]["validation_image_ids"] = manifest["folds"][0]["validation_image_ids"][:1]
    manifest["development_image_ids"].append("Image10")                  # holdout id also listed as development
    path.write_text(json.dumps(manifest))
    problems = "\n".join(au.check_structure(json.loads(path.read_text())))
    assert "holdout overlaps development" in problems
    assert "train+validation != development set" in problems
    assert au.audit(path, root, False, 6)["manifest"]["manifest_hash_reproduced"] is False


# ------------------------------------------------------------------ labels and RBL
def test_rejected_rows_and_object_counts(tmp_path):
    path, root = build_project(tmp_path)
    report = au.audit(path, root, use_phash=False, phash_distance=6)
    assert report["rejected_label_rows"] == {"Image9": [{"line": 2, "reason": "unexpected_value_count", "count": 41}]}
    assert report["objects_by_class"]["development"]["single_root"] == 10
    assert report["objects_by_class"]["holdout"]["single_root"] == 2
    assert sum(f["validation"]["single_root"] for f in report["objects_by_class"]["per_fold"]) == 10
    vis = report["landmark_visibility_development_tooth_objects"]["single_root"]
    assert vis["CEJ-m"]["2"] == 10 and vis["RL-m"]["0"] == 10 and vis["CEJ-d"]["2"] == 9  # Image7 has no distal CEJ


def test_ground_truth_rbl_matches_hand_computation(tmp_path):
    path, root = build_project(tmp_path)
    rbl = au.audit(path, root, use_phash=False, phash_distance=6)["rbl_ground_truth"]
    mesial = 100 * 30 / np.hypot(15, 120)       # CEJ (150,60) -> BL (150,90) over CEJ -> RL-c (165,180)
    distal = 100 * 40 / np.hypot(15, 120)
    assert mesial == pytest.approx(24.81, abs=0.01) and distal == pytest.approx(33.08, abs=0.01)
    assert rbl["surfaces_total"] == 24 and rbl["assessable"] == 23
    assert rbl["not_assessable_reasons"] == {"missing_landmarks": 1}
    assert rbl["rbl_over_100_percent"] == 1                        # Image7 mesial = 120%
    assert rbl["bands_development"] == {"mild": 0, "moderate": 9, "advanced": 10}
    assert rbl["bands_holdout"] == {"mild": 0, "moderate": 2, "advanced": 2}
    assert rbl["distribution"]["max"] == pytest.approx(120.0)
    assert sum(f["validation_surfaces"]["advanced"] for f in rbl["bands_by_fold_validation"]) == 10


def _obj(class_id, lms):
    return {"class_id": class_id, "box": BOX, "landmarks": lms}


def test_rbl_validity_gates_match_calculate_rbl():
    lm = lambda cej, bl, rl: [(cej[0], cej[1], 2), (bl[0], bl[1], 2), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0),  # noqa: E731
                              (rl[0], rl[1], 2)] + [(0, 0, 0)] * 4
    size = (1000, 1000)
    ok = au.rbl_from_object(_obj(0, lm((0.5, 0.2), (0.5, 0.4), (0.5, 0.8))), "mesial", size)
    assert ok["status"] == "assessable" and ok["rbl_percent"] == pytest.approx(33.3333, abs=1e-3)
    above = au.rbl_from_object(_obj(0, lm((0.5, 0.2), (0.5, 0.1), (0.5, 0.8))), "mesial", size)   # bone coronal to CEJ
    assert above["reason"] == "implausible_bone_projection"
    too_far = au.rbl_from_object(_obj(0, lm((0.5, 0.2), (0.5, 0.99), (0.5, 0.8))), "mesial", size)  # projection > 1.25
    assert too_far["reason"] == "implausible_bone_projection"
    short = au.rbl_from_object(_obj(0, lm((0.5, 0.2), (0.5, 0.2), (0.5, 0.2))), "mesial", size)
    assert short["reason"] == "invalid_root_length"
    double_root = [(0.5, 0.2, 2), (0.5, 0.4, 2), (0.5, 0.8, 2)] + [(0, 0, 0)] * 8
    assert au.rbl_from_object(_obj(1, double_root), "mesial", size)["status"] == "assessable"   # RL-m is the apex
    assert au.rbl_from_object(_obj(0, double_root), "mesial", size)["reason"] == "missing_landmarks"  # single root needs RL-c


def test_band_cut_points():
    assert [au.band(v) for v in (14.9, 15.0, 33.0, 33.01, 120)] == ["mild", "moderate", "moderate", "advanced", "advanced"]


def test_parser_rejects_what_the_project_parser_rejects():
    good = label_line(0, BOX, default_landmarks())
    assert len(au.parse_label_text(good)[0]) == 1
    bad_cases = {
        "invalid_class_id": label_line(9, BOX, default_landmarks()),
        "invalid_normalized_box": label_line(0, (0.5, 0.5, 0.0, 0.9), default_landmarks()),
        "box_outside_image": label_line(0, (0.95, 0.5, 0.4, 0.9), default_landmarks()),
        "invalid_visibility": label_line(0, BOX, [(0.5, 0.3, 3)] + default_landmarks()[1:]),
        "unavailable_landmark_has_coordinates": label_line(0, BOX, [(0.5, 0.3, 0)] + default_landmarks()[1:]),
        "landmark_outside_image": label_line(0, BOX, [(1.5, 0.3, 2)] + default_landmarks()[1:]),
    }
    for reason, line in bad_cases.items():
        objects, rejected = au.parse_label_text(line)
        assert objects == [] and rejected[0]["reason"] == reason


# ------------------------------------------------------- annotation variability
def test_duplicate_pair_annotation_variability_is_measured(tmp_path):
    path, root = build_project(tmp_path, near_dup=False)
    report = au.audit(path, root, use_phash=False, phash_distance=6)
    pair = report["duplicate_pair_annotation_variability"][0]
    assert (pair["a"], pair["b"], pair["matched_objects"]) == ("Image0", "Image2", 1)
    expected = float(np.hypot(0.01 * W, 0.01 * H))                  # every landmark moved by (3 px, 2 px)
    disp = pair["landmark_displacement_pixels_all"]
    assert disp["n"] == 5 and disp["median"] == pytest.approx(expected, abs=1e-6)
    assert pair["rbl_abs_difference_percentage_points"]["max"] == pytest.approx(0.0, abs=1e-6)  # uniform shift keeps RBL


# --------------------------------------------------------------------------- CLI
def test_cli_writes_json_and_returns_nonzero_on_problems(tmp_path):
    path, root = build_project(tmp_path)
    out = tmp_path / "out" / "audit.json"
    assert au.main(["--manifest", str(path), "--project-root", str(root), "--phash", "--output", str(out)]) == 1
    saved = json.loads(out.read_text())
    assert saved["clean"] is False and saved["exact_duplicate_image_groups"] == [["Image0", "Image2"]]

def test_same_label_file_checks_all_duplicate_groups(tmp_path, monkeypatch):
    path, root = build_project(tmp_path, near_dup=False)
    original = au.exact_groups
    monkeypatch.setattr(au, "exact_groups", lambda manifest, key:
                        [["Image4", "Image5"], ["Image0", "Image2"]]
                        if key == "label_sha256" else original(manifest, key))
    report = au.audit(path, root, False, 6)
    assert report["duplicate_pair_annotation_variability"][0]["same_label_file"] is True
