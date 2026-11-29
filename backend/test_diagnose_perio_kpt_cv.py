"""Tests for diagnose_perio_kpt_cv, using synthetic rows with planted effects (numpy only)."""
from __future__ import annotations

import json
import pickle

import numpy as np
import pytest
from scipy.stats import spearmanr

import diagnose_perio_kpt_cv as dg
import train_perio_kpt_cv as cv

LM = len(cv.LANDMARKS)
U_M = np.array([10.0, 120.0]) / np.hypot(10, 120)      # mesial root axis (CEJ-m -> RL-c)
U_D = np.array([-20.0, 120.0]) / np.hypot(20, 120)     # distal root axis (CEJ-d -> RL-c)
ROOT_SCALE = (np.hypot(10, 120) + np.hypot(20, 120)) / 2


def target(distal=True):
    t, avail = np.zeros((LM, 2)), np.zeros(LM, bool)
    pts = {0: (100, 50), 1: (100, 80), 6: (110, 170)}
    if distal:
        pts |= {3: (130, 50), 4: (130, 90)}
    for i, xy in pts.items():
        t[i], avail[i] = xy, True
    return t, avail


def row_with(edit=None, record="Image1:object-1", distal=True, rbl_mesial=None):
    t, avail = target(distal)
    if rbl_mesial is not None:                          # place BL-m so that the ground-truth mesial RBL equals rbl_mesial
        t[1] = (100, 50 + rbl_mesial * np.hypot(10, 120) / 100)
    pred = t.copy()
    if edit:
        edit(pred, t)
    return cv.make_row(record, 0, 0, t, avail, pred, np.full(LM, 0.9), 1.0)


def test_spearman_matches_scipy():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=60), rng.normal(size=60)
    y = y + 0.7 * x
    assert dg.spearman(x, y) == pytest.approx(spearmanr(x, y).correlation, abs=1e-9)
    assert dg.spearman([1, 1, 1], [1, 2, 3]) is None


# ------------------------------------------------------------------- signed errors
def test_signed_error_recovers_planted_axial_bias_and_direction():
    def edit(pred, t):
        pred[1] = t[1] + 12 * U_M                       # BL-m 12 px too apical
        pred[3] = t[3] - 9 * U_D                        # CEJ-d 9 px too coronal
        pred[4] = t[4] + 6 * np.array([-U_D[1], U_D[0]])  # BL-d: purely perpendicular, 6 px
    table = dg.signed_error_table([row_with(edit, record=f"Image{i}:object-1") for i in range(10)])
    assert table["BL-m"]["mean_along_root"] == pytest.approx(12 / ROOT_SCALE) and table["BL-m"]["reading"] == "predicted too apical"
    assert table["CEJ-d"]["mean_along_root"] == pytest.approx(-9 / ROOT_SCALE) and table["CEJ-d"]["reading"] == "predicted too coronal"
    assert table["BL-d"]["mean_along_root"] == pytest.approx(0.0, abs=1e-9) and table["BL-d"]["mean_abs_perp"] == pytest.approx(6 / ROOT_SCALE)
    assert table["BL-d"]["reading"] == "no consistent axial bias"
    assert table["CEJ-m"]["mean_abs_along"] == pytest.approx(0.0, abs=1e-12)


def test_signed_error_skips_objects_without_a_root_axis():
    t, avail = target()
    avail[6] = False                                     # no apex -> no axis
    row = cv.make_row("Image1:object-1", 0, 0, t, avail, t + 5, np.ones(LM), 1.0)
    assert dg.signed_error_table([row]) == {}


# ----------------------------------------------------------------------- swap test
def test_swap_test_detects_planted_mesial_distal_confusion():
    rows = []
    for i in range(40):
        def edit(pred, t, swap=(i % 2 == 0)):
            if swap:
                pred[[0, 3]] = t[[3, 0]]                 # CEJ-m <-> CEJ-d
                pred[[1, 4]] = t[[4, 1]]                 # BL-m  <-> BL-d
        rows.append(row_with(edit, record=f"Image{i}:object-1"))
    result = dg.swap_diagnostic(rows)
    assert result["n_pairs"] == 80 and result["clearly_swapped_rate"] == pytest.approx(0.5)
    assert result["nme_swap_corrected"] == pytest.approx(0.0, abs=1e-12) and result["nme_direct"] > 0
    assert result["relative_nme_reduction_if_swaps_were_fixed"] == pytest.approx(1.0)
    assert result["reading"] == "laterality confusion is a major error source"


def test_swap_test_stays_quiet_for_ordinary_noise():
    rng = np.random.default_rng(1)
    rows = [row_with(lambda p, t: p.__iadd__(rng.normal(0, 3, p.shape)), record=f"Image{i}:object-1") for i in range(40)]
    result = dg.swap_diagnostic(rows)
    assert result["clearly_swapped_rate"] == 0.0 and result["reading"] == "swaps are not the main error source"
    assert dg.swap_diagnostic([])["n_pairs"] == 0


# -------------------------------------------------------------------- baselines
def test_constant_baseline_matches_hand_computation():
    rows = [row_with(distal=False, rbl_mesial=v, record=f"Image{i}:object-1") for i, v in enumerate((10, 20, 40))]
    out = dg.constant_baseline(rows, train_gt_rbl=[10, 20, 60])         # median 20, mean 30: the two must differ
    assert out["n_surfaces"] == 3
    med, mean = out["constant_median"], out["constant_mean"]
    assert med["value"] == 20 and mean["value"] == pytest.approx(30)
    assert med["mae_pp"] == pytest.approx((10 + 0 + 20) / 3) and mean["mae_pp"] == pytest.approx((20 + 10 + 10) / 3)
    assert med["band_accuracy"] == pytest.approx(1 / 3)                 # truth bands 0,1,2 vs constant band 1
    assert med["bias_pp"] == pytest.approx(20 - (10 + 20 + 40) / 3) and mean["bias_pp"] == pytest.approx(30 - (10 + 20 + 40) / 3)
    assert dg.constant_baseline([], [1.0]) == {"n": 0}


def test_bias_by_band_separates_constant_offset_from_regression_to_the_mean():
    plan = {10: 20.0, 20: 25.0, 40: 35.0}                                # truth RBL -> predicted RBL
    rows = []
    for i, (truth, pred_rbl) in enumerate(plan.items()):
        def edit(pred, t, pred_rbl=pred_rbl):
            pred[1] = (100, 50 + pred_rbl * np.hypot(10, 120) / 100)
        rows.append(row_with(edit, distal=False, rbl_mesial=truth, record=f"Image{i}:object-1"))
    out = dg.bias_by_band(rows)
    assert out["mild(<15)"]["mean_signed_error_pp"] == pytest.approx(10.0)
    assert out["moderate(15-33)"]["mean_signed_error_pp"] == pytest.approx(5.0)
    assert out["advanced(>33)"]["mean_signed_error_pp"] == pytest.approx(-5.0)


# ---------------------------------------------------------------------- ensembles
def make_runs(n_objects=60, seeds=3, quiet=1.5, noisy=14.0, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    sigma = np.where(np.arange(n_objects) % 2 == 0, quiet, noisy)          # object-specific difficulty
    runs = []
    for _ in range(seeds):
        rows = []
        for i in range(n_objects):
            t, avail = target()
            pred = t + rng.normal(0, sigma[i], t.shape)
            rows.append(cv.make_row(f"Image{i}:object-1", 0, 0, t, avail, pred, np.full(LM, 0.9), 1.0))
        runs.append(rows)
    return runs, sigma


def test_ensemble_averaging_reduces_error_and_disagreement_tracks_difficulty():
    runs, sigma = make_runs()
    result = dg.ensemble_analysis({0: runs})
    single, ensemble = result["single_model"]["landmarks"]["nme_root_mean"], result["seed_ensemble"]["landmarks"]["nme_root_mean"]
    assert ensemble < 0.8 * single                                          # 3 independent seeds -> ~1/sqrt(3)
    assert result["spearman_disagreement_vs_object_nme"] > 0.5              # inter-seed spread flags the hard objects
    sweep = {row["keep_fraction"]: row for row in result["reject_by_disagreement_sweep"]}
    assert sweep[0.5]["nme_root"] < sweep[1.0]["nme_root"]                  # keeping the low-disagreement half is more accurate
    assert sweep[1.0]["n_objects"] == 60


def test_ensemble_rejects_misaligned_seed_runs():
    runs, _ = make_runs(n_objects=6)
    runs[1] = runs[1][::-1]
    with pytest.raises(ValueError, match="same validation objects"):
        dg.ensemble_rows(runs)
    assert dg.ensemble_analysis({0: runs[:1]}) == {"note": "need at least 2 seeds per fold"}


# --------------------------------------------------------------------- end to end
def _run(fold, seed, n=12):
    rng = np.random.default_rng(100 * fold + seed)
    rows = [row_with(lambda p, t: p.__iadd__(rng.normal(0, 4, p.shape)), record=f"Image{fold}{i}:object-1") for i in range(n)]
    return {"fold": fold, "seed": seed, "rows": rows, "train_gt_rbl": [12.0, 18.0, 25.0, 31.0]}


def test_analyze_runs_and_cli_roundtrip(tmp_path):
    runs = [_run(f, s) for f in (0, 1) for s in (42, 43)]
    for run in runs:
        folder = tmp_path / f"fold{run['fold']}_seed{run['seed']}"
        folder.mkdir()
        (folder / "val_rows.pkl").write_bytes(pickle.dumps(run))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"development_image_ids": sorted({r["image_id"] for run in runs for r in run["rows"]})}))
    assert dg.main(["analyze", "--output", str(tmp_path), "--manifest", str(manifest)]) == 0
    report = json.loads((tmp_path / "diagnostics.json").read_text())
    assert report["n_runs"] == 4 and set(report["constant_rbl_baseline_by_fold"]) == {"0", "1"}
    assert report["constant_median_mean_across_folds"]["mae_pp"] is not None
    assert "BL-m" in report["signed_errors_root_lengths"] and report["seed_ensemble"]["spearman_disagreement_vs_object_nme"] is not None
    empty = tmp_path / "empty"
    empty.mkdir()
    assert dg.main(["analyze", "--output", str(empty)]) == 2


def test_validation_partition_rejects_duplicate_image_across_folds_and_missing_manifest_image():
    duplicated = {0: [[vertical_row(record="ImageA:object-1")]],
                  1: [[vertical_row(record="ImageA:object-2")]]}
    with pytest.raises(ValueError, match="more than one fold"):
        dg.assert_validation_partition(duplicated, {"ImageA"})
    missing = {0: [[vertical_row(record="ImageA:object-1")]],
               1: [[vertical_row(record="ImageB:object-1")]]}
    with pytest.raises(ValueError, match="does not equal manifest development set"):
        dg.assert_validation_partition(missing, {"ImageA", "ImageB", "ImageC"})


# ================================================================ new diagnostics
def vertical_row(bl_pred_offset=(0.0, 0.0), cej_pred_offset=(0.0, 0.0), apex_pred_offset=(0.0, 0.0), bl_y=80.0, record="Image1:object-1"):
    """Single-root tooth with a perfectly vertical mesial axis: CEJ (100,50) -> apex RL-c (100,170); BL on the axis."""
    t, avail = np.zeros((LM, 2)), np.zeros(LM, bool)
    for i, xy in {0: (100, 50), 1: (100, bl_y), 6: (100, 170)}.items():
        t[i], avail[i] = xy, True
    pred = t.copy()
    pred[0] += cej_pred_offset
    pred[1] += bl_pred_offset
    pred[6] += apex_pred_offset
    return cv.make_row(record, 0, 0, t, avail, pred, np.full(LM, 0.9), 1.0)


def test_oracle_substitution_attributes_error_to_the_landmark_that_caused_it():
    rows = [vertical_row(bl_pred_offset=(0, 15), record=f"Image{i}:object-1") for i in range(5)] + \
           [vertical_row(apex_pred_offset=(0, -40), record=f"Image{i}:object-1") for i in range(5, 10)]
    out = dg.oracle_substitution(rows)
    # rows 0-4: BL is 15 px too apical on a 120 px root -> +12.5 pp when BL is predicted; rows 5-9: apex 40 px too coronal
    bl_only, apex_only, cej_only = out["predicted BL only"], out["predicted apex only"], out["predicted CEJ only"]
    assert cej_only["mae_pp"] == pytest.approx(0.0, abs=1e-9)
    assert bl_only["bias_pp"] == pytest.approx(0.5 * 100 * 15 / 120)                  # error only on half the surfaces
    root_short, truth = 80.0, 100 * 30 / 120.0
    assert apex_only["bias_pp"] == pytest.approx(0.5 * (100 * 30 / root_short - truth))
    both = out["all predicted (the model)"]
    assert both["mae_pp"] == pytest.approx(0.5 * (100 * 15 / 120) + 0.5 * (100 * 30 / root_short - truth))
    assert both["n"] == 10 and out["predicted BL+apex"]["mae_pp"] == pytest.approx(both["mae_pp"])


def test_oracle_substitution_counts_unassessable_substitutions():
    row = vertical_row(cej_pred_offset=(0, 118))                           # predicted CEJ lands 2 px from the apex: root < 5 px
    out = dg.oracle_substitution([row])
    assert out["predicted CEJ only"]["unassessable_rate"] == 1.0 and out["predicted CEJ only"]["n"] == 0


def test_prediction_information_recovers_a_planted_linear_relationship():
    rows = []
    for i, true_rbl in enumerate(np.linspace(5, 45, 12)):
        pred_rbl = 2 * true_rbl + 10                                       # over-confident, offset, but perfectly monotone
        rows.append(vertical_row(bl_pred_offset=(0, (pred_rbl - true_rbl) * 1.2), bl_y=50 + true_rbl * 1.2, record=f"Image{i}:object-1"))
    info = dg.prediction_information(rows)
    assert info["spearman_pred_vs_truth"] == pytest.approx(1.0)
    assert info["truth_on_pred_slope"] == pytest.approx(0.5, abs=1e-6) and info["truth_on_pred_intercept_pp"] == pytest.approx(-5.0, abs=1e-6)
    assert info["r_squared"] == pytest.approx(1.0) and info["reading_slope"] == "predictions track true RBL only partly"
    assert info["mean_predicted_rbl"] > info["mean_true_rbl"]


def test_uninformative_predictions_are_flagged():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        true_rbl = rng.uniform(5, 45)
        pred_rbl = rng.uniform(30, 40)                                     # ignores the truth
        rows.append(vertical_row(bl_pred_offset=(0, (pred_rbl - true_rbl) * 1.2), bl_y=50 + true_rbl * 1.2, record=f"Image{i}:object-1"))
    info = dg.prediction_information(rows)
    assert info["truth_on_pred_slope"] < 0.3 and info["reading_slope"] == "predictions carry little information about true RBL"
    assert dg.prediction_information([])["n"] == 0


def test_axial_projection_removes_the_bias_that_perpendicular_error_adds_to_the_euclidean_distance():
    rows = [vertical_row(bl_pred_offset=(20, 0), record=f"Image{i}:object-1") for i in range(10)]   # BL 20 px sideways, none along the axis
    info = dg.prediction_information(rows)
    assert info["euclidean"]["bias_pp"] == pytest.approx(100 * (np.hypot(30, 20) - 30) / 120)       # inflated: sqrt(30^2+20^2)
    assert info["euclidean"]["bias_pp"] > 4
    assert info["axial_projection_same_definition"]["bias_pp"] == pytest.approx(0.0, abs=1e-9)
    assert info["axial_projection_same_definition"]["mae_pp"] == pytest.approx(0.0, abs=1e-9)


def test_orientation_split_isolates_an_effect_that_exists_on_one_image_side_only():
    def mirrored(pred_edit, record):
        t, avail = np.zeros((LM, 2)), np.zeros(LM, bool)
        for i, xy in {0: (130, 50), 1: (130, 80), 3: (100, 50), 4: (100, 90), 6: (110, 170)}.items():
            t[i], avail[i] = xy, True                                      # mesial on the image RIGHT
        pred = t.copy()
        pred_edit(pred, t)
        return cv.make_row(record, 0, 0, t, avail, pred, np.full(LM, 0.9), 1.0)

    def left_edit(pred, t):
        pred[0] = t[0] + 10 * U_M                                          # mesial-left objects: CEJ-m 10 px too apical
    def right_edit(pred, t):
        pred[0] = t[0] + np.array([8.0, 0.0])                              # mesial-right objects: CEJ-m 8 px toward image right
    rows = [row_with(left_edit, record=f"Image{i}:object-1") for i in range(6)] + [mirrored(right_edit, f"Image{i}:object-1") for i in range(6, 12)]
    out = dg.signed_by_orientation(rows)
    left, right = out["mesial_left"]["CEJ-m"], out["mesial_right"]["CEJ-m"]
    assert left["n"] == 6 and right["n"] == 6
    assert left["mean_along_root"] == pytest.approx(10 / ROOT_SCALE)
    assert abs(right["mean_along_root"]) < abs(left["mean_along_root"])
    assert right["mean_dx_image_right_positive"] == pytest.approx(8 / np.mean([np.hypot(20, 120), np.hypot(10, 120)]))
    assert left["mean_dx_image_right_positive"] == pytest.approx(10 * U_M[0] / ROOT_SCALE)


def test_new_sections_appear_in_the_end_to_end_report(tmp_path):
    runs = [_run(f, s) for f in (0, 1) for s in (42, 43)]
    report = dg.analyze_runs(runs)
    assert {"oracle_substitution", "prediction_information", "signed_error_by_image_orientation"} <= set(report)
    dg.print_report(report)                                                # must not raise


def test_prediction_information_handles_constant_predictions_without_nan():
    rows = [vertical_row(record=f"Image{i}:object-1", bl_y=50 + 6 * (i + 1)) for i in range(5)]
    for r in rows:
        r["prediction"] = r["target"].copy()
        r["prediction"][1] = (100.0, 80.0)                                 # every prediction identical: RBL 25
    info = dg.prediction_information(rows)
    assert "note" in info and "truth_on_pred_slope" not in info
    assert info["euclidean"]["mae_pp"] is not None and info["axial_projection_same_definition"]["mae_pp"] is not None   # still reported
    json.dumps(cv.jsonable(info))                                          # stays serialisable


def test_skill_vs_constant_uses_other_fold_same_definition_reference():
    # Fold 0 must use fold 1's axial target as its constant, and vice versa;
    # the test deliberately does not provide cached training values.
    fold0_a = [vertical_row(bl_pred_offset=(0, 12), bl_y=74, record="Image1:object-1")]
    fold0_b = [vertical_row(bl_pred_offset=(0, 18), bl_y=74, record="Image1:object-1")]
    fold1_a = [vertical_row(bl_pred_offset=(0, 6), bl_y=98, record="Image2:object-1")]
    fold1_b = [vertical_row(bl_pred_offset=(0, 10), bl_y=98, record="Image2:object-1")]
    result = dg.skill_vs_constant({0: dg.ensemble_rows([fold0_a, fold0_b])[0],
                                   1: dg.ensemble_rows([fold1_a, fold1_b])[0]}, boot=50)
    expected0 = dg.axial_rbl(fold1_a[0]["target"], 0, "mesial", fold1_a[0]["avail"])
    expected1 = dg.axial_rbl(fold0_a[0]["target"], 0, "mesial", fold0_a[0]["avail"])
    axial = result["axial"]
    assert axial["per_fold"][0]["constant_pp"] == pytest.approx(expected0)
    assert axial["per_fold"][1]["constant_pp"] == pytest.approx(expected1)
    assert axial["fold_wins_model_over_constant"]["total"] == 2
    assert axial["n_images"] == 2


def test_duplicate_annotation_variability_is_descriptive_not_a_noise_floor():
    empty = dg.annotation_variability(None)
    assert empty["n_pairs"] == 0 and "NOT_AVAILABLE" in empty["interpretation"]
    audit = {"duplicate_pair_annotation_variability": [{"a": "Image92", "b": "Image96", "matched_objects": 4}]}
    report = dg.annotation_variability(audit)
    assert report["n_pairs"] == 1 and "not a general annotation-noise floor" in report["interpretation"]
