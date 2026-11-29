"""Tests for train_perio_kpt_cv (numpy/manifest logic only; no torch required)."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

import train_perio_kpt_cv as cv

LM = len(cv.LANDMARKS)


# Compare with the live project implementation so upstream changes cannot drift silently.
from app.perio_kpt_landmarks.geometry import calculate_rbl as _ref_calculate_rbl
from app.perio_kpt_landmarks.schema import rbl_indices as _ref_indices


def test_rbl_geometry_is_equivalent_to_the_project_implementation():
    rng = np.random.default_rng(0)
    seen = {"assessable": 0, "not_assessable": 0}
    for _ in range(4000):
        class_id = int(rng.integers(0, 3))
        surface = "mesial" if rng.random() < 0.5 else "distal"
        points = rng.uniform(0, 256, (LM, 2))
        if rng.random() < 0.3:                                   # make short roots / near-degenerate geometry common
            points[6] = points[0] + rng.normal(0, 3, 2)
            points[2] = points[0] + rng.normal(0, 3, 2)
        available = rng.random(LM) < 0.85
        reference = _ref_calculate_rbl([tuple(p) if a else None for p, a in zip(points, available)],
                                       surface, indices=_ref_indices(class_id, surface))
        mine = cv.rbl_from_points(points, available, class_id, surface)
        assert mine["status"] == reference["status"]
        if reference["status"] == "assessable":
            assert mine["rbl_percent"] == pytest.approx(reference["rbl_percent"], rel=1e-12)
        else:
            assert mine["reason"] == reference["reason"]
        seen[reference["status"]] += 1
    assert seen["assessable"] > 200 and seen["not_assessable"] > 200   # both branches really exercised


def test_band_cut_points():
    assert [cv.band_index(v) for v in (0, 14.99, 15.0, 33.0, 33.01, 100)] == [0, 0, 1, 1, 2, 2]


# ---------------------------------------------------------------------------- rows
def _target():
    t = np.zeros((LM, 2))
    avail = np.zeros(LM, bool)
    for index, xy in {0: (100, 50), 1: (100, 80), 3: (130, 50), 4: (130, 90), 6: (110, 170)}.items():
        t[index] = xy
        avail[index] = True
    return t, avail


def _row(shift=(0.0, 0.0), conf=0.9, record="Image3:object-1", true_class=0, pred_class=0, scale=2.0, edit=None):
    target, avail = _target()
    prediction = target + np.asarray(shift)
    if edit:
        edit(prediction)
    return cv.make_row(record, true_class, pred_class, target, avail, prediction, np.full(LM, conf), scale)


ROOT_M, ROOT_D = np.hypot(10, 120), np.hypot(20, 120)
ROOT_SCALE = (ROOT_M + ROOT_D) / 2


def test_make_row_parses_image_id():
    assert _row().__getitem__("image_id") == "Image3"
    assert cv.make_row("Image144_1:object-12", 0, 0, np.zeros((LM, 2)), np.ones(LM, bool), np.zeros((LM, 2)), np.ones(LM), 1)["image_id"] == "Image144_1"


def test_uniform_shift_gives_known_nme_pck_and_zero_rbl_error():
    summary = cv.summarize_rows([_row(shift=(3.0, 4.0))])                  # every landmark off by exactly 5 px
    lm = summary["landmarks"]
    assert lm["n"] == 5 and lm["mean_px_crop"] == pytest.approx(5.0)
    assert lm["mean_px_original"] == pytest.approx(5.0 / 2.0)               # divided by the crop scale
    assert lm["nme_root_mean"] == pytest.approx(5.0 / ROOT_SCALE)
    assert lm["pck_root_0.10"] == 1.0 and lm["pck_root_0.20"] == 1.0
    rbl = summary["rbl"]
    assert rbl["gt_assessable_surfaces"] == 2 and rbl["paired_assessable"] == 2
    assert rbl["mae_pp"] == pytest.approx(0.0, abs=1e-9) and rbl["unassessable_rate"] == 0.0
    assert summary["bands"]["accuracy_all"] == 1.0


def test_rbl_error_bias_and_band_change_are_computed():
    # push BL-m 20 px further apical: bone distance 30 -> 50 along the root axis
    def edit(pred):
        pred[1] = pred[1] + (0, 20)
    summary = cv.summarize_rows([_row(edit=edit)])
    gt_m, pr_m = 100 * 30 / ROOT_M, 100 * 50 / ROOT_M                      # 24.9 -> 41.5: moderate -> advanced
    assert summary["rbl"]["bias_pp"] == pytest.approx((pr_m - gt_m) / 2)    # distal unchanged
    assert summary["rbl"]["mae_pp"] == pytest.approx((pr_m - gt_m) / 2)
    assert cv.band_index(gt_m) == 1 and cv.band_index(pr_m) == 2
    assert summary["bands"]["accuracy_all"] == pytest.approx(0.5)           # mesial wrong, distal right


def test_unassessable_prediction_counts_as_missing_not_as_zero_error():
    def edit(pred):
        pred[0] = pred[6] + (0, 1)                                          # CEJ-m collapsed onto the apex: root length < 5 px
    summary = cv.summarize_rows([_row(edit=edit)])
    assert summary["rbl"]["unassessable_rate"] == pytest.approx(0.5)
    assert summary["rbl"]["paired_assessable"] == 1
    assert summary["bands"]["accuracy_all"] == pytest.approx(0.5)           # the invalid surface can never be 'correct'


def test_band_metrics_against_hand_computation_and_sklearn():
    truth = np.array([0, 1, 2, 2, 1])
    pred = np.array([0, 1, 1, -1, 2])
    metrics = cv.band_metrics(truth, pred)
    assert metrics["accuracy_all"] == pytest.approx(2 / 5)
    assert metrics["accuracy_assessable"] == pytest.approx(2 / 4)
    assert metrics["macro_f1"] == pytest.approx(0.5)                        # (1 + 0.5 + 0) / 3
    keep = pred >= 0
    assert metrics["qwk_assessable"] == pytest.approx(cohen_kappa_score(truth[keep], pred[keep], labels=[0, 1, 2], weights="quadratic"))
    assert cv.band_metrics(np.array([]), np.array([]))["n"] == 0


def test_rejection_sweep_trades_coverage_for_accuracy():
    good = _row(conf=0.9, record="Image1:object-1")
    bad = _row(conf=0.1, record="Image2:object-1", edit=lambda p: p.__setitem__(1, p[1] + (0, 20)))   # confident-wrong is rare; low-confidence error
    sweep = {s["min_confidence"]: s for s in cv.summarize_rows([good, bad])["rejection_sweep"]}
    assert sweep[0.0]["coverage"] == 1.0 and sweep[0.5]["coverage"] == pytest.approx(0.5)
    assert sweep[0.5]["rbl_mae_pp"] == pytest.approx(0.0, abs=1e-9)
    assert sweep[0.0]["rbl_mae_pp"] > sweep[0.5]["rbl_mae_pp"]
    assert sweep[0.5]["band_accuracy"] == 1.0


def test_empty_input_does_not_crash():
    summary = cv.summarize_rows([])
    assert summary["n_objects"] == 0 and summary["rbl"]["mae_pp"] is None and cv.bootstrap_rbl_mae([]) is None


def test_prediction_uses_the_apex_of_the_predicted_class_not_the_true_class():
    def edit(pred):
        pred[2] = (100.0, 170.0)         # RL-m: the mesial apex a DOUBLE-root tooth would use -> RBL 25.00
        # RL-c (index 6) keeps the true single-root apex (110, 170)           -> RBL 24.91
    single = cv.object_stats(_row(true_class=0, pred_class=0, edit=edit))["surfaces"]["mesial"]["pred"]
    double = cv.object_stats(_row(true_class=0, pred_class=1, edit=edit))["surfaces"]["mesial"]["pred"]
    assert single["rbl_percent"] == pytest.approx(100 * 30 / np.hypot(10, 120))
    assert double["rbl_percent"] == pytest.approx(100 * 30 / 120.0)
    assert double["rbl_percent"] != pytest.approx(single["rbl_percent"])
    # the distal surface of a double-root prediction needs RL-d (index 5), which this prediction leaves at (0, 0)
    summary = cv.summarize_rows([_row(true_class=0, pred_class=1, edit=edit)])
    assert summary["class"]["accuracy"] == 0.0
    assert summary["rbl"]["unassessable_rate"] == pytest.approx(0.5)


def test_bootstrap_is_deterministic_and_covers_the_estimate():
    rows = []
    for i in range(30):
        rows.append(_row(record=f"Image{i}:object-1", edit=lambda p, i=i: p.__setitem__(1, p[1] + (0, i % 7))))
    point = cv.summarize_rows(rows)["rbl"]["mae_pp"]
    first = cv.bootstrap_rbl_mae(rows, boot=300, seed=5)
    assert first == cv.bootstrap_rbl_mae(rows, boot=300, seed=5)
    assert first[0] <= point <= first[1]


# ------------------------------------------------------------------ jitter + manifest
def test_jitter_box_stays_valid_and_is_deterministic():
    box = (0.5, 0.5, 0.4, 0.9)
    assert cv.jitter_box(box, 0.0, np.random.default_rng(0)) == box
    for seed in range(300):
        cx, cy, w, h = cv.jitter_box((0.05, 0.95, 0.1, 0.2), 0.2, np.random.default_rng(seed))
        assert 0 <= cx - w / 2 and cx + w / 2 <= 1 + 1e-12 and 0 <= cy - h / 2 and cy + h / 2 <= 1 + 1e-12 and w > 0 and h > 0
    assert cv.jitter_box(box, 0.1, np.random.default_rng(3)) == cv.jitter_box(box, 0.1, np.random.default_rng(3))
    assert cv.jitter_box(box, 0.1, np.random.default_rng(3)) != cv.jitter_box(box, 0.1, np.random.default_rng(4))


def _manifest():
    sources = [{"image_id": i, "image_sha256": h} for i, h in
               (("a", "H1"), ("b", "H1"), ("c", "H2"), ("d", "H3"), ("e", "H4"), ("h", "H2"), ("k", "H5"))]
    folds = [{"fold": 0, "train_image_ids": ["b", "c", "d"], "validation_image_ids": ["a", "e"]},
             {"fold": 1, "train_image_ids": ["a", "c", "e"], "validation_image_ids": ["b", "d"]},
             {"fold": 2, "train_image_ids": ["a", "b", "d"], "validation_image_ids": ["c", "e"]}]
    return {"sources": sources, "folds": folds, "development_image_ids": list("abcde"), "holdout_image_ids": ["h", "k"]}


def test_leaky_validation_images_are_exactly_those_with_a_twin_in_training():
    m = _manifest()
    assert cv.leaky_validation_images(m, 0) == {"a"}        # b (identical to a) is in fold-0 training
    assert cv.leaky_validation_images(m, 1) == {"b"}
    assert cv.leaky_validation_images(m, 2) == set()        # a and b both in training, neither validated


def test_holdout_twins_are_found():
    assert cv.holdout_twin_images(_manifest()) == {"h"}      # h is pixel-identical to development image c


def test_verify_sources_detects_missing_and_tampered_files(tmp_path):
    (tmp_path / "x").mkdir()
    img, lab = tmp_path / "x/i.png", tmp_path / "x/i.txt"
    img.write_bytes(b"image-bytes")
    lab.write_bytes(b"label-bytes")
    source = {"image_path": "x/i.png", "image_sha256": cv.sha256_file(img), "label_path": "x/i.txt", "label_sha256": cv.sha256_file(lab)}
    manifest = {"sources": [source]}
    assert cv.verify_sources(manifest, tmp_path) == []
    lab.write_bytes(b"tampered")
    img.unlink()
    problems = "\n".join(cv.verify_sources(manifest, tmp_path))
    assert "hash mismatch label" in problems and "missing image" in problems


# ---------------------------------------------------------------------- aggregation
def test_aggregation_ignores_missing_values_and_uses_sample_sd():
    summaries = [{"landmarks": {"nme_root_mean": 0.10}, "rbl": {"mae_pp": 5.0}},
                 {"landmarks": {"nme_root_mean": 0.20}, "rbl": {"mae_pp": None}},
                 {"landmarks": {"nme_root_mean": 0.30}, "rbl": {"mae_pp": 7.0}}]
    aggregate = cv.aggregate_runs(summaries)
    assert aggregate["nme_root"]["mean"] == pytest.approx(0.2) and aggregate["nme_root"]["sd"] == pytest.approx(np.std([.1, .2, .3], ddof=1))
    assert aggregate["rbl_mae_pp"]["n"] == 2 and aggregate["rbl_mae_pp"]["mean"] == pytest.approx(6.0)
    assert aggregate["band_qwk"] is None


def test_selection_value_and_jsonable():
    summary = {"landmarks": {"nme_root_mean": 0.12}, "rbl": {"mae_pp": 4.5}}
    assert cv.selection_value(summary, "nme_root") == 0.12 and cv.selection_value(summary, "rbl_mae") == 4.5
    assert cv.selection_value({}, "nme_root") == float("inf")
    import json
    from pathlib import Path
    assert json.loads(json.dumps(cv.jsonable({"a": np.float32(0.5), "b": np.arange(2), "c": Path("p"), "d": {1, 2}}))) == \
        {"a": 0.5, "b": [0, 1], "c": str(Path("p")), "d": [1, 2]}


def test_rejection_threshold_is_inclusive_and_zero_means_no_rejection():
    exactly = _row(conf=0.3, record="Image1:object-1")
    zero_conf = _row(conf=0.0, record="Image2:object-1")
    sweep = {s["min_confidence"]: s for s in cv.summarize_rows([exactly, zero_conf])["rejection_sweep"]}
    assert sweep[0.0]["coverage"] == 1.0                       # tau = 0 must keep even a confidence of exactly 0
    assert sweep[0.3]["coverage"] == pytest.approx(0.5)        # confidence == tau is accepted (>=), 0.0 is rejected
    assert sweep[0.4]["coverage"] == 0.0


def test_min_confidence_uses_only_the_landmarks_the_predicted_class_needs():
    def confidences(index_value_pairs):
        c = np.full(LM, 0.9)
        for index, value in index_value_pairs:
            c[index] = value
        return c
    target, avail = _target()
    # RL-c (6) is unreliable; RL-m (2) is reliable. A single-root prediction needs RL-c, a double-root one needs RL-m.
    conf = confidences([(6, 0.15)])
    single = cv.make_row("Image1:object-1", 0, 0, target, avail, target, conf, 1.0)
    double = cv.make_row("Image1:object-1", 0, 1, target, avail, target, conf, 1.0)
    assert cv.object_stats(single)["surfaces"]["mesial"]["min_conf"] == pytest.approx(0.15)
    assert cv.object_stats(double)["surfaces"]["mesial"]["min_conf"] == pytest.approx(0.9)

@pytest.mark.parametrize("changed", [{"smoke": False}, {"arch": "v2"}, {"lr": 0.01}])
def test_resume_rejects_changed_configuration(tmp_path, changed):
    from argparse import Namespace
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    args = Namespace(smoke=True, arch="v1", lr=0.001, final_holdout=False)
    cv.guard_run_configuration(tmp_path, args, manifest)
    cv.guard_run_configuration(tmp_path, args, manifest)
    with pytest.raises(ValueError, match="configuration differs"):
        cv.guard_run_configuration(tmp_path, Namespace(**{**vars(args), **changed}), manifest)


def test_resume_rejects_changed_manifest(tmp_path):
    from argparse import Namespace
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    args = Namespace(smoke=False, final_holdout=False)
    cv.guard_run_configuration(tmp_path, args, manifest)
    manifest.write_text('{"changed": true}')
    with pytest.raises(ValueError, match="configuration differs"):
        cv.guard_run_configuration(tmp_path, args, manifest)


def test_dataset_class_is_spawn_picklable():
    import pickle
    cls = cv.make_dataset_class()
    assert pickle.loads(pickle.dumps(cls)) is cls


def test_partial_accumulation_group_has_full_gradient_weight():
    import torch
    from argparse import Namespace
    args = Namespace(amp=False, imagenet_normalize=False, arch="v1", geometry=False, accum=2, cooldown=0)
    def run(accum):
        args.accum = accum
        model = torch.nn.Conv2d(3, LM, 1)
        torch.nn.init.zeros_(model.weight)
        torch.nn.init.zeros_(model.bias)
        batch = {"image": torch.ones(1, 3, 4, 4), "target": torch.ones(1, LM, 4, 4),
                 "availability": torch.ones(1, LM), "valid_content": torch.ones(1, 4, 4),
                 "class_id": torch.zeros(1, dtype=torch.long), "points": torch.ones(1, LM, 2)}
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        cv.train_epoch(model, [batch], torch.device("cpu"), args, optimizer,
                       torch.amp.GradScaler("cuda", enabled=False), None)
        return model.weight.detach()
    torch.testing.assert_close(run(2), run(1))
