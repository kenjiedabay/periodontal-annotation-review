"""Golden fixtures for legacy_evaluator_v1.

Layer 1 (self-consistency): a reference of the written definitions reproduces the
hand constants. It checks fixture arithmetic only, not the evaluator.
Layer 2 (conformance): each production implementation, reached through a thin
ProductionAdapter, must reproduce the same constants.
Delegation test: a spy proves the adapter calls its canonical evaluator exactly once
and passes the result through. The string lint is only a heuristic.
"""
from __future__ import annotations
import inspect, json, math
from pathlib import Path
import pytest
from app.perio_kpt_landmarks.legacy_evaluator_v1 import (
    evaluate_object_cv_runner, evaluate_object_geometry, summarize_surfaces,
)

FX = json.loads(Path(__file__).with_name("golden_evaluator_fixtures_legacy_v1.json").read_text(encoding="utf-8"))
TOL_N, TOL_R = FX["tolerance_abs"]["nme"], FX["tolerance_abs"]["rbl_pct"]
GATE_UP = FX["definitions_proposed_for_review"]["projection_gate_upper"]
MIN_L = FX["definitions_proposed_for_review"]["min_root_length_px"]


# ------------------------------------------------------------ reference
def _root_landmark(points, class_id, s):
    if class_id == 0:
        return points.get("RL-c")
    if class_id in (1, 2):
        return points.get(f"RL-{s}")
    raise ValueError(f"unsupported class_id {class_id}")


def ref_nme(gt, pred, class_id):
    roots = {}
    for s in ("m", "d"):
        cej, rl = gt.get(f"CEJ-{s}"), _root_landmark(gt, class_id, s)
        if cej and rl:
            roots[s] = math.dist(cej, rl)
    mean_root = sum(roots.values()) / len(roots)
    nme = {k: math.dist(gt[k], pred[k]) / mean_root for k in gt if gt[k] and pred.get(k)}
    return roots, mean_root, nme


def ref_rbl(points, class_id, s="m"):
    cej, bl, rl = points.get(f"CEJ-{s}"), points.get(f"BL-{s}"), _root_landmark(points, class_id, s)
    if not (cej and bl and rl):
        return "not_assessable", None, "missing_landmarks"
    L = math.dist(cej, rl)
    if L < MIN_L:
        return "not_assessable", None, "invalid_root_length"
    p = ((bl[0]-cej[0])*(rl[0]-cej[0]) + (bl[1]-cej[1])*(rl[1]-cej[1])) / (L * L)
    if p < 0 or p > GATE_UP:
        return "not_assessable", None, "implausible_bone_projection"
    return "assessable", 100.0 * math.dist(cej, bl) / L, None


def ref_summary(rows):
    gt = [r for r in rows if r["gt_status"] == "assessable"]
    ok = [r for r in gt if r["pred_status"] == "assessable"]
    errs = [r["pred_rbl_pct"] - r["gt_rbl_pct"] for r in ok]
    out = {"n_gt_assessable": len(gt), "n_pred_assessable": len(ok),
           "unassessable_rate": (len(gt) - len(ok)) / len(gt)}
    if errs:
        out.update(mae_pp=sum(map(abs, errs)) / len(errs),
                   rmse_pp=math.sqrt(sum(e * e for e in errs) / len(errs)))
    else:
        out.update(mae_pp=None, rmse_pp=None, bias_pp=None)
    return out


# -------------------------------------------------------------- adapter
class ProductionAdapter:
    """Thin pass-through to ONE canonical evaluator. No metric logic here.

    canonical_object(gt_points, pred_points, class_id) must return
      {"root_lengths": {"m": float, ...}, "mean_root_length": float,
       "nme_by_landmark": {name: float},
       "pck_hit": {name: {"0.10": bool, "0.20": bool}},
       "surfaces": {"m": {"pred": {"status": str, "rbl_pct": float|None, "reason": str|None}}}}
    canonical_summary(rows) takes rows with gt_status, gt_rbl_pct, pred_status,
      pred_rbl_pct, pred_reason and returns n_gt_assessable, n_pred_assessable,
      mae_pp, rmse_pp, bias_pp, unassessable_rate.
    """
    def __init__(self, canonical_object=None, canonical_summary=None):
        self._obj, self._sum = canonical_object, canonical_summary

    def evaluate_object(self, gt_points, pred_points, class_id):
        if self._obj is None:
            raise NotImplementedError("wire canonical_object")
        return self._obj(gt_points, pred_points, class_id)

    def summarize(self, rows):
        if self._sum is None:
            raise NotImplementedError("wire canonical_summary")
        return self._sum(rows)


# Until one canonical module exists, test both copies (this exposes 41.15 vs 41.29 causes).
IMPLEMENTATIONS = [
    ("geometry_py", ProductionAdapter(evaluate_object_geometry, summarize_surfaces)),
    ("cv_runner", ProductionAdapter(evaluate_object_cv_runner, summarize_surfaces)),
]
IMPL = [pytest.param(a, id=n) for n, a in IMPLEMENTATIONS]


def test_adapter_delegates_once_and_passes_through():
    sentinel_obj, sentinel_sum, calls = {"x": 1}, {"y": 2}, []
    def obj(g, p, c): calls.append(("obj", g, p, c)); return sentinel_obj
    def summ(r): calls.append(("sum", r)); return sentinel_sum
    a = ProductionAdapter(obj, summ)
    assert a.evaluate_object({"a": 1}, {"b": 2}, 1) is sentinel_obj
    assert a.summarize([1]) is sentinel_sum
    assert calls == [("obj", {"a": 1}, {"b": 2}, 1), ("sum", [1])]


def test_adapter_string_lint_heuristic_only():
    src = inspect.getsource(ProductionAdapter)
    for banned in ("math.", "sqrt", "hypot", "linalg", "numpy"):
        assert banned not in src, f"adapter appears to compute metrics ({banned})"


def test_structure_and_unresolved_gate():
    text = json.dumps(FX).lower()
    assert "evaluator_hash" not in text and "sha256" not in text
    for group in ("nme_cases", "rbl_cases", "surface_summary_cases"):
        for c in FX[group]:
            assert c.get("derivation") and c.get("expected") is not None, c["id"]
    for g in ("nme_cases", "rbl_cases"):
        for c in FX[g]:
            assert c["class_id"] in (0, 1, 2), c["id"]
    for c in FX["rbl_cases"]:
        e = c["expected"]
        assert (e["status"] == "assessable") == (e["reason"] is None), c["id"]
    for c in FX["unresolved_cases_not_frozen"]["cases"]:
        assert "expected" not in c, f"{c['id']} gained 'expected': move it to a frozen group"


# ---------------------------------------------- layer 1: self-consistency
@pytest.mark.parametrize("case", FX["nme_cases"], ids=lambda c: c["id"])
def test_ref_nme(case):
    roots, mean_root, nme = ref_nme(case["gt"], case["pred"], case["class_id"])
    e = case["expected"]
    assert mean_root == pytest.approx(e["mean_root_length"], abs=TOL_N)
    if "root_lengths" in e:
        assert roots == pytest.approx(e["root_lengths"], abs=TOL_N)
    for k, v in e["nme_by_landmark"].items():
        assert nme[k] == pytest.approx(v, abs=TOL_N)
        for t, hit in e["pck_hit"][k].items():
            assert (nme[k] <= float(t)) == hit


@pytest.mark.parametrize("case", FX["rbl_cases"], ids=lambda c: c["id"])
def test_ref_rbl(case):
    status, value, reason = ref_rbl(case["points"], case["class_id"])
    e = case["expected"]
    assert (status, reason) == (e["status"], e["reason"])
    if e["rbl_pct"] is None:
        assert value is None
    else:
        assert value == pytest.approx(e["rbl_pct"], abs=TOL_R)


@pytest.mark.parametrize("case", FX["surface_summary_cases"], ids=lambda c: c["id"])
def test_ref_summary(case):
    got = ref_summary(case["rows"])
    for k, want in case["expected"].items():
        if want is None:
            assert got[k] is None, k
        else:
            assert got[k] == pytest.approx(want, abs=1e-6), k


# ---------------------------------------------- layer 2: conformance
@pytest.mark.parametrize("adapter", IMPL)
@pytest.mark.parametrize("case", FX["nme_cases"], ids=lambda c: c["id"])
def test_evaluator_nme(adapter, case):
    out, e = adapter.evaluate_object(case["gt"], case["pred"], case["class_id"]), case["expected"]
    assert out["mean_root_length"] == pytest.approx(e["mean_root_length"], abs=TOL_N)
    if "root_lengths" in e:
        assert out["root_lengths"] == pytest.approx(e["root_lengths"], abs=TOL_N)
    for k, v in e["nme_by_landmark"].items():
        assert out["nme_by_landmark"][k] == pytest.approx(v, abs=TOL_N)
        assert out["pck_hit"][k] == e["pck_hit"][k]  # boundary cases NME-L4/L5 pin <=


@pytest.mark.parametrize("adapter", IMPL)
@pytest.mark.parametrize("case", FX["rbl_cases"], ids=lambda c: c["id"])
def test_evaluator_rbl(adapter, case):
    pred = adapter.evaluate_object(case["points"], case["points"], case["class_id"])["surfaces"]["m"]["pred"]
    e = case["expected"]
    assert pred["status"] == e["status"]
    assert pred.get("reason") == e["reason"]
    if e["rbl_pct"] is None:
        assert pred["rbl_pct"] is None
    else:
        assert pred["rbl_pct"] == pytest.approx(e["rbl_pct"], abs=TOL_R)


@pytest.mark.parametrize("adapter", IMPL)
@pytest.mark.parametrize("case", FX["surface_summary_cases"], ids=lambda c: c["id"])
def test_evaluator_summary(adapter, case):
    got = adapter.summarize(case["rows"])
    for k, want in case["expected"].items():
        if want is None:
            assert got[k] is None, k
        else:
            assert got[k] == pytest.approx(want, abs=1e-6), k


# Unfrozen items: pin current production behavior separately from the golden
# fixture. They remain unavailable as fixture expectations pending review.
def test_u3_current_nonfinite_and_missing_precedence():
    finite = {"CEJ-m": [0, 0], "BL-m": [1, 0], "RL-m": [10, 0]}
    nan_cej = {**finite, "CEJ-m": [float("nan"), 0]}
    nan_bl = {**finite, "BL-m": [float("nan"), 0]}
    missing = {"CEJ-m": None, "BL-m": [float("nan"), 0], "RL-m": [10, 0]}
    assert evaluate_object_geometry(nan_cej, nan_cej, 1)["surfaces"]["m"]["pred"]["reason"] == "invalid_root_length"
    assert evaluate_object_geometry(nan_bl, nan_bl, 1)["surfaces"]["m"]["pred"]["reason"] == "non_finite_geometry"
    assert evaluate_object_geometry(missing, missing, 1)["surfaces"]["m"]["pred"]["reason"] == "missing_landmarks"


def test_u4_u8_current_nme_and_bias_behavior():
    no_roots = evaluate_object_geometry({"CEJ-m": None}, {}, 1)
    assert no_roots["mean_root_length"] is None and no_roots["nme_by_landmark"] == {}
    result = summarize_surfaces([{"gt_status": "assessable", "gt_rbl_pct": 10.0,
                                  "pred_status": "assessable", "pred_rbl_pct": 13.0, "pred_reason": None}])
    assert result["bias_pp"] == pytest.approx(3.0)  # current convention: prediction minus ground truth
