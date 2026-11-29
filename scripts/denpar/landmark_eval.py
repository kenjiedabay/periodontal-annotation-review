"""Score CEJ/apex landmark predictions on DenPAR in tooth-relative units, then as bone-loss error.
Validation/Training only (Testing is deliberately unsupported). Read-only. No pandas.

Units
  * Point error = pixel error (original resolution) / the tooth's own length (principal axis of its mask).
  * Bone loss % = dist(CEJ, crest) / dist(mid-CEJ, apex), exactly as in measure_boneloss_masks.py.
  * Error = predicted % - annotation-derived % (a geometric heuristic, NOT clinical truth).

Assumptions (also written to the output JSON)
  * Tooth masks/boxes are ground truth ("oracle teeth"); tooth segmentation error is not included.
  * Predicted percentages are clipped to [0, 100] before error is computed; raw >100 counts are reported.
  * MAE must be read together with coverage (how many ground-truth sites got a prediction).

Prediction sources
  --landmark-checkpoint  baseline SmallUNet CEJ/apex checkpoint (train_denpar_landmarks.py format)
  --points-json          any model: {"<image_id>": {"cej": [[x,y,score],...], "apex": [[x,y,score],...]}}
                         in ORIGINAL pixel coordinates (score optional)
  --boneline-checkpoint  bone-line checkpoint (v1/v2 SmallUNet or v3 resnet18_unet); needed for S2 and S3
  --oracle               feed ground truth back in as predictions (pipeline sanity check)

Examples (project root)
  python scripts/denpar/landmark_eval.py --oracle --out-dir artifacts/landmark-eval-oracle
  python scripts/denpar/landmark_eval.py --out-dir artifacts/landmark-eval-baseline \
      --boneline-checkpoint models/bone_line_resnet18_unet_384_v3_tol9/best.pt \
      --overlay-dir artifacts/landmark-eval-baseline/overlays
"""
import argparse, csv, json, math, re, sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

try:
    from sklearn.metrics import cohen_kappa_score
except Exception:  # kappa is optional
    cohen_kappa_score = None


# ---------------- geometry / io ----------------
def stage_of(p):
    return 0 if p < 15 else 1 if p <= 33 else 2


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def densify(line, step=2.0):
    pts = []
    for a, b in zip(line[:-1], line[1:]):
        n = max(1, int(dist(a, b) // step))
        pts += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n)]
    if line:
        pts.append(tuple(line[-1][:2]))
    return pts


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_gray(path):
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"unreadable image: {path}")
    return img


def natural_key(p):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def load_masks(mask_dir):
    if not mask_dir.is_dir():
        return None
    out = []
    for p in sorted(mask_dir.glob("*.png"), key=natural_key):
        m = read_gray(p) > 0
        ys, xs = np.nonzero(m)
        if len(xs):
            out.append((p.name, m, [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]))
    return out


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_masks_to_boxes(boxes, masks, min_iou):
    pairs = sorted(((box_iou(b, m[2]), bi, mi) for bi, b in enumerate(boxes) for mi, m in enumerate(masks)), reverse=True)
    used_b, used_m, match = set(), set(), {}
    for iou, bi, mi in pairs:
        if iou < min_iou:
            break
        if bi in used_b or mi in used_m:
            continue
        match[bi] = (mi, iou)
        used_b.add(bi); used_m.add(mi)
    return match


def tooth_length(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return float(max(xs.max() - xs.min(), ys.max() - ys.min()) + 1)
    pts = np.column_stack([xs, ys]).astype(np.float64)
    c = pts - pts.mean(0)
    w, v = np.linalg.eigh(np.cov(c.T))
    proj = c @ v[:, int(np.argmax(w))]
    return float(proj.max() - proj.min() + 1.0)


def dist_map(mask):
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)


def lookup(dm, p):
    h, w = dm.shape
    x = int(min(max(round(p[0]), 0), w - 1)); y = int(min(max(round(p[1]), 0), h - 1))
    return float(dm[y, x])


def assign_gt(points, dmaps, tol_px):
    owned, un = {ti: [] for ti in dmaps}, 0
    for p in points:
        best = min(((lookup(dm, p), ti) for ti, dm in dmaps.items()), default=None)
        if best is not None and best[0] <= tol_px:
            owned[best[1]].append((float(p[0]), float(p[1])))
        else:
            un += 1
    return owned, un


def assign_pred(points, dmaps, lengths, tol_frac):
    owned, un = {ti: [] for ti in dmaps}, 0
    for p in points:
        best = None
        for ti, dm in dmaps.items():
            nd = lookup(dm, p) / max(lengths[ti], 1.0)
            if best is None or nd < best[0]:
                best = (nd, ti)
        if best is not None and best[0] <= tol_frac:
            owned[best[1]].append(p)
        else:
            un += 1
    return owned, un


def greedy_pairs(G, P):
    cand = sorted((dist(g, p), gi, pi) for gi, g in enumerate(G) for pi, p in enumerate(P))
    ug, up, out = set(), set(), []
    for d, gi, pi in cand:
        if gi in ug or pi in up:
            continue
        ug.add(gi); up.add(pi); out.append((gi, pi, d))
    return out


# ---------------- bone loss ----------------
def window(box, pad):
    bw = box[2] - box[0]
    return box[0] - pad * bw, box[2] + pad * bw


def make_line_crest_fn(arr, lo, hi):
    sub = arr[(arr[:, 0] >= lo) & (arr[:, 0] <= hi)] if len(arr) else arr
    if len(sub) == 0:
        return None

    def fn(c):
        i = int(np.argmin(np.hypot(sub[:, 0] - c[0], sub[:, 1] - c[1])))
        return float(sub[i, 0]), float(sub[i, 1])
    return fn


def make_mask_crest_fn(mask, lo, hi, max_pts=60000):
    h, w = mask.shape
    x0, x1 = max(0, int(math.floor(lo))), min(w, int(math.ceil(hi)) + 1)
    if x1 <= x0:
        return None
    ys, xs = np.nonzero(mask[:, x0:x1])
    if len(xs) == 0:
        return None
    xs = xs + x0
    if len(xs) > max_pts:
        k = len(xs) // max_pts + 1
        xs, ys = xs[::k], ys[::k]

    def fn(c):
        i = int(np.argmin(np.hypot(xs - c[0], ys - c[1])))
        return float(xs[i]), float(ys[i])
    return fn


def pcts_for(cej2, apexes, crest_fn):
    c = sorted(cej2, key=lambda p: p[0])
    ap = (float(np.mean([p[0] for p in apexes])), float(np.mean([p[1] for p in apexes])))
    mid = ((c[0][0] + c[1][0]) / 2, (c[0][1] + c[1][1]) / 2)
    root = dist(mid, ap)
    if root < 1.0:
        return None
    out = []
    for p in c:
        crest = crest_fn(p)
        if crest is None:
            return None
        out.append(100.0 * dist(p, crest) / root)
    return out


def clip(v):
    return None if v is None else float(min(max(v, 0.0), 100.0))


# ---------------- predictors ----------------
def letterbox_params(w, h, size):
    s = min(size / w, size / h)
    rw, rh = round(w * s), round(h * s)
    return s, rw, rh, (size - rw) // 2, (size - rh) // 2


def refine(prob, x, y, r=3):
    y0, y1, x0, x1 = max(0, y - r), min(prob.shape[0], y + r + 1), max(0, x - r), min(prob.shape[1], x + r + 1)
    win = prob[y0:y1, x0:x1]
    wgt = np.where(win >= 0.5 * prob[y, x], win, 0.0)
    if wgt.sum() <= 0:
        return float(x), float(y)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    return float((wgt * xx).sum() / wgt.sum()), float((wgt * yy).sum() / wgt.sum())


def find_peaks(prob, thr, limit, decode):
    prob = np.ascontiguousarray(prob, dtype=np.float32)
    mx = cv2.dilate(prob, np.ones((9, 9), np.uint8))
    cand = ((prob >= thr) & (prob >= mx - 1e-6)).astype(np.uint8)
    n, lab = cv2.connectedComponents(cand)
    out = []
    for l in range(1, n):
        ys, xs = np.where(lab == l)
        k = int(np.argmax(prob[ys, xs]))
        x, y = int(xs[k]), int(ys[k])
        sc = float(prob[y, x])
        fx, fy = refine(prob, x, y) if decode == "centroid" else (float(x), float(y))
        out.append((fx, fy, sc))
    out.sort(key=lambda r: -r[2])
    return out[:limit]


class Predictor:
    def __init__(self, a):
        self.a, self.oracle, self.points, self.lm, self.bl = a, a.oracle, None, None, None
        self.meta = {}
        if a.backend_dir:
            sys.path.insert(0, str(a.backend_dir.resolve()))
        if a.oracle:
            return
        need_model = a.points_json is None or a.boneline_checkpoint is not None
        if need_model:
            import torch
            self.torch = torch
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if a.points_json is not None:
            self.points = load_json(a.points_json)
            self.meta["landmark_source"] = str(a.points_json)
        else:
            self._load_landmark(a.landmark_checkpoint)
        if a.boneline_checkpoint is not None:
            self._load_boneline(a.boneline_checkpoint)

    def _load_landmark(self, path):
        torch = self.torch
        from train_bone_lines import SmallUNet
        ck = torch.load(path, map_location="cpu", weights_only=True)
        m = SmallUNet()
        m.head = torch.nn.Conv2d(8, 2, 1)
        m.load_state_dict(ck["state_dict"])
        self.lm = m.to(self.device).eval()
        self.lm_size = int(ck["size"])
        self.lm_thr = self.a.threshold if self.a.threshold is not None else float(ck.get("threshold", 0.5))
        self.meta["landmark_checkpoint"] = {"path": str(path), "size": self.lm_size, "threshold": self.lm_thr,
                                            "epoch": ck.get("epoch")}

    def _load_boneline(self, path):
        torch = self.torch
        ck = torch.load(path, map_location="cpu", weights_only=True)
        arch = ck.get("architecture")
        if arch == "resnet18_unet":
            try:
                from app.perio_kpt_landmarks.model import PerioLandmarkNet
                m = PerioLandmarkNet(1)
            except Exception as e:
                raise SystemExit(f"Could not build PerioLandmarkNet(1) from --backend-dir: {e}")
        else:
            from train_bone_lines import SmallUNet
            m = SmallUNet()
        m.load_state_dict(ck["state_dict"])
        self.bl = m.to(self.device).eval()
        self.bl_ck = ck
        self.bl_thr = self.a.boneline_threshold if self.a.boneline_threshold is not None else float(ck.get("threshold", 0.5))
        self.meta["boneline_checkpoint"] = {"path": str(path), "architecture": arch or "smallunet", "size": ck.get("size"),
                                            "preprocessing": ck.get("preprocessing", "square_resize"),
                                            "threshold": self.bl_thr, "epoch": ck.get("epoch")}

    def _landmarks_from_model(self, img):
        torch = self.torch
        h, w = img.shape
        size = self.lm_size
        s, rw, rh, ox, oy = letterbox_params(w, h, size)
        res = np.asarray(Image.fromarray(img).resize((rw, rh), Image.Resampling.BILINEAR), dtype=np.float32)
        canvas = np.zeros((size, size), np.float32)
        canvas[oy:oy + rh, ox:ox + rw] = res
        x = torch.from_numpy((canvas / 255.0)[None, None]).to(self.device)
        with torch.inference_mode():
            prob = self.lm(x).sigmoid()[0].cpu().numpy()
        out = {}
        for name, ch, cap in (("cej", 0, self.a.max_cej_peaks), ("apex", 1, self.a.max_apex_peaks)):
            pts = []
            for px, py, sc in find_peaks(prob[ch], self.lm_thr, cap, self.a.decode):
                X, Y = (px - ox) / s, (py - oy) / s
                if -1 <= X <= w and -1 <= Y <= h:
                    pts.append((float(X), float(Y), sc))
            out[name] = pts
        return out

    def _bone_mask(self, img):
        torch, ck = self.torch, self.bl_ck
        h, w = img.shape
        size, pre = int(ck["size"]), ck.get("preprocessing", "square_resize")
        if pre in ("clahe_letterbox", "aspect_ratio_letterbox"):
            s, rw, rh, ox, oy = letterbox_params(w, h, size)
            res = cv2.resize(img, (rw, rh))
            if pre == "clahe_letterbox":
                res = cv2.createCLAHE(2.0, (8, 8)).apply(res)
            canvas = np.zeros((size, size), np.uint8)
            canvas[oy:oy + rh, ox:ox + rw] = res
            arr = canvas.astype(np.float32) / 255.0
        else:
            arr = np.asarray(Image.fromarray(img).resize((size, size), Image.Resampling.BILINEAR), np.float32) / 255.0
        t = torch.from_numpy(arr[None, None]).to(self.device)
        if ck.get("architecture") == "resnet18_unet":
            t = t.repeat(1, 3, 1, 1)
        with torch.inference_mode():
            prob = self.bl(t).sigmoid()[0, 0].cpu().numpy()
        if pre in ("clahe_letterbox", "aspect_ratio_letterbox"):
            prob = prob[oy:oy + rh, ox:ox + rw]
        return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR) >= self.bl_thr

    def predict(self, iid, img, kp, bones):
        h, w = img.shape
        if self.oracle:
            cej = [(float(p[0]), float(p[1]), 1.0) for p in kp.get("CEJ_Points", [])]
            apex = [(float(p[0]), float(p[1]), 1.0) for p in kp.get("Apex_Points", [])]
            m = np.zeros((h, w), np.uint8)
            for line in bones.get("Bone_Lines", []):
                pts = np.array([[round(x), round(y)] for x, y in line], np.int32)
                if len(pts) > 1:
                    cv2.polylines(m, [pts.reshape(-1, 1, 2)], False, 255, 3)
            return {"cej": cej, "apex": apex, "bone_mask": m > 0}
        if self.points is not None:
            rec = self.points.get(str(iid), {})
            conv = lambda L: [(float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 1.0) for p in L]
            lm = {"cej": conv(rec.get("cej", [])), "apex": conv(rec.get("apex", []))}
        else:
            lm = self._landmarks_from_model(img)
        lm["bone_mask"] = self._bone_mask(img) if self.bl is not None else None
        return lm


# ---------------- statistics ----------------
def cluster_ci(img_ids, abs_err, rng, B):
    uniq, inv = np.unique(img_ids, return_inverse=True)
    sums, cnts = np.zeros(len(uniq)), np.zeros(len(uniq))
    np.add.at(sums, inv, abs_err); np.add.at(cnts, inv, 1)
    draws = rng.integers(0, len(uniq), (B, len(uniq)))
    m = sums[draws].sum(1) / np.maximum(cnts[draws].sum(1), 1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def scenario_stats(rows, key, n_gt, rng, B, stop, subset=None):
    sel = [r for r in rows if r[key] is not None and (subset is None or subset(r))]
    if not sel:
        return {"n_sites": 0, "coverage_of_gt_complete_sites": 0.0}
    gt = np.array([r["gt_pct"] for r in sel]); pr = np.array([r[key] for r in sel])
    err = pr - gt; ae = np.abs(err)
    ci = cluster_ci(np.array([r["_img"] for r in sel]), ae, rng, B)
    sg, sp = [stage_of(v) for v in gt], [stage_of(v) for v in pr]
    kappa = None
    if cohen_kappa_score is not None and len(set(sg)) > 1:
        kappa = float(cohen_kappa_score(sg, sp, weights="quadratic", labels=[0, 1, 2]))
    mae = float(ae.mean())
    return {"n_sites": len(sel), "coverage_of_gt_complete_sites": len(sel) / max(n_gt, 1),
            "mae_points": mae, "mae_ci95_image_cluster_bootstrap": ci, "median_abs_error": float(np.median(ae)),
            "rmse": float(np.sqrt((err ** 2).mean())), "bias_mean_signed": float(err.mean()),
            "within_5_points": float((ae <= 5).mean()), "within_10_points": float((ae <= 10).mean()),
            "within_15_points": float((ae <= 15).mean()),
            "stage_accuracy": float(np.mean([a == b for a, b in zip(sg, sp)])), "stage_qwk": kappa,
            "stop_rule_mae": stop, "point_estimate_meets_stop_rule": bool(mae <= stop),
            "upper_ci_meets_stop_rule": bool(ci[1] <= stop)}


def draw_overlay(path, img, masks, match, kp, pred):
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for _, (mi, _) in match.items():
        cnts, _ = cv2.findContours(masks[mi][1].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (200, 200, 200), 1)
    if pred["bone_mask"] is not None:
        cnts, _ = cv2.findContours(pred["bone_mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (0, 165, 255), 1)
    for p in kp.get("CEJ_Points", []):
        cv2.circle(vis, (int(round(p[0])), int(round(p[1]))), 6, (0, 255, 0), 2)           # GT CEJ green
    for p in kp.get("Apex_Points", []):
        cv2.circle(vis, (int(round(p[0])), int(round(p[1]))), 6, (255, 255, 0), 2)         # GT apex cyan
    for p in pred["cej"]:
        cv2.drawMarker(vis, (int(round(p[0])), int(round(p[1]))), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)   # pred CEJ red
    for p in pred["apex"]:
        cv2.drawMarker(vis, (int(round(p[0])), int(round(p[1]))), (255, 0, 255), cv2.MARKER_DIAMOND, 16, 2)  # pred apex magenta
    cv2.imencode(".png", vis)[1].tofile(str(path))


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", type=Path, default=Path("datasets/sources/denpar/Dataset"))
    ap.add_argument("--split", choices=["Validation", "Training"], default="Validation")
    ap.add_argument("--train-image-dir", type=Path, default=Path("dataset/raw"))
    ap.add_argument("--ids-json", type=Path, default=Path("artifacts/bone_line_record_ids.json"))
    ap.add_argument("--no-ids", action="store_true", help="ignore the frozen ID list and use every annotated radiograph")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--backend-dir", type=Path, default=Path("backend"))
    ap.add_argument("--landmark-checkpoint", type=Path, default=Path("models/denpar_cej_apex_heatmap_balanced_256/best.pt"))
    ap.add_argument("--points-json", type=Path)
    ap.add_argument("--boneline-checkpoint", type=Path)
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--decode", choices=["integer", "centroid"], default="integer",
                    help="integer = baseline decoding; centroid = sub-pixel refinement")
    ap.add_argument("--threshold", type=float, help="landmark heatmap threshold (default: from checkpoint)")
    ap.add_argument("--boneline-threshold", type=float, help="bone-line threshold (default: from checkpoint)")
    ap.add_argument("--max-cej-peaks", type=int, default=12)
    ap.add_argument("--max-apex-peaks", type=int, default=10)
    ap.add_argument("--min-iou", type=float, default=0.5)
    ap.add_argument("--cej-tol", type=float, default=8.0, help="GT CEJ-to-mask tolerance, px")
    ap.add_argument("--apex-tol", type=float, default=15.0, help="GT apex-to-mask tolerance, px")
    ap.add_argument("--pred-cej-tol-frac", type=float, default=0.10, help="predicted CEJ-to-mask tolerance, x tooth length")
    ap.add_argument("--pred-apex-tol-frac", type=float, default=0.15, help="predicted apex-to-mask tolerance, x tooth length")
    ap.add_argument("--x-pad", type=float, default=0.15)
    ap.add_argument("--max-ratio", type=float, default=1.0)
    ap.add_argument("--stop-mae", type=float, default=15.0, help="PROVISIONAL stopping rule (percentage points); agree it beforehand")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overlay-dir", type=Path)
    ap.add_argument("--overlay-count", type=int, default=8)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    base = a.dataset_root / a.split
    img_dir = base / "Images" if a.split == "Validation" else a.train_image_dir
    ids = sorted((p.stem for p in (base / "Key Points Annotations").glob("*.json") if not p.stem.startswith("coco_")),
                 key=lambda s: (len(s), s))
    frozen = None
    if not a.no_ids and a.ids_json.exists():
        data = load_json(a.ids_json)
        lst = data.get(a.split) or (data.get("ids", {}) or {}).get(a.split)
        if lst is None:
            raise SystemExit(f"--ids-json has no '{a.split}' list; keys: {list(data)}")
        frozen = {str(i) for i in lst}
        ids = [i for i in ids if i in frozen]
    predictor = Predictor(a)
    if predictor.lm is None and predictor.points is None and not a.oracle:
        raise SystemExit("No landmark source: pass --landmark-checkpoint, --points-json or --oracle")
    has_bone = a.oracle or predictor.bl is not None
    overlay_set = set(ids[::max(1, len(ids) // max(1, a.overlay_count))][:a.overlay_count]) if a.overlay_dir else set()
    if a.overlay_dir:
        a.overlay_dir.mkdir(parents=True, exist_ok=True)

    cnt = {}
    bump = lambda k, n=1: cnt.__setitem__(k, cnt.get(k, 0) + n)
    tot = {t: {"gt": 0, "pred": 0, "gt_unassigned": 0, "pred_unassigned": 0} for t in ("cej", "apex")}
    pairs_err = {"cej": [], "apex": []}
    lengths_all, site_rows, point_rows = [], [], []

    for n, iid in enumerate(ids):
        ip = img_dir / f"{iid}.jpg"
        bp = base / "Bone Level Annotations" / f"{iid}.json"
        if not ip.exists() or not bp.exists():
            bump("skipped_missing_image_or_bone_file"); continue
        img = read_gray(ip)
        kp, bones = load_json(base / "Key Points Annotations" / f"{iid}.json"), load_json(bp)
        boxes = kp.get("bboxes", [])
        masks = load_masks(base / "Masks (Tooth-wise)" / iid)
        if masks is None:
            bump("skipped_no_mask_folder"); continue
        bump("radiographs")
        match = match_masks_to_boxes(boxes, masks, a.min_iou)
        bump("teeth", len(boxes)); bump("matched_teeth", len(match))
        dmaps = {ti: dist_map(masks[mi][1]) for ti, (mi, _) in match.items()}
        lengths = {ti: tooth_length(masks[mi][1]) for ti, (mi, _) in match.items()}
        lengths_all += list(lengths.values())
        gt_cej, u1 = assign_gt(kp.get("CEJ_Points", []), dmaps, a.cej_tol)
        gt_apex, u2 = assign_gt(kp.get("Apex_Points", []), dmaps, a.apex_tol)
        pred = predictor.predict(iid, img, kp, bones)
        pr_cej, pu1 = assign_pred(pred["cej"], dmaps, lengths, a.pred_cej_tol_frac)
        pr_apex, pu2 = assign_pred(pred["apex"], dmaps, lengths, a.pred_apex_tol_frac)

        for typ, gt_own, pr_own, n_pred, ug, up in (("cej", gt_cej, pr_cej, len(pred["cej"]), u1, pu1),
                                                    ("apex", gt_apex, pr_apex, len(pred["apex"]), u2, pu2)):
            tot[typ]["gt"] += sum(len(v) for v in gt_own.values()); tot[typ]["pred"] += n_pred
            tot[typ]["gt_unassigned"] += ug; tot[typ]["pred_unassigned"] += up
            for ti in dmaps:
                G, P = gt_own[ti], pr_own[ti]
                pr = greedy_pairs(G, P)
                matched = set()
                for gi, pi, d in pr:
                    matched.add(gi)
                    en = d / lengths[ti]
                    pairs_err[typ].append((en, d))
                    point_rows.append({"image_id": iid, "tooth_index": ti, "type": typ, "gt_x": G[gi][0], "gt_y": G[gi][1],
                                       "pred_x": P[pi][0], "pred_y": P[pi][1], "err_px": d,
                                       "err_tooth_lengths": en, "score": P[pi][2]})
                for gi, g in enumerate(G):
                    if gi not in matched:
                        point_rows.append({"image_id": iid, "tooth_index": ti, "type": typ, "gt_x": g[0], "gt_y": g[1]})

        bone_arr = np.array([p for line in bones.get("Bone_Lines", []) for p in densify(line)], float).reshape(-1, 2)
        for ti, box in enumerate(boxes):
            if ti not in dmaps:
                bump("gt_tooth_unmatched"); continue
            cej, apex = gt_cej[ti], gt_apex[ti]
            if len(cej) != 2 or not apex:
                bump("gt_incomplete_landmarks"); continue
            lo, hi = window(box, a.x_pad)
            gt_fn = make_line_crest_fn(bone_arr, lo, hi)
            if gt_fn is None:
                bump("gt_no_bone_line_near_tooth"); continue
            gt_p = pcts_for(cej, apex, gt_fn)
            if gt_p is None or max(gt_p) > 100 * a.max_ratio:
                bump("gt_degenerate_or_implausible"); continue
            bump("gt_complete_teeth")
            pc = sorted(pr_cej[ti], key=lambda p: -p[2])[:2]
            # The baseline produces several apex peaks per tooth.  A root has
            # one apex for this measurement, so retain its highest-confidence
            # in-tooth peak instead of averaging false peaks into the root
            # length.  Point-detection metrics still retain every peak.
            pa = sorted(pr_apex[ti], key=lambda p: -p[2])[:1]
            have_pc, have_pa = len(pc) == 2, len(pa) >= 1
            have_pts = have_pc and have_pa
            if not have_pts:
                bump("pred_landmarks_incomplete_for_tooth")
            s1 = pcts_for(pc, pa, gt_fn) if have_pts else None
            # Diagnostics isolate the landmark failure modes while preserving
            # the annotated crest: S4 tests apex prediction; S5 tests CEJ
            # prediction.  They are diagnostic only, not model-selection
            # metrics.
            s4 = pcts_for(cej, pa, gt_fn) if have_pa else None
            s5 = pcts_for(pc, apex, gt_fn) if have_pc else None
            s2 = s3 = None
            if pred["bone_mask"] is not None:
                pm_fn = make_mask_crest_fn(pred["bone_mask"], lo, hi)
                if pm_fn is None:
                    bump("pred_no_bone_pixels_in_window")
                else:
                    s2 = pcts_for(cej, apex, pm_fn)
                    s3 = pcts_for(pc, pa, pm_fn) if have_pts else None
            for k, side in enumerate(("left", "right")):
                g = lambda v: None if v is None else v[k]
                site_rows.append({"image_id": iid, "tooth_index": ti, "side": side, "tooth_length_px": lengths[ti],
                                  "gt_pct": gt_p[k], "s1": clip(g(s1)), "s2": clip(g(s2)), "s3": clip(g(s3)),
                                  "s4": clip(g(s4)), "s5": clip(g(s5)),
                                  "s1_raw": g(s1), "s2_raw": g(s2), "s3_raw": g(s3),
                                  "s4_raw": g(s4), "s5_raw": g(s5), "_img": n})
        if iid in overlay_set:
            draw_overlay(a.overlay_dir / f"{a.split}_{iid}.png", img, masks, match, kp, pred)

    # ---- point metrics ----
    point_summary = {}
    for typ in ("cej", "apex"):
        en = np.array([e for e, _ in pairs_err[typ]]); ep = np.array([d for _, d in pairs_err[typ]])
        t = tot[typ]
        entry = {"gt_points_in_matched_teeth": t["gt"], "pred_points_total": t["pred"],
                 "gt_points_unassigned_to_any_tooth": t["gt_unassigned"], "pred_points_unassigned": t["pred_unassigned"],
                 "gt_points_with_a_pred_in_same_tooth": int(len(en))}
        if len(en):
            entry.update({"mean_err_tooth_lengths": float(en.mean()), "median_err_tooth_lengths": float(np.median(en)),
                          "p90_err_tooth_lengths": float(np.percentile(en, 90)), "median_err_px": float(np.median(ep))})
        for r in (0.05, 0.10):
            tp = int((en <= r).sum()) if len(en) else 0
            pr_ = tp / t["pred"] if t["pred"] else 0.0
            rc = tp / t["gt"] if t["gt"] else 0.0
            entry[f"within_{r:.2f}_tooth_length"] = {"tp": tp, "precision": pr_, "recall": rc,
                                                      "f1": 2 * pr_ * rc / (pr_ + rc) if pr_ + rc else 0.0}
        point_summary[typ] = entry

    # ---- bone loss ----
    n_gt = len(site_rows)
    gt_arr = np.array([r["gt_pct"] for r in site_rows]) if site_rows else np.array([0.0])
    names = {"s1": "S1 predicted CEJ+apex, annotated crest", "s2": "S2 annotated CEJ+apex, predicted bone line",
             "s3": "S3 everything predicted", "s4": "S4 annotated CEJ, predicted apex, annotated crest",
             "s5": "S5 predicted CEJ, annotated apex, annotated crest"}
    active = ["s1", "s4", "s5"] + (["s2", "s3"] if has_bone else [])
    bone = {"gt_complete_sites": n_gt,
            "gt_pct_distribution": {"mean": float(gt_arr.mean()), "sd": float(gt_arr.std()),
                                    "share_stage_I": float(np.mean(gt_arr < 15)),
                                    "share_stage_II": float(np.mean((gt_arr >= 15) & (gt_arr <= 33))),
                                    "share_stage_III": float(np.mean(gt_arr > 33))},
            "constant_mean_predictor_mae": float(np.mean(np.abs(gt_arr - gt_arr.mean()))),
            "constant_median_predictor_mae": float(np.mean(np.abs(gt_arr - np.median(gt_arr)))),
            "scenarios_own_coverage": {}, "scenarios_common_sites": {}}
    for k in active:
        bone["scenarios_own_coverage"][names[k]] = scenario_stats(site_rows, k, n_gt, rng, a.boot, a.stop_mae)
        bone[f"{k}_raw_over_100_count"] = int(sum(1 for r in site_rows if r[k + "_raw"] is not None and r[k + "_raw"] > 100))
    if len(active) > 1:
        common = lambda r: all(r[k] is not None for k in active)
        n_common = sum(1 for r in site_rows if common(r))
        bone["common_site_count"] = n_common
        for k in active:
            bone["scenarios_common_sites"][names[k]] = scenario_stats(site_rows, k, n_gt, rng, a.boot, a.stop_mae, common)

    result = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
              "predictor": predictor.meta, "frozen_id_filter_used": frozen is not None, "n_ids_considered": len(ids),
              "counts": cnt, "median_tooth_length_px": float(np.median(lengths_all)) if lengths_all else None,
              "landmark_point_metrics": point_summary, "bone_loss_error": bone,
              "notes": ["Tooth masks/boxes are ground truth (oracle teeth); tooth segmentation error is not included.",
                        "Reference percentages are annotation-derived geometry, not clinical truth or expert ratings.",
                        "Predicted percentages are clipped to [0,100]; *_raw_over_100_count reports how many exceeded 100.",
                        "Read MAE together with coverage; own-coverage rows can differ in which teeth they include. "
                        "Use the common-sites rows to compare scenarios. S4/S5 isolate apex/CEJ error with the annotated crest; they are diagnostics, not selection metrics.",
                        "Predicted bone-line crest = nearest predicted-mask pixel; thick masks bias the crest slightly toward the CEJ.",
                        "stop_rule_mae is provisional and must be agreed in advance, not chosen after seeing results."]}
    (a.out_dir / "landmark_eval.json").write_text(
        json.dumps(result, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    write_csv(a.out_dir / "site_errors.csv", site_rows,
              ["image_id", "tooth_index", "side", "tooth_length_px", "gt_pct", "s1", "s2", "s3", "s4", "s5", "s1_raw", "s2_raw", "s3_raw", "s4_raw", "s5_raw"])
    write_csv(a.out_dir / "point_errors.csv", point_rows,
              ["image_id", "tooth_index", "type", "gt_x", "gt_y", "pred_x", "pred_y", "err_px", "err_tooth_lengths", "score"])

    print(f"\nradiographs {cnt.get('radiographs', 0)} | GT-complete sites {n_gt} | median tooth length "
          f"{result['median_tooth_length_px']:.0f}px")
    for typ in ("cej", "apex"):
        p = point_summary[typ]
        print(f"{typ.upper():5s} median err {p.get('median_err_tooth_lengths', float('nan')):.3f} tooth-lengths | "
              f"recall@0.05 {p['within_0.05_tooth_length']['recall']:.2f} | recall@0.10 {p['within_0.10_tooth_length']['recall']:.2f} | "
              f"precision@0.10 {p['within_0.10_tooth_length']['precision']:.2f}")
    print(f"Constant-mean predictor MAE (reference): {bone['constant_mean_predictor_mae']:.1f} points")
    for label, block in (("own coverage", bone["scenarios_own_coverage"]), ("common sites", bone["scenarios_common_sites"])):
        for name, s in block.items():
            if s.get("n_sites"):
                print(f"[{label}] {name}: n={s['n_sites']} cov={s['coverage_of_gt_complete_sites']:.2f} MAE={s['mae_points']:.1f} "
                      f"CI={s['mae_ci95_image_cluster_bootstrap'][0]:.1f}-{s['mae_ci95_image_cluster_bootstrap'][1]:.1f} "
                      f"within10={s['within_10_points']:.2f}")
    print(f"\nWrote {a.out_dir / 'landmark_eval.json'}")


if __name__ == "__main__":
    main()
