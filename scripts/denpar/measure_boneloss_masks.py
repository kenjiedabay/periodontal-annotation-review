"""Per-tooth bone-loss measurement using tooth-wise masks for landmark assignment (read-only).

Differences from measure_boneloss.py:
  * Each tooth mask is matched to its keypoint box by IoU (not by file order).
  * Each CEJ / apex point is assigned to the nearest tooth MASK (within a pixel tolerance),
    instead of to an overlapping axis-aligned box.
  * Diagnostics report how many landmarks are ambiguous between two teeth.

Bone loss % = distance(CEJ, bone crest) / distance(CEJ, apex), original pixels.
Geometric heuristic, NOT a validated clinical measurement; stage is a derived band, NOT a diagnosis.

Usage (project root):
  python scripts/denpar/measure_boneloss_masks.py \
      --dataset-root datasets/sources/denpar/Dataset \
      --output-dir artifacts/denpar-bone-loss-v5 \
      --overlay-dir artifacts/denpar-bone-loss-v5/overlays \
      --image-dir Training=dataset/raw \
      --image-dir Validation=datasets/sources/denpar/Dataset/Validation/Images \
      --image-dir Testing=datasets/sources/denpar/Dataset/Testing/Images \
      [--allow-single-cej] [--fallback-box]
"""
import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

PARTITIONS = ("Training", "Validation", "Testing")


# ---------- basic geometry ----------
def derived_stage(pct):
    return "I (<15%)" if pct < 15 else "II (15-33%)" if pct <= 33 else "III (>33%)"


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def inside(p, b, m=0.0):
    return b[0] - m <= p[0] <= b[2] + m and b[1] - m <= p[1] <= b[3] + m


def densify(line, step=2.0):
    pts = []
    for a, b in zip(line[:-1], line[1:]):
        n = max(1, int(dist(a, b) // step))
        pts += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n)]
    if line:
        pts.append(tuple(line[-1][:2]))
    return pts


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def box_iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ---------- masks ----------
def natural_key(p):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def read_gray(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"unreadable mask: {path}")
    return img


def load_masks(mask_dir):
    """Return list of (filename, boolean mask, [x1,y1,x2,y2]) for all non-empty masks in a folder."""
    out = []
    if not mask_dir.is_dir():
        return None
    for p in sorted(mask_dir.glob("*.png"), key=natural_key):
        m = read_gray(p) > 0
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            continue
        out.append((p.name, m, [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]))
    return out


def match_masks_to_boxes(boxes, masks, min_iou):
    """Greedy one-to-one matching by IoU. Returns {tooth_index: (mask_index, iou)}."""
    pairs = sorted(((box_iou(b, m[2]), bi, mi) for bi, b in enumerate(boxes) for mi, m in enumerate(masks)),
                   reverse=True)
    used_b, used_m, match = set(), set(), {}
    for iou, bi, mi in pairs:
        if iou < min_iou:
            break
        if bi in used_b or mi in used_m:
            continue
        match[bi] = (mi, iou)
        used_b.add(bi)
        used_m.add(mi)
    return match


def distance_maps(match, masks):
    """Distance (px) from every pixel to the nearest pixel of each matched tooth mask."""
    return {ti: cv2.distanceTransform((~masks[mi][1]).astype(np.uint8), cv2.DIST_L2, 3)
            for ti, (mi, _) in match.items()}


def assign_by_mask(points, dmaps, tol, ambig_px, n_teeth, stats, label):
    """Give each landmark to the nearest tooth mask within `tol` px; count ambiguous / unassigned."""
    owned = {ti: [] for ti in range(n_teeth)}
    for p in points:
        scored = []
        for ti, dm in dmaps.items():
            h, w = dm.shape
            x = int(min(max(round(p[0]), 0), w - 1))
            y = int(min(max(round(p[1]), 0), h - 1))
            scored.append((float(dm[y, x]), ti))
        scored.sort()
        if not scored or scored[0][0] > tol:
            stats[f"{label}_points_unassigned"] += 1
            continue
        if len(scored) > 1 and scored[1][0] <= tol and scored[1][0] - scored[0][0] <= ambig_px:
            stats[f"{label}_points_ambiguous_between_teeth"] += 1
        owned[scored[0][1]].append(p)
    return owned


def assign_by_box(points, boxes, margin):
    """Fallback: nearest horizontal centre among boxes containing the point."""
    owned = {ti: [] for ti in range(len(boxes))}
    for p in points:
        cand = [ti for ti, b in enumerate(boxes) if inside(p, b, margin)]
        if cand:
            ti = min(cand, key=lambda t: abs(p[0] - (boxes[t][0] + boxes[t][2]) / 2) / (boxes[t][2] - boxes[t][0]))
            owned[ti].append(p)
    return owned


# ---------- measurement ----------
def make_site(ti, box, site_name, mode, assignment, cej, crest, apex, root_len, max_ratio, flags):
    d = dist(cej, crest)
    pct_raw = 100.0 * d / root_len
    site = {"tooth_index": ti, "site": site_name, "mode": mode, "assignment": assignment, "bbox": box,
            "cej": cej, "crest": crest, "apex": apex, "cej_to_crest_px": d, "cej_to_apex_px": root_len,
            "pct_raw": pct_raw, "flags": list(flags)}
    if pct_raw > 100 * max_ratio:
        site["flags"].append("excluded:implausible_gt_max_ratio")
    else:
        site["pct"] = pct_raw
        site["stage"] = derived_stage(pct_raw)
    return site


def measure_radiograph(kp, bones, match, dmaps, a, stats):
    rows = []
    boxes = kp.get("bboxes", [])
    cej_pts, apex_pts = kp.get("CEJ_Points", []), kp.get("Apex_Points", [])
    bone_pts = [p for line in bones.get("Bone_Lines", []) for p in densify(line)]

    if dmaps is not None:
        assignment = "mask"
        cej_own = assign_by_mask(cej_pts, dmaps, a.cej_tol, a.ambig_px, len(boxes), stats, "cej")
        apex_own = assign_by_mask(apex_pts, dmaps, a.apex_tol, a.ambig_px, len(boxes), stats, "apex")
    elif a.fallback_box:
        assignment = "box_fallback"
        cej_own = assign_by_box(cej_pts, boxes, a.margin_px)
        apex_own = assign_by_box(apex_pts, boxes, a.margin_px)
    else:
        assignment = "none"
        cej_own = apex_own = {ti: [] for ti in range(len(boxes))}

    for ti, box in enumerate(boxes):
        row = {"tooth_index": ti, "bbox": box, "assignment": assignment, "flags": []}
        if assignment == "none":
            row["flags"].append("excluded:no_mask_folder"); rows.append(row); continue
        if assignment == "mask" and ti not in dmaps:
            row["flags"].append("excluded:no_matched_mask"); rows.append(row); continue
        cej, apex = cej_own[ti], apex_own[ti]
        if len(cej) == 0:
            row["flags"].append("excluded:no_cej"); rows.append(row); continue
        if len(cej) > 2:
            row["flags"].append("excluded:more_than_2_cej_ambiguous"); rows.append(row); continue
        if len(cej) == 1 and not a.allow_single_cej:
            row["flags"].append("excluded:fewer_than_2_cej"); rows.append(row); continue
        if not apex:
            row["flags"].append("excluded:no_apex"); rows.append(row); continue
        if len(apex) > 1:
            row["flags"].append("note:multiple_apex_mean_used")
        ap = (sum(p[0] for p in apex) / len(apex), sum(p[1] for p in apex) / len(apex))
        w = box[2] - box[0]
        local = [p for p in bone_pts if box[0] - a.x_pad * w <= p[0] <= box[2] + a.x_pad * w]
        if not local:
            row["flags"].append("excluded:no_bone_line_near_tooth"); rows.append(row); continue

        if len(cej) == 1:
            c = cej[0]
            root_len = dist(c, ap)
            if root_len < 1:
                row["flags"].append("excluded:degenerate_root_length"); rows.append(row); continue
            crest = min(local, key=lambda p: dist(c, p))
            rows.append(make_site(ti, box, "single", "single_cej", assignment, c, crest, ap, root_len,
                                  a.max_ratio, row["flags"]))
            continue

        mid = ((cej[0][0] + cej[1][0]) / 2, (cej[0][1] + cej[1][1]) / 2)
        root_len = dist(mid, ap)
        if root_len < 1:
            row["flags"].append("excluded:degenerate_root_length"); rows.append(row); continue
        for side, c in zip(("left", "right"), sorted(cej, key=lambda p: p[0])):
            crest = min(local, key=lambda p: dist(c, p))
            rows.append(make_site(ti, box, side, "two_cej", assignment, c, crest, ap, root_len,
                                  a.max_ratio, row["flags"]))
    return rows, cej_own


# ---------- overlays ----------
def draw_overlay(img, rows, masks, match, cej_pts, cej_own):
    for _, (mi, _) in match.items():                                   # tooth outlines (grey)
        cnts, _ = cv2.findContours(masks[mi][1].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, (200, 200, 200), 1)
    assigned = {tuple(p) for v in cej_own.values() for p in v}
    for p in cej_pts:                                                  # all CEJ points
        color = (255, 0, 0) if tuple(p) in assigned else (255, 0, 255)  # blue assigned / magenta not
        cv2.circle(img, (int(p[0]), int(p[1])), 4, color, -1)
    colors = {"two_cej": (0, 0, 255), "single_cej": (0, 165, 255)}
    for r in rows:
        if "pct" not in r:
            continue
        c, k, ap = (tuple(int(v) for v in r[key]) for key in ("cej", "crest", "apex"))
        cv2.line(img, c, k, colors.get(r["mode"], (0, 0, 255)), 2)     # CEJ -> crest
        cv2.line(img, c, ap, (0, 255, 0), 1)                           # CEJ -> apex
        cv2.circle(img, ap, 4, (0, 255, 255), -1)
        cv2.putText(img, f"{r['pct']:.0f}%", k, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    return img


def find_image(folder, stem):
    for ext in (".jpg", ".jpeg", ".png"):
        p = Path(folder) / f"{stem}{ext}"
        if p.exists():
            return p
    return None


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--min-iou", type=float, default=0.5, help="minimum mask-vs-box IoU to accept a match")
    ap.add_argument("--cej-tol", type=float, default=8.0, help="max distance (px) from CEJ point to its tooth mask")
    ap.add_argument("--apex-tol", type=float, default=15.0, help="max distance (px) from apex point to its tooth mask")
    ap.add_argument("--ambig-px", type=float, default=3.0,
                    help="a point is 'ambiguous' if the 2nd-nearest mask is within this many px of the nearest")
    ap.add_argument("--margin-px", type=float, default=5.0, help="box tolerance (fallback assignment only)")
    ap.add_argument("--x-pad", type=float, default=0.15, help="bone-line search padding, fraction of box width")
    ap.add_argument("--max-ratio", type=float, default=1.0)
    ap.add_argument("--allow-single-cej", action="store_true")
    ap.add_argument("--fallback-box", action="store_true",
                    help="if a radiograph has no mask folder, use box-based assignment (flagged 'box_fallback')")
    ap.add_argument("--overlay-dir", type=Path)
    ap.add_argument("--image-dir", action="append", default=[], help="Partition=path, repeatable")
    ap.add_argument("--overlay-count", type=int, default=8, help="overlays per partition, evenly spaced")
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    img_dirs = dict(s.split("=", 1) for s in a.image_dir)

    out, summary = [], {}
    for part in PARTITIONS:
        base = a.dataset_root / part
        kdir, bdir, mdir = (base / "Key Points Annotations", base / "Bone Level Annotations",
                            base / "Masks (Tooth-wise)")
        files = [p for p in sorted(kdir.glob("*.json")) if not p.stem.startswith("coco_")]
        step = max(1, len(files) // max(1, a.overlay_count))
        overlay_set = set(files[::step][:a.overlay_count]) if a.overlay_dir else set()
        stats = Counter()

        for kpath in files:
            stats["radiographs"] += 1
            bpath = bdir / kpath.name
            if not bpath.exists():
                stats["radiographs_without_bone_file"] += 1
                continue
            kp, bones = load_json(kpath), load_json(bpath)
            boxes = kp.get("bboxes", [])
            stats["teeth"] += len(boxes)

            masks = load_masks(mdir / kpath.stem)
            match, dmaps = {}, None
            if masks is None:
                stats["radiographs_without_mask_folder"] += 1
            else:
                stats["masks_total"] += len(masks)
                if len(masks) != len(boxes):
                    stats["radiographs_mask_count_differs_from_box_count"] += 1
                match = match_masks_to_boxes(boxes, masks, a.min_iou)
                stats["matched_teeth"] += len(match)
                stats["unmatched_teeth"] += len(boxes) - len(match)
                for _, iou in match.values():
                    stats["_iou_sum"] += iou
                    stats["matched_iou_below_0.7"] += int(iou < 0.7)
                dmaps = distance_maps(match, masks)

            rows, cej_own = measure_radiograph(kp, bones, match, dmaps, a, stats)
            for v in cej_own.values():
                stats[f"cej_per_tooth_{min(len(v), 3)}"] += 1
            stats["cej_points_total"] += len(kp.get("CEJ_Points", []))

            for r in rows:
                r.update({"partition": part, "image_id": kpath.stem})
                if "pct" in r:
                    stats[f"{r['mode']}_sites_measured"] += 1
                    stats[f"{r['mode']}_stage_{r['stage'].split()[0]}"] += 1
                else:
                    for f in r["flags"]:
                        if f.startswith("excluded"):
                            stats[f] += 1
                out.append(r)

            if kpath in overlay_set and part in img_dirs and masks is not None:
                ip = find_image(img_dirs[part], kpath.stem)
                img = cv2.imdecode(np.fromfile(ip, np.uint8), cv2.IMREAD_COLOR) if ip else None
                if img is not None:
                    a.overlay_dir.mkdir(parents=True, exist_ok=True)
                    draw_overlay(img, rows, masks, match, kp.get("CEJ_Points", []), cej_own)
                    cv2.imencode(".png", img)[1].tofile(str(a.overlay_dir / f"{part}_{kpath.stem}.png"))
                    stats["overlays_written"] += 1
                else:
                    stats["overlay_image_not_found"] += 1

        if stats["matched_teeth"]:
            stats["mean_matched_iou"] = round(stats.pop("_iou_sum") / stats["matched_teeth"], 4)
        summary[part] = dict(sorted(stats.items()))

    fields = ["partition", "image_id", "tooth_index", "site", "mode", "assignment", "cej", "crest", "apex",
              "cej_to_crest_px", "cej_to_apex_px", "pct_raw", "pct", "stage", "flags"]
    with (a.output_dir / "bone_loss_sites.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in out:
            w.writerow({k: json.dumps(r[k]) if isinstance(r.get(k), (list, tuple)) else r.get(k) for k in fields})

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items() if k != "image_dir"}
    config["note"] = "Geometric heuristic; not a validated clinical measurement. Stage is a derived band."
    result = {"config": config, "summary": summary}
    (a.output_dir / "bone_loss_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()