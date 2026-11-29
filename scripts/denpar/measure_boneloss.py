"""Per-tooth radiographic bone-loss measurement from DenPAR annotations (read-only).

Bone loss % = distance(CEJ, bone crest) / distance(CEJ, apex), in original pixels.
The crest is the nearest bone-line point to each CEJ within the tooth's horizontal span.
This is a geometric measurement heuristic, NOT a validated clinical measurement,
and the stage is a derived percentage band, NOT a periodontitis diagnosis.

Usage (from the project root):
  python scripts/denpar/measure_boneloss.py \
      --dataset-root datasets/sources/denpar/Dataset \
      --output-dir artifacts/denpar-bone-loss-v4 \
      --overlay-dir artifacts/denpar-bone-loss-v4/overlays \
      --image-dir Training=dataset/raw \
      --image-dir Validation=datasets/sources/denpar/Dataset/Validation/Images \
      --image-dir Testing=datasets/sources/denpar/Dataset/Testing/Images \
      [--allow-single-cej]
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

PARTITIONS = ("Training", "Validation", "Testing")


def derived_stage(pct):
    """Conventional radiographic bone-loss bands (derived category only)."""
    return "I (<15%)" if pct < 15 else "II (15-33%)" if pct <= 33 else "III (>33%)"


def inside(p, b, m=0.0):
    return b[0] - m <= p[0] <= b[2] + m and b[1] - m <= p[1] <= b[3] + m


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def densify(line, step=2.0):
    """Resample a polyline so the nearest-point search is not limited to its vertices."""
    pts = []
    for a, b in zip(line[:-1], line[1:]):
        n = max(1, int(dist(a, b) // step))
        pts += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n)]
    if line:
        pts.append(tuple(line[-1][:2]))
    return pts


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def assign(points, boxes, margin):
    """Give each landmark to exactly one tooth box (nearest horizontal centre)."""
    owned = {ti: [] for ti in range(len(boxes))}
    for p in points:
        candidates = [ti for ti, b in enumerate(boxes) if inside(p, b, margin)]
        if candidates:
            ti = min(
                candidates,
                key=lambda t: abs(p[0] - (boxes[t][0] + boxes[t][2]) / 2) / (boxes[t][2] - boxes[t][0]),
            )
            owned[ti].append(p)
    return owned


def count_shared_points(points, boxes, margin):
    """Number of landmarks lying inside two or more tooth boxes (diagnostic only)."""
    return sum(1 for p in points if sum(inside(p, b, margin) for b in boxes) >= 2)


def make_site(ti, box, site_name, mode, cej, crest, apex, root_len, max_root_ratio, flags):
    d = dist(cej, crest)
    pct_raw = 100.0 * d / root_len
    site = {
        "tooth_index": ti, "site": site_name, "mode": mode, "bbox": box,
        "cej": cej, "crest": crest, "apex": apex,
        "cej_to_crest_px": d, "cej_to_apex_px": root_len,
        "pct_raw": pct_raw, "flags": list(flags),
    }
    if pct_raw > 100 * max_root_ratio:
        site["flags"].append("excluded:implausible_gt_max_ratio")
    else:
        site["pct"] = pct_raw
        site["stage"] = derived_stage(pct_raw)
    return site


def measure_radiograph(kp, bones, margin_px, x_pad, max_root_ratio, allow_single=False):
    rows = []
    bone_pts = [p for line in bones.get("Bone_Lines", []) for p in densify(line)]
    boxes = kp.get("bboxes", [])
    cej_own = assign(kp.get("CEJ_Points", []), boxes, margin_px)
    apex_own = assign(kp.get("Apex_Points", []), boxes, margin_px)

    for ti, box in enumerate(boxes):
        row = {"tooth_index": ti, "bbox": box, "flags": []}
        cej, apex = cej_own[ti], apex_own[ti]

        if len(cej) == 0:
            row["flags"].append("excluded:no_cej"); rows.append(row); continue
        if len(cej) > 2:
            row["flags"].append("excluded:more_than_2_cej_ambiguous"); rows.append(row); continue
        if len(cej) == 1 and not allow_single:
            row["flags"].append("excluded:fewer_than_2_cej"); rows.append(row); continue
        if not apex:
            row["flags"].append("excluded:no_apex"); rows.append(row); continue
        if len(apex) > 1:
            row["flags"].append("note:multiple_apex_mean_used")

        ap = (sum(p[0] for p in apex) / len(apex), sum(p[1] for p in apex) / len(apex))
        w = box[2] - box[0]
        local = [p for p in bone_pts if box[0] - x_pad * w <= p[0] <= box[2] + x_pad * w]
        if not local:
            row["flags"].append("excluded:no_bone_line_near_tooth"); rows.append(row); continue

        if len(cej) == 1:
            c = cej[0]
            root_len = dist(c, ap)
            if root_len < 1:
                row["flags"].append("excluded:degenerate_root_length"); rows.append(row); continue
            crest = min(local, key=lambda p: dist(c, p))
            rows.append(make_site(ti, box, "single", "single_cej", c, crest, ap, root_len,
                                  max_root_ratio, row["flags"]))
            continue

        mid = ((cej[0][0] + cej[1][0]) / 2, (cej[0][1] + cej[1][1]) / 2)
        root_len = dist(mid, ap)
        if root_len < 1:
            row["flags"].append("excluded:degenerate_root_length"); rows.append(row); continue
        for side, c in zip(("left", "right"), sorted(cej, key=lambda p: p[0])):
            crest = min(local, key=lambda p: dist(c, p))
            rows.append(make_site(ti, box, side, "two_cej", c, crest, ap, root_len,
                                  max_root_ratio, row["flags"]))
    return rows


def draw_overlay(img, rows, cv2):
    colors = {"two_cej": (0, 0, 255), "single_cej": (0, 165, 255)}  # BGR: red / orange
    for r in rows:
        if "pct" not in r:
            continue
        c, k, ap = (tuple(int(v) for v in r[key]) for key in ("cej", "crest", "apex"))
        color = colors.get(r["mode"], (0, 0, 255))
        cv2.line(img, c, k, color, 2)                 # CEJ -> crest
        cv2.line(img, c, ap, (0, 255, 0), 1)          # CEJ -> apex
        cv2.circle(img, c, 4, (255, 0, 0), -1)        # CEJ
        cv2.circle(img, ap, 4, (0, 255, 255), -1)     # apex
        cv2.putText(img, f"{r['pct']:.0f}%", k, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    return img


def find_image(folder, stem):
    for ext in (".jpg", ".jpeg", ".png"):
        p = Path(folder) / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--margin-px", type=float, default=5.0, help="tolerance for point-in-box tests")
    ap.add_argument("--x-pad", type=float, default=0.15, help="bone-line search padding, fraction of box width")
    ap.add_argument("--max-ratio", type=float, default=1.0,
                    help="exclude sites whose CEJ-crest exceeds this multiple of root length")
    ap.add_argument("--allow-single-cej", action="store_true",
                    help="also measure teeth with exactly one CEJ point (reported as a separate mode)")
    ap.add_argument("--overlay-dir", type=Path)
    ap.add_argument("--image-dir", action="append", default=[], help="Partition=path, repeatable")
    ap.add_argument("--overlay-count", type=int, default=8, help="overlays per partition, evenly spaced")
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    img_dirs = dict(s.split("=", 1) for s in a.image_dir)

    cv2 = np = None
    if a.overlay_dir:
        import cv2 as _cv2
        import numpy as _np
        cv2, np = _cv2, _np

    out, summary = [], {}
    for part in PARTITIONS:
        kdir = a.dataset_root / part / "Key Points Annotations"
        bdir = a.dataset_root / part / "Bone Level Annotations"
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
            kp, bones = load(kpath), load(bpath)
            boxes = kp.get("bboxes", [])
            cej_pts = kp.get("CEJ_Points", [])
            rows = measure_radiograph(kp, bones, a.margin_px, a.x_pad, a.max_ratio, a.allow_single_cej)

            # coverage diagnostics
            own = assign(cej_pts, boxes, a.margin_px)
            stats["teeth"] += len(boxes)
            for v in own.values():
                stats[f"cej_per_tooth_{min(len(v), 3)}"] += 1
            stats["cej_points_total"] += len(cej_pts)
            stats["cej_points_inside_any_box"] += sum(len(v) for v in own.values())
            stats["cej_points_in_2plus_boxes"] += count_shared_points(cej_pts, boxes, a.margin_px)

            for r in rows:
                r.update({"partition": part, "image_id": kpath.stem})
                if "pct" in r:
                    mode = r.get("mode", "two_cej")
                    stats[f"{mode}_sites_measured"] += 1
                    stats[f"{mode}_stage_{r['stage'].split()[0]}"] += 1
                else:
                    for f in r["flags"]:
                        if f.startswith("excluded"):
                            stats[f] += 1
                out.append(r)

            if kpath in overlay_set and part in img_dirs:
                ip = find_image(img_dirs[part], kpath.stem)
                if ip is not None:
                    img = cv2.imdecode(np.fromfile(ip, np.uint8), cv2.IMREAD_COLOR)
                    if img is not None:
                        a.overlay_dir.mkdir(parents=True, exist_ok=True)
                        draw_overlay(img, rows, cv2)
                        cv2.imencode(".png", img)[1].tofile(str(a.overlay_dir / f"{part}_{kpath.stem}.png"))
                        stats["overlays_written"] += 1
                else:
                    stats["overlay_image_not_found"] += 1
        summary[part] = dict(sorted(stats.items()))

    fields = ["partition", "image_id", "tooth_index", "site", "mode", "cej", "crest", "apex",
              "cej_to_crest_px", "cej_to_apex_px", "pct_raw", "pct", "stage", "flags"]
    with (a.output_dir / "bone_loss_sites.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in out:
            w.writerow({k: json.dumps(r[k]) if isinstance(r.get(k), (list, tuple)) else r.get(k) for k in fields})

    config = {"margin_px": a.margin_px, "x_pad": a.x_pad, "max_ratio": a.max_ratio,
              "allow_single_cej": a.allow_single_cej, "overlay_count_per_partition": a.overlay_count,
              "note": "Geometric heuristic; not a validated clinical measurement. Stage is a derived band."}
    (a.output_dir / "bone_loss_summary.json").write_text(
        json.dumps({"config": config, "summary": summary}, indent=2), encoding="utf-8")
    print(json.dumps({"config": config, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()