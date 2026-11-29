"""Read-only exploratory data analysis for the Perio-KPT standard-box source."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

try:
    from PIL import Image
except Exception:  # pragma: no cover - report the limitation in output
    Image = None


KEYPOINTS = ["CEJ-m", "BL-m", "RL-m", "CEJ-d", "BL-d", "RL-d", "RL-c", "FA", "FBL-m", "FBL-d", "ARR"]
CLASSES = {0: "single-root", 1: "double-root", 2: "triple-root", 3: "ARR", 4: "PLS"}
EXPECTED_VALUES = 5 + 3 * len(KEYPOINTS)


def quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "p25": None, "median": None, "p75": None, "max": None, "mean": None}
    values = sorted(values)
    def q(p: float) -> float:
        pos = (len(values) - 1) * p
        lo, hi = math.floor(pos), math.ceil(pos)
        if lo == hi:
            return values[lo]
        return values[lo] + (values[hi] - values[lo]) * (pos - lo)
    return {"min": values[0], "p25": q(.25), "median": q(.5), "p75": q(.75), "max": values[-1], "mean": sum(values) / len(values)}


def analyze_partition(root: Path, partition: str) -> dict:
    base = root / partition
    layouts = [(base / "images", base / "labels")]
    if not layouts[0][0].exists():
        layouts = [(base / split / "images", base / split / "labels") for split in ("train", "val")]
    images, labels = {}, {}
    for image_dir, label_dir in layouts:
        images.update({p.stem: p for p in image_dir.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}})
        labels.update({p.stem: p for p in label_dir.glob("*.txt")})
    class_counts, visibility = Counter(), Counter()
    widths, heights, boxes_per_image, image_widths, image_heights = [], [], [], [], []
    malformed, out_of_bounds, nonfinite = [], [], []
    object_count = 0
    for stem, image_path in images.items():
        if Image is not None:
            try:
                with Image.open(image_path) as im:
                    image_widths.append(im.width); image_heights.append(im.height)
            except Exception:
                pass
        label_path = labels.get(stem)
        if label_path is None:
            continue
        n = 0
        for line_no, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
            if not raw.strip():
                continue
            parts = raw.split()
            if len(parts) != EXPECTED_VALUES:
                malformed.append({"file": label_path.name, "line": line_no, "value_count": len(parts)})
                continue
            try:
                vals = [float(v) for v in parts]
            except ValueError:
                malformed.append({"file": label_path.name, "line": line_no, "reason": "non-numeric"})
                continue
            if not all(math.isfinite(v) for v in vals):
                nonfinite.append({"file": label_path.name, "line": line_no})
                continue
            cls = int(vals[0])
            class_counts[str(cls)] += 1
            cx, cy, w, h = vals[1:5]
            widths.append(w); heights.append(h)
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                out_of_bounds.append({"file": label_path.name, "line": line_no})
            for i, kp in enumerate(KEYPOINTS):
                vis = int(vals[5 + 3 * i + 2])
                visibility[kp + ":" + str(vis)] += 1
                if vis not in (0, 1, 2):
                    out_of_bounds.append({"file": label_path.name, "line": line_no, "reason": "invalid_visibility"})
            n += 1
            object_count += 1
        boxes_per_image.append(n)
    return {
        "partition": partition,
        "image_count": len(images), "label_file_count": len(labels),
        "paired_image_label_count": len(set(images) & set(labels)),
        "orphan_images": len(set(images) - set(labels)), "orphan_labels": len(set(labels) - set(images)),
        "object_count": object_count, "images_with_zero_objects": sum(n == 0 for n in boxes_per_image),
        "class_counts": {CLASSES.get(int(k), "unknown-" + k): v for k, v in sorted(class_counts.items())},
        "visibility_counts": {k: v for k, v in sorted(visibility.items())},
        "bbox_width_normalized": quantiles(widths), "bbox_height_normalized": quantiles(heights),
        "objects_per_image": quantiles([float(n) for n in boxes_per_image]),
        "image_width": quantiles([float(x) for x in image_widths]), "image_height": quantiles([float(x) for x in image_heights]),
        "malformed_rows": malformed, "nonfinite_rows": nonfinite, "integrity_issue_rows": out_of_bounds,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=Path("datasets/sources/perio_kpt/extracted/Periodontal_Keypoint_Dataset"))
    ap.add_argument("--out", type=Path, default=Path("reports/perio_kpt_eda"))
    args = ap.parse_args()
    source = args.source
    standard = source / "1_Experiment" / "standard_box"
    partitions = [f"f{i}" for i in range(5)]
    results = {p: analyze_partition(standard, p) for p in partitions}
    results["holdout_test_standard_box"] = analyze_partition(source / "1_Experiment", "holdout_test_standard_box")
    results["metadata"] = {"source": "datasets/sources/perio_kpt/extracted/Periodontal_Keypoint_Dataset/1_Experiment/standard_box", "expected_values_per_row": EXPECTED_VALUES, "keypoints": KEYPOINTS, "classes": CLASSES}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    lines = ["# Perio-KPT exploratory data analysis", "", "Read-only audit of the protocol-approved `1_Experiment/standard_box` source.", "The 18-image holdout is reported separately and was not pooled with folds.", "", "## Coverage", "", "| Partition | Images | Labels | Paired | Objects | Malformed rows | Integrity issues |", "|---|---:|---:|---:|---:|---:|---:|"]
    for p in partitions + ["holdout_test_standard_box"]:
        r = results[p]
        lines.append(f"| {p} | {r['image_count']} | {r['label_file_count']} | {r['paired_image_label_count']} | {r['object_count']} | {len(r['malformed_rows']) + len(r['nonfinite_rows'])} | {len(r['integrity_issue_rows'])} |")
    pooled = {"images": sum(results[p]["image_count"] for p in partitions), "objects": sum(results[p]["object_count"] for p in partitions)}
    lines += ["", "## Fold-level label composition", "", "Class counts and visibility counts are kept as annotation summaries; they are not disease labels.", ""]
    for p in partitions:
        r = results[p]
        lines += [f"### {p}", "", f"Classes: `{json.dumps(r['class_counts'], sort_keys=True)}`", "", f"Visibility: `{json.dumps(r['visibility_counts'], sort_keys=True)}`", "", f"Normalized box width: `{json.dumps(r['bbox_width_normalized'])}`", "", f"Normalized box height: `{json.dumps(r['bbox_height_normalized'])}`", ""]
    lines += ["## Findings", "", f"- The five folds contain {pooled['images']} fold-image entries and {pooled['objects']} annotated objects; because each radiograph appears in a train/validation role in each frozen fold, these are fold-entry counts, not unique-radiograph counts.", "- Visibility zero is unavailable/not applicable and should remain masked during heatmap training; visibility one and two are annotated points and should be reported separately.", "- The dataset contains tooth/root-type and landmark annotations, not expert disease, stage, grade, CAL, probing-depth, or progression labels.", "- Patient identifiers are unavailable, so patient-level independence cannot be verified from this EDA.", "- See `summary.json` for complete aggregate statistics and row-level issue counts; filenames are retained there only for reproducibility of malformed/integrity checks.", "", "## Scope limitations", "", "This EDA does not validate clinical correctness of landmark placement, does not infer periodontal diagnosis, and does not evaluate model performance. The holdout remains untouched for later locked evaluation.", ""]
    (args.out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.out / 'report.md'} and {args.out / 'summary.json'}")


if __name__ == "__main__":
    main()
