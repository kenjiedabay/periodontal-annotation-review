"""Audit and prepare gingivitis labels for a future 12-tooth ordinal model.

This script does not train a model and does not rewrite source labels. The
current cleaned dataset is YOLO detection data, so a fixed tooth identity
cannot be inferred safely from box order. It therefore emits spatially sorted
profiles as analysis-only variables and marks the 12-tooth target unavailable
unless a future identity-bearing annotation source is supplied.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev

from PIL import Image, ImageChops, ImageStat


SPLITS = ("Training", "Validation", "Test")
SOURCE_TO_MGI = {2: 0, 3: 1, 4: 2, 5: 3, 6: 4}
MGI_NAMES = ("MGI0", "MGI1", "MGI2", "MGI3", "MGI4")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def parse_label(path: Path) -> list[dict]:
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{path}:{line_number}: expected YOLO class cx cy width height")
        source_class = int(fields[0])
        # Classes 0 and 1 are the maxillary/mandibular ROI boxes. They are
        # useful for future jaw assignment but are not gingivitis grades.
        if source_class in (0, 1):
            continue
        if source_class not in SOURCE_TO_MGI:
            raise ValueError(f"{path}:{line_number}: unsupported source class {source_class}")
        cx, cy, width, height = (float(value) for value in fields[1:])
        if not all(0.0 <= value <= 1.0 for value in (cx, cy, width, height)):
            raise ValueError(f"{path}:{line_number}: normalized box value outside [0, 1]")
        records.append({
            "source_class": source_class,
            "mgi": SOURCE_TO_MGI[source_class],
            "cx": cx,
            "cy": cy,
            "width": width,
            "height": height,
            "line_number": line_number,
        })
    return records


def image_features(path: Path) -> dict:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        stat = ImageStat.Stat(rgb)
        gray = rgb.convert("L")
        gray_stat = ImageStat.Stat(gray)
        # A simple, reproducible sharpness proxy: mean absolute horizontal
        # pixel difference. It is an audit variable, not a clinical feature.
        small = gray.resize((256, 256))
        sharpness = ImageStat.Stat(ImageChops.difference(small.crop((1, 0, 256, 256)), small.crop((0, 0, 255, 256)))).mean[0]
        return {
            "width": image.width,
            "height": image.height,
            "mean_r": stat.mean[0],
            "mean_g": stat.mean[1],
            "mean_b": stat.mean[2],
            "mean_luminance": gray_stat.mean[0],
            "luminance_std": gray_stat.stddev[0],
            "sharpness_proxy": sharpness,
        }


def load_manifest(path: Path | None) -> dict[tuple[str, str], dict]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {(row["frozen_split"], row["image_id"]): row for row in csv.DictReader(handle)}


def profile_for(boxes: list[dict]) -> dict:
    ordered = sorted(boxes, key=lambda item: (item["cy"], item["cx"]))
    grades = [item["mgi"] for item in ordered]
    counts = Counter(grades)
    active = len(grades)
    values = [float(value) for value in grades]
    upper = [item["mgi"] for item in boxes if item["cy"] < 0.5]
    lower = [item["mgi"] for item in boxes if item["cy"] >= 0.5]
    return {
        "spatial_order_mgi_profile": grades,
        "spatial_order_profile_key": ",".join(str(value) for value in grades),
        "spatial_order_is_analysis_only": True,
        "box_count": active,
        "mean_mgi": mean(values) if values else None,
        "max_mgi": max(values) if values else None,
        "min_mgi": min(values) if values else None,
        "std_mgi": pstdev(values) if len(values) > 1 else 0.0 if values else None,
        "range_mgi": max(values) - min(values) if values else None,
        "share_mgi3_or_4": sum(value >= 3 for value in values) / active if active else None,
        "upper_mean_mgi": mean(upper) if upper else None,
        "lower_mean_mgi": mean(lower) if lower else None,
        "upper_minus_lower_mgi": (mean(upper) - mean(lower)) if upper and lower else None,
        "mgi_counts": {name: counts[index] for index, name in enumerate(MGI_NAMES)},
    }


def audit(args: argparse.Namespace) -> dict:
    dataset = args.dataset.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.split_manifest.resolve() if args.split_manifest else None)
    rows: list[dict] = []
    errors: list[str] = []
    split_counts: dict[str, Counter] = defaultdict(Counter)
    block_counts: dict[str, Counter] = defaultdict(Counter)
    profile_counts: Counter = Counter()
    feature_rows: list[dict] = []

    for split in SPLITS:
        image_dir = dataset / split / "Images"
        label_dir = dataset / split / "Labels"
        images = sorted(image_dir.glob("*.jpg"))
        if not images:
            errors.append(f"No images found for {split}: {image_dir}")
            continue
        for image_path in images:
            image_id = image_path.stem
            label_path = label_dir / f"{image_id}.txt"
            try:
                boxes = parse_label(label_path)
                features = image_features(image_path) if args.image_features else {}
            except Exception as exc:  # retain all failures in the report
                errors.append(str(exc))
                continue
            profile = profile_for(boxes)
            block = "early_le_269" if int(image_id) <= 269 else "late_gt_269"
            for mgi, count in profile["mgi_counts"].items():
                split_counts[split][mgi] += count
                block_counts[block][mgi] += count
            profile_counts[profile["spatial_order_profile_key"]] += 1
            manifest_row = manifest.get((split, image_id))
            row = {
                "split": split,
                "image_id": image_id,
                "id_block": block,
                "image_sha256": sha256(image_path),
                "label_sha256": sha256(label_path),
                "official_manifest_match": manifest_row is not None,
                "official_group_id": manifest_row.get("group_id") if manifest_row else None,
                "target_schema": "YOLO boxes with MGI0..MGI4 classes",
                "fixed_12_tooth_identity_available": False,
                "not_graded_mask_available": False,
                **profile,
                **features,
            }
            rows.append(row)
            if args.image_features:
                feature_rows.append({key: value for key, value in row.items() if key not in {"mgi_counts", "spatial_order_mgi_profile"}})

    if manifest:
        expected = set(manifest)
        actual = {(row["split"], row["image_id"]) for row in rows}
        if expected != actual:
            errors.append(f"official manifest mismatch: missing={len(expected - actual)}, unexpected={len(actual - expected)}")

    report = {
        "schema_version": "gingivitis-ordinal-audit-v1",
        "dataset": str(dataset),
        "split_manifest": str(args.split_manifest.resolve()) if args.split_manifest else None,
        "source_label_schema": {
            "format": "YOLO detection labels",
            "source_classes": {str(key): f"MGI{value}" for key, value in SOURCE_TO_MGI.items()},
            "fixed_tooth_outputs": 12,
            "fixed_tooth_identity_available": False,
            "not_graded_mask_available": False,
            "decision": "Do not train 12 identity-specific heads from these boxes until tooth IDs are supplied.",
        },
        "records": len(rows),
        "split_counts": {split: dict(counter) for split, counter in split_counts.items()},
        "id_block_counts": {block: dict(counter) for block, counter in block_counts.items()},
        "id_block_definition": "early_le_269 means numeric image ID <= 269; late_gt_269 means > 269",
        "spatial_profile": {
            "distinct_profiles": len(profile_counts),
            "note": "Profiles are sorted by normalized box y then x and are analysis-only, not tooth identities.",
            "top_profiles": [{"profile": key, "images": count} for key, count in profile_counts.most_common(20)],
        },
        "image_features": args.image_features,
        "errors": errors,
        "preparation_status": "blocked_for_12_tooth_supervision" if not errors else "audit_completed_with_errors",
    }
    (output / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output / "image_records.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    if feature_rows:
        with (output / "image_features.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(feature_rows[0]))
            writer.writeheader()
            writer.writerows(feature_rows)
    print(json.dumps({
        "output": str(output),
        "records": len(rows),
        "split_counts": report["split_counts"],
        "id_block_counts": report["id_block_counts"],
        "distinct_spatial_profiles": report["spatial_profile"]["distinct_profiles"],
        "preparation_status": report["preparation_status"],
        "errors": errors[:10],
    }, indent=2))
    return report


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=root / "dataset/gingivitis_clean_v1/cleaned/Dataset")
    parser.add_argument("--split-manifest", type=Path, default=root / "artifacts/gingivitis-image-level-split-v2/split_manifest.csv")
    parser.add_argument("--output", type=Path, default=root / "artifacts/gingivitis-ordinal-audit")
    # Image decoding is deliberately opt-in; the label audit is the default
    # preparation pass and is substantially faster on the full dataset.
    parser.add_argument("--image-features", action=argparse.BooleanOptionalAction, default=False)
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
