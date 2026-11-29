from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError


SPLITS = ("Training", "Validation", "Test")
CAPTIONS = {
    "Training": "Train_captions.csv",
    "Validation": "Validation_captions.csv",
    "Test": "Test_captions.csv",
}
CLASS_NAMES = {
    0: "maxillary_roi",
    1: "mandibular_roi",
    2: "MGI0_normal",
    3: "MGI1_mild_localized",
    4: "MGI2_mild_generalized",
    5: "MGI3_moderate",
    6: "MGI4_severe",
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image(path: Path) -> dict:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
            gray = image.convert("L")
            pixel_digest = hashlib.sha256()
            pixel_digest.update(f"{width}x{height}|L|".encode("ascii"))
            pixel_digest.update(gray.tobytes())
            small = gray.resize((9, 8), Image.Resampling.LANCZOS)
            if hasattr(small, "get_flattened_data"):
                values = list(small.get_flattened_data())
            else:
                values = list(small.getdata())
            dhash = 0
            for y in range(8):
                for x in range(8):
                    dhash = (dhash << 1) | int(values[y * 9 + x] > values[y * 9 + x + 1])
        return {
            "valid": True,
            "width": width,
            "height": height,
            "file_sha256": sha256_file(path),
            "pixel_sha256": pixel_digest.hexdigest(),
            "dhash64": f"{dhash:016x}",
        }
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


def inspect_label(path: Path) -> dict:
    rows: list[dict] = []
    errors: list[dict] = []
    raw_lines = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    for line_number, line in enumerate(raw_lines, start=1):
        fields = line.split()
        try:
            if len(fields) != 5:
                raise ValueError(f"expected_5_fields_got_{len(fields)}")
            class_id = int(fields[0])
            coords = tuple(float(value) for value in fields[1:])
            if class_id not in CLASS_NAMES:
                raise ValueError("unknown_class")
            if not all(0.0 <= value <= 1.0 for value in coords):
                raise ValueError("coordinate_out_of_range")
            if coords[2] <= 0.0 or coords[3] <= 0.0:
                raise ValueError("nonpositive_box_size")
            rows.append({"line": line_number, "class_id": class_id, "coords": coords, "raw": line})
        except ValueError as exc:
            errors.append({"line": line_number, "raw": line, "reason": str(exc)})

    counts = Counter(row["class_id"] for row in rows)
    duplicate_rows = {line: line_numbers for line, line_numbers in _duplicate_lines(raw_lines).items()}
    tooth_boxes = sum(counts[class_id] for class_id in range(2, 7))
    structural_reasons: list[str] = []
    if counts[0] != 1:
        structural_reasons.append(f"maxillary_roi_count={counts[0]}")
    if counts[1] != 1:
        structural_reasons.append(f"mandibular_roi_count={counts[1]}")
    if tooth_boxes != 12:
        structural_reasons.append(f"tooth_box_count={tooth_boxes}")
    if duplicate_rows:
        structural_reasons.append("exact_duplicate_annotation_row")
    if errors:
        structural_reasons.append("malformed_annotation")
    return {
        "row_count": len(raw_lines),
        "valid_row_count": len(rows),
        "class_counts": dict(sorted(counts.items())),
        "tooth_box_count": tooth_boxes,
        "duplicate_rows": duplicate_rows,
        "errors": errors,
        "structural_reasons": structural_reasons,
    }


def _duplicate_lines(lines: list[str]) -> dict[str, list[int]]:
    positions: dict[str, list[int]] = defaultdict(list)
    for line_number, line in enumerate(lines, start=1):
        positions[line].append(line_number)
    return {line: indexes for line, indexes in positions.items() if len(indexes) > 1}


def hardlink_or_copy(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and create a conservative clean view of the gingivitis dataset.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    caption_rows_by_split: dict[str, list[dict]] = {}
    caption_fields_by_split: dict[str, list[str]] = {}
    for split in SPLITS:
        images = {path.stem: path for path in (source / split / "Images").glob("*.jpg")}
        labels = {path.stem: path for path in (source / split / "Labels").glob("*.txt")}
        caption_path = source / split / CAPTIONS[split]
        with caption_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            caption_fields_by_split[split] = list(reader.fieldnames or [])
            caption_rows_by_split[split] = list(reader)
        caption_counts = Counter(Path(row.get("FileName", "")).stem for row in caption_rows_by_split[split])
        for image_id in sorted(set(images) | set(labels) | set(caption_counts)):
            reasons: list[str] = []
            image_path = images.get(image_id)
            label_path = labels.get(image_id)
            if image_path is None:
                reasons.append("missing_image")
                image_info = {"valid": False, "error": "missing_image"}
            else:
                image_info = inspect_image(image_path)
                if not image_info["valid"]:
                    reasons.append("invalid_image")
            if label_path is None:
                reasons.append("missing_label")
                label_info = None
            else:
                label_info = inspect_label(label_path)
                reasons.extend(label_info["structural_reasons"])
            if caption_counts[image_id] != 3:
                reasons.append(f"caption_count={caption_counts[image_id]}")
            records.append({
                "record_id": f"{split}:{image_id}",
                "split": split,
                "image_id": image_id,
                "image_relative_path": str(image_path.relative_to(source)).replace("\\", "/") if image_path else None,
                "label_relative_path": str(label_path.relative_to(source)).replace("\\", "/") if label_path else None,
                "caption_count": caption_counts[image_id],
                "image": image_info,
                "label": label_info,
                "quarantine_reasons": sorted(set(reasons)),
            })

    pixel_groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        if record["image"].get("valid"):
            pixel_groups[record["image"]["pixel_sha256"]].append(record)
    exact_duplicate_groups = []
    for pixel_hash, group in pixel_groups.items():
        if len(group) < 2:
            continue
        partitions = sorted({record["split"] for record in group})
        entry = {
            "pixel_sha256": pixel_hash,
            "records": [record["record_id"] for record in group],
            "partitions": partitions,
            "cross_split": len(partitions) > 1,
        }
        exact_duplicate_groups.append(entry)
        if entry["cross_split"]:
            for record in group:
                record["quarantine_reasons"].append("cross_split_exact_image_duplicate")
        else:
            canonical = sorted(group, key=lambda record: record["record_id"])[0]
            entry["canonical_record"] = canonical["record_id"]
            for record in group:
                if record is not canonical:
                    record["quarantine_reasons"].append("within_split_exact_image_duplicate_noncanonical")

    valid_images = [record for record in records if record["image"].get("valid")]
    near_duplicate_candidates = []
    for index, left in enumerate(valid_images):
        left_hash = int(left["image"]["dhash64"], 16)
        for right in valid_images[index + 1 :]:
            if left["split"] == right["split"]:
                continue
            distance = (left_hash ^ int(right["image"]["dhash64"], 16)).bit_count()
            if distance <= 3 and left["image"]["pixel_sha256"] != right["image"]["pixel_sha256"]:
                near_duplicate_candidates.append({
                    "left": left["record_id"],
                    "right": right["record_id"],
                    "dhash_hamming_distance": distance,
                    "interpretation": "manual_review_candidate_not_automatically_quarantined",
                })

    for record in records:
        record["quarantine_reasons"] = sorted(set(record["quarantine_reasons"]))
        record["status"] = "quarantined" if record["quarantine_reasons"] else "included"

    link_modes = Counter()
    included_ids: dict[str, set[str]] = defaultdict(set)
    for record in records:
        if record["status"] != "included":
            continue
        split = record["split"]
        included_ids[split].add(record["image_id"])
        for kind, folder in (("image_relative_path", "Images"), ("label_relative_path", "Labels")):
            source_path = source / record[kind]
            destination = output / "Dataset" / split / folder / source_path.name
            link_modes[hardlink_or_copy(source_path, destination)] += 1

    for split in SPLITS:
        destination = output / "Dataset" / split / CAPTIONS[split]
        destination.parent.mkdir(parents=True, exist_ok=True)
        fields = caption_fields_by_split[split]
        with destination.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(
                row for row in caption_rows_by_split[split]
                if Path(row.get("FileName", "")).stem in included_ids[split]
            )

    manifests = output / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    (manifests / "records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    quarantined = [record for record in records if record["status"] == "quarantined"]
    (manifests / "quarantine.json").write_text(json.dumps(quarantined, indent=2), encoding="utf-8")
    (manifests / "exact_duplicate_groups.json").write_text(json.dumps(exact_duplicate_groups, indent=2), encoding="utf-8")
    (manifests / "near_duplicate_candidates.json").write_text(json.dumps(near_duplicate_candidates, indent=2), encoding="utf-8")

    included = [record for record in records if record["status"] == "included"]
    class_counts = Counter()
    for record in included:
        class_counts.update({int(key): value for key, value in record["label"]["class_counts"].items()})
    report = {
        "schema_version": "gingivitis-clean-v1",
        "source": str(source),
        "source_preserved": True,
        "cleaning_policy": "exclude entire record when image, label, caption, or expected 12-tooth structure is invalid; never infer or rewrite clinical labels",
        "class_names": CLASS_NAMES,
        "records_total": len(records),
        "records_included": len(included),
        "records_quarantined": len(quarantined),
        "included_by_split": dict(Counter(record["split"] for record in included)),
        "quarantined_by_split": dict(Counter(record["split"] for record in quarantined)),
        "included_class_counts": dict(sorted(class_counts.items())),
        "exact_duplicate_groups": len(exact_duplicate_groups),
        "cross_split_exact_duplicate_groups": sum(group["cross_split"] for group in exact_duplicate_groups),
        "near_duplicate_candidates_cross_split": len(near_duplicate_candidates),
        "materialization": dict(link_modes),
        "limitations": [
            "MGI0 is substantially underrepresented.",
            "Annotations are bounding boxes, not gingival segmentation masks.",
            "Only 12 anterior teeth in standardized frontal photographs are represented.",
            "Near-duplicate candidates are reported but not automatically excluded.",
            "Clinical labels were preserved exactly and were not corrected without expert adjudication.",
        ],
    }
    report_path = output / "audit_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report_hash = sha256_file(report_path)
    (output / "audit_report.json.sha256").write_text(f"{report_hash}  audit_report.json\n", encoding="ascii")
    (output / "README.md").write_text(
        "# Gingivitis clean v1\n\n"
        "This is a derived, reproducible training view. The original RAR and extracted source are unchanged. "
        "Records with malformed or unexpected annotations are excluded as whole image-label-caption units; "
        "clinical labels are never guessed or silently rewritten. See `audit_report.json` and `manifests/`.\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
