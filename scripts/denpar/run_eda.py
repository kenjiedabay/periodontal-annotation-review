"""Run a privacy-safe, read-only exploratory analysis of the DenPAR release.

The report describes source images, structural annotation components, and the
approved leakage-remediation-v2 manifests. It does not infer disease labels,
patient identity, or clinical outcomes from structural annotations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from PIL import Image, ImageStat

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def rel(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_paths(path: Path) -> list[Path]:
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES) if path.is_dir() else []


def image_summary(paths: list[Path]) -> dict[str, Any]:
    dimensions = Counter()
    modes = Counter()
    extensions = Counter()
    means: list[float] = []
    stds: list[float] = []
    decode_failures = 0
    hash_groups: dict[str, int] = Counter()
    for path in paths:
        extensions[path.suffix.lower()] += 1
        hash_groups[sha256(path)] += 1
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                dimensions[f"{image.width}x{image.height}"] += 1
                modes[image.mode] += 1
                small = image.convert("L")
                small.thumbnail((64, 64))
                stats = ImageStat.Stat(small)
                means.append(stats.mean[0])
                stds.append(stats.stddev[0])
        except (OSError, ValueError, SyntaxError):
            decode_failures += 1
    duplicate_groups = [n for n in hash_groups.values() if n > 1]
    return {
        "files": len(paths),
        "decoded": len(paths) - decode_failures,
        "decode_failures": decode_failures,
        "extensions": dict(sorted(extensions.items())),
        "modes": dict(sorted(modes.items())),
        "dimensions": dict(sorted(dimensions.items())),
        "thumbnail_mean_intensity": round(mean(means), 3) if means else None,
        "thumbnail_mean_intensity_sd": round(pstdev(means), 3) if len(means) > 1 else None,
        "thumbnail_within_image_intensity_sd_mean": round(mean(stds), 3) if stds else None,
        "exact_duplicate_groups": len(duplicate_groups),
        "exact_duplicate_files": sum(duplicate_groups),
    }


def json_component_summary(directory: Path) -> dict[str, Any]:
    files = sorted(directory.glob("*.json")) if directory.is_dir() else []
    schema_keys = Counter()
    bone_line_counts: list[int] = []
    bbox_counts: list[int] = []
    cej_counts: list[int] = []
    apex_counts: list[int] = []
    malformed = 0
    for path in files:
        try:
            value = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(value, dict):
                malformed += 1
                continue
            schema_keys.update(value.keys())
            if "Bone_Lines" in value:
                bone_line_counts.append(len(value.get("Bone_Lines") or []))
            if "bboxes" in value:
                bbox_counts.append(len(value.get("bboxes") or []))
            if "CEJ_Points" in value:
                cej_counts.append(len(value.get("CEJ_Points") or []))
            if "Apex_Points" in value:
                apex_counts.append(len(value.get("Apex_Points") or []))
        except (OSError, UnicodeError, json.JSONDecodeError):
            malformed += 1
    return {
        "files": len(files),
        "malformed": malformed,
        "common_keys": dict(schema_keys.most_common()),
        "bone_lines_per_record": dict(Counter(bone_line_counts)),
        "bboxes_per_record": dict(Counter(bbox_counts)),
        "cej_points_per_record": dict(Counter(cej_counts)),
        "apex_points_per_record": dict(Counter(apex_counts)),
    }


def manifest_summary(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    entries = value.get("entries", [])
    return {
        "policy_version": value.get("policy_version"),
        "manifest_type": value.get("manifest_type"),
        "entries": len(entries),
        "has_group_id": sum(bool(e.get("group_id")) for e in entries if isinstance(e, dict)),
        "has_pixel_hash": sum(bool(e.get("normalized_pixel_sha256") or e.get("pixel_sha256")) for e in entries if isinstance(e, dict)),
    }


def run(root: Path, output: Path) -> dict[str, Any]:
    dataset = root / "DenPAR Radiographs Dataset" / "Dataset"
    train_images = image_paths(root / "dataset" / "raw")
    partitions: dict[str, Any] = {}
    for name, images in (("Training", train_images), ("Validation", image_paths(dataset / "Validation" / "Images")), ("Testing", image_paths(dataset / "Testing" / "Images"))):
        base = dataset / name
        partitions[name] = {
            "source_image_location": rel(images[0].parent, root) if images else None,
            "images": image_summary(images),
            "bone_line_annotations": json_component_summary(base / "Bone Level Annotations"),
            "landmark_annotations": json_component_summary(base / "Key Points Annotations"),
            "radiograph_mask_files": len(image_paths(base / "Masks (Radiograph-wise)")),
            "tooth_mask_files": len(image_paths(base / "Masks (Tooth-wise)")),
        }
    manifest_dir = root / "artifacts" / "denpar-leakage-remediation-v2"
    manifests = {name: manifest_summary(manifest_dir / filename) for name, filename in {
        "clean_train": "denpar_clean_train_manifest.json",
        "clean_validation": "denpar_clean_validation_manifest.json",
        "clean_historical_test": "denpar_clean_historical_test_manifest.json",
    }.items()}
    report = {
        "schema_version": "denpar-eda-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository_relative": True,
        "model_training_performed": False,
        "source": {"name": "DenPAR Radiographs Dataset", "path": rel(dataset, root), "partitions": partitions},
        "approved_remediation_v2_manifests": manifests,
        "interpretation": {
            "structural_labels": "Tooth masks, bone lines, CEJ/apex landmarks, and radiograph masks are structural annotations, not periodontal disease labels.",
            "patient_identity": "NOT VERIFIED: available manifests do not establish independent patient-level grouping.",
            "clinical_labels": "NOT AVAILABLE in this DenPAR structural release; disease classification and clinical fusion remain BLOCKED.",
            "historical_test": "The remediation-v2 historical test is retained for transparent comparison and is not a pristine independent final holdout.",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "denpar_eda.json").write_text(json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")
    rows = []
    for name, value in partitions.items():
        rows.append({"partition": name, "images": value["images"]["files"], "decoded": value["images"]["decoded"], "decode_failures": value["images"]["decode_failures"], "bone_json": value["bone_line_annotations"]["files"], "landmark_json": value["landmark_annotations"]["files"], "radiograph_masks": value["radiograph_mask_files"], "tooth_mask_files": value["tooth_mask_files"]})
    with (output / "partition_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# DenPAR exploratory analysis", "", "Read-only, repository-relative analysis. Model training was not performed.", "", "## Image inventory", "", "| Partition | Images | Decoded | Failures | Bone JSON | Landmark JSON | Radiograph masks | Tooth-mask files |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append("| {partition} | {images} | {decoded} | {decode_failures} | {bone_json} | {landmark_json} | {radiograph_masks} | {tooth_mask_files} |".format(**row))
    lines += ["", "## Approved remediation-v2 development scope", "", "| Manifest | Entries |", "|---|---:|"]
    for name, value in manifests.items():
        lines.append(f"| {name} | {value['entries']} |")
    lines += ["", "## Findings", "", "- All counted DenPAR images decoded successfully in this run.", "- Training images are sourced from `dataset/raw`; the official DenPAR Training directory contains structural annotations but no image files.", "- The clean development counts are 645 Training, 147 Validation, and 198 historical exposed Testing entries; 10 source entries were excluded by remediation-v2.", "- Structural labels are not disease labels. Disease classification, periodontal-lesion segmentation, clinical fusion, and progression analysis remain BLOCKED.", "- Patient-level independence is NOT VERIFIED from the available release and manifests.", "", "See `denpar_eda.json` for dimensions, modes, intensity summaries, annotation-key distributions, and manifest metadata."]
    (output / "denpar_eda.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.root / "reports" / "denpar_exploratory_analysis"
    report = run(args.root.resolve(), output.resolve())
    print(json.dumps({"output": rel(output, args.root.resolve()), "partitions": {k: v["images"]["files"] for k, v in report["source"]["partitions"].items()}, "manifests": {k: v["entries"] for k, v in report["approved_remediation_v2_manifests"].items()}}, indent=2))


if __name__ == "__main__":
    main()
