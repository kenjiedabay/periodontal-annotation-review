"""Stage 1 data-readiness and provenance gate.

Read-only audit for the thesis prototype. It writes reports only below the
explicit output directory and never changes source images, annotations, or
dataset manifests. The report intentionally uses aggregate counts and short
content hashes instead of source filenames or possible patient identifiers.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
STATUS = {"SUPPORTED", "PARTIAL", "BLOCKED", "UNKNOWN", "NOT_APPLICABLE"}


def safe_rel(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_probe(path: Path) -> dict[str, Any]:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return {"decoded": True, "width": image.width, "height": image.height, "mode": image.mode}
    except (OSError, ValueError, SyntaxError) as error:
        return {"decoded": False, "error": type(error).__name__}


def image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def direct_image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def summarize_images(paths: Iterable[Path], root: Path) -> dict[str, Any]:
    paths = list(paths)
    dimensions: Counter[str] = Counter()
    extensions: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    hashes: defaultdict[str, list[str]] = defaultdict(list)
    unreadable: list[str] = []
    for path in paths:
        extensions[path.suffix.lower()] += 1
        probe = image_probe(path)
        if not probe["decoded"]:
            unreadable.append(file_hash(path)[:16])
            continue
        dimensions[f"{probe['width']}x{probe['height']}"] += 1
        modes[probe["mode"]] += 1
        hashes[file_hash(path)].append(file_hash(path)[:16])
    duplicate_groups = [values for values in hashes.values() if len(values) > 1]
    return {
        "files": len(paths),
        "extensions": dict(sorted(extensions.items())),
        "decoded": len(paths) - len(unreadable),
        "decode_failures": len(unreadable),
        "failure_keys": sorted(unreadable),
        "dimensions": dict(sorted(dimensions.items())),
        "modes": dict(sorted(modes.items())),
        "exact_duplicate_groups": len(duplicate_groups),
        "exact_duplicate_file_count": sum(len(group) for group in duplicate_groups),
        "hash_method": "SHA-256 of original file bytes; duplicates do not establish patient identity",
    }


def read_json(path: Path) -> tuple[Any | None, str | None]:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig")), None
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        return None, type(error).__name__


def local_annotation_audit(images: list[Path], annotation_dir: Path, root: Path) -> dict[str, Any]:
    image_keys = {path.stem for path in images}
    counts: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    severity: Counter[str] = Counter()
    malformed: list[str] = []
    mismatched = 0
    expert_validated = 0
    annotation_paths = sorted(annotation_dir.glob("*.json")) if annotation_dir.is_dir() else []
    for path in images:
        annotation_path = annotation_dir / f"{path.stem}.json"
        if not annotation_path.exists():
            counts["missing"] += 1
            continue
        value, error = read_json(annotation_path)
        if error or not isinstance(value, dict):
            counts["malformed"] += 1
            malformed.append(file_hash(annotation_path)[:16])
            continue
        if str(value.get("image_id", "")) != path.stem:
            mismatched += 1
            counts["image_id_mismatch"] += 1
            continue
        counts["valid_schema_candidate"] += 1
        if value.get("disease_status") is not None:
            labels[str(value["disease_status"])] += 1
        if value.get("severity") is not None:
            severity[str(value["severity"])] += 1
        if value.get("expert_validated") is True:
            expert_validated += 1
    orphan = [path for path in annotation_paths if path.stem not in image_keys]
    return {
        "image_count": len(images),
        "annotation_files": len(annotation_paths),
        "record_status_counts": dict(sorted(counts.items())),
        "malformed_annotation_count": len(malformed),
        "image_id_mismatch_count": mismatched,
        "orphan_annotation_count": len(orphan),
        "disease_label_distribution": dict(sorted(labels.items())),
        "severity_distribution": dict(sorted(severity.items())),
        "expert_validated_count": expert_validated,
        "privacy_safe_failure_keys": sorted(malformed),
        "semantics": "Project-local annotation schema; expert validation is counted only when explicitly true.",
    }


def denpar_audit(root: Path) -> dict[str, Any]:
    dataset = root / "DenPAR Radiographs Dataset" / "Dataset"
    partitions: dict[str, Any] = {}
    component_names = {
        "images": "Images",
        "bone_line_annotations": "Bone Level Annotations",
        "landmark_annotations": "Key Points Annotations",
        "radiograph_masks": "Masks (Radiograph-wise)",
        "tooth_masks": "Masks (Tooth-wise)",
    }
    for partition in ("Training", "Validation", "Testing"):
        base = dataset / partition
        image_paths = image_files(base / "Images")
        components: dict[str, int] = {}
        for key, name in component_names.items():
            location = base / name
            components[key] = len(image_files(location)) if key.endswith("masks") or key == "images" else len(list(location.glob("*.json"))) if location.is_dir() else 0
        partitions[partition] = {"images": summarize_images(image_paths, root), "annotation_component_counts": components}
    return {
        "source": "DenPAR Radiographs Dataset",
        "path": safe_rel(dataset, root) if dataset.exists() else None,
        "partitions": partitions,
        "grouping": {"status": "UNKNOWN", "reason": "Patient identifiers are not verified in the available structural release."},
        "label_semantics": {
            "tooth_masks": "tooth-instance/region structure; not periodontal disease labels",
            "bone_line_annotations": "image-level bone-line structural annotations; not expert lesion masks",
            "landmark_annotations": "CEJ/apex/keypoint annotations; not a disease taxonomy",
            "radiograph_masks": "radiograph-wise structural masks; disease meaning not established by this audit",
        },
    }


def brar_audit(root: Path) -> dict[str, Any]:
    base = root / "BRAR Dataset" / "BRAR-anchored multimodal dataset"
    metadata = base / "meta_data.csv"
    rows: list[dict[str, str]] = []
    if metadata.is_file():
        with metadata.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    image_paths = image_files(base)
    labels = Counter(row.get("Level", "") for row in rows if row.get("Level", "") != "")
    fields = sorted(rows[0].keys()) if rows else []
    clinical = [field for field in fields if field.lower() in {"pd", "cal", "bop", "mobility", "plaque index", "smoking status", "diabetes", "treatment history"}]
    return {
        "source": "BRAR",
        "path": safe_rel(base, root) if base.exists() else None,
        "metadata_path": safe_rel(metadata, root) if metadata.exists() else None,
        "image_summary": summarize_images(image_paths, root),
        "metadata_rows": len(rows),
        "metadata_fields": fields,
        "level_distribution": dict(sorted(labels.items())),
        "periodontal_clinical_fields_found": clinical,
        "grouping": {"status": "UNKNOWN", "reason": "Metadata fields do not establish patient-level split independence for this audit."},
        "semantics": "Patient-level panoramic bone-resorption grading; not localized periodontal disease classification.",
    }


def clinical_audit(brar: dict[str, Any], root: Path) -> dict[str, Any]:
    declared = {"pd", "cal", "bop", "mobility", "plaque index", "pain", "smoking status", "diabetes", "treatment history"}
    found = {field.lower() for field in brar.get("metadata_fields", [])}
    periodontal_reference_fields = {"pd", "cal", "bop", "mobility", "plaque index"}
    return {
        "verified_periodontal_fields": sorted(found & declared),
        "requested_clinical_reference_fields": sorted(periodontal_reference_fields),
        "missing_clinical_reference_fields": sorted(periodontal_reference_fields - found),
        "cal_available": "cal" in found,
        "probing_depth_available": "pd" in found,
        "available_non_periodontal_brar_fields": sorted(found - declared),
        "paired_to_project_local_images": False,
        "status": "BLOCKED",
        "reason": "CAL and probing depth are not available as verified image-paired clinical reference standards; clinical diagnosis/staging cannot be validated from the images alone.",
    }


def longitudinal_audit(root: Path) -> dict[str, Any]:
    candidates: list[str] = []
    for path in root.rglob("*.csv"):
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        try:
            with path.open(encoding="utf-8-sig", newline="") as handle:
                fields = [field or "" for field in (csv.DictReader(handle).fieldnames or [])]
            if any(token in field.lower() for field in fields for token in ("follow_up", "followup", "visit_date", "acquisition_date", "baseline", "longitud")):
                candidates.append(safe_rel(path, root))
        except (OSError, UnicodeError):
            continue
    return {
        "candidate_manifest_count": len(candidates),
        "candidate_manifests": candidates,
        "verified_eligible_pairs": 0,
        "status": "BLOCKED",
        "reason": "No manifest was verified with same-case identity, same-site correspondence, ordered visits, interval, and follow-up target.",
    }


def split_overlap_audit(root: Path) -> dict[str, Any]:
    """Check known frozen manifests without copying their source metadata."""
    candidates = {
        "train": root / "artifacts" / "denpar-leakage-remediation-v1" / "denpar_clean_train_manifest.json",
        "validation": root / "artifacts" / "denpar-leakage-remediation-v1" / "denpar_clean_validation_manifest.json",
        "test": root / "artifacts" / "denpar-leakage-remediation-v1" / "denpar_clean_historical_test_manifest.json",
    }
    groups: dict[str, set[str]] = {}
    hashes: dict[str, set[str]] = {}
    found: list[str] = []
    for split, path in candidates.items():
        value, error = read_json(path)
        if error or not isinstance(value, dict):
            continue
        entries = value.get("entries") if isinstance(value.get("entries"), list) else []
        groups[split] = {str(item.get("group_id")) for item in entries if isinstance(item, dict) and item.get("group_id")}
        hashes[split] = {str(item.get("pixel_sha256")) for item in entries if isinstance(item, dict) and item.get("pixel_sha256")}
        found.append(safe_rel(path, root))
    group_overlaps, pixel_overlaps = split_overlap_counts(groups, hashes)
    return {"manifests_found": found, "group_overlap_counts": group_overlaps, "pixel_hash_overlap_counts": pixel_overlaps, "status": "PARTIAL" if found and not any(group_overlaps.values()) and not any(pixel_overlaps.values()) else "UNKNOWN" if not found else "PARTIAL", "grouping_basis": "reported by manifest; independent patient identity is not inferred"}


def split_overlap_counts(groups: dict[str, set[str]], hashes: dict[str, set[str]]) -> tuple[dict[str, int], dict[str, int]]:
    group_overlaps = {f"{left}_vs_{right}": len(groups.get(left, set()) & groups.get(right, set())) for left in groups for right in groups if left < right}
    pixel_overlaps = {f"{left}_vs_{right}": len(hashes.get(left, set()) & hashes.get(right, set())) for left in hashes for right in hashes if left < right}
    return group_overlaps, pixel_overlaps


def dataset_validation_layers(
    local: dict[str, Any],
    denpar: dict[str, Any],
    clinical: dict[str, Any],
    split_audit: dict[str, Any],
) -> list[dict[str, Any]]:
    """Report validation layers without treating clinical variables as mandatory for every task.

    CAL/PD are required for clinical diagnosis or staging validation, but are not
    required to validate image decoding, provenance, split hygiene, or structural
    tooth/landmark annotations. Those task-specific boundaries are reported here.
    """
    annotation_count = sum(
        sum(partition["annotation_component_counts"].values())
        for partition in denpar.get("partitions", {}).values()
    )
    # Presence and schema counts do not prove annotation correctness. Until a
    # coordinate/visibility audit and blinded expert overlay review are present,
    # structural validity remains PARTIAL.
    structural_status = "PARTIAL" if annotation_count and local.get("decoded") == local.get("files") else "BLOCKED"
    return [
        {
            "layer": "source_integrity",
            "status": "SUPPORTED" if local.get("decoded") == local.get("files") else "PARTIAL",
            "checks": ["file inventory", "image decoding", "dimensions", "encoding/mode", "exact byte duplicates"],
            "evidence": {"files": local.get("files", 0), "decoded": local.get("decoded", 0), "decode_failures": local.get("decode_failures", 0)},
        },
        {
            "layer": "record_and_annotation_linkage",
            "status": "PARTIAL" if local.get("record_status_counts", {}).get("missing", 0) else "SUPPORTED",
            "checks": ["image-to-record pairing", "missing records", "malformed records", "orphan records", "annotation schema and IDs"],
            "evidence": local.get("record_status_counts", {}),
        },
        {
            "layer": "structural_annotation_validity",
            "status": structural_status,
            "checks": ["tooth masks/boxes", "bone-line annotations", "CEJ/apex landmarks", "coordinate bounds", "visual expert review of a sampled overlay set"],
            "evidence": "Structural targets may be validated without CAL/PD, but they must not be renamed as disease labels.",
        },
        {
            "layer": "label_provenance_and_semantics",
            "status": "BLOCKED",
            "checks": ["label source", "annotator qualifications", "labeling protocol", "label-to-image linkage", "definition compatibility across datasets"],
            "evidence": "No verified expert disease-label provenance is established by this audit.",
        },
        {
            "layer": "clinical_reference_standard",
            "status": "BLOCKED" if clinical.get("status") != "SUPPORTED" else "SUPPORTED",
            "checks": ["CAL", "probing depth", "clinical diagnosis/stage/grade", "site-to-image correspondence", "blinded expert adjudication"],
            "evidence": {
                "cal_available": clinical.get("cal_available", False),
                "probing_depth_available": clinical.get("probing_depth_available", False),
                "reason": clinical.get("reason"),
            },
        },
        {
            "layer": "split_and_leakage_control",
            "status": split_audit.get("status", "UNKNOWN"),
            "checks": ["patient/case grouping", "exact duplicate overlap", "near-duplicate review", "preprocessing leakage", "held-out test lock"],
            "evidence": split_audit,
        },
        {
            "layer": "clinical_task_readiness",
            "status": "BLOCKED",
            "checks": ["pre-specified target", "reference standard", "class balance", "patient-independent holdout", "expert adjudication"],
            "evidence": "Clinical classification or staging cannot be validated from radiographs alone when CAL/PD and verified clinical labels are unavailable.",
        },
    ]


def readiness_matrix(local: dict[str, Any], denpar: dict[str, Any], brar: dict[str, Any], clinical: dict[str, Any], longitudinal: dict[str, Any], split_audit: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    local_labels = local["expert_validated_count"] > 0 and bool(local["disease_label_distribution"])
    partition_images = sum(item["images"]["files"] for item in denpar["partitions"].values())
    tooth_masks = sum(item["annotation_component_counts"]["tooth_masks"] for item in denpar["partitions"].values())
    bone_lines = sum(item["annotation_component_counts"]["bone_line_annotations"] for item in denpar["partitions"].values())
    landmarks = sum(item["annotation_component_counts"]["landmark_annotations"] for item in denpar["partitions"].values())
    split_audit = split_audit or {"status": "UNKNOWN", "manifests_found": []}
    tooth_status = "PARTIAL" if tooth_masks and denpar["partitions"].get("Training", {}).get("images", {}).get("files", 0) == 0 else "SUPPORTED" if tooth_masks else "BLOCKED"
    structural_status = "PARTIAL" if bone_lines and denpar["partitions"].get("Training", {}).get("images", {}).get("files", 0) == 0 else "SUPPORTED" if bone_lines else "BLOCKED"
    landmark_status = "PARTIAL" if landmarks and denpar["partitions"].get("Training", {}).get("images", {}).get("files", 0) == 0 else "SUPPORTED" if landmarks else "BLOCKED"
    return [
        {"objective": "Project-local images", "status": "SUPPORTED" if local["decoded"] == local["files"] else "PARTIAL", "evidence": local},
        {"objective": "Expert-validated periodontal disease classification labels", "status": "SUPPORTED" if local_labels else "BLOCKED", "evidence": {"expert_validated_count": local["expert_validated_count"], "disease_label_distribution": local["disease_label_distribution"]}},
        {"objective": "Expert-validated periodontal-region masks", "status": "BLOCKED", "evidence": "No explicit expert-reviewed periodontal lesion/region mask source verified."},
        {"objective": "Tooth masks/localization annotations", "status": tooth_status, "evidence": {"denpar_partition_images": partition_images, "tooth_mask_component_files": tooth_masks, "semantic_boundary": "tooth structure, not disease localization"}},
        {"objective": "Bone-line/structural annotations", "status": structural_status, "evidence": {"component_files": bone_lines, "semantic_boundary": "structural bone-line target, not periodontal lesion label"}},
        {"objective": "Landmark/CEJ/apex annotations", "status": landmark_status, "evidence": {"component_files": landmarks, "semantic_boundary": "anatomical landmarks, not disease label"}},
        {"objective": "BRAR bone-resorption classification labels and metadata", "status": "SUPPORTED" if brar["metadata_rows"] and brar["level_distribution"] else "UNKNOWN", "evidence": {"metadata_rows": brar["metadata_rows"], "level_distribution": brar["level_distribution"], "semantics": brar.get("semantics", "not verified")}},
        {"objective": "Verified periodontal clinical variables paired with images", "status": clinical["status"], "evidence": clinical},
        {"objective": "Patient/case-level split independence", "status": split_audit["status"], "evidence": split_audit},
        {"objective": "Valid longitudinal cases and time intervals", "status": longitudinal["status"], "evidence": longitudinal},
        {"objective": "Valid progression target/outcome", "status": "BLOCKED", "evidence": "No verified follow-up outcome/target was found."},
        {"objective": "Progression prediction may be trained and tested", "status": "BLOCKED", "evidence": "Training gate remains closed until longitudinal eligibility is established."},
    ]


def run_audit(root: Path, output: Path) -> dict[str, Any]:
    processed = root / "dataset" / "processed"
    if not processed.is_dir():
        processed = root / "dataset" / "cleaned"
    # The project-local processed directory also contains comparison overlays;
    # only its direct image files are the primary inventory.
    local_paths = direct_image_files(processed)
    local_summary = summarize_images(local_paths, root)
    local_annotations = local_annotation_audit(local_paths, root / "dataset" / "annotations", root)
    local = {**local_summary, **local_annotations, "path": safe_rel(processed, root) if processed.exists() else None}
    denpar = denpar_audit(root)
    brar = brar_audit(root)
    clinical = clinical_audit(brar, root)
    longitudinal = longitudinal_audit(root)
    split_audit = split_overlap_audit(root)
    matrix = readiness_matrix(local, denpar, brar, clinical, longitudinal, split_audit)
    validation_layers = dataset_validation_layers(local, denpar, clinical, split_audit)
    report = {
        "schema_version": "stage1-data-readiness-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository_relative": True,
        "model_training_performed": False,
        "sources": {"project_local": local, "denpar": denpar, "brar": brar},
        "clinical_variable_audit": clinical,
        "longitudinal_audit": longitudinal,
        "split_overlap_audit": split_audit,
        "validation_layers": validation_layers,
        "readiness_matrix": matrix,
        "gates": {
            "disease_classification": "BLOCKED" if not any(row["objective"].startswith("Expert-validated periodontal disease") and row["status"] == "SUPPORTED" for row in matrix) else "OPEN",
            "periodontal_lesion_segmentation": "BLOCKED",
            "clinical_fusion": "BLOCKED" if clinical["status"] != "SUPPORTED" else "OPEN",
            "progression_forecasting": "BLOCKED",
            "structural_localization": "PARTIAL" if any(row["objective"] == "Tooth masks/localization annotations" and row["status"] in {"SUPPORTED", "PARTIAL"} for row in matrix) else "BLOCKED",
            "clinical_reference_standard": "BLOCKED" if clinical["status"] != "SUPPORTED" else "OPEN",
        },
        "warnings": [
            "Structural DenPAR labels are not promoted to periodontal disease labels.",
            "BRAR labels and metadata are reported separately from localized periodontal targets.",
            "Unknown grouping is not treated as patient-level split safety.",
            "No progression claim is made without verified longitudinal evidence.",
            "CAL and probing depth are not required for structural dataset validation, but their absence blocks clinical diagnosis/staging validation.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")
    inventory = {"project_local": local, "denpar": denpar, "brar": brar, "clinical_variable_audit": clinical, "validation_layers": validation_layers}
    (output / "dataset_inventory.json").write_text(json.dumps(inventory, indent=2, ensure_ascii=True), encoding="utf-8")
    (output / "readiness_manifest.json").write_text(json.dumps({"privacy_safe": True, "records": matrix}, indent=2, ensure_ascii=True), encoding="utf-8")
    lines = ["# Stage 1 — Data readiness and provenance gate", "", "This report is generated from repository evidence. No model training was performed.", "", "Command: `python backend/data_readiness_audit.py`", "", "## Readiness matrix", "", "| Objective | Status | Evidence summary |", "|---|---|---|"]
    for item in matrix:
        evidence = item["evidence"] if isinstance(item["evidence"], str) else "See report.json"
        lines.append(f"| {item['objective']} | **{item['status']}** | {evidence} |")
    lines.extend(["", "## Gates", ""])
    for name, gate in report["gates"].items():
        lines.append(f"- **{name}:** {gate}")
    lines.extend(["", "## Validation layers", "", "| Layer | Status | Boundary |", "|---|---|---|"])
    for layer in validation_layers:
        evidence = layer["evidence"] if isinstance(layer["evidence"], str) else "See report.json"
        lines.append(f"| {layer['layer']} | **{layer['status']}** | {evidence} |")
    lines.extend(["", "## Safety boundaries", "", "- Counts are dataset-specific and are not combined across label semantics.", "- Structural masks, bone lines, and landmarks are not disease labels.", "- CAL and probing depth are not inferred from radiographs or substituted with radiographic bone loss.", "- BRAR is patient-level panoramic bone-resorption grading, not localized periodontal classification.", "- Progression forecasting is blocked until matched longitudinal cases, sites, intervals, and targets are verified."])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.root / "reports" / "data_readiness_gate"
    print(json.dumps(run_audit(args.root.resolve(), output.resolve()), indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
