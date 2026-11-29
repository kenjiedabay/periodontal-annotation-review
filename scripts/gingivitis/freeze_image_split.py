"""Freeze and verify the clean gingivitis image-level split without altering data."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


SPLITS = ("Training", "Validation", "Test")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def label_counts(path: Path) -> list[int]:
    counts = [0] * 5
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        class_id = int(line.split()[0])
        if class_id >= 2:
            counts[class_id - 2] += 1
    return counts


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=root / "datasets/prepared/project_dataset/gingivitis_clean_v1/cleaned/Dataset")
    parser.add_argument("--clean-manifests", type=Path, default=root / "datasets/prepared/project_dataset/gingivitis_clean_v1/cleaned/manifests")
    parser.add_argument("--decisions", type=Path, default=root / "configs/gingivitis_near_duplicate_decisions_v2.json")
    parser.add_argument("--output", type=Path, default=root / "artifacts/gingivitis-image-level-split-v2")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Refusing to overwrite frozen output: {output}")
    output.mkdir(parents=True, exist_ok=True)

    source_records = json.loads((args.clean_manifests / "records.json").read_text(encoding="utf-8"))
    source_by_id = {row["record_id"]: row for row in source_records}
    rows: list[dict] = []
    image_hash_groups: dict[str, list[str]] = defaultdict(list)
    pixel_hash_groups: dict[str, list[str]] = defaultdict(list)
    distribution = {}
    for split in SPLITS:
        split_counts = Counter()
        images = sorted((args.dataset / split / "Images").glob("*.jpg"))
        for image_path in images:
            record_id = f"{split}:{image_path.stem}"
            source = source_by_id[record_id]
            if source["status"] != "included":
                raise RuntimeError(f"Non-included record materialized in clean dataset: {record_id}")
            label_path = args.dataset / split / "Labels" / f"{image_path.stem}.txt"
            counts = label_counts(label_path)
            split_counts.update({f"MGI{index}": value for index, value in enumerate(counts)})
            image_digest = sha256(image_path)
            pixel_digest = source["image"]["pixel_sha256"]
            image_hash_groups[image_digest].append(record_id)
            pixel_hash_groups[pixel_digest].append(record_id)
            rows.append({
                "record_id": record_id,
                "image_id": image_path.stem,
                "original_split": split,
                "frozen_split": split,
                "group_id": f"singleton:{record_id}",
                "grouping_basis": "no_retained_duplicate_relation",
                "image_sha256": image_digest,
                "pixel_sha256": pixel_digest,
                "label_sha256": sha256(label_path),
                **{f"MGI{index}_regions": value for index, value in enumerate(counts)},
            })
        distribution[split] = {"images": len(images), **dict(split_counts)}

    exact_file_duplicates = [members for members in image_hash_groups.values() if len(members) > 1]
    exact_pixel_duplicates = [members for members in pixel_hash_groups.values() if len(members) > 1]
    cross_file = [members for members in exact_file_duplicates if len({item.split(":", 1)[0] for item in members}) > 1]
    cross_pixel = [members for members in exact_pixel_duplicates if len({item.split(":", 1)[0] for item in members}) > 1]

    candidates = json.loads((args.clean_manifests / "near_duplicate_candidates.json").read_text(encoding="utf-8"))
    decision_payload = json.loads(args.decisions.read_text(encoding="utf-8"))
    decisions = {(row["left"], row["right"]): row for row in decision_payload["decisions"]}
    retained_ids = {row["record_id"] for row in rows}
    candidate_audit = []
    unresolved = []
    for candidate in candidates:
        key = (candidate["left"], candidate["right"])
        decision = decisions.get(key)
        active = candidate["left"] in retained_ids and candidate["right"] in retained_ids
        if decision is None or (active and decision["decision"] not in {"false_positive_not_duplicate", "confirmed_group"}):
            unresolved.append(key)
        candidate_audit.append({**candidate, "active_in_clean_v1": active, **(decision or {"decision": "unresolved"})})
    if cross_file or cross_pixel or unresolved:
        raise RuntimeError(f"Leakage gate failed: cross_file={cross_file}, cross_pixel={cross_pixel}, unresolved={unresolved}")

    manifest_path = output / "split_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (output / "near_duplicate_review.json").write_text(json.dumps(candidate_audit, indent=2), encoding="utf-8")
    report = {
        "schema_version": "gingivitis-image-level-split-v2",
        "status": "passed",
        "split_strategy": "frozen source image-level partitions with exact/pixel duplicate and reviewed near-duplicate controls",
        "patient_independent": False,
        "patient_id_status": "unavailable",
        "source_modified": False,
        "records": len(rows),
        "distribution": distribution,
        "retained_exact_file_duplicate_groups": len(exact_file_duplicates),
        "retained_exact_pixel_duplicate_groups": len(exact_pixel_duplicates),
        "cross_split_exact_file_duplicate_groups": len(cross_file),
        "cross_split_exact_pixel_duplicate_groups": len(cross_pixel),
        "near_duplicate_candidates_reviewed": len(candidate_audit),
        "active_near_duplicate_candidates": sum(row["active_in_clean_v1"] for row in candidate_audit),
        "active_confirmed_near_duplicates": sum(row["active_in_clean_v1"] and row["decision"] == "confirmed_group" for row in candidate_audit),
        "unresolved_candidates": len(unresolved),
        "limitations": [
            "Patient identifiers are unavailable, so patient-level independence cannot be established.",
            "Future results must be described as image-level, duplicate-controlled evaluation.",
            "The frozen Test split must not be used for model selection or threshold calibration.",
        ],
    }
    report_path = output / "leakage_audit.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "README.md").write_text(
        "# Gingivitis image-level split v2\n\n"
        "This immutable manifest freezes the clean-v1 partitions after exact-pixel and reviewed near-duplicate leakage checks. "
        "Patient IDs are unavailable; therefore this is an image-level, duplicate-controlled split and must not be described as patient-independent. "
        "The source dataset was not changed or rematerialized.\n",
        encoding="utf-8",
    )
    protected = [manifest_path, output / "near_duplicate_review.json", report_path, output / "README.md"]
    (output / "checksums.sha256").write_text("".join(f"{sha256(path)}  {path.name}\n" for path in protected), encoding="ascii")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
