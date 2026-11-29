"""Prepare a versioned low-grade review queue without modifying source labels."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

from .two_stage import MGIRegionCropDataset, MGI_NAMES


def run(args) -> dict:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(args.seed)
    rows = []
    counts = {}
    for split in ("Training", "Validation"):
        dataset = MGIRegionCropDataset(args.dataset, split)
        split_counts = dataset.class_counts().tolist()
        counts[split] = {MGI_NAMES[index]: count for index, count in enumerate(split_counts)}
        for grade in (0, 1):
            candidates = [record for record in dataset.records if record.grade == grade]
            rng.shuffle(candidates)
            for record in candidates[:args.per_class_per_split]:
                cx, cy, width, height = record.normalized_box
                opaque = f"{split}|{record.source_id}|{record.region_index}|{args.seed}"
                rows.append({
                    "review_case_id": hashlib.sha256(opaque.encode()).hexdigest()[:16],
                    "split": split,
                    "source_id": record.source_id,
                    "region_index": record.region_index,
                    "current_label": MGI_NAMES[grade],
                    "source_class": record.source_class,
                    "center_x": cx, "center_y": cy, "width": width, "height": height,
                    "image_path": str(record.image_path.resolve()),
                    "review_status": "pending",
                    "review_questions": "box_correct|grade_correct|MGI0_vs_MGI1_boundary_clear|image_quality_adequate",
                })
    fields = list(rows[0])
    with (output / "low_grade_review_queue.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    report = {
        "task": "MGI0_MGI1_annotation_review_preparation",
        "source_labels_modified": False,
        "seed": args.seed,
        "queue_size": len(rows),
        "per_class_per_split_requested": args.per_class_per_split,
        "region_counts": counts,
        "purpose": "Expert adjudication of low-grade box placement and MGI0/MGI1 definitions before label correction or expansion.",
        "expansion_status": "not_started; requires new expert-annotated images or adjudicated corrections",
    }
    (output / "preparation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def parser():
    root = Path(__file__).resolve().parents[3]
    value = argparse.ArgumentParser()
    value.add_argument("--dataset", type=Path, default=root / "datasets/prepared/project_dataset/gingivitis_clean_v1/cleaned/Dataset")
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--seed", type=int, default=42)
    value.add_argument("--per-class-per-split", type=int, default=25)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
