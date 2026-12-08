"""Import the prepared public Perio-KPT holdout images into a study.

The operator must supply the study ID created by the researcher workflow. The
source images are read-only; the API stores normalized PNG copies and hashes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "artifacts/model-expert-evaluation-candidate-v1/manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("study_id")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--operator", default="researcher-01")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    headers = {"Authorization": "Local " + args.operator}
    existing = requests.get(
        f"{args.base_url}/api/expert-validation/studies/{args.study_id}/cases",
        headers=headers,
        timeout=60,
    )
    existing.raise_for_status()
    existing_codes = {row.get("manifest", {}).get("source_image_code") for row in existing.json()}
    imported = []
    for row in manifest["images"]:
        if row["case_id"] in existing_codes:
            print(f"Already imported {row['case_id']}; skipping")
            continue
        image_path = ROOT / row["source_path"]
        metadata = {
            "original_partition": "Perio-KPT protected holdout",
            "known_exposure_history": "Public dataset; candidate protected holdout. Model-development exposure audit recorded separately.",
            "selection_criteria": "All images in the frozen Perio-KPT holdout manifest.",
            "dataset_code": "perio_kpt",
            "source_image_code": row["case_id"],
            "split": "holdout",
            "patient_group": None,
            "privacy_checked": True,
            "never_used_for_development": False,
            "provenance_reference": "PUBLIC-DATASET-EXPERT-REVIEW-V1",
            "eligibility": "eligible",
            "exclusion_reason": "",
        }
        with image_path.open("rb") as stream:
            response = requests.post(
                f"{args.base_url}/api/expert-validation/studies/{args.study_id}/cases",
                headers=headers,
                files={"image": (image_path.name, stream, "image/png")},
                data={"metadata": json.dumps(metadata)},
                timeout=120,
            )
        if response.status_code not in (200, 201):
            raise SystemExit(f"Import failed for {row['case_id']}: {response.status_code} {response.text}")
        imported.append(response.json()["case_id"])
        print(f"Imported {row['case_id']} -> {imported[-1]}")
    print(f"Imported {len(imported)} images into {args.study_id}")


if __name__ == "__main__":
    main()
