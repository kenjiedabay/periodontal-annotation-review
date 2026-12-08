"""Import the frozen MGI Test assignments into a gingivitis expert study."""
from __future__ import annotations
import argparse, io, json
from pathlib import Path
import requests
from app import local_expert_quiz
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("study_id")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--operator", default="researcher-01")
    args = parser.parse_args()
    headers = {"Authorization": "Local " + args.operator}
    existing = requests.get(f"{args.base_url}/api/expert-validation/studies/{args.study_id}/cases", headers=headers, timeout=60)
    existing.raise_for_status()
    existing_codes = {row.get("manifest", {}).get("source_image_code") for row in existing.json()}
    imported = 0
    for item in [row for row in local_expert_quiz.assignments() if row["dataset_code"] == "gingivitis_mgi"]:
        if item["source_image_code"] in existing_codes:
            continue
        path = ROOT / item["source_path"]
        metadata = {"original_partition": "Gingivitis MGI frozen Test", "known_exposure_history": "Public dataset; frozen MGI Test assignment.", "selection_criteria": item["selection_criteria"], "dataset_code": "gingivitis_mgi", "source_image_code": item["source_image_code"], "split": "holdout", "patient_group": None, "privacy_checked": True, "never_used_for_development": False, "provenance_reference": "PUBLIC-DATASET-GINGIVITIS-EXPERT-REVIEW-V1", "eligibility": "eligible", "exclusion_reason": ""}
        image = Image.open(path).convert("RGB")
        if image.width * image.height > 25_000_000:
            scale = (24_900_000 / (image.width * image.height)) ** 0.5
            image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=95)
        buffer.seek(0)
        with buffer as stream:
            response = requests.post(f"{args.base_url}/api/expert-validation/studies/{args.study_id}/cases", headers=headers, files={"image": (path.name, stream, "image/jpeg")}, data={"metadata": json.dumps(metadata)}, timeout=120)
        if response.status_code not in (200, 201):
            raise RuntimeError(f"Import failed for {item['source_image_code']}: {response.status_code} {response.text}")
        imported += 1
        print(f"Imported {item['source_image_code']}")
    print(f"Imported {imported} gingivitis images into {args.study_id}")

if __name__ == "__main__":
    main()
