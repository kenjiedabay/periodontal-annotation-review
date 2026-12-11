"""Prepare a provenance manifest for candidate model expert-review images.

This is intentionally non-destructive: source images are not copied, renamed,
or modified. The manifest is a candidate import list until an operator verifies
de-identification, external exposure, and patient independence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "datasets/sources/perio-kpt/extracted/Periodontal_Keypoint_Dataset/1_Experiment/holdout_test_standard_box/images"
DEFAULT_OUTPUT = ROOT / "artifacts/model-expert-evaluation-candidate-v1/manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    images = sorted(args.source.glob("*.png"))
    if not images:
        raise SystemExit(f"No PNG images found: {args.source}")
    rows = []
    for image in images:
        with Image.open(image) as opened:
            width, height = opened.size
            mode = opened.mode
        rows.append({
            "case_id": image.stem,
            "source_path": image.relative_to(ROOT).as_posix(),
            "source_split": "holdout",
            "sha256": sha256(image),
            "width": width,
            "height": height,
            "mode": mode,
            "operator_status": "PENDING_PRIVACY_AND_PROVENANCE_AUDIT",
            "patient_independence": "UNVERIFIED",
        })
    manifest = {
        "manifest_version": "model-expert-evaluation-candidate-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "candidate expert reference review; not yet an independent final study",
        "source_partition": "Perio-KPT protected holdout",
        "source_preserved": True,
        "image_count": len(rows),
        "ready_for_independent_final_import": False,
        "blocking_gates": [
            "Operator must inspect each image for burned-in identifiers and metadata.",
            "Operator must verify no external/model-development exposure.",
            "Patient independence is UNVERIFIED because provider patient IDs are unavailable.",
            "Image24 has a quarantined malformed source label object; its image is retained for expert review only.",
        ],
        "images": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(rows)} candidate images in {args.output}")


if __name__ == "__main__":
    main()
