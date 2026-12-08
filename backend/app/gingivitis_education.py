"""Generic expert-approved gingivitis education examples.

These are dataset examples for communication only.  They are never generated
from, matched to, or interpreted as a forecast for an uploaded photograph.
"""
from __future__ import annotations

import base64
import csv
from pathlib import Path

from fastapi import APIRouter, HTTPException


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "datasets" / "sources" / "gingivitis_longitudinal_synthetic"
PAIRS = SOURCE / "pairs.csv"
# Fixed, provenance-visible examples: a mild real baseline and a separate
# expert-reviewed synthetic severe follow-up.  They are not a patient pair.
LOWER_REFERENCE_PAIR_ID = "0"
WORSENING_PAIR_ID = "1"

router = APIRouter(prefix="/analysis", tags=["gingivitis-education"])


def _data_url(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@router.get("/gingivitis-education-scenarios")
def gingivitis_education_scenarios() -> dict:
    if not PAIRS.is_file():
        raise HTTPException(503, "Gingivitis education source is unavailable")
    with PAIRS.open("r", encoding="utf-8", newline="") as handle:
        rows = {row["pair_id"]: row for row in csv.DictReader(handle)}
    lower, worsening = rows.get(LOWER_REFERENCE_PAIR_ID), rows.get(WORSENING_PAIR_ID)
    if lower is None or worsening is None:
        raise HTTPException(503, "Configured gingivitis education examples are unavailable")
    try:
        return {
            "status": "available",
            "scope": "Generic synthetic-dataset education examples; not an uploaded-image prediction.",
            "lower_inflammation_reference": {
                "image_data_url": _data_url(SOURCE / lower["baseline_file"]),
                "pair_id": lower["pair_id"], "baseline_id": lower["baseline_id"],
                "source": "real baseline from the expert-approved synthetic-pair source",
                "headline": "Illustrative lower-inflammation reference",
                "text": "With appropriate dental care and effective plaque control, visible gum inflammation may reduce and gums may return toward a healthier appearance.",
            },
            "worsening_illustration": {
                "image_data_url": _data_url(SOURCE / worsening["followup_file"]),
                "pair_id": worsening["pair_id"], "baseline_id": worsening["baseline_id"],
                "source": "expert-approved synthetic gum-only worsening edit",
                "headline": "Illustrative worsening-inflammation appearance",
                "text": "If inflammation persists and progression occurs, more serious periodontal disease can involve loss of gum attachment and supporting bone. Advanced disease can lead to loose teeth.",
            },
            "disclaimer": "These are separate generic education examples. They are not before-and-after images, a diagnosis, a timeline, a treatment prediction, or a forecast for the uploaded photograph.",
        }
    except FileNotFoundError as exc:
        raise HTTPException(503, f"Configured gingivitis education image is unavailable: {exc.name}") from exc
