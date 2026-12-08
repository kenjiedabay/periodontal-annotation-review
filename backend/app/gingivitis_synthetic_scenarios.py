"""Synthetic education-only gingivitis appearance scenario endpoint."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image
import torch

from app.gingivitis_synthetic_model import ScenarioGenerator


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "artifacts" / "gingivitis-synthetic-scenario-generator-v1"
CHECKPOINT = ARTIFACT / "best.pt"
METADATA = ARTIFACT / "metadata.json"
router = APIRouter(prefix="/analysis", tags=["gingivitis-synthetic-scenarios"])


def _load_metadata() -> dict:
    if not CHECKPOINT.is_file() or not METADATA.is_file():
        raise HTTPException(503, "Synthetic gingivitis scenario generator is not trained yet")
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    if metadata.get("status") != "SYNTHETIC_EDUCATION_ONLY":
        raise HTTPException(503, "Synthetic scenario generator provenance is invalid")
    return metadata


@router.post("/gingivitis-synthetic-scenario")
async def gingivitis_synthetic_scenario(
    file: UploadFile = File(...),
    scenario: str = Form(...),
) -> dict:
    if scenario not in {"lower_inflammation_reference", "worsening_inflammation"}:
        raise HTTPException(422, "scenario must be lower_inflammation_reference or worsening_inflammation")
    metadata = _load_metadata()
    try:
        raw = await file.read()
        original = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(422, "Invalid image") from exc
    width, height = metadata["image_size"]
    source = np.asarray(original.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32).transpose(2, 0, 1) / 255.0
    condition = np.full((1, height, width), 1.0 if scenario == "worsening_inflammation" else 0.0, dtype=np.float32)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = ScenarioGenerator(); model.load_state_dict(checkpoint["state_dict"]); model.eval()
    with torch.no_grad():
        output = model(torch.from_numpy(np.concatenate([source, condition])[None]))[0].numpy().transpose(1, 2, 0)
    generated = Image.fromarray(np.uint8(np.clip(output, 0, 1) * 255)).resize(original.size, Image.Resampling.BILINEAR)
    buffer = io.BytesIO(); generated.save(buffer, format="PNG")
    return {
        "status": "SYNTHETIC_EDUCATION_ONLY",
        "scenario": scenario,
        "image_data_url": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"),
        "disclaimer": "Synthetic educational illustration only. It is not a diagnosis, patient-specific prognosis, treatment-outcome prediction, or clinical evidence. Generated images require clinician review.",
        "source_provenance": metadata["source"],
    }
