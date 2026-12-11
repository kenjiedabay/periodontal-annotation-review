"""Inference-only adapter for the supplied, frozen tooth-crop LocalizedUNetV2.

It is a separate measurement model, not a replacement for the deployed Perio-KPT
models. A user must select a tooth crop. All output coordinates remain pixels.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from itertools import combinations
from pathlib import Path
from threading import Lock

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image
from skimage.feature import peak_local_max

from app.rbl_scenarios.api import Landmarks, projected_measurement

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models/localized_unet_v2"
CHECKPOINT = MODEL_DIR / "best_localized_unet.pth"
CHECKPOINT_SHA256 = "25ee9c31b5c8934e2cfdaadb4fddfad60f783ebdff2eb5e636c8effcb4859345"
CONFIG_SHA256 = "a3b1b0450eb7c15ac4f3b60f150668ed12af4efd576fc6d873c19b42557fa845"
FROZEN_CONFIG = Path(__file__).with_name("localized_rbl_config.json")
router = APIRouter(prefix="/analysis/localized-rbl", tags=["localized RBL measurement"])


def available():
    return CHECKPOINT.is_file() and FROZEN_CONFIG.is_file()


def peaks(heatmap, settings, content):
    """Use the exact peak extractor used by the supplied Kaggle notebook."""
    distance = settings["min_distance"]
    locations = peak_local_max(heatmap, min_distance=distance,
                               threshold_abs=settings["threshold"], exclude_border=False)
    result = [{"point": np.array([x, y], dtype=float), "confidence": float(heatmap[y, x])}
              for y, x in locations if content[y, x]]
    # A tooth crop with this many peaks has unresolved instance association.
    if len(result) > 16:
        raise ValueError("Too many landmark candidates; select a single tooth crop")
    return result


def associate(landmarks, config):
    candidates = []
    for ci, c in enumerate(landmarks["CEJ"]):
        for ai, a in enumerate(landmarks["Apex"]):
            root = a["point"] - c["point"]
            length = np.linalg.norm(root)
            if length < 20:
                continue
            direction = root / length
            for bi, b in enumerate(landmarks["Crest"]):
                offset = b["point"] - c["point"]
                axial = np.dot(offset, direction)
                lateral_ratio = np.linalg.norm(offset - axial * direction) / length
                if not 0 <= 100 * axial / length <= 95 or lateral_ratio > config["lateral_limit"]:
                    continue
                confidence = (c["confidence"] * a["confidence"] * b["confidence"]) ** (1 / 3)
                quality = (config["confidence_weight"] * confidence + (1 - config["confidence_weight"])
                           * (1 - lateral_ratio / config["lateral_limit"]))
                candidates.append({"cej_id": ci, "apex_id": ai, "crest_id": bi,
                                   "cej": c["point"], "apex": a["point"], "crest": b["point"],
                                   "confidence": float(confidence), "quality": float(quality)})
    if not candidates:
        return []
    best = [max(candidates, key=lambda item: item["quality"])]
    score = best[0]["quality"] + config["surface_reward"]
    for first, second in combinations(candidates, 2):
        if first["cej_id"] == second["cej_id"] or first["crest_id"] == second["crest_id"]:
            continue
        combined = first["quality"] + second["quality"] + 2 * config["surface_reward"]
        if combined > score:
            best, score = [first, second], combined
    return best


class LocalizedRblService:
    def __init__(self):
        self.model = None
        self.lock = Lock()

    def load(self):
        if self.model is not None:
            return
        import torch
        from app.localized_rbl_model import LocalizedUNet
        config_path = FROZEN_CONFIG
        if not available():
            raise RuntimeError("Localized RBL checkpoint is unavailable")
        if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
            raise RuntimeError("Localized RBL checkpoint identity does not match the supplied backup")
        if hashlib.sha256(config_path.read_bytes()).hexdigest() != CONFIG_SHA256:
            raise RuntimeError("Localized RBL frozen configuration identity changed")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        if (saved.get("epoch") != config["best_epoch"] or saved.get("image_size") != 256
                or saved.get("channels") != ["CEJ", "Apex", "Bone Crest"]):
            raise RuntimeError("Unsupported localized RBL checkpoint metadata")
        model = LocalizedUNet()
        model.load_state_dict(saved["model_state_dict"], strict=True)
        # Local deployment is inference-only and does not require a GPU.
        self.device = torch.device("cpu")
        self.config = config
        self.model = model.to(self.device).eval()

    def predict(self, image, crop_box):
        import torch
        if len(crop_box) != 4 or not all(type(v) in (float, int) and math.isfinite(v) for v in crop_box):
            raise ValueError("Crop requires four finite original-pixel coordinates")
        x1, y1, x2, y2 = crop_box
        if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
            raise ValueError("Tooth crop lies outside the image")
        box = [math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)]
        if min(box[2] - box[0], box[3] - box[1]) < 20:
            raise ValueError("Select a tooth crop at least 20 pixels wide and high")
        with self.lock:
            self.load()
            crop = image.convert("L").crop(box)
            scale = min(256 / crop.width, 256 / crop.height)
            width, height = max(1, round(crop.width * scale)), max(1, round(crop.height * scale))
            px, py = (256 - width) // 2, (256 - height) // 2
            canvas = Image.new("L", (256, 256), 0)
            canvas.paste(crop.resize((width, height), Image.Resampling.BILINEAR), (px, py))
            tensor = torch.from_numpy(np.asarray(canvas, dtype=np.float32).copy() / 255).unsqueeze(0).unsqueeze(0)
            with torch.inference_mode():
                heatmaps = self.model(tensor.to(self.device)).sigmoid()[0].cpu().numpy()
            content = np.zeros((256, 256), dtype=bool)
            content[py:py + height, px:px + width] = True
            landmarks = {name: peaks(heatmaps[i], self.config["landmarks"][name], content)
                         for i, name in enumerate(("CEJ", "Apex", "Crest"))}
            matches = associate(landmarks, self.config["association"])
            absent = [name.lower() for name, points in landmarks.items() if not points]
            surfaces = []
            for match in matches:
                original = {name: [(match[name][0] - px) * crop.width / width + box[0],
                                   (match[name][1] - py) * crop.height / height + box[1]]
                            for name in ("cej", "apex", "crest")}
                try:
                    measured = projected_measurement(Landmarks(**original))
                except ValueError:
                    continue
                if measured["rbl_percent"] > 95:
                    continue
                surfaces.append({"surface_id": f"surface-{len(surfaces) + 1}", "landmarks": original,
                                 **measured, "confidence": match["confidence"], "review_status": "unreviewed"})
            return {"status": "measured" if surfaces else "not_assessable", "surfaces": surfaces,
                    "reason": None if surfaces else ("missing_" + "_and_".join(absent) + "_landmarks" if absent else "no_valid_anatomical_association"),
                    "diagnostics": {"channel_maxima": {name: float(heatmaps[i].max()) for i, name in enumerate(("CEJ", "Apex", "Crest"))},
                                    "thresholds": self.config["landmarks"], "decoder": "skimage_peak_local_max_notebook_v1"},
                    "landmark_counts": {k: len(v) for k, v in landmarks.items()}, "crop_box": box,
                    "coordinate_space": "original_image_pixels", "model_version": "LocalizedUNetV2_epoch15",
                    "checkpoint_sha256": CHECKPOINT_SHA256, "root_length_unit": "pixels",
                    "clinical_validation": False,
                    "disclaimer": "Experimental tooth-crop measurement. Review CEJ/crest/apex association before simulation. Pixels are not millimeters."}

    def predict_detected(self, image_id, image, detection):
        """Automatically prepare the original notebook's 25% x / 10% y crops."""
        response = {"image_id": image_id, "model_status": "unavailable", "device": "cpu",
                    "model_version": "LocalizedUNetV2_epoch15", "detected_tooth_count": len(detection.get("instances", [])),
                    "processed_crop_count": 0, "measured_tooth_count": 0, "valid_surface_count": 0,
                    "teeth": [], "crop_padding": {"horizontal_fraction": .25, "vertical_fraction": .10},
                    "method_review_status": "Dentist-reviewed synthetic approach, as reported by the research team",
                    "clinical_validation": False, "individual_measurements_expert_verified": False,
                    "tooth_protection_mask_urls": detection.get("tooth_protection_mask_urls") or
                        [item["mask_url"] for item in detection.get("instances", []) if item.get("mask_url")],
                    "tooth_protection_source": "Predicted Mask R-CNN tooth silhouettes; not expert-verified anatomy"}
        if detection.get("model_status") != "available":
            response["model_error"] = "Tooth detector unavailable; manual crop fallback remains available"
            return response
        if not available():
            response["model_error"] = "LocalizedUNetV2 checkpoint unavailable"
            return response
        try:
            with self.lock:
                self.load()
        except (OSError, ValueError, RuntimeError) as error:
            response["model_error"] = str(error)
            return response
        response["model_status"] = "available"
        for index, instance in enumerate(detection.get("instances", [])):
            tooth = {"tooth_id": str(instance.get("instance_id", index + 1)), "bbox": instance["bbox"],
                     "detector_confidence": instance.get("confidence", instance.get("detector_confidence")),
                     "status": "not_assessable", "surfaces": []}
            try:
                x1, y1, x2, y2 = instance["bbox"]
                padx, pady = (x2 - x1) * .25, (y2 - y1) * .10
                box = [max(0, math.floor(x1 - padx)), max(0, math.floor(y1 - pady)),
                       min(image.width, math.ceil(x2 + padx)), min(image.height, math.ceil(y2 + pady))]
                result = self.predict(image, box)
                response["processed_crop_count"] += 1
                tooth.update(result)
                for surface in tooth["surfaces"]:
                    surface["review_status"] = "automatic_gates_passed"
                    surface["landmark_reliability"] = "acceptable"
                    surface["association_status"] = "Kaggle V2 geometric association; not an expert-confirmed anatomical identity"
                if tooth["surfaces"]:
                    response["measured_tooth_count"] += 1
                    response["valid_surface_count"] += len(tooth["surfaces"])
            except (ValueError, OSError, RuntimeError) as error:
                tooth["reason"] = str(error)
            response["teeth"].append(tooth)
        response["rejected_tooth_count"] = len(response["teeth"]) - response["measured_tooth_count"]
        return response


service = LocalizedRblService()


@router.get("/status")
def model_status():
    return {"available": available(), "model_version": "LocalizedUNetV2_epoch15",
            "requires": "tooth crop from automatic detection or manual fallback", "checkpoint_sha256": CHECKPOINT_SHA256,
            "inference_device": "cpu", "training_enabled": False}


@router.post("/measure")
def measure(image_id: str, crop_box: str = Form(...), file: UploadFile = File(...)):
    # Keep the existing blind-first access gate; no uploaded image is persisted here.
    from app.review_foundation import assert_ai_access
    data = file.file.read(30 * 1024 * 1024 + 1)
    if len(data) > 30 * 1024 * 1024:
        raise HTTPException(413, "Image exceeds 30 MB")
    assert_ai_access(image_id, data)
    try:
        box = json.loads(crop_box)
        if not isinstance(box, list):
            raise ValueError("Crop must be a list")
        image = Image.open(io.BytesIO(data))
        if image.width * image.height > 40_000_000:
            raise ValueError("Image exceeds 40 million pixels")
        result = service.predict(image, box)
    except (ValueError, OSError, TypeError, Image.DecompressionBombError) as error:
        raise HTTPException(422, str(error)) from error
    except RuntimeError as error:
        raise HTTPException(503, "Localized RBL model could not load") from error
    return {"image_id": image_id, **result}
