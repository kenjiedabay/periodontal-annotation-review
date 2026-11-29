r"""Diagnose detector and grader output for one intraoral photograph.

Run from the backend directory, for example:
  .venv\Scripts\python.exe -m app.gingivitis_detection.diagnose_photo --image path\to\photo.jpg --model-dir ..\artifacts\gingivitis-detection\two-stage-v5-pilot-20261013-02 --out ..\artifacts\diagnostics\photo-overlay.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from .two_stage import OrdinalMGIClassifier, create_region_detector


def load_training_style(path: Path) -> Image.Image:
    """Match GingivitisDetectionDataset decoding and max-side handling."""
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    if max(image.size) > 1024:
        image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    return image


def load_serving_style(path: Path) -> Image.Image:
    """Match the service's cv2 BGR decode followed by RGB conversion."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not decode image: {path}")
    image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if max(image.size) > 1024:
        image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    return image


def to_tensor(image: Image.Image) -> torch.Tensor:
    return pil_to_tensor(image).float().div_(255.0)


def crop(image: torch.Tensor, box: torch.Tensor, size: int = 160, padding: float = 0.10) -> torch.Tensor:
    _, height, width = image.shape
    x1, y1, x2, y2 = (float(value) for value in box)
    pad_x, pad_y = (x2 - x1) * padding, (y2 - y1) * padding
    left, top = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
    right, bottom = min(width, int(np.ceil(x2 + pad_x))), min(height, int(np.ceil(y2 + pad_y)))
    if right <= left or bottom <= top:
        raise ValueError(f"Invalid crop from box {box.tolist()}")
    return functional.interpolate(image[:, top:bottom, left:right].unsqueeze(0), (size, size), mode="bilinear", align_corners=False)[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--min-score", type=float, default=0.3)
    parser.add_argument("--out", type=Path, default=Path("diag.png"))
    args = parser.parse_args()
    if not args.image.is_file():
        raise FileNotFoundError(args.image)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    training_image = load_training_style(args.image)
    serving_image = load_serving_style(args.image)
    print("\n[1] PARITY training-style vs serving-style preprocessing")
    if training_image.size != serving_image.size:
        print(f"  SIZE DIFFERS {training_image.size} vs {serving_image.size}")
    else:
        difference = (to_tensor(training_image) - to_tensor(serving_image)).abs().max().item()
        print(f"  max abs pixel difference: {difference:.4f}  (should be ~0)")

    detector_payload = torch.load(args.model_dir / "detector_best.pt", map_location="cpu", weights_only=False)
    classifier_payload = torch.load(args.model_dir / "classifier_best.pt", map_location="cpu", weights_only=False)
    detector = create_region_detector(False, 512, 768)
    detector.load_state_dict(detector_payload["model_state"])
    detector.to(device).eval()
    classifier = OrdinalMGIClassifier(False, "resnet18")
    classifier.load_state_dict(classifier_payload["model_state"])
    classifier.to(device).eval()

    print(f"\n[2] DETECTOR epoch {detector_payload.get('epoch')}, serving threshold {detector_payload.get('threshold')}")
    print("  threshold  precision  recall   f1")
    for row in detector_payload.get("threshold_sweep", []):
        metrics = row.get("per_class", {}).get("1")
        if metrics:
            print(f"  {row['threshold']:.2f}       {metrics['precision']:.3f}      {metrics['recall']:.3f}    {metrics['f1']:.3f}")
    print("  (recall matters for screening; the saved serving threshold was selected for F1)")

    image_tensor = to_tensor(training_image).to(device)
    with torch.no_grad():
        output = detector([image_tensor])[0]
    boxes, scores = output["boxes"].cpu(), output["scores"].cpu()
    raw_indices = [index for index, score in enumerate(scores) if score >= 0.05][:25]
    serving_threshold = float(detector_payload.get("threshold", 0.7))
    print(f"\n[3] RAW DETECTIONS (top {len(raw_indices)} of {len(scores)} with score >= 0.05)")
    for index in raw_indices:
        x1, y1, x2, y2 = (int(value) for value in boxes[index])
        served = "<= served" if scores[index] >= serving_threshold else "below served threshold"
        print(f"  #{index + 1:<2} score {scores[index]:.2f}  box ({x1},{y1})-({x2},{y2})  {served}")

    retained = [index for index, score in enumerate(scores) if score >= args.min_score]
    print(f"\n[4] GRADER on {len(retained)} boxes with score >= {args.min_score} (MGI0..MGI4 probabilities; P(>=k) ordinal head)")
    for index in retained:
        with torch.no_grad():
            values = classifier(crop(image_tensor, boxes[index].to(device)).unsqueeze(0))
        probabilities = values["category_logits"].softmax(1)[0].cpu().numpy()
        cumulative = values["ordinal_logits"].sigmoid()[0].cpu().numpy()
        fused = int(classifier.decode(values)[0])
        print(f"  #{index + 1:<2} fused MGI{fused}  probs {np.round(probabilities, 2).tolist()}  P(>=1..4) {np.round(cumulative, 2).tolist()}")

    canvas = cv2.cvtColor(np.asarray(training_image), cv2.COLOR_RGB2BGR)
    for index, score in enumerate(scores):
        if score < 0.15:
            continue
        x1, y1, x2, y2 = (int(value) for value in boxes[index])
        served = score >= serving_threshold
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 200, 0) if served else (0, 140, 255), 3 if served else 1)
        cv2.putText(canvas, f"{score:.2f}", (x1 + 2, y2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.out), canvas):
        raise RuntimeError(f"Could not write overlay: {args.out}")
    print(f"\nOverlay written to {args.out} (green = served at threshold; orange = below it)")


if __name__ == "__main__":
    main()
