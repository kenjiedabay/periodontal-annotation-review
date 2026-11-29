"""Run the promoted gingivitis model on one image and export an overlay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from app.gingivitis_detection.inference import GingivitisInferenceService


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode {args.image}")
    args.output.mkdir(parents=True, exist_ok=True)
    service = GingivitisInferenceService()
    result = service.predict(args.image.stem, image)

    canvas = image.copy()
    colors = [(90, 180, 90), (0, 200, 255), (0, 165, 255), (40, 80, 230), (0, 0, 200)]
    for detection in result["detections"]:
        x1, y1, x2, y2 = (round(value) for value in detection["bbox"])
        color = colors[detection["class_id"]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f'{detection["label"]} confidence {detection["confidence"]:.2f}'
        cv2.putText(canvas, label, (x1, max(18, y1-7)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.43, color, 1, cv2.LINE_AA)

    overlay = args.output / f"{args.image.stem}-v5-overlay.jpg"
    result_path = args.output / f"{args.image.stem}-v5-result.json"
    cv2.imwrite(str(overlay), canvas)
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized = Image.fromarray(rgb)
    resized.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    tensor = pil_to_tensor(resized).float().div_(255).to(service._device)
    with torch.inference_mode():
        model = getattr(service, "_detector", None) or service._model
        raw = model([tensor])[0]
    scores = [round(float(value), 4) for value in raw["scores"][:15].detach().cpu()]
    print(json.dumps({
        "overlay": str(overlay.resolve()), "result": str(result_path.resolve()),
        "top_detector_scores": scores,
        "count_ge_0_7": sum(value >= 0.7 for value in scores),
        "count_ge_0_5": sum(value >= 0.5 for value in scores),
        "count_ge_0_3": sum(value >= 0.3 for value in scores),
    }, indent=2))


if __name__ == "__main__":
    main()
