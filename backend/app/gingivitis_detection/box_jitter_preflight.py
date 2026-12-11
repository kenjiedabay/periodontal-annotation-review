"""Preflight checks for the paired MGI box-jitter experiment (Training only)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from .train import validate_frozen_manifest
from .two_stage import MGIRegionCropDataset


def tile_pair(control: torch.Tensor, jittered: torch.Tensor, label: str) -> np.ndarray:
    def image(value: torch.Tensor) -> np.ndarray:
        return cv2.cvtColor((value.permute(1, 2, 0).numpy()*255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    left, right = image(control), image(jittered)
    row = cv2.hconcat((left, right))
    cv2.putText(row, f"{label}  control | jitter", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 2)
    cv2.putText(row, f"{label}  control | jitter", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, .4, (20, 20, 20), 1)
    return row


def run(args: argparse.Namespace) -> dict:
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing preflight: {output}")
    manifest_sha256 = validate_frozen_manifest(args.dataset, args.split_manifest)
    output.mkdir(parents=True)
    control = MGIRegionCropDataset(args.dataset, "Training", size=160, augment=False,
                                   context_padding=args.context_padding, context_size=args.context_size,
                                   box_jitter=False, jitter_seed=args.seed + 1_000_003)
    legacy = MGIRegionCropDataset(args.dataset, "Training", size=160, augment=False)
    jitter = MGIRegionCropDataset(args.dataset, "Training", size=160, augment=True,
                                  context_padding=args.context_padding, context_size=args.context_size,
                                  box_jitter=True, jitter_center_fraction=args.center_fraction,
                                  jitter_scale_fraction=args.scale_fraction, jitter_seed=args.seed + 1_000_003)
    # Isolate crop geometry in this preflight visual/export; training retains mild color/flip augmentation.
    jitter.augment = False
    base_indices = np.linspace(0, len(control)-1, min(args.samples, len(control)), dtype=int).tolist()
    edge_indices = []
    for index, record in enumerate(control.records):
        cx, cy, box_width, box_height = record.normalized_box
        extent = 0.5 + args.context_padding
        if cx-box_width*extent <= 0 or cy-box_height*extent <= 0 or cx+box_width*extent >= 1 or cy+box_height*extent >= 1:
            edge_indices.append(index)
    # Add a bounded, explicit border sample rather than hoping a uniform index sample contains one.
    indices = sorted(set(base_indices + edge_indices[:args.samples]))
    differences = []
    edge_cases = bounds_failures = 0
    for index in indices:
        old_crop, _, _ = legacy[index]
        new_crop, _, _ = control[index]
        differences.append(float((old_crop-new_crop).abs().mean()))
        record = control.records[index]
        with Image.open(record.image_path) as opened:
            source = opened.convert("RGB")
        context_box = control._crop_geometry(record, *source.size, padding=args.context_padding)
        base_box = control._crop_geometry(record, *source.size, padding=control.padding)
        context_image = source.crop(context_box).resize((args.context_size, args.context_size), Image.Resampling.BILINEAR)
        context = pil_to_tensor(context_image).float().div_(255.0)
        if (context_box[0] == 0 or context_box[1] == 0
                or context_box[2] == source.width or context_box[3] == source.height):
            edge_cases += 1
        _, geometry = jitter._context_subcrop(context, context_box, base_box, return_geometry=True)
        if not (0 <= geometry[0] < geometry[2] <= args.context_size and 0 <= geometry[1] < geometry[3] <= args.context_size):
            bounds_failures += 1
    state_before = torch.get_rng_state().clone()
    _ = control[indices[0]]
    control_global_rng_unchanged = bool(torch.equal(state_before, torch.get_rng_state()))
    picks = ([index for index, record in enumerate(control.records) if record.grade == 0][:8]
             + [index for index, record in enumerate(control.records) if record.grade == 4][:8])
    rows = []
    for index in picks:
        control_crop, grade, _ = control[index]
        jitter_crop, _, _ = jitter[index]
        rows.append(tile_pair(control_crop, jitter_crop, f"MGI{int(grade)}"))
    if rows:
        grid = cv2.vconcat(rows)
        cv2.imwrite(str(output / "jitter_visual_grid.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    report = {
        "status": "completed", "evaluation_split": "Training preflight only", "test_split_used": False,
        "source_labels_modified": False, "manifest_sha256": manifest_sha256,
        "context_cache": {"padding": args.context_padding, "size": args.context_size,
                          "metadata_fields_required": ["padding", "context_padding", "context_size", "context_sampling"]},
        "control_vs_legacy": {"regions_compared": len(indices), "mean_absolute_pixel_difference_0_to_1": float(np.mean(differences)),
                                "max_absolute_pixel_difference_0_to_1": float(np.max(differences))},
        "border_geometry": {"edge_cases_checked": edge_cases, "jitter_bounds_failures": bounds_failures},
        "rng": {"control_context_crop_consumes_global_torch_rng": not control_global_rng_unchanged,
                "jitter_rng": "dedicated torch.Generator seeded independently"},
        "visual_grid": "jitter_visual_grid.jpg", "notes": ["Control and jitter use the same context cache and interpolation path.", "Direct 10%-padding Validation and upload crop geometry is not changed."],
    }
    (output / "preflight_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[3]
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dataset", type=Path, default=root / "datasets/prepared/project_dataset/gingivitis_clean_v1/cleaned/Dataset")
    value.add_argument("--split-manifest", type=Path, default=root / "artifacts/gingivitis-image-level-split-v2/split_manifest.csv")
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--samples", type=int, default=100); value.add_argument("--seed", type=int, default=42)
    value.add_argument("--context-padding", type=float, default=.30); value.add_argument("--context-size", type=int, default=224)
    value.add_argument("--center-fraction", type=float, default=.10); value.add_argument("--scale-fraction", type=float, default=.10)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
