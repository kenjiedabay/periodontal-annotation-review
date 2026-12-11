"""Two-stage gingival-region detection and ordinal MGI classification.

The source annotations remain unchanged.  Stage 1 collapses source MGI0--MGI4
boxes into one foreground class.  Stage 2 learns the ordered grade from
ground-truth region crops.  Predicted detector crops are reserved for connected
evaluation/inference and are never used to redefine the source labels.
"""
#two_stage.py/gingivitis_detection
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision.models import (EfficientNet_B0_Weights, ResNet18_Weights,
                                efficientnet_b0, resnet18)
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import pil_to_tensor

from .dataset import CAPTIONS, GingivitisDetectionDataset


MGI_NAMES = ("MGI0", "MGI1", "MGI2", "MGI3", "MGI4")


def create_region_detector(pretrained: bool = True, min_size: int = 512, max_size: int = 768):
    """Faster R-CNN with background + one class-agnostic gingival-region class."""
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_resnet50_fpn_v2(
        weights=weights, weights_backbone=None, min_size=min_size, max_size=max_size
    )
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(features, 2)
    return model


class GingivaRegionDetectionDataset(Dataset):
    """Class-agnostic view of the existing MGI box annotations."""

    def __init__(self, root: Path, split: str, decode_max_side: int = 1024,
                 augment: bool = False):
        self.base = GingivitisDetectionDataset(root, split, decode_max_side, augment)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        image, target = self.base[index]
        original_grades = target["labels"].clone() - 1
        target = dict(target)
        target["labels"] = torch.ones_like(target["labels"])
        target["mgi_grades"] = original_grades
        return image, target


@dataclass(frozen=True)
class RegionRecord:
    image_path: Path
    source_id: str
    split: str
    source_class: int
    grade: int
    normalized_box: tuple[float, float, float, float]
    region_index: int


class MGIRegionCropDataset(Dataset):
    """Ground-truth MGI crops for the independent ordinal classifier."""

    def __init__(self, root: Path, split: str, size: int = 224,
                 padding: float = 0.10, augment: bool = False,
                 cache_path: Path | None = None, context_padding: float | None = None,
                 context_size: int = 224, box_jitter: bool = False,
                 jitter_center_fraction: float = 0.10, jitter_scale_fraction: float = 0.10,
                 jitter_seed: int | None = None):
        if split not in CAPTIONS:
            raise ValueError(f"Unknown split: {split}")
        if augment and split != "Training":
            raise ValueError("Augmentation is allowed only for Training")
        self.root, self.split = Path(root), split
        self.size, self.padding, self.augment = size, padding, augment
        self.context_padding = padding if context_padding is None else context_padding
        if self.context_padding < self.padding:
            raise ValueError("context_padding must be at least padding")
        if box_jitter and not augment:
            raise ValueError("box_jitter is allowed only for Training augmentation")
        self.context_sampling = self.context_padding > self.padding
        self.context_size = context_size if self.context_sampling else size
        self.box_jitter = box_jitter
        self.jitter_center_fraction = jitter_center_fraction
        self.jitter_scale_fraction = jitter_scale_fraction
        if not 0 <= jitter_center_fraction <= 0.20 or not 0 <= jitter_scale_fraction <= 0.20:
            raise ValueError("jitter fractions must be between 0 and 0.20")
        self._jitter_generator = torch.Generator().manual_seed(jitter_seed) if jitter_seed is not None else None
        image_dir, label_dir = self.root / split / "Images", self.root / split / "Labels"
        self.records: list[RegionRecord] = []
        for image_path in sorted(image_dir.glob("*.jpg")):
            region_index = 0
            for line in (label_dir / f"{image_path.stem}.txt").read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                source_class, cx, cy, width, height = line.split()
                source_class = int(source_class)
                if source_class < 2:
                    continue
                self.records.append(RegionRecord(
                    image_path=image_path, source_id=image_path.stem, split=split,
                    source_class=source_class, grade=source_class - 2,
                    normalized_box=tuple(float(value) for value in (cx, cy, width, height)),
                    region_index=region_index,
                ))
                region_index += 1
        if not self.records:
            raise ValueError(f"No MGI region records found for {split}")
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self._cache = None
        self._cache_boxes: list[tuple[int, int, int, int]] | None = None
        self._cache_base_boxes: list[tuple[int, int, int, int]] | None = None
        if self.cache_path is not None and self.cache_path.exists():
            self._open_cache()

    def __len__(self) -> int:
        return len(self.records)

    def _crop_geometry(self, record: RegionRecord, image_width: int,
                       image_height: int, padding: float | None = None) -> tuple[int, int, int, int]:
        cx, cy, width, height = record.normalized_box
        crop_padding = self.padding if padding is None else padding
        half_width = width * image_width * (0.5 + crop_padding)
        half_height = height * image_height * (0.5 + crop_padding)
        center_x, center_y = cx * image_width, cy * image_height
        left, top = max(0, round(center_x-half_width)), max(0, round(center_y-half_height))
        right = min(image_width, round(center_x+half_width))
        bottom = min(image_height, round(center_y+half_height))
        if right <= left or bottom <= top:
            raise ValueError(f"Invalid crop geometry: {record.source_id}:{record.region_index}")
        return left, top, right, bottom

    @property
    def cache_metadata_path(self) -> Path:
        if self.cache_path is None:
            raise ValueError("cache_path is not configured")
        return self.cache_path.with_suffix(self.cache_path.suffix + ".json")

    def build_cache(self, progress_every: int = 500) -> None:
        """Create a fixed uint8 NPY cache without changing sources or labels."""
        if self.cache_path is None:
            raise ValueError("cache_path is required to build a crop cache")
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        if self.cache_path.exists() and self.cache_metadata_path.exists():
            self._open_cache()
            return
        temporary = self.cache_path.with_suffix(self.cache_path.suffix + ".partial")
        mapped = np.lib.format.open_memmap(
            temporary, mode="w+", dtype=np.uint8,
            shape=(len(self.records), 3, self.context_size, self.context_size),
        )
        boxes: list[tuple[int, int, int, int]] = []
        base_boxes: list[tuple[int, int, int, int]] = []
        current_path: Path | None = None
        current_image: Image.Image | None = None
        try:
            for index, record in enumerate(self.records):
                if record.image_path != current_path:
                    if current_image is not None:
                        current_image.close()
                    with Image.open(record.image_path) as opened:
                        current_image = opened.convert("RGB")
                    current_path = record.image_path
                assert current_image is not None
                box = self._crop_geometry(record, *current_image.size, padding=self.context_padding)
                base_box = self._crop_geometry(record, *current_image.size, padding=self.padding)
                crop = current_image.crop(box).resize(
                    (self.context_size, self.context_size), Image.Resampling.BILINEAR
                )
                mapped[index] = np.asarray(crop, dtype=np.uint8).transpose(2, 0, 1)
                boxes.append(box)
                base_boxes.append(base_box)
                if progress_every and (index + 1) % progress_every == 0:
                    print(json.dumps({"stage": "crop_cache", "split": self.split,
                                      "completed": index + 1, "total": len(self.records)}),
                          flush=True)
            mapped.flush()
        finally:
            if current_image is not None:
                current_image.close()
            del mapped
        temporary.replace(self.cache_path)
        metadata = {
            "format": "uint8_chw_npy_v1", "split": self.split,
            "size": self.size, "padding": self.padding, "context_padding": self.context_padding,
            "context_size": self.context_size, "context_sampling": self.context_sampling,
            "count": len(self.records),
            "records": [
                {"source_id": record.source_id, "region_index": record.region_index,
                 "grade": record.grade, "crop_xyxy": list(box), "base_crop_xyxy": list(base_box)}
                for record, box, base_box in zip(self.records, boxes, base_boxes)
            ],
        }
        self.cache_metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        self._open_cache()

    def _open_cache(self) -> None:
        metadata = json.loads(self.cache_metadata_path.read_text(encoding="utf-8"))
        expected = (len(self.records), 3, self.context_size, self.context_size)
        if (metadata.get("count") != len(self.records)
                or metadata.get("size") != self.size
                or float(metadata.get("padding")) != self.padding
                or float(metadata.get("context_padding", metadata.get("padding"))) != self.context_padding
                or int(metadata.get("context_size", metadata.get("size"))) != self.context_size
                or bool(metadata.get("context_sampling", False)) != self.context_sampling):
            raise ValueError(f"Incompatible crop cache metadata: {self.cache_path}")
        cached = np.load(self.cache_path, mmap_mode="r")
        if cached.shape != expected or cached.dtype != np.uint8:
            raise ValueError(f"Incompatible crop cache array: {cached.shape} {cached.dtype}")
        keys = [(item["source_id"], item["region_index"], item["grade"])
                for item in metadata["records"]]
        expected_keys = [(item.source_id, item.region_index, item.grade) for item in self.records]
        if keys != expected_keys:
            raise ValueError("Crop cache record order does not match source annotations")
        if self.context_sampling and any("base_crop_xyxy" not in item for item in metadata["records"]):
            raise ValueError("Context cache lacks deterministic base-crop geometry")
        self._cache = cached
        self._cache_boxes = [tuple(item["crop_xyxy"]) for item in metadata["records"]]
        self._cache_base_boxes = [tuple(item.get("base_crop_xyxy", item["crop_xyxy"])) for item in metadata["records"]]

    def _context_subcrop(self, tensor: torch.Tensor, context_box: tuple[int, int, int, int],
                         base_box: tuple[int, int, int, int], return_geometry: bool = False):
        """Sample the actual deterministic base crop inside a cached context crop."""
        _, height, width = tensor.shape
        context_left, context_top, context_right, context_bottom = context_box
        base_left, base_top, base_right, base_bottom = base_box
        context_width, context_height = context_right-context_left, context_bottom-context_top
        if context_width <= 0 or context_height <= 0:
            raise ValueError("Invalid cached context geometry")
        left = (base_left-context_left) / context_width * width
        right = (base_right-context_left) / context_width * width
        top = (base_top-context_top) / context_height * height
        bottom = (base_bottom-context_top) / context_height * height
        center_x, center_y = (left+right)/2, (top+bottom)/2
        base_width, base_height = right-left, bottom-top
        crop_width, crop_height = base_width, base_height
        if self.box_jitter:
            kwargs = {"generator": self._jitter_generator} if self._jitter_generator is not None else {}
            center_x += (float(torch.rand((), **kwargs)) * 2 - 1) * self.jitter_center_fraction * base_width
            center_y += (float(torch.rand((), **kwargs)) * 2 - 1) * self.jitter_center_fraction * base_height
            scale = 1 + (float(torch.rand((), **kwargs)) * 2 - 1) * self.jitter_scale_fraction
            crop_width, crop_height = base_width*scale, base_height*scale
        # Clamp the jittered subcrop to the real cached context: never add zero padding.
        left = min(max(center_x-crop_width/2, 0.0), max(0.0, width-crop_width))
        top = min(max(center_y-crop_height/2, 0.0), max(0.0, height-crop_height))
        right, bottom = left+crop_width, top+crop_height
        left, right = round(left), round(right)
        top, bottom = round(top), round(bottom)
        if right <= left or bottom <= top:
            raise ValueError("Invalid context subcrop")
        result = F.interpolate(tensor[:, top:bottom, left:right].unsqueeze(0), (self.size, self.size),
                               mode="bilinear", align_corners=False)[0]
        return (result, (left, top, right, bottom)) if return_geometry else result

    def __getitem__(self, index: int):
        record = self.records[index]
        if self._cache is not None:
            assert self._cache_boxes is not None
            assert self._cache_base_boxes is not None
            tensor = torch.from_numpy(np.asarray(self._cache[index]).copy()).float().div_(255.0)
            left, top, right, bottom = self._cache_boxes[index]
            base_box = self._cache_base_boxes[index]
        else:
            with Image.open(record.image_path) as opened:
                image = opened.convert("RGB")
            left, top, right, bottom = self._crop_geometry(record, *image.size, padding=self.context_padding)
            crop = image.crop((left, top, right, bottom)).resize(
                (self.context_size, self.context_size), Image.Resampling.BILINEAR
            )
            tensor = pil_to_tensor(crop).float().div_(255.0)
            base_box = self._crop_geometry(record, *image.size, padding=self.padding)
        if self.context_sampling:
            tensor = self._context_subcrop(tensor, (left, top, right, bottom), base_box)
        if self.augment:
            if float(torch.rand(())) < 0.5:
                tensor = TF.hflip(tensor)
            tensor = TF.adjust_brightness(tensor, 0.97 + 0.06 * float(torch.rand(())))
            tensor = TF.adjust_contrast(tensor, 0.97 + 0.06 * float(torch.rand(())))
            tensor = TF.adjust_saturation(tensor, 0.98 + 0.04 * float(torch.rand(())))
        metadata = {"source_id": record.source_id, "region_index": record.region_index,
                    "split": record.split, "source_class": record.source_class,
                    "crop_xyxy": (left, top, right, bottom)}
        return tensor, torch.tensor(record.grade, dtype=torch.long), metadata

    def class_counts(self) -> torch.Tensor:
        return torch.bincount(torch.tensor([record.grade for record in self.records]), minlength=5)

    def balanced_sampler(self, generator: torch.Generator) -> WeightedRandomSampler:
        counts = self.class_counts().double().clamp_min(1)
        weights = torch.tensor([1.0 / counts[record.grade] for record in self.records], dtype=torch.double)
        return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True, generator=generator)


class OrdinalMGIClassifier(nn.Module):
    """Selectable visual encoder with categorical and cumulative ordinal heads."""

    def __init__(self, pretrained: bool = True, backbone_name: str = "resnet18"):
        super().__init__()
        self.backbone_name = backbone_name
        if backbone_name == "resnet18":
            backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
            features = backbone.fc.in_features
            backbone.fc = nn.Identity()
        elif backbone_name == "efficientnet_b0":
            backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
            features = backbone.classifier[1].in_features
            backbone.classifier = nn.Identity()
        else:
            raise ValueError(f"Unsupported MGI classifier backbone: {backbone_name}")
        self.backbone = backbone
        self.category_head = nn.Linear(features, 5)
        self.ordinal_head = nn.Linear(features, 4)

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(image)
        return {"category_logits": self.category_head(features),
                "ordinal_logits": self.ordinal_head(features)}

    @staticmethod
    def decode(outputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Fuse categorical expectation and cumulative ordinal expectation."""
        categorical = outputs["category_logits"].softmax(1)
        ranks = torch.arange(5, device=categorical.device, dtype=categorical.dtype)
        categorical_expected = (categorical * ranks).sum(1)
        ordinal_expected = outputs["ordinal_logits"].sigmoid().sum(1)
        return ((categorical_expected + ordinal_expected) / 2).round().clamp(0, 4).long()


def effective_class_weights(counts: torch.Tensor, beta: float = 0.999) -> torch.Tensor:
    """Effective-number weighting, normalized to mean one."""
    counts = counts.float().clamp_min(1)
    weights = (1.0-beta) / (1.0-torch.pow(torch.tensor(beta, device=counts.device), counts))
    return weights / weights.mean()


def ordinal_targets(grades: torch.Tensor) -> torch.Tensor:
    thresholds = torch.arange(4, device=grades.device).unsqueeze(0)
    return (grades.unsqueeze(1) > thresholds).to(torch.float32)


def balanced_focal_ordinal_loss(outputs: dict[str, torch.Tensor], grades: torch.Tensor,
                                class_weights: torch.Tensor, gamma: float = 2.0,
                                ordinal_weight: float = 0.25) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Class-balanced focal categorical loss plus ordered cumulative loss."""
    logits = outputs["category_logits"]
    ce = F.cross_entropy(logits, grades, reduction="none")
    probability = logits.softmax(1).gather(1, grades.unsqueeze(1)).squeeze(1)
    focal = (((1.0-probability) ** gamma) * ce * class_weights[grades]).mean()
    cumulative_target = ordinal_targets(grades)
    ordinal_per_item = F.binary_cross_entropy_with_logits(
        outputs["ordinal_logits"], cumulative_target, reduction="none"
    ).mean(1)
    ordinal = (ordinal_per_item * class_weights[grades]).mean()
    total = focal + ordinal_weight * ordinal
    return total, {"focal": focal.detach(), "ordinal": ordinal.detach(), "total": total.detach()}
