from __future__ import annotations
#dataset.py/gingivitis_detection
import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision.transforms import functional as transform_functional
from torchvision.transforms.functional import pil_to_tensor


CAPTIONS = {"Training": "Train_captions.csv", "Validation": "Validation_captions.csv", "Test": "Test_captions.csv"}
CLASS_NAMES = {1: "MGI0", 2: "MGI1", 3: "MGI2", 4: "MGI3", 5: "MGI4"}


class GingivitisDetectionDataset(Dataset):
    """Load cleaned YOLO boxes and remap source MGI classes 2..6 to 1..5."""

    def __init__(self, root: Path, split: str, decode_max_side: int = 1024, augment: bool = False):
        if split not in CAPTIONS:
            raise ValueError(f"Unknown split: {split}")
        self.root = Path(root)
        self.split = split
        self.decode_max_side = decode_max_side
        self.augment = augment
        if augment and split != "Training":
            raise ValueError("Augmentation is allowed only for the Training split")
        self.image_dir = self.root / split / "Images"
        self.label_dir = self.root / split / "Labels"
        self.images = sorted(self.image_dir.glob("*.jpg"))
        if not self.images:
            raise ValueError(f"No images found in {self.image_dir}")
        image_ids = {path.stem for path in self.images}
        label_ids = {path.stem for path in self.label_dir.glob("*.txt")}
        if image_ids != label_ids:
            raise ValueError("Image/label identifiers do not match")
        with (self.root / split / CAPTIONS[split]).open("r", encoding="utf-8-sig", newline="") as handle:
            caption_rows = list(csv.DictReader(handle))
        if len(caption_rows) != 3 * len(self.images):
            raise ValueError("Expected exactly three captions per image")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        path = self.images[index]
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        if max(image.size) > self.decode_max_side:
            image.thumbnail((self.decode_max_side, self.decode_max_side), Image.Resampling.LANCZOS)
        width, height = image.size
        boxes, labels = [], []
        for line in (self.label_dir / f"{path.stem}.txt").read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            source_class, cx, cy, bw, bh = line.split()
            source_class = int(source_class)
            if source_class < 2:
                continue
            cx, cy, bw, bh = (float(value) for value in (cx, cy, bw, bh))
            x1, y1 = (cx - bw / 2) * width, (cy - bh / 2) * height
            x2, y2 = (cx + bw / 2) * width, (cy + bh / 2) * height
            boxes.append([max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)])
            labels.append(source_class - 1)
        box_tensor = torch.tensor(boxes, dtype=torch.float32)
        if self.augment:
            image, box_tensor = self._augment(image, box_tensor)
        target = {
            "boxes": box_tensor,
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor(index, dtype=torch.int64),
            "area": (box_tensor[:, 2] - box_tensor[:, 0]) * (box_tensor[:, 3] - box_tensor[:, 1]),
            "iscrowd": torch.zeros(len(boxes), dtype=torch.int64),
            "source_id": path.stem,
        }
        return pil_to_tensor(image).float().div_(255.0), target

    @staticmethod
    def _augment(image: Image.Image, boxes: torch.Tensor) -> tuple[Image.Image, torch.Tensor]:
        """Conservative transforms that preserve gingival colour and box geometry."""
        width, _ = image.size
        boxes = boxes.clone()
        if float(torch.rand(())) < 0.5:
            image = transform_functional.hflip(image)
            old_left, old_right = boxes[:, 0].clone(), boxes[:, 2].clone()
            boxes[:, 0] = width - old_right
            boxes[:, 2] = width - old_left
        # Redness is clinically relevant, so colour changes are deliberately mild.
        brightness = 0.95 + 0.10 * float(torch.rand(()))
        contrast = 0.95 + 0.10 * float(torch.rand(()))
        saturation = 0.97 + 0.06 * float(torch.rand(()))
        image = transform_functional.adjust_brightness(image, brightness)
        image = transform_functional.adjust_contrast(image, contrast)
        image = transform_functional.adjust_saturation(image, saturation)
        if float(torch.rand(())) < 0.10:
            image = transform_functional.gaussian_blur(image, kernel_size=3, sigma=[0.2, 0.7])
        return image, boxes


def collate_detection(batch):
    return tuple(zip(*batch))


def balanced_sampler(dataset: GingivitisDetectionDataset, generator: torch.Generator) -> WeightedRandomSampler:
    frequencies = torch.zeros(6, dtype=torch.float64)
    labels_per_image = []
    for path in dataset.images:
        labels = [int(line.split()[0]) - 1 for line in (dataset.label_dir / f"{path.stem}.txt").read_text(encoding="utf-8-sig").splitlines() if line.strip() and int(line.split()[0]) >= 2]
        labels_per_image.append(labels)
        for label in labels: frequencies[label] += 1
    inverse = torch.zeros_like(frequencies); inverse[1:] = frequencies[1:].sum() / frequencies[1:].clamp(min=1)
    weights = [float(torch.stack([inverse[label] for label in labels]).mean()) for labels in labels_per_image]
    return WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True, generator=generator)
