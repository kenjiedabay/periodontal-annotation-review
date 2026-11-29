"""Spawn-compatible dataset adapter for the cross-validation runner."""
from dataclasses import replace
import numpy as np
from .training_data import PerioCropDataset

class CVPerioCropDataset(PerioCropDataset):
    def __init__(self, *args, box_jitter: float = 0.0, jitter_seed: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.box_jitter, self.jitter_seed, self.epoch_offset = box_jitter, jitter_seed, 0

    def __getitem__(self, index):
        if self.box_jitter <= 0:
            return super().__getitem__(index)
        from train_perio_kpt_cv import jitter_box
        path, annotation = self.records[index]
        rng = np.random.default_rng(self.jitter_seed + 7919 * self.epoch_offset + index)
        jittered = replace(annotation, normalized_box=jitter_box(annotation.normalized_box, self.box_jitter, rng))
        original = self.records[index]
        self.records[index] = (path, jittered)
        try:
            return super().__getitem__(index)
        finally:
            self.records[index] = original
