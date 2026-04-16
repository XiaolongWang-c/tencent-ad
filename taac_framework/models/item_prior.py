from __future__ import annotations

from typing import Any, Dict, Iterable

from .base import BaseModel
from ..types import Sample


class ItemPriorModel(BaseModel):
    def __init__(self, smoothing: float = 5.0, **params: Any):
        super().__init__(smoothing=smoothing, **params)
        self.smoothing = float(smoothing)
        self.global_prior = 0.5
        self.item_stats: Dict[str, Dict[str, float]] = {}

    def fit(self, samples: Iterable[Sample]) -> None:
        item_pos: Dict[str, int] = {}
        item_total: Dict[str, int] = {}
        total = 0
        positives = 0
        for sample in samples:
            if sample.target is None:
                continue
            item_id = str(sample.sample_identity["item_id"])
            target = int(sample.target)
            total += 1
            positives += target
            item_total[item_id] = item_total.get(item_id, 0) + 1
            item_pos[item_id] = item_pos.get(item_id, 0) + target
        if total:
            self.global_prior = positives / total
        self.item_stats = {}
        for item_id, cnt in item_total.items():
            pos = item_pos[item_id]
            smoothed = (pos + self.smoothing * self.global_prior) / (cnt + self.smoothing)
            self.item_stats[item_id] = {"count": cnt, "positive": pos, "score": smoothed}

    def predict_one(self, sample: Sample) -> float:
        item_id = str(sample.sample_identity["item_id"])
        if item_id in self.item_stats:
            return float(self.item_stats[item_id]["score"])
        return float(self.global_prior)

    def to_artifact(self) -> Dict[str, Any]:
        return {
            "global_prior": self.global_prior,
            "smoothing": self.smoothing,
            "num_items": len(self.item_stats),
            "item_stats": self.item_stats,
            "params": self.params,
        }
