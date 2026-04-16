from __future__ import annotations

from typing import Any, Dict, Iterable

from .base import BaseModel
from ..types import Sample


class ConstantPriorModel(BaseModel):
    def __init__(self, **params: Any):
        super().__init__(**params)
        self.prior = 0.5

    def fit(self, samples: Iterable[Sample]) -> None:
        total = 0
        positives = 0
        for sample in samples:
            if sample.target is None:
                continue
            total += 1
            positives += int(sample.target)
        if total:
            self.prior = positives / total

    def predict_one(self, sample: Sample) -> float:
        return float(self.prior)

    def to_artifact(self) -> Dict[str, Any]:
        return {"prior": self.prior, "params": self.params}
