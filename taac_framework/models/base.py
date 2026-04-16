from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable

from ..types import Sample


class BaseModel(ABC):
    def __init__(self, **params: Any):
        self.params = params

    @abstractmethod
    def fit(self, samples: Iterable[Sample]) -> None:
        raise NotImplementedError

    @abstractmethod
    def predict_one(self, sample: Sample) -> float:
        raise NotImplementedError

    @abstractmethod
    def to_artifact(self) -> Dict[str, Any]:
        raise NotImplementedError
