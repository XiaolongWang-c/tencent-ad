from __future__ import annotations

from typing import Dict, Type

from .base import BaseModel
from .constant import ConstantPriorModel
from .item_prior import ItemPriorModel


MODEL_REGISTRY: Dict[str, Type[BaseModel]] = {
    "constant_prior": ConstantPriorModel,
    "item_prior": ItemPriorModel,
}


def create_model(name: str, **params) -> BaseModel:
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available models: {sorted(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[name](**params)
