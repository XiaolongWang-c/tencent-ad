from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class LabelConfig:
    column: str
    positive_labels: List[int]


@dataclass(frozen=True)
class DataConfig:
    parquet_path: str
    train_ratio: float
    validation_ratio: float
    limit_rows: Optional[int]


@dataclass(frozen=True)
class ModelConfig:
    name: str
    params: Dict[str, Any]


@dataclass(frozen=True)
class OutputConfig:
    artifact_dir: str
    run_name: str


@dataclass(frozen=True)
class ExperimentConfig:
    task_name: str
    data: DataConfig
    label: LabelConfig
    model: ModelConfig
    output: OutputConfig


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return ExperimentConfig(
        task_name=data["task_name"],
        data=DataConfig(**data["data"]),
        label=LabelConfig(**data["label"]),
        model=ModelConfig(**data["model"]),
        output=OutputConfig(**data["output"]),
    )
