from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from .config import ExperimentConfig
from .data import DuckDBParquetDataSource
from .labeling import LabelMapper
from .models import create_model
from .types import Sample


def binary_auc(y_true: List[int], y_score: List[float]) -> float:
    if len(y_true) != len(y_score):
        raise ValueError("y_true and y_score must have the same length")
    positives = sum(y_true)
    negatives = len(y_true) - positives
    if positives == 0 or negatives == 0:
        return float("nan")

    pairs = sorted(zip(y_score, y_true), key=lambda x: x[0])
    rank_sum_pos = 0.0
    i = 0
    rank = 1
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (rank + (rank + (j - i) - 1)) / 2.0
        positive_in_group = sum(label for _, label in pairs[i:j])
        rank_sum_pos += positive_in_group * avg_rank
        rank += j - i
        i = j
    return (rank_sum_pos - positives * (positives + 1) / 2.0) / (positives * negatives)


def predict_samples(model, samples: Iterable[Sample]) -> List[Tuple[Sample, float]]:
    outputs: List[Tuple[Sample, float]] = []
    for sample in samples:
        outputs.append((sample, float(model.predict_one(sample))))
    return outputs


def write_predictions(path: Path, predictions: List[Tuple[Sample, float]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for sample, score in predictions:
            payload = {
                "sample_index": sample.sample_index,
                "user_id": sample.sample_identity["user_id"],
                "item_id": sample.sample_identity["item_id"],
                "timestamp": sample.sample_identity["timestamp"],
                "raw_label": sample.raw_label,
                "target": sample.target,
                "score": score,
            }
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def run_experiment(config: ExperimentConfig) -> Dict[str, object]:
    mapper = LabelMapper(config.label.positive_labels)
    source = DuckDBParquetDataSource(config.data.parquet_path)
    samples = source.load_samples(mapper=mapper, limit_rows=config.data.limit_rows)
    train_samples, val_samples, test_samples = source.split_samples(
        samples, config.data.train_ratio, config.data.validation_ratio
    )

    if any(sample.target is None for sample in train_samples):
        raise ValueError(
            "Label mapping is not configured. Please set data.label.positive_labels in the config."
        )

    model = create_model(config.model.name, **config.model.params)
    model.fit(train_samples)

    val_predictions = predict_samples(model, val_samples)
    val_y = [sample.target for sample, _ in val_predictions]
    val_score = [score for _, score in val_predictions]
    val_auc = binary_auc(val_y, val_score) if val_predictions else float("nan")

    run_dir = Path(config.output.artifact_dir) / config.output.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "task_name": config.task_name,
        "parquet_path": config.data.parquet_path,
        "num_samples": len(samples),
        "num_train": len(train_samples),
        "num_validation": len(val_samples),
        "num_test": len(test_samples),
        "feature_groups": {
            "identity": source.groups.identity,
            "user_int": source.groups.user_int,
            "user_dense": source.groups.user_dense,
            "item_int": source.groups.item_int,
            "domain_sequences": source.groups.domain_sequences,
        },
        "schema_report": source.schema_report(),
        "model_name": config.model.name,
        "metrics": {"validation_auc": val_auc},
        "model_artifact": model.to_artifact(),
    }

    (run_dir / "config.snapshot.json").write_text(
        json.dumps(
            {
                "task_name": config.task_name,
                "data": config.data.__dict__,
                "label": config.label.__dict__,
                "model": config.model.__dict__,
                "output": config.output.__dict__,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_predictions(run_dir / "validation_predictions.jsonl", val_predictions)

    return metadata
