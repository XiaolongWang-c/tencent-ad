from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Sequence

import duckdb

from .labeling import LabelMapper
from .schema import FeatureGroups, infer_feature_groups, validate_official_layout
from .types import Sample


class DuckDBParquetDataSource:
    def __init__(self, parquet_path: str | Path):
        self.parquet_path = str(parquet_path)
        self.connection = duckdb.connect()
        self.columns = self._load_columns()
        self.groups = infer_feature_groups(self.columns)

    def _load_columns(self) -> List[str]:
        rows = self.connection.execute(
            f"DESCRIBE SELECT * FROM '{self.parquet_path}'"
        ).fetchall()
        return [row[0] for row in rows]

    def _group_row(self, row_dict: Dict[str, Any], sample_index: int, mapper: LabelMapper) -> Sample:
        sample_identity = {k: row_dict[k] for k in self.groups.identity}
        user_features = {
            **{k: row_dict[k] for k in self.groups.user_int},
            **{k: row_dict[k] for k in self.groups.user_dense},
        }
        item_features = {k: row_dict[k] for k in self.groups.item_int}
        domain_sequences = {
            domain_name: {col: row_dict[col] for col in cols}
            for domain_name, cols in self.groups.domain_sequences.items()
        }
        raw_label = row_dict["label_type"]
        target = mapper.transform(raw_label)
        return Sample(
            sample_index=sample_index,
            sample_identity=sample_identity,
            user_features=user_features,
            item_features=item_features,
            domain_sequences=domain_sequences,
            raw_label=raw_label,
            target=target,
        )

    def load_samples(self, mapper: LabelMapper, limit_rows: int | None = None) -> List[Sample]:
        limit_clause = f" LIMIT {int(limit_rows)}" if limit_rows else ""
        cur = self.connection.execute(
            f"SELECT * FROM '{self.parquet_path}'{limit_clause}"
        )
        rows = cur.fetchall()
        columns = [d[0] for d in cur.description]
        samples: List[Sample] = []
        for idx, row in enumerate(rows):
            row_dict = dict(zip(columns, row))
            samples.append(self._group_row(row_dict, idx, mapper))
        return samples

    def schema_report(self) -> Dict[str, object]:
        return validate_official_layout(self.groups)

    @staticmethod
    def split_samples(
        samples: Sequence[Sample], train_ratio: float, validation_ratio: float
    ) -> tuple[List[Sample], List[Sample], List[Sample]]:
        n = len(samples)
        train_end = int(math.floor(n * train_ratio))
        val_end = train_end + int(math.floor(n * validation_ratio))
        train = list(samples[:train_end])
        val = list(samples[train_end:val_end])
        test = list(samples[val_end:])
        return train, val, test
