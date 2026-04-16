from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List


IDENTITY_COLUMNS = ["user_id", "item_id", "label_type", "label_time", "timestamp"]


@dataclass(frozen=True)
class FeatureGroups:
    identity: List[str]
    user_int: List[str]
    user_dense: List[str]
    item_int: List[str]
    domain_sequences: Dict[str, List[str]]

    @property
    def all_domain_columns(self) -> List[str]:
        cols: List[str] = []
        for _, group_cols in sorted(self.domain_sequences.items()):
            cols.extend(group_cols)
        return cols


def infer_feature_groups(columns: Iterable[str]) -> FeatureGroups:
    identity: List[str] = []
    user_int: List[str] = []
    user_dense: List[str] = []
    item_int: List[str] = []
    domain_sequences: Dict[str, List[str]] = {}

    for col in columns:
        if col in IDENTITY_COLUMNS:
            identity.append(col)
        elif col.startswith("user_int_feats_"):
            user_int.append(col)
        elif col.startswith("user_dense_feats_"):
            user_dense.append(col)
        elif col.startswith("item_int_feats_"):
            item_int.append(col)
        elif col.startswith("domain_") and "_seq_" in col:
            domain_name = col.split("_seq_")[0]
            domain_sequences.setdefault(domain_name, []).append(col)

    for cols in domain_sequences.values():
        cols.sort(key=lambda name: int(name.split("_")[-1]))

    identity.sort(key=lambda name: IDENTITY_COLUMNS.index(name))
    user_int.sort(key=lambda name: int(name.split("_")[-1]))
    user_dense.sort(key=lambda name: int(name.split("_")[-1]))
    item_int.sort(key=lambda name: int(name.split("_")[-1]))

    return FeatureGroups(
        identity=identity,
        user_int=user_int,
        user_dense=user_dense,
        item_int=item_int,
        domain_sequences=dict(sorted(domain_sequences.items())),
    )
