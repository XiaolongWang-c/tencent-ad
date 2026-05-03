from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List


OFFICIAL_DATA_VERSION = "2026-04-10"
OFFICIAL_DATASET_URL = "https://huggingface.co/datasets/TAAC2026/data_sample_1000"

IDENTITY_COLUMNS = ["user_id", "item_id", "label_type", "label_time", "timestamp"]

EXPECTED_GROUP_COUNTS = {
    "identity": 5,
    "user_int": 46,
    "user_dense": 10,
    "item_int": 14,
    "domain_sequence_columns": 45,
    "total_columns": 120,
}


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


def summarize_feature_groups(groups: FeatureGroups) -> Dict[str, object]:
    domain_counts = {
        domain_name: len(cols) for domain_name, cols in groups.domain_sequences.items()
    }
    return {
        "official_data_version": OFFICIAL_DATA_VERSION,
        "official_dataset_url": OFFICIAL_DATASET_URL,
        "identity": len(groups.identity),
        "user_int": len(groups.user_int),
        "user_dense": len(groups.user_dense),
        "item_int": len(groups.item_int),
        "domain_sequence_columns": sum(domain_counts.values()),
        "domain_sequence_domains": domain_counts,
        "total_columns": (
            len(groups.identity)
            + len(groups.user_int)
            + len(groups.user_dense)
            + len(groups.item_int)
            + sum(domain_counts.values())
        ),
    }


def validate_official_layout(groups: FeatureGroups) -> Dict[str, object]:
    summary = summarize_feature_groups(groups)
    missing_identity = [col for col in IDENTITY_COLUMNS if col not in groups.identity]
    count_mismatches = {
        key: {
            "expected": expected,
            "actual": summary[key],
        }
        for key, expected in EXPECTED_GROUP_COUNTS.items()
        if summary[key] != expected
    }
    return {
        "matches_official_sample_layout": not missing_identity and not count_mismatches,
        "missing_identity_columns": missing_identity,
        "count_mismatches": count_mismatches,
        "summary": summary,
    }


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
