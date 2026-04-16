from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass
class Sample:
    sample_index: int
    sample_identity: Dict[str, Any]
    user_features: Dict[str, Any]
    item_features: Dict[str, Any]
    domain_sequences: Dict[str, Dict[str, Any]]
    raw_label: Any
    target: Optional[int]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
