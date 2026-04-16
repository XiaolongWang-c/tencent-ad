from __future__ import annotations

from typing import Iterable, Optional


class LabelMapper:
    def __init__(self, positive_labels: Iterable[int]):
        self.positive_labels = {int(v) for v in positive_labels}

    def transform(self, raw_label: int) -> Optional[int]:
        if not self.positive_labels:
            return None
        return 1 if int(raw_label) in self.positive_labels else 0
