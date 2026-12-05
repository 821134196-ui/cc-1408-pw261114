"""An in-memory journal used by boundary mode.

Boundary mode keeps no mid-step durability at all: the accumulator lives only
in RAM between boundaries.  This class exists so the engine has one code path
for the "commit a contribution" step; the data-cursor and ordering checks are
still enforced, but nothing is written and nothing can be replayed.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class _Rec:
    micro_idx: int
    global_start: int
    count: int
    data_hash: str
    delta: dict[str, torch.Tensor]


class NullJournal:
    def __init__(self) -> None:
        self.recs: list[_Rec] = []

    def commit(self, *, micro_idx, global_start, count, data_hash, loss, delta,
               micro_batches, micro_batch, durability):
        if count != micro_batch:
            raise ValueError("contribution count must equal the micro-batch size")
        if not (0 <= micro_idx < micro_batches):
            raise ValueError("micro_idx outside the step")
        self.recs.append(_Rec(micro_idx, global_start, count, data_hash, delta))
        return ""

    def flush(self, durability: str = "fsync") -> None:
        return

    def close(self) -> None:
        self.recs.clear()

    def records(self):
        return []
