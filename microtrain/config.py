"""Run configuration for the two-stage micro-batch trainer.

Only fields that affect the mathematical result are part of the fingerprint.
Operational knobs (worker count, crash injection, run directory) are excluded
so that a run may resume with a *different* number of workers.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TrainConfig:
    # Data / model identity -- all part of the fingerprint.
    data_path: str
    data_seed: int = 1234
    model_seed: int = 0
    limit_train: int = 20000
    step_batch: int = 128
    micro_batch: int = 8
    lr: float = 0.05
    momentum: float = 0.9
    total_steps: int = 100

    def __post_init__(self) -> None:
        if self.step_batch % self.micro_batch != 0:
            raise ValueError("step_batch must be divisible by micro_batch")
        if self.step_batch <= 0 or self.micro_batch <= 0:
            raise ValueError("batch sizes must be positive")
        if self.total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if self.limit_train < 0:
            raise ValueError("limit_train must be >= 0")

    @property
    def n_micro(self) -> int:
        return self.step_batch // self.micro_batch

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.blake2b(payload.encode(), digest_size=16).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TrainConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown TrainConfig keys: {sorted(unknown)}")
        return cls(**d)


@dataclass(frozen=True)
class RunConfig:
    """Everything a run needs to start or resume."""

    train: TrainConfig
    run_dir: str
    mode: str = "journal"  # "boundary" | "journal"
    workers: int = 4
    commit_durability: str = "fsync"  # "fsync" | "flush" | "none"
    #: Commits per durability group in journal mode.  A group's journal records
    #: are fsynced once, before the first checkpoint that describes them.
    commit_group: int = 1
    crash_at_step: int = -1
    crash_at_idx: int = -1
    crash_after_object: bool = False

    def __post_init__(self) -> None:
        if self.mode not in ("boundary", "journal"):
            raise ValueError("mode must be 'boundary' or 'journal'")
        if self.commit_durability not in ("fsync", "flush", "none"):
            raise ValueError("commit_durability must be fsync/flush/none")
        if self.workers < 0:
            raise ValueError("workers must be >= 0 (0 means inline compute)")
        if self.commit_group < 1:
            raise ValueError("commit_group must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    def save_snapshot(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
        tmp.replace(path)
