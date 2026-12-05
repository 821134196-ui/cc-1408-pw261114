"""Durable, atomically-published checkpoints and their validity rules.

A checkpoint directory holds an append-only sequence of immutable objects plus
one HEAD pointer::

    HEAD                              {"object": name, "sha256": body-sha}
    ckpt-<step>-<micro>-<digest>.bin  immutable objects
    step-<step>.journal               per-step contribution journal

Two checkpoint kinds:

``kind="boundary"`` (committed)
    Steps ``0..step-1`` are fully applied.  ``params``/``momentum`` are the
    state at the *start of* ``step``; the data cursor is at
    ``step * n_micro * micro_batch``; ``base_identity`` is the content hash of
    ``params``.  ``micro_idx`` is 0.

``kind="midstep"`` (uncommitted)
    ``params``/``momentum`` are still the *start-of-step* base; ``grad_acc``
    holds the accumulated contributions for micro-batches ``0..micro_idx-1``;
    the cursor is at micro ``micro_idx`` (> 0).  Because the journal for the
    step is keyed by ``(base_identity, step)``, the accumulator can only be
    replayed onto exactly this base.

Publication order: object temp -> fsync -> rename -> fsync dir -> HEAD temp ->
fsync -> rename -> fsync dir.  A crash at any point leaves either the old or
the new HEAD, never a dangling one.  If HEAD is lost or corrupt, :meth:`load`
scans all immutable objects, validates each, and returns the newest
``(step, micro_idx)`` that is fully valid.

Newest-wins ordering: within a step a mid-step object (micro>0) supersedes the
committed base object (micro=0), and a committed object for step k+1 supersedes
any object of step k.  This matches publication order exactly.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

_NAME_RE = re.compile(r"ckpt-(\d{4})-(\d{3})-([0-9a-f]{16})\.bin$")


class CheckpointError(RuntimeError):
    pass


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write(path: Path, data: bytes, *, durability: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        if durability == "fsync":
            os.fsync(fh.fileno())
    os.replace(tmp, path)
    if durability == "fsync":
        _fsync_dir(path.parent)


def tensor_identity(tensors: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name in sorted(tensors):
        h.update(name.encode())
        h.update(tensors[name].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _serialize(t: dict[str, torch.Tensor]) -> bytes:
    buf = io.BytesIO()
    torch.save(t, buf)
    return buf.getvalue()


def _deserialize(b: bytes) -> dict[str, torch.Tensor]:
    return torch.load(io.BytesIO(b), map_location="cpu", weights_only=True)


def _digests(t: dict[str, torch.Tensor]) -> dict[str, str]:
    return {
        k: hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        for k, v in t.items()
    }


def _check_digests(t: dict[str, torch.Tensor], digests: dict[str, str]) -> None:
    if set(t) != set(digests):
        raise CheckpointError("checkpoint tensor names changed on disk")
    for k, v in t.items():
        if hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest() != digests[k]:
            raise CheckpointError(f"tensor {k!r} failed its integrity check")


@dataclass
class Checkpoint:
    train_fingerprint: str
    step: int
    micro_idx: int
    step_committed: bool
    global_pos: int
    params: dict[str, torch.Tensor]
    momentum: dict[str, torch.Tensor]
    grad_acc: dict[str, torch.Tensor] = field(default_factory=dict)
    model_seed: int = 0
    micro_batches: int = 0
    base_identity: str = ""
    kind: str = "boundary"
    created: float = 0.0
    object_name: str = ""
    base_object: str = ""  # mid-step: object holding the start-of-step params

    def validate(self, cfg) -> None:
        names = set(self.params)
        if not names or set(self.momentum) != names:
            raise CheckpointError("parameter/momentum tensor sets are inconsistent")
        if self.model_seed != cfg.model_seed:
            raise CheckpointError(
                f"checkpoint model_seed {self.model_seed} != config {cfg.model_seed}"
            )
        if self.micro_batches != cfg.n_micro:
            raise CheckpointError("checkpoint micro_batches does not match config")
        if not (0 <= self.step <= cfg.total_steps):
            raise CheckpointError(f"checkpoint step {self.step} out of range")
        if self.step_committed:
            if self.kind != "boundary" or self.micro_idx != 0:
                raise CheckpointError("committed checkpoint must be boundary with micro_idx=0")
            if set(self.grad_acc):
                raise CheckpointError("committed checkpoint carries an accumulator")
        else:
            if self.kind != "midstep":
                raise CheckpointError("uncommitted checkpoint must be marked midstep")
            if not (1 <= self.micro_idx < cfg.n_micro):
                raise CheckpointError(f"mid-step micro_idx {self.micro_idx} out of range")
            if set(self.grad_acc) != names:
                raise CheckpointError("accumulator tensor set does not match params")
        expected = (self.step * self.micro_batches + self.micro_idx) * cfg.micro_batch
        if self.global_pos != expected:
            raise CheckpointError(f"global_pos {self.global_pos} != expected {expected}")
        if tensor_identity(self.params) != self.base_identity:
            raise CheckpointError("params do not match the declared base identity")


class CheckpointStore:
    """One class, two policies:

    * ``allow_midstep=True``  (journal mode): persist after every micro-batch;
    * ``allow_midstep=False`` (boundary mode): persist only committed boundaries.

    Mid-step checkpoints do not duplicate parameter tensors: they name the
    start-of-step boundary object whose ``params``/``momentum`` they reuse
    (``base_object``).  Their ``blob`` then only contains the gradient
    accumulator.  This keeps per-commit cost independent of model size while
    remaining self-contained -- the base object is inside the same checkpoint
    directory and verified by its content hash on read.
    """

    def __init__(
        self,
        root: Path,
        train_fingerprint: str,
        *,
        allow_midstep: bool,
        durability: str = "fsync",
    ):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.train_fingerprint = train_fingerprint
        self.allow_midstep = bool(allow_midstep)
        self.durability = durability
        self.bytes_written = 0
        self.save_seconds = 0.0
        self.saves = 0
        self.midstep_saves = 0

    # ---- publication -------------------------------------------------
    def save(self, cp: Checkpoint, *, fault_after_object=None) -> Path:
        if not self.allow_midstep and not cp.step_committed:
            raise CheckpointError("boundary store cannot persist a mid-step state")
        t0 = time.perf_counter()
        if not cp.step_committed and not cp.base_object:
            cp.base_object = self._get_base(cp)
        meta, blob = self._payload(cp)
        digest = _sha256_bytes(blob)
        name = self._object_name(cp, digest)
        meta["sha256"] = digest
        body = json.dumps(meta, sort_keys=True).encode() + b"\n\nBLOB\n" + blob
        _atomic_write(self.root / name, body, durability=self.durability)
        self.bytes_written += len(body)
        if fault_after_object is not None:
            fault_after_object(cp)
        _atomic_write(
            self.root / "HEAD",
            json.dumps({"object": name, "sha256": _sha256_bytes(body)}, sort_keys=True).encode(),
            durability=self.durability,
        )
        self.saves += 1
        if not cp.step_committed:
            self.midstep_saves += 1
        self.save_seconds += time.perf_counter() - t0
        return self.root / name

    def _payload(self, cp: Checkpoint) -> tuple[dict[str, Any], bytes]:
        params_b = _serialize(cp.params)
        momentum_b = _serialize(cp.momentum)
        meta = {
            "format": "microtrain-checkpoint-v2",
            "train_fingerprint": cp.train_fingerprint,
            "step": cp.step,
            "micro_idx": cp.micro_idx,
            "step_committed": bool(cp.step_committed),
            "kind": cp.kind,
            "global_pos": cp.global_pos,
            "model_seed": cp.model_seed,
            "micro_batches": cp.micro_batches,
            "base_identity": cp.base_identity,
            "created": cp.created,
        }
        if cp.step_committed:
            meta["param_digests"] = _digests(cp.params)
            meta["momentum_digests"] = _digests(cp.momentum)
            blob = params_b + b"PARAMS_END\n\nMOMENTUM\n" + momentum_b
        else:
            # Reference the base object instead of copying its tensors.
            meta["param_sha256"] = hashlib.sha256(params_b).hexdigest()
            meta["momentum_sha256"] = hashlib.sha256(momentum_b).hexdigest()
            meta["base_object"] = cp.base_object
            meta["grad_digests"] = _digests(cp.grad_acc)
            blob = b"GRAD\n" + _serialize(cp.grad_acc)
        return meta, blob

    def _decode(self, meta: dict[str, Any], blob: bytes) -> Checkpoint:
        if meta.get("format") != "microtrain-checkpoint-v2":
            raise CheckpointError(f"unsupported checkpoint format {meta.get('format')!r}")
        committed = bool(meta["step_committed"])
        if committed:
            pb, s1, rest = blob.partition(b"PARAMS_END\n\nMOMENTUM\n")
            if not s1:
                raise CheckpointError("malformed committed checkpoint payload")
            momentum_b, s2, _ = rest.partition(b"MOMENTUM_END\n\nGRAD\n")
            params = _deserialize(pb)
            momentum = _deserialize(momentum_b)
            _check_digests(params, meta["param_digests"])
            _check_digests(momentum, meta["momentum_digests"])
            grad: dict[str, torch.Tensor] = {}
            if s2:
                raise CheckpointError("committed checkpoint unexpectedly carries an accumulator")
        else:
            if not blob.startswith(b"GRAD\n"):
                raise CheckpointError("malformed mid-step checkpoint payload")
            base = self._load_base_ref(meta)
            params, momentum = base
            grad = _deserialize(blob[len(b"GRAD\n"):])
            _check_digests(grad, meta["grad_digests"])
        return Checkpoint(
            train_fingerprint=meta["train_fingerprint"],
            step=meta["step"],
            micro_idx=meta["micro_idx"],
            step_committed=committed,
            global_pos=meta["global_pos"],
            params=params,
            momentum=momentum,
            grad_acc=grad,
            model_seed=meta["model_seed"],
            micro_batches=meta["micro_batches"],
            base_identity=meta["base_identity"],
            kind=meta["kind"],
            created=meta["created"],
        )

    def _get_base(self, cp: Checkpoint) -> str:
        """Find (or publish) the committed base object this mid-step extends."""
        cursor = (cp.step, 0)
        candidates = []
        for path in self.root.glob(f"ckpt-{cp.step:04d}-000-*.bin"):
            try:
                other, meta, _ = self._read_object(path)
            except (CheckpointError, OSError, json.JSONDecodeError, KeyError, ValueError):
                continue
            if other.step_committed and other.base_identity == cp.base_identity:
                candidates.append(path.name)
        if not candidates:
            raise CheckpointError(
                f"no committed base object for step {cp.step}; cannot anchor mid-step checkpoint"
            )
        return sorted(candidates)[-1]

    def _load_base_ref(self, meta: dict[str, Any]) -> tuple[dict, dict]:
        name = meta.get("base_object")
        if not name:
            raise CheckpointError("mid-step checkpoint lacks a base object reference")
        path = self.root / name
        body = path.read_bytes()
        header, sep, blob = body.partition(b"\n\nBLOB\n")
        if not sep:
            raise CheckpointError(f"base object {name} is truncated")
        base_meta = json.loads(header)
        if base_meta.get("sha256") != _sha256_bytes(blob):
            raise CheckpointError(f"base object {name} failed its checksum")
        pb, s1, rest = blob.partition(b"PARAMS_END\n\nMOMENTUM\n")
        if not s1:
            raise CheckpointError(f"base object {name} is not a committed checkpoint")
        momentum_b, _, _ = rest.partition(b"MOMENTUM_END\n\nGRAD\n")
        if hashlib.sha256(pb).hexdigest() != meta.get("param_sha256"):
            raise CheckpointError(f"base object {name} params drifted")
        if hashlib.sha256(momentum_b).hexdigest() != meta.get("momentum_sha256"):
            raise CheckpointError(f"base object {name} momentum drifted")
        params = _deserialize(pb)
        momentum = _deserialize(momentum_b)
        if tensor_identity(params) != meta.get("base_identity"):
            raise CheckpointError(f"base object {name} does not match base_identity")
        return params, momentum

    def _object_name(self, cp: Checkpoint, digest: str) -> str:
        return f"ckpt-{cp.step:04d}-{cp.micro_idx:03d}-{digest[:16]}.bin"

    # ---- loading -----------------------------------------------------
    def _read_object(self, path: Path) -> tuple[Checkpoint, dict[str, Any], str]:
        body = path.read_bytes()
        header, sep, blob = body.partition(b"\n\nBLOB\n")
        if not sep:
            raise CheckpointError(f"{path.name}: truncated object")
        try:
            meta = json.loads(header)
        except json.JSONDecodeError as exc:
            raise CheckpointError(f"{path.name}: unreadable header ({exc})") from exc
        if meta.get("sha256") != _sha256_bytes(blob):
            raise CheckpointError(f"{path.name}: object checksum mismatch")
        cp = self._decode(meta, blob)
        cp.object_name = path.name
        if not cp.step_committed:
            cp.base_object = meta.get("base_object", "")
        return cp, meta, _sha256_bytes(body)

    def _head(self) -> dict[str, Any] | None:
        path = self.root / "HEAD"
        if not path.exists():
            return None
        try:
            head = json.loads(path.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise CheckpointError(f"unreadable HEAD: {exc}") from exc
        if not isinstance(head, dict) or "object" not in head:
            raise CheckpointError("HEAD lacks an object pointer")
        return head

    def load(self, cfg) -> tuple[Checkpoint | None, dict[str, Any]]:
        t0 = time.perf_counter()
        info: dict[str, Any] = {"source": "none", "error": None, "scan_error": None}
        head: dict[str, Any] | None = None
        try:
            head = self._head()
        except CheckpointError as exc:
            info["error"] = str(exc)
        cp: Checkpoint | None = None
        if head is not None:
            try:
                cp, _, body_sha = self._read_object(self.root / head["object"])
                if head.get("sha256") != body_sha:
                    raise CheckpointError("HEAD checksum does not match object")
                if cp.train_fingerprint != self.train_fingerprint:
                    raise CheckpointError(
                        "checkpoint belongs to a different training config "
                        f"({cp.train_fingerprint} != {self.train_fingerprint})"
                    )
                cp.validate(cfg)
                if not self.allow_midstep and not cp.step_committed:
                    raise CheckpointError("boundary store found a mid-step checkpoint")
                cp.object_name = head["object"]
                info["source"] = "head"
            except (CheckpointError, FileNotFoundError, OSError) as exc:
                info["error"] = str(exc)
                cp = None
        if cp is None:
            cp, info["scan_error"] = self._scan_latest(cfg)
            if cp is not None:
                info["source"] = "scan"
        info["seconds"] = time.perf_counter() - t0
        return cp, info

    def _scan_candidates(self) -> list[Path]:
        found: list[tuple[int, int, Path]] = []
        for path in self.root.glob("ckpt-*.bin"):
            m = _NAME_RE.search(path.name)
            if m is None:
                continue
            found.append((int(m.group(1)), int(m.group(2)), path))
        found.sort(reverse=True)  # newest (step, micro_idx) first
        return [p for _, _, p in found]

    def _scan_latest(self, cfg) -> tuple[Checkpoint | None, str | None]:
        last = None
        for path in self._scan_candidates():
            try:
                cp, _, _ = self._read_object(path)
                if cp.train_fingerprint != self.train_fingerprint:
                    continue
                cp.validate(cfg)
                if not self.allow_midstep and not cp.step_committed:
                    continue
                cp.object_name = path.name
                return cp, None
            except (CheckpointError, OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
                last = f"{path.name}: {exc}"
        return None, last

    def prune_tmp(self) -> int:
        n = 0
        for p in self.root.glob("*.tmp"):
            try:
                p.unlink()
                n += 1
            except OSError:
                pass
        return n

    def checkpoint_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.root.glob("ckpt-*.bin"))

    def has_object(self, step: int, micro_idx: int, *, committed: bool) -> bool:
        """True iff a valid, matching object for this cursor already exists."""
        for path in self.root.glob(f"ckpt-{step:04d}-{micro_idx:03d}-*.bin"):
            try:
                cp, _, _ = self._read_object(path)
            except (CheckpointError, OSError, json.JSONDecodeError, KeyError, ValueError):
                continue
            if (
                cp.step == step
                and cp.micro_idx == micro_idx
                and cp.step_committed == committed
                and cp.train_fingerprint == self.train_fingerprint
            ):
                return True
        return False

    def latest_cursor(self) -> tuple[int, int] | None:
        """Highest (step, micro_idx) among valid objects, committed or not.

        A resumed run needs the durably *published* cursor, not the logical one
        it rolled back to, to know which committed contributions were lost.  An
        observed cursor with a step above the resumed step means a commit
        happened but its checkpoint never reached HEAD.
        """
        best = None
        for path in self._scan_candidates():
            try:
                cp, _, _ = self._read_object(path)
            except (CheckpointError, OSError, json.JSONDecodeError, KeyError, ValueError):
                continue
            if cp.train_fingerprint != self.train_fingerprint:
                continue
            cursor = (cp.step, cp.micro_idx)
            if best is None or cursor > best:
                best = cursor
        return best
