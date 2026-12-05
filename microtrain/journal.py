"""Append-only commit journal for mid-step gradient contributions.

A journal file exists per training step and is *only* opened for a step whose
base parameters have already been committed in a boundary checkpoint.  It
records the scaled gradient contribution of each micro-batch, in data order,
with a hash chain from a genesis record tied to the boundary checkpoint's
identity.

Properties that matter for crash recovery:

* one `os.write` per record, then `fsync` -- a committed record is durable;
* every record carries the expected sequence index, data-cursor position,
  data hash and the previous record's digest;
* a torn tail is detected by framing/checksum and truncated away on resume,
  so a half-written contribution can never be counted;
* if the genesis does not match the checkpoint being resumed from (e.g. the
  checkpoint HEAD fell back to an older step), the journal is discarded and
  that step is recomputed from scratch.

Replaying records sums the *same* deltas, in the *same* order, from the
*same* base, which reproduces the parent's accumulator bit for bit.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

MAGIC = b"MTJRNL01"
DIGEST = hashlib.sha256
GENESIS_KIND = "genesis"
COMMIT_KIND = "commit"


def journal_genesis(boundary_identity: str, step: int) -> str:
    """Tie a per-step journal to the committed parameters it extends."""
    return DIGEST(f"{boundary_identity}:{step}".encode()).hexdigest()


def expected_global_start(step: int, micro_idx: int, micro_batches: int, micro_batch: int) -> int:
    return (step * micro_batches + micro_idx) * micro_batch


@dataclass
class Frame:
    header: dict
    payload: bytes
    digest: str
    offset: int
    end: int


def _encode(header: dict, payload: bytes) -> bytes:
    h = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    body = MAGIC + struct.pack("<I", len(h)) + h + struct.pack("<I", len(payload)) + payload
    return body + DIGEST(body).digest()


def _decode_frames(blob: bytes, start: int = 0) -> tuple[list[Frame], int]:
    """Parse frames until the first short/corrupt one; return valid prefix."""
    frames: list[Frame] = []
    pos = start
    n = len(blob)
    while pos < n:
        if n - pos < len(MAGIC) + 4:
            break
        if blob[pos : pos + len(MAGIC)] != MAGIC:
            break
        hlen = struct.unpack_from("<I", blob, pos + len(MAGIC))[0]
        if hlen > 1 << 20:
            break
        hstart = pos + len(MAGIC) + 4
        if n - hstart < hlen + 4:
            break
        header = json.loads(blob[hstart : hstart + hlen])
        plen = struct.unpack_from("<I", blob, hstart + hlen)[0]
        pstart = hstart + hlen + 4
        if plen > 1 << 30 or n - pstart < plen + 32:
            break
        payload = blob[pstart : pstart + plen]
        digest = blob[pstart + plen : pstart + plen + 32]
        body = blob[pos : pstart + plen]
        if DIGEST(body).digest() != digest:
            break
        end = pstart + plen + 32
        frames.append(
            Frame(header=header, payload=payload, digest=digest.hex(), offset=pos, end=end)
        )
        pos = end
    return frames, pos


class Journal:
    """Writer/reader for one step's commit segment."""

    def __init__(self, path: Path, *, step: int, genesis: str):
        self.path = Path(path)
        self.step = int(step)
        self.genesis = genesis
        self.fh = None
        self.frames: list[Frame] = []
        self._prev = ""

    # ---- opening ----------------------------------------------------
    def _genesis_frame(self) -> bytes:
        header = {
            "kind": GENESIS_KIND,
            "step": self.step,
            "genesis": self.genesis,
            "format": "microtrain-journal-v1",
        }
        return _encode(header, b"")

    def _reset(self, *, reuse_existing: bool) -> None:
        """(Re)create the journal from scratch, truncating anything stale."""
        if reuse_existing and self.path.exists():
            self.fh = open(self.path, "r+b")
            self.fh.seek(0)
            self.fh.truncate(0)
        else:
            self.fh = open(self.path, "wb")
        genesis = self._genesis_frame()
        self.fh.write(genesis)
        self.fh.flush()
        os.fsync(self.fh.fileno())
        self.frames = []
        # The live hash chain starts after the genesis frame; compute its digest
        # from the bytes just written rather than reading the file back.
        self._prev = hashlib.sha256(genesis[:-32]).hexdigest()

    def open(self, *, resume: bool) -> None:
        """Open existing (resume) or fresh (new step) journal.

        On resume, a mismatching or corrupt journal is truncated to its valid
        prefix.  If the genesis does not match -- e.g. the checkpoint HEAD fell
        back to an older step -- nothing from it is kept.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not (resume and self.path.exists()):
            self._reset(reuse_existing=False)
            return

        blob = self.path.read_bytes()
        frames, valid = _decode_frames(blob)
        if not frames or frames[0].header.get("kind") != GENESIS_KIND:
            self._reset(reuse_existing=True)
            return
        genesis_header = frames[0].header
        mismatch = (
            genesis_header.get("genesis") != self.genesis
            or genesis_header.get("step") != self.step
            or genesis_header.get("format") != "microtrain-journal-v1"
        )
        if mismatch:
            self._reset(reuse_existing=True)
            return

        # Keep the valid commit prefix, then drop any torn/stale tail.  Note the
        # genesis frame is still recomputed offline: the live process hashes the
        # frame it wrote and never reads the file back, so per-step setup makes
        # exactly one fsync.
        self.frames = frames
        self._prev = frames[-1].digest
        self.fh = open(self.path, "r+b")
        self.fh.seek(valid)
        if valid != len(blob):
            self.fh.truncate(valid)
            self.fh.flush()
            os.fsync(self.fh.fileno())

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()
            self.fh = None

    # ---- reading ----------------------------------------------------
    def records(self) -> list[Frame]:
        return [f for f in self.frames if f.header.get("kind") == COMMIT_KIND]

    def validate(
        self,
        *,
        micro_batches: int,
        micro_batch: int,
        data,
        params: dict[str, torch.Tensor],
        load_payload: Callable[[bytes], dict[str, torch.Tensor]] = lambda b: torch.load(
            io.BytesIO(b), map_location="cpu", weights_only=True
        ),
    ) -> list[tuple[Frame, dict[str, torch.Tensor]]]:
        """Check the chain and data cursor; return authenticated contributions."""
        out: list[tuple[Frame, dict[str, torch.Tensor]]] = []
        prev = self.frames[0].digest if self.frames else ""
        for i, frame in enumerate(self.records()):
            h = frame.header
            if h.get("step") != self.step:
                raise RuntimeError(f"journal record step mismatch at {frame.offset}")
            if h.get("micro_idx") != i or h.get("micro_idx_after") != i + 1:
                raise RuntimeError(f"journal sequence break at record {i}")
            if h.get("prev") != prev:
                raise RuntimeError(f"journal hash chain break at record {i}")
            if h.get("global_start") != expected_global_start(
                self.step, i, micro_batches, micro_batch
            ):
                raise RuntimeError(f"journal data cursor mismatch at record {i}")
            if h.get("count") != micro_batch:
                raise RuntimeError(f"journal count mismatch at record {i}")
            if h.get("data_hash") != data.stats_for(h["global_start"], h["count"]):
                raise RuntimeError(f"journal data content mismatch at record {i}")
            delta = load_payload(frame.payload)
            if set(delta) != set(params):
                raise RuntimeError(f"journal tensor set mismatch at record {i}")
            out.append((frame, delta))
            prev = frame.digest
        return out

    def replayed_accumulator(
        self,
        contributions: list[tuple[Frame, dict[str, torch.Tensor]]],
        params: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Replay the *same* additions in the *same* order as the live run."""
        acc = {k: torch.zeros_like(v) for k, v in params.items()}
        for _, delta in contributions:
            for k in acc:
                acc[k].add_(delta[k])
        return acc

    # ---- writing ----------------------------------------------------
    def commit(
        self,
        *,
        micro_idx: int,
        global_start: int,
        count: int,
        data_hash: str,
        loss: float,
        delta: dict[str, torch.Tensor],
        micro_batches: int,
        micro_batch: int,
        durability: str = "fsync",
    ) -> str:
        if count != micro_batch:
            raise ValueError("journal record count must equal the micro-batch size")
        if not (0 <= micro_idx < micro_batches):
            raise ValueError("journal micro_idx outside the step")
        if self.fh is None:
            raise RuntimeError("journal is not open")
        if micro_idx >= micro_batches:
            raise ValueError("micro_idx outside step")
        buf = io.BytesIO()
        torch.save(delta, buf)
        payload = buf.getvalue()
        header = {
            "kind": COMMIT_KIND,
            "format": "microtrain-journal-v1",
            "step": self.step,
            "micro_idx": micro_idx,
            "micro_idx_after": micro_idx + 1,
            "global_start": global_start,
            "count": count,
            "data_hash": data_hash,
            "loss": loss,
            "prev": self._prev,
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
        }
        frame = _encode(header, payload)
        self.fh.write(frame)
        if durability == "fsync":
            self.fh.flush()
            os.fsync(self.fh.fileno())
        elif durability == "flush":
            self.fh.flush()
        # Read back the on-disk digest so the in-memory chain matches future
        # readers even if the page cache ordering differed.
        digest = hashlib.sha256(frame[:-32]).hexdigest()
        self._prev = digest
        self.frames.append(
            Frame(header=header, payload=payload, digest=digest, offset=0, end=0)
        )
        return digest

    def flush(self, durability: str = "fsync") -> None:
        """Make every record written so far durable.

        Used when commits are grouped: records are appended (buffered) and a
        single flush/fsync makes the whole group durable *before* any state that
        depends on it is checkpointed.  Correctness only needs
        "records durable before the checkpoint that describes them", not one
        sync per record.
        """
        if self.fh is None:
            return
        self.fh.flush()
        if durability == "fsync":
            os.fsync(self.fh.fileno())
