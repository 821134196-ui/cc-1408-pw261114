"""Two-stage micro-batch trainer with crash-safe, worker-independent resume.

Stage 1 (workers) are stateless pure functions.  Given the *base* parameters of
a step (the parameters as they were when the step began) and a micro-batch
index, a worker returns the scaled gradient contribution, the data-slice hash,
and the loss.  Workers never mutate parameters, never own a cursor, and never
touch checkpoints.  Their output depends only on
``(config, step, micro_idx, base params)``, so a resumed run may use a
different worker count -- including zero (inline compute) -- and still
reproduce the uninterrupted run.

Stage 2 (committer) owns parameters, momentum, checkpoints and the journal.

Journal-mode protocol per step::

    committed boundary checkpoint for step k        (base, micro_idx=0)
    open journal genesis = H(base_identity, k)
    for i in 0..n_micro-1:
        contribution(i) computed by workers against BASE params
        (1) journal.commit(i)          -- durable
        (2) acc += delta_i             -- memory
        (3) mid-step checkpoint(micro=i+1, acc)   -- durable, journal mode only
    (4) optimizer update from acc
    (5) committed boundary checkpoint for step k+1

(1) strictly precedes (3), so a published mid-step checkpoint can never
describe more applied work than the journal can replay.  On resume the journal
is hash-chain- and data-hash-validated, replayed from the stored base exactly
as the live process summed it, and the replay is asserted equal to the stored
accumulator.  Replayed contributions are never sent to workers again.

The journal's genesis binds it to `(base_identity, step)`, so records written
for a step can only be replayed onto the parameters they were computed against.
Records beyond the checkpoint's cursor are still valid: the crash may have
landed between record durability and checkpoint publication, and replaying
them avoids recomputing already-durable contributions.  If the genesis does not
match, the journal is discarded and the step is recomputed -- never mixed.

Boundary mode persists only (5).  A crash mid-step loses that step; it is
recomputed in full.  That is the deliberate baseline for measuring recovery
cost.  A crash between (4) and (5) is harmless in either mode: the same base
and the same journal reproduce the same optimizer update bit for bit.
"""

from __future__ import annotations

import io
import json
import multiprocessing as mp
import os
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .checkpoint import Checkpoint, CheckpointError, CheckpointStore, tensor_identity
from .config import RunConfig, TrainConfig
from .data import MnistData
from .inmemory import NullJournal
from .journal import Journal, expected_global_start, journal_genesis
from .model import build_model, param_dict


class InjectedCrash(RuntimeError):
    """Emulates an abrupt process death at a precise point."""


@dataclass
class CrashPlan:
    at_step: int = -1
    at_micro_idx: int = -1  # crash after committing this index; -1 = step boundary
    after_object_before_head: bool = False
    enabled: bool = False

    @classmethod
    def from_config(cls, rc: RunConfig) -> "CrashPlan":
        if rc.crash_at_step < 0:
            return cls()
        return cls(
            at_step=rc.crash_at_step,
            at_micro_idx=rc.crash_at_idx,
            after_object_before_head=rc.crash_after_object,
            enabled=True,
        )

    def matches_micro(self, step: int, micro_idx: int) -> bool:
        return (
            self.enabled
            and self.at_micro_idx >= 0
            and self.at_step == step
            and self.at_micro_idx == micro_idx
        )

    def matches_boundary(self, completed_step: int) -> bool:
        return self.enabled and self.at_micro_idx < 0 and completed_step == self.at_step

    def target_cursor(self) -> tuple[int, int, bool] | None:
        """Checkpoint cursor a crash leaves behind, unchanged if any.

        A micro crash at index i leaves the *in-memory* cursor at (step, i+1)
        uncommitted; a boundary crash leaves (step+1, 0) committed.  A publish
        fault fires on the save that would have published that cursor.
        """
        if not self.enabled:
            return None
        if self.at_micro_idx < 0:
            return (self.at_step + 1, 0, True)
        return (self.at_step, self.at_micro_idx + 1, False)


# ---------------------------------------------------------------------------
# Stage 1: stateless micro-batch computation (inline or in a worker process)
# ---------------------------------------------------------------------------
def micro_compute(cfg: TrainConfig, data: MnistData, model, step: int, micro_idx: int):
    g0 = expected_global_start(step, micro_idx, cfg.n_micro, cfg.micro_batch)
    x = torch.from_numpy(data.slice_of(g0, cfg.micro_batch))
    y = torch.from_numpy(data.slice_labels(g0, cfg.micro_batch))
    data_hash = data.stats_for(g0, cfg.micro_batch)
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    scale = cfg.micro_batch / cfg.step_batch
    grads = {
        name: p.grad.detach().clone().mul_(scale)
        for name, p in model.named_parameters()
    }
    return g0, cfg.micro_batch, data_hash, float(loss.detach()), grads


def _worker_loop(conn, cfg: TrainConfig, params_blob: bytes) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)
    model = build_model(cfg.model_seed)
    data = MnistData(cfg.data_path, seed=cfg.data_seed, limit_train=cfg.limit_train)

    def set_params(blob: bytes) -> None:
        params = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
        with torch.no_grad():
            for name, p in model.named_parameters():
                p.copy_(params[name])

    set_params(params_blob)
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg is None:
            return
        kind = msg[0]
        if kind == "params":
            set_params(msg[1])
            conn.send(("ok",))
        elif kind == "compute":
            req_id, step, micro_idx = msg[1:]
            try:
                conn.send(
                    ("result", req_id, step, micro_idx,
                     micro_compute(cfg, data, model, step, micro_idx))
                )
            except Exception as exc:  # pragma: no cover - surfaced in parent
                import traceback

                conn.send(("error", req_id, repr(exc), traceback.format_exc()))


class WorkerPool:
    """Stateless pool; construction spawns one process per worker."""

    def __init__(self, cfg: TrainConfig, params: dict[str, torch.Tensor], n: int):
        self.n = int(n)
        self.procs: list[Any] = []
        self.conns: list[Any] = []
        self.inflight: list[tuple[int, Any, int, int]] = []
        self._rr = 0
        self.closed = False
        if self.n <= 0:
            return
        ctx = mp.get_context("fork")
        blob = _param_blob(params)
        for _ in range(self.n):
            parent, child = ctx.Pipe(duplex=True)
            proc = ctx.Process(target=_worker_loop, args=(child, cfg, blob), daemon=True)
            proc.start()
            child.close()
            self.procs.append(proc)
            self.conns.append(parent)

    def broadcast_params(self, params: dict[str, torch.Tensor]) -> None:
        if not self.conns:
            return
        blob = _param_blob(params)
        for c in self.conns:
            c.send(("params", blob))
        for c in self.conns:
            assert c.recv()[0] == "ok"

    def submit(self, step: int, micro_idx: int, rid: int) -> None:
        c = self.conns[self._rr % len(self.conns)]
        self._rr += 1
        c.send(("compute", rid, step, micro_idx))
        self.inflight.append((rid, c, step, micro_idx))

    def drain_first(self):
        rid, conn, step, micro_idx = self.inflight.pop(0)
        msg = conn.recv()
        if msg[0] != "result":
            raise RuntimeError(f"worker failed: {msg[2]}\n{msg[3]}")
        got_rid, g_step, g_micro, result = msg[1:]
        if got_rid != rid or g_step != step or g_micro != micro_idx:
            raise RuntimeError("worker replied with mismatched request identity")
        return result

    @property
    def pending(self) -> int:
        return len(self.inflight)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for c in self.conns:
            try:
                c.send(None)
            except (BrokenPipeError, OSError, EOFError):
                pass
            c.close()
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)

    close_discard = close


def _lost_contributions(
    published: tuple[int, int],
    step: int,
    micro_idx: int,
    n_micro: int,
) -> int:
    """Committed micro-batches a resumed run has to redo.

    Counting committed contributions in ``[resumed cursor, published cursor)``.
    The published cursor may sit at a *committed* boundary ``(s+1, 0)``, which is
    the same applied state as ``(s, n_micro)``; normalise it.
    """
    pub = published[0] * n_micro + published[1]
    cur = step * n_micro + micro_idx
    return max(0, pub - cur)


def _param_blob(params: dict[str, torch.Tensor]) -> bytes:
    buf = io.BytesIO()
    torch.save({k: v.detach().to("cpu").clone() for k, v in params.items()}, buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Bookkeeping
# ---------------------------------------------------------------------------
@dataclass
class RunStats:
    mode: str = ""
    step: int = 0
    micro_fed: int = 0  # contributions delivered by stage 1 and consumed by stage 2
    micro_wasted: int = 0  # stage-1 work thrown away: in flight at a crash, or
    # boundary-mode deltas applied to an ephemeral in-memory accumulator
    micro_committed: int = 0  # contributions applied to parameters (incl. replay)
    micro_replayed: int = 0  # recovered from journal without recomputing
    micro_recomputed: int = 0  # delivered work that a crash forced to be delivered again
    micro_duplicate: int = 0  # committed twice -- must stay 0
    resumed: bool = False
    resume_step: int = 0
    resume_micro_idx: int = 0
    resume_to_micro_idx: int = 0  # cursor after journal replay
    resume_source: str = "none"
    load_seconds: float = 0.0
    checkpoint_saves: int = 0
    midstep_saves: int = 0
    checkpoint_bytes: int = 0
    checkpoint_seconds: float = 0.0
    train_seconds: float = 0.0
    crashes: int = 0
    worker_spawns: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != "events"}


# ---------------------------------------------------------------------------
# Stage 2: committer / trainer
# ---------------------------------------------------------------------------
class Trainer:
    def __init__(
        self,
        rc: RunConfig,
        *,
        data: MnistData | None = None,
        durability: str | None = None,
    ):
        self.rc = rc
        self.cfg = rc.train
        self.fp = self.cfg.fingerprint()
        self.run_dir = Path(rc.run_dir)
        self.ckpt_root = self.run_dir / "ckpt" / self.fp
        self.journal_mode = rc.mode == "journal"
        self.store = CheckpointStore(
            self.ckpt_root,
            self.fp,
            allow_midstep=self.journal_mode,
            durability=durability or rc.commit_durability,
        )
        self.data = data or MnistData(
            self.cfg.data_path, seed=self.cfg.data_seed, limit_train=self.cfg.limit_train
        )
        self.stats = RunStats(mode=rc.mode)
        self.crash = CrashPlan.from_config(rc)
        self.pool: WorkerPool | None = None
        # Single-threaded matmuls in *both* stages: worker count must never
        # change the numerics of an individual micro-batch.
        torch.set_num_threads(1)
        self._t0 = time.perf_counter()

    # ---- event log ---------------------------------------------------
    def _event(self, kind: str, **kw) -> None:
        rec = {"t": round(time.perf_counter() - self._t0, 4), "kind": kind}
        rec.update(kw)
        self.stats.events.append(rec)

    def write_events(self) -> None:
        with (self.run_dir / "events.jsonl").open("w") as fh:
            for e in self.stats.events:
                fh.write(json.dumps(e, sort_keys=True) + "\n")
        mark = {
            "fingerprint": self.fp,
            "mode": self.rc.mode,
            "workers": self.rc.workers,
            "finished_step": self.stats.step,
            "complete": self.stats.step >= self.cfg.total_steps,
            "crashes": self.stats.crashes,
            "stats": self.stats.to_dict(),
        }
        tmp = self.run_dir / "RUN.DONE.tmp"
        tmp.write_text(json.dumps(mark, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, self.run_dir / "RUN.DONE")

    # ---- crash injection ---------------------------------------------
    def _fault_after_object(self, cp) -> None:
        if not (self.crash.enabled and self.crash.after_object_before_head):
            return
        if (cp.step, cp.micro_idx, cp.step_committed) != self.crash.target_cursor():
            return
        self._event("injected_crash", where="after_object_before_head",
                    step=cp.step, micro_idx=cp.micro_idx, committed=cp.step_committed)
        raise InjectedCrash("crash between object write and HEAD replace")

    def _crash(self, where: str, *, step: int, micro_idx: int, committed: bool) -> None:
        self.stats.crashes += 1
        self._event("injected_crash", where=where, step=step, micro_idx=micro_idx,
                    committed=committed)
        raise InjectedCrash(f"{where} (step={step}, micro={micro_idx})")

    # ---- main entry ----------------------------------------------------
    def run(self) -> RunStats:
        t_start = time.perf_counter()
        self.rc.save_snapshot(self.run_dir / "run_config.json")
        self.store.prune_tmp()

        model = build_model(self.cfg.model_seed)
        momentum = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
        step, micro_idx, acc = 0, 0, None
        base_identity = tensor_identity(param_dict(model))
        journal = None

        cp, info = self.store.load(self.cfg)
        self.stats.load_seconds = info["seconds"]
        self.stats.resume_source = info["source"]

        if cp is None:
            self._event("fresh_start", fingerprint=self.fp)
        else:
            self._adopt(cp, info, model)
            step, micro_idx, base_identity = cp.step, cp.micro_idx, cp.base_identity
            momentum = {k: v.clone() for k, v in cp.momentum.items()}
            self.stats.resumed = True
            self.stats.resume_step = step
            self.stats.resume_micro_idx = micro_idx

            # Durably *published* work can exceed the rollback point.  Any
            # committed contribution beyond it was applied before the crash but
            # is not represented in this checkpoint, so it is lost work -- and
            # it must stop being counted as durable before the step continues.
            published = self.store.latest_cursor()
            if published is not None and published > (step, micro_idx):
                lost = _lost_contributions(published, step, micro_idx, self.cfg.n_micro)
                self.stats.micro_wasted += lost
                self.stats.micro_recomputed += lost
                self._event("rolled_back_published_work", published=list(published),
                            resumed_at=[step, micro_idx], lost_contributions=lost)

            existing = self._open_journal(step, base_identity) if self.journal_mode else None
            if existing is not None:
                acc, journal, cursor = self._replay(existing, cp)
                micro_idx = cursor
                self.stats.resume_to_micro_idx = cursor
            elif not cp.step_committed:
                raise CheckpointError(
                    "resumed a mid-step checkpoint but no replayable journal exists"
                )
            else:
                acc = None
                micro_idx = 0

        if step >= self.cfg.total_steps:
            self.stats.checkpoint_saves = self.store.saves
            self.stats.midstep_saves = self.store.midstep_saves
            self.stats.checkpoint_bytes = self.store.checkpoint_bytes()
            self.stats.checkpoint_seconds = self.store.save_seconds
            self.stats.train_seconds = time.perf_counter() - t_start
            self.write_events()
            return self.stats

        self._spawn_pool(model)
        try:
            self._train(model, momentum, step, micro_idx, base_identity, acc, journal)
        finally:
            if self.pool is not None:
                self.pool.close()
            self.stats.checkpoint_saves = self.store.saves
            self.stats.midstep_saves = self.store.midstep_saves
            self.stats.checkpoint_bytes = self.store.checkpoint_bytes()
            self.stats.checkpoint_seconds = self.store.save_seconds
            self.stats.train_seconds = time.perf_counter() - t_start
            self.write_events()
        return self.stats

    def _spawn_pool(self, model) -> None:
        self.pool = WorkerPool(self.cfg, param_dict(model), self.rc.workers)
        self.stats.worker_spawns = self.pool.n

    def _adopt(self, cp: Checkpoint, info: dict, model) -> None:
        for name, p in model.named_parameters():
            p.data.copy_(cp.params[name])
        self._event(
            "resume",
            source=info["source"],
            step=cp.step,
            micro_idx=cp.micro_idx,
            committed=cp.step_committed,
            load_seconds=round(info["seconds"], 5),
            head_error=info.get("error"),
            scan_error=info.get("scan_error"),
        )

    def _journal_path(self, step: int) -> Path:
        return self.ckpt_root / f"step-{step:04d}.journal"

    def _open_journal(self, step: int, base_identity: str) -> Journal | None:
        """Open an existing on-disk journal; None if absent or unusable."""
        path = self._journal_path(step)
        if not path.exists():
            return None
        journal = Journal(path, step=step, genesis=journal_genesis(base_identity, step))
        journal.open(resume=True)
        records = journal.records()
        if not records:
            journal.close()
            return None
        return journal

    def _replay(self, journal: Journal, cp: Checkpoint) -> tuple[dict, Journal, int]:
        """Validate, replay, and prove the accumulator matches the checkpoint.

        The journal is authoritative for what was *durably applied*.  It may
        legitimately hold more records than the checkpoint's ``micro_idx``:
        the crash can land after the journal record (1) but before the mid-step
        checkpoint (3).  We therefore
          * require at least ``cp.micro_idx`` records,
          * assert that the first ``cp.micro_idx`` records replay to exactly the
            stored accumulator, and
          * resume from *all* records, so nothing durable is recomputed.
        """
        try:
            contributions = journal.validate(
                micro_batches=self.cfg.n_micro,
                micro_batch=self.cfg.micro_batch,
                data=self.data,
                params=cp.params,
            )
        except Exception:
            journal.close()
            raise

        if not cp.step_committed:
            if len(contributions) < cp.micro_idx:
                journal.close()
                raise CheckpointError(
                    f"journal has {len(contributions)} contributions but the checkpoint "
                    f"claims micro_idx={cp.micro_idx}; refusing to guess"
                )
            prefix = journal.replayed_accumulator(contributions[: cp.micro_idx], cp.params)
            for k in prefix:
                if not torch.equal(prefix[k], cp.grad_acc[k]):
                    journal.close()
                    raise CheckpointError(
                        f"replayed accumulator for {k!r} disagrees with the mid-step checkpoint"
                    )

        replayed = journal.replayed_accumulator(contributions, cp.params)
        self.stats.micro_replayed = len(contributions)
        self.stats.micro_committed += len(contributions)
        self._event(
            "journal_replayed",
            records=len(contributions),
            checkpoint_cursor=cp.micro_idx,
            exact_prefix_match=True,
        )
        return replayed, journal, len(contributions)

    # ---- training loop -------------------------------------------------
    def _train(self, model, momentum, step, micro_idx, base_identity, acc, journal):
        cfg = self.cfg
        while step < cfg.total_steps:
            if journal is None:
                # Entering a step at micro 0.  Params/momentum are the base.
                base_identity = tensor_identity(param_dict(model))
                if not self.store.has_object(step, 0, committed=True):
                    # Publish the base BEFORE any journal record exists, so every
                    # record is anchored to a durable, identical base.
                    self._save_boundary(model, momentum, step, reason="step_base")
                acc = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
                if self.journal_mode:
                    journal = Journal(
                        self._journal_path(step),
                        step=step,
                        genesis=journal_genesis(base_identity, step),
                    )
                    journal.open(resume=False)  # fresh step, truncate stale records
                else:
                    journal = NullJournal()
                self.pool.broadcast_params(param_dict(model))
                self._event("step_started", step=step, base=base_identity[:16])
            else:
                self._event("step_continued", step=step, micro_idx=micro_idx)

            while micro_idx < cfg.n_micro:
                this_idx = micro_idx
                g0, count, data_hash, loss, grads = self._next_contribution(
                    model, step, this_idx, cfg
                )
                # `micro_fed` counts *delivered* contributions only; a request
                # still in flight when the crash hits is counted as discarded,
                # never as fed.
                self.stats.micro_fed += 1

                # (1) append the journal record.  With commit_group=1 the record
                # is fsynced immediately; otherwise it joins a group that is
                # synced once, before the first checkpoint describing it.
                journal.commit(
                    micro_idx=this_idx,
                    global_start=g0,
                    count=count,
                    data_hash=data_hash,
                    loss=loss,
                    delta=grads,
                    micro_batches=cfg.n_micro,
                    micro_batch=cfg.micro_batch,
                    durability=self.store.durability if self.rc.commit_group == 1 else "none",
                )
                for k in acc:
                    acc[k].add_(grads[k])
                self.stats.micro_committed += 1
                micro_idx = this_idx + 1
                self._event("micro_committed", step=step, micro_idx=micro_idx)

                if self.crash.matches_micro(step, this_idx):
                    # Work that is certainly thrown away: requests still in
                    # flight were never delivered.  In boundary mode every
                    # applied contribution of the step also dies with the
                    # process, because there is no journal for it.
                    #
                    # Journal mode's applied contributions are recoverable up to
                    # what actually reached disk: a simulated (exception) crash
                    # leaves appended-but-unsynced pages readable, and a real
                    # power loss truncates at the last fsynced group boundary.
                    # The resumed run reports what it replayed, so lost work is
                    # measured there rather than guessed here.
                    wasted = self.pool.pending
                    if not self.journal_mode:
                        wasted += micro_idx
                        self.stats.micro_recomputed += micro_idx
                    if wasted:
                        self.stats.micro_wasted += wasted
                    self.pool.close_discard()
                    self._crash("after_micro_commit", step=step, micro_idx=micro_idx,
                                committed=False)

                # (2/3) Close out a durability group: sync every record in it,
                # then persist the accumulator it describes.  Boundaries fall
                # on micro_idx counts that are multiples of commit_group, so a
                # checkpoint never precedes the durability of its records.
                if (
                    self.journal_mode
                    and micro_idx < cfg.n_micro
                    and micro_idx % self.rc.commit_group == 0
                ):
                    journal.flush(self.store.durability)
                    self._save_midstep(model, momentum, acc, step, micro_idx, base_identity)

            # Any residual un-synced records must be durable before the
            # committed boundary checkpoint (and before the optimizer update can
            # be mistaken for durable work).  Boundary mode has no journal.
            if self.journal_mode:
                journal.flush(self.store.durability)

            # (4) optimizer update from the accumulator.
            self._apply_optimizer(model, momentum, acc)
            journal.close()
            journal = None
            next_step = step + 1
            if self.crash.matches_boundary(step):
                self._crash("after_optimizer_update", step=next_step, micro_idx=0,
                            committed=True)
            # (5) commit the new base and make it durable for the next step.
            self._save_boundary(model, momentum, next_step, reason="step_commit")
            if self.pool.n:
                self.pool.broadcast_params(param_dict(model))
            self._event("step_committed", step=next_step)
            step, micro_idx, acc = next_step, 0, None
            self.stats.step = step

        self._event("training_complete", steps=step)

    def _next_contribution(self, model, step, micro_idx, cfg):
        """Contribution for one micro-batch, inline or pipelined through workers."""
        if self.pool.n == 0:
            return micro_compute(cfg, self.data, model, step, micro_idx)
        next_submit = micro_idx + self.pool.pending
        while self.pool.pending < self.pool.n and next_submit < cfg.n_micro:
            self.pool.submit(step, next_submit, next_submit)
            next_submit += 1
        return self.pool.drain_first()

    # ---- checkpoint helpers --------------------------------------------
    def _boundary_cp(self, model, momentum, at_step: int) -> Checkpoint:
        params = param_dict(model)
        return Checkpoint(
            train_fingerprint=self.fp,
            step=at_step,
            micro_idx=0,
            step_committed=True,
            global_pos=expected_global_start(at_step, 0, self.cfg.n_micro, self.cfg.micro_batch),
            params=params,
            momentum={k: v.clone() for k, v in momentum.items()},
            model_seed=self.cfg.model_seed,
            micro_batches=self.cfg.n_micro,
            base_identity=tensor_identity(params),
            kind="boundary",
            created=time.time(),
        )

    def _save_boundary(self, model, momentum, at_step: int, *, reason: str) -> None:
        cp = self._boundary_cp(model, momentum, at_step)
        self.store.save(cp, fault_after_object=self._fault_after_object)
        self._event("boundary_saved", checkpoint_step=at_step, reason=reason)

    def _save_midstep(self, model, momentum, acc, step, micro_idx, base_identity) -> None:
        cp = Checkpoint(
            train_fingerprint=self.fp,
            step=step,
            micro_idx=micro_idx,
            step_committed=False,
            global_pos=expected_global_start(step, micro_idx, self.cfg.n_micro, self.cfg.micro_batch),
            params=param_dict(model),
            momentum={k: v.clone() for k, v in momentum.items()},
            grad_acc={k: v.clone() for k, v in acc.items()},
            model_seed=self.cfg.model_seed,
            micro_batches=self.cfg.n_micro,
            base_identity=base_identity,
            kind="midstep",
            created=time.time(),
        )
        self.store.save(cp, fault_after_object=self._fault_after_object)
        self._event("midstep_saved", step=step, micro_idx=micro_idx)

    def _apply_optimizer(self, model, momentum, acc) -> None:
        cfg = self.cfg
        with torch.no_grad():
            for name, p in model.named_parameters():
                buf = momentum[name]
                buf.mul_(cfg.momentum).add_(acc[name])
                p.add_(buf, alpha=-cfg.lr)
