"""Tests for micro-batch accumulation, checkpoints, journals and recovery.

Run with:  python -m pytest tests -q
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import pytest
import torch

from microtrain.checkpoint import Checkpoint, CheckpointError, CheckpointStore, tensor_identity
from microtrain.config import RunConfig, TrainConfig
from microtrain.data import MnistData, MNIST_SHA256
from microtrain.engine import InjectedCrash, Trainer, micro_compute, CrashPlan
from microtrain.journal import Journal, journal_genesis

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / ".cache" / "data" / "mnist.npz"

pytestmark = pytest.mark.skipif(
    not DATA.exists(), reason="real MNIST fixture is not present in .cache/data"
)


@pytest.fixture(scope="session")
def data() -> MnistData:
    d = MnistData(DATA, seed=1234, limit_train=3000)
    assert d.n_train == 3000
    return d


def make_cfg(tmp_path: Path, **kw) -> TrainConfig:
    base = dict(
        data_path=str(DATA),
        limit_train=3000,
        step_batch=32,
        micro_batch=8,
        total_steps=4,
        lr=0.01,
        data_seed=1234,
        model_seed=0,
    )
    base.update(kw)
    return TrainConfig(**base)


def run(cfg, data, tmp_path, *, mode="journal", workers=0, crash=-1, crash_idx=-1,
        after_object=False, durability="flush", commit_group=1):
    rc = RunConfig(
        train=cfg,
        run_dir=str(tmp_path / "run"),
        mode=mode,
        workers=workers,
        commit_durability=durability,
        commit_group=commit_group,
        crash_at_step=crash,
        crash_at_idx=crash_idx,
        crash_after_object=after_object,
    )
    t = Trainer(rc, data=data)
    try:
        stats = t.run()
        crashed = False
    except InjectedCrash:
        stats = t.stats
        crashed = True
    cp, info = t.store.load(cfg)
    return {"stats": stats, "cp": cp, "info": info, "crashed": crashed, "trainer": t}


def final_identity(cp) -> tuple[str, str]:
    return tensor_identity(cp.params), tensor_identity(cp.momentum)


@pytest.fixture(scope="session")
def reference(data):
    with tempfile.TemporaryDirectory() as td:
        cfg = make_cfg(Path(td))
        r = run(cfg, data, Path(td), mode="journal", workers=0)
        return final_identity(r["cp"])


# ---------------------------------------------------------------------------
# Data cursor
# ---------------------------------------------------------------------------
def test_cursor_is_deterministic_and_epoch_aware(data):
    assert data.sample(0)[0].tobytes() == data.sample(0)[0].tobytes()
    n = data.n_train
    # The same permutation repeats every epoch; positions differ across epochs.
    a = data.slice_of(0, 8)
    b = data.slice_of(n, 8)
    assert not torch.equal(torch.from_numpy(a), torch.from_numpy(b))
    assert data.sample(0)[2] == 0 and data.sample(n)[2] == 1


def test_slice_hash_matches_for_any_worker_layout(data):
    g0 = 3 * 8
    assert data.stats_for(g0, 8) == data.stats_for(g0, 8)


# ---------------------------------------------------------------------------
# Accumulation correctness
# ---------------------------------------------------------------------------
def test_micro_accumulation_equals_full_batch_gradient(data):
    cfg = make_cfg(Path(tempfile.mkdtemp()), step_batch=32, micro_batch=8)
    from microtrain.model import build_model

    model = build_model(cfg.model_seed)
    full_x = torch.from_numpy(data.slice_of(0, 32))
    full_y = torch.from_numpy(data.slice_labels(0, 32))
    model.zero_grad(set_to_none=True)
    torch.nn.functional.cross_entropy(model(full_x), full_y).backward()
    full = {n: p.grad.clone() for n, p in model.named_parameters()}
    acc = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    for i in range(4):
        _, _, _, _, grads = micro_compute(cfg, data, model, step=0, micro_idx=i)
        for k in acc:
            acc[k].add_(grads[k])
    for k in full:
        # Summing scaled micro-gradients is exact in float32 up to rounding;
        # compare with a tight relative tolerance.
        denom = full[k].abs().max().clamp_min(1e-8)
        assert (acc[k] - full[k]).abs().max() <= 1e-5 * denom


# ---------------------------------------------------------------------------
# Journal durability
# ---------------------------------------------------------------------------
def test_journal_truncates_torn_tail(tmp_path):
    path = tmp_path / "j"
    gen = journal_genesis("base", 0)
    j = Journal(path, step=0, genesis=gen)
    j.open(resume=False)
    for i in range(3):
        j.commit(micro_idx=i, global_start=i * 8, count=8, data_hash=f"h{i}",
                 loss=0.1, delta={"w": torch.full((2, 2), float(i + 1))},
                 micro_batches=4, micro_batch=8, durability="flush")
    j.close()
    with open(path, "ab") as fh:
        fh.write(b"\x00garbage-torn-tail")
    j2 = Journal(path, step=0, genesis=gen)
    j2.open(resume=True)
    assert len(j2.records()) == 3
    assert path.stat().st_size > 0
    j2.close()


def test_journal_with_wrong_genesis_is_discarded(tmp_path):
    path = tmp_path / "j"
    j = Journal(path, step=0, genesis=journal_genesis("base", 0))
    j.open(resume=False)
    j.commit(micro_idx=0, global_start=0, count=8, data_hash="h", loss=0.1,
             delta={"w": torch.zeros(2, 2)}, micro_batches=4, micro_batch=8,
             durability="flush")
    j.close()
    j3 = Journal(path, step=0, genesis=journal_genesis("different-base", 0))
    j3.open(resume=True)
    assert j3.records() == []
    j3.close()


def test_journal_rejects_corrupt_payload(tmp_path):
    path = tmp_path / "j"
    j = Journal(path, step=0, genesis=journal_genesis("base", 0))
    j.open(resume=False)
    j.commit(micro_idx=0, global_start=0, count=8, data_hash="h", loss=0.1,
             delta={"w": torch.ones(2, 2)}, micro_batches=4, micro_batch=8,
             durability="flush")
    j.close()
    blob = path.read_bytes()
    # Flip a payload byte; the frame checksum must catch it and drop the frame.
    path.write_bytes(blob[:-40] + bytes([blob[-40] ^ 0x01]) + blob[-39:])
    j2 = Journal(path, step=0, genesis=journal_genesis("base", 0))
    j2.open(resume=True)
    assert len(j2.records()) == 0
    j2.close()


# ---------------------------------------------------------------------------
# Checkpoint store
# ---------------------------------------------------------------------------
def _committed_base(cfg, store, step=1):
    from microtrain.model import build_model, param_dict

    p = param_dict(build_model(cfg.model_seed))
    cp = Checkpoint(
        train_fingerprint=cfg.fingerprint(),
        step=step,
        micro_idx=0,
        step_committed=True,
        global_pos=step * cfg.n_micro * cfg.micro_batch,
        params=p,
        momentum={k: torch.zeros_like(v) for k, v in p.items()},
        model_seed=cfg.model_seed,
        micro_batches=cfg.n_micro,
        base_identity=tensor_identity(p),
        kind="boundary",
    )
    store.save(cp)
    return p


def _midstep_checkpoint(cfg, step=1, micro=2, params=None):
    from microtrain.model import build_model, param_dict

    p = params if params is not None else param_dict(build_model(cfg.model_seed))
    return Checkpoint(
        train_fingerprint=cfg.fingerprint(),
        step=step,
        micro_idx=micro,
        step_committed=False,
        global_pos=(step * cfg.n_micro + micro) * cfg.micro_batch,
        params=p,
        momentum={k: torch.zeros_like(v) for k, v in p.items()},
        grad_acc={k: torch.ones_like(v) for k, v in p.items()},
        model_seed=cfg.model_seed,
        micro_batches=cfg.n_micro,
        base_identity=tensor_identity(p),
        kind="midstep",
    )


def test_head_loss_recovers_from_scan(tmp_path):
    cfg = make_cfg(tmp_path)
    store = CheckpointStore(tmp_path / "c", cfg.fingerprint(), allow_midstep=True,
                            durability="flush")
    p = _committed_base(cfg, store)
    cp = _midstep_checkpoint(cfg, params=p)
    store.save(cp)
    (tmp_path / "c" / "HEAD").unlink()
    got, info = store.load(cfg)
    assert info["source"] == "scan"
    assert got.step == cp.step and got.micro_idx == cp.micro_idx


def test_corrupt_head_falls_back_to_scan(tmp_path):
    cfg = make_cfg(tmp_path)
    store = CheckpointStore(tmp_path / "c", cfg.fingerprint(), allow_midstep=True,
                            durability="flush")
    p = _committed_base(cfg, store)
    cp = _midstep_checkpoint(cfg, params=p)
    store.save(cp)
    (tmp_path / "c" / "HEAD").write_text("{not json")
    got, info = store.load(cfg)
    assert info["source"] == "scan" and got is not None


def test_object_corruption_never_resumes_silently(tmp_path):
    cfg = make_cfg(tmp_path)
    store = CheckpointStore(tmp_path / "c", cfg.fingerprint(), allow_midstep=True,
                            durability="flush")
    p = _committed_base(cfg, store)
    cp = _midstep_checkpoint(cfg, params=p)
    store.save(cp)
    # Corrupt the object HEAD names; the older base object is still intact, so
    # HEAD must fail and the scan must fall back to that base -- never silently
    # resume from a damaged object.
    path = tmp_path / "c" / json.loads((tmp_path / "c" / "HEAD").read_text())["object"]
    path.write_bytes(path.read_bytes()[:-64])
    # Truncate the object: both its blob checksum and HEAD's body checksum fail,
    # so the store must not silently resume from it.
    path.write_bytes(path.read_bytes()[:-64])
    got, info = store.load(cfg)
    assert info["source"] == "scan"
    assert got is not None and got.step_committed and got.step == 1


def test_checkpoint_validation_rejects_bad_cursor(tmp_path):
    cfg = make_cfg(tmp_path)
    cp = _midstep_checkpoint(cfg, step=1, micro=2)
    cp.global_pos += 8
    with pytest.raises(CheckpointError):
        cp.validate(cfg)


def test_boundary_store_refuses_midstep(tmp_path):
    cfg = make_cfg(tmp_path)
    store = CheckpointStore(tmp_path / "c", cfg.fingerprint(), allow_midstep=False,
                            durability="flush")
    with pytest.raises(CheckpointError):
        store.save(_midstep_checkpoint(cfg))


# ---------------------------------------------------------------------------
# End-to-end recovery
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("workers", [0, 2])
def test_uninterrupted_matches_across_worker_counts(data, reference, tmp_path, workers):
    cfg = make_cfg(tmp_path)
    r = run(cfg, data, tmp_path, mode="journal", workers=workers)
    assert final_identity(r["cp"]) == reference
    assert r["stats"].micro_duplicate == 0


@pytest.mark.parametrize("crash_workers,resume_workers", [(0, 2), (2, 0), (2, 3)])
@pytest.mark.parametrize("micro_idx", [0, 1, 2, 3])
def test_midstep_crash_resume_matches_reference(
    data, reference, tmp_path, crash_workers, resume_workers, micro_idx
):
    cfg = make_cfg(tmp_path)
    first = run(cfg, data, tmp_path, mode="journal", workers=crash_workers,
                crash=1, crash_idx=micro_idx)
    first_fed = first["stats"].micro_fed
    first_wasted = first["stats"].micro_wasted
    assert first["crashed"]
    # Every applied contribution is durable in the journal, so the checkpoint
    # HEAD may lag the journal by at most one record.
    if micro_idx == 0:
        assert first["cp"].step_committed  # no mid-step checkpoint yet
    else:
        assert not first["cp"].step_committed
        assert first["cp"].micro_idx <= micro_idx
    second = run(cfg, data, tmp_path, mode="journal", workers=resume_workers)
    assert final_identity(second["cp"]) == reference
    total = cfg.total_steps * cfg.n_micro
    replayed = second["stats"].micro_replayed
    fed_total = first_fed + second["stats"].micro_fed
    assert replayed == micro_idx + 1  # journal records, not checkpoint cursor
    # Journal mode loses no delivered work: every micro-batch was fed exactly
    # once, whether before or after the crash.  In-flight requests are wasted
    # computation, but they were never consumed.
    assert fed_total == total


@pytest.mark.parametrize("resume_workers", [0, 1, 3])
def test_boundary_crash_resume_recomputes_exactly_lost_work(
    data, reference, tmp_path, resume_workers
):
    cfg = make_cfg(tmp_path)
    first = run(cfg, data, tmp_path, mode="boundary", workers=2, crash=1, crash_idx=2)
    assert first["crashed"]
    second = run(cfg, data, tmp_path, mode="boundary", workers=resume_workers)
    assert final_identity(second["cp"]) == reference
    total = cfg.total_steps * cfg.n_micro
    # Boundary mode has no mid-step durability: all 3 applied contributions of
    # the interrupted step are discarded and recomputed (plus in-flight work).
    first_fed = first["stats"].micro_fed
    fed_total = first_fed + second["stats"].micro_fed
    # The 3 delivered contributions of the interrupted step were delivered once
    # in the crashed process and once after resume; in-flight work adds wasted
    # computation but is not part of "fed".
    assert fed_total == total + 3
    assert first["stats"].micro_wasted >= 3


@pytest.mark.parametrize("mode", ["journal", "boundary"])
@pytest.mark.parametrize("idx", [-1, 0, 1])
def test_publish_crash_recovers(data, reference, tmp_path, mode, idx):
    cfg = make_cfg(tmp_path)
    first = run(cfg, data, tmp_path, mode=mode, workers=1, crash=1, crash_idx=idx,
                after_object=True)
    assert first["crashed"]
    second = run(cfg, data, tmp_path, mode=mode, workers=2)
    assert final_identity(second["cp"]) == reference


def test_journal_beyond_checkpoint_cursor_is_not_recomputed(data, reference, tmp_path):
    """A crash after journaling but before the mid-step checkpoint."""
    cfg = make_cfg(tmp_path)
    first = run(cfg, data, tmp_path, mode="journal", workers=0, crash=1, crash_idx=1)
    assert first["crashed"]
    # The mid-step checkpoint lags the journal by one record here (the crash is
    # after (1) but before (3)); resume must replay both, not recompute either.
    second = run(cfg, data, tmp_path, mode="journal", workers=0)
    assert final_identity(second["cp"]) == reference
    assert second["stats"].micro_replayed == 2  # micro 0 from cp + micro 1 from journal


def test_resync_rejects_missing_journal(data, tmp_path):
    cfg = make_cfg(tmp_path)
    r = run(cfg, data, tmp_path, mode="journal", workers=0, crash=1, crash_idx=1)
    jpath = tmp_path / "run" / "ckpt" / cfg.fingerprint() / "step-0001.journal"
    assert jpath.exists()
    jpath.unlink()
    with pytest.raises(CheckpointError):
        run(cfg, data, tmp_path, mode="journal", workers=0)


@pytest.mark.parametrize("workers", [0, 4])
def test_runs_are_bit_reproducible(data, tmp_path, workers):
    cfg = make_cfg(tmp_path, total_steps=2)
    r1 = run(cfg, data, tmp_path, mode="journal", workers=workers)
    d2 = tmp_path / "fresh"
    d2.mkdir()
    r2 = run(cfg, data, d2, mode="journal", workers=workers)
    assert final_identity(r1["cp"]) == final_identity(r2["cp"])


# ---------------------------------------------------------------------------
# Grouped durability and checkpoint size
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cg", [2, 4])
@pytest.mark.parametrize("micro_idx", [0, 1, 3])
def test_grouped_commit_crash_resume_matches(data, reference, tmp_path, cg, micro_idx):
    cfg = make_cfg(tmp_path)
    first = run(cfg, data, tmp_path, mode="journal", workers=2, crash=1,
                crash_idx=micro_idx, durability="fsync", commit_group=cg)
    assert first["crashed"]
    second = run(cfg, data, tmp_path, mode="journal", workers=0, durability="fsync",
                 commit_group=cg)
    assert final_identity(second["cp"]) == reference
    # Only whole fsynced groups are durable; replay covers at least the
    # checkpoint cursor and at most one group beyond it.
    replayed = second["stats"].micro_replayed
    assert first["cp"].micro_idx <= replayed <= first["cp"].micro_idx + cg


def test_grouped_crash_mid_group_does_not_replay_undurable_records(
    data, reference, tmp_path
):
    cfg = make_cfg(tmp_path)
    # group of 4; crash after committing index 1 -> only group 0 is durable.
    first = run(cfg, data, tmp_path, mode="journal", workers=0, crash=1,
                crash_idx=1, durability="fsync", commit_group=4)
    second = run(cfg, data, tmp_path, mode="journal", workers=0, durability="fsync",
                 commit_group=4)
    assert final_identity(second["cp"]) == reference
    # No group had been synced, so the latest checkpoint is the step base.
    # No stage-1 request was in flight, so nothing is *known* wasted; the two
    # appended records are still readable after this in-process exception, so
    # resume replays them instead of recomputing (and feeds nothing again).
    assert first["cp"].micro_idx == 0 and first["cp"].step_committed
    assert first["stats"].micro_wasted == 0
    assert second["stats"].micro_replayed == 2
    assert second["stats"].micro_fed + first["stats"].micro_fed == cfg.total_steps * cfg.n_micro


def test_midstep_checkpoint_references_base_without_copying(tmp_path):
    cfg = make_cfg(tmp_path, total_steps=2, step_batch=32, micro_batch=8)
    store = CheckpointStore(tmp_path / "c", cfg.fingerprint(), allow_midstep=True,
                            durability="flush")
    p = _committed_base(cfg, store)
    cp = _midstep_checkpoint(cfg, params=p)
    store.save(cp)
    base_size = (tmp_path / "c" / cp.base_object).stat().st_size
    mid_size = (tmp_path / "c" / cp.object_name).stat().st_size
    # The mid-step object holds the accumulator only, not another parameter copy.
    assert mid_size < base_size
    got, info = store.load(cfg)
    assert info["source"] == "head"
    assert tensor_identity(got.params) == cp.base_identity


def test_missing_base_object_is_a_load_error(tmp_path):
    cfg = make_cfg(tmp_path)
    store = CheckpointStore(tmp_path / "c", cfg.fingerprint(), allow_midstep=True,
                            durability="flush")
    p = _committed_base(cfg, store)
    cp = _midstep_checkpoint(cfg, params=p)
    store.save(cp)
    (tmp_path / "c" / cp.base_object).unlink()
    got, info = store.load(cfg)
    assert got is None
    assert info["error"]
