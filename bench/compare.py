"""Compare checkpoint policies on the same real training run.

Policies measured on identical data, model, LR and step count:

  boundary      persist only committed step boundaries -> a mid-step crash
                recomputes the whole interrupted step
  journal:1     persist the accumulator after every micro-batch, fsync each
                journal record individually
  journal:N     persist every N micro-batches, one fsync per group; the records
                of a group are durable before the checkpoint that describes them

For each policy it reports, as medians over fresh directories:

* uninterrupted wall time (the price you always pay);
* bytes written to the checkpoint directory;
* crash at the middle of a step after micro 3, resume with a different worker
  count: recovery wall time, micro-batches replayed vs re-fed, wasted work;
* final parameter identity, compared against an uninterrupted reference.

The point is not "which is faster" in the abstract: it is the exchange between
the per-step cost of frequent mid-step checkpointing and the redo cost after a
crash.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import tempfile
import time
from pathlib import Path

from microtrain.checkpoint import tensor_identity
from microtrain.config import RunConfig, TrainConfig
from microtrain.data import MnistData, download_mnist
from microtrain.engine import InjectedCrash, Trainer


def _run(cfg, data, run_dir, *, mode, workers, cg, durability, crash=-1, idx=-1):
    rc = RunConfig(
        train=cfg,
        run_dir=str(run_dir),
        mode=mode,
        workers=workers,
        commit_durability=durability,
        commit_group=cg,
        crash_at_step=crash,
        crash_at_idx=idx,
    )
    t = Trainer(rc, data=data)
    t0 = time.perf_counter()
    crashed = False
    try:
        stats = t.run()
    except InjectedCrash:
        crashed = True
        stats = t.stats
    wall = time.perf_counter() - t0
    cp, info = t.store.load(cfg)
    return {
        "stats": stats,
        "wall": wall,
        "crashed": crashed,
        "params": tensor_identity(cp.params) if cp is not None else None,
        "momentum": tensor_identity(cp.momentum) if cp is not None else None,
        "cursor": (cp.step, cp.micro_idx, cp.step_committed) if cp is not None else None,
        "load": info,
    }


def _scratch(kind: str):
    base = Path("/dev/shm/mt-compare") if kind == "tmpfs" else Path(tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(dir=base))


def compare(cfg, *, policies, workers, resume_workers, durability, reps, scratch,
            crash_step, crash_idx) -> dict:
    data = MnistData(cfg.data_path, seed=cfg.data_seed, limit_train=cfg.limit_train)
    ref_dir = _scratch(scratch)
    ref = _run(cfg, data, ref_dir, mode="boundary", workers=0, cg=1,
               durability=durability)
    reference = (ref["params"], ref["momentum"])
    shutil.rmtree(ref_dir, ignore_errors=True)

    rows = []
    for name, mode, cg in policies:
        clean_wall, crash_wall, resume_wall = [], [], []
        sample = None
        for _ in range(reps):
            d = _scratch(scratch)
            clean = _run(cfg, data, d, mode=mode, workers=workers, cg=cg,
                         durability=durability)
            clean_wall.append(clean["wall"])
            shutil.rmtree(d, ignore_errors=True)

            d = _scratch(scratch)
            first = _run(cfg, data, d, mode=mode, workers=workers, cg=cg,
                         durability=durability, crash=crash_step, idx=crash_idx)
            assert first["crashed"], f"{name}: crash did not fire"
            crash_wall.append(first["wall"])
            second = _run(cfg, data, d, mode=mode, workers=resume_workers, cg=cg,
                          durability=durability)
            resume_wall.append(second["wall"])
            s1, s2 = first["stats"], second["stats"]
            sample = {
                "policy": name,
                "mode": mode,
                "commit_group": cg,
                "clean_wall_seconds": statistics.median(clean_wall),
                "crash_wall_seconds": statistics.median(crash_wall),
                "recovery_wall_seconds": statistics.median(resume_wall),
                "checkpoint_bytes": second["stats"].checkpoint_bytes,
                "checkpoint_saves": s2.checkpoint_saves,
                "midstep_saves": s2.midstep_saves,
                "checkpoint_seconds_clean_share": clean["stats"].checkpoint_seconds,
                "resume_from": [s2.resume_step, s2.resume_micro_idx],
                "resumed_to_micro_idx": s2.resume_to_micro_idx,
                "micro_replayed": s2.micro_replayed,
                "micro_fed_total": s1.micro_fed + s2.micro_fed,
                "micro_fed_reference": cfg.total_steps * cfg.n_micro,
                "micro_fed_overhead": s1.micro_fed + s2.micro_fed
                - cfg.total_steps * cfg.n_micro,
                "micro_wasted": s1.micro_wasted + s2.micro_wasted,
                "bit_identical": (second["params"], second["momentum"]) == reference,
                "crashed_checkpoint": first["cursor"],
            }
            shutil.rmtree(d, ignore_errors=True)
        rows.append(sample)

    return {
        "config": {
            "steps": cfg.total_steps,
            "step_batch": cfg.step_batch,
            "micro_batch": cfg.micro_batch,
            "limit_train": cfg.limit_train,
            "lr": cfg.lr,
            "workers": workers,
            "resume_workers": resume_workers,
            "durability": durability,
            "scratch": scratch,
            "crash_point": [crash_step, crash_idx],
            "reps": reps,
        },
        "all_bit_identical": all(r["bit_identical"] for r in rows),
        "rows": rows,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bench_compare")
    ap.add_argument("--data", default=str(Path.home() / ".cache" / "microtrain" / "mnist.npz"))
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--limit-train", type=int, default=20000)
    ap.add_argument("--step-batch", type=int, default=128)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume-workers", type=int, default=2)
    ap.add_argument("--durability", default="fsync")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--scratch", choices=["disk", "tmpfs"], default="disk")
    ap.add_argument("--crash-step", type=int, default=10)
    ap.add_argument("--crash-idx", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    p = Path(a.data)
    if not p.exists():
        download_mnist(p)
    cfg = TrainConfig(
        data_path=str(p), limit_train=a.limit_train, step_batch=a.step_batch,
        micro_batch=a.micro_batch, total_steps=a.steps, lr=a.lr,
    )
    policies = [
        ("boundary", "boundary", 1),
        ("journal:group1", "journal", 1),
        ("journal:group2", "journal", 2),
        ("journal:group4", "journal", 4),
        ("journal:group8", "journal", 8),
    ]
    result = compare(
        cfg, policies=policies, workers=a.workers, resume_workers=a.resume_workers,
        durability=a.durability, reps=a.reps, scratch=a.scratch,
        crash_step=a.crash_step, crash_idx=a.crash_idx,
    )
    text = json.dumps(result, indent=2, sort_keys=True)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0 if result["all_bit_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
