"""Recovery-cost benchmark: continue vs. crash-and-resume at every commit point.

For a fixed training config this runs, in throw-away directories:

* one uninterrupted reference run (final parameters/momentum hash);
* for each ``(mode, crash_point)``: a run that dies at that point, then resumes
  with a *different* worker count, and is compared to the reference.

Crash points:

* ``boundary``  -- after the optimizer update of step k, before its checkpoint;
* ``micro(m)``  -- after committing micro-batch m of step k (before its
  mid-step checkpoint in journal mode, or mid-step in boundary mode);
* ``publish(k,m)`` -- between object write and HEAD replace.

Reported per crash point: recovery wall time, micro-batches recomputed after
the crash, journal records replayed, bytes written, and whether the final
parameters are bit-identical to the reference.  A cell that does not match is
a hard failure.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import torch

from microtrain.checkpoint import tensor_identity
from microtrain.config import RunConfig, TrainConfig
from microtrain.data import MnistData, download_mnist
from microtrain.engine import InjectedCrash, Trainer


def _ident(cp) -> str:
    return "|".join(
        [
            tensor_identity(cp.params),
            tensor_identity(cp.momentum),
            str(cp.step),
            str(cp.micro_idx),
            str(cp.step_committed),
        ]
    )


def _one(
    cfg: TrainConfig,
    *,
    run_dir: Path,
    mode: str,
    workers: int,
    durability: str,
    crash_step: int = -1,
    crash_idx: int = -1,
    crash_after_object: bool = False,
    data: MnistData | None = None,
) -> dict:
    rc = RunConfig(
        train=cfg,
        run_dir=str(run_dir),
        mode=mode,
        workers=workers,
        commit_durability=durability,
        crash_at_step=crash_step,
        crash_at_idx=crash_idx,
        crash_after_object=crash_after_object,
    )
    tr = Trainer(rc, data=data)
    t0 = time.perf_counter()
    crashed = False
    try:
        stats = tr.run()
    except InjectedCrash:
        crashed = True
        stats = tr.stats
    wall = time.perf_counter() - t0
    cp, info = tr.store.load(cfg)
    return {
        "crashed": crashed,
        "wall_seconds": wall,
        "stats": stats.to_dict(),
        "load": info,
        "final": _ident(cp) if cp is not None else None,
    }


def _median(vals: list[float]) -> float:
    vals = sorted(vals)
    n = len(vals)
    return vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2


def benchmark(
    cfg: TrainConfig,
    *,
    modes=("journal", "boundary"),
    workers: int = 2,
    resume_workers: int = 1,
    durability: str = "flush",
    repeat: int = 1,
    keep: str | None = None,
) -> dict:
    data = MnistData(cfg.data_path, seed=cfg.data_seed, limit_train=cfg.limit_train)
    ref_dir = Path(tempfile.mkdtemp(prefix="mt-ref-"))
    ref = _one(cfg, run_dir=ref_dir, mode="journal", workers=0, durability=durability, data=data)
    reference = ref["final"]
    ref_micro = ref["stats"]["micro_committed"]

    cells = []
    for mode in modes:
        # crash at every micro commit of the middle step + its boundary,
        # plus one publish fault.
        mid = max(0, cfg.total_steps // 2)
        points = [(mid, -1, False)]
        for m in range(cfg.n_micro):
            points.append((mid, m, False))
        points.append((mid, -1, True))  # publish fault on the next committed boundary
        if mode == "journal":
            # mid-step publish fault: object written, HEAD not replaced
            points.append((mid, 0, True))

        for step, idx, after_obj in points:
            walls: list[float] = []
            exemplar: dict | None = None
            for _ in range(max(1, repeat)):
                run_dir = Path(tempfile.mkdtemp(prefix=f"mt-{mode}-"))
                first = _one(
                    cfg,
                    run_dir=run_dir,
                    mode=mode,
                    workers=workers,
                    durability=durability,
                    crash_step=step,
                    crash_idx=idx,
                    crash_after_object=after_obj,
                    data=data,
                )
                if not first["crashed"]:
                    exemplar = {"error": "did not crash"}
                    shutil.rmtree(run_dir, ignore_errors=True)
                    break
                second = _one(
                    cfg,
                    run_dir=run_dir,
                    mode=mode,
                    workers=resume_workers,
                    durability=durability,
                    data=data,
                )
                stats = second["stats"]
                spent = first["stats"]["micro_fed"] + stats["micro_fed"]
                walls.append(second["wall_seconds"])
                exemplar = {
                    "mode": mode,
                    "step": step,
                    "idx": idx,
                    "publish": after_obj,
                    "matched": second["final"] == reference,
                    "recovery_wall_seconds": second["wall_seconds"],
                    "load_seconds": second["load"]["seconds"],
                    "resume_from": [stats["resume_step"], stats["resume_micro_idx"]],
                    "resume_to_micro_idx": stats["resume_to_micro_idx"],
                    "crashed_checkpoint": [
                        first["stats"]["resume_step"],
                        first["stats"]["resume_micro_idx"],
                    ],
                    "micro_fed_total": spent,
                    "micro_fed_reference": ref_micro,
                    "micro_fed_overhead": spent - ref_micro,
                    "micro_replayed": stats["micro_replayed"],
                    "micro_recomputed": stats["micro_recomputed"],
                    "micro_wasted_total": first["stats"]["micro_wasted"] + stats["micro_wasted"],
                    "checkpoint_bytes": stats["checkpoint_bytes"],
                    "checkpoint_seconds_first": first["stats"]["checkpoint_seconds"],
                    "checkpoint_seconds_resume": stats["checkpoint_seconds"],
                    "saves_first": first["stats"]["checkpoint_saves"],
                    "saves_resume": stats["checkpoint_saves"],
                    "resume_source": second["load"]["source"],
                }
                if keep:
                    target = Path(keep) / f"{mode}-s{step}-m{idx}-p{int(after_obj)}"
                    target.mkdir(parents=True, exist_ok=True)
                    target.joinpath("events.first.jsonl").write_text(
                        "".join(json.dumps(e, sort_keys=True) + "\n"
                                for e in first["stats"]["events"])
                    )
                    target.joinpath("events.resume.jsonl").write_text(
                        "".join(json.dumps(e, sort_keys=True) + "\n"
                                for e in second["stats"]["events"])
                    )
                shutil.rmtree(run_dir, ignore_errors=True)
            if exemplar is not None:
                if walls:
                    exemplar["recovery_wall_seconds"] = _median(walls)
                    exemplar["wall_samples"] = walls
                cells.append(exemplar)
    shutil.rmtree(ref_dir, ignore_errors=True)

    all_ok = all(c.get("matched") for c in cells if "error" not in c)
    return {
        "reference_final": reference,
        "reference_micro_committed": ref_micro,
        "all_matched": all_ok,
        "cells": cells,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bench_recovery")
    ap.add_argument("--data", default=str(Path.home() / ".cache" / "microtrain" / "mnist.npz"))
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--step-batch", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--limit-train", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resume-workers", type=int, default=1)
    ap.add_argument("--durability", default="flush")
    ap.add_argument("--repeat", type=int, default=1,
                    help="repeat each cell and keep the median wall time (strips "
                         "host fsync stalls)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    path = Path(args.data)
    if not path.exists():
        download_mnist(path)
    cfg = TrainConfig(
        data_path=str(path),
        limit_train=args.limit_train,
        step_batch=args.step_batch,
        micro_batch=args.micro_batch,
        total_steps=args.steps,
        lr=args.lr,
    )
    result = benchmark(
        cfg, workers=args.workers, resume_workers=args.resume_workers,
        durability=args.durability, repeat=args.repeat,
    )
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)
    return 0 if result["all_matched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
