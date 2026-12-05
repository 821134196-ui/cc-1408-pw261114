"""Command-line entry point.

  python -m microtrain run  ...        start or resume (idempotent)
  python -m microtrain drive ...       run, crash, resume repeatedly until done
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import RunConfig, TrainConfig
from .data import download_mnist, MNIST_URL
from .engine import InjectedCrash, Trainer
from .checkpoint import tensor_identity
from .data import MnistData


DEFAULT_CACHE = Path.home() / ".cache" / "microtrain" / "mnist.npz"


def _train_config(args) -> TrainConfig:
    data_path = args.data or str(DEFAULT_CACHE)
    if not Path(data_path).exists():
        if args.no_download:
            raise SystemExit(f"dataset not found at {data_path} and --no-download given")
        download_mnist(Path(data_path))
    return TrainConfig(
        data_path=str(data_path),
        data_seed=args.data_seed,
        model_seed=args.model_seed,
        limit_train=args.limit_train,
        step_batch=args.step_batch,
        micro_batch=args.micro_batch,
        lr=args.lr,
        momentum=args.momentum,
        total_steps=args.steps,
    )


def _run_config(args, cfg: TrainConfig) -> RunConfig:
    return RunConfig(
        train=cfg,
        run_dir=str(Path(args.run_dir).resolve()),
        mode=args.mode,
        workers=args.workers,
        commit_durability=args.durability,
        crash_at_step=args.crash_at_step,
        crash_at_idx=args.crash_at_idx,
        crash_after_object=args.crash_after_object,
        commit_group=args.commit_group,
    )


def _print_stats(path: Path, stats) -> None:
    print(
        json.dumps(
            {
                "run_dir": str(path),
                "mode": stats.mode,
                "step": stats.step,
                "micro_fed": stats.micro_fed,
                "micro_committed": stats.micro_committed,
                "micro_replayed": stats.micro_replayed,
                "micro_recomputed": stats.micro_recomputed,
                "micro_wasted": stats.micro_wasted,
                "micro_duplicate": stats.micro_duplicate,
                "checkpoint_saves": stats.checkpoint_saves,
                "midstep_saves": stats.midstep_saves,
                "checkpoint_bytes": stats.checkpoint_bytes,
                "checkpoint_seconds": round(stats.checkpoint_seconds, 4),
                "train_seconds": round(stats.train_seconds, 4),
                "resumed_from": [stats.resume_step, stats.resume_micro_idx]
                if stats.resumed
                else None,
                "crashes": stats.crashes,
            },
            sort_keys=True,
        )
    )


def cmd_run(args) -> int:
    cfg = _train_config(args)
    rc = _run_config(args, cfg)
    trainer = Trainer(rc)
    try:
        stats = trainer.run()
    except InjectedCrash as exc:
        stats = trainer.stats
        print(f"injected crash: {exc}", file=sys.stderr)
        _print_stats(Path(rc.run_dir), stats)
        return 3
    _print_stats(Path(rc.run_dir), stats)
    cp, info = trainer.store.load(cfg)
    if cp is None:
        print("no checkpoint after run", file=sys.stderr)
        return 1
    print(json.dumps({"final_step": cp.step, "params_sha": tensor_identity(cp.params)[:16]}))
    return 0


def cmd_drive(args) -> int:
    """Run until completion, re-running resume after injected crashes."""
    cfg = _train_config(args)
    attempts = 0
    while attempts <= args.max_crashes:
        attempts += 1
        overrides = {}
        if attempts == 1 and args.crash_at_step >= 0:
            overrides = dict(
                crash_at_step=args.crash_at_step,
                crash_at_idx=args.crash_at_idx,
                crash_after_object=args.crash_after_object,
            )
        else:
            overrides = dict(crash_at_step=-1)
        # Resume uses possibly fewer workers, as requested.
        workers = args.workers if attempts == 1 else args.resume_workers
        rc = RunConfig(
            train=cfg,
            run_dir=str(Path(args.run_dir).resolve()),
            mode=args.mode,
            workers=workers,
            commit_durability=args.durability,
            **overrides,
        )
        trainer = Trainer(rc)
        try:
            stats = trainer.run()
            _print_stats(Path(rc.run_dir), stats)
            return 0
        except InjectedCrash as exc:
            print(f"attempt {attempts}: {exc}", file=sys.stderr)
            _print_stats(Path(rc.run_dir), trainer.stats)
    print("crashes exhausted without completing", file=sys.stderr)
    return 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="microtrain")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--run-dir", required=True, help="directory holding checkpoints")
        p.add_argument("--data", default=None, help="path to mnist.npz")
        p.add_argument("--no-download", action="store_true")
        p.add_argument("--mode", choices=["journal", "boundary"], default="journal")
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--durability", choices=["fsync", "flush", "none"], default="fsync")
        p.add_argument("--commit-group", type=int, default=1,
                       help="journal-mode commits per fsync group")
        p.add_argument("--steps", type=int, default=200)
        p.add_argument("--step-batch", type=int, default=128)
        p.add_argument("--micro-batch", type=int, default=8)
        p.add_argument("--limit-train", type=int, default=20000, help="0 = full split")
        p.add_argument("--lr", type=float, default=0.05)
        p.add_argument("--momentum", type=float, default=0.9)
        p.add_argument("--data-seed", type=int, default=1234)
        p.add_argument("--model-seed", type=int, default=0)
        p.add_argument("--crash-at-step", type=int, default=-1)
        p.add_argument("--crash-at-idx", type=int, default=-1,
                       help="crash after committing this micro index; -1 = step boundary")
        p.add_argument("--crash-after-object", action="store_true",
                       help="also crash between object write and HEAD replace")

    p_run = sub.add_parser("run", help="start or resume")
    common(p_run)
    p_run.set_defaults(func=cmd_run)

    p_drive = sub.add_parser("drive", help="run, crash once, resume to completion")
    common(p_drive)
    p_drive.add_argument("--resume-workers", type=int, default=2,
                         help="worker count for the resumed attempt")
    p_drive.add_argument("--max-crashes", type=int, default=1)
    p_drive.set_defaults(func=cmd_drive)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
