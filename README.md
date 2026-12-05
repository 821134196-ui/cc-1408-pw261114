# microtrain

Two-stage micro-batch training runner with crash-safe progress, built to answer a
specific question: *when a checkpoint is written after some micro-batches of a
step have been computed but before the optimizer update, can we resume with a
different number of workers without losing or recomputing any already-committed
contribution?*

Everything runs on real MNIST (downloaded and SHA-256 checked at start) with a
small conv net, real stochastic-gradient updates, and real checkpoints on disk.

## Architecture

```
stage 1 (workers, 0..N)            stage 2 (committer)
--------------------------         -----------------------------------------
stateless micro_compute()          owns params/momentum/cursor
  data cursor: (step, micro)         per step:
  detach from base params              (0) publish committed base checkpoint
  forward/backward, scaled delta       (1) journal.commit(i)  [durable]
                                       (2) acc += delta_i
                                       (3) mid-step checkpoint (journal mode)
                                     (4) optimizer update from acc
                                     (5) committed checkpoint for step+1
```

Workers are pure functions of `(config, step, micro_idx, base params)`, so the
worker count is *not* part of the training fingerprint and a resume may use a
different pool size (including 0 = inline compute). `torch.set_num_threads(1)`
is forced in both stages so per-micro-batch numerics never depend on layout.

### Ordering invariants

* **(1) before (3).** A mid-step checkpoint can never describe more applied work
  than the journal holds durable records for.
* **Journal is journaled before applied.** The record carries seq index, cursor,
  slice hash, previous-record digest, and its own checksum. A torn tail is
  truncated. A record whose genesis does not match `(base_identity, step)` is
  discarded, never mixed.
* **Resume replays, it does not assume.** The journal is replayed from the
  checkpoint's base; the replay of the first `micro_idx` records must equal the
  stored accumulator bit for bit, otherwise resume refuses.
* **Committed state may lag the journal.** If a crash lands after record *i* but
  before mid-step checkpoint *i+1*, resume replays all records (including the
  one the checkpoint never described), so it does not recompute durable work.
  If a crash lands after the optimizer update but before publishing the next
  boundary, the same base + journal reproduce the update exactly.
* **Published-but-lost work is accounted, not hidden.** If an object was
  published (durable) but HEAD never advanced, resume rolls back to the last
  complete checkpoint and counts the applied-but-lost contributions.

Boundary mode deliberately omits (1), (3): a crash mid-step loses the step.

## Commands

```bash
# one process, real training; crash after micro 2 of step 3, then resume with 1 worker
python -m microtrain drive --run-dir /tmp/run --mode journal \
    --workers 2 --resume-workers 1 --steps 200 --limit-train 20000 \
    --crash-at-step 3 --crash-at-idx 2

# plain start-or-resume (idempotent; re-running after a crash resumes)
python -m microtrain run --run-dir /tmp/run --mode boundary --workers 4

# recovery-cost matrix: continue vs crash at every commit point, both modes
python -m bench.recovery --steps 5 --step-batch 64 --micro-batch 8 \
    --limit-train 3000 --durability fsync

# policy comparison: boundary vs journal grouped at 1/2/4/8, with crash+resume
python -m bench.compare --steps 8 --limit-train 8000 --scratch tmpfs --reps 3

# tests (need .cache/data/mnist.npz, see below)
python -m pytest tests -q
```

Dataset: `python -m microtrain run ...` downloads `mnist.npz` to
`~/.cache/microtrain/mnist.npz` on first use; pass `--data path` to use another
copy. The SHA-256 is pinned.

## What the benchmark measures

For a fixed config, `bench/recovery.py` runs one uninterrupted reference, then
for each crash point (step-boundary, every micro commit, and a publish fault
between object write and HEAD replace) crashes and resumes with a different
worker count. It reports wall time, journal records replayed, micro-batches fed
again, checkpoint bytes, save counts, and **requires final parameters and
momentum to be bit-identical to the reference** (`all_matched`).

`micro_fed` = contributions delivered by stage 1. Wasted work (requests in
flight at a crash, or boundary-mode deltas applied to an in-memory accumulator
that dies) is `micro_wasted`; recovered work that is *not* re-fed is
`micro_replayed`.

### Checkpoint size and grouped fsync

A mid-step checkpoint references the start-of-step base object by name
(`base_object`) instead of embedding another copy of the parameters; only the
gradient accumulator is new bytes. `--commit-group N` fsyncs journal records
once per N commits (default 1) *before* the checkpoint that describes that
group, trading a bounded amount of redo for far fewer syncs. Recovery is
bit-identical either way.

See `RESULTS.md` for the measured runs.
