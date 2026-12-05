# Results

All numbers below come from the real MNIST training loop in this repo. Final
background: 300 steps, 20,000 training images, batch 128 (16 micro-batches of
8), SGD lr=0.05 momentum=0.9, ~**97.7% test accuracy** — so the checkpoint
machinery is exercised on a model that actually trains, not a toy no-op.

Every recovery result is checked for **bit-identical final parameters and
momentum** against an uninterrupted reference run (`all_bit_identical: true`).
A mismatch would abort the benchmark; none did.

## Where the cost sits

Two knobs dominate:

* **fsync latency.** On this WSL disk a file+dir fsync costs ~60–120 ms; a checkpoint
  save does two (object, then HEAD). On `/dev/shm` (tmpfs) the same save costs
  ~0.01 ms. Treat tmpfs numbers as *protocol* cost, disk numbers as
  *hardware* cost.
* **checkpoint size.** Parameter blobs are ~184 KB/model copy. A mid-step
  checkpoint stores the gradient accumulator **and references the start-of-step
  base object instead of copying its parameters** (`base_object`), so mid-step
  objects are ~23 KB. Without that, journal mode wrote 6× more per step.

## Policy comparison — 8 steps, crash at step 4 / micro 3, resume with 2 workers

`journal:N` = fsync the accumulator every N micro-batches, one fsync per group;
the group is durable before the checkpoint that describes it.

### tmpfs (protocol cost, fsync ~0.01 ms)

| policy | clean run | recovery run | ckpt bytes | saves | replayed | fed overhead | wasted | identical |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| boundary | 1.48 s | 0.64 s | 4.0 MB | 4 | 0 | **+4** | 7 | yes |
| journal:group1 | 2.21 s | 1.13 s | 30.3 MB | 60 | 4 | 0 | 3 | yes |
| journal:group2 | 1.92 s | 0.87 s | 16.2 MB | 30 | 4 | 0 | 3 | yes |
| journal:group4 | 1.78 s | 0.75 s | 9.1 MB | 15 | 4 | 0 | 3 | yes |
| journal:group8 | **1.66 s** | **0.68 s** | 5.8 MB | 8 | 4 | 0 | 3 | yes |

Reading: boundary depends on **re-feeding** the interrupted step (+4 micro-batches
here); journal re-feeds **nothing** but pays per-step checkpoint overhead. Grouped
journal brings that overhead from +50% (group1) down to +12% (group8) while
keeping the zero-redo property.

### WSL disk (fsync ~60–120 ms) — 20 steps

Uninterrupted run, median of 5:

| policy | wall | checkpoint time | saves | mid-step saves | bytes |
|---|---:|---:|---:|---:|---:|
| boundary, fsync | 4.18 s | 4.32 s | 21 | 0 | 9 MB |
| boundary, flush | 2.38 s | 0.07 s | 21 | 0 | 9 MB |
| journal:group1, fsync | 15.46 s | 8.35 s | 341 | 320 | 80 MB |
| journal:group2, fsync | 10.54 s | 4.13 s | 181 | 160 | 45 MB |
| journal:group4, fsync | 15.19 s | 2.25 s | 101 | 80 | 27 MB |
| journal:group8, fsync | **5.73 s** | 1.33 s | 61 | 40 | 18 MB |
| journal:group4, flush | 4.79 s | 2.93 s | 101 | 80 | 27 MB |

Reading: on a slow-fsync disk, fsync-per-commit is the wrong default — group the
journal. group8 costs ~37% over the boundary baseline uninterrupted, while
boundary pays a whole-step redo on every mid-step crash. The old full-copy
mid-step checkpoint wrote **80 MB**; with the base reference it is **18 MB**
at the same commit cadence. Wall time has large host-level outliers (5–15 s
swings in otherwise identical runs); `checkpoint_seconds` and save counts are
the stable signal.

## What a mid-step crash actually leaves

Crash after micro 3 of step 10 with journal mode shows the layering:

```
journal records durable : micro 0,1,2,3,4   (group of 4 closed at 4)
checkpoint on disk      : micro 3  (or micro 4 at the boundary)
resume                  : replays 5 records, fed 0 extra, waste 3 (in flight)
```

* A journal record is written **before** the delta is applied; a checkpoint is
  written only **after** its group is fsynced. So a checkpoint never claims
  work the journal cannot replay.
* Records beyond the checkpoint cursor are still valid and are replayed — the
  crash may land between record durability and checkpoint publication.
* If the checkpoint HEAD falls back (e.g. the mid-step publish was interrupted
  between object write and HEAD replace), the same base + journal reproduce
  the same update; the benchmark's `publish` cells verify this.

Boundary mode for comparison, crash after micro 3: resume starts at the step
base and re-feeds micro 0..7 (`+8`), exactly the work the checkpoint policy
chose to abandon.
