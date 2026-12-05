"""microtrain -- two-stage micro-batch training with crash-safe checkpoints.

Stage 1  stateless workers: (config, step, micro_idx, base params) -> gradient
         contribution + data hash.  No state, no cursor, no checkpoint access.
Stage 2  committer: owns params/momentum/journal/checkpoints; applies deltas in
         order and publishes state.

Two durability policies are implemented and measured:

journal   the accumulator is checkpointed after every micro-batch commit; a
          per-step, hash-chained, data-hash-verified journal lets a resume skip
          every micro-batch already committed.
boundary  state is checkpointed only at committed optimizer-step boundaries; a
          crash mid-step recomputes that step from its base.
"""

__version__ = "1.0.0"
