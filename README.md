# DMI-Megatron-Integration

DMI integration for the ProjectDMX Megatron-LM-DMI fork based on NVIDIA Megatron-LM `core_v0.17.1`.

The integration package version is `0.17.1` and requires DMI `>=1.2.0,<2.0`. The matching Megatron fork is pinned as the `third_party/megatron-lm` Git submodule.

For a source setup, clone this repository recursively and follow the [installation guide](docs/install.md). The guide records the tested Python, PyTorch, CUDA, and Transformer Engine stack and installs the pinned fork rather than an unrelated `megatron-core` release.

## Enable hooks from Signal YAML

Add `--dmi-signal-config monitoring.yaml` to the training command (or set
`DMI_SIGNAL_CONFIG`). DMI enables the hooks required by the declared Signal inputs,
including helper dependencies, before graph capture. Explicit hook selections are
added to these requirements. Analysis functions still run in the separate CPU
worker; training parameters and capture sampling remain explicit. See the
[configuration and preview instructions](docs/SIGNALS.md#enable-capture-from-signal-yaml).
Before resuming a captured run from a checkpoint, delete its stored rows of the
steps after the checkpoint as described in
[Resume from a checkpoint](docs/SIGNALS.md#resume-from-a-checkpoint).

## Hook selection by training phase

`--dmi-hook-selection` supplies the common selection. Override a phase with
`--dmi-train-hook-selection`, `--dmi-valid-hook-selection`, or
`--dmi-test-hook-selection`. Each override replaces the common selection for
that phase; omission inherits it. Use `none` for an empty selection.

For example:

```bash
--dmi-hook-selection router-logits,q-weights,k-weights \
--dmi-valid-hook-selection hidden-states,router-logits,loss-summary \
--dmi-test-hook-selection none
```

Disabled hooks are skipped before preprocessing and record preparation. Hooks
needed by any phase are installed at startup. This selection is fixed before
graph capture. It filters existing firing sites: weights still emit only at
initialization and before training updates, and gradient norms remain training
signals. Phase/attempt metadata remains enabled even with `none`.

If phase selections differ, local layer/partial CUDA graphs run validation and
test eagerly instead of reusing training graphs. Rank 0 warns once at the first
fallback. Training retains its cached graphs. Identical phase selections retain
existing behavior. TE graphs already use the non-TE-graph path for evaluation;
full-iteration graphs keep their separate phase-specific captures. Existing GPU
recomputation gates are unchanged.

## Activation recomputation

Hooks skip the forward re-runs of activation recomputation by default.
`--dmi-recompute-hook` names selected hooks that also capture during
recomputation; `--dmi-no-recompute-hook` forces skipping. Each recomputed
record repeats its forward record's coordinates with a distinct
`invocation_id` (0 for the forward, 1 for the recomputation). With such a hook,
each microbatch's backward first refreshes the forward token-count and packing
metadata for that microbatch, so recomputed records pack the same tokens and
samples as the forward. This works with eager execution, DMI local CUDA graphs
and full-iteration CUDA graphs, for full, selective and MoE-layer
recomputation. Without activation recomputation, `--dmi-recompute-hook` has no
effect and rank 0 warns.

Rejected at startup: `--dmi-recompute-hook` with Transformer Engine CUDA graphs
and activation recomputation (records inside the captured TE backward graph
would be missing), and the experimental `moe-tp-complete-output` hook with any
activation recomputation. Expert-output reconstruction reads forward records
(`invocation_id = 0`) only.

## Per-token loss hook

Select `--dmi-hook-selection token-loss` with DMI enabled. This separate hook
records `lm_per_token_loss` directly after Megatron's cross-entropy returns
`[batch, sequence]` losses. Each sample record contains its sequence of losses,
before masking or averaging; the recorded token range identifies its valid
prefix. For ordinary next-token cross-entropy, `log P(target) = -token_loss`.
No normalization is recomputed, and the existing `loss-summary` mean/count
outputs remain independently selectable (for example, `token-loss,loss-summary`).

The hook emits on TP rank 0 of the last PP stage for every DP replica, including
folded EP layouts. It currently supports dense batches with CP=1. The raw loss
tensor keeps Megatron's output dtype; the hook performs no cast.

## Input token-ID hook

Select `--dmi-hook-selection token-ids` with DMI enabled. The hook records
`input_token_ids`: each sample's valid input token IDs (int32), taken from the
model input on the first pipeline stage before the embedding. One record per
sample is written by TP rank 0 for every DP replica; its token range is
`[0, valid_count)`, the same tokens as the sample's `hook_resid_final` records.
It requires CP=1. Signal transforms use it to exclude token IDs, such as the
end-of-document token, from token sampling.

## Parameter-weight hooks

Select `--dmi-hook-selection q-weights,k-weights,router-weights` (each is
independently selectable). Capture runs once **before** the optimizer update,
after the final forward/backward attempt, outside CUDA graphs. It records the
weights used by that iteration even when the optimizer skips its update.
Initial/resume snapshots have the separate attempt identity -1.
The initial/resume snapshot (`global_batch_id` = the loaded iteration, attempt -1)
holds the same weights as the next iteration's snapshot, because each
iteration's snapshot is taken before its update.

Each rank captures only assigned bytes: retained model-weight shards for FSDP,
or disjoint slices among actual replicas for non-FSDP. No additional all-gather
is performed. TP Q/K layout is preserved, including TP greater than KV head
count and empty local K portions. Capture does not depend on microbatch count.
Non-quantized Megatron FSDP and Torch FSDP2 storage mappings are implemented;
upstream restrictions on distributed/graph combinations still apply. Gated
full attention is supported; quantized FP8/FP4 weights remain unsupported.

The raw records contain packed byte fragments. Use the single on-demand
`weight_matrices` Signal (`builtin:merge_weight_shards`) to obtain complete Q,
K, and router matrices through `complete_weight_matrices`. It merges rank
contributions using `capture_topology.weight_layout_json`, retaining iteration,
attempt, layer and weight name. See [Signal configuration](docs/SIGNALS.md) and
[the example](examples/signals/reconstruction.yaml). The main tensor table schema
is unchanged. Existing schema-v3 capture tables need the additional
`weight_layout_json String` column in their `capture_topology` table before a
new weight-capture run; old full-matrix captures use the legacy reader.

## Recurring D2H windows

With DMI enabled, opt in with `--dmi-recurring-d2h-windows` (or
`DMI_RECURRING_D2H_WINDOWS=true`). The default is off; PP=1 turns it off with
a warning. This integration supports eager, non-interleaved 1F1B with the
standard PP communicator and `--no-batch-p2p-sync`; without
`--no-batch-p2p-sync` it is turned off with a warning. Interleaved/VPP turns it
off at startup with a warning. Multi-module pipelines are rejected when windows
are active.

Each rank installs its pattern before the first training schedule call and
redefines it when `(PP size, PP rank, microbatch count)` changes. A window opens
before an eligible receive or combined send/receive and closes at the next
forward/backward computation entry. DMI-core learns transfer sizes within
these windows; terminal capacity fallback continues with ordinary batching.

Fallback uses the existing batched drain, with a **one-entry threshold by
default** (immediate eligibility, not necessarily one record per transfer).
The same fallback serves validation/test, terminal fallback, and startup before
a training pattern is active. Configure its entry threshold with
`--dmi-d2h-window-fallback-entry-threshold`; set it to `0` to use the ordinary
`DMI_DRAIN_FLUSH_*` thresholds without a fallback entry override. This does
not change active training-window admission or its capacity limits.

Entering validation/test suspends window learning between drain batches without
flushing the ring or synchronizing the training stream. Returning to training
waits for preceding producers and drains the evaluation tail through D2H before
resuming learning; it does not flush the storage sink. Learned grants and
terminal fallback survive the transition and checkpoint saves, while incomplete
timing observations spanning them are discarded. Moving directly from
validation to test keeps fallback active.

| CLI option | Default |
|---|---|
| `--dmi-d2h-window-fallback-entry-threshold` | 1 |
| `--dmi-d2h-window-minimum-record-probe-retry-interval-occurrences` | 4 |
| `--dmi-d2h-window-timing-revalidation-retry-interval-occurrences` | 4 |
| `--dmi-d2h-window-capacity-flush-fallback-threshold` | 3 |
| `--dmi-d2h-window-capacity-flush-count-reset-interval-periods` | 32 |
| `--dmi-d2h-window-debug` | off |

Each option also has an uppercase environment equivalent with hyphens replaced
by underscores, such as
`DMI_D2H_WINDOW_TIMING_REVALIDATION_RETRY_INTERVAL_OCCURRENCES`. Explicit
`MegatronDMIConfig` takes precedence over CLI, environment, then defaults.
Boolean environment values `0` and `false` disable the setting. The reset
interval is measured in full pattern periods (`32 * T` by default).

Debugging prints rank-local pattern definitions with iteration/attempt,
`(P, r, M)`, window count, period, and acceptance, plus DMI-core transfer
decisions and completion results, and each train/evaluation phase switch with
its elapsed time. Enable it with `--dmi-d2h-window-debug` or
`DMI_D2H_WINDOW_DEBUG=true`.
