from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from torch import nn

from dmi_megatron_integration.adapter import (
    InvocationIdAllocator,
    MegatronAdaptor,
    MegatronFullIterationPlan,
    MegatronHookBinding,
    MegatronTrainingContext,
)
from dmi_megatron_integration.hooks.specs import (
    DPEmissionPolicy,
    DimSpec,
    HookInputLayout,
    HookPhase,
    HookRuntimeMode,
    MegatronDistributedInfo,
    MegatronHookSpec,
    MegatronMetadataField,
    MegatronOutputSpec,
    ShardPolicy,
)
from dmi_megatron_integration.metadata_context import (
    DMIMetadataContext,
    segment_metadata_field_spec,
    valid_count_field_spec,
)
from dmi_megatron_integration.records.format import MegatronRecordFormat
from dmi.api.v1 import (
    HookPointV1,
    HookSpecV1,
    OutputStorage,
    RingCapacities,
    RecordType,
    StepReservation,
    TransportSpec,
    TransportType,
    align_up,
)


FIRST_RECORD_OUTPUT_ID = 1 << 16


def _allocate_invocation(
    allocator: InvocationIdAllocator,
    **overrides,
) -> int:
    values = {
        "model_id": "train-run",
        "phase": "train",
        "global_batch_id": 7,
        "attempt_id": 0,
        "dp_rank": 0,
        "microbatch_id": 1,
        "direction": "fwd",
        "output_id": FIRST_RECORD_OUTPUT_ID,
        "layer_no": 3,
        "shard_rank": 0,
        "token_start": 0,
        "record_type": RecordType.PER_SAMPLE,
    }
    values.update(overrides)
    return allocator.allocate(**values)


class FakeRecordRuntime:
    """Adapter-test double for the public RecordRuntime boundary."""

    def __init__(self, replay_result: StepReservation = StepReservation.RESERVED) -> None:
        self.replay_result = StepReservation(replay_result)
        self.emit_calls = []
        self.replay_calls = []
        self.published_replay_metadata = []
        self.reservation_calls = []
        self.bind_calls = []
        self.dispatch_calls = []
        self._next_output_id = FIRST_RECORD_OUTPUT_ID
        self._output_ids_by_name = {}

    def bind_hook(
        self,
        hook,
        *,
        hook_runtime,
        gate_tensor=None,
        gate_value=0,
    ) -> None:
        output_ids = []
        for output in hook.spec.outputs:
            output_id = self._output_ids_by_name.get(output.name)
            if output_id is None:
                output_id = self._next_output_id
                self._next_output_id += 1
                self._output_ids_by_name[output.name] = output_id
            output_ids.append(output_id)
        hook._output_ids = tuple(output_ids)
        hook._ring_payload = torch.empty(16, dtype=torch.uint8)
        hook._hook_runtime = hook_runtime
        hook._gate_tensor = gate_tensor
        hook._gate_value = int(gate_value)
        hook._dispatch = lambda spec, output: self.dispatch_calls.append(
            (spec, output)
        )
        self.bind_calls.append((hook, tuple(output_ids), gate_tensor, int(gate_value)))

    def emit_output(self, entry, metadata, output):
        self.emit_calls.append((entry, metadata, output))
        self.reservation_calls.append((entry.aligned_reservation_bytes, 1))
        # Adapter tests do not launch the public native producer. OVERSIZED is
        # the public signal that the runtime completed the output directly.
        return StepReservation.OVERSIZED

    def _emit_prepared_output(self, entry, metadata, output, *, reservation_bytes):
        result = self.emit_output(entry, metadata, output)
        self.reservation_calls[-1] = (reservation_bytes, 1)
        return result

    def prepare_replay(self, plan, metadata, *, reservation_bytes=None):
        metadata = tuple(metadata)
        self.replay_calls.append((plan, metadata))
        self.reservation_calls.append(
            (plan.total_reservation_bytes if reservation_bytes is None else sum(reservation_bytes),
             plan.task_count)
        )
        if self.replay_result is not StepReservation.OVERSIZED:
            self.published_replay_metadata.append(metadata)
        return self.replay_result


class FakeEngine:
    def __init__(
        self,
        replay_result: StepReservation = StepReservation.RESERVED,
    ) -> None:
        self.record_runtime = FakeRecordRuntime(replay_result)
        self.capture_enabled_calls = []
        self.payload_cap = 1 << 30
        self.staging_cap = 1 << 30
        self.task_cap = 1 << 20

    def set_capture_enabled(self, enabled: bool) -> None:
        self.capture_enabled_calls.append(bool(enabled))

    def ring_capacities(self) -> RingCapacities:
        return RingCapacities(
            payload_bytes=self.payload_cap,
            staging_bytes=self.staging_cap,
            task_entries=self.task_cap,
        )


def _make_adaptor(
    engine: FakeEngine,
    model_id: str,
    *,
    dims=None,
) -> MegatronAdaptor:
    return MegatronAdaptor(
        engine,
        engine.record_runtime,
        model_id,
        dims=dims,
    )


def _make_hook(
    policy: MegatronHookSpec,
    *,
    hook_phase: HookPhase = HookPhase.FWD,
    suppress_recompute: bool = True,
) -> HookPointV1:
    hook = HookPointV1()
    hook._dmi_megatron_spec = policy
    hook.hook_phase = hook_phase
    hook.suppress_recompute = bool(suppress_recompute)
    return hook


def _tp_sequence_distributed_info(
    *, tp_rank: int, sequence_parallel_enabled: bool
) -> MegatronDistributedInfo:
    return MegatronDistributedInfo(
        global_rank=tp_rank,
        world_size=2,
        tp_rank=tp_rank,
        tp_world_size=2,
        pp_rank=0,
        pp_world_size=1,
        dp_rank=0,
        dp_world_size=1,
        ep_rank=0,
        ep_world_size=1,
        cp_rank=0,
        cp_world_size=1,
        sequence_parallel_enabled=sequence_parallel_enabled,
    )


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.router0 = _make_hook(
            MegatronHookSpec(
                name="router_summary",
                layer_no=0,
                outputs=[
                    MegatronOutputSpec(
                        name="router_probs_mean",
                        input_shape=[DimSpec.BATCH, DimSpec.NUM_EXPERTS],
                        dtype=torch.float32,
                    )
                ],
                preprocess=lambda x: x,
                enabled_by=frozenset({"router-summary"}),
            )
        )
        self.router1 = _make_hook(
            MegatronHookSpec(
                name="router_summary",
                layer_no=1,
                outputs=[
                    MegatronOutputSpec(
                        name="router_entropy",
                        input_shape=[DimSpec.BATCH],
                        dtype=torch.float32,
                    )
                ],
                preprocess=lambda x: x,
                enabled_by=frozenset({"other"}),
            )
        )


class TinyMultiHookModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = _make_hook(
            MegatronHookSpec(
                name="summary_a",
                layer_no=0,
                outputs=[
                    MegatronOutputSpec(
                        name="summary_a",
                        input_shape=[DimSpec.BATCH, DimSpec.NUM_EXPERTS],
                        dtype=torch.float32,
                    )
                ],
                preprocess=lambda x: x,
                enabled_by=frozenset({"full"}),
            )
        )
        self.b = _make_hook(
            MegatronHookSpec(
                name="summary_b",
                layer_no=0,
                outputs=[
                    MegatronOutputSpec(
                        name="summary_b",
                        input_shape=[DimSpec.BATCH],
                        dtype=torch.float32,
                    )
                ],
                preprocess=lambda x: x,
                enabled_by=frozenset({"full"}),
            )
        )


class TinyNoRecomputeSuppressModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.loss = _make_hook(
            MegatronHookSpec(
                name="loss_summary",
                layer_no=-1,
                outputs=[
                    MegatronOutputSpec(
                        name="loss_summary",
                        input_shape=[DimSpec.BATCH, 1],
                        dtype=torch.float32,
                    )
                ],
                preprocess=lambda x: x,
                enabled_by=frozenset({"loss-summary"}),
                need_token_range=False,
            ),
            suppress_recompute=False,
        )


class TinyPackedIdentityModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.raw = _make_hook(
            MegatronHookSpec(
                name="raw",
                layer_no=-1,
                outputs=[
                    MegatronOutputSpec(
                        name="raw",
                        input_shape=[DimSpec.BATCH, DimSpec.SEQ, 4],
                        dtype=torch.float32,
                    )
                ],
                enabled_by=frozenset({"raw"}),
                need_token_range=False,
                supported_layouts=frozenset(
                    {HookInputLayout.SEQ_BATCH, HookInputLayout.PACKED_SEGMENTED}
                ),
            )
        )


class TinyValidCountBindingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.router0 = _make_hook(
            MegatronHookSpec(
                name="valid_count_binding",
                layer_no=0,
                outputs=[
                    MegatronOutputSpec(
                        name="valid_count_binding",
                        input_shape=[DimSpec.BATCH, DimSpec.NUM_EXPERTS],
                        dtype=torch.float32,
                    )
                ],
                preprocess_metadata_fields=frozenset(
                    {MegatronMetadataField.VALID_COUNT}
                ),
                enabled_by=frozenset({"binding"}),
                need_token_range=False,
            )
        )


def test_attach_model_selects_policy_and_binds_public_record_ids():
    engine = FakeEngine()
    model = TinyModel()
    current_phase = torch.tensor(HookPhase.FWD.value, dtype=torch.int32)
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )

    adaptor.attach_model(
        model,
        hook_selection="router-summary",
        current_phase_tensor=current_phase,
    )

    assert len(adaptor.configured_hooks) == 1
    assert len(engine.record_runtime.bind_calls) == 1
    assert model.router0._output_ids == (FIRST_RECORD_OUTPUT_ID,)
    assert isinstance(model.router0._ring_payload, torch.Tensor)
    assert model.router0._hook_runtime is adaptor.hook_runtime
    assert model.router0._gate_tensor is current_phase
    assert model.router0.hook_phase is HookPhase.FWD
    assert model.router1._output_ids == ()


def test_attach_model_respects_hook_recompute_suppression_policy():
    engine = FakeEngine()
    model = TinyNoRecomputeSuppressModel()
    current_phase = torch.tensor(HookPhase.FWD.value, dtype=torch.int32)
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2},
    )

    adaptor.attach_model(
        model,
        hook_selection="loss-summary",
        current_phase_tensor=current_phase,
    )

    assert len(adaptor.configured_hooks) == 1
    assert model.loss._gate_tensor is None


def test_packed_identity_hook_does_not_bind_unused_segment_metadata():
    engine = FakeEngine()
    model = TinyPackedIdentityModel()
    metadata = DMIMetadataContext(
        max_num_microbatches=1,
        max_batch_size=2,
        num_scopes=1,
        field_specs=(),
        device="cpu",
    )
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.SEQ: 8},
    )

    adaptor.attach_model(
        model,
        hook_selection="raw",
        metadata_context=metadata,
        active_input_layout=HookInputLayout.PACKED_SEGMENTED,
    )

    assert not hasattr(model.raw, "sample_start_ptr_fwd")
    assert not hasattr(model.raw, "sample_end_ptr_fwd")


def test_iteration_hook_emits_one_unsplit_record_with_semantic_coordinates():
    engine = FakeEngine()
    adaptor = _make_adaptor(engine, "train-run", dims={})
    hook = _make_hook(
        MegatronHookSpec(
            name="grad_norm",
            layer_no=-1,
            outputs=[
                MegatronOutputSpec(
                    name="grad_norm",
                    input_shape=[1],
                    dtype=torch.float32,
                    storage=OutputStorage.SCALAR_FLOAT,
                )
            ],
            need_token_range=False,
            record_type=RecordType.PER_ITERATION,
            dp_emission=DPEmissionPolicy.DP_RANK_0,
        ),
        hook_phase=HookPhase.ITERATION,
    )
    adaptor.attach_hooks(
        model_hooks=(),
        iteration_hooks=(
            MegatronHookBinding(
                hook=hook,
                record_dp_rank=-1,
                record_shard_rank=-1,
            ),
        ),
    )
    adaptor.set_current_iteration(
        MegatronTrainingContext(
            global_batch_id=7,
            microbatch_id=-1,
            valid_counts=(),
            direction="iter",
            phase="train",
            dp_rank=-1,
            shard_rank=-1,
        )
    )

    hook(torch.tensor([3.5], dtype=torch.float32))

    entry, metadata, output = engine.record_runtime.emit_calls[0]
    assert metadata.direction == "iter"
    assert metadata.global_batch_id == 7
    assert metadata.dp_rank == -1
    assert metadata.microbatch_id == -1
    assert metadata.layer_no == -1
    assert metadata.shard_rank == -1
    assert metadata.attempt_id == 0
    assert metadata.invocation_id == 0
    assert metadata.valid_counts == ()
    assert metadata.dataset_ids == ()
    assert entry.output_shape == (1,)
    assert entry.storage is OutputStorage.SCALAR_FLOAT
    assert entry.record_type is RecordType.PER_ITERATION
    assert torch.equal(output.tensor, torch.tensor([3.5]))


def test_semantics_are_bound_per_hook_output_for_both_runtimes(monkeypatch):
    engine = FakeEngine()
    adaptor = _make_adaptor(engine, "train-run", dims={})

    def make_hook(layer, iteration=False):
        prefix = "iter" if iteration else "model"
        return _make_hook(MegatronHookSpec(
            name=prefix, layer_no=layer,
            outputs=[MegatronOutputSpec(
                name=f"{prefix}_{index}", input_shape=[1], dtype=torch.float32,
            ) for index in range(2)],
            preprocess=lambda x: (x, x),
            need_token_range=False,
            record_type=RecordType.PER_ITERATION if iteration else RecordType.PER_SAMPLE,
            dp_emission=DPEmissionPolicy.DP_RANK_0 if iteration else DPEmissionPolicy.ALL_DP_RANKS,
        ), hook_phase=HookPhase.ITERATION if iteration else HookPhase.FWD)

    # The same output IDs are deliberately reused by two different layers.
    hooks = [make_hook(0), make_hook(1)]
    iteration_hook = make_hook(-1, iteration=True)
    original = adaptor._producer_semantics
    calls = []

    def counted(**kwargs):
        result = original(**kwargs)
        calls.append(result)
        return result

    monkeypatch.setattr(adaptor, "_producer_semantics", counted)
    adaptor.attach_hooks(
        model_hooks=tuple(MegatronHookBinding(hook=h) for h in hooks),
        iteration_hooks=(MegatronHookBinding(
            hook=iteration_hook, record_dp_rank=-1, record_shard_rank=-1,
        ),),
    )
    assert len(calls) == 6
    assert hooks[0]._output_ids == hooks[1]._output_ids
    assert len({id(item) for item in calls}) == 6
    for step in (7, 8):
        adaptor.set_current_event(MegatronTrainingContext(
            global_batch_id=step, microbatch_id=step - 7, valid_counts=(1,),
            dataset_ids=(step,), attempt_id=step - 7,
        ))
        adaptor.set_current_iteration(MegatronTrainingContext(
            global_batch_id=step, microbatch_id=-1, valid_counts=(), direction="iter",
        ))
        for hook in (*hooks, iteration_hook):
            hook(torch.ones(1))
        adaptor.clear_current_iteration()
    assert len(calls) == 6
    metadata = [item[1] for item in engine.record_runtime.emit_calls]
    assert [item.layer_no for item in metadata[:6]] == [0, 0, 1, 1, -1, -1]
    assert [item.act_name for item in metadata[:6]] == [
        "model_0", "model_1", "model_0", "model_1", "iter_0", "iter_1"]
    assert [item.global_batch_id for item in metadata] == [7] * 6 + [8] * 6
    assert metadata[0].dataset_ids == (7,)
    assert metadata[6].dataset_ids == (8,)
    assert metadata[6].attempt_id == 1

    old = adaptor._configured_hook(hooks[0]).output_semantics
    replacement = make_hook(9)
    adaptor.attach_hooks(
        model_hooks=(MegatronHookBinding(hook=replacement),), iteration_hooks=(),
    )
    assert len(calls) == 8
    assert id(hooks[0]) not in adaptor._configured_by_hook
    assert adaptor._configured_hook(replacement).output_semantics[0].layer_no == 9
    assert old[0].layer_no == 0


def test_iteration_hook_requires_explicit_iteration_context():
    engine = FakeEngine()
    adaptor = _make_adaptor(engine, "train-run", dims={})
    hook = _make_hook(
        MegatronHookSpec(
            name="iteration_tensor",
            layer_no=3,
            outputs=[
                MegatronOutputSpec(
                    name="iteration_tensor",
                    input_shape=[2],
                    dtype=torch.float32,
                )
            ],
            need_token_range=False,
            record_type=RecordType.PER_ITERATION,
            dp_emission=DPEmissionPolicy.DP_RANK_0,
        ),
        hook_phase=HookPhase.ITERATION,
    )
    adaptor.attach_hooks(
        model_hooks=(),
        iteration_hooks=(
            MegatronHookBinding(hook=hook, record_dp_rank=-1, record_shard_rank=0),
        ),
    )

    with pytest.raises(RuntimeError, match="explicit context"):
        hook(torch.ones(2))


def test_execution_hook_emits_one_unsplit_record_without_source_coordinates():
    engine = FakeEngine()
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.HIDDEN: 3},
    )
    hook = _make_hook(
        MegatronHookSpec(
            name="moe_inverse_map",
            layer_no=2,
            outputs=[
                MegatronOutputSpec(
                    name="moe_inverse_map",
                    input_shape=[DimSpec.ACTUAL_TOKEN_PACKED],
                    dtype=torch.int64,
                    transport_type=TransportType.IDENTITY,
                )
            ],
            need_token_range=False,
            record_type=RecordType.PER_EXECUTION,
        ),
        hook_phase=HookPhase.FWD,
    )
    adaptor.attach_hooks(
        model_hooks=(
            MegatronHookBinding(
                hook=hook,
                record_dp_rank=-1,
                record_shard_rank=4,
            ),
        ),
        iteration_hooks=(),
    )
    adaptor.set_current_event(
        MegatronTrainingContext(
            global_batch_id=7,
            microbatch_id=3,
            valid_counts=[5, 2],
            direction="fwd",
            dp_rank=1,
            shard_rank=4,
            token_start=11,
        )
    )

    payload = torch.tensor([2, 0, 3, 1], dtype=torch.int64)
    hook(payload)

    expected_bytes = align_up(payload.numel() * payload.element_size(), 16)
    assert engine.record_runtime.reservation_calls == [(expected_bytes, 1)]
    entry, metadata, output = engine.record_runtime.emit_calls[0]
    assert metadata.direction == "fwd"
    assert metadata.global_batch_id == 7
    assert metadata.dp_rank == -1
    assert metadata.microbatch_id == 3
    assert metadata.layer_no == 2
    assert metadata.shard_rank == 4
    assert metadata.token_start == -1
    assert metadata.valid_counts == ()
    assert metadata.dataset_ids == ()
    assert entry.input_shape == (4,)
    assert entry.output_shape == (4,)
    assert entry.dtype is torch.int64
    assert entry.transport_type is TransportType.IDENTITY
    assert entry.record_type is RecordType.PER_EXECUTION
    assert output.tensor is payload


def test_execution_hook_requires_explicit_physical_rank_coordinates():
    adaptor = _make_adaptor(FakeEngine(), "train-run", dims={})
    hook = _make_hook(
        MegatronHookSpec(
            name="moe_inverse_map",
            layer_no=2,
            outputs=[
                MegatronOutputSpec(
                    name="moe_inverse_map",
                    input_shape=[DimSpec.ACTUAL_TOKEN_PACKED],
                    dtype=torch.int64,
                    transport_type=TransportType.IDENTITY,
                )
            ],
            need_token_range=False,
            record_type=RecordType.PER_EXECUTION,
        ),
        hook_phase=HookPhase.FWD,
    )

    with pytest.raises(ValueError, match="explicit physical rank coordinates"):
        adaptor.attach_hooks(
            model_hooks=(MegatronHookBinding(hook=hook, record_shard_rank=4),),
            iteration_hooks=(),
        )


def test_hook_spec_v1_has_no_direction_contract():
    spec = HookSpecV1(
        name="summary",
        outputs=(
            TransportSpec(
                name="summary",
                output_shape=(2,),
            ),
        ),
    )

    assert not hasattr(spec, "direction")
    assert not hasattr(spec, "active_for_direction")


@pytest.mark.parametrize(
    ("transport_type", "input_shape", "output_shape", "expected_output_shape"),
    [
        (
            TransportType.IDENTITY,
            (DimSpec.BATCH, DimSpec.SEQ, 2),
            (DimSpec.BATCH, DimSpec.SEQ, 2),
            None,
        ),
        (
            TransportType.PREFIX_STRIP,
            (DimSpec.BATCH, DimSpec.SEQ, 2),
            (DimSpec.BATCH, DimSpec.SEQ, 2),
            None,
        ),
        (
            TransportType.CHUNKED,
            (DimSpec.BATCH, DimSpec.SEQ, 2),
            (DimSpec.BATCH, DimSpec.SEQ, 2),
            None,
        ),
        (
            TransportType.SEQ_PREFIX_PACK,
            (DimSpec.SEQ, DimSpec.BATCH, 2),
            (DimSpec.ACTUAL_TOKEN_PACKED, 2),
            (-1, 2),
        ),
        (
            TransportType.SEGMENTED_PACK,
            (DimSpec.BATCH, 2),
            (DimSpec.ACTUAL_TOKEN_PACKED, 2),
            (-1, 2),
        ),
    ],
)
def test_resolved_output_shape_matches_presplit_runtime_ownership(
    transport_type,
    input_shape,
    output_shape,
    expected_output_shape,
):
    spec = MegatronOutputSpec(
        name="shape_contract",
        input_shape=input_shape,
        output_shape=output_shape,
        dtype=torch.float32,
        transport_type=transport_type,
        row_bytes=8 if transport_type is TransportType.PREFIX_STRIP else None,
    )

    resolved = spec.resolve(
        {DimSpec.BATCH: 1, DimSpec.SEQ: 16},
        record_type=RecordType.PER_SAMPLE,
    )

    assert resolved.output_shape == expected_output_shape


@pytest.mark.parametrize("hook_kind", ["user_sequence", "router_logits"])
@pytest.mark.parametrize("sequence_parallel_enabled", [False, True])
@pytest.mark.parametrize(
    ("tp_rank", "expected_counts", "expected_start"),
    [(0, (4, 2), 0), (1, (3, 0), 4)],
)
def test_tp_sequence_sharded_hook_uses_one_local_interval(
    hook_kind,
    sequence_parallel_enabled,
    tp_rank,
    expected_counts,
    expected_start,
):
    info = _tp_sequence_distributed_info(
        tp_rank=tp_rank,
        sequence_parallel_enabled=sequence_parallel_enabled,
    )
    if hook_kind == "router_logits":
        from dmi_megatron_integration.startup import _install_router_logits_hooks

        class TopKRouter(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer_number = 3
                self.dmi_router_logits = None

        router = TopKRouter()
        _install_router_logits_hooks(router, dtype=torch.float32)
        hook = router.dmi_router_logits
    else:
        hook = _make_hook(
            MegatronHookSpec(
                name="user_sequence",
                layer_no=2,
                outputs=(
                    MegatronOutputSpec(
                        name="user_sequence",
                        input_shape=(DimSpec.SEQ, DimSpec.BATCH, 2),
                        output_shape=(DimSpec.ACTUAL_TOKEN_PACKED, 2),
                        dtype=torch.float32,
                        transport_type=TransportType.SEQ_PREFIX_PACK,
                    ),
                ),
                shard_policy=ShardPolicy.TP_SEQUENCE_SHARDED,
            )
        )
    hook.megatron_distributed_info = info
    metadata = DMIMetadataContext(
        max_num_microbatches=1,
        max_batch_size=2,
        num_scopes=1,
        dims={DimSpec.SEQ: 8},
        megatron_distributed_info=info,
        tp_sequence_sharded_enabled=True,
        device="cpu",
    )
    metadata.begin_iteration(1)
    metadata.ingest_microbatch(0, {"valid_count": [7, 2]})
    metadata.enter_scope("fwd", 0, 0)
    engine = FakeEngine()
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.SEQ: 8, DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 2},
    )
    adaptor.attach_hooks(
        model_hooks=(
            MegatronHookBinding(hook=hook, record_shard_rank=tp_rank),
        ),
        iteration_hooks=(),
        metadata_context=metadata,
    )
    adaptor.set_current_event(
        MegatronTrainingContext(
            global_batch_id=3,
            microbatch_id=0,
            valid_counts=(7, 2),
            direction="fwd",
            token_start=0,
        )
    )
    global_input = torch.arange(8 * 2 * 2, dtype=torch.float32).reshape(8, 2, 2)
    hook_input = (
        global_input.narrow(0, expected_start, 4)
        if sequence_parallel_enabled
        else global_input
    )

    hook(hook_input)

    entry, record_metadata, output = engine.record_runtime.emit_calls[-1]
    assert tuple(hook.spec.outputs[0].output_shape) == (-1, 2)
    assert output.tensor.shape == (4, 2, 2)
    assert torch.equal(
        output.tensor,
        global_input.narrow(0, expected_start, 4),
    )
    assert torch.equal(output.producer_meta[0], torch.tensor(expected_counts))
    assert torch.equal(
        output.producer_meta[1],
        torch.tensor((0, expected_counts[0], sum(expected_counts))),
    )
    assert record_metadata.valid_counts == expected_counts
    assert record_metadata.token_start == expected_start
    assert record_metadata.shard_rank == tp_rank
    assert hook.valid_count_fwd.data_ptr() == metadata.current(
        "tp_seq_sharded_valid_count", "fwd", 0
    ).data_ptr()
    assert set(metadata.active_cpu_packets(0)) == {torch.int64}
    assert metadata.active_cpu_packets(0)[torch.int64].numel() == 2
    descriptor = MegatronRecordFormat("training").encode(record_metadata, entry)
    slices = tuple(row[-1] for row in descriptor.rows)
    if tp_rank == 0:
        assert tuple((item.offset_bytes, item.nbytes, item.shape) for item in slices) == (
            (0, 32, (4, 2)),
            (32, 16, (2, 2)),
        )
    else:
        assert tuple((item.offset_bytes, item.nbytes, item.shape) for item in slices) == (
            (0, 24, (3, 2)),
        )


@pytest.mark.parametrize("sequence_parallel_enabled", [False, True])
@pytest.mark.parametrize(
    ("hook_kind", "score_function"),
    [
        ("mean", "softmax"), ("mean", "sigmoid"),
        ("entropy", "softmax"), ("entropy", "sigmoid"),
        ("pre_count", None), ("post_count", None),
    ],
)
def test_router_summaries_use_local_tokens_and_record_their_ranges(
    sequence_parallel_enabled, hook_kind, score_function
):
    from dmi_megatron_integration.hooks.megatron_router_summary import (
        router_probs_mean_from_logits,
        router_token_entropy_mean_from_logits,
    )
    from dmi_megatron_integration.startup import (
        _install_expert_count_hooks, _install_router_entropy_hooks,
        _install_router_summary_hooks,
    )

    is_mean = hook_kind in {"mean", "entropy"}
    if not is_mean:
        import sys
        from pathlib import Path

        megatron_root = str(Path(__file__).resolve().parents[1] / "third_party/megatron-lm")
        if megatron_root not in sys.path:
            sys.path.insert(0, megatron_root)
        from megatron.core.transformer.moe.router import TopKRouter as MegatronTopKRouter

    class TopKRouter(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_number = 3
            self.dmi_router_probs_mean = None
            self.dmi_router_token_entropy_mean = None
            self.dmi_pre_drop_token_count = None
            self.dmi_post_drop_token_count = None

        def _dmi_router_probs_mean_from_logits(self, logits, valid_count):
            return router_probs_mean_from_logits(logits, valid_count, score_function)

        def _dmi_router_token_entropy_mean_from_logits(self, logits, valid_count):
            return router_token_entropy_mean_from_logits(logits, valid_count, score_function)

        def _dmi_expert_token_count_from_routing_map(self, routing_map, valid_count):
            return MegatronTopKRouter._dmi_expert_token_count_from_routing_map(
                self, routing_map, valid_count
            )

    logits = torch.randn(8, 2, 3, generator=torch.Generator().manual_seed(42))
    per_token_values = (
        logits.softmax(dim=-1) if score_function == "softmax" else logits.sigmoid()
    )
    if score_function == "sigmoid":
        per_token_values = per_token_values / per_token_values.sum(dim=-1, keepdim=True)
    if hook_kind == "entropy":
        per_token_values = -(
            per_token_values * per_token_values.log()
        ).sum(dim=-1, keepdim=True)
    source = logits
    if not is_mean:
        source = logits > 0
        if hook_kind == "post_count":
            source[::2, :, 0] = False
        per_token_values = source.to(torch.int64)
    valid_counts = (7, 2)
    output_width = per_token_values.shape[-1]
    weighted_sum = torch.zeros(2, output_width, dtype=per_token_values.dtype)
    recorded_counts = torch.zeros(2, dtype=torch.int64)

    for tp_rank, local_counts, start in [(0, (4, 2), 0), (1, (3, 0), 4)]:
        router = TopKRouter()
        if hook_kind == "mean":
            _install_router_summary_hooks(router)
            hook = router.dmi_router_probs_mean
        elif hook_kind == "entropy":
            _install_router_entropy_hooks(router)
            hook = router.dmi_router_token_entropy_mean
        else:
            _install_expert_count_hooks(router)
            hook = (
                router.dmi_pre_drop_token_count
                if hook_kind == "pre_count" else router.dmi_post_drop_token_count
            )
        info = _tp_sequence_distributed_info(
            tp_rank=tp_rank, sequence_parallel_enabled=sequence_parallel_enabled
        )
        hook.megatron_distributed_info = info
        metadata = DMIMetadataContext(
            max_num_microbatches=1,
            max_batch_size=2,
            num_scopes=1,
            dims={DimSpec.SEQ: 8},
            megatron_distributed_info=info,
            tp_sequence_sharded_enabled=True,
            device="cpu",
        )
        metadata.begin_iteration(1)
        metadata.ingest_microbatch(0, {"valid_count": valid_counts})
        metadata.enter_scope("fwd", 0, 0)
        engine = FakeEngine()
        adaptor = _make_adaptor(
            engine, "train-run",
            dims={DimSpec.SEQ: 8, DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 3},
        )
        adaptor.attach_hooks(
            model_hooks=(MegatronHookBinding(hook=hook, record_shard_rank=tp_rank),),
            iteration_hooks=(),
            metadata_context=metadata,
        )
        adaptor.set_current_event(
            MegatronTrainingContext(
                global_batch_id=1, microbatch_id=0,
                valid_counts=valid_counts, direction="fwd", token_start=0,
            )
        )
        hook_input = source[start : start + 4] if sequence_parallel_enabled else source
        hook(hook_input, hook.valid_count_fwd)

        entry, record_metadata, output = engine.record_runtime.emit_calls[-1]
        expected = torch.stack([
            per_token_values[start : start + count, sample].sum(dim=0)
            / (max(count, 1) if is_mean else 1)
            for sample, count in enumerate(local_counts)
        ])
        expected = expected.to(per_token_values.dtype)
        torch.testing.assert_close(output.tensor, expected)
        assert entry.transport_type is TransportType.IDENTITY
        assert entry.output_shape == (2, output_width)
        assert entry.storage is (
            OutputStorage.SCALAR_FLOAT if hook_kind == "entropy" else OutputStorage.TENSOR
        )
        assert record_metadata.valid_counts == local_counts
        assert record_metadata.token_start == start
        assert record_metadata.shard_rank == tp_rank
        assert hook.valid_count_fwd.data_ptr() == metadata.current(
            "tp_seq_sharded_valid_count", "fwd", 0
        ).data_ptr()

        rows = MegatronRecordFormat("training").encode(record_metadata, entry).rows
        assert [row[7] for row in rows] == ([0, 1] if tp_rank == 0 else [0])
        for row in rows:
            sample, shard, token_start, token_end = row[7], row[9], row[10], row[11]
            payload = row[-1]
            assert shard == tp_rank
            assert (token_start, token_end) == (start, start + local_counts[sample])
            row_bytes = output_width * per_token_values.element_size()
            assert (payload.offset_bytes, payload.nbytes, payload.shape) == (
                sample * row_bytes, row_bytes, () if hook_kind == "entropy" else (output_width,),
            )
            count = token_end - token_start
            weighted_sum[sample] += output.tensor[sample] * (count if is_mean else 1)
            recorded_counts[sample] += count

    assert tuple(recorded_counts.tolist()) == valid_counts
    expected_global = torch.stack([
        per_token_values[:count, sample].sum(dim=0)
        / (count if is_mean else 1)
        for sample, count in enumerate(valid_counts)
    ]).to(per_token_values.dtype)
    torch.testing.assert_close(
        weighted_sum / recorded_counts[:, None] if is_mean else weighted_sum,
        expected_global,
    )


@pytest.mark.parametrize("validator", ["startup", "adapter"])
@pytest.mark.parametrize(
    ("transport", "shape"),
    [
        (TransportType.IDENTITY, (DimSpec.SEQ, DimSpec.BATCH, 3)),
        (TransportType.SEQ_PREFIX_PACK, (DimSpec.BATCH, DimSpec.SEQ, 3)),
        (TransportType.PREFIX_STRIP, (DimSpec.BATCH, 3)),
    ],
)
def test_tp_sequence_contract_rejects_incompatible_transport_layouts(
    validator, transport, shape
):
    from dmi_megatron_integration.startup import _validate_hook_contract

    policy = MegatronHookSpec(
        name="invalid_sequence_output", layer_no=0,
        outputs=(MegatronOutputSpec(
            name="invalid_sequence_output", input_shape=shape,
            dtype=torch.float32, transport_type=transport,
        ),),
        shard_policy=ShardPolicy.TP_SEQUENCE_SHARDED,
    )
    hook = _make_hook(policy)
    adaptor = _make_adaptor(FakeEngine(), "train-run")
    with pytest.raises(ValueError, match="TP_SEQUENCE_SHARDED requires"):
        if validator == "startup":
            _validate_hook_contract(hook)
        else:
            adaptor._tp_sequence_interval(hook, policy)


def test_tp_sequence_interval_is_part_of_captured_semantics():
    def build_semantics(tp_rank: int):
        info = _tp_sequence_distributed_info(
            tp_rank=tp_rank, sequence_parallel_enabled=False
        )
        hook = _make_hook(
            MegatronHookSpec(
                name="hidden_states",
                layer_no=0,
                outputs=(
                    MegatronOutputSpec(
                        name="hidden_states",
                        input_shape=(DimSpec.SEQ, DimSpec.BATCH, 2),
                        output_shape=(DimSpec.ACTUAL_TOKEN_PACKED, 2),
                        dtype=torch.float32,
                        transport_type=TransportType.SEQ_PREFIX_PACK,
                    ),
                ),
                shard_policy=ShardPolicy.TP_SEQUENCE_SHARDED,
            )
        )
        hook.megatron_distributed_info = info
        metadata = DMIMetadataContext(
            max_num_microbatches=1,
            max_batch_size=1,
            num_scopes=1,
            dims={DimSpec.SEQ: 8},
            megatron_distributed_info=info,
            tp_sequence_sharded_enabled=True,
            device="cpu",
        )
        adaptor = _make_adaptor(
            FakeEngine(),
            "train-run",
            dims={DimSpec.SEQ: 8, DimSpec.BATCH: 1},
        )
        adaptor.attach_hooks(
            model_hooks=(
                MegatronHookBinding(hook=hook, record_shard_rank=tp_rank),
            ),
            iteration_hooks=(),
            metadata_context=metadata,
        )
        return adaptor._producer_semantics(
            hook=hook,
            output_id=FIRST_RECORD_OUTPUT_ID,
            output_spec=hook.spec.outputs[0],
        )

    rank0 = build_semantics(0)
    rank1 = build_semantics(1)
    assert (rank0.tp_sequence_start, rank0.tp_sequence_length) == (0, 4)
    assert (rank1.tp_sequence_start, rank1.tp_sequence_length) == (4, 4)
    assert rank0.signature != rank1.signature


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph requires CUDA")
def test_tp_sequence_local_valid_count_updates_inside_cuda_graph():
    info = _tp_sequence_distributed_info(
        tp_rank=1, sequence_parallel_enabled=True
    )
    metadata = DMIMetadataContext(
        max_num_microbatches=1,
        max_batch_size=2,
        num_scopes=1,
        dims={DimSpec.SEQ: 8},
        megatron_distributed_info=info,
        tp_sequence_sharded_enabled=True,
        device="cuda",
    )
    metadata.begin_iteration(1)
    metadata.ingest_microbatch(0, {"valid_count": [7, 2]})
    torch.cuda.synchronize()
    metadata.enter_scope("fwd", 0, 0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        metadata.enter_scope("fwd", 0, 0)

    metadata.load_source_microbatch(0, {"valid_count": [5, 8]})
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(
        metadata.current("tp_seq_sharded_valid_count", "fwd", 0).cpu(),
        torch.tensor([1, 4]),
    )


def test_prepare_immediate_output_pushes_one_metadata_row_for_current_event():
    engine = FakeEngine()
    model = TinyModel()
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_model(model, hook_selection="router-summary")
    adaptor.set_current_event(
        MegatronTrainingContext(
            global_batch_id=7,
            microbatch_id=3,
            valid_counts=[5, 2],
            direction="fwd",
            dp_rank=1,
            shard_rank=0,
            token_start=0,
        )
    )

    model.router0(torch.ones(2, 4))

    expected_bytes = align_up(
        2 * 4 * torch.empty((), dtype=torch.float32).element_size(), 16
    )
    assert engine.record_runtime.reservation_calls == [(expected_bytes, 1)]
    assert len(engine.record_runtime.emit_calls) == 1
    entry, metadata, _output = engine.record_runtime.emit_calls[0]
    assert entry.output_id == FIRST_RECORD_OUTPUT_ID
    assert entry.output_shape == (2, 4)
    assert entry.dtype is torch.float32
    assert entry.storage is OutputStorage.TENSOR
    assert entry.transport_type is TransportType.IDENTITY
    assert entry.record_type is RecordType.PER_SAMPLE
    assert metadata.direction == "fwd"
    assert metadata.phase == "train"
    assert metadata.global_batch_id == 7
    assert metadata.dp_rank == 1
    assert metadata.microbatch_id == 3
    assert metadata.layer_no == 0
    assert metadata.shard_rank == 0
    assert metadata.token_start == 0
    assert metadata.attempt_id == 0
    assert metadata.invocation_id == 0
    assert metadata.valid_counts == (5, 2)
    assert metadata.dataset_ids == ()
    assert metadata.model_id == "train-run"


def test_eager_phase_filter_queues_only_eligible_hook():
    engine = FakeEngine()
    model = TinyMultiHookModel()
    model.b.hook_phase = HookPhase.BWD
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_model(model, hook_selection="full")
    adaptor.set_current_event(
        MegatronTrainingContext(
            global_batch_id=0,
            microbatch_id=0,
            valid_counts=[6, 4],
            direction="bwd",
        )
    )

    model.b(torch.ones(2))
    model.a(torch.ones(2, 4))

    assert len(engine.record_runtime.emit_calls) == 1
    entry, metadata, _output = engine.record_runtime.emit_calls[0]
    assert entry.output_id == FIRST_RECORD_OUTPUT_ID + 1
    assert metadata.direction == "bwd"
    assert metadata.phase == "train"
    assert engine.record_runtime.reservation_calls == [(16, 1)]


def test_eager_non_suppressing_hook_emits_in_backward_event():
    engine = FakeEngine()
    model = TinyNoRecomputeSuppressModel()
    adaptor = _make_adaptor(engine, "train-run", dims={DimSpec.BATCH: 2})
    adaptor.attach_model(model, hook_selection="loss-summary")
    adaptor.set_current_event(
        MegatronTrainingContext(
            global_batch_id=3,
            microbatch_id=1,
            valid_counts=[1, 1],
            direction="bwd",
        )
    )

    model.loss(torch.ones(2, 1))

    assert len(engine.record_runtime.emit_calls) == 1
    entry, metadata, _output = engine.record_runtime.emit_calls[0]
    assert entry.output_id == FIRST_RECORD_OUTPUT_ID
    assert metadata.direction == "fwd"


def test_prepare_immediate_output_raises_without_active_event():
    engine = FakeEngine()
    model = TinyModel()
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_model(model, hook_selection="router-summary")

    with pytest.raises(RuntimeError, match="active schedule event"):
        model.router0(torch.ones(2, 4))

    assert engine.record_runtime.reservation_calls == []
    assert engine.record_runtime.emit_calls == []


def test_prepare_immediate_output_accepts_public_cpu_direct_completion():
    engine = FakeEngine()
    model = TinyModel()
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_model(model, hook_selection="router-summary")
    adaptor.set_current_event(
        MegatronTrainingContext(
            global_batch_id=0,
            microbatch_id=0,
            valid_counts=[6, 4],
        )
    )

    model.router0(torch.ones(2, 4))

    assert len(engine.record_runtime.emit_calls) == 1
    assert engine.record_runtime.reservation_calls == [(32, 1)]


def test_eager_retained_recompute_uses_semantic_fwd_direction_and_invocation_ids():
    engine = FakeEngine()
    model = TinyNoRecomputeSuppressModel()
    adaptor = _make_adaptor(engine, "train-run", dims={DimSpec.BATCH: 2})
    adaptor.attach_model(
        model,
        hook_selection="loss-summary",
        activation_recompute_enabled=True,
    )
    adaptor.begin_attempt(phase="train", global_batch_id=5, attempt_id=0)

    for schedule_direction in ("fwd", "bwd"):
        adaptor.set_current_event(
            MegatronTrainingContext(
                global_batch_id=5,
                microbatch_id=1,
                valid_counts=(1, 1),
                attempt_id=0,
                direction=schedule_direction,
                phase="train",
            )
        )
        model.loss(torch.ones(2, 1))

    calls = engine.record_runtime.emit_calls
    assert len(calls) == 2
    assert [metadata.direction for _entry, metadata, _output in calls] == [
        "fwd",
        "fwd",
    ]
    assert [metadata.attempt_id for _entry, metadata, _output in calls] == [0, 0]
    assert [metadata.invocation_id for _entry, metadata, _output in calls] == [0, 1]
    adaptor.end_attempt(attempt_id=0)


def test_capture_warmup_records_plan_without_metadata_push():
    engine = FakeEngine()
    model = TinyModel()
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_model(model, hook_selection="router-summary")

    adaptor.begin_capture_plan(warmup_enabled=True)
    model.router0(torch.ones(2, 4))
    plan = adaptor.finish_capture_plan()

    assert adaptor.hook_runtime.mode == HookRuntimeMode.EAGER_IMMEDIATE
    assert engine.capture_enabled_calls == [False, True]
    assert plan.task_count == 1
    assert plan.entries[0].output_id == FIRST_RECORD_OUTPUT_ID
    assert adaptor._plan_semantics(plan)[0].act_name == "router_probs_mean"
    assert plan.entries[0].input_shape == (2, 4)
    assert plan.entries[0].output_shape == (2, 4)
    assert engine.record_runtime.reservation_calls == []
    assert engine.record_runtime.emit_calls == []


def test_capture_without_warmup_records_and_pushes_metadata():
    engine = FakeEngine()
    model = TinyModel()
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_model(model, hook_selection="router-summary")
    adaptor.set_current_event(
        MegatronTrainingContext(
            global_batch_id=11,
            microbatch_id=2,
            valid_counts=[5, 3],
            direction="fwd",
        )
    )

    adaptor.begin_capture_plan(
        warmup_enabled=False,
        capture_direction=HookPhase.FWD,
    )
    model.router0(torch.ones(2, 4))
    plan = adaptor.finish_capture_plan()

    expected_bytes = align_up(
        2 * 4 * torch.empty((), dtype=torch.float32).element_size(), 16
    )
    assert engine.capture_enabled_calls == [True, True]
    assert plan.task_count == 1
    assert engine.record_runtime.reservation_calls == [(expected_bytes, 1)]
    assert len(engine.record_runtime.emit_calls) == 1
    entry, metadata, _output = engine.record_runtime.emit_calls[0]
    assert entry.output_id == FIRST_RECORD_OUTPUT_ID
    assert metadata.direction == "fwd"
    assert metadata.phase == "train"
    assert metadata.global_batch_id == 11


def test_capture_plan_follows_actual_hook_call_order():
    engine = FakeEngine()
    model = TinyMultiHookModel()
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_model(model, hook_selection="full")

    adaptor.begin_capture_plan(warmup_enabled=True)
    model.b(torch.ones(2))
    model.a(torch.ones(2, 4))
    plan = adaptor.finish_capture_plan()

    assert [item.act_name for item in adaptor._plan_semantics(plan)] == [
        "summary_b",
        "summary_a",
    ]
    assert [entry.output_id for entry in plan.entries] == [
        FIRST_RECORD_OUTPUT_ID + 1,
        FIRST_RECORD_OUTPUT_ID,
    ]


def test_local_capture_keeps_only_hooks_eligible_for_capture_direction():
    engine = FakeEngine()
    model = TinyMultiHookModel()
    model.b.hook_phase = HookPhase.BWD
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_model(model, hook_selection="full")

    adaptor.begin_capture_plan(
        warmup_enabled=True,
        capture_direction=HookPhase.FWD,
    )
    model.b(torch.ones(2))
    model.a(torch.ones(2, 4))
    fwd_plan = adaptor.finish_capture_plan()

    adaptor.begin_capture_plan(
        warmup_enabled=True,
        capture_direction=HookPhase.BWD,
    )
    model.a(torch.ones(2, 4))
    model.b(torch.ones(2))
    bwd_plan = adaptor.finish_capture_plan()

    assert [item.act_name for item in adaptor._plan_semantics(fwd_plan)] == [
        "summary_a"
    ]
    assert [item.act_name for item in adaptor._plan_semantics(bwd_plan)] == [
        "summary_b"
    ]


def test_local_capture_keeps_non_suppressing_hook_in_backward_plan():
    engine = FakeEngine()
    model = TinyNoRecomputeSuppressModel()
    adaptor = _make_adaptor(engine, "train-run", dims={DimSpec.BATCH: 2})
    adaptor.attach_model(model, hook_selection="loss-summary")

    adaptor.begin_capture_plan(
        warmup_enabled=True,
        capture_direction=HookPhase.BWD,
    )
    model.loss(torch.ones(2, 1))
    plan = adaptor.finish_capture_plan()

    assert plan.task_count == 1
    assert adaptor._plan_semantics(plan)[0].suppress_recompute is False


def test_full_iteration_capture_records_event_coordinates():
    engine = FakeEngine()
    model = TinyModel()
    model.router0.hook_phase = HookPhase.BWD
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_model(model, hook_selection="router-summary")
    adaptor.set_current_event(
        MegatronTrainingContext(
            global_batch_id=3,
            microbatch_id=1,
            valid_counts=[5, 3],
            direction="bwd",
            scope_id=2,
            dp_rank=4,
            shard_rank=7,
            token_start=9,
        )
    )

    adaptor.begin_capture_plan(warmup_enabled=True, capture_event_context=True)
    model.router0(torch.ones(2, 4))
    plan = adaptor.finish_capture_plan()

    assert isinstance(plan, MegatronFullIterationPlan)
    assert plan.output_count == 1
    event = plan.entries[0].event
    assert event.direction == "bwd"
    assert event.microbatch_id == 1
    assert event.scope_id == 2
    assert event.dp_rank == 4
    assert event.shard_rank == 7
    assert event.token_start == 9
    assert not hasattr(event, "valid_counts")


def test_full_iteration_retained_recompute_allocates_in_captured_producer_order():
    engine = FakeEngine()
    model = TinyNoRecomputeSuppressModel()
    adaptor = _make_adaptor(engine, "train-run", dims={DimSpec.BATCH: 2})
    adaptor.attach_model(
        model,
        hook_selection="loss-summary",
        activation_recompute_enabled=True,
    )
    adaptor.begin_capture_plan(warmup_enabled=True, capture_event_context=True)
    for schedule_direction in ("fwd", "bwd"):
        adaptor.set_current_event(
            MegatronTrainingContext(
                global_batch_id=5,
                microbatch_id=0,
                valid_counts=(1, 1),
                attempt_id=0,
                direction=schedule_direction,
                phase="train",
            )
        )
        model.loss(torch.ones(2, 1))
    plan = adaptor.finish_capture_plan()
    assert isinstance(plan, MegatronFullIterationPlan)
    assert len(plan.entries) == 2
    assert [item.record_direction for item in plan._semantics] == ["fwd", "fwd"]
    assert [entry.event.direction for entry in plan.entries] == ["fwd", "bwd"]

    adaptor.begin_attempt(phase="train", global_batch_id=5, attempt_id=0)
    contexts = [
        entry.event.to_context(
            global_batch_id=5,
            valid_counts=(1, 1),
            attempt_id=0,
        )
        for entry in plan.entries
    ]
    assert adaptor.prepare_full_iteration_replay(
        plan,
        contexts,
    ) is StepReservation.RESERVED
    _replay_plan, metadata = engine.record_runtime.replay_calls[0]
    assert [item.direction for item in metadata] == ["fwd", "fwd"]
    assert [item.invocation_id for item in metadata] == [0, 1]
    adaptor.end_attempt(attempt_id=0)


def _retained_recompute_adaptor():
    engine = FakeEngine()
    model = TinyNoRecomputeSuppressModel()
    adaptor = _make_adaptor(engine, "train-run", dims={DimSpec.BATCH: 2})
    adaptor.attach_model(
        model,
        hook_selection="loss-summary",
        activation_recompute_enabled=True,
    )
    return engine, model, adaptor


def _retained_recompute_context(direction="fwd", microbatch_id=0):
    return MegatronTrainingContext(
        global_batch_id=5,
        microbatch_id=microbatch_id,
        valid_counts=(1, 1),
        attempt_id=0,
        direction=direction,
        phase="train",
    )


def _full_iteration_replay():
    """Forward and recompute of one hook in one full-iteration plan: one key, ids 0 and 1."""
    engine, model, adaptor = _retained_recompute_adaptor()
    adaptor.begin_capture_plan(warmup_enabled=True, capture_event_context=True)
    for direction in ("fwd", "bwd"):
        adaptor.set_current_event(_retained_recompute_context(direction))
        model.loss(torch.ones(2, 1))
    plan = adaptor.finish_capture_plan()
    adaptor.begin_attempt(phase="train", global_batch_id=5, attempt_id=0)
    contexts = [
        entry.event.to_context(global_batch_id=5, valid_counts=(1, 1), attempt_id=0)
        for entry in plan.entries
    ]
    return engine, lambda: adaptor.prepare_full_iteration_replay(plan, contexts)


def _two_entry_replay():
    """One captured graph that runs the hook twice: two entries of one key, ids 0 and 1."""
    engine, model, adaptor = _retained_recompute_adaptor()
    adaptor.set_current_event(_retained_recompute_context())
    adaptor.begin_capture_plan(warmup_enabled=True, capture_direction=HookPhase.FWD)
    model.loss(torch.ones(2, 1))
    model.loss(torch.ones(2, 1))
    plan = adaptor.finish_capture_plan()
    assert len(plan.entries) == 2
    adaptor.begin_attempt(phase="train", global_batch_id=5, attempt_id=0)
    adaptor.set_current_event(_retained_recompute_context(microbatch_id=1))
    return engine, lambda: adaptor.prepare_replay(plan, plan_direction=HookPhase.FWD)


def _refuse_replay(runtime):
    replay = runtime.prepare_replay

    def refused(*args, **kwargs):
        replay(*args, **kwargs)
        raise ValueError("replay refused")

    runtime.prepare_replay = refused
    return replay


@pytest.mark.parametrize("build", [_full_iteration_replay, _two_entry_replay],
                         ids=["full_iteration", "two_entries"])
@pytest.mark.parametrize("outcome", ["refused", "oversized", "skipped"])
def test_retry_of_an_unscheduled_replay_keeps_invocation_ids(build, outcome):
    engine, replay = build()
    runtime = engine.record_runtime
    if outcome == "refused":
        original = _refuse_replay(runtime)
        with pytest.raises(ValueError, match="refused"):
            replay()
        runtime.prepare_replay = original
    else:
        runtime.replay_result = StepReservation[outcome.upper()]
        assert replay() is runtime.replay_result
        runtime.replay_result = StepReservation.RESERVED
    assert [item.invocation_id for item in runtime.replay_calls[-1][1]] == [0, 1]

    assert replay() is StepReservation.RESERVED
    assert [item.invocation_id for item in runtime.replay_calls[-1][1]] == [0, 1]


@pytest.mark.parametrize("path", ["eager", "capture"])
def test_retry_of_a_skipped_emit_keeps_invocation_ids(monkeypatch, path):
    engine, model, adaptor = _retained_recompute_adaptor()
    runtime = engine.record_runtime
    adaptor.begin_attempt(phase="train", global_batch_id=5, attempt_id=0)
    adaptor.set_current_event(_retained_recompute_context())
    if path == "capture":  # A capture without warmup emits each output while it records it.
        adaptor.begin_capture_plan(warmup_enabled=False, capture_direction=HookPhase.FWD)
    skipped = []
    monkeypatch.setattr(
        runtime, "_emit_prepared_output",
        lambda entry, metadata, output, *, reservation_bytes:
            skipped.append(metadata.invocation_id) or StepReservation.SKIPPED,
    )
    model.loss(torch.ones(2, 1))
    assert skipped == [0]

    monkeypatch.undo()
    for direction in ("fwd", "bwd"):
        adaptor.set_current_event(_retained_recompute_context(direction))
        model.loss(torch.ones(2, 1))
    assert [metadata.invocation_id for _entry, metadata, _output in runtime.emit_calls] == [0, 1]


def test_full_iteration_replay_pushes_per_entry_current_contexts():
    engine = FakeEngine()
    model = TinyMultiHookModel()
    model.b.hook_phase = HookPhase.BWD
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_hooks(
        model_hooks=[
            MegatronHookBinding(hook=model.a, record_shard_rank=5),
            MegatronHookBinding(hook=model.b, record_shard_rank=7),
        ],
        iteration_hooks=[],
    )

    adaptor.set_current_event(
        MegatronTrainingContext(global_batch_id=0, microbatch_id=0, valid_counts=[1, 1])
    )
    adaptor.begin_capture_plan(warmup_enabled=True, capture_event_context=True)
    model.a(torch.ones(2, 4))
    adaptor.set_current_event(
        MegatronTrainingContext(
            global_batch_id=0,
            microbatch_id=1,
            valid_counts=[1, 1],
            direction="bwd",
            scope_id=3,
        )
    )
    model.b(torch.ones(2))
    plan = adaptor.finish_capture_plan()

    contexts = [
        plan.entries[0].event.to_context(global_batch_id=9, valid_counts=[6, 5]),
        plan.entries[1].event.to_context(global_batch_id=9, valid_counts=[4, 3]),
    ]
    decision = adaptor.prepare_full_iteration_replay(plan, contexts)

    assert decision is StepReservation.RESERVED
    assert engine.record_runtime.reservation_calls == [
        (plan.total_aligned_nbytes, plan.output_count)
    ]
    replay_plan, metadata = engine.record_runtime.replay_calls[0]
    assert [entry.output_id for entry in replay_plan.entries] == [
        FIRST_RECORD_OUTPUT_ID,
        FIRST_RECORD_OUTPUT_ID + 1,
    ]
    assert [item.direction for item in metadata] == ["fwd", "bwd"]
    assert [item.phase for item in metadata] == ["train", "train"]
    assert [item.global_batch_id for item in metadata] == [9, 9]
    assert [item.microbatch_id for item in metadata] == [0, 1]
    assert [item.shard_rank for item in metadata] == [5, 7]
    assert [item.attempt_id for item in metadata] == [0, 0]
    assert [item.invocation_id for item in metadata] == [0, 0]
    assert [item.valid_counts for item in metadata] == [(6, 5), (4, 3)]
    assert [item.dataset_ids for item in metadata] == [(), ()]
    assert [entry.output_shape for entry in replay_plan.entries] == [(2, 4), (2,)]
    assert [entry.record_type for entry in replay_plan.entries] == [
        RecordType.PER_SAMPLE,
        RecordType.PER_SAMPLE,
    ]
    assert [item.model_id for item in metadata] == ["train-run", "train-run"]


def test_full_iteration_replay_fallback_does_not_publish_metadata():
    engine = FakeEngine(replay_result=StepReservation.OVERSIZED)
    model = TinyModel()
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_model(model, hook_selection="router-summary")
    adaptor.set_current_event(
        MegatronTrainingContext(global_batch_id=0, microbatch_id=0, valid_counts=[1, 1])
    )
    adaptor.begin_capture_plan(warmup_enabled=True, capture_event_context=True)
    model.router0(torch.ones(2, 4))
    plan = adaptor.finish_capture_plan()

    decision = adaptor.prepare_full_iteration_replay(
        plan,
        [plan.entries[0].event.to_context(global_batch_id=1, valid_counts=[7, 2])],
    )

    assert decision is StepReservation.OVERSIZED
    assert engine.record_runtime.reservation_calls == [
        (plan.total_aligned_nbytes, plan.output_count)
    ]
    assert engine.record_runtime.published_replay_metadata == []


def test_prepare_replay_reserves_and_pushes_plan_metadata_in_plan_order():
    engine = FakeEngine()
    model = TinyMultiHookModel()
    model.a.hook_phase = HookPhase.BWD
    model.b.hook_phase = HookPhase.BWD
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_hooks(
        model_hooks=[
            MegatronHookBinding(hook=model.a, record_shard_rank=5),
            MegatronHookBinding(hook=model.b, record_shard_rank=7),
        ],
        iteration_hooks=[],
    )

    adaptor.begin_capture_plan(
        warmup_enabled=True,
        capture_direction=HookPhase.BWD,
    )
    model.b(torch.ones(2))
    model.a(torch.ones(2, 4))
    plan = adaptor.finish_capture_plan()

    ctx = MegatronTrainingContext(
        global_batch_id=9,
        microbatch_id=4,
        valid_counts=[6, 1],
        direction="bwd",
        dp_rank=3,
        shard_rank=2,
        token_start=8,
    )
    decision = adaptor.prepare_replay(
        plan,
        ctx,
        plan_direction=HookPhase.BWD,
    )

    assert decision is StepReservation.RESERVED
    assert engine.record_runtime.reservation_calls == [
        (plan.total_reservation_bytes, plan.task_count)
    ]
    replay_plan, metadata = engine.record_runtime.replay_calls[0]
    assert [entry.output_id for entry in replay_plan.entries] == [
        FIRST_RECORD_OUTPUT_ID + 1,
        FIRST_RECORD_OUTPUT_ID,
    ]
    assert [item.direction for item in metadata] == ["bwd", "bwd"]
    assert [item.phase for item in metadata] == ["train", "train"]
    assert [item.global_batch_id for item in metadata] == [9, 9]
    assert [item.dp_rank for item in metadata] == [3, 3]
    assert [item.microbatch_id for item in metadata] == [4, 4]
    assert [item.layer_no for item in metadata] == [0, 0]
    assert [item.shard_rank for item in metadata] == [7, 5]
    assert [item.token_start for item in metadata] == [8, 8]
    assert [item.attempt_id for item in metadata] == [0, 0]
    assert [item.invocation_id for item in metadata] == [0, 0]
    assert [item.valid_counts for item in metadata] == [(6, 1), (6, 1)]
    assert [item.dataset_ids for item in metadata] == [(), ()]
    assert [entry.output_shape for entry in replay_plan.entries] == [(2,), (2, 4)]
    assert [entry.transport_type for entry in replay_plan.entries] == [
        TransportType.IDENTITY,
        TransportType.IDENTITY,
    ]
    assert [entry.dtype for entry in replay_plan.entries] == [
        torch.float32,
        torch.float32,
    ]
    assert [entry.storage for entry in replay_plan.entries] == [
        OutputStorage.TENSOR,
        OutputStorage.TENSOR,
    ]
    assert [entry.record_type for entry in replay_plan.entries] == [
        RecordType.PER_SAMPLE,
        RecordType.PER_SAMPLE,
    ]
    assert [item.model_id for item in metadata] == ["train-run", "train-run"]


def test_forward_plan_replayed_in_backward_queues_only_non_suppressing_entries():
    engine = FakeEngine()
    gated = TinyModel()
    always = TinyNoRecomputeSuppressModel()
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_model(
        [gated, always],
        hook_selection="router-summary,loss-summary",
    )

    adaptor.begin_capture_plan(
        warmup_enabled=True,
        capture_direction=HookPhase.FWD,
    )
    gated.router0(torch.ones(2, 4))
    always.loss(torch.ones(2, 1))
    plan = adaptor.finish_capture_plan()

    decision = adaptor.prepare_replay(
        plan,
        MegatronTrainingContext(
            global_batch_id=5,
            microbatch_id=2,
            valid_counts=[1, 1],
            direction="bwd",
        ),
        plan_direction=HookPhase.FWD,
    )

    assert decision is StepReservation.RESERVED
    assert [item.suppress_recompute for item in adaptor._plan_semantics(plan)] == [
        True,
        False,
    ]
    assert engine.record_runtime.reservation_calls == [(16, 1)]
    replay_plan, metadata = engine.record_runtime.replay_calls[0]
    assert [entry.output_id for entry in replay_plan.entries] == [
        FIRST_RECORD_OUTPUT_ID + 1
    ]
    assert [item.direction for item in metadata] == ["fwd"]


def test_forward_plan_replayed_in_backward_is_noop_when_all_entries_are_gated():
    engine = FakeEngine()
    model = TinyModel()
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_model(model, hook_selection="router-summary")
    adaptor.begin_capture_plan(
        warmup_enabled=True,
        capture_direction=HookPhase.FWD,
    )
    model.router0(torch.ones(2, 4))
    plan = adaptor.finish_capture_plan()

    decision = adaptor.prepare_replay(
        plan,
        MegatronTrainingContext(
            global_batch_id=5,
            microbatch_id=2,
            valid_counts=[1, 1],
            direction="bwd",
        ),
        plan_direction=HookPhase.FWD,
    )

    assert decision is StepReservation.SKIPPED
    assert engine.record_runtime.reservation_calls == []
    assert engine.record_runtime.replay_calls == []


def test_prepare_replay_uses_current_context_when_ctx_is_omitted():
    engine = FakeEngine()
    model = TinyModel()
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_model(model, hook_selection="router-summary")
    adaptor.begin_capture_plan(
        warmup_enabled=True,
        capture_direction=HookPhase.FWD,
    )
    model.router0(torch.ones(2, 4))
    plan = adaptor.finish_capture_plan()

    adaptor.set_current_event(
        MegatronTrainingContext(
            global_batch_id=2,
            microbatch_id=1,
            valid_counts=[5, 3],
        )
    )

    assert (
        adaptor.prepare_replay(plan, plan_direction=HookPhase.FWD)
        is StepReservation.RESERVED
    )
    replay_plan, metadata = engine.record_runtime.replay_calls[0]
    assert [entry.output_id for entry in replay_plan.entries] == [
        FIRST_RECORD_OUTPUT_ID
    ]
    assert [item.global_batch_id for item in metadata] == [2]


def test_prepare_replay_raises_without_active_context():
    engine = FakeEngine()
    model = TinyModel()
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_model(model, hook_selection="router-summary")
    adaptor.begin_capture_plan(
        warmup_enabled=True,
        capture_direction=HookPhase.FWD,
    )
    model.router0(torch.ones(2, 4))
    plan = adaptor.finish_capture_plan()

    with pytest.raises(RuntimeError, match="active schedule event"):
        adaptor.prepare_replay(plan, plan_direction=HookPhase.FWD)

    assert engine.record_runtime.reservation_calls == []
    assert engine.record_runtime.replay_calls == []


def test_prepare_replay_signature_mismatch_hard_fails_before_reservation():
    engine = FakeEngine()
    model = TinyMultiHookModel()
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_model(model, hook_selection="full")

    adaptor.begin_capture_plan(
        warmup_enabled=True,
        capture_direction=HookPhase.FWD,
    )
    model.a(torch.ones(2, 4))
    expected_plan = adaptor.finish_capture_plan()

    adaptor.begin_capture_plan(
        warmup_enabled=True,
        capture_direction=HookPhase.FWD,
    )
    model.b(torch.ones(2))
    actual_plan = adaptor.finish_capture_plan()

    with pytest.raises(ValueError, match="producer plan mismatch"):
        adaptor.prepare_replay(
            actual_plan,
            MegatronTrainingContext(global_batch_id=0, microbatch_id=0, valid_counts=[1, 1]),
            plan_direction=HookPhase.FWD,
            expected_plan=expected_plan,
        )

    assert engine.record_runtime.reservation_calls == []
    assert engine.record_runtime.replay_calls == []


def test_prepare_replay_rejects_runtime_sized_plan_before_reservation():
    engine = FakeEngine()
    model = TinyModel()
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_model(model, hook_selection="router-summary")
    adaptor.begin_capture_plan(
        warmup_enabled=True,
        capture_direction=HookPhase.FWD,
    )
    model.router0(torch.ones(2, 4))
    plan = adaptor.finish_capture_plan()
    dynamic_entry = replace(
        plan.entries[0],
        transport_type=TransportType.PREFIX_STRIP,
        transport_args=(16,),
    )
    dynamic_plan = replace(plan, entries=(dynamic_entry,))

    with pytest.raises(NotImplementedError, match="does not yet support"):
        adaptor.prepare_replay(
            dynamic_plan,
            MegatronTrainingContext(global_batch_id=0, microbatch_id=0, valid_counts=[1, 1]),
            plan_direction=HookPhase.FWD,
        )

    assert engine.record_runtime.reservation_calls == []
    assert engine.record_runtime.replay_calls == []


def test_prepare_replay_capacity_only_does_not_reserve_or_publish_records():
    engine = FakeEngine()
    model = TinyModel()
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_model(model, hook_selection="router-summary")
    adaptor.begin_capture_plan(
        warmup_enabled=True,
        capture_direction=HookPhase.FWD,
    )
    model.router0(torch.ones(2, 4))
    plan = adaptor.finish_capture_plan()

    assert (
        adaptor.prepare_replay_capacity_only(
            plan,
            plan_direction=HookPhase.FWD,
            live_direction=HookPhase.FWD,
        )
        is StepReservation.RESERVED
    )
    assert engine.record_runtime.reservation_calls == []
    assert engine.record_runtime.replay_calls == []

    engine.payload_cap = plan.total_reservation_bytes - 1
    assert (
        adaptor.prepare_replay_capacity_only(
            plan,
            plan_direction=HookPhase.FWD,
            live_direction=HookPhase.FWD,
        )
        is StepReservation.OVERSIZED
    )
    assert engine.record_runtime.reservation_calls == []
    assert engine.record_runtime.replay_calls == []


def test_prepare_replay_oversized_returns_without_record_publication():
    engine = FakeEngine(replay_result=StepReservation.OVERSIZED)
    model = TinyModel()
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_model(model, hook_selection="router-summary")
    adaptor.begin_capture_plan(
        warmup_enabled=True,
        capture_direction=HookPhase.FWD,
    )
    model.router0(torch.ones(2, 4))
    plan = adaptor.finish_capture_plan()

    decision = adaptor.prepare_replay(
        plan,
        MegatronTrainingContext(global_batch_id=0, microbatch_id=0, valid_counts=[1, 1]),
        plan_direction=HookPhase.FWD,
    )

    assert decision is StepReservation.OVERSIZED
    assert engine.record_runtime.reservation_calls == [
        (plan.total_reservation_bytes, plan.task_count)
    ]
    assert engine.record_runtime.published_replay_metadata == []


def test_local_graph_fallback_does_not_consume_retained_invocation_id():
    engine = FakeEngine()
    model = TinyNoRecomputeSuppressModel()
    adaptor = _make_adaptor(engine, "train-run", dims={DimSpec.BATCH: 2})
    adaptor.attach_model(
        model,
        hook_selection="loss-summary",
        activation_recompute_enabled=True,
    )
    adaptor.begin_capture_plan(
        warmup_enabled=True,
        capture_direction=HookPhase.FWD,
    )
    model.loss(torch.ones(2, 1))
    plan = adaptor.finish_capture_plan()
    engine.payload_cap = plan.total_reservation_bytes - 1
    adaptor.begin_attempt(phase="train", global_batch_id=5, attempt_id=0)
    ctx = MegatronTrainingContext(
        global_batch_id=5,
        microbatch_id=1,
        valid_counts=(1, 1),
        attempt_id=0,
        direction="bwd",
        phase="train",
    )

    assert adaptor.prepare_replay(
        plan,
        ctx,
        plan_direction=HookPhase.FWD,
    ) is StepReservation.OVERSIZED
    assert engine.record_runtime.replay_calls == []

    engine.payload_cap = 1 << 30
    assert adaptor.prepare_replay(
        plan,
        ctx,
        plan_direction=HookPhase.FWD,
    ) is StepReservation.RESERVED
    assert len(engine.record_runtime.replay_calls) == 1
    _replay_plan, metadata = engine.record_runtime.replay_calls[0]
    assert [item.direction for item in metadata] == ["fwd"]
    assert [item.invocation_id for item in metadata] == [0]
    adaptor.end_attempt(attempt_id=0)


def test_prepare_replay_empty_plan_is_noop():
    engine = FakeEngine()
    adaptor = _make_adaptor(engine, "train-run")
    adaptor.begin_capture_plan(warmup_enabled=True)
    plan = adaptor.finish_capture_plan()

    decision = adaptor.prepare_replay(
        plan,
        MegatronTrainingContext(global_batch_id=0, microbatch_id=0, valid_counts=[]),
        plan_direction=HookPhase.FWD,
    )

    assert decision is StepReservation.SKIPPED
    assert engine.record_runtime.reservation_calls == []
    assert engine.record_runtime.replay_calls == []


def test_capture_empty_plan_is_valid_but_missing_plan_errors():
    engine = FakeEngine()
    adaptor = _make_adaptor(engine, "train-run")

    adaptor.begin_capture_plan(warmup_enabled=True)
    plan = adaptor.finish_capture_plan()
    assert plan.task_count == 0
    assert plan.entries == ()

    with pytest.raises(RuntimeError, match="capture plan is not active"):
        adaptor.finish_capture_plan()


def test_capture_abort_restores_eager_mode_and_null_mode():
    engine = FakeEngine()
    adaptor = _make_adaptor(engine, "train-run")

    adaptor.begin_capture_plan(warmup_enabled=True)
    assert adaptor.hook_runtime.mode == HookRuntimeMode.CAPTURE_RECORD
    assert engine.capture_enabled_calls == [False]

    adaptor.abort_capture_plan()

    assert adaptor.hook_runtime.mode == HookRuntimeMode.EAGER_IMMEDIATE
    assert engine.capture_enabled_calls == [False, True]


def test_te_capture_session_suppresses_warmup_and_records_each_forward_without_null_toggle():
    engine = FakeEngine()
    model = TinyModel()
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    adaptor.attach_model(model, hook_selection="router-summary")

    adaptor.begin_te_capture_session()
    assert adaptor.te_capture_session_active is True
    model.router0(torch.ones(2, 4))

    adaptor.begin_te_forward_capture()
    model.router0(torch.ones(2, 4))
    plan = adaptor.finish_te_forward_capture()

    model.router0(torch.ones(2, 4))
    assert adaptor.te_capture_session_active is True
    assert adaptor.hook_runtime.mode is HookRuntimeMode.EAGER_IMMEDIATE
    assert plan.task_count == 1
    assert adaptor._plan_semantics(plan)[0].act_name == "router_probs_mean"
    assert engine.capture_enabled_calls == [False]
    assert engine.record_runtime.reservation_calls == []
    assert engine.record_runtime.emit_calls == []

    adaptor.finish_te_capture_session()
    assert adaptor.te_capture_session_active is False
    assert engine.capture_enabled_calls == [False, True]


def test_te_forward_capture_requires_outer_session_and_rejects_nesting():
    adaptor = _make_adaptor(FakeEngine(), "train-run")

    with pytest.raises(RuntimeError, match="active outer session"):
        adaptor.begin_te_forward_capture()

    adaptor.begin_te_capture_session()
    with pytest.raises(RuntimeError, match="already active"):
        adaptor.begin_te_capture_session()
    adaptor.begin_te_forward_capture()
    with pytest.raises(RuntimeError, match="already active"):
        adaptor.begin_te_forward_capture()
    adaptor.abort_te_forward_capture()
    adaptor.finish_te_capture_session()


def test_te_capture_session_cleans_dangling_forward_plan_and_restores_null_mode():
    engine = FakeEngine()
    adaptor = _make_adaptor(engine, "train-run")

    adaptor.begin_te_capture_session()
    adaptor.begin_te_forward_capture()
    with pytest.raises(RuntimeError, match="ended with an active forward plan"):
        adaptor.finish_te_capture_session()

    assert adaptor.te_capture_session_active is False
    assert adaptor.hook_runtime.mode is HookRuntimeMode.EAGER_IMMEDIATE
    assert engine.capture_enabled_calls == [False, True]


@pytest.mark.parametrize(
    ("phase", "direction", "opposite"),
    (
        (HookPhase.FWD, "fwd", "bwd"),
        (HookPhase.BWD, "bwd", "fwd"),
    ),
)
def test_transport_metadata_binding_is_phase_local_and_does_not_leak_between_hooks(
    phase,
    direction,
    opposite,
):
    engine = FakeEngine()
    record_only = _make_hook(
        MegatronHookSpec(
            name="record_only",
            layer_no=0,
            outputs=[
                MegatronOutputSpec(
                    name="record_only",
                    input_shape=[DimSpec.BATCH, 4],
                    dtype=torch.float32,
                )
            ],
            need_token_range=True,
        ),
        hook_phase=phase,
    )
    count_independent = _make_hook(
        MegatronHookSpec(
            name="count_independent",
            layer_no=0,
            outputs=[
                MegatronOutputSpec(
                    name="count_independent",
                    input_shape=[DimSpec.BATCH, 4],
                    dtype=torch.float32,
                )
            ],
            need_token_range=False,
        ),
        hook_phase=phase,
    )
    transport_bound = _make_hook(
        MegatronHookSpec(
            name="seq_prefix_pack",
            layer_no=0,
            outputs=[
                MegatronOutputSpec(
                    name="seq_prefix_pack",
                    input_shape=[DimSpec.SEQ, DimSpec.BATCH, 4],
                    output_shape=[DimSpec.ACTUAL_TOKEN_PACKED, 4],
                    dtype=torch.float32,
                    transport_type=TransportType.SEQ_PREFIX_PACK,
                )
            ],
            need_token_range=False,
        ),
        hook_phase=phase,
    )
    ctx = DMIMetadataContext(
        max_num_microbatches=2,
        max_batch_size=2,
        num_scopes=1,
        device="cpu",
    )
    ctx.begin_iteration(2)
    ctx.ingest_microbatch(0, {"valid_count": [5, 2]})
    ctx.enter_scope("fwd", 0, 0)
    ctx.ingest_microbatch(1, {"valid_count": [7, 3]})
    ctx.enter_scope("bwd", 0, 1)

    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.SEQ: 8},
    )

    adaptor.attach_hooks(
        model_hooks=[
            MegatronHookBinding(record_only),
            MegatronHookBinding(count_independent),
            MegatronHookBinding(transport_bound),
        ],
        iteration_hooks=[],
        metadata_context=ctx,
    )

    bound = getattr(transport_bound, f"valid_count_{direction}")
    expected = ctx.current("valid_count", direction, 0)
    assert bound.data_ptr() == expected.data_ptr()
    assert torch.equal(
        bound,
        torch.tensor([5, 2] if direction == "fwd" else [7, 3]),
    )
    assert not hasattr(transport_bound, f"valid_count_{opposite}")
    assert not hasattr(record_only, "valid_count_fwd")
    assert not hasattr(record_only, "valid_count_bwd")
    assert not hasattr(count_independent, "valid_count_fwd")
    assert not hasattr(count_independent, "valid_count_bwd")

    event = MegatronTrainingContext(
        global_batch_id=7,
        microbatch_id=0,
        valid_counts=(5, 2),
        direction=direction,
    )

    def record_metadata(hook):
        semantics = adaptor._producer_semantics(
            hook=hook,
            output_id=hook._output_ids[0],
            output_spec=hook.spec.outputs[0],
        )
        return adaptor._record_metadata(event, semantics)

    assert record_metadata(record_only).valid_counts == (5, 2)
    assert record_metadata(transport_bound).valid_counts == (5, 2)
    assert record_metadata(count_independent).valid_counts == ()


def test_prefix_strip_preprocess_and_seq_pack_transport_bind_independent_metadata():
    engine = FakeEngine()
    policy = MegatronHookSpec(
        name="mixed_metadata",
        layer_no=0,
        outputs=[
            MegatronOutputSpec(
                name="prefix_output",
                input_shape=[DimSpec.BATCH, 4],
                output_shape=[DimSpec.BATCH, 4],
                dtype=torch.float32,
                transport_type=TransportType.PREFIX_STRIP,
            ),
            MegatronOutputSpec(
                name="packed_output",
                input_shape=[DimSpec.SEQ, DimSpec.BATCH, 4],
                output_shape=[DimSpec.ACTUAL_TOKEN_PACKED, 4],
                dtype=torch.float32,
                transport_type=TransportType.SEQ_PREFIX_PACK,
            ),
        ],
        preprocess_metadata_fields=frozenset(
            {MegatronMetadataField.SEGMENT_METADATA}
        ),
        need_token_range=False,
    )
    hook = _make_hook(policy)
    ctx = DMIMetadataContext(
        max_num_microbatches=1,
        max_batch_size=2,
        num_scopes=1,
        field_specs=(
            valid_count_field_spec(),
            segment_metadata_field_spec(2),
        ),
        device="cpu",
    )
    ctx.begin_iteration(1)
    ctx.ingest_microbatch(
        0,
        {
            "valid_count": [3, 2],
            "segment_metadata": [0, 3, 3, 5],
        },
    )
    ctx.enter_scope("fwd", 0, 0)
    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.SEQ: 8},
    )

    adaptor.attach_hooks(
        model_hooks=[MegatronHookBinding(hook)],
        iteration_hooks=[],
        metadata_context=ctx,
    )

    assert policy.binding_metadata_fields == frozenset(
        {
            MegatronMetadataField.VALID_COUNT,
            MegatronMetadataField.SEGMENT_METADATA,
        }
    )
    assert hook.valid_count_fwd.data_ptr() == ctx.current(
        "valid_count", "fwd", 0
    ).data_ptr()
    segments = ctx.current("segment_metadata", "fwd", 0)
    assert hook.sample_start_ptr_fwd.data_ptr() == segments[:2].data_ptr()
    assert hook.sample_end_ptr_fwd.data_ptr() == segments[2:].data_ptr()
    assert torch.equal(hook.sample_start_ptr_fwd, torch.tensor([0, 3]))
    assert torch.equal(hook.sample_end_ptr_fwd, torch.tensor([3, 5]))
    assert not hasattr(hook, "valid_count_bwd")
    assert not hasattr(hook, "sample_start_ptr_bwd")
    assert not hasattr(hook, "sample_end_ptr_bwd")


def test_attach_model_uses_vp_stage_as_context_scope_for_model_chunks():
    engine = FakeEngine()
    model0 = TinyValidCountBindingModel()
    model1 = TinyValidCountBindingModel()
    model0.vp_stage = 0
    model1.vp_stage = 1
    ctx = DMIMetadataContext(
        max_num_microbatches=1,
        max_batch_size=2,
        num_scopes=2,
        device="cpu",
    )
    ctx.begin_iteration(1)

    adaptor = _make_adaptor(
        engine,
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )

    adaptor.attach_model(
        [model0, model1],
        hook_selection="binding",
        metadata_context=ctx,
    )

    assert model0.router0.valid_count_fwd.data_ptr() == ctx.current(
        "valid_count", "fwd", 0
    ).data_ptr()
    assert model1.router0.valid_count_fwd.data_ptr() == ctx.current(
        "valid_count", "fwd", 1
    ).data_ptr()


def test_invocation_allocator_sequences_each_producer_key_and_resets_per_attempt():
    allocator = InvocationIdAllocator()
    allocator.begin_attempt(
        model_id="train-run",
        phase="train",
        global_batch_id=7,
        attempt_id=0,
    )

    assert _allocate_invocation(allocator) == 0
    assert _allocate_invocation(allocator) == 1
    assert _allocate_invocation(
        allocator,
        output_id=FIRST_RECORD_OUTPUT_ID + 1,
    ) == 0
    assert _allocate_invocation(allocator, microbatch_id=2) == 0
    allocator.end_attempt(attempt_id=0)

    allocator.begin_attempt(
        model_id="train-run",
        phase="train",
        global_batch_id=7,
        attempt_id=1,
    )
    assert _allocate_invocation(allocator, attempt_id=1) == 0
    allocator.end_attempt(attempt_id=1)


def test_invocation_allocator_release_takes_back_only_the_latest_id():
    allocator = InvocationIdAllocator()
    allocator.begin_attempt(model_id="train-run", phase="train", global_batch_id=7, attempt_id=0)
    key = {"model_id": "train-run", "phase": "train", "global_batch_id": 7, "attempt_id": 0,
           "dp_rank": 0, "microbatch_id": 1, "direction": "fwd",
           "output_id": FIRST_RECORD_OUTPUT_ID, "layer_no": 3, "shard_rank": 0, "token_start": 0}
    assert _allocate_invocation(allocator) == 0
    assert _allocate_invocation(allocator) == 1
    allocator.release(0, **key)  # Not the latest id of its key.
    allocator.release(1, **key)
    allocator.release(1, **key)  # A second release changes nothing.
    assert _allocate_invocation(allocator) == 1
    allocator.release(1, **key)
    allocator.release(0, **key)
    assert allocator.is_first(**key, record_type=RecordType.PER_SAMPLE)
    allocator.release(0, **dict(key, global_batch_id=8))  # Another attempt: nothing to take back.
    allocator.end_attempt(attempt_id=0)
    allocator.release(0, **key)  # No active attempt: nothing to take back.


def test_invocation_allocator_rejects_lifecycle_and_outer_coordinate_mismatches():
    allocator = InvocationIdAllocator()
    with pytest.raises(RuntimeError, match="does not match the active attempt"):
        _allocate_invocation(allocator)

    allocator.begin_attempt(
        model_id="train-run",
        phase="train",
        global_batch_id=7,
        attempt_id=0,
    )
    with pytest.raises(RuntimeError, match="already active"):
        allocator.begin_attempt(
            model_id="train-run",
            phase="train",
            global_batch_id=7,
            attempt_id=0,
        )
    with pytest.raises(RuntimeError, match="does not match the active attempt"):
        _allocate_invocation(allocator, global_batch_id=8)
    with pytest.raises(RuntimeError, match="ended the wrong attempt"):
        allocator.end_attempt(attempt_id=1)
    allocator.end_attempt(attempt_id=0)


def test_invocation_allocator_disabled_path_returns_zero_without_building_a_key():
    class ExplodingModelId:
        def __str__(self):
            raise AssertionError("disabled invocation path accessed model_id")

    adaptor = _make_adaptor(
        FakeEngine(),
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    model = TinyModel()
    adaptor.attach_model(model, hook_selection="router-summary")
    assert adaptor.invocation_allocator is None
    ctx = MegatronTrainingContext(
        global_batch_id=7,
        microbatch_id=0,
        valid_counts=(1, 1),
    )
    semantic = adaptor._producer_semantics(
        hook=model.router0,
        output_id=model.router0._output_ids[0],
        output_spec=model.router0.spec.outputs[0],
    )

    invocation_id = adaptor._allocate_invocation_id(
        ctx,
        semantic=semantic,
        dp_rank=0,
        shard_rank=0,
        token_start=0,
        model_id=ExplodingModelId(),
    )

    assert invocation_id == 0


def test_attach_constructs_allocator_only_for_retained_recompute_hooks():
    suppressing = _make_adaptor(
        FakeEngine(),
        "train-run",
        dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4},
    )
    suppressing.attach_model(
        TinyModel(),
        hook_selection="router-summary",
        activation_recompute_enabled=True,
    )
    assert suppressing.invocation_allocator is None

    retained = _make_adaptor(
        FakeEngine(),
        "train-run",
        dims={DimSpec.BATCH: 2},
    )
    retained.attach_model(
        TinyNoRecomputeSuppressModel(),
        hook_selection="loss-summary",
        activation_recompute_enabled=True,
    )
    assert isinstance(retained.invocation_allocator, InvocationIdAllocator)

    recompute_disabled = _make_adaptor(
        FakeEngine(),
        "train-run",
        dims={DimSpec.BATCH: 2},
    )
    recompute_disabled.attach_model(
        TinyNoRecomputeSuppressModel(),
        hook_selection="loss-summary",
        activation_recompute_enabled=False,
    )
    assert recompute_disabled.invocation_allocator is None


@pytest.mark.parametrize("returned", ["tensor", "tuple", "hook_output"])
def test_direct_packed_metadata_for_tuple_and_hook_output_hooks(returned):
    from dmi.hooks.record import HookOutput
    from dmi_megatron_integration.metadata_context import DMIMetadataContext
    preprocess = {
        "tensor": None,
        "tuple": lambda x: (x, torch.zeros(1)),
        "hook_output": lambda x: HookOutput(x),
    }[returned]
    hook = _make_hook(MegatronHookSpec(name="h", layer_no=0, outputs=[
        MegatronOutputSpec(name="h", input_shape=[DimSpec.SEQ, DimSpec.BATCH, 4], output_shape=[-1, 4],
                           dtype=torch.float32, transport_type=TransportType.SEQ_PREFIX_PACK)],
        preprocess=preprocess))
    context = DMIMetadataContext(max_num_microbatches=1, max_batch_size=2, num_scopes=1,
                                 dims={DimSpec.SEQ: 8}, device=torch.device("cpu"))
    context.set_active_fields(("valid_count",))
    adaptor = _make_adaptor(FakeEngine(), "t", dims={DimSpec.SEQ: 8, DimSpec.BATCH: 2})
    adaptor.attach_hooks(model_hooks=(MegatronHookBinding(hook=hook),), iteration_hooks=(),
                         metadata_context=context)
    adaptor.configure_eager_direct_packed_metadata(True)
    context.begin_iteration(1)
    context.ingest_microbatch(0, {"valid_count": (3, 2)})
    assert adaptor.eager_direct_packed_allowed("valid")
    context.skip_packed_current_copies = True
    context.enter_scope("fwd", 0, 0)
    context.skip_packed_current_copies = False
    adaptor.set_direct_packed_microbatch(0)
    valid, prefix = hook.spec.preprocess(torch.zeros(8, 2, 4)).producer_meta
    assert valid.tolist() == [3, 2]
    assert prefix.tolist() == [0, 3, 5]


@pytest.mark.parametrize("model_cls,selection,recompute,expected", [
    ("TinyModel", "router-summary", True, False),
    ("TinyNoRecomputeSuppressModel", "loss-summary", True, True),
    ("TinyNoRecomputeSuppressModel", "loss-summary", False, False),
])
def test_attach_refreshes_forward_metadata_only_for_retained_recompute(
    model_cls, selection, recompute, expected,
):
    from dmi_megatron_integration.metadata_context import DMIMetadataContext
    context = DMIMetadataContext(max_num_microbatches=1, max_batch_size=2, num_scopes=1,
                                 device="cpu")
    adaptor = _make_adaptor(FakeEngine(), "train-run",
                            dims={DimSpec.BATCH: 2, DimSpec.NUM_EXPERTS: 4})
    adaptor.attach_model(globals()[model_cls](), hook_selection=selection,
                         metadata_context=context, activation_recompute_enabled=recompute)
    assert context.refresh_forward_on_backward is expected
    assert (adaptor.invocation_allocator is not None) is expected
