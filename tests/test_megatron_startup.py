from __future__ import annotations

import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from dmi.api.v1 import HookPointV1, OutputSizingMode, OutputStorage, RecordType, TransportType

from dmi_megatron_integration.adapter import MegatronHookBinding
from dmi_megatron_integration.hooks.selection import parse_hook_selection
from dmi_megatron_integration.hooks.specs import (
    DimSpec,
    HookInputLayout,
    HookLayerPlacement,
    HookPhase,
    MegatronDistributedInfo,
    MegatronMetadataField,
    MegatronHookSpec,
    MegatronOutputSpec,
    ShardPolicy,
)
from dmi_megatron_integration.metadata_context import (
    DMIMetadataContext,
    LocalMetadataPropagator,
)
from dmi_megatron_integration.schedule_runtime import (
    MegatronScheduleRuntime,
    get_active_megatron_schedule_runtime,
    set_active_megatron_schedule_runtime,
)
from dmi_megatron_integration.records.format import required_record_metadata_fields
from dmi_megatron_integration.startup import (
    MegatronDMIConfig,
    MegatronRankContext,
    _MetadataRequirementReport,
    _active_hooks_for_rank,
    _select_hook_layers,
    _gather_metadata_requirement_reports,
    _local_metadata_requirement_report,
    _make_hook,
    _metadata_field_specs_from_requirements,
    _megatron_hook_spec,
    _install_loss_summary_hook,
    _install_token_loss_hook,
    _install_input_token_ids_hook,
    _install_moe_inverse_map_hooks,
    _install_hidden_state_hooks,
    _install_resid_final_hooks,
    _vocab_logits_dtype,
    _apply_recompute_hook_policy,
    _resolve_dataset_provenance_modes,
    _resolve_metadata_requirements,
    _router_logits_dtype,
    resolve_megatron_dmi_config,
    resolve_model_id,
    setup_megatron_dmi,
)
from dmi_megatron_integration.topology.ep_topology_manifest import (
    load_ep_topology_manifest,
)


CONSTANT_PROVENANCE = (
    "train=constant-zero,valid=constant-zero,test=constant-zero"
)


class FakeDist:
    def __init__(
        self,
        *,
        initialized=True,
        rank=0,
        world_size=1,
        all_gather_results=None,
    ):
        self.initialized = initialized
        self.rank = rank
        self.world_size = world_size
        self.all_gather_results = (
            None
            if all_gather_results is None
            else [list(result) for result in all_gather_results]
        )
        self.broadcasts = []
        self.barriers = 0
        self.all_gathers = []

    def is_available(self):
        return True

    def is_initialized(self):
        return self.initialized

    def get_rank(self):
        return self.rank

    def get_world_size(self):
        return self.world_size

    def get_process_group_ranks(self, group):
        return list(group)

    def all_gather_object(self, output, value):
        self.all_gathers.append(value)
        if self.all_gather_results is not None:
            if not self.all_gather_results:
                raise ValueError("FakeDist has no controlled all_gather_object result")
            result = self.all_gather_results.pop(0)
            if len(result) != len(output):
                raise ValueError("FakeDist controlled all_gather_object result has wrong size")
            output[:] = result
            return
        if self.world_size != 1 or len(output) != 1:
            raise ValueError("FakeDist all_gather_object requires a controlled result")
        output[0] = value

    def broadcast_object_list(self, obj, src):
        self.broadcasts.append((list(obj), src))
        if obj[0] is None:
            obj[0] = "broadcast-model"

    def barrier(self):
        self.barriers += 1


class FakeParallelState:
    def __init__(
        self,
        *,
        tp_rank=0,
        ep_rank=0,
        cp_rank=0,
        pp_rank=0,
        dp_world=1,
        vp_world=None,
        pp_world=1,
        tp_world=1,
        cp_world=1,
    ):
        self.tp_rank = tp_rank
        self.ep_rank = ep_rank
        self.cp_rank = cp_rank
        self.pp_rank = pp_rank
        self.dp_world = dp_world
        self.vp_world = vp_world
        self.pp_world = pp_world
        self.tp_world = tp_world
        self.cp_world = cp_world

    def get_tensor_model_parallel_rank(self):
        return self.tp_rank

    def get_expert_model_parallel_rank(self):
        return self.ep_rank

    def get_context_parallel_rank(self):
        return self.cp_rank

    def get_pipeline_model_parallel_rank(self):
        return self.pp_rank

    def get_data_parallel_world_size(self, with_context_parallel=True):
        del with_context_parallel
        return self.dp_world

    def get_data_parallel_rank(self):
        return 0

    def get_virtual_pipeline_model_parallel_world_size(self):
        return self.vp_world

    def get_pipeline_model_parallel_world_size(self):
        return self.pp_world

    def get_tensor_model_parallel_world_size(self):
        return self.tp_world

    def get_context_parallel_world_size(self):
        return self.cp_world

    def get_tensor_model_parallel_group(self):
        return (0,)

    def get_pipeline_model_parallel_group(self):
        return (0,)

    def get_data_parallel_group(self):
        return (0,)

    def get_context_parallel_group(self):
        return (0,)

    def get_expert_model_parallel_group(self):
        return (0,)

    def get_expert_tensor_parallel_group(self, check_initialized=True):
        del check_initialized
        return (0,)

    def get_expert_tensor_and_model_parallel_group(self):
        return (0,)

    def get_expert_data_parallel_group(self):
        return (0,)


class FakeEngine:
    def __init__(self):
        self.closed = False
        self.flush_calls = 0
        self.record_formats = []
        self.record_runtime = SimpleNamespace()

    def create_record_runtime(self, record_format):
        self.record_formats.append(record_format)
        return self.record_runtime

    def close(self):
        self.closed = True

    def flush_and_wait(self, timeout_s=600.0):
        del timeout_s
        self.flush_calls += 1


def _fake_engine_factory(_cfg, _model_id, _record_format, _rank):
    return FakeEngine(), None


class FakeAdaptor:
    instances = []

    def __init__(self, engine, record_runtime, model_id, *, dims):
        self.engine = engine
        self.record_runtime = record_runtime
        self.model_id = model_id
        self.dims = dims
        self.attach_calls = []
        FakeAdaptor.instances.append(self)

    def attach_hooks(self, **kwargs):
        for binding in (
            *kwargs.get("model_hooks", ()),
            *kwargs.get("iteration_hooks", ()),
        ):
            binding.hook.spec = _megatron_hook_spec(binding.hook).resolve(self.dims)
        self.attach_calls.append(kwargs)

    def begin_attempt(self, **_kwargs):
        pass

    def end_attempt(self, **_kwargs):
        pass

    def set_current_iteration(self, _context):
        pass

    def clear_current_iteration(self):
        pass

    def configure_eager_direct_packed_metadata(self, enabled):
        self.eager_direct_packed_metadata = bool(enabled)


class TinyModel(nn.Module):
    pass


class TransformerLayer(nn.Module):
    def __init__(self, layer_number: int = 1):
        super().__init__()
        self.layer_number = layer_number
        self.config = SimpleNamespace(params_dtype=torch.bfloat16)
        self.dmi_hidden_states = None


class TinyHiddenStateModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = TransformerLayer()


class TinyUserSequenceHookModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.user_sequence_hook = _make_hook(
            MegatronHookSpec(
                name="user_sequence",
                layer_no=0,
                outputs=(
                    MegatronOutputSpec(
                        name="user_sequence",
                        input_shape=(DimSpec.SEQ, DimSpec.BATCH, 4),
                        output_shape=(DimSpec.ACTUAL_TOKEN_PACKED, 4),
                        dtype=torch.float32,
                        transport_type=TransportType.SEQ_PREFIX_PACK,
                    ),
                ),
                shard_policy=ShardPolicy.TP_SEQUENCE_SHARDED,
                enabled_by=frozenset({"user-sequence"}),
            ),
            hook_phase=HookPhase.FWD,
        )


class TinyGPTModel(nn.Module):
    def __init__(self, *, post_process: bool = True, parallel_output: bool = True, pre_process: bool = True):
        super().__init__()
        self.pre_process = bool(pre_process)
        self.post_process = bool(post_process)
        self.parallel_output = bool(parallel_output)
        self.dmi_vocab_logits = None
        self.dmi_vocab_logits_topk = None


class TransformerBlock(nn.Module):
    def __init__(self, *, has_final_layernorm: bool = True):
        super().__init__()
        self.config = SimpleNamespace(params_dtype=torch.bfloat16)
        self.final_layernorm = nn.Identity() if has_final_layernorm else None
        self.dmi_resid_final = None


class TinyFinalResidualModel(nn.Module):
    def __init__(self, *, has_final_layernorm: bool = True):
        super().__init__()
        self.decoder = TransformerBlock(has_final_layernorm=has_final_layernorm)


class TopKRouter(nn.Module):
    def __init__(self, layer_number: int = 1):
        super().__init__()
        self.layer_number = layer_number
        self.dmi_router_logits = None
        self.dmi_router_probs_mean = None
        self.dmi_router_token_entropy_mean = None
        self.dmi_pre_drop_token_count = None
        self.dmi_post_drop_token_count = None

    def _dmi_router_probs_mean_from_logits(self, *args):
        raise NotImplementedError

    def _dmi_router_logits_by_sample(self, *args):
        raise NotImplementedError

    def _dmi_router_token_entropy_mean_from_logits(self, *args):
        raise NotImplementedError

    def _dmi_expert_token_count_from_routing_map(self, *args):
        raise NotImplementedError


class TinyMoEModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = TopKRouter(layer_number=3)


class MoEAlltoAllTokenDispatcher(nn.Module):
    def __init__(self):
        super().__init__()
        self.dmi_moe_inverse_map = None


class MoELayer(nn.Module):
    def __init__(self, layer_number: int = 3):
        super().__init__()
        self.layer_number = layer_number
        self.local_expert_indices = [0, 1, 2, 3]
        self.token_dispatcher = MoEAlltoAllTokenDispatcher()


class TinyMoEInternalsModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.moe = MoELayer()


def test_install_moe_inverse_map_hook_uses_execution_record():
    model = TinyMoEInternalsModel()

    _install_moe_inverse_map_hooks(model)

    hook = model.moe.dmi_moe_inverse_map
    assert isinstance(hook, HookPointV1)
    policy = _megatron_hook_spec(hook)
    assert policy.record_type is RecordType.PER_EXECUTION
    assert policy.outputs[0].sizing_mode is OutputSizingMode.KNOWN_BEFORE_EXECUTION
    assert policy.need_token_range is False
    assert policy.binding_metadata_fields == frozenset()
    assert policy.shard_policy is ShardPolicy.GLOBAL_RANK_SHARDED
    assert model.moe.token_dispatcher.dmi_moe_inverse_map is hook


def test_per_execution_hook_records_global_physical_producer_rank():
    def binding(
        name: str,
        record_type: RecordType,
        shard_policy: ShardPolicy,
    ) -> MegatronHookBinding:
        return MegatronHookBinding(
            hook=_make_hook(
                MegatronHookSpec(
                    name=name,
                    layer_no=0,
                    outputs=(
                        MegatronOutputSpec(
                            name=f"{name}_value",
                            input_shape=(1,),
                            dtype=torch.float32,
                            transport_type=TransportType.IDENTITY,
                        ),
                    ),
                    shard_policy=shard_policy,
                    need_token_range=record_type is RecordType.PER_SAMPLE,
                    record_type=record_type,
                ),
                hook_phase=HookPhase.FWD,
            )
        )

    rank_ctx = MegatronRankContext(
        global_rank=7,
        tp_rank=0,
        tp_world_size=1,
        pp_rank=0,
        pp_world_size=1,
        dp_rank=0,
        dp_world_size=1,
        cp_rank=0,
        cp_world_size=1,
        ep_rank=1,
        ep_world_size=2,
        vp_rank=None,
        num_layers=1,
    )
    active = _active_hooks_for_rank(
        [
            binding(
                "execution",
                RecordType.PER_EXECUTION,
                ShardPolicy.GLOBAL_RANK_SHARDED,
            ),
            binding(
                "global_sample",
                RecordType.PER_SAMPLE,
                ShardPolicy.GLOBAL_RANK_SHARDED,
            ),
            binding("ep_sample", RecordType.PER_SAMPLE, ShardPolicy.EP_SHARDED),
        ],
        rank_ctx,
    )

    assert {
        _megatron_hook_spec(item.hook).name: item.record_shard_rank
        for item in active
    } == {
        "execution": 7,
        "global_sample": 7,
        "ep_sample": 1,
    }
    assert {
        _megatron_hook_spec(item.hook).name: item.record_dp_rank
        for item in active
    } == {
        "execution": -1,
        "global_sample": None,
        "ep_sample": None,
    }


@pytest.mark.parametrize("tp_rank", range(8))
@pytest.mark.parametrize("dp_rank", [0, 1])
@pytest.mark.parametrize("policy", [ShardPolicy.TP_SHARDED, ShardPolicy.TP_SEQUENCE_SHARDED])
def test_tp_sharded_policies_keep_every_shard_with_expert_parallel_folding(
    tp_rank, dp_rank, policy
):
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
            shard_policy=policy,
        ),
        hook_phase=HookPhase.FWD,
    )
    rank_ctx = MegatronRankContext(
        global_rank=16 + dp_rank * 8 + tp_rank,
        tp_rank=tp_rank,
        tp_world_size=8,
        pp_rank=1,
        pp_world_size=2,
        dp_rank=dp_rank,
        dp_world_size=2,
        cp_rank=0,
        cp_world_size=1,
        ep_rank=dp_rank * 8 + tp_rank,
        ep_world_size=16,
        vp_rank=None,
        num_layers=1,
    )

    active = _active_hooks_for_rank([MegatronHookBinding(hook)], rank_ctx)

    assert len(active) == 1
    assert active[0].record_shard_rank == tp_rank


def test_replicated_per_sample_hook_keeps_every_data_parallel_rank_with_expert_parallel():
    # EP ranks are carved from DP ranks and hold different samples.
    hook = _make_hook(
        MegatronHookSpec(
            name="vocab_logits",
            layer_no=0,
            outputs=(
                MegatronOutputSpec(
                    name="vocab_logits",
                    input_shape=(DimSpec.SEQ, DimSpec.BATCH, 2),
                    output_shape=(DimSpec.ACTUAL_TOKEN_PACKED, 2),
                    dtype=torch.float32,
                    transport_type=TransportType.SEQ_PREFIX_PACK,
                ),
            ),
            shard_policy=ShardPolicy.REPLICATED,
        ),
        hook_phase=HookPhase.FWD,
    )
    emitted = []
    for dp_rank in range(2):
        for tp_rank in range(2):
            rank_ctx = MegatronRankContext(
                global_rank=dp_rank * 2 + tp_rank, tp_rank=tp_rank, tp_world_size=2,
                pp_rank=0, pp_world_size=1, dp_rank=dp_rank, dp_world_size=2,
                cp_rank=0, cp_world_size=1, ep_rank=dp_rank, ep_world_size=2,
                vp_rank=None, num_layers=1,
            )
            if _active_hooks_for_rank([MegatronHookBinding(hook)], rank_ctx):
                emitted.append((dp_rank, tp_rank))
    assert emitted == [(0, 0), (1, 0)]


@pytest.mark.parametrize("input_layout", [HookInputLayout.SEQ_BATCH, HookInputLayout.PACKED_SEGMENTED])
@pytest.mark.parametrize("cp_world_size", [1, 2])
def test_loss_summary_keeps_each_dp_and_cp_rank_once_on_last_pipeline_stage(
    input_layout, cp_world_size
):
    model = nn.Module()
    _install_loss_summary_hook(
        model, input_layout=input_layout,
        segment_capacity=3 if input_layout is HookInputLayout.PACKED_SEGMENTED else None,
    )
    hook = model.dmi_lm_per_sample_loss
    emitted = []
    for pp_rank in range(2):
        for dp_rank in range(2):
            for cp_rank in range(cp_world_size):
                for tp_rank in range(8):
                    rank_ctx = MegatronRankContext(
                        global_rank=((pp_rank * 2 + dp_rank) * cp_world_size + cp_rank) * 8 + tp_rank,
                        tp_rank=tp_rank, tp_world_size=8,
                        pp_rank=pp_rank, pp_world_size=2,
                        dp_rank=dp_rank, dp_world_size=2,
                        cp_rank=cp_rank, cp_world_size=cp_world_size,
                        ep_rank=dp_rank * 8 + tp_rank, ep_world_size=16,
                        vp_rank=None, num_layers=2,
                    )
                    active = _active_hooks_for_rank([MegatronHookBinding(hook)], rank_ctx)
                    if active:
                        assert len(active) == 1
                        assert active[0].record_shard_rank == dp_rank
                        emitted.append((pp_rank, dp_rank, cp_rank, tp_rank))

    assert emitted == [
        (1, dp_rank, cp_rank, 0)
        for dp_rank in range(2)
        for cp_rank in range(cp_world_size)
    ]
    assert _megatron_hook_spec(hook).shard_policy is ShardPolicy.DP_SHARDED


def _policy_binding(
    selection_name: str,
    *,
    suppress_recompute: bool,
) -> MegatronHookBinding:
    hook = _make_hook(
        MegatronHookSpec(
            name=f"{selection_name}_hook",
            layer_no=0,
            outputs=(
                MegatronOutputSpec(
                    name=f"{selection_name}_value",
                    input_shape=(DimSpec.BATCH, 1),
                    dtype=torch.float32,
                ),
            ),
            preprocess=lambda value: value,
            enabled_by=frozenset({selection_name}),
        ),
        suppress_recompute=suppress_recompute,
        hook_phase=HookPhase.FWD,
    )
    return MegatronHookBinding(hook=hook)


def _metadata_report(
    *,
    global_rank: int = 0,
    dense_dp_rank: int = 0,
    tp_rank: int = 0,
    tp_world_size: int = 1,
    pp_rank: int = 0,
    pp_world_size: int = 1,
    input_layout: HookInputLayout = HookInputLayout.SEQ_BATCH,
    max_batch_size: int = 2,
    segment_capacity: int | None = None,
    gpu_fields=(),
    cpu_record_fields=(),
    has_per_sample_records: bool = False,
) -> _MetadataRequirementReport:
    return _MetadataRequirementReport(
        global_rank=global_rank,
        dense_dp_rank=dense_dp_rank,
        tp_rank=tp_rank,
        tp_world_size=tp_world_size,
        pp_rank=pp_rank,
        pp_world_size=pp_world_size,
        input_layout=input_layout,
        max_batch_size=max_batch_size,
        segment_capacity=segment_capacity,
        gpu_fields=tuple(gpu_fields),
        cpu_record_fields=tuple(cpu_record_fields),
        has_per_sample_records=has_per_sample_records,
    )


def test_hook_binding_metadata_derives_from_preprocess_and_transport_consumers():
    identity = MegatronOutputSpec(
        name="identity",
        input_shape=(2, 1),
        dtype=torch.float32,
        transport_type=TransportType.IDENTITY,
    )
    prefix = MegatronOutputSpec(
        name="prefix",
        input_shape=(2, 1),
        dtype=torch.float32,
        transport_type=TransportType.PREFIX_STRIP,
    )
    sequence_pack = MegatronOutputSpec(
        name="sequence_pack",
        input_shape=(2, 1),
        dtype=torch.float32,
        transport_type=TransportType.SEQ_PREFIX_PACK,
    )
    segmented_pack = MegatronOutputSpec(
        name="segmented_pack",
        input_shape=(2, 1),
        dtype=torch.float32,
        transport_type=TransportType.SEGMENTED_PACK,
    )

    assert identity.transport_metadata_fields == frozenset()
    assert prefix.transport_metadata_fields == frozenset()
    assert sequence_pack.transport_metadata_fields == frozenset(
        {MegatronMetadataField.VALID_COUNT}
    )
    assert segmented_pack.transport_metadata_fields == frozenset(
        {MegatronMetadataField.SEGMENT_METADATA}
    )

    policy = MegatronHookSpec(
        name="consumer-derived",
        layer_no=0,
        outputs=(identity, sequence_pack),
        preprocess_metadata_fields={MegatronMetadataField.SEGMENT_METADATA},
    )
    assert policy.preprocess_metadata_fields == frozenset(
        {MegatronMetadataField.SEGMENT_METADATA}
    )
    assert policy.binding_metadata_fields == frozenset(
        {
            MegatronMetadataField.VALID_COUNT,
            MegatronMetadataField.SEGMENT_METADATA,
        }
    )

    with pytest.raises(TypeError, match="MegatronMetadataField"):
        MegatronHookSpec(
            name="invalid-metadata-field",
            layer_no=0,
            outputs=(identity,),
            preprocess_metadata_fields={"valid_count"},
        )


def test_local_metadata_report_uses_only_supplied_active_hooks():
    active = _make_hook(
        MegatronHookSpec(
            name="active",
            layer_no=0,
            outputs=(
                MegatronOutputSpec(
                    name="active_value",
                    input_shape=(2, 1),
                    dtype=torch.float32,
                ),
            ),
            need_token_range=False,
        ),
        hook_phase=HookPhase.FWD,
    )
    inactive = _make_hook(
        MegatronHookSpec(
            name="inactive",
            layer_no=1,
            outputs=(
                MegatronOutputSpec(
                    name="inactive_value",
                    input_shape=(2, 1),
                    dtype=torch.float32,
                    transport_type=TransportType.SEQ_PREFIX_PACK,
                ),
            ),
            need_token_range=False,
        ),
        hook_phase=HookPhase.FWD,
    )
    inactive.enabled = False
    supplied_active_hooks = [
        binding
        for binding in (MegatronHookBinding(active), MegatronHookBinding(inactive))
        if binding.hook.enabled
    ]
    rank_ctx = MegatronRankContext(
        global_rank=0,
        tp_rank=0,
        tp_world_size=1,
        pp_rank=0,
        pp_world_size=1,
        dp_rank=0,
        dp_world_size=1,
        cp_rank=0,
        cp_world_size=1,
        ep_rank=0,
        ep_world_size=1,
        vp_rank=None,
        num_layers=2,
    )

    report = _local_metadata_requirement_report(
        supplied_active_hooks,
        rank_ctx=rank_ctx,
        input_layout=HookInputLayout.SEQ_BATCH,
        max_batch_size=2,
        segment_capacity=None,
    )

    assert [binding.hook for binding in supplied_active_hooks] == [active]
    assert report.gpu_fields == ()
    assert report.cpu_record_fields == ()
    assert report.has_per_sample_records is True


def test_world_metadata_report_union_keeps_rank_local_gpu_visibility():
    rank0 = _metadata_report(
        global_rank=0,
        pp_rank=0,
        pp_world_size=2,
        input_layout=HookInputLayout.PACKED_SEGMENTED,
        segment_capacity=4,
        gpu_fields=(MegatronMetadataField.VALID_COUNT,),
        has_per_sample_records=True,
    )
    rank1 = _metadata_report(
        global_rank=1,
        pp_rank=1,
        pp_world_size=2,
        input_layout=HookInputLayout.PACKED_SEGMENTED,
        segment_capacity=4,
        gpu_fields=(MegatronMetadataField.SEGMENT_METADATA,),
        has_per_sample_records=True,
    )
    dist = FakeDist(
        rank=0,
        world_size=2,
        all_gather_results=[(rank0, rank1)],
    )

    reports = _gather_metadata_requirement_reports(rank0, dist_module=dist)
    rank0_requirements = _resolve_metadata_requirements(
        reports,
        local_report=rank0,
        dataset_provenance_modes={phase: "constant-zero" for phase in ("train", "valid", "test")},
    )
    rank1_requirements = _resolve_metadata_requirements(
        reports,
        local_report=rank1,
        dataset_provenance_modes={phase: "constant-zero" for phase in ("train", "valid", "test")},
    )

    expected_wire = (
        MegatronMetadataField.VALID_COUNT,
        MegatronMetadataField.SEGMENT_METADATA,
    )
    assert rank0_requirements.wire_fields == expected_wire
    assert rank1_requirements.wire_fields == expected_wire
    assert rank0_requirements.local_gpu_fields == frozenset(
        {MegatronMetadataField.VALID_COUNT}
    )
    assert rank1_requirements.local_gpu_fields == frozenset(
        {MegatronMetadataField.SEGMENT_METADATA}
    )

    rank0_specs = {
        spec.name: spec
        for spec in _metadata_field_specs_from_requirements(
            rank0_requirements,
            segment_capacity=4,
        )
    }
    rank1_specs = {
        spec.name: spec
        for spec in _metadata_field_specs_from_requirements(
            rank1_requirements,
            segment_capacity=4,
        )
    }
    assert tuple(rank0_specs) == tuple(rank1_specs) == (
        "valid_count",
        "segment_metadata",
    )
    assert {name: spec.gpu_visible for name, spec in rank0_specs.items()} == {
        "valid_count": True,
        "segment_metadata": False,
    }
    assert {name: spec.gpu_visible for name, spec in rank1_specs.items()} == {
        "valid_count": False,
        "segment_metadata": True,
    }


@pytest.mark.parametrize(
    ("remote_layout", "remote_segment_capacity"),
    [
        (HookInputLayout.SEQ_BATCH, 4),
        (HookInputLayout.PACKED_SEGMENTED, 8),
    ],
)
def test_metadata_report_domain_rejects_layout_or_capacity_mismatch(
    remote_layout,
    remote_segment_capacity,
):
    local = _metadata_report(
        global_rank=0,
        pp_rank=0,
        pp_world_size=2,
        input_layout=HookInputLayout.PACKED_SEGMENTED,
        segment_capacity=4,
    )
    remote = _metadata_report(
        global_rank=1,
        pp_rank=1,
        pp_world_size=2,
        input_layout=remote_layout,
        segment_capacity=remote_segment_capacity,
    )

    with pytest.raises(ValueError, match="layout or capacity"):
        _resolve_metadata_requirements(
            (local, remote),
            local_report=local,
            dataset_provenance_modes={
                phase: "constant-zero" for phase in ("train", "valid", "test")
            },
        )


def test_dataset_id_requires_dynamic_provenance_and_per_sample_record_in_dp_domain():
    local = _metadata_report(global_rank=0, pp_rank=0, pp_world_size=2)
    same_domain_per_sample = _metadata_report(
        global_rank=1,
        pp_rank=1,
        pp_world_size=2,
        has_per_sample_records=True,
    )
    dynamic_modes = {
        "train": "dynamic",
        "valid": "constant-zero",
        "test": "constant-zero",
    }
    constant_modes = {
        phase: "constant-zero" for phase in ("train", "valid", "test")
    }

    dynamic = _resolve_metadata_requirements(
        (local, same_domain_per_sample),
        local_report=local,
        dataset_provenance_modes=dynamic_modes,
    )
    constant = _resolve_metadata_requirements(
        (local, same_domain_per_sample),
        local_report=local,
        dataset_provenance_modes=constant_modes,
    )
    other_domain_per_sample = _metadata_report(
        global_rank=2,
        dense_dp_rank=1,
        has_per_sample_records=True,
    )
    different_domain = _resolve_metadata_requirements(
        (local, other_domain_per_sample),
        local_report=local,
        dataset_provenance_modes=dynamic_modes,
    )

    assert MegatronMetadataField.DATASET_ID in dynamic.wire_fields
    assert MegatronMetadataField.DATASET_ID not in constant.wire_fields
    assert MegatronMetadataField.DATASET_ID not in different_domain.wire_fields


def _install_fake_megatron_blend_resolver(monkeypatch, result) -> None:
    megatron_module = ModuleType("megatron")
    training_module = ModuleType("megatron.training")
    utils_module = ModuleType("megatron.training.utils")
    utils_module.get_blend_and_blend_per_split = lambda _args: result
    megatron_module.training = training_module
    training_module.utils = utils_module
    monkeypatch.setitem(sys.modules, "megatron", megatron_module)
    monkeypatch.setitem(sys.modules, "megatron.training", training_module)
    monkeypatch.setitem(sys.modules, "megatron.training.utils", utils_module)


def teardown_function():
    set_active_megatron_schedule_runtime(None)
    FakeAdaptor.instances.clear()


def test_config_resolution_uses_cli_over_env_and_defaults():
    args = SimpleNamespace(
        dmi_enable=True,
        dmi_hook_selection=None,
        dmi_model_id="cli-model",
        dmi_db_host=None,
        dmi_db_port=9440,
        dmi_db_database=None,
        dmi_clickhouse_table=None,
        dmi_ch_parallelism=None,
        dmi_ring_payload_mb=None,
        dmi_ring_pinned_mb=8,
        dmi_ring_task_entries=None,
        dmi_flush_every_n_train_iters=3,
        dmi_vocab_logits_top_k=None,
        dmi_topology_manifest_path=None,
    )
    env = {
        "DMI_ENABLE": "0",
        "DMI_HOOK_SELECTION": "env-hook",
        "DMI_MODEL_ID": "env-model",
        "DMI_DB_HOST": "localhost",
        "DMI_RING_PINNED_MB": "16",
        "DMI_FLUSH_EVERY_N_TRAIN_ITERS": "5",
        "DMI_VOCAB_LOGITS_TOP_K": "100",
        "DMI_TOPOLOGY_MANIFEST_PATH": "topology.json",
    }

    cfg = resolve_megatron_dmi_config(args, environ=env)

    assert cfg.enabled is True
    assert cfg.hook_selection == "env-hook"
    assert cfg.model_id == "cli-model"
    assert cfg.db_host == "localhost"
    assert cfg.db_port == 9440
    assert cfg.ring_pinned_mb == 8
    assert cfg.ring_payload_mb == 4096
    assert cfg.flush_every_n_train_iters == 3
    assert cfg.vocab_logits_top_k == 100
    assert cfg.topology_manifest_path == "topology.json"


def test_explicit_config_overrides_cli_and_env():
    args = SimpleNamespace(dmi_enable=True)
    explicit = MegatronDMIConfig(enabled=False, model_id="explicit")

    cfg = resolve_megatron_dmi_config(args, explicit=explicit, environ={"DMI_ENABLE": "1"})

    assert cfg is explicit


def test_layer_stride_cli_resolves_default_and_explicit_selection():
    from argparse import ArgumentParser
    from megatron.training.arguments import _add_dmi_args

    parser = _add_dmi_args(ArgumentParser())
    default = resolve_megatron_dmi_config(parser.parse_args([]), environ={})
    assert default.layer_stride == 1
    selected = resolve_megatron_dmi_config(
        parser.parse_args(["--dmi-layer-stride", "3"]), environ={},
    )
    assert selected.layer_stride == 3
    explicit = MegatronDMIConfig(layer_stride=4)
    assert resolve_megatron_dmi_config(
        parser.parse_args(["--dmi-layer-stride", "3"]), explicit=explicit, environ={},
    ).layer_stride == 4


@pytest.mark.parametrize("stride", [0, -1])
def test_layer_stride_rejects_nonpositive_values_before_setup(stride):
    with pytest.raises(ValueError, match="--dmi-layer-stride must be a positive integer"):
        setup_megatron_dmi(
            [], args=SimpleNamespace(dmi_enable=True, dmi_layer_stride=stride), environ={},
        )


def test_layer_stride_intersects_existing_selection_and_preserves_unlayered_hooks():
    retained = _policy_binding("retained", suppress_recompute=True)
    excluded = _policy_binding("excluded", suppress_recompute=True)
    unlayered = _policy_binding("unlayered", suppress_recompute=True)
    for binding, layer_no in ((retained, 6), (excluded, 7)):
        binding.hook._dmi_megatron_spec = replace(
            _megatron_hook_spec(binding.hook), layer_no=layer_no,
            layer_placement=HookLayerPlacement.LAYER_SET, layer_selector=(6, 7, -1),
        )
    unlayered.hook._dmi_megatron_spec = replace(
        _megatron_hook_spec(unlayered.hook), layer_no=-1,
        layer_placement=HookLayerPlacement.NO_LAYER_LAST_PP,
    )
    original_unlayered = _megatron_hook_spec(unlayered.hook)
    bindings = [retained, excluded, unlayered]
    assert _select_hook_layers(bindings, num_layers=10, layer_stride=1) is bindings
    assert _select_hook_layers(bindings, num_layers=10, layer_stride=3) == [retained, unlayered]
    assert _megatron_hook_spec(retained.hook).layer_selector == (6, 9)
    assert not excluded.hook.enabled
    assert _megatron_hook_spec(unlayered.hook) is original_unlayered


@pytest.mark.parametrize("value,expected", [("0", False), ("false", False), ("1", True), ("true", True)])
def test_window_boolean_environment_and_cli_precedence(value, expected):
    env = {"DMI_RECURRING_D2H_WINDOWS": value, "DMI_D2H_WINDOW_DEBUG": value}
    cfg = resolve_megatron_dmi_config(environ=env)
    assert cfg.recurring_d2h_windows_enabled is expected
    assert cfg.d2h_window_debug is expected
    cli = SimpleNamespace(dmi_recurring_d2h_windows=not expected, dmi_d2h_window_debug=not expected)
    cfg = resolve_megatron_dmi_config(cli, environ=env)
    assert cfg.recurring_d2h_windows_enabled is (not expected)
    assert cfg.d2h_window_debug is (not expected)
    explicit = MegatronDMIConfig()
    assert resolve_megatron_dmi_config(cli, environ=env, explicit=explicit) is explicit


def test_window_defaults_and_numeric_precedence():
    cfg = resolve_megatron_dmi_config(environ={})
    assert not cfg.recurring_d2h_windows_enabled and not cfg.d2h_window_debug
    fields = {
        "d2h_window_fallback_entry_threshold": 1,
        "d2h_window_timing_revalidation_retry_interval_occurrences": 4,
        "d2h_window_minimum_record_probe_retry_interval_occurrences": 4,
        "d2h_window_capacity_flush_fallback_threshold": 3,
        "d2h_window_capacity_flush_count_reset_interval_periods": 32,
    }
    for field, default in fields.items():
        assert getattr(cfg, field) == default
    env = {"DMI_" + field.upper(): "7" for field in fields}
    from_env = resolve_megatron_dmi_config(environ=env)
    from_cli = resolve_megatron_dmi_config(
        SimpleNamespace(**{"dmi_" + field: 9 for field in fields}), environ=env,
    )
    for field in fields:
        assert getattr(from_env, field) == 7
        assert getattr(from_cli, field) == 9


def test_default_builder_wires_window_config(monkeypatch):
    from dmi_megatron_integration import startup

    engines = []
    monkeypatch.setattr(startup, "MonitoringEngine", lambda **kw: engines.append(kw) or kw)
    cfg = MegatronDMIConfig(
        recurring_d2h_windows_enabled=True, d2h_window_debug=True,
        d2h_window_timing_revalidation_retry_interval_occurrences=6,
        d2h_window_minimum_record_probe_retry_interval_occurrences=7,
        d2h_window_capacity_flush_fallback_threshold=8,
        d2h_window_capacity_flush_count_reset_interval_periods=9,
    )
    startup._build_engine(cfg, "test", None)
    windows = engines[0]["ring_config"].recurring_d2h_windows
    assert windows.enabled and windows.debug_enabled
    assert windows.fallback_entry_threshold == 1
    assert windows.timing_revalidation_retry_interval_occurrences == 6
    assert windows.minimum_record_probe_retry_interval_occurrences == 7
    assert windows.capacity_flush_fallback_threshold == 8
    assert windows.capacity_flush_count_reset_interval_periods == 9


@pytest.mark.parametrize("knobs", [{}, {"producer_large_blocks": 8, "p2p_copy_threads": 4,
                                     "p2p_copy_parallel_min_bytes": 1 << 20}])
def test_default_builder_sets_record_pool_and_given_copy_knobs(monkeypatch, knobs):
    from dmi_megatron_integration import startup

    engines = []
    monkeypatch.setattr(startup, "MonitoringEngine", lambda **kw: engines.append(kw) or kw)
    startup._build_engine(MegatronDMIConfig(**knobs), "test", None)
    ring = engines[0]["ring_config"]
    assert ring.record_pool_cap_bytes == 2 * 1024 ** 3
    # Unset knobs stay 0, so DMI reads its environment variables or defaults.
    assert ring.producer_large_blocks == knobs.get("producer_large_blocks", 0)
    assert ring.record_p2p_copy_threads == knobs.get("p2p_copy_threads", 0)
    assert ring.record_p2p_copy_parallel_min_bytes == knobs.get("p2p_copy_parallel_min_bytes", 0)


def test_copy_knobs_resolve_from_cli_only():
    args = SimpleNamespace(dmi_producer_large_blocks=8, dmi_p2p_copy_threads=4,
                           dmi_p2p_copy_parallel_min_bytes=1 << 20)
    cfg = resolve_megatron_dmi_config(args, environ={})
    assert (cfg.producer_large_blocks, cfg.p2p_copy_threads, cfg.p2p_copy_parallel_min_bytes) == (
        8, 4, 1 << 20)
    cfg = resolve_megatron_dmi_config(SimpleNamespace(), environ={"DMI_P2P_COPY_THREADS": "4"})
    assert (cfg.producer_large_blocks, cfg.p2p_copy_threads, cfg.p2p_copy_parallel_min_bytes) == (
        None, None, None)


def test_negative_drain_poll_timeout_names_the_accepted_range(monkeypatch):
    from dmi_megatron_integration import startup

    monkeypatch.setattr(startup, "MonitoringEngine", lambda **kw: kw)
    with pytest.raises(ValueError, match=r"must be non-negative \(0 keeps the DMI default\)"):
        startup._build_engine(MegatronDMIConfig(drain_poll_timeout_us=-1), "test", None)


@pytest.mark.parametrize("environ,expected", [
    ({"DMI_D2H_WINDOW_DEBUG": "1"}, ["DMI_D2H_WINDOW_DEBUG"]),
    ({"DMI_D2H_WINDOW_DEBUG": "1", "DMI_RECURRING_D2H_WINDOWS": "1"}, []),
    ({}, []),
])
def test_window_options_without_the_opt_in_warn_once(environ, expected, capsys):
    args = SimpleNamespace(global_batch_size=8, micro_batch_size=2, pipeline_model_parallel_size=2,
                           dmi_d2h_window_fallback_entry_threshold=None)
    if expected:
        args.dmi_d2h_window_fallback_entry_threshold = 2
        expected = ["--dmi-d2h-window-fallback-entry-threshold"] + expected
    handle = setup_megatron_dmi(
        [TinyModel()],
        args=args,
        model_config=SimpleNamespace(num_moe_experts=4, batch_p2p_sync=False),
        environ={"DMI_ENABLE": "1", "DMI_MODEL_ID": "run",
                 "DMI_DATASET_PROVENANCE_MODE": CONSTANT_PROVENANCE, **environ},
        parallel_state_module=FakeParallelState(dp_world=2, vp_world=1, pp_world=2),
        dist_module=FakeDist(initialized=False),
        unwrap_fn=lambda x: x,
        engine_factory=_fake_engine_factory,
        adaptor_cls=FakeAdaptor,
        device="cpu",
        printer=lambda _message: None,
    )
    try:
        lines = [line for line in capsys.readouterr().err.splitlines() if "window options" in line]
        if expected:
            assert lines == [
                "[DMI] WARNING: recurring D2H window options are ignored because recurring "
                "D2H windows are off: " + ", ".join(expected)
            ]
        else:
            assert lines == []
    finally:
        handle.close()


def test_resolve_model_id_generates_and_broadcasts():
    dist = FakeDist(rank=0)
    seen = []

    model_id = resolve_model_id(
        MegatronDMIConfig(enabled=True),
        dist_module=dist,
        environ={"SLURM_JOB_ID": "123"},
        printer=seen.append,
    )

    assert model_id == "dmi-megatron-123"
    assert dist.broadcasts == [(["dmi-megatron-123"], 0)]
    assert "generated model_id=dmi-megatron-123" in seen[0]


def test_setup_disabled_is_noop():
    handle = setup_megatron_dmi(
        [TinyModel()],
        args=SimpleNamespace(dmi_enable=None),
        explicit_config=MegatronDMIConfig(enabled=False),
    )

    assert handle is None
    assert get_active_megatron_schedule_runtime() is None


def test_setup_moe_reconstruction_hook_requires_topology_manifest_path():
    engine_calls = []

    def engine_factory(_cfg, _model_id, _record_format, _rank):
        engine_calls.append(True)
        return FakeEngine(), None

    with pytest.raises(ValueError, match="DMI_TOPOLOGY_MANIFEST_PATH"):
        setup_megatron_dmi(
            [TinyMoEInternalsModel()],
            args=SimpleNamespace(global_batch_size=1, micro_batch_size=1),
            model_config=SimpleNamespace(),
            explicit_config=MegatronDMIConfig(
                enabled=True,
                model_id="missing-manifest",
                hook_selection="moe-inverse-map",
            ),
            parallel_state_module=FakeParallelState(),
            dist_module=FakeDist(initialized=False),
            unwrap_fn=lambda model: model,
            engine_factory=engine_factory,
            device="cpu",
        )

    assert engine_calls == []


def test_setup_writes_frozen_ep_topology_manifest(tmp_path):
    runtime_contexts = []

    def runtime_factory(**kwargs):
        context = DMIMetadataContext(
            max_num_microbatches=kwargs["max_num_microbatches"],
            max_batch_size=kwargs["max_batch_size"],
            num_scopes=kwargs["num_scopes"],
            field_specs=kwargs["field_specs"],
            device="cpu",
        )
        runtime_contexts.append(context)
        return MegatronScheduleRuntime(
            LocalMetadataPropagator(context),
            host_engine=kwargs["host_engine"],
        )

    path = tmp_path / "topology.json"
    dist = FakeDist(initialized=True)
    handle = setup_megatron_dmi(
        [TinyMoEInternalsModel()],
        args=SimpleNamespace(global_batch_size=1, micro_batch_size=1),
        model_config=SimpleNamespace(
            num_moe_experts=4,
            sequence_parallel=False,
            moe_router_topk=2,
            moe_token_dispatcher_type="alltoall",
            moe_permute_fusion=False,
            moe_expert_capacity_factor=None,
            moe_token_dropping=False,
            moe_pad_expert_input_to_capacity=False,
        ),
        explicit_config=MegatronDMIConfig(
            enabled=True,
            model_id="manifest-run",
            hook_selection="moe-inverse-map",
            dataset_provenance_mode=CONSTANT_PROVENANCE,
            topology_manifest_path=str(path),
        ),
        parallel_state_module=FakeParallelState(),
        dist_module=dist,
        unwrap_fn=lambda model: model,
        engine_factory=_fake_engine_factory,
        runtime_factory=runtime_factory,
        adaptor_cls=FakeAdaptor,
        device="cpu",
    )
    try:
        manifest = load_ep_topology_manifest(path)
        assert manifest.model_id == "manifest-run"
        assert manifest.local_expert_order_by_ep_rank == ((0, 1, 2, 3),)
        assert [
            (placement.layer_no, placement.pp_rank, placement.scope_id)
            for placement in manifest.layer_placements
        ] == [(2, 0, 0)]
        assert len(dist.all_gathers) == 2
    finally:
        handle.close()


@pytest.mark.parametrize(
    "pp,windows,batch_p2p_sync,vpp",
    [(1, False, False, None), (1, True, False, None), (2, False, False, None),
     (2, True, False, None), (2, True, True, None), (2, True, False, 2), (2, False, False, 2)],
)
def test_setup_enabled_builds_runtime_and_attaches_model(
    pp, windows, batch_p2p_sync, vpp, capsys
):
    model = [TinyModel()]
    runtime_contexts = []

    def runtime_factory(**kwargs):
        context = DMIMetadataContext(
            max_num_microbatches=kwargs["max_num_microbatches"],
            max_batch_size=kwargs["max_batch_size"],
            num_scopes=kwargs["num_scopes"],
            field_specs=kwargs["field_specs"],
            device="cpu",
        )
        runtime_contexts.append(context)
        return MegatronScheduleRuntime(
            LocalMetadataPropagator(context),
            host_engine=kwargs["host_engine"],
        )

    cfg = MegatronDMIConfig(
        enabled=True,
        model_id="run",
        dataset_provenance_mode=CONSTANT_PROVENANCE,
        recurring_d2h_windows_enabled=windows,
    )
    args = SimpleNamespace(global_batch_size=8, micro_batch_size=2, pipeline_model_parallel_size=pp,
                           virtual_pipeline_model_parallel_size=vpp)
    factory_configs = []
    messages = []

    def engine_factory(config, model_id, record_format, rank):
        factory_configs.append(config)
        return _fake_engine_factory(config, model_id, record_format, rank)

    handle = setup_megatron_dmi(
        model,
        args=args,
        model_config=SimpleNamespace(
            num_moe_experts=4, batch_p2p_sync=batch_p2p_sync,
        ),
        explicit_config=cfg,
        parallel_state_module=FakeParallelState(dp_world=2, vp_world=3, pp_world=pp),
        dist_module=FakeDist(initialized=False),
        unwrap_fn=lambda x: x,
        engine_factory=engine_factory,
        runtime_factory=runtime_factory,
        adaptor_cls=FakeAdaptor,
        device="cpu",
        printer=messages.append,
    )

    assert handle is not None
    effective_windows = windows and pp > 1 and vpp is None and not batch_p2p_sync
    assert cfg.recurring_d2h_windows_enabled is windows
    assert handle.config.recurring_d2h_windows_enabled is effective_windows
    assert factory_configs[0].recurring_d2h_windows_enabled is effective_windows
    assert handle.schedule_runtime._d2h_windows_enabled is effective_windows
    assert not handle.schedule_runtime.d2h_windows_active  # Lazy definition.
    if not windows:
        expected_warnings = []
    elif pp == 1:
        expected_warnings = [
            "[DMI] WARNING: recurring D2H windows require PP > 1; "
            "disabling recurring D2H windows"
        ]
    elif vpp is not None:
        expected_warnings = [
            "[DMI] WARNING: recurring D2H windows support only non-interleaved 1F1B; "
            "disabling recurring D2H windows for interleaved/VPP"
        ]
    elif batch_p2p_sync:
        expected_warnings = [
            "[DMI] WARNING: recurring D2H windows require Megatron "
            "batch_p2p_sync=False; disabling recurring D2H windows"
        ]
    else:
        expected_warnings = []
    assert messages == []
    assert capsys.readouterr().err.splitlines() == expected_warnings
    assert handle.model_id == "run"
    assert get_active_megatron_schedule_runtime() is handle.schedule_runtime
    assert handle.current_phase_tensor.device.type == "cpu"
    assert int(handle.current_phase_tensor.item()) == HookPhase.FWD.value
    assert handle.schedule_runtime.current_phase_tensor is handle.current_phase_tensor
    assert len(FakeAdaptor.instances) == 1
    adaptor = FakeAdaptor.instances[0]
    assert adaptor.record_runtime is handle.engine.record_runtime
    assert len(handle.engine.record_formats) == 1
    assert adaptor.dims[DimSpec.BATCH] == 2
    assert adaptor.dims[DimSpec.NUM_EXPERTS] == 4
    attach_kwargs = adaptor.attach_calls[0]
    assert attach_kwargs["model_hooks"] == []
    # Attempt status is emitted only by the last pipeline stage.
    assert len(attach_kwargs["iteration_hooks"]) == (1 if pp == 1 else 0)
    if pp == 1:
        assert attach_kwargs["iteration_hooks"][0].hook.spec.name == "iteration_attempt_status"
    assert attach_kwargs["metadata_context"] is runtime_contexts[0]
    assert attach_kwargs["current_phase_tensor"] is handle.current_phase_tensor
    assert not hasattr(model[0], "dmi_lm_per_sample_loss")

    handle.close()
    assert get_active_megatron_schedule_runtime() is None
    assert handle.engine.closed is True


@pytest.mark.parametrize("layer_stride", [1, 3, 20])
@pytest.mark.parametrize("pp_rank", [0, 1])
def test_setup_hidden_states_resolves_dims_and_global_layer_stride(layer_stride, pp_rank):
    root = nn.Module()
    local_layers = range(pp_rank * 5, (pp_rank + 1) * 5)
    root.layers = nn.ModuleList(TransformerLayer(layer + 1) for layer in local_layers)
    model = [root]

    def runtime_factory(**kwargs):
        context = DMIMetadataContext(
            max_num_microbatches=kwargs["max_num_microbatches"],
            max_batch_size=kwargs["max_batch_size"],
            num_scopes=kwargs["num_scopes"],
            field_specs=kwargs["field_specs"],
            dims=kwargs["dims"],
            megatron_distributed_info=kwargs["megatron_distributed_info"],
            tp_sequence_sharded_enabled=kwargs["tp_sequence_sharded_enabled"],
            device="cpu",
        )
        return MegatronScheduleRuntime(
            LocalMetadataPropagator(context),
            host_engine=kwargs["host_engine"],
        )

    cfg = MegatronDMIConfig(
        enabled=True,
        hook_selection="hidden-states",
        layer_stride=layer_stride,
        model_id="run",
        dataset_provenance_mode=CONSTANT_PROVENANCE,
    )
    args = SimpleNamespace(global_batch_size=4, micro_batch_size=2, seq_length=16)
    handle = setup_megatron_dmi(
        model,
        args=args,
        model_config=SimpleNamespace(hidden_size=32, sequence_parallel=False, num_layers=10),
        explicit_config=cfg,
        parallel_state_module=FakeParallelState(dp_world=1, pp_rank=pp_rank, pp_world=2),
        dist_module=FakeDist(initialized=False),
        unwrap_fn=lambda x: x,
        engine_factory=_fake_engine_factory,
        runtime_factory=runtime_factory,
        adaptor_cls=FakeAdaptor,
        device="cpu",
    )

    assert handle is not None
    adaptor = FakeAdaptor.instances[0]
    assert adaptor.dims[DimSpec.BATCH] == 2
    assert adaptor.dims[DimSpec.SEQ] == 16
    assert adaptor.dims[DimSpec.HIDDEN] == 32
    assert DimSpec.NUM_EXPERTS not in adaptor.dims
    model_hooks = adaptor.attach_calls[0]["model_hooks"]
    expected_layers = [layer for layer in local_layers if layer % layer_stride == 0]
    assert [_megatron_hook_spec(binding.hook).layer_no for binding in model_hooks] == expected_layers
    for layer in root.layers:
        assert (layer.dmi_hidden_states is not None and layer.dmi_hidden_states.enabled) == (layer.layer_number - 1 in expected_layers)
    for binding in model_hooks:
        spec = _megatron_hook_spec(binding.hook)
        assert spec.shard_policy is ShardPolicy.TP_SEQUENCE_SHARDED
        if layer_stride == 1:
            assert spec.layer_placement is HookLayerPlacement.EVERY_LAYER
            assert spec.layer_selector is None
        else:
            assert spec.layer_placement is HookLayerPlacement.LAYER_SET
            assert spec.layer_selector == tuple(range(0, 10, layer_stride))
    assert handle.schedule_runtime.propagator.context.tp_sequence_sharded_enabled == bool(expected_layers)

    handle.close()


def test_setup_resid_final_installs_pre_norm_v1_hook_on_last_stage():
    model = [TinyFinalResidualModel()]

    def runtime_factory(**kwargs):
        context = DMIMetadataContext(
            max_num_microbatches=kwargs["max_num_microbatches"],
            max_batch_size=kwargs["max_batch_size"],
            num_scopes=kwargs["num_scopes"],
            field_specs=kwargs["field_specs"],
            dims=kwargs["dims"],
            megatron_distributed_info=kwargs["megatron_distributed_info"],
            tp_sequence_sharded_enabled=kwargs["tp_sequence_sharded_enabled"],
            device="cpu",
        )
        return MegatronScheduleRuntime(
            LocalMetadataPropagator(context),
            host_engine=kwargs["host_engine"],
        )

    cfg = MegatronDMIConfig(
        enabled=True,
        hook_selection="resid_final",
        model_id="resid-final-run",
        dataset_provenance_mode=CONSTANT_PROVENANCE,
    )
    args = SimpleNamespace(global_batch_size=4, micro_batch_size=2, seq_length=16)
    handle = setup_megatron_dmi(
        model,
        args=args,
        model_config=SimpleNamespace(hidden_size=32),
        explicit_config=cfg,
        parallel_state_module=FakeParallelState(pp_rank=1, pp_world=2),
        dist_module=FakeDist(initialized=False),
        unwrap_fn=lambda x: x,
        engine_factory=_fake_engine_factory,
        runtime_factory=runtime_factory,
        adaptor_cls=FakeAdaptor,
        device="cpu",
    )

    assert handle is not None
    adaptor = FakeAdaptor.instances[0]
    assert adaptor.dims[DimSpec.BATCH] == 2
    assert adaptor.dims[DimSpec.SEQ] == 16
    assert adaptor.dims[DimSpec.HIDDEN] == 32
    hook = model[0].decoder.dmi_resid_final
    assert isinstance(hook, HookPointV1)
    assert hook.spec is not None
    assert hook.spec.name == "resid_final"
    assert hook.spec.outputs[0].name == "hook_resid_final"
    policy = _megatron_hook_spec(hook)
    assert policy.layer_no == -1
    assert policy.outputs[0].dtype is torch.bfloat16
    assert policy.outputs[0].input_shape == (
        DimSpec.SEQ,
        DimSpec.BATCH,
        DimSpec.HIDDEN,
    )
    assert policy.outputs[0].output_shape == (
        DimSpec.ACTUAL_TOKEN_PACKED,
        DimSpec.HIDDEN,
    )
    assert policy.outputs[0].transport_type is TransportType.SEQ_PREFIX_PACK
    assert policy.shard_policy is ShardPolicy.TP_SEQUENCE_SHARDED
    assert policy.layer_placement is HookLayerPlacement.NO_LAYER_LAST_PP
    assert policy.enabled_by == frozenset({"resid_final"})
    assert hook.hook_phase is HookPhase.FWD
    model_hooks = adaptor.attach_calls[0]["model_hooks"]
    assert len(model_hooks) == 1
    assert model_hooks[0].hook is hook
    iteration_hook = adaptor.attach_calls[0]["iteration_hooks"][0].hook
    assert isinstance(hook.megatron_distributed_info, MegatronDistributedInfo)
    assert hook.megatron_distributed_info is iteration_hook.megatron_distributed_info

    handle.close()


def test_setup_resid_final_has_no_active_hook_on_non_last_stage():
    model = [TinyFinalResidualModel(has_final_layernorm=False)]
    cfg = MegatronDMIConfig(
        enabled=True,
        hook_selection="resid_final",
        model_id="resid-final-non-last",
        dataset_provenance_mode=CONSTANT_PROVENANCE,
    )
    args = SimpleNamespace(global_batch_size=4, micro_batch_size=2, seq_length=16)
    handle = setup_megatron_dmi(
        model,
        args=args,
        model_config=SimpleNamespace(hidden_size=32),
        explicit_config=cfg,
        parallel_state_module=FakeParallelState(pp_rank=0, pp_world=2),
        dist_module=FakeDist(initialized=False),
        unwrap_fn=lambda x: x,
        engine_factory=_fake_engine_factory,
        runtime_factory=lambda **kwargs: MegatronScheduleRuntime(
            LocalMetadataPropagator(
                DMIMetadataContext(
                    max_num_microbatches=kwargs["max_num_microbatches"],
                    max_batch_size=kwargs["max_batch_size"],
                    num_scopes=kwargs["num_scopes"],
                    field_specs=kwargs["field_specs"],
                    device="cpu",
                )
            ),
            host_engine=kwargs["host_engine"],
        ),
        adaptor_cls=FakeAdaptor,
        device="cpu",
    )

    assert handle is not None
    # The non-last stage keeps a placement-disabled placeholder so globally
    # configured recomputation policy names resolve on every pipeline rank.
    assert isinstance(model[0].decoder.dmi_resid_final, HookPointV1)
    assert FakeAdaptor.instances[0].attach_calls[0]["model_hooks"] == []
    handle.close()


def test_setup_resid_final_rejects_missing_final_norm_on_last_stage():
    model = [TinyFinalResidualModel(has_final_layernorm=False)]
    cfg = MegatronDMIConfig(
        enabled=True,
        hook_selection="resid_final",
        model_id="resid-final-missing-norm",
        dataset_provenance_mode=CONSTANT_PROVENANCE,
    )
    args = SimpleNamespace(global_batch_size=4, micro_batch_size=2, seq_length=16)

    with pytest.raises(RuntimeError, match="requires a TransformerBlock with final_layernorm"):
        setup_megatron_dmi(
            model,
            args=args,
            model_config=SimpleNamespace(hidden_size=32),
            explicit_config=cfg,
            parallel_state_module=FakeParallelState(pp_rank=1, pp_world=2),
            dist_module=FakeDist(initialized=False),
            unwrap_fn=lambda x: x,
            engine_factory=_fake_engine_factory,
            runtime_factory=lambda **_kwargs: None,
            adaptor_cls=FakeAdaptor,
            device="cpu",
        )


def test_install_resid_final_rejects_non_v1_hook():
    model = TinyFinalResidualModel()
    model.decoder.dmi_resid_final = nn.Identity()

    with pytest.raises(TypeError, match="block.dmi_resid_final exists but is not HookPointV1"):
        _install_resid_final_hooks(model)


@pytest.mark.parametrize("hook_selection", ["vocab-logits", "vocab-logits-topk"])
@pytest.mark.parametrize("parallel_output", [True, False])
@pytest.mark.parametrize("post_process,tp_rank", [(True, 0), (True, 1), (False, 0)])
def test_capture_topology_records_actual_vocab_partition_size(
    hook_selection, parallel_output, post_process, tp_rank
):
    records = []
    schemas = []

    def engine_factory(_cfg, _model_id, record_format, _rank):
        schemas.append(record_format.schema)
        host = SimpleNamespace(submit_record=lambda *args, **kwargs: records.append(args))
        return FakeEngine(), host

    def runtime_factory(**kwargs):
        context = DMIMetadataContext(
            max_num_microbatches=kwargs["max_num_microbatches"],
            max_batch_size=kwargs["max_batch_size"],
            num_scopes=kwargs["num_scopes"],
            field_specs=kwargs["field_specs"], device="cpu",
        )
        return MegatronScheduleRuntime(LocalMetadataPropagator(context), host_engine=kwargs["host_engine"])

    handle = setup_megatron_dmi(
        [TinyGPTModel(post_process=post_process, parallel_output=parallel_output)],
        args=SimpleNamespace(global_batch_size=4, micro_batch_size=2, seq_length=16, padded_vocab_size=128),
        model_config=SimpleNamespace(params_dtype=torch.bfloat16),
        explicit_config=MegatronDMIConfig(
            enabled=True, hook_selection=hook_selection,
            vocab_logits_top_k=4 if hook_selection == "vocab-logits-topk" else None,
            model_id="vocab-metadata", dataset_provenance_mode=CONSTANT_PROVENANCE,
        ),
        parallel_state_module=FakeParallelState(tp_world=2, tp_rank=tp_rank, pp_world=2, pp_rank=int(post_process)),
        dist_module=FakeDist(initialized=False), unwrap_fn=lambda x: x,
        engine_factory=engine_factory, runtime_factory=runtime_factory,
        adaptor_cls=FakeAdaptor, device="cpu",
    )
    try:
        published = [record for record in records if record[0] == "capture_topology"]
        assert len(published) == 1
        _, row, types = published[0]
        layout = next(layout for layout in schemas[0].layouts if layout.name == "capture_topology")
        assert layout.columns[-2].name == "vocab_partition_size"
        assert layout.columns[-1].name == "weight_layout_json"
        assert len(layout.columns) == len(row) == len(types)
        assert types[-2:] == ("int64", "string")
        active = post_process and (parallel_output or tp_rank == 0)
        assert row[-2] == ((64 if parallel_output else 128) if active else 0)
        assert row[-1] == "[]"
    finally:
        handle.close()


def test_setup_vocab_logits_installs_last_stage_raw_identity_hook():
    model = [TinyGPTModel(post_process=True)]

    def runtime_factory(**kwargs):
        context = DMIMetadataContext(
            max_num_microbatches=kwargs["max_num_microbatches"],
            max_batch_size=kwargs["max_batch_size"],
            num_scopes=kwargs["num_scopes"],
            field_specs=kwargs["field_specs"],
            device="cpu",
        )
        return MegatronScheduleRuntime(
            LocalMetadataPropagator(context),
            host_engine=kwargs["host_engine"],
        )

    cfg = MegatronDMIConfig(
        enabled=True,
        hook_selection="vocab-logits",
        model_id="vocab-run",
        dataset_provenance_mode=CONSTANT_PROVENANCE,
    )
    args = SimpleNamespace(
        global_batch_size=4,
        micro_batch_size=2,
        seq_length=16,
        padded_vocab_size=128,
    )
    handle = setup_megatron_dmi(
        model,
        args=args,
        model_config=SimpleNamespace(params_dtype=torch.bfloat16),
        explicit_config=cfg,
        parallel_state_module=FakeParallelState(tp_world=2),
        dist_module=FakeDist(initialized=False),
        unwrap_fn=lambda x: x,
        engine_factory=_fake_engine_factory,
        runtime_factory=runtime_factory,
        adaptor_cls=FakeAdaptor,
        device="cpu",
    )

    assert handle is not None
    adaptor = FakeAdaptor.instances[0]
    assert adaptor.dims[DimSpec.BATCH] == 2
    assert adaptor.dims[DimSpec.SEQ] == 16
    assert adaptor.dims[DimSpec.VOCAB] == 64
    hook = model[0].dmi_vocab_logits
    assert isinstance(hook, HookPointV1)
    assert hook.spec is not None
    assert hook.spec.name == "vocab_logits"
    assert hook.spec.outputs[0].name == "vocab_logits"
    policy = _megatron_hook_spec(hook)
    assert policy.shard_policy is ShardPolicy.TP_SHARDED
    assert policy.need_token_range is False
    assert policy.outputs[0].dtype is torch.bfloat16
    assert policy.outputs[0].input_shape == (
        DimSpec.BATCH,
        DimSpec.SEQ,
        DimSpec.VOCAB,
    )
    assert adaptor.attach_calls[0]["model_hooks"][0].hook is hook

    handle.close()


@pytest.mark.parametrize("hook_selection", ["vocab-logits", "vocab-logits-topk"])
def test_setup_vocab_logits_has_no_hook_on_non_last_pipeline_stage(hook_selection):
    model = [TinyGPTModel(post_process=False)]

    def runtime_factory(**kwargs):
        context = DMIMetadataContext(
            max_num_microbatches=kwargs["max_num_microbatches"],
            max_batch_size=kwargs["max_batch_size"],
            num_scopes=kwargs["num_scopes"],
            field_specs=kwargs["field_specs"],
            device="cpu",
        )
        return MegatronScheduleRuntime(
            LocalMetadataPropagator(context), host_engine=kwargs["host_engine"]
        )

    handle = setup_megatron_dmi(
        model,
        args=SimpleNamespace(
            global_batch_size=2,
            micro_batch_size=1,
            seq_length=4,
            padded_vocab_size=16,
        ),
        model_config=SimpleNamespace(params_dtype=torch.bfloat16),
        explicit_config=MegatronDMIConfig(
            enabled=True,
            hook_selection=hook_selection,
            vocab_logits_top_k=4 if hook_selection == "vocab-logits-topk" else None,
            model_id="non-last-vocab",
            dataset_provenance_mode=CONSTANT_PROVENANCE,
        ),
        parallel_state_module=FakeParallelState(
            pp_rank=0, pp_world=2, tp_world=2
        ),
        dist_module=FakeDist(initialized=False),
        unwrap_fn=lambda x: x,
        engine_factory=_fake_engine_factory,
        runtime_factory=runtime_factory,
        adaptor_cls=FakeAdaptor,
        device="cpu",
    )
    try:
        assert model[0].dmi_vocab_logits is None
        assert model[0].dmi_vocab_logits_topk is None
        assert FakeAdaptor.instances[0].attach_calls[0]["model_hooks"] == []
    finally:
        handle.close()


@pytest.mark.parametrize(
    ("tp_world", "tp_rank", "sequence_parallel", "parallel_output"),
    [(1, 0, False, True)]
    + [(2, rank, sp, True) for rank in range(2) for sp in (False, True)]
    + [(8, rank, True, True) for rank in range(8)]
    + [(2, rank, False, False) for rank in range(2)],
)
def test_setup_vocab_logits_topk_installs_two_output_fixed_k_hook(
    tp_world, tp_rank, sequence_parallel, parallel_output
):
    model = [TinyGPTModel(post_process=True, parallel_output=parallel_output)]
    local_vocab_size = 128 // tp_world if parallel_output else 128
    top_k = min(100, local_vocab_size)

    def runtime_factory(**kwargs):
        context = DMIMetadataContext(
            max_num_microbatches=kwargs["max_num_microbatches"],
            max_batch_size=kwargs["max_batch_size"],
            num_scopes=kwargs["num_scopes"],
            field_specs=kwargs["field_specs"],
            device="cpu",
        )
        return MegatronScheduleRuntime(
            LocalMetadataPropagator(context),
            host_engine=kwargs["host_engine"],
        )

    handle = setup_megatron_dmi(
        model,
        args=SimpleNamespace(
            global_batch_size=4,
            micro_batch_size=2,
            seq_length=16,
            padded_vocab_size=128,
        ),
        model_config=SimpleNamespace(
            params_dtype=torch.bfloat16, sequence_parallel=sequence_parallel
        ),
        explicit_config=MegatronDMIConfig(
            enabled=True,
            hook_selection="vocab-logits-topk",
            vocab_logits_top_k=top_k,
            model_id="vocab-topk-run",
            dataset_provenance_mode=CONSTANT_PROVENANCE,
        ),
        parallel_state_module=FakeParallelState(tp_world=tp_world, tp_rank=tp_rank),
        dist_module=FakeDist(initialized=False),
        unwrap_fn=lambda x: x,
        engine_factory=_fake_engine_factory,
        runtime_factory=runtime_factory,
        adaptor_cls=FakeAdaptor,
        device="cpu",
    )

    assert handle is not None
    adaptor = FakeAdaptor.instances[0]
    assert adaptor.dims[DimSpec.BATCH] == 2
    assert adaptor.dims[DimSpec.SEQ] == 16
    assert DimSpec.VOCAB not in adaptor.dims
    hook = model[0].dmi_vocab_logits_topk
    assert isinstance(hook, HookPointV1)
    policy = _megatron_hook_spec(hook)
    assert policy.name == "vocab_logits_topk"
    assert [output.name for output in policy.outputs] == [
        "vocab_logits_topk_values",
        "vocab_logits_topk_indices",
    ]
    assert policy.shard_policy is (
        ShardPolicy.TP_SHARDED if parallel_output else ShardPolicy.REPLICATED
    )
    assert policy.need_token_range is False
    assert [output.dtype for output in policy.outputs] == [
        torch.bfloat16,
        torch.int32,
    ]
    assert all(
        output.input_shape == (DimSpec.BATCH, DimSpec.SEQ, top_k)
        for output in policy.outputs
    )
    bindings = adaptor.attach_calls[0]["model_hooks"]
    if parallel_output or tp_rank == 0:
        assert len(bindings) == 1
        assert bindings[0].hook is hook
        assert bindings[0].record_shard_rank == tp_rank
        assert hook.spec is not None
        logits = torch.randn(16, 2, local_vocab_size, dtype=torch.bfloat16)
        values, indices = hook.spec.preprocess(logits)
        assert values.shape == indices.shape == (2, 16, top_k)
        assert torch.equal(
            values, logits.transpose(0, 1).gather(-1, indices.long())
        )
        assert int(indices.min()) >= 0
        assert int(indices.max()) < local_vocab_size
    else:
        assert bindings == []
        assert not hook.enabled

    handle.close()


@pytest.mark.parametrize(
    ("hook_selection", "top_k", "tp_world", "padded_vocab_size", "message"),
    [
        ("vocab-logits-topk", None, 1, 128, "requires --dmi-vocab-logits-top-k"),
        ("vocab-logits-topk", 0, 1, 128, "must satisfy"),
        ("vocab-logits-topk", 129, 1, 128, "must satisfy"),
        ("vocab-logits-topk", 65, 2, 128, "local vocabulary size"),
        ("vocab-logits-topk", 4, 2, 127, "size divisible"),
        ("vocab-logits", 100, 1, 128, "configured without selecting"),
    ],
)
def test_setup_vocab_logits_topk_rejects_invalid_selection_contract(
    hook_selection,
    top_k,
    tp_world,
    padded_vocab_size,
    message,
):
    with pytest.raises(ValueError, match=message):
        setup_megatron_dmi(
            [TinyGPTModel(post_process=True)],
            args=SimpleNamespace(
                global_batch_size=2,
                micro_batch_size=1,
                seq_length=4,
                padded_vocab_size=padded_vocab_size,
            ),
            model_config=SimpleNamespace(params_dtype=torch.bfloat16),
            explicit_config=MegatronDMIConfig(
                enabled=True,
                hook_selection=hook_selection,
                vocab_logits_top_k=top_k,
                model_id="bad-top-k",
            ),
            parallel_state_module=FakeParallelState(tp_world=tp_world),
            dist_module=FakeDist(initialized=False),
            unwrap_fn=lambda x: x,
        )


@pytest.mark.parametrize(
    ("parallel_state", "hook_selection", "top_k", "message"),
    [
        (
            FakeParallelState(cp_world=2),
            "vocab-logits",
            None,
            "context-parallel size 1",
        ),
        (
            FakeParallelState(cp_world=2),
            "vocab-logits-topk",
            4,
            "context-parallel size 1",
        ),
    ],
)
def test_setup_vocab_logits_rejects_unsupported_parallelism(
    parallel_state,
    message,
    hook_selection,
    top_k,
):
    with pytest.raises(NotImplementedError, match=message):
        setup_megatron_dmi(
            [TinyGPTModel(post_process=True)],
            args=SimpleNamespace(
                global_batch_size=2,
                micro_batch_size=1,
                seq_length=4,
                padded_vocab_size=16,
            ),
            model_config=SimpleNamespace(params_dtype=torch.bfloat16),
            explicit_config=MegatronDMIConfig(
                enabled=True,
                hook_selection=hook_selection,
                vocab_logits_top_k=top_k,
                model_id="bad-parallel",
            ),
            parallel_state_module=parallel_state,
            dist_module=FakeDist(initialized=False),
            unwrap_fn=lambda x: x,
        )


def test_setup_vocab_logits_parallel_output_false_installs_replicated_with_one_warning(
    capsys,
):
    messages = []
    model = [TinyGPTModel(post_process=True, parallel_output=False)]

    def runtime_factory(**kwargs):
        context = DMIMetadataContext(
            max_num_microbatches=kwargs["max_num_microbatches"],
            max_batch_size=kwargs["max_batch_size"],
            num_scopes=kwargs["num_scopes"],
            field_specs=kwargs["field_specs"],
            device="cpu",
        )
        return MegatronScheduleRuntime(
            LocalMetadataPropagator(context), host_engine=kwargs["host_engine"]
        )

    handle = setup_megatron_dmi(
        model,
        args=SimpleNamespace(
            global_batch_size=2,
            micro_batch_size=1,
            seq_length=4,
            padded_vocab_size=16,
        ),
        model_config=SimpleNamespace(params_dtype=torch.bfloat16),
        explicit_config=MegatronDMIConfig(
            enabled=True,
            hook_selection="vocab-logits",
            model_id="replicated-vocab",
            dataset_provenance_mode=CONSTANT_PROVENANCE,
        ),
        parallel_state_module=FakeParallelState(tp_world=2),
        dist_module=FakeDist(initialized=False),
        unwrap_fn=lambda x: x,
        engine_factory=_fake_engine_factory,
        runtime_factory=runtime_factory,
        adaptor_cls=FakeAdaptor,
        device="cpu",
        printer=messages.append,
    )
    try:
        assert _megatron_hook_spec(model[0].dmi_vocab_logits).shard_policy is ShardPolicy.REPLICATED
        assert FakeAdaptor.instances[0].dims[DimSpec.VOCAB] == 16
        assert messages == []
        assert capsys.readouterr().err.splitlines() == [
            "[DMI] WARNING: vocab-logits uses replicated layout because "
            "GPTModel.parallel_output=False"
        ]
    finally:
        handle.close()


@pytest.mark.parametrize(
    "hook_selection", ["hidden-states", "resid_final", "router-logits", "router-summary"]
)
def test_setup_tp_sequence_hooks_reject_context_parallelism(hook_selection):
    model = (
        [TinyFinalResidualModel()]
        if hook_selection == "resid_final"
        else [TinyMoEModel()]
        if hook_selection in {"router-logits", "router-summary"}
        else [TinyHiddenStateModel()]
    )
    with pytest.raises(NotImplementedError, match="context-parallel size 1"):
        setup_megatron_dmi(
            model,
            args=SimpleNamespace(
                global_batch_size=2,
                micro_batch_size=1,
                seq_length=8,
            ),
            model_config=SimpleNamespace(
                hidden_size=4, num_moe_experts=2, params_dtype=torch.float32
            ),
            explicit_config=MegatronDMIConfig(
                enabled=True,
                hook_selection=hook_selection,
                model_id="cp-unsupported",
            ),
            parallel_state_module=FakeParallelState(cp_world=2),
            dist_module=FakeDist(initialized=False),
            unwrap_fn=lambda x: x,
        )


@pytest.mark.parametrize(
    ("hook_selection", "hook_name", "model_factory", "hook_getter"),
    [
        (
            "hidden-states",
            "hidden_states",
            TinyHiddenStateModel,
            lambda model: model.layer.dmi_hidden_states,
        ),
        (
            "resid_final",
            "resid_final",
            TinyFinalResidualModel,
            lambda model: model.decoder.dmi_resid_final,
        ),
        (
            "user-sequence",
            "user_sequence",
            TinyUserSequenceHookModel,
            lambda model: model.user_sequence_hook,
        ),
        (
            "router-logits",
            "router_logits",
            TinyMoEModel,
            lambda model: model.router.dmi_router_logits,
        ),
        (
            "router-summary",
            "router_probs_mean",
            TinyMoEModel,
            lambda model: model.router.dmi_router_probs_mean,
        ),
    ],
)
def test_setup_tp_sequence_hooks_fall_back_to_replicated_when_nondivisible_without_sp(
    hook_selection,
    hook_name,
    model_factory,
    hook_getter,
    capsys,
):
    model = model_factory()
    runtime_contexts = []
    messages = []

    def runtime_factory(**kwargs):
        context = DMIMetadataContext(
            max_num_microbatches=kwargs["max_num_microbatches"],
            max_batch_size=kwargs["max_batch_size"],
            num_scopes=kwargs["num_scopes"],
            field_specs=kwargs["field_specs"],
            dims=kwargs["dims"],
            megatron_distributed_info=kwargs["megatron_distributed_info"],
            tp_sequence_sharded_enabled=kwargs["tp_sequence_sharded_enabled"],
            device="cpu",
        )
        runtime_contexts.append(context)
        return MegatronScheduleRuntime(
            LocalMetadataPropagator(context),
            host_engine=kwargs["host_engine"],
        )

    handle = setup_megatron_dmi(
        [model],
        args=SimpleNamespace(
            global_batch_size=2,
            micro_batch_size=1,
            seq_length=7,
        ),
        model_config=SimpleNamespace(
            hidden_size=4, sequence_parallel=False,
            num_moe_experts=2, params_dtype=torch.float32,
        ),
        explicit_config=MegatronDMIConfig(
            enabled=True,
            hook_selection=hook_selection,
            model_id="nondivisible-sequence",
            dataset_provenance_mode=CONSTANT_PROVENANCE,
        ),
        parallel_state_module=FakeParallelState(tp_world=2),
        dist_module=FakeDist(initialized=False),
        unwrap_fn=lambda x: x,
        engine_factory=_fake_engine_factory,
        runtime_factory=runtime_factory,
        adaptor_cls=FakeAdaptor,
        device="cpu",
        printer=messages.append,
    )
    try:
        hook = hook_getter(model)
        assert _megatron_hook_spec(hook).shard_policy is ShardPolicy.REPLICATED
        assert not runtime_contexts[0].tp_sequence_sharded_enabled
        assert messages == []
        assert capsys.readouterr().err.splitlines() == [
            f"[DMI] WARNING: {hook_name} use replicated layout because "
            "sequence length 7 is not divisible by tensor-model-parallel "
            "size 2 while sequence parallelism is disabled"
        ]
    finally:
        handle.close()


def test_vocab_logits_dtype_requires_megatron_parameter_dtype():
    assert _vocab_logits_dtype(SimpleNamespace(params_dtype=torch.float32)) is torch.float32
    with pytest.raises(ValueError, match="params_dtype"):
        _vocab_logits_dtype(SimpleNamespace())


def test_setup_loss_summary_installs_only_selected_hook():
    model = [TinyModel()]
    runtime_contexts = []

    def runtime_factory(**kwargs):
        context = DMIMetadataContext(
            max_num_microbatches=kwargs["max_num_microbatches"],
            max_batch_size=kwargs["max_batch_size"],
            num_scopes=kwargs["num_scopes"],
            field_specs=kwargs["field_specs"],
            device="cpu",
        )
        runtime_contexts.append(context)
        return MegatronScheduleRuntime(
            LocalMetadataPropagator(context),
            host_engine=kwargs["host_engine"],
        )

    cfg = MegatronDMIConfig(
        enabled=True,
        hook_selection="loss-summary",
        model_id="run",
        dataset_provenance_mode=CONSTANT_PROVENANCE,
    )
    args = SimpleNamespace(global_batch_size=4, micro_batch_size=2)
    handle = setup_megatron_dmi(
        model,
        args=args,
        model_config=SimpleNamespace(),
        explicit_config=cfg,
        parallel_state_module=FakeParallelState(dp_world=1),
        dist_module=FakeDist(initialized=False),
        unwrap_fn=lambda x: x,
        engine_factory=_fake_engine_factory,
        runtime_factory=runtime_factory,
        adaptor_cls=FakeAdaptor,
        device="cpu",
    )

    assert handle is not None
    assert hasattr(model[0], "dmi_lm_per_sample_loss")
    assert model[0].dmi_lm_per_sample_loss.suppress_recompute is True
    loss_policy = _megatron_hook_spec(model[0].dmi_lm_per_sample_loss)
    assert loss_policy.shard_policy is ShardPolicy.DP_SHARDED
    assert loss_policy.need_token_range is False
    assert loss_policy.binding_metadata_fields == frozenset()
    assert FakeAdaptor.instances[0].dims == {DimSpec.BATCH: 2}
    assert len(FakeAdaptor.instances[0].attach_calls[0]["model_hooks"]) == 1
    assert runtime_contexts[0].field_specs == {}

    handle.close()


@pytest.mark.parametrize("selection", ["token-loss", "token-loss,loss-summary", "loss-summary"])
def test_setup_token_loss_is_independent_from_loss_summary(selection):
    model = [TinyGPTModel()]

    def runtime_factory(**kwargs):
        context = DMIMetadataContext(
            max_num_microbatches=kwargs["max_num_microbatches"],
            max_batch_size=kwargs["max_batch_size"],
            num_scopes=kwargs["num_scopes"], field_specs=kwargs["field_specs"], device="cpu",
        )
        return MegatronScheduleRuntime(LocalMetadataPropagator(context), host_engine=kwargs["host_engine"])

    handle = setup_megatron_dmi(
        model,
        args=SimpleNamespace(global_batch_size=4, micro_batch_size=2, seq_length=16),
        model_config=SimpleNamespace(),
        explicit_config=MegatronDMIConfig(
            enabled=True, hook_selection=selection, model_id="run",
            dataset_provenance_mode=CONSTANT_PROVENANCE,
        ),
        parallel_state_module=FakeParallelState(), dist_module=FakeDist(initialized=False),
        unwrap_fn=lambda x: x, engine_factory=_fake_engine_factory,
        runtime_factory=runtime_factory, adaptor_cls=FakeAdaptor, device="cpu",
    )
    try:
        selected = set(selection.split(","))
        assert hasattr(model[0], "dmi_lm_per_token_loss") == ("token-loss" in selected)
        assert hasattr(model[0], "dmi_lm_per_sample_loss") == ("loss-summary" in selected)
        bindings = FakeAdaptor.instances[0].attach_calls[0]["model_hooks"]
        assert len(bindings) == len(selected)
        if "token-loss" in selected:
            hook = model[0].dmi_lm_per_token_loss
            policy = _megatron_hook_spec(hook)
            assert hook.suppress_recompute is True
            assert hook.spec.preprocess is None
            assert hook.spec.outputs[0].storage is OutputStorage.TENSOR
            assert hook.spec.outputs[0].transport_type is TransportType.IDENTITY
            assert policy.outputs[0].input_shape == (DimSpec.BATCH, DimSpec.SEQ)
            assert policy.need_token_range
            assert policy.supported_layouts == frozenset({HookInputLayout.SEQ_BATCH})
            assert handle.config.hook_selection == selection
    finally:
        handle.close()


def test_token_loss_records_each_dp_replica_once_on_last_pp_stage():
    model = TinyGPTModel()
    _install_token_loss_hook(model)
    hook = model.dmi_lm_per_token_loss
    _install_token_loss_hook(model)
    assert model.dmi_lm_per_token_loss is hook
    first_stage = TinyGPTModel(post_process=False)
    _install_token_loss_hook(first_stage)
    assert not hasattr(first_stage, "dmi_lm_per_token_loss")
    emitted = []
    for pp_rank in range(2):
        for dp_rank in range(2):
            for tp_rank in range(8):
                rank = MegatronRankContext(
                    global_rank=(pp_rank * 2 + dp_rank) * 8 + tp_rank,
                    tp_rank=tp_rank, tp_world_size=8, pp_rank=pp_rank, pp_world_size=2,
                    dp_rank=dp_rank, dp_world_size=2, cp_rank=0, cp_world_size=1,
                    ep_rank=dp_rank * 8 + tp_rank, ep_world_size=16,
                    vp_rank=None, num_layers=2,
                )
                active = _active_hooks_for_rank([MegatronHookBinding(hook)], rank)
                if active:
                    assert active[0].record_shard_rank == dp_rank
                    emitted.append((pp_rank, dp_rank, tp_rank))
    assert emitted == [(1, 0, 0), (1, 1, 0)]


def test_setup_router_health_hooks_installs_entropy_and_expert_counts():
    model = [TinyMoEModel()]
    runtime_contexts = []

    def runtime_factory(**kwargs):
        context = DMIMetadataContext(
            max_num_microbatches=kwargs["max_num_microbatches"],
            max_batch_size=kwargs["max_batch_size"],
            num_scopes=kwargs["num_scopes"],
            field_specs=kwargs["field_specs"],
            device="cpu",
        )
        runtime_contexts.append(context)
        return MegatronScheduleRuntime(
            LocalMetadataPropagator(context),
            host_engine=kwargs["host_engine"],
        )

    cfg = MegatronDMIConfig(
        enabled=True,
        hook_selection="router-entropy,expert-counts",
        model_id="run",
        dataset_provenance_mode=CONSTANT_PROVENANCE,
    )
    args = SimpleNamespace(global_batch_size=4, micro_batch_size=2, seq_length=16)
    handle = setup_megatron_dmi(
        model,
        args=args,
        model_config=SimpleNamespace(num_moe_experts=64),
        explicit_config=cfg,
        parallel_state_module=FakeParallelState(dp_world=1),
        dist_module=FakeDist(initialized=False),
        unwrap_fn=lambda x: x,
        engine_factory=_fake_engine_factory,
        runtime_factory=runtime_factory,
        adaptor_cls=FakeAdaptor,
        device="cpu",
    )

    router = model[0].router
    assert handle is not None
    assert _megatron_hook_spec(router.dmi_router_token_entropy_mean).layer_no == 2
    assert router.dmi_router_token_entropy_mean.spec.outputs[0].name == "router_token_entropy_mean"
    assert router.dmi_pre_drop_token_count.spec.outputs[0].name == "pre_drop_token_count"
    assert router.dmi_post_drop_token_count.spec.outputs[0].name == "post_drop_token_count"
    for hook in (
        router.dmi_router_token_entropy_mean,
        router.dmi_pre_drop_token_count,
        router.dmi_post_drop_token_count,
    ):
        assert _megatron_hook_spec(hook).shard_policy is ShardPolicy.TP_SEQUENCE_SHARDED
    assert FakeAdaptor.instances[0].dims[DimSpec.NUM_EXPERTS] == 64
    assert "valid_count" in runtime_contexts[0].field_specs

    handle.close()


@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize("sequence_parallel", [False, True])
@pytest.mark.parametrize("hook_selection", ["router-logits", "router-summary", "router-entropy"])
def test_setup_router_hooks_install_sequence_sharded_contract(
    tp_rank, sequence_parallel, hook_selection
) -> None:
    model = [TinyMoEModel()]
    runtime_contexts = []

    def runtime_factory(**kwargs):
        context = DMIMetadataContext(
            max_num_microbatches=kwargs["max_num_microbatches"],
            max_batch_size=kwargs["max_batch_size"],
            num_scopes=kwargs["num_scopes"],
            field_specs=kwargs["field_specs"],
            dims=kwargs["dims"],
            megatron_distributed_info=kwargs["megatron_distributed_info"],
            tp_sequence_sharded_enabled=kwargs["tp_sequence_sharded_enabled"],
            device="cpu",
        )
        runtime_contexts.append(context)
        return MegatronScheduleRuntime(
            LocalMetadataPropagator(context),
            host_engine=kwargs["host_engine"],
        )

    cfg = MegatronDMIConfig(
        enabled=True,
        hook_selection=hook_selection,
        model_id="run",
        dataset_provenance_mode=CONSTANT_PROVENANCE,
    )
    args = SimpleNamespace(global_batch_size=4, micro_batch_size=2, seq_length=16)
    handle = setup_megatron_dmi(
        model,
        args=args,
        model_config=SimpleNamespace(
            num_moe_experts=64,
            moe_router_dtype="fp32",
            params_dtype=torch.bfloat16,
            sequence_parallel=sequence_parallel,
        ),
        explicit_config=cfg,
        parallel_state_module=FakeParallelState(tp_world=2, tp_rank=tp_rank),
        dist_module=FakeDist(initialized=False),
        unwrap_fn=lambda x: x,
        engine_factory=_fake_engine_factory,
        runtime_factory=runtime_factory,
        adaptor_cls=FakeAdaptor,
        device="cpu",
    )

    assert handle is not None
    router = model[0].router
    hook = {
        "router-logits": router.dmi_router_logits,
        "router-summary": router.dmi_router_probs_mean,
        "router-entropy": router.dmi_router_token_entropy_mean,
    }[hook_selection]
    assert isinstance(hook, HookPointV1)
    policy = _megatron_hook_spec(hook)
    assert policy.shard_policy is ShardPolicy.TP_SEQUENCE_SHARDED
    assert policy.need_token_range is True
    assert policy.binding_metadata_fields == frozenset({MegatronMetadataField.VALID_COUNT})
    assert policy.outputs[0].dtype is torch.float32
    if hook_selection == "router-logits":
        assert policy.preprocess is None
        assert hook.spec.outputs[0].transport_type is TransportType.SEQ_PREFIX_PACK
        assert policy.outputs[0].input_shape == (
            DimSpec.SEQ, DimSpec.BATCH, DimSpec.NUM_EXPERTS,
        )
        assert policy.outputs[0].output_shape == (
            DimSpec.ACTUAL_TOKEN_PACKED, DimSpec.NUM_EXPERTS,
        )
        assert router.dmi_router_probs_mean is None
    elif hook_selection == "router-summary":
        assert policy.preprocess == router._dmi_router_probs_mean_from_logits
        assert hook.spec.outputs[0].transport_type is TransportType.IDENTITY
        assert policy.outputs[0].input_shape == (DimSpec.BATCH, DimSpec.NUM_EXPERTS)
        assert policy.outputs[0].output_shape == (DimSpec.BATCH, DimSpec.NUM_EXPERTS)
        assert router.dmi_router_logits is None
    else:
        assert policy.preprocess == router._dmi_router_token_entropy_mean_from_logits
        assert hook.spec.outputs[0].transport_type is TransportType.IDENTITY
        assert hook.spec.outputs[0].storage is OutputStorage.SCALAR_FLOAT
        assert policy.outputs[0].input_shape == (DimSpec.BATCH, 1)
        assert policy.outputs[0].output_shape == (DimSpec.BATCH, 1)
        assert router.dmi_router_logits is None
        assert router.dmi_router_probs_mean is None
    assert FakeAdaptor.instances[0].dims == {
        DimSpec.BATCH: 2,
        DimSpec.NUM_EXPERTS: 64,
        DimSpec.SEQ: 16,
    }
    bindings = FakeAdaptor.instances[0].attach_calls[0]["model_hooks"]
    assert len(bindings) == 1
    assert bindings[0].record_shard_rank == tp_rank
    assert "valid_count" in runtime_contexts[0].field_specs
    assert runtime_contexts[0].tp_sequence_sharded_enabled

    handle.close()


@pytest.mark.parametrize(
    ("configured", "params_dtype", "expected"),
    [
        ("fp32", torch.bfloat16, torch.float32),
        ("fp64", torch.bfloat16, torch.float64),
        (None, torch.bfloat16, torch.bfloat16),
    ],
)
def test_router_logits_dtype_matches_megatron_gating_policy(
    configured, params_dtype, expected
) -> None:
    model_config = SimpleNamespace(
        moe_router_dtype=configured,
        params_dtype=params_dtype,
    )

    assert _router_logits_dtype(model_config) is expected


def test_router_logits_dtype_rejects_unsupported_configuration() -> None:
    with pytest.raises(ValueError, match="Unsupported Megatron moe_router_dtype"):
        _router_logits_dtype(
            SimpleNamespace(moe_router_dtype="fp16", params_dtype=torch.float16)
        )

    with pytest.raises(ValueError, match="requires model_config.params_dtype"):
        _router_logits_dtype(SimpleNamespace(moe_router_dtype=None))


def test_loss_summary_inactive_on_non_emitting_rank_uses_no_metadata_fields():
    model = [TinyModel()]
    runtime_contexts = []

    def runtime_factory(**kwargs):
        context = DMIMetadataContext(
            max_num_microbatches=kwargs["max_num_microbatches"],
            max_batch_size=kwargs["max_batch_size"],
            num_scopes=kwargs["num_scopes"],
            field_specs=kwargs["field_specs"],
            device="cpu",
        )
        runtime_contexts.append(context)
        return MegatronScheduleRuntime(
            LocalMetadataPropagator(context),
            host_engine=kwargs["host_engine"],
        )

    cfg = MegatronDMIConfig(
        enabled=True,
        hook_selection="loss-summary",
        model_id="run",
        dataset_provenance_mode=CONSTANT_PROVENANCE,
    )
    args = SimpleNamespace(global_batch_size=4, micro_batch_size=2)
    handle = setup_megatron_dmi(
        model,
        args=args,
        model_config=SimpleNamespace(),
        explicit_config=cfg,
        parallel_state_module=FakeParallelState(tp_rank=1, pp_rank=1, pp_world=2),
        dist_module=FakeDist(initialized=False),
        unwrap_fn=lambda x: x,
        engine_factory=_fake_engine_factory,
        runtime_factory=runtime_factory,
        adaptor_cls=FakeAdaptor,
        device="cpu",
    )

    assert handle is not None
    assert hasattr(model[0], "dmi_lm_per_sample_loss")
    assert model[0].dmi_lm_per_sample_loss.enabled is False
    assert runtime_contexts[0].field_specs == {}
    assert FakeAdaptor.instances[0].attach_calls[0]["model_hooks"] == []

    handle.close()


def test_setup_publishes_stable_required_metadata_field_names():
    model = [TinyModel()]
    runtime_contexts = []

    def runtime_factory(**kwargs):
        context = DMIMetadataContext(
            max_num_microbatches=kwargs["max_num_microbatches"],
            max_batch_size=kwargs["max_batch_size"],
            num_scopes=kwargs["num_scopes"],
            field_specs=kwargs["field_specs"],
            device="cpu",
        )
        runtime_contexts.append(context)
        return MegatronScheduleRuntime(
            LocalMetadataPropagator(context),
            host_engine=kwargs["host_engine"],
        )

    args = SimpleNamespace(
        global_batch_size=4,
        micro_batch_size=2,
        sft=True,
        dmi_packed_max_conversations_per_row=1,
        context_parallel_size=1,
    )
    handle = setup_megatron_dmi(
        model,
        args=args,
        model_config=SimpleNamespace(),
        explicit_config=MegatronDMIConfig(
            enabled=True,
            hook_selection="loss-summary",
            model_id="run",
            dataset_provenance_mode=(
                "train=dynamic,valid=constant-zero,test=constant-zero"
            ),
        ),
        parallel_state_module=FakeParallelState(),
        dist_module=FakeDist(initialized=False),
        unwrap_fn=lambda x: x,
        engine_factory=_fake_engine_factory,
        runtime_factory=runtime_factory,
        adaptor_cls=FakeAdaptor,
        device="cpu",
    )

    assert handle is not None
    assert model[0].dmi_lm_per_sample_loss.enabled is True
    assert len(FakeAdaptor.instances[0].attach_calls[0]["model_hooks"]) == 1
    assert tuple(runtime_contexts[0].field_specs) == (
        "valid_count",
        "segment_metadata",
        "dataset_id",
    )
    assert {
        name: spec.gpu_visible
        for name, spec in runtime_contexts[0].field_specs.items()
    } == {
        "valid_count": False,
        "segment_metadata": True,
        "dataset_id": False,
    }
    assert args.dmi_required_metadata_fields == (
        "valid_count",
        "segment_metadata",
        "dataset_id",
    )

    handle.close()


def test_hook_selection_parser_only_parses_selected_names():
    assert parse_hook_selection("router-summary,loss-summary") == {
        "router-summary",
        "loss-summary",
    }
    assert parse_hook_selection(None) == {"router-summary"}
    with pytest.raises(ValueError, match="empty DMI hook selection"):
        parse_hook_selection("router-summary,")


@pytest.mark.parametrize(
    (
        "record_type",
        "need_token_range",
        "transport_type",
        "dynamic_provenance",
        "expected",
    ),
    [
        (RecordType.PER_SAMPLE, False, TransportType.IDENTITY, False, frozenset()),
        (
            RecordType.PER_SAMPLE,
            True,
            TransportType.IDENTITY,
            False,
            frozenset({MegatronMetadataField.VALID_COUNT}),
        ),
        (
            RecordType.PER_SAMPLE,
            False,
            TransportType.PREFIX_STRIP,
            False,
            frozenset({MegatronMetadataField.VALID_COUNT}),
        ),
        (
            RecordType.PER_SAMPLE,
            False,
            TransportType.SEQ_PREFIX_PACK,
            False,
            frozenset({MegatronMetadataField.VALID_COUNT}),
        ),
        (
            RecordType.PER_SAMPLE,
            False,
            TransportType.SEGMENTED_PACK,
            False,
            frozenset({MegatronMetadataField.VALID_COUNT}),
        ),
        (
            RecordType.PER_SAMPLE,
            False,
            TransportType.IDENTITY,
            True,
            frozenset({MegatronMetadataField.DATASET_ID}),
        ),
        (
            RecordType.PER_EXECUTION,
            True,
            TransportType.PREFIX_STRIP,
            True,
            frozenset(),
        ),
    ],
)
def test_record_metadata_requirements_are_consumer_derived(
    record_type,
    need_token_range,
    transport_type,
    dynamic_provenance,
    expected,
):
    assert required_record_metadata_fields(
        record_type=record_type,
        need_token_range=need_token_range,
        transport_type=transport_type,
        dynamic_dataset_provenance=dynamic_provenance,
    ) == expected


def test_setup_registers_grad_norm_as_coordinator_iteration_hook():
    model = [TinyModel()]

    def runtime_factory(**kwargs):
        context = DMIMetadataContext(
            max_num_microbatches=kwargs["max_num_microbatches"],
            max_batch_size=kwargs["max_batch_size"],
            num_scopes=kwargs["num_scopes"],
            field_specs=kwargs["field_specs"],
            device="cpu",
        )
        return MegatronScheduleRuntime(
            LocalMetadataPropagator(context),
            host_engine=kwargs["host_engine"],
        )

    handle = setup_megatron_dmi(
        model,
        args=SimpleNamespace(global_batch_size=4, micro_batch_size=2),
        model_config=SimpleNamespace(),
        explicit_config=MegatronDMIConfig(
            enabled=True,
            hook_selection="grad-norm",
            model_id="run",
        ),
        parallel_state_module=FakeParallelState(dp_world=1),
        dist_module=FakeDist(initialized=False),
        unwrap_fn=lambda x: x,
        engine_factory=_fake_engine_factory,
        runtime_factory=runtime_factory,
        adaptor_cls=FakeAdaptor,
        device="cpu",
    )

    assert handle is not None
    assert handle.grad_norm_hook is not None
    bindings = FakeAdaptor.instances[0].attach_calls[0]["iteration_hooks"]
    assert [binding.hook.spec.name for binding in bindings] == [
        "iteration_attempt_status",
        "grad_norm",
    ]
    assert all(binding.record_dp_rank == -1 for binding in bindings)
    assert all(binding.record_shard_rank == -1 for binding in bindings)
    handle.close()


def test_router_weights_supports_dp_replica_capture():
    root = nn.Module()
    root.router = TopKRouter()
    root.router.config = SimpleNamespace(num_moe_experts=4, hidden_size=8)
    root.router.weight = nn.Parameter(torch.arange(32.).reshape(4,8))
    class Replicas(FakeDist):
        def all_gather_object(self, output, value):
            if isinstance(value, list) and value and isinstance(value[0], dict) and "available" in value[0]:
                output[:] = [[dict(r, producer_rank=rank) for r in value] for rank in range(2)]
            else:
                # Metadata reports are normally the per-domain dataclass.
                from dataclasses import replace
                output[:] = [replace(value, global_rank=rank, dense_dp_rank=rank) for rank in range(2)]
    handle = setup_megatron_dmi(
        [root], args=SimpleNamespace(global_batch_size=4, micro_batch_size=2),
        model_config=root.router.config,
        explicit_config=MegatronDMIConfig(enabled=True, hook_selection="router-weights", model_id="run"),
        parallel_state_module=FakeParallelState(dp_world=2),
        dist_module=Replicas(world_size=2), unwrap_fn=lambda x:x,
        engine_factory=lambda *args:(FakeEngine(),None), adaptor_cls=FakeAdaptor, device="cpu")
    try:
        assert len(handle.weight_captures) == 1
        assert handle.weight_captures[0].pack().numel() == 32*4//2
    finally:
        handle.close()


def test_recompute_hook_policy_preserves_defaults_and_applies_both_overrides():
    retain = _policy_binding("retain-me", suppress_recompute=True)
    suppress = _policy_binding("suppress-me", suppress_recompute=False)
    unchanged = _policy_binding("unchanged", suppress_recompute=False)

    _apply_recompute_hook_policy(
        [retain, suppress, unchanged],
        selected_names={"retain-me", "suppress-me", "unchanged"},
        recompute_names_raw="retain-me",
        no_recompute_names_raw="suppress-me",
    )

    assert retain.hook.suppress_recompute is False
    assert suppress.hook.suppress_recompute is True
    assert unchanged.hook.suppress_recompute is False


def _loss_summary_setup(*, recompute_hook=None, recompute_granularity=None, cuda_graph_impl=None):
    model = [TinyModel()]
    handle = setup_megatron_dmi(
        model,
        args=SimpleNamespace(global_batch_size=4, micro_batch_size=2,
                             recompute_granularity=None, cuda_graph_impl=cuda_graph_impl),
        model_config=SimpleNamespace(recompute_granularity=recompute_granularity),
        explicit_config=MegatronDMIConfig(
            enabled=True, hook_selection="loss-summary", model_id="run",
            dataset_provenance_mode=CONSTANT_PROVENANCE, recompute_hook=recompute_hook,
        ),
        parallel_state_module=FakeParallelState(dp_world=1),
        dist_module=FakeDist(initialized=False),
        unwrap_fn=lambda x: x,
        engine_factory=_fake_engine_factory,
        adaptor_cls=FakeAdaptor,
        device="cpu",
    )
    return model, handle


@pytest.mark.parametrize("granularity", [None, "selective", "full"])
@pytest.mark.parametrize("recompute_hook", [None, "loss-summary"])
def test_setup_reads_activation_recompute_from_the_model_config(granularity, recompute_hook, capsys):
    FakeAdaptor.instances.clear()
    model, handle = _loss_summary_setup(recompute_hook=recompute_hook,
                                        recompute_granularity=granularity)
    try:
        attach = FakeAdaptor.instances[0].attach_calls[0]
        assert attach["activation_recompute_enabled"] is (granularity is not None)
        assert model[0].dmi_lm_per_sample_loss.suppress_recompute is (recompute_hook is None)
        warnings = [line for line in capsys.readouterr().err.splitlines() if "no effect" in line]
        if recompute_hook is not None and granularity is None:
            assert warnings == [
                "[DMI] WARNING: --dmi-recompute-hook has no effect because activation "
                "recomputation is off"
            ]
        else:
            assert warnings == []
    finally:
        handle.close()


@pytest.mark.parametrize("cuda_graph_impl,recompute_hook,granularity,rejected", [
    ("transformer_engine", "loss-summary", "full", True),
    ("transformer_engine", None, "full", False),
    ("transformer_engine", "loss-summary", None, False),
    ("local", "loss-summary", "full", False),
])
def test_setup_refuses_retained_recompute_with_te_cuda_graphs(
    cuda_graph_impl, recompute_hook, granularity, rejected,
):
    if rejected:
        with pytest.raises(ValueError, match="Transformer Engine CUDA graphs"):
            _loss_summary_setup(recompute_hook=recompute_hook, recompute_granularity=granularity,
                                cuda_graph_impl=cuda_graph_impl)
        return
    _, handle = _loss_summary_setup(recompute_hook=recompute_hook, recompute_granularity=granularity,
                                    cuda_graph_impl=cuda_graph_impl)
    handle.close()


@pytest.mark.parametrize(
    ("selected_names", "recompute_names", "no_recompute_names", "message"),
    [
        ({"selected"}, "missing", None, "cannot enable unselected hooks"),
        ({"selected"}, "selected", "selected", "occur in both lists"),
        ({"selected"}, "selected,selected", None, "duplicate"),
        ({"selected"}, "selected,", None, "empty"),
    ],
)
def test_recompute_hook_policy_rejects_invalid_lists(
    selected_names,
    recompute_names,
    no_recompute_names,
    message,
):
    binding = _policy_binding("selected", suppress_recompute=True)
    with pytest.raises(ValueError, match=message):
        _apply_recompute_hook_policy(
            [binding],
            selected_names=selected_names,
            recompute_names_raw=recompute_names,
            no_recompute_names_raw=no_recompute_names,
        )


def test_recompute_hook_policy_does_not_enable_or_silently_ignore_hooks():
    unselected = _policy_binding("other", suppress_recompute=True)
    unselected.hook.enabled = False

    with pytest.raises(ValueError, match="resolve to no selected HookPointV1"):
        _apply_recompute_hook_policy(
            [unselected],
            selected_names={"selected"},
            recompute_names_raw="selected",
            no_recompute_names_raw=None,
        )

    assert unselected.hook.enabled is False
    assert unselected.hook.suppress_recompute is True


def test_standard_dataset_topology_auto_detects_modes_per_phase(monkeypatch):
    _install_fake_megatron_blend_resolver(
        monkeypatch,
        (
            None,
            (
                (["train-a", "train-b"], [0.7, 0.3]),
                (["valid-a"], [1.0]),
                None,
            ),
        ),
    )
    provider = SimpleNamespace(dmi_standard_dataset_provider=True)

    modes = _resolve_dataset_provenance_modes(
        SimpleNamespace(mock_data=False, multiple_validation_sets=False),
        provider,
        configured_mode="auto",
        has_per_sample_hooks=True,
    )

    assert modes == {
        "train": "dynamic",
        "valid": "constant-zero",
        "test": "constant-zero",
    }


def test_dataset_provenance_auto_requires_standard_provider():
    with pytest.raises(ValueError, match="custom providers must configure"):
        _resolve_dataset_provenance_modes(
            SimpleNamespace(mock_data=False, multiple_validation_sets=False),
            object(),
            configured_mode="auto",
            has_per_sample_hooks=True,
        )


def test_no_per_sample_hooks_need_no_dataset_topology_resolution():
    modes = _resolve_dataset_provenance_modes(
        SimpleNamespace(),
        object(),
        configured_mode="auto",
        has_per_sample_hooks=False,
    )
    assert set(modes.values()) == {"constant-zero"}


@pytest.mark.parametrize('selection', [{'router_topk_expert_ids'}, {'router_topk_weights'}, {'router_topk_expert_ids','router_topk_weights'}])
def test_router_topk_outputs_independently_selected(selection, monkeypatch):
    from dmi_megatron_integration.startup import _install_router_topk_hooks
    class TopKRouter(nn.Module):
        def __init__(self):
            super().__init__()
            self.dmi_router_topk=None
            self.layer_number=1
            self.topk=2
        def _dmi_router_topk_from_routing(self,*args):
            return torch.tensor([[[1,3]]]),torch.tensor([[[0.25,0.75]]])
    router=TopKRouter()
    _install_router_topk_hooks(router,dtype=torch.float32,selected_outputs=selection)
    policy=_megatron_hook_spec(router.dmi_router_topk)
    assert {output.name for output in policy.outputs}==selection
    hook = router.dmi_router_topk
    hook.spec = policy.resolve({DimSpec.BATCH: 1, DimSpec.SEQ: 1})
    observed = []
    runtime = SimpleNamespace(
        should_emit=lambda hook: True,
        prepare_output=lambda **kwargs: observed.append(kwargs),
    )
    hook._bind_record_runtime(
        output_ids=range(len(policy.outputs)),
        ring_payload=torch.empty(1, dtype=torch.uint8),
        hook_runtime=runtime,
        gate_tensor=None,
        gate_value=0,
    )
    monkeypatch.setattr(hook, "_dispatch", lambda spec, output: None)
    hook(None)
    assert len(observed) == len(selection)
    expected = dict(zip(
        ("router_topk_expert_ids", "router_topk_weights"),
        router._dmi_router_topk_from_routing(None),
    ))
    for spec, record in zip(policy.outputs, observed):
        torch.testing.assert_close(record["output"].tensor, expected[spec.name])
        assert record["output"].tensor.dtype == spec.dtype


@pytest.mark.parametrize("indices,stride", [((), 1), ((1, 1), 1), ((-1,), 1), ((4,), 1), ((1.0,), 1), ((True,), 1), ((1,), 2)])
def test_explicit_layer_selection_rejects_invalid_requests(indices, stride):
    from dmi_megatron_integration.startup import _resolve_capture_layers
    with pytest.raises(ValueError, match="--dmi-layer-indices"):
        _resolve_capture_layers(num_layers=4, layer_stride=stride, layer_indices=indices)


def test_explicit_layers_cli_and_virtual_pipeline_scopes():
    from argparse import ArgumentParser
    from megatron.training.arguments import _add_dmi_args
    from dmi_megatron_integration.startup import _collect_selected_hooks, _resolve_capture_layers
    args = _add_dmi_args(ArgumentParser()).parse_args(["--dmi-layer-indices", "6", "1"])
    cfg = resolve_megatron_dmi_config(args, environ={})
    assert cfg.layer_indices == (6, 1)
    selected = _resolve_capture_layers(num_layers=8, layer_stride=1, layer_indices=cfg.layer_indices)
    assert selected == (1, 6)
    roots = []
    for scope, layers in [(0, (0, 1)), (1, (4, 5)), (2, (6, 7))]:
        root = nn.Module()
        root.vp_stage = scope
        root.layers = nn.ModuleList(TransformerLayer(i + 1) for i in layers)
        roots.append(root)
    _install_hidden_state_hooks(roots, capture_layers=selected)
    hooks = _select_hook_layers(_collect_selected_hooks(roots, "hidden-states"),
                               num_layers=8, layer_stride=1, layer_indices=selected)
    assert [(_megatron_hook_spec(b.hook).layer_no, b.scope_id) for b in hooks] == [(1, 0), (6, 2)]
    assert all(layer.dmi_hidden_states is None for layer in roots[1].layers)


@pytest.mark.parametrize("installer", ["_install_moe_input_hooks", "_install_moe_inverse_map_hooks", "_install_moe_packed_weighted_output_hooks"])
def test_excluded_layer_skips_dispatcher_validation_and_sampler(installer):
    from dmi_megatron_integration import startup
    from dmi_megatron_integration.hooks.source_sampling import SourceSampling, BUILTIN_ROUND_ROBIN
    layer = type("MoELayer", (nn.Module,), {} )()
    layer.layer_number = 2
    layer.token_dispatcher = SimpleNamespace()
    layer.dmi_moe_packed_weighted_output = None
    kwargs = dict(capture_layers=(0,))
    if installer == "_install_moe_packed_weighted_output_hooks":
        kwargs['source_sampling'] = SourceSampling(BUILTIN_ROUND_ROBIN, {'count': 1})
    fn = getattr(startup, installer)
    fn([layer], **kwargs)
    assert not hasattr(layer.token_dispatcher, 'dmi_source_sampling')
    assert not list(layer.children())
    kwargs['capture_layers'] = (1,)
    with pytest.raises((ValueError, NotImplementedError), match="[Aa]llto[Aa]ll"):
        fn([layer], **kwargs)


def test_global_recompute_declarations_allow_empty_local_stage_and_custom_aliases():
    from dmi_megatron_integration.startup import _recompute_declarations
    remote = {('remote_custom', ('custom', 'alias'), False), ('hidden-states', ('hidden-states',), False)}
    class Dist:
        def is_available(self): return True
        def is_initialized(self): return True
        def get_world_size(self): return 2
        def all_gather_object(self, out, value): out[:] = [value, remote]
    declarations = _recompute_declarations([nn.Module()], Dist())
    _apply_recompute_hook_policy([], selected_names={'alias', 'hidden-states'},
        recompute_names_raw=None, no_recompute_names_raw='alias,hidden-states', declarations=declarations)
    with pytest.raises(ValueError, match='conflicting'):
        _apply_recompute_hook_policy([], selected_names={'alias', 'custom'},
            recompute_names_raw='alias', no_recompute_names_raw='custom', declarations=declarations)
    with pytest.raises(ValueError, match='resolve to no'):
        _apply_recompute_hook_policy([], selected_names={'absent'}, recompute_names_raw=None,
            no_recompute_names_raw='absent', declarations=declarations)
    with pytest.raises(ValueError, match='PER_ITERATION'):
        _apply_recompute_hook_policy([], selected_names={'q-weights'}, recompute_names_raw=None,
            no_recompute_names_raw='q-weights', declarations=declarations)


def test_uninstalled_layer_hooks_still_declare_recompute_capabilities():
    from dmi_megatron_integration.startup import _recompute_declarations
    layer = TransformerLayer(6)
    _install_hidden_state_hooks([layer], capture_layers=(0,))
    assert layer.dmi_hidden_states is None
    declarations = _recompute_declarations([layer], FakeDist(initialized=False))
    _apply_recompute_hook_policy([], selected_names={'hidden-states'}, recompute_names_raw=None,
        no_recompute_names_raw='hidden-states', declarations=declarations)


def test_excluded_sampled_layer_preserves_te_output_slots_without_sampler():
    from megatron.core.transformer.enums import CudaGraphScope
    from dmi_megatron_integration.startup import _install_moe_packed_weighted_output_hooks
    from dmi_megatron_integration.hooks.source_sampling import SourceSampling, BUILTIN_ROUND_ROBIN
    layer = type('MoELayer', (nn.Module,), {})()
    layer.layer_number = 1
    layer.config = SimpleNamespace(cuda_graph_impl='transformer_engine',
                                   cuda_graph_scope=[CudaGraphScope.moe_preprocess])
    dispatcher = type('MoEAlltoAllTokenDispatcher', (), {})()
    dispatcher.cudagraph_attrs = []
    layer.token_dispatcher = dispatcher
    _install_moe_packed_weighted_output_hooks([layer],
        SourceSampling(BUILTIN_ROUND_ROBIN, {'count': 1}), capture_layers=(1,))
    assert dispatcher.dmi_preserve_source_count_graph_outputs
    assert dispatcher.cudagraph_attrs == ['dmi_source_counts_gpu']
    assert dispatcher.dmi_source_counts_gpu is None
    assert not hasattr(dispatcher, 'dmi_source_sampling')
    assert not list(layer.children())


@pytest.mark.parametrize(
    "graph_impl,graph_scope,valid_selection,accepted",
    [
        ("local", [], None, False),
        ("local", [], "none", True),
        ("none", [], None, True),
        ("local", [SimpleNamespace(name="full_iteration")], None, True),
    ],
    ids=["local_graphs_same_selection", "local_graphs_differing_selection",
         "no_graphs", "full_iteration"],
)
def test_direct_packed_metadata_rejects_eval_replay_of_training_graphs(
    graph_impl, graph_scope, valid_selection, accepted,
):
    args = SimpleNamespace(
        global_batch_size=2, micro_batch_size=1,
        cuda_graph_impl=graph_impl, cuda_graph_scope=graph_scope,
    )

    def setup():
        return setup_megatron_dmi(
            [TinyModel()],
            args=args,
            model_config=SimpleNamespace(num_moe_experts=4),
            explicit_config=MegatronDMIConfig(
                enabled=True, model_id="run", dataset_provenance_mode=CONSTANT_PROVENANCE,
                valid_hook_selection=valid_selection, eager_direct_packed_metadata=True,
            ),
            parallel_state_module=FakeParallelState(),
            dist_module=FakeDist(initialized=False),
            unwrap_fn=lambda x: x,
            engine_factory=_fake_engine_factory,
            adaptor_cls=FakeAdaptor,
            device="cpu",
        )

    if not accepted:
        with pytest.raises(ValueError, match="DMI_EAGER_DIRECT_PACKED_METADATA"):
            setup()
        return
    handle = setup()
    try:
        assert FakeAdaptor.instances[-1].eager_direct_packed_metadata is True
    finally:
        handle.close()


def test_input_token_ids_hook_records_each_dp_replica_once_on_first_pp_stage():
    from dmi_megatron_integration.hooks.selection import HOOK_SELECTION_NAMES
    from dmi_megatron_integration.signals.capture import OBSERVATION_HOOKS
    assert "token-ids" in HOOK_SELECTION_NAMES
    assert OBSERVATION_HOOKS["input_token_ids"] == "token-ids"
    model = TinyGPTModel()
    _install_input_token_ids_hook(model)
    hook = model.dmi_input_token_ids
    _install_input_token_ids_hook(model)
    assert model.dmi_input_token_ids is hook
    later_stage = TinyGPTModel(pre_process=False)
    _install_input_token_ids_hook(later_stage)
    assert not hasattr(later_stage, "dmi_input_token_ids")
    policy = _megatron_hook_spec(hook)
    assert hook.suppress_recompute is True
    assert policy.enabled_by == frozenset({"token-ids"})
    output = policy.outputs[0]
    assert output.name == "input_token_ids"
    assert output.input_shape == (DimSpec.SEQ, DimSpec.BATCH)
    assert output.output_shape == (DimSpec.ACTUAL_TOKEN_PACKED,)
    assert output.dtype is torch.int32
    assert output.transport_type is TransportType.SEQ_PREFIX_PACK
    assert policy.shard_policy is ShardPolicy.REPLICATED
    assert policy.layer_placement is HookLayerPlacement.NO_LAYER_FIRST_PP
    tokens = torch.arange(6, dtype=torch.int64).reshape(2, 3)
    packed = policy.preprocess(tokens)
    assert packed.dtype is torch.int32 and packed.is_contiguous()
    assert torch.equal(packed, tokens.t().to(torch.int32))
    emitted = []
    for pp_rank in range(2):
        for dp_rank in range(2):
            for tp_rank in range(2):
                rank = MegatronRankContext(
                    global_rank=(pp_rank * 2 + dp_rank) * 2 + tp_rank,
                    tp_rank=tp_rank, tp_world_size=2, pp_rank=pp_rank, pp_world_size=2,
                    dp_rank=dp_rank, dp_world_size=2, cp_rank=0, cp_world_size=1,
                    ep_rank=0, ep_world_size=1, vp_rank=None, num_layers=2,
                )
                if _active_hooks_for_rank([MegatronHookBinding(hook)], rank):
                    emitted.append((pp_rank, dp_rank, tp_rank))
    assert emitted == [(0, 0, 0), (0, 1, 0)]


def test_input_token_ids_requires_context_parallel_size_one():
    with pytest.raises(NotImplementedError, match="token-ids"):
        setup_megatron_dmi(
            [TinyGPTModel()],
            args=SimpleNamespace(global_batch_size=4, micro_batch_size=2, seq_length=16, context_parallel_size=2),
            model_config=SimpleNamespace(),
            explicit_config=MegatronDMIConfig(
                enabled=True, hook_selection="token-ids", model_id="run",
                dataset_provenance_mode=CONSTANT_PROVENANCE,
            ),
            parallel_state_module=FakeParallelState(), dist_module=FakeDist(initialized=False),
            unwrap_fn=lambda x: x, engine_factory=_fake_engine_factory,
            adaptor_cls=FakeAdaptor, device="cpu",
        )
