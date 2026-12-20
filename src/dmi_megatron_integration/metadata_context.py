"""DMI metadata context for Megatron training hooks.

This module stores small tensors needed by HookPointV1 preprocessing.  It does
not import Megatron-LM and does not know Megatron schedules; schedule patches
decide when to ingest a microbatch and when a microbatch enters a hook-owning
scope.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from itertools import accumulate
from typing import Any, Mapping, Sequence

import torch

from .hooks.specs import DimSpec, MegatronDistributedInfo


@dataclass(frozen=True)
class _PreparedValidCounts:
    counts: tuple[int, ...]
    prefix: tuple[int, ...]

    @property
    def token_count(self) -> int:
        return self.prefix[-1]


def _normalize_int_tuple(values: Sequence[int]) -> tuple[int, ...]:
    if isinstance(values, tuple) and all(type(value) is int for value in values):
        return values
    return tuple(int(value) for value in values)


def _prepare_valid_counts(
    counts: Sequence[int], *, sequence_start: int = 0,
    sequence_length: int | None = None,
) -> _PreparedValidCounts:
    values = _normalize_int_tuple(counts)
    if any(value < 0 for value in values):
        raise ValueError("valid counts must be non-negative")
    if sequence_length is not None:
        values = tuple(max(0, min(sequence_length, value - sequence_start))
                       for value in values)
    return _PreparedValidCounts(values, (0, *accumulate(values)))


@dataclass
class _PreparedPacking:
    global_counts: _PreparedValidCounts
    local_counts: dict[tuple[int, int], _PreparedValidCounts] = field(default_factory=dict)

    def counts_for(
        self, sequence_start: int | None = None, sequence_length: int | None = None,
    ) -> _PreparedValidCounts:
        if sequence_start is None:
            return self.global_counts
        if sequence_length is None:
            raise ValueError("TP-local counts require a sequence length")
        key = (sequence_start, sequence_length)
        if key not in self.local_counts:
            self.local_counts[key] = _prepare_valid_counts(
                self.global_counts.counts, sequence_start=key[0], sequence_length=key[1],
            )
        return self.local_counts[key]


class DMIMetadataDirection(Enum):
    FWD = "fwd"
    BWD = "bwd"


@dataclass(frozen=True)
class DMIMetadataFieldSpec:
    name: str
    shape: Sequence[int | DimSpec | str]
    dtype: torch.dtype
    source_scope: str = "microbatch"
    current_scope: str = "direction_scope"
    gpu_visible: bool = True

    def resolved_shape(self, dims: Mapping[str | DimSpec, int]) -> tuple[int, ...]:
        out: list[int] = []
        for dim in self.shape:
            if isinstance(dim, int):
                out.append(int(dim))
            elif dim in dims:
                out.append(int(dims[dim]))
            elif isinstance(dim, DimSpec) and dim.value in dims:
                out.append(int(dims[dim.value]))
            else:
                raise KeyError(f"Unresolved metadata dim {dim!r} for {self.name}")
        return tuple(out)


def valid_count_field_spec(
    size: int | DimSpec = DimSpec.BATCH,
    *,
    gpu_visible: bool = True,
) -> DMIMetadataFieldSpec:
    return DMIMetadataFieldSpec(
        name="valid_count",
        shape=[size],
        dtype=torch.int64,
        gpu_visible=gpu_visible,
    )


def dataset_id_field_spec(size: int | DimSpec = DimSpec.BATCH) -> DMIMetadataFieldSpec:
    return DMIMetadataFieldSpec(
        name="dataset_id",
        shape=[size],
        dtype=torch.int64,
        gpu_visible=False,
    )


def segment_metadata_field_spec(segment_capacity: int) -> DMIMetadataFieldSpec:
    if segment_capacity <= 0:
        raise ValueError("segment_capacity must be positive")
    return DMIMetadataFieldSpec(
        name="segment_metadata",
        shape=[2 * int(segment_capacity)],
        dtype=torch.int64,
    )


class DMIMetadataContext:
    """Stable-address source/current buffers for DMI preprocessing metadata."""

    def __init__(
        self,
        *,
        max_num_microbatches: int,
        max_batch_size: int,
        num_scopes: int,
        field_specs: Sequence[DMIMetadataFieldSpec] | None = None,
        dims: Mapping[str | DimSpec, int] | None = None,
        megatron_distributed_info: MegatronDistributedInfo | None = None,
        tp_sequence_sharded_enabled: bool = False,
        device: torch.device | str | int | None = None,
    ) -> None:
        if max_num_microbatches <= 0:
            raise ValueError("max_num_microbatches must be positive")
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        if num_scopes <= 0:
            raise ValueError("num_scopes must be positive")

        self.max_num_microbatches = int(max_num_microbatches)
        self.max_batch_size = int(max_batch_size)
        self.num_scopes = int(num_scopes)
        if isinstance(device, int):
            self.device = torch.device("cuda", device)
        else:
            self.device = torch.device(device) if device is not None else torch.device("cuda")
        self.dims: dict[str | DimSpec, int] = {DimSpec.BATCH: self.max_batch_size}
        if dims is not None:
            self.dims.update(dict(dims))
        self.dims[DimSpec.BATCH] = self.max_batch_size
        self.dims[DimSpec.BATCH.value] = self.max_batch_size
        self.megatron_distributed_info = megatron_distributed_info
        self.tp_sequence_sharded_enabled = bool(tp_sequence_sharded_enabled)
        self.tp_sequence_start: int | None = None
        self.tp_sequence_length: int | None = None
        if self.tp_sequence_sharded_enabled:
            if not isinstance(megatron_distributed_info, MegatronDistributedInfo):
                raise TypeError(
                    "TP-sequence-sharded metadata requires MegatronDistributedInfo"
                )
            global_sequence_length = self.dims.get(
                DimSpec.SEQ, self.dims.get(DimSpec.SEQ.value)
            )
            if global_sequence_length is None:
                raise KeyError("TP-sequence-sharded metadata requires DimSpec.SEQ")
            tp_world_size = int(megatron_distributed_info.tp_world_size)
            tp_rank = int(megatron_distributed_info.tp_rank)
            if tp_world_size <= 0 or not 0 <= tp_rank < tp_world_size:
                raise ValueError("invalid TP rank or world size in MegatronDistributedInfo")
            if int(global_sequence_length) % tp_world_size != 0:
                raise ValueError(
                    "DMI TP sequence sharding requires sequence length divisible by "
                    f"tensor-model-parallel size: {global_sequence_length} % "
                    f"{tp_world_size} != 0"
                )
            self.tp_sequence_length = int(global_sequence_length) // tp_world_size
            self.tp_sequence_start = tp_rank * self.tp_sequence_length

        specs = (
            (valid_count_field_spec(),)
            if field_specs is None
            else tuple(field_specs)
        )
        if len({spec.name for spec in specs}) != len(specs):
            raise ValueError("metadata field names must be unique")
        self.field_specs: dict[str, DMIMetadataFieldSpec] = {spec.name: spec for spec in specs}
        self.active_num_microbatches = 0
        self._direction_to_index = {
            DMIMetadataDirection.FWD.value: 0,
            DMIMetadataDirection.BWD.value: 1,
        }

        self._source_buffers: dict[str, torch.Tensor] = {}
        self._source_cpu_buffers: dict[str, torch.Tensor] = {}
        self._source_cpu_packets: dict[torch.dtype, torch.Tensor] = {}
        self._field_packet_ranges: dict[str, tuple[torch.dtype, int, int]] = {}
        self._current_buffers: dict[str, torch.Tensor] = {}
        self._prepared_packings: dict[int, _PreparedPacking] = {}
        self._pinned_count_buffers: dict[str, torch.Tensor] = {}
        self._prefix_variants: set[str] = set()
        self._scope_microbatches: dict[tuple[int, int], int] = {}
        self._uploads_pending: set[int] = set()
        self._sources_used: set[int] = set()
        self._upload_events = []
        self._source_use_events = []
        wire_offsets: dict[torch.dtype, int] = {}
        resolved_shapes: dict[str, tuple[int, ...]] = {}
        for spec in specs:
            if spec.dtype not in (torch.int64, torch.float64):
                raise TypeError(
                    f"DMI CPU metadata field {spec.name!r} must use Int64 or Float64"
                )
            shape = spec.resolved_shape(self.dims)
            resolved_shapes[spec.name] = shape
            numel = 1
            for dim in shape:
                numel *= int(dim)
            offset = wire_offsets.get(spec.dtype, 0)
            self._field_packet_ranges[spec.name] = (spec.dtype, offset, numel)
            wire_offsets[spec.dtype] = offset + numel

        for dtype, packet_length in wire_offsets.items():
            self._source_cpu_packets[dtype] = torch.zeros(
                (self.max_num_microbatches, packet_length),
                dtype=dtype,
                device="cpu",
            )
        for spec in specs:
            dtype, offset, numel = self._field_packet_ranges[spec.name]
            shape = resolved_shapes[spec.name]
            self._source_cpu_buffers[spec.name] = self._source_cpu_packets[dtype].narrow(
                1, offset, numel
            ).view(self.max_num_microbatches, *shape)
            if spec.gpu_visible:
                self._source_buffers[spec.name] = torch.zeros(
                    (self.max_num_microbatches, *shape),
                    dtype=spec.dtype,
                    device=self.device,
                )
                self._current_buffers[spec.name] = torch.zeros(
                    (len(self._direction_to_index), self.num_scopes, *shape),
                    dtype=spec.dtype,
                    device=self.device,
                )
        if self.tp_sequence_sharded_enabled:
            if "valid_count" not in self._current_buffers:
                raise ValueError(
                    "TP-sequence-sharded metadata requires GPU-visible valid_count"
                )
            self._current_buffers["tp_seq_sharded_valid_count"] = torch.zeros(
                (len(self._direction_to_index), self.num_scopes, self.max_batch_size),
                dtype=torch.int64,
                device=self.device,
            )
            self._source_buffers["tp_seq_sharded_valid_count"] = torch.zeros(
                (self.max_num_microbatches, self.max_batch_size),
                dtype=torch.int64, device=self.device,
            )
        if "valid_count" in self._source_buffers:
            for name in ("valid_count", "tp_seq_sharded_valid_count"):
                if name in self._source_buffers:
                    self._pinned_count_buffers[name] = torch.empty(
                        tuple(self._source_buffers[name].shape), dtype=torch.int64,
                        device="cpu", pin_memory=self.device.type == "cuda",
                    )
            if self.device.type == "cuda":
                # External events retain upload/scope-copy dependencies during
                # full-iteration graph replay as well as eager execution.
                self._upload_events = [torch.cuda.Event(external=True)
                                       for _ in range(self.max_num_microbatches)]
                self._source_use_events = [torch.cuda.Event(external=True)
                                          for _ in range(self.max_num_microbatches)]
        self._active_field_names = frozenset(self.field_specs)
        # Set per scope by the schedule runtime: eager packed producers then
        # read the source rows directly, so the packed-count copies are skipped.
        self.skip_packed_current_copies = False
        # Retained recompute re-runs forward hooks inside a microbatch's
        # backward; refill the forward slot so they read that microbatch.
        self.refresh_forward_on_backward = False
        self._source_views: dict[tuple[str, int], torch.Tensor] = {}
        # Packing depends only on the counts; numpy views write pinned staging
        # without building a temporary tensor per field and microbatch.
        self._packing_cache: dict[tuple[int, ...], _PreparedPacking] = {}
        self._pinned_numpy: dict[tuple[str, int], Any] = {}
        # Set per iteration by the schedule runtime when eager packed producers
        # read count tensors directly: counts then come from a value-keyed GPU
        # cache instead of a per-microbatch upload into the source rows.
        self.direct_packed_iteration = False
        self._direct_count_cache: dict[tuple[int, ...], dict[str, torch.Tensor]] = {}
        self._cpu_numpy: dict[tuple[str, int], Any] = {}
        self._direct_microbatches: dict[int, dict[str, torch.Tensor]] = {}

    def register_valid_count_prefix(self, *, tp_local: bool = False) -> str:
        """Bind a required packing variant before capture; buffers remain stable."""
        name = "tp_seq_sharded_valid_count" if tp_local else "valid_count"
        if name not in self._pinned_count_buffers:
            raise ValueError(f"packing prefix requires GPU-visible {name}")
        prefix_name = name + "_prefix"
        if name in self._prefix_variants:
            return prefix_name
        self._prefix_variants.add(name)
        self._pinned_count_buffers[prefix_name] = torch.empty(
            (self.max_num_microbatches, self.max_batch_size + 1), dtype=torch.int64,
            device="cpu", pin_memory=self.device.type == "cuda",
        )
        self._source_buffers[prefix_name] = torch.zeros(
            (self.max_num_microbatches, self.max_batch_size + 1),
            dtype=torch.int64, device=self.device,
        )
        self._current_buffers[prefix_name] = torch.zeros(
            (2, self.num_scopes, self.max_batch_size + 1),
            dtype=torch.int64, device=self.device,
        )
        # Binding can follow metadata preload, including in adapter unit tests.
        for microbatch_id in self._prepared_packings:
            self._upload_prepared_counts(microbatch_id)
        for (direction_idx, scope_id), microbatch_id in self._scope_microbatches.items():
            self._current_buffers[prefix_name][direction_idx, scope_id].copy_(
                self._source_buffers[prefix_name][microbatch_id],
            )
        return prefix_name

    def set_active_fields(self, names: Sequence[str]) -> None:
        active = tuple(str(name) for name in names)
        if len(active) != len(set(active)):
            raise ValueError("DMI active metadata field names must be unique")
        unknown = set(active) - set(self.field_specs)
        if unknown:
            raise KeyError(f"Unknown DMI metadata fields: {sorted(unknown)}")
        if self.tp_sequence_sharded_enabled and "valid_count" not in active:
            raise ValueError(
                "TP-sequence-sharded metadata requires active valid_count"
            )
        self._active_field_names = frozenset(active)

    @property
    def active_field_names(self) -> frozenset[str]:
        return self._active_field_names

    def active_cpu_packets(self, microbatch_id: int) -> dict[torch.dtype, torch.Tensor]:
        self._check_allocated_microbatch_id(microbatch_id)
        packet_ends: dict[torch.dtype, int] = {}
        for name in self._active_field_names:
            dtype, offset, numel = self._field_packet_ranges[name]
            packet_ends[dtype] = max(packet_ends.get(dtype, 0), offset + numel)
        return {
            dtype: self._source_cpu_packets[dtype][microbatch_id].narrow(0, 0, end)
            for dtype, end in packet_ends.items()
            if end > 0
        }

    def begin_iteration(self, active_num_microbatches: int, *, clear_buffers: bool = True) -> None:
        if active_num_microbatches < 0:
            raise ValueError("active_num_microbatches must be non-negative")
        if active_num_microbatches > self.max_num_microbatches:
            raise ValueError(
                "active_num_microbatches exceeds max_num_microbatches: "
                f"{active_num_microbatches} > {self.max_num_microbatches}"
            )
        self.active_num_microbatches = int(active_num_microbatches)
        if not clear_buffers:
            return
        self._prepared_packings.clear()
        self._scope_microbatches.clear()
        self._direct_microbatches.clear()
        if self._uploads_pending or self._sources_used:
            stream = torch.cuda.current_stream(self.device)
            for index in self._uploads_pending:
                stream.wait_event(self._upload_events[index])
            for index in self._sources_used:
                stream.wait_event(self._source_use_events[index])
        for buf in self._source_cpu_buffers.values():
            buf.zero_()
        for buf in self._source_buffers.values():
            buf.zero_()
        for buf in self._current_buffers.values():
            buf.zero_()

    def ingest_microbatch(
        self,
        microbatch_id: int,
        fields: Mapping[str, torch.Tensor | Sequence[int] | int],
        cpu_fields: Mapping[str, torch.Tensor | Sequence[int] | int] | None = None,
    ) -> None:
        self._check_microbatch_id(microbatch_id)
        self.load_source_microbatch(microbatch_id, fields, cpu_fields=cpu_fields)

    def load_source_microbatch(
        self,
        microbatch_id: int,
        fields: Mapping[str, torch.Tensor | Sequence[int] | int],
        cpu_fields: Mapping[str, torch.Tensor | Sequence[int] | int] | None = None,
    ) -> None:
        self._check_allocated_microbatch_id(microbatch_id)
        for name in self._active_field_names:
            spec = self.field_specs[name]
            if name not in fields and (cpu_fields is None or name not in cpu_fields):
                raise KeyError(f"Missing DMI metadata field {name!r}")
            cpu_value_source = (
                fields[name]
                if cpu_fields is None or name not in cpu_fields
                else cpu_fields[name]
            )
            if (self.direct_packed_iteration and name == "valid_count"
                    and isinstance(cpu_value_source, torch.Tensor)
                    and not cpu_value_source.is_cuda and cpu_value_source.dtype == spec.dtype):
                # Direct iterations: write the CPU row through a cached numpy view.
                row = self._cpu_numpy.get((name, microbatch_id))
                if row is None:
                    row = self._cpu_numpy[(name, microbatch_id)] = (
                        self._source_cpu_buffers[name][microbatch_id].view(-1).numpy())
                values = cpu_value_source.reshape(-1).numpy()
                if values.size > row.size:
                    raise ValueError(
                        f"DMI CPU metadata field {name!r} has too many elements: "
                        f"{values.size} > {row.size}"
                    )
                row[:] = 0
                row[: values.size] = values
                continue
            cpu_target = self._source_cpu_buffers[name][microbatch_id]
            cpu_target.zero_()
            cpu_value = self._normalize_cpu_field_value(cpu_value_source, spec)
            if cpu_value.numel() > cpu_target.numel():
                raise ValueError(
                    f"DMI CPU metadata field {name!r} has too many elements: "
                    f"{cpu_value.numel()} > {cpu_target.numel()}"
                )
            cpu_target.view(-1)[: cpu_value.numel()].copy_(cpu_value.view(-1))

            if not spec.gpu_visible or name == "valid_count":
                continue
            if name not in fields:
                raise KeyError(f"Missing GPU-visible DMI metadata field {name!r}")
            target = self._source_buffers[name][microbatch_id]
            target.zero_()
            value = self._normalize_field_value(fields[name], spec)
            if value.numel() > target.numel():
                raise ValueError(
                    f"DMI metadata field {name!r} has too many elements: "
                    f"{value.numel()} > {target.numel()}"
                )
            target.view(-1)[: value.numel()].copy_(value.view(-1))
        self._prepare_cpu_packing(microbatch_id)
        self._upload_prepared_counts(microbatch_id)

    def _prepare_cpu_packing(self, microbatch_id: int) -> None:
        if "valid_count" not in self._active_field_names:
            return
        counts = self.source_cpu("valid_count", microbatch_id)
        packing = self._packing_cache.get(counts)
        if packing is None:
            packing = _PreparedPacking(_prepare_valid_counts(counts))
            sequence_length = self.dims.get(DimSpec.SEQ, self.dims.get(DimSpec.SEQ.value))
            if sequence_length is not None and any(
                count > int(sequence_length) for count in packing.global_counts.counts
            ):
                raise ValueError("valid count exceeds configured sequence length")
            if self.tp_sequence_sharded_enabled:
                packing.counts_for(self.tp_sequence_start, self.tp_sequence_length)
            if len(self._packing_cache) >= 4096:
                self._packing_cache.clear()
            self._packing_cache[counts] = packing
        self._prepared_packings[microbatch_id] = packing

    def _upload_prepared_counts(self, microbatch_id: int) -> None:
        if "valid_count" not in self._pinned_count_buffers or "valid_count" not in self._active_field_names:
            return
        if self.direct_packed_iteration and self.device.type == "cuda":
            self._direct_microbatches[microbatch_id] = self._direct_counts_for(
                self._prepared_packings[microbatch_id])
            return
        self._upload_source_counts(microbatch_id)

    def _direct_counts_for(self, packing: _PreparedPacking) -> dict[str, torch.Tensor]:
        key = packing.global_counts.counts
        tensors = self._direct_count_cache.get(key)
        if tensors is not None:
            return tensors
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("CPU packing metadata must be prepared/uploaded before graph capture/replay")
        tensors = {}
        for name in ("valid_count", "tp_seq_sharded_valid_count"):
            if name not in self._pinned_count_buffers:
                continue
            counts = (packing.global_counts if name == "valid_count" else
                      packing.counts_for(self.tp_sequence_start, self.tp_sequence_length))
            fields = ((name, counts.counts),)
            if name in self._prefix_variants:
                fields += ((name + "_prefix", counts.prefix),)
            for field_name, values in fields:
                row = self._source_buffers[field_name][0]
                tensor = torch.zeros_like(row)
                tensor[: len(values)].copy_(torch.tensor(values, dtype=torch.int64), non_blocking=False)
                tensors[field_name] = tensor
        if len(self._direct_count_cache) >= 1024:
            self._direct_count_cache.clear()
        self._direct_count_cache[key] = tensors
        return tensors

    def direct_count(self, name: str, microbatch_id: int) -> torch.Tensor:
        return self._direct_microbatches[microbatch_id][name]

    def _upload_source_counts(self, microbatch_id: int) -> None:
        packing = self._prepared_packings[microbatch_id]
        stream = None
        if self.device.type == "cuda":
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("CPU packing metadata must be prepared/uploaded before graph capture/replay")
            stream = torch.cuda.current_stream(self.device)
            if microbatch_id in self._uploads_pending:
                event = self._upload_events[microbatch_id]
                if not event.query():
                    # Only recycling pinned bytes needs a host wait, and only
                    # when their previous asynchronous upload is still active.
                    event.synchronize()
            if microbatch_id in self._sources_used:
                stream.wait_event(self._source_use_events[microbatch_id])
        for name in ("valid_count", "tp_seq_sharded_valid_count"):
            if name not in self._pinned_count_buffers:
                continue
            counts = (packing.global_counts if name == "valid_count" else
                      packing.counts_for(self.tp_sequence_start, self.tp_sequence_length))
            fields = ((name, counts.counts),)
            if name in self._prefix_variants:
                fields += ((name + "_prefix", counts.prefix),)
            for field_name, values in fields:
                staging = self._pinned_count_buffers[field_name][microbatch_id]
                staging_values = self._pinned_numpy.get((field_name, microbatch_id))
                if staging_values is None:
                    staging_values = self._pinned_numpy[(field_name, microbatch_id)] = staging.numpy()
                staging_values[:] = values
                self._source_buffers[field_name][microbatch_id].copy_(staging, non_blocking=True)
        if stream is not None:
            self._upload_events[microbatch_id].record(stream)
            self._uploads_pending.add(microbatch_id)

    def prepared_packing(self, microbatch_id: int) -> _PreparedPacking | None:
        self._check_allocated_microbatch_id(microbatch_id)
        return self._prepared_packings.get(microbatch_id)

    def enter_scope(
        self,
        direction: DMIMetadataDirection | str,
        scope_id: int,
        microbatch_id: int,
    ) -> None:
        direction_idx = self._direction_index(direction)
        self._check_scope_id(scope_id)
        self._check_microbatch_id(microbatch_id)
        if not self.skip_packed_current_copies and self._direct_microbatches.pop(microbatch_id, None) is not None:
            # This scope reads the current buffers: populate the source rows now.
            self._upload_source_counts(microbatch_id)
        elif (self.skip_packed_current_copies and microbatch_id in self._direct_microbatches
              and self._active_field_names == {"valid_count"}):
            # Counts come from the value cache: no source rows to wait for,
            # copy, or protect for this scope.
            self._scope_microbatches[(self._direction_index(direction), scope_id)] = microbatch_id
            return
        stream = torch.cuda.current_stream(self.device) if self._upload_events else None
        if stream is not None and microbatch_id in self._uploads_pending:
            stream.wait_event(self._upload_events[microbatch_id])
        skip_packed = self.skip_packed_current_copies
        slots = (direction_idx,)
        if direction_idx == self._direction_to_index[DMIMetadataDirection.BWD.value] \
                and self.refresh_forward_on_backward:
            slots = (direction_idx, self._direction_to_index[DMIMetadataDirection.FWD.value])
        for slot in slots:
            for name in self._active_field_names:
                if name not in self._current_buffers or (skip_packed and name == "valid_count"):
                    continue
                self._current_buffers[name][slot, scope_id].copy_(
                    self._source_buffers[name][microbatch_id]
                )
            if self.tp_sequence_sharded_enabled and not skip_packed:
                local = self._current_buffers["tp_seq_sharded_valid_count"][slot, scope_id]
                local.copy_(self._source_buffers["tp_seq_sharded_valid_count"][microbatch_id])
            for name in () if skip_packed else self._prefix_variants:
                prefix_name = name + "_prefix"
                self._current_buffers[prefix_name][slot, scope_id].copy_(
                    self._source_buffers[prefix_name][microbatch_id],
                )
            self._scope_microbatches[(slot, scope_id)] = microbatch_id
        if stream is not None and "valid_count" in self._pinned_count_buffers:
            self._source_use_events[microbatch_id].record(stream)
            self._sources_used.add(microbatch_id)

    def current(
        self,
        name: str,
        direction: DMIMetadataDirection | str,
        scope_id: int,
    ) -> torch.Tensor:
        if name not in self._current_buffers:
            raise KeyError(f"Unknown DMI metadata field {name!r}")
        direction_idx = self._direction_index(direction)
        self._check_scope_id(scope_id)
        return self._current_buffers[name][direction_idx, scope_id]

    def source(self, name: str, microbatch_id: int) -> torch.Tensor:
        if name not in self._source_buffers:
            raise KeyError(f"Unknown DMI metadata field {name!r}")
        self._check_allocated_microbatch_id(microbatch_id)
        return self._source_buffers[name][microbatch_id]

    def source_view(self, name: str, microbatch_id: int) -> torch.Tensor:
        """Cached ``source(name, microbatch_id)``; source buffers never move."""
        key = (name, microbatch_id)
        view = self._source_views.get(key)
        if view is None:
            view = self._source_views[key] = self.source(name, microbatch_id)
        return view

    def source_cpu_tensor(self, name: str, microbatch_id: int) -> torch.Tensor:
        if name not in self._source_cpu_buffers:
            raise KeyError(f"Unknown DMI metadata field {name!r}")
        self._check_allocated_microbatch_id(microbatch_id)
        return self._source_cpu_buffers[name][microbatch_id]

    def source_cpu(self, name: str, microbatch_id: int) -> tuple[int, ...]:
        tensor = self.source_cpu_tensor(name, microbatch_id)
        return tuple(int(x) for x in tensor.view(-1).tolist())

    def sync_source_gpu_from_cpu(self, name: str, microbatch_id: int) -> None:
        if name not in self.field_specs:
            raise KeyError(f"Unknown DMI metadata field {name!r}")
        self._check_allocated_microbatch_id(microbatch_id)
        if name not in self._source_buffers:
            raise ValueError(f"DMI metadata field {name!r} is CPU-only")
        if name == "valid_count":
            self._prepare_cpu_packing(microbatch_id)
            self._upload_prepared_counts(microbatch_id)
            return
        self._source_buffers[name][microbatch_id].copy_(
            self._source_cpu_buffers[name][microbatch_id],
            non_blocking=True,
        )

    def end_iteration(self) -> None:
        self.active_num_microbatches = 0
        self._prepared_packings.clear()

    def _normalize_field_value(
        self,
        value: torch.Tensor | Sequence[int] | int,
        spec: DMIMetadataFieldSpec,
    ) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.to(device=self.device, dtype=spec.dtype, non_blocking=True).contiguous()
        return torch.as_tensor(value, dtype=spec.dtype, device=self.device).contiguous()

    @staticmethod
    def _normalize_cpu_field_value(
        value: torch.Tensor | Sequence[int] | int,
        spec: DMIMetadataFieldSpec,
    ) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            if value.is_cuda:
                raise RuntimeError(
                    f"DMI CPU metadata field {spec.name!r} must not be recovered from CUDA"
                )
            return value.to(device="cpu", dtype=spec.dtype).contiguous()
        return torch.as_tensor(value, dtype=spec.dtype, device="cpu").contiguous()

    def _direction_index(self, direction: DMIMetadataDirection | str) -> int:
        key = direction.value if isinstance(direction, DMIMetadataDirection) else str(direction)
        if key not in self._direction_to_index:
            raise KeyError(f"Unknown DMI metadata direction {direction!r}")
        return self._direction_to_index[key]

    def _check_microbatch_id(self, microbatch_id: int) -> None:
        if microbatch_id < 0 or microbatch_id >= self.active_num_microbatches:
            raise IndexError(
                f"microbatch_id {microbatch_id} outside active iteration "
                f"[0, {self.active_num_microbatches})"
            )

    def _check_allocated_microbatch_id(self, microbatch_id: int) -> None:
        if microbatch_id < 0 or microbatch_id >= self.max_num_microbatches:
            raise IndexError(
                f"microbatch_id {microbatch_id} outside allocated range "
                f"[0, {self.max_num_microbatches})"
            )

    def _check_scope_id(self, scope_id: int) -> None:
        if scope_id < 0 or scope_id >= self.num_scopes:
            raise IndexError(f"scope_id {scope_id} outside [0, {self.num_scopes})")


class DMIMetadataPropagator(ABC):
    """Schedule-facing API for moving metadata into hook-visible buffers."""

    def __init__(self, context: DMIMetadataContext) -> None:
        self.context = context

    @property
    @abstractmethod
    def is_metadata_source_rank(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def begin_iteration(self, active_num_microbatches: int) -> None:
        raise NotImplementedError

    @abstractmethod
    def ingest_microbatch(
        self,
        microbatch_id: int,
        fields: Mapping[str, torch.Tensor | Sequence[int] | int],
        cpu_fields: Mapping[str, torch.Tensor | Sequence[int] | int] | None = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def wait_microbatch(self, microbatch_id: int) -> None:
        raise NotImplementedError

    @abstractmethod
    def enter_scope(
        self,
        direction: DMIMetadataDirection | str,
        scope_id: int,
        microbatch_id: int,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def end_iteration(self) -> None:
        raise NotImplementedError


class LocalMetadataPropagator(DMIMetadataPropagator):
    """No-distributed metadata propagator for local source/hook ownership."""

    @property
    def is_metadata_source_rank(self) -> bool:
        return True

    def begin_iteration(self, active_num_microbatches: int) -> None:
        self.context.begin_iteration(active_num_microbatches)

    def ingest_microbatch(
        self,
        microbatch_id: int,
        fields: Mapping[str, torch.Tensor | Sequence[int] | int],
        cpu_fields: Mapping[str, torch.Tensor | Sequence[int] | int] | None = None,
    ) -> None:
        self.context.ingest_microbatch(microbatch_id, fields, cpu_fields=cpu_fields)

    def wait_microbatch(self, microbatch_id: int) -> None:
        self.context._check_microbatch_id(microbatch_id)

    def enter_scope(
        self,
        direction: DMIMetadataDirection | str,
        scope_id: int,
        microbatch_id: int,
    ) -> None:
        self.wait_microbatch(microbatch_id)
        self.context.enter_scope(direction, scope_id, microbatch_id)

    def end_iteration(self) -> None:
        self.context.end_iteration()


class PerDPCPUMetadataPropagator(DMIMetadataPropagator):
    """Per-DP CPU metadata propagation for Megatron training hooks.

    Metadata is CPU-authoritative.  The canonical source is PP0/TP0 in one
    model-parallel island.  PP propagation uses async CPU broadcast over a
    DMI-owned Gloo group containing TP0 ranks across PP stages.  TP propagation
    uses sync CPU broadcast over a DMI-owned Gloo group inside each PP stage.
    """

    def __init__(
        self,
        context: DMIMetadataContext,
        *,
        rank: int,
        pp_source_rank: int,
        tp_source_rank: int,
        pp_cpu_ranks: Sequence[int],
        tp_cpu_ranks: Sequence[int],
        pp_cpu_group=None,
        tp_cpu_group=None,
        dist_module=None,
    ) -> None:
        super().__init__(context)
        self.rank = int(rank)
        self.pp_source_rank = int(pp_source_rank)
        self.tp_source_rank = int(tp_source_rank)
        self.pp_cpu_ranks = tuple(int(rank) for rank in pp_cpu_ranks)
        self.tp_cpu_ranks = tuple(int(rank) for rank in tp_cpu_ranks)
        self.pp_cpu_group = pp_cpu_group
        self.tp_cpu_group = tp_cpu_group
        self.dist = dist_module if dist_module is not None else torch.distributed
        self._pp_handles: dict[tuple[int, torch.dtype], object] = {}
        self._pp_send_handles: list[object] = []
        self._pp_synced_microbatches: set[int] = set()
        self._gpu_synced_microbatches: set[int] = set()
        self._tp_synced_microbatches: set[int] = set()

    @property
    def is_pp_source_rank(self) -> bool:
        return self.rank == self.pp_source_rank

    @property
    def is_metadata_source_rank(self) -> bool:
        return self.is_pp_source_rank

    @property
    def is_pp_member_rank(self) -> bool:
        return self.rank in self.pp_cpu_ranks

    @property
    def is_tp_member_rank(self) -> bool:
        return self.rank in self.tp_cpu_ranks

    @property
    def is_tp_source_rank(self) -> bool:
        return self.rank == self.tp_source_rank

    def begin_iteration(self, active_num_microbatches: int) -> None:
        self._wait_all(self._pp_send_handles)
        self._wait_all(self._pp_handles.values())
        self._pp_send_handles.clear()
        self._pp_handles.clear()
        self._pp_synced_microbatches.clear()
        self._gpu_synced_microbatches.clear()
        self._tp_synced_microbatches.clear()
        self.context.begin_iteration(active_num_microbatches)

        if not self.is_pp_member_rank or self.is_pp_source_rank:
            return
        if self.pp_cpu_group is None:
            raise RuntimeError("DMI PP CPU metadata propagation requires a PP CPU group")
        for microbatch_id in range(self.context.active_num_microbatches):
            for dtype, packet in self.context.active_cpu_packets(microbatch_id).items():
                handle = self.dist.broadcast(
                    packet,
                    src=self.pp_source_rank,
                    group=self.pp_cpu_group,
                    async_op=True,
                )
                self._pp_handles[(microbatch_id, dtype)] = handle

    def ingest_microbatch(
        self,
        microbatch_id: int,
        fields: Mapping[str, torch.Tensor | Sequence[int] | int],
        cpu_fields: Mapping[str, torch.Tensor | Sequence[int] | int] | None = None,
    ) -> None:
        if self.is_pp_source_rank:
            self.context.ingest_microbatch(microbatch_id, fields, cpu_fields=cpu_fields)
            if len(self.pp_cpu_ranks) > 1:
                if self.pp_cpu_group is None:
                    raise RuntimeError("DMI PP CPU metadata propagation requires a PP CPU group")
                for packet in self.context.active_cpu_packets(microbatch_id).values():
                    handle = self.dist.broadcast(
                        packet,
                        src=self.pp_source_rank,
                        group=self.pp_cpu_group,
                        async_op=True,
                    )
                    self._pp_send_handles.append(handle)
            return

        self.context._check_microbatch_id(microbatch_id)

    def wait_microbatch(self, microbatch_id: int) -> None:
        self.context._check_microbatch_id(microbatch_id)
        if not self.is_tp_member_rank:
            return

        self._wait_pp_microbatch(microbatch_id)
        self._sync_tp_microbatch(microbatch_id)
        if microbatch_id not in self._gpu_synced_microbatches:
            # Receivers may only snapshot after both CPU broadcasts completed.
            # The source already prepared its snapshot during ingestion.
            if not self.is_metadata_source_rank:
                self.context._prepare_cpu_packing(microbatch_id)
                self.context._upload_prepared_counts(microbatch_id)
            for name in self.context.active_field_names:
                if name == "valid_count" or not self.context.field_specs[name].gpu_visible:
                    continue
                self.context.sync_source_gpu_from_cpu(name, microbatch_id)
            self._gpu_synced_microbatches.add(microbatch_id)

    def enter_scope(
        self,
        direction: DMIMetadataDirection | str,
        scope_id: int,
        microbatch_id: int,
    ) -> None:
        self.wait_microbatch(microbatch_id)
        self.context.enter_scope(direction, scope_id, microbatch_id)

    def end_iteration(self) -> None:
        self._wait_all(self._pp_handles.values())
        self._wait_all(self._pp_send_handles)
        self._pp_handles.clear()
        self._pp_send_handles.clear()
        self._pp_synced_microbatches.clear()
        self._gpu_synced_microbatches.clear()
        self._tp_synced_microbatches.clear()
        self.context.end_iteration()

    def _wait_pp_microbatch(self, microbatch_id: int) -> None:
        if microbatch_id in self._pp_synced_microbatches:
            return
        if self.is_pp_member_rank and not self.is_pp_source_rank:
            for dtype in self.context.active_cpu_packets(microbatch_id):
                key = (microbatch_id, dtype)
                handle = self._pp_handles.pop(key, None)
                if handle is None:
                    raise RuntimeError(
                        "DMI PP CPU metadata broadcast was not posted for "
                        f"microbatch {microbatch_id}, packet {dtype}"
                    )
                handle.wait()
        self._pp_synced_microbatches.add(microbatch_id)

    def _sync_tp_microbatch(self, microbatch_id: int) -> None:
        if microbatch_id in self._tp_synced_microbatches:
            return
        if len(self.tp_cpu_ranks) > 1:
            if self.tp_cpu_group is None:
                raise RuntimeError("DMI TP CPU metadata propagation requires a TP CPU group")
            for packet in self.context.active_cpu_packets(microbatch_id).values():
                self.dist.broadcast(
                    packet,
                    src=self.tp_source_rank,
                    group=self.tp_cpu_group,
                )
        self._tp_synced_microbatches.add(microbatch_id)

    @staticmethod
    def _wait_all(handles) -> None:
        for handle in list(handles):
            handle.wait()


TorchDistributedMetadataPropagator = PerDPCPUMetadataPropagator


__all__ = [
    "DMIMetadataContext",
    "DMIMetadataDirection",
    "DMIMetadataFieldSpec",
    "DMIMetadataPropagator",
    "LocalMetadataPropagator",
    "PerDPCPUMetadataPropagator",
    "TorchDistributedMetadataPropagator",
    "dataset_id_field_spec",
    "valid_count_field_spec",
    "segment_metadata_field_spec",
]
