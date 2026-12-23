"""Expected record counts and invocation ids cover only descriptors that were
scheduled.

Rows encoded for a descriptor that is then refused (a hook-time check, a
template the native side rejects, an oversized replay) are taken back, so
``take_expected_count`` matches the rows the sink receives, and a retry of
the same output gets the invocation id the refused attempt had.
"""
import json

import pytest
import torch
from dmi.api.v1 import MonitoringEngine, RingConfig, StepReservation
from dmi.hooks import point as hook_point
from dmi.hooks.producer_plan import ProducerPlanBuilder, ProducerPlanEntry
from dmi.hooks.record import HookOutput, HookPointV1, HookSpecV1, TransportSpec
from dmi_megatron_integration.adapter import MegatronAdaptor, MegatronHookBinding, MegatronTrainingContext
from dmi_megatron_integration.hooks.specs import DimSpec, HookPhase, MegatronHookSpec, MegatronOutputSpec
from dmi_megatron_integration.records.format import MegatronRecordFormat
from dmi_megatron_integration.records.metadata import MegatronRecordMetadata
from tests.test_megatron_adapter import _make_hook

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _testing_sink(fmt, root):
    from dmi.transport import native
    return native._load_extension()._TestingRecordSink(fmt.schema, str(root), 0)


def _sink_rows(root, act_name=None):
    path = root / "rank_00000" / "events.jsonl"
    if not path.exists():
        return []
    return [row for line in path.read_text().splitlines()
            for event in (json.loads(line),) if event["type"] == "record"
            for row in event["rows"] if act_name is None or row.get("act_name") == act_name]


def _engine(name, ring_bytes):
    cfg = RingConfig()
    cfg.task_ring_entries = 64
    cfg.payload_ring_bytes = cfg.pinned_staging_bytes = ring_bytes
    return MonitoringEngine(model_id=name, ring_config=cfg)


def _metadata():
    return MegatronRecordMetadata("m", "probe", "fwd", "train", 1, 0, 0, 0, 0, 0, attempt_id=0)


class _EagerHookRuntime:
    """Emits each output through ``RecordRuntime.emit_output``; ``spec`` or
    ``output_id`` override the hook's own for the next call."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.spec = None
        self.output_id = None

    def should_emit(self, hook):
        return True

    def prepare_output(self, *, hook, output_index, output_id, output_spec, output):
        entry = ProducerPlanEntry.from_output(
            output_id=self.output_id if self.output_id is not None else output_id,
            output_spec=self.spec or output_spec, output=output)
        self.spec = self.output_id = None
        return self.runtime.emit_output(entry, _metadata(), output)


@pytest.fixture(params=[False, True], ids=["native", "debug"])
def monitoring_debug(request, monkeypatch):
    monkeypatch.setattr(hook_point, "_MONITORING_DEBUG", request.param)
    return request.param


@pytest.mark.parametrize("refusal", ["slice_exceeds_reservation", "unbound_output_id"])
def test_refused_hook_output_is_not_counted(tmp_path, monitoring_debug, refusal):
    fmt = MegatronRecordFormat("count_undo")
    sink = _testing_sink(fmt, tmp_path)
    engine = _engine("count_undo", 64 * 1024)
    try:
        runtime = engine.create_record_runtime(fmt, record_sink=sink)
        fmt.count_records = True
        hook_runtime = _EagerHookRuntime(runtime)
        hook = HookPointV1(HookSpecV1("h", (TransportSpec("x"),)))
        runtime.bind_hook(hook, hook_runtime=hook_runtime)
        x = torch.arange(4, dtype=torch.float32).view(1, 4).cuda()
        if refusal == "slice_exceeds_reservation":
            hook_runtime.spec = TransportSpec("x", output_shape=(1, 8))
        else:
            hook_runtime.output_id = 7
        with pytest.raises(ValueError):
            hook(HookOutput(x))
        assert fmt._expected_records == {}
        hook(HookOutput(x))
        engine.flush_and_wait(30.0)
        sink.flush_and_wait(30.0)
        expected = fmt.take_expected_count("train", 1, 0)
    finally:
        engine.close()
        sink.close()
    assert expected == len(_sink_rows(tmp_path)) == 1


def test_oversized_replay_is_not_counted(tmp_path, monitoring_debug):
    fmt = MegatronRecordFormat("count_undo")
    sink = _testing_sink(fmt, tmp_path)
    engine = _engine("count_undo", 4096)
    try:
        runtime = engine.create_record_runtime(fmt, record_sink=sink)
        fmt.count_records = True
        hook = HookPointV1(HookSpecV1("h", (TransportSpec("x"),)))
        runtime.bind_hook(hook, hook_runtime=_EagerHookRuntime(runtime))
        # A (1, 4096) float32 output (16 KiB) cannot fit the 4 KiB ring.
        x = torch.zeros(1, 4096, dtype=torch.float32).cuda()
        builder = ProducerPlanBuilder()
        builder.record_output(output_id=hook._output_ids[0], output_spec=TransportSpec("x"),
                              output=HookOutput(x))
        assert runtime.prepare_replay(builder.build(), (_metadata(),)) is StepReservation.OVERSIZED
        assert fmt._expected_records == {}
        # The eager fallback publishes its descriptor and writes CPU-direct.
        hook(HookOutput(x))
        engine.flush_and_wait(30.0)
        sink.flush_and_wait(30.0)
        expected = fmt.take_expected_count("train", 1, 0)
    finally:
        engine.close()
        sink.close()
    assert expected == len(_sink_rows(tmp_path)) == 1


def test_scheduled_descriptor_stays_counted_when_its_write_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(hook_point, "_MONITORING_DEBUG", False)
    fmt = MegatronRecordFormat("count_undo")
    sink = _testing_sink(fmt, tmp_path)
    engine = _engine("count_undo", 4096)
    try:
        runtime = engine.create_record_runtime(fmt, record_sink=sink)
        fmt.count_records = True
        hook = HookPointV1(HookSpecV1("h", (TransportSpec("x"),)))
        runtime.bind_hook(hook, hook_runtime=_EagerHookRuntime(runtime))

        def failed_write(output, entry):
            raise RuntimeError("CPU-direct write failed")

        monkeypatch.setattr(runtime._transport, "submit_record_cpu_direct", failed_write)
        with pytest.raises(RuntimeError, match="CPU-direct write failed"):
            hook(HookOutput(torch.zeros(1, 4096, dtype=torch.float32).cuda()))
        assert fmt.take_expected_count("train", 1, 0) == 1
    finally:
        engine.close()
        sink.close()


class _Templates:
    """Native template launcher that can refuse new templates or report an
    oversized template submit."""

    def __init__(self, launcher):
        self.launcher = launcher
        self.refuse = False
        self.oversized = False

    def add_template(self, *args):
        if self.refuse:
            raise ValueError("template refused")
        return self.launcher.add_template(*args)

    def submit(self, *args):
        if self.oversized:
            return int(StepReservation.OVERSIZED)
        return self.launcher.submit(*args)

    def __getattr__(self, name):
        return getattr(self.launcher, name)


def _refuse_submit(*args, **kwargs):
    raise ValueError("record submit refused")


class _Adaptor:
    """One cached-path Megatron adaptor over a (2, 4) float32 hook output."""

    def __init__(self, tmp_path):
        self.root = tmp_path
        self.fmt = MegatronRecordFormat("count_undo")
        self.sink = _testing_sink(self.fmt, tmp_path)
        self.engine = _engine("count_undo", 1 << 20)
        self.runtime = self.engine.create_record_runtime(self.fmt, record_sink=self.sink)
        self.hook = _make_hook(MegatronHookSpec(name="probe", layer_no=3, outputs=(MegatronOutputSpec(
            name="probe", input_shape=(DimSpec.BATCH, 4), dtype=torch.float32),)),
            suppress_recompute=False)
        self.adaptor = MegatronAdaptor(self.engine, self.runtime, "count_undo", dims={DimSpec.BATCH: 2})
        self.adaptor.attach_hooks(model_hooks=(MegatronHookBinding(hook=self.hook),), iteration_hooks=(),
                                  activation_recompute_enabled=True)
        self.templates = _Templates(self.adaptor._replay_template_launcher())
        self.adaptor._replay_launcher = self.templates
        self.local = torch.zeros(2, 4, device="cuda")
        self.adaptor.begin_attempt(phase="train", global_batch_id=1, attempt_id=0)
        self.fmt.count_records = True

    def event(self, microbatch, dataset_ids=()):
        self.adaptor.clear_current_event()
        self.adaptor.set_current_event(MegatronTrainingContext(
            global_batch_id=1, microbatch_id=microbatch, valid_counts=(1, 1),
            dataset_ids=dataset_ids))

    def capture(self, calls=1):
        # calls=2 runs the hook twice in one graph: two entries of one key with
        # invocation ids 0 and 1, so every replay takes the template-miss path.
        self.event(0)
        self.adaptor.begin_capture_plan(warmup_enabled=True, capture_direction=HookPhase.FWD)
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(calls):
                self.hook(self.local)
        torch.cuda.current_stream().wait_stream(stream)
        return graph, self.adaptor.finish_capture_plan()

    def replay(self, graph, plan):
        result = self.adaptor.prepare_replay(plan, plan_direction=HookPhase.FWD)
        if result is StepReservation.RESERVED:
            graph.replay()
        return result

    def finish(self):
        self.adaptor.clear_current_event()
        self.adaptor.end_attempt(attempt_id=0)
        expected = self.fmt.take_expected_count("train", 1, 0)
        torch.cuda.synchronize()
        self.engine.flush_and_wait()
        self.engine.close()
        return expected, len(_sink_rows(self.root, "probe"))


@pytest.fixture
def adaptor(tmp_path, monkeypatch):
    monkeypatch.setattr(hook_point, "_MONITORING_DEBUG", False)
    state = _Adaptor(tmp_path)
    yield state
    state.engine.close()


@pytest.mark.parametrize("refused", ["add_template", "combined_submit"])
def test_refused_eager_miss_restores_the_count(adaptor, monkeypatch, refused):
    adaptor.event(0)
    if refused == "add_template":
        adaptor.templates.refuse = True
    else:
        monkeypatch.setattr(adaptor.runtime, "_combined_submit", _refuse_submit)
    with pytest.raises(ValueError, match="refused"):
        adaptor.hook(adaptor.local)
    assert adaptor.fmt._expected_records == {}

    monkeypatch.undo()
    monkeypatch.setattr(hook_point, "_MONITORING_DEBUG", False)
    adaptor.templates.refuse = False
    for microbatch in (1, 2):
        adaptor.event(microbatch)
        adaptor.hook(adaptor.local)
    assert adaptor.finish() == (4, 4)


@pytest.mark.parametrize("refused", ["add_template", "combined_submit", "oversized"])
def test_refused_replay_miss_restores_the_count(adaptor, monkeypatch, refused):
    graph, plan = adaptor.capture()
    before = dict(adaptor.fmt._expected_records)

    adaptor.event(1)
    if refused == "add_template":
        adaptor.templates.refuse = True
    elif refused == "combined_submit":
        monkeypatch.setattr(adaptor.runtime, "_combined_submit", _refuse_submit)
    else:
        monkeypatch.setattr(adaptor.runtime, "_combined_submit",
                            lambda *args, **kwargs: int(StepReservation.OVERSIZED))
    if refused == "oversized":
        assert adaptor.replay(graph, plan) is StepReservation.OVERSIZED
    else:
        with pytest.raises(ValueError, match="refused"):
            adaptor.replay(graph, plan)
    assert adaptor.fmt._expected_records == before

    monkeypatch.undo()
    monkeypatch.setattr(hook_point, "_MONITORING_DEBUG", False)
    adaptor.templates.refuse = False
    adaptor.event(2)
    assert adaptor.replay(graph, plan) is StepReservation.RESERVED
    expected, written = adaptor.finish()
    assert expected == written == 2


def test_oversized_replay_hit_is_not_counted(adaptor):
    graph, plan = adaptor.capture()
    adaptor.event(1)
    assert adaptor.replay(graph, plan) is StepReservation.RESERVED
    before = dict(adaptor.fmt._expected_records)
    assert before == {("train", 1, 0): 2}

    adaptor.templates.oversized = True
    adaptor.event(2)
    assert adaptor.replay(graph, plan) is StepReservation.OVERSIZED
    assert adaptor.fmt._expected_records == before

    adaptor.templates.oversized = False
    adaptor.event(3)
    assert adaptor.replay(graph, plan) is StepReservation.RESERVED
    assert adaptor.finish() == (4, 4)


def _invocations(root):
    return sorted({(row["microbatch_id"], row["invocation_id"])
                   for row in _sink_rows(root, "probe")})


@pytest.mark.parametrize("path", ["eager", "replay"])
@pytest.mark.parametrize("failure", ["encoding", "submit"])
def test_retry_of_a_refused_output_keeps_invocation_zero(adaptor, monkeypatch, path, failure):
    graph, plan = adaptor.capture() if path == "replay" else (None, None)

    def emit():
        if graph is None:
            adaptor.hook(adaptor.local)
        else:
            assert adaptor.replay(graph, plan) is StepReservation.RESERVED

    if failure == "encoding":
        adaptor.event(1, dataset_ids=(0, 1 << 31))
    else:
        adaptor.event(1, dataset_ids=(0, 1))
        monkeypatch.setattr(adaptor.runtime, "_combined_submit", _refuse_submit)
    with pytest.raises(ValueError):
        emit()
    monkeypatch.undo()
    monkeypatch.setattr(hook_point, "_MONITORING_DEBUG", False)
    adaptor.event(1, dataset_ids=(0, 1))  # The same microbatch in the same attempt.
    emit()
    assert adaptor.finish() == (2, 2)
    assert _invocations(adaptor.root) == [(1, 0)]


def test_retry_of_an_oversized_replay_hit_keeps_invocation_zero(adaptor):
    graph, plan = adaptor.capture()
    adaptor.event(1)
    assert adaptor.replay(graph, plan) is StepReservation.RESERVED
    adaptor.templates.oversized = True
    adaptor.event(2)
    assert adaptor.replay(graph, plan) is StepReservation.OVERSIZED
    adaptor.templates.oversized = False
    adaptor.event(2)  # The same microbatch in the same attempt.
    assert adaptor.replay(graph, plan) is StepReservation.RESERVED
    assert adaptor.finish() == (4, 4)
    assert _invocations(adaptor.root) == [(1, 0), (2, 0)]


@pytest.mark.parametrize("debug", [False, True], ids=["native", "debug"])
def test_retry_of_a_refused_two_entry_replay_keeps_invocation_ids(adaptor, monkeypatch, debug):
    graph, plan = adaptor.capture(calls=2)
    monkeypatch.setattr(hook_point, "_MONITORING_DEBUG", debug)
    adaptor.event(1, dataset_ids=(0, 1 << 31))  # The second entry's encoding fails.
    with pytest.raises(ValueError):
        adaptor.replay(graph, plan)
    adaptor.event(1, dataset_ids=(0, 1))  # The same microbatch in the same attempt.
    assert adaptor.replay(graph, plan) is StepReservation.RESERVED
    assert adaptor.finish() == (4, 4)
    assert _invocations(adaptor.root) == [(1, 0), (1, 1)]


def test_retry_of_an_oversized_two_entry_replay_miss_keeps_invocation_ids(adaptor, monkeypatch):
    graph, plan = adaptor.capture(calls=2)
    adaptor.event(1)
    monkeypatch.setattr(adaptor.runtime, "_combined_submit",
                        lambda *args, **kwargs: int(StepReservation.OVERSIZED))
    assert adaptor.replay(graph, plan) is StepReservation.OVERSIZED
    monkeypatch.undo()
    monkeypatch.setattr(hook_point, "_MONITORING_DEBUG", False)
    adaptor.event(1)
    assert adaptor.replay(graph, plan) is StepReservation.RESERVED
    assert adaptor.finish() == (4, 4)
    assert _invocations(adaptor.root) == [(1, 0), (1, 1)]


@pytest.mark.parametrize("path", ["eager", "replay"])
def test_retry_after_capture_was_disabled_keeps_invocation_zero(adaptor, path):
    graph, plan = adaptor.capture() if path == "replay" else (None, None)

    def emit():
        if graph is None:
            adaptor.hook(adaptor.local)
            return None
        return adaptor.replay(graph, plan)

    adaptor.event(1)
    adaptor.engine.set_capture_enabled(False)
    result = emit()
    assert graph is None or result is StepReservation.SKIPPED
    adaptor.engine.set_capture_enabled(True)
    adaptor.event(1)  # The same microbatch in the same attempt.
    emit()
    assert adaptor.finish() == (2, 2)
    assert _invocations(adaptor.root) == [(1, 0)]

