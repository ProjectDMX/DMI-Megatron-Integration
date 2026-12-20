"""Replay templates use the core's RecordTemplates and one shared size limit."""
from pathlib import Path
from types import SimpleNamespace

import pytest

import dmi_megatron_integration.adapter as adapter_module
from dmi_megatron_integration.adapter import MegatronAdaptor


class FakeTemplates:
    def __init__(self, engine):
        self.engine = engine
        self.cleared = 0

    def clear_templates(self):
        self.cleared += 1


def _adaptor(engine):
    adaptor = object.__new__(MegatronAdaptor)
    adaptor.record_runtime = SimpleNamespace(_transport=SimpleNamespace(_ring_engine=engine))
    adaptor._replay_launcher = adapter_module._MISSING
    adaptor._replay_templates = {}
    adaptor._emit_templates = {}
    return adaptor


def test_replay_templates_use_record_templates(monkeypatch):
    monkeypatch.setattr(adapter_module, "_native_extension",
                        lambda: SimpleNamespace(RecordTemplates=FakeTemplates))
    engine = object()
    launcher = _adaptor(engine)._replay_template_launcher()
    assert isinstance(launcher, FakeTemplates) and launcher.engine is engine


def test_missing_record_templates_with_a_ring_engine_raises(monkeypatch):
    monkeypatch.setattr(adapter_module, "_native_extension", lambda: SimpleNamespace())
    with pytest.raises(RuntimeError, match="RecordTemplates"):
        _adaptor(object())._replay_template_launcher()


def test_without_a_ring_engine_the_template_cache_stays_off(monkeypatch):
    monkeypatch.setattr(adapter_module, "_native_extension", lambda: SimpleNamespace())
    assert _adaptor(None)._replay_template_launcher() is None


@pytest.mark.parametrize("full", ["_replay_templates", "_emit_templates"])
def test_template_limit_clears_both_dicts_and_native_templates(full):
    adaptor = _adaptor(object())
    launcher = adaptor._replay_launcher = FakeTemplates(None)
    adaptor._replay_templates = {("replay", 0): 0}
    adaptor._emit_templates = {("emit", 0): 1}
    getattr(adaptor, full).update({(full, i): i for i in range(4094)})
    adaptor._limit_templates()
    assert launcher.cleared == 0 and len(getattr(adaptor, full)) == 4095
    getattr(adaptor, full)[(full, "last")] = 0
    adaptor._limit_templates()
    assert adaptor._replay_templates == {} and adaptor._emit_templates == {}
    assert launcher.cleared == 1
    adaptor._remember_replay_template(("replay", 1), "kept")
    assert adaptor._replay_templates == {("replay", 1): "kept"}
    assert launcher.cleared == 1


def test_guard_no_removed_symbols_left_in_src():
    """Guard (passes on both trees once removed): no eager static batch or drop sink."""
    src = Path(adapter_module.__file__).resolve().parent
    text = "\n".join(p.read_text() for p in src.rglob("*.py"))
    for name in ("StaticLauncher", "static_batch", "eager_static", "_GraphedPreprocess",
                 "DropConfig", "DropRecordSink", "record_mode_v1", "_fast_hook_info"):
        assert name not in text, name
