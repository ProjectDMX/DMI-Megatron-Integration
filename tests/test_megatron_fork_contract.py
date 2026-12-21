"""Contract between the pinned Megatron fork and this integration."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
FORK_MODULES = (
    "megatron.core.pipeline_parallel.schedules",
    "megatron.core.transformer.cuda_graphs",
    "megatron.training.training",
)


def _import_fork_modules(prelude: str) -> subprocess.CompletedProcess[str]:
    code = prelude + "\n" + "\n".join(f"import {name}" for name in FORK_MODULES) + "\nprint('ok')\n"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env,
        capture_output=True, text=True, timeout=600,
    )


@pytest.mark.parametrize("integration", ["installed", "absent"])
def test_fork_modules_import_with_and_without_integration(integration):
    prelude = "import dmi_megatron_integration.schedule_runtime"
    if integration == "absent":
        prelude = "import sys\nsys.modules['dmi_megatron_integration'] = None"
    result = _import_fork_modules(prelude)
    assert result.returncode == 0, result.stderr[-4000:]
    assert result.stdout.strip().endswith("ok")


def test_checkpoint_save_interrupts_d2h_tail_first(monkeypatch):
    import dmi_megatron_integration.schedule_runtime as schedule_runtime
    import megatron.training.training as training

    events = []

    class Stop(Exception):
        pass

    def stop_after_interrupt():
        events.append("get_args")
        raise Stop

    monkeypatch.setattr(
        schedule_runtime, "dmi_interrupt_d2h_tail", lambda: events.append("interrupt"),
    )
    monkeypatch.setattr(training, "get_args", stop_after_interrupt)
    with pytest.raises(Stop):
        training.save_checkpoint_and_time(0, None, None, None, 0, None)
    assert events == ["interrupt", "get_args"]
