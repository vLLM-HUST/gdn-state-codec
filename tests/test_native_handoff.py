# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the handoff between the codec and native recurrent op."""

import importlib
import logging
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm.config", SimpleNamespace(VllmConfig=object))
    monkeypatch.setitem(
        sys.modules, "vllm.logger", SimpleNamespace(init_logger=logging.getLogger)
    )
    mod = importlib.import_module("gdn_state_codec.runtime")
    monkeypatch.setattr(
        mod, "_GdnStateCodecLibraries", lambda _: SimpleNamespace(close=lambda: None)
    )
    return mod.GdnStateCodecRuntime(
        SimpleNamespace(
            mode="replace",
            library_dir=None,
            initializer="quant_only",
            boundary_power_iterations=1,
        ),
        "test",
    )


def make_slot(runtime):
    return runtime._allocate_slot(
        torch.full((2, 128, 128), 127, dtype=torch.int8),
        torch.ones(2, 128),
        torch.ones(2, 128),
        torch.zeros(2, 128, 4),
        torch.zeros(2, 128, 4),
    )


@pytest.mark.parametrize("steps", [3, 16])
def test_native_handoff_then_resume(runtime, steps, monkeypatch):
    state = torch.zeros(3, 2, 128, 128)
    slot = runtime._slots[1] = make_slot(runtime)
    slot.steps = steps
    slot.record_decay.fill_(float("nan"))
    expected = torch.ones_like(state[1])
    for i in range(steps):
        slot.record_decay[:, i] = torch.tensor([0.5, 0.75])
        slot.record_keys[:, i, 7] = i + 1
        slot.record_corrections[:, i, 11] = 2
        for head, decay in enumerate((0.5, 0.75)):
            expected[head] *= decay
            expected[head, 11, 7] += 2 * (i + 1)

    runtime.fall_back_to_native("multi-request decode batch", state)
    torch.testing.assert_close(state[1], expected)
    assert not state[[0, 2]].any()
    assert not runtime._slots
    assert runtime.native_fallbacks == 1

    state[1].add_(3)  # Native decode advances before replace resumes.
    fresh = make_slot(runtime)

    def encode(dense):
        torch.testing.assert_close(dense, expected + 3)
        return fresh

    monkeypatch.setattr(runtime, "_encode_quant_only_provider", encode)
    assert runtime._slot(state, 1) is fresh
    assert fresh.steps == 0


def test_shadow_keeps_native_state(runtime):
    runtime.experiment.mode = "shadow"
    state = torch.zeros(1, 2, 128, 128)
    runtime._slots[0] = make_slot(runtime)
    runtime._slots[0].steps = 1
    runtime.fall_back_to_native("mixed prefill/decode batch", state)
    assert not state.any()
    assert not runtime._slots


def test_invalid_slot_stops_before_discard(runtime):
    runtime._slots[1] = make_slot(runtime)
    with pytest.raises(RuntimeError, match="out of range"):
        runtime.flush_to_native(torch.zeros(1, 2, 128, 128))
    assert 1 in runtime._slots
