# SPDX-License-Identifier: Apache-2.0
"""Exercise real fallback bookkeeping without importing the NPU stack."""

import importlib.util
import logging
import sys
from types import SimpleNamespace

import pytest

from gdn_state_codec.config import GdnStateCodecExperiment


@pytest.fixture
def make_runtime(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm.config", SimpleNamespace(VllmConfig=object))
    monkeypatch.setitem(
        sys.modules, "vllm.logger", SimpleNamespace(init_logger=logging.getLogger)
    )
    spec = importlib.util.find_spec("gdn_state_codec.runtime")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_GdnStateCodecLibraries", lambda path: None)

    def make(mode):
        experiment = GdnStateCodecExperiment(tmp_path, mode, "quant_only", 0, "vector")
        return module.GdnStateCodecRuntime(experiment, "layer.0")

    return make


@pytest.mark.parametrize(
    "prefills, decodes, speculative, count, reason",
    [
        (1, 1, False, 2, "mixed prefill/decode batch"),
        (0, 2, False, 2, "multi-request decode batch"),
        (0, 1, False, 2, "multi-request decode batch"),
        (0, 1, True, 1, "speculative decode"),
    ],
)
def test_replace_rejects_stale_native_state(
    make_runtime, prefills, decodes, speculative, count, reason
):
    runtime = make_runtime("replace")
    # A refitted boundary can have zero window steps and still be newer
    # than the provider. Preserve both slots even on a repeated attempt.
    slots = {2: SimpleNamespace(steps=3), 5: SimpleNamespace(steps=0)}
    runtime._slots.update(slots)
    actual = runtime.decode_fallback_reason(
        num_prefills=prefills,
        num_decodes=decodes,
        speculative=speculative,
        cache_index_count=count,
    )
    assert actual == reason
    for _ in range(2):
        with pytest.raises(RuntimeError, match=reason):
            runtime.fall_back_to_native(actual)
        assert runtime._slots == slots
        assert runtime.native_fallbacks == 0
        assert runtime.native_fallback_reasons == {}


def test_replace_allows_fallback_only_after_all_slots_are_invalidated(make_runtime):
    runtime = make_runtime("replace")
    reason = "multi-request decode batch"
    runtime.fall_back_to_native(reason)
    runtime._slots.update({2: object(), 5: object()})
    runtime.invalidate((2,))
    with pytest.raises(RuntimeError, match=reason):
        runtime.fall_back_to_native(reason)
    runtime.invalidate((5,))
    runtime.fall_back_to_native(reason)
    assert runtime.native_fallbacks == 2
    assert runtime.native_fallback_reasons == {reason: 2}


def test_shadow_discards_slots_and_counts_native_fallbacks(make_runtime):
    runtime = make_runtime("shadow")
    for _ in range(2):
        runtime._slots[2] = object()
        runtime.fall_back_to_native("mixed prefill/decode batch")
        assert runtime._slots == {}
    assert runtime.native_fallbacks == 2
    assert runtime.native_fallback_reasons == {"mixed prefill/decode batch": 2}


def test_prefill_only_rejects_reads_of_live_replace_slots(make_runtime):
    runtime = make_runtime("replace")
    slot = object()
    runtime._slots[5] = slot
    flags = SimpleNamespace(
        flatten=lambda: SimpleNamespace(tolist=lambda: [False, True])
    )
    with pytest.raises(RuntimeError, match="resume prefill from slot 5"):
        runtime.check_prefill((2, 5), flags)
    with pytest.raises(RuntimeError, match="metadata length"):
        runtime.check_prefill((5,), flags)
    runtime.check_prefill((5, 2), flags)
    assert runtime._slots == {5: slot}
    runtime.invalidate((5, 2))
    runtime.check_prefill((2, 5), flags)

    shadow = make_runtime("shadow")
    shadow._slots[5] = slot
    shadow.check_prefill((2, 5), flags)
