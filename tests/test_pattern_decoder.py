import importlib.util
import types
from pathlib import Path

import numpy as np
import pytest

DECODER = Path(__file__).parents[1] / "src" / "aware" / "utils" / "watermark" / "decoder.py"


@pytest.fixture
def PatternDecoder(monkeypatch):
    # Load decoder.py by path with a stubbed base class so the test needs no torch.
    stub = types.ModuleType("aware.interfaces.watermark")
    stub.BasePatternProcessor = object
    monkeypatch.setitem(__import__("sys").modules, "aware.interfaces.watermark", stub)
    spec = importlib.util.spec_from_file_location("_pattern_decoder_under_test", DECODER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PatternDecoder


def test_invalid_encoder_mode_raises_value_error(PatternDecoder):
    decoder = PatternDecoder(encoder_mode="nope")
    with pytest.raises(ValueError, match="Invalid mode: nope"):
        decoder(np.array([0.9, 0.1]))


def test_bits_mode_returns_binary_array(PatternDecoder):
    decoder = PatternDecoder(threshold=0.5, encoder_mode="bits")
    out = decoder(np.array([0.9, 0.1, 0.6, 0.4]))
    np.testing.assert_array_equal(out, np.array([1, 0, 1, 0]))
