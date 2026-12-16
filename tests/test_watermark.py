import numpy as np
import pytest
import soundfile as sf

from aware.service import detect_watermark, embed_watermark
from aware.utils.models import load


@pytest.mark.parametrize("name", ["AWARE", "AWARE(20bps)"])
def test_watermark_roundtrip(name, tmp_path):
    sr = 16000
    # A modulated sawtooth covering one exact AWARE(20bps) window.
    t = np.arange(sr + 128) / sr
    saw = (t * (125 + 25 * t)) % 1 - 0.5
    audio = (saw * (0.6 - 0.4 * np.cos(2 * np.pi * 4 * t))).astype(np.float32)
    bits = np.random.default_rng(42).integers(0, 2, size=20, dtype=np.int32)

    embedder, detector = load(name=name)
    marked = embed_watermark(audio, sr, bits, embedder)
    wav = tmp_path / "marked.wav"
    sf.write(wav, marked, sr, subtype="PCM_16")
    decoded, rate = sf.read(wav, dtype="float32")
    recovered, confidence = detect_watermark(decoded, rate, detector)
    np.testing.assert_array_equal(recovered, bits)
    assert confidence >= 0.5


@pytest.mark.parametrize("samples", [16000, 16127])
def test_short_segment_returns_no_watermark(samples):
    _, detector = load(name="AWARE(20bps)")
    audio = np.zeros(samples, dtype=np.float32)
    bits, confidence = detect_watermark(audio, 16000, detector)
    assert bits.size == 0
    assert confidence == 0.0
