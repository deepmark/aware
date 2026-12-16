from unittest.mock import Mock

import numpy as np
import pytest

from aware.service import embed_watermark
from aware.utils.audio import SilenceChecker


@pytest.mark.parametrize("mode", ["full_length", "segments"])
def test_restore_absolute_peak(mode, monkeypatch):
    monkeypatch.setattr(SilenceChecker, "__call__", lambda self, audio: False)
    model = Mock(mode_name=mode, pattern_mode="bits")
    model.detection_net.output_length = 1
    model.embed.side_effect = lambda x, sr, bits: x / np.max(np.abs(x))

    segment = 16000 + 128
    audio = np.zeros(2 * segment, dtype=np.float32)
    audio[:2] = [0.25, -0.75]
    audio[segment:segment + 2] = [0.5, -0.25]
    result = embed_watermark(audio, 16000, np.array([1]), model)
    np.testing.assert_allclose(result, audio)
