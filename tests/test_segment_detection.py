from unittest.mock import Mock

import numpy as np
import pytest

from aware.service import detect_watermark


@pytest.mark.parametrize("length, windows", [
    (0, 0), (15999, 0), (16000, 1), (16127, 1), (16128, 1), (16129, 1), (16800, 2),
])
def test_segment_windows(length, windows):
    detector = Mock(mode_name="segments", pattern_mode="bits2bipolar", threshold=0, output_length=2)
    detector.detect.return_value = np.array([0.2, -0.2])
    audio = np.arange(length, dtype=np.float32)

    bits, confidence = detect_watermark(audio, 16000, detector)

    assert detector.detect.call_count == windows
    if not windows:
        assert bits.size == 0 and confidence == 0.0
        return

    np.testing.assert_array_equal(bits, [1, 0])
    assert confidence >= 0.5
    expected = np.pad(audio, (0, max(0, 16128 - length)))
    for i, call in enumerate(detector.detect.call_args_list):
        start = i * 672
        np.testing.assert_array_equal(call.args[0], expected[start:start + 16128])
