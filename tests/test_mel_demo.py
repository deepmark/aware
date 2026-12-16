import librosa
import numpy as np
import soundfile as sf

from aware.detection.modules import mel


def test_mel_demo_uses_wav_sample_rate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sr = 16000
    audio = np.random.default_rng(42).standard_normal((4096, 2)).astype(np.float32)
    sf.write("input.wav", audio, sr, subtype="FLOAT")

    actual = mel.test_mel_layer()
    expected = librosa.feature.melspectrogram(y=audio.T, sr=sr, power=1.0)
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-4, atol=1e-5)
