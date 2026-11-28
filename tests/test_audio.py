import numpy as np

from phoneticid.audio import ACOUSTIC_DIM, estimate_f0, load_audio, mfcc, segment_acoustic_features


def _tone(f, sr=16000, dur=0.5):
    t = np.arange(int(sr * dur)) / sr
    return (0.5 * np.sin(2 * np.pi * f * t)).astype(np.float32)


def test_f0_estimate():
    y = _tone(150.0)
    f0, strength = estimate_f0(y[:640], 16000)
    assert abs(f0 - 150.0) < 6 and strength > 0.5


def test_mfcc_shape_and_short_input():
    assert mfcc(_tone(200), 16000).shape[1] == 13
    assert mfcc(np.zeros(50, dtype=np.float32), 16000).shape[1] == 13


def test_segment_features_dim():
    v = segment_acoustic_features(_tone(120), 16000, 0.1, 0.3)
    assert v.shape == (ACOUSTIC_DIM,) and np.isfinite(v).all()
    z = segment_acoustic_features(_tone(120), 16000, 0.499, 0.4995)  # tiny segment must not crash
    assert z.shape == (ACOUSTIC_DIM,)


def test_load_audio_resamples(tmp_path):
    import soundfile as sf

    sf.write(tmp_path / "a.wav", _tone(200, sr=8000), 8000)
    y, sr = load_audio(tmp_path / "a.wav", 16000)
    assert sr == 16000 and abs(len(y) - 8000) < 5
