"""Light-weight audio I/O and acoustic features (numpy/scipy only)."""
from __future__ import annotations

from math import gcd

import numpy as np
from scipy.fft import dct
from scipy.signal import resample_poly

ACOUSTIC_DIM = 28  # 13 mean MFCC + 13 std MFCC + log-f0 + voiced ratio


def load_audio(path, sr: int = 16000):
    import soundfile as sf

    y, orig = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if orig != sr:
        g = gcd(int(orig), int(sr))
        y = resample_poly(y, int(sr) // g, int(orig) // g).astype(np.float32)
    return y, sr


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank(sr: int, n_fft: int, n_mels: int = 40, fmin: float = 20.0, fmax: float | None = None):
    fmax = fmax or sr / 2
    mels = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz = _mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(1, n_mels + 1):
        l, c, r = bins[i - 1], bins[i], bins[i + 1]
        c = max(c, l + 1)
        r = max(r, c + 1)
        for k in range(l, min(c, fb.shape[1])):
            fb[i - 1, k] = (k - l) / (c - l)
        for k in range(c, min(r, fb.shape[1])):
            fb[i - 1, k] = (r - k) / (r - c)
    return fb


def frame_signal(y: np.ndarray, frame_len: int, hop: int) -> np.ndarray:
    if len(y) < frame_len:
        y = np.pad(y, (0, frame_len - len(y)), mode="reflect" if len(y) > 1 else "constant")
    n = 1 + (len(y) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n)[:, None]
    return y[idx]


def mfcc(y: np.ndarray, sr: int, n_mfcc: int = 13, n_fft: int = 512, win: float = 0.025,
         hop: float = 0.010, n_mels: int = 40) -> np.ndarray:
    y = np.append(y[:1], y[1:] - 0.97 * y[:-1]) if len(y) > 1 else y
    fl, hp = int(win * sr), int(hop * sr)
    frames = frame_signal(y, fl, hp) * np.hamming(fl)[None, :]
    spec = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2
    fb = mel_filterbank(sr, n_fft, n_mels)
    logmel = np.log(spec @ fb.T + 1e-10)
    return dct(logmel, type=2, axis=1, norm="ortho")[:, :n_mfcc]


def estimate_f0(frame: np.ndarray, sr: int, fmin: float = 60.0, fmax: float = 400.0):
    """Autocorrelation f0; returns (f0_hz or 0.0, peak strength)."""
    x = frame - frame.mean()
    if np.max(np.abs(x)) < 1e-4:
        return 0.0, 0.0
    n = len(x)
    ac = np.fft.irfft(np.abs(np.fft.rfft(x, n=2 * n)) ** 2)[:n]
    if ac[0] <= 0:
        return 0.0, 0.0
    ac = ac / ac[0]
    lo, hi = int(sr / fmax), min(int(sr / fmin), n - 1)
    if hi <= lo:
        return 0.0, 0.0
    k = lo + int(np.argmax(ac[lo:hi]))
    return (sr / k, float(ac[k])) if ac[k] > 0.3 else (0.0, float(ac[k]))


def segment_acoustic_features(y: np.ndarray, sr: int, start: float, end: float) -> np.ndarray:
    seg = y[int(start * sr): int(end * sr)]
    if len(seg) < 2:
        seg = np.zeros(int(0.03 * sr), dtype=np.float32)
    m = mfcc(seg, sr)
    mean = m.mean(axis=0)
    std = m.std(axis=0) if len(m) > 1 else np.zeros(m.shape[1])
    fl, hp = int(0.04 * sr), int(0.01 * sr)
    frames = frame_signal(seg, fl, hp)
    f0s = [estimate_f0(f, sr) for f in frames]
    voiced = [f for f, _ in f0s if f > 0]
    logf0 = float(np.log(np.median(voiced))) if voiced else 0.0
    return np.concatenate([mean, std, [logf0, len(voiced) / max(len(f0s), 1)]]).astype(np.float32)
