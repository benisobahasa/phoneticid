"""Segment-level language assignment for code-switched audio.

The norms in ``norms.py`` already accept a per-segment language (``SegmentSet.seg_lang``).  This module fills it:
a language-ID function is run on sliding windows, labels are smoothed, and every phone segment gets the label of
the window that contains its midpoint.  Language codes returned by the LID must match the codes used in the
manifest (use ISO 639-1, e.g. ``id``, ``en``, ``jv``).
"""
from __future__ import annotations

import numpy as np


def smooth_labels(labels: list, radius: int = 1) -> list:
    """Majority vote in a +-radius neighbourhood (ties keep the original label)."""
    out = []
    for i, l in enumerate(labels):
        win = labels[max(0, i - radius): i + radius + 1]
        best = max(set(win), key=lambda x: (win.count(x), x == l))
        out.append(best)
    return out


class WindowedLID:
    """``classify_fn(audio_chunk, sr) -> language code`` applied on windows of ``win`` s every ``hop`` s."""

    def __init__(self, classify_fn, win: float = 2.0, hop: float = 1.0, smooth: int = 1):
        self.classify_fn, self.win, self.hop, self.smooth = classify_fn, win, hop, smooth

    def windows(self, y, sr: int) -> list:
        dur = len(y) / sr
        starts = np.arange(0.0, max(dur - self.win, 0.0) + 1e-9, self.hop)
        if len(starts) == 0:
            starts = np.array([0.0])
        spans = [(float(s), float(min(s + self.win, dur))) for s in starts]
        labels = [self.classify_fn(y[int(a * sr): int(b * sr)], sr) for a, b in spans]
        labels = smooth_labels(labels, self.smooth)
        return [(a, b, l) for (a, b), l in zip(spans, labels)]


def assign_segment_languages(starts, ends, windows: list, default: str) -> list:
    """Language of the window containing each segment midpoint (nearest window centre if none contains it)."""
    if not windows:
        return [default] * len(starts)
    centres = np.array([(a + b) / 2 for a, b, _ in windows])
    out = []
    for s, e in zip(starts, ends):
        mid = (s + e) / 2
        hit = [l for a, b, l in windows if a <= mid < b]
        if hit:
            # overlapping windows: choose the one whose centre is closest to the midpoint
            cand = [(abs((a + b) / 2 - mid), l) for a, b, l in windows if a <= mid < b]
            out.append(min(cand)[1])
        else:
            out.append(windows[int(np.argmin(np.abs(centres - mid)))][2])
    return out


class SpeechBrainVoxLingua:
    """VoxLingua107 language ID via SpeechBrain (``pip install phoneticid[baselines]``).  UNTESTED here."""

    def __init__(self, source: str = "speechbrain/lang-id-voxlingua107-ecapa", device: str = "cpu"):
        try:
            from speechbrain.inference.classifiers import EncoderClassifier
        except ImportError:
            from speechbrain.pretrained import EncoderClassifier
        import torch

        self.torch = torch
        self.model = EncoderClassifier.from_hparams(source=source, run_opts={"device": device})

    def __call__(self, chunk, sr: int) -> str:
        sig = self.torch.from_numpy(np.asarray(chunk, dtype=np.float32))[None, :]
        _, _, _, text = self.model.classify_batch(sig)
        label = text[0] if isinstance(text, (list, tuple)) else str(text)
        return str(label).split(":")[0].strip()
