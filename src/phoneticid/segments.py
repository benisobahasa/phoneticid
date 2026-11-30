"""Turn audio + phone intervals into :class:`SegmentSet` objects (the unit all later stages work on)."""
from __future__ import annotations

import numpy as np

from .audio import load_audio, segment_acoustic_features
from .language_id import assign_segment_languages
from .types import SegmentSet


class AcousticEmbedder:
    """MFCC/f0 statistics per segment; dependency-free fallback."""

    def prepare(self, y, sr):
        return (y, sr)

    def embed(self, ctx, start: float, end: float) -> np.ndarray:
        y, sr = ctx
        return segment_acoustic_features(y, sr, start, end)


class SSLEmbedder:
    """Mean-pooled SSL hidden states per segment (needs ``phoneticid[ssl]``)."""

    def __init__(self, encoder):
        self.encoder = encoder

    def prepare(self, y, sr):
        return self.encoder.frames(y, sr)

    def embed(self, ctx, start: float, end: float) -> np.ndarray:
        return self.encoder.pool(ctx, start, end)


def build_segment_set(path, utt_id: str, speaker_id: str, language: str, session_id: str, label: str,
                      aligner, embedder, min_dur: float = 0.03, meta: dict | None = None,
                      sr: int = 16000, lid=None) -> SegmentSet:
    y, sr = load_audio(path, sr)
    intervals = [iv for iv in aligner(utt_id, y, sr) if (iv.end - iv.start) >= min_dur]
    ctx = embedder.prepare(y, sr)
    X = (np.stack([embedder.embed(ctx, iv.start, iv.end) for iv in intervals]).astype(np.float32)
         if intervals else np.zeros((0, 1), np.float32))
    starts = np.array([iv.start for iv in intervals], dtype=np.float32)
    ends = np.array([iv.end for iv in intervals], dtype=np.float32)
    seg_lang = (assign_segment_languages(starts, ends, lid.windows(y, sr), language)
                if (lid is not None and intervals) else None)
    return SegmentSet(
        utt_id=utt_id, speaker_id=speaker_id, language=language, session_id=session_id, label=label,
        X=X, start=starts, end=ends, phones=[iv.phone for iv in intervals], seg_lang=seg_lang,
        meta=meta or {},
    )
