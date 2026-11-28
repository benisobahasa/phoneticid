"""Core data containers."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class PhoneInterval:
    start: float
    end: float
    phone: str


@dataclass
class SegmentSet:
    """Segment-level observations of one recording.

    ``X`` holds one embedding per phone-like segment. ``phones`` are IPA (or
    ARPAbet) labels, ``seg_lang`` optionally gives a per-segment language for
    code-switched audio (falls back to ``language``).
    """

    utt_id: str
    speaker_id: str
    language: str
    session_id: str
    label: str  # "bonafide" | "spoof"
    X: np.ndarray
    start: np.ndarray
    end: np.ndarray
    phones: list
    seg_lang: list | None = None
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.phones)

    def langs(self) -> list:
        return list(self.seg_lang) if self.seg_lang is not None else [self.language] * len(self)

    def subset(self, idx) -> "SegmentSet":
        idx = np.asarray(idx, dtype=int)
        return SegmentSet(
            utt_id=self.utt_id, speaker_id=self.speaker_id, language=self.language,
            session_id=self.session_id, label=self.label, X=self.X[idx],
            start=self.start[idx], end=self.end[idx],
            phones=[self.phones[i] for i in idx],
            seg_lang=None if self.seg_lang is None else [self.seg_lang[i] for i in idx],
            meta=dict(self.meta),
        )

    def save(self, path) -> None:
        info = dict(utt_id=self.utt_id, speaker_id=self.speaker_id, language=self.language,
                    session_id=self.session_id, label=self.label, phones=self.phones,
                    seg_lang=self.seg_lang, meta=self.meta)
        np.savez_compressed(Path(path), X=self.X, start=self.start, end=self.end,
                            info=np.array(json.dumps(info)))

    @staticmethod
    def load(path) -> "SegmentSet":
        d = np.load(Path(path), allow_pickle=False)
        info = json.loads(str(d["info"]))
        return SegmentSet(X=d["X"], start=d["start"], end=d["end"], **info)
