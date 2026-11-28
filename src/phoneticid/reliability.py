"""Per-speaker reliability (hypothesis H3): is this speaker's enrolled profile stable enough to judge anyone?

Split-half stability of the enrolment profile is compared with the distribution of the same statistic over
background speakers.  Heuristic by design - whether it predicts error must be tested (see docs/EXPERIMENTS.md).
"""
from __future__ import annotations

import numpy as np

from .norms import LanguageNorm
from .profile import build_profile, identity_distance2
from .types import SegmentSet


def _pool(segsets):
    """Concatenate segment sets into one pseudo-set for splitting."""
    X = np.vstack([s.X for s in segsets if len(s)])
    ph = [p for s in segsets for p in s.phones]
    lg = [l for s in segsets for l in s.langs()]
    st = np.concatenate([s.start for s in segsets if len(s)])
    en = np.concatenate([s.end for s in segsets if len(s)])
    s0 = segsets[0]
    return SegmentSet(s0.utt_id, s0.speaker_id, s0.language, s0.session_id, s0.label, X, st, en, ph, lg)


def split_half_distances(segsets, norm: LanguageNorm, level: int, n_split: int = 10, profile_k: float = 10.0,
                         n_segments: int | None = None, seed: int = 0) -> np.ndarray:
    pool = _pool(segsets)
    n = len(pool)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_split):
        perm = rng.permutation(n)
        if n_segments is not None and n > n_segments:
            perm = perm[:n_segments]
        h = len(perm) // 2
        pa = build_profile([pool.subset(perm[:h])], norm, level)
        pb = build_profile([pool.subset(perm[h:2 * h])], norm, level)
        out.append(identity_distance2(pa.vector(profile_k), pb.vector(profile_k)))
    return np.asarray(out)


class ReliabilityModel:
    def __init__(self, level: int = 1, n_segments: int = 200, n_split: int = 10, profile_k: float = 10.0,
                 min_class_count: int = 3, seed: int = 0):
        self.level, self.n_segments, self.n_split = level, n_segments, n_split
        self.profile_k, self.min_class_count, self.seed = profile_k, min_class_count, seed
        self.ref = None

    def fit(self, groups: dict, norm: LanguageNorm):
        """``groups``: {(speaker, language): [SegmentSet, ...]} of background speakers."""
        ref = []
        for sets in groups.values():
            if sum(len(s) for s in sets) >= self.n_segments // 2:
                ref.append(np.median(split_half_distances(sets, norm, self.level, self.n_split, self.profile_k,
                                                          self.n_segments, self.seed)))
        if len(ref) < 5:
            raise ValueError("too few background speakers for the reliability reference")
        self.ref = np.sort(np.asarray(ref))
        return self

    def score(self, segsets, norm: LanguageNorm) -> float:
        """Reliability in [0, 1]; higher = more stable enrolment."""
        n_total = sum(len(s) for s in segsets)
        if n_total < 8:
            return 0.0
        d = float(np.median(split_half_distances(segsets, norm, self.level, self.n_split, self.profile_k,
                                                 self.n_segments, self.seed)))
        stability = 1.0 - float(np.searchsorted(self.ref, d, side="right")) / len(self.ref)
        prof = build_profile(segsets, norm, self.level)
        coverage = float(np.mean(prof.counts >= self.min_class_count)) if len(prof.counts) else 0.0
        amount = min(1.0, n_total / self.n_segments)
        return float(np.clip(stability * np.sqrt(coverage) * np.sqrt(amount), 0.0, 1.0))
