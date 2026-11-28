"""Speaker residual profiles pooled by articulatory class."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .norms import LanguageNorm
from .types import SegmentSet


@dataclass
class ResidualProfile:
    language: str
    level: int
    classes: list
    mean_res: np.ndarray  # (C, d)
    counts: np.ndarray    # (C,)
    n_segments: int

    def vector(self, k: float = 10.0) -> np.ndarray:
        """Flattened profile; per-class means shrunk toward 0 by n/(n+k) (rare classes carry little weight)."""
        w = self.counts / (self.counts + k)
        return (w[:, None] * self.mean_res).reshape(-1)


def build_profile(segsets, norm: LanguageNorm, level: int) -> ResidualProfile:
    inv = norm.inventory(level)
    idx = {c: i for i, c in enumerate(inv)}
    S = np.zeros((len(inv), norm.d))
    N = np.zeros(len(inv))
    total = 0
    lang = segsets[0].language if segsets else ""
    for s in segsets:
        R, cls = norm.residuals(s, level)
        ci = np.array([idx.get(c, -1) for c in cls], dtype=int)
        m = ci >= 0
        if m.any():
            np.add.at(S, ci[m], R[m])
            np.add.at(N, ci[m], 1.0)
            total += int(m.sum())
    mean = S / np.maximum(N, 1.0)[:, None]
    return ResidualProfile(lang, level, inv, mean, N, total)


def identity_distance2(a: np.ndarray, b: np.ndarray) -> float:
    """Mean squared difference of two profile vectors (the 'no transfer' baseline)."""
    return float(np.mean((a - b) ** 2))
