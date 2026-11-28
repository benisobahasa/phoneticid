"""Group-wise metrics and speaker-level bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np

from .calibration import eer


def eer_by_group(scores_h1, scores_h2, groups_h1, groups_h2) -> dict:
    out = {}
    g1, g2 = np.asarray(groups_h1), np.asarray(groups_h2)
    s1, s2 = np.asarray(scores_h1), np.asarray(scores_h2)
    for g in sorted(set(g1) & set(g2)):
        a, b = s1[g1 == g], s2[g2 == g]
        if len(a) >= 5 and len(b) >= 5:
            out[g] = eer(a, b)
    return out


def max_gap(by_group: dict) -> float:
    return float(max(by_group.values()) - min(by_group.values())) if len(by_group) > 1 else 0.0


def bootstrap_ci(fn, speakers_h1, speakers_h2, scores_h1, scores_h2, n: int = 500, seed: int = 0, alpha=0.05):
    """Resample *speakers* (not trials) and recompute ``fn(scores_h1, scores_h2)``."""
    rng = np.random.default_rng(seed)
    s1, s2 = np.asarray(scores_h1), np.asarray(scores_h2)
    p1, p2 = np.asarray(speakers_h1), np.asarray(speakers_h2)
    spk = np.array(sorted(set(p1) | set(p2)))
    vals = []
    for _ in range(n):
        pick = rng.choice(spk, size=len(spk), replace=True)
        a = np.concatenate([s1[p1 == p] for p in pick])
        b = np.concatenate([s2[p2 == p] for p in pick])
        if len(a) >= 5 and len(b) >= 5:
            vals.append(fn(a, b))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(np.mean(vals)), float(lo), float(hi)
