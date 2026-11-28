"""Language norms: what a *typical* realisation of each articulatory class looks like in each language.

A speaker's profile is later built from residuals ``(x - norm[lang, class]) / scale`` so that the language-
specific part of the signal is removed and speaker-specific habits remain (hypothesis H1).  Class means are
shrunk hierarchically (fine -> mid -> coarse -> language root) so rare classes borrow strength.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA

from .articulatory import hierarchy, parent_class
from .types import SegmentSet

POOL = "*"  # pooled-across-languages fallback


class LanguageNorm:
    def __init__(self, n_components: int = 16, shrink_k: float = 20.0, min_inventory_count: int = 10,
                 seed: int = 0):
        self.n_components = n_components
        self.shrink_k = shrink_k
        self.min_inventory_count = min_inventory_count
        self.seed = seed
        self.pca = None
        self.means: dict = {}
        self.counts: dict = {}
        self.scale = None
        self.d = None

    # ---------------------------------------------------------------- fit
    def fit(self, segsets):
        segsets = [s for s in segsets if len(s) > 0 and s.label == "bonafide"]
        if not segsets:
            raise ValueError("no bona fide segments to fit language norms")
        X = np.vstack([s.X for s in segsets])
        nc = int(min(self.n_components, X.shape[1], X.shape[0] - 1))
        self.pca = PCA(n_components=nc, random_state=self.seed).fit(X)
        self.d = nc

        sums: dict = {}
        cnt: dict = {}

        def add(key, vec_sum, n):
            if key in sums:
                sums[key] += vec_sum
                cnt[key] += n
            else:
                sums[key] = vec_sum.copy()
                cnt[key] = n

        for s in segsets:
            Z = self.pca.transform(s.X)
            langs = s.langs()
            hs = [hierarchy(p) for p in s.phones]
            for i, h in enumerate(hs):
                if h is None:
                    continue
                for lg in (langs[i], POOL):
                    add((lg, -1, ""), Z[i], 1)
                    for lvl in (0, 1, 2):
                        add((lg, lvl, h[lvl]), Z[i], 1)

        self.counts = dict(cnt)
        raw = {k: sums[k] / cnt[k] for k in sums}
        k = self.shrink_k
        self.means = {}
        for key in sorted(raw, key=lambda t: t[1]):  # root, then 0, 1, 2
            lg, lvl, cls = key
            if lvl == -1:
                self.means[key] = raw[key]
                continue
            par = (lg, lvl - 1, parent_class(cls, lvl) if lvl > 0 else "")
            if lvl == 0:
                par = (lg, -1, "")
            base = self.means.get(par, self.means[(lg, -1, "")])
            n = cnt[key]
            self.means[key] = (n * raw[key] + k * base) / (n + k)

        # per-dimension residual scale (level-0 residuals) so that dims are comparable
        res = []
        for s in segsets:
            Z = self.pca.transform(s.X)
            for i, (lg, p) in enumerate(zip(s.langs(), s.phones)):
                h = hierarchy(p)
                if h is not None:
                    res.append(Z[i] - self._lookup(lg, 0, h[0]))
        res = np.asarray(res)
        self.scale = np.sqrt(res.var(axis=0) + 1e-8)
        return self

    # ------------------------------------------------------------- lookup
    def _lookup(self, lang: str, level: int, cls: str) -> np.ndarray:
        lg = lang if (lang, -1, "") in self.means else POOL
        c, lv = cls, level
        while lv >= 0:
            m = self.means.get((lg, lv, c))
            if m is not None:
                return m
            c = parent_class(c, lv) if lv > 0 else ""
            lv -= 1
        return self.means[(lg, -1, "")]

    def residuals(self, s: SegmentSet, level: int):
        """Return (R, classes): whitened residuals and class labels for classifiable segments."""
        Z = self.pca.transform(s.X) if len(s) else np.zeros((0, self.d))
        cache: dict = {}
        rows, classes = [], []
        for i, (lg, p) in enumerate(zip(s.langs(), s.phones)):
            h = hierarchy(p)
            if h is None:
                continue
            key = (lg, h[level])
            mu = cache.get(key)
            if mu is None:
                mu = cache[key] = self._lookup(lg, level, h[level])
            rows.append((Z[i] - mu) / self.scale)
            classes.append(h[level])
        R = np.asarray(rows) if rows else np.zeros((0, self.d))
        return R, classes

    def inventory(self, level: int) -> list:
        tot: dict = {}
        for (lg, lvl, cls), n in self.counts.items():
            if lg != POOL and lvl == level:
                tot[cls] = tot.get(cls, 0) + n
        return sorted(c for c, n in tot.items() if n >= self.min_inventory_count)
