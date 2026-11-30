"""Speaker-specific phoneme-profile baselines (re-implementations of the *idea* behind recent work such as
"Profiling the Voice: Speaker-Specific Phoneme Fingerprinting", NOT the authors' code or results).

Two variants share one class so that the novelty claim of PhoneticID (hypothesis H1: language-normalised profiles
pooled by *articulatory class*) can be tested against its closest relatives:

* ``language_aware=False``  "pvp_style": a speaker model per phoneme symbol, adapted (MAP) from enrolment audio and
  compared with a background model.  Language is ignored, so cross-language drift is not corrected.
* ``language_aware=True``   "phoneme_offset": the same, but the speaker's offset from the *language-specific* phoneme
  norm is what is carried across languages.  This is PhoneticID's normalisation without articulatory-class pooling.

Score = mean over test segments of  log N(z; speaker model) - log N(z; background model)  (unit variance in
PCA-whitened space), only for phones seen in enrolment.  Higher = more consistent with the enrolled speaker.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA

from .articulatory import normalize_phone


class PhonemeProfileBaseline:
    def __init__(self, language_aware: bool = False, n_components: int = 16, shrink_k: float = 5.0,
                 min_count: int = 2, min_used_segments: int = 3, seed: int = 0):
        self.language_aware = language_aware
        self.n_components = n_components
        self.k = shrink_k
        self.min_count = min_count
        self.min_used = min_used_segments
        self.seed = seed
        self.pca = None

    # ------------------------------------------------------------------ fit
    def fit(self, bg_sets):
        sets = [s for s in bg_sets if len(s) and s.label == "bonafide"]
        X = np.vstack([s.X for s in sets])
        nc = int(min(self.n_components, X.shape[1], X.shape[0] - 1))
        self.pca = PCA(n_components=nc, whiten=True, random_state=self.seed).fit(X)
        acc: dict = {}
        lang_acc: dict = {}
        pool: dict = {}
        for s in sets:
            Z = self.pca.transform(s.X)
            langs = s.langs()
            for p, idx in self._groups(s.phones).items():
                for lg in set(langs[i] for i in idx):
                    sel = [i for i in idx if langs[i] == lg]
                    for store, key in ((acc, (lg, p)), (pool, p)):
                        a = store.setdefault(key, [np.zeros(nc), 0])
                        a[0] += Z[sel].sum(0)
                        a[1] += len(sel)
            for lg in set(langs):
                sel = [i for i in range(len(langs)) if langs[i] == lg]
                a = lang_acc.setdefault(lg, [np.zeros(nc), 0])
                a[0] += Z[sel].sum(0)
                a[1] += len(sel)
        self.ubm = {k: v[0] / v[1] for k, v in acc.items()}
        self.pool = {k: v[0] / v[1] for k, v in pool.items()}
        self.lang_mean = {k: v[0] / v[1] for k, v in lang_acc.items()}
        self.d = nc
        return self

    @staticmethod
    def _groups(phones) -> dict:
        g: dict = {}
        for i, p in enumerate(phones):
            q = normalize_phone(p)
            if q is not None:
                g.setdefault(q, []).append(i)
        return g

    def _ubm(self, lang: str, phone: str) -> np.ndarray:
        m = self.ubm.get((lang, phone))
        if m is None:
            m = self.pool.get(phone)
        if m is None:
            m = self.lang_mean.get(lang, np.zeros(self.d))
        return m

    # --------------------------------------------------------------- enrol
    def enroll(self, segsets) -> dict:
        """phone -> (sum, count); sums are raw (language_aware=False) or offsets from the language norm (True)."""
        model: dict = {}
        for s in segsets:
            if not len(s):
                continue
            Z = self.pca.transform(s.X)
            langs = s.langs()
            for p, idx in self._groups(s.phones).items():
                for i in idx:
                    v = Z[i] - self._ubm(langs[i], p) if self.language_aware else Z[i]
                    a = model.setdefault(p, [np.zeros(self.d), 0])
                    a[0] += v
                    a[1] += 1
        return model

    # --------------------------------------------------------------- score
    def score(self, enroll, test) -> float:
        model = enroll if isinstance(enroll, dict) else self.enroll(enroll)
        Z = self.pca.transform(test.X)
        langs = test.langs()
        total, used = 0.0, 0
        for p, idx in self._groups(test.phones).items():
            m = model.get(p)
            if m is None or m[1] < self.min_count:
                continue
            for lg in set(langs[i] for i in idx):
                sel = [i for i in idx if langs[i] == lg]
                mu_u = self._ubm(lg, p)
                mean_e = m[0] / m[1]
                if self.language_aware:
                    mu_s = mu_u + (m[1] / (m[1] + self.k)) * mean_e
                else:
                    mu_s = (m[1] * mean_e + self.k * mu_u) / (m[1] + self.k)
                z = Z[sel]
                llr = -0.5 * ((z - mu_s) ** 2).sum(1) + 0.5 * ((z - mu_u) ** 2).sum(1)
                total += float(llr.sum())
                used += len(sel)
        return total / used if used >= self.min_used else 0.0
