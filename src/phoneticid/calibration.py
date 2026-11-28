"""Likelihood-ratio calibration and forensic-style metrics (Cllr, Cllr_min, EER, ECE, Tippett)."""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler

LN2 = np.log(2.0)


class LRCalibrator:
    """Logistic-regression fusion/calibration -> natural-log likelihood ratio, equal training priors.

    Convention: label 1 = hypothesis H1 ("genuine"/"same source"), 0 = H2; positive LLR supports H1.
    ``fit`` takes feature matrices where larger = more H1-like (any number of columns = fusion).
    """

    def __init__(self, C: float = 1e3):
        self.C = C
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000)
        self.fitted = False

    @staticmethod
    def _2d(x):
        x = np.asarray(x, float)
        return x[:, None] if x.ndim == 1 else x

    def fit(self, X_h1, X_h2):
        X1, X2 = self._2d(X_h1), self._2d(X_h2)
        X = np.vstack([X1, X2])
        y = np.r_[np.ones(len(X1)), np.zeros(len(X2))]
        self.clf.fit(self.scaler.fit_transform(X), y)
        self.fitted = True
        return self

    def llr(self, X) -> np.ndarray:
        return self.clf.decision_function(self.scaler.transform(self._2d(X)))

    def log10lr(self, X) -> np.ndarray:
        return self.llr(X) / np.log(10.0)


def cllr(llr_h1, llr_h2) -> float:
    """Log-likelihood-ratio cost in bits (0 = perfect, 1 = uninformative, >1 = misleading)."""
    a = np.asarray(llr_h1, float)
    b = np.asarray(llr_h2, float)
    return float(0.5 * (np.mean(np.logaddexp(0, -a)) / LN2 + np.mean(np.logaddexp(0, b)) / LN2))


def cllr_min(scores_h1, scores_h2) -> float:
    """Cllr after optimal monotone (PAV/isotonic) recalibration - discrimination loss only."""
    s1, s2 = np.asarray(scores_h1, float), np.asarray(scores_h2, float)
    s = np.r_[s1, s2]
    y = np.r_[np.ones(len(s1)), np.zeros(len(s2))]
    w = np.r_[np.full(len(s1), 0.5 / len(s1)), np.full(len(s2), 0.5 / len(s2))]
    iso = IsotonicRegression(increasing=True, y_min=1e-6, y_max=1 - 1e-6, out_of_bounds="clip")
    p = iso.fit(s, y, sample_weight=w).predict(s)
    llr = np.log(p / (1 - p))
    return cllr(llr[: len(s1)], llr[len(s1):])


def eer(scores_h1, scores_h2) -> float:
    s = np.r_[scores_h1, scores_h2]
    y = np.r_[np.ones(len(scores_h1)), np.zeros(len(scores_h2))]
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


def ece(llr_h1, llr_h2, bins: int = 10) -> float:
    """Expected calibration error of posteriors under equal priors."""
    l = np.r_[llr_h1, llr_h2]
    y = np.r_[np.ones(len(llr_h1)), np.zeros(len(llr_h2))]
    w = np.r_[np.full(len(llr_h1), 0.5 / len(llr_h1)), np.full(len(llr_h2), 0.5 / len(llr_h2))]
    p = 1 / (1 + np.exp(-l))
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) | (hi == 1.0))
        if m.any() and w[m].sum() > 0:
            out += w[m].sum() * abs(np.average(y[m], weights=w[m]) - np.average(p[m], weights=w[m]))
    return float(out)


def tippett(llr_h1, llr_h2, n: int = 200):
    """Cumulative proportion of LLRs >= x for each hypothesis (for Tippett plots)."""
    lo = min(np.min(llr_h1), np.min(llr_h2))
    hi = max(np.max(llr_h1), np.max(llr_h2))
    xs = np.linspace(lo, hi, n)
    return xs, np.array([(llr_h1 >= x).mean() for x in xs]), np.array([(llr_h2 >= x).mean() for x in xs])
