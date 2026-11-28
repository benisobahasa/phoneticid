"""Cross-language residual transfer model (hypothesis H1/H2).

Learns, from bilingual *background* speakers, how a speaker's class-pooled residual profile in language A maps
to their profile in language B (ridge regression).  At test time the discrepancy between the *predicted* and the
*observed* B-profile is scored with a Mahalanobis-style distance whose covariance comes from cross-validated
residuals, so natural cross-language drift is absorbed by the model rather than counted as evidence of forgery.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold


def _ridge(Xc: np.ndarray, Yc: np.ndarray, lam: float) -> np.ndarray:
    n, D = Xc.shape
    if n <= D:  # dual form
        K = Xc @ Xc.T
        return Xc.T @ np.linalg.solve(K + lam * np.eye(n), Yc)
    return np.linalg.solve(Xc.T @ Xc + lam * np.eye(D), Xc.T @ Yc)


class TransferModel:
    def __init__(self, lam: float | None = None, lam_grid=(0.1, 1.0, 10.0, 100.0), n_resid_components: int = 16,
                 cv: int = 5, seed: int = 0):
        self.lam = lam
        self.lam_grid = lam_grid
        self.m = n_resid_components
        self.cv = cv
        self.seed = seed
        self.fitted = False

    def _cv_resid(self, Xc, Yc, lam):
        n = len(Xc)
        E = np.zeros_like(Yc)
        for tr, te in KFold(min(self.cv, n), shuffle=True, random_state=self.seed).split(Xc):
            W = _ridge(Xc[tr], Yc[tr], lam)
            E[te] = Yc[te] - Xc[te] @ W
        return E

    def fit(self, XA: np.ndarray, XB: np.ndarray):
        XA, XB = np.asarray(XA, float), np.asarray(XB, float)
        n, D = XA.shape
        if n < 8:
            raise ValueError(f"need at least 8 bilingual background speakers, got {n}")
        self.mx, self.my = XA.mean(0), XB.mean(0)
        Xc, Yc = XA - self.mx, XB - self.my
        if self.lam is None:
            best = None
            for g in self.lam_grid:
                lam = g * D
                err = float(np.mean(self._cv_resid(Xc, Yc, lam) ** 2))
                if best is None or err < best[0]:
                    best = (err, lam)
            self.lam_ = best[1]
        else:
            self.lam_ = float(self.lam)
        self.W = _ridge(Xc, Yc, self.lam_)
        E = self._cv_resid(Xc, Yc, self.lam_)
        self.diag_var = E.var(axis=0) + 1e-8
        m = int(min(self.m, n - 1, D))
        U, S, Vt = np.linalg.svd(E - E.mean(0), full_matrices=False)
        self.comps = Vt[:m]
        self.var = (S[:m] ** 2) / max(n - 1, 1) + 1e-8
        total = float(E.var(axis=0).sum())
        self.tail_var = max((total - self.var.sum()) / max(D - m, 1), 1e-8)
        self.D = D
        self.fitted = True
        return self

    def predict(self, xa: np.ndarray) -> np.ndarray:
        return (np.asarray(xa) - self.mx) @ self.W + self.my

    def dist2(self, xa: np.ndarray, xb: np.ndarray) -> float:
        """Mahalanobis-style squared distance between predicted and observed B-profile (~D if consistent)."""
        e = np.asarray(xb) - self.predict(xa)
        z = self.comps @ e
        orth = max(float(e @ e - z @ z), 0.0)
        return float(np.sum(z ** 2 / self.var) + orth / self.tail_var)

    def zscore(self, xa, xb) -> float:
        return (self.dist2(xa, xb) - self.D) / np.sqrt(2.0 * self.D)

    def explain(self, xa, xb, classes: list, d: int, top: int = 5):
        """Per-class contribution to the discrepancy (diagonal approximation)."""
        e = np.asarray(xb) - self.predict(xa)
        contrib = (e ** 2 / self.diag_var).reshape(len(classes), d).mean(axis=1)
        order = np.argsort(contrib)[::-1][:top]
        return [(classes[i], float(contrib[i])) for i in order]
