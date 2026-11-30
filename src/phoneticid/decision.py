"""End-to-end pipeline: language norms -> profiles -> transfer consistency -> reliability -> calibrated LLRs."""
from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np

from .articulatory import hierarchy
from .calibration import LRCalibrator
from .norms import LanguageNorm
from .profile import build_profile, identity_distance2
from .pvp_baseline import PhonemeProfileBaseline
from .reliability import ReliabilityModel
from .transfer import TransferModel
from .types import SegmentSet


@dataclass
class PipelineConfig:
    level: int = 1                 # 0 coarse (C/V), 1 manner/height, 2 fine
    n_components: int = 16         # PCA dims of segment embeddings
    shrink_k: float = 20.0         # hierarchical shrinkage of language norms
    profile_k: float = 10.0        # per-class shrinkage inside profiles
    n_resid_components: int = 16   # residual subspace of the transfer model
    reliability_segments: int = 200
    min_reliability: float = 0.15  # below this the system abstains
    llr_threshold: float = 1.0     # |ln LR| needed for a firm verdict
    fit_pvp: bool = True           # also fit the phoneme-profile baselines (pvp_style, phoneme_offset)
    seed: int = 0


@dataclass
class Decision:
    verdict: str
    llr_identity: float | None
    llr_synthetic: float | None
    reliability: float
    features: dict
    top_classes: list = field(default_factory=list)
    suspicious_segments: list = field(default_factory=list)
    notes: list = field(default_factory=list)


def _cos(a, b) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _mean_embedding(segsets) -> np.ndarray:
    return np.vstack([s.X for s in segsets if len(s)]).mean(axis=0)


class IntegrityPipeline:
    def __init__(self, config: PipelineConfig | None = None):
        self.cfg = config or PipelineConfig()
        self.norm: LanguageNorm | None = None
        self.transfer: dict = {}
        self.reliability: ReliabilityModel | None = None
        self.cal_identity: LRCalibrator | None = None
        self.cal_synth: LRCalibrator | None = None
        self.pvp: dict = {}
        self._cache: dict = {}

    # --------------------------------------------------------------- fit
    def fit_background(self, bg_sets, pairs=()):
        """Fit norms, reliability reference and transfer models on bona fide background speakers."""
        c = self.cfg
        bg = [s for s in bg_sets if s.label == "bonafide" and len(s)]
        self.norm = LanguageNorm(c.n_components, c.shrink_k, seed=c.seed).fit(bg)
        if c.fit_pvp:
            self.pvp = {
                "pvp_style": PhonemeProfileBaseline(False, c.n_components, seed=c.seed).fit(bg),
                "phoneme_offset": PhonemeProfileBaseline(True, c.n_components, seed=c.seed).fit(bg),
            }
        groups: dict = {}
        for s in bg:
            groups.setdefault((s.speaker_id, s.language), []).append(s)
        sizes = [sum(len(s) for s in v) for v in groups.values()]
        n_seg = int(min(c.reliability_segments, max(20, np.median(sizes))))  # adapt to short recordings
        self.reliability = ReliabilityModel(c.level, n_seg, profile_k=c.profile_k,
                                            seed=c.seed).fit(groups, self.norm)
        for la, lb in pairs:
            spk = sorted({k[0] for k in groups if k[1] == la} & {k[0] for k in groups if k[1] == lb})
            XA = np.stack([build_profile(groups[(s, la)], self.norm, c.level).vector(c.profile_k) for s in spk])
            XB = np.stack([build_profile(groups[(s, lb)], self.norm, c.level).vector(c.profile_k) for s in spk])
            self.transfer[(la, lb)] = TransferModel(n_resid_components=c.n_resid_components,
                                                    seed=c.seed).fit(XA, XB)
        self._cache.clear()
        return self

    # ---------------------------------------------------------- features
    def _profile(self, segsets):
        key = tuple(s.utt_id for s in segsets)
        if key not in self._cache:
            self._cache[key] = build_profile(segsets, self.norm, self.cfg.level)
        return self._cache[key]

    def _reliability(self, segsets) -> float:
        key = ("rel",) + tuple(s.utt_id for s in segsets)
        if key not in self._cache:
            self._cache[key] = self.reliability.score(segsets, self.norm)
        return self._cache[key]

    def trial_features(self, enroll, test: SegmentSet) -> dict:
        c = self.cfg
        la, lb = enroll[0].language, test.language
        pa, pb = self._profile(enroll), self._profile([test])
        va, vb = pa.vector(c.profile_k), pb.vector(c.profile_k)
        d_id = identity_distance2(va, vb)
        tm = self.transfer.get((la, lb))
        z_tr = tm.zscore(va, vb) if tm is not None else float("nan")
        pvp = {}
        for name, b in self.pvp.items():
            key = (name,) + tuple(e.utt_id for e in enroll)
            if key not in self._cache:
                self._cache[key] = b.enroll(enroll)
            pvp[name] = b.score(self._cache[key], test)
        return {
            **pvp, "z_transfer": z_tr, "d_identity": d_id,
            "cos_baseline": _cos(_mean_embedding(enroll), _mean_embedding([test])),
            "reliability": self._reliability(enroll), "has_transfer": tm is not None,
            "pair": (la, lb),
        }

    @staticmethod
    def feature_vector(f: dict) -> np.ndarray:
        z = f["z_transfer"] if np.isfinite(f["z_transfer"]) else 0.0
        return np.array([-z, -np.log(f["d_identity"] + 1e-9), f["cos_baseline"]])

    def fit_calibration(self, feats: list, kinds: list):
        """kinds: 'target' | 'nontarget' | 'spoof' per trial (use a held-out dev set)."""
        X = np.stack([self.feature_vector(f) for f in feats])
        k = np.asarray(kinds)
        self.cal_identity = LRCalibrator().fit(X[k == "target"], X[k == "nontarget"])
        self.cal_synth = LRCalibrator().fit(X[k == "target"], X[k == "spoof"])
        return self

    # ------------------------------------------------------------ verify
    def verify(self, enroll, test: SegmentSet, top_k: int = 5) -> Decision:
        c = self.cfg
        f = self.trial_features(enroll, test)
        notes = []
        if not f["has_transfer"]:
            notes.append(f"no transfer model for {f['pair']}; falling back to untransferred distance")
        rel = f["reliability"]
        x = self.feature_vector(f)[None, :]
        li = float(self.cal_identity.llr(x)[0]) if self.cal_identity else None
        ls = float(self.cal_synth.llr(x)[0]) if self.cal_synth else None
        thr = c.llr_threshold
        if rel < c.min_reliability:
            verdict = "inconclusive"
            notes.append(f"enrolment reliability {rel:.2f} below {c.min_reliability:.2f}")
        elif li is None or ls is None:
            verdict = "uncalibrated"
        elif ls <= -thr:
            verdict = "suspicious_synthetic"
        elif li <= -thr:
            verdict = "identity_mismatch"
        elif ls >= thr and li >= thr:
            verdict = "consistent"
        else:
            verdict = "inconclusive"
        top, sus = [], []
        tm = self.transfer.get(f["pair"])
        if tm is not None:
            pa, pb = self._profile(enroll), self._profile([test])
            va, vb = pa.vector(c.profile_k), pb.vector(c.profile_k)
            top = tm.explain(va, vb, pa.classes, self.norm.d, top_k)
            sus = self.localize(test, tm.predict(va).reshape(len(pa.classes), self.norm.d), pa.classes, top_k)
        return Decision(verdict, li, ls, rel, f, top, sus, notes)

    def localize(self, test: SegmentSet, pred_block: np.ndarray, classes: list, top_k: int = 5) -> list:
        """Heuristic: segments whose residual deviates most from the predicted class residual (robust z)."""
        R, cls = self.norm.residuals(test, self.cfg.level)
        keep = [i for i, p in enumerate(test.phones)
                if hierarchy(p) is not None]
        idx = {cname: i for i, cname in enumerate(classes)}
        sc, ok = [], []
        for r, cname, i in zip(R, cls, keep):
            if cname in idx:
                sc.append(float(np.mean((r - pred_block[idx[cname]]) ** 2)))
                ok.append(i)
        if not sc:
            return []
        sc = np.asarray(sc)
        med = np.median(sc)
        mad = np.median(np.abs(sc - med)) * 1.4826 + 1e-9
        z = (sc - med) / mad
        order = np.argsort(z)[::-1][:top_k]
        return [{"segment": int(ok[o]), "start": float(test.start[ok[o]]), "end": float(test.end[ok[o]]),
                 "phone": test.phones[ok[o]], "robust_z": float(z[o])} for o in order]

    # -------------------------------------------------------------- io
    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "IntegrityPipeline":
        return joblib.load(path)


def decision_to_dict(d: "Decision") -> dict:
    """JSON-friendly view of a Decision."""
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, (np.floating, np.integer, np.bool_)):
            return x.item()
        return x
    return clean({"verdict": d.verdict, "llr_identity": d.llr_identity, "llr_synthetic": d.llr_synthetic,
                  "reliability": d.reliability, "features": d.features, "top_classes": d.top_classes,
                  "suspicious_segments": d.suspicious_segments, "notes": d.notes})
