"""Benchmark runner: baselines vs the pipeline on speaker-independent enrol-A / test-B protocols."""
from __future__ import annotations

import numpy as np

from .calibration import cllr, cllr_min, ece, eer
from .decision import IntegrityPipeline, PipelineConfig
from .metrics import bootstrap_ci
from .protocols import build_trials, speaker_independent_split


def _task(name, sc_pos, sc_neg, spk_pos, spk_neg, calibrated_llr=None):
    out = {"task": name, "n_pos": len(sc_pos), "n_neg": len(sc_neg),
           "eer": eer(sc_pos, sc_neg), "cllr_min": cllr_min(sc_pos, sc_neg)}
    m, lo, hi = bootstrap_ci(eer, spk_pos, spk_neg, sc_pos, sc_neg, n=200)
    out["eer_ci95"] = [lo, hi]
    if calibrated_llr is not None:
        out["cllr"] = cllr(*calibrated_llr)
        out["ece"] = ece(*calibrated_llr)
    return out


def run_evaluation(segsets, rows, enroll_lang: str, test_lang: str, config: PipelineConfig | None = None,
                   seed: int = 0, n_nontarget: int = 5, fractions=(0.5, 0.2, 0.3)) -> dict:
    cfg = config or PipelineConfig(seed=seed)
    by_id = {s.utt_id: s for s in segsets}
    rows = [r for r in rows if r["utt_id"] in by_id]
    bona = [r for r in rows if r["label"] == "bonafide"]
    speakers = sorted({r["speaker_id"] for r in bona})
    has = lambda s, lang: any(r["speaker_id"] == s and r["language"] == lang for r in bona)
    elig = [s for s in speakers if has(s, enroll_lang) and has(s, test_lang)]
    split = speaker_independent_split(elig, fractions, seed)
    bg_spk = set(split["background"]) | (set(speakers) - set(elig))
    bg_sets = [by_id[r["utt_id"]] for r in bona if r["speaker_id"] in bg_spk]

    pipe = IntegrityPipeline(cfg).fit_background(bg_sets, pairs=[(enroll_lang, test_lang)])

    def feats(split_name):
        trials = build_trials(rows, enroll_lang, test_lang, split[split_name], n_nontarget, seed)
        F, K, S = [], [], []
        for t in trials:
            f = pipe.trial_features([by_id[i] for i in t.enroll_ids], by_id[t.test_id])
            F.append(f), K.append(t.kind), S.append(t.claimed)
        return F, np.array(K), np.array(S)

    Fd, Kd, _ = feats("dev")
    pipe.fit_calibration(Fd, list(Kd))
    Ft, Kt, St = feats("test")
    X = np.stack([pipe.feature_vector(f) for f in Ft])
    rel = np.array([f["reliability"] for f in Ft])
    sys_scores = {
        "baseline_cosine": X[:, 2],
        "profile_no_transfer": X[:, 1],
        "profile_transfer": X[:, 0],
    }
    llr_id = pipe.cal_identity.llr(X)
    llr_sy = pipe.cal_synth.llr(X)
    sys_scores["fused"] = llr_sy
    res = {"enroll_lang": enroll_lang, "test_lang": test_lang, "n_speakers": {k: len(v) for k, v in split.items()},
           "config": cfg.__dict__, "systems": {}}
    for name, sc in sys_scores.items():
        tgt, non, spf = Kt == "target", Kt == "nontarget", Kt == "spoof"
        r = {}
        if spf.any():
            cal = (llr_sy[tgt], llr_sy[spf]) if name == "fused" else None
            r["synthetic"] = _task("target_vs_spoof", sc[tgt], sc[spf], St[tgt], St[spf], cal)
        cal = (llr_id[tgt], llr_id[non]) if name == "fused" else None
        sc_id = llr_id if name == "fused" else sc
        r["identity"] = _task("target_vs_nontarget", sc_id[tgt], sc_id[non], St[tgt], St[non], cal)
        res["systems"][name] = r
    # H3: does reliability predict errors?  misclassification at LLR=0 per reliability tertile
    edges = np.quantile(rel, [1 / 3, 2 / 3])
    bins = np.digitize(rel, edges)
    tgt_or_spf = (Kt == "target") | (Kt == "spoof")
    rel_rows = []
    for b in range(3):
        m = tgt_or_spf & (bins == b)
        if m.sum() < 5:
            continue
        pred_genuine = llr_sy[m] > 0
        truth = Kt[m] == "target"
        rel_rows.append({"reliability_tertile": b, "n": int(m.sum()), "mean_reliability": float(rel[m].mean()),
                         "error_rate": float(np.mean(pred_genuine != truth))})
    res["reliability_vs_error"] = rel_rows
    return res
