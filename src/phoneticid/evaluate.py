"""Benchmark runner: baselines vs the pipeline on speaker-independent enrol-A / test-B protocols, plus gate G0."""
from __future__ import annotations

import numpy as np

from .calibration import cllr, cllr_min, ece, eer
from .decision import IntegrityPipeline, PipelineConfig
from .metrics import bootstrap_ci
from .protocols import build_trials, speaker_independent_split


def _task(name, sc_pos, sc_neg, spk_pos, spk_neg, calibrated_llr=None):
    out = {"task": name, "n_pos": int(len(sc_pos)), "n_neg": int(len(sc_neg)),
           "eer": eer(sc_pos, sc_neg), "cllr_min": cllr_min(sc_pos, sc_neg)}
    m, lo, hi = bootstrap_ci(eer, spk_pos, spk_neg, sc_pos, sc_neg, n=200)
    out["eer_ci95"] = [lo, hi]
    if calibrated_llr is not None:
        out["cllr"] = cllr(*calibrated_llr)
        out["ece"] = ece(*calibrated_llr)
    return out


def fit_pipeline(segsets, rows, enroll_lang: str, test_lang: str, config: PipelineConfig | None = None,
                 seed: int = 0, n_nontarget: int = 5, fractions=(0.5, 0.2, 0.3)) -> dict:
    """Split speakers, fit norms/transfer/reliability on background, calibrate on dev.  Returns a dict with the
    fitted pipeline, the split, the utterance index and the (already featurised) dev/test trials."""
    cfg = config or PipelineConfig(seed=seed)
    by_id = {s.utt_id: s for s in segsets}
    rows = [r for r in rows if r["utt_id"] in by_id]
    bona = [r for r in rows if r["label"] == "bonafide"]
    speakers = sorted({r["speaker_id"] for r in bona})
    langs_of = {}
    for r in bona:
        langs_of.setdefault(r["speaker_id"], set()).add(r["language"])
    need = {enroll_lang, test_lang}
    elig = [s for s in speakers if need <= langs_of[s]]
    if len(elig) < 12:
        raise ValueError(f"only {len(elig)} speakers have bona fide audio in {sorted(need)}; need >= 12 "
                         "(see `phoneticid report`)")
    split = speaker_independent_split(elig, fractions, seed)
    bg_spk = set(split["background"]) | (set(speakers) - set(elig))
    bg_sets = [by_id[r["utt_id"]] for r in bona if r["speaker_id"] in bg_spk]
    pipe = IntegrityPipeline(cfg).fit_background(bg_sets, pairs=[(enroll_lang, test_lang)])

    def feats(split_name):
        trials = build_trials(rows, enroll_lang, test_lang, split[split_name], n_nontarget, seed)
        F, K, S, ids = [], [], [], []
        for t in trials:
            F.append(pipe.trial_features([by_id[i] for i in t.enroll_ids], by_id[t.test_id]))
            K.append(t.kind), S.append(t.claimed), ids.append(t.test_id)
        return F, np.array(K), np.array(S), np.array(ids)

    dev = feats("dev")
    if not {"target", "nontarget", "spoof"} <= set(dev[1]):
        raise ValueError("dev split lacks target/nontarget/spoof trials; need clones for dev speakers")
    pipe.fit_calibration(dev[0], list(dev[1]))
    test = feats("test")
    return {"pipeline": pipe, "split": split, "by_id": by_id, "rows": rows, "dev": dev, "test": test,
            "config": cfg, "pair": (enroll_lang, test_lang)}


def run_evaluation(segsets, rows, enroll_lang: str, test_lang: str, config: PipelineConfig | None = None,
                   seed: int = 0, n_nontarget: int = 5, fractions=(0.5, 0.2, 0.3), external: dict | None = None,
                   fitted: dict | None = None) -> dict:
    """``external``: {name: {utt_id: score}} from other detectors (higher = more genuine), evaluated on the
    target-vs-spoof task only (they ignore the enrolment audio)."""
    fp = fitted or fit_pipeline(segsets, rows, enroll_lang, test_lang, config, seed, n_nontarget, fractions)
    pipe, cfg, split = fp["pipeline"], fp["config"], fp["split"]
    Ft, Kt, St, Idt = fp["test"]
    X = np.stack([pipe.feature_vector(f) for f in Ft])
    rel = np.array([f["reliability"] for f in Ft])
    sys_scores = {
        "baseline_cosine": X[:, 2],
        "profile_no_transfer": X[:, 1],
        "profile_transfer": X[:, 0],
    }
    for name in pipe.pvp:
        sys_scores[name] = np.array([f[name] for f in Ft])
    llr_id = pipe.cal_identity.llr(X)
    llr_sy = pipe.cal_synth.llr(X)
    sys_scores["fused"] = llr_sy
    tgt, non, spf = Kt == "target", Kt == "nontarget", Kt == "spoof"
    res = {"enroll_lang": enroll_lang, "test_lang": test_lang, "n_speakers": {k: len(v) for k, v in split.items()},
           "n_trials": {"target": int(tgt.sum()), "nontarget": int(non.sum()), "spoof": int(spf.sum())},
           "config": cfg.__dict__, "systems": {}}
    for name, sc in sys_scores.items():
        r = {}
        if spf.any():
            cal = (llr_sy[tgt], llr_sy[spf]) if name == "fused" else None
            r["synthetic"] = _task("target_vs_spoof", sc[tgt], sc[spf], St[tgt], St[spf], cal)
        cal = (llr_id[tgt], llr_id[non]) if name == "fused" else None
        sc_id = llr_id if name == "fused" else sc
        r["identity"] = _task("target_vs_nontarget", sc_id[tgt], sc_id[non], St[tgt], St[non], cal)
        res["systems"][name] = r
    for name, table in (external or {}).items():
        have = np.array([i in table for i in Idt])
        m_t, m_s = tgt & have, spf & have
        if m_t.sum() >= 5 and m_s.sum() >= 5:
            s = np.array([table.get(i, np.nan) for i in Idt])
            res["systems"][f"external:{name}"] = {"synthetic": _task("target_vs_spoof", s[m_t], s[m_s],
                                                                     St[m_t], St[m_s])}
        else:
            res["systems"][f"external:{name}"] = {"error": "too few scored trials",
                                                  "n_scored": int(have.sum())}
    # H3: does reliability predict errors?  misclassification at LLR=0 per reliability tertile
    edges = np.quantile(rel, [1 / 3, 2 / 3])
    bins = np.digitize(rel, edges)
    ts = tgt | spf
    rel_rows = []
    for b in range(3):
        m = ts & (bins == b)
        if m.sum() < 5:
            continue
        rel_rows.append({"reliability_tertile": b, "n": int(m.sum()), "mean_reliability": float(rel[m].mean()),
                         "error_rate": float(np.mean((llr_sy[m] > 0) != (Kt[m] == "target")))})
    res["reliability_vs_error"] = rel_rows
    return res


BASELINES = ("baseline_cosine", "pvp_style", "phoneme_offset", "profile_no_transfer")


def run_g0(segsets, rows, lang_a: str, lang_b: str, config: PipelineConfig | None = None, seed: int = 0,
           external: dict | None = None, ratio_threshold: float = 2.0, min_cross_eer: float = 0.05) -> dict:
    """Gate G0: do existing (baseline) systems degrade when enrolment and test languages differ?

    Compares target-vs-clone EER of each enrolment-based baseline in the same-language protocol (enrol B, test B)
    with the cross-language protocol (enrol A, test B).  ``gap_exists`` is True if the strongest same-language
    baseline loses at least ``ratio_threshold`` x in EER and ends above ``min_cross_eer``.
    Caveats: speaker splits differ slightly between the two protocols; external detectors ignore the enrolment
    audio so they are only reported on the cross-language protocol (absolute EER on language-B clones).
    """
    cross = run_evaluation(segsets, rows, lang_a, lang_b, config, seed, external=external)
    same = run_evaluation(segsets, rows, lang_b, lang_b, config, seed)
    table = {}
    for name in BASELINES:
        if name in same["systems"] and "synthetic" in same["systems"][name] and "synthetic" in cross["systems"][name]:
            es, ec = same["systems"][name]["synthetic"]["eer"], cross["systems"][name]["synthetic"]["eer"]
            table[name] = {"eer_same_language": es, "eer_cross_language": ec, "ratio": ec / max(es, 1e-3)}
    if not table:
        raise ValueError("no baseline could be evaluated for G0")
    best = min(table, key=lambda k: table[k]["eer_same_language"])
    gap = table[best]["ratio"] >= ratio_threshold and table[best]["eer_cross_language"] >= min_cross_eer
    ext = {k: v["synthetic"]["eer"] for k, v in cross["systems"].items()
           if k.startswith("external:") and "synthetic" in v}
    return {"pair": f"{lang_a}:{lang_b}", "ratio_threshold": ratio_threshold, "min_cross_eer": min_cross_eer,
            "baselines": table, "strongest_same_language_baseline": best, "gap_exists": bool(gap),
            "external_eer_on_target_language_clones": ext,
            "reading": ("G0 PASSED: the strongest baseline degrades across languages; continue to G1-G5."
                        if gap else
                        "G0 FAILED: no clear cross-language degradation of the strongest baseline on these data. "
                        "Per the protocol, stop or change direction (or collect more/different data)."),
            "cross": cross, "same": same}
