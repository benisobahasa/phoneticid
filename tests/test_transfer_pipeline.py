import numpy as np
import pytest

from phoneticid.decision import IntegrityPipeline, PipelineConfig
from phoneticid.evaluate import run_evaluation
from phoneticid.norms import LanguageNorm
from phoneticid.profile import build_profile
from phoneticid.protocols import build_trials, speaker_independent_split
from phoneticid.synthetic import make_synthetic_corpus
from phoneticid.transfer import TransferModel


def test_transfer_recovers_linear_map():
    rng = np.random.default_rng(0)
    XA = rng.normal(size=(120, 20))
    W = rng.normal(size=(20, 20)) * 0.3
    XB = XA @ W + rng.normal(scale=0.05, size=(120, 20))
    tm = TransferModel(n_resid_components=8).fit(XA, XB)
    genuine = np.mean([tm.dist2(a, b) for a, b in zip(XA[:30], XB[:30])])
    fake = np.mean([tm.dist2(a, XB[(i + 7) % 120]) for i, a in enumerate(XA[:30])])
    assert fake > 3 * genuine


def test_transfer_needs_enough_speakers():
    with pytest.raises(ValueError):
        TransferModel().fit(np.zeros((3, 4)), np.zeros((3, 4)))


def test_split_is_speaker_disjoint():
    sp = [f"s{i}" for i in range(50)]
    sp_split = speaker_independent_split(sp, seed=3)
    assert sum(len(v) for v in sp_split.values()) == 50
    assert not set(sp_split["background"]) & set(sp_split["test"])


def test_trials_never_mix_splits_and_have_all_kinds():
    segs, rows = make_synthetic_corpus(n_speakers=30, n_seg=40, seed=0)
    sp = speaker_independent_split(sorted({r["speaker_id"] for r in rows}), seed=0)
    trials = build_trials(rows, "id", "en", sp["test"], seed=0)
    assert {t.kind for t in trials} == {"target", "nontarget", "spoof"}
    assert all(t.claimed in set(sp["test"]) for t in trials)
    by = {r["utt_id"]: r for r in rows}
    assert all(by[i]["speaker_id"] == t.claimed for t in trials for i in t.enroll_ids)
    assert all(by[t.test_id]["speaker_id"] != t.claimed for t in trials if t.kind == "nontarget")


def test_language_norm_removes_language_structure():
    segs, _ = make_synthetic_corpus(n_speakers=30, n_seg=60, seed=0, with_spoof=False)
    norm = LanguageNorm(n_components=8).fit(segs)
    R, cls = norm.residuals(segs[0], level=1)
    assert R.shape[0] == len(cls) > 0
    assert abs(R.mean()) < 0.5 and 0.3 < R.std() < 3.0


def test_profile_identifies_same_speaker_within_language():
    segs, _ = make_synthetic_corpus(n_speakers=30, n_seg=150, seed=0, with_spoof=False)
    norm = LanguageNorm(n_components=8).fit(segs)
    id_sets = [s for s in segs if s.language == "id"]
    prof = {}
    for s in id_sets:
        prof.setdefault(s.speaker_id, []).append(s)
    from phoneticid.profile import identity_distance2

    spk = sorted(prof)
    same, diff = [], []
    for sp in spk[:15]:
        a = build_profile(prof[sp][:2], norm, 1).vector()
        b = build_profile(prof[sp][2:], norm, 1).vector()
        o = build_profile(prof[spk[(spk.index(sp) + 1) % len(spk)]][2:], norm, 1).vector()
        same.append(identity_distance2(a, b))
        diff.append(identity_distance2(a, o))
    assert np.mean(same) < 0.7 * np.mean(diff)


def test_pipeline_end_to_end_plumbing():
    segs, rows = make_synthetic_corpus(n_speakers=70, n_seg=150, seed=4)
    res = run_evaluation(segs, rows, "id", "en", seed=4)
    fused = res["systems"]["fused"]
    assert fused["synthetic"]["eer"] < 0.15           # plumbing only: toy data encodes the hypothesis
    assert fused["identity"]["eer"] < 0.45
    assert set(res["systems"]) == {"baseline_cosine", "profile_no_transfer", "profile_transfer", "pvp_style",
                                   "phoneme_offset", "fused"}


def test_verify_returns_explanations_and_abstains_on_low_reliability():
    segs, rows = make_synthetic_corpus(n_speakers=60, n_seg=150, seed=5)
    by = {s.utt_id: s for s in segs}
    bona = [r for r in rows if r["label"] == "bonafide"]
    sp = speaker_independent_split(sorted({r["speaker_id"] for r in bona}), seed=5)
    bg = [by[r["utt_id"]] for r in bona if r["speaker_id"] in set(sp["background"])]
    pipe = IntegrityPipeline(PipelineConfig(seed=5)).fit_background(bg, pairs=[("id", "en")])
    dev = build_trials(rows, "id", "en", sp["dev"], seed=5)
    pipe.fit_calibration([pipe.trial_features([by[i] for i in t.enroll_ids], by[t.test_id]) for t in dev],
                         [t.kind for t in dev])
    t = next(t for t in build_trials(rows, "id", "en", sp["test"], seed=5) if t.kind == "spoof")
    d = pipe.verify([by[i] for i in t.enroll_ids], by[t.test_id])
    assert d.verdict in {"suspicious_synthetic", "inconclusive", "identity_mismatch", "consistent"}
    assert len(d.top_classes) > 0 and len(d.suspicious_segments) > 0
    tiny = [by[t.enroll_ids[0]].subset(range(5))]       # almost no enrolment audio
    assert pipe.verify(tiny, by[t.test_id]).verdict == "inconclusive"


def test_short_recordings_do_not_break_background_fit():
    segs, rows = make_synthetic_corpus(n_speakers=40, n_seg=15, n_utts=3, seed=6)
    res = run_evaluation(segs, rows, "id", "en", seed=6)
    assert "fused" in res["systems"]
