"""Manifest handling, speaker-independent splits and enrol-in-A / test-in-B trial lists."""
from __future__ import annotations

import csv
from dataclasses import dataclass

import numpy as np

REQUIRED = ["utt_id", "path", "speaker_id", "language", "session_id", "label"]


def load_manifest(path) -> list:
    """CSV columns: utt_id,path,speaker_id,language,session_id,label[,device,generator,source_utt,consent,textgrid].

    ``speaker_id`` is the *claimed identity*: for spoof rows it is the speaker being cloned.
    """
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("empty manifest")
    missing = [c for c in REQUIRED if c not in rows[0]]
    if missing:
        raise ValueError(f"manifest missing columns: {missing}")
    for r in rows:
        if r["label"] not in ("bonafide", "spoof"):
            raise ValueError(f"label must be bonafide|spoof, got {r['label']!r} ({r['utt_id']})")
    return rows


def speaker_independent_split(speakers, fractions=(0.5, 0.2, 0.3), seed: int = 0) -> dict:
    """Disjoint background / dev / test speaker lists - voices never leak across splits."""
    sp = sorted(set(speakers))
    rng = np.random.default_rng(seed)
    rng.shuffle(sp)
    n = len(sp)
    a = int(round(fractions[0] * n))
    b = a + int(round(fractions[1] * n))
    out = {"background": sp[:a], "dev": sp[a:b], "test": sp[b:]}
    assert not (set(out["background"]) & set(out["dev"]) or set(out["background"]) & set(out["test"])
                or set(out["dev"]) & set(out["test"]))
    return out


@dataclass
class Trial:
    kind: str            # target | nontarget | spoof
    claimed: str         # identity enrolled / claimed
    enroll_ids: list
    test_id: str


def build_trials(rows, enroll_lang: str, test_lang: str, speakers, n_nontarget: int = 5, seed: int = 0,
                 max_enroll_utts: int = 6) -> list:
    spk = set(speakers)
    rng = np.random.default_rng(seed)
    enr: dict = {}
    tst: dict = {}
    spf: dict = {}
    for r in rows:
        s = r["speaker_id"]
        if s not in spk:
            continue
        if r["label"] == "bonafide" and r["language"] == enroll_lang:
            enr.setdefault(s, []).append(r["utt_id"])
        if r["label"] == "bonafide" and r["language"] == test_lang:
            tst.setdefault(s, []).append(r["utt_id"])
        if r["label"] == "spoof" and r["language"] == test_lang:
            spf.setdefault(s, []).append(r["utt_id"])
    trials = []
    same = enroll_lang == test_lang
    elig = sorted(s for s in spk if s in enr and s in tst)
    for s in elig:
        n_e = max(1, min(max_enroll_utts, len(enr[s]) // 2)) if same else min(max_enroll_utts, len(enr[s]))
        e = sorted(enr[s])[:n_e]
        tests = [u for u in tst[s] if u not in set(e)]
        if not tests:
            continue
        for u in tests:
            trials.append(Trial("target", s, e, u))
        for u in spf.get(s, []):
            trials.append(Trial("spoof", s, e, u))
        others = [o for o in elig if o != s]
        for u in tests:
            for o in rng.choice(others, size=min(n_nontarget, len(others)), replace=False):
                # impostor: speaker o's genuine test-language utterance claims identity s
                trials.append(Trial("nontarget", s, e, str(rng.choice(tst[o]))))
    return trials
