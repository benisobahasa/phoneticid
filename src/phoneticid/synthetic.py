"""Toy corpus generator for plumbing tests and the demo.

WARNING: the generator *assumes* hypothesis H1/H2 (genuine speakers' residuals are linearly re-mapped between
languages; clones carry the residual over unchanged).  Good results here prove only that the code works, not
that the hypothesis is true.  Real evidence needs real bilingual speakers and real clones (docs/EXPERIMENTS.md).
"""
from __future__ import annotations

import numpy as np

from .articulatory import hierarchy
from .types import SegmentSet

INVENTORY = {
    "id": ["p", "b", "t", "d", "k", "g", "m", "n", "s", "h", "l", "r", "a", "i", "u", "e", "o", "tʃ", "dʒ", "j", "w"],
    "en": ["p", "b", "t", "d", "k", "g", "m", "n", "s", "z", "f", "v", "θ", "ð", "ʃ", "l", "ɹ", "a", "i", "u", "ɛ",
           "æ", "ɪ", "ʌ", "w", "j", "h"],
    "de": ["p", "b", "t", "d", "k", "g", "m", "n", "s", "z", "f", "v", "ʃ", "ç", "x", "l", "r", "a", "i", "u", "ɛ",
           "ɔ", "ø", "y", "j", "h"],
}


def make_synthetic_corpus(n_speakers: int = 80, langs=("id", "en"), n_utts: int = 4, n_seg: int = 80, d: int = 16,
                          noise: float = 0.8, trait_scale: float = 1.0, with_spoof: bool = True, seed: int = 0):
    """Return (segsets, rows) in the same shape the evaluation code expects from real data."""
    rng = np.random.default_rng(seed)
    A, B = langs
    fine_mu: dict = {}

    def mu(lang, fine):
        k = (lang, fine)
        if k not in fine_mu:
            fine_mu[k] = rng.normal(0, 2.0, d)
        return fine_mu[k]

    all_mid = sorted({hierarchy(p)[1] for l in langs for p in INVENTORY[l]})
    # language-pair re-mapping (near-orthogonal)
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    M = 0.9 * Q

    segsets, rows = [], []

    def make_utt(utt_id, spk, lang, sess, label, trait, remap):
        phones = list(rng.choice(INVENTORY[lang], size=n_seg))
        X = np.zeros((n_seg, d), dtype=np.float32)
        for i, p in enumerate(phones):
            h = hierarchy(p)
            t = trait[h[1]]
            r = (M @ t) if remap else t
            X[i] = mu(lang, h[2]) + r + rng.normal(0, noise, d)
        st = np.arange(n_seg) * 0.1
        segsets.append(SegmentSet(utt_id, spk, lang, sess, label, X, st.astype(np.float32),
                                  (st + 0.1).astype(np.float32), phones))
        rows.append(dict(utt_id=utt_id, path="", speaker_id=spk, language=lang, session_id=sess, label=label,
                         generator="" if label == "bonafide" else "toy"))

    for s in range(n_speakers):
        spk = f"spk{s:03d}"
        trait = {m: rng.normal(0, trait_scale, d) for m in all_mid}
        for u in range(n_utts):
            make_utt(f"{spk}_{A}_{u}", spk, A, f"s{u % 2}", "bonafide", trait, remap=False)
            make_utt(f"{spk}_{B}_{u}", spk, B, f"s{u % 2}", "bonafide", trait, remap=True)
        if with_spoof:
            for u in range(2):
                # cloning carries the source-language residual over without the interlanguage re-mapping
                make_utt(f"{spk}_{B}_clone{u}", spk, B, "clone", "spoof", trait, remap=False)
    return segsets, rows
