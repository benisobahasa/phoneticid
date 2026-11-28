"""Baselines to beat.  Heavy ones are optional and untested here."""
from __future__ import annotations

import csv

import numpy as np


def cosine_mean_embedding(enroll, test) -> float:
    a = np.vstack([s.X for s in enroll if len(s)]).mean(axis=0)
    b = test.X.mean(axis=0)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


class SpeechBrainECAPA:
    """Speaker-verification cosine score with SpeechBrain ECAPA-TDNN (``pip install phoneticid[baselines]``)."""

    def __init__(self, source: str = "speechbrain/spkrec-ecapa-voxceleb", device: str = "cpu"):
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:  # older speechbrain
            from speechbrain.pretrained import EncoderClassifier
        self.model = EncoderClassifier.from_hparams(source=source, run_opts={"device": device})

    def embed(self, path) -> np.ndarray:
        import torchaudio

        sig, sr = torchaudio.load(str(path))
        if sr != 16000:
            sig = torchaudio.functional.resample(sig, sr, 16000)
        return self.model.encode_batch(sig.mean(0, keepdim=True)).squeeze().cpu().numpy()

    def score(self, enroll_paths, test_path) -> float:
        e = np.mean([self.embed(p) for p in enroll_paths], axis=0)
        t = self.embed(test_path)
        return float(e @ t / (np.linalg.norm(e) * np.linalg.norm(t) + 1e-12))


def load_external_scores(csv_path) -> dict:
    """Import scores from any other system (e.g. AASIST, PVP reimplementation): CSV ``utt_id,score``
    where higher = more genuine.  Lets external detectors be compared on identical trials."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        return {r["utt_id"]: float(r["score"]) for r in csv.DictReader(f)}
