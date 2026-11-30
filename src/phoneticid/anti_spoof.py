"""Wrapper around the official AASIST anti-spoofing model (clovaai/aasist, MIT licence).

Why: gate G0 and every comparison in docs/EXPERIMENTS.md need a recognised detector on identical trials.
This module is written against the public repo's API (``models.AASIST.Model``, config JSON with ``model_config``,
bona-fide score = ``output[:, 1]``, input = 64,600 samples at 16 kHz, short audio tiled).  The torch-dependent part
has NOT been run in the authoring environment (no torch there); the chunking logic is unit-tested.

AASIST was trained on English ASVspoof 2019 LA; its performance on other languages/generators is exactly what G0
measures, so treat its scores as a baseline, not a verdict.

Usage::

    git clone https://github.com/clovaai/aasist
    phoneticid score-aasist --repo ./aasist --manifest m.csv --out aasist_scores.csv
    phoneticid g0 --manifest m.csv --cache cache --pair id:en --external aasist=aasist_scores.csv
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

from .audio import load_audio

AASIST_LEN = 64600  # ~4.04 s at 16 kHz


def chunk_audio(y, size: int = AASIST_LEN, max_chunks: int = 8) -> np.ndarray:
    """Split audio into fixed-length chunks; audio shorter than ``size`` is tiled (as in the AASIST repo)."""
    y = np.asarray(y, dtype=np.float32)
    if len(y) == 0:
        raise ValueError("empty audio")
    if len(y) <= size:
        return np.tile(y, int(np.ceil(size / len(y))))[:size][None, :]
    n = min(int(np.ceil(len(y) / size)), max_chunks)
    chunks = []
    for i in range(n):
        c = y[i * size:(i + 1) * size]
        if len(c) < size:
            if chunks and len(c) < size // 4:  # drop a tiny trailing fragment
                continue
            c = np.tile(c, int(np.ceil(size / len(c))))[:size]
        chunks.append(c)
    return np.stack(chunks)


class AASISTScorer:
    """Higher score = more bona fide.  ``score_audio`` averages chunk scores."""

    def __init__(self, repo_path, config: str = "config/AASIST.conf", weights=None, device=None,
                 max_chunks: int = 8):
        try:
            import torch
        except ImportError as e:  # pragma: no cover - environment dependent
            raise ImportError("AASISTScorer needs PyTorch: pip install torch") from e
        repo = Path(repo_path).resolve()
        if not (repo / "models" / "AASIST.py").exists():
            raise FileNotFoundError(f"{repo} does not look like a clone of clovaai/aasist (models/AASIST.py missing)")
        cfg = json.loads((repo / config).read_text(encoding="utf-8-sig"))
        mc = cfg["model_config"]
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from importlib import import_module

        module = import_module(f"models.{mc['architecture']}")
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = module.Model(mc).to(self.device)
        w = Path(weights) if weights else (repo / cfg["model_path"]).resolve()
        self.model.load_state_dict(torch.load(str(w), map_location=self.device))
        self.model.eval()
        self.max_chunks = max_chunks
        self.size = int(mc.get("nb_samp", AASIST_LEN))

    def score_audio(self, y, sr: int = 16000) -> float:
        assert sr == 16000, "AASIST expects 16 kHz audio"
        x = self.torch.from_numpy(chunk_audio(y, self.size, self.max_chunks)).to(self.device)
        with self.torch.no_grad():
            _, out = self.model(x)
        return float(out[:, 1].mean().cpu())

    def score_file(self, path) -> float:
        y, sr = load_audio(path, 16000)
        return self.score_audio(y, sr)

    def score_manifest(self, rows, out_csv) -> int:
        n = 0
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["utt_id", "score"])
            for r in rows:
                w.writerow([r["utt_id"], f"{self.score_file(r['path']):.6f}"])
                n += 1
        return n
