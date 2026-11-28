"""Optional torch/transformers components.  NOT exercised by the unit tests (needs model downloads).

Install with ``pip install phoneticid[ssl]``.
"""
from __future__ import annotations

import numpy as np

from .types import PhoneInterval

HOP = 0.02  # wav2vec2-family frame hop (seconds)


def _device(device):
    import torch

    return device or ("cuda" if torch.cuda.is_available() else "cpu")


class SSLEncoder:
    """Frame-level hidden states from a self-supervised speech model (default: XLS-R 300M)."""

    def __init__(self, model_name: str = "facebook/wav2vec2-xls-r-300m", layer: int = 12, device=None,
                 chunk_s: float = 20.0):
        import torch
        from transformers import AutoFeatureExtractor, AutoModel

        self.torch = torch
        self.device = _device(device)
        self.layer = layer
        self.chunk = int(chunk_s * 16000)
        self.fe = AutoFeatureExtractor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()

    def frames(self, y: np.ndarray, sr: int = 16000) -> np.ndarray:
        assert sr == 16000, "resample to 16 kHz first"
        outs = []
        with self.torch.no_grad():
            for i in range(0, len(y), self.chunk):
                part = y[i:i + self.chunk]
                if len(part) < 400:
                    continue
                inp = self.fe(part, sampling_rate=16000, return_tensors="pt")
                inp = {k: v.to(self.device) for k, v in inp.items()}
                hs = self.model(**inp, output_hidden_states=True).hidden_states[self.layer][0]
                outs.append(hs.cpu().numpy())
        return np.concatenate(outs, axis=0) if outs else np.zeros((1, self.model.config.hidden_size))

    @staticmethod
    def pool(frames: np.ndarray, start: float, end: float) -> np.ndarray:
        i0 = min(int(start / HOP), len(frames) - 1)
        i1 = max(int(np.ceil(end / HOP)), i0 + 1)
        return frames[i0:i1].mean(axis=0)


class CTCPhoneRecognizer:
    """Transcript-free multilingual phone recognition via a CTC phoneme model
    (default ``facebook/wav2vec2-xlsr-53-espeak-cv-ft``).  Works on code-switched audio because it needs no
    language label.  Boundaries are approximated from CTC peaks (midpoints between neighbouring peaks).
    """

    def __init__(self, model_name: str = "facebook/wav2vec2-xlsr-53-espeak-cv-ft", device=None,
                 chunk_s: float = 20.0):
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        self.torch = torch
        self.device = _device(device)
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name).to(self.device).eval()
        self.chunk = int(chunk_s * 16000)

    def recognize(self, y: np.ndarray, sr: int = 16000) -> list:
        assert sr == 16000
        tok = self.processor.tokenizer
        blank = tok.pad_token_id
        peaks = []  # (center_time, token)
        with self.torch.no_grad():
            for i in range(0, len(y), self.chunk):
                part = y[i:i + self.chunk]
                if len(part) < 400:
                    continue
                inp = self.processor(part, sampling_rate=16000, return_tensors="pt")
                logits = self.model(inp.input_values.to(self.device)).logits[0]
                ids = logits.argmax(-1).cpu().numpy()
                t0 = i / 16000
                prev = None
                run_start = 0
                for t, idx in enumerate(list(ids) + [None]):
                    if idx != prev:
                        if prev is not None and prev != blank:
                            token = tok.convert_ids_to_tokens(int(prev))
                            center = t0 + (run_start + t) / 2 * HOP
                            peaks.append((center, token))
                        run_start = t
                        prev = idx
        dur = len(y) / sr
        out = []
        for k, (c, tokn) in enumerate(peaks):
            left = (peaks[k - 1][0] + c) / 2 if k > 0 else max(c - 0.04, 0.0)
            right = (c + peaks[k + 1][0]) / 2 if k + 1 < len(peaks) else min(c + 0.04, dur)
            out.append(PhoneInterval(float(left), float(right), tokn))
        return out
