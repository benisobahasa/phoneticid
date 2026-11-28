"""Ways to obtain phone-like segments for a recording.

* ``TextGridAligner``  - read Montreal Forced Aligner (or Praat) TextGrids produced elsewhere.
* ``CTCAligner``       - transcript-free multilingual phone recognition (see ssl_features.CTCPhoneRecognizer).
* ``UniformAligner``   - fixed windows with a single class; the "no phonetic structure" ablation.
"""
from __future__ import annotations

import re
from pathlib import Path

from .articulatory import ALL
from .types import PhoneInterval


def parse_textgrid(text: str) -> dict:
    """Parse long-format TextGrid text into ``{tier_name: [(xmin, xmax, label), ...]}`` (interval tiers only)."""
    tiers: dict = {}
    cur_class = None
    cur_name = None
    xmin = xmax = None
    for raw in text.splitlines():
        line = raw.strip()
        m = re.match(r'class\s*=\s*"(.*)"', line)
        if m:
            cur_class = m.group(1)
            continue
        m = re.match(r'name\s*=\s*"(.*)"', line)
        if m:
            cur_name = m.group(1)
            if cur_class == "IntervalTier":
                tiers.setdefault(cur_name, [])
            continue
        m = re.match(r"xmin\s*=\s*([-0-9.eE]+)", line)
        if m:
            xmin = float(m.group(1))
            continue
        m = re.match(r"xmax\s*=\s*([-0-9.eE]+)", line)
        if m:
            xmax = float(m.group(1))
            continue
        m = re.match(r'text\s*=\s*"(.*)"\s*$', line)
        if m and cur_class == "IntervalTier" and cur_name is not None and xmin is not None:
            tiers[cur_name].append((xmin, xmax, m.group(1)))
    return tiers


def intervals_from_textgrid(path, tier: str = "phones") -> list:
    tiers = parse_textgrid(Path(path).read_text(encoding="utf-8"))
    key = next((k for k in tiers if k.lower() == tier.lower()), None)
    if key is None:
        raise KeyError(f"tier '{tier}' not found in {path}; available: {list(tiers)}")
    return [PhoneInterval(a, b, lab) for a, b, lab in tiers[key]]


class TextGridAligner:
    """``textgrids`` is either a directory (``<utt_id>.TextGrid``) or a dict utt_id -> path."""

    def __init__(self, textgrids, tier: str = "phones"):
        self.textgrids = textgrids
        self.tier = tier

    def __call__(self, utt_id: str, y, sr) -> list:
        if isinstance(self.textgrids, dict):
            p = Path(self.textgrids[utt_id])
        else:
            p = Path(self.textgrids) / f"{utt_id}.TextGrid"
        return intervals_from_textgrid(p, self.tier)


class UniformAligner:
    def __init__(self, win: float = 0.2):
        self.win = win

    def __call__(self, utt_id: str, y, sr) -> list:
        dur = len(y) / sr
        n = max(int(dur / self.win + 1e-6), 1)
        return [PhoneInterval(i * self.win, min((i + 1) * self.win, dur), ALL) for i in range(n)]


class CTCAligner:
    def __init__(self, recognizer):
        self.recognizer = recognizer

    def __call__(self, utt_id: str, y, sr) -> list:
        return self.recognizer.recognize(y, sr)
