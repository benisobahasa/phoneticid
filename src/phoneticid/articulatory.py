"""Language-independent articulatory classes for phone labels.

Profiles are pooled by *articulatory class* (manner / voicing / place group,
or vowel height / backness / rounding) rather than by language-specific phoneme,
so that they stay comparable when the speaker changes language.

Hierarchy (coarse -> fine), e.g. for /s/:  "C" -> "C:fricative" -> "C:fricative:voiceless:coronal".
"""
from __future__ import annotations

import re
import unicodedata

ALL = "<all>"  # pseudo-phone used by the uniform-window aligner

_SILENCE = {"", "sil", "sp", "spn", "<eps>", "<unk>", "|", "[pad]", "<pad>", "nsn", "noise", "<s>", "</s>"}

_ARPABET = {
    "AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "a", "AY": "a", "EH": "ɛ", "ER": "ɚ",
    "EY": "e", "IH": "ɪ", "IY": "i", "OW": "o", "OY": "ɔ", "UH": "ʊ", "UW": "u",
    "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "F": "f", "G": "g", "HH": "h", "JH": "dʒ",
    "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s",
    "SH": "ʃ", "T": "t", "TH": "θ", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}

_PLACE_GROUP = {
    "bilabial": "labial", "labiodental": "labial",
    "dental": "coronal", "alveolar": "coronal", "postalveolar": "coronal", "retroflex": "coronal",
    "palatal": "dorsal", "velar": "dorsal", "uvular": "dorsal", "glottal": "glottal",
}

# symbol: (manner, voiced, place)
_CONS: dict[str, tuple] = {}


def _add(manner: str, voiced: bool, place: str, symbols: str) -> None:
    for s in symbols.split():
        _CONS[s] = (manner, voiced, place)


_add("plosive", False, "bilabial", "p")
_add("plosive", True, "bilabial", "b")
_add("plosive", False, "alveolar", "t")
_add("plosive", True, "alveolar", "d")
_add("plosive", False, "retroflex", "ʈ")
_add("plosive", True, "retroflex", "ɖ")
_add("plosive", False, "palatal", "c")
_add("plosive", True, "palatal", "ɟ")
_add("plosive", False, "velar", "k")
_add("plosive", True, "velar", "g ɡ")
_add("plosive", False, "uvular", "q")
_add("plosive", True, "uvular", "ɢ")
_add("plosive", False, "glottal", "ʔ")
_add("nasal", True, "bilabial", "m")
_add("nasal", True, "labiodental", "ɱ")
_add("nasal", True, "alveolar", "n")
_add("nasal", True, "retroflex", "ɳ")
_add("nasal", True, "palatal", "ɲ")
_add("nasal", True, "velar", "ŋ")
_add("nasal", True, "uvular", "ɴ")
_add("fricative", False, "bilabial", "ɸ")
_add("fricative", True, "bilabial", "β")
_add("fricative", False, "labiodental", "f")
_add("fricative", True, "labiodental", "v")
_add("fricative", False, "dental", "θ")
_add("fricative", True, "dental", "ð")
_add("fricative", False, "alveolar", "s")
_add("fricative", True, "alveolar", "z")
_add("fricative", False, "postalveolar", "ʃ")
_add("fricative", True, "postalveolar", "ʒ")
_add("fricative", False, "retroflex", "ʂ")
_add("fricative", True, "retroflex", "ʐ")
_add("fricative", False, "palatal", "ç ɕ")
_add("fricative", True, "palatal", "ʝ ʑ")
_add("fricative", False, "velar", "x")
_add("fricative", True, "velar", "ɣ")
_add("fricative", False, "uvular", "χ")
_add("fricative", True, "uvular", "ʁ")
_add("fricative", False, "glottal", "h")
_add("fricative", True, "glottal", "ɦ")
_add("affricate", False, "alveolar", "ts")
_add("affricate", True, "alveolar", "dz")
_add("affricate", False, "postalveolar", "tʃ ʧ")
_add("affricate", True, "postalveolar", "dʒ ʤ")
_add("affricate", False, "palatal", "tɕ")
_add("affricate", True, "palatal", "dʑ")
_add("lateral", True, "alveolar", "l ɫ")
_add("lateral", True, "retroflex", "ɭ")
_add("lateral", True, "palatal", "ʎ")
_add("lateral", True, "velar", "ʟ")
_add("rhotic", True, "alveolar", "r ɾ ɹ")
_add("rhotic", True, "retroflex", "ɽ ɻ")
_add("rhotic", True, "uvular", "ʀ")
_add("approximant", True, "palatal", "j ɥ")
_add("approximant", True, "velar", "w ɰ")
_add("approximant", True, "labiodental", "ʋ")

# symbol: (height, backness, rounded)
_VOW: dict[str, tuple] = {}


def _addv(height: str, back: str, rnd: bool, symbols: str) -> None:
    for s in symbols.split():
        _VOW[s] = (height, back, rnd)


_addv("high", "front", False, "i ɪ")
_addv("high", "front", True, "y ʏ")
_addv("mid", "front", False, "e ɛ")
_addv("mid", "front", True, "ø œ")
_addv("low", "front", False, "æ a")
_addv("low", "front", True, "ɶ")
_addv("low", "back", False, "ɑ")
_addv("low", "back", True, "ɒ")
_addv("mid", "back", False, "ʌ ɤ")
_addv("mid", "back", True, "ɔ o")
_addv("high", "back", False, "ɯ")
_addv("high", "back", True, "u ʊ")
_addv("high", "central", False, "ɨ")
_addv("high", "central", True, "ʉ")
_addv("mid", "central", False, "ɘ ə ɜ")
_addv("mid", "central", True, "ɵ ɞ ɚ")
_addv("low", "central", False, "ɐ")

_STRIP_CHARS = "ˈˌːˑʰʷʲˠˤⁿ˞ʼ'’"
_TIE = "\u0361\u035c"
_ARPA_RE = re.compile(r"^[A-Z]{1,2}[0-2]?$")


def _clean(sym: str) -> str:
    s = unicodedata.normalize("NFC", sym.strip())
    s = "".join(ch for ch in s if ch not in _STRIP_CHARS and ch not in _TIE)
    # drop combining diacritics that survived NFC (e.g. devoicing ring)
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def _strip_decomposed(sym: str) -> str:
    s = unicodedata.normalize("NFD", sym)
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def normalize_phone(phone: str) -> str | None:
    """Return a canonical IPA symbol or ``None`` for silence / unknown tokens."""
    if phone is None:
        return None
    raw = phone.strip()
    if raw == ALL:
        return ALL
    if raw.lower() in _SILENCE:
        return None
    if _ARPA_RE.match(raw) and raw.rstrip("012") in _ARPABET:
        raw = _ARPABET[raw.rstrip("012")]
    s = _clean(raw)
    if not s:
        return None
    for cand in (s, _strip_decomposed(s)):
        if cand in _CONS or cand in _VOW:
            return cand
    # multi-character token (diphthong, cluster, espeak variants): use the first known symbol
    for cand in (s[:2], s[:1], _strip_decomposed(s)[:1]):
        if cand in _CONS or cand in _VOW:
            return cand
    return None


def hierarchy(phone: str):
    """(coarse, mid, fine) class labels for a phone, or ``None`` if not classifiable."""
    p = normalize_phone(phone)
    if p is None:
        return None
    if p == ALL:
        return (ALL, ALL, ALL)
    if p in _CONS:
        manner, voiced, place = _CONS[p]
        v = "voiced" if voiced else "voiceless"
        return ("C", f"C:{manner}", f"C:{manner}:{v}:{_PLACE_GROUP[place]}")
    height, back, rnd = _VOW[p]
    r = "rounded" if rnd else "unrounded"
    return ("V", f"V:{height}", f"V:{height}:{back}:{r}")


def phone_class(phone: str, level: int = 1):
    h = hierarchy(phone)
    return None if h is None else h[level]


def parent_class(cls: str, level: int):
    """Parent label of ``cls`` (which lives at ``level``); level 0 has the language root as parent."""
    if cls == ALL:
        return ALL
    parts = cls.split(":")
    if level == 2:
        return ":".join(parts[:2])
    if level == 1:
        return parts[0]
    return None
