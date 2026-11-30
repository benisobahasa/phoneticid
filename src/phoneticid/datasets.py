"""Build manifests from folders of audio and report how much bilingual data you actually have."""
from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".m4a")
FIELDS = ["utt_id", "path", "speaker_id", "language", "session_id", "label", "device", "generator", "source_utt",
          "consent", "textgrid"]


def manifest_from_directory(root, layout: str = "speaker/language", label: str = "bonafide", generator: str = "",
                            consent: str = "", session_regex: str | None = None, exts=AUDIO_EXTS) -> list:
    """Scan ``root/<a>/<b>/.../file.wav`` where (a, b) = (speaker, language) or (language, speaker).

    ``session_regex``: optional regex with one group applied to the file name to get the session id.
    """
    parts = layout.split("/")
    if sorted(parts) != ["language", "speaker"]:
        raise ValueError("layout must be 'speaker/language' or 'language/speaker'")
    if label not in ("bonafide", "spoof"):
        raise ValueError("label must be bonafide|spoof")
    root = Path(root)
    rows = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        rel = p.relative_to(root)
        if len(rel.parts) < 3:
            continue
        a, b = rel.parts[0], rel.parts[1]
        spk, lang = (a, b) if parts[0] == "speaker" else (b, a)
        session = "s0"
        if session_regex:
            m = re.search(session_regex, p.name)
            if m:
                session = m.group(1)
        rows.append(dict(utt_id="_".join(rel.with_suffix("").parts), path=str(p), speaker_id=spk, language=lang,
                         session_id=session, label=label, device="", generator=generator, source_utt="",
                         consent=consent, textgrid=""))
    return rows


def write_manifest(rows, path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)


def merge_manifests(*row_lists) -> list:
    out, seen = [], set()
    for rows in row_lists:
        for r in rows:
            if r["utt_id"] in seen:
                raise ValueError(f"duplicate utt_id {r['utt_id']!r} while merging manifests")
            seen.add(r["utt_id"])
            out.append(r)
    return out


def bilingual_report(rows, min_speakers: int = 20) -> dict:
    """How many speakers have bona fide audio in how many languages, which language pairs are usable, clones."""
    langs_by_spk: dict = {}
    for r in rows:
        if r["label"] == "bonafide":
            langs_by_spk.setdefault(r["speaker_id"], Counter())[r["language"]] += 1
    n_langs = Counter(len(v) for v in langs_by_spk.values())
    pairs: Counter = Counter()
    for v in langs_by_spk.values():
        ls = sorted(v)
        for i in range(len(ls)):
            for j in range(len(ls)):
                if i != j:
                    pairs[(ls[i], ls[j])] += 1
    spoof = Counter((r["language"], r.get("generator", "")) for r in rows if r["label"] == "spoof")
    usable = {f"{a}:{b}": n for (a, b), n in pairs.items() if n >= min_speakers}
    return {
        "n_utterances": len(rows),
        "n_speakers": len(langs_by_spk),
        "speakers_by_number_of_languages": dict(sorted(n_langs.items())),
        "speakers_per_ordered_pair": {f"{a}:{b}": n for (a, b), n in sorted(pairs.items())},
        f"pairs_with_at_least_{min_speakers}_speakers": usable,
        "spoof_by_language_and_generator": {f"{l}|{g}": n for (l, g), n in sorted(spoof.items())},
        "note": "Transfer models need >= ~8 bilingual background speakers; a meaningful benchmark needs many more "
                "(dozens per pair) plus separate dev and test speakers.",
    }
