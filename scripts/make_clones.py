#!/usr/bin/env python
"""Create cross-lingual voice clones of CONSENTING participants for benchmark construction.  UNTESTED.

Requires ``pip install phoneticid[clones]`` (Coqui XTTS-v2).  Each clone is generated from a reference recording
of a participant in language A and a prompt text in language B, and appended to a new manifest as a spoof row
whose ``speaker_id`` is the cloned participant.

Safety rails: only rows with consent == "yes" are used; outputs are written to a local directory and must never be
published as identity-bearing audio without the participant's separate consent (see ETHICS.md).
"""
import argparse
import csv
import random
from pathlib import Path

CONSENT_YES = {"yes", "y", "true", "1"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ref-lang", required=True, help="language of the reference recording (A)")
    ap.add_argument("--target-lang", required=True, help="language the clone should speak (B)")
    ap.add_argument("--texts", required=True, help="text file, one prompt sentence per line, in the target language")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-manifest", required=True)
    ap.add_argument("--per-speaker", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from TTS.api import TTS  # lazy: heavy optional dependency

    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
    rng = random.Random(a.seed)
    texts = [t.strip() for t in Path(a.texts).read_text(encoding="utf-8").splitlines() if t.strip()]
    rows = list(csv.DictReader(open(a.manifest, newline="", encoding="utf-8")))
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    new_rows = []
    by_spk = {}
    for r in rows:
        if r["label"] == "bonafide" and r["language"] == a.ref_lang and r.get("consent", "").lower() in CONSENT_YES:
            by_spk.setdefault(r["speaker_id"], []).append(r)
    for spk, refs in sorted(by_spk.items()):
        ref = refs[0]
        for k in range(a.per_speaker):
            utt = f"{spk}_{a.target_lang}_xtts{k}"
            wav = out_dir / f"{utt}.wav"
            tts.tts_to_file(text=rng.choice(texts), speaker_wav=ref["path"], language=a.target_lang,
                            file_path=str(wav))
            new_rows.append(dict(utt_id=utt, path=str(wav), speaker_id=spk, language=a.target_lang,
                                 session_id="clone", label="spoof", device="", generator="xtts_v2",
                                 source_utt=ref["utt_id"], consent="yes", textgrid=""))
    fields = ["utt_id", "path", "speaker_id", "language", "session_id", "label", "device", "generator",
              "source_utt", "consent", "textgrid"]
    with open(a.out_manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(new_rows)
    print(f"wrote {len(new_rows)} clone rows to {a.out_manifest}")


if __name__ == "__main__":
    main()
