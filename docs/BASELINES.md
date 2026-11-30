# Running the baselines and gate G0

G0 asks: *do existing systems degrade when the enrolment language differs from the test language?*  If not, stop.

## 1. Data
```bash
phoneticid manifest --root data/real  --layout speaker/language --out m.csv --consent yes
phoneticid manifest --root data/clones --layout speaker/language --label spoof --generator xtts_v2 --out m.csv --append
phoneticid report --manifest m.csv            # need dozens of speakers per language pair, plus clones
phoneticid extract --manifest m.csv --out cache --aligner ctc --features ssl
```
Use ISO language codes for folder names (`id`, `en`, `jv`, ...) - they must also match `--lid` output if you use it.

## 2. External detector: AASIST
```bash
git clone https://github.com/clovaai/aasist && pip install -e ".[aasist]"
phoneticid score-aasist --repo ./aasist --manifest m.csv --out aasist_scores.csv
```
AASIST was trained on English ASVspoof 2019 LA.  Its EER on your language-B clones is itself informative.  Other
detectors (or a re-implementation of a published phoneme-profile method) can be added the same way: write a CSV
`utt_id,score` (higher = more genuine) and pass `--external name=file.csv`.

## 3. Gate G0
```bash
phoneticid g0 --manifest m.csv --cache cache --pair id:en --external aasist=aasist_scores.csv
```
Output: target-vs-clone EER of every enrolment-based baseline (`baseline_cosine`, `pvp_style`, `phoneme_offset`,
`profile_no_transfer`) in the same-language vs the cross-language protocol, and an explicit reading.  Defaults:
gap exists if the strongest same-language baseline loses >= 2x EER and ends above 5% EER (`--ratio`, `--min-eer`;
freeze your thresholds before looking, see EXPERIMENTS.md).

Caveats: the two protocols use slightly different speaker splits; external detectors ignore enrolment audio, so G0
reports only their absolute EER on language-B clones; an EER above 50% means a system scores clones as *more*
genuine than real speech (worse than chance), which also counts as degradation.

## 4. Full benchmark
```bash
phoneticid evaluate --manifest m.csv --cache cache --pairs id:en en:id --external aasist=aasist_scores.csv
phoneticid fit      --manifest m.csv --cache cache --pair id:en --out model.joblib --aligner ctc --features ssl
phoneticid verify   --model model.joblib --enroll a1.wav a2.wav --test b.wav
```
`pvp_style` is a re-implementation of the idea, not the published method or its numbers; compare conclusions with the
original papers before citing anything.
