# PhoneticID

Cross-lingual **voice identity integrity**: *is this voice still the same person when they switch language, and is it
a clone?*  Research code for a narrow question that general deepfake detectors do not target: **enrol in language A,
test in language B**.

> **Status: v0.1, research prototype.** The statistical pipeline is unit-tested on synthetic data only. Nothing here is
> evidence that the method works on real speech - that is exactly what `docs/EXPERIMENTS.md` is designed to find out,
> including the conditions under which the project should be stopped.

## Idea in four parts

| # | Component | Module | Hypothesis |
|---|-----------|--------|------------|
| 1 | **Language-normalised phonetic profile.** Segment embeddings are pooled by *articulatory class* (manner/voicing/place, vowel height/backness/rounding) - not by language-specific phoneme - after subtracting a per-language norm. | `articulatory`, `norms`, `profile` | H1: what remains is speaker-specific and shared across languages. |
| 2 | **Residual transfer model.** Ridge map from a speaker's profile in A to their profile in B, learned from bilingual *background* speakers; the observed-vs-predicted discrepancy (Mahalanobis, cross-validated covariance) is the evidence. Natural cross-language drift is absorbed, cloned drift is not. | `transfer` | H2: a clone carries identity across languages without the interlanguage re-mapping a real bilingual speaker shows. |
| 3 | **Per-speaker reliability.** Split-half stability of the enrolment profile vs. the background distribution; the system abstains when a speaker is not stable enough to judge. | `reliability` | H3: reliability predicts error. |
| 4 | **Forensic-style output.** Calibrated log-likelihood ratios (logistic fusion), Cllr / Cllr_min / EER / ECE, per-class explanations and heuristic segment localisation instead of a bare real/fake label. | `calibration`, `decision` | - |

Everything is compared against baselines on speaker-independent splits (`evaluate.py`): mean-embedding cosine,
profile without transfer, and imported scores from any external system (`baselines.load_external_scores`, e.g.
AASIST or a PVP re-implementation).

## Install & try

```bash
pip install -e ".[dev]"        # numpy/scipy/sklearn only
python -m pytest -q            # 31 tests
phoneticid demo                # synthetic plumbing demo (encodes the hypothesis by construction!)
pip install -e ".[ssl]"        # torch + transformers: XLS-R embeddings and CTC phone recognition
pip install -e ".[aasist]"     # torch for the AASIST wrapper
```

## Commands

| Command | Purpose |
|---------|---------|
| `manifest`, `report` | build a manifest from folders; count bilingual speakers, usable language pairs, clones |
| `extract` | audio -> per-utterance segment caches (`--aligner ctc|textgrid|uniform`, `--features ssl|acoustic`, `--lid voxlingua`) |
| `score-aasist` | AASIST scores for every utterance (external baseline) |
| `g0` | **gate G0**: do baselines degrade across languages? |
| `evaluate` | benchmark: cosine, pvp_style, phoneme_offset, profile with/without transfer, fused, external detectors |
| `fit`, `verify` | save a fitted pipeline; check one recording against enrolment audio (JSON with LLRs, reliability, explanations) |

Details and the G0 recipe: `docs/BASELINES.md`.  Protocol and go/no-go gates: `docs/EXPERIMENTS.md`.

## What is and is not tested

| Part | Status |
|------|--------|
| articulatory classes, TextGrid parsing, audio features, norms, profiles, transfer, reliability, calibration, metrics, protocols, pipeline, phoneme-profile baselines, G0, manifests, language-ID assignment, chunking for AASIST | unit-tested (CPU, synthetic or generated audio) |
| CLI end-to-end (`manifest`, `extract`, `evaluate`, `g0`, `fit`, `verify`) | tested on generated wav files with the uniform aligner and acoustic features |
| `SSLEncoder`, `CTCPhoneRecognizer`, `AASISTScorer` (torch part), `SpeechBrainVoxLingua`, `SpeechBrainECAPA`, `scripts/make_clones.py` | **written, never run** (need model downloads or torch) |
| any claim on real bilingual speech or real clones | **no evidence yet** |

## Known limitations

* The synthetic generator assumes H1/H2, so good synthetic numbers only prove the code runs.
* Identity discrimination (target vs. impostor) is weak with short utterances; profile quality needs many segments.
* The reliability score and segment localisation are heuristics.
* Accent-controllable TTS may erase the cue H2 relies on; the protocol includes accent-controlled clones to test this.
* Voice is biometric data: see `ETHICS.md`. Output is investigative evidence, never a sole basis for a decision.
* Patentability of the method is unclear; the intended defensible assets are the benchmark, validation and data.

## License

MIT (change before release if you prefer another licence).
