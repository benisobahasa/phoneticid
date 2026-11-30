# Changelog

## 0.2.0
* `anti_spoof`: wrapper for the official AASIST model (`phoneticid score-aasist`); chunking logic unit-tested, torch part not run.
* `pvp_baseline`: two speaker-specific phoneme-profile baselines (`pvp_style`, `phoneme_offset`) as the closest relatives to compare against.
* `evaluate.run_g0` / `phoneticid g0`: gate G0 (do baselines degrade across languages?) plus external-score import for any detector.
* `language_id`: segment-level language assignment for code-switched audio (`--lid voxlingua`, untested model part).
* `datasets`: `phoneticid manifest` and `phoneticid report` (how many bilingual speakers, usable pairs, clones).
* `phoneticid fit` / `verify`: save a fitted pipeline and check one recording against enrolment audio.
* Same-language protocol support in `build_trials`; clearer errors when data are insufficient.
* Packaging: SPDX licence string (fixes the setuptools deprecation warning).
* Tests: 31 (CLI end-to-end on generated wav files included).

## 0.1.0
Initial research prototype.
