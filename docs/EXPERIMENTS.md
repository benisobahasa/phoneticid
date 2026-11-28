# Experiment protocol and go/no-go gates (edit before running, then freeze)

Write the thresholds below into a dated commit **before** looking at results, so the gates cannot drift.

## Data
* **Real bilingual speakers** with several sessions and devices in at least two languages (volunteers with consent; plus
  public multilingual corpora whose speaker labels span languages). Record language pair, device, session, proficiency.
* **Clones** of the same speakers in language B from >= 3 generators (open and commercial, legally usable for research),
  each with and without accent control. Prompts and reference audio disjoint from enrolment audio.
* **Splits** by speaker: background (norms, transfer, reliability reference) / dev (calibration) / test. No speaker, and
  no source utterance of a clone, in more than one split.
* **Stress tests**: Indonesian-Javanese-English and other code-switched speech; telephone/replay channel (reuse the CPIV
  robustness benchmark if applicable); low-resource languages.

## Systems compared (all on identical trials)
1. mean-embedding cosine (SSL or ECAPA) 2. profile without transfer 3. profile with transfer 4. fused/calibrated
5. external detectors via `load_external_scores` (AASIST, PVP-style per-speaker phoneme profile, language-orthogonalised
detector) 6. ablations: `uniform` aligner (no phonetic classes), `level` 0/1/2, no language norm, no reliability gate.

## Hypotheses and gates
| Gate | Question | Pass (proposal - set your own) | If it fails |
|------|----------|--------------------------------|-------------|
| G0 | Do existing systems actually fail on enrol-A/test-B? | best baseline EER on target-vs-clone rises >= 2x vs same-language | **The gap does not exist: stop or change direction.** |
| G1 | Does language normalisation help identity (H1)? | profile EER (target vs impostor) in cross-language beats cosine baseline, 95% speaker-bootstrap CI excludes 0 | drop H1 |
| G2 | Does transfer separate clones (H2)? | fused target-vs-clone EER at least 20% lower (relative) than the best baseline, CI excludes 0, across >= 2 generators and with accent control | drop H2 (the central bet) |
| G3 | Does reliability predict error (H3)? | error in the lowest-reliability tertile >= 1.5x the highest tertile | keep as plain abstention heuristic or drop |
| G4 | Is it calibrated and fair? | Cllr < 1, ECE < 0.05 on test; max per-pair EER gap <= 0.1 | fix or restrict claims |
| G5 | Does it survive a new generator? | leave-one-generator-out EER within 1.5x of in-distribution | report as limitation; do not claim robustness |

## Reporting
Report every gate, including failures. Use speaker-level bootstrap CIs (`metrics.bootstrap_ci`), per language pair, and
Cllr/Cllr_min alongside EER. State clearly that results hold only for the generators and languages tested.
