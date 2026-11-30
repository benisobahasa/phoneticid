"""Command line interface.

  phoneticid demo                      synthetic plumbing demo
  phoneticid manifest / report         build a manifest from folders; count bilingual speakers and clones
  phoneticid extract                   audio -> per-utterance segment caches
  phoneticid score-aasist              AASIST bona-fide scores for every utterance (needs torch + AASIST clone)
  phoneticid evaluate                  benchmark: baselines vs pipeline
  phoneticid g0                        gate G0: do baselines degrade across languages?
  phoneticid fit / verify              save a fitted pipeline; check one test recording against enrolment audio
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

EXTRACT_KEYS = ("aligner", "features", "ssl_model", "ctc_model", "layer", "lid")


def _extractors(a, rows=None, textgrid_dir=None):
    from .alignment import CTCAligner, TextGridAligner, UniformAligner
    from .language_id import SpeechBrainVoxLingua, WindowedLID
    from .segments import AcousticEmbedder, SSLEmbedder

    if a.aligner == "textgrid":
        if rows is not None:
            aligner = TextGridAligner({r["utt_id"]: r["textgrid"] for r in rows})
        elif textgrid_dir:
            aligner = TextGridAligner(textgrid_dir)
        else:
            raise SystemExit("aligner 'textgrid' needs --textgrid-dir (or a manifest with a textgrid column)")
    elif a.aligner == "ctc":
        from .ssl_features import CTCPhoneRecognizer

        aligner = CTCAligner(CTCPhoneRecognizer(a.ctc_model))
    else:
        aligner = UniformAligner()
    if a.features == "ssl":
        from .ssl_features import SSLEncoder

        embedder = SSLEmbedder(SSLEncoder(a.ssl_model, a.layer))
    else:
        embedder = AcousticEmbedder()
    lid = WindowedLID(SpeechBrainVoxLingua()) if getattr(a, "lid", "none") == "voxlingua" else None
    return aligner, embedder, lid


def _print_summary(res):
    print(f"pair {res['enroll_lang']}->{res['test_lang']}  speakers {res['n_speakers']}  trials {res.get('n_trials')}")
    print(f"{'system':24s} {'task':10s} {'EER':>6s} {'95% CI':>16s} {'Cllr_min':>9s}")
    for name, tasks in res["systems"].items():
        if "error" in tasks:
            print(f"{name:24s} {tasks['error']}")
            continue
        for t, r in tasks.items():
            lo, hi = r["eer_ci95"]
            print(f"{name:24s} {t:10s} {r['eer']:6.3f} [{lo:5.3f},{hi:5.3f}] {r['cllr_min']:9.3f}")
    print("\nreliability vs error:", json.dumps(res["reliability_vs_error"]))


def _load_cache(a, rows):
    from .types import SegmentSet

    cache = Path(a.cache)
    return [SegmentSet.load(cache / f"{r['utt_id']}.npz") for r in rows if (cache / f"{r['utt_id']}.npz").exists()]


def _load_externals(specs):
    from .baselines import load_external_scores

    out = {}
    for spec in specs or []:
        name, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"--external expects name=path.csv, got {spec!r}")
        out[name] = load_external_scores(path)
    return out


def _cmd_demo(a):
    from .evaluate import run_evaluation
    from .synthetic import make_synthetic_corpus

    segs, rows = make_synthetic_corpus(n_speakers=a.speakers, n_seg=a.segments, seed=a.seed)
    res = run_evaluation(segs, rows, "id", "en", seed=a.seed)
    print("SYNTHETIC DEMO - encodes the hypothesis by construction; checks plumbing only.\n")
    _print_summary(res)


def _cmd_manifest(a):
    from .datasets import manifest_from_directory, merge_manifests, write_manifest
    from .protocols import load_manifest

    rows = manifest_from_directory(a.root, a.layout, a.label, a.generator, a.consent, a.session_regex)
    if a.append and Path(a.out).exists():
        rows = merge_manifests(load_manifest(a.out), rows)
    write_manifest(rows, a.out)
    print(f"wrote {len(rows)} rows to {a.out}")


def _cmd_report(a):
    from .datasets import bilingual_report
    from .protocols import load_manifest

    print(json.dumps(bilingual_report(load_manifest(a.manifest), a.min_speakers), indent=2))


def _cmd_extract(a):
    from .protocols import load_manifest
    from .segments import build_segment_set

    rows = load_manifest(a.manifest)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    aligner, embedder, lid = _extractors(a, rows=rows)
    for i, r in enumerate(rows):
        dest = out / f"{r['utt_id']}.npz"
        if dest.exists() and not a.overwrite:
            continue
        s = build_segment_set(r["path"], r["utt_id"], r["speaker_id"], r["language"], r["session_id"],
                              r["label"], aligner, embedder, lid=lid)
        s.save(dest)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(rows)}")


def _cmd_score_aasist(a):
    from .anti_spoof import AASISTScorer
    from .protocols import load_manifest

    n = AASISTScorer(a.repo, a.config, a.weights).score_manifest(load_manifest(a.manifest), a.out)
    print(f"scored {n} utterances -> {a.out}")


def _cmd_evaluate(a):
    from .decision import PipelineConfig
    from .evaluate import run_evaluation
    from .protocols import load_manifest

    rows = load_manifest(a.manifest)
    segs = _load_cache(a, rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = PipelineConfig(level=a.level, n_components=a.components, seed=a.seed)
    ext = _load_externals(a.external)
    for pair in a.pairs:
        la, lb = pair.split(":")
        res = run_evaluation(segs, rows, la, lb, cfg, seed=a.seed, external=ext)
        (out / f"results_{la}_{lb}.json").write_text(json.dumps(res, indent=2, default=str))
        _print_summary(res)


def _cmd_g0(a):
    from .decision import PipelineConfig
    from .evaluate import run_g0
    from .protocols import load_manifest

    rows = load_manifest(a.manifest)
    segs = _load_cache(a, rows)
    la, lb = a.pair.split(":")
    g = run_g0(segs, rows, la, lb, PipelineConfig(level=a.level, n_components=a.components, seed=a.seed),
               seed=a.seed, external=_load_externals(a.external), ratio_threshold=a.ratio, min_cross_eer=a.min_eer)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"g0_{la}_{lb}.json").write_text(json.dumps(g, indent=2, default=str))
    print(f"G0 {g['pair']}  (target-vs-clone EER; same-language vs cross-language)")
    for k, v in g["baselines"].items():
        print(f"  {k:22s} same {v['eer_same_language']:.3f}  cross {v['eer_cross_language']:.3f}  x{v['ratio']:.1f}")
    for k, v in g["external_eer_on_target_language_clones"].items():
        print(f"  external:{k:14s} EER on {lb} clones {v:.3f}")
    print("\n" + g["reading"])


def _cmd_fit(a):
    import joblib

    from . import __version__
    from .decision import PipelineConfig
    from .evaluate import fit_pipeline
    from .protocols import load_manifest

    rows = load_manifest(a.manifest)
    segs = _load_cache(a, rows)
    la, lb = a.pair.split(":")
    fp = fit_pipeline(segs, rows, la, lb, PipelineConfig(level=a.level, n_components=a.components, seed=a.seed),
                      seed=a.seed)
    pipe = fp["pipeline"]
    pipe._cache.clear()
    bundle = {"pipeline": pipe, "pair": (la, lb), "split": fp["split"], "version": __version__,
              "extract": {k: getattr(a, k) for k in EXTRACT_KEYS}}
    joblib.dump(bundle, a.out)
    print(f"saved {a.out}  (pair {a.pair}; speakers per split { {k: len(v) for k, v in fp['split'].items()} })")


def _cmd_verify(a):
    import joblib

    from .decision import decision_to_dict
    from .segments import build_segment_set

    bundle = joblib.load(a.model)
    pipe = bundle["pipeline"]
    pipe._cache.clear()
    la, lb = bundle["pair"]
    la, lb = a.enroll_lang or la, a.test_lang or lb
    aligner, embedder, lid = _extractors(SimpleNamespace(**bundle["extract"]), textgrid_dir=a.textgrid_dir)
    enroll = [build_segment_set(p, f"verify_enroll_{i}", "claimed", la, "s0", "bonafide", aligner, embedder, lid=lid)
              for i, p in enumerate(a.enroll)]
    test = build_segment_set(a.test, "verify_test", "claimed", lb, "s1", "bonafide", aligner, embedder, lid=lid)
    d = pipe.verify(enroll, test)
    print(json.dumps(decision_to_dict(d), indent=2))


def _add_extract_args(p):
    p.add_argument("--aligner", choices=["textgrid", "ctc", "uniform"], default="uniform")
    p.add_argument("--features", choices=["acoustic", "ssl"], default="acoustic")
    p.add_argument("--ssl-model", default="facebook/wav2vec2-xls-r-300m")
    p.add_argument("--ctc-model", default="facebook/wav2vec2-xlsr-53-espeak-cv-ft")
    p.add_argument("--layer", type=int, default=12)
    p.add_argument("--lid", choices=["none", "voxlingua"], default="none",
                   help="segment-level language ID for code-switched audio (needs speechbrain)")


def _add_eval_args(p, pair_multi=False):
    p.add_argument("--manifest", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--level", type=int, default=1)
    p.add_argument("--components", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--external", action="append", metavar="NAME=CSV",
                   help="scores from another detector (utt_id,score); repeatable")


def main(argv=None):
    p = argparse.ArgumentParser(prog="phoneticid")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="synthetic plumbing demo")
    d.add_argument("--speakers", type=int, default=80)
    d.add_argument("--segments", type=int, default=200)
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(fn=_cmd_demo)

    m = sub.add_parser("manifest", help="build a manifest from a folder of audio")
    m.add_argument("--root", required=True)
    m.add_argument("--layout", choices=["speaker/language", "language/speaker"], default="speaker/language")
    m.add_argument("--label", choices=["bonafide", "spoof"], default="bonafide")
    m.add_argument("--generator", default="")
    m.add_argument("--consent", default="")
    m.add_argument("--session-regex", default=None, help="regex with one group applied to the file name")
    m.add_argument("--out", required=True)
    m.add_argument("--append", action="store_true", help="merge into an existing manifest")
    m.set_defaults(fn=_cmd_manifest)

    r = sub.add_parser("report", help="how much bilingual data do I have?")
    r.add_argument("--manifest", required=True)
    r.add_argument("--min-speakers", type=int, default=20)
    r.set_defaults(fn=_cmd_report)

    e = sub.add_parser("extract", help="manifest -> per-utterance segment caches")
    e.add_argument("--manifest", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--overwrite", action="store_true")
    _add_extract_args(e)
    e.set_defaults(fn=_cmd_extract)

    s = sub.add_parser("score-aasist", help="AASIST scores for every utterance in a manifest")
    s.add_argument("--repo", required=True, help="path to a clone of github.com/clovaai/aasist")
    s.add_argument("--manifest", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--config", default="config/AASIST.conf")
    s.add_argument("--weights", default=None)
    s.set_defaults(fn=_cmd_score_aasist)

    v = sub.add_parser("evaluate", help="run the enrol-A/test-B benchmark")
    _add_eval_args(v)
    v.add_argument("--pairs", nargs="+", required=True, help="e.g. id:en en:id")
    v.add_argument("--out", default="results")
    v.set_defaults(fn=_cmd_evaluate)

    g = sub.add_parser("g0", help="gate G0: do baselines degrade across languages?")
    _add_eval_args(g)
    g.add_argument("--pair", required=True, help="enrol:test, e.g. id:en")
    g.add_argument("--ratio", type=float, default=2.0)
    g.add_argument("--min-eer", type=float, default=0.05)
    g.add_argument("--out", default="results")
    g.set_defaults(fn=_cmd_g0)

    f = sub.add_parser("fit", help="fit and save a pipeline for one language pair")
    _add_eval_args(f)
    _add_extract_args(f)
    f.add_argument("--pair", required=True)
    f.add_argument("--out", required=True, help="model file, e.g. model.joblib")
    f.set_defaults(fn=_cmd_fit)

    w = sub.add_parser("verify", help="check one test recording against enrolment recordings")
    w.add_argument("--model", required=True)
    w.add_argument("--enroll", nargs="+", required=True, help="enrolment audio files")
    w.add_argument("--test", required=True)
    w.add_argument("--enroll-lang", default=None)
    w.add_argument("--test-lang", default=None)
    w.add_argument("--textgrid-dir", default=None)
    w.set_defaults(fn=_cmd_verify)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
