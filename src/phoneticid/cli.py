"""Command line interface:  phoneticid {demo,extract,evaluate}."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _cmd_demo(a):
    from .evaluate import run_evaluation
    from .synthetic import make_synthetic_corpus

    segs, rows = make_synthetic_corpus(n_speakers=a.speakers, n_seg=a.segments, seed=a.seed)
    res = run_evaluation(segs, rows, "id", "en", seed=a.seed)
    print("SYNTHETIC DEMO - encodes the hypothesis by construction; checks plumbing only.\n")
    _print_summary(res)


def _print_summary(res):
    print(f"pair {res['enroll_lang']}->{res['test_lang']}  speakers {res['n_speakers']}")
    print(f"{'system':22s} {'task':10s} {'EER':>6s} {'95% CI':>16s} {'Cllr_min':>9s}")
    for name, tasks in res["systems"].items():
        for t, r in tasks.items():
            lo, hi = r["eer_ci95"]
            print(f"{name:22s} {t:10s} {r['eer']:6.3f} [{lo:5.3f},{hi:5.3f}] {r['cllr_min']:9.3f}")
    print("\nreliability vs error:", json.dumps(res["reliability_vs_error"]))


def _cmd_extract(a):
    from .alignment import CTCAligner, TextGridAligner, UniformAligner
    from .protocols import load_manifest
    from .segments import AcousticEmbedder, SSLEmbedder, build_segment_set

    rows = load_manifest(a.manifest)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.aligner == "textgrid":
        aligner = TextGridAligner({r["utt_id"]: r["textgrid"] for r in rows})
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
    for i, r in enumerate(rows):
        dest = out / f"{r['utt_id']}.npz"
        if dest.exists() and not a.overwrite:
            continue
        s = build_segment_set(r["path"], r["utt_id"], r["speaker_id"], r["language"], r["session_id"],
                              r["label"], aligner, embedder)
        s.save(dest)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(rows)}")


def _cmd_evaluate(a):
    from .decision import PipelineConfig
    from .evaluate import run_evaluation
    from .protocols import load_manifest
    from .types import SegmentSet

    rows = load_manifest(a.manifest)
    cache = Path(a.cache)
    segs = [SegmentSet.load(cache / f"{r['utt_id']}.npz") for r in rows if (cache / f"{r['utt_id']}.npz").exists()]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = PipelineConfig(level=a.level, n_components=a.components, seed=a.seed)
    for pair in a.pairs:
        la, lb = pair.split(":")
        res = run_evaluation(segs, rows, la, lb, cfg, seed=a.seed)
        (out / f"results_{la}_{lb}.json").write_text(json.dumps(res, indent=2, default=str))
        _print_summary(res)


def main(argv=None):
    p = argparse.ArgumentParser(prog="phoneticid")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run the synthetic plumbing demo")
    d.add_argument("--speakers", type=int, default=80)
    d.add_argument("--segments", type=int, default=200)
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(fn=_cmd_demo)

    e = sub.add_parser("extract", help="manifest -> per-utterance segment caches")
    e.add_argument("--manifest", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--aligner", choices=["textgrid", "ctc", "uniform"], default="uniform")
    e.add_argument("--features", choices=["acoustic", "ssl"], default="acoustic")
    e.add_argument("--ssl-model", default="facebook/wav2vec2-xls-r-300m")
    e.add_argument("--ctc-model", default="facebook/wav2vec2-xlsr-53-espeak-cv-ft")
    e.add_argument("--layer", type=int, default=12)
    e.add_argument("--overwrite", action="store_true")
    e.set_defaults(fn=_cmd_extract)

    v = sub.add_parser("evaluate", help="run the enrol-A/test-B benchmark")
    v.add_argument("--manifest", required=True)
    v.add_argument("--cache", required=True)
    v.add_argument("--pairs", nargs="+", required=True, help="e.g. id:en en:id")
    v.add_argument("--out", default="results")
    v.add_argument("--level", type=int, default=1)
    v.add_argument("--components", type=int, default=16)
    v.add_argument("--seed", type=int, default=0)
    v.set_defaults(fn=_cmd_evaluate)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
