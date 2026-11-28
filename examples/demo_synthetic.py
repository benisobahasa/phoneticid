"""Run the synthetic plumbing demo and show one verdict with explanation."""
from phoneticid import IntegrityPipeline, PipelineConfig
from phoneticid.evaluate import run_evaluation  # noqa: F401
from phoneticid.protocols import build_trials, speaker_independent_split
from phoneticid.synthetic import make_synthetic_corpus

segs, rows = make_synthetic_corpus(n_speakers=80, n_seg=200, seed=0)
by_id = {s.utt_id: s for s in segs}
bona = [r for r in rows if r["label"] == "bonafide"]
spk = sorted({r["speaker_id"] for r in bona})
split = speaker_independent_split(spk, seed=0)
bg = [by_id[r["utt_id"]] for r in bona if r["speaker_id"] in set(split["background"])]
pipe = IntegrityPipeline(PipelineConfig()).fit_background(bg, pairs=[("id", "en")])

dev = build_trials(rows, "id", "en", split["dev"], seed=0)
feats = [pipe.trial_features([by_id[i] for i in t.enroll_ids], by_id[t.test_id]) for t in dev]
pipe.fit_calibration(feats, [t.kind for t in dev])

test = build_trials(rows, "id", "en", split["test"], seed=0)
for kind in ("target", "spoof", "nontarget"):
    t = next(t for t in test if t.kind == kind)
    d = pipe.verify([by_id[i] for i in t.enroll_ids], by_id[t.test_id])
    print(f"{kind:10s} -> {d.verdict:22s} llr_id={d.llr_identity:+.1f} llr_synth={d.llr_synthetic:+.1f} "
          f"reliability={d.reliability:.2f} top_classes={[c for c, _ in d.top_classes[:3]]}")
