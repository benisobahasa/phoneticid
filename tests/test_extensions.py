import json

import numpy as np
import pytest

from phoneticid.anti_spoof import AASISTScorer, chunk_audio
from phoneticid.datasets import bilingual_report, manifest_from_directory, merge_manifests, write_manifest
from phoneticid.evaluate import run_evaluation, run_g0
from phoneticid.language_id import WindowedLID, assign_segment_languages, smooth_labels
from phoneticid.protocols import load_manifest
from phoneticid.pvp_baseline import PhonemeProfileBaseline
from phoneticid.synthetic import make_synthetic_corpus


def test_chunk_audio_shapes():
    assert chunk_audio(np.ones(1000)).shape == (1, 64600)
    assert chunk_audio(np.ones(64600)).shape == (1, 64600)
    assert chunk_audio(np.ones(64600 * 2 + 50000)).shape == (3, 64600)
    assert chunk_audio(np.ones(64600 * 2 + 100)).shape == (2, 64600)        # tiny trailing fragment dropped
    assert chunk_audio(np.ones(64600 * 20), max_chunks=4).shape == (4, 64600)
    with pytest.raises(ValueError):
        chunk_audio(np.array([]))


def test_aasist_scorer_fails_clearly(tmp_path):
    with pytest.raises((ImportError, FileNotFoundError)):
        AASISTScorer(tmp_path)


def test_language_id_assignment():
    assert smooth_labels(["id", "en", "id", "id"], 1) == ["id", "id", "id", "id"]
    wins = [(0, 2, "id"), (2, 4, "en")]
    langs = assign_segment_languages([0.1, 1.9, 2.1, 3.5, 9.0], [0.3, 2.0, 2.3, 3.9, 9.2], wins, "xx")
    assert langs == ["id", "id", "en", "en", "en"]
    assert assign_segment_languages([0.0], [1.0], [], "xx") == ["xx"]
    sr = 16000
    y = np.concatenate([np.full(4 * sr, 0.1), np.full(4 * sr, 0.9)]).astype(np.float32)
    lid = WindowedLID(lambda c, s: "id" if c.mean() < 0.5 else "en", win=2.0, hop=1.0, smooth=0)
    w = lid.windows(y, sr)
    assert w[0][2] == "id" and w[-1][2] == "en"


def test_manifest_from_directory_and_report(tmp_path):
    import soundfile as sf

    for spk in ("a", "b", "c"):
        for lang in ("id", "en"):
            d = tmp_path / spk / lang
            d.mkdir(parents=True)
            for k in range(2):
                sf.write(d / f"u{k}_s{k}.wav", np.zeros(1600, dtype="float32"), 16000)
    sf.write(tmp_path / "ignore.wav", np.zeros(10, dtype="float32"), 16000)          # too shallow: skipped
    rows = manifest_from_directory(tmp_path, session_regex=r"_(s\d)\.wav")
    assert len(rows) == 12 and {r["speaker_id"] for r in rows} == {"a", "b", "c"}
    assert {r["session_id"] for r in rows} == {"s0", "s1"}
    out = tmp_path / "m.csv"
    write_manifest(rows, out)
    assert len(load_manifest(out)) == 12
    rep = bilingual_report(rows, min_speakers=3)
    assert rep["speakers_by_number_of_languages"] == {2: 3}
    assert rep["pairs_with_at_least_3_speakers"] == {"en:id": 3, "id:en": 3}
    with pytest.raises(ValueError):
        merge_manifests(rows, rows)
    swapped = manifest_from_directory(tmp_path, layout="language/speaker")
    assert {r["speaker_id"] for r in swapped} == {"id", "en"}


@pytest.mark.parametrize("language_aware", [False, True])
def test_phoneme_profile_baseline_same_language(language_aware):
    segs, _ = make_synthetic_corpus(n_speakers=30, n_seg=150, seed=1, with_spoof=False)
    bg = [s for s in segs if int(s.speaker_id[3:]) < 15]
    b = PhonemeProfileBaseline(language_aware=language_aware, n_components=8).fit(bg)
    by = {}
    for s in segs:
        if s.language == "id" and int(s.speaker_id[3:]) >= 15:
            by.setdefault(s.speaker_id, []).append(s)
    spk = sorted(by)
    gen, imp = [], []
    for i, sp in enumerate(spk):
        model = b.enroll(by[sp][:2])
        gen.append(b.score(model, by[sp][3]))
        imp.append(b.score(model, by[spk[(i + 1) % len(spk)]][3]))
    assert np.mean(gen) > np.mean(imp)


def test_g0_and_external_scores_plumbing():
    segs, rows = make_synthetic_corpus(n_speakers=70, n_seg=120, seed=3)
    oracle = {r["utt_id"]: (1.0 if r["label"] == "bonafide" else 0.0) + np.random.default_rng(0).normal(0, 0.1)
              for r in rows}
    res = run_evaluation(segs, rows, "id", "en", seed=3, external={"oracle": oracle})
    assert {"pvp_style", "phoneme_offset", "external:oracle"} <= set(res["systems"])
    assert res["systems"]["external:oracle"]["synthetic"]["eer"] < 0.1
    g = run_g0(segs, rows, "id", "en", seed=3)
    assert isinstance(g["gap_exists"], bool) and g["strongest_same_language_baseline"] in g["baselines"]
    assert g["reading"].startswith("G0")


def test_cli_end_to_end_with_wav_files(tmp_path, capsys):
    import soundfile as sf

    from phoneticid.cli import main

    rng = np.random.default_rng(0)
    t = np.arange(32000) / 16000

    def wav(path, f0, noise):
        y = 0.3 * np.sin(2 * np.pi * f0 * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t)) + noise * rng.normal(size=t.size)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, y.astype("float32"), 16000)

    real, fake = tmp_path / "real", tmp_path / "fake"
    for s in range(24):
        f0 = rng.uniform(100, 220)
        for lang, mult in (("id", 1.0), ("en", 1.05)):
            for u in range(3):
                wav(real / f"s{s:02d}" / lang / f"u{u}.wav", f0 * mult, 0.05)
        for k in range(2):
            wav(fake / f"s{s:02d}" / "en" / f"c{k}.wav", f0, 0.08)
    m = tmp_path / "m.csv"
    main(["manifest", "--root", str(real), "--out", str(m)])
    main(["manifest", "--root", str(fake), "--label", "spoof", "--generator", "toy", "--out", str(m), "--append"])
    main(["report", "--manifest", str(m), "--min-speakers", "10"])
    assert '"n_speakers": 24' in capsys.readouterr().out
    cache = tmp_path / "cache"
    main(["extract", "--manifest", str(m), "--out", str(cache)])
    assert len(list(cache.glob("*.npz"))) == 24 * 6 + 48
    main(["evaluate", "--manifest", str(m), "--cache", str(cache), "--pairs", "id:en", "--out", str(tmp_path / "res")])
    res = json.loads((tmp_path / "res" / "results_id_en.json").read_text())
    assert "fused" in res["systems"]
    main(["g0", "--manifest", str(m), "--cache", str(cache), "--pair", "id:en", "--out", str(tmp_path / "res")])
    assert (tmp_path / "res" / "g0_id_en.json").exists()
    model = tmp_path / "model.joblib"
    main(["fit", "--manifest", str(m), "--cache", str(cache), "--pair", "id:en", "--out", str(model)])
    capsys.readouterr()
    main(["verify", "--model", str(model), "--enroll", str(real / "s00/id/u0.wav"), str(real / "s00/id/u1.wav"),
          "--test", str(real / "s00/en/u2.wav")])
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] in {"consistent", "suspicious_synthetic", "identity_mismatch", "inconclusive"}
    assert "reliability" in out and "features" in out
