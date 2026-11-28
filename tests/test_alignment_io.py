import numpy as np

from phoneticid.alignment import UniformAligner, parse_textgrid
from phoneticid.types import SegmentSet

TG = '''File type = "ooTextFile"
Object class = "TextGrid"
xmin = 0
xmax = 1.0
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 1.0
        intervals: size = 1
        intervals [1]:
            xmin = 0
            xmax = 1.0
            text = "sa"
    item [2]:
        class = "IntervalTier"
        name = "phones"
        xmin = 0
        xmax = 1.0
        intervals: size = 3
        intervals [1]:
            xmin = 0
            xmax = 0.1
            text = ""
        intervals [2]:
            xmin = 0.1
            xmax = 0.5
            text = "s"
        intervals [3]:
            xmin = 0.5
            xmax = 1.0
            text = "a"
'''


def test_textgrid_parse():
    t = parse_textgrid(TG)
    assert set(t) == {"words", "phones"}
    assert t["phones"][1] == (0.1, 0.5, "s")
    assert len(t["phones"]) == 3


def test_uniform_aligner():
    ivs = UniformAligner(0.2)("u", np.zeros(16000), 16000)
    assert len(ivs) == 5 and ivs[0].phone == "<all>"


def test_segmentset_roundtrip(tmp_path):
    s = SegmentSet("u1", "spk", "id", "s0", "bonafide", np.random.randn(4, 3).astype(np.float32),
                   np.arange(4, dtype=np.float32), np.arange(4, dtype=np.float32) + 1, ["s", "a", "m", "i"],
                   seg_lang=["id", "id", "en", "en"], meta={"k": 1})
    s.save(tmp_path / "u1.npz")
    r = SegmentSet.load(tmp_path / "u1.npz")
    assert r.phones == s.phones and r.seg_lang == s.seg_lang and r.meta == {"k": 1}
    assert np.allclose(r.X, s.X)
    assert len(r.subset([0, 2])) == 2
