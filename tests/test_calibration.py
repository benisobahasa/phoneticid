import numpy as np

from phoneticid.calibration import LRCalibrator, cllr, cllr_min, ece, eer


def test_cllr_reference_values():
    z = np.zeros(100)
    assert abs(cllr(z, z) - 1.0) < 1e-9                 # uninformative system
    assert cllr(np.full(100, 10.0), np.full(100, -10.0)) < 1e-3
    assert cllr(np.full(100, -5.0), np.full(100, 5.0)) > 3  # confidently wrong


def test_cllr_min_leq_cllr_and_eer():
    rng = np.random.default_rng(0)
    a, b = rng.normal(1.5, 1, 500), rng.normal(-1.5, 1, 500)
    assert cllr_min(a, b) <= cllr(a * 3, b * 3) + 1e-9   # overconfident scores: min <= actual
    assert 0.0 <= eer(a, b) < 0.1
    assert abs(eer(rng.normal(0, 1, 2000), rng.normal(0, 1, 2000)) - 0.5) < 0.05


def test_calibrator_is_calibrated_and_fuses():
    rng = np.random.default_rng(1)
    X1 = rng.normal([1.0, 0.0], 1.0, size=(800, 2))
    X2 = rng.normal([-1.0, 0.0], 1.0, size=(800, 2))
    cal = LRCalibrator().fit(X1, X2)
    l1, l2 = cal.llr(X1), cal.llr(X2)
    assert cllr(l1, l2) < 1.0
    assert ece(l1, l2) < 0.05
    # noise column must receive little weight
    w = np.abs(cal.clf.coef_[0])
    assert w[0] > 3 * w[1]
