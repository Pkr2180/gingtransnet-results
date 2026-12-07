"""Hand-computed fixtures for v4 code. Values below were worked out on paper, not by the code."""
import numpy as np
import pytest

from analyse_v4 import metrics


def coral_probs(g):          # same body as gingtransnet_v4.coral_probs (module needs modal at import)
    import re, pathlib
    src = pathlib.Path(__file__).with_name("gingtransnet_v4.py").read_text(encoding="utf-8")
    body = re.search(r"def coral_probs.*?\n\n\n", src, re.S).group(0)
    ns = {"np": np}
    exec(body, ns)
    return ns["coral_probs"](g)


def test_coral_known_case():
    # P(y>0..3) = .9,.6,.3,.1 -> classes .1,.3,.3,.2,.1
    p = coral_probs(np.array([[.9, .6, .3, .1]]))
    assert np.allclose(p, [[.1, .3, .3, .2, .1]], atol=1e-6)


def test_coral_nonmonotone_repaired_and_normalised():
    p = coral_probs(np.array([[.2, .7, .1, .5]]))      # violates monotonicity
    assert np.isclose(p.sum(), 1) and (p >= 0).all()


def test_qwk_hand_case():
    # 5 rows; one-grade error on 1 of 5; weights (i-j)^2/16.  Verified on paper below.
    y = np.array([0, 1, 2, 3, 4])
    P = np.eye(5)[[0, 1, 2, 3, 4]]
    assert metrics(y, P)["qwk"] == pytest.approx(1.0)
    P2 = np.eye(5)[[0, 1, 2, 4, 4]]                      # one off-by-one
    m = metrics(y, P2)
    assert m["mae"] == pytest.approx(0.2) and m["acc"] == pytest.approx(0.8)
    assert m["within1"] == pytest.approx(1.0) and m["mgi0_recall"] == pytest.approx(1.0)
    assert 0.95 < m["qwk"] < 1.0


def test_rejects_wrong_input():
    with pytest.raises(Exception):
        metrics(np.array([0, 1]), np.ones((3, 5)) / 5)    # row mismatch must fail


def test_qwk_fast_matches_sklearn():
    from sklearn.metrics import cohen_kappa_score
    from analyse_v4 import qwk_fast
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 500)
    p = np.clip(y + rng.integers(-1, 2, 500), 0, 4)
    assert qwk_fast(y, p) == pytest.approx(cohen_kappa_score(y, p, weights="quadratic"), abs=1e-12)
