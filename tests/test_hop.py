import numpy as np

from sqin.opt.hop import _trial


def test_trial_returns_valid_or_flagged():
    s = 1.01
    xya = np.array([[(i + 0.5) * s, (j + 0.5) * s, 0.0] for i in range(3) for j in range(3)])
    ok, L, out = _trial((xya, 0, 0.01, 4))
    assert out.shape == xya.shape
    assert (not ok) or L < 3.1
