import os

import numpy as np
import pytest

from sqin.opt.lp_polish import extent, lp_polish, perturb


def test_loose_grid_compresses():
    k, s = 3, 1.01
    xya = np.array([[(i + 0.5) * s, (j + 0.5) * s, 0.0] for i in range(k) for j in range(k)])
    _out, info = lp_polish(xya)
    assert info["ok"], str(info)
    assert info["L"] < 3 + 1e-9


TOL = {100: 1e-9, 234: 2e-4, 491: 5e-5, 740: 1e-6, 864: 5e-5}


@pytest.mark.parametrize("n", [100, 234, 491, 740, 864])
def test_perturb_and_return(n):
    if n >= 491 and not os.environ.get("SQIN_SLOW"):
        pytest.skip("set SQIN_SLOW=1")
    from sqin.store import load_best
    try:
        xya0, _, _ = load_best(n)
    except FileNotFoundError:
        pytest.skip("no best file")
    xya0 = np.asarray(xya0, float)
    _out, info = lp_polish(perturb(xya0, 1e-3, seed=n))
    assert info["ok"], str(info)
    assert abs(info["L"] - extent(xya0)) <= TOL[n], info
