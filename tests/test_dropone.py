import numpy as np

from sqin.opt.dropone import scan


def test_drop_from_loose_grid():
    s = 1.01
    xya = np.array([[(i + 0.5) * s, (j + 0.5) * s, 0.0] for i in range(3) for j in range(3)])
    res = scan(xya, procs=1)
    assert res
    assert res[0][0] < 3 + 1e-6
    assert len(res[0][2]) == 8
