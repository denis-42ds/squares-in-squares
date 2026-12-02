"""Read-only: render best[n] to PNG (no extra deps) and print tilt statistics. Usage: python -m sqin.render N [N ...] [--out runs/plots] [--px 1200]"""
import argparse
import colorsys
import math
import struct
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

from . import store


def _png(path, img):
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def render(n, px, out):
    xya, _, src = store.load_best(n)
    a = np.asarray(xya, dtype=np.float64)
    ex = 0.5 * (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
    x0, y0 = (a[:, 0] - ex).min(), (a[:, 1] - ex).min()
    L = max((a[:, 0] + ex).max() - x0, (a[:, 1] + ex).max() - y0)
    s = px / L
    img = np.full((px, px, 3), 255, dtype=np.uint8)
    ang = a[:, 2] % (math.pi / 2)
    tilt = (ang > 1e-6) & (ang < math.pi / 2 - 1e-6)
    for (cx, cy, th), t, e, tl in zip(a, ang, ex, tilt):
        c, sn = math.cos(th), math.sin(th)
        i0, i1 = max(0, int((cx - e - x0) * s)), min(px, int((cx + e - x0) * s) + 2)
        j0, j1 = max(0, int((cy - e - y0) * s)), min(px, int((cy + e - y0) * s) + 2)
        X = (np.arange(i0, i1) + 0.5) / s + x0 - cx
        Y = (np.arange(j0, j1) + 0.5) / s + y0 - cy
        U = X[None, :] * c + Y[:, None] * sn
        V = -X[None, :] * sn + Y[:, None] * c
        col = [int(255 * v) for v in colorsys.hsv_to_rgb(t / (math.pi / 2), 0.85, 0.9)] if tl else [190, 190, 190]
        img[j0:j1, i0:i1][(np.abs(U) <= 0.47) & (np.abs(V) <= 0.47)] = col
    Path(out).mkdir(parents=True, exist_ok=True)
    _png(Path(out) / f"n{n:04d}.png", img)
    cnt = Counter(np.round(np.degrees(ang[tilt]), 1)).most_common(4)
    k = math.floor(L + 1e-9)
    box = "-"
    if tilt.any():
        bx = (a[tilt, 0].min() - x0) / L, (a[tilt, 0].max() - x0) / L
        by = (a[tilt, 1].min() - y0) / L, (a[tilt, 1].max() - y0) / L
        box = f"x[{bx[0]:.2f},{bx[1]:.2f}] y[{by[0]:.2f},{by[1]:.2f}]"
    print(f"n={n} L={L:.6f} f={L - k:.4f} d={n - k * k} tilted={int(tilt.sum())} angles={cnt} bbox={box} src={str(src)[:60]}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int, nargs="+")
    p.add_argument("--out", default="runs/plots")
    p.add_argument("--px", type=int, default=1200)
    a = p.parse_args(argv)
    for n in a.n:
        render(n, a.px, a.out)


if __name__ == "__main__":
    main()
