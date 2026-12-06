"""LP contact polish: minimise container side L over a linearised SAT model."""
import argparse
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from sqin.validate import SEP_EPS, fast_check

H = 0.5
SQ2 = float(np.sqrt(2.0))
SGN = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
TARGET = 3 * SEP_EPS
FEAS = 1.5 * SEP_EPS
KAP_PAIR = 6.0
KAP_WALL = 0.5
BIG = 6.5


def _fc(xya):
    out = fast_check(xya)
    if isinstance(out, tuple):
        out = out[0]
    return bool(out)


def _frames(xya):
    c, s = np.cos(xya[:, 2]), np.sin(xya[:, 2])
    return np.stack([c, s], 1), np.stack([-s, c], 1)


def _corners(xya):
    c = np.cos(xya[:, 2])[:, None]
    s = np.sin(xya[:, 2])[:, None]
    cx = xya[:, 0:1] + H * (SGN[:, 0] * c - SGN[:, 1] * s)
    cy = xya[:, 1:2] + H * (SGN[:, 0] * s + SGN[:, 1] * c)
    return cx, cy


def extent(xya):
    cx, cy = _corners(xya)
    return float(max(np.ptp(cx), np.ptp(cy)))


def _near_pairs(xya, rad):
    p = xya[:, :2]
    d2 = ((p[:, None, :] - p[None, :, :]) ** 2).sum(-1)
    return np.nonzero(np.triu(d2 < rad * rad, 1))


def pair_gaps(xya, I, J):
    u, v = _frames(xya)
    d = xya[J, :2] - xya[I, :2]
    out = np.empty((len(I), 4))
    for k in range(4):
        own, oth = (I, J) if k < 2 else (J, I)
        a = (u if k % 2 == 0 else v)[own]
        out[:, k] = (np.abs((a * d).sum(1)) - H
                     - H * (np.abs((a * u[oth]).sum(1)) + np.abs((a * v[oth]).sum(1))))
    return out


def min_gap(xya):
    I, J = _near_pairs(xya, SQ2 + 1e-6)
    if len(I) == 0:
        return float("inf")
    return float(pair_gaps(xya, I, J).max(1).min())


def _pair_rows(xya, I, J, r, kap, wcol):
    empty = (np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0))
    if len(I) == 0:
        return empty
    u, v = _frames(xya)
    d = xya[J, :2] - xya[I, :2]
    k = pair_gaps(xya, I, J).argmax(1)
    own_i = k < 2
    p = np.where(own_i, I, J)
    q = np.where(own_i, J, I)
    a = np.where((k % 2 == 0)[:, None], u[p], v[p])
    pa = np.stack([-a[:, 1], a[:, 0]], 1)
    uo, vo = u[q], v[q]
    ad = (a * d).sum(1)
    s0 = np.where(ad >= 0, 1.0, -1.0)
    t1 = (a * uo).sum(1)
    t2 = (a * vo).sum(1)
    pad_ = (pa * d).sum(1)
    pau = (pa * uo).sum(1)
    pav = (pa * vo).sum(1)
    kink = 3 * r + 1e-9
    R, C, V, B = [], [], [], []
    row = 0
    for s1 in (1.0, -1.0):
        for s2 in (1.0, -1.0):
            keep = ((np.abs(t1) < kink) | (np.sign(t1) == s1)) & \
                   ((np.abs(t2) < kink) | (np.sign(t2) == s2))
            g0 = s0 * ad - H - H * (s1 * t1 + s2 * t2)
            b = (g0 - TARGET - kap * KAP_PAIR * r * r) / r
            keep &= b < BIG
            idx = np.nonzero(keep)[0]
            m = len(idx)
            if not m:
                continue
            ii, jj, pp, qq = I[idx], J[idx], p[idx], q[idx]
            sa = s0[idx, None] * a[idx]
            rr = row + np.arange(m)
            row += m
            for comp in (0, 1):
                R += [rr, rr]
                C += [3 * ii + comp, 3 * jj + comp]
                V += [sa[:, comp], -sa[:, comp]]
            dthp = s0[idx] * pad_[idx] - H * (s1 * pau[idx] + s2 * pav[idx])
            dthq = -H * (s1 * t2[idx] - s2 * t1[idx])
            R += [rr, rr]
            C += [3 * pp + 2, 3 * qq + 2]
            V += [-dthp, -dthq]
            if wcol is not None:
                R.append(rr)
                C.append(np.full(m, wcol))
                V.append(np.full(m, -1.0))
            B.append(b[idx])
    if not B:
        return empty
    return (np.concatenate(R), np.concatenate(C), np.concatenate(V), np.concatenate(B))


def _wall_rows(cc, dc, Lc, r, row0, n, kap):
    R, C, V, B = [], [], [], []
    row = row0
    margin = 5 * r
    for coord in (0, 1):
        for upper in (False, True):
            sel = cc[coord] > Lc - margin if upper else cc[coord] < margin
            ii, kk = np.nonzero(sel)
            m = len(ii)
            if not m:
                continue
            rr = row + np.arange(m)
            row += m
            sg = 1.0 if upper else -1.0
            R += [rr, rr]
            C += [3 * ii + coord, 3 * ii + 2]
            V += [np.full(m, sg), sg * dc[coord][ii, kk]]
            if upper:
                R.append(rr)
                C.append(np.full(m, 3 * n))
                V.append(np.full(m, -1.0))
                B.append((Lc - cc[coord][ii, kk] - kap * KAP_WALL * r * r) / r)
            else:
                B.append((cc[coord][ii, kk] - kap * KAP_WALL * r * r) / r)
    return (np.concatenate(R), np.concatenate(C), np.concatenate(V), np.concatenate(B))


_LAST = {}


def _lp_step(xya, r, ell_hi, kap, elastic):
    n = len(xya)
    I, J = _near_pairs(xya, SQ2 + 2 * SQ2 * r + 1e-6)
    cx, cy = _corners(xya)
    ox, oy = cx.min(), cy.min()
    Lc = max(cx.max() - ox, cy.max() - oy)
    c = np.cos(xya[:, 2])[:, None]
    s = np.sin(xya[:, 2])[:, None]
    dcx = H * (-SGN[:, 0] * s - SGN[:, 1] * c)
    dcy = H * (SGN[:, 0] * c - SGN[:, 1] * s)
#    kk = 0.0 if elastic else kap
    kk = kap
    pr, pc, pv, pb = _pair_rows(xya, I, J, r, kk, 3 * n + 1 if elastic else None)
    wr, wc, wv, wb = _wall_rows((cx - ox, cy - oy), (dcx, dcy), Lc, r, len(pb), n, kk)
    A = coo_matrix((np.concatenate([pv, wv]),
                    (np.concatenate([pr, wr]), np.concatenate([pc, wc]))),
                   shape=(len(pb) + len(wb), 3 * n + 2)).tocsr()
    b = np.concatenate([pb, wb])
    cost = np.zeros(3 * n + 2)
    cost[3 * n] = 1e-3 if elastic else 1.0
    if elastic:
        cost[3 * n + 1] = 1.0
    bounds = [(-1.0, 1.0)] * (3 * n) + [(-2.5, ell_hi), (0.0, 1e3 if elastic else 0.0)]
    res = linprog(cost, A_ub=A, b_ub=b, bounds=bounds, method="highs",
                  options={"primal_feasibility_tolerance": 1e-10,
                           "dual_feasibility_tolerance": 1e-10})
    if res.status != 0:
        _LAST["msg"] = f"{res.status} {res.message}"
        return None
    u = res.x[:3 * n].reshape(n, 3)
    new = xya.copy()
    new += r * u
    return new, float(res.x[3 * n]), float(res.x[3 * n + 1])


def lp_polish(xya, r0=2e-3, r_min=1e-9, r_max=1e-2, max_iter=300, kap0=1.0,
              verbose=False):
    t0 = time.time()
    xya = np.array(xya, dtype=float)
    L = extent(xya)
    L_start = L
    mg = min_gap(xya)
    repair = mg < FEAS
    r = min(r_max, max(r0, 3 * max(0.0, -mg))) if repair else r0
    kap = kap0
    stall = 0
    it = 0
    why = "max_iter"

    lpfail = 0

    for it in range(1, max_iter + 1):
        if r < r_min:
            why = "r_min"
            break
        out = _lp_step(xya, r, 20.0 if repair else 4.0, kap, repair)
        if out is None:
            lpfail += 1
            if verbose:
                print(f"  lp_fail r={r:.1e} repair={repair} {_LAST.get('msg', '')}")
            if lpfail > 6:
                why = "repair_failed" if repair else "lp_fail"
                break
            r /= 2
            continue
        lpfail = 0
#        if out is None:
#            if verbose:
#                print(f"  lp_fail r={r:.1e} repair={repair}")
#            if repair:
#                why = "repair_failed"
#                break
#            r /= 2
#            continue
        new, ell, w = out
        mg_new = min_gap(new)
        if repair:
            if mg_new > mg:
                xya, mg = new, mg_new
                if mg >= FEAS:
                    repair = False
                    L = extent(xya)
                    r = r0
                    kap = kap0
            else:
                r /= 2
            if verbose:
                print(f"repair it={it} r={r:.1e} w={w:.2e} mingap={mg:.3e}")
            continue
        if ell > -1e-3:
            if verbose:
                print(f"  small ell={ell:.2e} r={r:.1e} kap={kap:.1e}")
            if kap > 1e-3:
                kap /= 4
            else:
                r /= 2
            continue
        L_new = extent(new)
        if L_new < L and mg_new >= FEAS and _fc(new):
            gain = L - L_new
            pred = -ell * r
            xya, L = new, L_new
            stall = stall + 1 if gain < 1e-13 else 0
            if gain > 0.5 * pred:
                r = min(r_max, 2 * r)
            kap *= 0.5
            if verbose:
                print(f"it={it} r={r:.1e} kap={kap:.1e} L={L:.12f} gain={gain:.2e}")
            if stall >= 5:
                why = "stall"
                break
        else:
            if verbose:
                print(f"  reject r={r:.1e} kap={kap:.1e} ell={ell:.2e} "
                      f"pred={ell * r:+.2e} dL={L_new - L:+.2e} mg={mg_new:.2e} "
                      f"fc={_fc(new)}")
            kap = min(1.0, max(4 * kap, 0.05))
            r /= 2
    xya[:, 2] = np.mod(xya[:, 2], np.pi / 2)
    ok = (not repair) and min_gap(xya) >= FEAS and _fc(xya)
    info = {"ok": bool(ok), "L": extent(xya), "L_start": L_start, "iters": it,
            "why": why, "r": r, "kap": kap, "seconds": time.time() - t0,
            "min_gap": min_gap(xya)}
    return xya, info


def lp_polish_rounds(xya, rounds=6, tol=1e-11, verbose=False, **kw):
    t0 = time.time()
    out, info = lp_polish(xya, verbose=verbose, **kw)
    L_start, iters = info["L_start"], info["iters"]
    for _ in range(rounds - 1):
        if not info["ok"]:
            break
        nxt, ninfo = lp_polish(out, verbose=verbose, **kw)
        iters += ninfo["iters"]
        gain = info["L"] - ninfo["L"]
        if ninfo["ok"] and ninfo["L"] < info["L"]:
            out, info = nxt, ninfo
        if gain < tol:
            break
    info = dict(info, L_start=L_start, iters=iters, seconds=time.time() - t0)
    return out, info


def perturb(xya, eps, seed=0):
    rng = np.random.default_rng(seed)
    return np.asarray(xya, float) + rng.uniform(-eps, eps, size=np.shape(xya))


def main():
    from sqin.store import load_best, try_update_many
    ap = argparse.ArgumentParser()
    ap.add_argument("ns", type=int, nargs="+")
    ap.add_argument("--perturb", type=float, default=0.0)
    ap.add_argument("--commit", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--rounds", type=int, default=1)
    args = ap.parse_args()
    for n in args.ns:
        xya0, L0, _src = load_best(n)
        print(f"n={n} fast_check(best) -> {fast_check(np.asarray(xya0, float))!r}")
        start = perturb(xya0, args.perturb, seed=n) if args.perturb > 0 else xya0
#        out, info = lp_polish(start, verbose=args.verbose)
        out, info = lp_polish_rounds(start, rounds=args.rounds, verbose=args.verbose)
        dL = info["L"] - extent(np.asarray(xya0, float))
        print(f"n={n} ok={info['ok']} L0={float(L0):.12f} L={info['L']:.12f} "
              f"dL={dL:+.3e} iters={info['iters']} t={info['seconds']:.1f}s "
              f"mingap={info['min_gap']:.2e} why={info['why']} r={info['r']:.1e}")
        if args.commit and info["ok"]:
            res = try_update_many([(n, out, "own:lp_polish")],
                                  polish_if_needed=True, processes=1)
            print(res)


if __name__ == "__main__":
    main()
