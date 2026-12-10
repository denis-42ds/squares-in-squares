"""Drop-one seeds: remove each square from best[n+1], LP-polish, keep if below best[n]."""
import argparse
import time
from multiprocessing import Pool

import numpy as np

from sqin.opt.lp_polish import lp_polish


def _job(task):
    xya, drop, r0 = task
    keep = np.ones(len(xya), bool)
    keep[drop] = False
    out, info = lp_polish(xya[keep], r0=r0)
    return info["L"], drop, out, info["ok"]


def scan(xya, r0=2e-3, procs=1, verbose=False):
    xya = np.asarray(xya, float)
    tasks = [(xya, i, r0) for i in range(len(xya))]
    if procs > 1:
        with Pool(procs) as pool:
            it = pool.imap_unordered(_job, tasks, chunksize=1)
            res = []
            for k, r in enumerate(it, 1):
                res.append(r)
                if verbose and k % 20 == 0:
                    print(f"  {k}/{len(tasks)} done", flush=True)
    else:
        res = [_job(t) for t in tasks]
    res = [(L, d, out) for L, d, out, ok in res if ok]
    res.sort(key=lambda t: t[0])
    return res


def main():
    from sqin.store import best_L, load_best, try_update_many
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--r0", type=float, default=2e-3)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--commit", action="store_true")
    args = ap.parse_args()
    n = args.n
    src, Ls, _ = load_best(n + 1)
    base = float(best_L(n))
    print(f"n={n} best={base:.12f} source n+1={n + 1} L={float(Ls):.12f}")
    t0 = time.time()
    res = scan(src, r0=args.r0, procs=args.procs, verbose=True)
    print(f"ok={len(res)}/{n + 1} t={time.time() - t0:.0f}s")
    for L, d, _ in res[:args.top]:
        print(f"  drop={d} L={L:.12f} d_vs_best={L - base:+.3e}")
    if args.commit and res and res[0][0] < base - 1e-12:
        out = res[0][2]
        print(try_update_many([(n, out, "own:dropone")],
                              polish_if_needed=True, processes=1))


if __name__ == "__main__":
    main()
