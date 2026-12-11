"""Basin hopping: perturb a local patch, LP-polish, keep strict improvements."""
import argparse
import time
from multiprocessing import Pool

import numpy as np

from sqin.opt.lp_polish import lp_polish

SIGMAS = (0.01, 0.03)


def _trial(task):
    xya, seed, sigma, k = task
    rng = np.random.default_rng(seed)
    c = xya[rng.integers(len(xya)), :2]
    idx = np.argsort(np.hypot(*(xya[:, :2] - c).T))[:k]
    y = xya.copy()
    y[idx, :2] += rng.normal(0.0, sigma, (len(idx), 2))
    y[idx, 2] += rng.normal(0.0, sigma, len(idx))
    out, info = lp_polish(y, max_iter=150)
    return info["ok"], info["L"], out


def hop(xya, minutes, procs=6, k=12, seed0=0, verbose=True):
    cur = np.asarray(xya, float)
    from sqin.opt.lp_polish import extent
    L = extent(cur)
    L0 = L
    t0 = time.time()
    seed = seed0
    trials = oks = improved = 0
    with Pool(procs) as pool:
        while time.time() - t0 < 60 * minutes:
            tasks = [(cur, seed + i, SIGMAS[(seed + i) % len(SIGMAS)], k)
                     for i in range(2 * procs)]
            seed += len(tasks)
            res = pool.map(_trial, tasks, chunksize=1)
            trials += len(res)
            oks += sum(r[0] for r in res)
            good = [r for r in res if r[0] and r[1] < L - 1e-10]
            if good:
                _, L, cur = min(good, key=lambda r: r[1])
                improved += 1
                if verbose:
                    print(f"  t={time.time() - t0:.0f}s trials={trials} L={L:.12f} "
                          f"d={L - L0:+.3e}", flush=True)
    return cur, L, {"trials": trials, "ok": oks, "improved": improved,
                    "dL": L - L0, "seconds": time.time() - t0}


def main():
    from sqin.store import best_L, load_best, try_update_many
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--minutes", type=float, default=90)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--commit", action="store_true")
    args = ap.parse_args()
    xya, _, src = load_best(args.n)
    base = float(best_L(args.n))
    print(f"n={args.n} best={base:.12f} src={src}")
    cur, L, st = hop(xya, args.minutes, args.procs, args.k, args.seed)
    print(st)
    if args.commit and L < base - 1e-12:
        print(try_update_many([(args.n, cur, "own:hop")],
                              polish_if_needed=True, processes=1))


if __name__ == "__main__":
    main()
