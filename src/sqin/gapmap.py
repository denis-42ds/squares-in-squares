"""Read-only gap map: our best[] vs the per-puzzle leaderboard export (Nevska). Usage: python -m sqin.gapmap [CSV]"""
import csv
import math
import sys
from collections import defaultdict

from . import store

DEFAULT = "data/external/public_nevska/per_puzzle_leaderboard.csv"
BINS = (1e-5, 1e-4, 1e-3, 4e-3, 1e-2, 1e-1, 1e9)


def _f(s):
    return float(s) if s else None


def _table(title, rows, key):
    agg = defaultdict(lambda: [0, 0.0])
    for x in rows:
        a = agg[key(x)]
        a[0] += 1
        a[1] += x["gs"]
    print(title)
    for k_, (c, s) in sorted(agg.items(), key=lambda t: -t[1][1])[:12]:
        print(f"  {k_!s:28s} n={c:4d} gs={s:.5f}")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    rows, odd = [], 0
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            n = int(r["n"])
            best = float(r["best_side"])
            ref = [v for v in (_f(r["public_side"]), _f(r["lb_side"])) if v is not None]
            odd += bool(ref) and abs(best - min(ref)) > 1e-9
            gap = float(store.best_L(n)) - best
            if gap <= 1e-9:
                continue
            k, m = int(r["k"]), int(r["m"])
            rows.append({"n": n, "k": k, "m": m, "best": best, "ours": best + gap, "gap": gap, "gs": gap / math.sqrt(n),
                         "f": best - math.floor(best + 1e-9), "band": min(7, int(8 * m / (2 * k + 1))),
                         "team": r["team_name"] or "-", "date": r["date_submitted"][:10], "regime": r["regime"]})

    tot = store.total_score()[0]
    gs = sum(x["gs"] for x in rows)
    print(f"rows where best_side != min(public, lb): {odd}")
    print(f"ours total={tot:.10f}; n with gap: {len(rows)}; sum gap_score={gs:.5f}; composite={tot - gs:.10f}")
    print("gap_side bins: count, sum gap_score")
    lo = 0.0
    for hi in BINS:
        sel = [x for x in rows if lo < x["gap"] <= hi]
        print(f"  ({lo:g}, {hi:g}] n={len(sel):4d} gs={sum(x['gs'] for x in sel):.5f}")
        lo = hi
    _table("by regime:", rows, lambda x: x["regime"])
    _table("by position band (m/(2k+1) in eighths):", rows, lambda x: x["band"])
    _table("by f decile:", rows, lambda x: int(x["f"] * 10))
    _table("by team holding the record:", rows, lambda x: x["team"])
    _table("by n range:", rows, lambda x: "n<=100" if x["n"] <= 100 else ("101-400" if x["n"] <= 400 else "401-1000"))
    print("top 30 by gap_score:")
    for x in sorted(rows, key=lambda x: -x["gs"])[:30]:
        print(f"  n={x['n']:4d} k={x['k']:2d} m={x['m']:3d} f={x['f']:.4f} ours={x['ours']:.9f} best={x['best']:.9f} "
              f"gap={x['gap']:.2e} gs={x['gs']:.5f} {x['regime']} {x['team']} {x['date']}")


if __name__ == "__main__":
    main()
