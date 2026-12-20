"""Independent exact-arithmetic comparison of a saved pure defense and a tangent.

Uses no LP, no simulation, no response implementation and no reference value
to establish equality. Every stored decimal input is treated as a rational.
"""
import os
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
from collections import defaultdict, Counter
from fractions import Fraction as Q
import csv
import json
import numpy as np

BASE = Path(__file__).resolve().parent
DATA = BASE.parents[1]/"results"/"tierA"
OUT = BASE/"output"


def read_frozen():
    entries = []
    with (DATA/"frozen_game.txt").open() as fp:
        lo, scale, idle = map(Q, next(fp).split())
        n, m = map(int, next(fp).split())
        info = [tuple(map(int, next(fp).split())) for _ in range(n)]
        for _ in range(9+m):
            next(fp)
        w = {}
        for _ in range(int(next(fp))):
            i, j, p = next(fp).split()
            w[i,j] = Q(p)
        for _ in range(int(next(fp))):
            i, h, d, k, z, b, p, n = next(fp).split()
            mass = w[i,h]*Q(p)
            for _ in range(int(n)):
                v, q, val = next(fp).split()
                entries.append(((i,k), b, q, int(z), int(v), mass*Q(val)))
        assert not fp.read().strip()
    return info, entries, lo-idle, scale


def read_calibration():
    lo, scale = Q(117), Q(42)
    idle = Q((DATA/"cal_meta.txt").read_text().strip())
    with (DATA/"cal_h1.csv").open() as fp:
        w = {(a,h):int(n) for a,h,n in list(csv.reader(fp))[1:]}
    with (DATA/"cal_h2.csv").open() as fp:
        v = {tuple(row[:-1]):int(row[-1]) for row in list(csv.reader(fp))[1:]}
    t1, t2 = Counter(), Counter()
    for (i,h),n in w.items():
        t1[i] += n
    for key,n in v.items():
        t2[key[:4]] += n
    info = sorted({(int(h),int(d),int(z),1 if d in ("2","4") else 5)
                   for i,h,d,k,z,b in v})
    where = {row[:3]:r for r,row in enumerate(info)}
    entries = []
    with (DATA/"cal_term.csv").open() as fp:
        rows = csv.reader(fp)
        next(rows)
        for i,h,d,k,z,b,u,q,n,raw in rows:
            assert int(n) == v[i,h,d,k,z,b]
            mass = Q(w[i,h],t1[i])*Q(int(n),t2[i,h,d,k])
            payoff = min(1,max(0,(Q(raw)-lo)/scale))
            idx = where[int(h),int(d),int(z)]
            entries.append(((i,k), b, q, idx, int(u), mass*payoff))
    return info, entries, lo-idle, scale


def exact(info, entries, base, scale):
    with np.load(OUT/"defense_history.npz") as z:
        p, x = z["first"], z["leaves"]
        assert np.array_equal(x,z["candidate_leaves"][1])
        assert np.array_equal(p,z["candidate_first"][1])
    assert set(p) <= {0,1} and set(x) <= {0,1}
    assert all(sum(p[k:k+5]) == 1 for k in range(0,45,5))
    pos = 0
    index = {}
    uniform = []
    for r,(h,d,_,n) in enumerate(info):
        assert sum(x[pos:pos+n]) == p[5*h+d]
        for a in range(n):
            index[r,a] = pos+a
            uniform.append(Q(1,5*n))
        pos += n
    assert pos == len(x)
    assert len(entries) == 75803
    costs = defaultdict(lambda:defaultdict(dict))
    for cell, group, row, r, a, c in entries:
        agg = costs[cell][group].setdefault(row, [Q(0),Q(0)])
        i = index[r,a]
        agg[0] += c*uniform[i]
        if x[i] == 1:
            agg[1] += c
    def values(j):
        return {cell:sum(max(row[j] for row in rows.values()) for rows in s.values())
                for cell,s in costs.items()}
    upper = max(values(1).values())
    convex = values(0)
    high = max(convex.values())
    active = sum(v==high for v in convex.values())
    grad = [Q(0)]*pos
    for cell, group, row, r, a, c in entries:
        if convex[cell] != high:
            continue
        rows = costs[cell][group]
        peak = max(z[0] for z in rows.values())
        if rows[row][0] == peak:
            ties = sum(z[0]==peak for z in rows.values())
            grad[index[r,a]] += c/(active*ties)
    assert sum(c*u for c,u in zip(grad,uniform)) == high
    root = [Q(0)]*45
    for r,(h,d,_,n) in enumerate(info):
        root[5*h+d] += min(grad[index[r,a]] for a in range(n))
    lower = sum(min(root[i:i+5]) for i in range(0,len(root),5))
    assert lower <= upper
    net = base + scale*upper
    return dict(minimum_lower=str(lower), saved_upper=str(upper),
                exact_equality=lower==upper, gap=float(scale*(upper-lower)),
                net_loss=float(net), net_loss_fraction=str(net),
                baseline_uniform=float(base+scale*high), cells=len(entries))


def main():
    reports = {}
    for key, read in (("frozen_decimals", read_frozen),("calibration_decimals", read_calibration)):
        r = exact(*read())
        print(key, r, flush=True)
        reports[key] = r
        assert r["exact_equality"]
    (OUT/"rational.json").write_text(json.dumps(reports, indent=2), encoding="utf8")


if __name__=="__main__":
    main()
