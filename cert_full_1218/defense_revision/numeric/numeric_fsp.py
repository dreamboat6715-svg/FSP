"""Defense-only fictitious updates for the known anonymous Tier A loss envelope.

Reads frozen numerical data, never calls the simulation, and never loads an
opponent, an optimizer checkpoint, or the reference LP value during fitting.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

from pathlib import Path
from dataclasses import dataclass
import csv
import hashlib
import json
import warnings
import numpy as np
import scipy
import scipy.sparse as sp
from scipy.optimize import linprog, OptimizeWarning

BASE = Path(__file__).resolve().parent
DATA = BASE.parents[1] / "results" / "tierA"
OUT = BASE / "output"


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


@dataclass
class Defense:
    """Reach probabilities x for terminal decisions, plus first-stage masses p."""
    parent: np.ndarray
    counts: np.ndarray
    nroot: int = 9
    nstage: int = 5

    def __post_init__(self):
        self.start = np.r_[0, np.cumsum(self.counts)[:-1]]
        self.block = np.repeat(np.arange(len(self.counts)), self.counts)
        self.size = int(self.counts.sum())
        self.n = self.nroot * self.nstage

    def uniform(self):
        return np.full(self.n, 1 / self.nstage), 1 / (self.nstage*self.counts[self.block])

    def residual(self, p, x):
        return float(max(0, -min(x), -min(p),
                         abs(p.reshape(self.nroot, self.nstage).sum(axis=1)-1).max(),
                         abs(np.add.reduceat(x, self.start)-p[self.parent]).max()))

    def minimize_linear(self, g):
        # Perfect recall: local minimum at each last-stage information set,
        # then one first-stage choice per root, without conditioning on hidden data.
        v = np.minimum.reduceat(g, self.start)
        q = np.bincount(self.parent, weights=v, minlength=self.n).reshape(self.nroot, self.nstage)
        a = q.argmin(axis=1)
        p = np.zeros(self.n)
        p[self.nstage*np.arange(self.nroot)+a] = 1
        ok = g == v[self.block]
        first = np.minimum.reduceat(np.where(ok, np.arange(self.size), self.size), self.start)
        x = np.zeros(self.size)
        x[first] = p[self.parent]
        return p, x, float(q.min(axis=1).sum())


@dataclass
class Envelope:
    """Fixed convex functional f(x)=max_b sum_{j in b} max_{i in j} (M x)_i."""
    m: sp.csr_matrix
    sizes: np.ndarray
    groups: np.ndarray

    def __post_init__(self):
        self.start = np.r_[0, np.cumsum(self.sizes)[:-1]]
        self.top = np.r_[0, np.cumsum(self.groups)[:-1]]
        self.j = np.repeat(np.arange(len(self.sizes)), self.sizes)
        self.b = np.repeat(np.arange(len(self.groups)), self.groups)
        self.mt = self.m.T.tocsr()
        assert len(self.b) == len(self.sizes) and len(self.j) == self.m.shape[0]
        assert np.all(self.sizes > 0) and np.all(self.groups > 0)
        assert np.isfinite(self.m.data).all() and np.all(self.m.data >= 0)

    def loss(self, x, tangent=False):
        z = self.m @ x
        q = np.maximum.reduceat(z, self.start)
        t = np.add.reduceat(q, self.top)
        f = t.max()
        if not tangent:
            return float(f)
        # Symmetric subgradient for exact ties. Only a sensitivity vector
        # in the defender's own coordinates is returned or retained.
        active = (z == q[self.j])
        k = np.add.reduceat(active.astype(float), self.start)
        g = self.mt @ ((active / k[self.j]) * (t[self.b[self.j]] == f))
        g /= np.count_nonzero(t == f)
        return float(f), g

    def fit_weights(self, bank):
        # Epigraph restricted strictly to the recorded defender responses.
        # Only convex coefficients on that finite set are optimized.
        k = len(bank)
        m, n = len(self.j), len(self.b)
        r = len(self.groups)
        a = (self.m @ np.array([x for p, x in bank]).T)
        part = sp.csr_matrix((np.ones(m), (np.arange(m), self.j)), shape=(m,n))
        totals = sp.csr_matrix((np.ones(n), (self.b, np.arange(n))), shape=(r,n))
        aub = sp.bmat([[sp.csr_matrix(a), -part, None],
                        [None, totals, sp.csr_matrix(-np.ones((r,1)))]], format="csr")
        eq = np.r_[np.ones(k), np.zeros(n+1)]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=OptimizeWarning,
                                    message="Unrecognized options detected.*")
            rlp = linprog(np.r_[np.zeros(k+n), 1], A_ub=aub, b_ub=np.zeros(m+r),
                          A_eq=eq[None,:], b_eq=[1.0], method="highs",
                          options={"threads":1, "primal_feasibility_tolerance":1e-10,
                                   "dual_feasibility_tolerance":1e-10})
        if not rlp.success:
            raise RuntimeError(rlp.message)
        w = np.maximum(0, rlp.x[:k])
        w /= w.sum()
        p = w @ np.array([p for p, x in bank])
        x = w @ np.array([x for p, x in bank])
        assert abs(self.loss(x) - rlp.fun) < 1e-8
        return w, p, x


def load(sample_data=False):
    """Convert the archived numerical format to an anonymous block matrix."""
    with (DATA / "frozen_game.txt").open(encoding="ascii") as fp:
        def ints():
            return list(map(int, next(fp).split()))

        lo, scale, offset = map(float, next(fp).split())
        h, m = ints()
        info = np.array([ints() for _ in range(h)])
        d = Defense(info[:, 0]*5+info[:, 1], info[:, 3])
        for _ in range(9):
            next(fp)
        rows = np.array([ints() for _ in range(m)])
        labels, counts = np.unique(rows[:, :2], axis=0, return_counts=True)
        assert np.array_equal(rows[:, :2], np.repeat(labels, counts, axis=0))
        sizes = np.array([int(s).bit_count() for s in rows[:,3]])
        first = np.r_[0, np.cumsum(sizes)[:-1]]
        p1 = {}
        for _ in range(int(next(fp))):
            a,c,p = next(fp).split()
            p1[int(a),int(c)] = float(p)
        ii, jj, vv = [], [], []
        weights, strata, lengths, values = [], [], [], []
        block = np.repeat(np.arange(len(counts)), counts)
        for _ in range(int(next(fp))):
            a,c,b,e,y,z,q,n = next(fp).split()
            y, z, n = int(y), int(z), int(n)
            assert n == d.counts[y]*sizes[z]
            assert (int(c), int(b)) == tuple(info[y,:2])
            assert (int(a),int(e)) == tuple(rows[z,:2])
            mass = p1[int(a),int(c)]*float(q)
            if sample_data:
                weights.append(mass)
                strata.append(int(block[z])*d.nstage+int(b))
                lengths.append(n)
            for _ in range(n):
                u,v,w = next(fp).split()
                assert 0 <= int(u) < d.counts[y] and 0 <= float(w) <= 1
                assert (int(rows[z,3]) >> int(v)) & 1
                col = (int(rows[z,3]) & ((1 << int(v))-1)).bit_count()
                ii.append(first[z]+col)
                jj.append(d.start[y]+int(u))
                vv.append(mass*float(w))
                if sample_data:
                    values.append(float(w))
        assert not fp.read().strip()
    a = sp.coo_matrix((vv, (ii,jj)), shape=(int(sizes.sum()),d.size)).tocsr()
    if sample_data:
        return d, Envelope(a, sizes, counts), lo-offset, scale, tuple(
            np.array(k) for k in (weights, strata, lengths, values, ii, jj))
    return d, Envelope(a, sizes, counts), lo-offset, scale, len(vv)


def solve(d, f, checkpoints, cumulative=True):
    """Historical-loss best responses, empirical realization average and corrective mix."""
    p, x = d.uniform()
    ps, xs = p.copy(), x.copy()
    gradient_total = np.zeros(d.size)
    bank = [(p, x)]
    seen = set()
    records = []
    lower = 0.
    # A small floating-point allowance applies only to the scalar lower
    # witness. verify.py independently checks the first one with rationals.
    numeric_allowance = 1e-10
    best = f.loss(x)
    for t in range(1, max(checkpoints)+1):
        val, g = f.loss(x, tangent=True)
        assert abs(val-g @ x) < 1e-10
        gradient_total += g
        a,b,bound = d.minimize_linear(gradient_total/t)
        lower = max(lower, bound - numeric_allowance)
        if not cumulative:
            a,b,_ = d.minimize_linear(g)
        signature = np.packbits(np.r_[a,b].astype(bool)).tobytes()
        if signature not in seen:
            seen.add(signature)
            bank.append((a,b))
        ps += a
        xs += b
        p, x = ps/(t+1), xs/(t+1)
        best = min(best, f.loss(x))
        if t in checkpoints:
            w, pp, xx = f.fit_weights(bank)
            loss = f.loss(xx)
            assert d.residual(p,x) < 1e-11 and d.residual(pp,xx) < 1e-11
            assert lower <= loss+1e-10 and loss <= best + 1e-9
            records.append({"iteration":t, "pool_size":len(bank), "nonzero":int((w>1e-11).sum()),
                            "uniform_average":f.loss(x), "best_average":best,
                            "reweighted":loss, "lower":lower})
    return records, w, bank, pp, xx, x


def writecsv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    d, f, offset, scale, cells = load()
    ck = [1,2,4,8,16,32,64,128,256,512,1024,2048]
    history = []
    for label, cumulative in (("history", True), ("current", False)):
        rec, w, bank, p, x, avg = solve(d, f, ck, cumulative)
        print(label, rec[-1], flush=True)
        history.extend(dict(method=label, **row) for row in rec)
        np.savez_compressed(OUT / f"defense_{label}.npz", first=p, leaves=x, weights=w, avg=avg,
                            candidate_first=np.array([v[0] for v in bank]),
                            candidate_leaves=np.array([v[1] for v in bank]))
    writecsv("trajectory_norm.csv", history)
    # Nothing from reference results was used to construct the policies.
    vstar = float((DATA / "lp_val.txt").read_text(encoding="ascii"))
    summary = json.loads((DATA / "lp_summary.json").read_text(encoding="utf8"))
    assert abs(vstar - summary["V_star_norm"]) < 1e-12
    assert cells == summary["n_terminal_cells"]
    assert d.n + d.size == summary["n_def_sequences"]
    net = lambda v: offset + scale*v
    rows = []
    for r in history:
        assert r["lower"] <= vstar+1e-10 <= r["reweighted"]+1e-9
        rows.append(dict(method=r["method"], iteration=r["iteration"],
                         pool_size=r["pool_size"], nonzero=r["nonzero"],
                         W_avg=net(r["uniform_average"]), W_best_avg=net(r["best_average"]),
                         W_corrected=net(r["reweighted"]),
                         lower=net(r["lower"]),
                         regret_avg=scale*(r["uniform_average"]-vstar),
                         regret_corrected=scale*(r["reweighted"]-vstar),
                         regret_bound=scale*(r["reweighted"]-r["lower"])))
    writecsv("progress.csv", rows)
    print("Known-model results:", rows[len(ck)-1], rows[-1], flush=True)
    result = dict(defense_coordinates=int(d.n+d.size), payoff_cells=cells, empirical_optimum=net(vstar),
                  initial_uniform=net(f.loss(d.uniform()[1])), reference_used_after_fit=True,
                  not_a_sampling_certificate=True, new_simulated_episodes=0,
                  history=rows[len(ck)-1], current=rows[-1],
                  inputs={fn:sha(DATA/fn) for fn in ("frozen_game.txt","lp_val.txt","lp_summary.json")},
                  numpy=np.__version__, scipy=scipy.__version__)
    (OUT / "results.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
