"""Additional stratified numerical-table experiment. No physical simulations."""
from numeric_fsp import (np, sp, OUT, DATA, writecsv, json, sha, load, solve, Envelope)


class Strata:
    """One draw reveals one terminal-cell value within an anonymous stratum.

    For each top-level block and first-stage option, the hidden chance cells
    have masses summing to one. Conditional on a cell, all response entries
    in that cell have equal sampling probability. The estimator is built
    only from observed entries and the dimensions of the archived table.
    """
    pooled = False

    def __init__(self, table, arrays, budget):
        mass, strata, lengths, values, i, j = arrays
        self.budget = budget
        self.size = len(strata)
        self.table = (table.m.shape, table.sizes.copy(), table.groups.copy())
        self.values = values
        self.i, self.j = i, j
        self.strata, self.lengths = strata, lengths
        self.first = np.r_[0, lengths.cumsum()[:-1]]
        self.part = np.repeat(np.arange(self.size), lengths)
        self.nstrata = len(np.unique(strata))
        assert self.nstrata == strata.max()+1
        assert np.max(abs(np.bincount(strata, weights=mass)-1)) < 1e-12
        self.sorter = np.argsort(strata[self.part], kind="stable")
        self.p = np.repeat(mass/lengths, lengths)[self.sorter]
        self.bounds = np.r_[0, np.bincount(strata[self.part]).cumsum()]
        self.n = np.full(self.nstrata, budget//self.nstrata)
        self.n[:budget%self.nstrata] += 1
        assert self.n.sum() == budget

    def sample(self, seed):
        rng = np.random.default_rng(np.random.SeedSequence([20261218, 47, seed]))
        counts = np.empty(len(self.i), dtype=np.int64)
        # A multinomial count vector is the exact sufficient statistic of
        # the prescribed number of independent draws in a stratum.
        for n,l,h in zip(self.n, self.bounds[:-1], self.bounds[1:]):
            p = self.p[l:h]
            counts[self.sorter[l:h]] = rng.multinomial(n, p/p.sum())
        return counts

    def estimate(self, counts):
        cell_count = np.add.reduceat(counts, self.first)
        assert np.array_equal(np.bincount(self.strata, weights=cell_count), self.n)
        empirical = cell_count/self.n[self.strata]
        reward = np.ones(len(counts))  # conservative fill at unseen terminal entries
        seen = counts > 0
        reward[seen] = self.values[seen]
        if self.pooled:
            # Each scalar entry is fixed in this numerical model. Do not
            # reweight its value by the number of repeated observations.
            observed = np.add.reduceat(seen.astype(int), self.first)
            pooled = np.add.reduceat(reward*seen,self.first)/np.maximum(1,observed)
            reward[~seen] = pooled[self.part[~seen]]
        vals = empirical[self.part]*reward
        shape, sizes, groups = self.table
        fhat = sp.coo_matrix((vals, (self.i, self.j)), shape=shape).tocsr()
        return Envelope(fhat, sizes, groups)


def run(seed, strata, d, f, off, scale, r, oracle, location):
    freq = strata.sample(seed)
    fhat = strata.estimate(freq)
    assert freq.sum() == strata.budget
    records = []
    policies = {}
    for label, use_history in (("history",True), ("current",False)):
        trajectory, w, bank, p, x, avg = solve(d, fhat, [r], use_history)
        row = trajectory[-1]
        first = bank[1][1]
        assert abs(fhat.loss(avg)-row["uniform_average"]) < 1e-8
        policies[label+"_first"] = p
        policies[label+"_leaves"] = x
        policies[label+"_avg"] = avg
        policies[label+"_initial_response"] = first
        policies[label+"_w"] = w
        policies[label+"_pool_first"] = np.array([v[0] for v in bank])
        policies[label+"_pool_leaves"] = np.array([v[1] for v in bank])
        # The full frozen table is only used after fitting.
        scores = [f.loss(u) for u in (first,avg,x)]
        assert all(v >= oracle - 1e-10 for v in scores)
        records.append(dict(method=label, seed=seed, draws=int(freq.sum()), rounds=r,
                            observed_entries=int(np.count_nonzero(freq)), pool_size=len(bank),
                            nonzero=int((w > 1e-11).sum()), train_W=off+scale*row["reweighted"],
                            test_W_first=off+scale*scores[0], test_W_avg=off+scale*scores[1],
                            test_W_corrected=off+scale*scores[2],
                            regret_first=scale*(scores[0]-oracle),
                            regret_avg=scale*(scores[1]-oracle),
                            regret_corrected=scale*(scores[2]-oracle)))
    np.savez_compressed(location / f"seed_{seed}.npz", counts=freq, **policies)
    return records


def main():
    d, f, off, scale, arrays = load(sample_data=True)
    r = 128
    budget = 2_000_000
    strata = Strata(f, arrays, budget)
    location = OUT/"numerical_samples"
    location.mkdir(exist_ok=True, parents=True)
    rows = []
    oracle = float((DATA/"lp_val.txt").read_text(encoding="ascii"))
    for seed in range(7000,7100):
        rows.extend(run(seed, strata, d, f, off, scale, r, oracle, location))
        if seed % 10 == 0:
            print(seed,rows[-2],flush=True)
    writecsv("stratified.csv", rows)
    result = dict(draws_per_seed=budget, distinct_draws=budget*100,
                  numerical_rounds=r, strata=strata.nstrata, nseeds=100,
                  physical_episodes=0, archived_data=sha(DATA/"frozen_game.txt"))
    for method in ("history","current"):
        summary = {}
        for name in ("regret_first","regret_avg","regret_corrected","test_W_corrected",
                     "pool_size","observed_entries"):
            vals = np.array([r[name] for r in rows if r["method"]==method])
            summary[name] = dict(mean=float(vals.mean()),sd=float(vals.std(ddof=1)),
                                 min=float(vals.min()),max=float(vals.max()))
        result[method] = summary
    (OUT/"stratified.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
