"""Independent validation using Latin hypercube draws on the same anonymous table."""
from sampled import Strata, np, OUT, DATA, run, load, writecsv, json, sha


class Latin(Strata):
    def sample(self, seed):
        rng = np.random.default_rng(np.random.SeedSequence([20261218, 73, seed]))
        counts = np.empty(len(self.i), dtype=np.int64)
        for n,l,h in zip(self.n, self.bounds[:-1], self.bounds[1:]):
            cdf = np.cumsum(self.p[l:h])
            cdf /= cdf[-1]
            draws = (np.arange(n)+rng.random(n))/n
            idx = np.searchsorted(cdf, draws, side="right")
            counts[self.sorter[l:h]] = np.bincount(idx, minlength=h-l)
        return counts


def experiment(label, pooled):
    d, f, off, scale, arrays = load(sample_data=True)
    r = 128
    budget = 2_000_000
    strata = Latin(f, arrays, budget)
    strata.pooled = pooled
    location = OUT/(label+"_counts")
    location.mkdir(exist_ok=True, parents=True)
    rows = []
    oracle = float((DATA/"lp_val.txt").read_text(encoding="ascii"))
    for seed in range(7200,7300):
        rows.extend(run(seed, strata, d, f, off, scale, r, oracle, location))
        if seed % 10 == 0:
            print(seed,rows[-2]["regret_corrected"],flush=True)
    writecsv(label+".csv", rows)
    result = dict(draws_per_seed=budget, distinct_draws=budget*100,
                  numerical_rounds=r, strata=strata.nstrata, nseeds=100,
                  physical_episodes=0, archived_data=sha(DATA/"frozen_game.txt"))
    for method in ("history","current"):
        summary = {}
        for name in ("regret_first","regret_avg","regret_corrected","test_W_corrected",
                     "pool_size","observed_entries"):
            vals = np.array([row[name] for row in rows if row["method"]==method])
            summary[name] = dict(mean=float(vals.mean()),sd=float(vals.std(ddof=1)),
                                 min=float(vals.min()),max=float(vals.max()))
        result[method] = summary
    result["fill"] = "cell_mean" if pooled else "upper"
    (OUT/(label+".json")).write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    experiment("latin", False)
    experiment("latin_pooled", True)
