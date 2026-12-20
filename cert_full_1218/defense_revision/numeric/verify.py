"""Check archived endpoints, draw counts, realization constraints and paired contrasts."""
from numeric_fsp import np, sp, csv, OUT, DATA, sha, load, writecsv, json, solve, Defense, Envelope
from sampled import Strata
from run_latin import Latin
from collections import defaultdict
from scipy.stats import binomtest


def read(file):
    with file.open(encoding="utf-8-sig",newline="") as fp:
        return list(csv.DictReader(fp))


def group_key(r):
    return r["method"],float(r["delta"]),int(r["seed"])


def original_audit():
    summary = read(DATA.parent/"summary_tierA.csv")
    curves = read(DATA/"tierA_curves.csv")
    endpoints = read(DATA/"tierA_endpoints.csv")
    ref = json.loads((DATA/"lp_summary.json").read_text())["W_star_net"]
    assert len(endpoints) == 400 and len(curves)==8000
    grouped = defaultdict(list)
    for row in curves:
        grouped[group_key(row)].append(row)
    assert len(grouped)==400 and len(set(map(group_key,endpoints)))==400
    for row in endpoints:
        assert int(row["episodes"])==2_000_000
        assert abs(float(row["worst_net_loss"])-float(row["def_regret"])-ref)<2e-8
        c = sorted(grouped[group_key(row)],key=lambda r:int(r["episodes"]))
        assert len(c)==20 and len(set(r["episodes"] for r in c))==20
        assert c[-1]["episodes"]==row["episodes"]
        for col in ("exact_gap","def_regret","B_out"):
            assert float(c[-1][col])==float(row[col])
        for r in c:
            assert -1e-10 <= float(r["def_regret"]) <= float(r["exact_gap"])+1e-8
        if row["method"]=="Cert_FSP":
            assert not int(row["violated_any"])
            assert float(row["min_margin"])>=-1e-9
            assert all(float(r["B_out"])+1e-8>=float(r["exact_gap"]) for r in c)
            assert max(np.diff([float(r["B_out"]) for r in c]))<=1e-8
    for row in summary:
        data = [r for r in endpoints if group_key(r)[:2]==(row["method"], float(row["delta"]))]
        assert len(data)==100 and {int(r["seed"]) for r in data}==set(range(1000,1100))
        for col in ("exact_gap","def_regret","worst_net_loss","B_out"):
            if not row[col+"_mean"]:
                continue
            mean = np.mean([float(r[col]) for r in data])
            assert abs(mean-float(row[col+"_mean"]))<1e-10
    writecsv("original_summary.csv",summary)
    return dict(archived_endpoints=len(endpoints),archived_checkpoints=len(curves),
                archived_episodes=sum(int(r["episodes"]) for r in endpoints),
                player_snapshots_available=False)


def pair(a,b,title,rng):
    v = np.array(a)-np.array(b)
    index = rng.integers(0,len(v),size=(20000,len(v)))
    low,high = np.quantile(v[index].mean(axis=1),[.025,.975])
    wins,losses = int((v<-1e-10).sum()),int((v>1e-10).sum())
    p = binomtest(wins,wins+losses).pvalue if wins+losses else 1.
    return dict(contrast=title,n=len(v),mean_change=float(v.mean()),lo=float(low),hi=float(high),
                better=wins,worse=losses,tied=len(v)-wins-losses,sign_p=p)


def check():
    # A nondegenerate control: min_x max(x,3(1-x)), optimum x=3/4.
    unit = Defense(np.array([0,1]),np.array([1,1]),1,2)
    env = Envelope(sp.csr_matrix([[1.,0.],[0.,3.]]),np.array([1,1]),np.array([1,1]))
    check_mix = solve(unit, env, [1,8], True)
    assert max(abs(check_mix[4]-[.75,.25]))<1e-10
    assert abs(env.loss(check_mix[4])-.75)<1e-10
    # Ties at both levels must support the same convex loss from below.
    ref, subgradient = env.loss(np.array([.75,.25]), tangent=True)
    for w in np.linspace(0,1,101):
        trial = np.array([w,1-w])
        assert subgradient @ trial <= env.loss(trial) + 1e-10
    d,f,off,scale,arrays = load(True)
    oracle = float((DATA/"lp_val.txt").read_text())
    rng = np.random.default_rng(20261219)
    audit = original_audit()
    known = json.loads((OUT/"rational.json").read_text())
    assert all(v["exact_equality"] and abs(v["net_loss"]-off-scale*oracle)<1e-9 for v in known.values())
    paired, report = [],[]
    stats = {}
    peak = 0.
    reruns = 0
    for label, cls, folder, start in (
        ("stratified",Strata,"numerical_samples",7000),
        ("latin",Latin,"latin_counts",7200),
        ("latin_pooled",Latin,"latin_pooled_counts",7200)):
        s = cls(f,arrays,2_000_000)
        s.pooled = label=="latin_pooled"
        metadata = json.loads((OUT/(label+".json")).read_text(encoding="utf8"))
        assert metadata["archived_data"]==sha(DATA/"frozen_game.txt")
        rows = read(OUT/(label+".csv"))
        by = {(int(r["seed"]),r["method"]):r for r in rows}
        assert len(by)==len(rows)==200
        for seed in range(start,start+100):
            with np.load(OUT/folder/f"seed_{seed}.npz") as sample:
                freq = sample["counts"]
                # The two terminal-fill variants use the very same draws.
                if label == "latin_pooled":
                    with np.load(OUT/"latin_counts"/f"seed_{seed}.npz") as shared:
                        assert np.array_equal(shared["counts"],freq)
                assert freq.sum()==2_000_000 and freq.min()>=0
                fhat = s.estimate(freq)
                if seed in (start,start+49,start+99):
                    assert np.array_equal(s.sample(seed),freq)
                for method in ("history","current"):
                    row = by[seed,method]
                    assert int(row["observed_entries"])==np.count_nonzero(freq)
                    assert int(row["draws"])==2_000_000 and int(row["rounds"])==128
                    name = method+"_"
                    w = sample[name+"w"]
                    pp = sample[name+"pool_first"]
                    xx = sample[name+"pool_leaves"]
                    p,x = sample[name+"first"],sample[name+"leaves"]
                    assert len(w)==len(xx)==len(pp)==int(row["pool_size"])
                    assert w.min()>=0 and abs(w.sum()-1)<1e-10
                    assert max(abs(w@pp-p))<1e-10 and max(abs(w@xx-x))<1e-10
                    assert max(d.residual(q,y) for q,y in zip(pp,xx))<1e-10
                    assert d.residual(p,x)<1e-10
                    assert abs(float(row["train_W"])-off-scale*fhat.loss(x))<1e-8
                    for policy,col in ((x,"corrected"),(sample[name+"avg"],"avg"),
                                       (sample[name+"initial_response"],"first")):
                        value = f.loss(policy)
                        peak = max(peak,abs(off+scale*value-float(row["test_W_"+col])),
                                   abs(scale*(value-oracle)-float(row["regret_"+col])))
                    if seed in (start,start+49,start+99):
                        fit=solve(d,fhat,[128],method=="history")
                        assert max(abs(fit[4]-x))<1e-7
                        assert max(abs(fit[5]-sample[name+"avg"]))<1e-7
                        reruns += 1
        assert peak<1e-9
        for m in ("history","current"):
            values = {}
            for c in ("regret_first","regret_avg","regret_corrected","test_W_corrected"):
                v = np.array([float(by[k,m][c]) for k in range(start,start+100)])
                assert abs(v.mean()-metadata[m][c]["mean"])<1e-11
                values[c] = v
            report.append(dict(group=label,method=m,seeds=100,draws_per_seed=2_000_000,
                               **{k:float(v.mean()) for k,v in values.items()},
                               within_1e_10=int((abs(values["regret_corrected"])<1e-10).sum())))
            stats[label,m] = values
        h = stats[label,"history"]
        now = stats[label,"current"]
        for suffix,ctrl in (("minus_avg",h["regret_avg"]),("minus_first",h["regret_first"]),
                            ("minus_current",now["regret_corrected"])):
            paired.append(pair(h["regret_corrected"],ctrl,label+"_"+suffix,rng))
    paired.append(pair(stats["latin_pooled","history"]["regret_corrected"],
                       stats["latin","history"]["regret_corrected"],"pooled_minus_upper",rng))
    largest = 0.
    for i,row in enumerate(sorted(paired,key=lambda row:row["sign_p"])):
        largest = max(largest,min(1.,(len(paired)-i)*row["sign_p"]))
        row["holm"] = largest
    writecsv("paired.csv",paired)
    writecsv("comparison.csv",report)
    audit.update(known_model_rational_check=True,mixed_toy_check=True,unique_draw_panels=200,
                 distinct_numerical_draws=400_000_000,new_physical_episodes=0,
                 evaluated_fits=600,rerun_seed_method_pairs=reruns,peak_difference=peak,
                 sampled_bounds_claimed=False,strict_passed=True)
    (OUT/"verified.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
    print(audit)


if __name__=="__main__":
    check()
