"""Reanalyse archived Tier B tables only. No simulator or training dependencies."""
import os

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
CERT = "Cert_FSP"
ONE = "FSP_One"
OLD_METRICS = ["W_est", "W_hi", "idle_loss", "false_sw", "brake", "decoy_loss", "slotlock_loss"]
RNG_SEED = 20261219
BOOT = 20_000
INPUTS = {}
TABLES = {}


def require(test, msg):
    if not test:
        raise ValueError(msg)


def source(name):
    p = BASE / name
    INPUTS[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p


def read(name, **kwargs):
    return pd.read_csv(source(name), **kwargs)


def metadata(name):
    return json.loads(source(name).read_text(encoding="utf-8-sig"))


def match(frame, reference, keys, columns, tol=1e-10):
    left = frame.set_index(keys).sort_index()[columns]
    right = reference.set_index(keys).sort_index()[columns]
    pd.testing.assert_index_equal(left.index, right.index)
    np.testing.assert_allclose(left, right, atol=tol, rtol=0, equal_nan=True)


def check_grid(df, start, seeds, methods, scenarios=None):
    dimensions = [sorted(df.method.unique()), range(start, start + seeds)]
    keys = ["method", "seed"]
    require(len(dimensions[0]) == methods, "Unexpected method set")
    if scenarios:
        keys.append("scenario")
        dimensions.append(range(scenarios))
    expected = pd.MultiIndex.from_product(dimensions, names=keys)
    pd.testing.assert_index_equal(df.set_index(keys).index.sort_values(), expected)


def load_batch(folder, start, methods):
    manifest = metadata(folder + "/ok.json")

    def verified(name):
        key = folder + "/" + name
        frame = read(key)
        require(INPUTS[key] == manifest[name], f"Digest mismatch in {key}")
        return frame

    raw = verified("raw.csv")
    check_grid(raw, start, 20, methods)
    require(((raw.exp == "E3") & (raw.scenario == "main")).all(), "Mixed panels")
    return raw, verified("common.csv") if start == 7150 else None


def paired(frame, target, metrics):
    """Two-sided exact paired sign tests with one Holm family per call."""
    out = []
    rng = np.random.default_rng(RNG_SEED)
    n = frame.seed.nunique()
    indices = rng.integers(n, size=(BOOT, n))
    for metric in metrics:
        values = frame.pivot(index="seed", columns="method", values=metric)
        require(np.isfinite(values.to_numpy()).all(), "Nonfinite paired value")
        for other in values.columns.drop(target):
            delta = (values[target] - values[other]).to_numpy()
            improvement = delta if metric == "recall" else -delta
            w = int((improvement > 1e-12).sum())
            l = int((improvement < -1e-12).sum())
            p = min(1., 2 * sum(math.comb(w + l, k) for k in range(min(w, l) + 1)) / 2**(w + l))
            lo, hi = np.quantile(delta[indices].mean(axis=1), [.025, .975])
            out.append(dict(target=target, baseline=other, metric=metric, delta_mean=delta.mean(),
                            ci_lo=lo, ci_hi=hi, wins=w, losses=l, ties=n-w-l, p_raw=p))
    tests = pd.DataFrame(out)
    tests["p_holm"] = (tests.p_raw.sort_values() * np.arange(len(out), 0, -1)).cummax().clip(upper=1.)
    return tests


def bounds(raw):
    """Strict interval separation is computed per seed, never on averaged endpoints."""
    require(((raw.W_lo <= raw.W_est) & (raw.W_est <= raw.W_hi)).all(), "Invalid bounds")
    cols = ["seed", "W_lo", "W_est", "W_hi"]
    cert = raw.loc[raw.method == CERT, cols]
    pairs = raw.loc[raw.method != CERT, ["method"] + cols].rename(columns={"method": "baseline"})
    z = pairs.merge(cert, on="seed", suffixes=("_base", "_cert"), validate="many_to_one")
    z["delta"] = z.W_est_cert - z.W_est_base
    z["margin_cert"] = z.W_lo_base - z.W_hi_cert
    z["margin_base"] = z.W_lo_cert - z.W_hi_base
    z["sep_cert"] = z.margin_cert > 0
    z["sep_base"] = z.margin_base > 0
    z["overlap"] = ~(z.sep_cert | z.sep_base)
    z["win"] = z.delta < -1e-12
    z["reduction"] = -z.delta
    summary = z.groupby("baseline", as_index=False).agg(
        certified_sep_seeds=("sep_cert", "sum"), reverse_sep_seeds=("sep_base", "sum"),
        overlap_seeds=("overlap", "sum"), total_seeds=("seed", "size"),
        mean_Wlo_minus_Whi=("margin_cert", "mean"), point_win_seeds=("win", "sum"),
        mean_West_reduction=("reduction", "mean"))
    return z, summary


def audit_e3(old, current):
    reference = read("results/summary_E3_paired.csv")
    oldtests = paired(old, CERT, OLD_METRICS)
    match(oldtests, reference, ["target", "baseline", "metric"],
          ["delta_mean", "wins", "losses", "ties", "p_raw", "p_holm"])
    sep_old = read("results/summary_E3_separation.csv")
    old_sep = bounds(old)[1]
    match(old_sep, sep_old, ["baseline"], list(sep_old.columns[1:]))
    TABLES["old_1000_holm56"] = oldtests
    TABLES["old_1000_separation"] = old_sep

    nine = current[current.method.isin(old.method)].copy()
    check_grid(nine, 7150, 20, 9)
    per_seed, sep = bounds(nine)
    newtests = paired(nine, CERT, ["W_est"])
    TABLES["e3_7150_pairs"] = per_seed
    TABLES["e3_7150_holm8"] = newtests.merge(sep, on="baseline", validate="one_to_one")
    nine["width"] = nine.W_hi - nine.W_lo
    means = nine.groupby("method")[["W_est", "W_lo", "W_hi", "width", "brake", "false_sw"]].mean()
    means["rank"] = means.W_est.rank(method="min").astype(int)
    TABLES["e3_7150_means"] = means.sort_values("rank").reset_index()

    native = nine[nine.method == CERT]
    np.testing.assert_allclose(native.B_out, 42*(native.train_hiD + native.train_hiA - 1), atol=1e-10, rtol=0)
    np.testing.assert_allclose(native.B_out_over_Jmax, native.B_out / 180, atol=1e-10, rtol=0)
    require((current.loc[current.method != CERT, "B_out"] == -1).all(), "Re-examine certificate attribution")
    return dict(old_min_p=float(oldtests.p_raw.min()), old_min_holm=float(oldtests.p_holm.min()),
                old_brake_ones=int((old.brake == 1).sum()), old_rows=len(old),
                old_native_means=old.loc[old.method == CERT, ["B_out", "W_est", "rounds"]].mean().to_dict(),
                new_brake_ones=int((current.brake == 1).sum()), new_rows=len(current),
                new_brake_exceptions=current.loc[current.brake != 1, ["method", "seed", "brake"]].to_dict("records"),
                native_means=native[["B_out", "B_out_over_Jmax", "rounds", "selected_round",
                                     "table_rows", "train_episodes"]].mean().to_dict())


def audit_scenarios(common, raw):
    check_grid(common, 7150, 20, 19, 7)
    require((common.N == 30_000).all(), "Unequal exposure")
    require((common.attacked == common.N * (common.scenario < 6)).all(), "Unexpected exposure labels")
    common = common.copy()
    common["fpr"] = (common.alarm / common.N).where(common.scenario == 6)
    common["recall"] = common.hit / common.attacked.replace(0, np.nan)
    cols = ["loss", "brake", "false_sw", "recall", "fpr"]
    scenario = common.groupby(["method", "scenario"], as_index=False)[cols].mean()
    ref = read("single_fsp/summary/scenarios.csv").rename(columns={"braking":"brake", "false_switch":"false_sw"})
    match(scenario, ref, ["method", "scenario"], cols)
    TABLES["scenarios_7150"] = scenario
    TABLES["brake_7150"] = scenario.groupby("scenario", as_index=False).agg(
        min_method_mean=("brake", "min"), max_method_mean=("brake", "max"),
        methods_at_one=("brake", lambda x: int((x == 1).sum())), methods=("brake", "size"))

    active = common[common.scenario < 6]
    keys = ["seed", "method"]
    rates = active.groupby(keys)[cols[:-1]].mean()
    rates["fpr"] = common[common.scenario == 6].set_index(keys).fpr
    rates = rates.reset_index().merge(raw[keys + ["W_est"]], on=keys, validate="one_to_one")
    means = rates.groupby("method")[cols + ["W_est"]].mean().reset_index()
    for metric in ["loss", "fpr", "recall"]:
        means[metric + "_rank"] = means[metric].rank(method="min", ascending=(metric != "recall")).astype(int)
    match(means, read("single_fsp/summary/overview.csv"), ["method"], list(means.columns[1:]))
    five = active[active.scenario != 2].groupby("method")[cols[:-1]].mean().add_suffix("_exclude_s2")
    TABLES["sensitivity_7150"] = means.join(five, on="method").sort_values("loss")
    checks = paired(rates, ONE, ["loss", "fpr", "recall"])
    ref = read("single_fsp/summary/paired.csv").rename(columns={
        "against":"baseline", "diff":"delta_mean", "p_sign":"p_raw", "holm":"p_holm"})
    match(checks, ref, ["target", "baseline", "metric"],
          ["delta_mean", "wins", "ties", "losses", "p_raw", "p_holm"])
    TABLES["ablation_7150"] = checks[checks.baseline == "Abl_NoFSP"]

    loss = active.pivot(index=["seed", "scenario"], columns="method", values="loss")[[CERT, ONE]]
    loss["contribution"] = (loss[CERT] - loss[ONE]) / 6
    contribution = loss.groupby("scenario").mean()
    total = contribution.contribution.sum()
    expected = means.set_index("method").loss
    np.testing.assert_allclose(total, expected[CERT] - expected[ONE], atol=1e-12, rtol=0)
    contribution["share_percent"] = 100 * contribution.contribution / total
    TABLES["contributions_7150"] = contribution.reset_index()
    return dict(n_common=len(common), total_reduction=float(total),
                share_s3_s4_percent=float(contribution.loc[[3, 4], "share_percent"].sum()))


def audit_batches(batches):
    ref = read("defense_revision/final/paired.csv")
    check = ref[(ref.panel == "E3") & (ref.target == "FSP_Balance") &
                (ref.baseline == "Rule_Fixed") & (ref.metric == "W_est")].iloc[0]
    rows = []
    for start, (df, primary) in batches.items():
        cols = df.loc[:, "W_lo":].select_dtypes(include="number").columns
        pivot = df.set_index(["method", "seed"]).sort_index()
        a, b = pivot.loc["FSP_Project", cols], pivot.loc["Rule_Prior", cols]
        equal = a.eq(b).all(axis=1)
        row = dict(start=start, primary=primary, methods=df.method.nunique(), seeds=len(a), eval_cols=len(cols),
                   equal_project_prior=int(equal.sum()), differing_seeds=" ".join(str(v) for v in a.index[~equal]))
        if {"FSP_Balance", "Rule_Fixed"} <= set(df.method):
            d = pivot.loc["FSP_Balance", "W_est"] - pivot.loc["Rule_Fixed", "W_est"]
            row["balance_minus_fixed"] = d.mean()
            if start == 5600:
                np.testing.assert_allclose(check.delta, d.mean(), rtol=0, atol=1e-12)
                row["archived_holm"] = check.holm
        rows.append(row)
    TABLES["batch_checks"] = pd.DataFrame(rows)


def main():
    old = read("results/tierB_results.csv")
    old = old[(old.exp == "E3") & (old.scenario == "main")]
    check_grid(old, 1000, 10, 9)
    confirm, _ = load_batch("defense_revision/results/confirm", 4100, 14)
    replication, _ = load_batch("defense_revision/results/replication", 5600, 17)
    current, common = load_batch("single_fsp/data", 7150, 19)
    protocol = metadata("single_fsp/data/protocol.json")
    require(protocol["primary"] == ONE and protocol["test_seeds"] == [7150, 7169], "Protocol mismatch")
    development = read("single_fsp/development.csv", usecols=["sample", "scenario", "n"])
    exposure = development.groupby(["sample", "scenario"]).n.sum()
    require(set(development["sample"]) == set(protocol["dev_seeds"]) and
            set(development.scenario) == set(common.scenario) and
            set(development["sample"]).isdisjoint(set(common.seed)) and
            len(exposure) == 14 and (exposure == 510000).all(), "Recheck calibration exposure")
    policy = read("single_fsp/summary/policy_checks.csv")
    require(sorted(policy.seed) == sorted(current.seed.unique()) and (policy.n_history == 414).all(),
            "Inconsistent policy checks")
    results = dict(e3=audit_e3(old, current), scenarios=audit_scenarios(common, current),
                   dev_exposure=int(exposure.sum()), dev_seeds=protocol["dev_seeds"],
                   policy_means=policy.drop(columns="seed").mean().to_dict(),
                   bootstrap_resamples=BOOT, bootstrap_seed=RNG_SEED, source_sha256=INPUTS)
    audit_batches({
        4100: (confirm, metadata("defense_revision/results/confirm/plan.json")["primary"]),
        5600: (replication, metadata("defense_revision/results/replication/plan.json")["primary"]),
        7150: (current, protocol["primary"]),
    })
    for name, table in TABLES.items():
        table.to_csv(OUT / (name + ".csv"), encoding="utf-8-sig", index=False, float_format="%.15g")
    results["rows"] = {name: len(table) for name, table in TABLES.items()}
    (OUT / "verification.json").write_text(json.dumps(results, indent=2, ensure_ascii=False,
                                                      allow_nan=False) + "\n", encoding="utf-8")
    print("Verified 56 original E3 tests, 8 separations, 54 single-policy tests and all 133 scenario means.")
    print(f"Wrote {len(TABLES)} tables to {OUT}")


if __name__ == "__main__":
    main()
