"""Statistical analysis for the redesigned Two-Player CBTC IDS Game experiments.

Reads results/tierA/* and results/tierB_*.csv, computes:
  - Tier A E1 Coverage (exact Lemma 1 & Theorem 1 violation rates, Clopper-Pearson 95% upper bound)
  - Tier A E2 Convergence summary (Cert-FSP vs B6 FSP-Q vs B7 OS-MCCFR)
  - Tier B E3 Main Comparison summary + Certified Separation (W_hi(Cert-FSP) < W_lo(Baseline))
  - Paired Bootstrap 95% CIs (20,000 resamples) + two-sided exact sign tests with Holm correction
  - Tier B E4 Mechanism Attribution summary
  - Tier B E5 Algorithm Ablation summary
Exports clean summary CSVs and JSON criteria report into results/.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest, beta as beta_dist


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))


def analyze_tierA(res_dir: Path):
    ta_dir = res_dir / "tierA"
    ep_path = ta_dir / "tierA_endpoints.csv"
    if not ep_path.exists():
        print("Tier A endpoints not found, skipping.")
        return {}
    df = pd.read_csv(ep_path)
    lp_info = json.loads((ta_dir / "lp_summary.json").read_text(encoding="utf-8"))

    rows = []
    for (method, delta), g in df.groupby(["method", "delta"]):
        n = len(g)
        viol = int(g["violated_any"].sum())
        cp_up = clopper_pearson_upper(viol, n, 0.05) if method == "Cert_FSP" else np.nan
        b_out = g["B_out"].mean() if method == "Cert_FSP" else np.nan
        ratio = (g["B_out"] / g["exact_gap"].clip(lower=1e-9)).mean() if method == "Cert_FSP" else np.nan
        rows.append({
            "method": method,
            "delta": delta,
            "seeds": n,
            "exact_gap_mean": g["exact_gap"].mean(),
            "exact_gap_std": g["exact_gap"].std(ddof=1),
            "def_regret_mean": g["def_regret"].mean(),
            "worst_net_loss_mean": g["worst_net_loss"].mean(),
            "B_out_mean": b_out,
            "B_out_over_gap": ratio,
            "violations": viol,
            "violation_rate": viol / n,
            "cp_95_upper": cp_up,
            "min_margin_overall": g["min_margin"].min(),
        })
    out_df = pd.DataFrame(rows)
    out_df.to_csv(res_dir / "summary_tierA.csv", index=False, encoding="utf-8-sig")
    print("\n=== Tier A (True Two-Player Adaptive Abstract Game) Summary ===")
    print(f"Exact LP Value V_q^* (net loss) = {lp_info['W_star_net']:.6f} task-s "
          f"(duality gap = {lp_info['duality_gap']:.2e})")
    print(out_df.round(5).to_string(index=False))
    return {"lp": lp_info, "summary": rows}


def paired_tests(df_seeds: pd.DataFrame, target: str, metrics: list, seed_rng: int = 20261218):
    piv = {m: df_seeds.pivot(index="seed", columns="method", values=m) for m in metrics}
    n = len(piv[metrics[0]])
    rng = np.random.default_rng(seed_rng)
    boot = rng.integers(0, n, size=(20000, n))
    rows = []
    others = [c for c in piv[metrics[0]].columns if c != target]
    for other in others:
        for m in metrics:
            diff = (piv[m][target] - piv[m][other]).to_numpy()
            if not np.isfinite(diff).all():
                continue
            clean = np.where(np.abs(diff) < 1e-10, 0.0, diff)
            wins = int((clean < 0).sum())   # negative diff = lower cost / better
            losses = int((clean > 0).sum())
            ties = n - wins - losses
            ci_lo, ci_hi = np.quantile(diff[boot].mean(axis=1), [0.025, 0.975])
            pval = binomtest(wins, wins + losses).pvalue if (wins + losses) > 0 else 1.0
            rows.append({
                "target": target,
                "baseline": other,
                "metric": m,
                "delta_mean": float(diff.mean()),
                "ci_lo": float(ci_lo),
                "ci_hi": float(ci_hi),
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "p_raw": float(pval),
            })
    tdf = pd.DataFrame(rows)
    if len(tdf):
        order = tdf["p_raw"].sort_values().index
        m_cnt = len(order)
        holm = np.minimum(1.0, np.maximum.accumulate(tdf.loc[order, "p_raw"].values * np.arange(m_cnt, 0, -1)))
        tdf.loc[order, "p_holm"] = holm
    return tdf


def analyze_tierB(res_dir: Path):
    path = res_dir / "tierB_results.csv"
    if not path.exists():
        print("Tier B results not found, skipping.")
        return {}
    df = pd.read_csv(path)

    # E3 Main Comparison
    e3 = df[df["exp"] == "E3"].copy()
    order_e3 = [
        "B0_NoInspect", "B1_Random", "B2_AgeGreedy", "B3_VoIRule",
        "B4_NominalBR", "B5_MixBR", "B6_FSP_Q", "B7_OS_MCCFR", "Cert_FSP"
    ]
    num_cols = [
        "W_lo", "W_est", "W_hi", "B_out", "B_out_over_Jmax", "orlc_width_A",
        "idle_loss", "nominal_loss", "decoy_loss", "slotlock_loss", "delay_loss", "link2_loss",
        "script_mean_loss", "brake", "stop", "false_sw", "cool_hit",
        "def_actions", "def_S", "def_L", "fallback_rate", "unfinished", "propagation"
    ]
    e3_sum = e3.groupby("method")[num_cols].mean()
    e3_sum["seeds"] = e3.groupby("method").size()
    e3_sum = e3_sum.reindex([m for m in order_e3 if m in e3_sum.index]).reset_index()
    e3_sum.to_csv(res_dir / "summary_E3_main.csv", index=False, encoding="utf-8-sig")

    print("\n=== Tier B E3 Main Comparison (True Two-Player Adaptive Game) ===")
    disp = ["method", "W_lo", "W_est", "W_hi", "B_out", "idle_loss", "nominal_loss", "decoy_loss", "slotlock_loss", "false_sw", "brake"]
    print(e3_sum[disp].round(3).to_string(index=False))

    # Certified separation: W_hi(Cert_FSP) < W_lo(Baseline)
    piv_lo = e3.pivot(index="seed", columns="method", values="W_lo")
    piv_hi = e3.pivot(index="seed", columns="method", values="W_hi")
    piv_est = e3.pivot(index="seed", columns="method", values="W_est")
    sep_rows = []
    for base in order_e3:
        if base == "Cert_FSP" or base not in piv_lo.columns:
            continue
        margin = piv_lo[base] - piv_hi["Cert_FSP"]
        est_gain = piv_est[base] - piv_est["Cert_FSP"]
        sep_rows.append({
            "baseline": base,
            "certified_sep_seeds": int((margin > 0).sum()),
            "total_seeds": len(margin),
            "mean_Wlo_minus_Whi": float(margin.mean()),
            "point_win_seeds": int((est_gain > 0).sum()),
            "mean_West_reduction": float(est_gain.mean()),
        })
    sep_df = pd.DataFrame(sep_rows)
    sep_df.to_csv(res_dir / "summary_E3_separation.csv", index=False, encoding="utf-8-sig")
    print("\n=== Certified Separation: W_hi(Cert_FSP) < W_lo(Baseline) ===")
    print(sep_df.round(3).to_string(index=False))

    # Paired bootstrap & Holm sign tests
    pt_df = paired_tests(e3, "Cert_FSP", ["W_est", "W_hi", "idle_loss", "false_sw", "brake", "decoy_loss", "slotlock_loss"])
    pt_df.to_csv(res_dir / "summary_E3_paired.csv", index=False, encoding="utf-8-sig")

    # E4 Mechanism Attribution
    e4 = df[df["exp"] == "E4"].copy()
    if len(e4):
        e4_main = e3[e3["method"].isin(["B3_VoIRule", "B4_NominalBR", "Cert_FSP"])].copy()
        e4_main["scenario"] = "Full_Model"
        e4_all = pd.concat([e4_main, e4], ignore_index=True)
        e4_piv = e4_all.groupby(["scenario", "method"])["W_est"].mean().unstack("method")
        if "Cert_FSP" in e4_piv.columns:
            if "B3_VoIRule" in e4_piv.columns:
                e4_piv["gain_vs_B3_VoI"] = e4_piv["B3_VoIRule"] - e4_piv["Cert_FSP"]
            if "B4_NominalBR" in e4_piv.columns:
                e4_piv["gain_vs_B4_Nom"] = e4_piv["B4_NominalBR"] - e4_piv["Cert_FSP"]
        order_e4 = ["Full_Model", "NoBeta", "NoLock", "NoCool", "WideHeadway", "CleanChannel", "InfTokens"]
        e4_piv = e4_piv.reindex([s for s in order_e4 if s in e4_piv.index]).reset_index()
        e4_piv.to_csv(res_dir / "summary_E4_mechanisms.csv", index=False, encoding="utf-8-sig")
        print("\n=== Tier B E4 Mechanism Attribution (W_est in task-s) ===")
        print(e4_piv.round(3).to_string(index=False))

    # E5 Ablations
    e5 = df[df["exp"] == "E5"].copy()
    if len(e5):
        e5_all = pd.concat([e3[e3["method"] == "Cert_FSP"], e5], ignore_index=True)
        order_e5 = ["Cert_FSP", "A0_Jmax180", "A1_GlobalORLC", "A2_DefaultSup",
                    "A3_ReuseSL", "A4_LastRound", "A5_NoCap", "A6_FixedEta"]
        e5_sum = e5_all.groupby("method")[["rounds", "B_out", "B_out_over_Jmax", "W_lo", "W_est", "W_hi", "fallback_rate", "false_sw"]].mean()
        e5_sum = e5_sum.reindex([m for m in order_e5 if m in e5_sum.index]).reset_index()
        e5_sum.to_csv(res_dir / "summary_E5_ablations.csv", index=False, encoding="utf-8-sig")
        print("\n=== Tier B E5 Algorithm Ablations ===")
        print(e5_sum.round(4).to_string(index=False))

    # E6 Scalability Frontier
    e6 = df[df["exp"] == "E6"].copy()
    if len(e6):
        e6_main = e3[e3["method"] == "Cert_FSP"].copy()
        e6_main["scenario"] = "T4_L3_Main"
        # Align metric: use active defender ORLC tree size (histD) from tierB_fsp_curves.csv
        curve_path = res_dir / "tierB_fsp_curves.csv"
        if curve_path.exists():
            cdf = pd.read_csv(curve_path)
            last_hist = cdf.sort_values("round").groupby("seed")["histD"].last().to_dict()
            e6_main["table_rows"] = e6_main["seed"].map(last_hist)
        e6_all = pd.concat([e6_main, e6], ignore_index=True)
        order_e6 = ["T3_L3", "T4_L2_Coarse", "T4_L3_Main", "T4_L5_Fine", "T5_L3", "T6_L3"]
        e6_sum = e6_all.groupby("scenario")[["rounds", "table_rows", "max_sup_D", "max_sup_A", "B_out", "B_out_over_Jmax", "W_lo", "W_est", "W_hi"]].mean()
        e6_sum = e6_sum.rename(columns={"table_rows": "active_hist_D"})
        e6_sum = e6_sum.reindex([s for s in order_e6 if s in e6_sum.index]).reset_index()
        e6_sum.to_csv(res_dir / "summary_E6_scalability.csv", index=False, encoding="utf-8-sig")
        print("\n=== Tier B E6 Scalability Frontier (Cert-FSP) ===")
        print(e6_sum.round(4).to_string(index=False))

    # Q1-Q4 criteria checklist
    fsp_e3 = e3[e3["method"] == "Cert_FSP"]
    criteria = {
        "Q2_nontrivial_cert_rate": float((fsp_e3["B_out_over_Jmax"] < 1.0).mean()),
        "Q2_mean_Bout_over_Jmax": float(fsp_e3["B_out_over_Jmax"].mean()),
        "Q3_certified_separation": {r["baseline"]: f"{r['certified_sep_seeds']}/{r['total_seeds']}" for r in sep_rows},
        "Q3_mean_idle_loss": float(fsp_e3["idle_loss"].mean()),
        "Q3_idle_under_002_Jmax": int((fsp_e3["idle_loss"] <= 3.6).sum()),
    }
    (res_dir / "criteria_summary.json").write_text(json.dumps(criteria, indent=2), encoding="utf-8")
    return criteria


def main():
    res_dir = Path("results")
    analyze_tierA(res_dir)
    analyze_tierB(res_dir)


if __name__ == "__main__":
    main()
