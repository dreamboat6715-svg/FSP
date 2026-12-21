#!/usr/bin/env python3
"""Generate publication-ready figures (Figures 1–4) and Markdown tables (Tables 1–2)
matching Section 6 of fsp_comparison_experiment_design.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 200,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def plot_fig1_e1(e1_path: Path, fig_dir: Path) -> None:
    """Figure 1: Tier A convergence (B_out, exact G_r, B5/B6, B5 underestimation band) + Theorem 1 coverage scatter."""
    if not e1_path.exists():
        return
    data = json.loads(e1_path.read_text(encoding="utf-8"))
    V_star = data["exact_V_star"]
    conv = data["convergence"]
    cov = data["coverage"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    # Panel (a): Exploitability G_r & Certificate B_out/J_max vs episodes
    ax = axes[0]
    cf = conv["certified_fsp_seed0"]
    b5 = conv["B5_vanilla_fsp_seed0"]
    b6 = conv["B6_osmccfr_seed0"]
    ax.plot([p["episodes"] / 1e3 for p in cf], [p["B_out_norm"] for p in cf], "o-", color="#1d4ed8", lw=2.2, ms=4, label=r"Alg. 1 Certificate $B_{\rm out}/J_{\max}$")
    ax.plot([p["episodes"] / 1e3 for p in cf], [p["best_gap"] for p in cf], "s--", color="#1d4ed8", lw=1.6, ms=3.5, alpha=0.85, label=r"Alg. 1 Exact Gap $(W_q - V^*_q)/J_{\max}$")
    ax.plot([p["episodes"] / 1e3 for p in b5], [p["defender_gap"] for p in b5], "^-", color="#dc2626", lw=1.6, ms=3.5, label=r"B5 Vanilla FSP Exact Gap")
    ax.plot([p["episodes"] / 1e3 for p in b6], [p["defender_gap"] for p in b6], "d-", color="#059669", lw=1.6, ms=3.5, label=r"B6 OS-MCCFR Exact Gap")
    ax.set_xlabel("Simulation Episodes (thousands)")
    ax.set_ylabel("Normalized Gap / Certificate")
    ax.set_title("(a) Tier A Convergence & Certificate Tightening")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", frameon=True)

    # Panel (b): Self-evaluation underestimation band (B5 vs Alg. 1 U^loss)
    ax = axes[1]
    eps_b5 = [p["episodes"] / 1e3 for p in b5]
    wq_b5 = [p["exact_W_q"] for p in b5]
    se_b5 = [p["self_eval"] for p in b5]
    eps_cf = [p["episodes"] / 1e3 for p in cf]
    wq_cf = [p["best_W_q"] for p in cf]
    ul_cf = [p["U_loss_norm"] for p in cf]

    ax.fill_between(eps_b5, se_b5, wq_b5, color="#fca5a5", alpha=0.45, label=r"B5 Underestimation $\Delta_{\rm under} > 0$")
    ax.plot(eps_b5, wq_b5, "^-", color="#dc2626", lw=1.8, ms=3.5, label=r"B5 True $W_q(\sigma_D)$")
    ax.plot(eps_b5, se_b5, "^:", color="#991b1b", lw=1.5, ms=3, label=r"B5 Self-Eval $V(\sigma_D, \sigma_A^{\rm train})$")
    ax.plot(eps_cf, ul_cf, "o-", color="#1d4ed8", lw=2.0, ms=3.8, label=r"Alg. 1 Cert Upper Bound $\overline{v}_A^{\min}$")
    ax.plot(eps_cf, wq_cf, "s--", color="#2563eb", lw=1.5, ms=3.2, label=r"Alg. 1 True $W_q(\sigma_D^{\rm out})$")
    ax.axhline(V_star, color="#374151", linestyle="-.", lw=1.2, label=rf"Exact LP Nash $V^*_q={V_star:.3f}$")
    ax.set_xlabel("Simulation Episodes (thousands)")
    ax.set_ylabel(r"Normalized Worst-Case Loss ($J / J_{\max}$)")
    ax.set_title("(b) Self-Evaluation Underestimation vs Certificate")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=7.8, frameon=True)

    # Panel (c): Theorem 1 coverage & scatter (True gap vs B_out/J_max)
    ax = axes[2]
    colors = {"0.05": "#1d4ed8", "0.2": "#d97706", "0.20": "#d97706"}
    max_v = 0.05
    for d_str, info in sorted(cov.items(), key=lambda kv: float(kv[0])):
        pts = info["scatter_true_gap_vs_B_out"]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if ys:
            max_v = max(max_v, max(ys) * 1.08)
        vr = info["violation_rate"]
        ax.scatter(
            xs, ys, s=18, alpha=0.65, color=colors.get(d_str, "#4b5563"),
            label=rf"$\delta_{{\rm tr}}={float(d_str):.2f}$ (viol. {100*vr:.1f}%, $n={info['n_seeds']}$)"
        )
    ax.plot([0, max_v], [0, max_v], "k--", lw=1.2, label=r"$B_{\rm out}/J_{\max} = \mathrm{Exact\ Gap}$")
    ax.set_xlim(-0.002, max_v * 0.55)
    ax.set_ylim(0.0, max_v)
    ax.set_xlabel(r"Exact Optimality Gap $(W_q - V^*_q)/J_{\max}$")
    ax.set_ylabel(r"Certified Bound $B_{\rm out}/J_{\max}$")
    ax.set_title("(c) Theorem 1 Finite-Sample Coverage (Tier A)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", frameon=True)

    fig.suptitle("Figure 1: Tier A Exact-Game Convergence, Underestimation Diagnostics, and Theorem 1 Coverage", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_e1_convergence_coverage.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_e2(e2_path: Path, fig_dir: Path) -> None:
    """Figure 2: Tier B [W_lo, W_hi] certified worst-case loss intervals forest plot + Delta_under bars."""
    if not e2_path.exists():
        return
    data = json.loads(e2_path.read_text(encoding="utf-8"))
    summary = data["summary"]
    methods = list(summary.keys())
    nice_names = {
        "Certified_FSP": "Certified FSP (Ours)",
        "B0_Passive": "B0 Passive (Idle)",
        "B1_AFS": "B1 Age-First S (AFS)",
        "B2_PLG": "B2 Posterior Greedy (PLG)",
        "B3_IUI": "B3 Impact-Urgency (IUI*)",
        "B3_Rand": "B3-Rand (Softmax IUI*)",
        "B4a_NomRL": "B4a Nominal-RL (S1)",
        "B4b_DR_RL": "B4b DR-RL (S1–S6)",
        "B5_VanFSP": "B5 Vanilla FSP [5]",
        "B6_OSMCCFR": "B6 OS-MCCFR",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [2.2, 1.0]})

    # Left: [W_lo, W_hi] horizontal interval forest plot
    ax = axes[0]
    y = np.arange(len(methods))
    cfsp_whi = summary["Certified_FSP"]["W_hi_mean"]
    cfsp_wlo = summary["Certified_FSP"]["W_lo_mean"]

    for i, m in enumerate(methods):
        row = summary[m]
        wlo = row["W_lo_mean"]
        whi = row["W_hi_mean"]
        wlo_sd = row["W_lo_std"]
        is_ours = (m == "Certified_FSP")
        sep = (not is_ours) and (cfsp_whi < wlo)
        col = "#1d4ed8" if is_ours else ("#dc2626" if sep else "#4b5563")
        ax.plot([wlo, whi], [i, i], color=col, lw=4.0 if is_ours else 2.5, alpha=0.9)
        ax.scatter([wlo], [i], color=col, marker="o", s=45 if is_ours else 30, zorder=4)
        ax.scatter([whi], [i], color=col, marker="|", s=140 if is_ours else 100, lw=2.2, zorder=4)
        if wlo_sd > 0.05:
            ax.errorbar([wlo], [i], xerr=[wlo_sd], fmt="none", ecolor=col, elinewidth=1.2, capsize=3, alpha=0.7)
        # Annotate exact interval
        lbl = f"[{wlo:.1f}, {whi:.1f}]"
        if sep:
            lbl += " ★"
        ax.text(whi + 0.6, i, lbl, va="center", ha="left", fontsize=8.2, color=col, fontweight="bold" if is_ours else "normal")

    ax.axvline(cfsp_whi, color="#1d4ed8", linestyle="--", lw=1.4, alpha=0.75, label=rf"$W_{{\rm hi}}$ (Ours) = {cfsp_whi:.2f}")
    ax.axvspan(cfsp_wlo, cfsp_whi, color="#dbeafe", alpha=0.45, label="Ours Certified Band")
    ax.set_yticks(y)
    ax.set_yticklabels([nice_names.get(m, m) for m in methods])
    ax.invert_yaxis()
    ax.set_xlabel(r"Worst-Case Expected Delay Loss $[W_{\rm lo}, W_{\rm hi}]$ (task$\cdot$s)")
    ax.set_title("(a) Unified Certified Worst-Case Loss Intervals (★ = Certified Separation)")
    max_x = max(summary[m]["W_hi_mean"] for m in methods) + 12.0
    ax.set_xlim(0, max_x)
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(loc="lower left", frameon=True)

    # Right: Self-evaluation underestimation bias Delta_under & Idle overhead
    ax = axes[1]
    learners = ["Certified_FSP", "B4a_NomRL", "B4b_DR_RL", "B5_VanFSP", "B6_OSMCCFR"]
    l_labels = ["Ours\n(Cert.)", "B4a\nNomRL", "B4b\nDR-RL", "B5\nVanFSP", "B6\nMCCFR"]
    du_vals = []
    for m in learners:
        if m == "Certified_FSP":
            # Certificate-based: W_lo - W_hi <= 0 (zero underestimation!)
            du_vals.append(summary[m]["W_lo_mean"] - summary[m]["W_hi_mean"])
        else:
            du_vals.append(summary[m]["delta_under_mean"] or 0.0)
    bar_cols = ["#1d4ed8" if v <= 0 else "#dc2626" for v in du_vals]
    x_pos = np.arange(len(learners))
    bars = ax.bar(x_pos, du_vals, color=bar_cols, width=0.58, alpha=0.88)
    ax.axhline(0.0, color="#111827", lw=1.0)
    for b, v in zip(bars, du_vals):
        va = "bottom" if v >= 0 else "top"
        off = 0.5 if v >= 0 else -0.5
        ax.text(b.get_x() + b.get_width() / 2.0, v + off, f"{v:+.1f}", ha="center", va=va, fontsize=8.5, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(l_labels)
    ax.set_ylim(min(du_vals) - 4.0, max(du_vals) + 3.5)
    ax.set_ylabel(r"$\Delta_{\rm under} = W_{\rm lo} - \hat{L}_{\rm self}$ (task$\cdot$s)")
    ax.set_title("(b) Self-Eval Underestimation (>0 = Dangerous)")
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(f"Figure 2: Tier B Main Comparison (T=5, M=2, N_max={data['train_budget']:,}, {data['n_seeds']} seeds)", y=1.01)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_e2_certified_intervals.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_heatmap(e2_path: Path, fig_dir: Path) -> None:
    """Figure 3: Learned Defender mixed strategy heatmap (Anom x Phase x Slot) on Link 1."""
    if not e2_path.exists():
        return
    data = json.loads(e2_path.read_text(encoding="utf-8"))
    hm = data.get("heatmap_seed0", {})
    link0 = hm.get("link0", {})
    if not link0:
        return

    # Determine anom levels present
    parsed = {}
    max_slot = 0
    anom_set = set()
    for k, vec in link0.items():
        sl, af, ph = [int(x) for x in k.split("_")]
        parsed[(sl, af, ph)] = vec
        max_slot = max(max_slot, sl)
        anom_set.add(af)

    anom_labels = {0: "Normal", 1: "Anomaly", 2: "Stale"}
    phase_labels = {0: "Primary", 1: "Switching", 2: "Backup", 3: "Cooldown"}
    row_keys = [(af, ph) for af in sorted(anom_set) for ph in (0, 3)]
    row_labels = [f"{anom_labels.get(af, f'A{af}')} | {phase_labels[ph]}" for af, ph in row_keys]
    slots = list(range(max_slot + 1))

    mats = [np.full((len(row_keys), len(slots)), np.nan) for _ in range(4)]
    for r_i, (af, ph) in enumerate(row_keys):
        for c_i, sl in enumerate(slots):
            vec = parsed.get((sl, af, ph))
            if vec is not None:
                for k in range(4):
                    mats[k][r_i, c_i] = vec[k]

    fig, axes = plt.subplots(1, 4, figsize=(14.0, 3.8), sharey=True)
    titles = ["P(Idle)", "P(Short S on L1)", "P(Long L on L1)", "P(Verify L2)"]
    for ax, mat, title in zip(axes, mats, titles):
        im = ax.imshow(np.nan_to_num(mat, nan=-0.05), vmin=0.0, vmax=1.0, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(range(len(slots)))
        ax.set_xticklabels([f"n={s}" for s in slots])
        ax.set_title(title)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if not np.isnan(mat[i, j]):
                    val = mat[i, j]
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8.5,
                            color="white" if val > 0.55 else "black")
                else:
                    ax.text(j, i, "—", ha="center", va="center", fontsize=8, color="#9ca3af")
    axes[0].set_yticks(range(len(row_keys)))
    axes[0].set_yticklabels(row_labels)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, label="Action Probability")
    fig.suptitle("Figure 3: Learned Certified FSP Mixed Strategy Heatmap on Critical Link 1 (Anom × Phase × Slot)", y=1.02)
    fig.savefig(fig_dir / "fig3_e2_policy_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_e5(e5_path: Path, fig_dir: Path) -> None:
    """Figure 4: Scalability boundary across T and encoding granularity + fallback rate (Section V-F)."""
    if not e5_path.exists():
        return
    data = json.loads(e5_path.read_text(encoding="utf-8"))
    sw = data["scalability_sweep"]

    t_keys = [k for k in ["T=3", "T=4", "T=5", "T=6", "T=8"] if k in sw]
    enc_keys = [k for k in ["Enc_2x2", "Enc_3x3", "Enc_5x5", "M=3_T5"] if k in sw]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))

    # Left: Horizon T sweep
    ax = axes[0]
    Ts = [sw[k]["T"] for k in t_keys]
    b_outs = [sw[k]["B_out_over_Jmax"] for k in t_keys]
    fbs = [100.0 * sw[k]["fallback_rate"] for k in t_keys]
    widths = [sw[k]["attacker_cert_width"] / sw[k]["J_max"] for k in t_keys]

    ax.plot(Ts, b_outs, "o-", color="#1d4ed8", lw=2.2, label=r"Two-Sided $B_{\rm out}/J_{\max}$")
    ax.plot(Ts, widths, "s--", color="#059669", lw=2.0, label=r"Attacker-Side $(W_{\rm hi}-W_{\rm lo})/J_{\max}$")
    ax.set_xlabel("Decision Horizon $T$ (fixed $H=75$ s)")
    ax.set_ylabel("Normalized Certificate Width")
    ax.set_title("(a) Horizon Scaling & Certificate Boundary (Sec. V-F)")
    ax.set_xticks(Ts)
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(Ts, fbs, "^:", color="#dc2626", lw=1.8, label=r"Fallback to $\xi_D$ (%)")
    ax2.set_ylabel(r"Unvisited-History Fallback Rate (%)", color="#dc2626")
    ax2.tick_params(axis="y", labelcolor="#dc2626")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, fontsize=8.0)

    # Right: Encoding granularity & M sweep
    ax = axes[1]
    x = np.arange(len(enc_keys))
    labels = ["2×2\n(Default)", "3×3\n(Medium)", "5×5\n(Fine)", "M=3\n(4 Trains)"]
    w_bar = 0.34
    ax.bar(x - w_bar / 2, [sw[k]["B_out_over_Jmax"] for k in enc_keys], width=w_bar, color="#1d4ed8", label=r"$B_{\rm out}/J_{\max}$")
    ax.bar(x + w_bar / 2, [sw[k]["attacker_cert_width"] / sw[k]["J_max"] for k in enc_keys], width=w_bar, color="#059669", label=r"$(W_{\rm hi}-W_{\rm lo})/J_{\max}$")
    for i, k in enumerate(enc_keys):
        fb_pct = 100.0 * sw[k]["fallback_rate"]
        ax.text(i, max(sw[k]["B_out_over_Jmax"], sw[k]["attacker_cert_width"] / sw[k]["J_max"]) + 0.012,
                f"fb={fb_pct:.0f}%", ha="center", va="bottom", fontsize=8.2, color="#dc2626", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels[:len(enc_keys)])
    ax.set_ylim(0.0, 0.32)
    ax.set_ylabel("Normalized Certificate Width")
    ax.set_title("(b) Encoding Granularity & Link Count Scaling ($T=5$)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper center", ncol=2, frameon=True)

    fig.suptitle("Figure 4: Computational Scalability Boundary & Unvisited-History Fallback Diagnostics (E5)", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_e5_scalability_boundary.png", bbox_inches="tight")
    plt.close(fig)


def generate_markdown_tables(data_dir: Path) -> str:
    """Build publication-ready Markdown Table 1 (E2) and Table 2 (E3 & E4)."""
    lines = []

    e2_path = data_dir / "e2_tier_b_main.json"
    if e2_path.exists():
        e2 = json.loads(e2_path.read_text(encoding="utf-8"))
        lines.append("## Table 1: Tier B Main Comparison (E2)\n")
        lines.append(
            "| Method | $W_{\\rm lo}$ (mean±sd) | $W_{\\rm hi}$ (mean) | Cert. Sep. | $\\Delta_{\\rm under}$ | "
            "Idle Overhead | 6-Script Mean | Braking Prob | Prop. Ratio | False Sw. | CD Rej. | Fallback |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m, row in e2["summary"].items():
            sep = "—" if row["certified_separation_rate_vs_CFSP"] is None else f"{100*row['certified_separation_rate_vs_CFSP']:.0f}%"
            if m == "Certified_FSP":
                du = f"{row['cert_delta_under_mean']:+.2f} (cert)"
            elif row["delta_under_mean"] is not None:
                du = f"{row['delta_under_mean']:+.2f}"
            else:
                du = "—"
            lines.append(
                f"| **{m}** | {row['W_lo_mean']:.2f} ± {row['W_lo_std']:.2f} | {row['W_hi_mean']:.2f} | {sep} | {du} | "
                f"{row['idle_overhead_mean']:+.2f} | {row['nominal_6script_mean']:.2f} | {100*row['braking_prob_mean']:.1f}% | "
                f"{row['propagation_ratio_mean']:.2f} | {row['false_switches_mean']:.2f} | "
                f"{row['cooldown_rejections_mean']:.2f} | {100*row['fallback_rate_mean']:.1f}% |"
            )
        lines.append("")

    e3_path = data_dir / "e3_mechanisms.json"
    e4_path = data_dir / "e4_ablations.json"
    if e3_path.exists() or e4_path.exists():
        lines.append("## Table 2: Mechanism Attribution (E3) & Algorithm Ablations (E4)\n")
    if e3_path.exists():
        e3 = json.loads(e3_path.read_text(encoding="utf-8"))
        lines.append("### E3: Mechanism Attribution & Fixed-Attack Negative Control\n")
        lines.append("| Variant | CFSP $W_{\\rm lo}$ | B3 $W_{\\rm lo}$ | Adv vs B3 | B4a $W_{\\rm lo}$ | Adv vs B4a | Fixed S1 (CFSP vs B4a) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for vn, r in e3["variants"].items():
            lines.append(
                f"| {vn} | {r['CFSP_W_lo']:.2f} | {r['B3_W_lo']:.2f} | {r['advantage_vs_B3']:+.2f} | "
                f"{r['B4a_W_lo']:.2f} | {r['advantage_vs_B4a']:+.2f} | {r['CFSP_on_fixed_S1']:.2f} vs {r['B4a_on_fixed_S1']:.2f} (PoR={r['price_of_robustness_S1']:+.2f}) |"
            )
        lines.append("")
    if e4_path.exists():
        e4 = json.loads(e4_path.read_text(encoding="utf-8"))
        lines.append("### E4: Algorithm 1 Component Ablations (A1–A4)\n")
        lines.append("| Variant | $W_{\\rm lo}$ (mean±sd) | $W_{\\rm hi}$ | Train $B_{\\rm out}/J_{\\max}$ | Fallback | Stored $|\\mathcal{H}_D|$ |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for an, r in e4.items():
            if not isinstance(r, dict) or "W_lo_mean" not in r:
                continue
            lines.append(
                f"| {an} | {r['W_lo_mean']:.2f} ± {r['W_lo_std']:.2f} | {r['W_hi_mean']:.2f} | "
                f"{r['train_B_out_norm_mean']:.4f} | {100*r['fallback_rate_mean']:.1f}% | {r['stored_histories_D_mean']:.0f} |"
            )
        lines.append("")
        if "tier_b_certificate_width_comparison" in e4:
            lines.append("### E4-Cert: Same-Policy Certificate Tightness on Tier B (1.2M Attacker ORLC)\n")
            lines.append("| Certificate Variant | $\\overline{v}_A$ | $W_{\\rm hi}$ (task·s) | Attacker Tree Nodes |")
            lines.append("|---|---:|---:|---:|")
            for lbl, r in e4["tier_b_certificate_width_comparison"].items():
                lines.append(f"| {lbl} | {r['v_hi_A']:.4f} | {r['W_hi_tasks']:.2f} | {r['nodes_A']} |")
            lines.append("")
        if "tier_a_ablation_comparison" in e4:
            lines.append("### E4-TierA: Two-Sided Certificate & Exact Gap Ablations (Tier A, 100k eps)\n")
            lines.append("| Variant | $B_{\\rm out}/J_{\\max}$ | Exact $W_q$ | Exact Gap | Rounds |")
            lines.append("|---|---:|---:|---:|---:|")
            for lbl, r in e4["tier_a_ablation_comparison"].items():
                lines.append(f"| {lbl} | {r['B_out_over_Jmax']:.4f} | {r['exact_W_q']:.4f} | {r['exact_gap']:.4f} | {r['rounds']} |")
            lines.append("")

    md = "\n".join(lines)
    (data_dir / "paper_tables.md").write_text(md, encoding="utf-8")
    return md


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper figures and Markdown tables")
    parser.add_argument("--data-dir", type=str, default="results/paper")
    parser.add_argument("--fig-dir", type=str, default="results/paper/figures")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_e1(data_dir / "e1_tier_a.json", fig_dir)
    plot_fig2_e2(data_dir / "e2_tier_b_main.json", fig_dir)
    plot_fig3_heatmap(data_dir / "e2_tier_b_main.json", fig_dir)
    plot_fig4_e5(data_dir / "e5_scalability_stress.json", fig_dir)
    generate_markdown_tables(data_dir)
    print(f"Generated figures in {fig_dir} and tables in {data_dir / 'paper_tables.md'}")


if __name__ == "__main__":
    main()
