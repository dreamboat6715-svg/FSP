"""Generate publication-quality figures for the redesigned Two-Player CBTC Game verification."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180


def plot_tierA(res_dir: Path, fig_dir: Path):
    cur_path = res_dir / "tierA" / "tierA_curves.csv"
    if not cur_path.exists():
        return
    df = pd.read_csv(cur_path)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Left: Exact exploitability gap & Certificate B_out vs episodes
    ax = axes[0]
    styles = [
        ("Cert_FSP", 0.05, "Cert-FSP Gap ($\\delta=0.05$)", "#1f77b4", "-"),
        ("B6_FSP_Q", 0.0, "B6 FSP-Q Gap (Repaired)", "#ff7f0e", "--"),
        ("B7_OS_MCCFR", 0.0, "B7 OS-MCCFR Gap", "#2ca02c", "-."),
    ]
    for m, d, label, col, ls in styles:
        sub = df[(df["method"] == m) & (np.isclose(df["delta"], d))]
        if sub.empty:
            continue
        g = sub.groupby("episodes")["exact_gap"].agg(["mean", lambda s: np.quantile(s, 0.1), lambda s: np.quantile(s, 0.9)])
        g.columns = ["mean", "q10", "q90"]
        x = g.index.values / 1e6
        ax.plot(x, g["mean"], color=col, ls=ls, lw=2.0, label=label)
        ax.fill_between(x, g["q10"], g["q90"], color=col, alpha=0.14)

    sub_b = df[(df["method"] == "Cert_FSP") & (np.isclose(df["delta"], 0.05))]
    if not sub_b.empty:
        gb = sub_b.groupby("episodes")["B_out"].mean()
        ax.plot(gb.index.values / 1e6, gb.values, color="#d62728", ls=":", lw=2.2, label="Cert-FSP $B_{\\mathrm{out}}$ ($\\delta=0.05$)")
    ax.set_yscale("log")
    ax.set_ylim(bottom=6e-3, top=220)
    ax.set_xlabel("Training Episodes (Millions)")
    ax.set_ylabel("Task-Seconds (Log Scale)")
    ax.set_title("Tier A (Two-Player): Exact Gap vs. Policy Certificate")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.0, ncol=2, framealpha=0.95)

    # Right: Defender optimality regret W_q(sigma_D) - V_q^*
    ax = axes[1]
    for m, d, label, col, ls in styles:
        sub = df[(df["method"] == m) & (np.isclose(df["delta"], d))]
        if sub.empty:
            continue
        g = sub.groupby("episodes")["def_regret"].mean()
        ax.plot(g.index.values / 1e6, g.values, color=col, ls=ls, lw=2.0, label=label.replace(" Gap", ""))
    ax.set_yscale("log")
    ax.set_ylim(bottom=3e-3, top=35)
    ax.set_xlabel("Training Episodes (Millions)")
    ax.set_ylabel("Defender Regret $W_q(\\sigma_D) - V_q^*$ (Task-s)")
    ax.set_title("Tier A: Defender Minimax Regret Convergence")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.3, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_tierA_convergence.png")
    plt.close(fig)


def plot_tierB_main(res_dir: Path, fig_dir: Path):
    p = res_dir / "summary_E3_main.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    labels = {
        "B0_NoInspect": "B0\nNoInspect",
        "B1_Random": "B1\nRandom",
        "B2_AgeGreedy": "B2\nAgeGreedy",
        "B3_VoIRule": "B3\nVoI-Rule",
        "B4_NominalBR": "B4\nNominal-BR",
        "B5_MixBR": "B5\nMix-BR",
        "B6_FSP_Q": "B6\nFSP-Q",
        "B7_OS_MCCFR": "B7\nOS-MCCFR",
        "Cert_FSP": "Ours\nCert-FSP",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))

    # Left: Adaptive Worst-Case Loss Intervals [W_lo, W_hi] and Point Estimates W_est
    ax = axes[0]
    y = np.arange(len(df))
    colors = ["#7f7f7f", "#7f7f7f", "#8c564b", "#9467bd", "#e377c2", "#bcbd22", "#ff7f0e", "#2ca02c", "#1f77b4"]
    for i, r in df.iterrows():
        c = colors[i % len(colors)]
        ax.plot([r["W_lo"], r["W_hi"]], [i, i], color=c, lw=3.2, solid_capstyle="round")
        ax.scatter([r["W_est"]], [i], color=c, s=55, zorder=5, edgecolor="black", lw=0.7)
    fsp_row = df[df["method"] == "Cert_FSP"].iloc[0]
    ax.axvline(fsp_row["W_hi"], color="#1f77b4", ls="--", lw=1.3, alpha=0.8, label=f"Cert-FSP $W_{{\\mathrm{{hi}}}}={fsp_row['W_hi']:.2f}$")
    ax.set_yticks(y)
    ax.set_yticklabels([labels.get(m, m).replace("\n", " ") for m in df["method"]], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Adaptive Worst-Case Expected Loss $[W_{\\mathrm{lo}}, W_{\\mathrm{hi}}]$ (Task-s)")
    ax.set_title("E3: Adaptive Worst-Case Loss & Certified Separation")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)

    # Right: Breakdown across attack types (Nominal vs Decoy-Cooldown vs Slot-Lock vs Worst Adaptive)
    ax = axes[1]
    x = np.arange(len(df))
    w = 0.22
    ax.bar(x - 1.5 * w, df["nominal_loss"], w, label="Nominal (Persist L1)", color="#4c78a8")
    ax.bar(x - 0.5 * w, df["delay_loss"], w, label="Replay→Delay Chain", color="#f58518")
    ax.bar(x + 0.5 * w, df["slotlock_loss"], w, label="Decoy→Slot-Lock", color="#e45756")
    ax.bar(x + 1.5 * w, df["W_est"], w, label="Worst Adaptive $W_{\\mathrm{est}}$", color="#2c3e50")
    ax.set_xticks(x)
    ax.set_xticklabels([labels.get(m, m) for m in df["method"]], fontsize=7.8)
    ax.set_ylim(0, 52.5)
    ax.set_ylabel("Expected Operational Loss $\\Delta J$ (Task-s)")
    ax.set_title("E3: Vulnerability Profile Across Adaptive Threats")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper center", fontsize=8.0, ncol=2, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_tierB_main_comparison.png")
    plt.close(fig)


def plot_tierB_diagnostics(res_dir: Path, fig_dir: Path):
    # Training certificate curve + Ablation + Mechanism Attribution
    cur_p = res_dir / "tierB_fsp_curves.csv"
    e4_p = res_dir / "summary_E4_mechanisms.csv"
    e5_p = res_dir / "summary_E5_ablations.csv"
    if not (cur_p.exists() and e5_p.exists()):
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    # Panel 1: Cert-FSP B_out / J_max over episodes
    ax = axes[0]
    cdf = pd.read_csv(cur_p)
    for s, g in cdf.groupby("seed"):
        ax.plot(g["episodes"] / 1e6, g["B_out_over_Jmax"], color="#1f77b4", alpha=0.35, lw=1.1)
    ax.axhline(0.2, color="#d62728", ls="--", lw=1.2, label="$B_{\\mathrm{out}}/J_{\\max} = 0.2$")
    ax.set_xlabel("Training Episodes (Millions)")
    ax.set_ylabel("$B_{\\mathrm{out}} / J_{\\max}$")
    ax.set_title("Cert-FSP Certificate Trajectory (Tier B)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel 2: E5 Ablations
    ax = axes[1]
    e5 = pd.read_csv(e5_p)
    y = np.arange(len(e5))
    ax.barh(y - 0.18, e5["W_est"], 0.35, label="Worst $W_{\\mathrm{est}}$", color="#1f77b4")
    ax.barh(y + 0.18, e5["B_out"].clip(upper=60), 0.35, label="Cert $B_{\\mathrm{out}}$", color="#ff7f0e")
    ax.set_yticks(y)
    ax.set_yticklabels(e5["method"], fontsize=8.5)
    ax.set_ylim(len(e5) - 0.3, -1.6)
    ax.set_xlim(0, 47)
    ax.set_xlabel("Task-Seconds")
    ax.set_title("E5: Algorithm Ablation Study")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(loc="upper center", ncol=2, fontsize=8.0, framealpha=0.95)

    # Panel 3: E4 Mechanism Attribution
    ax = axes[2]
    if e4_p.exists():
        e4 = pd.read_csv(e4_p)
        x = np.arange(len(e4))
        w = 0.26
        if "B3_VoIRule" in e4.columns:
            ax.bar(x - w, e4["B3_VoIRule"], w, label="B3 VoI-Rule", color="#9467bd")
        if "B4_NominalBR" in e4.columns:
            ax.bar(x, e4["B4_NominalBR"], w, label="B4 Nominal-BR", color="#e377c2")
        if "Cert_FSP" in e4.columns:
            ax.bar(x + w, e4["Cert_FSP"], w, label="Ours Cert-FSP", color="#1f77b4")
        ax.set_xticks(x)
        ax.set_xticklabels(e4["scenario"], rotation=25, ha="right", fontsize=8)
        ax.set_ylim(0, 52.5)
        ax.set_ylabel("Worst Adaptive Loss $W_{\\mathrm{est}}$ (Task-s)")
        ax.set_title("E4: Mechanism Attribution")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper center", ncol=3, fontsize=7.4, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_diagnostics_ablation_mechanisms.png")
    plt.close(fig)


def plot_heatmap(res_dir: Path, fig_dir: Path):
    hp = res_dir / "tierB_heatmap.csv"
    if not hp.exists():
        return
    df = pd.read_csv(hp)
    sub = df[(df["method"] == "Cert_FSP") & (df["phase"] == 0) & (df["step"] >= 1)].copy()
    if sub.empty:
        return
    steps = sorted(sub["step"].unique().tolist())
    # Exclude settlement step if it only has idle
    steps = [s for s in steps if (sub[sub["step"] == s]["S"].sum() + sub[sub["step"] == s]["L"].sum()) > 0]
    if not steps:
        return
    sub = sub[sub["step"].isin(steps)].copy()
    sub["tot"] = sub["idle"] + sub["S"] + sub["L"]
    sub["p_idle"] = sub["idle"] / sub["tot"]
    sub["p_S"] = sub["S"] / sub["tot"]
    sub["p_L"] = sub["L"] / sub["tot"]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), sharey=True, constrained_layout=True)
    flag_names = ["Normal (f=0)", "Fresh Anom (f=1)", "Stale (f=2)"]
    delta_s = 60.0 / (max(steps) + 2)
    step_labels = [f"t={int(round(s * delta_s))}s (n={s})" for s in steps]
    for ax, col, title in zip(axes, ["p_idle", "p_S", "p_L"], ["Idle Prob", "Short Window (S) Prob", "Long Window (L) Prob"]):
        mat = np.full((3, len(steps)), np.nan)
        for r in sub.itertuples():
            mat[int(r.flag), steps.index(int(r.step))] = getattr(r, col)
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="YlGnBu")
        for i in range(3):
            for j in range(len(steps)):
                if np.isfinite(mat[i, j]):
                    ax.text(j, i, f"{100*mat[i,j]:.1f}%", ha="center", va="center",
                            color="white" if mat[i, j] > 0.55 else "black", fontsize=9, fontweight="bold")
        ax.set_xticks(range(len(steps)))
        ax.set_xticklabels(step_labels, fontsize=8.5)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(flag_names, fontsize=8.5)
        ax.set_title(title)
    fig.colorbar(im, ax=axes, shrink=0.82, label="Action Probability")
    fig.suptitle("Cert-FSP Learned Mixed Strategy in Normal Service Phase (Hedging M2 & M3)")
    fig.savefig(fig_dir / "fig4_policy_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def plot_scalability(res_dir: Path, fig_dir: Path):
    sp = res_dir / "summary_E6_scalability.csv"
    if not sp.exists():
        return
    df = pd.read_csv(sp)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), constrained_layout=True)
    x = np.arange(len(df))
    axes[0].bar(x, df["B_out_over_Jmax"], color="#1f77b4")
    axes[0].axhline(0.2, color="#d62728", ls="--", lw=1.2, label="$B_{\\mathrm{out}}/J_{\\max}=0.2$")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["scenario"], rotation=20, ha="right", fontsize=8.5)
    axes[0].set_ylabel("$B_{\\mathrm{out}} / J_{\\max}$")
    axes[0].set_title("E6: Certificate Tightness vs. Horizon & Encoding")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend()

    col_hist = "active_hist_D" if "active_hist_D" in df.columns else "table_rows"
    axes[1].bar(x, df[col_hist], color="#ff7f0e")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df["scenario"], rotation=20, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Defender History Tree Size (Log Scale)")
    axes[1].set_title("E6: History Space Growth (Section V-F Prediction)")
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.savefig(fig_dir / "fig5_scalability_frontier.png")
    plt.close(fig)


def main():
    res_dir = Path("results")
    fig_dir = Path("figures")
    fig_dir.mkdir(exist_ok=True)
    plot_tierA(res_dir, fig_dir)
    plot_tierB_main(res_dir, fig_dir)
    plot_tierB_diagnostics(res_dir, fig_dir)
    plot_heatmap(res_dir, fig_dir)
    plot_scalability(res_dir, fig_dir)
    print("Figures saved to", fig_dir.resolve())


if __name__ == "__main__":
    main()
