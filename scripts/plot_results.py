#!/usr/bin/env python3
"""Generate publication-ready figures and Markdown tables from saved Tier A & Tier B JSON results (§5)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_tier_a(tier_a_path: Path, fig_dir: Path) -> None:
    if not tier_a_path.exists():
        return
    data = json.loads(tier_a_path.read_text(encoding="utf-8"))

    # Fig 4: E1 coverage & true gap vs B_out scatter
    e1 = data.get("E1", {})
    if "deltas" in e1:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        deltas = sorted(e1["deltas"].keys(), key=float)
        viol_rates = [e1["deltas"][d]["violation_rate"] for d in deltas]
        targets = [float(d) for d in deltas]
        x = np.arange(len(deltas))
        axes[0].bar(x - 0.15, viol_rates, width=0.3, label="Empirical violation rate", color="#2b6cb0")
        axes[0].bar(x + 0.15, targets, width=0.3, label=r"Target $\delta_{\rm tr}$", color="#e53e3e", alpha=0.7)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([rf"$\delta={d}$" for d in deltas])
        axes[0].set_ylabel("Violation rate")
        axes[0].set_title("E1: Finite-Sample Simultaneous Coverage (Tier A)")
        axes[0].legend()

        for d in deltas:
            pts = e1["deltas"][d].get("scatter_true_gap_vs_B_out", [])
            if pts:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                axes[1].scatter(xs, ys, alpha=0.7, label=rf"$\delta={d}$")
        lim = max(0.05, max((p[1] for d in deltas for p in e1["deltas"][d].get("scatter_true_gap_vs_B_out", [])), default=0.5))
        axes[1].plot([0, lim], [0, lim], "k--", lw=1, label=r"$B_{\rm out}/J_{\max} = \mathrm{gap}$")
        axes[1].set_xlabel(r"Exact gap $(W_q - V^*_q)/J_{\max}$")
        axes[1].set_ylabel(r"Certificate $B_{\rm out}/J_{\max}$")
        axes[1].set_title("E1: Certificate vs Exact Gap")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "fig4_e1_coverage_scatter.png", dpi=180)
        plt.close(fig)

    # Fig 2: E2 convergence curves
    e2 = data.get("E2", {})
    if "certified_fsp" in e2 and e2["certified_fsp"]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        cfsp = e2["certified_fsp"]
        ax.plot([p["episodes"] for p in cfsp], [p["B_out_norm"] for p in cfsp], "o-", label=r"Certified FSP ($B_{\rm out}/J_{\max}$)", lw=2)
        ax.plot([p["episodes"] for p in cfsp], [p["nash_conv"] for p in cfsp], "s--", label=r"Certified FSP (Exact $G_r$)", lw=1.8)
        for key, label in [("B7_uncertified_fsp", "B7 Uncertified FSP"), ("B8_psro", "B8 PSRO"), ("B9_osmccfr", "B9 OS-MCCFR")]:
            pts = e2.get(key, [])
            if pts:
                ax.plot([p["episodes"] for p in pts], [p["nash_conv"] for p in pts], ".-", label=f"{label} (Exact $G_r$)")
        ax.set_xlabel("Simulation Episodes")
        ax.set_ylabel("Normalized Exploitability / Certificate")
        ax.set_title("E2: Convergence on Exact Tier A Game")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "fig2_e2_convergence.png", dpi=180)
        plt.close(fig)


def plot_tier_b(tier_b_path: Path, fig_dir: Path) -> None:
    if not tier_b_path.exists():
        return
    data = json.loads(tier_b_path.read_text(encoding="utf-8"))

    # Fig 1: E3 [W_lo, W_hi] certified intervals
    e3 = data.get("E3", {})
    if "summary" in e3:
        methods = list(e3["summary"].keys())
        w_lo = [e3["summary"][m]["W_lo_mean"] for m in methods]
        w_hi = [e3["summary"][m]["W_hi_mean"] for m in methods]
        y = np.arange(len(methods))
        fig, ax = plt.subplots(figsize=(9, 5.2))
        for i, m in enumerate(methods):
            color = "#2b6cb0" if m == "Certified_FSP" else "#718096"
            ax.plot([w_lo[i], w_hi[i]], [y[i], y[i]], color=color, lw=4 if m == "Certified_FSP" else 2.5)
            ax.scatter([w_lo[i]], [y[i]], color=color, marker="|", s=120, zorder=3)
            ax.scatter([w_hi[i]], [y[i]], color=color, marker="|", s=120, zorder=3)
        ax.axvline(w_hi[0], color="#2b6cb0", linestyle="--", alpha=0.6, label=r"$W_{\rm hi}$ (Certified FSP)")
        ax.set_yticks(y)
        ax.set_yticklabels(methods)
        ax.invert_yaxis()
        ax.set_xlabel(r"Worst-Case Expected Delay Loss $[W_{\rm lo}, W_{\rm hi}]$ (task$\cdot$s)")
        ax.set_title("E3: Certified Worst-Case Loss Intervals Across Methods (Tier B)")
        ax.grid(True, axis="x", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "fig1_e3_certified_intervals.png", dpi=180)
        plt.close(fig)

    # Fig 5: E6 scalability boundary
    e6 = data.get("E6", {})
    if "sweep_T" in e6:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        st = e6["sweep_T"]
        Ts = [x["T"] for x in st]
        axes[0].semilogy(Ts, [x["predicted_eps_B_le_0.2"] for x in st], "o-", label=r"Predicted $4\bar{c}\Phi_D^2 / 0.2^2$")
        axes[0].set_xlabel("Horizon T (fixed H=60s)")
        axes[0].set_ylabel("Predicted Episodes (log scale)")
        axes[0].set_title(r"E6: Sample Complexity vs Horizon $T$")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        axes[1].plot(Ts, [x["B_out_over_Jmax"] for x in st], "s-", color="#c53030", label=r"Probe $B_{\rm out}/J_{\max}$")
        axes[1].axhline(1.0, color="k", linestyle="--", alpha=0.5, label="Trivial bound (1.0)")
        axes[1].set_xlabel("Horizon T (fixed H=60s)")
        axes[1].set_ylabel(r"$B_{\rm out} / J_{\max}$")
        axes[1].set_title("E6: Certificate Trivialization Boundary")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "fig5_e6_scalability.png", dpi=180)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot paper figures from JSON outputs")
    parser.add_argument("--tier-a", type=str, default="results/tier_a_results.json")
    parser.add_argument("--tier-b", type=str, default="results/tier_b_results.json")
    parser.add_argument("--fig-dir", type=str, default="results/figures")
    args = parser.parse_args()

    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_tier_a(Path(args.tier_a), fig_dir)
    plot_tier_b(Path(args.tier_b), fig_dir)
    print(f"Figures saved to {fig_dir}")


if __name__ == "__main__":
    main()
