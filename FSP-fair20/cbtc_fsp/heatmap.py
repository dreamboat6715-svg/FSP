"""Policy strategy heatmap extractor and plotter (§5 Figure 3 of experiment_design.md).

Visualizes Defender's learned mixed strategy probabilities for (Idle, S, L) across
(Anomaly Type x Service Phase x Slot), illustrating how Certified FSP hedges
between persistent attacks (l=2) and hit-and-run / decoy attacks (l=1).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import PHASE_NAMES, ScenarioConfig
from .observations import TabularPolicy, decode_obs_D


ANOM_LABELS = {0: "Normal", 1: "SummaryAnom", 2: "Stale"}


def summarize_policy_heatmap(
    policy_D: TabularPolicy,
    cfg: ScenarioConfig,
    link_idx: int = 0,
) -> Dict[Tuple[int, int, int], np.ndarray]:
    """Aggregate Defender policy action probabilities by (slot, anom_on_link, phase_on_link).

    Returns dict mapping (slot, anom, phase) -> [P(idle), P(S_on_link), P(L_on_link), P(other_link)].
    """
    buckets: Dict[Tuple[int, int, int], List[np.ndarray]] = defaultdict(list)

    for hist, probs in policy_D.table.items():
        slot = (len(hist) - 1) // 2
        if slot >= cfg.T:
            continue
        anoms, phases, _jstat, _res = decode_obs_D(hist[-1], cfg)
        af = anoms[link_idx]
        ph = phases[link_idx]

        p_idle = float(probs[0])
        p_S = float(probs[1 + 2 * link_idx])
        p_L = float(probs[2 + 2 * link_idx])
        p_other = max(0.0, 1.0 - p_idle - p_S - p_L)
        buckets[(slot, af, ph)].append(np.array([p_idle, p_S, p_L, p_other], dtype=np.float64))

    summary: Dict[Tuple[int, int, int], np.ndarray] = {}
    for k, vecs in buckets.items():
        summary[k] = np.mean(vecs, axis=0)
    return summary


def plot_policy_heatmap(
    policy_D: TabularPolicy,
    cfg: ScenarioConfig,
    out_path: Path,
    link_idx: int = 0,
) -> None:
    """Save §5 Figure 3: 3-panel heatmap of P(Idle), P(S), P(L) over (Anom x Phase) vs Slot."""
    summary = summarize_policy_heatmap(policy_D, cfg, link_idx=link_idx)
    row_keys = [(af, ph) for af in range(min(3, cfg.anom_levels)) for ph in (0, 3)]
    row_labels = [f"{ANOM_LABELS.get(af, str(af))} | {PHASE_NAMES[ph]}" for af, ph in row_keys]
    slots = list(range(cfg.T))

    mats = [np.full((len(row_keys), len(slots)), np.nan) for _ in range(3)]
    for r_idx, (af, ph) in enumerate(row_keys):
        for c_idx, sl in enumerate(slots):
            vec = summary.get((sl, af, ph))
            if vec is not None:
                mats[0][r_idx, c_idx] = vec[0]  # Idle
                mats[1][r_idx, c_idx] = vec[1]  # S
                mats[2][r_idx, c_idx] = vec[2]  # L

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    titles = [f"Link {link_idx+1}: P(Idle)", f"Link {link_idx+1}: P(Short S)", f"Link {link_idx+1}: P(Long L)"]
    for ax, mat, title in zip(axes, mats, titles):
        im = ax.imshow(np.nan_to_num(mat, nan=-0.05), vmin=0.0, vmax=1.0, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(range(len(slots)))
        ax.set_xticklabels([f"n={s}" for s in slots])
        ax.set_title(title)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if not np.isnan(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if mat[i, j] > 0.55 else "black")
    axes[0].set_yticks(range(len(row_keys)))
    axes[0].set_yticklabels(row_labels)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, label="Action Probability")
    fig.suptitle("Figure 3: Learned Defender Mixed Strategy Heatmap (Anom x Phase x Slot)")
    fig.tight_layout(rect=[0, 0, 0.94, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
