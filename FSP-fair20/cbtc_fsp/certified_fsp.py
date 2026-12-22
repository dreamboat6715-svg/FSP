"""Certified FSP (Fictitious Self-Play with Policy-Certificate Verification) and Ablations A1–A6.

Implements Theorem 1, Theorem 2, Eqs. (19)–(20), and Ablations A1–A6 of experiment_design.md:
- Outer FSP loop over rounds r = 1, 2, ... up to total episode budget N_max:
    1. Run local-support ORLC best response for Attacker against avg Defender bar_sigma_D^{r-1}
       -> yields [v_lo_A, v_hi_A] and BR pi_A^r.
    2. Run local-support ORLC best response for Defender against avg Attacker bar_sigma_A^{r-1}
       -> yields [v_lo_D, v_hi_D] and BR pi_D^r.
    3. Update running certificates (monotonically non-increasing):
       v_hi_A_min = min_{r' <= r} v_hi_A^{r'}
       v_hi_D_min = min_{r' <= r} v_hi_D^{r'}
       B_out_norm = min(1.0, max(0.0, v_hi_A_min + v_hi_D_min - 1.0))
       Track best-certified Defender policy sigma_D_best = argmin_{r'} v_hi_A^{r'}.
    4. Supervised averaging update of bar_sigma_D^r and bar_sigma_A^r using unbiased
       realization-weighted trajectories against reference opponent xi_{-k} (uniform policy).
- Ablations:
    * A1: Global ORLC bonus (S = S_bar)
    * A2: Default support bound d_sw = D^+_k
    * A3: Direct reuse of the action counts from response-learning trajectories
    * A4: Output last-round policy instead of argmin v_hi_A
    * A5: Uncapped per-round episodes (n_r = inf)
    * A6: Constant precision target eta_r = eta_0 (no tightening schedule)
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .observations import TabularPolicy
from .orlc import GameAdapter, ORLCConfig, ORLCResult, run_orlc_best_response


@dataclass
class CertifiedFSPConfig:
    total_budget: int = 200_000
    delta_tr: float = 0.05
    max_rounds: int = 40
    # Per-round episode cap n_r (set None for A5)
    round_cap_base: Optional[int] = 10_000
    round_cap_growth: float = 1.25
    # Precision schedule eta_r = eta_0 / (r ** eta_decay) (set eta_decay=0.0 for A6)
    eta_0: float = 0.25
    eta_decay: float = 0.5
    # Supervised averaging rollouts per round against reference opponent xi_{-k}
    avg_samples_per_round: int = 500
    # Ablations A1–A6
    ablation_A1_global_bonus: bool = False
    ablation_A2_default_d_sw: bool = False
    ablation_A3_reuse_search_traj: bool = False
    ablation_A4_output_last: bool = False
    ablation_A5_no_round_cap: bool = False
    ablation_A6_constant_eta: bool = False
    # Optional §7 tightenings
    zero_det_radius: bool = False
    use_bernstein_terminal: bool = False
    reward_range: Tuple[float, float] = (0.0, 1.0)
    seed: int = 0


@dataclass
class RoundCheckpoint:
    round_idx: int
    total_episodes: int
    eta_r: float
    # Attacker ORLC vs bar_sigma_D^{r-1}
    v_lo_A: float
    v_hi_A: float
    stop_A: str
    hist_A: int
    # Defender ORLC vs bar_sigma_A^{r-1} (in reward space 1 - loss)
    v_lo_D: float
    v_hi_D: float
    stop_D: str
    hist_D: int
    # Cumulative monotonic certificate
    v_hi_A_min: float
    v_hi_D_min: float
    B_out_norm: float
    # Policy snapshots (optional for E1/E2 exact evaluation on Tier A)
    sigma_D_eval: Optional[TabularPolicy] = None
    sigma_A_eval: Optional[TabularPolicy] = None
    br_A_policy: Optional[TabularPolicy] = None
    br_D_policy: Optional[TabularPolicy] = None
    best_sigma_D: Optional[TabularPolicy] = None


@dataclass
class CertifiedFSPResult:
    output_policy_D: TabularPolicy
    output_policy_A: TabularPolicy
    last_policy_D: TabularPolicy
    best_policy_D: TabularPolicy
    v_hi_A_min: float
    v_hi_D_min: float
    B_out_norm: float
    total_episodes: int
    rounds_completed: int
    stop_reason: str
    checkpoints: List[RoundCheckpoint] = field(default_factory=list)
    stored_histories_D: int = 0
    stored_histories_A: int = 0


def _collect_supervised_update(
    adapter: GameAdapter,
    player: str,
    br_policy: TabularPolicy,
    ref_opponent: TabularPolicy,
    action_counts: Dict[Tuple[int, ...], np.ndarray],
    n_episodes: int,
    rng: np.random.Generator,
    weight: float = 1.0,
) -> int:
    """Collect unbiased realization-weighted action counts for `player` playing `br_policy`
    against fixed reference opponent `ref_opponent` (uniform xi_{-k}).

    Wait: why does playing br_policy against fixed xi_{-k} and accumulating counts across
    rounds r=1..R with equal weight per round give the exact uniform average realization plan
    (1/R) sum_{r=1}^R x_k^{(r)}?
    Because at every info set h_k, expected visit count in round r is:
        E[visits_r(h_k)] = n_episodes * P_{xi_{-k}, chance}(h_k) * x_k^{(r)}(h_k)
    and expected count of (h_k, a) is:
        E[counts_r(h_k, a)] = n_episodes * P_{xi_{-k}, chance}(h_k) * x_k^{(r)}(h_k, a).
    Summing over rounds r=1..R, the fixed common factor P_{xi_{-k}, chance}(h_k) cancels out
    identically in sum_r counts_r(h_k, a) / sum_r visits_r(h_k) = bar_x_k(h_k, a) / bar_x_k(h_k)!
    """
    n_act = adapter.A_A if player == "A" else adapter.A_D
    T = adapter.T

    for _ in range(n_episodes):
        ep_seed = int(rng.integers(0, (1 << 62) - 1))
        oD, oA, mD, mA = adapter.reset(ep_seed)
        hD: Tuple[int, ...] = (oD,)
        hA: Tuple[int, ...] = (oA,)
        for _slot in range(T):
            uD = float(rng.random())
            uA = float(rng.random())
            if player == "D":
                aD = br_policy.sample(hD, mD, uD)
                aA = ref_opponent.sample(hA, mA, uA)
                cnt = action_counts.get(hD)
                if cnt is None:
                    cnt = np.zeros(n_act, dtype=np.float64)
                    action_counts[hD] = cnt
                cnt[aD] += weight
            else:
                aD = ref_opponent.sample(hD, mD, uD)
                aA = br_policy.sample(hA, mA, uA)
                cnt = action_counts.get(hA)
                if cnt is None:
                    cnt = np.zeros(n_act, dtype=np.float64)
                    action_counts[hA] = cnt
                cnt[aA] += weight
            noD, noA, mD, mA, term, _ = adapter.step(aD, aA)
            if term:
                break
            hD = hD + (aD, noD)
            hA = hA + (aA, noA)
    return n_episodes


def _counts_to_policy(action_counts: Dict[Tuple[int, ...], np.ndarray], n_actions: int) -> TabularPolicy:
    pol = TabularPolicy(n_actions)
    for h, cnt in action_counts.items():
        s = cnt.sum()
        if s > 0.0:
            pol.set_probs(h, cnt / s)
    return pol


def run_certified_fsp(
    adapter: GameAdapter,
    cfg: CertifiedFSPConfig,
    keep_checkpoint_policies: bool = False,
) -> CertifiedFSPResult:
    """Run Certified FSP (or any ablation A1–A6) on Tier A or Tier B."""
    rng = np.random.default_rng(cfg.seed)

    # Initial uniform policies xi_D, xi_A (empty TabularPolicy falls back to uniform feasible)
    xi_D = TabularPolicy(adapter.A_D)
    xi_A = TabularPolicy(adapter.A_A)

    avg_D = xi_D.copy()
    avg_A = xi_A.copy()

    # Reservoir / cumulative action counts for supervised averaging (seeded with initial xi weight=1)
    counts_D: Dict[Tuple[int, ...], np.ndarray] = {}
    counts_A: Dict[Tuple[int, ...], np.ndarray] = {}

    v_hi_A_min = 1.0
    v_hi_D_min = 1.0
    best_policy_D = avg_D.copy()
    best_policy_A = avg_A.copy()

    total_eps = 0
    checkpoints: List[RoundCheckpoint] = []
    stop_reason = "max_rounds"

    # Seed initial uniform policy in counts so round 1 mixes (xi, br_1) cleanly
    init_avg_eps = min(cfg.avg_samples_per_round, max(50, cfg.total_budget // 40))
    if init_avg_eps > 0 and total_eps + 2 * init_avg_eps < cfg.total_budget:
        total_eps += _collect_supervised_update(adapter, "D", xi_D, xi_A, counts_D, init_avg_eps, rng)
        total_eps += _collect_supervised_update(adapter, "A", xi_A, xi_D, counts_A, init_avg_eps, rng)

    for r in range(1, cfg.max_rounds + 1):
        rem_budget = cfg.total_budget - total_eps
        if rem_budget < 200:
            stop_reason = "budget_exhausted"
            break

        # Anytime failure budget allocation across rounds: sum_{r>=1} 6/(pi^2 r^2) = 1
        # Split equally between Attacker ORLC and Defender ORLC
        delta_r = (cfg.delta_tr * 0.5) * (6.0 / (math.pi * math.pi * float(r * r)))

        # Precision target schedule eta_r (A6 keeps constant eta_0)
        if cfg.ablation_A6_constant_eta:
            eta_r = cfg.eta_0
        else:
            eta_r = cfg.eta_0 / (float(r) ** cfg.eta_decay)

        # Per-round episode cap n_r (A5 removes cap)
        if cfg.ablation_A5_no_round_cap or cfg.round_cap_base is None:
            cap_each = rem_budget // 2
        else:
            raw_cap = int(cfg.round_cap_base * (cfg.round_cap_growth ** (r - 1)))
            reserve = 0 if cfg.ablation_A3_reuse_search_traj else 2 * cfg.avg_samples_per_round
            cap_each = min(raw_cap, max(100, (rem_budget - reserve) // 2))
            if cap_each < 100:
                cap_each = rem_budget // 2

        # Snapshot current average policies being certified in round r
        cur_avg_D = avg_D.copy()
        cur_avg_A = avg_A.copy()

        # 1. Attacker ORLC best response against cur_avg_D
        orlc_cfg_A = ORLCConfig(
            delta=delta_r,
            eta=eta_r,
            max_episodes=cap_each,
            use_global_bonus=cfg.ablation_A1_global_bonus,
            use_default_d_sw=cfg.ablation_A2_default_d_sw,
            zero_det_radius=cfg.zero_det_radius,
            use_bernstein_terminal=cfg.use_bernstein_terminal,
            reward_range=cfg.reward_range,
            seed=cfg.seed + r * 10007 + 1,
        )
        res_A = run_orlc_best_response(adapter, "A", cur_avg_D, orlc_cfg_A)
        total_eps += res_A.episodes_used

        # 2. Defender ORLC best response against cur_avg_A
        rem_after_A = cfg.total_budget - total_eps
        if rem_after_A < 50:
            stop_reason = "budget_exhausted"
            break
        cap_D = min(cap_each, rem_after_A)
        orlc_cfg_D = ORLCConfig(
            delta=delta_r,
            eta=eta_r,
            max_episodes=cap_D,
            use_global_bonus=cfg.ablation_A1_global_bonus,
            use_default_d_sw=cfg.ablation_A2_default_d_sw,
            zero_det_radius=cfg.zero_det_radius,
            use_bernstein_terminal=cfg.use_bernstein_terminal,
            reward_range=cfg.reward_range,
            seed=cfg.seed + r * 10007 + 2,
        )
        res_D = run_orlc_best_response(adapter, "D", cur_avg_A, orlc_cfg_D)
        total_eps += res_D.episodes_used

        # 3. Update monotonic certificates & track best-certified policy
        if res_A.v_hi <= v_hi_A_min:
            v_hi_A_min = res_A.v_hi
            best_policy_D = cur_avg_D.copy()
        if res_D.v_hi <= v_hi_D_min:
            v_hi_D_min = res_D.v_hi
            best_policy_A = cur_avg_A.copy()

        B_out_norm = min(1.0, max(0.0, v_hi_A_min + v_hi_D_min - 1.0))

        cp = RoundCheckpoint(
            round_idx=r,
            total_episodes=total_eps,
            eta_r=eta_r,
            v_lo_A=res_A.v_lo,
            v_hi_A=res_A.v_hi,
            stop_A=res_A.stop_reason,
            hist_A=res_A.num_histories,
            v_lo_D=res_D.v_lo,
            v_hi_D=res_D.v_hi,
            stop_D=res_D.stop_reason,
            hist_D=res_D.num_histories,
            v_hi_A_min=v_hi_A_min,
            v_hi_D_min=v_hi_D_min,
            B_out_norm=B_out_norm,
            sigma_D_eval=cur_avg_D if keep_checkpoint_policies else None,
            sigma_A_eval=cur_avg_A if keep_checkpoint_policies else None,
            br_A_policy=res_A.policy if keep_checkpoint_policies else None,
            br_D_policy=res_D.policy if keep_checkpoint_policies else None,
            best_sigma_D=best_policy_D.copy() if keep_checkpoint_policies else None,
        )
        checkpoints.append(cp)

        # 4. Supervised averaging update
        if cfg.ablation_A3_reuse_search_traj:
            for result, counts, size in ((res_D,counts_D,adapter.A_D),(res_A,counts_A,adapter.A_A)):
                for (h,act),visits in result.visit_counts.items():
                    if visits:
                        if h not in counts:
                            counts[h]=np.zeros(size)
                        counts[h][act]+=visits
            avg_D = _counts_to_policy(counts_D, adapter.A_D)
            avg_A = _counts_to_policy(counts_A, adapter.A_A)
            continue
        rem_for_avg = cfg.total_budget - total_eps
        n_avg = min(cfg.avg_samples_per_round, rem_for_avg // 2)
        if n_avg >= 10:
            opp_for_D, opp_for_A = xi_A, xi_D
            total_eps += _collect_supervised_update(adapter, "D", res_D.policy, opp_for_D, counts_D, n_avg, rng)
            total_eps += _collect_supervised_update(adapter, "A", res_A.policy, opp_for_A, counts_A, n_avg, rng)
            avg_D = _counts_to_policy(counts_D, adapter.A_D)
            avg_A = _counts_to_policy(counts_A, adapter.A_A)

    output_D = avg_D if cfg.ablation_A4_output_last else best_policy_D
    output_A = avg_A if cfg.ablation_A4_output_last else best_policy_A
    if cfg.ablation_A4_output_last:
        v_hi_A_min, v_hi_D_min = cfg.reward_range[1], 1.0 - cfg.reward_range[0]

    return CertifiedFSPResult(
        output_policy_D=output_D,
        output_policy_A=output_A,
        last_policy_D=avg_D,
        best_policy_D=best_policy_D,
        v_hi_A_min=v_hi_A_min,
        v_hi_D_min=v_hi_D_min,
        B_out_norm=min(1.0, max(0.0, v_hi_A_min + v_hi_D_min - 1.0)),
        total_episodes=total_eps,
        rounds_completed=len(checkpoints),
        stop_reason=stop_reason,
        checkpoints=checkpoints,
        stored_histories_D=len(output_D.table),
        stored_histories_A=len(output_A.table),
    )
