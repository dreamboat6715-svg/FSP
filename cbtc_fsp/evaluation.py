"""Unified [W_lo, W_hi] evaluation protocol, operational metrics, and statistical tests (§3).

Implements §3 of experiment_design.md:
1. Baseline J^0 Hoeffding lower bound on N_0 clean episodes (parallel Numba).
2. Worst-case loss upper bound W_hi = J_max * v_hi_A - J0_low via independent
   Attacker-side local-support ORLC search with Bonferroni failure probability.
3. Worst-case loss lower bound W_lo = max_{sigma_A in candidates} LCB_95(E[Delta J])
   on fresh CRN episodes across [ORLC attacker, 6 scripted attacks, B7-B9 attackers].
4. Certified separation check: W_hi(ours) < W_lo(baseline).
5. Nominal performance (6 scripted attacks + idle false-alarm overhead) & operational metrics
   (following-train braking/stop prob, P95 delays, propagation ratio, false switches, cooldown hits).
6. Paired differences, bootstrap 95% CI, and Holm-Bonferroni correction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .baselines import BaseDefenderPolicy, TabularDefenderWrapper, make_scripted_attacks
from .config import ScenarioConfig
from .fast_sim import FastCBTCEnv, nb_batch_fixed_rollout, pack_params
from .observations import TabularPolicy, encode_obs_A, encode_obs_D
from .orlc import GameAdapter, ORLCConfig, TierBAdapter, run_orlc_best_response
from .simulator import CBTCSimulator


class FullObsTierBAdapter:
    """GameAdapter wrapping CBTCSimulator so full-observation heuristics (B4, B4r)
    can also be certified by Attacker-side ORLC under Lemma 1."""

    def __init__(self, cfg: ScenarioConfig, defender: BaseDefenderPolicy) -> None:
        self.cfg = cfg
        self.defender = defender
        self.sim = CBTCSimulator(cfg)
        self.T = cfg.T
        self.A_D = cfg.num_defender_actions
        self.A_A = cfg.num_attacker_actions
        self._d_D, self._d_A = cfg.structural_support_bounds()
        self._def_D, self._def_A = cfg.default_support_bounds()
        self._last_obs = None

    def d_sw(self, player: str, hist: Tuple[int, ...], action: int, depth: int) -> int:
        return self._d_A if player == "A" else self._d_D

    def default_d_sw(self, player: str) -> int:
        return self._def_A if player == "A" else self._def_D

    def global_state_bound(self, player: str) -> int:
        return 50_000

    def reset(self, ep_seed: int) -> Tuple[int, int, List[bool], List[bool]]:
        obs = self.sim.reset(ep_seed)
        self._last_obs = obs
        return (
            encode_obs_D(obs.obs_D, self.cfg),
            encode_obs_A(obs.obs_A, self.cfg),
            obs.mask_D,
            obs.mask_A,
        )

    def step(self, a_D: int, a_A: int) -> Tuple[int, int, List[bool], List[bool], bool, float]:
        obs, term, rew, _ = self.sim.step(a_D, a_A)
        self._last_obs = obs
        return (
            encode_obs_D(obs.obs_D, self.cfg),
            encode_obs_A(obs.obs_A, self.cfg),
            obs.mask_D,
            obs.mask_A,
            term,
            rew,
        )

    def defender_action_adapter(self, hist_D: Tuple[int, ...], mask_D: List[bool], u: float) -> int:
        full_obs = self._last_obs.full_obs_D if self._last_obs is not None else None
        return self.defender.act(hist_D, mask_D, u, full_obs=full_obs)


@dataclass
class OperationalStats:
    mean_dJ: float
    se_dJ: float
    lcb95_dJ: float
    ucb95_dJ: float
    braking_prob: float
    stop_prob: float
    delay_p95_trains: List[float]
    propagation_ratio: float
    mean_false_switches: float
    mean_cooldown_hits: float
    mean_cooldown_rejections: float
    completion_rate_before_H: float


@dataclass
class PolicyEvalReport:
    name: str
    W_lo: float
    W_hi: float
    v_hi_A: float
    v_lo_A: float
    J0_mean: float
    J0_low: float
    strongest_attacker_name: str
    idle_overhead_dJ: float
    nominal_dJ: Dict[str, float]
    worst_op_stats: OperationalStats
    orlc_episodes: int
    orlc_stop_reason: str
    fallback_rate: float = 0.0
    orlc_attacker: Optional[TabularPolicy] = None


def estimate_baseline_J0(
    cfg: ScenarioConfig,
    n_episodes: int = 50_000,
    delta: float = 0.005,
    seed_start: int = 900_000_000,
) -> Tuple[float, float, np.ndarray]:
    """Estimate baseline clean J^0 mean and Hoeffding lower bound using parallel Numba rollouts.

    Returns (J0_mean, J0_low, raw_J0_samples).
    """
    ip, fp, atk_meta, det_probs = pack_params(cfg)
    aD_zero = np.zeros(cfg.T, dtype=np.int64)
    aA_zero = np.zeros(cfg.T, dtype=np.int64)
    seeds = np.arange(seed_start, seed_start + n_episodes, dtype=np.int64)
    r_samples = nb_batch_fixed_rollout(seeds, ip, fp, atk_meta, det_probs, aD_zero, aA_zero)
    J_samples = r_samples * cfg.J_max
    mean_J0 = float(J_samples.mean())
    # Hoeffding one-sided lower bound for bounded J in [0, J_max]
    hoeff = cfg.J_max * math.sqrt(math.log(1.0 / max(delta, 1e-12)) / (2.0 * max(1, n_episodes)))
    J0_low = max(0.0, mean_J0 - hoeff)
    return mean_J0, J0_low, J_samples


def evaluate_pair_crn(
    cfg: ScenarioConfig,
    defender: BaseDefenderPolicy,
    attacker: TabularPolicy | Callable[[Tuple[int, ...], List[bool], float], int],
    n_episodes: int = 2000,
    seed_start: int = 700_000_000,
) -> OperationalStats:
    """Evaluate (defender, attacker) paired with clean baseline under identical CRN seeds."""
    use_py = defender.uses_full_obs
    is_tab_atk = isinstance(attacker, TabularPolicy)
    rng_pol = np.random.default_rng(seed_start % (1 << 31))

    # Baseline clean runs on exact same CRN seeds (fast Numba batch!)
    ip, fp, atk_meta, det_probs = pack_params(cfg)
    seeds = np.arange(seed_start, seed_start + n_episodes, dtype=np.int64)
    base_r = nb_batch_fixed_rollout(
        seeds, ip, fp, atk_meta, det_probs,
        np.zeros(cfg.T, dtype=np.int64), np.zeros(cfg.T, dtype=np.int64),
    )
    base_J = base_r * cfg.J_max
    # Unobstructed baseline completion time per train (for delay P95 & propagation ratio)
    sim_ref = CBTCSimulator(cfg)
    _, met_clean0 = sim_ref.run_episode(lambda h, m, f, s: 0, lambda h, m, s: 0, episode_seed=seed_start)
    base_C = np.array(met_clean0.completion_times, dtype=np.float64)

    dJ_arr = np.empty(n_episodes, dtype=np.float64)
    delays_all = np.empty((n_episodes, cfg.num_trains), dtype=np.float64)
    braked_cnt = 0
    stopped_cnt = 0
    false_sw_tot = 0.0
    cd_hits_tot = 0.0
    cd_rej_tot = 0.0
    comp_rate_tot = 0.0

    if use_py:
        sim = CBTCSimulator(cfg)
        for idx in range(n_episodes):
            ep_seed = int(seeds[idx])
            obs = sim.reset(ep_seed)
            hD = (encode_obs_D(obs.obs_D, cfg),)
            hA = (encode_obs_A(obs.obs_A, cfg),)
            met = None
            for _ in range(cfg.T):
                uD = float(rng_pol.random())
                uA = float(rng_pol.random())
                aD = defender.act(hD, obs.mask_D, uD, full_obs=obs.full_obs_D)
                aA = attacker.sample(hA, obs.mask_A, uA) if is_tab_atk else attacker(hA, obs.mask_A, uA)
                obs, term, _, met = sim.step(aD, aA)
                if term:
                    break
                hD = hD + (aD, encode_obs_D(obs.obs_D, cfg))
                hA = hA + (aA, encode_obs_A(obs.obs_A, cfg))
            assert met is not None
            dJ_arr[idx] = met.total_J - base_J[idx]
            delays_all[idx] = np.maximum(0.0, np.array(met.completion_times) - base_C)
            if any(met.braked[1:]):
                braked_cnt += 1
            if any(met.stopped_enroute[1:]):
                stopped_cnt += 1
            false_sw_tot += met.false_switches
            cd_hits_tot += met.cooldown_hits
            cd_rej_tot += met.cooldown_rejections
            comp_rate_tot += sum(1 for d in met.completed_before_H if d) / cfg.num_trains
    else:
        env = FastCBTCEnv(cfg)
        A_D, A_A = cfg.num_defender_actions, cfg.num_attacker_actions
        for idx in range(n_episodes):
            ep_seed = int(seeds[idx])
            oD, oA, bmD, bmA = env.reset(ep_seed)
            hD = (oD,)
            hA = (oA,)
            for _ in range(cfg.T):
                mD = [bool((bmD >> a) & 1) for a in range(A_D)]
                mA = [bool((bmA >> a) & 1) for a in range(A_A)]
                uD = float(rng_pol.random())
                uA = float(rng_pol.random())
                aD = defender.act(hD, mD, uD, full_obs=None)
                aA = attacker.sample(hA, mA, uA) if is_tab_atk else attacker(hA, mA, uA)
                oD, oA, bmD, bmA, term, _ = env.step(aD, aA)
                if term:
                    break
                hD = hD + (aD, oD)
                hA = hA + (aA, oA)
            met = env.get_metrics()
            dJ_arr[idx] = met["total_J"] - base_J[idx]
            delays_all[idx] = np.maximum(0.0, met["comp_times"] - base_C)
            if met["braked_follower"] > 0.5:
                braked_cnt += 1
            false_sw_tot += met["false_switches"]
            cd_hits_tot += met["cooldown_hits"]
            cd_rej_tot += met["cooldown_rejections"]
            comp_rate_tot += met["completed_frac"]

    mean_dJ = float(dJ_arr.mean())
    se_dJ = float(dJ_arr.std(ddof=1) / math.sqrt(max(1, n_episodes))) if n_episodes > 1 else 0.0
    lcb95 = mean_dJ - 1.96 * se_dJ
    ucb95 = mean_dJ + 1.96 * se_dJ

    delay_p95 = [float(np.percentile(delays_all[:, i], 95)) for i in range(cfg.num_trains)]
    mean_d_tr2 = float(delays_all[:, 1].mean()) if cfg.num_trains >= 2 else 0.0
    mean_d_tr3 = float(delays_all[:, 2].mean()) if cfg.num_trains >= 3 else 0.0
    prop_ratio = mean_d_tr3 / mean_d_tr2 if mean_d_tr2 > 1e-6 else 0.0

    return OperationalStats(
        mean_dJ=mean_dJ,
        se_dJ=se_dJ,
        lcb95_dJ=lcb95,
        ucb95_dJ=ucb95,
        braking_prob=braked_cnt / max(1, n_episodes),
        stop_prob=stopped_cnt / max(1, n_episodes),
        delay_p95_trains=delay_p95,
        propagation_ratio=prop_ratio,
        mean_false_switches=false_sw_tot / max(1, n_episodes),
        mean_cooldown_hits=cd_hits_tot / max(1, n_episodes),
        mean_cooldown_rejections=cd_rej_tot / max(1, n_episodes),
        completion_rate_before_H=comp_rate_tot / max(1, n_episodes),
    )


def evaluate_defender_unified(
    cfg: ScenarioConfig,
    defender: BaseDefenderPolicy,
    n_eval_orlc: int = 30_000,
    n_eval_lo: int = 1500,
    n_eval_j0: int = 20_000,
    delta_eval: float = 0.005,
    extra_attackers: Optional[Dict[str, TabularPolicy | Callable]] = None,
    reward_range: Tuple[float, float] = (0.0, 1.0),
    zero_det_radius: bool = False,
    use_bernstein_terminal: bool = False,
    seed: int = 42,
) -> PolicyEvalReport:
    """Compute unified certified worst-case interval [W_lo, W_hi] and operational metrics (§3)."""
    if isinstance(defender, TabularDefenderWrapper):
        defender.policy.reset_stats()

    # 1. Baseline J^0 Hoeffding lower bound
    J0_mean, J0_low, _ = estimate_baseline_J0(cfg, n_episodes=n_eval_j0, delta=delta_eval * 0.5)

    # 2. Independent Attacker-side local-support ORLC search for W_hi
    if defender.uses_full_obs:
        adapter = FullObsTierBAdapter(cfg, defender)
        opp_callable = adapter.defender_action_adapter
    else:
        adapter = TierBAdapter(cfg)
        opp_callable = defender

    orlc_res = run_orlc_best_response(
        adapter=adapter,
        player="A",
        opponent_policy=opp_callable,
        cfg=ORLCConfig(
            delta=delta_eval * 0.5,
            eta=0.01,
            max_episodes=n_eval_orlc,
            reward_range=reward_range,
            zero_det_radius=zero_det_radius,
            use_bernstein_terminal=use_bernstein_terminal,
            seed=seed + 1001,
        ),
    )
    W_hi = max(0.0, cfg.J_max * orlc_res.v_hi - J0_low)

    # 3. Candidate attackers for W_lo + nominal table
    scripted = make_scripted_attacks(cfg)
    nominal_dJ: Dict[str, float] = {}
    cand_stats: Dict[str, OperationalStats] = {}

    for atk_name, atk_fn in scripted.items():
        st = evaluate_pair_crn(cfg, defender, atk_fn, n_episodes=n_eval_lo, seed_start=700_000_000 + seed * 1000)
        nominal_dJ[atk_name] = st.mean_dJ
        if atk_name != "idle":
            cand_stats[atk_name] = st

    # ORLC-discovered attacker
    st_orlc = evaluate_pair_crn(cfg, defender, orlc_res.policy, n_episodes=n_eval_lo, seed_start=700_000_000 + seed * 1000)
    cand_stats["ORLC_BR"] = st_orlc

    if extra_attackers:
        for ename, efn in extra_attackers.items():
            cand_stats[ename] = evaluate_pair_crn(cfg, defender, efn, n_episodes=n_eval_lo, seed_start=700_000_000 + seed * 1000)

    # Strongest attacker by LCB95
    strongest_name = max(cand_stats.keys(), key=lambda k: cand_stats[k].lcb95_dJ)
    worst_st = cand_stats[strongest_name]
    W_lo = max(0.0, worst_st.lcb95_dJ)

    fb_rate = defender.policy.fallback_rate if isinstance(defender, TabularDefenderWrapper) else 0.0

    return PolicyEvalReport(
        name=defender.name,
        W_lo=W_lo,
        W_hi=W_hi,
        v_hi_A=orlc_res.v_hi,
        v_lo_A=orlc_res.v_lo,
        J0_mean=J0_mean,
        J0_low=J0_low,
        strongest_attacker_name=strongest_name,
        idle_overhead_dJ=nominal_dJ["idle"],
        nominal_dJ=nominal_dJ,
        worst_op_stats=worst_st,
        orlc_episodes=orlc_res.episodes_used,
        orlc_stop_reason=orlc_res.stop_reason,
        fallback_rate=fb_rate,
        orlc_attacker=orlc_res.policy,
    )


def paired_bootstrap_ci(
    x: Sequence[float],
    y: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float, float]:
    """Paired difference (x - y): returns (mean_diff, ci_lo, ci_hi, two_sided_p_value)."""
    diffs = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    n = len(diffs)
    mean_d = float(diffs.mean())
    if n <= 1:
        return mean_d, mean_d, mean_d, 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo = float(np.percentile(boot_means, 100.0 * alpha / 2.0))
    ci_hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    # Two-sided bootstrap p-value for H0: mean_diff == 0
    p_pos = float((boot_means >= 0.0).mean())
    p_neg = float((boot_means <= 0.0).mean())
    p_val = min(1.0, 2.0 * min(p_pos, p_neg))
    return mean_d, ci_lo, ci_hi, p_val


def holm_correction(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values (§3)."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = p_values[idx] * float(m - rank)
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj.tolist()
