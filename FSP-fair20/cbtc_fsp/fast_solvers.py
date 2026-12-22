"""Pure-Numba fast solvers for Tier B: Certified FSP (Algorithm 1), B4a (Nominal-RL),
B4b (DR-RL), B5 (Vanilla FSP [5]), and B6 (OS-MCCFR).

All learning solvers share the exact same observation/action interface (Eq. 11) and total
episode budget N_max, running at ~50,000–100,000 episodes/sec per core in Numba.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from numba import njit

from .config import ScenarioConfig
from .fast_orlc import (
    CompiledTrie,
    OPP_SCRIPT_MIX,
    OPP_SCRIPT_S1,
    OPP_TRIE,
    OPP_UNIFORM,
    _nb_scripted_attacker,
    _nb_xorshift64,
    _sample_from_trie,
    _sample_uniform_from_mask,
    _trie_lookup_root,
    _trie_step,
    compile_policy_to_trie,
    extract_tabular_policy_from_tree,
    nb_run_orlc_tier_b,
)
from .fast_sim import nb_encode_obs_and_masks, nb_init_state, nb_step_one_slot, pack_params
from .observations import TabularPolicy


# ---------------------------------------------------------------------------
# Pure-Numba Supervised Averaging Rollouts (Section IV-C, Table IV)
# ---------------------------------------------------------------------------

@njit(cache=True)
def nb_collect_supervised_trajs(
    player_is_A: int,
    n_episodes: int,
    seed: np.int64,
    ip: np.ndarray,
    fp: np.ndarray,
    atk_meta: np.ndarray,
    det_probs: np.ndarray,
    # Player policy trie (if pol_is_uniform != 0, plays uniform xi_k)
    pol_is_uniform: int,
    p_es: np.ndarray, p_ee: np.ndarray, p_ek: np.ndarray, p_ed: np.ndarray,
    p_ro: np.ndarray, p_rn: np.ndarray, p_pr: np.ndarray, p_hp: np.ndarray,
    # Reference opponent (OPP_UNIFORM for unbiased xi_{-k}, or OPP_TRIE for Ablation A3)
    opp_is_trie: int,
    o_es: np.ndarray, o_ee: np.ndarray, o_ek: np.ndarray, o_ed: np.ndarray,
    o_ro: np.ndarray, o_rn: np.ndarray, o_pr: np.ndarray, o_hp: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Roll out `n_episodes` of (player_policy, ref_opponent) and return (obs_hist, act_hist) arrays (N, T)."""
    T = ip[2]
    A_D = ip[17]
    A_A = ip[18]
    p_n_act = A_A if player_is_A != 0 else A_D
    o_n_act = A_D if player_is_A != 0 else A_A

    obs_hist = np.zeros((n_episodes, T), dtype=np.int64)
    act_hist = np.zeros((n_episodes, T), dtype=np.int64)

    rng_s = np.uint64(seed + 987654321)
    if rng_s == np.uint64(0):
        rng_s = np.uint64(1)

    for ep in range(n_episodes):
        rng_s, _ = _nb_xorshift64(rng_s)
        ep_seed = np.int64(rng_s & np.uint64(0x3FFFFFFFFFFFFFFF))
        st = nb_init_state(ep_seed, ip, fp)
        oD, oA, mD, mA = nb_encode_obs_and_masks(
            ip, fp, atk_meta, st[7], st[13], st[14], st[15], st[18], st[23], st[24]
        )

        p_nid = -1
        if pol_is_uniform == 0:
            p_nid = _trie_lookup_root(oA if player_is_A != 0 else oD, p_ro, p_rn)
        o_nid = -1
        if opp_is_trie != 0:
            o_nid = _trie_lookup_root(oD if player_is_A != 0 else oA, o_ro, o_rn)

        for sl in range(T):
            rng_s, uP = _nb_xorshift64(rng_s)
            rng_s, uO = _nb_xorshift64(rng_s)
            p_obs = oA if player_is_A != 0 else oD
            p_mask = mA if player_is_A != 0 else mD
            o_mask = mD if player_is_A != 0 else mA

            if pol_is_uniform != 0:
                aP = _sample_uniform_from_mask(p_mask, p_n_act, uP)
            else:
                aP, _ = _sample_from_trie(p_nid, p_mask, p_n_act, p_pr, p_hp, uP)

            if opp_is_trie != 0:
                aO, _ = _sample_from_trie(o_nid, o_mask, o_n_act, o_pr, o_hp, uO)
            else:
                aO = _sample_uniform_from_mask(o_mask, o_n_act, uO)

            obs_hist[ep, sl] = p_obs
            act_hist[ep, sl] = aP

            aD = aO if player_is_A != 0 else aP
            aA = aP if player_is_A != 0 else aO
            oD, oA, mD, mA, term, _ = nb_step_one_slot(ep_seed, aD, aA, ip, fp, atk_meta, det_probs, *st)
            if term != 0:
                break
            if pol_is_uniform == 0:
                p_nid = _trie_step(p_nid, aP, oA if player_is_A != 0 else oD, p_es, p_ee, p_ek, p_ed)
            if opp_is_trie != 0:
                o_nid = _trie_step(o_nid, aO, oD if player_is_A != 0 else oA, o_es, o_ee, o_ek, o_ed)

    return obs_hist, act_hist


def _accumulate_counts_from_trajs(
    obs_hist: np.ndarray,
    act_hist: np.ndarray,
    counts: Dict[Tuple[int, ...], np.ndarray],
    n_actions: int,
) -> None:
    n_ep, T = obs_hist.shape
    for ep in range(n_ep):
        h: Tuple[int, ...] = (int(obs_hist[ep, 0]),)
        for sl in range(T):
            a = int(act_hist[ep, sl])
            c = counts.get(h)
            if c is None:
                c = np.zeros(n_actions, dtype=np.float64)
                counts[h] = c
            c[a] += 1.0
            if sl + 1 < T:
                h = h + (a, int(obs_hist[ep, sl + 1]))


def _counts_to_policy(counts: Dict[Tuple[int, ...], np.ndarray], n_actions: int) -> TabularPolicy:
    pol = TabularPolicy(n_actions)
    for h, c in counts.items():
        s = c.sum()
        if s > 0.0:
            pol.set_probs(h, c / s)
    return pol


# ---------------------------------------------------------------------------
# Fast Certified FSP (Algorithm 1 of CBTC_FSP_CN.md + Ablations A1–A4)
# ---------------------------------------------------------------------------

@dataclass
class FastCFSPConfig:
    total_budget: int = 500_000
    delta_tr: float = 0.05
    max_rounds: int = 25
    n_0: int = 12_000          # Per-round cap base: n_r = n_0 * r (Eq. 15)
    eta_0: float = 0.25        # Precision schedule: eta_r = eta_0 / sqrt(r)
    B_SL: int = 1_500          # Supervised averaging batch per round (Table IV)
    eps_eng: float = 1.0       # Engineering stop tolerance (task*s)
    # Ablations A1–A4 from design doc Section 5 (E4)
    ablation_A1_global: bool = False
    ablation_A2_default_dsw: bool = False
    ablation_A3_biased_avg: bool = False
    ablation_A4_output_last: bool = False
    ablation_A4b_no_round_cap: bool = False
    # Reward range (loss_lo, loss_hi) for [0, 1] or physical [J_lo/J_max, 1.0]
    reward_range: Tuple[float, float] = (0.0, 1.0)
    zero_det_radius: bool = False
    seed: int = 0
    full_budget: bool = False


@dataclass
class FastCFSPCheckpoint:
    round_idx: int
    total_episodes: int
    v_lo_A: float
    v_hi_A: float
    v_lo_D: float
    v_hi_D: float
    v_hi_A_min: float
    v_hi_D_min: float
    B_out_norm: float
    B_out_tasks: float
    nodes_A: int
    nodes_D: int


@dataclass
class FastCFSPResult:
    output_policy_D: TabularPolicy
    output_policy_A: TabularPolicy
    last_policy_D: TabularPolicy
    last_policy_A: TabularPolicy
    v_hi_A_min: float
    v_hi_D_min: float
    B_out_norm: float
    B_out_tasks: float
    total_episodes: int
    rounds_completed: int
    stop_reason: str
    stored_histories_D: int
    stored_histories_A: int
    checkpoints: List[FastCFSPCheckpoint] = field(default_factory=list)
    last_evaluated_D: Optional[TabularPolicy] = None
    last_evaluated_A: Optional[TabularPolicy] = None


def run_fast_certified_fsp(cfg: ScenarioConfig, fcfg: FastCFSPConfig) -> FastCFSPResult:
    """Execute Algorithm 1 of CBTC_FSP_CN.md at native Numba speed on Tier B."""
    ip, fp, atk_meta, det_probs = pack_params(cfg)
    A_D, A_A = cfg.num_defender_actions, cfg.num_attacker_actions
    def_dD, def_dA = cfg.default_support_bounds()
    glob_D = 5_000_000
    glob_A = 1_000_000
    dummy_post = np.zeros((cfg.num_links, cfg.anom_levels), dtype=np.float64)
    dummy_hp = np.zeros(5, dtype=np.float64)
    empty_D = compile_policy_to_trie(None, A_D)
    empty_A = compile_policy_to_trie(None, A_A)

    avg_D = TabularPolicy(A_D)
    avg_A = TabularPolicy(A_A)
    counts_D: Dict[Tuple[int, ...], np.ndarray] = {}
    counts_A: Dict[Tuple[int, ...], np.ndarray] = {}

    v_hi_A_min = 1.0
    v_hi_D_min = 1.0
    best_D = avg_D.copy()
    best_A = avg_A.copy()

    total_eps = 0
    stop_reason = "max_rounds"
    checkpoints: List[FastCFSPCheckpoint] = []

    # Algorithm 1 Step 1: initial supervised batch with xi_k vs xi_{-k}
    if total_eps + 2 * fcfg.B_SL <= fcfg.total_budget:
        ohD, ahD = nb_collect_supervised_trajs(
            0, fcfg.B_SL, fcfg.seed + 11, ip, fp, atk_meta, det_probs,
            1, empty_D.edge_start, empty_D.edge_end, empty_D.edge_key, empty_D.edge_dst,
            empty_D.root_obs_key, empty_D.root_nid, empty_D.probs, empty_D.has_probs,
            0, empty_A.edge_start, empty_A.edge_end, empty_A.edge_key, empty_A.edge_dst,
            empty_A.root_obs_key, empty_A.root_nid, empty_A.probs, empty_A.has_probs,
        )
        ohA, ahA = nb_collect_supervised_trajs(
            1, fcfg.B_SL, fcfg.seed + 12, ip, fp, atk_meta, det_probs,
            1, empty_A.edge_start, empty_A.edge_end, empty_A.edge_key, empty_A.edge_dst,
            empty_A.root_obs_key, empty_A.root_nid, empty_A.probs, empty_A.has_probs,
            0, empty_D.edge_start, empty_D.edge_end, empty_D.edge_key, empty_D.edge_dst,
            empty_D.root_obs_key, empty_D.root_nid, empty_D.probs, empty_D.has_probs,
        )
        _accumulate_counts_from_trajs(ohD, ahD, counts_D, A_D)
        _accumulate_counts_from_trajs(ohA, ahA, counts_A, A_A)
        total_eps += 2 * fcfg.B_SL

    for r in range(1, fcfg.max_rounds + 1):
        rem = fcfg.total_budget - total_eps
        reserve = 0 if fcfg.ablation_A3_biased_avg else 2 * fcfg.B_SL
        if rem < reserve + 200:
            stop_reason = "budget_exhausted"
            break

        # Eq. (17): delta_{D, r} = delta_{A, r} = 3 * delta_tr / (pi^2 * r^2)
        delta_kr = (3.0 * fcfg.delta_tr) / (math.pi * math.pi * float(r * r))
        eta_r = -1.0 if fcfg.full_budget else fcfg.eta_0 / math.sqrt(float(r))

        if fcfg.ablation_A4b_no_round_cap:
            n_r = (rem - reserve) // 2
        else:
            n_r = min(fcfg.n_0 * r, (rem - reserve) // 2)
        if n_r < 100:
            stop_reason = "budget_exhausted"
            break

        cur_D = avg_D.copy()
        cur_A = avg_A.copy()
        trie_D = compile_policy_to_trie(cur_D, A_D)
        trie_A = compile_policy_to_trie(cur_A, A_A)
        opp_mode_D = OPP_UNIFORM if len(cur_D.table) == 0 else OPP_TRIE
        opp_mode_A = OPP_UNIFORM if len(cur_A.table) == 0 else OPP_TRIE

        # Allocate generous node/edge caps for tree ORLC
        max_n_A = min(90_000, n_r+5_300)
        max_n_D = min(150_000, n_r+5_000)
        traces = ([np.empty((n_r,cfg.T),dtype=np.int32) for _ in range(4)]
                  if fcfg.ablation_A3_biased_avg else [None]*4)

        # 1. Attacker ORLC vs cur_D (evaluates cur_D!)
        res_A = nb_run_orlc_tier_b(
            1, n_r, delta_kr, eta_r, fcfg.seed + r * 10007 + 1,
            ip, fp, atk_meta, det_probs,
            opp_mode_D, trie_D.edge_start, trie_D.edge_end, trie_D.edge_key, trie_D.edge_dst,
            trie_D.root_obs_key, trie_D.root_nid, trie_D.probs, trie_D.has_probs,
            dummy_post, dummy_hp,
            1 if fcfg.ablation_A1_global else 0,
            1 if fcfg.ablation_A2_default_dsw else 0,
            glob_A, def_dA,
            fcfg.reward_range[0], fcfg.reward_range[1],
            1 if fcfg.zero_det_radius else 0,
            max_n_A, max_n_A * 4, traces[0], traces[1],
        )
        obs_A, par_A, pact_A, pi_A, vlo_A, vhi_A, vhimin_A, eps_A, _, nn_A, _ = res_A
        total_eps += int(eps_A)

        # 2. Defender ORLC vs cur_A (evaluates cur_A!)
        rem2 = fcfg.total_budget - total_eps
        n_r_D = min(n_r, max(100, rem2 - reserve))
        res_D = nb_run_orlc_tier_b(
            0, n_r_D, delta_kr, eta_r, fcfg.seed + r * 10007 + 2,
            ip, fp, atk_meta, det_probs,
            opp_mode_A, trie_A.edge_start, trie_A.edge_end, trie_A.edge_key, trie_A.edge_dst,
            trie_A.root_obs_key, trie_A.root_nid, trie_A.probs, trie_A.has_probs,
            dummy_post, dummy_hp,
            1 if fcfg.ablation_A1_global else 0,
            1 if fcfg.ablation_A2_default_dsw else 0,
            glob_D, def_dD,
            fcfg.reward_range[0], fcfg.reward_range[1],
            1 if fcfg.zero_det_radius else 0,
            max_n_D, max_n_D * 4, traces[2], traces[3],
        )
        obs_D, par_D, pact_D, pi_D, vlo_D, vhi_D, vhimin_D, eps_D, _, nn_D, _ = res_D
        total_eps += int(eps_D)

        # 3. Cross-round minimum upper bound & policy retention (Algorithm 1 Step 3)
        if vhimin_A <= v_hi_A_min:
            v_hi_A_min = float(vhimin_A)
            best_D = cur_D.copy()
        if vhimin_D <= v_hi_D_min:
            v_hi_D_min = float(vhimin_D)
            best_A = cur_A.copy()

        B_out_norm = min(1.0, v_hi_A_min + v_hi_D_min - 1.0)
        B_out_tasks = cfg.J_max * B_out_norm

        checkpoints.append(FastCFSPCheckpoint(
            round_idx=r,
            total_episodes=total_eps,
            v_lo_A=float(vlo_A),
            v_hi_A=float(vhimin_A),
            v_lo_D=float(vlo_D),
            v_hi_D=float(vhimin_D),
            v_hi_A_min=v_hi_A_min,
            v_hi_D_min=v_hi_D_min,
            B_out_norm=max(0.0, B_out_norm),
            B_out_tasks=max(0.0, B_out_tasks),
            nodes_A=int(nn_A),
            nodes_D=int(nn_D),
        ))

        if B_out_tasks < -1e-9:
            stop_reason = "bound_inconsistency"
            break
        if not fcfg.full_budget and 0.0 <= B_out_tasks <= fcfg.eps_eng:
            stop_reason = "certified_precision"
            break

        # 4. Supervised averaging update (Algorithm 1 Step 5)
        if fcfg.ablation_A3_biased_avg:
            # Reuse the actual response-learning trajectories once. No extra rollout cost.
            _accumulate_counts_from_trajs(traces[0][:eps_A],traces[1][:eps_A],counts_A,A_A)
            _accumulate_counts_from_trajs(traces[2][:eps_D],traces[3][:eps_D],counts_D,A_D)
            avg_D = _counts_to_policy(counts_D,A_D)
            avg_A = _counts_to_policy(counts_A,A_A)
            continue
        if total_eps + 2 * fcfg.B_SL > fcfg.total_budget:
            stop_reason = "budget_exhausted"
            break

        br_D = extract_tabular_policy_from_tree(obs_D, par_D, pact_D, pi_D, A_D)
        br_A = extract_tabular_policy_from_tree(obs_A, par_A, pact_A, pi_A, A_A)
        t_brD = compile_policy_to_trie(br_D, A_D)
        t_brA = compile_policy_to_trie(br_A, A_A)

        use_biased = use_biased_A = 0
        opp_for_D, opp_for_A = empty_A, empty_D

        ohD, ahD = nb_collect_supervised_trajs(
            0, fcfg.B_SL, fcfg.seed + r * 313 + 1, ip, fp, atk_meta, det_probs,
            0, t_brD.edge_start, t_brD.edge_end, t_brD.edge_key, t_brD.edge_dst,
            t_brD.root_obs_key, t_brD.root_nid, t_brD.probs, t_brD.has_probs,
            use_biased, opp_for_D.edge_start, opp_for_D.edge_end, opp_for_D.edge_key, opp_for_D.edge_dst,
            opp_for_D.root_obs_key, opp_for_D.root_nid, opp_for_D.probs, opp_for_D.has_probs,
        )
        ohA, ahA = nb_collect_supervised_trajs(
            1, fcfg.B_SL, fcfg.seed + r * 313 + 2, ip, fp, atk_meta, det_probs,
            0, t_brA.edge_start, t_brA.edge_end, t_brA.edge_key, t_brA.edge_dst,
            t_brA.root_obs_key, t_brA.root_nid, t_brA.probs, t_brA.has_probs,
            use_biased_A, opp_for_A.edge_start, opp_for_A.edge_end, opp_for_A.edge_key, opp_for_A.edge_dst,
            opp_for_A.root_obs_key, opp_for_A.root_nid, opp_for_A.probs, opp_for_A.has_probs,
        )
        _accumulate_counts_from_trajs(ohD, ahD, counts_D, A_D)
        _accumulate_counts_from_trajs(ohA, ahA, counts_A, A_A)
        total_eps += 2 * fcfg.B_SL

        avg_D = _counts_to_policy(counts_D, A_D)
        avg_A = _counts_to_policy(counts_A, A_A)

    out_D = avg_D if fcfg.ablation_A4_output_last else best_D
    out_A = avg_A if fcfg.ablation_A4_output_last else best_A
    if fcfg.ablation_A4_output_last:
        # The post-update last policies have never been evaluated by this training pass.
        v_hi_A_min, v_hi_D_min = fcfg.reward_range[1], 1.0-fcfg.reward_range[0]
    if fcfg.full_budget and total_eps != fcfg.total_budget:
        raise ValueError(f"Incomplete training budget {total_eps}/{fcfg.total_budget}")
    B_out_final = max(0.0, min(1.0, v_hi_A_min + v_hi_D_min - 1.0))

    return FastCFSPResult(
        output_policy_D=out_D,
        output_policy_A=out_A,
        last_policy_D=avg_D,
        last_policy_A=avg_A,
        v_hi_A_min=v_hi_A_min,
        v_hi_D_min=v_hi_D_min,
        B_out_norm=B_out_final,
        B_out_tasks=cfg.J_max * B_out_final,
        total_episodes=total_eps,
        rounds_completed=len(checkpoints),
        stop_reason=stop_reason,
        stored_histories_D=len(out_D.table),
        stored_histories_A=len(out_A.table),
        checkpoints=checkpoints,
        last_evaluated_D=cur_D if checkpoints else None,
        last_evaluated_A=cur_A if checkpoints else None,
    )


# ---------------------------------------------------------------------------
# Pure-Numba Tabular Q-Learning BR (B4a Nominal-RL, B4b DR-RL, B5 Vanilla FSP)
# ---------------------------------------------------------------------------

@njit(cache=True)
def nb_train_q_br_tier_b(
    player_is_A: int,
    n_episodes: int,
    seed: np.int64,
    ip: np.ndarray,
    fp: np.ndarray,
    atk_meta: np.ndarray,
    det_probs: np.ndarray,
    opp_mode: int,
    o_es: np.ndarray, o_ee: np.ndarray, o_ek: np.ndarray, o_ed: np.ndarray,
    o_ro: np.ndarray, o_rn: np.ndarray, o_pr: np.ndarray, o_hp: np.ndarray,
    eps_start: float,
    eps_end: float,
    max_nodes: int,
    max_edges: int,
):
    """Fast pure-Numba eps-greedy tabular Q-learning best response; also returns trajectory visit counts for B5."""
    M = ip[0]
    T = ip[2]
    allow_dual = ip[13]
    A_D = ip[17]
    A_A = ip[18]
    n_act = A_A if player_is_A != 0 else A_D
    opp_n_act = A_D if player_is_A != 0 else A_A

    node_obs = np.zeros(max_nodes, dtype=np.int64)
    node_mask = np.zeros(max_nodes, dtype=np.int64)
    node_parent = np.full(max_nodes, -1, dtype=np.int64)
    node_parent_act = np.full(max_nodes, -1, dtype=np.int64)
    Q = np.zeros((max_nodes, n_act), dtype=np.float64)
    N_sa = np.zeros((max_nodes, n_act), dtype=np.int64)

    max_sa = max_nodes * n_act
    edge_head = np.full(max_sa, -1, dtype=np.int64)
    edge_next = np.full(max_edges, -1, dtype=np.int64)
    edge_obs = np.zeros(max_edges, dtype=np.int64)
    edge_dst = np.zeros(max_edges, dtype=np.int64)

    n_nodes = 0
    n_edges = 0
    rng_s = np.uint64(seed + 555555555)
    if rng_s == np.uint64(0):
        rng_s = np.uint64(1)

    traj_nid = np.zeros(T, dtype=np.int64)
    traj_act = np.zeros(T, dtype=np.int64)

    for ep in range(n_episodes):
        eps = eps_start + (eps_end - eps_start) * (float(ep) / float(max(1, n_episodes - 1)))
        rng_s, _ = _nb_xorshift64(rng_s)
        ep_seed = np.int64(rng_s & np.uint64(0x3FFFFFFFFFFFFFFF))
        st = nb_init_state(ep_seed, ip, fp)
        oD, oA, mD, mA = nb_encode_obs_and_masks(
            ip, fp, atk_meta, st[7], st[13], st[14], st[15], st[18], st[23], st[24]
        )

        if n_nodes == 0:
            node_obs[0] = oA if player_is_A != 0 else oD
            node_mask[0] = mA if player_is_A != 0 else mD
            n_nodes = 1

        cur_nid = 0
        opp_nid = _trie_lookup_root(oD if player_is_A != 0 else oA, o_ro, o_rn) if opp_mode == OPP_TRIE else -1
        mix_sc = OPP_SCRIPT_S1
        if opp_mode == OPP_SCRIPT_MIX:
            rng_s, um = _nb_xorshift64(rng_s)
            im = int(um * 6.0)
            mix_sc = OPP_SCRIPT_S1 + (5 if im > 5 else im)

        last_oA = oA
        rew_term = 0.0

        for d in range(T):
            mask = node_mask[cur_nid]
            rng_s, u_eps = _nb_xorshift64(rng_s)
            rng_s, u_act = _nb_xorshift64(rng_s)
            if u_eps < eps:
                cur_a = _sample_uniform_from_mask(mask, n_act, u_act)
            else:
                best_q = -1e18
                cur_a = 0
                for a in range(n_act):
                    if (mask >> a) & 1:
                        if Q[cur_nid, a] > best_q:
                            best_q = Q[cur_nid, a]
                            cur_a = a

            rng_s, u_opp = _nb_xorshift64(rng_s)
            if player_is_A != 0:
                aA = cur_a
                if opp_mode == OPP_UNIFORM:
                    aD = _sample_uniform_from_mask(mD, opp_n_act, u_opp)
                else:
                    aD, _ = _sample_from_trie(opp_nid, mD, opp_n_act, o_pr, o_hp, u_opp)
            else:
                aD = cur_a
                if opp_mode == OPP_UNIFORM:
                    aA = _sample_uniform_from_mask(mA, opp_n_act, u_opp)
                elif opp_mode == OPP_TRIE:
                    aA, _ = _sample_from_trie(opp_nid, mA, opp_n_act, o_pr, o_hp, u_opp)
                elif opp_mode == OPP_SCRIPT_MIX:
                    aA = _nb_scripted_attacker(mix_sc, d, last_oA, mA, M, allow_dual)
                else:
                    aA = _nb_scripted_attacker(opp_mode, d, last_oA, mA, M, allow_dual)

            traj_nid[d] = cur_nid
            traj_act[d] = cur_a
            N_sa[cur_nid, cur_a] += 1

            noD, noA, nmD, nmA, term, rew_norm = nb_step_one_slot(ep_seed, aD, aA, ip, fp, atk_meta, det_probs, *st)
            if opp_mode == OPP_TRIE and term == 0:
                if player_is_A != 0:
                    opp_nid = _trie_step(opp_nid, aD, noD, o_es, o_ee, o_ek, o_ed)
                else:
                    opp_nid = _trie_step(opp_nid, aA, noA, o_es, o_ee, o_ek, o_ed)

            if term == 0:
                nxt_obs = noA if player_is_A != 0 else noD
                nxt_mask = nmA if player_is_A != 0 else nmD
                sa_id = cur_nid * n_act + cur_a
                e = edge_head[sa_id]
                found = -1
                while e != -1:
                    if edge_obs[e] == nxt_obs:
                        found = edge_dst[e]
                        break
                    e = edge_next[e]
                if found == -1:
                    if n_nodes < max_nodes and n_edges < max_edges:
                        dst = n_nodes
                        n_nodes += 1
                        node_obs[dst] = nxt_obs
                        node_mask[dst] = nxt_mask
                        node_parent[dst] = cur_nid
                        node_parent_act[dst] = cur_a
                        e_new = n_edges
                        n_edges += 1
                        edge_obs[e_new] = nxt_obs
                        edge_dst[e_new] = dst
                        edge_next[e_new] = edge_head[sa_id]
                        edge_head[sa_id] = e_new
                        found = dst
                    else:
                        raise ValueError("history capacity exceeded in Q updates")
                cur_nid = found
                oD, oA, mD, mA = noD, noA, nmD, nmA
                last_oA = noA
            else:
                rew_term = rew_norm if player_is_A != 0 else (1.0 - rew_norm)

        target = rew_term
        for d in range(T - 1, -1, -1):
            nid = traj_nid[d]
            a = traj_act[d]
            lr = 0.25 / (1.0 + 0.005 * float(N_sa[nid, a]))
            if lr < 0.02:
                lr = 0.02
            Q[nid, a] += lr * (target - Q[nid, a])
            # Max Q for parent backup
            mask = node_mask[nid]
            mq = -1e18
            for ca in range(n_act):
                if (mask >> ca) & 1 and Q[nid, ca] > mq:
                    mq = Q[nid, ca]
            target = mq

    pi_act = np.zeros(n_nodes, dtype=np.int64)
    for nid in range(n_nodes):
        mask = node_mask[nid]
        best_q = -1e18
        best_a = 0
        has_vis = 0
        for a in range(n_act):
            if ((mask >> a) & 1) and N_sa[nid, a] > 0:
                has_vis = 1
                if Q[nid, a] > best_q:
                    best_q = Q[nid, a]
                    best_a = a
        if has_vis == 0:
            for a in range(n_act):
                if (mask >> a) & 1:
                    best_a = a
                    break
        pi_act[nid] = best_a

    return node_obs[:n_nodes], node_parent[:n_nodes], node_parent_act[:n_nodes], pi_act, N_sa[:n_nodes]


def run_fast_B4a_nominal_rl(cfg: ScenarioConfig, total_budget: int = 500_000, seed: int = 0) -> TabularPolicy:
    """B4a: Nominal-RL trained ONLY against fixed S1 (Link 1 persistent jamming)."""
    ip, fp, atk_meta, det_probs = pack_params(cfg)
    empty_A = compile_policy_to_trie(None, cfg.num_attacker_actions)
    obs, par, pact, pi, _ = nb_train_q_br_tier_b(
        0, total_budget, seed, ip, fp, atk_meta, det_probs,
        OPP_SCRIPT_S1, empty_A.edge_start, empty_A.edge_end, empty_A.edge_key, empty_A.edge_dst,
        empty_A.root_obs_key, empty_A.root_nid, empty_A.probs, empty_A.has_probs,
        0.35, 0.05, 80_000, 320_000,
    )
    return extract_tabular_policy_from_tree(obs, par, pact, pi, cfg.num_defender_actions)


def run_fast_B4b_dr_rl(cfg: ScenarioConfig, total_budget: int = 500_000, seed: int = 0) -> TabularPolicy:
    """B4b: Domain-Randomization RL trained against uniform mixture of 6 scripted attacks S1–S6."""
    ip, fp, atk_meta, det_probs = pack_params(cfg)
    empty_A = compile_policy_to_trie(None, cfg.num_attacker_actions)
    obs, par, pact, pi, _ = nb_train_q_br_tier_b(
        0, total_budget, seed, ip, fp, atk_meta, det_probs,
        OPP_SCRIPT_MIX, empty_A.edge_start, empty_A.edge_end, empty_A.edge_key, empty_A.edge_dst,
        empty_A.root_obs_key, empty_A.root_nid, empty_A.probs, empty_A.has_probs,
        0.35, 0.05, 100_000, 400_000,
    )
    return extract_tabular_policy_from_tree(obs, par, pact, pi, cfg.num_defender_actions)


def run_fast_B5_vanilla_fsp(
    cfg: ScenarioConfig,
    total_budget: int = 500_000,
    n_rounds: int = 20,
    seed: int = 0,
) -> Tuple[TabularPolicy, TabularPolicy]:
    """B5: Standard Uncertified Tabular FSP (Heinrich 2015 [5]):
    eps-greedy Q-learning BR + reservoir/cumulative averaging directly from response trajectories,
    outputting last-round average policies (avg_D, avg_A).
    """
    ip, fp, atk_meta, det_probs = pack_params(cfg)
    A_D, A_A = cfg.num_defender_actions, cfg.num_attacker_actions
    avg_D = TabularPolicy(A_D)
    avg_A = TabularPolicy(A_A)
    counts_D: Dict[Tuple[int, ...], np.ndarray] = {}
    counts_A: Dict[Tuple[int, ...], np.ndarray] = {}

    eps_side, remainder = divmod(total_budget, 2 * n_rounds)
    if eps_side < 1:
        raise ValueError("B5 needs at least one episode per side per round")

    def _merge_tree_counts(obs_arr, par_arr, pact_arr, n_sa_arr, counts_dict, n_act):
        n_nodes = len(obs_arr)
        hists = [() for _ in range(n_nodes)]
        for nid in range(n_nodes):
            p = int(par_arr[nid])
            h = (int(obs_arr[nid]),) if p < 0 else hists[p] + (int(pact_arr[nid]), int(obs_arr[nid]))
            hists[nid] = h
            row = n_sa_arr[nid]
            if row.sum() > 0:
                c = counts_dict.get(h)
                if c is None:
                    c = np.zeros(n_act, dtype=np.float64)
                    counts_dict[h] = c
                c += row

    for r in range(1, n_rounds + 1):
        tD = compile_policy_to_trie(avg_D, A_D)
        tA = compile_policy_to_trie(avg_A, A_A)
        mD = OPP_UNIFORM if len(avg_D.table) == 0 else OPP_TRIE
        mA = OPP_UNIFORM if len(avg_A.table) == 0 else OPP_TRIE

        oA, pA, paA, _, nA = nb_train_q_br_tier_b(
            1, eps_side + int(2*(r-1) < remainder), seed + r * 991 + 1, ip, fp, atk_meta, det_probs,
            mD, tD.edge_start, tD.edge_end, tD.edge_key, tD.edge_dst,
            tD.root_obs_key, tD.root_nid, tD.probs, tD.has_probs,
            0.30, 0.05, 50_000, 200_000,
        )
        oD, pD, paD, _, nD = nb_train_q_br_tier_b(
            0, eps_side + int(2*(r-1)+1 < remainder), seed + r * 991 + 2, ip, fp, atk_meta, det_probs,
            mA, tA.edge_start, tA.edge_end, tA.edge_key, tA.edge_dst,
            tA.root_obs_key, tA.root_nid, tA.probs, tA.has_probs,
            0.30, 0.05, 80_000, 320_000,
        )
        _merge_tree_counts(oA, pA, paA, nA, counts_A, A_A)
        _merge_tree_counts(oD, pD, paD, nD, counts_D, A_D)
        avg_D = _counts_to_policy(counts_D, A_D)
        avg_A = _counts_to_policy(counts_A, A_A)

    return avg_D, avg_A


# ---------------------------------------------------------------------------
# Pure-Numba Outcome-Sampling MCCFR (B6)
# ---------------------------------------------------------------------------

@njit(cache=True)
def nb_run_osmccfr_tier_b(
    total_episodes: int,
    eps_explore: float,
    seed: np.int64,
    ip: np.ndarray,
    fp: np.ndarray,
    atk_meta: np.ndarray,
    det_probs: np.ndarray,
    max_nodes_D: int,
    max_nodes_A: int,
):
    """Outcome sampling MCCFR. Keep signed cumulative regrets, truncate only on policy extraction."""
    T = ip[2]
    A_D = ip[17]
    A_A = ip[18]

    # Defender tree
    obs_D = np.zeros(max_nodes_D, dtype=np.int64)
    mask_D = np.zeros(max_nodes_D, dtype=np.int64)
    par_D = np.full(max_nodes_D, -1, dtype=np.int64)
    pact_D = np.full(max_nodes_D, -1, dtype=np.int64)
    reg_D = np.zeros((max_nodes_D, A_D), dtype=np.float64)
    ssum_D = np.zeros((max_nodes_D, A_D), dtype=np.float64)
    eh_D = np.full(max_nodes_D * A_D, -1, dtype=np.int64)
    en_D = np.full(max_nodes_D * 4, -1, dtype=np.int64)
    eo_D = np.zeros(max_nodes_D * 4, dtype=np.int64)
    ed_D = np.zeros(max_nodes_D * 4, dtype=np.int64)

    # Attacker tree
    obs_A = np.zeros(max_nodes_A, dtype=np.int64)
    mask_A = np.zeros(max_nodes_A, dtype=np.int64)
    par_A = np.full(max_nodes_A, -1, dtype=np.int64)
    pact_A = np.full(max_nodes_A, -1, dtype=np.int64)
    reg_A = np.zeros((max_nodes_A, A_A), dtype=np.float64)
    ssum_A = np.zeros((max_nodes_A, A_A), dtype=np.float64)
    eh_A = np.full(max_nodes_A * A_A, -1, dtype=np.int64)
    en_A = np.full(max_nodes_A * 4, -1, dtype=np.int64)
    eo_A = np.zeros(max_nodes_A * 4, dtype=np.int64)
    ed_A = np.zeros(max_nodes_A * 4, dtype=np.int64)

    nn_D = 0
    ne_D = 0
    nn_A = 0
    ne_A = 0
    max_e_D = max_nodes_D * 4
    max_e_A = max_nodes_A * 4

    rng_s = np.uint64(seed + 777777777)
    if rng_s == np.uint64(0):
        rng_s = np.uint64(1)

    t_nid_D = np.zeros(T, dtype=np.int64)
    t_act_D = np.zeros(T, dtype=np.int64)
    t_sig_D = np.zeros(T, dtype=np.float64)
    t_opp_D = np.zeros(T, dtype=np.float64)

    t_nid_A = np.zeros(T, dtype=np.int64)
    t_act_A = np.zeros(T, dtype=np.int64)
    t_sig_A = np.zeros(T, dtype=np.float64)
    t_opp_A = np.zeros(T, dtype=np.float64)

    sigD = np.zeros(A_D, dtype=np.float64)
    sigA = np.zeros(A_A, dtype=np.float64)

    for it in range(1, total_episodes + 1):
        trav = it & 1  # 0=D, 1=A
        rng_s, _ = _nb_xorshift64(rng_s)
        ep_seed = np.int64(rng_s & np.uint64(0x3FFFFFFFFFFFFFFF))
        st = nb_init_state(ep_seed, ip, fp)
        oD, oA, mD, mA = nb_encode_obs_and_masks(
            ip, fp, atk_meta, st[7], st[13], st[14], st[15], st[18], st[23], st[24]
        )

        if nn_D == 0:
            obs_D[0] = oD
            mask_D[0] = mD
            nn_D = 1
        if nn_A == 0:
            obs_A[0] = oA
            mask_A[0] = mA
            nn_A = 1

        nidD = 0
        nidA = 0
        pi_D = 1.0
        pi_A = 1.0
        q_samp = 1.0
        rew_norm = 0.0

        for d in range(T):
            # Regret matching for D
            sD = 0.0
            cntD = 0
            for a in range(A_D):
                if (mD >> a) & 1:
                    cntD += 1
                    r_pos = reg_D[nidD, a] if reg_D[nidD, a] > 0.0 else 0.0
                    sigD[a] = r_pos
                    sD += r_pos
                else:
                    sigD[a] = 0.0
            if sD > 1e-12:
                for a in range(A_D):
                    sigD[a] /= sD
            else:
                inv_c = 1.0 / float(cntD if cntD > 0 else 1)
                for a in range(A_D):
                    sigD[a] = inv_c if ((mD >> a) & 1) else 0.0

            # Regret matching for A
            sA = 0.0
            cntA = 0
            for a in range(A_A):
                if (mA >> a) & 1:
                    cntA += 1
                    r_pos = reg_A[nidA, a] if reg_A[nidA, a] > 0.0 else 0.0
                    sigA[a] = r_pos
                    sA += r_pos
                else:
                    sigA[a] = 0.0
            if sA > 1e-12:
                for a in range(A_A):
                    sigA[a] /= sA
            else:
                inv_c = 1.0 / float(cntA if cntA > 0 else 1)
                for a in range(A_A):
                    sigA[a] = inv_c if ((mA >> a) & 1) else 0.0

            # Sample actions (eps-on-policy for traverser, on-policy for opponent)
            rng_s, uD = _nb_xorshift64(rng_s)
            rng_s, uA = _nb_xorshift64(rng_s)
            aD = 0
            p_samp_D = 1.0
            cdf = 0.0
            unif_pD = 1.0 / float(cntD if cntD > 0 else 1)
            for a in range(A_D):
                if (mD >> a) & 1:
                    ps = ((1.0 - eps_explore) * sigD[a] + eps_explore * unif_pD) if trav == 0 else sigD[a]
                    aD = a
                    p_samp_D = ps
                    cdf += ps
                    if uD < cdf:
                        break

            aA = 0
            p_samp_A = 1.0
            cdf = 0.0
            unif_pA = 1.0 / float(cntA if cntA > 0 else 1)
            for a in range(A_A):
                if (mA >> a) & 1:
                    ps = ((1.0 - eps_explore) * sigA[a] + eps_explore * unif_pA) if trav == 1 else sigA[a]
                    aA = a
                    p_samp_A = ps
                    cdf += ps
                    if uA < cdf:
                        break

            # Unbiased average strategy update for non-traverser
            if q_samp <= 0.:
                raise ValueError("invalid MCCFR sampling probability")
            q_inv = 1.0 / q_samp
            if trav == 0:
                wA = pi_A * q_inv
                for a in range(A_A):
                    if (mA >> a) & 1:
                        ssum_A[nidA, a] += wA * sigA[a]
            else:
                wD = pi_D * q_inv
                for a in range(A_D):
                    if (mD >> a) & 1:
                        ssum_D[nidD, a] += wD * sigD[a]

            t_nid_D[d] = nidD
            t_act_D[d] = aD
            t_sig_D[d] = sigD[aD]
            t_opp_D[d] = pi_A

            t_nid_A[d] = nidA
            t_act_A[d] = aA
            t_sig_A[d] = sigA[aA]
            t_opp_A[d] = pi_D

            pi_D *= sigD[aD]
            pi_A *= sigA[aA]
            q_samp *= p_samp_D * p_samp_A

            noD, noA, nmD, nmA, term, rew_norm = nb_step_one_slot(ep_seed, aD, aA, ip, fp, atk_meta, det_probs, *st)
            if term != 0:
                break

            # Advance D node
            saD = nidD * A_D + aD
            e = eh_D[saD]
            fD = -1
            while e != -1:
                if eo_D[e] == noD:
                    fD = ed_D[e]
                    break
                e = en_D[e]
            if fD == -1:
                if nn_D < max_nodes_D and ne_D < max_e_D:
                    fD = nn_D
                    nn_D += 1
                    obs_D[fD] = noD
                    mask_D[fD] = nmD
                    par_D[fD] = nidD
                    pact_D[fD] = aD
                    en_D[ne_D] = eh_D[saD]
                    eo_D[ne_D] = noD
                    ed_D[ne_D] = fD
                    eh_D[saD] = ne_D
                    ne_D += 1
                else:
                    raise ValueError("OS-MCCFR defender capacity exceeded")

            # Advance A node
            saA = nidA * A_A + aA
            e = eh_A[saA]
            fA = -1
            while e != -1:
                if eo_A[e] == noA:
                    fA = ed_A[e]
                    break
                e = en_A[e]
            if fA == -1:
                if nn_A < max_nodes_A and ne_A < max_e_A:
                    fA = nn_A
                    nn_A += 1
                    obs_A[fA] = noA
                    mask_A[fA] = nmA
                    par_A[fA] = nidA
                    pact_A[fA] = aA
                    en_A[ne_A] = eh_A[saA]
                    eo_A[ne_A] = noA
                    ed_A[ne_A] = fA
                    eh_A[saA] = ne_A
                    ne_A += 1
                else:
                    raise ValueError("OS-MCCFR opponent capacity exceeded")

            nidD, nidA = fD, fA
            oD, oA, mD, mA = noD, noA, nmD, nmA

        # Regret update for traverser (OS-MCCFR uses full terminal opponent reach pi_{-i}(z) / q(z))
        if q_samp <= 0.:
            raise ValueError("invalid MCCFR terminal sampling probability")
        q_inv_full = 1.0 / q_samp
        if trav == 0:
            u_val = 1.0 - rew_norm
            tail = 1.0
            w_base = u_val * pi_A * q_inv_full
            for d in range(T - 1, -1, -1):
                nid = t_nid_D[d]
                atk = t_act_D[d]
                cfv_a = w_base * tail
                cfv_n = cfv_a * t_sig_D[d]
                mk = mask_D[nid]
                for a in range(A_D):
                    if (mk >> a) & 1:
                        inc = (cfv_a - cfv_n) if a == atk else (-cfv_n)
                        nv = reg_D[nid, a] + inc
                        reg_D[nid, a] = nv
                tail *= t_sig_D[d]
        else:
            u_val = rew_norm
            tail = 1.0
            w_base = u_val * pi_D * q_inv_full
            for d in range(T - 1, -1, -1):
                nid = t_nid_A[d]
                atk = t_act_A[d]
                cfv_a = w_base * tail
                cfv_n = cfv_a * t_sig_A[d]
                mk = mask_A[nid]
                for a in range(A_A):
                    if (mk >> a) & 1:
                        inc = (cfv_a - cfv_n) if a == atk else (-cfv_n)
                        nv = reg_A[nid, a] + inc
                        reg_A[nid, a] = nv
                tail *= t_sig_A[d]

    return (
        obs_D[:nn_D], par_D[:nn_D], pact_D[:nn_D], ssum_D[:nn_D],
        obs_A[:nn_A], par_A[:nn_A], pact_A[:nn_A], ssum_A[:nn_A],
    )


def run_fast_B6_osmccfr(
    cfg: ScenarioConfig,
    total_budget: int = 500_000,
    eps_explore: float = 0.25,
    seed: int = 0,
) -> Tuple[TabularPolicy, TabularPolicy]:
    """B6: Pure-Numba OS-MCCFR returning (avg_D, avg_A)."""
    ip, fp, atk_meta, det_probs = pack_params(cfg)
    A_D, A_A = cfg.num_defender_actions, cfg.num_attacker_actions
    oD, pD, paD, ssD, oA, pA, paA, ssA = nb_run_osmccfr_tier_b(
        total_budget, eps_explore, seed, ip, fp, atk_meta, det_probs, 120_000, 60_000
    )

    def _build_pol(obs_arr, par_arr, pact_arr, ss_arr, n_act) -> TabularPolicy:
        pol = TabularPolicy(n_act)
        n = len(obs_arr)
        hists = [() for _ in range(n)]
        for nid in range(n):
            p = int(par_arr[nid])
            h = (int(obs_arr[nid]),) if p < 0 else hists[p] + (int(pact_arr[nid]), int(obs_arr[nid]))
            hists[nid] = h
            s = ss_arr[nid].sum()
            if s > 1e-12:
                pol.set_probs(h, ss_arr[nid] / s)
        return pol

    return _build_pol(oD, pD, paD, ssD, A_D), _build_pol(oA, pA, paA, ssA, A_A)
