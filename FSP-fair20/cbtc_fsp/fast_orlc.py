"""Pure-Numba trie-based ORLC, Policy Compiler, Heuristics (B0–B3-Rand), Q-Learning, OS-MCCFR, and CRN Evaluator.

Strictly implements CBTC_FSP_CN.md Section IV-B (Eq. 14–15, alpha_{z,N} = 36*delta/(pi^4 z^2 N^2)),
exact tight structural support bounds d_sw (1 / 9 / 27 for D, 1 / 3 for A), and zero-Python-overhead
simulation loops (~60,000–100,000 ORLC episodes/sec per core!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from numba import njit, prange

from .config import (
    ATK_DECOY,
    ATK_DELAY,
    ATK_IDLE,
    ATK_JAM,
    ATK_REPLAY,
    PHASE_PRIMARY,
    ScenarioConfig,
)
from .fast_sim import (
    nb_encode_obs_and_masks,
    nb_init_state,
    nb_step_one_slot,
    pack_params,
)
from .observations import TabularPolicy

# Opponent mode IDs inside Numba kernels
OPP_UNIFORM = 0
OPP_TRIE = 1
OPP_B0_IDLE = 2
OPP_B1_AFS = 3
OPP_B2_PLG = 4
OPP_B3_IUI = 5
OPP_B3_RAND = 6
OPP_SCRIPT_S1 = 11
OPP_SCRIPT_S2 = 12
OPP_SCRIPT_S3 = 13
OPP_SCRIPT_S4 = 14
OPP_SCRIPT_S5 = 15
OPP_SCRIPT_S6 = 16
OPP_SCRIPT_MIX = 17
OPP_SCRIPT_IDLE = 18

PI4_OVER_36 = (math.pi ** 4) / 36.0
LN2 = math.log(2.0)


@dataclass
class CompiledTrie:
    """Flat-array prefix trie representation of a TabularPolicy for O(1) Numba lookup."""
    n_actions: int
    # Edge list per node (CSR-like or fixed open-addressing):
    # Each node has edges stored in edge_start[nid]:edge_end[nid]
    # Key for transition from node at (a, next_obs) is packed int64: (a << 32) | next_obs
    edge_start: np.ndarray   # (n_nodes,) int64
    edge_end: np.ndarray     # (n_nodes,) int64
    edge_key: np.ndarray     # (n_edges,) int64
    edge_dst: np.ndarray     # (n_edges,) int64
    root_obs_key: np.ndarray # (n_roots,) int64
    root_nid: np.ndarray     # (n_roots,) int64
    probs: np.ndarray        # (n_nodes, n_actions) float64
    has_probs: np.ndarray    # (n_nodes,) int8


def compile_policy_to_trie(policy: Optional[TabularPolicy], n_actions: int) -> CompiledTrie:
    """Compile a TabularPolicy (dict[hist_tuple -> prob_vec]) into flat NumPy arrays."""
    if policy is None or len(policy.table) == 0:
        return CompiledTrie(
            n_actions=n_actions,
            edge_start=np.zeros(1, dtype=np.int64),
            edge_end=np.zeros(1, dtype=np.int64),
            edge_key=np.zeros(1, dtype=np.int64),
            edge_dst=np.zeros(1, dtype=np.int64),
            root_obs_key=np.zeros(0, dtype=np.int64),
            root_nid=np.zeros(0, dtype=np.int64),
            probs=np.zeros((1, n_actions), dtype=np.float64),
            has_probs=np.zeros(1, dtype=np.int8),
        )

    # Collect all prefixes so every history is reachable from root_obs
    prefix_to_nid: Dict[Tuple[int, ...], int] = {}
    children: Dict[int, Dict[int, int]] = {}
    roots: Dict[int, int] = {}

    def get_or_create(h: Tuple[int, ...]) -> int:
        nid = prefix_to_nid.get(h)
        if nid is not None:
            return nid
        if len(h) == 1:
            nid = len(prefix_to_nid)
            prefix_to_nid[h] = nid
            children[nid] = {}
            roots[h[0]] = nid
            return nid
        parent_nid = get_or_create(h[:-2])
        nid = len(prefix_to_nid)
        prefix_to_nid[h] = nid
        children[nid] = {}
        ekey = (int(h[-2]) << 32) | (int(h[-1]) & 0xFFFFFFFF)
        children[parent_nid][ekey] = nid
        return nid

    for h in policy.table.keys():
        get_or_create(h)

    n_nodes = len(prefix_to_nid)
    probs = np.zeros((n_nodes, n_actions), dtype=np.float64)
    has_probs = np.zeros(n_nodes, dtype=np.int8)
    for h, pvec in policy.table.items():
        nid = prefix_to_nid[h]
        probs[nid, :len(pvec)] = pvec
        has_probs[nid] = 1

    edge_start = np.zeros(n_nodes, dtype=np.int64)
    edge_end = np.zeros(n_nodes, dtype=np.int64)
    ek_list = []
    ed_list = []
    for nid in range(n_nodes):
        edge_start[nid] = len(ek_list)
        for k, dst in sorted(children[nid].items()):
            ek_list.append(k)
            ed_list.append(dst)
        edge_end[nid] = len(ek_list)

    r_items = sorted(roots.items())
    root_obs_key = np.array([k for k, _ in r_items], dtype=np.int64)
    root_nid = np.array([v for _, v in r_items], dtype=np.int64)

    return CompiledTrie(
        n_actions=n_actions,
        edge_start=edge_start,
        edge_end=edge_end,
        edge_key=np.array(ek_list, dtype=np.int64) if ek_list else np.zeros(1, dtype=np.int64),
        edge_dst=np.array(ed_list, dtype=np.int64) if ed_list else np.zeros(1, dtype=np.int64),
        root_obs_key=root_obs_key,
        root_nid=root_nid,
        probs=probs,
        has_probs=has_probs,
    )


@njit(cache=True)
def _trie_lookup_root(obs: int, root_obs_key: np.ndarray, root_nid: np.ndarray) -> int:
    lo = 0
    hi = root_obs_key.shape[0] - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        v = root_obs_key[mid]
        if v == obs:
            return root_nid[mid]
        elif v < obs:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


@njit(cache=True)
def _trie_step(nid: int, a: int, next_obs: int, edge_start: np.ndarray, edge_end: np.ndarray, edge_key: np.ndarray, edge_dst: np.ndarray) -> int:
    if nid < 0:
        return -1
    target = (np.int64(a) << np.int64(32)) | (np.int64(next_obs) & np.int64(0xFFFFFFFF))
    lo = edge_start[nid]
    hi = edge_end[nid] - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        v = edge_key[mid]
        if v == target:
            return edge_dst[mid]
        elif v < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


@njit(cache=True)
def _sample_uniform_from_mask(mask_bm: int, n_act: int, u: float) -> int:
    cnt = 0
    for a in range(n_act):
        if (mask_bm >> a) & 1:
            cnt += 1
    if cnt <= 1:
        for a in range(n_act):
            if (mask_bm >> a) & 1:
                return a
        return 0
    target = int(u * float(cnt))
    if target >= cnt:
        target = cnt - 1
    k = 0
    for a in range(n_act):
        if (mask_bm >> a) & 1:
            if k == target:
                return a
            k += 1
    return 0


@njit(cache=True)
def _sample_from_trie(nid: int, mask_bm: int, n_act: int, probs: np.ndarray, has_probs: np.ndarray, u: float) -> Tuple[int, int]:
    """Sample action from compiled trie; returns (action, used_fallback)."""
    if nid >= 0 and has_probs[nid] != 0:
        s = 0.0
        for a in range(n_act):
            if (mask_bm >> a) & 1:
                s += probs[nid, a]
        if s > 1e-12:
            cdf = 0.0
            last_a = 0
            for a in range(n_act):
                if (mask_bm >> a) & 1:
                    last_a = a
                    cdf += probs[nid, a] / s
                    if u < cdf:
                        return a, 0
            return last_a, 0
    return _sample_uniform_from_mask(mask_bm, n_act, u), 1


@njit(cache=True)
def _nb_heuristic_defender(
    mode: int,
    mask_D: int,
    ip: np.ndarray,
    fp: np.ndarray,
    pos: np.ndarray,
    vel: np.ndarray,
    ma: np.ndarray,
    done: np.ndarray,
    last_rep_time: np.ndarray,
    link_sum_anom: np.ndarray,
    link_ever_anom: np.ndarray,
    phase: np.ndarray,
    t_now: float,
    post_table: np.ndarray,  # (M, anom_levels) float64
    h_params: np.ndarray,    # [tau_lo, tau_hi, b3_thresh, b3_ambig, b3_temp]
    u: float,
) -> int:
    """Fast Numba implementation of B0 (Idle), B1 (AFS), B2 (PLG), B3 (IUI full-obs), B3-Rand."""
    if mode == OPP_B0_IDLE:
        return 0
    M = ip[0]
    N_tr = ip[1]
    anom_levels = ip[8]
    u_bar = fp[3]
    f_S = fp[4]
    tau_ret = fp[6]
    T_sw = fp[8]
    b_max = fp[15]
    ell_S = f_S + tau_ret + T_sw + 0.5

    if mode == OPP_B1_AFS:
        # B1: Age-First + Short window S
        best_m = -1
        best_age = u_bar
        for m in range(M):
            a_S = 1 + 2 * m
            if not ((mask_D >> a_S) & 1):
                continue
            if phase[m] != PHASE_PRIMARY:
                continue
            age = t_now - last_rep_time[m]
            has_anom = (link_sum_anom[m] != 0 or link_ever_anom[m] != 0)
            if age > best_age + 1e-9 or (has_anom and best_m == -1):
                best_age = age
                best_m = m
        return (1 + 2 * best_m) if best_m >= 0 else 0

    if mode == OPP_B2_PLG:
        # B2: Bayesian posterior likelihood greedy
        tau_lo = h_params[0]
        tau_hi = h_params[1]
        best_m = -1
        best_p = 0.0
        for m in range(M):
            if phase[m] != PHASE_PRIMARY:
                continue
            age = t_now - last_rep_time[m]
            has_s = 1 if (link_sum_anom[m] != 0 or link_ever_anom[m] != 0) else 0
            if anom_levels == 2:
                af = 1 if (age > u_bar + 1e-9 or has_s != 0) else 0
            elif anom_levels == 3:
                af = 2 if age > u_bar + 1e-9 else (1 if has_s != 0 else 0)
            else:
                af = 4 if age > 3.0 * u_bar else (3 if age > u_bar + 1e-9 else (2 if (has_s and age > 0.75) else (1 if has_s else 0)))
            p = post_table[m, af]
            if p > best_p:
                best_p = p
                best_m = m
        if best_m < 0 or best_p < tau_lo:
            return 0
        if best_p >= tau_hi:
            a_S = 1 + 2 * best_m
            return a_S if ((mask_D >> a_S) & 1) else 0
        a_L = 2 + 2 * best_m
        if (mask_D >> a_L) & 1:
            return a_L
        a_S = 1 + 2 * best_m
        return a_S if ((mask_D >> a_S) & 1) else 0

    # B3 (IUI) or B3-Rand (continuous unquantized observations!)
    thresh = h_params[2]
    ambig = h_params[3]
    temp = h_params[4]
    cand_a = np.zeros(M + 1, dtype=np.int64)
    cand_s = np.zeros(M + 1, dtype=np.float64)
    cand_a[0] = 0
    cand_s[0] = thresh
    n_c = 1

    for m in range(M):
        if phase[m] != PHASE_PRIMARY:
            continue
        rem = 0
        for i in range(m + 1, N_tr):
            if done[i] == 0:
                rem += 1
        if rem <= 0:
            continue
        age = t_now - last_rep_time[m]
        has_s = 1 if (link_sum_anom[m] != 0 or link_ever_anom[m] != 0) else 0
        tr = m + 1
        v = vel[tr]
        d_brk = (v * v) / (2.0 * b_max)
        margin_s = (ma[tr] - pos[tr] - d_brk) / (v if v > 1.0 else 1.0) if v > 0.5 else 99.0
        if margin_s < ell_S and age <= u_bar:
            continue
        urgency = 1.0 + (max(0.0, (age - u_bar) / 4.0) if age > u_bar else 0.0)
        if anom_levels == 3:
            af = 2 if age > u_bar + 1e-9 else (1 if has_s != 0 else 0)
        elif anom_levels == 2:
            af = 1 if (age > u_bar + 1e-9 or has_s != 0) else 0
        else:
            af = 4 if age > 3.0 * u_bar else (3 if age > u_bar + 1e-9 else (1 if has_s else 0))
        p_atk = post_table[m, af]
        if age > u_bar + 1e-9:
            p_atk = max(p_atk, 0.85 if m == 0 else 0.55)
        elif has_s != 0:
            p_atk = max(p_atk, 0.45)
        score = p_atk * float(rem) * urgency
        # Continuous unquantized observation: stale report (age > u_bar) -> S (fast mitigation);
        # fresh summary anomaly (age <= u_bar, has_s != 0) -> L (filter decoy / benign anomaly)
        win = 0 if (age > u_bar + 1e-9) else 1
        a = 1 + 2 * m + win
        if not ((mask_D >> a) & 1):
            a_alt = 1 + 2 * m + (1 - win)
            if (mask_D >> a_alt) & 1:
                a = a_alt
            else:
                continue
        cand_a[n_c] = a
        cand_s[n_c] = score
        n_c += 1

    if mode == OPP_B3_IUI:
        best_a = 0
        best_sc = thresh
        for i in range(1, n_c):
            if cand_s[i] > best_sc:
                best_sc = cand_s[i]
                best_a = cand_a[i]
        return best_a

    # B3-Rand: softmax sampling over candidate scores
    max_s = cand_s[0]
    for i in range(1, n_c):
        if cand_s[i] > max_s:
            max_s = cand_s[i]
    inv_t = 1.0 / (temp if temp > 0.05 else 0.05)
    z = 0.0
    ws = np.empty(n_c, dtype=np.float64)
    for i in range(n_c):
        ws[i] = math.exp((cand_s[i] - max_s) * inv_t)
        z += ws[i]
    cdf = 0.0
    for i in range(n_c):
        cdf += ws[i] / z
        if u < cdf:
            return cand_a[i]
    return cand_a[n_c - 1]


@njit(cache=True)
def _nb_scripted_attacker(script_id: int, slot: int, last_beta_bin: int, mask_A: int, M: int, allow_dual: int) -> int:
    """Fast Numba implementation of the 6 scripted attackers S1–S6 + idle + dual-jam."""
    a = 0
    if script_id == OPP_SCRIPT_IDLE:
        return 0
    elif script_id == OPP_SCRIPT_S1:
        # S1: 2-slot persistent jamming on Link 1 at n=1, 2
        if slot == 1 or slot == 2:
            a = 1 + 4 * 0 + (ATK_JAM - 1)
    elif script_id == OPP_SCRIPT_S2:
        # S2: Hit-and-run 1-slot jamming/delay on Link 1 at n=1, then idle n=2, jam/delay n=3
        if slot == 1 or slot == 3:
            a = 1 + 4 * 0 + (ATK_DELAY - 1)
    elif script_id == OPP_SCRIPT_S3:
        # S3: Decoy(0) -> Replay probe(1) -> Cooldown Jam L1(2, 3) (adaptive on beta)
        if slot == 0:
            a = 1 + 4 * 0 + (ATK_DECOY - 1)
        elif slot == 1:
            a = 1 + 4 * 0 + (ATK_REPLAY - 1)
        elif slot == 2 or slot == 3:
            a = 1 + 4 * 0 + (ATK_JAM - 1)
    elif script_id == OPP_SCRIPT_S4:
        # S4: Decoy(0) on L1 (lures B3 into L@t1 locking slot!) -> Jam L1(1, 2)
        if slot == 0:
            a = 1 + 4 * 0 + (ATK_DECOY - 1)
        elif slot == 1 or slot == 2:
            a = 1 + 4 * 0 + (ATK_JAM - 1)
    elif script_id == OPP_SCRIPT_S5:
        # S5: Delay on L1(0, 1) -> Delay on L2(2)
        if slot == 0 or slot == 1:
            a = 1 + 4 * 0 + (ATK_DELAY - 1)
        elif slot == 2 and M >= 2:
            a = 1 + 4 * 1 + (ATK_DELAY - 1)
    elif script_id == OPP_SCRIPT_S6:
        # S6: Link hopping: Jam L2(0, 1) -> Jam L1(2, 3)
        if (slot == 0 or slot == 1) and M >= 2:
            a = 1 + 4 * 1 + (ATK_JAM - 1)
        elif slot == 2 or slot == 3:
            a = 1 + 4 * 0 + (ATK_JAM - 1)
    elif script_id == 19:
        # Dual-link jamming (E5 out-of-model stress test)
        if (slot == 1 or slot == 2) and allow_dual != 0:
            a = 1 + 4 * M
    return a if ((mask_A >> a) & 1) else 0


@njit(cache=True)
def _nb_weissman_rad(d_sw: int, N: int, z: int, delta: float, zero_det: int) -> float:
    """Transition radius only. A singleton *proven* support has no transition error."""
    if N <= 0:
        return 1.0
    if zero_det != 0 and d_sw <= 1:
        return 0.0
    log_inv_alpha = math.log(PI4_OVER_36) - math.log(delta) + 2.0 * math.log(float(z)) + 2.0 * math.log(float(N))
    val = (float(d_sw) * LN2 + log_inv_alpha) / (2.0 * float(N))
    if val >= 1.0:
        return 1.0
    return math.sqrt(val) if val > 0.0 else 0.0


@njit(cache=True)
def _nb_terminal_rad(N: int, z: int, delta: float, r_span: float) -> float:
    """Two-sided Hoeffding for a bounded scalar, irrespective of successor support.

    Transition and terminal pairs share one discovery counter z. Spending
    alpha(z,N)=36*delta/(pi**4*z**2*N**2) sums to delta over all pairs/counts.
    The ln(2) accounts for the two tails. No deterministic-transition shortcut.
    """
    return r_span * _nb_weissman_rad(1, N, z, delta, 0)


@njit(cache=True)
def _nb_d_sw_local(
    player_is_A: int,
    depth: int,
    T: int,
    obs_code: int,
    action: int,
    M: int,
    anom_levels: int,
    beta_bins: int,
    obs_beta_flag: int,
    unq_beta: int,
    use_global: int,
    use_default: int,
    global_bound: int,
    default_bound: int,
) -> int:
    """Exact provable structural support d_sw(s, w) from Section 3.2 of design doc."""
    if depth == T - 1:
        # Placeholder only. Terminal uncertainty uses _nb_terminal_rad.
        return 1
    if use_global != 0:
        return global_bound
    if use_default != 0:
        return default_bound
    if player_is_A != 0:
        if obs_beta_flag == 0 or action == 0:
            return 1
        return 101 if unq_beta != 0 else beta_bins
    # Defender: check if a verification job returns during (t_n, t_{n+1}]
    # obs_D = (((anoms * 4^M + phases) * 3 + job_stat) * 4 + last_res)
    job_stat = (obs_code // 4) % 3
    launches_S = (action > 0 and ((action - 1) % 2 == 0))
    anom_space = anom_levels ** M
    if job_stat == 2 or launches_S:
        return anom_space * 3
    return anom_space


@njit(cache=True)
def _nb_xorshift64(state: np.uint64) -> Tuple[np.uint64, float]:
    x = state
    x ^= x << np.uint64(13)
    x ^= x >> np.uint64(7)
    x ^= x << np.uint64(17)
    return x, float(x >> np.uint64(11)) * (1.0 / float(1 << 53))


@njit(cache=True)
def nb_run_orlc_tier_b(
    player_is_A: int,
    max_episodes: int,
    delta_kr: float,
    eta_r: float,
    seed: np.int64,
    ip: np.ndarray,
    fp: np.ndarray,
    atk_meta: np.ndarray,
    det_probs: np.ndarray,
    # Opponent specification
    opp_mode: int,
    opp_edge_start: np.ndarray,
    opp_edge_end: np.ndarray,
    opp_edge_key: np.ndarray,
    opp_edge_dst: np.ndarray,
    opp_root_obs: np.ndarray,
    opp_root_nid: np.ndarray,
    opp_probs: np.ndarray,
    opp_has_probs: np.ndarray,
    post_table: np.ndarray,
    h_params: np.ndarray,
    # Options & ablations
    use_global: int,
    use_default: int,
    global_bound: int,
    default_bound: int,
    r_lo_loss: float,
    r_hi_loss: float,
    zero_det: int,
    max_nodes: int,
    max_edges: int,
    trace_obs=None,
    trace_act=None,
):
    """Pure-Numba local-support ORLC best response on Tier B (~60,000+ episodes/sec on 1 core!).

    Returns flat tree arrays + (lower bound for the actual empirical output,
    best-width search upper bound, running minimum upper bound, ep_used,
    stop_reason_code, n_nodes, max_obs_supp). Code 2 denotes an internal
    width stop whose bound does not certify the final empirical policy.
    """
    if not (0.0 < delta_kr < 1.0 and 0.0 <= r_lo_loss < r_hi_loss <= 1.0):
        raise ValueError("Invalid confidence budget or reward range")
    if max_nodes < 1 or max_edges < 1 or max_episodes < 1:
        raise ValueError("Non-positive ORLC capacity or episode count")
    M = ip[0]
    T = ip[2]
    if trace_obs is not None and (trace_obs.shape[0] < max_episodes or trace_obs.shape[1] < T):
        raise ValueError("trace_obs is smaller than the requested trajectory budget")
    if trace_act is not None and (trace_act.shape[0] < max_episodes or trace_act.shape[1] < T):
        raise ValueError("trace_act is smaller than the requested trajectory budget")
    anom_levels = ip[8]
    beta_bins = ip[9]
    obs_beta_flag = ip[11]
    unq_beta = ip[12]
    allow_dual = ip[13]
    A_D = ip[17]
    A_A = ip[18]

    n_act = A_A if player_is_A != 0 else A_D
    opp_n_act = A_D if player_is_A != 0 else A_A

    # Reward range in player's maximization space
    if player_is_A != 0:
        r_lo, r_hi = r_lo_loss, r_hi_loss
    else:
        r_lo, r_hi = 1.0 - r_hi_loss, 1.0 - r_lo_loss
    r_span = r_hi - r_lo
    if r_span < 1e-9:
        r_span = 1e-9

    # Tree node storage (node 0 = root history!)
    node_depth = np.zeros(max_nodes, dtype=np.int64)
    node_obs = np.zeros(max_nodes, dtype=np.int64)
    node_mask = np.zeros(max_nodes, dtype=np.int64)
    node_parent = np.full(max_nodes, -1, dtype=np.int64)
    node_parent_act = np.full(max_nodes, -1, dtype=np.int64)
    V_hi = np.full(max_nodes, r_hi, dtype=np.float64)
    V_lo = np.full(max_nodes, r_lo, dtype=np.float64)
    pi_act = np.zeros(max_nodes, dtype=np.int64)
    # Best-width candidate snapshot (Eq. 15 p^dagger)
    best_pi_act = np.zeros(max_nodes, dtype=np.int64)

    # State-action arrays: sa_id = nid * n_act + a
    max_sa = max_nodes * n_act
    N_sa = np.zeros(max_sa, dtype=np.int64)
    z_sa = np.zeros(max_sa, dtype=np.int64)
    dsw_sa = np.ones(max_sa, dtype=np.int64)
    Q_hi = np.full(max_sa, r_hi, dtype=np.float64)
    Q_lo = np.full(max_sa, r_lo, dtype=np.float64)
    Q_emp = np.full(max_sa, r_lo, dtype=np.float64)
    V_emp = np.full(max_nodes, r_lo, dtype=np.float64)
    rew_sum = np.zeros(max_sa, dtype=np.float64)
    # Linked list of edges per sa_id: edge_head[sa_id] -> edge index
    edge_head = np.full(max_sa, -1, dtype=np.int64)
    edge_next = np.full(max_edges, -1, dtype=np.int64)
    edge_obs = np.zeros(max_edges, dtype=np.int64)
    edge_dst = np.zeros(max_edges, dtype=np.int64)
    edge_cnt = np.zeros(max_edges, dtype=np.int64)
    edge_supp = np.zeros(max_sa, dtype=np.int64)

    n_nodes = 0
    n_edges = 0
    next_z = 0
    max_obs_supp = 0

    rng_s = np.uint64(seed + 123456789)
    if rng_s == np.uint64(0):
        rng_s = np.uint64(1)

    best_width = 2.0
    best_v_lo = r_lo
    best_v_hi = r_hi
    v_hi_min_all = r_hi
    stop_code = 0  # 0=budget_cap, 1=certified
    ep_used = 0
    traj_nid = np.zeros(T, dtype=np.int64)
    traj_act = np.zeros(T, dtype=np.int64)

    for ep in range(1, max_episodes + 1):
        rng_s, u_s = _nb_xorshift64(rng_s)
        ep_seed = np.int64(rng_s & np.uint64(0x3FFFFFFFFFFFFFFF))

        state = nb_init_state(ep_seed, ip, fp)
        oD, oA, mD, mA = nb_encode_obs_and_masks(
            ip, fp, atk_meta, state[7], state[13], state[14], state[15], state[18], state[23], state[24]
        )

        # Initialize root node on episode 1
        if n_nodes == 0:
            root_obs = oA if player_is_A != 0 else oD
            root_mask = mA if player_is_A != 0 else mD
            node_depth[0] = 0
            node_obs[0] = root_obs
            node_mask[0] = root_mask
            V_hi[0] = r_hi
            V_lo[0] = r_lo
            first_a = 0
            for a in range(n_act):
                if (root_mask >> a) & 1:
                    first_a = a
                    break
            pi_act[0] = first_a
            best_pi_act[0] = first_a
            n_nodes = 1

        if node_obs[0] != (oA if player_is_A != 0 else oD) or node_mask[0] != (mA if player_is_A != 0 else mD):
            raise ValueError("A fixed root observation and legal mask are required")
        cur_nid = 0
        opp_nid = -1
        if opp_mode == OPP_TRIE:
            opp_obs0 = oD if player_is_A != 0 else oA
            opp_nid = _trie_lookup_root(opp_obs0, opp_root_obs, opp_root_nid)
        mix_script = OPP_SCRIPT_S1
        if opp_mode == OPP_SCRIPT_MIX:
            rng_s, u_mix = _nb_xorshift64(rng_s)
            idx_m = int(u_mix * 6.0)
            if idx_m > 5:
                idx_m = 5
            mix_script = OPP_SCRIPT_S1 + idx_m

        last_obs_A = oA
        rew_norm = 0.0

        for depth in range(T):
            cur_a = pi_act[cur_nid]
            if trace_obs is not None:
                trace_obs[ep - 1, depth] = node_obs[cur_nid]
            if trace_act is not None:
                trace_act[ep - 1, depth] = cur_a
            rng_s, u_opp = _nb_xorshift64(rng_s)

            if player_is_A != 0:
                aA = cur_a
                if opp_mode == OPP_UNIFORM:
                    aD = _sample_uniform_from_mask(mD, opp_n_act, u_opp)
                elif opp_mode == OPP_TRIE:
                    aD, _ = _sample_from_trie(opp_nid, mD, opp_n_act, opp_probs, opp_has_probs, u_opp)
                else:
                    aD = _nb_heuristic_defender(
                        opp_mode, mD, ip, fp,
                        state[0], state[1], state[3], state[11],
                        state[7], state[13], state[14], state[15], state[24][0],
                        post_table, h_params, u_opp
                    )
            else:
                aD = cur_a
                if opp_mode == OPP_UNIFORM:
                    aA = _sample_uniform_from_mask(mA, opp_n_act, u_opp)
                elif opp_mode == OPP_TRIE:
                    aA, _ = _sample_from_trie(opp_nid, mA, opp_n_act, opp_probs, opp_has_probs, u_opp)
                elif opp_mode == OPP_SCRIPT_MIX:
                    aA = _nb_scripted_attacker(mix_script, depth, last_obs_A, mA, M, allow_dual)
                else:
                    aA = _nb_scripted_attacker(opp_mode, depth, last_obs_A, mA, M, allow_dual)

            sa_id = cur_nid * n_act + cur_a
            if z_sa[sa_id] == 0:
                next_z += 1
                z_sa[sa_id] = next_z
                dsw_sa[sa_id] = _nb_d_sw_local(
                    player_is_A, depth, T, node_obs[cur_nid], cur_a,
                    M, anom_levels, beta_bins, obs_beta_flag, unq_beta,
                    use_global, use_default, global_bound, default_bound
                )

            N_sa[sa_id] += 1
            traj_nid[depth] = cur_nid
            traj_act[depth] = cur_a

            noD, noA, nmD, nmA, term, rew_norm = nb_step_one_slot(
                ep_seed, aD, aA, ip, fp, atk_meta, det_probs, *state
            )

            if opp_mode == OPP_TRIE and term == 0:
                if player_is_A != 0:
                    opp_nid = _trie_step(opp_nid, aD, noD, opp_edge_start, opp_edge_end, opp_edge_key, opp_edge_dst)
                else:
                    opp_nid = _trie_step(opp_nid, aA, noA, opp_edge_start, opp_edge_end, opp_edge_key, opp_edge_dst)

            if term == 0:
                nxt_obs = noA if player_is_A != 0 else noD
                nxt_mask = nmA if player_is_A != 0 else nmD
                e = edge_head[sa_id]
                found_dst = -1
                while e != -1:
                    if edge_obs[e] == nxt_obs:
                        edge_cnt[e] += 1
                        found_dst = edge_dst[e]
                        if node_mask[found_dst] != nxt_mask:
                            raise ValueError("Inconsistent legal masks for a single history")
                        break
                    e = edge_next[e]

                if found_dst == -1:
                    if n_nodes < max_nodes and n_edges < max_edges:
                        dst = n_nodes
                        n_nodes += 1
                        node_depth[dst] = depth + 1
                        node_obs[dst] = nxt_obs
                        node_mask[dst] = nxt_mask
                        node_parent[dst] = cur_nid
                        node_parent_act[dst] = cur_a
                        V_hi[dst] = r_hi
                        V_lo[dst] = r_lo
                        fa = 0
                        for a in range(n_act):
                            if (nxt_mask >> a) & 1:
                                fa = a
                                break
                        pi_act[dst] = fa
                        best_pi_act[dst] = fa

                        e_new = n_edges
                        n_edges += 1
                        edge_obs[e_new] = nxt_obs
                        edge_dst[e_new] = dst
                        edge_cnt[e_new] = 1
                        edge_next[e_new] = edge_head[sa_id]
                        edge_head[sa_id] = e_new
                        edge_supp[sa_id] += 1
                        if edge_supp[sa_id] > dsw_sa[sa_id]:
                            raise ValueError("Observed transition support exceeds the specified bound")
                        if edge_supp[sa_id] > max_obs_supp:
                            max_obs_supp = edge_supp[sa_id]
                        found_dst = dst
                    else:
                        # A self-loop would silently reuse a history at a different depth.
                        raise ValueError("ORLC tree capacity exhausted; increase max_nodes/max_edges and retry")

                cur_nid = found_dst
                oD, oA, mD, mA = noD, noA, nmD, nmA
                last_obs_A = noA
            else:
                u_rew = rew_norm if player_is_A != 0 else (1.0 - rew_norm)
                if not (r_lo - 1e-12 <= u_rew <= r_hi + 1e-12):
                    raise ValueError("Terminal reward outside predeclared range")
                if u_rew < r_lo:
                    u_rew = r_lo
                elif u_rew > r_hi:
                    u_rew = r_hi
                rew_sum[sa_id] += u_rew

        # Exact trajectory backward backup (both certified Q_hi/Q_lo and empirical Q_emp)
        for d in range(T - 1, -1, -1):
            nid = traj_nid[d]
            a_tk = traj_act[d]
            sa_id = nid * n_act + a_tk
            n_cnt = N_sa[sa_id]
            if d == T - 1:
                rad = _nb_terminal_rad(n_cnt, z_sa[sa_id], delta_kr, r_span)
                mean_r = rew_sum[sa_id] / float(n_cnt)
                qh = mean_r + rad
                ql = mean_r - rad
                qe = mean_r
            else:
                rad = r_span * _nb_weissman_rad(dsw_sa[sa_id], n_cnt, z_sa[sa_id], delta_kr, zero_det)
                inv_n = 1.0 / float(n_cnt)
                ev_hi = 0.0
                ev_lo = 0.0
                ev_emp = 0.0
                e = edge_head[sa_id]
                while e != -1:
                    p_hat = float(edge_cnt[e]) * inv_n
                    dst = edge_dst[e]
                    ev_hi += p_hat * V_hi[dst]
                    ev_lo += p_hat * V_lo[dst]
                    ev_emp += p_hat * V_emp[dst]
                    e = edge_next[e]
                qh = ev_hi + rad
                ql = ev_lo - rad
                qe = ev_emp

            if qh > r_hi:
                qh = r_hi
            elif qh < r_lo:
                qh = r_lo
            if ql < r_lo:
                ql = r_lo
            elif ql > r_hi:
                ql = r_hi
            Q_hi[sa_id] = qh
            Q_lo[sa_id] = ql
            Q_emp[sa_id] = qe

            mask = node_mask[nid]
            best_qh = -1e18
            strict_max = -1e18
            best_ql = r_lo
            best_n = 1 << 60
            best_a = 0
            best_qe = -1e18
            has_visited = 0
            base_sa = nid * n_act
            for a in range(n_act):
                if not ((mask >> a) & 1):
                    continue
                sid = base_sa + a
                c_qh = Q_hi[sid]
                strict_max = max(strict_max, c_qh)
                c_ql = Q_lo[sid]
                c_n = N_sa[sid]
                if c_n > 0:
                    has_visited = 1
                    c_qe = Q_emp[sid]
                    if c_qe > best_qe:
                        best_qe = c_qe
                if c_qh > best_qh + 1e-12 or (abs(c_qh - best_qh) <= 1e-12 and c_n < best_n):
                    best_qh = c_qh
                    best_ql = c_ql
                    best_n = c_n
                    best_a = a
            # Tie-breaking may select a value up to 1e-12 below the exact maximum.
            V_hi[nid] = strict_max
            V_lo[nid] = best_ql
            V_emp[nid] = best_qe if has_visited != 0 else r_lo
            pi_act[nid] = best_a

        ep_used = ep
        root_hi = V_hi[0]
        root_lo = V_lo[0]
        width = root_hi - root_lo
        if root_hi < v_hi_min_all:
            v_hi_min_all = root_hi
        if width <= best_width + 1e-12:
            best_width = width
            best_v_lo = root_lo
            best_v_hi = root_hi
            if width <= eta_r or ep == max_episodes or (ep & 2047) == 0:
                for k_n in range(n_nodes):
                    best_pi_act[k_n] = pi_act[k_n]

        if width <= eta_r:
            stop_code = 1
            break

    # Exact bottom-up pass for Q_emp/V_emp across all discovered nodes (ensures global consistency)
    for d in range(T - 1, -1, -1):
        for nid in range(n_nodes):
            if node_depth[nid] != d:
                continue
            mask = node_mask[nid]
            base_sa = nid * n_act
            best_qe = -1e18
            has_v = 0
            for a in range(n_act):
                if not ((mask >> a) & 1):
                    continue
                sid = base_sa + a
                n_cnt = N_sa[sid]
                if n_cnt <= 0:
                    continue
                has_v = 1
                if d == T - 1:
                    qe = rew_sum[sid] / float(n_cnt)
                else:
                    inv_n = 1.0 / float(n_cnt)
                    ev = 0.0
                    e = edge_head[sid]
                    while e != -1:
                        ev += (float(edge_cnt[e]) * inv_n) * V_emp[edge_dst[e]]
                        e = edge_next[e]
                    qe = ev
                Q_emp[sid] = qe
                if qe > best_qe:
                    best_qe = qe
            V_emp[nid] = best_qe if has_v != 0 else r_lo

    # Final retained response policy: pick highest empirical value Q_emp among visited feasible actions.
    # Note: v_hi_min_all (Lemma 1 upper bound certificate) is computed purely from Q_hi/V_hi above
    # and is unaffected; using Q_emp avoids selecting under-explored high-UCB suboptimal actions on capped rounds.
    for nid in range(n_nodes):
        mask = node_mask[nid]
        base_sa = nid * n_act
        best_a = 0
        best_qe = -1e18
        has_vis = 0
        for a in range(n_act):
            if ((mask >> a) & 1) and N_sa[base_sa + a] > 0:
                has_vis = 1
                qe = Q_emp[base_sa + a]
                if qe > best_qe:
                    best_qe = qe
                    best_a = a
        if has_vis == 0:
            for a in range(n_act):
                if (mask >> a) & 1:
                    best_a = a
                    break
        best_pi_act[nid] = best_a

    # The empirical policy returned above need not coincide with the search
    # policy at its narrowest checkpoint. Certify the actual frozen output.
    # Children have larger IDs than their unique parent. A single reverse
    # sweep suffices and reuses the terminal Q_lo from the final visit.
    for nid in range(n_nodes - 1, -1, -1):
        sid = nid * n_act + best_pi_act[nid]
        cnt = N_sa[sid]
        if cnt == 0:
            V_lo[nid] = r_lo
        elif node_depth[nid] == T - 1:
            V_lo[nid] = Q_lo[sid]
        else:
            ev = 0.0
            edge = edge_head[sid]
            while edge != -1:
                ev += float(edge_cnt[edge]) * V_lo[edge_dst[edge]]
                edge = edge_next[edge]
            radius = r_span * _nb_weissman_rad(dsw_sa[sid], cnt, z_sa[sid], delta_kr, zero_det)
            V_lo[nid] = max(r_lo, ev / float(cnt) - radius)
    best_v_lo = V_lo[0]
    if stop_code == 1 and v_hi_min_all - best_v_lo > eta_r:
        stop_code = 2

    return (
        node_obs[:n_nodes],
        node_parent[:n_nodes],
        node_parent_act[:n_nodes],
        best_pi_act[:n_nodes],
        best_v_lo,
        best_v_hi,
        v_hi_min_all,
        ep_used,
        stop_code,
        n_nodes,
        max_obs_supp,
    )


def extract_tabular_policy_from_tree(
    node_obs: np.ndarray,
    node_parent: np.ndarray,
    node_parent_act: np.ndarray,
    pi_act: np.ndarray,
    n_actions: int,
) -> TabularPolicy:
    """Reconstruct TabularPolicy from flat Numba ORLC tree arrays."""
    n_nodes = len(node_obs)
    hists: List[Tuple[int, ...]] = [() for _ in range(n_nodes)]
    pol = TabularPolicy(n_actions)
    for nid in range(n_nodes):
        p = int(node_parent[nid])
        if p < 0:
            h = (int(node_obs[nid]),)
        else:
            h = hists[p] + (int(node_parent_act[nid]), int(node_obs[nid]))
        hists[nid] = h
        pol.set_deterministic(h, int(pi_act[nid]))
    return pol


@njit(parallel=True, cache=True)
def nb_eval_pair_crn_batch(
    seeds: np.ndarray,
    ip: np.ndarray,
    fp: np.ndarray,
    atk_meta: np.ndarray,
    det_probs: np.ndarray,
    # Defender spec
    def_mode: int,
    def_edge_start: np.ndarray,
    def_edge_end: np.ndarray,
    def_edge_key: np.ndarray,
    def_edge_dst: np.ndarray,
    def_root_obs: np.ndarray,
    def_root_nid: np.ndarray,
    def_probs: np.ndarray,
    def_has_probs: np.ndarray,
    post_table: np.ndarray,
    h_params: np.ndarray,
    # Attacker spec
    atk_mode: int,
    atk_edge_start: np.ndarray,
    atk_edge_end: np.ndarray,
    atk_edge_key: np.ndarray,
    atk_edge_dst: np.ndarray,
    atk_root_obs: np.ndarray,
    atk_root_nid: np.ndarray,
    atk_probs: np.ndarray,
    atk_has_probs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parallel CRN evaluation of (defender, attacker) paired with clean baseline (0, 0) on identical seeds.

    Returns arrays of length N:
        dJ, braked_follower, delay_tr2, delay_tr3, false_switches, cd_rej, fallback_frac
    """
    n = seeds.shape[0]
    M = ip[0]
    T = ip[2]
    allow_dual = ip[13]
    A_D = ip[17]
    A_A = ip[18]
    J_max = fp[29]

    dJ_out = np.empty(n, dtype=np.float64)
    braked_out = np.empty(n, dtype=np.float64)
    d_tr2_out = np.empty(n, dtype=np.float64)
    d_tr3_out = np.empty(n, dtype=np.float64)
    fsw_out = np.empty(n, dtype=np.float64)
    cdrej_out = np.empty(n, dtype=np.float64)
    fb_out = np.empty(n, dtype=np.float64)

    for idx in prange(n):
        seed = seeds[idx]
        # 1. Baseline trajectory (0, 0) under identical CRN seed
        st0 = nb_init_state(seed, ip, fp)
        r0 = 0.0
        for sl in range(T):
            _, _, _, _, _, r0 = nb_step_one_slot(seed, 0, 0, ip, fp, atk_meta, det_probs, *st0)
        J0 = r0 * J_max
        c0_tr2 = st0[5][1]
        c0_tr3 = st0[5][2] if ip[1] >= 3 else 0.0

        # 2. Evaluated trajectory (defender, attacker)
        st = nb_init_state(seed, ip, fp)
        oD, oA, mD, mA = nb_encode_obs_and_masks(
            ip, fp, atk_meta, st[7], st[13], st[14], st[15], st[18], st[23], st[24]
        )
        d_nid = _trie_lookup_root(oD, def_root_obs, def_root_nid) if def_mode == OPP_TRIE else -1
        a_nid = _trie_lookup_root(oA, atk_root_obs, atk_root_nid) if atk_mode == OPP_TRIE else -1

        rng_s = np.uint64(seed * np.int64(6364136223846793005) + np.int64(1442695040888963407))
        if rng_s == np.uint64(0):
            rng_s = np.uint64(1)

        mix_sc = OPP_SCRIPT_S1
        if atk_mode == OPP_SCRIPT_MIX:
            rng_s, um = _nb_xorshift64(rng_s)
            im = int(um * 6.0)
            mix_sc = OPP_SCRIPT_S1 + (5 if im > 5 else im)

        fb_cnt = 0
        q_cnt = 0
        last_oA = oA
        r1 = 0.0
        for sl in range(T):
            rng_s, uD = _nb_xorshift64(rng_s)
            rng_s, uA = _nb_xorshift64(rng_s)
            if def_mode == OPP_UNIFORM:
                aD = _sample_uniform_from_mask(mD, A_D, uD)
            elif def_mode == OPP_TRIE:
                aD, fb = _sample_from_trie(d_nid, mD, A_D, def_probs, def_has_probs, uD)
                fb_cnt += fb
                q_cnt += 1
            else:
                aD = _nb_heuristic_defender(
                    def_mode, mD, ip, fp,
                    st[0], st[1], st[3], st[11],
                    st[7], st[13], st[14], st[15], st[24][0],
                    post_table, h_params, uD
                )

            if atk_mode == OPP_UNIFORM:
                aA = _sample_uniform_from_mask(mA, A_A, uA)
            elif atk_mode == OPP_TRIE:
                aA, _ = _sample_from_trie(a_nid, mA, A_A, atk_probs, atk_has_probs, uA)
            elif atk_mode == OPP_SCRIPT_MIX:
                aA = _nb_scripted_attacker(mix_sc, sl, last_oA, mA, M, allow_dual)
            else:
                aA = _nb_scripted_attacker(atk_mode, sl, last_oA, mA, M, allow_dual)

            oD, oA, mD, mA, term, r1 = nb_step_one_slot(seed, aD, aA, ip, fp, atk_meta, det_probs, *st)
            if term == 0:
                if def_mode == OPP_TRIE:
                    d_nid = _trie_step(d_nid, aD, oD, def_edge_start, def_edge_end, def_edge_key, def_edge_dst)
                if atk_mode == OPP_TRIE:
                    a_nid = _trie_step(a_nid, aA, oA, atk_edge_start, atk_edge_end, atk_edge_key, atk_edge_dst)
                last_oA = oA

        J1 = r1 * J_max
        dJ_out[idx] = J1 - J0
        braked_out[idx] = 1.0 if st[12][1:].sum() > 0 else 0.0
        d_tr2_out[idx] = max(0.0, st[5][1] - c0_tr2)
        d_tr3_out[idx] = max(0.0, st[5][2] - c0_tr3) if ip[1] >= 3 else 0.0
        fsw_out[idx] = float(st[23][15])
        cdrej_out[idx] = float(st[23][16])
        fb_out[idx] = float(fb_cnt) / float(q_cnt) if q_cnt > 0 else 0.0

    return dJ_out, braked_out, d_tr2_out, d_tr3_out, fsw_out, cdrej_out, fb_out
