"""Numba-accelerated CBTC simulator strictly matching simulator.py (Table III, Eq. 1–11) bit-for-bit."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
from numba import njit, prange

from .config import (
    ATK_DECOY,
    ATK_DELAY,
    ATK_IDLE,
    ATK_JAM,
    ATK_REPLAY,
    PHASE_BACKUP,
    PHASE_COOLDOWN,
    PHASE_PRIMARY,
    PHASE_SWITCHING,
    RES_ALERT,
    RES_INVALID,
    RES_NONE,
    RES_NORMAL,
    ScenarioConfig,
)
from .rng import (
    MECH_DETECTOR_ALERT,
    MECH_JOB_FAIL,
    MECH_OUTAGE_DUR,
    MECH_OUTAGE_OCCUR,
    MECH_OUTAGE_START,
    MECH_SUMMARY_ANOM,
)

COND_CLEAN = 0
COND_JAM = 1
COND_DELAY = 2
COND_REPLAY = 3
COND_DECOY = 4
COND_OUTAGE = 5


@njit(cache=True)
def _nb_splitmix64(x: np.uint64) -> np.uint64:
    x = np.uint64(x + np.uint64(0x9E3779B97F4A7C15))
    x = np.uint64((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9))
    x = np.uint64((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB))
    return np.uint64(x ^ (x >> np.uint64(31)))


@njit(cache=True)
def nb_keyed_uniform(episode_seed: np.int64, mech: np.int64, obj: np.int64, seq: np.int64) -> float:
    h = _nb_splitmix64(np.uint64(episode_seed))
    h = _nb_splitmix64(h ^ np.uint64(np.uint64(mech) * np.uint64(0xD6E8FEB86659FD93)))
    h = _nb_splitmix64(h ^ np.uint64(np.uint64(obj) * np.uint64(0xA5A3564E27F8862D)))
    h = _nb_splitmix64(h ^ np.uint64(seq))
    return float(h >> np.uint64(11)) * (1.0 / float(1 << 53))


@njit(cache=True)
def nb_keyed_exp(episode_seed: np.int64, mech: np.int64, obj: np.int64, seq: np.int64, mean: float) -> float:
    u = nb_keyed_uniform(episode_seed, mech, obj, seq)
    if u < 1e-15:
        u = 1e-15
    return -mean * math.log(u)


def pack_params(cfg: ScenarioConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack ScenarioConfig into flat NumPy arrays for Numba @njit kernels."""
    hws = cfg.effective_headways()
    ip = np.array([
        cfg.num_links,                                      # 0: M
        cfg.num_trains,                                     # 1: N_trains
        cfg.T,                                              # 2: T
        cfg.attack_slots,                                   # 3: attack_slots
        cfg.b_bar,                                          # 4: b_bar
        cfg.c_S,                                            # 5: c_S
        cfg.c_L,                                            # 6: c_L
        cfg.alpha_delta,                                    # 7: alpha_delta
        cfg.anom_levels,                                    # 8: anom_levels
        cfg.beta_bins,                                      # 9: beta_bins
        1 if cfg.mechanisms.infinite_tokens else 0,         # 10: infinite_tokens
        1 if cfg.mechanisms.attacker_observes_beta else 0,  # 11: obs_beta
        1 if cfg.mechanisms.unquantized_beta else 0,        # 12: unquantized_beta
        1 if cfg.mechanisms.allow_dual_link_attack else 0,  # 13: allow_dual
        int(round(cfg.delta / cfg.sim_dt)),                 # 14: n_sub
        int(round(cfg.report_period / cfg.sim_dt)),         # 15: rep_every
        int(round(cfg.ma_update_period / cfg.sim_dt)),      # 16: ma_every
        cfg.num_defender_actions,                           # 17: A_D
        cfg.num_attacker_actions,                           # 18: A_A
        1 if cfg.enforce_first_slot_log_admission else 0,   # 19: enforce_first_slot
        cfg.detector.K_S,                                   # 20: K_S
        cfg.detector.K_L,                                   # 21: K_L
    ], dtype=np.int64)

    fp = np.array([
        cfg.H,                                              # 0: H
        cfg.delta,                                          # 1: delta
        cfg.sim_dt,                                         # 2: dt
        cfg.u_bar,                                          # 3: u_bar
        cfg.f_S,                                            # 4: f_S
        cfg.f_L,                                            # 5: f_L
        cfg.tau_ret,                                        # 6: tau_ret
        cfg.p_fail,                                         # 7: p_fail
        cfg.T_sw,                                           # 8: T_sw
        cfg.T_bak,                                          # 9: T_bak
        cfg.effective_T_cool(),                             # 10: T_cool
        cfg.L_trn,                                          # 11: L_trn
        cfg.d_safe,                                         # 12: d_safe
        cfg.v_max,                                          # 13: v_max
        cfg.a_max,                                          # 14: a_max
        cfg.b_max,                                          # 15: b_max
        cfg.d_dwell,                                        # 16: d_dwell
        hws[0],                                             # 17: headway_lead
        hws[1] if len(hws) > 1 else hws[0],                 # 18: headway_follow
        cfg.run_distance,                                   # 19: run_distance
        cfg.B_A0,                                           # 20: B_A0
        cfg.switch_surcharge,                               # 21: switch_surcharge
        cfg.effective_outage_prob(),                        # 22: outage_prob
        cfg.outage_mean_duration,                           # 23: outage_mean_dur
        cfg.delay_added_latency,                            # 24: delay_lat
        cfg.decoy_summary_prob,                             # 25: decoy_sum_p
        cfg.delay_summary_prob,                             # 26: delay_sum_p
        cfg.replay_summary_prob,                            # 27: replay_sum_p
        cfg.clean_summary_fp,                               # 28: clean_sum_fp
        cfg.J_max,                                          # 29: J_max
    ], dtype=np.float64)

    atk_meta = np.zeros((5, 2), dtype=np.float64)
    for m in range(5):
        atk_meta[m, 0] = cfg.kappa[m]
        atk_meta[m, 1] = float(cfg.effective_duration(m))

    det_probs = np.zeros((2, 6), dtype=np.float64)
    # Match COND_* order: 0=clean, 1=jamming, 2=delay, 3=replay, 4=decoy, 5=outage
    cond_names = ["clean", "jamming", "delay", "replay", "decoy", "outage"]
    for c_idx, cname in enumerate(cond_names):
        det_probs[0, c_idx] = cfg.detector.alert_prob("S", cname)
        det_probs[1, c_idx] = cfg.detector.alert_prob("L", cname)

    return ip, fp, atk_meta, det_probs


@njit(cache=True)
def _quantize_anom(age: float, anom_sum: int, u_bar: float, anom_levels: int) -> int:
    if anom_levels == 2:
        return 1 if (age > u_bar + 1e-9 or anom_sum != 0) else 0
    elif anom_levels == 3:
        if age > u_bar + 1e-9:
            return 2
        elif anom_sum != 0:
            return 1
        return 0
    else:
        if age > 3.0 * u_bar:
            return 4
        elif age > u_bar + 1e-9:
            return 3
        elif anom_sum != 0 and age > 0.75:
            return 2
        elif anom_sum != 0:
            return 1
        return 0


@njit(cache=True)
def _quantize_beta(raw_beta: float, obs_beta: int, unquantized: int, beta_bins: int) -> int:
    if obs_beta == 0:
        return 0
    if unquantized != 0:
        return int(round(raw_beta * 100.0))
    if beta_bins == 2:
        return 0 if raw_beta <= 1e-9 else 1
    elif beta_bins == 3:
        if raw_beta <= 1e-9:
            return 0
        elif raw_beta <= 0.5 + 1e-9:
            return 1
        return 2
    else:
        if raw_beta <= 1e-9:
            return 0
        elif raw_beta <= 0.25 + 1e-9:
            return 1
        elif raw_beta <= 0.50 + 1e-9:
            return 2
        elif raw_beta <= 0.75 + 1e-9:
            return 3
        return 4


@njit(cache=True)
def _nb_atk_cost(prev_a: int, cur_a: int, M: int, allow_dual: int, atk_meta: np.ndarray, sw_sur: float) -> float:
    if cur_a == 0:
        return 0.0
    if cur_a == 1 + 4 * M and allow_dual != 0:
        cost = atk_meta[ATK_JAM, 0] * 1.5
    else:
        mode = ((cur_a - 1) % 4) + 1
        cost = atk_meta[mode, 0]
    if prev_a != 0 and cur_a != prev_a:
        cost += sw_sur
    return cost


@njit(cache=True)
def nb_init_state(seed: np.int64, ip: np.ndarray, fp: np.ndarray):
    M = ip[0]
    N_tr = ip[1]
    T = ip[2]
    b_bar = ip[4]
    H = fp[0]
    delta = fp[1]
    L_trn = fp[11]
    d_safe = fp[12]
    hw_lead = fp[17]
    hw_follow = fp[18]
    run_dist = fp[19]
    B_A0 = fp[20]
    outage_prob = fp[22]
    outage_mean = fp[23]

    pos = np.zeros(N_tr, dtype=np.float64)
    for i in range(N_tr - 2, -1, -1):
        hw = hw_lead if i == 0 else hw_follow
        pos[i] = pos[i + 1] + hw
    vel = np.zeros(N_tr, dtype=np.float64)
    goal = np.empty(N_tr, dtype=np.float64)
    ma = np.empty(N_tr, dtype=np.float64)
    arrived = np.full(N_tr, -1.0, dtype=np.float64)
    comp_time = np.full(N_tr, H, dtype=np.float64)
    for i in range(N_tr):
        goal[i] = pos[i] + run_dist
    ma[0] = goal[0]
    for i in range(1, N_tr):
        ma[i] = pos[i - 1] - L_trn - d_safe

    last_rep_pos = np.empty(M, dtype=np.float64)
    for m in range(M):
        last_rep_pos[m] = pos[m]
    last_rep_time = np.zeros(M, dtype=np.float64)
    phase_end = np.full(M, 1e18, dtype=np.float64)
    out_start = np.full(T, 1e18, dtype=np.float64)
    out_end = np.full(T, -1.0, dtype=np.float64)
    outage_link = M - 1
    if outage_prob > 0.0:
        for s in range(T):
            if nb_keyed_uniform(seed, MECH_OUTAGE_OCCUR, outage_link, s) < outage_prob:
                ts = float(s) * delta + nb_keyed_uniform(seed, MECH_OUTAGE_START, outage_link, s) * (delta * 0.60)
                dur = nb_keyed_exp(seed, MECH_OUTAGE_DUR, outage_link, s, outage_mean)
                if dur < 1.5:
                    dur = 1.5
                if dur > delta - 1.0:
                    dur = delta - 1.0
                te = ts + dur
                if te > float(s + 1) * delta:
                    te = float(s + 1) * delta
                out_start[s] = ts
                out_end[s] = te

    done = np.zeros(N_tr, dtype=np.int64)
    braked = np.zeros(N_tr, dtype=np.int64)
    link_sum_anom = np.zeros(M, dtype=np.int64)
    link_ever_anom = np.zeros(M, dtype=np.int64)
    phase = np.zeros(M, dtype=np.int64)
    prev_atk_mode = np.zeros(M, dtype=np.int64)
    prev_outage = np.zeros(M, dtype=np.int64)
    log_count = np.zeros(M, dtype=np.int64)

    dq_arr = np.full((M, 32), 1e18, dtype=np.float64)
    dq_pos = np.zeros((M, 32), dtype=np.float64)
    dq_gen = np.zeros((M, 32), dtype=np.float64)
    dq_len = np.zeros(M, dtype=np.int64)

    # sc_i layout:
    # 0: slot, 1: tokens, 2: job_active, 3: job_link, 4: job_win, 5: job_launch_slot, 6: job_cond,
    # 7: pend_active, 8: pend_link, 9: pend_win, 10: pend_launch_slot, 11: pend_cond, 12: last_res,
    # 13: atk_prev_action, 14: atk_lambda, 15: false_switches, 16: cooldown_rej, 17: cooldown_hits
    sc_i = np.zeros(18, dtype=np.int64)
    sc_i[1] = b_bar

    # sc_f: [t_now, atk_budget, job_comp_end, job_ret_time, pend_ret_time, raw_beta]
    sc_f = np.array([0.0, B_A0, 1e18, 1e18, 1e18, 0.0], dtype=np.float64)

    return (
        pos, vel, goal, ma, arrived, comp_time,
        last_rep_pos, last_rep_time, phase_end, out_start, out_end,
        done, braked, link_sum_anom, link_ever_anom, phase, prev_atk_mode, prev_outage, log_count,
        dq_arr, dq_pos, dq_gen, dq_len, sc_i, sc_f
    )


@njit(cache=True)
def nb_encode_obs_and_masks(
    ip: np.ndarray,
    fp: np.ndarray,
    atk_meta: np.ndarray,
    last_rep_time: np.ndarray,
    link_sum_anom: np.ndarray,
    link_ever_anom: np.ndarray,
    phase: np.ndarray,
    log_count: np.ndarray,
    sc_i: np.ndarray,
    sc_f: np.ndarray,
) -> Tuple[int, int, int, int]:
    M = ip[0]
    attack_slots = ip[3]
    c_S = ip[5]
    c_L = ip[6]
    anom_levels = ip[8]
    beta_bins = ip[9]
    inf_tokens = ip[10]
    obs_beta_flag = ip[11]
    unq_beta = ip[12]
    allow_dual = ip[13]
    A_A = ip[18]
    enforce_first = ip[19]
    K_S = ip[20]
    K_L = ip[21]
    u_bar = fp[3]
    sw_sur = fp[21]

    n = sc_i[0]
    tokens = sc_i[1]
    job_active = sc_i[2]
    job_win = sc_i[4]
    pend_active = sc_i[7]
    pend_link = sc_i[8]
    last_res = sc_i[12]
    atk_prev_a = sc_i[13]
    atk_lam = sc_i[14]
    t_now = sc_f[0]
    atk_budget = sc_f[1]
    raw_beta = sc_f[5]

    code_D = 0
    for m in range(M):
        age = t_now - last_rep_time[m]
        af = _quantize_anom(age, 1 if (link_sum_anom[m] != 0 or link_ever_anom[m] != 0) else 0, u_bar, anom_levels)
        code_D = code_D * anom_levels + af
    for m in range(M):
        code_D = code_D * 4 + phase[m]
    jstat = 0 if job_active == 0 else (1 if job_win == 0 else 2)
    code_D = code_D * 3 + jstat
    code_D = code_D * 4 + last_res

    code_A = _quantize_beta(raw_beta, obs_beta_flag, unq_beta, beta_bins)

    # Defender feasible mask (Eq. 2–3; active verification over n in [1, attack_slots-1])
    mD = 1
    if not (enforce_first != 0 and (n == 0 or n >= attack_slots)):
        if job_active == 0:
            for m in range(M):
                if pend_active != 0 and pend_link == m:
                    continue
                if (enforce_first == 0 or log_count[m] >= K_S) and (inf_tokens != 0 or tokens >= c_S):
                    mD |= (1 << (1 + 2 * m))
                if (enforce_first == 0 or log_count[m] >= K_L) and (inf_tokens != 0 or tokens >= c_L):
                    mD |= (1 << (2 + 2 * m))

    # Attacker feasible mask (Eq. 6–7)
    mA = 1
    if n < attack_slots:
        for a in range(1, A_A):
            if atk_lam > 0 and a != atk_prev_a:
                continue
            cost = _nb_atk_cost(atk_prev_a, a, M, allow_dual, atk_meta, sw_sur)
            if cost <= atk_budget + 1e-9:
                mA |= (1 << a)

    return code_D, code_A, mD, mA


@njit(cache=True)
def nb_step_one_slot(
    seed: np.int64,
    a_D: np.int64,
    a_A: np.int64,
    ip: np.ndarray,
    fp: np.ndarray,
    atk_meta: np.ndarray,
    det_probs: np.ndarray,
    pos: np.ndarray,
    vel: np.ndarray,
    goal: np.ndarray,
    ma: np.ndarray,
    arrived: np.ndarray,
    comp_time: np.ndarray,
    last_rep_pos: np.ndarray,
    last_rep_time: np.ndarray,
    phase_end: np.ndarray,
    out_start: np.ndarray,
    out_end: np.ndarray,
    done: np.ndarray,
    braked: np.ndarray,
    link_sum_anom: np.ndarray,
    link_ever_anom: np.ndarray,
    phase: np.ndarray,
    prev_atk_mode: np.ndarray,
    prev_outage: np.ndarray,
    log_count: np.ndarray,
    dq_arr: np.ndarray,
    dq_pos: np.ndarray,
    dq_gen: np.ndarray,
    dq_len: np.ndarray,
    sc_i: np.ndarray,
    sc_f: np.ndarray,
) -> Tuple[int, int, int, int, int, float]:
    M = ip[0]
    N_tr = ip[1]
    T = ip[2]
    attack_slots = ip[3]
    b_bar = ip[4]
    c_S = ip[5]
    c_L = ip[6]
    alpha_delta = ip[7]
    inf_tokens = ip[10]
    allow_dual = ip[13]
    n_sub = ip[14]
    rep_every = ip[15]
    ma_every = ip[16]
    enforce_first = ip[19]
    K_S = ip[20]
    K_L = ip[21]

    delta = fp[1]
    dt = fp[2]
    u_bar = fp[3]
    f_S = fp[4]
    f_L = fp[5]
    tau_ret = fp[6]
    p_fail = fp[7]
    T_sw = fp[8]
    T_bak = fp[9]
    T_cool = fp[10]
    L_trn = fp[11]
    d_safe = fp[12]
    v_max = fp[13]
    a_max = fp[14]
    b_max = fp[15]
    d_dwell = fp[16]
    sw_sur = fp[21]
    delay_lat = fp[24]
    decoy_sp = fp[25]
    delay_sp = fp[26]
    replay_sp = fp[27]
    clean_sp = fp[28]
    J_max = fp[29]

    n = sc_i[0]
    t0 = float(n) * delta
    t1 = float(n + 1) * delta
    outage_link = M - 1

    rep_total = np.zeros(M, dtype=np.int64)
    rep_bak = np.zeros(M, dtype=np.int64)
    for m in range(M):
        link_ever_anom[m] = 0
    sc_i[12] = RES_NONE

    # 1. Attacker action (Eq. 6–7)
    atk_active_mode = np.zeros(M, dtype=np.int64)
    active_atk_mask = 0
    prev_a = sc_i[13]
    lam = sc_i[14]

    if a_A != 0 and n < attack_slots:
        cost = _nb_atk_cost(prev_a, a_A, M, allow_dual, atk_meta, sw_sur)
        if (lam == 0 or a_A == prev_a) and cost <= sc_f[1] + 1e-9:
            sc_f[1] = max(0.0, sc_f[1] - cost)
            if a_A == 1 + 4 * M and allow_dual != 0:
                mode = ATK_JAM
                for m in range(M):
                    atk_active_mode[m] = mode
                    active_atk_mask |= (1 << m)
            else:
                idx = a_A - 1
                link = idx // 4
                mode = (idx % 4) + 1
                atk_active_mode[link] = mode
                active_atk_mask |= (1 << link)
            if lam > 0:
                sc_i[14] = lam - 1
            elif a_A != prev_a:
                dur = int(atk_meta[mode, 1])
                sc_i[14] = dur - 1 if dur > 1 else 0
            else:
                sc_i[14] = 0
            sc_i[13] = a_A
        else:
            sc_i[14] = 0
            sc_i[13] = 0
    else:
        sc_i[14] = 0
        sc_i[13] = 0

    for m in range(M):
        if (atk_active_mode[m] == ATK_JAM or atk_active_mode[m] == ATK_DELAY) and phase[m] == PHASE_COOLDOWN:
            sc_i[17] += 1

    # 2. Defender action (Eq. 1–4)
    if a_D != 0 and sc_i[2] == 0 and not (enforce_first != 0 and (n == 0 or n >= attack_slots)):
        idx = a_D - 1
        d_link = idx // 2
        d_win = idx % 2
        if not (sc_i[7] != 0 and sc_i[8] == d_link):
            k_req = K_S if d_win == 0 else K_L
            cost_d = c_S if d_win == 0 else c_L
            if (enforce_first == 0 or log_count[d_link] >= k_req) and (inf_tokens != 0 or sc_i[1] >= cost_d):
                if inf_tokens == 0:
                    sc_i[1] -= cost_d
                f_dur = f_S if d_win == 0 else f_L
                cond = COND_CLEAN
                if n > 0:
                    if prev_atk_mode[d_link] != ATK_IDLE:
                        cond = prev_atk_mode[d_link]
                    elif prev_outage[d_link] != 0:
                        cond = COND_OUTAGE
                sc_i[2] = 1
                sc_i[3] = d_link
                sc_i[4] = d_win
                sc_i[5] = n
                sc_i[6] = cond
                sc_f[2] = t0 + f_dur
                sc_f[3] = t0 + f_dur + tau_ret

    for m in range(M):
        prev_atk_mode[m] = atk_active_mode[m]
        if m == outage_link and out_end[n] > t0 and out_start[n] < t1:
            prev_outage[m] = 1
        else:
            prev_outage[m] = 0

    # 3. Sub-step integration strictly per Table III
    base_sub = int(round(t0 / dt))
    for k in range(1, n_sub + 1):
        t_cur = t0 + float(k) * dt
        sub_idx = base_sub + k

        # Step 1: Train movement
        for i in range(N_tr):
            if done[i] != 0:
                continue
            if arrived[i] >= 0.0:
                if t_cur >= arrived[i] + d_dwell - 1e-9:
                    done[i] = 1
                    comp_time[i] = arrived[i] + d_dwell
                continue
            p = pos[i]
            v = vel[i]
            dist_ma = ma[i] - p
            rem_half = 2.0 * dist_ma - v * dt
            if rem_half <= 0.0:
                v_safe = 0.0
            else:
                bdt = b_max * dt
                v_safe = 0.5 * (-bdt + math.sqrt(bdt * bdt + 4.0 * b_max * rem_half))
            v_tgt = v_max if v_max < v_safe else v_safe
            if v_tgt > v:
                v_new = v + a_max * dt
                if v_new > v_tgt:
                    v_new = v_tgt
            elif v_tgt < v:
                v_new = v - b_max * dt
                if v_new < v_tgt:
                    v_new = v_tgt
                if v_new < 0.0:
                    v_new = 0.0
                if ma[i] < goal[i] - 0.5 and v > 1.0:
                    braked[i] = 1
            else:
                v_new = v
            p_new = p + 0.5 * (v + v_new) * dt
            if p_new >= goal[i] - 0.1 and v_new <= a_max * dt + 0.1:
                pos[i] = goal[i]
                vel[i] = 0.0
                arrived[i] = t_cur
            else:
                if p_new > ma[i]:
                    p_new = ma[i]
                    v_new = 0.0
                pos[i] = p_new
                vel[i] = v_new

        # Step 2: Phase transitions & job compute completion
        for m in range(M):
            while phase[m] != PHASE_PRIMARY and phase_end[m] <= t_cur + 1e-9:
                if phase[m] == PHASE_SWITCHING:
                    phase[m] = PHASE_BACKUP
                    phase_end[m] = t_cur + T_bak
                    link_sum_anom[m] = 0
                    dq_len[m] = 0
                elif phase[m] == PHASE_BACKUP:
                    if T_cool > 0.0:
                        phase[m] = PHASE_COOLDOWN
                        phase_end[m] = t_cur + T_cool
                    else:
                        phase[m] = PHASE_PRIMARY
                        phase_end[m] = 1e18
                elif phase[m] == PHASE_COOLDOWN:
                    phase[m] = PHASE_PRIMARY
                    phase_end[m] = 1e18

        if sc_i[2] != 0 and sc_f[2] <= t_cur + 1e-9:
            sc_i[7] = 1
            sc_i[8] = sc_i[3]
            sc_i[9] = sc_i[4]
            sc_i[10] = sc_i[5]
            sc_i[11] = sc_i[6]
            sc_f[4] = sc_f[3]
            sc_i[2] = 0

        # Step 3: Reports & fusion (before Step 4 result return!)
        if sub_idx % rep_every == 0:
            rep_idx = sub_idx // rep_every
            for m in range(M):
                rep_total[m] += 1
                log_count[m] += 1
                qlen = dq_len[m]
                if qlen > 0:
                    new_len = 0
                    for q in range(qlen):
                        if dq_arr[m, q] <= t_cur + 1e-9:
                            if dq_gen[m, q] > last_rep_time[m]:
                                if dq_pos[m, q] > last_rep_pos[m]:
                                    last_rep_pos[m] = dq_pos[m, q]
                                last_rep_time[m] = dq_gen[m, q]
                        else:
                            dq_arr[m, new_len] = dq_arr[m, q]
                            dq_pos[m, new_len] = dq_pos[m, q]
                            dq_gen[m, new_len] = dq_gen[m, q]
                            new_len += 1
                    dq_len[m] = new_len

                if phase[m] == PHASE_BACKUP:
                    rep_bak[m] += 1
                    last_rep_pos[m] = pos[m]
                    last_rep_time[m] = t_cur
                    link_sum_anom[m] = 0
                    continue
                if phase[m] == PHASE_SWITCHING:
                    continue

                mode = atk_active_mode[m]
                in_out = 1 if (m == outage_link and out_start[n] <= t_cur < out_end[n]) else 0
                if mode == ATK_JAM or in_out != 0:
                    continue
                elif mode == ATK_DELAY:
                    if nb_keyed_uniform(seed, MECH_SUMMARY_ANOM, m, rep_idx * 2 + 1) < 0.88:
                        ql = dq_len[m]
                        if ql < 32:
                            dq_arr[m, ql] = t_cur + delay_lat
                            dq_pos[m, ql] = pos[m]
                            dq_gen[m, ql] = t_cur
                            dq_len[m] = ql + 1
                    else:
                        last_rep_pos[m] = pos[m]
                        last_rep_time[m] = t_cur
                    if nb_keyed_uniform(seed, MECH_SUMMARY_ANOM, m, rep_idx * 2) < delay_sp:
                        link_sum_anom[m] = 1
                        link_ever_anom[m] = 1
                elif mode == ATK_REPLAY:
                    last_rep_pos[m] = pos[m]
                    last_rep_time[m] = t_cur
                    if nb_keyed_uniform(seed, MECH_SUMMARY_ANOM, m, rep_idx) < replay_sp:
                        link_sum_anom[m] = 1
                        link_ever_anom[m] = 1
                elif mode == ATK_DECOY:
                    last_rep_pos[m] = pos[m]
                    last_rep_time[m] = t_cur
                    if nb_keyed_uniform(seed, MECH_SUMMARY_ANOM, m, rep_idx) < decoy_sp:
                        link_sum_anom[m] = 1
                        link_ever_anom[m] = 1
                else:
                    last_rep_pos[m] = pos[m]
                    last_rep_time[m] = t_cur
                    if nb_keyed_uniform(seed, MECH_SUMMARY_ANOM, m, rep_idx) < clean_sp:
                        link_sum_anom[m] = 1
                        link_ever_anom[m] = 1
                    else:
                        link_sum_anom[m] = 0

        # Step 4: Job result return & alert acceptance
        if sc_i[7] != 0 and sc_f[4] <= t_cur + 1e-9:
            sc_i[7] = 0
            seq = sc_i[10] * 10 + sc_i[9]
            if nb_keyed_uniform(seed, MECH_JOB_FAIL, sc_i[8], seq) < p_fail:
                res = RES_INVALID
            else:
                pa = det_probs[sc_i[9], sc_i[11]]
                res = RES_ALERT if nb_keyed_uniform(seed, MECH_DETECTOR_ALERT, sc_i[8], seq) < pa else RES_NORMAL
            sc_i[12] = res
            if res == RES_ALERT:
                m = sc_i[8]
                if phase[m] == PHASE_PRIMARY:
                    if sc_i[11] == COND_CLEAN or sc_i[11] == COND_DECOY or sc_i[11] == COND_OUTAGE:
                        sc_i[15] += 1
                    phase[m] = PHASE_SWITCHING
                    phase_end[m] = t_cur + T_sw
                elif phase[m] == PHASE_COOLDOWN:
                    sc_i[16] += 1

        # Step 5: MA update per Eq. (8) (extend ONLY if u_{i-1}(t) <= u_bar)
        if sub_idx % ma_every == 0:
            ma[0] = goal[0]
            for i in range(1, N_tr):
                lk = i - 1
                if t_cur - last_rep_time[lk] <= u_bar + 1e-9:
                    ei = last_rep_pos[lk] - L_trn - d_safe
                    if ei > goal[i]:
                        ei = goal[i]
                    if ei > ma[i]:
                        ma[i] = ei

    sc_f[0] = t1
    sc_i[0] = n + 1
    if inf_tokens != 0:
        sc_i[1] = b_bar
    else:
        sc_i[1] = min(b_bar, sc_i[1] + alpha_delta)

    if active_atk_mask != 0:
        max_b = 0.0
        for m in range(M):
            if (active_atk_mask >> m) & 1:
                rt = rep_total[m] if rep_total[m] > 0 else 1
                val = float(rep_bak[m]) / float(rt)
                if val > max_b:
                    max_b = val
        sc_f[5] = max_b
    else:
        sc_f[5] = 0.0

    code_D, code_A, mD, mA = nb_encode_obs_and_masks(
        ip, fp, atk_meta, last_rep_time, link_sum_anom, link_ever_anom, phase, log_count, sc_i, sc_f
    )
    term = 1 if sc_i[0] >= T else 0
    rew = 0.0
    if term != 0:
        total_J = 0.0
        for i in range(N_tr):
            total_J += comp_time[i]
        rew = total_J / J_max
    return code_D, code_A, mD, mA, term, rew


@njit(parallel=True, cache=True)
def nb_batch_fixed_rollout(
    seeds: np.ndarray,
    ip: np.ndarray,
    fp: np.ndarray,
    atk_meta: np.ndarray,
    det_probs: np.ndarray,
    actions_D: np.ndarray,
    actions_A: np.ndarray,
) -> np.ndarray:
    """Parallel batch rollout for baseline J^0 and scripted benchmarks."""
    n = seeds.shape[0]
    T = ip[2]
    out = np.empty(n, dtype=np.float64)
    for idx in prange(n):
        seed = seeds[idx]
        state = nb_init_state(seed, ip, fp)
        rew = 0.0
        for sl in range(T):
            _, _, _, _, _, rew = nb_step_one_slot(
                seed, actions_D[sl], actions_A[sl],
                ip, fp, atk_meta, det_probs,
                *state
            )
        out[idx] = rew
    return out


class FastCBTCEnv:
    """High-speed stateful CBTC environment backed by Numba @njit kernels."""

    def __init__(self, cfg: Optional[ScenarioConfig] = None) -> None:
        self.cfg = cfg if cfg is not None else ScenarioConfig()
        self.ip, self.fp, self.atk_meta, self.det_probs = pack_params(self.cfg)
        self.A_D = self.cfg.num_defender_actions
        self.A_A = self.cfg.num_attacker_actions
        self._state = None
        self._seed = np.int64(0)

    def reset(self, episode_seed: int) -> Tuple[int, int, int, int]:
        self._seed = np.int64(episode_seed)
        self._state = nb_init_state(self._seed, self.ip, self.fp)
        return nb_encode_obs_and_masks(
            self.ip, self.fp, self.atk_meta,
            self._state[7], self._state[13], self._state[14], self._state[15], self._state[18],
            self._state[23], self._state[24],
        )

    def step(self, a_D: int, a_A: int) -> Tuple[int, int, int, int, bool, float]:
        code_D, code_A, mD, mA, term, rew = nb_step_one_slot(
            self._seed, np.int64(a_D), np.int64(a_A),
            self.ip, self.fp, self.atk_meta, self.det_probs,
            *self._state
        )
        return code_D, code_A, mD, mA, bool(term), float(rew)

    def get_metrics(self) -> Dict[str, float]:
        comp_time = self._state[5]
        done = self._state[11]
        braked = self._state[12]
        sc_i = self._state[23]
        total_J = float(comp_time.sum())
        return {
            "total_J": total_J,
            "comp_times": comp_time.copy(),
            "braked_follower": float(int(braked[1:].sum() > 0)),
            "false_switches": float(sc_i[15]),
            "cooldown_rejections": float(sc_i[16]),
            "cooldown_hits": float(sc_i[17]),
            "completed_frac": float(done.mean()),
        }
