"""Paper-aligned event-driven 1D CBTC 3-train cascade simulator (CBTC_FSP_CN.md Table III & Eq. 1–11)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from .config import (
    ANOM_NORMAL,
    ANOM_STALE,
    ANOM_SUMMARY,
    ATK_DECOY,
    ATK_DELAY,
    ATK_IDLE,
    ATK_JAM,
    ATK_REPLAY,
    ATTACK_MODE_NAMES,
    PHASE_BACKUP,
    PHASE_COOLDOWN,
    PHASE_PRIMARY,
    PHASE_SWITCHING,
    RES_ALERT,
    RES_INVALID,
    RES_NONE,
    RES_NORMAL,
    ScenarioConfig,
    decode_attacker_action,
    decode_defender_action,
)
from .rng import (
    MECH_DETECTOR_ALERT,
    MECH_JOB_FAIL,
    MECH_OUTAGE_DUR,
    MECH_OUTAGE_OCCUR,
    MECH_OUTAGE_START,
    MECH_SUMMARY_ANOM,
    KeyedRandomField,
)


@dataclass
class VerificationJob:
    link: int
    window: str  # "S" or "L"
    start_time: float
    compute_end: float
    return_time: float
    launch_slot: int
    compute_done: bool = False
    returned: bool = False
    sampled_condition: str = "clean"


@dataclass
class EpisodeMetrics:
    total_J: float
    completion_times: List[float]
    braked: List[bool]
    stopped_enroute: List[bool]
    false_switches: int
    accepted_alerts: int
    cooldown_rejections: int
    cooldown_hits: int
    jobs_launched_S: int
    jobs_launched_L: int
    completed_before_H: List[bool]


@dataclass
class FullObservation:
    """Unquantized continuous observation available to conservative strong baseline B3 / B3-Rand."""
    slot: int
    time: float
    link_report_age: List[float]
    link_summary_anom: List[bool]
    link_phases: List[int]
    link_phase_end: List[float]
    train_pos: List[float]
    train_vel: List[float]
    train_ma: List[float]
    train_done: List[bool]
    downstream_remaining: List[int]
    braking_margin_s: List[float]
    tokens: int
    slot_busy: bool
    last_result: int
    last_result_link: int
    link_anomaly_flags: List[int]


@dataclass
class SimStepObs:
    slot: int
    obs_D: Tuple
    obs_A: Tuple
    mask_D: List[bool]
    mask_A: List[bool]
    full_obs_D: FullObservation
    raw_beta: float


class CBTCSimulator:
    """Event-driven CBTC simulator strictly following Table III and Eq. (1)–(11) of CBTC_FSP_CN.md."""

    def __init__(self, cfg: Optional[ScenarioConfig] = None) -> None:
        self.cfg = cfg if cfg is not None else ScenarioConfig()
        self.reset(episode_seed=0)

    def reset(self, episode_seed: int = 0) -> SimStepObs:
        cfg = self.cfg
        self.rng = KeyedRandomField(episode_seed)
        self.M = cfg.num_links
        self.N_trains = cfg.num_trains
        self.t = 0.0
        self.slot = 0

        # Train kinematics: train 0 is leader, train M is tail (start from rest at r_i = 0 per Eq. 9)
        hws = cfg.effective_headways()
        self.pos = [0.0] * self.N_trains
        for i in range(self.N_trains - 2, -1, -1):
            self.pos[i] = self.pos[i + 1] + hws[i]
        self.vel = [0.0] * self.N_trains
        self.goal = [p + cfg.run_distance for p in self.pos]
        self.ma = [self.goal[0]] + [self.pos[i - 1] - cfg.L_trn - cfg.d_safe for i in range(1, self.N_trains)]
        self.arrived_time: List[Optional[float]] = [None] * self.N_trains
        self.completion_time: List[float] = [cfg.H] * self.N_trains
        self.done: List[bool] = [False] * self.N_trains
        self.braked_enroute: List[bool] = [False] * self.N_trains
        self.stopped_enroute: List[bool] = [False] * self.N_trains
        self.reached_cruise: List[bool] = [False] * self.N_trains

        # Link communication & ZC report state
        self.last_rep_pos = [self.pos[m] for m in range(self.M)]
        self.last_rep_time = [0.0 for _ in range(self.M)]
        self.delayed_queue: List[List[Tuple[float, float, float]]] = [[] for _ in range(self.M)]
        self.link_summary_anom = [False for _ in range(self.M)]
        self.link_ever_anom_in_slot = [False for _ in range(self.M)]
        self.log_count = [0 for _ in range(self.M)]  # N_{nj} per Eq. (1)-(2)

        # Link service phases
        self.phase = [PHASE_PRIMARY for _ in range(self.M)]
        self.phase_end = [math.inf for _ in range(self.M)]
        self.rep_total_in_slot = [0 for _ in range(self.M)]
        self.rep_backup_in_slot = [0 for _ in range(self.M)]

        # Defender resources & verification jobs
        self.tokens = cfg.b_bar
        self.active_job: Optional[VerificationJob] = None
        self.pending_returns: List[VerificationJob] = []
        self.last_returned_result = RES_NONE
        self.last_returned_link = -1

        # Attacker state (Eq. 6–7)
        self.atk_budget = cfg.B_A0
        self.atk_prev_action = 0   # a_{n-1}
        self.atk_lambda = 0        # lambda_n
        self.atk_active_mode = [ATK_IDLE for _ in range(self.M)]
        self._prev_slot_atk_mode = [ATK_IDLE for _ in range(self.M)]
        self._prev_slot_outage = [False for _ in range(self.M)]

        # Exogenous Gilbert-Elliott benign outages on Link M-1 (keyed CRN)
        self.outage_intervals: List[List[Tuple[float, float]]] = [[] for _ in range(self.M)]
        outage_link = self.M - 1
        p_out = cfg.effective_outage_prob()
        if p_out > 0.0:
            for s in range(cfg.T):
                if self.rng.bernoulli(MECH_OUTAGE_OCCUR, outage_link, s, p_out):
                    t_start = s * cfg.delta + self.rng.uniform(MECH_OUTAGE_START, outage_link, s) * (cfg.delta * 0.60)
                    dur = self.rng.exponential(MECH_OUTAGE_DUR, outage_link, s, cfg.outage_mean_duration)
                    dur = max(1.5, min(dur, cfg.delta - 1.0))
                    t_end = min((s + 1) * cfg.delta, t_start + dur)
                    self.outage_intervals[outage_link].append((t_start, t_end))

        # Operational counters
        self.false_switches = 0
        self.accepted_alerts = 0
        self.cooldown_rejections = 0
        self.cooldown_hits = 0
        self.jobs_launched_S = 0
        self.jobs_launched_L = 0

        return self._build_step_obs(raw_beta=0.0)

    def _is_in_outage(self, link: int, t: float) -> bool:
        for s, e in self.outage_intervals[link]:
            if s <= t < e:
                return True
        return False

    def _slot_has_outage(self, link: int, t0: float, t1: float) -> bool:
        for s, e in self.outage_intervals[link]:
            if s < t1 and e > t0:
                return True
        return False

    def _attacker_cost(self, prev_a: int, cur_a: int) -> float:
        cfg = self.cfg
        if cur_a == 0:
            return 0.0
        link, mode = decode_attacker_action(cur_a, self.M)
        cost = cfg.kappa[ATK_JAM] * 1.5 if link == -2 else cfg.kappa[mode]
        if prev_a != 0 and cur_a != prev_a:
            cost += cfg.switch_surcharge
        return cost

    def feasible_defender_mask(self) -> List[bool]:
        """Feasible actions per Eq. (2)–(3) including first-slot log admission N_{nj} >= K_m."""
        cfg = self.cfg
        mask = [False] * cfg.num_defender_actions
        mask[0] = True
        if cfg.enforce_first_slot_log_admission and (self.slot == 0 or self.slot >= cfg.attack_slots):
            # N1 / Eq. 2: slot 0 has N_{0j} < K_S; slot >= attack_slots is post-attack settlement
            return mask
        if self.active_job is not None and not self.active_job.compute_done:
            return mask  # C_slot = 1 occupied
        # Also respect per-link mutual exclusion ell_{nj}^{ret} (Eq. 2)
        busy_links = {j.link for j in self.pending_returns if not j.returned}
        for m in range(self.M):
            if m in busy_links:
                continue
            if (not cfg.enforce_first_slot_log_admission or self.log_count[m] >= cfg.detector.K_S):
                if cfg.mechanisms.infinite_tokens or self.tokens >= cfg.c_S:
                    mask[1 + 2 * m] = True
            if (not cfg.enforce_first_slot_log_admission or self.log_count[m] >= cfg.detector.K_L):
                if cfg.mechanisms.infinite_tokens or self.tokens >= cfg.c_L:
                    mask[2 + 2 * m] = True
        return mask

    def feasible_attacker_mask(self) -> List[bool]:
        """Feasible actions per Eq. (6)–(7): free idle always allowed; if lambda_n > 0 only {0, a_{n-1}}."""
        cfg = self.cfg
        n_act = cfg.num_attacker_actions
        mask = [False] * n_act
        mask[0] = True
        if self.slot >= cfg.attack_slots:
            return mask

        for a in range(1, n_act):
            if self.atk_lambda > 0 and a != self.atk_prev_action:
                continue
            cost = self._attacker_cost(self.atk_prev_action, a)
            if cost <= self.atk_budget + 1e-9:
                mask[a] = True
        return mask

    def _quantize_anomaly(self, link: int) -> int:
        cfg = self.cfg
        age = self.t - self.last_rep_time[link]
        anom_sum = self.link_summary_anom[link] or self.link_ever_anom_in_slot[link]
        if cfg.anom_levels == 2:
            return 1 if (age > cfg.u_bar + 1e-9 or anom_sum) else 0
        elif cfg.anom_levels == 3:
            if age > cfg.u_bar + 1e-9:
                return ANOM_STALE
            elif anom_sum:
                return ANOM_SUMMARY
            return ANOM_NORMAL
        else:
            if age > 3.0 * cfg.u_bar:
                return 4
            elif age > cfg.u_bar + 1e-9:
                return 3
            elif anom_sum and age > 0.75:
                return 2
            elif anom_sum:
                return 1
            return 0

    def _quantize_beta(self, raw_beta: float) -> int:
        cfg = self.cfg
        if not cfg.mechanisms.attacker_observes_beta:
            return 0
        if cfg.mechanisms.unquantized_beta:
            return int(round(raw_beta * 100.0))
        if cfg.beta_bins == 2:
            return 0 if raw_beta <= 1e-9 else 1
        elif cfg.beta_bins == 3:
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

    def _job_status_code(self) -> int:
        if self.active_job is None or self.active_job.compute_done:
            return 0
        return 1 if self.active_job.window == "S" else 2

    def _build_step_obs(self, raw_beta: float) -> SimStepObs:
        anom_flags = tuple(self._quantize_anomaly(m) for m in range(self.M))
        phases = tuple(self.phase)
        job_stat = self._job_status_code()
        obs_D = (anom_flags, phases, job_stat, self.last_returned_result)
        obs_A = (self._quantize_beta(raw_beta),)
        mask_D = self.feasible_defender_mask()
        mask_A = self.feasible_attacker_mask()

        ages = [self.t - self.last_rep_time[m] for m in range(self.M)]
        downstream = []
        margins = []
        for m in range(self.M):
            rem = sum(1 for i in range(m + 1, self.N_trains) if not self.done[i])
            downstream.append(rem)
            tr = m + 1
            v = self.vel[tr]
            d_brake = (v * v) / (2.0 * self.cfg.b_max)
            gap = self.ma[tr] - self.pos[tr] - d_brake
            margin_s = gap / max(v, 1.0) if v > 0.5 else 99.0
            margins.append(margin_s)

        full_obs = FullObservation(
            slot=self.slot,
            time=self.t,
            link_report_age=ages,
            link_summary_anom=list(self.link_summary_anom),
            link_phases=list(self.phase),
            link_phase_end=list(self.phase_end),
            train_pos=list(self.pos),
            train_vel=list(self.vel),
            train_ma=list(self.ma),
            train_done=list(self.done),
            downstream_remaining=downstream,
            braking_margin_s=margins,
            tokens=self.tokens,
            slot_busy=(self.active_job is not None and not self.active_job.compute_done),
            last_result=self.last_returned_result,
            last_result_link=self.last_returned_link,
            link_anomaly_flags=list(anom_flags),
        )
        return SimStepObs(
            slot=self.slot,
            obs_D=obs_D,
            obs_A=obs_A,
            mask_D=mask_D,
            mask_A=mask_A,
            full_obs_D=full_obs,
            raw_beta=raw_beta,
        )

    def _update_ma(self, t_now: float) -> None:
        """MA update strictly per Eq. (8): extend ONLY if u_{i-1}(t) <= u_bar."""
        cfg = self.cfg
        self.ma[0] = self.goal[0]
        for i in range(1, self.N_trains):
            link = i - 1
            if t_now - self.last_rep_time[link] <= cfg.u_bar + 1e-9:
                e_i = min(self.goal[i], self.last_rep_pos[link] - cfg.L_trn - cfg.d_safe)
                if e_i > self.ma[i]:
                    self.ma[i] = e_i

    def _process_phase_transitions(self, t_now: float) -> None:
        cfg = self.cfg
        for m in range(self.M):
            while self.phase[m] != PHASE_PRIMARY and self.phase_end[m] <= t_now + 1e-9:
                if self.phase[m] == PHASE_SWITCHING:
                    self.phase[m] = PHASE_BACKUP
                    self.phase_end[m] = t_now + cfg.T_bak
                    self.link_summary_anom[m] = False
                    self.delayed_queue[m].clear()
                elif self.phase[m] == PHASE_BACKUP:
                    t_cool = cfg.effective_T_cool()
                    if t_cool > 0.0:
                        self.phase[m] = PHASE_COOLDOWN
                        self.phase_end[m] = t_now + t_cool
                    else:
                        self.phase[m] = PHASE_PRIMARY
                        self.phase_end[m] = math.inf
                elif self.phase[m] == PHASE_COOLDOWN:
                    self.phase[m] = PHASE_PRIMARY
                    self.phase_end[m] = math.inf

    def _process_job_compute(self, t_now: float) -> None:
        """Table III Step 2: finish computing jobs & release compute slot."""
        if self.active_job is not None and not self.active_job.compute_done:
            if self.active_job.compute_end <= t_now + 1e-9:
                self.active_job.compute_done = True
                self.pending_returns.append(self.active_job)
                self.active_job = None

    def _process_job_return(self, t_now: float) -> None:
        """Table III Step 4: result return after Step 3 reports; alert acceptance by rho_j^pre(t)."""
        cfg = self.cfg
        still_pending = []
        for job in self.pending_returns:
            if not job.returned and job.return_time <= t_now + 1e-9:
                job.returned = True
                seq = job.launch_slot * 10 + (0 if job.window == "S" else 1)
                if self.rng.bernoulli(MECH_JOB_FAIL, job.link, seq, cfg.p_fail):
                    res = RES_INVALID
                else:
                    p_alert = cfg.detector.alert_prob(job.window, job.sampled_condition)
                    is_alert = self.rng.bernoulli(MECH_DETECTOR_ALERT, job.link, seq, p_alert)
                    res = RES_ALERT if is_alert else RES_NORMAL

                self.last_returned_result = res
                self.last_returned_link = job.link

                if res == RES_ALERT:
                    m = job.link
                    if self.phase[m] == PHASE_PRIMARY:
                        self.accepted_alerts += 1
                        if job.sampled_condition in ("clean", "decoy", "outage"):
                            self.false_switches += 1
                        self.phase[m] = PHASE_SWITCHING
                        self.phase_end[m] = t_now + cfg.T_sw
                    elif self.phase[m] == PHASE_COOLDOWN:
                        self.cooldown_rejections += 1
            else:
                still_pending.append(job)
        self.pending_returns = still_pending

    def _process_reports(self, t_now: float, rep_idx: int) -> None:
        """Table III Step 3: scheduled reports & fusion (with Eq. Section III-E backup ratio tracking)."""
        cfg = self.cfg
        for m in range(self.M):
            self.rep_total_in_slot[m] += 1
            self.log_count[m] += 1

            # Deliver in-flight delayed reports arriving <= t_now
            if self.delayed_queue[m]:
                remaining = []
                for arr_t, r_pos, gen_t in self.delayed_queue[m]:
                    if arr_t <= t_now + 1e-9:
                        if gen_t > self.last_rep_time[m]:
                            self.last_rep_pos[m] = max(self.last_rep_pos[m], r_pos)
                            self.last_rep_time[m] = gen_t
                    else:
                        remaining.append((arr_t, r_pos, gen_t))
                self.delayed_queue[m] = remaining

            if self.phase[m] == PHASE_BACKUP:
                self.rep_backup_in_slot[m] += 1
                self.last_rep_pos[m] = self.pos[m]
                self.last_rep_time[m] = t_now
                self.link_summary_anom[m] = False
                continue

            if self.phase[m] == PHASE_SWITCHING:
                # Handover gap during switching: no report forwarded (Section III-C)
                continue

            mode = self.atk_active_mode[m]
            in_outage = self._is_in_outage(m, t_now)

            if mode == ATK_JAM or in_outage:
                continue
            elif mode == ATK_DELAY:
                # Delay attack delays 88% of packets beyond u_bar (moderate MA lag, strictly weaker than Jamming)
                if self.rng.bernoulli(MECH_SUMMARY_ANOM, m, rep_idx * 2 + 1, 0.88):
                    self.delayed_queue[m].append((t_now + cfg.delay_added_latency, self.pos[m], t_now))
                else:
                    self.last_rep_pos[m] = self.pos[m]
                    self.last_rep_time[m] = t_now
                if self.rng.bernoulli(MECH_SUMMARY_ANOM, m, rep_idx * 2, cfg.delay_summary_prob):
                    self.link_summary_anom[m] = True
                    self.link_ever_anom_in_slot[m] = True
            elif mode == ATK_REPLAY:
                # Section III-C/D: ZC deduplicates replayed IDs; legitimate report still arrives,
                # replay perturbs monitoring summary statistics & lets attacker observe beta_n
                self.last_rep_pos[m] = self.pos[m]
                self.last_rep_time[m] = t_now
                if self.rng.bernoulli(MECH_SUMMARY_ANOM, m, rep_idx, cfg.replay_summary_prob):
                    self.link_summary_anom[m] = True
                    self.link_ever_anom_in_slot[m] = True
            elif mode == ATK_DECOY:
                # Decoy alters monitoring features without dropping authentic reports
                self.last_rep_pos[m] = self.pos[m]
                self.last_rep_time[m] = t_now
                if self.rng.bernoulli(MECH_SUMMARY_ANOM, m, rep_idx, cfg.decoy_summary_prob):
                    self.link_summary_anom[m] = True
                    self.link_ever_anom_in_slot[m] = True
            else:
                self.last_rep_pos[m] = self.pos[m]
                self.last_rep_time[m] = t_now
                if self.rng.bernoulli(MECH_SUMMARY_ANOM, m, rep_idx, cfg.clean_summary_fp):
                    self.link_summary_anom[m] = True
                    self.link_ever_anom_in_slot[m] = True
                else:
                    self.link_summary_anom[m] = False

    def _advance_kinematics(self, dt: float, t_end: float) -> None:
        cfg = self.cfg
        a_max = cfg.a_max
        b_max = cfg.b_max
        v_max = cfg.v_max

        for i in range(self.N_trains):
            if self.done[i]:
                continue
            if self.arrived_time[i] is not None:
                if t_end >= self.arrived_time[i] + cfg.d_dwell - 1e-9:
                    self.done[i] = True
                    self.completion_time[i] = self.arrived_time[i] + cfg.d_dwell
                continue

            p = self.pos[i]
            v = self.vel[i]
            dist_to_ma = self.ma[i] - p
            dist_to_goal = self.goal[i] - p

            if v >= v_max - 0.1:
                self.reached_cruise[i] = True

            rem_after_half = 2.0 * dist_to_ma - v * dt
            if rem_after_half <= 0.0:
                v_safe = 0.0
            else:
                bdt = b_max * dt
                v_safe = 0.5 * (-bdt + math.sqrt(bdt * bdt + 4.0 * b_max * rem_after_half))

            v_target = min(v_max, v_safe)
            if v_target > v:
                v_new = min(v_target, v + a_max * dt)
            elif v_target < v:
                v_new = max(0.0, max(v_target, v - b_max * dt))
                if self.ma[i] < self.goal[i] - 0.5 and v > 1.0:
                    self.braked_enroute[i] = True
            else:
                v_new = v

            p_new = p + 0.5 * (v + v_new) * dt
            if p_new >= self.goal[i] - 0.1 and v_new <= a_max * dt + 0.1:
                self.pos[i] = self.goal[i]
                self.vel[i] = 0.0
                self.arrived_time[i] = t_end
            else:
                if p_new > self.ma[i]:
                    p_new = self.ma[i]
                    v_new = 0.0
                self.pos[i] = p_new
                self.vel[i] = v_new
                if v_new < 0.05 and self.reached_cruise[i] and dist_to_goal > 2.0:
                    self.stopped_enroute[i] = True

    def _resolve_job_condition(self, link: int, slot_n: int) -> str:
        """Causal log window frozen at t_n (Eq. 1): reflects traffic from slot n-1."""
        if slot_n == 0:
            return "clean"
        if self._prev_slot_atk_mode[link] != ATK_IDLE:
            return ATTACK_MODE_NAMES[self._prev_slot_atk_mode[link]]
        if self._prev_slot_outage[link]:
            return "outage"
        return "clean"

    def step(self, a_D: int, a_A: int) -> Tuple[SimStepObs, bool, float, Optional[EpisodeMetrics]]:
        cfg = self.cfg
        n = self.slot
        t0 = n * cfg.delta
        t1 = (n + 1) * cfg.delta

        self.rep_total_in_slot = [0 for _ in range(self.M)]
        self.rep_backup_in_slot = [0 for _ in range(self.M)]
        self.last_returned_result = RES_NONE
        self.last_returned_link = -1
        self.link_ever_anom_in_slot = [False for _ in range(self.M)]

        # 1. Apply attacker action per Eq. (6)–(7)
        self.atk_active_mode = [ATK_IDLE for _ in range(self.M)]
        active_atk_links: List[int] = []
        prev_a = self.atk_prev_action

        if a_A != 0 and n < cfg.attack_slots:
            cost = self._attacker_cost(prev_a, a_A)
            if (self.atk_lambda == 0 or a_A == prev_a) and cost <= self.atk_budget + 1e-9:
                self.atk_budget = max(0.0, self.atk_budget - cost)
                link, mode = decode_attacker_action(a_A, self.M)
                if link == -2:
                    for m in range(self.M):
                        self.atk_active_mode[m] = mode
                        active_atk_links.append(m)
                else:
                    self.atk_active_mode[link] = mode
                    active_atk_links.append(link)
                # Eq. (7) lambda_{n+1} update
                if self.atk_lambda > 0:
                    self.atk_lambda -= 1
                elif a_A != prev_a:
                    self.atk_lambda = max(0, cfg.effective_duration(mode) - 1)
                else:
                    self.atk_lambda = 0
                self.atk_prev_action = a_A
            else:
                self.atk_lambda = 0
                self.atk_prev_action = 0
        else:
            # Free idle unlocks switching constraint (Eq. 7: a_n = 0 => lambda_{n+1} = 0)
            self.atk_lambda = 0
            self.atk_prev_action = 0

        for m in range(self.M):
            if self.atk_active_mode[m] in (ATK_JAM, ATK_DELAY) and self.phase[m] == PHASE_COOLDOWN:
                self.cooldown_hits += 1

        # 2. Apply defender action at t0 (Eq. 1–4)
        if a_D != 0:
            mask_D = self.feasible_defender_mask()
            if mask_D[a_D]:
                link, win = decode_defender_action(a_D, self.M)
                cost = cfg.c_S if win == "S" else cfg.c_L
                f_dur = cfg.f_S if win == "S" else cfg.f_L
                if not cfg.mechanisms.infinite_tokens:
                    self.tokens -= cost
                cond = self._resolve_job_condition(link, n)
                self.active_job = VerificationJob(
                    link=link,
                    window=win,
                    start_time=t0,
                    compute_end=t0 + f_dur,
                    return_time=t0 + f_dur + cfg.tau_ret,
                    launch_slot=n,
                    sampled_condition=cond,
                )
                if win == "S":
                    self.jobs_launched_S += 1
                else:
                    self.jobs_launched_L += 1

        # Save current slot conditions for next slot's causal window
        self._prev_slot_atk_mode = list(self.atk_active_mode)
        self._prev_slot_outage = [self._slot_has_outage(m, t0, t1) for m in range(self.M)]

        # 3. Sub-step event integration strictly per Table III
        dt = cfg.sim_dt
        n_sub = int(round((t1 - t0) / dt))
        rep_every = int(round(cfg.report_period / dt))
        ma_every = int(round(cfg.ma_update_period / dt))
        base_sub = int(round(t0 / dt))

        for k in range(1, n_sub + 1):
            t_cur = t0 + k * dt
            sub_idx = base_sub + k

            # Table III Step 1: Train movement & task completion
            self._advance_kinematics(dt, t_cur)
            # Table III Step 2: Service phase transitions & job compute completion
            self._process_phase_transitions(t_cur)
            self._process_job_compute(t_cur)
            # Table III Step 3: Train-to-ZC reports & deduplication/fusion
            if sub_idx % rep_every == 0:
                self._process_reports(t_cur, sub_idx // rep_every)
            # Table III Step 4: Job result return & unified alert acceptance
            self._process_job_return(t_cur)
            # Table III Step 5: MA update (Eq. 8)
            if sub_idx % ma_every == 0:
                self._update_ma(t_cur)

        self.t = t1
        self.slot = n + 1

        # Token replenishment per Eq. (4)
        if cfg.mechanisms.infinite_tokens:
            self.tokens = cfg.b_bar
        else:
            self.tokens = min(cfg.b_bar, self.tokens + cfg.alpha_delta)

        # Backup bypass fraction beta_{n+1} per Section III-E
        if active_atk_links:
            raw_beta = max(
                self.rep_backup_in_slot[m] / max(1, self.rep_total_in_slot[m])
                for m in active_atk_links
            )
        else:
            raw_beta = 0.0

        terminated = (self.slot >= cfg.T)
        if terminated:
            total_J = sum(self.completion_time)
            reward_norm = total_J / cfg.J_max
            metrics = EpisodeMetrics(
                total_J=total_J,
                completion_times=list(self.completion_time),
                braked=list(self.braked_enroute),
                stopped_enroute=list(self.stopped_enroute),
                false_switches=self.false_switches,
                accepted_alerts=self.accepted_alerts,
                cooldown_rejections=self.cooldown_rejections,
                cooldown_hits=self.cooldown_hits,
                jobs_launched_S=self.jobs_launched_S,
                jobs_launched_L=self.jobs_launched_L,
                completed_before_H=list(self.done),
            )
            return self._build_step_obs(raw_beta), True, reward_norm, metrics

        return self._build_step_obs(raw_beta), False, 0.0, None

    def run_episode(
        self,
        policy_D: Callable[[Tuple, List[bool], FullObservation, int], int],
        policy_A: Callable[[Tuple, List[bool], int], int],
        episode_seed: int,
    ) -> Tuple[float, EpisodeMetrics]:
        obs = self.reset(episode_seed)
        hist_D: Tuple = (obs.obs_D,)
        hist_A: Tuple = (obs.obs_A,)
        terminated = False
        reward_norm = 0.0
        metrics: Optional[EpisodeMetrics] = None
        while not terminated:
            a_D = policy_D(hist_D, obs.mask_D, obs.full_obs_D, obs.slot)
            a_A = policy_A(hist_A, obs.mask_A, obs.slot)
            obs, terminated, reward_norm, metrics = self.step(a_D, a_A)
            if not terminated:
                hist_D = hist_D + (a_D, obs.obs_D)
                hist_A = hist_A + (a_A, obs.obs_A)
        assert metrics is not None
        return reward_norm, metrics
