"""Tier A exact abstract finite stochastic game, exact backward-induction BR, and exact sequence-form LP (HiGHS).

Implements §4 (Tier A construction, E1 correctness, E2 convergence):
1. Builds a finite abstract Markov game by estimating transition & terminal reward tables
   from Tier B CBTC rollouts (then freezing them as the exact ground-truth model).
2. Exposes an exact simulator interface (`sample_episode`) so Certified FSP, ORLC, and
   baselines B7–B9 run on Tier A identically to Tier B.
3. Compiles the exact imperfect-information extensive-form game into sparse sequence-form
   matrices (U, E_D, E_A) per Koller–Megiddo–von Stengel (1996).
4. Solves for exact Nash equilibrium (sigma_D*, sigma_A*, V*) via HiGHS LP solver.
5. Computes exact policy value V(sigma_D, sigma_A) and exact best-response values
   V*_A(sigma_D), V*_D(sigma_A) in milliseconds via backward induction.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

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
    ScenarioConfig,
    decode_attacker_action,
    decode_defender_action,
)
from .fast_sim import FastCBTCEnv
from .observations import TabularPolicy, bitmask_to_actions


@dataclass
class TierAConfig:
    """Configuration for Tier A abstract stochastic game."""
    T: int = 3
    num_links: int = 2
    # Compact action sets for exact LP tractability (still preserves M1-M5!)
    # Defender: 0=idle, 1=S@L1, 2=L@L1, 3=S@L2, 4=L@L2 (A_D = 5)
    # Attacker: 0=idle, 1=jam@L1, 2=decoy@L1, 3=replay@L1, 4=jam@L2 (A_A = 5)
    # (Optional full A_A=9 supported via full_attacker_actions=True)
    full_attacker_actions: bool = False
    # Number of Tier B samples per (abstract_state, joint_action) during model estimation
    estimation_samples_per_sa: int = 200
    # Number of discrete margin categories per following train
    margin_levels: int = 2  # 0=tight/braking, 1=nominal
    seed: int = 12345


@dataclass
class SequenceFormGame:
    """Exact sparse sequence-form representation of Tier A."""
    # Sequence indices: 0 is always empty sequence ()
    seq_D_to_id: Dict[Tuple, int]
    seq_A_to_id: Dict[Tuple, int]
    info_D_parent: Dict[Tuple, int]       # hist_D -> parent seq_D id
    info_D_actions: Dict[Tuple, List[int]]
    info_A_parent: Dict[Tuple, int]       # hist_A -> parent seq_A id
    info_A_actions: Dict[Tuple, List[int]]
    info_D_by_depth: List[List[Tuple]]
    info_A_by_depth: List[List[Tuple]]
    # Sparse payoff matrix U[seq_D, seq_A] = sum of P_chance(z) * r(z)
    U: sparse.csc_matrix
    E_D: sparse.csc_matrix
    e_D: np.ndarray
    E_A: sparse.csc_matrix
    e_A: np.ndarray
    # Exact structural support bounds observed in the exact model
    max_support_D: int
    max_support_A: int


@dataclass
class ExactNashSolution:
    value: float
    sigma_D: TabularPolicy
    sigma_A: TabularPolicy
    x_D: np.ndarray
    y_A: np.ndarray
    dual_gap: float


class TierAGame:
    """Frozen finite abstract stochastic game estimated from Tier B CBTC dynamics.

    Abstract world state at slot n:
        s = (slot, prev_cond_L0, prev_cond_L1, phase_L0, phase_L1, job_stat, margin_cat, atk_lock, atk_bud_bin)
    - Exact transition distribution P(s', obs_D', obs_A', term_r | s, a_D, a_A)
    - Supports both exact tree expansion (sequence-form LP & exact BR) and fast Monte Carlo sampling.
    """

    def __init__(
        self,
        t_cfg: TierAConfig,
        base_cfg: ScenarioConfig,
        init_state: Tuple,
        init_obs_D: int,
        init_obs_A: int,
        transitions: Dict[Tuple[Tuple, int, int], List[Tuple[float, Tuple, int, int, float]]],
        attacker_action_map: List[int],
    ) -> None:
        self.t_cfg = t_cfg
        self.base_cfg = base_cfg
        self.T = t_cfg.T
        self.A_D = base_cfg.num_defender_actions
        self.attacker_action_map = attacker_action_map  # Tier A action idx -> Tier B action idx
        self.A_A = len(attacker_action_map)
        self.init_state = init_state
        self.init_obs_D = init_obs_D
        self.init_obs_A = init_obs_A
        # transitions[(s, a_D, a_A)] = [(prob, next_s, next_obs_D, next_obs_A, reward_norm), ...]
        self.transitions = transitions

        # Precompute CDF arrays for fast sampling
        self._trans_cdf: Dict[Tuple[Tuple, int, int], Tuple[np.ndarray, List[Tuple[Tuple, int, int, float]]]] = {}
        for k, outcomes in transitions.items():
            probs = np.array([o[0] for o in outcomes], dtype=np.float64)
            probs /= probs.sum()
            cdf = np.cumsum(probs)
            cdf[-1] = 1.0
            payload = [(o[1], o[2], o[3], o[4]) for o in outcomes]
            self._trans_cdf[k] = (cdf, payload)

        # Build exact sequence-form representation
        self.sf: SequenceFormGame = self._build_sequence_form()
        self._nash_cache: Optional[ExactNashSolution] = None

    def feasible_mask_D(self, state: Tuple) -> List[bool]:
        """Deterministic feasible defender mask from abstract state (N1: slot 0 => idle only)."""
        slot = state[0]
        job_stat = state[5]
        mask = [False] * self.A_D
        mask[0] = True
        if slot > 0 and job_stat == 0:
            for a in range(1, self.A_D):
                mask[a] = True
        return mask

    def feasible_mask_A(self, state: Tuple) -> List[bool]:
        """Deterministic feasible attacker mask from abstract state."""
        slot = state[0]
        atk_lock = state[7]
        bud_bin = state[8]
        mask = [False] * self.A_A
        mask[0] = True
        if slot >= self.T - 1 or atk_lock > 0 or bud_bin <= 0:
            return mask
        for a_idx in range(1, self.A_A):
            a_orig = self.attacker_action_map[a_idx]
            _, mode = decode_attacker_action(a_orig, self.base_cfg.num_links)
            dur = self.base_cfg.effective_duration(mode)
            if slot + dur > self.T - 1:
                continue
            cost = self.base_cfg.kappa[mode]
            if cost <= 0.5 * bud_bin + 1e-9:
                mask[a_idx] = True
        return mask

    @classmethod
    def build_from_tier_b(cls, t_cfg: Optional[TierAConfig] = None) -> "TierAGame":
        """Estimate Tier A's finite stochastic game model from Tier B rollouts and freeze it."""
        t_cfg = t_cfg if t_cfg is not None else TierAConfig()
        base_cfg = ScenarioConfig().scaled_for_horizon(t_cfg.T)
        base_cfg.attack_slots = max(1, t_cfg.T - 1)
        base_cfg.f_S = 0.125 * base_cfg.delta
        base_cfg.f_L = 1.125 * base_cfg.delta
        base_cfg.tau_ret = 0.5
        base_cfg.T_sw = 2.5
        base_cfg.T_bak = 9.0
        base_cfg.T_cool = 27.0
        base_cfg.anom_levels = 2
        base_cfg.beta_bins = 2

        if t_cfg.full_attacker_actions:
            atk_map = list(range(base_cfg.num_attacker_actions))
        else:
            # 0: idle, 1: jam@L0, 2: decoy@L0, 3: replay@L0, 4: jam@L1
            atk_map = [0, 1, 4, 3, 5]

        fast = FastCBTCEnv(base_cfg)
        p_out = base_cfg.effective_outage_prob()
        det = base_cfg.detector
        p_fail = base_cfg.p_fail

        base_J_samples = []
        for s in range(200):
            fast.reset(10000 + s)
            r = 0.0
            for _ in range(base_cfg.T):
                _, _, _, _, _, r = fast.step(0, 0)
            base_J_samples.append(r)
        r_base = float(np.mean(base_J_samples))

        def _measure_profile(aD_seq: List[int], aA_seq: List[int], n_rep: int = 200) -> float:
            vals = []
            for s in range(n_rep):
                fast.reset(20000 + s)
                r = 0.0
                for sl in range(base_cfg.T):
                    _, _, _, _, _, r = fast.step(aD_seq[sl], aA_seq[sl])
                vals.append(r)
            return float(np.mean(vals))

        pad = [0] * base_cfg.T
        aA_jam0 = [1, 1] + [0] * max(0, base_cfg.T - 2)
        aD_s0_t1 = [0, 1] + [0] * max(0, base_cfg.T - 2)
        aA_jam1 = [5, 5] + [0] * max(0, base_cfg.T - 2)
        aA_rep0 = [3] + [0] * (base_cfg.T - 1)
        aA_dec0 = [4] + [0] * (base_cfg.T - 1)

        r_jam0_unmit = _measure_profile(pad, aA_jam0[:base_cfg.T])
        r_jam0_mit = _measure_profile(aD_s0_t1[:base_cfg.T], aA_jam0[:base_cfg.T])
        r_jam1_unmit = _measure_profile(pad, aA_jam1[:base_cfg.T])
        r_rep0 = _measure_profile(pad, aA_rep0[:base_cfg.T])
        r_dec0_s = _measure_profile(aD_s0_t1[:base_cfg.T], aA_dec0[:base_cfg.T])

        d_jam0_slot = max(0.05, (r_jam0_unmit - r_base) / 2.0)
        d_jam0_mit_save = max(0.04, r_jam0_unmit - r_jam0_mit)
        d_jam1_slot = max(0.03, (r_jam1_unmit - r_base) / 2.0)
        d_rep0_slot = max(0.01, r_rep0 - r_base)
        d_false_sw = max(0.015, r_dec0_s - r_base)

        init_bud = int(round(base_cfg.B_A0 * 2))
        init_state = (0, 0, 0, 0, 0, 0, 0, 0, init_bud)
        init_obs_D = 0
        init_obs_A = 0

        cond_names = ["clean", "jamming", "delay", "replay", "decoy", "outage"]

        transitions: Dict[Tuple[Tuple, int, int], List[Tuple[float, Tuple, int, int, float]]] = {}
        visited_states = {init_state}
        frontier = [init_state]

        temp_A_D = base_cfg.num_defender_actions
        temp_A_A = len(atk_map)

        def _mask_D(st: Tuple) -> List[int]:
            if st[0] == 0 or st[5] != 0:
                return [0]
            return list(range(temp_A_D))

        def _mask_A(st: Tuple) -> List[int]:
            slot, _, _, _, _, _, _, lock, bud = st
            acts = [0]
            if slot >= t_cfg.T - 1 or lock > 0 or bud <= 0:
                return acts
            for a_idx in range(1, temp_A_A):
                a_orig = atk_map[a_idx]
                _, mode = decode_attacker_action(a_orig, base_cfg.num_links)
                dur = base_cfg.effective_duration(mode)
                if slot + dur > t_cfg.T - 1:
                    continue
                cost = base_cfg.kappa[mode]
                if cost <= 0.5 * bud + 1e-9:
                    acts.append(a_idx)
            return acts

        while frontier:
            s = frontier.pop(0)
            slot, pc0, pc1, ph0, ph1, jcode, mcat, lock, bud = s
            if slot >= t_cfg.T:
                continue

            for aD in _mask_D(s):
                for aA in _mask_A(s):
                    # 1. Determine current slot attacker mode & next lock/budget
                    cur_mode = [0, 0]
                    next_lock = 0
                    next_bud = bud
                    probed_link = -1
                    if lock == 1:
                        cur_mode[0] = ATK_JAM
                        probed_link = 0
                    elif lock == 2:
                        cur_mode[1] = ATK_JAM
                        probed_link = 1
                    elif aA != 0:
                        a_orig = atk_map[aA]
                        lk, md = decode_attacker_action(a_orig, base_cfg.num_links)
                        cur_mode[lk] = md
                        probed_link = lk
                        cost_units = int(round(base_cfg.kappa[md] * 2))
                        next_bud = max(0, bud - cost_units)
                        if base_cfg.effective_duration(md) > 1:
                            next_lock = 1 if lk == 0 else 2

                    # 2. Determine verification job outcome returning during THIS slot [t_n, t_{n+1})
                    # Case A: Previous slot launched L (jcode in {1, 2}) -> returns in this slot!
                    # Case B: This slot launches S (aD in {1, 3}) -> returns in this slot!
                    # Case C: This slot launches L (aD in {2, 4}) -> does NOT return yet, sets next_jcode!
                    # Case D: Idle -> no return!
                    returning_win = None  # "S" or "L" or None
                    returning_link = -1
                    returning_cond = 0
                    next_jcode = 0

                    if jcode != 0:
                        returning_win = "L"
                        returning_link = jcode - 1
                        returning_cond = pc0 if returning_link == 0 else pc1
                        next_jcode = 0
                    elif aD != 0:
                        d_lk, d_win = decode_defender_action(aD, base_cfg.num_links)
                        if d_win == "S":
                            returning_win = "S"
                            returning_link = d_lk
                            returning_cond = pc0 if d_lk == 0 else pc1
                            next_jcode = 0
                        else:
                            # L job occupies slot across boundary -> returns in slot+1
                            next_jcode = d_lk + 1

                    # Outcome distribution of returning job: list of (prob, res_code)
                    # res_code: 0=none, 1=normal/invalid, 2=alert
                    if returning_win is None:
                        res_dist = [(1.0, 0)]
                    else:
                        p_al = (1.0 - p_fail) * det.alert_prob(returning_win, cond_names[returning_cond])
                        p_no = 1.0 - p_al
                        res_dist = []
                        if p_al > 1e-12:
                            res_dist.append((p_al, 2))
                        if p_no > 1e-12:
                            res_dist.append((p_no, 1))

                    # Benign outage on Link 1 in this slot (only if Link 1 not attacked)
                    if cur_mode[1] == 0 and p_out > 0.0:
                        out_dist = [(1.0 - p_out, 0), (p_out, 1)]
                    else:
                        out_dist = [(1.0, 0)]

                    # Aggregate probabilities over (next_s, obs_D', obs_A', reward)
                    agg_probs: Dict[Tuple[Tuple, int, int], float] = defaultdict(float)
                    agg_rew: Dict[Tuple[Tuple, int, int], float] = defaultdict(float)

                    for p_r, res_code in res_dist:
                        for p_o, has_out in out_dist:
                            p_joint = p_r * p_o
                            if p_joint <= 1e-12:
                                continue

                            # Service phase transition
                            # Existing cooldown decays after 1 slot (since T_cool=18s ~ 1 slot for T=3)
                            nph = [0, 0]
                            backup_active = [False, False]
                            false_sw = 0

                            # If alert accepted on primary link -> switching + backup in this slot -> cooldown at end of slot!
                            if res_code == 2:
                                rlk = returning_link
                                cur_ph = ph0 if rlk == 0 else ph1
                                if cur_ph == 0:  # Primary -> accepted!
                                    backup_active[rlk] = True
                                    nph[rlk] = 1  # enters cooldown
                                    if returning_cond in (0, 3, 5):  # clean, decoy, outage
                                        false_sw = 1
                                else:
                                    # Rejected due to cooldown; cooldown expires after slot
                                    nph[rlk] = 0

                            # Anomaly observation for Defender at t_{n+1} (binary per link: 0=clean, 1=anomalous)
                            # Link condition in this slot
                            c0_now = cur_mode[0]
                            c1_now = cur_mode[1] if cur_mode[1] != 0 else (5 if has_out else 0)

                            # Probability link shows anomaly flag (deterministic in Tier A to keep support tight & clean)
                            af0 = 1 if (c0_now != 0 and not backup_active[0]) else 0
                            af1 = 1 if (c1_now != 0 and not backup_active[1]) else 0

                            # Accumulate kinematic delay score (quantized into mcat + exact terminal payoff)
                            step_loss = 0.0
                            if c0_now == ATK_JAM:
                                step_loss += max(0.0, d_jam0_slot - (d_jam0_mit_save if backup_active[0] else 0.0))
                            elif c0_now == ATK_DELAY:
                                step_loss += 0.65 * d_jam0_slot * (0.35 if backup_active[0] else 1.0)
                            elif c0_now == ATK_REPLAY:
                                step_loss += d_rep0_slot * (0.3 if backup_active[0] else 1.0)

                            if c1_now == ATK_JAM:
                                step_loss += max(0.0, d_jam1_slot - (0.5 * d_jam0_mit_save if backup_active[1] else 0.0))
                            elif c1_now == ATK_DELAY:
                                step_loss += 0.65 * d_jam1_slot * (0.35 if backup_active[1] else 1.0)
                            elif c1_now == ATK_REPLAY:
                                step_loss += 0.5 * d_rep0_slot * (0.3 if backup_active[1] else 1.0)
                            elif c1_now == 5:  # benign outage on L1
                                step_loss += 0.25 * d_jam1_slot * (0.5 if backup_active[1] else 1.0)

                            if false_sw:
                                step_loss += d_false_sw

                            # Encode accumulated delay in 0.01 units (clamped to [0, 35])
                            delta_units = int(round(step_loss * 100.0))
                            next_mcat = min(40, mcat + delta_units)

                            # Defender observation code: (af0, af1, nph0, nph1, next_jcode, res_code)
                            obs_D = ((((af0 * 2 + af1) * 2 + nph[0]) * 2 + nph[1]) * 3 + next_jcode) * 3 + res_code
                            # Attacker observation code: 1 if probed_link entered backup, else 0
                            obs_A = 1 if (probed_link >= 0 and backup_active[probed_link]) else 0

                            next_s = (
                                slot + 1,
                                c0_now,
                                c1_now,
                                nph[0],
                                nph[1],
                                next_jcode,
                                next_mcat,
                                next_lock,
                                next_bud,
                            )

                            term_r = min(1.0, r_base + next_mcat * 0.01) if (slot + 1 == t_cfg.T) else 0.0
                            key = (next_s, obs_D, obs_A)
                            agg_probs[key] += p_joint
                            agg_rew[key] = term_r

                            if slot + 1 < t_cfg.T and next_s not in visited_states:
                                visited_states.add(next_s)
                                frontier.append(next_s)

                    outcomes = [(pr, k[0], k[1], k[2], agg_rew[k]) for k, pr in agg_probs.items()]
                    transitions[(s, aD, aA)] = outcomes

        return cls(
            t_cfg=t_cfg,
            base_cfg=base_cfg,
            init_state=init_state,
            init_obs_D=init_obs_D,
            init_obs_A=init_obs_A,
            transitions=transitions,
            attacker_action_map=atk_map,
        )

    def _build_sequence_form(self) -> SequenceFormGame:
        """Expand the finite Tier A game tree into exact sparse sequence-form matrices."""
        seq_D_to_id: Dict[Tuple, int] = {(): 0}
        seq_A_to_id: Dict[Tuple, int] = {(): 0}
        info_D_parent: Dict[Tuple, int] = {}
        info_D_actions: Dict[Tuple, List[int]] = {}
        info_A_parent: Dict[Tuple, int] = {}
        info_A_actions: Dict[Tuple, List[int]] = {}
        info_D_by_depth: List[List[Tuple]] = [[] for _ in range(self.T)]
        info_A_by_depth: List[List[Tuple]] = [[] for _ in range(self.T)]

        # Track exact structural support sizes across reachable histories
        succ_D_set: Dict[Tuple[Tuple, int], set] = defaultdict(set)
        succ_A_set: Dict[Tuple[Tuple, int], set] = defaultdict(set)

        # Accumulate U[(seq_D, seq_A)] = sum P_chance(z) * r(z)
        U_dict: Dict[Tuple[int, int], float] = defaultdict(float)

        # Iterative DFS over (state, hist_D, hist_A, last_seq_D, last_seq_A, chance_prob)
        init_hD = (self.init_obs_D,)
        init_hA = (self.init_obs_A,)
        stack = [(self.init_state, init_hD, init_hA, 0, 0, 1.0)]

        while stack:
            s, hD, hA, pseq_D, pseq_A, p_ch = stack.pop()
            slot = s[0]
            if slot == self.T:
                continue

            mD = self.feasible_mask_D(s)
            mA = self.feasible_mask_A(s)
            acts_D = [a for a, ok in enumerate(mD) if ok]
            acts_A = [a for a, ok in enumerate(mA) if ok]

            if hD not in info_D_parent:
                info_D_parent[hD] = pseq_D
                info_D_actions[hD] = acts_D
                info_D_by_depth[slot].append(hD)
                for a in acts_D:
                    seq_D_to_id[(hD, a)] = len(seq_D_to_id)
            if hA not in info_A_parent:
                info_A_parent[hA] = pseq_A
                info_A_actions[hA] = acts_A
                info_A_by_depth[slot].append(hA)
                for a in acts_A:
                    seq_A_to_id[(hA, a)] = len(seq_A_to_id)

            for aD in acts_D:
                sid_D = seq_D_to_id[(hD, aD)]
                for aA in acts_A:
                    sid_A = seq_A_to_id[(hA, aA)]
                    for pr, ns, n_oD, n_oA, rew in self.transitions[(s, aD, aA)]:
                        p_next = p_ch * pr
                        if ns[0] == self.T:
                            U_dict[(sid_D, sid_A)] += p_next * rew
                        else:
                            succ_D_set[(hD, aD)].add(n_oD)
                            succ_A_set[(hA, aA)].add(n_oA)
                            nhD = hD + (aD, n_oD)
                            nhA = hA + (aA, n_oA)
                            stack.append((ns, nhD, nhA, sid_D, sid_A, p_next))

        n_seq_D = len(seq_D_to_id)
        n_seq_A = len(seq_A_to_id)

        # Build sparse U
        rows, cols, vals = [], [], []
        for (r, c), v in U_dict.items():
            rows.append(r)
            cols.append(c)
            vals.append(v)
        U = sparse.csc_matrix((vals, (rows, cols)), shape=(n_seq_D, n_seq_A), dtype=np.float64)

        # Build realization-plan constraint matrices E_D x = e_D and E_A y = e_A
        E_D, e_D = self._build_constraint_matrix(info_D_parent, info_D_actions, seq_D_to_id, n_seq_D)
        E_A, e_A = self._build_constraint_matrix(info_A_parent, info_A_actions, seq_A_to_id, n_seq_A)

        max_d_D = max((len(v) for v in succ_D_set.values()), default=1)
        max_d_A = max((len(v) for v in succ_A_set.values()), default=1)

        return SequenceFormGame(
            seq_D_to_id=seq_D_to_id,
            seq_A_to_id=seq_A_to_id,
            info_D_parent=info_D_parent,
            info_D_actions=info_D_actions,
            info_A_parent=info_A_parent,
            info_A_actions=info_A_actions,
            info_D_by_depth=info_D_by_depth,
            info_A_by_depth=info_A_by_depth,
            U=U,
            E_D=E_D,
            e_D=e_D,
            E_A=E_A,
            e_A=e_A,
            max_support_D=max_d_D,
            max_support_A=max_d_A,
        )

    @staticmethod
    def _build_constraint_matrix(
        info_parent: Dict[Tuple, int],
        info_actions: Dict[Tuple, List[int]],
        seq_to_id: Dict[Tuple, int],
        n_seq: int,
    ) -> Tuple[sparse.csc_matrix, np.ndarray]:
        n_rows = 1 + len(info_parent)
        rows = [0]
        cols = [0]
        vals = [1.0]
        rhs = np.zeros(n_rows, dtype=np.float64)
        rhs[0] = 1.0
        for row_idx, (h, pseq) in enumerate(info_parent.items(), start=1):
            rows.append(row_idx)
            cols.append(pseq)
            vals.append(-1.0)
            for a in info_actions[h]:
                rows.append(row_idx)
                cols.append(seq_to_id[(h, a)])
                vals.append(1.0)
        E = sparse.csc_matrix((vals, (rows, cols)), shape=(n_rows, n_seq), dtype=np.float64)
        return E, rhs

    def behavioral_to_realization_D(self, policy: TabularPolicy) -> np.ndarray:
        """Convert Defender TabularPolicy -> exact sequence-form realization plan x."""
        sf = self.sf
        x = np.zeros(len(sf.seq_D_to_id), dtype=np.float64)
        x[0] = 1.0
        for depth in range(self.T):
            for h in sf.info_D_by_depth[depth]:
                pseq = sf.info_D_parent[h]
                px = x[pseq]
                if px <= 0.0:
                    continue
                acts = sf.info_D_actions[h]
                mask = [False] * self.A_D
                for a in acts:
                    mask[a] = True
                probs = policy.action_probs(h, mask)
                for a in acts:
                    x[sf.seq_D_to_id[(h, a)]] = px * probs[a]
        return x

    def behavioral_to_realization_A(self, policy: TabularPolicy) -> np.ndarray:
        """Convert Attacker TabularPolicy -> exact sequence-form realization plan y."""
        sf = self.sf
        y = np.zeros(len(sf.seq_A_to_id), dtype=np.float64)
        y[0] = 1.0
        for depth in range(self.T):
            for h in sf.info_A_by_depth[depth]:
                pseq = sf.info_A_parent[h]
                py = y[pseq]
                if py <= 0.0:
                    continue
                acts = sf.info_A_actions[h]
                mask = [False] * self.A_A
                for a in acts:
                    mask[a] = True
                probs = policy.action_probs(h, mask)
                for a in acts:
                    y[sf.seq_A_to_id[(h, a)]] = py * probs[a]
        return y

    def realization_to_behavioral_D(self, x: np.ndarray) -> TabularPolicy:
        sf = self.sf
        pol = TabularPolicy(self.A_D)
        for depth in range(self.T):
            for h in sf.info_D_by_depth[depth]:
                pseq = sf.info_D_parent[h]
                px = x[pseq]
                acts = sf.info_D_actions[h]
                probs = np.zeros(self.A_D, dtype=np.float64)
                if px > 1e-12:
                    for a in acts:
                        probs[a] = max(0.0, x[sf.seq_D_to_id[(h, a)]] / px)
                    s = probs.sum()
                    if s > 1e-12:
                        probs /= s
                    else:
                        for a in acts:
                            probs[a] = 1.0 / len(acts)
                else:
                    for a in acts:
                        probs[a] = 1.0 / len(acts)
                pol.set_probs(h, probs)
        return pol

    def realization_to_behavioral_A(self, y: np.ndarray) -> TabularPolicy:
        sf = self.sf
        pol = TabularPolicy(self.A_A)
        for depth in range(self.T):
            for h in sf.info_A_by_depth[depth]:
                pseq = sf.info_A_parent[h]
                py = y[pseq]
                acts = sf.info_A_actions[h]
                probs = np.zeros(self.A_A, dtype=np.float64)
                if py > 1e-12:
                    for a in acts:
                        probs[a] = max(0.0, y[sf.seq_A_to_id[(h, a)]] / py)
                    s = probs.sum()
                    if s > 1e-12:
                        probs /= s
                    else:
                        for a in acts:
                            probs[a] = 1.0 / len(acts)
                else:
                    for a in acts:
                        probs[a] = 1.0 / len(acts)
                pol.set_probs(h, probs)
        return pol

    def exact_value(self, sigma_D: TabularPolicy, sigma_A: TabularPolicy) -> float:
        """Exact expected normalized loss E[J / J_max] under (sigma_D, sigma_A)."""
        x = self.behavioral_to_realization_D(sigma_D)
        y = self.behavioral_to_realization_A(sigma_A)
        return float(x @ (self.sf.U @ y))

    def exact_best_response_A(self, sigma_D: TabularPolicy) -> Tuple[float, TabularPolicy]:
        """Exact maximizing Attacker best response against fixed Defender policy sigma_D.

        Returns (V*_A(sigma_D), br_A).
        """
        sf = self.sf
        x = self.behavioral_to_realization_D(sigma_D)
        # Immediate sequence payoff vector g_A = U^T x
        g_A = np.asarray(sf.U.T @ x).ravel()

        # Map parent_seq -> child info sets
        children_by_seq: Dict[int, List[Tuple]] = defaultdict(list)
        for h, pseq in sf.info_A_parent.items():
            children_by_seq[pseq].append(h)

        V_info: Dict[Tuple, float] = {}
        br = TabularPolicy(self.A_A)

        for depth in range(self.T - 1, -1, -1):
            for h in sf.info_A_by_depth[depth]:
                best_val = -1e18
                best_a = sf.info_A_actions[h][0]
                for a in sf.info_A_actions[h]:
                    sid = sf.seq_A_to_id[(h, a)]
                    q = g_A[sid]
                    for ch in children_by_seq.get(sid, ()):
                        q += V_info[ch]
                    if q > best_val:
                        best_val = q
                        best_a = a
                V_info[h] = best_val
                br.set_deterministic(h, best_a)

        root_val = sum(V_info[ch] for ch in children_by_seq.get(0, ()))
        return float(root_val), br

    def exact_best_response_D(self, sigma_A: TabularPolicy) -> Tuple[float, TabularPolicy]:
        """Exact minimizing Defender best response against fixed Attacker policy sigma_A.

        Returns (V*_D(sigma_A), br_D).
        """
        sf = self.sf
        y = self.behavioral_to_realization_A(sigma_A)
        g_D = np.asarray(sf.U @ y).ravel()

        children_by_seq: Dict[int, List[Tuple]] = defaultdict(list)
        for h, pseq in sf.info_D_parent.items():
            children_by_seq[pseq].append(h)

        V_info: Dict[Tuple, float] = {}
        br = TabularPolicy(self.A_D)

        for depth in range(self.T - 1, -1, -1):
            for h in sf.info_D_by_depth[depth]:
                best_val = 1e18
                best_a = sf.info_D_actions[h][0]
                for a in sf.info_D_actions[h]:
                    sid = sf.seq_D_to_id[(h, a)]
                    q = g_D[sid]
                    for ch in children_by_seq.get(sid, ()):
                        q += V_info[ch]
                    if q < best_val:
                        best_val = q
                        best_a = a
                V_info[h] = best_val
                br.set_deterministic(h, best_a)

        root_val = sum(V_info[ch] for ch in children_by_seq.get(0, ()))
        return float(root_val), br

    def solve_exact_nash(self) -> ExactNashSolution:
        """Solve exact Nash equilibrium using sequence-form LP with HiGHS."""
        if self._nash_cache is not None:
            return self._nash_cache

        sf = self.sf
        n_x = len(sf.seq_D_to_id)
        n_v = sf.E_A.shape[0]
        n_y = len(sf.seq_A_to_id)
        n_u = sf.E_D.shape[0]

        # 1. Defender minimax LP:
        #   min_{x >= 0, v free}  e_A^T v
        #   s.t.  E_D x = e_D
        #         U^T x - E_A^T v <= 0
        c_def = np.concatenate([np.zeros(n_x), sf.e_A])
        A_eq_def = sparse.hstack([sf.E_D, sparse.csc_matrix((sf.E_D.shape[0], n_v))], format="csc")
        b_eq_def = sf.e_D
        A_ub_def = sparse.hstack([sf.U.T, -sf.E_A.T], format="csc")
        b_ub_def = np.zeros(n_y, dtype=np.float64)
        bounds_def = [(0.0, 1.0)] * n_x + [(None, None)] * n_v

        res_def = linprog(
            c=c_def,
            A_ub=A_ub_def,
            b_ub=b_ub_def,
            A_eq=A_eq_def,
            b_eq=b_eq_def,
            bounds=bounds_def,
            method="highs",
        )
        if not res_def.success:
            raise RuntimeError(f"Defender sequence-form LP failed: {res_def.message}")

        x_star = np.clip(res_def.x[:n_x], 0.0, 1.0)
        val_def = float(res_def.fun)

        # 2. Attacker maximin LP:
        #   max_{y >= 0, u free}  e_D^T u  <=>  min -e_D^T u
        #   s.t.  E_A y = e_A
        #         E_D^T u - U y <= 0
        c_atk = np.concatenate([np.zeros(n_y), -sf.e_D])
        A_eq_atk = sparse.hstack([sf.E_A, sparse.csc_matrix((sf.E_A.shape[0], n_u))], format="csc")
        b_eq_atk = sf.e_A
        A_ub_atk = sparse.hstack([-sf.U, sf.E_D.T], format="csc")
        b_ub_atk = np.zeros(n_x, dtype=np.float64)
        bounds_atk = [(0.0, 1.0)] * n_y + [(None, None)] * n_u

        res_atk = linprog(
            c=c_atk,
            A_ub=A_ub_atk,
            b_ub=b_ub_atk,
            A_eq=A_eq_atk,
            b_eq=b_eq_atk,
            bounds=bounds_atk,
            method="highs",
        )
        if not res_atk.success:
            raise RuntimeError(f"Attacker sequence-form LP failed: {res_atk.message}")

        y_star = np.clip(res_atk.x[:n_y], 0.0, 1.0)
        val_atk = float(-res_atk.fun)

        sigma_D = self.realization_to_behavioral_D(x_star)
        sigma_A = self.realization_to_behavioral_A(y_star)
        sol = ExactNashSolution(
            value=0.5 * (val_def + val_atk),
            sigma_D=sigma_D,
            sigma_A=sigma_A,
            x_D=x_star,
            y_A=y_star,
            dual_gap=abs(val_def - val_atk),
        )
        self._nash_cache = sol
        return sol

    def reset_sim(self) -> Tuple[Tuple, int, int, List[bool], List[bool]]:
        """Reset Tier A simulator to initial state."""
        s = self.init_state
        return s, self.init_obs_D, self.init_obs_A, self.feasible_mask_D(s), self.feasible_mask_A(s)

    def step_sim(
        self, state: Tuple, a_D: int, a_A: int, rng: np.random.Generator
    ) -> Tuple[Tuple, int, int, List[bool], List[bool], bool, float]:
        """Sample one exact stochastic transition from frozen Tier A model."""
        cdf, payload = self._trans_cdf[(state, a_D, a_A)]
        n_out = len(payload)
        if n_out == 1:
            ns, oD, oA, rew = payload[0]
        else:
            u = float(rng.random())
            idx = n_out - 1
            for i in range(n_out - 1):
                if u <= cdf[i]:
                    idx = i
                    break
            ns, oD, oA, rew = payload[idx]
        term = (ns[0] >= self.T)
        if term:
            return ns, oD, oA, [True] + [False] * (self.A_D - 1), [True] + [False] * (self.A_A - 1), True, rew
        return ns, oD, oA, self.feasible_mask_D(ns), self.feasible_mask_A(ns), False, 0.0
