"""Baselines B0–B9 and 6 scripted attack policies (§2 and §3 of experiment_design.md).

Includes:
- 6 Scripted Attacks (S1–S6) + Idle Attacker
- Anchors: B0 (Idle), B1 (Uniform xi_D)
- Heuristics: B2 (Age-first + S), B3 (Likelihood-greedy), B4 (Impact-weighted full-obs index), B4r (Randomized softmax index)
- Non-game learning: B5 (Nominal attack BR), B6 (Attack-library robust BR)
- Game solvers: B7 (Uncertified FSP, Heinrich 2015/2016), B8 (PSRO / Double Oracle), B9 (OS-MCCFR)
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog

from .config import (
    ANOM_NORMAL,
    ANOM_STALE,
    ANOM_SUMMARY,
    ATK_DECOY,
    ATK_DELAY,
    ATK_IDLE,
    ATK_JAM,
    ATK_REPLAY,
    PHASE_PRIMARY,
    ScenarioConfig,
    decode_defender_action,
    encode_attacker_action,
    encode_defender_action,
)
from .observations import TabularPolicy, encode_obs_A, encode_obs_D
from .orlc import GameAdapter, ORLCConfig, TierBAdapter, run_orlc_best_response
from .simulator import CBTCSimulator, FullObservation


# ---------------------------------------------------------------------------
# 6 Scripted Attack Policies (§2 B6 & §3)
# ---------------------------------------------------------------------------

def make_scripted_attacks(cfg: Optional[ScenarioConfig] = None) -> Dict[str, Callable[[Tuple[int, ...], List[bool], float], int]]:
    """Return the 6 canonical scripted attackers + idle attacker.

    Each callable has signature (hist_A, mask_A, u) -> action_A compatible with ORLC & evaluation.
    """
    cfg = cfg if cfg is not None else ScenarioConfig()
    M = cfg.num_links

    def _safe(a: int, mask: List[bool]) -> int:
        return a if (0 <= a < len(mask) and mask[a]) else 0

    def _slot(hist_A: Tuple[int, ...]) -> int:
        return (len(hist_A) - 1) // 2

    def atk_idle(hist_A: Tuple[int, ...], mask: List[bool], u: float) -> int:
        return 0

    def s1_persistent_jam_L1(hist_A: Tuple[int, ...], mask: List[bool], u: float) -> int:
        # 2-slot persistent jamming on Link 1 at n=1,2 (12..36s)
        s = _slot(hist_A)
        if s == 1:
            return _safe(encode_attacker_action(0, ATK_JAM), mask)
        return 0

    def s2_hit_and_run_delay(hist_A: Tuple[int, ...], mask: List[bool], u: float) -> int:
        # Hit-and-run 1-slot delay on Link 1 at n=1, then n=3
        s = _slot(hist_A)
        if s in (1, 3):
            return _safe(encode_attacker_action(0, ATK_DELAY), mask)
        return 0

    def s3_decoy_cooldown_strike(hist_A: Tuple[int, ...], mask: List[bool], u: float) -> int:
        # I2 signature attack: n=0 decoy L1 -> n=1 replay probe L1 -> n=2,3 jam L1 (or jam L2 if no cooldown)
        s = _slot(hist_A)
        if s == 0:
            return _safe(encode_attacker_action(0, ATK_DECOY), mask)
        if s == 1:
            return _safe(encode_attacker_action(0, ATK_REPLAY), mask)
        if s == 2:
            # Observe beta_2 = hist_A[-1]; if defender entered backup/cooldown (beta > 0), strike L1!
            last_beta = hist_A[-1] if hist_A else 0
            if last_beta >= 1:
                return _safe(encode_attacker_action(0, ATK_JAM), mask)
            # Otherwise strike L1 anyway (or L2 if M>=2 and u<0.3)
            return _safe(encode_attacker_action(0, ATK_JAM), mask)
        return 0

    def s4_delay_cascade(hist_A: Tuple[int, ...], mask: List[bool], u: float) -> int:
        # Delay on L1 at n=0,1 then L2 at n=2
        s = _slot(hist_A)
        if s in (0, 1):
            return _safe(encode_attacker_action(0, ATK_DELAY), mask)
        if s == 2 and M >= 2:
            return _safe(encode_attacker_action(1, ATK_DELAY), mask)
        return 0

    def s5_replay_then_jam(hist_A: Tuple[int, ...], mask: List[bool], u: float) -> int:
        # Replay on L1 at n=0, then 2-slot jam on L1 at n=1,2
        s = _slot(hist_A)
        if s == 0:
            return _safe(encode_attacker_action(0, ATK_REPLAY), mask)
        if s == 1:
            return _safe(encode_attacker_action(0, ATK_JAM), mask)
        return 0

    def s6_link_hopping(hist_A: Tuple[int, ...], mask: List[bool], u: float) -> int:
        # Hop between Link 2 (n=0,1 jam) and Link 1 (n=2,3 jam)
        s = _slot(hist_A)
        if s == 0 and M >= 2:
            return _safe(encode_attacker_action(1, ATK_JAM), mask)
        if s == 2:
            return _safe(encode_attacker_action(0, ATK_JAM), mask)
        return 0

    return {
        "idle": atk_idle,
        "S1_jam_L1": s1_persistent_jam_L1,
        "S2_hit_run_delay": s2_hit_and_run_delay,
        "S3_decoy_cooldown": s3_decoy_cooldown_strike,
        "S4_delay_cascade": s4_delay_cascade,
        "S5_replay_jam": s5_replay_then_jam,
        "S6_link_hopping": s6_link_hopping,
    }


def make_scripted_mixture_attacker(
    cfg: Optional[ScenarioConfig] = None,
) -> Callable[[Tuple[int, ...], List[bool], float], int]:
    """Uniform mixture over the 6 scripted attacks (used to train B6)."""
    attacks = make_scripted_attacks(cfg)
    names = [k for k in attacks if k != "idle"]
    fns = [attacks[k] for k in names]

    # Deterministically pick script per episode based on first-slot random draw u via closure?
    # Better: stateful wrapper callable so each episode commits to one of the 6 scripts.
    class MixtureAttacker:
        def __init__(self) -> None:
            self._chosen = 0

        def __call__(self, hist_A: Tuple[int, ...], mask: List[bool], u: float) -> int:
            if len(hist_A) == 1:
                self._chosen = min(len(fns) - 1, int(u * len(fns)))
            return fns[self._chosen](hist_A, mask, u)

    return MixtureAttacker()


# ---------------------------------------------------------------------------
# Heuristic & Anchor Defender Policies (B0–B4r)
# Note: Heuristics operate cleanly via both (hist_D, mask_D, u) AND full_obs_D!
# ---------------------------------------------------------------------------

class BaseDefenderPolicy:
    """Common interface for both tabular and heuristic defender policies."""
    name: str = "base"
    uses_full_obs: bool = False

    def act(
        self,
        hist_D: Tuple[int, ...],
        mask_D: List[bool],
        u: float,
        full_obs: Optional[FullObservation] = None,
    ) -> int:
        raise NotImplementedError

    def __call__(self, hist_D: Tuple[int, ...], mask_D: List[bool], u: float) -> int:
        return self.act(hist_D, mask_D, u, full_obs=None)


class B0IdlePolicy(BaseDefenderPolicy):
    name = "B0_idle"

    def act(self, hist_D, mask_D, u, full_obs=None) -> int:
        return 0


class B1UniformPolicy(BaseDefenderPolicy):
    name = "B1_uniform"

    def act(self, hist_D, mask_D, u, full_obs=None) -> int:
        valid = [a for a, ok in enumerate(mask_D) if ok]
        if not valid:
            return 0
        idx = min(len(valid) - 1, int(u * len(valid)))
        return valid[idx]


class TabularDefenderWrapper(BaseDefenderPolicy):
    """Wraps a TabularPolicy into BaseDefenderPolicy."""

    def __init__(self, name: str, policy: TabularPolicy) -> None:
        self.name = name
        self.policy = policy

    def act(self, hist_D, mask_D, u, full_obs=None) -> int:
        return self.policy.sample(hist_D, mask_D, u)


def _decode_latest_obs_D(hist_D: Tuple[int, ...], cfg: ScenarioConfig) -> Tuple[List[int], List[int], int, int]:
    """Decode latest Defender observation integer from hist_D."""
    code = hist_D[-1]
    last_res = code % 4
    code //= 4
    job_stat = code % 3
    code //= 3
    phases = [0] * cfg.num_links
    for m in range(cfg.num_links - 1, -1, -1):
        phases[m] = code % 4
        code //= 4
    anoms = [0] * cfg.num_links
    for m in range(cfg.num_links - 1, -1, -1):
        anoms[m] = code % cfg.anom_levels
        code //= cfg.anom_levels
    return anoms, phases, job_stat, last_res


class B2AgeFirstSPolicy(BaseDefenderPolicy):
    """B2: Report-age-first + always Short window S (§2)."""
    name = "B2_age_first_S"

    def __init__(self, cfg: ScenarioConfig) -> None:
        self.cfg = cfg

    def act(self, hist_D, mask_D, u, full_obs=None) -> int:
        M = self.cfg.num_links
        if full_obs is not None:
            best_m = -1
            best_age = self.cfg.u_bar
            for m in range(M):
                a_S = encode_defender_action(m, "S")
                if not mask_D[a_S]:
                    continue
                if full_obs.link_phases[m] != PHASE_PRIMARY:
                    continue
                age = full_obs.link_report_age[m]
                if age > best_age or (full_obs.link_summary_anom[m] and best_m == -1):
                    best_age = age
                    best_m = m
            return encode_defender_action(best_m, "S") if best_m >= 0 else 0

        # Coarse-obs fallback (so B2 can also run inside FastCBTCEnv / TierBAdapter directly!)
        anoms, phases, _, _ = _decode_latest_obs_D(hist_D, self.cfg)
        best_m = -1
        best_score = 0
        for m in range(M):
            a_S = encode_defender_action(m, "S")
            if not mask_D[a_S] or phases[m] != PHASE_PRIMARY:
                continue
            if anoms[m] > best_score:
                best_score = anoms[m]
                best_m = m
        return encode_defender_action(best_m, "S") if best_m >= 0 else 0


class B3LikelihoodGreedyPolicy(BaseDefenderPolicy):
    """B3: Bayesian attack-likelihood greedy policy (§2).

    Trains empirical P(attack | link_m, anom_flag) from labeled simulation rollouts,
    then verifies the link with highest posterior > tau_lo (L in ambiguous band [tau_lo, tau_hi],
    S if > tau_hi).
    """
    name = "B3_likelihood_greedy"

    def __init__(
        self,
        cfg: ScenarioConfig,
        posterior_table: Optional[Dict[Tuple[int, int], float]] = None,
        tau_lo: float = 0.25,
        tau_hi: float = 0.65,
    ) -> None:
        self.cfg = cfg
        self.tau_lo = tau_lo
        self.tau_hi = tau_hi
        if posterior_table is None:
            self.posterior = self.fit_bayesian_classifier(cfg)
        else:
            self.posterior = posterior_table

    @staticmethod
    def fit_bayesian_classifier(cfg: ScenarioConfig, n_samples: int = 1200, seed: int = 999) -> Dict[Tuple[int, int], float]:
        """Train empirical Bayesian posterior P(true_attack | link, anom_level) on labeled simulations."""
        sim = CBTCSimulator(cfg)
        attacks = make_scripted_attacks(cfg)
        atk_list = list(attacks.values())
        rng = np.random.default_rng(seed)

        atk_counts = defaultdict(float)
        tot_counts = defaultdict(float)

        for ep in range(n_samples):
            atk_fn = atk_list[ep % len(atk_list)]
            obs = sim.reset(500_000 + ep)
            hA = (encode_obs_A(obs.obs_A, cfg),)
            for _ in range(cfg.T):
                aA = atk_fn(hA, obs.mask_A, float(rng.random()))
                obs, term, _, _ = sim.step(0, aA)
                if term:
                    break
                # Label: was link m attacked in the just-finished slot?
                for m in range(cfg.num_links):
                    af = obs.obs_D[0][m]
                    was_atk = 1.0 if sim._prev_slot_atk_mode[m] in (ATK_JAM, ATK_DELAY, ATK_REPLAY) else 0.0
                    atk_counts[(m, af)] += was_atk
                    tot_counts[(m, af)] += 1.0
                hA = hA + (aA, encode_obs_A(obs.obs_A, cfg))

        post: Dict[Tuple[int, int], float] = {}
        for m in range(cfg.num_links):
            for af in range(cfg.anom_levels):
                # Laplace smoothing
                post[(m, af)] = (atk_counts[(m, af)] + 1.0) / (tot_counts[(m, af)] + 2.0)
        return post

    def act(self, hist_D, mask_D, u, full_obs=None) -> int:
        anoms, phases, _, _ = _decode_latest_obs_D(hist_D, self.cfg)
        best_m = -1
        best_p = 0.0
        for m in range(self.cfg.num_links):
            if phases[m] != PHASE_PRIMARY:
                continue
            p = self.posterior.get((m, anoms[m]), 0.0)
            if p > best_p:
                best_p = p
                best_m = m

        if best_m < 0 or best_p < self.tau_lo:
            return 0
        if best_p >= self.tau_hi:
            a_S = encode_defender_action(best_m, "S")
            return a_S if mask_D[a_S] else 0
        a_L = encode_defender_action(best_m, "L")
        if mask_D[a_L]:
            return a_L
        a_S = encode_defender_action(best_m, "S")
        return a_S if mask_D[a_S] else 0


class B4ImpactWeightedPolicy(BaseDefenderPolicy):
    """B4: Strong hand-crafted Impact-Weighted Index with UNQUANTIZED full observations (§2).

    Priority(m) = posterior(m) * downstream_remaining(m) * urgency(m).
    Avoids cooldown/backup/switching, skips if braking margin < l_S (too late),
    chooses S under high urgency / stale reports and L under ambiguous summary anomaly.
    """
    name = "B4_impact_index"
    uses_full_obs = True

    def __init__(
        self,
        cfg: ScenarioConfig,
        posterior_table: Optional[Dict[Tuple[int, int], float]] = None,
        score_threshold: float = 0.45,
        ambig_ratio: float = 0.55,
    ) -> None:
        self.cfg = cfg
        self.posterior = posterior_table if posterior_table is not None else B3LikelihoodGreedyPolicy.fit_bayesian_classifier(cfg)
        self.score_threshold = score_threshold
        self.ambig_ratio = ambig_ratio

    def _compute_scores(
        self,
        hist_D: Tuple[int, ...],
        mask_D: List[bool],
        full_obs: Optional[FullObservation],
    ) -> List[Tuple[int, float, str]]:
        """Return list of (action, priority_score, window) for candidate non-idle actions."""
        cfg = self.cfg
        anoms, phases, _, _ = _decode_latest_obs_D(hist_D, cfg)
        M = cfg.num_links
        ell_S = cfg.f_S + cfg.tau_ret + cfg.T_sw
        cands: List[Tuple[int, float, str]] = []

        for m in range(M):
            ph = full_obs.link_phases[m] if full_obs is not None else phases[m]
            if ph != PHASE_PRIMARY:
                continue  # Avoid cooldown / switching / backup

            if full_obs is not None:
                rem = full_obs.downstream_remaining[m]
                if rem <= 0:
                    continue
                age = full_obs.link_report_age[m]
                margin_s = full_obs.braking_margin_s[m]
                if margin_s < -5.0 and age > 10.0:
                    # Already stopped long ago; still worth recovering if jamming persists
                    urgency = 1.5
                elif margin_s < ell_S and age <= cfg.u_bar:
                    # Predicted margin insufficient for S and no timeout
                    continue
                else:
                    urgency = 1.0 + max(0.0, (age - cfg.u_bar) / 4.0)
                p_atk = self.posterior.get((m, anoms[m]), 0.0)
                if age > cfg.u_bar:
                    p_atk = max(p_atk, 0.85 if m == 0 else 0.55)
                elif full_obs.link_summary_anom[m]:
                    p_atk = max(p_atk, 0.45)
                score = p_atk * float(rem) * urgency
                # Window selection: stale timeout -> S (fast mitigation); fresh summary anomaly -> L (filter decoy)
                win = "S" if (age > cfg.u_bar or p_atk >= self.ambig_ratio) else "L"
            else:
                rem = M - m  # downstream train count proxy
                p_atk = self.posterior.get((m, anoms[m]), 0.0)
                urgency = 1.8 if anoms[m] >= ANOM_STALE else (1.0 if anoms[m] == ANOM_SUMMARY else 0.1)
                score = p_atk * float(rem) * urgency
                win = "S" if anoms[m] >= ANOM_STALE else "L"

            a = encode_defender_action(m, win)
            if not mask_D[a]:
                a_alt = encode_defender_action(m, "S" if win == "L" else "L")
                if mask_D[a_alt]:
                    a = a_alt
                else:
                    continue
            cands.append((a, score, win))
        return cands

    def act(self, hist_D, mask_D, u, full_obs=None) -> int:
        cands = self._compute_scores(hist_D, mask_D, full_obs)
        if not cands:
            return 0
        best_a, best_s, _ = max(cands, key=lambda x: x[1])
        return best_a if best_s >= self.score_threshold else 0


class B4rRandomizedIndexPolicy(B4ImpactWeightedPolicy):
    """B4r: Softmax-randomized version of B4 (§2)."""
    name = "B4r_randomized_index"
    uses_full_obs = True

    def __init__(
        self,
        cfg: ScenarioConfig,
        posterior_table: Optional[Dict[Tuple[int, int], float]] = None,
        score_threshold: float = 0.45,
        temperature: float = 0.6,
    ) -> None:
        super().__init__(cfg, posterior_table, score_threshold=score_threshold)
        self.temperature = max(0.05, temperature)

    def act(self, hist_D, mask_D, u, full_obs=None) -> int:
        cands = self._compute_scores(hist_D, mask_D, full_obs)
        actions = [0] + [a for a, _, _ in cands]
        scores = [self.score_threshold] + [s for _, s, _ in cands]
        arr = np.array(scores, dtype=np.float64) / self.temperature
        arr -= arr.max()
        probs = np.exp(arr)
        probs /= probs.sum()
        cdf = 0.0
        for a, p in zip(actions, probs):
            cdf += p
            if u < cdf:
                return a
        return actions[-1]


# ---------------------------------------------------------------------------
# Tabular Q-Learning Helper (used by B5, B6, B7, B8)
# ---------------------------------------------------------------------------

def train_tabular_q_br(
    adapter: GameAdapter,
    player: str,
    opponent_policy: TabularPolicy | Callable[[Tuple[int, ...], List[bool], float], int],
    n_episodes: int,
    seed: int = 0,
    eps_start: float = 0.35,
    eps_end: float = 0.05,
    alpha_init: float = 0.25,
    collect_counts: Optional[Dict[Tuple[int, ...], np.ndarray]] = None,
) -> TabularPolicy:
    """Epsilon-greedy tabular Q-learning best response in player's maximization space u_k in [0, 1].

    If `collect_counts` is provided, updates action counts along trajectories (for B7 uncertified FSP).
    """
    n_act = adapter.A_A if player == "A" else adapter.A_D
    T = adapter.T
    rng = np.random.default_rng(seed)
    is_tab_opp = isinstance(opponent_policy, TabularPolicy)

    Q: Dict[Tuple[int, ...], np.ndarray] = {}
    N_sa: Dict[Tuple[Tuple[int, ...], int], int] = defaultdict(int)
    masks_seen: Dict[Tuple[int, ...], List[bool]] = {}

    for ep in range(n_episodes):
        eps = eps_start + (eps_end - eps_start) * (ep / max(1, n_episodes - 1))
        ep_seed = int(rng.integers(0, (1 << 62) - 1))
        oD, oA, mD, mA = adapter.reset(ep_seed)
        hD: Tuple[int, ...] = (oD,)
        hA: Tuple[int, ...] = (oA,)

        traj: List[Tuple[Tuple[int, ...], int, List[bool]]] = []
        rew_term = 0.0

        for _slot in range(T):
            cur_h = hA if player == "A" else hD
            cur_m = mA if player == "A" else mD
            valid = [a for a, ok in enumerate(cur_m) if ok]
            if cur_h not in Q:
                Q[cur_h] = np.full(n_act, 0.5, dtype=np.float64)
                masks_seen[cur_h] = list(cur_m)

            if float(rng.random()) < eps:
                cur_a = valid[int(rng.integers(0, len(valid)))]
            else:
                q_vals = Q[cur_h]
                cur_a = max(valid, key=lambda a: q_vals[a])

            if collect_counts is not None:
                c = collect_counts.get(cur_h)
                if c is None:
                    c = np.zeros(n_act, dtype=np.float64)
                    collect_counts[cur_h] = c
                c[cur_a] += 1.0

            u_opp = float(rng.random())
            if player == "A":
                aA = cur_a
                aD = opponent_policy.sample(hD, mD, u_opp) if is_tab_opp else opponent_policy(hD, mD, u_opp)
            else:
                aD = cur_a
                aA = opponent_policy.sample(hA, mA, u_opp) if is_tab_opp else opponent_policy(hA, mA, u_opp)

            traj.append((cur_h, cur_a, cur_m))
            noD, noA, mD, mA, term, rew_norm = adapter.step(aD, aA)
            if term:
                rew_term = rew_norm if player == "A" else (1.0 - rew_norm)
                break
            hD = hD + (aD, noD)
            hA = hA + (aA, noA)

        # Backward TD(0) Q-update along trajectory
        target = rew_term
        for h, a, _m in reversed(traj):
            N_sa[(h, a)] += 1
            lr = max(0.02, alpha_init / (1.0 + 0.01 * N_sa[(h, a)]))
            Q[h][a] += lr * (target - Q[h][a])
            valid = [act for act, ok in enumerate(masks_seen[h]) if ok]
            target = max(Q[h][act] for act in valid)

    pol = TabularPolicy(n_act)
    for h, q_vals in Q.items():
        valid = [a for a, ok in enumerate(masks_seen[h]) if ok]
        best_a = max(valid, key=lambda a: q_vals[a])
        pol.set_deterministic(h, best_a)
    return pol


# ---------------------------------------------------------------------------
# B5: Nominal Attack Best Response
# ---------------------------------------------------------------------------

def train_B5_nominal_br(
    cfg: ScenarioConfig,
    total_budget: int = 50_000,
    seed: int = 0,
) -> TabularPolicy:
    """Train Defender best response ONLY against nominal attack (S1: Link 1 persistent jamming)."""
    adapter = TierBAdapter(cfg)
    attacks = make_scripted_attacks(cfg)
    return train_tabular_q_br(adapter, "D", attacks["S1_jam_L1"], n_episodes=total_budget, seed=seed)


# ---------------------------------------------------------------------------
# B6: Attack-Library Robust Best Response
# ---------------------------------------------------------------------------

def train_B6_attack_library(
    cfg: ScenarioConfig,
    total_budget: int = 50_000,
    seed: int = 0,
) -> TabularPolicy:
    """Train Defender best response against uniform mixture of the 6 scripted attacks."""
    adapter = TierBAdapter(cfg)
    mix_atk = make_scripted_mixture_attacker(cfg)
    return train_tabular_q_br(adapter, "D", mix_atk, n_episodes=total_budget, seed=seed)


# ---------------------------------------------------------------------------
# B7: Uncertified FSP (Heinrich 2015/2016 tabular version)
# ---------------------------------------------------------------------------

@dataclass
class GameSolverResult:
    policy_D: TabularPolicy
    policy_A: TabularPolicy
    total_episodes: int
    curve: List[Tuple[int, TabularPolicy, TabularPolicy]]  # (episodes, pol_D, pol_A) snapshots


def run_B7_uncertified_fsp(
    adapter: GameAdapter,
    total_budget: int = 80_000,
    n_rounds: int = 16,
    seed: int = 0,
    keep_curve: bool = False,
) -> GameSolverResult:
    """B7: Tabular FSP with eps-greedy Q-learning BR + reservoir/cumulative averaging."""
    avg_D = TabularPolicy(adapter.A_D)
    avg_A = TabularPolicy(adapter.A_A)
    counts_D: Dict[Tuple[int, ...], np.ndarray] = {}
    counts_A: Dict[Tuple[int, ...], np.ndarray] = {}

    eps_per_side = max(100, total_budget // (2 * max(1, n_rounds)))
    used = 0
    curve = []

    for r in range(1, n_rounds + 1):
        if used >= total_budget:
            break
        n_ep = min(eps_per_side, (total_budget - used) // 2)
        if n_ep < 50:
            break
        cur_D = avg_D.copy()
        cur_A = avg_A.copy()

        # Train BRs and accumulate action counts directly from response trajectories
        _ = train_tabular_q_br(adapter, "A", cur_D, n_episodes=n_ep, seed=seed + r * 31 + 1, collect_counts=counts_A)
        _ = train_tabular_q_br(adapter, "D", cur_A, n_episodes=n_ep, seed=seed + r * 31 + 2, collect_counts=counts_D)
        used += 2 * n_ep

        avg_D = TabularPolicy(adapter.A_D)
        for h, c in counts_D.items():
            s = c.sum()
            if s > 0:
                avg_D.set_probs(h, c / s)
        avg_A = TabularPolicy(adapter.A_A)
        for h, c in counts_A.items():
            s = c.sum()
            if s > 0:
                avg_A.set_probs(h, c / s)

        if keep_curve:
            curve.append((used, avg_D.copy(), avg_A.copy()))

    return GameSolverResult(policy_D=avg_D, policy_A=avg_A, total_episodes=used, curve=curve)


# ---------------------------------------------------------------------------
# B8: PSRO / Double Oracle with HiGHS Meta-Nash LP
# ---------------------------------------------------------------------------

def _solve_matrix_nash(M: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Solve 2-player zero-sum matrix game min_p max_q p^T M q via HiGHS LP."""
    m, n = M.shape
    # Defender (row minimizer): min v s.t. M^T p <= v, sum(p)=1, p>=0
    c = np.zeros(m + 1)
    c[-1] = 1.0
    A_ub = np.hstack([M.T, -np.ones((n, 1))])
    b_ub = np.zeros(n)
    A_eq = np.zeros((1, m + 1))
    A_eq[0, :m] = 1.0
    b_eq = np.array([1.0])
    bounds = [(0.0, 1.0)] * m + [(None, None)]
    res_p = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    p = np.clip(res_p.x[:m], 0.0, 1.0)
    p /= max(p.sum(), 1e-12)
    val = float(res_p.fun)

    # Attacker (col maximizer): max u s.t. M q >= u => -M q + u <= 0
    c2 = np.zeros(n + 1)
    c2[-1] = -1.0
    A_ub2 = np.hstack([-M, np.ones((m, 1))])
    b_ub2 = np.zeros(m)
    A_eq2 = np.zeros((1, n + 1))
    A_eq2[0, :n] = 1.0
    b_eq2 = np.array([1.0])
    bounds2 = [(0.0, 1.0)] * n + [(None, None)]
    res_q = linprog(c2, A_ub=A_ub2, b_ub=b_ub2, A_eq=A_eq2, b_eq=b_eq2, bounds=bounds2, method="highs")
    q = np.clip(res_q.x[:n], 0.0, 1.0)
    q /= max(q.sum(), 1e-12)
    return p, q, val


def _mix_tabular_policies(
    adapter: GameAdapter,
    player: str,
    pop: List[TabularPolicy],
    weights: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> TabularPolicy:
    """Project a population mixture (pop, weights) into a single behavioral TabularPolicy via unbiased rollouts against xi_{-k}."""
    n_act = adapter.A_A if player == "A" else adapter.A_D
    xi_opp = TabularPolicy(adapter.A_D if player == "A" else adapter.A_A)
    counts: Dict[Tuple[int, ...], np.ndarray] = {}
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0

    for _ in range(n_samples):
        idx = int(np.searchsorted(cdf, float(rng.random())))
        pol = pop[min(idx, len(pop) - 1)]
        oD, oA, mD, mA = adapter.reset(int(rng.integers(0, (1 << 62) - 1)))
        hD, hA = (oD,), (oA,)
        for _slot in range(adapter.T):
            uD, uA = float(rng.random()), float(rng.random())
            if player == "D":
                aD = pol.sample(hD, mD, uD)
                aA = xi_opp.sample(hA, mA, uA)
                c = counts.get(hD)
                if c is None:
                    c = np.zeros(n_act, dtype=np.float64)
                    counts[hD] = c
                c[aD] += 1.0
            else:
                aD = xi_opp.sample(hD, mD, uD)
                aA = pol.sample(hA, mA, uA)
                c = counts.get(hA)
                if c is None:
                    c = np.zeros(n_act, dtype=np.float64)
                    counts[hA] = c
                c[aA] += 1.0
            noD, noA, mD, mA, term, _ = adapter.step(aD, aA)
            if term:
                break
            hD = hD + (aD, noD)
            hA = hA + (aA, noA)

    out = TabularPolicy(n_act)
    for h, c in counts.items():
        if c.sum() > 0:
            out.set_probs(h, c / c.sum())
    return out


def run_B8_psro(
    adapter: GameAdapter,
    total_budget: int = 80_000,
    n_iters: int = 8,
    eval_per_pair: int = 200,
    seed: int = 0,
    keep_curve: bool = False,
) -> GameSolverResult:
    """B8: PSRO / Double Oracle with tabular Q-learning BR and HiGHS meta-Nash LP."""
    rng = np.random.default_rng(seed)
    pop_D: List[TabularPolicy] = [TabularPolicy(adapter.A_D)]  # start with uniform
    pop_A: List[TabularPolicy] = [TabularPolicy(adapter.A_A)]
    payoff = np.zeros((1, 1), dtype=np.float64)
    used = 0

    def eval_pair(pD: TabularPolicy, pA: TabularPolicy, n_ep: int) -> float:
        nonlocal used
        s = 0.0
        for _ in range(n_ep):
            oD, oA, mD, mA = adapter.reset(int(rng.integers(0, (1 << 62) - 1)))
            hD, hA = (oD,), (oA,)
            r = 0.0
            for _slot in range(adapter.T):
                aD = pD.sample(hD, mD, float(rng.random()))
                aA = pA.sample(hA, mA, float(rng.random()))
                noD, noA, mD, mA, term, r = adapter.step(aD, aA)
                if term:
                    break
                hD = hD + (aD, noD)
                hA = hA + (aA, noA)
            s += r
        used += n_ep
        return s / max(1, n_ep)

    payoff[0, 0] = eval_pair(pop_D[0], pop_A[0], eval_per_pair)
    meta_D = np.array([1.0])
    meta_A = np.array([1.0])
    curve = []

    br_budget_each = max(200, (total_budget - n_iters * n_iters * eval_per_pair) // (2 * max(1, n_iters)))

    for it in range(1, n_iters + 1):
        if used >= total_budget - 400:
            break

        # Mixture callables for opponent meta-strategies
        def make_mix_opp(pop: List[TabularPolicy], w: np.ndarray):
            cdf = np.cumsum(w)
            cdf[-1] = 1.0
            class MixOpp:
                def __init__(self) -> None:
                    self._idx = 0
                def __call__(self, h: Tuple[int, ...], m: List[bool], u: float) -> int:
                    if len(h) == 1:
                        self._idx = min(len(pop) - 1, int(np.searchsorted(cdf, u)))
                    return pop[self._idx].sample(h, m, u)
            return MixOpp()

        n_br = min(br_budget_each, max(100, (total_budget - used) // 3))
        br_A = train_tabular_q_br(adapter, "A", make_mix_opp(pop_D, meta_D), n_episodes=n_br, seed=seed + it * 97 + 1)
        br_D = train_tabular_q_br(adapter, "D", make_mix_opp(pop_A, meta_A), n_episodes=n_br, seed=seed + it * 97 + 2)
        used += 2 * n_br

        # Expand empirical payoff matrix
        kD, kA = len(pop_D), len(pop_A)
        pop_D.append(br_D)
        pop_A.append(br_A)
        new_payoff = np.zeros((kD + 1, kA + 1), dtype=np.float64)
        new_payoff[:kD, :kA] = payoff
        ep_cell = min(eval_per_pair, max(20, (total_budget - used) // max(1, kD + kA + 1)))
        for j in range(kA + 1):
            new_payoff[kD, j] = eval_pair(pop_D[kD], pop_A[j], ep_cell)
        for i in range(kD):
            new_payoff[i, kA] = eval_pair(pop_D[i], pop_A[kA], ep_cell)
        payoff = new_payoff
        meta_D, meta_A, _ = _solve_matrix_nash(payoff)

        if keep_curve:
            pol_D_snap = _mix_tabular_policies(adapter, "D", pop_D, meta_D, min(500, max(100, eval_per_pair)), rng)
            pol_A_snap = _mix_tabular_policies(adapter, "A", pop_A, meta_A, min(500, max(100, eval_per_pair)), rng)
            curve.append((used, pol_D_snap, pol_A_snap))

    n_proj = min(2000, max(300, total_budget // 20))
    final_D = _mix_tabular_policies(adapter, "D", pop_D, meta_D, n_proj, rng)
    final_A = _mix_tabular_policies(adapter, "A", pop_A, meta_A, n_proj, rng)
    return GameSolverResult(policy_D=final_D, policy_A=final_A, total_episodes=used, curve=curve)


# ---------------------------------------------------------------------------
# B9: Outcome-Sampling Monte Carlo CFR (OS-MCCFR, Lanctot et al. 2009)
# ---------------------------------------------------------------------------

def run_B9_osmccfr(
    adapter: GameAdapter,
    total_budget: int = 80_000,
    eps_explore: float = 0.25,
    seed: int = 0,
    keep_curve: bool = False,
    n_snapshots: int = 10,
) -> GameSolverResult:
    """B9: Outcome-Sampling MCCFR (Lanctot et al. 2009) using simulator as chance node."""
    rng = np.random.default_rng(seed)
    T = adapter.T
    A_D, A_A = adapter.A_D, adapter.A_A

    regret_D: Dict[Tuple[int, ...], np.ndarray] = {}
    strat_sum_D: Dict[Tuple[int, ...], np.ndarray] = {}
    regret_A: Dict[Tuple[int, ...], np.ndarray] = {}
    strat_sum_A: Dict[Tuple[int, ...], np.ndarray] = {}

    def regret_matching(reg: np.ndarray, mask: List[bool]) -> np.ndarray:
        n = len(mask)
        pos = np.zeros(n, dtype=np.float64)
        s = 0.0
        for a in range(n):
            if mask[a] and reg[a] > 0.0:
                pos[a] = reg[a]
                s += reg[a]
        if s > 1e-12:
            pos /= s
            return pos
        cnt = sum(1 for ok in mask if ok)
        for a in range(n):
            if mask[a]:
                pos[a] = 1.0 / max(1, cnt)
        return pos

    def extract_avg(ssum: Dict[Tuple[int, ...], np.ndarray], n_act: int) -> TabularPolicy:
        pol = TabularPolicy(n_act)
        for h, vec in ssum.items():
            s = vec.sum()
            if s > 1e-12:
                pol.set_probs(h, vec / s)
        return pol

    snap_interval = max(1, total_budget // max(1, n_snapshots))
    curve = []

    for it in range(1, total_budget + 1):
        # Alternate traversing player (0=D, 1=A)
        traverser = it & 1  # 0=D, 1=A
        oD, oA, mD, mA = adapter.reset(int(rng.integers(0, (1 << 62) - 1)))
        hD: Tuple[int, ...] = (oD,)
        hA: Tuple[int, ...] = (oA,)

        # Record trajectory for backward importance-weighted regret update
        traj_D: List[Tuple[Tuple[int, ...], int, np.ndarray, float, float, List[bool]]] = []
        traj_A: List[Tuple[Tuple[int, ...], int, np.ndarray, float, float, List[bool]]] = []

        pi_D = 1.0
        pi_A = 1.0
        q_sample = 1.0
        rew_norm = 0.0

        for _slot in range(T):
            if hD not in regret_D:
                regret_D[hD] = np.zeros(A_D, dtype=np.float64)
                strat_sum_D[hD] = np.zeros(A_D, dtype=np.float64)
            if hA not in regret_A:
                regret_A[hA] = np.zeros(A_A, dtype=np.float64)
                strat_sum_A[hA] = np.zeros(A_A, dtype=np.float64)

            sigD = regret_matching(regret_D[hD], mD)
            sigA = regret_matching(regret_A[hA], mA)

            # Sampling policy: eps-on-policy for traverser, on-policy for opponent
            valid_D = [a for a, ok in enumerate(mD) if ok]
            valid_A = [a for a, ok in enumerate(mA) if ok]
            unif_D = np.array([1.0 / len(valid_D) if ok else 0.0 for ok in mD])
            unif_A = np.array([1.0 / len(valid_A) if ok else 0.0 for ok in mA])

            sampD = (1.0 - eps_explore) * sigD + eps_explore * unif_D if traverser == 0 else sigD
            sampA = (1.0 - eps_explore) * sigA + eps_explore * unif_A if traverser == 1 else sigA

            aD = int(rng.choice(A_D, p=sampD))
            aA = int(rng.choice(A_A, p=sampA))

            # Update opponent's average strategy (standard OS-MCCFR unbiased weighting pi_opp / q_sample)
            if traverser == 0:
                strat_sum_A[hA] += (pi_A / max(q_sample, 1e-12)) * sigA
            else:
                strat_sum_D[hD] += (pi_D / max(q_sample, 1e-12)) * sigD

            traj_D.append((hD, aD, sigD, pi_A, q_sample * sampD[aD] * sampA[aA], list(mD)))
            traj_A.append((hA, aA, sigA, pi_D, q_sample * sampD[aD] * sampA[aA], list(mA)))

            pi_D *= sigD[aD]
            pi_A *= sigA[aA]
            q_sample *= sampD[aD] * sampA[aA]

            noD, noA, mD, mA, term, rew_norm = adapter.step(aD, aA)
            if term:
                break
            hD = hD + (aD, noD)
            hA = hA + (aA, noA)

        # Outcome-sampling regret update for traverser
        # Utility for D is (1 - rew_norm), for A is rew_norm
        if traverser == 0:
            u_val = 1.0 - rew_norm
            tail_pi = 1.0
            for h, a_taken, sig, opp_reach, q_after, mask in reversed(traj_D):
                # Importance-weighted terminal utility divided by full trajectory sampling prob q_sample
                w = u_val * (opp_reach / max(q_sample, 1e-12))
                cfv_a = w * tail_pi
                cfv_node = cfv_a * sig[a_taken]
                reg = regret_D[h]
                for a in range(A_D):
                    if not mask[a]:
                        continue
                    r_inc = (cfv_a - cfv_node) if a == a_taken else (-cfv_node)
                    # CFR+ style clipping stabilizes OS-MCCFR variance while keeping convergence
                    reg[a] = max(0.0, reg[a] + r_inc)
                tail_pi *= sig[a_taken]
        else:
            u_val = rew_norm
            tail_pi = 1.0
            for h, a_taken, sig, opp_reach, q_after, mask in reversed(traj_A):
                w = u_val * (opp_reach / max(q_sample, 1e-12))
                cfv_a = w * tail_pi
                cfv_node = cfv_a * sig[a_taken]
                reg = regret_A[h]
                for a in range(A_A):
                    if not mask[a]:
                        continue
                    r_inc = (cfv_a - cfv_node) if a == a_taken else (-cfv_node)
                    reg[a] = max(0.0, reg[a] + r_inc)
                tail_pi *= sig[a_taken]

        if keep_curve and (it % snap_interval == 0 or it == total_budget):
            curve.append((it, extract_avg(strat_sum_D, A_D), extract_avg(strat_sum_A, A_A)))

    return GameSolverResult(
        policy_D=extract_avg(strat_sum_D, A_D),
        policy_A=extract_avg(strat_sum_A, A_A),
        total_episodes=total_budget,
        curve=curve,
    )
