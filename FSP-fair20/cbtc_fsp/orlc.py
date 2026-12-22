"""Local-support ORLC (Optimistic RL with Local Confidence intervals) best-response solver.

Implements Section IV-B, Lemma 1, §1.5, and §7 optional tightenings of experiment_design.md:
- Anytime Weissman L1 confidence radius with online discovery index z and visit count N:
      alpha_{z, N} = 18 * delta / (pi^4 * z^2 * N^2)
      b_P(h, a) = sqrt((d_sw(h, a) * ln(2) + ln(1 / alpha_{z, N})) / (2 * N))
- Terminal reward Hoeffding radius (or optional empirical Bernstein radius per §7).
- Supports:
    * Defender (minimizer of normalized loss R in [0, 1], reported symmetrically in
      reward space v_D = 1 - L in [0, 1] AND loss space L in [0, 1])
    * Attacker (maximizer of normalized loss R in [0, 1])
    * Unified GameAdapter for both Tier A (exact finite stochastic game) and Tier B (FastCBTCEnv)
    * Ablations A1 (global support S_bar) and A2 (loose default support D^+_k)
    * Runtime structural support assertion (§6 WARNING)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from .config import ScenarioConfig
from .fast_sim import FastCBTCEnv
from .observations import TabularPolicy, bitmask_to_actions
from .tier_a import TierAGame

PI4_OVER_36 = (math.pi ** 4) / 36.0
LN2 = math.log(2.0)


class GameAdapter(Protocol):
    """Unified simulation interface for Tier A and Tier B."""
    T: int
    A_D: int
    A_A: int

    def d_sw(self, player: str, hist: Tuple[int, ...], action: int, depth: int) -> int: ...
    def default_d_sw(self, player: str) -> int: ...
    def global_state_bound(self, player: str) -> int: ...
    def reset(self, ep_seed: int) -> Tuple[int, int, List[bool], List[bool]]: ...
    def step(self, a_D: int, a_A: int) -> Tuple[int, int, List[bool], List[bool], bool, float]: ...


class TierAAdapter:
    """Wraps TierAGame into GameAdapter."""

    def __init__(self, game: TierAGame) -> None:
        self.game = game
        self.T = game.T
        self.A_D = game.A_D
        self.A_A = game.A_A
        self._state = None
        self._rng = np.random.default_rng(0)
        self._d_D = max(1, game.sf.max_support_D)
        self._d_A = max(1, game.sf.max_support_A)
        self._S_D = max(10, len(game.sf.info_D_parent))
        self._S_A = max(10, len(game.sf.info_A_parent))

    def d_sw(self, player: str, hist: Tuple[int, ...], action: int, depth: int) -> int:
        if player == "A":
            # In Tier A, idle action (0) when not locked always yields obs_A=0; still safely bounded by _d_A
            return self._d_A
        return self._d_D

    def default_d_sw(self, player: str) -> int:
        if player == "A":
            return 2 * (2 ** (self.A_A - 1))
        return 144 * (2 ** (self.A_D - 1))

    def global_state_bound(self, player: str) -> int:
        return self._S_D * 20 if player == "D" else self._S_A * 20

    def reset(self, ep_seed: int) -> Tuple[int, int, List[bool], List[bool]]:
        self._rng = np.random.default_rng(ep_seed)
        s, oD, oA, mD, mA = self.game.reset_sim()
        self._state = s
        return oD, oA, mD, mA

    def step(self, a_D: int, a_A: int) -> Tuple[int, int, List[bool], List[bool], bool, float]:
        ns, oD, oA, mD, mA, term, rew = self.game.step_sim(self._state, a_D, a_A, self._rng)
        self._state = ns
        return oD, oA, mD, mA, term, rew


class TierBAdapter:
    """Wraps FastCBTCEnv into GameAdapter."""

    def __init__(self, cfg: Optional[ScenarioConfig] = None) -> None:
        self.cfg = cfg if cfg is not None else ScenarioConfig()
        self.env = FastCBTCEnv(self.cfg)
        self.T = self.cfg.T
        self.A_D = self.cfg.num_defender_actions
        self.A_A = self.cfg.num_attacker_actions
        self._d_D, self._d_A = self.cfg.structural_support_bounds()
        self._def_D, self._def_A = self.cfg.default_support_bounds()
        self._mask_cache_D: Dict[int, List[bool]] = {}
        self._mask_cache_A: Dict[int, List[bool]] = {}

    def d_sw(self, player: str, hist: Tuple[int, ...], action: int, depth: int) -> int:
        if player == "A":
            return self._d_A
        return self._d_D

    def default_d_sw(self, player: str) -> int:
        return self._def_D if player == "D" else self._def_A

    def global_state_bound(self, player: str) -> int:
        if player == "D":
            return min(10_000_000, max(50_000, (self._d_D * self.A_D) ** max(1, self.T - 1)))
        return min(1_000_000, max(10_000, (self._d_A * self.A_A) ** max(1, self.T - 1)))

    def _get_mask_D(self, bm: int) -> List[bool]:
        m = self._mask_cache_D.get(bm)
        if m is None:
            m = [bool((bm >> a) & 1) for a in range(self.A_D)]
            self._mask_cache_D[bm] = m
        return m

    def _get_mask_A(self, bm: int) -> List[bool]:
        m = self._mask_cache_A.get(bm)
        if m is None:
            m = [bool((bm >> a) & 1) for a in range(self.A_A)]
            self._mask_cache_A[bm] = m
        return m

    def reset(self, ep_seed: int) -> Tuple[int, int, List[bool], List[bool]]:
        oD, oA, bmD, bmA = self.env.reset(ep_seed)
        return oD, oA, self._get_mask_D(bmD), self._get_mask_A(bmA)

    def step(self, a_D: int, a_A: int) -> Tuple[int, int, List[bool], List[bool], bool, float]:
        oD, oA, bmD, bmA, term, rew = self.env.step(a_D, a_A)
        return oD, oA, self._get_mask_D(bmD), self._get_mask_A(bmA), term, rew


@dataclass
class ORLCConfig:
    delta: float = 0.025
    eta: float = 0.05               # stopping target for certificate width (v_hi - v_lo <= eta)
    max_episodes: int = 50_000      # per-call episode cap n_r
    update_every: int = 64          # recompute backward induction every K episodes for speed
    # Ablation switches
    use_global_bonus: bool = False  # A1: S = S_bar
    use_default_d_sw: bool = False  # A2: d_sw = D^+_k
    # Optional §7 tightenings (off by default to match original paper)
    zero_det_radius: bool = False
    use_bernstein_terminal: bool = False
    reward_range: Tuple[float, float] = (0.0, 1.0)
    assert_support: bool = True
    seed: int = 0


@dataclass
class ORLCResult:
    player: str
    policy: TabularPolicy
    v_lo: float          # lower bound on V(policy, opp) in player's maximization space [0, 1]
    v_hi: float          # upper bound on V*(opp) in player's maximization space [0, 1]
    width: float         # v_hi - v_lo
    episodes_used: int
    stop_reason: str     # "certified" or "budget_cap"
    num_histories: int
    max_observed_support: int
    # Also expose normalized loss bounds directly for convenience:
    # For A: loss_lo = v_lo, loss_hi = v_hi
    # For D: loss_lo = 1 - v_hi (lower bound on min loss L*_D), loss_hi = 1 - v_lo
    loss_lo: float = 0.0
    loss_hi: float = 1.0
    visit_counts: Optional[Dict] = None


def weissman_radius(d_sw: int, N: int, z: int, delta: float, zero_det: bool = False) -> float:
    """Section IV-B local transition confidence radius for V in [0, 1]."""
    if N <= 0:
        return 1.0
    if zero_det and d_sw <= 1:
        return 0.0
    # alpha_{z, N} = 36 * delta / (pi^4 * z^2 * N^2) (CBTC_FSP_CN.md Section IV-B)
    log_inv_alpha = math.log(PI4_OVER_36 / max(delta, 1e-30)) + 2.0 * math.log(float(z)) + 2.0 * math.log(float(N))
    val = (float(d_sw) * LN2 + log_inv_alpha) / (2.0 * float(N))
    return min(1.0, math.sqrt(max(0.0, val)))


def terminal_radius(
    N: int,
    z: int,
    delta: float,
    emp_var: float = 0.0,
    use_bernstein: bool = False,
    r_span: float = 1.0,
) -> float:
    """Confidence radius for bounded terminal return in [r_lo, r_hi] (d_sw=1 per Section IV-B)."""
    if N <= 0:
        return r_span
    log_inv_alpha = math.log(PI4_OVER_36 / max(delta, 1e-30)) + 2.0 * math.log(float(z)) + 2.0 * math.log(float(N))
    if use_bernstein and N >= 2:
        log_term = math.log(3.0) + log_inv_alpha
        b = math.sqrt(2.0 * max(0.0, emp_var) * log_term / float(N)) + (3.0 * r_span * log_term) / float(N)
        return min(r_span, b)
    b = r_span * math.sqrt((LN2 + log_inv_alpha) / (2.0 * float(N)))
    return min(r_span, b)


def run_orlc_best_response(
    adapter: GameAdapter,
    player: str,
    opponent_policy: TabularPolicy | Callable[[Tuple[int, ...], List[bool], float], int],
    cfg: ORLCConfig,
    seed_offset: int = 0,
) -> ORLCResult:
    """Run local-support ORLC to compute an eta-certified best response for `player` ('A' or 'D').

    Both players are solved in their own maximization reward space u_k in [0, 1]:
      - player == 'A': u_A = R = J / J_max (attacker maximizes loss)
      - player == 'D': u_D = 1 - R = 1 - J / J_max (defender maximizes 1 - loss)
    """
    assert player in ("A", "D")
    T = adapter.T
    n_act = adapter.A_A if player == "A" else adapter.A_D
    loss_lo_bound, loss_hi_bound = cfg.reward_range
    if player == "A":
        r_lo, r_hi = loss_lo_bound, loss_hi_bound
    else:
        # Defender maximizes u_D = 1 - R, so R in [loss_lo, loss_hi] => u_D in [1 - loss_hi, 1 - loss_lo]
        r_lo, r_hi = 1.0 - loss_hi_bound, 1.0 - loss_lo_bound
    r_span = max(1e-9, r_hi - r_lo)

    # Opponent sampling helper
    is_tabular_opp = isinstance(opponent_policy, TabularPolicy)

    def sample_opp(h_opp: Tuple[int, ...], m_opp: List[bool], u: float) -> int:
        if is_tabular_opp:
            return opponent_policy.sample(h_opp, m_opp, u)
        return opponent_policy(h_opp, m_opp, u)

    # Sparse tree data structures indexed by player's history tuple h
    # Each history h has:
    #   depth_of[h] in 0..T-1
    #   acts_of[h]: list of feasible actions
    #   N_sa[(h, a)]: visit count
    #   z_sa[(h, a)]: unique discovery index >= 1
    #   trans[(h, a)]: dict[next_h -> count]  (for depth < T-1)
    #   rew_sum[(h, a)], rew_sq[(h, a)]: sum and sum-of-squares of terminal reward u_k (for depth == T-1)
    #   Q_hi[(h, a)], Q_lo[(h, a)], V_hi[h], V_lo[h], pi_act[h]
    by_depth: List[List[Tuple[int, ...]]] = [[] for _ in range(T)]
    acts_of: Dict[Tuple[int, ...], List[int]] = {}
    N_sa: Dict[Tuple[Tuple[int, ...], int], int] = {}
    z_sa: Dict[Tuple[Tuple[int, ...], int], int] = {}
    dsw_sa: Dict[Tuple[Tuple[int, ...], int], int] = {}
    trans: Dict[Tuple[Tuple[int, ...], int], Dict[Tuple[int, ...], int]] = {}
    rew_sum: Dict[Tuple[Tuple[int, ...], int], float] = {}
    rew_sq: Dict[Tuple[Tuple[int, ...], int], float] = {}

    V_hi: Dict[Tuple[int, ...], float] = {}
    V_lo: Dict[Tuple[int, ...], float] = {}
    Q_hi: Dict[Tuple[Tuple[int, ...], int], float] = {}
    Q_lo: Dict[Tuple[Tuple[int, ...], int], float] = {}
    pi_act: Dict[Tuple[int, ...], int] = {}

    next_z = 0
    max_obs_supp = 0
    root_h: Optional[Tuple[int, ...]] = None

    def ensure_node(h: Tuple[int, ...], mask: List[bool], depth: int) -> None:
        nonlocal next_z
        if h in acts_of:
            return
        acts = [a for a, ok in enumerate(mask) if ok]
        acts_of[h] = acts
        by_depth[depth].append(h)
        V_hi[h] = r_hi
        V_lo[h] = r_lo
        pi_act[h] = acts[0]
        for a in acts:
            key = (h, a)
            next_z += 1
            z_sa[key] = next_z
            N_sa[key] = 0
            Q_hi[key] = r_hi
            Q_lo[key] = r_lo
            if cfg.use_global_bonus:
                d_val = adapter.global_state_bound(player)
            elif cfg.use_default_d_sw:
                d_val = adapter.default_d_sw(player)
            else:
                d_val = adapter.d_sw(player, h, a, depth)
            dsw_sa[key] = d_val
            if depth < T - 1:
                trans[key] = {}
            else:
                rew_sum[key] = 0.0
                rew_sq[key] = 0.0

    def backward_induction() -> None:
        for depth in range(T - 1, -1, -1):
            is_term = (depth == T - 1)
            for h in by_depth[depth]:
                best_hi = -1e18
                best_a = acts_of[h][0]
                best_lo_for_a = r_lo
                for a in acts_of[h]:
                    key = (h, a)
                    n_cnt = N_sa[key]
                    if n_cnt == 0:
                        q_h = r_hi
                        q_l = r_lo
                    elif is_term:
                        mean_r = rew_sum[key] / float(n_cnt)
                        emp_var = max(0.0, rew_sq[key] / float(n_cnt) - mean_r * mean_r)
                        rad = terminal_radius(
                            n_cnt, z_sa[key], cfg.delta,
                            emp_var=emp_var,
                            use_bernstein=cfg.use_bernstein_terminal,
                            r_span=r_span,
                        )
                        q_h = min(r_hi, mean_r + rad)
                        q_l = max(r_lo, mean_r - rad)
                    else:
                        inv_n = 1.0 / float(n_cnt)
                        ev_hi = 0.0
                        ev_lo = 0.0
                        for nh, cnt in trans[key].items():
                            p_hat = cnt * inv_n
                            ev_hi += p_hat * V_hi[nh]
                            ev_lo += p_hat * V_lo[nh]
                        rad = r_span * weissman_radius(
                            dsw_sa[key], n_cnt, z_sa[key], cfg.delta, zero_det=cfg.zero_det_radius
                        )
                        q_h = min(r_hi, ev_hi + rad)
                        q_l = max(r_lo, ev_lo - rad)

                    Q_hi[key] = q_h
                    Q_lo[key] = q_l
                    # Optimistic tie-breaking: prefer higher Q_hi, then wider uncertainty (q_h - q_l)
                    if q_h > best_hi + 1e-12 or (abs(q_h - best_hi) <= 1e-12 and (q_h - q_l) > (best_hi - best_lo_for_a)):
                        best_hi = q_h
                        best_a = a
                        best_lo_for_a = q_l

                V_hi[h] = best_hi
                V_lo[h] = best_lo_for_a
                pi_act[h] = best_a

    rng = np.random.default_rng(cfg.seed + seed_offset)
    stop_reason = "budget_cap"
    ep_used = 0

    for ep in range(1, cfg.max_episodes + 1):
        ep_seed = int(rng.integers(0, (1 << 62) - 1))
        oD, oA, mD, mA = adapter.reset(ep_seed)
        hD: Tuple[int, ...] = (oD,)
        hA: Tuple[int, ...] = (oA,)

        if player == "A":
            ensure_node(hA, mA, 0)
            if root_h is None:
                root_h = hA
        else:
            ensure_node(hD, mD, 0)
            if root_h is None:
                root_h = hD

        traj_keys: List[Tuple[Tuple[int, ...], int, int]] = []  # (h, a, depth)

        for depth in range(T):
            u_opp = float(rng.random())
            if player == "A":
                aA = pi_act[hA]
                aD = sample_opp(hD, mD, u_opp)
                cur_h = hA
                cur_a = aA
            else:
                aD = pi_act[hD]
                aA = sample_opp(hA, mA, u_opp)
                cur_h = hD
                cur_a = aD

            noD, noA, nmD, nmA, term, rew_norm = adapter.step(aD, aA)
            key = (cur_h, cur_a)
            N_sa[key] += 1
            traj_keys.append((cur_h, cur_a, depth))

            if not term:
                nhD = hD + (aD, noD)
                nhA = hA + (aA, noA)
                nxt_h = nhA if player == "A" else nhD
                nxt_m = nmA if player == "A" else nmD
                ensure_node(nxt_h, nxt_m, depth + 1)
                td = trans[key]
                td[nxt_h] = td.get(nxt_h, 0) + 1
                n_supp = len(td)
                if n_supp > max_obs_supp:
                    max_obs_supp = n_supp
                if cfg.assert_support and not cfg.use_global_bonus and not cfg.use_default_d_sw:
                    if n_supp > dsw_sa[key]:
                        raise AssertionError(
                            f"Structural support bound violated for player {player} at depth {depth}: "
                            f"observed {n_supp} > d_sw={dsw_sa[key]}"
                        )
                hD, hA, mD, mA = nhD, nhA, nmD, nmA
            else:
                # Terminal reward in player's maximization space
                u_rew = rew_norm if player == "A" else (1.0 - rew_norm)
                if not r_lo - 1e-12 <= u_rew <= r_hi + 1e-12:
                    raise ValueError("observed terminal reward outside certified range")
                # Allow only floating point roundoff at the boundaries.
                if u_rew < r_lo:
                    u_rew = r_lo
                elif u_rew > r_hi:
                    u_rew = r_hi
                rew_sum[key] += u_rew
                rew_sq[key] += u_rew * u_rew

        ep_used = ep

        # Local fast update along visited trajectory every episode, full check every update_every episodes
        # Doing a quick local backup along traj_keys keeps pi_act immediately responsive!
        for depth_idx in range(len(traj_keys) - 1, -1, -1):
            h, a, d = traj_keys[depth_idx]
            key = (h, a)
            n_cnt = N_sa[key]
            if d == T - 1:
                mean_r = rew_sum[key] / float(n_cnt)
                emp_var = max(0.0, rew_sq[key] / float(n_cnt) - mean_r * mean_r)
                rad = terminal_radius(
                    n_cnt, z_sa[key], cfg.delta,
                    emp_var=emp_var,
                    use_bernstein=cfg.use_bernstein_terminal,
                    r_span=r_span,
                )
                Q_hi[key] = min(r_hi, mean_r + rad)
                Q_lo[key] = max(r_lo, mean_r - rad)
            else:
                inv_n = 1.0 / float(n_cnt)
                ev_hi = 0.0
                ev_lo = 0.0
                for nh, cnt in trans[key].items():
                    p_hat = cnt * inv_n
                    ev_hi += p_hat * V_hi[nh]
                    ev_lo += p_hat * V_lo[nh]
                rad = r_span * weissman_radius(
                    dsw_sa[key], n_cnt, z_sa[key], cfg.delta, zero_det=cfg.zero_det_radius
                )
                Q_hi[key] = min(r_hi, ev_hi + rad)
                Q_lo[key] = max(r_lo, ev_lo - rad)

            # Recompute node's V_hi, V_lo, pi_act
            best_hi = -1e18
            best_a = acts_of[h][0]
            best_lo_for_a = r_lo
            for cand_a in acts_of[h]:
                ck = (h, cand_a)
                qh = Q_hi[ck]
                ql = Q_lo[ck]
                if qh > best_hi + 1e-12 or (abs(qh - best_hi) <= 1e-12 and (qh - ql) > (best_hi - best_lo_for_a)):
                    best_hi = qh
                    best_a = cand_a
                    best_lo_for_a = ql
            V_hi[h] = best_hi
            V_lo[h] = best_lo_for_a
            pi_act[h] = best_a

        if ep % cfg.update_every == 0 or ep == cfg.max_episodes:
            if root_h is not None and (V_hi[root_h] - V_lo[root_h]) <= cfg.eta:
                stop_reason = "certified"
                break

    # Final full backward induction to ensure exact consistency across entire tree
    backward_induction()
    assert root_h is not None
    v_hi = float(V_hi[root_h])
    v_lo = float(V_lo[root_h])

    pol = TabularPolicy(n_act)
    for h, a in pi_act.items():
        pol.set_deterministic(h, a)

    if player == "A":
        loss_lo, loss_hi = v_lo, v_hi
    else:
        loss_lo, loss_hi = 1.0 - v_hi, 1.0 - v_lo

    return ORLCResult(
        player=player,
        visit_counts=dict(N_sa),
        policy=pol,
        v_lo=v_lo,
        v_hi=v_hi,
        width=max(0.0, v_hi - v_lo),
        episodes_used=ep_used,
        stop_reason=stop_reason,
        num_histories=len(acts_of),
        max_observed_support=max_obs_supp,
        loss_lo=loss_lo,
        loss_hi=loss_hi,
    )
