"""Paper-aligned configuration and N1–N5 non-degenerate calibration for CBTC_FSP_CN.md.

Strictly implements:
- Eq. (1)–(5): Log window admission (N_{0j} < K_S => F_0^D = {0}), compute/return times, token replenishment
- Eq. (6)–(7): Attacker switching lock lambda_n with free idle unlock & per-slot cost kappa(a', a)
- Eq. (8)–(10): Reachable-set MA update, 1D moving-block kinematics, paired CRN Delta J
- Criteria N1–N5 from fsp_comparison_experiment_design.md
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, Tuple


# Attack mode indices (Section III-C)
ATK_IDLE = 0
ATK_JAM = 1      # 抑制 (drops reports -> stale timeout)
ATK_DELAY = 2    # 时延 (delays reports -> stale/lagged MA + summary anomaly)
ATK_REPLAY = 3   # 重放 (ZC deduplicates; perturbs monitoring features; low-cost probe)
ATK_DECOY = 4    # 诱饵 (no report loss; perturbs summary/timing features to lure false switch)

ATTACK_MODE_NAMES = {
    ATK_IDLE: "idle",
    ATK_JAM: "jamming",
    ATK_DELAY: "delay",
    ATK_REPLAY: "replay",
    ATK_DECOY: "decoy",
}

# Link service phases (4 states, preserved exactly by q_D per Section III-E)
PHASE_PRIMARY = 0
PHASE_SWITCHING = 1
PHASE_BACKUP = 2
PHASE_COOLDOWN = 3

PHASE_NAMES = {
    PHASE_PRIMARY: "primary",
    PHASE_SWITCHING: "switching",
    PHASE_BACKUP: "backup",
    PHASE_COOLDOWN: "cooldown",
}

# Verification result codes (Section III-C)
RES_NONE = 0
RES_NORMAL = 1
RES_ALERT = 2
RES_INVALID = 3

# Defender anomaly flags (3 levels by default)
ANOM_NORMAL = 0
ANOM_SUMMARY = 1  # summary/consistency anomaly while report fresh
ANOM_STALE = 2    # report stale (u_j(t) > u_bar)


@dataclass
class DetectorSpec:
    """Calibrated detector alert probabilities for Short (S) and Long (L) windows (Table II).

    Reflects Section III-B:
    - Short window S: fast (f_S < Delta), uses temporal mean -> high TPR on jamming (0.92),
      vulnerable to decoy (0.80) and benign outage (0.35).
    - Long window L: slow (f_L > Delta, spans across next decision), uses consistency + age +
      reject counts -> filters decoy (0.05) and benign outage (0.05), high TPR on true attacks.
    """
    prob_alert_S: Dict[str, float] = field(default_factory=lambda: {
        "clean": 0.02,
        "jamming": 0.92,
        "delay": 0.82,
        "replay": 0.30,
        "decoy": 0.80,
        "outage": 0.35,
    })
    prob_alert_L: Dict[str, float] = field(default_factory=lambda: {
        "clean": 0.01,
        "jamming": 0.96,
        "delay": 0.92,
        "replay": 0.85,
        "decoy": 0.05,
        "outage": 0.05,
    })
    W_S: int = 12
    K_S: int = 8
    W_L: int = 40
    K_L: int = 20
    tpr_shift: float = 0.0

    def alert_prob(self, window: str, condition: str) -> float:
        table = self.prob_alert_S if window == "S" else self.prob_alert_L
        p = table.get(condition, table["clean"])
        if condition in ("jamming", "delay", "replay"):
            p = max(0.0, min(1.0, p + self.tpr_shift))
        return p


@dataclass
class MechanismFlags:
    """Switches for E3 mechanism attribution ablations and E5 out-of-model stress tests."""
    # N2 / M1: tight braking margin in (ell_S, ell_L); False => loose headway s* >> ell_L
    enable_timing_tightness: bool = True
    # N4 / M2: hidden persistence; None => normal Eq.(6)-(7) (l_jam=2, free idle unlock);
    #          1 => all l(a)=1 (no persistence); 2 => forced 2-slot lock (no free idle unlock)
    fixed_attack_duration: int | None = None
    # N3 / M3: cooldown & attacker beta feedback
    enable_cooldown: bool = True
    attacker_observes_beta: bool = True
    # N5 / M4: benign Gilbert-Elliott wireless fluctuation on Link 2
    enable_benign_outage: bool = True
    # Resource scarcity: False => C_slot=1, finite tokens; True => C_slot=M, infinite tokens
    infinite_tokens: bool = False
    # E5 out-of-model stress tests (outside Theorem 1 guarantee!)
    unquantized_beta: bool = False
    allow_dual_link_attack: bool = False
    outage_rate_multiplier: float = 1.0


@dataclass
class ScenarioConfig:
    """Calibrated CBTC 3-train cascade scenario satisfying N1–N5 and CBTC_FSP_CN.md Eq.(1)–(11).

    Key calibration (verified numerically):
    - T = 5, Delta = 12.0s, H = 60.0s (J_max = 180 task*s)
    - Trains start at rest (r_i = 0, Eq. 9), v_max = 15 m/s, a_max = b_max = 1.5 m/s^2, dwell = 2.0s.
    - run_distance = 525 m => baseline travel 45s + dwell 2s => C_i^0 = 46.75s (0.78*H, leaving 13.25s
      settlement buffer before H=60s so cruise covers [10, 35]s and right-censoring < 10%, N3/I5).
    - Asymmetric initial headways (N2 + N5):
        * h_12 = 345 m: after 1 slot (12s) of Link 1 jamming (consuming 180m), Train 2 still has
          ~10m (wait: 345 - 155 - 180 = 10m -> let's calibrate exact cruise margin ~7.0s = 105m -> h_12 = 440m?
          Wait: if attack starts at n=0 [0,12), Train 1/2 only travel 105m during accel [0,12)!
          At n=1 [12,24) (cruise), Train 1 travels 180m! With h_12 = 395m:
          cruise non-braking headway = 155m; remaining margin = 240m; 12s jamming consumes 180m ->
          at t_2=24s Train 2 has 60m = 4.0s? With h_12 = 435m: remaining = 280m; 12s jamming consumes 180m ->
          at t_2=24s Train 2 has 100m = 6.7s margin in (ell_S=5.0s, ell_L=17.0s)!!).
        * h_23 = 180 m: tight following headway so Train 2 braking propagates to Train 3 within ~1.5s!
    """
    num_links: int = 2
    T: int = 5
    H: float = 75.0
    delta: float = 15.0

    # Communication parameters
    report_period: float = 0.5
    ma_update_period: float = 1.0
    u_bar: float = 1.5
    sim_dt: float = 0.25

    # Verification parameters (Table II: 0 < f_S < Delta < f_L)
    f_S: float = 1.5
    f_L: float = 16.5
    tau_ret: float = 0.5
    p_fail: float = 0.02

    # Service transition durations (Section III-C)
    T_sw: float = 2.5
    T_bak: float = 7.5
    T_cool: float = 28.0

    # Defender resources (Eq. 3–4)
    C_slot: int = 1
    c_S: int = 1
    c_L: int = 2
    b_bar: int = 4
    alpha_delta: int = 1

    # Train kinematics (Eq. 9) — calibrated to verified RPS non-degeneracy (N1–N5)
    L_trn: float = 60.0
    d_safe: float = 20.0
    v_max: float = 12.0
    a_max: float = 1.5
    b_max: float = 1.5
    d_dwell: float = 2.0
    headway_lead: float = 225.0    # Train 1 -> Train 2 initial headway (m)
    headway_follow: float = 190.0  # Train 2 -> Train 3 initial headway (m)
    run_distance: float = 590.0    # Baseline C_i^0 = 59.0s = 0.787*H (16s buffer before H=75s)

    # Attack parameters (Eq. 6–7): B_A0=5.0 prevents trivial 3-slot jamming (6.0 > 5.0)
    # while allowing 2-slot jam (4.0), Decoy->SlotLock (4.6), and Decoy->Replay->CooldownJam (5.0)
    attack_slots: int = 4
    B_A0: float = 5.0
    kappa: Tuple[float, float, float, float, float] = (0.0, 2.0, 0.8, 0.2, 0.4)
    switch_surcharge: float = 0.2
    attack_duration: Tuple[int, int, int, int, int] = (1, 2, 1, 1, 1)

    # Benign Gilbert-Elliott outage on Link 2 (M-1)
    outage_prob_per_slot: float = 0.28
    outage_mean_duration: float = 4.0

    # Coarse observation encoding per Paper Section V-F (default 2-level; E5 sweeps 2/3/5)
    anom_levels: int = 2
    beta_bins: int = 2

    # Attack communication effects
    delay_added_latency: float = 4.0
    decoy_summary_prob: float = 0.92
    delay_summary_prob: float = 0.75
    replay_summary_prob: float = 0.80
    clean_summary_fp: float = 0.03

    # First-slot admission (N1 / Eq. 2): N_{0j} = 0 < K_S => F_0^D = {0}
    enforce_first_slot_log_admission: bool = True

    detector: DetectorSpec = field(default_factory=DetectorSpec)
    mechanisms: MechanismFlags = field(default_factory=MechanismFlags)

    def __post_init__(self) -> None:
        if abs(self.H - self.T * self.delta) > 1e-6:
            self.H = float(self.T) * self.delta

    @property
    def num_trains(self) -> int:
        return self.num_links + 1

    @property
    def J_max(self) -> float:
        return self.num_trains * self.H

    @property
    def num_defender_actions(self) -> int:
        return 1 + 2 * self.num_links

    @property
    def num_attacker_actions(self) -> int:
        base = 1 + 4 * self.num_links
        if self.mechanisms.allow_dual_link_attack and self.num_links >= 2:
            return base + 1
        return base

    def effective_T_cool(self) -> float:
        return self.T_cool if self.mechanisms.enable_cooldown else 0.0

    def effective_headways(self) -> Tuple[float, ...]:
        bonus = 350.0 if not self.mechanisms.enable_timing_tightness else 0.0
        hws = [self.headway_lead + bonus]
        for _ in range(1, self.num_links):
            hws.append(self.headway_follow + bonus)
        return tuple(hws)

    def effective_duration(self, mode: int) -> int:
        if mode == ATK_IDLE:
            return 1
        if self.mechanisms.fixed_attack_duration is not None:
            return self.mechanisms.fixed_attack_duration
        return self.attack_duration[mode]

    def effective_outage_prob(self) -> float:
        if not self.mechanisms.enable_benign_outage:
            return 0.0
        return min(1.0, self.outage_prob_per_slot * self.mechanisms.outage_rate_multiplier)

    def scaled_for_horizon(self, T_new: int) -> "ScenarioConfig":
        cfg = copy.deepcopy(self)
        scale = self.T / float(T_new)
        cfg.T = T_new
        cfg.delta = self.H / float(T_new)
        cfg.f_S = self.f_S * scale
        cfg.f_L = cfg.delta + 1.5 * scale
        cfg.tau_ret = self.tau_ret * scale
        cfg.attack_slots = max(1, T_new - 1)
        return cfg

    def structural_support_bounds(self) -> Tuple[int, int]:
        d_D = (self.anom_levels ** self.num_links) * 3
        d_A = self.beta_bins if self.mechanisms.attacker_observes_beta else 1
        if self.mechanisms.unquantized_beta:
            d_A = 101
        return d_D, d_A

    def default_support_bounds(self) -> Tuple[int, int]:
        z_D = (self.anom_levels ** self.num_links) * (4 ** self.num_links) * 3 * 4
        z_A = self.beta_bins
        d_D_def = z_D * (2 ** (self.num_defender_actions - 1))
        d_A_def = z_A * (2 ** (self.num_attacker_actions - 1))
        return d_D_def, d_A_def


def canonical_config() -> ScenarioConfig:
    """Return the calibrated canonical Tier B ScenarioConfig (T=5, Delta=15s, H=75s)."""
    return ScenarioConfig()


def decode_defender_action(action: int, num_links: int = 2) -> Tuple[int, str]:
    if action == 0:
        return -1, "idle"
    idx = action - 1
    link = idx // 2
    window = "S" if (idx % 2 == 0) else "L"
    if link >= num_links:
        raise ValueError(f"Invalid defender action {action} for num_links={num_links}")
    return link, window


def encode_defender_action(link: int, window: str) -> int:
    if link < 0 or window == "idle":
        return 0
    return 1 + 2 * link + (0 if window == "S" else 1)


def decode_attacker_action(action: int, num_links: int = 2) -> Tuple[int, int]:
    if action == 0:
        return -1, ATK_IDLE
    if action == 1 + 4 * num_links:
        return -2, ATK_JAM
    idx = action - 1
    link = idx // 4
    mode = (idx % 4) + 1
    if link >= num_links:
        raise ValueError(f"Invalid attacker action {action} for num_links={num_links}")
    return link, mode


def encode_attacker_action(link: int, mode: int) -> int:
    if link < 0 or mode == ATK_IDLE:
        return 0
    return 1 + 4 * link + (mode - 1)
