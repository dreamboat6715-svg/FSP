"""Compact observation encoding, history hashing, policy containers, and support verification.

Implements §1.4 and §1.5 of experiment_design.md:
- Defender observation q_D -> compact integer ID
- Attacker observation q_A -> compact integer ID
- Exact structural support bound d_sw(h, a) computation & runtime assertion tracker (§6 WARNING)
- Tabular behavioral policy representation with fallback to uniform policy xi_k on unvisited histories
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .config import ScenarioConfig


def encode_obs_D(obs_D: Tuple, cfg: ScenarioConfig) -> int:
    """Bijectively encode Defender observation tuple (anom_flags, phases, job_stat, last_res) -> int."""
    anom_flags, phases, job_stat, last_res = obs_D
    code = 0
    for a in anom_flags:
        code = code * cfg.anom_levels + int(a)
    for p in phases:
        code = code * 4 + int(p)
    code = code * 3 + int(job_stat)
    code = code * 4 + int(last_res)
    return code


def decode_obs_D(code: int, cfg: ScenarioConfig) -> Tuple:
    """Inverse of encode_obs_D."""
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
    return (tuple(anoms), tuple(phases), job_stat, last_res)


def encode_obs_A(obs_A: Tuple, cfg: ScenarioConfig) -> int:
    """Bijectively encode Attacker observation tuple (q_beta,) -> int."""
    return int(obs_A[0])


def mask_to_bitmask(mask: Sequence[bool]) -> int:
    bm = 0
    for i, ok in enumerate(mask):
        if ok:
            bm |= (1 << i)
    return bm


def bitmask_to_actions(bm: int, n_actions: int) -> List[int]:
    return [a for a in range(n_actions) if (bm >> a) & 1]


def structural_d_sw_defender(cfg: ScenarioConfig, job_returning_next_slot: Optional[bool] = None) -> int:
    """Provable structural support bound d^D_sw (§1.5).

    Given (h_D, a_D):
      - Phases, job status, tokens, and action mask at t_{n+1} are deterministic
        functions of (h_D, a_D, returned_result).
      - Random components at t_{n+1} are solely:
          (1) M link anomaly flags (anom_levels ** M)
          (2) Returning verification result in {normal, alert, invalid} (3 outcomes)
              if a job is scheduled to return in (t_n, t_{n+1}], else 1 outcome (RES_NONE).
    """
    anom_space = cfg.anom_levels ** cfg.num_links
    if job_returning_next_slot is False:
        return anom_space
    return anom_space * 3


def structural_d_sw_attacker(cfg: ScenarioConfig, action_was_idle: Optional[bool] = None) -> int:
    """Provable structural support bound d^A_sw (§1.5).

    Given (h_A, a_A):
      - If attacker was idle in slot n (no active link probed), beta = 0 deterministically -> d^A_sw = 1.
      - Otherwise beta is quantized into beta_bins bins -> d^A_sw <= beta_bins (1 if beta hidden).
    """
    if not cfg.mechanisms.attacker_observes_beta:
        return 1
    if cfg.mechanisms.unquantized_beta:
        return 101
    if action_was_idle is True:
        return 1
    return cfg.beta_bins


class SupportTracker:
    """Runtime sanity checker asserting observed successor count <= d_sw for every (h, a) (§6 WARNING)."""

    def __init__(self, d_sw_D: int, d_sw_A: int) -> None:
        self.d_sw_D = d_sw_D
        self.d_sw_A = d_sw_A
        self.succ_D: Dict[Tuple, Set[int]] = defaultdict(set)
        self.succ_A: Dict[Tuple, Set[int]] = defaultdict(set)

    def record_D(self, hist_key: Tuple, action: int, next_obs_code: int) -> None:
        s = self.succ_D[(hist_key, action)]
        s.add(next_obs_code)
        if len(s) > self.d_sw_D:
            raise AssertionError(
                f"Defender structural support violated at {(hist_key, action)}: "
                f"observed {len(s)} > d_sw_D={self.d_sw_D}"
            )

    def record_A(self, hist_key: Tuple, action: int, next_obs_code: int) -> None:
        s = self.succ_A[(hist_key, action)]
        s.add(next_obs_code)
        if len(s) > self.d_sw_A:
            raise AssertionError(
                f"Attacker structural support violated at {(hist_key, action)}: "
                f"observed {len(s)} > d_sw_A={self.d_sw_A}"
            )

    def max_observed(self) -> Tuple[int, int]:
        max_D = max((len(v) for v in self.succ_D.values()), default=0)
        max_A = max((len(v) for v in self.succ_A.values()), default=0)
        return max_D, max_A


class TabularPolicy:
    """Behavioral policy mapping integer-encoded history tuples -> action probability vectors.

    Falls back to the uniform feasible policy xi_k on unvisited histories and tracks
    online fallback rate for certificate diagnostics (§3).
    """

    def __init__(self, n_actions: int, table: Optional[Dict[Tuple[int, ...], np.ndarray]] = None) -> None:
        self.n_actions = n_actions
        self.table: Dict[Tuple[int, ...], np.ndarray] = table if table is not None else {}
        self.total_queries = 0
        self.fallback_queries = 0

    def reset_stats(self) -> None:
        self.total_queries = 0
        self.fallback_queries = 0

    @property
    def fallback_rate(self) -> float:
        return self.fallback_queries / self.total_queries if self.total_queries > 0 else 0.0

    def action_probs(self, hist_key: Tuple[int, ...], mask: Sequence[bool]) -> np.ndarray:
        self.total_queries += 1
        probs = self.table.get(hist_key)
        if probs is None:
            self.fallback_queries += 1
            out = np.array([1.0 if ok else 0.0 for ok in mask], dtype=np.float64)
            s = out.sum()
            if s > 0.0:
                out /= s
            else:
                out[0] = 1.0
            return out
        # Mask defensively in case of floating-point noise
        masked = probs * np.asarray(mask, dtype=np.float64)
        s = masked.sum()
        if s <= 1e-12:
            self.fallback_queries += 1
            out = np.array([1.0 if ok else 0.0 for ok in mask], dtype=np.float64)
            out /= max(out.sum(), 1.0)
            return out
        return masked / s

    def sample(self, hist_key: Tuple[int, ...], mask: Sequence[bool], u: float) -> int:
        probs = self.action_probs(hist_key, mask)
        cdf = 0.0
        last_valid = 0
        for a in range(self.n_actions):
            if mask[a]:
                last_valid = a
                cdf += probs[a]
                if u < cdf:
                    return a
        return last_valid

    def set_deterministic(self, hist_key: Tuple[int, ...], action: int) -> None:
        p = np.zeros(self.n_actions, dtype=np.float64)
        p[action] = 1.0
        self.table[hist_key] = p

    def set_probs(self, hist_key: Tuple[int, ...], probs: np.ndarray) -> None:
        self.table[hist_key] = np.asarray(probs, dtype=np.float64)

    def copy(self) -> "TabularPolicy":
        return TabularPolicy(
            n_actions=self.n_actions,
            table={k: v.copy() for k, v in self.table.items()},
        )
