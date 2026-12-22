"""Keyed random field for Common Random Numbers (CRN).

Matches §3 and §6 of experiment_design.md:
Randomness is keyed by (episode_seed, mechanism_id, object_id, event_seq)
using deterministic SplitMix64 mixing so that comparing two defender policies
under the same episode seed sees identical exogenous channel outages, detector
uniforms, and communication noise regardless of branching order.
"""

from __future__ import annotations

import math

MASK64 = (1 << 64) - 1
INV_2_53 = 1.0 / float(1 << 53)

# Mechanism IDs for keyed CRN
MECH_OUTAGE_OCCUR = 1
MECH_OUTAGE_START = 2
MECH_OUTAGE_DUR = 3
MECH_JOB_FAIL = 4
MECH_DETECTOR_ALERT = 5
MECH_SUMMARY_ANOM = 6
MECH_REPLAY_FREEZE = 7
MECH_POLICY_D = 8
MECH_POLICY_A = 9


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def keyed_u64(episode_seed: int, mech: int, obj: int, seq: int) -> int:
    """Deterministic 64-bit hash of (episode_seed, mech, obj, seq)."""
    h = _splitmix64(episode_seed & MASK64)
    h = _splitmix64(h ^ ((mech & 0xFFFFFFFF) * 0xD6E8FEB86659FD93 & MASK64))
    h = _splitmix64(h ^ ((obj & 0xFFFFFFFF) * 0xA5A3564E27F8862D & MASK64))
    h = _splitmix64(h ^ (seq & MASK64))
    return h


def keyed_uniform(episode_seed: int, mech: int, obj: int, seq: int) -> float:
    """Deterministic U[0, 1) float keyed by (episode_seed, mech, obj, seq)."""
    return (keyed_u64(episode_seed, mech, obj, seq) >> 11) * INV_2_53


def keyed_exponential(episode_seed: int, mech: int, obj: int, seq: int, mean: float) -> float:
    """Deterministic Exp(mean) sample."""
    u = keyed_uniform(episode_seed, mech, obj, seq)
    # Guard against u == 0.0
    if u < 1e-15:
        u = 1e-15
    return -mean * math.log(u)


class KeyedRandomField:
    """Stateful wrapper bound to an episode seed for clean simulator usage."""

    __slots__ = ("seed",)

    def __init__(self, episode_seed: int) -> None:
        self.seed = int(episode_seed)

    def uniform(self, mech: int, obj: int, seq: int) -> float:
        return keyed_uniform(self.seed, mech, obj, seq)

    def bernoulli(self, mech: int, obj: int, seq: int, p: float) -> bool:
        if p <= 0.0:
            return False
        if p >= 1.0:
            return True
        return keyed_uniform(self.seed, mech, obj, seq) < p

    def exponential(self, mech: int, obj: int, seq: int, mean: float) -> float:
        return keyed_exponential(self.seed, mech, obj, seq, mean)
