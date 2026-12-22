"""Small deterministic regression checks for the E2/E4 confidence calculation."""

import math

import numpy as np
import pytest

from cbtc_fsp.config import canonical_config
from cbtc_fsp.fast_orlc import (
    OPP_UNIFORM, _nb_terminal_rad, _nb_weissman_rad,
    compile_policy_to_trie, nb_run_orlc_tier_b,
)
from cbtc_fsp.fast_sim import FastCBTCEnv, pack_params
from cbtc_fsp.orlc import terminal_radius


def _call(cfg, *, side=0, budget=256, cap=2048, edges=4096, zero=1,
          a1=0, a2=0, lower=.75, upper=1., trace=None):
    other_actions = cfg.num_defender_actions if side else cfg.num_attacker_actions
    empty = compile_policy_to_trie(None, other_actions)
    return nb_run_orlc_tier_b(
        side, budget, .05, .0, 804, *pack_params(cfg), OPP_UNIFORM,
        empty.edge_start, empty.edge_end, empty.edge_key, empty.edge_dst,
        empty.root_obs_key, empty.root_nid, empty.probs, empty.has_probs,
        np.zeros((cfg.num_links, cfg.anom_levels)), np.zeros(5),
        a1, a2, 1_000_000, cfg.default_support_bounds()[1 if side else 0],
        lower, upper, zero, cap, edges, *(trace or ()),
    )


def test_terminal_hoeffding_anytime():
    # Distinct transition and terminal pairs are assigned disjoint discovery
    # indices, so no second union bound over the two types is needed.
    delta = .05 / 11
    for z in (1, 17, 100_000):
        for n in (1, 2, 1000, 1_400_000):
            alpha = 36 * delta / (math.pi ** 4 * z ** 2 * n ** 2)
            expected = .25 * min(1., math.sqrt(math.log(2. / alpha) / (2 * n)))
            actual = _nb_terminal_rad(n, z, delta, .25)
            assert actual > 0
            assert actual == pytest.approx(expected, rel=1e-12)
            assert actual == pytest.approx(terminal_radius(n, z, delta, r_span=.25))
            assert _nb_weissman_rad(1, n, z, delta, 1) == 0
            assert _nb_weissman_rad(2, n, z, delta, 1) > 0


def test_one_history_can_have_many_terminal_rewards():
    cfg = canonical_config()
    env = FastCBTCEnv(cfg)
    groups = {}
    for seed in range(1000):
        obs = env.reset(seed)
        hist = []
        for _ in range(cfg.T):
            hist.append((int(obs[1]), int(obs[3])))
            obs = env.step(0, 0)
        assert obs[4]
        groups.setdefault(tuple(hist), set()).add(float(obs[-1]))
    assert len(groups) == 1 and len(next(iter(groups.values()))) > 1


@pytest.mark.parametrize("side", [0, 1])
def test_one_transition_free_stage_keeps_scalar_uncertainty(side):
    # T=1 eliminates all transition noise. At N=1, clipping the Hoeffding
    # interval to the declared range must still leave that entire range.
    cfg = canonical_config().scaled_for_horizon(1)
    cfg.attack_slots = 0
    a = _call(cfg, side=side, budget=1, zero=1)
    b = _call(cfg, side=side, budget=1, zero=0)
    lo, hi = (.75, 1.) if side else (0., .25)
    assert a[4:7] == pytest.approx((lo, hi, hi))
    assert a[4:7] == b[4:7]


def test_trace_does_not_change_outputs_and_ablations_are_bounded():
    cfg = canonical_config()
    for side in (0, 1):
        original = _call(cfg, side=side)
        obs = np.full((256, cfg.T), -1, dtype=np.int64)
        act = obs.copy()
        traced = _call(cfg, side=side, trace=(obs, act))
        assert (obs >= 0).all() and (act >= 0).all()
        for x, y in zip(original, traced):
            np.testing.assert_equal(x, y)
        for a1, a2 in [(1, 0), (0, 1)]:
            result = _call(cfg, side=side, a1=a1, a2=a2)
            low, high = (.75, 1.) if side else (0., .25)
            assert low <= result[4] <= result[6] <= result[5] <= high


def test_invalid_bounds_and_tree_truncation_fail_closed():
    cfg = canonical_config()
    with pytest.raises(ValueError, match="capacity exhausted"):
        _call(cfg, cap=1)
    with pytest.raises(ValueError, match="capacity exhausted"):
        _call(cfg, edges=1)
    with pytest.raises(ValueError, match="outside predeclared range"):
        _call(cfg, lower=.01, upper=.02)
    with pytest.raises(ValueError, match="Invalid confidence"):
        _call(cfg, lower=.9, upper=.1)
    with pytest.raises(ValueError, match="trace_obs"):
        _call(cfg, trace=(np.zeros((10,5),np.int64), np.zeros((256,5),np.int64)))
