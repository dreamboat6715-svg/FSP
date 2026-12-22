"""Check replay inclusion, exact realization averaging, and simulator budgets."""
import json
import math

import numpy as np
import pytest

from cbtc_fsp.config import canonical_config
from cbtc_fsp.fair_common import defender_histories
from cbtc_fsp.gamefair import (
    _account, _fit_response, _fqi_state, _ftrl_state, _ftrl_step, _tree,
    _visit, train_game,
)


def test_fqi_batch_targets_and_sl_inclusion():
    tree = _tree(8, 3)
    x = _visit(tree, -1, 0, 0, 3)
    y = _visit(tree, x, 0, 12, 3)
    z = _visit(tree, x, 1, 34, 3)
    f = _fqi_state(tree)
    # Rows 0,1 are shared, 2,3 are D responses, 4 is an excluded A response.
    nodes = np.array([[x, y], [x, y], [x, z], [x, z], [x, z]], np.int32)
    moves = np.array([[0, 0], [0, 1], [1, 1], [1, 1], [1, 0]], np.int32)
    losses = np.array([.9, .2, .5, .7, 0.])
    _fit_response(tree, f, nodes, moves, losses, 0, 2, 2, 2, .1)
    np.testing.assert_allclose(f.q[x], [.8, .4, 0.])
    np.testing.assert_allclose(f.q[y], [.1, .8, 0.])
    assert not f.seen[z, 0]
    assert f.beta[x, 0] > .98
    assert f.beta[x, 2] == 0.
    np.testing.assert_array_equal(f.sl[x], [0, 2, 0])
    np.testing.assert_array_equal(f.sl[y], [0, 0, 0])
    np.testing.assert_array_equal(tree.prob[x], [0., 1., 0.])
    np.testing.assert_array_equal(tree.prob[y], [.5, .5, 0.])


def test_ftrl_implicit_exploration_and_softmin():
    tree = _tree(4, 3)
    x = _visit(tree, -1, 0, 0, 3)
    y = _visit(tree, x, 0, 17, 5)
    f = _ftrl_state(tree)
    eta, gamma = 2., .1
    _ftrl_step(tree, f, np.array([x, y]), np.array([0, 2]),
               np.array([.5, .25]), .75, 1, eta, gamma)
    importance = 1. / (.25 + gamma)
    assert f.transitions[x, 0] == pytest.approx(1./(.5+gamma))
    assert f.transitions[y, 2] == pytest.approx(importance)
    rate = eta / (1. + importance / 2.)
    cost = importance * .75
    child_v = -math.log((1. + math.exp(-rate * cost))/2.) / rate
    assert f.costs[x, 0] == pytest.approx(child_v)
    assert f.max_count[x] == pytest.approx(importance / 2.)
    assert tree.prob[x, 0] == pytest.approx(1./(1.+math.exp(rate * child_v)))
    assert tree.prob[y, 2] == pytest.approx(1./(1.+math.exp(rate * cost)))
    assert tree.prob[y, 1] == 0.
    # Same action, new observation. The first observation's regularized
    # cost remains part of the action value even though it was not revisited.
    z = _visit(tree, x, 0, 24, 1)
    reach = tree.prob[x, 0]
    _ftrl_step(tree, f, np.array([x, z]), np.array([0, 0]),
               np.array([reach, reach]), .25, 2, eta, gamma)
    assert f.costs[x, 0] == pytest.approx(child_v + .25/(reach+gamma))


def test_lazy_average_includes_skipped_and_prediscovery_rounds():
    tree = _tree(4, 2)
    x = _visit(tree, -1, 0, 0, 3)
    f = _ftrl_state(tree)
    _account(tree, f, x, 1)
    tree.prob[x] = [.8, .2]
    _account(tree, f, x, 2)
    y = _visit(tree, x, 0, 17, 3)
    _account(tree, f, y, 2)
    tree.prob[y] = [.9, .1]
    tree.prob[x] = [.1, .9]
    _account(tree, f, x, 3)
    tree.prob[x] = [.4, .6]
    _account(tree, f, x, 4)
    _account(tree, f, y, 4)
    expected = np.array([.5, .8, .1, .4]) @ np.array(
        [[.5, .5], [.5, .5], [.9, .1], [.9, .1]])
    np.testing.assert_allclose(f.mass[y], expected)
    assert f.mass[y].sum() == pytest.approx(f.mass[x, 0])


@pytest.mark.parametrize("method", ["Adaptive_FTRL", "FSP_FQI"])
def test_used_seed_and_masks(method):
    cfg = canonical_config()
    n = 1301
    first = train_game(cfg, method, n, 1901774143)
    second = train_game(cfg, method, n, 1901774143)
    assert first[2] == second[2]
    meta = json.loads(json.dumps(first[2], allow_nan=False))
    assert meta["used"] == n
    if method == "FSP_FQI":
        assert meta["shared"] + sum(meta["sl_episodes"]) == n
        assert meta["sl_episodes"][0] == meta["sl_episodes"][1]
    else:
        assert meta["updates_per_player"] == n
    masks = defender_histories()
    for side in range(2):
        policy, replica = first[side], second[side]
        assert policy.table.keys() == replica.table.keys()
        assert len(policy.table) > cfg.T
        for h, p in policy.table.items():
            assert len(h) % 2 == 1 and len(h) <= 2*cfg.T-1
            assert (p >= 0.).all()
            assert p.sum() == pytest.approx(1.)
            if len(h) > 1:
                assert h[:-2] in policy.table
            if side == 0 and len(h) < 2*cfg.T-1:
                assert all((masks[h] >> int(a)) & 1 for a in np.flatnonzero(p))
            if len(h) == 2*cfg.T-1:
                assert p[0] == 1.
            np.testing.assert_array_equal(p, replica.table[h])
