"""Synthetic controls: budget, information sets and independent replay."""
import json

import numpy as np
import pytest

from cbtc_fsp.config import canonical_config
from cbtc_fsp.fair_common import defender_histories
from cbtc_fsp.fast_orlc import OPP_TRIE, _nb_scripted_attacker, compile_policy_to_trie
from cbtc_fsp.fast_sim import FastCBTCEnv, pack_params
from cbtc_fsp.metrics20 import _FIXED, _record
from cbtc_fsp.rulefair import _allocation, _grid, _simulate, _tree, train_rule


@pytest.mark.parametrize("method,full", [
    ("Posterior", (11, 700268, 699732, 0)),
    ("OneStep", (11, 315364, 174636, 910000)),
])
def test_exact_stage_budgets(method, full):
    assert _allocation(method, 1_400_000) == full
    for budget in (120, 997, 24401, 1_400_000):
        size, fit, validation, branch = _allocation(method, budget)
        assert fit > 0 and validation > 0 and fit + validation + branch == budget
        assert validation % (3 * size * (size + 1)) == 0
        assert branch % 5 == 0


def test_source_slot_labels_under_passive_prefixes():
    histories, masks, children = _tree()
    blank = np.zeros((1, len(masks)), np.int32)
    draws = np.zeros((6, 3), np.uint8)
    _, count, hits, *_ = _simulate(
        0, 6, 731, children, masks, blank, draws, *pack_params(canonical_config()))
    # All six scripts and two links. Excludes the two decoys at source
    # slot zero and all events in the final, unverifiable source slot.
    assert count.sum() * 2 == 36
    by_slot = [hits[[len(h) == n for h in histories]].sum(axis=0) for n in (3, 5, 7)]
    np.testing.assert_array_equal(by_slot, [[1, 1], [5, 1], [3, 1]])


def test_threshold_endpoints_and_forced_wait():
    risk = np.array([[.01, .02], [.03, .01], [.01, .02], [.02, .02]])
    masks = np.array([1, 31, 31, 31])
    rules, pairs = _grid(risk, masks, np.array([0, 12, 5, 1]), 5)
    assert not rules[:, 0].any()
    np.testing.assert_array_equal(rules[0], [0, 1, 3, 1])
    np.testing.assert_array_equal(rules[4], [0, 2, 4, 2])
    assert not rules[-1].any()
    assert any(.02 < low < .03 for low, _ in pairs)


def test_posterior_validation_against_independent_recorder():
    cfg = canonical_config()
    policy, _, info = train_rule(cfg, "Posterior", 4_000, 123)
    t = compile_policy_to_trie(policy, 5)
    trie = (t.edge_start, t.edge_end, t.edge_key, t.edge_dst, t.root_obs_key,
            t.root_nid, t.probs, t.has_probs)
    seeds = info["seed_starts"][1] + np.arange(info["validation_n"], dtype=np.int64)
    raw = _record(seeds, *pack_params(cfg), OPP_TRIE, trie,
                  np.zeros((2, 2)), np.zeros(5), _FIXED)
    means = raw[1][:6].sum(axis=2, dtype=np.float64).mean(axis=1)
    moves = np.bincount(raw[11][:6].ravel(), minlength=5)
    np.testing.assert_allclose(means, info["validation_mean_task_s"])
    np.testing.assert_array_equal(moves, info["validation_moves"])
    chosen = min(info["grid"], key=lambda r: (r["max_mean_task_s"], r["mean_task_s"]))
    assert info["thresholds"] == (chosen["low"], chosen["high"])


def test_branch_gains_against_five_independent_replays():
    cfg = canonical_config()
    histories, masks, children = _tree()
    index = {h: i for i, h in enumerate(histories)}
    baseline = np.zeros((1, len(masks)), np.int32)
    # Non-idle continuation to check that every suffix follows the fixed rule.
    baseline[0, masks == 31] = 1
    draws = np.zeros((6, 3), np.uint8)
    _, count, _, _, _, sums, branches = _simulate(
        2, 30, 621, children, masks, baseline, draws, *pack_params(cfg))
    np.testing.assert_array_equal(branches, [6, 0, 0])
    assert count.sum() == 6
    env = FastCBTCEnv(cfg)
    expected = np.zeros_like(sums)
    for k, script in enumerate(_FIXED[:6]):
        costs = np.zeros(5)
        for action in range(5):
            _, oa, md, ma = env.reset(621 + k)
            for t in range(5):
                a = action if t == 1 else int(md == 31 and t in (2, 3))
                other = _nb_scripted_attacker(script, t, oa, ma, env.ip[0], env.ip[13])
                od, oa, md, ma, _, _ = env.step(a, other)
                if t == 0:
                    row = index[(0, 0, od)]
            costs[action] = env.get_metrics()["total_J"]
        expected[row] += costs[0] - costs
    assert np.any(expected)
    np.testing.assert_allclose(sums, expected)


@pytest.mark.parametrize("method", ["Posterior", "OneStep"])
def test_reproducible_complete_policy(method):
    cfg = canonical_config()
    first, other, info = train_rule(cfg, method, 4_241, 81)
    repeat, _, check = train_rule(cfg, method, 4_241, 81)
    assert other is None and info["used"] == 4_241
    assert json.dumps(info, allow_nan=False) == json.dumps(check, allow_nan=False)
    known = defender_histories()
    assert first.table.keys() == repeat.table.keys() == known.keys()
    actions = np.array([first.table[h].argmax() for h in known])
    np.testing.assert_array_equal([first.table[h] for h in known], np.eye(5)[actions])
    np.testing.assert_array_equal([repeat.table[h] for h in known], np.eye(5)[actions])
    assert all((known[h] >> a) & 1 for h, a in zip(known, actions))
    if method == "OneStep":
        assert info["paired_prefixes"] * 5 == info["branch_episodes"]
        assert info["paired_histories"] + info["posterior_fallback_histories"] == sum(
            mask == 31 for mask in known.values())
