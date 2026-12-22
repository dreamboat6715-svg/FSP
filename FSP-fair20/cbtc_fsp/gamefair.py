"""Trajectory-only tabular baselines for the closed E2 simulator.

FSP-FQI: Heinrich, Lanctot & Silver (ICML 2015), Algorithm 2.
Adaptive FTRL: Fiegel et al. (ICML 2023), Algorithm 2 and update U2.
The two local trees never share observations. Only a completed joint rollout is
charged, including when both players train on that rollout.
"""
from __future__ import annotations

import math
import operator
from typing import NamedTuple

import numpy as np
from numba import njit

from .fast_orlc import _nb_xorshift64
from .fast_sim import (
    nb_encode_obs_and_masks, nb_init_state, nb_step_one_slot, pack_params,
)
from .observations import TabularPolicy


class _Tree(NamedTuple):
    size: np.ndarray
    obs: np.ndarray
    mask: np.ndarray
    parent: np.ndarray
    prev: np.ndarray
    first: np.ndarray
    sibling: np.ndarray
    prob: np.ndarray


def _tree(capacity, actions):
    def ints(n=capacity):
        return np.zeros(n, dtype=np.int32)

    # Row 0 is the sole initial information set. Null child pointers are 0.
    return _Tree(ints(1), ints(), ints(), ints(), ints(),
                 ints((capacity, actions)), ints(), np.zeros((capacity, actions)))


@njit(cache=True)
def _visit(tree, parent, previous_action, obs, mask):
    if parent < 0:
        x = 0
        known = tree.size[0] > 0
    else:
        x = tree.first[parent, previous_action]
        while x and tree.obs[x] != obs:
            x = tree.sibling[x]
        known = x != 0
    if known:
        if tree.mask[x] != mask or tree.obs[x] != obs:
            raise ValueError("inconsistent observable history or feasible mask")
        return x
    x = tree.size[0]
    if x >= tree.mask.size:
        raise MemoryError("local history tree capacity exceeded")
    tree.size[0] += 1
    tree.parent[x] = parent
    tree.prev[x] = previous_action
    tree.obs[x] = obs
    tree.mask[x] = mask
    if parent >= 0:
        tree.sibling[x] = tree.first[parent, previous_action]
        tree.first[parent, previous_action] = x
    count = 0
    for a in range(tree.prob.shape[1]):
        count += (mask >> a) & 1
    if not count:
        raise ValueError("empty mask")
    for a in range(tree.prob.shape[1]):
        if mask & (1 << a):
            tree.prob[x, a] = 1.0 / count
    return x


@njit(cache=True)
def _sample(prob, x, u):
    last = -1
    for a in range(prob.shape[1]):
        if prob[x, a] > 0.:
            last = a
            u -= prob[x, a]
            if u < 0.:
                return a
    return last  # -1 signals an uninitialized response row.


@njit(cache=True)
def _episode(params, seed, rng, trees, policies, nodes, moves, reaches):
    ip, fp, meta, det = params
    state = nb_init_state(seed, ip, fp)
    od, oa, md, ma = nb_encode_obs_and_masks(
        ip, fp, meta, state[7], state[13], state[14], state[15],
        state[18], state[23], state[24],
    )
    terminal = 0
    reward = 0.
    for t in range(ip[2]):
        for side in range(2):
            p = nodes[side, t-1] if t else -1
            a0 = moves[side, t-1] if t else 0
            tree = trees[side]
            x = _visit(tree, p, a0, od if not side else oa, md if not side else ma)
            rng, u = _nb_xorshift64(rng)
            pi = policies[side]
            a = _sample(pi, x, u)
            if a < 0:
                # A new row of the FQI response uses the base uniform policy.
                pi = tree.prob
                a = _sample(pi, x, u)
            if a < 0 or not (tree.mask[x] & (1 << a)):
                raise ValueError("illegal sampled move")
            nodes[side, t] = x
            moves[side, t] = a
            reaches[side, t] = pi[x, a] * (reaches[side, t-1] if t else 1.)
        od, oa, md, ma, terminal, reward = nb_step_one_slot(
            seed, moves[0, t], moves[1, t], ip, fp, meta, det, *state,
        )
    # Same affine rescaling of E2 terminal operating loss for both algorithms.
    if not terminal or not (.75 <= reward <= 1.):
        raise ValueError("expected a completed E2 episode in the declared loss range")
    return rng, (reward - .75) * 4.


class _FTRL(NamedTuple):
    transitions: np.ndarray  # IX transition sums per action
    max_count: np.ndarray    # maximum mean transition sum over this subtree
    costs: np.ndarray        # local cumulative loss plus child regularized values
    values: np.ndarray
    mass: np.ndarray         # cumulative own realization plan
    accounted: np.ndarray    # prefix mass included at last local policy change


def _ftrl_state(tree):
    return _FTRL(np.zeros_like(tree.prob), np.zeros(tree.mask.size),
                 np.zeros_like(tree.prob), np.zeros(tree.mask.size),
                 np.zeros_like(tree.prob), np.zeros(tree.mask.size))


@njit(cache=True)
def _account(tree, f, x, through):
    # The parent's entry already includes every strategy through this round.
    # During skipped rounds only the prefix reach could have varied, since the
    # local policy only changes on a visit. Includes time before discovery.
    parent = tree.parent[x]
    prefix = float(through) if parent < 0 else f.mass[parent, tree.prev[x]]
    increment = prefix - f.accounted[x]
    for a in range(tree.prob.shape[1]):
        f.mass[x, a] += increment * tree.prob[x, a]
    f.accounted[x] = prefix


@njit(cache=True)
def _ftrl_step(tree, f, nodes, moves, reaches, terminal_loss, episode, eta, gamma):
    for x in nodes:
        _account(tree, f, x, episode)
    # Solve U2 bottom up. The only child with a changed value lies on this
    # path. Unseen subtrees cost zero under the uniform reference policy.
    child_delta = 0.
    child_max = 0.
    for t in range(nodes.size - 1, -1, -1):
        x, action = nodes[t], moves[t]
        ix = gamma / (1. + f.transitions[x, action])
        importance = 1. / (reaches[t] + ix)
        f.transitions[x, action] += importance
        immediate = terminal_loss * importance if t == nodes.size-1 else 0.
        f.costs[x, action] += immediate + child_delta
        mask = tree.mask[x]
        count = 0
        total = 0.
        low = math.inf
        for a in range(tree.prob.shape[1]):
            if mask & (1 << a):
                count += 1
                total += f.transitions[x, a]
                low = min(low, f.costs[x, a])
        child_max = max(f.max_count[x], child_max, total / count)
        f.max_count[x] = child_max
        lr = eta / (1. + child_max)
        # Stable soft minimum with a uniform KL reference on legal actions.
        z = 0.
        for a in range(tree.prob.shape[1]):
            if mask & (1 << a):
                w = math.exp(-lr * (f.costs[x, a] - low))
                z += w
                tree.prob[x, a] = w
        for a in range(tree.prob.shape[1]):
            tree.prob[x, a] /= z
        v = low - math.log(z / count) / lr
        child_delta = v - f.values[x]
        f.values[x] = v


@njit(cache=True)
def _run_ftrl(params, seed, budget, rng, trees, fits, eta, gamma):
    h = params[0][2]
    nodes = np.empty((2, h), dtype=np.int32)
    moves = np.empty_like(nodes)
    reaches = np.empty((2, h))
    policies = (trees[0].prob, trees[1].prob)
    used = 0
    while used < budget:
        rng, loss = _episode(params, seed+used, rng, trees, policies, nodes, moves, reaches)
        used += 1
        for i in range(2):
            _ftrl_step(trees[i], fits[i], nodes[i], moves[i], reaches[i],
                       loss if i == 0 else 1.-loss, used, eta, gamma)
    for i in range(2):
        # Discovery order is topological, hence all prefix masses are final.
        for x in range(trees[i].size[0]):
            _account(trees[i], fits[i], x, used)
    return used

class _FQI(NamedTuple):
    beta: np.ndarray
    sl: np.ndarray       # counts from own response profiles only
    q: np.ndarray        # refitted values, warm-start actions missing this round
    seen: np.ndarray
    returns: np.ndarray
    visits: np.ndarray
    vmax: np.ndarray


def _fqi_state(tree):
    shape = tree.prob.shape
    return _FQI(np.zeros(shape), np.zeros(shape, np.int32), np.zeros(shape),
                np.zeros(shape, np.bool_), np.zeros(shape), np.zeros(shape, np.int32),
                np.zeros(shape[0]))


@njit(cache=True)
def _fit_response(tree, f, nodes, moves, losses, side, shared, first, m, temperature):
    """Full-batch tabular FQI, with a disjoint SL inclusion rule.

    Replay for player i consists of the shared profile plus that player's
    designated response profile. The other response profile is excluded.
    History depth is part of each state, so a single reverse-depth pass solves
    the full finite-horizon empirical Bellman regression at every depth.
    """
    n_actions = tree.prob.shape[1]
    for t in range(nodes.shape[1]-1, -1, -1):
        for k in range(shared+m):
            r = k if k < shared else first+k-shared
            x = nodes[r, t]
            a = moves[r, t]
            if t+1 == nodes.shape[1]:
                target = 1.-losses[r] if side == 0 else losses[r]
            else:
                target = f.vmax[nodes[r, t+1]]
            f.returns[x, a] += target
            f.visits[x, a] += 1
            if k >= shared:
                f.sl[x, a] += 1
        for k in range(shared+m):
            r = k if k < shared else first+k-shared
            x = nodes[r, t]
            if not f.visits[x, moves[r, t]]:
                continue  # all actions of this row were already processed
            v = -math.inf
            total = 0.
            n = 0
            labeled = 0
            for a in range(n_actions):
                if f.visits[x, a]:
                    f.q[x, a] = f.returns[x, a] / f.visits[x, a]
                    f.seen[x, a] = True
                    f.visits[x, a] = 0
                    f.returns[x, a] = 0.
                if f.seen[x, a]:
                    v = max(v, f.q[x, a])
                    total += f.q[x, a]
                    n += 1
                labeled += f.sl[x, a]
            f.vmax[x] = v
            z = 0.
            for a in range(n_actions):
                if tree.mask[x] & (1 << a):
                    # Neutral imputation for never-sampled legal actions.
                    q = f.q[x, a] if f.seen[x, a] else total/n
                    f.beta[x, a] = math.exp((q-v)/temperature)
                    z += f.beta[x, a]
            for a in range(n_actions):
                f.beta[x, a] /= z
                if labeled:
                    tree.prob[x, a] = f.sl[x, a] / labeled


@njit(cache=True)
def _run_fqi(params, seed, budget, rng, trees, fits, rounds, temp0):
    h = params[0][2]
    width = (budget + rounds-1) // rounds
    nodes = np.empty((width, 2, h), dtype=np.int32)
    moves = np.empty_like(nodes)
    reaches = np.empty((2, h))
    losses = np.empty(width)
    used = 0
    num_shared = 0
    num_response = 0
    for j in range(rounds):
        size = budget // rounds + int(j < budget % rounds)
        m = size // 4
        shared = size - 2*m
        mix = 1. / (j+2.)
        # Algorithm 2: sample from sigma independently per player, with one
        # normal-form mixture draw for the entire episode. Both policies stay
        # frozen until the shared, D-response and A-response batches are done.
        for r in range(size):
            rng, u = _nb_xorshift64(rng)
            rng, v = _nb_xorshift64(rng)
            d_response = (shared <= r < shared+m) or u < mix
            a_response = (r >= shared+m) or v < mix
            policies = (fits[0].beta if d_response else trees[0].prob,
                        fits[1].beta if a_response else trees[1].prob)
            rng, loss = _episode(params, seed+used, rng, trees, policies,
                                 nodes[r], moves[r], reaches)
            losses[r] = loss
            used += 1
        for i in range(2):
            _fit_response(trees[i], fits[i], nodes[:, i], moves[:, i], losses,
                          i, shared, shared+i*m, m, temp0/math.sqrt(j+1.))
        num_shared += shared
        num_response += m
    return used, num_shared, num_response


def _export(tree, frequency):
    """Normalize realization sums or SL counts without modifying training."""
    policy = TabularPolicy(tree.prob.shape[1])
    histories = []
    for x in range(int(tree.size[0])):
        p = tree.parent[x]
        key = ((int(tree.obs[x]),) if p < 0 else
               histories[p] + (int(tree.prev[x]), int(tree.obs[x])))
        histories.append(key)
        row = frequency[x]
        total = row.sum()
        if not (np.isfinite(total) and total >= 0.):
            raise ArithmeticError("invalid deployment mass")
        if total > 0.:
            policy.table[key] = row / total
    return policy


def train_game(cfg, method, budget, seed):
    """Return both frozen policies and serializable accounting for one seed."""
    budget, seed = operator.index(budget), operator.index(seed)
    if method not in ("FSP_FQI", "Adaptive_FTRL"):
        raise ValueError(f"unknown game solver {method!r}")
    if budget < (4 if method == "FSP_FQI" else 1):
        raise ValueError("budget too small for one complete update")
    params = pack_params(cfg)
    # Canonical D: four first observations, then at most 36 distinct
    # (action, observation) continuations per prefix for three transitions.
    # Canonical A: one idle and 8*2 non-idle continuations for four slots.
    # Allocate empty rows only. _visit discovers all actual tree edges.
    limit = 1 + budget * cfg.T
    trees = (_tree(min(200_000, limit), cfg.num_defender_actions),
             _tree(min(100_000, limit), cfg.num_attacker_actions))
    rng = np.uint64(np.random.SeedSequence([seed, 87681]).generate_state(
        1, dtype=np.uint64)[0] or 1)
    if method == "FSP_FQI":
        # The sampling scheme and count SL are from Algorithm 2. Batch size,
        # temperature and full refit replace the poker-specific SGD settings.
        rounds, temp0 = min(20, budget // 4), .025
        fits = tuple(_fqi_state(t) for t in trees)
        used, shared, responses = _run_fqi(
            params, seed, budget, rng, trees, fits, rounds, temp0)
        sl = [int(f.sl[0].sum()) for f in fits]
        if sl != [responses, responses] or used != shared + sum(sl):
            raise RuntimeError("inconsistent shared or response counts")
        frequencies = [f.sl for f in fits]
        details = dict(rounds=rounds, shared=shared, sl_episodes=sl,
                       replay_episodes_per_player=shared+responses,
                       initial_temperature=temp0, temperature_decay="1/sqrt(round)",
                       deployment="final_count_average", mixing="1/(round+1)")
    else:
        # Fixed coefficient for this task, not calibrated on test seeds.
        # IX-to-learning-rate ratio follows Fiegel et al. Section 6.
        eta = .1 * math.sqrt(budget)
        gamma = eta / 20.
        fits = tuple(_ftrl_state(t) for t in trees)
        used = _run_ftrl(params, seed, budget, rng, trees, fits, eta, gamma)
        frequencies = [f.mass for f in fits]
        if any(not math.isclose(m[0].sum(), used) for m in frequencies):
            raise RuntimeError("inconsistent root realization mass")
        details = dict(eta=eta, gamma=gamma, deployment="mean_realization_plan",
                       updates_per_player=used)
    if used != budget:
        raise RuntimeError("incomplete training")
    policies = [_export(t, w) for t, w in zip(trees, frequencies)]
    details.update(used=used, method=method, seed=seed,
                   histories=[int(t.size[0]) for t in trees],
                   policy_rows=[len(p.table) for p in policies],
                   reward_range=[.75, 1.])
    return policies[0], policies[1], details
