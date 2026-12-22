"""Two offline, discrete-history controls for the canonical synthetic experiment.

All model selection is internal to the per-seed fit budget. S1..S6 are sampled
in equal rotation. No test records, test seeds, scenario IDs, mechanism labels,
or continuous states are part of either policy's runtime inputs.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .fair_common import defender_histories
from .fast_orlc import _nb_scripted_attacker, OPP_SCRIPT_S1
from .fast_sim import (COND_JAM, COND_REPLAY, nb_encode_obs_and_masks,
                       nb_init_state, nb_step_one_slot, pack_params)
from .observations import TabularPolicy


def _tree():
    """Index every realizable public history up to the third opportunity."""
    mapping = defender_histories()
    histories = sorted(mapping, key=lambda h: (len(h), h))
    index = {h: i for i, h in enumerate(histories)}
    masks = np.array([mapping[h] for h in histories], dtype=np.int32)
    children = np.full((sum(len(h) < 7 for h in histories), 5, 768), -1, np.int32)
    for i, h in enumerate(histories[1:], 1):
        children[index[h[:-2]], h[-2], h[-1]] = i
    return histories, masks, children


@njit(cache=True)
def _simulate(mode, total, seed0, children, masks, actions, random_draws, ip, fp, meta, probs):
    """Count all complete episodes, including all five branch replays.

    mode 0: offline label fitting using exploratory actions.
    mode 1: all threshold candidates on a common panel.
    mode 2: five matched replays of a prefix and fixed posterior continuation.
    """
    n = len(masks)
    count = np.zeros(n, np.int64)
    hits = np.zeros((n, 2), np.int64)
    n_candidate = len(actions)
    per_candidate = total // n_candidate
    costs = np.zeros((n_candidate, 6), np.float64)
    moves = np.zeros((n_candidate, 5), np.int64)
    sums = np.zeros((n, 5), np.float64)
    branches = np.zeros(3, np.int64)
    completed = 0
    waiting_cost = 0.
    matched_history = -1
    for i in range(total):
        candidate = 0
        trial = i
        branch = 0
        when = -1
        if mode == 1:
            candidate = i // per_candidate
            trial = i % per_candidate
        elif mode == 2:
            trial = i // 5
            branch = i % 5
            # Allocate more samples at later decisions, where there are more
            # histories. Use the same allocation on each of the six scripts.
            stratum = (trial // 6) % 20
            when = 1 if stratum == 0 else (2 if stratum < 5 else 3)
        scenario = trial % 6
        seed = seed0 + (trial // 6 if mode == 1 else trial)
        state = nb_init_state(seed, ip, fp)
        od, oa, md, ma = nb_encode_obs_and_masks(
            ip, fp, meta, state[7], state[13], state[14], state[15],
            state[18], state[23], state[24])
        if od != 0 or md != 1:
            raise ValueError("Non-canonical root information")
        h = 0
        for t in range(5):
            a = 0
            if 1 <= t <= 3:
                if h < 0 or md != masks[h]:
                    raise ValueError("Unknown public history or inconsistent feasible actions")
                if mode == 2 and t == when:
                    if md != 31:
                        raise ValueError("Paired prefix blocked the decision under study")
                    if branch == 0:
                        matched_history = h
                        count[h] += 1
                        branches[t-1] += 1
                    elif h != matched_history:
                        raise ValueError("Branches did not replay the same prefix")
                    a = branch
                elif md != 1:
                    if mode == 0:
                        # These labels are used only in the offline training split.
                        # st[16] contains the exact previous source-slot mode. A
                        # benign outage under mode 0 and a decoy under 4 are both
                        # non-target. Never use the subsequent, not-yet-seen slot.
                        count[h] += 1
                        for link in range(2):
                            label = state[16][link]
                            if COND_JAM <= label <= COND_REPLAY:
                                hits[h, link] += 1
                        a = int(random_draws[trial, t-1]) % 5
                    elif mode == 2 and t < when:
                        r = int(random_draws[trial, t-1])
                        if t == when-1:
                            # A long launch would make the next decision forced.
                            k = r % 3
                            a = 0 if k == 0 else (1 if k == 1 else 3)
                        else:
                            a = r % 5
                    else:
                        # Either tuning or the fixed posterior continuation.
                        a = int(actions[candidate, h])
                if mode == 1:
                    moves[candidate, a] += 1
            if not ((md >> a) & 1):
                raise ValueError("Infeasible rule action")
            other = _nb_scripted_attacker(OPP_SCRIPT_S1 + scenario, t, oa, ma, ip[0], ip[13])
            od, oa, md, ma, terminal, _ = nb_step_one_slot(
                seed, a, other, ip, fp, meta, probs, *state)
            if t < 3:
                h = children[h, a, od]
            if terminal:
                if t != 4:
                    raise ValueError("Unexpected horizon")
                completed += 1
        # Exact task-seconds. Reference subtraction cancels within a CRN
        # pair and across candidates on the same six-scenario noise panel.
        task_s = state[5][0] + state[5][1] + state[5][2]
        if mode == 1:
            costs[candidate, scenario] += task_s
        elif mode == 2:
            if branch == 0:
                waiting_cost = task_s
            else:
                sums[matched_history, branch] += waiting_cost - task_s
    if completed != total:
        raise ValueError("Incomplete fit")
    return completed, count, hits, costs, moves, sums, branches


def _posterior(histories, count, hits):
    """Shrink sparse full-history counts toward the same time and flags."""
    groups = np.array([((len(h)-1)//2)*4 + h[-1]//192 for h in histories])
    totals = np.bincount(groups, weights=count, minlength=16)
    successes = np.column_stack([np.bincount(groups, weights=hits[:, j], minlength=16)
                                 for j in range(2)])
    prior = (successes+1.)/(totals[:, None]+2.)
    return (hits+2.*prior[groups])/(count[:, None]+2.)


def _thresholds(risk, count, size):
    """Cover empirical score quantiles, and permit each single-window endpoint."""
    good = count > 0
    values, inv = np.unique(risk[good], return_inverse=True)
    if not len(values):
        raise ValueError("Missing calibration observations")
    mass = np.bincount(inv.ravel(), weights=count[good])
    cdf = np.cumsum(mass)/mass.sum()
    q = np.linspace(0., 1., size)[1:-1]
    cuts = {0., 1.+1e-10}
    for pos in np.searchsorted(cdf, q):
        if pos+1 < len(values):
            cuts.add(float((values[pos]+values[pos+1])/2))
        else:
            cuts.add(float(values[pos]))
    # Ties in the high-mass cells can collapse multiple quantiles. Complete
    # the predeclared number of candidates using observed score gaps.
    gaps = np.diff(values)
    for i in np.argsort(-gaps, kind='stable'):
        if len(cuts) >= size:
            break
        cuts.add(float((values[i]+values[i+1])/2))
    while len(cuts) < size:
        points = sorted(cuts)
        j = np.argmax(np.diff(points))
        cuts.add((points[j]+points[j+1])/2)
    return sorted(cuts)


def _grid(prob, masks, count, size):
    # Fixed tie order: link 1 then link 2. All non-forced histories in the
    # canonical game allow either window on either link.
    link = prob.argmax(axis=1)
    risk = prob.max(axis=1)
    cuts = _thresholds(risk, count, size)
    pairs = [(low, high) for low in cuts for high in cuts if low <= high]
    rules = np.zeros((len(pairs), len(masks)), dtype=np.int32)
    for i, (low, high) in enumerate(pairs):
        chosen = (risk >= low) & (masks == 31)
        rules[i, chosen] = (1 + 2*link[chosen] + (risk[chosen] < high))
    return rules, pairs


def _allocation(method, budget):
    if method not in ('Posterior', 'OneStep'):
        raise ValueError("Expected Posterior or OneStep")
    if budget < 120 or budget > 1_400_000:
        raise ValueError("Expected 120..1400000 complete episodes")
    # Both arms must fund label fitting and threshold selection. The one-step
    # arm additionally pays for all five branches for each prefix.
    share = budget//2 if method == 'Posterior' else budget//8
    size = 11
    while size > 3 and 3*size*(size+1) > share:
        size -= 1
    step = 3*size*(size+1)  # complete grid x six scripts
    val = max(1, share//step)*step
    branch = 5*(budget*13//100) if method == 'OneStep' else 0
    if val+branch >= budget:
        raise ValueError("Budget cannot fund every stage")
    return size, budget-val-branch, val, branch


def train_rule(cfg, method, budget, seed):
    """Fit one local policy. Diagnostics record the exact accounting and support."""
    budget, seed = int(budget), int(seed)
    size, fit, val, extra = _allocation(method, budget)
    if (cfg.T, cfg.num_links, cfg.attack_slots, cfg.anom_levels,
            cfg.num_defender_actions, cfg.enforce_first_slot_log_admission) != (5, 2, 4, 2, 5, True):
        raise ValueError("The controls require canonical history and admission settings")
    histories, masks, children = _tree()
    sim = pack_params(cfg)
    rng = np.random.default_rng([seed, 87431])
    fit_start, val_start, trial_start = seed+2_000_000, seed+3_500_000, seed+4_000_000
    draws = rng.integers(0, 15, size=(fit, 3), dtype=np.uint8)
    blank = np.zeros((1, len(histories)), dtype=np.int32)
    used, count, hits, _, _, _, _ = _simulate(
        0, fit, fit_start, children, masks, blank, draws, *sim)
    prob = _posterior(histories, count, hits)
    rules, pairs = _grid(prob, masks, count, size)
    if val % (6*len(rules)):
        raise RuntimeError("Unbalanced validation grid")
    amount, _, _, costs, moves, _, _ = _simulate(
        1, val, val_start, children, masks, rules, draws, *sim)
    used += amount
    per_script = val//(6*len(rules))
    costs /= per_script
    # Minimize the largest script mean; break ties using the equal-mixture mean,
    # then fixed grid order. No truth or secondary metrics enter model selection.
    best = min(range(len(pairs)), key=lambda i: (float(costs[i].max()), float(costs[i].mean()), i))
    baseline = rules[best].copy()
    result = baseline.copy()
    audit = dict(method=method, seed=seed, budget=budget, fit=fit, validation=val,
                 branch_episodes=extra, labeled_link_slots=int(count.sum()*2),
                 positive_labels=int(hits.sum()), distinct_observed_histories=int((count>0).sum()),
                 thresholds=pairs[best], validation_candidates=len(pairs), validation_n=per_script,
                 seed_starts=[fit_start, val_start, trial_start if extra else None],
                 validation_moves=moves[best].tolist(), validation_mean_task_s=costs[best].tolist(),
                 grid=[dict(low=lo, high=hi, max_mean_task_s=float(costs[i].max()),
                            mean_task_s=float(costs[i].mean()), moves=moves[i].tolist())
                       for i, (lo, hi) in enumerate(pairs)])
    if extra:
        prefix = rng.integers(0, 15, size=(extra//5, 3), dtype=np.uint8)
        amount, visits, _, _, _, sums, branches = _simulate(
            2, extra, trial_start, children, masks, baseline[None, :], prefix, *sim)
        used += amount
        if int(visits.sum())*5 != extra or visits[masks != 31].sum() != 0:
            raise RuntimeError("Unpaired branches")
        # Complete data for all alternatives at each sampled prefix. Since all
        # five counts coincide, maximizing the sum and mean are equivalent.
        # Waiting is index zero and wins any tie at gain zero.
        observed = visits > 0
        result[observed] = sums[observed].argmax(axis=1)
        audit.update(paired_prefixes=int(visits.sum()), trials_per_decision=branches.tolist(),
                     paired_histories=int(observed.sum()),
                     posterior_fallback_histories=int(((masks == 31) & ~observed).sum()),
                     changed_histories=int((result != baseline).sum()))
    if used != budget or (result[masks != 31] != 0).any():
        raise RuntimeError("Rule budget or forced-action mismatch")
    policy = TabularPolicy(5)
    for h, a in zip(histories, result):
        policy.set_deterministic(h, int(a))
    audit['used'] = int(used)
    return policy, None, audit
