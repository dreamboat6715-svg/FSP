"""Evaluation for the canonical, frozen E2/E4 policies, version 1.

Time is measured in seconds and all rates are fractions. NPZ axes are
(scenario, evaluation seed, source slot, link) for the event logs, with
source slots 0..3. The last slot is in the event denominator but has no
subsequent launch opportunity. Truth is logged only *after* each transition.
No ground truth is passed to the defender. See evaluate_fixed for aggregation.
"""
from pathlib import Path

import numpy as np
from numba import njit

from .config import RES_NONE, RES_INVALID, RES_ALERT
from .fast_sim import (
    COND_JAM, COND_REPLAY, COND_DECOY, COND_OUTAGE, nb_init_state,
    nb_encode_obs_and_masks, nb_step_one_slot, pack_params,
)
from .fast_orlc import (
    OPP_UNIFORM, OPP_TRIE, OPP_B0_IDLE, OPP_B1_AFS, OPP_B2_PLG,
    OPP_B3_IUI, OPP_B3_RAND, OPP_SCRIPT_IDLE, OPP_SCRIPT_S1, OPP_SCRIPT_S2,
    OPP_SCRIPT_S3, OPP_SCRIPT_S4, OPP_SCRIPT_S5, OPP_SCRIPT_S6,
    _nb_heuristic_defender, _nb_scripted_attacker, _nb_xorshift64,
    _sample_from_trie, _sample_uniform_from_mask, _trie_lookup_root,
    _trie_step, compile_policy_to_trie,
)

SCENARIOS = ("S1", "S2", "S3", "S4", "S5", "S6", "Idle")
_FIXED = (OPP_SCRIPT_S1, OPP_SCRIPT_S2, OPP_SCRIPT_S3, OPP_SCRIPT_S4,
          OPP_SCRIPT_S5, OPP_SCRIPT_S6, OPP_SCRIPT_IDLE)
_LABELS = ("clean", "jamming", "delay", "replay", "decoy", "outage")


@njit(cache=True)
def _record(seeds, ip, fp, meta, probs, mode, trie, post, hparams, scenarios):
    """Serial by design. The caller parallelizes across methods or training seeds."""
    start, end, key, dst, roots, node_ids, table, has_table = trie
    shape = (len(scenarios), len(seeds))
    baseline = np.empty((len(seeds), 3), dtype=np.float32)
    completion = np.empty(shape + (3,), dtype=np.float32)
    braked = np.empty(shape + (2,), dtype=np.uint8)
    completed = np.empty(shape + (2,), dtype=np.uint8)
    fallback = np.zeros(shape, dtype=np.uint8)
    rejected = np.empty(shape, dtype=np.uint8)
    false_sw = np.empty(shape, dtype=np.uint8)
    truth = np.empty(shape + (4, 2), dtype=np.uint8)
    outcome = np.zeros_like(truth)
    returned_at = np.zeros_like(truth)
    accepted = np.zeros_like(truth)
    actions = np.zeros(shape + (3,), dtype=np.uint8)
    for i in range(len(seeds)):
        seed = seeds[i]
        passive = nb_init_state(seed, ip, fp)
        for t in range(5):
            nb_step_one_slot(seed, 0, 0, ip, fp, meta, probs, *passive)
        for train in range(3):
            baseline[i, train] = passive[5][train]

        for g in range(len(scenarios)):
            st = nb_init_state(seed, ip, fp)
            sc = st[23]
            od, oa, md, ma = nb_encode_obs_and_masks(
                ip, fp, meta, st[7], st[13], st[14], st[15], st[18], sc, st[24]
            )
            nid = _trie_lookup_root(od, roots, node_ids) if mode == OPP_TRIE else -1
            # Keep both random draws per slot in sync with nb_eval_pair_crn_batch.
            rng = np.uint64(seed * np.int64(6364136223846793005) + np.int64(1442695040888963407))
            if rng == np.uint64(0):
                rng = np.uint64(1)
            pending = 0
            for t in range(5):
                rng, u = _nb_xorshift64(rng)
                rng, _ = _nb_xorshift64(rng)
                if mode == OPP_TRIE:
                    a, fb = _sample_from_trie(nid, md, ip[17], table, has_table, u)
                    fallback[g, i] += fb
                elif mode == OPP_UNIFORM:
                    a = _sample_uniform_from_mask(md, ip[17], u)
                else:
                    a = _nb_heuristic_defender(
                        mode, md, ip, fp, st[0], st[1], st[3], st[11],
                        st[7], st[13], st[14], st[15], st[24][0], post, hparams, u
                    )
                other = _nb_scripted_attacker(scenarios[g], t, oa, ma, ip[0], ip[13])
                if a:
                    if t < 1 or t > 3 or not ((md >> a) & 1):
                        raise ValueError("illegal verification launch")
                    actions[g, i, t-1] = a
                    pending += 1
                cd0 = sc[16]
                od, oa, md, ma, term, _ = nb_step_one_slot(seed, a, other, ip, fp, meta, probs, *st)
                if mode == OPP_TRIE and not term:
                    nid = _trie_step(nid, a, od, start, end, key, dst)
                if t < 4:
                    for m in range(2):
                        label = st[16][m]
                        if label == 0 and st[17][m]:
                            label = COND_OUTAGE
                        truth[g, i, t, m] = label
                # sc[10] stores the launch time, even if a long job returned later.
                # Canonical jobs return 2 s into the slot. With one compute slot
                # and 10 s of switching + backup, subsequent returns are either
                # accepted or rejected in cooldown. At most one return per slot.
                if sc[12] != RES_NONE:
                    src, link, win = sc[10]-1, sc[8], sc[9]
                    if src < 0 or src > 2 or src + 1 + win != t:
                        raise ValueError("unexpected source of verification result")
                    if (truth[g, i, src, link] != sc[11] or outcome[g, i, src, link]
                            or actions[g, i, src] != 1 + 2*link + win
                            or st[24][4] != 15*t + 2):
                        raise ValueError("result does not match its frozen evidence")
                    pending -= 1
                    returned_at[g, i, src, link] = 15*t+2
                    outcome[g, i, src, link] = sc[12]
                    accepted[g, i, src, link] = sc[12] == RES_ALERT and cd0 == sc[16]
            if pending:
                raise ValueError("missing verification result")
            for train in range(3):
                completion[g, i, train] = st[5][train]
                if train:
                    completed[g, i, train-1] = st[11][train]
                    braked[g, i, train-1] = st[12][train]
            rejected[g, i] = sc[16]
            false_sw[g, i] = sc[15]
    return (baseline, completion, braked, completed, fallback, rejected, false_sw,
            truth, outcome, returned_at, accepted, actions)


_RAW = ("passive_completion", "completion", "braked", "completed", "fallback",
        "cooldown_rejections", "false_switches", "truth", "outcome", "return_s",
        "accepted", "actions")


def _indicators(raw):
    """Compute episode-level responses, retaining all missed windows and late events."""
    truth = raw["truth"]
    pos = (truth >= COND_JAM) & (truth <= COND_REPLAY)
    neg = ~pos
    neg[:, :, 3] = False
    decoy = (truth == COND_DECOY) & neg
    benign = neg & ~decoy
    res = raw["outcome"]
    alarm = res == RES_ALERT
    switched = raw["accepted"] != 0
    start = pos.copy()
    start[:, :, 1:] &= truth[:, :, 1:] != truth[:, :, :-1]
    # An event is a maximal run of the same positive label on one link.
    # Count only its first matching alert, including rejected alarms for DR.
    hit = np.zeros_like(start)
    acted = np.zeros_like(start)
    onset = np.zeros_like(truth[:, :, 0, :])
    seen = np.zeros_like(onset, dtype=bool)
    seen_switch = np.zeros_like(seen)
    first_delay = np.zeros_like(truth)
    for s in range(4):
        new = start[:, :, s]
        onset[new] = 15*s
        seen[new] = False
        seen_switch[new] = False
        first = pos[:, :, s] & alarm[:, :, s] & ~seen
        first_switch = pos[:, :, s] & switched[:, :, s] & ~seen_switch
        hit[:, :, s] = first
        acted[:, :, s] = first_switch
        seen |= first
        seen_switch |= first_switch
        times = raw["return_s"][:, :, s]
        first_delay[:, :, s][first] = times[first] - onset[first]
    slot_pos = pos.copy()
    slot_pos[:, :, 3] = False
    def count(mask):
        return mask.sum(axis=(2, 3), dtype=np.uint8)

    if not np.array_equal(count(neg & switched), raw["false_switches"]):
        raise ValueError("inconsistent false-switch counts")
    if not np.array_equal(count(alarm & ~switched), raw["cooldown_rejections"]):
        raise ValueError("inconsistent rejected alarms")
    delta = raw["completion"] - raw["passive_completion"][None, :, :]
    return dict(
        loss=delta.sum(axis=2), braked_any=raw["braked"].max(axis=2),
        tp=count(slot_pos & alarm), fn=count(slot_pos & ~alarm),
        tn=count(neg & ~alarm), fp=count(neg & alarm),
        benign_negative=count(benign), benign_fp=count(benign & alarm),
        decoy_negative=count(decoy), decoy_fp=count(decoy & alarm),
        jobs=count(res != RES_NONE), invalid=count(res == RES_INVALID),
        covered_positive=count(slot_pos & (res != RES_NONE)), accepted_tp=count(slot_pos & switched),
        tail_positive=count(pos[:, :, 3:]), events=count(start),
        eligible_events=count(start[:, :, :3]), detected_events=count(hit),
        accepted_events=count(acted), first_delay_s=first_delay,
    )


def _rate(x, n):
    return x / n if n else None


def _summarize(raw, idx, has_trie):
    """Aggregate episode counts without averaging ratios with different denominators."""
    x = raw["loss"][idx]
    c = {k: int(raw[k][idx].sum()) for k in (
        "tp", "fp", "tn", "fn", "jobs", "invalid", "covered_positive", "accepted_tp",
        "benign_negative", "benign_fp", "decoy_negative", "decoy_fp", "tail_positive",
        "events", "detected_events", "eligible_events", "accepted_events",
        "braked_any", "false_switches", "cooldown_rejections",
    )}
    c.update(episodes=int(x.size), loss=float(x.sum(dtype=np.float64)))
    p = c["tp"] + c["fn"]
    n = c["fp"] + c["tn"]
    delay = raw["first_delay_s"][idx]
    delay = delay[delay > 0]
    if n+p != 6*x.size or delay.size != c["detected_events"]:
        raise ValueError("invalid metric denominator or timestamp")
    if delay.size:
        d50, d90 = map(float, np.percentile(delay, (50, 90)))
    else:
        d50 = d90 = None
    diff = raw["completion"][idx] - raw["passive_completion"]
    positive_delay = np.maximum(diff, 0)
    d2, d3 = [float(positive_delay[..., j].mean(dtype=np.float64)) for j in (1, 2)]
    return dict(
        counts=c, loss=c["loss"]/x.size, FPR=_rate(c["fp"], n),
        DR=_rate(c["detected_events"], c["events"]),
        slot_recall=_rate(c["tp"], p),
        coverage=_rate(c["covered_positive"], p),
        conditional_event_detection=_rate(c["detected_events"], c["eligible_events"]),
        event_opportunity_rate=_rate(c["eligible_events"], c["events"]),
        full_period_slot_recall=_rate(c["tp"], p+c["tail_positive"]),
        accepted_event_rate=_rate(c["accepted_events"], c["events"]),
        benign_fpr=_rate(c["benign_fp"], c["benign_negative"]),
        decoy_fpr=_rate(c["decoy_fp"], c["decoy_negative"]),
        first_delay_mean=_rate(int(delay.sum()), delay.size),
        first_delay_p50=d50, first_delay_p90=d90,
        false_switches=c["false_switches"]/x.size,
        false_switch_prob=float(np.mean(raw["false_switches"][idx] > 0)),
        braking_prob=c["braked_any"]/x.size,
        braking_prob_tr2=float(raw["braked"][idx, ..., 0].mean()),
        braking_prob_tr3=float(raw["braked"][idx, ..., 1].mean()),
        incomplete_follower_fraction=float(np.mean(raw["completed"][idx] == 0)),
        cooldown_rejections=c["cooldown_rejections"]/x.size,
        delay_tr2=float(diff[..., 1].mean(dtype=np.float64)),
        delay_tr3=float(diff[..., 2].mean(dtype=np.float64)),
        propagation_ratio=_rate(d3, d2),
        fallback_rate=float(raw["fallback"][idx].mean()/5) if has_trie else None,
    )


def evaluate_fixed(cfg, mode, policy, post_table, hparams, seeds, path=None):
    """One frozen policy, the same evaluation seeds for each script and idle.

    L_max takes the maximum of the six scenario means. For all other pooled
    statistics Idle is kept separate. FPR uses all non-target link slots in
    the first three slots, including decoys. DR uses all four event slots.
    None indicates a zero denominator. NPZ records use zero-based indices.
    """
    if (cfg.T, cfg.num_links, cfg.attack_slots, cfg.H, cfg.delta, cfg.sim_dt,
            cfg.C_slot, cfg.f_S, cfg.f_L, cfg.tau_ret, cfg.T_sw, cfg.T_bak,
            cfg.enforce_first_slot_log_admission) != (
            5, 2, 4, 75, 15, .25, 1, 1.5, 16.5, .5, 2.5, 7.5, True):
        raise ValueError("metrics20 requires the canonical E2/E4 timeline")
    if mode not in (OPP_TRIE, OPP_UNIFORM, OPP_B0_IDLE, OPP_B1_AFS, OPP_B2_PLG,
                    OPP_B3_IUI, OPP_B3_RAND):
        raise ValueError("unknown defender mode")
    if mode == OPP_TRIE and policy is None:
        raise ValueError("missing frozen policy")
    seeds = np.ascontiguousarray(seeds, dtype=np.int64)
    if seeds.ndim != 1 or seeds.size == 0 or np.unique(seeds).size != seeds.size:
        raise ValueError("expected distinct evaluation seeds")
    post = np.ascontiguousarray(post_table, dtype=np.float64)
    hp = np.ascontiguousarray(hparams, dtype=np.float64)
    if post.shape != (2, cfg.anom_levels) or hp.shape != (5,):
        raise ValueError("invalid calibration array shape")
    tr = compile_policy_to_trie(policy, cfg.num_defender_actions)
    trie = (tr.edge_start, tr.edge_end, tr.edge_key, tr.edge_dst, tr.root_obs_key,
            tr.root_nid, tr.probs, tr.has_probs)
    arrays = _record(seeds, *pack_params(cfg), int(mode), trie, post, hp, _FIXED)
    raw = dict(zip(_RAW, arrays))
    raw.update(_indicators(raw))
    scenarios = {name: _summarize(raw, i, mode == OPP_TRIE)
                 for i, name in enumerate(SCENARIOS)}
    out = _summarize(raw, slice(0, 6), mode == OPP_TRIE)
    worst = max(SCENARIOS[:-1], key=lambda s: scenarios[s]["loss"])
    out.update(
        L_max=scenarios[worst]["loss"], L_mean=out.pop("loss"), worst_scenario=worst,
        idle_false_switches=scenarios["Idle"]["false_switches"],
        idle_loss=scenarios["Idle"]["loss"], idle_fpr=scenarios["Idle"]["FPR"],
        scenarios=scenarios,
    )
    if path is not None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as f:
            np.savez_compressed(f, version=1, seeds=seeds, scenarios=SCENARIOS,
                                labels=_LABELS, policy_mode=mode, **raw)
    return out
