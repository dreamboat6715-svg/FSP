"""Debiasing and parity checks using short canonical defensive rollouts."""
import json
from pathlib import Path
import runpy

import numpy as np
import pytest

from cbtc_fsp.config import canonical_config, decode_defender_action
from cbtc_fsp.fast_sim import pack_params
from cbtc_fsp.fast_orlc import (
    OPP_TRIE, OPP_B0_IDLE, OPP_B1_AFS, OPP_B2_PLG, OPP_B3_IUI, OPP_B3_RAND,
    OPP_UNIFORM, compile_policy_to_trie, nb_eval_pair_crn_batch,
)
from cbtc_fsp.fast_solvers import run_fast_B4a_nominal_rl
from cbtc_fsp.metrics20 import SCENARIOS, _FIXED, evaluate_fixed


POST = np.array([[.1, .9], [.2, .55]])
HP = np.array([.25, .65, .45, .55, .60])
SEEDS = np.arange(301001, 301065, dtype=np.int64)


def _trie(p, n):
    t = compile_policy_to_trie(p, n)
    return (t.edge_start, t.edge_end, t.edge_key, t.edge_dst,
            t.root_obs_key, t.root_nid, t.probs, t.has_probs)


@pytest.mark.parametrize("mode", [
    OPP_B0_IDLE, OPP_B1_AFS, OPP_B2_PLG, OPP_B3_IUI, OPP_B3_RAND, OPP_TRIE,
])
def test_existing_crn_matches(mode, tmp_path):
    cfg = canonical_config()
    pol = run_fast_B4a_nominal_rl(cfg, 128, seed=42) if mode == OPP_TRIE else None
    trace = tmp_path / "traces.npz"
    metrics = evaluate_fixed(cfg, mode, pol, POST, HP, SEEDS, path=trace)
    json.dumps(metrics, allow_nan=False)
    d = _trie(pol, cfg.num_defender_actions)
    a = _trie(None, cfg.num_attacker_actions)
    with np.load(trace, allow_pickle=False) as out:
        np.testing.assert_array_equal(out["seeds"], SEEDS)
        assert tuple(out["scenarios"]) == SCENARIOS
        for idx, (name, condition) in enumerate(zip(SCENARIOS, _FIXED)):
            loss, brk, d2, d3, fsw, cdr, fb = nb_eval_pair_crn_batch(
                SEEDS, *pack_params(cfg), mode, *d, POST, HP, condition, *a
            )
            delta = out["completion"][idx] - out["passive_completion"]
            np.testing.assert_allclose(out["loss"][idx], loss, rtol=0, atol=1e-10)
            np.testing.assert_array_equal(out["braked_any"][idx], brk)
            np.testing.assert_array_equal(np.maximum(delta[:, 1], 0), d2)
            np.testing.assert_array_equal(np.maximum(delta[:, 2], 0), d3)
            np.testing.assert_array_equal(out["false_switches"][idx], fsw)
            np.testing.assert_array_equal(out["cooldown_rejections"][idx], cdr)
            np.testing.assert_array_equal(out["fallback"][idx]/cfg.T, fb)
            assert metrics["scenarios"][name]["loss"] == pytest.approx(loss.mean(), abs=1e-10)
        assert metrics["L_max"] == np.max(out["loss"][:6].mean(axis=1))
        assert metrics["L_mean"] == out["loss"][:6].mean()
        assert metrics["scenarios"]["Idle"]["DR"] is None
    if mode == OPP_B0_IDLE:
        assert metrics["FPR"] == metrics["DR"] == metrics["coverage"] == 0
        assert metrics["idle_loss"] == metrics["idle_false_switches"] == 0


def test_offline_reference(tmp_path):
    """Replay NPZ logs through the adjacent independent scoring specification."""
    ref = Path(__file__).resolve().with_name("reference_metrics.py")
    assert ref.is_file(), "Missing packaged independent scoring specification"
    oracle = runpy.run_path(str(ref))
    cfg = canonical_config()
    trace = tmp_path / "paired.npz"
    result = evaluate_fixed(cfg, OPP_UNIFORM, None, POST, HP, SEEDS, trace)
    with np.load(trace, allow_pickle=False) as out:
        rows = {}
        labels = out["labels"]
        for g, name in enumerate(SCENARIOS):
            rows[name] = []
            for i, _ in enumerate(SEEDS):
                jobs = []
                for s, action in enumerate(out["actions"][g, i].tolist()):
                    if not action:
                        continue
                    link, window = decode_defender_action(action)
                    src = (g, i, s, link)
                    code = out["outcome"][src]
                    assert code in (1, 2, 3)
                    jobs.append(oracle["Job"](
                        s+1, link, window, ("", "normal", "alert", "invalid")[code],
                        float(out["return_s"][src]), bool(out["accepted"][src]),
                    ))
                sample = oracle["score_episode"](
                    truth=labels[out["truth"][g, i]].tolist(), jobs=jobs,
                    n_launched=int(out["jobs"][g, i]),
                    completion=out["completion"][g, i].tolist(),
                    passive_completion=out["passive_completion"][i].tolist(),
                )
                for key, count in sample.items():
                    if key != "episodes":
                        assert out[key][g, i] == count
                rows[name].append(sample)
        assert out["invalid"].sum() > 0
        assert out["cooldown_rejections"].sum() > 0
        assert (out["return_s"] == 62).any()
        assert out["detected_events"].sum() < out["tp"].sum()
    expected = oracle["summarize"]({k: rows[k] for k in SCENARIOS[:-1]})
    for target, source in (
            ("L_max", "operational_loss"), ("L_mean", "mean_loss"), ("FPR", "system_fpr"),
            ("DR", "event_detection"), ("coverage", "coverage"), ("slot_recall", "detection_rate"),
            ("benign_fpr", "benign_fpr"), ("decoy_fpr", "decoy_fpr")):
        assert result[target] == expected[source]
    assert result["event_opportunity_rate"] < 1
    assert result["DR"] <= result["conditional_event_detection"]
    assert result["accepted_event_rate"] <= result["DR"]
    assert result["first_delay_mean"] >= 17


def test_invalid_timing_and_repeated_seed():
    cfg = canonical_config()
    with pytest.raises(ValueError, match="distinct"):
        evaluate_fixed(cfg, OPP_B0_IDLE, None, POST, HP, [101,101])
    with pytest.raises(ValueError, match="canonical"):
        evaluate_fixed(cfg.scaled_for_horizon(8), OPP_B0_IDLE, None, POST, HP, SEEDS)
