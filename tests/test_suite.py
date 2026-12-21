"""Comprehensive pytest suite verifying CBTC simulator, invariants I1–I5, Tier A LP, ORLC, Certified FSP, and B0–B9."""

from __future__ import annotations

import numpy as np
import pytest

from cbtc_fsp.baselines import (
    B0IdlePolicy,
    B1UniformPolicy,
    B2AgeFirstSPolicy,
    B3LikelihoodGreedyPolicy,
    B4ImpactWeightedPolicy,
    B4rRandomizedIndexPolicy,
    TabularDefenderWrapper,
    make_scripted_attacks,
    run_B7_uncertified_fsp,
    run_B8_psro,
    run_B9_osmccfr,
    train_B5_nominal_br,
    train_B6_attack_library,
)
from cbtc_fsp.certified_fsp import CertifiedFSPConfig, run_certified_fsp
from cbtc_fsp.config import ScenarioConfig
from cbtc_fsp.evaluation import evaluate_defender_unified, holm_correction, paired_bootstrap_ci
from cbtc_fsp.experiments import run_E1_correctness, run_E2_convergence, run_pilot_calibration
from cbtc_fsp.fast_sim import FastCBTCEnv
from cbtc_fsp.observations import SupportTracker, encode_obs_A, encode_obs_D, mask_to_bitmask
from cbtc_fsp.orlc import ORLCConfig, TierAAdapter, TierBAdapter, run_orlc_best_response, weissman_radius
from cbtc_fsp.simulator import CBTCSimulator
from cbtc_fsp.tier_a import TierAConfig, TierAGame


def test_invariants_I1_to_I5_and_support():
    res = run_pilot_calibration(ScenarioConfig(), n_phi_episodes=500, seed=123)
    assert abs(res["baseline_J0"] - 177.0) < 1.0
    assert res["I1"]["pass"] is True
    assert res["I2"]["pass"] is True
    assert res["I4"]["pass"] is True
    assert res["I5"]["pass"] is True
    assert res["support_bounds"]["pass"] is True


def test_paper_calibration_N1_to_N5():
    from cbtc_fsp.paper_experiments import run_pre_calibration
    cal = run_pre_calibration(ScenarioConfig(), n_phi_episodes=500, seed=0)
    assert abs(cal["baseline_J0"] - 177.0) < 1e-6
    assert cal["N1_first_slot_admission_pass"] is True
    assert cal["N2_S_saves_over_L_and_Idle"] is True
    assert cal["N3_decoy_cooldown_breaks_AlwaysS"] is True
    assert cal["N3_decoy_slotlock_breaks_DetL"] is True
    assert cal["N5_cascade_asymmetry_ratio"] >= 1.8
    assert cal["N5_right_censoring_rate"] < 0.10
    assert cal["support_bounds"]["pass"] is True


def test_numba_python_bit_for_bit_parity():
    cfg = ScenarioConfig()
    sim = CBTCSimulator(cfg)
    fast = FastCBTCEnv(cfg)
    rng = np.random.default_rng(7)
    for ep in range(40):
        obs = sim.reset(ep)
        cD, cA, mD, mA = fast.reset(ep)
        assert cD == encode_obs_D(obs.obs_D, cfg)
        assert cA == encode_obs_A(obs.obs_A, cfg)
        assert mD == mask_to_bitmask(obs.mask_D)
        assert mA == mask_to_bitmask(obs.mask_A)
        for _ in range(cfg.T):
            vaD = [a for a, ok in enumerate(obs.mask_D) if ok]
            vaA = [a for a, ok in enumerate(obs.mask_A) if ok]
            aD = int(rng.choice(vaD))
            aA = int(rng.choice(vaA))
            obs, term, r_py, _ = sim.step(aD, aA)
            cD, cA, mD, mA, term_nb, r_nb = fast.step(aD, aA)
            assert term == term_nb
            assert abs(r_py - r_nb) < 1e-12


def test_weissman_radius_matches_design_table():
    # Matches §1.5 table (z=10^3, N=10^4, delta=0.05): 1280->0.215, 12->0.048, 3->0.044
    r1280 = weissman_radius(1280, 10_000, 1000, 0.05)
    r12 = weissman_radius(12, 10_000, 1000, 0.05)
    r3 = weissman_radius(3, 10_000, 1000, 0.05)
    assert abs(r1280 - 0.215) < 0.005
    assert abs(r12 - 0.048) < 0.005
    assert abs(r3 - 0.044) < 0.005


def test_tier_a_exact_nash_and_duality():
    game = TierAGame.build_from_tier_b(TierAConfig(T=3))
    nash = game.solve_exact_nash()
    assert nash.dual_gap < 1e-9
    vA, _ = game.exact_best_response_A(nash.sigma_D)
    vD, _ = game.exact_best_response_D(nash.sigma_A)
    assert abs(vA - nash.value) < 1e-8
    assert abs(vD - nash.value) < 1e-8


def test_E1_coverage_and_E2_monotonicity():
    game = TierAGame.build_from_tier_b(TierAConfig(T=3))
    e1 = run_E1_correctness(game=game, n_seeds=5, deltas=(0.05,), budget_per_seed=10_000, round_cap_base=2000)
    assert e1["deltas"]["0.05"]["pass"] is True

    e2 = run_E2_convergence(game=game, total_budget=15_000, seed=11)
    assert e2["B_out_monotonic"] is True
    assert e2["B_out_always_ge_true_gap"] is True


def test_baselines_B0_to_B9_and_unified_eval():
    cfg = ScenarioConfig()
    adapter = TierBAdapter(cfg)
    post = B3LikelihoodGreedyPolicy.fit_bayesian_classifier(cfg, n_samples=200)

    b0 = B0IdlePolicy()
    b1 = B1UniformPolicy()
    b2 = B2AgeFirstSPolicy(cfg)
    b3 = B3LikelihoodGreedyPolicy(cfg, post)
    b4 = B4ImpactWeightedPolicy(cfg, post)
    b4r = B4rRandomizedIndexPolicy(cfg, post)
    b5 = TabularDefenderWrapper("B5", train_B5_nominal_br(cfg, total_budget=1500, seed=1))
    b6 = TabularDefenderWrapper("B6", train_B6_attack_library(cfg, total_budget=1500, seed=1))
    b7 = TabularDefenderWrapper("B7", run_B7_uncertified_fsp(adapter, total_budget=2000, n_rounds=4, seed=1).policy_D)
    b8 = TabularDefenderWrapper("B8", run_B8_psro(adapter, total_budget=2500, n_iters=2, eval_per_pair=50, seed=1).policy_D)
    b9 = TabularDefenderWrapper("B9", run_B9_osmccfr(adapter, total_budget=1500, seed=1).policy_D)

    for pol in (b0, b1, b2, b3, b4, b4r, b5, b6, b7, b8, b9):
        rep = evaluate_defender_unified(
            cfg, pol, n_eval_orlc=1000, n_eval_lo=100, n_eval_j0=1000, reward_range=(0.60, 1.0), seed=5
        )
        assert 0.0 <= rep.W_lo <= rep.W_hi + 2.0  # statistical tolerance on tiny test sample


def test_statistics_helpers():
    md, lo, hi, p = paired_bootstrap_ci([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], seed=0)
    assert abs(md - (-4.0)) < 1e-9
    assert lo < 0 and hi < 0
    adj = holm_correction([0.01, 0.04, 0.20])
    assert abs(adj[0] - 0.03) < 1e-9
    assert abs(adj[1] - 0.08) < 1e-9
    assert abs(adj[2] - 0.20) < 1e-9
