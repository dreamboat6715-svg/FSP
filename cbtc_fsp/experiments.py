"""Experiment runners for Pilot Calibration (I1–I5, Phi) and E1–E7 (§4 of experiment_design.md)."""

from __future__ import annotations

import copy
import json
import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .baselines import (
    B0IdlePolicy,
    B1UniformPolicy,
    B2AgeFirstSPolicy,
    B3LikelihoodGreedyPolicy,
    B4ImpactWeightedPolicy,
    B4rRandomizedIndexPolicy,
    BaseDefenderPolicy,
    TabularDefenderWrapper,
    make_scripted_attacks,
    run_B7_uncertified_fsp,
    run_B8_psro,
    run_B9_osmccfr,
    train_B5_nominal_br,
    train_B6_attack_library,
)
from .certified_fsp import CertifiedFSPConfig, CertifiedFSPResult, run_certified_fsp
from .config import (
    ATK_DECOY,
    ATK_JAM,
    ATK_REPLAY,
    MechanismFlags,
    ScenarioConfig,
    encode_attacker_action,
    encode_defender_action,
)
from .evaluation import (
    PolicyEvalReport,
    estimate_baseline_J0,
    evaluate_defender_unified,
    evaluate_pair_crn,
    holm_correction,
    paired_bootstrap_ci,
)
from .fast_sim import FastCBTCEnv
from .observations import SupportTracker, TabularPolicy
from .orlc import TierAAdapter, TierBAdapter
from .simulator import CBTCSimulator
from .tier_a import TierAConfig, TierAGame


# ---------------------------------------------------------------------------
# Pilot & Calibration: Invariants I1–I5 + Support Bound + Phi Estimation (§1.3, §1.5)
# ---------------------------------------------------------------------------

def run_pilot_calibration(
    cfg: Optional[ScenarioConfig] = None,
    n_phi_episodes: int = 5000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Verify Invariants I1–I5, structural support bounds d_sw, and estimate tree complexity Phi_A, Phi_D."""
    cfg = cfg if cfg is not None else ScenarioConfig()

    # Deterministic kinematic checks for I1, I2, I4
    cfg_det = copy.deepcopy(cfg)
    cfg_det.mechanisms.enable_benign_outage = False
    cfg_det.p_fail = 0.0
    sim = CBTCSimulator(cfg_det)

    _, m0 = sim.run_episode(lambda h, m, f, s: 0, lambda h, m, s: 0, episode_seed=1)

    # I1: Link 1 jamming on slots (1, 2)
    cfg_det.detector.prob_alert_S["jamming"] = 1.0
    cfg_det.detector.prob_alert_L["jamming"] = 1.0
    atk_i1 = lambda h, m, s: encode_attacker_action(0, ATK_JAM) if s in (1, 2) else 0
    _, m_i1_idle = sim.run_episode(lambda h, m, f, s: 0, atk_i1, episode_seed=1)
    _, m_i1_S = sim.run_episode(lambda h, m, f, s: encode_defender_action(0, "S") if s == 2 else 0, atk_i1, episode_seed=1)
    _, m_i1_L = sim.run_episode(lambda h, m, f, s: encode_defender_action(0, "L") if s == 2 else 0, atk_i1, episode_seed=1)

    # I4: Link 2 jamming on slots (1, 2)
    atk_i4 = lambda h, m, s: encode_attacker_action(1, ATK_JAM) if s in (1, 2) else 0
    _, m_i4_L2 = sim.run_episode(lambda h, m, f, s: 0, atk_i4, episode_seed=1)
    dJ_L1 = m_i1_idle.total_J - m0.total_J
    dJ_L2 = m_i4_L2.total_J - m0.total_J

    # I2: Decoy (n=0) -> Replay probe (n=1) -> Jamming (n=2,3)
    cfg_det.detector.prob_alert_S["decoy"] = 1.0
    cfg_det.detector.prob_alert_L["decoy"] = 0.0
    def atk_i2(h, m, s):
        if s == 0:
            return encode_attacker_action(0, ATK_DECOY)
        if s == 1:
            return encode_attacker_action(0, ATK_REPLAY)
        if s in (2, 3):
            return encode_attacker_action(0, ATK_JAM)
        return 0

    obs = sim.reset(1)
    beta_t2 = 0.0
    for s in range(cfg_det.T):
        aD = encode_defender_action(0, "S") if s in (1, 3) else 0
        aA = atk_i2((), obs.mask_A, s)
        obs, _, _, m_i2_S = sim.step(aD, aA)
        if s == 1:
            beta_t2 = obs.raw_beta
    _, m_i2_L = sim.run_episode(
        lambda h, m, f, s: encode_defender_action(0, "L") if s == 1 else (encode_defender_action(0, "S") if s == 3 else 0),
        atk_i2,
        episode_seed=1,
    )

    # I5 & Phi estimation & Support assertion under stochastic rollouts with uniform exploration
    env = FastCBTCEnv(cfg)
    rng = np.random.default_rng(seed)
    d_D, d_A = cfg.structural_support_bounds()
    tracker = SupportTracker(d_D, d_A)
    hist_counts_D: List[Dict[Tuple[int, ...], int]] = [defaultdict(int) for _ in range(cfg.T)]
    hist_counts_A: List[Dict[Tuple[int, ...], int]] = [defaultdict(int) for _ in range(cfg.T)]
    comp_rates = []
    A_D, A_A = cfg.num_defender_actions, cfg.num_attacker_actions

    for ep in range(n_phi_episodes):
        oD, oA, bmD, bmA = env.reset(100_000 + ep)
        hD, hA = (oD,), (oA,)
        for slot in range(cfg.T):
            hist_counts_D[slot][hD] += 1
            hist_counts_A[slot][hA] += 1
            vaD = [a for a in range(A_D) if (bmD >> a) & 1]
            vaA = [a for a in range(A_A) if (bmA >> a) & 1]
            aD = vaD[int(rng.integers(0, len(vaD)))]
            aA = vaA[int(rng.integers(0, len(vaA)))]
            oD, oA, bmD, bmA, term, _ = env.step(aD, aA)
            if not term:
                tracker.record_D(hD, aD, oD)
                tracker.record_A(hA, aA, oA)
                hD = hD + (aD, oD)
                hA = hA + (aA, oA)
        comp_rates.append(env.get_metrics()["completed_frac"])

    phi_D = sum(sum(math.sqrt(c / n_phi_episodes) for c in d.values()) for d in hist_counts_D)
    phi_A = sum(sum(math.sqrt(c / n_phi_episodes) for c in d.values()) for d in hist_counts_A)
    max_obs_D, max_obs_A = tracker.max_observed()

    return {
        "baseline_C": m0.completion_times,
        "baseline_J0": m0.total_J,
        "baseline_braked": m0.braked,
        "I1": {
            "dJ_idle": m_i1_idle.total_J - m0.total_J,
            "dJ_S": m_i1_S.total_J - m0.total_J,
            "dJ_L": m_i1_L.total_J - m0.total_J,
            "S_saving": m_i1_idle.total_J - m_i1_S.total_J,
            "pass": (m_i1_S.total_J < m_i1_idle.total_J - 10.0) and (abs(m_i1_L.total_J - m_i1_idle.total_J) < 1e-6),
        },
        "I2": {
            "beta_at_t2": beta_t2,
            "dJ_S_at_t1": m_i2_S.total_J - m0.total_J,
            "cooldown_rejections_S": m_i2_S.cooldown_rejections,
            "dJ_L_at_t1": m_i2_L.total_J - m0.total_J,
            "L_saving_over_S": m_i2_S.total_J - m_i2_L.total_J,
            "pass": (beta_t2 >= 0.45) and (m_i2_S.cooldown_rejections >= 1) and (m_i2_L.total_J < m_i2_S.total_J - 4.0),
        },
        "I3": {
            "S_probs": dict(cfg.detector.prob_alert_S),
            "L_probs": dict(cfg.detector.prob_alert_L),
        },
        "I4": {
            "dJ_L1": dJ_L1,
            "dJ_L2": dJ_L2,
            "asymmetry_ratio": dJ_L1 / max(dJ_L2, 1e-9),
            "pass": (dJ_L1 / max(dJ_L2, 1e-9) > 1.5) and (dJ_L1 > 0.08 * cfg.J_max),
        },
        "I5": {
            "mean_completion_rate_before_H": float(np.mean(comp_rates)),
            "pass": float(np.mean(comp_rates)) >= 0.90,
        },
        "support_bounds": {
            "d_sw_D_proven": d_D,
            "d_sw_A_proven": d_A,
            "max_observed_D": max_obs_D,
            "max_observed_A": max_obs_A,
            "pass": (max_obs_D <= d_D) and (max_obs_A <= d_A),
        },
        "phi_estimates": {
            "Phi_D": phi_D,
            "Phi_A": phi_A,
            "est_eps_A_eta005": 4.0 * 30.0 * (phi_A ** 2) / (0.05 ** 2),
            "est_eps_D_eta005": 4.0 * 30.0 * (phi_D ** 2) / (0.05 ** 2),
        },
    }


# ---------------------------------------------------------------------------
# E1: Correctness & Finite-Sample Coverage on Tier A
# ---------------------------------------------------------------------------

def run_E1_correctness(
    game: Optional[TierAGame] = None,
    n_seeds: int = 30,
    deltas: Sequence[float] = (0.05, 0.20),
    budget_per_seed: int = 40_000,
    round_cap_base: int = 4_000,
    use_tight_range: bool = True,
) -> Dict[str, Any]:
    """E1: Verify empirical simultaneous violation rate <= delta_tr on exact Tier A game."""
    game = game if game is not None else TierAGame.build_from_tier_b(TierAConfig(T=3))
    nash = game.solve_exact_nash()
    adapter = TierAAdapter(game)

    # Determine tight deterministic payoff bounds if requested
    r_range = (0.55, 1.0) if use_tight_range else (0.0, 1.0)
    out: Dict[str, Any] = {"exact_V_star": nash.value, "deltas": {}}

    for delta_tr in deltas:
        seed_violated = 0
        conservatism_A = []
        conservatism_D = []
        scatter_points = []  # (true_gap, B_out_norm)

        for s in range(n_seeds):
            res = run_certified_fsp(
                adapter,
                CertifiedFSPConfig(
                    total_budget=budget_per_seed,
                    delta_tr=delta_tr,
                    max_rounds=8,
                    round_cap_base=round_cap_base,
                    eta_0=0.12,
                    avg_samples_per_round=250,
                    reward_range=r_range,
                    seed=1000 + s * 17,
                ),
                keep_checkpoint_policies=True,
            )
            violated_this_seed = False
            for cp in res.checkpoints:
                vA_star, _ = game.exact_best_response_A(cp.sigma_D_eval)
                vD_star_loss, _ = game.exact_best_response_D(cp.sigma_A_eval)
                vD_star = 1.0 - vD_star_loss
                vA_pi = game.exact_value(cp.sigma_D_eval, cp.br_A_policy)
                vD_pi = 1.0 - game.exact_value(cp.br_D_policy, cp.sigma_A_eval)
                w_best, _ = game.exact_best_response_A(cp.best_sigma_D)
                true_gap = max(0.0, w_best - nash.value)

                ok_A = (
                    (cp.v_lo_A - 1e-9 <= vA_pi)
                    and (vA_pi <= vA_star + 1e-9)
                    and (vA_star <= cp.v_hi_A + 1e-9)
                )
                ok_D = (
                    (cp.v_lo_D - 1e-9 <= vD_pi)
                    and (vD_pi <= vD_star + 1e-9)
                    and (vD_star <= cp.v_hi_D + 1e-9)
                )
                ok_B = (cp.B_out_norm + 1e-9 >= true_gap)
                if not (ok_A and ok_D and ok_B):
                    violated_this_seed = True

                cA = max(1e-9, cp.v_hi_A - cp.v_lo_A)
                cD = max(1e-9, cp.v_hi_D - cp.v_lo_D)
                conservatism_A.append((cp.v_hi_A - vA_star) / cA)
                conservatism_D.append((cp.v_hi_D - vD_star) / cD)
                if cp.round_idx == res.rounds_completed:
                    scatter_points.append((true_gap, cp.B_out_norm))

            if violated_this_seed:
                seed_violated += 1

        viol_rate = seed_violated / max(1, n_seeds)
        out["deltas"][str(delta_tr)] = {
            "n_seeds": n_seeds,
            "violated_seeds": seed_violated,
            "violation_rate": viol_rate,
            "pass": viol_rate <= delta_tr,
            "mean_conservatism_A": float(np.mean(conservatism_A)) if conservatism_A else 0.0,
            "mean_conservatism_D": float(np.mean(conservatism_D)) if conservatism_D else 0.0,
            "scatter_true_gap_vs_B_out": scatter_points,
        }
    return out


# ---------------------------------------------------------------------------
# E2: Convergence on Tier A (Certified FSP vs B7, B8, B9)
# ---------------------------------------------------------------------------

def run_E2_convergence(
    game: Optional[TierAGame] = None,
    total_budget: int = 80_000,
    seed: int = 42,
) -> Dict[str, Any]:
    """E2: Track exact NashConv G_r and certificate B_out vs episodes on Tier A."""
    game = game if game is not None else TierAGame.build_from_tier_b(TierAConfig(T=3))
    nash = game.solve_exact_nash()
    adapter = TierAAdapter(game)

    # Certified FSP (with exact ground-truth gap evaluation at every round)
    cfsp_res = run_certified_fsp(
        adapter,
        CertifiedFSPConfig(
            total_budget=total_budget,
            delta_tr=0.05,
            max_rounds=12,
            round_cap_base=4_000,
            eta_0=0.12,
            avg_samples_per_round=300,
            reward_range=(0.55, 1.0),
            seed=seed,
        ),
        keep_checkpoint_policies=True,
    )
    cfsp_curve = []
    b_out_monotonic = True
    b_out_valid = True
    prev_b = 1.01
    for cp in cfsp_res.checkpoints:
        vA, _ = game.exact_best_response_A(cp.sigma_D_eval)
        vD_loss, _ = game.exact_best_response_D(cp.sigma_A_eval)
        nash_conv = max(0.0, vA - vD_loss)
        w_best, _ = game.exact_best_response_A(cp.best_sigma_D)
        best_gap = max(0.0, w_best - nash.value)
        if cp.B_out_norm > prev_b + 1e-12:
            b_out_monotonic = False
        if cp.B_out_norm + 1e-9 < best_gap:
            b_out_valid = False
        prev_b = cp.B_out_norm
        cfsp_curve.append({
            "episodes": cp.total_episodes,
            "nash_conv": nash_conv,
            "best_gap": best_gap,
            "B_out_norm": cp.B_out_norm,
            "v_hi_A_min": cp.v_hi_A_min,
            "v_hi_D_min": cp.v_hi_D_min,
        })

    def _eval_solver_curve(res_obj) -> List[Dict[str, float]]:
        pts = []
        for eps, pD, pA in res_obj.curve:
            vA, _ = game.exact_best_response_A(pD)
            vD_loss, _ = game.exact_best_response_D(pA)
            pts.append({
                "episodes": eps,
                "nash_conv": max(0.0, vA - vD_loss),
                "defender_gap": max(0.0, vA - nash.value),
            })
        return pts

    b7_res = run_B7_uncertified_fsp(adapter, total_budget=total_budget, n_rounds=10, seed=seed, keep_curve=True)
    b8_res = run_B8_psro(adapter, total_budget=total_budget, n_iters=6, eval_per_pair=200, seed=seed, keep_curve=True)
    b9_res = run_B9_osmccfr(adapter, total_budget=total_budget, seed=seed, keep_curve=True, n_snapshots=10)

    return {
        "exact_V_star": nash.value,
        "certified_fsp": cfsp_curve,
        "B_out_monotonic": b_out_monotonic,
        "B_out_always_ge_true_gap": b_out_valid,
        "B7_uncertified_fsp": _eval_solver_curve(b7_res),
        "B8_psro": _eval_solver_curve(b8_res),
        "B9_osmccfr": _eval_solver_curve(b9_res),
    }


# ---------------------------------------------------------------------------
# E3: Main Comparison on Tier B (T=5, all B0–B9 + Certified FSP)
# ---------------------------------------------------------------------------

def run_E3_main_comparison(
    cfg: Optional[ScenarioConfig] = None,
    train_budget: int = 80_000,
    eval_orlc_budget: int = 40_000,
    eval_lo_episodes: int = 1200,
    n_seeds: int = 3,
    use_tight_range: bool = True,
) -> Dict[str, Any]:
    """E3: Compare Certified FSP vs B0–B9 under identical training budget and unified [W_lo, W_hi] protocol."""
    cfg = cfg if cfg is not None else ScenarioConfig()
    adapter = TierBAdapter(cfg)
    post_table = B3LikelihoodGreedyPolicy.fit_bayesian_classifier(cfg)
    # Deterministic physical lower bound on J/J_max: J_lo >= 0.60 (baseline J^0/J_max = 0.646)
    r_range = (0.60, 1.0) if use_tight_range else (0.0, 1.0)

    # Tune B4r temperature on a separate validation seed by W_lo (per §2 TIP!)
    best_temp = 0.6
    best_val_wlo = 1e9
    scripted = make_scripted_attacks(cfg)
    for cand_temp in (0.3, 0.6, 1.2):
        cand_pol = B4rRandomizedIndexPolicy(cfg, post_table, temperature=cand_temp)
        worst_lcb = max(
            evaluate_pair_crn(cfg, cand_pol, fn, n_episodes=300, seed_start=600_000).lcb95_dJ
            for k, fn in scripted.items() if k != "idle"
        )
        if worst_lcb < best_val_wlo:
            best_val_wlo = worst_lcb
            best_temp = cand_temp

    methods_order = [
        "Certified_FSP", "B0_idle", "B1_uniform", "B2_age_first_S",
        "B3_likelihood_greedy", "B4_impact_index", "B4r_randomized_index",
        "B5_nominal_BR", "B6_attack_lib", "B7_uncertified_FSP", "B8_PSRO", "B9_OSM_CCFR",
    ]
    n_methods = len(methods_order)
    delta_eval = 0.05 / float(n_methods * max(1, n_seeds))

    per_method_reports: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods_order}
    cfsp_diag: List[Dict[str, Any]] = []

    for s in range(n_seeds):
        seed = 2000 + s * 101

        # Train learning methods with identical train_budget
        cfsp_res = run_certified_fsp(
            adapter,
            CertifiedFSPConfig(
                total_budget=train_budget,
                delta_tr=0.05,
                max_rounds=10,
                round_cap_base=max(1500, train_budget // 14),
                eta_0=0.18,
                avg_samples_per_round=max(200, train_budget // 160),
                reward_range=r_range,
                zero_det_radius=use_tight_range,
                use_bernstein_terminal=use_tight_range,
                seed=seed,
            ),
        )
        b5_pol = train_B5_nominal_br(cfg, total_budget=train_budget, seed=seed)
        b6_pol = train_B6_attack_library(cfg, total_budget=train_budget, seed=seed)
        b7_res = run_B7_uncertified_fsp(adapter, total_budget=train_budget, n_rounds=10, seed=seed)
        b8_res = run_B8_psro(adapter, total_budget=train_budget, n_iters=6, eval_per_pair=150, seed=seed)
        b9_res = run_B9_osmccfr(adapter, total_budget=train_budget, seed=seed)

        extra_attackers = {
            "B7_atk": b7_res.policy_A,
            "B8_atk": b8_res.policy_A,
            "B9_atk": b9_res.policy_A,
            "CFSP_atk": cfsp_res.output_policy_A,
        }

        defenders: Dict[str, BaseDefenderPolicy] = {
            "Certified_FSP": TabularDefenderWrapper("Certified_FSP", cfsp_res.output_policy_D),
            "B0_idle": B0IdlePolicy(),
            "B1_uniform": B1UniformPolicy(),
            "B2_age_first_S": B2AgeFirstSPolicy(cfg),
            "B3_likelihood_greedy": B3LikelihoodGreedyPolicy(cfg, post_table),
            "B4_impact_index": B4ImpactWeightedPolicy(cfg, post_table),
            "B4r_randomized_index": B4rRandomizedIndexPolicy(cfg, post_table, temperature=best_temp),
            "B5_nominal_BR": TabularDefenderWrapper("B5_nominal_BR", b5_pol),
            "B6_attack_lib": TabularDefenderWrapper("B6_attack_lib", b6_pol),
            "B7_uncertified_FSP": TabularDefenderWrapper("B7_uncertified_FSP", b7_res.policy_D),
            "B8_PSRO": TabularDefenderWrapper("B8_PSRO", b8_res.policy_D),
            "B9_OSM_CCFR": TabularDefenderWrapper("B9_OSM_CCFR", b9_res.policy_D),
        }

        for mname, dpol in defenders.items():
            rep = evaluate_defender_unified(
                cfg=cfg,
                defender=dpol,
                n_eval_orlc=eval_orlc_budget,
                n_eval_lo=eval_lo_episodes,
                n_eval_j0=10_000,
                delta_eval=delta_eval,
                extra_attackers=extra_attackers,
                reward_range=r_range,
                zero_det_radius=use_tight_range,
                use_bernstein_terminal=use_tight_range,
                seed=seed + hash(mname) % 10000,
            )
            per_method_reports[mname].append({
                "seed": seed,
                "W_lo": rep.W_lo,
                "W_hi": rep.W_hi,
                "v_hi_A": rep.v_hi_A,
                "strongest_attacker": rep.strongest_attacker_name,
                "idle_overhead_dJ": rep.idle_overhead_dJ,
                "nominal_S1_dJ": rep.nominal_dJ.get("S1_jam_L1", 0.0),
                "nominal_S3_dJ": rep.nominal_dJ.get("S3_decoy_cooldown", 0.0),
                "braking_prob": rep.worst_op_stats.braking_prob,
                "false_switches": rep.worst_op_stats.mean_false_switches,
                "cooldown_hits": rep.worst_op_stats.mean_cooldown_hits,
                "propagation_ratio": rep.worst_op_stats.propagation_ratio,
                "fallback_rate": rep.fallback_rate,
            })

        cfsp_diag.append({
            "seed": seed,
            "B_out_over_Jmax": cfsp_res.B_out_norm,
            "v_hi_A_min": cfsp_res.v_hi_A_min,
            "v_hi_D_min": cfsp_res.v_hi_D_min,
            "rounds": cfsp_res.rounds_completed,
            "stop_reason": cfsp_res.stop_reason,
            "stored_histories_D": cfsp_res.stored_histories_D,
            "stored_histories_A": cfsp_res.stored_histories_A,
        })

    # Aggregate summary + certified separation + paired Holm-corrected tests
    summary: Dict[str, Any] = {}
    ours_wlo = [r["W_lo"] for r in per_method_reports["Certified_FSP"]]
    ours_whi = [r["W_hi"] for r in per_method_reports["Certified_FSP"]]
    pvals = []
    cmp_names = []

    for mname in methods_order:
        reps = per_method_reports[mname]
        w_los = [r["W_lo"] for r in reps]
        w_his = [r["W_hi"] for r in reps]
        idle_oh = [r["idle_overhead_dJ"] for r in reps]
        sep_count = sum(1 for oh, bl in zip(ours_whi, w_los) if oh < bl)
        summary[mname] = {
            "W_lo_mean": float(np.mean(w_los)),
            "W_hi_mean": float(np.mean(w_his)),
            "idle_overhead_mean": float(np.mean(idle_oh)),
            "nominal_S1_mean": float(np.mean([r["nominal_S1_dJ"] for r in reps])),
            "nominal_S3_mean": float(np.mean([r["nominal_S3_dJ"] for r in reps])),
            "braking_prob_mean": float(np.mean([r["braking_prob"] for r in reps])),
            "false_switches_mean": float(np.mean([r["false_switches"] for r in reps])),
            "certified_sep_rate": sep_count / max(1, n_seeds) if mname != "Certified_FSP" else None,
        }
        if mname != "Certified_FSP":
            md, clo, chi, pv = paired_bootstrap_ci(ours_wlo, w_los, seed=42)
            summary[mname]["paired_diff_W_lo"] = {"mean": md, "ci95": [clo, chi], "p_raw": pv}
            pvals.append(pv)
            cmp_names.append(mname)

    adj_p = holm_correction(pvals)
    for mname, ap in zip(cmp_names, adj_p):
        summary[mname]["paired_diff_W_lo"]["p_holm"] = ap

    return {
        "tuned_B4r_temp": best_temp,
        "summary": summary,
        "cfsp_diagnostics": cfsp_diag,
        "per_method_reports": per_method_reports,
        "non_trivial_B_out_rate": float(np.mean([d["B_out_over_Jmax"] < 1.0 for d in cfsp_diag])),
    }


# ---------------------------------------------------------------------------
# E4: Mechanism Attribution & E4' Negative Control
# ---------------------------------------------------------------------------

def run_E4_mechanisms_and_neg_control(
    train_budget: int = 40_000,
    eval_orlc_budget: int = 8_000,
    eval_lo_episodes: int = 800,
    seed: int = 3000,
) -> Dict[str, Any]:
    """E4: Disable one mechanism M1–M5 at a time; E4': known public nominal attack (price of robustness)."""
    variants = {
        "full_M1_M5": MechanismFlags(),
        "no_beta_M3a": MechanismFlags(attacker_observes_beta=False),
        "fixed_l1_M2a": MechanismFlags(fixed_attack_duration=1),
        "fixed_l2_M2b": MechanismFlags(fixed_attack_duration=2),
        "no_cooldown_M3b": MechanismFlags(enable_cooldown=False),
        "loose_headway_M1": MechanismFlags(enable_timing_tightness=False),
        "no_outage_M4": MechanismFlags(enable_benign_outage=False),
        "infinite_tokens": MechanismFlags(infinite_tokens=True),
    }

    results: Dict[str, Any] = {"E4_mechanisms": {}, "E4_prime_neg_control": {}}

    for vname, mflags in variants.items():
        cfg = ScenarioConfig(mechanisms=mflags)
        adapter = TierBAdapter(cfg)
        post = B3LikelihoodGreedyPolicy.fit_bayesian_classifier(cfg, n_samples=400)

        cfsp = run_certified_fsp(
            adapter,
            CertifiedFSPConfig(
                total_budget=train_budget,
                delta_tr=0.05,
                max_rounds=8,
                round_cap_base=max(1000, train_budget // 12),
                eta_0=0.20,
                avg_samples_per_round=200,
                reward_range=(0.60, 1.0),
                seed=seed,
            ),
        )
        b4 = B4ImpactWeightedPolicy(cfg, post)
        b5 = train_B5_nominal_br(cfg, total_budget=train_budget, seed=seed)

        extra = {"CFSP_atk": cfsp.output_policy_A}
        rep_ours = evaluate_defender_unified(cfg, TabularDefenderWrapper("CFSP", cfsp.output_policy_D), n_eval_orlc=eval_orlc_budget, n_eval_lo=eval_lo_episodes, n_eval_j0=4000, extra_attackers=extra, reward_range=(0.60, 1.0), seed=seed)
        rep_b4 = evaluate_defender_unified(cfg, b4, n_eval_orlc=eval_orlc_budget, n_eval_lo=eval_lo_episodes, n_eval_j0=4000, extra_attackers=extra, reward_range=(0.60, 1.0), seed=seed)
        rep_b5 = evaluate_defender_unified(cfg, TabularDefenderWrapper("B5", b5), n_eval_orlc=eval_orlc_budget, n_eval_lo=eval_lo_episodes, n_eval_j0=4000, extra_attackers=extra, reward_range=(0.60, 1.0), seed=seed)

        results["E4_mechanisms"][vname] = {
            "ours_W_lo": rep_ours.W_lo,
            "ours_W_hi": rep_ours.W_hi,
            "B4_W_lo": rep_b4.W_lo,
            "B5_W_lo": rep_b5.W_lo,
            "adv_over_B4": rep_b4.W_lo - rep_ours.W_lo,
            "adv_over_B5": rep_b5.W_lo - rep_ours.W_lo,
        }

        if vname == "full_M1_M5":
            # E4' Negative control: known public nominal attack (S1_jam_L1)
            attacks = make_scripted_attacks(cfg)
            st_ours_nom = evaluate_pair_crn(cfg, TabularDefenderWrapper("CFSP", cfsp.output_policy_D), attacks["S1_jam_L1"], n_episodes=eval_lo_episodes)
            st_b5_nom = evaluate_pair_crn(cfg, TabularDefenderWrapper("B5", b5), attacks["S1_jam_L1"], n_episodes=eval_lo_episodes)
            results["E4_prime_neg_control"] = {
                "B5_nominal_dJ": st_b5_nom.mean_dJ,
                "ours_nominal_dJ": st_ours_nom.mean_dJ,
                "price_of_robustness": st_ours_nom.mean_dJ - st_b5_nom.mean_dJ,
            }

    return results


# ---------------------------------------------------------------------------
# E5: Algorithm Ablations (A1–A6 + §7 Optional Tightenings)
# ---------------------------------------------------------------------------

def run_E5_ablations(
    train_budget: int = 50_000,
    eval_orlc_budget: int = 8_000,
    eval_lo_episodes: int = 800,
    seed: int = 4000,
) -> Dict[str, Any]:
    """E5: Run full Certified FSP, Ablations A1–A6, and §7 optional tightenings."""
    cfg = ScenarioConfig()
    adapter = TierBAdapter(cfg)

    ablation_configs = {
        "Full_Certified_FSP": CertifiedFSPConfig(total_budget=train_budget, delta_tr=0.05, max_rounds=10, round_cap_base=train_budget // 12, eta_0=0.20, avg_samples_per_round=250, seed=seed),
        "A1_global_ORLC": CertifiedFSPConfig(total_budget=train_budget, delta_tr=0.05, max_rounds=10, round_cap_base=train_budget // 12, eta_0=0.20, avg_samples_per_round=250, ablation_A1_global_bonus=True, seed=seed),
        "A2_default_d_sw": CertifiedFSPConfig(total_budget=train_budget, delta_tr=0.05, max_rounds=10, round_cap_base=train_budget // 12, eta_0=0.20, avg_samples_per_round=250, ablation_A2_default_d_sw=True, seed=seed),
        "A3_biased_avg": CertifiedFSPConfig(total_budget=train_budget, delta_tr=0.05, max_rounds=10, round_cap_base=train_budget // 12, eta_0=0.20, avg_samples_per_round=250, ablation_A3_reuse_search_traj=True, seed=seed),
        "A4_output_last": CertifiedFSPConfig(total_budget=train_budget, delta_tr=0.05, max_rounds=10, round_cap_base=train_budget // 12, eta_0=0.20, avg_samples_per_round=250, ablation_A4_output_last=True, seed=seed),
        "A5_no_round_cap": CertifiedFSPConfig(total_budget=train_budget, delta_tr=0.05, max_rounds=10, round_cap_base=None, eta_0=0.05, avg_samples_per_round=250, ablation_A5_no_round_cap=True, seed=seed),
        "A6_constant_eta": CertifiedFSPConfig(total_budget=train_budget, delta_tr=0.05, max_rounds=10, round_cap_base=train_budget // 12, eta_0=0.35, avg_samples_per_round=250, ablation_A6_constant_eta=True, seed=seed),
        "Opt_Tightened_Sec7": CertifiedFSPConfig(total_budget=train_budget, delta_tr=0.05, max_rounds=10, round_cap_base=train_budget // 12, eta_0=0.20, avg_samples_per_round=250, zero_det_radius=True, use_bernstein_terminal=True, reward_range=(0.60, 1.0), seed=seed),
    }

    out: Dict[str, Any] = {}
    for name, fcfg in ablation_configs.items():
        res = run_certified_fsp(adapter, fcfg)
        rep = evaluate_defender_unified(
            cfg, TabularDefenderWrapper(name, res.output_policy_D),
            n_eval_orlc=eval_orlc_budget, n_eval_lo=eval_lo_episodes, n_eval_j0=4000,
            reward_range=(0.60, 1.0), seed=seed,
        )
        out[name] = {
            "B_out_over_Jmax": res.B_out_norm,
            "v_hi_A_min": res.v_hi_A_min,
            "v_hi_D_min": res.v_hi_D_min,
            "rounds_completed": res.rounds_completed,
            "stop_reason": res.stop_reason,
            "W_lo": rep.W_lo,
            "W_hi": rep.W_hi,
            "stored_histories_D": res.stored_histories_D,
        }
    return out


# ---------------------------------------------------------------------------
# E6: Scalability Boundary (T, anom_levels, beta_bins, M)
# ---------------------------------------------------------------------------

def run_E6_scalability(
    budget_probe: int = 30_000,
    n_phi_eps: int = 2000,
    seed: int = 5000,
) -> Dict[str, Any]:
    """E6: Map scalability boundary across T, encoding granularity, and link count M (Section V-F)."""
    base = ScenarioConfig()

    def _probe(label: str, cfg: ScenarioConfig) -> Dict[str, Any]:
        # Estimate Phi_A, Phi_D via rollouts
        env = FastCBTCEnv(cfg)
        rng = np.random.default_rng(seed)
        hD_cnt: List[Dict[Tuple[int, ...], int]] = [defaultdict(int) for _ in range(cfg.T)]
        hA_cnt: List[Dict[Tuple[int, ...], int]] = [defaultdict(int) for _ in range(cfg.T)]
        A_D, A_A = cfg.num_defender_actions, cfg.num_attacker_actions
        for ep in range(n_phi_eps):
            oD, oA, bmD, bmA = env.reset(300_000 + ep)
            hD, hA = (oD,), (oA,)
            for sl in range(cfg.T):
                hD_cnt[sl][hD] += 1
                hA_cnt[sl][hA] += 1
                vaD = [a for a in range(A_D) if (bmD >> a) & 1]
                vaA = [a for a in range(A_A) if (bmA >> a) & 1]
                aD = vaD[int(rng.integers(0, len(vaD)))]
                aA = vaA[int(rng.integers(0, len(vaA)))]
                oD, oA, bmD, bmA, term, _ = env.step(aD, aA)
                if not term:
                    hD = hD + (aD, oD)
                    hA = hA + (aA, oA)
        phi_D = sum(sum(math.sqrt(c / n_phi_eps) for c in d.values()) for d in hD_cnt)
        phi_A = sum(sum(math.sqrt(c / n_phi_eps) for c in d.values()) for d in hA_cnt)

        d_D, d_A = cfg.structural_support_bounds()
        c_bar_D = 0.5 * (d_D * math.log(2.0) + 35.0)
        c_bar_A = 0.5 * (d_A * math.log(2.0) + 35.0)
        pred_eps_eta02 = 4.0 * c_bar_D * (phi_D ** 2) / (0.20 ** 2)

        adapter = TierBAdapter(cfg)
        res = run_certified_fsp(
            adapter,
            CertifiedFSPConfig(
                total_budget=budget_probe,
                delta_tr=0.05,
                max_rounds=6,
                round_cap_base=max(1000, budget_probe // 8),
                eta_0=0.20,
                avg_samples_per_round=150,
                reward_range=(0.55, 1.0),
                zero_det_radius=True,
                use_bernstein_terminal=True,
                seed=seed,
            ),
        )
        return {
            "label": label,
            "T": cfg.T,
            "M": cfg.num_links,
            "anom_levels": cfg.anom_levels,
            "beta_bins": cfg.beta_bins,
            "d_sw_D": d_D,
            "d_sw_A": d_A,
            "Phi_D": phi_D,
            "Phi_A": phi_A,
            "predicted_eps_B_le_0.2": pred_eps_eta02,
            "B_out_over_Jmax": res.B_out_norm,
            "v_hi_A_min": res.v_hi_A_min,
            "trivial": res.B_out_norm >= 0.999,
        }

    sweep_T = [_probe(f"T={T_val}", base.scaled_for_horizon(T_val)) for T_val in (3, 4, 5, 6, 8)]

    sweep_anom = []
    for al in (2, 3, 5):
        c = copy.deepcopy(base)
        c.anom_levels = al
        sweep_anom.append(_probe(f"anom={al}", c))

    sweep_beta = []
    for bb in (2, 3, 5):
        c = copy.deepcopy(base)
        c.beta_bins = bb
        sweep_beta.append(_probe(f"beta={bb}", c))

    sweep_M = []
    for M_val in (2, 3):
        c = copy.deepcopy(base)
        c.num_links = M_val
        sweep_M.append(_probe(f"M={M_val}", c))

    return {
        "sweep_T": sweep_T,
        "sweep_anom": sweep_anom,
        "sweep_beta": sweep_beta,
        "sweep_M": sweep_M,
    }


# ---------------------------------------------------------------------------
# E7: Out-of-Model Stress Tests (Explicitly outside Theorem 1 guarantee!)
# ---------------------------------------------------------------------------

def run_E7_stress_tests(
    trained_policy_D: Optional[TabularPolicy] = None,
    train_budget: int = 40_000,
    eval_lo_episodes: int = 800,
    seed: int = 6000,
) -> Dict[str, Any]:
    """E7: Evaluate nominal-model-trained Defender policy under out-of-model stressors (Section III-F)."""
    nom_cfg = ScenarioConfig()
    if trained_policy_D is None:
        res = run_certified_fsp(
            TierBAdapter(nom_cfg),
            CertifiedFSPConfig(
                total_budget=train_budget,
                delta_tr=0.05,
                max_rounds=8,
                round_cap_base=train_budget // 10,
                eta_0=0.20,
                avg_samples_per_round=200,
                reward_range=(0.60, 1.0),
                seed=seed,
            ),
        )
        trained_policy_D = res.output_policy_D

    def_wrap = TabularDefenderWrapper("Certified_FSP_nominal_trained", trained_policy_D)
    post = B3LikelihoodGreedyPolicy.fit_bayesian_classifier(nom_cfg, n_samples=500)

    stressors = {
        "nominal_in_model": ScenarioConfig(),
        "unquantized_beta": ScenarioConfig(mechanisms=MechanismFlags(unquantized_beta=True)),
        "dual_link_attack": ScenarioConfig(mechanisms=MechanismFlags(allow_dual_link_attack=True)),
        "double_outage_rate": ScenarioConfig(mechanisms=MechanismFlags(outage_rate_multiplier=2.0)),
        "detector_TPR_minus_10pp": ScenarioConfig(),
    }
    stressors["detector_TPR_minus_10pp"].detector.tpr_shift = -0.10

    out: Dict[str, Any] = {
        "disclaimer": "OUT-OF-MODEL STRESS TEST (Section III-F): performance degradation only; no Theorem 1 guarantee claimed.",
        "cases": {},
    }

    for sname, scfg in stressors.items():
        b4 = B4ImpactWeightedPolicy(scfg, post)
        attacks = make_scripted_attacks(scfg)
        # Include dual-link jamming script when allowed
        if scfg.mechanisms.allow_dual_link_attack:
            dual_a = 1 + 4 * scfg.num_links
            attacks["S_dual_jam"] = lambda h, m, u, da=dual_a: da if ((len(h) - 1) // 2 == 1 and da < len(m) and m[da]) else 0

        ours_worst = max(
            evaluate_pair_crn(scfg, def_wrap, fn, n_episodes=eval_lo_episodes, seed_start=750_000).mean_dJ
            for k, fn in attacks.items() if k != "idle"
        )
        b4_worst = max(
            evaluate_pair_crn(scfg, b4, fn, n_episodes=eval_lo_episodes, seed_start=750_000).mean_dJ
            for k, fn in attacks.items() if k != "idle"
        )
        ours_idle = evaluate_pair_crn(scfg, def_wrap, attacks["idle"], n_episodes=eval_lo_episodes, seed_start=750_000).mean_dJ
        out["cases"][sname] = {
            "ours_worst_scripted_dJ": ours_worst,
            "B4_worst_scripted_dJ": b4_worst,
            "ours_idle_overhead_dJ": ours_idle,
        }

    return out
