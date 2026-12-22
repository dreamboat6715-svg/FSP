"""Unified multi-core experiment suite implementing E1–E5 of fsp_comparison_experiment_design.md.

Strictly aligned with CBTC_FSP_CN.md (Eq. 1–21, Tables II–IV, Algorithm 1, Theorems 1–2,
Section III-F out-of-model boundary, and Section V-F computational scalability boundary).

Experiments:
  - Pre-calibration: Verifies N1–N5 non-degeneracy, exact RPS payoff matrix, and d_sw assertions.
  - E1 (Tier A Exact Game): Theorem 1 simultaneous coverage (delta_tr in {0.05, 0.20}),
    Theorem 2 convergence (Algorithm 1 vs B5 Vanilla FSP vs B6 OS-MCCFR), and B5 self-evaluation
    underestimation bias Delta_under against exact HiGHS LP ground truth.
  - E2 (Tier B Main Comparison): Certified FSP vs B0–B6 + B3-Rand under identical training budget
    N_max across multiple seeds, unified [W_lo, W_hi] protocol, Delta_under, operational CBTC
    metrics, paired bootstrap 95% CI + Holm correction, and Figure 3 policy heatmap data.
  - E3 (Tier B Mechanism Attribution & Negative Control): Single-factor mechanism ablations
    (Certified FSP vs B3 vs B4a) + public fixed-attack S1 negative control (Price of Robustness).
  - E4 (Tier B Algorithm Ablations A1–A4): Global bound (A1), default loose support (A2),
    biased supervised averaging (A3), last-round output / no round cap (A4a/A4b), and [0,1] range.
  - E5 (Tier B Scalability Boundary & Out-of-Model Stress Tests): Horizon T in {3,4,5,6,8},
    encoding granularity (2/3/5), M in {2,3}, plus Section III-F out-of-model stressors.
"""

from __future__ import annotations

import copy
import json
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .baselines import run_B7_uncertified_fsp, run_B9_osmccfr
from .certified_fsp import CertifiedFSPConfig, run_certified_fsp
from .config import (
    ATK_DECOY,
    ATK_JAM,
    ATK_REPLAY,
    ScenarioConfig,
    canonical_config,
    encode_attacker_action,
    encode_defender_action,
)
from .evaluation import holm_correction, paired_bootstrap_ci
from .fast_orlc import (
    OPP_B0_IDLE,
    OPP_B1_AFS,
    OPP_B2_PLG,
    OPP_B3_IUI,
    OPP_B3_RAND,
    OPP_SCRIPT_IDLE,
    OPP_SCRIPT_MIX,
    OPP_SCRIPT_S1,
    OPP_SCRIPT_S2,
    OPP_SCRIPT_S3,
    OPP_SCRIPT_S4,
    OPP_SCRIPT_S5,
    OPP_SCRIPT_S6,
    OPP_TRIE,
    compile_policy_to_trie,
    extract_tabular_policy_from_tree,
    nb_eval_pair_crn_batch,
    nb_run_orlc_tier_b,
)
from .fast_sim import FastCBTCEnv, nb_batch_fixed_rollout, pack_params
from .fast_solvers import (
    FastCFSPConfig,
    run_fast_B4a_nominal_rl,
    run_fast_B4b_dr_rl,
    run_fast_B5_vanilla_fsp,
    run_fast_B6_osmccfr,
    run_fast_certified_fsp,
)
from .heatmap import summarize_policy_heatmap
from .observations import SupportTracker, TabularPolicy
from .orlc import TierAAdapter
from .simulator import CBTCSimulator
from .tier_a import TierAConfig, TierAGame


SCRIPT_LIST = [
    ("S1_PersistJamL1", OPP_SCRIPT_S1),
    ("S2_HitRunL1", OPP_SCRIPT_S2),
    ("S3_DecoyCooldown", OPP_SCRIPT_S3),
    ("S4_DecoySlotLock", OPP_SCRIPT_S4),
    ("S5_DelaySplit", OPP_SCRIPT_S5),
    ("S6_CrossLink", OPP_SCRIPT_S6),
]


# ---------------------------------------------------------------------------
# Helpers: Baseline J^0, Bayesian Posterior Fitting, Heuristic Validation Tuning
# ---------------------------------------------------------------------------

def estimate_j0_fast(
    cfg: ScenarioConfig,
    n_episodes: int = 100_000,
    delta: float = 0.004,
    reward_range: Tuple[float, float] = (0.75, 1.0),
    seed_start: int = 900_000_000,
) -> Tuple[float, float]:
    """Fast parallel Numba baseline J^0 mean & Hoeffding lower bound."""
    ip, fp, atk_meta, det_probs = pack_params(cfg)
    seeds = np.arange(seed_start, seed_start + n_episodes, dtype=np.int64)
    r_samples = nb_batch_fixed_rollout(
        seeds, ip, fp, atk_meta, det_probs,
        np.zeros(cfg.T, dtype=np.int64), np.zeros(cfg.T, dtype=np.int64),
    )
    J_samples = r_samples * cfg.J_max
    mean_J0 = float(J_samples.mean())
    width = (reward_range[1] - reward_range[0]) * cfg.J_max
    hoeff = width * math.sqrt(math.log(1.0 / max(delta, 1e-12)) / (2.0 * max(1, n_episodes)))
    return mean_J0, max(0.0, mean_J0 - hoeff)


def fit_bayesian_posterior_table(cfg: ScenarioConfig, n_episodes: int = 6_000, seed: int = 1234) -> np.ndarray:
    """Offline independent calibration of P(attack on link m | anom_level af) for B2 (PLG) & B3 (IUI)."""
    sim = CBTCSimulator(cfg)
    rng = np.random.default_rng(seed)
    counts = np.ones((cfg.num_links, cfg.anom_levels), dtype=np.float64) * 2.0  # Laplace prior
    atk_hits = np.ones((cfg.num_links, cfg.anom_levels), dtype=np.float64)
    A_A = cfg.num_attacker_actions

    for ep in range(n_episodes):
        obs = sim.reset(80_000 + ep)
        for sl in range(cfg.T):
            if sl > 0:
                for m in range(cfg.num_links):
                    af = obs.obs_D[0][m]
                    if 0 <= af < cfg.anom_levels:
                        counts[m, af] += 1.0
                        if sim._prev_slot_atk_mode[m] != 0:
                            atk_hits[m, af] += 1.0
            vaA = [a for a, ok in enumerate(obs.mask_A) if ok]
            # 35% idle episodes, 65% random active attack
            if rng.random() < 0.35:
                aA = 0
            else:
                aA = vaA[int(rng.integers(0, len(vaA)))]
            obs, term, _, _ = sim.step(0, aA)
            if term:
                break
    return atk_hits / counts


def tune_heuristics_on_validation(
    cfg: ScenarioConfig,
    post_table: np.ndarray,
    val_episodes: int = 2_000,
    seed_start: int = 600_000,
) -> np.ndarray:
    """Tune B2/B3/B3-Rand hyperparameters on a separate validation seed by minimizing worst-case W_lo."""
    ip, fp, atk_meta, det_probs = pack_params(cfg)
    empty_D = compile_policy_to_trie(None, cfg.num_defender_actions)
    empty_A = compile_policy_to_trie(None, cfg.num_attacker_actions)
    seeds_val = np.arange(seed_start, seed_start + val_episodes, dtype=np.int64)

    def _worst_lcb(mode: int, hp: np.ndarray) -> float:
        worst = -1e9
        for _, sm in SCRIPT_LIST:
            dJ, *_ = nb_eval_pair_crn_batch(
                seeds_val, ip, fp, atk_meta, det_probs,
                mode, empty_D.edge_start, empty_D.edge_end, empty_D.edge_key, empty_D.edge_dst,
                empty_D.root_obs_key, empty_D.root_nid, empty_D.probs, empty_D.has_probs,
                post_table, hp,
                sm, empty_A.edge_start, empty_A.edge_end, empty_A.edge_key, empty_A.edge_dst,
                empty_A.root_obs_key, empty_A.root_nid, empty_A.probs, empty_A.has_probs,
            )
            lcb = float(dJ.mean() - 1.96 * dJ.std(ddof=1) / math.sqrt(len(dJ)))
            if lcb > worst:
                worst = lcb
        return worst

    # Tune B2 (tau_lo, tau_hi)
    best_b2 = (0.25, 0.65)
    best_b2_v = 1e9
    for t_lo, t_hi in [(0.15, 0.50), (0.25, 0.65), (0.35, 0.75), (0.20, 0.85)]:
        hp = np.array([t_lo, t_hi, 0.45, 0.55, 0.60], dtype=np.float64)
        v = _worst_lcb(OPP_B2_PLG, hp)
        if v < best_b2_v:
            best_b2_v = v
            best_b2 = (t_lo, t_hi)

    # Tune B3 thresh
    best_th = 0.45
    best_th_v = 1e9
    for th in (0.30, 0.45, 0.70, 1.00):
        hp = np.array([best_b2[0], best_b2[1], th, 0.55, 0.60], dtype=np.float64)
        v = _worst_lcb(OPP_B3_IUI, hp)
        if v < best_th_v:
            best_th_v = v
            best_th = th

    # Tune B3-Rand temperature
    best_temp = 0.60
    best_temp_v = 1e9
    for temp in (0.25, 0.50, 0.80, 1.20, 1.80):
        hp = np.array([best_b2[0], best_b2[1], best_th, 0.55, temp], dtype=np.float64)
        v = _worst_lcb(OPP_B3_RAND, hp)
        if v < best_temp_v:
            best_temp_v = v
            best_temp = temp

    return np.array([best_b2[0], best_b2[1], best_th, 0.55, best_temp], dtype=np.float64)


# ---------------------------------------------------------------------------
# Pre-calibration: Verify N1–N5, RPS Payoff Matrix, and d_sw Runtime Assertions
# ---------------------------------------------------------------------------

def run_pre_calibration(cfg: Optional[ScenarioConfig] = None, n_phi_episodes: int = 8_000, seed: int = 0) -> Dict[str, Any]:
    """Verify N1–N5 non-degeneracy criteria, exact RPS payoff matrix, and tight d_sw bounds."""
    cfg = cfg if cfg is not None else canonical_config()

    cfg_det = copy.deepcopy(cfg)
    cfg_det.mechanisms.enable_benign_outage = False
    cfg_det.p_fail = 0.0
    cfg_det.detector.prob_alert_S["jamming"] = 1.0
    cfg_det.detector.prob_alert_L["jamming"] = 1.0
    cfg_det.detector.prob_alert_S["decoy"] = 1.0
    cfg_det.detector.prob_alert_L["decoy"] = 0.0
    sim = CBTCSimulator(cfg_det)

    # N1 check: F_0^D = {0}
    obs0 = sim.reset(1)
    n1_pass = (obs0.mask_D[0] is True) and all(not x for x in obs0.mask_D[1:])

    _, m0 = sim.run_episode(lambda h, m, f, s: 0, lambda h, m, s: 0, episode_seed=1)

    # RPS payoff matrix check (N2, N3, N4, N5)
    defenders = {
        "Idle": lambda h, m, f, s: 0,
        "AlwaysS_L1": lambda h, m, f, s: encode_defender_action(0, "S") if s in (1, 2, 3) else 0,
        "DetL_t1_S_t3": lambda h, m, f, s: encode_defender_action(0, "L") if s == 1 else (encode_defender_action(0, "S") if s == 3 else 0),
        "Idle_t1_S_t23": lambda h, m, f, s: encode_defender_action(0, "S") if s in (2, 3) else 0,
    }
    attackers = {
        "Jam_01": lambda h, m, s: encode_attacker_action(0, ATK_JAM) if s in (0, 1) else 0,
        "Jam_12": lambda h, m, s: encode_attacker_action(0, ATK_JAM) if s in (1, 2) else 0,
        "Decoy_CD_23": lambda h, m, s: (
            encode_attacker_action(0, ATK_DECOY) if s == 0
            else (encode_attacker_action(0, ATK_REPLAY) if s == 1
                  else (encode_attacker_action(0, ATK_JAM) if s in (2, 3) else 0))
        ),
        "Decoy_Lock_12": lambda h, m, s: (
            encode_attacker_action(0, ATK_DECOY) if s == 0
            else (encode_attacker_action(0, ATK_JAM) if s in (1, 2) else 0)
        ),
        "JamL2_12": lambda h, m, s: encode_attacker_action(1, ATK_JAM) if s in (1, 2) else 0,
    }

    rps_matrix: Dict[str, Dict[str, float]] = {}
    cd_rej_decoy_s = 0
    for aname, afn in attackers.items():
        rps_matrix[aname] = {}
        for dname, dfn in defenders.items():
            _, met = sim.run_episode(dfn, afn, episode_seed=1)
            rps_matrix[aname][dname] = round(met.total_J - m0.total_J, 2)
            if aname == "Decoy_CD_23" and dname == "AlwaysS_L1":
                cd_rej_decoy_s = met.cooldown_rejections

    # Stochastic rollout check for right-censoring (<10%), support bounds, and Phi estimates
    env = FastCBTCEnv(cfg)
    rng = np.random.default_rng(seed)
    d_D, d_A = cfg.structural_support_bounds()
    tracker = SupportTracker(d_D, d_A)
    hist_D: List[Dict[Tuple[int, ...], int]] = [{} for _ in range(cfg.T)]
    hist_A: List[Dict[Tuple[int, ...], int]] = [{} for _ in range(cfg.T)]
    comp_rates = []
    A_D, A_A = cfg.num_defender_actions, cfg.num_attacker_actions

    for ep in range(n_phi_episodes):
        oD, oA, bmD, bmA = env.reset(100_000 + ep)
        hD, hA = (oD,), (oA,)
        for sl in range(cfg.T):
            hist_D[sl][hD] = hist_D[sl].get(hD, 0) + 1
            hist_A[sl][hA] = hist_A[sl].get(hA, 0) + 1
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

    phi_D = sum(sum(math.sqrt(c / n_phi_episodes) for c in d.values()) for d in hist_D)
    phi_A = sum(sum(math.sqrt(c / n_phi_episodes) for c in d.values()) for d in hist_A)
    max_obs_D, max_obs_A = tracker.max_observed()

    asym_ratio = rps_matrix["Jam_12"]["Idle"] / max(rps_matrix["JamL2_12"]["Idle"], 1e-9)
    mean_comp = float(np.mean(comp_rates))

    return {
        "baseline_C": m0.completion_times,
        "baseline_J0": m0.total_J,
        "baseline_J0_over_Jmax": m0.total_J / cfg.J_max,
        "baseline_braked": m0.braked,
        "N1_first_slot_admission_pass": n1_pass,
        "N2_S_saves_over_L_and_Idle": (
            rps_matrix["Jam_12"]["AlwaysS_L1"] < rps_matrix["Jam_12"]["Idle"] - 10.0
            and rps_matrix["Jam_12"]["DetL_t1_S_t3"] >= rps_matrix["Jam_12"]["Idle"] - 0.1
        ),
        "N3_decoy_cooldown_breaks_AlwaysS": (
            rps_matrix["Decoy_CD_23"]["AlwaysS_L1"] > rps_matrix["Jam_12"]["AlwaysS_L1"] + 8.0
            and cd_rej_decoy_s >= 1
        ),
        "N3_decoy_slotlock_breaks_DetL": (
            rps_matrix["Decoy_Lock_12"]["DetL_t1_S_t3"] > rps_matrix["Decoy_CD_23"]["DetL_t1_S_t3"] + 10.0
        ),
        "N5_cascade_asymmetry_ratio": round(asym_ratio, 3),
        "N5_right_censoring_rate": round(1.0 - mean_comp, 4),
        "rps_matrix_dJ": rps_matrix,
        "support_bounds": {
            "d_sw_D_proven": d_D,
            "d_sw_A_proven": d_A,
            "max_observed_D": max_obs_D,
            "max_observed_A": max_obs_A,
            "pass": (max_obs_D <= d_D) and (max_obs_A <= d_A),
        },
        "phi_estimates": {
            "Phi_D": round(phi_D, 2),
            "Phi_A": round(phi_A, 2),
        },
    }


# ---------------------------------------------------------------------------
# E1 (Tier A Exact Game): Theorem 1 Coverage + Theorem 2 Convergence + Delta_under
# ---------------------------------------------------------------------------

def _e1_coverage_worker(args):
    """Run one seed of Certified FSP on frozen Tier A exact game and check simultaneous coverage."""
    game, delta_tr, budget_per_seed, round_cap_base, r_range, seed_idx = args
    nash = game.solve_exact_nash()
    adapter = TierAAdapter(game)
    res = run_certified_fsp(
        adapter,
        CertifiedFSPConfig(
            total_budget=budget_per_seed,
            delta_tr=delta_tr,
            max_rounds=10,
            round_cap_base=round_cap_base,
            eta_0=0.08,
            avg_samples_per_round=250,
            reward_range=r_range,
            zero_det_radius=True,
            seed=1000 + seed_idx * 31,
        ),
        keep_checkpoint_policies=True,
    )
    violated = False
    cons_A = []
    cons_D = []
    final_pair = (0.0, 1.0)
    for cp in res.checkpoints:
        vA_star, _ = game.exact_best_response_A(cp.sigma_D_eval)
        vD_star_loss, _ = game.exact_best_response_D(cp.sigma_A_eval)
        vD_star = 1.0 - vD_star_loss
        vA_pi = game.exact_value(cp.sigma_D_eval, cp.br_A_policy)
        vD_pi = 1.0 - game.exact_value(cp.br_D_policy, cp.sigma_A_eval)
        w_best, _ = game.exact_best_response_A(cp.best_sigma_D)
        true_gap = max(0.0, w_best - nash.value)

        ok_A = (cp.v_lo_A - 1e-9 <= vA_pi) and (vA_pi <= vA_star + 1e-9) and (vA_star <= cp.v_hi_A + 1e-9)
        ok_D = (cp.v_lo_D - 1e-9 <= vD_pi) and (vD_pi <= vD_star + 1e-9) and (vD_star <= cp.v_hi_D + 1e-9)
        ok_B = (cp.B_out_norm + 1e-9 >= true_gap)
        if not (ok_A and ok_D and ok_B):
            violated = True

        cons_A.append((cp.v_hi_A - vA_star) / max(1e-9, cp.v_hi_A - cp.v_lo_A))
        cons_D.append((cp.v_hi_D - vD_star) / max(1e-9, cp.v_hi_D - cp.v_lo_D))
        if cp.round_idx == res.rounds_completed:
            final_pair = (float(true_gap), float(cp.B_out_norm))

    return (
        violated,
        float(np.mean(cons_A)) if cons_A else 0.0,
        float(np.mean(cons_D)) if cons_D else 0.0,
        final_pair,
        float(res.B_out_norm),
    )


def _e1_conv_worker(args):
    """Run one convergence seed comparing Alg. 1, B5 Vanilla FSP, and B6 OS-MCCFR on Tier A."""
    game, conv_budget, r_range, s = args
    nash = game.solve_exact_nash()
    adapter = TierAAdapter(game)
    seed_val = 42 + s * 101

    cfsp_res = run_certified_fsp(
        adapter,
        CertifiedFSPConfig(
            total_budget=conv_budget,
            delta_tr=0.05,
            max_rounds=14,
            round_cap_base=3_500,
            eta_0=0.06,
            avg_samples_per_round=250,
            reward_range=r_range,
            zero_det_radius=True,
            seed=seed_val,
        ),
        keep_checkpoint_policies=True,
    )
    c_pts = []
    for cp in cfsp_res.checkpoints:
        vA, _ = game.exact_best_response_A(cp.sigma_D_eval)
        vD_loss, _ = game.exact_best_response_D(cp.sigma_A_eval)
        w_best, _ = game.exact_best_response_A(cp.best_sigma_D)
        self_val = game.exact_value(cp.best_sigma_D, cp.sigma_A_eval)
        c_pts.append({
            "episodes": cp.total_episodes,
            "nash_conv": max(0.0, vA - vD_loss),
            "best_W_q": w_best,
            "best_gap": max(0.0, w_best - nash.value),
            "B_out_norm": cp.B_out_norm,
            "U_loss_norm": cp.v_hi_A_min,
            "self_eval": self_val,
            "delta_under_cert": w_best - cp.v_hi_A_min,
        })

    b5_res = run_B7_uncertified_fsp(adapter, total_budget=conv_budget, n_rounds=14, seed=seed_val, keep_curve=True)
    b5_pts = []
    for eps, pD, pA in b5_res.curve:
        vA, _ = game.exact_best_response_A(pD)
        vD_loss, _ = game.exact_best_response_D(pA)
        self_val = game.exact_value(pD, pA)
        b5_pts.append({
            "episodes": eps,
            "nash_conv": max(0.0, vA - vD_loss),
            "exact_W_q": vA,
            "defender_gap": max(0.0, vA - nash.value),
            "self_eval": self_val,
            "delta_under": vA - self_val,
        })

    b6_res = run_B9_osmccfr(adapter, total_budget=conv_budget, seed=seed_val, keep_curve=True, n_snapshots=14)
    b6_pts = []
    for eps, pD, pA in b6_res.curve:
        vA, _ = game.exact_best_response_A(pD)
        vD_loss, _ = game.exact_best_response_D(pA)
        self_val = game.exact_value(pD, pA)
        b6_pts.append({
            "episodes": eps,
            "nash_conv": max(0.0, vA - vD_loss),
            "exact_W_q": vA,
            "defender_gap": max(0.0, vA - nash.value),
            "self_eval": self_val,
            "delta_under": vA - self_val,
        })

    return c_pts, b5_pts, b6_pts


def run_E1_tier_a(
    n_coverage_seeds: int = 120,
    deltas: Sequence[float] = (0.05, 0.20),
    coverage_budget: int = 35_000,
    conv_budget: int = 120_000,
    n_conv_seeds: int = 5,
    n_workers: int = 4,
) -> Dict[str, Any]:
    """E1: Exact Tier A verification of Theorem 1 coverage, Theorem 2 convergence, and B5 underestimation."""
    t0 = time.perf_counter()
    game = TierAGame.build_from_tier_b(TierAConfig(T=3))
    nash = game.solve_exact_nash()
    r_range = (0.75, 1.0)
    J_max_A = game.base_cfg.J_max

    print(
        f"[E1] Tier A exact LP solved: V*={nash.value:.5f}, dual_gap={nash.dual_gap:.2e}, "
        f"seq_D={len(game.sf.seq_D_to_id)}, seq_A={len(game.sf.seq_A_to_id)}",
        flush=True,
    )

    # Part A: Theorem 1 simultaneous coverage across n_coverage_seeds (parallelized)
    coverage_out: Dict[str, Any] = {}
    ctx = mp.get_context("spawn")
    for delta_tr in deltas:
        tasks = [(game, delta_tr, coverage_budget, 3_500, r_range, s) for s in range(n_coverage_seeds)]
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            results = list(ex.map(_e1_coverage_worker, tasks))
        n_viol = sum(1 for r in results if r[0])
        viol_rate = n_viol / max(1, n_coverage_seeds)
        coverage_out[str(delta_tr)] = {
            "n_seeds": n_coverage_seeds,
            "violated_seeds": n_viol,
            "violation_rate": viol_rate,
            "pass": viol_rate <= delta_tr,
            "mean_conservatism_A": float(np.mean([r[1] for r in results])),
            "mean_conservatism_D": float(np.mean([r[2] for r in results])),
            "mean_B_out_norm": float(np.mean([r[4] for r in results])),
            "scatter_true_gap_vs_B_out": [list(r[3]) for r in results],
        }
        print(
            f"[E1] Coverage delta={delta_tr}: {n_viol}/{n_coverage_seeds} ({100*viol_rate:.2f}%) <= {100*delta_tr:.1f}% "
            f"| mean B_out/Jmax={coverage_out[str(delta_tr)]['mean_B_out_norm']:.4f}",
            flush=True,
        )

    # Part B: Convergence curves & self-evaluation underestimation Delta_under (parallelized!)
    conv_tasks = [(game, conv_budget, r_range, s) for s in range(n_conv_seeds)]
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        conv_results = list(ex.map(_e1_conv_worker, conv_tasks))
    cfsp_curves_all = [r[0] for r in conv_results]
    b5_curves_all = [r[1] for r in conv_results]
    b6_curves_all = [r[2] for r in conv_results]

    # Summary statistics across conv seeds at final budget
    cfsp_final_W = [c[-1]["best_W_q"] for c in cfsp_curves_all]
    cfsp_final_B = [c[-1]["B_out_norm"] for c in cfsp_curves_all]
    b5_final_W = [c[-1]["exact_W_q"] for c in b5_curves_all]
    b5_final_du = [c[-1]["delta_under"] for c in b5_curves_all]
    b6_final_W = [c[-1]["exact_W_q"] for c in b6_curves_all]
    b6_final_du = [c[-1]["delta_under"] for c in b6_curves_all]

    print(
        f"[E1] Convergence ({n_conv_seeds} seeds, {conv_budget:,} eps) done in {time.perf_counter()-t0:.1f}s | "
        f"CFSP W_q={np.mean(cfsp_final_W):.4f}±{np.std(cfsp_final_W):.4f} (B_out={np.mean(cfsp_final_B):.4f}) | "
        f"B5 W_q={np.mean(b5_final_W):.4f}±{np.std(b5_final_W):.4f} (dUnder={np.mean(b5_final_du):+.4f}) | "
        f"B6 W_q={np.mean(b6_final_W):.4f}±{np.std(b6_final_W):.4f} (dUnder={np.mean(b6_final_du):+.4f})",
        flush=True,
    )

    return {
        "exact_V_star": float(nash.value),
        "exact_dual_gap": float(nash.dual_gap),
        "J_max_tier_a": float(J_max_A),
        "coverage": coverage_out,
        "convergence": {
            "certified_fsp_seed0": cfsp_curves_all[0],
            "B5_vanilla_fsp_seed0": b5_curves_all[0],
            "B6_osmccfr_seed0": b6_curves_all[0],
            "certified_fsp_all": cfsp_curves_all,
            "B5_vanilla_fsp_all": b5_curves_all,
            "B6_osmccfr_all": b6_curves_all,
            "final_summary": {
                "CFSP_W_q_mean": float(np.mean(cfsp_final_W)),
                "CFSP_W_q_std": float(np.std(cfsp_final_W)),
                "CFSP_B_out_mean": float(np.mean(cfsp_final_B)),
                "B5_W_q_mean": float(np.mean(b5_final_W)),
                "B5_W_q_std": float(np.std(b5_final_W)),
                "B5_delta_under_mean": float(np.mean(b5_final_du)),
                "B6_W_q_mean": float(np.mean(b6_final_W)),
                "B6_W_q_std": float(np.std(b6_final_W)),
                "B6_delta_under_mean": float(np.mean(b6_final_du)),
            },
        },
    }


# ---------------------------------------------------------------------------
# Unified Fast Tier B Evaluator (Worker for E2, E3, E4, E5)
# ---------------------------------------------------------------------------

def evaluate_defender_fast(
    cfg: ScenarioConfig,
    name: str,
    opp_mode: int,
    policy_D: Optional[TabularPolicy],
    trained_attackers: List[Tuple[str, TabularPolicy]],
    post_table: np.ndarray,
    hparams: np.ndarray,
    j0_low: float,
    eval_orlc_budget: int = 800_000,
    eval_crn_episodes: int = 8_000,
    delta_orlc: float = 0.004,
    reward_range: Tuple[float, float] = (0.75, 1.0),
    self_eval_attacker: Optional[Tuple[str, int, Optional[TabularPolicy]]] = None,
    seed: int = 777,
    run_orlc_cert: bool = True,
) -> Dict[str, Any]:
    """Unified [W_lo, W_hi] + operational metrics + Delta_under evaluation in native Numba."""
    ip, fp, atk_meta, det_probs = pack_params(cfg)
    tr_D = compile_policy_to_trie(policy_D, cfg.num_defender_actions)
    empty_A = compile_policy_to_trie(None, cfg.num_attacker_actions)

    cands: List[Tuple[str, int, Any]] = []
    W_hi = float("nan")
    v_hi_A = float("nan")
    orlc_nodes = 0
    if run_orlc_cert:
        max_n = max(100_000, min(200_000,eval_orlc_budget+5300))
        res = nb_run_orlc_tier_b(
            1, eval_orlc_budget, delta_orlc, 0.004, seed,
            ip, fp, atk_meta, det_probs,
            opp_mode, tr_D.edge_start, tr_D.edge_end, tr_D.edge_key, tr_D.edge_dst,
            tr_D.root_obs_key, tr_D.root_nid, tr_D.probs, tr_D.has_probs,
            post_table, hparams,
            0, 0, 50_000, 1_000,
            reward_range[0], reward_range[1], 1,
            max_n, max_n * 4,
        )
        obs_a, par_a, pact_a, pi_a, _vlo, _vhi, vhimin, _eps, _sc, nn, _ms = res
        v_hi_A = float(vhimin)
        W_hi = cfg.J_max * v_hi_A - j0_low
        orlc_nodes = int(nn)
        orlc_pol = extract_tabular_policy_from_tree(obs_a, par_a, pact_a, pi_a, cfg.num_attacker_actions)
        cands.append(("ORLC_BR", OPP_TRIE, compile_policy_to_trie(orlc_pol, cfg.num_attacker_actions)))

    for sn, sm in SCRIPT_LIST:
        cands.append((sn, sm, empty_A))
    for tn, tp in trained_attackers:
        cands.append((tn, OPP_TRIE, compile_policy_to_trie(tp, cfg.num_attacker_actions)))

    seeds_eval = np.arange(500_000 + seed * 10_000, 500_000 + seed * 10_000 + eval_crn_episodes, dtype=np.int64)

    best_lcb = -1e18
    best_mean = 0.0
    best_aname = ""
    best_brk = 0.0
    best_prop = 0.0
    best_fsw = 0.0
    best_cdr = 0.0
    best_fb = 0.0
    script_means: Dict[str, float] = {}

    for aname, amode, atr in cands:
        dJ, brk, d2, d3, fsw, cdr, fb = nb_eval_pair_crn_batch(
            seeds_eval, ip, fp, atk_meta, det_probs,
            opp_mode, tr_D.edge_start, tr_D.edge_end, tr_D.edge_key, tr_D.edge_dst,
            tr_D.root_obs_key, tr_D.root_nid, tr_D.probs, tr_D.has_probs,
            post_table, hparams,
            amode, atr.edge_start, atr.edge_end, atr.edge_key, atr.edge_dst,
            atr.root_obs_key, atr.root_nid, atr.probs, atr.has_probs,
        )
        m = float(dJ.mean())
        se = float(dJ.std(ddof=1) / math.sqrt(len(dJ)))
        # Per-policy simultaneous lower bounds, including selection among candidates.
        span = cfg.J_max * (reward_range[1] - reward_range[0])
        lcb = max(-span, m - 2*span*math.sqrt(math.log(len(cands)/delta_orlc)/(2*len(dJ))))
        if aname.startswith("S"):
            script_means[aname] = m
        if lcb > best_lcb:
            best_lcb = lcb
            best_mean = m
            best_aname = aname
            best_brk = float(brk.mean())
            md2 = float(d2.mean())
            md3 = float(d3.mean())
            best_prop = (md3 / md2) if md2 > 1e-6 else 0.0
            best_fsw = float(fsw.mean())
            best_cdr = float(cdr.mean())
            best_fb = float(fb.mean())

    # Nominal idle overhead E[Delta J | a = 0]
    dJ0, _, _, _, fsw0, _, fb0 = nb_eval_pair_crn_batch(
        seeds_eval, ip, fp, atk_meta, det_probs,
        opp_mode, tr_D.edge_start, tr_D.edge_end, tr_D.edge_key, tr_D.edge_dst,
        tr_D.root_obs_key, tr_D.root_nid, tr_D.probs, tr_D.has_probs,
        post_table, hparams,
        OPP_SCRIPT_IDLE, empty_A.edge_start, empty_A.edge_end, empty_A.edge_key, empty_A.edge_dst,
        empty_A.root_obs_key, empty_A.root_nid, empty_A.probs, empty_A.has_probs,
    )

    # Self-evaluation loss against training opponent (for Delta_under)
    self_eval_dJ = None
    delta_under = None
    if self_eval_attacker is not None:
        sa_label, sa_mode, sa_pol = self_eval_attacker
        if sa_label == "SCRIPT_MIX":
            self_eval_dJ = float(np.mean(list(script_means.values())))
        elif sa_mode == OPP_TRIE and sa_pol is not None:
            sa_tr = compile_policy_to_trie(sa_pol, cfg.num_attacker_actions)
            dJs, *_ = nb_eval_pair_crn_batch(
                seeds_eval, ip, fp, atk_meta, det_probs,
                opp_mode, tr_D.edge_start, tr_D.edge_end, tr_D.edge_key, tr_D.edge_dst,
                tr_D.root_obs_key, tr_D.root_nid, tr_D.probs, tr_D.has_probs,
                post_table, hparams,
                OPP_TRIE, sa_tr.edge_start, sa_tr.edge_end, sa_tr.edge_key, sa_tr.edge_dst,
                sa_tr.root_obs_key, sa_tr.root_nid, sa_tr.probs, sa_tr.has_probs,
            )
            self_eval_dJ = float(dJs.mean())
        elif sa_label in script_means:
            self_eval_dJ = script_means[sa_label]
        if self_eval_dJ is not None:
            delta_under = best_lcb - self_eval_dJ

    return {
        "name": name,
        "W_lo": float(best_lcb),
        "W_mean": float(best_mean),
        "W_hi": float(W_hi),
        "v_hi_A": float(v_hi_A),
        "strongest_attacker": best_aname,
        "self_eval_dJ": self_eval_dJ,
        "delta_under": delta_under,
        "idle_overhead_dJ": float(dJ0.mean()),
        "idle_false_switches": float(fsw0.mean()),
        "nominal_6script_mean_dJ": float(np.mean(list(script_means.values()))),
        "script_means": script_means,
        "braking_prob": best_brk,
        "propagation_ratio": best_prop,
        "false_switches": best_fsw,
        "cooldown_rejections": best_cdr,
        "fallback_rate": best_fb,
        "idle_fallback_rate": float(fb0.mean()),
        "orlc_nodes_A": orlc_nodes,
    }


# ---------------------------------------------------------------------------
# E2 (Tier B Main Comparison): Certified FSP vs B0–B6 + B3-Rand across seeds
# ---------------------------------------------------------------------------

def _e2_train_worker(args):
    """Train one learning method on a worker process."""
    mname, train_budget, seed, cfsp_kwargs = args
    cfg = canonical_config()
    if mname == "Certified_FSP":
        res = run_fast_certified_fsp(
            cfg, FastCFSPConfig(total_budget=train_budget, delta_tr=0.05, seed=seed, **cfsp_kwargs)
        )
        return mname, res
    elif mname == "B4a_NomRL":
        return mname, run_fast_B4a_nominal_rl(cfg, train_budget, seed=seed)
    elif mname == "B4b_DR_RL":
        return mname, run_fast_B4b_dr_rl(cfg, train_budget, seed=seed)
    elif mname == "B5_VanFSP":
        return mname, run_fast_B5_vanilla_fsp(cfg, train_budget, n_rounds=22, seed=seed)
    elif mname == "B6_OSMCCFR":
        return mname, run_fast_B6_osmccfr(cfg, train_budget, seed=seed)
    raise ValueError(f"Unknown learner {mname}")


def _e2_eval_worker(args):
    """Evaluate one Defender with independent Attacker ORLC + CRN pool on a worker process."""
    (
        mname, mmode, mpol, trained_atks, post_table, hparams, j0_low,
        eval_orlc_budget, eval_crn_episodes, delta_orlc, r_range, sa, eval_seed,
        precomputed_orlc,
    ) = args
    cfg = canonical_config()
    if precomputed_orlc is None:
        rep = evaluate_defender_fast(
            cfg, mname, mmode, mpol, trained_atks, post_table, hparams,
            j0_low=j0_low,
            eval_orlc_budget=eval_orlc_budget,
            eval_crn_episodes=eval_crn_episodes,
            delta_orlc=delta_orlc,
            reward_range=r_range,
            self_eval_attacker=sa,
            seed=eval_seed,
            run_orlc_cert=True,
        )
        return mname, rep
    else:
        # Reuse deterministic/heuristic policy's high-budget ORLC certificate & ORLC_BR attacker,
        # while still evaluating full CRN pool (ORLC_BR + S1..S6 + this seed's CFSP_A/B5_A/B6_A)
        orlc_pol, v_hi_A, W_hi, orlc_nodes = precomputed_orlc
        all_atks = [("ORLC_BR", orlc_pol)] + list(trained_atks)
        rep = evaluate_defender_fast(
            cfg, mname, mmode, mpol, all_atks, post_table, hparams,
            j0_low=j0_low,
            eval_orlc_budget=0,
            eval_crn_episodes=eval_crn_episodes,
            delta_orlc=delta_orlc,
            reward_range=r_range,
            self_eval_attacker=sa,
            seed=eval_seed,
            run_orlc_cert=False,
        )
        rep["v_hi_A"] = v_hi_A
        rep["W_hi"] = W_hi
        rep["orlc_nodes_A"] = orlc_nodes
        return mname, rep


def _e2_certify_heuristic_worker(args):
    """Certify a fixed/heuristic Defender policy once with high-budget Attacker ORLC."""
    mname, mmode, post_table, hparams, j0_low, eval_orlc_budget, delta_orlc, r_range, seed = args
    cfg = canonical_config()
    ip, fp, atk_meta, det_probs = pack_params(cfg)
    empty_D = compile_policy_to_trie(None, cfg.num_defender_actions)
    max_n = min(100_000, max(20_000, eval_orlc_budget // 8))
    res = nb_run_orlc_tier_b(
        1, eval_orlc_budget, delta_orlc, 0.003, seed,
        ip, fp, atk_meta, det_probs,
        mmode, empty_D.edge_start, empty_D.edge_end, empty_D.edge_key, empty_D.edge_dst,
        empty_D.root_obs_key, empty_D.root_nid, empty_D.probs, empty_D.has_probs,
        post_table, hparams,
        0, 0, 50_000, 1_000,
        r_range[0], r_range[1], 1,
        max_n, max_n * 4,
    )
    obs_a, par_a, pact_a, pi_a, _vlo, _vhi, vhimin, _eps, _sc, nn, _ms = res
    v_hi_A = float(vhimin)
    W_hi = cfg.J_max * v_hi_A - j0_low
    orlc_pol = extract_tabular_policy_from_tree(obs_a, par_a, pact_a, pi_a, cfg.num_attacker_actions)
    return mname, (orlc_pol, v_hi_A, W_hi, int(nn))


def run_E2_tier_b_main(
    n_seeds: int = 8,
    train_budget: int = 1_200_000,
    eval_orlc_budget: int = 1_200_000,
    eval_crn_episodes: int = 10_000,
    cfsp_kwargs: Optional[Dict[str, Any]] = None,
    n_workers: int = 4,
    seed_indices: Optional[Sequence[int]] = None,
    cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """E2: Multi-seed Tier B main comparison of Certified FSP vs B0–B6 + B3-Rand with per-seed checkpointing."""
    import pickle

    t0 = time.perf_counter()
    cfg = canonical_config()
    cfsp_kwargs = cfsp_kwargs or {
        "max_rounds": 22,
        "n_0": 4_500,
        "eta_0": 0.18,
        "B_SL": 3_500,
        "reward_range": (0.75, 1.0),
        "zero_det_radius": True,
    }
    r_range = cfsp_kwargs.get("reward_range", (0.75, 1.0))
    delta_orlc = 0.05 / 11.0

    j0_mean, j0_low = estimate_j0_fast(cfg, n_episodes=100_000, delta=delta_orlc, reward_range=r_range)
    post_table = fit_bayesian_posterior_table(cfg, n_episodes=6_000, seed=1234)
    hparams = tune_heuristics_on_validation(cfg, post_table, val_episodes=2_000, seed_start=600_000)

    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

    run_seeds = list(seed_indices) if seed_indices is not None else list(range(n_seeds))
    print(
        f"[E2] J0_mean={j0_mean:.2f}, J0_low={j0_low:.2f} | Tuned hparams={np.round(hparams, 3).tolist()} | "
        f"Running seeds {run_seeds} (train={train_budget:,}, eval_ORLC={eval_orlc_budget:,}) on {n_workers} cores...",
        flush=True,
    )

    ctx = mp.get_context("spawn")

    # Step 1: Certify the 5 deterministic/fixed heuristic policies once in parallel (cached!)
    heur_specs = [
        ("B0_Passive", OPP_B0_IDLE),
        ("B1_AFS", OPP_B1_AFS),
        ("B2_PLG", OPP_B2_PLG),
        ("B3_IUI", OPP_B3_IUI),
        ("B3_Rand", OPP_B3_RAND),
    ]
    heur_cache_path = (cache_dir / "heuristics_cert.pkl") if cache_dir is not None else None
    if heur_cache_path is not None and heur_cache_path.exists():
        with open(heur_cache_path, "rb") as f:
            heur_certs = pickle.load(f)
        print("[E2] Loaded cached heuristic ORLC certificates.", flush=True)
    else:
        t_h = time.perf_counter()
        htasks = [
            (mn, mm, post_table, hparams, j0_low, eval_orlc_budget, delta_orlc, r_range, 700 + i)
            for i, (mn, mm) in enumerate(heur_specs)
        ]
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            heur_certs = dict(ex.map(_e2_certify_heuristic_worker, htasks))
        if heur_cache_path is not None:
            with open(heur_cache_path, "wb") as f:
                pickle.dump(heur_certs, f)
        print(
            f"[E2] Certified 5 heuristics in {time.perf_counter()-t_h:.1f}s: "
            + ", ".join(f"{k}:W_hi={v[2]:.2f}" for k, v in heur_certs.items()),
            flush=True,
        )

    # Step 2: Run each requested seed (parallelizing 5 learners + 5 ORLC evals across n_workers!)
    for s_idx in run_seeds:
        seed_path = (cache_dir / f"seed_{s_idx}.json") if cache_dir is not None else None
        if seed_path is not None and seed_path.exists():
            print(f"  [E2 seed {s_idx}] Already cached at {seed_path}, skipping.", flush=True)
            continue

        ts = time.perf_counter()
        seed = 100 + s_idx * 97
        train_tasks = [
            (mname, train_budget, seed, cfsp_kwargs)
            for mname in ("Certified_FSP", "B4a_NomRL", "B4b_DR_RL", "B5_VanFSP", "B6_OSMCCFR")
        ]
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            trained = dict(ex.map(_e2_train_worker, train_tasks))

        cfsp_res = trained["Certified_FSP"]
        b4a_pol = trained["B4a_NomRL"]
        b4b_pol = trained["B4b_DR_RL"]
        b5_D, b5_A = trained["B5_VanFSP"]
        b6_D, b6_A = trained["B6_OSMCCFR"]

        trained_atks = [
            ("CFSP_A", cfsp_res.output_policy_A),
            ("B5_A", b5_A),
            ("B6_A", b6_A),
        ]

        eval_tasks = [
            ("Certified_FSP", OPP_TRIE, cfsp_res.output_policy_D, trained_atks, post_table, hparams, j0_low,
             eval_orlc_budget, eval_crn_episodes, delta_orlc, r_range,
             ("CFSP_A", OPP_TRIE, cfsp_res.output_policy_A), s_idx * 50 + 1, None),
            ("B4a_NomRL", OPP_TRIE, b4a_pol, trained_atks, post_table, hparams, j0_low,
             eval_orlc_budget, eval_crn_episodes, delta_orlc, r_range,
             ("S1_PersistJamL1", OPP_SCRIPT_S1, None), s_idx * 50 + 2, None),
            ("B4b_DR_RL", OPP_TRIE, b4b_pol, trained_atks, post_table, hparams, j0_low,
             eval_orlc_budget, eval_crn_episodes, delta_orlc, r_range,
             ("SCRIPT_MIX", OPP_SCRIPT_MIX, None), s_idx * 50 + 3, None),
            ("B5_VanFSP", OPP_TRIE, b5_D, trained_atks, post_table, hparams, j0_low,
             eval_orlc_budget, eval_crn_episodes, delta_orlc, r_range,
             ("B5_A", OPP_TRIE, b5_A), s_idx * 50 + 4, None),
            ("B6_OSMCCFR", OPP_TRIE, b6_D, trained_atks, post_table, hparams, j0_low,
             eval_orlc_budget, eval_crn_episodes, delta_orlc, r_range,
             ("B6_A", OPP_TRIE, b6_A), s_idx * 50 + 5, None),
        ]
        for h_i, (hname, hmode) in enumerate(heur_specs):
            eval_tasks.append((
                hname, hmode, None, trained_atks, post_table, hparams, j0_low,
                0, eval_crn_episodes, delta_orlc, r_range,
                None, s_idx * 50 + 10 + h_i, heur_certs[hname],
            ))

        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            reports = dict(ex.map(_e2_eval_worker, eval_tasks))

        cf_rep = reports["Certified_FSP"]
        cf_rep["train_B_out_norm"] = cfsp_res.B_out_norm
        cf_rep["train_B_out_tasks"] = cfsp_res.B_out_tasks
        cf_rep["train_v_hi_A_min"] = cfsp_res.v_hi_A_min
        cf_rep["train_v_hi_D_min"] = cfsp_res.v_hi_D_min
        cf_rep["train_U_loss"] = cfg.J_max * cfsp_res.v_hi_A_min - j0_low
        cf_rep["train_rounds"] = cfsp_res.rounds_completed
        cf_rep["train_stop_reason"] = cfsp_res.stop_reason
        cf_rep["stored_histories_D"] = cfsp_res.stored_histories_D
        cf_rep["stored_histories_A"] = cfsp_res.stored_histories_A
        cf_rep["training_margin"] = cf_rep["train_U_loss"] - cf_rep["W_lo"]

        heatmap_summary = None
        cfsp_checkpoints = None
        if s_idx == 0:
            hm0 = summarize_policy_heatmap(cfsp_res.output_policy_D, cfg, link_idx=0)
            hm1 = summarize_policy_heatmap(cfsp_res.output_policy_D, cfg, link_idx=1)
            heatmap_summary = {
                "link0": {f"{k[0]}_{k[1]}_{k[2]}": v.tolist() for k, v in hm0.items()},
                "link1": {f"{k[0]}_{k[1]}_{k[2]}": v.tolist() for k, v in hm1.items()},
            }
            cfsp_checkpoints = [asdict(cp) for cp in cfsp_res.checkpoints]

        payload = {
            "seed_idx": s_idx,
            "reports": reports,
            "heatmap_seed0": heatmap_summary,
            "cfsp_checkpoints_seed0": cfsp_checkpoints,
        }
        if seed_path is not None:
            seed_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        b3 = reports["B3_IUI"]
        b5 = reports["B5_VanFSP"]
        b6 = reports["B6_OSMCCFR"]
        print(
            f"  [E2 seed {s_idx} in {time.perf_counter()-ts:.1f}s] "
            f"CFSP=[{cf_rep['W_lo']:.2f}, {cf_rep['W_hi']:.2f}] (B_out/Jmax={cf_rep['train_B_out_norm']:.3f}) | "
            f"B3=[{b3['W_lo']:.2f}, {b3['W_hi']:.2f}] | B5=[{b5['W_lo']:.2f}, {b5['W_hi']:.2f}] (dUnder={b5['delta_under']:+.2f}) | "
            f"B6=[{b6['W_lo']:.2f}, {b6['W_hi']:.2f}]",
            flush=True,
        )

    # Step 3: Aggregate all completed seeds (either from cache_dir or current run)
    seed_results = []
    heatmap_data = None
    seed0_checkpoints = None
    if cache_dir is not None:
        for p in sorted(cache_dir.glob("seed_*.json"), key=lambda x: int(x.stem.split("_")[1])):
            d = json.loads(p.read_text(encoding="utf-8"))
            seed_results.append((d["seed_idx"], d["reports"]))
            if d.get("heatmap_seed0") is not None:
                heatmap_data = d["heatmap_seed0"]
            if d.get("cfsp_checkpoints_seed0") is not None:
                seed0_checkpoints = d["cfsp_checkpoints_seed0"]
    else:
        seed_results.append((payload["seed_idx"], payload["reports"]))
        heatmap_data = payload["heatmap_seed0"]
        seed0_checkpoints = payload["cfsp_checkpoints_seed0"]

    actual_n_seeds = len(seed_results)
    methods_order = [
        "Certified_FSP", "B0_Passive", "B1_AFS", "B2_PLG", "B3_IUI",
        "B3_Rand", "B4a_NomRL", "B4b_DR_RL", "B5_VanFSP", "B6_OSMCCFR",
    ]
    per_method: Dict[str, List[Dict[str, Any]]] = {m: [r[1][m] for r in seed_results] for m in methods_order}
    summary: Dict[str, Any] = {}

    cfsp_wlo = [r["W_lo"] for r in per_method["Certified_FSP"]]
    cfsp_whi = [r["W_hi"] for r in per_method["Certified_FSP"]]

    raw_pvals = []
    comp_names = []
    pairwise_stats: Dict[str, Any] = {}

    for m in methods_order:
        rows = per_method[m]
        wlos = [r["W_lo"] for r in rows]
        wmeans = [r["W_mean"] for r in rows]
        whis = [r["W_hi"] for r in rows]
        dus = [r["delta_under"] for r in rows if r["delta_under"] is not None]
        cert_sep = sum(1 for s in range(actual_n_seeds) if cfsp_whi[s] < wlos[s]) / max(1, actual_n_seeds)

        entry = {
            "W_lo_mean": float(np.mean(wlos)),
            "W_lo_std": float(np.std(wlos)),
            "W_mean_avg": float(np.mean(wmeans)),
            "W_hi_mean": float(np.mean(whis)),
            "W_hi_std": float(np.std(whis)),
            "delta_under_mean": float(np.mean(dus)) if dus else None,
            "delta_under_std": float(np.std(dus)) if dus else None,
            "idle_overhead_mean": float(np.mean([r["idle_overhead_dJ"] for r in rows])),
            "nominal_6script_mean": float(np.mean([r["nominal_6script_mean_dJ"] for r in rows])),
            "braking_prob_mean": float(np.mean([r["braking_prob"] for r in rows])),
            "propagation_ratio_mean": float(np.mean([r["propagation_ratio"] for r in rows])),
            "false_switches_mean": float(np.mean([r["false_switches"] for r in rows])),
            "cooldown_rejections_mean": float(np.mean([r["cooldown_rejections"] for r in rows])),
            "fallback_rate_mean": float(np.mean([r["fallback_rate"] for r in rows])),
            "certified_separation_rate_vs_CFSP": cert_sep if m != "Certified_FSP" else None,
            "strongest_attackers": [r["strongest_attacker"] for r in rows],
        }
        if m == "Certified_FSP":
            entry["train_B_out_norm_mean"] = float(np.mean([r["train_B_out_norm"] for r in rows]))
            entry["train_B_out_tasks_mean"] = float(np.mean([r["train_B_out_tasks"] for r in rows]))
            entry["train_U_loss_mean"] = float(np.mean([r["train_U_loss"] for r in rows]))
            entry["training_margin_mean"] = float(np.mean([r["train_U_loss"]-r["W_lo"] for r in rows]))
            entry["stored_histories_D_mean"] = float(np.mean([r["stored_histories_D"] for r in rows]))
            entry["stored_histories_A_mean"] = float(np.mean([r["stored_histories_A"] for r in rows]))
            entry["stop_reasons"] = [r["train_stop_reason"] for r in rows]
        else:
            md, ci_lo, ci_hi, pval = paired_bootstrap_ci(cfsp_wlo, wlos, seed=42)
            pairwise_stats[m] = {
                "mean_diff_CFSP_minus_baseline": md,
                "ci95_lo": ci_lo,
                "ci95_hi": ci_hi,
                "p_raw": pval,
                "certified_sep_rate": cert_sep,
            }
            raw_pvals.append(pval)
            comp_names.append(m)
        summary[m] = entry

    adj_pvals = holm_correction(raw_pvals)
    for m, ap in zip(comp_names, adj_pvals):
        pairwise_stats[m]["p_holm"] = ap

    print(f"[E2] Finished ({actual_n_seeds} seeds aggregated) in {time.perf_counter()-t0:.1f}s!", flush=True)
    return {
        "n_seeds": actual_n_seeds,
        "train_budget": train_budget,
        "eval_orlc_budget": eval_orlc_budget,
        "eval_crn_episodes": eval_crn_episodes,
        "J0_mean": j0_mean,
        "J0_low": j0_low,
        "post_table": post_table.tolist(),
        "tuned_hparams": hparams.tolist(),
        "summary": summary,
        "pairwise_vs_CFSP": pairwise_stats,
        "per_seed": {str(s): r for s, r in seed_results},
        "heatmap_seed0": heatmap_data,
        "cfsp_checkpoints_seed0": seed0_checkpoints,
    }


# ---------------------------------------------------------------------------
# E3 (Tier B): Mechanism Attribution Ablations + Fixed-Attack Negative Control
# ---------------------------------------------------------------------------

def _e3_variant_worker(args):
    vname, cfg, train_budget, eval_orlc_budget, n_seeds, post_table, hparams, cfsp_kwargs = args
    r_range = (0.50, 1.0) if not cfg.mechanisms.enable_timing_tightness else cfsp_kwargs.get("reward_range", (0.75, 1.0))
    j0_mean, j0_low = estimate_j0_fast(cfg, n_episodes=40_000, delta=0.01, reward_range=r_range)

    cfsp_wlos, b3_wlos, b4a_wlos = [], [], []
    cfsp_s1, b4a_s1 = [], []

    for s in range(n_seeds):
        seed = 300 + s * 71
        kw = dict(cfsp_kwargs)
        kw["reward_range"] = r_range
        cfsp = run_fast_certified_fsp(cfg, FastCFSPConfig(total_budget=train_budget, delta_tr=0.05, seed=seed, **kw))
        b4a = run_fast_B4a_nominal_rl(cfg, train_budget, seed=seed)
        trained_atks = [("CFSP_A", cfsp.output_policy_A)]

        r_cf = evaluate_defender_fast(
            cfg, "CFSP", OPP_TRIE, cfsp.output_policy_D, trained_atks, post_table, hparams,
            j0_low, eval_orlc_budget=eval_orlc_budget, eval_crn_episodes=6_000,
            reward_range=r_range, seed=s * 10 + 1, run_orlc_cert=True,
        )
        r_b3 = evaluate_defender_fast(
            cfg, "B3", OPP_B3_IUI, None, trained_atks, post_table, hparams,
            j0_low, eval_orlc_budget=eval_orlc_budget, eval_crn_episodes=6_000,
            reward_range=r_range, seed=s * 10 + 2, run_orlc_cert=True,
        )
        r_b4a = evaluate_defender_fast(
            cfg, "B4a", OPP_TRIE, b4a, trained_atks, post_table, hparams,
            j0_low, eval_orlc_budget=eval_orlc_budget, eval_crn_episodes=6_000,
            reward_range=r_range, seed=s * 10 + 3, run_orlc_cert=True,
        )
        cfsp_wlos.append(r_cf["W_lo"])
        b3_wlos.append(r_b3["W_lo"])
        b4a_wlos.append(r_b4a["W_lo"])
        cfsp_s1.append(r_cf["script_means"]["S1_PersistJamL1"])
        b4a_s1.append(r_b4a["script_means"]["S1_PersistJamL1"])

    return vname, {
        "J0_mean": j0_mean,
        "CFSP_W_lo": float(np.mean(cfsp_wlos)),
        "B3_W_lo": float(np.mean(b3_wlos)),
        "B4a_W_lo": float(np.mean(b4a_wlos)),
        "advantage_vs_B3": float(np.mean(b3_wlos) - np.mean(cfsp_wlos)),
        "advantage_vs_B4a": float(np.mean(b4a_wlos) - np.mean(cfsp_wlos)),
        "CFSP_on_fixed_S1": float(np.mean(cfsp_s1)),
        "B4a_on_fixed_S1": float(np.mean(b4a_s1)),
        "price_of_robustness_S1": float(np.mean(cfsp_s1) - np.mean(b4a_s1)),
    }


def run_E3_mechanism_and_negative_control(
    post_table: np.ndarray,
    hparams: np.ndarray,
    train_budget: int = 800_000,
    eval_orlc_budget: int = 500_000,
    n_seeds: int = 3,
    cfsp_kwargs: Optional[Dict[str, Any]] = None,
    n_workers: int = 4,
) -> Dict[str, Any]:
    """E3: Single-mechanism disabling ablations + fixed-attack S1 negative control."""
    t0 = time.perf_counter()
    cfsp_kwargs = cfsp_kwargs or {
        "max_rounds": 24,
        "n_0": 2_000,
        "eta_0": 0.18,
        "B_SL": 3_500,
        "reward_range": (0.75, 1.0),
        "zero_det_radius": True,
    }

    variants: List[Tuple[str, ScenarioConfig]] = []
    c0 = canonical_config()
    variants.append(("Full_Baseline", c0))

    c1 = canonical_config()
    c1.mechanisms.fixed_attack_duration = 1
    variants.append(("Off_M1_Persistence", c1))

    c2 = canonical_config()
    c2.mechanisms.enable_cooldown = False
    variants.append(("Off_M2_Cooldown", c2))

    c2b = canonical_config()
    c2b.mechanisms.attacker_observes_beta = False
    variants.append(("Off_M2b_BetaFeedback", c2b))

    c3 = canonical_config()
    c3.mechanisms.enable_timing_tightness = False
    variants.append(("Off_M3_TightMargin", c3))

    c4 = canonical_config()
    c4.mechanisms.enable_benign_outage = False
    variants.append(("Off_M4_BenignOutage", c4))

    c5 = canonical_config()
    c5.mechanisms.infinite_tokens = True
    variants.append(("Off_M5_ResourceCap", c5))

    tasks = [
        (vn, vc, train_budget, eval_orlc_budget, n_seeds, post_table, hparams, cfsp_kwargs)
        for vn, vc in variants
    ]
    ctx = mp.get_context("spawn")
    out: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for vn, res in ex.map(_e3_variant_worker, tasks):
            out[vn] = res
            print(
                f"  [E3 {vn:22s}] CFSP={res['CFSP_W_lo']:5.2f} | B3={res['B3_W_lo']:5.2f} (adv={res['advantage_vs_B3']:+5.2f}) | "
                f"B4a={res['B4a_W_lo']:5.2f} (adv={res['advantage_vs_B4a']:+5.2f}) | PoR_S1={res['price_of_robustness_S1']:+5.2f}",
                flush=True,
            )

    print(f"[E3] Finished in {time.perf_counter()-t0:.1f}s!", flush=True)
    return {
        "variants": out,
        "negative_control_fixed_S1": {
            "CFSP_loss_on_S1": out["Full_Baseline"]["CFSP_on_fixed_S1"],
            "B4a_loss_on_S1": out["Full_Baseline"]["B4a_on_fixed_S1"],
            "price_of_robustness": out["Full_Baseline"]["price_of_robustness_S1"],
        },
    }


# ---------------------------------------------------------------------------
# E4 (Tier B): Algorithm 1 Component Ablations A1–A4
# ---------------------------------------------------------------------------

def _e4_ablation_worker(args):
    aname, overrides, train_budget, eval_orlc_budget, n_seeds, j0_low, post_table, hparams, base_kw = args
    cfg = canonical_config()
    wlos, whis, bouts, bouts_ts, fbs, hds = [], [], [], [], [], []
    r_range_eval = base_kw.get("reward_range", (0.75, 1.0))

    for s in range(n_seeds):
        seed = 400 + s * 83
        kw = dict(base_kw)
        kw.update(overrides)
        res = run_fast_certified_fsp(cfg, FastCFSPConfig(total_budget=train_budget, delta_tr=0.05, seed=seed, **kw))
        ev = evaluate_defender_fast(
            cfg, aname, OPP_TRIE, res.output_policy_D, [("A_tr", res.output_policy_A)],
            post_table, hparams, j0_low,
            eval_orlc_budget=eval_orlc_budget, eval_crn_episodes=8_000,
            reward_range=r_range_eval, seed=s * 17 + 5, run_orlc_cert=True,
        )
        wlos.append(ev["W_lo"])
        whis.append(ev["W_hi"])
        bouts.append(res.B_out_norm)
        bouts_ts.append(res.B_out_tasks)
        fbs.append(ev["fallback_rate"])
        hds.append(res.stored_histories_D)

    return aname, {
        "W_lo_mean": float(np.mean(wlos)),
        "W_lo_std": float(np.std(wlos)),
        "W_hi_mean": float(np.mean(whis)),
        "train_B_out_norm_mean": float(np.mean(bouts)),
        "train_B_out_tasks_mean": float(np.mean(bouts_ts)),
        "fallback_rate_mean": float(np.mean(fbs)),
        "stored_histories_D_mean": float(np.mean(hds)),
    }


def run_E4_algorithm_ablations(
    post_table: np.ndarray,
    hparams: np.ndarray,
    j0_low: float,
    train_budget: int = 1_200_000,
    eval_orlc_budget: int = 700_000,
    n_seeds: int = 5,
    cfsp_kwargs: Optional[Dict[str, Any]] = None,
    n_workers: int = 4,
) -> Dict[str, Any]:
    """E4: Algorithm 1 component ablations A1–A4 + original [0, J_max] range check."""
    t0 = time.perf_counter()
    base_kw = cfsp_kwargs or {
        "max_rounds": 28,
        "n_0": 2_500,
        "eta_0": 0.18,
        "B_SL": 4_000,
        "reward_range": (0.75, 1.0),
        "zero_det_radius": True,
    }
    ablations = [
        ("Full_Alg1", {}),
        ("A1_GlobalBound", {"ablation_A1_global": True}),
        ("A2_DefaultSupport", {"ablation_A2_default_dsw": True}),
        ("A3_BiasedAveraging", {"ablation_A3_biased_avg": True}),
        ("A4a_LastRound", {"ablation_A4_output_last": True}),
        ("A4b_NoRoundCap", {"ablation_A4b_no_round_cap": True}),
        ("OrigRange_0_1", {"reward_range": (0.0, 1.0), "zero_det_radius": False}),
    ]
    tasks = [
        (an, ov, train_budget, eval_orlc_budget, n_seeds, j0_low, post_table, hparams, base_kw)
        for an, ov in ablations
    ]
    ctx = mp.get_context("spawn")
    out: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for an, res in ex.map(_e4_ablation_worker, tasks):
            out[an] = res
            print(
                f"  [E4 {an:20s}] W_lo={res['W_lo_mean']:5.2f}±{res['W_lo_std']:.2f} | W_hi={res['W_hi_mean']:5.2f} | "
                f"B_out/Jmax={res['train_B_out_norm_mean']:.4f} | fb={100*res['fallback_rate_mean']:.1f}%",
                flush=True,
            )
    print(f"[E4] Finished in {time.perf_counter()-t0:.1f}s!", flush=True)
    return out


# ---------------------------------------------------------------------------
# E5 (Tier B): Scalability Boundary (Section V-F) + Out-of-Model Stress (Section III-F)
# ---------------------------------------------------------------------------

def _e5_scale_worker(args):
    label, cfg, train_budget, eval_orlc_budget = args
    # Estimate clean J^0 lower bound for this scaled config
    ip, fp, atk_meta, det_probs = pack_params(cfg)
    r_j0 = nb_batch_fixed_rollout(
        np.arange(950_000, 970_000, dtype=np.int64), ip, fp, atk_meta, det_probs,
        np.zeros(cfg.T, dtype=np.int64), np.zeros(cfg.T, dtype=np.int64),
    )
    j0_min_frac = max(0.0, float(r_j0.min()) - 0.03)
    r_range = (j0_min_frac, 1.0)
    j0_mean, j0_low = estimate_j0_fast(cfg, n_episodes=30_000, delta=0.01, reward_range=r_range)

    # Estimate Phi_D, Phi_A under 4,000 uniform rollouts
    env = FastCBTCEnv(cfg)
    rng = np.random.default_rng(77)
    hist_D: List[Dict[Tuple[int, ...], int]] = [{} for _ in range(cfg.T)]
    hist_A: List[Dict[Tuple[int, ...], int]] = [{} for _ in range(cfg.T)]
    A_D, A_A = cfg.num_defender_actions, cfg.num_attacker_actions
    n_phi = 4_000
    for ep in range(n_phi):
        oD, oA, bmD, bmA = env.reset(700_000 + ep)
        hD, hA = (oD,), (oA,)
        for sl in range(cfg.T):
            hist_D[sl][hD] = hist_D[sl].get(hD, 0) + 1
            hist_A[sl][hA] = hist_A[sl].get(hA, 0) + 1
            vaD = [a for a in range(A_D) if (bmD >> a) & 1]
            vaA = [a for a in range(A_A) if (bmA >> a) & 1]
            aD = vaD[int(rng.integers(0, len(vaD)))]
            aA = vaA[int(rng.integers(0, len(vaA)))]
            oD, oA, bmD, bmA, term, _ = env.step(aD, aA)
            if not term:
                hD = hD + (aD, oD)
                hA = hA + (aA, oA)
    phi_D = sum(sum(math.sqrt(c / n_phi) for c in d.values()) for d in hist_D)
    phi_A = sum(sum(math.sqrt(c / n_phi) for c in d.values()) for d in hist_A)

    # Run Certified FSP probe with fixed budget
    cfsp = run_fast_certified_fsp(
        cfg,
        FastCFSPConfig(
            total_budget=train_budget,
            delta_tr=0.05,
            max_rounds=22,
            n_0=2_500,
            eta_0=0.18,
            B_SL=3_500,
            reward_range=r_range,
            zero_det_radius=True,
            seed=42,
        ),
    )

    # Evaluate Attacker-side certificate width & Defender fallback rate
    dummy_post = np.full((cfg.num_links, cfg.anom_levels), 0.5, dtype=np.float64)
    dummy_hp = np.array([0.25, 0.65, 0.45, 0.55, 0.60], dtype=np.float64)
    ev = evaluate_defender_fast(
        cfg, label, OPP_TRIE, cfsp.output_policy_D, [("CFSP_A", cfsp.output_policy_A)],
        dummy_post, dummy_hp, j0_low,
        eval_orlc_budget=eval_orlc_budget, eval_crn_episodes=5_000,
        reward_range=r_range, seed=19, run_orlc_cert=True,
    )

    width_A = ev["W_hi"] - ev["W_lo"]
    width_A_frac = width_A / max(1e-9, cfg.J_max - j0_mean)
    max_poss_B = 1.0 - j0_min_frac
    if cfsp.B_out_norm < 0.85 * max_poss_B:
        regime = "Dual-Certified"
    elif width_A_frac < 0.60:
        regime = "Attacker-Side Certified"
    else:
        regime = "Trivialized"

    return label, {
        "T": cfg.T,
        "M": cfg.num_links,
        "anom_levels": cfg.anom_levels,
        "beta_bins": cfg.beta_bins,
        "J_max": cfg.J_max,
        "J0_mean": j0_mean,
        "Phi_D": round(phi_D, 2),
        "Phi_A": round(phi_A, 2),
        "B_out_over_Jmax": cfsp.B_out_norm,
        "B_out_tasks": cfsp.B_out_tasks,
        "W_lo": ev["W_lo"],
        "W_hi": ev["W_hi"],
        "attacker_cert_width": width_A,
        "fallback_rate": ev["fallback_rate"],
        "stored_histories_D": cfsp.stored_histories_D,
        "stored_histories_A": cfsp.stored_histories_A,
        "regime": regime,
    }


def run_E5_scalability_and_stress(
    nominal_policies: Dict[str, Tuple[int, Optional[TabularPolicy]]],
    post_table: np.ndarray,
    hparams: np.ndarray,
    scale_train_budget: int = 800_000,
    scale_eval_budget: int = 500_000,
    n_workers: int = 4,
) -> Dict[str, Any]:
    """E5: Section V-F scalability boundary sweep + Section III-F out-of-model stress tests."""
    t0 = time.perf_counter()

    # Part A: Scalability sweeps
    scale_configs: List[Tuple[str, ScenarioConfig]] = []
    for T_val in (3, 4, 5, 6, 8):
        c = canonical_config().scaled_for_horizon(T_val)
        c.attack_slots = max(1, T_val - 1)
        scale_configs.append((f"T={T_val}", c))

    for anom_lv, beta_b in [(2, 2), (3, 3), (5, 5)]:
        c = canonical_config()
        c.anom_levels = anom_lv
        c.beta_bins = beta_b
        scale_configs.append((f"Enc_{anom_lv}x{beta_b}", c))

    c_m3 = canonical_config()
    c_m3.num_links = 3
    scale_configs.append(("M=3_T5", c_m3))

    tasks = [(lbl, c, scale_train_budget, scale_eval_budget) for lbl, c in scale_configs]
    ctx = mp.get_context("spawn")
    scale_out: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for lbl, res in ex.map(_e5_scale_worker, tasks):
            scale_out[lbl] = res
            print(
                f"  [E5 {lbl:10s}] Phi_D={res['Phi_D']:6.1f} Phi_A={res['Phi_A']:5.1f} | "
                f"B_out/Jmax={res['B_out_over_Jmax']:.3f} | [W_lo={res['W_lo']:.1f}, W_hi={res['W_hi']:.1f}] | "
                f"fb={100*res['fallback_rate']:.1f}% | {res['regime']}",
                flush=True,
            )

    # Part B: Out-of-model stress tests (Section III-F — explicitly OUTSIDE Theorem 1 guarantee!)
    stress_cfgs: Dict[str, ScenarioConfig] = {}

    cs1 = canonical_config()
    cs1.mechanisms.unquantized_beta = True
    stress_cfgs["OOM1_UnquantizedBeta"] = cs1

    cs2 = canonical_config()
    cs2.mechanisms.outage_rate_multiplier = 2.0
    stress_cfgs["OOM2_DoubledOutage"] = cs2

    cs3 = canonical_config()
    cs3.mechanisms.allow_dual_link_attack = True
    stress_cfgs["OOM3_DualLinkAttack"] = cs3

    stress_out: Dict[str, Any] = {}
    for sname, scfg in stress_cfgs.items():
        j0_m, j0_l = estimate_j0_fast(scfg, n_episodes=20_000, delta=0.01, reward_range=(0.65, 1.0))
        stress_out[sname] = {"J0_mean": j0_m, "methods": {}}
        for mname, (mmode, mpol) in nominal_policies.items():
            # Run ORLC search in stressed env to measure empirical worst-case degradation (no Theorem 1 claim!)
            ev = evaluate_defender_fast(
                scfg, mname, mmode, mpol, [], post_table, hparams, j0_l,
                eval_orlc_budget=350_000, eval_crn_episodes=6_000,
                reward_range=(0.65, 1.0), seed=99, run_orlc_cert=True,
            )
            stress_out[sname]["methods"][mname] = {
                "W_lo_stressed": ev["W_lo"],
                "W_mean_stressed": ev["W_mean"],
                "idle_overhead_stressed": ev["idle_overhead_dJ"],
                "braking_prob_stressed": ev["braking_prob"],
                "fallback_rate_stressed": ev["fallback_rate"],
            }
        print(
            f"  [E5 Stress {sname}] "
            + " | ".join(f"{k}={v['W_lo_stressed']:.2f}" for k, v in stress_out[sname]["methods"].items()),
            flush=True,
        )

    print(f"[E5] Finished in {time.perf_counter()-t0:.1f}s!", flush=True)
    return {
        "disclaimer": (
            "Out-of-model stress tests (OOM1–OOM3) intentionally violate the training game's "
            "model assumptions (Section III-F) and therefore lie strictly outside Theorem 1's "
            "finite-sample certificate guarantee; only empirical worst-case degradation is reported."
        ),
        "scalability_sweep": scale_out,
        "out_of_model_stress": stress_out,
    }
