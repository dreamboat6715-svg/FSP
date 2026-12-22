#!/usr/bin/env python3
"""Master CLI runner for all CBTC Certified FSP paper experiments (Pre-cal + E1–E5).

Saves each experiment's JSON output incrementally to `results/paper/` so results are
persistent and inspectable after every stage.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cbtc_fsp.config import canonical_config
from cbtc_fsp.fast_orlc import OPP_B1_AFS, OPP_B3_IUI, OPP_TRIE
from cbtc_fsp.fast_solvers import (
    FastCFSPConfig,
    run_fast_B4b_dr_rl,
    run_fast_B5_vanilla_fsp,
    run_fast_certified_fsp,
)
from cbtc_fsp.paper_experiments import (
    estimate_j0_fast,
    fit_bayesian_posterior_table,
    run_E1_tier_a,
    run_E2_tier_b_main,
    run_E3_mechanism_and_negative_control,
    run_E4_algorithm_ablations,
    run_E5_scalability_and_stress,
    run_pre_calibration,
    tune_heuristics_on_validation,
)


def _save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E1–E5 CBTC Certified FSP simulation experiments")
    parser.add_argument("--out-dir", type=str, default="results/paper")
    parser.add_argument("--only", type=str, default="all", help="Comma-separated subset: cal,E1,E2,E3,E4,E5 or all")
    parser.add_argument("--workers", type=int, default=4)
    # E1 budgets
    parser.add_argument("--e1-seeds", type=int, default=200)
    parser.add_argument("--e1-cov-budget", type=int, default=35_000)
    parser.add_argument("--e1-conv-budget", type=int, default=120_000)
    parser.add_argument("--e1-conv-seeds", type=int, default=5)
    # E2 budgets
    parser.add_argument("--e2-seeds", type=int, default=8)
    parser.add_argument("--e2-seed-list", type=str, default="", help="Optional comma-separated seed indices, e.g. 0,1,2,3")
    parser.add_argument("--e2-train-budget", type=int, default=1_200_000)
    parser.add_argument("--e2-eval-orlc", type=int, default=1_200_000)
    parser.add_argument("--e2-eval-crn", type=int, default=10_000)
    # E3 budgets
    parser.add_argument("--e3-seeds", type=int, default=3)
    parser.add_argument("--e3-train-budget", type=int, default=800_000)
    parser.add_argument("--e3-eval-orlc", type=int, default=500_000)
    # E4 budgets
    parser.add_argument("--e4-seeds", type=int, default=4)
    parser.add_argument("--e4-train-budget", type=int, default=1_000_000)
    parser.add_argument("--e4-eval-orlc", type=int, default=800_000)
    # E5 budgets
    parser.add_argument("--e5-train-budget", type=int, default=800_000)
    parser.add_argument("--e5-eval-orlc", type=int, default=600_000)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = set(x.strip() for x in args.only.split(",")) if args.only != "all" else {"cal", "E1", "E2", "E3", "E4", "E5"}

    t_all = time.perf_counter()

    if "cal" in selected:
        print("=== Running Pre-Calibration (N1–N5 & d_sw) ===", flush=True)
        cal = run_pre_calibration(n_phi_episodes=10_000, seed=0)
        _save_json(out_dir / "pre_calibration.json", cal)
        print(f"Saved {out_dir / 'pre_calibration.json'}", flush=True)

    if "E1" in selected:
        print("=== Running E1 (Tier A Exact Game: Coverage, Convergence, Underestimation) ===", flush=True)
        e1 = run_E1_tier_a(
            n_coverage_seeds=args.e1_seeds,
            deltas=(0.05, 0.20),
            coverage_budget=args.e1_cov_budget,
            conv_budget=args.e1_conv_budget,
            n_conv_seeds=args.e1_conv_seeds,
            n_workers=args.workers,
        )
        _save_json(out_dir / "e1_tier_a.json", e1)
        print(f"Saved {out_dir / 'e1_tier_a.json'}", flush=True)

    if selected.isdisjoint({"E2", "E3", "E4", "E5"}):
        print(f"=== Completed selected experiments in {time.perf_counter()-t_all:.1f}s ===", flush=True)
        return

    # Shared calibration for E2–E5
    cfg = canonical_config()
    post_table = fit_bayesian_posterior_table(cfg, n_episodes=6_000, seed=1234)
    hparams = tune_heuristics_on_validation(cfg, post_table, val_episodes=2_000, seed_start=600_000)
    j0_mean, j0_low = estimate_j0_fast(cfg, n_episodes=100_000, delta=0.05 / 11.0, reward_range=(0.75, 1.0))

    cfsp_kwargs = {
        "max_rounds": 24,
        "n_0": 2_500,
        "eta_0": 0.18,
        "B_SL": 2_000,
        "reward_range": (0.75, 1.0),
        "zero_det_radius": True,
    }

    if "E2" in selected:
        print("=== Running E2 (Tier B Main Comparison: Certified FSP vs B0–B6) ===", flush=True)
        seed_list = [int(x) for x in args.e2_seed_list.split(",") if x.strip()] if args.e2_seed_list else None
        e2 = run_E2_tier_b_main(
            n_seeds=args.e2_seeds,
            train_budget=args.e2_train_budget,
            eval_orlc_budget=args.e2_eval_orlc,
            eval_crn_episodes=args.e2_eval_crn,
            cfsp_kwargs=cfsp_kwargs,
            n_workers=args.workers,
            seed_indices=seed_list,
            cache_dir=out_dir / "e2_cache",
        )
        _save_json(out_dir / "e2_tier_b_main.json", e2)
        print(f"Saved {out_dir / 'e2_tier_b_main.json'}", flush=True)

    if "E3" in selected:
        print("=== Running E3 (Mechanism Attribution & Fixed-Attack Negative Control) ===", flush=True)
        e3 = run_E3_mechanism_and_negative_control(
            post_table=post_table,
            hparams=hparams,
            train_budget=args.e3_train_budget,
            eval_orlc_budget=args.e3_eval_orlc,
            n_seeds=args.e3_seeds,
            cfsp_kwargs=cfsp_kwargs,
            n_workers=args.workers,
        )
        _save_json(out_dir / "e3_mechanisms.json", e3)
        print(f"Saved {out_dir / 'e3_mechanisms.json'}", flush=True)

    if "E4" in selected:
        print("=== Running E4 (Algorithm 1 Component Ablations A1–A4) ===", flush=True)
        e4 = run_E4_algorithm_ablations(
            post_table=post_table,
            hparams=hparams,
            j0_low=j0_low,
            train_budget=args.e4_train_budget,
            eval_orlc_budget=args.e4_eval_orlc,
            n_seeds=args.e4_seeds,
            cfsp_kwargs=cfsp_kwargs,
            n_workers=args.workers,
        )
        _save_json(out_dir / "e4_ablations.json", e4)
        print(f"Saved {out_dir / 'e4_ablations.json'}", flush=True)

    if "E5" in selected:
        print("=== Running E5 (Scalability Boundary & Out-of-Model Stress Tests) ===", flush=True)
        # Train representative nominal policies for out-of-model stress testing
        cfsp_nom = run_fast_certified_fsp(
            cfg, FastCFSPConfig(total_budget=args.e5_train_budget, delta_tr=0.05, seed=100, **cfsp_kwargs)
        )
        b4b_nom = run_fast_B4b_dr_rl(cfg, args.e5_train_budget, seed=100)
        b5_nom_D, _ = run_fast_B5_vanilla_fsp(cfg, args.e5_train_budget, n_rounds=22, seed=100)
        nominal_policies = {
            "Certified_FSP": (OPP_TRIE, cfsp_nom.output_policy_D),
            "B1_AFS": (OPP_B1_AFS, None),
            "B3_IUI": (OPP_B3_IUI, None),
            "B4b_DR_RL": (OPP_TRIE, b4b_nom),
            "B5_VanFSP": (OPP_TRIE, b5_nom_D),
        }
        e5 = run_E5_scalability_and_stress(
            nominal_policies=nominal_policies,
            post_table=post_table,
            hparams=hparams,
            scale_train_budget=args.e5_train_budget,
            scale_eval_budget=args.e5_eval_orlc,
            n_workers=args.workers,
        )
        _save_json(out_dir / "e5_scalability_stress.json", e5)
        print(f"Saved {out_dir / 'e5_scalability_stress.json'}", flush=True)

    print(f"=== Completed selected experiments in {time.perf_counter()-t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
