#!/usr/bin/env python3
"""Run E4 supplementary certificate-tightness comparison (Tier B 1.2M ORLC on same frozen policy)
and Tier A two-sided certificate ablations (100k episodes), appending results into e4_ablations.json.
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

from cbtc_fsp.certified_fsp import CertifiedFSPConfig, run_certified_fsp
from cbtc_fsp.config import canonical_config
from cbtc_fsp.fast_orlc import OPP_TRIE, compile_policy_to_trie, nb_run_orlc_tier_b
from cbtc_fsp.fast_solvers import FastCFSPConfig, run_fast_certified_fsp
from cbtc_fsp.orlc import TierAAdapter
from cbtc_fsp.paper_experiments import estimate_j0_fast
from cbtc_fsp.tier_a import TierAConfig, TierAGame


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E4 certificate-width and Tier A ablation supplement")
    parser.add_argument("--out-dir", type=str, default="results/paper")
    parser.add_argument("--orlc-budget", type=int, default=1_200_000)
    parser.add_argument("--tier-a-budget", type=int, default=100_000)
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = canonical_config()
    ip, fp, atk_meta, det_probs = pack_params_import(cfg)
    _j0_m, j0_l = estimate_j0_fast(cfg, n_episodes=100_000, delta=0.05 / 11.0, reward_range=(0.75, 1.0))

    cfsp = run_fast_certified_fsp(
        cfg,
        FastCFSPConfig(
            total_budget=600_000,
            delta_tr=0.05,
            max_rounds=16,
            n_0=2_500,
            eta_0=0.18,
            B_SL=2_000,
            reward_range=(0.75, 1.0),
            zero_det_radius=True,
            seed=100,
        ),
    )
    tr = compile_policy_to_trie(cfsp.output_policy_D, cfg.num_defender_actions)
    dummy_post = np.zeros((cfg.num_links, cfg.anom_levels), dtype=np.float64)
    dummy_hp = np.zeros(5, dtype=np.float64)
    _def_dD, def_dA = cfg.default_support_bounds()

    cert_cmp = {}
    for lbl, use_g, use_d, r_lo, r_hi, zdet in [
        ("Full_Alg1_LocalTight", 0, 0, 0.75, 1.0, 1),
        ("A1_GlobalBound_Sk", 1, 0, 0.75, 1.0, 1),
        ("A2_DefaultSupport_Dk", 0, 1, 0.75, 1.0, 1),
        ("OrigRange_0_1", 0, 0, 0.00, 1.0, 0),
    ]:
        res = nb_run_orlc_tier_b(
            1, args.orlc_budget, 0.05 / 11.0, 0.003, 777, ip, fp, atk_meta, det_probs,
            OPP_TRIE, tr.edge_start, tr.edge_end, tr.edge_key, tr.edge_dst,
            tr.root_obs_key, tr.root_nid, tr.probs, tr.has_probs,
            dummy_post, dummy_hp, use_g, use_d, 50_000, def_dA,
            r_lo, r_hi, zdet, 80_000, 320_000,
        )
        vhimin = float(res[6])
        w_hi = cfg.J_max * vhimin - j0_l
        cert_cmp[lbl] = {"v_hi_A": vhimin, "W_hi_tasks": w_hi, "nodes_A": int(res[9])}
        print(f"  [Tier B Cert {lbl:22s}] v_hi_A={vhimin:.4f} -> W_hi={w_hi:.2f} task*s", flush=True)

    game = TierAGame.build_from_tier_b(TierAConfig(T=3))
    nash = game.solve_exact_nash()
    adapter = TierAAdapter(game)
    tier_a_abl = {}
    for lbl, kw in [
        ("Full_Alg1", {}),
        ("A1_GlobalBound", {"ablation_A1_global_bonus": True}),
        ("A2_DefaultSupport", {"ablation_A2_default_d_sw": True}),
        ("A3_BiasedAveraging", {"ablation_A3_reuse_search_traj": True}),
        ("A4a_LastRound", {"ablation_A4_output_last": True}),
        ("A4b_NoRoundCap", {"ablation_A5_no_round_cap": True}),
    ]:
        r = run_certified_fsp(
            adapter,
            CertifiedFSPConfig(
                total_budget=args.tier_a_budget,
                delta_tr=0.05,
                max_rounds=14,
                round_cap_base=3_500,
                eta_0=0.06,
                avg_samples_per_round=250,
                reward_range=(0.75, 1.0),
                zero_det_radius=True,
                seed=42,
                **kw,
            ),
        )
        wq, _ = game.exact_best_response_A(r.output_policy_D)
        tier_a_abl[lbl] = {
            "B_out_over_Jmax": float(r.B_out_norm),
            "exact_W_q": float(wq),
            "exact_gap": float(wq - nash.value),
            "rounds": int(r.rounds_completed),
        }
        print(
            f"  [Tier A Abl  {lbl:22s}] B_out/Jmax={r.B_out_norm:.4f} | "
            f"W_q={wq:.4f} (gap={wq - nash.value:.4f}) | rounds={r.rounds_completed}",
            flush=True,
        )

    out_path = Path(args.out_dir) / "e4_ablations.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    data["tier_b_certificate_width_comparison"] = cert_cmp
    data["tier_a_ablation_comparison"] = tier_a_abl
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Updated {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


def pack_params_import(cfg):
    from cbtc_fsp.fast_sim import pack_params
    return pack_params(cfg)


if __name__ == "__main__":
    main()
