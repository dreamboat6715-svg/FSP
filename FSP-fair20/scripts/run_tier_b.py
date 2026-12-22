#!/usr/bin/env python3
"""Run Tier B experiments: E3 (Main comparison), E4/E4' (Mechanisms & Neg Control),
E5 (Ablations A1–A6), E6 (Scalability boundary), E7 (Out-of-model stress tests)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cbtc_fsp.config import ScenarioConfig
from cbtc_fsp.experiments import (
    run_E3_main_comparison,
    run_E4_mechanisms_and_neg_control,
    run_E5_ablations,
    run_E6_scalability,
    run_E7_stress_tests,
)

PRESETS = {
    "quick": dict(
        e3_train=15_000, e3_eval_orlc=6_000, e3_eval_lo=300, e3_seeds=2,
        e4_train=10_000, e4_eval_lo=250,
        e5_train=15_000, e5_eval_lo=250,
        e6_budget=10_000, e6_phi=800,
        e7_train=10_000, e7_eval_lo=250,
    ),
    "medium": dict(
        e3_train=200_000, e3_eval_orlc=80_000, e3_eval_lo=2000, e3_seeds=5,
        e4_train=100_000, e4_eval_lo=1000,
        e5_train=100_000, e5_eval_lo=1000,
        e6_budget=50_000, e6_phi=3000,
        e7_train=100_000, e7_eval_lo=1000,
    ),
    "full": dict(
        # Paper-scale budgets from §2 & §3 (for multi-hour cluster execution)
        e3_train=200_000_000, e3_eval_orlc=50_000_000, e3_eval_lo=1_000_000, e3_seeds=20,
        e4_train=20_000_000, e4_eval_lo=50_000,
        e5_train=50_000_000, e5_eval_lo=50_000,
        e6_budget=10_000_000, e6_phi=20_000,
        e7_train=20_000_000, e7_eval_lo=50_000,
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier B E3–E7 experiments")
    parser.add_argument("--mode", choices=["quick", "medium", "full"], default="quick")
    parser.add_argument("--only", type=str, default="E3,E4,E5,E6,E7", help="Comma-separated list from E3,E4,E5,E6,E7")
    parser.add_argument("--out", type=str, default="results/tier_b_results.json")
    args = parser.parse_args()

    p = PRESETS[args.mode]
    which = {x.strip().upper() for x in args.only.split(",")}
    out_path = Path(args.out)
    payload = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    if "E3" in which:
        t0 = time.perf_counter()
        e3 = run_E3_main_comparison(
            cfg=ScenarioConfig(),
            train_budget=p["e3_train"],
            eval_orlc_budget=p["e3_eval_orlc"],
            eval_lo_episodes=p["e3_eval_lo"],
            n_seeds=p["e3_seeds"],
        )
        payload["E3"] = e3
        print(f"\n=== E3 Main Comparison ({time.perf_counter()-t0:.1f}s) | Non-trivial B_out rate={e3['non_trivial_B_out_rate']:.2f} ===", flush=True)
        print(f"{'Method':22s} | {'W_lo':>7s} | {'W_hi':>7s} | {'IdleOH':>6s} | {'NomS1':>6s} | {'Brake%':>6s} | {'SepRate':>7s}")
        for m, s in e3["summary"].items():
            sep = f"{s['certified_sep_rate']:.2f}" if s["certified_sep_rate"] is not None else "  --"
            print(f"{m:22s} | {s['W_lo_mean']:7.2f} | {s['W_hi_mean']:7.2f} | {s['idle_overhead_mean']:6.2f} | {s['nominal_S1_mean']:6.2f} | {100*s['braking_prob_mean']:6.1f} | {sep:>7s}")

    if "E4" in which:
        t0 = time.perf_counter()
        e4 = run_E4_mechanisms_and_neg_control(
            train_budget=p["e4_train"], eval_orlc_budget=p["e3_eval_orlc"], eval_lo_episodes=p["e4_eval_lo"]
        )
        payload["E4"] = e4
        print(f"\n=== E4 Mechanism Attribution & E4' Neg Control ({time.perf_counter()-t0:.1f}s) ===", flush=True)
        for v, info in e4["E4_mechanisms"].items():
            print(f"  {v:18s} | ours_W_lo={info['ours_W_lo']:6.2f} | B4_W_lo={info['B4_W_lo']:6.2f} (adv={info['adv_over_B4']:+6.2f}) | B5_W_lo={info['B5_W_lo']:6.2f} (adv={info['adv_over_B5']:+6.2f})")
        nc = e4["E4_prime_neg_control"]
        print(f"  E4' Neg Control: B5_nom={nc['B5_nominal_dJ']:.2f}, ours_nom={nc['ours_nominal_dJ']:.2f}, price_of_robustness={nc['price_of_robustness']:+.2f}")

    if "E5" in which:
        t0 = time.perf_counter()
        e5 = run_E5_ablations(
            train_budget=p["e5_train"], eval_orlc_budget=p["e3_eval_orlc"], eval_lo_episodes=p["e5_eval_lo"]
        )
        payload["E5"] = e5
        print(f"\n=== E5 Algorithm Ablations A1–A6 ({time.perf_counter()-t0:.1f}s) ===", flush=True)
        for name, info in e5.items():
            print(f"  {name:20s} | B_out/Jmax={info['B_out_over_Jmax']:.4f} | v_hi_A={info['v_hi_A_min']:.4f} | W_lo={info['W_lo']:6.2f} | W_hi={info['W_hi']:6.2f} | rounds={info['rounds_completed']}")

    if "E6" in which:
        t0 = time.perf_counter()
        e6 = run_E6_scalability(budget_probe=p["e6_budget"], n_phi_eps=p["e6_phi"])
        payload["E6"] = e6
        print(f"\n=== E6 Scalability Boundary ({time.perf_counter()-t0:.1f}s) ===", flush=True)
        for group_name, items in e6.items():
            print(f"  [{group_name}]")
            for it in items:
                print(f"    {it['label']:10s} | d_sw=({it['d_sw_D']:3d},{it['d_sw_A']:2d}) | Phi_D={it['Phi_D']:6.1f}, Phi_A={it['Phi_A']:5.1f} | B_out/Jmax={it['B_out_over_Jmax']:.4f} | trivial={it['trivial']}")

    if "E7" in which:
        t0 = time.perf_counter()
        e7 = run_E7_stress_tests(train_budget=p["e7_train"], eval_lo_episodes=p["e7_eval_lo"])
        payload["E7"] = e7
        print(f"\n=== E7 Out-of-Model Stress Tests ({time.perf_counter()-t0:.1f}s) ===", flush=True)
        print(f"  {e7['disclaimer']}")
        for sname, info in e7["cases"].items():
            print(f"  {sname:24s} | ours_worst={info['ours_worst_scripted_dJ']:6.2f} | B4_worst={info['B4_worst_scripted_dJ']:6.2f} | ours_idle_OH={info['ours_idle_overhead_dJ']:5.2f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
