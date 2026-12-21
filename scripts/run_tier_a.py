#!/usr/bin/env python3
"""Run Tier A exact experiments: E1 (Correctness / Coverage) and E2 (Convergence vs B7–B9)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cbtc_fsp.experiments import run_E1_correctness, run_E2_convergence
from cbtc_fsp.tier_a import TierAConfig, TierAGame

PRESETS = {
    "quick": dict(e1_seeds=20, e1_budget=25_000, e1_cap=3_000, e2_budget=50_000),
    "medium": dict(e1_seeds=100, e1_budget=50_000, e1_cap=5_000, e2_budget=150_000),
    "full": dict(e1_seeds=500, e1_budget=80_000, e1_cap=8_000, e2_budget=500_000),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier A E1 & E2 experiments")
    parser.add_argument("--mode", choices=["quick", "medium", "full"], default="quick")
    parser.add_argument("--T", type=int, default=3)
    parser.add_argument("--out", type=str, default="results/tier_a_results.json")
    args = parser.parse_args()

    p = PRESETS[args.mode]
    t0 = time.perf_counter()
    game = TierAGame.build_from_tier_b(TierAConfig(T=args.T))
    nash = game.solve_exact_nash()
    print(f"Tier A (T={args.T}) ready in {time.perf_counter()-t0:.2f}s | Exact V*={nash.value:.6f}, dual_gap={nash.dual_gap:.2e}")

    t1 = time.perf_counter()
    e1 = run_E1_correctness(
        game=game,
        n_seeds=p["e1_seeds"],
        deltas=(0.05, 0.20),
        budget_per_seed=p["e1_budget"],
        round_cap_base=p["e1_cap"],
    )
    print(f"E1 finished in {time.perf_counter()-t1:.1f}s:")
    for d_str, d_info in e1["deltas"].items():
        print(f"  delta={d_str}: viol_rate={d_info['violation_rate']:.4f} ({d_info['violated_seeds']}/{d_info['n_seeds']}) PASS={d_info['pass']} | cons_A={d_info['mean_conservatism_A']:.3f}, cons_D={d_info['mean_conservatism_D']:.3f}")

    t2 = time.perf_counter()
    e2 = run_E2_convergence(game=game, total_budget=p["e2_budget"])
    print(f"E2 finished in {time.perf_counter()-t2:.1f}s: B_out monotonic={e2['B_out_monotonic']}, always>=gap={e2['B_out_always_ge_true_gap']}")
    if e2["certified_fsp"]:
        last = e2["certified_fsp"][-1]
        print(f"  CFSP final: NashConv={last['nash_conv']:.4f}, best_gap={last['best_gap']:.4f}, B_out/Jmax={last['B_out_norm']:.4f}")
    for key in ("B7_uncertified_fsp", "B8_psro", "B9_osmccfr"):
        if e2[key]:
            last = e2[key][-1]
            print(f"  {key:18s} final: NashConv={last['nash_conv']:.4f}, def_gap={last['defender_gap']:.4f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"E1": e1, "E2": e2}, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
