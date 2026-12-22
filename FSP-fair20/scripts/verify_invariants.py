#!/usr/bin/env python3
"""Pilot verification script: checks Invariants I1–I5, structural support d_sw, and Phi complexity."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cbtc_fsp.config import ScenarioConfig
from cbtc_fsp.experiments import run_pilot_calibration


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CBTC invariants I1–I5 and estimate Phi")
    parser.add_argument("--n-phi", type=int, default=5000, help="Episodes for Phi & I5 estimation")
    parser.add_argument("--out", type=str, default="results/pilot_calibration.json")
    args = parser.parse_args()

    res = run_pilot_calibration(ScenarioConfig(), n_phi_episodes=args.n_phi)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print("=== Pilot Calibration & Invariants I1–I5 ===")
    print(f"Baseline: C={res['baseline_C']}, J0={res['baseline_J0']:.2f}, braked={res['baseline_braked']}")
    print(f"I1 (Timing):   dJ_idle={res['I1']['dJ_idle']:.2f}, dJ_S={res['I1']['dJ_S']:.2f} (saved {res['I1']['S_saving']:.2f}), dJ_L={res['I1']['dJ_L']:.2f} -> PASS={res['I1']['pass']}")
    print(f"I2 (Cooldown): beta_t2={res['I2']['beta_at_t2']:.4f}, dJ(S@t1)={res['I2']['dJ_S_at_t1']:.2f} (rej={res['I2']['cooldown_rejections_S']}), dJ(L@t1)={res['I2']['dJ_L_at_t1']:.2f} -> PASS={res['I2']['pass']}")
    print(f"I4 (Asym):     dJ_L1={res['I4']['dJ_L1']:.2f}, dJ_L2={res['I4']['dJ_L2']:.2f}, ratio={res['I4']['asymmetry_ratio']:.2f}:1 -> PASS={res['I4']['pass']}")
    print(f"I5 (Censor):   completion_rate_before_H={res['I5']['mean_completion_rate_before_H']:.3f} -> PASS={res['I5']['pass']}")
    print(f"Support d_sw:  obs=({res['support_bounds']['max_observed_D']}, {res['support_bounds']['max_observed_A']}) <= proven=({res['support_bounds']['d_sw_D_proven']}, {res['support_bounds']['d_sw_A_proven']}) -> PASS={res['support_bounds']['pass']}")
    print(f"Tree Phi:      Phi_A={res['phi_estimates']['Phi_A']:.2f}, Phi_D={res['phi_estimates']['Phi_D']:.2f}")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
