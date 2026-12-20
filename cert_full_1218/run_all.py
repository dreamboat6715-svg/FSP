"""End-to-end build, test, Tier A exact-LP validation, Tier B adaptive game experiments,
statistical analysis, and figure generation for CBTC Cert-FSP.

Usage:
  python run_all.py                  # Default verified full run
  python run_all.py --quick          # Fast smoke run
  python run_all.py --paper-scale    # High-budget paper run
"""
import argparse
import os
import subprocess as sp
import sys
from pathlib import Path


def run(cmd, cwd=None, env=None):
    print(">>", " ".join(map(str, cmd)), flush=True)
    sp.run(cmd, cwd=cwd, env=env, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Fast smoke run")
    ap.add_argument("--paper-scale", action="store_true", help="High-budget paper run")
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent
    (root / "build").mkdir(exist_ok=True)
    (root / "results" / "tierA").mkdir(parents=True, exist_ok=True)
    (root / "figures").mkdir(exist_ok=True)

    # Use -pipe -c so MinGW-w64 assembler never writes temp files under non-ASCII %TEMP%
    cxx_flags = ["-pipe", "-std=c++17", "-O3", "-march=native", "-ffp-contract=off", "-Wall", "-Wextra"]
    def compile_bin(src, out_base, omp=False):
        flags = [*cxx_flags, "-fopenmp"] if omp else cxx_flags
        obj = f"build/{out_base}.o"
        exe = f"build/{out_base}.exe"
        run(["g++", *flags, "-c", src, "-o", obj], cwd=root)
        link = ["g++", "-pipe", "-fopenmp", obj, "-o", exe] if omp else ["g++", "-pipe", obj, "-o", exe]
        run(link, cwd=root)

    compile_bin("src/test_invariants.cpp", "test_invariants", omp=False)
    compile_bin("src/tierA_sim.cpp", "tierA_sim", omp=True)
    compile_bin("src/run_tierB.cpp", "run_tierB", omp=True)

    # 1. Physical invariants & algorithm unit tests
    run([str(root / "build/test_invariants.exe")], cwd=root)

    # 2. Tier A: True Two-Player Calibration -> Exact Sequence-Form LP -> E1 Coverage + E2 Convergence
    if args.quick:
        k_cal, ta_seeds, ta_budget = 500, 30, 500000
        tb_seeds, tb_budget, n0, bsl, eta0, ev_hi, ev_lo, ref_n = 4, 3000000, 15000, 3000, 0.22, 400000, 20000, 100000
    elif args.paper_scale:
        k_cal, ta_seeds, ta_budget = 4000, 200, 8000000
        tb_seeds, tb_budget, n0, bsl, eta0, ev_hi, ev_lo, ref_n = 20, 15000000, 35000, 4000, 0.22, 1500000, 80000, 400000
    else:
        # Default: strong statistical power (100 Tier A seeds, 10 Tier B seeds, 8M budget)
        k_cal, ta_seeds, ta_budget = 2000, 100, 2000000
        tb_seeds, tb_budget, n0, bsl, eta0, ev_hi, ev_lo, ref_n = 10, 8000000, 25000, 3000, 0.22, 600000, 30000, 150000

    run([str(root / "build/tierA_sim.exe"), "calibrate", str(k_cal), "results/tierA"], cwd=root)
    run([sys.executable, "tierA/solve_and_verify.py", "results/tierA"], cwd=root)
    run([str(root / "build/tierA_sim.exe"), "train",
         "results/tierA/frozen_game.txt", "results/tierA/lp_val.txt",
         str(ta_seeds), str(ta_budget), "results/tierA"], cwd=root)

    # 3. Tier B: E3 Main Comparison + E4 Mechanism Attribution + E5 Ablations + E6 Scalability
    run([str(root / "build/run_tierB.exe"),
         "--T", "4",
         "--budget2", "8",
         "--seeds", str(tb_seeds),
         "--budget", str(tb_budget),
         "--n0", str(n0),
         "--bsl", str(bsl),
         "--eta0", str(eta0),
         "--eval-hi", str(ev_hi),
         "--eval-lo", str(ev_lo),
         "--ref", str(ref_n),
         "--threads", str(args.threads),
         "--out", "results"], cwd=root)

    # 4. Analysis & Figures
    run([sys.executable, "analyze.py"], cwd=root)
    run([sys.executable, "plot_figures.py"], cwd=root)


if __name__ == "__main__":
    main()
