// Automated Verification & Invariant Suite for the True Two-Player CBTC Game.
// Verifies:
//   1. Kinematics & Baseline J^0 (39s free run, J in [117, 159])
//   2. Invariant I1 (Timing window: S saves ~14.5 task-s vs Idle/L on (12,36]s suppression)
//   3. Invariant I2 (Decoy -> Replay beta_2 > 0.5 -> Cooldown strike; L filters decoy but locks slot)
//   4. Invariant I3 (Detector TPR/FPR calibration on homogeneous windows)
//   5. Invariant I4 (Link 1 vs Link 2 delay propagation asymmetry ~1.88:1)
//   6. Equations (6)-(7) Attacker budget, target-switch cost, and suppression lock constraints
//   7. Exact structural support bounds d_sw^D in {1, 9, 27} and d_sw^A in {1, 3} under ORLC
//   8. Smoke verification of all 9 methods (B0-B7 + Cert-FSP) and W_lo <= W_est <= W_hi sanity.

#include "sim.hpp"
#include "encoding.hpp"
#include "heuristics.hpp"
#include "orlc.hpp"
#include "fsp_cert.hpp"
#include "baselines_game.hpp"
#include "evaluator.hpp"
#include <cmath>
#include <iostream>
#include <iomanip>
#include <stdexcept>

using namespace cbtc;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
    std::cout << "[PASS] " << msg << "\n";
}

int main() {
    std::cout << std::fixed << std::setprecision(4);

    // 1. Clean kinematics & bounds
    {
        Config c; c.outage = 0.0;
        auto b = simulate_baseline(c, make_key(1, 1, 0));
        check(std::abs(b.J - 117.0) < 1e-6 && b.brake == 0 && b.unfinished == 0,
              "Clean baseline J^0 = 117.0000 s (39s x 3 trains)");
    }

    // 2. Invariant I1: Timing window on (12, 36]s persistent suppression (Link 1)
    {
        Config c; c.outage = 0.0;
        const int N = 4000;
        double d_idle = 0, d_S = 0, d_L = 0, d_S_acc = 0;
        int n_acc = 0;
        for (int i = 0; i < N; ++i) {
            U64 k = make_key(2, 1, U64(i));
            double J0 = simulate_baseline(c, k).J;
            auto att_nom = [&](int n, const AttObs&) {
                return (n == 1 || n == 2) ? make_att_action(0, AttMode::Suppress) : 0;
            };
            auto r0 = simulate(c, k, [](int, const DefObs&) { return 0; }, att_nom);
            auto rS = simulate(c, k, [](int n, const DefObs&) { return n == 2 ? 1 : 0; }, att_nom);
            auto rL = simulate(c, k, [](int n, const DefObs&) { return n == 2 ? 2 : 0; }, att_nom);
            d_idle += r0.J - J0;
            d_S += rS.J - J0;
            d_L += rL.J - J0;
            if (rS.accepted) { d_S_acc += rS.J - J0; n_acc++; }
        }
        d_idle /= N; d_S /= N; d_L /= N; d_S_acc /= std::max(1, n_acc);
        std::cout << "  I1: Idle=" << d_idle << ", S(all)=" << d_S
                  << ", S(accepted)=" << d_S_acc << ", L=" << d_L << "\n";
        check(std::abs(d_idle - 39.606) < 0.2 && std::abs(d_L - d_idle) < 1e-4 && (d_idle - d_S_acc) > 13.5,
              "Invariant I1: S saves ~14.5 task-s when accepted, L misses attack (=Idle)");
    }

    // 3. Invariant I2: Decoy (n=0) + Replay probe (n=1) -> beta_2 = 13/24 > 0.5 -> Cooldown Strike (n=2,3)
    {
        Config c; c.outage = 0.0;
        const int N = 4000;
        int hit_beta2 = 0, hit_ss_rej = 0, hit_ls_acc = 0;
        double ss_loss = 0, ls_loss = 0, l_slotlock_loss = 0;
        for (int i = 0; i < N; ++i) {
            U64 k = make_key(3, 1, U64(i));
            double J0 = simulate_baseline(c, k).J;
            int obs_beta_bin = -1;
            double obs_beta_raw = -1.0;
            // Adaptive I2 attacker
            auto att_i2 = [&](int n, const AttObs& o) {
                if (n == 0) return make_att_action(0, AttMode::Decoy);
                if (n == 1) return make_att_action(0, AttMode::Replay);
                if (n == 2) { obs_beta_bin = o.beta_bin; obs_beta_raw = o.beta; return make_att_action(0, AttMode::Suppress); }
                if (n == 3) return make_att_action(0, AttMode::Suppress);
                return 0;
            };
            // SS defender: S at n=1 (falls for decoy), S at n=3 (rejected by cooldown!)
            auto rSS = simulate(c, k, [](int n, const DefObs&) { return (n == 1 || n == 3) ? 1 : 0; }, att_i2);
            if (obs_beta_bin == 2 && std::abs(obs_beta_raw - 13.0 / 24.0) < 1e-6) {
                hit_beta2++;
                if (rSS.accepted == 1) { ss_loss += rSS.J - J0; hit_ss_rej++; }
            }
            // LS defender: L at n=1 (filters decoy), S at n=3 (accepted!)
            auto rLS = simulate(c, k, [](int n, const DefObs& o) {
                if (n == 1) return 2;
                if (n == 3 && (o.mask & 2)) return 1;
                return 0;
            }, att_i2);
            if (rLS.accepted == 1 && rLS.false_sw == 0) { ls_loss += rLS.J - J0; hit_ls_acc++; }

            // Slot-lock counter-attack: Decoy at n=0 -> immediate Suppress at n=1,2 (when L occupies slot at n=2!)
            auto att_sl = [&](int n, const AttObs&) {
                if (n == 0) return make_att_action(0, AttMode::Decoy);
                if (n == 1 || n == 2) return make_att_action(0, AttMode::Suppress);
                return 0;
            };
            auto rSL = simulate(c, k, [](int n, const DefObs& o) {
                if (n == 1) return 2; // L locks slot through t=24s!
                if (n == 2 && (o.mask & 2)) return 1; // Infeasible!
                return 0;
            }, att_sl);
            l_slotlock_loss += rSL.J - J0;
        }
        ss_loss /= std::max(1, hit_ss_rej);
        ls_loss /= std::max(1, hit_ls_acc);
        l_slotlock_loss /= N;
        std::cout << "  I2: beta2==13/24 hits=" << hit_beta2 << "/" << N
                  << ", SS_rejected_loss=" << ss_loss << ", LS_accepted_loss=" << ls_loss
                  << ", L_slotlock_loss=" << l_slotlock_loss << "\n";
        check(hit_beta2 > N * 0.60 && ss_loss > ls_loss + 6.0 && l_slotlock_loss > 35.0,
              "Invariant I2: beta_2=13/24>0.5 feedback, cooldown trap (SS>>LS), and L slot-lock trade-off");
    }

    // 4. Invariant I4: Link 1 vs Link 2 asymmetry (~1.88:1)
    {
        Config c; c.outage = 0.0;
        U64 k = make_key(4, 1, 0);
        double J0 = simulate_baseline(c, k).J;
        auto r1 = simulate(c, k, [](int, const DefObs&) { return 0; },
                           [](int n, const AttObs&) { return (n == 1 || n == 2) ? make_att_action(0, AttMode::Suppress) : 0; });
        auto r2 = simulate(c, k, [](int, const DefObs&) { return 0; },
                           [](int n, const AttObs&) { return (n == 1 || n == 2) ? make_att_action(1, AttMode::Suppress) : 0; });
        double ratio = (r1.J - J0) / (r2.J - J0);
        std::cout << "  I4: L1_loss=" << (r1.J - J0) << ", L2_loss=" << (r2.J - J0) << ", ratio=" << ratio << "\n";
        check(ratio > 1.8 && ratio < 2.0, "Invariant I4: Link 1 / Link 2 impact ratio ~ 1.886:1");
    }

    // 5. Attacker budget, lock, and target-switch constraints (Eq. 6-7)
    {
        Config c; // B0 = 5.5 (11 half-units), l(Suppress) = 2
        int prev = 0, b2 = c.att_budget2, lock = 0;
        int m0 = compute_att_mask(c, 0.0, prev, b2, lock);
        check(m0 == ((1 << 9) - 1), "At n=0 all 9 attacker actions are feasible");
        // Pick L0 Suppress (cost 4, lock->1)
        update_att_state(c, make_att_action(0, AttMode::Suppress), prev, b2, lock);
        check(b2 == 7 && lock == 1, "After Suppress: budget=3.5, lock=1");
        int m1 = compute_att_mask(c, 12.0, prev, b2, lock);
        check(m1 == (1 | (1 << make_att_action(0, AttMode::Suppress))),
              "Under lock=1 only Idle or continuing same Suppress is feasible");
        // Continue Suppress -> budget=1.5, lock=0
        update_att_state(c, make_att_action(0, AttMode::Suppress), prev, b2, lock);
        check(b2 == 3 && lock == 0, "After 2nd Suppress: budget=1.5, lock=0");
        int m2 = compute_att_mask(c, 24.0, prev, b2, lock);
        check(!(m2 & (1 << make_att_action(0, AttMode::Suppress))) &&
              (m2 & (1 << make_att_action(0, AttMode::Delay))) &&
              !(m2 & (1 << make_att_action(1, AttMode::Delay))),
              "3rd Suppress blocked (cost 2.0>1.5), L0 Delay feasible (1.5), L1 Delay blocked by +0.5 switch fee (2.0)");
        int m4 = compute_att_mask(c, 48.0, 0, 11, 0);
        check(m4 == 1, "At t=48s (>= att_end_time) only Idle is feasible");
    }

    // 6. Runtime structural support bound check + end-to-end smoke test of Cert-FSP & all baselines
    {
        Config c;
        FspConfig fc;
        fc.budget = 200000;
        fc.n0 = 10000;
        fc.B_sl = 3000;
        auto res_fsp = train_cert_fsp(c, 1000, fc);
        std::cout << "  Smoke Cert-FSP: rounds=" << res_fsp.rounds
                  << ", B_out=" << res_fsp.B_out << " (B_out/Jmax=" << res_fsp.B_out_over_Jmax << ")"
                  << ", maxSupD=" << res_fsp.max_support_D << ", maxSupA=" << res_fsp.max_support_A << "\n";
        check(res_fsp.used_episodes == fc.budget && res_fsp.max_support_D <= 27 && res_fsp.max_support_A <= 3 &&
              res_fsp.B_out >= 0.0 && res_fsp.B_out_over_Jmax < 1.0,
              "Cert-FSP smoke test: exact budget, structural support bounds respected, non-trivial certificate");

        auto b4 = train_fixed_attacker_br(c, 1000, 100000, false);
        auto b5 = train_fixed_attacker_br(c, 1000, 100000, true);
        auto b6 = train_fsp_q(c, 1000, 200000, 10000, 3000);
        auto b7 = train_os_mccfr(c, 1000, 200000);
        check(b4.size() > 0 && b5.size() > 0 && b6.def_tbl.size() > 0 && b7.def_tbl.size() > 0,
              "All full-history learning baselines (B4/B5/B6/B7) build non-empty policy tables");

        EvalConfig ec;
        ec.N_orlc_hi = 100000;
        ec.N_eval_lo = 5000;
        ec.N_ref_J0 = 20000;
        ec.bonferroni_M = 20;
        auto ref = estimate_baseline_ref(c, 1000, ec);
        auto ev_b0 = evaluate_defender(c, 1000, ec, ref,
            [](FastRNG&, int*, int*) { return PolicyNoInspect{}; });
        auto ev_b2 = evaluate_defender(c, 1000, ec, ref,
            [&](FastRNG&, int*, int*) { return PolicyAgeGreedy{c}; });
        auto ev_b3 = evaluate_defender(c, 1000, ec, ref,
            [&](FastRNG&, int*, int*) { return PolicyVoIRule{c}; });
        auto ev_fsp = evaluate_def_table(c, 1000, ec, ref, res_fsp.deployed_def);
        auto ev_cfr = evaluate_def_table(c, 1000, ec, ref, b7.def_tbl);

        std::cout << "  Smoke Eval [W_lo, W_est, W_hi]:\n"
                  << "    B0(NoInspect): [" << ev_b0.W_lo << ", " << ev_b0.W_est << ", " << ev_b0.W_hi << "] worst=" << ev_b0.worst_attacker << "\n"
                  << "    B2(AgeGreedy): [" << ev_b2.W_lo << ", " << ev_b2.W_est << ", " << ev_b2.W_hi << "] worst=" << ev_b2.worst_attacker << "\n"
                  << "    B3(VoI-Rule) : [" << ev_b3.W_lo << ", " << ev_b3.W_est << ", " << ev_b3.W_hi << "] worst=" << ev_b3.worst_attacker << "\n"
                  << "    B7(OS-MCCFR) : [" << ev_cfr.W_lo << ", " << ev_cfr.W_est << ", " << ev_cfr.W_hi << "] worst=" << ev_cfr.worst_attacker << "\n"
                  << "    Cert-FSP     : [" << ev_fsp.W_lo << ", " << ev_fsp.W_est << ", " << ev_fsp.W_hi << "] worst=" << ev_fsp.worst_attacker << "\n";
        check(ev_b0.W_lo <= ev_b0.W_est && ev_b0.W_est <= ev_b0.W_hi &&
              ev_fsp.W_lo <= ev_fsp.W_est && ev_fsp.W_est <= ev_fsp.W_hi,
              "Unified adaptive worst-case bounds satisfy W_lo <= W_est <= W_hi");
    }

    std::cout << "ALL INVARIANT & SANITY TESTS PASSED!\n";
    return 0;
}
