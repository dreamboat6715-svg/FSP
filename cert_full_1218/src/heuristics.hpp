#pragma once
// Streamlined, repaired heuristic defenders (B0-B3) and scripted attacker library
// (used for B4 Nominal-BR, B5 Mix-BR, and independent lower-bound evaluation).

#include "sim.hpp"
#include "encoding.hpp"
#include <algorithm>
#include <cmath>

namespace cbtc {

// B0: No-Inspection anchor
struct PolicyNoInspect {
    inline int operator()(int, const DefObs&) const noexcept { return 0; }
};

// B1: Uniform Random over feasible action set F_n^D (also fallback strategy xi_D)
struct PolicyRandomDef {
    FastRNG& rng;
    inline int operator()(int, const DefObs& o) noexcept {
        return uniform_from_mask(o.mask, rng.uniform01());
    }
};

struct PolicyRandomAtt {
    FastRNG& rng;
    inline int operator()(int, const AttObs& o) noexcept {
        return uniform_from_mask(o.mask, rng.uniform01());
    }
};

// B2: Repaired Age-Greedy Short-Window heuristic (Cooldown-aware & anomaly-triggered).
// Unlike the broken legacy B2 (which spammed 4 actions/episode even with age=0 or in cooldown),
// this triggers S only on links in normal service (phase==0) with downstream trains and
// an actual visible anomaly (stale report or summary score >= 0.25), prioritizing largest age.
struct PolicyAgeGreedy {
    const Config& cfg;
    inline int operator()(int, const DefObs& o) const noexcept {
        if (o.mask == 1) return 0;
        const double delta = 60.0 / double(cfg.T);
        const double t_now = o.step * delta;
        // Do not launch S if backup cannot activate before horizon end
        if (t_now + 0.125 * delta + 3.0 >= 59.5) return 0;

        int best_j = -1;
        double best_age = -1.0;
        double best_score = -1.0;
        for (int j = 0; j < cfg.M; ++j) {
            const int s_act = 2 * j + 1;
            if (!(o.mask & (1 << s_act))) continue;
            if (o.phase[j] != 0 || o.downstream[j] <= 0) continue;
            if (o.flag[j] == 0) continue;
            if (o.age[j] > best_age + 1e-9 ||
                (std::abs(o.age[j] - best_age) <= 1e-9 && o.score[j] > best_score + 1e-9)) {
                best_j = j;
                best_age = o.age[j];
                best_score = o.score[j];
            }
        }
        return (best_j >= 0) ? (2 * best_j + 1) : 0;
    }
};

// B3: Repaired Full-Observation Value-of-Information (VoI) Rule.
// Uses unquantized continuous observations (true braking margin s_j^*, downstream tasks,
// report age, reachable-set width, anomaly score, service phase) -- strictly more information
// than Cert-FSP (conservative strong heuristic benchmark).
//   - Avoids cooldown/switching/backup links and unreachable horizon tails.
//   - Chooses Short window (S) when report is stale (age > 1.5s) & urgent (M1).
//   - Chooses Long window (L) when report is fresh with summary anomaly (flag == 1, decoy band)
//     and L can finish before horizon end, filtering decoys instead of triggering cooldown (M3).
//   - Weights priority by downstream impact (M5) and braking urgency.
struct PolicyVoIRule {
    const Config& cfg;
    inline int operator()(int, const DefObs& o) const noexcept {
        if (o.mask == 1) return 0;
        const double delta = 60.0 / double(cfg.T);
        const double t_now = o.step * delta;
        const bool s_can_help = (t_now + 0.125 * delta + 3.0 < 59.0);
        const bool l_can_help = (t_now + 1.125 * delta + 3.0 < 58.0);

        int best_act = 0;
        double best_val = 0.0;
        for (int j = 0; j < cfg.M; ++j) {
            if (o.phase[j] != 0 || o.downstream[j] <= 0 || o.flag[j] == 0) continue;
            const int s_act = 2 * j + 1;
            const int l_act = 2 * j + 2;
            const bool can_s = s_can_help && ((o.mask & (1 << s_act)) != 0);
            const bool can_l = l_can_help && ((o.mask & (1 << l_act)) != 0);

            int chosen = 0;
            double urgency = 0.0;
            if (o.flag[j] == 2) {
                // Report is already stale (> 1.5s): braking margin is eroding rapidly -> need S!
                if (!can_s) continue;
                chosen = s_act;
                const double tight_margin = (o.margin[j] < 30.0) ? 1.8 : ((o.margin[j] < 100.0) ? 1.2 : 0.6);
                urgency = 2.0 * tight_margin + std::min(2.5, o.age[j] / 4.0) + std::min(1.5, o.width[j] / 60.0);
            } else {
                // Fresh report with visible summary anomaly (flag == 1): likely decoy or replay.
                // Use Long window L to filter decoy (5% FPR vs 70% for S) if affordable and useful.
                if (can_l && o.score[j] >= 0.50) {
                    chosen = l_act;
                    urgency = 0.8 + o.score[j];
                } else {
                    continue; // Avoid falling into S-decoy trap
                }
            }
            const double val = double(o.downstream[j]) * urgency;
            if (val > best_val) {
                best_val = val;
                best_act = chosen;
            }
        }
        return best_act;
    }
};

// 6 representative adaptive/scripted attack policies (all strictly feasible for any Config).
// Used to train B4 (Nominal-BR = script 0) and B5 (Mix-BR = uniform over scripts 0..5),
// and also included in the evaluation lower-bound suite alongside the ORLC adaptive attacker.
constexpr int NUM_SCRIPT_ATTACKS = 6;

inline int pick_if_feasible(int mask, int preferred, int fallback = 0) noexcept {
    if (preferred >= 0 && (mask & (1 << preferred))) return preferred;
    if (fallback >= 0 && (mask & (1 << fallback))) return fallback;
    return 0;
}

struct ScriptedAttacker {
    const Config& cfg;
    int script_id = 0;
    bool triggered_cooldown = false;

    inline int operator()(int n, const AttObs& o) noexcept {
        const int L0_S = make_att_action(0, AttMode::Suppress);
        const int L0_D = make_att_action(0, AttMode::Delay);
        const int L0_R = make_att_action(0, AttMode::Replay);
        const int L0_M = make_att_action(0, AttMode::Decoy);
        const int L1_S = make_att_action(1, AttMode::Suppress);
        const int L1_D = make_att_action(1, AttMode::Delay);

        switch (script_id) {
            case 0: // Nominal: Persistent 2-period Suppress on Link 1 in periods n=1,2 (exact I1!)
                if (n == 1 || n == 2) return pick_if_feasible(o.mask, L0_S, L0_D);
                return 0;

            case 1: // Early Persistent Suppress on Link 1 in periods n=0,1
                if (n == 0 || n == 1) return pick_if_feasible(o.mask, L0_S, L0_D);
                return 0;

            case 2: // Adaptive Decoy -> Replay Probe (beta_2) -> Cooldown Strike (exact I2!)
                if (n == 0) return pick_if_feasible(o.mask, L0_M);
                if (n == 1) return pick_if_feasible(o.mask, L0_R);
                if (n == 2) {
                    triggered_cooldown = (o.beta_bin >= 1);
                    return pick_if_feasible(o.mask, L0_S, L0_D);
                }
                if (n == 3) return pick_if_feasible(o.mask, L0_S, L0_D);
                return 0;

            case 3: // Persistent Arrival Delay on Link 1 across periods n=0,1 (or n=1,2)
                if (n == 1 || n == 2) return pick_if_feasible(o.mask, L0_D);
                if (n == 0) return pick_if_feasible(o.mask, L0_R);
                return 0;

            case 4: // Decoy-induced slot-lock exploitation: Decoy L1 (1.0) at n=0 -> Delay L1 (1.5) at n=1,2 (total 4.0)
                    // Exploits defenders that use Long window L at t_1 (locking the sole slot at t_2!)
                if (n == 0) return pick_if_feasible(o.mask, L0_M);
                if (n == 1 || n == 2) return pick_if_feasible(o.mask, L0_D, L0_S);
                return 0;

            case 5: // Link 2 Persistent Suppress (n=1,2) + Early Link 2 / Link 1 pressure
                if (n == 1 || n == 2) return pick_if_feasible(o.mask, L1_S, L1_D);
                return 0;

            default:
                return 0;
        }
    }
};

} // namespace cbtc
