// Tier A: True Two-Player Adaptive Abstract Stochastic Game (T=3, Delta=20s, beta_2 feedback).
// Two modes:
//   1. `calibrate <K_per_seq> <out_dir>`: Stratified exact-field calibration from src/sim.hpp
//      producing zero-missing-cell empirical transition probabilities and terminal payoffs.
//   2. `train <frozen_txt> <lp_val_txt> <n_seeds> <budget> <out_dir>`:
//      Runs Cert-FSP (delta=0.05 & 0.20), Repaired FSP-Q (B6), and OS-MCCFR (B7) on the EXACT
//      frozen two-player game tree, checking Lemma 1 & Theorem 1 (Eq. 19-20) at EVERY planning step
//      using exact backward-induction best-response oracles for BOTH players!

#include "sim.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace cbtc;

// Tier A configuration: T=3 (t=0,20,40s), M=2, B_0^A=4.5 (9 half-units), att_end=60s (all 3 periods)
static Config make_tierA_config() {
    Config c;
    c.T = 3;
    c.M = 2;
    c.att_budget2 = 9;    // 4.5: allows Decoy(1.0)+Replay(0.5)+Suppress(2.0)=3.5 or 2xSuppress=4.0, blocks 3xSuppress
    c.att_end_time = 60.0; // Attacker acts at n=0, 1, 2
    c.beta_feedback = true;
    c.beta_bins = 3;
    return c;
}

static int def_a2_count(int d1) noexcept {
    return (d1 == 2 || d1 == 4) ? 1 : 5;
}

// ===========================================================================
// MODE 1: Stratified Two-Player Calibration from src/sim.hpp
// ===========================================================================
struct CalCell {
    int count = 0;
    double sum_J = 0.0;
};

static int run_calibrate(int K_cal, const std::string& out_dir) {
    const Config cfg = make_tierA_config();
    auto t0 = std::chrono::steady_clock::now();

    // Enumerate all feasible (a0, d1, a1) triples
    struct Prefix {
        int a0, d1, a1;
        int mask2A;
        std::vector<int> feas_a2;
    };
    std::vector<Prefix> prefixes;
    for (int a0 = 0; a0 < 9; ++a0) {
        int p1 = 0, b1 = cfg.att_budget2, l1 = 0;
        update_att_state(cfg, a0, p1, b1, l1);
        const int mask1A = compute_att_mask(cfg, 20.0, p1, b1, l1);
        for (int a1 = 0; a1 < 9; ++a1) {
            if (!(mask1A & (1 << a1))) continue;
            int p2 = p1, b2 = b1, l2 = l1;
            update_att_state(cfg, a1, p2, b2, l2);
            const int mask2A = compute_att_mask(cfg, 40.0, p2, b2, l2);
            std::vector<int> fa2;
            for (int a2 = 0; a2 < 9; ++a2) if (mask2A & (1 << a2)) fa2.push_back(a2);
            for (int d1 = 0; d1 < 5; ++d1) {
                prefixes.push_back({a0, d1, a1, mask2A, fa2});
            }
        }
    }
    std::cout << "Tier A calibration: " << prefixes.size() << " feasible (a0,d1,a1) prefixes, K=" << K_cal << std::endl;

    // Key packing:
    //   h1 in 0..8, h2 in 0..35 (flags*4 + result), beta2 in 0..2
    //   Use common field keys across all (d2, a2) for a given (a0, d1, a1) -> ZERO missing terminal cells!
    std::map<std::array<int, 2>, int> cnt_h1; // (a0, h1) -> count
    std::map<std::array<int, 6>, int> cnt_h2; // (a0, h1, d1, a1, h2, beta2) -> count
    std::map<std::array<int, 8>, CalCell> cnt_term; // (a0, h1, d1, a1, h2, beta2, d2, a2) -> (n, sum_J)

    double idle_J_sum = 0.0;
    const int N_idle = 100000;
    for (int i = 0; i < N_idle; ++i) {
        idle_J_sum += simulate_baseline(cfg, make_key(70, 999, U64(i))).J;
    }

    #pragma omp parallel for schedule(dynamic, 4)
    for (int pi = 0; pi < int(prefixes.size()); ++pi) {
        const auto& pr = prefixes[pi];
        const int n_d2 = def_a2_count(pr.d1);
        std::map<std::array<int, 2>, int> l_h1;
        std::map<std::array<int, 6>, int> l_h2;
        std::map<std::array<int, 8>, CalCell> l_term;

        for (int k = 0; k < K_cal; ++k) {
            // Identical exogenous field for all (d2, a2) sharing (a0, d1, a1)
            const U64 fkey = make_key(71, pi, U64(k));
            int obs_h1 = -1, obs_h2 = -1, obs_b2 = -1;

            for (int d2 = 0; d2 < n_d2; ++d2) {
                for (int a2 : pr.feas_a2) {
                    int h1 = 0, h2 = 0, b2 = 0;
                    auto def_pol = [&](int n, const DefObs& o) -> int {
                        if (n == 0) return 0;
                        if (n == 1) {
                            h1 = 3 * o.flag[0] + o.flag[1];
                            return pr.d1;
                        }
                        const int r = o.result[0] + o.result[1];
                        h2 = (3 * o.flag[0] + o.flag[1]) * 4 + r;
                        return d2;
                    };
                    auto att_pol = [&](int n, const AttObs& o) -> int {
                        if (n == 0) return pr.a0;
                        if (n == 1) return pr.a1;
                        b2 = o.beta_bin;
                        return a2;
                    };
                    const EpisodeResult res = simulate(cfg, fkey, def_pol, att_pol);
                    if (obs_h1 < 0) { obs_h1 = h1; obs_h2 = h2; obs_b2 = b2; }
                    else if (h1 != obs_h1 || h2 != obs_h2 || b2 != obs_b2) {
                        throw std::logic_error("causal mismatch in stratified calibration");
                    }
                    auto& cell = l_term[{pr.a0, h1, pr.d1, pr.a1, h2, b2, d2, a2}];
                    cell.count++;
                    cell.sum_J += res.J;
                }
            }
            if (pr.d1 == 0 && pr.a1 == 0) l_h1[{pr.a0, obs_h1}]++;
            l_h2[{pr.a0, obs_h1, pr.d1, pr.a1, obs_h2, obs_b2}]++;
        }

        #pragma omp critical
        {
            for (const auto& kv : l_h1) cnt_h1[kv.first] += kv.second;
            for (const auto& kv : l_h2) cnt_h2[kv.first] += kv.second;
            for (const auto& kv : l_term) {
                auto& dst = cnt_term[kv.first];
                dst.count += kv.second.count;
                dst.sum_J += kv.second.sum_J;
            }
        }
    }

    // Write compact calibration files for solve_and_verify.py
    {
        std::ofstream f(out_dir + "/cal_h1.csv");
        f << "a0,h1,count\n";
        for (const auto& kv : cnt_h1) f << kv.first[0] << ',' << kv.first[1] << ',' << kv.second << '\n';
    }
    {
        std::ofstream f(out_dir + "/cal_h2.csv");
        f << "a0,h1,d1,a1,h2,beta2,count\n";
        for (const auto& kv : cnt_h2) {
            f << kv.first[0] << ',' << kv.first[1] << ',' << kv.first[2] << ','
              << kv.first[3] << ',' << kv.first[4] << ',' << kv.first[5] << ',' << kv.second << '\n';
        }
    }
    {
        std::ofstream f(out_dir + "/cal_term.csv");
        f << std::setprecision(15);
        f << "a0,h1,d1,a1,h2,beta2,d2,a2,count,mean_J\n";
        for (const auto& kv : cnt_term) {
            f << kv.first[0] << ',' << kv.first[1] << ',' << kv.first[2] << ',' << kv.first[3] << ','
              << kv.first[4] << ',' << kv.first[5] << ',' << kv.first[6] << ',' << kv.first[7] << ','
              << kv.second.count << ',' << (kv.second.sum_J / double(kv.second.count)) << '\n';
        }
    }
    {
        std::ofstream f(out_dir + "/cal_meta.txt");
        f << std::setprecision(15) << (idle_J_sum / double(N_idle)) << '\n';
    }

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "Tier A calibration written (" << cnt_term.size() << " terminal cells) in "
              << std::fixed << std::setprecision(2) << dt << " s.\n";
    return 0;
}

// ===========================================================================
// MODE 2: Exact Frozen Two-Player Game Engine + Exact BR Oracle + Trainers
// ===========================================================================
struct FrozenTwoPlayerGame {
    double J_lo = 117.0, J_span = 42.0, lp_val_norm = 0.0, J0_base = 117.4;

    // Indexed sets of reachable infosets
    int n_D1 = 9;                     // h1 in 0..8 (always 5 actions)
    int n_D2 = 0;                     // reachable (h1, d1, h2)
    int n_A0 = 1;                     // single root (9 actions)
    int n_A1 = 9;                     // a0 in 0..8 (with maskA1[a0])
    int n_A2 = 0;                     // reachable (a0, a1, beta2)

    struct D2Info { int h1, d1, h2, n_act; };
    struct A2Info { int a0, a1, beta2, mask; std::vector<int> acts; };
    std::vector<D2Info> d2_info;
    std::vector<A2Info> a2_info;
    std::array<int, 9> a1_mask{};
    std::array<std::vector<int>, 9> a1_acts;

    // Transition tables:
    //   p1[a0] -> vector of (prob, h1)
    //   p2[(a0, h1, d1, a1)] -> vector of (prob, d2_id, a2_id)
    //   payoff[(d2_id, a2_id)] -> dense matrix [n_d2_act * 9] of normalized J in [0, 1]
    struct DrawCat {
        std::vector<double> cdf;
        std::vector<int> idx;
        void build(const std::vector<std::pair<double, int>>& items) {
            cdf.clear(); idx.clear();
            double s = 0.0;
            for (const auto& kv : items) {
                if (kv.first > 0.0) { s += kv.first; cdf.push_back(s); idx.push_back(kv.second); }
            }
            if (!cdf.empty()) cdf.back() = 1.0;
        }
        inline int sample(FastRNG& r) const noexcept {
            double u = r.uniform01();
            size_t i = 0;
            while (i + 1 < cdf.size() && u >= cdf[i]) ++i;
            return idx[i];
        }
    };

    struct JointOutcome {
        double prob;
        int d2_id;
        int a2_id;
        int cell_idx; // index into term_payoff
    };

    std::array<std::vector<std::pair<double, int>>, 9> p1_vec;
    std::array<DrawCat, 9> p1_draw;

    // Indexed by key = ((a0 * 9 + h1) * 5 + d1) * 9 + a1  (size <= 9*9*5*9 = 3645)
    static constexpr int KEY2_MAX = 9 * 9 * 5 * 9;
    std::vector<std::vector<JointOutcome>> p2_vec;
    std::vector<DrawCat> p2_draw;

    // For each joint outcome cell_idx: payoff[d2 * 9 + a2] normalized in [0, 1]
    std::vector<std::array<double, 45>> term_payoff;

    static inline int key2(int a0, int h1, int d1, int a1) noexcept {
        return ((a0 * 9 + h1) * 5 + d1) * 9 + a1;
    }

    void load(const std::string& frozen_path, const std::string& lp_path) {
        std::ifstream f(frozen_path);
        if (!f) throw std::runtime_error("cannot open " + frozen_path);
        f >> J_lo >> J_span >> J0_base;
        f >> n_D2 >> n_A2;
        d2_info.resize(n_D2);
        for (int i = 0; i < n_D2; ++i) f >> d2_info[i].h1 >> d2_info[i].d1 >> d2_info[i].h2 >> d2_info[i].n_act;
        for (int a0 = 0; a0 < 9; ++a0) {
            f >> a1_mask[a0];
            a1_acts[a0].clear();
            for (int a1 = 0; a1 < 9; ++a1) if (a1_mask[a0] & (1 << a1)) a1_acts[a0].push_back(a1);
        }
        a2_info.resize(n_A2);
        for (int i = 0; i < n_A2; ++i) {
            f >> a2_info[i].a0 >> a2_info[i].a1 >> a2_info[i].beta2 >> a2_info[i].mask;
            a2_info[i].acts.clear();
            for (int a2 = 0; a2 < 9; ++a2) if (a2_info[i].mask & (1 << a2)) a2_info[i].acts.push_back(a2);
        }

        int n_p1 = 0;
        f >> n_p1;
        for (int i = 0; i < n_p1; ++i) {
            int a0, h1; double pr;
            f >> a0 >> h1 >> pr;
            p1_vec[a0].emplace_back(pr, h1);
        }
        for (int a0 = 0; a0 < 9; ++a0) p1_draw[a0].build(p1_vec[a0]);

        p2_vec.assign(KEY2_MAX, {});
        p2_draw.resize(KEY2_MAX);
        int n_cells = 0;
        f >> n_cells;
        term_payoff.resize(n_cells);
        for (int c = 0; c < n_cells; ++c) {
            int a0, h1, d1, a1, d2_id, a2_id, n_entries;
            double pr;
            f >> a0 >> h1 >> d1 >> a1 >> d2_id >> a2_id >> pr >> n_entries;
            const int k = key2(a0, h1, d1, a1);
            p2_vec[k].push_back({pr, d2_id, a2_id, c});
            term_payoff[c].fill(0.0);
            for (int e = 0; e < n_entries; ++e) {
                int d2, a2; double j_norm;
                f >> d2 >> a2 >> j_norm;
                term_payoff[c][d2 * 9 + a2] = j_norm;
            }
        }
        for (int k = 0; k < KEY2_MAX; ++k) {
            if (!p2_vec[k].empty()) {
                std::vector<std::pair<double, int>> items;
                for (int i = 0; i < int(p2_vec[k].size()); ++i) items.emplace_back(p2_vec[k][i].prob, i);
                p2_draw[k].build(items);
            }
        }

        std::ifstream lf(lp_path);
        if (!lf) throw std::runtime_error("cannot open " + lp_path);
        lf >> lp_val_norm;
    }
};

// Behavioral strategy profiles on the frozen Tier A game
struct TierAPolicy {
    std::array<std::array<double, 5>, 9> pi_D1{};
    std::vector<std::array<double, 5>> pi_D2;
    std::array<double, 9> pi_A0{};
    std::array<std::array<double, 9>, 9> pi_A1{};
    std::vector<std::array<double, 9>> pi_A2;

    void init_uniform(const FrozenTwoPlayerGame& g) {
        for (int h = 0; h < 9; ++h) pi_D1[h].fill(0.2);
        pi_D2.assign(g.n_D2, {});
        for (int i = 0; i < g.n_D2; ++i) {
            pi_D2[i].fill(0.0);
            double inv = 1.0 / double(g.d2_info[i].n_act);
            for (int a = 0; a < g.d2_info[i].n_act; ++a) pi_D2[i][a] = inv;
        }
        pi_A0.fill(1.0 / 9.0);
        for (int a0 = 0; a0 < 9; ++a0) {
            pi_A1[a0].fill(0.0);
            double inv = 1.0 / double(g.a1_acts[a0].size());
            for (int a1 : g.a1_acts[a0]) pi_A1[a0][a1] = inv;
        }
        pi_A2.assign(g.n_A2, {});
        for (int i = 0; i < g.n_A2; ++i) {
            pi_A2[i].fill(0.0);
            double inv = 1.0 / double(g.a2_info[i].acts.size());
            for (int a2 : g.a2_info[i].acts) pi_A2[i][a2] = inv;
        }
    }
};

// EXACT Backward-Induction Best Response Oracles on the Frozen Two-Player Game!
// Returns V*_D(pi_A) in [0, 1] (defender maximizes 1 - J_norm) and V*_A(pi_D) in [0, 1] (attacker maximizes J_norm).
static double exact_def_br(const FrozenTwoPlayerGame& g, const TierAPolicy& pol) {
    // Accumulate weighted payoff at each Defender leaf infoset d2_id for each action d2
    std::vector<std::array<double, 5>> leaf_val(g.n_D2, {0, 0, 0, 0, 0});
    for (int a0 = 0; a0 < 9; ++a0) {
        const double pa0 = pol.pi_A0[a0];
        if (pa0 <= 0.0) continue;
        for (const auto& [ph1, h1] : g.p1_vec[a0]) {
            for (int d1 = 0; d1 < 5; ++d1) {
                for (int a1 : g.a1_acts[a0]) {
                    const double pa1 = pol.pi_A1[a0][a1];
                    if (pa1 <= 0.0) continue;
                    const double w_pre = pa0 * ph1 * pa1;
                    for (const auto& jo : g.p2_vec[g.key2(a0, h1, d1, a1)]) {
                        const double w = w_pre * jo.prob;
                        const int nd2 = g.d2_info[jo.d2_id].n_act;
                        const auto& a2_acts = g.a2_info[jo.a2_id].acts;
                        for (int d2 = 0; d2 < nd2; ++d2) {
                            double ev = 0.0;
                            for (int a2 : a2_acts) {
                                ev += pol.pi_A2[jo.a2_id][a2] * (1.0 - g.term_payoff[jo.cell_idx][d2 * 9 + a2]);
                            }
                            leaf_val[jo.d2_id][d2] += w * ev;
                        }
                    }
                }
            }
        }
    }
    double best_d1[9][5]{};
    for (int i = 0; i < g.n_D2; ++i) {
        const auto& info = g.d2_info[i];
        double best = -1e18;
        for (int d2 = 0; d2 < info.n_act; ++d2) best = std::max(best, leaf_val[i][d2]);
        best_d1[info.h1][info.d1] += best;
    }
    double total = 0.0;
    for (int h1 = 0; h1 < 9; ++h1) {
        double best = -1e18;
        for (int d1 = 0; d1 < 5; ++d1) best = std::max(best, best_d1[h1][d1]);
        total += best;
    }
    return total;
}

static double exact_att_br(const FrozenTwoPlayerGame& g, const TierAPolicy& pol) {
    // Accumulate weighted payoff at each Attacker leaf infoset a2_id for each feasible action a2
    std::vector<std::array<double, 9>> leaf_val(g.n_A2);
    for (auto& a : leaf_val) a.fill(0.0);
    for (int a0 = 0; a0 < 9; ++a0) {
        for (const auto& [ph1, h1] : g.p1_vec[a0]) {
            for (int d1 = 0; d1 < 5; ++d1) {
                const double pd1 = pol.pi_D1[h1][d1];
                if (pd1 <= 0.0) continue;
                for (int a1 : g.a1_acts[a0]) {
                    const double w_pre = ph1 * pd1;
                    for (const auto& jo : g.p2_vec[g.key2(a0, h1, d1, a1)]) {
                        const double w = w_pre * jo.prob;
                        const int nd2 = g.d2_info[jo.d2_id].n_act;
                        for (int a2 : g.a2_info[jo.a2_id].acts) {
                            double ev = 0.0;
                            for (int d2 = 0; d2 < nd2; ++d2) {
                                ev += pol.pi_D2[jo.d2_id][d2] * g.term_payoff[jo.cell_idx][d2 * 9 + a2];
                            }
                            leaf_val[jo.a2_id][a2] += w * ev;
                        }
                    }
                }
            }
        }
    }
    double best_a1[9][9]{};
    for (int i = 0; i < g.n_A2; ++i) {
        const auto& info = g.a2_info[i];
        double best = -1e18;
        for (int a2 : info.acts) best = std::max(best, leaf_val[i][a2]);
        best_a1[info.a0][info.a1] += best;
    }
    double best_a0 = -1e18;
    for (int a0 = 0; a0 < 9; ++a0) {
        double best = -1e18;
        for (int a1 : g.a1_acts[a0]) best = std::max(best, best_a1[a0][a1]);
        best_a0 = std::max(best_a0, best);
    }
    return best_a0;
}

// Exact evaluation of a pure Defender policy (d1[9], d2[n_D2]) against pol.pi_A
static double exact_eval_pure_D(const FrozenTwoPlayerGame& g, const TierAPolicy& pol,
                                const int* d1_pol, const int* d2_pol) {
    double val = 0.0;
    for (int a0 = 0; a0 < 9; ++a0) {
        const double pa0 = pol.pi_A0[a0];
        if (pa0 <= 0.0) continue;
        for (const auto& [ph1, h1] : g.p1_vec[a0]) {
            const int d1 = d1_pol[h1];
            for (int a1 : g.a1_acts[a0]) {
                const double pa1 = pol.pi_A1[a0][a1];
                if (pa1 <= 0.0) continue;
                const double w_pre = pa0 * ph1 * pa1;
                for (const auto& jo : g.p2_vec[g.key2(a0, h1, d1, a1)]) {
                    const int d2 = d2_pol[jo.d2_id];
                    double ev = 0.0;
                    for (int a2 : g.a2_info[jo.a2_id].acts) {
                        ev += pol.pi_A2[jo.a2_id][a2] * (1.0 - g.term_payoff[jo.cell_idx][d2 * 9 + a2]);
                    }
                    val += w_pre * jo.prob * ev;
                }
            }
        }
    }
    return val;
}

// Exact evaluation of a pure Attacker policy (a0, a1[9], a2[n_A2]) against pol.pi_D
static double exact_eval_pure_A(const FrozenTwoPlayerGame& g, const TierAPolicy& pol,
                                int a0, const int* a1_pol, const int* a2_pol) {
    double val = 0.0;
    const int a1 = a1_pol[a0];
    for (const auto& [ph1, h1] : g.p1_vec[a0]) {
        for (int d1 = 0; d1 < 5; ++d1) {
            const double pd1 = pol.pi_D1[h1][d1];
            if (pd1 <= 0.0) continue;
            const double w_pre = ph1 * pd1;
            for (const auto& jo : g.p2_vec[g.key2(a0, h1, d1, a1)]) {
                const int a2 = a2_pol[jo.a2_id];
                const int nd2 = g.d2_info[jo.d2_id].n_act;
                double ev = 0.0;
                for (int d2 = 0; d2 < nd2; ++d2) {
                    ev += pol.pi_D2[jo.d2_id][d2] * g.term_payoff[jo.cell_idx][d2 * 9 + a2];
                }
                val += w_pre * jo.prob * ev;
            }
        }
    }
    return val;
}

// Fast exact ORLC edge for Tier A (follows paper Lemma 1 verbatim)
struct TAEdge {
    int z = 0, n = 0, d_sw = 1;
    double sum_lo = 0.0, sum_hi = 0.0;
    double lo = 0.0, hi = 1.0;
    double offset = 0.0; // 0.5 * (d_sw*ln2 + logterm + 2*ln(z))
    inline void recompute(double log_n) noexcept {
        const double rad = std::sqrt((offset + log_n) / double(n));
        hi = std::min(1.0, sum_hi / double(n) + rad);
        lo = std::max(0.0, sum_lo / double(n) - rad);
    }
};

struct TierAResponseD {
    const FrozenTwoPlayerGame& g;
    const std::vector<double>& logs;
    double half_logterm;
    int z = 0, n = 0;
    double root_off = 0.0;
    TAEdge d1_e[9][5]{};
    int d1_pick[9]{};
    std::vector<std::array<TAEdge, 5>> d2_e;
    std::vector<int> d2_pick;
    int vis_h1[9]{};
    std::vector<int> vis_d2;
    double root_sum_lo = 0.0, root_sum_hi = 0.0;
    double lo = 0.0, hi = 1.0;
    double min_hi = 1.0, min_width = 1.0;
    int saved_d1[9]{};
    std::vector<int> saved_d2;

    TierAResponseD(const FrozenTwoPlayerGame& game, double delta_kr, const std::vector<double>& lgs)
        : g(game), logs(lgs), d2_e(game.n_D2), d2_pick(game.n_D2, 0),
          vis_d2(game.n_D2, 0), saved_d2(game.n_D2, 0) {
        const double pi = std::acos(-1.0);
        half_logterm = 0.5 * std::log((pi * pi * pi * pi) / (36.0 * delta_kr));
        root_off = fresh_off(9); // root -> h1 has support <= 9
    }

    inline double fresh_off(int d_sw) noexcept {
        return half_logterm + logs[++z] + 0.5 * double(d_sw) * std::log(2.0);
    }

    inline void plan_d1(int h1) noexcept {
        int b = 0;
        for (int a = 1; a < 5; ++a) {
            if (d1_e[h1][a].hi > d1_e[h1][b].hi ||
                (d1_e[h1][a].hi == d1_e[h1][b].hi && d1_e[h1][a].n < d1_e[h1][b].n)) b = a;
        }
        d1_pick[h1] = b;
    }

    inline void plan_d2(int id) noexcept {
        const int na = g.d2_info[id].n_act;
        int b = 0;
        for (int a = 1; a < na; ++a) {
            if (d2_e[id][a].hi > d2_e[id][b].hi ||
                (d2_e[id][a].hi == d2_e[id][b].hi && d2_e[id][a].n < d2_e[id][b].n)) b = a;
        }
        d2_pick[id] = b;
    }

    void episode(const TierAPolicy& opp, FastRNG& rng) {
        const int a0 = draw_categorical(opp.pi_A0.data(), 9, rng.uniform01());
        const int h1 = g.p1_draw[a0].sample(rng);
        const int d1 = d1_pick[h1];
        TAEdge& e1 = d1_e[h1][d1];
        if (e1.z == 0) {
            const int d_sup = (d1 == 1 || d1 == 3) ? 27 : 9;
            e1.z = 1; e1.d_sw = d_sup; e1.offset = fresh_off(d_sup);
        }
        const int a1 = draw_categorical(opp.pi_A1[a0].data(), 9, rng.uniform01());
        const int k2 = g.key2(a0, h1, d1, a1);
        const int jidx = g.p2_draw[k2].sample(rng);
        const auto& jo = g.p2_vec[k2][jidx];
        const int d2_id = jo.d2_id;
        const int d2 = d2_pick[d2_id];
        TAEdge& e2 = d2_e[d2_id][d2];
        if (e2.z == 0) {
            e2.z = 1; e2.d_sw = 1; e2.offset = fresh_off(1);
        }
        const int a2 = draw_categorical(opp.pi_A2[jo.a2_id].data(), 9, rng.uniform01());
        const double rew = 1.0 - g.term_payoff[jo.cell_idx][d2 * 9 + a2];

        const double old_d2_lo = d2_e[d2_id][d2_pick[d2_id]].lo;
        const double old_d2_hi = d2_e[d2_id][d2_pick[d2_id]].hi;
        const double old_d1_lo = d1_e[h1][d1_pick[h1]].lo;
        const double old_d1_hi = d1_e[h1][d1_pick[h1]].hi;

        // Backup leaf
        e2.n++;
        e2.sum_lo += rew; e2.sum_hi += rew;
        e2.recompute(logs[e2.n]);
        plan_d2(d2_id);

        // Backup d1 edge
        const int t2 = vis_d2[d2_id]++;
        const double new_d2_lo = d2_e[d2_id][d2_pick[d2_id]].lo;
        const double new_d2_hi = d2_e[d2_id][d2_pick[d2_id]].hi;
        e1.sum_lo += double(t2 + 1) * new_d2_lo - double(t2) * old_d2_lo;
        e1.sum_hi += double(t2 + 1) * new_d2_hi - double(t2) * old_d2_hi;
        e1.n++;
        e1.recompute(logs[e1.n]);
        plan_d1(h1);

        // Backup root (root -> h1)
        const int t1 = vis_h1[h1]++;
        const double new_d1_lo = d1_e[h1][d1_pick[h1]].lo;
        const double new_d1_hi = d1_e[h1][d1_pick[h1]].hi;
        root_sum_lo += double(t1 + 1) * new_d1_lo - double(t1) * old_d1_lo;
        root_sum_hi += double(t1 + 1) * new_d1_hi - double(t1) * old_d1_hi;
        n++;
        const double rrad = std::sqrt((root_off + logs[n]) / double(n));
        hi = std::min(1.0, root_sum_hi / double(n) + rrad);
        lo = std::max(0.0, root_sum_lo / double(n) - rrad);

        if (hi < min_hi) min_hi = hi;
        if (hi - lo <= min_width) {
            min_width = hi - lo;
            for (int h = 0; h < 9; ++h) saved_d1[h] = d1_pick[h];
            saved_d2 = d2_pick;
        }
    }
};

struct TierAResponseA {
    const FrozenTwoPlayerGame& g;
    const std::vector<double>& logs;
    double half_logterm;
    int z = 0, n = 0;
    TAEdge a0_e[9]{};
    int a0_pick = 0;
    TAEdge a1_e[9][9]{};
    int a1_pick[9]{};
    std::vector<std::array<TAEdge, 9>> a2_e;
    std::vector<int> a2_pick;
    int vis_a1[9]{};
    std::vector<int> vis_a2;
    double lo = 0.0, hi = 1.0;
    double min_hi = 1.0, min_width = 1.0;
    int saved_a0 = 0;
    int saved_a1[9]{};
    std::vector<int> saved_a2;

    TierAResponseA(const FrozenTwoPlayerGame& game, double delta_kr, const std::vector<double>& lgs)
        : g(game), logs(lgs), a2_e(game.n_A2), a2_pick(game.n_A2, 0),
          vis_a2(game.n_A2, 0), saved_a2(game.n_A2, 0) {
        const double pi = std::acos(-1.0);
        half_logterm = 0.5 * std::log((pi * pi * pi * pi) / (36.0 * delta_kr));
        // Initialize feasible default picks (0 is always feasible)
        for (int a0 = 0; a0 < 9; ++a0) a1_pick[a0] = 0;
    }

    inline double fresh_off(int d_sw) noexcept {
        return half_logterm + logs[++z] + 0.5 * double(d_sw) * std::log(2.0);
    }

    inline void plan_a0() noexcept {
        int b = 0;
        for (int a = 1; a < 9; ++a) {
            if (a0_e[a].hi > a0_e[b].hi || (a0_e[a].hi == a0_e[b].hi && a0_e[a].n < a0_e[b].n)) b = a;
        }
        a0_pick = b;
    }

    inline void plan_a1(int a0) noexcept {
        int b = g.a1_acts[a0][0];
        for (int a : g.a1_acts[a0]) {
            if (a1_e[a0][a].hi > a1_e[a0][b].hi ||
                (a1_e[a0][a].hi == a1_e[a0][b].hi && a1_e[a0][a].n < a1_e[a0][b].n)) b = a;
        }
        a1_pick[a0] = b;
    }

    inline void plan_a2(int id) noexcept {
        const auto& acts = g.a2_info[id].acts;
        int b = acts[0];
        for (int a : acts) {
            if (a2_e[id][a].hi > a2_e[id][b].hi ||
                (a2_e[id][a].hi == a2_e[id][b].hi && a2_e[id][a].n < a2_e[id][b].n)) b = a;
        }
        a2_pick[id] = b;
    }

    void episode(const TierAPolicy& opp, FastRNG& rng) {
        const int a0 = a0_pick;
        TAEdge& e0 = a0_e[a0];
        if (e0.z == 0) { e0.z = 1; e0.d_sw = 1; e0.offset = fresh_off(1); } // beta_1 == 0 deterministically!

        const int h1 = g.p1_draw[a0].sample(rng);
        const int d1 = draw_categorical(opp.pi_D1[h1].data(), 5, rng.uniform01());
        const int a1 = a1_pick[a0];
        TAEdge& e1 = a1_e[a0][a1];
        if (e1.z == 0) {
            const int d_sup = (a1 == 0) ? 1 : 3; // beta_2 in {0,1,2} if a1!=0 else {0}
            e1.z = 1; e1.d_sw = d_sup; e1.offset = fresh_off(d_sup);
        }

        const int k2 = g.key2(a0, h1, d1, a1);
        const int jidx = g.p2_draw[k2].sample(rng);
        const auto& jo = g.p2_vec[k2][jidx];
        const int d2 = draw_categorical(opp.pi_D2[jo.d2_id].data(), g.d2_info[jo.d2_id].n_act, rng.uniform01());
        const int a2_id = jo.a2_id;
        const int a2 = a2_pick[a2_id];
        TAEdge& e2 = a2_e[a2_id][a2];
        if (e2.z == 0) { e2.z = 1; e2.d_sw = 1; e2.offset = fresh_off(1); }
        const double rew = g.term_payoff[jo.cell_idx][d2 * 9 + a2];

        const double old_a2_lo = a2_e[a2_id][a2_pick[a2_id]].lo;
        const double old_a2_hi = a2_e[a2_id][a2_pick[a2_id]].hi;
        const double old_a1_lo = a1_e[a0][a1_pick[a0]].lo;
        const double old_a1_hi = a1_e[a0][a1_pick[a0]].hi;

        // Backup a2
        e2.n++;
        e2.sum_lo += rew; e2.sum_hi += rew;
        e2.recompute(logs[e2.n]);
        plan_a2(a2_id);

        // Backup a1 (if a1==0, beta_2==0 deterministically -> exact zero transition radius!)
        const int t2 = vis_a2[a2_id]++;
        const double new_a2_lo = a2_e[a2_id][a2_pick[a2_id]].lo;
        const double new_a2_hi = a2_e[a2_id][a2_pick[a2_id]].hi;
        e1.sum_lo += double(t2 + 1) * new_a2_lo - double(t2) * old_a2_lo;
        e1.sum_hi += double(t2 + 1) * new_a2_hi - double(t2) * old_a2_hi;
        e1.n++;
        if (a1 == 0) {
            e1.hi = std::min(1.0, e1.sum_hi / double(e1.n));
            e1.lo = std::max(0.0, e1.sum_lo / double(e1.n));
        } else {
            e1.recompute(logs[e1.n]);
        }
        plan_a1(a0);

        // Backup a0 (deterministic transition beta_1==0 -> exact zero transition radius!)
        const int t1 = vis_a1[a0]++;
        const double new_a1_lo = a1_e[a0][a1_pick[a0]].lo;
        const double new_a1_hi = a1_e[a0][a1_pick[a0]].hi;
        e0.sum_lo += double(t1 + 1) * new_a1_lo - double(t1) * old_a1_lo;
        e0.sum_hi += double(t1 + 1) * new_a1_hi - double(t1) * old_a1_hi;
        e0.n++;
        e0.hi = std::min(1.0, e0.sum_hi / double(e0.n));
        e0.lo = std::max(0.0, e0.sum_lo / double(e0.n));
        plan_a0();

        n++;
        hi = a0_e[a0_pick].hi;
        lo = a0_e[a0_pick].lo;
        if (hi < min_hi) min_hi = hi;
        if (hi - lo <= min_width) {
            min_width = hi - lo;
            saved_a0 = a0_pick;
            for (int i = 0; i < 9; ++i) saved_a1[i] = a1_pick[i];
            saved_a2 = a2_pick;
        }
    }
};

struct TierACounts {
    int d1[9][5]{};
    std::vector<std::array<int, 5>> d2;
    int a0[9]{};
    int a1[9][9]{};
    std::vector<std::array<int, 9>> a2;

    explicit TierACounts(const FrozenTwoPlayerGame& g) : d2(g.n_D2), a2(g.n_A2) {}

    void to_policy(const FrozenTwoPlayerGame& g, TierAPolicy& pol) const {
        for (int h = 0; h < 9; ++h) {
            int s = 0; for (int a = 0; a < 5; ++a) s += d1[h][a];
            for (int a = 0; a < 5; ++a) pol.pi_D1[h][a] = s ? double(d1[h][a]) / s : 0.2;
        }
        for (int i = 0; i < g.n_D2; ++i) {
            int na = g.d2_info[i].n_act, s = 0;
            for (int a = 0; a < na; ++a) s += d2[i][a];
            pol.pi_D2[i].fill(0.0);
            for (int a = 0; a < na; ++a) pol.pi_D2[i][a] = s ? double(d2[i][a]) / s : 1.0 / na;
        }
        {
            int s = 0; for (int a = 0; a < 9; ++a) s += a0[a];
            for (int a = 0; a < 9; ++a) pol.pi_A0[a] = s ? double(a0[a]) / s : 1.0 / 9.0;
        }
        for (int i = 0; i < 9; ++i) {
            int s = 0; for (int a : g.a1_acts[i]) s += a1[i][a];
            pol.pi_A1[i].fill(0.0);
            for (int a : g.a1_acts[i]) pol.pi_A1[i][a] = s ? double(a1[i][a]) / s : 1.0 / g.a1_acts[i].size();
        }
        for (int i = 0; i < g.n_A2; ++i) {
            int s = 0; for (int a : g.a2_info[i].acts) s += a2[i][a];
            pol.pi_A2[i].fill(0.0);
            for (int a : g.a2_info[i].acts) pol.pi_A2[i][a] = s ? double(a2[i][a]) / s : 1.0 / g.a2_info[i].acts.size();
        }
    }
};

static void tierA_sl_batch(const FrozenTwoPlayerGame& g, TierACounts& cnt, FastRNG& rng, int B_sl,
                           const int* d1_pol, const int* d2_pol,
                           int a0_pol, const int* a1_pol, const int* a2_pol) {
    // Defender SL vs uniform Attacker xi_A
    for (int i = 0; i < B_sl; ++i) {
        const int a0 = rng.choice(9);
        const int h1 = g.p1_draw[a0].sample(rng);
        const int d1 = d1_pol ? d1_pol[h1] : rng.choice(5);
        const int a1 = g.a1_acts[a0][rng.choice(int(g.a1_acts[a0].size()))];
        const int k2 = g.key2(a0, h1, d1, a1);
        const auto& jo = g.p2_vec[k2][g.p2_draw[k2].sample(rng)];
        const int nd2 = g.d2_info[jo.d2_id].n_act;
        const int d2 = d2_pol ? d2_pol[jo.d2_id] : rng.choice(nd2);
        cnt.d1[h1][d1]++;
        cnt.d2[jo.d2_id][d2]++;
    }
    // Attacker SL vs uniform Defender xi_D
    for (int i = 0; i < B_sl; ++i) {
        const int a0 = (a0_pol >= 0) ? a0_pol : rng.choice(9);
        const int h1 = g.p1_draw[a0].sample(rng);
        const int d1 = rng.choice(5);
        const int a1 = a1_pol ? a1_pol[a0] : g.a1_acts[a0][rng.choice(int(g.a1_acts[a0].size()))];
        const int k2 = g.key2(a0, h1, d1, a1);
        const auto& jo = g.p2_vec[k2][g.p2_draw[k2].sample(rng)];
        const auto& fa2 = g.a2_info[jo.a2_id].acts;
        const int a2 = a2_pol ? a2_pol[jo.a2_id] : fa2[rng.choice(int(fa2.size()))];
        cnt.a0[a0]++;
        cnt.a1[a0][a1]++;
        cnt.a2[jo.a2_id][a2]++;
    }
}

static int run_train_tierA(const std::string& frozen_path, const std::string& lp_path,
                           int n_seeds, long long budget, const std::string& out_dir) {
    FrozenTwoPlayerGame g;
    g.load(frozen_path, lp_path);
    std::cout << "Tier A loaded: n_D2=" << g.n_D2 << " n_A2=" << g.n_A2
              << " LP_value_norm=" << std::setprecision(10) << g.lp_val_norm
              << " (J*=" << g.J_lo + g.J_span * g.lp_val_norm << ", W*="
              << g.J_lo + g.J_span * g.lp_val_norm - g.J0_base << ")" << std::endl;

    const int N0 = 1500, B_sl = 256;
    std::vector<double> logs(size_t(budget + 10), 0.0);
    for (size_t i = 1; i < logs.size(); ++i) logs[i] = std::log(double(i));

    // Checkpoints for E2 convergence comparison
    std::vector<long long> ckpts;
    for (long long c = 20000; c <= budget; c = (c < 200000 ? c + 20000 : (c < 1000000 ? c + 100000 : c + 500000))) {
        ckpts.push_back(c);
    }
    if (ckpts.empty() || ckpts.back() != budget) ckpts.push_back(budget);

    struct EndpointRow {
        std::string method;
        double delta;
        int seed;
        long long episodes;
        double exact_gap;       // task-seconds
        double def_regret;      // W_q(sigma_D) - V_q^* in task-seconds
        double worst_net_loss;  // W_q(sigma_D) in task-seconds
        double B_out;           // task-seconds (-1 for uncertified)
        int violated_any;       // 1 if ANY Lemma 1 / Theorem 1 violation at any checkpoint
        double min_margin;      // minimum margin across all checkpoints (negative = violation)
    };
    struct CurveRow {
        std::string method;
        double delta;
        int seed;
        long long episodes;
        double exact_gap;
        double def_regret;
        double B_out;
    };

    std::vector<EndpointRow> end_rows;
    std::vector<CurveRow> cur_rows;
    const double pi = std::acos(-1.0);

    // 1. Cert-FSP at delta = 0.05 and delta = 0.20 (E1 Coverage + E2 Convergence)
    for (double delta_tr : {0.05, 0.20}) {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int s = 0; s < n_seeds; ++s) {
            FastRNG rng(make_key(delta_tr < 0.1 ? 80 : 81, 1000 + s, 0));
            TierACounts cnt(g);
            TierAPolicy avg;
            avg.init_uniform(g);

            long long played = 0;
            tierA_sl_batch(g, cnt, rng, B_sl, nullptr, nullptr, -1, nullptr, nullptr);
            played += 2 * B_sl;

            double hiD_min = 1.0, hiA_min = 1.0;
            double exact_vD_sel = exact_def_br(g, avg);
            double exact_vA_sel = exact_att_br(g, avg);
            double min_margin = 1e9;
            int violated = 0;
            size_t next_ck = 0;
            std::vector<CurveRow> lc;

            for (int r = 1; played < budget; ++r) {
                const long long nr = static_cast<long long>(N0) * r;
                const double eta = 0.02 / std::sqrt(double(r));
                const double delta_kr = (3.0 * delta_tr) / (pi * pi * double(r) * double(r));

                const double vD_opt = exact_def_br(g, avg);
                const double vA_opt = exact_att_br(g, avg);
                const double G_r = vD_opt + vA_opt - 1.0;

                TierAResponseD xD(g, delta_kr, logs);
                TierAResponseA xA(g, delta_kr, logs);

                auto audit_step = [&]() {
                    if (xD.hi <= hiD_min) { hiD_min = xD.hi; exact_vD_sel = vD_opt; }
                    if (xA.hi <= hiA_min) { hiA_min = xA.hi; exact_vA_sel = vA_opt; }
                    // Check Lemma 1 (upper & lower vs V*_k,r) and Theorem 1 Eq. (19) & (20)
                    const double b_out_n = hiD_min + hiA_min - 1.0;
                    const double g_bar_r = xD.hi + xA.hi - 1.0;
                    const double sel_gap = exact_vD_sel + exact_vA_sel - 1.0;
                    const double m1 = std::min({xD.hi - vD_opt, vD_opt - xD.lo,
                                                xA.hi - vA_opt, vA_opt - xA.lo});
                    const double m19 = std::min({g_bar_r - G_r,
                                                 G_r + (xD.hi - xD.lo) + (xA.hi - xA.lo) - g_bar_r});
                    const double m20 = std::min({hiA_min - exact_vA_sel,
                                                 exact_vA_sel - g.lp_val_norm,
                                                 b_out_n - sel_gap});
                    const double m = std::min({m1, m19, m20});
                    if (m < min_margin) min_margin = m;
                    if (m < -1e-9) violated = 1;
                };

                audit_step();
                while (played < budget) {
                    const bool left = (xD.n < nr) && (xD.hi - xD.lo > eta);
                    const bool right = (xA.n < nr) && (xA.hi - xA.lo > eta);
                    if (!left && !right) break;
                    if (left) {
                        xD.episode(avg, rng);
                        played++;
                        audit_step();
                    }
                    if (played < budget && right) {
                        xA.episode(avg, rng);
                        played++;
                        audit_step();
                    }
                    while (next_ck < ckpts.size() && played >= ckpts[next_ck]) {
                        const double sel_gap = (exact_vD_sel + exact_vA_sel - 1.0) * g.J_span;
                        const double reg = (exact_vA_sel - g.lp_val_norm) * g.J_span;
                        const double bout = (hiD_min + hiA_min - 1.0) * g.J_span;
                        lc.push_back({"Cert_FSP", delta_tr, 1000 + s, ckpts[next_ck], sel_gap, reg, bout});
                        next_ck++;
                    }
                }
                // Check pure candidate Lemma 1 exactness at round end
                const double vD_cand = exact_eval_pure_D(g, avg, xD.d1_pick, xD.d2_pick.data());
                const double vA_cand = exact_eval_pure_A(g, avg, xA.a0_pick, xA.a1_pick, xA.a2_pick.data());
                const double mc = std::min({vD_cand - xD.lo, vD_opt - vD_cand,
                                            vA_cand - xA.lo, vA_opt - vA_cand});
                if (mc < min_margin) min_margin = mc;
                if (mc < -1e-9) violated = 1;

                if (budget - played < 2 * B_sl) break;
                tierA_sl_batch(g, cnt, rng, B_sl, xD.saved_d1, xD.saved_d2.data(),
                               xA.saved_a0, xA.saved_a1, xA.saved_a2.data());
                played += 2 * B_sl;
                cnt.to_policy(g, avg);
            }

            const double sel_gap = (exact_vD_sel + exact_vA_sel - 1.0) * g.J_span;
            const double reg = (exact_vA_sel - g.lp_val_norm) * g.J_span;
            const double w_net = g.J_lo + g.J_span * exact_vA_sel - g.J0_base;
            const double bout = (hiD_min + hiA_min - 1.0) * g.J_span;
            while (next_ck < ckpts.size()) {
                lc.push_back({"Cert_FSP", delta_tr, 1000 + s, ckpts[next_ck], sel_gap, reg, bout});
                next_ck++;
            }

            #pragma omp critical
            {
                end_rows.push_back({"Cert_FSP", delta_tr, 1000 + s, played, sel_gap, reg, w_net, bout, violated, min_margin});
                for (auto& cr : lc) cur_rows.push_back(cr);
            }
        }
    }

    // 2. Repaired FSP-Q (B6) on the exact same frozen two-player game
    #pragma omp parallel for schedule(dynamic, 1)
    for (int s = 0; s < n_seeds; ++s) {
        FastRNG rng(make_key(82, 1000 + s, 0));
        TierACounts cnt(g);
        TierAPolicy avg;
        avg.init_uniform(g);

        long long played = 0;
        tierA_sl_batch(g, cnt, rng, B_sl, nullptr, nullptr, -1, nullptr, nullptr);
        played += 2 * B_sl;
        size_t next_ck = 0;
        std::vector<CurveRow> lc;

        for (int r = 1; played < budget; ++r) {
            const long long nr = static_cast<long long>(N0) * r;
            const double eps = std::max(0.05, 0.35 / std::sqrt(double(r)));

            // Fresh tabular Q learners with polynomial step size & neutral init 0.5
            double qD1[9][5]; int vD1[9][5]{};
            for (int h = 0; h < 9; ++h) for (int a = 0; a < 5; ++a) qD1[h][a] = 0.5;
            std::vector<std::array<double, 5>> qD2(g.n_D2);
            std::vector<std::array<int, 5>> vD2(g.n_D2);
            for (int i = 0; i < g.n_D2; ++i) { qD2[i].fill(0.5); vD2[i].fill(0); }

            double qA0[9]; int vA0[9]{};
            for (int a = 0; a < 9; ++a) qA0[a] = 0.5;
            double qA1[9][9]; int vA1[9][9]{};
            for (int a0 = 0; a0 < 9; ++a0) for (int a = 0; a < 9; ++a) qA1[a0][a] = 0.5;
            std::vector<std::array<double, 9>> qA2(g.n_A2);
            std::vector<std::array<int, 9>> vA2(g.n_A2);
            for (int i = 0; i < g.n_A2; ++i) { qA2[i].fill(0.5); vA2[i].fill(0); }

            auto pick_eps = [&](const double* q, const int* vis, const std::vector<int>& acts) -> int {
                for (int a : acts) if (vis[a] == 0) return a;
                if (rng.uniform01() < eps) return acts[rng.choice(int(acts.size()))];
                int best = acts[0];
                for (int a : acts) if (q[a] > q[best]) best = a;
                return best;
            };
            const std::vector<int> a0_all = {0,1,2,3,4,5,6,7,8};
            const std::vector<int> d_all5 = {0,1,2,3,4};
            const std::vector<int> d_one  = {0};

            for (long long k = 0; k < nr && played < budget; ++k) {
                // D step
                {
                    const int a0 = draw_categorical(avg.pi_A0.data(), 9, rng.uniform01());
                    const int h1 = g.p1_draw[a0].sample(rng);
                    const int d1 = pick_eps(qD1[h1], vD1[h1], d_all5);
                    const int a1 = draw_categorical(avg.pi_A1[a0].data(), 9, rng.uniform01());
                    const int k2 = g.key2(a0, h1, d1, a1);
                    const auto& jo = g.p2_vec[k2][g.p2_draw[k2].sample(rng)];
                    const auto& d2_acts = (g.d2_info[jo.d2_id].n_act == 5) ? d_all5 : d_one;
                    const int d2 = pick_eps(qD2[jo.d2_id].data(), vD2[jo.d2_id].data(), d2_acts);
                    const int a2 = draw_categorical(avg.pi_A2[jo.a2_id].data(), 9, rng.uniform01());
                    const double rew = 1.0 - g.term_payoff[jo.cell_idx][d2 * 9 + a2];
                    int n2 = ++vD2[jo.d2_id][d2];
                    qD2[jo.d2_id][d2] += std::pow(double(n2), -0.6) * (rew - qD2[jo.d2_id][d2]);
                    double mx2 = -1e9;
                    for (int a : d2_acts) mx2 = std::max(mx2, qD2[jo.d2_id][a]);
                    int n1 = ++vD1[h1][d1];
                    qD1[h1][d1] += std::pow(double(n1), -0.6) * (mx2 - qD1[h1][d1]);
                    played++;
                }
                // A step
                if (played < budget) {
                    const int a0 = pick_eps(qA0, vA0, a0_all);
                    const int h1 = g.p1_draw[a0].sample(rng);
                    const int d1 = draw_categorical(avg.pi_D1[h1].data(), 5, rng.uniform01());
                    const int a1 = pick_eps(qA1[a0], vA1[a0], g.a1_acts[a0]);
                    const int k2 = g.key2(a0, h1, d1, a1);
                    const auto& jo = g.p2_vec[k2][g.p2_draw[k2].sample(rng)];
                    const int d2 = draw_categorical(avg.pi_D2[jo.d2_id].data(), g.d2_info[jo.d2_id].n_act, rng.uniform01());
                    const auto& a2_acts = g.a2_info[jo.a2_id].acts;
                    const int a2 = pick_eps(qA2[jo.a2_id].data(), vA2[jo.a2_id].data(), a2_acts);
                    const double rew = g.term_payoff[jo.cell_idx][d2 * 9 + a2];
                    int n2 = ++vA2[jo.a2_id][a2];
                    qA2[jo.a2_id][a2] += std::pow(double(n2), -0.6) * (rew - qA2[jo.a2_id][a2]);
                    double mx2 = -1e9;
                    for (int a : a2_acts) mx2 = std::max(mx2, qA2[jo.a2_id][a]);
                    int n1 = ++vA1[a0][a1];
                    qA1[a0][a1] += std::pow(double(n1), -0.6) * (mx2 - qA1[a0][a1]);
                    double mx1 = -1e9;
                    for (int a : g.a1_acts[a0]) mx1 = std::max(mx1, qA1[a0][a]);
                    int n0 = ++vA0[a0];
                    qA0[a0] += std::pow(double(n0), -0.6) * (mx1 - qA0[a0]);
                    played++;
                }
                while (next_ck < ckpts.size() && played >= ckpts[next_ck]) {
                    const double vD = exact_def_br(g, avg);
                    const double vA = exact_att_br(g, avg);
                    lc.push_back({"B6_FSP_Q", 0.0, 1000 + s, ckpts[next_ck],
                                  (vD + vA - 1.0) * g.J_span, (vA - g.lp_val_norm) * g.J_span, -1.0});
                    next_ck++;
                }
            }
            if (budget - played < 2 * B_sl) break;

            // Extract pure greedy responses (NO epsilon noise into SL!)
            int gd1[9]{}, ga1[9]{};
            std::vector<int> gd2(g.n_D2, 0), ga2(g.n_A2, 0);
            for (int h = 0; h < 9; ++h) gd1[h] = int(std::max_element(qD1[h], qD1[h] + 5) - qD1[h]);
            for (int i = 0; i < g.n_D2; ++i) gd2[i] = int(std::max_element(qD2[i].begin(), qD2[i].begin() + g.d2_info[i].n_act) - qD2[i].begin());
            int ga0 = int(std::max_element(qA0, qA0 + 9) - qA0);
            for (int a0 = 0; a0 < 9; ++a0) {
                int b = g.a1_acts[a0][0];
                for (int a : g.a1_acts[a0]) if (qA1[a0][a] > qA1[a0][b]) b = a;
                ga1[a0] = b;
            }
            for (int i = 0; i < g.n_A2; ++i) {
                int b = g.a2_info[i].acts[0];
                for (int a : g.a2_info[i].acts) if (qA2[i][a] > qA2[i][b]) b = a;
                ga2[i] = b;
            }
            tierA_sl_batch(g, cnt, rng, B_sl, gd1, gd2.data(), ga0, ga1, ga2.data());
            played += 2 * B_sl;
            cnt.to_policy(g, avg);
        }

        const double vD = exact_def_br(g, avg), vA = exact_att_br(g, avg);
        const double gap = (vD + vA - 1.0) * g.J_span;
        const double reg = (vA - g.lp_val_norm) * g.J_span;
        const double w_net = g.J_lo + g.J_span * vA - g.J0_base;
        while (next_ck < ckpts.size()) {
            lc.push_back({"B6_FSP_Q", 0.0, 1000 + s, ckpts[next_ck], gap, reg, -1.0});
            next_ck++;
        }
        #pragma omp critical
        {
            end_rows.push_back({"B6_FSP_Q", 0.0, 1000 + s, played, gap, reg, w_net, -1.0, 0, 0.0});
            for (auto& cr : lc) cur_rows.push_back(cr);
        }
    }

    // 3. OS-MCCFR (B7) with exact lazy own-reach averaging on the exact same frozen two-player game
    #pragma omp parallel for schedule(dynamic, 1)
    for (int s = 0; s < n_seeds; ++s) {
        FastRNG rng(make_key(83, 1000 + s, 0));
        static constexpr double eps = 0.5;

        struct RegRow {
            std::array<double, 9> reg{}, sig{}, avg{};
            double last_r = 0.0;
            std::vector<int> acts;
            void init(const std::vector<int>& a) {
                acts = a; reg.fill(0.0); avg.fill(0.0); sig.fill(0.0); last_r = 0.0;
                double inv = 1.0 / double(acts.size());
                for (int k : acts) sig[k] = inv;
            }
            void touch(double cr) noexcept {
                double df = cr - last_r;
                if (df > 0.0) { for (int k : acts) avg[k] += df * sig[k]; last_r = cr; }
            }
            void update_sig() noexcept {
                double tot = 0.0;
                for (int k : acts) { double p = std::max(0.0, reg[k]); sig[k] = p; tot += p; }
                if (tot > 0.0) { for (int k : acts) sig[k] /= tot; }
                else { double inv = 1.0 / double(acts.size()); for (int k : acts) sig[k] = inv; }
            }
            int sample(bool exp, FastRNG& r, double& qp) const noexcept {
                double u = r.uniform01(), inv_k = 1.0 / double(acts.size());
                for (size_t i = 0; i < acts.size(); ++i) {
                    int k = acts[i];
                    double p = exp ? ((1.0 - eps) * sig[k] + eps * inv_k) : sig[k];
                    u -= p;
                    if (u < 0.0 || i + 1 == acts.size()) { qp = p; return k; }
                }
                qp = 1.0; return acts.back();
            }
            void export_dist(double* out) const noexcept {
                double tot = 0.0;
                for (int k : acts) tot += avg[k];
                for (int k : acts) out[k] = (tot > 0.0) ? (avg[k] / tot) : (1.0 / double(acts.size()));
            }
        };

        const std::vector<int> a0_all = {0,1,2,3,4,5,6,7,8};
        const std::vector<int> d_all5 = {0,1,2,3,4};
        const std::vector<int> d_one  = {0};

        RegRow rD1[9]; for (int h = 0; h < 9; ++h) rD1[h].init(d_all5);
        std::vector<RegRow> rD2(g.n_D2);
        for (int i = 0; i < g.n_D2; ++i) rD2[i].init(g.d2_info[i].n_act == 5 ? d_all5 : d_one);
        RegRow rA0; rA0.init(a0_all);
        RegRow rA1[9]; for (int a0 = 0; a0 < 9; ++a0) rA1[a0].init(g.a1_acts[a0]);
        std::vector<RegRow> rA2(g.n_A2);
        for (int i = 0; i < g.n_A2; ++i) rA2[i].init(g.a2_info[i].acts);

        long long itD = 0, itA = 0;
        size_t next_ck = 0;
        std::vector<CurveRow> lc;

        auto export_avg_pol = [&]() {
            TierAPolicy pol; pol.init_uniform(g);
            for (int h = 0; h < 9; ++h) { rD1[h].touch(double(itD)); rD1[h].export_dist(pol.pi_D1[h].data()); }
            for (int i = 0; i < g.n_D2; ++i) {
                const auto& inf = g.d2_info[i];
                rD2[i].touch(rD1[inf.h1].avg[inf.d1]);
                rD2[i].export_dist(pol.pi_D2[i].data());
            }
            rA0.touch(double(itA)); rA0.export_dist(pol.pi_A0.data());
            for (int a0 = 0; a0 < 9; ++a0) {
                rA1[a0].touch(rA0.avg[a0]);
                rA1[a0].export_dist(pol.pi_A1[a0].data());
            }
            for (int i = 0; i < g.n_A2; ++i) {
                const auto& inf = g.a2_info[i];
                rA2[i].touch(rA1[inf.a0].avg[inf.a1]);
                rA2[i].export_dist(pol.pi_A2[i].data());
            }
            return pol;
        };

        for (long long t = 0; t < budget; ++t) {
            const bool updA = ((t & 1LL) != 0);
            double qA0p = 1.0, qA1p = 1.0, qA2p = 1.0;
            double qD1p = 1.0, qD2p = 1.0;

            const int a0 = rA0.sample(updA, rng, qA0p);
            const int h1 = g.p1_draw[a0].sample(rng);
            const int d1 = rD1[h1].sample(!updA, rng, qD1p);
            const int a1 = rA1[a0].sample(updA, rng, qA1p);
            const int k2 = g.key2(a0, h1, d1, a1);
            const auto& jo = g.p2_vec[k2][g.p2_draw[k2].sample(rng)];
            const int d2 = rD2[jo.d2_id].sample(!updA, rng, qD2p);
            const int a2 = rA2[jo.a2_id].sample(updA, rng, qA2p);
            const double jn = g.term_payoff[jo.cell_idx][d2 * 9 + a2];

            if (!updA) {
                itD++;
                rD1[h1].touch(double(itD));
                rD2[jo.d2_id].touch(rD1[h1].avg[d1]);
                const double u = (1.0 - jn) - 0.5;
                const double qprod = qD1p * qD2p;
                const double sig2 = rD2[jo.d2_id].sig[d2];
                const double sig1 = rD1[h1].sig[d1];
                if (rD2[jo.d2_id].acts.size() > 1) {
                    const double W2 = u / qprod;
                    const double b2 = sig2 * W2;
                    for (int k : rD2[jo.d2_id].acts) rD2[jo.d2_id].reg[k] += ((k == d2) ? W2 : 0.0) - b2;
                    rD2[jo.d2_id].update_sig();
                }
                {
                    const double W1 = (u * sig2) / qprod;
                    const double b1 = sig1 * W1;
                    for (int k : rD1[h1].acts) rD1[h1].reg[k] += ((k == d1) ? W1 : 0.0) - b1;
                    rD1[h1].update_sig();
                }
            } else {
                itA++;
                rA0.touch(double(itA));
                rA1[a0].touch(rA0.avg[a0]);
                rA2[jo.a2_id].touch(rA1[a0].avg[a1]);
                const double u = jn - 0.5;
                const double qprod = qA0p * qA1p * qA2p;
                const double sig2 = rA2[jo.a2_id].sig[a2];
                const double sig1 = rA1[a0].sig[a1];
                const double sig0 = rA0.sig[a0];
                if (rA2[jo.a2_id].acts.size() > 1) {
                    const double W2 = u / qprod;
                    const double b2 = sig2 * W2;
                    for (int k : rA2[jo.a2_id].acts) rA2[jo.a2_id].reg[k] += ((k == a2) ? W2 : 0.0) - b2;
                    rA2[jo.a2_id].update_sig();
                }
                if (rA1[a0].acts.size() > 1) {
                    const double W1 = (u * sig2) / qprod;
                    const double b1 = sig1 * W1;
                    for (int k : rA1[a0].acts) rA1[a0].reg[k] += ((k == a1) ? W1 : 0.0) - b1;
                    rA1[a0].update_sig();
                }
                {
                    const double W0 = (u * sig1 * sig2) / qprod;
                    const double b0 = sig0 * W0;
                    for (int k : rA0.acts) rA0.reg[k] += ((k == a0) ? W0 : 0.0) - b0;
                    rA0.update_sig();
                }
            }

            if (next_ck < ckpts.size() && (t + 1) >= ckpts[next_ck]) {
                const auto pol = export_avg_pol();
                const double vD = exact_def_br(g, pol), vA = exact_att_br(g, pol);
                lc.push_back({"B7_OS_MCCFR", 0.0, 1000 + s, ckpts[next_ck],
                              (vD + vA - 1.0) * g.J_span, (vA - g.lp_val_norm) * g.J_span, -1.0});
                next_ck++;
            }
        }
        const auto pol = export_avg_pol();
        const double vD = exact_def_br(g, pol), vA = exact_att_br(g, pol);
        const double gap = (vD + vA - 1.0) * g.J_span;
        const double reg = (vA - g.lp_val_norm) * g.J_span;
        const double w_net = g.J_lo + g.J_span * vA - g.J0_base;
        #pragma omp critical
        {
            end_rows.push_back({"B7_OS_MCCFR", 0.0, 1000 + s, budget, gap, reg, w_net, -1.0, 0, 0.0});
            for (auto& cr : lc) cur_rows.push_back(cr);
        }
    }

    // Write Tier A outputs
    {
        std::ofstream f(out_dir + "/tierA_endpoints.csv");
        f << std::setprecision(10);
        f << "method,delta,seed,episodes,exact_gap,def_regret,worst_net_loss,B_out,violated_any,min_margin\n";
        for (const auto& r : end_rows) {
            f << r.method << ',' << r.delta << ',' << r.seed << ',' << r.episodes << ','
              << r.exact_gap << ',' << r.def_regret << ',' << r.worst_net_loss << ','
              << r.B_out << ',' << r.violated_any << ',' << r.min_margin << '\n';
        }
    }
    {
        std::ofstream f(out_dir + "/tierA_curves.csv");
        f << std::setprecision(10);
        f << "method,delta,seed,episodes,exact_gap,def_regret,B_out\n";
        for (const auto& r : cur_rows) {
            f << r.method << ',' << r.delta << ',' << r.seed << ',' << r.episodes << ','
              << r.exact_gap << ',' << r.def_regret << ',' << r.B_out << '\n';
        }
    }
    std::cout << "Tier A training completed (" << end_rows.size() << " runs).\n";
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage:\n  tierA_sim calibrate <K_per_seq> <out_dir>\n"
                  << "  tierA_sim train <frozen_txt> <lp_val_txt> <n_seeds> <budget> <out_dir>\n";
        return 1;
    }
    std::string cmd = argv[1];
    if (cmd == "calibrate") {
        return run_calibrate(std::stoi(argv[2]), argv[3]);
    } else if (cmd == "train") {
        return run_train_tierA(argv[2], argv[3], std::stoi(argv[4]), std::stoll(argv[5]), argv[6]);
    }
    std::cerr << "Unknown command: " << cmd << "\n";
    return 1;
}
