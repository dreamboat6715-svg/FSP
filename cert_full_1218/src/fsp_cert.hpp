#pragma once
// Algorithm 1 (Cert-FSP): True Two-Player Fictitious Self-Play with Policy Certificates.
// Strictly implements Section IV-B, IV-C, IV-D, IV-E (Algorithm 1) and Theorem 1 / 2
// of CBTC_FSP_CN.md, plus all ablation switches (A0_Jmax, A1-A6).

#include "orlc.hpp"
#include "heuristics.hpp"
#include <cmath>
#include <string>
#include <vector>

namespace cbtc {

struct FspConfig {
    long long budget = 10000000LL;  // Total training episodes N_max
    int n0 = 30000;                 // Per-round episode cap base: n_r = n0 * r
    int B_sl = 3000;                // Equal-batch SL episodes per side per round
    double eta0 = 0.22;             // Target response precision: eta_r = eta0 / sqrt(r)
    double delta_tr = 0.05;         // Joint training failure probability
    double eps_eng = 1e-6;          // Operational tolerance (task-seconds)

    // Ablation switches (experiment_design.md Section 2)
    OrlcOptions orlc_opt{};         // A0_Jmax (use_tight_span=false), A1 (global_bonus), A2 (default_support)
    bool reuse_response_sl = false; // A3: reuse response trajectories instead of reference opponent xi_{-k}
    bool deploy_last = false;       // A4: output last round average instead of min-v_A_bar strategy
    bool infinite_cap = false;      // A5: n_r = +infinity (no per-round cap)
    bool fixed_eta = false;         // A6: eta_r = eta0 (constant, not shrinking with 1/sqrt(r))
};

struct RoundRecord {
    int round = 0;
    long long episodes = 0;
    int nD = 0, nA = 0;
    double widthD = 1.0, widthA = 1.0;
    double hiD_min = 1.0, hiA_min = 1.0;
    double B_out = 0.0;             // In task-seconds: R_norm * (hiA_min + hiD_min - 1)
    double B_out_norm = 1.0;        // Normalized gap upper bound in [0, 1]
    size_t histD = 0, histA = 0;
    int max_supD = 0, max_supA = 0;
    int selected_round = 0;
};

struct CertFspOutput {
    DefPolicyTable deployed_def;
    AttPolicyTable deployed_att;
    DefPolicyTable last_def;
    AttPolicyTable last_att;

    double hiD_min = 1.0;
    double hiA_min = 1.0;
    double B_out = 0.0;             // Task-seconds
    double B_out_norm = 1.0;        // Normalized by R_norm
    double B_out_over_Jmax = 1.0;   // B_out / J_max (direct comparison to paper criterion Q2)
    double norm_scale = 42.0;

    long long used_episodes = 0;
    int rounds = 0;
    int selected_round_D = 0;
    int selected_round_A = 0;
    int max_support_D = 0;
    int max_support_A = 0;
    std::string stop_reason = "budget";
    std::vector<RoundRecord> curve;
};

// Collect B_sl supervised episodes for Defender (policy_D vs xi_A) and Attacker (xi_D vs policy_A).
inline void run_supervised_batch(const Config& cfg,
                                 DefPolicyTable& sl_D, AttPolicyTable& sl_A,
                                 const DefOrlc* br_D, const AttOrlc* br_A,
                                 int seed, long long& ep_counter, int B_sl) {
    // Defender SL batch: pi_{D,r} (or xi_D if br_D == nullptr) vs reference opponent xi_A
    for (int i = 0; i < B_sl; ++i) {
        const long long id = ep_counter++;
        const U64 fkey = make_key(30, seed, U64(id));
        FastRNG r_def(make_key(31, seed, U64(id)));
        FastRNG r_att(make_key(32, seed, U64(id)));
        U32 sl_node = 1;
        int prev_d = 0;

        if (br_D) {
            DefOrlc::PureDefRunner runner{*br_D};
            PolicyRandomAtt ref_att{r_att};
            simulate(cfg, fkey,
                [&](int n, const DefObs& o) -> int {
                    const U64 sym = encode_def_symbol(cfg, o, prev_d);
                    const int a = runner(n, o);
                    sl_node = sl_D.get_or_create(sl_node, sym);
                    sl_D.add_weight(sl_node, a, 1.0);
                    prev_d = a;
                    return a;
                },
                ref_att);
        } else {
            PolicyRandomAtt ref_att{r_att};
            simulate(cfg, fkey,
                [&](int, const DefObs& o) -> int {
                    const U64 sym = encode_def_symbol(cfg, o, prev_d);
                    const int a = uniform_from_mask(o.mask, r_def.uniform01());
                    sl_node = sl_D.get_or_create(sl_node, sym);
                    sl_D.add_weight(sl_node, a, 1.0);
                    prev_d = a;
                    return a;
                },
                ref_att);
        }
    }

    // Attacker SL batch: reference opponent xi_D vs pi_{A,r} (or xi_A if br_A == nullptr)
    for (int i = 0; i < B_sl; ++i) {
        const long long id = ep_counter++;
        const U64 fkey = make_key(33, seed, U64(id));
        FastRNG r_def(make_key(34, seed, U64(id)));
        FastRNG r_att(make_key(35, seed, U64(id)));
        U32 sl_node = 1;
        int prev_a = 0;

        if (br_A) {
            AttOrlc::PureAttRunner runner{*br_A};
            PolicyRandomDef ref_def{r_def};
            simulate(cfg, fkey,
                ref_def,
                [&](int n, const AttObs& o) -> int {
                    const U64 sym = encode_att_symbol(cfg, o, prev_a);
                    const int a = runner(n, o);
                    sl_node = sl_A.get_or_create(sl_node, sym);
                    sl_A.add_weight(sl_node, a, 1.0);
                    prev_a = a;
                    return a;
                });
        } else {
            PolicyRandomDef ref_def{r_def};
            simulate(cfg, fkey,
                ref_def,
                [&](int, const AttObs& o) -> int {
                    const U64 sym = encode_att_symbol(cfg, o, prev_a);
                    const int a = uniform_from_mask(o.mask, r_att.uniform01());
                    sl_node = sl_A.get_or_create(sl_node, sym);
                    sl_A.add_weight(sl_node, a, 1.0);
                    prev_a = a;
                    return a;
                });
        }
    }
}

inline CertFspOutput train_cert_fsp(const Config& cfg, int seed, const FspConfig& fc) {
    CertFspOutput out;
    out.deployed_def = DefPolicyTable(cfg.num_def_actions());
    out.deployed_att = AttPolicyTable(cfg.num_att_actions());
    out.last_def = DefPolicyTable(cfg.num_def_actions());
    out.last_att = AttPolicyTable(cfg.num_att_actions());
    out.norm_scale = fc.orlc_opt.use_tight_span ? cfg.J_span() : cfg.J_max();

    DefPolicyTable avg_D(cfg.num_def_actions()), sl_D(cfg.num_def_actions());
    AttPolicyTable avg_A(cfg.num_att_actions()), sl_A(cfg.num_att_actions());

    const double pi = std::acos(-1.0);
    long long ep_counter = 0;

    // Step 1 of Algorithm 1: initial uniform supervised batch (r=0)
    if (fc.budget < 2LL * fc.B_sl) {
        out.stop_reason = "budget";
        return out;
    }
    if (!fc.reuse_response_sl) {
        run_supervised_batch(cfg, sl_D, sl_A, nullptr, nullptr, seed, ep_counter, fc.B_sl);
    }

    for (int r = 1; ep_counter < fc.budget; ++r) {
        const long long cap = fc.infinite_cap ? fc.budget : (static_cast<long long>(fc.n0) * r);
        const double eta = fc.fixed_eta ? fc.eta0 : (fc.eta0 / std::sqrt(double(r)));
        const double delta_kr = (3.0 * fc.delta_tr) / (pi * pi * double(r) * double(r));

        DefOrlc d_search(cfg, false, delta_kr, fc.orlc_opt);
        AttOrlc a_search(cfg, true, delta_kr, fc.orlc_opt);

        bool dd = false, ad = false;
        bool stopped = false;

        auto check_bounds = [&]() -> bool {
            const double cur_b_norm = out.hiA_min + out.hiD_min - 1.0;
            const double cur_b = out.norm_scale * cur_b_norm;
            if (cur_b < -1e-9) {
                out.stop_reason = "inconsistent";
                return true;
            }
            if (cur_b <= fc.eps_eng) {
                out.stop_reason = "precision";
                return true;
            }
            return false;
        };

        while ((!dd || !ad) && ep_counter < fc.budget) {
            if (!dd) {
                const long long id = ep_counter++;
                FastRNG r_att(make_key(21, seed, U64(id)));
                AttTableRunner opp_A{cfg, avg_A, r_att};
                d_search.sample_defender(make_key(20, seed, U64(id)), opp_A,
                                         fc.reuse_response_sl ? &sl_D : nullptr);
                if (d_search.min_hi <= out.hiD_min) {
                    out.hiD_min = d_search.min_hi;
                    if (out.selected_round_A != r) {
                        out.deployed_att = avg_A;
                        out.selected_round_A = r;
                    }
                }
                dd = (d_search.samples >= cap) || (d_search.min_width <= eta);
                if (check_bounds()) { stopped = true; break; }
            }
            if (!ad && ep_counter < fc.budget) {
                const long long id = ep_counter++;
                FastRNG r_def(make_key(23, seed, U64(id)));
                DefTableRunner opp_D{cfg, avg_D, r_def};
                a_search.sample_attacker(make_key(22, seed, U64(id)), opp_D,
                                         fc.reuse_response_sl ? &sl_A : nullptr);
                if (a_search.min_hi <= out.hiA_min) {
                    out.hiA_min = a_search.min_hi;
                    if (!fc.deploy_last && out.selected_round_D != r) {
                        out.deployed_def = avg_D;
                        out.selected_round_D = r;
                    }
                }
                ad = (a_search.samples >= cap) || (a_search.min_width <= eta);
                if (check_bounds()) { stopped = true; break; }
            }
        }

        out.rounds = r;
        out.max_support_D = std::max(out.max_support_D, d_search.max_support_obs);
        out.max_support_A = std::max(out.max_support_A, a_search.max_support_obs);
        out.B_out_norm = out.hiA_min + out.hiD_min - 1.0;
        out.B_out = out.norm_scale * out.B_out_norm;
        out.B_out_over_Jmax = out.B_out / cfg.J_max();

        out.curve.push_back({
            r, ep_counter, d_search.samples, a_search.samples,
            d_search.min_width, a_search.min_width,
            out.hiD_min, out.hiA_min, out.B_out, out.B_out_norm,
            d_search.nodes.size(), a_search.nodes.size(),
            out.max_support_D, out.max_support_A, out.selected_round_D
        });

        if (stopped || ep_counter >= fc.budget) break;

        // If remaining budget cannot cover next SL batch, spend remainder tightening bounds on frozen targets.
        if (!fc.reuse_response_sl && (fc.budget - ep_counter < 2LL * fc.B_sl)) {
            while (ep_counter < fc.budget) {
                const long long id = ep_counter++;
                if ((id & 1LL) == 0) {
                    FastRNG r_att(make_key(21, seed, U64(id)));
                    AttTableRunner opp_A{cfg, avg_A, r_att};
                    d_search.sample_defender(make_key(20, seed, U64(id)), opp_A);
                    if (d_search.min_hi <= out.hiD_min) {
                        out.hiD_min = d_search.min_hi;
                        if (out.selected_round_A != r) {
                            out.deployed_att = avg_A;
                            out.selected_round_A = r;
                        }
                    }
                } else {
                    FastRNG r_def(make_key(23, seed, U64(id)));
                    DefTableRunner opp_D{cfg, avg_D, r_def};
                    a_search.sample_attacker(make_key(22, seed, U64(id)), opp_D);
                    if (a_search.min_hi <= out.hiA_min) {
                        out.hiA_min = a_search.min_hi;
                        if (!fc.deploy_last && out.selected_round_D != r) {
                            out.deployed_def = avg_D;
                            out.selected_round_D = r;
                        }
                    }
                }
                if (check_bounds()) break;
            }
            out.B_out_norm = out.hiA_min + out.hiD_min - 1.0;
            out.B_out = out.norm_scale * out.B_out_norm;
            out.B_out_over_Jmax = out.B_out / cfg.J_max();
            break;
        }

        // Step 5 of Algorithm 1: restore minimal-width responses and update SL average tables
        d_search.restore_best();
        a_search.restore_best();
        if (!fc.reuse_response_sl) {
            run_supervised_batch(cfg, sl_D, sl_A, &d_search, &a_search, seed, ep_counter, fc.B_sl);
        }
        avg_D = sl_D;
        avg_A = sl_A;
    }

    out.used_episodes = ep_counter;
    out.last_def = avg_D;
    out.last_att = avg_A;
    if (fc.deploy_last) {
        out.deployed_def = avg_D;
        out.selected_round_D = out.rounds;
    }
    return out;
}

} // namespace cbtc
