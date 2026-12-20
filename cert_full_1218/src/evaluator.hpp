#pragma once
// Unified Adaptive Worst-Case Evaluation Protocol (Paper Section III-F & Design Section 3).
// Evaluates ANY fixed defender policy (heuristic OR learned full-history table) under:
//   1. Adaptive Worst-Case Upper Bound W_hi: independent Attacker-side ORLC search over Pi_A^q
//      with Bonferroni-adjusted delta, minus independent Hoeffding lower bound on J^0.
//   2. Adaptive Worst-Case Lower Bound W_lo: paired evaluation (common random numbers with J^0)
//      on disjoint test stream against the strongest attacker among {ORLC-BR, 6 scripted attacks}.
//   3. Idle False-Alarm Overhead (against Idle attacker a=0) and Nominal Loss (against Script 0).
//   4. Full Operational Metrics (brake, stop, false_sw, cool_hit, actions, S/L split, unfinished,
//      fallback rate, train 2/3 delays, delay propagation ratio, P95 delays).

#include "sim.hpp"
#include "encoding.hpp"
#include "heuristics.hpp"
#include "orlc.hpp"
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace cbtc {

struct EvalConfig {
    long long N_orlc_hi = 1500000LL;   // Attacker ORLC search episodes for W_hi
    long long N_eval_lo = 50000LL;     // Disjoint paired episodes per candidate attacker for W_lo
    long long N_ref_J0  = 200000LL;    // Independent baseline J^0 episodes for J^0_low
    int bonferroni_M    = 200;         // Union bound over all evaluated (method x seed) deployments
    double alpha_family = 0.05;        // Family-wise error rate (0.025 upper, 0.025 lower)
    int stream_base     = 100;         // Evaluation stream base (strictly disjoint from training 20..69)
};

struct BaselineRef {
    double J0_mean = 0.0;
    double J0_low = 0.0;
    double brake_idle = 0.0;
    long long N_ref = 0;
    // Cached paired baseline trajectories for disjoint lower-bound evaluation (common random numbers!)
    std::vector<EpisodeResult> paired_base;
};

// Estimate independent baseline E[J^0], its Hoeffding lower bound, and cache paired lower-bound baselines.
inline BaselineRef estimate_baseline_ref(const Config& cfg, int seed, const EvalConfig& ec) {
    double sum_J = 0.0;
    long long sum_br = 0;
    for (long long i = 0; i < ec.N_ref_J0; ++i) {
        const EpisodeResult b = simulate_baseline(cfg, make_key(ec.stream_base + 0, seed, U64(i)));
        sum_J += b.J;
        sum_br += b.brake;
    }
    const double mean = sum_J / double(ec.N_ref_J0);
    // Split 0.025 upper family error: 0.0125 for ORLC W_hi, 0.0125 for baseline J^0_low.
    const double delta_ref = (ec.alpha_family * 0.25) / double(ec.bonferroni_M);
    const double rad = cfg.J_span() * std::sqrt(std::log(1.0 / delta_ref) / (2.0 * double(ec.N_ref_J0)));

    BaselineRef ref{mean, mean - rad, double(sum_br) / double(ec.N_ref_J0), ec.N_ref_J0, {}};
    ref.paired_base.resize(size_t(ec.N_eval_lo));
    for (long long i = 0; i < ec.N_eval_lo; ++i) {
        ref.paired_base[size_t(i)] = simulate_baseline(cfg, make_key(ec.stream_base + 20, seed, U64(i), 0));
    }
    return ref;
}

struct AttackerEvalStats {
    std::string attacker_name;
    double loss_mean = 0.0;
    double loss_se = 0.0;
    double loss_hoeffding_lo = 0.0;
    double J_mean = 0.0;
    double brake = 0.0;
    double stop = 0.0;
    double false_sw = 0.0;
    double cool_hit = 0.0;
    double accepted = 0.0;
    double unfinished = 0.0;
    double def_actions = 0.0;
    double def_S = 0.0;
    double def_L = 0.0;
    double fallback_rate = 0.0;
    double d2 = 0.0, d3 = 0.0;
    double p95_2 = 0.0, p95_3 = 0.0;
};

struct PolicyEvalSummary {
    double W_lo = 0.0;                 // Certified high-confidence lower bound on W_q(sigma_D)
    double W_hi = 0.0;                 // Certified high-confidence upper bound on W_q(sigma_D)
    double W_est = 0.0;                // Disjoint point estimate of worst-case loss
    double orlc_width_A = 1.0;         // Attacker ORLC root width (normalized)
    double orlc_vA_hi = 1.0;           // Attacker ORLC min upper bound (normalized)
    std::string worst_attacker;        // Name of strongest attacker achieving W_est

    // Operational metrics under worst-case adaptive attacker
    double brake = 0.0;
    double stop = 0.0;
    double false_sw = 0.0;
    double cool_hit = 0.0;
    double accepted = 0.0;
    double unfinished = 0.0;
    double def_actions = 0.0;
    double def_S = 0.0;
    double def_L = 0.0;
    double fallback_rate = 0.0;
    double d2 = 0.0, d3 = 0.0;
    double propagation = 0.0;
    double p95_2 = 0.0, p95_3 = 0.0;

    // Reference scenarios
    double idle_loss = 0.0;            // Overhead vs Idle attacker a=0
    double idle_false_sw = 0.0;
    double nominal_loss = 0.0;         // Loss vs Script 0 (Nominal Persistent Suppress L1)
    double decoy_loss = 0.0;           // Loss vs Script 2 (Adaptive Decoy->Probe->Cooldown)
    double slotlock_loss = 0.0;        // Loss vs Script 4 (Decoy->Immediate Suppress slot-lock)
    double delay_loss = 0.0;           // Loss vs Script 3 (Persistent Delay L1)
    double link2_loss = 0.0;           // Loss vs Script 5 (Link 2 attack)
    double script_mean_loss = 0.0;     // Mean loss across the 6 scripted attacks
};

// Evaluate a fixed Defender factory `make_def(FastRNG&)` against a fixed Attacker factory `make_att(FastRNG&)`.
template <class MakeDef, class MakeAtt>
AttackerEvalStats eval_pair_disjoint(const Config& cfg, int seed, const EvalConfig& ec,
                                     const BaselineRef& ref,
                                     const std::string& att_name, int att_stream_offset,
                                     MakeDef&& make_def, MakeAtt&& make_att,
                                     int num_candidates_for_bonf) {
    AttackerEvalStats st;
    st.attacker_name = att_name;
    const long long N = ec.N_eval_lo;
    std::vector<double> d2_vec;
    std::vector<double> d3_vec;
    d2_vec.reserve(size_t(N));
    d3_vec.reserve(size_t(N));

    double sum_dJ = 0.0, sum_dJ2 = 0.0, sum_J = 0.0;
    double sum_d2 = 0.0, sum_d3 = 0.0;
    long long s_br = 0, s_st = 0, s_fs = 0, s_ch = 0, s_ac = 0, s_un = 0;
    long long s_da = 0, s_dS = 0, s_dL = 0;
    long long s_fb = 0, s_dec = 0;

    for (long long i = 0; i < N; ++i) {
        // Common random field shared across methods & candidate attackers, paired with cached J^0(omega)
        const U64 fkey = make_key(ec.stream_base + 20, seed, U64(i), 0);
        const EpisodeResult& base = ref.paired_base[size_t(i)];

        FastRNG r_def(make_key(ec.stream_base + 21, seed, U64(i), att_stream_offset));
        FastRNG r_att(make_key(ec.stream_base + 22, seed, U64(i), att_stream_offset));
        int fb = 0, dec = 0;
        auto def_pol = make_def(r_def, &fb, &dec);
        auto att_pol = make_att(r_att);

        const EpisodeResult r = simulate(cfg, fkey, def_pol, att_pol);
        const double dJ = r.J - base.J;
        const double d2 = r.completion[1] - base.completion[1];
        const double d3 = (cfg.M >= 2) ? (r.completion[2] - base.completion[2]) : 0.0;

        sum_dJ += dJ;
        sum_dJ2 += dJ * dJ;
        sum_J += r.J;
        sum_d2 += d2;
        sum_d3 += d3;
        d2_vec.push_back(d2);
        d3_vec.push_back(d3);

        s_br += r.brake;
        s_st += r.stop;
        s_fs += r.false_sw;
        s_ch += r.cool_hit;
        s_ac += r.accepted;
        s_un += r.unfinished;
        s_da += r.def_actions;
        s_dS += r.def_S;
        s_dL += r.def_L;
        s_fb += fb;
        s_dec += dec;
    }

    const double invN = 1.0 / double(N);
    st.loss_mean = sum_dJ * invN;
    const double var = std::max(0.0, sum_dJ2 * invN - st.loss_mean * st.loss_mean);
    st.loss_se = std::sqrt(var * invN);

    // One-sided Hoeffding lower bound on paired difference Delta J in [-J_span, +J_span] (range 2*J_span)
    const double delta_lo = (ec.alpha_family * 0.5) / double(ec.bonferroni_M * num_candidates_for_bonf);
    const double h_rad = (2.0 * cfg.J_span()) * std::sqrt(std::log(1.0 / delta_lo) / (2.0 * double(N)));
    st.loss_hoeffding_lo = st.loss_mean - h_rad;

    st.J_mean = sum_J * invN;
    st.brake = double(s_br) * invN;
    st.stop = double(s_st) * invN;
    st.false_sw = double(s_fs) * invN;
    st.cool_hit = double(s_ch) * invN;
    st.accepted = double(s_ac) * invN;
    st.unfinished = double(s_un) * invN;
    st.def_actions = double(s_da) * invN;
    st.def_S = double(s_dS) * invN;
    st.def_L = double(s_dL) * invN;
    st.fallback_rate = (s_dec > 0) ? (double(s_fb) / double(s_dec)) : 0.0;
    st.d2 = sum_d2 * invN;
    st.d3 = sum_d3 * invN;

    const size_t k95 = size_t((95ULL * U64(N) + 99ULL) / 100ULL) - 1;
    std::nth_element(d2_vec.begin(), d2_vec.begin() + k95, d2_vec.end());
    std::nth_element(d3_vec.begin(), d3_vec.begin() + k95, d3_vec.end());
    st.p95_2 = d2_vec[k95];
    st.p95_3 = d3_vec[k95];
    return st;
}

// Full unified evaluation of ANY defender policy factory `make_def(FastRNG&, int* fb, int* dec)`.
// Optionally accepts extra learned attacker tables (e.g. from Cert-FSP/FSP-Q/OS-MCCFR) to strengthen W_lo.
template <class MakeDef>
PolicyEvalSummary evaluate_defender(const Config& cfg, int seed, const EvalConfig& ec,
                                    const BaselineRef& ref, MakeDef&& make_def,
                                    const std::vector<std::pair<std::string, const AttPolicyTable*>>& extra_att = {}) {
    PolicyEvalSummary out;

    // 1. Upper Bound W_hi: independent Attacker-side ORLC best-response search over all Pi_A^q
    const double delta_hi = (ec.alpha_family * 0.25) / double(ec.bonferroni_M);
    OrlcOptions eval_opt;
    eval_opt.use_tight_span = true;
    AttOrlc att_orlc(cfg, true, delta_hi, eval_opt);

    for (long long i = 0; i < ec.N_orlc_hi; ++i) {
        const U64 fkey = make_key(ec.stream_base + 10, seed, U64(i));
        FastRNG r_def(make_key(ec.stream_base + 11, seed, U64(i)));
        auto def_pol = make_def(r_def, nullptr, nullptr);
        att_orlc.sample_attacker(fkey, def_pol);
    }
    att_orlc.restore_best();
    out.orlc_vA_hi = att_orlc.min_hi;
    out.orlc_width_A = att_orlc.min_width;
    out.W_hi = cfg.J_lo() + cfg.J_span() * att_orlc.min_hi - ref.J0_low;

    // 2. Lower Bound W_lo: disjoint paired evaluation against ORLC-BR + 6 scripts + extra attackers
    const int n_cand = 1 + NUM_SCRIPT_ATTACKS + int(extra_att.size());
    std::vector<AttackerEvalStats> cand_stats;
    cand_stats.reserve(size_t(n_cand));

    // (a) Adaptive ORLC best-response attacker discovered above
    cand_stats.push_back(eval_pair_disjoint(
        cfg, seed, ec, ref, "ORLC_Adaptive", 0, make_def,
        [&](FastRNG&) { return AttOrlc::PureAttRunner{att_orlc}; }, n_cand));

    // (b) 6 scripted attacks
    const char* s_names[NUM_SCRIPT_ATTACKS] = {
        "Script0_Nominal", "Script1_Early", "Script2_DecoyCooldown",
        "Script3_Delay", "Script4_SlotLock", "Script5_Link2"
    };
    double script_sum = 0.0;
    for (int s = 0; s < NUM_SCRIPT_ATTACKS; ++s) {
        auto st = eval_pair_disjoint(
            cfg, seed, ec, ref, s_names[s], 1 + s, make_def,
            [&, s](FastRNG&) { return ScriptedAttacker{cfg, s, false}; }, n_cand);
        script_sum += st.loss_mean;
        if (s == 0) out.nominal_loss = st.loss_mean;
        if (s == 2) out.decoy_loss = st.loss_mean;
        if (s == 3) out.delay_loss = st.loss_mean;
        if (s == 4) out.slotlock_loss = st.loss_mean;
        if (s == 5) out.link2_loss = st.loss_mean;
        cand_stats.push_back(std::move(st));
    }
    out.script_mean_loss = script_sum / double(NUM_SCRIPT_ATTACKS);

    // (c) Extra trained attackers (if provided)
    for (size_t e = 0; e < extra_att.size(); ++e) {
        const AttPolicyTable* atbl = extra_att[e].second;
        cand_stats.push_back(eval_pair_disjoint(
            cfg, seed, ec, ref, extra_att[e].first, 10 + int(e), make_def,
            [&, atbl](FastRNG& r) { return AttTableRunner{cfg, *atbl, r}; }, n_cand));
    }

    // Pick strongest attacker
    const auto best_it = std::max_element(cand_stats.begin(), cand_stats.end(),
        [](const AttackerEvalStats& a, const AttackerEvalStats& b) {
            return a.loss_mean < b.loss_mean;
        });

    out.W_est = best_it->loss_mean;
    out.W_lo = best_it->loss_hoeffding_lo;
    out.worst_attacker = best_it->attacker_name;
    out.brake = best_it->brake;
    out.stop = best_it->stop;
    out.false_sw = best_it->false_sw;
    out.cool_hit = best_it->cool_hit;
    out.accepted = best_it->accepted;
    out.unfinished = best_it->unfinished;
    out.def_actions = best_it->def_actions;
    out.def_S = best_it->def_S;
    out.def_L = best_it->def_L;
    out.fallback_rate = best_it->fallback_rate;
    out.d2 = best_it->d2;
    out.d3 = best_it->d3;
    out.propagation = (std::abs(best_it->d2) > 1e-3) ? (best_it->d3 / best_it->d2) : 0.0;
    out.p95_2 = best_it->p95_2;
    out.p95_3 = best_it->p95_3;

    // 3. Idle Attacker overhead (a = 0 always)
    const auto idle_st = eval_pair_disjoint(
        cfg, seed, ec, ref, "Idle", 50, make_def,
        [](FastRNG&) { return [](int, const AttObs&) noexcept { return 0; }; }, 1);
    out.idle_loss = idle_st.loss_mean;
    out.idle_false_sw = idle_st.false_sw;

    return out;
}

// Convenience wrapper for evaluating a PolicyTrie defender table.
inline PolicyEvalSummary evaluate_def_table(const Config& cfg, int seed, const EvalConfig& ec,
                                            const BaselineRef& ref, const DefPolicyTable& tbl,
                                            const std::vector<std::pair<std::string, const AttPolicyTable*>>& extra_att = {}) {
    return evaluate_defender(cfg, seed, ec, ref,
        [&](FastRNG& r, int* fb, int* dec) {
            return [&, fb, dec, cur = U32(1), prev = 0](int, const DefObs& o) mutable -> int {
                const U64 sym = encode_def_symbol(cfg, o, prev);
                if (cur != 0) cur = tbl.find_child(cur, sym);
                if (o.mask == 1) { prev = 0; return 0; }
                if (dec) ++(*dec);
                prev = tbl.sample(cur, o.mask, r.uniform01(), fb);
                return prev;
            };
        }, extra_att);
}

} // namespace cbtc
