// Tier B Experiment Runner (High-Throughput OpenMP parallelized across jobs & seeds):
//   - E3: Main Comparison (9 methods in identical full-history two-player adaptive CBTC game)
//         B0_NoInspect, B1_Random, B2_AgeGreedy, B3_VoIRule, B4_NominalBR, B5_MixBR,
//         B6_FSP_Q (repaired), B7_OS_MCCFR, Cert_FSP (Paper Algorithm 1)
//   - E4: Mechanism Attribution (NoBeta, NoLock, NoCool, WideHeadway, CleanChannel, InfTokens)
//   - E5: Algorithm Ablations (A0_Jmax180, A1_GlobalORLC, A2_DefaultSup, A3_ReuseSL,
//         A4_LastRound, A5_NoCap, A6_FixedEta)
//   - E6: Scalability Frontier (T in {3, 4, 5, 6}, encoding bins L in {2, 3, 5})
//   - Policy Heatmap export for Cert-FSP & OS-MCCFR.

#include "sim.hpp"
#include "encoding.hpp"
#include "heuristics.hpp"
#include "orlc.hpp"
#include "fsp_cert.hpp"
#include "baselines_game.hpp"
#include "evaluator.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <sstream>
#include <string>
#include <vector>

using namespace cbtc;

struct RowOut {
    std::string exp;
    std::string scenario;
    std::string method;
    int seed = 0;
    long long train_episodes = 0;
    int rounds = 0;
    int selected_round = 0;
    double B_out = -1.0;
    double B_out_over_Jmax = -1.0;
    double train_hiA = -1.0;
    double train_hiD = -1.0;
    size_t table_rows = 0;
    int max_sup_D = 0;
    int max_sup_A = 0;
    PolicyEvalSummary ev;
};

static Config make_main_tierB_config(int T, int att_budget2) {
    Config c;
    c.T = T;
    c.M = 2;
    c.att_budget2 = att_budget2;
    // Attack window covers first T-1 periods [0, H - Delta); final period is settlement
    c.att_end_time = 60.0 - (60.0 / double(T));
    return c;
}

static void write_rows_csv(const std::string& path, const std::vector<RowOut>& rows) {
    std::ofstream f(path);
    f << std::setprecision(10);
    f << "exp,scenario,method,seed,train_episodes,rounds,selected_round,B_out,B_out_over_Jmax,"
      << "train_hiA,train_hiD,table_rows,max_sup_D,max_sup_A,"
      << "W_lo,W_est,W_hi,orlc_width_A,worst_attacker,"
      << "brake,stop,false_sw,cool_hit,accepted,unfinished,def_actions,def_S,def_L,fallback_rate,"
      << "d2,d3,propagation,p95_2,p95_3,"
      << "idle_loss,idle_false_sw,nominal_loss,decoy_loss,slotlock_loss,delay_loss,link2_loss,script_mean_loss\n";
    for (const auto& r : rows) {
        f << r.exp << ',' << r.scenario << ',' << r.method << ',' << r.seed << ','
          << r.train_episodes << ',' << r.rounds << ',' << r.selected_round << ','
          << r.B_out << ',' << r.B_out_over_Jmax << ','
          << r.train_hiA << ',' << r.train_hiD << ',' << r.table_rows << ','
          << r.max_sup_D << ',' << r.max_sup_A << ','
          << r.ev.W_lo << ',' << r.ev.W_est << ',' << r.ev.W_hi << ','
          << r.ev.orlc_width_A << ',' << r.ev.worst_attacker << ','
          << r.ev.brake << ',' << r.ev.stop << ',' << r.ev.false_sw << ','
          << r.ev.cool_hit << ',' << r.ev.accepted << ',' << r.ev.unfinished << ','
          << r.ev.def_actions << ',' << r.ev.def_S << ',' << r.ev.def_L << ','
          << r.ev.fallback_rate << ',' << r.ev.d2 << ',' << r.ev.d3 << ','
          << r.ev.propagation << ',' << r.ev.p95_2 << ',' << r.ev.p95_3 << ','
          << r.ev.idle_loss << ',' << r.ev.idle_false_sw << ','
          << r.ev.nominal_loss << ',' << r.ev.decoy_loss << ',' << r.ev.slotlock_loss << ','
          << r.ev.delay_loss << ',' << r.ev.link2_loss << ',' << r.ev.script_mean_loss << '\n';
    }
}

static void record_heatmap(const Config& cfg, const DefPolicyTable& def_tbl,
                           const AttPolicyTable& att_tbl, int seed, int N,
                           long long grid[MAX_T][3][4][3]) {
    for (int i = 0; i < N; ++i) {
        FastRNG rD(make_key(190, seed, U64(i)));
        FastRNG rA(make_key(191, seed, U64(i)));
        AttTableRunner runA{cfg, att_tbl, rA};
        U32 cur = 1;
        int prev = 0;
        simulate(cfg, make_key(192, seed, U64(i)),
            [&](int n, const DefObs& o) -> int {
                const U64 sym = encode_def_symbol(cfg, o, prev);
                if (cur != 0) cur = def_tbl.find_child(cur, sym);
                const int a = (o.mask == 1) ? 0 : def_tbl.sample(cur, o.mask, rD.uniform01());
                for (int j = 0; j < cfg.M; ++j) {
                    const int act_j = (a == 2 * j + 1) ? 1 : ((a == 2 * j + 2) ? 2 : 0);
                    grid[n][o.flag[j]][o.phase[j]][act_j]++;
                }
                prev = a;
                return a;
            }, runA);
    }
}

int main(int argc, char** argv) {
    int n_seeds = 10;
    int main_T = 4;
    int att_budget2 = 8; // B_0^A = 4.0 (allows 2xSuppress, Decoy+2xDelay=4.0, blocks 3-period truncation)
    long long train_budget = 8000000LL;
    int n0 = 25000;
    int B_sl = 3000;
    double eta0 = 0.22;
    long long eval_hi = 600000LL;
    long long eval_lo = 30000LL;
    long long ref_J0 = 150000LL;
    int threads = std::min(14, omp_get_max_threads());
    std::string out_dir = "results";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seeds" && i + 1 < argc) n_seeds = std::stoi(argv[++i]);
        else if (a == "--T" && i + 1 < argc) main_T = std::stoi(argv[++i]);
        else if (a == "--budget2" && i + 1 < argc) att_budget2 = std::stoi(argv[++i]);
        else if (a == "--budget" && i + 1 < argc) train_budget = std::stoll(argv[++i]);
        else if (a == "--n0" && i + 1 < argc) n0 = std::stoi(argv[++i]);
        else if (a == "--bsl" && i + 1 < argc) B_sl = std::stoi(argv[++i]);
        else if (a == "--eta0" && i + 1 < argc) eta0 = std::stod(argv[++i]);
        else if (a == "--eval-hi" && i + 1 < argc) eval_hi = std::stoll(argv[++i]);
        else if (a == "--eval-lo" && i + 1 < argc) eval_lo = std::stoll(argv[++i]);
        else if (a == "--ref" && i + 1 < argc) ref_J0 = std::stoll(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
    }

    auto t_start = std::chrono::steady_clock::now();
    const Config main_cfg = make_main_tierB_config(main_T, att_budget2);
    std::cout << "=== Tier B True Two-Player Adaptive CBTC Experiments ===\n"
              << "T=" << main_cfg.T << " (Delta=" << 60.0 / main_cfg.T << "s, att_end=" << main_cfg.att_end_time
              << "s, B0A=" << 0.5 * main_cfg.att_budget2 << ")"
              << " | seeds=" << n_seeds << " train_budget=" << train_budget
              << " n0=" << n0 << " B_sl=" << B_sl << " eta0=" << eta0
              << " eval_hi=" << eval_hi << " eval_lo=" << eval_lo
              << " threads=" << threads << std::endl;

    EvalConfig ec;
    ec.N_orlc_hi = eval_hi;
    ec.N_eval_lo = eval_lo;
    ec.N_ref_J0 = ref_J0;
    ec.bonferroni_M = n_seeds * 40;

    FspConfig fc;
    fc.budget = train_budget;
    fc.n0 = n0;
    fc.B_sl = B_sl;
    fc.eta0 = eta0;

    // -----------------------------------------------------------------------
    // Step 1: Precompute cached baseline refs for all E3/E5 seeds
    // -----------------------------------------------------------------------
    std::vector<BaselineRef> main_refs(n_seeds);
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int si = 0; si < n_seeds; ++si) {
        main_refs[si] = estimate_baseline_ref(main_cfg, 1000 + si, ec);
    }

    // -----------------------------------------------------------------------
    // Step 2: Parallelize E3 + E5 training across ALL (seed x learner) jobs!
    // Per seed: 5 E3 learners (CertFSP, B4, B5, B6, B7) + 6 E5 ablations = 11 jobs/seed
    // -----------------------------------------------------------------------
    std::vector<CertFspOutput> fsp_main(n_seeds);
    std::vector<DefPolicyTable> b4_main(n_seeds), b5_main(n_seeds);
    std::vector<TwoPlayerPolicies> b6_main(n_seeds, {DefPolicyTable(5), AttPolicyTable(9), 0, 0});
    std::vector<TwoPlayerPolicies> b7_main(n_seeds, {DefPolicyTable(5), AttPolicyTable(9), 0, 0});
    // 6 re-trained ablations per seed: A0, A1, A2, A3, A5, A6 (A4 reuses fsp_main[si].last_def)
    const std::vector<std::string> abl_names = {
        "A0_Jmax180", "A1_GlobalORLC", "A2_DefaultSup", "A3_ReuseSL", "A5_NoCap", "A6_FixedEta"
    };
    std::vector<std::vector<CertFspOutput>> abl_res(n_seeds, std::vector<CertFspOutput>(6));

    const int n_train_jobs = n_seeds * 11;
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (int job = 0; job < n_train_jobs; ++job) {
        const int si = job / 11;
        const int kind = job % 11;
        const int seed = 1000 + si;
        if (kind == 0) fsp_main[si] = train_cert_fsp(main_cfg, seed, fc);
        else if (kind == 1) b4_main[si] = train_fixed_attacker_br(main_cfg, seed, train_budget, false);
        else if (kind == 2) b5_main[si] = train_fixed_attacker_br(main_cfg, seed, train_budget, true);
        else if (kind == 3) b6_main[si] = train_fsp_q(main_cfg, seed, train_budget, n0, B_sl);
        else if (kind == 4) b7_main[si] = train_os_mccfr(main_cfg, seed, train_budget, 0.5);
        else {
            const int ai = kind - 5;
            FspConfig afc = fc;
            if (ai == 0) afc.orlc_opt.use_tight_span = false;
            else if (ai == 1) afc.orlc_opt.global_bonus = true;
            else if (ai == 2) afc.orlc_opt.use_default_support = true;
            else if (ai == 3) afc.reuse_response_sl = true;
            else if (ai == 4) afc.infinite_cap = true;
            else if (ai == 5) afc.fixed_eta = true;
            abl_res[si][ai] = train_cert_fsp(main_cfg, seed, afc);
        }
    }
    std::cout << "[E3+E5] Training finished (" << n_train_jobs << " jobs) at "
              << std::fixed << std::setprecision(1)
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count()
              << " s." << std::endl;

    // -----------------------------------------------------------------------
    // Step 3: Parallelize E3 + E5 adaptive evaluations across ALL (seed x 16 methods)!
    // -----------------------------------------------------------------------
    std::vector<RowOut> all_rows;
    const int n_eval_jobs = n_seeds * 16;
    std::vector<RowOut> eval_out(n_eval_jobs);

    #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (int job = 0; job < n_eval_jobs; ++job) {
        const int si = job / 16;
        const int mi = job % 16;
        const int seed = 1000 + si;
        const auto& ref = main_refs[si];

        std::vector<std::pair<std::string, const AttPolicyTable*>> att_pool = {
            {"Att_CertFSP", &fsp_main[si].deployed_att},
            {"Att_FSPQ",    &b6_main[si].att_tbl},
            {"Att_OSMCCFR", &b7_main[si].att_tbl}
        };

        RowOut r;
        r.seed = seed;
        if (mi < 9) {
            r.exp = "E3"; r.scenario = "main";
            if (mi == 0) {
                r.method = "B0_NoInspect";
                r.ev = evaluate_defender(main_cfg, seed, ec, ref, [](FastRNG&, int*, int*) { return PolicyNoInspect{}; }, att_pool);
            } else if (mi == 1) {
                r.method = "B1_Random";
                r.ev = evaluate_defender(main_cfg, seed, ec, ref, [](FastRNG& rg, int*, int*) { return PolicyRandomDef{rg}; }, att_pool);
            } else if (mi == 2) {
                r.method = "B2_AgeGreedy";
                r.ev = evaluate_defender(main_cfg, seed, ec, ref, [&](FastRNG&, int*, int*) { return PolicyAgeGreedy{main_cfg}; }, att_pool);
            } else if (mi == 3) {
                r.method = "B3_VoIRule";
                r.ev = evaluate_defender(main_cfg, seed, ec, ref, [&](FastRNG&, int*, int*) { return PolicyVoIRule{main_cfg}; }, att_pool);
            } else if (mi == 4) {
                r.method = "B4_NominalBR"; r.train_episodes = train_budget; r.rounds = 1;
                r.table_rows = b4_main[si].size();
                r.ev = evaluate_def_table(main_cfg, seed, ec, ref, b4_main[si], att_pool);
            } else if (mi == 5) {
                r.method = "B5_MixBR"; r.train_episodes = train_budget; r.rounds = 1;
                r.table_rows = b5_main[si].size();
                r.ev = evaluate_def_table(main_cfg, seed, ec, ref, b5_main[si], att_pool);
            } else if (mi == 6) {
                r.method = "B6_FSP_Q"; r.train_episodes = b6_main[si].used_episodes;
                r.rounds = b6_main[si].rounds; r.table_rows = b6_main[si].def_tbl.size();
                r.ev = evaluate_def_table(main_cfg, seed, ec, ref, b6_main[si].def_tbl, att_pool);
            } else if (mi == 7) {
                r.method = "B7_OS_MCCFR"; r.train_episodes = b7_main[si].used_episodes;
                r.table_rows = b7_main[si].def_tbl.size();
                r.ev = evaluate_def_table(main_cfg, seed, ec, ref, b7_main[si].def_tbl, att_pool);
            } else {
                const auto& f = fsp_main[si];
                r.method = "Cert_FSP"; r.train_episodes = f.used_episodes;
                r.rounds = f.rounds; r.selected_round = f.selected_round_D;
                r.B_out = f.B_out; r.B_out_over_Jmax = f.B_out_over_Jmax;
                r.train_hiA = f.hiA_min; r.train_hiD = f.hiD_min;
                r.table_rows = f.deployed_def.size();
                r.max_sup_D = f.max_support_D; r.max_sup_A = f.max_support_A;
                r.ev = evaluate_def_table(main_cfg, seed, ec, ref, f.deployed_def, att_pool);
            }
        } else if (mi == 15) {
            const auto& f = fsp_main[si];
            r.exp = "E5"; r.scenario = "ablation"; r.method = "A4_LastRound";
            r.train_episodes = f.used_episodes; r.rounds = f.rounds; r.selected_round = f.rounds;
            r.B_out = f.B_out; r.B_out_over_Jmax = f.B_out_over_Jmax;
            r.train_hiA = f.hiA_min; r.train_hiD = f.hiD_min;
            r.table_rows = f.last_def.size();
            r.max_sup_D = f.max_support_D; r.max_sup_A = f.max_support_A;
            r.ev = evaluate_def_table(main_cfg, seed, ec, ref, f.last_def, att_pool);
        } else {
            const int ai = mi - 9;
            const auto& f = abl_res[si][ai];
            r.exp = "E5"; r.scenario = "ablation"; r.method = abl_names[ai];
            r.train_episodes = f.used_episodes; r.rounds = f.rounds; r.selected_round = f.selected_round_D;
            r.B_out = f.B_out; r.B_out_over_Jmax = f.B_out_over_Jmax;
            r.train_hiA = f.hiA_min; r.train_hiD = f.hiD_min;
            r.table_rows = f.deployed_def.size();
            r.max_sup_D = f.max_support_D; r.max_sup_A = f.max_support_A;
            r.ev = evaluate_def_table(main_cfg, seed, ec, ref, f.deployed_def, att_pool);
        }
        eval_out[job] = std::move(r);
    }
    for (auto& r : eval_out) all_rows.push_back(std::move(r));
    std::cout << "[E3+E5] Evaluation finished (" << n_eval_jobs << " jobs) at "
              << std::fixed << std::setprecision(1)
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count()
              << " s." << std::endl;

    // -----------------------------------------------------------------------
    // Step 4: E4 Mechanism Attribution (6 one-at-a-time interventions x e4_seeds)
    // -----------------------------------------------------------------------
    struct CaseCfg { std::string name; Config cfg; };
    std::vector<CaseCfg> mechs;
    { auto c = main_cfg; c.beta_feedback = false; mechs.push_back({"NoBeta", c}); }
    { auto c = main_cfg; c.lock_suppress = 1;     mechs.push_back({"NoLock", c}); }
    { auto c = main_cfg; c.cool = 0.0;            mechs.push_back({"NoCool", c}); }
    { auto c = main_cfg; c.headway = 400.0;       mechs.push_back({"WideHeadway", c}); }
    { auto c = main_cfg; c.outage = 0.0;          mechs.push_back({"CleanChannel", c}); }
    { auto c = main_cfg; c.infinite_tokens = true; mechs.push_back({"InfTokens", c}); }

    const int e4_seeds = std::min(n_seeds, 6);
    std::vector<RowOut> e4_rows(mechs.size() * e4_seeds * 3);
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 1) collapse(2)
    for (int mi = 0; mi < int(mechs.size()); ++mi) {
        for (int si = 0; si < e4_seeds; ++si) {
            const int seed = 1000 + si;
            const auto& mc = mechs[mi];
            const BaselineRef ref = estimate_baseline_ref(mc.cfg, seed, ec);

            FspConfig efc = fc;
            efc.budget = train_budget / 2;
            const auto fsp_r = train_cert_fsp(mc.cfg, seed, efc);
            const auto b4_t  = train_fixed_attacker_br(mc.cfg, seed, efc.budget, false);
            std::vector<std::pair<std::string, const AttPolicyTable*>> pool = {
                {"Att_CertFSP", &fsp_r.deployed_att}
            };

            const int base_idx = (mi * e4_seeds + si) * 3;
            RowOut r0, r1, r2;
            r0.exp = "E4"; r0.scenario = mc.name; r0.method = "B3_VoIRule"; r0.seed = seed;
            r0.ev = evaluate_defender(mc.cfg, seed, ec, ref, [&](FastRNG&, int*, int*) { return PolicyVoIRule{mc.cfg}; }, pool);

            r1.exp = "E4"; r1.scenario = mc.name; r1.method = "B4_NominalBR"; r1.seed = seed;
            r1.train_episodes = efc.budget; r1.table_rows = b4_t.size();
            r1.ev = evaluate_def_table(mc.cfg, seed, ec, ref, b4_t, pool);

            r2.exp = "E4"; r2.scenario = mc.name; r2.method = "Cert_FSP"; r2.seed = seed;
            r2.train_episodes = fsp_r.used_episodes; r2.rounds = fsp_r.rounds;
            r2.selected_round = fsp_r.selected_round_D; r2.B_out = fsp_r.B_out;
            r2.B_out_over_Jmax = fsp_r.B_out_over_Jmax; r2.table_rows = fsp_r.deployed_def.size();
            r2.max_sup_D = fsp_r.max_support_D; r2.max_sup_A = fsp_r.max_support_A;
            r2.ev = evaluate_def_table(mc.cfg, seed, ec, ref, fsp_r.deployed_def, pool);

            e4_rows[base_idx + 0] = std::move(r0);
            e4_rows[base_idx + 1] = std::move(r1);
            e4_rows[base_idx + 2] = std::move(r2);
        }
    }
    for (auto& r : e4_rows) all_rows.push_back(std::move(r));
    std::cout << "[E4] Mechanism attribution finished at "
              << std::fixed << std::setprecision(1)
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count()
              << " s." << std::endl;

    // -----------------------------------------------------------------------
    // Step 5: E6 Scalability Frontier (T in {3, 4, 5, 6}, L in {2, 5} at T=4)
    // -----------------------------------------------------------------------
    std::vector<CaseCfg> scales;
    { Config c = make_main_tierB_config(3, att_budget2); c.att_end_time = 60.0; scales.push_back({"T3_L3", c}); }
    { Config c = make_main_tierB_config(4, att_budget2); c.def_bins = 2; scales.push_back({"T4_L2_Coarse", c}); }
    { Config c = make_main_tierB_config(4, att_budget2); c.def_bins = 5; scales.push_back({"T4_L5_Fine", c}); }
    { Config c = make_main_tierB_config(5, att_budget2); scales.push_back({"T5_L3", c}); }
    { Config c = make_main_tierB_config(6, att_budget2); scales.push_back({"T6_L3", c}); }

    const int e6_seeds = std::min(n_seeds, 4);
    std::vector<RowOut> e6_rows(scales.size() * e6_seeds);
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 1) collapse(2)
    for (int sci = 0; sci < int(scales.size()); ++sci) {
        for (int si = 0; si < e6_seeds; ++si) {
            const int seed = 1000 + si;
            const auto& sc = scales[sci];
            const BaselineRef ref = estimate_baseline_ref(sc.cfg, seed, ec);
            FspConfig sfc = fc;
            sfc.budget = train_budget / 2;
            const auto fsp_r = train_cert_fsp(sc.cfg, seed, sfc);
            RowOut r;
            r.exp = "E6"; r.scenario = sc.name; r.method = "Cert_FSP"; r.seed = seed;
            r.train_episodes = fsp_r.used_episodes; r.rounds = fsp_r.rounds;
            r.selected_round = fsp_r.selected_round_D; r.B_out = fsp_r.B_out;
            r.B_out_over_Jmax = fsp_r.B_out_over_Jmax; r.train_hiA = fsp_r.hiA_min;
            r.train_hiD = fsp_r.hiD_min;
            r.table_rows = fsp_r.curve.empty() ? fsp_r.deployed_def.size() : fsp_r.curve.back().histD;
            r.max_sup_D = fsp_r.max_support_D; r.max_sup_A = fsp_r.max_support_A;
            r.ev = evaluate_def_table(sc.cfg, seed, ec, ref, fsp_r.deployed_def, {{"Att_CertFSP", &fsp_r.deployed_att}});
            e6_rows[sci * e6_seeds + si] = std::move(r);
        }
    }
    for (auto& r : e6_rows) all_rows.push_back(std::move(r));

    // Heatmap aggregation across all E3 seeds
    long long heat_fsp[MAX_T][3][4][3]{};
    long long heat_cfr[MAX_T][3][4][3]{};
    for (int si = 0; si < n_seeds; ++si) {
        record_heatmap(main_cfg, fsp_main[si].deployed_def, fsp_main[si].deployed_att, 1000 + si, 20000, heat_fsp);
        record_heatmap(main_cfg, b7_main[si].def_tbl, b7_main[si].att_tbl, 1000 + si, 20000, heat_cfr);
    }

    // Write all CSVs
    write_rows_csv(out_dir + "/tierB_results.csv", all_rows);
    {
        std::ofstream cf(out_dir + "/tierB_fsp_curves.csv");
        cf << std::setprecision(10);
        cf << "seed,round,episodes,nD,nA,widthD,widthA,hiD_min,hiA_min,B_out,B_out_over_Jmax,histD,histA,selected_round\n";
        for (int si = 0; si < n_seeds; ++si) {
            for (const auto& cr : fsp_main[si].curve) {
                cf << (1000 + si) << ',' << cr.round << ',' << cr.episodes << ','
                   << cr.nD << ',' << cr.nA << ',' << cr.widthD << ',' << cr.widthA << ','
                   << cr.hiD_min << ',' << cr.hiA_min << ',' << cr.B_out << ','
                   << cr.B_out / main_cfg.J_max() << ',' << cr.histD << ',' << cr.histA << ','
                   << cr.selected_round << '\n';
            }
        }
    }
    {
        std::ofstream hf(out_dir + "/tierB_heatmap.csv");
        hf << "method,step,flag,phase,idle,S,L\n";
        auto dump_h = [&](const char* name, long long g[MAX_T][3][4][3]) {
            for (int n = 0; n < main_cfg.T; ++n)
                for (int fl = 0; fl < 3; ++fl)
                    for (int ph = 0; ph < 4; ++ph) {
                        auto* v = g[n][fl][ph];
                        if (v[0] + v[1] + v[2] > 0)
                            hf << name << ',' << n << ',' << fl << ',' << ph << ','
                               << v[0] << ',' << v[1] << ',' << v[2] << '\n';
                    }
        };
        dump_h("Cert_FSP", heat_fsp);
        dump_h("B7_OS_MCCFR", heat_cfr);
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::cout << "Tier B ALL (E3+E4+E5+E6) completed in " << std::fixed << std::setprecision(2) << elapsed << " s." << std::endl;
    return 0;
}
