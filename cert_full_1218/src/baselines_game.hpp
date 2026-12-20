#pragma once
// Same-Space Full-History Learning Baselines in the True Two-Player CBTC Game:
//   - B4 (Nominal-BR): Tabular best response to single nominal persistent suppression attack
//   - B5 (Mix-BR):     Tabular best response to uniform mixture of 6 scripted attacks
//   - B6 (FSP-Q):      Repaired Uncertified Tabular FSP (Q-learning BR + clean greedy SL average)
//   - B7 (OS-MCCFR):   Outcome-Sampling Monte Carlo CFR with exact zero-bias lazy reach averaging

#include "sim.hpp"
#include "encoding.hpp"
#include "heuristics.hpp"
#include "orlc.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace cbtc {

// ---------------------------------------------------------------------------
// B4 (Nominal-BR) and B5 (Mix-BR): Single-side tabular ORLC best response
// against a fixed scripted attack distribution in the EXACT same history space.
// ---------------------------------------------------------------------------
inline DefPolicyTable train_fixed_attacker_br(const Config& cfg, int seed, long long budget, bool mix_six) {
    OrlcOptions opt;
    opt.use_tight_span = true;
    DefOrlc search(cfg, false, 0.05, opt);
    FastRNG rng(make_key(mix_six ? 45 : 44, seed, 0));

    for (long long i = 0; i < budget; ++i) {
        const int sid = mix_six ? rng.choice(NUM_SCRIPT_ATTACKS) : 0;
        ScriptedAttacker att{cfg, sid, false};
        search.sample_defender(make_key(mix_six ? 43 : 42, seed, U64(i)), att);
    }
    search.restore_best();
    DefPolicyTable tbl(cfg.num_def_actions());
    search.export_pure_table(tbl);
    return tbl;
}

// ---------------------------------------------------------------------------
// B6 (FSP-Q): Repaired Uncertified Tabular FSP (Heinrich et al. 2015).
// Fixes both bugs found in the legacy Tier A b7.cpp:
//   1. Uses polynomial learning rate alpha = (n)^(-0.6) with neutral init Q=0.5
//      (no fake 1.0 optimistic target injection into 1/N parent averages).
//   2. Only rolls out the GREEDY learned best response into the SL average table
//      (eliminating epsilon-exploration noise pollution of the reservoir/average).
// ---------------------------------------------------------------------------
template <int MAX_ACT>
class TabularQLearner {
public:
    struct Node {
        std::array<double, MAX_ACT> q{};
        std::array<int, MAX_ACT> visits{};
        int mask = 1;
        int n_actions = MAX_ACT;

        void init(int m, int na) noexcept {
            mask = m;
            n_actions = na;
            q.fill(0.5);
            visits.fill(0);
        }

        int greedy_action() const noexcept {
            int best = 0;
            double best_q = -1e9;
            for (int a = 0; a < n_actions; ++a) {
                if (!(mask & (1 << a))) continue;
                if (q[a] > best_q) {
                    best_q = q[a];
                    best = a;
                }
            }
            return best;
        }

        int eps_greedy_action(double eps, FastRNG& rng) const noexcept {
            // Try any unvisited feasible action first for clean coverage
            for (int a = 0; a < n_actions; ++a) {
                if ((mask & (1 << a)) && visits[a] == 0) return a;
            }
            if (rng.uniform01() < eps) return uniform_from_mask(mask, rng.uniform01());
            return greedy_action();
        }

        double max_q() const noexcept {
            double best_q = -1e9;
            for (int a = 0; a < n_actions; ++a) {
                if ((mask & (1 << a)) && q[a] > best_q) best_q = q[a];
            }
            return (best_q > -1e8) ? best_q : 0.5;
        }
    };

    struct HashEdge {
        U64 sym = 0;
        int parent = 0;
        int child = 0;
    };

    int n_actions = MAX_ACT;
    std::vector<Node> nodes;
    std::vector<HashEdge> htable;

    explicit TabularQLearner(int na) : n_actions(na) {
        nodes.resize(1);
        nodes[0].init(1, 1);
        htable.assign(1024, HashEdge{});
    }

    int get_or_create(int parent, U64 sym, int mask) {
        if (2 * nodes.size() >= htable.size()) rehash(htable.size() * 2);
        const size_t hmask = htable.size() - 1;
        size_t pos = hash_pos(parent, sym) & hmask;
        while (htable[pos].child != 0) {
            if (htable[pos].parent == parent && htable[pos].sym == sym) return htable[pos].child;
            pos = (pos + 1) & hmask;
        }
        const int id = int(nodes.size());
        htable[pos] = {sym, parent, id};
        nodes.emplace_back();
        nodes.back().init(mask, n_actions);
        return id;
    }

    int find_child(int parent, U64 sym) const noexcept {
        if (parent < 0) return -1;
        const size_t hmask = htable.size() - 1;
        size_t pos = hash_pos(parent, sym) & hmask;
        while (htable[pos].child != 0) {
            if (htable[pos].parent == parent && htable[pos].sym == sym) return htable[pos].child;
            pos = (pos + 1) & hmask;
        }
        return -1;
    }

    void backup(const int* row, const int* act, int T, double term_reward) noexcept {
        double target = term_reward;
        for (int n = T - 1; n >= 0; --n) {
            Node& nd = nodes[row[n]];
            const int a = act[n];
            const int v = ++nd.visits[a];
            const double alpha = std::pow(double(v), -0.6);
            nd.q[a] += alpha * (target - nd.q[a]);
            target = nd.max_q();
        }
    }

    int greedy_lookup(int& cur, U64 sym) const noexcept {
        if (cur >= 0) cur = find_child(cur, sym);
        return (cur >= 0) ? nodes[cur].greedy_action() : 0;
    }

private:
    static inline size_t hash_pos(int parent, U64 sym) noexcept {
        U64 x = sym + 0x9e3779b97f4a7c15ULL * U64(parent + 1);
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return size_t(x ^ (x >> 32));
    }

    void rehash(size_t new_cap) {
        std::vector<HashEdge> next(new_cap);
        const size_t hmask = new_cap - 1;
        for (const auto& e : htable) {
            if (e.child == 0) continue;
            size_t pos = hash_pos(e.parent, e.sym) & hmask;
            while (next[pos].child != 0) pos = (pos + 1) & hmask;
            next[pos] = e;
        }
        htable.swap(next);
    }
};

struct TwoPlayerPolicies {
    DefPolicyTable def_tbl;
    AttPolicyTable att_tbl;
    long long used_episodes = 0;
    int rounds = 0;
};

inline TwoPlayerPolicies train_fsp_q(const Config& cfg, int seed, long long budget,
                                     int n0 = 25000, int B_sl = 8000) {
    TwoPlayerPolicies out{DefPolicyTable(cfg.num_def_actions()), AttPolicyTable(cfg.num_att_actions()), 0, 0};
    DefPolicyTable avg_D(cfg.num_def_actions()), sl_D(cfg.num_def_actions());
    AttPolicyTable avg_A(cfg.num_att_actions()), sl_A(cfg.num_att_actions());

    long long ep = 0;
    // Initial uniform SL batch (matches Algorithm 1 initialization)
    if (budget < 2LL * B_sl) return out;
    run_supervised_batch(cfg, sl_D, sl_A, nullptr, nullptr, seed + 10000, ep, B_sl);

    for (int r = 1; ep < budget; ++r) {
        const long long cap = static_cast<long long>(n0) * r;
        const double eps = std::max(0.05, 0.35 / std::sqrt(double(r)));
        TabularQLearner<MAX_DEF_A> qD(cfg.num_def_actions());
        TabularQLearner<MAX_ATT_A> qA(cfg.num_att_actions());

        long long nD = 0, nA = 0;
        while ((nD < cap || nA < cap) && ep < budget) {
            if (nD < cap) {
                const long long id = ep++;
                FastRNG r_def(make_key(50, seed, U64(id)));
                FastRNG r_att(make_key(51, seed, U64(id)));
                AttTableRunner opp_A{cfg, avg_A, r_att};
                int row[MAX_T]{}, act[MAX_T]{}, prev = 0, parent = 0;
                const EpisodeResult res = simulate(cfg, make_key(52, seed, U64(id)),
                    [&](int n, const DefObs& o) -> int {
                        const U64 sym = encode_def_symbol(cfg, o, prev);
                        const int s = qD.get_or_create(parent, sym, o.mask);
                        const int a = qD.nodes[s].eps_greedy_action(eps, r_def);
                        row[n] = s; act[n] = a; parent = s; prev = a;
                        return a;
                    }, opp_A);
                const double rew = std::min(1.0, std::max(0.0, (cfg.J_hi() - res.J) / cfg.J_span()));
                qD.backup(row, act, cfg.T, rew);
                nD++;
            }
            if (nA < cap && ep < budget) {
                const long long id = ep++;
                FastRNG r_def(make_key(53, seed, U64(id)));
                FastRNG r_att(make_key(54, seed, U64(id)));
                DefTableRunner opp_D{cfg, avg_D, r_def};
                int row[MAX_T]{}, act[MAX_T]{}, prev = 0, parent = 0;
                const EpisodeResult res = simulate(cfg, make_key(55, seed, U64(id)),
                    opp_D,
                    [&](int n, const AttObs& o) -> int {
                        const U64 sym = encode_att_symbol(cfg, o, prev);
                        const int s = qA.get_or_create(parent, sym, o.mask);
                        const int a = qA.nodes[s].eps_greedy_action(eps, r_att);
                        row[n] = s; act[n] = a; parent = s; prev = a;
                        return a;
                    });
                const double rew = std::min(1.0, std::max(0.0, (res.J - cfg.J_lo()) / cfg.J_span()));
                qA.backup(row, act, cfg.T, rew);
                nA++;
            }
        }
        out.rounds = r;
        if (budget - ep < 2LL * B_sl) break;

        // Clean greedy best-response SL rollouts against reference opponents xi_{-k}
        for (int i = 0; i < B_sl; ++i) {
            const long long id = ep++;
            FastRNG r_att(make_key(56, seed, U64(id)));
            PolicyRandomAtt ref_att{r_att};
            U32 sl_node = 1;
            int q_cur = 0, prev = 0;
            simulate(cfg, make_key(57, seed, U64(id)),
                [&](int, const DefObs& o) -> int {
                    const U64 sym = encode_def_symbol(cfg, o, prev);
                    const int a = qD.greedy_lookup(q_cur, sym);
                    sl_node = sl_D.get_or_create(sl_node, sym);
                    sl_D.add_weight(sl_node, a, 1.0);
                    prev = a;
                    return a;
                }, ref_att);
        }
        for (int i = 0; i < B_sl; ++i) {
            const long long id = ep++;
            FastRNG r_def(make_key(58, seed, U64(id)));
            PolicyRandomDef ref_def{r_def};
            U32 sl_node = 1;
            int q_cur = 0, prev = 0;
            simulate(cfg, make_key(59, seed, U64(id)),
                ref_def,
                [&](int, const AttObs& o) -> int {
                    const U64 sym = encode_att_symbol(cfg, o, prev);
                    const int a = qA.greedy_lookup(q_cur, sym);
                    sl_node = sl_A.get_or_create(sl_node, sym);
                    sl_A.add_weight(sl_node, a, 1.0);
                    prev = a;
                    return a;
                });
        }
        avg_D = sl_D;
        avg_A = sl_A;
    }

    out.def_tbl = avg_D;
    out.att_tbl = avg_A;
    out.used_episodes = ep;
    return out;
}

// ---------------------------------------------------------------------------
// B7 (OS-MCCFR): Full-History Outcome-Sampling Monte Carlo CFR (Lanctot 2009)
// with CFR+ regret updates and EXACT lazy own-reach strategy averaging.
// ---------------------------------------------------------------------------
template <int MAX_ACT>
class CfrTree {
public:
    struct Node {
        std::array<double, MAX_ACT> regret{};
        std::array<double, MAX_ACT> sigma{};
        std::array<double, MAX_ACT> avg_sum{};
        double last_reach = 0.0;
        int parent = 0;
        int parent_act = 0;
        U64 sym = 0;
        int mask = 1;
        int n_actions = MAX_ACT;

        void init(int p, int pa, U64 s, int m, int na) noexcept {
            parent = p;
            parent_act = pa;
            sym = s;
            mask = m;
            n_actions = na;
            regret.fill(0.0);
            avg_sum.fill(0.0);
            last_reach = 0.0;
            set_uniform();
        }

        void set_uniform() noexcept {
            sigma.fill(0.0);
            const double inv = 1.0 / double(__builtin_popcount(unsigned(mask)));
            for (int a = 0; a < n_actions; ++a) {
                if (mask & (1 << a)) sigma[a] = inv;
            }
        }

        void update_sigma() noexcept {
            double total = 0.0;
            for (int a = 0; a < n_actions; ++a) {
                if (mask & (1 << a)) {
                    const double pos = (regret[a] > 0.0) ? regret[a] : 0.0;
                    sigma[a] = pos;
                    total += pos;
                } else {
                    sigma[a] = 0.0;
                }
            }
            if (total > 0.0) {
                const double inv = 1.0 / total;
                for (int a = 0; a < n_actions; ++a) sigma[a] *= inv;
            } else {
                set_uniform();
            }
        }

        void touch(double cum_reach) noexcept {
            const double diff = cum_reach - last_reach;
            if (diff > 0.0) {
                for (int a = 0; a < n_actions; ++a) {
                    if (mask & (1 << a)) avg_sum[a] += diff * sigma[a];
                }
                last_reach = cum_reach;
            }
        }

        int sample_action(double eps, bool explore, FastRNG& rng, double& sample_prob) const noexcept {
            const int k = __builtin_popcount(unsigned(mask));
            double u = rng.uniform01();
            int last_valid = 0;
            for (int a = 0; a < n_actions; ++a) {
                if (!(mask & (1 << a))) continue;
                last_valid = a;
                const double p = explore ? ((1.0 - eps) * sigma[a] + eps / double(k)) : sigma[a];
                u -= p;
                if (u < 0.0) {
                    sample_prob = p;
                    return a;
                }
            }
            sample_prob = explore ? ((1.0 - eps) * sigma[last_valid] + eps / double(k)) : sigma[last_valid];
            return last_valid;
        }
    };

    struct HashEdge {
        U64 sym = 0;
        int parent = 0;
        int child = 0;
    };

    int n_actions = MAX_ACT;
    std::vector<Node> nodes;
    std::vector<HashEdge> htable;

    explicit CfrTree(int na) : n_actions(na) {
        nodes.resize(1); // Node 0 = virtual root
        nodes[0].init(0, 0, 0, 1, 1);
        htable.assign(2048, HashEdge{});
    }

    int get_or_create(int parent, int parent_act, U64 sym, int mask) {
        if (2 * nodes.size() >= htable.size()) rehash(htable.size() * 2);
        const size_t hmask = htable.size() - 1;
        size_t pos = hash_pos(parent, sym) & hmask;
        while (htable[pos].child != 0) {
            if (htable[pos].parent == parent && htable[pos].sym == sym) return htable[pos].child;
            pos = (pos + 1) & hmask;
        }
        const int id = int(nodes.size());
        htable[pos] = {sym, parent, id};
        nodes.emplace_back();
        nodes.back().init(parent, parent_act, sym, mask, n_actions);
        return id;
    }

    // Export exact reach-weighted average strategy into a PolicyTrie.
    void export_average(double total_iters, PolicyTrie<MAX_ACT>& dst) {
        dst.clear();
        // Flush lazy reach top-down (nodes are appended in topological parent-before-child order!)
        nodes[0].avg_sum[0] = total_iters;
        std::vector<U32> map_id(nodes.size(), 0);
        map_id[0] = 1;
        for (size_t i = 1; i < nodes.size(); ++i) {
            Node& nd = nodes[i];
            const double cum_reach = (nd.parent == 0)
                ? total_iters
                : nodes[nd.parent].avg_sum[nd.parent_act];
            nd.touch(cum_reach);
            const U32 tid = dst.get_or_create(map_id[nd.parent], nd.sym);
            map_id[i] = tid;
            for (int a = 0; a < n_actions; ++a) {
                if ((nd.mask & (1 << a)) && nd.avg_sum[a] > 0.0) {
                    dst.add_weight(tid, a, nd.avg_sum[a]);
                }
            }
        }
    }

private:
    static inline size_t hash_pos(int parent, U64 sym) noexcept {
        U64 x = sym + 0x9e3779b97f4a7c15ULL * U64(parent + 1);
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return size_t(x ^ (x >> 32));
    }

    void rehash(size_t new_cap) {
        std::vector<HashEdge> next(new_cap);
        const size_t hmask = new_cap - 1;
        for (const auto& e : htable) {
            if (e.child == 0) continue;
            size_t pos = hash_pos(e.parent, e.sym) & hmask;
            while (next[pos].child != 0) pos = (pos + 1) & hmask;
            next[pos] = e;
        }
        htable.swap(next);
    }
};

inline TwoPlayerPolicies train_os_mccfr(const Config& cfg, int seed, long long budget, double eps = 0.5) {
    CfrTree<MAX_DEF_A> cfrD(cfg.num_def_actions());
    CfrTree<MAX_ATT_A> cfrA(cfg.num_att_actions());

    FastRNG r_def(make_key(60, seed, 0));
    FastRNG r_att(make_key(61, seed, 0));

    long long iter_D = 0, iter_A = 0;
    for (long long t = 0; t < budget; ++t) {
        const bool update_att = ((t & 1LL) != 0);
        int rowD[MAX_T]{}, actD[MAX_T]{};
        int rowA[MAX_T]{}, actA[MAX_T]{};
        double qD_step[MAX_T]{}, qA_step[MAX_T]{};
        int prevD = 0, parD = 0;
        int prevA = 0, parA = 0;

        const EpisodeResult res = simulate(cfg, make_key(62, seed, U64(t)),
            [&](int n, const DefObs& o) -> int {
                const U64 sym = encode_def_symbol(cfg, o, prevD);
                const int id = cfrD.get_or_create(parD, prevD, sym, o.mask);
                rowD[n] = id;
                double qp = 1.0;
                const int a = cfrD.nodes[id].sample_action(eps, !update_att, r_def, qp);
                actD[n] = a; qD_step[n] = qp;
                parD = id; prevD = a;
                return a;
            },
            [&](int n, const AttObs& o) -> int {
                const U64 sym = encode_att_symbol(cfg, o, prevA);
                const int id = cfrA.get_or_create(parA, prevA, sym, o.mask);
                rowA[n] = id;
                double qp = 1.0;
                const int a = cfrA.nodes[id].sample_action(eps, update_att, r_att, qp);
                actA[n] = a; qA_step[n] = qp;
                parA = id; prevA = a;
                return a;
            });

        // Centered terminal utility in [-0.5, +0.5] reduces importance-sampling variance
        const double x_norm = std::min(1.0, std::max(0.0, (res.J - cfg.J_lo()) / cfg.J_span()));

        if (!update_att) {
            iter_D++;
            const double u = (1.0 - x_norm) - 0.5;
            // Top-down exact lazy reach touch BEFORE updating regrets
            for (int n = 0; n < cfg.T; ++n) {
                auto& nd = cfrD.nodes[rowD[n]];
                const double cum = (n == 0) ? double(iter_D) : cfrD.nodes[rowD[n - 1]].avg_sum[actD[n - 1]];
                nd.touch(cum);
            }
            double q_prod = 1.0;
            for (int n = 0; n < cfg.T; ++n) q_prod *= qD_step[n];
            double tail_sigma = 1.0;
            for (int n = cfg.T - 1; n >= 0; --n) {
                auto& nd = cfrD.nodes[rowD[n]];
                const int a = actD[n];
                const double sig_a = nd.sigma[a];
                if (__builtin_popcount(unsigned(nd.mask)) > 1) {
                    const double W = (u * tail_sigma) / q_prod;
                    const double base = sig_a * W;
                    for (int k = 0; k < nd.n_actions; ++k) {
                        if (!(nd.mask & (1 << k))) continue;
                        nd.regret[k] += ((k == a) ? W : 0.0) - base;
                    }
                    nd.update_sigma();
                }
                tail_sigma *= sig_a;
            }
        } else {
            iter_A++;
            const double u = x_norm - 0.5;
            for (int n = 0; n < cfg.T; ++n) {
                auto& nd = cfrA.nodes[rowA[n]];
                const double cum = (n == 0) ? double(iter_A) : cfrA.nodes[rowA[n - 1]].avg_sum[actA[n - 1]];
                nd.touch(cum);
            }
            double q_prod = 1.0;
            for (int n = 0; n < cfg.T; ++n) q_prod *= qA_step[n];
            double tail_sigma = 1.0;
            for (int n = cfg.T - 1; n >= 0; --n) {
                auto& nd = cfrA.nodes[rowA[n]];
                const int a = actA[n];
                const double sig_a = nd.sigma[a];
                if (__builtin_popcount(unsigned(nd.mask)) > 1) {
                    const double W = (u * tail_sigma) / q_prod;
                    const double base = sig_a * W;
                    for (int k = 0; k < nd.n_actions; ++k) {
                        if (!(nd.mask & (1 << k))) continue;
                        nd.regret[k] += ((k == a) ? W : 0.0) - base;
                    }
                    nd.update_sigma();
                }
                tail_sigma *= sig_a;
            }
        }
    }

    TwoPlayerPolicies out{DefPolicyTable(cfg.num_def_actions()), AttPolicyTable(cfg.num_att_actions()), budget, 0};
    cfrD.export_average(double(iter_D), out.def_tbl);
    cfrA.export_average(double(iter_A), out.att_tbl);
    return out;
}

} // namespace cbtc
