#pragma once
// Local-Radius Optimistic RL with Policy Certificates (ORLC) over sparse history trees
// for BOTH Defender (maximizing normalized 1 - J) and Attacker (maximizing normalized J).
//
// Strictly follows Sections IV-B and V-A (Lemma 1) of CBTC_FSP_CN.md:
//   - Virtual root node 0 executes dummy action 0 into the initial history (T+1 steps).
//   - Edge IDs z = 1, 2, ... are assigned on first execution BEFORE observing the outcome.
//   - Confidence radius: eps(z, N, d) = min(1, sqrt((d*ln2 + ln(pi^4 * z^2 * N^2 / (36 * delta))) / (2N))).
//   - Runtime assertion verifies observed child support never exceeds d_sw.
//   - Tracks minimal-width candidate pi_{k,r,p^dagger} via O(1)-amortized undo log.

#include "sim.hpp"
#include "encoding.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cbtc {

struct OrlcOptions {
    bool use_tight_span = true;       // Normalize by [J_lo, J_hi] (span 21M) vs [0, J_max] (A0_Jmax)
    bool global_bonus = false;        // A1 ablation: global ORLC bonus (saturates eps=1)
    bool use_default_support = false; // A2 ablation: use D_k^+ instead of structural d_sw
    bool zero_det_radius = true;      // Exact tightening (design §7): d_sw==1 deterministic transition -> eps=0
};

template <int MAX_ACT>
class OrlcTree {
public:
    struct Bound {
        double lo = 0.0;
        double hi = 1.0;
    };

    struct Edge {
        int z = 0;
        int n = 0;
        int d_sw = 1;
        double reward_sum = 0.0;
        Bound q{0.0, 1.0};
        // Sparse child list: (child_node_id, visit_count)
        std::vector<std::pair<int, int>> children;

        inline void add_child(int child_id) {
            for (auto& kv : children) {
                if (kv.first == child_id) {
                    ++kv.second;
                    return;
                }
            }
            children.emplace_back(child_id, 1);
            if (int(children.size()) > d_sw) {
                throw std::logic_error("ORLC structural support bound exceeded");
            }
        }
    };

    struct Node {
        std::array<Edge, MAX_ACT> edges{};
        int mask = 1;
        int pick = 0;
        int stamp = -1; // Undo stamp for minimal-width restoration
        int n_actions = MAX_ACT;

        inline Bound value() const noexcept { return edges[pick].q; }

        inline void replan() noexcept {
            int best = 0;
            for (int a = 0; a < n_actions; ++a) {
                if (!(mask & (1 << a))) continue;
                if (!(mask & (1 << best))) { best = a; continue; }
                const Edge& ea = edges[a];
                const Edge& eb = edges[best];
                if (ea.q.hi > eb.q.hi || (ea.q.hi == eb.q.hi && ea.n < eb.n)) {
                    best = a;
                }
            }
            pick = best;
        }
    };

    struct HashEdge {
        U64 sym = 0;
        int parent = 0;
        int child = 0;
    };

    Config cfg;
    OrlcOptions opt;
    bool is_attacker = false;
    int n_actions = MAX_ACT;
    double delta = 0.05;
    double logterm = 0.0;

    int z_counter = 0;
    int samples = 0;
    int chosen = 0;
    int max_support_obs = 0;
    double min_hi = 1.0;
    double min_width = 1.0;
    bool restored = false;

    std::deque<Node> nodes;
    std::vector<HashEdge> htable;
    std::vector<std::pair<int, int>> undo_log;

    OrlcTree(const Config& c, bool attacker, double delta_kr, OrlcOptions options = {})
        : cfg(c), opt(options), is_attacker(attacker),
          n_actions(attacker ? c.num_att_actions() : c.num_def_actions()),
          delta(delta_kr) {
        const double pi = std::acos(-1.0);
        logterm = std::log((pi * pi * pi * pi) / (36.0 * delta));
        htable.assign(2048, HashEdge{});
        // Virtual root node 0: only dummy action 0 feasible
        nodes.emplace_back();
        nodes[0].mask = 1;
        nodes[0].pick = 0;
        nodes[0].n_actions = 1;
    }

    inline double reward_norm(double J) const noexcept {
        if (opt.use_tight_span) {
            const double x = (J - cfg.J_lo()) / cfg.J_span();
            const double clipped = std::min(1.0, std::max(0.0, x));
            return is_attacker ? clipped : (1.0 - clipped);
        } else {
            const double x = std::min(1.0, std::max(0.0, J / cfg.J_max()));
            return is_attacker ? x : (1.0 - x);
        }
    }

    inline double norm_scale() const noexcept {
        return opt.use_tight_span ? cfg.J_span() : cfg.J_max();
    }

    inline double radius(const Edge& e, bool is_terminal, bool is_det_transition) const noexcept {
        if (e.n == 0 || opt.global_bonus) return 1.0;
        if (opt.zero_det_radius && !is_terminal && is_det_transition) return 0.0;
        const double num = double(e.d_sw) * std::log(2.0) + logterm + 2.0 * std::log(double(e.z) * double(e.n));
        const double rad = std::sqrt(num / (2.0 * double(e.n)));
        return (rad < 1.0) ? rad : 1.0;
    }

    inline int visit_action(int node_id, int d_sw_bound) noexcept {
        Node& nd = nodes[node_id];
        const int a = nd.pick;
        Edge& e = nd.edges[a];
        if (e.z == 0) {
            e.z = ++z_counter;
            e.d_sw = d_sw_bound;
        }
        return a;
    }

    inline int get_or_create_child(int parent_id, U64 sym, int child_mask) {
        if (2 * nodes.size() >= htable.size()) rehash(htable.size() * 2);
        const size_t hmask = htable.size() - 1;
        size_t pos = hash_pos(parent_id, sym) & hmask;
        while (htable[pos].child != 0) {
            if (htable[pos].parent == parent_id && htable[pos].sym == sym) {
                return htable[pos].child;
            }
            pos = (pos + 1) & hmask;
        }
        const int id = int(nodes.size());
        htable[pos] = {sym, parent_id, id};
        nodes.emplace_back();
        nodes.back().mask = child_mask;
        nodes.back().n_actions = n_actions;
        nodes.back().pick = 0; // Action 0 (Idle) is always feasible
        return id;
    }

    inline int find_child(int parent_id, U64 sym) const noexcept {
        if (parent_id < 0) return -1;
        const size_t hmask = htable.size() - 1;
        size_t pos = hash_pos(parent_id, sym) & hmask;
        while (htable[pos].child != 0) {
            if (htable[pos].parent == parent_id && htable[pos].sym == sym) {
                return htable[pos].child;
            }
            pos = (pos + 1) & hmask;
        }
        return -1;
    }

    inline void backup_edge(int node_id, int action, int next_node_id, double term_reward, bool det_trans) {
        Node& nd = nodes[node_id];
        Edge& e = nd.edges[action];
        e.n++;
        double lo_avg = 0.0, hi_avg = 0.0;
        const bool is_term = (next_node_id < 0);
        if (is_term) {
            e.reward_sum += term_reward;
            lo_avg = hi_avg = e.reward_sum / double(e.n);
        } else {
            e.add_child(next_node_id);
            if (int(e.children.size()) > max_support_obs) {
                max_support_obs = int(e.children.size());
            }
            for (const auto& kv : e.children) {
                const Bound b = nodes[kv.first].value();
                lo_avg += double(kv.second) * b.lo;
                hi_avg += double(kv.second) * b.hi;
            }
            lo_avg /= double(e.n);
            hi_avg /= double(e.n);
        }
        const double ep = radius(e, is_term, det_trans);
        e.q.lo = std::max(0.0, lo_avg - ep);
        e.q.hi = std::min(1.0, hi_avg + ep);

        const int old_pick = nd.pick;
        nd.replan();
        if (old_pick != nd.pick && nd.stamp != chosen) {
            undo_log.emplace_back(node_id, old_pick);
            nd.stamp = chosen;
        }
    }

    inline void finish_episode() noexcept {
        ++samples;
        const Bound v = nodes[0].value();
        if (v.hi < min_hi) min_hi = v.hi;
        const double w = v.hi - v.lo;
        if (w <= min_width) {
            min_width = w;
            undo_log.clear();
            chosen = samples;
        }
    }

    inline Bound root_bound() const noexcept {
        return nodes[0].value();
    }

    void restore_best() noexcept {
        if (restored) return;
        for (size_t k = undo_log.size(); k > 0; --k) {
            const auto& kv = undo_log[k - 1];
            nodes[kv.first].pick = kv.second;
        }
        undo_log.clear();
        restored = true;
    }

    // Run 1 Defender ORLC episode against an arbitrary fixed Attacker policy.
    // Note: at n=0, defender is forced Idle (mask==1, unique initial state), so we only branch from n>=1
    // (root node 0 transitions directly to n=1 with exact support L^M).
    // If reuse_sl != nullptr (A3 ablation), also records visited (history, action) into reuse_sl.
    template <class AttPolicy>
    EpisodeResult sample_defender(U64 field_key, AttPolicy&& att_policy, DefPolicyTable* reuse_sl = nullptr) {
        int row[MAX_T]{};
        int act[MAX_T]{};
        bool det[MAX_T]{};
        int n_dec = 0;
        int prev_a = 0;
        int parent = 0;
        U32 sl_node = 1;

        int root_d = 1;
        for (int j = 0; j < cfg.M; ++j) root_d *= cfg.def_bins;
        if (opt.use_default_support) root_d = def_default_support(cfg);
        visit_action(0, root_d);
        const double delta_s = 60.0 / double(cfg.T);

        const EpisodeResult res = simulate(cfg, field_key,
            [&](int n, const DefObs& o) -> int {
                const U64 sym = encode_def_symbol(cfg, o, prev_a);
                const double t_now = n * delta_s;
                if (n == 0 || t_now + 1e-9 >= cfg.att_end_time) {
                    // n=0 (logs<4) and post-window settlement steps are forced Idle (mask==1)
                    if (reuse_sl) {
                        sl_node = reuse_sl->get_or_create(sl_node, sym);
                        reuse_sl->add_weight(sl_node, 0, 1.0);
                    }
                    prev_a = 0;
                    return 0;
                }
                const int s = get_or_create_child(parent, sym, o.mask);
                row[n_dec] = s;
                bool job_inflight = false;
                for (int j = 0; j < cfg.M; ++j) if (o.job[j] > 0) job_inflight = true;

                const int chosen_a = nodes[s].pick;
                const bool has_next_dec = ((n + 1) < cfg.T) && (((n + 1) * delta_s) + 1e-9 < cfg.att_end_time);
                int d_bound = 1;
                if (has_next_dec) {
                    d_bound = opt.use_default_support
                        ? def_default_support(cfg)
                        : def_structural_support(cfg, n, job_inflight, chosen_a);
                }
                const int a = visit_action(s, d_bound);
                act[n_dec] = a;
                det[n_dec] = (d_bound == 1 && has_next_dec);
                n_dec++;
                parent = s;
                prev_a = a;

                if (reuse_sl) {
                    sl_node = reuse_sl->get_or_create(sl_node, sym);
                    reuse_sl->add_weight(sl_node, a, 1.0);
                }
                return a;
            },
            std::forward<AttPolicy>(att_policy));

        const double payoff = reward_norm(res.J);
        for (int k = n_dec - 1; k >= 0; --k) {
            backup_edge(row[k], act[k], (k + 1 == n_dec) ? -1 : row[k + 1], payoff, det[k]);
        }
        backup_edge(0, 0, row[0], 0.0, false);
        finish_episode();
        return res;
    }

    // Run 1 Attacker ORLC episode against an arbitrary fixed Defender policy.
    // Note: steps with t_n >= att_end_time (e.g. n=4 for T=5) have forced Idle (mask==1),
    // so the attacker's effective decision tree terminates at the last active attack step.
    template <class DefPolicy>
    EpisodeResult sample_attacker(U64 field_key, DefPolicy&& def_policy, AttPolicyTable* reuse_sl = nullptr) {
        int row[MAX_T]{};
        int act[MAX_T]{};
        bool det[MAX_T]{};
        int n_dec = 0;
        int prev_a = 0;
        int parent = 0;
        U32 sl_node = 1;
        const double delta_s = 60.0 / double(cfg.T);

        visit_action(0, 1);

        const EpisodeResult res = simulate(cfg, field_key,
            std::forward<DefPolicy>(def_policy),
            [&](int n, const AttObs& o) -> int {
                const U64 sym = encode_att_symbol(cfg, o, prev_a);
                const double t_now = n * delta_s;
                if (t_now + 1e-9 >= cfg.att_end_time) {
                    // Forced Idle beyond attack window (no decision, no branching on trailing beta)
                    if (reuse_sl) {
                        sl_node = reuse_sl->get_or_create(sl_node, sym);
                        reuse_sl->add_weight(sl_node, 0, 1.0);
                    }
                    prev_a = 0;
                    return 0;
                }
                const int s = get_or_create_child(parent, sym, o.mask);
                row[n_dec] = s;
                const int chosen_a = nodes[s].pick;
                const bool has_next_dec = ((n + 1) < cfg.T) && (((n + 1) * delta_s) + 1e-9 < cfg.att_end_time);
                int d_bound = 1;
                if (has_next_dec) {
                    d_bound = opt.use_default_support
                        ? att_default_support(cfg)
                        : att_structural_support(cfg, n, chosen_a);
                }
                const int a = visit_action(s, d_bound);
                act[n_dec] = a;
                det[n_dec] = (d_bound == 1 && has_next_dec);
                n_dec++;
                parent = s;
                prev_a = a;

                if (reuse_sl) {
                    sl_node = reuse_sl->get_or_create(sl_node, sym);
                    reuse_sl->add_weight(sl_node, a, 1.0);
                }
                return a;
            });

        const double payoff = reward_norm(res.J);
        for (int k = n_dec - 1; k >= 0; --k) {
            backup_edge(row[k], act[k], (k + 1 == n_dec) ? -1 : row[k + 1], payoff, det[k]);
        }
        backup_edge(0, 0, row[0], 0.0, true);
        finish_episode();
        return res;
    }

    // Execute the restored pure policy pi_{k,r,p^dagger} during supervised averaging or evaluation.
    // For unseen histories, returns action 0 (Idle, always feasible and matching unvisited tie-break).
    struct PureDefRunner {
        const OrlcTree<MAX_DEF_A>& tree;
        int cur = 0;
        int prev = 0;
        inline int operator()(int n, const DefObs& o) noexcept {
            const double delta_s = 60.0 / double(tree.cfg.T);
            if (n == 0 || n * delta_s + 1e-9 >= tree.cfg.att_end_time) { prev = 0; return 0; }
            const U64 sym = encode_def_symbol(tree.cfg, o, prev);
            if (cur >= 0) cur = tree.find_child(cur, sym);
            const int a = (cur >= 0) ? tree.nodes[cur].pick : 0;
            prev = a;
            return a;
        }
    };

    struct PureAttRunner {
        const OrlcTree<MAX_ATT_A>& tree;
        int cur = 0;
        int prev = 0;
        inline int operator()(int n, const AttObs& o) noexcept {
            const double delta_s = 60.0 / double(tree.cfg.T);
            if (n * delta_s + 1e-9 >= tree.cfg.att_end_time) { prev = 0; return 0; }
            const U64 sym = encode_att_symbol(tree.cfg, o, prev);
            if (cur >= 0) cur = tree.find_child(cur, sym);
            const int a = (cur >= 0) ? tree.nodes[cur].pick : 0;
            prev = a;
            return a;
        }
    };

    // Export the restored pure policy into a PolicyTrie (e.g., for B4/B5 single-side BR).
    // Properly prepends the deterministic n=0 Idle symbol for Defender tries so lookup matches DefTableRunner!
    void export_pure_table(PolicyTrie<MAX_ACT>& dst) const {
        dst.clear();
        std::vector<std::vector<std::pair<U64, int>>> adj(nodes.size());
        for (const auto& e : htable) {
            if (e.child != 0) adj[e.parent].emplace_back(e.sym, e.child);
        }
        U32 start_tid = 1;
        if (!is_attacker) {
            // Prepend the unique n=0 initial Defender symbol (mask=1, prev=0, all flags/phase/job/res=0)
            DefObs o0;
            o0.mask = 1;
            const U64 sym0 = encode_def_symbol(cfg, o0, 0);
            start_tid = dst.get_or_create(1, sym0);
            dst.set_pure(start_tid, 0);
        }
        std::vector<std::pair<int, U32>> stk;
        stk.emplace_back(0, start_tid);
        while (!stk.empty()) {
            const auto [u, tid] = stk.back();
            stk.pop_back();
            for (const auto& [sym, v] : adj[u]) {
                const U32 ctid = dst.get_or_create(tid, sym);
                dst.set_pure(ctid, nodes[v].pick);
                stk.emplace_back(v, ctid);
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

using DefOrlc = OrlcTree<MAX_DEF_A>;
using AttOrlc = OrlcTree<MAX_ATT_A>;

} // namespace cbtc
