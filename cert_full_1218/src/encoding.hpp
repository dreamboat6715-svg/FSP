#pragma once
// History encoders q_D, q_A, exact per-action structural support bounds,
// and compact prefix-trie behavioral strategy tables for both Defender and Attacker.

#include "sim.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <stdexcept>

namespace cbtc {

// Quantize anomaly flag for defender with L in {2, 3, 5} bins.
inline int def_flag_bin(const DefObs& o, int j, int bins) noexcept {
    if (bins == 2) return o.flag[j] > 0 ? 1 : 0;
    if (bins == 3) return o.flag[j];
    // 5 bins: 0=normal, 1=fresh low score, 2=fresh high score, 3=stale <=6s, 4=stale >6s
    if (o.flag[j] == 2) return (o.age[j] > 6.0) ? 4 : 3;
    if (o.flag[j] == 1) return (o.score[j] >= 0.75) ? 2 : 1;
    return 0;
}

// Defender per-step encoded symbol (mask, prev_action, per-link {flag, phase, job, result}).
// Strictly implements Equation (11) perfect-recall local information history.
inline U64 encode_def_symbol(const Config& cfg, const DefObs& o, int prev_act) noexcept {
    U64 v = U64(o.mask) * 8ULL + U64(prev_act);
    for (int j = 0; j < cfg.M; ++j) {
        v = (((v * U64(cfg.def_bins) + U64(def_flag_bin(o, j, cfg.def_bins))) * 4ULL +
              U64(o.phase[j])) * 3ULL + U64(o.job[j])) * 4ULL + U64(o.result[j]);
    }
    return v + 1ULL; // Always non-zero
}

// Attacker per-step encoded symbol (mask, prev_action, beta_bin).
// Remaining budget and lock duration are deterministic functions of prior actions.
inline U64 encode_att_symbol(const Config& cfg, const AttObs& o, int prev_act) noexcept {
    (void)cfg;
    U64 v = (U64(o.mask) * 16ULL + U64(prev_act)) * 8ULL + U64(o.beta_bin);
    return v + 1ULL; // Always non-zero
}

// Exact structural support bound d_sw^D for Defender (provable by construction!):
//   - At step n == T-1 (terminal): scalar payoff -> d = 1.
//   - Given (iota_n^D, d_n), whether a job returns in (t_n, t_{n+1}] is deterministic:
//       * Short window launched now (d_n is odd > 0) returns at t_n + 0.125*Delta + 0.5 <= t_{n+1}
//       * A Long window already in-flight at t_n (any o.job[j] > 0) finishes in (t_n, t_{n+1}]
//         and returns before t_{n+1} (since f_L + 0.5 = 1.125*Delta + 0.5 < 2*Delta for T<=8).
//     If a job returns in (t_n, t_{n+1}], return outcome has 3 values {normal, alert, invalid},
//     so d_sw^D <= 3 * L^M. Otherwise no return occurs, so d_sw^D <= L^M.
//   - Note: phase, job, tokens, and feasibility mask at t_{n+1} are deterministic functions of
//     (iota_n^D, d_n, return_outcome).
inline int def_structural_support(const Config& cfg, int step, bool job_inflight, int action) noexcept {
    if (step + 1 >= cfg.T) return 1;
    int lm = 1;
    for (int j = 0; j < cfg.M; ++j) lm *= cfg.def_bins;
    const bool launching_S = (action > 0) && ((action % 2) == 1);
    const bool has_return = launching_S || job_inflight;
    return has_return ? (3 * lm) : lm;
}

// Exact structural support bound d_sw^A for Attacker (provable by construction!):
//   - At step n == T-1 (terminal): scalar payoff -> d = 1.
//   - If a_n == 0 (Idle) or !cfg.beta_feedback: beta_{n+1} == 0 deterministically -> d = 1.
//   - At step n == 0: Defender is forced Idle at n=0, so no backup can activate during (0, t_1],
//     hence beta_1 == 0 deterministically -> d = 1.
//   - Otherwise beta_{n+1} falls into at most cfg.beta_bins bins -> d = cfg.beta_bins (default 3).
inline int att_structural_support(const Config& cfg, int step, int action) noexcept {
    if (step + 1 >= cfg.T) return 1;
    if (action == 0 || !cfg.beta_feedback || step == 0) return 1;
    return cfg.beta_bins;
}

// Default (unstructured) paper support bound D_k^+ = |Z_k| * 2^{A_k - 1} for A2 ablation.
inline int def_default_support(const Config& cfg) noexcept {
    int per_link = cfg.def_bins * 4 * 3 * 4;
    int z = 1;
    for (int j = 0; j < cfg.M; ++j) z *= per_link;
    return z * (1 << (2 * cfg.M));
}

inline int att_default_support(const Config& cfg) noexcept {
    // |Z_A| >= beta_bins * (budget states) * (lock states) * (prev_action)
    return cfg.beta_bins * (1 << (cfg.num_att_actions() - 1));
}

// Fast open-addressed prefix trie storing behavioral strategy distributions or SL counts.
// Node 0 = missing/unvisited sentinel; Node 1 = empty prefix root.
template <int MAX_ACT>
class PolicyTrie {
public:
    struct Node {
        std::array<double, MAX_ACT> w{};
        double total = 0.0;
    };
    struct Edge {
        U64 sym = 0;
        U32 parent = 0;
        U32 child = 0;
    };

    std::vector<Node> nodes;
    std::vector<Edge> table;
    int n_actions = MAX_ACT;

    explicit PolicyTrie(int num_actions = MAX_ACT) : n_actions(num_actions) {
        clear();
    }

    void clear() {
        nodes.clear();
        nodes.resize(2); // 0 = missing, 1 = root
        table.assign(1024, Edge{});
    }

    size_t size() const noexcept {
        return nodes.size() > 2 ? nodes.size() - 2 : 0;
    }

    inline U32 find_child(U32 parent, U64 sym) const noexcept {
        if (parent == 0) return 0;
        const size_t mask = table.size() - 1;
        size_t i = hash_pos(parent, sym) & mask;
        while (table[i].child != 0) {
            if (table[i].parent == parent && table[i].sym == sym) return table[i].child;
            i = (i + 1) & mask;
        }
        return 0;
    }

    U32 get_or_create(U32 parent, U64 sym) {
        if (2 * nodes.size() >= table.size()) rehash(table.size() * 2);
        const size_t mask = table.size() - 1;
        size_t i = hash_pos(parent, sym) & mask;
        while (table[i].child != 0) {
            if (table[i].parent == parent && table[i].sym == sym) return table[i].child;
            i = (i + 1) & mask;
        }
        const U32 id = U32(nodes.size());
        table[i] = {sym, parent, id};
        nodes.emplace_back();
        return id;
    }

    inline void add_weight(U32 node_id, int action, double weight = 1.0) noexcept {
        nodes[node_id].w[action] += weight;
        nodes[node_id].total += weight;
    }

    inline void set_pure(U32 node_id, int action) noexcept {
        auto& nd = nodes[node_id];
        nd.w.fill(0.0);
        nd.w[action] = 1.0;
        nd.total = 1.0;
    }

    // Sample action from node_id; if unseen (total == 0), fall back to uniform over mask (xi_k).
    inline int sample(U32 node_id, int mask, double u, int* fallback_cnt = nullptr) const noexcept {
        if (node_id == 0 || nodes[node_id].total <= 0.0) {
            if (fallback_cnt) ++(*fallback_cnt);
            return uniform_from_mask(mask, u);
        }
        const auto& nd = nodes[node_id];
        double r = u * nd.total;
        int last_valid = -1;
        for (int a = 0; a < n_actions; ++a) {
            if (!(mask & (1 << a))) continue;
            if (nd.w[a] > 0.0) {
                last_valid = a;
                r -= nd.w[a];
                if (r < 0.0) return a;
            }
        }
        if (last_valid >= 0) return last_valid;
        if (fallback_cnt) ++(*fallback_cnt);
        return uniform_from_mask(mask, u);
    }

private:
    static inline size_t hash_pos(U32 parent, U64 sym) noexcept {
        U64 x = sym + 0x9e3779b97f4a7c15ULL * U64(parent);
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return size_t(x ^ (x >> 32));
    }

    void rehash(size_t new_cap) {
        std::vector<Edge> next(new_cap);
        const size_t mask = new_cap - 1;
        for (const auto& e : table) {
            if (e.child == 0) continue;
            size_t i = hash_pos(e.parent, e.sym) & mask;
            while (next[i].child != 0) i = (i + 1) & mask;
            next[i] = e;
        }
        table.swap(next);
    }
};

using DefPolicyTable = PolicyTrie<MAX_DEF_A>;
using AttPolicyTable = PolicyTrie<MAX_ATT_A>;

// Callable wrappers to execute a frozen PolicyTrie in simulate().
struct DefTableRunner {
    const Config& cfg;
    const DefPolicyTable& tbl;
    FastRNG& rng;
    U32 cur = 1;
    int prev = 0;
    int fallbacks = 0;
    int decisions = 0;
    // Optional safe fallback mode (for B4/B5 if desired; paper Cert-FSP always uses xi_D uniform fallback)
    bool use_idle_fallback = false;

    inline int operator()(int, const DefObs& o) noexcept {
        if (o.mask == 1) {
            const U64 sym = encode_def_symbol(cfg, o, prev);
            if (cur != 0) cur = tbl.find_child(cur, sym);
            prev = 0;
            return 0;
        }
        decisions++;
        const U64 sym = encode_def_symbol(cfg, o, prev);
        if (cur != 0) cur = tbl.find_child(cur, sym);
        if (use_idle_fallback && (cur == 0 || tbl.nodes[cur].total <= 0.0)) {
            fallbacks++;
            prev = 0;
            return 0;
        }
        prev = tbl.sample(cur, o.mask, rng.uniform01(), &fallbacks);
        return prev;
    }
};

struct AttTableRunner {
    const Config& cfg;
    const AttPolicyTable& tbl;
    FastRNG& rng;
    U32 cur = 1;
    int prev = 0;
    int fallbacks = 0;
    int decisions = 0;

    inline int operator()(int, const AttObs& o) noexcept {
        decisions++;
        const U64 sym = encode_att_symbol(cfg, o, prev);
        if (cur != 0) cur = tbl.find_child(cur, sym);
        prev = tbl.sample(cur, o.mask, rng.uniform01(), &fallbacks);
        return prev;
    }
};

} // namespace cbtc
