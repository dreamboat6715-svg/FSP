#pragma once
// True Two-Player Partially Observable Stochastic Game Simulator for CBTC IDS
// Verification Scheduling, strictly following Sections III-A through III-F
// (Table II, Table III, Equations (1)-(12)) of CBTC_FSP_CN.md.
//
// Both players act simultaneously at t_n = n * Delta (n = 0, ..., T-1):
//   - Defender chooses d_n in F_n^D subset {0, (j, S), (j, L)} (C_slot = 1)
//   - Attacker chooses a_n in F_n^A subset {0} U (J x {Suppress, Delay, Replay, Decoy})
//     subject to attack window [0, t_end^A), budget B_n^A, target switching surcharge,
//     and persistence lock lambda_n, observing quantized backup bypass fraction beta_n.

#include "rng.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace cbtc {

constexpr int MAX_M = 3;
constexpr int MAX_T = 8;
constexpr int MAX_DEF_A = 1 + 2 * MAX_M;   // up to 7 (5 for M=2)
constexpr int MAX_ATT_A = 1 + 4 * MAX_M;   // up to 13 (9 for M=2)

enum class AttMode : int {
    Suppress  = 0,  // Gap: report lost, base cost 2.0, lock l=2
    Delay     = 1,  // Late: 2.0s arrival lag, base cost 1.5, lock l=1
    Replay    = 2,  // Duplicate: rejected by ZC dedup, base cost 0.5, lock l=1 (probe for beta)
    Decoy     = 3   // Monitor: summary feature anomaly, base cost 1.0, lock l=1 (traps S into cooldown)
};

enum class LinkKind : int {
    Clear     = 0,
    Gap       = 1,  // Suppress
    Late      = 2,  // Delay
    Duplicate = 3,  // Replay
    Monitor   = 4,  // Decoy
    Fade      = 5,  // Benign Gilbert-Elliott outage on Link 2 (j=1)
    Switching = 6   // Primary-to-backup handover blackout (2.5 s)
};

struct Config {
    int T = 5;                      // Number of decision periods (120 % T == 0)
    int M = 2;                      // Number of monitored uplink links (M+1 trains)
    double headway = 178.0;         // Initial inter-train headway (m); L_trn + d_safe = 80 m
    double cool = 18.0;             // Cooldown duration after backup service (s)
    double outage = 0.25;           // Per-period benign outage entry probability on link j=1
    double tpr_drop = 0.0;          // Threshold shift for stress test (E7)
    bool infinite_tokens = false;   // E4 ablation: disable token constraint

    // Adaptive attacker parameters (Section III-C, Eq. (6)-(7))
    // Costs are stored in exact half-units (1 unit = 0.5) to prevent float drift.
    int att_budget2 = 11;           // B_0^A = 5.5 (allows Decoy+Replay+2xSuppress = 5.5, blocks 3xSuppress = 6.0)
    int target_switch_cost2 = 1;    // +0.5 surcharge when switching target link across consecutive non-idle actions
    int lock_suppress = 2;          // l(Suppress) = 2 periods (set to 1 for E4 ablation)
    double att_end_time = 48.0;     // Attack window [0, att_end_time) s (n=0..3 for T=5)
    bool beta_feedback = true;      // E4 ablation: set false to hide beta_n from attacker
    int def_bins = 3;               // Anomaly flag encoding levels L in {2, 3, 5}
    int beta_bins = 3;              // Bypass fraction encoding levels in {2, 3, 5}

    // Deterministic kinematic bounds on total task time J (for exact reward normalization):
    // Lead train completes in 39 s; each follower completes in [39, 60] s.
    double J_lo() const noexcept { return 39.0 * (M + 1); }
    double J_hi() const noexcept { return 39.0 + 60.0 * M; }
    double J_span() const noexcept { return 21.0 * M; }
    double J_max() const noexcept { return 60.0 * (M + 1); }

    int num_def_actions() const noexcept { return 1 + 2 * M; }
    int num_att_actions() const noexcept { return 1 + 4 * M; }
};

// Attacker action helpers
inline int att_link(int a) noexcept { return (a - 1) / 4; }
inline int att_mode(int a) noexcept { return (a - 1) % 4; }
inline int make_att_action(int link, AttMode mode) noexcept { return 1 + 4 * link + int(mode); }

inline int att_base_cost2(int mode) noexcept {
    constexpr int costs[4] = {4, 3, 1, 2}; // Suppress=2.0, Delay=1.5, Replay=0.5, Decoy=1.0
    return costs[mode];
}

inline int att_action_cost2(const Config& cfg, int prev_a, int a) noexcept {
    if (a == 0) return 0;
    int c = att_base_cost2(att_mode(a));
    if (prev_a > 0 && att_link(prev_a) != att_link(a)) {
        c += cfg.target_switch_cost2;
    }
    return c;
}

inline int att_lock_duration(const Config& cfg, int a) noexcept {
    if (a == 0) return 0;
    return (att_mode(a) == int(AttMode::Suppress)) ? cfg.lock_suppress : 1;
}

inline int compute_att_mask(const Config& cfg, double t_sec, int prev_a, int budget2, int lock) noexcept {
    int mask = 1; // Idle (0) is always feasible
    if (t_sec + 1e-9 >= cfg.att_end_time) return mask;
    const int nA = cfg.num_att_actions();
    for (int a = 1; a < nA; ++a) {
        if (lock > 0 && a != prev_a) continue;
        if (att_action_cost2(cfg, prev_a, a) <= budget2) {
            mask |= (1 << a);
        }
    }
    return mask;
}

inline void update_att_state(const Config& cfg, int a, int& prev_a, int& budget2, int& lock) noexcept {
    budget2 -= att_action_cost2(cfg, prev_a, a);
    if (a == 0) {
        lock = 0;
    } else if (lock > 0) {
        lock -= 1;
    } else if (a != prev_a) {
        lock = std::max(0, att_lock_duration(cfg, a) - 1);
    } else {
        lock = 0;
    }
    prev_a = a;
}

inline int quantize_beta(double beta, int bins) noexcept {
    if (beta <= 1e-12) return 0;
    if (bins == 2) return 1;
    if (bins == 3) return (beta <= 0.5 + 1e-12) ? 1 : 2;
    // bins == 5
    if (beta <= 0.25 + 1e-12) return 1;
    if (beta <= 0.50 + 1e-12) return 2;
    if (beta <= 0.75 + 1e-12) return 3;
    return 4;
}

// Defender observation o_n^D (Section III-E)
struct DefObs {
    int step = 0;
    int mask = 1;
    int tokens = 4;
    int flag[MAX_M]{};          // 0=normal, 1=fresh summary anomaly, 2=stale report (age > 1.5s)
    int phase[MAX_M]{};         // 0=normal, 1=switching, 2=backup, 3=cooldown
    int job[MAX_M]{};           // 0=idle, 1=computing, 2=returning
    int result[MAX_M]{};        // 0=none, 1=normal, 2=alert, 3=invalid
    int downstream[MAX_M]{};    // Unfinished downstream trains count
    double age[MAX_M]{};        // Report age u_j(t_n) in seconds
    double width[MAX_M]{};      // Position reachable-set width (m)
    double score[MAX_M]{};      // Fraction of publicly anomalous records in last <=8 records
    double margin[MAX_M]{};     // True braking margin s_j^* = E_{j+1} - p_{j+1} - v_{j+1}^2/(2a) (m)
};

// Attacker observation o_n^A (Section III-E)
struct AttObs {
    int step = 0;
    int mask = 1;
    int prev_action = 0;
    int budget2 = 0;
    int lock = 0;
    double beta = 0.0;          // Raw bypass fraction beta_n in [0, 1]
    int beta_bin = 0;           // Quantized bypass bin q_A(beta_n)
};

struct EpisodeResult {
    double J = 0.0;
    double completion[MAX_M + 1]{};
    int brake = 0;
    int stop = 0;
    int false_sw = 0;
    int cool_hit = 0;
    int accepted = 0;
    int unfinished = 0;
    int def_actions = 0;
    int att_actions = 0;
    int def_S = 0;
    int def_L = 0;
    int att_used_budget2 = 0;
    double last_beta = 0.0;
};

namespace detail {

constexpr double EPS = 1e-9;
constexpr double ACC = 1.5;
constexpr double VMAX = 15.0;
constexpr double DIST = 405.0;

struct Train {
    double p = 0.0, v = 0.0, end = DIST, C = 1e6;

    inline double braking_margin() const noexcept {
        if (C < 1e5 || p >= DIST - EPS) return 1e6;
        return end - p - (v * v) / (2.0 * ACC);
    }

    inline void advance(double start_s, EpisodeResult& out) noexcept {
        if (p >= end - EPS) return;
        const double dist = end - p;
        const double stop_d = (v * v) / (2.0 * ACC);
        if (v >= VMAX - EPS && dist >= stop_d + VMAX * 0.5 - EPS) {
            p += VMAX * 0.5;
            v = VMAX;
            return;
        }
        const double v1 = v + ACC * 0.5;
        const double dp = (v + v1) * 0.25;
        if (v1 <= VMAX && dp + (v1 * v1) / (2.0 * ACC) <= dist + EPS) {
            p += dp;
            v = v1;
            return;
        }
        const double peak2 = ACC * dist + 0.5 * v * v;
        const double peak = (peak2 < VMAX * VMAX) ? std::max(v, std::sqrt(peak2)) : VMAX;
        const double ta = (peak - v) / ACC;
        const double tc = std::max(0.0, (peak2 - VMAX * VMAX) / (ACC * VMAX));
        const double tb = 0.5 - ta - tc;
        if (tb <= EPS) {
            p += 0.5 * (v + peak) * ta + peak * (0.5 - ta);
            v = peak;
            return;
        }
        if (end < DIST - EPS) out.brake = 1;
        if (tb + EPS >= peak / ACC) {
            p = end;
            v = 0.0;
            if (end < DIST - EPS) out.stop = 1;
            else C = start_s + ta + tc + peak / ACC + 2.0; // +2.0s dwell
        } else {
            v = peak - ACC * tb;
            p = end - (v * v) / (2.0 * ACC);
        }
    }
};

struct Report {
    int src = 0;
    double p = 0.0, v = 0.0;
    inline double low(double age_s) const noexcept {
        const double t = std::min(age_s, v / ACC);
        return p + t * (v - 0.5 * ACC * t);
    }
    inline double high(double age_s) const noexcept {
        const double t = std::min(age_s, (VMAX - v) / ACC);
        return p + t * (v + 0.5 * ACC * t) + (age_s - t) * VMAX;
    }
};

struct LogRecord {
    double timing = 0.0, consistency = 0.0;
    unsigned char old = 0, late = 0, rejected = 0, missing = 0, visible = 0;
};

struct LinkLog {
    LogRecord a[40];
    int visible = 0;
    double short_noise = 0.0, long_noise = 0.0;

    inline void add(int t, LinkKind kind, bool overage, bool delayed) noexcept {
        if (t >= 8) visible -= a[(t - 8) % 40].visible;
        // Calibrated to invariant I3 (experiment_design.md Section 1.3):
        // Short S: Gap=0.90, Late=0.60, Dup=0.30, Monitor=0.70, Fade=0.30, Switch=0.05, Clear=0.01
        // Long  L: Gap=0.95, Late=0.90, Dup=0.80, Monitor=0.05, Fade=0.05, Switch=0.01, Clear=0.003
        // (Long L also adds +0.01 per indicator {old, late, rejected, missing}.)
        constexpr double ms[7] = {0.010, 0.90, 0.60, 0.30, 0.70, 0.30, 0.05};
        constexpr double ml[7] = {0.003, 0.93, 0.88, 0.79, 0.05, 0.03, 0.01};
        const int ki = int(kind);
        const bool miss = (kind == LinkKind::Gap || kind == LinkKind::Fade || kind == LinkKind::Switching);
        const bool reject = (kind == LinkKind::Duplicate);
        const bool pub_err = overage || delayed || reject || (kind == LinkKind::Monitor) || miss;
        a[t % 40] = {ms[ki] - short_noise, ml[ki] - long_noise,
                     (unsigned char)overage, (unsigned char)delayed,
                     (unsigned char)reject, (unsigned char)miss,
                     (unsigned char)pub_err};
        visible += pub_err;
    }

    inline double stat(int tick, int mode) const noexcept {
        const int N = std::min(tick + 1, mode == 1 ? 8 : 40);
        double sum = 0.0;
        for (int k = 0; k < N; ++k) {
            const LogRecord& r = a[(tick - k) % 40];
            sum += (mode == 1)
                ? r.timing
                : (r.consistency + 0.01 * (r.old + r.late + r.rejected + r.missing));
        }
        return sum / double(N);
    }
};

struct LinkState {
    LinkLog log;
    Report last;
    Report queue[4];
    bool queued[4]{};
    bool overlap = false;
    double activation = -2000.0;
    int delivered = 0;

    // Times in half-second ticks: T_sw=2.5s (5 ticks), T_bak=6.5s (13 ticks -> end 18), T_cool=cool*2 ticks
    inline int phase(double t_ticks, double cool_s) const noexcept {
        if (activation < 0.0) return 0;
        const double dt = t_ticks - activation;
        if (dt < 5.0 - EPS) return 1;
        if (dt < 18.0 - EPS) return 2;
        return (dt < 18.0 + 2.0 * cool_s - EPS) ? 3 : 0;
    }

    inline void transmit(int t, LinkKind k, const Train& tr) noexcept {
        const int slot = t % 4;
        const bool due = queued[slot];
        if (due && queue[slot].src > last.src) last = queue[slot];
        queued[slot] = false;
        if (k == LinkKind::Late) {
            queue[slot] = {t, tr.p, tr.v};
            queued[slot] = true;
        } else if (k != LinkKind::Gap && k != LinkKind::Fade && k != LinkKind::Switching) {
            // Duplicate copies share an already-registered ID so ZC discards the copy;
            // the original report (same tick) is still accepted, only logged as rejected.
            last = {t, tr.p, tr.v};
        }
        log.add(t, k, (t - last.src) > 3, due);
    }
};

struct JobState {
    int j = -1;
    int answer = 0; // 1=normal, 2=alert, 3=invalid
    int n = 0;
    int m = 0;      // 1=S, 2=L
    double finish = 0.0;
    double U = 0.0;
    double stat = 0.0;

    inline void compute(U64 field_key, const Config& cfg) noexcept {
        if (field_u01(field_key, 4 + m, j, n) < 0.02) {
            answer = 3;
        } else {
            answer = (stat >= cfg.tpr_drop) ? 2 : 1;
        }
    }
};

inline LinkKind att_to_kind(int active_att, int j) noexcept {
    if (active_att <= 0 || att_link(active_att) != j) return LinkKind::Clear;
    switch (att_mode(active_att)) {
        case 0: return LinkKind::Gap;
        case 1: return LinkKind::Late;
        case 2: return LinkKind::Duplicate;
        case 3: return LinkKind::Monitor;
        default: return LinkKind::Clear;
    }
}

} // namespace detail

// Run one two-player episode following Table III event order.
template <class DefPolicy, class AttPolicy>
EpisodeResult simulate(const Config& cfg, U64 field_key,
                       DefPolicy&& def_policy, AttPolicy&& att_policy) {
    if (cfg.T < 3 || cfg.T > 8 || 120 % cfg.T != 0 ||
        cfg.M < 2 || cfg.M > MAX_M || cfg.headway <= 80.0 ||
        cfg.cool < 0.0 || cfg.outage < 0.0 || cfg.outage > 1.0) {
        throw std::invalid_argument("invalid CBTC config");
    }

    using namespace detail;
    const int step = 120 / cfg.T;
    const double ge_p = (cfg.outage > 0.0)
        ? (1.0 - std::pow(1.0 - cfg.outage, 1.0 / double(step)))
        : 0.0;

    Train tr[MAX_M + 1];
    LinkState links[MAX_M];
    JobState job;
    EpisodeResult res;

    bool bad = false; // Gilbert-Elliott benign channel fading on link j=1
    int tokens = 4;

    int att_prev = 0;
    int att_budget2 = cfg.att_budget2;
    int att_lock = 0;
    int active_att = 0;
    int att_rep_total = 0;
    int att_rep_bak = 0;

    for (int j = 0; j < cfg.M; ++j) {
        tr[j + 1].end = std::min(DIST, cfg.headway - 80.0);
        links[j].log.short_noise = field_u01(field_key, 1, j, 0);
        links[j].log.long_noise = field_u01(field_key, 2, j, 0);
        links[j].log.add(0, LinkKind::Clear, false, false);
    }

    auto deliver = [&](int ref_tick) {
        LinkState& x = links[job.j];
        x.delivered = job.answer;
        const bool accept = (job.answer == 2) && (x.phase(job.U, cfg.cool) == 0);
        if (accept) {
            x.activation = job.U;
            res.accepted++;
            const LinkKind att_k = att_to_kind(active_att, job.j);
            const bool real_impair = (att_k == LinkKind::Gap || att_k == LinkKind::Late) ||
                                     (job.j == 1 && bad);
            if (!real_impair) res.false_sw++;
        }
        (void)ref_tick;
        job.j = -1;
    };

    for (int t = 0; t <= 120; ++t) {
        if (t > 0) {
            // Step 1: Train motion integration over [0.5*(t-1), 0.5*t]
            for (int i = 0; i <= cfg.M; ++i) {
                tr[i].advance(0.5 * (t - 1), res);
            }

            // Step 2: Job computation completion & strictly-earlier fractional returns
            if (job.j >= 0 && !job.answer && job.finish <= double(t) + EPS) {
                job.compute(field_key, cfg);
            }
            if (job.j >= 0 && job.U < double(t) - EPS) {
                deliver(t - 1);
            }

            // Step 3: Exogenous fading + scheduled reports + fusion + log update
            const double u_ge = field_u01(field_key, 3, 1, t);
            bad = bad ? (u_ge >= 1.0 / 7.0) : (u_ge < ge_p);

            for (int j = 0; j < cfg.M; ++j) {
                LinkState& x = links[j];
                const int ph = x.phase(double(t), cfg.cool);

                // Bypass fraction beta_n statistics (Section III-E)
                if (active_att > 0 && att_link(active_att) == j) {
                    att_rep_total++;
                    if (ph == 2) att_rep_bak++;
                }

                LinkKind k = att_to_kind(active_att, j);
                if (j == 1 && bad && k != LinkKind::Gap) {
                    k = LinkKind::Fade;
                }
                if (ph == 1) k = LinkKind::Switching;
                else if (ph == 2) k = LinkKind::Clear;

                const bool impaired = (k == LinkKind::Gap || k == LinkKind::Late || k == LinkKind::Fade);
                const bool hit = (ph == 3) && impaired;
                if (hit && !x.overlap) res.cool_hit++;
                x.overlap = hit;

                if ((t - 1) % step == 0) {
                    x.log.short_noise = field_u01(field_key, 1, j, t);
                }
                x.transmit(t, k, tr[j]);
            }

            // Step 4: Same-tick result return (after same-tick report per Table III)
            if (job.j >= 0 && std::abs(job.U - double(t)) <= EPS) {
                deliver(t);
            }

            // Step 5: MA update every 1.0 s (even ticks)
            if (t % 2 == 0) {
                for (int j = 0; j < cfg.M; ++j) {
                    const Report& rep = links[j].last;
                    if (t - rep.src <= 3) {
                        const double cand = rep.low(0.5 * (t - rep.src)) + cfg.headway - 80.0;
                        tr[j + 1].end = std::max(tr[j + 1].end, std::min(DIST, cand));
                    }
                }
            }
        }

        // Step 6: Simultaneous observations and decisions at t = t_n (n < T)
        if (t == 120 || t % step != 0) continue;
        const int n = t / step;
        if (n > 0) {
            tokens = cfg.infinite_tokens ? 4 : std::min(4, tokens + 1);
        }

        DefObs oD;
        oD.step = n;
        oD.tokens = tokens;
        oD.mask = 1;
        for (int j = 0; j < cfg.M; ++j) {
            LinkState& x = links[j];
            oD.phase[j] = x.phase(double(t), cfg.cool);
            oD.job[j] = (job.j == j) ? ((job.finish > double(t) + EPS) ? 1 : 2) : 0;
            oD.result[j] = x.delivered;
            x.delivered = 0;
            oD.age[j] = 0.5 * (t - x.last.src);
            oD.width[j] = x.last.high(oD.age[j]) - x.last.low(oD.age[j]);
            oD.score[j] = double(x.log.visible) / double(std::min(t + 1, 8));
            oD.flag[j] = (oD.age[j] > 1.5 + EPS) ? 2 : (oD.score[j] >= 0.25 - EPS ? 1 : 0);
            oD.margin[j] = tr[j + 1].braking_margin();
            for (int i = j + 1; i <= cfg.M; ++i) {
                oD.downstream[j] += (tr[i].C > 0.5 * t) ? 1 : 0;
            }
            // Post-attack settlement period (t_n >= att_end_time) is forced Idle symmetrically with F_n^A.
            const bool def_active = (0.5 * t + 1e-9 < cfg.att_end_time);
            if (def_active && job.j < 0 && tokens >= 1 && t + 1 >= 4)  oD.mask |= (1 << (2 * j + 1));
            if (def_active && job.j < 0 && tokens >= 3 && t + 1 >= 16) oD.mask |= (1 << (2 * j + 2));
        }

        AttObs oA;
        oA.step = n;
        oA.prev_action = att_prev;
        oA.budget2 = att_budget2;
        oA.lock = att_lock;
        oA.beta = (att_rep_total > 0) ? (double(att_rep_bak) / double(att_rep_total)) : 0.0;
        oA.beta_bin = cfg.beta_feedback ? quantize_beta(oA.beta, cfg.beta_bins) : 0;
        oA.mask = compute_att_mask(cfg, 0.5 * t, att_prev, att_budget2, att_lock);
        res.last_beta = oA.beta;
        att_rep_total = 0;
        att_rep_bak = 0;

        // Simultaneous policy invocation
        const int d_act = def_policy(n, static_cast<const DefObs&>(oD));
        const int a_act = att_policy(n, static_cast<const AttObs&>(oA));

        if (d_act < 0 || d_act >= cfg.num_def_actions() || !(oD.mask & (1 << d_act))) {
            throw std::logic_error("infeasible defender action");
        }
        if (a_act < 0 || a_act >= cfg.num_att_actions() || !(oA.mask & (1 << a_act))) {
            throw std::logic_error("infeasible attacker action");
        }

        if (d_act > 0) {
            const int j = (d_act - 1) / 2;
            const int m = (d_act - 1) % 2 + 1;
            const double f_tick = double(t) + double(step) * (m == 1 ? 0.125 : 1.125);
            job = {j, 0, n, m, f_tick, f_tick + 1.0, links[j].log.stat(t, m)};
            if (!cfg.infinite_tokens) tokens -= (m == 1 ? 1 : 3);
            res.def_actions++;
            if (m == 1) res.def_S++; else res.def_L++;
        }

        if (a_act > 0) res.att_actions++;
        update_att_state(cfg, a_act, att_prev, att_budget2, att_lock);
        active_att = a_act;
    }

    // Step 7: Terminal settlement at t = H (60 s)
    res.att_used_budget2 = cfg.att_budget2 - att_budget2;
    for (int i = 0; i <= cfg.M; ++i) {
        res.completion[i] = std::min(60.0, tr[i].C);
        res.J += res.completion[i];
        if (tr[i].C > 60.0) res.unfinished++;
    }
    return res;
}

// Baseline idle trajectory J^0(omega): both players always idle under the same random field.
inline EpisodeResult simulate_baseline(const Config& cfg, U64 field_key) {
    auto idle_d = [](int, const DefObs&) noexcept { return 0; };
    auto idle_a = [](int, const AttObs&) noexcept { return 0; };
    return simulate(cfg, field_key, idle_d, idle_a);
}

} // namespace cbtc
