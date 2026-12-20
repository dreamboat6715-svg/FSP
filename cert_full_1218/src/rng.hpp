#pragma once
// Deterministic keyed random field (SplitMix64) and lightweight PRNGs.
// Physical events are indexed by (mechanism, link, stable_event_id) so paired
// trajectories share exogenous realizations without sequence misalignment.

#include <cstdint>
#include <numeric>
#include <cassert>

namespace cbtc {

using U64 = std::uint64_t;
using U32 = std::uint32_t;

inline U64 splitmix64(U64 x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline U64 make_key(int stream, int seed, U64 idx, int sub = 0) noexcept {
    return splitmix64((U64(stream & 0xFF) << 56) ^
                      (U64(seed & 0xFFFF) << 40) ^
                      (U64(sub & 0xFF) << 32) ^
                      idx);
}

inline double u01(U64 x) noexcept {
    return double(splitmix64(x) >> 11) * 0x1.0p-53;
}

// Exogenous random field indexed by (mechanism, link, event_index).
inline double field_u01(U64 field_key, int mechanism, int link, int index) noexcept {
    const U64 id = U64(mechanism) * 4096ULL + U64(link) * 512ULL + U64(index);
    U64 x = field_key + (id + 1ULL) * 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return double((x ^ (x >> 31)) >> 11) * 0x1.0p-53;
}

struct FastRNG {
    U64 state;
    explicit FastRNG(U64 seed = 1ULL) noexcept : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline U64 next_u64() noexcept {
        state += 0x9e3779b97f4a7c15ULL;
        U64 x = state;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }
    inline double uniform01() noexcept {
        return double(next_u64() >> 11) * 0x1.0p-53;
    }
    inline int choice(int n) noexcept {
        return int(uniform01() * n);
    }
};

inline int uniform_from_mask(int mask, double u) noexcept {
    assert(mask > 0);
    int cnt = __builtin_popcount(unsigned(mask));
    int k = int(u * cnt);
    if (k >= cnt) k = cnt - 1;
    unsigned m = unsigned(mask);
    while (k-- > 0) m &= m - 1U;
    return __builtin_ctz(m);
}

inline int draw_categorical(const double* w, int n, double u) noexcept {
    double total = 0.0;
    for (int i = 0; i < n; ++i) total += w[i];
    assert(total > 0.0);
    double r = u * total;
    int last_pos = 0;
    for (int i = 0; i < n; ++i) {
        if (w[i] > 0.0) last_pos = i;
        r -= w[i];
        if (r < 0.0) return i;
    }
    return last_pos;
}

inline int draw_counts(const int* c, int n, double u) noexcept {
    long long total = 0;
    for (int i = 0; i < n; ++i) total += c[i];
    assert(total > 0);
    double r = u * double(total);
    int last_pos = 0;
    for (int i = 0; i < n; ++i) {
        if (c[i] > 0) last_pos = i;
        r -= double(c[i]);
        if (r < 0.0) return i;
    }
    return last_pos;
}

} // namespace cbtc
