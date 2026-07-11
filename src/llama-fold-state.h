#pragma once

// CLR fold-KV: host-side monoid fold state (the O(log T) geometric fold).
//
// Direct port of the verified Python reference:
//   coherence-lattice-compression/clr_runtime/fold_kv/fold_cache.py
//
// - Recent tokens are kept EXACT in a sliding window (shadow ring, content
//   frame f32 — the pre-RoPE, pre-RR K and the normalized V).
// - Older tokens are folded into octave-aged summary BINS holding MONOID
//   moment sums: mass, sum_k, sum_v, sum_pos (+ sum_k2 diagonal 2nd moment
//   for the c3l rung). Merging two bins is elementwise ADDITION.
// - Aging is a BINARY-COUNTER (log-structured merge): each evicted token is
//   pushed as a level-0 bin; while the two youngest bins share a level they
//   merge into the next level. After M evictions the number of bins equals
//   popcount(M) <= floor(log2 M) + 1.
//
// This header is deliberately free of llama/ggml includes so that the unit
// test (tests/test-fold-state.cpp) can use it standalone.

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <deque>
#include <vector>

// minimal IEEE fp32<->fp16 (host-side, ggml-free — this header is standalone).
// used only for the unfold retained-key store (an approximate cosine index),
// so subnormal flush / round-toward-zero is harmless.
static inline uint16_t llama_fold_f32_to_f16(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((x >> 23) & 0xffu) - 112;
    const uint32_t man = x & 0x7fffffu;
    if (exp <= 0)      { return (uint16_t) sign; }
    if (exp >= 0x1f)   { return (uint16_t) (sign | 0x7c00u); }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (man >> 13));
}
static inline float llama_fold_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t man  = h & 0x3ffu;
    uint32_t f;
    if      (exp == 0)    { f = sign; }
    else if (exp == 0x1f) { f = sign | 0x7f800000u | (man << 13); }
    else                  { f = sign | ((exp + 112u) << 23) | (man << 13); }
    float out; std::memcpy(&out, &f, 4); return out;
}

// one summary bin: monoid moments over a contiguous span of folded tokens
struct llama_fold_bin {
    int32_t level = 0;
    int64_t mass  = 0;
    double  sum_pos = 0.0;

    // position span covered by this bin (additive under LSM merge — spans are
    // contiguous). Used by the unfold monoid-subtract to locate a row's bin.
    double  pos_lo = 0.0;
    double  pos_hi = 0.0;

    std::vector<float> sum_k;  // [n_kv * d]
    std::vector<float> sum_v;  // [n_kv * d]
    std::vector<float> sum_k2; // [n_kv * d] Σ k∘k (c3l rung only, empty otherwise)

    void merge(const llama_fold_bin & other) {
        // assert(level == other.level) — enforced by the caller's LSM loop
        mass    += other.mass;
        sum_pos += other.sum_pos;
        pos_lo   = std::min(pos_lo, other.pos_lo);
        pos_hi   = std::max(pos_hi, other.pos_hi);
        for (size_t i = 0; i < sum_k.size(); ++i) {
            sum_k[i] += other.sum_k[i];
            sum_v[i] += other.sum_v[i];
        }
        for (size_t i = 0; i < sum_k2.size(); ++i) {
            sum_k2[i] += other.sum_k2[i];
        }
        level += 1;
    }
};

// one layer's fold state: shadow exact ring + summary bins
struct llama_fold_layer_state {
    uint32_t n_kv = 0; // number of KV heads
    uint32_t d    = 0; // head dim
    uint32_t exact_window = 0;
    bool     c3l = false; // track the diagonal 2nd moment

    // ---- unfold retained store (U0) ----------------------------------------
    // every evicted token's exact CONTENT-FRAME (k, v, pos) is ALSO copied here
    // (CPU f16 K/V, f32 pos), eviction-ordered (== position-ordered): retained
    // row i is the i-th evicted token. Additive host-side copy — bins are
    // unchanged. Feeds the host-side cosine key index (llama_kv_cache_fold).
    bool retain = false;
    std::vector<uint16_t> ret_k;   // [M * n_kv * d] f16
    std::vector<uint16_t> ret_v;   // [M * n_kv * d] f16
    std::vector<float>    ret_pos; // [M]

    size_t n_retained() const { return ret_pos.size(); }

    // bytes of the retained store (K + V f16, pos f32)
    size_t retained_bytes() const {
        return ret_k.size()*sizeof(uint16_t) + ret_v.size()*sizeof(uint16_t)
             + ret_pos.size()*sizeof(float);
    }

    struct token_entry {
        std::vector<float> k; // [n_kv * d] content-frame key
        std::vector<float> v; // [n_kv * d] value
        double pos = 0.0;
    };

    std::deque<token_entry> ring;      // exact window (oldest at front)
    std::vector<llama_fold_bin> bins;  // oldest -> newest
    uint64_t total_tokens = 0;
    uint64_t n_folded     = 0;

    // index of the first bin whose moments changed since the last upload
    // (evictions only ever touch the TAIL bin: the new level-0 bin is merged
    // repeatedly into the last surviving bin, all earlier bins are untouched)
    size_t bins_dirty_from = SIZE_MAX;

    void init(uint32_t n_kv_, uint32_t d_, uint32_t exact_window_, bool c3l_) {
        n_kv = n_kv_; d = d_; exact_window = exact_window_; c3l = c3l_;
    }

    // append one token (k, v each [n_kv * d]); evict to bins past the window
    void append(const float * k, const float * v, double pos) {
        append_raw(k, v, pos);
        while (ring.size() > exact_window) {
            evict_oldest();
        }
    }

    // append WITHOUT evicting (M2 decode path: eviction runs pre-graph in
    // fold_pre_ubatch, the post-graph capture commit only appends)
    void append_raw(const float * k, const float * v, double pos) {
        token_entry t;
        t.k.assign(k, k + (size_t) n_kv * d);
        t.v.assign(v, v + (size_t) n_kv * d);
        t.pos = pos;
        ring.push_back(std::move(t));
        total_tokens++;
    }

    size_t n_entries() const { return ring.size() + bins.size(); }

    void evict_oldest() {
        const token_entry & t = ring.front();

        // U0: retain the exact evicted content-frame row (f16 K/V, f32 pos),
        // eviction-ordered. Additive — the bin fold below is unchanged.
        if (retain) {
            const size_t row = (size_t) n_kv * d;
            const size_t off = ret_pos.size() * row;
            ret_k.resize(off + row);
            ret_v.resize(off + row);
            for (size_t i = 0; i < row; ++i) {
                ret_k[off + i] = llama_fold_f32_to_f16(t.k[i]);
                ret_v[off + i] = llama_fold_f32_to_f16(t.v[i]);
            }
            ret_pos.push_back((float) t.pos);
        }

        llama_fold_bin b;
        b.level   = 0;
        b.mass    = 1;
        b.sum_pos = t.pos;
        b.pos_lo  = t.pos;
        b.pos_hi  = t.pos;
        b.sum_k   = t.k;
        b.sum_v   = t.v;
        if (c3l) {
            b.sum_k2.resize(t.k.size());
            for (size_t i = 0; i < t.k.size(); ++i) {
                b.sum_k2[i] = t.k[i] * t.k[i];
            }
        }
        bins.push_back(std::move(b));
        n_folded++;

        // binary-counter merge on the youngest end
        while (bins.size() >= 2 && bins[bins.size() - 1].level == bins[bins.size() - 2].level) {
            llama_fold_bin younger = std::move(bins.back());
            bins.pop_back();
            bins.back().merge(younger);
        }

        bins_dirty_from = std::min(bins_dirty_from, bins.size() - 1);

        ring.pop_front();
    }
};
