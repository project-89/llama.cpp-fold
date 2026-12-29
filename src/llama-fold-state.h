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
#include <cmath>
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

// ----------------------------------------------------------------------------
// 3-bit KIVI group-64 bit-packed host cold archive helpers (v0.8 / v1.1 port)
// Matches coherence_llm/memory/quant.py bitpack_last_dim(..., 3) bit-for-bit:
//   8 x 3-bit unsigned codes [0..7] packed LSB-first into 3 contiguous uint8
//   bytes (24-bit triplet), plus per-group FP16 (min, scale) -> ~3.5 bits/elem
//   (~4.57x smaller host RAM than FP16 retention with O(1) row random access).
// ----------------------------------------------------------------------------
static inline void llama_fold_pack_q3_row(
        const float * src,
        size_t        row_n,
        uint32_t      group_sz,
        uint8_t     * dst_q3,
        uint16_t    * dst_min,
        uint16_t    * dst_scale) {
    const size_t n_groups = (row_n + group_sz - 1) / group_sz;
    const size_t n_trip   = (row_n + 7) / 8;
    std::vector<uint8_t> codes(n_trip * 8, 0u);

    for (size_t g = 0; g < n_groups; ++g) {
        const size_t i0 = g * group_sz;
        const size_t i1 = std::min(row_n, i0 + group_sz);
        float lo = src[i0], hi = src[i0];
        for (size_t i = i0 + 1; i < i1; ++i) {
            if (src[i] < lo) lo = src[i];
            if (src[i] > hi) hi = src[i];
        }
        const float sc_raw = std::max(hi - lo, 1e-8f) / 7.0f;
        const uint16_t h_min = llama_fold_f32_to_f16(lo);
        const uint16_t h_sc  = llama_fold_f32_to_f16(sc_raw);
        dst_min[g]   = h_min;
        dst_scale[g] = h_sc;

        const float lo_q = llama_fold_f16_to_f32(h_min);
        const float sc_q = std::max(llama_fold_f16_to_f32(h_sc), 1e-7f);
        const float inv  = 1.0f / sc_q;
        for (size_t i = i0; i < i1; ++i) {
            int q = (int) std::lround((src[i] - lo_q) * inv);
            if (q < 0) q = 0;
            if (q > 7) q = 7;
            codes[i] = (uint8_t) q;
        }
    }

    for (size_t t = 0; t < n_trip; ++t) {
        const uint8_t * c = codes.data() + t * 8;
        const uint32_t v = ((uint32_t) c[0])
                         | ((uint32_t) c[1] <<  3)
                         | ((uint32_t) c[2] <<  6)
                         | ((uint32_t) c[3] <<  9)
                         | ((uint32_t) c[4] << 12)
                         | ((uint32_t) c[5] << 15)
                         | ((uint32_t) c[6] << 18)
                         | ((uint32_t) c[7] << 21);
        dst_q3[t * 3 + 0] = (uint8_t) ( v        & 0xFFu);
        dst_q3[t * 3 + 1] = (uint8_t) ((v >>  8) & 0xFFu);
        dst_q3[t * 3 + 2] = (uint8_t) ((v >> 16) & 0xFFu);
    }
}

static inline void llama_fold_unpack_q3_row(
        const uint8_t  * src_q3,
        const uint16_t * src_min,
        const uint16_t * src_scale,
        size_t           row_n,
        uint32_t         group_sz,
        float          * dst) {
    const size_t n_trip = (row_n + 7) / 8;
    for (size_t t = 0; t < n_trip; ++t) {
        const uint8_t * p = src_q3 + t * 3;
        const uint32_t v = ((uint32_t) p[0])
                         | ((uint32_t) p[1] <<  8)
                         | ((uint32_t) p[2] << 16);
        const size_t base = t * 8;
        const size_t lim  = std::min<size_t>(8, row_n - base);
        for (size_t u = 0; u < lim; ++u) {
            const size_t idx = base + u;
            const size_t g   = idx / group_sz;
            const float lo_q = llama_fold_f16_to_f32(src_min[g]);
            const float sc_q = llama_fold_f16_to_f32(src_scale[g]);
            const uint32_t q = (v >> (u * 3)) & 7u;
            dst[idx] = lo_q + (float) q * sc_q;
        }
    }
}

// Analytical U(1) RoPE infrared (IR) dimension selector (port of
// coherence_llm/model_adapter.py:compute_rope_ir_mask).
// Rotary plane m with frequency theta_m survives block-B averaging when
// theta_m * (B - 1) < pi / 2. Unrotated partial-RoPE (NoPE) dims are always IR.
static inline std::vector<uint32_t> llama_fold_compute_ir_dims(
        uint32_t      head_dim,
        uint32_t      n_rot,
        float         rope_freq_base,
        float         rope_freq_scale = 1.0f,
        uint32_t      block_size      = 32,
        const float * freq_factors    = nullptr) {
    std::vector<uint8_t> mask(head_dim, 1u);
    const uint32_t rot = std::min(head_dim, n_rot);
    const uint32_t n_pairs = rot / 2;
    const double base  = (rope_freq_base > 0.0f) ? (double) rope_freq_base : 10000.0;
    const double scale = (rope_freq_scale > 0.0f) ? (double) rope_freq_scale : 1.0;
    const double span  = (double) std::max<uint32_t>(block_size > 1 ? block_size - 1 : 1, 1u);
    const double pi_2  = 1.5707963267948966;

    for (uint32_t m = 0; m < n_pairs; ++m) {
        const double f = (freq_factors != nullptr && freq_factors[m] > 0.0f) ? (double) freq_factors[m] : 1.0;
        const double inv_freq = (scale / f) * std::pow(base, -2.0 * (double) m / (double) rot);
        const uint8_t is_ir = (inv_freq * span < pi_2) ? 1u : 0u;
        mask[m] = is_ir;
        mask[m + n_pairs] = is_ir;
    }

    std::vector<uint32_t> ir_dims;
    ir_dims.reserve(head_dim);
    for (uint32_t c = 0; c < head_dim; ++c) {
        if (mask[c]) {
            ir_dims.push_back(c);
        }
    }
    if (ir_dims.empty()) {
        for (uint32_t c = 0; c < head_dim; ++c) {
            ir_dims.push_back(c);
        }
    }
    return ir_dims;
}

// Content-frame RoPE position re-basing helper: maps distant unfolded tokens
// into a monotonic, strictly causal coordinate band [sink_guard, window_lo)
// right beneath the active sliding window so relative RoPE distance stays
// in-distribution (< n_ctx_train) even at 4x+ native context lengths.
static inline double llama_fold_rebase_pos(
        double   raw_pos,
        double   window_lo,
        uint32_t sink_guard,
        uint32_t slot_rank,
        uint32_t total_unfolded) {
    if (total_unfolded == 0 || window_lo <= (double) sink_guard + 1.0) {
        return raw_pos;
    }
    const double lo = (double) sink_guard;
    const double hi = window_lo - 1.0;
    const double base = std::max(lo, window_lo - (double) total_unfolded);
    const double eff  = base + (double) slot_rank;
    return std::min(eff, hi);
}

// Global multi-fire active-set re-basing planner: given ALL currently active
// unfolded slots (slot_idx, raw_pos), sorts by ascending raw_pos and assigns
// globally collision-free, order-preserving virtual positions strictly inside
// [sink_guard, window_lo). Returns parallel vector of (slot_idx, target_eff_pos).
static inline std::vector<std::pair<size_t, double>> llama_fold_plan_active_rebase(
        const std::vector<std::pair<size_t, double>> & active_slots,
        double                                         window_lo,
        uint32_t                                       sink_guard,
        uint32_t                                       unfold_cap) {
    std::vector<std::pair<size_t, double>> ordered = active_slots;
    std::stable_sort(ordered.begin(), ordered.end(),
            [](const auto & a, const auto & b) { return a.second < b.second; });
    const uint32_t n_act = (uint32_t) ordered.size();
    bool any_distant = false;
    const double dist_thresh = window_lo - (double) unfold_cap;
    if (window_lo > (double) sink_guard + (double) unfold_cap) {
        for (const auto & p : ordered) {
            if (p.second < dist_thresh) {
                any_distant = true;
                break;
            }
        }
    }
    std::vector<std::pair<size_t, double>> plan;
    plan.reserve(ordered.size());
    for (uint32_t rank = 0; rank < n_act; ++rank) {
        const double raw_p = ordered[rank].second;
        const double eff_p = any_distant
                ? llama_fold_rebase_pos(raw_p, window_lo, sink_guard, rank, n_act)
                : raw_p;
        plan.push_back({ordered[rank].first, eff_p});
    }
    return plan;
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

    // ---- unfold retained store (U0 + v1.1 KIVI-3) --------------------------
    // every evicted token's CONTENT-FRAME (k, v, pos) is copied here,
    // eviction-ordered (== position-ordered): retained row i is the i-th
    // evicted token. Additive host-side copy — bins are unchanged.
    // Default (retain_kivi3 == false): FP16 K/V (exact backward compat).
    // Opt-in  (retain_kivi3 == true):  3-bit KIVI group-64 bit-packed K/V
    // (~4.57x smaller host RAM, O(1) single-row decode).
    bool retain       = false;
    bool retain_kivi3 = false;
    std::vector<uint16_t> ret_k;   // [M * n_kv * d] f16 (when !retain_kivi3)
    std::vector<uint16_t> ret_v;   // [M * n_kv * d] f16 (when !retain_kivi3)
    std::vector<uint8_t>  ret_k_q3;
    std::vector<uint8_t>  ret_v_q3;
    std::vector<uint16_t> ret_k_min;
    std::vector<uint16_t> ret_k_scale;
    std::vector<uint16_t> ret_v_min;
    std::vector<uint16_t> ret_v_scale;
    std::vector<float>    ret_pos; // [M]

    uint32_t kivi3_group_size() const {
        return (d >= 64 && (d % 64 == 0)) ? 64u : std::max<uint32_t>(1u, d);
    }
    size_t kivi3_packed_row_bytes() const {
        const size_t row = (size_t) n_kv * d;
        return ((row + 7) / 8) * 3;
    }
    size_t kivi3_groups_per_row() const {
        const size_t row = (size_t) n_kv * d;
        const size_t g   = kivi3_group_size();
        return (row + g - 1) / g;
    }

    size_t n_retained() const { return ret_pos.size(); }

    // decode retained content-frame key for row r (transparently handles FP16 & KIVI-3)
    void get_retained_k(size_t r, std::vector<float> & k_out) const {
        const size_t row = (size_t) n_kv * d;
        k_out.resize(row);
        if (retain_kivi3) {
            const uint32_t gsz = kivi3_group_size();
            const size_t pb = kivi3_packed_row_bytes();
            const size_t ng = kivi3_groups_per_row();
            llama_fold_unpack_q3_row(
                    ret_k_q3.data() + r * pb,
                    ret_k_min.data() + r * ng,
                    ret_k_scale.data() + r * ng,
                    row, gsz, k_out.data());
        } else {
            const uint16_t * ks = ret_k.data() + r * row;
            for (size_t i = 0; i < row; ++i) {
                k_out[i] = llama_fold_f16_to_f32(ks[i]);
            }
        }
    }

    // decode retained content-frame (K, V) for row r
    void get_retained_kv(size_t r, std::vector<float> & k_out, std::vector<float> & v_out) const {
        const size_t row = (size_t) n_kv * d;
        k_out.resize(row);
        v_out.resize(row);
        if (retain_kivi3) {
            const uint32_t gsz = kivi3_group_size();
            const size_t pb = kivi3_packed_row_bytes();
            const size_t ng = kivi3_groups_per_row();
            llama_fold_unpack_q3_row(
                    ret_k_q3.data() + r * pb,
                    ret_k_min.data() + r * ng,
                    ret_k_scale.data() + r * ng,
                    row, gsz, k_out.data());
            llama_fold_unpack_q3_row(
                    ret_v_q3.data() + r * pb,
                    ret_v_min.data() + r * ng,
                    ret_v_scale.data() + r * ng,
                    row, gsz, v_out.data());
        } else {
            const uint16_t * ks = ret_k.data() + r * row;
            const uint16_t * vs = ret_v.data() + r * row;
            for (size_t i = 0; i < row; ++i) {
                k_out[i] = llama_fold_f16_to_f32(ks[i]);
                v_out[i] = llama_fold_f16_to_f32(vs[i]);
            }
        }
    }

    // bytes of the retained store (FP16 or KIVI-3 packed K + V, pos f32)
    size_t retained_bytes() const {
        return ret_k.size()*sizeof(uint16_t) + ret_v.size()*sizeof(uint16_t)
             + ret_k_q3.size() + ret_v_q3.size()
             + (ret_k_min.size() + ret_k_scale.size() + ret_v_min.size() + ret_v_scale.size())*sizeof(uint16_t)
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

        // U0 / v1.1: retain evicted content-frame row (FP16 or 3-bit KIVI),
        // eviction-ordered. Additive — the bin fold below is unchanged.
        if (retain) {
            const size_t row = (size_t) n_kv * d;
            if (retain_kivi3) {
                const uint32_t gsz = kivi3_group_size();
                const size_t pb = kivi3_packed_row_bytes();
                const size_t ng = kivi3_groups_per_row();
                const size_t idx = ret_pos.size();
                ret_k_q3.resize((idx + 1) * pb);
                ret_v_q3.resize((idx + 1) * pb);
                ret_k_min.resize((idx + 1) * ng);
                ret_k_scale.resize((idx + 1) * ng);
                ret_v_min.resize((idx + 1) * ng);
                ret_v_scale.resize((idx + 1) * ng);
                llama_fold_pack_q3_row(
                        t.k.data(), row, gsz,
                        ret_k_q3.data() + idx * pb,
                        ret_k_min.data() + idx * ng,
                        ret_k_scale.data() + idx * ng);
                llama_fold_pack_q3_row(
                        t.v.data(), row, gsz,
                        ret_v_q3.data() + idx * pb,
                        ret_v_min.data() + idx * ng,
                        ret_v_scale.data() + idx * ng);
            } else {
                const size_t off = ret_pos.size() * row;
                ret_k.resize(off + row);
                ret_v.resize(off + row);
                for (size_t i = 0; i < row; ++i) {
                    ret_k[off + i] = llama_fold_f32_to_f16(t.k[i]);
                    ret_v[off + i] = llama_fold_f32_to_f16(t.v[i]);
                }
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

// ----------------------------------------------------------------------------
// Per-block (B=32) 4-bit Clean Pre-RoPE IR Centroid Radar Index (v0.8 / v1.1)
// Compresses the host unfold key index by ~64-128x vs per-token FP32 `kr` and
// scans M/B block centroids instead of M full-dim tokens (~32x faster scan).
// ----------------------------------------------------------------------------
struct llama_fold_ir_block_radar {
    uint32_t block_size = 32;
    uint32_t n_kv       = 0;
    uint32_t d_ir       = 0;
    size_t   n_rows_synced  = 0;
    size_t   n_full_blocks  = 0;
    size_t   n_valid_blocks = 0;

    std::vector<uint32_t> ir_dims;
    // Raw uncentered FP16 block centroids [n_blocks * n_kv * d_ir] (for causal unit-centering)
    std::vector<uint16_t> raw_f16;
    std::vector<double>   bath_sum;         // [n_kv * d_ir] causal sum over full blocks
    // 4-bit packed unit-centered normalized centroids [n_blocks * n_kv * ceil(d_ir/2)] + FP16 scale
    std::vector<uint8_t>  q4_data;
    std::vector<uint16_t> q4_scales;        // [n_blocks * n_kv]
    std::vector<int64_t>  block_center_row; // [n_blocks]
    std::vector<float>    block_center_pos; // [n_blocks]

    size_t n_blocks() const { return block_center_row.size(); }

    size_t packed_head_bytes() const { return (d_ir + 1) / 2; }

    size_t bytes() const {
        return raw_f16.size() * sizeof(uint16_t)
             + bath_sum.size() * sizeof(double)
             + q4_data.size()
             + q4_scales.size() * sizeof(uint16_t)
             + block_center_row.size() * sizeof(int64_t)
             + block_center_pos.size() * sizeof(float);
    }

    void clear() {
        n_rows_synced  = 0;
        n_full_blocks  = 0;
        n_valid_blocks = 0;
        raw_f16.clear();
        bath_sum.clear();
        q4_data.clear();
        q4_scales.clear();
        block_center_row.clear();
        block_center_pos.clear();
    }

    // Rebuild 4-bit unit-centered packed centroids from raw_f16 + bath_sum
    void repacked_centered_q4() {
        const size_t nb = n_blocks();
        const size_t pb = packed_head_bytes();
        const size_t row_ir = (size_t) n_kv * d_ir;
        q4_data.assign(nb * n_kv * pb, 0u);
        q4_scales.assign(nb * n_kv, 0u);
        if (nb == 0 || row_ir == 0) {
            return;
        }
        const double inv_nb = 1.0 / (double) std::max<size_t>(1, n_valid_blocks);
        std::vector<float> tmp(d_ir);
        for (size_t b = 0; b < nb; ++b) {
            if (block_center_row[b] < 0) {
                continue;
            }
            for (uint32_t h = 0; h < n_kv; ++h) {
                const uint16_t * src = raw_f16.data() + (b * n_kv + h) * d_ir;
                const double   * bsm = bath_sum.data() + (size_t) h * d_ir;
                double nrm2 = 0.0;
                for (uint32_t c = 0; c < d_ir; ++c) {
                    const float mu = (n_valid_blocks > 1) ? (float) (bsm[c] * inv_nb) : 0.0f;
                    const float v  = llama_fold_f16_to_f32(src[c]) - mu;
                    tmp[c] = v;
                    nrm2 += (double) v * v;
                }
                const float inv_nrm = (nrm2 > 1e-18) ? (float) (1.0 / std::sqrt(nrm2)) : 0.0f;
                float amax = 0.0f;
                for (uint32_t c = 0; c < d_ir; ++c) {
                    tmp[c] *= inv_nrm;
                    const float a = std::fabs(tmp[c]);
                    if (a > amax) amax = a;
                }
                const float sc_raw = std::max(amax, 1e-8f) / 7.0f;
                const uint16_t h_sc = llama_fold_f32_to_f16(sc_raw);
                q4_scales[b * n_kv + h] = h_sc;
                const float sc_q = std::max(llama_fold_f16_to_f32(h_sc), 1e-7f);
                const float inv_sc = 1.0f / sc_q;
                uint8_t * dst = q4_data.data() + (b * n_kv + h) * pb;
                for (uint32_t c = 0; c < d_ir; c += 2) {
                    int q0 = (int) std::lround(tmp[c] * inv_sc) + 7;
                    q0 = std::max(0, std::min(14, q0));
                    int q1 = 7;
                    if (c + 1 < d_ir) {
                        q1 = (int) std::lround(tmp[c + 1] * inv_sc) + 7;
                        q1 = std::max(0, std::min(14, q1));
                    }
                    dst[c >> 1] = (uint8_t) ((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
                }
            }
        }
    }

    // Incrementally sync block centroids from retained content-frame keys
    void sync_from_state(
            const llama_fold_layer_state & st,
            const std::vector<uint32_t>  & ir_dims_in,
            uint32_t                       sink_guard = 4,
            uint32_t                       blk_sz     = 32) {
        if (ir_dims.empty() || n_kv != st.n_kv || block_size != blk_sz) {
            clear();
            ir_dims    = ir_dims_in;
            n_kv       = st.n_kv;
            d_ir       = (uint32_t) ir_dims.size();
            block_size = std::max<uint32_t>(1u, blk_sz);
            bath_sum.assign((size_t) n_kv * d_ir, 0.0);
        }
        const size_t M = st.n_retained();
        if (M == 0 || M == n_rows_synced) {
            return;
        }
        // Drop any previous partial trailing block before appending new rows
        const size_t row_ir = (size_t) n_kv * d_ir;
        if (block_center_row.size() > n_full_blocks) {
            // Undo partial block's bath contribution
            if (block_center_row[n_full_blocks] >= 0) {
                const uint16_t * old_p = raw_f16.data() + n_full_blocks * row_ir;
                for (size_t j = 0; j < row_ir; ++j) {
                    bath_sum[j] -= (double) llama_fold_f16_to_f32(old_p[j]);
                }
                if (n_valid_blocks > 0) n_valid_blocks--;
            }
            raw_f16.resize(n_full_blocks * row_ir);
            block_center_row.resize(n_full_blocks);
            block_center_pos.resize(n_full_blocks);
        }

        const size_t total_blocks = (M + block_size - 1) / block_size;
        std::vector<float> kf;
        std::vector<double> acc(row_ir, 0.0);

        for (size_t b = n_full_blocks; b < total_blocks; ++b) {
            const size_t r0 = b * block_size;
            const size_t r1 = std::min(M, r0 + block_size);
            std::fill(acc.begin(), acc.end(), 0.0);
            size_t cnt = 0;
            int64_t mid_row = -1;
            double  sum_pos = 0.0;
            for (size_t r = r0; r < r1; ++r) {
                if (st.ret_pos[r] < (float) sink_guard) {
                    continue;
                }
                st.get_retained_k(r, kf);
                for (uint32_t h = 0; h < n_kv; ++h) {
                    const float * kh = kf.data() + (size_t) h * st.d;
                    double * ah = acc.data() + (size_t) h * d_ir;
                    for (uint32_t c = 0; c < d_ir; ++c) {
                        ah[c] += (double) kh[ir_dims[c]];
                    }
                }
                if (mid_row < 0 || r == r0 + (r1 - r0) / 2) {
                    mid_row = (int64_t) r;
                }
                sum_pos += (double) st.ret_pos[r];
                cnt++;
            }
            const size_t out_off = raw_f16.size();
            raw_f16.resize(out_off + row_ir);
            if (cnt > 0) {
                const double inv_c = 1.0 / (double) cnt;
                for (size_t j = 0; j < row_ir; ++j) {
                    const float mv = (float) (acc[j] * inv_c);
                    const uint16_t hv = llama_fold_f32_to_f16(mv);
                    raw_f16[out_off + j] = hv;
                    bath_sum[j] += (double) llama_fold_f16_to_f32(hv);
                }
                block_center_row.push_back(mid_row);
                block_center_pos.push_back((float) (sum_pos * inv_c));
                n_valid_blocks++;
            } else {
                for (size_t j = 0; j < row_ir; ++j) raw_f16[out_off + j] = 0u;
                block_center_row.push_back(-1);
                block_center_pos.push_back(-1.0f);
            }
            if (r1 - r0 == block_size) {
                n_full_blocks = b + 1;
            }
        }
        n_rows_synced = M;
        repacked_centered_q4();
    }

    // Score a query [n_head * d] against compact 4-bit IR block centroids, with
    // optional O(B) exact within-block token refinement when `st_refine != nullptr`.
    // Returns true if a valid eligible block hit was found.
    bool score_query(
            const float                  * q_all,
            uint32_t                       n_head,
            uint32_t                       d,
            const std::vector<double>    & excl_pos,
            double                         excl_radius,
            float                        & out_score,
            int64_t                      & out_row,
            double                       & out_pos,
            float                        & out_mean,
            float                        & out_sd,
            float                        & out_second,
            int64_t                      & out_n_elig,
            const llama_fold_layer_state * st_refine = nullptr,
            uint32_t                       sink_guard = 4) const {
        out_score  = -1.0f;
        out_row    = -1;
        out_pos    = -1.0;
        out_mean   = 0.0f;
        out_sd     = 0.0f;
        out_second = -1.0f;
        out_n_elig = 0;

        const size_t nb = n_blocks();
        if (nb == 0 || n_kv == 0 || d_ir == 0 || n_head == 0 || (n_head % n_kv) != 0) {
            return false;
        }
        const uint32_t n_groups = n_head / n_kv;
        const size_t pb = packed_head_bytes();
        const double blk_excl_r = std::max(excl_radius, 0.5 * (double) block_size + 0.5);

        // Extract and L2-normalize query IR subspace per head
        std::vector<float> q_ir((size_t) n_head * d_ir);
        for (uint32_t h = 0; h < n_head; ++h) {
            const float * qs = q_all + (size_t) h * d;
            float       * qo = q_ir.data() + (size_t) h * d_ir;
            double nrm2 = 0.0;
            for (uint32_t c = 0; c < d_ir; ++c) {
                const float v = qs[ir_dims[c]];
                qo[c] = v;
                nrm2 += (double) v * v;
            }
            const float inv = (nrm2 > 1e-18) ? (float) (1.0 / std::sqrt(nrm2)) : 0.0f;
            for (uint32_t c = 0; c < d_ir; ++c) qo[c] *= inv;
        }

        auto is_excl = [&](float p) {
            for (double ep : excl_pos) {
                if (std::abs((double) p - ep) <= blk_excl_r) return true;
            }
            return false;
        };

        std::vector<float> blk_best(nb, -2.0f);
        size_t best_b = SIZE_MAX;
        for (size_t b = 0; b < nb; ++b) {
            if (block_center_row[b] < 0 || is_excl(block_center_pos[b])) {
                continue;
            }
            float bmax = -2.0f;
            for (uint32_t h = 0; h < n_head; ++h) {
                const uint32_t g = h / n_groups;
                const uint8_t * qp = q4_data.data() + (b * n_kv + g) * pb;
                const float sc = llama_fold_f16_to_f32(q4_scales[b * n_kv + g]);
                const float * qh = q_ir.data() + (size_t) h * d_ir;
                float dot = 0.0f;
                for (uint32_t c = 0; c < d_ir; c += 2) {
                    const uint8_t byte = qp[c >> 1];
                    const float k0 = (float) ((int) (byte & 0x0Fu) - 7);
                    dot += k0 * qh[c];
                    if (c + 1 < d_ir) {
                        const float k1 = (float) ((int) ((byte >> 4) & 0x0Fu) - 7);
                        dot += k1 * qh[c + 1];
                    }
                }
                dot *= sc;
                if (dot > bmax) bmax = dot;
            }
            blk_best[b] = bmax;
            if (bmax > out_score) {
                out_score = bmax;
                best_b    = b;
                out_row   = block_center_row[b];
                out_pos   = (double) block_center_pos[b];
            }
        }

        if (best_b == SIZE_MAX) {
            return false;
        }

        // Compute block-level distribution BEFORE fine token pinpointing
        const double win_blk_pos = out_pos;
        double sum = 0.0, sum2 = 0.0;
        int64_t n = 0;
        float second = -1.0f;
        for (size_t b = 0; b < nb; ++b) {
            if (blk_best[b] < -1.5f) continue;
            sum  += blk_best[b];
            sum2 += (double) blk_best[b] * blk_best[b];
            n++;
            if (std::abs((double) block_center_pos[b] - win_blk_pos) <= blk_excl_r) continue;
            if (blk_best[b] > second) second = blk_best[b];
        }
        out_n_elig = n;
        out_second = second;
        if (n > 0) {
            const double m = sum / (double) n;
            out_mean = (float) m;
            out_sd   = (float) std::sqrt(std::max(0.0, sum2 / (double) n - m * m));
        }

        // Stage 2: O(block_size) exact within-block token refinement so even
        // narrow unfold spans (span < block_size/2) center directly on the match!
        if (st_refine != nullptr && st_refine->n_retained() > 0) {
            const size_t r0 = best_b * block_size;
            const size_t r1 = std::min(st_refine->n_retained(), r0 + block_size);
            const double inv_nb = 1.0 / (double) std::max<size_t>(1, n_valid_blocks);
            std::vector<float> kf;
            float best_tok_s = -2.0f;
            int64_t best_tok_r = out_row;
            double best_tok_p = out_pos;
            for (size_t r = r0; r < r1; ++r) {
                if (st_refine->ret_pos[r] < (float) sink_guard) continue;
                st_refine->get_retained_k(r, kf);
                for (uint32_t h = 0; h < n_head; ++h) {
                    const uint32_t g = h / n_groups;
                    const float  * kh  = kf.data() + (size_t) g * d;
                    const double * bsm = bath_sum.data() + (size_t) g * d_ir;
                    const float  * qh  = q_ir.data() + (size_t) h * d_ir;
                    double dot = 0.0, nrm2 = 0.0;
                    for (uint32_t c = 0; c < d_ir; ++c) {
                        const float mu = (n_valid_blocks > 1) ? (float) (bsm[c] * inv_nb) : 0.0f;
                        const float v  = kh[ir_dims[c]] - mu;
                        dot  += (double) v * qh[c];
                        nrm2 += (double) v * v;
                    }
                    const float cs = (nrm2 > 1e-18) ? (float) (dot / std::sqrt(nrm2)) : -2.0f;
                    if (cs > best_tok_s) {
                        best_tok_s = cs;
                        best_tok_r = (int64_t) r;
                        best_tok_p = (double) st_refine->ret_pos[r];
                    }
                }
            }
            out_row = best_tok_r;
            out_pos = best_tok_p;
        }
        return true;
    }
};
