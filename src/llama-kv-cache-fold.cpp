#include "llama-kv-cache-fold.h"

#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>

#ifdef LLAMA_FOLD_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

// TRIGGER-FIX (2026-07-22): forward declarations for the three env-gated
// unfold-trigger repairs (defined below near unfold_sink_guard). Needed because
// the cross-layer argmax callers appear earlier in the file than the helpers.
static bool     unfold_layer_allowed(int32_t il);
static float    unfold_contrast_key(const llama_kv_cache_fold::unfold_hit & h);
static uint32_t unfold_sink_guard();

static bool llama_fold_env_enabled(const char * name) {
    const char * v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return false;
    }
    if (v[0] == '0' && v[1] == '\0') {
        return false;
    }
    if ((v[0] == 'f' || v[0] == 'F') && (v[1] == 'a' || v[1] == 'A')) {
        return false;
    }
    if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F')) {
        return false;
    }
    return true;
}

llama_kv_cache_fold::llama_kv_cache_fold(
        const llama_model & model,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_pad,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
                 uint32_t   fold_exact_window,
                  int32_t   fold_rung,
                     bool   fold_unfold,
                    float   fold_unfold_tau,
                  int32_t   fold_unfold_span,
                    float   fold_rope_freq_base,
                    float   fold_rope_freq_scale) :
        llama_kv_cache(model, type_k, type_v, v_trans, offload, unified,
                       kv_size, n_seq_max, n_pad, n_swa, swa_type, filter, reuse),
        fold_exact_window(fold_exact_window),
        fold_rung(fold_rung),
        fold_unfold(fold_unfold),
        fold_unfold_tau(fold_unfold_tau),
        fold_unfold_span(fold_unfold_span),
        fold_rope_freq_base(fold_rope_freq_base),
        fold_rope_freq_scale(fold_rope_freq_scale) {
    GGML_ASSERT(n_seq_max == 1 && "fold-kv supports only a single sequence");

    if (fold_unfold) {
        LLAMA_LOG_INFO("%s: fold-KV: index-triggered UNFOLD active — retaining evicted exact rows (f16), tau = %.3f, span = +/-%d, cap = %u\n",
                __func__, (double) fold_unfold_tau, fold_unfold_span, FOLD_UNFOLD_CAP);
    }

    LLAMA_LOG_INFO("%s: fold-KV base cache: exact_window = %u, rung = %s, bins_max = 24 (M2: decode fold LIVE — bins feed attention)\n",
            __func__, fold_exact_window, fold_rung == 1 ? "c3l" : "floor");

    // CLR RR runtime verdict (design doc §8 residual check): the RR aux
    // inputs are per-cache — when clr_rr_enabled the base cache's rotation is
    // applied to q/k/v of every layer routed through the iswa build_attn, so
    // all 5 full-attention layers see the same RR. Stored base rows are then
    // RR(rope(k)) / RR(v); the fold's content-frame capture sidesteps both.
    LLAMA_LOG_INFO("%s: fold-KV: CLR RR on the base cache: %s (rr_seed = %u, n_embd_head_k = %u)\n",
            __func__,
            model.hparams.clr_rr_enabled ? "ENABLED — self_k_rot/self_v_rot/self_v_rot_inv non-null for all iswa layers" : "disabled — RR aux inputs null",
            model.hparams.clr_rr_seed, model.hparams.n_embd_head_k());
}

bool llama_kv_cache_fold::get_can_shift() const {
    return false;
}

void llama_kv_cache_fold::clear(bool data) {
    llama_kv_cache::clear(data);
    fold_layers.clear();
    unfold_idx.clear();
    unfold_slots.clear();
    unfold_n_fires = 0;
    unfold_n_steps = 0;
    fold_tokens_seen = 0;
    fold_last_logged = 0;
    bins_in_cells    = 0;
    bin_log_mass.clear();
    stock_mode = false;
    stock_round_min_pos = 0;
    // the retained store is wiped (fold_layers.clear() above) — any cached
    // (il, r) memo entries now refer to rows that no longer exist. Bumping
    // the epoch invalidates them lazily (checked on next unfold_memo_get)
    // rather than paying to clear every entry here.
    unfold_store_epoch++;
}

bool llama_kv_cache_fold::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // Only single-sequence seq 0 (or wildcard seq_id < 0) is tracked in fold_layers.
    if (seq_id >= 0 && seq_id != 0) {
        return llama_kv_cache::seq_rm(seq_id, p0, p1);
    }

    // Full-sequence wipe: clear both cache cells and host fold shadow cleanly.
    if (p0 <= 0 && p1 < 0) {
        clear(false);
        return true;
    }

    // Nothing captured yet -> delegate cleanly.
    if (fold_layers.empty()) {
        return llama_kv_cache::seq_rm(seq_id, p0, p1);
    }

    // Reject removal while transient stock-mode prefill is uncompacted.
    if (stock_mode) {
        LLAMA_LOG_WARN("%s: fold-kv: rejecting seq_rm(%d, %d, %d) during uncompacted stock mode\n",
                __func__, seq_id, p0, p1);
        return false;
    }

    const auto & st0 = fold_layers.begin()->second;
    if (st0.ring.empty()) {
        LLAMA_LOG_WARN("%s: fold-kv: rejecting seq_rm(%d, %d, %d) on empty ring with folded state\n",
                __func__, seq_id, p0, p1);
        return false;
    }

    const double ring_lo = st0.ring.front().pos;
    const double ring_hi = st0.ring.back().pos;

    // Range strictly past current tail -> safe no-op.
    if (p0 > (llama_pos) ring_hi && (p1 < 0 || p1 >= p0)) {
        return llama_kv_cache::seq_rm(seq_id, p0, p1);
    }

    // Only exact-ring suffix rollback ([p0, +inf) with p0 >= ring_lo) preserves
    // the folded monoid bins and ring-slot modulo invariant cleanly. Mid-sequence
    // holes or removals reaching into folded bins are rejected atomically.
    const bool is_suffix = (p1 < 0) || ((double) p1 > ring_hi);
    if (!is_suffix || (double) p0 < ring_lo) {
        LLAMA_LOG_WARN("%s: fold-kv: rejecting unsupported seq_rm(%d, %d, %d) (exact ring spans [%.0f, %.0f])\n",
                __func__, seq_id, p0, p1, ring_lo, ring_hi);
        return false;
    }

    if (!llama_kv_cache::seq_rm(seq_id, p0, p1)) {
        return false;
    }

    uint64_t removed_0 = 0;
    for (auto & [il, st] : fold_layers) {
        uint64_t removed = 0;
        while (!st.ring.empty() && st.ring.back().pos >= (double) p0) {
            st.ring.pop_back();
            removed++;
        }
        if (st.total_tokens >= removed) {
            st.total_tokens -= removed;
        } else {
            st.total_tokens = 0;
        }
        if (removed_0 == 0) {
            removed_0 = removed;
        }
    }
    if (fold_tokens_seen >= removed_0) {
        fold_tokens_seen -= removed_0;
    } else {
        fold_tokens_seen = 0;
    }

    return true;
}

void llama_kv_cache_fold::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    GGML_UNUSED(seq_id); GGML_UNUSED(p0); GGML_UNUSED(p1);
    if (shift == 0) {
        return;
    }
    GGML_ABORT("fold-kv: seq_add (position shift) is not supported");
}

void llama_kv_cache_fold::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    GGML_UNUSED(seq_id); GGML_UNUSED(p0); GGML_UNUSED(p1);
    if (d == 1) {
        return;
    }
    GGML_ABORT("fold-kv: seq_div is not supported");
}

void llama_kv_cache_fold::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    GGML_UNUSED(io); GGML_UNUSED(seq_id); GGML_UNUSED(flags);
    GGML_ABORT("fold-kv: state_write is not supported (fold state is host-side)");
}

void llama_kv_cache_fold::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    GGML_UNUSED(io); GGML_UNUSED(seq_id); GGML_UNUSED(flags);
    GGML_ABORT("fold-kv: state_read is not supported (fold state is host-side)");
}

void llama_kv_cache_fold::fold_commit(
        int32_t il,
        const float * k,
        const float * v,
        const llama_pos * pos,
        uint32_t n_tokens,
        uint32_t n_kv_heads,
        uint32_t head_dim) {
    auto & st = fold_layers[il];
    if (st.d == 0) {
        st.init(n_kv_heads, head_dim, fold_exact_window, fold_rung == 1);
        st.retain = fold_unfold;
        static const bool use_kivi3 = llama_fold_env_enabled("LLAMA_FOLD_RETAIN_KIVI3");
        st.retain_kivi3 = fold_unfold && use_kivi3;
        if (st.retain_kivi3 && il == fold_layers.begin()->first) {
            LLAMA_LOG_INFO("%s: fold-KV: 3-bit KIVI group-%u bit-packed host retention ACTIVE (~4.6x smaller cold RAM)\n",
                    __func__, st.kivi3_group_size());
        }
    }
    GGML_ASSERT(st.n_kv == n_kv_heads && st.d == head_dim);

    // graph capture layout: [head_dim, n_kv_heads, n_tokens] contiguous f32,
    // i.e. token t's row for head h starts at (t*n_kv_heads + h)*head_dim —
    // exactly the [n_kv * d] per-token layout the fold state wants.
    //
    // M2 ring mode: append WITHOUT evicting — eviction runs pre-graph in
    // fold_pre_ubatch so that the bins are already visible to the graph that
    // overwrites the evicted ring cells.
    // M3 stock (prefill-harvest) mode: streaming append+evict — the LSM
    // evolves host-side exactly as in per-token decode (the reference
    // prefill() semantics); nothing touches the cache until fold_compact().
    const size_t row = (size_t) n_kv_heads * head_dim;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        if (stock_mode) {
            st.append(k + t*row, v + t*row, (double) pos[t]);
        } else {
            st.append_raw(k + t*row, v + t*row, (double) pos[t]);
        }
    }
    GGML_ASSERT(st.ring.size() <= fold_exact_window && "fold ring overflow — fold_pre_ubatch did not run");
    GGML_ASSERT(st.bins.size() <= FOLD_BINS_MAX);

    if (il == fold_layers.begin()->first) {
        // count tokens once (per the first committed layer)
        fold_tokens_seen += n_tokens;
    }
}

//
// M2 — the live decode fold
//

llama_kv_cache::slot_info llama_kv_cache_fold::find_slot(const llama_ubatch & ubatch, bool cont) const {
    GGML_UNUSED(cont);

    const uint32_t W = fold_exact_window;

    // M3: a ubatch larger than the window switches to STOCK placement
    // (transient cells past the ring+bins) for the rest of the batch —
    // exact stock prefill into transient O(n_batch) cells, harvested +
    // compacted by fold_compact() after the batch. sticky until compaction
    // so the tail ubatches of the same prompt (which may be <= W) keep
    // stock placement.
    if (ubatch.n_tokens > W && !stock_mode) {
        stock_mode          = true;
        stock_round_min_pos = ubatch.pos[0];
        LLAMA_LOG_INFO("%s: fold-kv: prefill harvest mode (ubatch = %u > W = %u): stock placement from pos %d, compaction after the batch\n",
                __func__, ubatch.n_tokens, W, (int) stock_round_min_pos);
    }

    slot_info res = {
        /*.s0   =*/ 0,
        /*.s1   =*/ 0,
        /*.strm =*/ { },
        /*.idxs =*/ { },
    };

    res.resize(1);
    res.strm[0] = 0;
    res.idxs[0].reserve(ubatch.n_tokens);

    // stock mode: cell = stock_base + (pos - round start) — the transient
    // stock region lives AFTER the ring and the bin cells, so the cache is
    // sized at ~W + BINS_MAX + n_batch, independent of n_ctx. One stock
    // round is one llama_decode call (compacted at its end), so n_batch
    // cells bound it; overflow means a one-shot prefill bigger than the
    // allocation — stream with -b instead.
    // ring mode: token at pos p lives in cell (p mod W); below the window
    // this reproduces the stock sequential placement (fresh cache, single
    // stream), so T <= W stays bit-exact.
    const uint32_t stock_base = W + FOLD_BINS_MAX;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        GGML_ASSERT(ubatch.pos[i] >= 0);
        if (stock_mode) {
            GGML_ASSERT(ubatch.pos[i] >= stock_round_min_pos);
            const uint64_t cell = (uint64_t) stock_base + (uint64_t) (ubatch.pos[i] - stock_round_min_pos);
            if (cell >= get_size()) {
                LLAMA_LOG_ERROR("%s: fold-kv: stock round of %d+ tokens exceeds the transient region "
                        "(%u cells = cache size %u - ring %u - bins %u) — the fold cache is allocated "
                        "for n_batch transient rows: stream the prompt with -b <= %u\n",
                        __func__, (int) (ubatch.pos[i] - stock_round_min_pos + 1),
                        get_size() - stock_base, get_size(), W, FOLD_BINS_MAX,
                        get_size() - stock_base);
                return { };
            }
            res.idxs[0].push_back((uint32_t) cell);
        } else {
            res.idxs[0].push_back((uint32_t) (ubatch.pos[i] % (llama_pos) W));
        }
    }

    return res;
}

void llama_kv_cache_fold::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    // stock apply_ubatch minus the cross-position purge: overwriting the
    // oldest ring cell must NOT seq_rm every lower position — the bin cells
    // (and the rest of the ring) deliberately hold lower positions.
    assert(ubatch.n_tokens == sinfo.n_stream()*sinfo.size());
    GGML_ASSERT(sinfo.n_stream() == 1);

    auto & cells = v_cells[sinfo.strm[0]];

    for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
        const auto idx = sinfo.idxs[0][ii];

        if (!cells.is_empty(idx)) {
            assert(cells.seq_count(idx) == 1);
            cells.rm(idx);
        }

        cells.pos_set(idx, ubatch.pos[ii]);

        for (int32_t s = 0; s < ubatch.n_seq_id[ii]; s++) {
            cells.seq_add(idx, ubatch.seq_id[ii][s]);
        }
    }

    // move the head at the end of the slot
    v_heads[sinfo.strm[0]] = sinfo.idxs[0].back() + 1;
}

void llama_kv_cache_fold::set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const {
    // stock fill: causality from cell positions (bins carry pos = floor(rep_pos),
    // always older than the exact window -> always visible to causal queries)
    llama_kv_cache::set_input_kq_mask(dst, ubatch, causal_attn);

    // bias with the masses of the bins actually UPLOADED (bin_log_mass is a
    // snapshot kept in sync with the cells: fold_pre_ubatch in ring mode,
    // fold_compact after a stock-mode prefill; during stock mode the host
    // bins run ahead of the cells and must NOT be used here).
    // the fold schedule is layer-uniform (same tokens, same evictions, same
    // merges for all fold layers) -> mass/rep_pos are layer-independent and
    // the single per-cache mask is correct for all fold layers.
    const size_t n_bins = bin_log_mass.size();
    if (n_bins == 0) {
        return;
    }
    GGML_ASSERT(n_bins <= FOLD_BINS_MAX && n_bins == bins_in_cells);

    const uint32_t W = fold_exact_window;
    const int64_t n_kv     = dst->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    float * data = (float *) dst->data;

    const float * lm = bin_log_mass.data();

    for (int64_t i = 0; i < n_tokens; ++i) {
        float * row = data + i*n_kv;
        for (size_t b = 0; b < n_bins; ++b) {
            const int64_t j = (int64_t) W + b;
            if (j < n_kv && row[j] != -INFINITY) {
                row[j] += lm[b];
            }
        }
    }
}

void llama_kv_cache_fold::fold_pre_ubatch(const llama_ubatch & ubatch) {
    GGML_ASSERT(!stock_mode && "fold_pre_ubatch must not run during a stock-mode prefill");
    if (fold_layers.empty()) {
        return;
    }

    const uint32_t W = fold_exact_window;

    auto & st0 = fold_layers.begin()->second;

    const int64_t n_evict = (int64_t) st0.ring.size() + ubatch.n_tokens - W;
    if (n_evict <= 0) {
        return;
    }

    // host-side eviction + LSM merge (all fold layers share one schedule)
    const size_t ring_n = st0.ring.size();
    for (auto & [il, st] : fold_layers) {
        GGML_UNUSED(il);
        GGML_ASSERT(st.ring.size() == ring_n); // layer-uniform schedule
        for (int64_t e = 0; e < n_evict; ++e) {
            st.evict_oldest();
        }
        GGML_ASSERT(st.bins.size() <= FOLD_BINS_MAX);
    }

    // one-time numerical check of the host rope+RR+quantize pipeline against
    // a row the GRAPH wrote (design §4.2 / M0-M1 doc load-time check)
    if (!rr_verified) {
        const auto & stv = fold_layers.begin()->second;
        verify_rr_pipeline((uint32_t) ((llama_pos) stv.ring.back().pos % (llama_pos) W));
        rr_verified = true;
    }

    // upload the changed bins' mean rows
    for (auto & [il, st] : fold_layers) {
        upload_dirty_bins(il, st);
    }

    // refresh bin cell metadata (per-cache; layer-uniform schedule)
    auto & cells = v_cells[0];

    const size_t n_bins = st0.bins.size();

    for (size_t b = 0; b < std::max(n_bins, bins_in_cells); ++b) {
        const uint32_t cell = W + (uint32_t) b;

        if (b >= n_bins) {
            // stale bin cell (bins shrank after an LSM collapse)
            if (!cells.is_empty(cell)) {
                cells.rm(cell);
            }
            continue;
        }

        const llama_pos pos_b = st0.bins[b].mass > 0
                ? (llama_pos) (st0.bins[b].sum_pos / st0.bins[b].mass)
                : (llama_pos) st0.bins[b].pos_lo; // safe fallback when bin temporarily emptied by unfold

        if (!cells.is_empty(cell)) {
            if (cells.pos_get(cell) == pos_b) {
                continue;
            }
            cells.rm(cell);
        }

        cells.pos_set(cell, pos_b);
        cells.seq_add(cell, 0);
    }

    bins_in_cells = n_bins;

    // refresh the uploaded-mass snapshot for the mask
    bin_log_mass.resize(n_bins);
    for (size_t b = 0; b < n_bins; ++b) {
        bin_log_mass[b] = logf((float) st0.bins[b].mass);
    }
    apply_bin_suppression();
}

//
// M3 — post-prefill harvest compaction
//

void llama_kv_cache_fold::fold_compact() {
    // caller has ggml_backend_sched_synchronize'd: no graph is in flight,
    // cache rows are safe to read and write host-side (THE sync rule).
    GGML_ASSERT(stock_mode);
    GGML_ASSERT(!fold_layers.empty());

    const uint32_t W = fold_exact_window;

    auto & st0 = fold_layers.begin()->second;
    GGML_ASSERT(st0.ring.size() == W && "stock-mode prefill must have filled the ring");

    const uint32_t stock_base = W + FOLD_BINS_MAX;

    // one-time pipeline check against a stock-placed row
    // (cell = stock_base + pos - round start; ring.back() is the round's
    // newest token — a stock round is > W tokens, so it is always in-round)
    if (!rr_verified) {
        verify_rr_pipeline(stock_base + (uint32_t) ((llama_pos) st0.ring.back().pos - stock_round_min_pos));
        rr_verified = true;
    }

    // 1) move the last-W quantized rows into the ring cells [0..W).
    //    token at pos p: src cell = stock_base + (p - round start) (this
    //    stock round) or p mod W (already in ring place from before the
    //    round) -> dst cell = p mod W. sources of actual moves are all
    //    >= stock_base = W + BINS_MAX > any dst < W, so the source and
    //    destination cell ranges never collide.
    size_t n_moved = 0;
    for (const auto & [il, st] : fold_layers) {
        GGML_ASSERT(st.ring.size() == W); // layer-uniform schedule

        const int32_t ikv = map_layer_ids.at(il);

        ggml_tensor * k = layers[ikv].k;
        ggml_tensor * v = layers[ikv].v;

        if (v_trans) {
            GGML_ABORT("fold-kv: M3 compaction requires the non-transposed V cache (run with -fa on)");
        }

        const size_t k_row_sz = ggml_row_size(k->type, k->ne[0]);
        const size_t v_row_sz = ggml_row_size(v->type, v->ne[0]);

        std::vector<uint8_t> buf(std::max(k_row_sz, v_row_sz));

        for (const auto & tok : st.ring) {
            const llama_pos p   = (llama_pos) tok.pos;
            const uint32_t  dst = (uint32_t) (p % (llama_pos) W);
            const uint32_t  src = p >= stock_round_min_pos
                    ? stock_base + (uint32_t) (p - stock_round_min_pos)
                    : dst;

            if (src == dst) {
                continue;
            }

            ggml_backend_tensor_get(k, buf.data(), (size_t) src*k_row_sz, k_row_sz);
            ggml_backend_tensor_set(k, buf.data(), (size_t) dst*k_row_sz, k_row_sz);

            ggml_backend_tensor_get(v, buf.data(), (size_t) src*v_row_sz, v_row_sz);
            ggml_backend_tensor_set(v, buf.data(), (size_t) dst*v_row_sz, v_row_sz);

            n_moved++;
        }
    }

    // 2) upload ALL bins (the cells' bin region is stale or empty)
    for (auto & [il, st] : fold_layers) {
        if (!st.bins.empty()) {
            st.bins_dirty_from = 0;
        }
        upload_dirty_bins(il, st);
    }

    // 3) rebuild the cell metadata from scratch: ring + bins, nothing else
    auto & cells = v_cells[0];

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i)) {
            cells.rm(i);
        }
    }

    for (const auto & tok : st0.ring) {
        const llama_pos p = (llama_pos) tok.pos;
        const uint32_t  c = (uint32_t) (p % (llama_pos) W);
        cells.pos_set(c, p);
        cells.seq_add(c, 0);
    }

    const size_t n_bins = st0.bins.size();
    GGML_ASSERT(n_bins <= FOLD_BINS_MAX);

    bin_log_mass.resize(n_bins);
    for (size_t b = 0; b < n_bins; ++b) {
        const uint32_t cell = W + (uint32_t) b;
        const llama_pos pos_b = st0.bins[b].mass > 0
                ? (llama_pos) (st0.bins[b].sum_pos / st0.bins[b].mass)
                : (llama_pos) st0.bins[b].pos_lo;
        cells.pos_set(cell, pos_b); // floor(rep_pos)
        cells.seq_add(cell, 0);
        bin_log_mass[b] = st0.bins[b].mass > 0 ? logf((float) st0.bins[b].mass) : -INFINITY;
    }
    apply_bin_suppression();

    bins_in_cells = n_bins;

    // next ring write: token at pos p_last+1 -> cell (p_last+1) mod W
    v_heads[0] = (uint32_t) (((llama_pos) st0.ring.back().pos + 1) % (llama_pos) W);

    stock_mode = false;

    // U0: build/refresh the retained-key cosine index and, when requested,
    // run the index-correctness self-test (host-side, no cache-row access).
    if (fold_unfold) {
        unfold_index_sync();
        if (std::getenv("LLAMA_FOLD_UNFOLD_SELFTEST")) {
            unfold_index_selftest(fold_layers.begin()->first);
        }
    }

    LLAMA_LOG_INFO("%s: fold-kv: prefill harvest compacted: tokens = %llu, ring = %u, bins = %zu (folded = %llu, popcount ok:%d), rows moved = %zu, live cells = %zu\n",
            __func__,
            (unsigned long long) st0.total_tokens, W, n_bins,
            (unsigned long long) st0.n_folded,
            n_bins == (size_t) __builtin_popcountll(st0.n_folded),
            n_moved, (size_t) W + n_bins);
}

const float * llama_kv_cache_fold::get_freq_factors(int32_t il) {
    auto it = rope_freq_factors.find(il);
    if (it != rope_freq_factors.end()) {
        return it->second.empty() ? nullptr : it->second.data();
    }

    auto & buf = rope_freq_factors[il];

    ggml_tensor * ff = model.layers[il].rope_freqs;
    if (ff != nullptr) {
        GGML_ASSERT(ff->type == GGML_TYPE_F32);
        buf.resize(ggml_nelements(ff));
        ggml_backend_tensor_get(ff, buf.data(), 0, ggml_nbytes(ff));
    }

    return buf.empty() ? nullptr : buf.data();
}

void llama_kv_cache_fold::host_rope_row(int32_t il, const float * src, float * dst, double pos) const {
    // NEOX rope, ggml_rope_ext semantics with ext_factor = 0 (plain rope,
    // mscale = attn_factor = 1), per-head over the [n_kv * d] row, at a
    // possibly FRACTIONAL position (this is the fold's rep_pos fidelity —
    // ggml only takes integer positions, the host rope does not have to).
    const auto & st = fold_layers.at(il);

    const int64_t n_dims = hparams.n_rot(il);
    GGML_ASSERT(n_dims == (int64_t) st.d && n_dims % 2 == 0);

    const float freq_base  = fold_rope_freq_base  > 0.0f ? fold_rope_freq_base  : hparams.rope_freq_base_train;
    const float freq_scale = fold_rope_freq_scale > 0.0f ? fold_rope_freq_scale : hparams.rope_freq_scale_train;

    const float * ff = const_cast<llama_kv_cache_fold *>(this)->get_freq_factors(il);

    const double theta_scale = pow((double) freq_base, -2.0/n_dims);

    for (uint32_t h = 0; h < st.n_kv; ++h) {
        const float * s = src + (size_t) h*st.d;
        float       * d = dst + (size_t) h*st.d;

        double theta = pos;
        for (int64_t i0 = 0; i0 < n_dims; i0 += 2) {
            const int64_t ic = i0/2;

            const float f = ff ? ff[ic] : 1.0f;

            const float t = freq_scale * (float) (theta / f);
            const float cos_t = cosf(t);
            const float sin_t = sinf(t);

            const float x0 = s[ic];
            const float x1 = s[ic + n_dims/2];

            d[ic]            = x0*cos_t - x1*sin_t;
            d[ic + n_dims/2] = x0*sin_t + x1*cos_t;

            theta *= theta_scale;
        }
    }
}

void llama_kv_cache_fold::host_rr_row(const float * src, float * dst, size_t n) const {
    if (!clr_rr_enabled) {
        memcpy(dst, src, n*sizeof(float));
        return;
    }

    // the RR aux matrix is [hd, hd] with hd = SCALAR n_embd_head_k (= 256 on
    // gemma4-26B, half the 512 full-attention head dim); ggml_mul_mat_aux
    // reshapes the row to hd-columns and multiplies, i.e. the rotation is
    // applied independently to each consecutive hd-sized BLOCK of the row.
    // ggml_mul_mat(rot, x): out[m] = sum_k rot(ne0=k, ne1=m) * x[k]
    //                              = sum_c Pi[m][c] * x[c]  (Pi row-major)
    const size_t hd = hparams.n_embd_head_k();
    GGML_ASSERT(n % hd == 0);
    GGML_ASSERT(clr_rr_matrices.count(hd));

    const float * rr = clr_rr_matrices.at(hd).data();

    for (size_t blk = 0; blk < n; blk += hd) {
        const float * x = src + blk;
        float       * y = dst + blk;
        for (size_t r = 0; r < hd; ++r) {
            const float * m = rr + r*hd;
            float acc = 0.0f;
            for (size_t c = 0; c < hd; ++c) {
                acc += m[c]*x[c];
            }
            y[r] = acc;
        }
    }
}

static void fold_quantize_row(ggml_type type, const float * src, void * dst, int64_t n) {
    switch (type) {
        case GGML_TYPE_F32:
            memcpy(dst, src, n*sizeof(float));
            break;
        case GGML_TYPE_F16:
            ggml_fp32_to_fp16_row(src, (ggml_fp16_t *) dst, n);
            break;
        case GGML_TYPE_BF16:
            ggml_fp32_to_bf16_row(src, (ggml_bf16_t *) dst, n);
            break;
        default:
            ggml_quantize_chunk(type, src, dst, 0, 1, n, nullptr);
            break;
    }
}

void llama_kv_cache_fold::upload_k_row(int32_t il, uint32_t cell, const float * row_f32) {
    const int32_t ikv = map_layer_ids.at(il);

    ggml_tensor * k = layers[ikv].k;

    const int64_t n_gqa = k->ne[0];
    const size_t row_sz = ggml_row_size(k->type, n_gqa);

    std::vector<uint8_t> buf(row_sz);
    fold_quantize_row(k->type, row_f32, buf.data(), n_gqa);

    ggml_backend_tensor_set(k, buf.data(), (size_t) cell*row_sz, row_sz);
}

void llama_kv_cache_fold::upload_v_row(int32_t il, uint32_t cell, const float * row_f32) {
    const int32_t ikv = map_layer_ids.at(il);

    ggml_tensor * v = layers[ikv].v;

    const uint32_t n_gqa_l = hparams.n_embd_v_gqa(il);

    if (!v_trans) {
        // FA layout: one contiguous row per cell ([TAG_V_CACHE_VARIABLE]:
        // v->ne[0] may exceed the layer's gqa width -> zero-pad)
        const int64_t n_gqa = v->ne[0];
        const size_t row_sz = ggml_row_size(v->type, n_gqa);

        std::vector<float> padded;
        const float * src = row_f32;
        if ((int64_t) n_gqa_l < n_gqa) {
            padded.assign(n_gqa, 0.0f);
            memcpy(padded.data(), row_f32, n_gqa_l*sizeof(float));
            src = padded.data();
        }

        std::vector<uint8_t> buf(row_sz);
        fold_quantize_row(v->type, src, buf.data(), n_gqa);

        ggml_backend_tensor_set(v, buf.data(), (size_t) cell*row_sz, row_sz);
        return;
    }

    // transposed (non-FA) layout: element (dim j, cell) at offset j*kv_size + cell.
    // requires an element-addressable type.
    const size_t kv_size = get_size();

    switch (v->type) {
        case GGML_TYPE_F32:
            for (uint32_t j = 0; j < n_gqa_l; ++j) {
                ggml_backend_tensor_set(v, &row_f32[j], ((size_t) j*kv_size + cell)*sizeof(float), sizeof(float));
            }
            break;
        case GGML_TYPE_F16:
            for (uint32_t j = 0; j < n_gqa_l; ++j) {
                const ggml_fp16_t h = ggml_fp32_to_fp16(row_f32[j]);
                ggml_backend_tensor_set(v, &h, ((size_t) j*kv_size + cell)*sizeof(ggml_fp16_t), sizeof(ggml_fp16_t));
            }
            break;
        default:
            GGML_ABORT("fold-kv: transposed V cache with quantized type is not supported (use -fa on or F16 V)");
    }
}

void llama_kv_cache_fold::upload_dirty_bins(int32_t il, llama_fold_layer_state & st) {
    if (st.bins_dirty_from == SIZE_MAX) {
        return;
    }

    const uint32_t W = fold_exact_window;
    const size_t row_n = (size_t) st.n_kv * st.d;

    std::vector<float> mean_k(row_n), mean_v(row_n), tmp(row_n), out(row_n);

    for (size_t b = st.bins_dirty_from; b < st.bins.size(); ++b) {
        const auto & bin = st.bins[b];

        if (bin.mass <= 0) {
            // fully unfolded bin — excluded from the read via a -INF mask bias
            // (unfold_flush_bins); leave the stale cell content untouched.
            continue;
        }

        const double inv_m  = 1.0/(double) bin.mass;
        const double rep_pos = bin.sum_pos*inv_m;

        for (size_t i = 0; i < row_n; ++i) {
            mean_k[i] = (float) (bin.sum_k[i]*inv_m);
            mean_v[i] = (float) (bin.sum_v[i]*inv_m);
        }

        const uint32_t cell = W + (uint32_t) b;

        // K: rope the content-frame mean at the FLOAT rep_pos, then RR
        host_rope_row(il, mean_k.data(), tmp.data(), rep_pos);
        host_rr_row(tmp.data(), out.data(), row_n);
        upload_k_row(il, cell, out.data());

        // V: RR only (V is not roped; the cache stores RR(v_normed))
        host_rr_row(mean_v.data(), out.data(), row_n);
        upload_v_row(il, cell, out.data());
    }

    st.bins_dirty_from = SIZE_MAX;
}
void llama_kv_cache_fold::verify_rr_pipeline(uint32_t cell) {
    // compare host rope(+RR)+quantize of the NEWEST ring token (content
    // frame, integer pos) against the cache row the GRAPH wrote for it
    // (at `cell` — pos mod W in ring mode, pos in stock/prefill mode).
    const int32_t il = fold_layers.begin()->first;
    const auto & st  = fold_layers.begin()->second;

    GGML_ASSERT(!st.ring.empty());
    const auto & tok = st.ring.back();

    const size_t  row_n = (size_t) st.n_kv * st.d;

    const int32_t ikv = map_layer_ids.at(il);

    auto dump_max_diff = [&](const char * what, const float * host, const float * graph) {
        float md = 0.0f; size_t mi = 0;
        double nh = 0.0, ng = 0.0, dot = 0.0;
        for (size_t i = 0; i < row_n; ++i) {
            const float d = fabsf(host[i] - graph[i]);
            if (d > md) { md = d; mi = i; }
            nh  += (double) host[i]*host[i];
            ng  += (double) graph[i]*graph[i];
            dot += (double) host[i]*graph[i];
        }
        const double cos_sim = dot/(sqrt(nh)*sqrt(ng) + 1e-30);
        LLAMA_LOG_INFO("fold-kv: RR/rope pipeline check (%s): layer %d, pos %d, cell %u: max |host - graph| = %.3e, |host| = %.4f, |graph| = %.4f, cos = %.6f\n",
                what, il, (int) tok.pos, cell, md, sqrt(nh), sqrt(ng), cos_sim);
        GGML_UNUSED(mi);
        if (md > 5e-2f || (nh > 1e-12 && ng > 1e-12 && cos_sim < 0.995)) {
            GGML_ABORT("fold-kv: host rope/RR pipeline DISAGREES with the graph — refusing to upload bins");
        }
    };

    // K = quant(RR(rope(k_content, pos))), RR applied block-wise (256)
    {
        ggml_tensor * k = layers[ikv].k;
        GGML_ASSERT((int64_t) row_n == k->ne[0]);

        std::vector<float> host_roped(row_n), host_rr(row_n);
        host_rope_row(il, tok.k.data(), host_roped.data(), tok.pos);
        host_rr_row(host_roped.data(), host_rr.data(), row_n);

        const size_t row_sz = ggml_row_size(k->type, row_n);
        std::vector<uint8_t> host_q(row_sz), graph_q(row_sz);
        fold_quantize_row(k->type, host_rr.data(), host_q.data(), row_n);
        ggml_backend_tensor_get(k, graph_q.data(), (size_t) cell*row_sz, row_sz);

        std::vector<float> host_f(row_n), graph_f(row_n);
        const auto * tt = ggml_get_type_traits(k->type);
        if (k->type == GGML_TYPE_F32) {
            memcpy(host_f.data(),  host_q.data(),  row_n*sizeof(float));
            memcpy(graph_f.data(), graph_q.data(), row_n*sizeof(float));
        } else {
            tt->to_float(host_q.data(),  host_f.data(),  row_n);
            tt->to_float(graph_q.data(), graph_f.data(), row_n);
        }

        dump_max_diff("K = quant(RR(rope(k)))", host_f.data(), graph_f.data());
    }

    // V = quant(RR(v_normed)) (no rope on V)
    {
        ggml_tensor * v = layers[ikv].v;

        std::vector<float> host_rr(row_n);
        host_rr_row(tok.v.data(), host_rr.data(), row_n);

        std::vector<float> graph_f(row_n);
        if (!v_trans) {
            const int64_t n_gqa = v->ne[0];
            const size_t row_sz = ggml_row_size(v->type, n_gqa);
            std::vector<uint8_t> graph_q(row_sz);
            ggml_backend_tensor_get(v, graph_q.data(), (size_t) cell*row_sz, row_sz);
            const auto * tt = ggml_get_type_traits(v->type);
            if (v->type == GGML_TYPE_F32) {
                memcpy(graph_f.data(), graph_q.data(), row_n*sizeof(float));
            } else {
                std::vector<float> full(n_gqa);
                tt->to_float(graph_q.data(), full.data(), n_gqa);
                memcpy(graph_f.data(), full.data(), row_n*sizeof(float));
            }
        } else {
            const size_t kv_size = get_size();
            GGML_ASSERT(v->type == GGML_TYPE_F16 || v->type == GGML_TYPE_F32);
            for (size_t j = 0; j < row_n; ++j) {
                if (v->type == GGML_TYPE_F16) {
                    ggml_fp16_t h;
                    ggml_backend_tensor_get(v, &h, (j*kv_size + cell)*sizeof(ggml_fp16_t), sizeof(ggml_fp16_t));
                    graph_f[j] = ggml_fp16_to_fp32(h);
                } else {
                    ggml_backend_tensor_get(v, &graph_f[j], (j*kv_size + cell)*sizeof(float), sizeof(float));
                }
            }
        }

        std::vector<float> host_f(row_n);
        if (v->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> q(row_n);
            ggml_fp32_to_fp16_row(host_rr.data(), q.data(), row_n);
            for (size_t i = 0; i < row_n; ++i) host_f[i] = ggml_fp16_to_fp32(q[i]);
        } else {
            host_f = host_rr;
        }

        dump_max_diff("V = quant(RR(v_normed))", host_f.data(), graph_f.data());
    }
}

//
// U1 — index-triggered unfold: re-upload matched exact rows into attention
//

void llama_kv_cache_fold::unfold_get_retained(int32_t il, int64_t r, std::vector<float> & k, std::vector<float> & v) const {
    const auto & st = fold_layers.at(il);
    st.get_retained_kv((size_t) r, k, v);
}

// U3 — fire-path memoization: the roped+RR'd row for (il, r) is a pure
// function of the retained store's content at r (rope uses the row's fixed
// true position; RR is a fixed matrix) — it does not depend on q_pos or
// which unfold slot serves it. A row that fires, gets TTL/LRU-evicted, and
// fires again later (observed: the LRU cap of 64 vs ~37 new rows/span makes
// this common) previously recomputed rope+RR from scratch every time
// (~0.32 ms/row measured); this cache makes the re-fire a lookup, upload
// becomes tensor_set-only. Bounded per-layer LRU (FOLD_MEMO_CAP), linear-scan
// eviction (cap is small, same style as the existing unfold_slots LRU).
void llama_kv_cache_fold::unfold_memo_get(int32_t il, llama_fold_layer_state & st, int64_t r, double pos,
                                          const float * k_raw, const float * v_raw,
                                          const float ** k_out, const float ** v_out) {
    auto & entries = unfold_memo[il];
    auto & index   = unfold_memo_index[il];

    auto it = index.find(r);
    if (it != index.end()) {
        auto & e = entries[it->second];
        if (e.ret_row == r && e.epoch == unfold_store_epoch) {
            e.lru_stamp = ++unfold_memo_clock;
            *k_out = e.k_out.data();
            *v_out = e.v_out.data();
            unfold_fire_rows_memo_hit++;
            return;
        }
        // stale (epoch mismatch, e.g. post-clear) — fall through to recompute
        index.erase(it);
    }

    const size_t row = (size_t) st.n_kv * st.d;

    size_t slot;
    if (entries.size() < FOLD_MEMO_CAP) {
        slot = entries.size();
        entries.push_back({});
    } else {
        slot = 0;
        uint64_t oldest = UINT64_MAX;
        for (size_t s = 0; s < entries.size(); ++s) {
            if (entries[s].lru_stamp < oldest) {
                oldest = entries[s].lru_stamp;
                slot = s;
            }
        }
        if (entries[slot].ret_row >= 0) {
            index.erase(entries[slot].ret_row);
        }
    }

    auto & e = entries[slot];
    e.ret_row = r;
    e.epoch   = unfold_store_epoch;
    e.k_out.resize(row);
    e.v_out.resize(row);

    std::vector<float> tmp(row);
    host_rope_row(il, k_raw, tmp.data(), pos);
    host_rr_row(tmp.data(), e.k_out.data(), row);
    host_rr_row(v_raw, e.v_out.data(), row);

    e.lru_stamp = ++unfold_memo_clock;
    index[r] = slot;

    *k_out = e.k_out.data();
    *v_out = e.v_out.data();
}

void llama_kv_cache_fold::unfold_bin_adjust(llama_fold_layer_state & st, const float * k, const float * v,
                                            double pos, double sign) {
    // locate the bin whose position span contains pos (Python _bin_containing).
    // When refolding (sign > 0), also match bins temporarily emptied to mass == 0!
    size_t bidx = SIZE_MAX;
    for (size_t b = 0; b < st.bins.size(); ++b) {
        if ((st.bins[b].mass > 0 || sign > 0.0) &&
            st.bins[b].pos_lo - 0.25 <= pos && pos <= st.bins[b].pos_hi + 0.25) {
            bidx = b;
            break;
        }
    }
    if (bidx == SIZE_MAX) {
        return; // row not in any live bin (already fully unfolded) — no surgery
    }
    auto & bin = st.bins[bidx];
    const size_t row = (size_t) st.n_kv * st.d;
    bin.mass    += (int64_t) sign;
    bin.sum_pos += sign * pos;
    for (size_t i = 0; i < row; ++i) {
        bin.sum_k[i] += (float) sign * k[i];
        bin.sum_v[i] += (float) sign * v[i];
    }
    if (!bin.sum_k2.empty()) {
        for (size_t i = 0; i < row; ++i) {
            bin.sum_k2[i] += (float) sign * (k[i]*k[i]);
        }
    }
    st.bins_dirty_from = std::min(st.bins_dirty_from, bidx);
}

void llama_kv_cache_fold::unfold_flush_bins() {
    static const bool dbg_timing = std::getenv("LLAMA_FOLD_UNFOLD_TIMING") != nullptr;
    const auto t0 = dbg_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    auto & st0 = fold_layers.begin()->second;
    const size_t n_bins = st0.bins.size();

    for (auto & [il, st] : fold_layers) {
        upload_dirty_bins(il, st);
    }

    // refresh the mask snapshot (mass may have dropped; mass 0 -> exclude)
    GGML_ASSERT(n_bins == bins_in_cells);
    bin_log_mass.resize(n_bins);
    for (size_t b = 0; b < n_bins; ++b) {
        const int64_t m = st0.bins[b].mass;
        bin_log_mass[b] = m > 0 ? logf((float) m) : -INFINITY;
    }

    apply_bin_suppression();

    if (dbg_timing) {
        unfold_flush_all_ms_total += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        unfold_flush_all_calls++;
    }
}

// U2b (exact-digit fidelity): while a bin has ANY exact row currently unfolded
// into the cache, the bin's residual mean still attracts softmax mass and
// competes with the restored row on the hardest (last-digit) token. Suppress
// the whole matched bin (uploaded log-mass -> -inf, fully excluded) for the
// TTL the row is live; it is restored automatically on refold (re-add
// resurrects the mass and the next recompute clears the suppression). Applied
// at EVERY bin_log_mass finalize site (a plain eviction step recomputes the
// snapshot and would otherwise un-suppress). Gated: default ON, disable with
// LLAMA_FOLD_UNFOLD_NO_BINSUPPRESS=1 for A/B.
void llama_kv_cache_fold::apply_bin_suppression() {
    static const bool no_binsuppress = std::getenv("LLAMA_FOLD_UNFOLD_NO_BINSUPPRESS") != nullptr;
    if (no_binsuppress || !fold_unfold || fold_layers.empty()) {
        return;
    }
    const auto & st0 = fold_layers.begin()->second;
    const size_t n_bins = bin_log_mass.size();
    for (const auto & slot : unfold_slots) {
        if (slot.ret_row < 0) {
            continue;
        }
        for (size_t b = 0; b < n_bins; ++b) {
            if (st0.bins[b].mass > 0 &&
                st0.bins[b].pos_lo - 0.25 <= slot.pos && slot.pos <= st0.bins[b].pos_hi + 0.25) {
                bin_log_mass[b] = -INFINITY;
                break;
            }
        }
    }
}

void llama_kv_cache_fold::unfold_refold_slots(const std::vector<size_t> & slot_idx) {
    if (slot_idx.empty()) {
        return;
    }
    static const bool dbg_timing = std::getenv("LLAMA_FOLD_UNFOLD_TIMING") != nullptr;
    if (dbg_timing) {
        unfold_evict_calls++;
    }
    auto & cells = v_cells[0];
    std::vector<float> k, v;
    for (size_t si : slot_idx) {
        auto & slot = unfold_slots[si];
        if (slot.ret_row < 0) {
            continue;
        }
        // re-add each layer's row moments to its bin (monoid inverse)
        for (auto & [il, st] : fold_layers) {
            unfold_get_retained(il, slot.ret_row, k, v);
            unfold_bin_adjust(st, k.data(), v.data(), slot.pos, +1.0);
        }
        // free the cell
        const uint32_t cell = fold_exact_window + FOLD_BINS_MAX + (uint32_t) si;
        if (!cells.is_empty(cell)) {
            cells.rm(cell);
        }
        slot.ret_row = -1;
        slot.eff_pos = -1.0;
    }
    unfold_flush_bins();
}

void llama_kv_cache_fold::fold_unfold_step(const std::map<int32_t, std::vector<float>> & q_roped,
                                           uint32_t n_head, llama_pos q_pos) {
    if (!fold_unfold || fold_layers.empty() || q_roped.empty()) {
        return;
    }
    unfold_n_steps++;

    static const bool dbg_timing = std::getenv("LLAMA_FOLD_UNFOLD_TIMING") != nullptr;
    const auto t_step0 = std::chrono::steady_clock::now();

    unfold_index_sync();
    const auto t_sync1 = std::chrono::steady_clock::now();

    // 1) top-K cosine over all fold layers (broadcast fire decision).
    // C4-MN fix (2026-07-18): this WAS top-1 only — a single simultaneous
    // trigger slot. With k>=2 competing needle-like facts in context, the
    // per-step global argmax could jump between candidates across decode
    // steps (each switch evicting the PRIOR candidate's whole span, since
    // span width ~= half the old cap), so no single needle stayed resident
    // long enough for its answer to fully decode. Now collect up to
    // FOLD_UNFOLD_TOPK mutually-non-overlapping hits (rank 2+ query the
    // index again excluding already-claimed spans) and fire all of them.
    const auto t_score0 = t_sync1;
    std::vector<unfold_hit> hits;
    std::vector<double>     excl_pos;
    unfold_hit              best_raw;   // rank-0 argmax REGARDLESS of tau (instrument)
    for (uint32_t rank = 0; rank < FOLD_UNFOLD_TOPK; ++rank) {
        unfold_hit best;
        for (const auto & [il, q] : q_roped) {
            if (unfold_idx.find(il) == unfold_idx.end() || q.empty()) {
                continue;
            }
            if (!unfold_layer_allowed(il)) {   // TRIGGER-FIX (1): layer allow-list
                continue;
            }
            unfold_hit h = unfold_index_top1(il, q.data(), n_head, excl_pos, q_pos);
            // TRIGGER-FIX (2): cross-layer argmax on the contrast key (raw score
            // when CONTRAST unset). The winning hit keeps its own raw score for
            // the fire gate.
            if (h.il >= 0 && h.row >= 0 &&
                (best.il < 0 || unfold_contrast_key(h) > unfold_contrast_key(best))) {
                best = h;
            }
        }
        if (rank == 0) {
            best_raw = best;
        }
        if (!unfold_gate_pass(best)) {
            break;
        }
        hits.push_back(best);
        excl_pos.push_back(best.pos);
    }
    const unfold_hit best = hits.empty() ? unfold_hit{} : hits[0];
    if (dbg_timing) {
        const auto now = std::chrono::steady_clock::now();
        unfold_sync_ms_total  += std::chrono::duration<double, std::milli>(t_sync1 - t_step0).count();
        unfold_score_ms_total += std::chrono::duration<double, std::milli>(now - t_score0).count();
        unfold_score_calls++;
        if (unfold_score_calls % 64 == 0) {
            LLAMA_LOG_INFO("fold-kv: UNFOLD timing: sync %.3f + score %.3f ms/step, fire %.3f ms/fire (M=%zu, %llu steps, %llu fires)\n",
                    unfold_sync_ms_total  / (double) unfold_score_calls,
                    unfold_score_ms_total / (double) unfold_score_calls,
                    unfold_n_fires ? unfold_fire_ms_total / (double) unfold_n_fires : 0.0,
                    unfold_retained_rows(), (unsigned long long) unfold_score_calls,
                    (unsigned long long) unfold_n_fires);
            if (unfold_fire_rows_total > 0) {
                LLAMA_LOG_INFO("fold-kv: UNFOLD fire breakdown /row: getret %.4f + memo(rope+rr on miss) %.4f + upload %.4f + binadj %.4f ms "
                               "(rows=%llu, memo_hit=%llu, %.1f%%) | flush(last) %.4f ms/fire\n",
                        unfold_fire_getret_ms_total / (double) unfold_fire_rows_total,
                        unfold_fire_rr_ms_total     / (double) unfold_fire_rows_total,
                        unfold_fire_upload_ms_total / (double) unfold_fire_rows_total,
                        unfold_fire_binadj_ms_total / (double) unfold_fire_rows_total,
                        (unsigned long long) unfold_fire_rows_total,
                        (unsigned long long) unfold_fire_rows_memo_hit,
                        unfold_fire_rows_total ? 100.0 * (double) unfold_fire_rows_memo_hit / (double) unfold_fire_rows_total : 0.0,
                        unfold_n_fires ? unfold_fire_flush_ms_total / (double) unfold_n_fires : 0.0);
            }
            if (unfold_flush_all_calls > 0) {
                LLAMA_LOG_INFO("fold-kv: UNFOLD flush_bins: %llu calls total (%.2f/fire), %.4f ms/call, %.3f ms/fire aggregate; evict_calls=%llu\n",
                        (unsigned long long) unfold_flush_all_calls,
                        unfold_n_fires ? (double) unfold_flush_all_calls / (double) unfold_n_fires : 0.0,
                        unfold_flush_all_ms_total / (double) unfold_flush_all_calls,
                        unfold_n_fires ? unfold_flush_all_ms_total / (double) unfold_n_fires : 0.0,
                        (unsigned long long) unfold_evict_calls);
            }
        }
    }

    static const bool dbg_score = std::getenv("LLAMA_FOLD_UNFOLD_SCORES") != nullptr;
    if (dbg_score && best.il >= 0) {
        LLAMA_LOG_INFO("fold-kv: unfold score @ q_pos %d: best %.4f (layer %d, row %lld pos %.0f), %zu/%u hits | dist mean %.4f sd %.4f second %.4f n %lld z %.3f margin %.4f ratio %.3f\n",
                (int) q_pos, (double) best.score, best.il, (long long) best.row, best.pos,
                hits.size(), FOLD_UNFOLD_TOPK,
                (double) best.mean, (double) best.sd, (double) best.second,
                (long long) best.n_rows, (double) best.z(), (double) best.margin(),
                (double) best.ratio());
    }
    // sub-tau instrument: report the argmax even when NOTHING clears tau, so a
    // no-fire run is still measurable (which row would have won, and how close
    // its cosine got). Addressing-frame experiments need this.
    if (dbg_score && best.il < 0 && best_raw.il >= 0) {
        LLAMA_LOG_INFO("fold-kv: unfold subtau @ q_pos %d: best %.4f (layer %d, row %lld pos %.0f), tau %.4f | dist mean %.4f sd %.4f second %.4f n %lld z %.3f margin %.4f ratio %.3f\n",
                (int) q_pos, (double) best_raw.score, best_raw.il,
                (long long) best_raw.row, best_raw.pos, (double) fold_unfold_tau,
                (double) best_raw.mean, (double) best_raw.sd, (double) best_raw.second,
                (long long) best_raw.n_rows, (double) best_raw.z(), (double) best_raw.margin(),
                (double) best_raw.ratio());
    }

    // 2) LRU refold: slots not re-matched for > ttl steps
    unfold_ttl_refold(q_pos);

    if (hits.empty()) {
        return; // no fire this step
    }

    // 3) FIRE (shared with fold_unfold_prompt_tail)
    unfold_fire_hits(hits, q_pos);
}

void llama_kv_cache_fold::unfold_ttl_refold(llama_pos q_pos) {
    const llama_pos ttl = 32;
    std::vector<size_t> stale;
    for (size_t si = 0; si < unfold_slots.size(); ++si) {
        if (unfold_slots[si].ret_row >= 0 && q_pos - unfold_slots[si].last_used > ttl) {
            stale.push_back(si);
        }
    }
    unfold_refold_slots(stale);
}

void llama_kv_cache_fold::fold_unfold_prompt_tail(
        const std::vector<std::pair<llama_pos, std::map<int32_t, std::vector<float>>>> & tail,
        uint32_t n_head) {
    if (!fold_unfold || fold_layers.empty() || tail.empty()) {
        return;
    }

    unfold_index_sync();

    // Single global top-K search over ALL (tail position, fold layer) pairs
    // -- NOT a per-position top-K (see the header comment for why: firing
    // each of the tail positions' own top-K independently would let up to
    // tail.size() * FOLD_UNFOLD_TOPK distinct spans compete for
    // FOLD_UNFOLD_CAP slots, which measured out as destructive churn: the
    // very fix attempt this replaced tail-scored 32 positions independently
    // and left the CAP permanently saturated with ~15-20 unrelated spans by
    // the time generation started, evicting parts of the correct span before
    // the model could read a stable, fully-populated version of it).
    std::vector<unfold_hit> hits;
    std::vector<double>     excl_pos;
    unfold_hit              best_raw;   // rank-0 argmax REGARDLESS of tau (instrument)
    for (uint32_t rank = 0; rank < FOLD_UNFOLD_TOPK; ++rank) {
        unfold_hit best;
        for (const auto & [qpos, q_roped] : tail) {
            for (const auto & [il, q] : q_roped) {
                if (unfold_idx.find(il) == unfold_idx.end() || q.empty()) {
                    continue;
                }
                if (!unfold_layer_allowed(il)) {   // TRIGGER-FIX (1): layer allow-list
                    continue;
                }
                unfold_hit h = unfold_index_top1(il, q.data(), n_head, excl_pos, qpos);
                // TRIGGER-FIX (2): cross-layer argmax on the contrast key.
                if (h.il >= 0 && h.row >= 0 &&
                    (best.il < 0 || unfold_contrast_key(h) > unfold_contrast_key(best))) {
                    best = h;
                }
            }
        }
        if (rank == 0) {
            best_raw = best;
        }
        if (!unfold_gate_pass(best)) {
            break;
        }
        hits.push_back(best);
        excl_pos.push_back(best.pos);
    }

    static const bool dbg_score = std::getenv("LLAMA_FOLD_UNFOLD_SCORES") != nullptr;
    if (dbg_score && !hits.empty()) {
        LLAMA_LOG_INFO("fold-kv: PROMPT-TAIL score: best %.4f (layer %d, row %lld pos %.0f), %zu/%u hits over %zu tail positions | dist mean %.4f sd %.4f second %.4f n %lld z %.3f margin %.4f ratio %.3f\n",
                (double) hits[0].score, hits[0].il, (long long) hits[0].row, hits[0].pos,
                hits.size(), FOLD_UNFOLD_TOPK, tail.size(),
                (double) hits[0].mean, (double) hits[0].sd, (double) hits[0].second,
                (long long) hits[0].n_rows, (double) hits[0].z(), (double) hits[0].margin(),
                (double) hits[0].ratio());
    }
    // sub-tau instrument (see fold_unfold_step): a prompt tail that clears
    // nothing still reports which retained row was closest and how close.
    if (dbg_score && hits.empty() && best_raw.il >= 0) {
        LLAMA_LOG_INFO("fold-kv: PROMPT-TAIL subtau: best %.4f (layer %d, row %lld pos %.0f), tau %.4f, over %zu tail positions | dist mean %.4f sd %.4f second %.4f n %lld z %.3f margin %.4f ratio %.3f\n",
                (double) best_raw.score, best_raw.il, (long long) best_raw.row,
                best_raw.pos, (double) fold_unfold_tau, tail.size(),
                (double) best_raw.mean, (double) best_raw.sd, (double) best_raw.second,
                (long long) best_raw.n_rows, (double) best_raw.z(), (double) best_raw.margin(),
                (double) best_raw.ratio());
    }

    // "now" for TTL/last_used bookkeeping: the LAST (most recent) tail
    // position -- all tail positions are effectively simultaneous from the
    // read side (generation has not started yet), so the position closest
    // to where generation will resume is the right stamp: it keeps these
    // slots from looking stale relative to the immediately-following decode
    // steps' own q_pos values.
    const llama_pos now_qpos = tail.back().first;

    unfold_ttl_refold(now_qpos);

    if (hits.empty()) {
        return; // no fire
    }

    unfold_fire_hits(hits, now_qpos);
}

void llama_kv_cache_fold::unfold_fire_hits(const std::vector<unfold_hit> & hits, llama_pos q_pos) {
    if (hits.empty()) {
        return;
    }
    static const bool dbg_timing = std::getenv("LLAMA_FOLD_UNFOLD_TIMING") != nullptr;
    static const bool dbg        = std::getenv("LLAMA_FOLD_DEBUG") != nullptr;

    // FIRE: unfold every hit's matched row +/- span, broadcast to all fold
    // layers. All K hits are batched into ONE new_rows collection / ONE
    // eviction pass (same batching rationale as before, now over multiple
    // spans instead of one) so K simultaneous needles' spans are admitted
    // together rather than each evicting the previous one.
    unfold_n_fires++;
    const auto t_fire0 = std::chrono::steady_clock::now();
    const auto & st0  = fold_layers.begin()->second;
    const int64_t M   = (int64_t) st0.n_retained();

    auto & cells = v_cells[0];
    std::vector<float> k, v;
    int n_new = 0;

    // Pass A: which candidate rows across ALL hit spans are genuinely new
    // (not already unfolded)? (measured root cause of the fire-path cost: the
    // ORIGINAL code evicted+reuploaded one slot at a time inline, so each
    // new row that needed room called unfold_refold_slots({one}) -> its own
    // unfold_flush_bins() — up to ~37 extra full bin-flush passes per single
    // fire event, at ~9 ms/flush, i.e. the flush multiplicity WAS the fire
    // cost (~330-370 ms/fire of ~400), not the per-row rope/RR recompute
    // (~0.32 ms/row measured, ~60 ms/fire even unmemoized). Fix: batch every
    // eviction this fire needs into ONE unfold_refold_slots() call, so
    // unfold_flush_bins() runs once per fire (evictions) + once at the end
    // (new uploads), not once per row.
    std::vector<int64_t> new_rows;
    new_rows.reserve((size_t) fold_unfold_span * 2 * hits.size());
    for (const auto & h : hits) {
    const int64_t lo  = std::max<int64_t>(0, h.row - fold_unfold_span);
    const int64_t hi  = std::min<int64_t>(M, h.row + fold_unfold_span + 1);
    for (int64_t r = lo; r < hi; ++r) {
        const double pos = (double) st0.ret_pos[r];
        bool present = false;
        for (auto & slot : unfold_slots) {
            if (slot.ret_row >= 0 && std::abs(slot.pos - pos) < 0.25) {
                slot.last_used = q_pos;
                present = true;
                break;
            }
        }
        if (!present && std::find(new_rows.begin(), new_rows.end(), r) == new_rows.end()) {
            new_rows.push_back(r);
        }
    }
    } // for h : hits

    if (!new_rows.empty()) {
        // Pass B: gather slots for all new rows in one shot — reuse free
        // slots and grow up to FOLD_UNFOLD_CAP first; if still short, batch-
        // evict the N least-recently-used ACTIVE slots (pre-fire snapshot,
        // so this fire's own new inserts are never picked as victims — same
        // selection the old per-row loop made, just computed once).
        std::vector<size_t> free_slots;
        for (size_t s = 0; s < unfold_slots.size(); ++s) {
            if (unfold_slots[s].ret_row < 0) {
                free_slots.push_back(s);
            }
        }
        while (free_slots.size() < new_rows.size() && unfold_slots.size() < FOLD_UNFOLD_CAP) {
            free_slots.push_back(unfold_slots.size());
            unfold_slots.push_back({});
        }
        if (free_slots.size() < new_rows.size()) {
            const size_t need = new_rows.size() - free_slots.size();
            std::vector<size_t> active;
            active.reserve(unfold_slots.size());
            for (size_t s = 0; s < unfold_slots.size(); ++s) {
                if (unfold_slots[s].ret_row >= 0) {
                    active.push_back(s);
                }
            }
            const size_t take = std::min(need, active.size());
            // STABLE sort: ties in last_used are common (every row fired in the
            // same event shares q_pos) and must break by ascending slot index —
            // exactly what the original one-at-a-time "first occurrence of the
            // minimum" scan did. std::partial_sort has no stability guarantee
            // and was measured to occasionally pick a different tied victim,
            // changing which retained row stays resident (needle-grid caught
            // 2/9 exact misses vs the pre-refactor baseline before this fix).
            std::stable_sort(active.begin(), active.end(),
                    [&](size_t a, size_t b) { return unfold_slots[a].last_used < unfold_slots[b].last_used; });
            std::vector<size_t> victims(active.begin(), active.begin() + take);
            unfold_refold_slots(victims); // ONE flush for the whole batch
            for (size_t s : victims) {
                free_slots.push_back(s);
            }
        }

        // Pass C: upload each new row into its assigned slot.
        // v1.1 opt-in (LLAMA_FOLD_REBASE_POS=1): place ALL active unfolded slots
        // in a single globally sorted, collision-free causal band [sink_guard, window_lo)
        // immediately below the active sliding window so relative RoPE distances stay
        // in-distribution across multi-fire retrieval past n_ctx_train.
        static const bool use_rebase = llama_fold_env_enabled("LLAMA_FOLD_REBASE_POS");
        const double window_lo = st0.ring.empty() ? (double) q_pos : st0.ring.front().pos;
        if (use_rebase && new_rows.size() > 1) {
            std::sort(new_rows.begin(), new_rows.end());
        }
        size_t fi = 0;
        for (int64_t r : new_rows) {
            if (fi >= free_slots.size()) {
                break; // cap exhausted this fire (cap=64 > max span width, should not happen)
            }
            const size_t si = free_slots[fi++];
            const double pos = (double) st0.ret_pos[r];
            const uint32_t cell = fold_exact_window + FOLD_BINS_MAX + (uint32_t) si;

            // When rebasing is off, upload roped K + RR'd V immediately using memoized true pos.
            // When rebasing is on, upload V + subtract from bin now, and upload globally sorted
            // rebased K + cell pos for ALL affected active slots right after this loop.
            for (auto & [il, st] : fold_layers) {
                auto t0 = dbg_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                unfold_get_retained(il, r, k, v); // raw (unroped) row — needed for bin_adjust regardless of memo state
                auto t1 = dbg_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

                if (use_rebase) {
                    const size_t row_n = (size_t) st.n_kv * st.d;
                    std::vector<float> v_rr(row_n);
                    host_rr_row(v.data(), v_rr.data(), row_n);
                    upload_v_row(il, cell, v_rr.data());
                } else {
                    const float * k_out; const float * v_out;
                    unfold_memo_get(il, st, r, pos, k.data(), v.data(), &k_out, &v_out);
                    upload_k_row(il, cell, k_out);
                    upload_v_row(il, cell, v_out);
                }
                auto t3 = dbg_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

                unfold_bin_adjust(st, k.data(), v.data(), pos, -1.0);
                auto t4 = dbg_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (dbg_timing) {
                    unfold_fire_getret_ms_total += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    unfold_fire_upload_ms_total += std::chrono::duration<double, std::milli>(t3 - t1).count();
                    unfold_fire_binadj_ms_total += std::chrono::duration<double, std::milli>(t4 - t3).count();
                    unfold_fire_rows_total++;
                }
            }

            if (!use_rebase) {
                if (!cells.is_empty(cell)) {
                    cells.rm(cell);
                }
                cells.pos_set(cell, (llama_pos) pos);
                cells.seq_add(cell, 0);
            }

            unfold_slots[si] = { r, pos, q_pos, use_rebase ? -1.0 : pos };
            n_new++;
        }

        if (use_rebase) {
            std::vector<std::pair<size_t, double>> active_pairs;
            active_pairs.reserve(unfold_slots.size());
            for (size_t s = 0; s < unfold_slots.size(); ++s) {
                if (unfold_slots[s].ret_row >= 0) {
                    active_pairs.push_back({s, unfold_slots[s].pos});
                }
            }
            const auto plan = llama_fold_plan_active_rebase(
                    active_pairs, window_lo, unfold_sink_guard(), FOLD_UNFOLD_CAP);
            std::vector<float> k_raw, k_roped, k_rr;
            for (const auto & [si, target_eff] : plan) {
                auto & slot = unfold_slots[si];
                if (slot.eff_pos >= 0.0 && std::abs(slot.eff_pos - target_eff) <= 0.25) {
                    continue; // already uploaded at this exact position
                }
                const uint32_t cell = fold_exact_window + FOLD_BINS_MAX + (uint32_t) si;
                for (auto & [il, st] : fold_layers) {
                    const size_t row_n = (size_t) st.n_kv * st.d;
                    st.get_retained_k((size_t) slot.ret_row, k_raw);
                    k_roped.resize(row_n);
                    k_rr.resize(row_n);
                    host_rope_row(il, k_raw.data(), k_roped.data(), target_eff);
                    host_rr_row(k_roped.data(), k_rr.data(), row_n);
                    upload_k_row(il, cell, k_rr.data());
                }
                if (!cells.is_empty(cell)) {
                    cells.rm(cell);
                }
                cells.pos_set(cell, (llama_pos) target_eff);
                cells.seq_add(cell, 0);
                slot.eff_pos = target_eff;
            }
        }
    }

    const auto t_preflush = dbg_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    unfold_flush_bins();
    if (dbg_timing) {
        const auto now = std::chrono::steady_clock::now();
        unfold_fire_flush_ms_total += std::chrono::duration<double, std::milli>(now - t_preflush).count();
        unfold_fire_ms_total += std::chrono::duration<double, std::milli>(now - t_fire0).count();
    }

    if (dbg) {
        size_t active = 0;
        for (const auto & s : unfold_slots) active += (s.ret_row >= 0);
        const unfold_hit & best = hits[0]; // rank 0 is always the global best (see the search loops)
        LLAMA_LOG_INFO("fold-kv: UNFOLD fire @ q_pos %d: %zu hits (best layer %d, score %.4f, row %lld pos %.0f), span_w=%d, new = %d, active = %zu\n",
                (int) q_pos, hits.size(), best.il, (double) best.score, (long long) best.row, best.pos,
                2 * fold_unfold_span + 1, n_new, active);
    }
}

void llama_kv_cache_fold::fold_debug_log() {
    static const bool debug = std::getenv("LLAMA_FOLD_DEBUG") != nullptr;
    if (!debug || fold_layers.empty()) {
        return;
    }
    if (fold_tokens_seen - fold_last_logged < 64) {
        return;
    }
    fold_last_logged = fold_tokens_seen;

    for (const auto & [il, st] : fold_layers) {
        LLAMA_LOG_INFO("fold-kv: layer %2d: tokens = %llu, ring = %zu, bins = %zu (folded = %llu, popcount bound = ok:%d), entries = %zu\n",
                il,
                (unsigned long long) st.total_tokens,
                st.ring.size(),
                st.bins.size(),
                (unsigned long long) st.n_folded,
                st.bins.size() == (size_t) __builtin_popcountll(st.n_folded),
                st.n_entries());
    }
}

const llama_fold_layer_state * llama_kv_cache_fold::get_fold_state(int32_t il) const {
    auto it = fold_layers.find(il);
    return it == fold_layers.end() ? nullptr : &it->second;
}

//
// U0 — host-side cosine key index over retained exact evicted rows
//

size_t llama_kv_cache_fold::unfold_retained_bytes() const {
    size_t b = 0;
    for (const auto & [il, st] : fold_layers) {
        b += st.retained_bytes();
        auto iti = unfold_idx.find(il);
        if (iti != unfold_idx.end()) {
            b += iti->second.ir_radar.bytes();
        }
    }
    return b;
}

// HEAD-BIAS FIX (2026-07-20): the compile-time FOLD_UNFOLD_SINK_GUARD = 4 was
// set one row too low for this artifact. Position 4 -- the FIRST row the guard
// admits -- carries a query-generic key direction that wins the max-over-heads
// cosine in ~40% of scored steps regardless of what was asked (see
// docs/analysis/FOLD_HEAD_BIAS_2026-07-20.md). Make the guard tunable so the
// sink can actually be excluded. Default is the shipped constant: unchanged.
static uint32_t unfold_sink_guard() {
    static const uint32_t g =
        std::getenv("LLAMA_FOLD_UNFOLD_SINK_GUARD")
            ? (uint32_t) std::atoi(std::getenv("LLAMA_FOLD_UNFOLD_SINK_GUARD"))
            : llama_kv_cache_fold::FOLD_UNFOLD_SINK_GUARD;
    return g;
}

// TRIGGER-FIX (2026-07-22, TRIGGER_FIX_PREREG_2026-07-22.md): three env-gated,
// independently-toggleable unfold-trigger repairs from V12_LAYER_SIGNAL §5. All
// DEFAULT OFF -- with none of these env vars set, scoring/gating is byte-for-byte
// the shipped behaviour.
//
// (1) LLAMA_FOLD_UNFOLD_LAYERS -- comma-separated fold-layer allow-list (e.g.
//     "11,17,23,29" to drop the dead-but-loud layer 5). Unset = all layers.
static bool unfold_layer_allowed(int32_t il) {
    static const bool have = std::getenv("LLAMA_FOLD_UNFOLD_LAYERS") != nullptr;
    if (!have) {
        return true;
    }
    static const std::set<int32_t> allow = []() {
        std::set<int32_t> s;
        const char * e = std::getenv("LLAMA_FOLD_UNFOLD_LAYERS");
        std::string cur;
        for (const char * p = e; ; ++p) {
            if (*p == ',' || *p == '\0') {
                if (!cur.empty()) {
                    s.insert(std::atoi(cur.c_str()));
                }
                cur.clear();
                if (*p == '\0') {
                    break;
                }
            } else if (!std::isspace((unsigned char) *p)) {
                cur.push_back(*p);
            }
        }
        return s;
    }();
    return allow.count(il) > 0;
}

// (2) LLAMA_FOLD_UNFOLD_CONTRAST -- per-layer contrast key used ONLY for the
//     cross-layer argmax (not for the fire threshold, which stays on the raw
//     score / regime rule). The raw per-layer cosine scale spans 0.19-0.40, so
//     the global argmax is otherwise decided by per-layer scale, not content.
//     Subtract each layer's own common mode (mean over retained rows), optionally
//     divide by its sd. Unset = compare raw score (shipped).
//       "mean" | "1"  ->  score - layer_mean
//       "z"           ->  (score - layer_mean) / layer_sd
enum unfold_contrast_mode { UC_OFF = 0, UC_MEAN, UC_Z };
static unfold_contrast_mode unfold_contrast_mode_get() {
    static const unfold_contrast_mode m = []() {
        const char * e = std::getenv("LLAMA_FOLD_UNFOLD_CONTRAST");
        if (e == nullptr) {
            return UC_OFF;
        }
        if (e[0] == 'z' || e[0] == 'Z') {
            return UC_Z;
        }
        return UC_MEAN;
    }();
    return m;
}
static float unfold_contrast_key(const llama_kv_cache_fold::unfold_hit & h) {
    switch (unfold_contrast_mode_get()) {
        case UC_Z:    return h.z();
        case UC_MEAN: return h.score - h.mean;
        default:      return h.score;
    }
}

// (3) LLAMA_FOLD_UNFOLD_SPAN_MEAN -- window W. When W>1 the needle decision is
//     the top box-mean window of W consecutive ELIGIBLE retained rows (stride
//     W/2), and the hit's distribution (mean/sd/second) is recomputed over the
//     WINDOW means so a z/margin gate operates on windows, not rows. Unset or
//     <=1 = row argmax (shipped). Returns true if it replaced the hit.
static int unfold_span_mean_w() {
    static const int w = std::getenv("LLAMA_FOLD_UNFOLD_SPAN_MEAN")
        ? std::atoi(std::getenv("LLAMA_FOLD_UNFOLD_SPAN_MEAN")) : 0;
    return w;
}
static bool unfold_apply_span_mean(llama_kv_cache_fold::unfold_hit & hit,
                                   const std::vector<float> & rowbest,
                                   const std::vector<float> & ret_pos) {
    const int W = unfold_span_mean_w();
    if (W <= 1) {
        return false;
    }
    const size_t M = rowbest.size();
    // eligible rows in store order (== position order); sink/claimed rows are -2.
    std::vector<size_t> elig;
    elig.reserve(M);
    for (size_t i = 0; i < M; ++i) {
        if (rowbest[i] > -1.5f) {
            elig.push_back(i);
        }
    }
    if (elig.size() < (size_t) W) {
        return false; // not enough eligible rows to aggregate; keep row argmax
    }
    const size_t stride = std::max<size_t>(1, (size_t) (W / 2));
    std::vector<float>  wmean;
    std::vector<size_t> wcenter;
    for (size_t s = 0; s + (size_t) W <= elig.size(); s += stride) {
        double sum = 0.0;
        for (size_t k = 0; k < (size_t) W; ++k) {
            sum += rowbest[elig[s + k]];
        }
        wmean.push_back((float) (sum / (double) W));
        wcenter.push_back(elig[s + (size_t) (W / 2)]);
    }
    if (wmean.empty()) {
        return false;
    }
    // top window
    size_t best_w = 0;
    for (size_t w = 1; w < wmean.size(); ++w) {
        if (wmean[w] > wmean[best_w]) {
            best_w = w;
        }
    }
    const size_t center = wcenter[best_w];
    // distribution over windows, excluding windows whose center is within W of
    // the winner (same-fact neighbours) for `second`, matching the row-level
    // fill_dist convention.
    double sum = 0.0, sum2 = 0.0;
    int64_t n = 0;
    float second = -1.0f;
    for (size_t w = 0; w < wmean.size(); ++w) {
        sum  += wmean[w];
        sum2 += (double) wmean[w] * wmean[w];
        n++;
        if (std::abs((double) ret_pos[wcenter[w]] - (double) ret_pos[center]) <= (double) W) {
            continue;
        }
        if (wmean[w] > second) {
            second = wmean[w];
        }
    }
    hit.score  = wmean[best_w];
    hit.row    = (int64_t) center;
    hit.pos    = (double) ret_pos[center];
    hit.second = second;
    hit.n_rows = n;
    if (n > 0) {
        const double m = sum / (double) n;
        hit.mean = (float) m;
        hit.sd   = (float) std::sqrt(std::max(0.0, sum2 / (double) n - m * m));
    }
    return true;
}

void llama_kv_cache_fold::unfold_index_sync() {
    if (!fold_unfold) {
        return;
    }
    // v1.1 opt-in (LLAMA_FOLD_IR_BLOCK_INDEX=1): compact B=32 4-bit clean
    // pre-RoPE IR centroid block radar — skips allocating the O(M*d) FP32 `kr`
    // matrix and scans M/32 block centroids instead of M individual rows!
    static const bool use_ir_radar = llama_fold_env_enabled("LLAMA_FOLD_IR_BLOCK_INDEX");
    if (use_ir_radar) {
        static bool once_ir = false;
        if (!once_ir) {
            once_ir = true;
            LLAMA_LOG_INFO("fold-kv: 4-bit Clean Pre-RoPE IR Block Radar Index ACTIVE (B=32, ~128x smaller index RAM)\n");
        }
        const uint32_t sg = unfold_sink_guard();
        for (auto & [il, st] : fold_layers) {
            if (!st.retain) {
                continue;
            }
            auto & idx = unfold_idx[il];
            if (idx.ir_dims.empty()) {
                const float freq_base  = fold_rope_freq_base  > 0.0f ? fold_rope_freq_base  : hparams.rope_freq_base_train;
                const float freq_scale = fold_rope_freq_scale > 0.0f ? fold_rope_freq_scale : hparams.rope_freq_scale_train;
                const float * ff = get_freq_factors(il);
                idx.ir_dims = llama_fold_compute_ir_dims(st.d, (uint32_t) hparams.n_rot(il), freq_base, freq_scale, 32u, ff);
            }
            idx.ir_radar.sync_from_state(st, idx.ir_dims, sg, 32u);
            idx.n = st.n_retained();
        }
        return;
    }

    for (auto & [il, st] : fold_layers) {
        if (!st.retain) {
            continue;
        }
        auto & idx = unfold_idx[il];
        const size_t M   = st.n_retained();
        const size_t row = (size_t) st.n_kv * st.d;
        if (idx.n >= M) {
            continue;
        }
        idx.kr.resize(M * row);

        std::vector<float> kf(row), kr(row);
        for (size_t i = idx.n; i < M; ++i) {
            // unpack the retained content-frame key (FP16 or 3-bit KIVI -> f32)
            st.get_retained_k(i, kf);
            // rope at its true position (content frame -> rope frame, pre-RR).
            // CONTENT-FRAME addressing: under LLAMA_FOLD_UNFOLD_CONTENT_FRAME
            // the index stays in the unroped content frame, matching the
            // pre-rope query captured in gemma4-iswa.cpp. Removes the relative
            // RoPE rotation between a late question and an early fact.
            static const bool content_frame =
                std::getenv("LLAMA_FOLD_UNFOLD_CONTENT_FRAME") != nullptr;
            if (content_frame) {
                static bool once2 = false;
                if (!once2) { once2 = true; LLAMA_LOG_INFO("fold-kv: CONTENT-FRAME index ACTIVE (unroped retained keys)\n"); }
                kr = kf;
            } else {
            host_rope_row(il, kf.data(), kr.data(), (double) st.ret_pos[i]);
            }
            // L2-normalize per kv head
            float * dst = idx.kr.data() + i*row;
            for (uint32_t h = 0; h < st.n_kv; ++h) {
                const float * s = kr.data() + (size_t) h*st.d;
                float * o = dst + (size_t) h*st.d;
                double nrm = 0.0;
                for (uint32_t c = 0; c < st.d; ++c) nrm += (double) s[c]*s[c];
                const float inv = nrm > 0.0 ? (float) (1.0/std::sqrt(nrm)) : 0.0f;
                for (uint32_t c = 0; c < st.d; ++c) o[c] = s[c]*inv;
            }
        }
        idx.n = M;
    }

    // HEAD-BIAS FIX (2026-07-20): opt-in mean-centred index. See unfold_index_t.
    static const bool center = std::getenv("LLAMA_FOLD_UNFOLD_CENTER") != nullptr;
    if (center) {
        for (auto & [il, st] : fold_layers) {
            if (!st.retain) {
                continue;
            }
            auto & idx = unfold_idx[il];
            const size_t M   = idx.n;
            const size_t row = (size_t) st.n_kv * st.d;
            if (M == 0 || idx.nc == M) {
                continue;
            }
            static bool once3 = false;
            if (!once3) { once3 = true; LLAMA_LOG_INFO("fold-kv: MEAN-CENTRED unfold index ACTIVE\n"); }
            // mean over the SCORED rows only (rows the sink guard excludes are
            // never candidates and must not drag the mean).
            std::vector<double> mu(row, 0.0);
            size_t nmu = 0;
            for (size_t i = 0; i < M; ++i) {
                if (st.ret_pos[i] < (float) unfold_sink_guard()) {
                    continue;
                }
                const float * s = idx.kr.data() + i*row;
                for (size_t j = 0; j < row; ++j) mu[j] += (double) s[j];
                nmu++;
            }
            if (nmu == 0) {
                continue;
            }
            for (size_t j = 0; j < row; ++j) mu[j] /= (double) nmu;
            idx.kc.resize(M * row);
            for (size_t i = 0; i < M; ++i) {
                const float * s = idx.kr.data() + i*row;
                float * o = idx.kc.data() + i*row;
                for (uint32_t h = 0; h < st.n_kv; ++h) {
                    double nrm = 0.0;
                    for (uint32_t c = 0; c < st.d; ++c) {
                        const size_t j = (size_t) h*st.d + c;
                        const double v = (double) s[j] - mu[j];
                        o[j] = (float) v;
                        nrm += v*v;
                    }
                    const float inv = nrm > 0.0 ? (float) (1.0/std::sqrt(nrm)) : 0.0f;
                    for (uint32_t c = 0; c < st.d; ++c) o[(size_t) h*st.d + c] *= inv;
                }
            }
            idx.nc = M;
        }
    }
}

double llama_kv_cache_fold::unfold_index_selftest(int32_t il) const {
    auto its = fold_layers.find(il);
    auto iti = unfold_idx.find(il);
    if (its == fold_layers.end() || iti == unfold_idx.end()) {
        return -1.0;
    }
    const auto & st  = its->second;
    const auto & idx = iti->second;

    const size_t M   = idx.n;
    const uint32_t d = st.d;
    const size_t row = (size_t) st.n_kv * d;
    if (M == 0) {
        return -1.0;
    }
    if (idx.kr.empty() && idx.ir_radar.n_blocks() > 0) {
        LLAMA_LOG_INFO("fold-kv: UNFOLD IR block radar active (layer %d): retained M = %zu, blocks = %zu, radar = %.2f MiB, total = %.2f MiB\n",
                il, M, idx.ir_radar.n_blocks(), idx.ir_radar.bytes() / 1024.0 / 1024.0,
                unfold_retained_bytes() / 1024.0 / 1024.0);
        return 1.0;
    }

    // sample up to 128 rows spread across the eviction order (always include
    // row 0 = the oldest / farthest-past-window "deep needle")
    const size_t n_sample = std::min<size_t>(128, M);
    size_t rank1 = 0, tested = 0;
    size_t deep_row = 0; bool deep_ok = false;

    for (size_t s = 0; s < n_sample; ++s) {
        const size_t i = (s == 0) ? 0 : (s * (M - 1)) / (n_sample - 1 > 0 ? n_sample - 1 : 1);
        // query = row i's own roped+normalized key, per kv head (self-match)
        size_t best = SIZE_MAX; float best_s = -2.0f;
        const float * qi = idx.kr.data() + i*row;
        for (size_t j = 0; j < M; ++j) {
            const float * kj = idx.kr.data() + j*row;
            float acc = 0.0f;
            // max over kv heads of the per-head cosine (heads share rows here)
            for (uint32_t h = 0; h < st.n_kv; ++h) {
                float s2 = 0.0f;
                const float * qq = qi + (size_t) h*d;
                const float * kk = kj + (size_t) h*d;
                for (uint32_t c = 0; c < d; ++c) s2 += qq[c]*kk[c];
                if (s2 > acc) acc = s2;
            }
            if (acc > best_s) { best_s = acc; best = j; }
        }
        tested++;
        if (best == i) {
            rank1++;
            if (i == 0) deep_ok = true;
        }
        if (i == 0) deep_row = best;
    }

    const double frac = (double) rank1 / (double) std::max<size_t>(tested, 1);
    LLAMA_LOG_INFO("fold-kv: UNFOLD index self-test (layer %d): retained M = %zu, tested = %zu, rank-1 = %zu (%.1f%%), deep-needle(row0) rank-1 = %s (best row %zu), retained = %.1f MB\n",
            il, M, tested, rank1, 100.0*frac, deep_ok ? "YES" : "NO", deep_row,
            unfold_retained_bytes()/1024.0/1024.0);
    return frac;
}

// REGIME-AWARE-TAU (2026-07-20): summarise this step's score distribution over
// the eligible retained rows. `second` deliberately excludes rows inside the
// winner's own span (+/-span): neighbouring rows of the SAME fact are not
// competitors, and counting them would make every margin ~0.
static void unfold_fill_dist(llama_kv_cache_fold::unfold_hit & hit,
                             const std::vector<float> & rowbest,
                             const std::vector<float> & ret_pos,
                             double span_radius) {
    double sum = 0.0, sum2 = 0.0;
    int64_t n = 0;
    float second = -1.0f;
    for (size_t i = 0; i < rowbest.size(); ++i) {
        if (rowbest[i] < -1.5f) {
            continue; // row was excluded (sink guard / already-claimed span)
        }
        sum  += rowbest[i];
        sum2 += (double) rowbest[i]*rowbest[i];
        n++;
        if (hit.row >= 0 && i < ret_pos.size() &&
            std::abs((double) ret_pos[i] - hit.pos) <= span_radius) {
            continue; // inside the winner's own span
        }
        if (rowbest[i] > second) {
            second = rowbest[i];
        }
    }
    if (n > 0) {
        const double m = sum / (double) n;
        hit.mean = (float) m;
        hit.sd   = (float) std::sqrt(std::max(0.0, sum2/(double) n - m*m));
    }
    hit.second = second;
    hit.n_rows = n;
}

// Default (no env set) is EXACTLY the shipped rule: score > tau. Every
// regime-aware rule is opt-in via LLAMA_FOLD_UNFOLD_REGIME.
bool llama_kv_cache_fold::unfold_gate_pass(const unfold_hit & h) const {
    if (h.il < 0 || h.row < 0) {
        return false;
    }
    static const char * regime = std::getenv("LLAMA_FOLD_UNFOLD_REGIME");
    if (regime == nullptr) {
        return h.score > fold_unfold_tau;
    }
    static const float zk     = std::getenv("LLAMA_FOLD_UNFOLD_ZK")     ? std::atof(std::getenv("LLAMA_FOLD_UNFOLD_ZK"))     : 3.0f;
    static const float mrg    = std::getenv("LLAMA_FOLD_UNFOLD_MARGIN") ? std::atof(std::getenv("LLAMA_FOLD_UNFOLD_MARGIN")) : 0.05f;
    static const float rat    = std::getenv("LLAMA_FOLD_UNFOLD_RATIO")  ? std::atof(std::getenv("LLAMA_FOLD_UNFOLD_RATIO"))  : 1.15f;
    static const float floorv = std::getenv("LLAMA_FOLD_UNFOLD_FLOOR")  ? std::atof(std::getenv("LLAMA_FOLD_UNFOLD_FLOOR"))  : 0.25f;
    static const std::string r(regime);
    if (h.score <= floorv || h.n_rows < 2) {
        return false;
    }
    if (r == "z")       return h.z() >= zk;
    if (r == "margin")  return h.margin() >= mrg;
    if (r == "ratio")   return h.ratio() >= rat;
    if (r == "zmargin") return h.z() >= zk && h.margin() >= mrg;
    return h.score > fold_unfold_tau; // unknown regime name -> shipped rule
}

// HEAD-BIAS DIAGNOSTIC (2026-07-20, LLAMA_FOLD_UNFOLD_ROWDUMP=<layer>): dump
// the per-row best cosine against true position for one layer, so the slot
// profile of the SCORES (not just of the fires) can be measured directly.
// Pure instrumentation: no effect on scoring or gating.
static void unfold_rowdump(int32_t il, const std::vector<float> & rowbest,
                           const std::vector<float> & ret_pos) {
    static const char * rd = std::getenv("LLAMA_FOLD_UNFOLD_ROWDUMP");
    if (rd == nullptr) {
        return;
    }
    // V12 LAYER-SIGNAL (2026-07-20): "all" (or a negative layer) dumps EVERY
    // fold layer in one pass, so a per-layer signal study needs one prefill
    // instead of one per layer. The layer id is already printed on the line.
    // Still pure instrumentation, still default off.
    static const bool all  = (rd[0] == 'a' || rd[0] == 'A' || rd[0] == '-');
    static const int  want = std::atoi(rd);
    if (!all && il != want) {
        return;
    }
    std::string line;
    char buf[64];
    for (size_t i = 0; i < rowbest.size(); ++i) {
        if (rowbest[i] < -1.5f) {
            continue;
        }
        snprintf(buf, sizeof(buf), "%.0f:%.4f ", i < ret_pos.size() ? (double) ret_pos[i] : -1.0,
                 (double) rowbest[i]);
        line += buf;
    }
    LLAMA_LOG_INFO("fold-kv: unfold rowdump L%d %s\n", il, line.c_str());
}

llama_kv_cache_fold::unfold_hit llama_kv_cache_fold::unfold_index_top1(
        int32_t il, const float * q_roped, uint32_t n_head,
        const std::vector<double> & excl_pos,
        llama_pos q_pos) const {
    unfold_hit hit;
    hit.il = il; // caller already knows which layer it asked to score; carry
                 // it through so a caller aggregating hits across many
                 // (position, layer) pairs (fold_unfold_prompt_tail) can still
                 // report which layer won, without a parallel array.

    auto its = fold_layers.find(il);
    auto iti = unfold_idx.find(il);
    if (its == fold_layers.end() || iti == unfold_idx.end()) {
        return hit;
    }
    const auto & st  = its->second;
    const auto & idx = iti->second;

    const size_t M   = idx.n;
    const uint32_t d = st.d;
    const size_t row = (size_t) st.n_kv * d;
    if (M == 0 || n_head == 0) {
        return hit;
    }
    GGML_ASSERT(n_head % st.n_kv == 0);
    const uint32_t n_groups = n_head / st.n_kv;

    // C4-MN fix: skip rows already claimed by a higher-ranked hit this step
    // (within +/-fold_unfold_span of an excluded position) so a second/third
    // top-K pass finds a genuinely DIFFERENT needle's span instead of another
    // row inside the one already selected.
    const double excl_radius = (double) fold_unfold_span + 0.5;

    // v1.1 opt-in fast path: score compact B=32 4-bit Clean Pre-RoPE IR block radar!
    static const bool use_ir_radar = llama_fold_env_enabled("LLAMA_FOLD_IR_BLOCK_INDEX");
    if (use_ir_radar && idx.ir_radar.n_blocks() > 0) {
        static const bool content_frame = std::getenv("LLAMA_FOLD_UNFOLD_CONTENT_FRAME") != nullptr;
        const float * q_ptr = q_roped;
        std::vector<float> q_unroped;
        // If q_roped carries post-RoPE queries, invert RoPE at -q_pos to match pre-RoPE IR centroids
        if (!content_frame && q_pos >= 0) {
            const int64_t n_dims = hparams.n_rot(il);
            if (n_dims > 0 && n_dims <= (int64_t) d && (n_dims % 2) == 0) {
                const float freq_base  = fold_rope_freq_base  > 0.0f ? fold_rope_freq_base  : hparams.rope_freq_base_train;
                const float freq_scale = fold_rope_freq_scale > 0.0f ? fold_rope_freq_scale : hparams.rope_freq_scale_train;
                const float * ff = const_cast<llama_kv_cache_fold *>(this)->get_freq_factors(il);
                const double theta_scale = pow((double) freq_base, -2.0 / (double) n_dims);
                q_unroped.assign(q_roped, q_roped + (size_t) n_head * d);
                for (uint32_t h = 0; h < n_head; ++h) {
                    const float * s = q_roped + (size_t) h * d;
                    float       * o = q_unroped.data() + (size_t) h * d;
                    double theta = -(double) q_pos;
                    for (int64_t i0 = 0; i0 < n_dims; i0 += 2) {
                        const int64_t ic = i0 / 2;
                        const float f = ff ? ff[ic] : 1.0f;
                        const float t = freq_scale * (float) (theta / f);
                        const float cos_t = cosf(t);
                        const float sin_t = sinf(t);
                        const float x0 = s[ic];
                        const float x1 = s[ic + n_dims / 2];
                        o[ic]              = x0 * cos_t - x1 * sin_t;
                        o[ic + n_dims / 2] = x0 * sin_t + x1 * cos_t;
                        theta *= theta_scale;
                    }
                }
                q_ptr = q_unroped.data();
            }
        }
        idx.ir_radar.score_query(
                q_ptr, n_head, d, excl_pos, excl_radius,
                hit.score, hit.row, hit.pos, hit.mean, hit.sd, hit.second, hit.n_rows,
                &st, unfold_sink_guard());
        return hit;
    }
    auto is_excluded = [&](float p) {
        for (double ep : excl_pos) {
            if (std::abs((double) p - ep) <= excl_radius) {
                return true;
            }
        }
        return false;
    };

    // L2-normalize the query heads once
    std::vector<float> qh((size_t) n_head*d);
    for (uint32_t h = 0; h < n_head; ++h) {
        const float * s = q_roped + (size_t) h*d;
        float * o = qh.data() + (size_t) h*d;
        double nrm = 0.0;
        for (uint32_t c = 0; c < d; ++c) nrm += (double) s[c]*s[c];
        const float inv = nrm > 0.0 ? (float) (1.0/std::sqrt(nrm)) : 0.0f;
        for (uint32_t c = 0; c < d; ++c) o[c] = s[c]*inv;
    }

    // cosine top-1: head h is scored against kv head (h / n_groups). Both the
    // query heads (qh) and the retained keys (idx.kr, per-kv-head) are already
    // L2-normalized, so the dot product IS the cosine.
    // attention-sink positions (the first few tokens) carry an anomalous,
    // query-independent key direction that dominates cosine without any
    // content routing — exclude them as unfold candidates (documented
    // deviation; the E2B reference did not need this, the 26B does).

    // REGIME-AWARE-TAU: per-row best cosine over heads, kept for every eligible
    // row so the caller can gate on the row's position in THIS step's
    // distribution (z / margin / ratio) rather than on an absolute constant.
    std::vector<float> rowbest((size_t) M, -2.0f);

    // HEAD-BIAS FIX: score against the mean-centred index when it is built.
    const float * KMAT = (idx.nc >= M && !idx.kc.empty()) ? idx.kc.data() : idx.kr.data();

#ifdef LLAMA_FOLD_ACCELERATE
    static const bool force_scalar = std::getenv("LLAMA_FOLD_UNFOLD_SCALAR") != nullptr;
    if (!force_scalar) {
    // U2a: ONE BLAS GEMM per kv head replaces the O(M * n_head * d) scalar
    // scan. For kv head g, Kg is the [M x d] sub-block of the retained-key
    // matrix (row stride = row = n_kv*d, column offset g*d) and Qg is the
    // [n_groups x d] block of query heads that map to g (heads g*n_groups ..
    // (g+1)*n_groups, contiguous in qh). scores = Kg @ Qg^T is [M x n_groups];
    // the global argmax over (g, i, local head) is the top-1.
    std::vector<float> scores((size_t) M * n_groups);
    for (uint32_t g = 0; g < st.n_kv; ++g) {
        const float * A = KMAT + (size_t) g*d;                   // M x d,        lda = row
        const float * B = qh.data() + (size_t) g*n_groups*d;     // n_groups x d, ldb = d
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    (int) M, (int) n_groups, (int) d,
                    1.0f, A, (int) row, B, (int) d,
                    0.0f, scores.data(), (int) n_groups);
        for (size_t i = 0; i < M; ++i) {
            if (st.ret_pos[i] < (float) unfold_sink_guard() || is_excluded(st.ret_pos[i])) {
                continue;
            }
            const float * srow = scores.data() + i*n_groups;
            for (uint32_t hh = 0; hh < n_groups; ++hh) {
                if (srow[hh] > rowbest[i]) {
                    rowbest[i] = srow[hh];
                }
                if (srow[hh] > hit.score) {
                    hit.score = srow[hh];
                    hit.row   = (int64_t) i;
                    hit.pos   = (double) st.ret_pos[i];
                }
            }
        }
    }
    unfold_rowdump(il, rowbest, st.ret_pos);
    // TRIGGER-FIX (3): span-mean replaces the row argmax AND recomputes the
    // gate distribution over windows; only fall back to the row-level dist when
    // span-mean is off or could not apply.
    if (!unfold_apply_span_mean(hit, rowbest, st.ret_pos)) {
        unfold_fill_dist(hit, rowbest, st.ret_pos, (double) fold_unfold_span + 0.5);
    }
    return hit;
    }
#endif
    // scalar fallback (non-Accelerate builds, or LLAMA_FOLD_UNFOLD_SCALAR=1)
    for (size_t i = 0; i < M; ++i) {
        if (st.ret_pos[i] < (float) unfold_sink_guard() || is_excluded(st.ret_pos[i])) {
            continue;
        }
        const float * krow = KMAT + i*row;
        for (uint32_t h = 0; h < n_head; ++h) {
            const uint32_t g = h / n_groups;
            const float * kk = krow + (size_t) g*d;
            const float * qq = qh.data() + (size_t) h*d;
            float s = 0.0f;
            for (uint32_t c = 0; c < d; ++c) s += qq[c]*kk[c];
            if (s > rowbest[i]) {
                rowbest[i] = s;
            }
            if (s > hit.score) {
                hit.score = s;
                hit.row   = (int64_t) i;
                hit.pos   = (double) st.ret_pos[i];
            }
        }
    }
    unfold_rowdump(il, rowbest, st.ret_pos);
    // TRIGGER-FIX (3): span-mean replaces the row argmax AND recomputes the
    // gate distribution over windows; only fall back to the row-level dist when
    // span-mean is off or could not apply.
    if (!unfold_apply_span_mean(hit, rowbest, st.ret_pos)) {
        unfold_fill_dist(hit, rowbest, st.ret_pos, (double) fold_unfold_span + 0.5);
    }
    return hit;
}
