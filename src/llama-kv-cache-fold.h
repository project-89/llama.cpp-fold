#pragma once

#include "llama-kv-cache.h"
#include "llama-fold-state.h"

#include <map>
#include <vector>

//
// llama_kv_cache_fold
//
// CLR fold-KV: O(log T) geometric-fold KV cache for the full-attention (iswa
// base) layers. Constructed as the BASE child of llama_kv_cache_iswa when
// cparams.fold_kv is enabled.
//
// M0: pure pass-through — stock llama_kv_cache behavior for all storage and
//     reads (bit-exact), with K-shift and multi-sequence disabled.
// M1: additionally maintains host-side fold state (shadow exact ring +
//     monoid-moment bins, see llama-fold-state.h) fed from content-frame
//     (pre-RoPE, pre-RR) K/V captured out of the graph. The fold state is
//     NOT yet consumed by the read path (that is M2).
//

class llama_kv_cache_fold : public llama_kv_cache {
public:
    llama_kv_cache_fold(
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
                         bool   fold_unfold      = false,
                        float   fold_unfold_tau  = 0.0f,
                      int32_t   fold_unfold_span = 0,
                        float   fold_rope_freq_base  = 0.0f,
                        float   fold_rope_freq_scale = 0.0f);

    ~llama_kv_cache_fold() = default;

    // K-shift would rope-shift future bin rows wrongly — permanently off
    bool get_can_shift() const override;

    //
    // M2: the decode fold is LIVE — bins feed attention
    //
    // Cell layout (single stream): [0 .. W) exact ring (roped+RR quantized
    // rows, stock graph writes at cell = pos mod W), [W .. W+FOLD_BINS_MAX)
    // bin cells (host-uploaded mean rows, roped at rep_pos + RR block-wise).
    //

    static constexpr uint32_t FOLD_BINS_MAX   = 24; // popcount bound: supports 2^24 folded tokens
    // C4-MN fix (2026-07-18): was 64 -- barely more than ONE fire's span width
    // (2*span+1 = 49 @ span=24), so a second competing needle's fire evicted
    // almost the entire first needle's span. Raised to fit FOLD_UNFOLD_TOPK
    // concurrent spans with headroom (see fold_unfold_step top-K firing).
    static constexpr uint32_t FOLD_UNFOLD_CAP  = 192; // max exact rows re-uploaded by the unfold controller
    static constexpr uint32_t FOLD_UNFOLD_TOPK = 3;   // concurrent distinct-span triggers per decode step (was top-1)
    static constexpr uint32_t FOLD_UNFOLD_SINK_GUARD = 4; // exclude these first (attention-sink) positions from the index
    // C4 prompt-side-trigger fix (2026-07-18): during prefill, score the last
    // this-many positions of the CURRENT llama_decode() call's prompt (the
    // question typically ends it) against the retained-key index and fire
    // matched spans BEFORE generation starts -- closes the one-step-delayed
    // decode-side trigger's structural gap (mechanism #2, see
    // coherence-lattice-compression/docs/FOLD_MULTINEEDLE_FIX_2026-07-18.md
    // and FOLD_PROMPTSIDE_TRIGGER_2026-07-18.md) for the first answer
    // token(s). Bounds the O(tail * TOPK * n_fold_layers) prefill scoring
    // cost this adds. LLAMA_FOLD_UNFOLD_NO_PROMPTSIDE=1 disables (A/B).
    static constexpr uint32_t FOLD_UNFOLD_PROMPT_TAIL = 32;

    // ring slot policy: token at pos p goes to cell (p mod W)
    slot_info find_slot(const llama_ubatch & ubatch, bool cont) const override;

    // stock emplacement minus the cross-position purge (which would seq_rm
    // the low-pos bin cells whenever a ring cell is overwritten)
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) override;

    // stock causal mask + additive log(mass) on the visible bin cells
    void set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const override;

    // pre-graph hook (called from llama_context::decode BEFORE process_ubatch):
    // evict the tokens this ubatch will overwrite from the host exact ring
    // into the moment bins (LSM merge), then re-upload the changed bins'
    // mean-K (roped at fractional rep_pos, RR block-wise, quantized) and
    // mean-V (RR block-wise) into the reserved bin cells, and refresh the
    // bin cells' metadata (pos = floor(rep_pos)).
    void fold_pre_ubatch(const llama_ubatch & ubatch);

    // true if this ubatch will evict ring tokens (the caller must then
    // synchronize the backend before fold_pre_ubatch touches cache rows).
    // never true in stock (prefill-harvest) mode: eviction there is host-only
    // (streaming LSM inside fold_commit) and nothing touches cache rows until
    // the post-prefill compaction.
    bool fold_needs_pre_ubatch(const llama_ubatch & ubatch) const {
        if (stock_mode || fold_layers.empty()) {
            return false;
        }
        const auto & st = fold_layers.begin()->second;
        return st.ring.size() + ubatch.n_tokens > fold_exact_window;
    }

    //
    // M3 — prefill harvest + compaction
    //
    // A ubatch larger than the exact window switches the cache into STOCK
    // placement mode (cell = W + BINS_MAX + pos - round_start: transient
    // cells for ONE llama_decode call — the cache is allocated at
    // ~W + BINS_MAX + n_batch, independent of n_ctx; prompts longer than
    // n_batch stream as several batches, each compacted at its end; exact
    // stock prefill within each batch). fold_commit still
    // harvests the content-frame capture host-side (streaming LSM: ring +
    // bins evolve exactly as in per-token decode). After the whole batch is
    // processed, llama_context::decode calls fold_compact() (sched-synced):
    // the last-W quantized rows move into ring cells [0..W), all bins are
    // uploaded to cells [W..W+n_bins), every other cell is cleared, and the
    // cache returns to the M2 ring/decode regime with constant n_kv.
    //

    // true if a stock-mode prefill is pending compaction
    bool fold_needs_compact() const {
        return stock_mode && !fold_layers.empty();
    }

    // post-prefill compaction (caller MUST ggml_backend_sched_synchronize first)
    void fold_compact();

    // cache wipe (warmup, chunk boundaries) also wipes the fold state
    void clear(bool data) override;

    // synchronized suffix rollback inside exact ring (or full wipe); rejects
    // mid-sequence holes and removals touching folded bins atomically
    bool seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) override;

    // fold v1 is single-sequence; position edits are unsupported
    void seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) override;

    // state save/restore unsupported in v1 (would lose the fold state)
    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // fold-specific API (M1)
    //

    // feed one decode step's content-frame K/V for layer il.
    // k, v: [head_dim, n_kv_heads, n_tokens] f32, contiguous (ggml layout:
    // fastest dim first). pos: n_tokens positions.
    void fold_commit(
            int32_t il,
            const float * k,
            const float * v,
            const llama_pos * pos,
            uint32_t n_tokens,
            uint32_t n_kv_heads,
            uint32_t head_dim);

    // log per-layer entry counts (bins, ring) — gated by LLAMA_FOLD_DEBUG
    void fold_debug_log();

    const llama_fold_layer_state * get_fold_state(int32_t il) const;

    uint32_t get_fold_exact_window() const { return fold_exact_window; }
    int32_t  get_fold_rung()         const { return fold_rung; }

    //
    // U0 — index-triggered unfold: host-side cosine key index over the
    // retained exact evicted rows (rope-frame match, RR-invariant).
    //

    bool unfold_enabled() const { return fold_unfold; }

    struct unfold_hit {
        float   score = -1.0f; // best top-1 cosine over all (head, retained row)
        int64_t row   = -1;    // best retained-row index (eviction order)
        double  pos   = -1.0;  // its true position
        int32_t il    = -1;    // which fold layer produced this hit (diagnostic only)
        // REGIME-AWARE-TAU (2026-07-20): the step's own score distribution over
        // the scored retained rows (per-row max over heads), so a gate can ask
        // "does this row STAND OUT here?" instead of "is this cosine large?".
        // A fixed tau serves only one query regime (tau=0.52 was tuned on
        // verbatim codewords, which reach ~0.6; a paraphrase tops out ~0.49).
        float   mean   = 0.0f; // mean of per-row best cosines (eligible rows)
        float   sd     = 0.0f; // population sd of the same
        float   second = -1.0f;// best per-row cosine OUTSIDE +/-span of `row`
        int64_t n_rows = 0;    // eligible rows scored
        float   z() const { return sd > 1e-6f ? (score - mean) / sd : 0.0f; }
        float   margin() const { return second >= 0.0f ? score - second : score; }
        float   ratio()  const { return second > 1e-6f ? score / second : 99.0f; }
    };

    // regime-aware fire gate. Default (no env) == shipped behaviour: score > tau.
    //   LLAMA_FOLD_UNFOLD_REGIME = z | margin | ratio | zmargin
    //   LLAMA_FOLD_UNFOLD_ZK / _MARGIN / _RATIO  — the rule's bound
    //   LLAMA_FOLD_UNFOLD_FLOOR — absolute cosine floor ANDed with the rule
    //                             (suppresses pure-noise firing when nothing
    //                              in the store is relevant at all)
    bool unfold_gate_pass(const unfold_hit & h) const;

    // refresh the per-layer roped+normalized retained-key matrices from the
    // fold state (incremental; ropes only newly-retained rows). Call under the
    // sync rule is NOT required — reads host-side fold state only.
    void unfold_index_sync();

    // top-1 cosine of one full-attention layer's roped query against layer il's
    // retained roped keys (per kv head, GQA-grouped). q_roped: [n_head*d] f32
    // (the graph's Qcur_pos, pre-RR — RR is orthogonal so cosine is invariant).
    // excl_pos: rows within +/-fold_unfold_span of any of these true positions
    // are skipped (used to find the top-K *distinct* spans, one call per rank,
    // rather than K near-duplicate hits inside the same already-claimed span —
    // C4-MN fix, see fold_unfold_step).
    unfold_hit unfold_index_top1(int32_t il, const float * q_roped, uint32_t n_head,
                                  const std::vector<double> & excl_pos = {},
                                  llama_pos q_pos = -1) const;

    //
    // U1 — one decode step's unfold: score each fold layer's roped query
    // against its retained-key index; if the best top-1 cosine exceeds tau,
    // re-upload the matched row +/- span as EXACT rows at their true positions
    // (BROADCAST to all fold layers — position-aligned), monoid-subtracting
    // each from its bin so mass is not double-counted; LRU-refold stale rows.
    // Caller MUST ggml_backend_sched_synchronize first (writes cache rows).
    // q_roped: per fold-layer [n_head*d] f32 roped query for this step.
    void fold_unfold_step(const std::map<int32_t, std::vector<float>> & q_roped,
                          uint32_t n_head, llama_pos q_pos);

    // C4 prompt-side trigger (2026-07-18): score MANY tail-position queries
    // collected during a prefill ubatch's capture (one q_roped map per scored
    // position, as fold_unfold_step's q_roped) TOGETHER against the
    // retained-key index, and fire only the (up to FOLD_UNFOLD_TOPK) best
    // DISTINCT spans across the WHOLE tail -- not per-position. Scoring each
    // tail position independently and firing its own top-K would let up to
    // tail.size() * FOLD_UNFOLD_TOPK distinct candidate spans compete for the
    // FOLD_UNFOLD_CAP slots per prefill (churn far beyond a single decode
    // step); collapsing to one global top-K search over the whole tail keeps
    // the newly-introduced working set within the same budget as one
    // decode-step trigger. `tail` entries are (q_pos, q_roped) in the order
    // they occurred; the LAST entry's q_pos is used as "now" for TTL/
    // last_used bookkeeping on every hit fired (all tail positions are
    // effectively simultaneous from the read side -- generation has not
    // started yet). Caller MUST ggml_backend_sched_synchronize first (writes
    // cache rows); in practice this runs right after fold_compact(), in the
    // same synchronized region (see llama-context.cpp) -- NOT mid-stock-mode
    // (the transient stock-placement cells alias the unfold-slot cell range).
    void fold_unfold_prompt_tail(
            const std::vector<std::pair<llama_pos, std::map<int32_t, std::vector<float>>>> & tail,
            uint32_t n_head);

    // index-correctness self-test (U0 gate b): for a sample of retained rows,
    // query the index with that row's own roped key and confirm it returns
    // rank-1. Also verifies a "deep needle" row (the oldest / farthest-past
    // retained row) is recoverable. Logs a report; returns rank-1 fraction.
    // Mirrors the Python EvictedKeyIndex top-1 test.
    double unfold_index_selftest(int32_t il) const;

    // total retained-store bytes across all fold layers (K+V f16, pos f32)
    size_t unfold_retained_bytes() const;
    size_t unfold_retained_rows()  const {
        return fold_layers.empty() ? 0 : fold_layers.begin()->second.n_retained();
    }

private:
    const uint32_t fold_exact_window;
    const int32_t  fold_rung; // 0 = floor, 1 = c3l

    const bool    fold_unfold      = false;
    const float   fold_unfold_tau  = 0.0f;
    const int32_t fold_unfold_span = 0;

    // Runtime-resolved RoPE base & scale for full-attention layers (matching
    // model.get_rope_freq_base / get_rope_freq_scale in gemma4-iswa.cpp)
    const float   fold_rope_freq_base  = 0.0f;
    const float   fold_rope_freq_scale = 0.0f;

    // per-layer roped + L2-normalized retained-key matrix (the brute-force
    // cosine index). rows extended incrementally as retention grows.
    struct unfold_index_t {
        std::vector<float> kr; // [n * n_kv * d] roped, per-kv-head L2-normalized
        size_t n = 0;          // rows already roped into kr
        // HEAD-BIAS FIX (2026-07-20, LLAMA_FOLD_UNFOLD_CENTER): mean-centred
        // copy of kr. The retained rows share a large query-independent common
        // key direction; an uncentred cosine ranks rows mostly by their
        // projection onto that direction, which is a positional, not semantic,
        // quantity. kc = normalize(kr_i - mean_j kr_j), recomputed whenever n
        // grows. Empty unless the env flag is set.
        std::vector<float> kc;
        size_t nc = 0;         // rows valid in kc
        // v1.1 opt-in (LLAMA_FOLD_IR_BLOCK_INDEX=1): compact B=32 4-bit clean
        // pre-RoPE IR centroid radar (~128x smaller RAM, ~32x fewer dot products).
        llama_fold_ir_block_radar ir_radar;
        std::vector<uint32_t>     ir_dims;
    };
    std::map<int32_t, unfold_index_t> unfold_idx;

    // active unfolded rows (cache-global: broadcast keeps them position-aligned
    // across fold layers). slot u occupies cell W + FOLD_BINS_MAX + u.
    struct unfold_slot {
        int64_t   ret_row   = -1;   // retained-store row index
        double    pos       = 0.0;  // true raw position (used for exact monoid bin refold)
        llama_pos last_used = 0;    // q_pos when last (re)matched
        double    eff_pos   = -1.0; // currently uploaded RoPE/cell position (== pos unless rebased)
    };
    std::vector<unfold_slot> unfold_slots;

    uint64_t unfold_n_fires = 0;
    uint64_t unfold_n_steps = 0;

    // U2a: index-scoring latency accounting (LLAMA_FOLD_UNFOLD_TIMING)
    double   unfold_score_ms_total = 0.0;
    double   unfold_sync_ms_total  = 0.0;
    double   unfold_fire_ms_total  = 0.0;
    uint64_t unfold_score_calls    = 0;

    // U3 diagnostic: fire-path sub-stage breakdown (LLAMA_FOLD_UNFOLD_TIMING)
    double   unfold_fire_getret_ms_total  = 0.0; // unpack (dequant) retained row
    double   unfold_fire_rr_ms_total      = 0.0; // memo lookup/fill: rope + RR block rotation on miss (K+V)
    double   unfold_fire_upload_ms_total  = 0.0; // quantize + tensor_set (K+V)
    double   unfold_fire_binadj_ms_total  = 0.0; // bin monoid subtract
    double   unfold_fire_flush_ms_total   = 0.0; // unfold_flush_bins() at end of fire
    uint64_t unfold_fire_rows_total       = 0;   // (layer, row) upload count (n_new * n_layers)
    uint64_t unfold_fire_rows_memo_hit    = 0;   // U3: served from the roped+RR memo (no recompute)

    // U3 diagnostic: unfold_flush_bins() is called once per EVICTION (not
    // just once per fire event) whenever the active-slot pool (FOLD_UNFOLD_CAP)
    // is full and a new row needs a slot — this global counter/timer covers
    // every call site (fire-loop eviction, TTL refold, end-of-fire flush).
    double   unfold_flush_all_ms_total = 0.0;
    uint64_t unfold_flush_all_calls    = 0;
    uint64_t unfold_evict_calls        = 0; // unfold_refold_slots() invocations (any reason)

    // U3 — fire-path memoization: cache the prepared (roped, RR'd) row bytes
    // per (layer, retained-row) so a row that fires again after being
    // TTL-evicted skips rope+RR recompute (upload becomes tensor_set-only,
    // ~0.6 ms measured). Bounded LRU (size cap below); invalidated whenever
    // the retained store is compacted/rewritten (fold_compact, clear).
    static constexpr size_t FOLD_MEMO_CAP = 256;
    struct unfold_memo_entry {
        int64_t   ret_row = -1; // retained-store row index this entry caches (-1 = empty)
        uint64_t  epoch   = 0;  // retained-store epoch this was computed against (invalidated on compaction)
        std::vector<float> k_out; // roped + RR'd K row, ready for upload_k_row
        std::vector<float> v_out; // RR'd V row, ready for upload_v_row
        uint64_t  lru_stamp = 0;
    };
    // per fold layer: map ret_row -> slot index into a fixed-capacity LRU vector
    std::map<int32_t, std::vector<unfold_memo_entry>> unfold_memo;
    std::map<int32_t, std::map<int64_t, size_t>>      unfold_memo_index; // ret_row -> slot
    uint64_t unfold_memo_clock  = 0; // monotonic LRU stamp
    uint64_t unfold_store_epoch = 0; // bumped whenever the retained store is invalidated

    // look up / insert the memoized roped+RR'd row for (il, r); computes and
    // inserts on miss. Returns pointers valid until the next memo mutation.
    void unfold_memo_get(int32_t il, llama_fold_layer_state & st, int64_t r, double pos,
                         const float * k_raw, const float * v_raw,
                         const float ** k_out, const float ** v_out);

    // subtract (sign=-1) or re-add (sign=+1) one row's moments from the bin
    // whose position span contains pos; marks that bin dirty for re-upload.
    void unfold_bin_adjust(llama_fold_layer_state & st, const float * k, const float * v,
                           double pos, double sign);

    // unpack retained row r (content frame f16 -> f32) for layer il
    void unfold_get_retained(int32_t il, int64_t r, std::vector<float> & k, std::vector<float> & v) const;

    // re-upload dirty bins for all fold layers + refresh the mask snapshot
    void unfold_flush_bins();

    // U2b: suppress (log-mass -> -inf) any bin that currently has an exact row
    // unfolded from it — removes the residual-bin softmax competition on the
    // hardest recall tokens. Re-applied at every bin_log_mass finalize site.
    void apply_bin_suppression();

    // refold (re-fold + free) the given slot indices across all layers
    void unfold_refold_slots(const std::vector<size_t> & slot_idx);

    // shared TTL-staleness pass: refold any active unfold slot untouched for
    // more than `ttl` steps relative to q_pos ("now"). Factored out of
    // fold_unfold_step so fold_unfold_prompt_tail can reuse the identical
    // policy.
    void unfold_ttl_refold(llama_pos q_pos);

    // shared FIRE step: unfold every hit's matched row +/- span (broadcast to
    // all fold layers), batched into ONE eviction/upload pass regardless of
    // how many hits. Factored out of fold_unfold_step (the "3) FIRE" block)
    // so fold_unfold_prompt_tail can fire its own (<= FOLD_UNFOLD_TOPK) hits
    // through the identical, already-verified batching/memoization path.
    void unfold_fire_hits(const std::vector<unfold_hit> & hits, llama_pos q_pos);

    std::map<int32_t, llama_fold_layer_state> fold_layers;

    uint64_t fold_tokens_seen = 0;
    uint64_t fold_last_logged = 0;

    // number of bin cells currently populated (metadata set) in the cache
    size_t bins_in_cells = 0;

    // log(mass) of the bins as UPLOADED (the mask must bias with the masses
    // of the rows actually in the cache — in stock mode the host bins run
    // ahead of the uploaded snapshot until compaction)
    std::vector<float> bin_log_mass;

    // M3 stock (prefill-harvest) mode: entered by find_slot on the first
    // ubatch larger than the window, cleared by fold_compact(). mutable:
    // find_slot is const (and runs in prepare()'s dry-run, which sees the
    // same real ubatches).
    mutable bool      stock_mode = false;
    mutable llama_pos stock_round_min_pos = 0; // first pos placed in this stock round

    // one-time numerical verification of the host rope+RR pipeline against a
    // graph-written cache row, before the first bin upload
    bool rr_verified = false;

    // host copies of per-layer rope_freqs freq-factors (lazily downloaded)
    std::map<int32_t, std::vector<float>> rope_freq_factors;

    // helpers (M2)
    const float * get_freq_factors(int32_t il);

    // NEOX rope of a [n_kv*d] content-frame row at (possibly fractional) pos,
    // replicating ggml_rope_ext semantics (ext_factor = 0 path)
    void host_rope_row(int32_t il, const float * src, float * dst, double pos) const;

    // CLR RR applied BLOCK-WISE (rot is [hd, hd] with hd = scalar
    // n_embd_head_k = 256 on gemma4-26B, applied to each 256-block of the row)
    void host_rr_row(const float * src, float * dst, size_t n) const;

    // quantize + upload one K (and one V) row into cell `cell` of layer il
    void upload_k_row(int32_t il, uint32_t cell, const float * row_f32);
    void upload_v_row(int32_t il, uint32_t cell, const float * row_f32);

    void upload_dirty_bins(int32_t il, llama_fold_layer_state & st);

    // cell: where the graph wrote the newest ring token (pos % W in ring
    // mode, pos in stock/prefill mode)
    void verify_rr_pipeline(uint32_t cell);
};
