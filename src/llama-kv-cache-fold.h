#pragma once

#include "llama-kv-cache.h"
#include "llama-fold-state.h"

#include <map>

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
                      int32_t   fold_rung);

    ~llama_kv_cache_fold() = default;

    // K-shift would rope-shift future bin rows wrongly — permanently off
    bool get_can_shift() const override;

    // cache wipe (warmup, chunk boundaries) also wipes the fold state
    void clear(bool data) override;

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

private:
    const uint32_t fold_exact_window;
    const int32_t  fold_rung; // 0 = floor, 1 = c3l

    std::map<int32_t, llama_fold_layer_state> fold_layers;

    uint64_t fold_tokens_seen = 0;
    uint64_t fold_last_logged = 0;
};
