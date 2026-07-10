#include "llama-kv-cache-fold.h"

#include "llama-impl.h"
#include "llama-model.h"

#include <cstdlib>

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
                  int32_t   fold_rung) :
        llama_kv_cache(model, type_k, type_v, v_trans, offload, unified,
                       kv_size, n_seq_max, n_pad, n_swa, swa_type, filter, reuse),
        fold_exact_window(fold_exact_window),
        fold_rung(fold_rung) {
    GGML_ASSERT(n_seq_max == 1 && "fold-kv supports only a single sequence");

    LLAMA_LOG_INFO("%s: fold-KV base cache: exact_window = %u, rung = %s (M1: fold state maintained, read path stock)\n",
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
    fold_tokens_seen = 0;
    fold_last_logged = 0;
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
    }
    GGML_ASSERT(st.n_kv == n_kv_heads && st.d == head_dim);

    // graph capture layout: [head_dim, n_kv_heads, n_tokens] contiguous f32,
    // i.e. token t's row for head h starts at (t*n_kv_heads + h)*head_dim —
    // exactly the [n_kv * d] per-token layout the fold state wants.
    const size_t row = (size_t) n_kv_heads * head_dim;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        st.append(k + t*row, v + t*row, (double) pos[t]);
    }

    if (il == fold_layers.begin()->first) {
        // count tokens once (per the first committed layer)
        fold_tokens_seen += n_tokens;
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
