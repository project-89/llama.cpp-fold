#pragma once

#include "llama.h"

#include <cstdint>

#define LLAMA_MAX_SEQ 256

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_gdn_ar;       // use fused gated delta net (autoregressive)
    bool fused_gdn_ch;       // use fused gated delta net (chunked)
    bool auto_fgdn;
    bool no_perf;
    bool warmup;
    bool op_offload;
    bool kv_unified;
    bool pipeline_parallel;

    // CLR: Layer-skip early-exit self-speculative decoding.
    // 0 = use full hparams.n_layer (normal verifier).
    // >0 = stop the per-layer build loop after this many layers and apply
    // final norm + lm_head early. Used to construct a "draft" context that
    // shares model weights with the verifier but iterates fewer layers.
    // Frozen at context-init (graph reservation pins the loop bound).
    uint32_t clr_n_layer_draft;

    // CLR fold-KV: O(log T) geometric-fold base (full-attention) KV cache.
    bool     fold_kv;           // enable the fold cache for the iswa base child
    uint32_t fold_exact_window; // number of most-recent tokens kept exact
    int32_t  fold_rung;         // 0 = floor (log-mass only), 1 = c3l (adds diagonal 2nd moment)
    bool     fold_unfold;       // index-triggered unfold: retain evicted exact rows + re-upload on a cosine hit
    float    fold_unfold_tau;   // top-1 cosine trigger threshold (rope frame)
    int32_t  fold_unfold_span;  // +/- neighbours re-uploaded around a matched row

    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;
};
