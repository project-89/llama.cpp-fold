// Regression tests for Fold-KV runtime hazards:
//   1. Fail-closed admission gate (reject Gemma 3, non-ISWA, n_seq_max > 1, YaRN RoPE)
//   2. Host RoPE parity under native, linear-scaled, and custom-base RoPE parameters
//   3. Synchronized seq_rm (exact-ring suffix rollback + continuation past eviction,
//      full wipe, and atomic ISWA rejection of holes or removals into folded bins)

#define main static original_arch_test_main
#include "test-llama-archs.cpp"
#undef main

#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-fold.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

static int n_fail = 0;

#define CHECK(cond) \
    do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); n_fail++; } } while (0)

static void fixture_weights(ggml_tensor * t, void * seed) {
    if (std::strstr(t->name, "rope_freqs")) {
        std::vector<float> ones(ggml_nelements(t), 1.0f);
        CHECK(t->type == GGML_TYPE_F32);
        ggml_backend_tensor_set(t, ones.data(), 0, ggml_nbytes(t));
    } else {
        set_tensor_data(t, seed);
    }
}

static llama_model_ptr make_fixture(llm_arch arch) {
    auto gg = get_gguf_ctx(arch, false);
    if (arch == LLM_ARCH_GEMMA4) {
        const uint32_t mask[] = { 1, 0 };
        gguf_set_val_u32(gg.get(), "gemma4.context_length", 1024);
        gguf_set_arr_data(gg.get(), "gemma4.attention.sliding_window_pattern", GGUF_TYPE_UINT32, mask, 2);
        gguf_set_val_u32(gg.get(), "gemma4.embedding_length_per_layer_input", 0);
        gguf_set_val_u32(gg.get(), "gemma4.attention.key_length_swa", 128);
        gguf_set_val_u32(gg.get(), "gemma4.attention.value_length_swa", 128);
    }
    auto p = llama_model_default_params();
    p.progress_callback = silent_model_load_progress;
    p.n_gpu_layers = 0;
    size_t seed = 918031;
    llama_model_ptr m(llama_model_init_from_user(gg.get(), fixture_weights, &seed, p));
    CHECK(bool(m));
    return m;
}

static llama_context_ptr make_ctx(
        llama_model * m,
        bool fold,
        llama_rope_scaling_type rope_type = LLAMA_ROPE_SCALING_TYPE_LINEAR,
        float rope_scale = 1.0f,
        float rope_base = 0.0f,
        float yarn_ext = 0.0f,
        int n_seq = 1,
        uint32_t window = 256) {
    auto p = llama_context_default_params();
    p.rope_scaling_type = rope_type;
    p.rope_freq_scale   = rope_scale;
    p.rope_freq_base    = rope_base;
    p.yarn_ext_factor   = yarn_ext;
    p.n_threads = p.n_threads_batch = 1;
    p.n_ctx = 1024;
    p.n_batch = 512;
    p.n_ubatch = 512;
    p.swa_full = false;
    p.n_seq_max = n_seq;
    p.fold_kv = fold;
    p.fold_exact_window = window;
    return llama_context_ptr(llama_init_from_model(m, p));
}

static llama_kv_cache_iswa * get_iswa(llama_context * c) {
    auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(llama_get_memory(c));
    CHECK(iswa != nullptr);
    return iswa;
}

static llama_kv_cache_fold * get_fold(llama_context * c) {
    auto * iswa = get_iswa(c);
    auto * b = iswa ? dynamic_cast<llama_kv_cache_fold *>(iswa->get_base()) : nullptr;
    CHECK(b != nullptr);
    return b;
}

static std::vector<float> decode_step(llama_context * ctx, llama_token * t, int n) {
    const int rc = llama_decode(ctx, llama_batch_get_one(t, n));
    CHECK(rc == 0);
    const float * p = llama_get_logits_ith(ctx, -1);
    CHECK(p != nullptr);
    std::vector<float> out(128, 0.0f);
    if (p) {
        for (int i = 0; i < 128; ++i) {
            CHECK(std::isfinite(p[i]));
            out[i] = p[i];
        }
    }
    return out;
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    double e = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        e = std::max(e, std::fabs(double(a[i] - b[i])));
    }
    return e;
}

static void test_admission_gates(llama_model * g4) {
    // Multi-sequence rejected
    CHECK(!make_ctx(g4, true, LLAMA_ROPE_SCALING_TYPE_LINEAR, 1.0f, 0.0f, 0.0f, 2));

    // YaRN RoPE scaling rejected (yarn_ext_factor != 0)
    CHECK(!make_ctx(g4, true, LLAMA_ROPE_SCALING_TYPE_YARN, 0.5f, 0.0f, 1.0f, 1));

    // Non-ISWA architecture rejected
    auto plain = make_fixture(LLM_ARCH_LLAMA);
    CHECK(!make_ctx(plain.get(), true));

    // Gemma 3 ISWA rejected (capture hooks only implemented for Gemma 4)
    auto g3 = make_fixture(LLM_ARCH_GEMMA3);
    CHECK(!make_ctx(g3.get(), true));
}

static void test_rope_and_seq_rm(llama_model * g4, float rope_scale, float rope_base) {
    auto stock = make_ctx(g4, false, LLAMA_ROPE_SCALING_TYPE_LINEAR, rope_scale, rope_base, 0.0f, 1, 256);
    auto fold  = make_ctx(g4, true,  LLAMA_ROPE_SCALING_TYPE_LINEAR, rope_scale, rope_base, 0.0f, 1, 256);
    CHECK(bool(stock) && bool(fold));
    if (!stock || !fold) return;

    auto * iswa = get_iswa(fold.get());
    auto * bank = get_fold(fold.get());
    auto tokens = get_tokens(400, 128, 91552);

    // Prefill 320 tokens -> 64 folded + 256 exact ring; runs verify_rr_pipeline internally
    auto y_stock = decode_step(stock.get(), tokens.data(), 320);
    auto y_fold  = decode_step(fold.get(),  tokens.data(), 320);
    CHECK(max_abs_diff(y_stock, y_fold) < 1e-4);

    // Decode 17 steps (320..336) -> n_folded = 81, ring = [81..336]
    double dec_err = 0.0;
    for (int i = 320; i < 337; ++i) {
        auto ys = decode_step(stock.get(), &tokens[i], 1);
        auto yf = decode_step(fold.get(),  &tokens[i], 1);
        dec_err = std::max(dec_err, max_abs_diff(ys, yf));
    }
    CHECK(dec_err < 1e-3);

    const auto * st = bank->get_fold_state(1);
    CHECK(st && st->n_folded == 81 && st->ring.size() == 256 && st->total_tokens == 337);

    auto * mem = llama_get_memory(fold.get());

    // 1. Mid-sequence hole MUST be rejected atomically (neither base nor SWA mutated)
    CHECK(!llama_memory_seq_rm(mem, 0, 200, 210));
    CHECK(iswa->get_base()->seq_pos_max(0) == 336);
    CHECK(iswa->get_swa()->seq_pos_max(0)  == 336);
    CHECK(bank->get_fold_state(1)->total_tokens == 337);

    // 2. Removal reaching into folded bins (< ring_lo = 81) MUST be rejected atomically
    CHECK(!llama_memory_seq_rm(mem, 0, 10, -1));
    CHECK(iswa->get_base()->seq_pos_max(0) == 336);
    CHECK(iswa->get_swa()->seq_pos_max(0)  == 336);
    CHECK(bank->get_fold_state(1)->total_tokens == 337);

    // 3. Exact-ring suffix rollback [329, +inf) MUST succeed and synchronize host shadow
    CHECK(llama_memory_seq_rm(mem, 0, 329, -1));
    st = bank->get_fold_state(1);
    CHECK(llama_memory_seq_pos_max(mem, 0) == 328);
    CHECK(iswa->get_base()->seq_pos_max(0) == 328);
    CHECK(iswa->get_swa()->seq_pos_max(0)  == 328);
    CHECK(st && st->total_tokens == 329 && st->ring.size() == 248);
    CHECK(st && st->ring.front().pos == 81.0 && st->ring.back().pos == 328.0);

    // 4. Resume replacement token at 329 and continue past 336 to trigger new evictions (329..340)
    llama_token replacement = (tokens[329] + 37) % 128;
    decode_step(fold.get(), &replacement, 1);
    int copies_329 = 0, stale_after_329 = 0;
    for (const auto & t : bank->get_fold_state(1)->ring) {
        if (t.pos == 329.0) copies_329++;
        if (t.pos > 329.0)  stale_after_329++;
    }
    CHECK(copies_329 == 1 && stale_after_329 == 0);

    for (int i = 330; i <= 340; ++i) {
        llama_token tok = (tokens[i] + 11) % 128;
        decode_step(fold.get(), &tok, 1);
    }
    st = bank->get_fold_state(1);
    CHECK(st && st->ring.size() == 256);
    CHECK(st && st->n_folded == 85 && st->total_tokens == 341);
    CHECK(st && st->ring.front().pos == 85.0 && st->ring.back().pos == 340.0);
    CHECK(llama_memory_seq_pos_max(mem, 0) == 340);

    // 5. Full wipe via seq_rm(0, 0, -1) MUST clear host fold state and allow exact replay
    CHECK(llama_memory_seq_rm(mem, 0, 0, -1));
    CHECK(bank->get_fold_state(1) == nullptr);
    auto y_replay = decode_step(fold.get(), tokens.data(), 320);
    CHECK(max_abs_diff(y_fold, y_replay) == 0.0);
}

int main() {
    llama_backend_init();

    auto g4 = make_fixture(LLM_ARCH_GEMMA4);
    test_admission_gates(g4.get());
    test_rope_and_seq_rm(g4.get(), 1.0f, 0.0f);       // native RoPE
    test_rope_and_seq_rm(g4.get(), 0.5f, 0.0f);       // linear-scaled RoPE
    test_rope_and_seq_rm(g4.get(), 0.5f, 500000.0f);  // linear-scaled + custom freq_base

    llama_backend_free();

    if (n_fail == 0) {
        printf("test-fold-runtime-hazards: all tests passed\n");
        return 0;
    }
    printf("test-fold-runtime-hazards: %d FAILURES\n", n_fail);
    return 1;
}
