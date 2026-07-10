// fold-bench: decode-latency probe for the CLR fold-KV cache.
//
// Loads the model, feeds a short prompt, then greedy-decodes N tokens one at
// a time (the true decode path), reporting tokens/sec per 512-token bucket so
// the context-depth dependence is visible.
//
// usage: llama-fold-bench -m model.gguf [-n n_decode] [-c n_ctx] [-p "prompt"]
//        [--fold-kv] [--fold-exact-window N]

#include "llama.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    std::string model_path;
    std::string prompt = "Call me Ishmael. Some years ago -- never mind how long precisely --";
    int n_decode = 4096;
    int n_ctx    = 8192;
    bool fold_kv = false;
    uint32_t fold_exact_window = 256;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) { model_path = argv[++i]; }
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) { prompt = argv[++i]; }
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) { n_decode = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-c") && i + 1 < argc) { n_ctx = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--fold-kv")) { fold_kv = true; }
        else if (!strcmp(argv[i], "--fold-exact-window") && i + 1 < argc) { fold_exact_window = atoi(argv[++i]); }
        else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 1; }
    }
    if (model_path.empty()) { fprintf(stderr, "usage: %s -m model.gguf [-n N] [-c CTX] [--fold-kv]\n", argv[0]); return 1; }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { fprintf(stderr, "failed to load model\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx    = n_ctx;
    cparams.n_batch  = 512;
    cparams.n_ubatch = 512;
    cparams.n_seq_max = 1;
    cparams.fold_kv = fold_kv;
    cparams.fold_exact_window = fold_exact_window;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "failed to create context\n"); return 1; }

    // tokenize the prompt
    std::vector<llama_token> toks(1024);
    int n_tok = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), (int) toks.size(), true, false);
    if (n_tok <= 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
    toks.resize(n_tok);
    fprintf(stderr, "fold-bench: prompt tokens = %d, decode = %d, n_ctx = %d, fold = %d (W = %u)\n",
            n_tok, n_decode, n_ctx, (int) fold_kv, fold_exact_window);

    // prefill
    llama_batch batch = llama_batch_get_one(toks.data(), n_tok);
    if (llama_decode(ctx, batch)) { fprintf(stderr, "prefill failed\n"); return 1; }

    // greedy decode loop with per-bucket timing
    const int bucket = 512;
    int pos = n_tok;
    auto t0 = std::chrono::steady_clock::now();
    int bucket_start_pos = pos;

    llama_token cur = 0;
    {
        const float * logits = llama_get_logits_ith(ctx, -1);
        const int nv = llama_vocab_n_tokens(vocab);
        cur = 0; float best = logits[0];
        for (int i = 1; i < nv; ++i) if (logits[i] > best) { best = logits[i]; cur = i; }
    }

    for (int t = 0; t < n_decode; ++t) {
        llama_batch b = llama_batch_get_one(&cur, 1);
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed at pos %d\n", pos); return 1; }
        pos++;

        const float * logits = llama_get_logits_ith(ctx, -1);
        const int nv = llama_vocab_n_tokens(vocab);
        llama_token next = 0; float best = logits[0];
        for (int i = 1; i < nv; ++i) if (logits[i] > best) { best = logits[i]; next = i; }
        cur = next;

        if ((pos - n_tok) % bucket == 0) {
            auto t1 = std::chrono::steady_clock::now();
            const double s = std::chrono::duration<double>(t1 - t0).count();
            printf("fold-bench: ctx %5d -> %5d: %6.2f t/s\n", bucket_start_pos, pos, (pos - bucket_start_pos)/s);
            fflush(stdout);
            t0 = t1;
            bucket_start_pos = pos;
        }
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
