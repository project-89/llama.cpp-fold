// fold-bench: decode-latency + prefill-harvest probe for the CLR fold-KV cache.
//
// Modes:
//   default: short prompt -> greedy decode N tokens one at a time, t/s per
//            512-token bucket (M2 latency probe).
//   -f FILE --prefill N: tokenize FILE, prefill its first N tokens in ONE
//            llama_decode call (stock exact prefill; fold arm harvests +
//            compacts after the call), then either
//            greedy decode (-n N, latency headline: prefill time + decode t/s)
//            or teacher-forced continuation (--tf N --dump PATH: at each step
//            dump the current raw f32 logits then feed the file's next token
//            — row 0 is the prefill's own last-token logits, exact in both
//            arms; rows 1.. are the fold-affected decode steps).
//
// usage: llama-fold-bench -m model.gguf [-n n_decode] [-c n_ctx] [-p "prompt"]
//        [-f text.txt --prefill N] [--tf N --dump logits.bin]
//        [--fold-kv] [--fold-exact-window N]

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    std::string model_path;
    std::string prompt = "Call me Ishmael. Some years ago -- never mind how long precisely --";
    std::string text_file;
    std::string dump_path;
    int n_decode  = 4096;
    int n_ctx     = 8192;
    int n_prefill = 0;
    int n_tf      = 0;
    bool fold_kv = false;
    bool fold_unfold = false;
    float fold_unfold_tau = 0.52f;
    int fold_unfold_span = 16;
    uint32_t fold_exact_window = 256;
    int n_batch_cli = 0; // 0 = whole prompt in one llama_decode call (v1 harvest); >0 = streaming fold-as-you-go

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) { model_path = argv[++i]; }
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) { prompt = argv[++i]; }
        else if (!strcmp(argv[i], "-f") && i + 1 < argc) { text_file = argv[++i]; }
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) { n_decode = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-c") && i + 1 < argc) { n_ctx = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--prefill") && i + 1 < argc) { n_prefill = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--tf") && i + 1 < argc) { n_tf = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) { dump_path = argv[++i]; }
        else if (!strcmp(argv[i], "--fold-kv")) { fold_kv = true; }
        else if (!strcmp(argv[i], "--fold-unfold")) { fold_unfold = true; }
        else if (!strcmp(argv[i], "--fold-unfold-tau") && i + 1 < argc) { fold_unfold_tau = (float) atof(argv[++i]); }
        else if (!strcmp(argv[i], "--fold-unfold-span") && i + 1 < argc) { fold_unfold_span = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--fold-exact-window") && i + 1 < argc) { fold_exact_window = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-b") && i + 1 < argc) { n_batch_cli = atoi(argv[++i]); }
        else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 1; }
    }
    if (model_path.empty()) { fprintf(stderr, "usage: %s -m model.gguf [-n N] [-c CTX] [-f FILE --prefill N [--tf N --dump PATH]] [--fold-kv]\n", argv[0]); return 1; }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { fprintf(stderr, "failed to load model\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab);

    // tokenize: either the -p prompt or the first --prefill tokens of -f FILE
    std::vector<llama_token> toks;
    std::vector<llama_token> tf_toks; // teacher-forced continuation tokens
    if (!text_file.empty()) {
        std::ifstream ifs(text_file);
        if (!ifs) { fprintf(stderr, "cannot read %s\n", text_file.c_str()); return 1; }
        std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        std::vector<llama_token> all(text.size() + 8);
        int n_all = llama_tokenize(vocab, text.c_str(), (int) text.size(), all.data(), (int) all.size(), true, false);
        if (n_all <= 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
        all.resize(n_all);
        if (n_prefill <= 0 || n_prefill + n_tf > n_all) {
            fprintf(stderr, "need 0 < --prefill (+ --tf) <= %d file tokens\n", n_all);
            return 1;
        }
        toks.assign(all.begin(), all.begin() + n_prefill);
        tf_toks.assign(all.begin() + n_prefill, all.begin() + n_prefill + n_tf);
    } else {
        toks.resize(prompt.size() + 8);
        int n_tok = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), (int) toks.size(), true, false);
        if (n_tok <= 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
        toks.resize(n_tok);
    }
    const int n_prompt = (int) toks.size();

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx    = n_ctx;
    cparams.n_batch  = n_batch_cli > 0 ? (uint32_t) n_batch_cli
                                       : (uint32_t) std::max(512, n_prompt); // default: ONE llama_decode call
    cparams.n_ubatch = 512;
    cparams.n_seq_max = 1;
    // default swa_full = true allocates the SWA child at n_ctx (an O(n_ctx)
    // RSS term AND an O(n_ctx) mask span that drags decode t/s down with
    // context). fold-bench is single-seq streaming with no rollback — the
    // rolling SWA cache (n_swa + n_ubatch cells) is the correct semantics.
    cparams.swa_full = false;
    cparams.fold_kv = fold_kv;
    cparams.fold_unfold = fold_unfold;
    cparams.fold_unfold_tau = fold_unfold_tau;
    cparams.fold_unfold_span = fold_unfold_span;
    cparams.fold_exact_window = fold_exact_window;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "failed to create context\n"); return 1; }

    fprintf(stderr, "fold-bench: prompt tokens = %d, decode = %d, tf = %d, n_ctx = %d, fold = %d (W = %u)\n",
            n_prompt, n_tf ? 0 : n_decode, n_tf, n_ctx, (int) fold_kv, fold_exact_window);

    // prefill: one llama_decode call by default; chunked (streaming fold-as-you-go) with -b
    const int step = n_batch_cli > 0 ? n_batch_cli : n_prompt;
    auto tp0 = std::chrono::steady_clock::now();
    for (int off = 0; off < n_prompt; off += step) {
        const int n = std::min(step, n_prompt - off);
        llama_batch batch = llama_batch_get_one(toks.data() + off, n);
        if (llama_decode(ctx, batch)) { fprintf(stderr, "prefill failed at offset %d\n", off); return 1; }
    }
    auto tp1 = std::chrono::steady_clock::now();
    const double prefill_s = std::chrono::duration<double>(tp1 - tp0).count();
    printf("fold-bench: prefill %d tokens in %.3f s (%.1f t/s)\n", n_prompt, prefill_s, n_prompt/prefill_s);
    fflush(stdout);

    if (n_tf > 0) {
        // teacher-forced continuation with logits dump
        FILE * fout = nullptr;
        if (!dump_path.empty()) {
            fout = fopen(dump_path.c_str(), "wb");
            if (!fout) { fprintf(stderr, "cannot write %s\n", dump_path.c_str()); return 1; }
            int32_t hdr[2] = { n_tf, nv };
            fwrite(hdr, sizeof(int32_t), 2, fout);
        }
        for (int t = 0; t < n_tf; ++t) {
            const float * logits = llama_get_logits_ith(ctx, -1);
            if (fout) fwrite(logits, sizeof(float), nv, fout);
            llama_batch b = llama_batch_get_one(&tf_toks[t], 1);
            if (llama_decode(ctx, b)) { fprintf(stderr, "tf decode failed at step %d\n", t); return 1; }
        }
        if (fout) fclose(fout);
        printf("fold-bench: teacher-forced %d steps done%s%s\n", n_tf,
               dump_path.empty() ? "" : ", logits -> ", dump_path.c_str());
    } else {
        // greedy decode loop with per-bucket timing + overall summary
        const int bucket = 512;
        int pos = n_prompt;
        auto t0 = std::chrono::steady_clock::now();
        const auto t_dec0 = t0;
        int bucket_start_pos = pos;

        llama_token cur = 0;
        {
            const float * logits = llama_get_logits_ith(ctx, -1);
            cur = 0; float best = logits[0];
            for (int i = 1; i < nv; ++i) if (logits[i] > best) { best = logits[i]; cur = i; }
        }

        for (int t = 0; t < n_decode; ++t) {
            llama_batch b = llama_batch_get_one(&cur, 1);
            if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed at pos %d\n", pos); return 1; }
            pos++;

            const float * logits = llama_get_logits_ith(ctx, -1);
            llama_token next = 0; float best = logits[0];
            for (int i = 1; i < nv; ++i) if (logits[i] > best) { best = logits[i]; next = i; }
            cur = next;

            if ((pos - n_prompt) % bucket == 0) {
                auto t1 = std::chrono::steady_clock::now();
                const double s = std::chrono::duration<double>(t1 - t0).count();
                printf("fold-bench: ctx %5d -> %5d: %6.2f t/s\n", bucket_start_pos, pos, (pos - bucket_start_pos)/s);
                fflush(stdout);
                t0 = t1;
                bucket_start_pos = pos;
            }
        }

        auto t_dec1 = std::chrono::steady_clock::now();
        const double dec_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
        printf("fold-bench: decode %d tokens @ ctx %d..%d: %.3f s (%.2f t/s)\n",
               n_decode, n_prompt, pos, dec_s, n_decode/dec_s);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
