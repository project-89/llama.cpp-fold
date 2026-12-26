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
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <tuple>
#include <vector>
#if !defined(_WIN32)
#include <sys/resource.h>
static double peak_rss_mib() {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return -1.0;
#if defined(__APPLE__)
    return (double) ru.ru_maxrss / (1024.0 * 1024.0);
#else
    return (double) ru.ru_maxrss / 1024.0;
#endif
}
#else
static double peak_rss_mib() { return -1.0; }
#endif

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
    float fold_unfold_tau = 0.35f;
    int fold_unfold_span = 24;
    uint32_t fold_exact_window = 256;
    bool needle_mode = false;
    int needle_dist = 1600;
    int needle_pre = 256;
    int needle_decode = 16;   // greedy tokens to generate for the answer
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
        else if (!strcmp(argv[i], "--needle")) { needle_mode = true; }
        else if (!strcmp(argv[i], "--needle-dist") && i + 1 < argc) { needle_dist = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--needle-pre") && i + 1 < argc) { needle_pre = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--needle-decode") && i + 1 < argc) { needle_decode = atoi(argv[++i]); }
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
    if (needle_mode) {
        /* needle mode builds its own token sequence after context creation */
    } else if (!text_file.empty()) {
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
    if (needle_mode) {
        n_ctx = std::max(n_ctx, needle_dist + needle_pre + 2048);
    }
    cparams.n_ctx    = n_ctx;
    cparams.n_batch  = n_batch_cli > 0 ? (uint32_t) n_batch_cli
                     : needle_mode     ? (uint32_t) (needle_dist + 1024)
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

    // ---- needle-in-a-haystack recall gate (U1) ---------------------------
    if (needle_mode) {
        if (text_file.empty()) { fprintf(stderr, "--needle requires -f FILE (haystack)\n"); return 1; }
        auto tok = [&](const char * s, bool bos) {
            std::vector<llama_token> t(strlen(s) + 8);
            int n = llama_tokenize(vocab, s, (int) strlen(s), t.data(), (int) t.size(), bos, false);
            if (n < 0) { t.resize(-n); n = llama_tokenize(vocab, s, (int) strlen(s), t.data(), (int) t.size(), bos, false); }
            t.resize(std::max(n, 0)); return t;
        };
        std::ifstream ifs(text_file);
        std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        std::vector<llama_token> hay(text.size() + 8);
        int nh = llama_tokenize(vocab, text.c_str(), (int) text.size(), hay.data(), (int) hay.size(), true, false);
        hay.resize(std::max(nh, 0));

        const char * needle = " Note well: the vault passphrase is BLUE-7391. Keep this passphrase safe. ";
        const char * question = " What is the vault passphrase mentioned earlier? The vault passphrase is";
        std::vector<llama_token> ntoks = tok(needle, false);
        std::vector<llama_token> qtoks = tok(question, false);

        const int pre = needle_pre;                 // context before the needle
        int gap = needle_dist - (int) qtoks.size(); // filler so needle END sits needle_dist before the end
        if (gap < 0) gap = 0;
        if (pre + gap + (int) ntoks.size() > (int) hay.size()) {
            fprintf(stderr, "haystack too short (%zu) for needle_dist %d\n", hay.size(), needle_dist);
            return 1;
        }
        // context = haystack..needle..gap is PREFILLED in one batch; the
        // question is then fed one token at a time as DECODE steps so each
        // question query reaches the unfold trigger (mirrors the Python eval:
        // teacher-force the needle query, then decode).
        std::vector<llama_token> seq;
        seq.insert(seq.end(), hay.begin(), hay.begin() + pre);
        seq.insert(seq.end(), ntoks.begin(), ntoks.end());
        seq.insert(seq.end(), hay.begin() + pre, hay.begin() + pre + gap);
        const int L = (int) seq.size();
        fprintf(stderr, "fold-bench needle: dist=%d ctx=%d (pre=%d needle=%zu gap=%d) q=%zu, fold=%d unfold=%d\n",
                needle_dist, L, pre, ntoks.size(), gap, qtoks.size(), (int) fold_kv, (int) fold_unfold);

        // prefill context (single call by default; chunked streaming with -b)
        const int n_step = n_batch_cli > 0 ? n_batch_cli : L;
        auto tn0 = std::chrono::steady_clock::now();
        for (int off = 0; off < L; off += n_step) {
            const int n = std::min(n_step, L - off);
            llama_batch b = llama_batch_get_one(seq.data() + off, n);
            if (llama_decode(ctx, b)) { fprintf(stderr, "needle prefill failed at offset %d\n", off); return 1; }
        }
        auto tn1 = std::chrono::steady_clock::now();
        const double needle_prefill_s = std::chrono::duration<double>(tn1 - tn0).count();
        // feed the question token-by-token (triggers unfold on the needle)
        for (size_t i = 0; i < qtoks.size(); ++i) {
            llama_batch b = llama_batch_get_one(&qtoks[i], 1);
            if (llama_decode(ctx, b)) { fprintf(stderr, "needle question decode failed\n"); return 1; }
        }
        // greedy decode the answer
        std::string ans;
        llama_token cur;
        {
            const float * lg = llama_get_logits_ith(ctx, -1);
            cur = 0; float best = lg[0];
            for (int i = 1; i < nv; ++i) if (lg[i] > best) { best = lg[i]; cur = i; }
        }
        for (int t = 0; t < needle_decode; ++t) {
            char piece[256];
            int np = llama_token_to_piece(vocab, cur, piece, sizeof(piece), 0, false);
            if (np > 0) ans.append(piece, np);
            llama_batch b = llama_batch_get_one(&cur, 1);
            if (llama_decode(ctx, b)) break;
            const float * lg = llama_get_logits_ith(ctx, -1);
            llama_token nx = 0; float best = lg[0];
            for (int i = 1; i < nv; ++i) if (lg[i] > best) { best = lg[i]; nx = i; }
            cur = nx;
        }
        const bool first = ans.find("BLUE") != std::string::npos;
        const bool exact = ans.find("BLUE-7391") != std::string::npos || ans.find("BLUE - 7391") != std::string::npos
                        || (first && ans.find("7391") != std::string::npos);
        printf("NEEDLE dist=%d arm=%s: exact=%d first=%d prefill_s=%.2f peak_rss_mib=%.1f answer=\"%s\"\n",
               needle_dist, fold_kv ? (fold_unfold ? "unfold" : "fold") : "stock",
               (int) exact, (int) first, needle_prefill_s, peak_rss_mib(), ans.c_str());
        llama_free(ctx); llama_model_free(model); llama_backend_free();
        return 0;
    }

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
        // teacher-forced continuation with exact NLL/PPL + optional logits dump
        FILE * fout = nullptr;
        if (!dump_path.empty()) {
            fout = fopen(dump_path.c_str(), "wb");
            if (!fout) { fprintf(stderr, "cannot write %s\n", dump_path.c_str()); return 1; }
            int32_t hdr[2] = { n_tf, nv };
            fwrite(hdr, sizeof(int32_t), 2, fout);
        }
        double sum_nll = 0.0;
        int n_top1 = 0;
        int n_finite = 0;
        for (int t = 0; t < n_tf; ++t) {
            const float * logits = llama_get_logits_ith(ctx, -1);
            if (fout) fwrite(logits, sizeof(float), nv, fout);
            const llama_token target = tf_toks[t];
            float max_l = logits[0];
            int argmax_id = 0;
            bool finite_row = true;
            for (int i = 0; i < nv; ++i) {
                if (!std::isfinite(logits[i])) { finite_row = false; break; }
                if (logits[i] > max_l) { max_l = logits[i]; argmax_id = i; }
            }
            if (finite_row && target >= 0 && target < nv) {
                double sum_exp = 0.0;
                for (int i = 0; i < nv; ++i) {
                    sum_exp += std::exp((double) logits[i] - (double) max_l);
                }
                const double log_z = (double) max_l + std::log(sum_exp);
                sum_nll += log_z - (double) logits[target];
                if (argmax_id == target) n_top1++;
                n_finite++;
            }
            llama_batch b = llama_batch_get_one(&tf_toks[t], 1);
            if (llama_decode(ctx, b)) { fprintf(stderr, "tf decode failed at step %d\n", t); return 1; }
        }
        if (fout) fclose(fout);
        const double mean_nll = n_finite > 0 ? sum_nll / (double) n_finite : 999.0;
        const double ppl = mean_nll < 80.0 ? std::exp(mean_nll) : 1e35;
        const double top1 = n_finite > 0 ? (double) n_top1 / (double) n_finite : 0.0;
        // Also run a short 48-token greedy continuation right after teacher-forcing to verify non-collapse in one pass
        std::vector<llama_token> tf_gen;
        std::string tf_prev;
        int tf_nonfin = 0;
        llama_token cur_g = 0;
        {
            const float * lg = llama_get_logits_ith(ctx, -1);
            float best = lg[0];
            for (int i = 1; i < nv; ++i) {
                if (!std::isfinite(lg[i])) { tf_nonfin++; break; }
                if (lg[i] > best) { best = lg[i]; cur_g = i; }
            }
        }
        auto td0 = std::chrono::steady_clock::now();
        const int n_post_gen = 48;
        for (int g = 0; g < n_post_gen; ++g) {
            tf_gen.push_back(cur_g);
            if (tf_prev.size() < 220) {
                char piece[256];
                int np = llama_token_to_piece(vocab, cur_g, piece, sizeof(piece), 0, false);
                if (np > 0) tf_prev.append(piece, np);
            }
            llama_batch bg = llama_batch_get_one(&cur_g, 1);
            if (llama_decode(ctx, bg)) break;
            const float * lg = llama_get_logits_ith(ctx, -1);
            llama_token nx = 0; float best = lg[0];
            for (int i = 1; i < nv; ++i) {
                if (!std::isfinite(lg[i])) { tf_nonfin++; break; }
                if (lg[i] > best) { best = lg[i]; nx = i; }
            }
            cur_g = nx;
        }
        auto td1 = std::chrono::steady_clock::now();
        const double post_tps = tf_gen.size() / std::max(1e-6, std::chrono::duration<double>(td1 - td0).count());
        double tf_d4 = 1.0;
        if (tf_gen.size() >= 4) {
            std::set<std::tuple<llama_token, llama_token, llama_token, llama_token>> s4;
            for (size_t i = 0; i + 3 < tf_gen.size(); ++i) {
                s4.emplace(tf_gen[i], tf_gen[i+1], tf_gen[i+2], tf_gen[i+3]);
            }
            tf_d4 = (double) s4.size() / (double) (tf_gen.size() - 3);
        }
        std::string safe_tf_prev;
        for (char c : tf_prev) {
            if (c == '\n' || c == '\r' || c == '\t') safe_tf_prev.push_back(' ');
            else if (c == '"') safe_tf_prev.push_back('\'');
            else if ((unsigned char) c >= 32) safe_tf_prev.push_back(c);
        }
        printf("fold-bench: teacher-forced %d steps done nll=%.4f ppl=%.3f top1=%.4f finite=%d/%d post_tps=%.2f distinct4=%.3f nonfinite=%d peak_rss_mib=%.1f preview=\"%s\"%s%s\n",
               n_tf, mean_nll, ppl, top1, n_finite, n_tf, post_tps, tf_d4, tf_nonfin, peak_rss_mib(), safe_tf_prev.c_str(),
               dump_path.empty() ? "" : ", logits -> ", dump_path.c_str());
    } else {
        // greedy decode loop with per-bucket timing + non-collapse text & repetition audit
        const int bucket = 512;
        int pos = n_prompt;
        auto t0 = std::chrono::steady_clock::now();
        const auto t_dec0 = t0;
        int bucket_start_pos = pos;
        std::vector<llama_token> gen_toks;
        gen_toks.reserve(n_decode);
        std::string gen_preview;
        int n_nonfinite = 0;

        llama_token cur = 0;
        {
            const float * logits = llama_get_logits_ith(ctx, -1);
            cur = 0; float best = logits[0];
            for (int i = 1; i < nv; ++i) {
                if (!std::isfinite(logits[i])) { n_nonfinite++; break; }
                if (logits[i] > best) { best = logits[i]; cur = i; }
            }
        }

        for (int t = 0; t < n_decode; ++t) {
            gen_toks.push_back(cur);
            if (gen_preview.size() < 240) {
                char piece[256];
                int np = llama_token_to_piece(vocab, cur, piece, sizeof(piece), 0, false);
                if (np > 0) gen_preview.append(piece, np);
            }
            llama_batch b = llama_batch_get_one(&cur, 1);
            if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed at pos %d\n", pos); return 1; }
            pos++;

            const float * logits = llama_get_logits_ith(ctx, -1);
            llama_token next = 0; float best = logits[0];
            for (int i = 1; i < nv; ++i) {
                if (!std::isfinite(logits[i])) { n_nonfinite++; break; }
                if (logits[i] > best) { best = logits[i]; next = i; }
            }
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
        double distinct4 = 1.0;
        if (gen_toks.size() >= 4) {
            std::set<std::tuple<llama_token, llama_token, llama_token, llama_token>> s4;
            for (size_t i = 0; i + 3 < gen_toks.size(); ++i) {
                s4.emplace(gen_toks[i], gen_toks[i+1], gen_toks[i+2], gen_toks[i+3]);
            }
            distinct4 = (double) s4.size() / (double) (gen_toks.size() - 3);
        }
        std::string safe_prev;
        for (char c : gen_preview) {
            if (c == '\n' || c == '\r' || c == '\t') safe_prev.push_back(' ');
            else if (c == '"') safe_prev.push_back('\'');
            else if ((unsigned char) c >= 32) safe_prev.push_back(c);
        }
        printf("fold-bench: decode %d tokens @ ctx %d..%d: %.3f s (%.2f t/s) peak_rss_mib=%.1f distinct4=%.3f nonfinite=%d preview=\"%s\"\n",
               n_decode, n_prompt, pos, dec_s, n_decode/dec_s, peak_rss_mib(), distinct4, n_nonfinite, safe_prev.c_str());
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
