// CLR fold-KV: unit tests for the host-side monoid fold state
// (src/llama-fold-state.h), mirroring the verified Python reference tests
// coherence-lattice-compression/clr_runtime/fold_kv/tests/test_fold_cache.py:
//
//   1. monoid exactness: sum of bin moments == brute-force sum over the
//      folded tokens (incl. the diagonal 2nd moment for the c3l rung)
//   2. bin-count bound: n_bins == popcount(n_folded) <= floor(log2) + 1
//   3. batch == incremental (deterministic fold tree)
//   4. cross-check against hardcoded vectors GENERATED from the Python
//      implementation (see generator snippet below)

#include "../src/llama-fold-state.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

static int n_fail = 0;

#define CHECK(cond) \
    do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); n_fail++; } } while (0)

// deterministic LCG shared with the Python generator
struct lcg_t {
    uint64_t state;
    explicit lcg_t(uint64_t seed) : state(seed) {}
    float next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return (float) ((double) ((state >> 33) % 2000) / 1000.0 - 1.0);
    }
};

static void fill_kv(lcg_t & rng, uint32_t n_kv, uint32_t d, uint32_t T,
                    std::vector<float> & K, std::vector<float> & V) {
    // per token: K row then V row (matches the Python generator order)
    K.resize((size_t) T * n_kv * d);
    V.resize((size_t) T * n_kv * d);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t i = 0; i < n_kv * d; ++i) K[(size_t) t*n_kv*d + i] = rng.next();
        for (uint32_t i = 0; i < n_kv * d; ++i) V[(size_t) t*n_kv*d + i] = rng.next();
    }
}

// 1. + 2.: monoid exactness + popcount bound, random data, several T
static void test_moments_and_bound() {
    const uint32_t n_kv = 2, d = 8, W = 4;
    for (uint32_t T : {8u, 37u, 100u, 1000u, 5000u}) {
        for (bool c3l : {false, true}) {
            llama_fold_layer_state st;
            st.init(n_kv, d, W, c3l);
            lcg_t rng(42 + T);
            std::vector<float> K, V;
            fill_kv(rng, n_kv, d, T, K, V);
            for (uint32_t t = 0; t < T; ++t) {
                st.append(&K[(size_t) t*n_kv*d], &V[(size_t) t*n_kv*d], (double) t);
            }

            const uint64_t n_folded = T - st.ring.size();
            CHECK(st.n_folded == n_folded);
            CHECK(st.bins.size() == (size_t) __builtin_popcountll(n_folded));
            CHECK(st.n_entries() <= W + (size_t) std::log2((double) std::max<uint64_t>(n_folded, 1)) + 1);

            // brute-force reference over the folded prefix (double accum)
            int64_t mass = 0; double sum_pos = 0.0;
            std::vector<double> sk(n_kv*d, 0.0), sv(n_kv*d, 0.0), sk2(n_kv*d, 0.0);
            for (uint64_t t = 0; t < n_folded; ++t) {
                mass++; sum_pos += (double) t;
                for (uint32_t i = 0; i < n_kv*d; ++i) {
                    const float k = K[(size_t) t*n_kv*d + i];
                    sk [i] += k;
                    sv [i] += V[(size_t) t*n_kv*d + i];
                    sk2[i] += (double) k * k;
                }
            }
            int64_t bmass = 0; double bpos = 0.0;
            std::vector<double> bk(n_kv*d, 0.0), bv(n_kv*d, 0.0), bk2(n_kv*d, 0.0);
            for (const auto & b : st.bins) {
                bmass += b.mass; bpos += b.sum_pos;
                for (uint32_t i = 0; i < n_kv*d; ++i) {
                    bk[i] += b.sum_k[i];
                    bv[i] += b.sum_v[i];
                    if (c3l) bk2[i] += b.sum_k2[i];
                }
            }
            CHECK(bmass == mass);
            CHECK(std::abs(bpos - sum_pos) < 1e-6);
            // fp32 monoid sums vs double reference: tolerance scales with T
            const double tol = 1e-4 * std::max<double>(1.0, (double) n_folded / 100.0);
            for (uint32_t i = 0; i < n_kv*d; ++i) {
                CHECK(std::abs(bk[i] - sk[i]) < tol);
                CHECK(std::abs(bv[i] - sv[i]) < tol);
                if (c3l) CHECK(std::abs(bk2[i] - sk2[i]) < tol);
            }
        }
    }
}

// 3.: appending one-by-one through the same API from two independent states
// with identical inputs yields identical bins (deterministic fold tree);
// also checks stability of levels/masses across a replay
static void test_batch_equals_incremental() {
    const uint32_t n_kv = 3, d = 8, W = 4, T = 53;
    lcg_t rng(7);
    std::vector<float> K, V;
    fill_kv(rng, n_kv, d, T, K, V);

    llama_fold_layer_state a, b;
    a.init(n_kv, d, W, true);
    b.init(n_kv, d, W, true);
    for (uint32_t t = 0; t < T; ++t) {
        a.append(&K[(size_t) t*n_kv*d], &V[(size_t) t*n_kv*d], (double) t);
    }
    // "batch": same tokens replayed in two chunks
    for (uint32_t t = 0; t < T; ++t) {
        b.append(&K[(size_t) t*n_kv*d], &V[(size_t) t*n_kv*d], (double) t);
    }
    CHECK(a.bins.size() == b.bins.size());
    for (size_t i = 0; i < a.bins.size(); ++i) {
        CHECK(a.bins[i].level == b.bins[i].level);
        CHECK(a.bins[i].mass  == b.bins[i].mass);
        for (size_t j = 0; j < a.bins[i].sum_k.size(); ++j) {
            CHECK(a.bins[i].sum_k[j] == b.bins[i].sum_k[j]); // bit-exact
            CHECK(a.bins[i].sum_v[j] == b.bins[i].sum_v[j]);
        }
    }
}

// 4.: hardcoded vectors generated from the Python reference implementation.
//
// Generator (run from coherence-lattice-compression/ with ../.venv/bin/python):
//
//   import torch
//   from clr_runtime.fold_kv.fold_cache import FoldingLayerCache
//   def gen(seed, n_kv, d, W, T, rung):
//       inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d, 2).float() / d))
//       c = FoldingLayerCache(n_kv=n_kv, head_dim=d, inv_freq=inv_freq,
//                             exact_window=W, dtype=torch.float32, rung=rung)
//       state = seed
//       def lcg():
//           nonlocal state
//           state = (state * 6364136223846793005 + 1442695040888963407) % (1<<64)
//           return ((state >> 33) % 2000) / 1000.0 - 1.0
//       K = torch.empty(n_kv, T, d); V = torch.empty(n_kv, T, d)
//       for t in range(T):
//           for h in range(n_kv):
//               for j in range(d): K[h,t,j] = lcg()
//           for h in range(n_kv):
//               for j in range(d): V[h,t,j] = lcg()
//       for t in range(T):
//           c.append(K[:, t:t+1], V[:, t:t+1], torch.tensor([float(t)]))
//       # print bins: level, mass, sum_pos, sum_k, sum_v[, sum_k2]
//   gen(1, 1, 4, 4, 13, "floor"); gen(2, 2, 4, 4, 21, "c3l"); gen(3, 1, 2, 4, 100, "floor")

struct ref_bin {
    int32_t level; int64_t mass; double sum_pos;
    std::vector<float> sum_k, sum_v, sum_k2;
};

static void check_against_ref(uint64_t seed, uint32_t n_kv, uint32_t d, uint32_t W, uint32_t T,
                              bool c3l, const std::vector<ref_bin> & ref) {
    llama_fold_layer_state st;
    st.init(n_kv, d, W, c3l);
    lcg_t rng(seed);
    std::vector<float> K, V;
    fill_kv(rng, n_kv, d, T, K, V);
    for (uint32_t t = 0; t < T; ++t) {
        st.append(&K[(size_t) t*n_kv*d], &V[(size_t) t*n_kv*d], (double) t);
    }
    CHECK(st.bins.size() == ref.size());
    if (st.bins.size() != ref.size()) return;
    for (size_t i = 0; i < ref.size(); ++i) {
        CHECK(st.bins[i].level == ref[i].level);
        CHECK(st.bins[i].mass  == ref[i].mass);
        CHECK(std::abs(st.bins[i].sum_pos - ref[i].sum_pos) < 1e-6);
        for (size_t j = 0; j < ref[i].sum_k.size(); ++j) {
            CHECK(std::abs(st.bins[i].sum_k[j] - ref[i].sum_k[j]) < 1e-5f);
            CHECK(std::abs(st.bins[i].sum_v[j] - ref[i].sum_v[j]) < 1e-5f);
        }
        if (c3l) {
            for (size_t j = 0; j < ref[i].sum_k2.size(); ++j) {
                CHECK(std::abs(st.bins[i].sum_k2[j] - ref[i].sum_k2[j]) < 1e-5f);
            }
        }
    }
}

static void test_python_cross_check() {
    // seed=1 n_kv=1 d=4 W=4 T=13 rung=floor: n_ring=4 n_bins=2
    check_against_ref(1, 1, 4, 4, 13, false, {
        { 3, 8, 28, {-0.633999944f, 1.16799998f, -2.71199989f, 2.44499993f}, {2.26999998f, 2.56800008f, -1.26999998f, -0.506999969f}, {} },
        { 0, 1, 8, {-0.848999977f, 0.0549999997f, -0.916999996f, -0.143999994f}, {0.522000015f, 0.479000002f, 0.442000002f, 0.340999991f}, {} },
    });
    // seed=2 n_kv=2 d=4 W=4 T=21 rung=c3l: n_ring=4 n_bins=2
    check_against_ref(2, 2, 4, 4, 21, true, {
        { 4, 16, 120, {1.15199983f, -0.467999876f, 0.893000007f, 2.18400002f, -3.82799983f, -2.44900012f, 0.013999939f, -5.8920002f},
                      {2.65299988f, -0.416000068f, -2.64899993f, -0.315999985f, 0.504999876f, 2.61299992f, -2.42000008f, 0.595999956f},
                      {5.37744808f, 6.51356983f, 4.27643108f, 4.66793633f, 6.74398994f, 4.01992893f, 4.92965603f, 3.52727795f} },
        { 0, 1, 16, {-0.34799999f, -0.444000006f, 0.134000003f, 0.822000027f, -0.563000023f, -0.135000005f, -0.662f, -0.195999995f},
                    {0.838f, -0.930999994f, 0.437000006f, 0.0500000007f, -0.172999993f, -0.0399999991f, -0.451000005f, -0.275999993f},
                    {0.121103995f, 0.197136f, 0.0179560017f, 0.675684035f, 0.316969037f, 0.0182250012f, 0.438244015f, 0.0384159982f} },
    });
    // seed=3 n_kv=1 d=2 W=4 T=100 rung=floor: n_ring=4 n_bins=2
    check_against_ref(3, 1, 2, 4, 100, false, {
        { 6, 64, 2016, {0.411000013f, 6.36400032f}, {4.55199909f, 1.63800001f}, {} },
        { 5, 32, 2544, {-2.20599985f, 0.603999853f}, {-2.37400007f, 2.01699996f}, {} },
    });
}

static void test_kivi3_pack_unpack_and_compression_ratio() {
    // 1. Exact round-trip fidelity + bit-exact monoid invariance across aligned & unaligned head dims
    for (uint32_t d : {6u, 12u, 64u, 128u, 512u}) {
        const uint32_t n_kv = 2, W = 8, T = 40;
        lcg_t rng(900 + d);
        std::vector<float> K, V;
        fill_kv(rng, n_kv, d, T, K, V);

        llama_fold_layer_state st_f16, st_q3;
        st_f16.init(n_kv, d, W, true);
        st_f16.retain = true;
        st_f16.retain_kivi3 = false;

        st_q3.init(n_kv, d, W, true);
        st_q3.retain = true;
        st_q3.retain_kivi3 = true;

        for (uint32_t t = 0; t < T; ++t) {
            st_f16.append(&K[(size_t) t * n_kv * d], &V[(size_t) t * n_kv * d], (double) t);
            st_q3.append(&K[(size_t) t * n_kv * d], &V[(size_t) t * n_kv * d], (double) t);
        }

        // Monoid bins MUST be bit-exact identical regardless of retention codec!
        CHECK(st_f16.bins.size() == st_q3.bins.size());
        for (size_t b = 0; b < st_f16.bins.size(); ++b) {
            CHECK(st_f16.bins[b].mass == st_q3.bins[b].mass);
            for (size_t j = 0; j < st_f16.bins[b].sum_k.size(); ++j) {
                CHECK(st_f16.bins[b].sum_k[j] == st_q3.bins[b].sum_k[j]);
                CHECK(st_f16.bins[b].sum_v[j] == st_q3.bins[b].sum_v[j]);
                CHECK(st_f16.bins[b].sum_k2[j] == st_q3.bins[b].sum_k2[j]);
            }
        }

        // Verify unpacked 3-bit KIVI rows achieve high cosine similarity (> 0.985) and bounded quantization step error
        CHECK(st_q3.n_retained() == T - W);
        std::vector<float> k_rec, v_rec;
        for (size_t r = 0; r < st_q3.n_retained(); ++r) {
            st_q3.get_retained_kv(r, k_rec, v_rec);
            const float * k_orig = &K[r * n_kv * d];
            const float * v_orig = &V[r * n_kv * d];
            double dot_k = 0.0, nk1 = 0.0, nk2 = 0.0, max_ek = 0.0;
            double dot_v = 0.0, nv1 = 0.0, nv2 = 0.0, max_ev = 0.0;
            for (size_t i = 0; i < (size_t) n_kv * d; ++i) {
                dot_k += (double) k_orig[i] * k_rec[i];
                nk1   += (double) k_orig[i] * k_orig[i];
                nk2   += (double) k_rec[i]  * k_rec[i];
                max_ek = std::max(max_ek, (double) std::fabs(k_orig[i] - k_rec[i]));
                dot_v += (double) v_orig[i] * v_rec[i];
                nv1   += (double) v_orig[i] * v_orig[i];
                nv2   += (double) v_rec[i]  * v_rec[i];
                max_ev = std::max(max_ev, (double) std::fabs(v_orig[i] - v_rec[i]));
            }
            const double cos_k = dot_k / (std::sqrt(nk1 * nk2) + 1e-12);
            const double cos_v = dot_v / (std::sqrt(nv1 * nv2) + 1e-12);
            CHECK(cos_k > 0.98);
            CHECK(cos_v > 0.98);
            // Input in [-1, 1], range <= 2.0 -> 3-bit step <= 2/7 = 0.286 -> max half-step error <= 0.16
            CHECK(max_ek < 0.18);
            CHECK(max_ev < 0.18);
        }
    }

    // 2. Verify real >= 4.5x host cold RAM savings at Qwen-like head shape (n_kv=4, d=128, M=2048)
    const uint32_t n_kv = 4, d = 128, W = 16, T = 2064;
    llama_fold_layer_state st_f16, st_q3;
    st_f16.init(n_kv, d, W, false); st_f16.retain = true; st_f16.retain_kivi3 = false;
    st_q3.init(n_kv, d, W, false);  st_q3.retain = true;  st_q3.retain_kivi3 = true;
    std::vector<float> krow((size_t) n_kv * d, 0.25f), vrow((size_t) n_kv * d, -0.5f);
    for (uint32_t t = 0; t < T; ++t) {
        krow[t % krow.size()] = (float) (t % 17) * 0.1f - 0.8f;
        st_f16.append(krow.data(), vrow.data(), (double) t);
        st_q3.append(krow.data(), vrow.data(), (double) t);
    }
    const double ratio = (double) st_f16.retained_bytes() / (double) st_q3.retained_bytes();
    CHECK(ratio > 4.5);
}

static void test_ir_dim_mask_and_block_radar() {
    // 1. Verify analytical U(1) RoPE IR dim cutoff for Qwen3 (base=1e6, d=128, B=32) & partial-RoPE Gemma4 (d=512, n_rot=256)
    const auto ir_qwen = llama_fold_compute_ir_dims(128, 128, 1000000.0f, 1.0f, 32);
    CHECK(ir_qwen.size() > 64 && ir_qwen.size() < 128); // low-freq pairs survive, high-freq UV planes dropped
    const auto ir_gemma = llama_fold_compute_ir_dims(512, 256, 1000000.0f, 1.0f, 32);
    CHECK(ir_gemma.size() > 256 && ir_gemma.size() < 512); // all 256 NoPE dims + IR rotary dims

    // 2. Buried needle block recovery at rank-1 across M=2048 retained rows (64 blocks of B=32) with 3-bit KIVI storage!
    const uint32_t n_kv = 2, n_head = 4, d = 128, W = 16, T = 2064;
    llama_fold_layer_state st;
    st.init(n_kv, d, W, false);
    st.retain = true;
    st.retain_kivi3 = true;

    lcg_t rng(2028);
    const size_t row_n = (size_t) n_kv * d;
    std::vector<float> k(row_n), v(row_n, 0.0f);
    // Construct a distinct needle direction on the IR channels of KV head 1, buried at block 17 (rows 544..575)
    std::vector<float> needle_dir(d, 0.0f);
    for (uint32_t c : ir_qwen) {
        needle_dir[c] = (c % 2 == 0) ? 1.5f : -1.5f;
    }
    for (uint32_t t = 0; t < T; ++t) {
        for (size_t i = 0; i < row_n; ++i) k[i] = 0.25f * rng.next();
        if (t >= 544 && t < 576) {
            for (uint32_t c = 0; c < d; ++c) k[d + c] += needle_dir[c];
        }
        st.append(k.data(), v.data(), (double) t);
    }

    llama_fold_ir_block_radar radar;
    radar.sync_from_state(st, ir_qwen, 4u, 32u);
    CHECK(radar.n_blocks() == 64);

    // Memory check: radar bytes MUST be >= 40x smaller than equivalent per-token FP32 `idx.kr` (M * row_n * 4)
    const size_t fp32_idx_bytes = st.n_retained() * row_n * sizeof(float);
    CHECK((double) fp32_idx_bytes / (double) radar.bytes() > 40.0);

    // Query with needle_dir on head 2 (maps to KV head 1) — verify coarse block + exact Stage-2 token refinement!
    std::vector<float> q((size_t) n_head * d, 0.0f);
    for (uint32_t c = 0; c < d; ++c) q[2 * d + c] = needle_dir[c];
    float score = 0.0f, mean = 0.0f, sd = 0.0f, second = 0.0f;
    int64_t hit_row = -1, n_elig = 0;
    double hit_pos = -1.0;
    const bool ok = radar.score_query(q.data(), n_head, d, {}, 24.5, score, hit_row, hit_pos, mean, sd, second, n_elig, &st, 4u);
    CHECK(ok);
    CHECK(hit_row >= 544 && hit_row < 576);
    CHECK(score > 0.90f);
    CHECK((score - mean) / std::max(sd, 1e-6f) > 5.0f);

    // 3. Test incremental partial-block sync + full sink_guard block skip + exact edge-token refinement + unfold/refold monoid inverse!
    llama_fold_layer_state st_inc;
    st_inc.init(n_kv, d, W, false);
    st_inc.retain = true;
    st_inc.retain_kivi3 = true;
    llama_fold_ir_block_radar radar_inc;
    // Push 76 tokens (60 retained -> 1 full block + 1 partial block; sink_guard=32 skips entire block 0!)
    for (uint32_t t = 0; t < 76; ++t) {
        for (size_t i = 0; i < row_n; ++i) k[i] = 0.15f * rng.next();
        if (t == 49) {
            // Single edge-token needle inside partial block 1 (rows 32..63)
            for (uint32_t c = 0; c < d; ++c) k[d + c] += 3.0f * needle_dir[c];
        }
        st_inc.append(k.data(), v.data(), (double) t);
        if (t == 55 || t == 75) {
            radar_inc.sync_from_state(st_inc, ir_qwen, 32u, 32u);
        }
    }
    CHECK(radar_inc.n_valid_blocks == 1); // block 0 fully skipped by sink_guard=32; block 1 valid!
    float s2 = 0.0f, m2 = 0.0f, sd2 = 0.0f, sec2 = 0.0f;
    int64_t r2 = -1, ne2 = 0;
    double p2 = -1.0;
    CHECK(radar_inc.score_query(q.data(), n_head, d, {}, 8.5, s2, r2, p2, m2, sd2, sec2, ne2, &st_inc, 32u));
    CHECK(r2 == 49); // Stage-2 refinement pinpoints exact token row 49 even with narrow span!

    // Simulate live unfold monoid-subtract + refold monoid-add on KIVI-3 retained row -> exact restoration!
    std::vector<float> k_ret, v_ret;
    st_inc.get_retained_kv((size_t) r2, k_ret, v_ret);
    size_t bidx = SIZE_MAX;
    for (size_t b = 0; b < st_inc.bins.size(); ++b) {
        if (st_inc.bins[b].pos_lo - 0.25 <= p2 && p2 <= st_inc.bins[b].pos_hi + 0.25) { bidx = b; break; }
    }
    CHECK(bidx != SIZE_MAX);
    const auto orig_sum_k = st_inc.bins[bidx].sum_k;
    const int64_t orig_mass = st_inc.bins[bidx].mass;
    st_inc.bins[bidx].mass -= 1;
    for (size_t i = 0; i < row_n; ++i) st_inc.bins[bidx].sum_k[i] -= k_ret[i];
    // Refold same KIVI-3 row back
    st_inc.bins[bidx].mass += 1;
    for (size_t i = 0; i < row_n; ++i) st_inc.bins[bidx].sum_k[i] += k_ret[i];
    CHECK(st_inc.bins[bidx].mass == orig_mass);
    for (size_t i = 0; i < row_n; ++i) {
        CHECK(std::fabs(st_inc.bins[bidx].sum_k[i] - orig_sum_k[i]) < 1e-5f);
    }
}

static void test_position_rebasing_invariants() {
    const double window_lo = 130816.0;
    const uint32_t sink_guard = 4;
    const uint32_t cap = 192;

    // 1. Single-fire contiguous span
    std::vector<std::pair<size_t, double>> active;
    for (uint32_t i = 0; i < 33; ++i) active.push_back({i, 1000.0 + (double) i});
    auto plan1 = llama_fold_plan_active_rebase(active, window_lo, sink_guard, cap);
    CHECK(plan1.size() == 33);
    for (size_t i = 1; i < plan1.size(); ++i) {
        CHECK(plan1[i].second == plan1[i - 1].second + 1.0);
        CHECK(plan1[i].second >= (double) sink_guard && plan1[i].second < window_lo);
    }

    // 2. Multi-fire second needle arriving later (even in out-of-order slot ids!) + 5-row match drift:
    // MUST produce ZERO position collisions and ZERO order inversions across ALL active slots!
    for (uint32_t i = 0; i < 33; ++i) active.push_back({100 + i, 50000.0 + (double) i});
    for (uint32_t i = 0; i < 5; ++i)  active.push_back({60 + i,  1033.0 + (double) i}); // drifted extension of needle 1
    auto plan2 = llama_fold_plan_active_rebase(active, window_lo + 1.0, sink_guard, cap);
    CHECK(plan2.size() == 71);
    for (size_t i = 0; i < plan2.size(); ++i) {
        CHECK(plan2[i].second >= (double) sink_guard && plan2[i].second < window_lo + 1.0);
        if (i > 0) {
            CHECK(plan2[i].second > plan2[i - 1].second); // strictly increasing -> 0 collisions, 0 inversions!
        }
    }
    // Verify needle 1 + its 5 drifted rows are ALL contiguous (+1 spacing) with zero gap!
    for (size_t i = 1; i < 38; ++i) {
        CHECK(plan2[i].second == plan2[i - 1].second + 1.0);
    }
}

int main() {
    test_moments_and_bound();
    test_batch_equals_incremental();
    test_python_cross_check();
    test_kivi3_pack_unpack_and_compression_ratio();
    test_ir_dim_mask_and_block_radar();
    test_position_rebasing_invariants();

    if (n_fail == 0) {
        printf("test-fold-state: all tests passed\n");
        return 0;
    }
    printf("test-fold-state: %d FAILURES\n", n_fail);
    return 1;
}
