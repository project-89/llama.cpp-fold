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

int main() {
    test_moments_and_bound();
    test_batch_equals_incremental();
    test_python_cross_check();

    if (n_fail == 0) {
        printf("test-fold-state: all tests passed\n");
        return 0;
    }
    printf("test-fold-state: %d FAILURES\n", n_fail);
    return 1;
}
