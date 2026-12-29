# Fold-KV Runtime (`project-89/llama.cpp-fold`)

> **Companion C++/Metal/CUDA GGUF runtime for [`project-89/coherence-llm`](https://github.com/project-89/coherence-llm) and [`project-89/Foundation`](https://github.com/project-89/Foundation).**
>
> Implements real-time **$W + O(\log T)$ binary-counter (LSM) monoid KV folding** with optional **index-triggered reversible unfold** (`--fold-kv` / `--fold-unfold`) and CLR per-layer KV quantization (`--clr-kv`) inside `llama.cpp`.

---

## Live Verified `2K → 1,048,576 (1M)` Flat Inference on Consumer Apple Silicon

Measured live on an **Apple M1 Max MacBook (`64 GB` Unified RAM, Metal)** running official [`ggml-org/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF) (`gemma-4-26B-A4B-it-Q4_0.gguf`, `13.61 GiB`, `W = 256`, `-b 2048`, `-n 128`, `swa_full = false`; full JSON receipt in [`coherence-llm/results/llamacpp_fold_1m_apple_silicon.json`](https://github.com/project-89/coherence-llm/blob/main/results/llamacpp_fold_1m_apple_silicon.json)):

### 1. Streaming Throughput & Memory Sweep (`2K → 1,048,576` Tokens)

| Prompt Length $T$ | Arm | Prefill Speed | Decode Speed | Peak Process RSS | Global KV Cells (`Bins`) |
|---:|---|---:|---:|---:|---:|
| **2,048** | Stock `llama.cpp` | `1,130.1 t/s` | `25.82 t/s` | `14.41 GiB` | `6,144` |
| **2,048** | **Fold-KV (`--fold-kv`)** | `553.5 t/s` | **`32.73 t/s`** | **`14.24 GiB`** | `3,072` (`3` bins) |
| **16,384** | Stock `llama.cpp` | `410.2 t/s` | `26.00 t/s` | `14.76 GiB` | `20,480` |
| **16,384** | **Fold-KV (`--fold-kv`)** | **`471.9 t/s`** | **`41.35 t/s`** | **`14.46 GiB`** | `3,072` (`6` bins) |
| **65,536** | Stock `llama.cpp` *(capped)* | `231.2 t/s` | `15.14 t/s` | `15.89 GiB` | `69,632` |
| **65,536** | **Fold-KV (`--fold-kv`)** | **`454.2 t/s`** (`1.96×`) | **`41.69 t/s`** (`2.75×`) | **`14.50 GiB`** | `3,072` (`8` bins) |
| **262,144** | **Fold-KV (`--fold-kv`)** | **`445.2 t/s`** | **`40.10 t/s`** | **`14.47 GiB`** | `3,072` (`10` bins) |
| **524,288** | **Fold-KV (`--fold-kv`)** | **`421.3 t/s`** | **`45.64 t/s`** | **`14.47 GiB`** | `3,072` (`11` bins) |
| **1,048,576 (`1M`)** | **Fold-KV (`--fold-kv`)** | **`422.0 t/s`** | **`40.07 t/s`** | **`14.50 GiB`** | **`3,072` (`12` bins, `popcount_ok: true`)** |

### 2. Streaming Buried-Needle Recall (`16K → 128K` — Lossy vs. Reversible Unfold)

Exact verbatim passkey recovery (`BLUE-7391`) with `-b 2048 --fold-exact-window 256 --fold-unfold-tau 0.35 --fold-unfold-span 24`:

| Buried Distance | Arm | Exact Match | Prefill Time | Peak Process RSS | Generated Output |
|---:|---|:---:|---:|---:|---|
| **16,384** | `--fold-kv` (lossy only) | `MISS` (`0/1`) | `38.3 s` | `14.49 GiB` | `" 045. passphrase: 045."` |
| **16,384** | **`--fold-kv --fold-unfold`** | **`EXACT HIT`** | `85.1 s` | `15.60 GiB` | `" BLUE-7391. Keep this passphrase safe."` |
| **65,536** | `--fold-kv` (lossy only) | `MISS` (`0/1`) | `144.0 s` | `14.48 GiB` | `" the vault passphrase. ..."` |
| **65,536** | **`--fold-kv --fold-unfold`** | **`EXACT HIT`** | `543.2 s` | `20.16 GiB` | `" BLUE-7391. Keep this passphrase safe."` |
| **131,072 (`128K`)** | `--fold-kv` (lossy only) | `MISS` (`0/1`) | `288.2 s` | `14.49 GiB` | `" the0. thought ..."` |
| **131,072 (`128K`)** | **`--fold-kv --fold-unfold`** | **`EXACT HIT`** | `1,646.3 s` | `24.18 GiB` | `" BLUE-7391. Keep this passphrase safe."` |

### 3. Real PG-19 Book Teacher-Forced NLL & Non-Collapse Audit (`2K → 1,048,576` Tokens)

To check whether `262K–1M` flat throughput hides numerical NaNs or catastrophic logit divergence beyond Gemma 4's native `n_ctx_train = 262,144`, we ran `llama-fold-bench --tf 256` (256 teacher-forced continuation tokens + 48-token post-TF greedy continuation) on **22 real full-length PG-19 validation novels** (`ggml-org/gemma-4-26B-A4B-it-GGUF`, `Q4_0`, `W = 256`, `-b 2048`; raw receipt: [`coherence-llm/results/llamacpp_fold_pg19_ppl_1m_apple_silicon.json`](https://github.com/project-89/coherence-llm/blob/main/results/llamacpp_fold_pg19_ppl_1m_apple_silicon.json)):

| Prompt Length $T$ | Native `256K` Multiple | Arm | Prefill Speed | Teacher-Forced NLL (`256` tok) | Finite Logits (`0` NaN/Inf) | Post-TF Decode Speed | Peak RSS (`Bins`) |
|---:|---:|---|---:|---:|:---:|---:|---:|
| **2,048** | `0.008×` | Stock / **Fold-KV** | `1,189.8` / `855.8 t/s` | `7.58` / **`6.78`** | `256/256` / `256/256` | `65.18` / `61.57 t/s` | `14.55` / `14.29 GiB` (`3`) |
| **16,384** | `0.062×` | Stock / **Fold-KV** | `656.1` / **`732.2 t/s`** | `8.70` / **`8.27`** | `256/256` / `256/256` | `55.97` / **`65.77 t/s`** | `14.90` / `14.55 GiB` (`6`) |
| **65,536** | `0.25×` | Stock / **Fold-KV** | `312.9` / **`735.7 t/s`** | **`6.36`** / `6.71` | `256/256` / `256/256` | `34.14` / **`64.15 t/s`** | `16.00` / `14.55 GiB` (`8`) |
| **262,144 (`256K`)** | **`1.0×`** | **Fold-KV** | **`617.0 t/s`** | `8.82` | **`256/256`** (`0` nonfinite) | **`54.72 t/s`** | **`14.55 GiB`** (`10`) |
| **524,288 (`512K`)** | **`2.0×`** | **Fold-KV** | **`608.7 t/s`** | `7.72` | **`256/256`** (`0` nonfinite) | **`49.15 t/s`** | **`14.56 GiB`** (`11`) |
| **1,048,576 (`1M`)** | **`4.0×`** | **Fold-KV** | **`610.3 t/s`** | `9.06` | **`256/256`** (`0` nonfinite) | **`45.72 t/s`** | **`14.59 GiB`** (`12`, `popcount_ok: true`) |

- **Honest `-it` checkpoint diagnostic (do NOT overclaim):** This audit verifies **zero NaN/Inf blowup, flat `14.59 GiB` RSS, and bounded finite logits out to `4×` native context (`1M` tokens)**, *not* fluent long-book prose generation at `1M`. Feeding raw untemplated 19th-century PG-19 books into an instruction-tuned (`-it`) Gemma 4 checkpoint triggers high baseline NLL (`6.4–8.7`) and `<|channel>thought` / `la de de` repetition loops **even in Stock `llama.cpp` at `16K`** (`NLL = 8.70`, `distinct4 = 0.178`). Measuring clean generative perplexity past `256K` requires a non-IT base GGUF (or chat-templated long-document prompts) plus porting `coherence-llm`'s content-frame RoPE position re-basing (`rebase_positions=True`) into `llama.cpp-fold`.

---

## Radical-Honesty Scope & Architecture Disclosure

We never claim a "magic $O(1)$ general KV cache" that preserves arbitrary buried facts in constant total bytes, and we explicitly separate the **two distinct memory engines** across our repos so they are never conflated:

- **Engine B — This repo (`llama.cpp-fold`) & `coherence_llm.memory.MonoidFoldCache`:** Uses **binary-counter (LSM) monoid summary bins** (`W + O(log T)`) + an optional host cold mirror (`--fold-unfold`) with **monoid-inverse moment subtraction and owning-bin suppression** (`bin_log_mass[b] = -INFINITY`). Default host retention uses FP16 (exact moment subtraction); opt-in `v1.1` env flags add **3-bit KIVI group-64 bit-packed host retention** (`LLAMA_FOLD_RETAIN_KIVI3=1`, `~4.6×` smaller host cold RAM, consistent round-trip KIVI-3 moment subtract/re-add while the owning bin is suppressed during unfold), **per-block `B=32` 4-bit Clean Pre-RoPE IR Centroid Block Radar** (`LLAMA_FOLD_IR_BLOCK_INDEX=1`, `~40–128×` smaller index RAM and `~32×` fewer inner products), and **content-frame RoPE position re-basing** (`LLAMA_FOLD_REBASE_POS=1`), unit-verified in `tests/test-fold-state.cpp`.
- **Engine A — `coherence_llm.memory.FoldKVCache` (`M7+M8` in `project-89/coherence-llm`):** Uses **paged virtual memory** (exact window + **3-bit KIVI** cold blocks + **4-bit clean pre-RoPE IR centroid radar** + optional `SphericalIVFIndex` + `rebase_positions=True`). *Has ZERO monoid bins and ZERO bin subtraction.*

1. **Active Accelerator KV vs. Whole-System Host Memory:**
   - `--fold-kv` bounds active global-layer KV slots to exact sliding window $W$ + $\le \lfloor \log_2 M \rfloor + 1$ octave-aged monoid summary bins (`W + O(log T)`, up to `2^24 = 16M` tokens in `FOLD_BINS_MAX = 24` bin cells). That is what delivers **flat `14.50 GiB` RSS, flat `422 t/s` prefill, and flat `40.07 t/s` decode all the way to `1,048,576` tokens** above.
   - As proven in Table 2 above and in [`coherence-llm/papers/knife_edge/`](https://github.com/project-89/coherence-llm/tree/main/papers/knife_edge), **lossy summaries alone drop arbitrary buried passkeys (`0/3`)**.
   - Adding `--fold-unfold` achieves **`3/3 (100%)` exact verbatim recovery up to `131,072 (128K)` tokens** by keeping a host-side cold mirror + cosine index (`O(T)` host RAM) and dynamically unfolding matching $\pm\text{span}$ windows back into the active ring while subtracting their moments from the owning summary bin (**exact monoid inverse, zero double-counting**).
   - **Transparent C++ scaling status:** Table 2 above was measured with the default FP16 host mirror + linear per-token BLAS cosine scan (`14.5 → 24.2 GiB` RSS, `85s → 1,646s` at `128K`). The `v1.1` opt-in flags (`LLAMA_FOLD_RETAIN_KIVI3=1`, `LLAMA_FOLD_IR_BLOCK_INDEX=1`, `LLAMA_FOLD_REBASE_POS=1`) now port 3-bit KIVI retention, 4-bit `B=32` IR block radar, and position re-basing into `src/llama-fold-state.h` and `src/llama-kv-cache-fold.cpp` (`test-fold-state` verified; live `128K` GGUF A/B timings with those opt-in flags enabled are the next C++ benchmark step).
2. **Current Model Admission Gate (Fail-Closed):**
   - `fold-kv` currently targets **Gemma 4 ISWA hybrid graphs** (`LLM_ARCH_GEMMA4`), single-sequence (`n_seq_max = 1`), with plain or linear RoPE scaling (`yarn_ext_factor == 0`).
   - Unsupported architectures, multi-sequence slots, YaRN RoPE, and unsupported state-I/O paths (`/slots save|restore`, server prompt cache) fail closed with explicit error messages instead of silently corrupting KV state — verified live via `ctest -R "test-fold"` (`2/2 PASS`: `test-fold-state` & `test-fold-runtime-hazards`).
3. **Hybrid Layer Disclosure:**
   - On **Gemma 4 26B-A4B**, `5/30` layers are full-attention (folded by `--fold-kv`) and `25/30` layers are native sliding-window attention (SWA). Flat `2K → 1,048,576` scaling (`swa_full=false`) is therefore a joint property of Fold-KV on all global layers plus native SWA on local layers.

For multi-family HuggingFace benchmarks across **5 model families up to 30.5B** (`Qwen3-8B`, `Qwen2.5-7B`, `Llama-3-8B`, `Gemma 4 26B`, `Qwen3-30B-A3B`, `DeepSeek-V2-Lite MLA`) with 3-bit KIVI cold archives, `SphericalIVFIndex`, verbatim independent audits, and `0 sorry` Lean 4 proofs, see [`project-89/coherence-llm`](https://github.com/project-89/coherence-llm).

---

## Try It Yourself on Your Own Hardware & Larger Local Models!

We explicitly invite developers and researchers to **reproduce these numbers, stress-test longer contexts (`256K → 1M+`), and try larger Gemma 4 checkpoints** (or open a PR porting `llama_kv_cache_fold` to dense all-global architectures like Qwen / Llama / Mistral!):

### 1. Build from Source

**Apple Silicon (Metal):**
```bash
cmake -B build -DGGML_METAL=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
cmake --build build --config Release -j --target llama-cli llama-server llama-fold-bench test-fold-state test-fold-runtime-hazards
```

**NVIDIA GPU (CUDA):**
```bash
cmake -B build -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build --config Release -j --target llama-cli llama-server llama-fold-bench test-fold-state test-fold-runtime-hazards
```

**CPU-Only:**
```bash
cmake -B build -DLLAMA_BUILD_TESTS=ON
cmake --build build --config Release -j --target llama-cli llama-fold-bench test-fold-state test-fold-runtime-hazards
```

### 2. Verify C++ Fold-KV Unit & Runtime Hazard Regression Tests
```bash
ctest --test-dir build -R "test-fold" --output-on-failure
```

### 3. Run Interactive Chat or Reproduce the `1M`-Token Sweep Locally

```bash
# Interactive chat with Gemma 4 26B-A4B + reversible unfold
./build/bin/llama-cli \
  -m gemma-4-26B-A4B-it-Q4_0.gguf \
  --fold-kv --fold-exact-window 256 \
  --fold-unfold --fold-unfold-tau 0.52 --fold-unfold-span 16

# Streaming 1,048,576 (1M) token flat-inference probe
./build/bin/llama-fold-bench \
  -m gemma-4-26B-A4B-it-Q4_0.gguf \
  -f long_document.txt --prefill 1048576 -b 2048 -n 128 -c 1052672 \
  --fold-kv --fold-exact-window 256

# Streaming 128K buried-needle recall probe with reversible unfold
./build/bin/llama-fold-bench \
  -m gemma-4-26B-A4B-it-Q4_0.gguf \
  -f long_document.txt --needle --needle-dist 131072 -b 2048 --needle-decode 16 \
  --fold-kv --fold-exact-window 256 \
  --fold-unfold --fold-unfold-tau 0.35 --fold-unfold-span 24
```

---

## CLI Flags Reference

All `--fold-*` flags work across `llama-cli`, `llama-server`, and `llama-fold-bench`:

| Flag | Default | Description |
|---|---|---|
| `--fold-kv` | `off` | Enable $W + O(\log T)$ binary-counter monoid KV cache on Gemma 4 full-attention layers |
| `--fold-exact-window N` | `256` | Number of most-recent exact tokens kept in the hot ring (clamped `>= 256`) |
| `--fold-rung {floor,c3l}` | `floor` | Folded bin read-correction rung (`floor`: exact `+log(mass)` mean; `c3l`: 2nd-moment curvature) |
| `--fold-unfold` | `off` | Enable host-side retention mirror + BLAS cosine index-triggered exact span unfold (requires `--fold-kv`) |
| `--fold-unfold-tau F` | `0.52` | Cosine trigger threshold for unfolding archived spans |
| `--fold-unfold-span N` | `16` | Number of `±N` neighbor tokens re-uploaded around an unfold hit |
| `--clr-kv` | `off` | Enable CLR per-layer KV quantization types from GGUF metadata or sidecar |

---

## Core Fold-KV Source Files

- `src/llama-fold-state.h` — Host-side additive binary-counter (LSM) monoid bin state, `+log(mass)` readout, and exact monoid-inverse unfold math
- `src/llama-kv-cache-fold.h` / `src/llama-kv-cache-fold.cpp` — `llama_kv_cache_fold` ISWA global-layer implementation, BLAS unfold index, host RoPE parity, and synchronized `seq_rm`
- `tools/fold-bench/fold-bench.cpp` — Streaming flat-throughput, teacher-forced logit parity, RSS telemetry, and streaming buried-needle harness
- `tests/test-fold-state.cpp` & `tests/test-fold-runtime-hazards.cpp` — Unit & runtime safety regression tests (`2/2 PASS`)

---

## License & Ecosystem

- **License:** MIT (preserving upstream `ggml-org/llama.cpp` MIT license).
- **Python Reference Library & Multi-Family Audits:** [`project-89/coherence-llm`](https://github.com/project-89/coherence-llm)
- **Lean 4 Machine-Checked Proofs (`0 sorry`):** [`project-89/Foundation`](https://github.com/project-89/Foundation) (`FlatFoldRuntime`, `NestedFoldComplexity`, `FoldCoreVirtualMemoryLaws`, `FoldCoreGaugeCapitalBridge`)
- **Mother Ecosystem Portal:** [`project-89/coherence-lattice`](https://github.com/project-89/coherence-lattice)
