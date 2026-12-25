# Fold-KV Runtime (`project-89/llama.cpp-fold`)

> **Companion C++/Metal/CUDA GGUF runtime for [`project-89/coherence-llm`](https://github.com/project-89/coherence-llm) and [`project-89/Foundation`](https://github.com/project-89/Foundation).**
>
> Implements real-time **$W + O(\log T)$ binary-counter (LSM) monoid KV folding** with optional **index-triggered reversible unfold** (`--fold-kv` / `--fold-unfold`) and CLR per-layer KV quantization (`--clr-kv`) inside `llama.cpp`.

---

## Radical-Honesty Scope & Architecture Disclosure

We never claim a "magic $O(1)$ general KV cache" that preserves arbitrary buried facts in constant total bytes:

1. **Active GPU/Metal KV vs. Whole-System Memory:**
   - `--fold-kv` bounds active global-layer KV slots to exact sinks + exact sliding window $W$ + $\le \lfloor \log_2 M \rfloor + 1$ octave-aged monoid summary bins (`W + O(log T)`).
   - Lossy summaries alone **cannot** recover arbitrary buried passkeys or exact strings (proven theoretically and empirically in our Knife-Edge study: [`coherence-llm/papers/knife_edge/`](https://github.com/project-89/coherence-llm/tree/main/papers/knife_edge)).
   - Adding `--fold-unfold` retains an exact host-side cold mirror + BLAS cosine index (`O(T)` host RAM) and dynamically re-uploads matching $\pm\text{span}$ windows back into active KV while subtracting their moments from the owning summary bin (**exact monoid inverse, zero double-counting**).
2. **Current Model Admission Gate (Fail-Closed):**
   - `fold-kv` currently targets **Gemma 4 ISWA hybrid graphs** (`LLM_ARCH_GEMMA4`), single-sequence (`n_seq_max = 1`), with plain or linear RoPE scaling (`yarn_ext_factor == 0`).
   - Unsupported architectures, multi-sequence slots, YaRN RoPE, and unsupported state-I/O paths (`/slots save|restore`, server prompt cache) fail closed with explicit error messages instead of silently corrupting KV state (verified by `tests/test-fold-runtime-hazards.cpp`).
3. **Hybrid Layer Disclosure:**
   - On **Gemma 4 26B-A4B**, `5/30` layers are full-attention (folded by `--fold-kv`) and `25/30` layers are native sliding-window attention (SWA). Flat decode throughput and flat RSS from `2K → 524K` (`swa_full=false`) are therefore a combined effect of Fold-KV on global layers and native SWA on local layers.

---

## Audited Measurements (Gemma 4 26B Hybrid, Apple Silicon Metal)

| Metric | Measured Result | Explicit Scope & Accounting |
|---|---|---|
| **Decode throughput (`2K → 524K`)** | **Flat `44.5–46 tok/s`** | Gemma 4 26B hybrid (`5/30` global folded + `25/30` native SWA, `swa_full=false`) |
| **Process RSS (`2K → 524K`)** | **Flat `13.2 GB RSS`** (lossy `--fold-kv`; ~`1M` noisy) | `--fold-unfold` adds `O(T)` host-side exact retention mirror + cosine index |
| **Short-context parity (`T <= W`)** | **Byte-identical** to stock `llama.cpp` | Zero drift before eviction window is exceeded |
| **Buried-needle recall (`--fold-unfold`)** | Matches stock needle ceiling (**`6/9` exact**, **`9/9` first-token**; `Ahab@16K_k3` **`9/9`**) | BLAS cosine index + bin-mass suppression (exact monoid inverse) |
| **Runtime safety tests** | `test-fold-state` + `test-fold-runtime-hazards` | Enforces Gemma 4 admission gate, host RoPE parity, and atomic `seq_rm` |

For multi-family HuggingFace benchmarks across **5 model families up to 30.5B** (`Qwen3-8B`, `Llama-3-8B`, `Gemma 4 26B`, `Qwen3-30B-A3B`, `DeepSeek-V2-Lite MLA`) with verbatim independent adversarial audits and `0 sorry` Lean 4 proofs, see [`project-89/coherence-llm`](https://github.com/project-89/coherence-llm).

---

## Build from Source

### Apple Silicon (Metal)
```bash
cmake -B build -DGGML_METAL=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build --config Release -j --target llama-cli llama-server llama-fold-bench test-fold-state test-fold-runtime-hazards
```

### NVIDIA GPU (CUDA)
```bash
cmake -B build -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build --config Release -j --target llama-cli llama-server llama-fold-bench test-fold-state test-fold-runtime-hazards
```

### CPU-Only (Quick Test)
```bash
cmake -B build -DLLAMA_BUILD_TESTS=ON
cmake --build build --config Release -j --target llama-cli llama-fold-bench test-fold-state test-fold-runtime-hazards
```

### Run Fold-KV Unit & Hazard Regression Tests
```bash
ctest --test-dir build -R "test-fold" --output-on-failure
```

---

## CLI Usage & Flags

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

### Example: Interactive Chat with Reversible Fold-KV
```bash
./build/bin/llama-cli \
  -m /path/to/gemma-4-26b-a4b.gguf \
  --fold-kv --fold-exact-window 256 \
  --fold-unfold --fold-unfold-tau 0.52 --fold-unfold-span 16
```

### Example: Long-Context Streaming Throughput & Needle Benchmark (`llama-fold-bench`)
```bash
# Streaming long-context latency probe (flat decode throughput)
./build/bin/llama-fold-bench \
  -m /path/to/gemma-4-26b-a4b.gguf \
  -f long_book.txt --prefill 32768 -b 512 -n 256 \
  --fold-kv --fold-exact-window 256

# Buried-needle recall probe with reversible unfold
./build/bin/llama-fold-bench \
  -m /path/to/gemma-4-26b-a4b.gguf \
  --needle --needle-dist 16384 --needle-decode 16 \
  --fold-kv --fold-exact-window 256 \
  --fold-unfold --fold-unfold-tau 0.35 --fold-unfold-span 24
```

---

## Core Fold-KV Source Files

- `src/llama-fold-state.h` — Host-side additive binary-counter (LSM) monoid bin state, `+log(mass)` readout, and exact monoid-inverse unfold math
- `src/llama-kv-cache-fold.h` / `src/llama-kv-cache-fold.cpp` — `llama_kv_cache_fold` ISWA global-layer implementation, BLAS unfold index, host RoPE parity, and synchronized `seq_rm`
- `tools/fold-bench/fold-bench.cpp` — Latency, teacher-forced logit parity, and buried-needle harness
- `tests/test-fold-state.cpp` & `tests/test-fold-runtime-hazards.cpp` — Unit & runtime safety regression tests

---

## License & Ecosystem

- **License:** MIT (preserving upstream `ggml-org/llama.cpp` MIT license).
- **Python Reference Library & Multi-Family Audits:** [`project-89/coherence-llm`](https://github.com/project-89/coherence-llm)
- **Lean 4 Machine-Checked Proofs (`0 sorry`):** [`project-89/Foundation`](https://github.com/project-89/Foundation) (`FlatFoldRuntime`, `NestedFoldComplexity`, `FoldCoreVirtualMemoryLaws`, `FoldCoreGaugeCapitalBridge`)
- **Mother Ecosystem Portal:** [`project-89/coherence-lattice`](https://github.com/project-89/coherence-lattice)
