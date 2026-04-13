# CLR llama.cpp Fork: Implementation Plan

## Overview

Fork of llama.cpp integrating Coherence Lattice Runtime (CLR) physics-derived
optimizations for maximum inference speed on Apple Silicon and phones.

Baseline: Gemma 4 E4B-it Q4_K_M → **55.7 tok/s** on M1 Max Metal (5 GB model)

---

## Optimization Categories

### A. Baked into Weights (no llama.cpp changes needed)
These are applied by the CLR Python pipeline before GGUF conversion:

| Optimization | What it does | Status |
|---|---|---|
| SVD head pruning | Dead head O-proj → rank-k approximation (k=hd/4) | ✓ Transparent to GGUF |
| Channel pruning | Dead MLP channels zeroed + mean compensation | ✓ Transparent to GGUF |
| RHT weight quant | Role-aware WHT+Lloyd-Max (attn=4b, ffn_write=6b) | ✓ Composes with llama.cpp Q4 |
| Spectral dampening | SVD taper on weight matrices | ✓ Transparent to GGUF |

### B. Runtime Optimizations (require llama.cpp modifications)

| Optimization | Speedup | Complexity | Phase |
|---|---|---|---|
| Per-layer KV cache bits | 25-50% KV memory | Medium | Phase 2 |
| Dead head skip | 10-40% attention | Medium | Phase 3 |
| Gate-negative zeroing | 5-15% MLP | Medium | Phase 4 |
| Self-speculative decode | 1.5-2.5× generation | Hard | Phase 5 |
| Coherence early exit | 10-30% generation | Hard | Phase 6 |

---

## Phase 1: Pipeline Integration (GGUF metadata)

### New GGUF Keys
```
{arch}.clr.tau                    float    BKT death threshold
{arch}.clr.dead_heads             array    Per-layer dead head indices  
{arch}.clr.early_exit_tau         float    Early exit cosine threshold
{arch}.clr.early_exit_min_layer   uint32   Minimum layer before exit
{arch}.clr.draft_layers           uint32   Layers for self-speculative draft
{arch}.clr.kv_k_bits              array    Per-layer K cache bits
{arch}.clr.kv_v_bits              array    Per-layer V cache bits
{arch}.clr.gate_neg_bits          array    Per-layer gate-neg quant bits
{arch}.clr.layer_elig             array    Per-layer eligibility scores
```

### Files to Modify
- `convert_hf_to_gguf.py` — Read `clr_meta.json` + `runtime_hooks.json`, write GGUF keys
- `gguf-py/gguf/constants.py` — Define new key names
- `src/llama-arch.h` + `src/llama-arch.cpp` — LLM_KV entries
- `src/llama-hparams.h` — Add CLR fields to hparams struct
- `src/llama-model.cpp` — Read CLR metadata from GGUF

---

## Phase 2: Per-Layer KV Cache (Weeks 2-3)

### Injection Points
- `src/llama-hparams.h` — Add `kv_k_bits[n_layer]` and `kv_v_bits[n_layer]`
- `src/llama-kv-cache.h` — Per-layer cache type allocation
- `src/llama-graph.cpp` — Per-layer type in `cpy_k`/`cpy_v` calls

### Expected Impact
- 2.8 bits/element average (from 4.0 uniform) → 30% KV memory reduction
- Enables longer context on M1 Max and phone deployment
- Quality: CLR pipeline validated -0.002 delta loss (improves quality!)

---

## Phase 3: Dead Head Skip (Weeks 3-4)

### Injection Points
- `src/models/gemma4-iswa.cpp` lines 52-100 — Q/K/V projection + build_attn
- `src/llama-graph.cpp` — Modified build_attn for partial head computation

### Approach
Graph-time head partitioning: during graph construction, if dead_heads metadata
exists for a layer, build modified attention that only computes live heads.
Dead head contribution replaced by pre-computed bias tensor.

### Expected Impact
- 10-40% attention speedup (30-60% heads typically dead)
- Memory bandwidth savings (fewer Q/K/V elements to read)

---

## Phase 4: Gate-Negative Zeroing (Weeks 4-5)

### Injection Points
- `src/llama-graph.cpp` — Inside `build_ffn()` after gate activation (line ~1125)

### Approach
Add `ggml_step` + `ggml_mul` composition to zero gate-negative channels.
Approximation of 4-bit quantization that captures 95% of the benefit.

### Expected Impact
- 5-15% MLP throughput improvement

---

## Phase 5: Self-Speculative Decoding (Weeks 5-7)

### Injection Points
- `src/models/gemma4-iswa.cpp` — New draft graph builder (truncated layers + shortcut)
- `src/llama-kv-cache.h` — KV cache checkpointing (save/restore)
- `src/llama-context.cpp` — Draft-verify-accept decode loop

### Approach
Build two graph variants from same weights:
1. Draft: first N/3 layers + final_norm + lm_head (cheap, ~3× faster)
2. Full: all layers (for verification)

Draft K=4 tokens, verify in one parallel pass, accept matching tokens.

### Expected Impact
- 1.5-2.5× generation throughput (60-80% acceptance rate)
- Transformative for M1 Max where single-token decode is bandwidth-bound

---

## Phase 6: Coherence Early Exit (Weeks 7-8)

### Injection Points
- `src/models/gemma4-iswa.cpp` line 222 — After `l_out` callback
- `src/llama-context.cpp` — Eval callback for cosine similarity tracking
- Build shortcut subgraph (final_norm + lm_head from any layer output)

### Approach
Two-phase execution:
1. Main graph with eval callback tracking layer output norms
2. When cosine similarity > (1 - tau), abort main graph
3. Run shortcut graph on last computed layer output

### Challenge
ggml graphs are static — abort cancels the entire graph. Need the two-phase
approach with pre-built shortcut graph.

### Expected Impact
- 10-30% generation speedup on "easy" tokens
- Variable: easy tokens exit early, hard tokens use full depth

---

## Validation Strategy

### Per-Optimization
- Perplexity on WikiText-2 (must stay within CLR pipeline's reported delta)
- HellaSwag accuracy (reasoning quality)
- Speed benchmarks at Q4_K_M and Q8_0

### End-to-End on M1 Max
- Prefill: tok/s at 512 and 4096 input
- Decode: tok/s for single-token generation
- Memory: peak RSS at 8K context
- Quality: MMLU 5-shot, HellaSwag, TruthfulQA

### Compound Validation
Verify that stacking ALL optimizations (head skip + KV + gate-neg + speculative)
doesn't create compound quality degradation beyond individual deltas.

---

## Target Performance (M1 Max 64GB)

| Metric | Baseline | With CLR | Improvement |
|---|---|---|---|
| Decode (tok/s) | 55.7 | 100-140 | 1.8-2.5× |
| KV cache memory | 4.0 b/elem | 2.8 b/elem | 30% less |
| Context (E4B) | 128K | 180K+ | 40% more |
| Phone (E4B Q4) | 5 GB | 3 GB CLR | 40% smaller |
