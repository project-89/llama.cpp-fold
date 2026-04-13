# CLR: Coherence Lattice Runtime Optimizations

Fork of llama.cpp with physics-derived inference optimizations from the 
Coherence Lattice Research (CLR) project.

## Optimizations

### 1. Early Exit (Static)
Truncate transformer at layer N instead of running all layers.
Physics: BKT criticality shows later layers are in the "frozen phase" — 
they refine but don't change the representation's mode.

Usage: `--clr-layers N` (default: all layers)

### 2. Self-Speculative Decoding (Planned)
Use first N layers as a draft model within the same weights.
Draft K tokens with partial model, verify with full model in one pass.

### 3. Dead Head Skip (Planned) 
Skip attention computation for heads identified as dead by the anatomy scan.
Dead heads have eligibility below tau = 0.96/sqrt(d_model).

## CLR Pipeline Integration

1. Run CLR optimization pipeline (Python): head pruning, channel pruning, weight quantization
2. Export as HuggingFace safetensors
3. Convert to GGUF: `python convert_hf_to_gguf.py --outtype bf16 model_dir`
4. Quantize: `llama-quantize model.gguf model-q4.gguf Q4_K_M`
5. Run with CLR optimizations: `llama-cli -m model-q4.gguf --clr-layers 28`

## Building

```bash
cmake -B build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j$(nproc)
```
