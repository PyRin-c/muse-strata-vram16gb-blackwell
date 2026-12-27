# muse-strata-vram16gb-blackwell

16 GB VRAM Blackwell (`sm_120a`, e.g. RTX 5080) optimization patch stack and reproducible build system for running **Muse-Glimmer-1.5-30B** up to **1M context** with **13/13 Global NVFP4 KV layers resident in VRAM**, **Meta DFlash-2 speculative decoding**, and **CPU-offloaded Vision**.

Upstream engines are tracked as pure, unmodified Git submodules under `vendor/`, and every customization is maintained as an auditable, ordered patch series under `patches/`.

## Repository Layout

```text
muse-strata-vram16gb-blackwell/
├── vendor/
│   ├── Strata/          # Pure upstream submodule (Niko1221/Strata @ v0.2.44 / 464a7bde8)
│   └── llama.cpp/       # Pure upstream submodule (ggml-org/llama.cpp @ 3aac6b710)
├── patches/
│   ├── strata/          # Ordered patch series (series.txt)
│   └── llama.cpp/       # Ordered patch series (series.txt)
├── scripts/
│   ├── apply_patches.ps1
│   ├── build_strata.ps1
│   └── build_llama.ps1
└── build/               # Out-of-tree build artifacts (git-ignored)
```

## Patch Series

### `patches/strata/`
1. **`0001-windows-utf8-manifest-cmake.patch`** — Embeds `strata-utf8.manifest` properly on MSVC standalone CUDA builds.
2. **`0002-iq2-iq3-fused-tc16-blackwell.patch`** — Zero-VRAM heterogeneous raw IQ2/IQ3 fused FFN (`Gate+Up -> SwiGLU -> Q8_1`) and fused `(Q, Gate)` kernels (`glimmer_tc16_iq_fused.cuh`), branchless `apply_sign_nib4_nz` / register `ksigns_iq2_nib4` helpers, Blackwell `sm_120a` Raw-592 compatibility, RTX 5080 (`sm_count >= 64`) split-K & SM80+ DFlash multi-projection unlock.
3. **`0003-flash-attn-tc-quant-gqa.patch`** — Quantized Global KV GQA-shared FlashAttention-2 prefill kernels (`k_flash_prefill_gqa16_tc_quant_gqa`: 256-row 8-head / 128-row 4-head tiles for `NVFP4`, `Q4_1`, `Q8_0`) plus alignment guards.
4. **`0004-ssd-persistent-disk-cache.patch`** — Automatic & explicit `.glmkv` SSD persistent KV prompt cache (`glimmer_disk_cache.hpp`, `--disk-cache-dir`, `--disk-cache-max-mib`, `--disk-cache-min-tokens`, `save_session_file`/`restore_session_file`) for C1 solo mode.
5. **`0005-muse-tool-markup-retry.patch`** — `MuseOutputParser` inline tool-markup retry support in `terminal/serve`.
6. **`0006-suffix-1m-dflash-cooperative.patch`** — Fixes 135K Suffix history silent freeze (`kGenReserve = 16384` + safe sliding-window compaction), overlaps CPU SAM construction asynchronously with GPU prefill, adds DFlash-2 cooperative Wide-32/64 promotion gating & miss cooldown, and separates `suffix_offered`/`suffix_accepted` stats.

### `patches/llama.cpp/`
1. **`0001-swa-kv-cache-type.patch`** — Adds `--cache-type-k-swa` and `--cache-type-v-swa` to decouple Sliding Window Attention (SWA) KV quantization from Global Attention KV quantization (e.g., SWA `q8_0` + Global `q4_0`).

## Quick Start (Windows / CUDA 12.8+ / VS 2022)

```powershell
# 1. Clone with submodules
git clone --recursive <repo-url>
cd muse-strata-vram16gb-blackwell

# 2. Apply patch series cleanly onto vendor/ submodules
.\scripts\apply_patches.ps1 -Reset

# 3. Build strata-glimmer (Blackwell sm_120a)
.\scripts\build_strata.ps1 -CudaArchs "120a"
# Output: build\strata\Release\strata-glimmer.exe

# 4. Build llama.cpp tools & server (Blackwell sm_120)
.\scripts\build_llama.ps1 -CudaArchs "120"
# Output: build\llama.cpp\bin\Release\llama-{server,quantize,imatrix,perplexity,bench}.exe
```

For distributable binaries, pass `-Portable` to `build_strata.ps1` (`-DSTRATA_PORTABLE=ON`).

## License

MIT License — see [LICENSE](LICENSE). Upstream projects [Niko1221/Strata](https://github.com/Niko1221/Strata) and [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) are both MIT-licensed.
