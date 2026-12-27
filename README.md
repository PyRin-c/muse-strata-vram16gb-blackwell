# muse-strata-vram16gb-blackwell

16 GB VRAM Blackwell (`sm_120a`, e.g. RTX 5080) optimization patch stack and reproducible build system, purpose-built for running **[`muse-glimmer-1.5-pyrin-custom-v5`](https://huggingface.co/PyRin-c/muse-glimmer-1.5-pyrin-custom-v5)** (and compatible `Muse-Glimmer-1.5-30B` GGUFs) up to **1M context (`1,048,576`)** with **13/13 Global NVFP4 KV layers resident in VRAM (`0.0 MiB` host spill)**, **Meta DFlash-2 speculative decoding**, and **50-layer CPU-offloaded Vision**.

> **Companion Model (Hugging Face)**: [`muse-glimmer-1.5-pyrin-custom-v5`](https://huggingface.co/PyRin-c/muse-glimmer-1.5-pyrin-custom-v5) (`10.220 GiB` LLM + bundled `1.914 GiB` `mmproj-Q8_0`) — quantized specifically to match this engine's `13/13` zero-spill 1M VRAM ceiling and raw `IQ2/IQ3` fused Blackwell kernels.

Upstream engines are tracked as pure, unmodified Git submodules under `vendor/`, and every customization is maintained as an auditable, ordered patch series under `patches/`.

## Benchmark Highlights (RTX 5080 16 GB, `muse-glimmer-1.5-pyrin-custom-v5`)

Measured on Windows 11 x64, RTX 5080 16 GB, Meta DFlash-2 (`Q4_K`, `--host-selector 1`), CPU Vision (`Q8_0`), `--kv nvfp4 --kv-swa q8_0 --elastic 1 --kv-init 65536 --prefill-chunk 1024 --suffix 1`:

| Workload | Stock Strata v0.2.44 (`--suffix 1`, `V4-13L`) | **Patched `0001–0006` (`--suffix 1`, `V5`)** | Improvement |
|---|---:|---:|---|
| **128K Retrieval (`niah` / `nolima` / `ruler_agg`)** | `107.2 t/s` (`niah 2/3`) | **`166.2–213.5 t/s` (`5/5 100%`)** | **`+55%` to `+99%` Decode & 100% recall** |
| **128K Prefill / Prefix Cache Hit TTFT** | `3,297 t/s` | **`3,412 t/s` / `0.029s` (`1,289x`)** | Faster PP + instant warm TTFT |
| **256K 5-Task Recall / Avg Decode** | — | **`100% (5/5)` / `2,463 pp/s` / `145.0 t/s` (peak `192.9`)** | `15.1 GiB` peak VRAM |
| **Code-Editing Verbatim Copy (`1,092 tok`)** | — | **`594.5 t/s`** (`527.6 t/s` w/ `--suffix 0`) | **`+12.7%` (`+66.9 t/s`)** via Wide-32/64 |
| **1M (`1,048,576`) Startup Allocation** | `11.60 GiB` device (`V4-13L`) | **`11.16 GiB` (`V4`) / `11.28 GiB` (`V5`, `13/13` GPU, `1,813 MiB` free)** | **`-450 MiB` VRAM saved** |

## Repository Layout

```text
muse-strata-vram16gb-blackwell/
├── vendor/
│   ├── Strata/          # Pure upstream submodule (Niko1221/Strata @ v0.2.44 / 464a7bde8)
│   └── llama.cpp/       # Pure upstream submodule (ggml-org/llama.cpp @ 3aac6b710)
├── patches/
│   ├── strata/          # Ordered patch series (series.txt, 0001-0006)
│   └── llama.cpp/       # Ordered patch series (series.txt, 0001)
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
5. **`0005-muse-tool-markup-retry.patch`** — `MuseOutputParser` inline tool-markup retry support in `terminal/serve` (25/25 unit tests passing).
6. **`0006-suffix-1m-dflash-cooperative.patch`** — Fixes 135K Suffix history silent freeze (`kGenReserve = 16384` + safe sliding-window compaction), overlaps CPU SAM construction asynchronously with GPU prefill, adds DFlash-2 cooperative Wide-32/64 promotion gating & miss cooldown, and separates `suffix_offered`/`suffix_accepted` stats.

### `patches/llama.cpp/`
1. **`0001-swa-kv-cache-type.patch`** — Adds `--cache-type-k-swa` and `--cache-type-v-swa` to decouple Sliding Window Attention (SWA) KV quantization from Global Attention KV quantization (e.g., SWA `q8_0` + Global `q4_0`).

## Quick Start (Windows / CUDA 12.8+ / VS 2022)

```powershell
# 1. Clone with submodules
git clone --recursive https://github.com/PyRin-c/muse-strata-vram16gb-blackwell.git
cd muse-strata-vram16gb-blackwell

# 2. Apply patch series cleanly onto vendor/ submodules
.\scripts\apply_patches.ps1 -Reset

# 3. Build strata-glimmer (Blackwell sm_120a; add -Portable for static MSVC CRT)
.\scripts\build_strata.ps1 -CudaArchs "120a"
# Output: build\strata\Release\strata-glimmer.exe

# 4. Build llama.cpp tools & server (Blackwell sm_120)
.\scripts\build_llama.ps1 -CudaArchs "120"
# Output: build\llama.cpp\bin\Release\llama-{server,quantize,imatrix,perplexity,bench}.exe
```

### Recommended 1M Context Launch (`strata-glimmer` + `muse-glimmer-1.5-pyrin-custom-v5`)

1. Download the companion V5 model + bundled `mmproj` from Hugging Face:

```powershell
hf download PyRin-c/muse-glimmer-1.5-pyrin-custom-v5 `
  muse-glimmer-1.5-pyrin-custom-v5.gguf `
  mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf `
  --local-dir .\models
```

2. Download the official Meta DFlash-2 drafter from [`meta-models/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) (Apache-2.0):

```powershell
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF `
  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf `
  --local-dir .\models
```

3. Launch `strata-glimmer.exe` (1M context, 13/13 GPU NVFP4 KV zero-spill, DFlash-2 + Suffix, 50L CPU Vision):

```powershell
.\build\strata\Release\strata-glimmer.exe --serve `
  --model .\models\muse-glimmer-1.5-pyrin-custom-v5.gguf `
  --ctx 1048576 `
  --kv nvfp4 --kv-swa q8_0 `
  --elastic 1 --kv-init 65536 --prefill-chunk 1024 `
  --suffix 1 --host-selector 1 `
  --draft .\models\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf `
  --mmproj .\models\mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf --vision-mode cpu
```

## License

MIT License — see [LICENSE](LICENSE). Upstream projects [Niko1221/Strata](https://github.com/Niko1221/Strata) and [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) are both MIT-licensed.
