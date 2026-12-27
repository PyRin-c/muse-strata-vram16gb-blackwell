# muse-strata-vram16gb-blackwell

[日本語 (Main)](README.md) | **English**

16 GB VRAM Blackwell (`sm_120a`, e.g. RTX 5080) optimization patch stack, reproducible build system, and one-command full-kit launcher purpose-built for running **[`PyRin/muse-glimmer-1.5-pyrin-custom-v5`](https://huggingface.co/PyRin/muse-glimmer-1.5-pyrin-custom-v5)** (and compatible `Muse-Glimmer-1.5-30B` GGUFs) up to **1M context (`1,048,576`)** with **13/13 Global NVFP4 KV layers resident in VRAM (`0.0 MiB` host spill)**, **Meta DFlash-2 speculative decoding**, and **50-layer CPU-offloaded Vision**.

> **Recommended Companion Model (Hugging Face)**: [`PyRin/muse-glimmer-1.5-pyrin-custom-v5`](https://huggingface.co/PyRin/muse-glimmer-1.5-pyrin-custom-v5) (`10.220 GiB` LLM + bundled `1.914 GiB` `mmproj-Q8_0`) — quantized specifically to match this engine's `13/13` zero-spill 1M VRAM ceiling and zero-VRAM raw `IQ2/IQ3` fused Blackwell kernels.

Upstream engines (`Strata` and `llama.cpp`) are tracked as pure, unmodified Git submodules under `vendor/`, and every optimization is maintained as an auditable, ordered patch series under `patches/`.

---

## Quick Start (Full-Kit Launchers)

Two ready-to-use root launchers are provided for both Windows and Linux — **512K (`serve_512k`, recommended)** and **1M (`serve_1m`)** — automating patch application, CUDA compilation, model download, Python `.venv` setup, and OpenAI/Anthropic-compatible server startup:

- **`serve_512k`** (`524,288` — **Recommended**): Fits full 512K + DFlash-2 in `12.98 GiB` (`~1.3 GiB` free VRAM headroom on Windows desktop) for rock-solid speed across 0–512K (`213.5 t/s` @ 128K / `145.0 t/s` @ 256K / `102.0 t/s` @ 512K)
- **`serve_1m`** (`1,048,576`): Full 1M context with 13/13 Global NVFP4 KV layers on GPU (pass `-NoDraft` / `--no-draft` when feeding >512K–1M tokens on a Windows desktop; further VRAM optimizations for full 1M + DFlash-2 are planned in upcoming patches)
- **Shared Defaults (All ON out of the box)**: **SSD Persistent KV Cache** (`./kv_cache`, 10 GiB max, 1,024 min tokens, 7-day auto-purge), `reasoning_effort = xhigh`, `prefill-chunk = 1024`, Meta DFlash-2 (`--host-selector 1`) + Suffix, and 50-layer lossless CPU Vision (0 VRAM)
- **Clean Shutdown**: Run **`stop_server.ps1` / `stop_server.sh`** (gracefully calls `/unload?wait=1` and stops only this repository's server processes) or press `Ctrl + C` in the terminal

### Windows (PowerShell / CUDA 12.8+ / Visual Studio 2022)

```powershell
# 1. Clone with submodules
git clone --recursive https://github.com/PyRin-c/muse-strata-vram16gb-blackwell.git
cd muse-strata-vram16gb-blackwell

# 2. Apply patches -> build -> download models -> launch OpenAI-compatible server (http://127.0.0.1:8080)
.\serve_512k.ps1 -Build -Download            # 512K context (recommended: full DFlash-2 headroom)
# .\serve_1m.ps1 -Build -Download -NoDraft   # Full 1M context (Windows >512K-1M input)
```

Subsequent launches (once built and downloaded) and shutdown:

```powershell
.\serve_512k.ps1                     # Recommended 512K launch (SSD persistent cache, xhigh, DFlash-2 all ON)
.\serve_1m.ps1 -NoDraft              # Full 1M launch (for >512K actual input on Windows)
.\stop_server.ps1                    # Gracefully stop only this repo's server & free VRAM

# Optional overrides: disable SSD cache / adjust effort / 256K llama.cpp engine
.\serve_512k.ps1 -NoDiskCache -ReasoningEffort low -Port 8080
.\serve_512k.ps1 -Engine llama -Ctx 262144
```

### Linux (Bash / CUDA 12.8+ / CMake)

```bash
git clone --recursive https://github.com/PyRin-c/muse-strata-vram16gb-blackwell.git
cd muse-strata-vram16gb-blackwell

chmod +x ./serve_512k.sh ./serve_1m.sh ./stop_server.sh
./serve_512k.sh --build --download           # 512K context (recommended)
# ./serve_1m.sh --build --download           # Full 1M context
# ./stop_server.sh                           # Gracefully stop only this repo's server & free VRAM
```

---

## Benchmark Highlights (RTX 5080 16 GB, `muse-glimmer-1.5-pyrin-custom-v5`)

Measured on Windows 11 x64, RTX 5080 16 GB, Meta DFlash-2 (`Q4_K`, `--host-selector 1`), 50-layer CPU Vision (`Q8_0`), `--kv nvfp4 --kv-swa q8_0 --elastic 1 --kv-init 65536 --prefill-chunk 1024 --suffix 1`:

| Workload | Upstream Stock Strata v0.2.44 (`--suffix 1`) | **Patched `0001–0006` (`--suffix 1`)** | Improvement / Notes |
|---|---:|---:|---|
| **128K 5-Task Recall / Prefill / Decode** | `107.2 t/s` (`niah 2/3`) / `3,297 pp/s` | **`100% (5/5)` / `3,412 pp/s` / `213.5 t/s` (peak `299.5`)** | Prefix Cache `0.029s` (`1,289x`), peak `14.2 GiB` |
| **256K 5-Task Recall / Prefill / Decode** | *(not measured)* | **`100% (5/5)` / `2,463 pp/s` / `145.0 t/s` (peak `192.9`)** | Prefix Cache `0.036s` (`2,955x`), peak `15.1 GiB` |
| **512K 5-Task Recall / Prefill / Decode** | *(not measured)* | **`80% (4/5)` `*1` / `1,604 pp/s` / `102.0 t/s` (peak `138.4`)** | Prefix Cache `0.048s` (`6,771x`), peak `14.7 GiB` |
| **1M (`1,046K` actual, `-NoDraft`)** | *(not measured)* | **NIAH `2/3` `*1` / `929.5 pp/s` / `32.5 t/s` (`33.9`)** | Prefix Cache `1.004s` (`1,121x`), peak `14.7 GiB` (`13/13` GPU) |
| **Code-Editing Verbatim Copy (`1,092 tok`)** | *(not measured)* | **`594.5 t/s`** (`--suffix 0`: `527.6 t/s`) | **`+12.7%`** via Wide-32/64 promotion |
| **1M (`1,048,576`) Startup Allocation** | `11.60 GiB` | **`11.28 GiB` (`13/13` GPU, `0.0 MiB` spill, `1,813 MiB` free)** | Zero-VRAM fused IQ savings (full `--elastic 0`: `13.09 GiB` `-NoDraft` / `14.68 GiB` w/ DFlash) |

*(Note: `*1` At 512K, `NoLiMa`/`RULER-VT`/`RULER-AGG`/`MRCR` all scored `100%`; both 512K and 1M `NIAH` reached the shared `max_tokens=256` cap mid-answer (`finish_reason=length`, `2/3`). On a Windows desktop, pass `-NoDraft` when feeding >512K–1M tokens to prevent WDDM shared-memory paging.)*

---

## Repository Layout

```text
muse-strata-vram16gb-blackwell/
├── serve_1m.ps1         # Windows 1M (1,048,576) full-kit launcher
├── serve_512k.ps1       # Windows 512K (524,288) full-kit launcher
├── stop_server.ps1      # Windows graceful stop script (repo-scoped, frees VRAM)
├── serve_1m.sh          # Linux 1M (1,048,576) full-kit launcher
├── serve_512k.sh        # Linux 512K (524,288) full-kit launcher
├── stop_server.sh       # Linux graceful stop script (repo-scoped, frees VRAM)
├── vendor/
│   ├── Strata/          # Pure upstream submodule (Niko1221/Strata @ v0.2.44 / 464a7bde8)
│   └── llama.cpp/       # Pure upstream submodule (ggml-org/llama.cpp @ 3aac6b710)
├── patches/
│   ├── strata/          # Ordered patch series (series.txt, 0001-0006)
│   └── llama.cpp/       # Ordered patch series (series.txt, 0001)
├── scripts/
│   ├── serve_core.ps1   # Shared Windows launcher implementation
│   ├── serve_core.sh    # Shared Linux launcher implementation
│   ├── apply_patches.ps1
│   ├── build_strata.ps1
│   └── build_llama.ps1
└── build/               # Out-of-tree build artifacts (git-ignored)
```

---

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

---

## Manual Build & Model Download

```powershell
# Reapply patch series cleanly
.\scripts\apply_patches.ps1 -Reset

# Build strata-glimmer (add -Portable for static MSVC CRT)
.\scripts\build_strata.ps1 -CudaArchs "120a"

# Build llama.cpp tools & server
.\scripts\build_llama.ps1 -CudaArchs "120"

# Download companion V5 model + bundled mmproj (Q8_0)
hf download PyRin/muse-glimmer-1.5-pyrin-custom-v5 `
  muse-glimmer-1.5-pyrin-custom-v5.gguf `
  mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf `
  --local-dir .\models

# Download official Meta DFlash-2 drafter (Apache-2.0)
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF `
  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf `
  --local-dir .\models
```

## License

MIT License — see [LICENSE](LICENSE). Upstream projects [Niko1221/Strata](https://github.com/Niko1221/Strata) and [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) are both MIT-licensed.
