# muse-strata-vram16gb-blackwell

[日本語 (Main)](README.md) | **English**

16 GB VRAM Blackwell (`sm_120a`, e.g. RTX 5080) optimization patch stack, reproducible build system, and one-command full-kit launcher purpose-built for running **[`PyRin/muse-glimmer-1.5-pyrin-custom-v9`](https://huggingface.co/PyRin/muse-glimmer-1.5-pyrin-custom-v9)** (and compatible `Muse-Glimmer-1.5-30B` GGUFs such as V5) up to **1M context (`1,048,576`)** with **13/13 Global NVFP4 KV layers resident in VRAM (`0.0 MiB` host spill)**, **Meta DFlash-2 speculative decoding**, and **50-layer CPU-offloaded Vision**.

> **Recommended Companion Model (Hugging Face)**: [`PyRin/muse-glimmer-1.5-pyrin-custom-v9`](https://huggingface.co/PyRin/muse-glimmer-1.5-pyrin-custom-v9) (`9.950 GB` / `9.267 GiB` LLM, `8.550 GiB` active GPU weights + bundled `1.914 GiB` `mmproj-Q8_0`) — quantized directly from `nokeepai/Muse-Glimmer-1.5-30B-Unbound` BF16 to satisfy this engine's `13/13` zero-spill 1M VRAM budget, zero-VRAM raw `IQ2/IQ3` fused Blackwell kernels, and SM120 `S1`/`S2`/`S4`/`M1` paths ([`PyRin/muse-glimmer-1.5-pyrin-custom-v5`](https://huggingface.co/PyRin/muse-glimmer-1.5-pyrin-custom-v5) remains 100% compatible).

Upstream engines (`Strata` and `llama.cpp`) are tracked as pure, unmodified Git submodules under `vendor/`, and every optimization is maintained as an auditable, ordered patch series under `patches/`.

---

## Quick Start (Full-Kit Launchers)

Two ready-to-use root launchers are provided for both Windows and Linux — **512K (`serve_512k`, recommended)** and **1M (`serve_1m`)** — automating patch application, CUDA compilation, model download, Python `.venv` setup, and OpenAI/Anthropic-compatible server startup:

- **`serve_512k`** (`524,288` — **Recommended**): Uses `--kv nvfp4 --prefill-chunk 1024` (100% untouched). With v9 and default-ON SM120 optimizations (`S1/S2/S4`): `11.08 GiB` elastic-64K startup / `12.65 GiB` full pre-alloc (`-330 MiB` vs V5), reaching `3,836 pp/s` @ 128K and `2,794 pp/s` @ 256K.
- **`serve_1m`** (`1,048,576`) defaults to **`--prefill-chunk 512`**. The VS Code `1m-nodraft` preset (`-NoDraft -Kv nvfp4`) uses the same chunk size. The standard configuration enables patch `0007` asymmetric Global KV (`--kv nvfp4_v2`, `K=NVFP4` / `V=2-bit block-128`), workspace savings above 512K (`-1.15 GiB`) and SM120 weight pooling (`M1`). This fits **full 1M + Meta DFlash-2 + 50-layer CPU Vision** in 16 GB VRAM (`13/13` GPU zero-spill, v9 elastic-64K `10.68 GiB` / full pre-alloc `13.22 GiB`).
- **Shared Defaults (All ON out of the box)**: **SM120 Optimizations (`S1`/`S2`/`S4`/`M1` and native NVFP4 on supported hardware, auto-guarded fallback; disable via `-NoSm120Opt` / `--no-sm120-opt`)**, **PASTree-16 Tree Speculative Verification (`--draft-tree pastree` default ON; pass `-DraftTree chain` / `--draft-tree chain` for linear chain)**, **SSD Persistent KV Cache** (`./kv_cache`, 10 GiB max, 1,024 min tokens, 7-day auto-purge), `reasoning_effort = xhigh`, Meta DFlash-2 (`--host-selector 1`) + Suffix, and 50-layer lossless CPU Vision (0 VRAM)
- **Clean Shutdown**: Run **`stop_server.ps1` / `stop_server.sh`** (gracefully calls `/unload?wait=1` and stops only this repository's server processes) or press `Ctrl + C` in the terminal

### Windows (PowerShell / CUDA 12.8+ / Visual Studio 2022)

```powershell
# 1. Clone with submodules
git clone --recursive https://github.com/PyRin-c/muse-strata-vram16gb-blackwell.git
cd muse-strata-vram16gb-blackwell

# 2. Apply patches -> build -> download models -> launch OpenAI-compatible server (http://127.0.0.1:8080)
.\serve_512k.ps1 -Build -Download            # 512K context (recommended: NVFP4 + DFlash-2)
# .\serve_1m.ps1 -Build -Download            # Full 1M context (nvfp4_v2 + DFlash-2 all-in-VRAM)
```

Subsequent launches (once built and downloaded) and shutdown:

```powershell
.\serve_512k.ps1                     # Recommended 512K launch (SSD persistent cache, xhigh, DFlash-2 all ON)
.\serve_1m.ps1                       # Full 1M launch (auto nvfp4_v2 + DFlash-2)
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

## Benchmark Highlights (RTX 5080 16 GB)

### 1. Default Companion `muse-glimmer-1.5-pyrin-custom-v9` (`9.950 GB` / `8.550 GiB` GPU weights)

Measured on Windows 11 x64, RTX 5080 16 GB, patches `0001–0012`, Meta DFlash-2 (`Q4_K`, `--host-selector 1`), 50-layer CPU Vision (`Q8_0`), `--kv-swa q8_0 --suffix 1`:

| Mode / Workload | Engine VRAM (`device`) | `nvidia-smi` / Peak | Prefill | Decode / Notes |
|---|---:|---:|---:|---|
| **`serve_512k` Startup (Elastic-64K / Full Pre-Alloc)** | **`11.09 / 12.65 GiB`** | `1,463 / 440 MiB` free | — | `13/13` GPU, `0.0 MiB` spill, PASTree Shadow KV `+0.38 MiB` |
| **`serve_1m` + `M1/S1/S2/S4` Startup (Elastic-64K / Full)** | **`10.68 / 13.22 GiB`** | **`2,570` / `456 MiB`** free | — | `M1` weight pool saves `-320 MiB` (`13/13` zero-spill, Shadow KV `+0.37 MiB`) |
| **PASTree-16 vs Chain (512K `nvfp4`: Python `T=0` / C++ `T=1`)** | `+0.38 MiB` | — | — | **`107.7 → 167.6 t/s (+55.7%)`** / **`91.6 → 145.6 t/s (+58.9%)`** (direct: `204.6 / 187.4 t/s`) |
| **PASTree-16 vs Chain (JA Prose `T=0.7` w/ penalty / 16K JA)** | `+0.38 MiB` | — | — | **`55.6 → 79.5 t/s (+42.9%)`** / **`75.5 → 92.9 t/s (+23.0%)`** (1M Python: `127.8 → 174.0 t/s`) |
| **`serve_512k` + `S1/S2/S4` (16K / 64K / 128K / 256K JA, Chain)** | `11.08 GiB` | Peak `14,889 MiB` | **`5,950 / 4,783 / 3,836 / 2,794 pp/s`** | `83.7 / 58.8 / 59.2 / 65.2 t/s` (`+20–30%` prefill vs default) |
| **`serve_1m` + `M1/S1/S2/S4` (16K / 128K / 256K, `nvfp4_v2`)** | `10.68 GiB` | Peak **`13,934 MiB`** | **`5,132 / 3,479 / 2,515 pp/s`** | `64.5 / 63.1 / 50.4 t/s` (`2,044 MiB` free at 256K) |
| **vs V5 Head-to-Head (EN 16K / Code 16K / EN 128K)** | `-0.33 GiB` lighter | — | `6,063 / 6,086 / 3,868 pp/s` | **`115.7 / 86.4 / 91.5 t/s`** (`+3.6% / +8.8% / +5.1%` vs V5) |
| **vs V5 High-Accept Decode (16K / 32K)** | `-0.33 GiB` lighter | — | `6,048 / 5,636 pp/s` | **`336.3 / 288.3 t/s`** (`+6.4% / +10.5%` vs V5 `315.9 / 261.0`) |
| **45-Chunk Multi-Domain PPL ↓** | — | — | — | **`4.9648 ± 0.1109`** (`-0.0415` better than V5 `5.0063`) |

*(Note: For long Japanese creative writing / roleplay, passing `repetition_penalty: 1.05, presence_penalty: 0.25, penalty_last_n: 128` — or `repeat_penalty: 1.08, repeat_last_n: 128` — eliminates stochastic Japanese repetition loops while keeping English/code tasks fastest with no penalty.)*

### 2. Reference: Previous `muse-glimmer-1.5-pyrin-custom-v5` 5-Task Recall & 1M NIAH (Patches `0001–0007`)

Measured on Windows 11 x64, RTX 5080 16 GB, Meta DFlash-2 (`Q4_K`, `--host-selector 1`), 50-layer CPU Vision (`Q8_0`), `--kv nvfp4 --kv-swa q8_0 --elastic 1 --kv-init 65536 --prefill-chunk 1024 --suffix 1`:

| Workload | Upstream Stock Strata v0.2.44 (`--suffix 1`) | **Patched `0001–0007` (`--suffix 1`)** | Improvement / Notes |
|---|---:|---:|---|
| **128K 5-Task Recall / Prefill / Decode** | `107.2 t/s` (`niah 2/3`) / `3,297 pp/s` | **`100% (5/5)` / `3,412 pp/s` / `213.5 t/s` (peak `299.5`)** | `nvfp4`, Prefix Cache `0.029s` (`1,289x`), peak `14.2 GiB` |
| **256K 5-Task Recall / Prefill / Decode** | *(not measured)* | **`100% (5/5)` / `2,463 pp/s` / `145.0 t/s` (peak `192.9`)** | `nvfp4`, Prefix Cache `0.036s` (`2,955x`), peak `15.1 GiB` |
| **512K 5-Task Recall / Prefill / Decode** | *(not measured)* | **`80% (4/5)` `*1` / `1,604 pp/s` / `102.0 t/s` (peak `138.4`)** | `nvfp4`, Prefix Cache `0.048s` (`6,771x`), peak `14.7 GiB` |
| **1M (`1,046K` actual, DFlash-2 ON, `nvfp4_v2`)** | *(WDDM stall)* | **NIAH `100% (3/3)` / `520.0 pp/s` / `46.3 t/s` (Turn 2: `62.7`)** | `nvfp4_v2`, Prefix Cache `1.020s` (`1,972x`), `13/13` GPU (`13.54 GiB`) |
| **1M (`1,046K` actual, `-NoDraft`, `nvfp4`)** | *(not measured)* | **NIAH `2/3` `*1` / `929.5 pp/s` / `32.5 t/s` (Turn 2: `33.9`)** | `nvfp4`, Prefix Cache `1.004s` (`1,121x`), `13/13` GPU (`13.09 GiB`) |
| **Code-Editing Verbatim Copy (`1,092 tok`)** | *(not measured)* | **`594.5 t/s`** (`--suffix 0`: `527.6 t/s`) | **`+12.7%`** via Wide-32/64 promotion |
| **1M (`1,048,576`) Elastic-64K Startup** | `11.60 GiB` | **`11.00 GiB` (`nvfp4_v2`, `13/13` GPU, `0.0 MiB` spill)** | Full `--elastic 0` w/ DFlash-2: **`13.54 GiB`** (`-1.15 GiB` vs `nvfp4`) |

*(Note: `*1` At 512K, `NoLiMa`/`RULER-VT`/`RULER-AGG`/`MRCR` all scored `100%`; 512K and 1M `-NoDraft` `NIAH` reached the shared `max_tokens=256` cap mid-answer (`2/3`). With `nvfp4_v2` + DFlash-2 (`max_tokens=384`), real 1M `NIAH` passed `3/3 (100%)` and 128K 5-task scored `5/5 (100%)` peaking at `302.4 t/s`.)*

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
│   ├── strata/          # Ordered patch series (series.txt, 0001-0013)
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
7. **`0007-nvfp4-v2-asym-kv-and-1m-workspace.patch`** — Adds asymmetric Global KV format `--kv nvfp4_v2` (`K=NVFP4` 144 B/tok + `V=asymmetric 2-bit block-128` 72 B/tok = 216 B/layer/tok, saving `-0.914 GiB` at 1M across FlashAttention, Split-K TC, Paged Decode, and `.glmkv` SSD disk cache) plus `>512K`-only workspace caps (`chunk=512`, `solo_logit_cap=32`, `tile_deq_pool=32 MiB`, total `-1.15 GiB` at 1M with zero impact on `<=512K`).
8. **`0008-glimmer-s1-iq-nvfp4-lut.patch`** — S1 uses a 10 MiB lookup table for IQ2/IQ3 to NVFP4 weight conversion on Glimmer V9/V5. Enabled by default in `serve_512k` / `serve_1m` (`GLIMMER_S1_LUT=1`); opt-in via env var when invoking `strata-glimmer` directly. Requires a single SM120 GPU, one slot, supported matrices and chunks of at least 512 tokens.
9. **`0009-glimmer-s2-paired-prefill.patch`** — Set `GLIMMER_S2_PAIR=1` alongside S1 to reuse converted weights across adjacent full V9/V5 chunks of 512 or 1024 tokens. Enabled by default in `serve_512k` / `serve_1m` (opt-in when invoking `strata-glimmer` directly). Covers cold requests such as `--serve-stdio` with `reuse=false` and teacher forcing; chunks touching the final 2048 tokens, prefix reuse and generation with progress callbacks retain the original path. For comparisons, `0` selects S1 with the same buffer layout and `2` schedules pairs without sharing weights.
10. **`0010-glimmer-s4-global-pair-max.patch`** — `GLIMMER_S4_GLOBAL=1` double-buffers K/V and reduces FP16 score maxima in SM120 Global Attention. Enabled by default in `serve_512k` / `serve_1m` (disabled by default when invoking `strata-glimmer` directly). Requires contiguous staged FP16 KV, full 128-row Q tiles, 64-token alignment of the start and KV ranges, and 96 KiB of dynamic shared memory. Other calls retain the original path. S3 is optional. The `[s4]` line at shutdown counts launches and fallbacks. The [CUDA regression test](tests/s4_global.cu) checks boundary cases and intermediate state.
11. **`0011-glimmer-m1-weight-pool.patch`** — `GLIMMER_M1_POOL=1` allocates the quantized matrices of all 52 V9/V5 target layers in one GPU allocation. This reduces per-allocation padding and preserves the original weights and KV formats. It requires one SM120 GPU, one slot, context above 512K, `nvfp4_v2`, and no CPU FFN. The 256-byte aligned matrix views are excluded from IQ repacking that requires independent allocations. Enabled by default in `serve_1m` / `serve_512k` and auto-guards to `[m1] inactive` at `<=512K` (off by default when invoking `strata-glimmer` directly).
12. **`0012-glimmer-pastree16.patch`** — Training-free pair-scored tree speculative decoding **PASTree-16** for Meta DFlash-2 (adapting and extending the PASTree-16 tree formulation from [`alesha-pro/Tundra`](https://github.com/alesha-pro/Tundra), MIT, for SM120 / NVFP4 / 1M context). Includes an on-demand `<= 240`-dot Host selector (`--host-selector 1`) and bit-identical single-CTA 16-warp SM120 GPU selector (`--host-selector 0`), pooled 52-layer Shadow KV (`+0.37–0.38 MiB` VRAM across all 5 KV formats `fp16`/`q8_0`/`q4_1`/`nvfp4`/`nvfp4_v2`), `pos0 + depth[row]` SWA/RoPE positioning, `top_k`/`top_p`/`min_p` filtered + ancestor-masked repetition-penalty `T > 0` `Exp-Race` verification, dedicated Tree CUDA Graphs, and Suffix cooperation. Enabled by default in both `strata-glimmer` and `serve_512k` / `serve_1m` (switchable via `-DraftTree chain` / `--draft-tree chain` / `GLIMMER_DRAFT_TREE=chain`; auto-falls back safely when preconditions are not met). Verified by [host invariants test](tests/pastree16_host_test.cpp), [SM120 CUDA kernel test](tests/pastree16.cu), and [V9 ABBA benchmark](tests/pastree16_model_ab.py).

13. **`0013-sm120a-nvfp4-global-auto.patch`** — On supported Blackwell GPUs (SM120), text requests default to native NVFP4 for eligible Global Attention prefill chunks at any prompt length. Crossing 128K keeps the same cache policy. [Launcher tests](tests/nvfp4_attention/AUTO_RESULTS.md)

#### Native NVFP4 attention and cache reuse

Rebuild Strata with patch 0013, CUDA 12.8 or later and the single architecture `120a`. Requirements include one GPU, one slot, all Global KV on device in `nvfp4` or `nvfp4_v2` and a prefill chunk of 512 or 1,024. The first 1,024 tokens, incomplete chunks, SWA, images, decoding, and speculative verification retain their existing paths. The KV data layout stays the same.

Look for `[nvfp4-attn] auto ready=1` at startup. Each request logs its policy and the number of native calls. A short prompt or cache hit can leave `calls=0` even with `policy=native`. Quantization can change the answer. After upgrading, prompts previously cached with the original attention path are recomputed on first use. The two modes share the SSD quota. No manual cleanup is needed. Restoring a native session requires a compatible engine with the feature enabled.

#### Controlling SM120 optimizations

Both `serve_512k` and `serve_1m` enable `GLIMMER_S1_LUT=1`, `GLIMMER_S2_PAIR=1`, `GLIMMER_S4_GLOBAL=1`, `GLIMMER_M1_POOL=1`, and `GLIMMER_NVFP4_ATTN=1` by default. Use `-NoNvfp4Attn`, `--no-nvfp4-attn` or `GLIMMER_NVFP4_ATTN=0` to disable just the new path. Direct engine invocations also enable native attention by default on supported configurations.

```powershell
# Default launch
.\serve_1m.ps1

# Disable only native NVFP4 attention
.\serve_512k.ps1 -NoNvfp4Attn

# Disable the SM120 optimizations
.\serve_1m.ps1 -NoSm120Opt

# Override a single flag (launchers honor pre-set environment variables)
$env:GLIMMER_S2_PAIR = '0'
.\serve_512k.ps1
```

Look for `[m1] pooled target weights` at startup. Unsupported configurations or insufficient memory for the pool log `[m1] inactive` and use the original allocator. Prefix reuse and progress callbacks can bypass S2. Check the actual `[s2] mode=1 pairs=` count at shutdown. The [V9/V5 integration test](tests/m1_weight_pool.py) compares teacher-forced results and DFlash generation with the pool off and on, and checks fallback at 512K.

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

# Download companion V9 model + bundled mmproj (Q8_0)
hf download PyRin/muse-glimmer-1.5-pyrin-custom-v9 `
  muse-glimmer-1.5-pyrin-custom-v9.gguf `
  mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf `
  --local-dir .\models

# Download official Meta DFlash-2 drafter (Apache-2.0)
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF `
  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf `
  --local-dir .\models
```

## License

MIT License — see [LICENSE](LICENSE). Upstream projects [Niko1221/Strata](https://github.com/Niko1221/Strata) and [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) are both MIT-licensed.
