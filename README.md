# muse-strata-vram16gb-blackwell

**日本語** | [English](README_en.md)

**RTX 5080 (Blackwell `sm_120a`, 16 GB VRAM)** 上で **[`PyRin/muse-glimmer-1.5-pyrin-custom-v9`](https://huggingface.co/PyRin/muse-glimmer-1.5-pyrin-custom-v9)**（および V5 等の互換 `Muse-Glimmer-1.5-30B` GGUF）を **フル 1M コンテキスト（`1,048,576`）・Global NVFP4 KV 全 13/13 層 GPU 常駐（ホストスピル `0.0 MiB`）・Meta DFlash-2 投機的デコード・50 層 CPU Vision 併用** で動作させるための最適化パッチ群・再現ビルドシステム・ワンコマンド起動キットです。

> **推奨コンパニオンモデル（Hugging Face）**: [`PyRin/muse-glimmer-1.5-pyrin-custom-v9`](https://huggingface.co/PyRin/muse-glimmer-1.5-pyrin-custom-v9)（本体 `9.950 GB` / `9.267 GiB`・実 GPU 重み `8.550 GiB` ＋ 同梱 `mmproj-Q8_0` `1.914 GiB`）— `nokeepai/Muse-Glimmer-1.5-30B-Unbound` BF16 原本から直接 Pareto-WCE 量子化し、本エンジンの 1M `13/13` ゼロスピル・Zero-VRAM IQ2/IQ3 融合・SM120 `S1`/`S2`/`S4`/`M1` すべてに完全適合するよう設計されています（前作 [`PyRin/muse-glimmer-1.5-pyrin-custom-v5`](https://huggingface.co/PyRin/muse-glimmer-1.5-pyrin-custom-v5) も引き続き互換動作します）。

上流の推論エンジン（`Strata`・`llama.cpp`）は `vendor/` 配下に無改変の Git サブモジュールとして固定し、すべての最適化は `patches/` 配下の連番パッチとして透過的に管理しています。

---

## クイックスタート（フルキット起動）

ルート直下に **512K 用（[`serve_512k.ps1`](serve_512k.ps1) / [`serve_512k.sh`](serve_512k.sh)・推奨）** と **1M 用（[`serve_1m.ps1`](serve_1m.ps1) / [`serve_1m.sh`](serve_1m.sh)）** の 2 種類のフルキット起動スクリプトを用意しています。パッチ適用・ビルド・モデル取得・OpenAI 互換サーバー起動まで一気通貫で実行できます。

- **`serve_512k`** (`524,288`・**推奨**): `--kv nvfp4 --prefill-chunk 1024`（従来そのまま無影響）。v9 併用時は Elastic-64K 起動 `11.08 GiB` / フル事前確保 `12.65 GiB`（V5 比 `-330 MiB`）、既定 ON の SM120 最適化（`S1/S2/S4`）により 128K Prefill `3,836 pp/s`・256K `2,794 pp/s` を達成します。
- **`serve_1m`** (`1,048,576`) の既定値は **`--prefill-chunk 512`** です。VS Code の `1m-nodraft`（`-NoDraft -Kv nvfp4`）も同じチャンク長を使います。通常構成ではパッチ `0007` の非対称 KV（`--kv nvfp4_v2`、`K=NVFP4` / `V=2-bit block-128`）、`> 512K` 専用省メモリ設定、SM120 一括確保（`M1`）を自動適用し、**16 GB VRAM 単体でフル 1M＋Meta DFlash-2＋50 層 CPU Vision の全乗せ常駐（`13/13` GPU・スピル `0.0 MiB`、v9 Elastic-64K `10.68 GiB`・フル事前確保 `13.22 GiB`）** に対応します。
- **共通デフォルト設定**: **SM120 最適化（`S1`/`S2`/`S4`/`M1`・対応環境でネイティブ NVFP4、非対応時は自動フォールバック・無効化は `-NoSm120Opt` / `--no-sm120-opt`）**・**PASTree-16 木構造投機デコード（`--draft-tree pastree` 既定 ON、従来直列は `-DraftTree chain` / `--draft-tree chain`）**・**SSD 永続 KV キャッシュ自動 ON**（`./kv_cache`, 最大 `10 GiB`, 最小 `1,024 tok`, `7 日` 自動期限パージ）・`reasoning_effort = xhigh`・Meta DFlash-2 (`--host-selector 1`) ＋ Suffix・50 層無劣化 CPU Vision（VRAM 0）
- **安全停止**: ルート直下の **`stop_server.ps1` / `stop_server.sh`**（当リポジトリのサーバーのみ `/unload?wait=1` → クリーン終了＆VRAM 解放）または端末で `Ctrl + C`

### Windows (PowerShell / CUDA 12.8+ / Visual Studio 2022)

```powershell
# 1. サブモジュール込みでクローン
git clone --recursive https://github.com/PyRin-c/muse-strata-vram16gb-blackwell.git
cd muse-strata-vram16gb-blackwell

# 2. パッチ適用 → ビルド → モデル自動取得 → OpenAI 互換サーバー起動 (http://127.0.0.1:8080)
.\serve_512k.ps1 -Build -Download            # 512K コンテキストで起動（推奨・NVFP4 + DFlash-2）
# .\serve_1m.ps1 -Build -Download            # 1M コンテキストで起動（nvfp4_v2 + DFlash-2 全乗せ）
```

2 回目以降の起動（ビルド・ダウンロード済みの場合）と停止：

```powershell
.\serve_512k.ps1                     # 512K 推奨起動（SSD 永続キャッシュ・xhigh・DFlash-2 すべて既定 ON）
.\serve_1m.ps1                       # フル 1M 起動（nvfp4_v2 + DFlash-2 全乗せ自動適用）
.\stop_server.ps1                    # 当リポジトリのサーバーのみ安全停止＆VRAM 解放

# オプション例: SSD キャッシュ無効化 / 推論エフォート変更 / 256K llama.cpp モード
.\serve_512k.ps1 -NoDiskCache -ReasoningEffort low -Port 8080
.\serve_512k.ps1 -Engine llama -Ctx 262144
```

### Linux (Bash / CUDA 12.8+ / CMake)

```bash
git clone --recursive https://github.com/PyRin-c/muse-strata-vram16gb-blackwell.git
cd muse-strata-vram16gb-blackwell

chmod +x ./serve_512k.sh ./serve_1m.sh ./stop_server.sh
./serve_512k.sh --build --download           # 512K コンテキストで起動（推奨）
# ./serve_1m.sh --build --download           # 1M コンテキストで起動
# ./stop_server.sh                           # 当リポジトリのサーバーのみ安全停止＆VRAM 解放
```

---

## ベンチマーク結果（RTX 5080 16 GB）

### 1. 最新既定モデル `muse-glimmer-1.5-pyrin-custom-v9`（`9.950 GB` / 実 GPU `8.550 GiB`）実測

測定環境: Windows 11 x64 / RTX 5080 16 GB / パッチ `0001–0012` / Meta DFlash-2 (`Q4_K`, `--host-selector 1`) / 50 層 CPU Vision (`Q8_0`) / `--kv-swa q8_0 --suffix 1`

| 構成・ワークロード | エンジン VRAM (`device`) | 実機 `nvidia-smi` / Peak | Prefill | Decode / 備考 |
|---|---:|---:|---:|---|
| **`serve_512k` 起動時（Elastic-64K / フル事前確保）** | **`11.09 / 12.65 GiB`** | 空き `1,463 / 440 MiB` | — | `13/13` GPU・スピル `0.0 MiB`・PASTree Shadow KV `+0.38 MiB` |
| **`serve_1m` + `M1/S1/S2/S4` 起動時（Elastic-64K / フル）** | **`10.68 / 13.22 GiB`** | 空き **`2,570` / `456 MiB`** | — | `M1` 一括確保でさらに `-320 MiB`（`13/13` ゼロスピル・Shadow KV `+0.37 MiB`） |
| **PASTree-16 vs Chain（512K `nvfp4`・Python `T=0` / C++ `T=1`）** | `+0.38 MiB` | — | — | **`107.7 → 167.6 t/s (+55.7%)`** / **`91.6 → 145.6 t/s (+58.9%)`**（直接回答 `204.6 / 187.4 t/s`） |
| **PASTree-16 vs Chain（日本語小説 `T=0.7` ペナルティ有 / 16K JA 要約）** | `+0.38 MiB` | — | — | **`55.6 → 79.5 t/s (+42.9%)`** / **`75.5 → 92.9 t/s (+23.0%)`**（1M Python `127.8 → 174.0 t/s`） |
| **`serve_512k` + `S1/S2/S4`（16K / 64K / 128K / 256K JA 要約, Chain）** | `11.08 GiB` | Peak `14,889 MiB` | **`5,950 / 4,783 / 3,836 / 2,794 pp/s`** | `83.7 / 58.8 / 59.2 / 65.2 t/s`（既定比 Prefill `+20–30%`） |
| **`serve_1m` + `M1/S1/S2/S4`（16K / 128K / 256K, `nvfp4_v2`）** | `10.68 GiB` | Peak **`13,934 MiB`** | **`5,132 / 3,479 / 2,515 pp/s`** | `64.5 / 63.1 / 50.4 t/s`（256K 時点で空き `2,044 MiB`） |
| **対 V5 同条件比較（EN 16K / Code 16K / EN 128K, `S1/S2/S4`）** | `-0.33 GiB` 軽量 | — | `6,063 / 6,086 / 3,868 pp/s` | **`115.7 / 86.4 / 91.5 t/s`**（V5 比 **`+3.6% / +8.8% / +5.1%`**） |
| **対 V5 高受理ワークロード（16K / 32K）** | `-0.33 GiB` 軽量 | — | `6,048 / 5,636 pp/s` | **`336.3 / 288.3 t/s`**（V5 `315.9 / 261.0` 比 **`+6.4% / +10.5%`**） |
| **多ドメイン 45-chunk PPL ↓** | — | — | — | **`4.9648 ± 0.1109`**（V5 `5.0063` 比 `-0.0415` 改善） |

*(※ 日本語の長文創作・ロールプレイで反復ループを防ぎたい場合は、リクエスト側で `repetition_penalty: 1.05, presence_penalty: 0.25, penalty_last_n: 128`（または `repeat_penalty: 1.08, repeat_last_n: 128`）の併用を推奨します。英語・コード・技術用途は既定のペナルティ無指定が最速です)*

### 2. 参考：前作 `muse-glimmer-1.5-pyrin-custom-v5` 長文想起 5 タスク・1M NIAH 実測（パッチ `0001–0007`）

測定環境: Windows 11 x64 / RTX 5080 16 GB / Meta DFlash-2 (`Q4_K`, `--host-selector 1`) / 50 層 CPU Vision (`Q8_0`) / `--kv nvfp4 --kv-swa q8_0 --elastic 1 --kv-init 65536 --prefill-chunk 1024 --suffix 1`

| ワークロード | 上流 Stock Strata v0.2.44 (`--suffix 1`) | **本リポジトリ適用版 (`0001–0007`, `--suffix 1`)** | 改善点・詳細 |
|---|---:|---:|---|
| **128K 5 タスク正解率 / Prefill / Decode** | `107.2 t/s` (`niah 2/3`) / `3,297 pp/s` | **`100% (5/5)` / `3,412 pp/s` / `213.5 t/s`（最高 `299.5`）** | `nvfp4`, Prefix Cache `0.029s` (`1,289x`), Peak `14.2 GiB` |
| **256K 5 タスク正解率 / Prefill / Decode** | *(未計測)* | **`100% (5/5)` / `2,463 pp/s` / `145.0 t/s`（最高 `192.9`）** | `nvfp4`, Prefix Cache `0.036s` (`2,955x`), Peak `15.1 GiB` |
| **512K 5 タスク正解率 / Prefill / Decode** | *(未計測)* | **`80% (4/5)` `*1` / `1,604 pp/s` / `102.0 t/s`（最高 `138.4`）** | `nvfp4`, Prefix Cache `0.048s` (`6,771x`), Peak `14.7 GiB` |
| **1M (`1,046K` 実入力・DFlash-2 併用, `nvfp4_v2`)** | *(WDDM 破綻)* | **NIAH `100% (3/3)` / `520.0 pp/s` / `46.3 t/s`（Turn 2: `62.7`）** | `nvfp4_v2`, Prefix Cache `1.020s` (`1,972x`), `13/13` GPU (`13.54 GiB`) |
| **1M (`1,046K` 実入力・`-NoDraft`, `nvfp4`)** | *(未計測)* | **NIAH `2/3` `*1` / `929.5 pp/s` / `32.5 t/s`（Turn 2: `33.9`）** | `nvfp4`, Prefix Cache `1.004s` (`1,121x`), `13/13` GPU (`13.09 GiB`) |
| **コード編集コピー負荷 (`1,092 tok`)** | *(未計測)* | **`594.5 t/s`**（`--suffix 0`: `527.6 t/s`） | Wide-32/64 昇格で **`+12.7%`** |
| **1M (`1,048,576`) Elastic-64K 起動時 VRAM** | `11.60 GiB` | **`11.00 GiB`（`nvfp4_v2`, `13/13` GPU・スピル `0.0 MiB`）** | `--elastic 0` フル事前確保時: `13.54 GiB`（DFlash-2 併用、`nvfp4` 比 `-1.15 GiB`） |

*(※ `*1` 512K は `NoLiMa`/`RULER-VT`/`RULER-AGG`/`MRCR` の 4 タスク全問正解。512K および 1M `-NoDraft` の `NIAH` は `max_tokens=256` 上限による途中切れのため `2/3`。1M `nvfp4_v2` + DFlash-2 は `max_tokens=384` で `3/3 (100%)` 完走。`nvfp4_v2` 実カーネル単体の 128K 5 タスクも `5/5 (100%)` / 最高 `302.4 t/s` を確認済み)*

---

## リポジトリ構成

```text
muse-strata-vram16gb-blackwell/
├── serve_1m.ps1         # Windows 1M (1,048,576) フルキット起動スクリプト
├── serve_512k.ps1       # Windows 512K (524,288) フルキット起動スクリプト
├── stop_server.ps1      # Windows 安全停止スクリプト（当リポ専用・VRAM 解放）
├── serve_1m.sh          # Linux 1M (1,048,576) フルキット起動スクリプト
├── serve_512k.sh        # Linux 512K (524,288) フルキット起動スクリプト
├── stop_server.sh       # Linux 安全停止スクリプト（当リポ専用・VRAM 解放）
├── vendor/
│   ├── Strata/          # 無改変 upstream サブモジュール (Niko1221/Strata @ v0.2.44 / 464a7bde8)
│   └── llama.cpp/       # 無改変 upstream サブモジュール (ggml-org/llama.cpp @ 3aac6b710)
├── patches/
│   ├── strata/          # Strata 向け連番パッチ (series.txt, 0001–0013)
│   └── llama.cpp/       # llama.cpp 向け連番パッチ (series.txt, 0001)
├── scripts/
│   ├── serve_core.ps1   # Windows 共通起動本体
│   ├── serve_core.sh    # Linux 共通起動本体
│   ├── apply_patches.ps1
│   ├── build_strata.ps1
│   └── build_llama.ps1
└── build/               # アウトオブツリービルド出力先 (git-ignored)
```

---

## パッチ一覧

### `patches/strata/`
1. **`0001-windows-utf8-manifest-cmake.patch`** — MSVC スタンドアロン CUDA ビルドへの `strata-utf8.manifest` 埋め込み修正。
2. **`0002-iq2-iq3-fused-tc16-blackwell.patch`** — Zero-VRAM 異種混合 IQ2/IQ3 融合 FFN (`Gate+Up -> SwiGLU -> Q8_1`) および融合 `(Q, Gate)` カーネル（`glimmer_tc16_iq_fused.cuh`）、分岐レス `apply_sign_nib4_nz` / レジスタ `ksigns_iq2_nib4`、Blackwell `sm_120a` Raw-592 統合、RTX 5080（`sm_count >= 64`）Split-K・SM80+ DFlash マルチ射影の解放。
3. **`0003-flash-attn-tc-quant-gqa.patch`** — 量子化 Global KV（`NVFP4` / `Q4_1` / `Q8_0`）向け GQA 共有 FlashAttention-2 Prefill カーネル（256 行 8-head / 128 行 4-head タイル）＋アライメント検証。
4. **`0004-ssd-persistent-disk-cache.patch`** — C1 ソロ向け `.glmkv` 自動＆明示 SSD 永続 KV プロンプトキャッシュ（`glimmer_disk_cache.hpp`, `--disk-cache-dir`, `--disk-cache-max-mib`, `--disk-cache-min-tokens`）。
5. **`0005-muse-tool-markup-retry.patch`** — `terminal/serve` の `MuseOutputParser` 向けインラインツールコールマークアップ自動リトライ対応（単体テスト 25/25 PASS）。
6. **`0006-suffix-1m-dflash-cooperative.patch`** — 135K 超過時の Suffix 履歴サイレント凍結修正（`kGenReserve = 16384` ＋安全スライディング圧縮）、GPU Prefill と並列化した非同期 CPU SAM 構築、DFlash-2 協調 Wide-32/64 昇格ゲーティング＆ミスクールダウン、および `suffix_offered`/`suffix_accepted` 統計分離。
7. **`0007-nvfp4-v2-asym-kv-and-1m-workspace.patch`** — Global KV 向け非対称量子化形式 `--kv nvfp4_v2`（Key `NVFP4` `144 B/tok` ＋ Value 非対称 2-bit block-128 `72 B/tok` ＝ `216 B/層/tok`、1M で `-0.914 GiB`・全 FlashAttention/Split-K/Paged/`.glmkv` ディスクキャッシュ完全対応）および `> 512K` 限定ワークスペース節約（自動 `chunk=512`・`solo_logit_cap=32`・`tile_deq_pool=32 MiB`、合計 `-1.15 GiB`、`<= 512K` 完全無影響）。
8. **`0008-glimmer-s1-iq-nvfp4-lut.patch`** — Glimmer V9/V5 の IQ2・IQ3 重みを NVFP4 に展開する際、10 MiB の表を使います。単一 GPU・単一スロットの SM120 で、対応する行列と 512 トークン以上のチャンクが対象です。`serve_512k` / `serve_1m` ランチャーでは既定で `GLIMMER_S1_LUT=1` が有効になります（エンジン単体直起動時は環境変数で opt-in）。
9. **`0009-glimmer-s2-paired-prefill.patch`** — S1 に加えて `GLIMMER_S2_PAIR=1` を設定すると、V9/V5 の連続する2チャンクで変換済み重みを共有します。チャンク長 512 または 1024、`--serve-stdio` の `reuse=false` などのコールド入力と教師強制が対象です。末尾 2,048 トークンにかかるチャンク、進捗通知やキャッシュ再利用を伴う生成は従来経路を使います。`serve_512k` / `serve_1m` ランチャーでは既定 ON です（エンジン単体直起動時は既定無効）。比較用に `0` で同じメモリ配置の S1 単独、`2` で2チャンク処理のみを選べます。
10. **`0010-glimmer-s4-global-pair-max.patch`** — `GLIMMER_S4_GLOBAL=1` で SM120 の Global Attention に K/V の二重バッファと FP16 最大値集約を使います。`serve_512k` / `serve_1m` ランチャーでは既定 ON です（エンジン単体直起動時は既定無効）。連続した FP16 展開領域を使い、Q が128行単位で開始位置と KV 区間が64トークン境界にそろう場合に限ります。動的共有メモリ 96 KiB を確保できない場合や端数のある入力は従来経路に戻ります。S3 は不要です。終了時の `[s4]` ログで適用・切り替え回数を確認できます。 境界条件と中間状態を [CUDA 回帰テスト](tests/s4_global.cu) で確認できます。
11. **`0011-glimmer-m1-weight-pool.patch`** — `GLIMMER_M1_POOL=1` で V9/V5 本体 52 層の量子化行列を GPU に一括確保します。個別確保時の端数を削減し、元の重みと KV 形式を保ちます。SM120 単機、単一スロット、512K 超、`nvfp4_v2`、CPU FFN なしが対象です。行列は 256 バイト境界に配置し、独立した領域を必要とする IQ 再パックは対象外にします。`serve_1m` / `serve_512k` ランチャーでは既定 ON で、`<=512K` 時は自動ガードにより `[m1] inactive` へフォールバックします（エンジン単体直起動時は既定無効）。
12. **`0012-glimmer-pastree16.patch`** — Meta DFlash-2 向け追加学習不要のペアスコア木構造投機デコード **PASTree-16**（[`alesha-pro/Tundra`](https://github.com/alesha-pro/Tundra) MIT の木定式化を SM120 / NVFP4 / 1M 向けに再設計・拡張）。オンデマンド `<= 240` 内積 Host セレクタ（`--host-selector 1`）と単一 CTA 16-warp GPU セレクタ（`--host-selector 0`、100% ビット一致）、52 層一括確保 Shadow KV（追加 VRAM `0.37–0.38 MiB`、全 5 種 KV `fp16`/`q8_0`/`q4_1`/`nvfp4`/`nvfp4_v2` 対応）、`pos0 + depth[row]` SWA/RoPE、`top_k`/`top_p`/`min_p` フィルタ＋祖先マスク対応反復ペナルティ併用 `T > 0` `Exp-Race` 検証、専用 Tree CUDA Graph、Suffix 協調に対応します。エンジンおよび `serve_512k` / `serve_1m` で既定 ON（`-DraftTree chain` / `--draft-tree chain` / `GLIMMER_DRAFT_TREE=chain` で従来直列へ切替可、非対応構成は自動フォールバック）。[ホスト検証](tests/pastree16_host_test.cpp)・[SM120 CUDA テスト](tests/pastree16.cu)・[実モデル ABBA ベンチ](tests/pastree16_model_ab.py) を同梱します。

13. **`0013-sm120a-nvfp4-global-auto.patch`** — 対応する Blackwell GPU（SM120）では、入力長にかかわらずテキストの Global Prefill にネイティブ NVFP4 を既定で使います。会話が 128K を超えても処理方式は変わりません。[通常起動の試験結果](tests/nvfp4_attention/AUTO_RESULTS.md)

#### ネイティブ NVFP4 Attention の動作条件とキャッシュ

CUDA 12.8 以降で `120a` のみを指定してビルドした Strata が対象です。既存の実行ファイルにはパッチ 0013 を適用した再ビルドが必要です。単一 GPU・単一スロット、全 Global KV が GPU 上の `nvfp4` / `nvfp4_v2`、チャンク 512 / 1,024 などの条件を満たすと有効になります。先頭 1,024 トークン、端数、SWA、画像入力、生成、投機検証には従来の経路を使います。KV の保存形式は変わりません。

起動ログの `[nvfp4-attn] auto ready=1` は利用可能な状態です。リクエストごとの `policy=native` と `calls` で適用状況を確認できます。短い入力やキャッシュ再利用で対象チャンクがなければ `calls=0` になります。量子化で回答が変わる場合があります。アップデート後、従来方式で作成した KV キャッシュは初回の入力時に再計算します。手動削除は不要です。両方式のファイルは同じ SSD 容量枠を共有します。ネイティブ版のセッションを復元するには対応エンジンで機能を有効にしてください。

#### SM120 最適化の制御とログ確認

`serve_512k`・`serve_1m` ともに既定で `GLIMMER_S1_LUT=1`・`GLIMMER_S2_PAIR=1`・`GLIMMER_S4_GLOBAL=1`・`GLIMMER_M1_POOL=1`・`GLIMMER_NVFP4_ATTN=1` を設定します。ネイティブ NVFP4 だけを止めるには `-NoNvfp4Attn` / `--no-nvfp4-attn` または `GLIMMER_NVFP4_ATTN=0` を指定します。エンジンを直接起動した場合も対応環境では既定で有効です。

```powershell
# 既定起動
.\serve_1m.ps1

# ネイティブ NVFP4 Attention だけを無効にする
.\serve_512k.ps1 -NoNvfp4Attn

# 一括無効化したい場合
.\serve_1m.ps1 -NoSm120Opt

# 特定の環境変数だけ上書きしたい場合（ランチャーは既存の環境変数を優先）
$env:GLIMMER_S2_PAIR = '0'
.\serve_512k.ps1
```

起動ログの `[m1] pooled target weights` が有効化の目印です。条件外または一括確保失敗時は `[m1] inactive` を記録して従来の確保に戻ります。S2 はキャッシュ再利用や進捗通知があると動作しないため、終了ログで `[s2] mode=1 pairs=` の実数を確認してください。[V9/V5 実モデル回帰テスト](tests/m1_weight_pool.py) は、教師強制出力と DFlash 生成を一括確保の有無で照合し、512K 設定での切り替えも確認します。

### `patches/llama.cpp/`
1. **`0001-swa-kv-cache-type.patch`** — `--cache-type-k-swa` / `--cache-type-v-swa` を追加し、Local SWA 層（例: `q8_0`）と Global Attention 層（例: `q4_0`）の KV 量子化型を独立設定可能にします。

---

## 手動ビルド・個別コマンド（詳細）

```powershell
# パッチのみ再適用
.\scripts\apply_patches.ps1 -Reset

# strata-glimmer のみビルド（配布用静的 CRT ビルドは -Portable を追加）
.\scripts\build_strata.ps1 -CudaArchs "120a"

# llama.cpp ツール群（server / quantize / imatrix / perplexity / bench）をビルド
.\scripts\build_llama.ps1 -CudaArchs "120"
```

### モデルの手動取得

```powershell
# 1. V9 本体 + 同梱 mmproj (Q8_0)
hf download PyRin/muse-glimmer-1.5-pyrin-custom-v9 `
  muse-glimmer-1.5-pyrin-custom-v9.gguf `
  mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf `
  --local-dir .\models

# 2. Meta 公式 DFlash-2 ドラフター (Apache-2.0)
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF `
  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf `
  --local-dir .\models
```

---

## ライセンス

MIT License — 詳細は [LICENSE](LICENSE) を参照してください。上流の [Niko1221/Strata](https://github.com/Niko1221/Strata) および [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) はいずれも MIT ライセンスです。
