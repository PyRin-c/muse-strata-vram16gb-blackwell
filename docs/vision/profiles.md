# Glimmer V5 の視覚処理を 4K で試す

[パッチ 0012](../../patches/strata/0012-glimmer-spatial-vision.patch) は視覚エンコーダの実験用です。[富士通の Spatial PHOTON 解説](https://blog.fltech.dev/entry//2026/12/28/fujitsu-kozuchi-photon-coding-vlm-photonization-ja) にある、参照する位置と関連性で細かさを変える考え方を参考にしました。領域の選択、重み付け、対象層は独自の設計です。富士通の変換器は使っていません。

追加の文書向け設定 `4k-ocr` と `4k-detail` は [パッチ 0013 の OCR 評価](ocr.md) にまとめています。

[パッチ 0015 の比較](README.md) で、4K 画面 6 枚の全参照と空間集約を比較した。V5 が区画を選んで読み直す場合は別に測定した。

## 設定を選ぶ

| `-VisionProfile` | 高解像度の画像に対する動作 |
|---|---|
| `default`（既定） | 従来の縮小と全参照。4K 検査表なら 1176×672、1,008 トークン |
| `4k` | 28 画素単位に丸め、全 50 層で全パッチを参照。高解像度での比較基準 |
| `4k-select12` | 検査表で誤差が小さかった 12 層で集約。残り 38 層は全参照 |
| `4k-spatial` | 全 50 層で集約。速度を重視した実験向け |
| `4k-ocr` | 単色の広い余白を短縮し、文字の大きさを保つ。文字認識は V5 が行う |
| `4k-detail` | 空間集約の際に高コントラストの領域を最大 64 区画追加で保護する |

高解像度の設定では、長辺 3,836 画素、最大 10,686 画像トークンの両方に収めます。縦長にも適用します。丸めた結果が 1,024 トークン以下なら従来の画像処理を使います。解像度を上げると元モデルの標準面積を超えます。集約するのは Attention 内の K/V で、言語モデルに渡す画像トークン数は減りません。

`-VisionDevice cpu` が既定です。`-VisionDevice gpu` は GPU 用に Q8_0 の重みを BF16 に展開します。標準では層ごとに転送し、`GLIMMER_VISION_GPU_RESIDENT=1` を指定した場合は重みだけで約 3,661 MiB を GPU に常駐させます。どちらにも中間バッファが必要です。16 GB GPU で 512K / 1M の言語モデルと同時に使えるかは未確認です。特に 1M では、まず CPU 設定を推奨します。

## 起動例

パッチ 0012 を含むビルドと V5 モデルを用意します。新規のクリーンなチェックアウトでのみ `.\scripts\apply_patches.ps1 -Target strata` を実行してください。既に 0011 まで適用済みの作業ツリーでは、追加パッチを確認してから適用できます。

```powershell
$patch = (Resolve-Path .\patches\strata\0012-glimmer-spatial-vision.patch).Path
git -C vendor/Strata apply --check $patch
if ($LASTEXITCODE -eq 0) { git -C vendor/Strata apply $patch }
```

パッチが適用された状態でビルドします。既存のローカル改造を残すため、ここではサブモジュールを初期化し直す `-ApplyPatches` とランチャーの `-Build` を付けません。

```powershell
.\scripts\build_strata.ps1 -BuildTests
.\serve_512k.ps1 -VisionProfile 4k-select12 -VisionDevice cpu -DryRun
```

設定を確認したら `-DryRun` を外して起動します。`serve_1m.ps1` でも同じオプションを使えます。Linux のランチャーは `--vision-profile` と `--vision-device` に対応します。元に戻すには `-VisionProfile default -VisionDevice cpu` を指定して再起動します。

エンジンを直接起動する場合は `GLIMMER_VISION_PROFILE` を設定します。GPU では `--vision-mode gpu` と `GLIMMER_VISION_GPU_FAST=1` を併用してください。プロファイルと数値計算経路を画像キャッシュと画像プレフィックスの識別子に含めています。

## 言語モデルを読み込まずにテストする

Windows、VS 2022、CUDA 12.8、RTX 5080、V5 の Q8_0 mmproj を使用しました。比較用の Python スクリプトは NumPy を使います。前節の `-BuildTests` で構成した環境から実行します。

```powershell
cmake --build build/strata --config Release --target glimmer_vision_probe glimmer_protocol_tests --parallel
ctest --test-dir build/strata -C Release -R 'glimmer_vision_profiles|glimmer_protocol_tests' --output-on-failure
.\tests\vision\vision_fixtures.ps1
$probe = ".\build\strata\Release\glimmer_vision_probe.exe"
$mm = ".\models\mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
$small = ".\vendor\Strata\app\desktop\src-tauri\icons\ios\AppIcon-20x20@1x.png"
$table = ".\build\vision-fixtures\table.png"
$prev = $env:GLIMMER_VISION_PROFILE
try {
    foreach ($profile in "4k","4k-select12","4k-spatial") {
        $env:GLIMMER_VISION_PROFILE = $profile
        & $probe $mm resident $small - $table ".\build\$profile.f32"
        if ($LASTEXITCODE -ne 0) { throw "Vision probe failed ($profile)" }
    }
    python tests/vision/compare_vision.py build/4k.f32 build/4k-select12.f32 build/4k-spatial.f32
} finally {
    $env:GLIMMER_VISION_PROFILE = $prev
}
```

合成画像は一度だけ作成します。小さい画像で GPU を準備してから同じプロセスで検査表を測ります。出力パス `-` は書き込みを省きます。`resident` を `stream` または `cpu` に変えて比較できます。検査表の特徴ファイルは 1 個約 281 MB です。比較スクリプトには必ず同じ画像・同じ位置配置のファイルを渡してください。`--require-equal` は全要素が一致しない場合にエラーを返します。

## パッチ組み込み後の測定結果

2026年12月28日、Strata 464a7bde8c67、パッチ 0001〜0012、Windows、CUDA 12.8、SM120a。CPU は Core Ultra 9 285K、24 スレッド、AVX2。時間はファイルの読み込みから 6,656 次元の画像特徴を出力するまでで、出力ファイルの書き込みを除きます。各条件 1 回で、一部は CPU・GPU の計測やビルドが並行しました。

|画像・機器|プロファイル|秒|同じ画像の GPU 全参照との速度比|平均類似度|下位 1% 点|
|---|---|---:|---:|---:|---:|
|検査表・GPU 常駐|4k|42.28|1.00|1.000|1.000|
|検査表・GPU 常駐|4k-select12|34.59|1.22|0.897|0.427|
|検査表・GPU 常駐|4k-spatial|9.92|4.26|0.760|0.265|
|グラフ・GPU 常駐|4k|51.87|1.00|1.000|1.000|
|グラフ・GPU 常駐|4k-spatial|9.31|5.57|0.797|0.330|
|検査表・GPU 層ごとに転送|4k-spatial|10.42|—|0.760|0.265|
|検査表・CPU|4k-spatial|231.81|—|—|—|

- 検査表は 3840×2160 → 3836×2156 で 10,549 トークン、グラフは 3840×2176 → 3836×2184 で 10,686 トークン。GPU 常駐の時間は初回アップロード後の値です。GPU 転送方式の違いによる検査表の全層集約結果は全要素で一致しました。20×20 の入力も GPU の既定と全層集約設定、CPU の既定と 12 層集約設定で、それぞれ全要素が一致しました。
- 類似度は同じ位置の出力ベクトルのコサイン類似度です。OCR や回答の正答率は未測定です。検査表を 12 層の選択に使い、グラフは選択に使っていません。現行縮小に対する倍率や言語モデル込みの推論速度はこの表からは求められません。
- 集約層では 2D RoPE の後、ヘッド別・クエリ 16×16 パッチごとに 8×8 パッチの領域を選びます。近傍を優先して計 32 領域を詳細参照し、ほかは 4×4 の K/V 平均と有効パッチ数の対数で近似します。画像外や詳細参照済みの部分を二重に数えないようにしています。
