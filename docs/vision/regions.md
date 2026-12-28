# Glimmer で 4K 画面を領域ごとに読む

[パッチ 0014](../../patches/strata/0014-glimmer-auto-regions.patch) は Strata の `POST /v1/chat/completions` に `vision_regions` を追加する。設定のないリクエストは従来経路を使う。対象は native Glimmer の Python サーバー。既存の画像入力、テンプレート、キュー、生成、キャッシュを区画ごとに利用する。モデルや重みの変更はない。

[パッチ 0015 の比較](README.md) で、4K 画面 6 枚の全参照と空間集約を比較した。V5 が区画を選んで読み直す場合は別に測定した。

## 使い分け

|目的|リクエストに追加する設定|
|---|---|
|繰り返し配置された帳票を順にすべて読む|`"vision_regions": "auto"`|
|読みたい場所の画面座標がわかる|`"vision_regions": {"point":[1850,260]}`|
|特定の表がどこにあるか不明で、出力が8行とわかる|`"vision_regions": {"stop_after_match":true,"expected_lines":8}`|
|空白区切りで12個の値が欲しい|`"vision_regions": {"stop_after_match":true,"expected_fields":12}`|
|写真の説明や画面全体の関係を質問する|`vision_regions` を省略|

`stop_after_match` を使う場合は、**対象がなければ NONE とだけ答える**よう指示する。各区画に同じ質問を送り、完了した空でない回答のうち `NONE` 以外で指定の件数を満たす最初の回答を返す。行数は空行を除き、項目数は空白で区切る。件数は省略可。対象が見つからなければ `NONE`、予算切れは `finish_reason: "length"` で区別する。誤答でも指定件数を満たせば採用するため、厳密な値は原画像で確認する。

### 導入と動作確認

0013 まで適用済みであれば、次の手順で 0014 を追加できる。Python 部分だけの変更なので 0013 の実行ファイルを再利用できる。独自の変更がある場合はリセットを伴う再適用を避ける。

```powershell
$patch = (Resolve-Path .\patches\strata\0014-glimmer-auto-regions.patch).Path
git -C vendor/Strata apply --check $patch
if ($LASTEXITCODE -eq 0) { git -C vendor/Strata apply $patch }
```

サーバーの Python 環境には Pillow と NumPy が必要。実験と同じ短いコンテキストで起動する例を示す。必要に応じて `-ModelsDir` を追加する。

```powershell
.\serve_512k.ps1 -Ctx 16384 -NoDraft -NoElastic -NoSuffix -NoDiskCache -PrefillChunk 512 -VisionDevice gpu -VisionProfile default -ReasoningEffort low -Port 18567
```

たとえば、4K の SQLite リリース履歴を `sqlite.png` として配置し、別の PowerShell から表の先頭を読む。

```powershell
$png = [Convert]::ToBase64String([IO.File]::ReadAllBytes((Resolve-Path .\sqlite.png).Path))
$body = @{
    model = 'muse-glimmer-1.5-pyrin-custom-v5'
    stream = $false
    temperature = 0
    top_k = 1
    reasoning_effort = 'low'
    reasoning_budget_tokens = 32
    max_tokens = 6144
    vision_regions = @{stop_after_match = $true; expected_lines = 8}
    messages = @(@{role = 'user'; content = @(
        @{type = 'image_url'; image_url = @{url = "data:image/png;base64,$png"}}
        @{type = 'text'; text = 'If both the Date and Version column headers are not visible above the data, reply only NONE. Otherwise read the first 8 entries in the Version column. Output only version numbers, one per line.'}
    )})
} | ConvertTo-Json -Depth 8
$reply = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:18567/v1/chat/completions -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
$reply.choices[0].message.content
$reply.vision_regions.parts | Select-Object box,text,finish_reason
```

- 非ストリーミングのテキスト出力が対象。ツール、MCP、構造化出力との併用は対象外。最後のユーザー発言にインライン PNG / JPEG / WebP の静止画 1 枚を入れる。上限は 8 MiB、16 MP、各辺 8,192 px。画像 URL やファイルパスは受け付けない。
- `grid` は外周で最多の背景色と同じ余白から、繰り返し並ぶパネルを抽出する。`screen` は主に単色で構成される文字の多い画面に使う。明暗差の小さい行の近くで分割し、大きな列間の空きでも区切る。境界保護のため周囲に余白を付ける。文字が境界をまたぐ場合や余白が不均一な場合は欠落・重複が起こり得る。自動判定が適合しない画像、写真、小画像、指定点が区画外の画像は `whole` で元の画像を渡す。分類はヒューリスティックであり、常に写真を判別できる保証はない。
- `point` は向きを補正した画像の左上を原点とする画素座標。`stop_after_match` と排他。`parts[].box` は [左, 上, 右, 下] で右・下を含まない。`parts` には実行した区画のテキスト、終了理由、トークン使用量を返す。`matched` は一致した区画のゼロ始まりの添字。`planned` は途中で停止しなかった場合の区画数。
- 1 枚あたり最大 24 区画を直列に読む。`max_tokens` が正の場合は全体の生成予算になる。区画単位の上限 `max_tokens_per_region` は既定 256、範囲 1〜4096。入力トークンも区画ごとに発生する。`whole` は通常の生成予算を使う。

## 2026年12月28日の測定

Windows、RTX 5080 16 GB、CUDA 12.8、Strata 464a7bde8c67 へパッチ 0001〜0014 を適用。量子化 V5 と Q8_0 mmproj を同時にロード。16,384 トークン、NVFP4 KV、SWA Q8_0、prefill 512、GPU で画像重みを層ごとに転送。投機デコードなし。HTTP で画像を送信し温度 0、top-k 1、推論予算 32。各条件 1 回。時間には画像処理と生成を含む。画像キャッシュを再利用しているので、速度の優劣を判定する測定には使えない。512K / 1M の同時運用は未検証。

### 4K スクリーンショット

Chrome のビューポートを 3840×2160、倍率 1 にして公開ページ 6 枚を撮影。対象は [SQLite](https://www.sqlite.org/chronology.html)、[気象庁](https://www.data.jma.go.jp/stats/etrn/view/monthly_s3.php?prec_no=44&block_no=47662&year=&month=&day=&view=)、[Python](https://www.python.org/downloads/)、[Unicode](https://www.unicode.org/Public/18.0.0/charts/)、[国土地理院](https://www.gsi.go.jp/KOKUJYOHO/MENCHO-title.htm)、[日本語版 Wikipedia](https://ja.wikipedia.org/wiki/都道府県の人口一覧)。撮影時の HTML から正解を作成。領域検出は画像の画素だけで行い、正解は生成後の採点に使った。

|位置なし・同じ6問|項目完全一致|出力数|文字誤り率|全件一致の回答|平均秒/問|
|---|---:|---:|---:|---:|---:|
|画像全体の既定縮小|1/48|11|94.89%|0/6|1.53|
|全区画を連結|40/48|82|310.22%|3/6|23.41|
|最初の回答で停止|40/48|46|81.79%|4/6|8.03|
|質問の指定件数を確認して停止|**45/48**|48|**2.56%**|5/6|10.07|

- 全区画連結では該当しない領域でも回答し、SQLite は 8 件の後に 24 件を追加した。単純な早期停止は都道府県の人口表に到達する前の説明文を拾った。指定件数を確認すると、5 行を求めた質問で正しい表の 5 件を取得できた。
- 件数確認後も気象庁の 1890 年のデータで 10 月の値を飛ばし、11 月・12 月・年平均を並べてしまった。出力は 12 個で形式に合うため検出できない。
- 別の比較では同じ 6 枚に各 2 問を出し、出力位置に近い 1 点を人が指定した。全体入力は **1/93**、1 点指定は **91/93**（文字誤り率 1.24%、全件一致 11/12 問）。国土地理院の面積 3 件の数値は読めていたが、不要な `km²` が入り項目がずれた。位置なしの成績と合算しない。
- 項目は指定順に採点。名称は 1 行を 1 項目、数値は空白区切りで比較。位置なしは `NONE` だけの行を除く。文字誤り率は空白を除く文字列の編集距離合計を正解文字数で割る。挿入が多いと 100% を超える。既定の低得点には縮小で判読が難しいことに加え、無回答や出力形式の違いが影響した。これらの画面で方式を調整したため、未知の帳票に対する独立評価ではない。

### 写真と前回の検査表

- 月面、地球、機器、探査車、猫、リンゴの実写 6 枚。うち 2 枚は長辺 3840 px に縮小した。被写体、色、方向などの三択を各 3 問。自動判定はすべて `whole` を選び、通常入力と回答が全件一致。正解は両方 **17/18** で、機器の向きを誤った。写真での OCR や一般的な視覚認識能力はこの試験で判断できない。
- [前回の合成検査表](ocr.md) は API へ 1 回送信。自動で 15 区画を検出し、15 回の内部生成で **225/225**、79.50 秒。前回の別プロセスによる事前計算と条件が異なる。

## 再現

[入力の準備](README.md) を済ませ、ローカルのサーバーをポート 18567 で起動する。`--first` は最初の回答、`--counted` は出力件数も確認する。いずれも質問に `NONE` の指示が必要。出力は JSONL で、既存ファイルは上書きしない。

```powershell
$dir = '.\build\native'
python -B tests/vision/vision_regions_http.py --first --cases "$dir/counted.json" --out "$dir/repeat-first.jsonl"
python -B tests/vision/vision_regions_http.py --counted --cases "$dir/counted.json" --out "$dir/repeat-counted.jsonl"
```

Strata の自動分割、Muse 画像処理、モデル判定、出力解析の単体テストは 113 件合格。最終ビルドの HTTP API でも画面の 1 点指定、写真の全体入力、検査表の区画選択、不正な設定の HTTP 400 を確認した。リポジトリの全機能や他のハードウェアはテストしていない。
