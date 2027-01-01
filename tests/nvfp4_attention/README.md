# SM120a ネイティブ NVFP4 Global Attention の試験

パッチ 0013 の対応環境では、通常のランチャーとエンジン直接起動のどちらも、入力長にかかわらず方式 1 を既定で使う。CUDA 単体試験と比較用バイナリはパッチのカーネルを共有する。方式 2 と `--jobs` の `nvfp4_case` は比較用バイナリでのみ使用する。比較時には `GLIMMER_NVFP4_ATTN=0` を明示し、計測対象の経路だけを動かす。

[通常起動での検証](AUTO_RESULTS.md) ｜ [4K〜128Kの初期測定](RESULTS.md) ｜ [Carbonの評価と512K・1M・DFlash-2の追加測定](LONG_RESULTS.md)

## 通常の Windows サーバーでの再現

パッチ 0013 を含む Release 版、V9、DFlash-2、mmproj を用意する。通常のサーバーと設定ファイル・ログを共有するので、他のサーバーを起動していない状態で実行する。テスト専用のローカルポートと SSD ディレクトリを使い、終了時にモデルをアンロードして起動設定を戻す。ラベルには新しい名前を指定する。

```powershell
python tests/nvfp4_attention/auto_http.py --label defaults --runs off 512k 1m --chat
python tests/nvfp4_attention/auto_http.py --label fallback --runs 512k off
python tests/nvfp4_attention/auto_http.py --label budget --chat-only --chat-budget 4096
python tests/nvfp4_attention/auto_http.py --label full --full
```

1 行目は従来方式で 8K と 128K のキャッシュを作成後、既定の 512K と 1M で短文・長文・再読み込みを試す。512K では 131,071 トークンの入力に 1 トークン追加し、以前の境界で再計算が発生しないことを検査する。`--chat` は 512K のチャット API での比較も実行する。ツール呼び出しはリクエストの生成までで外部への送信は行わない。2 行目は逆順でキャッシュ分離を確認する。`--full` は各プリセットで生成用に 1 チャンク空けて試す。

結果は `build/nvfp4_attention/<ラベル>/` の JSONL とログに保存する。検索結果は `matches` に記録する。再現時の入力はチェックアウト中の README とソースに依存するため、比較時は入力ハッシュも照合する。フル長ではテスト用 SSD キャッシュに数 GiB 必要になる。

## 比較する3方式

| nvfp4_case | 方式 | QK | PV |
|---|---|---|---|
| 0 | S4 | FP16 | FP16 |
| 1 | FP4 | NVFP4 | NVFP4、対角の16件は FP16 |
| 2 | Q残差補正 | NVFP4で Q と量子化残差の2回 | NVFP4、対角の16件は FP16 |

事前に圧縮済みの K の値とスケールを再配置し、V は積の縮約軸であるトークン方向に16件単位で再量子化する。Q は入力からタイルごとに量子化する。補正版は元の Q と量子化後の Q の差をもう一度量子化し、2つの行列積を合算する。

3方式とも過去の全キーを参照する。試作は FP32 の行最大・分母・出力累積と exp2f を使う。Sol-Exp、スパース化、トークンの重要度選択は使わない。V の再量子化や指数重みの丸めでも誤差が出るため、Q の補正だけで完全一致にはならない。

**因果マスクの境界には例外を設ける。** V のスケールを16トークンで共有すると、未来のスコアをマスクしても、後続の V の大きさが現在の V の丸め方を変えてしまう。各クエリと同じ16トークンの組では FP4 の重みをゼロにし、マスク適用済みの指数重みと元のキャッシュから復元した V で FP16 の積を加える。完全に過去にある組は指数重みと V の両方に NVFP4 を使う。

- 対象は Windows、CUDA Toolkit 12.8、Visual Studio 2022、CMake、Python 3、NumPy。SM120a 専用。
- パッチ適用済みの vendor/Strata と V9 GGUF が必要。32 Q / 2 KV ヘッド、各128次元の因果 GQA に限定。
- エンジン側で試作が動くのは単独リクエストの Global 層、512 または 1,024 行の整列済みチャンク、総キー数が1,024を超えた場合。SWA、通常の1トークン生成、端数、投機候補の検証は既存実装。DFlash-2 併用試験では、Prefill の差が後続の生成に与える影響を調べる。
- 1層の一時領域は64トークン・1 KVヘッドごとに9,216バイトと、対角用に Q 1行あたり両ヘッド合計512バイト。既存の tile_deq_buf を使い、全体が入らないときは32,768トークンずつ処理する。永続KVのレイアウトは不変。

## Windows での再現

リポジトリ直下から実行する。ビルドは `build/nvfp4_attention` 配下に作成する。capture.py はパッチ適用済みソースをその配下に複製し、実験用の切り替えと記録処理を追加する。

```powershell
$test = 'tests/nvfp4_attention'
$out = 'build/nvfp4_attention'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$test/build.ps1"
python "$test/capture.py" --build
```

入力例の `build/s4/ids-*.json` はローカルの既存ベンチ用データ。別環境では同じトークナイザで作った整数ID配列の JSON ファイルを指定する。比較には同じ入力を使う。再実行は別ラベルを指定するか、前の測定フォルダーを退避する。

### 層単位の速度と誤差

```powershell
python "$test/capture.py" --ids build/s4/ids-16384-1.json --length 16384 --chunk 1024 --kv nvfp4
python "$test/measure.py" "$out/nvfp4-16384-1024"
python "$test/capture.py" --ids build/s4/ids-131072-0.json --length 131072 --chunk 512 --kv nvfp4_v2
python "$test/measure.py" "$out/nvfp4_v2-131072-512"
python "$test/measure.py" "$out/nvfp4_v2-131072-512" --segment 131072
```

measure.py は最初に、参照先が明確な入力で両形式の因果マスク、ヘッド対応、値の集約を検査する。さらに、128トークンの8か所で後続の V を64倍に変え、それ以前の全出力が変わらないことを確認する。続いて S4 で取得した末尾1チャンクの各層の Q・K・V を個別に再生する。比較対象は13層分の各方式の計測中央値の合計。前処理と全セグメントを含む。層間で試作の誤差は伝播しない。CUDA Event で各方式を3回ウォームアップ後、順序を巡回しながら各9回測定。相対 L2 は層の出力全要素を使って計算する。

### モデルを通した比較

```powershell
python "$test/model_ab.py" --ids build/s4/ids-131072-0.json build/s4/ids-131072-1.json build/s4/ids-131072-2.json --label causal32 --length 32768 --chunk 1024 --rounds 3 --tf 64
python "$test/model_ab.py" --ids build/s4/ids-131072-0.json --label causal128v2 --length 131072 --chunk 512 --rounds 1 --kv nvfp4_v2 --tf 64
python "$test/model_ab.py" --repo-text --label causalText --length 4096 --chunk 1024 --rounds 1 --kv nvfp4 --prompt 4096 --tf 128
```

同一プロセスで各方式を4K入力で慣らした後、同じプロンプトを3方式で読み、ラウンドごとに順序を変える。速度はエンジンの pp_tok_s。各ジョブでプロンプトを再利用しない。VRAM 余裕を保つため IQ 重みの追加リパックは全方式で無効。DFlash-2、Vision、SSD キャッシュなし。1トークン生成の速度は評価しない。

予測の比較は速度測定と別に、既存データでは各ファイルの先頭8,192トークンを読み、直後64トークンを順番に教師強制して行う。`--repo-text` では Strata のトークナイザで日英 README と glimmer_main.cpp を読み、各4,096トークンの直後128トークンを使う。全語彙の logits から、正解系列の PPL、S4 から各方式への平均 KL ダイバージェンス（自然対数）、S4 との top-1 一致率を求める。top-1 一致率は正答率を意味しない。短いサンプルでの参考値で、長文の情報検索精度や一般的な PPL は別途評価が必要。

結果は各ラベルの `summary.json` と `engine.log` に残る。記録した入力ID、KV、logits は入力の情報を含むため、ローカルのビルドディレクトリ内で扱う。

### 512K・1M の速度と検索、DFlash-2 の受理率

上の試験用エンジンと同じバイナリを使う。次の試験はリポジトリの README と Strata のソースから入力を作る。過去の `build/s4` のベンチデータは不要。測定ごとに未使用のラベルを指定する。フル長は各方式で数分〜十数分かかるため、同じ GPU では順番に実行する。

```powershell
$test = 'tests/nvfp4_attention'
python "$test/long_ab.py" --label full512 --ctx 524288 --kv nvfp4 --seeds 821 --modes 0 1 2
python "$test/long_ab.py" --label full1mElastic --ctx 1048576 --kv nvfp4_v2 --seeds 1811 --modes 2 1 0 --elastic 1
```

各入力で5地点に1件ずつの正解と4件ずつの紛らわしい番号を埋め込む。質問では5つの地点名をシャッフルし、回答中の名前と8桁の番号の組を採点する。入力の末尾には回答用に1チャンク分の空きを取る。前の入力の KV は再利用しない。

投機試験には `models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` も必要。`--chat` は既存の `build/strata_tokenizer/chat_template.jinja` を使用する。未作成なら次のコマンドで生成する。

```powershell
if (-not (Test-Path build/strata_tokenizer/chat_template.jinja)) {
    New-Item -ItemType Directory -Force -Path build/strata_tokenizer | Out-Null
    & build/nvfp4_attention/bin/Release/strata-glimmer.exe --export-tokenizer models/muse-glimmer-1.5-pyrin-custom-v9.gguf build/strata_tokenizer
}
python "$test/long_ab.py" --label chat16 --ctx 65536 --tokens 16384 --kv nvfp4 --tasks --draft --gen 512 --chat --modes 0 1 2
python "$test/long_ab.py" --label chat32v2 --ctx 65536 --tokens 32768 --kv nvfp4_v2 --tasks --draft --gen 512 --chat --modes 2 1 0
python "$test/long_ab.py" --label recall128 --ctx 139264 --kv nvfp4_v2 --tokens 131072 --seeds 103 290 932 --gen 128 --draft --elastic 1
```

上記は Suffix をオフにする。別条件として実施した簡易プロンプトでの予備測定は `--label dflash16 --ctx 65536 --tokens 16384 --kv nvfp4 --tasks --draft --gen 512 --suffix 1` で再現できる。条件ごとに `build/nvfp4_attention/<ラベル>/` 内の `metadata.json`、`engine.log`、`results.json` を確認する。入力を含む `jobs.jsonl` と生成トークン列はローカルで扱う。
