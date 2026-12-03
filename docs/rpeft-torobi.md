# rpeft-torobi 設計: rpeft を Python なしで動かす

- Status: **設計(2026-11-29)。実装はまだ無い。** 部品は揃いつつあり、残りは rpeft-torobi 本体と、torobi / opokay の小さな追加
- 対象: [rpeft](https://github.com/koic/rpeft) 0.5.0(Ruby の LoRA fine-tuning。PyCall 経由で PyTorch / transformers / PEFT を呼ぶ)
- 前提: Ruby が言語を所有し、Rust は実行だけを所有する(plan.md の原則)。torobi は学習とマージ、opokay は生成とトークン化と GGUF

## 0. 要約

rpeft は Ruby の API と CLI の下に **backend の差し込み口**を持っている(`RPEFT.backend=`、5 つのメソッド。`lib/rpeft/backend.rb`)。
そこに torobi と opokay で作った backend を差せば、`RPEFT::LoRA.train`、`Adapter#merge`、`Model#generate` / `#chat` は **公開 API を変えずに**
Python なしで動く。作るのは新しい gem 1 つ(`rpeft-torobi`)で、torobi と opokay は rpeft も互いも知らないままにする。

```
rpeft (koic)             公開 API と CLI。backend の差し込み口
   ▲
rpeft-torobi (新規)      backend の実装。rpeft・torobi・opokay を知る唯一の gem
   │            │
   ▼            ▼
torobi          opokay
学習 / merge     トークン化 / テンプレート / 生成 / GGUF(worker と convert)
```

言えること(2026-11-29 に確かめた):

- **学習した adapter の受け渡しは PEFT の形式で閉じる。** torobi が書いた adapter は PEFT 0.21.2 が読み、logits が相対 1.4e-5 で合う(qlora.md §9)。
  逆に PEFT 形式の adapter は `Session#import_adapter!` で読める(Qwen2.5-0.5B の 96 行列の実物で、値がファイルと一致)。
- **GGUF の書き出しは llama.cpp の変換器と同じ**: `opokay convert` の出力は、同じチェックポイントに公式の `convert_hf_to_gguf.py` を流した出力と、
  f32 / f16 / bf16 / Q8_0 のどれでも **290 テンソルがバイト単位で一致**(HISTORY 8.85、opokay)。llama.cpp が読み、トークン列は HF と同じ。
- **トークン化とチャットテンプレートは opokay の worker で足りる**(`tokenize`、`render` の `generation_prompt: false`。opokay HISTORY 8.81)。

言えないこと(§9):

- 学習(§5)は実装した(rpeft-torobi 0.0.1)。**未確認**: HF Trainer との損失の曲線の比較(乱数が違うので同じ値にはならない)、1B を超えるモデル、`quantize:`。
- **base モデルを messages で学習するときの `trainable_token_indices`** は torobi に無い。第 1 段では断る(§5.5)。
- Hub からのダウンロード、`Adapter#generate`(merge せずに adapter を載せた生成)は、ここで決めた形で**作るもの**で、動くものはまだ無い。

## 1. 範囲

| | 第 1 段(この設計の対象) | その先 |
| --- | --- | --- |
| モデル | **Qwen2 / Qwen2.5 系**(`Qwen2ForCausalLM`)。rpeft の例の Qwen2.5-Coder-0.5B はこれ(**実行は未確認**) | Llama(opokay に BOS と rope scaling が要る)、Gemma 3 |
| 機材 | **Apple Silicon の Mac**。torobi は MLX、opokay は Metal(wgpu か直接)。**どちらも M2 で動作確認済み** | Linux(opokay は Vulkan で動く。torobi の CUDA は実機未確認) |
| 学習 | LoRA。base は f32 または bf16 | QLoRA(torobi は対応済み。rpeft に `quantize:` が無いので、口の設計が要る) |
| 形式 | rpeft の 3 つの JSONL(text / instruction / messages) | — |

Qwen2 系に限るのは、**torobi と opokay の両方が読めるアーキテクチャが今はそれだけ**だから(torobi: Llama 系と Gemma 3、opokay: Qwen3.5、Gemma 4、Qwen2)。

## 2. rpeft の backend 契約と、その実現

rpeft の公開 API は backend を 5 つのメソッドでしか呼ばない。どれも String キーの Hash を受けて返す(`lib/rpeft/backend.rb`)。

| backend のメソッド | rpeft が渡すもの | 返すもの(rpeft が読むキー) | 実現 | 状態 |
| --- | --- | --- | --- | --- |
| `train_lora(config) { \|progress\| }` | モデル、データの path と形式、LoRA の r / alpha / dropout / target_modules、epochs、batch_size、learning_rate、max_length、train_on_prompt、save_strategy、resume | `final_loss`、`eval_loss`、`train_runtime_seconds`、`history`、`skipped_examples`、`eval_skipped_examples`、`device`、`effective_config.lora.target_modules` | §5 | 部品あり、本体は**作る** |
| `merge_lora(config)` | adapter_path、output_dir、base_model、dataset_format | `model_path`、`base_model`、`dtype` | §6 | 部品あり(`import_adapter!`、`export_model!(merge:)`) |
| `generate(config)` | model、prompt か messages、max_new_tokens、temperature、top_p、seed、adapter_path | `completion` | §7(opokay の worker) | worker あり、adapter の載せ方は**作る** |
| `detect_device(config)` | device | `device`、`dtype` | Mac なら `mps`(rpeft の語彙) | 簡単 |
| `diagnostics` | — | `libraries`、`device`、`python` ほか | §8 | rpeft 側に提案が要る |

backend の外にある呼び出しが 1 つある。`Model#export_gguf` は **backend を通らず**、llama.cpp の Python のスクリプトを直接呼ぶ(`lib/rpeft/gguf.rb`)。§8 で扱う。

## 3. 部品の状況

| 部品 | 状況 |
| --- | --- |
| torobi: LoRA(r、alpha、target)、bf16 の base、QLoRA | あり(PR #3、main) |
| torobi: PEFT 形式の adapter の書き出し | あり(`export_adapter!`、PEFT で読める) |
| torobi: PEFT 形式の adapter の読み込み | **あり**(`import_adapter!`、`AdapterFile`。ブランチ `adapter-import`、PR 前) |
| torobi: adapter への dropout、累積の各 part で別のマスク | **あり**(ブランチ `lora-dropout`、PR 前。rpeft の `dropout` の既定は 0.05) |
| torobi: merge 済みモデルの書き出しに `generation_config.json` とチャットテンプレートを含める | **あり**(ブランチ `export-carry-generation`、PR 前) |
| torobi: optimizer(AdamW の beta、weight_decay、clip)、学習率の直線減衰 | あり(`Policies::Linear`、warmup 0 で HF Trainer の既定と同じ形) |
| opokay: Qwen2 / Qwen2.5 を読む(CPU、GPU) | あり(PR #4、#6。Metal で `qwen_vs_cpu` が通る) |
| opokay: worker の `tokenize`、`render(generation_prompt:)`、モデルを読む前に使える | あり(PR #4) |
| opokay: `convert`(HF のディレクトリ → GGUF) | **あり**(ブランチ `gguf-export`、PR 前) |
| opokay: adapter を載せたままの生成(`--lora`) | **無い**(§7) |
| rpeft-torobi 本体、Hub からの取得 | **無い** |

## 4. gem の構成

```
rpeft-torobi/
  exe/rpeft-torobi             rpeft の CLI を、backend を差し替えてから呼ぶ
  lib/rpeft/torobi.rb          require すると何もしない。`RPEFT::Torobi.use!` で backend を差す
  lib/rpeft/backend/torobi.rb  RPEFT::Backend::Torobi(§2 の 5 つ)
  lib/rpeft/torobi/
    model_source.rb            モデルの解決(ローカルのディレクトリ、HF のキャッシュ、Hub)
    dataset_encoder.rb         rpeft の _data.py と _chat.py の移植(§5.2)
    trainer.rb                 学習の周り(§5.3〜5.6)
    merger.rb, generator.rb    §6、§7
    gguf.rb                    §8
```

- **依存**: `rpeft`(>= 0.5)、`torobi`、`opokay`(Ruby の gem と本体のバイナリ)。実行時に Python は要らない。`required_ruby_version >= 3.3`(torobi に合わせる)。
- **名前**: backend のクラスは `RPEFT::Backend::Torobi`。`RPEFT` の中から本物の torobi を指すときは `::Torobi` と書く(名前の衝突を避ける)。
- **有効にする**: `require "rpeft/torobi"; RPEFT::Torobi.use!`、または `exe/rpeft-torobi`(`RPEFT::Torobi.use!` の後で `RPEFT::CLI.run(ARGV)`)。環境変数での自動切り替えはしない(Python の backend が黙って別物に変わるのを避ける)。
- **エラー**: rpeft の `TrainingError` / `MergeError` / `GenerationError` / `ModelLoadError` / `DatasetError` / `ConfigurationError` に直す。torobi の `ConfigError` などは `cause` に残す。

## 5. 学習(`train_lora`)

### 5.1 モデルの解決

`config["base_model"]` は、ローカルのディレクトリか Hub の id(`"Qwen/Qwen2.5-Coder-0.5B"`)。rpeft は「ローカルのディレクトリを先に探す」(README)。

1. ディレクトリならそれを使う。
2. Hugging Face のキャッシュ(`HF_HUB_CACHE`、`HF_HOME`、`~/.cache/huggingface/hub`)の `models--ORG--NAME/refs/main` → `snapshots/<sha>/` を探す。**Python が作ったキャッシュをそのまま使える**(手元の Qwen2.5-0.5B が既にある)。
3. 無ければ Hub から取る(`https://huggingface.co/api/models/ID`、`/resolve/<sha>/<file>`、`HF_TOKEN`)。必要なファイルだけ: `config.json`、`generation_config.json`、トークナイザ一式、チャットテンプレート、`*.safetensors` と index。同じ配置のキャッシュに書く。
   `tools/inventory.rb`(torobi)に Net::HTTP で Hub を読む前例がある。

**確かめていない**: 取得の実装、`*.bin` しか無いリポジトリ(断る)、ゲート付きモデル。

### 5.2 データ → トークン

rpeft の `_data.py` が決めていること(`python/rpeft_backend/_data.py`、`_chat.py`)を、**同じ手順のまま Ruby に移す**。必要なのは encode と chat template の描画だけで、どちらも opokay の worker が持つ。

- 例を**丸ごと**トークン化する。答えの境目は「先頭からその位置までの文字列を別にトークン化して、全体との共通部分の長さで決める」(SentencePiece 系で、断片ごとのトークン化がずれるため)。
- messages は、assistant の各ターンを「そのターンの直前までを generation prompt つきで描いたもの」と「そのターンまでを generation prompt なしで描いたもの」の差で見つける。**`render` に `generation_prompt: false` が要った理由はこれ**(opokay 8.81)。
- text は末尾に EOS を足す。messages は足さない(テンプレートが終わりの印を持つ)。`max_length` を超える答えは捨てて数える(`skipped_examples`)。
- ラベルは答えの位置だけ。`train_on_prompt: true` なら全部。

round trip の数: 1 例あたり、messages なら turn ごとに render 2 回と tokenize 数回。1,000 例で数千回だが、worker は同じプロセスに JSON を 1 行ずつ送るだけなので、数秒の桁(**未測定**)。tokenize は例をまとめて 1 回で送る。

**制約**: opokay の `render` は Qwen2 の ChatML を決め打ちで描く(HISTORY 8.80、8.82)。チェックポイントのテンプレートがそれと違うモデルは、**断る**(描いて間違うより良い)。

### 5.3 バッチと損失

- torobi のグラフは `seq` が固定。**`seq = min(max_length, 最長の例を 32 の倍数に切り上げたもの)` を 1 つ決めて、全部をそこまで詰める。** rpeft(HF Trainer)は 1 バッチごとの最長に詰めるので無駄は増えるが、第 1 段はこれで十分。バッチごとに長さを変えるには、同じパラメータを共有する複数のグラフが要る(torobi の機能追加)。
- グラフ: `Llama.causal_lm(config, seq:, adapter:, dtype:)`。目的関数は `sum(cross_entropy * kept) / sum(kept)`(`tools/peft_export.rb` と同じ)。`kept` はラベルが -100 でない位置。HF Trainer と同じく、**バッチの有効なトークン全体の平均**。
- **メモリが足りないバッチは分けて累積する。** rpeft の既定(batch 4、max_length 512)は 16 GB の Mac の 1 回には載らない見込み(Qwen2.5-0.5B の bf16 base、batch 4 × seq 128 の step の peak が 3.3 GiB。seq 512 は未測定)。`Session#accumulate` で part に分ける。損失の分母を**バッチ全体の有効トークン数**にして part ごとに計算すれば、torobi の `accumulate` が勾配を**合計**する(損失だけが平均で、報告するときは part 数を掛ける。`engine/src/state.rs` の `waiting`)ので、そのままバッチ全体の勾配になる。
- dropout は part ごとに別のマスク(`lora-dropout` で直した)。

### 5.4 optimizer、スケジュール、進捗

HF Trainer の既定に合わせる。rpeft が `TrainingArguments` に渡しているのは `optim="adamw_torch"`、`learning_rate`、`logging_steps=5`、`seed=42`、`eval_strategy="epoch"`(eval がある場合)、`save_strategy`(`epoch` か `no`)で、他は HF の既定。

| | HF Trainer | torobi |
| --- | --- | --- |
| optimizer | AdamW(beta 0.9 / 0.999、eps 1e-8、weight_decay 0) | `{ kind: :adamw, lr:, beta1:, beta2:, weight_decay: 0 }`(eps は**要確認**) |
| 学習率 | 直線に 0 まで減衰、warmup 0 | `Policies::Linear.new(peak: lr, total: steps, warmup: 0)` |
| 勾配のクリップ | `max_grad_norm = 1.0` | optimizer の `clip: 1.0` |
| 総 step | `ceil(n / batch) * epochs` | 同じ |
| 順番 | epoch ごとに `seed` で並べ替え | 同じ seed の乱数で並べ替える(**PyTorch の乱数とは一致しない**。同じ順番にはならない) |
| 進捗 | `logging_steps` ごとに `loss`(その間の平均)と `learning_rate`、epoch の終わりに `eval_loss` | 同じ形の Hash を block に渡す。`total_steps`、`step`、`epoch` も |

進捗の block が例外を出したら、その run を終えて adapter を保存しない(rpeft の約束)。torobi の `run` は step の間で割り込めるので、そのまま満たせる。`break` / `throw` は rpeft の `Backend::Python` が PyCall の事情で特別に扱っている部分で、Ruby だけなら要らない。

### 5.5 `trainable_token_indices`(base モデルを messages で学習するとき)

rpeft は、base モデルが chat template の終わりのトークン(`<|im_end|>`)を一度も出さないとき、**その埋め込みの行も学習する**(PEFT の `trainable_token_indices`)。そうしないと返答が終わらない(rpeft の README が詳しく書いている挙動)。

**torobi には、パラメータの一部の行だけを学習する手段が無い。** 第 1 段は:

- 該当するとき(`dataset_format == "messages"` かつ、チェックポイントの `generation_config.json` の EOS に `<|im_end|>` が無い)は、**`ConfigurationError` で断る**。理由と、「instruct モデルを使う」「instruction か text 形式にする」を言う。
- 該当しなければ(instruct モデル)そのまま動く。

その先: 埋め込みへの小さな差分(k 行 × hidden)を足す仕組みを `causal_lm` に入れる。tied の出力層にも同じ差分が掛かる必要があり、merge と PEFT 形式の書き出し(`trainable_token_indices`)も要る。torobi の仕事として別に計画する。

### 5.6 評価、checkpoint、再開、保存

- 評価: `Session#evaluate` をバッチごとに呼び、`eval_loss` を出す(バッチの平均を、バッチの大きさで重み付けして平均。HF に合わせた形は**要確認**)。
- checkpoint: `save_strategy: "epoch"` で `checkpoint!(output_dir/.trainer/checkpoint-N, at: { epoch:, batch: })`。`resume: true` は最後のものを `restore` する。rpeft が決めている置き場(`.trainer`)と、保存が終わったら消す約束はそのまま守る。
- 保存: `export_adapter!(output_dir, adapter:, base: base_model, task_type: "CAUSAL_LM")`。`rpeft_metadata.json` は rpeft 側が書く。
- `device`: `detect_device` は Mac で `mps`、それ以外は `cpu`。`:cuda` は断る(opokay も torobi も CUDA の実機は未確認)。`:cpu` は MLX の CPU(`mx.set_default_device`)にはまだ口が無い。**要確認**。
- dtype: rpeft の MPS と同じく f32 が既定。1B を超えるモデルは bf16 の base + f32 の adapter(torobi と mlx-lm が同じ選び方)。

## 6. merge(`merge_lora`)

`Adapter#merge` は、adapter のディレクトリ(rpeft が書いたものでも、素の PEFT のものでもよい)と base モデルから、merge 済みのモデルを 1 つのディレクトリに書く。

1. base のディレクトリを `pretrained:` に、adapter の行列を `fresh:` にして Session を開く(`train: []`、損失なし)。
2. `import_adapter!(adapter_path, adapter:)`(`AdapterFile` が設定から `LoRA` を作る)。
3. `export_model!(output_dir, from: base_dir, merge: adapter)`。トークナイザ、config、`generation_config.json`、チャットテンプレートは base から写す。

**素の PEFT の adapter は、`use_rslora`、`use_dora`、`modules_to_save`、層ごとの rank などで断る**(`AdapterFile`)。rpeft の README は「素の PEFT の adapter も読める」と言うので、**読める範囲は PEFT の LoRA の既定の形まで**と、rpeft-torobi の README に書く。

**今の制約**: engine は書き出すときに全パラメータを **f32 にして書く**(qlora.md §2.1)。bf16 の base でも merge 済みは f32 になり、大きさが 2 倍になる(0.5B で 2 GB)。GGUF にするなら f16 / Q8_0 に落ちるので影響は小さいが、`dtype` を返す約束(rpeft は `result["dtype"]` を受ける)と、ディスクの使い方には効く。**書き出す dtype を選べるようにするのは torobi の小さな仕事**。

## 7. 生成(`generate`、`Model#chat`、`Adapter#generate`)

opokay の `worker`(子プロセス、標準入出力の JSON の行)を使う。**Ruby の側に GIL / GVL の問題が無い**(rpeft の README が PyCall について書いている制約: 呼び出しの間 Ruby のスレッドが全部止まる、fork できない)。

- **モデルを開く**: `Opokay::Worker.open(model_dir, "--cpu"? , ...)` → `load(kv_tokens:, slots: 1)`。**同じモデルを続けて呼ぶ**のが普通なので、backend が worker を `model_dir` ごとに持ち回す(プロセスの終わりに閉じる)。
- **渡すもの**: `prompt`(生の文字列)か `messages`(worker の `generate`)。`max_new_tokens` → `max_new`、`temperature` / `top_p` / `seed` はそのまま。**rpeft の既定は greedy なので、`temperature` が無いときは `temp: 0.0` を明示して渡す**(worker は `temp` が無いと 0.7 で引く。`worker.rs`)。`temp: 0.0` で llama.cpp の greedy と同じ出力になることは確かめた(次の確認を参照)。
- **device**: `:mps` → opokay の既定(Mac では Metal)、`:cpu` → `--cpu`、`:cuda` は断る。
- **確認済み**: Qwen2.5-0.5B の生の prompt で、llama.cpp(同じ重みの GGUF)と opokay(HF の f32、CPU)の greedy が、5 つのプロンプトのうち 3 つで全文一致、2 つは途中から別の語(僅差の候補で数値が分かれる。f32 の GGUF でも同じ)。

**`Adapter#generate`(merge せずに adapter を載せて生成)**。opokay は LoRA を持たない。2 段で作る:

1. **第 1 段(backend だけで済む)**: adapter を一時ディレクトリに merge して worker で生成する。**同じ (base, adapter, 更新時刻) の merge 済みは、プロセスの間キャッシュする**。毎回の書き出しは避けられるが、最初の 1 回は 1〜2 GB を書く。
2. **第 2 段(opokay に足す)**: worker の `load` に adapter のディレクトリを渡し、**読み込むときに `W += (alpha / r) B A` をメモリ上で足す**(ディスクに書かない)。変更は、重みを読む所に差分を足す小さなもの。Q8_0 などの量子化 GGUF に足すときは要検討。

chat の止まり方: rpeft は base モデルで chat するとき、EOS に `<|im_end|>` を足す(`_chat.eos_token_ids_with_end_of_turn`)。opokay の Qwen2 の形式は `<|im_end|>` と `<|endoftext|>` の両方で止まる(`chat.rs` の `stop_tokens`)ので、同じ結果になるはず(止まり方の比較そのものは**未確認**)。

## 8. GGUF と診断(rpeft に頼むもの)

### 8.1 `export_gguf`

rpeft の `Model#export_gguf` は backend を通らず、llama.cpp の `convert_hf_to_gguf.py`(Python)と `gguf_new_metadata.py`(チャットテンプレートを外すとき)を呼ぶ。**`opokay convert` はこの両方を置き換える**(`--outtype f16|bf16|q8_0`、`--no-chat-template`)。`q6_k` / `q5_k_m` / `q4_k_m` は rpeft が今も `llama-quantize`(C++ のバイナリ)に頼っていて、Python は要らないのでそのまま使える。

- **今すぐ**: rpeft-torobi が `RPEFT::GGUF.export` を差し替える(rpeft の安全確認、つまり出力の検証、既存の出力を置き換えない、失敗してもファイルを残さない、は同じ形で持つ)。**明示した暫定の差し替え**で、README に書く。
- **本筋**: rpeft に「`export_gguf` も backend を通す」ことを頼む(§9)。そうすれば差し替えが要らなくなる。

### 8.2 `rpeft doctor` と `RPEFT.check`

`Diagnosis` が必須のライブラリを `torch transformers peft datasets accelerate` と決め打ちしていて(`lib/rpeft/diagnosis.rb`)、Python のない環境では**常に `degraded`** と出す。backend が「自分の必須」を申告できるようにする(§9)。それまでの暫定は、rpeft-torobi が `Diagnosis` を差し替える(これも README に書く)。

## 9. rpeft 本体への提案(作る前ではなく、動くものを添えて出す)

動くコードがあるほうが通りやすく、フォークで抱えたくもないので、**rpeft-torobi が第 1 段で動いた時点で**、次の 2 つを 1 つの issue(か小さな PR 2 つ)にして koic さんに出す(話自体は、別途進めている)。

1. **backend が必須ライブラリと診断を申告できるようにする**(`required_libraries` のような、省略可の口。省略時は今の 5 つ)。
2. **`export_gguf` を backend を通す**(`backend.export_gguf(config)`。既定の backend は今の `GGUF.export` を呼ぶだけ。既存の利用者の動作は変わらない)。
(**`pycall` を必須の依存から外す提案は、要らなくなった。** 2026-11-29 に確かめた: `pycall` の gem は install に Python を使わず(`extconf.rb` は `have_func` と `create_makefile` だけ。要るのは C コンパイラ)、
`require "rpeft"` は `pycall` を読まず、Python 以外の backend を差した run でも最後まで読まれない(`$LOADED_FEATURES` で確認)。`pycall` の gem への依存は rpeft-torobi の利用者にも残るが、**Python は要らない**。)

## 10. テスト

- **契約**: rpeft の `FakeBackend`(`test/support/fake_backend.rb`)が返す形を仕様として、`RPEFT::Backend::Torobi` が返す Hash のキーと型を検査する。rpeft 自身のテスト(`test/lora/test_train.rb` など)を、backend を差し替えて流せれば最も強い。
- **部品**: 小さな合成の Qwen2(1 層、hidden 32、語彙 20。opokay の `convert` のテストに同じものがある)と、小さな BPE のトークナイザで、データの切り方(答えの境目、messages、`train_on_prompt`、長すぎる例)、損失の分母、累積の part、checkpoint / 再開、merge、GGUF を Python なしで検査する。
- **実物**: Qwen2.5-0.5B で、rpeft の `examples/ruby_answers.jsonl` を数 step 学習 → loss が下がる → adapter を **PEFT で読む**(`tools/peft_check.py`) → merge → `opokay convert` → llama.cpp で読む → 生成が adapter 前と変わる。これを 1 本の通しの検査にする。Python で作った同じ run との比較は、**同じ乱数にならないので loss の曲線の形と最終値の近さ**を見る(厳密な一致は求めない)。
- **CI**: 実物の検査は Mac(macOS runner の GPU は仮想で opokay の GPU の検査が通らない: opokay の CI の記録)に頼れない。実物は手元で、CI は合成の部品まで。

## 11. 段階

各段の終わりに「何が言えるようになったか」を検査で固定する(qlora.md と同じ進め方)。

| 段 | 作るもの | 言えること |
| --- | --- | --- |
| 0 | **済み**: torobi(adapter の読み込み、dropout、書き出しの付属ファイル)と opokay(Qwen2 の Metal、worker の tokenize、`convert`)。どれも PR 前 | 部品が各々、実物で確かめてある |
| 1 | **済み(2026-11-29)**: rpeft-torobi の骨組み、モデルの解決(キャッシュと Hub)、`detect_device`、`diagnostics`、`generate`(worker)、`merge_lora` | **学習済みの adapter(PEFT 形式)を、Python なしで merge して、生成できる** |
| 2 | **済み(2026-11-29)**: `train_lora`: データの切り方、損失、optimizer、進捗、評価、checkpoint、保存 | **`RPEFT::LoRA.train` が Python なしで 1 本通る**(base + text / instruction。messages は instruct モデルまで) |
| 3 | **済み(2026-11-29)**: `export_gguf`(暫定の差し替え)、`Adapter#generate`(merge のキャッシュ) | rpeft の README の流れ(train → merge → generate → GGUF)が全部 Python なしで動く |
| 4 | rpeft への提案、`trainable_token_indices`(torobi)、`Adapter#generate` の第 2 段(opokay)、bf16 のまま書き出す(torobi) | 残りの差をなくす。Python の backend との差は表(§12)だけになる |

## 12. rpeft との差(README に書くもの)

| | rpeft(Python) | rpeft-torobi |
| --- | --- | --- |
| モデル | PyTorch が読めるもの全部 | Qwen2 / Qwen2.5 のみ(第 1 段) |
| 機材 | CUDA、MPS、CPU | Mac(Metal)。Linux は opokay のみ動く |
| messages の base モデル | 終わりのトークンの行も学習 | 断る(第 1 段) |
| 乱数 | PyTorch | MLX。**同じ seed でも同じ run にならない** |
| バッチの詰め方 | バッチごとの最長 | 全体で 1 つの長さ |
| dropout | あり | あり(PEFT の `lora_dropout` と同じ形、マスクは別) |
| 素の PEFT の adapter | 何でも | LoRA の既定の形のみ(rsLoRA、DoRA などは断る) |
| `Adapter#generate` | adapter を載せる | 第 1 段は merge してから(キャッシュ) |

## 13. 決まったこと / リスク

**決まったこと**(2026-11-29、2026-12-03 に更新)

1. gem は **`takahashim/rpeft-torobi`、MIT**(torobi と同じ)。
2. **依存はすべて RubyGems から取る**(2026-12-02)。opokay は platform gem で、arm64-darwin と x86_64-linux-gnu の gem が `opokay` のバイナリを持つ
   (`Opokay::Worker.bin` が見つける。別のバイナリは `OPOKAY_BIN` で指す)。torobi の arm64-darwin の gem はコンパイル済みの拡張を持つ。
   `bundle install` だけで動き、チェックアウトのビルドも PATH の設定も要らない。
3. **依存の下限は、Python の backend と同じに学習し生成する版にする**: rpeft 0.5、torobi 0.1.1、opokay 0.1.2。
   それぞれ、rpeft の Python の backend と比べて見つけた違いを直した版である(付録の 2026-12-02 の比較を参照)。
   - torobi 0.1.1: LoRA の A を PEFT と同じ 1 / sqrt(fan_in) の範囲で初期化する。0.1.0 は sqrt(6 / fan_in) で、範囲が 2.45 倍あった。
   - opokay 0.1.1: Qwen2 の文を `tokenizer.json` の正規表現で分ける(0.1.0 は Qwen3.5 の正規表現を使い、タイ語や記号つきのアラビア語のトークン列が HF と違った)。Qwen2 の GGUF も読む。
   - opokay 0.1.2: `prompt` の続きを、生成したまま返す(0.1.1 はチャットの返答と同じく前後の空白を削っていた)。
4. **Python の backend との互換の目標は、loss の推移と出力の傾向がそろうこと**。乱数(A の初期値、並べ替えの順、dropout のマスク)は
   PyTorch と MLX で一致しないので、同じ seed でも同じ値にはならない。厳密な一致は求めない。
5. **GGUF の書き出しの既定は Q8_0 のまま**(rpeft の既定を受け継ぐ)。merge 済みのモデルと同じ出力が要るときは `quantize: :bf16` か `:f16` にする。
6. rpeft 本体への提案(§9)は、**別途進める**。提案の中身は rpeft-torobi の `docs/rpeft-changes.md` にまとめた。
7. **`pycall` の gem への依存は可。ただし Python は要らないこと**(§9 の確認のとおり、今の rpeft で満たせる)。

**リスク**

- **`pycall` の gem の install**: Python は要らないが、**C コンパイラと Ruby のヘッダ**は要る(ネイティブ拡張の gem の常)。Mac では確かめた。**Linux は未確認**。
- **学習は Mac だけ**: torobi は MLX の上で動くので、学習と merge は Apple Silicon に限られる。opokay の Linux の gem があっても、Linux で動くのは生成と GGUF の書き出しまで。
- **Python の backend との比較は CI に無い**: torobi の初期化、opokay のトークナイザ、空白の削り方の違いは、どれも同じ run を Python の backend と並べて初めて分かった。
  rpeft-torobi の `rake parity` が、乱数をそろえた同じ run(PEFT が引いた初期の adapter、同じ順序、dropout なし)を両方で流し、
  データのトークン列、ステップごとの loss と学習率、学習後の adapter、torobi が引く A の幅を比べる。Qwen2.5-0.5B の 30 ステップで loss が小数第 4 位まで一致し、
  torobi 0.1.0 と opokay 0.1.0 ではそれぞれの違いで落ちる。ただし Python と実物のモデルが要るので手元でしか動かず、torobi か opokay を上げるたびに流す必要がある。
- **greedy の出力は僅差の位置で分かれる**: 学習した adapter が Python と少しでも違うと、確率がほぼ五分五分の位置で選ぶトークンが入れ替わる
  (2026-12-02 の比較では、`)\n` と `)` が 0.48 / 0.46 の位置で分かれ、Python は 2 行、rpeft-torobi は 1 行で止まった)。
  生成の計算も opokay は bf16、Python の MPS は f32 なので、base モデルでも途中から分かれることがある。どちらも不具合ではないが、利用者には違いとして見える。
- **Q8_0 の GGUF は merge 済みのモデルと出力が分かれうる**: 量子化の誤差で、僅差の位置の順位が入れ替わる。bf16 の GGUF なら merge 済みのモデルとトークン列も greedy の出力も一致した。
- **学習の速さとメモリは 0.5B でしか測っていない**: Qwen2.5-0.5B、rpeft の既定(batch 4 × 512)で 30 ステップが 17〜28 秒、デバイスのピークは 3.7 GiB。時間は同じ版でも実行ごとに 10 秒ほど変わる(2026-12-04、M2 で torobi 0.1.0 と 0.1.1 を 5 回ずつ交互に測り、版の差はばらつきに埋もれた)。
  1B を超えるモデルと、16 GB の Mac で既定の設定が載るかは**未測定**。
- **merge の時間がばらつく**: 同じ adapter の merge が 2.5 秒から 12 秒まで揺れた。約 1 GB を読んで約 1 GB を書くので、ディスクとページキャッシュの状態に左右されると見ているが、どの段で時間を使っているかは測っていない。
- **Qwen2.5-Coder-0.5B 自体は動かしていない**。同じ `Qwen2ForCausalLM` だが、語彙とテンプレートは確かめていない。
- **rpeft の更新**: rpeft は 0.5.0 で、backend の契約はまだ動く可能性がある。契約の検査(§10)で気づく。

## 付録: 今回確かめたこと(2026-11-29、Apple M2)

- opokay の Qwen2.5-0.5B: wgpu の Metal と直接の Metal の両方で `qwen_vs_cpu` が通る(Qwen3.5-0.8B の 13 本も)。subgroup 版 attention の、Apple 固有の不具合を直した(opokay HISTORY 8.84)。
- `opokay convert`: f16 で 4.7 秒、Q8_0 で 1.8 秒。公式の変換器の出力と **テンソル 290 個がバイト単位で一致**(f32 / f16 / bf16 / Q8_0)。llama.cpp(`918fe46`、Metal)で読め、トークン列は 8 つの文で HF と同じ。
- torobi: 実物の adapter(Qwen2.5-0.5B、rank 8、96 行列)を実物のグラフに `import_adapter!` で読み込み、値がファイルと一致。
- 手元の注意: 検証の GGUF は 1 つ 1〜2 GiB。並べるとディスクが埋まる(今回、公式の変換が失敗して気づいた)。
- **段階 1 と 2 を実物で確かめた**(rpeft-torobi、Qwen2.5-0.5B、`RPEFT::LoRA.train` を通して): rpeft の `examples/ruby_answers.jsonl` と rpeft の既定
  (rank 8、alpha 16、dropout 0.05、3 エポック、batch 4、max_length 512)で、**30 ステップを 24 秒、デバイスのピーク 3.7 GiB**。損失は 1.90 から 0.73、
  学習率は直線で 0 まで。続けて `Adapter#merge`(10 秒)、生成: base は Python の説明を返し、adapter と merge 済みはどちらも `[1, 2, 3, 4].min\n# => 1`
  (rpeft の README が示す挙動)。merge の重みは独立に計算した `W + (alpha / r) B A` と 5e-8 で一致。
- 学習の検査: バッチを part に分けた勾配がバッチ全体のものと一致(1e-4 以内)、中断から再開した run が連続した run と一致(1e-5 以内)、学習率が `peak * (total - step) / total`。
  再開は、チェックポイントが記録した optimizer(その時の学習率を含む)でセッションを開く必要がある(torobi の `restore` がそれ以外を断る)。
- 分かったこと: チェックポイントは**全パラメータ**を書く(base も)ので、0.5B の f32 で約 2 GB。1 つずつだけ残す。LoRA だけを書く軽い形は torobi の仕事。
- **段階 3 を実物で確かめた**: 学習して merge した Qwen2.5-0.5B を `Model#export_gguf(quantize: :q8_0)` で書き出す(4.4 秒、506 MiB)。公式の `gguf` のリーダーで 290 テンソル、語彙 151,936 個、
  `chat_template: false` でチャットテンプレートが無い。rpeft の CLI も通る(`rpeft-torobi doctor` は `Python: not used`、`lora train`、`lora merge`、`export gguf`)。
  差し替えたのは `GGUF.export` の 4 か所だけで、rpeft の検査(アダプタを断る、出力が既存なら断る)、staging、検証、hard link での公開はそのまま。
  K-quant(`q4_k_m` など)は bf16 を `opokay convert` で書いて `llama-quantize` に渡す形だが、**`llama-quantize` が手元に無く、実物では未確認**(引数の組み立てはテストで確認)。
- **Python の backend と比べた(2026-12-02)**: 同じ Mac で、rpeft 0.5.0 の Python の backend(torch 2.15、transformers 5.25、peft 0.22、MPS)と rpeft-torobi に、
  同じ手順(base の生成、`ruby_answers.jsonl` で学習、adapter の生成、merge、merge 済みの生成。プロンプト 3 つ、greedy)を流した。
  最初は loss の平均が 1.385(Python)と 1.107 で大きく違った。原因は torobi の LoRA の A の初期化の範囲で、PEFT の 2.45 倍あった。
  PEFT で A だけを 2.45 倍にすると 1.116 になり、rpeft-torobi の曲線とほぼ重なる。torobi 0.1.1 で直した後は 1.368 で、記録する学習率も Python と同じ値になった。
  残る違いは、僅差の位置での greedy の分かれ(§13)と、base の生成が途中から分かれる 1 つ(bf16 と f32)だけ。所要時間は全体で 117 秒と 34 秒、merge は 7 秒と 1〜12 秒。
