# Torobi(とろ火)実装計画 v3.2

- Status: Proposal(v3.1 への外部レビューを受けて改訂。M2 着手の前提)
- Date: 2026-09-03
- Primary target: Apple Silicon macOS
- 名称: gem / リポジトリ = `torobi`、エンジン crate = `torobi-engine`、namespace = `Torobi::`
- v3.2 の変更(2026-09-03、外部レビュー反映): 実行契約を新設(§5A: batch 経路、
  状態遷移、model/objective 接続、エラー分類)、native 境界の見積もりを訂正(§4.1、
  実測で反証された)、replay を 2 モードに分離(§8.6)、マイルストーンを G0/M1〜M4 に
  再分割(§9.1)、v1 文書への規範参照を本文に取り込み(§11、§12)、配布 feasibility を
  M1 に前倒し、計測主張を仕様化
- 再検討反映(2026-09-03): burn-rb は参考に格下げ、プロセス同居禁止の撤回を明文化、
  ModernBERT を「最初のとっかかり」に一般化、製品面を 3 層構造に再編、配布方針を未確定に変更
- v3 からの主な変更: エンジンを in-process(狭い腰の native 拡張)に転換、
  GraphConfig を model / objective の 2 部構成に、介入モデルを「窓の契約」として定式化、
  歴史的主張を弱め設計根拠を限定スコープに置き直し

## 0. 性格(なぜ「とろ火」か)

- 手元の Mac で、時間をかけて、宣言的に、安全に煮る。速さを競わない。
- 作者が頑張りたいのは Graph DSL / IR の設計と数値の検証であり、広い FFI 面の保守や
  学習ループの所有ではない。GVL / GC への対処は「面を狭めて一度だけ払う」(§4)。
- **Ruby が言語を所有し、Rust は実行だけを所有する。逆流したらそれは設計の後退である。**

### 0.1 設計根拠(意図的に弱い主張にする)

Torobi が対象とする既知アーキテクチャの FT / 蒸留 / LoRA では、モデル本体のトポロジーを静的 IR として扱うコストが十分小さくなった。

- define-by-run が主流になったのは、動的アーキテクチャ(RNN / tree)への必要だけでなく、
  「Python で普通に書け、デバッガで追え、途中の tensor を見られ、即試せる」体験による。
  この便利さは Transformer が静的になっても消えていない。Torobi はこのうち
  「途中の tensor を見る」を観測タップ(§8)で、「即試す」を Python ランナー(§10)と
  窓(§8)で回収し、残りは対象領域の限定によって影響を小さくする。
- コンパイラ / 静的実行系の隆盛は「Transformer が静的だから」ではなく、計算量の巨大化で
  fusion・memory traffic・kernel specialization の経済価値が跳ね上がったことによる。
  torch.compile は eager から静的領域を安全に回収する技術(graph break、dynamic shapes 込み)
  であり、「静的への回帰」ではない。
- Torobi は define-and-run 側に立つが、これは PyTorch と競う選択ではなく、
  ONNX / MIL と同じ層(交換・実行 IR)をフロントエンドごと所有する選択である。
- **数値の主張は計測仕様とセットでしか書かない。** 「境界コスト 0.1% 未満」「cosine ≈ 1.0」
  「一晩以内」の類は、hardware / shape / dtype / dataset / 許容値を明示した出口条件
  (§9)に置き換える。裸の比率や倍率を設計根拠にしない。
- アーキテクチャ差分が config に縮退した、とも主張しない。Torobi の扱う範囲では
  そう見なせるモデルが十分多い、に留める。IR の語彙は
  「config パラメータ + 少数の block variant + named semantic ops」で構成する(§6)。

## 1. Summary

burn-rb の Graph DSL を参考にしつつ(書き味の互換は目的にしない)、実行系に MLX を使う
Ruby の学習基盤。Ruby はモデルと目的関数を宣言的に記述し(構築時に一度だけ実行)、
学習の実行は in-process の Rust エンジンが担う。Ruby と計算の境界は「狭い腰」の
セッション API から始める(§4。狭さは姿勢であって教義ではない)。

```text
torobi gem
  ├ Ruby 層(このプロジェクトの本体)
  │   ├ Graph DSL → GraphConfig(model graph + objective graph、JSON、digest)
  │   ├ Experiment クラス、セッションプログラム、フック、実験台帳、weights surgery
  │   └ journal / replay
  └ native 拡張(狭い腰: セッション API 十数関数、magnus)
        │  callback なし・closure なし・テンソル非越境(コピーのみ)
        ▼
   torobi-engine(Rust crate)
        ├ GraphConfig を serde で解釈、step 実行・optimizer・checkpoint を所有
        └ 自前の mlx-c バインディング(engine/src/mlxc)→ mlx-c → MLX / Metal・CUDA
```

設計の中心:

1. 数値計算と autodiff は MLX に任せ、Ruby でも Rust でも再実装しない。
2. Ruby の自由度は「構築時」と「窓」(§8)に限定し、step の内部を純粋関数に保つ。
3. **決定は自由。ただし決定は宣言された経路を通る**(§8.1)。
4. native 境界の危険は面の広さに比例する。腰を狭く保つことが GVL / GC 対策の本体(§4)。

## 2. v1 / v3 からの主要変更

| 項目 | v1(mlx-graph-rb) | v3 | v3.1(本書) |
|---|---|---|---|
| native 層 | 広い C 拡張(op / Array / closure) | 別プロセス + JSONL | **in-process の狭い腰**(セッション API のみ) |
| GVL / GC | 設計の中心 | 消滅 | **有界**: 呼び出し点数箇所、callback ゼロ、テンソル非越境 |
| リモート実行 | なし | 可能(IPC) | **不要と判断し削除** |
| GraphConfig | model のみ | model のみ | **model + objective の 2 部**(§6) |
| lowering | 全て primitive へ | fast op は例外 | **semantic op 保持 + backend decomposition fallback**(§6.1) |
| 介入 | hook 限定 | stop/resume 合成 | **窓の契約**: 粒度自由・能力列挙・フックは糖衣(§8) |
| 事前学習済み重み | 対象外 | 一級市民 | 同左 |
| oracle | Python MLX | + kohagi | 同左 + **評価 3 軸**(§9.2) |

v1(mlx-graph-rb 案)の GraphConfig 設計と op registry manifest の考え方は §6 に、
乱数・checkpoint・correctness の規範は §11・§12 に**本文として取り込んだ**。v1 文書は
`notes/`(git 管理外)にしか無く、規範をそこへ参照で預けることはしない。

## 3. Goals / Non-goals

### Goals

- 事前学習済み checkpoint(HF safetensors)を初期値として FT / 蒸留 / LoRA ができる。
- 既知アーキテクチャを Graph DSL で記述できる。最初のとっかかりは ModernBERT
  (local/global 交互注意、二重 rope theta、GeGLU)で、以後 decoder 系(Llama 型)等を
  順次追加する。語彙はアーキテクチャ非依存に設計し、特定モデルへの特化を避ける。
- 実務家の面(実験定義・データ・台帳・評価・介入)が 100% Ruby である。
- 学習の観測と介入が「窓の契約」(§8)の範囲で足りる。
- Apple Silicon と Linux + NVIDIA の両方で、同じ Graph DSL で FT / 蒸留ができる。

### Non-goals

- step 内部での Ruby コード実行(数式・微分経路への介入)。行き先は §8.4 / §10
- in-process の広い eager Array API、custom VJP、Metal カーネル注入
- リモートエンジン、分散
- スループット競争。速さを競わない(§0)
- 以下は引き続き対象外: Python MLX API 互換、Python dunder の再現、学習中の任意 Ruby
  forward、DLPack、custom Metal kernel、任意 Ruby オブジェクトを含む parameter tree、
  MLX の全 dtype / 全 op / 全 optimizer の公開、`Marshal` による保存、初期段階での
  training step 全体の compile

## 4. native 境界: 狭い腰のセッション API

エンジンは magnus で束ねた in-process ライブラリとし、Ruby から見える native 面を
**十数個の関数**に限定する。

- セッション生命(open / close)、`run_steps(n)`、ノブ調整、metrics 取得、
  checkpoint / rollback、fetch / put(名前指定・コピー)、タップ設定、eval 実行
- **Ruby の Proc / closure を native に渡さない**。テンソルはハンドルでなくコピーで越境する
  (大半はスカラー / JSON。fetch は明示操作)
- GVL は長い計算を包む数箇所のラッパでのみ解放する。スパン(§8.2)は
  「step 粒度の native 呼び出しを Ruby 側でループする」形で実装し、GVL 非保持時間を
  1 step 分に有界化する(フックの自動分割と同一機構。呼び出し境界のコストは
  step 実行時間の 0.1% 未満)
- native 側に Ruby が保持する長寿命オブジェクトはセッション 1 個。GC 連携は
  TypedData の free のみで、mark / compact を要する型を作らない

### 4.1 境界は狭いが、閉じてはいない(v3.1 の見積もりの訂正)

v3.1 は「native 境界は一度書いて閉じる有界な問題」と書いた。**これは楽観であり、
実測で反証された**。現 HEAD で確認した事実:

| 失敗 | 実際の挙動 |
| --- | --- |
| MLX が C エラーハンドラ経由で報告する失敗(shape 不一致など) | Ruby の例外になる。`rescue` できる |
| デバイス / ライブラリ初期化の失敗(metallib 不在) | **プロセスが exit 255 で死ぬ**。C++ 例外は Rust が捕捉できず、Ruby に届かない |
| Rust の panic | GVL トランポリンが `catch_unwind` し、GVL 復帰後に resume。C を貫通しない |

したがって境界の性質は「狭い」であって「安全」ではない。方針:

- 予見できる致命は **MLX に触れる前に Ruby 側で拒否する**(`Torobi::Preflight`)。
- 予見できないものは残る。**subprocess で異常系を回すテスト**を常設し、abort する事実
  そのものをテストで固定する(挙動が黙って変わらないように)。
- ASan / UBSan は Rust・拡張の通常テストとして CI に置く。

境界の出口条件は §9.1 の M1 に列挙する。

なお、プロセス分離は要件ではない(v3 の「同居させない」原則は撤回済み)。腰の狭さも
教義ではなく費用対効果の姿勢であり、価値が実証されれば面を広げる選択(例: 読み取り専用の
限定的な eager API)を妨げない。ただし広げる際は §12「狭い腰の劣化」の審査
(テンソル越境と callback の禁止を破らないか、関数数の増分に見合う価値か)を通す。

## 5. 依存(v3.2 で pinned git、2026-09-23 に mlx-c の直接バインドへ)

- torobi-engine は **mlx-c を自前でバインドする**(`engine/src/mlxc/`、§15.75)。
  bindgen が prebuilt MLX の prefix にあるヘッダを読み、同じ prefix の静的ライブラリを
  リンクする。Rust の依存として mlx-rs / mlx-sys は持たない。mlx-rs は、どの mlx-c 関数を
  呼ぶかの参照実装として読むだけである。
  それ以前の経緯(選択的 vendoring → OminiX の mlx-rs を rev 固定 → crates.io の mlx-rs に
  パッチ)は §15.39、§15.73 と `docs/vendoring.md` に残す。
- nn / optimizer はエンジン内で所有(mlx-rs は参考)。AdamW は oracle の数 step と照合する。
- 依存台帳(rev、MLX / mlx-c の出所、metallib の配置制約)を維持し、
  `Torobi::Native.build_info` が報告する。更新は一版ずつの明示作業。

## 5A. 実行契約(G0。M2 着手の前提)

v3.1 は責務分離を書いたが、**実行の契約を書いていなかった**。以下を IR とセッション API の
仕様として先に確定する。ここが決まるまで M2 には入らない。

### 5A.1 状態遷移としての step

```text
(state', outputs) = step(state, batch, knobs)

state = parameters + optimizer slots + RNG state + counters(step / epoch)
        + sampler position
batch = 名前つきテンソルの束(§5A.2 の経路で供給される)
knobs = lr、損失重み、freeze 集合、…(§8.3 の A)
```

不変条件(§8.1)はこの形で読む: step は state と batch と knobs の関数であり、
Ruby は state を直接書き換えない(ノブと §8.3 B の put を通す)。

**freeze / unfreeze はスカラーノブではない。** 変更すると (1) autodiff の対象集合が変わり、
(2) optimizer slot の保持 / 初期化 / 破棄が要り、(3) compile cache key が変わる。よって
freeze はスパン境界でのみ有効になる**構造変更**として扱い、journal には「どの集合が
いつ変わったか」を記録する。tap 集合の変更、入力 shape / dtype の変更も同じ理由で
再コンパイル要因であり、同じ扱いにする。

### 5A.2 batch の供給経路

Ruby がデータを所有し、かつ計算中に Ruby コードを呼ばない、を両立させる経路を選ぶ。
候補と評価:

| 案 | 形 | 評価 |
| --- | --- | --- |
| (a) per-step 供給 | `run_step(batch)` を Ruby が毎 step 呼ぶ | span = 1 に固定される。境界コストは実測次第(§9.1 M1 の出口条件) |
| (b) 事前投入キュー | Ruby が N batch を native キューへコピー → `run_steps(n)` が消費 | 長いスパンが可能。backpressure と prefetch の設計が要る |
| (c) native BatchSource | データ供給を engine に持たせる(ファイル読み) | Ruby がデータを所有する目標に反する。採らない |

**encoding は typed である。** batch は `{name => [dtype, shape, packed]}` で渡り、
payload は native-endian の 4 byte 値。dtype が渡るのは、graph が i32 入力を宣言できる
(embedding が読むもの)以上、f32 を仮定した境界ではそれを運べないため。

**方針: (a) を基本、(b) を最適化として後から足す。** (a) は契約が単純で、Ruby のデータ層
(ActiveRecord / pgvector / JSONL)がそのまま活き、可変長 batch も自然に扱える。(b) は
実測で (a) の境界コストが問題になったときにだけ導入する。どちらでも
**batch はコピーで渡る**(ハンドルなし)ことは変えない。

決めるべき細部(G0 の成果物):
- 可変長 batch の表現(shape はリクエストごとに変わる。§6.2 の static topology ≠ static shape)
- コピーのコストと、それが step 時間に占める割合(計測して記録する)
- キャンセル(§8 の窓が開く前に止めたい場合の意味論)

### 5A.2.1 計測(2026-09-03、M2 Mac、`bench/boundary.rb`、dim=128、50 steps)

| rows | marshal | step | span | 差 |
| --- | --- | --- | --- | --- |
| 1 | 0.010 ms | 0.400 ms | 0.445 ms | 誤差 |
| 8 | 0.069 ms | 0.536 ms | 0.539 ms | 誤差 |
| 64 | 0.534 ms | 1.179 ms | 1.213 ms | 誤差 |
| 512 | 4.280 ms | 6.629 ms | 6.876 ms | 誤差 |

読み取れること、そして**この計測が上の分析を一部覆した**:

1. **per-step 呼び出しと span はコストが変わらない**。呼び出し境界そのものは計測の
   ノイズに埋もれる。よって (a) を基本とする判断は裏付けられ、**(b) 投入キューは
   「呼び出しコストを減らす」という理由では正当化されない**。
2. **境界の実体は JSON 直列化である**。512 行では step 6.63 ms のうち marshal が
   4.28 ms(65%)。batch が大きいほど支配的になる。
3. したがって最適化するなら投入キューではなく **encoding**(packed binary)である。
   G0 の作業項目をそちらへ移した。

**packed encoding 後**(同条件。shape は JSON のまま、payload は native-endian f32):

| rows | json(旧) | pack(新) | step | span |
| --- | --- | --- | --- | --- |
| 1 | 0.009 ms | 0.003 ms | 0.382 ms | 0.466 ms |
| 8 | 0.071 ms | 0.013 ms | 0.441 ms | 0.425 ms |
| 64 | 0.535 ms | 0.095 ms | 0.530 ms | 0.485 ms |
| 512 | 4.320 ms | 0.730 ms | **1.252 ms**(旧 6.629) | 1.286 ms |

512 行の step が 5.3 倍速くなった。encoding は依然として大きな batch では step の
半分強を占めるので、次に効くのは「呼び出し側が最初から packed で持つ」ことである
(`TensorData.from` は packed 済みの String をそのまま通す)。**投入キューは引き続き不要**。

### 5A.3 model graph と objective graph の接続

以下を GraphConfig の正式な型として定義する(v3.1 は「入力に取る」としか書いていなかった)。

- **`ModelOutputRef`**: objective の入力として `{"model": "student", "output": "logits"}`
  を指す参照型。model graph の出力に**名前**を要求する(現状の位置指定 outputs を
  名前つきに拡張する)。
- **`BatchRef`**: batch のフィールドを指す参照型 `{"batch": "teacher_logits"}`。
- **model output の契約**: 名前・shape・dtype を model graph 側が宣言し、objective の
  shape 推論はそれを使う。不一致は構築時に拒否。
- **`stop_gradient`**: op として IR に持ち、**明示的に呼ぶ**(`x.stop_gradient`)。
  v3.1 は「teacher の出力は既定で通す」と書いていたが、暗黙の挿入は「どこで勾配が
  止まったか」を graph から読めなくするので採らない。凍結 model のパラメータは
  そもそも argnums に入らないため、既定にしなくても teacher は学習されない。
- **parameter ownership**: パラメータは model graph に属し、path は
  `student.layers.0.wqkv.weight` のように **model 名で名前空間化**する。
- **autodiff の対象**: `trainable == true` かつ freeze されていないパラメータのうち、
  **学習対象と宣言された model のもの**だけを argnums に含める。teacher のパラメータは
  含めない。この集合は GraphConfig と knobs から決定的に定まる。
- **weight sharing と複数回呼び出し**: 同一 model を objective 内で複数回参照できる。
  同じ parameter id を参照するので共有は IR レベルで自然に成立する。オンライン teacher の
  重複実行は、同じ `ModelOutputRef` を複数箇所で使った場合に **1 回に畳む**(共通部分式の
  除去)ことを engine 側の契約とする。

### 5A.4 エラーの分類

§4.1 の実測に基づき、3 分類を仕様とする。

1. **構築時エラー**(`ConfigError`): 構造・shape・dtype・所有権・objective 契約(§5A.3)。
   Ruby で完結し、native に触れない。
2. **実行時エラー**(`StepError`): MLX が C エラーハンドラ経由で報告するもの、および
   engine が拒否したもの。例外に変換され、**セッションは生存する**(次の step を試せる)。
   これを保証するため step は transaction である: 次の parameters / slots / RNG を作って
   eval し、成功して初めて session がそれになる。
3. **致命**(`EngineUnavailable` で予防、あるいはプロセス終了): 初期化・デバイス・
   ライブラリ不在。予見できるものは preflight で拒否し、できないものは
   **プロセスが死ぬことを仕様として認める**(supervisor 前提。§9.1 M1 の異常系テスト)。

## 6. GraphConfig: model graph + objective graph の 2 部構成

動性はモデルのアーキテクチャから **training program** へ移った(外部レビューの中心的指摘)。
これを受け、GraphConfig を 2 部構成にする。

- **model graph(s)**: encoder / head。複数持てる(teacher / student)。
- **objective graph**: batch のフィールドと各モデルの出力を入力に取り、スカラー損失に至る
  微分可能な計算。蒸留の teacher/student 配線、損失合成(margin-MSE + InfoNCE + Matryoshka)、
  masking、sample weighting、multi-task の重み付き合算はここに宣言的に載る。
  しきい値や重みは「入力」にでき、窓のノブ(§8)で動かせる。
  オフライン教師(事前計算 logit)もオンライン教師(同 step で forward)も同じ形式。

### 6.1 semantic op と decomposition(v3 の「lowering の例外」を置換)

PrimTorch 型の層構造を採る。IR は semantic op(sdpa / rope / layer_norm / rms_norm / geglu、
将来 varlen_attention 等)を**保持**し、実行時に backend が選ぶ:

```text
semantic op ── backend が fused kernel を持つ → それを使う(MLX fast 系)
           └─ 持たない → primitive へ decomposition(fallback)
```

「絶対に lowering しない」原則ではない。decomposition は常に定義され、
fused 実装との一致は §9.2 の 3 軸で検証する。

### 6.2 static topology ≠ static shape

グラフの**トポロジー**は静的でも、**データ**は動的でよい。varlen(cu_seqlens)、
topk / gather(MoE ルーティング)、データ依存 masking は、制御流ではなく op として
静的グラフに載る。IR はこの区別を前提に設計する。

### 6.3 事前学習済み重み

ParameterSpec の initializer に `{"type": "pretrained", "source": …, "tensor": …}` を追加。
HF 名との写像は GraphConfig に記録され、shape / dtype 不一致は load 時に fail closed。
`trainable: false` と組み合わせて freeze を表現し、LoRA はその上の定型とする。

### 6.3A 接続の型

§5A.3 の `ModelOutputRef` / `BatchRef` / `stop_gradient` / 名前つき model output /
model 名による parameter 名前空間は、GraphConfig の型として定義する(G0 の成果物)。

### 6.4 ノードの自動命名

DSL は全モジュール境界・全中間ノードに安定した path 名を自動付与する
(ParameterSpec の path と同じ規律)。観測タップ(§8.3)と freeze パターンの前提。

## 7. Ruby 製品面(3 層)

v3 の §7 は Rust CLI 時代の設計(Experiment class macro を最上位に置く)を引き継いでいたが、
Torobi の本体が Graph DSL である以上、製品面は層で示す。

### 7.1 核: Graph DSL(モデルと目的関数の記述)

Torobi の本体。モデル(§6 の model graph)と目的関数(objective graph)を Ruby で宣言する。
書き味は M0 で設計する(burn-rb は参考に留め、互換は目的にしない)。方向性の例示:

```ruby
reranker = Torobi.graph do |g|
  ids = g.input :ids, [nil, nil]                    # [batch, seq]
  h   = g.embedding(vocab:, dim:)[ids]
  cfg.layers.times { |i| h = modernbert_block(g, h, i, cfg) }  # 部品化はただの Ruby メソッド
  g.output g.classifier(h[:, 0, :], labels: 1)
end

objective = Torobi.objective(student: reranker) do |g, batch|
  g.output margin_mse(g.student.logits, batch[:teacher_logits])
end
```

部品化・条件分岐・繰り返しは通常の Ruby(構築時に一度だけ実行)。生成物は 2 部の
GraphConfig で、digest 付きの成果物になる。

### 7.2 実行: セッションと窓

§8 の契約に従う実行 API(`Torobi.session`、`s.run` / ノブ / フック / journal)。

### 7.3 応用層: 実験の定型(形は後で決める)

FT / 蒸留の定型(student / teacher / freeze を束ねる Experiment 風の器、実験台帳、sweep)は
応用層であり、M4 のドッグフーディングを終えてから形を確定する。class macro 基盤を
先回りして作り込まない。それまでの実験は 7.1 + 7.2 の素の組み合わせ(ただの Ruby
スクリプト)で書く。

weights surgery(部分ロード、remap、LoRA merge、checkpoint 補間)と journal / replay は
応用層ではなく核付属のユーティリティとして提供する。

## 8. 窓の契約(v3 の「closed loop の契約」を置換)

### 8.1 不変条件

> **1 step の内部は、IR が定義した純粋関数である。Ruby の影響は宣言された経路
> (入力・パラメータ・ノブ)だけを通り、効力は step 境界(構造的な変更はスパン境界)で
> 発生する。決定は自由。ただし決定は宣言された経路を通り、journal に残る。**

step 内のデータ依存の決定は op として IR に(§6.2)、step / スパン境界の決定はノブとして
Ruby に住む。除外されるのは「経路を通らない実行」(Ruby コードが計算の内側で走ること)のみ。

### 8.2 粒度: 自由

- スパン = `s.run` 1 回に対応する連続実行区間。**約束ではなく介入頻度の選択**であり、
  1(毎 step)から :all(全自動)まで任意。`s.each_step` は span=1 の糖衣。
- フックの `every:` 宣言はスパンを自動分割する。粒度指定は実質フックに一本化できる。
- step 境界の呼び出しコストは実行時間に対し 0.1% 未満(§4)。粒度は性能の議論ではない。

### 8.3 能力: 列挙(A / B / B+ / C)

| 段階 | 内容 | 扱い |
|---|---|---|
| A | metrics・損失項別値・grad/param norm を読む。名前付きノブを回す(lr、損失重み、freeze/unfreeze、データ切替、停止、checkpoint、rollback、eval) | どの粒度でも可。journal 記録 |
| B | 重み・optimizer 状態・勾配の名前指定 fetch / put(**コピーのみ**) | 可。put は journal 記録 |
| B+ | **観測タップ**: 任意の名前付きノードを読み取り専用で step の出力に昇格。`stats:`(mean / norm / histogram)でエンジン側縮約可 | 可。読み取り専用のため journal 不要。fusion / メモリへの影響に注意(常設は stats 縮約を推奨、タップ集合の変更は再コンパイルを伴う) |
| C | step の数式・微分経路への Ruby の介入、live テンソルの直接改変 | 除外。行き先: (1) objective graph の語彙拡張(しきい値ノブ付き op で「選別的 backprop」等も宣言できる)、(2) span=1 の 1 step 遅れ制御、(3) §10 の Python ランナー。「forward を見て同 step の backward を選ぶ」形は、必要が実証されたら peeked step として名前付き機能で検討(二重計算コストを明示) |

### 8.4 フック: 窓の糖衣

- `s.on(event) { }` と `s.use(policy)` の 2 口。発火点は列挙(steps / plateau / nan /
  eval_done / checkpoint_written / span_end)。**フックは窓でのみ発火し、能力は A / B / B+ と
  完全に同一**(新しい危険を持ち込まない)。
- 柵: 発火順は登録順で決定的。フックから `s.run` は呼べない(再入禁止)。フック内の例外は
  窓で run を停止する(窓では状態が常に一貫)。フックの調整も同じノブ API を通り journal に残る。
- 標準ポリシー: NaNGuard(rollback)、BestCheckpoint、LrOnPlateau、EarlyStopping、Progress。
- 規範: **実験の主筋はセッションプログラム(上から読める)、横断的関心はフック**。

### 8.5 journal

窓での操作(ノブ、put、データ切替、freeze の変更)は名前付きで journal に自動記録される。
安定したセッションプログラムは recipe(宣言)へ昇格できる。

**記録対象は操作だけではない。** 再現に必要なものを列挙する(v1 §13 を本文化した §11 と対):

- GraphConfig の digest と semantics version
- dataset / sampler の状態と、データ成果物の digest
- optimizer の種別と設定、RNG state、step / epoch / batch position
- Ruby 側 policy / hook のコード版(gem version と、ユーザーコードの digest)
- runtime / build 情報(gem、Ruby、MLX、mlx-c の revision、macOS / arch)
- dtype、backend、compile signature
- **窓で読んだ値**(metrics、tap)。v3.1 は「読み取りは journal 不要」としたが、
  **読んだ値から Ruby が判断する以上、判断の入力は記録が要る**。訂正する。
- **step が読んだ batch のデータ**。値の digest(`Batch#digest`)で名指しし、action replay が
  照合する。payload 全体を読むため step あたりのコストは batch サイズに比例するが、journal を
  書くときだけ払う。スキーマは 3 で、それ以前の digest はフィールド名を指していたため、
  別スキーマの journal は読まずに拒否する(fail closed)。

### 8.6 replay の 2 モード(v3.1 の「決定的に再演」の精密化)

「同一 seed から決定的に再演」は曖昧であり、2 つの別の目的を混ぜていた。分離する。

| モード | policy | 照合対象 | 用途 |
| --- | --- | --- | --- |
| **action replay** | 再実行しない。journal の操作をそのまま適用 | 最終 state と metrics | 学習の再生産、CI |
| **deterministic rerun** | 再実行する(同じ Ruby コード) | 観測値と判断まで含めて照合 | policy の回帰検出 |

一致条件も 3 段に分ける(§9.2 の 3 軸と同じ精神):

1. **bitwise**: 同一マシン・同一 build・同一 dtype で期待する。checkpoint の round-trip など
2. **dtype 別 tolerance**: 演算順序が変わりうる経路(fused / decomposition、並び替え)
3. **統計的一致**: 最終 metric の一致(学習全体の再現。乱数と非決定性を含む場合)

どの一致条件を要求するかは、テストごとに明示する。
## 9. 北極星と検証

### 9.1 マイルストーン(v3.2 で再分割)

v3.1 の M2 / M3 は大きすぎ、M3 の出口条件(logit 一致)では backward も optimizer も
memory も検証できないまま M4 の蒸留に入る構造だった。分割し直す。

| | 内容 | 出口条件 |
| --- | --- | --- |
| M0 ✅ | 純 Ruby の IR と Graph DSL | 同一定義 → 同一 digest、構造検証、shape エラーの構築時報告。native 不要 |
| G0 ✅ | 実行契約(§5A) | batch 経路の決定、`ModelOutputRef` / `BatchRef` / `stop_gradient` / 名前つき output / parameter 名前空間 / argnums 規則を型として実装、エラー 3 分類の実装 |
| M1 ✅ | single-step とその境界 | (1) **異なる batch** で forward / grad / update が回る。(2) FFI 異常系: MLX の報告エラーが例外になる、Rust panic が C を貫通しない、致命は preflight で拒否されるか死ぬことをテストで固定、close / 二重 close / 部分初期化失敗。(3) GVL 解放中に別スレッドが進む。(4) **境界コストの実測**(batch サイズ × 系列長ごと。比率の主張はこの数値に置き換える)。(5) **配布 smoke**: 隔離環境へ gem install → require → 1 step |
| M2 ✅ | stateful core | AdamW(oracle の最初の数 step と一致)、RNG state、checkpoint / resume(resume = 連続実行) |
| M2.5 ✅ | 窓 | ノブ、フック、journal、**2 種の replay**(§8.6)、freeze の構造変更としての扱い |
| M3a ✅ | model import | safetensors ロード、**1 ブロックの forward と gradient の parity** |
| M3b ✅ | ModernBERT | 全体の forward / gradient parity、tiny dataset の過学習、memory 予算の実測 |
| M4 ✅ | 蒸留実験 | 固定 dataset / metric / seed での実験が**完走し、記録が残る**こと |

**M4 の出口条件を訂正した。** v3.1 は「素の base-v2 と同等以上」としていたが、それは
データとハイパーパラメータに依存する**研究成果**であり、フレームワークの完成条件ではない。
Torobi の出口条件は「実験が再現可能な形で回ること」であり、蒸留が成功するかは別の問い。

M6(decoder 系 + LLM LoRA、量子化 op、varlen)は M3b 以降の将来として据え置く。

### 9.2 数値評価の 3 軸

fused kernel と decomposition、実装間の比較は次を**別軸で**評価する(「速くて正しい」を
一括りにしない):

1. **semantic equivalence**: 数学的に同じ関数か(FlashAttention 系は数学的意味としては
   同じ関数であり、数値の一致は 2 の tolerance 評価に委ねる。「exact だから一致する」とは
   書かない)
2. **numerical tolerance**: 演算順序由来の差を dtype ごとの許容誤差で判定
3. **performance**: モデル・系列長・ハードごとに実測(一般化した倍率を主張しない)

oracle は Python MLX(fail closed、版付き成果物)と kohagi(encoder 系)。
検証は §12 の層構成による。

## 10. Python MLX の二役(oracle かつ遊び場)

GraphConfig を Python MLX で実行するランナーを、検証専用でなく**公式の脱出口**とする。
define-by-run の自由(任意 forward、custom VJP、カーネル実験)が必要な瞬間はここで実験し、
収束したらエンジンの機能・DSL の語彙へ戻す。GraphConfig が両世界の共通言語。

## 11. 状態、checkpoint、配布

v1 文書(`notes/`、git 管理外)にあった規範をここに取り込む。参照ではなく本文とする。

### 11.1 再現に必要な状態

明示的に管理する: parameter 初期化 seed、dataset shuffle の seed / state、MLX の RNG
state、dropout の state、global step、epoch、batch position(または sampler state)。
compile を導入するときは model / optimizer / random state を compile の入力・出力に
含める(**RNG を hidden capture にしない**)。

同じ seed と同じ checkpoint から再開した実行が、parameter・optimizer state・次 batch の
順序まで連続実行と一致することをテストする(§9.1 M2)。

### 11.2 checkpoint の形式

`Marshal` は使わない。

```text
checkpoint/000003/
├── manifest.json
├── graph.json
├── parameters.safetensors
├── optimizer.safetensors
└── random.safetensors
```

`manifest.json` に持つもの: checkpoint schema version、GraphConfig digest、semantics
version、gem / Ruby / MLX / mlx-c の version と revision、macOS と arch、
step / epoch / batch position、optimizer の種別と設定、dataset sampler の metadata、
parameter の path・shape・dtype の inventory。

書き込みは一時ディレクトリに行い、flush と検証の後に atomic rename する。読み込み時は
digest・path・shape・dtype・optimizer 種別を検証し、**不一致を silent に無視しない**。

`graph.json` は digest の重複ではない。**digest は description を名指すだけで、復元は
しない**。書いた run が失われた checkpoint を後から読めることが、run checkpoint と
engine-state checkpoint の違いである。読み戻し時に graph.json の digest が manifest の
主張と一致することを確かめる。

**engine が知らないものは engine が書かない。** epoch、batch position、sampler state、
dataset の同一性は、データを所有する側のものである(§5A.2: engine は batch を渡される
のであって取りに行かない)。これらは `run` として JSON のまま書かれ、そのまま返される。
engine は中身を解釈しない。Ruby 側の `checkpoint!(dir, at:)` が position を、session が
持つ provenance(config digest、dataset、gem / Ruby / engine の版)を合わせて詰める。
session を開かずに読む口が `Torobi::Checkpoint`(manifest / graph_json / position / exist?)。

MLX と mlx-c の revision は、prebuilt の `MANIFEST.txt` から build.rs が読み、
`build.mlx` と `build.mlx_c` に入る。以前は OminiX のビルド済みバイナリ由来で不明だった
欠けが、これで閉じた(§15.75)。

### 11.3 メモリ

Ruby の GC は device memory を把握しない。対策: 中間値を engine の内部に閉じ込める、
Ruby へ返すのは loss・metrics・明示的に copy したテンソルに限る、step 末に state を
まとめて eval する、MLX の active / peak / cache memory を Ruby へ公開する、
1,000 / 10,000 step の plateau テストを持つ。

### 11.4 配布(決定: platform gem。source は fallback)

**決定(2026-09-24): arm64-darwin の platform gem を正とする。** インストールに Rust
toolchain を要求しない。source gem は prebuilt の無い Ruby / 環境向けの fallback として
残す。

**mlx-c を依存を含めて焼き込む。** エンジンは mlx-c を bindgen でバインドし、mlx-c と
その依存(MLX, gguflib)を静的リンクする(`engine/build.rs`)。platform gem はその
コンパイル済み拡張(約 15.6 MB、Ruby minor ごと)を配る。`mlx.metallib`(129 MB)は
初回利用時にダウンロードし(digest 検証、`lib/torobi/mlx_prebuilt.rb` と同じ仕組み)、
書き込み可能な cache に置いて `mlx_metal_set_metallib_path` で MLX にその場所を教える。
gem のディレクトリに書けない環境があるため、バンドルの隣には書かない。カーネルが無いと
プロセスが死ぬ(§4.1)。

**再配布は受け入れる。** 配るのは mlx-c / MLX / gguflib のコンパイル済みコードで、
すべて permissive(MIT。mlx-c / MLX は ml-explore、gguflib は antirez/gguf-tools)。
要求は notice の同梱だけ(`docs/vendoring.md`
「Licences」)。mlx-rs は依存でも実行時でもなく、参照として数スニペットをソースに
取り込んでいる分の notice が要る。**再配布自体は新しい負担ではない**: prebuilt
(`takahashim/mlx-prebuilt`)が既に MLX を再配布している。

**再ビルドの駆動因は mlx-c の C API と Ruby の ABI。** MLX / gguflib は mlx-c の依存
として従属する。mlx-c / MLX を上げるたびに platform gem を作り直す(× Ruby minor)。

前提の更新: MLX / mlx-c の exact revision は prebuilt の `MANIFEST.txt` から `build.rs`
が読むようになり既知(§15.75)。cmake はビルド時に走らない(§15.75)。source gem が
要求するのは Rust toolchain で、cmake ではない。

よって **M1 の出口条件に「隔離環境へ gem install → require → 1 step」の smoke test を
含める**(§9.1)。開発期は source checkout で進める。Python ランナーは optional な開発依存。

### 11.5 出荷形態

RubyGems をチャネルとする。プラットフォームごとの platform gem と、fallback の source gem。

| artifact | backend | 利用者側の前提 |
| --- | --- | --- |
| `torobi-<ver>-arm64-darwin.gem` | Metal | Apple Silicon |
| `torobi-<ver>-x86_64-linux.gem` | CUDA 12 | NVIDIA driver、CUDA runtime(`cudart` / `cublasLt` / `cufft` / `nvrtc`)、cuDNN 9、OpenBLAS、CUDA toolkit のヘッダ(JIT 用) |
| `torobi-<ver>.gem`(source) | 任意 | Rust toolchain(Linux は CUDA toolkit / cuDNN / OpenBLAS も) |

- ネイティブ拡張は Ruby の ABI ごとに違う。**fat gem にする**: 3.3 / 3.4 / 4.0 の ABI を
  1 gem に同梱し(`lib/torobi/<abi>/torobi.bundle`)、`lib/torobi.rb` が require 時に選ぶ。
  ビルドは各 Ruby の runner で行い、`script/build_platform_gem.rb` が 1 つに組み立てる
  (`.github/workflows/release.yml`、cross-compile はしない)。
- **macOS**: `mlx.metallib`(Metal カーネル、129 MB)を初回利用時に cache へ取得し、
  `mlx_metal_set_metallib_path` で MLX に場所を教える(§11.4)。
- **Linux**: Metal の metallib は要らない。CUDA カーネルは MLX のビルドに含まれ、`nvrtc` で
  JIT されるが、その JIT は NVIDIA のヘッダ(`cccl` / `cute` / `cutlass`)を実行時に要する。
  MLX は拡張の親の `include/` を見るので、platform gem は archive の
  `include/{cccl,cute,cutlass}` を `lib/include` に同梱する(gz 3.3 MB、初回取得はしない)。
  加えて CUDA スタックと CUDA toolkit のヘッダが利用者の環境に要る(上の表)。
- **Linux CPU**: 別途 MLX の Linux CPU ビルドの archive が要る(今の pin は CUDA12 のみ)。
  出せば GPU 無しで CI テストできる。
- **検証**: macOS は CI(macos-15)で全スイート。Linux は CI(ubuntu)で bind + link まで。
  GPU は CI に無いので、GPU での学習は手動セッション(`notes/gpu-session-checklist.md`)で
  確かめ、Linux のリリースはそれをゲートにする。
- **リリース工程**: 2 プラットフォーム × Ruby minor。mlx-c / MLX を上げるたびに作り直す。
- **notice**: mlx-c / MLX / gguflib / mlx-rs のスニペット(§11.4)。Linux はさらに CCCL
  (Apache-2.0 with LLVM exception)と CUTLASS(BSD-3-Clause)。どちらも archive に入っている。
- **配布元**: `takahashim/mlx-prebuilt` のリリース。platform gem はそこから libs をリンクし、
  Linux では JIT ヘッダ(`include/{cccl,cute,cutlass}`)も取り出す。macOS の metallib は
  初回取得のソース。

## 12. 検証の層(v1 §18 を本文化)

1. **純 Ruby の構造テスト**: 所有権、位相順序、安定した parameter path、直列化の
   round-trip、決定的 digest、shape / dtype 推論、config 検証。native 不要
2. **engine の Rust 単体テスト**(`rake rust_test`): 境界値型、GraphConfig の受理と拒否、
   batch の束縛、optimizer の算術と slot の追従、freeze 窓、checkpoint の往復と拒否。
   Ruby を通さずエンジン内部の契約を留める層。**`--test-threads=1` で回す**: MLX の
   default stream は単一のコマンドキューで、2 スレッドが同時に投入すると Metal の
   assertion がプロセスごと落とす(拡張が mutex を持つのと同じ理由)
3. **native 境界テスト**(§4.1): 例外変換、panic が C を貫通しないこと、致命の挙動、
   GVL 解放、GC 下での生存、二重 close。**subprocess で回す**
4. **Python MLX との differential**: forward、scalar loss、parameter path ごとの
   gradient、optimizer state、更新後 parameter、checkpoint load 後の最初の step。
   oracle は版付きの成果物として生成し、**生成できない場合は fail closed**(pass 扱いにしない)
5. **数学的テスト**: 小さいテンソルでの有限差分、broadcasting と reduction の property、
   weight sharing 時の勾配加算、softmax / cross entropy の数値安定性、極値・zero-size・
   singleton、dtype ごとの tolerance
6. **収束テスト**: 線形回帰、小さな MLP、tiny dataset の過学習、そして M3b の parity
7. **運用テスト**: memory plateau(1,000 / 10,000 step)、強制 GC、checkpoint の中断と
   resume、スレッドの進行、隔離環境での installed-gem smoke

## 13. リスク台帳(v3.2 で更新)

| Risk | 対処 |
|---|---|
| MLX / mlx-c の追従 | prebuilt の digest と `requires` の pin(`mlx_prebuilt.json`)+ 依存台帳 + 一版ずつの upgrade(全スイート)。mlx-c が変わればバインディングの対応表(docs/vendoring.md)を見直す |
| 狭い腰の劣化(関数が増え広い binding 化する) | セッション API の関数数を計測対象にする。テンソル越境と callback の禁止を review 基準に |
| IR と engine の意味ずれ | 単一 manifest から両面生成、differential test |
| resume / replay 非再現 | TrainState(乱数込み)の明示管理、resume=連続・replay=再演のテスト |
| checkpoint 破損 | manifest + atomic rename + inventory 検証(§11.2) |
| **致命が Ruby に届かない**(初期化失敗でプロセス死) | preflight の拒否リストを増やす、subprocess 異常系テスト、supervisor 前提を文書化(§4.1) |
| **batch 経路の性能** | 計測済み(§5A.2.1): 呼び出しではなく JSON 直列化が支配的。対策は packed encoding であり、投入キューではない |
| **配布(metallib 129 MB / Linux の JIT ヘッダと配置制約)** | platform gem を正とする。macOS の metallib は利用時取得、Linux の `include/{cccl,cute,cutlass}` は `lib/include` に同梱(MLX は拡張の親の `include/` を見る)。metallib の配置制約は M1 の smoke で確認済み |
| タップの常設によるメモリ / fusion 劣化 | stats 縮約を既定に、full タップは debug 用と明記 |
| 窓能力の際限ない要望 | 能力は列挙制。新規はエンジンの名前付き機能として審査 |
| DSL の自由度肥大 | op registry 制。escape hatch は §10 |

## 14. 関連プロジェクト

- kohagi / kohagi-serve: encoder のサービング、教師採点、パリティ oracle。Torobi の出力
  (`export_model!`) は元モデルの tokenizer と config を引き継いだ HF 配置なので、
  無変換で載る。引き継ぐ元が無い場合 (ゼロから学習) は tokenizer が無く、載らない。
- burn-rb: 制約付き Graph DSL + native 実行の先行。参考にするが、DSL の書き味の互換は
  目的にしない。教訓は「直接実行の追求ではなく、記述の所有」。
- 本番 LLM サービング: 買う(llama-server / vLLM)。Torobi は merge / GGUF 変換ブリッジまで。

## 15. 次のワークパッケージ(G0: 実行契約)

M0 と M1 の一部(§9.1 の M1 のうち single-step とその境界の初期形)は実装済み。
次は M2 ではなく **G0** から始める。

1. **batch 経路**: `run_step(batch)` を追加し、bindings 固定の現状(セッション開始時の
   入力を全 step で使い回す)を置き換える。可変長 batch のコピー経路と、その境界コストの
   計測(§9.1 M1 の出口条件)
2. **接続の型**: 名前つき model output、`ModelOutputRef`、`BatchRef`、`stop_gradient` op、
   model 名による parameter 名前空間、argnums 規則(§5A.3)
3. **エラー 3 分類の実装**(§5A.4)と、preflight の拒否リストの整備
4. **journal のスキーマ**(§8.5)と replay 2 モードの骨格(§8.6)。実装は M2.5 だが、
   何を記録するかは G0 で決める

### 15.1 G0 の進捗(2026-09-03)

| 項目 | 状態 |
| --- | --- |
| batch 経路 | **済**。`step!(batch)` / `run(batches)`、packed encoding(§5A.2.1) |
| 接続の型 | **済**。名前つき output、`Source`(batch / model output)、`stop_gradient`、model 名の名前空間、`train` 集合と argnums 規則 |
| エラー 3 分類 | **済**。`ConfigError` / `StepError` / `EngineUnavailable`(§5A.4)。4 つ目(abort)は文書とテストで固定 |
| journal スキーマ | **済**。`Torobi::Journal`(JSONL、8 種の entry を種類ごとの値として持つ)と `Provenance`。観測も記録する(§8.5 の訂正どおり) |

### 15.2 M1 の進捗(2026-09-03)

| 出口条件 | 状態 |
| --- | --- |
| 異なる batch での forward / grad / update | **済**(§15.1) |
| FFI 異常系(例外変換、panic、致命、GC、多重セッション) | **済**。subprocess テスト |
| GVL 解放中に別スレッドが進む | **済** |
| 境界コストの実測 | **済**(§5A.2.1)。測って設計判断を覆した |
| installed-gem smoke | **済**。56 KB の source gem がビルドされ、metallib が dladdr の見る場所に入り、checkout の外から 1 step が動く。当初は絶対パス依存のため「このマシンでのみ」だったが、pinned git 依存(§5)に変更し、**ローカル checkout を隠した状態でビルド・インストール・実行が通ることを確認**(`docs/vendoring.md`)|

配布は形も事実も成立した。方針は §11.4 で決定した(platform gem を正、source は
fallback)。

### 15.2.1 外部レビュー(2026-09-03)で見つかった穴と対処

| 指摘 | 対処 |
| --- | --- |
| objective が parameter を持てた / 複数 output / loss 名でない / 非 scalar → engine が辞書順で選び、空 parameter slice を添字して **abort** | GraphConfig が契約を強制(§5A.3)。objective 無しの場合も「単一 model・単一 scalar loss」を要求 |
| optimizer state を欠く checkpoint が restore に成功し、次の step で **panic** | restore は全て読み・検査・eval してから一括 commit。slot の有無は optimizer の要求と照合 |
| step が optimizer → params → RNG を順に書き換えるため、失敗が部分更新を残す | step を transaction 化(§5A.4) |
| checkpoint 置換が「削除 → rename」で、間に停止すると両方消える | 旧を退避 → rename → 旧を削除。書き込み後に全 tensor の読み戻し検証と fsync |
| batch の dtype が境界で失われ、i32(embedding)が表現できない | typed encoding(§5A.2)。`take` op も実装し、embedding の end-to-end を検証 |
| metallib があっても Metal device 不在で abort する環境がある | preflight が **subprocess で probe**(203 ms、プロセスあたり 1 回) |
| journal の digest が `("ab","c") == ("a","bc")` | 長さ framing + canonical JSON。entry ごとに flush、deep freeze |
| `build_info` が実態と違う("path dependency") | build.rs が Cargo.toml の rev を埋め込む |

### 15.2.2 外部レビュー第 2 回(2026-09-03)

「in-process の狭い腰は維持すべきだが、長時間 GPU 学習を同居させる設計としてはまだ穴がある」
という判定。実測で再現し、推奨順に対処した。

| 指摘 | 実測 | 対処 |
| --- | --- | --- |
| `RefCell` を GVL 解放中に保持 → 別スレッドの読みで panic → **Ruby fatal でプロセス終了** | 再現(`RefCell already mutably borrowed`) | `Mutex` + `try_lock` の状態機械。使用中の session は **busy を答えて生き続ける**。blocking lock は GVL 待ちで deadlock するため使わない |
| Rust panic は回復可能な例外ではない(magnus が fatal に変換) | 再現 | GVL ラッパは panic を **返す**(resume しない)。session は **Poisoned** になり以後拒否。プロセスは生存 |
| `run` が全 batch を先に materialize → 無限 enumerable が始まらない、多重保持、Ctrl-C が span 末尾まで効かない | コード上明白 | `run` は **step 単位で Ruby が駆動**(境界コストは実測で誤差)。block を渡せば step ごとに yield。bulk 形は §15.10 で削除した |
| fork 後の安全性を probe では保証できない(`@probe_result` が子に継承される) | — | 拡張ロード時 PID を記録し、不一致なら `EngineUnavailable`。probe の記憶も PID に紐づけ。prefork worker(Puma clustered / Sidekiq / Spring)は非対応と明記 |
| `close` がなく、GPU 資源の解放が GC 任せ | — | 冪等な `close` と `Closed` 状態、block 形式の `ensure`。device memory の観測(`Torobi::Memory`: active / cache / peak / limit、`clear_cache!`、`limit=`)。「開いて閉じた 20 session が MB 単位を残さない」ことをテスト |

**残る推奨**: 長時間学習を `Process.spawn` した専用 runner で走らせることを正式経路にする
(§11.4 の配布方針と同じ判断の裏表)。→ **済**(§15.8、`Torobi::Runner`)。

### 15.3 M2 の進捗(2026-09-03)

| 出口条件 | 状態 |
| --- | --- |
| AdamW が oracle の最初の数 step と一致 | **済**。論文の式から Ruby で書き起こした oracle と 5 step すべて 1e-5 一致。bias correction(最初の step が勾配によらず約 lr 動く)と decoupled decay も検証 |
| RNG state | **済**。session が key を持ち、step ごとに split する。dropout が最初の消費者で、seed の一致・不一致・p=0 の恒等性・同一 step 内の 2 つの dropout が別の mask を引くことを検証 |
| checkpoint / resume(resume = 連続実行) | **済**。manifest + parameters / optimizer / random の safetensors、staging → atomic rename。**dropout を有効にしたまま** step 5 で中断・再開した run が、12 step 連続実行と 1e-5 一致 |

optimizer は engine が所有(§5 の方針どおり mlx-rs のものを使わない)。checkpoint は
digest・path・shape・optimizer 種別を読み戻しで検証し、不一致を拒否する。

### 15.4 M2.5 の進捗(2026-09-03)

| 出口条件 | 状態 |
| --- | --- |
| ノブ | **済**。lr / seed / freeze / unfreeze / put / checkpoint / evaluate。rollback は `restore` がそれであり、専用ノブは足さない。損失重みは M4 まで持ち越す(§15.9) |
| フック | **済**。`s.on(event, every:)` と `s.use(policy)`、発火点は step / span_end / checkpoint_written。柵 4 本(登録順、再入禁止、例外で span 停止、調整は journal 経由)。標準ポリシー 5 つ |
| journal の実運用 | **済**。全ての窓操作が自動記録。header に provenance、entry ごとに flush |
| 観測タップ(B+) | **済**。ノードの安定命名 → `tap(name, stat:)`、norm / mean / extent / full。デバイス側縮約。**タップ有無で学習結果が一致する**ことを検証 |
| 2 種の replay | **済**。`Replay.action`(policy を再実行せず操作を適用、bitwise 一致)と `Replay.rerun`(policy を再実行し、観測値と判断まで照合)。データは journal が digest でしか名指ししないので呼び出し側が供給する |
| freeze を構造変更として | **済**。argnums の変更に optimizer slot が追随(保持 / 破棄 / ゼロ初期化)、step 数は据え置き |

**残る作業**(M3a の前に片付けるか、並行するか): なし。§15.9 を参照。

### 15.5 engine の内部整理(2026-09-03)

916 行の `session.rs` が 7 つの責務を抱えていたのを、境界に沿って割った。

| module | 何を持つか |
| --- | --- |
| `tensor.rs` | 境界を渡る値(`Tensor` / `PackedTensor` / packed の解凍) |
| `plan.rs` | run が何をするか。open 時に確定し、以後動かない(models、paths、candidates、digest、batch の束縛、freeze パターン) |
| `state.rs` | run が何を溜めたか。動くのはここだけで、動くのは `advance` 1 箇所(params、argnums、optimizer、RNG、counters、checkpoint) |
| `executor.rs` | step をどう計算するか。状態を持たない関数だけ(forward / resolve / differentiate) |
| `session.rs` | 上 3 つに至る語彙。261 行 |

Rust 単体テスト 64 件を同時に入れた(§12 の層 2)。書いている最中に、**MLX を 2 スレッドから
同時に叩くと Metal の assertion でプロセスが落ちる**ことが分かった(`Completed handler
provided after commit call`)。拡張側は既に mutex で直列化しているので実害はないが、
cargo のテストハーネスは既定で並列なので `rake rust_test` は `--test-threads=1` を渡す。
あわせて `engine/build.rs` が metallib をテストバイナリの隣(`target/<profile>/deps/`)へ
symlink する。105MB なのでコピーではなく symlink。

### 15.6 checkpoint を run checkpoint にする(2026-09-03)

§11.2 に対して欠けていた 4 点を埋めた。schema version は 1 → 2(未リリースなので
後方互換は取らない)。

| 欠け | 埋めかた |
| --- | --- |
| `graph.json` が無い | GraphConfig のバイト列をそのまま同梱。読み戻しで digest 照合 |
| dtype inventory が無い | manifest の parameter entry に dtype。safetensors 側の実物と突き合わせて拒否 |
| semantics version / 実行機が無い | manifest に `semantics_version` と `platform`(os / arch) |
| epoch・batch position・sampler が無い | **engine には書けない**ので `run` として不透明に運ぶ。`checkpoint!(dir, at:)` が position を、session の provenance が config digest・dataset・版を詰める。`restore` は position を返す |

session を開かずに読む口として `Torobi::Checkpoint` と `Native.checkpoint_manifest` を
足した。どの checkpoint から再開するかを決めるのに、session を 1 つ開く必要はない。

この時点で Ruby 143 件 / Rust 74 件。

### 15.7 session の並行契約(2026-09-03)

`notes/SESSION_CONCURRENCY_SPEC.md` を実装と突き合わせ、Draft を Accepted に直した。
そのとき **既存の欠陥が 1 つ再現した**。

`Timeout` や `Thread#raise` を普通の `run` に掛けると、session が二度と使えなくなる。
CRuby は nogvl 領域を抜けるときに保留中の割り込みを送出し、その longjmp が Rust の
フレームを飛ばす。`MutexGuard` を境界の向こうまで保持していたので drop されず、
ミューテックスが誰にも保持されないまま閉じたままになる。`close` すら通らないので
device memory も GC 待ちになっていた。既存テストが捕まえていなかったのは、span の
中断テストが Ruby の block から例外を上げており、**非同期割り込みと同期例外は別経路**
だからである。

直し方は 3 つ組である。

1. engine を slot から取り出し、使い、戻すまでを **GVL 解放区間の中で完結**させる。
   境界の前には何も保持せず、後には plain value を読む以外に何も残さない。
2. `rb_nogvl(..., RB_NOGVL_INTR_FAIL)` に切り替え、区間の出口で割り込みを見ないように
   する。ただし入口の拒否は `RUBY_VM_INTERRUPTED_ANY` が scheduler の timer でも立つ
   ため大半が空振りなので、`rb_thread_check_ints` を挟んだ上限付き再試行にし、
   最後は GVL 保持のまま実行して必ず終わらせる。
3. Ruby 側で **engine の変更とその journal 記録を `Thread.handle_interrupt` で括る**。
   これが無いと engine は step を取ったのに記録が 1 手遅れ、replay が食い違う。

あわせて `Busy` / `Interrupted` / `SessionPoisoned` / `SessionClosed` を型にし
(`Busy` だけが `StepError` の下: 「engine は拒否したが session は自分のもの」が真な
のはこれだけ)、`step` / `loss` / `lr` / `seed` を snapshot から読むようにした。
進捗表示や metrics のスレッドが `Busy` を受け取る形をやめている。

spec から**落としたもの**: `Arc<SessionCore>` (保持者が 1 つしかない)、`ArcSwap`
(依存を増やす)、cancellation flag と unblock function (`run` は Ruby が step 単位で
駆動しているので Ruby のループ自体が cancellation point)、実行中の非同期 `close`
(single writer 契約の外)。

**レビュー後に足したもの** (同日): Session ごとの排他では足りないことが分かった。
`Mutex<Slot>` は 1 Session に 1 thread しか入れないが、**2 つの Session は同時に MLX へ
入れる**。2 Session × 2 thread × 300 step で 3 回中 3 回プロセスが落ちた
(`commit command buffer with uncommitted encoder`)。MLX を走らせるものは Session を
問わず **process-global なゲート**を取るようにした。GVL を解放した状態でのみ取るので
待っても他の Ruby thread は止まらず、拒否ではなく交代になる。`close` の device memory
解放と `Torobi::Memory` の process-global な呼び出しも同じゲートを通る。

fork guard も native へ移した。Ruby の `Preflight` は新しい `open` しか拒否できず、
**親で作った Session を子で使う**経路と `Torobi::Native` の直接利用を素通りさせていた。
拡張ロード時の PID と Session 作成時の PID を native に持ち、lock を取る前・ゲートに
触る前に確認する (fork 時に他 thread が握っていたゲートは子では永久に閉じているので、
順序が重要である)。子での `close` は engine を drop せず `forget` する。

この時点で Ruby 154 件 / Rust 74 件。

### 15.8 専用 training process(2026-09-03)

§11.4 と review #3 が繰り返し求めていた「長時間学習は `Process.spawn` した専用 runner
で」を `Torobi::Runner` として形にした。spec §9.4 が契約である。

**両者が共有するのはディレクトリだけ**にした。子は journal と checkpoint をそこへ書き、
親はその両方を読む。開いたままのパイプも、版を上げるプロトコルも要らない。進捗を子に
尋ねないのが要点で、子は step の中かもしれず既に居ないかもしれないが、ディスク上の
記録はどちらでも答える(journal が entry ごとに flush しているのが効く)。

| | |
| --- | --- |
| 起動 | `Process.spawn` で exec。fork ではないので Metal device はついて来ない。run ディレクトリは `TOROBI_RUN_DIR` |
| 停止 | 親が TERM。子の handler はフラグを立てるだけで、ループが step 境界で見る。入っている step を終え、最後の checkpoint を書いて 0 で終わる。猶予後に KILL |
| 終了 | 0 = 完走または停止(journal 最後の note が区別)、69 = EngineUnavailable、70 = 例外、**signal = 落下**。signal を番号に混ぜないのは、それがこの仕組みの存在理由だから |
| resume | 既にある checkpoint を消さない。消さないことが resume の経路である |

落下は `Process.kill("ABRT")` をテスト用スクリプトに仕込んで固定した。親が `crashed?`
と見分けられること、**その時点の checkpoint がそのまま読めて resume できる**ことまで
確かめている(checkpoint は rename で置くので半端が残らない)。

作っている途中で `Runner#running?` のバグが 1 つ出た。`waitpid(WNOHANG)` は終了
ステータスを刈り取るので、捨てると `wait` が報告するものを失う。問い合わせが状態を
変える操作だった。

最後に spec を実装と一行ずつ突き合わせ (rev 3)、ずれていた 6 点を直した。所有権モデルに
`origin_pid` とゲートが載っていなかったこと、fork guard を「Ruby の Preflight が持つ」
と書いたままだったこと、§5.1 と §5.2 の順序が逆だったこと、非目標の「fork safety」が
拒否と混ざっていたこと、§10 の番号が飛んでいたこと、そして `Torobi::Interrupted`。

最後のものは実装の方を直した。`RB_NOGVL_INTR_FAIL` の拒否を報告せず再試行に変えた
時点で、この型はどこからも上がらなくなっていた。上げられない型を残すのは呼び出し側に
嘘の分岐を作らせるだけなので、型ごと落とした。

この時点で Ruby 162 件 / Rust 74 件。

### 15.9 残りのノブを検討して、2 つとも入れなかった(2026-09-03)

M2.5 に「rollback ノブ、損失重みノブ」が残っていた。改めて必要性を検討し、**どちらも
足さず、代わりに実際に空いていた穴を 2 つ塞いだ**。

**損失重みノブ → M4 まで持ち越す。** 固定の重みなら `mul_scalar` で既に書ける。ノブが
要るのはスケジュールしたいときだけで、最初の的(310M → 130M reranker)でそれが要るかは
未証明である。正しい形は `{"knob" => "alpha"}` という入力 source で、温度やしきい値付き
op にも効く一般化だが、これは GraphConfig の schema に語彙を足す変更(digest が変わり、
checkpoint に載り、replay が扱う)であり、**使う人がいて初めて形が決まる**。

**rollback ノブ → 足さない。** rollback は `restore` がそれであり、行き先の checkpoint を
指す以上、専用ノブは名前が増えるだけである。ただし調べる過程で `advance` が **loss を見ずに
無条件で commit していた**ことが分かった。非有限な loss の step は勾配も非有限なので、
取ると全 parameter が NaN になり、checkpoint 無しでは戻れない。これが rollback ノブが
plan に載っていた理由そのものである。

そこで **非有限な loss の step は取らない**ことにした。counter と RNG は進める(step は
試みられ、batch は消費され、forward は RNG から引いたので、resume が同じ列を見るには
進める必要がある)。parameter と optimizer slot は動かさない。loss は報告するので hook は
今までどおり発火する。loss は commit の直前に既に eval 済みなので、判定はタダである。

**ただしこれは rollback を不要にはしない。** 実装してテストを書いて分かったこと:

| 症状 | 何が起きるか | 答え |
| --- | --- | --- |
| 悪い batch 1 つ | その step だけ非有限。parameter は健全 | guard だけで足りる。checkpoint 不要 |
| 発散 | parameter 自体が forward を overflow させる位置にある | step が取られないので lr を下げても**何も動かない**。stuck であって corrupt ではない。**戻る先が要る** |

`NaNGuard` は両方を見るようにした: lr を下げ、行き先があれば戻り、非有限が
`patience` 回続いたら諦める。当初 "guard があれば rollback は要らない" と考えたが、
2 つ目の症状で誤りだと分かった。

**もう 1 つの穴: eval。** §8.3 の A のノブ表に `eval` があるのに、forward だけを走らせる
口が無かった。validation を取るには `loss_and_grads` を呼んで gradient を捨てるしかなく、
要らない backward を毎回払っていた。`Session#evaluate(batch)` を足した。gradient を
計算せず、**乱数も引かない**。interpreter は「key が無い = 学習パスではない」と読むように
なり、dropout は恒等になる。key と別に mode フラグを持たせると、その 2 つが食い違いうる。

M3b の「tiny dataset の過学習」も M4 の「実験が完走し記録が残る」も validation を要るので、
これは近いうちに必ず当たっていた。

この時点で Ruby 164 件 / Rust 81 件。

### 15.10 ゲートの穴を 5 つ塞ぐ(2026-09-03)

並行契約のレビューで 5 点。4 つは P1 で、いずれも実在した。

**1. ゲートの迂回。** `Session.open` は parameter・RNG key・optimizer slot を作るのに
ゲートを通っていなかった。`seed=` は setter の顔で RNG key を作り、`fetch` は読み出しの
顔で array を評価して device から copy していた。どちらも「MLX を呼ばない」側に分類
されていた。**呼び出しごとに判断させる形が間違いのもと**なので、既定を「ゲートを通す」に
反転し、通さないものを `on_cpu` として列挙した(plan が持つ名前の読み出し、tap 集合の
変更、host 側 tensor のコピー)。

その副作用で、同一 Session の 2 本目がゲートに並んで**成功する**ようになった。これは
§1 の single writer を黙って崩す(1 つの Session を 2 thread で共有した呼び出し側が、
交互に step を取られる)。ゲートの前に session を claim し、取れなければ `Busy` を返す
ようにした。

**2. GC による解放がゲート外。** `close` を忘れた session を Ruby の sweep が drop すると、
別 thread が MLX の中にいる最中に device memory が解放される。native の `Drop` を足し、
そこでも PID を先に見て、親ならゲート下で解放、fork 子なら `forget` する。

**3. `rb_thread_check_ints` が §0 を再導入していた。** 生で呼ぶと longjmp で送出するので、
そこから Ruby までの Rust フレームの destructor が飛ぶ。engine は slot に残るので session は
壊れないが、retry のために持っている work とそれが借りる batch が漏れる。
`magnus::rb_sys::protect` で包み、longjmp を値に変えた。

**4. journal の完全性を満たさない公開 API。** `run_uninterruptible` は複数 step を 1 回の
native 呼び出しで回すので、**step ごとの entry を書けない**。実測で「a fraction of a
percent」しか効かない最適化のためにその穴を残す理由がないので、engine 側の `run_steps`
ごと削除した。`repeat` も `step!` の繰り返しに直した。engine を進める公開 API は
`run_step` 1 つになった。

**5. JSONL の読み戻し。** entry ごとの flush は 1 行の書き込みが不可分であることまでは
保証しない。`Journal.read` は改行で終わっていない最後の行だけを捨て、途中の壊れた行は
エラーにする。前者は途中で殺されたこと、後者はファイルが壊れたことで、読み進めるのは
記録を捏造することになる。あわせて spec §9.1 の「ゲートは GVL 解放状態でのみ取る」に
例外 2 つ(区間拒否の最後の手段、GC の sweep)を明記した。どちらも待つ相手が GVL を
要らないので deadlock しない。

この時点で Ruby 168 件 / Rust 81 件。

### 15.11 MLX の制約を、MLX を所有する crate へ(2026-09-03)

engine のレビューと `notes/ENGINE_RUNTIME_BOUNDARY_PLAN.md` の提案を合わせて実施した。
提案の要は 1 行である: **MLX を安全に扱う判断を、MLX を実際に所有する crate に 1 回だけ
書く**。

§15.10 でゲートの迂回を 3 つ塞いだが、あれは症状だった。原因は、制約の発生源 (engine が
MLX を持つ) と強制する場所 (extension) が分かれていたことで、その形のままでは API を
増やすたびに同じ漏れが起こる。実際 engine の CLI と engine 自身のテストは、どのゲートも
通っていなかった。

| 移したもの | どこへ |
| --- | --- |
| process-global gate | `engine/src/runtime.rs` の `Runtime`。生成口は非公開で、`OnceLock` 1 つだけ |
| PID guard | 同上。`torobi_engine::initialize()` を拡張ロード時に 1 回。Session ごとの PID は廃止 |
| MLX を呼ぶかの分類 | engine の `Session` facade。`SessionCore` は `pub(crate)` で、Runtime を通らずに MLX へ届く公開経路が無い |
| device memory の解放 | `Runtime::release`。明示的 close と `Drop` が同じ経路を通り、fork 子では `forget` する |
| allocator 操作 | `torobi_engine::memory::Memory`。裸の関数は `pub(crate)` |

extension に残したのは Ruby runtime の制約だけである: 値の変換、GVL の解放、非同期
割り込みを `Error` にすること、同一 Session の 2 本目に `Busy` を返すこと、snapshot。
`on_cpu` と `static MLX` と native の `Drop` は消えた。unsafe な Ruby C API は
`gvl.rs` だけになった。

**一番はっきりした成果は engine のテストである。** 公開 `Session` を経由する 28 件が
既定並列で通るようになった(`rake rust_test:facade`)。移す前は同じコマンドが SIGSEGV
していた。残り 51 件は plan / state / optimizer / tensor の単体テストで、facade を
通らないので今も直列である。**通らないのが正しい**: gate は facade の仕事であって、
テストハーネスのために各層へ降ろすものではない。

実装中に決めたこと 3 つ。

- **panic は Runtime 全体を poison する。** 1 回の panic でそのプロセスの MLX 作業が
  全部止まる。MLX は process-global で、gate 保持中の panic が stream をどう残したか
  分からないためである。`Torobi::RuntimePoisoned` を型として足した。代償は
  「その後 checkpoint も書けない」ことで、答えは §15.8 の専用プロセスである。
- **`catch_unwind` は gate の外に置く。** 中で捕まえると Mutex の poison が発火せず、
  上のルールが空文になる。engine は gate 内で panic を捕まえない。
- **`Session::loss_and_grads` を削除した。** raw な `Array` を crate 外へ渡していた。
  facade を作る作業は、公開 API から MLX handle が漏れていないかの点検も兼ねた。

この時点で Ruby 168 件 / Rust 79 件。

### 15.13 境界の見直しで出た 2 点(2026-09-03)

Ruby と Rust の分担を改めて確認したときに出たもの。分担の原則(Ruby が記述・判断・
記録、engine が実行と MLX の制約、ext は Ruby runtime の制約だけ)は妥当だったので、
穴 2 つだけを塞いだ。

**1. 死ねる経路が 1 つ残っていた。** metallib の不在は Ruby の `Preflight` だけが見て
いたので、`Torobi::Native` を直接使う経路、engine の CLI、engine のテストは素通り
だった。MLX は `dladdr` で自分の位置を引いてその隣を探すので、**同じ問いを同じ方法で
先に engine が聞く**ようにした(`runtime::available`、プロセスに 1 度)。これで
`Runtime::enter` を通る全経路が abort ではなく `EngineUnavailable` になる。
`MLX_METAL_PATH` が設定されていれば、こちらより呼び出し側の方が事情を知っているので
判断を譲る。

境界テストが 1 つ**反転した**。`test_without_the_refusal_a_missing_metallib_ends_the_process`
は「Ruby を経由しなければ死ぬ」ことを固定していたが、今は死なない。
`test_even_the_direct_native_route_is_refused_not_aborted` に置き換えた。

あわせて Ruby 側 `Preflight` から metallib チェックを外し、**probe に専念**させた
(policy を 2 箇所に書かない)。probe が失敗したとき、子プロセスが言ったことを親の
例外メッセージに載せるようにもした。以前は理由を捨てて定型文を出していた。

**2. weights をキーワード引数にした。** `open(config, weights:)`。M3a で model import
(safetensors ファイルからの読み込み)が入ると、パラメータの出どころは複数になる。
positional のままだと String と Hash の型で分岐する形になり、GraphConfig が既に
宣言している initializer から始める第 3 の形も並べにくい。キーワードなら 3 択が
そのまま並ぶ。

```ruby
open(config)                       # 宣言された initializer + seed から(将来)
open(config, weights: hash)        # 値を直接
open(config, weights_file: path)   # ファイルから(M3a)
```

**大きなモデルの weights を JSON で渡す形は M3a では使わない。** batch で「JSON が
1 step の 65%」と実測したのと同じ問題が、130M パラメータでは桁違いの規模で出る。
checkpoint の restore と同じく、パスを渡して engine が safetensors を読む形にする。
ファイルは共有メモリではないので「コピーだけが境界を渡る」は保たれる。

この時点で Ruby 169 件 / Rust 83 件。

### 15.14 M3a の入口: safetensors からパラメータを読む(2026-09-03)

M3a の出口条件は「safetensors ロード」と「1 ブロックの forward / gradient parity」。
その前者を入れた。

**パラメータの出どころを型にした。** `Weights::Inline(json)` と `Weights::File(path)`。
engine が enum で受け、Ruby は `weights:` と `weights_file:` の 2 キーワードで言う。
呼び出し側が型で分岐する形にはしていない(§15.13 の判断のとおり)。

ファイルの tensor 名は **graph が名付けるとおりの qualified path**(`m.l.weight`)
とする。これは checkpoint が書く名前でもあるので、**ある run が到達したパラメータから
別の run を始められる**。蒸留がまさに要る形である: パラメータだけ持ってきて、
optimizer slot も counter も RNG も持ってこない。resume は今までどおり `restore` で、
そちらは全部持ってくる。テストで両者を並べて固定した。

| 検査 | import | restore |
| --- | --- | --- |
| shape | 一致必須。形が違えば別のパラメータである | 一致必須 |
| dtype | **変換する**。bf16 で公開されたモデルは f32 の run を始めるのに何の問題も無い | 一致必須。resume は同じ run でなければならない |
| 欠け | 拒否。どの path が無いか、名前はどう付けるべきかを言う | 拒否 |
| 余り | 無視。大きなモデルの一部を取り込むのは正当 | 該当なし |

HF 配置の名前(`encoder.layer.0.attention.self.query.weight`)からの読み替えは**入れて
いない**。呼び出し側の仕事とし、エラーメッセージにそう書いてある。マッピングを engine
に持たせるのは、実際に読み替えたいレイアウトが 1 つ以上見えてからにする。

残る M3a: 1 ブロックの forward / gradient parity。これは op が足りない
(`config/ops.yml` に 32、`interp.rs` に 20)。layer_norm / softmax / gelu / sdpa が
要る。§15.12 で保留にした「op の事前解決」は、この作業と同じ波でやるのが自然である。

この時点で Ruby 175 件 / Rust 88 件。

### 15.15 M3a: op を open で解決し、1 ブロックを通す(2026-09-03)

**先に構造を直した。** interp は step ごとに op を文字列 match し、属性を
`serde_json::Map` から引いていた。ここに 16 op 足すのは逆方向なので、`engine/src/op.rs`
を作り、`Program::resolve` が open 時に `Op` enum へ落とすようにした。

得たものは速さより**失敗の時期**である。今まで value_and_grad の中から MLX 例外として
step 1 で出ていたものが、open 時の拒否になった。

| 何が | いつ分かるようになったか |
| --- | --- |
| 語彙に無い op | open。ノード番号と op 名つき |
| 属性が無い / 型が違う | open |
| dropout の p が 0..1 の外 | open(乱数を引く前) |
| 入力の数が合わない | open。`config/ops.yml` の arity と照合 |
| 未計算のノードを読む | open。**interp の `values[id]` が範囲内なのはこの検査があるからである** |
| 存在しない input / parameter を読む | open |
| output が無い | open |

**16 op を実装した。** neg / abs / sqrt / exp / log / gelu / relu / sigmoid / tanh /
softmax / slice / sum / layer_norm / rms_norm / rope / sdpa。`config/ops.yml` の 32 と
engine の解決表が**完全に一致**した(差分ゼロを機械的に確認)。

gelu は erf の厳密形にした。tanh 近似ではない。M3b の parity は reference 実装との
一致を見るので、そこで数値がずれる理由を自分で作らない。

**1 ブロックの gradient を有限差分で検証した**(`test/block_test.rb`)。
layer_norm(bias あり) → q/k/v → sdpa → 残差 → layer_norm → GeGLU → 残差 → mse。
oracle は Python MLX ではなく中心差分にした。Python MLX は Torobi を「同じ考えの別の
実装」と比べるが、中心差分は engine の gradient を**engine 自身の forward**と比べる。
autodiff が一致すべき相手はそちらであり、第 2 のツールチェーンも要らず、構成上
fail closed で、この milestone が問うている誤り(forward は正しく backward が違う op)
をちょうど捕まえる。

実測: 勾配の最大が 0.036、解析値と数値差分の最大乖離が **5.35e-06**。閾値は 1e-4 に
した。勾配が全部ゼロでも通ってしまわないよう、勾配の大きさそのものも assert している。

中心差分が捕まえないのは「forward と backward が同じように間違っている」場合で、
それは Python MLX oracle の仕事であり M3b である。

この時点で Ruby 178 件 / Rust 107 件。

### 15.16 M3b の下ごしらえ: reshape と multi-head(2026-09-03)

M3b(ModernBERT)を DSL で書こうとして、**`reshape` が語彙に無い**ことが分かった。
multi-head attention は [batch, seq, heads*head] を [batch, seq, heads, head] にして
から heads を前に出すので、これが無いと 1 head しか書けない。`transpose` も
`handle: true` になっておらず、`linear` の中からしか使えなかった。

`reshape` を 3 面(`config/ops.yml`、Ruby の形推論、engine)に足した。**-1 は 1 つだけ**
許し、そこに残りが入る。symbolic な batch 次元は -1 にしか入れられないので、symbolic な
入力の reshape は -1 を名指すことを要求し、concrete 部分の一致も検査する。形の間違いを
build 時に言うための検査であって、形式ではない。

`transpose` も handle op にした。

**multi-head ブロックが書けて、勾配が中心差分と一致した**。wqkv 1 本 → split →
reshape で heads を出す → transpose で前に出す → rope(q と k のみ) → sdpa →
transpose で戻す → reshape で畳む → wo。39 ノード、6 パラメータ。§15.15 の
single-head と同じ閾値 1e-4 で通っている。

途中で `test_the_manifest_and_the_ruby_side_agree` が落ちた。この検査は shape rule の
一覧を**テストが手書きで持っていた**ので、`Shape::RULES` として `Shape` 自身に宣言させ、
テストは 2 つの実物を突き合わせる形にした。あわせて「どの op も名指さない rule が
Shape にある」ことも見るようにした。誰も検査していない rule は無いのと同じである。

**残る M3b**: ModernBERT 本体(埋め込み + ブロックの積み重ね + local/global の交替)、
tiny dataset の過学習、memory 予算の実測、そして forward / gradient の parity。
最後の 1 つは Python MLX oracle を要り、この機械にはまだ入っていない(§12 の層 4、
§10)。

この時点で Ruby 179 件 / Rust 109 件。

### 15.17 M3b: ModernBERT が公開 checkpoint と一致し、動いた(2026-09-03)

oracle は Python MLX ではなく **kohagi と公開 checkpoint そのもの**にした(§9.2 が
encoder 系の oracle として kohagi を挙げている)。Python MLX はこの機械に入っておらず、
入れずに済むならその方がよい。

**`Torobi::Models::ModernBERT` を書いた。** 数値を埋め込まず、公開の `config.json` を
読んで組み立てる。パラメータの path は **checkpoint 自身の名前**にした。

cl-nagoya/ruri-v3-130m に対して、宣言と実物が**完全に一致**した:

| | |
| --- | --- |
| 宣言したパラメータ | 116 |
| checkpoint が持つテンソル | 116 |
| 片方にしか無いもの | 0 |
| 形の不一致 | 0 |

これは forward を 1 度も走らせずに得られる構造 parity で、アーキテクチャの間違いの
大半はここで落ちる。layer 0 に attn_norm が無いという reference 自身の非対称も含めて
一致している。

**版付き成果物にした。** `test/oracle/ruri-v3-130m.json` が config とテンソル一覧を
記録し、テストはそれと比べる。checkpoint を持たない機械でも回り、再生成は
`rake oracle` で、checkpoint が無ければ**空を書かずに落ちる**(§12)。

**公開 checkpoint の import 経路を直した。** 公開モデルは「このモデルが student と
呼ばれる」ことを知らないので、テンソルにモデル接頭辞が無い。1 ファイルに全モデルを
qualified path で入れる形(run の checkpoint)とは別に、**モデルごとにファイルを指す**
`pretrained: {model => path}` を足した。蒸留はもともとファイルが 2 つある形なので、
これがその入口でもある。

**実物が動いた**(19 層 / 130M パラメータ / 公開の重み、seq 16、batch 1):

| | |
| --- | --- |
| open | 0.65s、active 529 MB(130M × f32 = 520 MB) |
| forward(`evaluate`) | 0.67s |
| step(forward + backward + 更新) | 0.84s |
| peak / cache | 1904 MB / 1412 MB |

M3b の「memory 予算の実測」はこれが最初の数字である。

**残る M3b**: 数値 parity(kohagi の埋め込みと突き合わせる)と、tiny dataset の
過学習。前者はトークン ID を両者で揃える必要があり、kohagi 側に入口が要るかを次に見る。

この時点で Ruby 185 件 / Rust 109 件。

### 15.18 M3b: 数値 parity が出た(2026-09-03)

**oracle は kohagi にした。** candle、CPU、同じ公開の重み、そして人が既に頼っている
出力。Python MLX を入れずに済み、しかも「同じ考えの別の実装」という §9.2 が求める
比較になっている。

**kohagi は変えていない。** `kohagi/tools/reference` を足しただけで、これは kohagi の
`tools/` の既存の規約(「測る・検証するもの。workspace の外、公開クレートに入らない」)
に沿う。tokenizer の 4 行は public でなかったので**再現し**、公開 API を広げていない。
書き出す前に「この ID は kohagi が実際に埋め込んだものか」をトークン数で照合する。

成果物は token ID とベクトルの両方を持つので、Torobi 側に tokenizer は要らない。

**結果**(cl-nagoya/ruri-v3-130m、mean pooling + L2、f32):

| 入力 | トークン | cos | max\|Δ\| |
| --- | --- | --- | --- |
| 瑠璃も玻璃も照らせば光る | 13 | 0.999999970 | 9.3e-08 |
| 犬も歩けば棒に当たる | 7 | 1.000000006 | 1.1e-07 |
| 長文 | **302** | 0.999999966 | 1.1e-06 |

kohagi 自身の `parity_check.py` が「これだけ近い f32 ベクトル 2 本は 1-cos ≈ 1.2e-7 で
f32 演算が飽和する」と書いている。**その飽和点より下**である。

**302 トークンの例が本題である。** 局所窓は 128 なので、そこを超えて初めて local 層
(19 層中 13 層)が global 層と違うものを見る。ここが合うということは、**層種別に
分けたマスクが正しい**ということである。

実は最初のマスク設計が間違っていた。graph が受け取るマスクを 1 つにしていたので、
128 トークン以下では気付けない。kohagi の実装を読んで `local_attention / 2` の
スライディング窓と分かり、`mask` と `local_mask` の 2 入力に分け、両方を組み立てる
`ModernBERT.masks` を足した。302 トークンの例はそれを踏むために選んである。

**M3b の出口条件のうち「全体の forward parity」は満たした。** gradient の parity は
kohagi が backward を持たないので中心差分が担当する(§15.15)。残るのは tiny dataset
の過学習。

この時点で Ruby 187 件 / Rust 109 件。

### 15.19 トークナイザは持たない。線は config が決める(2026-09-03)

「Torobi がトークナイザを持つべきか」を検討し、**持たない**と決めた。代わりに線を
1 段ずらした。

**線: モデルの `config.json` が決めるものは Torobi が持ち、その上流は持たない。**

持たない理由は 4 つある。

1. **別の成果物に属する。** Torobi が読むのは `config.json`(アーキテクチャ)で、
   トークナイザを決めるのは `tokenizer.json`(別のライフサイクル)。同じモデルで
   トークナイザだけ差し替わることも、その逆もある。
2. **native 依存が 2 本になる。** 導入リスクは既に重い(MLX、105MB の metallib、
   dladdr の配置制約、fork guard)。呼び出し側でできることのために失敗経路を倍に
   するのは割に合わない。
3. **バッチの組み立ては throughput の話で、データを持つ側のもの。** 長さでソート
   するか、バケットに分けるか。kohagi はこれに 200 行かけている。§5A.2 の
   「engine は batch を渡されるのであって取りに行かない」が Ruby 側にも効く線。
4. **蒸留でも要らない。** student と teacher が同じトークナイザなら 1 回引いて両方へ
   渡すだけで、違うなら batch フィールドが 2 本になるだけ。

**代わりに足したもの。** `ModernBERT.batch(config, rows_of_ids, seq:)`。pad token も
局所窓も語彙もすべて `config.json` から来るので、呼び出し側に引かせるのは**手元に
あるものを渡していない**だけだった。

パディング方針が複数ある(最長に合わせる / 固定長 / バケット)という懸念は、
**graph が既に `seq` を固定しているので消える**。長すぎる行は切らずに拒否する:
どちらの端を落とすかはデータ側の判断だからである。

**再現性は所有ではなく記録の問題。** `dataset:` は journal の provenance と全
checkpoint の `run` に verbatim で入る。トークナイザの素性はそこに書く、を規範として
明文化した(必須にはしない。spike には書くことが無く、書かせるべきでもない)。
実際にそこへ届くことをテストで固定した。

この時点で Ruby 191 件 / Rust 109 件。

### 15.20 蒸留データは kohagi が作る。教師の構造も一致した(2026-09-03)

「トークナイズは誰がやるか」の答えを実装に落とした。**kohagi**である。理由は
`§15.19` の線ではなく、この案件固有の事情である: 蒸留データは (query, text, 教師の
スコア) で、**kohagi はトークナイザと教師の両方を持つ唯一の道具**だからである。

`kohagi/tools/dataset` を足した(kohagi 本体も公開 API も不変、`tools/reference` と
同じ形)。`{"query":..,"text":..}` の JSONL を読み、`input_ids` と `teacher` を足して
返す。行の他のフィールドは素通しするので、id やラベルが旅の間に消えない。

**一度きりである。** student はハイパラを変えて何度も回すので、310M の forward を
毎 step 毎 run 引き直すのは同じ答えに何度も払うことになる。教師のスコアは float 1 個。
書く前に「この ID は教師が実際に採点したものか」をトークン数で照合する。

実測(ruri-v3-reranker-310m):

| query | text | teacher |
| --- | --- | --- |
| 自転車置き場を増やしてほしい | 駐輪場の増設要望 | **0.7182** |
| 自転車置き場を増やしてほしい | 製品レビュー | 0.0011 |
| 瑠璃も玻璃も…(ことわざ) | その解説 | 0.0007 |

**教師の構造も検証した。** `ModernBERT.classifier` を足し(`ModernBertForSequenceClassification`:
encoder は `model.` の下、その上に pooled head と分類器)、310M の実物と比べた。

宣言 155、ファイル 156、**差は `classifier.bias` 1 つだけ**で、これは正しい。
`config.json` が `classifier_bias: false` と言っており、HF の `from_pretrained` は
フラグから head を組むのでこのテンソルを読まない。kohagi も同じ理由でフラグに従い、
警告を出す(`rerank::bias` にその判断が書いてある)。**checkpoint と config が食い違う
とき config が勝つ**、で三者が一致した。テストはこの 1 つを名指しで許している。

あわせて `slice` を handle op にした(cls プーリングは位置 0 を取るだけで、それが
書けなかった)。

この時点で Ruby 193 件 / Rust 109 件。

### 15.21 混成の重み供給。蒸留が組めた(2026-09-03)

「Ruby だけで学習できるか」を測っていて穴が 2 つ出た。どちらも fine-tuning の本筋に
あるもので、塞いだ。

**1. 公開の配置が 2 種類ある。** bare encoder(`embeddings.*` が root)と分類器
(`model.*` + `head.*` + `classifier.*`)。kohagi も `contains_tensor("model.embeddings...")`
で見分けている。`classifier(config, seq:, encoder_prefix:)` で選べるようにした。

**2. 新しい head はどのファイルにも無い。** ここが本題である。公開 encoder の上に
分類 head を乗せるのが fine-tuning なので、**encoder はファイルから、head は宣言から**
という混成が要る。

「ファイルに無いものは初期化子から」と暗黙にすると、**名前の打ち間違いが静かに
乱数になる**。そこで `fresh:` に「新しいのはこれ」をパターンで名指させ、名指されて
いない欠けは今までどおり拒否する。拒否のメッセージがその区別を説明する。

```ruby
pretrained: { student: "ruri-130m/model.safetensors" },
fresh: ["student.head.*", "student.classifier.*"]
```

engine に `init.rs` を足した(zeros / ones / normal / kaiming_uniform)。IR は前から
初期化子を宣言していたが、engine は読んでいなかった。**seed から引く**ので、同じ seed と
同じグラフは同じ初期値になる(§11.1 が「parameter 初期化 seed」を明示管理の対象に
挙げている、その実装)。パラメータごとに key を split するので、宣言順を変えても
引く値は変わらない。

**実際に蒸留が回った。** kohagi の tool が出した (ids, 教師スコア) を読み、
ruri-v3-130m の encoder + 新しい head、AdamW で 30 step:

    parameters: 119 (116 from the file, 3 new)
    loss 0.397718 -> 0.128939

**「Ruby だけで学習できるか」への答え。** `tokenizers` gem があれば**できる**。教師も
Torobi の中で回せる(§5A.3 の 2 モデル配線がそのためにある)。ただし測った上で、
この案件では勧めない:

| | batch 8 × seq 128 |
| --- | --- |
| 教師 310M の forward | 0.34s / 1261 MB |
| 学生 130M の step | 0.67s / peak 4074 MB |

オンラインは step あたり 1.5 倍だが、決定的なのは倍率ではなく**回数**である。教師の
答えは run をまたいでも変わらないので、10 回回せばオンラインは同じ数字を 10 回計算
する。固定ペアの蒸留はオフラインが素直で、データ拡張や動的サンプリングを入れる
実験ではオンラインしかない。**どちらも今の Torobi で書ける**。

この時点で Ruby 197 件 / Rust 109 件。

### 15.22 OS を落とした。境界に値オブジェクトを入れた(2026-09-03)

計測中に **OS ごと落ちた**。パニックログは `watchdog timeout: no checkins from
watchdogd in 91 seconds`、つまりシステムが 91 秒応答せずカーネルが自分を終わらせた。

原因を追って、前提が違っていたことが分かった。**この機械は MacBook Air M2 / 16 GB**
である(`hw.memsize` = 17179869184)。§15.17 以降の計測は潤沢なメモリを前提に、
**`Torobi::Memory.limit=` も `Torobi::Runner` も使わずに対話プロセスの中で**回して
いた。安全装置を 2 つ作っておいて、作った本人が使っていなかった。

MLX は unified memory なので、教師 1.24 GB + 学生 1.56 GB + 活性 + cache 1.4 GB が
そのままシステム RAM を食う。

**直したもの 1: 境界に値オブジェクトを入れた。**

バッチは `{shape:, data:}` の Hash で書き、`data` は Float の Array だった。マスクは
これで最悪になる: seq 512 / batch 32 の注意マスクは **1680 万個の Float** で、作った
そばから捨てられる。

`Torobi::TensorData`(bytes + shape + dtype)を足した。burn-rb の同名クラスと同じ
規律で、**演算を持たない**。形を変える・結合するはデバイス側の仕事である。違いは
構築子で、`runs` は「同じ値の連なり」を **Array を一度も作らずに** String の掛け算で
書く。マスクとはまさにそれである。

**直したもの 2: マスクの形が間違っていた。**

パディングは「attend される側」の性質なので、クエリ軸は 1 でよい(kohagi の
`padding_mask` がそうしている)。窓は seq と幅だけで決まりデータに依存しないので、
バッチに 1 枚あればよい。

| | 前 | 後 |
| --- | --- | --- |
| padding | `[batch, 1, seq, seq]` | `[batch, 1, 1, seq]` |
| 窓 | 同上(行ごとに複製) | `[1, 1, seq, seq]` を形ごとに 1 枚、記憶する |

足し算は device 上で 1 回。実測(32 × 512):

| | 時間 | 確保オブジェクト |
| --- | --- | --- |
| 前 | 0.850s | 49,451 |
| 後(初回) | 0.001s | 6,598 |
| 後(2 回目以降) | 0.000s | **321** |

kohagi との数値 parity は 3 例とも**まったく同じ**まま(cos 0.999999970 /
1.000000006 / 0.999999966)。

**直したもの 3: `Runner` に上限を渡せるようにした。**

`Runner.new(..., memory_limit: 3_000_000_000)` が `TOROBI_MEMORY_LIMIT` で子へ渡り、
子は session を開く前に `Torobi::Memory.limit=` を設定する。上限を超えると**機械が
黙る代わりに MLX が例外を上げる**。長い run が専用プロセスに住む理由の大きな部分が
これである(§15.8)。

**この件の教訓**は、道具ではなく使い方にあった。§15.8 で「長時間の学習は専用
プロセスで」と書いておきながら、その後の計測を全部対話プロセスでやっていた。
以後の計測は Runner の子で、上限を掛けて行う。

この時点で Ruby 198 件 / Rust 109 件。

### 15.23 burn-rb を読み直して 3 つ取り入れた(2026-09-03)

`lib/burn/` と `ext/burn/src/` を通して読み、Torobi に無いものを探した。

**取り入れたもの**

1. **「拡張のあらゆる公開関数は net を通る」**(`ext/burn/src/error.rs` の
   `boundary`)。Torobi は session の口と process-global な MLX の口は panic を
   捕まえていたが、**`build_info` と `checkpoint_manifest` は素通しだった**。

   正確に言うと、素通しでもプロセスは落ちない。magnus が `method!` の出口で panic を
   捕まえるからである。ただし magnus が作るのは Ruby の **`fatal`** で、これは
   `rescue` で拾えない。**捕まえる価値は abort を防ぐことではなく、`fatal` を
   `Torobi::SessionPoisoned`(拾えて、判断できて、記録できるもの)に変えること**に
   ある。

   `plainly` を足し、入口を 3 つの口に整理した。

   | 口 | 何のため | 何を足すか |
   | --- | --- | --- |
   | `Session::with_engine` | session の engine を使うもの | session の状態機械(busy / closed / poisoned)、GVL、engine の Runtime |
   | `global` | process-global な MLX(`Torobi::Memory`) | GVL、engine の Runtime |
   | `plainly` | MLX に触れないもの(`build_info`、`checkpoint_manifest`) | 捕まえること、それだけ |

   `closed?` と `poisoned?` の 2 つだけは意図的に外にある。この crate 自身のロックを
   取って値を照合するだけで、engine にも MLX にも届かず、panic しうるものが無い。
   口を通しても closure が増えるだけで安全は増えない。

2. **左辺がスカラーの式**(`lib/burn/scalar.rb`)。`1.0 - x` は損失を紙に書くときの
   形なのに、Ruby は `Float#-` が Handle を知らないので書けなかった。burn-rb と同じく
   `coerce` を実装し、返す `Scalar` は「Ruby が次に送る演算子と組でしか意味を持たない」
   ものとして Handle の下に置いた。5 通り(`1.0 - x` / `x - 1.0` / `2.0 * x` /
   `1.0 / x` / `x / 2.0`)を実物の値で検証した。

3. **例外階層を 1 箇所に木で書く**(`lib/burn/errors.rb`)。Torobi の階層は
   `Busy` / `SessionPoisoned` / `RuntimePoisoned` と育っていたのに、全体像がどこにも
   無かった。あわせて burn-rb が明記していた**「Ctrl-C は Ruby の `Interrupt` のまま
   上げる」**を Torobi でも保証として書き、テストで固めた(`rescue => e` が握り潰す
   形にしてはいけない。止められない学習ループは失敗する学習ループより悪い)。

**取り入れなかったもの、とその理由**

| burn-rb | Torobi | なぜ |
| --- | --- | --- |
| unblock function(`without_interruptible`) | 持たない | burn-rb は学習ループ全体を Rust で回すので要る。Torobi は Ruby が step 単位で駆動するので、Ruby のループ自体が中断点になる(`SESSION_CONCURRENCY_SPEC` §2.1) |
| `stash` / `take_pending`(Ruby 例外を Rust フレーム越しに運ぶ) | 持たない | 計算の中に Ruby の callback が入らない設計(§4)なので、そこで Ruby 例外が起きない |
| 例外クラスを Rust 側で `define_error` | Ruby 側で定義し Rust が引く | 純 Ruby の半分(DSL と IR)が拡張なしで同じ階層を持つ必要がある |
| 拡張が生やすメソッドの `@!method` スタブ | 不要 | burn-rb の `Tensor` は拡張クラスそのもの。Torobi は Ruby の `Session` が公開面で、`Native::Session` は内部 |
| in-process の `Device#probe` | subprocess の `Preflight.probe!` | Torobi の失敗様式は例外ではなく abort なので、同じプロセスで聞けない |
| `Train::Config`(宣言してから launch) | `Session#run` | ループの所有権が逆。§15.2 で決めた |

この時点で Ruby 200 件 / Rust 109 件。

### 15.24 型を 1 つにした。`PackedTensor` を消し、出口をバイト列にした(2026-09-03)

境界の型が 3 つあった。engine の `Tensor`(値)、engine の `PackedTensor`
(バイト列)、Ruby の `TensorData`(バイト列)である。うち `PackedTensor` は
「入る方向に 1 回だけ使われる変換関数が、型の帽子をかぶっているもの」だった。
`Tensor::from_bytes` / `Tensor::as_bytes` に変えて消した。話はこうなる。

> **`Tensor` が境界を渡るもの(バイト列として)であり、engine が扱うもの
> (値として)でもある。`TensorData` は同じ 3 つ組の Ruby 側の名前。**

出口も揃えた。`fetch` / `gradients` / `tapped` は `{shape:, data:}` の Hash では
なく `TensorData` を返す。数値になるのは `to_a` を呼んだときだけで、そこに費用が
見える。

**測ったもの**(ruri-v3-130m、`m.embeddings.tok_embeddings.weight`、
52,428,800 値 = 200MB)

| | RSS | 時間 |
| --- | --- | --- |
| 変更前(Ruby Array を返す) | +600MB | 0.142s |
| 変更後(`TensorData` を返す) | +400MB | 0.101s |
| その `to_a` まで呼んだとき | +490MB | +0.278s |

+400MB は 200MB のコピーが 2 回である。MLX の array から `Vec<f32>` へ、そこから
Ruby の String へ。前者はすぐ解放されるが RSS には残る。3 回目(`Vec<f32>` から
`Vec<u8>`)は `as_bytes` が借用を返すことで消した。`&[f32]` を `&[u8]` として読む
のは bytemuck の `cast_slice` と同じで、u8 に整列の要求が無く f32 に不正なビット列が
無いから成り立つ(依存は足していない)。

**ついでに直したもの**: `weights:`(inline)は JSON なので `TensorData` を渡されたら
そこで数値に展開する。これで `s.fetch(p)` の結果をそのまま次の run の初期値にできる。
inline が小さいもの専用の道であることは変わらない。

`plan.rs` のテストが 1 件、赤いまま残っていた。エラー文言を書き直したときに
assertion を追随させ忘れたもので、この変更とは無関係。文言を直した。

この時点で Ruby 200 件 / Rust 109 + 28 件、kohagi との forward 一致は変わらず。

### 15.25 M3b の出口条件を全部満たした(2026-09-03)

残っていたのは 2 つ、gradient parity(全体)と tiny dataset の過学習。

**1. 全体の gradient parity**(`test/modern_bert_gradient_test.rb`)。block 1 つの
中心差分は §15.15 で済んでいたが、**積み重ねが増やすもの**は別にある。埋め込み表、
global と local の交替、2 つの mask、pooled head。ここで間違っていれば他のどこでも
間違えない。

小さな ModernBERT(hidden 8、3 層、heads 2、`local_attention: 4`、seq 6)を作り、
**全パラメータ**の抜き取り位置で解析勾配と中心差分を比べた。層 0 は global、1 と 2 は
local で、窓が実際に何かを切り落とす大きさにしてある。

**刻み幅は掃いて決めた**。差は h² で落ちる(3e-2 で 4.9e-4、1e-2 で 5.5e-5、5e-3 で
1.4e-5)が、そこから先は 2 回の forward の f32 丸めが効いて再び増える(1e-3 で
1.8e-5)。谷は 3e-3 で、そこでの最大差は **4.7e-6**(最大勾配 0.20)。許容は 1e-4 に
した。

**2. tiny dataset の過学習**を 2 つの大きさで。

小さい方はテストの中(4 行、AdamW 200 step で 0.413280 → 0)。これは「配線が
通っている」ことの証明で、checkpoint が無い環境でも走る。

大きい方が本番である(`bench/overfit.rb`)。**公開 ruri-v3-130m の encoder + 新しい
head**、kohagi が採点した 8 行、seq 24:

    119 parameters, 8 rows, seq 24
    step   0: loss 0.27105618
    step  10: loss 0.00006129
    step  30: loss 0.00006799
    9.01s for 30 steps (0.300s each), peak 3892 MB

損失より意味があるのは行ごとの答えの方である。tap で head の出力を読み、その
sigmoid を教師の点と並べた。

| row | student | teacher | | row | student | teacher |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.9982 | 0.9997 | | 4 | 0.9986 | 0.9802 |
| 1 | 0.0005 | 0.0025 | | 5 | 0.0026 | 0.0007 |
| 2 | 0.9983 | 1.0000 | | 6 | 0.9985 | 0.9968 |
| 3 | 0.0023 | 0.0094 | | 7 | 0.0016 | 0.0133 |

**全行 0.012 以内**。損失が 6e-5 で止まるのは sigmoid の裾であって当てはめの限界では
ない(0.9997 は logit 8 を要求する)。

**書き方も含めて出口条件のうち**。`bench/overfit.rb` は自分を子プロセスとして
Runner で起動し、8GB の cap をかける。§15.22 で OS を落としたのは道具ではなく使い方
だったので、**測定スクリプト自体が正しい使い方の見本**であるべきだと考えた。親は 8 行
である。

途中で tap の名前を間違えた(`student.classifier`)。engine は node 名を model で
名前空間化しないので、正しくは `classifier`。**Runner がそれを exit 70 と journal の
note として報告した**のは、この仕組みが意図どおり動いた例でもある。

| M3b の出口条件 | どこで |
| --- | --- |
| 全体の forward parity | §15.18(kohagi と cos 0.99999997) |
| 全体の gradient parity | ここ(中心差分と 4.7e-6) |
| tiny dataset の過学習 | ここ(小: 0.413 → 0、大: 全行 0.012 以内) |
| memory 予算の実測 | §15.17 / §15.21 / ここ(peak 3892 MB) |

この時点で Ruby 203 件 / Rust 109 + 28 件。

### 15.26 配布 smoke を手作業から `rake smoke` にした(2026-09-03)

§15.2 が「済」と書いた installed-gem smoke は、その時に手で 1 回通したものだった。
M3b までに gemspec も extconf も metallib の置き場所も動いているので、**繰り返せる形**
に直した。

    rake smoke   # gem build -> 専用ディレクトリへ install -> require -> 1 step

`tools/smoke.rb` が中身で、テストしているのは packaging であってライブラリではない。
`spec.files` が `require "torobi"` の行き先を全部並べているか、拡張が `target/` に
残っているものではなく**同梱ソースから**建つか、105MB の metallib が bundle の隣に
入るか(MLX は `dladdr` で探すので隣以外は無い。外すとプロセスが落ちる)。

**bundler は「別を指す」ではなく「環境から外す」必要がある**。RUBYOPT・RUBYLIB・
BUNDLE_* の複数から子に届くので、1 つ残ると checkout が load path に戻る。
`Bundler.with_unbundled_env` で外し、`tools/smoke.rb` 自身も**読み込み元が checkout
なら中止する**。Rake の `sh` に env の Hash を先頭で渡す形は効かない(`sh` は末尾の
Hash を自分のオプションとして取る)ことも、途中で分かった。

通った(`torobi 0.0.1`、metallib 105,160,566 バイトが bundle の隣、1 step で
10.625000 → 1.449985)。ただし**このマシンの cargo キャッシュは温かい**ので、
これが言えるのは packaging についてであって、白紙の環境での MLX ビルド時間ではない。

あわせて §9.1 の表の印を現状に合わせた(G0 から M3b まで ✅、M4 が現在地)。

### 15.27 checkpoint の読み戻しは残す。0.4% だった(2026-09-03)

§15.12 で「実測してから決める」と保留していたもの。`checkpoint::write` は書いた
ものを読み戻してから名前を渡すので、130M ではパラメータ 520MB と AdamW の
モーメント 2 本 (合わせて 1GB) をもう一度読むことになる。

測った (`bench/checkpoint.rb`、ruri-v3-130m、AdamW、seq 32):

| | |
| --- | --- |
| `checkpoint!` | 1.921s (最初)、1.477s (前のものを置き換える場合) |
| `restore` | 0.669s |
| ディスク上 | 1512 MB |

読み戻しの実測値そのものは取れないので `restore` を上界として使った (同じファイルを
読み、同じ検査をし、その上で反映まで行う)。**checkpoint 1 回の 45% 以下**である。

**判断: 残す。** 200 step ごとに checkpoint を取る run で、checkpoint 全体が 0.95%、
読み戻しはそのうち 0.43% 以下でしかない。しかもこの step は batch 1 の 0.780s で
測っており、現実の batch では step の方が重くなるので**割合はさらに下がる**。
0.4% で買えるのは「読み戻せない checkpoint が名前を取ることは無い」という保証で、
これは resume がすべて依存している性質である。

**ノブにもしない。** 0.4% のために付けた off スイッチは、いつか誰かが off にする。
§15.9 で 2 つのノブを入れなかったのと同じ理由による。

### 15.28 M4: 蒸留が完走し、記録が残った(2026-09-03)

出口条件は「固定 dataset / metric / seed での実験が**完走し、記録が残る**こと」。
研究成果ではなくフレームワークの条件である(§9.1 の訂正)。

**組んだもの**

| | |
| --- | --- |
| データ | mteb/ESCIReranking の日本語 split (revision `dc2cfaf`)。train 3383 行 / validation 2864 行、150 クエリずつ |
| 教師 | cl-nagoya/ruri-v3-reranker-310m。全行をあらかじめ採点(25 分) |
| 学生 | cl-nagoya/ruri-v3-130m の encoder + 無い head (`fresh:`)。119 パラメータ |
| 損失 | 学生の logit の sigmoid と教師の点の MSE |
| metric | クエリごとの nDCG@10。ラベルはデータセットのもの |
| 条件 | batch 8 × seq 128、AdamW lr 2e-5、2 epoch = 846 step |

kohagi 側に `tools/pairs` を足した(parquet → pairs.jsonl)。既存の `tools/dataset` が
知らないフィールドをそのまま通す設計だったので、**`query_id` と `relevance` が
行と一緒に最後まで運ばれる**。Torobi はテキストを一度も見ない(§15.19)。

**結果**(19 分 39 秒で完走)

| step | validation loss | nDCG@10 |
| --- | --- | --- |
| 0 | 0.4558 | 0.6437 |
| 150 | 0.0255 | 0.6882 |
| 300 | 0.0239 | 0.7291 |
| **450** | 0.0169 | **0.7680** |
| 600 | 0.0165 | 0.7592 |
| 750 | 0.0135 | 0.7620 |
| 846 | 0.0127 | 0.7560 |

教師自身が 0.7770、学習前の学生(head が乱数)が 0.6437。**最良は step 450 の
0.7680 で、教師の 98.8%** である。130M が 310M の順位付けをほぼ再現した。

**面白いのは後半である。** step 450 以降、損失は下がり続けるのに nDCG は下がる。
教師の**点**により近づきながら**順位**は悪くなっている。蒸留の損失は metric では
ないという教科書どおりの現象だが、それを実際に踏んだのは収穫で、§8 が validation と
`restore` による巻き戻しを窓の一部として持っている理由がこれである。

**記録として残るもの**: journal(858 行。header の provenance、step ごとの span、
validation の observe、checkpoint、閉じた記録)、checkpoint(manifest が
config digest・step 846・optimizer 状態・119 パラメータ・**データセットの
provenance** を持つ)、そして `experiments/records/2026-09-03-esci-jp.json`。

**フレームワークとして分かったこと**

1. **実験は素の Ruby スクリプトで書けた**(§7.3 の予定どおり)。`experiments/`
   に 1 ファイル、graph とループと metric がそのまま読める形で収まる。Experiment
   クラスや sweep の器は要らなかったので、まだ作らない。
2. **検証は 1 パスで取る**。損失と各行のスコアを別々に求めると forward が 2 倍に
   なる。tap は同じ forward が計算したものを報告するので、`evaluate` の戻り値と
   `tapped` を一緒に読めばよい。検証 1 回は 150 step 分の学習の約 1/5 を使う。
3. **seed は 2 つある**。session のもの(fresh な head を引いた種、既定は 0)と、
   スクリプトが持つデータ順の種。metrics.json は両方を書く。

行の 62% は 128 トークンで切られている(ESCI の商品説明は長い)。教師と学生は
同じ ids を見ているので比較は成立しているが、**この数字は seq 128 での数字**である。

この時点で Ruby 203 件 / Rust 109 + 28 件。

### 15.29 観測の窓を 2 つ直す。名前の衝突と、柵を回った試験(2026-09-03)

M4 まで書き切った状態で見直して、2 つ出た。どちらも実在した。

**1. tap の名前がモデル間で衝突していた。** パラメータは `student.head.weight` と
名前空間化されるのに、**node 名はされていなかった**。同じ node 名を持つモデルが
2 つある構成 (student と teacher が同じアーキテクチャ、つまり蒸留の典型形) では:

    {node_names: ["l", "l"]}        # 重複したまま返る
    {tapped: {"l" => [10.0]}}       # b の値。a の 2.0 は黙って消える

`interp::evaluate_tapped` が node 名だけで tap を引き、`Tapped` が node 名で
keyed だったため、**後に走ったモデルが前のものを上書き**していた。教師の中間層を
見ようとした人は、学生の値を教師の値だと思って読むことになる。

qualifier (モデル名、objective は `"objective"`) を通し、`node_names` /
`tap` / `untap` / `taps` / `tapped` のすべてを `student.hidden` の形に揃えた。
パラメータ path と同じ形であり、同じ理由による。

**2. facade テストが柵を回っていて、8 回中 6 回プロセスを落としていた。**
`rust_test:facade` は「runtime が制約の在り処である」ことの証拠として並列で走らせて
いるもので(§15.11)、その証拠自身が落ちていた。

    failed assertion `A command encoder is already encoding to this command buffer'
    process didn't exit successfully (signal: 6, SIGABRT)

原因はテスト専用の `rng_for_test` が `&Array` を返し、**テストが `to_tensor` を
自分のスレッドで呼んでいた**こと。`to_tensor` は array を評価してデバイスから
copy するので、これは MLX への submit である。他のテストの step が飛んでいる最中に
別スレッドから submit すれば、まさにこの runtime が防ぐために在る事故が起きる。

`rng_for_test` が `runtime().execute` を通して host の `Tensor` を返すようにした。
**10 回連続で 0 回**になった (前は 8 回中 6 回)。

製品コードの経路は元から全て柵を通っていたので §15.11 の主張自体は生きているが、
**それを証明するはずのテストが例外だった**。「公開の経路は必ず execute を通り、
呼ぶ側は分類しない」は `#[cfg(test)]` の口にも同じく適用される。

### 15.30 seed を open で渡せるようにした(2026-09-03)

M4 を書いていて詰まったところ。**`Session.open` に `seed:` が無かった**。

run の seed は state が既定 0 で持ち、`adjust(seed:)` で後から動かせる。しかし
**`fresh:` のパラメータは open 時にその seed から引かれる**ので、後から seed を
変えても引き直されない。つまり「seed だけが違う 2 つの run」が作れなかった。
実験が最初に振る軸がこれなので、これは穴である。

`Session.open(..., seed: 0)` を足し、engine の `Session::open_with` と
`TrainState::new` にも通した。open が 1 つの seed を 2 か所に使う
(パラメータの初期値と、step の draw の出発点) ので、**run は graph と
パラメータとこの数だけの関数**になる。

journal の `opened` エントリと provenance にも入れた。checkpoint の manifest は
元から seed を持っていたので、これで記録の 3 か所が揃った。

M4 のスクリプトは順序のシャッフルにだけ seed を使っていたが、今は同じ数を
`open(seed:)` にも渡している。

### 15.31 `Runner#progress` は位置を覚える(2026-09-03)

再レビューで出た 1 件。`progress` は呼ぶたびに `File.readlines` で journal を
全部読んでいた。**繰り返し呼ばれるもの**なので、これは向きが逆である。

    親が 5,000 step の run を 1 step ごとに見るとき
    位置を覚える:  0.098s (5,000 回の合計)
    毎回全部読む:  2.474s (同じ回数、最終サイズで)

`Reading` を足した。読んだ位置と kind ごとの最後のエントリを持ち、2 回目からは
**追記された分だけ**前へ読む。journal は追記しかされないので、これで足りる。
短くなっていたら別の journal なので読み直す。改行の来ていない最終行は次回まで
持ち越す (flush は entry 単位だが、poll がその隙間に落ちることはある)。

**末尾から seek する案は採らなかった。** 一度も読んでいないファイルを 1 回読む
ときの手であって、監視の形ではない。ブロック境界で切れた行の扱いも要らない。

**初回だけは上がる** (10 万行の journal に後から attach したとき 16ms → 130ms)。
前から読む以上、「最後の span はどれか」はその後ろを全部見るまで決まらないからで、
後ろから読んで最初の一致で止めていた従来との差がそのまま出る。ただしこれは
1 回きりで、しかも**親が起動した run では最初の呼び出し時点の journal は空**なので、
その経路では 0 である。

途中、正規表現で kind だけ先読みして parse を遅らせる案を試した (130ms → 64ms) が
外した。**journal の行の書式を知っている場所が 2 つに増える**割に、買えるのは
1 回きりの数十 ms でしかない。

### 15.32 変わらないものは engine に聞かない(2026-09-03)

再レビューの 🟡 2 と 🟡 3。

**1. step 中に読めないものがあった。** 実測 (別スレッドが span 中):

    {step: "ok", loss: "ok", parameter_paths: "Busy",
     input_names: "Busy", node_names: "Busy", trainable: "Busy"}

`Snapshot` は「見ることは仕えることではない」ために step / loss / lr / seed を
持っているのに、**open 以降変わらない 3 つが step 中は読めない**。監視スレッドは
名前を事前に確保しておく必要があり、それはこの設計が避けたかったものである。

拡張に `Names` (parameters / inputs / nodes) を足し、open で 1 度取って以後そこから
答えるようにした。lock も claim も要らない。

    {step: "ok", loss: "ok", parameter_paths: "ok",
     input_names: "ok", node_names: "ok", trainable: "Busy"}

**`trainable` は残す。** freeze が動かすので**状態**であり、状態は engine のもの
である。この線が引けているかは close で見える: 名前は close 後も答え、
`trainable` は `SessionClosed` になる。テストにした。

途中で `trainable` をタイトループで poll するテストを書いたら、**span 側が Busy で
落ちた**。claim は 1 つなので、監視が奪えば学習が止まる。「1 session は 1 つの
会話」の実演であり、テストの形が間違っていた (レースで証明するものではない)。

**2. `Plan` を組んでから埋めるのをやめた。** `input_names` / `node_names` を空で
構築してから代入していた。`Plan` は「最初の step までに全部確定しているもの」を
名乗る型なので、その不変条件を作る関数の中に成り立たない瞬間があるのは筋が悪い。
自由関数にして、`Self { .. }` を 1 回で組む形にした。

### 15.33 確認事項 3 件: 1 つ直し、2 つ直さない理由を書いた(2026-09-03)

**4. 既定値が 2 か所にある → 名前を付けて、どちらが契約か書いた。**

Ruby の `DEFAULT_OPTIMIZER` と、engine の `Session::open` が使う
`OptimizerConfig::Sgd { lr: 0.1 }`。片方を変えても壊れないのは、**Ruby が engine の
既定を一度も読まないから**である (常に rule と seed を明示して渡す)。engine 側の
既定が効くのは CLI とテストだけ。

消すには engine の `Session::open` を無くして呼び出し 13 か所を書き換えることに
なるが、それは「テストの便利」を「公開 API の便利」と取り違えた場合の直し方で、
実害はここには無い。**`Session::SPIKE` として名前を付け、「これは CLI とテストの
もので、言語をまたいだ 1 つの契約ではない」と両側に書いた**。誤解が問題であって
重複が問題ではないので、直したのは誤解の方である。

**5. `engine/src/session.rs` を core と facade に割る → 割らない。**

facade の規則は「公開の経路は必ず `runtime().execute` を通る」で、ファイルを
端から端まで見ないと確認できない。これは本当である。しかし `SessionCore` の
4 フィールド (plan / state / taps / tapped) は**同じモジュールだから private で
いられる**。割ると `rng_for_test` が触る `state` だけでも `pub(super)` になり、
以後 facade が内部を触るたびに広がる。**カプセル化を弱めてファイルの境界を買う**
取引になるので、しない。製品コード 708 行のうち facade の impl は連続した 1 ブロック
で、規則はそこを読めば足りる。

**6. `lib/torobi/session.rb` (496 行) を 3 群に割る → 割らない。**

数えると**コメント 244 行・空行 45 行に対しコード 220 行**である。長いのは説明で
あって手続きではない。`Session` は「engine との 1 つの会話」という 1 つの責務で、
module に切り出すと 1 つのオブジェクトの振る舞いがファイルをまたぐ。コードが
倍になったら (窓の操作がもう 5 つ増えるなど) 再考する。

### 15.34 tech-ruri-data 型の学習を検討して、3 つ出た(2026-09-03)

`~/git/tech-ruri-data` は sentence-transformers で ruri-v3-130m を検索モデルに
fine-tune している (`CachedMultipleNegativesRankingLoss`、mean pooling、
prefix 込み、hard negatives)。同じことが Torobi で書けるかを実際に組んで確かめた。

**書ける。** 対照学習の損失は既存の語彙だけで書けた。engine の変更は要らない。

    scores  = matmul(q, dᵀ) * scale        # 全クエリ × 全文書
    matched = sum(q * d, axis: -1) * scale # 対応する対だけ
    loss    = mean(log(sum(exp(scores), axis: -1)) - matched)

小さな ModernBERT で 6 対を学習させ、**6 対すべてが自分の文書に最も近くなった**
(loss 0.045 → 0)。クエリと文書は 1 つの batch に積んで**同じパラメータを 1 回
通す** (`[2N, seq]` → `[2, N, H]` に reshape して割る) ので、モデルを 2 回適用する
必要は無い。

**出たもの 1: reduce の shape 規則のバグ。** `sum` / `mean` が **symbolic な batch
次元を落としていた** (`[nil, 8, 16]` を axes [1] で畳むと `[16]`)。`filter_map` が
「畳んだ軸」の nil と「batch が symbolic」の nil を区別していなかった。**mean
pooling の分類器はこれで組み立てられなかった** (`matmul needs rank >= 2`)。
ruri のリランカーは cls pooling なので今まで踏んでいない。

**出たもの 2: batch を具体化する口が要る。** `slice` は symbolic 次元を意図的に
拒否する。対照学習の負例は**同じ batch の他の行**なので、行の間で切る損失は batch
の大きさを知らないと書けない。`ModernBERT.encode(rows:)` を足した (既定は今まで
どおり symbolic)。graph が batch サイズを持つのは `seq` と同じ譲歩である。

**出たもの 3 (これが重い): `Memory.limit=` は上限ではない。** 実測:

| | |
| --- | --- |
| 67 MB の limit の下で | peak 336 MB が完走 |
| 9 GB の limit の下で | peak 14,496 MB が完走 (1 step 41.8s、通常 3s) |

MLX はこれを cache への圧力として読むので、**上限を超えても拒否せず、遅くなって
進む**。`Runner` の LIMIT_VARIABLE は「cap が machine の停止を子が報告できる例外に
変える」と書いていたが、**これは誤りだった**。§15.22 で OS を落として以来、この
安全策に寄りかかって測ってきたので、訂正が要る。

**天井は Ruby 側に置いた。** `Policies::MemoryGuard` が step の間に読み、超えたら
止める。limit は依然として有用 (早めに回収する、遅くなるので兆候が見える) が、
**天井は別に要る**。両方を設定する。

**読むのは peak であって active ではない。** 最初 `active` (いま保持している量) で
書いたが、それでは足りない。step の間に保持しているのはパラメータと optimizer で、
**step の途中に通る量はその数倍**である。小さなモデルで実測すると
`active 101 MB` に対し `peak 369 MB`。200 MB の天井を置くと、active を読む
ガードは一度も発火せず、peak を読むガードは step 1 で止まる。seq 512 × 8 対の
14.5 GB も、保持量では見えなかった。

**step の途中では止められない。** step の中で Ruby は動かないので、発火は
超過した後の最初の hook になる。「その形が載るか」は 1 step 走らせて peak を読む
(`bench/overfit.rb` の形) のが答えであって、ガードの仕事ではない。

**残る差**は 3 つで、いずれも書けないのではなく無いもの:

| tech-ruri-data | Torobi |
| --- | --- |
| `CachedMultipleNegativesRankingLoss` (GradCache) | 無い。batch は載る大きさまで |
| gradient accumulation | 無い。step は forward+backward+update で 1 つ |
| 学習結果を HF/sentence-transformers 形式で書き出す | 無い (パラメータ名は一致しているので、prefix を外して safetensors を書くだけ) |

**この機械で載る大きさ** (ruri-v3-130m、pair あたり 2 テキスト、AdamW):

| | 1 step | peak |
| --- | --- | --- |
| seq 128 × 8 対 (16 テキスト) | 3.16s | 5,115 MB |
| seq 256 × 8 対 | 3.89s | 8,244 MB |
| seq 512 × 4 対 (8 テキスト) | 2.81s | 8,791 MB |
| seq 512 × 8 対 | 41.83s | 14,496 MB (16GB 機では実質不可) |

tech-ruri-data は 512 トークン・batch 8・negatives 2〜6 なので、**GradCache 無しで
そこには届かない**。届く形は seq 256 で 8 対、あるいは seq 512 で 4 対まで。

### 15.35 勾配の累積。GradCache の足りない半分(2026-09-03)

§15.34 で「tech-ruri-data の条件 (1 更新あたり 8,192 テキスト) は GradCache でしか
成立しない」と分かり、Torobi に足りないのは**その 1 箇所だけ**だった。足した。

    s.accumulate(batch)   # forward + backward、勾配を足すだけ。optimizer は動かない
    s.apply!              # 溜めた勾配で 1 回更新し、損失の平均を返す
    s.accumulated         # 待っている部分の数
    s.discard             # 捨てる

**和の勾配は勾配の和**なので、部分に分けて累積してから 1 回進むことは、まとめて
1 step 進むことと一致する。SGD で検証した (AdamW は正規化するので差が見えない。
そのため試験は SGD で書いてある)。

**重み付けはしない。** 損失が行の平均なら、各部分は持っている行の割合だけ重みを
持つ。engine は渡されたものを足すだけで、その平均が何の平均だったかは知らない。
知らないものを推測させない方が、後で驚かない。

**待っているものがあるときに拒否するもの 2 つ。**

| | なぜ |
| --- | --- |
| `freeze!` / `unfreeze!` | argnums が動くと、溜めた勾配が何のためのものか変わる |
| `checkpoint!` | checkpoint は run の完全な記録であり、待っている勾配は入らない。復元すると batch を半分落とした run になる |

`restore` は逆に**黙って捨てる**。batch がおかしくなったときに戻るのが restore の
役目なので、そこで拒否しても仕方がない。

**これで GradCache は Ruby だけで書ける。** 残りの 2 つは既にある:

| GradCache の要素 | どう書くか |
| --- | --- |
| 勾配なしの forward で埋め込みを溜める | `evaluate` + `tap(stat: :full)` |
| 埋め込みへの損失と dL/de | 埋め込みは [N, H] と小さいので Ruby 側、または埋め込みをパラメータにした小さな graph |
| cotangent を種にした逆伝播 | 目的関数を `sum(embeddings * cotangent)` にする (cotangent は batch field)。その勾配が VJP そのもの |
| 部分ごとの勾配を足して 1 回進む | **ここ** |

**成立条件**: 2 回の forward が一致する必要があるので、乱数を引く op がグラフに
あってはならない。ModernBERT のグラフには dropout が無い。

この時点で Ruby 216 件 / Rust 114 + 33 件。

### 15.36 損失を「渡されたもの」で微分する(2026-09-03)

GradCache を Ruby と engine のどちらに置くかを検討し、**3 つに割った**。

| 部分 | どちら | なぜ |
| --- | --- | --- |
| batch の分割と部分の重み付け | Ruby | データと判断は Ruby の側 (§5A.2 / §7.3)。どう割るかは損失次第 |
| encoder の 2 回の pass | engine が実行、Ruby が駆動 | `evaluate` + tap と `accumulate` で既にある |
| 埋め込みに対する損失と dL/de | **engine に口を足した** | GPU の計算であり、GradCache の定義そのもの |

3 つ目は今日の時点でも書けた。埋め込みを「パラメータ」にしたモデルを作り、
空の batch で `gradients` を呼べば dL/de が返る。**動くが、説明の要る形**である:
入力の無いモデル、パラメータでないものがパラメータ、`put` が毎 step journal に
digest を 2 行書き、`checkpoint!` すれば「先週の埋め込み」が 50MB のパラメータと
して保存される。誰もやらないとしても、誤りを誘う形は口の方を直すべきである。

    grads = loss_session.field_gradients(batch, of: %i[queries documents])

`executor::differentiate_fields` は `value_and_grad_with_argnums` の argnums を
パラメータではなく**指定された batch field** に向ける。パラメータは動かず、
微分もされない。乱数も引かない (`evaluate` と同じ理由: これは値として読むもので、
draw を入れるとその 1 標本になる)。

**GradCache 以外にも使える**。入力への寄与の可視化、敵対的入力、「どこかで計算した
値に対する損失」一般。名前を `input_gradients` ではなく `field_gradients` にしたのは、
Torobi の入力が batch field だからで、モデルへの入力一般ではないことを言っている。

境界の往復は理由にならない。sub-batch 32 テキストで埋め込み 98KB・cotangent 98KB、
8,192 テキストの 1 更新でも往復 50MB に対し、その step の計算は 30 分規模である。

この時点で Ruby 220 件 / Rust 116 + 35 件。

### 15.37 GradCache が書けた。新しい機構は無い(2026-09-03)

`Torobi::GradCache` を Ruby で書いた。**engine には何も足していない** (§15.35 の
`accumulate` と §15.36 の `field_gradients` で足りた)。中身は既存の 4 つを
アルゴリズムの順に並べただけである。

1. `evaluate` + tap = **何も残さない forward**
2. `field_gradients` = dL/d(表現)
3. 目的関数 `sum(表現 * seed)` = **seed を種にした逆伝播** (その勾配が
   ヤコビアンと seed の積、すなわち VJP そのもの)
4. `accumulate` / `apply!` = 部分を足して 1 回進む

**検証は近似ではなく等式**である。連鎖律を書き下しただけなので、まとめて 1 step
したものと一致しなければならない。小さな対照学習で、損失もパラメータも f32 の
丸め (1e-5) の範囲で**一致した**。分け方 (6 分割 / 3 分割 / 1 つ) を変えても
同じ場所に着く。

**途中で 2 つ分かった。**

**1. 最初の pass の seed は `[1, 1]` の 0 でよい。** broadcast するので、
GradCache は表現の幅も部分の行数も知らずに済む。graph 側は seed を
`[nil, nil]` と宣言する、というのが契約になった。

**2. 損失グラフが open できなかった。** パラメータが 1 つも無いので
「nothing to train」で拒否される。埋め込みをパラメータにする回避策は §15.36 で
やめたばかりなので、**意図を宣言できるようにした**。

    GraphConfig.new(models: { m: scores }, train: [])

`train: []` は「読むために開くグラフ」であり、evaluate と `field_gradients` は
できて step はできない (`this session trains nothing`)。**モデルを名指したのに
その中に学習可能なパラメータが無い**場合は今までどおり open 時に拒否する。
区別は「言ったかどうか」であって、後者は §15.15 が言う「step 1 ではなく open で
落ちる」を保っている。

この時点で Ruby 225 件 / Rust 117 + 35 件。

### 15.38 ext/ のレビュー。傷 2 つと歪み 3 つ(2026-09-03)

拡張を通しで読み直した。

**今日の編集が残した傷 2 つ。** `accumulate` の doc が `evaluate` のものを取り込み、
**「勾配を計算せず、何も動かさない」と書かれた関数が勾配を計算して状態を動かして
いた**(本来の持ち主の `evaluate` は doc が空になっていた)。`tensor_to_ruby` の
1 行目は PackedTensor を消す前の説明のままだった。どちらも挿入と削除の巻き添えで、
このファイルの価値は「どの口が何を足すか」が書いてあることなので、他所より害が
大きい。

**歪み 3 つ。**

| | 直し方 |
| --- | --- |
| `put` が 1 つのテンソルを読むために Ruby の Hash を作って `read_batch` に通していた | `read_tensor(ruby, name, triple)` を抽出。`read_batch` も `put` もこれを呼ぶ |
| 「名前つきテンソルの列を Ruby へ」が 3 箇所 (`tapped` / `gradients` / `field_gradients`) | `tensors_to_ruby` に畳んだ。出口の形を変えるとき 1 箇所 |
| `close` だけが `Slot` を直接操作していた (`try_lock` → `matches!` → `mem::replace` の再実装) | `take_leaving(next)` に集め、`take` と `take_to_close` がその上に乗る。**変種が増えたときコンパイラが見る場所が 1 つ** |

**黙る既定値をやめた。** `Names::of` と `Snapshot::of` は `unwrap_or_default` /
`unwrap_or(0)` を使っていた。open 直後なので失敗しえないのだが、**起こりえないものが
静かに空配列や step 0 になる**のは、答えと区別のつかない嘘である。`expect` にした。

`gvl.rs` は触っていない。unsafe が 1 ファイルに閉じ、`RB_NOGVL_INTR_FAIL` を選んだ
理由も UBF を持たない理由も書いてあるので、読み直しても直すところが無かった。

### 15.39 どの mlx-rs か。名前が 3 つある(2026-09-03)

「mlx-rs が紛らわしい」という指摘を受けて調べた。**紛らわしいのは事実で、
原因は crate のメタデータが嘘をついていること**だった。

| | 何か | どこ |
| --- | --- | --- |
| mlx-rs (上流) | 非公式の Rust binding。crates.io が出しているのはこれ (0.25.3)。**Torobi はこれを使っていない** | `oxiglade/mlx-rs` (旧 `oxideai/mlx-rs`。改称で旧 URL はリダイレクトするが、crates.io も OminiX も旧名を印字したまま) |
| OminiX-MLX | **同じリポジトリの続き**。履歴は mlx-rs 自身のもの (534 コミット、最古が `init commit`、302 が上流の主著者) で、2026-01-25 の `753d289 Move original mlx-rs components into mlx-rs directory` でサブディレクトリへ移されただけ。**Torobi が build するのはこれ**、1 コミットに固定 | `OminiX-ai/OminiX-MLX` の `mlx-rs/` |
| mlx-c | MLX の C API。`mlx-sys` の submodule | `ml-explore/mlx-c` |
| MLX | 本体。ここでは build せず、prebuilt を落としてくる | `ml-explore/mlx` |

**「crates.io のものと同じか」への答えは「出自は同じ、いまも近づけている、
ただし同一ではない」。** 上流の PR (#289, #305, #311, #313, #314, #321, #323) が
履歴に入っており、`b6c36f3 remove duplicate gather_mm and Float64 pattern after
upstream rebase` が示すとおり rebase で追随している。一方 OminiX 側の作者による
コミットが `mlx-rs/` に 12 個あり、**そのうち 1 つが Torobi がこの fork を使う
理由そのもの** (`100f155 Auto-download pre-built MLX when Xcode is unavailable`)。
他に `try_as_slice` / `contiguous` の contiguity 検査 (engine が `contiguous` を
呼ぶ)、safetensors の Float64、deployment target の上書きなど。**版番号は比較
できない** (fork は OminiX-API に合わせて 1.0.0 へ振り直し、いまは 1.2.0。
crates.io は独自の 0.x 系)。意味を持つ版は `Cargo.lock` のコミットだけである。

**どちらが上流かは GitHub の API が決着させた。** `oxiglade/mlx-rs` は
fork ではなく (parent 無し)、作成が 2023-12-23 で star も docs も持つ元本。
crates.io の owner (minghuaw / dcvz) は両方の履歴の主著者でもある。一方
`OminiX-ai/OminiX-MLX` も **fork ではなく** (parent 無し)、作成は 2026-01-26 —
自身の履歴にある `753d289 Move original mlx-rs components into mlx-rs directory`
(2026-01-25) の**翌日**である。fork ボタンではなく、構成を変えた clone を新しい
リポジトリとして push した形。

**これが紛らわしさの正体である。派生は git の中では実在し、GitHub からは
見えない。** 親リンクも fork バナーも無く、crate のメタデータは第三の URL を
指している。クリックできるもので分かるものは 1 つも無く、git の履歴と
`Cargo.lock` だけが答えを持っている。

**メタデータが上流を指している。** OminiX の workspace は上流の
`repository = "https://github.com/oxideai/mlx-rs"` をそのまま持っているので、
`cargo tree` も docs.rs も**コンパイルされたものではない方**へ導く。真実は
`engine/Cargo.toml` と `Cargo.lock` にしかない。両方に「どれなのか」を書いた。

**ライセンスは全部 permissive で、今は何も同梱しなくてよい。**

| | |
| --- | --- |
| Torobi | MIT |
| OminiX-MLX (mlx-rs / mlx-sys) | MIT または Apache-2.0 |
| mlx-c | MIT (ml-explore) |
| MLX | MIT (ml-explore) |

gem が持つのは `spec.files` の中身 (Ruby、engine の Rust、manifest 2 つ、docs)
だけで、**MLX の行は 1 行も入っていない**。cargo が install 時に fork を、
mlx-sys が prebuilt を、それぞれの配布元から取ってくる。Torobi は指しているだけで
配ってはいない。

**ただし 1 つの判断でそれが変わる。** 配布の形 (§11.4) が **platform gem**
(コンパイル済み) になると、package の中に MLX のバイナリと 105MB の metallib が
入るので、Torobi は再配布者になる。そのとき必要になるもの (MLX と mlx-c の MIT
表示、OminiX-MLX の表示、README での明示) を `docs/vendoring.md` に列挙した。
**後で気付くのではなく、判断のときに視野に入っているように**書いてある。

### 15.40 取ってくるものを自分で確かめる。作る側の下ごしらえも(2026-09-03)

「prebuilt を検証なしで取ってくるのは良くない、CI か専用リポジトリでビルドすべき」
という指摘から。**A (検証) を入れ、B (自前ビルド) の中身を用意した。**

**先に 1 つ訂正した。** 「B ができれば A は不要」ではない。B は誰が作るかの話で、
A は取ってきたものを確かめて cargo に渡す仕掛けである。自前 release を作っても、
Torobi 側にそれを指す口が無ければ届かない。**A は B の前提**である。

**A: `lib/torobi/mlx_prebuilt.rb`。** mlx-sys は誰も指定しなければ自分で
`curl -L -f` して、TLS 以外の検査をせずにリンクする。それを先回りして、

1. streaming で落とし (open-uri は本体を Tempfile に丸ごと落としてから渡すので、
   40MB を二重に書くうえ進捗も出せない。`Net::HTTP` にした。リダイレクトは
   https のみ 5 hop まで)
2. **記録した SHA-256 と照合し**、違えば何も置かずに断り
3. `~/.cache/torobi/` に展開して、`MLX_PREBUILT_PATH` で cargo に渡す

`extconf.rb` は生成された Makefile に `export` を書く (make が cargo を起動する
ときには extconf のプロセスは終わっているため)。Rakefile は engine 側のビルド用に
同じものを使う。**拡張と engine で 1 つの検証済みコピーを共有する**。

digest は release ページの値を写したのではなく、**自分で 40MB を落として計算し**、
GitHub が公表している値と一致することを確かめた
(`8be50f29…c77aed5`)。

検証は 3 つ: 壊した archive を断ること、正しいものを受け入れること、そして
**まっさらな target ディレクトリでビルドしてダウンロードが 1 回も走らないこと**
(build.rs が第 1 分岐を取った証拠)。installed-gem smoke も 31 秒で通った。

**B: `~/git/mlx-prebuilt/` に用意した** (作成と push は未実施)。`build.sh` +
GitHub Actions + README + ライセンス表示。版は自由に選べるものではない:
mlx-c が `FetchContent` で MLX を固定しているので、その組でなければ実体が
別物になる。**どの組が正しいかはこの時点で読み違えていた** (§15.41)。

B の runner には Metal toolchain が要る (§ 直前の調査)。CI で 1 度も走らせて
いないので、README にそう書いた。

### 15.41 自前ビルドに切り替えた。版の読み違いも直した(2026-09-03)

`takahashim/mlx-prebuilt` の最初のビルドが通り、Torobi の参照先を差し替えた。
**取ってくる先が他人のリリースではなくなった**のが本題だが、その過程で自分の
読み違いが 1 つ出たので、そちらから書く。

**訂正: ヘッダが期待しているのは MLX ではなく mlx-c である。** §15.40 で
「ヘッダは v0.32.0 前提、リンクしているのは 0.30.1」と書いたが、誤り。
bindgen が読むのは **mlx-c のヘッダ**で、OminiX の取り込み版は上流の `v0.4.1` と
**1 行しか違わない**:

    -    GIT_TAG v0.30.1)
    +    GIT_TAG v0.32.0)

`mlx/c/ops.h` は完全に同一。この行はソースからビルドする経路でどの MLX を
落とすかにしか効かない。したがって **mlx-c v0.4.1 + MLX v0.30.1 は上流が対で
タグ付けした組**であり、バインディングと整合する。非対称なのはむしろ OminiX の
from-source 経路 (0.30.1 向けに書かれた mlx-c の下に 0.32.0 を置く) の方だった。

最初のリリースが `mlx v0.30.1` と名乗ったのを見て気付いた。**MANIFEST を書く
ようにしておいたから気付けた**のであって、そうでなければ `strings` で読む生活が
続いていた。

**切り替えの結果**

| | |
| --- | --- |
| 取得元 | `takahashim/mlx-prebuilt` の `v0.4.1.0` |
| 中身 | mlx-c v0.4.1 / MLX v0.30.1 / macOS 15.7.7 / Xcode 16.4 で 2026-09-03 にビルド |
| 検証 | digest 照合を通過。アーカイブ内の `SHA256SUMS` も 4 ファイルすべて OK |
| 同梱 | `LICENSE.mlx` (Apple) と `LICENSE.mlx-c` (ml-explore) がビルド時にソースから複写されて入っている |

mlx-sys のビルド生成物を消してから全部やり直し、**Ruby 225 件 / Rust 117 + 35 件 /
engine:check / kohagi との forward 一致**、すべて変化なしで通った。別のマシンで
別の Xcode がビルドした MLX でも、閉形式との差は `2.84e-08` のまま。

### 15.42 crates.io の mlx-rs で prebuilt を使えるか。使える(2026-09-03)

「fork を避けて crates.io の mlx-rs を使いつつ、prebuilt を使えないか」という問い。
**使える。機構は上流に既にあり、試して確かめた。** 止まるのは版の組み合わせで、
それは設計ではなく数字である。

**3 つが噛み合う。**

1. **mlx-c 自身に口がある**:
   `if(MLX_C_USE_SYSTEM_MLX) find_package(MLX REQUIRED) else() FetchContent(...)`。
   前者なら **MLX は取得もビルドもされない**
2. **MLX は find_package できる形を install する** (`MLXTargets.cmake` /
   `MLXConfig.cmake` を `share/cmake/MLX` へ)
3. **`cmake` クレートは `CMAKE_TOOLCHAIN_FILE` を環境変数から読む**
   (`cmake-0.1.58/src/lib.rs:450`)。**上流に手を入れずに** cmake へ変数を
   注入できる。いま `MLX_PREBUILT_PATH` を渡しているのと同じ形

**試した。** crates.io の `mlx-rs = "0.25"` を無改造で、toolchain file に
`MLX_C_USE_SYSTEM_MLX=ON` と `CMAKE_PREFIX_PATH` を書いて。**`metal` は両クレートの
既定 feature なので有効なまま**で、それでも **MLX は 1 行もビルドされなかった**。
configure を抜け、fetch を飛ばし、mlx-c の C++ をこちらの MLX に対して
コンパイルする段まで進んだ。**Metal toolchain は一度も要求されていない。**

止まったのはここ:

    mlx-prefix/include/mlx/fast.h:52:  std::optional<array> mask_arr = {},
    CMakeFiles/mlxc.dir/mlx/c/fast.cpp.o] Error 1

`mlx-sys 0.2.0` が抱える mlx-c は **MLX v0.25.1** 向けに書かれており、そこへ
v0.30.1 のヘッダを渡したための不一致である。

**したがって今日の代価は「MLX を 5 マイナー版戻すこと」**である。アーカイブの中身も
4 ファイルではなく install tree (lib / include / share/cmake/MLX) に変わる。

**いまは移らない。** 公開クレートを得る代わりに MLX を 5 版戻すのは割に合わない。
ただし**出口は実在し、費用が数字になった**。上流が新しい mlx-c に対して release
すれば代価は消える (上流の `main` は既に MLX v0.32.2 を pin している)。

### 15.43 pin を data にして、書き換えを rake に渡した(2026-09-03)

アーカイブを新しいリリースへ移す作業が、**機械が書くべき値を人手でコードに写す**形に
なっていた (URL・digest・版の 5 つ)。digest はビルドごとに変わる値で、写し間違えても
気付くのは後である。

**値を `lib/torobi/mlx_prebuilt.json` に出した。** コードは読むだけになり、書くのは
`rake mlx:pin` である。

    rake mlx:pin          # そのリポジトリが最後に出したもの
    rake mlx:pin[v0.4.2]  # 名前で指定

やることは 4 つ。GitHub API でリリースを引き、`.tar.gz` の asset と **GitHub が
計算した digest** を取り、json に書き、**インストールと同じ経路で取得する**。
digest は信じるのではなく、落としたバイトに対して照合される。違えば何も置かず、
pin も元のままである。

**そこで止める。** pin を信頼に足るものにするのは*それに対するテスト*であって、
それは `rake` と commit の仕事である。タスクはそう出力して終わる。

**アーカイブの形を知る役は 1 か所に集めた。** 最初 rake タスク側で `MANIFEST.txt` の
場所を計算していたが、それは「アーカイブの形」の知識であって、`libraries` を探索に
した判断と同じ理由で `MlxPrebuilt.manifest` に寄せた。

検証したもの: 同じリリースに対して 2 回走らせて `unchanged` と出ること、manifest から
版が読めること (`mlx-c v0.4.1` / `mlx v0.30.1`)、**digest を 0 で埋めると拒否される**
こと (expected と received を並べて出す)。gemspec も `.json` を含むようにした。

### 15.44 書き出しのレビュー。「無変換で載る」に実装が届いていなかった(2026-09-04)

HF 形式の書き出しをレビューし、8 点のうち 🔴 2 件と 🟡 5 件を直した。engine 側は
入れる場所も作法も合っていた (runtime を通り、reinterpret ではなく `as_dtype` で
f32 にし、書く前に eval し、知らないモデル名を候補付きで拒否する)。問題は Ruby 側の
**主張と実装の差**だった。

**🔴 1. ファイルが足りなかった。** doc と §14 は「無変換で載る」と言っていたが、
公開 ruri-v3-130m が 13 ファイル持つのに対し書き出しは 4 つ。**tokenizer が無いと
`SentenceTransformer(dir)` は Transformer モジュールを組めない**ので、載らない。

直し方は「書く」ではなく「**引き継ぐ**」にした。fine-tune は公開 checkpoint から
始まり、重み以外はその結果についても真である (tokenizer、語彙、系列長、pooling の
設定)。`export_model!(dir, from: "ruri-v3-130m")` が元から複写する。複写しないものは
明示した: `pytorch_model.bin` (学習前の重み。一緒に運ぶと嘘になる) と `README.md`
(もはやそのモデルではない)。

**🔴 2. `__metadata__` が null だった。** 公開ファイルは `{"format": "pt"}` を持つ。
transformers はこれを読み、名前の付かない format を拒否する。**ここでは通り他人の
マシンで落ちる**種類の差で、`save_safetensors` の第 2 引数に渡すだけだった。

**🟡 3. metadata を発明していた。** 公開の pooling 設定には `include_prompt` があり、
ruri では prefix を平均に含めるかを決める。書き出しはこのキーを知らないので落として
いた。**元の設定を土台にして、頼まれた分だけ上書きする**形にした。知らないキーが
生き残る。

**🟡 4. `pooling_dim` を信じていた。** 間違っていても黙って通り、形の違う pooling 層に
なる。書き出したテンソルの末尾次元と突き合わせて拒否するようにした。

**🟡 5. モデル名を provenance から取っていた。** provenance は後から読む人のための
記録であって制御フローの入力ではない。`parameter_paths` (engine が open で確定し、
claim 無しで読める) の第 1 区切りから取る。

**🟡 6. 書いたものを読み戻していなかった。** §15.27 で checkpoint について 0.4% と
測って残すと決めた規律を、engine 側の `export_model` にも入れた。

**🟡 7. journal の順序が逆だった。** 「exported」を書いてから metadata を書いていた
ので、失敗すると記録だけが残る。全部書き終えてから記録する。

**🟢 8.** 不正な `pooling:` で中途半端なディレクトリが残る問題も、書く前に全部組み立てる
形で消えた。

テストは 12 件に書き直した。証明しているのは「ファイルが書かれた」ではなく
**「元モデルの重みが入れ替わったものになっている」**である: 運ばれるもの、運ばれない
もの、知らないキーが生き残ること、format が読めること、幅の不一致が拒否されること。

この時点で Ruby 237 件 / Rust 122 + 37 件。

### 15.45 padding を平均から外し、4 つが噛み合うことを 1 度通した(2026-09-04)

tech-ruri-data と同じ学習を書けるか、で挙げた残り 2 つを片付けた。

**mean pooling が padding を数えていた。** `pool` の `:mean` は `g.mean(x, axes: [1])`
で、系列全体を割っていた。**行のベクトルが、同じ batch に入った他の行の長さで動く**。
padding は batch についての事実であってテキストについての事実ではないので、そのまま
学習すると batch の組み方を学ぶことになる。

重みは batch フィールド `tokens` [rows, seq, 1] として渡し、`pool` が
`sum(x * w) / sum(w)` を組む。**attention mask から導出しなかった**: mask は加算マスク
で、中身は caller が作ったものである (-1e9 かもしれないし -inf かもしれない)。
1 か 0 でなければならない重みを、大きな負数から割り算で読み出すべきではない。

`batch` は `pooling:` を受け取る。「常に載せる」を先に試して、**engine が読まれない
batch フィールドを拒否する**ことに当たった。これは正しい厳しさ (フィールド名の打ち間違いが
黙って無視されない) なので、載せる側が何を養っているかを言う形にした。

**`embedder` を足した。** encoder + pooling + 正規化で、sentence-transformers の
checkpoint がグラフとして何であるかそのもの。`hidden` と `embedding` に名前が付いて
いるので tap で読める。**損失は入れていない**: 対照損失は行をまたいで読むので recipe の
ものであり、model は vector で止まる。

**4 つを 1 度通した** (`test/contrastive_test.rb`)。ModernBERT + masked mean +
MNRL + GradCache で、主張は「動いた」ではなく**厳密一致**である:

| | |
| --- | --- |
| cached step の loss vs whole batch | 1e-5 以内 |
| パラメータ全体の最大差 | < 1e-5 |
| 分割の仕方 (6 / 3 / 2 / 1 行ずつ) | 答えが変わらない |
| 5 step | loss 0.5196 → 0.0 |

単調には落ちない。plain SGD が最小値を跨いで戻るからで、これは optimizer についての
事実であって組み合わせについての事実ではない。テストもそう書いた。

pooling 側 (`test/pooling_test.rb`) は padding 不変性を **seq 6 と seq 3 の 2 つの
グラフ**で示した。実トークンは同じ 3 つに attend するので、padding を数える pooling
だけがこの 2 つを違えられる。対照として、padding 込みの平均なら 1e-3 以上ずれることも
確かめている (直したものが自明に真ではないこと)。

この時点で Ruby 246 件 / Rust 122 + 37 件。

### 15.46 lint と CHANGELOG と CI(2026-09-04)

リポジトリ衛生として残していた 3 つ。

**rubocop。** 方針は「**slip を捕まえるためのもので、style を裁定するものではない**」。
残したのは読み手が見落とす類 (shadow された変数、`IO.read` のような引数次第で
コマンドになるもの、隣り合う行で変わる quote)。切ったのは `.rubocop.yml` に理由を
書いた上で:

| 切ったもの | 理由 |
| --- | --- |
| `Metrics/*` 全部 | 大きさは「それが何であるか」の問いで、この repo はレビューと plan.md で答えている。1 つのアーキテクチャを記述するメソッドは、アーキテクチャが長いから長い |
| `Minitest/AssertTruthy` / `RefuteFalse` | `assert_equal true, x` は「値が `true` である」、`assert x` は「nil でも false でもない」。JSON 越しには別の主張で、狭い方を言っている |
| `Minitest/MultipleAssertions` | 1 つの主張を数文で言っている |
| `Gemspec/DevelopmentDependencies` | dev 依存は gemspec に置く (何のためのものかの隣に置く) |

`Layout/LineLength` は **120 ではなく 100** にした。デフォルトはこの repo の
どのコードより広く、それだと誰も決めないまま行が伸びる。

自動修正で 383 行動いた。手で直したのは 3 つだけである:

- `grad_cache_test` の `open` ヘルパが `Kernel#open` と衝突して `Security/Open` が
  鳴っていた。cop の false positive ではあるが、**名前の方が悪い**ので
  `open_encoder` にした。
- `Runner` の journal は run の間ずっと開いたままにするのが正しいので、
  `Style/FileOpen` は理由付きの inline disable。
- 100 文字を超えた 3 か所は中間変数に切り出した (深い入れ子の hash literal)。

78 files / 0 offenses。`rake` の先頭に置いた (5 秒で、残りは compile)。

**CHANGELOG.md。** まだ 1 度もリリースしていないので、「版の間で何が動いたか」ではなく
**「0.0.1 が何を持つか」**を書いた。理由は plan.md §15 に残す、という分担も書いてある。

**CI (`.github/workflows/ci.yml`)。** macos-15 で `bundle exec rake` を、Ruby 3.3
(gemspec が主張する下限) / 3.4 / 4.0 で。**Metal toolchain を入れないのが要点**で、
入れてしまうと install が通る経路ではない道を試すことになる。prebuilt MLX の cache
key は pin ファイルの hash なので、pin を動かすと自動で外れる。`rake smoke` と
oracle 系は入れていない (前者は gem をもう一度建てるので数分、後者は公開
checkpoint がディスクに要る)。

**まだ 1 度も走っていない。** mlx-prebuilt のときと同じで、最初の 1 回が
「image に何があるか」を確かめる回になる。

### 15.47 学習したモデルに「何を出すか」を訊ける(2026-09-04)

推論についての指摘: 内部的には forward できているのに、利用者からは
「validation 用の `evaluate` を tap で転用する」形になっている。半分ある、と。
その通りだった。`executor::forward` は**全モデル出力を計算してから loss 以外を
捨てている** (`executor.rs:41,70`) ので、足りないのは経路ではなく API である。

**`Session#forward(batch, outputs: nil)`** を第一級にした。返すのは
`{"m.embedding" => TensorData}`。`evaluate` と同じ pass で、**objective の手前で
止まる**。

| | |
| --- | --- |
| 勾配 | 取らない |
| 乱数 | 引かない (dropout は退く) |
| run の状態 | step も loss も parameter も動かない |
| journal | 書かない (`evaluate` と同じ理由: replay が適用するものが無い) |
| batch | **models が読むものだけ**。label で学習した run に、意見を訊くのに label は要らない |
| tap | 発火する。ただし objective のものは走っていないので黙る |

objective を走らせないので `Plan::bind` を `bind_models` に分けた。これが
「label が要らない」の実装であり、同時に**訊くだけなら loss を計算しない**という
ことでもある。

**loss を要らなくした。** これも指摘の一部で、読むだけの run にも
「loss を作るためだけの objective」が要った。規則を 1 つ足した:
**何も train しない config は loss を要求されない**。

```ruby
Torobi::GraphConfig.new(models: { m: embedder }, train: [])   # これで開く
```

`GraphConfig#loss?` が「objective があるか、単一モデルの単一出力が f32 スカラーか」
を答え、無い run では `step!` / `evaluate` / `accumulate` / `gradients` が
**境界に届く前に**理由付きで拒否する (engine で shape の話として落ちるのではなく)。
`train: []` かつ出力がスカラー、という既存の使い方 (GradCache の loss session) は
`loss?` が true のままなので影響を受けない。

`test/pooling_test.rb` がこの変更の証拠になっている: tap と偽の objective が消えて、
`s.forward(batch)["m.embedding"]` になった。tap は「pooling の入力である hidden を
見る」テストにだけ残っており、これは内部を覗く話なので tap が正しい道具である。

**serving は入れない。** HTTP、tokenizer、continuous batching、KV cache、生成
ループは Torobi の責務ではない (§14)。ここで足したのは「fine-tune したものを
Ruby から 1 回 forward して名前付き出力を得る」だけである。

Rust 3 件 / Ruby 10 件を足して、この時点で Ruby 256 件 / Rust 125 + 40 件。

### 15.48 decoder のための 4 つの穴を埋めた(2026-09-04)

M6 の decoder に向けた段取りの 1 段目。モデルはまだ書かず、**語彙の穴だけ**を埋める。
調べると足りないのは 4 つだけだった。

**1. `max` が無かった。** `mean` と `sum` しかない。安定な log-softmax は最大値を
引いてから exp するので、これが無いと語彙サイズの logits で溢れる。shape rule は
`reduce` を使い回せるので追加は小さい。

**2. 語彙方向の gather が無かった。** `take` は「表の行を引く」(embedding) 用で、
`logits[b, t, target[b,t]]` は書けない。**`cross_entropy` を融合 op にした**。§6.1 が
言う「semantic op は丸ごと持つ」の条件に合致する: 危ないのは数値 (`log(sum(exp))` は
語彙サイズで溢れる) と backward (もう 1 つ `[rows, vocab]` を作らせない) の両方である。
**reduce はしない**。どの位置を数えるか (padding、最後の位置は次が無い)、どう重み付ける
かは objective の仕事なので、位置ごとの数を返して止まる。

**3. GQA が通らなかった。そして理由は shape rule ではなかった。**
`interp::sdpa` は **fused kernel を使わず手で分解していた** (matmul → softmax → matmul)。
q/k/v の形が一致していなければならないのはそのためで、shape rule はその写しに過ぎない。

§6.1 は「backend が fused kernel を持つならそれを使う」と書いてある。**使う前に
微分可能かを測った**: `value_and_grad` が勾配を返すこと、query 4 head / key 2 head で
**k が tile されずに**戻ることを確認し、そのままテストとして残した
(`the_fused_attention_differentiates_and_groups_queries`)。**融合カーネルを trainer に
入れる前に確かめるべきはこれ**である。

切り替えの副作用が 1 つ。kernel は rank 4 を要求するが、head 軸を書かない attention
(単一 head) は IR として正当である。**backend の都合で IR の意味を狭めない**ので、
interp が head 軸 1 を挿して呼び、出力で落とす。既存の 4 テストがこれで通る。

`causal` は attribute にした。`[1, 1, seq, seq]` の三角形を毎 step 渡すのは同じ数の
メガバイトであり、backend にモードがある。

**4. 重みの共有ができなかった。** `g.param` は呼ぶたびに新しく作る。tying は
「**同じものを 2 回読む**」であって「等しい 2 つ」ではない (後者なら checkpoint が
同じ数を 2 部持つ)。`g.parameter(path)` で既存を読み直せるようにした。

テストはこの区別をそのまま主張している: **tie した表が受け取る勾配は、tie しない
モデルで embedding が受け取る勾配と head が受け取る勾配の和に一致する**。最初に
「使われない行には勾配が無い」と書いて外した。softmax は全クラスに確率を与えるので、
head 側から全行に勾配が来る。主張の方が間違っていた。

ModernBERT の kohagi 突き合わせ (§15.20) が fused kernel でもそのまま通ったのは、
切り替えの安全性についての独立した証拠である。

この時点で Ruby 266 件 / Rust 126 件。次は `Models::Qwen2` と、その parity 相手と
なる Python MLX の oracle。kohagi は encoder 専用なので、ここは新しい足場になる。

### 15.49 Qwen2 を書いた。290 個が一発で合った(2026-09-04)

段取りの 2 段目。**手元に decoder の重みが無く、Python MLX も入っていない**ところから
始まった。5 分で分かったのは、必要なのは重みではなく**アーキテクチャの事実**である
ということ: パラメータの名前と形。

**safetensors はそれを先頭のヘッダに書いてある。** だから `tools/inventory.rb` に
Hub モードを足した。config.json と、`model.safetensors` の**バイト範囲**を 2 回取る
だけで棚卸しができる (`ruby tools/inventory.rb Qwen/Qwen2.5-0.5B out.json`)。
1GB ではなく 32KB。artifact には見た commit を記録する。

Qwen2.5-0.5B: hidden 896、24 層、query 14 head / key 2 head (GQA 7:1)、
head_dim 64、intermediate 4864、rope_theta 1e6、**tie_word_embeddings: true**。
テンソル 290 個で、**`lm_head.weight` は無い**。tie とはそういうことである。

`Models::Qwen2` を書いて突き合わせたところ、**290 / 290 が名前も形も一発で一致した**
(欠けも余りも不一致もゼロ)。§15.48 で埋めた 4 つの穴がちょうどこのモデルの形である
ことの確認でもある: causal、GQA、SwiGLU、tie。

**padding mask を持たない**のは省略ではなく主張である。右詰めで pad するので、実
トークンの位置が pad の後に来ることはなく、causal である限り pad を見ない。pad の
位置が出す値は objective が捨てる。

テストは 2 種類ある。

| | |
| --- | --- |
| **構造**: 公開 checkpoint の 290 個と名前・形が一致 | oracle artifact に対して。1GB は要らない |
| **振る舞い**: 全パラメータで中心差分と一致 (小さい config) | GQA・causal・gated MLP・両端から読まれる表を通した backward |
| **振る舞い**: **後ろのトークンを変えても前の位置は動かない** | decoder が decoder であることの主張で、**参照実装が要らない** |

3 つ目が気に入っている。最後のトークンを変えて、それより前の位置の logits が
1 bit も動かないことを見る。causal が本当に効いているかは、これで参照無しに言える。

**まだ無い 3 つ目の種類**は「参照実装と数値が一致する」である (§9.2)。これには重みと、
それを走らせる第 2 実装 (mlx-lm か transformers) が要る。kohagi は encoder 専用なので
ここは新しい足場になる。Qwen2.5-0.5B は 1GB あり、環境も要るので、**やるかどうかは
別の判断**として残す。

この時点で Ruby 275 件 / Rust 126 件。

### 15.50 LoRA。engine には 1 行も足していない(2026-09-04)

段取りの 3 段目。予想通り**engine の追加はゼロ**だった。LoRA は新しい演算ではなく、
既にある部品の並べ方である: 凍結した base、`fresh:` で作る小さい行列 2 つ、matmul。

`y = Wx + b + (alpha/rank) * B(Ax)`。`A` は [rank, d_in] で乱数、`B` は
[d_out, rank] で**ゼロから始まる**。だから**適用直後のモデルは base と厳密に同じ**で、
これは細部ではなく「adapter を付けた状態から始めても安全」の根拠そのものである。
テストは近似ではなく `assert_equal` で書いた。

**どこに置くか**が設計の判断だった。

- `Models::Qwen2` に lora の引数を生やす → モデル記述ごとに同じものが増える
- IR を後から書き換える → node の番号振り直しが要る
- **DSL に `adapting(adapter) { ... }` を置き、`linear` が中で分岐する** ← これにした

モデル記述側は 1 行 (`g.adapting(adapter) { ... }`) で済み、**何を adapt するかは
fine-tune する人の判断**として `causal_lm(adapter:)` に残る。ModernBERT の
`classifier` にも同じ 1 行を入れた。機構は DSL のもので、モデルのものではない。

**block の中では adapter 以外は訓練されない。** これは `linear` ではなく `param` に
置いた。base が手違いで trainable のまま残った LoRA は、**普通に学習してしまう**ので
バグに見えない (小さめの fine-tune に見える)。後から `unfreeze!` で直すこともできない:
窓の freeze はグラフが trainable と宣言したものの中でしか動かないので、宣言が全てである。

`on:` は最後のセグメントで照合する (`%w[q_proj v_proj]`)。PEFT の `target_modules` と
同じ綴りで、モデルの作者と adapter の利用者が合意できるのはそこだけである (層番号は
モデルの都合)。engine の pattern は前方一致なので、`fresh:` は**パターンではなく
実パスの一覧**を返す (`adapter.fresh(config)`)。中間ワイルドカードのために
クエリ言語を足すのは、一覧で言えることを言うためには重すぎる。

実物 (Qwen2.5-0.5B、rank 8、q_proj と v_proj) で **494,573,440 個のうち 540,672 個、
0.109%** が trainable になる。テストはこの数を公開 config で確かめている
(小さい玩具モデルでは rank 2 / 幅 8 で 7.9% になり、主張として意味が無い)。

テストが言っていること:

| | |
| --- | --- |
| adapter だけが微分される | 宣言でも、開いた run の `trainable` でも |
| **adapted は base と厳密に同一から始まる** | 実ファイルから `pretrained:` + `fresh:` で開いて突き合わせ |
| 学習は adapter を動かし、**base は 1 バイトも動かない** | tie した embedding も含めて |

2 つ目は `fresh:` の経路も同時に試している。adapter の行列はどの checkpoint にも
無いので、initializer から作られる。

この時点で Ruby 284 件 / Rust 126 件。M6 のうち decoder と LoRA はこれで一通り。
残りは量子化 op と varlen、そして「参照実装との数値一致」である。

### 15.51 bf16 で持てるようにした。半分になる(2026-09-04)

量子化の前に、**もっと安い 2 倍**があった。

`plan.rs:445` が、読み込んだテンソルを**グラフが宣言した dtype に変換**する。そして
今までのグラフは全部 f32 だった (`linear` が `x.dtype` を使い、input の既定が f32)。
つまり**公開 checkpoint は bf16 で保管されているのに、Torobi は f32 に広げて載せていた**。
Qwen2.5-0.5B なら 1.84 GiB のところ、ファイルは 0.92 GiB である。

dtype 語彙には最初から bf16 があった。足りなかったのは 2 つだけだった。

**1. `cast` op。** loss は境界で f32 として読まれる (`loss.item::<f32>()`) ので、
モデルが bf16 なら**どこで f32 に戻るか**を誰かが言わなければならない。挿入ではなく
**書く**ものにした: 誰も頼んでいない精度変換は、学習が参照実装と静かに合わなくなる道
である。

`g.cast(x, dtype)` は**既にその dtype なら node を作らない**。これが「モデルを 1 回
書いて両方の精度で建てられる」を成立させている (グラフの digest も変わらない)。

**2. 精度をどこで決めるか。** `embedding(dtype:)` 1 つである。下流は皆
`x.dtype` を引き継ぐので、表が bf16 なら**モデル全体が bf16 になる**。
`Models::{Qwen2, ModernBERT}` は `dtype:` を受けて表に渡すだけ。ModernBERT は
mask と pooling の重みを batch から f32 で受け取るので、そこは `g.cast` する。

**境界の規則をはっきりさせた。** `to_tensor` は今まで「配列の dtype を名乗り、payload は
f32 に変換」していた。**ラベルと中身が食い違っていた**ので、bf16 パラメータを `fetch`
すると Ruby 側の unpack が落ちる。境界が運ぶのは i32 と f32 の 2 つだけなので、
**ラベルは payload が何であるかを言う**ことにした。Ruby に bf16 は無いのだから、
渡すのは数値であって幅ではない。`put` も同じ理由で、拒否ではなく**パラメータの
dtype に変換**する (`import` が「始めるのであって再開ではない」と言っているのと同じ)。

loss が f32 でないことは **`GraphConfig` が構築時に断る**。step で分かる話ではなく、
宣言の話である。メッセージは直し方 (`g.cast(x, :f32)`) を名指しする。

テストが言っていること:

| | |
| --- | --- |
| 同じ記述、半分のバイト数 | 公開 config に対して 1.84 GiB → 0.92 GiB |
| **本当に bf16 である** | 0.1 を入れて 0.100097656 が返る (bf16 の仮数 8 bit)。f32 のままなら 0.1 が返る |
| run が自分でそう書き残す | checkpoint の manifest が全パラメータ "bf16" |
| f32 でない loss は宣言時に断られる | 直し方付きで |
| bf16 で学習が進む | 20 step で loss が下がる |
| f32 と近く、等しくはない | 相対 5% 以内、かつ差はゼロでない |

この時点で Ruby 291 件 / Rust 126 件。次に量子化を考えるとしたら、狙いが 7B 以上に
動いたときである。

### 15.52 参照実装と数値を突き合わせる足場(2026-09-04)

Qwen2 について言えていなかった 3 つ目、「**数値が参照実装と一致する**」(§9.2) の
道具立て。1 つ目 (パラメータの名前と形) と 2 つ目 (中心差分と一致、後ろを見ない) は
重みが無くても言えたが、これは言えない。

**参照は transformers の CPU / float32** にした。plan は §10 で Python MLX を oracle と
呼んでいるが、ここでは
**mlx-lm も MLX の上の port である**ことの方が効く: 同じ演算を通るので、
「配線を間違えている」を捕まえる力が弱い。transformers は他の実装が皆それに対して
測られている実装であり、CPU の f32 なら bf16 の丸めが比較から消えるので、公差が
意味を持つ。

記録するもの (`tools/qwen2_reference.py` → `test/oracle/qwen2.5-0.5b.forward.json`):

| | |
| --- | --- |
| `input_ids` | **ids を記録する**。tokenize は Torobi の外 (§15.19) なので、oracle も ids で話す |
| `hidden` | 最終 norm 後の隠れ状態、全位置。Torobi が "hidden" と名付けている値そのもの |
| `top_logits` | 最後の位置の上位 10 個 (id と値)。全語彙は 152k 個あり、sampler が見る範囲で頭と tie は言える |

比較は**相対**で行う。decoder の深い層の隠れ状態は数十のオーダーになるので、絶対
公差はこのモデルについての主張になってしまう。logits は**まず id を比べる**: 次に
来る token が違うなら、数値がいくら近くても同じモデルではない。

テストは重みが無ければ skip する (§15.20 の ruri と同じ作法)。artifact は commit
するが、**この比較だけは重みのあるマシンでしか動かない**。

**走った。32GB M1 で通った** (2026-09-04)。**これで Qwen2 について 3 種類の主張が
揃った**: 名前と形、微分、そして数値である。

実測 (`MARGIN=1`):

| | max&#124;差&#124; | 大きさ | 相対 |
| --- | --- | --- | --- |
| case 0 hidden | 0.002823 | 207.5 | **1.36e-05** |
| case 0 logits | 4.245e-05 | 15.7 | 2.70e-06 |
| case 1 hidden | 0.001374 | 177.8 | 7.73e-06 |
| case 1 logits | 6.887e-05 | 19.18 | 3.59e-06 |

**24 層を通した f32 同士の差が相対 1e-5 台**である。これは「演算の順序が違う 2 つの
実装」の姿であって、配線が違えば桁で外れる (rope の底が 1 桁違う、norm が残差の逆側に
ある、head の tie が転置し忘れ、はいずれも O(1) の差になる)。上位 10 個の token の
**id が集合として一致**したことも併せて、頭と tie が正しいと言える。

公差は最初 2e-3 に置いたが、実測の 150 倍内側だったので **2e-4 に締めた**。他のマシンの
kernel のために 1 桁残しつつ、丸めではなく配線の誤りは捕まる幅である。締めた後に
同じマシンで再実行し、**同じ数値で通ることを確かめている** (forward は決定的なので、
数値は 1 桁も動かない)。

隠れ状態の大きさが 200 を超えるのは Qwen2 の性質で、**絶対公差ではなく相対公差**に
した理由でもある。

**穴が 1 つ残っていた。** 棚卸しの artifact は commit を pin している (`060db64…`) のに、
数値の artifact はどの重みに対して測ったかを記録していなかった。**置き換えられた
checkpoint に対して測った参照は、合わなくなったときに理由を何も言わない**。emitter が
snapshot ディレクトリ名 (= commit) を記録するようにし、テストは 3 つが同じ 1 部の
モデルについて話していることを確かめる: 棚卸しの pin、参照が走った revision、そして
いま読んでいる重みの置き場所。記録の無い古い artifact では黙る (後方互換)。

**これも走った**: M1 上の snapshot ディレクトリ名が棚卸しの pin (`060db64…`) と一致した。
つまり数値を測った重みと、名前と形を数えた重みは、同じ 1 部である。

手順は次のとおり (手元の 16GB M2 には Qwen の重みも Python 環境も無いので、
実行は別のマシンになる):

```
bundle install && bundle exec rake              # 拡張を建てる
uv run --with huggingface_hub python -c \
  "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B')"
bundle exec rake oracle:qwen2_forward           # 参照を記録する
bundle exec ruby -Ilib -Itest test/qwen2_test.rb
```

### 15.53 sarashina2.2 は Llama だった。一族を 1 つの記述にした(2026-09-04)

「他の decoder を」という話と「sarashina2.2 を試したい」という話が、調べたら同じ話だった。

**棚卸しツールで見に行った** (§15.49 で作った Hub モード。config.json と safetensors
ヘッダのバイト範囲だけ、数十 KB)。sarashina2.2-0.5b は:

```
architectures: ["LlamaForCausalLM"], attention_bias: false,
tie_word_embeddings: false, GQA 16/8, rope_theta 500000, rope_scaling: null
```

テンソル 219 個 = 24 層 × 9 + embed + norm + **lm_head**。0.5b / 1b / 3b とも同じ形。

**Qwen2 との違いは 2 つだけだった**: q/k/v の bias があるか、head が tie されているか。
どちらも config が既に言っていることである。しかも**テンソルの名前は完全に同じ**で、
これが「両者は 1 つのアーキテクチャである」ことの一番強い証拠である。

だから `Models::Qwen2` を **`Models::Llama` に改名し、一族の記述にした**。Llama 自身、
Qwen2、sarashina2.2、そして sliding window を使わない Mistral。名前ごとに 1 つ書くのは、
本質的に同じものを分散させることになる。

**Qwen2 の bias は config に書かれていない。** `attention_bias` キーが無く、実装が
決め打ちしている。だから `model_type` を見て既定を決める (qwen2 なら true、それ以外は
false)。ここだけは「ファイルが言っていること」で済まない箇所である。

**実装していないものは拒否する。** `rope_scaling` (Llama 3.1/3.2 の llama3 scaling) と
sliding window は、**無視すると動いてしまう**: 学習も進むし勾配も合う。合わないのは
「そのファイルが名指しているモデル」とだけである。だから from_hash が構築時に断る。

テストは**1 つの記述が 2 つの公開モデルに一致する**ことを言う: 290 個 (bias と tie あり)
と 219 個 (どちらも無し)、名前も形も欠けも余りも無し。tie の有無も、作り物ではなく
公開されている 2 つで対比している。

**数値でも両方通った** (32GB M1、2026-09-04)。

| | max&#124;差&#124; | 大きさ | 相対 |
| --- | --- | --- | --- |
| Qwen2.5-0.5B case 0 hidden | 0.002823 | 207.5 | 1.36e-05 |
| Qwen2.5-0.5B case 1 hidden | 0.001374 | 177.8 | 7.73e-06 |
| sarashina2.2-0.5b case 0 hidden | 0.0001836 | 148.5 | **1.24e-06** |
| sarashina2.2-0.5b case 1 hidden | 0.0002437 | 203.2 | **1.20e-06** |

logits はいずれも 1e-6 台。**sarashina の方が 1 桁厳しく一致している**。断定はしないが、
差が出るとすれば attention の grouping の広さだろう: Qwen2 は key head 1 つに query
head が 7 つ、sarashina は 2 つで、融合カーネルが並べ替える幅が違う。どちらにせよ
公差 2e-4 の内側で 2 桁の余裕がある。

**bias と tie の有無で通る道が違う**ので、これは「1 つの記述が一族を書けている」ことの
数値的な裏付けになっている。片方だけでは、たまたま Qwen2 に合わせただけかもしれない。

途中で 2 つ落ちた。(1) sarashina の語彙は `tokenizer.model` (SentencePiece) で、
transformers の変換に sentencepiece と protobuf が要る。**2 つ目のモデルに当たって初めて
出た欠け**である。(2) キャッシュのパスを `source.tr("/", "--")` で組んでいたが、`tr` は
1 文字対応なので `models--Qwen-Qwen2.5-0.5B` という存在しない道になっていた。**気づかな
ければ Qwen 側が黙って skip に落ちていた**。

この時点で Ruby 293 件 / Rust 126 件。

### 15.54 Gemma 3。一族ではないものを書く(2026-09-04)

`Models::Llama` が一族を 1 つの記述にできたのに対し、**Gemma 3 は同じ記述に入れて
はいけない**。テンソル名はほとんど同じに見えるが、違いが 5 つあり、そのどれもが
「動く・学習する・公開されているモデルではない」という形の違いである。

| | |
| --- | --- |
| 層あたり norm が **4 つ** | block の前後を挟む。attention の出力を**残差に足す前に**正規化する |
| **q と k を head ごとに正規化** | rope の前 |
| norm が **`1 + w`** で掛かる | Gemma の norm 重みは 0 近傍に保存されている |
| gate が **tanh 近似の GELU** | `gelu_pytorch_tanh`。厳密な erf 版とは別の関数 |
| 埋め込みを **√hidden 倍** | 落とすと以降の層が 25 分の 1 のものを見る |

構造としてもう 1 つ、**ほとんどの層が直近の窓しか見ない** (5:1 で交替、rope の底も
局所 1e4 / 全域 1e6)。これは ModernBERT で通った道である。

足した op は **1 つだけ**だった: `gelu_tanh`。MLX が `gelu_approximate` を持っている。
`1 + w` は op を足していない — `rms_norm` は重みを入力に取るので、**builder が
`w + offset` を渡す**だけで済む。演算は同じ演算で、違うのは何を渡すかであり、それは
norm についての事実ではなく checkpoint についての事実である。

窓は**causal と window を 1 枚の加算マスクに畳んだ**。§15.48 で `causal:` と mask の
併用を断ったときに書いた「mask の側に三角形を足せ」が、そのまま Gemma の形になった。

**236 / 236 が一発で一致した**。global 層も config の `layer_types` どおり [5, 11, 17]。

中心差分では**公差を測り直した**。ModernBERT 用の step 3e-3 では 4.7e-3 ずれる。
掃くと 1e-3 が底 (6.5e-4) で、3e-4 で 6.8e-4、1e-4 で 2.5e-3 と f32 の桁落ちに負ける。
**Gemma は曲率が大きい** (埋め込みが √640 倍され、norm が `1+w` で掛かる) ので、
2 つの forward の差が傾きについて言えることが encoder より少ない。最大勾配 0.47 に
対して公差 3e-3 で、これは 0.6% の検査である。norm を 1 つ落としたり erf 版の GELU を
使ったりすれば数十 % ずれるので、捕まえたいものは捕まる。

parity の比較は `test/support/parity.rb` に括り出した。3 つの artifact (commit を pin した
棚卸し、それに対して測った参照、重み本体) の突き合わせ方は一族ごとに変わらず、変わるのは
**どの記述か**だけである。`from_hash` / `causal_lm` / `batch` に答えるモジュールを 1 つ
渡せばよい、というのがそのまま interface になった。

**数値も通った** (32GB M1、2026-09-04)。

| | max&#124;差&#124; | 大きさ | 相対 |
| --- | --- | --- | --- |
| case 0 hidden | 0.000542 | 178.7 | 3.03e-06 |
| case 0 logits | 3.362e-05 | 3.749 | 8.97e-06 |
| case 1 hidden | 0.0001564 | 97.56 | 1.60e-06 |
| case 1 logits | 7.46e-05 | 30.95 | 2.41e-06 |

**5 つの違いを全部正しく写せていた**ということである。どれか 1 つでも取り違えていれば
桁で外れる。

**ただし、ここに至るまでに自分の穴に落ちた。** parity を `test/support/` に括り出した
とき `__dir__` が 1 段下がり、artifact を `test/support/oracle/` に探していた。無いので
skip する。**Gemma だけでなく、括り出した時点から Qwen2 と sarashina の照合も黙って
skip していた**。parity.rb に「比較が静かに行われないのは失敗するより悪い、pass に
見えるから」と書いた直後にそれをやった。

直し方は skip の側だった: **どちらの半分が欠けていて、どこを見たか**を言わせたら、
1 回の実行で場所が出た。ついでにもう 1 つ、`next missing << x` が `<<` の返す配列
(truthy) を filter_map に渡していて、skip が 0 件になっていた。**skip が消えたことが
手がかりになった**。

この時点で Ruby 302 件 / Rust 126 件。3 つのモデル (Qwen2.5-0.5B、sarashina2.2-0.5b、
gemma-3-270m) が、名前と形・微分・数値の 3 点で確かめられている。

### 15.55 CI が 3.2 で終わらなかった。理由は require 1 行(2026-09-04)

3.4 が 3 分、4.0 が 2 分で通る中、**3.2 だけが 1 時間 `rake` の中にいた**。実行中は
ログが読めないので、まず 2 つ手当てした。

- **`timeout-minutes: 40`**。GitHub の既定は **6 時間**で、ハングはその間ランナーを
  占有する。ゼロからビルドするには十分、ハングには短い長さ。
- **`concurrency` + `cancel-in-progress`**。Apple silicon ランナーは数が少なく、連続
  push で 8 本が queued に積まれていた。知りたいのは「先端が緑か」だけである。

キャンセルしてログを読むと、答えは短かった:

```
lib/torobi/journal.rb:44:in `initialize':
  undefined method `iso8601' for 2026-09-03 17:46:16 UTC:Time (NoMethodError)
```

**`Time#iso8601` は `require "time"` するまで Time に無い。** lib/ の誰も require して
いなかった。親のプロセスでは rake や minitest や bundler のどれかが読み込んでいるので
気づかない。**気づけないのは `Torobi::Runner` が起動する子プロセス**である。そこには
このライブラリと、それが名指した標準ライブラリしか無い。3.4 と 4.0 で通っていたのは、
親の環境がたまたま読み込んでいたからにすぎない。

**もう 1 つ、より悪い方の問題があった。** 子が落ちても、親は待ち続けた:

```ruby
sleep 0.05 until r.progress   # 子が最初の step を書かなければ永久に回る
```

同じファイルの別の場所は `running?` を見ていて抜けられるのに、ここだけ見ていなかった。
**永久に待つテストは何も報告できない**。期限 10 秒を付け、出なければ子の outcome を
添えて flunk する。原因が何であれ、これは直すべきものだった。

回帰は**読んで**確かめる形にした。`iso8601` を使う lib/ のファイルが `require "time"`
しているか、という静的な検査である。実行時のテストにしても、**既に time を読み込んだ
プロセスでは気づけない** — それが 1 時間の CI を使った理由そのものだからである。

### 15.56 検索器の fine-tune を 1 本、道具ごと(2026-09-04)

「使ってみて足りないものを見つける」段。§15.45 で組み合わせが噛み合うことは小さい
モデルで確かめたが、**実データで 1 本回す**のはこれが初めてになる。

道具は 2 つ。

**`tools/retrieval_pairs.py`**: データセットを ids にする。既存の作法どおり、
tokenize はここで 1 度だけ行い、**学習ループはテキストに触らない** (§15.19)。
kohagi の `tools/dataset` と同じ分担だが、teacher が要らないので Rust の道具を
もう 1 つ作るのではなく uv で走る script にした。入力は 2 形 (平らな (query, text)
の parquet = 学習用、queries/corpus/qrels = 評価用)。

**prefix を入れるのが要点**である。ruri-v3 は「検索クエリ: 」「検索文書: 」を
本文に書き込んだ状態で学習されており、pooling 設定も prefix を平均に含めると
言っている。落とすと別のモデルになる。

**`experiments/embed_retrieval.rb`**: ModernBERT の embedder (masked mean + 正規化)、
MNRL、GradCache、nDCG@10。ノブは環境変数から取り、記録に残す。

手元 (16GB M2、ruri-v3-30m) で通した:

```
step     0  nDCG@10 0.6974  peak 1.3 GiB
step     2  nDCG@10 0.7057  peak 1.6 GiB
```

**0.6974 が ruri-v3-30m の素の値**である (NLPJournalTitleIntroRetrieval.V2、510 クエリ /
637 文書)。動いた後の数値には意味が無い — smoke では benchmark 自体を学習させたので、
これは「機構が動く」以上のことを言っていない。**学習集合と評価集合が重なった数値を
報告しないこと**は script の冒頭にも書いた。

残したもの: checkpoint (optimizer と RNG つき)、sentence-transformers 形式の export
(tokenizer も `include_prompt` も引き継がれている)、journal、record.json。
**`Session#forward` がここで効いた**: 評価は seed を要らないので、学習用 objective が
持つ batch フィールドを渡さずに埋め込みだけ取れる (§15.47 の `bind_models`)。

本番は 32GB 機で。auto-wiki-qa で学習し、NLPJournal で測る。

### 15.57 1 本回して、モデルが悪くなった。それが収穫である(2026-09-04)

32GB M1、ruri-v3-130m、auto-wiki-qa 10 万ペア、3125 step (PAIRS 32 / PART 8、
lr 2e-5 一定):

```
step     0  nDCG@10 0.7313
step  3000  nDCG@10 0.5984   loss 0.0012
step  3125  nDCG@10 0.5610
```

**フレームワークは完走し、モデルは悪くなった。** これは失敗ではなく、この 1 本を
回した目的そのものである。読み取れることが 3 つある。

**1. loss が早々に 0.005 まで落ちている。** batch 内 32 個の negative は、
Wikipedia からランダムに引いた無関係な文書である。既に強い retriever にとって、
正解を 31 個の無関係から見分けるのは自明で、**loss がほぼ 0 とは勾配に情報が無い**
ということである。そこから先はノイズで押しているだけになる。

**2. 素のモデルの方が、このレシピより強い。** ruri-v3-130m は遥かに多いデータと
hard negative と調整された schedule で学習されている。それを易しいタスクの上で
一定 2e-5 で 3125 step 動かせば、**知っていたことから離れていく**。0.7313 → 0.5610 は
その姿である。

**3. 一番良かったのは step 0 で、保存したのは最後だった。**

**この 1 本が明らかにした欠け** (dogfooding で見つけたかったもの):

| | |
| --- | --- |
| **rate の schedule が無かった** | `adjust(lr:)` で書けるが誰も書いていない。fine-tune は warmup と減衰を要る。`Policies::Schedule` として足した (NaNGuard / MemoryGuard と同じ棚) |
| **最良の checkpoint を残していなかった** | 走り終えた状態は、通り過ぎた中で一番良い状態ではない |
| **hard negative が書けない** | 損失グラフが in-batch negative だけの形をしている。query ごとに追加の文書を持つ形に変える必要がある |
| **余裕を使い切っていない** | peak 5.1 GiB / 上限 24。対照損失は negative の数で効くので、PAIRS はまだ 4 倍にできる |

動いた側も記録しておく: pretrained の取り込み、GradCache 32 ペア、checkpoint、journal、
`forward` による評価、sentence-transformers 形式の書き出し。**機構はどれも黙って
正しく動いた**。

`Policies::Schedule` は warmup してから cosine で下がる。`every: 10` を勧めるのは、
10 step で cosine は範囲の 1000 分の 1 しか動かず、journal には knob を回すたびに
1 行増えるからである。GradCache は `apply!` を通り、それが plain な step と同じ hook を
撃つので、schedule は cache 越しでも全 step を見る。

次に回すときの変更: schedule (peak 5e-6)、PAIRS を 128 に、best を残す。それでも
上がらなければ、**上がらないことが答え**である — 強い公開モデルを易しい negative で
fine-tune しても良くならない、という当たり前の事実に、この枠組みで到達したことになる。

### 15.58 前処理を Ruby でもできるようにした(2026-09-04)

「tokenizers gem があれば足りるか」を測った。**tokenizer は足りる。parquet が足りない。**

`tokenizers` gem は arm64-darwin の precompiled で入り (cargo すら要らない)、
ruri-v3 の `tokenizer.json` に対して **Python と ids が完全に一致した** (prefix と
truncation を含めて)。同じ HuggingFace の実装なので当然ではあるが、**測っていない
一致は一致ではない**。

parquet は遠い。`red-parquet` は Homebrew の apache-arrow-glib を要り、この環境では
extconf が落ちる。だから入口を分けた:

| | 入口 | 相手 |
| --- | --- | --- |
| `tools/retrieval_pairs.py` | parquet | Hub から降ってくるデータセット |
| `tools/retrieval_pairs.rb` | JSON Lines | **自分のデータ** |

自分のデータを使うなら JSONL は自然な形であり、そのとき**パイプラインに Python が
1 行も要らなくなる**。2 つの道具が同じ入力に対して同じ ids を出すことは確かめてある。

`tokenizers` は **Torobi の依存にしていない**。ライブラリは ids を渡されるもので
tokenize しない (§15.19) という線は動かしていない。Python 側が `uv run --with` で
頼むのと同じように、この script も無ければ `gem install tokenizers` と言って終わる。

### 15.59 parquet を自分で読む。測って決めた 3 つ(2026-09-04)

前処理を Ruby で完結させるのに、最後に残ったのが parquet だった。既存の道は 2 つとも
塞がっている: `red-parquet` は Homebrew の apache-arrow-glib を要り、Rust 製の
`parquet` gem は **precompiled が 3.3 までで 3.4 が無い** (この repo は 3.3 / 3.4 / 4.0
を CI で回している)。

**決定 1: 実装する範囲は測って決めた。** 相手の 2 ファイルのメタデータを読むと、
どちらも同じ狭い部分集合しか使っていない:

| | |
| --- | --- |
| 物理型 | BYTE_ARRAY と INT64 だけ |
| 圧縮 | SNAPPY だけ |
| encoding | PLAIN / RLE / RLE_DICTIONARY、辞書ページあり |
| スキーマ | 平ら（入れ子なし） |
| ページ | **第 1 版**（ページヘッダ先頭 `15 00` が `DATA_PAGE`。V2 なら 3） |

だから **DataPage V2 も gzip も入れ子も実装していない**。そしてそれらは**名前を挙げて
断る**。推測して答える reader は、間違った数値を返す — 答えないより悪い。

**決定 2: pure Ruby にした。理由は速度ではなく配布。** Rust を自前で小さく書く案も
あったが、置き場所を考えると答えが出た。ext/torobi に入れれば使わない人にもコンパイル
させることになり、別 gem にすれば版 × プラットフォームの行列を背負う (それが今
`parquet` gem に起きていることである)。workspace の Rust バイナリなら kohagi と同じ形に
なるが、**「Ruby だけで前処理できる」という当初の目的が達成されない**。

**決定 3: 速度は測って許容した。** 予想を 2 度外した。最初「1GB で数分」と言い、
マイクロベンチで「150〜250 MB/s」と言い、実装して測ったら **27 MB/s** だった。

支配的なのは snappy だけである (Plain の値化は 0.6ms)。ホットループを 1 つに畳んで
+12%、**27 MB/s**。

`IO::Buffer` は**採らなかった**が、そこに至るまでに二度間違えたので経緯ごと残す。

1. 片方ずつ測って「+18%」と読み、採用しかけた
2. 交互に測ると **10% 遅い**と出たので撤回し、「利得が無い」と書いた
3. 原始操作に降りると `IO::Buffer#copy` は **25ns**、`String#<< byteslice` は
   **42〜64ns** で、**原理的には 2 倍速い**と分かった。2 で負けたのは実装で、重なりの
   無いコピーまで `while` ループに通していた
4. 直線の速い経路を戻して交互に測ると **19% 速い** (0.100s 対 0.119s)

**1 と 2 は同じ間違いの表と裏である**: 片方ずつ測るのは比較ではない。そして 2 で
書いた「利得が無い」も間違いだった。3 で原始操作に降りるまで、どちらの数字も何を
言っているか分かっていなかった。

**それでも String のままにした。** 何もしないループが既に **46ns/回**かかり、要素ごとに
数百 ns を解釈に使う以上、メモリ操作を差し替えて得られる上限がその 19% である。
**19% は experimental な API を持ち込む値段ではない。**

**では Ruby の外に出すといくらか。** これも測った。`snappy` gem (Google の C 実装):

| | | |
| --- | --- | --- |
| 展開だけ | 27 → **369 MB/s** | 13.4 倍 |
| ファイル 1 本 | 0.125s → **0.0108s** | **11.6 倍** |

19% とは桁が違う。**だから任意の継ぎ目にした**: gem があれば使い、無ければ内蔵の
実装で動く。必須依存にしないのは、依存ゼロがこの reader の存在理由だからである
(C 拡張はビルドとプラットフォームの行列を連れてくる)。両方が同じ答えを出すことは
テストで押さえ、**内蔵の実装は gem の有無に関わらず名指しで試験する** — そうしないと、
gem を入れたマシンでは一生走らない。

なお C にしても**残り 10.8ms のうち 9ms はまだ snappy** である。この仕事で効いている
のは、列指向で読む量そのものが小さいことの方である。

それで足りる理由は parquet が列指向でありブロック分割されているからである。
auto-wiki-qa の 1 ファイル 226 MB のうち、要る 2 列は 198 MB、**そのうち 10 万行分は
33 MB**。3 秒で読める。全量でも 90 秒で、1 回きりの前処理としては問題にならない。

置き場所は**モノレポの `parquet/` に gemspec 込み、未公開**にした。利用者が 1 つしか
無いうちは切り出さない (torobi 0.0.1 すら未公開である)。pure Ruby なので
`git subtree split` はいつでもできるし、逆は起きない。gemspec を最初から置くのは、
**torobi の都合を持ち込めなくするため**である。

検証は pyarrow に対して行う。fixture は借りずに**生成する** (`parquet/test/fixtures.py`)。
テストされるのはデータではなく形式だからである。加えて実物 3 ファイル 1657 行を
pyarrow の出力と全値照合し、`tools/retrieval_pairs.rb` が Python 版と**同一の eval
バンドル**を作ることも確かめた。

### 15.60 hard negative。損失は 1 つのまま(2026-09-04)

§15.57 が示したのは「batch 内の negative が易しすぎて勾配に情報が無い」だった。
その答えが mined negative である。**engine は 1 行も変えていない。**

**損失は分岐させなかった。** 行を「query P 個 / positive P 個 / negative P×N 個」の
3 ブロックに並べ、query は**batch 内の全文書**に対して採点する。N=0 なら文書は
positive だけになり、in-batch 損失そのものになる。だから式は 1 つで済む:

```ruby
q         = v.slice(0, PAIRS)
documents = v.slice(PAIRS, PAIRS * (1 + NEGATIVES))
positives = documents.slice(0, PAIRS)
loss = mean(log(sum(exp(q @ documents.T * SCALE))) - sum(q * positives) * SCALE)
```

reshape を slice に変えたのは、2 ブロック固定をやめるためである。

テストは 2 つ主張する。

| | |
| --- | --- |
| **cached step = 一括 step** | 3 ブロックでも厳密一致 (§15.45 と同じ主張を、新しい配置で) |
| **負例ありの損失 > 負例なしの損失** | log の中の和に項が増える以上、数学的に必ずそうなる。**配置を間違えて負例が分母から落ちれば同じ値が返る**ので、これがその検査になる |

**採掘は Torobi 自身で行う** (`tools/mine_negatives.rb`)。`Session#forward` で全 query と
全 passage を埋め込み、自分の正解以外で最も近いものを取る。**その run が始めるモデルに
とって難しい**負例が要るのだから、採掘するのはそのモデルであるべきである。
sentence-transformers を呼ぶ必要はもう無い。

2 つ細かい判断。**最近傍を SKIP 個飛ばす**: 一番近い文書はラベルされていない別の正解で
あることが多く、正解を「違う」と教えるのは何も教えないより悪い。そして**負例が足りない
行は拒否する**: 黙って詰めると、それ以降のブロックが全部ずれる。

採掘は query × passage の総当たりで、それがこの仕事の正直な形である。10 万 × 10 万は
Ruby の仕事ではない。1 万規模なら数分。

**そして再開できるようにした。** 数時間走る run にとって、機械が眠ることと接続が
切れることは事故ではなく前提である。checkpoint はパラメータと optimizer と RNG を
持っており、`checkpoint!(at:)` が**engine には知りようのない唯一のもの** — ファイルの
どこまで読んだか — を持つ (§11.2 がこのために用意していた口である)。同じディレクトリに
向けてもう一度走らせれば、その続きから始まる。失うのは最後の checkpoint 以降の step
だけである。

確かめ方は「2 回目の最初の測定が、1 回目の最後の値と一致すること」だった。素の
0.6974 ではなく 0.7081 から始まれば、復元されている。

### 15.61 採掘が重いか測った。行列積は行列積の場所へ(2026-09-04)

§15.60 に「1 万規模なら数分」と書いた。**測っていなかった。** ruri-v3-30m、510 対:

| | 実測 | 1 万対に伸ばすと |
| --- | --- | --- |
| 埋め込み (線形) | 5.96 s (100 件あたり 584 ms) | 117 s |
| 採点 (二乗) | 2.93 s | 1131 s = 19 分 |

数分ではなかった。そして遅い方は**Ruby で書いた内積**だった。query × document の
総当たりは行列積そのものなのだから、行列積が走る場所で走らせればよい。パラメータを
持たないグラフを 1 つ開く。**session を計算機として使う**、それだけである。

```ruby
q = g.input :queries, [nil, width]
d = g.input :documents, [documents, width]
g.output :scores, g.matmul(q, d.transpose(axes: [1, 0]))
```

2.943 s → **0.039 s (75 倍)**。1 万対の採点は 19 分から 15 秒になった。

**速いことより、答えが同じであることを先に確かめた。** 510 行すべてで、採掘された
負例の index が Ruby 版と完全に一致する。違う答えを速く出す道具は同じ道具ではない。

行ごとの上位を選ぶ `max_by` は Ruby に残っている。それも 0.039 s の内側なので、
**律速はもう二乗の側ではない**。今の天井は線形な埋め込みで、1 万対で約 4 分、
10 万対で約 40 分。10 万で気にするべきは時計ではなく `CHUNK` (Ruby に返る数の個数)
の方になった。`argpartition` はまだ要らない。

**そして 3 度目の踏み方をしたので、API に言わせた。** `forward(x: ids)` は batch を
そのままの読み方で書いたつもりでも Ruby 3 では keyword であり、batch は届かない。
Ruby が言うのは「unknown keyword」か引数の個数で、どちらも正しくて役に立たない。
`**fields` で受けて、**波括弧のことを言う**エラーにした。テストが 1 件。

### 15.62 詰め物は仕事である。長さで束ねる(2026-09-04)

§15.61 で採点を 75 倍にしたら、残ったのは埋め込みの 5.96 s だった。「1 分にはならないのか」
と問われて、また測った。**BATCH ではなかった:** 16 / 32 / 64 / 128 で 2.72〜2.81 s、差が無い。
効くのは seq である。

| | 実測 | |
| --- | --- | --- |
| query の長さ | 中央値 **18**、最大 40 | それを **192 まで詰めていた** |
| document の長さ | 中央値 192 (打ち切り) | こちらは本物 |

510 対で、全トークンの **45% が詰め物**だった。query を seq 48 のグラフで埋め込むと
2.81 s → 0.67 s (4.2 倍)、そして **max|Δ| = 0.00e+00**。mean pooling は mask で詰め物を
外すのだから、同じ値が出るのは当たり前で、**その当たり前を確かめてから速さを採った**。

道具は長さで束ねるようにした。行を `STEP` (既定 32) の倍数へ切り上げてまとめ、群ごとに
その seq のグラフを開く。**seq はグラフの一部**なので、群ごとに session が要る。その
代金は測って 0.02 s、つまり無い。

```
queries   0.51 s  groups 32:504 64:6
documents 2.83 s  groups 160:3 192:507
```

埋め込み 5.96 s → **3.34 s**。510 対で合計 4.0 s、10 万… ではなく整理すると:

| 規模 | 埋め込み | 採点 | 合計 |
| --- | --- | --- | --- |
| 1 万対 | 65 s | 15 s | **約 80 秒** |
| 10 万対 | 11 分 | 25 分 | 約 36 分 |

**1 万規模は 1 分強**になった。10 万では二乗の側がまた重い方に戻るので、そこから先は
`argpartition` の話になる。それはまだ要らない。

**学習側にも同じ詰め物がある** (`experiments/embed_retrieval.rb` も query を SEQ まで
詰める)。ただしあちらは query と文書が 1 つのテンソルの 3 ブロックであり、別々の seq に
するにはパラメータを共有する 2 つのグラフが要る。engine はそれをしない。N=2 なら
forward の約 2 割にあたるので、**やるなら「重みを共有する複数グラフ」を engine の
機能として足す**話であり、道具の側の工夫ではない。

### 15.63 グラフから seq を追い出す。同じ重みを 2 度使う(2026-09-04)

§15.62 の末尾に「学習側にも同じ詰め物があるが、直すには engine に『重みを共有する
複数グラフ』が要る」と書いた。それを足した。**engine に入ったのは 2 つで、効いた方が
小さい方だった。**

**1. reshape が知らない次元を保てる (`0`)。** seq がグラフに現れていたのは 2 箇所、
attention の head 分割と畳み戻しの reshape だけである。`[-1, seq, heads, dim]` は -1 を
1 つしか置けないので、batch と seq の両方を記号にできない。0 を「その次元は入力のまま」
と読むことにすると `[0, 0, heads, dim]` になり、**分けているのは hidden だけ**という
事実がそのまま式になる。rope は位置を配列の形から読むので seq を要らず、mask は batch
から来る。つまり `seq:` はもう入力の宣言でしかなく、`seq: nil` が通る。

- Ruby は Shape 則、Rust は op.rs の検査と interp の解決 (0 は手元の配列の形で埋める)。
  engine が Ruby の計算を信用せず自分でも解くのは、渡されるのは形であって約束ではないから。
- 0 は**先頭の連続だけ**。その後ろは分け直される側で、保つべき次元を持っていない。
- 副産物として `attention` から `seq:` 引数が消えた。rubocop の未使用引数警告が、
  seq が本体から本当に居なくなったことを教えてくれた。

**2. `g.sharing` で同じパラメータを 2 度宣言できる。** ブロックの中では、既に宣言済みで
**あらゆる点で同じ**パラメータは、宣言ではなく読み出しになる。既定にしなかった理由:
同じ path を 2 度宣言するのはこれまでずっと間違いであり、部品をうっかり 2 度作った人が
黙って共有されては困る。形や dtype が違えば拒否する。`label` が名付けるのは値であって
重みではない。

`ModernBERT.towers(config, queries: P, documents: 3P)` が両方を使う。パラメータは
1 塔分のまま、入力と出力だけが側ごとに分かれる。テストの一番鋭いところは
**両側から来た勾配が片側のちょうど 2 倍**であること。等しい数を持った 2 組では 1 倍に
なる。

**そして学習側は半分しか要らなかった。** GradCache は元々モデルを part ごとに走らせる
のだから、part を自分の最長へ詰めればよく、1 パスで両側を埋め込む必要がない。`towers`
が要るのは gradient cache を挟まない場合である。作ったものが全部要ったふりはしない。

測ったもの (ruri-v3-30m、PAIRS 32 / PART 8):

| | 詰め物あり | 自分の長さ | |
| --- | --- | --- | --- |
| 学習 1 step (NEGATIVES=2) | 3.308 s | 2.643 s | 1.25x |
| 学習 1 step (NEGATIVES=0) | 1.774 s | 1.065 s | 1.67x |
| 採掘の埋め込み (510 対) | 5.96 s | 3.0 s | 2.0x |

採掘器は長さ順に並べて各バッチを自分の最長へ詰める。**形が 13 種類になる代金は冷えた
状態で約 0.04 s** で、1 度しか走らない道具でも並べ替える価値がある。SEQ も STEP も
消えた。

**損失は同じ損失である。** 同じ重みから 3 step、|Δ| は 0, 0, 4.8e-7 (2 度更新した後の
浮動小数)。速くて違う数字を出すものは同じ run ではない。ruri-v3-130m の parity も
飛ばされずに通っている。ただし**グラフの digest は変わる**ので、これ以前の checkpoint は
restore されない (export 済みの safetensors は無関係)。

### 15.64 拡張が古いことは、拡張が言うべきである(2026-09-04)

§15.63 の直後に、こう出た。

```
m: node 11 (reshape): reshape: a shape is positive integers and at most one -1,
got [0, 0, 8, 64]
```

**全部本当で、どれも理由ではない。** Ruby 側は `[0, 0, 8, 64]` を書けるようになって
いて、コンパイル済みの半分はまだなっていなかった。Torobi は 1 つの記述を 2 つの半分で
持っており、その 2 つは別々の時刻にコンパイルされる。ずれたときの見え方は必ず
「engine が、Ruby が平気で作ったグラフを拒む」であって、拒否の文面は嘘ではないぶん
なお悪い。

`op.rs` には既に「知らない op は拡張が古いのかもしれない」と言う口があった (§15.63 の
前から)。だが今回は**知っている op の、新しく許した属性**であり、その口は通らない。
語彙の照合では捕まらない種類のずれである。

そこで `Torobi::Freshness` を足した。`engine/src` と `Cargo.toml` の最新 mtime が、
実際に読み込まれた拡張より新しければ、stderr に 1 度言う。

- **チェックアウトの中だけ。** インストール済みの gem に `engine/src` は無く、そのときは
  何もしない。
- **警告であって拒否ではない。** 読み込まれている拡張が、そのプロセスの用には十分
  足りていることはある。要らなかった警告は、間違っていた拒否より安い。
- 見るのは `$LOADED_FEATURES` の中の拡張で、その辺に落ちている `.bundle` ではない。

これは開発中の papercut に対する道具である (このセッションで 2 度踏んだ: `gelu_tanh` と
今回)。`rake compile` を挟めば消える。

### 15.65 悪くなったのか、引っ越したのか(2026-09-04)

10k 対で 2 本回した。**どちらも NLPJournal では下がった。**

| run | 負例 | nDCG@10 | |
| --- | --- | --- | --- |
| 001 | in-batch のみ | 0.7313 → 0.5610 | −23% |
| 003 | mined 2 個、PAIRS 64、156 step、41 分 | 0.7313 → **0.6684** | −8.6% |

**負例は効いた。** 損害が 1/3 になったのだから、§15.57 の診断 (「in-batch の負例が
易しすぎて勾配に情報が無い」) は正しかった。loss の形も変わっている: 001 は 0.005 まで
落ちて学ぶことが無くなったが、003 は 0.15〜0.25 で振動し続けた (正解に置いている確率で
言えば 99.5% と 82%)。

**それでも下がった。そして、なぜ下がったのかを我々はまだ知らない。** 見分けが
ついていない 2 つ:

| | |
| --- | --- |
| 壊した | 学習そのものがモデルを悪くしている (false negative、batch が小さい、LR) |
| 引っ越した | 学習は成功していて、測っている場所が学習した場所ではない |

学習は auto-wiki-qa (Wikipedia の合成 QA)、評価は NLPJournal (学術論文)。ruri-v3 は
既に大きな混合データで訓練済みの完成品なのだから、狭い 1 ドメインへ 1 epoch 引っ張れば
測っている側で下がるのは**成功時にも起きる**。ここまでに測った数字は、どちらとも
言っていない。

だから道具を 1 つ足した (`tools/holdout.rb`)。学習ファイルから一部を抜いて、**学習した
分布そのもの**で測れる束を作る。

- **分けるのは行ではなく文書。** auto-wiki-qa は 1 つの passage に複数の質問を作るので、
  行で分けると同じ passage が両側に出て、held-out の質問が「訓練で見た文書」を
  訊くことになる。passage の質問は全部同じ側へ行く。
- **mined negative は訓練側から落とす。** ファイル全体に対して掘ったものであり、いま
  held-out になった文書が混ざっている。分けてから掘り直す。
- corpus は held-out の文書だけなので干し草の山は小さく、数字はそれだけで高く出る。
  **NLPJournal と比べるものではなく、run の前後で自分と比べるもの**である。

これで次の 1 本が答えを出す。**そこで上がれば「引っ越した」**であり、犯人は混合データか
LR であって学習ではない。**そこでも下がれば「壊した」**であり、犯人は false negative か
batch の小ささである。どちらでも、次に何を触るべきかが決まる。

### 15.66 lib のレビュー。値オブジェクト 3 つと、上限 2 つ(2026-09-04)

`lib/` 全体を凝集度・結合度・責務分離で見た。直したものだけ書く。

**責務の根幹 2 件。**

| | |
| --- | --- |
| `seq` / `rows` / `dtype` / `fields` が全階層を貫通していた (`body` / `encode` / `pool` が引数 7 個) | `Models::Build` 1 つに畳んだ。証拠は §15.63 そのもので、`fields:` を 1 つ足すのに 4 つの署名を触った。**build はグラフが何のために作られたかを言い、batch の `seq:` は行を何まで詰めるかを言う。§15.63 以降それは別の数**なので、`batch` は畳まない |
| `Session#export_model!` が `model.safetensors` という名前を組み立て、Export の 3 メソッドを正しい順序で呼んでいた | `Export.publish` に順序ごと移した。順序こそが正しさ (幅は書く前に読む、carry は metadata の前) なので、3 つを正しい順に持てる呼び出し側は間違った順にも持てる |

**重複と、上限のない状態。**

- `GraphConfig#check_objective` に**到達不能な raise** が 2 行。`check_wiring` のメッセージが
  **両側にモデル側の dtype** を出していた (「f32 を期待したが f32 だった」と読める)。到達するのは
  `from_h` で外から来た config だけなので、テストで固定した。同じ場所の**何もしない rescue**
  (同じクラス・同じ文面で再送出し、backtrace を捨てるだけ) も落とした。
- 境界の 4 要素タプルを TensorData にする式が `Session` に 4 箇所 → `values_of` 1 つ。
- `Batch::FORMATS` と `TensorData::FORMATS` が同じ事実を 2 つ持っていた → 前者を後者から導出。
- `Hooks` の history が無制限に伸び、**window ごとに丸ごと複製**されていた。実測 1,000 window で
  1.5 µs/step、40,000 で 10.2 µs/step。**14 秒の step に対しては誤差である** — 直した理由は
  µ 秒ではなく、曲線に上限が無いことである。直近を保ち、こぼれたものは最小値に畳む
  `Hooks::History` にした。0.6 µs/step で平坦になった。
- モデルの `@windows` が**モジュール上の無制限な可変状態**だった。§15.63 で「batch ごとに自分の
  最長へ詰める」ようにした結果、run が出会う長さが 1 種類から数十種類になり、1 枚 seq²×4 バイト
  (512 なら 1 MB) が溜まり続ける形になっていた。測ると作り直しは 0.21 ms (512 で 0.62 ms) で、
  秒単位の step に対して消してもよかったが、テストが「同じオブジェクトを返す」ことを主張して
  いるので、**上限つき LRU** (`Models::Windows`) にした。こぼれたものは作り直す。
- `Session.open` の 3 分岐 + 検証を `Torobi::Weights` へ。engine 側も同じ 3 つを持っている
  (`plan.rs`) ので、3 つあるのは設定違いではなく読み方違いだからである。

**この結果、`Session.open` は「重みを決める → Preflight → 開く → 記録する」の 4 行になった。**

### 15.67 引っ越したのだった。次は忘却の側(2026-09-04)

§15.65 が用意した測定が答えを出した。同じレシピが、**測る場所によって逆を向いた。**

| run | 負例 | NLPJournal | 学習分布の held-out |
| --- | --- | --- | --- |
| 001 | in-batch のみ | 0.7313 → 0.5610 | — |
| 003 | mined 2 個 | 0.7313 → **0.6684** | — |
| 004 | mined 2 個 (9k) | — | 0.9845 → **0.9890** (最良 0.9893) |

**「壊した」は否定された。** mined negative は学習分布から掘ったものなので、それが毒なら
held-out でも下がるはずだった。下がっていない。false negative と batch の小ささは、これで
ほぼ消える。

**上がり幅の方は主張しない。** 0.9845 は天井際で、伸びしろ 1.55 ポイントのうち 0.48 を
取っただけである。1000 クエリでの標準誤差はおよそ 0.004 で、+0.0045 は 1 SE 強にすぎない。
**この検定はもともと損害を検出する力の方が強く、そして損害は出なかった** — 言えるのは
そこまでである。

だから次に触るのは負例ではなく**忘却**であり、道具は既にあって使っていなかった。

- **`LORA=8`** で adapter を訓練するようにした (`Models::ModernBERT.embedder(adapter:)` を
  足した。今まで `classifier` にしか無かった)。更新が低ランク部分空間に閉じるので、
  NLPJournal の低下が忘却由来ならここで戻るはずである。
- そのとき `g.sharing` と `g.adapting` が噛み合っていない**バグが出た**。`param` が
  adapter の判断より先に共有を照合していたので、1 塔目は frozen、2 塔目は trainable と
  見えて拒否された。§15.63 のエラーメッセージがそのまま原因を言った。順序を直した。
- **評価束を複数取れるようにした。** これが方法論の側の結論である: 片方だけでは、
  良くなったのか引っ越したのかが永遠に分からない。名前が衝突したら拒否する (黙って
  1 つに畳まれるのは、この機能が防ぐべき失敗そのもの)。最初の束が best を決める。

**adapter を訓練した run は export しない。** `export_model!` は持っている全パラメータを
書くので、`lora_A` / `lora_B` を、**一度も動いていない base の重み**の隣に並べた
ディレクトリができる。訓練済みに見えて訓練されていないものである。merge (W + scale·BA を
書いて adapter を落とす) が要り、まだ無い。checkpoint には両方入っているので、失われる
ものは無い。

### 15.68 engine のレビュー。名前、門、そして訓練済みに見えるもの(2026-09-04)

`engine/` を同じ観点で見た。🔴 が 3 つ出て、どれも「規約で守られていた不変条件」だった。

**1. 修飾名を split していた。** `forward` は `"m.embedding"` を最初のドットで割って
モデルと出力に分けていた。ところが**出力名の側にはドットが正当に入る** —
`towers` は `"queries.embedding"` を宣言する。だから不変条件は「モデル名にドットが
無いこと」で、それはどこにも書かれていなかった。

```ruby
models: { "a.b" => graph }   # GraphConfig は通す
```

これで `forward` は `expect` に落ちる。**panic は gate を握ったまま巻き戻るので Mutex が
poison され、そのプロセスの全 session が以後 MLX を使えなくなる。** 名前 1 つでエンジンが
死ぬ。再現した。

直しは両側から。engine は `Plan::output_named` で**探す** (名前を作った場所で解くのだから、
見て分けるのではなく照合する)。Ruby は**ドットを含むモデル名を拒否する** —
`a.b.c` が「モデル a の出力 b.c」と「モデル a.b の出力 c」の 2 通りに読めるのは、
名前を付けた瞬間に生まれる曖昧さだからである。engine はもうそれに依存していない。

**2. 門を規約で守っていた。** `session.rs` は「`SessionCore` は crate-private である。
runtime を通さずここへ届くことこそ runtime が防ぐバグだ」と書いていた。その隣で
`pub mod state;` `pub mod executor;` `pub mod interp;` `pub mod op;` `pub mod graph;` が
公開されており、**`TrainState` を作って gate 抜きで学習を回せた**。その先にあるのは
「1 つのコマンドキューに 2 スレッド」で、返ってこずにプロセスが終わる。

5 つを `pub(crate)` にした。公開に残したのは extension と CLI が実際に使う 8 つだけで、
`Weights` と `Optimizer` は `lib.rs` から re-export した。**`lib.rs` が「外へ出るものの
一覧」そのものになり、コンパイラが門を守る。**

閉じた途端、全部が到達可能なうちは見えなかった死んだコードが 2 つ出た
(`Plan::open` はテストからしか呼ばれておらず、`op::Outputs` は誰からも呼ばれていない)。
**公開されているものは、使われていなくても使われているように見える。**

**3. adapter を訓練した run が、訓練済みに見えるものを export できた。** LoRA は重みを
動かさず隣に小さい行列を訓練するので、adapted な run が持っているのは**出発点のままの
base の重み**と adapter である。`export_model` は全パラメータを書くので、出てくるのは
「動いていない重み + 誰も知らない `lora_A` / `lora_B`」——**訓練済みに見えて訓練されて
いないディレクトリ**である。実験スクリプトでは拒否していたが、人が配るのはライブラリの
出力の方である。

`Session#export_model!` が拒否するようにした。merge (W + scale·BA を書いて adapter を
落とす) ができるまでの正しい姿は「拒否」であって「それらしいものを書く」ではない。
checkpoint は両方持っているので、待って失うものは無い。

### 15.69 engine の 🟡。長い手続きから、値と単位を取り出す(2026-09-04)

§15.68 の残り。どれも「同じ事実が 2 箇所にある」か「1 つの関数が 2 つのことをしている」で、
振る舞いは変えていない (Rust 129 / Ruby 335 とも同じ結果)。

**`produce` と `forward` は同じループだった。** 「モデルを順に走らせ、各々の入力を batch と
それ以前の出力から解決する」を 2 回書いていた。違いは鍵の split 1 つと、その後 objective を
走らせるかだけである。`models()` がそのループになり、`produce` は乱数なしで呼ぶ 1 行になった。

**tap が 2 つの引数で旅していた。** 「どのノードが欲しいか」と「見たものの置き場」。
渡し間違える機会が 2 つあり、しかも判断 (何か見ているか / このノードはそれか / どう畳むか) が
**インタプリタの最内ループに直書き**されていた。`Watch` がその対であり、判断もそこが持つ。
`evaluate_tapped` は引数 7 → 6、ループは 10 行 → 4 行になった。型は `interp` へ移した
(`Stat` があり、使われる場所であり、依存が一方向になる)。

**`bind_programs` が「歩く」と「検査する」を同居させていた。** 1 フィールドに対する 5 つの
検査 (rank / 具体次元 / dtype / 要素数 / 変換) を `bind_one` に出した。**batch が間違いうる
5 通り**が 1 箇所に並び、呼ぶ側は「未知のキーを拒み、必要なフィールドを歩く」だけになった。

**`export_model` が純粋な変換とファイル書きを混ぜていた。** 名前の付け替えと f32 変換を
`published` に分けた。**何が書かれるかを、ファイルを作らずに見られる。** LoRA の merge を
実装するとき、adapter を落とす判断が入る場所はここになる。

### 15.70 物差しが壊れていた。切ったなら、切ったと言う(2026-09-04)

「この実験は何の評価を上げるために何を学習しているのか」と問われて、確かめた。答えは
気持ちのいいものではなかった。

**評価が壊れていた。** 同じ、訓練していない ruri-v3-130m を、eval 束を作るときの
打ち切り長だけ変えて測ると:

| eval の seq | nDCG@10 |
| --- | --- |
| 192 (001 / 003 / 005 で使っていた) | **0.7313** |
| 512 | 0.8851 |
| 1024 | 0.9466 |
| model card の公表値 | 0.9645 |

`--seq 192` で作ったので、**637 文書のうち 634 が 192 トークンで切られていた**。モデルは
8192 まで扱える。**0.7313 はモデルの実力ではなく、introduction の 3/4 を捨てた状態の値**
である。そして道具は、切ったことを一言も言わなかった。

**そして学習データは、モデルが既に知っているものだった。** auto-wiki-qa は cl-nagoya が
ruri を訓練するために作ったデータで、held-out の**訓練前スコアが 0.9845**。学ぶことは
ほとんど残っていない。測る側 (NLPJournal) も正しく測れば 0.9645 で、こちらも天井際。

> **既に知っているデータで学習し、既に解けている課題を、壊れた物差しで測っていた。**

この条件で起きうるのは「動かない」か「下にずれる」だけで、実際そうなった。§15.65 と
§15.67 で立てた「壊した / 引っ越した」の切り分け自体は有効である (同じ束で前後を測って
いる) が、**その束が測っていたのは「タイトルから intro の冒頭だけを当てる」という別の
課題**だった。全長でも同じずれが出るかは分かっていない。

直したのは道具の方である。`tools/retrieval_pairs.{py,rb}` が、打ち切った件数を言う:

```
wrote eval.json: 510 queries over 637 documents,
  634 of 637 documents at the 192-token cap (so this is mostly their first 192 tokens)
```

半分を超えたときだけ後半の一言が付く。**初日にこれが出ていれば、丸一日を「モデルが
悪くなった」の解釈に使わずに済んだ。** 1024 でも 236/637 がまだ cap にいる、というのも
同じ行が教えてくれる。

教訓は §15.61 のものと同じ形をしている。**黙って落とすものは、いつか測定値として返って
くる。**

### 15.71 モデル記述のレビュー。持ち回る引数、頭の分割、そして適用されなかった adapter(2026-09-05)

`lib/torobi/models/` の 3 つは、どれも同じ骨格を module_function で書いていた。
`encode` / `layer` / `attention` / `mlp` / `norm` が `(g, x, config, build)` を取り、同じ 3 つを
6 段下まで手で運ぶ。Ruby のメソッドはブロックのローカル変数を閉じ込められないので、`g` は
引数で渡すしかなかった。

builder はグラフ全体で 1 つであり、config も変わらない。つまり状態であって、Ruby には状態を
置く場所がある。`Models::Description` がその 3 つを持ち、シグネチャに残るのは実際に変わる値
だけになった。

```ruby
def layer(x)
  x += attention(norm(x, name: "input_layernorm"))
  x + mlp(norm(x, name: "post_attention_layernorm"))
end
```

`DSL::Builder` を継承せず、使ってよいメソッドを `VOCABULARY` に書き出した。op の一覧が
config/ops.yml という 1 つのファイルであるのと同じ理由による。`emit` は入れていないので、
記述が語彙を迂回して任意のノードを作ることはできない。

**その移動で adapter が落ちた。** `g.adapting(adapter) { classify(...) }` は呼び出し側にあり、
`Describe#classify` へ移すときに包みだけが残された。rubocop の autocorrect が未使用になった
引数を `_adapter` に改名し、痕跡も消した。

被害は「LoRA が付かない」では済まない。`adapting` がスコープに無いと `param` が trainable を
絞らないので、**LoRA を頼んだ結果が full fine-tune になる**。

| classifier(adapter:) | パラメータ | LoRA | trainable |
| --- | --- | --- | --- |
| 移動の前 | 21 | 4 | 4 |
| 移動の後 | 17 | 0 | **17** |

`DSL::Builder#param` のコメントが、まさにこれを防ぐために書かれている。「a base model left
trainable by an oversight is not a LoRA fine-tune」。機構は正しく、それを呼ぶ側が消えていた。

テストは `Llama.causal_lm` だけを聞いていた。`adapter:` を取る入口は 5 つあり、落ちたのは誰も
聞いていない 1 つだった。いまは 5 つすべてに、アダプタが宣言されていることと、trainable が
それだけであることを聞く。

**3 つの記述はどれも、attention の冒頭で同じ 2 ノードを書き、その上に散文のコメントを置いて
いた。** `[0, 2, 1, 3]` は軸がどこへ行ったかを言うが、何をしたかは言わない。コメントがその
証拠である。

einops 風のパターン文字列は採らなかった。HF の実装が `.view(hidden_shape).transpose(1, 2)` と
書いている以上、写した結果を並べて見比べられることに価値がある。`Models` の共有ヘルパーにも
上げなかった。attention が何をするかを読むのに別のファイルを開くことになる。

`Handle#split_heads` と `#merge_heads` は、そのどちらでもない。1 つの値を 1 つの値にする操作
なので DSL が既に引いている線の内側にあり、`rope` や `transpose` を探す場所に置かれる。展開先
は元と同じ reshape と transpose で、ノードの順序も同じで、digest は動かない。

`merge_heads` は幅を自分の形から読む。ヘッドの数とそれぞれが持つ幅の積であり、Gemma 3 は
それが hidden size と違う (270m は 640 に対して 4 ヘッド × 256)。記述が `attention_size` を
継ぎ目で書き直す必要はなくなった。

パラメータの名前も 2 通りに綴られていた。`linear(name: "mlp.gate_proj")` と
`scope("mlp") { linear(name: "gate_proj") }` は同じパスに着く。デコーダは前者を、ModernBERT は
おおむね後者を使い、しかも `scope("attn")` を 2 回開いていた。いまは部品が自分の scope を
1 度開き、中では局所的な名前を書く。文字列そのものは手書きのまま残した。チェックポイントが
何と呼んでいるかはチェックポイントのものであり、Ruby のメソッド名から導けば、メソッドを
改名したときに重みが動く。

`reshape` の綴りも 2 通りあった。`[0, 0, count, dim]` は先頭 2 次元をそのまま保ち、
`[-1, seq, count, dim]` はそれを書き直す。前者は後者ができることを全部でき、系列長が未定の
ときに書けるのは前者だけである。デコーダが後者だったのは `causal_lm` が必ず具体的な `seq:` を
取るからで、必要だったからではない。

**これだけは digest が動く。** reshape は形を属性として持つので、`[0, 0, 14, 64]` と
`[-1, 16, 14, 64]` は同じ計算をする別のノードになる。チェックポイントからの再開が実際に
拒否されることを確かめた。

```
this checkpoint belongs to another graph (digest e2b5eaa8a40e, not b9871573ac40)
```

学習中のものが無い時点で払った。この代償は、チェックポイントが 1 つ書かれるたびに増える
種類のものである。

**記法だけの変更は、digest で確かめられる。** 3 系統 10 通りのグラフ (Qwen2.5、sarashina、
bf16 + LoRA、Gemma3、ModernBERT の 6 種) を組み、変更の前後で digest を比べた。一致すれば
IR は 1 ノードも変わっていない。

一度これに助けられた。`linear(...).split_heads(...)` と連結したとき、Llama だけ digest が
動いた。計算は同じで、linear を 3 つ並べてから分割するという元の順序が変わり、ノード番号が
ずれていた。数値のテストは通っていた。

意味を変える変更は逆に digest が動くので、コミットを分ける。adapter の修正でも digest は動き、
動いた先が移動前の値と一致することが確認になった。

### 15.72 名前どおりの Llama。rope の周波数を engine に渡す(2026-09-06)

§15.53 で `Models::Llama` は一族の記述になったが、**その一族の当人が入れなかった**。
Llama 3.1 / 3.2 / 3.3 はどれも `rope_scaling` を持ち、`from_hash` はそれを断っていた。
Qwen2 と sarashina2.2 が通って Llama が通らない記述を `Llama` と呼んでいたことになる。

**scaling は「長くなってから効くもの」ではない。** llama3 scaling は inv_freq そのものを
帯ごとに割り戻すので、位置 0 から全部変わる。seq 192 でも別のモデルであり、だから
「短いうちは同じ」という逃げ道は無い。断っていたのは正しく、実装するしかない。

**engine には式ではなく数を渡した。** `rope` の属性に `freqs` を足し、`angle[p, i]` を
`p * freqs[i]` にする。どの周波数にするかはモデルの側の算術であり、engine が llama3 と
yarn を知る理由は無い。Ruby 側は `Models::Llama::RopeScaling` が config を読んで 32 個
(head_dim 64 の場合) の数にする。

| 帯 | 波長 | どうなるか |
| --- | --- | --- |
| 速い | < `original_context / high_freq_factor` | そのまま |
| 中間 | その間 | 2 つの間を補間する |
| 遅い | > `original_context / low_freq_factor` | `factor` で割る |

**`llama3` 以外は断ったままにした。** `linear` と `dynamic` は別の算術で、`yarn` は
attention を読む scale も変える。「近いから同じ式で」は、まさにこの節が直している種類の
誤りである。

**digest は 1 つも動いていない。** `freqs` は scaling がある場合にしか emit しないので、
属性そのものが存在しない。確かめ方は §15.71 と同じで、Qwen2.5-0.5B / sarashina2.2-0.5b /
gemma-3-270m の 3 つのグラフを変更の前後で書き出し、バイトで比較した
(`180330a1…`、完全一致)。

**小さいモデルでは scaling が恒等写像になる。** 最初、既存の小モデル (hidden 8 / 4 head =
head_dim 2) で「scaled と unscaled は違う」を書いたら通らなかった。pair が 1 つだけで
波長は 2π、つまり全部「速い」帯に入るので、llama3 は何もしない。**テストが主張の逆を
証明しかけていた。** head_dim 8 まで広げると波長 6300 が中間帯に入り、logits が実際に動く。

参照実装との照合は、まず式の水準で行った。transformers の `_compute_llama3_parameters` を
標準ライブラリだけの Python に書き写し、Ruby の 32 個と比べた。**相対差の最大は 0.0**。
帯の分かれ方も見えている (1.0 が 21 個、0.7067 / 0.457 / 0.2698 / 0.1294 と落ちて、
残り 7 個が 0.03125 = 1/32)。

**まだやっていないのは、公開チェックポイントに対する数値の照合である。** これまでの
モデルと同じ基準 (transformers の forward と 1e-6 台で一致) を満たすには、Llama-3.2-1B の
重みと Python 環境が要る。**この節は「建てられるようになった」までであり、「合っている」は
まだ言えない。**

ライセンスは申請したが、`meta-llama` の gate は `manual` であり、2026-09-06 時点で
"awaiting a review from the repo authors" のままである (トークンは正常で、同じもので
`google/gemma-3-270m` は 200 を返す)。承認が下りたら `rake oracle:llama3` と
`rake oracle:llama3_forward` を走らせる。

**待つ間に、構造だけは確かめた。** 同じモデルの再アップロード (`unsloth/Llama-3.2-1B`) の
safetensors ヘッダに対して、この記述は **146 個のテンソルに過不足なく一致する**
(欠けも余りも形の食い違いも無し、rope ノード 32 個がそれぞれ 32 個の周波数を持つ)。
`rope_scaling` が唯一の障害だったという見込みは当たっていた。**これを oracle として記録は
しない。** 再アップロードは公式のファイルではなく (`unsloth_fixed: true` と `pad_token_id`
の追加がある)、artifact が名指すのは公開されたモデルでなければならない。

sliding window は断ったままである。こちらは seq が window を超えない限り causal と厳密に
同じなので、性質が違う (別の節にする)。

### 15.73 upstream mlx-rs へ戻した(2026-09-21)

`notes/plan-upstream-mlx-rs.md` の移行。OminiX-MLX の fork をやめ、crates.io の
`mlx-rs 0.32.0` / `mlx-sys 0.6.0` を使い、prebuilt MLX は mlx-c の
`MLX_C_USE_SYSTEM_MLX` 経由で渡す。§5 が「pinned git」に変えたときに失った
「刈り込みとローカルパッチ」ではなく、**fork を持つ理由そのもの**が消えたための変更である:
fork が必要だったのは upstream が MLX 0.32 に追随していなかったことと、Xcode なしの
経路が無かったことで、いまは `MLX_C_USE_SYSTEM_MLX` が後者を upstream 無改造で与える。

**コードに入ったもの。**

| | |
| --- | --- |
| `engine/Cargo.toml` | `mlx-rs = "=0.32.0"`(features は `safetensors`)、`mlx-sys = "=0.6.0"`。移行が落ち着くまで完全固定 |
| `Cargo.lock` | OminiX の git URL が消え、registry の 0.32.0 / 0.6.0 になった |
| `engine/Cargo.lock` | **削除**。workspace member なので cargo は root lock だけを使い、この中古は OminiX の commit を名乗ったままだった |
| `engine/build.rs` | 記録するのは rev ではなく version (`mlx_rs` / `mlx_sys`)。metallib の在り処は `MLX_RS_METAL_PATH`(無ければ従来どおり profile dir) |
| `lib/torobi/mlx_prebuilt.rb` | 「prebuilt の準備」から「**system MLX prefix の取得と検証**」へ。`MLX_PREBUILT_PATH` は消え、`TOROBI_MLX_PREFIX` が手元ビルド用の逃げ道 |
| `ext/torobi/extconf.rb` / `Rakefile` | cargo に `CMAKE_TOOLCHAIN_FILE`(生成した toolchain file)、`MLX_RS_METAL_PATH`、`-L native=<prefix>/lib` を渡す |

**API の差は 4 つ**だった。OminiX の rev は upstream の少し手前を指しており、読んで見つけた
2 つは動いた (`interp.rs`): `scaled_dot_product_attention` に attention sinks の引数が
増えていた (`None`)、`ops::stack` は axis を要求するようになっていた (`0`)。残り 2 つは
コンパイル時に出た deprecation で、`concatenate_axis` → `concatenate`、`Array::item` →
`item_cast` に置き換えた。§4.3 に挙げた API は他にすべて upstream にあった。

**ビルドして確かめた。** mlx-prebuilt が `c74db530` から MLX 0.32.2 の archive を作ったので、
それを展開した prefix を `TOROBI_MLX_PREFIX` に指して、**Metal toolchain 無しで**通した
(MLX は source build されず、`find_package` が見つけたものを使う)。

| | |
| --- | --- |
| `cargo check --workspace` | 通る (warning ゼロ) |
| `cargo test -p torobi-engine` | **132 件全て通る**。MLX の Metal kernel がこの機械で動く |
| `rake rust_test:facade` | 41 件が並列で通る |
| `rake test` | **348 件通る / 2 skip** (skip は checkpoint の要る parity) |
| `rake engine:check` | 閉形式と一致 (max&vert;Δ&vert; 2.84e-08、MLX 0.30.1 のときと同じ数字) |
| `rake parquet:test` | 通る |

**ビルドが 2 つの穴を教えた。**

1. **mlx-c は examples を既定でビルドする。** `MLX_C_BUILD_EXAMPLES` が既定 ON で、
   `example-gguf` / `example-safe-tensors` が MLX の vendored `gguflib` をリンクしようと
   する。system MLX ではその木が無いので `_gguf_*` の未定義で cmake が止まる。
   **library には要らない**ので、toolchain file に `set(MLX_C_BUILD_EXAMPLES OFF)` を足した。
2. **metallib は CLI バイナリの隣にも要る。** `build.rs` は test binary の `deps/` だけに
   link していたが、`torobi-engine` は `target/<profile>/` から走るので、そちらにも
   link するようにした。`engine:check` が最初これで落ちた。

`mlx-sys` が `libgguflib.a` の link search を `_deps/mlx-build/mlx/io` に決め打ちしている
懸念は、prefix の `lib/` を `RUSTFLAGS` で足すことで解けた (バイナリがリンクして動く)。

**`requires` が名指すのは mlx-c の commit であって `v0.6.0` タグではない。** mlx-sys 0.6.0 が
pin するのは `c74db530` (v0.6.0 の 7 コミット先) で、タグの `v0.6.0` は MLX **0.31.1** を
pin する。しかもその 7 コミットは `mlx/c/*.h` (`ops.h` / `fast.h` を含む) を触る。つまり
タグからビルドしたものは 0.6.0 と名乗ったまま**別の世代**であり、§15.42 で失敗したのと
同じ種類のずれになる。`c74db530` からビルドしたものだけを受け入れる (前方一致なので
短縮 SHA でも完全 SHA でも通る)。

**release を打って、さらに 2 つ見つかった。**

1. **`rake mlx:pin` は pin を動かせなかった。** `PIN` をロード時に定数へ読んでいたので、
   タスクが JSON を書き換えても `ensure!` は**古い archive** を検証していた (同じ release を
   2 回 pin する分には気付かない。§15.43 の試験はまさにそれだった)。pin を**呼び出し時に
   読む**ように直した。これで「別の release へ移す」が実際に動く。
2. **`mlx-prebuilt` の workflow 既定が古かった。** リポジトリ側の `release.yml` が
   `MLX_C_REF` の既定を `v0.4.1` のままにしていた。tag push では `github.event.inputs` が
   空なのでそれが使われ、`v0.6.0.0` の release は MLX 0.30.1 / mlx-c 0.4.1 で作られた。
   `requires` はそれを拒否する (正しい動作)。workflow の既定を `c74db530` に直して
   再リリースする必要がある。

この状態の release に対して `rake mlx:pin[v0.6.0.0]` を走らせ、**v0.6.0.0 を取得し、
digest を通し、世代で拒否し、pin を元に戻す**ところまで確認した。ガードは実 release に
対しても効いている。

**正しい世代で打ち直して、ダウンロード経路も確かめた。** `v0.6.0.0` が MLX 0.32.2 /
mlx-c `c74db530` で再リリースされたあと (`rake mlx:pin[v0.6.0.0]` が成功し、asset も
`mlx-v0.32.2-mlxc-c74db5307cc8…` になった)、キャッシュを消して `bundle exec rake` を
走らせ、release からの**ダウンロード・digest 検証・展開・prefix の確認・世代の確認**を
1 回通した。`rake smoke` も通り、隔離した GEM_HOME に install して checkout の外から
1 step が動いた (10.625 → 1.449985、§15.26 と同じ数字)。**これで移行の出口条件
(notes/plan-upstream-mlx-rs.md §16) はすべて満たした。**

### 15.74 gradient clipping と、それを測る目(2026-09-21)

ModernBERT-base の候補選択 fine-tune(§「候補選択 fine-tuning 計画」)を Torobi で組む検討で、
学習アルゴリズム側に 1 つだけ欠けが見つかった: **global-norm の gradient clipping**。
AdamW も warmup+decay もあるが、ノルムで勾配を切る口が無かった。それを足した。

**ノルムは f32 で取る。** 勾配が bf16 でも、ノルムだけは f32 で計算する。bf16 の二乗は
指数部を外れやすく、**clipping の判断はその 1 つの数の上で行われる**ので、精度を落とす
場所ではない。`optimizer::global_norm` が全パラメータの勾配を 1 つのノルムに畳み、
`optimizer::scaled` が同じ係数を全部に掛ける。方向は動かず、長さだけが cap に収まる。

**上限は optimizer の設定として持つ。** `optimizer: { kind: :adamw, lr:, clip: 1.0 }` で開き、
`adjust(clip:)` で動かす。`lr` と同じ棚に置いたのは、manifest が既に optimizer の設定を
記録しているからである(§11.2)。resume は同じ clip を要る(lr と同じ厳しさで照合する)。
`adjust(clip: nil)` が「cap を外す」、キーを渡さないのが「触らない」なので、`adjust` は
`clip` だけ sentinel で受ける。journal には `1.0` も `null` も残る。

**ついでに 2 つ入った。どちらもノルムを取るなら無料である。**

| | |
| --- | --- |
| **`grad_norm` が読める** | 直前の step の勾配ノルム(clipping の前)。`Session#grad_norm`、NaN は「まだ step が無い」と「step を取らなかった」。§8.3 A が「grad norm を読む」と書いていた口に実体が入った。clipping は cap を超えたかを黙って隠すので、見えることは clipping の一部である |
| **非有限な勾配の step を取らない** | これまで見ていたのは非有限な loss だけだった。loss が有限でも勾配が非有限になる経路はある(sqrt の 0、log の 0)。ノルムを取ると分かるので、非有限 loss と同じ扱いにした。counter と RNG は進み、parameter と slot は動かない |

`accumulate` / `apply!` ともそのまま噛み合う。部分の勾配は足され、`apply!` が `advance` を
呼ぶので、**clipping は和に対して 1 回**掛かる(部分ごとではない)。

**`param_norm` も入れた。** §8.3 A のもう半分(「grad / param norm を読む」)。ただし
これは step では誰も読まないので、毎 step 持たずに**呼んだときに全重みを畳む** on-demand に
した。MLX に触れる以上 gate を通り、step 中に別スレッドから呼べば `Busy` を返す(フックは
step 境界で走るので、そこが正しい呼び場所)。frozen も数えるので「モデルの大きさ」であって
「いま学習しているものの大きさ」ではない。ノルムの実装は勾配と共有していて、f32 でない
ときだけ cast する(f32 の勾配はそのまま)。

検査は Rust 6 件(ノルムが全勾配のものであること、方向が変わらずノルムが cap になること、
設定が serde で往復すること、param norm が全重みのもので step で動くこと)+ Ruby 3 件
(clipping 後の step が `lr * clip` のノルムを持つこと、`grad_norm` が読めて clip が journal に
残ること、`param_norm` が全重みのもので step で動くこと)。Rust 138 / Ruby 351 が通る。

### 15.75 mlx-c を直接バインドした(2026-09-23)

Linux + NVIDIA で学習を回すために crates.io の mlx-rs へパッチを当てた(§15.73 の続き)が、
ビルドスクリプトを直しても Rust 側が x86_64 でコンパイルできなかった。`mlx/c/half.h` が
`float16_t` / `bfloat16_t` を ARM でしか定義せず、それに依存する 4 関数
(`mlx_array_{item,data}_{float16,bfloat16}`)が x86_64 に存在しない。mlx-rs はこれらを
無条件に使う。mlx-rs 側で直すと `ArrayElement for f16` がプラットフォームで有無の変わる
公開 API になり、他人のクレートに求める変更ではない。engine が使っていたのは mlx-rs の
2〜3% だったので、mlx-c を engine 自身がバインドすることにした
(`notes/plan-mlxc-migration.md`)。

- `engine/build.rs` が prefix のヘッダから bindgen で生成し、同じ prefix の `libmlx.a` /
  `libmlxc.a` / `libgguflib.a` をリンクする。アーキテクチャ依存の 2 型 4 関数は blocklist で
  外すので、生成物は両プラットフォームで同じ。cmake も mlx-c のソースも要らない
- `engine/src/mlxc/` は mlx-rs と同じ名前・引数順・モジュールパスにした。engine 側の変更は
  `mlx_rs::` を `crate::mlxc::` に置き換えただけ。どの mlx-c 関数を呼ぶかの対応表は
  `docs/vendoring.md` の「mlx-c, call by call」
- エラーハンドラはシムが自分で登録する(mlx-c の既定は `exit`)。クロージャのパニックは
  Rust 側で元の payload のまま再開するので、runtime の gate が poison される規則は変わらない
- mlx-rs と挙動を変えたのは、鍵の無い乱数を受けない、空配列の `as_slice` が空を返す、
  `gelu_approximate` を compile しない、の 3 点
- `build_info` は `mlx_rs` / `mlx_sys` の版ではなく、prebuilt の `MANIFEST.txt` が名指す
  MLX の版と mlx-c のコミット(`mlx`、`mlx_c`)を報告する
- workspace の `[patch.crates-io]`、`takahashim/mlx-rs` の fork への依存、toolchain file、
  `CMAKE_TOOLCHAIN_FILE`・`MLX_RS_METAL_PATH`・`RUSTFLAGS -L` の受け渡しは全て消えた

検証。mlx-rs がリンクされている間、同じ入力で両方を呼んでビット単位で比べた(自由関数、
f32 と bf16 の gelu、3 種のマスクの SDPA とその勾配、safetensors の相互読み書き)。seed 42 の
乱数は mlx-rs で引いた値をテストに固定した。差し替えの前後で、閉形式チェックの出力が同一、
ruri-v3-130m の 302 トークンの forward・3 step の損失・3 step 後の重みの SHA-256 が一致した。
Rust 174 / Ruby 373 が通る。

### 15.12 レビューの残りを片付ける(2026-09-03)

engine のレビューで 🟡 に残していたものを、Runtime の移動と同じ波で処理した。

| | 直し方 |
| --- | --- |
| dtype 語彙が `tensor` と `checkpoint` に分かれ、**内容もずれていた** (checkpoint は `f16` を書けるが graph はその名前を解決できない) | `tensor::VOCABULARY` を単一の表にし、`dtype_named` / `dtype_spelling` を両向きの読み出しにした。語彙外の dtype は綴りを発明せず、checkpoint 書き込みを**拒否する** |
| `checkpoint::write` が 100 行の手続き | `Manifest::of` / `lay_out` / `publish` に分けた。`write` は「並べる、読み戻す、名前を渡す」の 3 行になった |
| `state::restore` が検証と commit を同居させ、不変条件がコメントでしか表現されていない | `accept` が `Restored` を返し、`restore` はそれを commit するだけになった。**全部の検査を通らないと `Restored` は存在しない**ので、不変条件が型の事実になった |
| `Plan` が「open で確定」と言いながら `input_names` を step ごと、`node_names` を 1 関数内で 2 回計算していた | 両方を `open` で確定してフィールドに持つ |
| `TrainState` の `params` / `argnums` / `rng` が pub で、`Session` が 3 つ掴んで executor を組み立てていた | `Pass<'a>` ビュー 1 つに畳み、3 フィールドを private に戻した。`differentiate` の引数も 6 個から 4 個へ |
| `Session::read_manifest` が session の関連関数 | `checkpoint::read_manifest_json` へ移した |

`interp` の op 事前解決 (文字列 match と JSON 属性参照が step ごと) と、checkpoint
読み戻しのコストは M3a / M3b の判断として残している。前者は model import で
ノード数が 3 桁になってから、後者は実測してから決める。**両方とも片付いた**
(§15.15 と §15.27)。

### 15.44 学習結果を HF / sentence-transformers で書ける(2026-09-03)

M3b / M4 を進めるうちに「学習結果を出力できない」ことが欠けとして出た。checkpoint
は run の record であり optimizer 状態・RNG・counter を含むので、serving (kohagi-serve)
へ渡すには **既知の配置に置き直す**必要がある。§14 の「Torobi の出力 (HF 配置 fp32
safetensors + 1_Pooling)は無変換で載る」を満たす出口を `Session#export_model!` として
追加した。

- engine に `TrainState::export_model` (state.rs) と `Session::export_model` (session.rs)。
  **GraphConfig のモデル名を parameter path から剥がす**ので、`encoder_prefix: "model"`
  で作った ModernBERT は `student.model.embeddings.*` → `model.embeddings.*` になり、
  公開された配置 (safetensors key) と 1:1 で並ぶ。非 f32 は f32 へ変換する。
- Ruby 側は `Session#export_model!(dir, model:, pooling:, pooling_dim:, config_json:)`。
  モデル名を省略できるのは**単一モデルのときだけ** (`@provenance["config"]["models"]`)。
  `Torobi::Export` (export.rb) が modules.json / 1_Pooling/config.json /
  config_sentence_transformers.json を書き、`config_json` を渡すと config.json を
  そのまま置く。
- これは checkpoint ではない。optimizer 状態・RNG・counter は無いので、**serve する
  ものを reset なしに直せる**。保存は名前の剥がししかせず、値は f32 への変換のみ。
- 検証: Ruby 6 件 (`test/export_test.rb`、prefix 剥がし / pooling :cls / :mean /
  dim 必須 / 曖昧名 / 未知モデル拒否、**export した safetensors を `pretrained:` で
  読み戻せて値が一致**)、engine 4 件 (state 2 + session facade 2)。`load_safetensors`
  で読むと `__metadata__` が `null` で入る (mlx-rs の仕様) ことに注意。

この時点で Ruby 231 件 / Rust 121 件 (lib、`--test-threads=1`)。

### 15.76 QLoRA、Phase 0 と Phase 1(2026-11-08)

計画と仕様は docs/qlora.md。ここには段取りの結果だけ書く。

**Phase 0。** `engine/src/mlxc/quantized.rs` に `quantize` / `dequantize` /
`quantized_matmul` の 3 束縛。`mlx_optional_int` は struct の値渡しで、bindgen が
そのまま出した型に `{ value, has_value: true }` を詰めるだけだった(§6 の懸念は杞憂)。
`libmlx.a` の CUDA カーネルは `affine_quantize<bf16|half, 32|64|128, 2..8>` が全部
実体化されていて、qlora.md §2.3 で「見えない」と書いた g64 もあった。テストは
往復誤差、packed と dequantize → matmul の一致、x の勾配、**weight の勾配は MLX が断る**、
**scales / biases の勾配は MLX が返す**(方針として Torobi が断る)、の 6 つ。

**Phase 1。** 足したのは op 1 つ(`quantized_matmul`)、dtype 1 つ(`u32`)、読み込みの
規則 1 つ(qlora.md §3.4 (A'))。設計で 2 つ変えた。

- (A') の `group_size` / `bits` は graph から渡さず、**ファイルの形から逆算する**。
  packed `[d_out, d_in × bits / 32]` と宣言 `[d_out, d_in]` で bits が、scales の
  `[d_out, d_in / group_size]` で group_size が決まる。ファイルがどう量子化されたかを
  知っているのはファイルだけで、graph に書かせると 2 つの真実ができる。
- `Source::materialize` は `self` を消費する。ファイルの配列ハンドルは map から
  `remove` して parameter に渡し、eval の前に source ごと手放す。dequantize した
  embedding の元の packed が、eval が終わっても map に残る形を塞いだ。

`fetch` は packed を dequantize した f32 を返す(Phase 3 から前倒し)。そのために
`Plan` が `quantized_matmul` の入力を parameter node まで辿って、packed → (scales,
biases, quantization) の表を持つ。`put` と `export` は u32 を断り、`param_norm` は
u32 を除く。`thaw` は candidates(宣言 trainable)だけを動かすので、u32 には元から
届かない。`GraphConfig` は「u32 が trainable」を、`Weights#check_fresh!` は
「fresh: が u32 を名指す」を断る。

数字: Qwen2.5-0.5B の宣言は bf16 0.92 GiB → 4 bit g64 で **0.44 GiB**(embedding は
bf16 のまま。全部 4.5 bit なら 0.26 GiB だが、embedding は量子化しない)。テストは
Ruby 15 件(全部 engine 無しで走る)、Rust 14 件。

**Phase 2。** 同じ日に。`quantized_on_read`(`plan.rs`)が (B) の規則で、(A') と鏡像に
なった: (A') は「宣言が数値、ファイルが packed」で dequantize、(B) は「宣言が packed、
ファイルが数値」で quantize。どちらを見ているかは `Plan.packed`(`quantized_matmul` の
入力を parameter node まで辿った表)で判る。module ごとに 1 回量子化して 3 つの宣言に
配るキャッシュは `Source::Pretrained` に置き、`materialize` が source を消費するので
eval の前に消える。テストは bit 一致(同じ MLX の `quantize` と)、形の不一致の拒否、
開いた直後の常駐が bf16 全体より小さいこと、の 3 本。これも未実行(下)。

**Phase 3。** export の出口を 2 つ。`export_adapter!` は adapter だけを PEFT の綴り
(`base_model.model.{path}.lora_A.weight`)で `adapter_model.safetensors` に書き、Ruby が
`adapter_config.json` を添える(`r` / `lora_alpha` / `target_modules`)。`export_model!(merge:
adapter)` は `W + scale × B A` を f32 で書いて A / B を落とす。packed の重みはどちらの
経路でも dequantize した数になり、scales / biases は書かない。§15.68 以来の
`refuse_adapted!` は `merge:` 無しのときだけ残り、メッセージが 2 つの出口を名指す。
テストは Rust 3 本(merge の手計算 [6.5, 11]、PEFT の綴り、packed の dequantize)と Ruby
(engine 無しで config の形、engine ありで読み戻し。後者は未実行)。

**GPU での初回(同日、`rake rust_test`)。** 204 本中 198 本が通った。落ちた 6 本の原因と
直しは qlora.md §9。設計に関わるのは 1 つだけで、`to_tensor` で u32 を断ったのは
行き過ぎだった: MLX の RNG キーが u32 で、境界を f32 として渡っている。「packed は
境界を渡らない」は `fetch` が dequantize することで言えていて、`to_tensor` が言うことでは
なかった。scales / biases の勾配を MLX が返す、という記憶に基づく行は通った。

2 回目の `rake rust_test` で 204 本全部が通った。メモリのテストはポーリングで収まった
ので、ファイルの配列を握っているものは無い。

**まだ確かめていないこと。** この作業は GPU の無い Linux の箱で行い、Rust は
`cargo check --tests` まで(CI の ubuntu と同じ「bind まで」、link はこの箱では
CUDA のライブラリが入らず未確認)。Rust のテストは GPU 機で通った(上)。残るのは
`mlx-community/Qwen2.5-0.5B-Instruct-4bit` の inventory(`rake oracle:qwen2_4bit`)と
mlx-lm との forward の比較(`rake oracle:qwen2_4bit_forward` → `test/qlora_test.rb`)、
7B / 32B の実測、PEFT での読み戻し。手順は揃えてあり、数字だけが無い。qlora.md §9。

**分割 checkpoint(同日)。** 7B を開くのに要った。Hub の Qwen2.5-7B は 4 つの safetensors と
`model.safetensors.index.json` で、engine の `read_safetensors` が index(かそれを持つ
ディレクトリ)を受けて shard を 1 つの map に合わせる。同じ名前が 2 つの shard にあれば断る。
`pretrained:` にディレクトリを渡せるようになったのはこの副産物。計測は
`tools/qlora_memory.rb`。


### 15.77 bf16 と宣言したモデルが f32 で計算していた(2026-11-09)

§15.51 で bf16 を足したとき、確かめたのはパラメータが bf16 で持たれ、メモリが半分に
なることだった。活性の dtype は確かめていなかった。QLoRA の計測(qlora.md §9)で、bf16
の run の step の peak に全 linear の重みの f32 コピーが乗っていることが分かり、辿ると
engine が数値の定数を f32 の配列で作っていた。MLX の配列は型が強いので bf16 × f32 は f32
で、`rms_norm` の eps から先は活性がすべて f32 になっていた。IR は bf16 と言い続けていた。

直したのは 3 つ。定数は入力の dtype で作る。norm と rope は f32 で計算して入力の dtype に
戻す。sdpa の mask は scores の dtype に揃える。そして、これが本題だが、**engine が各ノードの
出力 dtype を IR の宣言と照らして、違えば断る**。§15.51 のテストが通ったのは、確かめて
いないものが壊れていたからで、「IR が言う dtype と engine が計算する dtype は同じ」という
契約は、言葉ではなく検査で持つ。

検査を入れた最初の `rake test` で、同じ種類がもう 1 つ見つかった。optimizer の更新は学習率と
moment が f32 なので、bf16 のパラメータは 1 回目の step で f32 になり、以後そのままだった。
更新は f32 で計算してパラメータの dtype に戻し、moment は最初から f32 で持つ(bf16 の 8 bit
では平均を取れない。どのみち 1 step 目で f32 になっていた)。QLoRA の比較の run では、bf16 の
adapter が 1 step 目から f32 で学習していたことになる。

### 15.78 LoRA に dropout を足した。累積の各 part は別のマスクを引く(2026-11-29)

§15.50 は adapter に dropout を入れなかった。PEFT にはあるが LoRA の意味の一部ではなく、乱数を
引くグラフは 2 度 back-propagate できない(`GradCache`)ためだった。rpeft(Ruby の LoRA
fine-tuning、`lora_dropout` の既定は 0.05)を Python なしで動かすには、その値を無視するか断るかを
決めずに済ませたい。`Torobi::LoRA.new(dropout:)` を足した。既定は 0 で、0 のときはグラフに何も
足さない(digest も変わらない)。

- adapter の入力を f32 に広げた後、`A` に読ませる前に `dropout` を掛ける(PEFT の
  `lora_B(lora_A(dropout(x)))`)。f32 で掛けるので bf16 のモデルや QLoRA でも §15.77 の dtype の検査に触れない。
  adapter された linear ごとに別のマスク。評価と推論は乱数を渡さないので素通し(これは前からの engine の性質)。
- `Export.adapter_config` の `lora_dropout` が実際の値になった(以前は 0.0 固定)。
- **`GradCache` は dropout のあるグラフを断る。** 各 part を 2 度エンコードして 2 度が一致するのが前提なので、
  コメントに書いてあるだけだった条件をコードにした(`GraphConfig#random?`、`Session#random?`)。
  LoRA に dropout を付けると破るのが簡単になるので。
- **既存の問題を 1 つ直した**: 勾配の累積(`accumulate`)の各 part は、その step の乱数をそのまま使っていた。
  乱数は step を進めるときにしか進まないので、1 つの batch を 4 つに分けると 4 つとも同じマスクを引いた
  (形が同じならビット単位で同じ)。dropout を使う人がいなかったので表に出ていなかった。2 つ目以降の part は
  step の鍵と何個目かから別の鍵を作る(`mlxc::random::part`、`State::part_rng`)。1 つ目は step の鍵のままなので、
  1 part の step は以前と同じで、再開した run が通しの run と同じマスクを引く性質も保たれる。PEFT / HF Trainer は
  part ごとに別のマスクを引く。16 GB の Mac で rpeft の既定(batch 4、max_length 512)を回すと累積が要るはずで、
  まさにこの使い方になる。
- 確認: Rust のテスト `the_parts_of_an_accumulated_step_draw_other_masks`(修正を外すと落ちる、戻すと通る)。
  Ruby のテスト 4 つ(0 のグラフが変わらない、範囲、評価は素通しで学習は毎回別のマスク、`GradCache` の拒否)と、
  書き出した config の値。PEFT の乱数とは作り方が違うので、同じマスクにはならない。

### 15.79 adapter が埋め込みの行を学習する。`LoRA.new(tokens:)`(2026-11-29)

rpeft(Ruby の LoRA fine-tuning)は、base モデルを messages で学習するとき、chat template の終わりのトークン(`<|im_end|>`)の埋め込みの行も学習する
(PEFT の `trainable_token_indices`)。LoRA だけでは、base が一度も出さなかったそのトークンを出すようにならないためで、返答が終わらなくなる。
rpeft-torobi は、torobi にこれが無いので、その場合を断っていた(docs/rpeft-torobi.md §5.5)。

- **行は「テーブルの行 + 差分」で持つ。** PEFT は行そのもの(`trainable_tokens_delta`、テーブルの行で初期化)を学習し、merge は置き換える(`index_copy`)。
  こちらは差分を 0 で初期化して、チェックポイントから行を写さずに始められるようにした。境界(adapter の書き出しと読み込み)で変換する。
- **グラフの中だけで作る。engine には 1 行も足していない(書き出しでの除外を除いて)。** 入力の id と行のトークンが一致するかは `relu(1 - |id - token|)`
  (整数では一致で 1、他で 0)で作り、`reshape`、`mul`、`slice`、`add` で足す。出力側は、隠れ状態と差分の積を、そのトークンの列(`[vocab]` の連番 `token_columns`
  との同じ式)に足す。バッチに足すのは、その連番(`Llama.batch(config, rows, seq:, adapter:)` が入れる)だけ。
- **tied のときは同じパラメータを入力と出力で読む**(`parameter` で 2 回)。untied のときは出力層に別の差分(`lm_head.trainable_tokens_delta`)を持つ。rpeft の
  `_token_rows` と同じ規則。
- **確認の中心**: 差分を足したグラフの logits が、テーブルの行を直接置き換えたモデル(adapter なしで読んだもの)の logits と、tied でも untied でも 1e-5 で一致する。
  差分 0 なら、足さないモデルと完全に同じ。学習は行とアダプタだけを動かし、テーブルは動かさない。
- **書き出し**: `export_adapter!` は PEFT の形(`base_model.model.<module>.token_adapter.trainable_tokens_delta`、テーブルの行 + 差分)を adapter_model.safetensors に足し、
  `adapter_config.json` に `trainable_token_indices` を書く(tied は id の列、untied は module 名 → id)。`export_model!(merge: adapter)` は、行を書き出す前にテーブルに足し、
  書き出した後で元に戻す(run は続けられる)。モデルの safetensors に delta は入らない(engine の `export_model` が除く)。merge に数値の scale だけを渡すと断る。
- **まだ**: adapter の読み込み(`import_adapter!`)で行を読む(`adapter-import` ブランチの後)。bf16 のテーブルへの `put`。

### 15.80 merge 済みのモデルを bf16 / f16 で書き出せる(2026-11-29)

`export_model!` は全パラメータを f32 にして書いていた(§15.50 の merge も)。bf16 の base でも、merge 済みは f32 になり、大きさが 2 倍になる(0.5B で 2 GB、7B で 30 GB)。
rpeft の `merge_and_unload` は `dtype="auto"` で base の型のまま書く。`export_model!(dir, dtype: :bf16)`(`:f32` が既定、`:f16` も)で、engine が型を
変えて書く。merge は f32 で計算してから、書く型に **1 回だけ**丸める。

- engine: `export::write_as(…, dtype)`(`write` は f32 でそれを呼ぶ)と、名前から型を引く `dtype_named`、Session の `export_model_as`、拡張の `export_model` が 4 引数に。
- 検査: Rust で 3 つの型(型が読み戻した配列の dtype、値は 6.5 と 11 が 3 つの型で正確)、Ruby で書いたファイルのヘッダの dtype と、bf16 と f16 のデータの大きさが等しく f32 より小さいこと、
  3 つ以外の型を断ること。

### 15.81 軽いチェックポイント(2026-11-29)

rpeft-torobi の LoRA 学習では、学習するのは LoRA の行列(数 MB)だけだが、`checkpoint!` は全パラメータを書く。
0.5B で約 1 GB、5 回の保存でディスクが溢れかけた。

`checkpoint!(dir, light: true)` は学習中のパラメータとそのオプティマイザ状態だけを書く。
manifest の `parameters[].saved` に書いたかどうかを残す(無いものは書いたとみなすので、既存のチェックポイントはそのまま読める)。

`restore` は書かれなかったパラメータをセッションが開かれたときのまま残す。
形と dtype は manifest と突き合わせる。
値そのものは検証できないので、同じ重みでセッションを開くのは呼び手の責任とした(config の digest は重みを含まない)。
書かなかったパラメータがこのセッションで学習対象なら拒否する(モーメントの帰る先がない)。

### 15.82 トークン行つきのアダプタを読み戻す(2026-11-29)

15.79 で書き出せるようになった `trainable_token_indices` を、`AdapterFile` と `import_adapter!` が読む。
`trainable_token_indices` はリストでも dict(モジュール名ごと)でもよい。
PEFT のファイルには差分ではなく置き換えた行そのもの(`token_adapter.trainable_tokens_delta`)が入っているので、
セッションが持つ差分(表の行との差)に直して取り込む。
宣言したアダプタのトークンがファイルと違えば、rank や alpha と同じく拒否する。
`lora_dropout` も `LoRA#dropout` に読む。
