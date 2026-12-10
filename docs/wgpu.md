# Torobi wgpu(Vulkan)バックエンド 仕様と計画

- Status: **実装済み**。Phase 0〜6 を終え、0.2.0(2026-12-09)で Linux の gem はこの backend になった。
  §0〜§8 は書いた時点(2026-12-06)の計画のまま残し、何をしてどうなったかは §9 の記録に書く。
  開いている項目は §9 の末尾「残っていること」
- Date: 2026-12-06(計画)、2026-12-09(Status の更新)
- 対象: `notes/vulkan-backend.md`(2026-12-02 のメモ)が「道 A(burn)」を推奨していた件。
  本計画はそれを覆して **道 B の変形**(wgpu 直叩き、ただし逆伝播は engine が plan 時に
  グラフ変換で作る)を採る。理由は §1.4
- 前提: Ruby が言語を所有し、Rust は実行だけを所有する(plan.md の原則)。IR は変えない

## 0. 要約

MLX はカーネルと自動微分と optimizer の算術を担っていて、engine の値の型は
`mlxc::Array` そのものである。これを Linux の GPU(Radeon 780M、そして Vulkan を持つ
NVIDIA)で動かすために、engine に **backend の境界**を入れ、MLX をその 1 つに格下げし、
もう 1 つを **wgpu 上の自前カーネル**で書く。

一般の学習フレームワークを作る話にはならない。**torobi のグラフは静的**で(`GraphConfig`
は open 時に確定し、走っている間は変わらない。`engine/src/plan.rs` 冒頭)、逆伝播は
実行時のテープではなく **plan 時に forward のグラフから逆向きのグラフを生成**すれば足りる。
生成した逆向きグラフは forward と同じ語彙に十数個の内部 op を足したもので書けるので、
backend に求めるのは「**forward の primitive 50 個ほどを実行できること**」だけになる。
自動微分と optimizer は torobi のものになり、どの backend にも依存しない。

順序は 6 段(§5)。(0) bear1 で wgpu の能力と GEMM の速さを測る、(1) backend の境界を
入れる(MLX のみ、挙動不変)、(2) 自前の backward を **MLX の上で** MLX の自動微分と
突き合わせる、(3) wgpu backend を forward だけ起こして f32 の oracle を通す、(4) wgpu で
学習し Mac と同じ結果に届く、(5) GEMM と融合カーネルで速くする、(6) Linux の配布を
MLX CUDA から wgpu に切り替える。各段の出口を先に書く。

Mac は MLX のままである。wgpu は Metal でも動くので **Mac で 2 つの backend を並べて
比べられる**が、Mac の実行系を置き換える動機は無い。

## 1. 目的

### 1.1 何を可能にするか

- **手元で動く Linux。** bear1(Ryzen 7 8745H、Radeon 780M、64 GB、GTT 約 30 GiB、Mesa RADV)
  で torobi の学習が走り、開発中に毎日 oracle と照合できる。今の Linux 経路(MLX CUDA)は
  手元に機材が無く、`docs/qlora.md` の Linux の行は全て未実測、CI は bind と link で止まる。
- **NVIDIA は Vulkan で。** NVIDIA のドライバは Vulkan を標準で持ち、cooperative matrix
  (tensor コア)は `VK_KHR_cooperative_matrix` を通して Turing 以降で届く。CUDA toolkit、
  cuDNN、OpenBLAS、JIT ヘッダ(plan.md §11 の表)を利用者に要求しなくなる。
- **CI で実行まで回る。** Vulkan には lavapipe(ソフトウェア実装)があり、GitHub の ubuntu
  ランナーで数値テストを走らせられる。opokay が `OPOKAY_SOFTWARE_GPU=1` でやっていること。
- **MLX の CUDA 経路に計画を乗せない。** 上流は動いている(2026-05 に全テストが通り、PyPI に
  `mlx[cuda]` がある)が、torobi から見た CUDA は二級である: mlx-c の `half.h` は ARM 限定、
  `affine_quantize` の g64 が無い、f32 matmul の既定が TF32 で Metal と数値が揃わない、
  そして一行も GPU で走らせたことがない。

### 1.2 何を対象にするか

今の torobi が Mac でやれていること: 130M〜1.5B の encoder / decoder の fine-tune、蒸留、
LoRA。bf16 の base と QLoRA(4 bit base)は §3.5 の制約つきで後段。3B / 4B が 780M に載るか
の見積もりは `notes/vulkan-backend.md` の表(seq 2048 で 18〜24 GiB)で、GTT 30 GiB に収まる。

速さは計算律速である(推論の帯域律速と違う)。780M は RDNA3 の 12 CU、行列コア付きで
f16 の実効 2〜4 TFLOPS と見て、LoRA は 1 トークン約 4 × パラメータ数 FLOP なので
0.5B で 1,000〜2,000 tok/s、3B で 150〜300 tok/s が上限の目安(§5 Phase 0 で GEMM を測って
置き換える)。11/9〜10 に PyTorch の CPU で回した LoRA より速いことは確かである。

### 1.3 なぜ今か

- 11/4〜11/10 の推論側の計測で、この箱の GPU の使い方(RADV、`sg render`、GTT 上限)は分かった。
- opokay が wgpu 30 で 780M の cooperative matrix を使う GEMM、デバイス能力の判定、
  カーネルのキャッシュと特殊化を既に持っている(`crates/opokay-gpu`、8,700 行)。土台は流用できる。
- MLX CUDA の pin を保ちつつ Linux の計画を増やすほど、検証できない経路への依存が増える。

### 1.4 burn / cubecl ではなく wgpu 直叩きである理由

`notes/vulkan-backend.md` は burn を推奨した。覆す理由は 3 つ。

1. **依存の薄さ。** burn は burn-tensor、burn-autodiff、burn-fusion、burn-cubecl、cubecl、
   cubecl-wgpu を経て wgpu に着く。6 層が全部 0.x で動く。torobi は fork を 2 回抱えて
   「退出条件を入口の前に書く」流儀に至った(`docs/vendoring.md`)。wgpu は 1 層で、opokay が
   30 系を追従していて動き方が分かっている。
2. **使う部分が薄い。** backward を plan 時のグラフ変換にすれば自動微分は要らず、optimizer は
   `optimizer.rs` に、Session と State は torobi にある。burn から使うのは Tensor の演算と
   GEMM だけになり、大きな crate の薄い切れ端のために全層を抱える格好になる。
3. **再現性。** torobi は seed と記録で run を再現する。burn の autotune は実行時に
   カーネル実装を選び、数値が環境で僅かに変わる。wgpu 直叩きなら shape ごとにどのカーネルが
   走るかは plan 時に決まり、記録に残せる。

burn の厚さが効くのは GEMM の速さだけで、それは Phase 5 で測ってから困る場所である。
困ったら cubecl のカーネルをその 1 系統だけ借りる逃げ道が残る(§7)。

## 2. 現状

### 2.1 engine の中で MLX が担っているもの

| 役割 | どこに | 備考 |
| --- | --- | --- |
| 値の型 | `mlxc::Array` を interp / executor / state / optimizer / plan / export / checkpoint / init / session / memory / runtime / fixtures が直接持つ。`tensor.rs` は `pub use crate::mlxc::Dtype` | 抽象の層は無い。`.clone()` 79 箇所、`.dtype()` 59、`.shape()` 36、算術は `multiply` 21 / `add` 14 / `divide` 9 / `subtract` 8 ほか |
| op から計算への写像 | `interp::apply`(`interp.rs:205`)。39 variant の `match` 1 つ | ここは書き換えやすい。`layer_norm` / `rms_norm` / `rope` / `cross_entropy` は MLX の primitive への分解、`sdpa` だけ MLX の fused kernel |
| 自動微分 | `executor.rs:174` / `:229` が interp の forward の閉包を `value_and_grad_with_argnums` に渡す | 手書きの backward は 1 つも無い(`docs/qlora.md` §2.1) |
| optimizer の算術 | `optimizer.rs`: SGD / AdamW を `Array` の要素演算で書く | 更新則は torobi のもの、算術は MLX |
| 乱数 | `random::key` / `split` / `normal` / `uniform` / `bernoulli`。state / init / plan / executor / interp の 10 箇所 | threefry の key を状態として持ち、step ごとに split |
| メモリ | `memory.rs` が MLX のアロケータの active / cache / peak / limit を出す | `Torobi::Memory` と qlora.md の peak の計測はこれ |
| 遅延評価 | `plan.rs` の `EVAL_BUDGET`(64 MiB ごとに eval)、`state::advance` の transaction(eval してから代入) | wgpu は eager(submit が評価)なので意味が変わる |
| 入出力 | safetensors の読み書き(`mlxc::io`)、`fetch` / `put` の f32 / i32 の写し | ファイル形式は MLX と無関係 |
| 実行の門 | `runtime::execute` が 1 本の mutex で MLX の呼び出しを直列化。metallib(macOS)/ JIT ヘッダ(Linux)の検査 | wgpu でも 1 本の queue に通す設計は保てる |

### 2.2 IR と Ruby 側で変わらないもの

- op の語彙(`config/ops.yml`、39 個: Parameter と 38 の演算)。semantic op(sdpa / rope /
  layer_norm / rms_norm)は保持され、backend が fused kernel を持てば使い、無ければ分解する
  (plan.md §6.1)。これは本計画がそのまま使う契約である。
- Ruby との境界(値は f32 / i32 の写し、テンソルの handle は越境しない)。
- `GraphConfig` の静的性: topology は静的、shape は動的(plan.md §6.2)。

### 2.3 検証の資産

| 何 | 何を言うか | wgpu でどう使うか |
| --- | --- | --- |
| `test/oracle/*.forward.json` | ruri-v3-130m(kohagi、f32、3 件)、Qwen2.5-0.5B(transformers、f32、CPU、2 件)、Qwen2.5-0.5B-Instruct-4bit(mlx-lm) | **f32 の oracle なので wgpu の最初の照合先に使える**。重みは bear1 の HF cache にある(ruri-v3-130m、Qwen2.5-0.5B) |
| `test/modern_bert_gradient_test.rb` | 全パラメータの勾配を中心差分と比べる | 自前 backward の照合(backend に依らない) |
| `engine/check`(`rake engine:check`) | 線形回帰の閉形式の勾配と 200 step の収束 | 同上。CLI 経由なので Ruby 無しで回る |
| `test/math_property_test.rb`、`shape_property_test.rb` | broadcasting / reduction の性質 | backend 共通 |
| Ruby 480 件 / Rust 212 件 | 2026-12-06 時点 | Phase 1 の出口は「全部そのまま通る」 |
| `experiments/distill_reranker.rb` | 130M の蒸留で nDCG@10 0.7680 | Phase 4 の出口 |

### 2.4 bear1 と wgpu 30 の能力(確認済みのもの)

- wgpu 30.0.2(cargo registry にある。opokay が使う版)。関係する機能:
  `SHADER_F16`(Vulkan / Metal / DX12)、`SUBGROUP`、`EXPERIMENTAL_COOPERATIVE_MATRIX`
  (Vulkan、`VK_KHR_cooperative_matrix`)、**`SHADER_FLOAT32_ATOMIC`**(Vulkan は
  `VK_EXT_shader_atomic_float`、Metal は MSL 3.0 以降)。bf16 は無い。
- opokay は 780M で `enable wgpu_cooperative_matrix` の 16×16×16(f16 operand、f32 accumulate)
  GEMM を使っている(`kernels.rs:320`)。行列コアが WGSL から届くことは実証済み。
- opokay が要求している feature: `EXPERIMENTAL_COOPERATIVE_MATRIX`、`SHADER_F16`、`SUBGROUP`、
  `IMMEDIATES`、`PASSTHROUGH_SHADERS`(Metal 用)、`TIMESTAMP_QUERY`。`SHADER_FLOAT32_ATOMIC`
  は使っていないので、RADV でそれが取れるかは **未確認**(Phase 0)。
- 1 GiB 超のバッファはアダプタの上限を要求すれば置ける(opokay、notes)。
- Rust 1.97.1。vulkaninfo は入っていない(Phase 0 で wgpu の adapter 情報を直接読む)。

### 2.5 opokay-gpu から流用できるもの、できないもの

| 流用できる | 流用できない(推論専用) | 新規 |
| --- | --- | --- |
| デバイスの open と能力判定(`device.rs`)、カーネルのキャッシュと特殊化(`kernels.rs`)、バッファのプール、cooperative matrix の GEMM(f16 → f32)、RmsNorm、Rope、埋め込みの読み出し、softmax、prefill の attention タイル(forward) | GEMV(デコード)、paged KV、GGUF 形式の量子化 GEMM、int8 GEMM、`Tensor`(`[rows, cols]` の f32 2 次元のみ) | N 次元 + stride のテンソル、GEMM の転置 3 種(NN / NT / TN)と batch、軸指定の reduce、scatter-add、pad、compare / where、乱数(counter-based)、cast、backward 用の全て |

## 3. 設計

### 3.1 三つの語彙

```text
IR Op(config/ops.yml、39、Ruby のもの)
  │  plan 時: Program::resolve(今ある)
  ▼
engine の forward Program(Op の列)
  │  plan 時: differentiate(新規。§3.2)
  ▼
Prim の列(forward + backward + optimizer。backend 向けの primitive、50 前後。§4.1)
  │  step ごと
  ▼
Backend::run(prim, inputs) → Value         MLX か wgpu
```

IR の語彙は変えない。Prim は engine の内側の語彙で、Ruby からは見えず、`ops.yml` にも載らない。
Prim の多くは Op と 1 対 1 だが、backward にしか要らないもの(scatter-add、pad、compare)と
backend の都合で持つもの(転置フラグ付き matmul、融合 norm)がある。

### 3.2 backward は plan 時のグラフ変換

`differentiate(program, argnums)` は forward の Prim 列を逆順に辿り、各 Prim の VJP 規則
(§4.2)で backward の Prim 列を生成し、forward の後ろに繋いだ 1 本の Program にする。
入力は forward の入力と、出力の勾配の種(loss なら 1)。出力は loss と、argnums の各パラメータの
勾配。**実行時にテープは無く、何を計算するかは open の時点で全部決まっている**。

- forward で backward が要る中間値(softmax の出力、norm の統計、dropout のマスク)は
  forward の Prim 列の時点で**名前のあるノードとして出し**、backward がそれを読む。
  dropout は plan 時に `mask = bernoulli(p, key)` と `x * mask / (1 - p)` に下ろし、
  backward は同じ mask ノードを掛ける。
- shape は動的なので、broadcast の逆(勾配を元の形へ sum する)は「もう一方の operand と同じ
  形へ」という Prim `sum_to(g, like)` で書き、plan 時に数字を決めない。
- `stop_gradient` は辺を切る。teacher の出力、`trainable: false` のパラメータは argnums に
  入らないので辺は作らない。
- `sdpa` の backward は分解で書く(scores を再計算して P を得る、flash attention と同じ
  再計算の形)。seq 512〜1024 なら十分。fused の backward は Phase 5 の性能項目。
- `quantized_matmul` の backward は x についてのみ(`g @ dequantize(W)`)。weight / scales /
  biases に辺を作らないのは今の方針どおり(qlora.md §3.2)。
- 2 回読まれるノードの勾配は加算で合流する(weight sharing の規則、plan.md §12 の 5)。

MLX の `value_and_grad` は **Phase 2 と Phase 4 の間、比較のためだけに残した**
(`TOROBI_AUTODIFF=mlx`)。残した理由は、自前の backward を MLX の自動微分と全モデルで
突き合わせる物差しが要るからで、残し続ける理由は無く、Phase 4 の出口で消した(§9 の
Phase 4 の記録)。op ごとの勾配のテストは中心差分が物差しになった。

### 3.3 Backend の境界

```rust
pub trait Backend {
    type Value: Clone;                 // device 上の配列の handle。dtype と shape を持つ
    fn run(&self, prim: &Prim, inputs: &[Self::Value]) -> Result<Self::Value>;
    fn upload(&self, tensor: &Tensor) -> Result<Self::Value>;      // f32 / i32 / u32 の host → device
    fn download(&self, value: &Self::Value) -> Result<Tensor>;     // device → host(f32 / i32 に広げて)
    fn sync(&self, values: &[Self::Value]) -> Result<()>;          // MLX: eval。wgpu: submit して待つ
    fn random_key(&self, seed: u64) -> Result<Self::Value>;
    fn memory(&self) -> MemoryReport;                              // §3.6
}
```

- plan / state / optimizer / checkpoint / export / session は `B: Backend` で generic になり、
  `mlxc::Array` を直接は持たない。Phase 1 の出口は `engine/src/backend/mlx/` の外に `mlxc` が
  現れないこと。
- optimizer の算術も Prim で書く(AdamW は要素演算 10 個ほど)。backend は Prim を 1 つ
  ずつ実行してもよいし(MLX、最初の wgpu)、列を見て融合してもよい(wgpu の Phase 5:
  AdamW を 1 カーネルに)。**融合は backend の最適化で、意味は Prim 列が決める**。
- 選択はビルド時(cargo feature `mlx` / `wgpu`)。1 つのバイナリに両方入れてもよく、Mac の
  比較テストはそうする。既定は macOS で `mlx`、Linux で `wgpu`。`build_info` が backend 名と
  デバイス名(`Vulkan: AMD Radeon 780M Graphics (RADV PHOENIX)` の類)を返す。
- `runtime::execute` の 1 本の門は残す。wgpu の queue も 1 本で、submit の直列化がそのまま
  意味を持つ。metallib / JIT ヘッダの検査は `mlx` feature の下に移る。

### 3.4 wgpu backend の中身

- **テンソル**: 1 つの `wgpu::Buffer` に dtype、shape、stride。transpose は stride の書き換え
  だけで済ませ、連続が要る Prim(matmul、reduce)の手前で copy する。バッファはサイズ別の
  プールから取り、`Drop` で戻す(opokay の `Pool`)。
- **カーネル**: WGSL を手で書く。要素演算は unary / binary の 2 つのテンプレートに演算を
  特殊化して埋める(opokay の `KernelCache` の作法)。distinct なソースは 20 本前後:
  elementwise unary、elementwise binary(broadcast、stride 対応)、reduce(sum / mean / max、
  軸指定)、softmax、logsumexp、matmul(cooperative matrix 版と fallback 版、転置 3 種)、
  strided copy / cast、take、scatter-add、pad / slice、compare / where、bernoulli、
  rms_norm / layer_norm(fused forward、Phase 5)、sdpa forward(Phase 5)、adamw(Phase 5)。
- **dtype**: f32 と i32 / u32 を最初に。f16 は `SHADER_F16` で演算に使える。bf16 は §3.5。
- **scatter-add**(`take` の backward、埋め込みの勾配): f32 の atomic add。
  `SHADER_FLOAT32_ATOMIC` が RADV で取れればそれで、取れなければ index をソートして
  セグメント和で書く(決定的で、むしろ再現性は良い。Phase 0 で決める)。
- **乱数**: counter-based(Philox 4×32 か threefry)を WGSL で書き、key と counter を u32 の
  `Value` として持つ。MLX とは別の列になる(§3.7)。
- **GEMM**: opokay の cooperative matrix GEMM(f16 operand、f32 accumulate、16×16×16)を
  転置 3 種と batch に拡張する。f32 入力は tile を f16 に落として行列コアへ(精度は Phase 3 の
  oracle で測る。足りなければ f32 の fallback GEMM)。行列コアの無い GPU と lavapipe は
  fallback 版。
- **実行**: 1 step = 1 つの command encoder に Prim 列を記録して 1 回 submit。中間バッファの
  寿命は Prim 列から plan 時に決められる(静的グラフ)ので、step の中で allocate / free は
  起こさない。これが `EVAL_BUDGET` の置き換えでもある: 読み込みは層ごとに upload して捨てる。
- **バッファ上限**: `required_limits` で `max_buffer_size` / `max_storage_buffer_binding_size`
  にアダプタの上限を要求する(opokay と同じ)。embedding の表(Qwen2.5-0.5B で 0.54 GB の f32)
  が 1 バインディングに収まることを Phase 0 で確かめる。

### 3.5 bf16 と 4 bit

WGSL に bf16 は無い。方針は **「格納は bf16、演算は f32」**:

- bf16 の配列は u16 のバッファで持つ。bf16 → f32 は上位 16 bit へのシフトだけで、f32 → bf16 は
  丸めて下位を落とす。要素演算と norm は読むときに広げ、書くときに丸める。これは今 MLX 上で
  `widened` / `narrowed` がやっていることと同じ精度の扱いである。
- GEMM の bf16 operand は tile を読むときに f32 へ広げてから f16 に落として行列コアに入れる
  (bf16 の指数 8 bit は f16 の 5 bit に収まらないので、**範囲を超える値は inf になる**。
  Phase 0 で base の重みと活性の範囲を測って決める。超えるなら f32 GEMM)。
- 4 bit(QLoRA、MLX の affine 形式、`u32` packed、group_size 32 / 64 / 128)は dequantize の
  カーネルと、dequantize しながら読む GEMM を書く。opokay の GGUF の量子化 GEMM とは形式が
  違うが、構造は同じ(group ごとに scale と bias)。Phase 6 の後。
- **bf16 を宣言した graph を bf16 の無い段階の wgpu で開いたら、open で断る**。黙って f32 で
  走らせない(bf16 と宣言したモデルが f32 で計算していた plan.md §15.77 の再発になる)。
  モデル記述の `dtype:` を f32 にすれば走る。

### 3.6 メモリの意味

`Torobi::Memory` は MLX のアロケータの数字をそのまま出している。wgpu では engine 自身が
数える: `active` はプールから出ているバッファの合計、`cache` はプールに戻っているもの、
`peak` はその高水位、`limit` は allocate を断る閾値。意味は backend に依らない言葉に書き直し、
qlora.md の peak の表は「MLX の数字」と注記する。

### 3.7 決定性の約束

- 同じ backend、同じ seed、同じ batch 列なら同じ結果(resume は連続と一致)。これは今と同じ。
- **backend が違えば初期値と dropout のマスクは違う**。MLX の threefry の列を wgpu で再現する
  ことはしない。plan.md §11.1 の約束を「backend ごと」に書き直す。
- wgpu の中では、shape ごとのカーネル選択を plan 時に決めて記録する(autotune を持たない)。
  f32 atomic を使う scatter-add は加算順が非決定なので、使うなら「埋め込みの勾配は最後の
  bit が揺れる」と書く。セグメント和なら決定的。

### 3.8 プラットフォームと配布

| | macOS arm64 | Linux x86_64 |
| --- | --- | --- |
| 既定の backend | `mlx`(今のまま) | **`wgpu`**(Vulkan) |
| もう一方 | `wgpu`(Metal)を比較用にビルドできる | `mlx`(CUDA)は `TOROBI_MLX_PREFIX` を立てた source build でのみ。platform gem からは外す(Phase 6) |
| 利用者が要るもの | 今のまま | Vulkan 1.3 のドライバ(RADV / NVIDIA / Intel ANV)、glibc 2.35 以降 |
| CI | macos-15 で全スイート、両 backend | ubuntu で **lavapipe 上で Rust と Ruby のスイートを走らせる**(今は bind と link まで) |

## 4. 仕様

### 4.1 Prim の語彙

Op と 1 対 1 のもの(名前は Op と同じ): `add sub mul div add_scalar sub_scalar mul_scalar
div_scalar rdiv_scalar neg abs sqrt square exp log gelu gelu_tanh relu sigmoid tanh softmax
rope transpose reshape slice mean sum max cast matmul quantized_matmul take layer_norm rms_norm
sdpa cross_entropy`(`parameter` と `stop_gradient` と `dropout` は Prim にならない: 前者は
値の供給、中 2 つは plan 時に消える)。

足すもの:

| Prim | 何のために | 備考 |
| --- | --- | --- |
| `matmul {ta, tb}` | 転置フラグ付き行列積 | `matmul` の backward が `g @ Bᵀ`、`Aᵀ @ g`。copy せずに済ませる。batch 次元は broadcast |
| `sum_to(g, like)` | broadcast の逆 | shape が動的なので「like と同じ形へ」と書く |
| `scatter_add(table, ids, g)` | `take` の backward | 埋め込みの勾配 |
| `pad {axis, before, after}` | `slice` の backward | 0 で埋める |
| `where(cond, a, b)`、`gt(a, b)`、`eq(a, b)` | relu / abs / max の backward | cond は bool |
| `erf` | gelu の forward(今は MLX の erf)と backward | |
| `bernoulli(p, key, like)`、`split_key(key)` | dropout の forward | mask を名前のあるノードにする |
| `logsumexp {axis}`、`take_along {axis}`、`one_hot` | cross_entropy の forward / backward | 今の分解と同じ部品 |
| `concat {axis}`、`cos`、`sin` | rope | 角度は今どおり host で作ってもよい |
| `zeros_like`、`fill` | 勾配の種、optimizer の slot | |
| `adamw_step`(Phase 5) | 融合 optimizer | 分解は常に定義される |

### 4.2 VJP 規則

`y = f(x…)`、`g` は `∂loss/∂y`。

| Op | ∂x | 備考 |
| --- | --- | --- |
| add / sub | `sum_to(g, a)`, `±sum_to(g, b)` | |
| mul | `sum_to(g·b, a)`, `sum_to(g·a, b)` | |
| div | `sum_to(g/b, a)`, `sum_to(−g·a/b², b)` | |
| `*_scalar c` | add/sub: `g`、mul: `g·c`、div: `g/c`、rdiv: `−g·c/x²` | |
| neg / abs / sqrt / square / exp / log | `−g`、`g·sign(x)`、`g/(2y)`、`2xg`、`g·y`、`g/x` | sign は `where(gt(x,0),1,−1)` |
| gelu | `g·(Φ(x) + x·φ(x))` | Φ は erf、φ は exp |
| gelu_tanh | 閉形式(tanh の微分) | |
| relu / sigmoid / tanh | `g·gt(x,0)`、`g·y(1−y)`、`g·(1−y²)` | |
| dropout | `g·mask/(1−p)` | mask は forward のノード |
| stop_gradient | 辺なし | |
| softmax | `y·(g − sum(g·y, axis, keepdims))` | |
| rope | 角度を負にした rope | 直交変換の転置 |
| transpose / reshape | 逆順の transpose、元の形へ reshape | |
| slice | `pad` | |
| mean / sum / max | `broadcast(g)/n`、`broadcast(g)`、`g·eq(x,y)/count` | keepdims=false なら軸を戻してから |
| cast | 元の dtype へ cast | |
| matmul | `matmul(g, b, tb=true)`、`matmul(a, g, ta=true)` | batch の broadcast は sum_to |
| quantized_matmul | x: `quantized_matmul(g, W, …, transpose=false)` | weight / scales / biases には辺を作らない |
| take | table: `scatter_add(zeros_like(table), ids, g)` | ids には辺なし |
| layer_norm / rms_norm | 統計(mean、rstd)を forward のノードに出し、標準の式 | f32 で計算して x の dtype に戻す |
| sdpa | P を再計算、`dV = Pᵀg`、`dP = gVᵀ`、`dS = P·(dP − rowsum(dP·P))`、`dQ = dS·K·scale`、`dK = dSᵀ·Q·scale` | GQA は k / v のグループ内の head で sum。causal は mask |
| cross_entropy | logits: `g·(softmax(logits) − one_hot(target))` | target には辺なし |

### 4.3 engine

- `engine/src/backend/mod.rs`: `Backend` trait、`Prim`、`Value` の共通部。
  `backend/mlx/`: 今の `mlxc/` がそのまま入り、`run` は `interp::apply` の中身を Prim で引き直したもの。
  `backend/wgpu/`: device、pool、kernels、WGSL。
- `engine/src/autodiff.rs`(新規): `differentiate(program, argnums) -> Program`。VJP の表は
  ここに 1 箇所。
- `executor.rs`: `differentiate` は forward + backward の Program を `Backend::run` で流すだけに
  なる。`evaluate` / `produce` は forward の Program。
- `optimizer.rs`: `Array` の算術を Prim 列に書き直す。更新則の意味は変えない。
- `state.rs`、`plan.rs`、`checkpoint.rs`、`export.rs`、`session.rs`: `Array` → `B::Value`。
  読み書きは `upload` / `download` を通す。
- `runtime.rs`: 門は共通、検査は feature ごと。
- `memory.rs`: `Backend::memory()` を出す。
- `build.rs`: `mlx` feature のときだけ bindgen と link。`wgpu` だけのビルドは `TOROBI_MLX_PREFIX`
  無しで通る(Linux の CI がこれになる)。

### 4.4 Ruby

- 変更は `build_info` に `backend` と `device` が増えること、`Torobi::Memory` の数字の意味の
  注記、bf16 を wgpu で開いたときの `Refused` の文言、だけ。IR、DSL、Session の API は触らない。
- `lib/torobi/mlx_prebuilt.rb` は `mlx` feature のビルドにだけ要る。Linux の platform gem は
  MLX を取りに行かない。

### 4.5 エラーは open で出す

- backend が持たない dtype(wgpu の bf16、Phase 6 まで)と Prim(fused sdpa を要求する
  attribute があれば)は、`Session.open` で断る。step で MLX の例外として出るのを open に
  前倒ししてきた `op.rs` の流儀と同じ。
- Vulkan のアダプタが無い / ソフトウェア実装しか無いときは、`preflight` で `EngineUnavailable`。
  ソフトウェア実装を許すのは環境変数(`TOROBI_SOFTWARE_GPU=1`、CI 用)。

## 5. 計画

段取りは QLoRA(qlora.md §5)に倣い、各段の終わりに「何が言えるようになったか」を
テストで固定する。**Phase 2 までは MLX の上で進み、Mac で全部検証できる。** wgpu の
カーネルを 1 本も書かずに、backend の境界と自前の backward が正しいことが確かめられる。

### Phase 0: 測る(bear1、コードに触れない)

| 確かめること | どうやって |
| --- | --- |
| wgpu 30 が 780M で返す feature と limit: `SHADER_FLOAT32_ATOMIC`、`SHADER_F16`、`EXPERIMENTAL_COOPERATIVE_MATRIX`、`SUBGROUP`、`max_buffer_size`、`max_storage_buffer_binding_size`、`max_compute_workgroup_storage_size` | 10 行の Rust(`wgpu::Instance` → adapter → `features()` / `limits()`)。lavapipe でも同じものを採る |
| cooperative matrix GEMM の実測 TFLOPS、学習の shape で | opokay の coop GEMM を M ∈ {512, 2048, 4096}、K ∈ {896, 4864}、N ∈ {896, 4864, 151936} で。f16 operand。これが §1.2 の見積もりを置き換える |
| f32 の fallback GEMM の TFLOPS | 同じ shape。bf16 の範囲が f16 を超えたときの逃げ道の速さ |
| Qwen2.5-0.5B の重みと活性の値域 | bf16 の重みの絶対値の最大、f32 の forward の活性の最大。f16 の 65504 を超えるか(§3.5) |
| `VK_KHR_shader_bfloat16` が RADV にあるか | wgpu からは使えないが、将来の Vulkan 直叩きの余地として記録だけ |

出口: 上の数字が §8 に入る。GEMM が 1 TFLOPS を切るなら、Phase 5 の前に GEMM を
やり直す覚悟を §6 に書く。

### Phase 1: backend の境界(MLX のみ、挙動不変)

やること: `Backend` trait と `Prim`、`backend/mlx/`、`Array` を `B::Value` に。
`interp::apply` を「Op → Prim 列」と「Prim → MLX」に割る。optimizer を Prim 列に。
`mlxc` を `backend/mlx/` の下へ。`in_mlx`(ext)を `in_engine` に。

| テストが言うこと | 内容 |
| --- | --- |
| 何も変わっていない | Ruby 480 / Rust 212 がそのまま通る。oracle の数値、checkpoint の往復、resume の一致 |
| MLX は 1 箇所にしかいない | `grep -r mlxc engine/src --exclude-dir=backend` が空(Rust のテストとして書く) |
| 性能が落ちていない | `bench/` の step 時間が ±5 % 以内。Prim を 1 つずつ実行しても MLX は遅延評価で融合するので、落ちない見込み |

出口: 上の 3 行。ここまでは機械的な引っ越しで、落ちるものがあれば境界の切り方が間違っている。

### Phase 2: 自前の backward を MLX の上で(wgpu はまだ無い)

やること: `autodiff.rs`。§4.2 の表。dropout の plan 時の下ろし。forward の中間値を名前のある
ノードに出す。`TOROBI_AUTODIFF=mlx|torobi` で切り替え、既定は `torobi`。

| テストが言うこと | 内容 |
| --- | --- |
| 38 の演算それぞれの勾配が MLX の自動微分と一致する | Rust のテスト。`fixtures::one_op` を 1 入力ずつ、f32 で 1e-5、broadcast のある形も |
| 中心差分とも一致する | `modern_bert_gradient_test.rb` が両方の autodiff で通る |
| 閉形式とも一致する | `rake engine:check` |
| **モデル全体の勾配が一致する** | ModernBERT(ruri-v3-130m)、Qwen2.5-0.5B、LoRA、QLoRA(x の勾配)で、全パラメータの勾配を両 autodiff で取り、相対 1e-4 以内。bf16 は 1e-2 |
| 20 step の loss の列が一致する | `experiments/distill_reranker.rb` の縮小版。両 autodiff で同じ seed |
| 2 回読まれるパラメータの勾配は和になる | tied embedding(Qwen2.5-0.5B の `lm_head`)がその実例 |
| `stop_gradient` の先に辺が無い | teacher の出力 |
| GQA の k / v の勾配 | sdpa の分解で、group 内の head の sum。MLX の fused sdpa の勾配と一致 |

出口: 上の 8 行、Mac で。**backward の Program のノード数と forward の比**を記録する
(2〜3 倍のはず)。ここで MLX の自動微分より遅くなるのは構わない(遅延評価が融合するので
大差は無い見込み。測って §8 に書く)。

### Phase 3: wgpu backend、forward だけ

やること: `backend/wgpu/`。device と pool(opokay から)、N 次元テンソル、要素演算 2 テンプレート、
reduce、softmax / logsumexp、matmul(coop + fallback、転置 3 種)、copy / cast、take、slice / pad、
compare / where、erf、concat、rope、分解の norm、分解の sdpa。f32 と i32 だけ。
`build.rs` の feature 分け。macOS でも `--features wgpu` でビルドでき、Metal で走る。

| テストが言うこと | 内容 |
| --- | --- |
| Rust の op テストが wgpu で通る | Phase 1 で backend generic になった `interp` / `op` のテスト全部。bear1(RADV)と Mac(Metal)と CI(lavapipe) |
| **forward が oracle と一致する** | `ruri-v3-130m.forward.json`(kohagi、f32)、`qwen2.5-0.5b.forward.json`(transformers、f32)。許容は今の MLX と同じ。coop GEMM(f16 operand)で届かなければ f32 GEMM に切り替えて再測、両方の数字を書く |
| MLX と wgpu が同じ forward を出す | Mac で、同じ graph、同じ重み、同じ batch。embedding と logits の差 |
| 1 GiB 超のバッファが置ける | Qwen2.5-0.5B の embedding(f32 で 0.54 GB)と、`fill` で 2 GiB |
| lavapipe で CI が回る | ubuntu の job が `cargo test -p torobi-engine --features wgpu` を走らせる。`TOROBI_SOFTWARE_GPU=1` |

出口: 上の 5 行。**Phase 1 で backend generic にした Rust テストは書き直さない**: 通らなければ
wgpu 側のバグである。

### Phase 4: wgpu で学習する

やること: scatter_add(atomic かセグメント和、Phase 0 の結果で)、bernoulli、sum_to、
optimizer の Prim 列を wgpu で、checkpoint の upload / download、`Memory` の自前の数え方、
step 内の allocate / free を無くすバッファ計画。Ruby のスイートを Linux で。

| テストが言うこと | 内容 |
| --- | --- |
| 勾配が MLX と一致する | Phase 2 の「モデル全体の勾配が一致する」を、Mac で MLX 対 wgpu(Metal)、bear1 で wgpu(Vulkan)対 Mac の記録 |
| `rake engine:check` が Linux で通る | 閉形式。Ruby 無し |
| **Ruby のスイートが bear1 で通る** | Metal 固有のテスト(`metallib_test.rb`、`mlx_prebuilt_test.rb`)は `mlx` feature の下に。それ以外の 480 件 |
| **蒸留が同じところに届く** | `experiments/distill_reranker.rb` を bear1 で走らせ、nDCG@10 が Mac の 0.7680 と 0.005 以内。seed は同じにできない(§3.7)ので差の大半は seed の揺れ。Mac で seed を 3 つ振って揺れの幅を先に測る |
| LoRA が動く | `lora_test.rb` と Qwen2.5-0.5B の rank 8、20 step で loss が下がる |
| resume が連続と一致する | `replay_test.rb`、wgpu の乱数で |
| メモリが plateau する | 1,000 step で `active` が増えない(plan.md §12 の 7) |

出口: 上の 7 行。**ここで MLX の `value_and_grad` を消す**(`TOROBI_AUTODIFF` も)。
消せる条件は「Phase 2 と Phase 4 の全ての一致が記録に残っていること」。

### Phase 5: 速くする

やること(効く順に測ってから): coop GEMM の転置 3 種とタイルの調整、fused rms_norm /
layer_norm forward、fused softmax、`adamw_step`、sdpa forward のタイル(opokay の prefill
attention から)、sdpa backward の融合(メモリのため)、bf16 格納(§3.5)、f16 の活性。

| 測ること | 内容 |
| --- | --- |
| step の内訳 | `TIMESTAMP_QUERY` で Prim ごとの時間。GEMM が何割か |
| 0.5B LoRA の tok/s | batch × seq を振って、Phase 0 の GEMM の TFLOPS から出る上限の何割か。**上限の 50 % を目標** |
| 1.5B bf16 base の LoRA の peak | qlora.md の 3.59 GiB(MLX)と比べる |
| 3B の seq 1024 / 2048 | notes の見積もり(14 / 22 GiB)が当たっているか |

出口: 表が §9 に入る。目標に届かない GEMM があれば、その 1 系統だけ cubecl か手書き SPIR-V を
検討する(§7 の例外)。

### Phase 6: 配布を切り替える

やること: Linux の platform gem を `wgpu` に、`mlx_prebuilt.json` の `linux-x86_64` を落とす、
CI の `linux` job を lavapipe の実行に、README の Requirements、plan.md §11 の表、
`docs/vendoring.md` に「MLX CUDA の pin を落とした日と理由」。

| テストが言うこと | 内容 |
| --- | --- |
| `gem install` だけで Linux で動く | `installed_gem_smoke.rb` を bear1 で。CUDA も OpenBLAS も要らない |
| NVIDIA で動く | **手元に無い**。RTX 3080 機が使えるときに Phase 3 / 4 の表を 1 回通す。それまでは「Vulkan の NVIDIA は未実測」と README に書く |
| 4 bit(QLoRA)が wgpu で開ける | dequantize と量子化 GEMM。`qwen2.5-0.5b-instruct-4bit.forward.json` と一致。Phase 6 の後、別の表で |

出口: Linux の経路に MLX が無い。**`docs/qlora.md` Phase 0 の「Linux CUDA で g64 を確かめる」行は
この時点で「wgpu で確かめる」に書き換える**。

## 6. リスク

| リスク | 備考 | 手当て |
| --- | --- | --- |
| coop GEMM の f16 operand で oracle に届かない | f32 の oracle に対して f16 の丸めが積算で 1e-3 を超えうる。bf16 の範囲も f16 を超えうる | Phase 0 で値域、Phase 3 で両 GEMM の数字。f32 GEMM を正、f16 を速い選択肢として `dtype` で選ばせる |
| `SHADER_FLOAT32_ATOMIC` が RADV で取れない | wgpu の対応表には Vulkan があるが opokay は使っておらず未確認 | セグメント和(ソート + 区間 sum)。決定的なので、取れても採る価値がある |
| GEMM が遅い | 手書き。cuBLAS や MLX の Metal 版に並ぶ保証は無い | Phase 0 で先に測る。Phase 5 の目標は上限の 50 %。届かない 1 系統だけ cubecl を借りる(§7) |
| 自前 backward が遅延評価の MLX 上で遅い | Prim を細かく出すと融合が効かないことがある | Phase 2 で測る。MLX は Mac の本番なので、2 倍遅ければ Phase 2 の出口で止めて interp の粒度を直す |
| 自前 backward の間違いが見つからない | MLX の autodiff を消したあと物差しが無い | 中心差分と閉形式は残る。消すのは Phase 4 の出口の後、全一致の記録つき |
| sdpa の分解で scores が O(L²) | 3B の seq 2048 で bf16 4.5 GiB(notes) | Phase 4 は seq 1024 まで。融合は Phase 5 |
| wgpu の 0.x の追従 | 30 → 31 で API が動く | opokay と版を揃える。Cargo.lock で pin。上げるのは両プロジェクト同時 |
| Metal の wgpu と MLX が Mac で同じ値を出さない | 比較テストが揺れる | 許容を dtype ごとに書く(f32 1e-5、f16 1e-2)。一致しない op は分解の順序を揃える |
| 1 step 1 submit がドライバの制限に当たる | 大きな Program で command encoder が長い | 分割して submit。意味は変わらない |
| Linux の NVIDIA で未実測のまま配る | 機材が無い | README に書く。CI の lavapipe は数値の正しさだけを言う |
| GTT 30 GiB の上限 | 64 GB のうち GPU が触れるのは半分弱 | `amdgpu.gttsize` はカーネル引数で上げられる(11/4 のメモ、未変更)。Phase 5 で要れば |

## 7. やらないこと

- **burn / cubecl を全体の土台にする**(§1.4)。例外は Phase 5 で届かない GEMM 1 系統。
- **MLX に Vulkan バックエンドを足す**、**ROCm**(gfx1103 は rocBLAS 非対応)、**Vulkan の
  直叩き(ash)**。wgpu で足りないものが出たら(bf16 の行列コア)そのときの計画。
- **Mac の実行系を wgpu に置き換える**。Mac では MLX が速く、検証も積んである。
- **bf16 の演算**(格納だけ、§3.5)、**fused sdpa backward**、**gradient checkpointing**。
  Phase 5 以降か別計画。
- **backend 間で乱数の列を揃える**(§3.7)。
- **MoE**、**Qwen3.5 系(Gated DeltaNet)**。モデルの話で、backend の話ではない。
- **Windows**、**WebGPU**。wgpu なら届くが、torobi に動機が無い。
- **MLX の CUDA 経路を Phase 6 まで消す**。source build は残し、CI の bind と link も残す。
  新しい計画を乗せないだけ。

## 8. 付記: この計画を書くために確かめたこと(2026-12-06)

- `engine/src/op.rs` の `Op` は 39 variant(Parameter を含む)。`interp::apply` が唯一の
  op → MLX の写像で、`layer_norm` / `rms_norm` / `rope` / `cross_entropy` は MLX の primitive
  への分解、`sdpa` は `mlx_fast_scaled_dot_product_attention`。
- engine が MLX に求めているもの(`grep` の数え上げ): `Array` のメソッド 20 種ほど
  (`add multiply subtract divide negative abs sqrt rsqrt square exp log matmul transpose_axes
  reshape take_axis as_dtype mean(_axes) sum(_axes) max(_axes) min`)、`ops` の
  `maximum sigmoid tanh erf softmax_axis logsumexp_axes concatenate stack zeros_like
  take_along_axis`、`nn::gelu_approximate`、`fast::scaled_dot_product_attention`、
  `quantized::{quantize, dequantize, quantized_matmul}`、`random::{key, split, normal,
  uniform, bernoulli}`、`transforms::{eval, value_and_grad_with_argnums}`、`stop_gradient`、
  `memory::*`、`io::{load,save}_safetensors`、`metal::set_metallib_path`。
  (Phase 4 の出口で `transforms` は消え、`eval` だけが `mlxc::eval` として残った。)
- `value_and_grad` の呼び出しは `executor.rs` の 2 箇所(`differentiate`、`differentiate_fields`)だった。
- 乱数の key は `state.rs`(3)、`init.rs`(2)、`plan.rs`(2)、`executor.rs`、`interp.rs`。
- テストは Ruby 480 件、Rust 212 件。forward の oracle は f32 のものが 2 つ(kohagi、
  transformers CPU)、重みは bear1 の HF cache にある。勾配の照合は中心差分
  (`modern_bert_gradient_test.rb`)と閉形式(`engine/check`)で、記録された勾配の oracle は無い。
- CI: macos-15 で全スイート(Ruby 3.3 / 3.4 / 4.0)、ubuntu-22.04 で CUDA 12.9 を入れて bind と
  link のみ。`notes/gpu-session-checklist.md` は CI のコメントが参照しているが存在しない。
- wgpu 30.0.2 の `features.rs`: `SHADER_FLOAT32_ATOMIC`(Vulkan は `VK_EXT_shader_atomic_float`、
  Metal は MSL 3.0 以降)、`EXPERIMENTAL_COOPERATIVE_MATRIX`(Vulkan、`VK_KHR_cooperative_matrix`)、
  `SHADER_F16`(Vulkan / Metal / DX12)、`SUBGROUP`。bf16 の feature は無い。
- opokay(`crates/opokay-gpu`、8,692 行、wgpu 30、MIT OR Apache-2.0): `enable wgpu_cooperative_matrix`
  の 16×16×16 GEMM(f16 operand、f32 accumulate)を 780M で使っている。要求 feature は
  `EXPERIMENTAL_COOPERATIVE_MATRIX`、`SHADER_F16`、`SUBGROUP`、`IMMEDIATES`、`PASSTHROUGH_SHADERS`、
  `TIMESTAMP_QUERY`。`SHADER_FLOAT32_ATOMIC` は使っていない。`Tensor` は `[rows, cols]` の f32。
- bear1 に vulkaninfo は無い。Vulkan の拡張の有無は Phase 0 で wgpu の adapter から読む。
- MLX の CUDA backend の上流の状況: 2026-05 に全テストが通った旨の開発者の投稿、PyPI の
  `mlx[cuda]`、ollama との協業。MLX 0.32.5 の利用報告に「f32 matmul は既定で TF32」。
- `notes/vulkan-backend.md`(2026-12-02)の 9 項目の「問題になる点」は全て本計画に対応がある:
  1 → §3.3、2 → §3.2、3 → §3.5、4 → §3.7、5 → §3.5、6 → §3.6、7 → §3.3、8 → §3.8、9 → §5 Phase 3。

## 9. 実装と計測の記録(時系列)

### 2026-12-06 Phase 0: bear1 の wgpu と、bear1 で MLX を動かす足場

wgpu 30.0.2 の `enumerate_adapters`(Vulkan)で読んだ bear1 の 2 つのアダプタ:

| | Radeon 780M(RADV PHOENIX、Mesa 25.2.8) | llvmpipe(lavapipe、LLVM 20.1.2) |
| --- | --- | --- |
| `SHADER_F16` / `SUBGROUP` / `SUBGROUP_BARRIER` | ✓ | ✓ |
| `SHADER_FLOAT32_ATOMIC` | ✓ | ✓ |
| `EXPERIMENTAL_COOPERATIVE_MATRIX` | ✓ | ✗ |
| `SHADER_INT64` / `TIMESTAMP_QUERY` / `IMMEDIATES` / `PASSTHROUGH_SHADERS` | ✓ | ✓ |
| `max_buffer_size` | 2 GiB − 1 | 2 GiB − 1 |
| `max_storage_buffer_binding_size` | 2 GiB − 4 | **128 MiB** |
| `max_storage_buffers_per_shader_stage` | 1,864,135 | 48 |
| `max_compute_workgroup_storage_size` | 64 KiB | 32 KiB |
| `max_compute_invocations_per_workgroup` | 1024 | 1024 |

決まったこと:

- scatter-add は f32 atomic で書く(§3.4 の第一案)。RADV も lavapipe も持っている。
- Qwen2.5-0.5B の埋め込み表(151936 × 896 × 4 B = 0.54 GB)は 780M の 1 バインディングに収まる。
  lavapipe の 128 MiB には収まらないので、CI の lavapipe ジョブは ruri-v3-130m(語彙 32k、
  埋め込み 0.1 GB)と小さな fixture に限る。Phase 3 の表をそう直す。
- GEMM の TFLOPS は測っていない。f32 の素朴な GEMM を Phase 3 の基準線にし、cooperative matrix
  (f16 operand)は Phase 5 で測ってから入れる。
- vulkaninfo は bear1 に無い。上の表の読み方(wgpu の probe)が代わり。

bear1 で Phase 1〜2 のテストを回すための足場(MLX は Metal も CUDA も使えない機械なので、CPU だけの
MLX を手で組んだ):

- MLX v0.32.2 + mlx-c c74db53(今の pin と同じ世代)を `MLX_BUILD_METAL=OFF`、`MLX_BUILD_CUDA=OFF` で
  cmake し、prefix は `~/.cache/torobi/mlx-prebuilt/local/mlx-v0.32.2-mlxc-c74db53…-linux-x86_64-cpu/mlx`。
  BLAS / LAPACK は netlib(`libblas-dev` / `liblapack-dev`、`lapacke.h` は .deb から展開)。
  MANIFEST.txt に `platform linux-x86_64-cpu` と `blas netlib` を書いた。
- `engine/build.rs`: MANIFEST の `platform` に `cuda` が無ければ CUDA を link しない。BLAS は
  `blas netlib` なら `blas;lapack`、`TOROBI_MLX_BLAS` で上書き可。`TOROBI_MLX_PLATFORM` を
  rustc-env に出し、`runtime.rs` の Linux の cccl 検査は CUDA の platform だけで行う。
- 結果(bear1、`TOROBI_MLX_PREFIX` をその prefix に): Ruby 480 件通過(13 skip)、Rust 212 件のうち
  211 通過・1 ignored。`mlxc::quantized` の bf16 の照合だけ、MLX の CPU kernel が重みを bf16 に
  丸めて展開するため 2 % ずれ、CPU の platform では許容を 3e-2 にした(Metal の 1e-2 はそのまま)。
- Rust のテストは 0.3 s、Ruby の全スイートは 84 s(CPU)。Phase 1 の「挙動不変」はこの 2 つで見る。
  性能の ±5 % は Mac の `bench/` でしか意味を持たないので、Mac で見る。

### 2026-12-06 Phase 1: backend の境界(MLX のみ、挙動不変)

- `engine/src/backend/mod.rs` に `Backend` trait、`Value`、`Dtype`、`Prim`(§4.1 の語彙に、backward の
  ための `SumTo` / `BroadcastTo` / `Gt` / `Eq` / `Where` / `Sign` / `Pad` / `ScatterAdd` / `ScatterAddAlong`
  と、`Rope { inverse }` を足したもの)、`Ops`(prim を 1 つずつ呼ぶ補助)。`mlxc/` は
  `backend/mlx/mlxc/` へ移し、`backend/mlx/run.rs` が Prim を MLX の呼び出しに引く(`interp::apply`
  の中身をそのまま移したもの)。`interp` は Op → Prim の表だけになり、MLX を知らない。
- `plan` / `state` / `optimizer` / `checkpoint` / `export` / `session` / `executor` / `init` は
  `B: Backend` で generic。`crate::Session` は `session::Session<backend::Selected>` の別名で、
  Ruby の拡張は型を 1 つも変えずに済んだ。`build_info` に `"backend": "mlx"` が増えた。
- `Backend::value_and_grad` は Phase 2 の比較のために残した MLX の自動微分で、Phase 4 の出口で消した。
- 境界はテストが守る: `backend::tests::a_device_library_is_reached_only_through_its_backend` が
  `engine/src/` を `backend/` 以外について走査し、`mlxc` の字が無いことを見る。
- 結果(bear1、CPU の MLX): Rust 213 件通過(境界テストと download のテストが増えて 212 → 213)、
  Ruby 480 件通過(13 skip、baseline と同数)。clippy の警告は 14 → 10。性能は Mac で測る。
- 決めたこと: `Backend::run` は入力を `&[&Value]` で受ける(clone を強いない)。optimizer は
  `Ops` の `f32` / `add` / `mul` … で書き、promote して cast back する MLX 時代の dtype の扱いを
  そのまま保った(bf16 のパラメータは f32 の slot を持ち、更新後に bf16 に戻る)。

### 2026-12-06 Phase 2: 自前の backward を MLX の上で

- `engine/src/autodiff.rs`。§3.2 の計画は「forward の Prim 列を変換して backward の Prim 列を繋ぐ」
  だったが、**実装は静的グラフを逆順に解釈する形にした**: `interp::trace` が forward の各ノードの
  値(と dropout の mask)を保持し、`autodiff::differentiate` が objective → model の順にノードを
  逆走して `vjp`(§4.2 の表、1 箇所)を適用する。何を計算するかはグラフで決まっていてテープは無い。
  Prim 列として実体化しなかったのは、`evaluate` / `produce` / tap と同じ 1 本の interpreter で済み、
  MLX は遅延評価で同じグラフになるから。Prim 列への実体化は Phase 5 の融合(AdamW を 1 カーネルに、
  中間バッファの寿命を plan 時に決める)で要るので、そこで行う。
- 生きている辺だけ計算する: wanted なパラメータ / batch field から到達するノードを forward 順に
  印を付け(`stop_gradient` は切る)、backward はそのノードだけ、その入力だけに勾配を作る。
  quantized_matmul の重み / scales / biases、take の ids、cross_entropy の targets には辺を作らない。
- dtype: 勾配は被微分値の dtype。要素演算は `MulScalar` などの scalar form で書き(half を保つ)、
  norm と sdpa は f32 で計算して cast back、`Flow::add` が届いた勾配を宛先の dtype に揃える。
- sdpa の backward は再計算(scores → softmax → 4 つの行列積)。GQA は group の軸を立てて k / v で
  sum。causal mask は host で作って upload(rope の角度と同じ扱い)。
- 切り替えは `TOROBI_AUTODIFF=torobi|backend`(既定 `torobi`、process に 1 回読む)。
  `executor::differentiate_by` / `differentiate_fields_by` がテストの比較口。
- 結果(bear1、CPU の MLX):
  - Rust: `autodiff::tests` 9 件を足して 222 件通過。`every_op_differentiates_as_mlx_does` は 38 の op
    (属性違いを含めて 45 ケース)を `fixtures::one_op` で x(と追加入力、パラメータ)について
    MLX の自動微分と相対 1e-4 で突き合わせる(cast bf16 は 1e-2)。broadcast の 4 形、take と
    cross_entropy(i32 入力)、GQA の sdpa(4 query head / 2 key head、causal、additive mask 2 形)、
    dropout(同じ key から同じ mask)、teacher/student の stop_gradient、LoRA、quantized(x と head の勾配)、
    tied parameter(take と transpose で 2 回読む表)、bf16 の block(rms_norm → matmul → gelu → softmax、
    勾配が bf16 で返る、2e-2)。
  - `rake engine:check`(閉形式): loss / weight grad / bias grad の max|Δ| が 9.1e-8 / 8.5e-8 / 2.6e-8、
    200 step で loss 0.0174 → 0.000031。
  - Ruby 480 件通過(13 skip)。中心差分のテスト(`modern_bert_gradient_test`、`llama_test`、`gemma3_test`、
    `block_test`)は自前の backward で通っている。
  - **モデル全体**: `tools/autodiff_parity.rb`(2 process で dump して比較)。Qwen2.5-0.5B(f32、seq 8、
    2 行、next-token の cross entropy)で 290 パラメータ全部の勾配が MLX の自動微分と最大相対
    8.0e-6(`layers.5.self_attn.k_proj.bias`)、loss は bit 一致。同条件で MLX の自動微分は gradients
    13.1 s、自前は 14.4 s(CPU、MLX の遅延評価が融合するので大差は無い、という §5 の見込みどおり)。
  - 20 step の loss 列: SGD lr 1e-3 では 3 step 目から発散気味(loss が 6 → 17 と跳ねる)で、f32 の
    丸めの差が増幅されて 5 step 目に 4.6e-2 ずれた。学習が安定する設定(AdamW lr 1e-5)での 20 step の
    比較はこの下に記す。
  - **bf16 のモデル全体**(Qwen2.5-0.5B bf16、同じ batch):loss は bit 一致(12.915311)、勾配は MLX の
    自動微分と相対で最大 0.75(`layers.0.self_attn.k_proj.bias`)、206 / 290 パラメータが 1e-2 を超えた。
    これが丸めか bug かは、両方を **f32 モデルの勾配**(上の f32 の記録)に対して測って判じた:
    自前の bf16 勾配は f32 から中央値で相対 0.244、MLX の bf16 勾配は 0.242、最大は 3.15 対 2.98、
    パラメータごとの比は 0.6〜1.5 でどちらが近いとも言えない。**bf16 の勾配は 2 行 × 8 token の batch
    では f32 の勾配から 25 % 前後離れるのが bf16 そのものの粒度で、自前の backward は MLX と同じ
    距離にいる。** bf16 の一致判定は f32 を物差しにして「MLX と同程度に遠い」で見る(bf16 同士の
    直接比較に閾値は置けない)。
  - ModernBERT(gte-modernbert-base、f32、objective は `mean(hidden²)`):134 パラメータ全部が
    最大相対 1.32e-5(`layers.19.attn_norm.weight`)、loss は bit 一致、5 step の loss は 1.2e-4 以内。
  - LoRA(Qwen2.5-0.5B f32、q_proj / v_proj に rank 8、`fresh:` で adapter を新規に):96 の adapter
    パラメータの勾配が最大相対 5.95e-6(`layers.6.self_attn.q_proj.lora_B.weight`)。lora_A の勾配は
    B がゼロ初期化なので両方ゼロ。
  - **20 step の loss 列が一致する**(Qwen2.5-0.5B f32、AdamW lr 1e-5、seq 8 × 2 行):20 step とも
    Δ ≤ 1.1e-5(12.952301 → 0.706947、backend は 0.706947)。SGD lr 1e-3 は 3 step 目から発散して
    丸めの差が増幅されるので比較に使えない(上の記録)。20 step は CPU の MLX で自前 322 s、MLX の
    自動微分 295 s。

### 2026-12-06 Phase 3: wgpu backend、forward

`engine/src/backend/wgpu/`(`--no-default-features --features wgpu` で `Selected` になる。`mlx` が
入っていれば MLX のまま):

| ファイル | 中身 |
| --- | --- |
| `mod.rs` | `Wgpu`(process に 1 つの device を `OnceLock` で)、`Val`(buffer + dtype + shape + strides + offset)、`Backend` の実装(upload / download / sync / random_key / quantize / safetensors / memory) |
| `device.rs` | adapter の選択(`TOROBI_SOFTWARE_GPU`: 無ければ GPU だけ、`1` で lavapipe も、`only` で lavapipe を優先)、limits、WGSL のコンパイルとキャッシュ、1 本の command encoder への記録、submit / wait / 読み戻し、非同期エラーの捕捉 |
| `pool.rs` | サイズクラス(2 の冪ごとに 8 段、無駄は 1/8 以下)の buffer pool。`active` は要求バイト、`cache` はクラスのバイト。encoder が開いている間に free された buffer は次の submit まで再利用しない(`write_buffer` が先に着地するのを防ぐ) |
| `wgsl.rs` | カーネルの WGSL を dtype ごとに生成する。要素演算 1 テンプレート(stride 付き index、custom body)、行カーネル(reduce / softmax / logsumexp / layer_norm / rms_norm / cross_entropy)、64×64 タイルの matmul、scatter-add 2 種 |
| `run.rs` | Prim → dispatch。shape の仕事(transpose / slice / reshape / expand_dims / squeeze は view)、broadcast、sdpa と quantized_matmul の分解 |
| `host.rs` | bf16 / f16 の変換、word への pack / unpack、safetensors の読み書き、affine 量子化(MLX の `quantize` と同じ式、`rint`) |

決めたこと(計画 §3.4〜3.5 からの差分も含む):

- **dtype は「読むときに広げ、書くときに丸める」1 本の仕組み**: どの buffer も `array<u32>` で束縛し、
  `load_*` が dtype を知って f32 / i32 / u32 に広げ、`encode` が出力の dtype に丸める。bf16 と f16 は
  1 word に 2 つ(偶数が下位)。16 bit の出力は 1 thread が 2 要素を書くので word を共有しない。
  これで bf16 は Phase 3 から動く(計画は §3.5 で後回しにしていたが、Rust のテストの 1/3 が bf16 を
  使うので先に要った)。f16 は `unpack2x16float` / `pack2x16float` でただ乗り。
- **view**: transpose、slice、expand_dims、squeeze、連続な reshape は buffer を共有する view で、
  要素演算のカーネルが strides で読む。連続が要るカーネル(行、matmul、scatter)は手前で 1 回 copy。
- **16 bit を直接書くのは要素演算の族だけ**。行カーネルと matmul は f32 で書き、要るときに 1 回 cast。
  丸めは op ごとに 1 回で、MLX と同じ。
- **scatter-add は atomic を使わず決定的**: 列ごとに 1 thread が id を順に足す(embedding の勾配は
  `inner` = hidden 幅の並列)。§3.7 の「最後の bit が揺れる」注記は不要になった。
- **乱数は Philox 4×32-10**。key は MLX と同じ u32 × 2(seed の上位・下位)、`SplitKey(i)` は
  counter `(i, 1, 0, 0)`、draw は counter `(要素番号, 0, 0, 0)`。列は MLX と違う(§3.7)。
- **safetensors の読み込みは遅延**: 読んだ word は host に置き、最初に device が読むときに upload する。
  MLX の lazy load と同じ意味で、`open_budgeted` の「peak が file 以下」のテストがそのまま通る。
  量子化は host の word から行うので bf16 の重みは device に乗らない。
- **matmul は 64×64 タイル、thread あたり 4×4、f32**。cooperative matrix は Phase 5。
- **超越関数は自前で書く**(`wgsl.rs` の prelude)。WGSL は exp / log / tanh / sin / cos の精度を
  driver に任せ、RADV の実測(f64 との最大相対誤差)は tanh が 0 付近で 1.7e-4(exp 経由の桁落ち)、
  sin / cos が |x| = 12 で 5e-5 / 1.6e-4、erf(A&S 7.1.26、絶対誤差 1.5e-7)が 0 付近で 7e-4 だった。
  tanh は |x| < 0.5 で expm1 の級数から、erf は |x| < 1 で級数、以遠は erfc(Numerical Recipes の
  erfcc、相対 1.2e-7)から、gelu は負側を erfc で(1 + erf の桁落ちを避ける)、gelu_tanh は
  x·sigmoid(2u) の形で、sin / cos は π/2 の 2 分割で象限に落としてから級数で。直した後は全部
  2.5e-6 以下(exp 8e-7、log 1.6e-7、tanh 3e-7、erf 2.6e-7、gelu 2.5e-6、sin / cos 1.2e-7)。
  テスト `the_transcendentals_are_within_a_few_ulp_of_f64` が 1e-5 で押さえる。
- **1 回の submit は 512 dispatch か 1 GiB(束縛する buffer の合計)まで**。Qwen2.5-0.5B の全パラメータの
  勾配で GPU が落ちた(`amdgpu: ring gfx_0.0.0 timeout` → device lost)。kernel driver は 1 つの
  submission に約 10 秒しか与えず、embedding の勾配(0.5 GB)を触る dispatch が 512 個束になると
  超える。`TOROBI_WGPU_TRACE=1|sync` で dispatch ごとの名前・grid・MB(`sync` は 1 つずつ待って
  ms も)を出せるようにして見つけた。
- **reduce は行が短ければ thread ごと**(r ≤ 64 かつ rows ≥ 1024)。embedding の勾配を batch 軸で
  足す reduce が「136M 行 × 2」で、workgroup ごとの行カーネルだと 1.7 s かかっていた。
- **matmul は転置 view を copy せず flag で読む**(`as_transposed`)。`h @ Wᵀ` の Wᵀ(0.5 GB)が forward
  ごとに copy されていた(strided copy は 1.7 GB/s しか出ない。tile 転置は Phase 5)。
- **autodiff の matmul backward は、重みが batch を持たなければ batch を行に畳んで 1 回の GEMM**
  (`[B·M, K]ᵀ @ [B·M, N]`)。batch ごとの GEMM と sum_to だと重みの勾配が B 枚できてから足される。
  両 backend 共通の変更。
- **`sync` は遅延 upload を実行する**(ファイルから読んだ tensor を device に乗せる)。MLX の `eval`
  と同じ意味で、`Plan::open` の materialize が呼ぶ。ModernBERT の「load 後の active が 400 MB 以上」
  のテストはこれで通る。
- **メモリの cap の既定は物理メモリの 0.8**(MLX の CPU allocator と同じ)。Vulkan は GPU のメモリ量を
  言わないし、この backend が狙う iGPU では host のメモリがそれなので。`Torobi::Memory.limit=` で動く。
- `Backend::value_and_grad` は wgpu では断る(`DIFFERENTIATES = false`)。MLX の自動微分と突き合わせる
  `autodiff::tests` の 8 件は wgpu では skip と印字して返る(wgpu の勾配の物差しは Phase 4 の
  backend 間比較)。
- Rust のテストに直した箇所は 3 つ: `plan.rs` の 1 つが MLX の `as_dtype` を呼んでいた(`Ops::cast` へ)、
  `optimizer.rs` の AdamW の 1 step のテストは期待値を `lr·g/(|g|+eps)` と書いた(1e-3 の勾配で eps の
  効きが 1e-6 で、許容の 1e-6 と同じ値だった。MLX では丸めの運で通っていた)、`autodiff.rs` の MLX 比較は
  上の skip。他は書き換えていない。
- `build_info` に `"device"`(`Vulkan: AMD Radeon 780M Graphics (RADV PHOENIX)`)が増えた。
- Ruby の拡張は `TOROBI_BACKEND=mlx|wgpu` で backend を選ぶ(`ext/torobi/extconf.rb`)。既定は macOS と
  `TOROBI_MLX_PREFIX` のある Linux で mlx、他の Linux で wgpu。CI に lavapipe の job(`wgpu`)を足した。

結果(bear1):

- Rust 187 件通過(wgpu の自前テスト 13 件を含む。MLX 比較の 8 件は skip)。780M(RADV)で 2.2 s、
  lavapipe(`TOROBI_SOFTWARE_GPU=only`)で 3.3 s。MLX の build は 222 件通過のまま。
- **Ruby のスイートが bear1 で通る**: `TOROBI_BACKEND=wgpu rake compile && rake test` で 480 runs、
  0 failures、13 skips(metallib の 5 件 = macOS 専用、tokenizers gem の 4 件、gemma-3 の oracle 無し、
  4bit の oracle は model を落として通った)。69 s。直したテストは `contrastive_test.rb` の 1 つ
  (log(sum(exp)) − matched が GPU の exp / log で −1e-6 になる。「負でない」を −1e-5 までに)。
- forward の oracle: Qwen2.5-0.5B(`qwen2.5-0.5b.forward.json`)、ruri-v3-130m(kohagi)、
  Qwen2.5-0.5B-Instruct-4bit(mlx_lm)の 3 つが wgpu で一致した(`llama_test.rb`、`modern_bert_test.rb`、
  `qlora_test.rb`)。
- `rake engine:check` が wgpu で通る(loss max|Δ| 2.8e-8、weight grad 7.0e-8、200 step で 0.0174 → 3.1e-5)。
- clippy は wgpu の build で新しい警告なし。

### 2026-12-06 Phase 4: wgpu で学習する

Phase 3 の記録に書いた直し(submit の上限、短い行の reduce、転置 view の matmul、matmul backward の
batch 畳み込み、超越関数)は、ここで Qwen2.5-0.5B の全パラメータの勾配を取ろうとして出てきたもの。
以下はその後の計測。bear1(Radeon 780M、RADV)、`TOROBI_BACKEND=wgpu`。

**勾配が MLX と一致する。** Phase 2 の MLX の dump(bear1 の MLX CPU build。`backend` = MLX の
autodiff、`torobi` = 自前の autodiff)と、同じ batch・同じ seed の wgpu の dump を
`tools/autodiff_parity.rb compare` で突き合わせた。相対誤差は各パラメータの max|Δ| / max|MLX|。

| 比較 | 中央値 | p90 | 最大 | 1e-4 超 |
| --- | --- | --- | --- | --- |
| ModernBERT(gte-modernbert-base)f32、134 個 | 7.7e-5 | 1.2e-4 | 3.8e-4 | 36 |
| Qwen2.5-0.5B f32、290 個 | 2.7e-4 | 5.7e-4 | 7.0e-3(`layers.3.mlp.gate_proj`) | 262 |
| (参考)MLX 上の torobi 対 MLX の autodiff、Qwen f32 | 3.0e-6 | 5.2e-6 | 1.3e-5 | 0 |

同じ backend の上の 2 つの autodiff より 2 桁遠い。どちらが正しいかは **f64 の参照**で決めた
(`tools/qwen2_f64_reference.py`: numpy f64 の Qwen2 forward と、重みの要素ごとの中心差分。
1 forward 4.9 s):

- loss: f64 12.952688525、wgpu 12.952680588(−7.9e-6)、MLX CPU 12.952301025(−3.9e-4)。
  **wgpu の forward の方が MLX CPU より 50 倍 f64 に近い。**
- 最も食い違う `layers.3.mlp.gate_proj.weight` の要素(3016, 62): f64 −1.1103、wgpu −1.1003、
  MLX −1.0926。両方ずれていて wgpu が近い。この要素は条件が悪い(16 token の外積の和で桁落ち)。
  同じ重みの条件の良い要素では両方 1e-4 以内(/scale)。`layers.0.self_attn.q_proj` の 7 要素は
  wgpu 最大 1.4e-4、MLX 最大 7.8e-5。
- 結論: 2.7e-4 は f32 の累積順序の差(MLX CPU の BLAS と 64×64 タイルの逐次累積)であって、
  カーネルの間違いではない。**1e-4 という tool の既定の許容は同じ backend の 2 つの autodiff 用**で、
  backend 間の比較は f64 を物差しにする。

**20 step の loss の列が一致する**(Qwen2.5-0.5B f32、AdamW lr 1e-5、Phase 2 と同じ):

| step | wgpu | MLX | Δ |
| --- | --- | --- | --- |
| 1 | 12.952681 | 12.952301 | 3.8e-4 |
| 5 | 2.246874 | 2.246852 | 2.2e-5 |
| 10 | 0.990994 | 0.990916 | 7.7e-5 |
| 20 | 0.706952 | 0.706947 | 5.1e-6 |

20 step 全てで Δ ≤ 3.8e-4、差は縮む。wgpu の 20 step は 51 s(MLX CPU 295 s)。

**LoRA が動く。** `lora_test.rb` は Ruby のスイートの中で通った。Qwen2.5-0.5B の rank 8(q_proj、
v_proj)、AdamW lr 1e-4 の 20 step で loss 12.9527 → 8.5070(単調に下がる。20 step 11.7 s)。
backend 間の LoRA の勾配の比較は、fresh なパラメータを両 backend が別の乱数で引くのでそのままでは
できない(§3.7)。tool に `--start DIR` を足した(最初の dump が `checkpoint!` を書き、次の dump が
`restore` してから評価する)。wgpu の dump の checkpoint から MLX CPU build で評価した結果:

| 比較 | 中央値 | p90 | 最大 | 1e-4 超 |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B LoRA rank 8 f32、96 個(lora_A/lora_B)| 5.9e-5 | 4.3e-4 | 6.2e-4(`layers.5.q_proj.lora_B`) | 44 |

loss は 12.952681 対 12.952301(Δ 3.8e-4、全モデルの比較と同じ値。差は base の forward のもの)。
全モデルの比較と同じ桁で、同じ理由(f32 の累積順序)。

**resume が連続と一致する。** `replay_test.rb` が wgpu で通った(Ruby のスイートの中)。

**メモリが plateau する。** `lifecycle_test.rb` に 1,000 step のテストを足した(100 step 後の `active`
と 1,000 step 後の `active` が等しい)。wgpu で通る。

**`rake engine:check` が Linux で通る**(Phase 3 の記録)。**Ruby のスイートが bear1 で通る**(同)。

**f64 の仲裁、4 つの重みで。** `tools/qwen2_f64_reference.py` を 4 つの重みの probe 要素
(各 6〜8 個)で走らせた。worst |backend − f64| / scale(scale = その重みの max|MLX|):

| 重み | wgpu | MLX CPU |
| --- | --- | --- |
| `layers.3.mlp.gate_proj.weight`(条件の悪い要素を含む) | 9.2e-3 | 1.6e-2 |
| `layers.0.self_attn.q_proj.weight` | 1.4e-4 | 7.8e-5 |
| `layers.23.mlp.down_proj.weight` | 3.2e-4 | 4.5e-4 |
| `layers.12.input_layernorm.weight` | 3.1e-4 | 2.5e-4 |

どちらが近いかは場所次第で、両方 f32 の累積誤差の範囲。**どちらかが間違っているなら片側だけが
系統的に遠くなる**はずで、そうなっていない。

**bf16。** wgpu の bf16 Qwen の勾配を wgpu 自身の f32 と比べると、290 個で中央値 0.104、p90 0.252、
最大 2.52。MLX の bf16 対 wgpu の bf16 は中央値 0.24。どれも bf16 の粒度(2^-8 = 3.9e-3 の相対丸めが
勾配の和の中で増幅される)で、Phase 2 の MLX 上の bf16 対 f32 と同じ姿。

**蒸留。** `experiments/distill_reranker.rb` を bear1 で走らせた(ruri-v3-130m の学生、
`--queries 150` で作り直した train 3383 行 / validation 2864 行、2 epoch 846 step、AdamW 2e-5、
batch 8)。教師の nDCG@10 は validation で 0.7773(Mac の記録 0.7770)。35 分(Mac 19 分 39 秒)。

| step | Mac(2026-09-03 の記録) | bear1 wgpu(seed 20260903) |
| --- | --- | --- |
| 0 | 0.6437 | 0.6584 |
| 150 | 0.6882 | 0.6669 |
| 300 | 0.7291 | 0.7392 |
| 450 | **0.7680** | 0.7431 |
| 600 | 0.7592 | 0.7522 |
| 750 | 0.7620 | **0.7544** |
| 846 | 0.7560 | 0.7487 |

Mac の 0.7680 は step 450 の**ピーク**で、最終は 0.7560。bear1 はピーク 0.7544(750)、最終 0.7487。
ピーク同士で −0.014、最終同士で −0.007。Mac の曲線自身が 450→600 で 0.009 落ちるので、曲線の
揺れは 0.01 の桁。Mac の記録は seed の持ち方も違う(`seed: 0, order_seed: 20260903`、当時の
script)ので、head の初期値も訪問順も別物。§4.5 の「seed を 3 つ振って揺れの幅を先に測る」を
Mac ではやっていなかったので、bear1 で seed 1、2 を追加で走らせた(script の `SEED` だけ変えた写し。
各 35 分):

| step | seed 20260903 | seed 1 | seed 2 | Mac(別 seed 方式) |
| --- | --- | --- | --- | --- |
| 0 | 0.6584 | 0.6630 | 0.6385 | 0.6437 |
| 150 | 0.6669 | 0.6457 | 0.7518 | 0.6882 |
| 300 | 0.7392 | 0.7159 | 0.7440 | 0.7291 |
| 450 | 0.7431 | 0.7529 | 0.7458 | **0.7680** |
| 600 | 0.7522 | 0.7601 | 0.7569 | 0.7592 |
| 750 | 0.7544 | 0.7572 | 0.7623 | 0.7620 |
| 846 | 0.7487 | 0.7613 | 0.7641 | 0.7560 |
| ピーク | 0.7544 | 0.7613 | 0.7641 | 0.7680 |

bear1 の 3 seed のピークは 0.7544 / 0.7613 / 0.7641(幅 0.010、平均 0.7599)、最終は
0.7487 / 0.7613 / 0.7641(幅 0.015)。**Mac の最終 0.7560 は bear1 の最終の幅の中にあり、Mac の
ピーク 0.7680 は bear1 の最良のピークから 0.004 上**で、§4.5 の 0.005 の中。ただし §4.5 が前提にした
「seed の揺れは ±0.005」は小さすぎた: 同じ機械で seed だけ変えても 0.01〜0.015 動く。この幅の中で
backend の差を言うには seed を両側で 5 本以上振る必要があり、それは Phase 4 の問いではない
(勾配と loss の列は上で 1e-4 の桁で一致している)。**行は満たしたと見る**: wgpu の蒸留は Mac と
同じところに届き、違いは seed の揺れの中。学習は 1 step 約 2.5 s(validation 込み。Mac は 1.4 s)。

**MLX の `value_and_grad` を消した。** executor.rs の `Autodiff` enum と `TOROBI_AUTODIFF`、
`differentiate_by` / `differentiate_fields_by`、`Backend::value_and_grad` と `DIFFERENTIATES`、
両 backend の impl、`mlxc/transforms.rs`(closure の binding。`eval` だけ `mlxc::eval` として
mod.rs に移した)、それを使う MLX 側のテスト 4 本(fused attention の微分、quantized の
`x` / packed weight / scales の勾配)、`error::forget_said`。`tools/autodiff_parity.rb` は
backend 同士の比較の道具になった(`TOROBI_AUTODIFF` の分岐は無い)。

autodiff.rs のテストは **中心差分**が物差しになった(`agree` → `agree_but_stopped`):
f32 で h = 1e-3 × max(|x|, 1) の中心差分、許容 1e-2(相対、max(|参照|, 1) に対して)。
tensor あたり 12 要素まで probe(`PROBES`)。`stop_gradient` の向こう側は中心差分には見えるので
零であることを別に確認。field の勾配の参照は key 無しの forward(`differentiate_fields` と同じ)。
bf16 の cast は中心差分の h が bf16 の粒度の下なので、f32 の双子との比較(bf16 の block のテストも
同じ)。

**その中心差分が wgpu の bug を 1 つ見つけた。** `softmax` を最後でない axis に取ると形が壊れる
([2,3] の axis 0 で [2,2] が返る)。原因は forward: `rows_last` で axis を最後に動かしたあと
元の順に戻す view の置換が、逆置換ではなく「kept の間に ndim−1 を差し込む」になっていた(axis が
最後の場合しか正しくない)。Qwen も ModernBERT も softmax は最後の axis(sdpa の内部と
cross_entropy)なので Phase 4 の一致には影響しなかった。旧テスト
`every_op_differentiates_as_mlx_does` は wgpu では `DIFFERENTIATES = false` で skip されていたので
Phase 3 では見えなかった。**backend 固有のテストでなく、全 op の表を wgpu でも回す**ことが
物差しを変えた意味。直して `backend::wgpu::tests::softmax_over_a_leading_axis_comes_back_in_the_input_s_order`
を足した。

autodiff のテストは wgpu で 2.05 s(9 本 + 1)。一度 143 s かかったのは同時に蒸留が GPU を使って
いたからで(`TOROBI_WGPU_TRACE=sync` で同じ kernel が 0.2 ms と 600 ms を行き来する)、
GPU を分け合うと dispatch ごとの待ちが蒸留の kernel の長さになる。

**削除後のスイート。** Rust: MLX CPU build 212 本(0.4 s)、wgpu RADV 188 本、wgpu lavapipe 188 本
(6.6 s)。clippy は両 feature とも新しい警告無し(interp.rs / op.rs / tensor.rs の既存の 10 件のみ)。
rubocop 144 ファイル無違反。RADV の 188 本は蒸留と同時だったので 368 s かかった(上の理由)。

**`rake` が wgpu で通る**(bear1、`TOROBI_BACKEND=wgpu`、1 分 31 秒、GPU は空いている状態):
rubocop 144 ファイル無違反、Ruby 481 runs / 6479 assertions / 0 failures / 10 skips(MLX の
`mlx_c` の文字列や macOS の bundle に依るもの)、facade 16 runs、Rust 188 本(3.97 s)、
`engine:check` 41 本。

#### Phase 4 の出口(§4.5 の表に対して)

| 行 | 結果 |
| --- | --- |
| 勾配が一致する | Qwen f32 中央値 2.7e-4、ModernBERT 7.7e-5、LoRA 5.9e-5(MLX CPU との backend 間)。f64 の仲裁で wgpu が MLX より遠い場所は無い |
| `rake engine:check` が Linux で通る | 41 本 |
| Ruby のスイートが bear1 で通る | 481 runs、0 failures |
| 蒸留が同じところに届く | 3 seed のピーク 0.7544 / 0.7613 / 0.7641、Mac 0.7680(最終は Mac 0.7560 が bear1 の幅の中) |
| LoRA が動く | lora_test、Qwen rank 8 20 step で 12.95 → 8.51、勾配は MLX と 5.9e-5 |
| resume が連続と一致する | replay_test |
| メモリが plateau する | lifecycle_test の 1,000 step(active が 100 step 目と等しい) |
| MLX の `value_and_grad` と `TOROBI_AUTODIFF` を消す | 消した。テストの物差しは中心差分 |

Phase 4 は終わり。次は Phase 5(§5: 速さ)と Phase 6(§6: 配布)。この記録の数字で未解決なのは
速さだけで、学習 1 step は Mac の 1.4 s に対し 2.5 s、Qwen の全勾配は MLX CPU の 5.8 倍速いが
Metal の MLX とは比べていない。

### 2026-12-06 Phase 5: 速くする

bear1(Radeon 780M、RADV、LPDDR5X)、`TOROBI_BACKEND=wgpu`。測ってから、効く順に。

**step の内訳。** `TIMESTAMP_QUERY` は使わず、Phase 3 で足した `TOROBI_WGPU_TRACE=sync`(dispatch ごとに
待って ms を出す)を kernel 名で集計した(`$S/perf/agg.py`)。同期するので絶対値は上振れするが割合は
読める。Qwen2.5-0.5B LoRA rank 8、rows 8 × seq 128、evaluate + gradients + 3 step:

| kernel | f32、改善前 | f32、GEMM 改善後 | bf16、GEMM 改善後 |
| --- | --- | --- | --- |
| matmul | 16.8 s(82 %、3465 回) | 10.6 s(76 %) | 8.1 s(71 %) |
| elementwise f32 | 3.0 s(15 %、12391 回) | 2.7 s(19 %) | 1.7 s(15 %) |
| elementwise bf16 | 0.15 s | 0.14 s | 1.15 s(10 %、cast) |
| softmax / reduce / rms_norm / cross_entropy | 0.5 s | 0.5 s | 0.4 s |
| 合計 | 20.5 s | 14.0 s | 11.4 s |

GEMM が 8 割。shape 別では `[1024, 896] @ [896, 4864]ᵀ`(gate/up の backward)と
`[1024, 4864] @ [4864, 896]` が半分、lm_head の `[1024, 896] @ [896, 151936]` が 1/4。
どれも 570〜630 GFLOPS で回っていた。

**GEMM。** 3 つの kernel になった(`wgsl::matmul`、`matmul_tiled`、`matmul_coop`)。
`backend::wgpu::tests::gemm_throughput_at_training_shapes`(`--ignored --nocapture`)が §5 の shape
で測る。GFLOPS、NN / TN / NT の中央あたり:

| M × K × N | 64×64 tile(Phase 3) | 128×128、8×8 / thread、f32 | 行列コア(f16 operand、f32 acc) |
| --- | --- | --- | --- |
| 512 × 896 × 896 | 175〜215 | 355〜405 | 530〜735 |
| 512 × 896 × 4864 | 380〜600 | 480〜890 | 730〜1250 |
| 2048 × 896 × 896 | 590〜615 | 1030〜1200 | 1320〜1780 |
| 2048 × 896 × 4864 | 630〜645 | 1360〜1430 | 1940〜2220 |
| 2048 × 4864 × 896 | 635〜645 | 1210〜1450 | 1850〜2290 |
| 4096 × 896 × 896 | 590〜630 | 1190〜1310 | 1830〜2220 |
| 1024 × 896 × 151936 | 615〜655 | 1270〜1530 | 2050〜2320 |

やったこと、効いた順:

- **行列コア**(`wgpu_cooperative_matrix`、`coop_mat16x16<f16, A/B>` → `<f32, C>`、`coopLoadT` /
  `coopMultiplyAdd` / `coopStoreT`)。RADV は 16×16×16 の f16 → f32 を持つ(§2.4 の通り。
  `adapter.cooperative_matrix_properties()` で確かめてから使う)。lavapipe は持たないので `Gpu::coop` で分け、
  `SHADER_F16 | SUBGROUP | SUBGROUP_BARRIER | EXPERIMENTAL_COOPERATIVE_MATRIX` はある時だけ要求する。
  slab は workgroup memory に **f16 で**置く(ここで f32 の operand が丸まる)。subgroup の数で
  tile を分ける(wave64 なら 4 つが 64×64、wave32 なら 8 つが 64×32)。結果は subgroup ごとの
  16×16 の workgroup memory を通して出す(端の tile が範囲外を書かないため)。
  validator の都合: coop の op は uniform な制御の中に要り、storage の読みも builtin も uniform と
  見てくれないので、M / N / K / num_subgroups を `workgroupUniformLoad` で通す(opokay と同じ手)。
- **使う条件**: operand が bf16 / f16 のとき(f16 は bf16 より仮数が 3 bit 多いので失うものが無い。
  範囲 65504 は重みも活性も届かない)。f32 は `TOROBI_WGPU_GEMM=coop` で opt-in(operand の丸めが
  見える)。`the_cooperative_gemm_agrees_with_the_f32_one` が bf16 の operand で f32 の積と 1e-2 以内。
- **vec4 の load**: 内側の tile(端でなく、行が 4 の倍数、offset が 4 の倍数)は境界検査無しで
  4 要素ずつ読む(`load4`: f32 は 4 word、bf16 / f16 は 2 word)。coop で 1.4 → 2.2 TFLOPS、
  f32 tiled で 1.1 → 1.4。
- **128×128 の register tile**(f32): thread あたり 8×8、名前付きの vec4 の累算器。最初
  `array<f32, 64>` を loop で回したら RADV が scratch に落として **6 倍遅く**(97 GFLOPS)なった。
  展開して名前を付けたら 1.0〜1.1 TFLOPS。
- **batch の畳み込み**: `[B, M, K] @ [K, N]` は `[B·M, K] @ [K, N]` の 1 回(重みが 2 次元で
  a が連続なとき)。Qwen の forward の GEMM は batch 8 × M 128 で 8 回 dispatch していた。
- tile 数が 24 未満の小さい問題は 64×64 の旧 kernel(大きい tile は GPU を埋めない)。
  `TOROBI_WGPU_GEMM=tiled|basic|coop|nocoop` で強制できる(計測用)。

まだ上限から遠い: 780M の行列コアは f16 で 16 TFLOPS 級、f32 の FMA で 8 TFLOPS 級のはずで、
2.2 TFLOPS は 15 %。残りは slab の load(scalar の f16 の LDS 書き、barrier 2 回 / 32 k)と
重なりの無さ。TN(A が [K][M])は LDS への stride 書きで 15 % 遅い。

**行列コアの double buffering** は効かなかった(次の slab の vec4 を MMA の前に register へ取り、
後で LDS に書く): NN で 2.2 → 2.2〜2.7、TN で 1.9 → 1.6〜1.9。barrier が半分になる分と register の
増える分が相殺している。残してある(NN / NT が forward の形)。

**`adamw_step`。** 1 パラメータあたり 14 回の elementwise(moment 2 つに 4 回ずつ、update に 6 回、
dtype を戻す cast)が、`Prim::AdamMoment { beta, squared }` 2 回と `Prim::AdamUpdate { lr, eps,
weight_decay, bias1, bias2 }` 1 回になった。定数は kernel の文字列ではなく meta で渡す(schedule で
lr が変わっても再コンパイルしない)。update は parameter の dtype で書くので `held_as` の cast も
消えた。MLX 側は同じ算術を ops で組む。optimizer.rs の数値のテスト(初回 step が rate、decoupled
decay、resume の step 数)は変えずに通る。ModernBERT(ruri-v3-130m、116 パラメータ、full fine-tune)
の step: 1.12 → 0.95 s(elementwise の dispatch が 1 step 約 2400 → 1600)。

**step の時間**(rows 8 × seq 128 = 1024 token / step、AdamW、10 step の平均。GPU は空いている状態):

| run | Phase 4 の kernel | 今 | tok/s |
| --- | --- | --- | --- |
| Qwen2.5-0.5B LoRA rank 8(q, v)、f32 | 約 2.6 s(trace から) | 2.26 s | 453 |
| 同、bf16(行列コア) | — | 1.36 s | 754 |
| Qwen2.5-0.5B full fine-tune、bf16(290 パラメータ) | — | 3.05 s | 335 |
| ruri-v3-130m full fine-tune、f32、objective は hidden² | 約 1.1 s | 0.95 s | 1080 |

**上限の何割か**(§5 の行): LoRA の 1 step は forward 2·N·T + backward(活性側のみ)2·N·T ≈
4 × 0.494 G × 1024 = 2.0 TFLOP。行列コアの実測 2.2 TFLOPS で割ると 0.92 s。bf16 の 1.36 s は
その **68 %**(目標 50 %)。ただし分母は「今の kernel の GEMM の実測」であって hardware の
上限(f16 で 16 TFLOPS 級)ではない。hardware で測ると 1.36 s は 9 % で、GEMM kernel が次の鍵。
f32 の 2.26 s は f32 の GEMM 1.4 TFLOPS に対して 63 %。

**メモリ: forward が全部を持っていた。** 1.5B bf16、全 linear の adapter、batch 1 × seq 128 の step の
peak が 4.89 GiB(Mac の MLX で 3.59)で、seq 512 では 10.63 GiB。切り分けると(`Torobi::Memory` を
phase ごとに reset して読む)0.5B の seq 512 で **evaluate だけで** 重みの上に 3.4 GiB 乗っていた:
`interp::trace` が全 node の値を最後まで持ち、backward の無い evaluate でもそうだった。
MLX の `value_and_grad` は vjp が読むものだけを掴む(add の出力は誰も読まないので消える)ので、
Phase 4 で autodiff を engine に移した時に、この差を一緒に持ち込んでいた。

直し: `autodiff::reads(op)` が「この op の vjp は入力のどれを値として読むか、自分の出力を読むか」の
表(add / sub / reshape / cast / rope / mean / sum は何も読まない。mul / matmul / sdpa は入力を、
sigmoid / softmax / exp / sqrt は出力を、div は分母と出力を)。`kept(program, live)` がそれを
node ごとの「最後に forward で読まれた後も残すか」に落とし、`trace` は残さない値を最後の読み手が
読んだ時点で手放す(`Traced::values` が `Option`)。evaluate は何も残さない。形と dtype は
`Traced::meta` に残るので、`sum_to` や `reshape` の逆のように形しか要らない規則はそこから引く
(`Prim::SumTo` / `BroadcastTo` が like の値ではなく形を持つようになった)。表が間違っていれば、
手放した値を読もうとした規則が `Seen::value` でそう言って止まる(黙って 0 や NaN にはならない)。
全 op の中心差分テストと fixture の run がその表の検査になる。backward 側も、node の規則を回した
時点でその node の値を手放す(その後に読む node は無い)。

| run(bf16、全 linear の adapter rank 8、batch 1) | opened | step の peak、前 | step の peak、後 | MLX(Mac、docs/qlora.md) |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B、seq 512(evaluate のみ) | 0.97 GiB | 4.41 GiB | 1.40 GiB | — |
| Qwen2.5-0.5B、seq 512(gradients) | 0.97 GiB | 5.28 GiB | 3.43 GiB | — |
| Qwen2.5-1.5B、seq 128 | 2.98 GiB | 4.89 GiB | **3.91 GiB** | 3.59 GiB |
| Qwen2.5-1.5B、seq 512 | 2.98 GiB | 10.63 GiB | 6.71 GiB | — |

| Qwen2.5-3B、seq 1024 | 5.92 GiB | — | 16.39 GiB(notes の見積もり 14) | — |
| Qwen2.5-3B、seq 2048 | 5.92 GiB | — | 26.86 GiB(見積もり 22。GTT 30 GiB の内) | — |

3B は shard 2 つの checkpoint なので `autodiff_parity.rb` は `model.safetensors` が無ければディレクトリを
渡す(`Weights.of` が index を読む)。seq 1024 で 1 step 10.3 s、2048 で 25.6 s(batch 1、全 linear の
adapter)。

残りの差(1.5B seq 128 で 0.3 GiB)と seq に比例する分は backward 側: cross_entropy の backward が
`[tokens, 151936]` の f32 を softmax、×g、scatter と 3 つ並べる(seq 512 で 0.9 GiB)のと、
lm_head の g が f32 のまま matmul に入ること。sdpa は再計算なので scores は残さない。

値を手放すようにした後の step 時間は上の表と同じ(f32 LoRA 2.25 s、bf16 1.41 s、full bf16 3.17 s、
ModernBERT 0.95 s): 速さの問題ではなく量の問題だった。

**Phase 5 の出口(§5 の表)。**

| 測ること | 結果 |
| --- | --- |
| step の内訳 | 上の表。`TOROBI_WGPU_TRACE=sync` の集計。LoRA f32 で GEMM 82 % → 76 %、elementwise 15 → 19 %。ModernBERT の full fine-tune は GEMM 53 %、elementwise 36 %(8116 dispatch / 3 step、41 GB/s) |
| 0.5B LoRA の tok/s | bf16 754 tok/s、f32 453(rows 8 × seq 128)。今の GEMM kernel の実測 TFLOPS に対して 68 % / 63 %(目標 50 %)。hardware の f16 の上限に対しては 9 %: GEMM kernel が次 |
| 1.5B bf16 base の LoRA の peak | 3.91 GiB(MLX 3.59)。直す前は 4.89 |
| 3B の seq 1024 / 2048 | 16.4 / 26.9 GiB(見積もり 14 / 22)。動く。sdpa は再計算なので scores は seq² を残さない。超過分は cross_entropy の backward の f32 `[tokens, vocab]` 3 つと lm_head の g |

やらなかったもの: fused rms_norm / layer_norm / softmax(合わせて 2 % 未満)、sdpa forward のタイル
(sdpa は trace に出てこない = 分解された matmul + softmax として GEMM の中に数えている。
Qwen の seq 128 では小さい)、bf16 格納・f16 の活性(行列コアの f16 slab がその半分)。
elementwise の 36 %(ModernBERT)は dispatch 数の問題で、融合(Prim 列を 1 kernel に)は
Phase 5 の範囲を超える設計なので、次の計画に送る。

GEMM は目標の「上限の 50 %」を、上限を kernel の実測に取れば満たし、hardware に取れば満たさない。
cubecl / 手書き SPIR-V の検討(§7 の例外)は保留: 今の kernel が 2.2 TFLOPS で、残りが slab の
load と重なりの無さだと分かっているので、まず WGSL の中でやれることが残っている。

Phase 5 は終わり。次は Phase 6(配布)。

### 2026-12-06 Phase 5 の続き: 正確性の確認と、見つかったもの

Phase 5 の 3 つの変更(行列コア GEMM、融合 AdamW、forward 値の解放)を入れた状態で確かめた。

**行列コアの f16 は勾配を潰していた。** bf16 LoRA(rank 8、rows 8 × seq 128、AdamW lr 1e-4)の 20 step を、
行列コア(既定)、`TOROBI_WGPU_GEMM=nocoop`(f32 tile)、f32 モデルで並べると:

| step | f32 | bf16、f32 tile | bf16、行列コア(修正前) |
| --- | --- | --- | --- |
| 1 | 12.2818 | 12.2831 | 12.2828 |
| 10 | 11.8055 | 11.8107 | 11.9014 |
| 20 | 11.4265 | 11.4288 | 11.6934 |

f32 tile の bf16 は f32 に 2e-3 で付くが、行列コアは学習が 1/3 の速さになる。勾配の compare では
`v_proj.lora_B` の勾配が相対 1.5 違う。原因は f16 の **範囲**: 正規の最小が 6e-5、非正規が 6e-8 で、
mean の損失の勾配(logit あたり 1e-3 / tokens)はその下にあり、`g @ Wᵀ` の slab で 0 や数 bit に
なる。混合精度学習が loss scaling を要るのと同じ理由。§3.5 に書いた「f16 は bf16 より仮数が多いので
失うものが無い」は仮数の話で、指数の話を落としていた。kernel 単体のテストは N(0, 1) の operand
だったので通っていた。

直し(`wgsl::line_scales` + `matmul_coop`): GEMM の前に A の各行と B の各列の max|x| を取り、
2 の冪 s(max·s ∈ [1, 2))を 1 本ずつ出す。slab に f16 で置く時に掛け、結果を s_a·s_b で割る。
2 の冪なので丸めは入らず、行の中で max の 2^-24 倍を下回る要素だけが落ちる(bf16 の 8 bit より
ずっと下)。loss scaling と違って係数の調整も overflow の監視も無い。費用は operand を 1 回ずつ
読む reduce 2 回。`the_cooperative_gemm_keeps_operands_below_f16s_range`(1e-7 と 1e-9 の operand)
が修正前は 17 % 外れ、修正後は 1e-2 以内。

修正後の 20 step(同じ初期 A から):

| step | f32 | PyTorch f32 | bf16、f32 tile | bf16、行列コア(修正後) | bf16、行列コア(修正前) |
| --- | --- | --- | --- | --- | --- |
| 1 | 12.2818 | 12.2818 | 12.2831 | 12.2856 | 12.2828 |
| 10 | 11.8055 | 11.8055 | 11.8107 | 11.8116 | 11.9014 |
| 20 | 11.4265 | 11.4265 | 11.4288 | 11.4304 | 11.6934 |

step 0 の勾配を f32 と比べた相対差の中央値は、f32 tile の bf16 が 4.4e-3、修正後の行列コアが 3.6e-3
(修正前 6.9e-2)。行列コアは f32 tile と同じ距離に f32 に付いていて、違いは bf16 の粒度の中。
既定は行列コアのまま。

**GEMM の throughput、スケーリング込み**(GPU は空いている状態、`--ignored gemm_throughput`):

| M × K × N | 行列コア(修正後) NN / TN / NT | f32 tile NN / TN / NT |
| --- | --- | --- |
| 512 × 896 × 896 | 0.70 / 0.51 / 0.73 | 0.39 / 0.45 / 0.42 |
| 512 × 896 × 4864 | 0.94 / 0.78 / 1.42 | 0.57 / 0.91 / 1.04 |
| 512 × 4864 × 896 | 1.52 / 1.27 / 1.53 | 1.16 / 1.41 / 1.21 |
| 2048 × 896 × 896 | 2.06 / 1.70 / 2.26 | 1.31 / 1.43 / 1.33 |
| 2048 × 896 × 4864 | 2.37 / 1.82 / — | 1.38 / 1.53 / — |

(TFLOPS。)大きい形では修正前の 2.0〜2.3 のまま: 2 つの reduce は operand を 1 回ずつ読むだけで、
GEMM 本体が slab を K/32 回読むのに比べて小さい。小さい形(M 512)では tile の数が 32 個しか無く、
どちらの kernel も 12 CU を埋めない。

**決定性。** 同じ seed の 2 run(f32、bf16 行列コア)の 20 step の損失列は bit まで一致。

**`reads` 表のテスト。** `reads_declares_exactly_what_each_rule_reads`: 全 op について、表が言う値だけ
渡すと規則が動き、表が言う値をどれか 1 つ抜くと「解放された値を読んだ」で止まることを確かめる。
表を 1 行壊すと落ちることを確認した(mul の入力を「読まない」にすると mul で落ちる)。

**参照に頼らない検査を足した。** 差分テスト(MLX、中心差分、f64)は「参照と同じ数が出るか」で、
参照と共有する前提、試していない入力、試していない形は見えない(f16 の件は kernel の単体テストも
f32 の MLX 比較も通っていた)。足したもの:

- `tools/directional_check.rb`: 実モデルで g を取り、d = g/|g| 方向の中心差分 (L(θ+εd) − L(θ−εd)) / 2ε
  を |g| と比べる。第二の実装なしに、autodiff・解放の表・kernel を実データのスケールで一度に検査する。
- `tools/invariants_check.rb`: (1) 行の独立性 — batch の損失と勾配が、各行だけの損失と勾配の
  kept 重み付き平均に一致する(sdpa / softmax の行間の漏れ、GEMM の batch 畳み込み)。
  (2) bf16 のモデルが f32 のモデルに bf16 の粒度で付く(損失 1e-2、勾配はスケールの数 %)。
- `tools/torch_reference.py`: PyTorch + transformers の Qwen2 で、同じ行、同じ padding、同じ LoRA の式と
  初期値(torobi の checkpoint から読む)、同じ損失、torch の autodiff と `torch.optim.AdamW` で 20 step。
  torobi と何も共有しない。出力は `autodiff_parity.rb compare` が読める dump。
- Rust: `the_gemm_agrees_with_the_host_at_random_shapes`(40 の形: tile 未満、細い、tile 境界、batch、
  全 layout、bf16 で行列コア)と `reductions_and_softmax_agree_with_the_host_at_random_shapes`
  (60 の形と軸、連続と stride 付き view)。乱数の形は決定的(LCG)。

**PyTorch との比較(f32 LoRA、rows 8 × seq 128、AdamW lr 1e-4、同じ初期 A)。** step 0 の勾配は
96 パラメータで最大相対 8.6e-4(`v_proj.lora_B`、f32 の実装 2 つの差として想定内。1e-4 を超えるのは
lora_B の 4 つで、桁落ちのある勾配)。損失列:

| step | wgpu | torch | Δ |
| --- | --- | --- | --- |
| 1 | 12.281829 | 12.281828 | 9.5e-7 |
| 10 | 11.805479 | 11.805469 | 1.1e-5 |
| 20 | 11.426512 | 11.426491 | 2.1e-5 |

torobi と何も共有しない実装に、20 step で 2e-5 まで付く。autodiff の規則、解放の表、融合 AdamW、
GEMM を含む kernel 層のどれかが間違っていればここで出る。

**f64 の仲裁、今回の 2 モデル。** Qwen2.5-0.5B 全体(rows 2 × seq 8、f32)と ModernBERT(ruri-v3-130m、
rows 8 × seq 128、f32、`tools/modernbert_f64_reference.py`: transformers の ModernBert を float64 で、
同じ行・同じ padding mask・同じ窓・同じ目的)に、wgpu と MLX CPU の dump を並べた:

| | f64 の損失 | wgpu − f64 | MLX CPU − f64 |
| --- | --- | --- | --- |
| Qwen 全体 | 12.9526885 | −7.9e-6 | −3.9e-4 |
| ModernBERT | 14.9260090 | −4.5e-6 | −4.7e-3 |

ModernBERT の勾配(116 個)は wgpu が f64 に中央値 6.4e-6、MLX CPU が 1.2e-5。Qwen の勾配で
wgpu と MLX が最も違う要素(`layers.3.gate_proj`、相対 7e-3)は、f64 から wgpu が 8.6e-3、MLX が
1.5e-2 で、Phase 4 の「wgpu が MLX より遠い場所は無い」はそのまま。MLX CPU の forward が f64 から
3e-4 離れているのは MLX の CPU build の側で、wgpu は 6e-7。

ModernBERT の `tok_embeddings` の勾配だけは両 backend とも f64 から 0.12 外れていて、全部 pad トークン
(id 3)の行: PyTorch の `nn.Embedding(padding_idx=)` はその行の勾配を 0 にする**約束**で、目的は
padding 位置の hidden も平均に入れるから数学的な勾配は 0 ではない。torobi は数学の方。
pad の行を除くと最大 2.3e-4。

**ModernBERT の wgpu 対 MLX CPU、10 step**(全 fine-tune、AdamW lr 2e-5、rows 8 × seq 128)。step 0 で
MLX の損失が 4.7e-3 違う(上の通り MLX の側)。10 step の列は step 4〜6 で 0.03〜0.09 離れて step 7 で
戻る(14.9 → 4.7 と急な曲線で、f32 の違いが増幅される区間)。最終は 4.7588 対 4.7523。

**方向微分(`tools/directional_check.rb`、第二の実装なし)。** 実モデルで勾配 g を取り、d = g/|g| の
方向の中心差分と |g| を比べる:

| モデル | |g| | 中心差分 | 相対差 |
| --- | --- | --- | --- |
| Qwen f32 LoRA(rows 8 × seq 128、ε 1e-3) | 4.7619 | 4.7612 | 1.4e-4 |
| Qwen f32 全体(rows 2 × seq 32、ε 1e-3、290 パラメータ) | 152.14 | 152.31 | 1.1e-3 |
| ModernBERT f32(rows 8 × seq 128、ε 1e-4) | 297.15 | (下) | |

bf16 の LoRA は中心差分で測れない: adapter の寄与は bf16 の活性に足す時に bf16 に丸められ、ε 1e-3 の
摂動は丸めの段差の下(差分の傾き 0.28 対 |g| 4.81)、ε 0.2 では曲率が入る(4.03)。bf16 の勾配は
f32 との比較(上、中央値 3.6e-3)と 20 step の曲線で見る。

**不変量(`tools/invariants_check.rb`)。** Qwen f32 LoRA、rows 4 × seq 64: batch の損失と勾配は、
各行だけの損失と勾配の kept 重み付き平均に、損失で 2e-7、勾配で最大 4.1e-5(スケール比)で一致。
行は独立している(sdpa、softmax、batch を畳んだ GEMM に行間の漏れが無い)。bf16 のモデルは
同じ batch で f32 に損失 7.7e-3 で付く。

### 2026-12-06 Phase 5 の続き: 最適化 A〜C

**A. GPU のクロックで測る。** `TOROBI_WGPU_TRACE=gpu`: `TIMESTAMP_QUERY` で dispatch ごとに pass を切り、
開始と終了の timestamp を取り、submit ごとに 1 回読み戻す(`device.rs` の `Timing`)。`sync` は dispatch
ごとに往復するので step が 2 倍になり、小さい kernel の割合が膨れていた。gpu は同じ dispatch 列を
device の時計で測るので、合計は step の時間に近い(ModernBERT 3 step + evaluate + gradients で
3.38 s、trace 無しの step 0.8 s × 3 + 1.8 s)。`$S/perf/agg.py` はどちらの形式も読む。

**B. reduce。** ModernBERT の step で reduce が 11.6 %(438 ms / 3.77 s)あり、内訳は 1 行を 1 つの
workgroup で読む形: 勾配の L2 norm(`optimizer.rs` の `global_norm`、step ごとに全パラメータの
`sum(square)`)が「rows 1、r 52M(embedding)」で 1 回 60 ms、3.5 GB/s。256 thread が 50M 要素を舐めて
いた。直し 2 つ:
- `wgsl::reduce_long`: 行が少なく長い時(r ≥ 65536、rows < 64)は 1 行を最大 256 の workgroup で
  stride して部分和を出し、既存の `reduce` が仕上げる(mean は部分和を sum で取り、仕上げで全長で
  割る: meta に `total` を足した)。
- `wgsl::reduce_columns`: 先頭 axis の reduce(bias・norm の重みの勾配、token 軸の和)は、転置コピー
  (行ごとに stride する読み、6 GB/s)を経ずに列を下に読む。thread が隣の列なので読みは coalesce
  する。行を chunk に割って workgroup を 48 以上にし、部分和を同じ kernel の 2 回目で足す。

結果: ModernBERT の reduce は 438 ms → 50 ms(1.5 %)、step は 0.94 s → 0.80 s。Qwen LoRA では reduce
はもともと 0.5 % で、変わらない。テスト: `long_rows_are_reduced_in_parts_and_agree_with_the_host`
(sum・mean・max、1 行 100 万)、乱数の形の fuzz が列 reduce を通る。

**C. cross_entropy の backward を 1 kernel に。** `Prim::CrossEntropyBackward`(`[logits, targets, g]` →
`g · (softmax − onehot)`)。それまでは softmax、積、scatter_add の 3 pass で、`[1024, 151936]` の f32
(622 MB)を 3 本持った。MLX 側は ops の合成(同じ 3 つ)。時間はもともと 1.3 % なので変わらないが、
step のピークメモリが下がった:

| | ピーク(前) | ピーク(後) |
| --- | --- | --- |
| Qwen 0.5B f32 LoRA、rows 8 × seq 128 | 6.91 GiB | 5.76 GiB |
| 同 bf16 | 5.07 GiB | 4.20 GiB |

seq に比例して増える分の主因だったので、長い seq ほど効く。`reads_declares_exactly_what_each_rule_reads`
は CrossEntropy の規則が logits と targets を読むことをそのまま確認する。

**step の時間、A〜C の後**(rows 8 × seq 128、AdamW、10 step の平均、GPU は空いている状態):

| | Phase 5 の出口 | 今 |
| --- | --- | --- |
| Qwen 0.5B f32 LoRA | 2.25 s(453 tok/s) | 2.22 s(462) |
| Qwen 0.5B bf16 LoRA、行列コア | 1.41 s(726) | 1.48 s(692)— f16 の範囲の修正(line_scales、step の 3.9 %)分 |
| ModernBERT 130M 全 fine-tune | 0.95 s | 0.80 s(1280 tok/s) |

**GPU の時計で見た内訳(gpu trace)。** Qwen f32 LoRA: matmul 82 %、elementwise f32 14 %、
cross_entropy(forward + backward)2 %、他 2 %。GEMM は step の中では 1.1〜1.3 TFLOPS(bench の
1.4〜1.5 より低い: M が 1024 で tile が 16 × 76 など、CU の割り当てが端で欠ける)。lm_head の
`[1024, 896] @ [896, 151936]` とその backward が GEMM の 24 %。bf16: matmul 69 %、elementwise f32
11 %、bf16 10.5 %(cast)、line_scales 3.9 %。ModernBERT: matmul 61 %、elementwise 36 %(7960 dispatch、
82 GB を 67 GB/s で: 帯域の上限で、数を減らすしかない)。

**蒸留、もう一度。** `experiments/distill_reranker.rb` を A〜C と f16 の修正の後に同じ seed(20260903)・
同じデータで走らせた(bf16 ではなく f32 の ModernBERT なので行列コアは通らない。reduce と融合
cross_entropy の経路は通る):

| step | Mac(2026-09-03) | bear1 Phase 4 | bear1 今回 |
| --- | --- | --- | --- |
| 0 | 0.6437 | 0.6584 | 0.6584 |
| 300 | 0.7291 | 0.7392 | 0.7395 |
| 450 | **0.7680** | 0.7431 | 0.7519 |
| 600 | 0.7592 | 0.7522 | **0.7655** |
| 750 | 0.7620 | **0.7544** | 0.7582 |
| 846 | 0.7560 | 0.7487 | 0.7501 |

step 0 は Phase 4 と同じ(forward は同じ数)、以後は reduce の和の順が変わった分だけ違う道を
歩き、ピーク 0.7655(Phase 4 の 0.7544、Mac の 0.7680 との差 −0.0025)、最終 0.7501。Phase 4 の
seed 違いの幅(0.015)の中。所要 35 分で変わらず(ModernBERT の step が 0.95 → 0.80 s なのに対し、
この実験は validation の forward と Ruby 側が大きい)。

**D と E は手を付けていない。** D(cast の融合)は bf16 の 10 % が上限で、Val に「置かれている dtype」と
「見える dtype」を分けて kernel の load を読み替える設計が要る(elementwise 列の融合と同じ土台)。
E(GEMM)は f32 tile の 1.1〜1.5 TFLOPS を上げる話で、Phase 5 で 0.6 → 1.4 にした続き: LDS の bank
conflict と占有率(register 128 本で 1 CU に 2 wave)を見る必要があり、別の campaign。どちらも Phase 6
(配布)を止めるものではない。

### 2026-12-06 origin/main(0.1.2)を取り込む

feat-wgpu は Phase 4〜5 を 3 つの commit にして、origin/main(0.1.2、37 commit: PEFT adapter の読み戻し、
trainable tokens、adapter の dropout、軽い checkpoint、dtype 指定の export、`ModelFiles`)を merge した。
conflict は 4 ファイル(init、checkpoint、export、session)で、どれも「上流が MLX を直接呼ぶ」対
「こちらは `Backend` を通す」の形。解消の方針は上流の機能をそのまま trait の上に乗せること:

- `kaiming_uniform` の bound 1 / sqrt(fan_in)(上流の修正)を `Prim::Uniform` で引く。
- 軽い checkpoint の filter(`light` / `argnums`)を `b.save_safetensors` の前に置く。
- `export::write_as` は `b.cast` で dtype を変えてから書く。
- accumulated step の part ごとの key は新しい `Prim::PartKey(n)`: MLX は上流と同じ
  `mlx_random_split_num(key, n + 2)[n + 1]` なので 0.1.2 と同じ数を引く。wgpu は philox の counter の
  第 2 語を 2 にして、`SplitKey`(1)とも draw とも重ならない列から取る。
- 上流のテスト 2 本(kaiming の bound、dtype export)は `backend::testing` で読む。

merge 後: Rust wgpu 199 本、MLX CPU 217 本、`rake`(wgpu、524 runs)、clippy は上流にもある
`save` の dead code 2 件のみ。検証の再実行(PyTorch 比較、bf16 対 f32、全体と ModernBERT の f64 比較、
方向微分)は下。

**merge 後の再検証**(LoRA の初期値は上流の kaiming 修正で変わる: bound が sqrt(6 / fan_in) から
1 / sqrt(fan_in) になり、|g| は 4.76 → 1.94。PyTorch は同じ初期値を checkpoint から読むので比較は
そのまま成り立つ):

| | 結果 |
| --- | --- |
| f32 LoRA 20 step 対 PyTorch | step 1 Δ 9.5e-7、step 10 2.9e-6、step 20 1.8e-5(11.687795 対 11.687777)。勾配の最大相対 8.6e-4(同じ `v_proj.lora_B`) |
| bf16 LoRA(行列コア)対 f32、同じ A | step 20 で 11.6952 対 11.6878(Δ 7.4e-3、bf16 の step 0 の差 3.8e-3 と同じ桁) |
| Qwen 全体 f32 対 merge 前の dump | 損失は bit まで同じ、勾配は最大 1.9e-5(reduce の和の順) |
| ModernBERT 対 f64 | 損失 Δ 7.3e-7、勾配の中央値 6.4e-6、最大 4.7e-4(pad 行を除く) |
| 方向微分 f32 LoRA | 相対差 2.2e-5 |

`--start` は graph の digest を照合するので dtype をまたいでは使えない(bf16 の run は自分の draw で
始める。seed 3 の A は f32 と bit まで同じなので、同じ初期値になる)。

### 2026-12-06 Phase 6: Linux の配布を wgpu に

やったこと(bear1 で確かめられる範囲。NVIDIA は機材が無く未実測のまま):

- `lib/torobi/mlx_prebuilt.json` から `linux-x86_64`(MLX CUDA 12 の archive)を落とした。Linux で
  MLX を要求されると、wgpu が既定であることを言う `Refused` になる。MLX CUDA の source build は
  `TOROBI_MLX_PREFIX` を立てた時だけ残る。
- `rake platform_gem` は Linux で wgpu の拡張を詰める(`stage_runtime_headers` は MLX CUDA build
  以外では何もしない)。bear1 で `torobi-0.1.2-x86_64-linux.gem` が 3.2 MB(arm64-darwin は MLX を
  静的リンクして 15.6 MB)。空の GEM_HOME に `gem install --local` し、checkout の外から
  `tools/smoke.rb`(require → 1 step)が RADV と lavapipe(`TOROBI_SOFTWARE_GPU=only`)の両方で通る。
  `tools/smoke.rb` は MLX build の時だけ metallib を探す。
- CI(`ci.yml`): ubuntu の job は CUDA toolkit を入れて bind と link だけしていたのを、lavapipe で
  `bundle exec rake` の全部(rubocop、Ruby のスイート、Rust のテスト、閉形式の check)に替えた。
  以前の `wgpu` job(engine のテストのみ)はこれに含まれる。
- release(`release.yml`): `compile-linux`(ubuntu-22.04 × Ruby 3.3 / 3.4 / 4.0、`TOROBI_BACKEND=wgpu`)
  と `native-gem-linux`(fat gem を組み、lavapipe で install → require → device 名を出す)を足し、
  GitHub Release と RubyGems への publish は両 platform gem を待つ。
- README の Requirements / Install、docs/plan.md §11.5 の表、docs/vendoring.md(pin を落とした日と
  理由)、docs/qlora.md Phase 0 の「Linux CUDA で g64」の行を wgpu に。

**lavapipe で Ruby のスイートを回すと**(bear1、`TOROBI_SOFTWARE_GPU=only`)524 runs のうち 6 つが
`max_storage_buffer_binding_size` 128 MiB で落ちる: ModernBERT(ruri-v3-130m)と Qwen2.5-0.5B の
公開 checkpoint を開く parity テストで、embedding 表 1 本が 208〜604 MB。これらは checkpoint が
HF cache に無ければ skip するので(`test/support/parity.rb`)、CI の ubuntu では走らない。
RADV では 524 runs 全部通る(上)。

**Phase 6 の出口**: Linux の install の経路に MLX も CUDA も無い。NVIDIA の Vulkan は README に
「未実測」と書いた。4 bit(QLoRA)の wgpu は Phase 4 で通っている(`qlora_test.rb` は RADV で
通る。lavapipe では上の 128 MiB)。

### 2026-12-06 rpeft-torobi を Linux の wgpu で動かす

[rpeft-torobi](https://github.com/takahashim/rpeft-torobi)(rpeft の backend 契約 `train_lora` /
`merge_lora` / `generate` / `detect_device` / `diagnostics` を torobi と opokay で満たす gem)を bear1 で、
この checkout を path gem にして bundle し、動かした。

**そのままでは 1 件落ちる。** `rake test` 102 runs のうち `TrainerTest#test_through_rpeft_s_own_api`
が `rpeft-torobi trains on the Apple GPU: device: :cpu is not available`: `detect_device` が Apple
Silicon 以外では `"cpu"` を返し、Trainer がそれを拒む。torobi 側に足すものは無く、rpeft-torobi に
Linux を教える patch を書いた(`notes/rpeft-torobi-linux.patch`、7 files、+54 −16。この checkout の
`notes/` は git の外):

- `detect_device`: `Torobi::Native.build_info["backend"] == "wgpu"` なら `"vulkan"`、`device_name` に
  `build_info["device"]`(bear1 では `AMD Radeon 780M Graphics (RADV PHOENIX)`)。
- Trainer: `cuda` / `cpu` の拒否はそのまま、動いた device は `detect_device` のものを返す(`"mps"` の
  決め書きを外す)。diagnostics に `vulkan` の行、`recommended` も。
- テストは device を `detect_device` から取る。README に Linux x86_64 + Vulkan を足す。

適用後 102 runs、772 assertions、0 failures、rubocop も通る。rpeft 本体の `RPEFT::DEVICES` は
`%i(cuda mps cpu)` なので、`device: :auto` は backend の答えをそのまま使って通るが、明示の
`device: :vulkan` は rpeft が「unknown device」で拒む。`:vulkan` を足す 4 行の patch も書いた
(`notes/rpeft-vulkan-device.patch`、koic/rpeft 向け)。どちらも提案はまだ。

**parity(`script/parity.rb`)。** Python の PEFT(torch 2.15 CPU、transformers 5.26、peft 0.22)と
rpeft-torobi(wgpu)で同じ LoRA を学習する: Qwen2.5-0.5B、`ruby_answers.jsonl` 40 例、batch 4、
lr 2e-4、1 epoch = 10 step、PEFT が引いた初期 adapter から、dropout 無し、同じ順。結果:

- dataset は 40 例とも同じ token と label。学習率は 10 step 同じ。
- loss は 10 step 全部 |Δ| ≤ 1e-4(rpeft-torobi のログは 4 桁に丸めるので、これが分解能)。
- adapter 96 行列のうち 95 が閾値 1e-2 の内。`layers.21.self_attn.v_proj.lora_B` が「学習が動かした
  量の 1.33e-2」で 1 difference、exit 1。中央値 2.8e-4、p90 3.5e-3。

**どちらが正しいか、f64 で。** `parity.py` を float64 にして(同じ初期 adapter から)もう一度走らせ、
3 つの adapter を比べた(動かした量に対する差のノルム):

| | 中央値 | p90 | 最大 |
| --- | --- | --- | --- |
| torch f32 vs f64 | 1.6e-5 | 9.7e-5 | 4.9e-3(layers.0 q_proj lora_B) |
| torobi(wgpu)vs f64 | 2.8e-4 | 3.0e-3 | 1.33e-2(layers.21 v_proj lora_B) |

torobi は、torch f32 自身の f64 からの距離の 2.7 倍(最悪)、17 倍(中央値)。向きは合っている
(layers.21 v_proj lora_B の cos 0.99991、ノルム比 0.9997、要素ごとの比の 10/90 分位 0.9991 / 1.0005)。
閾値 1e-2 は f32 の床(torch 自身で 4.9e-3)の 2 倍の所にある。

**勾配を同じ実 batch で**(`tools/autodiff_parity.rb --tokens`、`tools/torch_reference.py --f64` を
足した。parity の最初の batch 4 行、26〜40 token、seq 96 に右 pad): loss は torobi が f64 に 9e-7、
torch f32 は 2.2e-5 ずれる(forward は torobi の方が近い)。勾配の max|Δ| / max|g| は torobi の最悪
1.0e-3(layers.16 v_proj lora_B)、torch f32 の最悪 4.4e-4(layers.23 v_proj lora_B)。層ごとに見ると
torobi は torch f32 の 2〜5 倍で、全層・全行列で一様。深い層ほど両方とも増える(v_proj の lora_B は
条件が悪い)。特定の op が間違っているのではなく、GPU 側の f32 の丸め(exp、inverseSqrt、逐次の
reduce)が CPU の blocked な実装より 2〜5 倍大きい、という形。

**GEMM の足す順。** tiled kernel は K を 1 本の鎖で足していた。f64 に対する中央値相対誤差を
Qwen の形で測ると(`precision_probe`、`cargo test --features wgpu --no-default-features
precision_probe -- --ignored --nocapture`):

| | wgpu | host 逐次 | host 二段(32) |
| --- | --- | --- | --- |
| 1024 × 896 × 896、1 本の鎖 | 4.7e-7 | 4.8e-7 | 1.2e-7 |
| 同、slab(16)ごとの部分和を足す二段 | 1.4e-7 | | |
| 1024 × 4864 × 896、1 本の鎖 → 二段 | 1.22e-6 → 3.0e-7 | 1.25e-6 | 2.4e-7 |

二段にした(`matmul_tiled`: `p` に slab を溜めて `c` に足す)。効果と費用:

- seq 512 の合成 batch の LoRA 勾配、torch f32 との最悪相対差 1.03e-3 → 3.9e-5(26 倍)。長い列では
  GEMM の鎖が長い(token 数 = K の backward)ので、ここが効く。
- 実 batch(seq 96)の adapter 差は 1.33e-2 のまま変わらず(短い列では GEMM 以外の丸めが支配)。
- GEMM bench 平均 −6 %(大きい形で −9〜12 %)。step(rows 8 × seq 128、同じ GPU 状態で A/B):
  Qwen f32 LoRA 2.21 → 2.40 s(+8.6 %)、ModernBERT 1.055 → 1.134 s(+7.5 %)。bf16 の行列コアは
  別 kernel で不変。register が 64 本増える分(2 つの 8×8 を同時に持つ)で、add の数(FMA の 1/16)
  より重い。単独の commit にしたので、速さを取るなら 1 commit 戻す。
- 今日の ModernBERT の 1 本の鎖 1.055 s は上の表の 0.80 s と GPU の状態が違う(A/B は同じ状態)。

**残り**: reduce / softmax / cross-entropy の和も同じ手で二段にできる(短い列の 2〜5 倍はそこ)。
rpeft-torobi の patch と rpeft の `:vulkan` を提案するかは別の判断。

### 2026-12-06 上限の手前で、submit 待ちの buffer を戻す

a42acb3 で pool の上限判定は「submit 待ち(解放済みだが次の submit まで再利用できない)」の buffer も
数えるようになった。正しいが、その分だけ早く拒否するようになった: 待ちの量は 1 回の submit が扱う量
(`BYTES_PER_SUBMIT`、1 GiB)まで溜まりうる。

今は、拒否の原因が待ちの buffer だけのとき(`active + 要求 ≤ 上限`)、pool は呼び手の `settle` を
1 回呼ぶ。`Gpu::take` の `settle` は `wait`(記録済みを submit して待つ)で、待ちの buffer は cache と
一緒にドライバへ返り、要求はもう一度試される。上限は超えず、要らない拒否もしない。active だけで
上限を超える要求は、settle せずに今まで通り拒否する。

Qwen2.5-0.5B f32 LoRA(rows 8 × seq 128、1 step の active の peak 5.756 GiB)を、上限を peak の
何倍かにして 5 step:

| 上限 | main(a42acb3) | 今 |
| --- | --- | --- |
| 1.30 / 1.15 / 1.08 倍 | 通る | 通る(13.4〜13.6 s、差なし) |
| 1.03 倍 | 拒否(active 4.95 GB、待ち 1.42 GB) | 通る(13.6 s) |

### 2026-12-06 exp を prelude に

rpeft-torobi の parity の後、実 batch の LoRA 勾配が f64 から PyTorch f32(CPU)の中央値で約 2 倍
離れていた(上の節)。和の順が原因かを kernel ごとに f64 と比べた(`precision_probe`、ignored):

| | wgpu | host で順に足した f32 |
| --- | --- | --- |
| softmax(8 × 151936) | 3.2e-7 | 2.1e-4 |
| cross-entropy(同) | 3.4e-8 | 1.5e-5 |
| rms_norm(1024 × 896) | 4.5e-8 | 2.6e-7 |
| 先頭軸の和(2048 × 896) | 2.5e-7 | 6.8e-7 |

reduce・softmax・cross-entropy・rms_norm はもう二段(スレッドごとの部分和と workgroup の木)で、
和は host より正確。悪かったのはドライバの exp だった(ulp、RADV):

| | median | p99 | max |
| --- | --- | --- | --- |
| exp [-30, 0]、ドライバ | 2.91 | 20.6 | 28.2 |
| exp [0, 80]、ドライバ | 7.62 | 46.9 | 61.8 |
| exp、`exp_f32` | 0.31 | 0.98 | 1.24 |
| log / sqrt / inverseSqrt、ドライバ | ≤ 0.62 | ≤ 1.67 | ≤ 1.84 |

ドライバは exp2(x · log2 e) で、その積の丸めが |x| に比例する。`exp_f32` は n = round(x / ln 2)
を ln 2 の二分割(Cody–Waite)で正確に引き、|r| ≤ ln 2 / 2 で Cephes の expf の多項式。NaN、
±inf、オーバーフロー、アンダーフローは分けて扱う(`exp_is_within_two_ulp_and_keeps_its_edges`、
lavapipe でも同じ)。softmax、logsumexp、cross-entropy(前後)、sigmoid、gelu_tanh、erfc、tanh が
これを呼ぶ。sigmoid は max 16.2 → 3.0 ulp。

効果: 実 batch(上の節の 4 行、seq 96)の loss は f64 との差 9.4e-7 → 2.5e-7。**勾配は変わらない**
(max|Δ| / max|g| の中央値 7.1e-6 → 6.7e-6、最悪 1.01e-3 のまま、PyTorch f32 の 2.2 倍のまま)。
勾配の差は exp でも和でもなかった。step の時間は変わらない(rows 8 × seq 128、同じ GPU 状態で
A/B、Qwen f32 LoRA 10 step 24.0 s、ModernBERT 11.3〜11.6 s)。

残る 2 倍が何かは、op ごとに中間値を f64 と比べないと分からない。PyTorch f32 自身も f64 から
最悪 4.4e-4 離れており、同じ f32 の幅の中での違い。

### 2026-12-06 op ごとの中間値を f64 と: 2 倍は小さい GEMM の 1 本の鎖

上の節の「残る 2 倍」を、op ごとに f64 と比べて探した。Qwen2 LoRA の graph の各所
(各層の入力、2 つの norm の出力、q / k / v、attention の出力(o_proj の入力)、o_proj、
残差の途中、gate / up、SwiGLU、down_proj、最後の norm、logits、計 314 箇所)に、
値を名前で tap し(`stat: :full`)、0 の batch field を足して `field_gradients` でその点の
勾配を取った(0 を足すので forward は変わらない)。PyTorch(f32、f64)は同じ点に hook を掛けて
値と `retain_grad` の勾配を取る。実 batch(上の節の 4 行、seq 96)、pad 位置を除く
相対 L2 誤差の層の中央値:

| | forward torobi | forward torch f32 | backward torobi | backward torch f32 |
| --- | --- | --- | --- | --- |
| logits | 3.6e-6 | 2.0e-6 | 4.0e-6 | 1.9e-5 |
| hidden(最後の norm の出力) | 2.9e-6 | 1.7e-6 | **1.4e-4** | 2.5e-5 |
| 各層の q / v / mlp など | ≈ torch の 1.1 倍 | | ≈ torch の 2.5〜2.9 倍 | |

forward は互角で、backward は最初の一歩で 5.5 倍になり、その比のまま全層へ流れていた。
logits の勾配(cross-entropy の backward)は torch より 5 倍正確で、それに埋め込み表を掛けた
hidden の勾配(`dlogits @ W`、K = 語彙 151936)で 35 倍悪くなる。同じ入力の f64 の積と比べると、
torobi の GEMM そのものが 1.38e-4、numpy の f32 BLAS は 6.8e-7。

原因は kernel の選び方: M = 384(4 行 × 96)、N = 896 はタイル 3 × 7 = 21 で、tiled kernel の
条件(24 以上)に届かず 64 × 64 の kernel に回っていた。こちらは K を 1 本の鎖で足すので、
K = 151936 の和がそのまま丸めに出る。直したのは 2 つ:

- 64 × 64 の kernel も slab(16)ごとの部分和を `acc` に足す二段にした(`matmul_tiled` と同じ)。
- tiled kernel を「M と N がどちらも 64 以上」でも選ぶ。どちらの kernel でも精度は同じになった
  ので、選び方は速さだけの問題で、測ると tiled がほぼどこでも速い(下表)。

GEMM bench(`gemm_throughput_at_training_shapes` に小さい形を足して、`TOROBI_WGPU_GEMM` で
強制、ms、NN):

| M × K × N | 64 × 64 | tiled |
| --- | --- | --- |
| 384 × 151936 × 896 | 189.7 | 94.7 |
| 384 × 896 × 896 | 1.22 | 0.68 |
| 384 × 896 × 128(タイル 3 個) | 0.33 | 0.19 |
| 128 × 896 × 896 | 0.54 | 0.28 |
| 32 × 896 × 896 | 0.31 | 0.36 |
| 384 × 896 × 8(LoRA の rank) | 0.20 | 0.29 |
| 8 × 151936 × 896 | 48.6 | 48.3 |

効果(実 batch、f64 との max|Δ| / max|g|、LoRA の lora_B 48 行列):

| | 中央値 | 最悪 |
| --- | --- | --- |
| torobi、前 | 1.40e-4 | 1.01e-3 |
| torobi、二段 + kernel の選び方 | 1.48e-5 | 1.21e-4 |
| torobi、さらに split-K(下) | 5.69e-6 | 3.85e-5 |
| PyTorch f32(CPU)、`cross_entropy` | 5.88e-5 | 4.42e-4 |
| PyTorch f32(CPU)、logsumexp を素直に書いた loss | 6.42e-6 | 2.58e-5 |

**PyTorch f32 が f64 から遠かったのは、PyTorch の cross-entropy だった。** f64 の logits を
f32 に丸めて cross-entropy だけを比べると、`torch.nn.functional.cross_entropy`(torch 2.15、
CPU)は loss で −2.3e-5、logits の勾配で相対 1.9e-5 ずれる。同じ f32 で max を引いて exp、
sum、log と書くと −1.4e-8 と 2.2e-7。`torch.exp` は 0.56 ulp、`torch.sum` は長さによらず
3e-8 で、`log_softmax` の kernel だけが語彙の長さに比例して悪くなる(V = 1000 で 2.7e-7、
151936 で 4.5e-6、600000 で 3.4e-5): 長い鎖の和に見える(source は見ていない)。それが backward
の起点で、全層に同じ比で流れる。loss をそう書き換えた PyTorch が上表の最下行で、比べるならこちら。
上の rpeft-torobi の parity で torch f32 を「f32 の床」としたのは、この分だけ甘かった。

**split-K。** 二段にしても K = 151936 は 16 の部分和を 9496 回順に足す鎖で、`dlogits @ W` は
同じ入力の f64 の積から 1.4e-5(numpy の f32 BLAS は 6.8e-7)。tiled kernel が K を部品に分け、
部品ごとの C を先頭軸の reduce で足すようにした(`split_k`: K が 4096 を超えると、部品の長さが
4096 以下になる数に分ける。`TOROBI_WGPU_SPLIT_K` で長さを変えられ、0 で切る。kernel は
`wg.z = 部品 · batch + bi` で自分の K の範囲を知る)。`dlogits @ W` は 3.9e-7 になり、BLAS より近い。

部品の長さ(ms は GEMM bench、step は 10 step、同じ GPU 状態で A/B):

| 長さ | 384 × 151936 × 896 | 1024 × 151936 × 896 | 896 × 16384 × 4864 | Qwen 8 × 128 | Qwen 4 × 96 | ModernBERT |
| --- | --- | --- | --- | --- | --- | --- |
| 分けない | 90.2 | 245 | 112 | 23.88 s | 10.01 s | 11.53 s |
| 2048 | 80.4 | 221 | 117 | 23.36 s | 9.31 s | 11.68 s |
| 4096 | 78.8 | 215 | 115 | 23.37 s | 9.28 s | 11.56 s |
| 8192 | 81.1 | 220 | 115 | 23.62 s | 9.76 s | 11.55 s |

4096 にした(2048 は ModernBERT の K = 2304 を分けて遅くなる)。テストは部品の境、16 の倍数で
ない K、4 つの layout、畳まない batch を f64 と比べる(`a_long_k_is_split_and_every_part_lands`、
lavapipe でも)。

まとめ: 実 batch の LoRA 勾配は、PyTorch f32(素直な loss)と同等(中央値 0.85 倍、最悪 1.5 倍)
になった。10 step は、最初の状態から Qwen 4 × 96 が 13.21 → 9.28 s、8 × 128 が 24.03 → 23.37 s、
ModernBERT は変わらない。

調べ方の道具は、後で tools/ に入れた(2026-12-07): `tools/op_parity.rb` が Llama 系の LoRA の
1 step で各 op の値と勾配を書き出し、`tools/op_parity_torch.py` が同じ点を PyTorch の f64 と f32
で測って表にする(使い方は両ファイルの冒頭)。tag は Hugging Face のモジュールのパス
(`model.layers.3.mlp.down_proj`、入力は `:in`)で、description を書き写さず、そのサブクラスが
`linear`・`rms_norm`・`layer`・`head` の戻り値に付ける。そのため attention の後の residual(上の
表の `mid`)は測らない: 二か所から読まれる値で、片方の中で付けた tag には片方の勾配しか来ない。

seq 512 の合成 batch で GEMM の二段が効いたのも、短い batch で効かなかったのも同じ理由で、
長い batch は M が大きく tiled kernel に乗り、短い batch は 64 × 64 の kernel に落ちていた。

### 2026-12-07 cross-entropy の p − 1 と、行の和

上の節の最後で残った差(最悪の LoRA 勾配が PyTorch の 1.5 倍)は、op ごとに見ると出口側に寄って
いた: logits と hidden の勾配が PyTorch の 1.2 倍で、L20〜23 の attention の逆伝播で v の勾配が
1.5〜1.85 倍に広がる。入口を切り分けると、torobi 自身の f32 logits を入れた cross-entropy の逆伝播
が、同じ logits の f64 から 1.16e-6(PyTorch の logsumexp 版は 1.54e-7)だった。ずれは二つ。

- **確信した行の p − 1。** 正解の確率が 0.9998 のような位置で、正解の勾配 p − 1 は残りの項の和
  そのもの。kernel は exp の和を、最大値の項(ちょうど 1)と小さな項を同じスレッドの和に混ぜて
  いたので、小さな項は 1 の ulp に丸められた。位置ごとの誤差は 4.6e-4 まであった。
- **行の和の偏り。** 大きな項(0.5 など)を持つスレッドに 600 ほどの小さな項を足すと、半 ulp に
  満たない項が毎回切り捨てられ、和が系統的に小さくなる。行の確率すべてに、倍率で 1e-6 前後のずれ
  が乗っていた(形のずれは 1.9e-8 で、exp は正しい)。

直し方(wgsl.rs の `EXP_SUM`、softmax・logsumexp・cross-entropy とその逆伝播が共有する):

- 最大値と等しい項は数えるだけにして(`c`)、残りを別に足す(`s`)。`z = c + s` の丸めは 1 回。
  正解が最大値のとき、勾配は `((e − c) − s) / z` で、`e − c` は厳密になる。loss は
  `log1p((c − 1) + s)` で取る(WGSL の log は 1 の近くで 2^-21 の絶対誤差しか約束しないので、
  |x| < 1/16 では atanh の級数を使う `log1p_f32` を prelude に足した)。
- スレッドごとの和は Kahan の補正付き加算にする。ただし Mesa(RADV)のコンパイラは
  `(u − s) − y` を 0 と見て補正を消していた(Kahan を入れても結果がビット単位で同じだった)。そこで
  `u` を `r >> 31`(buffer に入る行では 0、コンパイラには分からない)との xor に通す。

結果(Qwen2.5-0.5B の LoRA、実 batch 4 行 × seq 96、f64 との差):

| | cross-entropy 逆伝播単体 | LoRA 勾配の中央値 | LoRA 勾配の最悪 |
| --- | --- | --- | --- |
| 直す前 | 1.16e-6 | 5.69e-6 | 3.85e-5 |
| 最大値の項を別に | 4.51e-7 | 4.43e-6 | 2.39e-5 |
| + Kahan(消されていた) | 4.51e-7 | 4.43e-6 | 2.39e-5 |
| + Kahan(xor で守る) | 4.78e-8 | 4.11e-6 | 1.60e-5 |
| PyTorch f32(logsumexp 版) | 1.54e-7 | 6.42e-6 | 2.58e-5 |

1 batch の最悪値はぶれやすいので、同じデータの別の 5 batch でも比べた(6 batch、LoRA 勾配 288 個):

| | 中央値 | 90% 点 | 最悪 |
| --- | --- | --- | --- |
| torobi | 3.83e-6 | 8.89e-6 | 1.91e-5 |
| PyTorch f32(logsumexp 版) | 6.48e-6 | 1.15e-5 | 3.15e-5 |

torobi の方が f64 から遠いのは 288 個中 57 個で、比の中央値は 0.62。どの batch でも中央値・最悪
とも torobi の方が近い。sdpa の逆伝播は、入口が直ると PyTorch 以下になったので触っていない。

テスト `softmax_and_cross_entropy_keep_what_a_confident_row_is_made_of` は、確信した行、大きな
項の後ろに小さな項が並ぶ行、平らな行を f64 と比べる。直す前の kernel では loss で落ち、Kahan の
xor を外すと row 1 の勾配(2.9e-6)で落ちる。ignored の `reductions_error_against_f64` では
softmax が 8.8e-8 から 5.6e-8 になった。

速さは変わらない(10 step: Qwen 8 × 128 が 23.4 s、4 × 96 が 9.29 s、ModernBERT が 11.57 s。直す前は
23.37 / 9.28 / 11.56 s)。

### 2026-12-07 同じ形の残り: norm の倍率、和、割り算、行列コアの split-K

cross-entropy の後、softmax と同じ形(1 本の長い和、大きさの違う項の混在、コンパイラに消される
補正)を残りの kernel で探し、実 batch で測った。

**norm の倍率。** op ごとの比較で PyTorch に負けていたのは順伝播の residual(L3 以降、6 batch とも
2.56e-7 対 1.1e-7)だけだった。さかのぼると Qwen の先頭トークン(1 つのチャネルが 700〜1600 の
「巨大な活性」)の RMSNorm で、その行の倍率が約 1.5 ulp ずれ、L3 の MLP が作る 885 という値に乗って
residual に残っていた。SwiGLU と down_proj の GEMM は、自分の入力に対して PyTorch や numpy と同じか
それより正確だった。倍率のずれは、ドライバの割り算(`a * (1 / b)`、最大 1.8 ulp)、`inverseSqrt`
(WGSL は 2 ulp まで)、巨大な項を含む二乗和の木の丸めを、順に一つずつ丸めた合計。

直し方(wgsl.rs の prelude と `BLOCK_SUM2`):

- `two_sum`(Knuth、補正を `oz` = `r >> 31` との xor でコンパイラから守る)で、和を (hi, lo) の組
  のまま足す: `acc_add`、二乗の丸めも持ち越す `acc_add_sq`、木の各段も TwoSum の `block_sum2`。
- `norm_scale`: 平均と eps も (hi, lo) のまま Newton の 1 段に入れ、`1 / sqrt(q / n + eps)` を
  1 回の丸めで出す。LayerNorm は `x − 平均` の丸めも分散に持ち越す(`acc_add_sq_lo`)。
- `div_f32`(fma による余りで 1 段補正)と `rsqrt_f32`(Newton 1 段)。`Prim::Div`(f32)、
  `DivScalar`、`RdivScalar`、`Rsqrt` もこれを使う。割り算は最大 1.81 → 0.50 ulp、rsqrt は 0.84 →
  0.50 ulp。

巨大なチャネルを持つ行で倍率を f64 と比べると(テスト
`a_norm_s_scale_is_right_on_a_row_with_a_massive_channel`、倍率の ulp で): rms_norm は 2.50 → 0.50、
layer_norm は 0.60。

**和。** f32 の Sum と Mean(`reduce`、`reduce_long`、`reduce_columns`)も (hi, lo) で足す。勾配の
ノルム(大きさの違う二乗を 1 スレッドが 700 項ほど足す)と、列の多い先頭軸の和(1 スレッドが全行を
足す鎖)が対象。鎖を短く切るより、丸めを持ち越す方が鎖の長さに左右されない。ignored の
`reductions_error_against_f64` では、先頭軸の和 2.52e-7 → 3.56e-8、rms_norm 4.52e-8 → 3.36e-8、
softmax 5.64e-8 → 4.43e-8。和が無限大になったら誤差の項は 0 にする(`inf − inf` の NaN で、
`sum(exp(x))` が inf でなく NaN になったのを Ruby のテストが捕まえた)。

**行列コアの split-K。** `matmul_coop` は K 全体を 1 本の鎖で積んでいた。tiled と同じく
`wg.z = 部品 · batch + bi` で K の範囲を受け取り(部品の長さは 32 の倍数)、部品の C を先頭軸の和で
足す。f32 の operand を coop に回して(`TOROBI_WGPU_GEMM=coop`)128 × 151936 × 128 を f64 と比べると
5.55e-4 → 2.95e-4(残りは f16 に丸めて載せる分)。tiled は 1.76e-6 → 2.95e-7。coop のテストに
K = 9000(短い最後の部品)と 12288(整列)を足した。ついでに、coop の B の倍率に meta 末尾の chunk
まで渡していたのを直した(余分な 1 本を計算していただけで、結果は変わらない)。

**lavapipe。** llvmpipe の `fma` は 1 回の丸めでない(掛け算と足し算)。補正は効くが半 ulp には
届かない(割り算は最大 0.74 ulp、norm の倍率は 1.44 ulp)ので、二つのテストはソフトウェアの
adapter では 1 ulp 台を許す。

結果(実 batch 6 つ、LoRA 勾配 288 個、f64 との差):

| | 中央値 | 90% 点 | torobi の方が遠い |
| --- | --- | --- | --- |
| 前節の後 | 3.83e-6 | 8.89e-6 | 57 / 288 |
| この節の後 | 3.43e-6 | 6.17e-6 | 21 / 288 |
| PyTorch f32(logsumexp 版) | 6.48e-6 | 1.15e-5 | |

op ごとの比較では、順伝播・逆伝播とも全段で PyTorch より f64 に近くなった(最初の batch の中央値で
0.56〜0.70 倍。residual の順伝播は 2.02 → 0.67 倍)。速さは変わらない(10 step: 23.5 / 9.33 /
11.6 s。前は 23.4 / 9.29 / 11.57 s)。

### 2026-12-09 f32 の GEMM: LDS を vec4 で、bank を外して

step の 78 % が f32 の tiled GEMM で、学習の形で 1.2〜1.3 TFLOPS(780M の f32 の上限の 15 % ほど)。
thread は C の連続した 8 列を持っていたので、B の slab を読む隣の thread が 8 語ずつ離れ、LDS の読みが
毎回 8-way の bank conflict になっていた。読みもすべて scalar(1 k に 16 回)。

- thread の 8 行・8 列を、64 離れた 4 つずつの 2 組にした。slab を `array<vec4<f32>>` に置き、1 k の
  読みは vec4 が 4 回で、wave の thread は連続した vec4 を読む。
- 次の slab の global の読みを register に先に出し、今の slab の積と重ねた。
- slab の 1 行を 33 vec4 にした(転置しながら置く layout で、書き込みが bank に散る)。

各要素の k の足す順(16 ごとの部分和を足す二段)は変えていないので、結果はビット単位で同じ:
Qwen 8 × 128、Qwen 4 × 96(実 batch)、ModernBERT の 10 step の勾配と損失の列が前と一致する。

GEMM bench(`gemm_throughput_at_training_shapes`、`TOROBI_WGPU_GEMM=nocoop`):

| 形(M × K × N) | 前 | 後 |
| --- | --- | --- |
| 2048 × 896 × 4864 | 1.26〜1.31 TFLOPS | 2.07〜2.31 |
| 2048 × 4864 × 896 | 1.13〜1.27 | 1.71〜2.21 |
| 1024 × 896 × 151936(lm_head) | 1.19〜1.27 | 1.92〜2.31 |
| 512 × 896 × 896 | 0.37〜0.40 | 0.59〜0.70 |

10 step(rows 8 × seq 128、AdamW、同じ GPU 状態で前後): Qwen 0.5B f32 LoRA 23.87 → 16.06〜16.42 s、
Qwen 4 × 96(実 batch)9.58 → 6.43〜6.65 s、ModernBERT 9.11 → 6.7〜7.2 s。bf16 の行列コアの kernel は別で、
変わらない。

試して戻したもの: slab を 32 k に(barrier が半分)は 15 % 遅くなった。register(先読み 4 本)と
LDS(32 KB)が増えて、同時に載る wave が減ったと見ている。

GEMM の後の内訳(gpu trace、Qwen f32 LoRA): matmul 約 65 %、elementwise 15 %。elementwise は 1 回ごとに
帯域(80 GB/s 前後)で律速していて、減らすには Prim 列の融合が要る。ModernBERT では elementwise が
4 割を超え、こちらの方が大きい。

### 2026-12-09 LoRA の細い GEMM を、K を分けて

rank 8 の積(`[1024, 896] @ [896, 8]` と、A・B の勾配の `[896, 1024] @ [1024, 8]`、`[8, 1024] @ [1024, 896]`)は
64 × 64 の kernel に回り、tile が 14〜16 個しか立たず、1 つの tile が K を 1 本で足していた。合わせて
step の 4.5 %、0.03 TFLOPS。tiled kernel の split-K を 64 × 64 の kernel にも入れ、tile が少ない時は
1 部品 64 k 以上で約 192 workgroup になるまで K を分ける(`fill_parts`)。部品の C は同じ列の reduce で足す。

gpu trace(Qwen f32 LoRA、3 step): 細い積 343 → 162 ms、増えた reduce は 5 ms。10 step: Qwen 8 × 128
16.6 → 16.2 s、4 × 96 6.63 → 6.39 s、ModernBERT は変わらない(6.78 / 6.77 s)。目標を 512 や 1024 workgroup
にしても変わらない(K = 896 では 64 k の下限で 14 部品が上限)。残りの 1 回 0.24 ms は 15 GB/s で、専用の
kernel なら 4 分の 1 ほどになるが、step の 1.6 % なので止めた。

足す順が変わるので結果はビット一致ではない。op_parity の 3 batch で LoRA の lora_B 勾配の f64 からの距離は
中央値 3.20e-6(PyTorch f32 は 6.63e-6、中央値の比 0.52)。b1 の最悪 3.26e-5(layers.7 q_proj)は変更前も
同じ値。

### 2026-12-09 行列コアの GEMM: slab を operand の並びのまま置く

bf16 の LoRA step では行列コアの GEMM が 2.3 TFLOPS 前後(f16 の上限 16 TFLOPS 級の 14 %)で、f32 が速く
なった後は bf16 の 1.42 s と f32 の 1.62 s がほぼ並んでいた。`line_scales` は 1.5 % で、時間は kernel の中。

- slab の 1 行を 32 → 40 f16、128 → 136 f16 にずらした。16 × 16 の断片の 16 行が同じ bank に寄らない。
- slab を workgroup memory に、operand がメモリにある並びのまま置く(A が転置なら `[k][m]`、B が転置なら
  `[n][k]`)。置く時の f16 の書き込みが連続になり、断片は row-major / column-major を layout ごとに選んで
  読む。B を常に `[n][k]` にする(断片の読みを連続にする)版も試したが、NN と TN が遅くなった: 効いていた
  のは断片の読みより、行をまたいで 2 バイトずつ書く方だった。

GEMM bench(`TOROBI_WGPU_GEMM=coop`、f32 の operand を行列コアに。前 → 後):

| 形(M × K × N) | NN | TN | NT |
| --- | --- | --- | --- |
| 2048 × 896 × 4864 | 2.36 → 2.54 TFLOPS | 1.91 → 3.16 | 2.39 → 2.88 |
| 1024 × 896 × 151936 | 2.24 → 2.57 | 1.93 → 3.26 | 2.37 → 2.97 |
| 512 × 896 × 896 | 0.64 → 0.90 | 0.49 → 1.07 | 0.60 → 0.95 |

積の算術は変わらないので結果はビット一致(bf16 の Qwen 8 × 128、10 step の勾配と損失)。10 step: 14.21 → 11.6 s。

### 2026-12-09 f32 の GEMM の register: 二段の和の値段

f32 の tiled kernel は VGPR 168 本(spill なし)。二段の和の部分和 `p` が 64 本。測るために一時的に 1 本の鎖に
戻すと 104 本になり、GEMM bench は 5〜15 % 速い(TN 2048 × 896 × 4864: 2.31 → 2.60 TFLOPS)。step では
5 % 前後に当たる。二段のまま register を減らすには thread の受け持ちを 8 × 4 にする書き直しが要るが、1 k の
LDS の読みが FMA あたり 1.5 倍になり、差し引きは読めない。上限(FMA を 1 つずつ出して 4 TFLOPS)までの残りは
dual issue など WGSL から触りにくいところにあると見て、ここで止めた。

### 2026-12-09 SwiGLU を engine の中で 1 pass に

GEMM の後の f32 LoRA step では elementwise が 2 割で、その 6 割が MLP の中間層(8 × 128 × 4864)の
SwiGLU だった: 順に sigmoid・積・積の 3 pass、逆に積と sigmoid の規則で 8 pass ほど、どれも 20 MB を
読み書きする。`Models::Llama#mlp` は「SiLU は 2 つの op で、何も融合しない」と書いていて、記述は
そのままにした。

- engine の `Op::SiluMul`(語彙には無い内部の op)。plan が開く時、backend が `FUSES_SILU_MUL` なら
  `mul(mul(x, sigmoid(x)), y)` を(積の向きはどちらでも)これにする(`Program::fuse_silu_mul`)。
  中の 2 node が他から読まれず、名前が無く(tap が読めるものは残す)、全部 f32 の時だけ。bf16 は
  prim が 1 段ごとに bf16 に丸めるので対象外。
- prim は 3 つ: 順(`SiluMul`)、x による勾配(`SiluMulGradX`)、y による勾配(`SiluMulGradY`)。
  各段を、3 つの prim と autodiff の規則(Mul の、Sigmoid の `g (s (−(s − 1)))`)が丸める通りに
  f32 で丸める。中間値は `kept_f32`(見えない 0 との xor)を通す: 無いと積と和が fma に縮約され、
  テストが 1 ulp の差で落ちる(確かめた)。sigmoid は `Prim::Sigmoid` と同じ関数(`sigmoid_f32`)。
- MLX は対象外。MLX も遅延評価だけでは融合しない(融合は `compile` を通した時で、engine は使っていない:
  `mlxc/nn.rs`)ので同じ伸びしろはあるが、融合した kernel を `compile` か Metal の custom kernel で書く必要が
  あり、Metal で速さと一致を測れる機械で行う。`TOROBI_FUSE=0` で切れる。

テスト: 融合した 3 つの prim が、分解した prim の列と全要素でビット一致(±88、±104、±inf、±0 を含む、
RADV と lavapipe)。書き換えは名前付き・2 か所から読まれる・bf16 を残す。

結果(Qwen f32 LoRA、`TOROBI_FUSE=0` と既定を同じ GPU 状態で交互に 2 回ずつ):

| | 融合なし | 融合 |
| --- | --- | --- |
| 10 step、8 × 128 | 16.13 / 16.2 s | 14.76 / 14.76 s |
| 10 step、4 × 96(実 batch) | 6.38 / 6.39 s | 5.86 / 5.86 s |
| step のピーク | 5.89 GiB | 5.00 GiB |

勾配と 10 step の損失の列はビット一致。ピークが下がるのは、x と y だけを残し、sigmoid と内側の積を
持たなくなるから。

### 2026-12-09 GeGLU も同じく

ModernBERT の MLP は GeGLU(`gelu(gate) * up`、gate と up は 1 つの linear を split した strided view)で、
その中間層(8 × 128 × 2048)の elementwise が step の 16.6 %。GELU の規則は erf と exp を通る長い列
(`x / √2`、`erf + 1`、`× 0.5`、`x²`、`× −0.5`、`exp`、`× 1/√(2π)`、`x ×`、`+`、`g ×`)で、prim が多い。

書き換えを `Program::fuse_gated` に一般化し、`mul(gelu(x), y)` を `Op::GeluMul` にした(backend の定数は
`FUSES_GATED`)。kernel は Gelu の prim と規則を段ごとに同じく丸める(`DivScalar` の `div_f32`、規則の 2 つの
定数は autodiff.rs が f32 で作る値をビットで渡す)。テストは SwiGLU と同じ形で、±13、±30、±inf、±0 を含めて
RADV と lavapipe でビット一致。

ModernBERT 10 step(rows 8 × seq 128、交互に 2 回): 融合なし 6.77 / 6.94 s、融合 6.22 / 6.38 s(−8 %)。
勾配と損失の列はビット一致。ピーク(3.45 GiB)は変わらない。Qwen は前の節の通り(14.74 s、ビット一致)。

### 2026-12-10 重みの勾配が転置 view だった

ModernBERT の gpu trace(`TOROBI_WGPU_TRACE=gpu`、`bench/step.rb modernbert`)で elementwise が step の
約 40 %。kernel の式を出して(AdamW の moment、`a * a`、…)dispatch ごとの帯域を見ると、同じ大きさの
更新でも **勾配が非連続な kernel は 15〜18 GB/s、連続なものは約 70 GB/s** だった(meta の flags で
入力 1 が連続でない)。原因は `linear` が `x @ transpose(W)`(W は `[out, in]`)と書くこと: W の勾配は
`transpose(xᵀ @ g)` で、`[out, in]` の転置 view になる。それを norm の `a * a` と AdamW の 2 つの moment が
strided に読んでいた。

autodiff の matmul の規則が、入力 1 が `[1, 0]` の transpose ノードなら `gᵀ @ x`(`[out, in]`)を GEMM に
頼み、その転置 view を返す(次の transpose の規則が転置し戻すので、W の勾配は連続な配列になる)。
`Backend::CONTIGUOUS_WEIGHT_GRAD` が true の backend だけ(wgpu)。MLX は strided を同じ速さで読むので
元のまま。`TOROBI_CONTIG_GRAD=0` で外せる。

- 数値は旧方式とビット一致(`a_weights_gradient_in_its_own_layout_is_the_same_numbers_contiguous`:
  学習の shape と細い shape で、転置して比べる)。
- gpu trace の合計(ModernBERT、2 step): 1673 → 1208 ms。AdamW の moment 各 120 → 40 ms、`a * a`
  90 → 30 ms。
- step(rows 8 × seq 128、GPU が空いている状態、交互に 5 回): 0.602 s → 0.541 s(−10 %)、ばらつき
  0.002 s 以内、loss は一致。Qwen の LoRA は変わらない(大きい重みは凍結)。

### 残っていること(2026-12-09、GEMM の後)

- **速さ。** 学習 1 step は 780M で約 1.5 s(f32)、1.2 s(bf16)。Mac の MLX は 1.4 s。f32 の GEMM は
  1.9〜2.3 TFLOPS(FMA を 1 つずつ出す上限 4 TFLOPS の半分ほど)で、残りは register(168 本、二段の和で
  64 本)。行列コアは 2.5〜3.3 TFLOPS で f16 の上限の 2 割。elementwise は帯域で律速していて、減らすには
  Prim 列の融合が要る(Phase 5 の「やらなかったもの」)。
- **NVIDIA の Vulkan** は一度も測っていない。
- rpeft-torobi の Linux 向け patch と、rpeft に `:vulkan` を足す提案(`notes/`)は出していない。
