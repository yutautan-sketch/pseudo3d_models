# S5-19-0 R-3 計測計画：動画単位full-gradientのGPU memory・時間・checkpoint

| メタ情報 | 内容 |
| --- | --- |
| 作成日 | 2026-10-17（JST） |
| 最終更新日 | 2026-10-17（JST） |
| 版 | 7（L-1計画版6の監査（報告書§30）のJ1〜J3を反映。版6：L-1の採用。変更は§15） |
| 状態 | **計画（版7）。R-3は計測として完了（2回目 run `20261017T105121Z`、報告書§33）**。結果に基づき、I-7はM-1（C0は全経路、C1・C2は区間Aのcheckpointを全条件・全動画に適用）で確定した（報告書§34、Policy §7.1）。1回目のrunはneeds_reviewのまま |
| 作成 | S5-19-0専用静的監査チャット（Claude Code） |
| 根拠 | Policy（2026-10-17）§1（R-3の許可範囲、K-1〜K-5の採用）、§3.1〜3.5、§5.1〜5.4、§7.1（I-1〜I-9）。静的監査報告（版14）§2・§4・§12・§14・§14B・§16・§19。調査管理書v1.50 |
| 対象のコード版・環境 | Stage5 `6cb39dc`、PointNeXt `b7ec10f`、OpenPoints `c237b59`。torch 2.7.1+cu128、RTX 5090（torchが返した総メモリ33,665,581,056 B）。R-2の記録（`stage5_s5_19_0_r2_runtime_record_result.json`、SHA-256 `59720c03…`）による |

**表記**：【既存実測】R-1・R-2・S5-18の実測値（出典付き）。【理論導出】構造からの見積り。【提案】本計画で定める手順・値（確認を受けて確定）。【判断依頼】ユーザーに決めてもらう事項。

---

## 0. 要約

- **目的**：最大規模の動画を、初回の基準（I-7：逐次・checkpointなし）でfull-gradientのまま処理できるか、checkpointでmemoryがどれだけ減り時間がどれだけ増えるかを、合成点群で測る。結果はI-7を判断する材料にする。本計画は採否を決めない。
- **位置付け**：C2・位置1・位置2は、**初回のスクリーニングの代表**である。全9条件の成立や上限を保証するものではない（§6.3）。
- **入力**：合成点群だけ。再現するのは規模と主要tensorのshapeで、実データのmemory・時間を保証しない（§5.3）。
- **条件**：C0（なし／全経路）、位置1・位置2（なし／区間A／区間A＋B）の8通り×3規模＝24条件。最大規模Lは、Policyの更新単位どおりK=2の2動画で測る（§6）。
- **順序**：較正K0と勾配検査Gを先に行い、異常・inconclusiveなら大規模計測は保留する（§7.1）。
- **容量の判定**：予備を含む**観測最大のpeak reserved**と、測定境界でのdeviceのfree・totalを使う（§8）。
- **出力**：runごとに新しいディレクトリへJSONLで保存し、既存の結果を上書きしない（§9）。

---

## 1. 目的と、決めないこと

### 1.1 この計測で答える問い

| # | 問い | 判断への使い方 |
| --- | --- | --- |
| Q1 | 最大規模の動画（Σ約247万点、K=2）を、checkpointなしでOOMなく処理できるか。余裕はどれだけか | I-7の基準（checkpointなし）を維持するか |
| Q2 | 区間A、区間A＋Bで、peakがどれだけ下がり、時間がどれだけ増えるか | checkpointを使う場合の区間の選択と、時間予算 |
| Q3 | checkpointを使っても、logitsと勾配がcheckpointなしと一致するか。検査は、意図した誤り（decoderリストの書換え）を検出できるか | checkpointを使ってよいかの前提 |
| Q4 | 1動画あたりの時間は、規模と位置でどう変わるか | 時間予算（S6-5）の材料（§12の限定つき） |

### 1.2 決めないこと

- checkpointの採否・区間（I-7）、学習の開始、実装の採否、Config・API名。
- 全9条件（C1、位置3・4を含む）の成立。最終実装の段階で別に確認する（§6.3）。
- 実データでの時間、27 run全体の所要時間（§12）。

---

## 2. 許可範囲（Policy §1）と守ること

| 区分 | 内容 |
| --- | --- |
| 許可されていること | GPUの使用。学習経路から分けた計測専用harnessの実装。合成点群での計測。数値だけの共有 |
| 実行前の手順 | ①本計画の確認（K-1〜K-5のユーザー採用を含む）→ ②harnessの実装と構文検査 → ③harnessの監査 → ④実行 |
| 行わないこと | 実データ（H5）・checkpoint・リストの読取り。`stage5/`パッケージ・学習・推論・評価のコードの変更。学習・推論。R-4。結果を見てからの条件・許容差・判定基準の変更。拡張のrebuild・環境の更新 |
| OOM | 観測結果として記録する。batch・K・window長・precision・勾配の扱いを、計測の中で自動的に変えない（Policy §3.5） |

---

## 3. 前提となる値

| 値 | 内容 | 出典 |
| --- | --- | --- |
| GPU総メモリ | 33,665,581,056 B（31.35 GiB）。torchが返した値。文書にある旧値（32607 MiB）とは取得条件を照合しておらず、差の理由は断定しない。今回はR-2の値を基準とする | 【既存実測】R-2 |
| runtime | torch 2.7.1+cu128（CUDA 12.8）、cuDNN 90701。読み込まれる拡張binaryは、repository内のbuild成果物とbyte一致する（同じbinaryであることまでで、現在のソースからbuildされた来歴は未確認） | 【既存実測】R-2 |
| 規模 | train_core：Σ_w N_wの中央値487,895.5・p90 1,312,024.1・最大2,465,875（M_v=15、最大window 181,628点）。M_vの中央値3・p90 8.7。N_wの最大189,970 | 【既存実測】R-1（`stage5_s5_19_0_r1_video_scale_result.json`） |
| 1 windowの実測 | 最大window（189,970点）でpeak allocated 2,410,486,784 B。約14.5 s/update（8 window） | 【既存実測】S5-18 §14.18 |
| 理論値 | checkpointなしの保存activationは約11.8〜12.1 KB/点。最大の動画で約27.1〜27.8 GiB（動画内でgraphを保持する学習時の概算）。S5-18のpeakからの線形外挿（固定費・workspaceを含む）は約29.1 GiB | 【理論導出】報告書§4.2・§12.3 |
| custom op | grouping・interpolationのbackwardはfloatの`atomicAdd`を使う（`group_points_gpu.cu:30`、`interpolate_gpu.cu:146-148`）。勾配はbitwiseに再現しないと見込む。forwardが決定的かは、このruntimeでの観測（§7.3のG-noise・G-parity）で確かめる | 【コード確認】 |
| checkpointの引数 | `use_reentrant`（既定値`None`）、`determinism_check`（既定値`'default'`）、`debug`がsignatureにある。存在の確認だけで、動作は確かめていない | 【既存実測】R-2 |

---

## 4. harnessの範囲【提案】

### 4.1 ファイル（K-4）

| ファイル | 役割 |
| --- | --- |
| `Stage5/checks/dummy/s5_19_r3_harness_modules.py` | 計測専用の部品：PointNeXt-S adapter（I-1）、tokenizer、C2 token block、fusion（Policy §5.1・§5.4）、checkpointのwrapper（I-7）、勾配の比較器 |
| `Stage5/checks/dummy/check_dummy_s5_19_r3_video_memory.py` | 1条件（または1つの勾配検査）を実行し、1行のJSONを出す |
| `Stage5/checks/dummy/check_dummy_s5_19_r3_video_memory.sh` | 条件ごとに別のPythonプロセスで順に実行し、結果をrun専用のディレクトリへ保存する。`train_stage5.sh`と同じ環境変数を設定する（R-2と同じ） |

- 合成データ専用・学習経路から隔離という、`checks/dummy/`の既存の慣習に合わせる。
- **GPUを長時間占有する手動実行の計測**であり、通常のdummy testの一括実行には登録しない。`.sh`は、明示的なflag（例：`CONFIRM_R3=1`）がないと起動しない。
- harnessは`stage5/`パッケージから`build_stage5_model`等を読むだけで、パッケージ側は変更しない。逆に、学習・推論・評価の経路はharnessのコードを一切importしない。
- harnessの部品は計測のための試作である。最終的な実装は別に作り、B1〜B4の検証を別途受ける。

### 4.2 harnessの中身

| 部品 | 仕様 | 根拠 |
| --- | --- | --- |
| backbone | `build_stage5_model("pointnext_s", ...)`を、`train_stage5.sh`・S5-18と同じ設定（width 32、expansion 4、radius 0.1、nsample 32、sa_layers 2、sa_use_res、GN8、dropout 0、2クラス、特徴2ch）で構築する。重みは乱数初期化で、checkpointは読まない。主要tensorのshapeは重みの値に依存しない | Policy §2・§3.5 |
| 構成時の検査 | I-9（dropout 0、GN8、decoder各段が単一FP、float32）。`torch.backends.cudnn.benchmark`は既定（False）のまま変えず、値を記録する | Policy §7.1 |
| adapter | 段階呼出し（`encoder.forward_seg_feat`→`decoder.decoder[k][0]`→`head`）。特徴リストは必ずコピーする | I-1 |
| 小windowの検査 | `N_w<768`を、custom opの前に停止する（本計画の入力では起きない） | I-4 |
| tokenizer・token block・fusion | Policy §5.1・§5.4の初回構造（mean+max→Linear→LN、幅32、C2のMHA 4 head＋LN＋FFN、post-norm、fusionはConv1d(k=1)、hidden 32、残差はout-of-place）。初期化はPolicy §3.6の分布。主計測ではfusionの最終層を0初期化する | Policy §5、I-8 |
| loss・更新 | 重み付きCE（class weight `[0.06023312732577324, 1.9397668838500977]`）。各動画で`S_v`を作って1回だけbackwardし、group終了時に`Z_G`で割り、global norm 10でclipして、AdamW（lr 1e-3、wd 1e-4）で1 step | Policy §3.1〜3.5、I-6 |
| checkpoint | `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`を必ず明示する。区間の内側でも外側でも、特徴リストはコピーして渡す | I-7、R-2 |
| git・来歴 | 起動時に、3つのrepositoryのHEADと、監査時のcommitからの実行コードの差分を記録する。gitの`returncode`が0・1以外（signalによる終了を含む）の場合と、HEADを取得できない場合は`unknown`とし、runを`needs_review`にする（報告書§14.4のD2を、R-3では最初から反映する） | 報告書§14.4 |

---

## 5. 合成入力【提案】

### 5.1 規模ケース

| ケース | 構成 | 1動画のwindow点数 | Σ_w N_w（1動画） | 根拠と限界 |
| --- | --- | --- | ---: | --- |
| L（最大） | K=2の2動画（L-a、L-b。同じ構成で入力のseedだけ違う） | 181,628×1、163,161×7、163,160×7（15 window） | 2,465,875 | R-1の最大の動画（M_v=15、max_N_w=181,628）。残り14 windowの配分は均等に割った構成値で、実データの配分ではない |
| P90 | 1動画 | 145,781×4、145,780×5（9 window） | 1,312,024 | Σ_w N_wのp90。M=9はM_vのp90からの構成値。実データでこの2つが同じ動画に揃うとは限らない |
| MED | 1動画 | 162,632×3（3 window） | 487,896 | Σ_w N_wの中央値（487,895.5を整数化）。M=3はM_vの中央値。同上の限界 |
| K0 | 1 window | 189,970 | 189,970 | S5-18の最大学習window。sanity check用（§6.2） |
| G | 1動画 | 20,000×3 | 60,000 | 勾配検査用。`N_w≥768`を満たす |

### 5.2 乱数とseed（E3）

| 用途 | seed | 内容 |
| --- | --- | --- |
| backbone | `S_backbone = 20261017` | 各プロセスで、`torch.manual_seed(S_backbone)`の直後にbackboneを最初に構築する。backboneの`state_dict`のSHA-256を記録し、run内の全条件で一致しなければ停止する |
| 新規module | `S_ctx = 20261018` | tokenizer・token block・fusionは、専用の`torch.Generator`で初期化する。backboneの乱数消費とは独立させる。新規moduleの`state_dict`のSHA-256も記録する |
| 入力 | `S_input = 20261100 + 番号` | 番号：K0=0、G=1、MED=2、P90=3、L-a=4、L-b=5。numpyの`default_rng`を使う |
| G-sensの雑音 | `S_sens = 20261020` | G-sens (b)のgauss雑音だけに使う（§7.3） |
| Gの非0 fixture | `S_Gfix = 20261019` | 勾配検査の一部（§7.3）だけで、fusionの最終層の重み・biasを`N(0, 0.02²)`で上書きする。主計測では使わない |

- 勾配検査の比較では、同じmodelのインスタンスに、同じ入力と同じ初期stateで、checkpointの有無だけを変えて2回処理する。比べる2つのmodelを同時にGPUへ置かない。各回の前に、初期state（CPUに退避したもの）を読み戻し、そのhashが一致することを確かめる。

### 5.3 点群の作り方と、合成点群の限界

- 座標：window wの点は、`x, y ~ U(-0.5, 0.5)`、`z ~ U(c_w - 0.1, c_w + 0.1)`（`c_w`はwindowごとに-0.8〜0.8の等間隔）。特徴：intensity・confidenceとも`U(0, 1)`。ラベル：femur 3%・背景97%、すべて有効点。dtypeはfloat32、ラベルはint64。
- **再現するのは、規模と主要tensorのshape**である。PointNeXt-Sの主要tensorのshapeは、点数Nとnsample 32で決まる（ball queryの出力は近傍の数によらず`[npoint, 32]`）【コード確認】。memoryの概算は合成点群で代わりになると見込むが、kernelの一時領域やallocatorの挙動が入力によって変わる可能性は残る。**実データのmemory・時間を保証しない**。
- ball queryは近傍がnsample個見つかった時点でループを抜けるので、時間は点の密度に依存する。時間は参考値として扱う。

---

## 6. 条件の組合せ【提案】

### 6.1 主計測（8通り×3規模＝24条件）

| arch | checkpoint | 区間の具体的な範囲 |
| --- | --- | --- |
| C0 | なし | — |
| C0 | 全経路 | windowごとに、入力→logitsまで全体を1区間とする。C0にはfusion地点がないため、**C2の区間Aとは別の定義**である |
| 位置1（C2-1） | なし | — |
| 位置1（C2-1） | A | 入力→Decoder最終（tokenとtargetの取得地点） |
| 位置1（C2-1） | A＋B | 区間A＋融合後のHead（Headにも保存activationがあるので、最初から含める） |
| 位置2（C2-2） | なし | — |
| 位置2（C2-2） | A | 入力→SA4 |
| 位置2（C2-2） | A＋B | 区間A＋融合後のFP1〜FP4・Head |

Lは、K=2の2動画を1つの更新groupとして処理する（Policy §3.4〜3.5）。1本目の動画のbackwardでgraphを解放した後、勾配bufferが残ったまま2本目のforwardに入るので、1動画ごとにstepする近似より保守的な条件になる。P90・MEDは1動画ごとにstepする（計測上の近似であり、学習の更新契約は変えない）。

### 6.2 K0（sanity check）

1 window（189,970点）、C0、checkpointなし、既存の`segmentor.forward`をそのまま使う。peak allocatedを、S5-18の実測（2,410,486,784 B）と比べる。比が**0.8〜1.25**の範囲を外れたら、調査を始める条件として`needs_review`にする。範囲内であっても、測り方の正しさの証明にはならない（合成／実データ、ignoreの割合、optimizer stateの有無、peakの区間が違うため、較正ではなくsanity checkと位置付ける）。

### 6.3 C2・位置1・位置2を選んだ理由（K-2）

- **初回スクリーニングの代表**として選ぶ。大きい点数でのfusion（位置1）と、大きい再開区間（位置2）という主要な負荷を、少ない条件で調べるためである。上限であることの証明ではない。
- **C2**：C2は、C1に層を足しただけの同一計算ではない。保持するstate・kernel・autogradの経路が違うので、C2のmemoryと時間がC1以上であるという単調性は保証できない。
- **位置3・位置4**：境界のstateと再開区間は、構造上は位置1と位置2の間に入ると見込む【理論導出】。ただし上限関係の保証ではない。
- **結論の範囲**：24条件の結果だけで、全9条件が成立するとは結論しない。区間A＋Bでも足りない場合に、全条件が不成立とも結論しない。最終実装の段階で、位置3・4とC1を含めた成立確認を別に行う。

---

## 7. 手順【提案】

### 7.1 全体の順序と保留条件

1. 起動時の記録（git・環境・device total）。gitが`unknown`なら`needs_review`として止める。
2. **K0**（§6.2）。
3. **勾配検査G**（§7.3）。G-parity → G-noise → G-ckpt → G-sens → G-neg（G-negは独立したプロセスで、明示flag付き）。
4. **ゲート**（F3）：K0・G-parity・G-noise・G-ckpt・G-sens・G-negの**すべてが通過した場合だけ**、主計測へ進む。通過とは、K0が範囲内、G-parity・G-ckptが一致、G-noiseが基準内（inconclusiveでない）、G-sensの(a)(b)とも比較器が不一致と判定、G-negが検出成功（§7.3）であることをいう。
   - 1つでも通過しなければ、**主計測（24条件）は実行しない**。未実行の24条件は、それぞれ`status: "not_run"`（理由：`gate_failed`と、通過しなかったゲート名）の行として明示する。起動したのにJSON行が出なかった`missing_output`とは区別する。
   - 不一致・inconclusive・感度不足・K0の範囲外は`needs_review`、無関係な例外・非有限値・子プロセスの異常終了は`error`とし、どちらも大規模計測の前に止める（§9.3）。
5. 主計測：MED → P90 → Lの順。各規模の中は§6.1の表の順。

### 7.2 1条件の実行

1. 新しいPythonプロセスで始める。`PYTORCH_CUDA_ALLOC_CONF`は変更せず、値を記録する。
2. 測定境界B0：`torch.cuda.mem_get_info()`（free・total）を記録する（CUDA context初期化の直後）。
3. backboneと新規moduleを構築して（§5.2）GPUへ移し、optimizerを作る。測定境界B1（`baseline_init`）：allocated・reserved・free。AdamWのstateは最初のstepまで作られないので、ここにはまだ含まれない。
4. 合成入力をCPUで作る（GPUへは各回の測定の中で転送する）。
5. **1回分の測定**（予備1回と計測3回で、まったく同じ順序にする）：
   1. `model.train()`、`optimizer.zero_grad(set_to_none=True)`
   2. 前回の出力・loss・token・target・保持stateへの参照を削除し、`torch.cuda.synchronize()`
   3. 測定境界：allocated・reserved・free
   4. `torch.cuda.reset_peak_memory_stats()`
   5. 入力をGPUへ転送する（転送分もpeakに含める）
   6. 更新group（P90・MEDは1動画、Lは2動画）を処理する：各動画で全windowの取得→context→fusion→再開→`S_v`→backward（graphを解放）。group終了時に`Z_G`で割り、clip、step
   7. `torch.cuda.synchronize()`し、`max_memory_allocated`・`max_memory_reserved`と各時間を記録する。測定境界：allocated・reserved・free
6. **予備の1回**のpeakとOOMも保存する（捨てない）。予備の後の測定境界を`baseline_opt`（AdamWのstateが作られた後）として記録する。予備の1回はAdamWのstate生成を含むので、容量の判定に含める（§8）。主計測ではfusionの最終層を0初期化するので、予備のstepで更新された後の状態で計測3回を行うことになる。
7. 時間は、forward（取得〜loss）、backward、clip＋stepの各区間を、`torch.cuda.synchronize()`の前後で`time.perf_counter()`により測る。代表値は計測3回の中央値とする。
8. OOM（`torch.OutOfMemoryError`）が起きたら、その時点までのpeakと、どの回（予備／計測n）のどの段階で起きたかを記録して、その条件を`oom`として終える。

### 7.3 勾配検査G（Q3、E4・E5）

規模Gで、archごとに次を行う。勾配は、各回の終了直後にCPUへfloat32で退避し、GPU上に比較用のコピーを残さない（検査器のGPU使用量を主計測に混ぜない）。比較の計算はCPUのfloat64で行う。

| ID | 内容 | 対象arch | 期待 |
| --- | --- | --- | --- |
| G-parity | zero-init（主計測と同じ初期化）のadapterの段階呼出し vs 既存の`segmentor.forward`。forwardだけ | C0、P1、P2 | logitsが一致（fusionの最終層が0なので、P1・P2もC0と同じlogitsになる） |
| G-noise | checkpointなしを**3回**（r0・r1・r2）行い、3組（r0–r1、r0–r2、r1–r2）を比べる。非0 fixture（版6） | C0、P1、P2 | archごとに、全体・parameterごとの揺らぎの大きさを測り、G-ckptの全体の閾値Tを決める（§7.4） |
| G-ckpt | checkpointなし（r0） vs 各checkpoint条件（C0：全経路、P1：A・A＋B、P2：A・A＋B）。非0 fixture | C0、P1、P2 | logits・lossが一致し、勾配の差が、そのarchの閾値T以内・parameterごとの基準以内（§7.4、版6） |
| G-sens | 各archのG-noiseの参照勾配`g_ref`（CPU、float64）に、既知の摂動を加えたものを比較器にかける（下記） | C0、P1、P2の比較器 | (a)(b)とも、比較器が不一致と判定すること（検出器の感度の確認） |
| G-neg | わざと誤った再計算を起こす対照（下記）。独立したプロセスで、明示flag（`--negative-control`）付きで実行する。**版4から、区間Bだけをcheckpointする構成（区間Aはcheckpointしない）で行う** | P2の区間Bのみ | 検出されること |

**G-sensの摂動**（F1。許容差（§7.4）は変えず、検出器への入力だけを規定する）：

| 摂動 | 作り方 | 摂動の確認（比較器にかける前） | 期待 |
| --- | --- | --- | --- |
| (a) parameter単位 | `named_parameters()`の固定順で最初に現れる、`‖g_ref‖ ≥ 1e-12`のparameterを選び、その勾配だけを`(1 + 1e-2)`倍する。parameterごとの基準（1e-3）より明確に大きい | CPUのfloat64で計算した、そのparameterの相対L2差が`[5e-3, 2e-2]`に入ること | parameterごとの基準で不一致と判定 |
| (b) 全体の雑音 | `S_sens`のgauss雑音を全parameterの勾配と同じshapeで作り、全体の相対L2が**1e-3**になるよう正規化して加える（版6）。閾値Tの上限（2e-4）より明確に大きい | 全体の相対L2差が`[5e-4, 2e-3]`に入ること | そのarchのG-ckptと同じ判定（閾値T）で不一致と判定 |

- (a)で該当するparameterがない場合、(b)で`‖g_ref‖ = 0`の場合、または摂動の確認で範囲を外れた場合は、そのfixtureを**inconclusive**とする（比較器の不合格とは区別する）。
- 比較器が不一致と判定しなければ「感度不足」として`needs_review`とする。

**G-negのfixture**（版4、G3）：**区間Bだけをcheckpointし、区間Aはcheckpointしない**。そのため、graphの中のcheckpoint frameは区間Bだけになり、backward中の`CheckpointError`は区間Bに由来すると特定できる。区間Bの関数が、encoderの返した特徴リスト`f`を**コピーせずにclosureで参照し**、その中で公式の`decoder.forward(p, f)`（呼出し元のリストを書き換える）を呼ぶ。最初のforwardで`f[-2..-5]`がFP出力に置き換わるので、backward時の再計算は、skipの代わりにFP出力を読むことになる。判定は次のとおり。

**G-negの前提**：(1) P2のA＋Bの正常な対照（G-ckpt）が先に一致していること（ゲート）。一致していなければG-negは実行せず、`not_run`とする。(2) 同じプロセスの中で、同じfixture・区間Bだけの**正しい**（リストをコピーする）checkpointがcheckpointなしと一致すること。ここでの「一致」は、**同じrunの、通過済みのP2のG-noise（`grad:P2:noise`）から求めた閾値Tを引き継いで**判定する（版7、報告書§30 J1）。引き継ぐ前に、その行が1つだけであること、status・resultが通過、run_id・arch（P2）・fixtureの初期state hash・source hashが現在のプロセスと一致すること、記録された`noise_total`が上限内で、記録されたTが`noise_total`から規則どおりに求まることを確かめる。どれかを満たさなければ`error`で停止し、版5の固定値や上限へ黙って置き換えない。別のrunや1回目のrunの値からTを作らない。引き継いだ`noise_total`・T・参照IDはG-negの行に記録する。正常な対照が一致しなければ何も結論せず、`needs_review`（inconclusive）とする。

**G-neg固有の検出基準**（F2。§7.4のG-negの行と同じ）：次のいずれか1つを満たせば「検出成功」とする。

1. 全体の勾配の相対L2差 ≥ 1e-3
2. logitsの最大絶対差 > 1e-5
3. 意図した再計算の不一致による`torch.utils.checkpoint.CheckpointError`。backwardの中で発生し、かつ区間Bの関数の再計算が始まっていること（呼出し回数がwindow数を超えている）。区間Bが唯一のcheckpoint frameなので、この例外は区間Bに由来する。forward中の発生や、条件を満たさない場合は`error`（帰属できない例外を成功に昇格させない）

| 観測 | 判定 |
| --- | --- |
| 上の1〜3のいずれかを満たす | 検出成功（`detected`）。満たした基準の番号と値を記録する |
| 通常の比較の基準（全体は引き継いだT、parameterごと1e-3）だけを超え、1〜3は満たさない | 検出成功とは**しない**。通常の比較の不一致として値を併記し、G-negは**inconclusive**。正常な対照の一致の判定（T）と、意図した負例の検出の判定（1〜3、版5から変更なし）は別のものとして扱う |
| 差が通常の比較の基準以内で、例外も出ない | G-negは**inconclusive**。正常なcheckpointの実装が誤っていることを意味しない |
| 上の3以外の`CheckpointError`（forward中、再計算の範囲外など）、またはその他の例外 | harnessの失敗（`error`） |

G-negのコードは検査専用として分け、他の条件からは呼ばない（K-3）。

### 7.3.1 harnessの実装で守ること（報告書§19.4）

- 次の測定の前に、前回のGPU上の入力・labelへの参照も解放する。Lの2動画の入力は、**1本ずつ逐次にGPUへ転送する**（2本を同時にGPUへ置かない）。1本目のbackwardの後、graphと保持state・入力は解放し、parameterの勾配bufferだけを残して2本目へ進む。
- 同じcheckpoint比較の2回で、新規moduleの初期stateのhashが一致することも検査する。archが違う条件同士で、新規moduleのhashの一致は要求しない。
- 主計測のzero-init fixtureと、Gの非0 fixtureを混ぜない。Gの各比較の前に、勾配の初期化（`set_to_none`）と初期stateの読み戻しを行い、期待した経路（context経路を含む）にgraphがつながっていることを確かめる。
- JSONLの各行と子プロセスの終了コードの整合、条件IDと予定行数の照合、途中で壊れたJSON行の検出、`error`を優先する全体判定、既存ファイルを上書きしないことを実装する。

### 7.4 判定基準（実行前に固定し、結果を見て変えない）（K-5）

**非有限値の扱い**（版4、G2）：loss・logits・勾配のいずれかに非有限値があれば、比較の前に`error`（`non_finite`）とする。不一致・noise・感度・G-negの数値基準には進まない（G-parity・G-noise・G-ckpt・G-negのすべての実行で、比較の前に検査する）。参照normが0で比較側が有限な場合の相対差∞は、入力の非有限とは区別し、通常の不一致として扱う。JSON出力でのnullへの置換は表示の整形であり、異常の分類には使わない。

**照合の手順**（G-ckpt・G-noise共通）：

1. 勾配のkeyの集合とshapeが一致すること。
2. `grad=None`と値0を区別する。両方`None`なら一致。片方だけ`None`なら不一致（`none_zero_mismatch`）。
3. すべての要素が有限であること。非有限があれば不一致。
4. 全体の参照norm `‖g_ref‖`が0の場合は、`‖g‖`も厳密に0なら一致、そうでなければ不一致。

**数値基準**：

| 対象 | 基準 |
| --- | --- |
| loss | 相対差 ≤ 1e-6 |
| logits（G-parity、G-ckpt） | 最大絶対差 ≤ 1e-5 |
| 全parameterの勾配をつなげたベクトル（G-ckpt） | 相対L2差 `‖g − g_ref‖ / ‖g_ref‖` ≤ **T**（版6、下記）。版5までの固定値1e-5は、R-3の1回目で揺らぎ（約5e-5）より小さいことがわかったため置き換えた |
| parameterごとの勾配 | 相対L2差 ≤ 1e-3。`‖g_ref‖ < 1e-12`のtensorは、`‖g‖ < 1e-10`で一致とみなす |
| G-noise（archごと、版6・版7） | 3組とも、同じCPU初期stateへ戻してから取得し、各組の値（全体・parameterごとの差、loss・logitsの差）を行に残す。全体の差が版5の固定値1e-5を超えたことだけを理由に不合格としない。3組それぞれで、照合の手順1〜4、lossの基準、logitsの基準、parameterごとの基準（1e-3）を満たすこと。揺らぎの大きさ`noise_total`は3組の全体相対L2差の最大（r0–r1・r0–r2はr0のnorm、r1–r2はr1のnormで割る）。**`noise_total` ≤ 1e-4**であること。どれかを満たさなければ、そのarchのG-ckptは**inconclusive**（揺らぎが大きすぎて判定できない） |
| 閾値T（archごと、版6） | `T = min(2e-4, max(1e-5, 2 × noise_total))`。1e-5の下限は、backwardが決定的な場合でも版5より厳しくしないため。2e-4の上限は、誤った再計算で想定する差（G-negの基準1e-3）の1/5 |
| G-sens | (a)は**parameterごとの基準**で、(b)は**そのarchの閾値Tによる全体の基準**で、不一致と判定されること。(b)は「何らかの理由で不一致」では足りず、全体の基準（`grad_total`）での検出を求める（版7、§30 J2）。G-noiseが通過せずTが有効でない場合、(b)は判定不能とする（版6：(b)の摂動は1e-3）。摂動の作り方・事前確認・inconclusiveの扱いは§7.3。判定されなければ比較器の感度不足として`needs_review` |
| G-neg | G-neg固有の基準（§7.3と同一）：全体の相対L2差 ≥ 1e-3、logitsの最大絶対差 > 1e-5、または意図した再計算の不一致による`CheckpointError`のいずれかで検出成功。通常の比較の基準だけを超えた場合は検出成功としない |

基準を変える必要が出た場合は、計画の別版として理由を付けて再判断する。同じ結果に対して、閾値だけを変えて合格にすることはしない。

**版6での変更の理由と限界**（報告書§28・§29、版7で§30 J3に従って表現を限定）：R-3の1回目では、各archで1組だけ行ったcheckpointなし同士の比較で、勾配の全体相対差が4.9e-5〜5.5e-5だった（その固定入力・初期stateでは、lossとlogitsの差は0）。固定値1e-5は、**この観測された差より小さかった**ため、checkpointの正誤を区別できなかった。原因の候補は、custom opのbackwardのfloat `atomicAdd`による加算順の揺らぎだが、それに切り分けた実験はしていない。ユーザーがL-1（揺らぎを測ってそれを基準にする判定）を採用した。

- 観測の範囲：3回・3組に増やしても、3組は独立な標本ではなく、その最大値は統計的な上限や信頼区間ではない。「forwardが決定的」も、今回の固定入力・初期stateでの比較で差が0だったという観測に限る。
- checkpointあり／なしの差が揺らぎと同じ程度でも、再計算の誤りの寄与が揺らぎ以下であるとは言えない（上限を付けられない）。1回目の時点では、版5の基準のもとで判定不能である。
- G-negの1e-3は検出の条件であり、どんな再計算の誤りでも必ずこの大きさの差が出るという根拠ではない。Tの上限との5倍の間隔は、数値上の設計余裕である。G-negが`CheckpointError`で検出された場合、それはそのfixtureでの例外の検出の確認であり、1e-3の数値差を実測したことにはならない。
- K0の比0.997は、sanity checkが成り立ったということであり、計測方法全体の検証が済んだという意味ではない。
- L-1は実用的な事前規則であるが、1e-5からTまでの差を許すぶん、全体に広がる小さなずれへの感度は下がる。この限界を残したまま、新しいrunで評価する。

- 目的の識別力：誤った再計算の検出には、全体で1e-3以上の差（G-negの基準）を条件としている。閾値Tの上限2e-4はその1/5である。この間隔で区別できるかは、G-negで確かめる（ただし上の留保のとおり、G-negの結果はそのfixtureについての確認である）。
- 限界：上限2e-4と倍率2は、1回目で観測した揺らぎの大きさ（約5e-5）を見た後に決めた値である。そのため、**1回目の結果を版6の基準で合格と読み替えない**。版6の判定は、修正したharnessによる新しい実行で行う。
- 変えないもの：lossとlogitsの基準、parameterごとの基準（1e-3）、照合の手順1〜4、非有限値の扱い、G-negの基準、K0の範囲、主計測の条件と容量の判定。

---

## 8. 容量の判定（E1、K-1）

| 量 | 定義 |
| --- | --- |
| `peak_reserved_max` | その条件の**予備と計測3回のすべて**の`max_memory_reserved`の最大値（中央値ではない） |
| `margin_allocator` | `total − peak_reserved_max`。**allocator上の差**であり、deviceの真の残量ではない |
| `non_allocator_used` | 各測定境界での`(total − free) − memory_reserved`の最大値。CUDA context・ほかのプロセス・allocator外の使用分を表す。境界でサンプリングした値で、連続的な最大値ではない |
| `margin_effective` | `margin_allocator − non_allocator_used`。判定にはこの値を使う |

**安全余裕 M_safe（K-1）**：総メモリの10%（33,665,581,056 B × 0.1 ≈ 3.135 GiB）とする。これは、測定後に閾値を選ぶことを防ぐための、事前に決めた運用上の余裕であり、OOMしないことの物理的な保証ではない。大きすぎれば時間が増え、小さすぎればOOMのリスクが残る。

**判定の目安**（結果は判断材料として報告し、自動では決めない）：

| 結果 | 目安 |
| --- | --- |
| L（K=2）のC0・P1・P2が、checkpointなしでOOMなく終わり、`margin_effective ≥ M_safe` | checkpointなしの基準（I-7）を維持できる材料になる |
| checkpointなしでOOMまたは`margin_effective < M_safe`で、区間A（またはA＋B）で`margin_effective ≥ M_safe`、かつ該当archのG-ckptが一致 | 区間A（またはA＋B）を採用する検討材料になる。時間の増え方も合わせて報告する |
| 区間A＋Bでも`margin_effective < M_safe`、またはG-ckptが不一致 | 共通の契約（Policy §3.5）の再判断が必要になる。条件を黙って変えない。全9条件が不成立とも結論しない |

計測中に、ほかのプロセスがGPUを使っていないことを、運用として確認する。`non_allocator_used`の大きさについて、harnessは数値の閾値による自動判定（ほかのプロセスの影響かどうかの認定）を行わない。各境界の観測値をそのまま記録し、総括管理側のレビューに回す（報告書§19.4）。負の値や不自然な値が出ても、0に置き換えたり、余裕を大きく見せる方向へ変換したりしない。

---

## 9. 出力と保存（記録面の指摘1〜3）

### 9.1 保存先

- runごとに、新しいディレクトリ`.tmp/s5_19_0_codex_static_handoff_20261013/r3_runs/<開始時刻UTC>/`を作る。既に存在する場合は起動しない。
- 結果は`results.jsonl`へ、条件ごとに1行ずつ書く。子プロセスごとの記録は`invocations.jsonl`、最後の要約は**別ファイルの`summary.json`**へ書く（要約を`results.jsonl`に混ぜないので、`results.jsonl`はいつでも再検証できる。版5、報告書§24.4）。`.tmp/log.txt`へのteeは使わない。既存のファイルへの追記や上書きはしない（`.sh`はnoclobberで書く）。
- run終了時に、`.sh`が3つのファイルを読取り専用にし、それぞれのSHA-256を端末へ表示する。共有するのは3つのファイルとそのhashで、端末のstderrは共有しない。
- R-1・R-2の結果は、それぞれ`stage5_s5_19_0_r1_video_scale_result.json`（SHA-256 `5f73f8c4…`）、`stage5_s5_19_0_r2_runtime_record_result.json`（`59720c03…`）として保存済みで、読取り専用にしてある。R-3はこれらに書き込まない。

### 9.2 1行のJSON（主計測）

```json
{"check": "s5_19_0_r3", "harness_version": "1", "run_id": "<開始時刻UTC>", "case": "L", "arch": "P1", "ckpt": "A",
 "videos_per_group": 2, "M": 15, "sum_N_w": 2465875, "max_N_w": 181628,
 "status": "ok | oom | error", "error_code": null, "oom_at": null,
 "device_total_bytes": 33665581056, "alloc_conf": null, "cudnn_benchmark": false,
 "backbone_state_sha256": "...", "new_modules_state_sha256": "...",
 "boundaries": [{"name": "B0", "allocated": 0, "reserved": 0, "free": 0}],
 "peak_allocated_bytes": {"warmup": 0, "timed": [0, 0, 0]},
 "peak_reserved_bytes": {"warmup": 0, "timed": [0, 0, 0]},
 "peak_reserved_max": 0, "margin_allocator": 0, "non_allocator_used": 0, "margin_effective": 0,
 "time_forward_s": [0, 0, 0], "time_backward_s": [0, 0, 0], "time_step_s": [0, 0, 0],
 "git": {"...": "..."}, "source_sha256": {"...": "..."}, "torch": "2.7.1+cu128"}
```

勾配検査の行は`check: "s5_19_0_r3_grad"`とし、比較ごとに照合の各段の結果、lossとlogitsの差、全体とparameterごとの最大の相対差、archごとのnoise、判定（`match`／`mismatch`／`inconclusive`／`detected`）を出す。パス・ユーザー名・ファイル名は出さない。

### 9.3 異常時の扱いと、全体のstatus

| 事象 | 扱い |
| --- | --- |
| OOM（予備中を含む） | その条件を`oom`として記録し、次の条件へ進む。設定を自動では変えない |
| loss・勾配の非有限値 | その条件を`error`（`non_finite`）とする |
| 構成時の検査違反、shape違反、`N_w<768`、backboneのhash不一致 | その条件を`error`とする |
| 子プロセスの終了コード・出力行の不整合（版4、G1） | `.sh`は子プロセスごとに、予定ID・書いた行の範囲・終了コードを`invocations.jsonl`へ記録する（結果の行を書き足したり補ったりしない）。ゲートと要約は、行のIDと数が予定どおりか、終了コードが0・2・3のいずれかか（signalなどそれ以外は`error`）、終了コードが行のstatusと整合するか（errorを含めば2、needs_reviewを含めば3、それ以外（ok・oom・not_run）は0）を検査する。不整合があれば、その時点のゲートは`structure_error`で止まり、要約は`error`になる |
| ゲート（§7.1）を通過しなかったため実行しなかった条件 | `.sh`が`{"status": "not_run", "reason": "gate_failed", "failed_gates": [...]}`の行を書く。起動していないので`missing_output`とは区別する |
| 結果行の不正（版4、G4） | 各行がJSONのobjectであること（`null`・配列は不可）、NaN・Infinityを含まない標準JSONであること、IDの種類ごとに許されたstatus、check・harness_version・run_idの一致、source hashの完全性、計測が成功・OOM・needs_reviewの行のbackbone hash、preflight成功行のdevice総量、K0・主計測の成功・OOM行の`peak_reserved_max`を検査する。`not_run`や準備中のerrorの行には、存在し得ないhashを要求しない。run内でsource hash・backbone hashが一致しない場合も不正とする。不正はすべて`error`（ゲートは停止）。版5（§24）：statusは文字列であることを先に検査する。hashは64桁の16進文字列であること。`not_run`の行は、IDの種類に応じたcheck（grad・negは`s5_19_0_r3_grad`）で生成する。OOMの行は段階で扱いを分ける：`oom_at.measurement`が`device_init`（deviceの初期化前）なら計測値を要求せず、`setup`以降（CPUで構築してhashを確定した後）ならbackbone hash・device総量・`peak_reserved_max`を要求する |
| 想定外の例外 | その条件を`error`（`unexpected_failure`）とする。生のtracebackは、private診断flagのときだけstderrへ出す |

全体のまとめ行（最後の1行）：

| status | 条件 | 終了コード |
| --- | --- | --- |
| `ok` | すべてのゲート（§7.1）を通過し、主計測24条件の行がすべてそろい、各条件が`ok`または`oom` | 0 |
| `needs_review` | `error`に当たる事象がなく、K0が範囲外、Gのいずれかが不一致・inconclusive・感度不足、G-negがinconclusive、gitが`unknown`、のいずれか。この場合、主計測は`not_run` | 3 |
| `error` | いずれかの行が`error`、または上の行の不正・invocationの不整合・IDの欠落・重複・未知のstatus。`needs_review`の事象と同時に起きた場合も`error`を優先する | 2 |

まとめ行には、`oom`の条件数とその一覧、各条件の時間の中央値のcheckpointなしに対する比（`time_total_median_ratio_vs_none`）を必ず含める。各主計測の行には、計測3回の時間の中央値を含める。中央値と比は、計測3回を完走した`ok`の行だけで求め、OOMで途中までの計測は速度の比較に混ぜない（版5）。`non_allocator_used`が負の場合、その行の`margin_effective_ge_m_safe`は`null`とし、判定の根拠に使わず管理レビューに回す（報告書§22.3）。**全体の`ok`は「計測が想定どおり完了した」という意味であり、「すべての条件がmemory上成立した」という意味ではない。**

### 9.4 CPUの自己検査（版4、報告書§22.4）

R-3の実行前に、実機で`R3_SELFTEST=1 bash checks/dummy/check_dummy_s5_19_r3_video_memory.sh`を実行する。GPUを使わず、一時ディレクトリだけに書き、ケースごとに1行の結果（`pass`／`FAIL`）を出す。すべて`pass`なら終了コード0。

| 区分 | ケース | 期待 |
| --- | --- | --- |
| 正常 | すべて`ok`の完全なrun | ゲート通過・要約`ok` |
| G1 | すべての行が`ok`だが終了コード2／137 | ゲートが`structure_error`で停止・要約`error` |
| G1 | invocationの中に余分な行 | 同上 |
| G1 | `needs_review`の行と終了コード3 | 構造上は整合（`structure_error`なし）、ゲートはそのIDで停止 |
| G1 | 主計測の観測OOMと終了コード0 | 受け入れる（要約`ok`） |
| G4 | `null`、配列、status欠落、未知のstatus、成功行のbackbone hash欠落、別run_id、壊れたJSON、NaNのliteral | すべて`structure_error`・要約`error`（未捕捉の例外にならない） |
| G2 | loss・logits・勾配のそれぞれにNaN・Inf | 非有限として検出される |
| G2 | 有限な通常の不一致、参照normが0の有限な比較 | 非有限ではなく、通常の不一致として扱われる |

版5で追加したケース（報告書§24 H1・H2）：

| 区分 | ケース | 期待 |
| --- | --- | --- |
| H1 | preflightが`needs_review`→後続すべてを**実際の`not_run`生成処理**で書く | 構造上の不正なし、要約`needs_review`・終了コード3 |
| H1 | P2のG-ckptが`needs_review`→G-negと主計測を実際の生成処理で`not_run` | 同上 |
| H1 | 上に加え、先行する本当の`error`がある | 要約`error`・終了コード2 |
| H2 | setup中のOOM（CPUのhashあり） | 観測として受け入れる |
| H2 | device初期化前のOOM（hash・peakなし） | 観測として受け入れる |
| H2 | warmupのOOMでhash欠落、成功行でhash欠落 | `error` |
| H2 | K0のOOM | 主計測へ進まない（ゲートで停止、主計測は`not_run`、要約`needs_review`） |
| G4 | statusが配列、hashが16進でない | `error`（理由を残す） |

GPUに依存するG3（G-negの例外の帰属）は自己検査では確かめられない。確認は、R-3の実行時のG-negの行（区間Bだけのfixture、同じプロセスの正しい対照の一致、例外が出た段階、区間Bの呼出し回数）で行う。

---

## 10. 結果の使い方

§8の目安に従って、I-7を判断する材料として報告する。判断はユーザーが行う。報告では、各条件の`peak_reserved_max`、`margin_effective`、時間の中央値、checkpointなしに対する時間の増え方、勾配検査の結果を表にする。

---

## 11. 所要時間の見積り【理論導出・作業予算の概算】

S5-18の実測（最大規模のwindowで約1.8 s/window、forward＋backward）から見積もる。

| 規模 | 1回分の測定（checkpointなし） | 1条件（予備1＋計測3） |
| --- | ---: | ---: |
| L（K=2、30 window） | 約54 s | 約4分 |
| P90（9 window） | 約16 s | 約1分 |
| MED（3 window） | 約5 s | 約0.5分 |

checkpointありは、区間を1回余分にforwardするので時間が増える。24条件、K0、勾配検査、プロセスの起動を合わせて、**約1〜1.5時間**の作業予算を見込む。これはharnessで計測する作業の予算であり、実データでの学習時間ではない。計測中は、ほかのGPU処理を同時に走らせない。

---

## 12. 時間の値の使い方の限定

R-3の時間から27 run全体の時間を見積もる場合は、validation、checkpointの保存、I/O、プロセスの起動、再実行の費用を別に見積もる。合成点群の時間は実データの時間とみなさない（§5.3）。

---

## 13. 判断事項K-1〜K-5（2026-10-17採用）

> **2026-10-17 採用**：ユーザーが、管理側の推奨（報告書§16.4）どおり、K-1〜K-5を採用した。K-4はそのまま、K-1〜K-3は修正条件付き（本版で反映済み）、K-5は初回の判定基準として条件付き（揺らぎの超過はinconclusive、K0はsanity check）である。Policy §1と調査管理書§9.20に記録した。

| ID | 事項 | 本計画での扱い | 管理側の推奨 |
| --- | --- | --- | --- |
| K-1 | 安全余裕M_safe | 総メモリの10%（約3.135 GiB）。判定は観測最大のpeak reservedと、device側の使用分を引いた`margin_effective`で行う（§8） | 測り方を修正して採用（本版で反映） |
| K-2 | C2・位置1・位置2への限定 | 初回スクリーニングの代表と位置付け、P1にも区間A＋Bを最初から含める。全9条件の成立には使わない（§6） | 条件付きで採用（本版で反映） |
| K-3 | わざと誤らせる対照（G-neg） | 再現条件・期待される例外・inconclusiveの扱いを明示し、数値の感度検査（G-sens）を別に置く（§7.3） | 判定文を修正して採用（本版で反映） |
| K-4 | harnessを`checks/dummy/`に置く | 手動実行の計測として明記し、一括のdummy testに登録しない（§4.1） | そのまま採用 |
| K-5 | 許容差と、K0の範囲 | 初回の判定基準として事前に固定する。noise超過はinconclusiveとし、K0はsanity checkとする（§6.2・§7.4） | 条件付きで採用（本版で反映） |
| K-5（版6で再判断） | 勾配比較の全体の基準 | 固定値1e-5を、揺らぎを基準にした閾値T（L-1）へ変更した。ユーザーが2026-10-17に採用。他の許容差・K0の範囲は変えない | （総括管理側の再確認待ち） |

---

## 14. 適用の限界

- 値は、このharnessの実装に対するものである。最終的な実装の保持state・kernelの選択が違えば、memoryも時間も変わり得る。最終実装では改めて確認する。
- 合成点群の値は、実データのmemory・時間を保証しない（§5.3）。
- C1、位置3・位置4は計測しない（§6.3）。
- P90・MEDは1動画ごとにstepする近似である。Lだけ、K=2の更新groupで測る。epoch全体を通したallocatorの断片化の影響は測らない。
- 測定境界でのfreeは、境界でサンプリングした値である。

---

## 15. 変更履歴

| 版 | 日付 | 変更 |
| --- | --- | --- |
| 1 | 2026-10-17 | 初版 |
| 2 | 2026-10-17 | 総括管理側の計画監査（報告書§16）を反映。E1：容量の判定を観測最大のpeakと`margin_effective`へ変更（§8）。E2：測定の順序・baseline・予備のpeakの保存を固定し、LをK=2で測る（§6.1・§7.2）。E3：seed表、stateのhash、Gの非0 fixtureを固定（§5.2）。E4：G-negの再現条件と判定、G-sensを追加（§7.3）。E5：archごとのG-noise、照合の手順、logitsの照合、P1・P2のG-parityを追加（§7.3・§7.4）。E6：代表条件の位置付けを修正し、P1-A＋Bを追加して24条件に（§6）。K0をsanity checkと位置付け（§6.2）。K0・Gを先に行う保留規則（§7.1）。出力をrun専用ディレクトリのJSONLへ変更（§9）。合成点群と時間の表現を限定（§5.3・§11・§12）。git判定にD2を反映（§4.2） |
| 2（追記） | 2026-10-17 | K-1〜K-5の採用を、メタ情報の状態と§13に記録（計画の内容は変更なし） |
| 3 | 2026-10-17 | 総括管理側の再監査（報告書§19）を反映。F1：G-sensの摂動を(a) `‖g_ref‖≥1e-12`の最初のparameterを`(1+1e-2)`倍、(b) `S_sens`の雑音を相対L2=1e-4へ正規化、とし、摂動の事前確認とinconclusiveの扱いを追加（許容差は変更なし）（§5.2・§7.3）。F2：G-negの検出基準を§7.3と§7.4で統一し、通常比較だけの不一致を検出成功としない、意図した再計算の不一致による`CheckpointError`だけを成功に含める、正常な対照の通過を前提とする、とした（§7.3・§7.4）。F3：K0とG-parity・G-noise・G-ckpt・G-sens・G-negの全ゲート通過を主計測の条件とし、未実行の条件を`not_run`として明示（§7.1・§9.3）。§19.4の実装上の要点を§7.3.1に記載し、`non_allocator_used`は自動判定せず観測値をレビューに回すことにした（§8） |
| 4 | 2026-10-17 | harness実行前監査（報告書§22）を反映。G1：子プロセスごとのinvocation記録と、ID・行数・終了コード・statusの整合検査（`missing_output`の行は廃止）（§9.3）。G2：非有限値を比較の前に`error`へ分類（§7.4）。G3：G-negを区間Bだけのcheckpointで行い、同じプロセスの正しい対照の一致を前提にする（§7.3）。G4：結果行のschema検査（§9.3）。CPUの自己検査（§9.4）。時間の中央値とcheckpointなしに対する比、`non_allocator_used`が負の場合の扱い（§9.3） |
| 5 | 2026-10-17 | 再監査（報告書§24）を反映。H1：`not_run`の行をIDの種類に応じたcheckで生成し、自己検査に実際の生成処理を通す停止経路を追加。H2：CPUで構築してhashを確定してからGPUへ転送し、OOMの行のschemaを段階（device_init／setup以降）で分ける。§24.4：要約を`summary.json`へ分離、statusの型と16進hashの検査、中央値は完走した行だけ（§9.1・§9.3・§9.4） |
| 6 | 2026-10-17 | R-3の1回目（報告書§28）で勾配の揺らぎ（約5e-5）が全体の基準1e-5を超えたことを受け、ユーザーがL-1を採用。G-noiseを3回・3組に、G-ckptの全体の基準を閾値`T = min(2e-4, max(1e-5, 2×noise_total))`に、G-noiseの判定不能の条件を`noise_total > 1e-4`に、G-sens(b)の摂動を1e-3に変更（§7.3・§7.4・§13）。他の基準は変更なし。1回目の結果は合格と読み替えない |
| 7 | 2026-10-17 | L-1計画版6の監査（報告書§30）を反映。J1：G-negの正常な対照を、同じrunの通過済みP2 G-noiseから引き継いだTで判定し、引継ぎ前の照合と、照合できない場合の停止を規定（§7.3）。G-negの「通常の比較の基準」をTへ同期。J2：G-noiseの3組を同じ初期stateから取得して記録、1e-5超過だけで不合格にしない、G-sens(b)は全体の基準での検出を要求、Tが無効なら(b)は判定不能（§7.4）。J3：1回目の結果と規則の限界の表現を観測範囲へ限定（§7.4）。harness_versionを2へ |
