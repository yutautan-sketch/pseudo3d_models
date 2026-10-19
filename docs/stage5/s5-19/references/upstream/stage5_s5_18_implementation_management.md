# S5-18 実装・検証管理書

作成日: 2026-09-29  
最終更新日: 2026-10-07（JST）  
版: 14  
管理責任: S5-16〜S5-20総括管理チャット  
実装担当: S5-18実装チャット  
状態: **S18-0〜S18-6完了・管理受入済み（S18-5は報告書15.13）。比較CLIの機械判定は`keep_ce`で、今回の事前固定基準ではCE維持。CE＋DiceはCEに対して複数の評価指標を改善したが、総合的な改善基準を満たさなかった。S5-19の開始時点のbase lossは`cross_entropy`（D-043、表現は報告書15.15）。S18-6を最終受入とし、2026-10-07にS5-18をクローズした（報告書15.17）。次はS5-19の計画・ハンドオフ準備とする。**

## 1. 文書の役割と運用

本書はS5-18の**現行の実装・検証方針、実行条件、ステップと状態**をまとめる正本である。
承認済みの方針・状態が変わったら該当箇所を更新し、最終更新日・版・状態を記録する。
**変更履歴、提案、判断理由、依頼、実施ログは本書に蓄積せず**、[報告書](stage5_s5_18_report_to_policy_chat.md)へ追記する。
報告書の初回提案（1〜7章）のうち管理回答（8章）で修正された箇所は、本書の記述を現行仕様とする。

| 文書 | 役割 |
| --- | --- |
| 本書 | 現在何を実装・検証し、どこまで実行できるか |
| [報告書](stage5_s5_18_report_to_policy_chat.md) | 監査、提案、管理回答、実装・テスト・実機の証拠、受入の履歴 |
| [実装依頼書](stage5_s5_18_implementation_handoff.md) | 新規担当向けの背景・参照先・固定条件 |
| [全体管理記録](../stage5_revision_management_record.md) | Stage 5全体の方針・順序・決定（D-042） |
| [S5-17全体報告書](../s5-17/stage5_s5_17_summary_report.md) | 再利用する共通評価器と、幾何量の解釈・限界 |

新しい管理判断は報告書へ記録してから本書へ同期する。全体方針・封印契約はS5-18内で無断変更しない。

## 2. 目的と変更しない境界

**H18:** CE＋Diceは閾値0.5の動作点を移すだけでなく、validation AUPRCと同一FPRでのrecallを改善するか。

| arm | loss | 位置づけ |
| --- | --- | --- |
| A | weighted CE | train_coreで新規学習する比較基準 |
| B | 同じweighted CE＋λ×positive soft Dice | lossだけを変える改修案 |

- 両armとも同じS3DIS転移初期重みから新規学習する。旧R0 checkpointからの継続学習はしない。旧R0 50 epochは参考値であり、Aの代用にしない。
- 適用範囲はD-042による。Focal、Hard Negative Mining、他のloss、weight探索、backbone変更、context、task変更、特徴削除、回転比較、100〜200 epoch、production変更は対象外。
- Step 0・S5-17はクローズ済み。分割、封印、class weight、teacher期待値、S5-17の定数を再生成しない。
- mm評価、S5-20のtask再設計、Stage 2のdualtrack改修は対象外。
- S5-19のbase lossは、7章の採否規則の結果で機械的に決まる（Dice採用ならCE＋Dice、それ以外はCE）。

## 3. 固定条件・入力・封印・共有

### 3.1 固定条件

| 項目 | 値 |
| --- | --- |
| データ | teacher v7。学習はtrain_core144（sanity3を含む）、評価はvalidation18。internal_test18はS5-20cまで封印 |
| split | pin済み`s5_16_bprime`（`Stage5/stage5/config/split_contract_pins.json`）。照合には完全identity SHA-256を使う |
| class weight | `[0.06023312732577324, 1.9397668838500977]`で固定。再算出・`auto`は使わない |
| 初期重み | `stage5_pointnext_s_s3dis_partial_init_groupnorm.pt`、SHA-256 `55ec6e6bcb39d58f398719b33826e80715a94bc6e7670d5b88623cd7c668438b`（S5-15 launcher・評価レポート9.10.1の記録。実機での一致はS18-4で確認） |
| モデル | `pointnext_s`、width 32、expansion 4、dropout 0.0、radius 0.1、nsample 32、sa_layers 2、sa_use_res 1、GroupNorm 8、strict checkpoint |
| 入力 | features `intensity,confidence`、動画単位のXYZ正規化、label policy `bbox_noncontour_ignore`、ignore −1、2クラス、label smoothing 0 |
| window | overlap 16/8/tail、paddingなし、physical batch 1、蓄積8、`drop_last=False` |
| 学習 | AdamW lr 1e-3・weight_decay 1e-4（他はtorch既定値）、schedulerなし、warmupなし、AMPなし、grad clip 10（正規化の後）、augmentationなし、seed 42、`shuffle=True`、`num_workers 4` |
| 評価 | augmentationなし、mean probability集約、2クラスargmax（同値はbackground） |

`train_stage5.sh`の既定値（`CLASS_WEIGHT=auto`、BatchNorm、BN用初期重み、`EPOCHS=200`、`SAVE_EVERY=10`、`best_metric=iou_femur`）はS5-18の条件と異なる。**上表の全条件はS5-18専用launcherの内部定数として固定し**、暗黙の既定値もlauncher manifestに明記する。

**起動環境（報告書14.11の1）:** S5-18のlauncherが起動する子プロセス（`train_stage5.sh`、評価・幾何・定数照合、起動manifest writer、補助のPython）は、すべて`env -i`で起動する。子プロセスが受け取るのは、次の2つだけである。
- 設定されている場合のシステム変数（PATH、HOME、USER、LOGNAME、LANG、LC_ALL、LC_CTYPE、TERM、CUDA_VISIBLE_DEVICES）
- launcherが明示したtoken

`train_stage5.sh`の実験・入力・契約・期待値の変数（`EMIT_TEACHER_EXPECTED`、`SPLIT_CONTRACT_PINS`等）や、`STAGE5_SPLIT_CONTRACT_PINS`・`STAGE5_SPLIT_MANIFEST`がlauncherの環境にあれば、launcherはファイルに触れる前に名前を示して停止する。launcherの入力（ARM、MODE、CONFIRM、EX_DATE、PYTHON、EPOCH、ROLE）は子プロセスへ渡らない。起動manifest writerは子プロセスと同じ環境で起動し、自分の環境が記録するtokenと完全に一致することを確かめてから書く。唯一の例外は、Pythonが起動時に自ら加えるPEP 538の`LC_CTYPE`で、これは記録に残す。二重の防御として、`train_stage5.sh`は`RUN_PROFILE=s5_18`のとき、期待値の生成（`EMIT_TEACHER_EXPECTED`）、pinsの差し替え、coverageの指定を、ファイルを読む前に拒否する。Step 0の期待値は比較にだけ使い、再生成しない。

### 3.2 入力契約

- 全データ経路で、pin→registry→manifest→明示リスト→用途別の許可集合を、**対象データを開く前に**確認する。学習ではtrain listがtrain_coreの、val listがvalidationの完全identity SHA-256と一致しなければ停止する。sanityはStep 0のsanityリスト（manifestの入力記録のhash）に固定し、無作為選択を使わない。
- 名前にidentityがない成果物には、hashに紐づくcoverageを必要とする。identityの解決は既存`split_identity`を再利用し、部分一致・独自正規表現・未知ファイルのdirectory fallbackを使わない。
- 新規学習はtrain_coreだけで行う。validationをloss定数・prior・class weightの算出に使わない。

### 3.3 使用禁止経路

`export_anonymized_stage5_metrics.py`、`check_stage5_effective_run_config.py`、`check_stage5_s5_15_p1_manifest_audit.py`、`check_stage5_class_weight_threshold_free.py`等のCLI（FILES.mdの一覧）は実機で使わない。threshold-freeの計算関数は、新しいモジュールへ複製して再利用する。旧関数との同値性は合成テストで固定する。実効configの突合と比較集計は、guard付きの新しい経路で行う（4章）。

### 3.4 共有の境界

共有するのは、許可された匿名集計・hash・集合fingerprint・件数だけである。H5・PLY・checkpoint・元動画ID・座標・動画別のprivate値・対応表は共有しない。stdout・例外・一時ファイルも同じ境界を守る。共有JSONは書き出す前にprivacy検査（両命名規則の動画identity・絶対パスがないこと）を通す。

## 4. 共通評価器の再利用

### 4.1 来歴（producer側で生成時に記録する）

| 記録 | producer | 内容（置き場所はすべてprivate） |
| --- | --- | --- |
| `run_provenance.json` | 学習 | split pin名・manifest完全hash、train/val listの完全identity hash、初期重みの完全hash、実効configの正規化hash、git revision・dirty、loss仕様、各epoch checkpointのepochと完全hash |
| `evaluation_provenance.json` | 公式評価 | 読み込んだcheckpointの完全hashとepoch、元runの`run_provenance.json`の完全hash、評価集合の役割と完全identity hash、revision、window条件、集約方式 |
| coverage | 公式評価 | `summary.json`・`h5_metrics.csv`・`window_metrics.csv`を書いた直後に、完全hashと動画identityの集合を登録する（schema `stage5_artifact_coverage_v1`）。**動画identityはprivate側だけに置く** |

評価器の引数は照合用の期待値だけとし、記録と一致しなければ停止する。検査を無効化する引数（skip、allow_unknown等）は設けない。集約artifactを読んで解析してから自己承認する順序にしない。

### 4.2 S5-17評価器の一般化

- S5-15用の`{best:6, last:50}`とlauncher hashの証拠は「S5-15 legacyプロファイル」として残す。
- 新runは「producer記録プロファイル」で扱う。`--checkpoint_label`・`--expected_epoch`・`--expected_checkpoint_sha256`は必須とし、`evaluation_provenance.json`と照合する。事後の`register-coverage`は使わない。
- window条件は定数で照合する。既存の共有JSON・private記録は上書きしない。新schema（`_v2`）で新しい出力dirへ書く。

### 4.3 共有JSONの必須項目検査

共有JSONのスキーマは宣言的な表（仕様項目 → JSONパス → 必須／条件付き → 分母）としてコード内に持つ。合成テストでは次を確かめる。

- 全項目が存在すること
- 定義件数と未定義件数の和が分母に一致すること
- 値が有限であること
- privacy検査を通ること

意図的に項目を欠いたケースで、テストが失敗することも確かめる。S5-17で補完した4項目（(e)、BBox整合性、複数instance、matching誤差）は最初から表に含める。

### 4.4 幾何の副次診断

| 項目 | 仕様 |
| --- | --- |
| 表現 | 主(c)、副(b)(d)。(b)と(c)を独立の支持と数えない |
| 後処理 | 非悪化の判定はP0だけで行う。P1〜P3・P1+P2は両armに共通の条件での記述とし、armごとに選び直さない |
| 定数 | S5-17共有`run.json`の保存値を権威とする: P2 `15.459296601619856` raw px、P3 K＝230、連結4 px、最小5点、matchingゲート×0.5。train_core GTからの再導出照合は、承認済みの実機確認で1回だけ行う（arm・epochごとに繰り返さない）。差が出ても再導出値で置き換えずに報告する。**照合の合格条件（報告書14.11の2）:** 次をすべて満たすこと。定数の値の一致だけでは合格にしない。(1) 固定のtrain_core（144件）を全件処理し、入力の評価不能が0件。(2) 導出件数がS5-17の記録と一致する（長さが定義できたframe 2143、長さ未定義のframe 3、GT陽性のframe 2146）。未定義3件は導出の正当な一部であり、入力の評価不能とは別の項目として数える。(3) P2とKが保存値と完全に一致する |
| 対象 | validation18は各armの固定epochと補助best。sanity3は別表 |
| 解釈 | 2D断面由来量の悪化防止条件であり、FL精度の保証には使わない |

## 5. loss仕様（D-042で確定）

### 5.1 数式

window w（＝microbatch）のvalid点集合をV_w、g_i∈{0,1}、p_i＝softmax(logits_i)[1]、class weightをc_yとする。

- CE（現行と同一）: `CE_sum_w = Σ_{i∈V_w} c_{y_i}·ℓ_i`、`N_w = Σ_{i∈V_w} c_{y_i}`
- soft Dice（線形分母）: `L_dice,w = 1 − (2·Σ p_i g_i + ε) / (Σ p_i + Σ g_i + ε)`。**ε＝1.0**（分子・分母）
- 蓄積群U（最大8 window）の目的関数:
  `J_U = [Σ_{w∈U} CE_sum_w] / [Σ_{w∈U} N_w] + λ·[Σ_{w∈U_D} L_dice,w] / |U_D|`、**λ＝1.0**。|U_D|＝0ならDice項は0
- Diceにclass weightをかけない。計算はfloat32で行う。
- 予測とGTが完全に一致すれば、式の上でL＝0になる（浮動小数点誤差とは区別する）。
- λ＝1は、両項の寄与が同程度になることを保証しない。探索しないための事前固定値である。

### 5.2 windowの扱い（D0）

| window | 扱い |
| --- | --- |
| GT陽性を含む（Σg≥1） | Diceを定義する。**除外の単位はwindowであり、window内の陰性frameにもDiceは作用する** |
| negative-only（valid点あり、Σg＝0） | Diceから除外し、CEだけを適用する |
| 全ignore（V_w＝∅） | CE・Diceとも除外する。蓄積数には数える |
| 群全体でCEのnormalizerが0 | 除算もoptimizer更新もしない |

D1（negative-onlyにsmoothing付きDiceを定義する方式）は、合成検証の比較対象としてloss側にだけ実装する。S5-18 launcherはD0に固定し、D0/D1・ε・λを実機で探索・変更しない。D1の飽和の再現は、数式と実装の整合性の検証であり、D0の優位性を示す選択試験ではない。解析と合わない結果が出たら検証を通過させず、原因とともに報告する。

### 5.3 蓄積の実装

- DataLoaderの順序を変えずに、1群分のbatchをCPU上に先読みする（8 window分のGPU計算graphは保持しない）。先読みはbatchの取得順序とRNGの消費を変えないことを、テストで確かめる。

**2つのnormalizerを区別する。**

| 名前 | 定義 | 用途 |
| --- | --- | --- |
| `N_pre` | 先読みしたlabels・valid_maskから、forward前に求める群のCE normalizer。各windowの値は現行の`loss_normalizer`と同じ式（`weight[valid_targets].sum()`）で、学習と同じdeviceとdtypeで求め、群内では現行と同じ順序で加算する | Dice係数`N_pre/|U_D|`にだけ使う |
| `N_obs` | 現行どおり、forward後に各lossの`loss_normalizer`を蓄積した値 | 勾配を割る値。CE-only armの計算経路は現行と同一になる |

- microbatchごとに`CE_sum_w + λ·(N_pre/|U_D|)·L_dice,w·[w∈U_D]`をbackwardし、群の最後に勾配を`N_obs`で割り、clipしてstepする。Dice項の実効係数は`λ·N_pre/N_obs`になる。
- **許容条件:** 各群で相対差`|N_pre − N_obs| / N_obs ≤ 1e-6`とする。同じ式・device・dtypeで求めるので、期待値は完全一致である。1e-6は加算順序の差だけを許す上限で、未検証の推定値を根拠にしない。
- **超過時:** optimizer stepの前に停止し、該当群の位置（epoch・群番号）と相対差だけをprivateログへ記録して報告する。値を補正して続行しない。`N_obs=0`（全ignore群）では比較もstepもしない。
- **記録:** 各epochで`normalizer_rel_diff_max`と、完全一致した群数・不一致の群数をhistoryに記録する（Composite runのみ）。
- **勾配の照合（CPU合成テスト、Q12の管理回答（報告書13.12）で改訂）:** 群の目的関数`J_U`を1つのgraphで直接計算し、その勾配と蓄積勾配を比べる。
  - **float64:** 要素ごとに`rtol 1e-10、atol 1e-12`（`torch.allclose`）を満たすこと。これは高精度の参照計算との一致の確認であり、全条件での正しさの証明ではない。loss自体の正しさは、解析値と有限差分のテストで別に確認する。
  - **float32:** 同じ入力・重みで計算したfloat64の参照勾配に対して、6つの群 × λ＝0/1のすべてで次を満たすこと。
    - 全体の相対誤差`‖Δ‖/‖g_ref‖ ≤ 1e-5`
    - パラメータのtensorごとに`‖Δ(p)‖ ≤ 1e-5·‖g_ref(p)‖ + 1e-7·‖g_ref‖（全体）`
    - 係数は1e-5で、2e-5へは広げない。全体の参照ノルムが0の場合、非有限値、勾配のキーや形状の不一致は、合格とせず拒否する。
    - 意図的に入れた欠陥（Diceの係数×1.01、N_pre/|U_D|の係数の欠落、Dice windowの脱落、D0の実行でのnegative-only windowの混入）が、この基準で不合格になることをテストで確認する。
  - **1 step後のパラメータ（Q12のAdamW項目、報告書13.15で条件付き承認）:** 学習と同じAdamW（S5-18の`lr 1e-3、weight_decay 1e-4`、両経路で同じ初期パラメータ・optimizer設定・初期状態）で比較する。SGDを代わりにしない。
    - global contextなしのモデル: 全パラメータについて、要素ごとに上と同じ許容差（float64 `rtol 1e-10, atol 1e-12`、float32 `rtol 1e-5, atol 1e-7`）を満たすこと。例外は設けない。
    - global contextありのテスト用MLP: 例外の候補は固定のslice`head.0.net.0.weight[:, width:, :]`だけとする（width 8では64要素）。差が出た場所や勾配値から、事後にmaskを作ったり広げたりしない。**slice全体**のfloat64参照勾配（同じ入力・初期重み・loss条件）の絶対値の最大が1e-12以下であることを要求する。slice外の全要素は、従来の要素ごとの許容差を満たすこと。この例外はAdamW 1 step後の一致判定だけに適用し、勾配照合からは除外しない。
    - 例外を適用する前に、既定のテスト用MLPであること、`use_global_context=True`、physical batch 1、BatchNormが学習モードであること、head先頭のConv（bias無し、重みの形状`(width, 2·width, 1)`）→BatchNormの構造を検査し、キー・形状の対応と値の有限性（slice内を含む）も確認する。不一致は拒否して報告する。名前が一致するだけでは免除しない。
    - 判定器の自己テストで、次を拒否することを確認する: slice外の差（同じtensorの局所特徴側、別のtensor）、slice内の参照勾配が1e-12を超える場合、slice内の非有限値、キー・形状の不一致、構造の不一致（BatchNormが評価モード、physical batchが1でない、global contextなし、head Convにbiasあり）。
    - 記録: dtypeごとに、sliceの参照勾配の最大値、slice内外で許容差を超えた件数、slice内の蓄積勾配・直接勾配の規模、更新差の最大値。例外で合格しても、数値差は記録から消さない。
    - 例外は合成テストの比較器にだけ置く。学習コードで勾配をゼロ化・切捨て・補正することはしない。本番のPointNeXt＋GroupNorm、他のモデル、他のbatch条件へは適用しない。
- **GPU上の確認:** CPU合成テストだけでは、GPU上の`N_pre`と`N_obs`の一致を確認したとは扱わない。既定のGPU preflight（8章）で、arm Bの全群について許容条件の検査を行い、`normalizer_rel_diff_max`と一致・不一致の群数を報告する。`N_pre`と`N_obs`が一致すれば勾配の同値性は数式から従い、その部分はCPU合成テストで検証する。

### 5.4 history

| キー | 定義 |
| --- | --- |
| `loss_ce` | Σ CE_sum_w／Σ N_w（epoch全体、点重み付き） |
| `loss_dice` | Diceが定義されたwindowの平均 |
| `loss_objective_mean` | 学習時の各updateの`J_U`の平均 |
| `loss` | CE-only runでは現行と同じ意味（分母`max(normalizer,1)`も含めて変えない）。Composite runでは`loss_ce＋λ·loss_dice`とし、定義をconfigに記録する |
| 件数 | `dice_defined_windows`、`dice_excluded_negative_only_windows`、`all_ignore_windows`、`optimizer_steps`（validationは0）、`updates_without_dice` |

旧historyの互換値と新しい集計定義を混同しない。低normalizerの例（背景点が少数だけのwindow）も検証する。validationには学習update平均を流用しない。

**空集合の扱い。** 未定義の値はJSONの`null`で表し、0に置き換えない。件数は常に整数で記録する。

| 状況 | 値 | 件数・扱い |
| --- | --- | --- |
| epoch内のCE normalizerの合計が0（全windowが全ignore） | `loss_ce`＝null。CE-only runの`loss`は現行の互換値（分母`max(·,1)`により0.0）のまま | `all_ignore_windows`＝window数。**trainでは異常として停止**。validationではAP等も未定義となるため停止 |
| Diceが定義されたwindowが0件 | `loss_dice`＝null | `dice_defined_windows`＝0。Composite runの`loss`は`loss_ce`（`J_U`でDice項を0とする定義と一致）。学習は継続するが報告に記載する |
| optimizer更新が0回 | `loss_objective_mean`＝null | `optimizer_steps`＝0。**trainでは異常として停止**。validationでは常に0でnull |
| `loss_ce`がnull | Composite runの`loss`もnull | — |

### 5.5 限界

- class weight（比約32.2）とDiceの不均衡補正は重複しており、効果を分離できない。
- Diceは校正を悪化させ得る（ECEで記録する）。
- negative-only windowのFPにはCEだけが作用する。

## 6. 学習・checkpoint・評価

| 項目 | 仕様 |
| --- | --- |
| 学習長 | 20 epoch×2 arm。毎epochのcheckpointを保存する。S5-18では`best.pt`を作らない。既存CE実行の保存挙動は変えない |
| 主比較 | 固定epoch {5,10,20}の公式評価（`evaluate_stage5.py`のmean集約、`--no_write_ply`、NPZは保存） |
| 補助best | mean集約後のvalidation pooled APが最大のepoch。同値（float64の完全一致）なら早いepoch。**全20 epochのAPが有限であることを条件**とし、lossなどへfallbackしない。選んだepoch・AP・checkpoint hashを記録し、主比較とは別表にする |
| 学習中の集約（T案） | 毎epochのvalidation forwardで、window確率を`meta.h5_index`・`point_indices`により元点へ集約する。公式評価の`predict_h5`と、正規化・window・点対応・投票数・全点coverage・数値型（windowはfloat32、加算・平均はfloat64、結果はfloat32）を一致させる。記録するのはpooled AP、FPR 1/5/10%でのrecall、動画ごとのTP |
| 照合 | 合成検証では点ごとの集約確率・投票数・予測ラベル・指標を照合する。実機では固定epochと補助bestで、AP差≤1e-4とTP0の動画集合の完全一致を確認する。APの許容幅で、点対応やcoverageの不一致を容認しない |
| 停止条件 | loss各項・勾配ノルムの非有限値（即時停止）、loss以外の実効条件の不一致、manifest・list・hashの不一致、epoch3以降にvalidationのTP0が18/18、T案の照合外れ。未取得・評価失敗をTP0なしとして扱わない |
| 途中停止 | 未完了として報告する。得られたepochだけで採否規則を組み直さない |
| parity | 学習後、guard付きの`check_stage5_s5_18_parity.py`で2 runの実効config・`run_provenance.json`・launcher manifestを検査する。全キーを下表の4区分へ明示的に分類する。**どの区分にも入っていないキーは拒否する。** 片方のrunにしかないキーは、承認済みのarm別スキーマ（loss条件）に従う場合だけ許可し、それ以外は拒否する |
| 再現性の限界 | GPU上ではbit単位で再現しない可能性がある（決定性の設定は実機未確認）。A/Bの差にはrun間の揺らぎが含まれる。seedは1本 |

**parityで検査するキーの区分:**

| 区分 | 対象キー | 規則 |
| --- | --- | --- |
| 学習条件（A/Bで完全一致が必要） | データ（`split_manifest`とmanifestの完全hash、`train_list`・`val_list`とその完全identity hash・content hash、`h5_pattern`、`num_train_files`・`num_val_files`・`num_train_samples`・`num_val_samples`、`label_policy`・`label_policy_diagnostics`）、初期重み（`checkpoint`とその完全hash。両armで一致し、かつ3.1の値`55ec6e6b…438b`と一致すること。`strict_checkpoint`）、モデル（`model`・`num_classes`・`width`・`depth`・`expansion`・`dropout`・`no_global_context`・`pointnext_*`）、入力（`features`・`feature_names`・`feature_dim`・`no_normalize_points`・`num_points`・`sampling_mode`・`frame_window_size`・`exclude_ignore_in_sampling`・`positive_oversample_ratio`・`window_*`・`include_tail_window`）、最適化（`lr`・`weight_decay`・`grad_clip_norm`・`batch_size`・`gradient_accumulation_steps`・`epochs`・`seed`・`augmentation*`・`augmentation_info`）、class weight（`class_weight`・`class_weight_info`・`auto_class_weight_epsilon`・`normalize_auto_class_weight`・`ignore_index`・`label_smoothing`）、実行（`num_workers`・`device`・`cache_data`・`val_every`・`save_every`・`best_metric`等の保存・選択設定）、git revision（両runで同一かつclean）、保存されたepochの集合（両runとも1〜20） | 1つでも異なる、または片方にしかなければ停止 |
| loss条件（arm別スキーマ） | `loss`、`dice_lambda`、`dice_epsilon`、`dice_negative_only`、Composite runの`loss`の定義記述 | **承認済みのarm別スキーマと照合する。** arm Aは`loss=cross_entropy`で、Diceキーを1つも持たないこと。arm Bは`loss=ce_dice`で、Diceキーをすべて持ち、値が5章の固定値（λ＝1.0、ε＝1.0、D0）と完全一致すること。Aにdiceキーがある、Bに必須のDiceキーが欠けている、値が固定値と異なる、のいずれも停止 |
| run内整合（A/B間では比較しない） | `run_provenance.json`の実効config正規化hash、各epoch checkpointの完全hashとepoch、`run_provenance.json`自体の完全hash（評価の`evaluation_provenance.json`が参照する値） | 正常なA/Bでも異なるため、**A/B間の同値比較はしない。** 代わりに各run内で、対応する成果物との整合を検証する。実効config hashは、そのrunの`config.json`から同じ正規化で再計算した値と一致すること。各checkpointの記録hashは実ファイルのSHA-256と一致し、ファイル内のepochが記録と一致すること。評価が参照する`run_provenance.json`のhashは実ファイルと一致すること。不一致は停止 |
| run管理情報（異なってよい） | `output_dir`、launcherの`EXPERIMENT_NAME`・`ARM`、開始・終了時刻、run固有の記録ファイルのパス | 値のA/B比較はしない。ただし各run内で、launcher manifestの`output_dir`と`config.json`の`output_dir`が一致し、`ARM`がloss条件のarmと対応することを確かめる |

**起動コマンドの照合。** launcher manifestの起動コマンドは、文字列の置換では比べない。shellの規則でtoken列へ解析し、環境変数の代入（`KEY=VALUE`）と引数に分けてから、各要素を上の区分に分類する。

- run管理情報の要素（`OUTPUT_DIR`・`EXPERIMENT_NAME`・`EX_DATE`等）は、上表の規則で各run内の整合だけを見る。
- loss条件の要素（loss種別・λ・ε・negative-only規則の環境変数または引数）は、arm別スキーマの承認値と照合する。
- それ以外の要素は、A/Bで値と出現順が完全に一致すること。
- 分類できない要素や重複した要素があれば停止する。

データ・初期重み・モデル・最適化条件のキーを「run管理情報」や「run内整合」へ移して比較から外すことはしない。区分表・arm別スキーマ・コマンド要素の分類はコード内の定数として持つ。未知のキーや要素が追加された場合は、区分表を更新して管理確認を得るまで拒否する。

## 7. 指標と採否規則

### 7.1 指標の定義

| 指標 | 定義 |
| --- | --- |
| 入力 | mean集約後の`prob_femur`で、valid点だけを使う。ignoreは別指標 |
| AP | 既存`average_precision`（同じ値の点をまとめ、Σ Δrecall×precision、補間なし）。**陽性点があれば、陰性がなくても定義される** |
| AUROC | 既存`roc_auc`。陽性・陰性の両方が必要 |
| 同一FPRでのrecall | 既存`recall_at_max_fpr`（FPR≤目標を満たす最も低い観測閾値、同じ値の点はまとめ、閾値以上を陽性とする）。FPR 1/5/10%。**比較側では全点陰性の動作点を明示し、陽性・陰性が両方あるのに制約を満たす観測閾値がない場合はrecall＝0とする。** クラスが欠けたことによる未定義は0に置き換えない。既存関数の同値性検証と、この追加仕様のテストは分けて記録する |
| paired | 動画別ΔAP（B−A）の中央値と、勝ち・負け・同値の数。対象はGT側の条件（GT陽性あり）で両armに共通にする。未定義件数とpairedの分母を共有集計に含める |
| TP0 | GT陽性が1点以上ある動画のうち、閾値0.5（argmax、同値はbackground）でTPが0の動画数 |
| ECE | pooled、valid点のpositive確率、等幅15 bin。bin k（k＝0〜13）は左閉右開の区間[k/15, (k+1)/15)、最終bin（k＝14）は右端を含む[14/15, 1]。境界の比較はfloat64で行い、[0,1]の外の確率があれば停止する。空binの寄与は0、bin内の点数で重み付け。補助診断とし、ECE単独で採否を決めない |
| その他 | 閾値0.5のF1・IoU・recall・FPR、windowと集約後の差、ignore上のpositive率、sanity3別表、幾何の副次診断（4.4） |

### 7.2 採否規則

**改善条件（固定epochごとに判定）:**

- AP差（B−A）≥+0.005
- FPR 1/5/10%のうち2水準以上で、recall差≥+1.0 percentage point
- 動画別ΔAPの中央値>0、かつ評価可能な動画の過半でBが勝つ

**採用の条件（すべて満たすときDiceを採用）:**

1. 固定epoch {5,10,20}のうち2つ以上で、改善条件を満たす。
2. 改善条件を満たさない残りのepochで、AP差>−0.005。
3. **TP0が増えないことと、幾何の非悪化を、3 epochすべてで満たす。**

**幾何の非悪化（P0）:**

- 許容差は、(c)の動画別絶対相対誤差の中央値の増加≤0.05、frame存在のprecision・recallの低下がそれぞれ≤0.02。
- GT側の評価対象は両armで固定する。長さ誤差の中央値は、両armで定義された同じ動画集合で算出し、母数を記録する。
- **Aで定義されていた動画がBで未定義になった場合は、非悪化を通過させない。** 両armとも未定義の例を0に置き換えない。比較可能な集合が空なら判定不能とする。
- frame存在のprecision・recallは、共通の全対象frameで集計する。

**その他:**

- 補助bestのAP差の符号が逆転しても、自動的に不採用にはしない。主比較とは分けて必ず報告し、解釈上の限界として記録する。
- 必須指標が未定義なら合格扱いせず、判定不能としてCEを維持する。閾値0.5だけの改善は採用の根拠にしない。
- これらの数値は今回の運用上の基準である。統計的有意性を保証するものではない。単一seed、開発用のvalidationという限界を記録する。
- **閾値との比較（報告書14.11の3）:** 表示用に丸める前の計算値に、既定の比較演算（≥、>、≤）をそのまま適用する。表示上の差が閾値と同じでも、内部の計算値で判断する。結果を見てから丸め規則や許容幅を加えることはしない。

## 8. 実施量と実行範囲

**現在の状態（2026-10-06）:** S18-4（報告書14.20）とS18-5（15.13）は完了・管理受入済みで、承認された実行はすべて終えた。以下の表は、S18-4・S18-5で承認・実施した範囲の記録である（実行待ちの項目はない）。実施量の実績は報告書15.5.3・15.9.2・15.10.1、全体報告書9章にある。追加の学習・評価・再実行は、新たな承認なしには行わない。

| 項目 | 上限・内容 |
| --- | --- |
| CPU | 合成テストのみ（S18-1〜S18-3）。実データは読まない |
| 入力確認（S18-4） | 次の順で行う（報告書14.11の4）。(1) 各armのlauncher dry run（list照合、初期重みhash。H5は読まない）と、sanity3のリスト確認（list textだけ。GPU実行より前）。(2) teacher preflight（既存の162件の期待値と比較し、再生成しない）と、4.4の定数の再導出照合（1回）。(3) GPU preflight（次の行）。teacher preflightは、入力確認と各armのGPU preflightの起動に含まれるため当初計3回としたが、契約伝達修正後の再開を14.17で承認し、累計4回で完了した。各起動の検査を維持するための読取りとして認める。train_coreのnegative-only window率は、GPU preflightの報告に、学習windowの内訳（GTあり／negative-only／全ignore）として集計値だけを記録する。validationは使わず、作用範囲の説明用で、D0/D1の変更には使わない |
| GPU preflight（S18-4） | 1回の実施機会に、各arm 2 update（合計4 update／32 microbatch）を実lossで実行する。checkpointは保存しない。window数・update数・peak VRAM・時間・出力容量を測る。arm Bの全群について`N_pre`と`N_obs`の許容条件（5.3）を検査し、`normalizer_rel_diff_max`と一致・不一致の群数を報告する。各armで、validationの最大windowの推論を1回行う。preflightの時間は、点数が最大のwindowで`num_workers=0`の値であり、通常学習の平均時間とはみなさない。S18-5の見積りでは、計測値・推定値・未計測の費用（毎epochのvalidation、公式評価等）を区別し、学習windowのupdate時間だけから総GPU時間を確定したとは報告しない |
| 学習（S18-5） | 2 arm×20 epoch。S18-4の実測で、1 epochは79 update（学習window 630、accumulation 8）。完走時の計画量は合計3,160 update／25,200 microbatch、約0.70 unit。時間の参考見積りと未計測の費用は報告書14.19・14.20を参照する。学習時間の見積りは上限保証ではなく、毎epochのvalidationと公式評価の費用を含まない |
| 公式評価（S18-5） | 各arm最大4 checkpoint（固定3＋補助best。重複すれば省く）。現行の`evaluate_stage5.py`は1回の起動でsanity3とvalidation18を処理するため、起動は各arm最大4回。checkpoint数・対象集合・起動回数を分けて記録する |
| 幾何の副次診断 | 各armの評価対象checkpointについてCPUで行う |

量を使い切るための追加runは行わない。再実行が必要なら報告して承認を得る。

**実機の出力の共有（報告書14.11の4）:** launcherの標準出力にはパスが含まれる。共有するのは、許可された件数・真偽値・計測値と、検査済みの共有JSONに限る。標準出力全体を共有可能とは扱わない。privateな報告書からの転記も、許可された項目に限る。

## 9. 実装・検証ステップと状態

| ステップ | 内容 | 状態 |
| --- | --- | --- |
| S18-0 | 読解、コード監査、仕様・計画・判断依頼の初回報告、管理回答 | **完了**（報告書1〜8章、D-042） |
| S18-1 | 評価器の再利用改修（用途別の許可集合、来歴、生成時coverage、threshold-free関数の複製、S5-17評価器のプロファイル化、共有スキーマ表） | **実装済み、実機で合成テスト合格**（報告書12章。S18-1〜S18-3をまとめて完了報告する） |
| S18-2 | CompositeLoss（`ce_dice`、D0固定、D1はテスト用）、trainerへの接続（先読み蓄積、非有限値での停止、history、`run_provenance.json`、用途別guard） | **管理受入済み（報告書13.18）。実装・合成検証完了。trainer 136件・CompositeLoss 63件・記載された回帰テストはすべて合格** |
| S18-3 | T案の集約とAPによるbest記録・TP0停止、S5-18 launcher・manifest writer、`check_stage5_s5_18_parity.py`、`compare_stage5_s5_18_arms.py` | **管理受入済み（報告書14.15）。T案照合ツールと補修・追加実装も受入済み（14.30）** |
| S18-4 | 実機入力確認・GPU preflight | **全手順合格（報告書14.16・14.18。GPU preflightは14.17による再開後に合格）。管理受入済み（14.20）** |
| S18-5 | A/B学習と固定評価 | **完了・管理受入済み（報告書15.13）。** A（再起動後）とBが同じ固定revisionで正常に完走、parity合格、公式評価7起動、T案照合合格、幾何診断7件、比較CLIの判定は`keep_ce`（15.3〜15.12） |
| S18-6 | paired結果、採否、限界、S5-19のbase loss、記録同期 | **成果物を作成し、報告書15.15の修正依頼（文書整合5点、結論の表現）に対応した（15.16）。** [全体報告書](stage5_s5_18_summary_report.md)、共有JSONの写し（`research/stage5/s5-18/`）、全体管理記録・評価レポート・索引への同期。**最終受入・クローズ済み（2026-10-07、報告書15.17）** |

S18-1〜S18-3はまとめて実装・合成検証し、小さな修正ごとの管理承認は要しない。

## 10. 検証と報告の要件

S18-1〜S18-3の完了報告では、次の項目を確認する。

- CE互換性: CE-onlyで、パラメータ・optimizer状態・既存historyが、凍結した現行実装と完全一致すること。batch取得順序とRNGの消費も確かめる。
- Dice: 有限値、確率の境界、極端なlogits、FP増加時のlossと勾配の向き、有限差分との整合、GT陽性1点などの疎な例、D1飽和の解析との一致。
- 蓄積: 群の目的関数から直接計算した勾配との照合（5.3の許容差）。`N_pre`と`N_obs`の許容条件と、超過時にstep前に停止すること（不一致を意図的に注入したケースで確かめる）。端数群、全ignore群、negative-only群、点数の異なるwindowの混在。
- history: 5.4の空集合の扱い（null・件数・停止）。
- parity: 正常なA/B（loss条件とrun管理情報・run内整合の値だけが異なる2 run）を通すこと。拒否すべきケースとして次を確かめる。Bの必須Diceキーの欠落、AのDiceキーの存在、loss条件の値が固定値と異なる、未分類のキー、スキーマ外の片側キー、学習条件の差分（初期重みhashを含む）、起動コマンドのloss以外の引数の差、分類できない・重複したコマンド要素、run内整合の不一致（config hash・checkpoint hash・epoch）。
- ECE: bin境界上の値（k/15ちょうど、1.0）が規則どおりのbinに入ること。
- 学習中と公式評価の集約一致。
- 未定義の扱い（AP・AUROC・FPR recall・paired・幾何）。
- 用途別の封印guard（開く前の拒否）、生成時coverage、共有JSONの必須項目検査（S5-17で補完した4項目を含む）と出力境界。

合成テストが環境不足で実行できない場合は、未実行として報告し、実行済みとして扱わない。実機用のコマンドを提示する。コミットはユーザーが行う。
