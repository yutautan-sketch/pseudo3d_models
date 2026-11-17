# S5-19 学習高速化の調査（静的調査）

| 項目 | 内容 |
| --- | --- |
| 作成日 | 2026-11-10 JST（段階IIの実行中に作成） |
| 版 | 12（報告書§317〜§318を同期：memo計画は版3、P1（実装とCPU検査）の着手が承認された）。版11（報告書§315〜§316を同期：memo計画は版2（MB-R1〜R4）、Policy I-7aを追加。状態を更新）。版10（報告書§313を同期：合成測定の受入、B採用、§10へ採用の記録を追加、§9.6に解釈の範囲と共有ログのpathの扱いを追記）。版9（§9の合成測定の結果を§9.6に追加（報告書§312））。版8（報告書§311（SP2-R1〜R4の受入、小試行1回と条件付きの本測定1回の承認、ログの排他作成のコマンド）を同期。§9.5の末尾と状態を更新。scriptは版3のまま）。版7（報告書§308のSP2-R1〜R4を本体の実装チャットが反映した（報告書§309）。§9.5に版3のscriptの変更点と、ユーザーが実行するコマンドを書き、状態と§12を更新）。版6（報告書§305のSP-R1〜R5を本体の実装チャットがscript案に反映し、外側の実行手順`stage5_s5_19_speed_probe_run.sh`とCPU検査`stage5_s5_19_speed_probe_test.py`を加えた（報告書§306）。§9.5を追加し、§9.3の実行コマンドを§9.5に置き換え、§9.4・§12・状態を更新）。版5（段階IIの完了後、本体の実装チャットが`docs/stage5/s5-19/`へ移した（報告書§304）。script案は[`stage5_s5_19_speed_probe.py`](stage5_s5_19_speed_probe.py)に移し、置き場所に合わせてStage5のpathの1行（`parents[2]`→`parents[3]`）とdocstringの2行だけを変えた。§9.3・§12・§14.3と冒頭の状態を更新。内容の判断は変えていない）。版4（本体チャットの確認による指摘4件を反映：script案のopenpointsのimport、memoの再生の終わりの検査とcheckpointのearly stop、§9.3のpython、§9.1の合成の点の並びの注意。§9・§12・§13・§14.2）。版3（Q5の実機の結果`True False highest`を§6.1・§11・§13・§14.2へ追記）。版2：§11にQ1〜Q6のユーザー回答を反映し、本体チャットへの伝達事項を§14に追加。script案の二重wrapの不具合を修正（§12））。版1：初版 |
| 担当 | S5-19学習高速化調査チャット。判断はユーザーと総括管理チャットが行う。本体の実装チャットが段階IIの後に確認・清書し、`docs/stage5/s5-19/`へ移す（Q1） |
| 状態 | **静的調査の報告。§305で静的調査の記録として受入。§9の合成測定を§313で探索的測定として受入。ユーザーがT2-a（座標演算memo）を段階III・IVに採用（B、§313.6〜313.7）。統合仕様・実施計画は[memo計画](stage5_s5_19_s19_9_memo_plan.md)版3（報告書§318。§315・§317の監査を反映、§317でP1の着手を承認）、Policyの補足はI-7a（ユーザー採用・検証待ち）。** 候補の正式採用（全9条件の同等性、実データの短縮率）は、計画の検証の後に判断される |
| 基点のcommit | `694031e`。固定source `75b794d`との差は`Stage5/checks/real_h5/s5_19_real_pins.json`の1件だけ（`git diff --stat`で確認）。読んだ`Stage5/`のコードは固定sourceと同じ内容 |

**読み方：**
- 「コードで確認」：該当する行を読んで確かめたこと。
- 「記録で確認」：共有の報告書・管理書・計画書の記載で確かめたこと。
- 「推測」：コードと記録からの推論で、測っていないこと。
- 「未確認」：確かめていないこと。

「〜倍速くなる」とは書かない。数値は、記録の値か、記録からの算術だけを書く。性能値（AP、loss、F1など）とprivateのpathは書かない。

## 0. 要約

**最も重要な所見（推測。根拠は記録とコード）：** 学習時間の大部分は、checkpointの再計算を含むforwardの、**座標だけに依存する演算**が占めていると考えられる。その演算はFPS、ball query、three_nnである。
- 記録では、checkpointありの時間は、なしの約1.94〜1.98倍だった（R-3）。forward 1.87 sに対してbackwardは0.02 sだった（K0）。
- 実データでも、学習は約2.3秒/window、validation（forwardのみ）は約1.26秒/windowで、比は約1.8である。
- FPSのkernelは、batch 1では1つのblock（1つのSM）だけで逐次ループする。
- これらの演算の出力は**入力のxyzだけで決まり、学習するparameterに依存しない**。

そのため、空きメモリの使い道として最も効きそうなのは、次の2つと考える。
1. checkpointを外す（または規模で切り替える）
2. 座標演算の結果（index）を保持して再計算から外す

後者に必要なメモリは小さく、最大の動画でも約0.2 GiBの見込み（推測）である。

| ID | 候補 | 分類 | 見込み（すべて推測、未計測） | 状態 |
| --- | --- | --- | --- | --- |
| T2-a | checkpointの再計算で、座標演算の出力を再利用する（index memo） | A（forwardの値は同じ。backwardのatomicAddの揺らぎは今と同じ） | 再計算の大部分が座標演算なら、学習時間はcheckpointなしの水準へ近づく可能性。追加メモリは約76 B/点（最大の動画で約0.18 GiB） | 案。測定script案に試作を入れた（未実行） |
| T2-b | M-3：動画の規模でcheckpointを切り替える（Policy I-7で将来案として明記済み） | A（R-3でcheckpointあり／なしの勾配はnoise以内、loss・logitsは完全一致。ただし実行経路が変わる） | 切り替えた動画だけ、時間がおよそ1/1.94〜1/1.98になる（R-3の比を使った場合）。全体の効果は、切り替えた動画が占める時間の割合による（割合は未計算） | Policyの既存の枠。閾値は未定 |
| T2-c | checkpointをすべて外す | A | 同上（全動画）。ただし、最大の動画はpeak約28.4 GiB（R-3）で、余裕10%を満たさない | **現状のデータでは採れない**（R-3の結論と同じ） |
| T1/T6-a | 座標演算のindexをepochをまたいでcacheする（学習・validationとも） | A（値は同じ）。ただし契約の変更（S5-1「全データcacheを追加しない」） | forwardと再計算の両方から座標演算が消える。validationも同様。保存量は約76 B/点（学習1 epoch分で数GB〜十数GBの幅。推測） | 次のstageの候補 |
| T1/T5-a | 1動画の全windowの座標演算を、複数のCUDA streamで先に並行実行する | A | FPSが1 SMしか使わないなら、window間で並列になる余地（推測） | 次のstageの候補 |
| T3 | 次の動画の先読み（thread） | A（順序・RNGへの影響はない見込み）。契約の変更（`num_workers=0`、S5-1） | GPU使用率の平均が約97%なので、GPUの空き時間は多くても数%程度（推測） | 優先度は低い |
| T4-a | bf16／fp16のautocast | B | 座標演算はfp32のままなので、効果は畳み込み等の割合までに限られる（推測） | 優先度は低い |
| T4-b | TF32の扱いの記録（現状の確認） | — | 速度の候補ではない。**cuDNNのTF32はtorchの既定で有効の可能性があり、記録されていない** | 確認を推奨（§6） |
| T5-b | windowのbatch化（padding） | C | FPSを複数blockで並列にできる。ただし、padding点がGroupNormとmax poolingに入る | 次のstageの手法変更として別判断 |
| T6-b | `cudnn.benchmark`、`torch.compile`、CUDA graph、pinned memory、fused AdamW | A〜B | kernelの起動の費用はwindowあたり1 ms程度と見込まれ、効果は小さい（推測） | 推奨しない |
| T7 | 測定の計画 | — | 段階IIの後に、別の承認で、合成入力だけで行う | script案：[`stage5_s5_19_speed_probe.py`](stage5_s5_19_speed_probe.py)（`py_compile`のみ） |

**段階III・IVへの適用について：** 数値的に同じ計算（A）といえるのはT2-a、T2-b、T3である。どれも、固定sourceの変更（T2-a、T3）か、checkpoint方式の契約の変更（T2-b）を伴う。段階IIの完了時に判断する場合の条件と危険は§10にまとめた。採否は判断しない。

## 1. 開始時の確認と作業の範囲

### 1.1 実行したもの（事実）

| 種類 | 内容 |
| --- | --- |
| Git（読取り） | `git status --short`（最初の1回だけ。以後は`--no-optional-locks`付き）、`git log`、`git cat-file`、`git diff --stat 75b794d 694031e -- Stage5/`。最初の`git status`は、`.git`のindexのmtimeを更新した可能性がある（既存のD-17と同じ現象）。作業ツリーは変えていない |
| ファイルの読取り | §1.2のコード、Policy、記録 |
| 構文の確認 | `PYTHONPYCACHEPREFIX=/workspace/.tmp/s519_static_compile python3 -m py_compile .tmp/s5_19_speed/s5_19_speed_probe.py`（OK） |
| 作成したファイル | `/workspace/.tmp/s5_19_speed/`の下だけ（§12） |

**行っていないこと：** GPU、torchのimport、学習・推論・profile、private（`stage5_private_work`、H5、split list、checkpoint、期待値、privateの生ログ）、`/input`、`/output`、リポジトリ内の作成・編集・削除、`git add`・`commit`・`stash`。段階IIのログと共有sessionは開いていない（必要がなかった）。

### 1.2 読んだ範囲

| 区分 | 対象 |
| --- | --- |
| コード（読了） | `stage5/s519/`の`trainer.py`、`model.py`、`adapter.py`、`context.py`、`loss.py`（後半）、`video_data.py`、`config.py`（前半）、`runtime.py`（`runtime_record`）、`inference.py`。`stage5/models/pointnext_s_segmentor.py`、`norm_layers.py`。`train_stage5_s5_19.py`の330〜486行 |
| コード（一部） | `evaluation.py`（150〜200行）、`stage5/datasets/pseudo3d_pointcloud_dataset.py`（220〜400行）、`presets.py`（名前だけ） |
| OpenPoints（読取りだけ） | `models/backbone/pointnext.py`（1〜470行）、`models/layers/group.py`・`subsample.py`・`upsampling.py`のcustom op、`cpp/pointnet2_batch/src/`の`sampling_gpu.cu`・`ball_query_gpu.cu`・`interpolate_gpu.cu`・`group_points_gpu.cu`・`cuda_utils.h` |
| 記録 | Policy §3、§6、§7.1〜7.5。資源計画版6。報告書§283、§302、§303。静的監査報告書（`references/implementation_return/`）§33.3〜33.6とR-1の節。GPU診断報告書の該当箇所（grep）。J-1ログの環境の行 |
| **読んでいない** | `state.py`、`run_state.py`、`records.py`、`evaluation.py`の残り、`Stage5PointNextDecoder`のpatch、`SegHead`、OpenPointsの`create_convblock*`、GPU診断報告書の本文の大部分 |

**native拡張の来歴：** 実機で読み込まれる`pointnet2_batch_cuda`のbinaryがこのsourceからbuildされたかは、既存の記録でも未確認である（並行作業報告D-01、管理書v1.48の訂正）。§4のkernelの性質は、リポジトリ内のsourceを読んだ結果である。

## 2. 前提となる事実

| 事実 | 値 | 出どころ |
| --- | --- | --- |
| 学習の時間（段階I） | 1439〜1463秒/epoch。630 windowで約2.28〜2.32秒/window | 記録で確認（§283.2〜283.3） |
| validationの時間（段階I、sanityなし） | 約109.3〜109.5秒/epoch。87 windowで約1.26秒/window | 記録で確認（§283.2）。windowあたりは本書の算術 |
| GPUのpeak（段階I） | reserved 6.68〜6.96 GiB、allocated 2.44〜5.43 GiB | 記録で確認（§283.2） |
| GPUの総量 | torchで31.35 GiB（32607 MiB） | 記録で確認（資源計画§1） |
| RAM | 総量約62.4 GiB、空き82.8〜84.3%、RSSのpeak約3.3 GiB | 記録で確認（§283.3） |
| GPU使用率（nvidia-smi） | 逐次の単独runで平均約97.4〜97.6% | 記録で確認（§302.3） |
| CPU使用率 | 16スレッドの全体で約6.7%（逐次） | 記録で確認（§302.3） |
| 動画の規模（R-1） | train_core 144動画・630 window、validation 18動画・87 window。Σ_w N_wは中央値約49万、p90約131万、最大約247万点（M_v＝15）。最大window 189,970点、最小52,266点。平均M_vは4.375 | 記録で確認（静的監査報告書 R-1） |
| R-3（合成点群、計測専用harness） | checkpointありの時間は、なしの約1.94〜1.98倍。L（Σ約247万点）のcheckpointなしのpeak allocatedは28.4 GiB（P1はOOM）。checkpointありのpeak reservedは3.89〜8.12 GiB。勾配の差はcheckpointあり／なしでnoise以内、loss・logitsは完全一致 | 記録で確認（静的監査報告書§33.3〜33.5） |
| K0（S5-18相当の1 window、合成） | forward 1.873 s、backward 0.024 s、step 0.001 s（中央値） | 記録で確認（静的監査報告書§28.2、R-3の1回目） |
| 環境 | torch 2.7.1+cu128、CUDA 12.8、cuDNN 90701、Python 3.11.15、RTX 5090 | 記録で確認（J-1ログ123〜127行、GPU診断報告書） |

**記録からの算術（推測を含む）：** 学習（forward、再計算、backward）とvalidation（forwardのみ）のwindowあたりの比は、約2.3÷1.26≒1.8である。
- 通常のCNNでは、backwardはforwardの約2倍かかる。もしそうなら、checkpointありの学習はforwardの約4倍（forward 1回、再計算1回、backward 2回分）になるはずである。
- 実際の比が約2に近いことは、「forwardの時間の大部分が、backwardを持たない演算で占められている」という見方と整合する。K0の値（backward 0.02 s）も同じ方向である。
- ただし、validationにはCPUでの確率の集約が含まれ、windowの規模の分布も学習とは異なる。内訳は未計測である。

## 3. T2：gradient checkpointing（M-1）【最優先】

### 3.1 現在の実装（コードで確認）

- 学習は`use_checkpoint=True`で固定されている（`Stage5/train_stage5_s5_19.py:396`）。validationは`use_checkpoint=False`かつ`torch.no_grad()`である（`Stage5/stage5/s519/evaluation.py:150`、`:155`）。
- C0は、windowの経路全体（入力→logits）を1つの非reentrantのcheckpointにしている（`Stage5/stage5/s519/model.py:144-145`）。
- C1・C2は、区間A（入力→sourceとtarget）だけをcheckpointにしている（`Stage5/stage5/s519/model.py:158-159`）。tokenizer、context、fusion、区間Bはcheckpointの外で、graphを保持する（`model.py:163-173`）。
- `use_reentrant=False`を指定し、`preserve_rng_state`は既定（True）のままである。

### 3.2 BatchNormのrunning統計の二重更新（§3の疑問）への回答

**結論（コードで確認）：二重更新は起こらない。** 理由は次のとおり。
1. **BatchNormは構成時に禁止されている。** `check_construction`は`nn.modules.batchnorm._BatchNorm`があると停止する（`Stage5/stage5/s519/adapter.py:272-273`）。normは`Stage5GroupNorm`（8 group、affine）でなければならない（`adapter.py:274-277`）。`BACKBONE_KWARGS`は`pointnext_norm="groupnorm"`である（`model.py:55-56`）。
2. **それ以外のnormも、running統計を持たない。** C1・C2のtokenizerとC2 blockはLayerNormである（`Stage5/stage5/s519/context.py:45`、`:115`、`:119`）。GroupNorm・LayerNormにはbufferがない。
3. **乱数を引く演算もない。** dropoutは構成時に禁止されている（`adapter.py:270-271`）。MHAは`dropout=0.0`である（`context.py:110`）。FPSは毎回index 0から始まる決定的なkernelである（`sampling_gpu.cu`の`old = 0`）。samplerは既定の`'fps'`で、`random_sample`は使われない（`pointnext.py:135-138`。encoderのconfigに`sampler`の指定はない）。

したがって、checkpointを外しても、再計算の有無でbufferや乱数の状態が変わることはない。**この点では、checkpointの有無は「同じ計算」の範囲に入る。** 残る差は、backwardの`atomicAdd`による加算順の揺らぎ（Policy §7.2）だけである。これはcheckpointの有無によらず、今も存在する。R-3の記録（あり／なしの勾配差がnoise以内、loss・logitsは完全一致）とも整合する。

### 3.3 再計算の費用の見込み

- 記録：R-3では、checkpointありの時間はなしの1.94〜1.98倍だった。MED・P90・Lの3規模とC0・P1・P2で、ほぼ一定である。
- 推測：再計算は「forward 1回分」をそのまま足す。forwardがほとんどを占めるので、時間はほぼ2倍になる。**forwardの大部分は座標演算（§4）と考えられるが、内訳は未計測である。**

### 3.4 checkpointを外した場合のpeakメモリの見込み

| 規模（Σ_w N_w） | checkpointなしの見込み | 出どころ |
| --- | --- | --- |
| 中央値 約49万点 | 約5.5 GiB | 記録（管理書§9の理論概算。中央値〜p90で約5.5〜14.8 GiB） |
| p90 約131万点 | 約14.8 GiB | 同上 |
| 最大 約247万点（M_v＝15） | 約27.1〜29.1 GiB（理論）。R-3の合成Lでpeak allocated 28.4 GiB、余裕0.24 GiB。P1はOOM | 記録（R-3） |

- 1点あたり約12 KB（R-3のLで28.4 GiB÷約247万点≒12.3 KB/点）。K＝2では1本目のgraphを解放してから2本目へ進むので、peakは1動画で決まる（R-3の記録）。
- 必要な余裕は、総量の10%（約3.14 GiB）＋allocator外の約1.0 GiBである（Policy §7.3.2の容量C、R-3）。
- 推測：checkpointなしで安全に回せるのは、Σ_w N_wが概ね150万〜200万点までの動画になる見込みである。p90（約131万点）はその内側に入る。最大の動画は入らない。**閾値は、C1・C2の各位置と実データの断片化で変わるので、実測（§9）で決める必要がある。**

### 3.5 候補

**T2-c：checkpointをすべて外す。** 最大の動画が容量に収まらない（R-3）。現状のデータでは採れない。

**T2-b：M-3（規模による切り替え）。**
- Policy §7.1 I-7と§7.4.4は、M-3を「総GPU時間が予算を圧迫する場合に検討する将来案」として既に定めている。条件も列挙されている。
  - 事前に固定した切替規則（Σ N_wだけでなく、window数、最大window点数、構造による容量差も確認）
  - 同じ動画には全armで同じ判断
  - 全9条件での安全余裕、勾配の一致、境界付近の確認
  - 短縮効果と検証費用の見積り
  - 版の記録
  - M-1の比較へ無記録で混ぜない
- 効果（推測）：切り替えた動画は、時間がおよそ1/1.94〜1/1.98になる（R-3の比を使った場合）。全体の効果は、切り替えた動画の時間の割合で決まる。FPSの費用はwindowの点数の2乗に近い（§4.2）ので、点数の多い動画ほど時間を多く占める。そのため、「動画数で90%」は「時間で90%」を意味しない。**割合はR-1の動画別の分布（共有記録は分位点だけ）と実測から計算する必要がある。**
- 危険：
  - 動画によって実行経路が変わる。
  - OOMの境界付近では、同じ条件でも通る回と通らない回がある（R-3のL P1の記録）。
  - 実行中のOOMを契機にした切り替えは、Policyで禁止されている。

**T2-a：checkpointの再計算で、座標演算の出力を再利用する（index memo）。**
- 内容：checkpointの区間内で呼ばれる次の出力を、最初のforwardで保持する。再計算ではそれを返す。
  - FPS（`SetAbstraction.sample_fn`）
  - ball query（`group.ball_query`）
  - three_nn（`upsampling.three_nn`）

  特徴量に依存する演算は、今までどおり再計算する。対象は`grouping_operation`による特徴の取り出し、conv、GroupNorm、ReLU、max、`three_interpolate`である。
- 「同じ計算」といえる根拠（コードで確認）：
  - 座標の列`p`は入力の`points`と、それをFPSのindexで`gather`したものだけである（`pointnext.py:146-147`、`:169`）。学習するparameterに依存しない。
  - ball queryとthree_nnの入力も、この座標だけである（`group.py`の`QueryAndGroup.forward`、`upsampling.py`の`three_interpolation`）。
  - 3つのkernelはいずれも決定的である。FPSはindex 0から始め、`atomicAdd`を使わない。ball queryとthree_nnは、各threadが固定の順にループする（`ball_query_gpu.cu:35`、`interpolate_gpu.cu:39`）。
  - そのため、再計算で得られるはずの値と、保持した値は同じになる（推測。script案の`memo_verify`で`torch.equal`を確かめる）。
- 追加メモリ（推測、算術）：1 windowの点数をNとする。合計は約76 B×Nで、最大の動画（約247万点）でも約0.18 GiBである。M-1のpeak（実データで約7 GiB）に対して小さい。

| 演算 | 1 windowあたりの量 |
| --- | --- |
| FPSのindex | 4 B×N×(1/4＋1/16＋1/64＋1/256) ≒ 1.3 B×N |
| ball queryのindex（各SAで点数×32） | 128 B×0.332N ≒ 42.5 B×N |
| three_nnの距離とindex（各FPの未知点×3×2） | 24 B×1.328N ≒ 31.9 B×N |

- 効果（推測）：もしforwardの大部分が座標演算なら、checkpointありの学習時間は、checkpointなしの水準（R-3で約1/2）へ近づく。M-1のメモリの性質は保たれる。**座標演算の割合は未計測で、効果は§9で測るまで分からない。**
- 前提と危険：
  - 実装は、`torch.utils.checkpoint.checkpoint`の`context_fn`（torch 2.1以降、非reentrantのみ）で、forward用と再計算用の文脈を分ける。
  - OpenPointsの関数を差し替えるので、Policy I-1「OpenPoints本体は変更しない」との関係を整理する必要がある。ファイルは変えず、実行時に属性を置き換える形でも、差し替えであることは記録する。
  - 再計算で呼ばれる順が最初のforwardと同じことが前提である。順の不一致は、script案では例外にしている。
  - 本番に入れるとsourceが変わる。pins、V0〜V2の該当検証（勾配のG-R・G-P、容量）、A-CMPのやり直しが要る。
- 必要な検証：
  - (1) memoの値が再計算の値とbitwiseで一致すること（`memo_verify`）
  - (2) loss・logitsが完全一致し、勾配の差が逐次同士のnoiseの範囲にあること
  - (3) 全9条件のpeakメモリ
  - (4) 時間

### 3.6 Policyでの位置付け（なぜM-1に固定したか）

- 記録で確認（Policy §7.1 I-7、管理書§9.29〜9.30）：R-3の2回目で、最大規模Lではcheckpointなしが、P1でOOM、C0とP2で余裕不足（0.24、0.09 GiB）になった。checkpointありでは、全条件で余裕22〜27 GiBがあり、勾配も閾値以内で一致した。そこで、全9条件・全動画で共通のM-1を採用した（2026-10-18）。
- 時間の負担（約2倍）は採用時に既知だった。M-3は「学習回数が増えて総GPU時間が予算を圧迫する場合」の将来案とされた。
- T2-aは、PolicyにまだないI-7の変形（区間は同じで、再計算の中身を減らす）にあたる。採るなら、I-7の追記が必要になる。

## 4. T1：時間の内訳の仮説

### 4.1 1 windowのforwardで呼ばれる演算（コードで確認）

構成は`blocks=[1,1,1,1,1]`、`strides=[1,4,4,4,4]`、`sa_layers=2`、`nsample=32`、`radius=0.1`（段ごとに2倍）である（`Stage5/stage5/models/pointnext_s_segmentor.py:65-91`、`Stage5/stage5/s519/model.py:45-57`）。InvResMLPはない。

| 段 | 点数 | 主な演算 |
| --- | --- | --- |
| stem | N | 1×1 conv（`is_head`。groupingなし） |
| SA1〜SA4 | N→N/4→N/16→N/64→N/256 | **FPS**（custom、`pointnet2_batch_cuda`）、`torch.gather`（座標と特徴）、**ball query**（custom）、**grouping**×2（custom：座標と特徴）、差・除算、1×1 Conv2d＋GroupNorm＋ReLU×2（`[1,C,npoint,32]`）、max pooling、skipconv（1×1 Conv1d）、加算・ReLU |
| FP1〜FP4 | N/64→…→N | **three_nn**（custom）、sqrt・逆数・和、**three_interpolate**（custom）、cat、1×1 Conv1d＋GroupNorm＋ReLU×2 |
| head | N | SegHead（conv） |

custom opは5種である。FPS、ball query、three_nnは**座標だけに依存し、backwardを持たない**（`backward`は`None`を返す：`subsample.py:101-102`、`group.py:199-200`、`upsampling.py:36-37`）。groupingとthree_interpolateは特徴に作用し、backwardでfloat32の`atomicAdd`を使う。

### 4.2 kernelの並列度（コードで確認）と時間への含意（推測）

| kernel | 起動の形 | 処理量 | 並列度 |
| --- | --- | --- | --- |
| FPS | `<<<b, n_threads>>>`、b＝batch数＝1、n_threadsは最大1024（`sampling_gpu.cu:230-252`、`cuda_utils.h:6-13`） | npoint回の逐次ループ（`sampling_gpu.cu:125`）。毎回、全N点の距離の更新と、block内のreduction（`__syncthreads`を約10回）を行う。SA1ではnpoint＝N/4で、処理量はN²/4に比例する | **1 block＝1 SMだけ。** RTX 5090の多数のSMのうち1つしか使わない |
| ball query | grid `(⌈npoint/256⌉, b)` | 各問い合わせ点が、点の列を先頭から走査し、半径内の32点が見つかると止まる（`ball_query_gpu.cu:35-49`）。最悪でnpoint×N | 問い合わせ点ごとに並列 |
| three_nn | grid `(⌈n/256⌉, b)` | 各未知点が既知点の全体を走査する（`interpolate_gpu.cu:39`、打ち切りなし）。FP4ではN×N/4 | 未知点ごとに並列 |
| grouping・three_interpolate・gather | grid `(⌈…/256⌉, C, b)` | 要素ごと | 十分に並列 |

**仮説（推測。未計測）：** FPS（特にSA1）は、点数の2乗に比例する処理を1つのSMで逐次に行う。windowの点数が5万〜19万点と大きいので、forwardの時間の大部分を占めている可能性が高い。以下はこの仮説と整合する。
- K0のforward 1.87 s・backward 0.02 s（記録）
- R-3の約2倍（記録）
- 学習とvalidationのwindowあたりの比が約1.8（§2の算術）
- 静的監査報告書（記録）も「FPSが主因と考えられるが内訳は未計測」としている

ball queryとthree_nnも点数の2乗に比例しうるが、多くのSMで並列に動くので、FPSよりは小さいと見込む（推測）。

**nvidia-smiの使用率との関係：** nvidia-smiの使用率は、何らかのkernelが動いていた時間の割合である。SMの占有率ではない。1 blockだけのFPSが動いている間も、使用率は100%と数えられる。したがって、「平均約97%」は「GPUの演算資源をほぼ使い切っている」ことを意味しない（§303.2の立場と同じく、内訳は未特定）。

**P1との関係（§303.2の立場を維持）：** 本書は、P1で2並列が速くならなかった原因を特定しない。別processのkernelは、MPSなどがなければ時分割で実行されるのが一般的である。そのため、「各kernelがGPUの一部しか使わない」場合でも、2 processの並列で速くならない、ということはありうる。つまり、P1の結果は本仮説を否定も支持もしない（推測）。

### 4.3 kernelの起動の費用

forwardのkernelは、1 windowで概ね100〜200個程度と見込む（4つのSA、4つのFP、stem、headの演算の数え上げからの概算。推測）。仮に1個あたり10 µsとしても、1 windowで数ms以内で、約2.3秒/windowの1%未満である。**「windowごとの小さなkernelの起動が支配的」という可能性は低い（推測）。** windowごとに入力の検査で`bool(torch.isfinite(...).all())`の同期がある（`adapter.py:72`、`loss.py`の`window_loss_terms`）が、これもwindowあたり数回で、同じく小さい。

### 4.4 1動画のwindow数と点数（記録から）

- train_core：144動画・630 window（平均4.375 window/動画、最大15）。windowの点数は52,266〜189,970。
- validation：18動画・87 window（最大window 177,163点）。
- windowは16 frame・stride 8・tailあり（`Stage5/stage5/s519/video_data.py:28-30`）で、点の間引きはしない（`num_points=None`、`video_data.py:290-292`）。各点はほぼ2つのwindowに入る（Σ_w N_w ≤ 2·N_video。R-1では最大1.9175）。

## 5. T3：データの読込み

### 5.1 現在の実装（コードで確認）

- `load_video`は、学習ループの中で動画ごとに同期して呼ばれる（`Stage5/stage5/s519/trainer.py:136`）。
- 1動画のM個のwindowそれぞれについて`dataset[sample_index]`を呼ぶ（`video_data.py:255-256`）。
- `cache_data=False`（`video_data.py:300`）なので、**各windowの取得のたびに、動画全体のH5を読み直す**（`pseudo3d_pointcloud_dataset.py:228-235`）。その後、label policy、動画全体の特徴の作成、動画全体のxyzの正規化を行ってから、windowの点を切り出す（同`:343-395`）。つまり、1動画でM回、動画全体の読込みと前処理をしている。
- window mode（`window is not None`）では乱数を使わない（`_rng_for_index`はwindowなしのときだけ使われる：同`:351-358`）。augmentationは`none`である（`video_data.py:302`）。
- GPUへの転送は`non_blocking=True`だが、元のtensorはpinされていないので、実質は同期のコピーである（`trainer.py:97-99`）。1 windowで約20万点×5 floatの規模（数MB）であり、小さい（推測）。

### 5.2 効果の上限（推測）

GPU使用率の平均が約97%なので、GPUにkernelがない時間は多くても数%程度である。入力待ちをすべて隠せても、その分しか短くならない（数%、1 epochで数十秒程度）。ただし、nvidia-smiの観測は間引きの標本なので、厳密な上限ではない。

### 5.3 先読みの設計案と影響

| 案 | 内容 | 順序・RNG・記録への影響 | 分類・Policy |
| --- | --- | --- | --- |
| 3-a：1 threadで次の動画を先読み | sampler順の次の動画の`load_video`を、現在の動画の計算中に別threadで行う。結果は順に受け取る | sampler順は変わらない。window modeで乱数を使わないので、乱数系列も変わらない。CPU tensorの値も同じ。追加のRAMは1動画分（数百MB程度、推測）。h5pyはglobal lockを持つので、1 threadなら競合は小さい | A。ただし、Policy §7.4.1／S5-1「動画の先読み…を追加しない」と`num_workers=0`の契約（学習契約に含まれ、resumeでの変更は不可：Policy §7.2.5）の変更が要る |
| 3-b：動画内でH5を1回だけ読む | 同じ動画のwindowで、読込み・前処理の結果を再利用する | 値は同じ（推測。各windowは同じ配列から切り出している） | A。Policy I-5「動画単位のI/O最適化は初回基準に含めない」の変更。Datasetの変更を伴うので、S5-19では不可 |
| 3-c：DataLoader（workerあり） | 別processで読み込む | worker数で記録が変わる。乱数の扱い（window modeでは不使用）を再確認する必要がある | A。`num_workers`の契約の変更 |

**優先度：** 効果の上限が小さいので低い。次のstageで、T2・T1の候補と同時に入れる場合に検討する。

## 6. T4：精度

### 6.1 現状（コードと記録で確認、既定値は推測を含む）

- 学習契約は`precision: {dtype: float32, amp: false}`（`Stage5/stage5/s519/config.py:60`）。parameterはfloat32であることが構成時に検査される（`adapter.py:291-293`）。入力もfloat32であることが検査される（`adapter.py:68-69`）。
- **TF32の設定は、コードのどこにもない**（`Stage5/stage5/s519/`と`train_stage5_s5_19.py`をgrepした：`allow_tf32`、`set_float32_matmul_precision`、`cudnn.benchmark`、`deterministic`はいずれも0件）。したがって、torchの既定のままである。
- 実機の既定値（**記録で確認**：2026-11-11にユーザーが実機で実行。Q5）は次のとおり。
  - `torch.backends.cuda.matmul.allow_tf32=False`（Linear、MHAなどのmatmulはFP32）
  - `torch.backends.cudnn.allow_tf32=True`（cuDNNの畳み込みはTF32を使ってよい）
  - `torch.get_float32_matmul_precision()`は`highest`
- 学習processでもこの既定値のままと判断した（コードで確認）。OpenPointsの`openpoints/utils/random.py:6-16`の`set_random_seed`は`cudnn.benchmark`等を変更する。しかし、S5-19の経路（`Stage5/stage5/`、`train_stage5_s5_19.py`）からは呼ばれていない（grepで確認）。
- PointNeXtの1×1 Conv1d／Conv2dはcuDNNの畳み込みとして実行されうる。したがって、**現在の「float32」の契約の下でも、畳み込みはTF32で計算されている可能性が高い。** 実際にTF32のkernelが選ばれているかは未確認である（profileで確かめられる）。これは速度の候補ではなく、記録の明確さの問題である。S5-19の正式runは全条件で同じ設定なので、比較の前提は崩れない。
- `runtime_record`は、torch、CUDA、cuDNNの版を記録するが、TF32のflagは記録しない（`Stage5/stage5/s519/runtime.py:204-218`）。
- **推奨（判断事項Q5）：** 実機で、GPUを使わずにflagだけを確かめる。torchのimportだけで、GPUの計算はしない。段階IIの実行には影響しない見込みだが、実行中に行うかはユーザーの判断に委ねる。

```bash
python -c "import torch; print(torch.__version__, torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())"
```

  **結果（2026-11-11、ユーザーが実機で実行）：** `2.7.1+cu128 True False highest`。予想どおりの既定値だった。

  次のstageで、runtime_recordへこれらのflagを加える（Q5。S5-19の正式runの記録は変えない）。

### 6.2 bf16／fp16のautocast（分類B）

- custom opとの関係（コードで確認）：
  - `GroupingOperation`と`ThreeInterpolate`は`@torch.cuda.amp.custom_fwd(cast_inputs=torch.float32)`付きである（`group.py:79`、`upsampling.py:46`）。autocastの下では入力をfloat32へ戻し、出力もfloat32（`torch.cuda.FloatTensor`）になる。
  - FPS、ball query、three_nnは座標（float32の入力）だけを受けるので、autocastの影響を受けない。
  - `torch.cuda.amp.custom_fwd`はtorch 2.4以降で非推奨の警告が出る書き方だが、動作はする（推測）。
- 効果（推測）：座標演算が支配的なら、autocastで速くなるのは畳み込み・GroupNorm等の割合だけで、効果は小さい。fp16の境界でcastも増える。
- Policyとの関係：Policy §3.5「Float32、AMPなし」。§3.4の項目7・9は、AMPを採るときのunscale後のclip、overflowのskipの規則を「採用時に別途決定」としている。次のstageの別判断になる。
- 危険：loss（重み付きCE、reduction sum）、Z_Gでの割り算、norm 10のclipは、fp32で行う必要がある。勾配の大きさが変わると、clipにかかる頻度が変わりうる。

### 6.3 TF32をmatmulでも有効にする（分類B）

C2のMHA・FFN・tokenizerはtoken数が小さく（1動画で最大15 token）、時間への寄与は小さい（推測）。効果は見込めない。

## 7. T5：windowのbatch化、複数動画の同時処理

| 案 | 内容 | 影響（コードで確認／推測） | 分類 |
| --- | --- | --- | --- |
| 5-a：同じNのwindowをbatchにする | paddingなしでbatchにする | GroupNormはsampleごとの正規化なので、batchにしても統計は変わらない（コードで確認：`nn.GroupNorm`）。FPSはb個のblockで並列になる。ただし、実データのwindowの点数はほぼすべて異なる（`num_points=None`）ので、適用できる組はほとんどない（推測） | A。ただし実質的に使えない |
| 5-b：paddingしてbatchにする | 点を複製するか、無効点を足す | padding点が、FPS（選ばれる）、ball query（近傍に入る）、GroupNormの統計、max pooling、three_nnに入る。Policy §3.5は「Padding-aware backbone改修、固定Nへの点削減・複製は初回基準に含めない」としている | **C** |
| 5-c：1動画の全windowの座標演算をCUDA streamで並行に先行実行する | 座標演算はxyzだけで決まるので、forwardの前に全windowのFPS・ball query・three_nnを複数のstreamで実行し、結果をT2-aのmemoとして渡す | kernelも入力も同じなので値は同じ（推測）。FPSが1 SMしか使わないなら、window間で重ねられる（推測）。メモリは約76 B/点（§3.5） | A。sourceの変更。次のstage |
| 5-d：更新groupの2動画を同時に処理する | K＝2の2動画を並行にforwardする | peakは2動画分になる。勾配の加算順が変わる。I-6（動画ごとにbackwardしてgraphを解放）の順序の契約が変わる。context（C1のMean、C2のMHA）は動画ごとに独立なので、混ざらない（コードで確認：`_forward_video_context`は1動画のtokenだけを使う） | A（演算順）だが、I-6の契約の変更 |
| 5-e：複数動画のwindowを1つのcontext集合にまとめる | — | Policy §6.1「複数動画のwindowをまとめた共有Attention集合を作らない」に反する | C（不可） |

C1のMean ContextとC2のMHAは、自己windowを含め、同じ動画のtokenだけを使う（`context.py:73-76`、`:121-134`）。5-a〜5-dのどれも、このcontextの範囲を変えない。5-bだけは、padding点がtokenのpooling（mean／max）に入るので、existence maskの扱い（I-3）を変える必要がある。

## 8. T6：その他

| 候補 | 見込み（推測） | 分類・注意 |
| --- | --- | --- |
| `cudnn.benchmark=True` | windowごとにNが異なり、新しいshapeのたびにalgorithmを探索する。各runの1 epoch目は遅くなりうる。畳み込みの割合が小さければ、効果も小さい。algorithmが変わると数値も変わる | B。推奨しない |
| `torch.compile` | custom opが`autograd.Function`の中からpybindを直接呼ぶので、graphが分断される。shapeも可変。座標演算は高速化されない | B（融合で演算順が変わる）。推奨しない |
| CUDA graph | shapeが可変で、windowごとにhostとの同期がある（`isfinite`の検査）。適用できない | — |
| pinned memory、`non_blocking` | 転送は1 windowで数MBで、小さい | A。効果は小さい |
| AdamWの`fused=True` | 更新は1 epochで72回。parameterも少ない（S5-18でcheckpoint約9.6 MB）。optimizerの時間は小さい（K0のstepは0.001 s：記録）。契約は`foreach: None`、`fused: None`（`config.py:57-59`） | B（fusedは演算が変わる）。効果は小さい |
| validationの経路（約110秒/epoch） | forwardはcheckpointなし、`no_grad`（コードで確認）。時間の大部分は学習と同じくforwardの座標演算と考えられる（推測）。改善の手段は、T1/T6-a（epochをまたぐindexのcache。validationの87 windowは毎epoch同じ）と5-cである。確率の集約はCPUのnumpyで、windowごとに`.cpu()`がある（`evaluation.py`の`predict_video`）が、比率は未計測 | A（cacheの場合は契約の変更） |
| FPSのkernelを高速なものに替える | 多blockのFPSや別の実装は、同点のときの選び方が違うと、選ばれる点が変わる | B〜C（選ばれる点が変われば、入力のsamplingが変わる）。次のstageの別判断 |

### 8.1 T1/T6-a：座標演算のindexをepochをまたいでcacheする

- 根拠（コードで確認）：augmentationなし、`normalize_points`は動画単位で決定的、windowは固定である。したがって、各windowの座標と座標演算の結果は、全epoch・全arm・全seedで同じになる（推測。値の一致は`memo_verify`と同じ方法で確かめられる）。
- 量（推測、算術）：約76 B/点。学習の1 epoch分のΣN_wは、動画数144×（中央値約49万〜p90約131万）の範囲から、約0.7億〜1.9億点の間と見込む。これに約76 B/点を掛けると、約5〜14 GB程度になる（R-1の動画別の合計は共有記録にないので幅で示す）。validationは約720万元点×2以下なので、約1.1 GB以下である。GPUの空き（約24 GiB）にもRAMの空き（約50 GiB）にも収まりうる。
- 効果（推測）：forwardと再計算の両方、validationからも、座標演算が消える。T2-aよりさらに効く可能性がある。
- 危険：
  - 新しいstateの管理になる。cacheと入力の対応をhashで照合する必要がある。
  - Policy S5-1「全データcacheを追加しない」の変更になる。
  - **次のstageの候補で、段階III・IVには適さない**（変更が大きい）。

## 9. T7：測定の計画（段階IIの後、別の承認で）

### 9.1 方針

- **入力：** 合成入力だけを使う（privateを読まない）。点数は、R-1の分布に合わせて、52,266／約12万／約16.5万／189,970点のwindowと、Σ_w N_wが中央値（約49万）、p90（約131万）、最大（約247万、15 window）に近い動画とする。
- **model：** `build_initial_model(preset, 42)`で作る。初期artifactは読まない（時間とメモリは重みの値によらないと見込む。数値の差の対照は同じ初期値どうしで比べる）。
- **合成の時間の使い方：** 合成の点の並びは空間的にランダムである。実データ（frameの順）とは、ball queryの走査の長さなどが異なり得る。そのため、**合成で測った時間は、modeの間の比較（比）にだけ使い、実データの時間の見込みとしては使わない。**
- **実データでの確認：** 承認を受けた限定の実データでの確認は、合成で候補が有望だった場合に、別に計画する。
- **実行の条件：** 正式runと同時に実行しない。script案は、他のGPU processがあると起動を拒む。

### 9.2 何を測るか

| 区分 | 内容 | 指標 |
| --- | --- | --- |
| micro | FPS（N→N/4）、ball query（r＝0.1、k＝32）、three_nn（N←N/4）を、各点数で単独に実行 | CUDA eventで測った時間（中央値） |
| step | 1動画のstep（forward_video→動画loss→backward）。mode：`m1`（本番の経路）、`memo_verify`、`memo`、`none`（メモリの見込みが予算を超える動画は飛ばす） | forwardとbackwardの時間、peak allocated／reserved、memoの件数とbytes、memoと再計算の不一致の数 |
| control | 同じ初期値・同じ入力で`m1`を2回 → 勾配の相対L2差（逐次同士の対照、1 step）。`memo`・`none`と`m1`の差 | 相対L2差。loss（`s_value`）の一致 |
| profile | `m1`の1 stepを`torch.profiler`で測る | 演算別のCUDA時間（上位40）。custom opと通常の演算の比率 |
| 記録 | torch、cuDNN、TF32の各flag、`cudnn.benchmark`・`deterministic`、GPU名 | — |

**数値の対照についての注意：**
- 1 stepの逐次同士の対照は、P1で欠けていた「逐次同士の差」のうち、1回の更新の分だけを与える。
- 複数epochの逐次同士の対照は、GPU時間が大きいので、本計画には含めない。§303.3の「必要性が具体化した時点で別調査」に従う。

### 9.3 script案

[`stage5_s5_19_speed_probe.py`](stage5_s5_19_speed_probe.py)（`py_compile`のみ、未実行・未監査。SHA-256 `2d3b3e7e4291f4eab148e3d4003408982efea8bd82edff09b66e97389d1a7907`）。版4までは`.tmp/s5_19_speed/s5_19_speed_probe.py`だった。

- T2-aの試作を含む。`torch.utils.checkpoint.checkpoint`の`context_fn`で、forwardでは記録し、再計算では再生する。
- 差し替えは、実行時の属性の置き換えだけである。対象は`SetAbstraction.sample_fn`、`openpoints.models.layers.group.ball_query`、`openpoints.models.layers.upsampling.three_nn`である。リポジトリのファイルは変えない。
- C1・C2の経路は`S519Segmentor._forward_video_context`を複製している。本番の関数そのものではないので、複製の一致は確認の対象になる。
- **再生の終わりの検査（版4）：** memoの再生の件数は、再計算が正常に終わったときだけ検査する。例外が通るとき（checkpointのearly stopの内部の例外や、その他の例外）は、検査せずにその例外をそのまま伝える。どちらの場合も、消費した件数を記録する（出力の`memo_replays`、`memo_replays_truncated`、`memo_replay_consumed`、`memo_windows_not_replayed`）。
- **checkpointのearly stop（版4）：** 既定では、step全体を`torch.utils.checkpoint.set_checkpoint_early_stop(False)`で囲み、再計算の打ち切りを止める。これで、`memo_verify`がすべての座標演算を検査する。この設定はcheckpointのforwardの時点で読まれるので、forwardも囲みの中に入れている。`--checkpoint-early-stop`を付けるとtorchの既定のままになる。その場合、打ち切られた後の演算は`memo_verify`の対象外になり、打ち切られた再計算の数は`memo_replays_truncated`に出る。本番の学習はtorchの既定のままなので、時間の比較では、この違いを記録に残す（既定のearly stopが有効かどうかは、torch 2.7.1で要確認：§13）。
- **openpointsのimport（版4）：** microはmodelを作る前にopenpointsをimportする。そのため、起動時に`_ensure_openpoints_importable()`（`Stage5/stage5/models/pointnext_s_segmentor.py:35`）を呼び、`Stage5/external/PointNeXt`を`sys.path`に加える。

**実行コマンド：** 版6から、§9.5の外側の手順（小試行→本測定）だけで実行する。上の箇条のうち、early stopの既定Falseと`--checkpoint-early-stop`は版6で廃止した（§9.5のSP-R1）。

**所要時間の見込み（推測）：**
- 各modeで4回（予備1回＋3回）×4 preset×3動画である。
- m1の1動画は、15 windowで約35秒（2.3秒/window）、3 windowで約7秒である。
- 全体は概ね1時間前後の見込みで、microとprofileは数分程度である。
- 実行前に`--repeats 1`と小さい動画で試すことを推奨する。

### 9.4 判定の目安（案。採否は管理側）

**版6の注記：** 1は検証の段（early stopなし）で自動の停止条件になった（§9.5のSP-R2）。2〜4は速度の段（early stopあり、正式の設定）の記録から読む。3の約76 B/点は厳密な合否の閾値にせず、領域ごとの実測のmemoのbytesを報告する（SP-R5）。

1. `memo_verify`で不一致が0件、かつloss（`s_value`）が`m1`と完全一致すること。early stopを止めた既定の設定では、`memo_replays_truncated`と`memo_windows_not_replayed`も0件であること。
2. `memo`と`m1`の勾配の相対L2差が、`m1`同士の差と同じ範囲にあること。
3. `memo`のpeakが`m1`＋約76 B×ΣN_w程度であること。
4. 時間の比（`memo`÷`m1`、`none`÷`m1`）と、profileで座標演算が占める割合。

### 9.5 版2のscript（報告書§305のSP-R1〜R5の反映、報告書§306）

| ファイル | 役割 |
| --- | --- |
| [`stage5_s5_19_speed_probe.py`](stage5_s5_19_speed_probe.py) | 測定script（schema `s5_19_speed_probe_v2`） |
| [`stage5_s5_19_speed_probe_run.sh`](stage5_s5_19_speed_probe_run.sh) | 外側の手順。`trial`（小試行）と`main`（本測定）を各1回、合計の上限つきで実行する |
| [`stage5_s5_19_speed_probe_test.py`](stage5_s5_19_speed_probe_test.py) | CPUの検査（GPU・model・privateを使わない） |

- **SP-R1：** presetと動画ごとに、まず**検証の段**（early stopなし）で`m1_full`（基準）と`memo_verify`（全再生と座標演算の再実行・照合）を比べ、次に**速度の段**（early stopあり＝torchの既定＝正式runの設定）で`m1`、`memo`、`none`を測る。速度の段の`memo`の再計算の打切りは失敗にせず、再生した範囲（件数）を記録する。profileは速度の段の設定（early stopあり）で、1つの動画だけを測る。
- **SP-R2：** 検証の段は、memoの不一致（型・tupleの長さ・shape・dtype・device・値）、再生の順序・件数の不整合、再生の欠落・二重、logitsのbitwiseの不一致、`s_value`の不一致、勾配のkeyの差・欠落・非有限のどれかで、全体を止める（`verify_failed`）。速度の段には進まない。勾配の比較は、全体の相対L2に加えて、parameterごとの値（最大と上位5件、差のあるparameterの数）を記録する。比較できない値（None、NaN、Inf、基準0での差）は`invalid`とし、数値として書かない。速度の段でも、勾配の比較が`invalid`、または`memo`のlogitsが`m1`と異なれば止める（`step_failed`）。`--repeats 1`ではm1同士の対照（rep 2とrep 1）が測れないので、`control`の行に`not_measured`と書く。
- **SP-R3：** 出力のJSONLは、GPUの処理の前に新規に作る（既存なら拒否）。行は1行ずつflushとfsyncをして残す。失敗・OOM・TERMのときも、失敗の行と終了の行を書く。先頭の行に、schema、実行ID、scriptと依存source 11件のSHA-256、正規化した設定（preset、mode、early stop、点数、反復数、出力のファイル名だけ）を書く。コマンドラインそのものと絶対pathは書かない。例外の文はpathを`<path>`に置き換え、400字までにする。
- **SP-R4：** `--allow-shared`を削除した。nvidia-smiの失敗、または他のcompute processがあれば開始しない。preset、mode、反復数（1〜10）、点数（768以上）、空でない動画、有限で正のメモリ予算を、GPUの初期化の前に確かめる。外側の手順は、小試行と本測定を各1回だけ実行する（既存の記録があれば拒否。自動の再試行、条件の自動の縮小、上限の延長はしない）。両方とも`timeout`の下で動かし、上限でprocess groupへTERM、60秒後にKILLする。合計の上限は7200秒（KILLの猶予を含む）である。小試行は上限900秒とし、本測定の上限は「7200−小試行の使用秒−60」とする。本測定は、小試行の記録が`trial_ok`（終了の状態がok、失敗の行なし、全presetと動画の検証がpass）で、残りが1800秒以上のときだけ始まる。
- **SP-R5：** 比較用の勾配とlogitsはCPUへ退避する。初期の重みもCPUに置く。各stepの前に、前のcaseの参照を解放し（`gc`、`empty_cache`）、基準のallocatedとreserved、空きのbytesを記録してから、peakを測る。`none`は、推定（12,346 B/点。上限の保証ではない）が予算と空きの90%の両方に収まるときだけ動かし、推定・予算・空き・余裕を別々に記録する。memoのbytesは、領域ごとの実測（合計と最大の領域）を記録する。

**小試行（`trial`）：** C0とC1-1。3 window（各52,266点）の動画1つ。検証の段、速度の段（`m1`、`memo`、`none`、rep 0〜1）、micro（52,266点）、profile。期待する終了は、exit 0と`trial_ok`。

**本測定（`main`）：** C0、C1-1、C2-1、C1-4。3・8・15 windowの動画3つ（§9.1）。速度の段はrep 0〜3、micro 4点数、profileは3 windowの動画。`none`の予算は12 GiBとし、推定では3 windowの動画だけが対象になる（8 window以上はOOMの危険を避けるため記録だけで飛ばす）。所要時間の見込み（推測）は概ね1時間以内。

**版3のscript（報告書§308のSP2-R1〜R4の反映、報告書§309）：**
- **SP2-R1：** 勾配は、学習するparameterすべてについて集める（Noneを消さない）。期待するparameterの集合はmodelのparameterから作り、除外は明示の表（`EXPECTED_NO_GRAD`、空）だけで許す。shapeとdtypeの違いは、差を取る前に拒否する。速度の段のm1のrep 1も、欠落と非有限を確かめてから基準にする。
- **SP2-R2：** 小試行と本測定の設定はscriptの中の固定値（`TRIAL_CONFIG`、`MAIN_CONFIG`）で、コマンドラインからは変えられない。小試行の記録は、固定の設定から組み立てた期待（seq、header・endの一意性、gate、runtime、micro、検証の行とその中身、速度の段のmodeとrepのすべて、許されるskip（`none`だけ）、control、profile、行の数）で照合する。scriptと外側の手順と依存source 11件のhashを記録し、本測定は同じhashの小試行の記録だけを受け付ける。hashが取れなければ止める。
- **SP2-R3：** 外側の手順の時間の記録は、6つのkeyがそれぞれ1回、負でない整数、used＝end−start、小試行の上限、rc 0、小試行の記録のhashを確かめてから、残りの上限を計算する（scriptの`--main-limit`）。外側の手順の終了コードの取り方を直した（関数の中で`set -e`を戻さない）。偽のprobeと短い上限で、外側の手順の正常・失敗・TERM・KILL・残りの不足・記録の改ざん・既存の記録・dirtyを確かめる合成検査を加えた（`stage5_s5_19_speed_probe_run_test.sh`）。
- **SP2-R4：** GPUの拒否のときも、標準出力・標準エラーには件数だけを出す。外側の手順はrepositoryからの相対pathだけを出す。コマンドは`$(date +%y%m%d)`で日付を入れ、小試行と本測定を別に実行する（報告書§309.4）。

CPU検査（いつでも可、GPUを使わない）のコマンドは報告書§309.4のとおり。ただし、§309.4の`tee`の形は、実行を拒否しても既存のログを切り詰めるので再使用しない。小試行・本測定のコマンドは、ログを排他的に作れたときだけ始める報告書§311.3の形を正本とする（§311で小試行1回と、小試行の確認を条件に本測定1回が承認された）。

出力は`.tmp/s5_19_speed/s9/`（Gitの対象外）に置く。外側の手順は、作業ツリーがcleanでなければ拒否する。

### 9.6 結果（報告書§312）

小試行（C0・C1-1、21秒）と本測定（C0・C1-1・C2-1・C1-4、3・8・15 windowの合成動画、2491秒）を、2026-11-17に実機で各1回実行した。どちらもexit 0で、記録の照合が通った。要点は次のとおり（合成入力。実データへは外挿しない）。
- 検証の段（early stopなし）の12 caseはすべてpass。memoの再生と照合は全件一致、logitsと合成lossはbitwiseで一致。
- 速度の段（early stopあり）：memo÷m1＝0.512〜0.519、none÷m1＝0.504〜0.511（3 windowの動画）。forwardは3つのmodeで同じで、差はm1のbackwardの中の再計算（座標演算）による。memoのpeakはm1とほぼ同じ。
- memoの記録量は75.7 B/点（位置4のC1-4は44.2 B/点）。§0の見込み（約76 B/点）と一致。
- profileでは、m1のCUDA時間の93〜95%をFPSが占めた。§0・§4の仮説（座標演算が支配的）は、合成入力では支持された。
- 勾配の差（memo・noneとm1）は、m1同士（逐次同士の1 step）の差と同じ桁（5e-6〜5e-5）。Q6のとおり記録のみ。
- 段階III・IVの方式の判断は、報告書§312.6の材料で管理側が行う。
- **§313の受入の範囲：** 合成入力による探索的測定として受入。正式runへの採用、全9条件での同等性、実データでの短縮率は含まない。勾配の差が逐次同士と同じ桁であることは参考記録で、許容条件の充足や統計的な同等性の証明ではない。noneとの倍率やpeakは同じcaseで比べる。約76 B/点は容量の合否の閾値にしない。
- **共有ログの絶対path（§313.4）：** 各ログのwarningにworkspace内のsourceのpathが5件（UserWarningにはPyTorchのbuildのpathも）含まれる。相対pathだけという条件からの逸脱として記録し、結果は無効にしない。元のログとhashは保持する。次にscriptを改めるときは、warningの文面を保ったままpathを正規化する（一括で隠さない）。

## 10. 段階III・IV（360 epoch、約150時間）の材料として

**採用の記録（§313.6〜313.7）：** ユーザーがT2-a（memo）を段階III・IVに採用した（B）。seed 42（M-1）との経路差は容認。実施は[memo計画](stage5_s5_19_s19_9_memo_plan.md)に従う。seed 100で問題があればmemoを中断し、M-1で360 epochへ戻る。以下の表は、採用前の整理として残す。

**前提：** S5-19の正式27 runは、同じ固定sourceで回すことが比較の前提である。以下は、採否の判断ではなく、条件と危険の整理である。

| 候補 | 段階III・IVで使う場合の条件 | 危険 |
| --- | --- | --- |
| T2-b（M-3） | Policy I-7・§7.4.4の条件をすべて満たす。具体的には、事前に固定した閾値、全9条件でのV2相当の容量・勾配（G-R・G-P）の確認、同じ動画に全armで同じ判断、版の記録である。段階II（seed 42）はM-1、段階III・IV（seed 100、200）はM-3となり、**seedによって実行方式が異なる**ことを比較の記録に明記する | seed内のarm比較は同じ方式なので保たれる。一方、seed間の差には方式の違いが混ざりうる。R-3では1 stepの勾配差がnoise以内だったが、多数の更新を重ねた後の差は測っていない（逐次同士の対照もない：§303.3）。OOMの境界の扱い |
| T2-a（index memo） | sourceの変更（model側の経路、またはOpenPointsの実行時の差し替え）。V0の静的監査、V2の該当検証（勾配、容量、`memo_verify`）、pins・A-CMPの更新。I-7の追記 | M-3と同じく、seed間で実装が異なる。ただし、forwardの値はbitwiseで同じという主張が検証できれば、M-3より「同じ計算」に近い（推測）。実装の誤り（再生の順のずれ）は、例外で止める設計が必要 |
| T3（先読み） | 契約の`num_workers=0`とS5-1の変更。resumeで変更できない項目なので、段階III・IVの新しいrunからだけ適用できる | 効果が小さい（数%以下の見込み）。変更の費用に見合わない可能性が高い |

**時間の目安（推測、算術）：** 段階III・IVの見込みは約155.9時間（25%の予備込みで194.8時間、§283.4）で、うち学習が約93%である。
- 学習のうち短縮できる割合をxとすると、節約はおよそ155.9×0.93×x時間になる。
- xは、T2-bでは「切り替えた動画の時間の割合×(1−1/1.96)」である。T2-aでは「再計算のうち座標演算が占める割合」で決まる。
- **どちらも未計測なので、時間の数値は書かない。** §9の測定で埋める。

**比較の観点：** 方式の変更とその検証・承認の費用（数日の作業と承認の往復）は、節約できる時間と比べる必要がある。段階II完了時の判断材料としては、§9の測定（合成、約1時間）を先に行うかどうかが、最初の判断になる。

## 11. 判断事項とユーザー回答（2026-11-10）

| ID | 判断事項 | 本書の提案 | ユーザー回答 |
| --- | --- | --- | --- |
| Q1 | 本書の扱い | 本体チャットの確認後にdocsへ移す | **採用。** 本体チャットが確認・清書した後、docsへ移す |
| Q2 | §9の測定（合成のみ、約1時間）を、段階IIの完了後・段階IIIの開始前に行うか | 行う場合は、script案の監査と実行承認を別に行い、段階III・IVの判断の材料にする | **採用。** 段階IIの完了後に§9の測定を挟む |
| Q3 | 段階III・IVでT2-b（M-3）またはT2-a（memo）を検討するか、M-1のまま進めるか | §9の結果を見てから判断する。結果がなければM-1のまま | **採用。** §9の結果から判断する |
| Q4 | 次のstageで、T1/T6-a（座標indexのcache）、5-c（streamでの並行）、T3を候補にするか | 候補として記録する | **採用。** 候補として記録する |
| Q5 | TF32のflag（§6.1）を実機で確かめ、次の版から`runtime_record`へ記録するか | 確かめる（GPUを使わないコマンド）。S5-19の正式runの記録は変えない | **採用。** 確認済み（2026-11-11）：`True False highest`（§6.1） |
| Q6 | 1 stepの逐次同士の勾配の対照（§9.2のcontrol） | 測定のついでの記録とし、seed間比較の解釈には使わない | **採用。** ついでの記録とし、解釈には持ち込まない |

**回答の範囲：** これらの回答は、調査の扱い、測定の段取り、候補の記録を決めるものである。§9のscript案の監査と実行承認、段階III・IVの方式の変更、Policyの変更は含まない。管理側の受入も、まだ受けていない。

## 12. 作成したファイル

| ファイル | 内容 | 状態 |
| --- | --- | --- |
| `docs/stage5/s5-19/stage5_s5_19_training_speed_survey.md` | 本書（版4までは`.tmp/s5_19_speed/`の下書き） | 報告書§304で提出 |
| `docs/stage5/s5-19/stage5_s5_19_speed_probe.py` | T7の測定script（T2-aの試作を含む）。版6でSP-R1〜R5を反映した版2（hashは報告書§306）。版5の時点のSHA-256は`2d3b3e7e4291f4eab148e3d4003408982efea8bd82edff09b66e97389d1a7907`（`.tmp`の版4は`8125b260b45281fd2bc61b80ca45682f9f5fffcee9977f47bdb0b19185207e9c`、版2・3は`6139c04e…3206`。版4との差はStage5のpathの深さ1行とdocstringの2行） | `py_compile` OK、未実行。版5は§305で監査済み（SP-R1〜R5）、版2は再監査待ち |
| `docs/stage5/s5-19/stage5_s5_19_speed_probe_run.sh` | 外側の実行手順（版6で追加、§9.5） | `bash -n` OK、未実行 |
| `docs/stage5/s5-19/stage5_s5_19_speed_probe_test.py` | CPUの検査（版6で追加、版7で110件に拡張、§9.5） | `py_compile` OK。実機での実行待ち |
| `docs/stage5/s5-19/stage5_s5_19_speed_probe_run_test.sh` | 外側の手順の合成検査（版7で追加、28件） | `bash -n` OK。実機での実行待ち |

**版2でのscript案の修正（静的な見直しで見つけた不具合）：**
- `install_memo`をpresetごとに呼ぶと、moduleのglobal（`group.ball_query`、`upsampling.three_nn`）が二重に包まれていた。二重に包まれると、記録が1回の呼び出しで2件になり、再生は1件ずつ進む。そのため、再生の終わりの件数の検査で例外になっていた。wrapperに印を付け、二重に包まないようにした。
- `--modes`の先頭が`m1`でないと、勾配の比較の基準がない。先頭が`m1`でない場合は、起動時に止めるようにした。

修正後に`py_compile`を再実行し、OKだった。実行による確認はしていない。

**版4でのscript案の修正（本体チャットの指摘）：**
- microがmodelを作る前にopenpointsをimportし、`ImportError`になっていた。起動時に`_ensure_openpoints_importable()`を呼ぶようにした。
- `GeometryMemo.replaying()`の`finally`が、例外の伝播中にも`RuntimeError`を投げていた。これはcheckpointのearly stop（内部の例外で再計算を打ち切る）を壊し、他の例外も覆い隠す。件数の検査を正常終了のときだけにし、消費した件数を記録するようにした。
- step全体を`set_checkpoint_early_stop(False)`で囲み、再計算の打ち切りを止めた（既定）。`--checkpoint-early-stop`でtorchの既定に戻せる。出力の`runtime`の行と各stepの行に、この設定を記録する。
- 冒頭のdocstringに、合成の時間はmodeの間の比較にだけ使うことと、early stopの扱いを書いた。

修正後に`py_compile`を再実行し、OKだった。実行による確認はしていない。

リポジトリ内のファイルは作成も変更もしていない（版4の終了時にも`git --no-optional-locks status --short`が空であることを確認）。

## 13. 未確認の事項

- 時間の内訳（座標演算、畳み込み、その他）の実測。本書の中心の仮説で、未計測である。
- 畳み込みで実際にTF32のkernelが選ばれているか（flagの既定値は確認済み：§6.1）。
- 実データでのcheckpointなしのpeak（R-3は合成）。C1・C2の位置3・4のcheckpointなしの値。
- ball queryの実際の走査の長さ。点の並び（frame順）と空間の近さの関係による。
- 実機の`pointnet2_batch_cuda`のbinaryが、読んだsourceと対応しているか（D-01）。
- 学習1 epochのΣN_wの合計（R-1の共有記録は分位点だけ）。
- `torch.utils.checkpoint`の`context_fn`が、torch 2.7.1でscript案のとおりに動くか（APIの存在は一般の知識による。実機では未確認）。同じく、torch 2.7.1で非reentrantのcheckpointのearly stopが既定で有効か、`set_checkpoint_early_stop`がforwardの時点で読まれるか（script案はこの前提で書いた）。

## 14. 本体の実装チャットへの伝達事項

### 14.1 要点

1. **時間の内訳の仮説（推測、未計測）：** 学習時間の大部分は、forwardと、checkpointの再計算の中の座標演算（FPS、ball query、three_nn）と考えられる。根拠は§2、§4.2である。P1の解釈（§303.2）は変えていない。
2. **BatchNormの二重更新の疑問：** 起こらない（コードで確認、§3.2）。checkpointの有無で、bufferや乱数の状態は変わらない。
3. **メモリを使う候補：** T2-a（index memo、A、追加メモリ約76 B/点）とT2-b（M-3、A、Policyの既存の枠）。checkpointをすべて外す案（T2-c）は、最大の動画で容量が足りず、採れない。
4. **段階III・IV：** §9の測定の結果から判断する（Q3）。測定がないまま方式を変えることはしない。条件と危険は§10にまとめた。
5. **次のstageの候補（Q4）：** T1/T6-a（座標indexのepochをまたぐcache）、5-c（streamでの並行の先行実行）、T3（先読み）。T4-a（AMP）、T5-b（padding）、FPSのkernelの置き換えは、分類B・Cとして別判断になる。

### 14.2 段階IIの完了後の手順（案）

1. **Q5のTF32の確認（GPUを使わない）：** ユーザーが実機で次を実行し、出力を本書§6.1へ追記する。torchのimportだけで、CUDAの初期化やGPUの計算はしない見込みである。段階IIの実行中に行うかは、ユーザーの判断に委ねる。

   ```bash
   python -c "import torch; print(torch.__version__, torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())"
   ```

   **済み（2026-11-11）：** 出力は`2.7.1+cu128 True False highest`で、§6.1へ追記した。次のstageで、`runtime_record`へこれらのflagを加える（S5-19の正式runの記録は変えない）。
2. **§9のscript案の監査：** 本体チャット、または管理側が行う。主な確認点は次の5つ。
   - (a) C1・C2の経路の複製（`forward_video_memo`）が、`S519Segmentor._forward_video_context`と一致しているか
   - (b) memoの差し替えが、`SetAbstraction.sample_fn`、`group.ball_query`、`upsampling.three_nn`の全経路を覆っているか
   - (c) 他のGPU processがあるときに起動を拒むか
   - (d) 出力にprivateのpathや性能値を含まないか（合成入力だけを使う）
   - (e) `torch.utils.checkpoint`の`context_fn`の動作と、early stopの既定・`set_checkpoint_early_stop`の効き方（torch 2.7.1）
3. **実行の承認と実行：** 正式runと同時に実行しない。最初に`--repeats 1`と小さい動画で試し、その後§9.3のコマンドを実行する。
4. **結果の判断：** §9.4の目安で結果を整理し、段階III・IVの方式（M-1のまま／M-3／T2-a）を判断する（Q3）。Q6のとおり、controlの値は、測定のついでの記録とし、seed間比較の解釈には使わない。

### 14.3 本体チャットでの清書・移動のときの注意

- docsへ移すと、ファイル名の参照が`.tmp/s5_19_speed/`から変わる。script案はリポジトリに入れるか、`.tmp`のまま参照するかを決める必要がある。正式runの実行中は、作業ツリーをcleanに保つ必要がある点に注意する。
- **版5で対応済み：** 段階IIの完了後（報告書§304）に本書とscript案をdocsへ移した。script案はリポジトリに入れ、置き場所に合わせて`STAGE5`の深さを変えた。測定の出力（jsonl）は`.tmp/s5_19_speed/`のまま（Gitの対象外）。
- 本書の数値は、記録の値と、それからの算術・推測だけである。§9の結果が出たら、§0の表の「見込み」と§10を更新する。
