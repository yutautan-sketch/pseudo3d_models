# S5-19 S19-9 座標演算memo（B）の統合仕様と実施計画

| 項目 | 内容 |
| --- | --- |
| 作成日 | 2026-11-17 JST |
| 最終更新日 | 2026-11-26 JST |
| 版 | 20（報告書§363を同期：seed 200（memo）を受入、S19-10（27 run・540 epoch）の完了を確認。memo方式の正式学習はここで終了。S19-11（性能値の集計・比較判定・総括）へ移る。共有の境界は§363.3のユーザー指定の規則）。版19（報告書§361を同期：seed 100（memo）の9 run・180 epochを受入（session `20261126T155841Z_memo_seed100`、run_map `96e523a5…48ca`、§5.2の4条件を満たす）。`SEED100_ACCEPTED["memo"]`を記入。seed 200（memo）の予算108時間をユーザー承認（§361.4）、その9 runの開始を承認）。版18（報告書§359を同期：FORMAL-R1・R2の解消、**P5（memo方式と2c）を最終受入、P6のseed 100（memo）9 run・180 epochの開始を承認**（予算108時間、区間上限5400秒・37800秒）。完了の条件は各区間の照合・終了の門・run対応表の保存と照合・終了処理の成功まで。seed 200は含まない）。版17（報告書§357・§358を同期：seed 100（memo）の正式学習の予算108時間をユーザー承認（§357.5、launcherの時間による開始の可否の予算で、sessionの壁時計の絶対上限ではない）。FORMAL-R1（既存のrun rootの一覧の失敗で拒否）・FORMAL-R2（run_mapの照合と終了処理の失敗を非0に）を修正。旧schemaの扱いを明確化（§4.2）。P5の最終受入とP6の開始は管理判断）。版16（報告書§355・§356を同期：P4（VB-G3）を受入。2cを実装：seed 100・200の外側の手順`stage5_s5_19_formal_run.sh`（`memo`／`m1_legacy`の2分岐）、照合`stage5_s5_19_formal_check.py`、VB-C4の合成検査。各runはseed 42と同じ2つの区間（epoch 1まで新規、20まで再開）で作り、seed 42の読取り規則と検査をseedだけ変えて使う（§4.2）。時間の見積りと上限（§4.4）。P5へ提出）。版15（報告書§353を同期：P3（VB-G1/G2）の全体を受入（run `20261125T151300Z`）、受入aggregate `.tmp/s5_19_speed/vbg1/20261125T151300Z/aggregate.json`（SHA-256 `f2ec17e65802669561039917d5fd2927f75d618458c1ad0bbd152a8f48526858`）を確定、P3の試行は終了。P4（VB-G3）の1回の実行を承認（P3の回数枠は移さない、自動の再試行なし）。memoの正式受入と正式学習は2c・P5の後）。版14（報告書§350を同期：新R_B（`1279ceb`のStage5）を受入。**§350.8の継続運用**：実作業の累積上限50時間、P3は第3runから最大5回（GPUはP3が累計5時間以内、P4用に3時間を予約）、検証器・launcherの不具合修正・影響する検査・R_Bの同期・再実行は都度の承認なしで続け、報告書に記録する。合否基準の緩和、学習本体・memoの仕様変更、データ用途の拡張は含めない。P3の最終受入とP4の開始は管理判断）。版13（報告書§348を同期：新R_B（`18200c6`）とcommit B後のCPU・合成検査を受入、P3の新しい1回の実行を承認（新しいrun directoryで27 targetを最初から、旧runのg1は混ぜない）。P4は未承認）。版12（報告書§345・§346を同期：P3の初回はg2 C0で停止（検証器のimportの順序、修正済み）。**R_BはStage5の`18200c6`の内容に更新**（変わったのは検証器とそのCPU検査の2件。A-CMP・V1の記録のsourceに含まれないので結果を継承）。実作業の上限を37時間に変更（§346.6）。P3の再実行は新しいrunで27 targetを最初から（旧runのg1と混ぜない）、承認は未取得）。版11（報告書§343を同期：P2を最終受入、P3（VB-G1/G2）の1回実行を承認。成功はlauncher exit 0・`finalization=ok`・aggregateの合格をすべて要する。P4は未承認でP3の結果受入とaggregate hashの確定の後に判断）。版10（報告書§341を同期：終了処理（記録のhash・読み取り専用化）も同じ期限の中の上限つきの段とし、終わらなければ成功としない。最終の秒は終了処理の結果が確定してから採る。各段の後に残ったprocess groupは予算＋猶予までに回収する（§3.2）。P3・P4のGPU実行は未承認）。版9（報告書§339を同期：R_Bと正式CPU検査の受入（§339.1）、実作業の上限を35時間に変更（§339.5のユーザー承認）、P3・P4のlauncherは起動時にR_Bの3つの門を通し、全体を1つの期限（KILLの猶予を含む）に収める（§339.3 MB-P3-1・MB-P3-2、§3.2）。P3・P4のGPU実行は未承認）。版8（報告書§335を同期：実作業の上限を30時間に変更（§335.6）、残りの順を2a→P2→P3・P4→2c→P5に変更（§335.4）、R_BはVB-G3の修正（MB-V3-1〜4）の後に確定、VB-G3の検証用fixtureと入力の扱いを明記）。版7（報告書§330を同期：実作業の上限を25時間に変更（§330.6のユーザー承認）、VB-G3のGTの用途の拡張の承認（§330.4〜330.6）、r5はm_medianの代表1動画に限る範囲の明記、容量は全groupの最小の余裕と更新前の勾配の確認（MB-G4）、resumeの拒否はファイルの内容で無変更を確かめる（MB-G5））。版6（報告書§324の実装条件を§3.4に追加し、§2.5のR_Bとpinsの扱いを統一した）。版5（§3.3に2段目の道具の設計（GPU検証の道具の構成と既存の部品の再利用、R_Bの確定の順序と門、A-CMP）を追加）。版4（報告書§321で採用された実装の具体化を同期：§2.2の引数を動画ごとのsession、§2.1のinstallをmemoの学習epochの間だけ、in-placeの検査の時点を再生と解放、§2.3の記録した`recompute`の厳密なschema（MB-C1）、§3.2の全再生の検査で期待する記録数と再生数）。版3（報告書§317の実装条件を反映：§2.1の値の照合の時点（更新の前）とflag・参照の寿命、in-placeの変更の拒否、出力の仕様の照合、§3のVB-C1・VB-G1の負例・resume、VB-G3のM-1対memoのG-P、§2.6の継承の門、§4.2の外側の手順の置き場所、§6の累計）。版2（報告書§315のMB-R1〜R4とJ-B1〜B6の回答、§315.4を反映。§2.1の常時検査と関数の復元、§2.6の既存検証の分類、§3の検証契約（G-R・G-P・統合・実データの必須項目）、§4.2の外側の手順の分岐、§5の見積りと上限の区別、§5.3の復帰用source、§6の予算の範囲、§7のP1の対象を改めた）。版1：初版（§314） |
| 担当 | S5-19実装チャット |
| 根拠 | 報告書§312（合成測定）、§313（受入、B採用、seed 42との経路差の容認、実作業最大20時間・GPU検証最大8時間、M-1への復帰条件）、§315（版1の監査）、[学習高速化の調査](stage5_s5_19_training_speed_survey.md)、Policy I-7・§7.3.2・§7.4.4・§7.5、[G比較の統合仕様](stage5_s5_19_4e_3_integration_spec_and_plan.md) A2、[測定script](stage5_s5_19_speed_probe.py)版3（試作） |
| 状態 | **§317でP1（実装とCPU検査）の着手を承認（§317.3の条件つき。本版で反映）。** 実装・CPU検査の結果はP2で監査を受ける。GPU検証、memo方式の正式受入、段階III・IVの開始は未承認 |
| 基点のcommit | `fde93ef`（§314）。固定source revision `75b794d` |

**読み方：** 「コードで確認」は本チャットが該当行を読んだこと、「記録で確認」は共有の報告書・管理書の記載、「推測」は測っていないこと。性能値（AP、loss）とprivateのpathは書かない。

## 0. 要約

| 項目 | 計画 |
| --- | --- |
| 何を入れるか | 非reentrantのcheckpointの再計算で、parameterに依存しない座標演算（FPS、ball query、three_nn）の出力を、最初のforwardで記録したものから再生する（memo）。学習する特徴の演算は、これまでどおり再計算する |
| どこに入れるか | 新しいmodule `Stage5/stage5/s519/geometry_memo.py`と、`model.py`のcheckpointの2か所（C0：windowの全経路、C1・C2：区間A）。OpenPointsのファイルは変えない |
| 変えないもの | modelの構造（`active`と構造hash）、初期artifact、loss、更新（K＝2、clip、AdamW）、データ、seed、評価・推論の計算、checkpointの区間（M-1） |
| 記録 | 実行方式`recompute`（`m1`／`m1_geometry_memo`）を、構造ではなく学習の契約に記録する。resumeで変えられない |
| 適用 | seed 100・200の18 run（各20 epoch、計360 epoch）。seed 42の9 runはM-1のまま |
| 検証 | CPU：memoの論理・常時検査・異常系・関数の復元、M-1の経路の保持、記録と契約、外側の手順（memoと復帰の両方の分岐）。GPU（最大8時間）：全9条件のG-R・G-P（既存の契約）、容量C、学習の入口の統合、限定の実データの必須項目 |
| 停止と復帰 | seed 100で問題があればmemoを中断し、M-1（`75b794d`と同じ内容のStage5）でseed 100・200の360 epochを、固定の初期化から別のrunとして実行する（§313.7）。seed 100の完了後に確認の区切りを置く |
| 予算 | 実作業最大50時間（§350.8で38.5時間から、§350.6で37時間から、§346.6で35時間から、§339.5で30時間から、§335.6で25時間から、§330.6で20時間から変更。既計上を含む累積の上限、両側の監査と修正の往復を含む）、GPU検証最大8時間（据置き）。正式学習の時間は別枠 |

## 1. 目的・範囲・前提

- **目的：** 段階III・IV（seed 100・200）の学習時間を短くする。合成測定では、1 stepの時間がM-1の0.51〜0.52倍、peakメモリはほぼ同じだった（§312。合成入力で、実データへは外挿しない）。
- **範囲：** memoの正式実装、その検証、seed 100・200の実行手順、停止と復帰。精度の改善は目的にしない。
- **前提（ユーザー決定、§313.6〜313.7）：** Bの採用。seed 42（M-1）とseed 100・200（memo）で実行経路が異なることを容認し、比較の記録に明記する。seed 42を再学習しない。seed 100で問題が出ればM-1へ戻る。
- **Policyとの関係（J-B1、§315.3で採用）：** checkpointの区間はM-1のまま、実行方式の名前は`m1_geometry_memo`とし、M-2・M-3と区別する。適用の条件は「parameterに依存しない座標演算の出力だけを再生し、学習する特徴の勾配の経路を切らない」こと。Policy I-7への補足は、ユーザーの採用判断と検証待ちの状態を区別して書き、正式受入済みとは書かない（本版と同時にPolicyへ追記する）。

## 2. 統合仕様

### 2.1 新しいmodule `stage5/s519/geometry_memo.py`

試作（測定script版3の`GeometryMemo`ほか）を、次の仕様で移す。

**記録と再生：** checkpointの区間（1 window）ごとに1つのmemoを作る。最初のforwardで、座標演算ごとに次を記録する。

| 記録するもの | 内容 |
| --- | --- |
| 演算の名前と順番 | `fps`、`ball_query`、`three_nn`と、区間の中での呼出しの番号 |
| scalarの引数 | FPSの`npoint`、ball queryの`radius`と`nsample` |
| 入力の構造 | 入力tensor（FPSの`xyz`、ball queryの`support_xyz`と`query_xyz`、three_nnの`unknown`と`known`）のshape・dtype・device |
| 入力の値（照合用） | 同じ入力tensorへの参照（新しくcopyはしない。forwardの中で既に存在するtensorを保持する。追加量は推測で約20 B/点、VB-G1で測る） |
| 出力 | 演算の出力（index、dist） |
| 区間の識別 | window番号と区間の種類（`full`／`A`） |

**常時の検査（MB-R4、正式学習でも行う）：** 再計算で座標演算が呼ばれるたびに、次を**保存した出力ではなく、その呼出しの実際の引数と入力**に対して確かめる。

| 順 | 検査 | 時点 |
| --- | --- | --- |
| 1 | 演算の名前と順番が記録と同じ | その場（CPU） |
| 2 | 記録の件数を超えない | その場 |
| 3 | scalarの引数が記録と同じ | その場 |
| 4 | 入力のshape・dtype・deviceが記録と同じ | その場 |
| 5 | 入力の値が記録した入力と同じ（GPU上で比較し、結果を動画ごとのflagに論理和で貯める。その場では同期しない） | 動画のbackwardの直後、groupの正規化・clip・`optimizer.step()`より前に、trainerが1回だけflagを読む（§2.1の「値の照合の時点」） |
| 6 | 区間の識別がcheckpointの区間と同じ（別のwindowのmemoを再生しない） | その場 |
| 7 | 正常に終わった再計算では、消費数＝記録数 | 再計算の終わり |

- 5により、別の呼出しへ誤って再生した場合（入力が違う）を拒否する。座標演算そのものは再実行しない。入力の参照とflagの比較の費用は、正式の設定で容量・速度を測って確かめる（§312の0.51〜0.52倍を新しい実装の実績として扱わない）。
- **値の照合の時点（§317.3の1）：** 1〜4・6はその場で（再生の前に）確かめる。5の値はGPUで比べ、動画1本の`loss.s_v.backward()`の直後、次の動画とgroupの正規化・clip・`optimizer.step()`の前に、trainerが`finalize()`でflagを読み、不一致なら`geometry_memo_invalid`を送出する。したがって不一致のある動画の勾配で更新は起きない。
- **flagと誤りの帰属の寿命：** 再計算の終わりに記録した入力・出力への参照は消すが、判定用のflagと誤りの帰属（window番号、演算、順番）は`finalize()`まで残す。backwardを呼ばない動画（教師のない動画、`z_v=0`）と、例外の経路でも、`finalize()`（またはfinallyでの解放）で参照を残さない。
- **in-placeの変更の拒否（§317.3の2）：** 入力tensorへの参照はsnapshotではない。記録の時点でtensorの版（`_version`）を記録し、再生の時点と、参照を解放する時点（再計算の終わり）で版が変わっていれば拒否する（§321.4で採用。`finalize()`の時点では参照を持たない）。対象の経路（座標演算の入力のxyz）は、forwardの中でin-placeに書き換えられないことを前提とし、版の検査でその前提を確かめる。
- **出力の仕様の照合（§317.3の2）：** 再生する出力についても、型・tupleの長さ・shape・dtype・deviceを、演算の入力と引数から期待される仕様（FPS：`[B, npoint]`の整数、ball query：`[B, M, nsample]`の整数、three_nn：distとindexの`[B, N, 3]`）と照合する。
- **早期打切りと異常の区別：** 再計算の途中で通る例外のうち、torchの早期打切りの例外（torch 2.7.1の`torch.utils.checkpoint._StopRecomputationError`。版の違いに備えて、型を起動時に確かめる）だけを「打切り」と記録して通す。それ以外の例外は「異常」と記録して、そのまま伝える。
- **解放：** 再計算の終わり（正常・打切りとも）に、memoの記録と保持した入力への参照を消す。二度目の再生は「記録なし」で拒否する。
- どの不整合も`S519Error("geometry_memo_invalid", …)`で止める。autogradの中で別の例外に包まれても、memoに残した誤りから同じ分類にする。
- **値の照合（`verify`）：** 再計算で座標演算を再実行し、記録と比べる。検証の中だけで使い、正式学習では使わない（J-B4）。

**差し替えと復元（MB-R4）：**

- 対象は`SetAbstraction.sample_fn`（instanceの属性）、`openpoints.models.layers.group.ball_query`と`openpoints.models.layers.upsampling.three_nn`（moduleの属性）。
- `install(model)`と`restore(model)`の対で行い、元の関数への参照を保持する。restoreの後は、3つの属性が元の関数そのもの（`is`で同一）であることを確かめる。
- 正式学習：`m1_geometry_memo`のrunで、**学習のepoch（`train_epoch`）の間だけ**installし、epochの終わりに（例外でも）restoreする（§321.4で採用）。validation・評価・推論は、memoのrunでも元の関数を呼ぶ。`m1`のrunではinstallしない（M-1の経路は今の固定sourceと同じ関数呼出し）。
- 検証で同じprocessの中でM-1とmemoを比べるときは、M-1のstepの前にrestoreし、各stepの記録に、3つの属性が元の関数かwrapperかを書く（どの関数を呼んだかを固定する）。processを分けられる比較は分ける。

### 2.2 `model.py`

- `forward_video(windows, *, use_checkpoint, geometry_memo=None)`とし、memoのときは**動画ごとの`GeometryMemoSession`**を渡す（§321.4で採用。sessionの持ち主のtrainerが`finalize()`と`release()`を呼ぶ）。sessionでない値と`use_checkpoint=False`との組合せは拒否する。
- sessionのときだけ、2か所の`checkpoint(...)`に`context_fn`を渡す。`None`のときは、今と同じ引数で呼ぶ。
- 試作の`forward_video_memo`（複製）は使わない。本番の`_forward_video_c0`と`_forward_video_context`の中で切り替える（§305.3(a)の複製の一致の問題がなくなる）。

### 2.3 学習の入口と記録

- `trainer.train_epoch(..., use_checkpoint=True, geometry_memo=...)`：boolを明示する。memoのときは動画ごとにsessionを作り、backwardの直後（groupの正規化・clip・stepより前）に`finalize()`、例外の経路で`release()`を呼ぶ。
- `train_stage5_s5_19.py`：新しい起動値`--recompute {m1, m1_geometry_memo}`を必須とする（既定値を置かない）。`train_stage5_s5_19.sh`も同じ値を渡す。
- 記録：`requested`に`recompute`（`m1`／`m1_geometry_memo`の文字列）、学習の契約に`recompute: {"mode": ..., "memo_version": ...}`（`m1`はnull、`m1_geometry_memo`は整数1）を入れ、契約のhashに含める。resumeでは、保存された値と一致しなければ止める。
- **記録した`recompute`の厳密なschema（MB-C1、§321.4）：** 保存された記録を読む入口（`state.spec_from_record`）で、両側ともキーがない旧記録（seed 42、`75b794d`）だけを互換として通し、それ以外は、両側にあること、requestedが許された文字列、契約がbuilderの定めるmappingと型まで一致すること（`True`や`1.0`を1と同一視しない）を確かめる。未知のmode・版、片側だけの欠落、明示的なnullは拒否する。
- 構造の記録（`active`、`checkpoint.mode`＝`full`／`A`、構造hash）、初期artifact、pinsの対象は変えない（`checkpoint.mode`は構造の記録に含まれるので、memoを新しい`checkpoint_mode`にすると構造hashが変わる。コードで確認：`config.py:270`）。
- seed 42の記録には`recompute`がない。比較の道具は、run対応表（§4.3）でseed 42の方式を`m1`と明示して読む。

### 2.4 計算の同一性（主張と根拠）

- forward：記録するのは最初のforwardの出力で、そのまま後段へ渡すので、forwardの計算は今と同じ（合成の全caseでlogitsがbitwiseに一致。§312）。
- 再計算：座標演算の出力は入力のxyzだけで決まり、学習するparameterに依存しない（調査§3、コードで確認）。常時の検査5で入力の一致を確かめるので、再生した値は、決定的なkernelなら再計算の値と同じになる（kernelの決定性は、合成の全caseのbitwiseの一致による。実データはVB-G3）。backwardの非決定性（atomicAdd）は今と同じだけ残る。
- 勾配の経路：座標演算の出力は整数のindexと、勾配を持たない入力から作るdistで、autogradの経路の外にある。memoは勾配の経路を切らない。

### 2.5 固定sourceと門

- memoを入れたcommitを、段階III・IVの新しい固定source revision（R_B）とする。seed 42は`75b794d`のまま。
- **R_Bとpins（§324.3の4で統一）：** R_Bは承認済みのpins（`7cfaf437…4690`）を含んだ状態で固定する。R_Bの門は、Stage5について**R_Bとの差が空**であることを要求し（pinsの例外を設けない）、それとは別に、pinsのファイルのhashが承認値であることを必ず照合する。
- `runtime.source_hashes()`は`s519/*.py`を自動で含むので、新しいmoduleもrunの来歴に入る（コードで確認：`runtime.py:194`）。
- 門の組み替え（§4.2）：sourceに依存する照合（固定sourceとの差、A-CMPのsource、候補一覧）と、seed・runに依存する照合（seed 42の段階I・IIの記録）を分ける。R_B用の照合は、既存の照合とは別の名前で追加し、seed 42の受入の記録は書き換えない。
- pins（承認済みdigest `7cfaf437…4690`）は入力データの固定で、sourceに依存しない。R_Bでも復帰用sourceでも同じpinsを使う。

### 2.6 既存の検証の扱い（MB-R4。分類の一覧はGPU承認の前に、実装の差分と一緒に監査を受ける）

| 項目 | 影響の経路 | 分類（案） |
| --- | --- | --- |
| A-CMP | source 75件の照合。R_Bでsourceが変わる | R_Bで再実行（CPU、S19-6と同じ方法） |
| V1（CPU合成、selftest、回帰） | `model.py`・`trainer.py`・入口の引数の変更 | 該当の項目を再実行（CPU） |
| V2（GPU合成）のcheckpoint・勾配の項目 | 再計算の経路 | VB-G1で置き換える |
| V2のresume（S4-6） | 学習の契約に`recompute`が加わる | resumeの契約の検査を再実行（CPU、VB-C2）。GPUのresumeの項目はVB-G2で確認 |
| V3（推論の経路、E1〜E3） | `forward_video`の引数の追加。推論は`geometry_memo=False` | 差分の静的確認で推論の経路の不変を示せれば継承。示せなければE3を再実行 |
| E4（入力の照合） | `input_check.py`は変えない。入口の引数とsourceのhashが変わる | 継承の候補。source以外の適用の条件（入力の内容の指紋、pins、読取りの範囲）が変わっていないことを門で確かめる |
| J-1（環境） | 変えない | 継承の候補。環境の記録が受入時と同じであることを門で確かめる |

## 3. 検証計画

### 3.1 CPU（GPUを使わない。実作業の予算に含む）

| ID | 内容 | 合格 |
| --- | --- | --- |
| VB-S | 差分の静的監査（管理側）。対象は§7のP1の一覧すべて | 指摘の解消 |
| VB-C1 | memoの論理（偽の座標演算で）：記録と再生、二重wrap、無効時の素通し。常時の検査1〜7のそれぞれの拒否。出力の仕様の照合の拒否。in-placeの変更（同じ参照の書換え）の拒否。早期打切りの例外の素通しと、それ以外の例外の「異常」の記録。解放（再計算の後に記録と入力の参照が消えること、二度目の再生の拒否、`z_v=0`と例外の経路で参照が残らないこと）。値の不一致の注入で`finalize()`が送出し、**optimizerの更新が起きない**こと（偽のmodelとtrainerの経路で）。`verify`での値の違いの拒否 | すべてpass |
| VB-C2 | M-1の経路の保持：`geometry_memo=False`ではinstallされず、checkpointの呼出しの引数が今と同じ。install／restoreの後に3つの属性が元の関数と同一。`--recompute`の必須、契約のhashへの反映、resumeでの不一致の拒否 | すべてpass |
| VB-C3 | 既存のCPUの回帰（§2.6の該当項目）とA-CMP（R_B） | 受入済みの結果と同じ（A-CMPはR_Bのsourceで全pass） |
| VB-C4 | 外側の手順（§4.2）の合成検査：memoの分岐と復帰（旧source）の分岐それぞれで、sourceの照合、入口の引数、記録のschema、run対応表、停止と回収 | すべてpass。復帰の分岐はseed 100の開始前に監査を受ける |

### 3.2 GPU（合計最大8時間。§313.7）

具体のcase一覧、反復数、各段の上限は、GPUの承認の前に固定して提出する。以下は契約。

**VB-G1：全9条件の合成（G比較の既存の契約、MB-R3）**

既存のG比較（[統合仕様](stage5_s5_19_4e_3_integration_spec_and_plan.md) A2、Policy §7.3.2）を、R＝M-1（`geometry_memo=False`、関数は元のもの）、Q＝memo（`geometry_memo=True`）として適用する。

| 項目 | 契約 |
| --- | --- |
| G-R | D1（`cudnn.deterministic=True`、`benchmark=False`）と参照backward（grouping・three_interpolateを、受理済みの参照backwardに差し替える）で、検証processの中だけで行う。固定の順`R,Q,R,Q,R,Q,R,R`。A2.2の手順で判定し、完全一致ならpass、極小parameterと相対差≤1e-6だけならneeds_review、それ以外はfail。**needs_reviewは自動でpassにしない** |
| G-P | 本番の設定（決定性の要求なし、本番のbackward）で、同じ固定の順。揺らぎは`noise = max(noise_R, noise_Q)`（R・Qそれぞれ最初の3回の3組の最大）、閾値`max(1e-3, 10×noise)`、正常比較（R 1回目とQ 1回目）が閾値未満（D_P2）。未定義はA2.3のとおりinconclusive（0やInfinityに置き換えない） |
| H1 | 参照（G-R）と本番（G-P）の差の最大≤1e-3（全体・群、R・Q） |
| 必須負例 | (N-M1) 別のwindowのmemoを再生させる注入。常時の検査はすべて維持し、検査6または5での停止（`geometry_memo_invalid`）を期待する検出とする。(N-M2a) 再生するFPSのindexを1つずらす注入（注入する層・位置・有効なindexの範囲を固定し、注入の証拠を記録）。常時の検査を維持し、後段の入力の値の照合（検査5）での停止を期待する。(N-M2b) 同じ注入で、検査5だけを外した検証用の経路。G-Rのfailと、G-PのD_P1（負例の差≥閾値）を期待する。どれもA2.4の分類（`detected`／`missed`／`not_evaluated`／`error`）で記録し、`missed`を合格に読み替えない。具体の値はP2で固定する |
| 全再生の照合 | 早期打切りなしで`verify`を使い、記録数＝再生数＝照合数、logits・lossのbitwiseの一致。**期待する区間の数（window数）と、区間ごとの演算の記録数（条件ごとに固定）を事前に定め、それと一致することを確かめる。0＝0だけでは成立としない。** `not_recomputed`（backwardなし・出力が使われない区間）と、installされずmemoが働いていない状態（`entry_points_state`がwrapperでない、記録数0）を区別する（§321.4） |
| 本番の設定 | `verify`なし・早期打切りあり（正式学習と同じ）のmemoで、勾配の完全性（期待parameterすべてが有限、Noneなし）と時間・peakを記録する（J-B4） |
| 容量C | 最大規模の合成動画（R-3と同じ約247万点・15 window）、K＝2の更新group、本番の設定のmemoで、margin_effective≥総メモリの10%（Policy §7.3.2） |
| 単位 | 条件ごとに別process。比較の単位はparameter・群・全体（A2.2・A2.3と同じ） |

**VB-G2：学習の入口の統合（MB-R3）**

| 項目 | 契約 |
| --- | --- |
| 更新前の勾配 | 合成のdatasetで`train_epoch`の最初のgroup（K＝2）の更新前の勾配を、`m1`と`m1_geometry_memo`でG（VB-G1と同じG-Pの契約）として比べる |
| 統合の確認（合否） | 更新・clip・optimizerのstate・counter・`recompute`の記録・契約hash。保存とresume：既存S4-6の契約（復元の直後のmodel・optimizer・counter・sampler・RNGの完全一致、次のforwardと次のbackwardのF・G）を保ったうえで、同じ方式のresumeが通り、方式の違うresumeが拒否される |
| 更新後のparameterの差 | **参考の記録だけ**とし、合否に使わない（勾配のG-Pの閾値をそのまま適用しない） |

**VB-G3：承認を受けた限定の実データ（必須項目、MB-R3・J-B5・J-B6）**

**VB-G3の検証の条件（§335.3）：** 初期artifactを読み込んだ後、勾配の検査のためにV2・VB-G1と同じ検証用のfixture（fusion.conv2を非零にする）を適用する。これは正式の初期値そのものではない。適用したこと、その後の状態のhash、初期artifactのhashを共有の記録に書き、r1〜r5（容量・時間を含む）が同じfixtureの上の値であることを明記する。容量（r3）は、正式のtrainerと同じく1動画ずつGPUへ移して測る。時間（r4）は、正式の経路のforward・loss・backward・finalizeだけを測り、snapshotの復元・検証用のseed・CPUへの転送は測定の外に置く（MB-V3-4）。VB-G1/G2の合格は、承認されたaggregateのhashと、その記録から現在のsourceで再集計したpassで確かめる（MB-V3-1）。parentが止まったときは、走っている子processのgroupを回収する（MB-V3-2）。3時間はKILLの猶予を含むlauncherの全体の時間とし、run idは起動の前に固定する（MB-V3-3）。

**GTの用途の拡張（§330.4〜330.6、ユーザー承認2026-11-24）：** V3のE2で凍結した同じ3動画、既存のloaderの同じkeyだけを対象に、GT（label・valid_mask）をloss・backward、logits・lossの一致、勾配の完全性・G-Pの数値検証に使う。共有は条件ごとの数値検証の記録（相対差・noise・閾値、一致の可否、件数、時間、peak、hash）に限り、lossの絶対値・生の勾配・動画ごとの値は共有しない。動画の選び直し、対象やkeyの追加、AP等の性能評価、internal_testの開封は含めない。**(r5)のG-Pはm_medianの代表1動画に限る**（3動画すべての(r1)(r2)と、最大の動画の(r3)とは別。結論はこの範囲に限り、「全3動画でG-Pが成立した」とは書かない）。異常のときに対象を変えたり追加の測定をしたりは自動では行わない。共有の出力のschema、固定の符号、privateの作業の記録の容量の上限と保持の範囲、凍結のhashとsplitの照合、3時間の中の反復・停止・回収は、P4で具体化する（旧V3の60分・private 1 MBは、そのまま適用するとも解除したとも扱わない）。

対象はV3と同じ3動画。読取りの範囲は、既に承認された動画のidentity・split・読取りの項目と、lossとbackwardに要るlabel・valid_maskなどを照合して、P4の手順で提出する（範囲の中なら追加の同意は求めず、拡張が要る場合だけ判断を求める）。性能値（loss）は共有しない。

| 項目 | 合否 |
| --- | --- |
| (r1) 全再生の照合（早期打切りなし、`verify`）：記録数＝再生数＝照合数、logits・lossのbitwiseの一致（全9条件×3動画） | 必須 |
| (r2) 本番の設定のmemoの1 step：常時の検査で停止がなく、期待parameterすべてに有限の勾配（全9条件×3動画） | 必須 |
| (r3) 容量：最大の動画で、本番の設定のmemoのpeak（全9条件）。容量Cの基準で判定 | 必須 |
| (r4) 時間の比：中央の動画で、全9条件について、M-1とmemo（本番の設定）を各rep 0〜3。rep 0（warm-up）・`verify`・profileを除き、rep 1〜3の1 stepの時間の中央値の比（memo÷M-1）を条件ごとに出し、9条件の中央値を代表値とする | 記録（合否なし）。代表値が0.9以上なら管理側の再判断に諮る（自動の不合格・自動のA切替はしない）。条件ごとの値も併記する。1 stepの比をepochの短縮率と同一視しない |
| (r5) M-1対memoのG-P（既に承認された読取りの範囲の中で、本番の設定。§317.3の3）：G-Pの契約（両側の反復、noise、閾値、D_P2、未定義の扱い）で比べる。対象・反復を8時間の枠に収めるために縮める場合は、根拠を示して実行前に管理側の判断を受ける | 必須 |

**VB-G4：修正の確認の枠**

原因を特定した修正の後に、影響する項目だけを再実行する（自動の再試行ではない）。

**上限（案）：** VB-G1・G2で2時間、VB-G3で3時間、VB-G4で3時間。合計8時間（KILLの猶予を含む）。各段は1回の実行で、上限・停止・回収・排他のログは§311の測定と同じ形にする。

**起動時のR_Bと全体の期限（§339.3 MB-P3-1・MB-P3-2）：** VB-G1/G2・VB-G3のlauncherは、GPUのtarget・parentより前に、その起動で作ったdiff・statusによる`rb_tree`、`rb_candidates`、`rb_acmp_accepted`（受入済みrun `20261124T050828Z`）を通し、結果をそのrunに保存する。1つでも通らなければ何も開始しない。全体の上限は起動の最初からの時間で、門・環境・target・集計・停止回収を含み、KILLの猶予も含む。各段は`timeout`の下で動き、その段の予算＋猶予＋後に残す時間（集計・終了の記録、VB-G3ではparentの最小）が期限までに収まるときだけ始める。収まらなければそこで止め、途中の記録を残す。最終の時間と停止の理由をrunに記録する。**終了処理（§341.3）：** 記録のhashと読み取り専用化も、同じ期限から求めた上限（最大`FINAL_SECONDS`）と猶予の下で動かす。終わらなければ成功とせず（本来0ならexit 7）、途中の記録を残して`finalization=exit_N`等で示す。`end.txt`の`seconds`は終了処理の結果が確定した後に採り、開始時刻は`finalization_started`として区別する。各段は、直接の子が先に終わっても、その段のprocess groupに残ったprocessを予算＋猶予までにTERM・KILLで回収する。

### 3.3 2段目の道具の設計（報告書§323）

**順序（§335.4で改訂）：** GPU検証の道具（VB-G1〜G3）も`Stage5/checks/`に置くので、R_Bの固定（Stage5の内容の確定）は、2bの道具の修正（MB-V3-1〜4を含む）がすべて済んでからにする。順は、2b → 2a（R_Bの確定、候補一覧、門、A-CMPの再実行）→ P2 → P3・P4（GPU検証）→ 2c（正式学習の外側の手順とVB-C4、docsに置きStage5を変えない）→ P5とする。GPU検証でStage5の修正が要れば、R_Bと依存する来歴を更新し、影響する検査を確かめ直す。2cを後に回しても、seed 100の開始の前にmemo・m1_legacyの両方の手順と復帰の経路を完成させ監査を受ける条件は変えない。

**2b：GPU検証の道具（`Stage5/checks/dummy/check_dummy_s5_19_memo_gpu.py`、新規）**

既存のG比較の検証器（`s5_19_v2_g_path.py`、3,385行）の枠組みへ新しい型を加えるのではなく、比較の部品を再利用する独立の小さなscriptにする（監査の範囲を小さくするため）。

| 部品 | 再利用するもの |
| --- | --- |
| G-Rの判定（A2.2） | `s5_19_verify_common.compare_exact` |
| G-Pの揺らぎ・閾値・D_P1・D_P2（A2.3） | `vc.noise_of`、`vc.rel_pair`、`vc.dp_threshold`、`vc.d_p1_met`、`vc.d_p2_met` |
| 検出試験の分類（A2.4） | `vc.classify_detection` |
| D1と参照backward | `s5_19_v2_reference_backward.install("reference", ...)`（検証processの中だけ） |
| 本番の経路 | `S519Segmentor.forward_video`（`geometry_memo`のsessionあり／なし）、`geometry_memo.installed`／`entry_points_state` |

- **単位：** 条件（9 preset）ごとに別process。各processで、合成の動画（固定seed）について、G-R（D1＋参照backward、順`R,Q,R,Q,R,Q,R,R`）、G-P（本番の設定、同じ順）、H1、全再生の照合（`verify`、早期打切りなし、期待する区間数・演算の記録数と一致）、本番の設定（`verify`なし・早期打切りあり）の勾配の完全性・時間・peak、負例（N-M1、N-M2a、N-M2b）を記録する。R（M-1）の前には`restore`し、各passに`entry_points_state`を書く。
- **期待する演算の記録数：** 条件ごとに、1区間あたりのFPS・ball query・three_nnの呼出し数を、M-1のforwardでの実際の呼出しを数えて（memoを使わずに）先に決め、memoの記録数・再生数・照合数がそれと一致することを確かめる。
- **容量C：** 最大規模（約247万点・15 window）の合成動画で、K＝2の更新groupを本番の設定のmemoで1回行い、peak reservedとmargin_effectiveを記録する。
- **VB-G2：** 合成のdatasetで`train_epoch`の最初のgroupを`m1`と`m1_geometry_memo`で行い、更新前の勾配をG-Pの契約で比べ、更新・clip・optimizerのstate・counter・契約・保存とresume（S4-6）の統合の確認を記録する。更新後のparameterの差は参考の記録。
- **出力：** §311の測定と同じ形（排他の新規作成、1行ずつfsync、失敗・終了の行、正規化した設定、sourceのhash、pathなし）。外側の手順は`timeout`つきで、条件ごとのprocessを順に動かし、合計の上限を守る。
- **VB-G3：** 同じ部品で、承認された読取りの範囲の3動画について、§3.2の(r1)〜(r5)を行う。実データの読込みは既存のV3の読込みの経路を使う（P4で具体化）。

**2a：R_Bの確定と門（`docs/stage5/s5-19/`）**

| 項目 | 内容 |
| --- | --- |
| R_Bの候補一覧 | `stage5_s5_19_rb_source_candidate.sha256`（新規）。V0の候補一覧の98件と同じpathに、2段目までに加えたStage5のファイル（`stage5/s519/geometry_memo.py`、`checks/dummy/check_dummy_s5_19_geometry_memo.py`、`checks/dummy/check_dummy_s5_19_memo_gpu.py`など）を加え、R_Bのcommitでの内容のhashを書く。pinsは承認値のまま |
| R_Bの門 | `stage5_s5_19_rb_check.py`（新規、標準libraryだけ）：`rb_diff`（`git diff --name-only R_B HEAD -- Stage5`が空）、`rb_candidates`（候補一覧のすべてのpathが一覧のhashのまま）、`rb_acmp_accepted`（R_BでのA-CMPのrunのsummaryのhash、67件のpass、sourceがR_Bの候補一覧と一致）。seed 42の既存の門（`stage5_diff`、`acmp_accepted`など）は変えない |
| A-CMPの再実行 | R_Bのcommitで、既存の`checks/dummy/check_dummy_s5_19_acmp.sh`（CPU）を1回実行する。結果をR_Bの門の定数に書き、管理側の受入を受ける |

### 3.4 2段目の実装条件（報告書§324.3）

| 番号 | 条件 | 確かめ方 |
| --- | --- | --- |
| 1 | G-Rと本番の設定の分離：G-RからG-Pへ移るときは、参照backwardだけでなく、cuDNNのdeterministic・benchmarkなども本番の設定に戻す（例外の経路でも）。各passに実効の設定を記録する。RとQは同じ初期state・入力・RNGの条件から始め、memoのinstall・restoreの状態を確かめる | CPU合成の検査（設定の復元、例外での復元、passの記録） |
| 2 | 完全性と誤分類の防止：期待するcaseの一覧、反復の欠落・重複、期待するparameterの集合、sourceとfixtureの一致、非有限・未定義、H1、必須負例、needs_reviewの扱いを保つ。正常比較や負例が成り立たなければ、scriptのexit 0や一部のcaseのpassだけで全体を通さない | 集計側に、欠落・重複・sourceの差替え・負例の`missed`などを注入するCPU検査 |
| 3 | 演算数の基準：M-1で数える。C1・C2ではmemoの対象の区間Aの中だけを数え、区間の外の座標演算と混ぜない。条件・区間・演算ごとの期待値を、memoの実行の前に固定して記録する。数える入口が正しく捕捉されていることを確かめ、必要な演算が0件なら成立としない（区間の構造上ない演算に非0を求めない）。数えるためのwrapperは、時間の測定の前に元に戻す | CPU合成の検査（区間の内外の区別、0件の拒否、wrapperの復元） |
| 4 | R_Bの門：`git diff`だけでなく、作業ツリーのclean（未追跡を含む）と、候補一覧の実ファイルのhashの照合を組み合わせる。pinsは§2.5のとおり（差は空、pinsの承認値を別に照合） | 門の合成の検査 |
| 5 | A-CMPと候補一覧：A-CMPのsourceの集合（harness・package・CODE_FILESから作られる）とR_Bの候補一覧の全体は同じ集合とは限らない。A-CMPが記録すべきsourceの欠落・余分・hashの差を検出し、候補一覧の全体は別の門で照合する。67件のpassだけでなく、期待するcaseの完全性と来歴を確かめる。結果を定数に書くことと、管理側の受入を区別する | 門の合成の検査 |

A-CMPや後の検査でStage5の修正が要る場合は、R_Bと、それに依存する来歴を更新し、影響する検査を確かめ直す。seed 42の承認済みのsourceと記録は保持する。

## 4. 正式学習（段階III・IV）の実行計画

### 4.1 順序と区切り

- Policy §7.5.2のとおり：seed 100の9条件（固定のarm順）、各run epoch 1〜20、次にseed 200。
- seed 100の9 runの完了後に止め、§5.2の確認を受けてからseed 200を始める。自動では進まない。

### 4.2 外側の手順（MB-R2）

段階I・IIの道具（`s19_9_run.sh`、`phase2_run.sh`）はseed 42に特化しているので、seed 100・200用の新しい外側の手順を作る。方式の分岐を明示する。

| 項目 | `memo`の分岐 | `m1_legacy`の分岐（復帰） |
| --- | --- | --- |
| sourceの照合 | Stage5がR_Bと同じ（pinsを除く） | Stage5が`75b794d`と同じ（pinsを除く。既存の`stage5_diff`と同じ規則） |
| A-CMP | R_Bで再実行し受入れたrun | 受入済みのrun `20261108T153030Z`（`75b794d`のsource） |
| 入口の引数 | `--recompute m1_geometry_memo`を渡す | `--recompute`を渡さない（旧sourceの入口には、その引数がない） |
| 記録のschema | 学習の契約に`recompute`がある | ない（旧schemaにはこのfieldが無い。run対応表の`recompute`は`absent`で、これは「fieldが無い」ことを示す。実行方式がM-1であることは`branch`＝`m1_legacy`で示す。§357.2） |
| 出力先 | `stage5_private_work/s5_19_formal_memo/` | `stage5_private_work/s5_19_formal/`（seed 42と同じroot、別のrun名） |
| 共通の照合 | pins、J-1の環境、資源、GPUの専有、予算、作業ツリーのclean | 同左 |
| seed・runの照合 | seed 100・200、固定のarm順、runの新規作成（既存のrunがあれば拒否）。seed 42の段階I・IIの照合（`phase1_baseline`、`untouched`など）は、seed 42のrunを変えていないことの確認としてだけ使い、18 runへは転用しない | 同左 |

- どちらの分岐も、合成の検査（VB-C4）と監査を受ける。復帰の分岐の検査と監査は、seed 100の開始前に終える。
- **実装（§356）：** `stage5_s5_19_formal_run.sh formal --branch memo|m1_legacy --seed 100|200 --approved <pins>`。
  - 各runは、seed 42と同じ2つの区間で作る：区間1が`MODE=new`・epoch 1まで、区間2が`MODE=resume`・epoch 20まで。
  - 照合はseed 42で受入済みの読取り規則と検査（phase1_run・phase2_run）である。`stage5_s5_19_formal_check.py`が、それを`SEED`だけ100または200にして読み込む。区間2の基準は、同じsessionの区間1の抽出である。
  - 記録された`requested.recompute`を、分岐ごとに照合する（memoは`m1_geometry_memo`、m1_legacyは無し）。
  - seed 200は、同じ分岐のseed 100の受入が`SEED100_ACCEPTED`に書かれるまで拒否される。
- 外側の手順とその検査はdocs（`docs/stage5/s5-19/`）に置き、Stage5の差分を戻しても残るようにする。復帰の分岐が旧sourceと旧schemaに接続できることを、VB-C4で確かめる。

### 4.3 run対応表（J-B2）

最終比較では、seed・条件・方式・source revision・run root・run名を明示した対応表を使う。ディレクトリを一括で集めない。復帰した場合、memoのrunは対応表から除き、保持だけする。

### 4.4 時間

- M-1なら約156時間（段階IIの実績から、§313.6）。memoの見積りは、VB-G3の実データの比で置き換える（1 stepの比をepochの比と同一視せず、validation・保存などの比率を分けて計算する）。
- **§356の見積り：** seed 42のepochの中央値は約1552〜1575秒で、内訳はtrain約1440〜1463秒、validation約110秒、save約0〜3秒である。memoの比（約0.52）は、forward・loss・backward・finalizeの区間だけに当てはまる。そのため、trainのうちその区間でない部分（データの読込み、optimizerのstepなど）の割合によって、1 runは約4.9時間（trainがすべて0.52倍）から約8.75時間（M-1と同じ）の間になる。1 seedの9 runで約44〜79時間。上限は、M-1でも収まる値を両分岐に使う：区間1が5400秒、区間2が37800秒。**seed 100（memo）の予算は108時間（388800秒）をユーザーが承認した（§357.5）。** この予算は、launcherの累計時間と残りのrunの見積りで次のrunを始めてよいかを決める「開始の可否の予算」である。抽出・照合・終了処理を含むsession全体の壁時計の絶対上限ではない。時間切れは区間ごとの上限（TERM、60秒後にKILL）で扱う。
- 見積りと停止の上限を分ける。各runの上限は、見積りに通常の変動の余裕を加えた値として、VB-G3の後・seed 100の開始前に固定する（段階IIは見積り約8.3時間に対して上限10.5時間）。点の見積りを少し超えただけでは問題としない。

## 5. 停止と、M-1への復帰（§313.7）

### 5.1 実行中の停止条件（seed 100・200）

次のどれかが起きたら、そのrunを既定の手順（TERM、60秒後にKILL、記録を保持）で止め、後続のrunへ進まない。自動の再実行・閾値の緩和はしない。

| 種類 | 条件 |
| --- | --- |
| 実行 | 非0の終了、OOM、非有限の値（既存の停止）、`geometry_memo_invalid`、その他の`S519Error` |
| 記録・契約 | 開始・終了の門の不通過、run記録・manifest・評価の契約の照合の失敗、`recompute`の記録が`m1_geometry_memo`でない |
| 資源・時間 | 既存の資源の門の不通過、runの停止の上限（§4.4）の超過、予算の超過 |

**既知の許容される揺らぎ**（問題にしない）：backwardの非決定性による勾配の小さな差、epochの時間の通常の揺れ（段階IIで前半と後半に約1.4%の差があった）、上限の中での見積りとの差。

### 5.2 seed 100の完了後の確認（seed 200の前）

構造と時間の記録だけで確かめる。性能値は見ない（K10-2）。

1. 9 runすべてが完了し、外側の照合と評価の契約の照合が通っている。
2. 全runの`recompute`が`m1_geometry_memo`、sourceがR_B、`geometry_memo_invalid`が0件。
3. 1 epochの時間・peakメモリ・RAMが、§4.4で固定した上限の中にある。
4. 停止・再実行の記録がない。

どれかが満たされなければ、§5.3の復帰を行う。満たされれば、確認の結果を報告して、seed 200の開始の承認を受ける。

### 5.3 復帰の手順（M-1。J-B3）

1. memoのrun（途中・完了とも）を`s5_19_formal_memo/`にそのまま保持し、正式比較には使わない。memoのcheckpointからresumeしない。
2. **復帰用のsource：** Stage5の内容を`75b794d`と同じにするcommit（R_Bで加えた・変えたStage5のファイルを`75b794d`の内容へ戻す。docsと記録は戻さない）を作る。その内容は、既存の`stage5_diff`の規則（`75b794d`との差がpinsだけ）で照合する。R_Bの`--recompute m1`を旧sourceと同じものとして扱わない。
3. seed 100・200の18 runを、固定の初期化から、`s5_19_formal/`に新しく作る（各20 epoch、計360 epoch、M-1で約156時間）。外側の手順は`m1_legacy`の分岐で使う。
4. 原因と復帰の根拠を記録する。memoの深い診断・改修は本題から分け、後に回す。

### 5.4 Aへ戻す判断（正式学習の前）

VB-G1〜G3の必須項目に合格できない場合、GPUの8時間または実作業の50時間を超える見込みになった場合、またはVB-G3の時間の比の代表値が0.9以上の場合は、延長を自動で適用せず報告し、A（M-1で段階III・IV）へ戻すかの判断を受ける。

## 6. 予算の記録（MB-R1）

| 区分 | 上限 | 含むもの | 含まないもの | 計り方 |
| --- | --- | --- | --- | --- |
| 実作業 | 50時間（§350.8） | 計画、実装、CPU検査、静的監査・結果監査（管理側）、修正の往復、文書の同期（両側） | ユーザーの実機の実行待ち、GPUの処理待ち、監査の順番待ち | 実装側は報告の節ごとの推定。管理側の作業時間は、監査の節に管理側の推定を書いてもらい、それを計上する。同じ時間を二重に数えない |
| GPU検証 | 8時間 | VB-G1〜G4の外側の手順の時間（launcherの開始から終了、KILLの猶予を含む） | 正式学習 | 外側の手順の時間の記録の合計 |

累計は報告の各節に書く。上限を超える見込みになったら、延長せずに報告する。

**現在までの記録（推定）：** 報告書の各節に累計を書く（§321.5の時点で合計約7.8時間／20時間、GPU 0時間／8時間）。これは総額の確定値ではない。

## 7. 手順と承認の区切り

| 段 | 内容 | 承認 |
| --- | --- | --- |
| P0 | 本計画（版2）の確認 | 管理側 |
| P1 | 実装とCPU検査（下の一覧） | P0の後、着手の承認 |
| P2 | 静的監査（VB-S）とCPU検査の結果の監査。§2.6の分類と、VB-G1〜G3のcase一覧・反復数・上限 | 管理側 |
| P3 | VB-G1・G2（GPU、合成） | 実行の承認 |
| P4 | VB-G3（GPU、限定の実データ。読取りの範囲の照合を含む） | 実行の承認 |
| P5 | memo方式の受入、seed 100・200の外側の手順（両分岐）、時間の見積りと各runの上限 | 管理側の受入とユーザーの時間予算 |
| P6 | seed 100の9 run → 確認の区切り（§5.2） → seed 200の9 run | 各段の実行の承認 |

**P1の対象（§315.4。VB-Sの監査の範囲と同じ）：**

| 区分 | ファイル |
| --- | --- |
| 本体 | `Stage5/stage5/s519/geometry_memo.py`（新規）、`model.py`、`trainer.py`、学習の契約と`requested`の記録（`config.py`または`records.py`）、resumeの照合（`state.py`／`run_state.py`の該当箇所）、`Stage5/train_stage5_s5_19.py`、`train_stage5_s5_19.sh` |
| 検査 | VB-C1〜C2のCPU検査、既存のCPU回帰の該当箇所の更新 |
| 門 | R_B用のsource・A-CMPの照合（既存の照合とは別の名前） |
| GPU検証の道具 | VB-G1〜G3の検証script（既存のG比較の検証器を、R＝M-1、Q＝memoの型として拡張する）と外側の手順。実行はP3・P4の承認の後 |
| 正式学習の外側の手順 | §4.2の新しい手順（両分岐）とその合成検査（VB-C4）。P5で監査を受ける |

## 8. 判断（§315.3の回答）

| ID | 回答（採用） | 本計画での反映 |
| --- | --- | --- |
| J-B1 | 補足追記を採用。区間はM-1、方式名`m1_geometry_memo`、M-2・M-3と区別、適用条件を明記、正式受入済みとは書かない | §1、Policy I-7の補足 |
| J-B2 | 出力先の分離を採用。対応表で比較、復帰時はmemoのrunを保持して除外 | §4.2、§4.3 |
| J-B3 | 旧source（`75b794d`相当）へ戻す案を採用。MB-R2の修正が条件 | §4.2、§5.3 |
| J-B4 | 正式学習で値の照合を行わない案を採用。常時の検査・異常停止・解放は維持、本番の設定自体の容量・時間・勾配も検証 | §2.1、§3.2 |
| J-B5 | V3の同じ3動画を候補に採用。読取りの範囲はP4で照合して提出 | §3.2 VB-G3 |
| J-B6 | 時間の比0.9以上で再判断に諮る目安を採用。集約の方法を測定前に固定 | §3.2 VB-G3 (r4) |

## 9. 未確認の事項

- 全9条件での成立（合成で確かめたのは4条件、§312）、実データでの時間の比と容量。
- 常時の検査5（入力の値の照合）の費用と、保持する入力の追加メモリ（推測で約20 B/点）。VB-G1で測る。
- torch 2.7.1の早期打切りの例外の型（`_StopRecomputationError`）。起動時と検証で確かめる。
- 座標演算のkernelの決定性は、合成の全caseのbitwiseの一致による。実データはVB-G3で確かめる。
