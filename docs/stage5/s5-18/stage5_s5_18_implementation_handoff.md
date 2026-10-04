# S5-18 実装チャットへの依頼: 限定loss比較（weighted CE 対 CE＋soft Dice）

作成日・最終更新日: 2026-09-29  
版: 1  
作成時HEAD: `74a24be`（受領時のHEADと差分は別途記録する）  
管理: S5-16〜S5-20総括管理チャット（D-038）  
状態: **新規実装チャットへの初回監査・仕様提案依頼。実装仕様・GPU実施量は未確定、実データ処理・GPU実行は未承認。**

## 0. このチャットへの依頼と初回の到達点

あなたはS5-18の実装担当です。この文書だけで着手し、参照先を必要な順に読んでプロジェクトを把握してください。
総括管理チャットが方針・実施量・採否・受入を担当し、実装チャットがコード監査・仕様提案・実装・検証・報告を担当します。小さな修正ごとに新しい管理チャットは作りません。

**初回は、リポジトリ内の文書・コードと共有済み集計の読取り、仕様・実装計画・判断依頼の作成まで進めてください。**
`stage5_s5_18_report_to_policy_chat.md`を本ディレクトリに新規作成し、9章の初回報告を提出してください。
初回の調査で見つかった曖昧点には具体案を付け、管理判断が要る点と通常の実装判断を分けてください。
本依頼を、未確定のloss仕様でのコード変更、実機入力監査、GPU preflight、学習・再推論の開始承認と解釈しないでください。
管理側が初回報告を確認して実装・合成検証の範囲を確定し、その結果と実機計画を確認してGPU実行を別途承認します。

## 1. 最初に読む文書と優先関係

1. [全体管理記録](../stage5_revision_management_record.md): 0〜3章、5章S5-17、6章現行フロー、D-004・D-036〜D-041。現行の状態と全体方針の正本。
2. [S5-17全体報告書](../s5-17/stage5_s5_17_summary_report.md): 成果・限界、特に2章、5〜9章。S5-18に引き継ぐ評価器と再利用前の改修。
3. [S5-16 v3](../s5-16/stage5_s5_16_implementation_handoff.md): 10.0、10.2、11、12.2。S5-18の比較方針。過去の前提は下記の訂正を適用する。
4. [S5-17管理書](../s5-17/stage5_s5_17_implementation_management.md)、[報告書](../s5-17/stage5_s5_17_report_to_policy_chat.md): 入力・封印・共有契約、報告書15.7〜15.8の後続条件。必要な詳細だけ参照。
5. [Step 0報告書](../s5-16/stage5_step0_report_to_policy_chat.md): 35〜38章を中心に、受入・pin・分割・class weight・同一検査重複の訂正を確認。
6. [評価レポート](../stage5_pointnext_s_training_evaluation_report.md): 9.10〜9.13。数値的根拠。[FILES.md](../FILES.md)、[データ構成](../data_construct.md)でコード・出力を確認。

**古い記述を現行の開始条件に戻さない:** Step 0とS5-17は完了・クローズ済み。B′分割、封印、class weight、teacher期待値を再生成しない。
180動画に臨床実測FLはなく、`femur_traj_len`は断面重心の正規化座標での軌跡長である。層化の第2軸は臨床FLではなくGT陽性frame数へ訂正済み（D-039）。
S5-17の幾何量は骨断面の2D広がりであり、臨床FL精度ではない。mm/pixelの供給契約は未確定のまま。
古い凍結文書の未実施・臨床FL前提と現行判断が衝突したら、後続の承認済み判断を適用して差異を報告する。

## 2. プロジェクトの位置づけと今回の仮説

Stage 2〜4で作るpseudo-3D teacher v7 H5をStage 5のPointNeXt-Sへ入力し、点単位の大腿骨segmentationを学習するプロジェクトである。
最終的には骨全長の推定を目指すが、Stage 5の実用精度・production採用には到達しておらず、Stage 6は未着手。
S5-15ではR0長期学習でin-sampleへの適合とvalidationの汎化不足を観測し、100〜200 epochへの延長を見送った。
Step 0でtrain_core144と封印internal_test18を分け、S5-17では既存予測を用いたCPU幾何診断と共通評価器を実装した。

**H18:** CE＋Diceは単に閾値0.5の動作点を移すだけでなく、validation AUPRCと同一FPRでのrecallを改善するか。

| arm | loss | 比較の位置づけ |
| --- | --- | --- |
| A | weighted CE | train_core144で新規学習する比較基準 |
| B | 同じweighted CE＋λ×positive soft Dice | lossだけを変える改修案 |

両armは同じS3DIS転移初期重みから開始し、旧R0 checkpointからの継続学習はしない。旧R0 50 epochの結果は参考値であり、A armの代用にはしない。
S5-19ではDice採用ならCE＋Dice、それ以外はCEをbase lossとする。S5-19のcontext比較はlossの採否にかかわらず実施方針を維持する。

## 3. 固定条件・封印・共有

| 項目 | 現行契約 |
| --- | --- |
| データ | teacher v7、train_core144（sanity3を含む）、validation18。internal_test18はS5-20cまで封印 |
| split | pin済み`s5_16_bprime`。権威は`Stage5/stage5/config/split_contract_pins.json`。train_core identity先頭16桁`fa8429e30b7c8724`、validation `de3f3d513fc0bf41`は説明用で、照合には完全hashを使う |
| class weight | `[0.06023312732577324, 1.9397668838500977]`。Step 0のtrain_core専用値を両armで固定。再算出・調整しない |
| モデル・入力 | PointNeXt-S＋GroupNorm 8、intensity/confidence、`bbox_noncontour_ignore`、label smoothing 0 |
| 初期化 | 同じS3DIS転移初期重み（既存記録のSHA-256先頭`55ec6e6b…`）。実機計画で完全hash・読取り経路・同一性を確定 |
| 最適化 | AdamW、lr 1e-3、weight_decay 1e-4、grad_clip 10、seed42 |
| window・評価 | window16／stride8／tail、paddingなし。評価augmentationなし、mean probability集約、2クラスargmax（同値background） |
| その他の実効条件 | R0の回転なしを引き継ぎ、augmentation、scheduler、batch、勾配蓄積、window順序等は現行コードから列挙して両armで揃える。未確認の既定値を黙って採用しない |

- 全データ経路で、pin→registry→manifest→明示リストと用途別許可集合を確認し、対象データの解析前にguardする。名前にidentityがない成果物にはhash付きcoverageが必要。
- 新規学習はtrain_coreのみ。旧checkpointはinternal_testを学習済みであり、S5-20cでもその18件での評価は禁止。validationをloss定数・prior・class weightの算出に混ぜない。
- identityは既存`split_identity`を再利用し、timestampの全trailing数値・case形式を扱う。部分一致・独自正規表現・未知ファイルのdirectory fallbackを使わない。
- 共有は許可された匿名集計・hash等のみ。H5・PLY・checkpoint・元動画ID・座標・動画別のprivate値・対応表は共有しない。stdout・例外・一時ファイルも同じ境界を守る。
- 旧train／validationをまたぐ同一検査は4グループ、両集合合計17ファイル。validation側の正確な件数は未確認で、17/18ではない。動画単位の比較を独立検査単位の検証と同一視しない。
- 実測FL付き5例（D-040）は別作業。S5-18学習中のアノテーション方針は保持するが、学習・較正・方式選択・採否には使わず、固定方法の探索的比較とmm換算確認の補助に限る。
- 管理用開発コンテナから実機の`/mnt/data`を探索しない。実機作業は承認済みコマンドをユーザーが実行し、共有結果で確認する。

## 4. 冒頭タスク: 共通評価器の再利用改修

S5-17で受入済みの仕様を保ちながら、新runへ適用するために次を設計・実装する。初回は設計案を報告する。

1. S5-15固有のrun識別、best6／last50、launcherのvalidation hashへの依存を一般化する。新runの学習split、初期checkpoint、epoch、評価集合、実効config、生成revisionを追跡できる来歴を設計する。任意の値を渡して検査を無効化する設計にしない。
2. producerがprivate記録生成時に完全hashと対象集合を結びつけるcoverageを保存する。動画別identityはprivate側、共有は成果物hash・集合fingerprint・件数等のみ。集約artifactを解析してから自己承認しない。
3. S5-17で補完が必要だった(e)、BBox整合性、複数instance、matching誤差を含め、共有JSONの仕様と項目の対応を合成テストで確認する。既存結果・凍結値を上書きしない。

幾何コアは副次診断へ再利用する。(c)主・(b)(d)副のS5-17記録は保持し、(b)(c)を独立の支持と数えない。
新run間の比較で使う表現・後処理・定数の固定方法を事前提案し、armごとに都合のよい条件を選んで比較しない。
mm評価・S5-20のtask再設計・Stage 2のdualtrack改修は今回の範囲外。

## 5. lossと学習・評価経路の監査事項

### 5.1 現行APIと勾配蓄積

主な入口は`Stage5/stage5/training/losses.py`、`Stage5/train_stage5.py`、`Stage5/train_stage5.sh`。
概念上のCompositeLossは`(logits, labels, valid_mask) → loss`だが、現行APIは`forward(output, batch) → dict`である。
現行CEは`loss`・`loss_sum`・`loss_normalizer`・`ce_loss`・`valid_point_count`を返し、trainerはmicrobatchの`loss_sum.backward()`後、蓄積したnormalizerで勾配を割る。
weighted CEのnormalizerは単なる点数ではなくvalid labelのclass weight合計であり、全ignore時は0として扱う。

- CE-onlyのloss・勾配・optimizer updateを既存実装と同等に保つ。
- Diceのwindow平均とCEのpoint-weighted集約をどう組み合わせるか、数式とコード経路を提案する。安易に共通normalizerへ乗せ、Diceが意図せずclass weight合計で再重み付けされる実装にしない。
- accumulation末尾の端数、batch内のwindow、valid点数差、全ignore、negative-onlyを区別する。all-ignoreの除外・optimizer stepの扱いも明記する。
- CE・Dice・λ×Dice・合計のhistory集計単位を明記し、合計と各項を突合できるようにする。歴史的CE runの意味を黙って変えない。

### 5.2 Diceの仕様（GPU学習前に1方式へ固定）

positive softmax確率に対するsoft Diceをwindow（microbatch）単位で計算し、valid点のみを用いignoreを除く。
overlap重複点はwindowごとにCEと同じ露出として扱い、annotation依存samplingや重複除去を追加しない。
negative-only windowには次の2案があり、既定値として勝手にD0を採用しない。

| 案 | negative-onlyの扱い |
| --- | --- |
| D0 | Dice項を除外してCEのみ |
| D1 | smoothing付きDiceを定義し、negative-onlyのFPにも勾配を与える |

CPU合成テストで、有限値、all-zero/all-oneに対応する確率の境界、FP増加時のloss・勾配方向、GT陽性windowでの挙動を確認する。
Diceの分母形式、εの位置・値、λ、reduction・蓄積単位を提案し、validation結果を見る前に管理側で固定する。GPUでD0/D1・ε・λを探索しない。
class weightとDiceの不均衡補正の重複、確率校正への影響は限界として記録する。

### 5.3 checkpoint選択・評価・既存checker

- 現行trainerの`best_metric`既定値は`iou_femur`で、同点時更新も確認が必要。S5-18の「validation AUPRC最大、同値なら早いepoch」と同じではない。
- window指標とmean集約後の動画評価を区別し、checkpoint選択に用いるAUPRCの定義・入力・保存時点を明記する。AUPRC未取得時にloss等へ黙ってfallbackしない。
- threshold-free checkerは`Stage5/checks/real_h5/check_stage5_class_weight_threshold_free.py`等を参照する。既存だから安全・そのまま適用可能とは仮定せず、split/coverage/点対応/出力境界を監査する。
- 旧`export_anonymized_stage5_metrics.py`、`check_stage5_effective_run_config.py`、S5-15 P1 manifest auditには封印期間中の使用禁止が記録されている。新しい監査でguard済み経路を具体化するまで実機で呼ばない。「匿名化」だけで読取りが許可されるわけではない。
- parity用のmanifest・実効configを必要とするが、上記禁止経路をそのまま使って収集しない。

## 6. 比較計画と採否（確定事項と提案値）

| 項目 | 方針・状態 |
| --- | --- |
| 比較 | A/Bの2 arm。主要因の変更はlossのみ、同一初期重み・seed・データ・学習条件 |
| 学習量 | **20 epoch×2 armは提案値。** 約0.7 unit、GPU preflight1回も開始前に確定。1 unitは旧R0 50 epochの4,500 update。train_coreのupdate数・時間・メモリは未実測 |
| checkpoint | 現行案の主比較は固定epoch {5,10,20}、毎epoch保存。学習長確定時に整合を確認。補助bestは両arm共通でvalidation AUPRC最大、同値なら早いepoch |
| 主指標 | validation AUPRC、FPR 1%/5%/10%でのrecall。pooledと動画別paired差分の中央値・勝敗数を併記 |
| その他 | 閾値0.5でのF1/IoU/recall/FPR・TP0、AUROC、ECE、windowと集約後の差、ignore上positive率、sanity3別表、幾何副次診断 |
| 採用条件 | AUPRC改善、FPR3水準のうち2つ以上でrecall改善、動画別AUPRC差の中央値が正かつ過半で改善、TP0非増加、幾何指標非悪化 |
| 不採用・保留 | 閾値0.5だけの改善は動作点移動として不採用。微差等で判定不能ならCE維持。単一run・seedの限界を明記 |
| 停止 | NaN/Inf、loss差以外の実効条件不一致、manifest/config不一致。epoch3以降にvalidation TP0が18/18なら停止・報告 |

**開始前に具体化する判定契約:** 固定epoch3時点をどう総合して採否を決めるか、改善・同値・非悪化の許容差、幾何副次指標の選定と非悪化の定義、TP0の定義、AP計算法、FPR固定時の閾値・同点処理、GT陽性/陰性がない動画の扱い、ECEのbin設定・計算単位。
従来checkerと同じ定義を優先し、不足を初回報告で列挙する。後付けで有利なepoch・指標だけを選ばない。
幾何の非悪化は補助的な悪化防止条件であり、FL精度の採用条件へ読み替えない。

## 7. 開始前の方針改訂と範囲外

全体管理記録の原則6はDice等を当面追加しない方針、D-004はCE基準の履歴である。
D-036に従い、**S5-18の限定CE対CE＋Dice比較を許す適用範囲の改訂を、新decision IDで管理側が確定する必要がある。**
初回報告に改訂案を付けるが、既存decisionを上書きせず、初回監査を改訂完了や学習承認と扱わない。

Focal、Hard Negative Mining、weight探索、backbone変更、context導入、task変更、特徴削除、回転比較の再開、100〜200 epochへの延長、production変更は範囲外。
実行量を使い切るためだけの追加runは行わない。

## 8. 実装・検証ステップ案

以下は初回報告で具体化する案であり、一括した実行承認ではない。

| ステップ案 | 内容 | 次へ進む条件 |
| --- | --- | --- |
| S18-0 | 本文書の読解、コード監査、未決仕様・decision改訂案・実行計画の初回報告 | 管理側が実装仕様と実施範囲を確認 |
| S18-1 | 共通評価器の再利用改修、coverage生成、共有項目検査 | 合成契約で来歴・guard・出力・従来計算との整合を確認 |
| S18-2 | CompositeLoss、trainer/history/configの接続 | CE-only parity、Dice・ignore・negative-only・蓄積・数値境界のCPU合成検証 |
| S18-3 | 新run用manifest、固定checkpoint比較・AUPRC best選択・評価経路 | loss以外のparity、同点規則、集約と分母、出力境界を検証 |
| S18-4 | 実機入力確認・GPU preflight | 対象・読取り量・GPU量・出力・停止条件を管理承認後にユーザー実行 |
| S18-5 | A/B学習と固定した評価 | ε/λ/D0またはD1・epoch・採否規則・GPU量を確定し管理承認後に実行 |
| S18-6 | paired結果、採否・限界、S5-19のbase loss、記録同期 | 管理側の受入・クローズ |

実装承認後の通常のコード修正・合成テストは、その承認範囲内でまとめて進める。環境不足は未実行として報告し、実機用の合成テストコマンドを提示する。
実データ・GPU作業は合成検証と区別し、同じ入力の反復読取りや条件探索を無断で増やさない。

## 9. 初回報告に含めるもの

報告先: `docs/stage5/s5-18/stage5_s5_18_report_to_policy_chat.md`（実装チャットが作成）。

1. 理解したプロジェクト・現行状態、参照HEAD・作業ツリー、読んだ文書と旧記述との差異。
2. 現行loss→trainer→勾配蓄積→history→checkpoint→評価の経路と、変更対象ファイル。
3. 共通評価器の再利用設計、producer側coverage、共有集計項目、旧禁止経路を迂回せず契約を守る方法。
4. Dice数式・ε/λ・D0/D1・全ignore・reduction・蓄積の具体案と、合成テストで選ぶ根拠。未確定値を明示。
5. A/B parity、固定epoch・AUPRC best選択、指標・採否規則の具体案と未決事項。
6. 原則6・D-004の適用範囲改訂案、実装・検証ステップ、CPU/GPU実施量・停止条件・出力の提案。
7. 「コードで確認」「文書上の方針」「実機未確認」「推論」を区別した判断依頼一覧。ユーザーに求める情報は最小限にし、ID・private内容の共有を求めない。

S5-17同様、現行仕様・状態だけを保持する管理書と、履歴・判断依頼・実行結果を追記する報告書を分ける。
初回は報告書を先に作り、承認後に`stage5_s5_18_implementation_management.md`へ現行方針を同期する。未承認の提案を確定事項として管理書に書かない。
コミットはユーザーが実行する。必要時は差分を確認して対象を限定したコミットコマンドを提示する。
