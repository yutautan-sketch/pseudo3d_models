# S5-19 実装・検証管理書

| 項目 | 内容 |
| --- | --- |
| 作成日 | 2026-10-20 JST |
| 最終更新日 | 2026-10-25 JST |
| 版 | 32（S19-4e-2受入・4e-3着手可） |
| 管理責任 | S5-16〜S5-20総括管理チャット |
| 実装担当 | S5-19実装チャット |
| 状態 | **S19-0〜S19-3・S19-4a〜4d受入済み（報告書§12・§17・§19・§23・§25・§29・§35・§41）。S19-4eを4e-1〜4e-5に分割して実装中（§42.1）。4e-1受入済み（実装・静的監査の範囲、§45）。4e-2受入済み（実装と提示されたCPU合成検証の範囲、§49）。4e-3の実装・構文確認・静的確認へ着手可。** CPU合成検証（ユーザー実行、run `20261025T104759Z`）：自己検査50件pass、V1は30ID・229件すべてpass（`collection_complete`・`all_required_pass`とも真）、回帰10件pass（run `20261025T104902Z`）。GPU検証、実artifact・private読取り、正式学習は未承認 |

## 1. 文書の役割と運用

本書は、S5-19本番の**現行の実装・検証方針、ステップ、完了条件、進捗**をまとめる正本である。方針や状態が変わったときは該当箇所を更新し、最終更新日・版・状態を書き換える。提案、判断依頼、管理回答、修正の経緯、実行ログは本書に蓄積せず、[報告書](stage5_s5_19_report_to_policy_chat.md)へ追記する。報告書の提案のうち管理回答で採用されたものだけを、本書へ同期する。

| 文書 | 役割 |
| --- | --- |
| 本書 | 現在何を実装・検証しているか、どこまで実行してよいか |
| [報告書](stage5_s5_19_report_to_policy_chat.md) | 計画の提案、判断依頼、管理回答、実装・検証・実機実行の証跡と履歴 |
| [Policy](stage5_s5_19_policy.md) | S5-19の確定仕様の正本。本書・報告書と食い違う場合はPolicyを優先する |
| [実装引継ぎv5](stage5_s5_19_implementation_handoff.md) §10〜11 | 採用済みのS19-0〜11と、他文書との対応 |
| [検証仕様版8](stage5_s5_19_0_s6_4_verification_matrix.md)、[資源計画版6](stage5_s5_19_0_s6_5_resource_plan.md)、[実施計画版7](stage5_s5_19_0_s6_6_execution_plan.md)、[実行予定CSV](stage5_s5_19_execution_schedule.csv) | 確定済みの詳細仕様と固定予定 |
| [全体管理記録](../stage5_revision_management_record.md) | Stage 5全体の判断（D-043：base lossはCE、D-044：S5-19-0クローズ） |

完了済みのS5-19-0の[調査管理書v1.74](stage5_s5_19_0_research_management.md)と[総括報告](stage5_s5_19_0_report_to_policy_chat.md)は設計根拠であり、本書・報告書とは分ける。旧archive、旧依頼書、返却時点の候補値で現行Policyを上書きしない。

## 2. 目的と変更しない確定事項

同一超音波動画の16-frame／stride8／tail windowの間で特徴を共有し、大腿骨point-wise segmentationのFP・FN・同一元pointでの予測不一致が改善するかを、C0を対照として検証する。context不足が失敗原因だとは確定していない。性能改善を前提にしない。

以下はPolicyで確定しており、本書の範囲で変更しない。

- 初回比較はC0＋C1-1〜4＋C2-1〜4の9条件。C1/C2は自己windowを含む。自己window除外は後続の独立実験要因とする。
- C0は動画単位の新規対照であり、S5-18のCE runで代用しない。
- 位置4はSA3からtokenを取得し、FP1後へ融合する（SA3そのものへは融合しない）。
- base lossはweighted CE（D-043）。動画別backward、Batch=1動画、K=2訪問Batch、正規化A、更新境界の10項目（Policy §3.4）を維持する。
- M-1でfull-gradientを維持する。detach、精度変更、window削減、M-3への自動切替は行わない。
- 初期化、Config、厳密load、epoch完了時の保存とresumeはPolicy §7.2に従う。
- 既存R-1〜R-3は参考根拠であり、本番の全9条件の検証完了や性能改善の証拠として扱わない。
- 検証はV0（静的）→V1（CPU合成）→V2（GPU合成）→V3（限定実データ）の順に進め、前段の必須項目がpassしない限り次へ進まない。
- 正式学習はseed42/100/200、各20epoch、27run・540epoch。seed42の初期9epochも正式結果として保持し、再初期化しない。
- internal_testの封印を継続する。

第1回管理回答（報告書§8、2026-10-20）で次を採用した。Policy・詳細仕様の該当箇所は2026-10-21に同期済み（報告書§9.1）。

| ID | 採用事項 |
| --- | --- |
| Q1 | 毎epoch、validation集約中に点単位指標（pooled・動画別AP、Recall@FPR1/5/10、hard Dice/P/R、TP0）、window不一致、M=1／M≥2層別を計算・保存する。frame存在・instance検出・FP空間分類・P0幾何は固定epoch5/10/20と補助bestの保持予測から事後に計算する（再推論なし、必須評価は省略しない）。固定epochの領域診断がそろうまで正式比較完了としない。sanity3は固定epochの別表で、採否集計に混ぜない。固定epochと一致する補助bestは、その固定epochの成果物（validation＋sanity3）・診断を参照する別名とし、再推論・再診断しない。固定epoch以外の補助bestはvalidation専用で、sanity3を追加推論しない（Q1-a・R2-1） |
| Q2 | 比較・採否ロジック（入力schema、判定関数、最小CLI、合成fixture）はS19-4で実装、S19-5で静的監査、S19-6で43IDとは別の追加検証（A-CMP-1〜12、seed方向の期待caseを含む。R2-3）として合格を確認する。合格は正式初期9epochの開始条件。S19-11で実結果へ適用する |
| R2-2 | Step 0のsplit manifestとepoch完了manifestを区別する。hash参照は一方向：評価成果物→checkpoint→coverage→評価来歴→epoch完了manifest。評価来歴はepoch完了manifestのhashを持たず、epoch完了manifestがそのepochの全ファイルのhashを持つ（実施計画版7 §5） |
| Q3 | 専用サブパッケージ`stage5/s519/`と専用CLI（`train_stage5_s5_19.py`／`.sh`、`infer_stage5_s5_19.py`）。旧経路はS5-19 checkpointを拒否する（メタ情報とcontext keyの両方で識別）。幾何CLIへのS5-19用profile追加は可、既存profileの挙動は保持し回帰確認する |
| Q4 | V-INF-3はV1とV2の両方で必須。段階別ID数はV1 30、V2 19、V3 2（V1・V2共通7、V1・V3共通1）、ユニーク43 |
| Q5 | sampler順列は`s519-sampler-v1`（派生seedで初期化した専用CPU `torch.Generator`＋`torch.randperm`、全動画index順を基準）。global RNGは新規開始時にrun seedで初期化して保存し、resumeでは最後に復元する |

## 3. 基準版と作業環境

| 項目 | 内容 |
| --- | --- |
| S19-0で確認したリポジトリHEAD | `69a23192febd79e35bbdee4e24d0810f79794a18`（作業ツリー：S5-19文書2件が未コミットで変更済み。コードの変更なし） |
| 調査時点の基準 | Stage5 `6cb39dc3…`、PointNeXt `b7ec10fd…`、OpenPoints `c237b59d…`（gitlink `db31e0d…`とtree同一） |
| 基準との差 | Stage5のパッケージとCLI（`Stage5/stage5/`、`Stage5/*.py`、`Stage5/*.sh`）に差分はない。差は`checks/`へのR-1〜R-3スクリプトの登録、研究成果JSON、文書のみ。詳細は報告書§2 |
| 実行環境 | 本チャットのworkspaceはtorchを持たない。実行は実機で行い、runtimeの版は各検証の来歴として記録する。R-2の記録（torch2.7.1+cu128、RTX5090）を現在の実機と同一視しない |

## 4. 実行してよい範囲（現時点）

| 作業 | 状態 |
| --- | --- |
| 文書・既存ソースの静的読取り、計画文書の作成 | 許可済み（S19-0） |
| 本番コードの変更：S19-1 | **承認済み**（報告書§12.3）。実装、`py_compile`、静的確認まで。完了時に静的監査を依頼する |
| 本番コードの変更：S19-2 | 実施・受入済み（報告書§17〜19） |
| 本番コードの変更：S19-3 | 実施・受入済み（報告書§23、コード実装・静的監査の範囲） |
| 本番コードの変更：S19-4 | **コミット完了確認後の着手承認済み**（報告書§23.3）。学習・推論・評価・記録の統合、比較・採否ロジック・fixture、検証harnessの実装・構文確認・静的確認まで。完了時に監査を依頼する |
| workspaceでの`python3 -m py_compile` | コード変更後に実施可 |
| CPU合成検証（V1）、GPU合成検証（V2） | 未許可。全体V0の通過後、それぞれ実行範囲を確認する |
| 初期artifact・S5-18 checkpoint・validation H5の読取り（V3、R-4） | 未許可。対象、pin、読取りkey、上限を実行計画で固定してから |
| 正式学習 | 未許可。V3通過と開始枠・許可がそろってから |

## 5. ステップと完了条件・状態

ステップの定義は実装引継ぎv5 §10.1を正本とする。A〜D、V0〜V3、検証IDは既存文書の識別子をそのまま使う。

| ステップ | 内容（要約） | 完了条件 | 状態 |
| --- | --- | --- | --- |
| S19-0 | 開始前確認・実装計画 | 実装範囲、依存関係、43検証項目の対応、未解決事項を提出し、管理確認を受ける | **受入済み**（報告書§12、2026-10-21）。本番コード・検証結果の受入ではない |
| S19-1〈A〉 | 動画入力、共有backbone、adapter、C0 | point paddingなし、全非空window保持、空動画の訪問、小windowの事前停止、既存state key、SA3取得とdecoder listの所有を静的確認 | **受入済み**（報告書§17、コード実装・静的監査の範囲。コミット`bab0e55`）。実行検証は未実施 |
| S19-2〈B〉 | 共通tokenizer・fusion、C1四位置 | source/target対応、GT非依存のmask、M=1、zero-init、特徴リストの保持と再利用を静的確認 | **受入済み**（報告書§19、コード実装・静的監査の範囲）。実行検証は未実施 |
| S19-3〈C〉 | C2、Config、初期化、state契約 | parameter数、保存key、共通初期tensor、構造・学習契約hash、不一致の拒否を仕様と対応付ける | **受入済み**（報告書§23、コード実装・静的監査の範囲）。実行検証は未実施 |
| S19-4〈D〉 | 学習・推論・評価・記録の統合、比較・採否ロジックと合成fixture、検証harness・fixture | 学習・評価・保存・再開の経路がそろい、43検証項目と比較・採否の追加検証を実行できる状態。実行結果はまだ合格としない | **実装中**：4a〜4d受入済み（§25・§29・§35・§41）、4eは4e-1受入済み（§45）、4e-2受入済み（§49。V1全229件pass）、4e-3は着手可、4e-4〜4e-5は未着手。V2・V3・A-CMPは未実行 |
| S19-5〈V0〉 | 全体静的監査 | 実行を妨げる指摘を解消し、対象コード・fixture・期待ID・出力形式を固定 | 未着手 |
| S19-6〈V1〉 | CPU合成検証、比較・採否ロジックの追加検証 | V1必須項目が全てpass。CPUでの保存・再開後の継続が完全一致。追加検証もpass（正式初期9epochの開始条件） | 未着手 |
| S19-7〈V2〉 | GPU合成検証 | V2必須項目がpass。M-1・最大規模L・K=2で全9条件がOOMなし、有効メモリ余裕10%以上 | 未着手 |
| S19-8〈V3〉 | 限定実データ検証（V-KEY-2実artifact、R-4） | 対象・重み・読取り範囲・上限を固定し、必須項目がpass、保留を解消 | 未着手 |
| S19-9 | 正式初期9epoch・予算確認 | seed42の9runのepoch1とcheckpointがそろい、残りの時間・容量・利用枠を確認 | 未着手 |
| S19-10 | 正式学習の完走 | 27run×20epoch＝540epochのcheckpoint・validation・来歴がそろう | 未着手 |
| S19-11 | 比較判定・総括・クローズ | 実装・検証・正式比較の完了を別々に確認し、管理受入を得る | 未着手 |

各段階で、実装完了（コードが存在する）、検証完了（必須gateの合格証跡がある）、正式比較完了（全27runと評価が成立する）を別々に記録する。fail、error、inconclusive、needs_review、not_runをpassへまとめない。

## 6. 現行の実装・検証計画

採用済みの枠組みは§2のQ1〜Q5。ファイル構成と責務の詳細は報告書§3.3、43検証項目の対応表は§4.2（件数はQ4に同期済み）、Q1〜Q5の具体化は§9.2〜9.6。

評価ディレクトリ・`diagnose-s519`の入力契約・hashの生成順は報告書§11.1〜11.2（§9.2を修正）、A-CMPの期待caseは§11.3、旧経路guardは§9.4（`model_factory._extract_state_dict`の1か所、管理側で妥当と確認済み）。

S19-4までに反映する補足（報告書§12.2）：(1) A-CMP-2cの例を、他の改善条件を満たしseed方向だけで不成立になる値（例：`(+0.016, 0.0, −0.0001)`）へ補正し、2dも具体化する。(2) epoch完了manifestが参照する一時予測・旧暫定bestの正式な整理と不正な欠損を区別する方式（永続保持物と整理可能な予測、整理記録、resume・監査時の照合対象。過去manifestは書き換えない）を合成検証とともに提示する。

S19-1の実装方針・境界・静的確認項目は報告書§13。

S19-4の残務（報告書§17.2）：resume時に、checkpointの完了epoch＝`epoch_record.epoch`、samplerの`next_epoch`＝完了epoch＋1、履歴・epoch完了manifestのepochの一致を照合する。他epochの正しいrecordへの差替えを拒否するcaseをV-SR-3に含める。

S19-3のC2・Config・固定seed入口・初期artifact厳密load・初期state hash・state契約はコード実装・静的監査の範囲で受入済み（報告書§23）。実artifact読取り・実行検証は未実施。

S19-4の残務（報告書§20.4・§23.2）：global RNGの初期化時点とbackbone構築時の乱数消費との関係を学習契約で固定する。logits・lossの有限値検査、optimizer構築後／状態復元後の設定検査、checkpoint書込み・epoch完了manifestと復元順を接続する。§22.2の負例をharnessへ含め、zero-init直後の上流勾配0（V-GRAD-1）と更新後のwindow間勾配伝播（V-GRAD-2）を分けて検証する。

非阻害の補足（報告書§23.2）：`requested.run_seed`にもboolを除く整数型の検査を揃えることを推奨する。S19-4の入口・保存記録の統合時に対応し、`42.0`等の負例をV-SR-3へ含める。実際に使用する`training_contract.run_seed`は厳密検査済み。

S19-2の非阻害の補足（報告書§19.2-1〜3）：

| 項目 | 内容 | 担当・期限 |
| --- | --- | --- |
| adapter入口の厳密検査 | `region_a`／`split_region_a`／`resume`のpositionを、演算（encoder実行）より前に厳密な整数1〜4として検査する（`True`・`1.0`を位置1として扱わない） | S19-4の負例fixture作成まで |
| tuple長・再開state長 | `split_region_a`で区間A出力の長さ（位置1〜4で1／9／7／8）と再開state長を明示検査し、負例fixtureの誤構成と意図した失敗を区別する | S19-4の負例fixture作成まで |
| docstring | `S519Context`の「the mean has no module」を「parameter・state keyを持たない」の意味へ修正 | **対応済み**（S19-3の差分、報告書§20） |

S19-4c／4dへの出力契約（報告書§28.2・§29.2）：全体指標は`overall`配下を使用する。M1／M2plusの空・教師なしの層は`videos`と`undefined_reason`のみで、`pooled`等を持たないため明示分岐する。未定義を0置換せず、各動画のwindow不一致内訳と全体集計を区別して記録・比較へ渡す。4eで記録・読戻し時の理由・件数保持を検証する。

## 7. 固定予定と台帳

[実行予定CSV](stage5_s5_19_execution_schedule.csv)（36セグメント・27論理run・540epoch、全行planned）は固定予定として変更しない。arm順は`C0 → C1-1 → C2-1 → C1-2 → C2-2 → C1-3 → C2-3 → C1-4 → C2-4`、seed順は42→100→200。実際のrun／attempt、完了epoch、停止理由を管理する台帳は、S19-4で実装する保存manifestに基づいて別ファイルとして作る（予定CSVを書き換えない）。

| 区分 | 予定 | 完了 |
| --- | --- | --- |
| 論理run | 27 | 0 |
| epoch（checkpoint・validation） | 540 | 0 |
| 検証ID（V1〜V3で使うもの） | 43 | 0 pass |
| 比較・採否の追加検証（A-CMP、案） | 12 | 0 pass |

S19-4のsampler復元時には、checkpointの完了epoch、epoch_record.epoch、next_epoch＝完了epoch＋1、履歴・manifestを相互照合する。他epochの正しいrecordへの差替え拒否をV-SR-3へ含める（報告書§17.2）。

S19-4aの非阻害の補足（報告書§25.2）：

| 項目 | 対応 | 担当・時点 |
| --- | --- | --- |
| 教師なしwindowのゼロ損失のoverflow回避 | **対応済み**（`(flat * 0.0).sum()`、報告書§26） | 負例（大きな有限logits）は4e |
| labelsのshape検査 | **対応済み**（flatten前に`logits.shape[:2]`と照合、報告書§26） | 負例（`[N,1]`等）は4e |
| 正式学習入口への契約接続 | 正式CLIでM-1を固定、optimizer構築後・復元後の`check_optimizer`、新規開始時のmodel構築・初期artifact読込み後の`seed_global_rng` | 4cで接続、4eで検証 |

Q4c-1（報告書§31.3、条件付き採用）：teacher v7の入力preflightは、S5-19専用の読取り専用`input_check`を4eで追加して実施する。封印・role確認の後に実際のS5-19入力を既存と同じ期待値ファイル・照合規則で検査し、入力・期待値・検査コードのhashと結果を記録する。学習CLIの正式入口で検査成功と対象の一致を確認し、古い結果や別入力の結果を流用しない（接続計画は報告書§32.2）。検査したH5の内容SHA-256と`input_content_fingerprint`を記録し、正式入口で再計算して一致を確認する。path・identityの一致だけを内容の一致とは扱わない（§33.3、§34.2）。検査の実行は既定の実データ読取り承認に従い、正式初期9epochの前提条件とする。


### S19-4cから後続への補足（報告書§35）

- runの成果物確定は`run_complete`で判定し、後続の`attempt_end`の欠落・失敗と区別する。4eでは両記録の間の失敗も検証する。
- `file_bytes`の非負整数（bool除外）検査と、現存fileの実sizeとの照合を補強推奨とする。整理済みfileの公開時sizeは維持する。
- 全payloadのweights-only読戻しとstrict load、確定処理の各失敗境界・再試行、整理後のdisk見積りは報告書§34.4に従い4eで検証する。


### S19-4dの受入条件と遠隔FP（報告書§37）

S19-4dはR1・R2、R3a（幾何判定のseed順依存解消）、R4a（必須指標のseed集計・評価集合と除外理由）、順位表示の対応を確認し、実装・静的監査の範囲で受入済み（報告書§41）。4eではseedへの失敗・未定義の割当て交換による判定不変性、比較集計と集合の照合、共有からの動画対応情報除去を検証する。評価・順位の成立と最終選択の確定を区別し、最終判断は`final.status`で行う。`formal_comparison_complete`が真でも退化保留により`final.status=pending`となるcaseを含める。

遠隔FPはP0の`n_gt_frame_far`＋`n_gt_absent_frame`（FP点数）とする。GT近傍FPと分類不能FPは加算しない。4区分・総FP点数・分類不能率を比較結果に併記し、総FP=0の率は未定義とする。同一GT・座標系・既存距離規則・固定評価集合を維持する。非悪化は3seed平均でC0の1.05倍以下、C0=0なら候補も0とし、分類不能率の新たな拒否閾値は設けない。Policy・検証仕様への同期と4eのcase追加は実装チャットが行う。


### S19-4e-1受入と4e-2の着手範囲（報告書§45）

4eの5段階分割は維持する。4e-1はR1〜R4と追加自己検査への対応を確認し、実装・静的監査の範囲で受入済み。自己検査50 caseは受入時点で未実行（その後、V1 launcher内で50件passを確認、§49）。自己検査の成功は正式検証の合格ではない。43IDの網羅と各caseの実装・実行・合格を区別する。

文書同期済みで4e-2の実装へ着手可。範囲はCPU stub backbone、合成H5・合成artifactのfixture、V1の各script、4c・4dの記録関係のcase、既存dummy testの回帰一覧の実装・構文確認・静的確認。4e-1の一覧・結果schema・比較器に接続する。自己検査および後続検証の実行は既定のgateと承認範囲に従い、private読取り・学習開始の追加承認は行わない。

実装チャットの報告（報告書§46）：FX-STUB（custom opをCPUで再現せず、OpenPointsの2 methodを検証processだけで置換）、合成H5・合成初期artifact・合成CLI run、V1の30ID・229 case全件の実装（1 process 1 ID、自己検査gate付きlauncher）、既存dummy test 10件の回帰一覧。提出時点は構文確認と静的照合のみ（その後の実行結果は§47・§49）。確認事項Q4e2-1（FX-STUBの範囲）・Q4e2-2（合成CLI runの置換範囲）を提示。受入は監査による。

### S19-4e-2の監査と修正（報告書§47・§48）

Q4e2-1（FX-STUBの範囲）・Q4e2-2（合成CLI runの置換範囲）は採用可。CPU stubの成功を実PointNeXtの数値・勾配の成立とは扱わず、合成runの成功をsplit契約・role・実artifactの通過とは扱わない（V2・V3／`input_check`で確認）。初回V1（run `20261025T102501Z`）のfail 1件はテスト側のwindow期待値（24 frameは2 windows）による。R1（window期待値）・R2（G判定のcheckpointなし3回・3組によるL-1、異常の伝播）・R3（検証seedの固定、fixture内容hashの記録）・R4（文書同期）を修正済み。収集完了、全必須合格、実装受入、正式検証gateの通過は区別する。新runでV1全229件の結果を確認してから再監査とし、4e-3への移行はその後の判断とする。

### S19-4e-2受入と4e-3の着手範囲（報告書§49）

再監査でR1〜R3は解消、R4は本管理書の同期で完了。V1（run `20261025T104759Z`）は30ID・229件すべてpass、自己検査50件pass、回帰（run `20261025T104902Z`）10件pass。source hash・結果ファイルhash・fixture内容記録・`verification_seed=519`を管理側が照合済み。R2の対象11 caseは`noise_total=0`・`T=1e-5`で合格したが、これはCPU stub・固定fixtureでの値であり、V2の閾値へ流用しない。

受入は4e-2の実装と提示されたCPU合成検証の範囲に限る。S19-4全体の完了、S19-5以降の正式検証手続きの完了、実PointNeXt backboneの成立を意味しない。Q4e2-1/2の方式採用と留保（§47.4）は維持する。

4e-3（V2の各script：実PointNeXt・合成点群による位置・zero-init・勾配・負例・動画分離・resume・推論・容量）の実装・構文確認・静的確認へ着手可。GPU実行の承認は別途とし、実artifact・private読取り・正式学習の追加承認は行わない。internal_testの封印を継続する。
