# Codex実装チャット向け：S5-19-0の確定方針共有と実装interfaceの静的調査依頼

作成日：2026-10-13（JST）  
最終更新日：2026-10-17（JST）  
版：2.2（2026-10-17：冒頭の後続許可の案内をR-2・R-3まで同期。2.1（2026-10-16）で案内を追記。依頼本文は版2（2026-10-15）のまま保持）  
管理：S5-16〜S5-20総括管理チャット  
状態：ユーザーが新規の専用調査チャットへ渡す静的監査依頼。実装・実測開始の承認ではない。

> **後続の限定許可への案内（2026-10-16追記。本文は当初範囲の履歴として保持）**：本依頼の禁止範囲は版2時点のものである。その後ユーザーは、R-1（固定train_core／validationの`point_cloud/frame_order`に限った集計値の集計と、その準備）だけを許可した。範囲はPolicy §1の例外と、調査管理書§9.11〜9.13を参照。
>
> **2026-10-17追記**：その後、R-2（データを読まない実行環境の記録）が許可・実施され、R-3（合成点群による動画単位のGPU計測。計測専用harness、計画とharnessの事前確認が条件）が、R-2の後に行うものとして許可された。範囲は現行Policy §1と調査管理書§9.16〜9.19を参照。R-4、学習経路への研究実装、学習の許可ではない。

## 1. 受領時の前提

あなたは、本プロジェクトの会話履歴・過去のZIP閲覧経験を持たない、新規のCodex専用調査チャットです。まず下記の入口文書からプロジェクトと開発規則を把握し、S5-19-0の確定方針に沿ってStep6のinterface設計に必要な静的監査を行ってください。「実装チャット」という呼称でも、今回の担当範囲は文書・ソースの調査と報告書作成です。

ChatGPTプロジェクトのsource・会話履歴・過去チャットの知識へアクセスできるとは仮定しません。同じrepositoryを開いている場合はrepository内の文書・ソースを参照し、添付だけの環境では入手できた範囲を明示してください。以下のrepositoryパスはroot相対です。同梱文書名は本依頼書と同じdirectoryを指します。

### 1.1 背景と管理上の位置づけ

Stage 2〜4で生成するpseudo-3D点群とteacher v7のラベルを入力として、Stage 5はPointNeXt-Sによる大腿骨point-wise segmentationを行います。最終的なFL測定・体重推定への接続を目指しますが、現行の点評価・2D断面幾何を臨床FL精度とは扱いません。

S5-16 Step0、S5-17の評価整備、S5-18の損失比較は完了しています。S5-18のCE＋Diceには点指標の改善がありましたが、今回の構成・データ・条件で総合採用基準を満たさず、S5-19の開始lossはCEです。将来の構造に対するDiceの有効性を否定する結論ではありません。現在はS5-19-0でwindow間特徴共有を設計しており、本監査結果をS5-19-0調査チャットへユーザー経由で戻します。新しい管理階層や採用判断を独自に設けません。

### 1.2 読む順序と優先関係

1. Repositoryの`CLAUDE.md`と適用される`AGENTS.md`等の指示を確認してください。作業は許可されたrepository内に限定し、ホスト実データへアクセスしません。今回の制約は通常開発より狭く、構文検査を含むテスト実行も不要です。コミットはユーザーが行います。
2. `docs/stage5/README.md`、`docs/stage5/stage5_revision_management_record.md`の0〜3章・6章とD-036・D-038〜D-043を読み、全体工程・封印・開発上の決定を把握してください。
3. 同梱`stage5_s5_19_policy.md`（2026-10-13更新）を読んでください。現在有効なS5-19ユーザー確定方針の正本で、変更履歴はありません。
4. 同梱`stage5_s5_19_0_research_management.md`（v1.39）の冒頭の現行判断案内、§8.22、§9.5〜9.10を読み、既存監査の根拠は§4.8〜4.13を必要に応じ参照してください。
5. `docs/stage5/s5-18/stage5_s5_18_summary_report.md`と`docs/stage5/s5-17/stage5_s5_17_summary_report.md`で成果・限界・継承契約を確認してください。詳細が必要ならS5-18管理書`docs/stage5/s5-18/stage5_s5_18_implementation_management.md`と詳細報告書の15.12〜15.17へ戻ってください。
6. `docs/stage5/FILES.md`、`docs/stage5/data_construct.md`と次項のソース入口を使い、§4の調査項目に関係する箇所を追跡してください。過去の全報告履歴を一律に再読する必要はありません。

管理書には当時の「未採用」「未決」「Step未着手」が履歴として残ります。最新Policyと後続採用判断を優先し、古いtoken幅64、自己除外標準、3条件、既存window Batch設定等を復活させないでください。`docs/stage5/s5-19/stage5_s5_19_0_research_handoff.md`は2026-10-08の調査開始時の依頼であり、現在の確定仕様・今回の報告先ファイルを上書きしません。上位の研究境界との矛盾が見つかれば、双方の根拠を挙げて報告してください。

同梱管理書は調査履歴のsnapshotとして保持しています。§9.10の「既存ZIP既読」および当時の送付前提は本依頼書v2で置き換えます。Policyの設計内容は変更していません。

### 1.3 ソース入口と資料がない場合

| 対象 | Repository内の入口 |
| --- | --- |
| Model・adapter候補・正規化 | `Stage5/stage5/models/pointnext_s_segmentor.py`、`pointnext_decoder_patch.py`、`norm_layers.py`、`model_factory.py`（後3件も同directory） |
| Dataset・collate | `Stage5/stage5/datasets/pseudo3d_pointcloud_dataset.py`、`Stage5/stage5/datasets/collate.py` |
| Window・入力正規化 | `Stage5/stage5/utils/frame_windows.py`、`Stage5/stage5/utils/feature_normalization.py` |
| Training・loss・validation集約 | `Stage5/train_stage5.py`、`Stage5/train_stage5.sh`、`Stage5/stage5/training/losses.py`、`Stage5/stage5/training/val_aggregation.py` |
| Inference・evaluation | `Stage5/infer_stage5.py`、`Stage5/evaluate_stage5.py` |
| S5-18固定条件・既存検証のソース | `Stage5/checks/real_h5/run_stage5_s5_18_arm.sh`、関連する`Stage5/checks/`内のソース。実行しない |
| PointNeXt・OpenPoints | `Stage5/external/PointNeXt/`以下。複数コピーやsubmoduleがあり得るため、実際のimport先とrepositoryメタ情報を静的に追跡し、名前だけで採用版を決めない |

過去の`S5-19-0_docs_2610111837.zip`・`S5-19-0_shareFiles_2610091552.zip`の既読・存在は前提にしません。ローカル文書・ソースを優先し、ZIPが入手できない場合は管理書による過去監査の引用と現在ソースの直接確認を区別してください。別名ZIPがあっても過去snapshotと同一とは仮定しません。不足資料はファイル・目的・影響を報告し、調べられる範囲は継続してください。依存取得やprivateファイルによる補完は行いません。

最終報告書`stage5_s5_19_0_report_to_policy_chat.md`はStep6終了後の作成予定です。本監査の成果物は§6の専用報告書であり、S5-19-0全体の最終報告を代わりに作成・上書きしません。

## 2. 現在の目的と進捗

S5-19は同一動画のoverlap window間で特徴量を共有し、大腿骨point-wise予測のFP・FN・予測不一致の改善可能性を検証する構想です。Context不足が原因と証明されたわけではなく、過学習・video-level shortcut・誤予測の一貫化も検討対象です。

Stage5の用途は大腿骨断面を覆うROI候補の提示、精密輪郭処理・立体構築はStage6以降の構想です。出力N×2・既存SegHead・point-wise CEを保持し、今回新しいdenseROI生成やBBox headへ変更しません。

S5-19-0は実装前調査・仕様策定です。Step1〜5は完了、Step6の①実装構成/interfaceを検討中です。全条件の実装、テスト、学習が完了／許可された状態ではありません。

## 3. 調査で変更しない確定条件

| 要素 | 確定仕様の要約 |
| --- | --- |
| 対照 | 新しい動画単位C0。既存S5-18 CE runで代用しない |
| 実験枠 | C0＋C1-1〜4＋C2-1〜4の9構成、各seed42/100/200、20動画epoch＝27run。今回実行しない |
| 位置1 | Decoder最終token→同じ最終特徴へfusion |
| 位置2 | SA4 token→SA4 fusion→FP1〜4再開 |
| 位置3 | FP1後token→FP1後fusion→FP2〜4再開 |
| 位置4 | SA3 token→SA4とFP1を通常処理→FP1後fusion→FP2〜4。SA3自体への融合ではない |
| Token／context | 1token/window、mean+max→Linear→LN、幅32。C1自己包含均等mean、C2自己包含Q/K/V/O MHA・4head/幅8、残差・post-LN・FFN全オン。詳細はPolicy |
| Fusion | 残差point fusion、hidden32、最終Linear weight/biasのみfusion内zero-init。初回context勾配0と更新後を分ける |
| Backbone | 単一weight-shared PointNeXt-S／GN8／既存Headを全windowへ再利用。初回内部window Batch b_w=1、各window実N・padding-free逐次 |
| Graph・再開 | 各windowで取得／融合地点まで処理し、token・target・再開stateをgraph付き保持。全動画token後にcontext、各windowへfusionして後段再開。Full-gradient維持 |
| Batch・loss | 1動画/Batch、蓄積2訪問Batch。2動画group全体ΣS/ΣZ。動画間contextなし、GT validityと実点存在を分離。10更新境界を保持 |
| 入力／推論 | Frame_order基準16frame/stride8/tail、point_indices、既存softmax確率mean aggregation。点削減／複製・implicit dedupなし |
| 初期値・学習 | 固定GN転移初期artifact・共通初期tensor、AdamW lr1e-3/wd1e-4、FP32、AMP/augmentation/schedulerなし。詳細・hashはPolicyで確認、checkpointを今回開かない |
| 評価・採否 | Policy §6.2〜6.6のAP/Dice/P/R／P0診断、集計・数値・判定分岐を保持。調査側で閾値／epoch／seed／実験数を変更しない |

Checkpoint/recomputeと同点数window並列は検討候補であり、具体有効化・API・並列数は未確定です。逐次でもbackward用保存activationは動画内で累積し、1window分のVRAMで済むとは仮定しません。

## 4. 調査して報告してほしい事項

### A. 現在のコードと監査snapshotの対応

ローカルで閲覧可能な現在のソースと、入手できた共有snapshot／管理書の監査記録に差があるか、まず確認してください。既存のrepository情報・ソース・文書の静的読取りに限定し、fetch/pull・checkout・dependency install・import・GPU照会は行わないでください。

過去申告値はStage5 HEAD `6cb39dc3ae2dd09818052003ada578c9dae10db5`、PointNeXt `b7ec10fd8b9acdb1c3b18e557f0d3465eb919164`、OpenPoints `c237b59d1f6ca65d66bb53abed19434a2aa09eee`です。現在版と同一だと仮定しないでください。管理書§9.9の公式dataset調査は公開master／db31e0d固定版であり、実機dataset版一致は未確認です。

### B. 4位置の取得・保持・処理再開

各位置について、次を表にしてください。

- Source/target特徴・座標・点順のshapeとdtype、stage実在maskの供給元。
- 全window tokenの待合せ中に保持する最小state（skip・座標・特徴・sampling情報等）。
- 融合後のDecoder/Head再開地点と呼出し経路。位置4はSA3とFP1の両勾配経路。
- 既存`pointnext.*`所有・keyを維持できるか、二重登録やmutable stateの問題があるか。
- 明示的adapterで実現できる範囲と、追加関数等が必要な箇所。具体interfaceは提案として示し、まだ実装しないでください。

### C. 動画単位入力の接続

現在のwindow単位Dataset/index/loaderから、動画ごとのwindowリストへ接続する最小変更範囲を静的に整理してください。動画識別、window順、各実N、point_indices、frame対応、実点存在とteacher validityの分離を含めます。

B_v=1動画／b_w=1window／K=2を区別してください。現行Nmax0padding collateをそのまま動画内全windowへ使う案、固定24000点crop/複製への変更、GTでtokenを選別する案を基準にしないでください。

### D. Checkpoint/recompute・memoryの静的論点

既存custom ops、in-place処理、decoderのstate書換え、RNG/FPS等について、再計算時に元forwardと一致させるための論点を列挙してください。Non-reentrant checkpointは候補として検討できますが、利用可能と断定しないでください。

既存の許可文書にGPU型／容量、runtime版、点数/window数等の規模情報があれば、その出典と版を示してください。不足情報は未確認として返し、新たなhardware照会・データ集計を行わないでください。必要保存量・一時workspace・境界tensorを分け、概算できる量と実測が必要な量を明示してください。平均規模を最大規模やGB保証へ変換しないでください。

### E. 後続の最小検証計画

Interface決定前に確認すべき静的事項、実装後のCPU/GPU合成検証、限定実機確認を分けて提案してください。Logit/probability/gradient、zero-init更新前後、decoder再開、動画分離、同N Batchとのparity等の検証項目を含めます。今回検証を実行しません。実測が必要なら目的・対象・規模・必要権限を次の依頼候補として示してください。

## 5. 読取り・禁止境界

許可範囲は、今回渡す文書・repository内の関連既存文書・ローカルの許可されたソース／repositoryメタ情報・公開一次資料の静的読取りと、報告書の作成です。存在しない資料は不足と記録し、別のデータや重みで補わないでください。

以下は今回実施しないでください。

- モデル／Dataset／Trainer等のコード変更、実装着手。
- 新規test／benchmark／model forward、Python等で対象moduleをimportする検証。
- GPU照会／preflight／学習／再推論、hardwareを使う新規調査。
- Private H5・checkpoint・予測binary・元動画・private対応表の本文読取り。
- 新規データ集計、internal_testへのアクセス、split／class weightの再生成。
- OOMを仮定したdetach/no_grad token、AMP、sampling、window長、Batch/K、実験枠の自動変更。

ZIPを再参照する場合はファイル名／階層を先に確認し、必要文書・ソースだけを選択してください。H5読取り関数のソースを読むことと、関数を呼んでデータを読むことを区別してください。対象repositoryの適用される指示も遵守してください。

## 6. 報告形式

本依頼書と同じdirectoryに`stage5_s5_19_0_shared_backbone_static_audit_report.md`を作成し、作成日・最終更新日（JST）・版・状態・監査対象版を記載したうえで、次を含めてください。既存報告がある場合は内容を確認し、無断で上書きしないでください。

1. 受領したPolicy更新日と管理書版、確認できたコード版・差分の範囲。
2. 4位置の取得／保持／再開の一覧（ファイル・関数・行位置の根拠付き）。
3. 動画入力とshared moduleの推奨構成、既存部分・追加予定部分の区別。
4. Memory/checkpointの静的所見と未確認事項。性能・memory実測値を捏造しないこと。
5. 必要なinterface判断、後続の最小検証計画、追加情報の必要性。
6. 禁止事項を実施していないこと、報告の適用限界。

各所見を【文書確認】【コード確認】【理論導出】【提案】【未確認】に分け、過去実測は出典付き【既存実測】として扱ってください。新しい採用判断はこの調査で行わず、S5-19-0の本チャットへ報告を返してユーザーと確定します。通信先へ自動送信せず、ユーザーが持ち帰れる報告ファイルと要約を提示してください。

この依頼は、確定仕様を再設計する依頼でも、実装・実測・学習開始の許可でもありません。
