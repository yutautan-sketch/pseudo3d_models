# S5-19-0 調査チャットへの依頼: 同一動画のwindow間contextの再検討

> 2026-10-19管理注記：本書は調査開始時点の旧依頼書です。S5-19-0は調査・仕様策定完了としてクローズしました。現行仕様は[Policy](stage5_s5_19_policy.md)、次の担当向け資料は[実装引継ぎ](stage5_s5_19_implementation_handoff.md)、受領・配置は[受領記録](stage5_s5_19_0_receipt.md)を参照してください。本文の候補値を現行仕様として使用しないでください。

作成日: 2026-10-08（JST）  
最終更新日: 2026-10-08（JST）  
版: 1  
作成時HEAD: `6cb39dc`（受領時のHEADと差分は別途記録する）  
管理: S5-16〜S5-20総括管理チャット  
状態: **実装前の調査・議論・仕様提案依頼。S5-19のモデル仕様・実装範囲・実験条件は未確定。**

## 0. 依頼と到達点

あなたは、このプロジェクトの会話履歴を持たないS5-19-0の調査担当です。本書と参照資料から状況を把握し、S5-19だけを対象として、何を改善するために、どの情報を、どの単位で共有するかを再検討してください。

ユーザーは、S5-19がこれまででも大規模な変更になることを踏まえ、過去の構成案をそのまま実装する前に、具体的な処理の定義を調査・議論することを求めています。まず調査結果と比較可能な選択肢を提出し、管理チャット・ユーザーとの議論を経て仕様を決めます。S5-16に書かれたtoken次元やattention構成を、今回の確定仕様として扱わないでください。

S5-19-0はS5-19に追加する準備ステップです。S18-0等と混同しないでください。管理は既存の総括管理チャットに集約し、新しい管理階層は作りません。

**今回進めてよい作業:** リポジトリの文書・コード・共有済み集計の読取り、公開一次資料の調査、仮説・処理仕様・比較設計・検証計画・判断依頼の文書化。

**今回の依頼に含めない作業:** モデル・trainer・dataset等のコード変更、テストやベンチマークの実行、実機H5・checkpoint・private成果物の読取り、GPU preflight、学習・再推論、追加データ集計。必要なら対象・目的・実施量を提案し、別途範囲を確定します。既存のS5-18実行承認をS5-19へ流用しません。

最初の成果物は、本ディレクトリの`stage5_s5_19_0_report_to_policy_chat.md`です。調査・提案・質問をまとめ、実装着手は管理回答を待ってください。未決事項があっても、独立して調べられる部分は進めてください。

## 1. プロジェクトと現在地点

Stage 2〜4で作るpseudo-3D点群とteacher v7のラベルを使い、Stage 5でpoint-wise大腿骨segmentationを行っています。最終目的は大腿骨全長（FL）の測定ですが、現行のsegmentation指標や2D断面の幾何診断を、そのまま臨床FL精度とは扱いません。

- S5-16: Step 0と、loss → context → task再設計の方針を策定。
- S5-17: 共通の幾何評価器と、各frameの骨断面の2D広がりの診断。完了・クローズ済み。
- S5-18: weighted CEと同じCE＋positive soft Diceを比較。2026-10-07クローズ。
- S5-19: 同一動画内のwindow間contextを検討。今回のS5-19-0から仕様を再検討する。
- S5-20: task・headと座標系等の契約を再設計する後続段階。S5-19単独で出力taskを変更しない。

**S5-18の解釈:** 今回のPointNeXt-S構成・分割・条件では、CE＋Diceは固定epochすべてでpooled APと3水準のFPRでのrecallを改善し、TP0も同等または減少しました。一方、事前固定の総合基準は満たさず、機械判定は`keep_ce`でした。S5-19の開始時点のbase lossは`cross_entropy`です（D-043）。これは構造変更後のDiceの有効性や将来の再検討を否定しません。今回のcontext調査と同時にloss探索を追加するものでもありません。

S5-18は損失変更の検証です。その結果だけでcontext不足が証明された、あるいはcontextなら改善するとは解釈しないでください。

## 2. 読む資料と優先関係

次の順で読み、詳細は必要な箇所を参照してください。過去の未実施状態や推測を、後続の確定情報より優先しないでください。

1. [全体管理記録](../stage5_revision_management_record.md): 0〜3章、S5-17・S5-18の記録、6章の現行フロー、D-036・D-038〜D-043。
2. [S5-18全体報告書](../s5-18/stage5_s5_18_summary_report.md): 成果・限界・後続への引継ぎ。[管理書](../s5-18/stage5_s5_18_implementation_management.md)はloss・集約・採否・来歴の契約、[詳細報告書](../s5-18/stage5_s5_18_report_to_policy_chat.md)15.12〜15.17は最新の判断。
3. [S5-16方針書](../s5-16/stage5_s5_16_implementation_handoff.md): 2章、4.2、6.3、8.1.2、10.0・10.3、11、12.3。特に10.3は旧prototype案であり、以下の調査の出発点。
4. [S5-17全体報告書](../s5-17/stage5_s5_17_summary_report.md): 何を幾何として測れているか、S5-20への留保。
5. [学習・評価レポート](../stage5_pointnext_s_training_evaluation_report.md): S5-14〜S5-18の失敗像・指標・条件を必要に応じて確認。[FILES.md](../FILES.md)と[データ構成](../data_construct.md)は実装の入口。
6. [S5-18共有成果物](../../../research/stage5/s5-18/README.md): 比較・parity・T案照合・幾何の集計。原本JSONの数値と、表示上の丸めを区別する。

仕様の現行正本は全体管理記録と承認済み管理書、判断経緯は報告書です。矛盾があれば該当箇所を示して報告し、古い提案値を黙って復活させないでください。

## 3. 維持する境界・開発慣習

- train_core144、validation18、sanity3はtrain_core内。internal_test18はS5-20cまで封印する。分割・pin・teacher期待値を再生成しない。
- class weightは`[0.06023312732577324, 1.9397668838500977]`を維持。モデルは現時点でPointNeXt-S＋GroupNorm8。初期重み・入力条件等の詳細はS5-18管理書とlauncherを確認する。
- 180動画に臨床実測FLはない。`femur_traj_len`は臨床FLではない。mmスケールは元frame基準だが供給契約は未確定。pseudo-3D軌跡を物理的な骨の長軸と同一視しない。
- sweepは概ね一方向に骨全体をカバーするが、sweep方向と骨の伸長方向は直接対応しない。横断像・斜断面が主体で、dualtrackに由来する歪みもある。位置encodingの物理的意味を過大評価しない。
- 同一検査の複数ファイルを別単位とする限界（D-041）を維持。動画数144を独立な患者数144と読み替えない。
- 公開・共有するのは集計・真偽値・許可されたhash等。動画identity・alias・パス・個別値等のprivate情報を共有文書へ持ち込まない。
- `CLAUDE.md`等のプロジェクト指示を読む。workspaceからホスト実データへアクセスしない。実機実行とコミットはユーザーが行う。今回の文書作成に伴うコミットを勝手に実行しない。
- 文書には作成日・最終更新日・版・状態を記録。提案、コード確認、実測、推論、未確認を明示する。履歴は報告書、現行仕様は将来の管理書へ分ける。

## 4. S5-16で考えていた処理

### 4.1 対象と仮説

対象は**同一動画内のwindow間の特徴共有**です。任意のbatch間・異なる動画間に状態を持ち越す処理ではありません。

現行は、各16-frame windowを独立に処理し、最後に重複点の予測確率を平均しています。mean aggregationは予測の集約で、forward中の特徴共有ではありません。gradient accumulationも特徴共有ではありません。

旧案の処理順:

```text
同一動画の全window
  → 各windowのpoint backbone特徴
  → windowごとのtoken化
  → 同一動画のtoken間のcontext処理
  → 各windowの点特徴へcontextを融合
  → 既存segmentation head
  → 元point indexに沿った重複予測の集約
```

仮説は、局所的に骨と似る頭蓋骨・足・腹部輪郭等のstructured FPを動画内の他情報で区別すること、不明瞭なwindowのFNや重複点での予測不整合を減らすことです。これらは期待であり、実証済みではありません。

### 4.2 旧構成案と確定度

| 項目 | S5-16の案 | S5-19-0での扱い |
| --- | --- | --- |
| backbone特徴 | head直前のdecoder特徴`[B,N,D]`をadapterで取得 | 実コードで取得位置・shape・点対応を確認する |
| token化 | mask付きmean/max pooling＋linear、原則1 token/window | 何の情報が残るか、骨信号が埋もれないかを比較する |
| 次元・位置 | 64次元、window順序／相対frame位置encoding | 提案値。定義と根拠を再検討する |
| context | `none`／`mean`／`attn`。attentionは1層4 headとpadding mask | 候補。attentionを前提に結論を作らない |
| fusion | FiLM、zero初期化で開始時に恒等写像 | 接続位置、初期出力と勾配の挙動を定義する |
| head | 既存segmentation head | S5-19ではtask出力を変更しない |
| wrapper | 共通interfaceとPointNeXt固有adapterを分離 | 別backbone・S5-20の別headへの接続可能性を維持する |

旧10.3案はOpenPoints内部を変更せずadapterで特徴を取得する方針です。4.2.5には、中間特徴へのアクセスに不可欠ならPointNeXt固有修正を許容しadapterへ隔離する留保があります。必要性をコードで確認し、最小の境界を提案してください。

### 4.3 比較と学習の骨組み

- C0: 動画単位sampler、contextなし。sampler・update単位の影響を分離する必須対照。
- C1: mean-context。単純な全動画特徴共有の効果を確認。
- C2: attention-context。参照先を変える処理が単純な平均を上回るか確認。

S5-18のCE runとcontext付きrunだけを比較して、差をcontextの効果としないでください。C0とS5-18の差は、学習単位変更等の影響として別に扱います。

旧案は1動画の全windowを1つの処理単位にし、約2動画ごとにupdate、3 arm×20 epochを候補としていました。動画ごとのwindow数・点数が異なるため、これは最終条件ではありません。point-weighted正規化と、動画を等重みで平均する方法を混同しないことが必要です。

第一選択は、全windowの特徴抽出からcontext・fusion・lossまで勾配を通すfull-gradient方式です。メモリ不足ではまず勾配を維持するcheckpoint/recomputeを検討し、`no_grad`でtokenを作る2-passへ自動fallbackしません。後者は別の学習条件として判断を求めます。

### 4.4 当時からの懸念

- 当時の平均window数は約4〜5という推定で、attentionとmeanの差が小さい可能性がある。S18-4ではtrain_core144に630 windowという実測があり、平均は約4.38。平均だけから最大数や分布は推測しない。
- 既存所見では、特定の時間区間だけを見失う失敗像は強く支持されておらず、明瞭なwindowからの補完仮説の根拠は限定的。
- FPの重複window間不一致がTNより大きいという支持材料もある。ただし、整合する誤予測が増えても成功とはいえない。
- 1 tokenへ多数の点を圧縮すると骨信号が埋もれる、max poolingではartifactが支配する可能性がある。
- 撮影条件・crop・点密度・座標の癖を動画単位で覚えるshortcutと過学習に注意する。

## 5. S5-19-0の調査手順

### Step 1: 現行処理の監査

文書の概念図と実コードを照合し、入力からloss・予測集約までを図示してください。

入口は`Stage5/stage5/models/{base_segmentor,pointnext_s_segmentor,model_factory,pointnext_decoder_patch}.py`、`datasets/{pseudo3d_pointcloud_dataset,collate}.py`、`utils/frame_windows.py`、`training/val_aggregation.py`、`Stage5/train_stage5.py`、`Stage5/evaluate_stage5.py`です。実際の推論関数やOpenPointsのローカル参照先はコードから追ってください。

確認項目: featureのshapeと点対応、window順序・overlap・tail、可変点数とpadding、正規化・既存のwindow内global feature、学習時と推論時の差、初期重み転移、optimizerのupdate単位、現行の集約と来歴契約。未読の外部コードの挙動を推測で断定しないこと。

### Step 2: 失敗像と仮説を対応付ける

共有済みのS5-14〜18の所見から、structured FP、FN、window間disagreement、過学習について、観測事実／想定する原因／contextで改善できる条件／反証となる結果を表にしてください。

S5-18の改善と基準未達は両方記録し、「損失変更が効かなかったのでcontextが必要」と短絡しないこと。新しいデータ集計が必要な論点は、既存情報だけでは未確定と記し、必要な集計の目的と範囲を提案してください。

### Step 3: 関連手法の一次資料調査

動画／点群の局所特徴の要約、階層的context、attention、条件付き特徴変調等について、今回の入力規模に関連する必要最小限の候補を調べてください。論文原文・公式実装を参照し、リンク、確認日、根拠箇所、今回との相違を記録します。一般的なベンチマークの改善を、本データでの改善保証にしないこと。

meanとattentionを中心に、window拡大やglobal pooled feature等がより単純な対照になるかを検討します。候補を増やした分だけ全条件を学習する計画にはしません。公開調査にprivate情報を送らないでください。

### Step 4: 処理仕様の選択肢を定義

各候補について、少なくとも以下を数式またはshape付き疑似コードで示してください。

- どの特徴をtoken化し、何をpooling対象・mask対象にするか。
- token内で少数の骨点の情報をどう保持するか。推論時に得られないGTを使わないこと。
- overlapで同じ元点が複数tokenに寄与すること、window長・点数・動画長の違いをどう扱うか。
- window順序、相対frame位置、pseudo-3D座標のどれを位置情報とし、何の不変性を要求するか。
- 全動画を参照するか、近傍を参照するか。オフライン推論と逐次／因果的推論の要件を区別する。
- mean-contextの正確な集約式、attentionのmask、fusionの位置と式、初期化と勾配の流れ。
- `none`を本当にcontext無効の対照にする方法と、C0/C1/C2で共有する処理。

### Step 5: 公平な比較・評価の設計

loss、初期重み、学習順序、動画数・window数・valid点数、gradient accumulationと正規化、update数、計算量を表にし、何を揃え何を差として残すかを提案してください。

主指標はAUPRC・同一FPRのrecall・動画別paired差分を中心とし、TP0、structured FP、window間disagreement、train–validationの乖離等を組み合わせます。S5-16の「過学習の開始が早まらない」「C1とC2の差が小さい」は未定量です。具体的な判定方法・閾値・未定義時の扱い・固定epoch／補助bestの役割を実験前に提案してください。S5-18の閾値を自動転用しないこと。

C1とC2が同程度なら単純なC1を優先するという旧方針、採用条件を満たさなければS5-20はcontextなしで進みinterfaceを維持するという方針も、判断案に含めます。S5-19の検討を行う方針と、その構成を後続へ採用する判断は別です。

### Step 6: 実装境界・検証・資源計画

コードは変更せず、変更対象と順序を提案してください。

- feature adapter → tokenizer/context/fusion → 動画単位dataset/samplerとtrainer → `predict_video()` → 評価・来歴・比較への接続を、検証可能な単位に分ける。
- context=`none`の点対応・window構成・final labelの完全一致、logit/probabilityの事前固定`atol/rtol`、集約指標の整合を計画する。
- 可変window数mask、padding追加に対する不変性、動画間混入防止、全windowへの勾配、初期fusion、checkpoint再読込み、初期重み転移の維持を検証する計画を作る。
- full-gradientのVRAM・時間見積りは計測と推定を分ける。S5-18の単一windowのVRAMを全動画保持の実測とみなさない。将来の小／中央値／最大規模の実機preflight案を示すが、今回は実行しない。
- 旧「約2動画/update」「3 arm×20 epoch」「約1.1〜1.5 unit」は見積りであり、実行承認ではない。必要な実施量・停止条件を再提示する。

## 6. 初回報告の構成と管理判断事項

`stage5_s5_19_0_report_to_policy_chat.md`に次をまとめてください。

1. 受領時HEAD、参照資料、コード監査の結果、旧案との相違。
2. 観測事実と仮説、採用候補の処理図・仕様・根拠資料。
3. 推奨案と代替案の比較（期待する効果、情報損失、過学習、計算量、実装量）。
4. C0/C1/C2の比較契約、指標と判定案、parity・合成検証・実機preflightの計画。
5. 未確定事項、必要な追加情報、管理側への判断依頼。各項目に選択肢・推奨・影響を書く。
6. 次の実装チャットへ渡すために、何が決まれば仕様を固定できるか。

質問だけの一覧や大規模な候補列挙で終わらず、既存情報から決められる推奨案を示してください。一方、未計測事項や公開研究からの類推を実証済みとは扱わないでください。

本ステップの完了条件は、調査結果と論点が管理側で確認され、次の仕様策定・実装計画へ進む判断ができることです。コードや学習結果の完成はS5-19-0の完了条件ではありません。
