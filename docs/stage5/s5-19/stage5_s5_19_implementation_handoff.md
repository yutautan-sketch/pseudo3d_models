# Stage 5 / S5-19 実装チャットへの引継ぎ

| 項目 | 内容 |
| --- | --- |
| 作成日 | 2026-10-18 JST |
| 最終更新日 | 2026-10-23 JST |
| 版 | 5（報告書§37に伴う参照版の同期） |
| 状態 | **S19-0〜11の計画を総括管理でユーザー採用済み。新規実装チャットへの引継ぎ準備。本番実装・検証・正式学習は未実施** |
| 読者 | 既存Stage5ソースを把握しているが、S5-19-0の議論を知らない実装担当 |
| 最初に読む正本 | [Policy](stage5_s5_19_policy.md)全文、[管理書v1.74](stage5_s5_19_0_research_management.md)の現行案内・§9.30〜9.40・§11.1 |
| 背景と限界 | [総括報告](stage5_s5_19_0_report_to_policy_chat.md) |
| 詳細 | [検証仕様版8](stage5_s5_19_0_s6_4_verification_matrix.md)、[資源計画版6](stage5_s5_19_0_s6_5_resource_plan.md)、[実施計画版7](stage5_s5_19_0_s6_6_execution_plan.md)。本番の現行状態は[実装・検証管理書](stage5_s5_19_implementation_management.md) |

本書は実装・検証・正式学習の仕様を引き継ぐもので、提示や転送だけでGPU/private読取り/学習を許可するものではない。実際に依頼者が指定した範囲で作業する。既に同じ範囲を許可されていれば再取得せず進める。まだ実装範囲が指定されていない場合の最初の作業は、文書/既存ソースの静的読取りと実装対象・検証計画の対応整理である。

## 1. 目的と優先順位

同一超音波動画の16-frame/stride8/tail window間で特徴を共有し、大腿骨segmentationのFP/FN/予測不一致が改善するかを検証する。context不足は未証明、性能改善を仮定しない。出力は既存[N,2] logits、既存Head・mean probability集約を維持する。head/ROI生成/臨床FL/taskの変更を追加しない。

優先は本パッケージの現行Policy→最新管理書の確定判断→採用済み詳細仕様→根拠の返却資料/旧文書。旧10/11 archiveや返却時v1.64、当初handoffの候補64次元/FiLM/3arm等で現行仕様を上書きしない。旧提案を復活させず、判明した矛盾は根拠を挙げて報告する。

## 2. 既存コードの前提と最初の確認

基準はStage5 `6cb39dc3ae2dd09818052003ada578c9dae10db5`、PointNeXt `b7ec10fd8b9acdb1c3b18e557f0d3465eb919164`、OpenPoints `c237b59d1f6ca65d66bb53abed19434a2aa09eee`（pointer db31e0dとtree同一という返却監査）。R-2記録はtorch2.7.1+cu128/CUDA12.8、RTX5090総約31.35GiB。現環境の版・dirty差分・import/build状況は過去記録と区別し、差があれば記録する。

| 既存パス（Stage5ルートから） | 役割・確認点 |
| --- | --- |
| `stage5/models/pointnext_s_segmentor.py` | prepareはpos/xだけ。現backboneを所有、出力[B,N,2]。既定nsample16/BNを実験条件と誤認しない |
| `stage5/models/pointnext_decoder_patch.py` | GNを通す既存decoder。各FPの構造を維持 |
| `stage5/models/model_factory.py` | 既存load既定strict=FalseをS5-19で無条件利用しない |
| `stage5/datasets/pseudo3d_pointcloud_dataset.py` | 既存sample indexは非空window。訪問母集合を全h5_pathsから作る |
| `stage5/datasets/collate.py` | 既存collateは可変Nをpadding。新契約では各window単独collateでpadding0 |
| `stage5/utils/frame_windows.py` | frame_order window/tail/元point対応を維持 |
| `stage5/training/val_aggregation.py` | point_indicesへ確率mean集約、2列argmaxの既存資産 |
| `stage5/evaluation/threshold_free.py` | 非補間AP・同点score・all-negative FPR等。追加指標/採否はS5-19仕様へ接続 |
| `train_stage5.py/.sh` | loss/更新・保存の既存資産。S5-18 launcherをそのままS5-19として起動しない |
| `infer_stage5.py`、`evaluate_stage5.py`、geometry関連 | 新動画単位経路と既存集約・診断を接続し、parity確認 |
| `external/PointNeXt/openpoints/...` | 静的読取りは可能。OpenPoints本体変更は初回対象外 |

必要な新helper名やファイル分割は実装時に選べるが、所有・state key・graph・数値契約を変えない。モデル/Dataset/Trainer等を既に実装したと扱わず、差分を具体化してからV0へ進む。

## 3. 9 presetと共通モデル

| preset | source | target | source/target幅 |
| --- | --- | --- | --- |
| C0 | なし | なし | 新規context moduleなし |
| C1-1 / C2-1 | Decoder最終 | Decoder最終 | 32/32 |
| C1-2 / C2-2 | SA4後 | SA4後 | 512/512 |
| C1-3 / C2-3 | FP1後 | FP1後 | 256/256 |
| C1-4 / C2-4 | **SA3後** | **FP1後** | 256/256 |

C1は自己包含mean、C2は自己包含MHA。自己除外は初回対象外。各presetは独立した単一fusionモデル。C0は独立window forwardと動画単位管理/更新で、S5-18のCE runを代用しない。

backboneはPolicy §2.1の全設定：width32、expansion4、radius0.1、nsample32、SA layers2/residualあり、blocks[1,1,1,1,1]/strides[1,4,4,4,4]、dp_fj/max、ballquery/normalize_dp、既存GN8/SegHead/dropout0。解決済み全構成をactive.backboneとhashへ含め、同shapeのradius/nsample差も拒否する。

共通tokenizerは段の実在点mean+max→Linear(2Ds,32,bias)→LN32。fusionは点ごとconcat[F,c]→Conv1d(k1,Dt+32,32)→GELU→Conv1d(k1,32,Dt)→out-of-place残差。最終conv weight/bias0。C2はQKVO幅32/4head、MHA1回、postnorm2LN、FFN32→128→32、r/n/f全オン、dropout0。初回presetの個別上書きは同値指定でも拒否する。将来用r/n/f切替の論理・無効module不在はPolicy §5.6/7.2で検証する。

理論追加parameterはC1位置1/2/3/4=5,280/67,200/34,176/34,176、C2=17,984/79,904/46,880/46,880。構築時に照合する。C0は0。新規moduleを無効なのに残してparameterを水増ししない。

## 4. adapter・動画graph・loss

adapterはnn.Moduleにせずbackbone二重登録を避け、既存`pointnext.*`を同階層に保持する。encoder.forward_seg_feat→既存decoder各FP→headを明示的に呼ぶ。C0だけは既存forwardをそのまま使う。decoderは特徴listを同shapeで書き換えるため、所有とコピーを明示し、位置4のSA3参照はFP1前に取る。

初回はGPU1枚、1run、Bv=1動画、bw=1window、K=2訪問Batch、num_workers0、FP32。既存Datasetを動画wrapper/samplerで包み、全動画indexを母集合として各動画の全非空windowをwindow_id順に供給する。M=0もidentityと空listで訪問枠へ残す。同動画全tokenが揃うまでsource/target/再開stateをgraph付きで保ち、context→fusion→後段を再開する。点方向に全windowを連結しない。

各動画の全window CE和S_vとclass-weight総和Z_vを作り、Z_v>0ならS_vでbackwardしてgraph解放。2訪問Batch group末に全gradをZ_Gで一度除し、clip10を一度、AdamW step。Z=0/端数/無教師/有限性/epoch終了の10項目はPolicy §3.4どおり。lossを予測確率mean集約後へ移さず、context sourceをdetach/no_grad cacheへ変えない。

GT valid_maskはloss用で、token実在maskはshapeから作る。M=1は通常演算、無教師の非空windowもcontext集合へ残す。Nw<768はcustom op前に停止、Nw<256の内部0点と区別。全動画が空なら既存Datasetの停止を診断する。sweepを物理的運動方向/骨軸と扱わない。

M-1：全学習動画・全9presetにwindowごとのnon-reentrant checkpoint(use_reentrant=False)。C0は入力→logits全経路、C1/C2はsource/target取得までの区間A、区間Bなし、規模別切替なし。再計算でもlist所有を守る。実行中OOMで方式/precision/window/B/Kを黙って変更しない。

## 5. 初期値・Config・保存/復元

初期artifactは`stage5_pointnext_s_s3dis_partial_init_groupnorm.pt`、SHA-256 `55ec6e6bcb39d58f398719b33826e80715a94bc6e7670d5b88623cd7c668438b`。欠損/不一致時にrandom fallbackしない。artifactの実key集合は未読なので、許可されたV3で初めて確認する。state dictを期待pointnext key集合/shape/dtypeと完全照合してpointnext部分へstrict load、新規部分だけ明示初期化する。初期化元からoptimizer/epoch/RNGは引継がない。

新規prefixはs519_context.{tokenizer,block,fusion}、C1はblockなし、C0はprefix自体なし。乱数はPolicy §7.2.3の`s519-init-v1`配列JSON→SHA-256先頭8byte→big-endian mod2^63、role/shape別CPU generatorと生成順序をそのまま実装する。独自にglobal seedだけへ簡略化しない。対応C1/C2・位置3/4・C2四位置の共通tensorを照合する。

requested/active config・active hash・training contract/hash・解決済みbackbone・parameter数・初期state hash・schema/runtime/コード来歴を記録。初期artifactのloadと学習済みS5-19のresume/推論入口は分け、後者はmodel全体strict load。構造と学習契約の不一致を拒否、読込み後optimizer設定/parameter対応も確認する。

resumeはepoch完了・validation終了・残勾配/集計消去後だけ。model/optimizer、next_epoch、counter、sampler/RNG、履歴/best、来歴を復元し、最後にRNGを戻す。変更可能設定は出力先と表示冗長さだけ、num_workers変更も拒否。epoch途中保存から再開しない。

保存は一時保存→hash/相互対応確認→epoch完了manifest公開。best/latestは参照で全540checkpointを保持。validationでは予測を一時出力して固定5/10/20または新bestなら保持し、最終best用の追加再推論を前提にしない。旧一時bestの整理は自run生成物だけに限定して記録し、固定予測・全epochcheckpointを削除しない。失敗はattempt IDを分離して原因と旧結果の扱いを残す。

## 6. 検証順と合格条件

| 段階 | 必須内容 | 境界 |
| --- | --- | --- |
| V0 | 全体差分をPolicyと対応、仕様逸脱と実行阻害を解消 | ここから先は実際に許可された範囲で実行 |
| V1 CPU合成 | Config/key/初期値、比較器自己検査、loss/更新、動画管理、sampler、CPU resume、指標合成例・停止/来歴 | PointNeXt CUDA opはstub。全必須pass前にV2へ進まない |
| V2 GPU合成 | 全9勾配/最大容量、四位置、zero-init前後、listとsource負例、動画分離、M=1、mask、GPU resume/推論（V-INF-3を含む） | R-3は代用しない。全必須pass前にV3へ進まない |
| V3限定実データ | 実初期artifact、R-4（旧新C0推論） | identity/pin/読取りkey/重みhash/実行上限/共有集計を事前固定、internal_test禁止 |

詳細43項目と個々の適用範囲は検証仕様版8が正本への対応表。決定的index/key/counter/hash等は完全一致。forwardはlogits/集約確率最大絶対差1e-5、loss相対差1e-6（参照0は比較も0）。loss等価性はCPU float64相対L2差1e-12。非有限値は比較前にerror。

Gは同じstate/fixtureでcheckpointなし3回・3組の最大noiseからT=min(2e-4,max(1e-5,2noise))、noise>1e-4ならinconclusive。parameter別・参照norm0・None/0・有限性の分岐を省略しない。Zは初回context上流のloss勾配tensor0で、最終conv/weight decayの変化を対象にしない。GPU複数更新後parameter差へGの基準を流用しない。

2列確率argmaxを正本とし、[0.5,0.5]はbackground、有限精度で厳密相補でない2列でもargmaxに従う。閾値近傍label不一致は条件を満たしてもneeds_review、例外passを設けない。source取り違え/list再利用の負例は正常対照を先に通し、未検出はinconclusive、無関係例外は成功ではない。

全9本番の容量は最大L/K2/M-1でGPU10%余裕。最大規模checkpointなしを全9条件で繰返す必要はない。時間は記録項目。実データでの追加時間計測をV3の正しさgateにしない。

R-4はvalidationのM最小/中央値付近/最大の異なる3動画、tieは固定manifest順、重複は次の未選択候補。共有R-1は集計のみなので、実機metadataがなければ必要なframe_order読取りを許可範囲へ明示。既存S5-18学習済み重みは旧新parity用で、正式C0初期化元ではない。

## 7. R-3実例を使う結果管理

[実例README](references/r3/README.md)にファイルhash・由来を記載している。

| 実例 | 参照すること |
| --- | --- |
| `references/r3/r3_runs/20261017T105121Z/invocations.jsonl` | 起動label、expected IDs、結果行範囲、exit code |
| 同runの`results.jsonl` | ID別schema、source/runtime/state、差・status、OOM/memory/time |
| 同runの`summary.json` | 欠損/重複/未知ID、error/review/not_run、OOM。**okでもOOM1件あり**という実例 |
| `20261017T085413Z/`の同名3ファイル | needs_reviewと主計測not_run。旧閾値を採用しない |
| R-3計画版7/自己検査転記 | 比較器/容量/schema/自己検査。転記を直接保存ログとは呼ばない |

実装環境の`Stage5/checks/dummy/check_dummy_s5_19_r3_video_memory.py`、`s5_19_r3_harness_modules.py`、`check_dummy_s5_19_r3_video_memory.sh`を参照し、2回目preflightのsource_sha256と照合する。これらコードは元返却ZIP/本パッケージに含まれない。S6-4用ID/schema/期待件数を新設し、41ID/30起動を固定値で流用しない。計測収集完了と全必須検証passを分離し、保留/未実行をpassへまとめない。既存R-3記録を上書きしない。

## 8. 正式学習・評価・資源

正式学習はV3通過と開始枠・許可を確認した後。AdamW等の値はPolicy §3.5、初期値は§3.6/7.2。追加loss・scheduler・AMP・凍結・lr探索・点削減/複製を導入しない。

[実行予定CSV](stage5_s5_19_execution_schedule.csv)は36セグメント・27論理run・540epoch。arm順C0,C1-1,C2-1,C1-2,C2-2,C1-3,C2-3,C1-4,C2-4。seed42の9runを各epoch1まで→予算確認→各2〜20resume→100/200は各1〜20。初期9epochも正式結果の一部で別pilotではない。予定statusを実行済みとしない。

各epochのvalidationでは元point確率mean後の点単位指標（AP/Dice/P/R/Recall@FPR・TP0）とwindow不一致（集約中に算出）を評価し、全epoch曲線を保持。frame存在・instance・FP空間分類・P0幾何は、固定5/10/20と補助bestの保持予測から事後に計算する（再推論なし、必須評価は省略しない）。sanity3は固定epochの別表。比較・採否ロジックは正式学習前に実装し、43IDと別の追加検証で合格を確認する（Policy §6.2・§7.5.1）。固定5/10/20・3seed平均/paired差、Q、補助best、退化/同程度/選択はPolicy §6.2〜6.6。数値は総括報告付録にも正確に転記してある。最高seedだけを選ばず、未完了候補を除いた最終勝者を作らない。

資源はGPU1枚/1run、RAM20%目安、disk残り必要量25%予備。初期9epochで学習/validation/保存時間を分け、残時間見積りへ25%予備。約11GPU日は合成の学習だけで確定予算ではない。利用枠・実容量・全体時間上限は未確認。資源不足・保存失敗・OOM等では停止/保留して記録し、設定を自動変更しない。

## 9. 修正・報告と受入条件

学習へ影響する修正は影響全runを共通修正版・初期状態から再実行する。表示のみや評価のみの修正は独立性を監査し、評価修正なら全対象指標/best/診断を揃える。保存予測がなければ再推論の計画・許可範囲・予算を別途固定する。旧/新結果を混ぜず、性能によるseed変更・再試行をしない。

各段階の報告は、対象版/差分、仕様と検証IDの対応、実行範囲/上限、結果/未実行/保留/失敗、hash/来歴、実資源時間、残課題を示す。privateの動画identity・点・予測・H5・重みbinaryを共有文書へ出さず、許可された集計とhashだけを共有する。R-4の具体identity等は実機側の非共有計画で保持する。

引継ぎの受入条件は文書と実装の対応が示され、後続検証を同じ仕様で実施できること。本番実装の完了、全必須検証の通過、全27run/540validationと固定評価の成立、Step5採否結果の確定は各々別に記録する。今回、context有効性・本番成立を確認済みと報告しない。

## 10. 採用済みの実装・検証ステップ（2026-10-20）

ユーザーが総括管理チャットで以下のS19-0〜11を採用した。Policy §7.5と実施計画（現行版7）の順序を実装管理用に分割したもので、モデル・比較条件・合否基準の変更ではない。**S19-0は本番実装の開始前確認であり、完了済みの調査段階S5-19-0とは異なる。** A〜D、V0〜V3、検証IDは既存文書の識別子としてそのまま保持する。

### 10.1 ステップと完了条件

| ステップ | 実装・検証内容 | 完了条件・提出物 |
| --- | --- | --- |
| **S19-0：開始前確認・実装計画** | 現行仕様・既存ソース・R-1〜R-3を把握。監査時点と現行コードの差、変更対象、新規ファイル、43検証項目との対応を整理。実装管理書と報告書を作成 | 実装範囲・依存関係・検証対応表・未解決事項を提出し、管理確認を経てS19-1〜4へ進む |
| **S19-1：動画入力・共有backbone・C0** | 動画wrapper／sampler／collate、全動画index、window metadata、PointNeXt adapter。C0は既存forwardを使用 | point paddingなし、全非空window保持、空動画訪問、小window事前停止、既存state key、SA3取得とdecoder listの所有を静的確認 |
| **S19-2：共通tokenizer・fusion・C1** | mean＋maxから幅32のtokenを作り、残差fusionと自己windowを含むmean contextを4位置へ実装 | source／target対応、GT非依存、M=1、zero-init、特徴リストの保持・再利用を静的確認 |
| **S19-3：C2・Config・初期化・state契約** | 幅32・4headsのC2、9preset、要求／有効Config、専用乱数による初期化、厳密load、保存／resume契約 | parameter数・保存key・共通初期tensor・構造／学習契約hash・不一致拒否を仕様と対応付ける |
| **S19-4：学習・推論・評価・記録の統合** | 動画別loss／backward、K=2正規化・clip・更新、M-1、推論・確率集約・評価、epoch保存・復旧、来歴・資源計測を接続。比較入力schema・採否判定関数・最小CLI・合成fixtureを実装。検証harness／fixtureを完成 | 学習・評価・保存・再開の経路が揃い、43検証項目と比較・採否の追加検証を実行できる状態。実行結果はまだ合格として記録しない |
| **S19-5：全体静的監査〈V0〉** | 総括管理で全体差分をPolicy・検証仕様と照合。S19-1〜4でも各差分の静的確認を行う | 実行を妨げる指摘を解消し、対象コード・fixture・期待ID・出力形式を固定 |
| **S19-6：CPU合成検証〈V1〉** | Config、key、初期化、動画順、loss／更新、比較器、指標、保存／resume、停止・来歴を検証。CUDA専用部分はstub。43IDと区別した比較・採否ロジックの追加検証も実施 | V1必須項目が全て合格。決定的CPU環境で保存・再開後の数epochの継続も完全一致。追加検証も合格（正式初期9epochの開始条件） |
| **S19-7：GPU合成検証〈V2〉** | 実PointNeXtで4位置、zero-init前後の勾配、動画分離、mask、推論、resume、誤実装検出の負例。全9条件の小規模勾配・最大規模容量を確認 | 必須項目が合格。M-1・最大規模L・K=2で全9条件がOOMなし、規定の有効メモリ余裕10%以上。時間は記録項目 |
| **S19-8：限定実データ検証〈V3〉** | 実初期artifactのkey・shape・dtype・hash照合。validationの異なる3動画で旧推論と新C0を比較〈R-4〉 | 対象・重み・読取り範囲・実行上限を固定し、必須項目が合格、保留を解消 |
| **S19-9：正式初期9epoch・予算確認** | seed42の9条件を各epoch1まで実施。学習／validation／保存時間、RAM・GPU・disk使用量を記録 | 正常な9runのepoch1・checkpointが揃い、残りの時間・容量・利用枠を確認 |
| **S19-10：正式学習の完走** | 同じseed42の9runをepoch2〜20までresume。その後seed100、seed200の各9runを実施 | 27run×20epoch＝540epochのcheckpoint・validation・来歴が揃う |
| **S19-11：比較判定・総括・クローズ** | 固定epoch5／10／20、3seed集約・paired差、補助best、幾何・不一致診断を集計し事前規則で判定 | 実装・検証・正式比較の完了を別々に確認。成果・限界・S5-20への引継ぎを総括し管理受入を得る |

### 10.2 進行・報告の運用

- 管理は本総括管理チャットへ集約する。実装チャットはまずS19-0の計画・対応表を提出する。管理書は現行方針・進捗と最終更新日等のメタ情報を更新し、提案・判断・修正・実行結果の履歴は報告書にまとめる。
- 本番用の`stage5_s5_19_implementation_management.md`と`stage5_s5_19_report_to_policy_chat.md`を本ディレクトリに新設する。完了済みのS5-19-0調査管理書・総括報告とは分ける。この2文書はS19-0で作成する予定であり、現時点の実績ではない。
- A〜Dの順序に従って実装し、各差分の静的確認と全体V0を行ってからV1へ進む。V1→V2→V3は前段の必須項目通過と実際の実行許可範囲に従う。同じ範囲の許可を重ねて求めない。計画採用だけでGPU・private読取り・正式学習を開始しない。
- 43は検証IDの数であり、検査case数やGPU起動回数ではない。各IDを条件・fixture・段階へ展開し、結果管理では欠損・重複・未知IDも検査する。R-3を本番検証の合格実績へ置き換えない。
- fail／error／inconclusive／needs_review／not_runをpassへまとめない。閾値近傍label不一致も自動合格にせず、基準どおり報告する。
- 初回は自己window包含・CE・M-1を固定する。OOM等でdetach、精度、window、Batch、方式を自動変更しない。M-3は将来の学習回数増加に伴う時間予算の必要時に別途検討する。
- 正式学習のarm順は`C0 → C1-1 → C2-1 → C1-2 → C2-2 → C1-3 → C2-3 → C1-4 → C2-4`、seed順は42→100→200。S19-9の初期9epochは正式結果で、S19-10で再初期化しない。36実行区間を27論理runとして管理する。
- internal_testの封印を継続する。S19-11の比較判定・クローズと、internal_test解禁・production採用を別判断とする。

## 11. 他文書・既存識別子との対応

以下の「Policy」は[現行正本](stage5_s5_19_policy.md)、「実施計画」は[版7](stage5_s5_19_0_s6_6_execution_plan.md)、「検証仕様」は[版8](stage5_s5_19_0_s6_4_verification_matrix.md)、「資源計画」は[版6](stage5_s5_19_0_s6_5_resource_plan.md)を指す。検証項目の詳細・適用段階・数値基準は検証仕様を参照し、本表を独立した合否基準にしない。

| 管理ステップ | Policyの対応箇所 | 実施計画の対応 | 検証仕様・他文書との対応 |
| --- | --- | --- | --- |
| S19-0 | §1・§7.5.1・§8 | §2〜3、E6-1・E6-2 | 本書§2・§9、調査管理書v1.74 §9.30〜9.40・§11.1、検証仕様§3の全43項目の対応整理 |
| S19-1 | §2.1・§3・§6.1・§7.1 | §2のA | 検証仕様§3.2 adapter、§3.4動画、§3.6 sampler、§3.10停止 |
| S19-2 | §4・§5.3〜5.4・§6.1・§7.1 | §2のB | 検証仕様§3.1初期化、§3.2 adapter、§3.3勾配、§3.4 context／mask |
| S19-3 | §3.6・§5.1〜5.6・§7.2 | §2のC | 検証仕様§3.1 Config／key／初期化、§3.7保存／resume、§3.10来歴／停止 |
| S19-4 | §3.1〜3.5・§6.2〜6.6・§7.1〜7.4・§7.5.3 | §2のD、§5保存、E6-5 | 検証仕様§3.3〜3.10、資源計画§3〜4。本書§4〜8の統合 |
| S19-5 | §7.3.1・§7.5.1 | §3の実装・V0、E6-2 | 検証仕様§4のV0。全43項目と実装・fixtureの静的照合 |
| S19-6 | §7.2・§7.3 | §3のV1 | 検証仕様§4のV1適用一覧、§2・§7の比較基準／自己検査 |
| S19-7 | §7.1・§7.3・§7.4.1 | §3のV2 | 検証仕様§4のV2適用一覧、V-ADP-5、V-GRAD-4、V-CAP-1等。資源計画§3〜4 |
| S19-8 | §7.2.4・§7.3・§7.5.5 | §3のV3、§7のR-4、E6-7 | V-KEY-2の実artifact、V-INF-2（R-4）。検証仕様§3.8・§4・§7.2 |
| S19-9 | §7.4・§7.5.2〜7.5.3 | §3の初期9epoch、§4の第I段階、E6-3〜E6-5 | 資源計画§3〜5、実行予定CSVの第I段階（segment 1〜9） |
| S19-10 | §3.5・§7.4・§7.5.2〜7.5.4 | §4の第II〜IV段階、§5〜6、E6-3〜E6-6 | 資源計画§3〜5、実行予定CSVのsegment 10〜36。途中修正は影響範囲を確認し、学習に影響する全runを共通修正版・初期状態から再実行 |
| S19-11 | §6.2〜6.6・§7.5.6 | §8成果物・完了判定、E6-8 | 本書§8〜9、全run台帳・540epoch対応・必須評価。S5-19-0総括報告は設計根拠で、本番結果報告とは区別 |

[実行予定CSV](stage5_s5_19_execution_schedule.csv)は固定予定のまま保持し、実装チャットで実際のrun／attempt・完了epoch・停止理由を管理する台帳を具体化する。

## 12. 更新記録

| 版 | 日付（JST） | 内容 |
| --- | --- | --- |
| 1 | 2026-10-18 | S5-19-0最終提出版。モデル・学習・検証・資源・引継ぎ契約 |
| 2 | 2026-10-20 | ユーザー採用のS19-0〜11を§10へ追記し、§11へ他文書との対応表を追加。メタ情報更新。Policy・比較条件・検証基準は変更せず、実装・検証・学習の実行なし |
| 3 | 2026-10-21 | S5-19本番の管理回答（[報告書](stage5_s5_19_report_to_policy_chat.md)§8）を反映。§8の評価の実施時点（毎epochの点単位評価と保持予測からの事後診断）、§6のV2にV-INF-3、§10.1のS19-4・S19-6に比較・採否ロジックの事前実装と追加検証。比較条件・合否基準は変更なし、実装・検証・学習の実行なし |
| 4 | 2026-10-21 | 報告書§10 R2-4に従い、詳細欄・§6・§10・§11の参照を検証仕様版7・資源計画版5・実施計画版6へ同期し、詳細欄に実装・検証管理書を追加。内容の変更なし |
| 5 | 2026-10-23 | 報告書§37（Q4d-1）に伴い、詳細欄・§6・§10・§11の参照を検証仕様版8・資源計画版6・実施計画版7へ同期。内容の変更なし |

`SHA256SUMS.txt`は2026-10-18提出版の検証用であり、本書の現行版（v5）のhashではない。v1原文は元ZIPに保持し、v2の差分と来歴はGitで管理する。現在の配置と提出時点の状態との区別は[受領記録](stage5_s5_19_0_receipt.md)を参照。
