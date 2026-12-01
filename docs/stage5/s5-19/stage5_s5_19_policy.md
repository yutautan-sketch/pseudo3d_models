# Stage 5 / S5-19 方針文書

**同一動画のoverlap window間における特徴量共有**

| メタ情報 | 内容 |
| --- | --- |
| 対象研究 | 胎児超音波診断動画による3D構築を用いた体重推定 — Stage 5 / S5-19 |
| 文書種別 | 確定方針の正本 |
| 方針決定日 | 2026-10-11〜2026-10-18（JST） |
| 最終更新日 | 2026-12-02（JST）。I-7aの状態の記述を現行の受入状態へ同期した（報告書§371 CLOSE-D2。memoの技術仕様・適用条件・比較の規則は変えていない）。2026-11-17：I-7の補足I-7a（座標演算memo、追加時点ではユーザー採用・検証待ち、報告書§313・§315 J-B1）を追加。2026-11-06：§6.4にFrame P/Rの定義喪失の分類を追加（報告書§170 K1）。2026-10-21：S5-19本番の管理回答Q1・Q2・Q4・Q5を反映（評価の実施時点、比較・採否ロジックの事前検証、V-INF-3の段階、sampler順列方式とglobal RNG）。経緯は`stage5_s5_19_report_to_policy_chat.md`§8〜9。同日、§10のR2-1（固定epochと一致する補助bestの扱い）とR2-4（詳細仕様の参照版）を反映（同§11） 2026-10-23、§37のQ4d-1（遠隔FPの定義）を§6.4へ反映し、詳細仕様の参照版を同期（同§38） 2026-11-05、ユーザーのJ1（A案）の採用により、V2のGPU勾配比較の基準を§1・§7.3でL-1からG-R・G-Pへ改訂（同§146）。V1のCPU stubはL-1を維持。旧結果は読み替えない |
| 決定主体 | ユーザー |
| 設計進捗 | **Step1〜6の実装前調査・仕様策定を完了**。補正後再監査、総括reportと実装引継ぎの作成まで完了。未送信・未受入。S6-2のConfig・初期値・保存／resume契約（§7.2、S2-1〜S2-6）、S6-4の検証項目・合格基準（§7.3、S4-1〜S4-7）、S6-5の資源・時間・保存計画（§7.4、S5-1〜S5-7）、S6-6の実装・検証・実施順（§7.5、E6-1〜E6-8）を確定。S6-1のPointNeXt-S adapter・動画単位入力・実装interface契約I-1〜I-9を確定。R-1（動画単位規模の集計）は実施済み。小windowの停止規則を確定。R-2・R-3を実施し、R-3の結果に基づき初回のcheckpoint方式（I-7、M-1）を確定。実装・本番の実測の完了ではない |
| 記載範囲 | 初回9 architecture・Config、動画損失和／正規化A・B候補、更新境界、Batch／学習／初期化・27run予算、ROI目的・③評価選択／数値条件、比較解釈とbackbone交換方針、PointNeXt-S adapter・動画入力・実装interface、Config・初期値・保存／resume、検証項目・合格基準、資源・時間・保存計画、実装・検証・実施順の契約 |
| 調査管理文書 | `stage5_s5_19_0_research_management.md` |

本書は現在有効な確定事項だけを記載する。方針更新時は本文全体を現行仕様として再記述し、変更理由・履歴は調査管理書に記録する。未決事項を過去の提案値で補わない。

## 1. 目的と作業境界

同一超音波動画の複数overlap window間で、モデルforward中に特徴を共有し、大腿骨point-wise segmentationのstructured false positive、false negative、同じ元pointに対する予測不一致を改善できるか検証する。誤予測の一貫化は改善とみなさない。

Context不足が失敗原因だとは確定していない。汎化悪化、過学習、video-level shortcutも検証対象とする。性能改善だけから他window共有の因果効果を断定しない。

S5-19-0は実装前調査・仕様策定に限定する。モデル・Dataset・Trainer等の実装変更、テスト・ベンチマーク・モデルforward、GPU preflight、学習・再推論、private H5・checkpoint・研究成果物バイナリ読取り、未承認の新規データ集計、internal_testへのアクセスは行わない。文書更新、理論概算、公開一次資料・公式実装の静的確認は許容する。

限定許可の対象範囲は以下とする。実施記録・再判断の経緯・初回と再実行の結果は調査管理書§9.15〜9.30と専用監査報告書を参照し、本書では現行の境界だけを示す。

- **R-1（動画規模）**：固定train_core/validationの`point_cloud/frame_order`だけを読み、固定pin・封印deny・role identityを先に照合する。元フレームを再現できない集計だけを共有する。
- **R-2（実行環境記録）**：データを読まず、所定の起動環境でPython/torch/CUDA/cuDNN、import経路、拡張binaryとrepository buildのbyte一致、checkpoint API、監査commitとの一致を記録する。GPUはcontext初期化とdevice属性だけとし、tensor確保・kernel実行・model構築/forwardを含めない。共有はパスを伏せたJSONとする。
- **R-3（計測専用harness）**：学習経路から分離した手動実行のharnessに限り、R-1規模を反映した合成点群でC0/C2位置1/2、checkpointなし/A/A+Bのmemory・OOM・時間と小規模勾配一致を測る。計画とharnessの事前確認、実例run専用保存、比較器感度と意図した負例、非有限値の停止、計画版と既許可範囲の照合を条件とする。通常testへ一括登録しない。実データを用いる確認は、実機側の対象選定と別に定めた手順・許可範囲による場合だけである。共有は数値・集計だけとする。

R-3は初回代表のスクリーニングであり、全9条件の成立を保証しない。容量は予備を含む最大peak reservedとdevice側使用分から求めた余裕を総メモリの10%以上とする運用基準で、安全の保証ではない。勾配比較は、R-3とV1のCPU stubではL-1（checkpointなし3回の揺らぎ`noise_total`に対し`T=min(2e-4,max(1e-5,2×noise_total))`、`noise_total>1e-4`なら判定不能）とする。V2のGPU比較は、2026-11-05の改訂でG-R・G-Pとした。詳細は§7.3を参照する。基準の改訂は理由と版を記録し、旧結果を事後に合格へ読み替えない。

これら限定作業の完了は、R-4、その他のprivate読取り、学習経路の研究実装、正式学習の許可へ自動拡張しない。実際の実行許可範囲と後続gateは§7.3〜7.5に従う。

## 2. 継承する条件

| 項目 | 確定条件 |
| --- | --- |
| Backbone／正規化 | PointNeXt-S／GroupNorm8 |
| 入力 | XYZと既存のintensity、confidence |
| Window | frame_order基準、16 frame／stride 8／tailあり。空windowは点特徴処理対象から除く |
| 共有範囲 | 同一動画の非空windowのみ。他動画・他batchの特徴を混ぜない |
| Batchの単位 | Batch Sizeは動画数を表す。初回は1動画／Batch、2訪問Batchを蓄積する。各動画の全非空windowを動画単位で管理し、動画間のcontext計算を分離する。詳細は§3.5 |
| Loss | Weighted Cross Entropyを維持。動画内全windowの損失和を形成し、初回は§3.2の正規化Aを全9条件へ共通適用。CE＋Diceを自動採用しない |
| 点対応・推論集約 | point_indicesに基づく既存のsoftmax確率mean aggregationを維持 |
| データ分割 | train_core／validation／sanityを維持。internal_testは既定の解禁段階まで封印 |
| Tokenの点存在判定 | GT label・positive点選択・annotation由来valid_maskを使用しない。実点存在と教師ラベル有効性を区別 |
| 勾配 | Full-gradientを優先。stop-gradientの2-pass／cacheへ自動切替しない |
| Overlap | 同じ元pointの重複寄与に留意し、全window平均を全ユニーク点の平均と同一視しない |
| Pseudo-3D | Sweep方向を正確な物理的運動方向や骨長軸と同一視しない |

予測後の確率平均と、予測前の特徴共有は別の処理である。S5-18の実験結果をcontext改善の証拠として扱わず、epoch・採否閾値等も無断転用しない。

### 2.1 継承backbone・decoder・headの完全な構成

S5-18の固定実験構成を継承し、ライブラリ/CLIの既定値へ委ねない。設定上のモデルは`pointnext_s`、OpenPointsの`BaseSeg`・`PointNextEncoder`、既存Stage5の`Stage5PointNextDecoder`・`SegHead`とする。対象コード版は§7.1に従う。

| 設定 | 確定値 |
| --- | --- |
| encoder blocks / strides | `[1,1,1,1,1]` / `[1,4,4,4,4]` |
| width / expansion | 32 / 4 |
| radius / nsample | 0.1 / **32**。wrapper既定の16を使用しない |
| SA layers / SA residual | 2 / True |
| 集約 | `feature_type=dp_fj`、`reduction=max` |
| grouping | `NAME=ballquery`、`normalize_dp=True` |
| conv / activation | `order=conv-norm-act`、ReLU。実際に解決された属性も構造記録へ残す |
| encoder / decoder / headの正規化 | 既存実装のGroupNorm、group数8。既存GN affineを初期artifactから保持 |
| decoder | 既存`Stage5PointNextDecoder`。4段、各段が単一FP。OpenPoints本体は変更しない |
| head | 既存2クラス`SegHead`、dropout=0、global feature追加なし |
| 入力 / 精度 | 2特徴（intensity/confidence）、XYZは座標として供給、float32、AMPなし |

radiusは動画単位正規化後のpseudo-3D座標系の値で、物理mmではない。上表に加え、対象コードが解決したbackbone/decoder/headの全構成を省略せず記録する。未指定の既定値へ戻して同shapeを理由に同じモデルとみなさない。これは新規探索ではなく既存実験構成の継承契約である。

## 3. C0：Contextなしの対照

同一動画のwindowを動画単位で管理し、共通パラメータのPointNeXt-S forwardをwindowごとに独立して行う。Window token、context、fusion、新規context用学習parameterは設けない。既存SegHeadと予測後の確率mean aggregationを維持する。

C0は動画単位samplerやoptimizer更新条件の影響をcontext導入から分離する対照である。既存S5-18 CE runを代用しない。Loss正規化は§3.2、更新境界は§3.4、Batch・学習条件・予算は§3.5を全9条件へ共通適用する。

### 3.1 全windowの動画損失和とbackpropagation

同じ動画の全非空windowに対する教師有効点のweighted CE損失寄与を合算し、動画の損失和を作ってから正規化する。C0/C1/C2で同じloss集約単位を使用する。C1/C2では各windowの最終出力が同じ動画の他window特徴にも依存するため、動画内の共有計算graphを保持し、各出力の損失から送信側window特徴へ至るcontext経路をbackpropagationの対象に含める。

動画vのwindow集合Wv、window wの教師有効点集合Vvw、固定class weight αyと点CE ℓvwiについて、動画損失和は`S_v=Σ_(w∈Wv)Σ_(i∈Vvw) α_y ℓ_vwi`とする。分母・動画間の集約は§3.2、更新境界は§3.4とする。Windowごとに他window特徴をdetachしたり、動画内全windowの損失寄与を反映する前にoptimizerを更新したりしない。

教師有効点がない非空windowは直接のloss寄与が0でもcontext集合から除外しない。別windowのlossからcontext経路の勾配を受け得る。GT由来valid_maskはlossにのみ使用し、token実在maskへ流用しない。Fusion zero-init直後のcontext勾配ゼロという初期化の性質は、このfull-gradient graph契約と区別する。

単一の動画損失からbackwardすることを論理契約とする。動画単位のbackwardと更新group分母による事後除算は§7.1のI-6で確定した。Graph保存／再計算の実装可否はStep 6で検証計画を定め、独立window学習やstop-gradientへの自動変更は行わない。予測後の確率mean aggregationを学習lossへ移す構造変更は今回採用しない。

### 3.2 初回Batch／更新groupの正規化A

**初回のC0＋C1四条件＋C2四条件すべてでAを採用する。** 動画vのクラス重み総和を`Z_v=Σ_(w∈Wv)Σ_(i∈Vvw) α_y`とし、ΣZ>0のBatchでは`L_Batch=Σ_v S_v / Σ_v Z_v`とする。各動画の全window損失和を先に形成し、Batchで分子・分母を合算して正規化する。動画ごとの正規化lossの均等平均は初回方式としない。

初回のgradient accumulationは§3.5の2訪問Batchとし、optimizer update group G全体で`L_G=Σ_(b∈G)Σ_(v∈b) S_v / Σ_(b∈G)Σ_(v∈b) Z_v`とする。各Batch meanの単純平均に置き換えず、この正規化へ動画数・Batch数・accumulation回数での除算を重ねない。勾配正規化の実装は§7.1のI-6に従う。

Z_vは教師有効点のクラス重み総和であり、実点数・token数・ユニーク元point数と区別する。Overlapの各window内出現寄与を含む。AはBatch／更新group内で`Z_v/ΣZ`に比例した動画寄与となり、動画等重みではない。動画sampling下でdataset全体の固定点重みを厳密に再現する保証や、汎化性能の優位性を主張しない。教師有効点をloss分母へ使うことと、GTでcontext tokenを選別することを混同しない。

ΣZ=0にはこの除算を適用しない。空／無教師groupのoptimizer・scheduler・update countや端数groupは§3.4に従う。Full-gradient・M=0／1等の確定境界を維持する。

### 3.3 後続の独立比較候補B

**B：動画内正規化後の動画等重み平均を、後続の独立した正規化比較候補として保持する。** 教師有効点を持つ動画集合G+に対し`L_B=(1/|G+|)Σ_(v∈G+) S_v/Z_v`。Bも動画内全window損失和と共有graphの勾配を維持し、変更するのは動画間の重み付けである。

Bは初回9条件の標準方式ではなく、候補としての保持を確定する。実験実施・対象architecture・seed・予算の採用は別判断とし、初回へ自動追加しない。将来A/Bを比較する際は正規化以外の条件を揃え、実効動画数・sampling／accumulationを明示する。1更新に教師有効動画が1本ならA/Bは一致する。

### 3.4 更新の境界条件

初回の全9 architecture条件で、同じseed内では同じ動画順序・訪問Batch境界・教師有効性の規則を適用する。1更新group Gの分子を`S_G=Σ_v S_v`、分母を`Z_G=Σ_v Z_v`とする。Batch Sizeは動画数、蓄積数Kは訪問Batch数であり、初回は§3.5の1動画／K=2とする。

| 項目 | 確定処理 |
| --- | --- |
| 1：Z_G=0 | 除算・backward・clip・optimizer.stepを行わずskipと記録する。更新単位schedulerと実更新回数は進めない。Groupを終了し残勾配・集計状態を消去する。有効動画での再充填・再samplingは行わない |
| 2：教師寄与あり／なしの混在 | 元のgroupを保持する。Z_G>0なら全S_v／全Z_vでAを計算し、Z_v=0の動画は直接loss寄与0とする。教師なしの非空windowもcontext集合から除外しない |
| 3：蓄積groupの境界 | 予定K個の訪問Batchで区切り、教師寄与0のBatchも訪問枠として数える。有効BatchがK個になるまで延長せず、GTでgroupを再編しない |
| 4：最終端数Batch | Drop・動画のrepeatで埋めず、実際の動画数で処理する。予定Batch Sizeの不足分を損失分母へ加えない。Paddingを使う場合は実動画／実windowとして扱わず、教師寄与0とする |
| 5：K未満の端数group | Epoch末に処理し、Z_G>0なら実際のS_G/Z_Gで1回更新、0ならskipする。予定KやBatch Size×Kで再除算しない |
| 6：Epoch境界 | 全groupを更新またはskipしてからvalidation・通常のepoch完了checkpointへ進む。未反映勾配を次epochへ持ち越さない |
| 7：Clip・更新順 | 全groupの正規化済み勾配に1回clipし、その後optimizer.stepを行う。初回は§3.5のglobal norm10・AMPなし。将来AMPを採用する場合はunscale済み勾配へclipを適用する |
| 8：Scheduler・counter | 実optimizer更新回数を記録する。初回は§3.5のschedulerなし・一定lr。将来更新単位schedulerを採用する場合、実際のoptimizer.step後だけ進める。Epoch／metric単位scheduleを採用する場合は対応契約を明示する |
| 9：非有限値・異常 | Input・logits・unscaled loss等のNaN/Infは通常の分母0skipと区別し、停止・記録する。AMP overflow専用skip／retry規則はAMP採用時に別途決定する |
| 10：Epoch全体の教師寄与0 | EpochのZ総和が0なら停止・診断する。通常の1空groupと区別し、データを自動差替えしない |

Group開始時に前groupの勾配・集計状態をリセットし、予定訪問Batchの各動画の全window損失を共有graphから集約する。Z_G>0ならAの勾配を反映し、必要なunscale、1回のclip、optimizer更新、実更新counterと採用する更新単位schedulerの順に処理する。Z_G=0ならskipを記録する。いずれも終了時に勾配・集計状態を消去する。動画単位の分割backwardと分母取得は§7.1のI-6に従う。

大腿骨陽性点が0でも有効背景教師点があれば通常のweighted CE学習対象とする。Loss値や一部parameterの勾配が0であることはskip条件にしない。Fusion zero-init直後にcontext側のloss勾配が0でも、有効groupのoptimizer更新を行う。個別parameterのgrad=None・optimizer state・weight decayの具体的実装契約はStep 6で定める。

訪問Batch数・動画数、有効教師動画数、生成group数、実optimizer更新回数、分母0skip数、端数group数、各groupのΣZと実動画数、LR・epochを記録する。Training lossの集計はΣS／ΣZとし、Batch meanの単純平均と区別する。端数groupと通常groupの勾配分散・実効動画寄与が等しいとは仮定しない。AMP等の実行失敗／skipを採用する場合は理由別記録を追加する。

### 3.5 初回Batch・学習条件・予算

初回はC0＋C1-1〜4＋C2-1〜4の全9条件に以下を共通適用する。各動画の全非空windowを使用し、同一動画のcontext・共有graph・full-gradientを保持する。

| 項目 | 確定条件 |
| --- | --- |
| Window | 16-frame／stride8／tailあり。学習・評価・推論で明示固定する |
| 動画Batch／蓄積 | Batch Size=1動画、K=2訪問Batch。通常groupは最大2動画/update、端数・無教師groupは§3.4に従う。S5-18の8 window/updateと同一視しない |
| Backboneへのwindow投入 | 単一のweight-shared PointNeXt-Sと既存Headを全windowへ適用する。初回は1windowずつpaddingなしで逐次処理し、内部window Batch b_w=1を基準とする。動画Batch Size=1／蓄積K=2と区別する。全windowの共有graphを保持し、逐次forwardをgraph解放と同一視しない |
| 動画sampling | 各train_core動画を1 epochに1回、replacementなしでshuffle。GT陽性数・動画長によるoversampling、長動画のwindow間引きを追加しない |
| 比較順序 | 同じseed内では全9条件でepochごとの動画順序とupdate groupを揃える。異なるseedでは順序を変え、sampler乱数をmodule構築乱数から分離する。具体実装はStep 6 |
| データ／教師／入力 | Teacher v7、固定train_core／validation分割、sanityはtrain_core内、intensity・confidence＋動画単位XYZ正規化、bbox_noncontour_ignore、ignore−1、2クラス。internal_test封印を維持 |
| Class weight／smoothing | `[0.06023312732577324,1.9397668838500977]`を固定、label smoothing=0。Class weight再算出・autoを使わない |
| Optimizer | AdamW、lr=1e-3、weight_decay=1e-4、betas=(0.9,0.999)、eps=1e-8、amsgrad=False |
| 学習対象／parameter group | Backbone・Decoder・既存SegHead・新規moduleをすべてtrainableとし、同じlr／weight decayを適用。Norm／biasのdecay除外、context専用lr、凍結を追加しない |
| Scheduler／warmup | なし。初回は一定lrとする |
| Gradient clip | 全update groupの正規化後にglobal norm10で1回clip。更新順は§3.4、具体実装はStep 6 |
| 精度 | Float32、AMPなし |
| Augmentation／dropout | Augmentationなし、既存backbone／head dropout=0。Context側dropoutは§5.1の0設定を維持 |
| 学習量／反復 | 9条件×paired 3 seed×20動画epoch＝27 run。1 epochは全train_core動画とその全非空windowを1回使用する |
| Seed | 固定値`[42,100,200]`を全9条件で共通使用する。Run開始時の時刻由来生成は行わず、結果を見て選び直さない。同seed内では動画順序・update groupを揃える |
| 保存・学習曲線 | 各epochのcheckpointを保存し、既存確率mean aggregation後のvalidationを記録する |
| 比較時点 | 固定epoch5／10／20で比較し、補助bestを別表として扱う。評価・選択・数値条件は§6.2〜6.5、採否手順・例外は§6.6に従う |

同じepoch・動画露出・更新group・LRを全9条件で揃え、runtime差を理由にarchitectureごとに学習量を変えない。予算不足やOOMでは、実験開始前に共通契約を再判断する。Batch／K／window長／precisionを黙って変更したり、stop-gradientへ自動切替したりしない。動画間でグラフが独立な場合の分割backward・分母取得・graph解放は§7.1のI-6に従う。本番実装の全9条件でのfull-gradient成立性・VRAMは未確認であり、R-3の合成harness測定とは区別する。

同じbackbone moduleを各windowで再利用し、window数分のmodel／optimizer stateを生成しない。各windowを取得／融合地点まで処理してsource token・target特徴・後段再開stateをgraph付きで保持し、同一動画の全tokenが揃ってからcontextを計算する。その後各windowへ融合して残るDecoder／Headを再開する。位置4ではSA3からtokenを取得し、SA4→FP1へ進めtargetを保持する。全windowを点方向へ連結して単一cloudとして処理しない。

逐次処理でもbackward用保存activationは動画内で累積する。勾配を維持するcheckpoint／recomputeをmemory対策として検討し、同点数windowのpaddingなし内部Batchを将来の最適化候補とする。初回のcheckpoint方式は§7.1のI-7（M-1）で確定した。checkpoint方式のConfig記録は§7.2に従う。同N window並列の採否・並列数は将来の判断事項であり、初回へ自動追加しない。Padding-aware backbone改修、固定Nへの点削減／複製は初回基準に含めない。実測成立性・数値parityは未確認である。

既存文書のtrain_core144動画を前提とする理論量は、1 epoch72予定更新、1 run20 epochで最大1,440更新・2,880動画訪問。27 runで540 architecture-epoch・77,760動画訪問・最大38,880予定更新となる。分母0groupによるskipを実更新数から区別する。新規データ集計・実測値ではなく、旧S5-18とのupdate parityも意味しない。GPU時間・VRAM・検証／評価／再実行費・保存容量の計画は§7.4に従う。

20 epochは比較期間の確定値であり、最良時点・収束・汎化性能を保証しない。3 seedを全9条件で揃え、後続除外・Config ablation・B正規化比較・追加pilotを27 runへ自動追加しない。初期化は§3.6、fusion zero-initは§5.4に従う。今回の予算採用はS5-19-0内の実装・学習開始を許可するものではない。

### 3.6 初期化元・共通初期値・数値契約

全27runで、S5-18が使用した学習開始前の`stage5_pointnext_s_s3dis_partial_init_groupnorm.pt`を共通の初期化元とする。識別するSHA-256は`55ec6e6bcb39d58f398719b33826e80715a94bc6e7670d5b88623cd7c668438b`。このhashは文書記録による識別値であり、S5-19-0でcheckpointバイナリ・実機ファイルを確認した結果ではない。

| 項目 | 確定仕様 |
| --- | --- |
| 既存値の保持 | Encoder・Decoder・既存2クラスSegHead・GN affineの初期checkpoint内のtarget値をすべて保持する。Head単独再初期化・GN affineリセットを行わない。部分転移由来を全parameterのS3DIS事前学習と同一視しない |
| 新規学習状態 | 初期化元から重みだけを使用する。Optimizer／scheduler状態・epoch／update counter・旧training RNG状態を引き継がず、固定seed42/100/200による新規学習とする |
| 対応初期tensor | 同seedのC1-k/C2-kでtokenizer・fusion初期tensorを一致させる。同shapeの位置3/4でも共通初期tensorを使用し、C2 blockは4位置で同seedの同じ初期tensorを使用する。Ds/Dtが違う層間へ同一tensorを要求しない |
| 新規Linear | Tokenizer・fusion第1層・FFNのweight/biasは`U(-1/√fan_in,+1/√fan_in)`。Fusion最終Linear weight/biasは§5.4の0初期化 |
| MHA | 標準等幅packed QKV weightをXavier uniform、O weightをLinear標準uniform、projection biasを0で初期化する。QKVを別層で実装する場合はpacked初期tensorへ対応させ、分布が自動一致するとは仮定しない |
| 新規LN | Tokenizer LNとC2の追加LN2個はeps=1e-5、γ=1、β=0。既存GN affineは初期checkpointの値を保持する |
| 不一致・欠損 | 期待する既存key／shape／hashの不一致は停止。新規tokenizer/context/fusion keyだけを明示的な初期化対象とし、全model strict=Falseだけで不一致を隠さない。初期artifact欠損時に黙ってrandom初期化・転移再生成へ切替しない |

同じglobal seedの設定だけで対応tensorの一致を保証せず、module構築順による乱数消費差を防ぐ。Module別乱数・共通初期tensor・初期state記録／hash比較・厳密読込みは§7.2に従う。使用runtime版を固定し、初期化仕様を照合する。全層へ一律zero／Xavierを適用しない。通常の非ゼロweight初期化は全biasを非ゼロにする意味ではない。

転移Backbone／SegHeadの初期値は全seedで同じとし、seedが変えるのは動画順序・新規moduleの乱数初期化等である。C0には新規moduleがなく、新規LN affine・fusion最終層もseedによらず同じ初期値となる。3seedの変動を転移前の全初期化過程の不確実性とみなさない。初期fusion identity・C0とのlogit parity・zero-init前後の勾配・再読込みはStep6の検証計画とし、未実施である。

## 4. C1：自己windowを含むMean Context

各windowの特徴を要約し、**初回のC1では自己windowを含む同一動画の全非空windowを均等平均の参照対象とする**。C2と参照集合を揃える。C1に学習可能なQ/K/Vによるwindow間Self-Attentionを導入しない。

初回は1 token/windowとし、非空window数Mに対し`c_w=(1/M)Σ_j t_j`で、全windowに同じcontextを返す。Token生成は§5.4の共通仕様を使う。

### 4.1 採用済み4条件

| 条件 | Token用特徴取得元 | Context融合先 | 特徴幅／代表点数の目安 | 融合後 |
| --- | --- | --- | --- | --- |
| **C1-1** | Decoder最終出力 | 同じDecoder最終出力 | 32 ch／N_w | SegHead |
| **C1-2** | Encoder bottleneck（SA4後） | 同じbottleneck | 512 ch／約N_w/256 | FP1〜FP4 → SegHead |
| **C1-3** | Decoder第1 FP（FP1）後 | 同じFP1後 | 256 ch／約N_w/64 | FP2〜FP4 → SegHead |
| **C1-4** | Encoder SA3後 | Decoder第1 FP（FP1）後 | source・targetとも256 ch／約N_w/64 | FP2〜FP4 → SegHead |

4条件すべてを個別の実験対象として採用し、一度のforwardで同時融合する構成にはしない。N_wは実点数、代表点数はsampling・整数制約を含む厳密shapeの保証ではない。SAは深部へ向かう順、FPは最深部から戻る順に数える。

**C1-4ではSA3からtokenを生成するがSA3そのものへ融合しない。** SA4→FP1を通常どおり実行し、FP1後へ融合してFP2〜FP4を再開する。SA3→SA3早期融合や複数段同時融合は採用済み4条件に含めない。

現行PointNeXt-SではSA3とFP1後が同じ代表点集合・順序・256chに対応するが、特徴内容は異なる。FP1は最深部特徴の3NN座標補間、SA3 skipとの結合、学習可能な特徴変換を行う。

### 4.2 比較の解釈

C1-3対C1-4は融合先・後続Decoder・幅・点対応を揃え、特徴生成元の違いに着目する。特徴生成時点と勾配経路は異なるため完全な単一要因比較とは断定しない。C1-1／2／3は取得段・融合段・後続FP段数・幅が同時に変わる統合architecture比較であり、差をDecoder補間だけへ帰属させない。

## 5. C2と比較要因の分離

### 5.1 通常Self-Attention優先

C2は**自己windowを含む通常のwindow間Self-Attention**を基本とし、先に検証する。初回C1と同じ非空window集合を参照する。自己windowへの参照を禁止する対角マスクを基本条件へ加えない。

初回C2は**C2-F：Q/K/V/Oを持つ標準Multi-Head Self-Attention**とする。入力・出力およびQ/K/Vの全射影幅を32に統一し、4 heads／各head幅8とする。各headのscoreは`Q_h K_h^T/√8`、非空windowのKey方向にsoftmaxを適用し、Valueの加重和を4 heads分結合してO射影で32次元へ返す。C2-Sを初回の追加比較へ自動採用しない。

実装時はtoken／全射影幅とhead数をConfig等で設定可能にし、全幅がhead数で割り切れること、head幅が全幅／head数であることを検証する。初回の確定値は32／4／8であり、Configでの変更可能性は初回条件の自由な変更や追加探索の承認を意味しない。幅変更時はtokenizer・fusionとの接続整合を確保し、使用設定を記録する。Config記録は§7.2に従う。具体的な実装は後続段階で行う。

初回はMHAを1回適用し、Q/K/V/Oの全射影をbiasあり、Attention重みdropout=0・追加出力dropoutなしとする。**Token側の残差・追加LayerNorm・Token-wise FFNを有効にする。** 将来の実装ではこれら3要素をConfig等で個別にオン／オフ可能とし、初回はすべてオンとする。共通tokenizerのLNと点特徴側の残差fusionは維持する。

初回はpost-normとし、MHAとFFNそれぞれにtoken残差を接続し、各加算後にaffine LayerNorm(32)を置く。追加LNは2個。FFNはbiasあり2層Linear(32→128)→GELU→Linear(128→32)、FFN dropout=0とする。

`U=LN1(T+MHA(T,T,T))`

`C=LN2(U+FFN(U))`

共通tokenizerのLNはこの2個と別であり、point fusionの残差もtoken残差と別である。論文の全実験仕様を再現する決定ではない。Configの論理切替は§5.6、初回presetと保存記録は§7.2に従う。今回の実装要件採用はS5-19-0内のコード変更・テスト開始を意味しない。

### 5.2 C1に完全対応する採用済みC2の4条件

| 条件 | Token用特徴取得元 | Context融合先 | 特徴幅／代表点数の目安 | 融合後 |
| --- | --- | --- | --- | --- |
| **C2-1** | Decoder最終出力 | 同じDecoder最終出力 | 32 ch／N_w | SegHead |
| **C2-2** | Encoder bottleneck（SA4後） | 同じbottleneck | 512 ch／約N_w/256 | FP1〜FP4 → SegHead |
| **C2-3** | Decoder第1 FP（FP1）後 | 同じFP1後 | 256 ch／約N_w/64 | FP2〜FP4 → SegHead |
| **C2-4** | Encoder SA3後 | Decoder第1 FP（FP1）後 | source・targetとも256 ch／約N_w/64 | FP2〜FP4 → SegHead |

**C2-1〜4すべてを、対応するC1-1〜4と比較する実験対象として採用する。** 各条件は独立したarchitectureであり、多段同時融合ではない。C2-4はSA3取得→FP1後融合で、SA3そのものへcontextを注入しない。Shapeは§4と同じ目安であり、他backboneへ直接一般化しない。

初回は同じC2-F・全幅32・4 headsと確定済みの全オンpost-normブロックを4位置で比較し、位置ごとに設定を変えて比較要因を増やさない。C0＋C1四条件＋C2四条件の**9 architecture条件**を比較枠とする。Seed反復、追加のAttention方式比較、Config ablation、自己window除外実験、別backboneへの展開はこの数に含めない。

C1-k対C2-kではsource/target、自己包含、M=1規則を揃え、tokenizer・fusion・学習評価条件の共通部分と差を明示する。C2-3対4は同じ融合先でsourceの違いを比べるが、生成時点・勾配経路は異なる。C2-1／2／3の差は取得段・融合段・幅・後続FPも変わる統合architecture比較である。学習条件・固定seed42/100/200・20 epoch予算は§3.5に従い、実施順は§7.5に従う。

### 5.3 初回主比較と後続自己window除外

| 比較 | 固定・変更の原則 |
| --- | --- |
| 初回C1対C2 | 自己windowを含む同じ参照集合で、平均型とAttention型を比較。同じ位置の条件ではtokenizer・fusionをできる限り共通化 |
| 後続の自己window除外 | 同じC2構造内で自己参照の許可／禁止を独立した実験要因として比較。除外以外を揃える |

自己window除外の優位性は未証明である。参照範囲が異なるC1/C2の差を方式だけへ帰属させない。初回C1/C2差にはMHAの射影・参照重みだけでなくtoken残差・追加LN・FFNと追加容量の影響も含むため、差を参照先選択だけの効果とは断定しない。C1へ同じtokenブロックを自動追加しない。

自己除外はcontextの参照候補の変更であり、Query・局所点特徴の削除ではない。Overlapにより他windowにも同じ元point情報が存在するため、自己情報の全面削除とみなさない。後続実験の実施条件、M=1時の除外fallback、複数tokenに対するwindow単位maskは別途定める。

### 5.4 初回の共通tokenizer・fusion

C1/C2全8条件で以下の構造・設定を共通化する。対応C1-k/C2-kのtokenizer/fusionは同じ構造とし、各位置のnative特徴幅に応じて入出力層サイズを変える。Window間でmodule重みを共有する。独立学習したarchitecture間の訓練重みを共有しない。C0にはこれらのmoduleを追加しない。

| 要素 | 確定仕様 |
| --- | --- |
| Tokenizer | 各取得段の実点／代表点特徴についてchannel-wise meanとmaxを結合し、biasありLinear(2Ds→32)→affine LayerNorm(32)で1 token/windowを作る |
| Token幅 | d=32 |
| Pooling対象 | 当該取得段の実在点。Paddingは除外し、mean分母は実点数。GT由来mask・positive点選択を使わない。空windowからtokenを作らない |
| Window重み | 初回C1は各非空windowを均等に扱う。点数・confidenceによるtoken重み付けを暗黙に追加しない |
| Fusion | target点特徴Fとcontext cを結合し、biasありLinear(Dt+32→32)→GELU→biasありLinear(32→Dt)の出力をFへ残差加算 |
| Fusion中間幅 | h_f=32 |
| 初期化 | Fusion内では最終Linearの重み・biasをゼロとし、第1Linearは通常初期化。Tokenizer・Attentionのweightは通常の非ゼロ初期化、biasを含む数値は§3.6に従う。Token LNはγ=1、β=0 |
| 初回に付加しない要素 | 学習可能なpooling、複数token、追加point MLP、fusion専用正規化・dropout・gate、明示的位置情報 |

`t_w=LN(W_t[mean_i S_wi;max_i S_wi]+b_t)`

`F_tilde_wi=F_wi+W_2 GELU(W_1[F_wi;c_w]+b_1)+b_2`

Dsはsource幅、Dtはtarget幅。C1/C2-4ではsourceがSA3、targetがFP1後となる。少数骨点の保持や性能改善を保証する仕様ではない。初回はwindow間の順序・距離を明示的に符号化しない。

有限入力等の前提で初期fusionはidentityとなる。ただし最初のbackwardではW2=0のためfusion第1層・tokenizer・Attentionのcontext経路のloss勾配はゼロとなり、W2更新後に学習可能となる。Backboneのidentity経路は維持する。Full-gradient方式と初回の非ゼロ勾配を混同しない。M=1でも通常演算とfusionを維持する。

### 5.5 テスト開始前に用いるコスト仮定

§5.4のd=h_f=32、biasあり・token LNありを前提とする理論概算を、将来のテスト開始前の仮定として利用する。実測値やGPU実行可否の保証として扱わない。

| 対応位置 | Ds／Dt | C1の追加parameter | 初回C2総追加parameter（MHA・LN2個・FFNを含む） |
| --- | --- | ---: | ---: |
| 1：最終→最終 | 32／32 | 5,280 | 17,984 |
| 2：SA4→SA4 | 512／512 | 67,200 | 79,904 |
| 3：FP1→FP1 | 256／256 | 34,176 | 46,880 |
| 4：SA3→FP1 | 256／256 | 34,176 | 46,880 |

MHAは4,224、追加affine LN2個は128、FFNは8,352で、C2 token blockは計12,704 parameter。右列は採用済み初回構造に基づく理論総量で、実装・実測確認済みの値ではない。Token残差自体にparameterはない。固定全幅でhead数を変えても射影parameter総数は変わらないが、明示Attention行列の要素数はHM²となる。Configを変更した場合は当該構造の概算を再計算する。

Tokenizerは`P_tok=2Ds d+3d`、fusionは`P_fus=(Dt+d)h_f+h_f+h_f Dt+Dt`。Source点数合計Ns、target点数合計Nt、非空window数Mに対し、poolingはO(Ns Ds)、token射影の主要積和は2M Ds d、素朴なfusionは`Nt[(Dt+d)h_f+h_f Dt]`。C1平均はO(Md)、標準等幅MHAの主要積和は`4Md²+2M²d`。FFNは`2M×32×128=8,192M`主要積和、追加LN・残差はO(Md)を事前仮定とする。

計算量はbias・活性化等やbackboneのforward/backwardを含む全runtimeではない。Full-gradientのbackbone／skip保存、dtype、最大window数、実装によってVRAMは変わる。LayerNorm epsilon・乱数初期化の数値・共通初期tensorの論理契約は§3.6に従い、初期値生成と共通tensor照合は§7.2に従う。fusionの等価な演算分割・実機parityの検証は後続段階で行う。本項の採用はテストや学習開始の許可を意味しない。

### 5.6 Config切替と運用契約

初回はtoken残差r・追加LN n・FFN fの3フラグを全オンとする。rをMHA側／FFN側の両残差、nをLN1／LN2へ共通適用し、fをFFN側サブレイヤの有無に適用する。残差オフは入力加算だけを外し、LNオフは当該LNをidentityとする。MHA・共通tokenizer LN・point残差fusionはこの3フラグで変更しない。

`U=N1_n(MHA(T,T,T)+rT)`

`f=1: C=N2_n(FFN(U)+rU)`、`f=0: C=U`

N1_n／N2_nはnオンなら各LN、オフならidentity。FFNオフでは第2サブレイヤ全体をskipし、第2残差・LN2は非適用となるが、要求r/nのConfig値を自動変更しない。FFNをidentityへ置換してUを二重加算しない。3要素全オフでもC=MHA(T,T,T)でありC0／C1ではない。

Run開始時に構造を固定し、途中の構造切替は別契約とする。Resumeは同じConfigを原則とし、異なる構造へ転移する場合は重みの不一致・新規初期化を明示する。要求Configと有効構造、幅・head・FFN幅・ブロック順序・初期化条件を記録する。誤設定を黙って修正しない。どの設定でも動画分離・実在mask・M=0／1・fusion zero-init契約を維持する。

無効moduleの生成／保存、optimizer登録、checkpoint・Config記録は§7.2に従い、有効parameterと保存parameterを一致させる。切替可能性は初回9条件へ全組合せ実験を追加する承認ではない。

## 6. Window数と処理・解釈

**初回C1／通常C2ではM=1でも通常のcontext演算とfusionを維持し、共通バイパスを設けない。** M=1とM≥2の結果を分けて解釈し、集計は§6.2〜6.5、採否手順は§6.6に従う。

M=1には他windowがない。初回は1 token/windowなのでC1は自己tokenを融合し、C2は採用するAttention構造に応じた自己特徴処理となる。改善をwindow間共有の効果とみなさない。層別のみで共同学習parameterの影響を因果分離できるとは断定しない。

後続自己除外実験はM=1で参照先がなくなるため、その分岐を明示して結果を解釈する。通常C2の契約を黙って変更しない。1 token/window・M=2の除外では参照先選択がなくなる一方、Value等の変換は残り得る。後続除外のfallbackは未決とする。

### 6.1 初回の境界条件

| 条件 | 確定した論理契約 |
| --- | --- |
| 点padding | Source段の実在代表点maskをadapterから取得し、mean/maxの対象を限定。Mean分母は実点数、maxからpaddingを除外。入力point_indicesを全stageのmaskへ無条件に転用しない |
| 空window | Token生成前に除外。非空入力から内部stageが0点となった場合は処理異常として検出し、通常の空windowと混同しない |
| Token padding | 無効Key/Valueを参照対象から除外。無効Queryの出力をfusion/lossへ渡さない。Token残差・LN・FFN後もpadding行を無効とする |
| 動画分離 | Batch内で動画ごとに独立したcontextを計算する。複数動画のwindowをまとめた共有Attention集合を作らない。C0も同じ動画単位Batch契約を使用 |
| M=0 | 全maskのsoftmaxを実行せずcontext経路をskipし、空動画として明示記録。予測点は0、直接loss寄与・Z_vは0。Batch全体に有効動画がない場合も当該Batchの学習経路をskipする。訪問枠は保持し、更新group全体の分母・optimizer更新回数は§3.4に従う |
| 非有限値・shape違反 | NaN/Inf、特徴幅・head整除・点対応の違反は明示的エラーとして検出。0への黙った置換や無効window扱いで隠さない |
| Overlap・短tail | 重複元pointをcontextで暗黙dedupしない。短tailはpaddingではなく有効windowとして扱い、既存point対応と予測確率mean aggregationを保持 |

教師ラベルの無効性と実点の不存在を区別する。実装方法・mask形式・検証計画は§7.1〜7.3に従う。動画数によるBatch定義だけではwindow数や点数が動画間で等しくならない。Loss重み付けは§3.2、端数Batch・gradient accumulation・optimizer更新との対応は§3.4に従う。

### 6.2 評価範囲・指標・算出対象

Stage5は大腿骨断面を覆うROI候補の提示を目的とし、Stage6以降のROI内輪郭抽出・立体構築へつなぐ構想である。初回S5-19では既存N×2出力の点評価と既存S5-17の領域診断を併用し、新しいBBox・膨張・包絡等のROI生成を追加しない。Dense ROI maskの品質や後段輪郭抽出の成功を検証したとは扱わない。既存Head・CE・確率mean集約を維持する。

| 項目 | 確定した評価契約 |
| --- | --- |
| AP | 非補間Average Precision（同値scoreをまとめ、ΣΔrecall×precision）。Pooled APをscore識別の比較軸とし、動画別AP・動画macro／中央値・paired差を併記する。台形PR積分と混同しない |
| Dice／P/R | Positive hard Dice・Precision／Recallを必須併記。Dice=2TP/(2TP+FP+FN)で、同対象のpositive F1と同値。独立した改善票として二重計数しない。Soft Dice lossへ変更しない |
| 評価support | 元pointへの確率mean集約後、教師有効元pointを1回だけ数える。Class weightなし、ignoreをbackgroundへ置換しない。Point Diceはpixel面積／3D体積Diceと区別する |
| 二値予測 | float64でmean集約してfloat32へ保存した2列確率`[p_background,p_femur]`への既存argmax。2列が同値ならbackground。実装を単列の`p_femur>0.5`へ置換しない。Threshold探索を追加しない |
| FPR動作点 | Recall@FPR1/5/10%。同値scoreはまとめ、score≥tによる達成可能点でFPR≤目標の最大recallを使い、線形補間なし。全陰性の動作点を含める。実FPRとthresholdを記録し、配備用thresholdと混同しない |
| 集計 | Pooledと動画別値を保存し、定義済み動画のmacro・中央値・定義／未定義件数を表示。Macro Diceをmacro P/Rから再計算しない。動画間／seed間／時点間の平均を区別する |
| 領域診断 | TP0、陽性frame欠落、既存S5-17 P0由来のframe存在・instance検出・FP空間分類・2D断面幾何を提示。既存component／matching・定数・評価対象と件数を保持し、P1〜3をarmごとに選び直さない。frame存在・instance検出・FP空間分類・P0幾何は、固定epoch5/10/20と補助bestの保持予測から事後に計算する（再推論を前提にしない）。事後計算へ移しても必須評価を省略せず、固定epochの領域診断が揃うまで正式比較完了としない |
| Window／過学習診断 | M=1／M≥2を分ける。元pointのwindow不一致とtrain–validation曲線を記録。Sanity3はin-sampleでありtrain_core全体の代表としない。sanity3は固定epochの別表とし、validationの採否集計に混ぜない |
| 実施時点 | 毎epoch、validationの確率mean集約中に点単位指標（pooled・動画別AP、Recall@FPR1/5/10、hard Dice/P/R、TP0）とwindow不一致（平均確率からは復元できないため集約中に算出し、対象点数・分母を記録）、M=1／M≥2層別を計算・保存する。全20epochのAPを補助bestと退化判定に用いる。領域診断は上記の事後計算とする |

APはGT陽性なしなら未定義、陽性があれば陰性なしでも定義する。FPR動作点は陽性／陰性の両方を必要とする。Precisionは予測陽性0、RecallはGT陽性0なら未定義。DiceはGTまたは予測に陽性があれば式どおり、重なり0は0、両方空なら未定義とする。Negative-only動画はFP診断へ残す。全ignore・入力欠測・評価失敗を正当な空集合と区別し、未定義はnull＋件数、失敗は別状態で記録する。

`p_femur>0.5`との同義性は、2確率の和が厳密に1の数学的説明に限る。有限精度では相補性が厳密でない場合があるため、2列argmaxを実装・検証の正本とする。

Dice・AP等の点一致だけで最終ROIの有用性を断定しない。精密GTを参照する場合、有用なROI余白もFPとなり得る。既存領域診断は代理診断であり、正しい輪郭・物理骨長・立体構築の成功を保証しない。

### 6.3 時点・seed集約・checkpoint選択

| 項目 | 確定規則 |
| --- | --- |
| 固定主比較 | Epoch5/10/20を全seedで同時点比較。Epochごとの比較は同seed差を求めた3seed平均を基本とする |
| 順位用スコア | `Q_a=(1/9)Σ_(s∈{42,100,200})Σ_(e∈{5,10,20}) AP_pooled(a,s,e)`。各時点・全seed値、Dice/P/R/領域診断も残す。Qは指標平均で、予測ensembleや最終epoch単独性能ではない |
| 補助best | 各runのepoch1〜20のpooled AP最大、完全同値は最早epoch。全20epochの評価・有限APを必要とし、欠測／非有限時にloss等へfallbackしない。固定主比較の判定を上書きしない |
| Seed変動 | 同seed差、3seed平均・標本SD・範囲・全値を表示。動画別は同epochの3seed平均paired差の中央値／分布／勝敗とseed別差を提示。動画×seedを独立54動画としない |
| 比較表 | 全9条件の結果／Q順位、全8context対C0、同位置C2-k対C1-kの4組を提示。最高seedだけを使わない。初回は記述的比較で、統計的有意性を保証しない |
| 引渡し | 選ばれたarchitectureの各seedの補助bestを3組とも保持。Best seed選択なし。Production採用・internal_test解禁とは別判断 |
| 成立条件 | 各条件の必須固定結果3seed×3epoch＝9組を必要とする。欠けた条件は完全な採用判定を行わず、途中結果は記述に限定。0埋め・失敗seed置換なし |

同一検査の複数動画を独立患者と呼ばない。Validationによる構造・位置・epoch選択を開発上の選択と明示し、独立test性能と呼ばない。同seed再実行は技術原因・変更来歴を記録し、性能都合の再試行を行わない。表示用の丸め前の計算値へ、指定の比較演算を適用する。

### 6.4 改善・非悪化の数値条件

以下は候補とC0の同seed・同epoch差を基本とする実験前の運用条件であり、臨床許容値・統計的有意性・最適閾値の保証ではない。APの差0.005とRecallの差0.01等は絶対差、遠隔FPの1.05倍は相対比として区別する。

**改善した固定epoch**は次をすべて満たすepochとする。

| 指標 | 確定条件 |
| --- | --- |
| Pooled AP | 3seed平均差≥+0.005 |
| Recall@FPR1/5/10% | 2水準以上で3seed平均差≥+0.01（1 percentage point） |
| 動画別AP | 同epochの3seed平均paired差の中央値>0、評価可能動画の過半数で差>0。同値は勝ちに数えない。18動画が評価可能なら10動画以上 |
| Seed方向 | 同epochのAP差が3seed中2seed以上で>0 |

固定3epoch中2epoch以上で改善条件を満たすことを求める。残りのepochの3seed平均AP差は≥−0.005、各seedの3固定epoch平均AP差も≥−0.005とする。

次の非悪化条件を固定5/10/20のすべてで求める。

| 診断 | 確定した許容範囲 |
| --- | --- |
| Pooled hard Dice | 3seed平均差≥−0.01 |
| 動画macro hard Dice | 共通評価可能集合で3seed平均差≥−0.01、集合・件数を記録 |
| 固定argmaxのpoint Recall | 3seed平均差≥−0.01 |
| TP0動画数 | 3seed平均では増加なし、各seedの増加は最大1動画。GT陽性動画を対象とし分母を明示 |
| Frame存在Recall／Precision | それぞれ3seed平均差≥−0.02 |
| 遠隔FP数 | 同じ固定評価対象で3seed平均がC0の1.05倍以下。C0=0なら候補も0。遠隔FPは、既存S5-17のP0のFP空間分類のうち`gt_frame_far`（同frameでGT断面から遠いFP）と`gt_absent_frame`（GT陽性のないframeのFP）の**点数**の和とする（教師有効background点に対するFP点数。frame数・instance数ではない）。`gt_near`はGT近傍のFPとして記述し、ROI余白としての有用性・無害性を保証する表現にしない。分類不能の`gt_scale_undefined`は遠隔へ加えず、4区分の点数・総FP点数・分類不能率（`gt_scale_undefined`／総FP、総FP=0なら未定義）を併記する。同じGT・座標系・既存距離規則・固定評価集合で比較し、結果を見て分類・閾値・集合を選び直さない。分類不能率に自動拒否の閾値は設けない |
| 既存P0の2D幾何 | 動画別絶対相対誤差の中央値の増加が3seed平均で≤0.05 |

Point Precisionは必須報告とし単独の拒否条件にしない。Dice・frame Precision・遠隔FPを併用し、ROI余白と有害な過剰領域を区別して解釈する。C0で定義できた必須幾何指標が候補で未定義なら非悪化を通過させない。両者とも未定義なら0置換せず判定不能とする。GT側評価対象を固定し、比較集合・定義件数の変化を隠さない。

**Frame存在Recall／Precisionの定義喪失（報告書§170 K1、実結果の前に固定）**：同seed・同epochで基準側に定義されたFrame P/Rが候補で正当に未定義となった場合は、そのFrame項目の非悪化失敗とする。C0比較だけでなく、代表C2対C1の非悪化でも同じ規則とする。両側未定義、基準側だけ未定義は判定不能とし、0埋めしない。欠測・入力失敗・表の停止を定義喪失に変換しない。複数seedで喪失と判定不能が併存した場合は、失敗情報を保持した判定不能とする。Pooled Dice・point Recall・P0幾何の扱いと、必須未定義を失敗より優先する§6.6の判定順序は変えない。したがって、別の必須未定義があれば失敗理由を保持した判定不能となり、この規則で全体の選択が必ず進むわけではない。

### 6.5 不一致・退化・構成選択の数値規則

Window不一致は2window以上から予測された元pointを対象とし、点ごとの骨確率max−minと、陽性／陰性予測が両方ある点の割合を集計する。GT陽性／陰性別、動画別平均・中央値・対象点数を表示し、M=1／M≥2を層別する。単独予測点を0埋めして分母へ加えない。不一致減少は採用の必須条件にせず、誤予測の一貫化を改善としない。

各seedで、validation APが過去最高値より0.005以上低い状態が3epoch連続したら、持続的な退化として記録する。開始はその3epochの最初とする。候補の退化開始がC0より3epoch以上早い場合は採用判断を保留して理由を確認する。観測されなかった開始時点を無理に数値化せず、過学習機序の確定とも扱わない。通常の性能変動によるarm別early stoppingは行わず20epochを共通完了する。既確定の数値異常・入力／来歴不一致等による停止は維持する。

| 構成選択 | 確定規則 |
| --- | --- |
| 選択対象 | C0への改善・非悪化条件を通過した候補から選ぶ。平均の最高値だけで採用しない |
| 実質同程度 | Q差が0.0025未満を運用上の同程度幅とする。統計的同等性の証明ではない |
| C2優先の追加効果 | 最良の採用可能C1に対しΔQ≥+0.0025、2固定epoch以上で平均AP差>0、2seed以上で期間平均AP差>0。C1に対しても§6.4の非悪化条件を満たす |
| 小さい方式差 | 上記追加効果が小さい場合はC1を優先する |
| 同方式の同程度 | 追加parameterが少ない候補を優先し、なお同順位なら事前固定の条件番号順で選ぶ |
| 位置の解釈 | 同位置の4組は必ず報告。最良C1と最良C2の位置が違えば、方式＋位置を含む構成全体の比較と明示する |
| 採用なし／判定不能 | 採用条件を満たすcontextがなければC0を保持。必須未定義・未完走は効果なしと区別し判定不能とする |

### 6.6 採否の判定順序・例外・最終選択

各context条件を、評価成立→非悪化→改善→退化確認→構成選択の順に判定する。数値は§6.4〜6.5を使用し、高いQで非悪化違反を相殺しない。

| 判定状態 | 確定した扱い |
| --- | --- |
| 採用候補 | 必須評価が成立し、全非悪化・改善条件を通過し、退化保留がない候補。候補集合から方式・位置を選択する |
| 不採用 | 有効な評価が揃っているが改善／非悪化条件を満たさない。今回の条件で採用基準未達とする |
| 保留 | 退化等の確認が必要な候補。確認前に採用へ進めない。保留を解消するまで、その候補を含む最終選択を確定しない |
| 判定不能 | 必須結果欠測・未完走・必須指標未定義等で完全判定ができない。効果なし／不採用と区別する |

**必須結果・評価集合**：全9条件の正式な順位・構成選択は、全27runの必要結果が揃ってから行う。途中で成立したpaired比較は報告できるが、欠けた候補を除いて最終勝者を決めない。各条件の固定結果9組と補助bestに必要な全20epochの有限AP・評価を保持する。APの動画比較はGT陽性ありの共通集合を固定し、Dice等も比較集合・定義件数を記録する。不利な動画を除いて平均を改善させない。正当な未定義と入力／計算失敗を分離し、必須幾何の片側／両側未定義は§6.4に従う。0埋め・失敗seed置換なし。

**退化例外**：各seedで候補とC0を対応させ、以下を適用する。1seedでも保留分岐なら候補を保留し、平均で隠さない。保留は自動不採用ではないが、確認のためにepoch／seed／閾値を選び直さない。

| 同seedの観測状態 | 確定処理 |
| --- | --- |
| C0・候補とも退化開始観測 | 開始epoch差を比較し、候補が3epoch以上早ければ保留 |
| 両者とも未観測 | 早期退化による保留は発動しない |
| C0のみ観測、候補は未観測 | 早期退化による保留は発動しない |
| C0は未観測、候補のみ観測 | 正確な開始差を確定できないため確認対象として保留 |

**同方式の代表選択**：保留／判定不能を解消した採用候補について、方式ごとの最高QをQ_maxとし、`Q_max−Q<0.0025`の候補を同程度集合にする。集合内で追加parameter最少、同数なら条件番号の小さい順で代表を選ぶ。候補間の近さを連鎖させて同程度集合を広げない。Runtime／VRAMは記録するが、確定tie-breakを事後に変更しない。

**方式の選択**：採用候補C1とC2の両方がある場合、上記代表同士に§6.5のC2追加効果・C1に対する非悪化を適用し、C2優先条件を満たす場合にC2、それ以外はC1を選ぶ。採用候補C1がない場合、C0への改善／非悪化・退化条件を通過したC2は選択可能とし、存在しないC1への追加効果を要求しない。C1のみならその代表を選ぶ。同位置4組の結果は採否にかかわらず提示する。

**最終結論・引渡し**：評価完備で採用条件を満たすcontextがない場合はC0を保持し、「今回の条件で採用基準未達」とする。欠測なら判定不能、保留候補があれば解消前にそれを含む最終選択を確定しない。選ばれたarchitectureの各seedの補助best3組を保持し、最高seedだけを代表にしない。技術的失敗の再実行は同seed・同条件を原則とし、原因と変更来歴を記録する。成績が悪かったための再実行は行わず、共通処理の修正が比較へ影響する場合は影響範囲を再確認する。

③の評価・選択／数値と④の判定手順は確定している。Step5は実装前の比較仕様・採否契約の策定として完了し、実装interface・parity・資源検証計画は§7.1〜7.5で確定している。評価の意味・分母・数値条件を実装判断で黙って変更しない。仕様完了は27runの実行許可・性能評価の完了を意味しない。

## 7. Backbone交換方針

動画単位管理、tokenizer、context、fusion、元pointへの出力対応はbackboneからできる限り分離し、固有の特徴取得・後段処理再開はfeature adapterで扱う。PointNeXt-Sのadapter・動画入力・実装interfaceの契約は§7.1とする。Config・保存keyは§7.2に従い、adapterの関数名等は実装段階で定める。

| Backbone | 対応させる内容 |
| --- | --- |
| PointNeXt-S | 最深Encoder、SA3、FP1後、Decoder最終の取得と指定位置への融合・後段再開 |
| PointNet++系 | SA／FP深さ、skip、座標対応を調べて意味的な段を定義 |
| PTv3等 | serialization／patch／voxelから元pointへの対応と段階的復元・再開 |
| Sparse Convolution系 | voxel座標とpoint対応、upsamplingとの接続 |
| Temporal backbone | 既存の時間伝播と追加共有を分離できる対照 |

PointNeXt-SのSA3↔FP1の点集合・幅の一致を他backboneへ一般化しない。

### 7.1 PointNeXt-S adapter・動画入力・実装interface（Step6 S6-1）

対象コード版はStage5 `6cb39dc`、PointNeXt `b7ec10f`、OpenPoints `c237b59`（tree同一の`db31e0d`）とする。根拠は静的監査報告書`stage5_s5_19_0_shared_backbone_static_audit_report.md`（版1、2026-10-16）である。以下の契約は実装の論理要件であり、実装・テスト・実測の完了や開始承認を意味しない。

| ID | 確定した契約 |
| --- | --- |
| I-1 特徴取得・後段再開 | 既存moduleを段階ごとに明示的に呼ぶPointNeXt-S adapterで実現する：`encoder.forward_seg_feat`→`decoder.decoder[k][0]`（FP各段）→`head`。OpenPoints本体は変更しない。`decoder.forward`の再利用はC0の全経路（既存`forward`と同じ）だけとする。Decoderは呼出し元の特徴リストを書き換え、FP出力がSA3〜stemのslotを同じshapeで上書きする。そのためadapterはコピーしたリストで処理し、位置4のSA3特徴はFP1実行前に参照を取る。位置1〜4のsource/target・再開点は§4.1・§5.2の定義どおりとする |
| I-2 module所有・key | 新規tokenizer・context・fusionは`pointnext`と同じ親moduleに別prefixで登録する。Backboneを別階層へ包み直さない。Adapterは`nn.Module`にせず、backboneを二重登録しない。既存`pointnext.*` keyは§3.6に従い厳密照合し、新規prefixのkeyだけを明示的な初期化対象とする。新規prefixは`s519_context`とする（§7.2） |
| I-3 段の実在mask | Adapterがtensor shapeから`[1,N_s]`のboolとして作る。初回はb_w=1・paddingなしなので全てTrueとなる。`valid_mask`・labels・`point_indices`を実在maskへ流用しない。Tokenizerのpoolingとfusionはこのmaskだけを使う |
| I-4 内部段0点 | Adapterは入力`N_w`から各段の点数（`N_w//4`、`//16`、`//64`、`//256`）を求め、**最初のsampling・custom opを呼ぶ前に**`N_s≥1`を検査する。違反（`N_w<256`）は処理異常として明示的に停止する（§6.1）。空windowの除外とは区別する。さらに、**`N_w<768`（SA4が3点未満で、FP1の補間近傍が3点に満たない）も、custom opの前に明示的に停止する**（fail-fast）。停止の理由は、内部0点（`N_w<256`）と少近傍（`256≤N_w<768`）を区別して記録し、黙って処理しない。R-1では、train_core・validationに該当するwindowは0件（最小52,266点）で、この規則は比較条件に影響しない。internal_testや将来の推論データで該当した場合は、その時点で別途判断する |
| I-5 動画単位の入力 | 既存Dataset・sample index（非空windowのみ）は変更しない。訪問の母集合は非空windowの`samples`ではなく、**全動画index**（Datasetの`h5_paths`）とする。既存Datasetを包む新設の動画単位wrapper（またはsampler）が、`h5_index`ごとの全非空windowを`window_id`順に1 Batch（B_v=1）とする。非空windowのない動画（M=0）も、動画identityを持つ空のwindow listとして訪問枠に残す（§3.4、§6.1）。既存Datasetは全sampleが空の場合に構築時に停止するため、全動画空はその停止を診断として記録する。動画順だけをepochごとにreplacementなしでshuffleし、乱数はmodule構築と分離した専用generatorから得る。Collateは各windowを単独で既存collateに通すwindow listとし、windowごとのpaddingを0にする。元`window_id`・非空ordinal・実N・`point_indices`・`frame_order`を保持する。M_vは非空window数とする。動画単位のI/O最適化は初回基準に含めない |
| I-6 分母取得・backward | 各動画で`S_v=Σ_w loss_sum_w`と`Z_v=Σ_w Z_w`を作り、`Z_v>0`なら`S_v`からbackwardして当該動画のgraphを解放する。更新groupの終了時に`Z_G=ΣZ_v`で全勾配を1回だけ除し、その後clip・optimizer.stepを行う。CEだけの初回ではCPUでの分母先読みを必須としない。動画内のwindowでbackwardを分割しない。`Z_G=0`等は§3.4に従う |
| I-7 checkpoint／recompute（2026-10-18、M-1） | **初回は、全9条件・全学習動画で、windowごとに勾配を保つcheckpointを使う**（full-gradientを維持し、stop-gradientや切り離したcacheへは変えない。動画単位のloss・正規化・K=2の更新境界も変えない）。**C0**：各windowの入力からlogitsまでの全経路を1区間として再計算する（fusion地点がないので、C1・C2の区間Aとは別の定義）。**C1・C2の位置1〜4**：各windowの入力から、その位置のtoken sourceとfusion targetを取得する地点までの**区間A**を再計算する。区間B（fusionの後から残りのDecoderとHeadまで）は初回の基準に含めない。動画の規模による切替は行わない。「共通」とは、事前に定めた方式を全armへ一貫して適用するという意味であり、境界や再計算量がarmによらず同じという意味ではない。いずれの方式でも、decoderの特徴リストはコピーし、同じshapeのslot上書きによる無言の再計算誤りを防ぐ。`use_reentrant=False`を明示する。根拠はR-3の2回目（合成点群）：最大規模では、checkpointなしだとP1がOOM、C0・P2も安全余裕を満たさず、checkpointありでは全条件で十分な余裕があり、勾配も揺らぎの閾値以内で一致した。R-3で直接測ったのはC0とC2の位置1・2であり、C1と位置3・4での成立は実測していない。最終実装では、全9条件について、勾配・再計算の正しさと最大規模での容量を確かめる。区間A＋B（M-2）は初回の基準とせず、Aだけでは余裕が足りない場合に、追加の検証を伴う候補として再検討できる。**規模に応じた使い分け（M-3）**は、学習回数が増えてS6-5で見積もる総GPU時間が許容予算を圧迫する場合に検討する将来の案で、現時点では採用せず、切替の閾値も決めていない。検討する場合は、事前に固定した切替規則（Σ N_wだけでなくwindow数・最大window点数・構造による容量差も確認）、同じ動画には全armで同じ判断、全9条件での安全余裕・勾配一致・境界付近の確認、R-1の分布と実測時間による短縮効果と分岐・検証の費用、適用する実験群とコード・設定の版の記録を条件とし、M-1の比較へ無記録に混在させない。実行中のOOMを理由に黙って方式を切り替えない |
| I-7a 座標演算memo（2026-11-17追加。2026-11-26 P5で最終受入、2026-12-01 seed 100・200の正式学習を受入） | **状態（現行）：ユーザーが段階III・IV（seed 100・200）への適用を採用した（報告書§313.6〜313.7）。実装と検証（VB-G1〜G3、VB-C4）を経て、P5で本方式を最終受入した（§359）。seed 100・200の正式学習（各9 run・180 epoch）を本方式で完了し、受入された（§361・§363）。** 追加時点（2026-11-17）の記述では、実装・検証・正式受入の前だった。 checkpointの区間はI-7のM-1のまま（C0：windowの全経路、C1・C2：区間A）とし、再計算の中で、学習するparameterに依存しない座標演算（FPS、ball query、three_nn）の出力だけを、最初のforwardで記録したものから再生する。実行方式の名前は`m1_geometry_memo`とし、M-2・M-3とは区別する。適用の条件：学習する特徴の演算は再計算し、その勾配の経路を切らない（stop-gradientや切り離したcacheへは変えない）。演算の順序・引数・入力と出力の構造・区間の対応は再生の前にその場で確かめ、入力の値（in-placeの変更の有無を含む）はGPU上で照合して、動画のbackwardの直後・更新（正規化・clip・optimizerのstep）の前に確定する。不整合は停止し、その動画の勾配で更新しない。実行方式は学習の契約に記録し、resumeで変えない。seed 42（M-1）との経路の差は、比較の記録に明記する。seed 100で問題が出た場合はmemoを中断し、M-1（固定source `75b794d`と同じ内容）でseed 100・200を固定の初期化から別runとして実行する。詳細は[memo計画](stage5_s5_19_s19_9_memo_plan.md) |
| I-8 fusionの実装形式 | Fusionの点ごとの線形層は、OpenPointsの`[B,C,N]`配置に合わせてConv1d(kernel 1)で実装する。数式は§5.4と同値とする。Token vectorに作用するtokenizer・MHA・FFNは通常のLinearとする。初期分布は§3.6の`U(±1/√fan_in)`（fan_in=入力ch）を維持する。`[out,in,1]`を規範とし、同じ値の`[out,in]` viewで共通初期tensorを照合する（§7.2） |
| I-9 構成時の検査 | Backbone／head dropout=0、norm=GroupNorm・group数8、decoder各段が単一FPであること、parameter float32・AMPなしを構成時に検査し、違反は停止する。黙って修正しない |

Fusionの残差加算はout-of-placeとする。Target特徴は逆伝播用に保存されたReLUのin-place出力であり、in-place加算はできない。Custom opはCUDA専用であるため、PointNeXt本体を含むparityはGPUでの合成検証で確認する。検証項目・合格基準は§7.3に従う。実行時の具体的な対象・上限・許可範囲は後続の実行計画で固定する。

### 7.2 Config・初期値・保存／読込み・resume（Step6 S6-2）

本節はS2-1〜S2-6として確定した実装契約である。実装・実機検証・private artifact読取り・学習開始の承認を意味しない。

#### 7.2.1 Preset・要求設定・有効構造（S2-3）

初回27 runは`s519.preset`でC0、C1-1〜4、C2-1〜4のいずれかを選ぶ。方式、source/target、Ds/Dt、幅32、4 heads／幅8、FFN幅128、r/n/f全オン、M-1のcheckpoint区間はpresetから導く。継承backboneは§2.1の値を明示的に解決する。初回実験では、これらの個別上書き指定は、同値の指定も含めて受け付けず停止する。run seedは42／100／200のいずれかとする。

幅・head数・r/n/fを変更できる実装要件は維持するが、その機能は将来の独立実験用とし、初回presetの実行入口からは使用しない。未知preset、整除違反、実際のch数との不一致、M-1からの逸脱を黙って補正しない。

| 記録key | 内容 |
| --- | --- |
| `s519.requested` | 起動時に要求されたS5-19設定 |
| `s519.active` | preset、方式、source/target、Ds/Dt、token幅、head数・head幅、FFN幅、r/n/f、作成module一覧、ブロック順序、初期化仕様版、`checkpoint.mode`と区間の定義、`checkpoint.use_reentrant=false`、`backbone`配下の解決済みbackbone/decoder/head全構成（§2.1） |
| `s519.active_sha256` | 有効構造を正規化したJSONのSHA-256 |
| `s519.parameter_counts` | module別・合計の有効parameter数、§5.5の理論値と一致するか |
| `s519.training_contract`・`s519.training_contract_sha256` | 学習契約とそのSHA-256（§7.2.5） |

`s519.active.backbone`にはモデル識別子、encoder/decoder/headのクラスと全解決済み引数、blocks/strides、width/expansion、radius/nsample、SA設定、集約/grouping、conv/activation、normの全属性、入力/出力幅、dropout/global feature等を含める。元Configの未解決な省略表現だけをhash対象にしない。radius/nsampleだけが異なりweight key/shapeが同じ場合も構造hash不一致で起動/resumeを拒否する。仕様schemaは未実装の`s519-state-v1`の完全な定義として記録する。

`checkpoint.mode`はC0では`full`、C1/C2では`A`。構造hashと学習契約hashは別に照合する。hash対象のJSONはkeyを辞書順、余分な空白なし、UTF-8、非有限値禁止として正規化し、schema版を記録する。初回のschema版は`s519-state-v1`とする。

#### 7.2.2 Module・保存key・有効parameter（S2-1・S2-4）

既存の`pointnext.*`は変更せず、同じ親に`s519_context`を登録する。adapterにbackboneを二重登録しない。

| prefix | 内容 |
| --- | --- |
| `s519_context.tokenizer` | `proj`、`norm`。C1/C2だけ |
| `s519_context.block` | `attn`、`norm1`、`ffn`、`norm2`。C2だけ |
| `s519_context.fusion` | `conv1`、`conv2`。C1/C2だけ |

C0は`s519_context`自体を作らず、C1はparameterを持たないmean演算に対してblockを作らない。将来nオフでは追加LNを作らずidentity演算、fオフではFFNとnorm2を作らない。共通tokenizer LNと点特徴残差は別契約である。無効moduleは生成・保存・optimizer登録をしない。初回の有効parameterは全て1つのAdamW groupへ登録する。module別parameter数を§5.5と照合し、不一致は停止する。

#### 7.2.3 Module別乱数・共通初期tensor（S2-2）

初期化仕様版を`s519-init-v1`とする。導出入力は配列`["s519-init-v1", run_seed, role, dimensions]`とし、run_seedとdimensionsの要素は整数、roleは下表のASCII文字列とする。配列を空白なしのJSONとしてUTF-8化し、SHA-256の先頭8 byteを符号なしbig-endian整数として解釈し、`2^63`で剰余を取った値を専用generatorのseedとする。Pythonの組込みhashやmodule構築時のglobal RNG消費順には依存しない。

| role | dimensions | 共通化 |
| --- | --- | --- |
| `tokenizer` | `[Ds]` | 同seedのC1-k/C2-k、同Dsの位置3/4 |
| `fusion` | `[Dt]` | 同seedのC1-k/C2-k、同Dtの位置3/4 |
| `c2_block` | `[]` | 同seedのC2全4位置 |
| `sampler` | `[epoch]` | 同seed・同epochの全9条件。epochは1始まり |

新規moduleはCPU・float32で、役割ごとのtorch generatorを用いて明示初期化する。乱数消費順は、tokenizerはproj weight→bias、fusionはconv1 weight→bias、C2 blockはpacked QKV weight→O weight→FFN第1層weight→bias→第2層weight→biasと固定する。0/1で設定するtensorは乱数を消費しない。分布・固定値は§3.6のままとする。FFN第1層／第2層の保存名は`ffn.fc1`／`ffn.fc2`とする。

samplerは各epochで上表から専用CPU generatorを作り、Datasetの全動画index順を基準にreplacementなしの順列を作る。module構築と独立し、同seedの全9条件で動画順と更新groupを揃える。保存時にはepoch・次epoch・順序生成規則の版とsampler状態を残し、resumeでは次epochの派生seedから同じ順序を再構成する。完了済みepochのgenerator状態を次epochへそのまま流用しない。

順列の生成方式の版を`s519-sampler-v1`とする：各epochで、上表の派生seed（`["s519-init-v1", run_seed, "sampler", [epoch]]`）で初期化した専用CPU `torch.Generator`を用い、`torch.randperm(len(h5_paths), generator=g)`で固定されたDatasetの全動画index順（M=0動画を含む）を並べ替える。これは順列生成方式の版であり、派生seed式を置き換えない。方式の版と基準index順の対応を保存記録・学習契約へ含める。

新規開始時にPython・NumPy・torch CPU/CUDAのglobal RNGをrun seedで初期化し、その状態をcheckpointへ保存する。samplerと新規module初期化は専用generatorを使い、global RNGの消費に依存しない。resumeでは§7.2.5の順に復元し、最後に保存したglobal RNG状態を戻す。その後にrun seedで再初期化しない。global RNGの固定をCUDA演算の全経過のbitwise一致保証とは扱わない。

fusionの規範weight形状は`[out,in,1]`とし、Linear相当との比較は同値の`[out,in]` viewで行う。同じ分布だけでは共通初期tensorの一致とみなさない。起動時に既存部分、新規module別、model全体の初期tensor hashを記録する。hash対象にはkey・shape・dtype・CPU連続配置の値を含め、方式とruntime版を記録する。同seed対応moduleの一致、全seed固定部分の一致、乱数部分の集合の異seed差を区別して照合する。

#### 7.2.4 初期artifact・学習済み重みの読込み

初期artifactは§3.6のファイルhashを先に照合する。そのmodel state dictのkey集合は、`model.pointnext.state_dict()`へ`pointnext.`を付けた集合と完全一致を要求し、shape・dtypeも照合する。metadataをmodel state dictのkeyと混同しない。未知・欠損keyや不一致があれば停止し、黙ってkeyを捨てたりrandom初期化へ切り替えたりしない。照合後にprefixを外し、既存`model.pointnext`へ`strict=True`で読み込む。新規部分は§7.2.3により初期化する。model全体への`strict=False`で不一致を隠さない。

artifactの実際のkey集合は未確認であり、許可された後続検証で照合する。初期artifactからの新規開始、学習済みcheckpointからのresume、推論用読込みを別の入口とする。S5-19のresume・推論は保存されたpresetでmodelを構築し、model全体を`strict=True`で読み込む。推論のwindow設定も保存記録から定め、要求と不一致なら停止する。

#### 7.2.5 保存・resumeと変更可能設定（S2-5・S2-6）

resume対象は、当該epochの全更新groupを更新またはskipし、勾配・分母等の集計状態を消去し、validationを完了したepoch境界のcheckpointだけとする。epoch途中・group途中からのresumeは初回の範囲外。途中停止時は最後の完了epochから再開する。

既存の`model`・`optimizer`・`config`・`epoch`・`train_metrics`・`val_metrics`・`best_score`を保持し、次を保存する。

- 次のepoch番号、訪問Batch数・実更新数・分母0 skip数・端数group数の累計。
- sampler状態と順序生成規則、torch CPU／CUDA・NumPy・PythonのRNG状態。
- epoch別履歴、best値とそのepoch、同値時の選択に必要な情報。
- 要求Config、有効構造、学習契約、各hash、schema・初期化仕様の版。
- 初期state hash、初期artifact hash、コード版・source hash・runtime版。

学習契約にはseedと派生規則版、splitのpin・動画identity、label policy・特徴・正規化・window、loss・class weight・ignore・smoothing・正規化A、動画Batch size・K・更新境界・clip・scheduler、AdamW設定とparameter group、float32・AMP／augmentation／dropout設定、20 epochの比較期間、初期artifact hash・初期化仕様版、`num_workers`を含める。要求から作った契約を保存契約と照合し、構造・学習契約のどちらかが不一致ならresumeを拒否する。保存契約を照合の基準とするが、初回の確定preset・学習条件の起動検査も維持する。

**resumeで変更可能なのは、出力先とログ表示の冗長さだけ**とし、変更は来歴へ記録する。`num_workers`は初回固定し、変更可能項目へ含めない。初回の具体値は0（§7.4）とする。将来変更を許す場合は入力値・動画順・更新group・乱数系列の不変性を確認し、別途仕様を更新する。

復元は、構造と学習契約の照合→model構築と厳密読込み→optimizer構築・状態読込みとparam_groupsの設定照合→counter・履歴・bestの復元→samplerの復元→最後に全RNG状態の復元、の順とする。optimizerのparameter対応も保存構造と一致させる。新規開始で旧optimizerを引き継がず、resumeでoptimizerや履歴をリセットしない。

custom opのbackwardの揺らぎがあるため、中断なしrunとの全経過のbitwise一致を保証しない。復元状態・CPUでの継続一致・GPUでの次のbackwardは§7.3で検証する。複数更新後GPU parameter差は初回の合否項目に含めない。

### 7.3 検証項目・合格基準（Step6 S6-4）

S4-1〜S4-7を採用し、詳細一覧は`stage5_s5_19_0_s6_4_verification_matrix.md`版9とする。本節が確定仕様の正本である。これは検証計画の確定であり、実装・新規検証実行・private読取り・R-4・学習開始の承認ではない。

#### 7.3.1 検証の順序と範囲

V0静的確認→V1 CPU合成→V2 GPU合成→V3限定実データの順とする。前段階の必須検証が不合格・判定不能・保留・未実行なら次段階へ進まない。時間等の記録のみの項目は数値の合否条件と区別する。新規実装の静的確認後、後続の実行許可範囲に従って実施する。

- V1：Config、key、初期化、動画管理・順序、loss正規化・更新境界、保存・resume、評価の合成例、停止・来歴。Policy §7.2のseed式と生成順序、初回上書き拒否、num_workers変更拒否と許可された表示／出力先変更を検証する。将来用r/n/f切替は合成fixtureで論理と有効module・保存keyを照合し、初回27 runの条件は変更しない。
- V2：実PointNeXtで4位置の取得・再開、全8 context条件のzero-init identity、zero-init前後の勾配、位置4の3経路、動画分離、M=1、mask、checkpoint、推論（C1/C2の保存・読込み後の推論経路を含む。V-INF-3はV1とV2の両方で必須）・resume、容量を確認する。**全9条件**で小規模のcheckpointあり／なしの勾配一致と、最大規模L・K=2でM-1の容量を確認する。最大規模checkpointなしを全9条件で再実行することは要求しない。
- V3：実際の初期artifactの厳密照合、少数validation動画での既存推論とC0新経路の一致（R-4）を確認する。対象動画・checkpoint・読取り範囲・共有集計値・実行上限は実行計画で固定する。internal_testは封印する。

C0はI-1どおり既存forwardを呼び、不要な段階adapter経路を追加しない。位置1〜4の段階取得・再開は別に照合する。動画間分離はAの入力・parameterを固定してBだけを変え、AだけのS_Aに対する勾配で比較する。Bが更新group分母に与える影響を漏洩と誤認しない。実在maskのGT非依存はlabels/valid_maskだけを変えたforwardで確認し、教師変更後のlossや勾配の一致を要求しない。

初回はpoint paddingなし。token paddingを実装で使う場合はpadding token変更による実token出力の不変性を検証し、使わない場合に検証目的だけで追加しない。評価は既存器との一致と、採用済みAP・Dice・ignore・定義不能・FPR動作点等の手計算可能な合成例を併用する。

#### 7.3.2 数値と合否

| ID・対象 | 確定した基準 |
| --- | --- |
| 決定的な量 | index、window構成、point対応・票数、key、shape、dtype、counter、hash、動画順は完全一致 |
| S4-1 forward | logits・集約後確率の最大絶対差≤1e-5、loss相対差≤1e-6。loss相対差は`abs(loss-loss_ref)/abs(loss_ref)`、参照0なら比較側も厳密に0。非有限値は先にerror |
| S4-2 最終label | 全点の確率基準とlabel完全一致を別報告。label不一致が全て両経路のp_femur∈[0.5−1e-5,0.5+1e-5]に限られ、確率基準・有限性が成立してもneeds_review。自動の例外合格は設けない。件数・確率を報告して個別判断する。それ以外の不一致は不合格。index・map・票数は例外対象外。[0.5,0.5]の2列同値がbackgroundとなる規則と、有限精度で2列が厳密相補でない場合も2列argmaxへ従うことを別検証 |
| S4-3 loss集約 | CPU float64で、動画別backward＋Z_G事後除算とΣS/ΣZの勾配を比較。全体相対L2差≤1e-12。参照norm0なら比較側も厳密に0。key/shape/None状態・有限性を先に照合 |
| 勾配 G（V1のCPU stub） | 同一初期state・同一fixtureに限定し、R-3計画版7のL-1を使用。checkpointなし3回の3組の全体相対L2差の最大noise_totalから`T=min(2e-4,max(1e-5,2×noise_total))`。noise_total>1e-4なら判定不能。新しい実装・条件・fixtureで測り直し、過去runのTをそのまま流用しない |
| 勾配 G（V2のGPU比較。2026-11-05改訂） | 同一初期state・同一fixtureに限定し、L-1を使わない。**G-R**：D1と参照backwardによる比較で、全要素の完全一致をpass、相対差≤1e-6の丸めの水準をneeds_review、それ以外をfailとする。V-GRAD-3の枝の和だけは許容差1e-6以内の一致とする。**G-P**：本番経路で正常比較が閾値`max(1e-3,10×noise)`未満であること、必須負例の差が閾値以上であることを確かめる。**H1**：参照と本番の差の最大≤1e-3を前提とする。W2は記録とし、H4・B_TOLの余裕は受入時に管理側が確認する。G-Rの一致は本番経路の数値の正しさまでは保証しない。D1と参照backwardは検証processの中だけで使い、本番のコードと設定は変えない。詳細は検証仕様版9 §7.1aと統合仕様 |
| parameter別勾配（V1のCPU stub。V2は上の行） | 参照norm≥1e-12なら相対L2差≤1e-3、参照norm<1e-12なら比較側norm<1e-10。全体参照norm0なら全体比較normも厳密に0。両方Noneは一致、片側None／他側0tensorは不一致。非有限値を先に停止 |
| zero-init Z | 有効教師を持つ非退化fixtureの最初のbackwardで、conv2より上流の有効context経路のloss勾配tensorは厳密に0。conv2自身・AdamW weight decayのparameter変化は除外。Noneを0へ自動変換しない。backbone全体normは非0、全parameterの非0を要求しない。M=1等でQ/K非0を無条件に要求しない |
| S4-6 resume | CPUの決定的stubで数epochの継続完全一致。GPUは復元直後のmodel/optimizer/counter/sampler/RNG完全一致、forwardと次のbackwardをF/Gで確認（Gは両側checkpointありのG-R・G-P）。複数回更新後GPU parameter差は初回合否に含めず、勾配の基準を流用しない |
| 容量 C | M-1・L・K=2で全9条件がOOMなし、総メモリから予備含む最大peak reservedと境界観測のallocator外使用分を引いたmargin_effective≥総メモリの10%。境界観測は連続最大の保証ではない。不正値を0で補正して合格にしない |
| S4-5 時間 | 合成点群での本番実装の時間を記録。実データ時間計測は正しさ検証の必須条件とせず、§7.4の正式学習開始後の初期9epochで行う。V3での追加時間計測は必須にしない。合成外挿の約11日を確定予算としない |

比較器は既知の全体／parameter別摂動を検出する自己検査を行い、片側None／他側0のcaseも含める。評価指標の浮動小数比較は同じ合成予測に対して絶対差≤1e-12とし、null・件数・分岐は完全一致を要求する。

S4-7として**位置4のsource取り違え検証V-ADP-5を必須**とする。C1-4/C2-4でSA3 sourceを直接照合し、非zero fusionの検証専用fixtureで誤ってFP1 sourceを使う負例を正しい参照から識別する（logits最大絶対差>1e-5）。学習開始時のzero-initは維持する。decoderの特徴リスト所有／再利用の誤りを検出するV-ADP-3も必須とし、正常対照の先行一致、意図した再計算誤りの検出を確認する。正常対照不一致・負例未検出はinconclusive、無関係な例外を成功にしない。

#### 7.3.3 結果管理・R-3実例の参照（S4-4）

実装時は、以下の既存実例を参照する。元ZIPは`s5_19_0_documents_and_results_20261018_144737.zip`、ZIP内基点および実装環境側の記録基点は`.tmp/s5_19_0_codex_static_handoff_20261013/`。更新文書と共に選択コピーを`references/r3/`へ同梱する。hashと役割の詳細は`references/r3/README.md`、検証一覧§7.3に記載する。

| 参照ファイル（基点からの相対パス） | 実装時の用途 |
| --- | --- |
| `r3_runs/20261017T105121Z/invocations.jsonl` | label・expected_ids・line_start/line_end・exit_codeの記録と結果行の照合 |
| `r3_runs/20261017T105121Z/results.jsonl` | ID別schema、source/runtime/state hash、比較差・status、OOM・memory/timeの実例 |
| `r3_runs/20261017T105121Z/summary.json` | 欠損・重複・想定外ID・error・review/not_run・OOMの集計。okでもOOM1件がある実例 |
| `r3_runs/20261017T085413Z/`の同名3ファイル | needs_review・主計測not_runの保留記録の実例。旧閾値を継承しない |
| `stage5_s5_19_0_r3_gpu_measurement_plan.md`版7 | §7.3〜7.4の比較器、§8のmemory、§9のschema・自己検査 |
| `stage5_s5_19_0_r3_selftest_v2_result_transcript.txt` | CPU自己検査55件の転記。S6-4追加caseは別途実装・検証する |

実装環境の`Stage5/checks/dummy/check_dummy_s5_19_r3_video_memory.py`、`s5_19_r3_harness_modules.py`、`check_dummy_s5_19_r3_video_memory.sh`も参照し、2回目resultsのpreflight.source_sha256と照合する。これらコード自体は当該ZIPと今回の同梱物には含まれない。

S6-4のrun ID・結果保存先・期待検証ID・schemaは新規に定め、R-3の41 ID・30 invocationを固定値として流用しない。invocationと結果行の対応、終了コード、欠損／重複／未知ID、schema、有限性、正常・負例の期待結果を検査する。**記録収集の完了と全必須検証の合格を別に表示**し、fail/error/inconclusive/needs_review/not_runをpassへまとめない。R-3の元結果を上書きせず、参照ファイルの版・hashを残す。既存R-3の合格をS6-4の実行済み合格として扱わない。

### 7.4 資源・時間・保存計画（Step6 S6-5）

S5-1〜S5-7を採用し、詳細を`stage5_s5_19_0_s6_5_resource_plan.md`版6に記載する。本節は計画上の契約であり、実装・新規計測・private読取り・学習開始の承認ではない。実データ時間・保存実サイズ・ホストRAM容量・利用可能GPU枠は未確認で、確認後に実行上限を固定する。

#### 7.4.1 実行資源と計測の段階（S5-1・S5-2）

基準環境のGPU1枚で1 runずつ実行し、ほかのGPU処理と同時実行しない。既存環境のGPUはRTX5090、torch総メモリ約31.35 GiB。環境の実際の版・容量は各実行の来歴に残す。全9条件の容量確認は§7.3のM-1・L・K=2・10%余裕を維持する。R-3の対象はC0とC2位置1・2であり、ほかのarm・本番・実データを実測済みと扱わない。

初回`num_workers=0`とし、入力順序とRAM使用を単純に保つ。最速という実測上の主張ではない。動画の先読み、全データcache、全windowの同時GPU転送、複数runの並行実行は追加しない。FP32、AMPなし、paddingなし逐次window処理、full-gradient、M-1、動画Batch1・K=2は維持する。

V0〜V3通過後、正式学習開始について別途許可された場合、seed42の全9条件を各第1epochまで実行し、学習・validation・保存を含む時間を計測してepoch完了checkpointへ保存する。全9条件を計測したところで残りの一括実行予算を確認する。条件・コード・入力・RNG・更新契約に変更がなく正常完了した第1epochは正式20epochの一部に数え、再初期化しない。追加pilotは作らない。性能を見てarm/seedを除外せず、初期9条件内と残りの実行順序は§7.5に従う。初期9epochの実行枠は開始前に確認する。途中停止・失敗epochを完了扱いしない。

#### 7.4.2 時間予算と見積り（S5-3）

確定した実験量は540 architecture-epoch、学習340,200 window処理、validation46,980 window処理、学習77,760動画訪問、validation9,720動画訪問、最大38,880予定更新である。分母0 skipを実更新回数と区別する。

実行時間は検証、学習、validation（推論・確率集約・評価含む）、保存・I/O・起動、技術再実行の予備を分けて計画する。各armのepoch壁時計時間t_aは、重ならない学習（入力待機含む）・validation・保存・epoch付帯処理の合計とする。run起動・復元は別記し、GPU区間計測を壁時計時間へ重ねて加算しない。

`T_remaining_base = Σ_(arm,seed) [残epoch数 × 観測epoch時間t_a] + 未実行のrun起動/復元費用 + 未実行の検証/最終集計費用`

`T_remaining_plan = 1.25 × T_remaining_base`

既消費分は実績として別計上し、残り部分に25%の運用予備を置く。最初のepochで得る観測値は後半の時間の上限ではなく、進行に応じて残時間見積りを更新する。全体の時間上限は、初期計測結果と利用可能枠を照合して残りの一括実行前に固定する。25%は統計的上限・失敗確率の保証・無制限再試行の許可ではない。GPU日（24時間占有相当）と暦日を区別する。

R-3最大Lの代表時間83.7秒/30 window＝2.79秒/windowを全340,200 windowへ当てた約263.7時間＝約11 GPU日は、**合成点群に基づく学習処理だけの暫定外挿**であり、総予算・実データ時間・上限/下限ではない。validation・保存・I/O・起動・検証・再実行を含まない。MED/P90は1動画step、LはK=2なので、これらをそのまま全epochの代表値として平均しない。

#### 7.4.3 保存とRAM・diskの余裕（S5-4・S5-5）

全27 run・20epochの計540 epoch checkpointを保持する。best/latestは対応epochファイルの参照とし、同じcheckpointを二重保存しない。全epochのvalidation指標・採否に必要な診断・履歴・来歴を保存する。point単位予測の長期保持は固定epoch5/10/20＋補助bestに限定し、同epochを重複保存しない。事後の領域診断に必要な予測・point/frame対応・評価集合・生成時来歴（checkpoint／run／epoch／対象集合との対応）を併せて保存する。固定epochではsanity3の予測も別表用に保持する。補助bestが固定epochと一致する場合は、その固定epochの成果物・診断を参照する別名として扱い、再推論・再診断しない。固定epoch以外の補助bestはvalidation専用とし、sanity3を追加推論しない。暫定best更新時に予測も保存し、最終best予測を得るための追加推論を前提にしない。新bestの保存成功後に参照を移し、固定epochの出力と全epoch checkpointは保持する。旧best候補予測の退避・置換・整理は記録し、具体手順は§7.5に従う。

保存量はmodel・AdamW state・RNG・履歴・来歴を含むcheckpointの実サイズ、選択予測・index等、指標・診断・ログ、検証出力、同時に必要な一時保存・backupを合計して見積もる。仮のparameter数や圧縮率から実容量を断定しない。実装後の許可された検証で実サイズを測り、進行中も更新する。

CPUはmain/子processのRSSとsystem availableを記録する。RAM余裕は監視時点のsystem available / host total ≥ 0.20を運用目安とし、diskはfree disk ≥ 1.25 × 残り必要量（同時一時保存含む）を確保する。RAM20%・disk25%予備は運用上の目安で、瞬間peakや将来不足を保証しない。初期は全体量、進行中は既保存分と残り量を区別する。GPU空きからCPU RAMの余裕を推定しない。観測方法と不足時の停止を実装計画で定め、無断cache追加や失敗を隠す自動削除で回避しない。

#### 7.4.4 異常・不足時の扱い（S5-6・S5-7）

OOM・非有限値・保存失敗は当該runを停止して原因・未完了範囲を記録する。GPU共有、RAM/disk余裕不足、残り時間枠超過では残り一括実行を保留し、利用可能な正常epoch完了checkpointから再開する。安全に完了できないepochを無理に続行せず、epoch途中resumeは行わない。これは性能によるarm別early stoppingとは区別する。Batch・K・window長・precision・gradient・seed・9条件・20epoch・保存契約を自動変更しない。27 run未完了の間は正式比較完了としない。

M-1を維持する。時間枠に収まらない場合や追加runが予算を圧迫する場合だけ、I-7の条件に従ってM-3を再検討する。事前切替規則、全armで同動画に同じ判断、全9条件の勾配・容量・境界検証、短縮見込みと追加検証費、版と既実行runへの影響を記録する。OOMを契機に実行中に黙って切替せず、M-1の比較へ無記録に混在させない。

### 7.5 実装・検証・正式runの実施順（Step6 S6-6）

E6-1〜E6-8を採用し、詳細は`stage5_s5_19_0_s6_6_execution_plan.md`版7とする。本節は実施計画であり、研究コード変更・新規検証・private読取り・正式学習開始の許可ではない。各段階は実際に許可された範囲で実行する。既に同じ範囲が許可済みなら重ねて許可を求めない。

#### 7.5.1 実装と検証の順序（E6-1・E6-2）

実装は、A：adapter・C0・動画単位入力、B：共通tokenizer/fusion・C1四位置、C：C2・Config・初期化・state、D：動画loss・更新・trainer・推論・評価・記録、の順で行う。OpenPoints・既存pointnext keyを保持し、仕様の依存順に差分を静的確認する。

全体V0→V1 CPU合成→V2 GPU合成→V3限定実データ→正式初期9epoch→予算確認→残り正式runの順とする。各実装差分の静的確認と、全体V0の通過は区別する。前段必須項目のfail/error/inconclusive/needs_review/not_runを通過扱いせず、既存R-3の合格を本番検証へ代用しない。コード・fixture・runtime・初期state・期待IDを固定し、修正時は影響する前段の検証も確認する。

§6.3〜6.6の比較・採否ロジックは、実結果を見る前に固定する。比較入力schema・判定関数・最小CLI・手計算可能な合成fixtureをDで実装し、全体V0で静的監査し、V1と同じ段階で43検証IDとは区別した追加検証として合格を確認する。その合格は正式初期9epochの開始条件に含める。表示の整形は後回しにできる。実結果への適用は全27runの完了後とする。

#### 7.5.2 固定arm順・seed順・27run（E6-3・E6-4）

arm順は`[C0,C1-1,C2-1,C1-2,C2-2,C1-3,C2-3,C1-4,C2-4]`、seed順は`[42,100,200]`とする。成績で順序を変更しない。

1. seed42の同順9条件を各epoch1まで正常完了・保存し、S6-5の時間・容量を計測する。
2. 残りの予算・資源を確認後、同順9条件について各runをepoch2〜20までresumeする。1runを20まで完了してから次armへ進む。
3. seed100の同順9条件を、各run epoch1〜20まで実行する。
4. seed200の同順9条件を、各run epoch1〜20まで実行する。

`9+9×19+9×20+9×20=540 epoch`、論理runは27。初期9epochを別pilotや別runとして二重計上せず、再初期化しない。epoch単位で全27runを毎回入れ替えない。arm実行順はsamplerの派生seedへ含めず、同seed内の動画順と更新groupを共通にする。固定順が時間・熱・環境変動を統計的に相殺するとは主張せず、環境・開始終了時刻を記録する。

#### 7.5.3 保存・復旧・台帳（E6-5）

論理run IDと技術的attempt IDを分離する。台帳にはarchitecture/seed、予定/完了epoch・next_epoch、コード・構造・学習契約hash、保存manifest、動画訪問/更新/skip counter、検証への参照、資源時間、状態・停止理由を持たせる。予定・実行中・保留・技術失敗・正常完了・置換済み旧attemptを区別する。

epochの全更新groupとvalidation完了後、checkpoint・全指標/診断・必要な予測を一時保存し、書込み完了・ファイルhash・epoch・構造/学習契約・相互対応を確認してからepoch完了manifestを最後に公開する。manifestは論理的な完了標識であり、複数ファイルの物理的同時書込みを保証するものではない。途中ファイルは完了へ数えない。全epoch checkpoint/指標を保持し、best/latestは対応manifest・epochファイルへの参照とする。

point予測は各epochのvalidation時に一時出力して、固定5/10/20か新暫定bestなら保持する。best決定後の追加推論を前提にしない。新bestの保存成功・整合確認後に参照を移す。旧best候補が固定epochでも現bestでもなければ、対象runが生成した一時best候補として整理できるが、対象・置換を記録する。既存研究成果物一般を自動削除せず、全epoch checkpoint・固定epoch予測を保持する。同epoch重複保存を避け、一時容量も予算に含める。

中断時は最後の正常epoch完了manifestを検証してresumeし、未完了epochの勾配・分母・途中RNGを引継がない。失敗epochは最初からやり直す。epoch1完了前なら同じ初期artifact/seedで新attemptとして開始する。正常な既存epochファイルを黙って上書きせず、旧attemptと利用可否を記録する。GPUの中断なし全経過とのbitwise一致は要求しない。

#### 7.5.4 共通修正と再実行（E6-6）

原因・影響範囲・コード/Config版・必要な再検証・旧結果の扱い・追加予算を記録する。学習内容へ影響する修正は、影響する全arm/seedを共通修正版・共通初期状態から再実行し、旧attemptを正式比較から分離する。全armへの影響は依存関係で判断し、共通コードという理由だけで無影響にも全影響にも決めない。

出力先・表示冗長さ等、入力/乱数/更新/数値へ影響しない修正は根拠を記録して既存checkpointを利用できる。不明なら保留する。評価だけの修正は、学習やresume/best選択への影響も確認する。学習から完全に独立なら学習の一律やり直しを要求しないが、全対象の指標・best・診断を修正版で揃える。保存予測がないepochの再推論等が必要なら読取り/実行範囲と予算を別途固定する。旧評価と修正評価を混在させず、性能都合のseed交換・有利な再試行・許容差選択はしない。

#### 7.5.5 R-4の対象・境界（E6-7）

validationの固定manifest順を基準に、既存の非空window数Mが最小・中央値に最も近い・最大の3動画を選ぶ。18動画の中央値を用い、同点はmanifest先頭、重複は当該役割で次の未選択候補とし、3つの異なる動画を機械的に選ぶ。GT・予測・成績で選ばない。validationの最小Mは2なのでM=1は合成で確認し、別splitを追加しない。

R-1共有結果は集計のみで動画別選定名簿を含まない。承認済みmetadataが実装環境になければ選定に必要なframe_order等の読取り範囲を実行計画に明記し、過去R-1許可から自動拡張しない。3動画のidentity/pin、コード、使用重みhash、読取りkey、共有集計値と時間/メモリ/出力上限を実行前に固定する。

同一の既存S5-18学習済みcheckpointをC0旧/新経路へ載せ、原則各動画各経路1回ずつ比較する。これはparity専用で、正式C0の初期化元ではない。初期artifactの照合は別のV-KEY-2で行う。point/window/票数/確率/labelをS6-4基準で比較し、閾値近傍label不一致はneeds_reviewを維持する。合格まで反復せず、再実行には技術原因と変更を記録する。共有は合否・差・件数などの集計だけとし、privateの点・予測・H5・重みbinaryを送らず、internal_testを封印する。

#### 7.5.6 成果物・完了区分（E6-8）

仕様完了・実装完了・検証完了・正式比較完了を別に管理する。全27run×20epochのcheckpointと全540validation記録、必須時点・指標・診断・欠測/異常を照合してからStep5の採否を判定する。未完了時の比較は記述に限定する。internal_test解禁やproduction採用とは別判断である。

現行Policy、調査管理書、S6-4/5/6仕様、R-3参照、実装向け引継ぎ、最終報告書`stage5_s5_19_0_report_to_policy_chat.md`を用意する。実装後はコード差分、検証結果/manifest、全run台帳、全epoch指標・checkpointの対応、固定比較・best、失敗・予算の記録を揃える。全文整合確認・補正後再監査と総括report/実装引継ぎ作成まで完了し、Step6を実装前仕様策定として完了とする。文書は未送信・未受入。計画確定を実装・検証・正式学習の開始承認と扱わない。

## 8. 未確定仕様の境界

- S6-2のConfig・prefix・無効module・乱数・初期値照合・厳密読込み・保存／resume契約は§7.2で確定済み。実装コードと実機での成立性は未確認。`num_workers`は§7.4で0に確定済み。adapterの関数名等は後続の実装・実行計画で定める。
- 全9条件の詳細実施順、初期計測から再開する順序は§7.5で確定済み。9条件×固定seed42/100/200×20動画epochは維持する。具体的な実行ID・配置先・対象環境での実装は後続で具体化する。
- 後続除外実験の対象条件、M=1 fallback、将来複数tokenを採用する場合のwindow単位mask。初回のM=0論理契約は§6.1で確定済み。
- Sampler・勾配蓄積・optimizer等の実装検証、初期artifactの実機照合、全9条件の勾配・容量確認。A・overlap各出現の損失寄与・更新境界・Batch・学習条件は確定済みで、別の重複重み付けを初回へ自動追加しない。
- S6-4の検証matrix・許容差・段階別条件・resume範囲・label近傍不一致の扱いは§7.3で確定済み。具体的fixture・error code・実行ID・R-4の選定規則に従う具体的identity／上限と実行許可範囲、本番全9条件の検証結果は後続で確認する。
- S6-5の計画方式・初期計測・予備・保存・停止条件は§7.4で確定済み。実データ時間・checkpoint実サイズ・RAM/disk容量・利用可能時間枠と全体時間上限は実行計画と実測で確認する。S6-6の実装・検証・実施順・保存整理・修正・成果物は§7.5で確定済み。監査指摘の文書補正・再監査、総括report・実装引継ぎ作成まで完了。実装受入・実行許可・本番成立性の確認は後続。約11日は学習だけの合成外挿。
- M-3の採否と規模別切替規則、M-2の再検討、同N window並列は将来の判断事項。初回はI-7のM-1を維持する。R-3は完了済みであり、本番全9条件の実測完了とは区別する。

**Step1〜6は実装前調査・仕様策定として完了**。総括report・実装引継ぎは作成済み・未送信で、受入・実行開始とは別に扱う。S6-1・S6-2・S6-4・S6-5・S6-6の契約は確定済み。S6-3の主要な動画graph/loss更新契約は§7.1のI-5〜I-7と§3.1〜3.4に従い、成立性の検証は後続。方針決定や文書整合確認は実装・新規検証・private読取り・学習開始の承認を意味しない。
