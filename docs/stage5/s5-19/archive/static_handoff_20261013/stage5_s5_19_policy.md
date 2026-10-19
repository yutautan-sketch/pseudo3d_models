# Stage 5 / S5-19 方針文書

**同一動画のoverlap window間における特徴量共有**

| メタ情報 | 内容 |
| --- | --- |
| 対象研究 | 胎児超音波診断動画による3D構築を用いた体重推定 — Stage 5 / S5-19 |
| 文書種別 | 確定方針の正本 |
| 方針決定日 | 2026-10-11〜2026-10-18（JST） |
| 最終更新日 | 2026-10-18（JST） |
| 決定主体 | ユーザー |
| 設計進捗 | Step1〜5完了、Step6進行中。S6-1のPointNeXt-S adapter・動画単位入力・実装interface契約I-1〜I-9を確定。R-1（動画単位規模の集計）は実施済み。小windowの停止規則を確定。R-2・R-3を実施し、R-3の結果に基づき初回のcheckpoint方式（I-7、M-1）を確定。実装・本番の実測の完了ではない |
| 記載範囲 | 初回9 architecture・Config、動画損失和／正規化A・B候補、更新境界、Batch／学習／初期化・27run予算、ROI目的・③評価選択／数値条件、比較解釈とbackbone交換方針、PointNeXt-S adapter・動画入力・実装interface契約 |
| 調査管理文書 | `stage5_s5_19_0_research_management.md` |

本書は現在有効な確定事項だけを記載する。方針更新時は本文全体を現行仕様として再記述し、変更理由・履歴は調査管理書に記録する。未決事項を過去の提案値で補わない。

## 1. 目的と作業境界

同一超音波動画の複数overlap window間で、モデルforward中に特徴を共有し、大腿骨point-wise segmentationのstructured false positive、false negative、同じ元pointに対する予測不一致を改善できるか検証する。誤予測の一貫化は改善とみなさない。

Context不足が失敗原因だとは確定していない。汎化悪化、過学習、video-level shortcutも検証対象とする。性能改善だけから他window共有の因果効果を断定しない。

S5-19-0は実装前調査・仕様策定に限定する。モデル・Dataset・Trainer等の実装変更、テスト・ベンチマーク・モデルforward、GPU preflight、学習・再推論、private H5・checkpoint・研究成果物バイナリ読取り、未承認の新規データ集計、internal_testへのアクセスは行わない。文書更新、理論概算、公開一次資料・公式実装の静的確認は許容する。

例外として、2026-10-16にユーザーがR-1を許可した。R-1は、固定したtrain_core／validationリストの`point_cloud/frame_order`だけを読み、元フレームを再現できない集計値だけを共有する、動画単位規模の集計と、その集計スクリプトの準備である。実行前に、固定pin・封印deny・role identityを照合する。2026-10-16に実施し、結果は調査管理書§9.15に記録した。

2026-10-17に、ユーザーは次の2件を、この順序で承認した。

- **R-2（実行環境の記録）**：データを読まずに、実際の起動環境（`train_stage5.sh`と同じ環境変数）でのimport経路と版を記録する。対象は、Python・torch・CUDA・cuDNNの版、`openpoints`と`pointnet2_batch_cuda`の読込み元、拡張binaryとrepository buildの一致、`torch.utils.checkpoint`のsignature、監査時のcommitとの一致である。GPUについては、CUDA contextの初期化とdevice属性の読取りだけを許可し、tensorの確保・kernelの実行・model構築・forwardは行わない。共有するのは、パスを伏せたJSONだけとする。2026-10-17に実施し、結果は調査管理書§9.17に記録した。
- **R-3（動画単位のGPU計測）**：R-2の結果が受け入れられた後に行う。合成点群を使い、R-1の規模（Σ_w N_wの最大約247万点・M_v=15、p90、中央値）で、C0・位置1・位置2を、checkpointなし／区間A／区間A＋B（§7.1のI-7）で比べる。測る項目は、peak memory、OOMの有無、1動画あたりの時間、再計算による時間の増え方と、小規模での勾配一致である。計測用の実装は、学習経路から分けた計測専用のharnessに限る。実施の前に、計測計画とharnessを文書化し、確認を受ける。実データでの確認は、実機の中で動画を選ぶ手順を別に定める場合だけとする。共有するのは数値だけとする。
  - 2026-10-17に、R-3計画書（`stage5_s5_19_0_r3_gpu_measurement_plan.md`版2）の判断事項K-1〜K-5を、総括管理側の推奨どおり採用した。K-1：安全余裕は総メモリの10%（運用上の事前余裕で、安全の保証ではない）。判定は、予備を含む観測最大のpeak reservedと、device側の使用分を引いた余裕で行う。K-2：C2・位置1・位置2を初回スクリーニングの代表とし（位置1にも区間A＋Bを含める）、全9条件の成立には使わない。K-3：意図的に誤らせる対照を、再現条件・期待される例外・inconclusiveの扱いを明示して含め、比較器の感度は既知の摂動で別に確かめる。K-4：harnessは`Stage5/checks/dummy/`の手動実行の計測とし、一括のtestに登録しない。K-5：許容差とK0の範囲を初回の判定基準として事前に固定し、揺らぎの超過はinconclusive、K0はsanity checkとする。基準の変更は、計画の別版として理由を付けて再判断する。
  - 2026-10-17に、R-3の1回目（勾配の揺らぎ約5e-5が全体の基準1e-5を超えて判定不能）を受け、K-5のうち勾配比較の全体の基準を、計画書版6のL-1（checkpointなし3回の揺らぎ`noise_total`から求める閾値`T = min(2e-4, max(1e-5, 2×noise_total))`、`noise_total > 1e-4`なら判定不能）へ変更することをユーザーが採用した。他の許容差・K0の範囲は変えない。1回目の結果を新しい基準で合格と読み替えず、新しい実行で判定する。

これらの許可は、R-4、その他のprivate読取り、学習経路への研究実装、学習を解除するものではない。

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

同じepoch・動画露出・更新group・LRを全9条件で揃え、runtime差を理由にarchitectureごとに学習量を変えない。予算不足やOOMでは、実験開始前に共通契約を再判断する。Batch／K／window長／precisionを黙って変更したり、stop-gradientへ自動切替したりしない。動画間でグラフが独立な場合の分割backward・分母取得・graph解放は§7.1のI-6に従う。B=1動画のfull-gradient成立性・VRAMは未測定である。

同じbackbone moduleを各windowで再利用し、window数分のmodel／optimizer stateを生成しない。各windowを取得／融合地点まで処理してsource token・target特徴・後段再開stateをgraph付きで保持し、同一動画の全tokenが揃ってからcontextを計算する。その後各windowへ融合して残るDecoder／Headを再開する。位置4ではSA3からtokenを取得し、SA4→FP1へ進めtargetを保持する。全windowを点方向へ連結して単一cloudとして処理しない。

逐次処理でもbackward用保存activationは動画内で累積する。勾配を維持するcheckpoint／recomputeをmemory対策として検討し、同点数windowのpaddingなし内部Batchを将来の最適化候補とする。初回のcheckpoint方式は§7.1のI-7（M-1）で確定した。同N window並列の採否・並列数、checkpointのConfigキーの具体名はStep6の後続判断とし、初回へ自動追加しない。Padding-aware backbone改修、固定Nへの点削減／複製は初回基準に含めない。実測成立性・数値parityは未確認である。

既存文書のtrain_core144動画を前提とする理論量は、1 epoch72予定更新、1 run20 epochで最大1,440更新・2,880動画訪問。27 runで540 architecture-epoch・77,760動画訪問・最大38,880予定更新となる。分母0groupによるskipを実更新数から区別する。新規データ集計・実測値ではなく、旧S5-18とのupdate parityも意味しない。GPU時間・VRAM・検証／評価／再実行費・保存容量はStep 6で計画する。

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

同じglobal seedの設定だけで対応tensorの一致を保証せず、module構築順による乱数消費差を防ぐ。Module別乱数・共通stateコピー・初期state記録／hash比較・厳密読込みの具体実装はStep6で定める。使用runtime版を固定し、初期化仕様を照合する。全層へ一律zero／Xavierを適用しない。通常の非ゼロweight初期化は全biasを非ゼロにする意味ではない。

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

実装時はtoken／全射影幅とhead数をConfig等で設定可能にし、全幅がhead数で割り切れること、head幅が全幅／head数であることを検証する。初回の確定値は32／4／8であり、Configでの変更可能性は初回条件の自由な変更や追加探索の承認を意味しない。幅変更時はtokenizer・fusionとの接続整合を確保し、使用設定を記録する。具体的なConfigキー・実装はStep 6で定める。

初回はMHAを1回適用し、Q/K/V/Oの全射影をbiasあり、Attention重みdropout=0・追加出力dropoutなしとする。**Token側の残差・追加LayerNorm・Token-wise FFNを有効にする。** 将来の実装ではこれら3要素をConfig等で個別にオン／オフ可能とし、初回はすべてオンとする。共通tokenizerのLNと点特徴側の残差fusionは維持する。

初回はpost-normとし、MHAとFFNそれぞれにtoken残差を接続し、各加算後にaffine LayerNorm(32)を置く。追加LNは2個。FFNはbiasあり2層Linear(32→128)→GELU→Linear(128→32)、FFN dropout=0とする。

`U=LN1(T+MHA(T,T,T))`

`C=LN2(U+FFN(U))`

共通tokenizerのLNはこの2個と別であり、point fusionの残差もtoken残差と別である。論文の全実験仕様を再現する決定ではない。Configの論理切替は§5.6、具体的Configキー・実装はStep 6で定める。今回の実装要件採用はS5-19-0内のコード変更・テスト開始を意味しない。

### 5.2 C1に完全対応する採用済みC2の4条件

| 条件 | Token用特徴取得元 | Context融合先 | 特徴幅／代表点数の目安 | 融合後 |
| --- | --- | --- | --- | --- |
| **C2-1** | Decoder最終出力 | 同じDecoder最終出力 | 32 ch／N_w | SegHead |
| **C2-2** | Encoder bottleneck（SA4後） | 同じbottleneck | 512 ch／約N_w/256 | FP1〜FP4 → SegHead |
| **C2-3** | Decoder第1 FP（FP1）後 | 同じFP1後 | 256 ch／約N_w/64 | FP2〜FP4 → SegHead |
| **C2-4** | Encoder SA3後 | Decoder第1 FP（FP1）後 | source・targetとも256 ch／約N_w/64 | FP2〜FP4 → SegHead |

**C2-1〜4すべてを、対応するC1-1〜4と比較する実験対象として採用する。** 各条件は独立したarchitectureであり、多段同時融合ではない。C2-4はSA3取得→FP1後融合で、SA3そのものへcontextを注入しない。Shapeは§4と同じ目安であり、他backboneへ直接一般化しない。

初回は同じC2-F・全幅32・4 headsと確定済みの全オンpost-normブロックを4位置で比較し、位置ごとに設定を変えて比較要因を増やさない。C0＋C1四条件＋C2四条件の**9 architecture条件**を比較枠とする。Seed反復、追加のAttention方式比較、Config ablation、自己window除外実験、別backboneへの展開はこの数に含めない。

C1-k対C2-kではsource/target、自己包含、M=1規則を揃え、tokenizer・fusion・学習評価条件の共通部分と差を明示する。C2-3対4は同じ融合先でsourceの違いを比べるが、生成時点・勾配経路は異なる。C2-1／2／3の差は取得段・融合段・幅・後続FPも変わる統合architecture比較である。学習条件・固定seed42/100/200・20 epoch予算は§3.5に従い、実施順は未確定である。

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

計算量はbias・活性化等やbackboneのforward/backwardを含む全runtimeではない。Full-gradientのbackbone／skip保存、dtype、最大window数、実装によってVRAMは変わる。LayerNorm epsilon・乱数初期化の数値・共通初期tensorの論理契約は§3.6に従い、初期値生成の具体実装・fusionの等価な演算分割・実機parityはStep6で定める。本項の採用はテストや学習開始の許可を意味しない。

### 5.6 Config切替と運用契約

初回はtoken残差r・追加LN n・FFN fの3フラグを全オンとする。rをMHA側／FFN側の両残差、nをLN1／LN2へ共通適用し、fをFFN側サブレイヤの有無に適用する。残差オフは入力加算だけを外し、LNオフは当該LNをidentityとする。MHA・共通tokenizer LN・point残差fusionはこの3フラグで変更しない。

`U=N1_n(MHA(T,T,T)+rT)`

`f=1: C=N2_n(FFN(U)+rU)`、`f=0: C=U`

N1_n／N2_nはnオンなら各LN、オフならidentity。FFNオフでは第2サブレイヤ全体をskipし、第2残差・LN2は非適用となるが、要求r/nのConfig値を自動変更しない。FFNをidentityへ置換してUを二重加算しない。3要素全オフでもC=MHA(T,T,T)でありC0／C1ではない。

Run開始時に構造を固定し、途中の構造切替は別契約とする。Resumeは同じConfigを原則とし、異なる構造へ転移する場合は重みの不一致・新規初期化を明示する。要求Configと有効構造、幅・head・FFN幅・ブロック順序・初期化条件を記録する。誤設定を黙って修正しない。どの設定でも動画分離・実在mask・M=0／1・fusion zero-init契約を維持する。

無効moduleの生成／保存、optimizer・checkpoint・Configキーなどの実装詳細はStep 6で具体化し、有効parameterと保存parameterを区別する。切替可能性は初回9条件へ全組合せ実験を追加する承認ではない。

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

教師ラベルの無効性と実点の不存在を区別する。実装方法・mask形式・検証計画はStep 6で具体化する。動画数によるBatch定義だけではwindow数や点数が動画間で等しくならない。Loss重み付けは§3.2、端数Batch・gradient accumulation・optimizer更新との対応は§3.4に従う。

### 6.2 評価範囲・指標・算出対象

Stage5は大腿骨断面を覆うROI候補の提示を目的とし、Stage6以降のROI内輪郭抽出・立体構築へつなぐ構想である。初回S5-19では既存N×2出力の点評価と既存S5-17の領域診断を併用し、新しいBBox・膨張・包絡等のROI生成を追加しない。Dense ROI maskの品質や後段輪郭抽出の成功を検証したとは扱わない。既存Head・CE・確率mean集約を維持する。

| 項目 | 確定した評価契約 |
| --- | --- |
| AP | 非補間Average Precision（同値scoreをまとめ、ΣΔrecall×precision）。Pooled APをscore識別の比較軸とし、動画別AP・動画macro／中央値・paired差を併記する。台形PR積分と混同しない |
| Dice／P/R | Positive hard Dice・Precision／Recallを必須併記。Dice=2TP/(2TP+FP+FN)で、同対象のpositive F1と同値。独立した改善票として二重計数しない。Soft Dice lossへ変更しない |
| 評価support | 元pointへの確率mean集約後、教師有効元pointを1回だけ数える。Class weightなし、ignoreをbackgroundへ置換しない。Point Diceはpixel面積／3D体積Diceと区別する |
| 二値予測 | 既存argmax、同値background、p_femur>0.5。Threshold探索を追加しない |
| FPR動作点 | Recall@FPR1/5/10%。同値scoreはまとめ、score≥tによる達成可能点でFPR≤目標の最大recallを使い、線形補間なし。全陰性の動作点を含める。実FPRとthresholdを記録し、配備用thresholdと混同しない |
| 集計 | Pooledと動画別値を保存し、定義済み動画のmacro・中央値・定義／未定義件数を表示。Macro Diceをmacro P/Rから再計算しない。動画間／seed間／時点間の平均を区別する |
| 領域診断 | TP0、陽性frame欠落、既存S5-17 P0由来のframe存在・instance検出・FP空間分類・2D断面幾何を提示。既存component／matching・定数・評価対象と件数を保持し、P1〜3をarmごとに選び直さない |
| Window／過学習診断 | M=1／M≥2を分ける。元pointのwindow不一致とtrain–validation曲線を記録。Sanity3はin-sampleでありtrain_core全体の代表としない |

APはGT陽性なしなら未定義、陽性があれば陰性なしでも定義する。FPR動作点は陽性／陰性の両方を必要とする。Precisionは予測陽性0、RecallはGT陽性0なら未定義。DiceはGTまたは予測に陽性があれば式どおり、重なり0は0、両方空なら未定義とする。Negative-only動画はFP診断へ残す。全ignore・入力欠測・評価失敗を正当な空集合と区別し、未定義はnull＋件数、失敗は別状態で記録する。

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
| 遠隔FP数 | 同じ固定評価対象で3seed平均がC0の1.05倍以下。C0=0なら候補も0 |
| 既存P0の2D幾何 | 動画別絶対相対誤差の中央値の増加が3seed平均で≤0.05 |

Point Precisionは必須報告とし単独の拒否条件にしない。Dice・frame Precision・遠隔FPを併用し、ROI余白と有害な過剰領域を区別して解釈する。C0で定義できた必須幾何指標が候補で未定義なら非悪化を通過させない。両者とも未定義なら0置換せず判定不能とする。GT側評価対象を固定し、比較集合・定義件数の変化を隠さない。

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

③の評価・選択／数値と④の判定手順は確定している。Step5は実装前の比較仕様・採否契約の策定として完了し、実装interface・parity・資源検証計画はStep6で具体化する。評価の意味・分母・数値条件を実装判断で黙って変更しない。仕様完了は27runの実行許可・性能評価の完了を意味しない。

## 7. Backbone交換方針

動画単位管理、tokenizer、context、fusion、元pointへの出力対応はbackboneからできる限り分離し、固有の特徴取得・後段処理再開はfeature adapterで扱う。PointNeXt-Sのadapter・動画入力・実装interfaceの契約は§7.1とする。API名・Configキー等の具体名は実装段階で定める。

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
| I-2 module所有・key | 新規tokenizer・context・fusionは`pointnext`と同じ親moduleに別prefixで登録する。Backboneを別階層へ包み直さない。Adapterは`nn.Module`にせず、backboneを二重登録しない。既存`pointnext.*` keyは§3.6に従い厳密照合し、新規prefixのkeyだけを明示的な初期化対象とする。具体名は実装段階で定める |
| I-3 段の実在mask | Adapterがtensor shapeから`[1,N_s]`のboolとして作る。初回はb_w=1・paddingなしなので全てTrueとなる。`valid_mask`・labels・`point_indices`を実在maskへ流用しない。Tokenizerのpoolingとfusionはこのmaskだけを使う |
| I-4 内部段0点 | Adapterは入力`N_w`から各段の点数（`N_w//4`、`//16`、`//64`、`//256`）を求め、**最初のsampling・custom opを呼ぶ前に**`N_s≥1`を検査する。違反（`N_w<256`）は処理異常として明示的に停止する（§6.1）。空windowの除外とは区別する。さらに、**`N_w<768`（SA4が3点未満で、FP1の補間近傍が3点に満たない）も、custom opの前に明示的に停止する**（fail-fast）。停止の理由は、内部0点（`N_w<256`）と少近傍（`256≤N_w<768`）を区別して記録し、黙って処理しない。R-1では、train_core・validationに該当するwindowは0件（最小52,266点）で、この規則は比較条件に影響しない。internal_testや将来の推論データで該当した場合は、その時点で別途判断する |
| I-5 動画単位の入力 | 既存Dataset・sample index（非空windowのみ）は変更しない。訪問の母集合は非空windowの`samples`ではなく、**全動画index**（Datasetの`h5_paths`）とする。既存Datasetを包む新設の動画単位wrapper（またはsampler）が、`h5_index`ごとの全非空windowを`window_id`順に1 Batch（B_v=1）とする。非空windowのない動画（M=0）も、動画identityを持つ空のwindow listとして訪問枠に残す（§3.4、§6.1）。既存Datasetは全sampleが空の場合に構築時に停止するため、全動画空はその停止を診断として記録する。動画順だけをepochごとにreplacementなしでshuffleし、乱数はmodule構築と分離した専用generatorから得る。Collateは各windowを単独で既存collateに通すwindow listとし、windowごとのpaddingを0にする。元`window_id`・非空ordinal・実N・`point_indices`・`frame_order`を保持する。M_vは非空window数とする。動画単位のI/O最適化は初回基準に含めない |
| I-6 分母取得・backward | 各動画で`S_v=Σ_w loss_sum_w`と`Z_v=Σ_w Z_w`を作り、`Z_v>0`なら`S_v`からbackwardして当該動画のgraphを解放する。更新groupの終了時に`Z_G=ΣZ_v`で全勾配を1回だけ除し、その後clip・optimizer.stepを行う。CEだけの初回ではCPUでの分母先読みを必須としない。動画内のwindowでbackwardを分割しない。`Z_G=0`等は§3.4に従う |
| I-7 checkpoint／recompute（2026-10-18、M-1） | **初回は、全9条件・全学習動画で、windowごとに勾配を保つcheckpointを使う**（full-gradientを維持し、stop-gradientや切り離したcacheへは変えない。動画単位のloss・正規化・K=2の更新境界も変えない）。**C0**：各windowの入力からlogitsまでの全経路を1区間として再計算する（fusion地点がないので、C1・C2の区間Aとは別の定義）。**C1・C2の位置1〜4**：各windowの入力から、その位置のtoken sourceとfusion targetを取得する地点までの**区間A**を再計算する。区間B（fusionの後から残りのDecoderとHeadまで）は初回の基準に含めない。動画の規模による切替は行わない。「共通」とは、事前に定めた方式を全armへ一貫して適用するという意味であり、境界や再計算量がarmによらず同じという意味ではない。いずれの方式でも、decoderの特徴リストはコピーし、同じshapeのslot上書きによる無言の再計算誤りを防ぐ。`use_reentrant=False`を明示する。根拠はR-3の2回目（合成点群）：最大規模では、checkpointなしだとP1がOOM、C0・P2も安全余裕を満たさず、checkpointありでは全条件で十分な余裕があり、勾配も揺らぎの閾値以内で一致した。R-3で直接測ったのはC0とC2の位置1・2であり、C1と位置3・4での成立は実測していない。最終実装では、全9条件について、勾配・再計算の正しさと最大規模での容量を確かめる。区間A＋B（M-2）は初回の基準とせず、Aだけでは余裕が足りない場合に、追加の検証を伴う候補として再検討できる。**規模に応じた使い分け（M-3）**は、学習回数が増えてS6-5で見積もる総GPU時間が許容予算を圧迫する場合に検討する将来の案で、現時点では採用せず、切替の閾値も決めていない。検討する場合は、事前に固定した切替規則（Σ N_wだけでなくwindow数・最大window点数・構造による容量差も確認）、同じ動画には全armで同じ判断、全9条件での安全余裕・勾配一致・境界付近の確認、R-1の分布と実測時間による短縮効果と分岐・検証の費用、適用する実験群とコード・設定の版の記録を条件とし、M-1の比較へ無記録に混在させない。実行中のOOMを理由に黙って方式を切り替えない |
| I-8 fusionの実装形式 | Fusionの点ごとの線形層は、OpenPointsの`[B,C,N]`配置に合わせてConv1d(kernel 1)で実装する。数式は§5.4と同値とする。Token vectorに作用するtokenizer・MHA・FFNは通常のLinearとする。初期分布は§3.6の`U(±1/√fan_in)`（fan_in=入力ch）を維持する。`[out,in,1]`と`[out,in]`の間で共通初期tensorを照合する方法はS6-2で定める |
| I-9 構成時の検査 | Backbone／head dropout=0、norm=GroupNorm・group数8、decoder各段が単一FPであること、parameter float32・AMPなしを構成時に検査し、違反は停止する。黙って修正しない |

Fusionの残差加算はout-of-placeとする。Target特徴は逆伝播用に保存されたReLUのin-place出力であり、in-place加算はできない。Custom opはCUDA専用であるため、PointNeXt本体を含むparityはGPUでの合成検証で確認する。検証計画・合格基準の詳細はStep6の後続で定める。

## 8. 未確定仕様の境界

- Configキー、無効module生成／保存・optimizer／checkpointの具体的実装契約。初回ブロックとConfigの論理切替は§5.1／§5.6で確定済み。
- 共通module初期値の生成／コピー・module別乱数派生・初期state保存／hash比較・厳密読込みの具体実装。初期化元・新規層の数値・共通初期tensorの論理契約は§3.6で確定済み。
- 全9条件の実施順。9条件×固定seed42/100/200×20動画epochは§3.5で確定済み。
- 後続除外実験の対象条件、M=1 fallback、将来複数tokenを採用する場合のwindow単位mask。初回のM=0論理契約は§6.1で確定済み。
- Sampler乱数／勾配蓄積／optimizer等の実装と検証、初期artifactの将来実機照合、VRAM対策。初回Batch／学習条件／全体trainable／予算は§3.5、初期化は§3.6、Aとoverlap各出現の損失寄与・更新境界10項目は§3.1〜3.4で確定済み。別の重複重み付けは初回へ自動追加しない。
- 評価の具体実装interface・parity／資源検証計画。評価・集計・数値条件・④採否手順は§6.2〜6.6で確定済み。
- Checkpointの初回方式はI-7（M-1）で確定済み。未確定：M-3（規模に応じた使い分け）の採否と切替規則、checkpointのConfigキーの具体名、同N window並列、Fusion Conv1dとLinear間の共通初期tensorの照合方法、API・Configキーの具体名、R-3の計測計画とharnessの詳細。Adapter・動画入力・分母取得・小windowの停止・構成時検査の契約は§7.1で確定済み。

初回architecture・学習・初期化・③評価選択／数値・④採否手順・S6-1実装interface契約は確定済み、Step1〜5は完了。実装・検証・資源計画はStep6で明示的に決め、後続独立実験の仕様を別途固定する。方針決定や設計整合確認はS5-19-0の実行禁止解除や学習開始の承認を意味しない。
