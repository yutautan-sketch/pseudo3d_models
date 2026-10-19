# Stage 5 / S5-19-0 総括管理への報告

| 項目 | 内容 |
| --- | --- |
| 作成日・最終更新日 | 2026-10-18 JST |
| 版 | 1 |
| 状態 | **Step1〜6の実装前調査・仕様策定を完了。総括提出用文書を作成済み、未送信・未受入** |
| 対象 | 同一動画のwindow間contextによるpseudo-3D点群の大腿骨point-wise segmentation改善の検証計画 |
| 現行正本 | [Policy](stage5_s5_19_policy.md)、[調査管理書v1.74](stage5_s5_19_0_research_management.md) |
| 詳細仕様 | [S6-4検証一覧版5](stage5_s5_19_0_s6_4_verification_matrix.md)、[S6-5資源計画版3](stage5_s5_19_0_s6_5_resource_plan.md)、[S6-6実施計画版4](stage5_s5_19_0_s6_6_execution_plan.md) |
| 実装向け文書 | [実装引継ぎ](stage5_s5_19_implementation_handoff.md) |

## 1. 結論

S5-19で比較する9 architecture、学習・評価・採否、実装境界、検証・資源・実施順を、ユーザー採用の仕様として定めた。限定した既存検証R-1〜R-3を踏まえ、初回はfull-gradientを保つcheckpoint方式M-1を使う。

**context機構の性能改善を確認した報告ではない。** 本番のC0/C1/C2、動画単位trainer・推論・評価接続は未実装で、全9条件の本番検証、R-4、27runは未実施。context不足が失敗の原因とも、C2がC1より優れるとも結論しない。成果は、次の実装・検証・実行範囲を判断できる仕様と根拠を揃えたことである。

Stage5の目的は大腿骨断面を覆うROI候補を提供しStage6以降へつなぐことだが、今回は既存の点ごとの2クラスlogits出力[N,2]を維持する。BBox・dense ROI生成やhead再設計、臨床FLの評価、S5-20のtask変更を追加しない。

## 2. 進捗と根拠

| Step | 完了したこと | 実行・確認していないこと |
| --- | --- | --- |
| 1 実装監査 | 既存入力/encoder/decoder/head/集約、mask、転移key、4位置の取得・再開を静的監査 | 本番adapterの数値parity・成立性 |
| 2 失敗像と仮説 | 既存FP/FN・不一致・過学習所見とcontext仮説、反証条件を整理 | context不足の因果証明・新規private集計 |
| 3 文献 | global-to-local、集合attention、pooling/fusionの役割と適用限界を整理 | 公開論文の効果を本データで再現した確認 |
| 4 architecture | C0とC1/C2各4条件、共通tokenizer/fusion、C2-F、境界・Config切替を採用 | 各構造の学習結果 |
| 5 比較契約 | 動画loss・正規化A・更新境界、27run、初期化、評価・採否数値を採用 | validation性能・最終採用候補 |
| 6 実装・検証計画 | interface/Config/state、M-1、43検証、資源/順序/保存/修正/引継ぎを確定。R-1〜R-3の既存結果を受領 | 本番実装、V1〜V3/R-4、正式学習・全9条件資源確認 |

対象版はStage5 `6cb39dc3ae2dd09818052003ada578c9dae10db5`、PointNeXt `b7ec10fd8b9acdb1c3b18e557f0d3465eb919164`、OpenPoints `c237b59d1f6ca65d66bb53abed19434a2aa09eee`。返却監査ではOpenPoints pointer `db31e0d…`とcheckoutのtree同一を確認している。今回の再監査では選定wrapper/model_factoryのsnapshot hashをR-3 preflightと照合した。新しい実装環境で同じであることまで保証しない。

資料は元依頼、上位のD-036〜D-043、S5-17/18の確定文書、既存ソースZIP、10/18返却報告・R-1〜R-3記録、本チャットの採用履歴。ソース選定と静的照合の詳細は管理書§9.38〜9.40を参照する。旧archiveの本文v1.8、返却時点v1.64は履歴であり、現行正本を上書きしない。

## 3. 比較する構造

C0は動画単位の新規contextなし対照。S5-18のCE runを代用せず、動画管理・optimizer更新単位による影響をcontext効果から分ける。各windowは共通重みのPointNeXt-Sを独立に通り、予測後のmean probability aggregationを保持する。

| 位置k | source → fusion target | Ds/Dt | C1追加parameter | C2追加parameter |
| --- | --- | --- | ---: | ---: |
| 1 | Decoder最終 → Decoder最終 | 32/32 | 5,280 | 17,984 |
| 2 | SA4 → SA4 | 512/512 | 67,200 | 79,904 |
| 3 | FP1後 → FP1後 | 256/256 | 34,176 | 46,880 |
| 4 | SA3 → FP1後 | 256/256 | 34,176 | 46,880 |

parameterは理論値で、本番実装の計数結果ではない。各条件は単一fusion点を持つ別モデル。位置4はSA3へ融合しない。3対4は同じtargetでtoken sourceを比べるが、勾配経路も変わる。1/2/3の比較は取得・融合深度・native幅・後続FPを同時に含む構成比較で、位置だけの因果効果とは言わない。

共通tokenizerは実在点特徴のmeanとmaxを結合し、Linear(2Ds→32)+LNで1 token/window。C1は自己を含む全非空windowの均等mean、C2は自己を含むQ/K/V/O付きMHA、幅32・4head/幅8、post-normの残差/LNとFFN32→128→32、dropout0。初回r/n/fは全オン。tokenizer/fusionを対応C1/C2で揃え、自己除外は後続の独立要因とする。

fusionは[F;c]→Conv1d(k1,Dt+32→32)→GELU→Conv1d(k1,32→Dt)をout-of-place残差加算する。最終層weight/biasは0、上流は規定の初期化。初回のcontext loss勾配0とfull-gradient graphを区別し、最終層更新後も検証する。C0へ追加moduleを設けない。

M=1も通常演算とfusionを維持し、window間共有の効果とは解釈しない。M=0はtoken softmaxをせず空動画として訪問枠を保持。実在maskはshape由来でGT valid_maskを使用せず、異なる動画のtokenを混ぜない。overlap元pointの各出現をloss/contextで暗黙dedupしない。

## 4. 文献との対応と研究上の限界

以下は管理書§6で既に行った一次資料調査の要約で、今回新たに論文を読み直した結果ではない。

| 参考 | 参考にした点 | 本研究向けの設計との区別 |
| --- | --- | --- |
| [PointNet](https://openaccess.thecvf.com/content_cvpr_2017/html/Qi_PointNet_Deep_Learning_CVPR_2017_paper.html)、[PPFNet](https://openaccess.thecvf.com/content_cvpr_2018/html/Deng_PPFNet_Global_Context_CVPR_2018_paper.html) | poolingしたglobal特徴をlocal特徴へ戻す | 同一形状/fragmentと、本件のoverlap windowは別。mean+max token・4位置・zero-init fusionは本研究の仕様。PPFNet公式コードは未確認 |
| [Deep Sets](https://arxiv.org/abs/1703.06114) | 集合要素の対称集約 | C1のmean採用は本研究の判断。希少骨点が保持される保証はない |
| [Set Transformer](https://arxiv.org/abs/1810.00825) | token間の学習可能な相互作用 | 本件C2を原著SABの完全再現とはしない。mask、block、fusion、位置は本研究で定義 |
| [PointNeXt](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9318763d049edf9a1f2779b2a59911d3-Abstract-Conference.html) | 既存backboneの階層特徴・decoder | 公開ベンチマーク改善や既定batchを、可変N・動画full-gradientの成立根拠に転用しない |

PointNet++、Attention MIL、FiLM、PTv3・Point-CSA・Mamba4D等の調査と確認粒度は管理書§6。attention pooling、FiLM、複数token、位置情報、別backboneを初回へ自動追加しない。

meanは少数の骨特徴を薄め、maxはartifactを拾う可能性がある。C2はtoken化で失った情報を復元する保証がなく、残差/LN/FFN・射影・追加容量の影響も含む。誤予測が揃うだけでは改善ではない。動画由来shortcut・過学習、動画を独立患者と扱えない点、pseudo-3D sweepと物理骨軸の違い、2D幾何と臨床FLの違いを留保する。

## 5. 学習・初期化と比較条件

| 項目 | 確定内容 |
| --- | --- |
| backbone | PointNeXt-S/GN8、width32/expansion4/radius0.1/nsample32/SA layers2/residualあり。完全設定はPolicy §2.1。既定nsample16へ戻さない |
| データ | teacher v7、train_core144/validation18、sanity3はtrain_core内、固定split、internal_test封印 |
| 入力/window | intensity/confidence、動画単位XYZ正規化、frame_order16/stride8/tail、元point対応はpoint_indices |
| loss | weighted CE、class weight[0.06023312732577324,1.9397668838500977]、smoothing0、ignore−1 |
| 正規化 | S_vは同動画の全window損失和、Z_vはクラス重み和。初回AはΣS/ΣZ。B（動画内正規化後の動画等平均）は後続独立候補で初回に使わない |
| 更新 | Batch=1動画、K=2訪問Batch。各動画のS_vをbackwardしてgraph解放、group末でZ_G除算→global norm10 clip1回→step。Z=0/端数等はPolicy §3.4 |
| optimizer | AdamW lr1e-3/wd1e-4/betas(.9,.999)/eps1e-8/amsgrad=False、全有効parameter1group、全体trainable |
| 初回精度等 | FP32、AMP/augmentation/scheduler/warmupなし、dropout0、num_workers0 |
| 初期artifact | stage5_pointnext_s_s3dis_partial_init_groupnorm.pt、SHA-256 `55ec6e6bcb39d58f398719b33826e80715a94bc6e7670d5b88623cd7c668438b`。新規開始はweights only。内容は未読・後続V3で厳密照合 |
| seed/期間 | 42/100/200、全9条件、各20動画epoch＝27run/540epoch |

既存pointnext値は全seedで保持、新規部分は専用CPU generatorの固定`s519-init-v1`で初期化する。同seed対応tokenizer/fusion、同shapeの位置3/4、C2 block全4位置を一致させる。固定0/1値は全seed共通。乱数の導出・生成順序はPolicy §7.2.3を正本とする。

構造hashには解決済みbackbone/decoder/head全構成を含める。radius/nsampleだけの同shape差でも拒否。新規moduleはs519_context配下、無効moduleは作らない。初期artifactはkey集合/shape/dtype/hashを照合してpointnext部分へstrict load、S5-19 checkpointのresume/推論はmodel全体をstrict loadする。

## 6. 評価・採否

元pointへのfloat64確率mean→float32・2列argmax（2列同値background）を維持する。単列p>0.5へ置換せず、GT有効元pointを1回だけ、重みなしで評価する。非補間AP、Recall@FPR1/5/10、hard Dice/P/R、TP0、frame存在、FP空間分類、P0の2D幾何、window不一致を記録する。未定義と失敗を分離し、nullを0で補わない。

主比較は全seedの固定epoch5/10/20。Qは9点のAP平均で順位用、補助bestは各run1〜20のAP最大・同値最早で、主判定を上書きしない。全27runが揃う前に最終勝者を決めず、best seed選択・ensembleを追加しない。

改善/非悪化/退化/選択の数値と例外は、転記誤りを避けるため本書付録に**現行Policy §6.3〜6.6の本文をそのまま収録**する。正本はPolicy。C1/C2は採用候補になった後に比較し、同程度ならC1を優先する。どれも条件を満たさなければC0、未完走・未定義は判定不能、退化確認は保留と区別する。

## 7. 既存の限定検証と実装後の検証

| 作業 | 既存記録で確認された結果 | 適用範囲 |
| --- | --- | --- |
| R-1 | train_core144/630、validation18/87、最大M15、train最大ΣN2,465,875、最小Nw52,266、小window768未満0 | frame_order限定集計。元点や画像の新読取りではない |
| R-2 | torch2.7.1+cu128/CUDA12.8/cuDNN90701、RTX5090約31.35GiB、import経路とbuild byte一致等を記録 | 現在のソースからのbuild来歴までは保証しない |
| R-3初回 | needs_review。backwardの揺らぎが旧基準を超え、主計測は未実行 | 初回を後から合格へ読み替えない |
| R-3再実行 | 41ID/30invocation、ok。5checkpoint勾配比較はL-1以内、loss/logits差0。LのP1なしはOOM、C0/P2なしは安全余裕未達。M-1側は余裕約22〜27GiB、比較可能な完走条件で時間約1.94〜1.98倍 | 合成harness、C0/C2位置1/2だけ。全9本番の成立・実データ時間を保証しない |

CPU自己検査は33件と55件passの転記記録がある。直接保存ログと区別し、S6-4で追加するNone/0等を実施済みとはしない。詳細・hashは[返却監査](references/implementation_return/stage5_s5_19_0_shared_backbone_static_audit_report.md)§36〜40、[R-3実例README](references/r3/README.md)、同梱R-1/R-2 JSONを参照。

本番実装後はV0静的→V1 CPU合成→V2 GPU合成→V3限定実データ。43項目で全9条件の小規模勾配/最大L-K2容量、位置4のsource取り違えとlist所有負例、zero-init前後、動画分離、Config/初期値/保存/resume、R-4を確認する。勾配Tは本番条件ごとに揺らぎを測る。閾値近傍label不一致はneeds_review、自動例外合格なし。

## 8. 資源・実施順・復旧

全windowを1枚のcloudへ連結せず、単一共有backboneへ1windowずつ投入する。M-1は全学習動画・全9条件に適用し、C0全経路、C1/C2区間A（source/target取得まで）をnon-reentrant checkpoint。区間Bなし、規模別切替なし。

GPU1枚/1run、GPU余裕10%、RAM available20%を運用目安、diskは残り必要量の25%予備。合成から学習だけ約264h/11GPU日という外挿は総予算ではない。validation・保存・I/O・検証・起動を分け、残時間見積りへ25%予備を置く。実時間/実サイズ/利用枠は未確認で、実行前と初期計測後に予算を固定する。

arm順はC0,C1-1,C2-1,C1-2,C2-2,C1-3,C2-3,C1-4,C2-4。seed42で各epoch1まで→予算確認→同順各2〜20resume→seed100/200で同順各1〜20。初期9epochを再初期化せず27run/540epochを維持する。予定表は[実行セグメント一覧](stage5_s5_19_execution_schedule.csv)。予定であり実行済み記録ではない。

全540epoch checkpointと指標/診断を保持、best/latestは参照、point予測は固定3epoch+best。epoch保存・整合確認後の完了manifestを公開し、失敗時は最後の正常epochから再開。学習影響の修正は影響全runを共通修正版・初期から再実行し、表示修正/評価だけの修正は影響を分ける。性能都合の再試行なし。

## 9. 再監査と未確認事項

前回監査A-01〜A-06（版同期、backbone/hash、argmax、参照、履歴/現行区分、旧資源参考値）は補正済み。[軽い再監査](stage5_s5_19_0_final_consistency_check.md)では文書作成を阻む重大な不整合はない。構造/学習/採否を変えず、旧結果を都合よく再解釈していない。

| 未確認・後続で固定する項目 | 扱う段階 |
| --- | --- |
| 新コードの実装、adapter/helper名・schema実装・error code・fixture・個々の実行ID | 実装とV0。確定契約を黙って変更しない |
| 初期artifact実key/shape/dtype/hash、実行環境の現状 | 許可されたV3等。欠損/不一致は停止 |
| 全9本番の勾配・容量、negative fixture、R-4 | V1〜V3。過去R-3を代用しない |
| R-4の具体3動画identity、読取りkey、時間/メモリ/出力上限 | 実行計画で固定。internal_testを使わない |
| 実データepoch時間、RAM/disk、checkpoint実サイズ、利用時間枠 | 許可範囲で計測・予算確認 |
| 27runの性能、contextの有効性、Step5採否 | 全正式実験後。現時点で結論なし |
| 自己除外/M=1 fallback、M-3、複数token、別backbone | 必要時の独立判断。初回へ追加しない |

## 10. 総括管理への引渡しと開始境界

S5-19-0は実装前の仕様策定として完了扱いとし、総括管理には現行正本・本報告・実装引継ぎ・詳細仕様・既存記録を渡せる。今回の文書は作成済み・未送信で、総括側が受け入れたことや実行許可を得たこととは分ける。

次に進める対象は、引継ぎ文書に沿う実装とV0、その後の許可されたV1〜V3、正式初期9epochと予算確認、残り正式runである。過去R-1〜R-3許可やS5-18の実行承認を流用せず、実際の許可範囲を確認する。既に同範囲の許可がある場合は再取得不要。本チャットから外部チャットへの送信・コミット・実装・GPU・private読取り・学習は行っていない。

## 付録A：採用済み評価・採否契約の正確な転記

以下は最終Policy §6.3〜6.6の本文。正本と相違がある場合はPolicyを優先する。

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

③の評価・選択／数値と④の判定手順は確定している。Step5は実装前の比較仕様・採否契約の策定として完了し、実装interface・parity・資源検証計画は§7.1〜7.5で確定している。評価の意味・分母・数値条件を実装判断で黙って変更しない。仕様完了は27runの実行許可・性能評価の完了を意味しない。

