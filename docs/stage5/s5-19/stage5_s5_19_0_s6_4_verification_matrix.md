# S5-19-0 S6-4 確定仕様：検証項目の一覧（matrix）と合格基準

| メタ情報 | 内容 |
| --- | --- |
| 作成日 | 2026-10-18（JST） |
| 最終更新日 | 2026-11-05（JST） |
| 版 | 9（報告書§146：ユーザーのJ1（A案）の採用により、V2のGPU勾配比較をL-1からG-R・G-Pへ改訂。V1はL-1を維持）。版8（報告書§37 Q4d-1：遠隔FPの定義をV-INF-4へ反映、参照版の同期。版7は参照版の同期。版6でV-INF-3のV2記載漏れ・追加検証の位置づけ・V-PROV-1の参照節を訂正） |
| 状態 | **仕様確定、未実行**。ユーザーがS4-1〜S4-7の推奨案を全て採用。正本はPolicy §7.3 |
| 作成・更新 | 原案版2：専用静的監査チャット。本版：S5-19-0本チャット |
| 根拠 | Policy（2026-10-18）§3.1〜3.6・§5・§6.1〜6.2・§7.1（I-1〜I-9、M-1）。調査管理書§9.5（S6-4の行）。静的監査報告§5.3・§8.4（B1〜B4）・§33・§36〜静的監査報告書§38。R-3計画書版7（判定規則L-1、同梱references/r3）。採用済みS6-2（同梱Policy §7.2） |

本版は採用済みS6-2（Policy §7.2）と整合するS6-4の検証仕様。元の原案版2はZIP内、検討版3は前版outputsに保持する。本書の確定は本番実装・検証実行・private読取り・学習開始の承認を意味しない。

**参照の定義**：Policyは[同梱正本](stage5_s5_19_policy.md)、静的監査報告書は[返却原本](references/implementation_return/stage5_s5_19_0_shared_backbone_static_audit_report.md)、R-3計画書は[版7](references/r3/stage5_s5_19_0_r3_gpu_measurement_plan.md)。S6-2の採用済み内容はPolicy §7.2、S6-5はPolicy §7.4と同梱資源計画版6、S6-6はPolicy §7.5と同梱実施計画版7を参照する。旧版・履歴節の記述は現行仕様を上書きしない。

**表記**：【確定】Policy・採用済みの規則。【既存実測】R-1〜R-3の結果。【確定仕様】本版で採用した検証契約。**監査上の補正**（静的監査報告書§38で求められ、本版で反映したもの）と、**本チャットで採用した判断**（§7）を区別する。

---

## 0. 要約

- 本番の実装（adapter・context module・動画単位の学習・推論・評価）を検証する項目を、**V0（静的）→V1（CPU合成）→V2（GPU合成）→V3（限定した実データ）**の4段階に分けて一覧にした（§3）。
- 合格基準は、**決定的な量は完全一致**、**forwardの浮動小数（logits・loss）は事前に固定した許容差**、**勾配はV1のCPU stubではR-3で採用した揺らぎ基準（L-1）、V2のGPU比較ではG-R・G-P**とする（版9、§7.1a）。どちらも「同じ初期state・同じfixture」で比べる勾配にだけ使う（更新後のparameterの差には使わない）（§2）。
- R-3で測っていない**C1と位置3・4**を、checkpointの正しさ・容量の両面で必ず検証する（V-GRAD-4、V-CAP-1）。
- **R-4**は、本番の動画単位推論ができた後のV3の項目（V-INF-2）として組み込む。
- 各段階を通過しなければ次の段階へ進まない（§4）。

---

## 1. 前提

| 区分 | 内容 |
| --- | --- |
| 【確定】検証の方針 | 決定的なindex・map・labelは完全一致、浮動小数のlogit・probability・gradientはdtype別に事前に固定した許容差。CPU合成→承認後にGPU合成→限定したprivate実機、の順。C0の旧学習と新しい動画単位のsamplingは更新の契約が違うので、学習過程全体の一致は求めない。初回のcontext勾配0と、W2の更新後を分ける。M=1等でQ/Kの非0勾配を無条件に求めない（調査管理書§9.5のS6-4の行） |
| 【既存実測】R-3 | 固定入力・固定初期stateで、forward（loss・logits）は2回の実行で差0だった（別入力・別実行まで決定性を保証するものではない）。勾配は、checkpointなしの反復でも全体で約5e-5揺らいだ（custom opのbackwardの`atomicAdd`が原因の候補）。checkpointあり／なしの差は揺らぎと同じ範囲。checkpointの外に保持した特徴リストをclosureで再使用する負例は、全体で1.81の差を生んだ。custom opはCUDA専用 |
| 【確定】L-1（R-3、V1のCPU stub） | 勾配の全体の基準は`T = min(2e-4, max(1e-5, 2×noise_total))`、`noise_total`はcheckpointなし3回・3組の差の最大、`noise_total > 1e-4`なら判定不能。parameterごとは≤1e-3（Policy §1、計画書版7 §7.4）。**同じ初期state・同じfixtureでの勾配の比較のために定めた規則** |
| 【確定】G-R・G-P（V2のGPU比較） | 版9でL-1から改訂（Policy §1・§7.3、§7.1a）。旧runの結果は読み替えない |
| 【確定】範囲の留保 | R-3はC0とC2の位置1・2だけを測った。C1・位置3・4は最終実装で確かめる（I-7） |
| 【確定】resumeの範囲（採用済みS6-2、Policy §7.2） | resumeはepoch完了の境界だけ。epoch途中のresumeは初回の範囲外 |

---

## 2. 合格基準の種類【確定仕様】

| 種類 | 対象 | 基準 |
| --- | --- | --- |
| E（完全一致） | index、point_indices、window構成、key、shape、dtype、件数、counter、hash、動画順 | 完全一致 |
| F（forward） | logits | 最大絶対差 ≤ 1e-5 |
| F（forward） | loss | 相対差 ≤ 1e-6 |
| F（forward） | 集約後の確率（float64の平均→float32） | 最大絶対差 ≤ 1e-5 |
| G（勾配）：V1のCPU stub | **同じ初期state・同じfixture**での勾配の比較 | L-1：全体は条件ごとのT以内、parameterごと≤1e-3、照合の手順（key・shape・`None`と0・有限性・参照normが0）。揺らぎは比較の直前に同じfixtureで3回測る |
| G（勾配）：V2のGPU比較 | **同じ初期state・同じfixture**での勾配の比較 | G-R・G-P・H1（§7.1a）。V-GRAD-3のG-Rは許容差内の一致 |
| Z（構造上0） | zero-init直後の最初のbackwardで、**fusion最終層（`conv2`）より上流のcontext経路のloss勾配**：fusion `conv1`、tokenizer、C2 block（MHA・LN・FFN） | 厳密に0。fusion `conv2`自身の勾配は含めない。AdamWのweight decayだけによるparameterの変化も含めない |
| L（最終label） | 2つの経路の最終label | §2.1で分けて報告する |
| C（容量） | peak reserved | 計画書版7 §8の`margin_effective ≥ M_safe`（総メモリの10%） |
| S（停止） | 異常入力 | 指定したerror codeで停止し、後続へ進まない |

forwardの許容差（1e-5・1e-6）は、R-3計画書のG-parity・G-ckptと同じ値である【S4-1採用済み】。

### 2.1 最終labelの報告の分け方（監査上の補正K5）

2つの経路（例：新しい動画単位の推論と既存の推論）の結果を、次の3つに分けて報告する。

| 報告 | 内容 |
| --- | --- |
| L-a 確率の一致 | 全点で、集約後の確率の最大絶対差が1e-5以下か（Fの基準） |
| L-b labelの完全一致 | 全点で最終labelが一致するか |
| L-c 閾値付近だけの不一致 | L-bで不一致の点がある場合、その件数と、**すべての不一致点で、両方の経路の`p_femur`が`[0.5 − 1e-5, 0.5 + 1e-5]`に入っているか**。あわせて、L-aが成り立っていること、両経路の確率が有限であることを記録する |

- **確定した扱い（S4-2）**：L-aとL-bがともに成り立てば合格。L-bが成り立たず、L-cの条件だけを満たす場合は**needs_review**とし、件数と値を報告して個別判断する。自動の例外合格は設けない。L-cの条件も満たさない不一致は不合格。
- L-cは「label完全一致」や通常のparityの達成と呼ばない。index・map・票数の不一致には、この閾値近傍の扱いを適用しない。
- 既存の推論の厳密な同値の規則（2列確率の`argmax`で同値ならbackground）は、浮動小数の誤差による閾値の跨ぎとは別に、[0.5,0.5]と有限精度で厳密相補でない2列確率を含む合成データで検査する（V-INF-5）。

---

## 3. 検証項目の一覧【確定仕様】

段階：V0＝静的、V1＝CPU合成（PointNeXt本体なし、stubのbackbone、またはCPUで動く部分）、V2＝GPU合成（PointNeXt本体と合成点群）、V3＝限定した実データ（実機、許可が必要）。

### 3.1 Config・key・初期化（S6-2）

| ID | 内容 | 段階 | 基準 | 根拠 |
| --- | --- | --- | --- | --- |
| V-CFG-1 | 9 presetから導いた有効Config（方式・位置・Ds・Dt・幅・head・FFN・r/n/f・checkpoint方式） | V1 | E | Policy §7.2.1 |
| V-CFG-2 | 不正なConfig（未知のpreset、上書き、幅とheadの不整合、位置とchの不整合、継承backboneのradius/nsample等の逸脱）が停止すること。Policy §2.1の全構成がactive.backboneとhashに含まれること | V1 | S | Policy §7.2.1・§2.1 |
| V-KEY-1 | 9条件のstate dictで、`pointnext.*`のkey・shape・dtypeがS5-18のmodelと完全に同じ。新規keyは`s519_context.*`だけ。新規moduleのparameter数がPolicy §5.5の理論値と一致 | V1 | E | I-2、Policy §7.2.2 |
| V-KEY-2 | 初期artifactの読込み：ファイルのhash、許可key集合との完全一致、shape・dtype、`pointnext`部分への厳密な読込み。足りないkey・**許可集合にないkey（`s519_context.*`等）**・hashの不一致・欠損で停止（捨てずに停止すること） | V1（合成のartifact）、V3（実際のartifact。読取りの許可が必要） | E・S | Policy §3.6、Policy §7.2.4 |
| V-INIT-1a | 同じseedの対応module：C1-kとC2-kのtokenizer・fusion、位置3と4のtokenizer・fusion、C2 blockの4位置が、それぞれ同一 | V1 | E（hash） | Policy §3.6、Policy §7.2.3 |
| V-INIT-1b | seedによらず固定の部分：`pointnext.*`、fusion `conv2`（0）、MHAのbias（0）、LNのγ・βが、3つのseed（42・100・200）で同一 | V1 | E（hash） | Policy §3.6、Policy §3.6・§7.2.3 |
| V-INIT-1c | seedで変わる部分（Policy §3.6・§7.2.3で「乱数」とした部分の集合）が、3つのseedの間で集合として異なる（各tensorの全要素が異なることは求めない） | V1 | E（集合のhashが異なる） | Policy §7.2.3（監査上の補正K4） |
| V-INIT-2 | module別の乱数が、moduleの構築順やpresetを変えても同じ初期tensorを作ること | V1 | E | Policy §7.2.3 |
| V-INIT-3 | 初期化の実装の照合（Policy §7.2.3の採用済みderive・順序を参照）：テスト側で独立に書いた**規範の生成器**（同じ`derive`・同じ生成順序・同じ分布）で作ったtensorと、実装の初期tensorが一致。対象はtokenizer・fusion `conv1`・FFN・MHAの`out_proj.weight`・**MHAのpacked `in_proj_weight`（Xavier uniform）**。Conv1dのweightは`[out,in]`のviewで比べる。値の範囲の確認は補助とし、それだけでは合格としない | V1 | E | Policy §3.6、Policy §3.6・§7.2.3（静的監査報告書§38.3） |
| V-INIT-4 | zero-initのidentity：C1・C2の全8条件で、初期状態のlogitsがC0と一致 | V2 | F | Policy §5.4 |

### 3.2 adapter・backbone（I-1）

| ID | 内容 | 段階 | 基準 | 根拠 |
| --- | --- | --- | --- | --- |
| V-ADP-1 | C0がI-1どおり既存`segmentor.forward`を使用し、C0経路と既存forwardのlogitsが一致 | V2 | F | R-3のG-parity |
| V-ADP-2 | 4位置（1〜4）すべてで、取得地点・再開地点が定義どおり（shape、点の対応、位置4ではSA3をFP1の前に取得） | V1（shapeの記録）、V2 | E | Policy §4.1・§7.1 |
| V-ADP-3 | 特徴リストの所有の誤りの検出（監査上の補正K6）。**リストの所有と寿命を定めた負例fixture**で行う：区間Aの関数が、最初の呼出しで作った特徴リスト（または`p`・`f`）をwindowのstate objectに保持し、再計算の時に新しく作らずにそのリストを再利用し、FP1の段階呼出しでそのリストを書き換える（位置3・4）。正常な対照（毎回新しいリストを作り、コピーで処理する実装）が先にG-R・G-Pで成立すること。検出は§7.1aのとおり（G-R：全体のfail、または意図した`CheckpointError`。G-P：閾値以上の差、logitsの差 > 1e-5、または意図した`CheckpointError`）。検出できなければfixtureはinconclusive、無関係な例外は成功としない。**区間Aがencoderから毎回新しいリストを作る正しい実装では、コピーを省いただけでは同じ故障は起きない**ので、「FP1が区間Aに含まれる」ことだけを負例の十分条件にしない | V2 | G-R・G-P（§7.1a） | 静的監査報告書§2.3・静的監査報告書§38 K6、R-3 |
| V-ADP-4 | 小window：`N_w`が255・767で、custom opの前に停止（内部0点と少近傍を区別して記録）。768で通常どおり動く | V1（停止）、V2（768） | S・F | J-1 |
| V-ADP-5（必須） | 位置4のsourceの取り違えの検出（C1-4/C2-4）：SA3 sourceの直接照合に加え、SA3の代わりにFP1の出力からtokenを作る誤りを入れた負例で、非0のfusionのfixtureでのlogitsが、正しい実装の参照と区別できること。検出する対象（tokenの取得元の誤り）を明記して設計する | V2 | 参照とのlogitsの差 > 1e-5 | 静的監査報告書§38 K6 |

### 3.3 勾配・checkpoint（I-7のM-1）

| ID | 内容 | 段階 | 基準 | 根拠 |
| --- | --- | --- | --- | --- |
| V-GRAD-1 | zero-init直後の最初のbackwardで、fusion `conv2`より上流のcontext経路（fusion `conv1`・tokenizer・C2 block）のloss勾配が厳密に0。backboneの勾配は、**有効な教師点を含む非退化のfixtureで、全体のnormが0でない**こと（全parameterの非0は求めない） | V2 | Z | Policy §5.4、B3、静的監査報告書§38.3 |
| V-GRAD-2 | W2の更新後：非対称な入力・有効な教師点・M≥2のfixtureで、context経路の勾配が参照計算（checkpointなし）と一致。`grad=None`・値0・weight decayだけによるparameterの変化を区別して記録。全parameterの比較は数値の差を記録とし、構造の不一致はfail、非有限値・実行異常はerrorとする（全parameterのW1は維持） | V2 | G-R・G-P | B3 |
| V-GRAD-3 | 位置4の3経路：同じforward点で、SA3への3つの枝（SA4経由、FP1のskip、token経由）を1つずつ切り分けた勾配の和が、全体と一致。zero-init時にtoken枝の非0は求めない | V2 | G-R（許容差1e-6以内）・G-P | B3 |
| V-GRAD-4 | **全9条件**で、checkpoint（C0は全経路、C1・C2は区間A）あり／なしの勾配が一致。各条件でG-RとG-Pを測る。**C1と位置3・4はR-3で未測定** | V2 | G-R・G-P | I-7、R-3 |
| V-GRAD-5 | 非有限値（loss・logits・勾配）は比較の前にerrorで停止 | V1・V2 | S | R-3 G2 |

### 3.4 動画・context・mask（Policy §6.1、B1・B4）

| ID | 内容 | 段階 | 基準 | 根拠 |
| --- | --- | --- | --- | --- |
| V-VID-1 | 動画の分離：動画Aを固定し、動画Bだけの特徴・window数を変えても、Aのlogitsが一致（F）、AだけのS_Aに対する勾配が一致（G）。Bを含むgroup分母・合算勾配の変化と区別。入れ替え（順序同変性）だけでは合格としない | V1（stub）、V2 | F・G（V1はL-1、V2はG-R・G-P） | B4 |
| V-VID-2 | M=0：非空windowのない動画を、動画identityを持つ空のwindow listとして訪問し、softmaxを実行せず、予測点0・loss寄与0・Z=0として記録。全動画が空の場合は停止して診断 | V1 | E | Policy §6.1、B1 |
| V-VID-3 | M=1：通常の演算とfusionを行い、バイパスしない | V1・V2 | E（経路）、F | Policy §6 |
| V-VID-4 | 実在maskがshapeから作られ、点入力を固定して`valid_mask`・labelsだけを変えてもlogitsが変わらない（loss・勾配の一致は求めない） | V1・V2 | F（差0を期待） | I-3 |
| V-VID-5 | windowの順序・`window_id`・非空ordinal・`point_indices`が、既存のDatasetの展開と一致 | V1 | E | I-5 |

### 3.5 loss・更新（Policy §3.1〜3.5、I-6）

| ID | 内容 | 段階 | 基準 | 根拠 |
| --- | --- | --- | --- | --- |
| V-LOSS-1 | 動画ごとのbackwardと`Z_G`による事後除算が、`ΣS/ΣZ`の勾配と一致（CPUのfloat64で比較）。参照の勾配のnormが0の場合は、比較側のnormも厳密に0なら一致とする | V1 | 相対差 ≤ 1e-12（float64）【S4-3採用済み】 | I-6、静的監査報告書§38.3 |
| V-LOSS-2 | 更新境界の10項目（Policy §3.4）：Z_G=0のskip、教師あり／なしの混在、K=2の境界、端数Batch、端数group、epoch境界、clip 1回、schedulerなし、非有限の停止、epoch全体の教師寄与0の停止 | V1 | E（回数・counter・停止） | Policy §3.4、B4 |
| V-LOSS-3 | overlapの各windowでの出現が、それぞれlossへ寄与する（Policy §3.2のZ_vの定義） | V1 | E | Policy §3.2 |
| V-LOSS-4 | group途中でoptimizerを更新しないこと、clipが正規化後に1回であること | V1 | E | Policy §3.4 |

### 3.6 sampler（Policy §3.5）

| ID | 内容 | 段階 | 基準 | 根拠 |
| --- | --- | --- | --- | --- |
| V-SMP-1 | 同じseedなら、9条件すべてで、epochごとの動画順と更新groupが同一。seedが違えば順序が異なる。presetを変えても動画順が変わらない（module構築の乱数と独立） | V1 | E | Policy §3.5、Policy §7.2.3 |
| V-SMP-2 | 各train_core動画が1 epochに1回、replacementなし。oversampling・windowの間引きなし | V1 | E | Policy §3.5 |

### 3.7 保存・resume（Policy §7.2.5、監査上の補正K3）

| ID | 内容 | 段階 | 基準 | 根拠 |
| --- | --- | --- | --- | --- |
| V-SR-1 | **CPUの決定的なstub**（backwardの揺らぎがない）で、epoch完了の境界で保存→読込みして続けたrunと、中断しないrunを比べる：model・optimizer・counter・履歴・`best_score`・データ順（動画順・更新group）が、次の数epochにわたって完全に一致 | V1 | E | Policy §7.2.5 |
| V-SR-2 | GPU（PointNeXt本体）で、epoch完了の境界の保存→読込みの直後について、(a) model・optimizer・counter・sampler・RNGの状態が保存時と完全一致、(b) 同じ入力でのforwardのlogits・lossが一致、(c) 次の1回のbackwardの勾配が、保存しなかったmodel（同じparameter）での勾配と一致（両側checkpointありのG-R・G-P）。**複数回更新した後のparameterの差は、合否の項目に含めない** | V2 | (a) E、(b) F、(c) G-R・G-P | Policy §7.2.5、静的監査報告書§38 K3 |
| V-SR-3 | resumeの拒否：(a) 構造のhash（`s519.active_sha256`）が違う（同じweight key/shapeでもradius/nsampleが違うcaseを含む）、(b) **構造は同じで学習契約が違う**（例：class weight、K、lr、seed、splitのidentity）、(c) 読み戻したoptimizerの設定が学習契約と違う、(d) epoch完了の境界でないcheckpoint、のそれぞれ、およびnum_workers変更で停止。出力先・ログ表示の冗長さだけの変更は許可 | V1 | S | Policy §7.2、静的監査報告書§38 K1・K2 |

### 3.8 推論・評価（R-4を含む）

| ID | 内容 | 段階 | 基準 | 根拠 |
| --- | --- | --- | --- | --- |
| V-INF-1 | 合成点群で、新しい動画単位の推論（C0）と既存の`predict_frame_windows`・`predict_h5`を比べる：window構成・点の対応・票数は完全一致、確率と最終labelは§2.1（L-a・L-b・L-c）で報告 | V2 | E・L | Policy §2「既存の集約を維持」 |
| **V-INF-2（R-4）** | 実データ（validationの少数の動画）で、V-INF-1と同じ比較を行う。既存のS5-18 checkpointを使い、C0の新しい経路と既存の経路を比べる。共有するのは、合否と差の集計値だけ | V3 | E・L | 静的監査報告§36.6 |
| V-INF-3 | C1・C2のcheckpointで、推論の経路が学習と同じ構造（preset）で動き、windowの設定（16/8/tail）がcheckpointの記録と一致しなければ停止 | V1・V2 | S | Policy §7.2.5 |
| V-INF-4 | 評価の指標（AP・Dice・P/R・FPR動作点・領域診断）を採用済みPolicyと照合。既存評価器との同一予測での一致と、同点score・ignore・未定義例等の手計算可能な例を確認。未実装の採用指標は個別に検証。領域診断の遠隔FPはPolicy §6.4の定義（P0の`gt_frame_far`＋`gt_absent_frame`の点数）で、4区分の点数の総和が総FP点数と一致すること、遠隔FPの和、C0の平均が0の分岐、分類不能（`gt_scale_undefined`）の点数と分類不能率（総FP=0なら未定義）の併記を手計算例で照合する | V1 | E（指標の値は浮動小数の再現として1e-12） | Policy §6.2 |
| V-INF-5 | 2列確率argmaxの規則：[0.5,0.5]ならbackground、[0.4999999701976776,0.5]ならfemur、[0.5,0.4999999701976776]ならbackground。単列p>0.5へ置換しないことを手計算可能な合成入力で確認。これは演算規則のfixtureで、実データ/GPUで発生を観測した主張ではない | V1 | E | 静的監査報告書§38 K5、Policy §6.2 |

### 3.9 容量・時間

| ID | 内容 | 段階 | 基準 | 根拠 |
| --- | --- | --- | --- | --- |
| V-CAP-1 | 本番実装で、**全9条件**について最大規模（L、K=2）の容量を測る（M-1）。**C1・位置3・4はR-3で未測定** | V2 | C | I-7 |
| V-CAP-2 | 本番実装での時間（1 windowあたり）を測る。S6-5の時間予算に使う。合成点群と実データの時間は、点の配置・規模・処理条件が異なり、点の密度の寄与は切り分けていないので、そのまま実データの値とはしない。実データ時間はPolicy §7.4の正式初期9epochで計測する。V3での追加時間計測は必須にしない | V2（V3は任意） | 記録のみ | S6-5、静的監査報告書§38.3 |

### 3.10 来歴・停止

| ID | 内容 | 段階 | 基準 | 根拠 |
| --- | --- | --- | --- | --- |
| V-PROV-1 | 要求Config・有効Config・学習契約とそれぞれのhash・初期stateのhash・初期化仕様の版・コード版・runtime版が、config.json・checkpoint・run provenanceに記録される | V1 | E | Policy §7.2.1〜7.2.5・§6・§7.1 |
| V-STOP-1 | 構成時の検査（I-9）・小window・非有限値・Configの不整合・初期artifactの不一致・resumeの拒否条件で、指定したerror codeで停止する | V1 | S | Policy §2.1・§7.2 |

---

## 4. 段階と進め方【確定仕様】

| 段階 | 実施する項目 | 必要な許可 | 次へ進む条件 |
| --- | --- | --- | --- |
| V0 静的 | 本番実装のコードを、S6-2・本仕様・Policyと照合（総括管理側の監査） | なし | 監査で実行を阻む指摘がない |
| V1 CPU合成 | V-CFG・V-KEY-1・V-KEY-2（合成artifact）・V-INIT-1a〜3・V-ADP-2（shape）・V-ADP-4（停止）・V-GRAD-5・V-VID-1〜5（stub）・V-LOSS・V-SMP・V-SR-1・V-SR-3・V-INF-3〜5・V-PROV・V-STOP | 実機でのCPU実行（R-3の自己検査と同じ形） | 全項目が合格 |
| V2 GPU合成 | V-INIT-4・V-ADP-1〜5・V-GRAD-1〜5・V-VID-1・3・4・V-SR-2・V-INF-1・V-INF-3・V-CAP-1・2 | GPUの使用（合成点群、データは読まない） | 全項目が合格（V-CAP-2は記録のみ、V-ADP-5は必須。V-CAP-1は全9条件で`margin_effective ≥ M_safe`。V-INF-1のL-cはneeds_review扱い） |
| V3 限定実データ | V-KEY-2（実際の初期artifact）、V-INF-2（R-4）、必要ならV-CAP-2の実データ版 | 初期artifact・既存checkpoint・validationのH5の読取り（集計値だけを共有。internal_testの封印と、共有出力の範囲は従来どおり） | 合格後、確定済みPolicy §7.4〜7.5の初期実行枠と学習開始許可を照合し、正式初期9epochへ進む |

- 1つの段階で不合格・判定不能があれば、次の段階へ進まない。基準を変える場合は、本仕様の別版として理由を付けて再判断する（結果を見てから閾値を変えて合格にしない）。
- V1・V2は、R-3のharnessと同じ作り（1プロセス1検証、invocationの記録、行のschema、要約の別ファイル、`not_run`、CPU自己検査）により、結果管理の方式を再利用する【S4-4採用済み】。
- 正式初期9epochの開始は、V3まで合格し、Policy §7.4〜7.5の枠と開始許可がそろった後の別の判断である。
- 段階別のID数（重複を含む）はV1 30、V2 19、V3 2。V1・V2共通7件（V-ADP-2・V-ADP-4・V-GRAD-5・V-VID-1・V-VID-3・V-VID-4・V-INF-3）、V1・V3共通1件（V-KEY-2）。ユニークIDは43。
- Policy §6.3〜6.6の比較・採否ロジックは、43IDとは区別した追加検証（ID体系は実装計画で定める）でV1と同じ段階にCPU合成検証し、正式初期9epochの開始前に合格を確認する（Policy §7.5.1）。追加検証を43IDやV-INF-4へ吸収しない。

---

## 5. B1〜B4・R-4・I-7の未測定範囲との対応

| 元の課題 | 本仕様の項目 |
| --- | --- |
| B1（M=0の動画の訪問） | V-VID-2 |
| B2（小window） | V-ADP-4 |
| B3（勾配の条件：zero-init前後、3経路） | V-GRAD-1・2・3 |
| B4（動画の分離、loss・更新の境界） | V-VID-1、V-LOSS-1〜4 |
| R-4（C0の旧推論とのparity） | V-INF-2 |
| I-7の未測定範囲（C1・位置3・4） | V-GRAD-4、V-CAP-1、V-ADP-3 |

---

## 6. 監査上の補正（本版で反映済み）

| 指摘（報告書静的監査報告書§38） | 反映した箇所 |
| --- | --- |
| K1：resumeの学習契約の照合 | V-SR-3(b)(c)、V-PROV-1 |
| K2：resumeの境界 | §1（epoch完了の境界だけ）、V-SR-1・2・3(d) |
| K3：L-1を更新後のparameter差へ流用しない | §0・§1・§2（Gの適用範囲）、V-SR-1（CPUの決定的なstubで継続の完全一致）、V-SR-2（復元直後の状態・forward・次のbackwardに限定し、複数回更新後のparameter差を合否から外した） |
| K4：seedによる差の対象の限定 | V-INIT-1a・1b・1c |
| K5：最終labelの例外を完全一致と区別 | §2.1（L-a・L-b・L-c、L-cは暫定needs_review）、V-INF-1・2、V-INF-5（厳密な同値の規則を別に検査） |
| K6：コピー省略が必ず負例になるわけではない | V-ADP-3（リストの所有・寿命を定めた負例、正常な対照、inconclusive）、V-ADP-5（当時は候補。本版ではS4-7として必須化） |
| 静的監査報告書§38.3：Z基準の範囲、V-INIT-3、V-LOSS-1の参照normが0の扱い、時間と密度の表現 | §2（Z）、V-GRAD-1、V-INIT-3、V-LOSS-1、V-CAP-2 |

---

## 7. 採用した判断（S4-1〜S4-7）

| ID | 事項 | 確定内容 |
| --- | --- | --- |
| S4-1 | forwardの許容差 | logits最大絶対差≤1e-5、loss相対差≤1e-6、集約後確率最大絶対差≤1e-5。loss参照0なら比較側も厳密に0を要求。非有限値は比較前にerror |
| S4-2 | 閾値近傍だけのlabel不一致 | L-cはneeds_reviewを維持し、自動の例外合格を設けない。全点の確率・label完全一致・不一致点の件数と確率を分けて報告。index/map/票数の不一致はL-cの対象外 |
| S4-3 | loss集約の等価性 | CPU float64で勾配の相対L2差≤1e-12。参照全体norm0なら比較側も厳密に0。key/shape/None状態/有限性の検査を先行 |
| S4-4 | 結果の管理 | R-3のinvocation、schema、ID一覧、要約、not_run、比較器自己検査の仕組みを再利用。S6-4固有の期待結果へ更新。計測完了と全必須項目合格を別記 |
| S4-5 | 実データでの時間計測 | 今回の正しさ検証の必須gateとせず、S6-5で実行範囲・必要性を判断。合成時間からの約11日を確定予算として扱わない |
| S4-6 | 複数更新後のGPU parameter差 | 初回合否に含めない。CPU stubでの数epochの継続完全一致、GPU復元直後の状態一致・forward・次のbackwardを必須とする。L-1を更新後parameter差へ流用しない |
| S4-7 | V-ADP-5の必須化 | 位置4のSA3 source取り違え検出を必須とする。C1-4/C2-4でsourceの直接照合と、非zero fusionの正常対照・意図的な誤sourceの識別を行う。負例が識別できなければfixtureをinconclusiveとし合格扱いしない |

### 7.1 数値比較の確定契約

- forwardのloss相対差は`abs(loss-loss_ref)/abs(loss_ref)`。参照0なら比較側も厳密に0。有限な不一致と、入力・出力にNaN/Infがあるerrorを分離する。
- V1のCPU stubのG：全parameterを固定順に連結した勾配の相対L2差。3回のcheckpointなし反復の3組からnoise_totalを求め、L-1のTを同じ条件・初期state・fixtureごとに計算する。R-3の数値Tを本番実装へそのまま流用しない。
- V1のCPU stubのparameter別基準はR-3計画版7を継承：参照norm≥1e-12なら相対L2差≤1e-3、参照norm<1e-12なら比較側norm<1e-10。全体参照norm0の場合は比較側全体normも厳密に0を要求する。両方Noneは一致、片側だけNoneは0tensorと同一扱いせず不一致。非有限値は先に停止する。
- 比較器自体に既知の全体／parameter別摂動を与え、不一致を検出することを確認する。片側None／反対側0の比較器自己検査を追加する（R-3自己検査に欠けていたケース）。
- Zは実装で有効なcontext経路のloss勾配tensorが厳密に0かを検査する。Noneを自動的に0へ変換しない。無効moduleの不在と、有効経路の断線を区別する。conv2自身とweight decayのparameter変化はZ対象外。

### 7.1a V2のGPU勾配比較の契約（版9）

適用はV2でG比較を使う6型41条件（V-GRAD-4、V-GRAD-2、V-GRAD-3、V-VID-1、V-ADP-3、V-SR-2(c)）である。手順、測定条件、記録の契約の詳細は[統合仕様](stage5_s5_19_4e_3_integration_spec_and_plan.md)のA2〜A6・B6を規範とする。

| 項目 | 契約 |
| --- | --- |
| G-R | D1（`cudnn.deterministic=True`、`benchmark=False`）と参照backwardで比較する。key→片側`None`→dtype・shape→有限性→完全一致の順に判定する。完全一致はpass、相対差≤1e-6かつ極小parameterの差のnorm<1e-10はneeds_review、それ以外はfail。V-GRAD-3は全体と各channelの相対差≤1e-6でpass |
| G-P | 本番経路で、R・Qの揺らぎの最大を`noise`、閾値を`max(1e-3,10×noise)`とする。正常比較が閾値未満（D_P2）で、必須負例の差が閾値以上（D_P1）であること。D_P2の不成立はinconclusive |
| H1 | 参照と本番の差の最大≤1e-3を前提とする。超過と未定義はinconclusive、構造の不一致・非有限値はerror、参照の欠損・不一致は未判定のinconclusive |
| W2・H4 | W2はgateとせず記録する。H4（比>1.5）はcaseの状態を変えず`review_required`に出し、受入時に管理側が明示的に確認する |
| B_TOLの余裕 | 合否はB_TOL（1e-6）で決める。1e-7超は`review_required`に出す |
| 必須負例 | 410件（G-Rの負例とG-Pの負例）。参考16件（V-GRAD-2のG-PのN1・N2、入力1e-3）は検出の数に入れない |
| `noise_total>1e-4` | V2では判定不能の理由にしない |
| 最終状態 | error ＞ fail ＞ inconclusive ＞ needs_review ＞ pass |

G-Rの一致は参照経路についての結果で、本番経路の数値の正しさまでは保証しない。検出は検証した負例・fixture・seedに限る。`all_required_pass=true`はS19-4e-3の受入を意味しない。

### 7.2 検証の範囲・適用条件

- V-ADP-1のC0はI-1どおり既存forwardを呼ぶ。本番C0に不要な段階adapter経路を追加しない。位置1〜4の段階取得・再開を既存forwardと照合するのはV-ADP-2とV-INIT-4で行う。
- V-VID-1は動画A単独のS_Aに対する勾配を比較する。動画Bの教師寄与で変わるgroup分母や合算勾配を、動画間漏洩と誤認しない。Aの点入力・parameter・fixture stateは固定する。
- V-VID-4は入力点を固定してlabels/valid_maskだけを変えるforward比較。教師を変えたlossや勾配の一致を要求しない。
- V-KEY/V-INIT/V-SMP/V-SR/V-PROVは原案S6-2の例示ではなく、採用済みPolicy §7.2の導出式・順序・保存契約を参照する。num_workers変更拒否と出力先・表示冗長さだけの変更許可をV-SR-3へ含める。
- 将来用Configのr/n/f切替は、独立した合成fixtureでPolicy §5.6の論理とmodule不在・保存key・有効parameterを照合する。初回27 runの上書き禁止は解除しない。
- 初回はb_w=1・point paddingなし。実在mask・GT非依存を必須検証し、未使用のtoken padding実装を検証目的だけで追加しない。実装がtoken paddingを用いる場合はpadding token変更が実token出力へ影響しないことを確認する。
- V-INF-4は既存評価器との一致だけでなく、採用済みの非補間AP（同点score）、Dice、ignore、定義不能例、FPR動作点の手計算可能な合成例も照合する。既存器に新しい採用仕様がなければ不一致を黙認せず、仕様に対応する検証を分ける。
- V-ADP-3/5は正常対照が先に通ること。意図した誤りを検出できない負例fixtureはinconclusive、無関係な例外は検出成功にしない。V-ADP-5の非zero fusionは検証専用で、学習開始時のzero-initを変更しない。
- 検証一覧43項目を、必要なfixture・9条件・段階に対応させて実行する。43をGPU起動回数や検査case数と同一視しない。V-ADP-5はV2の必須gateに含める。
- 全9条件で小規模の勾配検証と最大規模L・K=2の容量を確認する。最大規模でcheckpointなしを全9条件再実行することは要求しない。容量は採用済みM-1で測る。
- V0→V1→V2→V3の必須gateを適用する。fail/error/inconclusive/needs_review/not_runをpassへまとめない。時間記録のような記録のみの項目は数値の合否gateから分ける。各項目の合成fixture検証は、private実データの一致を保証しない。
- 容量基準は総メモリから予備含む最大peak reservedと境界観測のallocator外使用分を引いたmargin_effective≥総メモリの10%。allocator外の連続最大を観測したと主張しない。不正な値を0で補正して合格にしない。
- V3のR-4選定規則はPolicy §7.5.5で確定済み。具体的identity・必要なcheckpoint/H5・出力範囲と上限は実行計画で固定する。現行R-1〜R-3許可はV1〜V3やR-4の実行許可へ自動拡張しない。


---

### 7.3 結果管理とR-3実例ファイル（S4-4）

実装時は、同梱の[`references/r3/README.md`](references/r3/README.md)と次の実例を参照する。参照物は既存R-3の結果であり、S6-4の検証合格実績ではない。

| 参照ファイル（本仕様からの相対パス） | 用途 |
| --- | --- |
| [`references/r3/r3_runs/20261017T105121Z/invocations.jsonl`](references/r3/r3_runs/20261017T105121Z/invocations.jsonl) | label、expected_ids、結果行範囲、終了コードの照合 |
| [`references/r3/r3_runs/20261017T105121Z/results.jsonl`](references/r3/r3_runs/20261017T105121Z/results.jsonl) | ID別schema、source/runtime/fixture初期state、数値差・有限性・status、OOM・memory/timeの記録 |
| [`references/r3/r3_runs/20261017T105121Z/summary.json`](references/r3/r3_runs/20261017T105121Z/summary.json) | 欠損／重複／想定外ID、error・review・not_run、OOM集計。okでもOOMがある実例 |
| [`references/r3/r3_runs/20261017T085413Z/`](references/r3/r3_runs/20261017T085413Z/)の同名3ファイル | needs_reviewと主計測not_runの実例。旧閾値は継承しない |
| [`references/r3/stage5_s5_19_0_r3_gpu_measurement_plan.md`](references/r3/stage5_s5_19_0_r3_gpu_measurement_plan.md)版7 §7.3〜7.4・§8・§9 | 比較器、容量、schema・自己検査の定義 |
| [`references/r3/stage5_s5_19_0_r3_selftest_v2_result_transcript.txt`](references/r3/stage5_s5_19_0_r3_selftest_v2_result_transcript.txt) | 55件の自己検査転記。S6-4では片側None／他側0等も加える |

元ZIPは`s5_19_0_documents_and_results_20261018_144737.zip`、ZIP内基点は`.tmp/s5_19_0_codex_static_handoff_20261013/`。同梱コピーは元のbyteを保持し、SHA-256は参照READMEに記録した。

参照する実装環境側のコードは`Stage5/checks/dummy/check_dummy_s5_19_r3_video_memory.py`、`s5_19_r3_harness_modules.py`、`check_dummy_s5_19_r3_video_memory.sh`。コード自体は元ZIP・本同梱物に含まれない。2回目resultsのpreflightにあるsource_sha256で照合する。S6-4に必要な検証ID・schema・正常／負例の期待結果へ適応し、R-3の41 ID・30 invocationを固定値として流用しない。

S6-4は別run ID・別保存先とし、R-3の結果を上書きしない。検証計画から期待IDを作り、欠損・重複・未知ID、終了コードと結果の矛盾、schema不正、非有限値を検査する。全必須項目にpassが付いたかを、収集の完了statusとは別に明示する。fail/error/inconclusive/needs_review/not_runをpassへ変換しない。

## 8. 変更履歴

| 版 | 日付 | 変更 |
| --- | --- | --- |
| 1 | 2026-10-18 | 初版（39項目） |
| 2 | 2026-10-18 | 報告書§38を反映（§6の表）。V-INIT-1を1a・1b・1cに分割、V-ADP-5（当時は候補）とV-INF-5を追加して43項目。S4-6を追加。監査上の補正（§6）とユーザーが決める選択肢（§7）を分けた |

| 3 | 2026-10-18 | 採用済みS6-2へ参照を更新。S4-1〜6の本チャット推奨とS4-7（V-ADP-5必須化）を提示。数値比較・勾配比較器・動画分離・評価参照・Config切替・実行gateの補足を§7へ記録。全て検討案でS6-4の新規採用なし。原案版2はZIPに保持 |

| 4 | 2026-10-18 | S4-1〜S4-7をユーザー採用。本文・V2 gate・V-ADP-5の必須化を整合。Policy §7.3を正本として明示。R-3の実例9ファイルを参照用に同梱し、§7.3にファイル名・役割・所在と管理規則を明記。新規検証の実行なし |

| 5 | 2026-10-18 | 整合監査A-02〜A-04を補正。backbone全構成と同shape/radius/nsample差の拒否をV-CFG/V-SRへ追加。V-INF-5を2列argmaxの有限精度規則へ明確化。現行の参照を同梱Policyへ統一し、S6-5/6確定後のgateへ更新。43項目を維持、検証未実行 |

| 6 | 2026-10-21 | S5-19本番の管理回答（報告書§8 Q2・Q4）を反映。§4のV2一覧へV-INF-3を追加（§3.8の表どおり）、段階別件数を明記、比較・採否ロジックの追加検証を43IDと別に位置づけ、V-PROV-1の存在しない参照節を訂正。基準・ID数43は変更なし、検証未実行 |

| 7 | 2026-10-21 | 報告書§10 R2-4に従い、参照の定義を資源計画版5・実施計画版6へ同期。検証項目・基準の変更なし |

| 8 | 2026-10-23 | 報告書§37のQ4d-1を反映：V-INF-4の領域診断に、遠隔FP（P0の`gt_frame_far`＋`gt_absent_frame`の点数）と、4区分の総和＝総FP、遠隔FPの和、C0=0の分岐、分類不能（`gt_scale_undefined`）の併記を照合対象として追加。参照版を資源計画版6・実施計画版7へ同期。ID数43・基準の変更なし |

| 9 | 2026-11-05 | 報告書§146：ユーザーのJ1（A案）の採用と、§145のJ2〜J8により、V2のGPU勾配比較をL-1からG-R・G-Pへ改訂（§0・§1・§2・§3.2〜3.4・§3.7・§7.1・§7.1a）。V1のCPU stubはL-1のまま。ID数43・catalog・F/E/Z/L/C/Sの基準は変更なし。旧runの結果は読み替えない。新しい基準でのV2は未実行 |
