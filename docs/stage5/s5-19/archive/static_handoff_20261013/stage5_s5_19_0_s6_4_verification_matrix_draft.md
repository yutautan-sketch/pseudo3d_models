# S5-19-0 S6-4 原案：検証項目の一覧（matrix）と合格基準

| メタ情報 | 内容 |
| --- | --- |
| 作成日 | 2026-10-18（JST） |
| 最終更新日 | 2026-10-18（JST） |
| 版 | 2（総括管理側の共有前監査（報告書§38）のK3〜K6と§38.3を反映。変更は§8） |
| 状態 | **原案（未採用）**。S5-19-0本チャットへ共有し、採否・数値をユーザーが決める |
| 作成 | S5-19-0専用静的監査チャット（Claude Code） |
| 根拠 | Policy（2026-10-18）§3.1〜3.6・§5・§6.1〜6.2・§7.1（I-1〜I-9、M-1）。調査管理書§9.5（S6-4の行）。静的監査報告§5.3・§8.4（B1〜B4）・§33・§36〜§38。R-3計画書版7（判定規則L-1）。S6-2原案版2（`stage5_s5_19_0_s6_2_config_state_draft.md`） |

**表記**：【確定】Policy・採用済みの規則。【既存実測】R-1〜R-3の結果。【提案】本原案の提案。**監査上の補正**（§38で求められ、本版で反映したもの）と、**ユーザーが決める選択肢**（§7）を区別する。

---

## 0. 要約

- 本番の実装（adapter・context module・動画単位の学習・推論・評価）を検証する項目を、**V0（静的）→V1（CPU合成）→V2（GPU合成）→V3（限定した実データ）**の4段階に分けて一覧にした（§3）。
- 合格基準は、**決定的な量は完全一致**、**forwardの浮動小数（logits・loss）は事前に固定した許容差**、**勾配はR-3で採用した揺らぎ基準（L-1）**とする。L-1は「同じ初期state・同じfixtureでの勾配の反復差」から定めた規則なので、**その条件で比べる勾配にだけ使う**（更新後のparameterの差には使わない）（§2）。
- R-3で測っていない**C1と位置3・4**を、checkpointの正しさ・容量の両面で必ず検証する（V-GRAD-4、V-CAP-1）。
- **R-4**は、本番の動画単位推論ができた後のV3の項目（V-INF-2）として組み込む。
- 各段階を通過しなければ次の段階へ進まない（§4）。

---

## 1. 前提

| 区分 | 内容 |
| --- | --- |
| 【確定】検証の方針 | 決定的なindex・map・labelは完全一致、浮動小数のlogit・probability・gradientはdtype別に事前に固定した許容差。CPU合成→承認後にGPU合成→限定したprivate実機、の順。C0の旧学習と新しい動画単位のsamplingは更新の契約が違うので、学習過程全体の一致は求めない。初回のcontext勾配0と、W2の更新後を分ける。M=1等でQ/Kの非0勾配を無条件に求めない（調査管理書§9.5のS6-4の行） |
| 【既存実測】R-3 | 固定入力・固定初期stateで、forward（loss・logits）は2回の実行で差0だった（別入力・別実行まで決定性を保証するものではない）。勾配は、checkpointなしの反復でも全体で約5e-5揺らいだ（custom opのbackwardの`atomicAdd`が原因の候補）。checkpointあり／なしの差は揺らぎと同じ範囲。checkpointの外に保持した特徴リストをclosureで再使用する負例は、全体で1.81の差を生んだ。custom opはCUDA専用 |
| 【確定】L-1 | 勾配の全体の基準は`T = min(2e-4, max(1e-5, 2×noise_total))`、`noise_total`はcheckpointなし3回・3組の差の最大、`noise_total > 1e-4`なら判定不能。parameterごとは≤1e-3（Policy §1、計画書版7 §7.4）。**同じ初期state・同じfixtureでの勾配の比較のために定めた規則** |
| 【確定】範囲の留保 | R-3はC0とC2の位置1・2だけを測った。C1・位置3・4は最終実装で確かめる（I-7） |
| 【確定】resumeの範囲（S6-2原案） | resumeはepoch完了の境界だけ。epoch途中のresumeは初回の範囲外 |

---

## 2. 合格基準の種類【提案】

| 種類 | 対象 | 基準 |
| --- | --- | --- |
| E（完全一致） | index、point_indices、window構成、key、shape、dtype、件数、counter、hash、動画順 | 完全一致 |
| F（forward） | logits | 最大絶対差 ≤ 1e-5 |
| F（forward） | loss | 相対差 ≤ 1e-6 |
| F（forward） | 集約後の確率（float64の平均→float32） | 最大絶対差 ≤ 1e-5 |
| G（勾配） | **同じ初期state・同じfixture**での勾配の比較 | L-1：全体は条件ごとのT以内、parameterごと≤1e-3、照合の手順（key・shape・`None`と0・有限性・参照normが0）。揺らぎは比較の直前に同じfixtureで3回測る |
| Z（構造上0） | zero-init直後の最初のbackwardで、**fusion最終層（`conv2`）より上流のcontext経路のloss勾配**：fusion `conv1`、tokenizer、C2 block（MHA・LN・FFN） | 厳密に0。fusion `conv2`自身の勾配は含めない。AdamWのweight decayだけによるparameterの変化も含めない |
| L（最終label） | 2つの経路の最終label | §2.1で分けて報告する |
| C（容量） | peak reserved | 計画書版7 §8の`margin_effective ≥ M_safe`（総メモリの10%） |
| S（停止） | 異常入力 | 指定したerror codeで停止し、後続へ進まない |

forwardの許容差（1e-5・1e-6）は、R-3計画書のG-parity・G-ckptと同じ値である【ユーザーが決める S4-1】。

### 2.1 最終labelの報告の分け方（監査上の補正K5）

2つの経路（例：新しい動画単位の推論と既存の推論）の結果を、次の3つに分けて報告する。

| 報告 | 内容 |
| --- | --- |
| L-a 確率の一致 | 全点で、集約後の確率の最大絶対差が1e-5以下か（Fの基準） |
| L-b labelの完全一致 | 全点で最終labelが一致するか |
| L-c 閾値付近だけの不一致 | L-bで不一致の点がある場合、その件数と、**すべての不一致点で、両方の経路の`p_femur`が`[0.5 − 1e-5, 0.5 + 1e-5]`に入っているか**。あわせて、L-aが成り立っていること、両経路の確率が有限であることを記録する |

- **本版の扱い**：L-aとL-bがともに成り立てば合格。L-bが成り立たず、L-cの条件だけを満たす場合は**暫定的にneeds_review**とし、件数と値を報告して判断を仰ぐ。L-cの条件も満たさない不一致は不合格。
- L-cの場合を合格とする例外を設けるかは、ユーザーが決める【S4-2】。例外を設ける場合も、それを「label完全一致」や通常のparityの達成とは呼ばない。
- 既存の推論の厳密な同値の規則（`argmax`で同値ならbackground、つまり`p_femur > 0.5`でfemur）は、浮動小数の誤差による閾値の跨ぎとは別に、`p_femur = 0.5`ちょうどの点を含む合成データで検査する（V-INF-5）。

---

## 3. 検証項目の一覧【提案】

段階：V0＝静的、V1＝CPU合成（PointNeXt本体なし、stubのbackbone、またはCPUで動く部分）、V2＝GPU合成（PointNeXt本体と合成点群）、V3＝限定した実データ（実機、許可が必要）。

### 3.1 Config・key・初期化（S6-2）

| ID | 内容 | 段階 | 基準 | 根拠 |
| --- | --- | --- | --- | --- |
| V-CFG-1 | 9 presetから導いた有効Config（方式・位置・Ds・Dt・幅・head・FFN・r/n/f・checkpoint方式） | V1 | E | S6-2 §2 |
| V-CFG-2 | 不正なConfig（未知のpreset、上書き、幅とheadの不整合、位置とchの不整合）が停止すること | V1 | S | S6-2 §2.1・§8 |
| V-KEY-1 | 9条件のstate dictで、`pointnext.*`のkey・shape・dtypeがS5-18のmodelと完全に同じ。新規keyは`s519_context.*`だけ。新規moduleのparameter数がPolicy §5.5の理論値と一致 | V1 | E | I-2、S6-2 §3 |
| V-KEY-2 | 初期artifactの読込み：ファイルのhash、許可key集合との完全一致、shape・dtype、`pointnext`部分への厳密な読込み。足りないkey・**許可集合にないkey（`s519_context.*`等）**・hashの不一致・欠損で停止（捨てずに停止すること） | V1（合成のartifact）、V3（実際のartifact。読取りの許可が必要） | E・S | Policy §3.6、S6-2 §4 |
| V-INIT-1a | 同じseedの対応module：C1-kとC2-kのtokenizer・fusion、位置3と4のtokenizer・fusion、C2 blockの4位置が、それぞれ同一 | V1 | E（hash） | Policy §3.6、S6-2 §5.4 |
| V-INIT-1b | seedによらず固定の部分：`pointnext.*`、fusion `conv2`（0）、MHAのbias（0）、LNのγ・βが、3つのseed（42・100・200）で同一 | V1 | E（hash） | Policy §3.6、S6-2 §5.2 |
| V-INIT-1c | seedで変わる部分（S6-2 §5.2で「乱数」とした部分の集合）が、3つのseedの間で集合として異なる（各tensorの全要素が異なることは求めない） | V1 | E（集合のhashが異なる） | S6-2 §5.4（監査上の補正K4） |
| V-INIT-2 | module別の乱数が、moduleの構築順やpresetを変えても同じ初期tensorを作ること | V1 | E | S6-2 §5.1 |
| V-INIT-3 | 初期化の実装の照合：テスト側で独立に書いた**規範の生成器**（同じ`derive`・同じ生成順序・同じ分布）で作ったtensorと、実装の初期tensorが一致。対象はtokenizer・fusion `conv1`・FFN・MHAの`out_proj.weight`・**MHAのpacked `in_proj_weight`（Xavier uniform）**。Conv1dのweightは`[out,in]`のviewで比べる。値の範囲の確認は補助とし、それだけでは合格としない | V1 | E | Policy §3.6、S6-2 §5.2〜5.3（§38.3） |
| V-INIT-4 | zero-initのidentity：C1・C2の全8条件で、初期状態のlogitsがC0と一致 | V2 | F | Policy §5.4 |

### 3.2 adapter・backbone（I-1）

| ID | 内容 | 段階 | 基準 | 根拠 |
| --- | --- | --- | --- | --- |
| V-ADP-1 | C0の段階呼出しと既存の`segmentor.forward`のlogitsが一致 | V2 | F | R-3のG-parity |
| V-ADP-2 | 4位置（1〜4）すべてで、取得地点・再開地点が定義どおり（shape、点の対応、位置4ではSA3をFP1の前に取得） | V1（shapeの記録）、V2 | E | Policy §4.1・§7.1 |
| V-ADP-3 | 特徴リストの所有の誤りの検出（監査上の補正K6）。**リストの所有と寿命を定めた負例fixture**で行う：区間Aの関数が、最初の呼出しで作った特徴リスト（または`p`・`f`）をwindowのstate objectに保持し、再計算の時に新しく作らずにそのリストを再利用し、FP1の段階呼出しでそのリストを書き換える（位置3・4）。正常な対照（毎回新しいリストを作り、コピーで処理する実装）が先にG基準で一致すること。検出は、R-3のG-negと同じ基準（全体 ≥ 1e-3、logitsの差 > 1e-5、意図した`CheckpointError`）。検出できなければfixtureはinconclusive、無関係な例外は成功としない。**区間Aがencoderから毎回新しいリストを作る正しい実装では、コピーを省いただけでは同じ故障は起きない**ので、「FP1が区間Aに含まれる」ことだけを負例の十分条件にしない | V2 | R-3のG-negと同じ | §2.3、R-3、§38 K6 |
| V-ADP-4 | 小window：`N_w`が255・767で、custom opの前に停止（内部0点と少近傍を区別して記録）。768で通常どおり動く | V1（停止）、V2（768） | S・F | J-1 |
| V-ADP-5（候補） | 位置4のsourceの取り違えの検出：SA3の代わりにFP1の出力からtokenを作る誤りを入れた負例で、非0のfusionのfixtureでのlogitsが、正しい実装の参照と区別できること。検出する対象（tokenの取得元の誤り）を明記して設計する | V2 | 参照とのlogitsの差 > 1e-5 | §38 K6 |

### 3.3 勾配・checkpoint（I-7のM-1）

| ID | 内容 | 段階 | 基準 | 根拠 |
| --- | --- | --- | --- | --- |
| V-GRAD-1 | zero-init直後の最初のbackwardで、fusion `conv2`より上流のcontext経路（fusion `conv1`・tokenizer・C2 block）のloss勾配が厳密に0。backboneの勾配は、**有効な教師点を含む非退化のfixtureで、全体のnormが0でない**こと（全parameterの非0は求めない） | V2 | Z | Policy §5.4、B3、§38.3 |
| V-GRAD-2 | W2の更新後：非対称な入力・有効な教師点・M≥2のfixtureで、context経路の勾配が参照計算（checkpointなし）と一致。`grad=None`・値0・weight decayだけによるparameterの変化を区別して記録 | V2 | G | B3 |
| V-GRAD-3 | 位置4の3経路：同じforward点で、SA3への3つの枝（SA4経由、FP1のskip、token経由）を1つずつ切り分けた勾配の和が、全体と一致。zero-init時にtoken枝の非0は求めない | V2 | G | B3 |
| V-GRAD-4 | **全9条件**で、checkpoint（C0は全経路、C1・C2は区間A）あり／なしの勾配が一致。各条件で揺らぎを3回測ってTを決める。**C1と位置3・4はR-3で未測定** | V2 | G | I-7、R-3 |
| V-GRAD-5 | 非有限値（loss・logits・勾配）は比較の前にerrorで停止 | V1・V2 | S | R-3 G2 |

### 3.4 動画・context・mask（Policy §6.1、B1・B4）

| ID | 内容 | 段階 | 基準 | 根拠 |
| --- | --- | --- | --- | --- |
| V-VID-1 | 動画の分離：動画Aを固定し、動画Bだけの特徴・window数を変えても、Aのlogitsが一致（F）、Aのlossに対する勾配が一致（G）。入れ替え（順序同変性）だけでは合格としない | V1（stub）、V2 | F・G | B4 |
| V-VID-2 | M=0：非空windowのない動画を、動画identityを持つ空のwindow listとして訪問し、softmaxを実行せず、予測点0・loss寄与0・Z=0として記録。全動画が空の場合は停止して診断 | V1 | E | Policy §6.1、B1 |
| V-VID-3 | M=1：通常の演算とfusionを行い、バイパスしない | V1・V2 | E（経路）、F | Policy §6 |
| V-VID-4 | 実在maskがshapeから作られ、`valid_mask`・labelsを変えてもlogitsが変わらない | V1・V2 | F（差0を期待） | I-3 |
| V-VID-5 | windowの順序・`window_id`・非空ordinal・`point_indices`が、既存のDatasetの展開と一致 | V1 | E | I-5 |

### 3.5 loss・更新（Policy §3.1〜3.5、I-6）

| ID | 内容 | 段階 | 基準 | 根拠 |
| --- | --- | --- | --- | --- |
| V-LOSS-1 | 動画ごとのbackwardと`Z_G`による事後除算が、`ΣS/ΣZ`の勾配と一致（CPUのfloat64で比較）。参照の勾配のnormが0の場合は、比較側のnormも厳密に0なら一致とする | V1 | 相対差 ≤ 1e-12（float64）【S4-3】 | I-6、§38.3 |
| V-LOSS-2 | 更新境界の10項目（Policy §3.4）：Z_G=0のskip、教師あり／なしの混在、K=2の境界、端数Batch、端数group、epoch境界、clip 1回、schedulerなし、非有限の停止、epoch全体の教師寄与0の停止 | V1 | E（回数・counter・停止） | Policy §3.4、B4 |
| V-LOSS-3 | overlapの各windowでの出現が、それぞれlossへ寄与する（Policy §3.2のZ_vの定義） | V1 | E | Policy §3.2 |
| V-LOSS-4 | group途中でoptimizerを更新しないこと、clipが正規化後に1回であること | V1 | E | Policy §3.4 |

### 3.6 sampler（Policy §3.5）

| ID | 内容 | 段階 | 基準 | 根拠 |
| --- | --- | --- | --- | --- |
| V-SMP-1 | 同じseedなら、9条件すべてで、epochごとの動画順と更新groupが同一。seedが違えば順序が異なる。presetを変えても動画順が変わらない（module構築の乱数と独立） | V1 | E | Policy §3.5、S6-2 §5.1 |
| V-SMP-2 | 各train_core動画が1 epochに1回、replacementなし。oversampling・windowの間引きなし | V1 | E | Policy §3.5 |

### 3.7 保存・resume（S6-2 §6〜§7、監査上の補正K3）

| ID | 内容 | 段階 | 基準 | 根拠 |
| --- | --- | --- | --- | --- |
| V-SR-1 | **CPUの決定的なstub**（backwardの揺らぎがない）で、epoch完了の境界で保存→読込みして続けたrunと、中断しないrunを比べる：model・optimizer・counter・履歴・`best_score`・データ順（動画順・更新group）が、次の数epochにわたって完全に一致 | V1 | E | S6-2 §6 |
| V-SR-2 | GPU（PointNeXt本体）で、epoch完了の境界の保存→読込みの直後について、(a) model・optimizer・counter・sampler・RNGの状態が保存時と完全一致、(b) 同じ入力でのforwardのlogits・lossが一致、(c) 次の1回のbackwardの勾配が、保存しなかったmodel（同じparameter）での勾配と一致（同じ初期state・同じfixtureなので、L-1を使える）。**複数回更新した後のparameterの差は、合否の項目に含めない** | V2 | (a) E、(b) F、(c) G | S6-2 §6、§38 K3 |
| V-SR-3 | resumeの拒否：(a) 構造のhash（`s519.active_sha256`）が違う、(b) **構造は同じで学習契約が違う**（例：class weight、K、lr、seed、splitのidentity）、(c) 読み戻したoptimizerの設定が学習契約と違う、(d) epoch完了の境界でないcheckpoint、のそれぞれで停止 | V1 | S | S6-2 §7、§38 K1・K2 |

### 3.8 推論・評価（R-4を含む）

| ID | 内容 | 段階 | 基準 | 根拠 |
| --- | --- | --- | --- | --- |
| V-INF-1 | 合成点群で、新しい動画単位の推論（C0）と既存の`predict_frame_windows`・`predict_h5`を比べる：window構成・点の対応・票数は完全一致、確率と最終labelは§2.1（L-a・L-b・L-c）で報告 | V2 | E・L | Policy §2「既存の集約を維持」 |
| **V-INF-2（R-4）** | 実データ（validationの少数の動画）で、V-INF-1と同じ比較を行う。既存のS5-18 checkpointを使い、C0の新しい経路と既存の経路を比べる。共有するのは、合否と差の集計値だけ | V3 | E・L | 静的監査報告§36.6 |
| V-INF-3 | C1・C2のcheckpointで、推論の経路が学習と同じ構造（preset）で動き、windowの設定（16/8/tail）がcheckpointの記録と一致しなければ停止 | V1・V2 | S | S6-2 §7 |
| V-INF-4 | 評価の指標（AP・Dice・P/R・FPR動作点・領域診断）の計算が、既存の評価器と同じ（同じ予測を入れたとき） | V1 | E（指標の値は浮動小数の再現として1e-12） | Policy §6.2 |
| V-INF-5 | 厳密な同値の規則：`p_femur = 0.5`ちょうどの点を含む合成の確率で、新しい経路の最終labelが既存の規則（`argmax`で同値ならbackground）と同じになる | V1 | E | §38 K5 |

### 3.9 容量・時間

| ID | 内容 | 段階 | 基準 | 根拠 |
| --- | --- | --- | --- | --- |
| V-CAP-1 | 本番実装で、**全9条件**について最大規模（L、K=2）の容量を測る（M-1）。**C1・位置3・4はR-3で未測定** | V2 | C | I-7 |
| V-CAP-2 | 本番実装での時間（1 windowあたり）を測る。S6-5の時間予算に使う。合成点群と実データの時間は、点の配置・規模・処理条件が異なり、点の密度の寄与は切り分けていないので、そのまま実データの値とはしない。実データでの計測を行うかは別途判断（V3、許可が必要） | V2（V3は任意） | 記録のみ | S6-5、§38.3 |

### 3.10 来歴・停止

| ID | 内容 | 段階 | 基準 | 根拠 |
| --- | --- | --- | --- | --- |
| V-PROV-1 | 要求Config・有効Config・学習契約とそれぞれのhash・初期stateのhash・初期化仕様の版・コード版・runtime版が、config.json・checkpoint・run provenanceに記録される | V1 | E | S6-2 §2.2・§6・§7.1 |
| V-STOP-1 | 構成時の検査（I-9）・小window・非有限値・Configの不整合・初期artifactの不一致・resumeの拒否条件で、指定したerror codeで停止する | V1 | S | S6-2 §8 |

---

## 4. 段階と進め方【提案】

| 段階 | 実施する項目 | 必要な許可 | 次へ進む条件 |
| --- | --- | --- | --- |
| V0 静的 | 本番実装のコードを、S6-2・本原案・Policyと照合（総括管理側の監査） | なし | 監査で実行を阻む指摘がない |
| V1 CPU合成 | V-CFG・V-KEY-1・V-KEY-2（合成artifact）・V-INIT-1a〜3・V-ADP-2（shape）・V-ADP-4（停止）・V-GRAD-5・V-VID-1〜5（stub）・V-LOSS・V-SMP・V-SR-1・V-SR-3・V-INF-3〜5・V-PROV・V-STOP | 実機でのCPU実行（R-3の自己検査と同じ形） | 全項目が合格 |
| V2 GPU合成 | V-INIT-4・V-ADP-1〜5・V-GRAD-1〜5・V-VID-1・3・4・V-SR-2・V-INF-1・V-CAP-1・2 | GPUの使用（合成点群、データは読まない） | 全項目が合格（V-CAP-1は全9条件で`margin_effective ≥ M_safe`。V-INF-1のL-cはneeds_review扱い） |
| V3 限定実データ | V-KEY-2（実際の初期artifact）、V-INF-2（R-4）、必要ならV-CAP-2の実データ版 | 初期artifact・既存checkpoint・validationのH5の読取り（集計値だけを共有。internal_testの封印と、共有出力の範囲は従来どおり） | 合格したら、S6-5・S6-6の確定とあわせて、学習（27 run）の開始を判断する |

- 1つの段階で不合格・判定不能があれば、次の段階へ進まない。基準を変える場合は、本原案の別版として理由を付けて再判断する（結果を見てから閾値を変えて合格にしない）。
- V1・V2は、R-3のharnessと同じ作り（1プロセス1検証、invocationの記録、行のschema、要約の別ファイル、`not_run`、CPU自己検査）にすると、結果の扱いを再利用できる【S4-4】。
- 学習（27 run）の開始は、V3まで合格し、S6-5・S6-6が確定した後の別の判断である。

---

## 5. B1〜B4・R-4・I-7の未測定範囲との対応

| 元の課題 | 本原案の項目 |
| --- | --- |
| B1（M=0の動画の訪問） | V-VID-2 |
| B2（小window） | V-ADP-4 |
| B3（勾配の条件：zero-init前後、3経路） | V-GRAD-1・2・3 |
| B4（動画の分離、loss・更新の境界） | V-VID-1、V-LOSS-1〜4 |
| R-4（C0の旧推論とのparity） | V-INF-2 |
| I-7の未測定範囲（C1・位置3・4） | V-GRAD-4、V-CAP-1、V-ADP-3 |

---

## 6. 監査上の補正（本版で反映済み）

| 指摘（報告書§38） | 反映した箇所 |
| --- | --- |
| K1：resumeの学習契約の照合 | V-SR-3(b)(c)、V-PROV-1 |
| K2：resumeの境界 | §1（epoch完了の境界だけ）、V-SR-1・2・3(d) |
| K3：L-1を更新後のparameter差へ流用しない | §0・§1・§2（Gの適用範囲）、V-SR-1（CPUの決定的なstubで継続の完全一致）、V-SR-2（復元直後の状態・forward・次のbackwardに限定し、複数回更新後のparameter差を合否から外した） |
| K4：seedによる差の対象の限定 | V-INIT-1a・1b・1c |
| K5：最終labelの例外を完全一致と区別 | §2.1（L-a・L-b・L-c、L-cは暫定needs_review）、V-INF-1・2、V-INF-5（厳密な同値の規則を別に検査） |
| K6：コピー省略が必ず負例になるわけではない | V-ADP-3（リストの所有・寿命を定めた負例、正常な対照、inconclusive）、V-ADP-5（位置4のsourceの取り違え、候補） |
| §38.3：Z基準の範囲、V-INIT-3、V-LOSS-1の参照normが0の扱い、時間と密度の表現 | §2（Z）、V-GRAD-1、V-INIT-3、V-LOSS-1、V-CAP-2 |

---

## 7. ユーザーが決める選択肢

| ID | 事項 | 提案 |
| --- | --- | --- |
| S4-1 | forwardの許容差 | logits ≤ 1e-5（絶対）、loss ≤ 1e-6（相対）、集約後の確率 ≤ 1e-5（絶対）。R-3と同じ値 |
| S4-2 | 最終labelの閾値付近だけの不一致（L-c）の扱い | 本版では暫定的にneeds_reviewとする。合格の例外とするかは選択肢：(i) needs_reviewのまま毎回判断する、(ii) §2.1のL-cの条件（両経路の`p_femur`が`[0.5 ± 1e-5]`、L-aが成立、有限、件数を報告）をすべて満たす場合に限り合格の例外とする。どちらでも、「label完全一致」とは呼ばない |
| S4-3 | V-LOSS-1の基準 | CPUのfloat64で相対差 ≤ 1e-12（参照normが0なら比較側も厳密に0） |
| S4-4 | V1・V2の作り | R-3 harnessの結果の管理（invocation・schema・要約・`not_run`・自己検査）を再利用する |
| S4-5 | 実データでの時間の計測（V-CAP-2のV3版） | S6-5の判断に合わせて決める（現時点では必須としない） |
| S4-6 | 複数回更新した後のparameterの差を検証項目に加えるか | 本版では合否の項目に含めない（V-SR-2）。加える場合は、更新差のための尺度・参照の反復・許容差を、L-1とは別に事前に定める必要がある |

---

## 8. 変更履歴

| 版 | 日付 | 変更 |
| --- | --- | --- |
| 1 | 2026-10-18 | 初版（39項目） |
| 2 | 2026-10-18 | 報告書§38を反映（§6の表）。V-INIT-1を1a・1b・1cに分割、V-ADP-5（候補）とV-INF-5を追加して43項目。S4-6を追加。監査上の補正（§6）とユーザーが決める選択肢（§7）を分けた |
