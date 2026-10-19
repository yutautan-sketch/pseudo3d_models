# Stage 5 / S5-19-0 調査管理記録：同一動画のwindow間context再検討

| 項目 | 内容 |
| --- | --- |
| 担当チャット名 | **S5-19-0：window間contextの実装前調査**（管理上の仮称。チャットUI上の正式名称は未確認） |
| 作成日 | 2026-10-09（JST） |
| 最終更新日 | 2026-10-18（JST） |
| 文書版 | v1.74（補正後の軽い再監査、総括report/実装引継ぎ作成、Step1〜6の設計完了） |
| 状態 | **Step1〜6の実装前調査・仕様策定を完了**。A-01〜A-06補正後の軽い再監査で重大な文書不整合なし。総括report・実装引継ぎ・36セグメント予定表を作成済み、未送信・未受入（§9.40）。R-1〜R-3は既存限定検証。本番実装・全9条件V1〜V3/R-4・27run・実資源/性能評価は未実施。現行正本Policy、管理v1.74、詳細S6-4=5/S6-5=3/S6-6=4 |
| 対象 | Stage 5 / S5-19-0（S5-19実装前の調査・仕様提案） |
| 上位管理 | S5-16〜S5-20総括管理チャット |
| 直接の依頼書 | `stage5_s5_19_0_research_handoff.md`（2026-10-08、版1）および当該調査チャットへの依頼テキスト |
| 依頼書作成時HEAD | `6cb39dc`（**受領時HEADとは区別する**） |
| ユーザー申告の受領時HEAD | `6cb39dc3ae2dd09818052003ada578c9dae10db5`（2026-10-09受領。ZIPとのgit一致は未検証） |
| 最終報告書 | `stage5_s5_19_0_report_to_policy_chat.md`版1、作成済み・未送信・未受入。実装引継ぎ`stage5_s5_19_implementation_handoff.md`版1を併作 |
| 本書の位置づけ | **進行・証拠・判断／変更の管理台帳**。現在の確定方針の正本は新規`stage5_s5_19_policy.md`。本書・最終報告書・将来の承認済み実装管理書と区別する |

> **現時点の記録状態**：依頼テキスト・handoffを確認済み。`S5-19-0_shareFiles_2610091552.zip`の選定ソースと実機commit固定のOpenPoints公開実装から、入力→encoder/decoder→head→集約、特徴取得、転移key、正規化によるwindow内依存を静的監査した。2026-10-09のv0.6で**annotation由来`valid_mask`をcontext tokenの存在maskへ流用しない**という重要な契約を追加。2026-10-11のv0.7でS5-18固定launcher／CEの勾配正規化、非空windowの整合、およびshape付き統合フローを補足。2026-10-11に文書ZIPから全体管理記録・S5-18管理書・S5-18全体報告書を直接確認し、上位決定・確定baselineと既存コード監査の整合を§4.12に記録した。さらにS5-16指定節、S5-17全体報告、S5-18詳細報告15.12〜15.17を確認して§4.13で**Step 1の静的監査を完了**した。評価レポート9.8〜9.14に加え、S5-14原報告、S5-15詳細の8.12.13〜8.12.21と**後続訂正8.14**、S5-17/S5-18確定報告を照合し、Step 2の観測と反証可能な仮説を§5.4〜5.6で整理・完了した。実機parity・VRAM・実効受容野の計測は今回の禁止範囲であり、静的監査の完了に含めない。 2026-10-11に公開一次論文・公式実装の初回Web調査を実施し、Deep Sets/PPFNet/Set Transformer/Attention MIL/FiLM/時空間点群等を§6に整理。**C0/C1/C2の根拠と未検証範囲は分離した。原論文技術節・公式コードの追加精査を§6.6〜6.7に記録し、Step 3の文献比較を完了した（実装・学習は未承認）。**

---

## 0. 本書の使い方と記録規則

**確定仕様の正本との役割分担（2026-10-11決定）**：`stage5_s5_19_policy.md`には現時点で確定したS5-19の方針だけを記載し、方針更新時には本文全体を置換・再記述する。方針書側には決定日・最終更新日等のメタ情報のみを設け、修正履歴／修正理由は**本管理書の§10・§13へ追記する**。管理書内の古い【提案・未承認】という表記は、当該時点の履歴として残す。最新の採用状態は方針書と本書§7.5.11／M-021を参照する。

1. 各段階の開始時に当該節の**着手日・対象・参照資料**を記入し、終了時に**完了日・確認結果・残課題**を追記する。
2. 調査段階を完了した場合のみ、§3の**対応するチェックボックス**を `[x]` に変更する。着手済み・一部完了ではチェックしない。
3. 記述ごとに可能な限り **【文書確認】【コード確認】【論文確認】【既存実測】【推定】【仮説】【提案】【未確認】** を区別する。出典・参照節・commit・確認日を残す。
4. 過去のprototype、旧handoff、後続の確定情報に齟齬がある場合、**全体管理記録と承認済み管理書を優先**し、矛盾を§11に明記する。古い値を暗黙に復活させない。
5. 判断や方針が変わった場合、以前の記録を無言で消さず、§10の**決定・変更履歴**に変更理由と根拠を記す。
6. 完了欄に「未確認」「次段階に必要」等を残してよい。ただし、その理由と解消条件を書く。**未確定事項があること自体を隠さない。**
7. 本書の完成や提案の提示はS5-19の実装・学習の承認ではない。実装仕様確定は管理チャット・ユーザーによる後続判断とする。

## 1. 目的・問題設定・基本方針（維持すべき理解）

> **【v1.74現行状態】**：§9.40／M-100で補正後の軽い再監査と総括report/実装引継ぎの作成を記録。Step1〜6は設計として完了。文書未送信・未受入、実装/検証/学習の完了・開始承認ではない。旧未決/進行中は履歴として保持する。

> **【v1.73現行状態】**：監査A-01〜A-06をユーザー指示で補正（§9.39／M-099）。backbone継承値と構造hash、2列argmaxを明記し、参照・現行リスクを整理。sourcesのPolicy/本管理書を同期した。過去archiveと返却ZIPは履歴で現行正本ではない。新規実装・検証・学習は未実施。

> **【v1.72整合監査】**：§9.38／M-098にsourcesと最新採用版の照合を記録した。主方針と既存結果は整合、版同期・backbone設定/hash・label規則・参照等A-01〜A-06の補正が必要。補正前のPolicyは変更せず、Step6最終文書化は継続する。

> **【v1.71現行判断】**：E6-1〜E6-8をユーザーが採用（§9.37／M-097、Policy §7.5）。実装/検証の依存順、固定arm/seed順、正式初期9epochとresume、保存完了manifest、技術修正、R-4選定、完了区分を確定。全体最終整合・総括reportは後続で、Step6全体はまだ進行中。

> **【v1.69現行判断】**：S5-1〜S5-7をユーザーが採用（§9.35／M-095、Policy §7.4）。GPU1枚/1run、num_workers=0、正式run先行9epochによる計測、残時間25%予備、全540checkpoint・指標保持と予測選択保存、RAM/disk目安、停止・M-3再検討条件を確定。実測値・利用可能枠は未確認で、実行許可とは区別する。

> **【v1.67現行判断】**：S4-1〜S4-7を採用（§9.33／M-093、Policy §7.3）。S6-4の仕様判断完了、検証は未実行。閾値近傍label不一致はneeds_review、位置4の取得元負例は必須。結果管理は同梱references/r3の実例と検証仕様版4 §7.3を参照する。

> **【v1.65現行判断】**：S6-2の6項目をユーザーが採用した（§9.31／M-091、Policy §7.2）。初回preset固定、専用module乱数、使用moduleのみ生成、厳密読込み、epoch完了境界のresumeを確定。変更可能設定は出力先・ログ表示だけ、num_workersは固定。S6-4原案の採用や新規実行の承認ではない。

> **【v1.61現行判断への案内】**：§9.30で、I-7をM-1に確定した（報告書§34）。初回は全9条件・全学習動画で、C0は入力→logitsの全経路、C1・C2は区間Aのcheckpointを使う。区間Bは含めない。R-3で直接測ったのはC0とC2の位置1・2で、C1・位置3・4は最終実装で確かめる。M-3は将来の検討事項。S6-5で時間予算を見積もり直す。

> **【v1.60時点の案内（履歴）】**：§9.29にR-3の2回目の結果を記録した。checkpointなしでは最大規模の動画で容量が足りず、区間A（またはA＋B）なら全条件で十分な余裕があり、勾配もT以内で一致した。I-7の案M-1〜M-4を報告書§33.6に示した（推奨M-1：区間Aを共通で採用、未採用）。

> **【v1.59時点の案内（履歴）】**：報告書§32で改修後のコードが確認され、実機のCPU自己検査（55件）と、その合格を条件とする新しいrunでのR-3の再実行が承認された。自己検査にFAIL・例外・件数の不一致があれば、GPUへ進まない。

> **【v1.58時点の案内（履歴）】**：§9.28で、報告書§30のJ1（G-negの正常な対照に、同じrunのP2のTを照合のうえ引き継ぐ）、J2（G-noise・G-sens(b)の判定の明示）、J3（1回目の解釈の限定）を反映し、harnessを改修した。コード監査待ち。

> **【v1.57時点の案内（履歴）】**：§9.27でL-1を採用した。G-noiseを3回にし、G-ckptの全体の基準を`T = min(2e-4, max(1e-5, 2×noise_total))`へ、G-sens(b)を1e-3へ変更（計画版6、Policy §1）。他の基準は変えない。1回目の結果は合格と読み替えない。総括管理側の再確認待ちで、harnessは未修正。

> **【v1.56時点の案内（履歴）】**：§9.26にR-3の1回目の結果を記録した。backwardのfloat atomicAddによる勾配の揺らぎ（全体で約5e-5）が、事前に固定した基準1e-5を超え、checkpointの一致を判定できなかった。基準の変更は計画の別版で行う必要があり（K-5）、案L-1〜L-3を報告書§28.4に示した（推奨L-1、未採用）。

> **【v1.55時点の案内（履歴）】**：報告書§27で、H1・H2の修正とCPU自己検査が受け入れられ、計画版5に基づくR-3の実行が承認された（GPU動作の合格、checkpointの採用、全9条件の成立、R-4・本番実装・学習の承認ではない）。結果は未受領。

> **【v1.54時点の案内（履歴）】**：§9.25に、実機でのCPU自己検査の結果（全33ケースpass、exit=0）を記録した。総括管理側の確認を経て、R-3（GPU計測）を実行する段階。

> **【v1.53時点の案内（履歴）】**：§9.24で、再監査（報告書§24）のH1（`not_run`行のcheck）とH2（setup中のOOMとhash）、§24.4の文書・schemaの補正を反映した（計画版5）。次は実機でのCPU自己検査（`R3_SELFTEST=1`）と、その結果の再確認。R-3は未実行。

> **【v1.52時点の案内（履歴）】**：§9.23で、harness実行前監査（報告書§22）のG1〜G4を反映した。invocationの記録と終了コードの整合、非有限値のerror化、G-negを区間Bだけのcheckpointへ、結果行のschema検査、CPUの自己検査。再監査→自己検査→R-3の順に進む。

> **【v1.51時点の案内（履歴）】**：§9.22でR-3の計測専用harnessを実装した（構文検査のみ）。harnessの監査を受けてから、ユーザーが実機でR-3を実行する。

> **【v1.50時点の案内（履歴）】**：§9.21で、再監査（報告書§19）のF1〜F3を計画へ反映した（版3）。再監査の結論により、計測専用harness（`Stage5/checks/dummy/`の3ファイル）の実装へ進める。R-3の実行は、harnessの監査後。

> **【v1.49時点の案内（履歴）】**：§9.20でK-1〜K-5を、管理側の推奨どおり採用した（Policy §1のR-3の項）。R-3計画（版2）は再監査待ち。harnessは未実装、R-3は未実行。

> **【v1.48時点の案内（履歴）】**：§9.19で総括管理側の監査（報告書§14・§16）に対応した。R-1・R-2の結果JSONを専用ファイルに保全した（R-1はhashの一致で原本と同一であることを確認）。R-2の解釈を訂正した（§9.17）。R-3計画を版2へ改訂した。K-1〜K-5はユーザーの採用判断待ち。

> **【v1.47時点の案内（履歴）】**：§9.18でR-3の計測計画を作成した。合成点群、3規模、C0・位置1・位置2×checkpointなし／A／A＋B、較正、勾配一致の検査を含む。判断依頼K-1〜K-5がある。計画の監査→harnessの実装→harnessの監査→実行の順に進む。

> **【v1.46時点の案内（履歴）】**：§9.17にR-2の結果を記録した（`status=ok`）。コード版は監査時と一致した。torch 2.7.1+cu128。RTX 5090の総メモリは31.35 GiB。実行時の拡張binaryはrepository buildと同一。checkpointの`use_reentrant`の既定値は`None`なので、R-3では`False`を明示する。次はR-3の計測計画。

> **【v1.45時点の案内（履歴）】**：`stage5_s5_19_policy.md`（2026-10-17更新）を優先する。§9.16でJ-1〜J-3を採用した。`N_w<768`はcustom opの前に停止する（I-4）。checkpointの計測区間A／Bを定義した（I-7）。R-2→R-3の順で検証することを承認した（Policy §1）。R-2のスクリプトは準備済みで未実行。checkpointの採否はR-3の後に判断する。

> **【v1.44時点の案内（履歴）】**：§9.15にR-1の結果を記録した。train_core 144動画／630 window、validation 18／87で、S5-18の記録と一致。M=0・小window（N_w<768）は0件。Σ_w N_wの最大は2,465,875点（M_v=15）で、checkpointなしの理論保存量は約27〜28 GiB（保証ではない）。J-1〜J-3が判断待ち。

> **【v1.43時点の案内（履歴）】**：報告書§11（第3監査）で、C1・C2の解消とR-1の実行準備の受け入れが確認された。R-1は報告書§8.2の手順で実行し、`exit=0`・`status=ok`・`usable_for_resource_planning=true`の場合だけを結果として受け入れる。結果は未受領。

> **【v1.42時点の案内（履歴）】**：§9.14で、第2監査（報告書§9）の残件C1（R-1のpins pathを明示的に固定）とC2（provenanceの失敗を固定エラーで扱う）に対応した。依頼書は版2.1とした。R-1は最終確認待ちで未実行。

> **【v1.41時点の案内（履歴）】**：§9.13で、静的監査報告§7（総括管理側の第1監査）の指摘A1〜A4・文書同期に対応し、B1〜B4の対応方針を記録した。Policy §1にR-1の限定許可、§7.1のI-4・I-5に境界の補足を加えた。R-1は再確認待ちで未実行。

> **【v1.40時点の案内（履歴）】**：`stage5_s5_19_policy.md`（2026-10-16更新）を優先する。§9.11で静的監査報告`stage5_s5_19_0_shared_backbone_static_audit_report.md`を受領し、§9.12でS6-1のI-1〜I-9をユーザーが採用した（Policy §7.1）。R-1は集計値だけの実行が許可済みで、未実行。Checkpointの有効化、`N_w<768`の扱い、S6-2〜S6-6は未決。実装・テスト・GPU・学習は未着手。

> **【v1.39時点の案内（履歴）】**：同梱`stage5_s5_19_policy.md`（2026-10-13確定版）と§9.7を優先。逐次基準を維持、§9.9の公式samplingは新採用ではない。§9.10で既存ZIP既読・S5-19-0文書未読のCodexチャット向け依頼を更新。依頼書・Policy・本管理書を同梱し既存ZIPは再添付しない。未送信、Policy内容変更なし。Step6進行中、実装・実測なし。

### 1.1 目的

**PointNeXt-Sが各window内部ですでに保持するcontextを把握し、同一動画のwindow間で「何の情報」を「どの粒度」で「モデル内のどの位置へ」「どの計算・メモリコストで」共有するのが合理的かを決めるための材料を作る。**

最初からSelf-Attention採用を前提としない。必要なら**contextを追加しない**という結論も許容する。今回の対象は既存segmentation taskのcontext拡張であり、task・head・geometry output自体の再設計はS5-20に委ねる。

### 1.2 現行処理（依頼書に基づく概念図、実コード照合前）

```text
同一動画のpseudo-3D point cloud
    └─ frame_order基準の16-frame overlap window分割
          ├─ Window 1 → PointNeXt-S独立forward → point prediction 1 ─┐
          ├─ Window 2 → PointNeXt-S独立forward → point prediction 2 ─┤
          └─ Window M → PointNeXt-S独立forward → point prediction M ─┘
                                        ↓
              元point_indicesに基づくoverlap確率mean aggregation
                                        ↓
                              最終point-wise prediction
```

- 【文書確認】**predictionの後段集約**と**forward中のfeature共有**は別物。gradient accumulationもwindow間feature共有ではない。
- 【文書確認】S5-19の対象は、**同一動画内**のwindow間context。異なる動画間・任意batch間の状態共有は対象外。
- 【未確認】stem / encoder / decoder / headの実コード上のshape・点対応・window内受容範囲は§4の監査で確定する。

### 1.3 改善を期待する失敗像（いずれもcontextの効果は未検証）

- 頭蓋骨・足・腹部輪郭などの**structured FP**を他windowの情報で区別できる可能性。
- 一部windowで不明瞭な大腿骨による**FN**を他windowの特徴で補える可能性。
- overlap pointの**window間prediction disagreement**を減らす可能性。

ただし、既存所見で「特定の時間区間だけ大腿骨を見失う」は強く支持されていない。disagreementが減っても**誤予測に一貫している**可能性がある。撮影条件・位置・輝度を使った**video-level shortcut**とtrain–validation gapの拡大に注意する。

### 1.4 現在の確定事項と未確定事項

| 区分 | 内容 | 状態・根拠 |
| --- | --- | --- |
| S5-17 | geometry evaluatorおよびframe断面幾何診断が完了・close | 【文書確認】handoff |
| S5-18 | weighted CEとCE＋positive soft Diceの比較は完了。総合採用基準未達で`keep_ce` | 【文書確認】handoff、D-043（原本は後日照合） |
| 開始時base loss | `cross_entropy` | 【文書確認】handoff、D-043（原本は後日照合） |
| 既存集計 | train_core 144動画に630 window、平均約4.38 window/video | 【文書確認】既存集計の引用。最大window数は未確認 |
| 旧context案 | 1 token/window、64次元、mean/attention、1層4-head、FiLM等 | **【旧提案】未承認・未確定** |
| S5-19の実装・実験条件 | 構造、VRAM対策、sampler、update数、epoch、採否閾値 | **【未確定】本調査の対象** |

**解釈上の禁止事項**：S5-18の`keep_ce`を「lossでは解決できない」や「context不足が原因」と読み替えない。一般的なpoint cloudベンチマーク上の改善を、本データでの効果の証拠と扱わない。

## 2. 調査の範囲・参照優先順位・作業禁止事項

### 2.1 資料の確認優先順位

1. `stage5_revision_management_record.md`：0〜3章、S5-17/S5-18、6章、D-036・D-038〜D-043。
2. S5-18：`stage5_s5_18_summary_report.md`、`stage5_s5_18_implementation_management.md`、`stage5_s5_18_report_to_policy_chat.md`（特に15.12〜15.17）、共有済み集計。
3. `stage5_s5_16_implementation_handoff.md`：2、4.2、6.3、8.1.2、10.0、10.3、11、12.3章。10.3のcontext構成は**旧prototype**。
4. `stage5_s5_17_summary_report.md`。
5. `stage5_pointnext_s_training_evaluation_report.md`、`FILES.md`、`data_construct.md`、プロジェクトの`CLAUDE.md`等。
6. 現行Stage 5ソースおよび依存OpenPoints / PointNeXt実装（共有後）。
7. 関連研究の**公開一次資料**（原論文・公式実装）。

**正本の優先関係**：全体管理記録・承認済み管理書 ＞ 後続の確定報告 ＞ 旧handoff・prototype。具体的に未読の資料は「未確認」として扱う。

### 2.2 守るべき研究境界

- train_core 144、validation 18、sanity 3（train_core内）。**internal_test 18はS5-20cまで封印**。
- split・pin・teacher期待値を再生成しない。class weight `[0.06023312732577324, 1.9397668838500977]` とPointNeXt-S＋GroupNorm8は現行条件として引き継ぎ、詳細を後日コード・管理書で照合する。
- 180動画に臨床実測FLはなく、`femur_traj_len`は臨床FLではない。pseudo-3Dのsweep方向を骨長軸や正確な物理位置とみなさない。DualTrack由来の歪みに留意する。
- 動画数を独立患者数と混同しない。同一検査の複数ファイルを別単位とする限界（D-041）を保持する。
- privateな動画identity、alias、ローカルパス、個別データ等を共有文書や外部検索に持ち込まない。

### 2.3 S5-19-0で許可／禁止する作業

| 許可 | 禁止（後続の別途承認が必要） |
| --- | --- |
| 共有リポジトリの文書・コードの**読取り** | model・trainer・Dataset等のコード変更 |
| 既存共有済み結果の照合 | テスト、ベンチマーク、新規データ集計 |
| 公開論文・公式実装の閲覧 | 実機H5・checkpoint・private成果物の読取り |
| 仕様案、計算量推定、実装・検証計画の作成 | GPU preflight、学習、再推論、internal_testアクセス |
| Markdown管理書・最終報告書の作成 | ユーザー承認のない実行・コミット |

---

## 3. 六段階の調査進捗チェックリスト

> **チェック基準**：該当する§4〜§9の記録欄に根拠と主要結果を記入し、完了条件を満たした段階でのみチェックする。資料が未共有の場合は保留する。

- [x] **Step 1：現行Stage 5 / PointNeXt-Sコード監査**（§4）— 入力からaggregationまでの処理図、shape、点対応、特徴取得位置、既存contextと初期重み転移を確認。
- [x] **Step 2：既存失敗像とcontext仮説の照合**（§5）— 観測事実／仮説／改善条件／反証条件を区別した対応表を作成。
- [x] **Step 3：関連一次文献・公式実装の調査**（§6）— 複数の主要手法を根拠と制約つきで比較。
- [x] **Step 4：候補architecture・挿入位置の仕様化**（§7）— §7.23／7.24でConfig契約採用と初回9条件の文書整合確認を完了。実装数値・interface具体化・実機検証はStep 6。
- [x] **Step 5：公平な比較契約・評価／採否基準の設計**（§8）— §8.21／8.22で④採用と①〜④の最終文書整合を確認。学習・初期化・27run、指標／数値・例外／選択を確定。実装・評価実行なし。
- [x] **Step 6：実装境界・parity／synthetic test・資源検証計画**（§9）— 2026-10-18、仕様策定として完了（§9.40）。S6-1〜S6-6の契約、A-01〜A-06補正、軽い再監査、総括report/実装引継ぎを用意。本番実装/検証/GPU成立・正式学習は後続。

**段階管理**：Step 1 → 2 → 3 → 4 → 5 → 6を基本順序とする。Step 2・3の独立して調べられる事項は並行してよいが、**Step 4の提案の確定**はStep 1のコード確認結果を反映してから行う。

---

## 4. Step 1：現行Stage 5 / PointNeXt-Sコード監査【結果記録欄】

### 4.1 記録メタ情報

| 項目 | 記入欄 |
| --- | --- |
| 状態 | **完了（静的監査のみ）**：コード監査・shape付き統合図と、全体管理記録／S5-18承認管理書・全体報告書／S5-16指定節／S5-17全体報告／S5-18詳細報告15.12〜15.17の照合を実施（§4.8〜§4.13）。実測・parityは別段階に留保 |
| 着手日／完了日 | 2026-10-09（JST） / 2026-10-11（JST）【静的監査】 |
| 記録者・記録日時 | S5-19-0調査チャット / 最終追記2026-10-11（JST） |
| 監査対象commit / HEAD | ユーザー申告：`6cb39dc3ae2dd09818052003ada578c9dae10db5`。ZIPに.git情報なし、内容一致のGit検証はしていない |
| 確認した共有物 | `S5-19-0_shareFiles_2610091552.zip`（`Stage5/`以下を正本に使用。旧ZIPは履歴のみ） |
| 確認方法 | **ソースコード静的読取りのみ**。import・テスト・benchmark・学習・private H5/checkpoint読取りなし |
| 参照文書 | `stage5_s5_19_0_research_handoff.md`、依頼テキスト、§4.12の上位3文書、S5-16方針書の指定節、S5-17全体報告、S5-18詳細報告15.12〜15.17（§4.13） |
| 根拠区分 | 以下のソース行番号はすべて【コード確認】、予想される影響は【懸念・未確認】と区別 |
| 未確認点・次の確認事項 | feature adapter・転移は§4.9、受容範囲とmaskは§4.10、launcher・CE勾配正規化と統合図は§4.11、上位仕様との照合は§4.12〜§4.13に記録。数値parity・padding影響・実効受容野・VRAM、実機OpenPointsの未コミット差分確認はS5-19-0で実行しないため後続検証計画に留保 |

### 4.2 監査項目と進捗

- [x] 共有10ファイルの存在と階層確認。
- [x] Stage 5側のDataset→window→collate→Wrapper→training / evaluation→aggregationの**コード上の接続**確認。
- [x] 入力テンソル、window対応index、mask、主要パラメータ、現行forwardの境界確認。
- [x] OpenPoints内部のstem/SA/encoder/FP/decoder/head：**shape・点対応・空間的受容範囲の構造的評価・GNによるwindow統計**を静的確認（§4.8、§4.10）。※実データ上の実効受容野は未実測、後続計画へ留保。
- [x] **静的コード上**のhead直前・bottleneck・中間decoder特徴の取得可否、OpenPoints本体を変えないadapterの境界を確認（§4.9）。※数値parity・中間融合の実装成立性は次段階で検証。
- [x] 正規化・loss・初期重みpartial-transferの依存実装と上位管理原本の照合（**静的コード監査と全体管理・S5-16・S5-17・S5-18確定判断との照合を完了〔§4.12〜§4.13〕**。数値試験、実機差分確認、private checkpointの読取りは行わない）。
- [x] 現行のDataset→encoder/decoder→lossまたはprediction aggregationについて、**コード根拠付き統合処理図を完成**（§4.11）。実機parityを意味しない。

### 4.3 確認済みStage 5の処理図（v0.2時点の監査スナップショット。内部は§4.8参照）

```text
動画のH5由来疑似3D点群  P_all:[N_all,3]、frame_order:[N_all]
  ├─ 有効label policy適用（具体処理は依存関数未確認）
  ├─ 全動画の座標をnormalize_xyz（式は未確認）
  ├─ [学習時のみ選択可能] 全動画に同一角度のrotation
  ├─ features_all:[N_all,C]（既定: intensity, confidence; C=2）
  └─ frame_orderの数値区間でoverlap window作成
       └─ 各windowの元point_indices I_w を取得（overlap時、全該当点）
            ├─ P_w:[N_w,3], F_w:[N_w,C], labels/valid_mask:[N_w]
            ├─ [train] 各windowを独立sampleとしてDataLoaderに投入
            │    └─ padding: P,F→Nmax; label=-1; valid=False; indices=-1
            │         └─ PointNeXt Wrapper → OpenPoints入力
            │                pos:[B,Nmax,3]; x:[B,C,Nmax]
            │                [OpenPoints BaseSeg内部 未監査]
            │                   encoder/stem → SA → bottleneck → FP → head
            │                logits:[B,Nmax,K]（K=2の構成を想定）
            │                   ├─ CE等 loss → backward → accumulator正規化→AdamW
            │                   └─ validation確率は元point indexで集約
            └─ [evaluate] 動画ごとにwindow順で1windowずつforward
                 └─ pos:[1,N_w,3], x:[1,C,N_w]
                      → logits:[1,N_w,2] → softmax(float32)
                      → 元point indexごとにfloat64で加算・vote加算
                      → 平均→float32→argmax（同点は背景class 0）
```

※この図はv0.2時点の監査履歴として保持する。OpenPoints内部のコード確認と導出shapeは§4.8に追加した。実機でのGPU forward測定値ではない。

### 4.4 コードで確認した仕様（一次監査）

| 項目 | 確認結果 | 根拠（ZIP内の相対ファイル・行） | 留保 |
| --- | --- | --- | --- |
| Base interface | `points:[B,N,3]`,`features:[B,N,C]`→`logits:[B,N,K]` | `stage5/models/base_segmentor.py:19-28` | 内部中間特徴はinterfaceに含まれない |
| OpenPointsへ渡す入力 | `pos=points`、`x=features.transpose(1,2)`。`valid_mask`は渡されない | `stage5/models/pointnext_s_segmentor.py:167-205` | paddingがgrouping/SAへ与える影響は未確認 |
| モデルconfig | `BaseSeg` + `PointNextEncoder` + `Stage5PointNextDecoder` + `SegHead` | 同`:63-109,142-165` | 実行引数でデフォルトを上書きし得る |
| encoder設定の既定値 | blocks `[1,1,1,1,1]`、strides `[1,4,4,4,4]`、width `32`、expansion `4`、SA layers `2`、radius `0.1`、nsample `16`、`dp_fj` / `max` | 同`:48-92` | 層の具体shape・挙動はOpenPoints未読 |
| decoder patch | OpenPointsのDecoderをサブクラス化しFPへ`norm_args`/`act_args`を渡す。OpenPoints原本は編集しない | `stage5/models/pointnext_decoder_patch.py:6-64` | feature取得用patchではない |
| default features | `intensity`（uint8正規化呼出）と`confidence`（float32）計2ch | `stage5/datasets/pseudo3d_pointcloud_dataset.py:35-43,304-324` | 正規化式は依存コード未読 |
| window indexing | 1windowを1sampleとして登録。overlapモードはframe-order区間に属する全点を選択し、固定点数samplingしない | 同`:271-302,343-368`; `train_stage5.py:352-380` | 点数N_wは可変 |
| window境界 | `start=min(frame_order)+k*stride`、`end=min(start+size-1,max(frame_order))`、tailは設定依存 | `stage5/utils/frame_windows.py:15-71` | frame欠番があれば実観測frame数≠区間長 |
| 元点対応 | `point_indices`は元動画の配列index。`meta.h5_index/window_id/num_source_points`も保持 | `stage5/datasets/pseudo3d_pointcloud_dataset.py:388-410` | global IDはDataset内h5 indexに依存 |
| 座標正規化の粒度 | `normalize_xyz(points)`は**全動画に対しwindow選択の前**に実行。augmentationも全動画単位で共通角度を使う | 同`:369-389` | 全動画共通座標参照を持つがforward中の特徴共有ではない |
| padding | 可変NをNmaxへ0 padding; label/index=-1、valid=False | `stage5/datasets/collate.py:26-57` | PointNeXt内部へmaskを渡さない点に注意 |
| train batch | `shuffle=True`でwindowを通常のDataLoaderに供給。動画ごとのwindow一括forwardはしない | `train_stage5.py:383-400,1403-1418` | S5-19のC0でもsampler変更効果の分離が必要 |
| gradient accumulation | microbatchごとに`model(batch)`→`loss_sum.backward()`、update時にnormalizerでgradientを割る | `train_stage5.py:632-747` | window間feature共有は生じない。normalizer定義はloss実装待ち |
| eval | `predict_h5()`が1windowごとにforwardし、softmaxを元pointへ加算 | `evaluate_stage5.py:275-348` | 評価用`infer_stage5.build_features`は未読 |
| aggregation | 元pointの確率をfloat64 sum/vote後float32化してargmax。未被覆点はエラー | `evaluate_stage5.py:303-348`; `stage5/training/val_aggregation.py:36-94` | training validationと評価は別実装でparity確認予定 |
| S5-18のwindow条件 | `evaluate_stage5.py`のS5-18契約は`(size,stride,tail)=(16,8,True)` | `evaluate_stage5.py:48,445-462` | **trainのCLI既定値は12/6**（`train_stage5.py:1790-1799`）。実run引数はlauncher/管理書で確認 |
| checkpoint | Stage 5モデルへ`load_state_dict(strict=...)`を呼ぶ | `stage5/models/model_factory.py:27-78` | S3DIS partial-transferの具体的key契約とcheckpointの中身は未確認・private読取禁止 |

### 4.5 旧S5-16 prototypeとの差、確定できない事項

- 【コード確認】現行`PointNeXtSSegmentor.forward()`が返すのは`logits`のみで、decoder最終featureは公開しない（`pointnext_s_segmentor.py:200-205`）。
- 【コード確認】`Stage5PointNextDecoder` patchの目的はGroupNorm等のnorm引数転送であり、context用の中間特徴取り出しではない（`pointnext_decoder_patch.py:6-64`）。
- 【コード確認】`pointnext_s()`は共通kwargs由来の`use_global_context`を**捨てる**（`pointnext_s_segmentor.py:241-244`）。このフラグをPointNeXt-S固有のvideo contextの有無と解釈しない。
- 【未確認】encoder bottleneck / FP後のshape、decoder最終出力を外部adapterだけで取得する手段、OpenPoints内部がwindow内でどの程度globalなcontextを形成しているか。
- 【未確認】padding点のOpenPoints SA/groupingへの影響、S3DISの事前学習keyとGroupNorm8転移、実行時の固定引数/normalizer。
- 【設計上の懸念】全動画座標の事前正規化は一種の動画共通参照枠を供給するが、他windowの**学習済み特徴量の伝播**とは異なる。video shortcutと混同しない。
- 【設計上の懸念】同じ元pointが複数windowのtoken生成に寄与し得る。動画単位token pooling時の重複寄与を後続Step 4で検討。

### 4.6 追加共有を依頼したファイル（v0.2時点の履歴。v0.4では必要ソースへ到達済み、実H5/checkpointは不要）

1. OpenPointsの`BaseSeg`、`PointNextEncoder`、`PointNextDecoder`、`FeaturePropogation`、`SegHead`の定義ファイル（特に`external/PointNeXt/openpoints/models/backbone/pointnext.py`と関連ファイル）。参照commit/ローカル差分情報。
2. Stage 5の`stage5/models/norm_layers.py`、`stage5/utils/feature_normalization.py`、`stage5/training/losses.py`。
3. `Stage5/infer_stage5.py`（`build_features`、`checkpoint_config`等の読み取り対象）。
4. S5-18に実際に使用した引数/launcher、S3DIS partial-transferのコード・仕様記録、全体管理記録および承認済み管理書（利用可能な範囲のみ）。

**Step 1の継続条件**：OpenPoints内部と実行条件の確認後にshape/point対応付き処理図を完成させる。v0.4では主要内部shapeの静的導出まで進んだが、feature取得interface・padding影響・transfer契約等は未完了（§4.8参照）。

### 4.7 依存ソースへの到達性確認（2026-10-09 / v0.3、**詳細監査前**）

- **【共有ソースの存在・静的読取り確認】** 新しいProjectソース`S5-19-0_shareFiles_2610091552.zip`を正本として確認。ZIP内は`Stage5/`起点で695エントリ、`Stage5/stage5/`直下・配下のPythonソース45件、上位の`.py/.sh`17件。前回指定の10ソースはすべて存在する。旧ZIPを再使用しない。`Stage5/external/`は含まれない。
- **【必要ソースへの到達性確認】** `Stage5/stage5/models/{pointnext_s_segmentor,pointnext_decoder_patch,model_factory,norm_layers}.py`、`stage5/utils/feature_normalization.py`、`stage5/training/losses.py`、`Stage5/{infer_stage5,evaluate_stage5,train_stage5}.py`、`Stage5/{train_stage5,infer_stage5,evaluate_stage5}.sh`を静的読取り可能。その他Dataset、collate、point/window mapping、validation aggregation、transfer用**コード**もZIP内に存在する。今回は依存元の網羅的処理追跡ではない。
- **【公開GitHub・公式一次ソース確認】** `https://github.com/guochengqian/PointNeXt`の`master`では、`openpoints`は独立リポジトリ`guochengqian/openpoints`へのsubmoduleであり、参照commitは`db31e0d94ede35bc672ef06d1b6e4073a9c269d5`。`PointNeXt/openpoints/models/...`を**元リポジトリ側の通常ディレクトリ**として参照するのは誤り。正しくはsubmoduleを独立レポジトリとして参照する。
- **【公開コード内容の到達性確認】** 上記固定commitで次のファイルの中身を取得できた：`models/backbone/pointnext.py`（`PointNextEncoder`, `PointNextDecoder`, `SetAbstraction`, `FeaturePropogation`ほか）、`models/segmentation/base_seg.py`（`BaseSeg`, `SegHead`）、`models/layers/{group,subsample,upsampling,local_aggregation}.py`、`models/build.py`。GitHub側の直接リンク：`https://github.com/guochengqian/openpoints/tree/db31e0d94ede35bc672ef06d1b6e4073a9c269d5/models`。
- **【版に関する未確認】** このsubmodule hashは確認日現在の公式`master`参照であって、Stage 5実機の`Stage5/external/PointNeXt`のcheckout hashと同一である保証はない。ユーザー申告Stage 5 HEAD `6cb39dc3ae2dd09818052003ada578c9dae10db5`とも別のリポジトリのcommitである。実機の`external/PointNeXt`と`external/PointNeXt/openpoints`のcommit、未コミット差分確認が理想（**コード書換え・実行は行わない**）。それまでは公式固定版からの結論に版一致未検証の注記を付ける。
- **【依頼済み改修との接続確認】** Stage 5側の`Stage5PointNextDecoder`は公式の`PointNextDecoder`をサブクラス化し、`_make_dec()`で`norm_args`/`act_args`を`FeaturePropogation`へ転送する実装（`pointnext_decoder_patch.py:6-64`）。公式`FeaturePropogation`定義へのアクセスができたため、次段階でコードの実対応を追跡できる。
- **【読み取り境界】** ZIPにはソース以外に`work_dirs`、`checks`等と実データ・重み形式に見えるファイルも含まれる。今回はZIPのファイル**一覧と許可されたコード本文**だけを確認し、H5/checkpointの中身は読んでいない。今後もS5-19-0内ではこれらのprivateファイルへアクセスしない。

**次の監査順序（未実施）**：①公式固定版の`BaseSeg → encoder → SetAbstraction → decoder/FP → SegHead`とStage 5固有patchを照合、②設定とshape/point対応、③`norm_layers`・normalization・loss・infer・launcher/transferコード、④追加資料とrun条件の整合。Step 1は継続、architectureは未確定。

### 4.8 実機コミット確認と内部アーキテクチャの一次監査（2026-10-09 / v0.4）

**記録メタ情報**

| 項目 | 内容 |
| --- | --- |
| 状態 | **コード静的監査・一部完了**。Step 1全体は未完了 |
| 監査日・担当 | 2026-10-09（JST）／S5-19-0調査チャット |
| Stage 5 HEAD | `6cb39dc3ae2dd09818052003ada578c9dae10db5`（ユーザー申告。ZIPのGit同一性は未検証） |
| 実機PointNeXt | `b7ec10fd8b9acdb1c3b18e557f0d3465eb919164`（ユーザーがGitコマンドで確認） |
| 実機OpenPoints | `c237b59d1f6ca65d66bb53abed19434a2aa09eee`（同上） |
| 公開GitHubの確認対象 | `guochengqian/PointNeXt`の上記commit / `guochengqian/openpoints`の上記commit |
| ローカル共有資料 | `S5-19-0_shareFiles_2610091552.zip`の**事前ファイル名列挙後に選定した**`.py`・`.sh`のみ |
| 未実施 | コード実行、import、test、GPU preflight、学習、H5/`.pt`・checkpoint、不要な`.json`/`.csv`の本文読取り、追加データ集計 |

**厳守するZIP閲覧手順（ユーザー指示、以後すべての調査に適用）**

1. ZIPに対しては最初にファイル名・階層の**網羅検索のみ**を行い、ファイル本文に触れない。
2. その一覧をもとに監査対象を決定し、決定したソースコード／必要な設定ファイル**だけ**本文を読む。`.pt`/`.h5`、必須でない`.json`/`.csv`、`work_dirs`のprivate実験出力へはアクセスしない。
3. ZIPの出力物を一括展開して内容走査しない。必要なコードは許可したZIP member名を指定して静的に読む。対象ファイル・根拠箇所を記録する。

**Submoduleの版差と実装一致**

- 【GitHub確認】`PointNeXt@b7ec10f`のGit treeで`openpoints` submodule pointer（mode `160000`）は`db31e0d94ede35bc672ef06d1b6e4073a9c269d5`。
- 【ユーザー申告】実際のOpenPoints checkoutは`c237b59d1f6ca65d66bb53abed19434a2aa09eee`。**ポインタとcheckoutは異なる**。
- 【GitHub確認】公開リポジトリの両OpenPoints commitで、次の7ファイルのGit blob SHAがそれぞれ一致：`models/backbone/pointnext.py`、`models/segmentation/base_seg.py`、`models/layers/group.py`、`models/layers/subsample.py`、`models/layers/upsampling.py`、`models/layers/local_aggregation.py`、`models/build.py`。一致はこの7ファイルに限定し、その他のファイル・dirty working treeには拡張しない。
- 公開コードリンクの例：[`pointnext.py`（実機commit）](https://github.com/guochengqian/openpoints/blob/c237b59d1f6ca65d66bb53abed19434a2aa09eee/models/backbone/pointnext.py)、[`base_seg.py`（同）](https://github.com/guochengqian/openpoints/blob/c237b59d1f6ca65d66bb53abed19434a2aa09eee/models/segmentation/base_seg.py)。

**モデル構造・shape（【コード確認＋静的導出】、実機forward測定ではない）**

前提：`Stage5/stage5/models/pointnext_s_segmentor.py:48-109`のStage 5設定；`Stage5/train_stage5.sh:183-185,208-225,245-247,266,881-897`の起動条件；`Stage5/checks/real_h5/run_stage5_s5_18_arm.sh:49-63,123-144`のS5-18 launcher。`N`は**実際にモデルへ渡される**入力点数（paddingなしではwindowの点数）。

```text
Stage 5 window入力 : pos[B,N,3], x[B,2,N] （intensity, confidence）
 BaseSeg.forward(data)   [OpenPoints/models/segmentation/base_seg.py:44-50]
   ├─ PointNextEncoder.forward_seg_feat(data)
   │    stage0: SetAbstraction(is_head=True, stride=1)
   │         p1 = p0,   f1 [B, 32, N]           （stem、xに1D Conv）
   │    stage1: SA（FPS / radius ball query / local max）, stride=4
   │         p2 [B, floor(N/4), 3],   f2 [B, 64, floor(N/4)]
   │    stage2: SA, stride=4
   │         p3 [B, floor(N/16),3],   f3 [B,128,floor(N/16)]
   │    stage3: SA, stride=4
   │         p4 [B, floor(N/64),3],   f4 [B,256,floor(N/64)]
   │    stage4: SA, stride=4
   │         p5 [B, floor(N/256),3],  f5 [B,512,floor(N/256)]  [bottleneck]
   ├─ Stage5PointNextDecoder [norm_ARGSだけpatch; 4段FP]
   │    FP: f5→f4 [B,256,N/64] → f3 [B,128,N/16]
   │          → f2 [B,64,N/4] → f1 [B,32,N]
   │    output: [B,32,N] （p1と対応し、p1=p0）
   └─ SegHead（default global_feat=None）
         logits: [B,2,N]
 Stage 5 wrapper: logits.transpose(1,2)→[B,N,2]
```

※`floor(N/16)`等は逐次`floor( ... /4)`の帰結であり、**Nが十分大きくFPS等が正常動作する条件付き**。実機テストはしていない。内部の`p`/`f`は入力点群と各stageのサンプル点のリスト。`p1=p0`、downsample後は`p2..p5`で別の代表点集合、decoderの最終出力は元`p0`と同じindex順に復帰する。根拠：`pointnext.py:140-170,311-387,409-456,460-496`、`base_seg.py:15-50,92-149`、Stage 5 patch `pointnext_decoder_patch.py:28-64`。

**内部で混合するcontextの種類**

- 【コード確認】stage0（is_head=True）は入力特徴へのConv1dで、XYZの`pos`をstem入力にconcatしない（`pointnext.py:140-144`）。XYZは後続SAのquery/groupingに利用される。
- 【コード確認】stage1〜4のSAはFPSでrepresentative positionを作り、radius-based Ball Query（`pointnext.py:145-170`、`group.py:235-255`）で近傍特徴と**中心との差分座標**`dp`を用いて集約する。`feature_type=dp_fj`はconcat（`group.py:323-325`）。各SAで`max` pooling。
- 【コード確認】stage0〜4のchは`32,64,128,256,512`。現行起動scriptは`POINTNEXT_NSAMPLE=32`（Wrapperデフォルトの16と異なる）。`radius=0.1`を初期値とし、stride付きstageで2倍ずつ増加するため設定上のradiiは概ね`[0.1,0.1,0.2,0.4,0.8]`（`pointnext.py:364-387,389-407`）。距離は正規化後のpseudo-3D座標系であり物理mmとはみなさない。
- 【コード確認】decoderの4段FPはcoarse featureを3-NN inverse-distance interpolationしてfine側skip featuresとconcatしMLPを適用（`pointnext.py:210-226`、`upsampling.py:92-102`）。最終点対応は入力の点順へ復帰。
- 【コード確認】SegHeadで`global_feat`はStage 5 cfgに指定されていないため、**明示的な全点mean/max concatは無効**（`base_seg.py:92-149`）。PointNext内部にwindow-wide Self-Attentionもない。一方、各SAの階層的な近傍情報・FP・GroupNormの点集合にまたがる正規化統計があるので、**「window内global情報が全くない」とは言わない**。GroupNormは特徴値をN方向にも統計的に結合するが、他windowのfeature伝播ではない。
- 【コード確認】Stage 5のdecoder subclassは`_make_dec()`だけ上書きし、FPのnorm/actを渡す（`pointnext_decoder_patch.py:36-61`）。OpenPoints原本編集ではない。GNは`Stage5GroupNorm(nn.GroupNorm)`（`norm_layers.py:11-37`）。default head/decoder最終featureへの専用getterは現行Wrapperにない。
- 【コード確認＋未検証懸念】paddingを`pos/x`でOpenPointsへ渡しており、valid-point maskはbackbone側へ渡さない。SAのFPS / ball query とGNの正規化統計の影響を受け得るが、影響範囲・数値parityは未測定。S5-18 launcherは物理batch=1なので既存baselineではpaddingなしの条件が基本（`train_stage5.sh:288-289`、`run_stage5_s5_18_arm.sh:60-61`）。

**補足：loss・実行設定・転移**

- 【コード確認】S5-18 launcherは`GroupNorm8`、`BATCH_SIZE=1`、`GRADIENT_ACCUMULATION_STEPS=8`、`AUGMENTATION=none`、`EPOCHS=20`、`SEED=42`、`CLASS_WEIGHT=[0.06023312732577324,1.9397668838500977]`。これらは**S5-18実行条件のコード指定**であり、S5-19の承認済み実験条件ではない。
- 【コード確認】CE loss `training/losses.py:85-140` は有効点のみでlossを計算し、class weight使用時のloss normalizerは有効点class weightの総和。S5-19 C0/C1/C2でnormalizationを変える場合は本契約と比較する。
- 【未確認】PointNeXt固有adapterの追加によってdecoder最終featureを既存のhead・state_dict keyを保って取り出せるか、bottleneck/中間decoderをどの粒度で公開するか、S3DIS partial transferの厳密なkey集合と後続との両立。公式Decoderを直接変更しなくてもBaseSegのforward分解が可能か**実装方針として検討中**で、決定していない。

**v0.4時点の残課題**：`infer_stage5.py`・転移検証・feature adapterの静的確認は§4.9で進展。上位管理原本、数値的padding/parity、実効受容野等は引き続き未確認。Step 1は未完了。


### 4.9 Feature adapter・転移互換性・padding/推論経路の追加監査（2026-10-09 / v0.5）

**記録メタ情報**

| 項目 | 内容 |
| --- | --- |
| 着手・記録日 | 2026-10-09（JST）／S5-19-0調査チャット |
| 調査範囲 | PointNeXt-Sの中間特徴をOpenPoints本体を変えずに取得する経路、S3DIS→Stage5→GN転移のkey契約、padding / 推論経路の整合 |
| 基準版 | Stage 5 HEAD=`6cb39dc3ae2dd09818052003ada578c9dae10db5`（申告）、PointNeXt=`b7ec10f...`、OpenPoints=`c237b59...`（共有済み実機値） |
| 共有ソース | `S5-19-0_shareFiles_2610091552.zip`（ZIP全エントリの**ファイル名・構造一覧**を先に取得し、対象を明示的に決めてから該当`.py`/`.sh`本文のみ取得） |
| 外部一次ソース | [`openpoints/models/segmentation/base_seg.py`](https://github.com/guochengqian/openpoints/blob/c237b59d1f6ca65d66bb53abed19434a2aa09eee/models/segmentation/base_seg.py)・[`openpoints/models/backbone/pointnext.py`](https://github.com/guochengqian/openpoints/blob/c237b59d1f6ca65d66bb53abed19434a2aa09eee/models/backbone/pointnext.py)（実機コミット固定） |
| 禁止範囲の確認 | コード実行、import、unit test、GPU、private H5 / `.pt`・checkpoint、任意のJSON/CSV本文、新規データ集計は**実施なし** |
| 性質 | **【コード確認＋静的導出】**。数値的同等性、VRAM、性能改善は未測定・未立証 |

#### 4.9.1 OpenPointsを編集しないfeature取得経路

- 【コード確認】`BaseSeg.forward()`は`p,f=self.encoder.forward_seg_feat(data)`→`h=self.decoder(p,f).squeeze(-1)`→`self.head(h)`（`base_seg.py:44-50`）。`PointNeXtSSegmentor`は`self.pointnext`を一つの子moduleとして保持する（ZIP `stage5/models/pointnext_s_segmentor.py:142-165,200-205`）。**既存のmodule実体を使ってこの3処理をStage 5 adapterで明示的に呼べば、OpenPoints本体変更なしにdecoder最終特徴`h`を取得可能**。新しい特徴取得のためにbackboneを二重forwardする必要はない。
- 【コード確認】`PointNextEncoder.forward_seg_feat`は入力と各stageの`p,f`を順序付きリストとして返す（公式`pointnext.py:443-456`）。`Stage5PointNextDecoder`は`_make_dec`のみoverrideし、`PointNextDecoder.forward`を継承する（ZIP `stage5/models/pointnext_decoder_patch.py:36-63`）。
- 【重要な追加発見】公式`PointNextDecoder.forward`は`i=-1,-2,-3,-4`で**同じ特徴リスト`f`の`f[i-1]`を書き換え**、最終値を返す（公式`pointnext.py:492-496`）。そのためdecoder実行**後**の`f`に、各段のdecoder中間特徴が残る。**中間特徴の読取りだけならhookもdecoder再実装も不要**。ただし**中間段にfusionを挿入して後段へ反映する場合**は、FPを段階的に実行するadapterやhook等の制御が別途必要であり、単なる終了後の中間特徴読取りとは違う。

```text
OpenPointsへの入力: data={pos:[B,N,3], x:[B,2,N]}
  p,f = pointnext.encoder.forward_seg_feat(data)  # リスト長6 (p0/f0 + stage0..4)
  # decoder実行直前
  f[-1]: bottleneck [B,512,N4], p[-1]: [B,N4,3]
  h = pointnext.decoder(p,f)                     # 4段FP、fを参照位置ごとに上書き
  # decoder実行後
  f[-2]: FP1 [B,256,N3] at p[-2]
  f[-3]: FP2 [B,128,N2] at p[-3]
  f[-4]: FP3 [B, 64,N1] at p[-4]
  f[-5]: FP4 [B, 32,N ] at p[-5] = p[1] = p[0]
  h = f[-5]  # 既存SegHeadの入力
  logits = pointnext.head(h)                     # [B,2,N]
  Stage5出力 = logits.transpose(1,2)             # [B,N,2]
```

ここで`N1=⌊N/4⌋`、`N2=⌊N/16⌋`、`N3=⌊N/64⌋`、`N4=⌊N/256⌋`（samplingが成立する点数を前提とした静的導出）。encoderは最初の`f0`として生の入力特徴`[B,2,N]`を保持し、stage0の`f1=[B,32,N]`をdecoder最終段のskipとして使う。点順の参照元は各`p`で明示される。

| 候補位置 | 取得可能なfeature | point対応 | 本体修正 | **context融合**の挿入に追加で必要なこと |
| --- | --- | --- | --- | --- |
| A: decoder最終/head直前 | `h=f[-5]` `[B,32,N]` | `p[-5]=p[0]`、元windowの点順 | **不要** | `head(h)`前にfusionを追加するadapter。最小経路 |
| B: encoder bottleneck | `f[-1]` `[B,512,N4]` | `p[-1]`、最深部FPS代表点 | **不要** | decoder起動前にcontext/fusionを適用。粗い特徴から元点へ再伝播 |
| C: decoder中間 | `f[-2]/f[-3]/f[-4]`（256/128/64ch） | `p[-2]/p[-3]/p[-4]` | **取得だけなら不要** | 後段へ反映するにはFPの段階制御等が必要。終了後の参照だけでは既存forwardへ影響しない |

- 【提案（未承認）】後続S5-19では`PointNeXtSSegmentor`の**`self.pointnext`階層を保持**したまま特徴取得関数を設け、`tokenizer/context/fusion`は別interfaceへ分離する方向を優先候補とする。単なる登録済みforward hookでhead入力を横取りする案もあり得るが、状態管理・多動画混入・再入性・保持グラフの扱いが複雑で、現段階では明示的なencoder→decoder→head呼出しが分かりやすい。**まだcontext構造や挿入位置の採用決定ではない。**
- 【互換性上の注意】`self.pointnext`を別階層へ包み直す、既存のencoder/decoder/headを二重にmodule登録する、といった変更はstate_dict keyへの影響を招き得る。今回の取得経路では既存module名を保つことを前提とする。旧forwardとの数値parityは実装後に要検証。

#### 4.9.2 初期重みpartial-transfer・GroupNormの契約

- 【コード確認】S3DIS→Stage5の転移用コード`checks/transfer/check_s3dis_to_stage5_pointnext_s_transfer.py:33-70`は、S3DIS側のkey `source_key`を**`pointnext.{source_key}`**へ対応付け、target側に同名keyが存在し**shapeが一致した場合のみ**転移する。実checkpointの中身や転移率の新規確認はしていない。
- 【コード確認】BN→GNは`checks/transfer/check_stage5_batchnorm_to_groupnorm_transfer.py:30-73,238-255`で、同名/同shape keyを保持し、BN固有`running_mean`/`running_var`/`num_batches_tracked`だけを期待される余剰source bufferとして除外する。`Stage5GroupNorm(nn.GroupNorm)`のaffine `.weight/.bias`は同名key（`stage5/models/norm_layers.py:11-37`）。
- 【設計上の帰結】`self.pointnext.encoder.*`、`.decoder.*`、`.head.*`のmodule階層を変えない**特徴取得メソッドだけの追加**なら、新しいstate_dict parameter/buffer keyは生成しない。**実際のkey一致検査は実装後のsynthetic/state_dictテストの対象**。
- 【注意】S5-19で新しい`context.*`等の学習parameterを付けた後、**既存の転移検証スクリプトが前提とする「全target keyに転移元がある」契約はそのままでは成立しない**。新規keyを「意図したinitialization対象」として明示的に例外管理するか、backbone初期化を先に完了してcontextを別途初期化する構成が必要。`model_factory.py:38-48`は`strict`を選択可能で、`infer_stage5.py:354-363`と`evaluate_stage5.py:217-225`もstrict loadingの指定がある。旧checkpoint→context付き新modelを`strict=True`で無条件にloadできるとは扱わない。
- 【区別】S3DIS→Stage5 partial transferと、学習済みS5-18→S5-19のcheckpoint warm-startは別契約。S5-19の初期化元、headの継承/identity性、context新規key、保存時configと来歴は後続Step 4/5で明示する。

#### 4.9.3 padding・window内既存context・動画間の分離

- 【コード確認】`collate.py:26-55`はwindowの点数を最大`Nmax`へ0 padding、`valid_mask=False`にするが、`pointnext_s_segmentor.py:167-198`はOpenPointsへ`pos`と`x`のみ渡し、maskを渡さない。したがって**loss側でignoreしただけではencoderのFPS/Ball Query/GroupNormを通じたpadding影響は防げない**。影響の数値的な大きさは未測定。
- 【コード確認】既存`train_stage5.sh:288-289`はPointNeXtの通常学習で`BATCH_SIZE=1`を強制し、S5-18 launcherも`BATCH_SIZE=1`、accumulation 8とする。S5-18 baselineの既定経路は各windowがpaddingなしでforwardされる。過去に`checks/real_h5/check_stage5_padding_parity.py`等の**検証コード**は存在するが、今回はこれを実行していない。JSON/CSV結果は読み取っていない。
- 【コード確認＋推論】OpenPointsの`GroupNorm`は`[B,C,N]`や`[B,C,N,K]`をsampleごとに正規化するため、**window内部の統計的な特徴依存**があり得る一方、通常のGroupNormの仕様では異なる`B` sample間の統計を混ぜない（`norm_layers.py:11-20`）。SAは局所グループを通じて空間特徴を混合し、headの`global_feat`は現行configで`None`。**全window共有の学習特徴は存在しないが、同一window内部には局所・広域（正規化統計）の依存がある。**
- 【実装候補（未承認）】動画内の各windowを**1 windowずつpaddingなしでencoder/decoderへ投入**し、得られた特徴を計算グラフ付きリストとして保持→token/context→fusion/headを実行する方式なら、少なくとも可変点数のB方向paddingを避けられる。ただし**全windowのactivation保持に伴うVRAM増大**があり、実機成立性は未確認。`detach()/no_grad()`はfull-gradient方式と異なるため無断fallbackしない。
- 【継続リスク】同じ元pointがoverlapした複数windowで異なる周辺点集合とGN統計を受けるため、point correspondenceが同一でも特徴が一致するとは限らない。単一windowでの`context=none` parityと、複数windowへの共有後のdisagreementは区別して評価する。

#### 4.9.4 train / inference / aggregationの接続点とsource-based処理図

```text
同一動画のpseudo-3D点群 [N_all,3]
  ├─ (Dataset/trainまたはinfer/evaluate) 動画全体でnormalize_xyz
  │       mean-centering → 最大原点距離でscale（feature_normalization.py:28-38）
  ├─ features=[intensity/255, confidence] 等  [N_all,C]
  └─ frame_orderからwindow列生成（例: W=16,S=8,tail=True）
       ├─ 元point_indices I_0 → window0 [N_0,3], [N_0,C]
       ├─ 元point_indices I_1 → window1 [N_1,3], [N_1,C]
       └─ ... I_{M-1} → windowM-1
            ├─ [現行train] windowごとにDataLoader sample, 物理batch=1
            │    PointNeXt-S forward → logits[B,N,2] → valid-point CE
            │       loss_sum.backward() → microbatchのnormalizer総和で割りAdamW更新
            └─ [現行infer/evaluate] video内をwindowごとに独立forward
                 logits[N_w,2]→softmax(float32)
                 → 1動画のpoint_indicesをキーにprob float64加算 / int vote
                 → mean probability(float32)→argmax(final label)

     [S5-19として将来比較する経路（まだ未実装）]
       ├─ video単位でwindowを特定、元point_indices保持
       ├─ 各windowのPointNeXt特徴（可変Nを保持、full gradientならgraph保持）
       ├─ 同じ動画のwindow特徴だけをcontextで共有
       ├─ context/fusion→既存SegHead→per-window logits/prob
       └─ 元point_indicesで既存と同じaggregation（C0でparity確認）
```

- 【コード確認】`infer_stage5.py:194-251`の`predict_frame_windows()`はwindowごとにsoftmaxをfloat64で加算して平均し、labelは**平均確率のargmax**。`evaluate_stage5.py:275-348`の`predict_h5()`も同じ平均確率→argmax経路。`training/val_aggregation.py:53-94`も`point_indices`と`num_points`でvalid portionを選び、ラベル・valid flagの一致や全点coverageを検証する。これらのentry pointは現在の**動画全体context処理関数ではない**。
- 【コード確認】`infer_stage5.py:122-151`のPointNeXtはautoでwindow inferenceを選ぶが、checkpoint設定不在時のwindow defaultは12/6。S5-18の比較契約は16/8/tail Trueであり、**context後も推論時の設定を来歴と一緒に固定する必要**がある。S5-19の動画単位`predict_video()`interfaceは設計対象で、現行に同名の統一入口がすでにあるとは仮定しない。
- 【コード確認】`stage5/training/losses.py:103-141`のweighted CEはvalidなpointに対する`cross_entropy(mean)`と、そのCE weight総和の`loss_normalizer`を返す。`train_stage5.py:679-731`でmicrobatchごとに`loss_sum.backward()`してaccumulated normalizerでgradientを除する。**新しいvideo-unit sampler下のC0で、loss重みとupdate単位の差を切り分ける必要**がある。

#### 4.9.5 この段階で言えること・未解決事項

- **確認済み**：context挿入用のdecoder最終featureの取得はOpenPoints本体編集不要、bottleneckとdecoder中間featureも参照可能。Stage 5の`self.pointnext`階層を保持する限り既存backbone/headのstate_dict keyを変えずに済む実装方針がある。動画内だけにfeature共有を限定し、元点の確率mean aggregationを維持する設計が可能。
- **未確認**：上記adapterを実装した場合の数値parity/gradient graph/AMP挙動、複数window full-gradientの実際のVRAM、CUDA kernelsのpadding感度、既存S5-18集計・上位管理原本と細部の整合。
- **次の作業**：上位管理記録・承認済みS5-18管理書等の必要節を読んで既存仕様との一致を確認し、Step 1のshape/point対応図を確定する。未取得の一次資料があれば列挙する。**Step 1は未完了**。


### 4.10 受容範囲・正規化による既存context・annotation非依存maskの追加監査（2026-10-09 / v0.6）

**記録メタ情報**

| 項目 | 内容 |
| --- | --- |
| 状態 | **静的監査完了（追加対象のコードに限る）／Step 1全体は管理原本照合待ち** |
| 調査日・記録者 | 2026-10-09（JST）／S5-19-0調査チャット |
| ソースと版 | `S5-19-0_shareFiles_2610091552.zip`でのStage 5 `.py`/`.sh`、OpenPoints `c237b59d1f6ca65d66bb53abed19434a2aa09eee`（7主要ファイルの`db31e0d`とのblob一致は§4.8） |
| 確認方式 | ZIP内の**名前・階層を先に列挙**し、監査対象を列挙後に当該コードのみ静的に読取り。`work_dirs`のprivate成果物、H5・`.pt`・不要なJSON/CSVは未読。import、モデル実行、テスト、追加集計なし |
| 根拠区分 | 【コード確認】と【静的導出】を使用。学習効果・実効受容野・padding影響量は【未検証】 |
| 未確認の参照資料 | `stage5_revision_management_record.md`、S5-18承認済み管理書・報告書、S5-17報告書など：この時点の可視Projectソース検索とZIPファイル名一覧では原本への到達を確認できず、**未読**。handoffの引用は代替の原本確認とみなさない |

#### 4.10.1 window内部にはどの程度contextがあるか

- 【コード確認】`pointnext_s_segmentor.py:63-109`は`PointNextEncoder`の`blocks=[1,1,1,1,1]`、`strides=[1,4,4,4,4]`、`radius=0.1`、`aggr_args.feature_type=dp_fj`、`reduction=max`、`group_args.NAME=ballquery`、`normalize_dp=True`を指定。`train_stage5.sh:216-226`は`POINTNEXT_NSAMPLE=32`を指定（Wrapper既定16との区別）。`BaseSeg`のSegHead `global_feat`は未指定で`None`（`pointnext_s_segmentor.py:102-108`、公開`base_seg.py:92-149`）。
- 【コード確認＋静的導出】公開`pointnext.py:389-407`の`_to_full_list`はstage0（stride=1）でスカラーradiusを維持し、stride付き各stage後に倍率2を適用する。したがってencoder stage0〜4の**設定半径**は`[0.1, 0.1, 0.2, 0.4, 0.8]`。実際のBall Queryはstage1〜4で作用するため近傍半径は**`0.1 → 0.2 → 0.4 → 0.8`**。stage0は`is_head=True`のpoint-wise 1D Convで、近傍探索なし（公開`pointnext.py:140-170,409-421`）。値は全動画単位正規化後のpseudo-3D座標系でありmm単位ではない。
- 【コード確認】各stride4段はFPS代表点に対してBall Queryで近傍点を最大`nsample=32`個取得、相対座標`dp`と近傍特徴`fj`をconcatし、2D MLP→max poolingする（公開`pointnext.py:81-170`、`group.py:235-255,323-325`）。stage4では入力の約1/256の代表点へ集約され、decoderは3-NN補間とskip特徴を用いて元点へ戻す（公開`pointnext.py:210-226,443-496`、`upsampling.py:92-102`）。
- 【静的導出・上限の理解】位置のある特定の出力が参照可能な**空間的な局所経路**は、各SAの半径を連鎖させて拡がり得る。例えば深部特徴が依存し得る原点群の距離について三角不等式から得る粗い上限は`0.1+0.2+0.4+0.8=1.5`（正規化座標）である。ただしこれは**各段の実際の参照点を全部保証する半径ではなく**、FPS代表点の配置、上限32近傍、データの疎密、decoderの3-NN補間、GN統計の影響を無視した単純な空間経路上限である。**実際にwindow内の全点へ到達することも、骨に関連する情報が保持されることも証明しない**。GN由来の依存を含めたモデル全体の数学的な受容範囲を1.5と断定してはならない。
- 【コード確認】`Stage5GroupNorm(nn.GroupNorm)`はencoder・decoder・SegHeadのnormとして渡される（`norm_layers.py:11-48`、`pointnext_s_segmentor.py:62,91,100,107`、`pointnext_decoder_patch.py:36-61`）。`nn.GroupNorm`は1サンプルのチャネル群と**すべての非チャネル空間次元**にわたる平均・分散を用いる。そのため`[B,C,N]`では点方向`N`、`[B,C,N,K]`では点と近傍の方向`N,K`を通じて同一window内の特徴が統計的に結合する。**学習可能なsemantic global tokenを明示的にpoolingするのとは異なるが、他点への依存がゼロではない**。
- 【コード確認】`SegHead.global_feat=None`のため明示的な全点`mean/max` feature連結は無効で、window全体のtoken attentionもない。よって**局所空間集約＋GNの分布統計**と、S5-19の**他windowからの情報共有**を区別する。`normalize_xyz()`を全動画で適用することも座標の共通基準の提供であり、forward中の特徴共有ではない（`feature_normalization.py:28-38`、Dataset: `343-389`）。

#### 4.10.2 `valid_mask`はtokenのpoint-existence maskではない

- 【コード確認】Datasetの`valid_mask`は元のラベル有効性に加え、`apply_bbox_noncontour_label_policy()`で加工された**教師ラベル・annotation依存の有効性**である（`pseudo3d_pointcloud_dataset.py:237-259`）。これはloss / 評価時に必要な監督情報であり、一般推論で必ず得られる入力情報ではない。
- 【コード確認】`pad_point_window_collate()`は`labels=-1`、`point_indices=-1`、`valid_mask=False`をpadding箇所へ与え、同時に`num_points`で実際の点数を保持する（`collate.py:26-55`）。従って`valid_mask=False`は**「点は実在するがアノテーション対象外」**と**「点自体がpadding」**を区別できない。
- **【設計上の必須契約（提案、未承認）】** context tokenのpoolingには推論でも定義できる**点の存在**だけを用いる。paddingなしなら`N_w`の全実点を対象とし、paddingありなら`num_points`/padされた`point_indices>=0`等から`exists_mask`を別途作る。教師ラベル由来の`valid_mask`や`labels`でtokenを選別しない。具体的なpoint subset/pooling方式はStep 4の候補比較で定める。annotation依存のinput leakageが起こる**可能性への予防策**であり、既存実装が漏洩しているという主張ではない。
- 【別途検討】overlapの同一元点が複数windowのtokenに寄与し得ること、empty/sparse window、非連続frame_orderのwindow処理は元point対応（`frame_windows.py:15-71`、Dataset: `271-302`）に基づき後続Step 4で扱う。

#### 4.10.3 code auditの到達点と残る境界

| 項目 | 現在の判定 | 根拠・留保 |
| --- | --- | --- |
| 主要モデル構造・各段shape | **静的確認済み** | §4.8、`BaseSeg`/PointNeXt固定版。実機shape実測なし |
| 中間feature取得・state_dict構造 | **実装可能な経路を静的確認** | §4.9。コード追加・parityは後続 |
| 16/8/tailとpoint-index aggregation | **コード指定と経路は確認済み** | §4.4/4.9。上位管理承認原本との照合は未実施 |
| window内部のglobal性 | **構造を分類済み** | SAの階層的局所集約、GNのwindow内統計、Headの明示global pooling無効。実効受容野・一般化性能は未測定 |
| token候補で使えるmask | **存在maskとGT由来valid_maskの区別が必須** | Dataset: `237-259`、collate: `26-55`。Step 4で固定する |
| 上位管理記録・S5-18承認管理書との完全照合 | **未完了・資料不足** | この時点で当該原本の取得・直接確認に未成功。文書未共有のまま一致を断定しない |
| 数値parity・padding実影響・VRAM | **未実施（意図的留保）** | S5-19-0の禁止範囲。Step 6で将来の検証計画を作成する |

**この時点の判断**：コード読取りによる監査の主要部分は完了したが、**Step 1のチェックボックスは、上位管理原本の整合を確認するまで未チェックのまま**。未測定の数値を新しい「実測値」として補わない。`C0/C1/C2`の具体的な最適構造はStep 4まで未決とする。

### 4.11 S5-18固定実行条件・CE正規化・window定義の整合と統合フロー（2026-10-11 / v0.7）

**記録メタ情報**

| 項目 | 内容 |
| --- | --- |
| 状態 | **選定ソースの静的監査完了／Step 1全体は原本照合待ち** |
| 調査日・記録者 | 2026-10-11（JST）／S5-19-0調査チャット |
| 使用ソース | `S5-19-0_shareFiles_2610091552.zip`のファイル名・階層を先に網羅確認し、`Stage5/train_stage5.py`、`train_stage5.sh`、`infer_stage5.py`、`evaluate_stage5.py`、`stage5/training/{losses,val_aggregation}.py`、`stage5/datasets/{pseudo3d_pointcloud_dataset,collate}.py`、`stage5/utils/{frame_windows,feature_normalization}.py`、`stage5/models/{pointnext_s_segmentor,pointnext_decoder_patch,norm_layers}.py`、`Stage5/checks/real_h5/run_stage5_s5_18_arm.sh`の**ソース本文だけ**を読取。OpenPoints固定版の主要定義は§4.8〜4.10を継承 |
| 禁止範囲への対応 | `.pt`、`.h5`、必須でない`.json`/`.csv`、`work_dirs`の成果物は**ファイル名確認のみで内容未読**。スクリプトを実行せず、外部データ読取り・追加集計・テスト・preflightなし |
| 根拠種別 | 【コード確認】／【静的導出】／【未確認】を区別。source HEADはユーザー申告で、ローカルGit照合は行っていない |
| 直接確認できなかった原本 | `stage5_revision_management_record.md`、S5-16〜18の指定管理書・報告書、`FILES.md`、`data_construct.md`は当該ZIPに含まれない。Project検索でも原本取得に至らず、**内容は依頼書・handoffの引用を超えて検証できていない** |

#### 4.11.1 S5-18 launcher（固定条件）と通常CLIデフォルトの区別

- 【コード確認】`Stage5/checks/real_h5/run_stage5_s5_18_arm.sh:40-73,122-154` は、train_core144／validation18の固定入力リスト、初期化先の**GroupNorm転移済みcheckpointへのパス**、`POINTNEXT_NORM=groupnorm`、`POINTNEXT_NORM_GROUPS=8`、class weight=`0.06023312732577324,1.9397668838500977`、`LABEL_POLICY=bbox_noncontour_ignore`、`AUGMENTATION=none`、epochs=20、seed=42、`BATCH_SIZE=1`、accumulation=8、grad clip=10を指定。実checkpoint本体や固定期待JSONの内容は読んでいない。これは**過去S5-18実験を記述するコード上の固定条件**であり、S5-19のepoch・videos/update・学習承認を意味しない。
- 【コード確認】`Stage5/train_stage5.sh:203-208,215-226,242-259,288-290` はwidth=32、expansion=4、dropout=0、radius=0.1、nsample=32、SA layers=2、`sa_use_res=1`、16-frame／stride8／tail=True、label smoothing=0を指定し、物理batch sizeを1へ制約。`POINTNEXT_NORM`の通常デフォルトは`batchnorm`だが、S5-18専用launcherでは`groupnorm`が上書きされる。Wrapperのデフォルト`nsample=16`/dropout=0.1や、Dataset/CLIの12/6を実験値へ取り違えない。
- 【コード確認】`pointnext_s_segmentor.py:63-109`に`SegHead.global_feat`設定はなく、公式`base_seg.py`では既定`None`。Stage 5独自`Stage5PointNextDecoder`はFPへ指定GNを通す（`pointnext_decoder_patch.py:28-63`）。

#### 4.11.2 CE lossとgradient accumulationの正規化は「valid点数のみ」ではない

- 【コード確認】`stage5/training/losses.py:103-140`：`valid_mask=False`をignoreへ変換した後、class-weight付き`F.cross_entropy(..., label_smoothing=0)`を使用。各microbatchにおける`loss_normalizer`は、非ignore点の**ラベルに応じたクラス重み総和** `Z_w=∑_{i∈V_w} α_{y_i}`。`loss_sum=loss×Z_w`である。weightを使わない場合のみ有効点数をそのまま正規化量とする。
- 【コード確認】`Stage5/train_stage5.py:632-776`：各windowで`loss_sum.backward()`を行い、accumulation groupの更新時に全parameter.gradを`Σ_w Z_w`で除してからclip/optimizer.stepする。厳密には**クラス重み付きCEに対応する重み付き点寄与**の正規化であり、「各video同重み」でも「各window同重み」でもない。`Z_w=0`のwindowはbackwardせず、空のgroupではstepしない。S5-19のC0/C1/C2で固定・変更を議論すべき重要なbaseline契約。
- 【コード確認】`train_stage5.py:1385-1418`：train DataLoaderは**window=1 sample**、shuffle=True、validation=False。epochで`train_dataset.set_epoch(epoch)`を呼ぶ（`1569-1571`）。したがって現実装のoptimizer update境界と同一動画全windowの共存は保証されず、動画単位context実装時の学習単位変更の影響をC0で分離すべき。

#### 4.11.3 非空window数と推論・検証の集約契約

- 【コード確認】`stage5/utils/frame_windows.py:15-70`は連続する`frame_order`数値区間を生成するが、**その区間に実点が含まれる保証はない**。`stage5/datasets/pseudo3d_pointcloud_dataset.py:271-302`は`point_indices.size==0`を除外してsample indexを作る。`infer_stage5.py:207-270`と`evaluate_stage5.py:294-348`は全window定義を作った後、非空windowのみforwardする。したがって、contextの有効token数`M`は**非空window**基準に揃え、元の`window_id`を保持して対応付ける必要がある（Step 4の提案事項）。
- 【コード確認】`infer_stage5.py:216-251`では非空windowのsoftmax確率を元index別にfloat64で加算し、票数で割ってfloat32化し、最後にargmax。`evaluate_stage5.py:303-348`も確率のmean aggregationを行う。**logitの平均は任意の保存用派生物で、final labelの根拠ではない**。`val_aggregation.py:54-94`は`h5_index + point_indices`で集約し、同一pointのlabel/valid整合を照合する。aggregation後に有効ラベルで評価する処理と、モデルbackboneへラベル由来maskを入力しない処理は分ける。
- 【コード確認＋留保】`infer_stage5.py:253-269`はwindow_summaryに生成された全window（zero-pointも含み得る）を記録する一方、`evaluate_stage5.py:308-334`のwindow行はforwardした**非空window**のみ。現在の`train_dataset`も非空のみ。**Mの数え方・window metadataの来歴に統一規則が必要**。新規データ集計は行わず、数値的な影響は未検証。
- 【コード確認】`stage5/datasets/pseudo3d_pointcloud_dataset.py:343-400`では`normalize_xyz`と（有効な場合のみ）video単位回転を全点に行った後でwindow部分列を取得する。`feature_normalization.py:28-38`は動画のmean centerとmax normに基づく座標正規化で、window間feature伝播ではない。

#### 4.11.4 統合処理図（Stage 5の現行ソースからの静的導出）

```text
対象動画（pseudo-3D XYZ / frame_order / intensity / confidence / GT labels）
  ├─ 全動画XYZの正規化（train時は設定により全動画単位の回転；S5-18はnone）
  └─ frame_order上で16-frame / stride 8 / tail=Trueのwindow定義
       └─ 各windowの元point_indicesを保持、空windowはモデルforwardから除外
            ┌─ Window w：N_w 実点（物理batch=1、padding-free） ──────────────┐
            │ pos=[1,N_w,3]、x=[1,2,N_w] (intensity/confidence)            │
            │ PointNextEncoder                                              │
            │   stem:      [1, 32, N_w]     原点の順序を維持               │
            │   SA1 (FPS4):[1, 64, floor(N_w/4)]                          │
            │   SA2 (FPS4):[1,128, floor(N_w/16)]                          │
            │   SA3 (FPS4):[1,256, floor(N_w/64)]                          │
            │   SA4 (FPS4):[1,512, floor(N_w/256)]  bottleneck            │
            │ Stage5PointNextDecoder: Feature Propagation + skip ×4        │
            │   [1,256,N3]→[1,128,N2]→[1,64,N1]→[1,32,N_w]              │
            │ SegHead: [1,2,N_w] → Wrapper transpose [1,N_w,2]             │
            └───────────────────────────────────────────────────────────────┘
          train:   teacher-derived valid_mask/ignore_index + weighted CE
                   → Σ(loss_w × Z_w).backward → gradient / ΣZ_w → AdamW
                   ※window間のfeature共有はなし；optimizer accumulationのみ
          val:     非空window予測softmax → (h5_index, point_indices)で累積
          infer:   非空window予測softmax → 元point_indicesで累積
                   → float64確率和 / vote_count → float32 → argmax
```

`N1=floor(N_w/4)`、`N2=floor(N1/4)`、`N3=floor(N2/4)`と定義する。図中の4段FPS後の点数は入力点数が十分ある通常の条件の**静的な期待shape**であり、極小windowでFPS後点数が0になる場合の実行保証ではない。公開OpenPoints `c237b59`の`PointNextEncoder.forward_seg_feat`、`SetAbstraction`、`PointNextDecoder.forward`と、Stage 5の`pointnext_s_segmentor.py`、`pointnext_decoder_patch.py`を根拠とする。**parity・GPU memory・実際の受容野・動作テストは未実施。**

#### 4.11.5 Step 1の残る完了ゲート

- 【確認済み】モデル・dataset・window・trainer・validation/inference aggregationについての**ソースコードに基づく静的処理図**は今回統合して完成。詳細shape/feature取得は§4.8〜4.9、受容範囲/maskは§4.10を参照。
- 【未確認】`stage5_revision_management_record.md`の指定節・D-036/D-038〜D-043とS5-18承認済み管理書/報告書、S5-16/S5-17原本の**承認された実験条件／決定の照合**。ZIP内部には当該原本は含まれない。依頼書の引用・launcherの固定条件は**原本照合の代わりではない**。
- 【次の入力】上記MD原本をProjectソースに追加いただければ、**Step 1の最後の照合・矛盾記録を行い、完了チェック可否を判断する**。この不足はStep 2以降の独立した検討全体を停止させるものではない。今回の禁止範囲である新規集計・実機検証は要求しない。

### 4.12 共有文書ZIPに含まれる上位3原本の検索・内容照合（2026-10-11 / v0.8）

#### 4.12.1 閲覧対象と安全な確認手順

【文書確認】`S5-19-0_docs_2610111837.zip`（89エントリ）と`S5-19-0_research_2610111837.zip`（330エントリ）について、**まずZIPエントリ名・配置だけを列挙**し、内容にアクセスする対象を次の3つのMarkdownへ限定した。調査結果ZIPのJSON・CSV・ログ・研究成果物の本文にはこの確認ではアクセスしていない。`.pt`・`.h5`にもアクセスしていない。

| 読み込んだ原本 | 行数 | 日付・位置づけ | 主な照合節 |
| --- | ---: | --- | --- |
| `docs/stage5/stage5_revision_management_record.md` | 1,914 | 最終更新2026-10-07。Stage 5全体方針と決定の正本 | 0〜3章、S5-17（1331〜1344行）、S5-18（1346〜1360行）、6章現行フロー（1362〜1389行）、D-036・D-038〜D-043（1848〜1855行） |
| `docs/stage5/s5-18/stage5_s5_18_implementation_management.md` | 322 | 版14、最終更新2026-10-07。S5-18実行・採否契約の正本 | 3章固定条件、5章loss/蓄積、6章評価・来歴、7章採否、9章受入 |
| `docs/stage5/s5-18/stage5_s5_18_summary_report.md` | 136 | 版3、最終更新2026-10-07。最終受入・引継ぎ | 1〜2章結論・条件、5〜8章評価・採否・限界、11章S5-19引継ぎ |

#### 4.12.2 S5-19が継承する確定仕様とコード監査との整合

- 【文書確認／整合】S5-18は2026-10-07にS18-6まで管理受入・クローズ。今回の条件ではCE＋positive soft Diceが一部指標を改善したが事前固定総合条件を満たさず、判定は`keep_ce`。**S5-19開始時のbase lossは`cross_entropy`**（全体管理0章・5章S5-18・D-043、S5-18管理書冒頭、全体報告1章）。S5-18の結果からcontext不足を証明しない。
- 【文書確認／整合】S5-18の固定条件：teacher v7、train_core144／validation18、sanity3はtrain_core内、internal_test18はS5-20cまで封印、固定class weight=`[0.06023312732577324, 1.9397668838500977]`。PointNeXt-S width32／expansion4／radius0.1／nsample32／SA layers2／SA residualあり／GroupNorm8、features=`intensity,confidence`、動画単位XYZ正規化、`bbox_noncontour_ignore`、window16/stride8/tail、paddingなし・physical batch1・accumulation8。AdamW lr1e-3／wd1e-4、grad clip10、seed42、augmentationなし（S5-18管理書3.1、46〜58行）。既存§4.11の固定launcher監査と整合する。**S5-19での動画単位samplerやepoch等は未承認**。
- 【文書確認／整合】既存CE群目的は `Σ CE_sum_w / Σ N_w`、`N_w=Σ_{i∈V_w} class_weight[y_i]`（S5-18管理書5.1、123〜130行）。勾配の蓄積は群normalizerで正規化（同5.3）。よってvideo等重みの平均へ無断変更しない。GT有効maskとpoint存在maskの区別は依然重要。
- 【文書確認／整合】S5-18の主評価は16/8/tailのmean probability aggregation後のvalidation指標で、TP0・AUPRC・FPR 1/5/10%でのrecall・動画別paired差、S5-17の**2D断面幾何**を補助診断に使う（S5-18管理書6〜7章）。学習中のT案と公式評価のAP差は実機照合で0.0（S5-18全体報告5章）。これを全種のlogits parityやS5-19のparity成立と読み替えない。
- 【文書確認】S5-18固定epoch5/10/20のCE＋Dice−CEのpooled AP差は約 +0.00927／+0.00937／+0.00243。動画別APの勝敗はepoch10で9勝9敗、幾何の非悪化はepoch10/20で不合格。事前固定総合基準の改善が成立したのはepoch5だけ（S5-18全体報告6章）。**Diceを無効とする証拠でも、contextが有効とする証拠でもない**。
- 【文書確認】D-036はS5-16→Step0→S5-17→S5-18→S5-19→S5-20の順序、D-038は総括管理一元化、D-039は層化軸の`gt_positive_frame_count`への変更、D-040は実測FL5例の限定用途、D-041は同一検査の複数ファイルがある状態でファイル単位を維持する判断、D-042はS5-18に限定したDice試験の許可、D-043はCE維持の決定。D-041により、動画単位paired統計は独立患者数の統計とはみなさない。
- 【文書確認】全体管理6章1383〜1388行：S5-19では`C0: contextなしの動画単位対照`、`C1: mean-context`、`C2: attention-context`を比較する方針。**full-gradientが第一選択**で、stop-gradientの2-passへ無断fallbackしない。S5-18のparity・launcher・採否規則と20 epoch案を自動転用しない。実装・実験は今回のS5-19-0では禁止。

#### 4.12.3 文書間の更新時差と残る照合

- 【更新時差】全体管理3.1（2026-09-22同期）の「Dice未実装・未採用」は当時の記録であり、2026-10-07のS5-18クローズ、5章S5-18、D-043を優先する。全体管理6章にも2026-09-29時点の準備状況が履歴として残るが、後続のクローズ記述を優先する。
- 【留保】S5-18管理書のloss数式は**S5-18用の確定契約**であり、C0/C1/C2の動画単位loss総和・正規化・gradientの最終仕様はStep 5で提案し承認を得る。固定checkpoint hashも**文字列記録のみ**を確認し、checkpointバイナリは読まない。
- 【未照合】上位資料の3ファイルを直接確認したが、S5-16 handoff指定節、S5-17 summary、S5-18詳細報告15.12〜15.17の**原文照合は次の読取り候補**。`research` ZIP内の原本集計との数値照合は今回行わない。Step 1の完了チェックは保留する。

### 4.13 S5-16・S5-17・S5-18最新判断との照合、Step 1静的監査の完了（2026-10-11 / v0.9）

#### 4.13.1 記録メタ情報とアクセス境界

- 記録者・記録日：S5-19-0調査チャット／2026-10-11（JST）。ステータス：**Step 1の静的監査完了**。
- 対象：`S5-19-0_docs_2610111837.zip`。先にZIPエントリ名・ディレクトリ構造だけを確認し、選んだMarkdownに限定して本文を読んだ。追加でアクセスした対象は`docs/stage5/s5-16/stage5_s5_16_implementation_handoff.md`（991行）、`docs/stage5/s5-17/stage5_s5_17_summary_report.md`（322行）、`docs/stage5/s5-18/stage5_s5_18_report_to_policy_chat.md`（3,383行）、既存所見を確認する`docs/stage5/stage5_pointnext_s_training_evaluation_report.md`（2,235行）。いずれも**テキスト原本**の確認のみ。研究ZIPのJSON/CSV/ログ本文、`.h5`・`.pt`・private checkpointは未読。
- 主に読んだ箇所：S5-16 2章（124〜188行）、4.2（357〜432）、6.3（609〜625）、8.1.2（707〜715）、10.0（805〜855）、10.3（894〜912）、11章（946〜953）、12.3（973〜978）。S5-17 1章・5〜9章（23〜268、311〜322）。S5-18詳細15.12〜15.17（3171〜3383）。評価レポート9.8〜9.14（1647〜2217、抜粋）。
- 根拠区分：ここに記載したS5-16/17/18の判断は【文書確認】、PointNeXt feature取得可否は既存§4.8〜§4.10の【コード確認】、改善可能性は【仮説】。評価結果は文書に記された【既存実測】であり、今回再集計はしていない。

#### 4.13.2 旧S5-16 context案との整合・更新時差

- 【文書確認】S5-16 §4.2・§10.3の1 token/window・token次元64・1層4-head attention・FiLM/head直前等は当時の**prototype／提案値**。S5-19-0の依頼書では確定しないよう明示されている。実施方針は維持するが、S5-20への採用は効果・安全性評価後に別判断（S5-16 6.3、10.3、全体管理6章）。
- 【旧想定とコード確認との差】S5-16 §8.4（738〜743行）には「encoder bottleneck注入にはOpenPoints内部修正が必要」との想定があるが、現行`encoder.forward_seg_feat`で各stageの`p/f`を返すため、**bottleneck取得そのものはOpenPoints本体修正不要**（§4.9）。**bottleneck取得と、途中注入してdecoderの実行を切り替えることは別**であり、後者はStage 5側の明示的な接続・parity設計が必要。S5-16の記述は当時の技術的見立てとして保持し、現行実装仕様とはしない。
- 【更新時差】S5-16 §8.1.2の「約4〜5 windows/video」「2〜15 tokens」は過去の概算。既存S18-4のtrain_core 630 windows/144動画（平均約4.38）が後続の確定値で、**最大window数は未確定**。概算の上限を実測最大数へ読み替えない。
- 【固定の境界】S5-16 10.3・12.3はfull-gradient優先、必要ならgradient-preservingなcheckpoint/recomputeを検討し、stop-gradient token cacheの2-passを無承認で同値fallbackとしない。`context=none`のindex/label厳密一致とfloating値の事前固定toleranceは、実装後検証すべき契約であり今回検証済みではない。

#### 4.13.3 S5-17幾何診断とS5-18最終判断

- 【文書確認／既存実測】S5-17全体報告5.3・6・8.1（149〜195、243〜249行）：S5-15 R0 best／P0のvalidation FP 525,800点のうち、GT近傍0.3%、同frameの遠方38.3%、GTの無いframe61.5%。**空間距離分類であって解剖構造分類ではない**。GT-positive frame 287の存在recallは1.0だが、GTの無い483 frameのうち470でpositive予測。いずれもS5-15旧runであり、新splitを使ったS5-18 runやS5-19の直接baselineではない。
- 【文書確認】S5-17の主(c)などは各frameの骨断面の**2D広がり**を表す。臨床FL精度の代用ではなく、S5-19の幾何評価器は副次指標（S5-17 6章、8.1）。sweep軸と骨長軸は直接対応せず、DualTrack由来の歪みの量は未計測（S5-17 1章、7章）。
- 【文書確認／既存実測】S5-18詳細15.12（3171〜3223行）の比較は固定epoch 5/10/20でCE＋Diceがpooled AP・3水準FPRでのrecallを改善し、TP0同等または減少。ただし改善の総合条件を満たしたのはepoch5のみで、幾何の非悪化がepoch10/20で不成立。15.15（3290〜3333行）は「Dice無効・将来不採用」と一般化しない文言へ修正。15.17（3368〜3383行）でS18-6最終受入・2026-10-07クローズ、D-043によりS5-19開始時は`cross_entropy`と確定。S5-18専用のparity/launcher/比較規則は自動継承しない。
- 【現行方針】S5-16の旧提案構成とS5-18の最終判断を混同しない。S5-19は同一動画のwindow間contextに限り、S5-20のtask/head変更は行わず、test・実装・学習・GPU preflightは**今回実施しない**。

#### 4.13.4 Step 1完了判定・引継ぎ

**静的監査の完了条件を満たした**：入力／window／collate／PointNeXt（stem/SA/encoder/FP/decoder/head）／train/validation/inference／loss正規化／original point aggregationのコード経路、shapeと元point対応（§4.8〜§4.11）、OpenPoints本体を変えないfeature取得の候補、旧prototypeとの差、承認済み管理書と後続判断との照合を記録した。§3のStep 1と§4.2の文書照合項目を完了扱いにする。

**Step 1完了≠後続の動作保証**：Git作業ツリー一致（実機commitはユーザー申告）、OpenPoints非選定依存ファイルの差分、実効受容野、padding構成によるlogit差、full-gradient VRAM、数値parity・checkpoint loadは未確認・未実測。これらは設計・実装後のparity／synthetic／resource verification計画に移す。private H5・checkpointやinternal_testを読む許可は出ていない。

**Step 2以降への引継ぎ**：失敗像はS5-15旧run、S5-17旧run利用、S5-18 train_core新runで出典・条件が異なる。観測とcontext有効性の仮説を混ぜず、同一window内SA/GN、動画単位正規化、GT非依存token mask、video-level shortcutの可能性を比較設計に反映する。

## 5. Step 2：既存失敗像とcontext仮説の照合【結果記録欄】

### 5.1 記録メタ情報

| 項目 | 記入欄 |
| --- | --- |
| 状態 | **完了：既存の公開可能な文書実測を出典・時差付きで再照合し、支持／反証条件とStep 5への判定論点を整理。context効果の実証は未実施** |
| 着手日／完了日 | 2026-10-11（JST） / **2026-10-11（JST）** |
| 記録者・記録日時 | S5-19-0調査チャット / 2026-10-11（JST） |
| 使用した既存報告・節・成果物 | 評価レポート9.8〜9.14、S5-14原報告H4と補足、S5-15詳細8.12.13〜8.12.21と**訂正8.14.2**、S5-16 8.1.2、S5-17全体報告5/8章、S5-18全体報告5〜8章と詳細15.12〜15.17。いずれも文書ZIP内の選定Markdown |
| 根拠区分／集計の来歴 | 【文書確認／既存実測】歴史的runの転記。【仮説】contextの改善条件・原因推測。今回の再集計・再推論はなし |
| 未確認点 | contextが原因か・改善するか、動画条件shortcutと形状識別の分離、paired指標の改善、window不一致の原因。これらは後続比較実験で検証する課題であり、Step 2の文献・既存報告照合は完了。研究ZIPのJSON・CSV・ログ本文は未読 |

### 5.2 必須論点と結果表

| 論点 | 観測事実（出典） | 想定原因（仮説） | contextが有効な条件 | 反証・悪化条件 |
| --- | --- | --- | --- | --- |
| structured FP | 【既存実測】ユーザー目視で足・頭蓋骨・腹部輪郭等へのFP（評価レポート9.10.3、2064〜2069）。S5-17旧run best/P0のFPはGTなしframe 61.5%、同frame遠方38.3%（S5-17 5.3） | 【仮説】window内で類似局所構造を識別しきれない。ただし距離分類は解剖学的原因を確定しない | 他windowに同一対象の整合した識別情報があり、contextが撮影条件の癖でなく形状識別に働く | FPの空間分布が変わらない、または別の誤検出が動画内で一貫して増える |
| FN | 【既存実測】S5-15旧runのvalidation recall best38.95%→last6.97%、TP0 1→10/18（評価レポート9.10.2）。一方、window固有の時間区間で欠落する傾向は強く支持されない（S5-16 8.1.2） | 【仮説】真のfemur情報不足・識別失敗・過学習等。context不足は未確定 | 他windowに補完可能なfemur特徴があり、FNが局所の情報欠落に由来する | 全windowで同種の見落とし、context導入後もrecall・TP0改善なし、あるいはFP低減とともにrecall悪化 |
| overlap point disagreement | 【既存実測】vote_count=2のFP disagreement34.1%対TN7.2%（S5-16 8.1.2、評価レポート9.8のH4）。exposureとFPRの因果は未立証（評価レポート9.8.2） | 【仮説】各windowの特徴が不整合で予測が変動する可能性 | prediction一致に加え、FP減少とAP・recall・paired差分が改善する | disagreement低下のみで全windowが同じ誤予測へ収束、または集約後の分類性能低下 |
| 位置・輝度・密度との関連 | 【既存実測】GT-positiveなしbinにおけるhot FPR24.7%／cold0.48%（validation grid16、評価レポート9.8.2）。intensityと画像グレー値の対応（9.10.3）。密度・方向等の因果は未分離 | 【仮説】座標・撮像条件等のshortcut。追加contextが動画特徴を記憶する恐れ | 内容依存の識別を高め、位置bin偏りやTP0の悪化を伴わない | video-level shortcut化、座標偏り・train–validation gap拡大 |
| train–validation gap / video-level shortcut | 【既存実測】S5-15旧50epochでtrain sanity recall last97.36%／validation6.97%、validation loss増加（評価レポート9.10.2）。train sanityは3動画のみ | 【仮説】過学習・分布差。動画単位tokenが検査・crop等の固有情報を学習する懸念 | C0と比較してvalidation主指標が改善し、gapの早期悪化が抑えられる | trainのみ改善／validation悪化、gap早期拡大。video数は独立検査数と同義でない（D-041） |
| multi-region動画 | 【既存実測】旧bestの動画群8対10でrecall中央値16.65%対56.52%。同一動画内2領域frame−1領域frameのrecall差は中央値−0.0046（8動画、同値1）、1領域frameに限っても当該動画群の不利が残る（S5-15 8.12.13/8.12.17、訂正8.14） | 【仮説】描出状態・撮像条件・幾何等の動画群差。領域数自体が失敗機序と証明されたわけではない | 異なるwindowに独立した対象識別情報が存在し、それを共有しても複数領域の混同や動画固有条件への過適合が増えない | 動画群ごとのpaired差が改善しない、混合tokenが複数領域を平均化し誤検出増、train側だけ改善 |
| S5-18 CE / Dice結果 | 【既存実測】固定epoch5/10/20でBのAPと3水準recallは改善、TP0同等または減少。ただし総合採用基準はepoch5だけ、幾何悪化はepoch10/20（S5-18詳細15.12・15.15・15.17） | loss変更による予測挙動の変化と、context不足は別の仮説 | S5-19ではbase CEでC0/C1/C2を公平比較。Diceとは混ぜない | `keep_ce`をcontext必要性の証明と扱う誤推論、S5-18 CE runを直接C0代用してsampler差を混同 |

**所見の一次整理（v0.9時点の履歴。後続の確定整理は§5.4〜5.6）**：S5-14補足ではvalidation内の系統的な時間方向recall低下は再現されず（評価レポート9.8.2、1821〜1828行）、明瞭windowから不明瞭windowへの単純な補完仮説は弱い。一方で、FPとoverlap不一致との関連はあるが、それがcontext不足やexposureの因果であるとは確定していない。座標偏りとvideo-level shortcutのリスクが大きい。S5-17のGTなしframeへのFPの多さはobjectnessの改善余地を示唆するが、S5-19でtask変更するものではない。**この時点のStep 2判断は保留としていたが、§5.4〜5.6で照合を完了した。**

**当時の残照合事項の解決**：S5-15詳細報告の多領域・局所失敗（§8.12.13〜8.12.21と訂正§8.14）およびS5-14 H4のdisagreement定義と分母を§5.4で照合。数値再集計・JSON読込み・GPU再推論はS5-19-0では行わない。

### 5.3 既存実測の解釈とデータ来歴の注意（2026-10-11 / v0.9）

1. 【文書確認】評価レポート9.8の初回集計には「時間経過につれてrecallが単調急落」との古い解釈があるが、**9.8.1〜9.8.2の同一動画paired再評価を優先**する。validation12比較可能動画で後半低下7、上昇5、median diff −1.2pt（評価レポート1821〜1828行）。
2. 【文書確認】座標hot/coldの単純な予測点数比8.7倍はFPR比ではない。**分母補正後のhot FPR24.7% / cold0.48%**を用い、未調整の点密度・方向等は交絡候補（評価レポート1755〜1767、1803〜1819）。
3. 【文書確認】S5-15 R0長期50epochは旧train162のW-Aで学習され、S5-17の診断もその保存済み予測を使う。S5-18はtrain_core144で新規学習。**旧runとS5-18の直接の優劣・差分をcontext効果と扱わない**（評価レポート9.10、9.14、S5-17報告2章）。
4. 【文書確認】S5-18のfixed-epoch 5/10/20とS5-17の幾何診断の対象・checkpointは異なる。S5-18の`keep_ce`は「事前固定の総合基準に達しなかった」という運用判断であり、CE＋Diceが無効／contextが必要という意味ではない。
5. 【残る問い】window-contextの性能改善を確かめるには、同じ動画単位sampler・update契約で学習したC0を新設し、C1/C2と同じvalid GT点上のAUPRC、fixed-FPR recall、paired差分およびFP・FNを評価する設計が必要。比較契約と採否閾値の確定はStep 5。


### 5.4 S5-14・S5-15原報告の精査と**後続訂正の優先**（2026-10-11 / v1.0）

**参照・来歴:** 文書ZIP内の`docs/stage5/s5-14/stage5_s5_14_report_to_policy_chat.md`（H4 639〜681行）・`stage5_s5_14_supplement_report_to_policy_chat.md`（77〜78、183〜193、369〜383行）、`docs/stage5/s5-15/stage5_s5_15_report_to_policy_chat.md`（8.12.11、8.12.13〜8.12.21、**8.14.2=3538〜3597行**）、評価レポート9.8/9.10、S5-17全体報告§5.3/§8、S5-18全体報告§5〜8。**すべて既存実行の記述的結果**であり、本段階で再集計・推論・private結果ファイル読取りは行っていない。

1. **【既存実測】overlap disagreementの厳密な意味**：S5-14 H4では`vote_count=2`において、同じ元pointに対応する**2windowの二値予測が異なる割合**をdisagreementとしている。aggregate後FPの34.1%に不一致、TNでは7.2%。一方、`vote_count=1/2`別FPRは11.88%/11.64%で近接し、**露出回数が多いほどFP増とは言えない**。時間×動画×vote-countのjoint disagreement分布は保存済み周辺集計から復元できず未検証。2値不一致率は連続logit/probabilityの乖離量とは別。
2. **【既存実測】時間的欠落の仮説は限定的**：S5-14初回の「decileに沿った単調recall低下」は後続の同一動画paired比較（比較可能validation12動画で後半悪化7、改善5、median −1.2pt）により一般化できない。S5-15の2領域群の低recallも、**window全体のTP0集中ではなく、各window内でのpartial FN**が主要な観察。よって特定windowへの単純な情報補充を第一の失敗原因とみなさない。
3. **【既存実測／探索的】2領域群は不調な動画の指標であり機序の確定ではない**：S5-15旧bestの群8対10で動画別recall中央値16.65%対56.52%。しかし同一動画内での2領域frameと1領域frameの差は一貫せず、該当動画の1領域frameのみでも低recall。旧lastは多くがfloorに達し比較が不安定。**S5-15後続の管理訂正8.14.2(6)**が明示するように、領域数の因果性を否定「証明」もできていない。
4. **【既存実測／関連】位置と輝度**：S5-14補足のGT-positiveなしbinのhot/cold FPRは24.7%/0.48%（validation、grid16）。S5-15旧bestでは動画輝度の増分寄与がフレーム内輝度より大きいが、旧lastではその関係は再現されない。一方、高輝度binで位置による予測差が大きい**関連**はbest/lastで共通（S5-15 8.12.19〜20）。`intensity`は当該データ・変換経路で画像グレー値と高相関。**因果効果の確証でもモデル座標XYZと画像XYの同一性でもない**（S5-15訂正8.14.2(4)(5)）。
5. **【重要な訂正】群差の標準化32.5%/67.5%を確定説明率にしない**：S5-15 8.12.21の「フレーム内輝度×画像端距離」の標準化で旧bestのGT-positive群間確率差が32.5%縮小したが、**追加の動画輝度軸を含む同時標準化は未実施**。後続の管理訂正8.14.2(7)(8)が「残り67.5%は少なくとも説明不能」「背景群差が小さいから校正差はない」という解釈を明示的に撤回。S5-19の根拠には「観測した軸だけでは完全に揃わなかった」という限定的な記述のみ使用する。
6. **【既存実測】過学習・shortcut**：S5-15旧50epochではtrain sanity recall97.36%に対しvalidation6.97%、TP0=10/18、validation loss悪化。ただしsanityはtrain_core内3動画。S5-15**後続管理訂正8.14.2(1)(2)**により、これは過学習・汎化不足との強い整合であり、**記憶機序の確定・全動画で一様な崩壊・閾値変更では回復不能の証明ではない**。動画単位tokenによりvideo-level shortcutが強まることはあくまで将来のリスク仮説。
7. **【既存実測】S5-17 FP距離分類の限界**：best/P0有効背景FP 525,800点のうちGTなしframe 61.5%、同frame遠方38.3%、GT近傍0.3%。解剖学的にどの器官へFPしたかの確定分類ではない。GTなし483frame中470で予測陽性、frame-level presence FPが多いことは示すが、この指標は点segmentationと別で、臨床FL精度ではない。
8. **【確定判断】S5-18のloss実験**：train_core144・別runでCE+Diceのpooled AP・fixed-FPR recallは固定epoch5/10/20でCEを上回るが、paired勝敗の不一致、幾何副次指標の悪化、総合規則未達で`keep_ce`。S5-18の数値を旧S5-15の失敗率と直接差分比較しない。context不足の証拠としても利用しない。

### 5.5 Context仮説の支持度・反証可能性・後続の比較項目

| 仮説 | 既存観測による支持 | C1/C2で改善し得る機序【仮説】 | 後続C0とのpaired検証で必要な結果【提案】 | 反証・悪化の判定【提案】 |
| --- | --- | --- | --- | --- |
| H-FP: 他windowとの共有でstructured FPを減らす | **弱〜限定的**。誤りが他構造へ発生している観察はあるが、区別可能な参照情報が他windowにある証拠なし | 同一対象の繰り返し描出からlocalな輪郭誤認を抑制 | validation AUPRCおよび固定FPR recall維持・改善と同時に、GTなしframeや遠方のFP低下、動画別paired改善 | 一致したFPが増加／FPRだけ下がりrecall低下／geometry指標悪化 |
| H-FN: 他windowの明瞭な大腿骨情報でFNを補う | **弱い**。局所時間欠落の系統性なし・動画全体でpartial FN | 他windowに識別可能な追加情報がある動画に限った補完 | FN減少、TP0非悪化、同一FPR recall・動画別paired改善。動画群ごとの差も確認 | 両群でFN同等、trainだけ改善、FP増と交換、2領域群等の悪化 |
| H-DIS: overlap予測の不一致を減らす | **限定的**。aggregate FPで二値不一致34.1%、TN7.2% | 共有特徴により境界予測や他windowとの整合を改善 | **二値不一致だけでなく**連続確率差の診断（可能なら）、AUPRC・fixed-FPR recall・FP/FNの同時改善 | 不一致のみ縮小し2windowが同じ誤予測へ収束。FP/TP0悪化 |
| H-SHORTCUT: 動画条件への過適合を強める（負の仮説） | **リスクとして強く考慮**。旧runのtrain–validation gapと座標/輝度関連は観測、context導入後の増悪は未確認 | 動画全体の位置・輝度・密度・撮像癖をtokenが学習 | 同一条件C0との差でtrain–validation gap、固定epoch、動画別pairedの悪化有無を確認 | trainのみ改善・val主指標低下・hot/cold偏り増・早期val悪化 |
| H-MULTI: 動画内複数領域の区別にcontextが効く | **未確定**。群差はあるがframe領域数の因果性なし | 対象の異なる断面に共通する識別特徴を保持 | multi-region-any-video群とそれ以外で動画paired改善の方向を確認（探索的） | 1token集約による領域混同／群差拡大。小標本で有意性を過大主張しない |

**評価上の原則:** `prediction disagreement↓`は単独の成功条件にしない。`C0(video-unit sampler, context none)`と、同一sampler・有効GT・更新単位のC1/C2を比較する。主評価はAUPRC・fixed-FPR recall・動画別paired差分とし、TP0・FP空間分布・S5-17幾何・train–validation gapを補助とする。採否閾値は**Step 5で実験前に固定**し、S5-18の閾値をコピーしない。動画数＝独立検査/患者数ではない（D-041）。

### 5.6 Step 2の結論と完了判定（2026-10-11 / v1.0）

- **【結論／文書確認】contextが不在であることはコードで確定しているが、FP/FNの原因がcontext不足であることは既存データから確定しない。** FPの別構造への誤認、overlap不一致、動画単位の難易度差を改善仮説として持つ価値はある。特定windowのFN補完仮説は弱く、shortcut悪化リスクは重要。
- **【後続の設計判断】C0/C1/C2を基本比較とする。C1の単純poolingが情報を消す可能性、C2の過学習・VRAM負荷、何も追加しないC0の可能性を開いたままStep 3〜5で検討する。** architectureの確定・学習実行の承認ではない。
- **【完了条件】要求された7論点（structured FP、FN、overlap disagreement、位置/輝度、train–validation gap・video shortcut、multi-region、S5-18 CE/Dice）を観測／仮説／改善条件／反証で追跡可能に記録した。** 新規集計、private H5/checkpoint、研究ZIPのJSON/CSV/ログ、モデル変更やテストを実施していないため、Step 2（既存失敗像と仮説の照合）は完了とする。
- **【未解消だが完了を妨げない点】個別windowに識別可能な追加情報があるか、実際にcontextが改善するか、動画条件shortcutの寄与は実験・介入なしでは決められない。Step 3の文献比較、Step 4の候補構造、Step 5の事前評価規則へ引き継ぐ。**

## 6. Step 3：関連一次文献・公式実装調査【結果記録欄】

### 6.1 記録メタ情報

| 項目 | 記入欄 |
| --- | --- |
| 状態 | **完了：原論文技術節／著者公式コードを追加照合して候補役割を切り分けた（§6.6〜6.7）。構造・実験条件は未承認** |
| 着手日／完了日 | `2026-10-11（JST）` / `2026-10-11（JST）` |
| 記録者・最終調査日 | `S5-19-0調査チャット / 2026-10-11（JST）` |
| 監査対象のStage 5 / OpenPoints版 | `6cb39dc3ae2dd09818052003ada578c9dae10db5`（ユーザー申告）/ `c237b59d1f6ca65d66bb53abed19434a2aa09eee`（GitHub取得済み） |
| 調査対象・採否理由 | PointNet・PointNet++・PointNeXt、Deep Sets、PPFNet、Set Transformer、Attention-based Deep MIL、MeteorNet、P4Transformer、PSTNet、FiLM、PointRNN。**各論文は設計要素の参考であり、すべてを学習候補にしない。** |
| 根拠区分 | 【論文確認】査読版公開ページ・arXivの原著者による概要。【公式コード確認】作者・著者が公表する実装の該当部分。【提案／推論】今回のデータへの転用可能性。本文全体・全設定を確認したと偽らない。 |
| 参照範囲・制約 | 公開Webと公開GitHubの該当ページ・一部ソースのみ。private ZIP（H5/PT/研究JSON/CSV/ログ）を開かず、追加集計・モデル実行なし。確認日はすべて2026-10-11。 |
| 今後の確認事項 | §6.6で代表3手法の原論文技術節・公式コード（PPFNetは原著コード未特定）を精査し、§6.7の結論をStep 4の具体仕様へ引き継ぐ。 |

### 6.2 比較範囲と既存PointNeXt-Sの位置づけ

- **【Step 1のコード確認】**現行PointNeXt-Sは同一window内部でFPS/Ball Queryによる階層的な局所集約を行い、PointNeXt-S＋GroupNorm8によりwindow内部の分布統計にも依存する。しかし**異なるwindow間のforward featureは共有しない**。既存のprobability mean aggregationは予測後処理である。
- **【Step 2の既存実測・仮説】**window間disagreementはFPで相対的に高いが、因果性未立証。明瞭windowから不明瞭windowへの補完を示す強い証拠はなく、video-level shortcut・過学習は重要リスク。**他領域へのstructured FPの原因がcontext不足と断定しない。**
- **【比較の主軸】**C0（何も共有しない）、C1（window特徴を軽量poolして共有）、C2（window token間attention）。比較のためにwindowを拡大する案も残すが、事前に採用する構造は決めない。異なる動画間のtoken共有、GT/labelを用いるtoken化は対象外。
- 現行のtrain_coreは**630 windows / 144 videos**、平均4.38 window/video（既存集計）。attentionの集合サイズ`M`は平均的には小さいが最大`M`は未確認。**token間演算より、M個のPointNeXt全段activationをfull-gradientで保持する方が支配的かもしれない**という仮説を維持する。

### 6.3 公開一次資料の比較（確認日 2026-10-11）

以下の「転用」は**設計上の類推／提案**であり、S5-19での性能向上を実証するものではない。節・行番号を確認できたコードのみ具体的な該当箇所を記す。

| 原著研究（年） | 一次論文・著者の実装 | 関連するarchitecture／確認箇所 | S5-19への転用候補【推論】 | 本データとの相違・注意 |
| --- | --- | --- | --- | --- |
| **PointNet**（Qi et al., CVPR 2017） | [CVF原論文](https://openaccess.thecvf.com/content_cvpr_2017/html/Qi_PointNet_Deep_Learning_CVPR_2017_paper.html) / [著者公式](https://github.com/charlesq34/pointnet) / [著者解説Fig.2](https://web.stanford.edu/~rqi/pointnet/) | 各点MLP → symmetric max poolによるglobal shape feature → segmentationで局所特徴とconcat（著者Fig.2） | 全window特徴を要約して各windowの点特徴へ戻すという**単純なglobal-local fusionの参考** | 静的な1形状内のglobal融合で、別windowや超音波の曖昧な描出を直接扱っていない。maxはartifactに支配され得る |
| **PointNet++**（Qi et al., NeurIPS 2017） | [arXiv原論文](https://arxiv.org/abs/1706.02413) / [公式実装](https://github.com/charlesq34/pointnet2) | 階層的Set Abstraction、multi-scale grouping、segmentation用Feature Propagation（論文概要／公式） | 既存backbone内部で得られるcontextと、追加すべきwindow間情報を分けて考える | 本来は空間近傍の階層化。pseudo-3D座標の不確かさや別windowへの対応付けは解かない |
| **PointNeXt**（Qian et al., NeurIPS 2022） | [査読版原論文](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9318763d049edf9a1f2779b2a59911d3-Abstract-Conference.html) / [公式](https://github.com/guochengqian/PointNeXt) / [実機対応OpenPoints pointnext.py](https://github.com/guochengqian/openpoints/blob/c237b59d1f6ca65d66bb53abed19434a2aa09eee/models/backbone/pointnext.py) | training/scale設計、SA、encoder/decoder、局所集約。**実装詳細はStep 1 §4.8〜4.13に記録済み** | 現行特徴`[B,32,N]`、bottleneck等をどこから取得可能かの基準 | S3DIS等の改善はpseudo-3D超音波への性能保証ではない。既存architecture自体を不必要に再実装しない |
| **Deep Sets**（Zaheer et al., NeurIPS 2017） | [arXiv原論文](https://arxiv.org/abs/1703.06114) / [著者公式](https://github.com/manzilzaheer/DeepSets) | 集合に対するpermutation-invariantな`ρ(Σ φ(x_i))`型の要約、permutation-equivariant設計（原論文概要） | **C1**：単純なmean / sum / maxとMLPという軽量な動画集合context。集合順序への依存を明示できる | sumはwindow数/重複に依存し、meanは希少なfemur情報を薄め得る。順序依存情報は別に設計すべき |
| **PPFNet**（Deng et al., CVPR 2018） | [CVF原論文](https://openaccess.thecvf.com/content_cvpr_2018/html/Deng_PPFNet_Global_Context_CVPR_2018_paper.html) / 公式実装は今回**未特定** | 複数local patch特徴→global max pooling→local descriptorへ結合（原論文概要・構造図） | **C1に最も近いglobal-to-local feature feedback**。単純poolingが妥当な比較対象になる | 3D point correspondenceを対象とした幾何descriptorであり、frame-order／window分割・超音波segmentationではない。局所強反応/誤検出の伝播に注意 |
| **Set Transformer**（Lee et al., ICML 2019） | [arXiv原論文](https://arxiv.org/abs/1810.00825) / [著者公式](https://github.com/juho-lee/set_transformer) / [modules.py](https://github.com/juho-lee/set_transformer/blob/master/modules.py) | SAB（token相互作用）、ISAB（inducing点を経由）、PMA（学習可能なseedで集合をpool）。公式`modules.py:35-63`, `models.py:30-44`を確認 | **C2**：window tokenを相互参照し、必要なら複数token/attention poolingを検討可能 | 論文は一般集合を想定。**公式`modules.py`の該当forwardにはvariable-length padding mask処理なし**。S5-19では独自maskとpositionを定義する必要。ISABはMが小さいなら必須でない |
| **Attention-based Deep MIL**（Ilse et al., ICML 2018） | [PMLR原論文](https://proceedings.mlr.press/v80/ilse18a.html) / [著者公式](https://github.com/AMLab-Amsterdam/AttentionDeepMIL) / [model.py](https://github.com/AMLab-Amsterdam/AttentionDeepMIL/blob/master/model.py) | instanceごとにscoreを付与してsoftmax-weighted sumを取るattention pooling。公式`model.py:38-50,110-123` | 1 token/windowへ圧縮する際、少数の特徴点に重みを置ける候補。固定mean/maxとの差を機構面で比較 | 元論文は**bag-level supervised MIL**、本件はpoint-wiseラベル。attention weightがfemurへ向く保証なし。GT由来の点選択・teacher mask使用不可。学習可能性・過学習の検討が必要 |
| **MeteorNet**（Liu et al., ICCV 2019） | [arXiv原論文](https://arxiv.org/abs/1910.09165) / [著者公式](https://github.com/xingyul/meteornet) | frame間のspatiotemporal neighborhoodを直接作り、点ごとに時空間特徴を集約（論文概要） | 別観測で見える局所情報を参照するという考え方。時間近傍制約が将来の対照になる | 本件は連続する撮像断面をpseudo-3Dへ投影。元研究の**動的3D点群の時間対応・距離の意味**をそのまま前提としない。大きなbackbone変更を要するため初期候補ではない |
| **P4Transformer**（Fan et al., CVPR 2021） | [CVF原論文](https://openaccess.thecvf.com/content/CVPR2021/html/Fan_Point_4D_Transformer_Networks_for_Spatio-Temporal_Modeling_in_Point_Cloud_CVPR_2021_paper.html) / [著者公式](https://github.com/hehefan/P4Transformer) | Point 4D convolutionで局所時空間を埋め込み、Transformerで動画全体の特徴間相互作用を行う（原論文概要・README） | **動画単位で異なる局所領域をattentionで参照する設計原理** | 動的点群、運動・追跡問題が中心。大量のlocal spatiotemporal tokenと計算/実装負担。S5-19ではPointNeXt置換や全点cross-frame attentionを直ちに採用しない |
| **PSTNet**（Fan et al., ICLR 2022） | [arXiv原論文](https://arxiv.org/abs/2205.13713) / [著者公式](https://github.com/hehefan/Point-Spatio-Temporal-Convolution) | spatial featureとtemporal convolutionを分離する階層的な点群sequence処理（原論文概要・README） | temporal orderを重要な別情報として取り込む考え方の参考 | 時空間近傍と動きの前提がpseudo-3D ultrasoundとは異なる。モデル変更量が多く初回C0/1/2からは除外する方針案 |
| **FiLM**（Perez et al., AAAI 2018） | [arXiv原論文](https://arxiv.org/abs/1709.07871) / [著者公式](https://github.com/ethanjperez/film) / [filmed_net.py](https://github.com/ethanjperez/film/blob/master/vr/models/filmed_net.py) | 条件ベクトルから`γ,β`を生成し`γ ⊙ h + β`。公式`FiLM.forward:18-26`を確認 | Contextをper-point featureへ戻す**fusion候補**。`γ=1,β=0`ならidentity（初期化方法は今回独立に設計） | 原論文は画像における外部条件付きvisual reasoning。動画特徴からγ/βを生成するのは本件への応用であり、効果・shortcut抑制は未実証 |
| **PointRNN**（Fan & Yang, 2019） | [arXiv原論文](https://arxiv.org/abs/1910.08287) / [著者公式](https://github.com/hehefan/PointRNN) | PointRNN/GRU/LSTMで点座標と隠れ状態を連続時刻間で伝播（論文概要） | 相互作用ではなくrecurrent message-passingという将来的な比較範囲を把握 | 動的点群予測・causal recurrence中心。**offline**で全window利用可能な本件には逐次制約の利点が薄く、対応付け・状態保持のコストも増す |

**資料読取りの粒度**：本サイクルでは各一次論文の原著者の公開概要／出版社の概要・図、および関連する作者公式GitHubを照合した。**Set Transformer、Attention MIL、FiLMについては具体的な公式コードの該当関数まで読んだ**。PPFNetの作者公式実装の所在と、時空間各論文の論文本体の詳細な実験節は未確認であり、Step 3完了前に必要性を再評価する。

### 6.4 C0 / C1 / C2 と文献の対応：比較上の意味

| 対照条件 | 直接関連する一次研究 | 文献が支持すること | **文献からは断定できないこと** |
| --- | --- | --- | --- |
| **C0: contextなし** | PointNet++ / PointNeXt | 階層局所集約を用いた点特徴抽出は既に実装済み。video-unit sampler自体の差を識別する基準になる | 「このデータでは追加context不要」という性能結論。**新しいC0 runを用意する必要**がある |
| **C1: pooled context** | Deep Sets / PointNet / PPFNet | pooling + broadcast/concat/MLPはattention不要の具体的・軽量なglobal-to-local経路 | meanが少数femur信号を十分に保持する、maxがstructured FPを避ける、window重複の影響がない、といった性能保証 |
| **C2: window attention context** | Set Transformer / Transformerのself-attention | window token間で学習可能な選択的相互作用を行える。PMAやISABはより一般的な集合モデルの構成要素 | M≈4.38の今回、C1より改善すること。**token化で既に失った点情報をself-attentionが復元できるとは限らない**。公式mask対応の流用も不可 |
| **C1/C2共通のfusion** | PointNet / PPFNet / FiLM | 全体情報を元の局所特徴に返すためのconcatまたはaffine modulationを実装できる | FiLMがconcatより良い、identity-initが最適、特定のfusionが過学習を防ぐ、という結論 |
| **初回の学習候補に含めない参考** | MeteorNet / P4Transformer / PSTNet / PointRNN | 点群sequenceで局所領域とframe間の情報を扱えること | pseudo-3Dの時間座標を運動時間・物理的距離として扱えること。既存PointNeXt-Sを全面置換すべきという根拠 |

#### 6.4.1 少数の大腿骨特徴とpoolingの限界【論文からの類推・未検証】

`H_w ∈ R^{N_w×D}`から`1 token/window`へ圧縮する場合を考える。大腿骨に関係する点の割合を`r`、背景特徴の平均を`μ_b`、大腿骨特徴の平均を`μ_f`とすると、**特徴分布を二群の混合とみなす単純な思考実験**では`mean(H_w) ≈ (1-r) μ_b + r μ_f`となる。`r`が小さければ差分は`r(μ_f−μ_b)`程度となり薄まる（**実測されたrやfeature分離量ではない**）。

`max`は希少な強い応答を残せる反面、頭蓋骨・足・artifactなどの背景点が同じchannelで最大となる場合がある。学習可能pooling（MILやPMA）は重みを適応できるが、**誤った高重みやvideo shortcut**も学習できる。単なる`1 token → Self-Attention`は元の希少点情報が既に消えていれば取り戻せない。これを理由に、**attention採用ではなくtoken化自体を公平な比較軸とする**。

#### 6.4.2 順序・mask・overlapについて【Stage 5固有の制約】

- Deep Sets / Set Transformerの基本的な集合処理は入力の順序に依存しない。frame_orderの情報が必要なら**別途明示的にposition/relative window表現を与える**ことになる。frameの順序はあるが、sweep方向と骨長軸は同一でなく、DualTrackに歪みがある。
- Set Transformer**著者公式`modules.py`は可変長window tokenのpadding maskを考慮した形ではない**。S5-19で採用するなら`M`のmask、padding tokenへの不変性、異なる動画の相互作用禁止を独自の契約で実装・テストする必要がある。
- `overlap`する元pointは複数window tokenに寄与する。window tokenを平均するC1は「元pointを一意にして平均すること」と一般には異なる。`point_indices`を使った重複重みの補正を行うかどうかは**Step 4で明示的に決定**する（GTに依存しない）。
- Attention MILの公式実装はbag-levelの確率予測を目的とするため、**点ラベル/teacher maskを使ってattention重みを生成する移植は行わない**。PointNeXt featureから学習可能なweightを作る場合も、その勾配とvalid maskの定義を別途扱う。
- 原用途は**offline inference**であり、PointRNN式のcausal制約や時刻方向を固定した片方向伝播を最初から仮定する必要はない。

### 6.5 ここまでの設計原理と保留点（Step 4への仮引継ぎ）

1. **【暫定的な第一比較軸】** C0対C1（単純なglobal pooled window context）は最小の追加情報共有の効果を検証できる。C2を同時に比較する理由は、**同じtoken表現を用いた選択的な参照関係が、単なる平均を超えるか**を独立に問えるためである。これは**実装・採用の結論ではない**。
2. **【情報保持】** 比較するtoken化はmean、mean+max、必要に応じattention pooling/少数multi-tokenの順に検討し、モデル複雑化の前に希少femur特徴の欠落とartifact優先の両リスクを把握する。比較候補を増やしただけ全部学習する計画にはしない。
3. **【fusion】** concat+MLP / additive-gated residual / FiLMを検討する。FiLMは**公式定義として**`γh+β`であり、zero-initで全パラメータをゼロにしても`γ=1`でなければidentityにならない。identity-init/zero-output residualを形と勾配ごとにStep 4で比較する。
4. **【時間系モデルを見送る理由】** raw動的3D点群の時空間neighbor/PointRNN、4D convolutionは、PointNeXt-Sの特徴取得と結合するより改修が広く、pseudo-3Dの時間距離の正当性も別に必要。S5-19の初回C0/C1/C2の**直接の学習候補からは除く方向の提案**（管理側の確定判断ではない）。
5. **【v1.1時点の残る文献確認（後続で対応）】** PPFNetのglobal feature戻し方の一次記載、Set Transformerのpooling/mask対策を§6.6で追加確認した。point sequence研究の詳細な動作は今回は広げず、原論文の概要に記載される前提までの参照にとどめた。論文実験の性能を今回の期待改善率へ外挿しない。

**このv1.1時点の完了ゲートは未達だった。** 追加調査により§6.6〜6.7で必要な技術確認を補い、**v1.2でStep 3を完了**した。

### 6.6 追加精査：PPFNet／Set Transformer／Attention MILの計算経路（2026-10-11、一次資料確認）

この小節は**原論文の本文・図と著者の公開コードで直接確認した内容**に限定する。以下の`S5-19への置換例`は**【提案／推論】**であり、原著の構造をそのまま実装したと解釈しないこと。原論文は公開PDFの技術節・図を確認。ソースコードは公開GitHubの指定Pythonファイルのみ参照した。外部プロジェクトファイル・privateデータは参照していない。

#### 6.6.1 PPFNet：global featureをlocal featureへ明示的に戻す

- **【論文確認】**Deng et al., *PPFNet: Global Context Aware Local Features for Robust 3D Point Matching*, CVPR 2018： [原論文（CVF）](https://openaccess.thecvf.com/content_cvpr_2018/html/Deng_PPFNet_Global_Context_CVPR_2018_paper.html)、[公開PDF](https://arxiv.org/pdf/1802.02669)、§4「Network architecture」およびFigure 2（PDF p.3–4、本文の掲載位置はPDF通しページ2–3）。確認日：2026-10-11。
- **【論文確認】**同一3D fragmentから選んだ複数patchを、重み共有のmini-PointNetで別々に特徴化。patchごとのlocal featureを**dimension-wise max pooling**し、fragment global featureを生成。そのglobal featureを**全local featureにconcat**し、MLPで各patchの最終descriptorを生成する。図と本文がこの順序を一致して示す。
- **【注意】**原著の目的は3D点群fragment間の対応を識別するdescriptorとN-tuple loss。S5-19は同一動画window間の特徴共有とpoint-wise segmentationであり、loss・入力patch・法線/PPF記述子は直接転用しない。PPFNetのglobal featureは**同じfragment内**の複数patchから作る。**異なるwindowのfeature共有は今回の応用側で新たに定義する。**
- **【公式実装の状態】**この調査で**著者の公式実装を確証できなかった**。原論文本文とFigure 2の記載を根拠として採用し、未確認コードの具体的なAPIや性能を述べない。存在しないと断定もしない。
- **【S5-19への置換例・提案】**各windowの特徴要約`t_w ∈ R^d`から`g=elementwise_max(t_1,…,t_M) ∈ R^d`を作り、各点特徴`H_w ∈ R^{N_w×D}`に`broadcast(g)`をconcatしてadapter内で融合する。`max`に代えて`mean`を用いるC1も独立した比較候補。**pooling位置（点内とwindow間）を混同しないこと**。

#### 6.6.2 Set Transformer：要約tokenとwindow別更新を明確に分離

- **【論文確認】**Lee et al., *Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks*, ICML 2019、[原論文（PMLR）](https://proceedings.mlr.press/v97/lee19d.html)、[原論文PDF](https://proceedings.mlr.press/v97/lee19d/lee19d.pdf)、§3.1–3.3（特に式(8)〜(12)、Figure 1）。確認日：2026-10-11。
- **【公式コード確認】**[著者リポジトリ](https://github.com/juho-lee/set_transformer)の[`modules.py`](https://github.com/juho-lee/set_transformer/blob/master/modules.py)（取得時blob `3b7e698e14ef7b8e1ea0c419fe51d93e3ee04bf5`、`SAB:35–41`、`ISAB:43–53`、`PMA:55–63`）、[`models.py`](https://github.com/juho-lee/set_transformer/blob/master/models.py)（blob `983154383b78672ff9ce0c2a8ee3ff71597206a9`、`DeepSet:25–27`、`SetTransformer:30–44`）。
- `SAB(X)=MAB(X,X)`は集合`X∈R^{M×d}`から**要素数Mを維持した**contextualized特徴を返す。`ISAB`は学習可能な`m`個のinducing vectorsを経由した**要素数Mを維持する**相互作用であり、原論文の計算量は`O(Mm)`（次元等を省略）。`PMA_k`は**`k`個のseed queryによりM個の要素からk個の集合要約を生成**する。`PMA_k`単体は元のM windowそれぞれに対応したfeatureを返さない。
- **【実装上の制約】**確認した`modules.py`の`MAB.forward(Q,K)`には`key_padding_mask`等の引数・処理がない。`PMA/SAB/ISAB`を可変Mの動画batchにそのまま投入するとpadding tokenを排除する契約を満たさない。S5-19へ導入するなら独自mask処理、全padding時の振舞い、別動画との分離、位置情報の契約とsynthetic testが必要。
- **【S5-19への置換例・提案】**window内の`N_w`点から`k`個のtokenを抽出する技術候補にPMAを使う（実点だけをキーにするmask必須）。これと独立に、window token間の**per-window context**を返す機構にSAB型attentionを使う。`M`が小さい現状では、ISABの演算量面の利点を先に仮定しない。

#### 6.6.3 Attention-based Deep MIL：単一の重み付き要約を作る

- **【論文確認】**Ilse et al., *Attention-based Deep Multiple Instance Learning*, ICML 2018、[原論文（PMLR）](https://proceedings.mlr.press/v80/ilse18a.html)、[原論文PDF](https://proceedings.mlr.press/v80/ilse18a/ilse18a.pdf)、§2.3–2.4の式(5)〜(9)。確認日：2026-10-11。
- **【公式コード確認】**[著者リポジトリ](https://github.com/AMLab-Amsterdam/AttentionDeepMIL)の[`model.py`](https://github.com/AMLab-Amsterdam/AttentionDeepMIL/blob/master/model.py)（取得時blob `e99adc74d63240c637f3a1ec3174c4a2d9f1aa26`、`Attention.forward:38–54`、`GatedAttention.forward:110–128`）。instance次元へ`softmax`し、その重みで特徴の加重和を計算することを確認。
- **【論文確認】**`H={h_i}`に対して`a_i=softmax_i(wᵀ tanh(V h_i))`、`z=Σ_i a_i h_i`。gated variantではスコアに`tanh(Vh_i)⊙sigmoid(Uh_i)`を用いる。出力`z`は**集合全体の要約**であり、window token間でwindow別の参照ベクトルを更新するSABとは役割が異なる。
- **【S5-19への置換例・提案】**PointNeXt decoder特徴`H_w∈R^{N_w×D}`から、推論時も取得できるfeatureのみでattention scoreを計算し、実点についてのみ正規化して`t_w∈R^D`を生成する。**teacher label／annotation由来`valid_mask`をattention scoreやpoint存在maskに利用しない。**
- **【制限・未検証】**元論文はbag-level supervision。point-wise CEを用いる本件にそのまま学習効果が移る証拠はない。学習重みは大腿骨でなくartifactへ集中する可能性もある。`1 token/window`への不可逆な情報圧縮も解消しない。

#### 6.6.4 用途の異なるattentionを同列に扱わないための比較

| 機構 | 集合の入力→出力 | 主目的 | 本件での位置づけ | 直接根拠 |
| --- | --- | --- | --- | --- |
| Mean/Max pooling | `N_w×D → D` | 不変な要約 | window内token生成、またはM windowのglobal要約 | PointNet/Deep Sets/PPFNet |
| MIL attention pooling | `N_w×D → D` | 学習可能な重み付き要約 | 希少なpoint特徴を保持し得るtoken化候補（未検証） | Ilse §2.4 / `model.py` |
| PMA（k seeds） | `N_w×D → k×d` | 学習可能な1個/複数要約 | 少数multi-token生成候補。**kは残すtoken数** | Lee §3.2 / `modules.py` |
| SAB | `M×d → M×d` | 各要素の相互作用 | windowごとに異なるC2 context | Lee §3.1 / `modules.py` |
| ISAB（m inducing vectors） | `M×d → M×d` | 間接的相互作用の計算軽減 | 将来Mが大きい場合のみ再考 | Lee §3.1 |
| PPFNet式concat+MLP | `(local D, global d) → local D'` | 局所への全体情報再投入 | C1のfusion構造の参考（出力identityは別途設計） | Deng §4/Fig.2 |

**【注意】**`N_w`はwindow内point数、`M`は動画内非空window数。attention poolingの計算負荷は点数`N_w`側、SABの負荷はwindow数`M`側に発生する。**少数windowのtoken間attentionが軽くても、全window PointNeXt計算グラフの保持メモリが軽いとは限らない。**

### 6.7 Step 3の比較総括・完了判定（2026-10-11）

1. **【一次資料により支持】**全体をpoolingした情報を個別の局所特徴へ戻す単純機構（PointNet/PPFNet）と、集合内要素を選択的に更新する機構（Set Transformer）を**異なる設計選択肢**として比較できる。前者を先に評価すべきという判断は本件の実装容易性からの**【提案】**であって、原論文が本データでの優位性を証明してはいない。
2. **【一次資料により支持】**PMA/MILは主に**token生成**のための候補、SABは**window間通信**のための候補。両者を「attention」1条件に統合しない。C0/C1/C2の主比較ではまず**同じtokenizer・fusion**を使い、context operatorの差を分離する。
3. **【Stage 5固有の条件】**少数femur点のmean希釈、maxのstructured FP/artifact偏重、attention poolingの学習偏り、overlap重複、frame_order位置情報、pseudo-3D歪み、variable M mask、GT mask漏洩、video-level shortcutを設計上の必須確認項目としてStep 4へ渡す。
4. **【単純な代替】**単純なwindow拡大は元のPointNeXt-Sの局所受容範囲・sampling・point exposureまで変えるため、C1/C2との同条件対照ではない。必要なら別の補助候補として比較。MeteorNet/P4Transformer/PSTNet/PointRNNのようなmotion／時空間点群モデルは、今回のpseudo-3Dに物理的なtime/motion近傍を仮定しない限り初期実装候補へ加えない。
5. **【確認限界】**PPFNetの公式コードは未特定のため原論文§4/Fig.2で根拠を確保した。Point sequence論文は原論文の公開概要と著者公式リポジトリの入口までの確認にとどめ、内部実装の一般化は主張しない。PyTorchでの具体的なmask・zero-init・gradientなどは原著コードの採用契約ではなく**Step 4／Step 6で本件向けに設計・検証する**。

**Step 3完了判定【文献調査スコープ内で完了】：** 選定した主要カテゴリを公開一次資料で比較し、C0/C1/C2・token化・fusion・時空間モデルの役割と本件への非同一性を記録できた。未取得のPPFNet公式コードの存在調査を無制限に続けず、必要な処理構造は原論文から確認済みとして扱う。**Step 3の完了はarchitecture採用・性能改善・コード実装の承認ではない。** 次はStep 4で具体的なshape・式・インターフェースを比較する。

### 6.8 補足調査：2023〜2026年のwindow間feature共有／点群時系列研究（2026-10-11）

**記録メタ情報**：調査日 2026-10-11（JST）、版 v1.3、状態【公開一次資料に基づく補足調査／Step 3完了後の追加確認】。対象は2023〜2026年の論文。研究の一般的な性能主張を本件の改善根拠とはしない。公式実装の有無・完全再現性は今回は選定条件としない。査読会議論文・著者の公開論文／出版社の論文ページを中心に確認。本文詳細を未監査の論文は公開abstract等に基づく説明とする。

**最重要の区別**：以下の文献は、(a) **単一の3D点群内部を幾何学的window/patchへ分割**し層間で相互作用させる方法と、(b) **時間方向の複数point-cloud frameのfeatureを伝播**する方法とに大別される。S5-19が対象にする「**同一動画のframe_order由来16-frame overlap windowを既存PointNeXt-Sで独立抽出後、同一動画内だけで情報共有する**」構造と、厳密に一致する既定の手法を今回の簡易調査で確認したわけではない。

| 一次文献 | 年 | 分割・特徴共有の機構（確認範囲） | S5-19への関連／重要な相違 | 確認した公開ソース |
| --- | --- | --- | --- | --- |
| **Swin3D: A Pretrained Transformer Backbone for 3D Indoor Scene Understanding** | 2023 | 3D sparse-voxelのshifted-window Transformer。分割境界を変えて局所attention間の情報経路を接続 | 空間window跨ぎの発想は近いが、frame_order由来の動画windowではなくbackbone自体の置換方向 | [著者らの原実装・論文案内](https://github.com/microsoft/Swin3D)、[原論文](https://arxiv.org/abs/2304.06906) |
| **OctFormer: Octree-based Transformers for 3D Point Clouds** | 2023 | octreeに沿った固定点数windowとdilated octree attentionで空間的参照範囲を拡大 | 点数可変性・局所と広域の交換方法が参考。ただしoctree前提であり、既存動画window単位のtoken通信とは別 | [原論文](https://arxiv.org/abs/2305.03045)、[著者プロジェクト](https://wang-ps.github.io/octformer) |
| **Point Transformer V3: Simpler, Faster, Stronger** | 2024 | serialized point patch内attentionと、分割のshift／order変更によるpatch間の情報交換。論文§4.2/Fig.5でShift Dilation, Shift Patch, Shift/Shuffle Orderを比較 | patch interactionと現行16-frame overlap aggregationは別物。PTv3置換の設計参考だが初回context armへの直移植とはしない | [原論文§4.2/Fig.5](https://arxiv.org/pdf/2312.10035)、[論文ページ](https://arxiv.org/abs/2312.10035) |
| **LION: Linear Group RNN for 3D Object Detection in Point Clouds** | 2024 | 点群をwindow/group単位に整理し、線形RNN系でより広い空間グループの情報を統合 | attention以外の通信方式。3D物体検出のための空間groupであり、短い動画window数の本件では計算上の利点が不明 | [NeurIPS一次論文ページ](https://proceedings.neurips.cc/paper_files/paper/2024/hash/189699197ead7a012c7fa4cdc4cc413d-Abstract-Conference.html) |
| **Mamba4D: Efficient 4D Point Cloud Video Understanding with Disentangled Spatial-Temporal State Space Models** | 2025 | frame内Spatial Mambaとframe間Temporal Mambaを分け、動画系列へ長期特徴を伝播 | 点群の動画間伝播という目的が近い。ただし真の4D運動系列を扱い、S5-19の平均約4.38 windows/videoに長系列SSMが適するかは未検証 | [CVPR 2025原論文ページ](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_Mamba4D_Efficient_4D_Point_Cloud_Video_Understanding_with_Disentangled_Spatial-Temporal_CVPR_2025_paper.html) |
| **Adapting Pre-trained 3D Models for Point Cloud Video Understanding via Cross-frame Spatio-temporal Perception（Point-CSA）** | 2025 | Point Tube AdapterとGeometric Constraint Temporal Adapterでpretrained静的3Dモデルに短・長期frame情報を追加 | 既存PointNeXt-Sにadapterを挟む方針と特に近い。ただし動作・ジェスチャ認識が中心で、物理的点追跡や幾何の制約をpseudo-3Dへそのまま採用しない | [CVPR 2025原論文ページ](https://openaccess.thecvf.com/content/CVPR2025/html/Lv_Adapting_Pre-trained_3D_Models_for_Point_Cloud_Video_Understanding_via_CVPR_2025_paper.html) |
| **4DSegStreamer: Streaming 4D Panoptic Segmentation via Dual Threads** | 2025 | geometry/motion memoryをframe間で保持し、次frameの知覚へ利用 | 単純なwindow tokenのかわりに持続memoryを使用する代替思想。ただし本件はoffline・非因果推論で、streamingやmotion補償を必須としない | [ICCV 2025原論文ページ](https://openaccess.thecvf.com/content/ICCV2025/html/Liu_4DSegStreamer_Streaming_4D_Panoptic_Segmentation_via_Dual_Threads_ICCV_2025_paper.html) |
| **Density-aware global–local attention network for point cloud segmentation** | 2026 | 密度に応じた局所attention windowの割当てとglobal–local情報融合。小規模クラスへの対処を議論 | 希少なfemur特徴の希釈という**設計上の懸念**に関連するが、動画window間通信の直接的先行例ではない | [Image and Vision Computing誌の一次出版者ページ](https://www.sciencedirect.com/science/article/pii/S026288562500410X) |

**今回の補足調査からの判断【推論・提案であり実証結果ではない】**：

1. **window境界を動かす発想**（Swin3D/OctFormer/PTv3）は既存のoverlap windowを再利用する補助的な設計候補になる。ただし、元PointNeXtの入力点／受容野／exposureを変える案と、独立forwardのままfeatureを交換する案は別条件。
2. **既存3D backboneに時間方向の情報を後付けする発想**としてPoint-CSA、**空間処理と時間処理の分離**としてMamba4DがS5-19と特に近い。いずれもvideo recognitionや4Dデータの前提を持ち、pseudo-3D超音波のsweepや断面移動を物理motionと同一視できない。
3. **attention以外の線形通信**（LION/Mamba4D）は長いwindow/token系列で有力になり得るが、本件の非空window数は平均約4.38であり、線形計算量を理由に最初から導入する根拠は弱い。最大M、PointNeXt activation保持量は未確認。
4. 2026年のglobal–local／密度依存方式は少数点の情報損失を議論する手掛かりだが、**構造を採用すればfemurのFP/FNが改善するとの証拠ではない**。
5. **Step 4への引継ぎ**：比較の主軸は引き続きC0:none／C1:単純global context／C2:token attentionとし、近傍共有・repartition/shift・temporal adapterは『必要に応じた代替・将来の拡張』とする。旧1-token/window・64次元・FiLM等は未確定。Point-CSAとPTv3を引用しても本Stepでarchitectureを確定しない。

**確認範囲・留保**：簡易サーベイであり網羅的な系統的レビューではない。特に原論文本文のすべての式・ablation・細部実装は未精査。今回閲覧したソースは公開情報のみ。research ZIPのJSON/ログやH5/pt/private成果物を開いておらず、実装・テスト・新集計・GPU preflightは未実施。

## 7. Step 4：候補architectureと挿入位置の仕様化【結果記録欄】

### 7.1 記録メタ情報

| 項目 | 記入欄 |
| --- | --- |
| 状態 | **完了：初回architectureとConfig論理仕様・理論コストの文書整合確認まで。実装・実測は含まない（§7.24）** |
| 着手日／完了日 | `2026-10-11（JST）` / `2026-10-12（JST）` |
| 記録者・記録日時 | S5-19-0調査チャット／2026-10-11（JST） |
| 前提としたコード・論文の版 | Stage 5 `6cb39dc3ae2dd09818052003ada578c9dae10db5`（ユーザー申告）、OpenPoints `c237b59d1f6ca65d66bb53abed19434a2aa09eee`、§4.8〜4.13および§6（2026-10-11の公開一次文献） |
| 根拠と未計測仮定 | 【コード確認】window処理・feature/head経路・aggregation；【論文確認】PointNet++/PointNeXt/PTv3/Point-CSA、Deep Sets/PPFNet/FiLM/Attention MIL；【提案】共通video wrapper、C0 passthrough、C1のcontext/fusion。数値parity・VRAM未測定 |
| 後続への引継ぎ | Step 5：Batch Size・学習量・seed・loss正規化・評価採否。Step 6：初期化数値・LN epsilon・adapter/mask/Config・checkpoint実装・parity/勾配/VRAM計画。後続独立実験：自己除外fallback。初回の構造・Config論理契約は§7.23まで確定 |

### 7.2 構造を比較する軸

1. **入力特徴／token化**：どの層の点特徴を使うか、valid-point mask、mean/max/mean+max/learned pooling、1 tokenと複数token、少数の骨点が埋もれるリスク、GT非依存。
2. **位置情報**：window order・center frame・正規化temporal position・relative distance・overlap ratio・pseudo-3D座標。sweep軸に物理的な骨長軸の意味を仮定しない。
3. **context範囲**：全window、近傍、global pooling、causalの必要性。offline inferenceの条件を優先。
4. **context処理**：C0 none／C1 mean／C2 attentionについて正確な式・mask・Q/K/V・次元・head数・残差・normを記述。
5. **fusion**：concat+MLP、additive/gated residual、FiLM、cross-attentionのうち必要最小限を比較。zero/identity-init時の既存出力との一致と勾配を考慮。
6. **挿入位置**：A decoder最終feature/head直前、B encoder bottleneck、C decoder中間段をfeature resolution・次元・受容野・点対応・コスト・転移重み・移植性で比較。
7. **勾配**：原則`window features → token → context → fusion → segmentation`のfull-gradient。stop-gradient cacheは別実験条件。
8. **実装境界**：PointNeXt固有処理はadapterに閉じ、tokenizer/context/fusionをbackbone非依存にすることを優先。内部修正が必要なら理由と最小変更箇所を明示。

### 7.3 候補比較表・式の予約

| 候補 | token・context・fusionとshape | 長所／期待効果 | 情報損失・shortcutリスク | parameter / VRAM / 実装負荷 | 判定 |
| --- | --- | --- | --- | --- | --- |
| C0（動画単位・contextなし） | **非空windowごとに既存PointNeXt-S `[N_w,2]` logits。token・context・fusionなし（恒等）。video-unit samplerと既存point_indices mean aggregationを共通基盤化** | sampler/update単位の影響をcontext効果から分離。C1/C2のゼロ情報共有対照 | 他window情報を補完できない／元モデル以上のcontext獲得はない。video順序・updateが旧runと変わる | 学習可能な追加parameter **0**（原則）。point backbone forwardは既存と同回数、token attention 0、wrapper管理の追加負荷 | **Step 4暫定定義／採用未承認** |
| **C1-1：Decoder最終** | `[Nw,32]` → mean+max → token`[32]` → 他window LOO平均`[32]` → 残差fusion → SegHead | 元point解像度の情報からcontext生成。既存head直前を直接更新 | 補間・skipの影響を含む／Head以外の下流がない | **5,280**追加parameter（`d=h=32`例）。全実点にfusion | **ユーザー決定：試験対象・source/target確定。細部未承認** |
| **C1-2：Encoder bottleneck** | `[⌊Nw/256⌋,512]` → 同じmean+max/LOO/fusion型 → 残り**FP4段** → Head | Decoderによる補間前の広域特徴をwindow間共有し、後続FPで再構成 | 粗いFPS代表点で希少点情報が失われ得る。後続skip/GNがcontextを変化させ得る | **67,200**追加parameter（同条件の概算）。少数点fusion、decoderの全段を保持 | **ユーザー決定：試験対象・source/target確定。細部未承認** |
| **C1-3：Decoder中間（第1 FP後）** | `[⌊Nw/64⌋,256]` → 同じmean+max/LOO/fusion型 → 残り**FP3段** → Head | 補間・skipの一部を経た中間特徴で共有し、残りFPへ伝播 | token生成・注入の両方が途中段で、C1-1/2との要因分離は限定的 | **34,176**追加parameter（同条件の概算）。中解像度fusionと残り3段の実行制御 | **ユーザー決定：試験対象・source/target確定。細部未承認** |
| **C1-4：Encoder SA3取得→FP1融合** | `E3≈[Nw/64,256]`をtoken生成元とし、`F1≈[Nw/64,256]`へcontextをfusion。残りFP2〜FP4→Head | C1-3とfusion位置・幅・解像度を揃えてtoken sourceの差に着目 | Encoder/Decoderの勾配経路は異なる。FP1の補間品質だけが単独原因とはいえない | `d=h=32`仮定の**34,176**追加parameter（概算）。同代表点集合・ch対応はPointNeXt-S依存 | **ユーザー決定：試験対象・E3 source／F1 target確定。細部未承認** |
| C2（Self-Attention） | 未記入 | 未記入 | 未記入 | 未記入 | 未決 |
| 必要な単純代替案 | 未記入 | 未記入 | 未記入 | 未記入 | 未決 |

```text
[未記入：N_w, D, M, d等を定義し、各候補のtoken化・context・fusionを
        shape付き疑似コード／数式で明示。初期同等性、可変Mのmask、
        overlap重複寄与、全windowへのgradientも記述する。]
```

**挿入位置比較（A/B/C）／推奨第一候補と理由／代替候補と撤退条件**：`[未記入]`

> **重要**：旧S5-16案の`1 token / window`、`d=64`、`1層4-head`、`FiLM`、`head直前`は比較用の過去案であって、この欄の確定値ではない。

### 7.4 Candidate C0：video-unit／cross-window contextなし（2026-10-11、v1.4、**設計提案・未承認**）

#### 7.4.1 この候補で実現する目的と論文上の位置づけ

- **目的A：比較上の隔離**。現行S5-18 CE（window-unit training）からS5-19のvideo-unit sampler/trainerへ移行することで発生する性能差と、「他windowから特徴を受け取る」ことの差を分離する。`S5-18 CE`をC0に読み替えない（全体管理記録6章／S5-16方針書／§4.12、§5）。
- **目的B：出力の不変性**。同じcheckpoint・同じ1window入力・推論モードなら、PointNeXt-Sの**元のper-window logits、元point対応、最終probability mean aggregation**と同じ計算を行う。parityは**未実測**であり、後続Step 6で事前固定 tolerance と完全一致項目を検証する。
- **目的C：C1/C2用の変更境界の確立**。同一動画のwindowを1つのコンテナとして管理できるようにするが、C0自身ではtoken化・位置embedding・attention・fusionを行わない。PointNeXt固有機構はadapterに閉じ込め、共通video wrapperはbackbone非依存にする。
- **目的D：context不採用時に残せる経路**。後続実験でC1/C2を採用しなかった場合も、C0は現行segmentationモデル相当の推論に戻せることを目指す（ただし学習済み重み・学習履歴が旧S5-18と一致することは主張しない）。

**直接の構造的根拠（公開一次文献）**：

1. **PointNet++**（Qi et al., NeurIPS 2017）：局所metric neighborhoodを階層集約してpoint featureへ復元する設計の基礎。原著 `https://proceedings.neurips.cc/paper/2017/hash/d8bf84be3800d12f74d8b05e9b89836f-Abstract.html` （2026-10-11確認）。C0では従来のwindow内部の点群特徴抽出を維持する根拠として使用。
2. **PointNeXt**（Qian et al., NeurIPS 2022）：本件現行backboneの設計起点。原著 `https://proceedings.neurips.cc/paper_files/paper/2022/hash/9318763d049edf9a1f2779b2a59911d3-Abstract-Conference.html`、[実機commitのencoder](https://github.com/guochengqian/openpoints/blob/c237b59d1f6ca65d66bb53abed19434a2aa09eee/models/backbone/pointnext.py)、[BaseSeg](https://github.com/guochengqian/openpoints/blob/c237b59d1f6ca65d66bb53abed19434a2aa09eee/models/segmentation/base_seg.py)（2026-10-11照合）。**論文は動画単位samplerの有効性を保証していない**。
3. **Point Transformer V3**（Wu et al., CVPR 2024）：将来backboneを置換する場合の、PointNeXtとは異なる内部patch/point-order処理の対比例。原著 `https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Point_Transformer_V3_Simpler_Faster_Stronger_CVPR_2024_paper.html`。**C0にPTv3のpatch間attentionを新規移植するという意味ではない**。
4. **Point-CSA**（Lv et al., CVPR 2025）：既存3D backboneに時間処理をadapterとして追加する設計思想の比較参考。原著 `https://openaccess.thecvf.com/content/CVPR2025/html/Lv_Adapting_Pre-trained_3D_Models_for_Point_Cloud_Video_Understanding_via_CVPR_2025_paper.html`。**C0では同論文のtemporal adapterを実装しない**（それはcross-window共有に相当する）。

**仮説・限界**：この4研究のうち、C0の「動画単位sampler＋cross-window contextなし」の**学習改善効果を直接検証した原著はない**。C0の比較上の必要性は本件の実験設計から導出したものであり、モデル性能向上を期待するための新しい論文ベースの機構ではない。

#### 7.4.2 処理図・shape・情報伝播の定義

`v`を1動画、`w∈W_v`をその動画の**非空window**、`M_v=|W_v|`、`N_{vw}`を実点数、`D=32`を現行PointNeXt-Sのdecoder出力channelとする。`I_{vw}∈Z^{N_{vw}}`は元point index。動画全体のXYZ正規化と元window定義（16-frame/stride 8/tailあり）は維持する。

```text
video v（同一動画内の非空windowを列挙、window_idも保持）
  ├─ w0: Xvw=[pos(N0,3),features(N0,2)] → PointNeXt-S旧forward ─ logits(N0,2) ─┐
  ├─ w1: Xvw=[pos(N1,3),features(N1,2)] → PointNeXt-S旧forward ─ logits(N1,2) ─┤
  └─ ... w(M-1)（各window独立、点数可変、原則paddingしない）                    ─┘
                │                ▲             ▲
                │          他windowの特徴／勾配をforward内へ渡さない
                ▼
      training: GT有効点だけCE、class-weight正規化でvideo/update群を集約
      inference: 元point_indices単位でsoftmax確率を既存mean aggregation
                ▼
           元動画の各pointにprediction
```

PointNeXt-S内の各windowについて（`B=1`で図示、既存の追加encoder/decoderを作らない）：

```text
pos[1,Nw,3], x[1,2,Nw]
 → stem[1,32,Nw]
 → SA1[1,64,⌊Nw/4⌋] → SA2[1,128,⌊Nw/16⌋]
 → SA3[1,256,⌊Nw/64⌋] → bottleneck[1,512,⌊Nw/256⌋]
 → FP×4 → Hvw[1,32,Nw]  = head直前の特徴
 → 既存SegHead(Hvw) → logits[1,2,Nw] → Stage5 wrapper出力[1,Nw,2]
```

**C0固有の演算仕様**（【提案】、C1/C2と混同しない）：

\[
T_{vw}=\varnothing,\quad C_v=\varnothing,\quad
\operatorname{Fusion}_{C0}(H_{vw},C_v)=H_{vw},\quad
\ell_{vw}=\operatorname{SegHead}(H_{vw}).
\]

ただし、**実装上は何もしないpass-throughが第一案**であり、わざわざ恒等Linear/FiLMや学習可能なgateをC0に追加しない。`context_mode=none`のときtokenizer/context/fusion分岐を呼ばない、がC0の正確な定義。旧PointNeXt-Sの`forward`をそのまま使用できる場合はそれを優先する。

Inferenceの最終予測は既存と同じく、元point `i`を含むwindow集合を`W(i)`として

\[
\bar p_{vi}=\frac{1}{|W(i)|}\sum_{w\in W(i)}\operatorname{softmax}(\ell_{vw})_{i(w)},\qquad
\hat y_{vi}=\arg\max_c \bar p_{vi,c}.
\]

`i(w)`は`point_indices`から得るwindow内位置。`|W(i)|=0`等の既存invalid/来歴条件は変更せず、既存validation/evaluationに合わせる。overlapの同じ元pointの寄与回数は**現行どおり保持**し、学習・推論で勝手にdeduplicateしない。`valid_mask`はGT/loss有効性であり、C0のforwardから点を除去するmaskではない。empty windowにはforwardせず、存在する`window_id`の来歴は保持する。

#### 7.4.3 挿入位置 A/B/Cの比較とC0の選択

| 候補位置 | 現行PointNeXt-Sの特徴 | C0での扱い | 他backboneへ移す場合 |
| --- | --- | --- | --- |
| **A：decoder最終／SegHead直前** | `Hvw∈R^{Nw×32}`、元の各点と1対1で対応 | **共通interfaceの推奨境界**。C0では`H→H`（実際には追加演算なし）。必要なら`BaseSeg`と同じencoder→decoder→head呼出しをadapterで公開 | 同じ元point順のdense point featureと、これを受けるsegmentation headを取り出すadapter。feature次元は固定しない |
| B：encoder bottleneck | `R^{⌊Nw/256⌋×512}`、FPS代表点 | C0での注入は**不要**。途中で何もしないため、元のdecoderをそのまま通す | coarse point座標・index/対応、coarse feature、decoder再開手段の公開が必要。backbone固有性が高い |
| C：decoder中間段 | `R^{⌊Nw/64⌋×256}`等、解像度別features | C0での注入は**不要**。事後取得は可能でも後続FPの再実行制御はC1/C2の話 | skip/upsamplingや中間段の段階的再開APIが必要。置換負荷が高い |

**判断【提案・未承認】**：C0自体には実質的な挿入位置が存在しない。C1/C2用の共通feature interface候補としては、形状・点対応が明快でOpenPoints本体改変が不要な**A**を第一候補に置く。C0でAに学習可能な層を追加しない。Aの選択をC1/C2の最終採用位置と確定しない。根拠：§4.8〜4.9の実機コード静的監査。

#### 7.4.4 Video wrapper / model adapterの最小共通契約

**【提案】モデル固有側（PointNeXt-S adapter）**

```text
forward_window(window):
  input:  pos[Nw,3], features[Nw,Cin], metadata(point_indices, window_id)
  output: logits[Nw,K]    # C0は既存model.forward(batch)から直接取得可

# C1/C2への準備としてのみ保持する任意interface（C0では必須でない）
encode_window(window) -> PointFeatures(features[Nw,D_native], original_order, aux)
classify_window(features[Nw,D_native], aux) -> logits[Nw,K]
```

**【提案】backbone非依存のvideo wrapper**

```text
forward_video(video_windows, context_mode='none'):
  assert all(w.video_id == video_windows.video_id)
  outputs = []
  for w in nonempty_windows_in_frame_order(video_windows):
      outputs.append(adapter.forward_window(w))  # 共有feature無し、可変Nwのまま
  return outputs + [window_id / point_indices metadata]
```

- `video_id`は内部管理用の抽象識別子。private identityをログ・報告書へ出さない。動画間のtensorや状態を保持しない。frame順序は**可視的なinput順序/来歴のため**で、C0に位置embedding・temporal stateはない。
- **C0ではtoken次元`d`、token mask、multi-token、relative positional encoding、Q/K/V、head数は「非該当」**。これらをゼロで埋めるなどの代替演算は行わない。
- `exists_mask`とteacher由来の`valid_mask`は別契約。C0はpaddingなし1windowずつforwardする想定で、全実点を渡す。lossのみにGT有効性maskを使用。
- class数`K=2`、点順序は入力との一致、`point_indices`は動画全体の元index。modelが内部で点の順序を変更したならadapterが出力時に**逆置換／補間**する。
- 既存の`pointnext.*` state_dict階層・部分転移keyの契約を保つ。video wrapperのネスト変更でkeyが変わる場合は明示的なロード用マッピングが要るため、C0にはできるだけ新しいparam prefixやlearnable layerを導入しない。

**【注意】** 上記はC1/C2へ接続できる**interface案**。すべてのモデルが任意の層で `encode_window`/`classify_window` に分割できるわけではない。C0だけなら元の`forward_window→logits`があれば十分。

#### 7.4.5 他backboneへ交換する場合の必要加工

| backbone種別 | C0としての最小加工 | C1/C2を後で共通接続するための追加加工 | 論文上の根拠・注意 |
| --- | --- | --- | --- |
| **PointNeXt-S（現行）** | 既存segmentation forwardをwindow単位で呼ぶ小さなadapter。`logits[Nw,2]`を戻す。モデル本体は原則変更しない | `BaseSeg.encoder.forward_seg_feat → decoder → head`を公開、head直前`[Nw,32]`を取得。checkpoint key対応を保持 | PointNeXt 2022、OpenPoints実機版`c237b59`で静的確認（§4.8〜4.9） |
| **PointNet++系segmentation** | 各windowへの局所SA/FPと既存headで`logits[Nw,K]`。XYZ/feature入力形式、正規化・point順序を合わせるadapter | 最終FP featureと既存headの分離、Native `D`の報告。中間点の点対応を確保 | PointNet++ 2017。具体的な第三者実装の内部APIは**未監査** |
| **PTv3等のserialized/patch系** | 各windowを独立した点集合として入力し、voxel/grid等の要求inputをadapterで構築。segmentationのoutputを**元point順・元point数**へ復元する | パッチ順・serialization逆写像とdecoder特徴→元点対応の公開。追加projectorが必要なら**context分岐側**に置き、C0のbaseline自体へ不要なlearnable層を挿入しない | PTv3 2024。論文のpatch interactionは**window内の空間処理**であり、Stage 5の動画window共有ではない。実装依存・input coverageは未確認 |
| **Point-CSAのようなpretrained 3D + temporal adapter系** | Cross-frame adapterを**完全に無効化可能**な場合に限り、元静的3D backboneのwindow独立forwardでC0を構成 | 4D/temporal moduleを新規接続する場合は別候補（C1/C2あるいは代替）として比較。label/headもpoint-wise化が必要な可能性 | Point-CSA 2025は主として動画認識。temporal moduleが本体から分離できないモデルは**C0同等対照ではない** |
| **その他のpoint-wise segmentation backbone** | `forward_window→同じ点順のlogits`、可変点数とpoint-mapping、checkpoint/normalization/入力特徴条件の明示 | 指定したlayerから元点対応の特徴を公開し、既存headへ戻せるadapter。ない場合C1/C2接続不能と記載 | これはS5-19の設計上の要件であり、特定論文の成果ではない |

**比較上の制約**：backboneを置き換えた場合は*そのbackboneの独立window baseline*をC0とし、同じbackboneのC1/C2だけを直接比較する。`PointNeXt-S C0`と`PTv3 C1`を比較してcontextの効果とは解釈しない。初期checkpoint、学習済みhead、norm構成、input featureおよび追加前処理が異なるなら別の実験系列とする。PTv3やPoint-CSAの複数frame入力設計を採用する場合、元の動画window定義・taskを維持できるか別途判断する。

#### 7.4.6 学習loss・勾配・コスト・parityの境界

【コード確認・式化】クラス重み付きCEの有効点normalizerを`Z_{vw}=∑_{i∈V_{vw}} α_{y_i}`、各windowのweighted CE numeratorを`S_{vw}=∑_{i∈V_{vw}} α_{y_i} CE(ℓ_{vwi},y_i)`と書く。**旧CEのpoint寄与比率を保つ暫定案**では、1 update group `G` に含まれるwindowについて

\[
L_G=\frac{\sum_{v\in G}\sum_{w\in W_v}S_{vw}}{\sum_{v\in G}\sum_{w\in W_v}Z_{vw}},
\qquad
\nabla L_G=\frac{\sum_{v,w}\nabla S_{vw}}{\sum_{v,w}Z_{vw}}.
\]

分母はclass-weight合計であり**有効点数**ではない。GTはlossだけで使い、token/feature選択には使わない。**これはStep 5で固定条件・video等重みとの比較を議論するための暫定の等価数式**であり、S5-19の承認済みupdate/epoch/seed/exposure契約ではない。

- 同じwindowとweightに対する**forward関数としてのparity**と、video-unitへの変更後の**学習run全体の一致**は別。sampler順序とupdate境界が変われば、旧S5-18と最終weight/accuracyが一致することは期待しない。
- Window間のforward依存がないC0は、原理的にwindowごとにimmediate backwardしgroup正規化後に1 stepとできるため、C1/C2の**全window activation同時保持**はC0で必須ではない。ただし勾配の数値順序・乱数・optimizer更新時刻の影響は別で、実装法や検証条件をStep 5/6で明示する。
- PointNeXt-S本体に対する**learnable追加parameterは0**。追加token計算`0`、追加attention`0`、追加fusion`0`。動画単位のmetadata管理・forward loopが加わる。総backbone処理window数が同じなら1動画当たりの主要forward計算は従来と同程度（**未計測の理論的見積り**）。
- **parity計画（Step 6へ引継ぎ）**：同一checkpointと同一window入力で、window集合/`window_id`/`point_indices`/final labelを完全一致、logits・softmax確率を事前固定した`atol/rtol`で比較。batch/paddingを変えず、overlap tail・empty windowと評価来歴を一致させる。checkpoint partial-transferで`pointnext.*` keyと非contextモデルの読み込みが維持されることを確認。

**C0の結論【設計提案・未承認】**：**現行PointNeXt-Sを変えず、video-unitのデータ編成と共通forward wrapperだけを追加する「純粋なwindow独立対照」**を第一案とする。C1/C2と共通化するのはwindow単位の入力・点対応・video boundary・loss/optimizer条件・aggregation・model adapterのAPIであり、C0に無意味なtokenizationやfusionを組み込まない。**C0を独立に学習する実験の必要性**は保持する。ここでの挿入位置AはC1/C2に備えた共通interface候補にすぎない。


### 7.5 Candidate C1：Global Mean / Cross-window Pooled Context（v1.5基本案 → v1.6で3arm → **v1.8で4armのsource/target・試験対象をユーザー決定**。詳細module設計は未確定）

#### 7.5.1 C1が実現したい目標・C0との差

**G1：structured FPの抑制**。骨らしい局所反応だけでFPとなる頭蓋骨・足・腹部輪郭等を、同一動画内の他windowから得られた分布・形状的特徴で再判別できるか試す。**G2：FNの軽減**。不明瞭な点の局所特徴を他windowの情報で補えるか試すが、「時間区間だけ見失う」という像はStep 2では強く支持されない。**G3：overlap pointの不一致軽減**。複数windowが共通の動画情報を参照するが、*誤った予測で一致*することは改善とみなさない。主評価はAUPRC、fixed-FPR recall、video-wise paired差分（§5、Step 5へ）。**目的は実証でなく仮説の反証可能な検証**。

- **C0**＝同一動画のwindowをまとめて供給するが、各windowは完全独立forward、token/context/fusionなし（§7.4）。
- **C1**＝共有**PointNeXt-S**からwindow別の点特徴を取得→GT非依存でwindowを要約→**他windowの要約の単純平均**を各windowに戻して同じ段の点特徴を更新→残りdecoder（あれば）と既存headを通す。Q/K/Vによるwindow重みの学習はしない。**他動画間の情報伝播は禁止**。**v1.6以降はC1-1/2/3の3構成を並列比較候補とし、旧「head直前第一候補」はC1-1の過去案に読み替える**（詳細§7.5.9）。
- **推論最終のpoint_indices単位のsoftmax確率mean aggregationは従来どおり維持**。C1のmeanは*logits/probabilityの後処理meanとは別*。

**関連する一次研究・利用する構造（すべて2026-10-11確認）**：

| 原著・URL | 使える設計原理 | 今回と異なる点／今回独自の拡張 |
| --- | --- | --- |
| **Deep Sets**（Zaheer et al., NeurIPS 2017）`https://arxiv.org/abs/1703.06114` | 要素の順序に依存しない集約（集合のmean/sum等）。動画window集合の単純平均の理論背景 | 元論文はこの動画segmentation用leave-one-out contextを提案していない。window順序情報の喪失に注意 |
| **PPFNet**（Deng et al., CVPR 2018）`https://openaccess.thecvf.com/content_cvpr_2018/papers/Deng_PPFNet_Global_Context_CVPR_2018_paper.pdf` Fig.2/§4 | local patch→global max pool→localへconcat→MLP。**global-to-local再融合**の直接参考 | 原著は3D点対応付けであり、window間のmean融合やfemur segmentationに対する改善は未検証。原著公式コードは未照合 |
| **PointNeXt**（Qian et al., NeurIPS 2022）`https://proceedings.neurips.cc/paper_files/paper/2022/hash/9318763d049edf9a1f2779b2a59911d3-Abstract-Conference.html`・実機OpenPoints `c237b59`（§4） | local SA/FPで得られる`decoder最終[Nw,32]`をtoken化しても、元のsegmentation headを保持できる | 著者のPointNeXt-Sそのものに本件window間contextはない。内部のGN統計によるwindow内依存とは区別 |
| **FiLM**（Perez et al., AAAI 2018）`https://ojs.aaai.org/index.php/AAAI/article/view/11671` | global条件からchannel-wise scale/shiftを生成するfusion**代替** | 画像visual reasoning用の原理であり、採用や性能優位を証明しない。旧S5-16のFiLM必須案は復活させない |
| **Attention-based Deep MIL**（Ilse et al., ICML 2018）`https://proceedings.mlr.press/v80/ilse18a.html` | 希少instanceを均等meanが薄める問題への*learned pooling*代替 | bag label学習を今回のGT token maskへ流用しない。learned poolingはC1第一案では採用せず、tokenizer追加比較の論点 |
| **Point-CSA**（Lv et al., CVPR 2025）`https://openaccess.thecvf.com/content/CVPR2025/html/Lv_Adapting_Pre-trained_3D_Models_for_Point_Cloud_Video_Understanding_via_CVPR_2025_paper.html` §3 | 既存静的3D backboneへ補助adapterを分離して追加する設計方針 | 実際にはPoint Tube/GCTA等の時空間構造・主に動画認識。C1のmean通信とは**異なり**、本研究のsweepを物理時間運動とみなさない |

#### 7.5.2 Tokenization：何を1windowから要約するか

**記号**：動画`v`の非空window集合`W_v`、`M=|W_v|`。window`w`の実点数`N_w`、位置`P_w∈R^{N_w×3}`、入力特徴`X_w∈R^{N_w×2}`、point index`I_w∈Z^{N_w}`。**v1.6では挿入段を`s∈{C1-1,C1-2,C1-3}`とし**、その段の特徴を`H_w^(s)∈R^{n_w^(s)×D_s}`と定義する（`(n,D)=(N,32),(⌊N/256⌋,512),(⌊N/64⌋,256)`）。以下の`H_w[Nw,32]`の具体例は**C1-1の例**。一般にはmean+max、token次元`d`、fusion hidden幅`h`を3条件に共通に適用する。**試算用`d=h=32`は未承認**。

【提案・3条件共通】**`mean + max`による1 token/window**（均等な全実点meanのみだと希少femur featureが薄まり、maxのみだと強い背景artifactに偏る可能性があるため両者を保持。これで問題が解消するとの根拠はない）。

\[
\mu_w=\frac{1}{N_w}\sum_{i=1}^{N_w}H_{wi}\in\mathbb{R}^{D},\quad
m_w=\max_{1\le i\le N_w} H_{wi}\in\mathbb{R}^{D},
\quad t_w=\operatorname{LN}(W_t[\mu_w;m_w]+b_t)\in\mathbb{R}^{d}.
\]

例：`H_w[Nw,32] → mean[32], max[32] → concat[64] → Linear(64→32) → LN(32) → token[32]`。LNはtokenの**channel方向**でありGTとは無関係。tokenizerはC1/C2で同一構造・初期値・学習条件に固定することをStep 5へ提案（同一学習済み重みを共有するとまでは意味しない）。

- **禁止**：GT label、positive点選択、teacher由来の`valid_mask`、teacher-derived confidence/annotation coverageをtoken生成・重み付けに使用しない。`X_w`の`confidence`は**既存の入力特徴**としてbackboneを通るが、teacher由来のlabel maskとは別。C1で入力feature集合は変更しない。
- **paddingなし前提**：各windowを個別にPointNeXtへ渡すため、全`N_w`が実点。仮にtensor paddingを使うなら`num_points`/`point_indices != -1`から作る**existence mask**のみpoolingに使い、loss用のannotation-valid maskとは分離する。
- `N_w=0`のempty windowはtokenもforwardも生成せず、元の`window_id`・空window来歴は別途保持。`M`は**非空window数**。
- **代替**：`mean only`（最小parameter・希薄化）、`max only`（artifact優勢）、`learned attention pooling`/2 token（希少点を捉える可能性はあるがパラメータと過学習増）。このうち第一案では`mean+max`以上を自動追加せず、必要なら別のtokenizer条件として指定する。
- **overlap**：同じ元pointが複数windowのtokenへ寄与する。現行のwindow重複を勝手に解消しない。window等重み集約と「動画全ユニーク点のmean」は異なる。短いtail windowも1 tokenとして同等重みになるため、`M`とwindowごとの`N_w`の偏りはリスク・後続検証項目とする。

#### 7.5.3 Context演算：平均の範囲・M=1・位置情報

C1の基準となる**単純なglobal mean**は以下である（Step 3で示した形式）：

\[
g_v^{all}=\frac{1}{M}\sum_{j\in W_v} t_j\in\mathbb{R}^d,
\qquad c_w=g_v^{all}\quad(全window共通)。
\]

**ただし、これは自windowのtokenも含む**。`M=1`なら実質「window内のglobal pool→自己fusion」となり、純粋なwindow**間**効果の評価を曖昧にする。

【提案・C1の暫定第一候補】このため**対象windowを除いた他window均等mean（leave-one-out / LOO）**を用いる。

\[
c_w=\begin{cases}
\displaystyle\frac{\sum_{j\in W_v}t_j-t_w}{M-1} & M\ge 2,\\
\varnothing\;(\text{fusionを完全バイパス}) & M=1.
\end{cases}
\]

- `c_w`はwindowごとに異なるが、**重みは全て`1/(M−1)`で固定**。tokenに対するQ/K/V、attention score、head数、softmaxは存在しない。和を1回計算すれば演算は`O(Md)`（素朴な各window繰返し実装の`O(M²d)`は不要）。
- **理由**：対象window自身のglobal要約を他window情報と取り違えず、`M=1`でC0のforwardと完全一致させる。また単純平均だけを導入するため、C2の参照先選択の必要性が評価しやすい。
- **ただし**LOOはDeep Sets/PPFNetの原実装を再現するものではない。**`all-window mean`の方が標準的global contextに近い**ため代替案として残す。LOOで性能が低ければglobal meanとの差・M分布を検討する（追加armを無承認で増やさない）。
- `M=2`では他windowは1つしかないので、均等meanはそのtokenと一致する。C2でも他windowのみを参照する設計なら、attentionの「参照先選択」はM=2で発生しない。条件解釈に必要。
- **位置情報：C1第一候補は明示的PEなし**。集合平均はwindowの並び替えに不変、各`c_w`は元windowへ対応するため対応の入れ替えにequivariant。ただし順序・frame距離・overlap強度を利用できず、遠方windowを一律に参照する。相対frame距離等を重み付けした時点で**単純均等meanとは別条件**とし、Step 4の代替案で扱う。
- 現行用途はoffline動画推論であり、**causal制約を追加しない**。pseudo-3Dのsweep方向・DualTrack座標を正しい物理的骨長軸や動きとみなさない。
- `M`可変を**動画単位で分離したlist**で扱い、異なる動画のtokenを混在させない。将来token側にpaddingを導入する場合、window存在maskから`Σmask`の分母を求め、padding-token追加によって`c_w`が変化しないことを検証する。`M=0`なら推論対象無しとして既存のempty契約に従う。

#### 7.5.4 Fusion：各point featureへどう戻すか

【提案・3条件共通】**各取得段のconcat→MLP→residual**を採用する。`H_w^(s)[n_w^(s),D_s]`へ`c_w[d]`をbroadcastし、特徴行ごとに処理する。**C1-1だけがHead直前**、C1-2/3はFusion後に残りFPを通る。次の例はC1-1 (`D=32`)；全条件の再開経路は§7.5.9。

\[
u_{wi}=[H_{wi};c_w]\in\mathbb{R}^{D+d},\quad
\Delta H_{wi}=W_2\,\sigma(W_1u_{wi}+b_1)+b_2\in\mathbb{R}^{D},\quad
\widetilde H_{wi}=H_{wi}+\Delta H_{wi},\quad
\ell_w=\operatorname{SegHead}_{old}(\widetilde H_w).
\]

例：`[Nw,32] + c[32] → concat[Nw,64] → Linear(64→32)+GELU → Linear(32→32) → residual → [Nw,32] → SegHead → logits[Nw,2]`。各windowで**同じ学習可能fusion重み**を使う。PointNeXt-S本体・既存SegHead・`pointnext.*`階層を保持し、adapterの外に新規`tokenizer/fusion`を置く。

**初期化**：最後の`W_2,b_2`を**zero-init**して、追加直後は全`M>=2`で`\widetilde H_w=H_w`を成立させ、同じcheckpointを使用したC0のlogitsから開始する。`M=1`ではfusion演算そのものをスキップし、**訓練後もC0型のindependent forward**を保つ。`norm`は最初はtoken側LNだけに限定し、fusion出力直前に別normを新設しない（zero-init identityが崩れないようにする）。parityは未計測。

**初期勾配の留保**：zero-init最終Linearでは*最初のbackward*で最終Linearは学習するが、それより前のfusion層やtokenizerへはその回のcontext経路のgradientが原則流れない。非ゼロ更新後に流れ始める。したがって**「全windowへfull-gradientが通る計算グラフを構築する」ことと「初回updateから全追加層のgradientが非ゼロ」なことを混同しない**。後続のsynthetic検証では初回とgate更新後を区別する。`small nonzero-init`は初回から全層へgradientが流れ得る代わりに厳密identityではなくなる。

**Fusion代替（性能未検証）**：

| 候補 | 内容 | 比較上の判断 |
| --- | --- | --- |
| 加算`H+W_c c` | 最小計算・全pointへ一様なfeature変位 | pointごとのcontext受け取り方を選択できず、GN等との相互作用を要確認。最小代替 |
| **Concat+2層point MLP残差** | `[H,c]`間の非線形相互作用。zero-init最終層でidentity | **第一候補**：比較的小規模、PointNeXt headを維持しやすい |
| FiLM `H*(1+γ(c))+β(c)` | FiLM論文のfeature-wise affine modulation | 旧案の自動採用はしない。`γ=β=0`初期化とgradientの問題を検討 |
| gated residual | `H + gate·F(H,c)` | identity/効果量制御は明快。zero gateでは初回F/tokenizer gradientが止まる点に注意 |
| point-to-window cross-attention | 各点が他window tokenを選択 | C1の単純平均対照ではないため初回比較から除外 |

**C0との公平性**：C0は追加MLP無し、C1のみ追加MLPが存在するため、`C1−C0`には「共有情報+fusion capacity」の双方が含まれる。これは新機構の効果比較として妥当だが、**通信効果だけを純粋に識別するものではない**。必要なら同容量の「self-only fusion／shuffled context」対照を後続の診断候補として提案し、無承認で主要armを増やさない。C1とC2は**同じtokenizer/fusion**に固定してcontext operatorの差を比較する方向をStep 5で明示する。

#### 7.5.5 挿入位置（A/B/C）とbackbone非依存interface（v1.5の比較表・v1.6で全3条件採用）

| 位置 | 現行PointNeXt-Sでのfeature shape／対応 | C1での情報量と実装負荷 | 他backbone交換時の加工 | 暫定評価 |
| --- | --- | --- | --- | --- |
| **A decoder最終／head直前** | `[Nw,32]`。各行が元pointの入力順へ対応。SA+FP済み | **全実点のmean/max token生成→全実点にfusion→既存SegHead**。OpenPoints本体は変更不要、既存point対応・checkpointが維持しやすい。ただしPointNeXt activation全window保持が必要 | head入力のdense point featureを元point順に返す`encode_window`と、同じDからlogitsへ進む`classify_window`を提供 | **C1-1として比較（v1.5旧第一候補）** |
| B encoder bottleneck | `[⌊Nw/256⌋,512]`。FPS代表点・広いSA経路 | token化・fusion対象が少点で安いが、細い骨の特徴喪失・代表点samplingの偏りが懸念。注入後decoder FPを実行。取得は内部修正不要、途中注入の接続制御が必要 | coarse点座標・特徴・skips、decoder再開API、coarse→originalの完全対応を公開 | **C1-2として比較に追加** |
| C decoder中間 | `[⌊Nw/64⌋,256]`等。補間途中の解像度 | 中程度の分解能・contextを残りdecoderで広げられる一方、FPの段階的再開が必要。`f`の事後取得と注入後継続は別 | 対応解像度feature、skip、upsample/decoder再開API | **C1-3として比較に追加** |

**注（v1.6）**：この表の「C1-1最終/C1-2 bottleneck/C1-3中間」は並列比較条件であり、Aのみを推奨確定するものではない。以下の既存`encode_window→classify_window`例は**最終段用の簡略化**であり、C1-2/3には`FeatureBundle`内のstage座標・skips・decoder再開状態等が必要。具体APIやクラス分割は**実装時に決める**。

**背骨に依存しない共通interface提案**（PointNeXt固有部分をadapterへ隔離）：

```text
# Adapter: a single nonempty window, preserve original point order; no annotation input for features
encode_window(window) -> FeatureBundle(
    features: [Nw, D_native], point_indices: [Nw],
    original_order=True, head_aux=..., native_dim=D_native)
classify_window(fused_features: [Nw,D_native], head_aux) -> logits: [Nw,K]

# ContextModule (backbone-independent; configurable D_native & d)
tokenize(features, exists_mask_only) -> token: [d]
communicate({window_id: token}, mode="mean_other") -> {window_id: context[d]}
fuse(features[Nw,D_native], context[d]) -> updated_features[Nw,D_native]

# Video wrapper: loops over nonempty windows from ONE video, keeps all computation graphs
forward_video(v):
    bundles = [adapter.encode_window(w) for w in nonempty_windows(v)]
    if len(bundles) <= 1: logits = [adapter.classify_window(b.features) for b in bundles]
    else:
        tokens = [tokenizer(b.features) for b in bundles]     # all real points, no GT masking
        contexts = leave_one_out_mean(tokens)               # no cross-video communication
        logits = [adapter.classify_window(fusion(b.features,c), b.head_aux)
                  for b,c in zip(bundles, contexts)]
    return logits + [window_id, point_indices, provenance]
```

**checkpoint契約**：既存`self.pointnext.encoder/decoder/head`と`pointnext.*` keyは変えず、追加`tokenizer.*`と`fusion.*`は新規初期化。旧checkpointを新モデルへ`strict=True`で無条件にロードできるとは主張しない。既存pretrain部分のpartial transferと、新module keyのmissing許容と検証を分離する。PTv3等に置換する場合はそのbackboneの初期重み・head条件で**新しいC0/C1/C2実験系列**を作る。

#### 7.5.6 他のbackboneへ差し替える場合の必要加工

| 例 | C1を成立させるための加工 | 特に残る留保 |
| --- | --- | --- |
| **PointNeXt-S（現行）** | `BaseSeg`の`encoder.forward_seg_feat→decoder`をadapterで呼び、`H[Nw,32]`を取得。`head(H_fused)`へ戻す。可変点数はwindow個別forward。既存`pointnext.*` keyを変更しない | GNによるwindow内部の統計依存、full-gradient時のactivation保持、入力pixel/point対応parityを後続検証 |
| **PointNet++ segmentation** | SA/FP最終の**元点と同解像度のfeature**を抽出し、元segmentation headと分離。必要ならC1の`2D_native→d`projectorと`D_native+d→D_native`fusionのshapeのみ変更 | 具体実装のAPI/点順序/decoder-stage出力は未監査。PointNet++名称だけで同じD=32を仮定しない |
| **PTv3／serialized-patch系** | voxelization/serialization処理後の**元point順へのinverse map/補間**を行い、`[Nw,D_native]`のdense特徴が既存headへ戻せる場所をadapterとして公開。token/fusionはパッチ順ではなく**元point順**で適用する構成を第一候補 | 内部の点順序・grid/voxel重複、pretrained input feature/normalizationが異なる。元point 1対1への復元が保証できない実装ではC1接続は追加設計を要する。PTv3のwindowは空間patchでS5-19の動画windowと違う |
| **Sparse Conv・voxel系segmentation** | voxel featureからpoint-level decoder/headへの復元手段を確保し、最終point featureを`[Nw,D_native]`にしてadapterが公開 | voxel単位へcontextを入れる場合はC1共通仕様とは別条件。逆写像欠損と量子化誤差は別管理 |
| **Point-CSA等のtemporal adapterモデル** | 既存のtime/clip入力とpoint-wise headを切り離せる場合のみ、静的backboneの同一window feature出力を使用し、上記**外付けC1**と接続する | 原著は動画認識・time dynamics。既存時間通信が有効なままならC0/同じC1とは見なせない。必要に応じ別設計系列へ |
| **Mamba4D等の4D専用backbone** | window内部の静的point-wise encoderと時間moduleを明確に分離できるときのみ静的`encode_window`として接続 | 切離し不能ならC1の外付け平均と「もともとの時系列情報共有」が混在し、厳密C0/C1/C2比較の対象外 |

**モデル差し替えの最低条件**：`(1)` GT非依存の特徴取得、`(2)` 元point順・元point数の保持/復元、`(3)`headを後段から再開可能、`(4)`可変N・同一動画のみのcontext、`(5)`model固有の前処理とcheckpoint条件を明示、`(6)`対応する独立C0を同backboneで用意。これを満たせないモデルは共通C1をそのまま移植不可と明示する。

#### 7.5.7 Parameter/計算・VRAM概算（実測ではない）

**C1-1の試算例として**`D=d=h=32`、token=`concat(mean,max)→Linear(64,32)→LayerNorm(32)`、fusion=`Linear(64,32)→GELU→Linear(32,32)`、全Linearにbiasあり、とすると：

- tokenizer parameter=`(64×32+32)+(2×32)=2,144`。
- fusion parameter=`(64×32+32)+(32×32+32)=3,136`。
- **追加合計=5,280 parameter**（embedding/PE、attention、learned gate無し。あくまで例）。一般式は`(2Dd+d)+2d + ((D+d)h+h)+(hD+D)`。
- token化（mean/max）は`O(Σ_w N_w D)`、projectionは`O(M·2Dd)`。LOO meanは`O(Md)`（合計を共有）。point融合は`O(Σ_w N_w[(D+d)h+hD])`。token通信だけのcostは小さいと推定。
- tokenそのものは`O(Md)`、各windowへのbroadcast contextを実体化すると`O(ΣN_w d)`追加activationになるため、可能な実装ならbroadcast/viewとpointwise段階的処理で節約する。**主VRAM懸念はfull-gradient時の`M`window分PointNeXt-S中間activation保持**であり、`M=4.38`という既存平均だけから最大負荷を予測しない。
- 同じ動画の全windowをencodeしてからcontext計算し各windowのheadへ戻すため、**標準のfull-gradientでは全windowのencoder/decoder計算グラフを保持**する。stop-grad cachingを自動代替とせず、VRAM不足なら後続承認のcheckpoint/recompute計画を検討（Step 6）。GPU preflight・学習は今回禁止。
- 学習lossは**開始時CE**でC0と同じclass-weight denominatorとする暫定案（§7.4.6）。per-window lossが他windowの`H`へのgradientも生成するため、「C0と同様にwindowごとに独立backward」とはできない。`token_w→c_j→fusion_j→head_j→loss_j`の全経路について勾配を保持する。

#### 7.5.8 公平比較・リスク・反証条件・管理判断待ち

1. **公平性**：C0/C1/C2は同一動画集合、window定義、base loss、initial backbone weights、point exposure、video/update契約、aggregation、checkpoint選択をStep 5で固定する。C1とC2は**tokenizerとfusionを同仕様**に保ち、通信operator差のみを主たる比較対象とする（C2自体は未設計）。
2. **LOO と all-window**：LOOはwindow間効果の明確化が利点。一方、all-window global meanはより標準的で自己情報も再注入される。**C1主条件をLOOにするか**、`all-window mean`を採るかはStep 4提案として管理判断を求める。両方を無承認で主要armにしない。
3. **希少点の情報消失**：mean+maxでも保証できない。`mean-only`との比較やlearned pooling導入は次段階で必要性を評価。**推論GTラベルに基づくtoken selectionは禁止**。
4. **Overlapping windowsとtail**：同元pointの二重寄与・短tailの1票がcontextを歪め得る。per-window tokenの等重みとunique pointの等重みを同一視しない。window数別層別評価を将来検討（今回新集計なし）。
5. **過学習・shortcut**：輝度・位置・動画ごとの撮像条件をcontextが共有してshortcut化する可能性。training/validation gap、video-wise paired悪化、multi-region群、FPの内訳を主指標に従属して確認。**「Mが多い動画ほど得」という傾向が汎化不足に由来する可能性**に注意。
6. **不一致のみの改善は不採用**：overlap disagreementが減少してもAUPRC/fixed-FPR recallが悪化すれば成功ではない。context融合によってstructured FPが増える、正例recallが落ちる、特定動画だけ大幅に悪化することは反証・撤退条件。
7. **リソース・初期化**：zero-init identityは初回context branch gradientが一時的に遮断される点を記録し、full-gradient testを更新後も含める。`M=1`でcontextを完全に無効化するparity、window入替のequivariance、他動画混入防止をStep 6へ。

**C1の暫定推奨（v1.6改訂）【提案・未承認】**：**C1-1 Decoder最終／C1-2 Encoder bottleneck／C1-3 Decoder第1 FP後**の3地点について、**同じmean+max→1 token/window (`d=32`例)→他window LOO均等mean→concat+residual MLP**という方式を適用して比較する（位置別の`D_s`は異なる）。**3条件の優劣は現段階で付けない**。1層4-head attention、FiLM、d=64、複数token、位置embeddingは自動採用しない。C0と同じvideo wrapperを使い、context/fusionのみ独立moduleに分離する。3条件の詳細・decoder再開・パラメータ差・比較解釈は§7.5.9を優先。

**採用を急がない理由**：Step 2では動画間の識別困難・shortcutリスクがあり、C1の性能は未検証。Step 5で公平なC0比較、Step 6でparity/勾配・VRAMを先に設計する。次にC2を**同じtokenizer/fusion**で設計し、どこに選択性を追加する価値があるかを検討する。


#### 7.5.9 【v1.6追加】C1-1／C1-2／C1-3：Feature取得・Fusion位置の3条件比較（2026-10-11、ユーザー方針反映、**実験案・未承認**）

**変更理由【ユーザー提案＋コード確認】**：PointNeXt-SのFPは空間解像度の復元（3NN補間）に重きを置く一方、skip connectionとの連結後に**2層のConv1D・norm・activation**を含み、単なる拡大専用層ではない。EncoderのSAで集約された情報がDecoderの補間・skip混合・正規化によってどう変わるかは、本研究の「他windowから得る有用特徴」に直接関わる。よって**従来C1の「decoder最終を第一候補」に限定せず、3段とも実験候補にする**。この判断は性能実測に基づかない。出典：実機OpenPoints `models/backbone/pointnext.py:173–226,460–496`、`models/layers/upsampling.py:92–102`、Stage5 `stage5/models/pointnext_decoder_patch.py:36–61`。モデル内部のGNやskipによる文脈の減衰・変質は**仮説であって実測ではない**。

**関連するStep 3の一次文献**：**PointNet++**（Qi et al., NeurIPS 2017、hierarchical SAとFPによる補間・skip）、**PointNeXt**（Qian et al., NeurIPS 2022、現行の階層encoder/decoder）、**PPFNet**（Deng et al., CVPR 2018、global→local fusionの原理）、**Deep Sets**（Zaheer et al., NeurIPS 2017、集合mean）、**Point-CSA**（Lv et al., CVPR 2025、pretrained 3D backboneへの分離adapter）、**PTv3**（Wu et al., CVPR 2024、他backboneでは特徴段・patch対応が異なることの参考）。**原論文がS5-19の3段階ablationを提唱したという主張ではない。** 参照URLは§7.5.1、§6.8。 

**共通部分（固定する原案）**：非空window集合`W_v`、`M`、16/8/tail、既存XYZ+2ch、C0と同一のPointNeXt初期状態／CE／point-exposure（Step 5で固定）、1 video内部のみ、annotation非依存、各段の`[n_w^(s),D_s]`に対する**mean+max→Linear(2D_s,d)→LN(d)→1 token/window**、**他window LOO均等mean**、**concat→Linear(D_s+d,h)→GELU→Linear(h,D_s)→residual**、`M=1`はfusion完全bypass、最後のLinear zero-init、最後は既存SegHead→`point_indices`確率mean aggregation。`d=h=32`は例示・未承認。**既存moduleの共有重みは全windowで同一**。C1-1/2/3の追加moduleは**実験armごとに別のshape・パラメータ**になる。

| 試験arm | context生成位置 = fusion位置 | `H_w^(s)`（`B=1`で書く） | 同じwindow内の処理をどこまで済ませるか | fusion後の処理 | 研究上の焦点 |
| --- | --- | --- | --- | --- | --- |
| **C1-1：Final Decoder**（旧C1） | **Decoder FP4完了／SegHead直前** | `[N_w,32]`（元pointと1対1） | 全Encoder + FP4段 | 既存SegHead | Point-levelに再構成された細部をtoken化。Contextをheadへ直接渡す。 |
| **C1-2：Encoder Bottleneck** | **Encoder最深段／FP開始直前** | `[⌊N_w/256⌋,512]`（FPS代表点） | 全Encoder。Decoderは未実行 | FP4段（各段skip融合）→既存SegHead | 3NN補間前の高次特徴を共有し、残りDecoder全体がcontextを伝播・再構成できるか。 |
| **C1-3：Decoder Intermediate** | **最深段から第1 FP完了／第2 FP開始直前** | `[⌊N_w/64⌋,256]`（p[-2]の代表点） | 全Encoder + 最初のFP1段 | 残りFP3段（各段skip融合）→既存SegHead | 一度補間・skip融合した中間特徴を共有する折衷点。 |

**同じ3stageの計算契約（式）**：Stage別特徴を`H_w^(s)∈R^{n_w^(s)×D_s}`、tokenを`t_w^(s)∈R^d`とする。

\[
 t_w^{(s)}=\operatorname{LN}(W_t^{(s)}[\operatorname{mean}_i H_{wi}^{(s)};\operatorname{max}_i H_{wi}^{(s)}]+b_t^{(s)}),\qquad
 c_w^{(s)}=\frac{\sum_{j\ne w}t_j^{(s)}}{M-1}\quad(M\ge2),
\]

\[
 \widetilde H_{wi}^{(s)}=H_{wi}^{(s)}+W_2^{(s)}\sigma(W_1^{(s)}[H_{wi}^{(s)};c_w^{(s)}]+b_1^{(s)})+b_2^{(s)},\qquad
 \ell_w=\operatorname{SegHead}_{old}(\operatorname{ResumeDecoder}_s(\widetilde H_w^{(s)},\text{skips},\text{coords})).
\]

`ResumeDecoder_{C1-1}=identity`、`ResumeDecoder_{C1-2}=FP1→FP2→FP3→FP4`、`ResumeDecoder_{C1-3}=FP2→FP3→FP4`。`M=1`では**token/fusion演算を完全にスキップ**してC0の同じstageから再開する。座標・sampling index・Encoder skipは当該window由来のままであり、他windowの座標点を混ぜたり新しい点を追加したりしない。`n_w^(s)`は概形であり、FPS整数切り捨て・入力点数不足・点数依存の例外条件を実装時に検査する。

```text
                    同一動画 M個の非空window (C0と同じ入力)
                                │
                       [共有 PointNeXt Encoder]
                                │
                 H^B: bottleneck [N/256,512] ────────── C1-2: token↔LOO↔fusion
                                │                               │
                          FP1 (3NN+skip+MLP)          FP1→FP2→FP3→FP4
                                │                               │
                 H^I: intermediate [N/64,256] ─────── C1-3: token↔LOO↔fusion
                                │                               │
                          FP2→FP3→FP4                  FP2→FP3→FP4
                                │                               │
                 H^F: final [N,32] ─────────────────── C1-1: token↔LOO↔fusion
                                │                               │
                                └────────── 【arm別にいずれか1箇所だけ融合】
                                                     │
                                                SegHead → logits
                                                     │
                                     既存softmax確率 mean aggregation
```

**注：上図は分岐の関係図であり、1モデルforward中に3条件を同時融合する構成ではない**。各armは独立学習・独立検証とする。共通window managerが同一動画の全windowから対象stageの特徴を収集した後、同じstageの他window tokenを用いてfusionし、各windowの残り処理へ戻す。C1-2はEncoder featuresおよびskip、C1-3は第1 FP実施後の各windowの状態を保持する。**各class/blockからのfeature取得や途中再開のAPI・具体クラス分割は実装段階に委ねる**。ただし、そのような再開可能性が必要という契約は固定しておく。OpenPointsのdecoder `forward`は`f[i-1]`を書換えるため、読取り用特徴を取得するだけの場合と、融合後に続きを実行する場合を区別すること。

**追加parameter（設計式のみ、実測でない）**：3条件とも`d=h=32`、同型Linear／LN、biasあり、追加PEなしなら、一般式 `P(D_s)=(2D_s d+d+2d)+((D_s+d)h+h+hD_s+D_s)`。`C1-1: D=32 ⇒ 5,280`、`C1-2: D=512 ⇒ 67,200`、`C1-3: D=256 ⇒ 34,176`。context mean自体はparameterなし。Stage別token生成は`O(Σ_w n_w^(s)D_s)`、Fusionの主積和は`O(Σ_w n_w^(s)[(D_s+d)h+hD_s])`。**全体VRAMは3条件ともwindow間full-gradientによるbackbone活性保持が主な懸念**だが、どの段で待機／再開するかで活性保持の種類が異なる。注入点数が少ないことから訓練VRAM全体が単調減少するとは断言できない。 

**この3条件で検証できる問い・識別できない問い**：

1. **検証可能**：3つの*feature取得＋同stageでのcontext fusion＋残りdecoder*からなる**統合architecture**の優劣、各arm vs C0の改善、bottleneckと中間・最終の性能/資源/汎化トレードオフ。
2. **この比較単独では識別困難**：性能差の原因を「decoder補間によるtoken品質の違いだけ」と断定すること。**token-source、fusion-location、skip/FPの後続段数、native次元/追加parameter数が同時に変化**する。必要なら後続の補助実験として「token生成段だけ変更し、fusionは全条件でHead直前に固定」やcapacity-matched self-only対照を**別途承認した上で**検討する。今回の3armへ自動追加しない。
3. **正規化による変質の可能性**：C1-2/3ではcontextが後段FPのConv1D・GroupNorm・活性化を通る。動画単位で得た一定contextの影響が薄まる可能性も、より有用に変換される可能性もあり、どちらも**未検証**。C1-1はFPを通らず、既存SegHead側のnorm/MLPに通る。
4. **希少点と代表点選択**：bottleneckはFPS後の特徴から集約するため、希少な骨点の情報が粗段階で十分保持されている保証がない。一方Decoderのskipは細部を回復し得る。**「細部が残るC1-1が必ず有利」「広域だからC1-2が必ず有利」とも言えない**。
5. **公正な比較（Step 5で仕様固定）**：3armで`d/h`・tokenizer種類・mean operator・fusion非線形・zero-init・入力・同じ初期backbone/checkpoint・学習損失／sampling/update・aggregation・評価を揃える。ただし`D_s`固有のparameter差（5,280／67,200／34,176）は明示し、**純粋な同容量条件の比較ではない**。追加paramの多いarmは過学習・汎化ギャップも診断。C0はcontextなしの共通基準、S5-18 CEとは学習方式変更の影響を別扱い。
6. **公平なC2との後続比較**：C2がどのstageで通信するかも未承認。少なくとも各C1-sと同じstageのtokenizer/fusionを使う対応C2-sでなければ、C1 vs C2を「通信operatorだけの比較」と解釈できない。C2検討時にarm数・優先順位・資源制約を先に提案する。
7. **モデル交換時に必要な加工**：PointNeXt-SはEncoderのmulti-resolution `p/f` とFP再開境界を利用する。**PointNet++**はSA/FPの対応する段階の特徴・座標・skipsと残りFP再開を公開する加工が必要。**PTv3**はserialized/voxel patch点と元点のmapping、decoder／unpoolingの各resolutionにおける特徴取得・再開を可能にする加工が必要で、**FP1=PointNeXt FP1と意味的に一致する保証はない**。**Sparse Conv**はvoxel stageの座標写像・upsampling復元と段別Headへ戻す処理が必要。**Point-CSA/Mamba4D等のtemporal backbone**はもとのcross-frame伝播の無効化/切離しができなければ同一C0/C1系列に含めない。各backbone内の「最深」「中間復元」「head直前」という**意味上の3地点**を対応付け、feature幅/層数や段数はモデルごとに定義する。各class/blockの具体取得・戻しAPIは実装時に決める。
8. **Parity/gradient計画（Step 6）**：zero-init時・`M=1`時に各armが同一backboneのC0 logitsと一致すること、複数window時にfusion対象段以外の変化が無いこと、FP段の順序とskipが既存forwardに一致すること、元point順/point_indicesの保持、他windowのCEから当該window stage/token/Encoderへ勾配が届くことを計画。ただし最後のfusion Linear zero-init直後のtokenizer勾配0は既知の設計上の初期状態なので、更新後に再確認する。**この段階ではテストしない**。

**管理判断【ユーザー提案に基づく設計更新・実験承認とは別】**：C1を**C1-1 / C1-2 / C1-3の3 architecture候補**へ拡張し、明示的な優劣は付けない。共通mean+max / 1 token / LOO mean / residual fusion構造は維持。追加の位置比較に伴う識別可能性・parameter差・backbone変更加工をリスクとして引き継ぐ。Step 4はC2未検討のため引続き進行中。実装／実測／学習なし。


#### 7.5.10 【v1.7追加】Global特徴の取得段とfusion先は同じである必要があるか／Encoder中間SA3の追加対照（2026-10-11、文献＋静的構造による判断）

**問い**：C1-1/2/3では`source_stage == fusion_stage`としていたが、global tokenを得る位置とcontextを戻す位置を常に一致させる必要はあるか。また、Decoder第1 FP後に対応するEncoder中間特徴（SA3）を調べる追加armは必要か。**回答（提案・未承認）**：常時一致させる必要はない。**新しいfusion先を網羅的に増やす優先度は低い**が、**SA3特徴をtoken化し、fusion先をC1-3と同じ第1 FP後に固定する追加対照（仮称C1-4）**は特徴取得位置の影響を切り分けるうえで有用。3armの採用・実行条件は変更せず、Step 5で試験数・優先順位を承認するまでC1-4は候補のみ。

**参考元一次研究のGlobal特徴の扱い**：

| 資料 | 特徴を集約する位置 | 集約結果を戻す位置と方式 | C1への含意・転用限界 |
| --- | --- | --- | --- |
| **PointNet** Qi et al., CVPR 2017, Fig.2・§4.2, https://arxiv.org/pdf/1612.00593 | 深いshared MLP後の各点特徴（例：`n×1024`）をglobal max pooling | **浅い段のpoint local features (`n×64`)**へglobal特徴をconcatしてper-point MLP → segmentation。この例では**sourceとtargetは異なる** | global生成段と融合段を分離してもよい直接の設計例。ただし**同一cloud内global**であり、他window通信ではない |
| **PPFNet** Deng et al., CVPR 2018, Fig.2・§4, https://arxiv.org/pdf/1802.02669 | 各local patchのPointNet特徴をpatch間**max pooling** | 同じlocal patch特徴へglobal concat → MLP → descriptor。基本的に**同じ表現レベルに再融合** | C1の同段融合3armを支持する原理。対象は点群matching用patch descriptorであり、S5-19のglobal mean/LOOではない |
| **PointNet++** Qi et al., NeurIPS 2017, §3.4, https://arxiv.org/pdf/1706.02413 | 階層SAによる粗い点集合の特徴 | **3NN距離補間→Encoder側skip concat→MLP**を段階的に繰返す。global mean tokenの各段注入を提案してはいない | C1-2/3の後続FPがcontextを再構成する可能性を説明できるが、FPは単なる拡大でなく特徴変換を含む |
| **Point-CSA** Lv et al., CVPR 2025, https://openaccess.thecvf.com/content/CVPR2025/html/Lv_Adapting_Pre-trained_3D_Models_for_Point_Cloud_Video_Understanding_via_CVPR_2025_paper.html | frame間の時間・幾何特徴（Point Tube Adapter、GCTA） | 既存の3Dモデルへadapterとして接続し時系列特徴を統合 | adapterを既存backboneへ分離追加する参考。**単一global tokenの具体的注入段の根拠には使わない** |
| **PT-WNO** Le & Rahnemoonfar, **2026年arXiv preprint**（査読・実装確認対象外）, https://arxiv.org/abs/2606.11466 | 3D volumetric grid / WNOによるmulti-scale global spectral context | Encoder–Decoder遷移のskip経路に沿ってglobal featureを軽量adapterで融合（**要旨に基づく**） | **Head以外の段階的融合の例**だが、同一sceneのglobalとwindow間globalは異なる。初回C1へ複数箇所融合を無条件追加しない |

**PointNeXt-S現行コードとの対応（OpenPoints `c237b59d1f6ca65d66bb53abed19434a2aa09eee`）**：

```text
Encoder SA3 output  E3 = [N/64, 256]  coordinates P3 ────────┐
           │                                                 │
           ↓ SA4                                              │ Encoder skip
Encoder bottleneck [N/256,512]                               │
           ↓ FP1 (3NN interpolation + E3 skip + Conv/Norm) ←──┘
Decoder 1st FP output F1 = [N/64,256]  coordinates P3 (同じ代表点順)
           ↓ FP2 → FP3 → FP4 → SegHead
```

**重要：`E3`と`F1`は同じ`[N/64,256]`・座標・点対応を持つが、特徴の意味は異なる。** 前者はSA3までの局所幾何集約、後者はSA4 bottleneck由来の補間とE3 skipを組み合わせ、Conv/Norm/Activationした結果。現行C1-3は`F1→token/LOO→F1へfusion`。C1-2は最深`SA4→token/LOO→SA4へfusion`であり、E3対照と同解像度ではない。`N/64`等は概形であり実点数はFPS等の条件に従う。

**追加するなら最小の単一対照（仮称C1-4：SA3-source → FP1-target）**：

- Token生成元：`E3_w∈R^{n3_w×256}`。`t_w = Tokenizer(E3_w)`（mean+max→Linear+LN、d=32の共通仮定）。**教師ラベル有効性maskはtokenに使わない**。
- Window間context：`c_w=mean_{j≠w}(t_j)`（M=1は既存通りfusion bypass）。overlap window由来の重複は残る。
- **fusion先はC1-3と同一の`F1_w`**：`F1_tilde=F1_w+MLP([F1_w;c_w])`、その後同一のFP2–FP4・SegHead。**Encoder SA3の特徴そのものには融合しない**（これは「Encoder特徴をtokenの取得元にする」対照であり、「Encoder内にcontextを注入する」対照ではない）。
- C1-3との関係：fusion位置、点数、特徴次元、decoder残り経路、tokenizer・fusion型、追加parameter（**34,176**, d=h=32仮定）を揃えて**Global tokenの取得元（SA3 vs FP1）を主たる差**にする。特徴生成時点とgradient経路は異なるので完全に1因子以外が同一とは言い切らない。データ露出・初期checkpoint・最適化・評価契約はStep 5で固定。
- **なぜ同じ段へ戻さないか**：E3を取得してE3にfusionし、そのままSA4へ流す構成は、SA4と全FPの入力を変えるため、C1-3より後続処理が大きく変わり、**token-sourceとfusion-depthの原因分離ができない**。もし狙いが「Encoder中間注入自体」の効果なら、これは**別のC1-E3-early探索候補**として初回の最小比較から切り離す。

**推奨優先順位**：`P0` C0 + 既存C1-1/2/3は維持。`P1` Decoderによる情報再構成が真の主要関心なら**C1-4（E3-token→FP1融合）を優先的に追加検討**。`P2` 固定token-sourceでfusion位置だけを変える比較やE3-early injection（E3→E3→SA4→全FP）、複数段同時fusionは**必要な場合のみ後続の別ablation**。**P0/P1/P2は研究設計上の優先度であって実験実施承認ではない**。

**解釈とbackbone交換**：PointNet++/PTv3等に移植するときは、Encoder skipと直後のDecoder unpool/FP出力が**同じ代表点集合・channel**を持つかをモデル別に点検する。PointNeXt特有の`SA3`↔`FP1`一致を全backboneに仮定しない。C1-4のparity、src/fusionの座標対応、他windowからの勾配、full-gradient VRAMはStep 6の**検証計画**へ記載するにとどめ、S5-19-0では実行しない。

#### 7.5.11 【v1.8確定】C1-1/2/3/4の実験対象化とS5-19方針正本の運用（2026-10-11）

**【ユーザー決定・この時点で確定】**：ユーザーから「あなたが推奨する実験計画（C1-1, 2, 3, 4の取得元/融合先）をそのまま採用し、C1-4も実験します」と明示された。これにより、§7.5.9の3条件と§7.5.10の**候補**C1-4の**4条件すべてをS5-19の比較・実験対象**として採用した。提案段階と試験枠の確定を区別する。**S5-19-0の実行禁止は継続**し、この決定は今すぐテスト／学習を開始する命令ではない。

| 確定arm | token用特徴取得元（source） | context融合先（target） | 対応する後続処理 |
| --- | --- | --- | --- |
| **C1-1** | Decoder最終 `[N,32]` | Decoder最終 `[N,32]` | SegHead |
| **C1-2** | Encoder bottleneck (SA4) `≈[N/256,512]` | 同bottleneck | FP1〜FP4 → SegHead |
| **C1-3** | Decoder第1 FP後 `≈[N/64,256]` | Decoder第1 FP後 | FP2〜FP4 → SegHead |
| **C1-4** | **Encoder SA3後** `≈[N/64,256]` | **Decoder第1 FP後** `≈[N/64,256]` | FP2〜FP4 → SegHead |

**C1-4の確定解釈**：SA3への早期fusionではない。SA3を**context生成元**として用いるが、SA3のpoint featureは変更せず、FP1まで処理してからFP1後のfeatureへ注入する。C1-3対C1-4はfusion先を同じに保ち、主として**global featureの取得元**の違いを比較する。ただしgradient経路や学習容量の影響を完全に除いた比較ではない。

**【確定していない範囲】**：従来§7.5.2〜7.5.9のmean+max、token数・`d=h=32`、LOO（自己window除外）平均、Residual MLP・zero-init、parameter概算は**設計提案として保持**するが、今回のユーザー決定は明示的に**C1-1/2/3/4のsource/target・試験実施**を対象とするため、それらの暫定値を自動で最終仕様へ昇格させない。loss/update数、C2、評価契約、実装interfaceも未決定である。

**【新設した確定方針正本】**：`stage5_s5_19_policy.md`を別ファイルで作成し、現時点の**確定事項だけ**を文脈も含めて記述する。本管理書は調査証拠・提案値・判断の時系列履歴を保持する。以後の方針変更時は、**方針正本を全体再記述（追記ではない）**し、方針正本側は決定日／最終更新日等の最小限メタデータのみ更新する。変更経緯は本管理書§10（判断ID）および§13（管理書の更新履歴）へ記入する。今後Step 4のC2やStep 5/6が決定した時点で、方針正本を現行仕様として更新する。方針正本の内容と研究管理台帳の旧「未承認」履歴が異なる場合、**現在の確定仕様は方針正本＋本節＋M-021を優先**する。

### 7.6 【v1.9確定】通常C2の優先と自己window除外の独立検証（2026-10-11）

#### 7.6.1 確認資料・決定根拠・今回の作業境界

**【文書確認】**：プロジェクトソースの方針書（2026-10-11版）と本管理書v1.8、および参照チャット「Stage 5-S5-19-0」（conversationId: `6ac7ee75-9748-83e8-8b6c-63384e207a5f`）の関連発言を照合した。原本のC1-1〜4のsource/target採用を確認し、C1の平均への自己window包含、tokenizer/fusion、C2詳細は未確定と確認した。

**【ユーザー決定】**：参照チャットでユーザーは、C1/C2の比較と自己window除外がそれぞれ独立した影響を及ぼす可能性が高く、初めから複数の一般的でない構造を採用すると各手法の効果を確認しづらいことを理由に、先に通常Self-Attentionを採用し、さらに自己window除外の実験を継続すると決定した。今回の直接依頼で両文書への反映を指示された。

原本は読取専用のまま保持し、更新版を別ファイルとして作成した。今回の作業は文書確認・編集に限定し、新規文献調査、研究コード実行・変更、テスト、学習、GPU利用、privateデータ読取り、新規評価集計は行っていない。

#### 7.6.2 確定方針と保持するC1

- **C2は自己windowを含む通常のwindow間Self-Attentionを基本条件として優先する。** 基本条件に自己参照禁止の対角マスクを追加しない。
- **自己window除外は後続の独立した実験要因として検証する。** 同じC2を基準とし、除外以外を揃えた比較で扱う。
- **C1-1〜4の採用・取得元／融合先・後続処理は変更しない。** C1-4はEncoder SA3取得→Decoder FP1後融合であり、SA3特徴そのものへの早期融合ではない。
- 同一動画内共有、GT非依存token、予測後の確率mean aggregation、S5-19-0の実行禁止は維持する。

#### 7.6.3 理由と比較要因の分離

**【判断理由】**：平均対Self-Attentionと自己参照範囲を同時に変えると、結果の差がどちらに由来するか識別しづらい。通常C2を先に検証し、除外を後続比較へ分ける。自己window除外の優位性を実証済みとみなさない。

| 要因 | 変える内容 | 比較上の固定・記録原則 |
| --- | --- | --- |
| C1/C2方式 | 単純な平均型context対Self-Attention | 自己windowの包含／除外を揃え、source/target・tokenizer・fusion・学習評価条件の共通部分と差異を明示 |
| 自己window除外 | 同じC2で自己参照を許すか禁止するか | 除外以外を揃え、独立した後続比較として扱う |

**【混同を避ける解釈】**：自己除外平均C1と自己包含通常C2の差を平均対Self-Attentionだけの効果に帰属させない。C1/C2主比較は参照範囲を揃える。通常C2と対応する自己包含C1を用いる具体案は、この原則に沿う比較契約候補だが、**C1の平均範囲は今回確定していない**。旧§7.5.3等のLOO第一案は未承認の履歴として残す。不一致を残した比較を行う場合は複数要因を変更した補助比較と明示する。

**【将来の比較契約候補・未承認】**：参照範囲を揃えたC1対C2と、通常C2対自己除外C2を設計する。必要ならC1の包含／除外も組み合わせて方式と除外の交互作用を調べられるが、全組合せの実施や追加対照の採用は今回の決定に含めない。Attentionの射影・追加容量等の影響もあるため、差を参照先選択だけの純粋な効果と断定せず、parameter・optimizationの差を記録する。

#### 7.6.4 計算上の意味と未確定事項

**【概念説明・詳細実装の確定ではない】**：1 token/windowでは、通常C2の`c_w = Σ_j α_wj v_j`は自己windowの`j=w`を許す。除外C2ではSoftmax前の対角scoreをマスクし、`c_w = Σ_(j≠w) α_wj v_j`とする。自己window由来Queryは用いるため、自己特徴の全面削除ではない。残差経路や点特徴へのfusionは別の経路である。

Padding・空window・他動画を除く有効性maskを、自己window除外要因と混同しない。複数token/windowなら自己window内の全token参照を除くかを定義する必要があり、単純なtoken対角マスクと同一視しない。`M=1`で除外すると参照先がなくなるため、分岐・fusionの扱いを後続仕様で定める。通常C2の`M=1`処理やC0とのparityも今回確定しない。

**【未確定】**：C1の平均範囲、C2のsource/target・対象条件数、token数／幅・tokenizer、head数・層数、位置情報、残差・正規化・FFN、fusion・初期化、学習評価契約、採否閾値、除外実験の具体的実施条件。参照チャットのC2-1〜4は提案であり、全条件を採用済みにしない。

**【後続の診断候補・未承認】**：通常C2の自己attention量と他window参照量を確認する。ただしattention weight単独を情報共有の因果効果や性能改善の証拠とはみなさない。

**【文献・履歴の扱い】**：参照チャットのSet Transformerや対角マスク関連のT-TA／SparseBERTの説明は、今回一次資料を新規検証していないため新たな文献確認結果として転記しない。今回の基本方針の根拠はユーザーの研究設計上の決定であり、特定論文の再現決定ではない。

**【文書運用・完了状態】**：方針書は確定事項のみで全文再記述し、変更履歴を収録しない。本管理書は過去の記録を保持し、本節・M-022・U-37／U-38・v1.9履歴を追記する。Step 4は未完了のままであり、Step 5／6の完了や実装・学習開始を承認した扱いにしない。

### 7.7 Attention構造の比較：C2-S／C2-Fとブロック構造（2026-10-12、v1.10）

#### 7.7.1 作業位置・一次資料・確認範囲

**【着手・調査／提案】**：ユーザーの依頼により、Step 4のAttention構造比較を実施した。§7.6の自己window包含を両候補で固定し、C1-1〜4を保持する。以下の推奨は未承認であり、Policyは更新しない。Step 4全体は未完了。研究コード変更・テスト・モデルforward・GPU・学習・privateデータ読取り・新規集計は実施しない。

**【2026-10-12公開一次資料の静的確認】**：

| 資料 | 確認箇所・内容 | 本研究との区別 |
| --- | --- | --- |
| Vaswani et al., Attention Is All You Need, NeurIPS 2017 | [原論文](https://arxiv.org/html/1706.03762v7) §3.1〜3.3：scaled dot-product、Q/K/V/O、multi-head、残差・LayerNorm、position-wise FFN | MHA演算を参考にする。言語モデル全体、causal mask、原論文の幅・層数・学習条件を転用しない |
| Lee et al., Set Transformer, ICML 2019 | [原論文](https://proceedings.mlr.press/v97/lee19d/lee19d.pdf) §2.2、§3.1、式(6)〜(8)：MABとSAB | SABはMHA単体ではなく、残差・LN・row-wise FFNを含む集合更新ブロック。本研究のpoint-feature融合は別の独自接続 |
| Set Transformer著者実装 | [modules.py](https://github.com/juho-lee/set_transformer/blob/master/modules.py) MAB／SABを静的閲覧（masterの2026-10-12閲覧版。commit固定は今回未取得） | 標準MHAと実装上の差があるため、そのまま標準MHAの参照実装としない |

**【著者コード確認】**：MABはfc_q/fc_k/fc_vの射影後にhead分割し、scoreを全Value幅`√dim_V`で割る。標準MHAの`√(d/H)`とは異なる。射影Queryを残差へ加え、`O + ReLU(fc_o(O))`を行い、LNは`ln=False`が既定で選択可能である。`fc_o`を標準MHAの連結直後の出力射影WOと同一視しない。MAB.forwardにはpadding mask引数がない。この相違は原論文の式とコードを区別して記録し、本研究では標準演算の定義を明示する。

#### 7.7.2 比較の前提とC2-Sの具体化

同一動画の非空window数をM、1 token/windowの共通入力を`T∈R^(M×d)`とする。1 tokenは比較説明上の仮定であり採用決定ではない。両候補とも自己windowを含める。教師ラベル由来maskを使わず、他動画を混ぜない。tokenizer、source/target、point-feature fusion、位置情報条件は比較内で揃える。以下は位置情報なし・dropoutなしの演算説明であり、最終ハイパーパラメータではない。

**【本研究向け簡易案・未承認】C2-S**：Q/Kのみ射影し、Valueは入力tokenそのもの、出力射影は設けない。

`Q=TWQ, K=TWK`、`WQ,WK∈R^(d×d_a)`

`A=softmax_rows(QK^T/√d_a)∈R^(M×M)`

`C_S=AT∈R^(M×d)`

式はbiasなし表記で、biasの有無は別途固定する。自己成分Awwも学習対象。これはscaled dot-product AttentionのV=T／WOなしという制約案であり、TransformerやSet Transformerの完全な原構造を再現するものではない。旧C2-Sの全詳細が文書に残っているとは仮定せず、今回の比較用定義を明示した。

**【式からの導出】**：dropoutなしなら各contextは入力tokenの凸結合であり、全channelに同じ参照重みを使う。自己包含C1の`c_w=(1/M)Σ_j t_j`はAの全行が一様な特殊ケース。したがってC1対C2-Sは、token空間を保ちつつ均等平均を入力依存重みに変える比較として解釈しやすい。ただしQ/Kの追加容量・学習条件の影響は残る。tokenizer自体が学習可能なので「特徴変換を全く学習しない」とは言わない。pooling時に失われた点情報を復元する保証もない。

#### 7.7.3 C2-F：標準Multi-Head Attention演算

**【原論文由来の演算／本研究への接続は提案】**：head数H、`d_h=d/H`、dがHで割り切れる標準的な等幅構成を説明用に用いる。

`Q_h=TWQ_h, K_h=TWK_h, V_h=TWV_h ∈R^(M×d_h)`

`A_h=softmax_rows(Q_h K_h^T/√d_h)`、`Z_h=A_h V_h`

`C_F=Concat(Z_1,...,Z_H)WO ∈R^(M×d)`

Q/Kはどこを見るか、Vは何を送るか、Oはhead出力をどう再結合するかを学習する。H=1でもQ/K/V/Oを持つ標準のsingle-head構成であり、H>1による複数参照とV/O射影の有無は別要因。C2-S対C2-Fの差をV/Oだけへ帰属させるならhead数・Q/K幅も揃える必要がある。初回に全組合せを実施する提案ではない。

**【本研究上の利点／仮説】**：既知の標準演算に基づくため定義を追跡しやすく、異なる特徴部分空間の参照を表現できる。tokenのうち送信に有用な成分を変換する余地がある。

**【欠点／未実証】**：C1との差には重み付け、V/O射影、複数head、追加容量が含まれ、単なる選択的参照だけの効果ではない。artifactの増強・自己参照への偏り・video shortcut・過学習を防ぐ保証はない。少数windowだからmulti-headが不要、または有効とは断定しない。

**【線形性に関する留保】**：single-headなら`ATWVWO=A T(WVWO)`で、V/Oは後段fusionのcontext側線形層へ吸収できる場合がある。従ってSより常に厳密に表現力が高いとは言えず、parameterization・最適化の差もある。multi-headでheadごとにAが異なる場合は一般に1つの重み行列Aへまとめられず、異なる参照を表現できる。

#### 7.7.4 MHA演算とTransformer／SABブロックの区別

| 候補 | contextとして出すもの | 比較への追加影響 |
| --- | --- | --- |
| C2-S演算 | `AT` | Q/Kによる参照重み |
| C2-F演算 | `MHA(T,T,T)` | Q/K/V/Oとhead別参照 |
| Transformer型の1ブロック | `U=LN(T+MHA(T,T,T)); C=LN(U+FFN(U))`（dropout省略表記） | token残差、LN、tokenごとの非線形FFNが加わる |
| Set TransformerのSAB | 原論文では`SAB(T)=MAB(T,T)` | 集合更新の参考。著者コード固有の経路を標準MHAと混同しない |

MHAのW_Oは線形出力射影であり、FFNとは異なる。FFNは各tokenを別々に変換し、単独ではwindow間通信を追加しないが、Attentionで交換済みの情報を非線形に再構成できる。token残差Tは未混合の自己tokenを直接contextに渡す。点特徴側の既存残差fusionとも別経路である。

**【提案・未承認】**：本研究の初回C2では標準MHA演算を1回適用し、その出力を共通fusionへ渡す構成を第一候補とする。C2だけの追加token残差・LN・FFNは初回には導入しない方向を推奨する。共通tokenizerの正規化と点特徴fusionの残差は別論点として保持する。これは標準MHAを用いる最小接続案であり、Transformer encoder／SAB全体の再現ではない。安定性や表現力が不足する場合はブロック化を独立した後続候補とする。性能・学習安定性は未検証。

#### 7.7.5 Parameter・演算量・メモリ・勾配の理論比較

**【理論導出・実測ではない】**：共通tokenizer/fusion/backboneを除き、biasを各Linear出力に付ける仮定。C2-Sはsingle-head Q/Kの幅d_a、C2-Fは全射影幅d。LN・位置情報・dropoutは含めない。

| 演算 | parameter（biasあり） | 主要積和数／video（bias・Softmax等を除く） |
| --- | --- | --- |
| 自己包含C1 mean | 0 | `O(Md)`、共通meanを再利用 |
| C2-S | `2d d_a+2d_a` | `2M d d_a + M²d_a + M²d` |
| C2-F | `4d²+4d` | `4Md²+2M²d` |

`d=d_a=32`の例ではSは**2,112**、Fは**4,224**追加parameter。biasなしなら2,048／4,096。固定dでhead分割する場合、head数によって射影parameter総数は増えない。headごとの幅を固定して全幅を増やす設計は別である。`d=32`は過去の試算値で未確定。

2層FFNを`d→f→d`とすれば`2df+f+d`、affine LNを2個加えると`4d`。`d=32,f=128`ならFFNは8,352、LNは128で、標準MHA＋当該FFN＋2LNは合計**12,704**parameter。これは原論文の実験値ではなく、指定仮定での本研究向け概算。Set Transformer著者コードのfc_o構成のparameterをこの2層FFN概算と同一視しない。

明示的なAttention行列はSでM²、FでHM²要素、token/QKV等は概ねO(Md)。訓練メモリは保存tensor、dtype、カーネル、autograd方式で変わり、Attention行列を実体化しない実装もあり得る。full-gradientではM個のbackbone計算グラフ保持が支配的な可能性があるが、最大M・点数・実測VRAMは未確認。軽量Attentionだから全体VRAMが小さいとは断定しない。

**【勾配経路の導出】**：Sでも送信tokenへValue経路の勾配が流れ、Q/K経路から参照重みも更新される。V射影なしはstop-gradientを意味しない。FにはV/O射影の更新経路が加わる。共通fusionをzero-initした場合、初回context側勾配の遮断はS/F両方へ影響し得る（§7.5.4）。`M=1`ではSoftmaxが1となりQ/Kによる選択はなく、S出力はT、F出力はV/O変換した自己tokenとなる。C0との差には自己特徴変換が含まれ得るため、後続比較契約で扱う。

#### 7.7.6 推奨と次の判断

**【推奨・未承認】**：一般的な構造から始めるユーザー意図に沿い、Q/K/V/Oを持つ標準MHA演算（C2-F）を初回の第一候補とする。自己window包含、共通tokenizer／fusion、Attention演算1回を前提に検討し、C2のみのtoken残差・LN・FFN追加は別要因とする。C2-Sは、均等平均対入力依存重みをより限定して調べる簡易比較候補として保持し、初回に必ず追加するとはしない。

判断を求める範囲は**C2-Fを基本Attention演算とするか、およびブロック追加を分けるか**。head数、幅、bias/dropout、共通正規化、位置情報、C1平均範囲、M=1、C2-1〜4の実施数は後続議論に残す。C1/C2比較では自己参照範囲を揃える必要があるが、C1の自己包含を自動採用しない。今回の考察だけではPolicyを更新しない。

### 7.8 自己windowの扱いを揃える：初回比較と後続除外実験（2026-10-12、v1.11）

#### 7.8.1 現在の確定範囲・参照資料

**【調査・提案】**：ユーザーの次の依頼により、Step 4の自己window参照範囲を検討した。通常C2で自己windowを含めることと、自己window除外を独立した後続要因とすることは§7.6の確定事項。C1平均の自己包含、C2-F採用、M=1分岐は未確定である。§7.7の推奨を今回自動採用しない。C1-1〜4のsource/targetは保持する。

**【公開一次資料確認、2026-10-12】**：[Deep Sets](https://arxiv.org/abs/1703.06114)は順序非依存な集合処理の設計原理として参照。[Transformer原論文§3.2](https://arxiv.org/html/1706.03762v7#S3.SS2)は、encoder self-attentionが全入力位置を参照する構造とscaled dot-product／MHAの根拠として参照する。全windowの均等mean、LOO平均、M=1分岐、除外実験の組合せは本研究向けの設計であり、両論文による本タスクの実証や特定実験計画の再現ではない。

#### 7.8.2 初回比較で揃える参照集合

同一動画の非空window集合をW_v、M=|W_v|、自己windowをwとする。説明は1 token/window、dropoutなしを仮定。複数token、位置情報、dropoutの採否は別議論。

**【推奨・未承認】**：初回主比較ではC1も自己windowを平均に含め、C1/C2の参照集合をともにW_vとする。

`c_w^(C1,in) = (1/M) Σ_(j∈W_v) t_j`

`c_w^(C2,in,h) = Σ_(j∈W_v) α_wj^(h) v_j^(h)`（C2-Fならhead連結後にWO、C2-Sならv_j=t_j）

C1は全windowで同じmean contextを持ち、C2は対象windowのQueryに応じたcontextを持つ。source/target・tokenizer・fusion・自己包含・入力集合を揃えることで、参照範囲の変更を方式比較から除く。学習済み重みが同一になることは要求しない。C2のV/O・head等の追加容量差はなお残る。

**【利点】**：通常C2を優先する確定方針に適合し、mean側にLOO制約を加えない。自己除外を別要因へ分離できる。**【限界】**：C0との差には他window情報だけでなく自己tokenの再融合・追加moduleの効果も含まれる。C2が主に自己windowを参照する可能性を許すため、性能改善を他window共有の因果効果と断定できない。必要ならself-only同容量対照は後続診断候補として別途検討する。

**【式からの導出】**：M≥2で`c_w^(C1,in) = t_w/M + ((M-1)/M)c_w^(C1,out)`。自己包含と除外の差は他window側の重みも再正規化する。同じcを単に自己成分だけ引いて分母Mのままにする操作はLOO平均ではなく、context尺度も変える別条件である。

#### 7.8.3 揃える対象と自己除外の意味

| 対象 | 初回比較の原則 |
| --- | --- |
| window集合 | 同一動画の同じ非空window集合。空・padding・他動画は両方式から除く |
| 自己window参照 | C1 meanとC2 Key/Valueの両方に含める案を推奨 |
| Query／local point feature | C2 Queryは対象windowから生成。元の点特徴は両方式で保持 |
| source/target・tokenizer・fusion | 同じ位置のC1/C2比較ではできる限り共通化 |
| 残差・正規化・位置情報・dropout | C2だけの追加を黙って導入しない。採用する差を明示 |
| 学習評価条件 | データ露出・更新単位・loss等はStep 5で具体化 |

自己window除外とはcontext集約のKey/Value候補から対象windowを除くことであり、Queryやlocal point featureの削除ではない。token残差があれば未混合の自己tokenは残る。複数層では他windowを経由して自己情報が戻り得る。overlap由来の同じ元pointは他windowにも存在するため、自己window除外は自己point情報の全面除去ではない。

複数token/windowを採る場合、window単位除外には同じwindow由来の全tokenへの参照をマスクする必要がある。単なるtoken対角マスクでは不十分。Mは動画の有効window数であり、GT有効ラベルを持つwindow数やtoken総数と混同しない。

#### 7.8.4 M=1の二案と推奨

**【式からの導出、1 token/window・dropoutなし・追加tokenブロックなし】**：M=1ではC1-inはt_w、C2-Sはt_w、C2-FはValue射影とWOを通した自己tokenとなり、Q/Kによる参照先選択は起きない。MHAにbiasがあればその寄与もある。複数token/windowならM=1でもwindow内token間Attentionが起こり得るため、この退化形を一般化しない。

| 案 | 内容 | 利点・限界 |
| --- | --- | --- |
| A：通常演算を維持 | M=1でもC1-in／通常C2とfusionを実行 | 一般的な演算を保ち分岐を増やさない。自己特徴再融合は起こり、C0との差をwindow間共有と解釈できない |
| B：両方式で共通バイパス | M=1のみcontextとfusionをスキップ | singleton動画に直接のcontext介入を加えないが、通常演算に追加ルールを設ける |

**【推奨・未承認】**：一般的な構造から開始する意図に合わせ、初回はAを第一候補とし、M=1とM≥2で結果の解釈を分ける。集計方法や対象患者／検査の対応はStep 5で事前固定し、今回新規集計はしない。M=1層の結果にも共同学習した共有parameterの影響があるため、層別だけで因果分離できるとは言わない。

Bを採用する場合はC1/C2両方へ同じ条件を適用する。バイパスしても、独立に学習したC0との訓練後logits一致は保証されない。共通backbone/head重み・同じ入力等を与えたforwardでの構造上の一致と、異なるrunの予測一致を区別する。M=0は予測対象なしとして空動画契約を後続仕様で明記する。

#### 7.8.5 後続の自己window除外比較

**【提案・未承認】**：最初にC1-in対C2-inを比較し、後続で同じC2構造のC2-in対C2-outを比較する。除外C2では、Softmax前に自己windowへのscoreを禁止し、残る有効windowの間で再正規化する。C2-inから学習済み同一重みでmaskだけを変える推論介入と、同じ学習契約でそれぞれ学習するarchitecture比較は異なる。今回の後続実験は後者を想定する提案であり、実施契約は未承認。

| 比較 | 調べる問い | 残る限界 |
| --- | --- | --- |
| C1-in対C2-in | 同じ参照範囲で平均型とAttention型を比べる | 射影・head・追加容量等の差は残る |
| C2-in対C2-out | 同じAttention構造で自己参照許可と禁止を比べる | 参照重み再正規化・学習挙動も変わる |
| 必要時のC1-out追加 | 除外効果が方式に依存するか | 4セル比較による負担増、検出力・実験数は別途判断 |

M=1ではC2-outの参照先がない。zero contextだけではbiasやlocal featureを持つfusionが作用し得るため、非介入を意図するならfusion全体のバイパスが必要。初回Aを選ぶ場合、C2-inは自己処理、C2-outはバイパスという差になるため、M=1を含む差は純粋なwindow間参照除外の効果ではない。除外比較の直接解釈はM≥2を中心とし、M=1の分岐と結果は別に明示する。M=1を両方式で共通バイパスする案も残すが、基準C2の契約を後から黙って変更しない。

M=2・1 token/window・対角除外では、各headの参照先が1つになりweight=1、Q/Kによる選択はなくなる。C2-FのV/O変換は残るのでC1-outと同一とは限らない。M≥3では他window間の選択が可能。後続ではwindow数に応じてこの意味の違いを評価契約へ反映する。

通常C2のself attention量は1 token/windowならheadごとのAwwで記述できる。均等重みの基準は1/Mなので、Mの異なる動画の生の対角weightをそのまま比較しない。Attention weightは参考診断であり、他windowが予測に因果的に寄与した証拠とはしない。診断の実施・閾値・追加介入は未承認。

#### 7.8.6 未決事項と文書運用

今回の推奨は、(1)初回C1を自己包含平均とする、(2)通常C2と参照集合を揃える、(3)M=1は通常演算を維持して別に解釈する、(4)自己除外は後続の同じC2内で比較する、という組合せ。C1包含とM=1処理はまだユーザー採用決定がない。C2-Fも§7.7の推奨段階。Policyは変更せず、本節・M-024・U-40／U-41を管理書へ追加する。Step 4全体は未完了、Step 5／6未着手。研究コード変更・テスト・forward・GPU・学習・privateデータ読取り・新規集計なし。

### 7.9 【v1.12確定】自己window参照範囲のユーザー採用（2026-10-12）

**【ユーザー決定】**：「今回あなたが推奨する方針を採用します。文書を更新し、3. C2の取得・融合位置と実験数を整理するに着手してください」という直接指示を受領した。直前§7.8の推奨：(1)初回C1は自己windowを含む全非空windowの均等平均、(2)通常C2と同じ参照集合、(3)M=1でも通常のcontext／fusionを維持しM≥2と別に解釈、(4)自己除外は後続の同じC2内比較、を採用済みとする。層別集計・採否はStep 5、後続除外のM=1 fallbackは後続仕様で定める。C1-1〜4は保持。

**【承認範囲】**：前々回§7.7のC2-F推奨は別論点として未採用。C2-S/F、token数・head数・token残差／LN／FFN、C2位置／実験数は未決。旧§7.8の未承認表記は当時の履歴であり、現在は本節／M-025／現行Policyを優先。Policyは確定事項だけで全文再記述し、理由と履歴を本書へ記録した。sources原本は変更しない。実行禁止は継続する。

### 7.10 C2の取得・融合位置と実験数（2026-10-12、v1.12、提案・未承認）

#### 7.10.1 根拠と4候補

**【一次資料】**：[PointNet++原論文](https://arxiv.org/pdf/1706.02413) §3.4は距離に基づく特徴補間、skip連結、学習可能なpointnet変換による伝播を記述する。[Set Transformer](https://proceedings.mlr.press/v97/lee19d.html)は集合要素間Attentionの参考。どちらも本研究のwindow tokenを4地点へ融合する構成を提唱したものではない。位置定義・shapeは§4／§7.5.9〜11の既存固定commit監査を用いる。今回OpenPoints固定commitのGitHubページ／raw URLはWeb取得に失敗し、新たにコード再検証した扱いにはしない。

| 候補 | Token source | Fusion target | 幅／点数（概形） | 融合後 |
| --- | --- | --- | --- | --- |
| C2-1 | Decoder最終 | Decoder最終 | 32／N_w | SegHead |
| C2-2 | SA4 bottleneck | SA4 bottleneck | 512／約N_w/256 | FP1〜4 → Head |
| C2-3 | FP1後 | FP1後 | 256／約N_w/64 | FP2〜4 → Head |
| C2-4 | SA3後 | FP1後 | source/targetとも256／約N_w/64 | FP2〜4 → Head |

C2-4はSA3取得→FP1後融合でありSA3早期注入ではない。4条件は別architectureで、多段同時融合ではない。C1の4条件採用をC2の全条件採用へ自動拡張しない。

#### 7.10.2 処理経路と比較の意味

**【設計案・interface実装未決】**：全windowの未融合sourceを取得→token/context→各targetへ1回融合→後続処理。

- C2-1はDecoder最終まで処理して融合し、Headへ戻す。後続FPによるcontext変化を増やさないが、元point解像度のfusion負担がある。
- C2-2はSA4で融合し全FPへ伝播。融合点数は少ないが、粗いsourceの希少特徴損失、512chの容量差、全FPでcontextが変形する影響がある。
- C2-3はFP1まで処理し、FP1特徴からtokenを作って融合する。深部補間・skip統合済みsourceと後続FPの組合せを検討する。
- C2-4はSA3を保持しSA4→FP1を通常処理。SA3由来contextをFP1へ融合する。SA3の既存skip経路とcontext経路を区別し、sourceをtargetへ直接加算する案とはしない。

融合後sourceの再poolによる反復context更新や、処理済みwindowだけ融合featureをtokenへ混ぜる非対称更新は初回候補に含めない。Full-gradientでは対象windowのlossから他windowのsourceへ勾配が流れ、fusion初期化の影響は別に管理する。

**【主比較】**：C1-k対C2-kを同じsource/target・自己包含・M=1規則、共通tokenizer/fusionと学習評価契約で比較。C2の射影・容量差は残る。

**【source比較】**：C2-3対4は融合先・後続FP・幅を揃え、Encoder中間対Decoder再構成後のtoken源を比べる。C1-3/4とC2-3/4の4セルで方式×sourceの相違も調べられるが、特徴生成時点・勾配経路が異なるためDecoder補間だけの因果効果とは断定しない。

**【統合architecture比較】**：C2-1/2/3はsource・target・幅・点数・後続FPが同時に変わる。差を取得位置だけ／融合位置だけへ帰属させない。深い融合が常に有利、bottleneckが最もsemantic等の仮定は置かない。

#### 7.10.3 コスト・移植性

固定token幅d・同じAttentionならAttentionの追加parameterは位置に依存しない。Native幅・fusion点数によりtokenizer/fusion容量・計算は変わる。未承認のmean+max／Residual MLP、d=h=32、biasあり標準MHAという試算仮定なら、C1に4,224を加え、C2-1は9,504、C2-2は71,424、C2-3/4は38,400追加parameter。採用済み仕様・実測値ではない。

注入点数だけで全訓練VRAMは決まらず、full-gradientのbackbone活性保持、待機段、skip、recomputeに依存する。C2-3/4の同shapeからVRAM一致も断定しない。最大M・点数・実機VRAMは未確認で、資源計画はStep 6。Backbone交換時は最深／中間復元／最終等の意味的段を定義し、PointNeXt-SのSA3↔FP1一致を一般化しない。

#### 7.10.4 実験数と推奨

**【仮定】**：C2 operatorは1種類、初回自己包含のみ、共通契約のC0を1つの対照として共有できる場合。Seed反復、ハイパーパラメータ探索、自己除外、別backboneは数に含めない。

| 案 | C2対象 | C0＋確定C1四条件＋C2のarchitecture数 | 比較範囲 |
| --- | --- | --- | --- |
| 最小案 | 事前指定した1位置 | 6 | 方式差はその位置のみ |
| source優先縮小案 | C2-3／4 | 7 | 同じ融合先で方式×sourceを検討。最終／bottleneckの方式差は未検証 |
| 完全対応案 | C2-1〜4 | 9 | 全C1に対応する方式比較、縮小案よりC2の2条件分増加 |

**【推奨・未承認】**：設計上の第一案はC2-1〜4の完全対応案。確定C1が既に4条件あるため、独立した新機構を増やすのではなく同じAttentionを同じ4地点で比べられる。方式効果の位置依存を先に排除しない。ただし資源・run予算が未確定なので全4条件実施を今回確定しない。

優先順の提案は**C2-3/4を先に、C2-1/2を次に**。3/4は融合先・幅・後段が揃い、Encoder対Decoder sourceという既存の主要関心に直結する。1/2はHead直前とbottleneckを補う。性能予測や実機順の確定ではない。資源制約がある場合は事前指定3/4の7条件案を代替とし、結論を未比較位置へ一般化しない。

C1最良位置だけを選んでC2を実施する案は方式×位置を見落とし、validation選択に依存するため第一案としない。探索後に位置を選ぶなら探索／確認を区別し、選択規則と検証方法をStep 5で事前固定する。Seed数rなら一律反復で9r／7r runだがr・予算は未決。S/F両方や自己除外を全位置に掛け合わせる全面探索を初回へ自動追加しない。

**【判断待ち】**：全4条件か縮小2条件か、優先順、C2 operator。候補・実施数をPolicyへ採用済みとして転記しない。Step 4は進行中、Step 5／6未着手、実装・実験なし。

### 7.11 【v1.13確定】C2-1〜4の完全対応採用（2026-10-12）

**【ユーザー決定】**：「完全対応を採用します。文書を更新しつつ、4. 共通tokenizer・fusionとコストを具体化するに進んでください」と指示された。§7.10のC2-1〜4をすべて実験対象として採用し、対応するC1-1〜4と比較する。Source/targetと後続経路は§7.10表どおり。C2-4はSA3取得→FP1後融合でSA3早期融合ではない。C0＋C1四条件＋C2四条件の9 architecture比較枠とする。

**【理由・採用範囲】**：同じAttention構造を同じ4地点で比べ、方式効果の位置依存を先に排除しない。縮小2条件案は初回の採用計画としないが当時の代替として記録を保持する。C2-F採用や3/4→1/2の実施順、seed数・GPU予算まで承認されたとは扱わない。実行禁止は継続。Policyは確定事項のみで全文再記述し、履歴はM-027／§13に残す。

### 7.12 共通tokenizer・fusionとコストの具体化（2026-10-12、v1.13、提案・未承認）

#### 7.12.1 一次資料と本研究への接続

| 資料 | 静的確認した構造 | 本研究での扱い |
| --- | --- | --- |
| [PointNet原論文](https://arxiv.org/pdf/1612.00593) Fig.2 | Maxでglobalを作りlocal特徴へconcatして点分類 | 全体特徴を局所へ返す原理。window間通信の実証ではない |
| [PPFNet原論文](https://arxiv.org/pdf/1802.02669) §4／Fig.2 | Local patchの特徴をglobal max→local concat→MLP | Global-to-localの先例。点群matchingであり超音波segmentationではない。CVF URLは取得失敗後arXiv原論文で確認 |
| [Attention-based Deep MIL](https://proceedings.mlr.press/v80/ilse18a/ilse18a.pdf) §2.4 | 学習可能な重み付きinstance pooling | Pooling代替として参照。Window間Self-Attentionと別の設計要因、bag学習結果を転用しない |
| [FiLM](https://arxiv.org/abs/1709.07871) 原論文概要 | 条件に基づくfeature-wise affine変換 | Fusion代替。残差MLPの優位性や本タスクの性能保証には使わない |

2026-10-12に公開一次資料のみ確認。以下のmean+max射影、残差MLP、幅32、初期化、コスト表は本研究向けの提案・理論導出であり、原論文の仕様再現や実測ではない。研究実装・GPU・privateデータ読取り・新集計なし。

#### 7.12.2 共通化の範囲

取得元特徴を`S_w∈R^(n_s,w×D_s)`、融合先を`F_w∈R^(n_t,w×D_t)`、token幅d、fusion hidden幅h_fとする。初回の全8条件でtokenizer/fusionの型・d・h_f・activation・正規化・初期化方針を共通化する案。Native幅に合わせた入出力層のサイズは異なる。対応C1-k/C2-kは同じ構造・同じ初期値を与える設計を提案するが、独立学習後の重み共有は要求しない。Window間では同一module重みを共有。異なるarchitecture間の訓練重みをtieしない。

C1-4/C2-4はDs=Dt=256でもsourceとtargetの値・経路が異なる。Tokenizerはsourceだけ、fusionはtargetだけへ作用する。C0にはtokenizer/fusionを追加しない。同じseed番号だけで初期重みの一致は保証されないため、共通moduleの初期値一致と乱数条件はStep 5／6で具体化する。

#### 7.12.3 Tokenizer第一候補と代替

**【推奨・未承認】**：1 token/window、実点のchannel-wise meanとmaxをconcat→biasありLinear(2Ds→d)→affine LayerNorm(d)。`d=32`を初回幅の第一候補とする。追加のpoint MLP・learned pooling・複数tokenは初回に加えない方向を推奨。

`μ_w = (1/n_s,w)Σ_i S_wi`、`m_w = max_i S_wi`（channel別）

`t_w = LN(W_t[μ_w;m_w]+b_t) ∈R^d`

Meanは分布全体、maxは強い応答を残す狙い。希少大腿骨点の信号がmeanで薄まる一方、maxはartifact・他の骨に支配され得る。Maxの各channelは別の点に由来し得るため、1つの骨領域のまとまった表現とは限らない。2Ds→32の圧縮やLNで情報が失われる可能性もあり、両統計の併用で問題が解消するとは断定しない。特徴幅32は最適値でなく比較を制限する初期候補。幅増加はtokenizerとAttention容量も同時に増やすため別の後続比較。

| 代替 | 利点 | 欠点／初回での扱い |
| --- | --- | --- |
| Meanのみ | 最小限、安定した全体統計 | 希少信号の希薄化。後続のpooling比較候補 |
| Maxのみ | 少数点の強い応答を残す | Artifact・極値依存、頻度情報なし。PointNetと同型原理だが自動採用しない |
| Mean+max→1 token | 2種類の統計を残しtoken数を固定 | 圧縮・誤った強応答の限界。第一候補 |
| Learned pooling | 点の重要度を学習できる | GT非依存でもshortcut・追加容量の要因が増える。MILの結果で優位と仮定しない |
| 複数token／meanとmax別token | 1 tokenへの圧縮を緩和 | C1の集約方式、C2の集合サイズ、自己window maskが変わる。独立後続案 |

各取得段の実点／代表点を対象とし、GT valid_mask・positive点選択を使わない。Paddingがなければ全stage出力が対象。Paddingを使う場合はadapterが当該段の実在点maskを供給し、入力段のpoint_indicesを代表点のmaskへ無条件に流用しない。Maxではpaddingを除外し、mean分母は実点数。空windowはtokenを作らない。

Window間C1は確定の自己包含均等平均。短tail・点数の少ないwindowも1 tokenとして扱う本案は、全ユニーク点meanではない。点数重みやconfidence重み、overlap補正を追加の暗黙処理として入れない。Explicit PEは初回なしを候補とするが未確定で、距離／順序を直接扱えない欠点を記録する。C2のみ別のpooling／token LNを使わない。

#### 7.12.4 Fusion第一候補

**【推奨・未承認】**：biasあり2層pointwise MLPを残差として加える。Hidden幅`h_f=32`、GELU、fusion専用LN/GN・dropout・追加gateなしを第一候補とする。

`ΔF_wi = W_2 GELU(W_1[F_wi;c_w]+b_1)+b_2`

`F_tilde_wi = F_wi+ΔF_wi`

既存Headと後続FPを保持し、各target点で局所特徴とcontextの相互作用を学習する。FiLMのscale/shiftとは異なる本研究向け残差接続。32hiddenは512ch targetにも共通に適用するため、更新ΔFはb2を基点とするW2の列空間（rank≤32）のaffine部分空間に制限され、低容量の残差adapterとなる。性能保証はない。幅をnative幅に比例させる案は容量要因を増やすので初回に自動採用しない。

代替の`F+W_c c`は軽いが各点へ同じ変位を渡す。FiLMはcontext依存のscale/shiftを局所特徴に適用できるが別のfusion要因。Point-to-window cross-attentionはC1の単純mean対照を変える。初回には同じ残差MLPを両方式で使う案を推奨する。

`c=0`でもlocal入力・biasによりΔFは非ゼロとなり得るため、zero contextは非介入と同義ではない。C0との差は共有情報と追加局所容量を含む。M=1も確定方針どおり通常演算を実行し、旧§7.5のM=1 bypass案を復活させない。

#### 7.12.5 初期化・parity・勾配

**【推奨・未承認】**：Fusion最終LinearのW2とb2のみzero-init。Tokenizer、fusion第1Linear、採用するAttentionは通常の非ゼロ初期化とし、全層ゼロにはしない。LNの初期γ=1／β=0を候補とする。具体的random分布、LN epsilon等は実装契約へ残す。

これにより、finiteな入力等を前提に追加直後の`F_tilde=F`はM≥1で成立する。初期backbone／head・入力・mode等が同一ならC0型forwardと一致する設計だが、乱数・数値誤差・既存dropout等を含む実機parityはStep 6で検証する。独立に学習したC0との訓練後一致を保証しない。

初回backwardでW2／b2は一般に更新され得るが、fusion第1層・tokenizer・Attentionへのcontext branchのloss勾配はW2=0によりゼロになる。Backboneのidentity経路の勾配は残る。W2更新後にはcontext側も学習可能だが、非ゼロ勾配を全データ／全parameterで保証しない。Full-gradient graphと初回の非ゼロ勾配は別である。

小さい非ゼロW2初期化は初回からcontext勾配を許し得るが、初期identityを失い尺度選択が増える。Zero gateも初回のbranch勾配を止める。第一候補はzero-initとし、初回／更新後のgradient検証を分けて計画する。初期forwardのC0一致は通信効果や学習後性能の証明ではない。

#### 7.12.6 Parameter概算（biasあり、実測ではない）

`P_tok = 2Ds d+d+2d = 2Ds d+3d`（射影biasとaffine LN）

`P_fus = (Dt+d)h_f+h_f+h_f Dt+Dt`

C1のmeanにparameterなし。C2-Fを採る場合、等幅Q/K/V/Oとbiasで`P_att=4d²+4d`を加算。C2-Sなら`2d d_a+2d_a`。以下は第一候補d=h_f=32、C2-F演算のみ・PE／追加blockなしの条件付き試算であり、Attention方式は未採用。

| 対応位置 | Ds／Dt | Tokenizer | Fusion | C1追加計 | C2-F追加計 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1：最終→最終 | 32／32 | 2,144 | 3,136 | 5,280 | 9,504 |
| 2：SA4→SA4 | 512／512 | 32,864 | 34,336 | 67,200 | 71,424 |
| 3：FP1→FP1 | 256／256 | 16,480 | 17,696 | 34,176 | 38,400 |
| 4：SA3→FP1 | 256／256 | 16,480 | 17,696 | 34,176 | 38,400 |

上記は既存backbone／headを除く各モデルの追加parameter。全8条件のparameterを合算して1モデルの容量としない。Attentionは4,224で位置非依存、native幅による共通部差は大きい。3/4の容量一致は勾配経路・activation一致を意味しない。Biasなし・LNなし・FFN追加なら再計算が必要。

#### 7.12.7 演算量とメモリ

**【理論概算】**：1 videoのsource点数合計Ns=Σ_w n_s,w、target点数Nt=Σ_w n_t,w。Poolingはmean加算とmax比較でO(Ns Ds)、射影の主要積和は`2M Ds d`、LNはO(Md)。素朴なfusion積和は`Nt[(Dt+d)h_f+h_f Dt]`で、bias・GELU・残差加算を除く。

| 位置 | Source pooling要素の目安 | Target点数の目安 | Fusion主要積和／target点（d=h_f=32） |
| --- | --- | --- | ---: |
| 1 | 32N_w | N_w | 3,072 |
| 2 | 512N_w/256=2N_w | N_w/256 | 33,792 |
| 3／4 | 256N_w/64=4N_w | N_w/64 | 17,408 |

目安shapeに基づく前処理／fusion部分の比較であり、backboneのforward/backward、sampling、後続FP、カーネル効率を含む全runtimeではない。Pooling加算／max比較とMACは同じ演算数として無条件に足さない。実時間・GPU可否は未測定。

Concatの第1Linearは数学的に`W_H F_wi + W_c c_w+b1`と分けられ、context項をwindowごとに1回計算すればfusion積和は`2Nt Dt h_f + M d h_f`になる。d=h_f=32なら点あたり2,048／32,768／16,384、windowあたりcontext射影1,024が別に必要。Parameterやモデルの意味は変わらないが、数値順序・実装効率・autograd保存量は異なるため実装段階で判断しparityを計画する。実装変更は今回行わない。

C1 meanはO(Md)。標準MHAなら主要積和`4Md²+2M²d`、明示Attention行列HM²。一般にはprojection／attentionより点特徴fusionやbackboneが負担を占め得るが、最大M未確認のため実機負荷を断定しない。

Fusion hidden activationは概ねO(Nt h_f)、素朴なconcatはO(Nt(Dt+d))、token/QKVはO(Md)、Attentionは実装によりHM²等の保存を伴う。Pool max index・backward保存tensor・AMP・optimizer state・backbone/skipも加わる。分割Linearやbroadcastでconcat実体化を避けても全backbone graphのfull-gradient保持は残る。正確なbytes・VRAM peak・recompute方針はStep 6で見積り／将来検証計画とし、実測しない。

#### 7.12.8 推奨案と残る判断

**【推奨・未承認】**：初回の全C1/C2に、1 token/window、mean+max→Linear→LN、d=32、concat→2層Residual MLP、h_f=32、GELU、W2/b2 zero-init、fusion専用norm／dropout／gateなし、明示PEなしを共通候補として提示する。Tokenizer/Fusionに別の学習可能なpoolingや複数tokenを初回から加えない。

**【未決】**：上記の採用、AttentionのS/F・head数・層数・bias/dropout・block、token LN epsilon／random初期化の数値、実施順、seed・学習契約、採否基準、M=0／除外fallback、実装interface／parity／資源計画。候補をPolicyの確定仕様に昇格させず、Step 4をまだ完了としない。9 architecture枠の採用は試行回数や学習開始の承認ではない。

### 7.13 【v1.14確定】共通tokenizer・fusionと事前コスト仮定の採用（2026-10-12）

**【ユーザー決定】**：「共通tokenizer・fusionの第一候補を採用し、この概算をテスト開始前の仮定として利用します。文書を更新し、Step 4の残る作業をまとめてください」と指示された。§7.12.8の第一候補を採用する。1 token/window、channel-wise mean+max→biasありLinear→affine LN、d=32。Fusionはconcat→biasあり2層Residual MLP、h_f=32、GELU、最終W2/b2 zero-init。Token LN初期γ=1/β=0。他の学習可能な層は通常非ゼロ初期化。初回は追加point MLP・learned pooling・複数token・fusion専用norm/dropout/gate・明示PEなし。

**【採用理由・限界】**：C1/C2の対応位置で共通化し、要因を増やさず局所特徴とcontextの相互作用を許す。希少特徴保持、artifact回避、性能改善の保証ではない。初期fusionのidentityと初回context勾配ゼロを両方記録し、full-gradient方針を保持。M=1も通常演算。C0との差には追加局所容量が残る。

**【コストの位置付け】**：§7.12.6〜7のparameter／主要積和／activation概算をテスト開始前の仮定として使用する。C1追加parameterは位置1〜4で5,280／67,200／34,176／34,176。C2-Fの場合は各4,224追加だがC2-F採用ではない。Attention仕様確定後に前提との整合を確認し、異なれば再計算する。Pooling比較とMAC、前向き演算と訓練全体、activation要素数とVRAM peakを区別。実測値へ読み替えず、旧概算も履歴として残す。

Policyを確定事項の現行全文へ更新。§7.12の未承認表記は当時の記録として保持し、本節／M-029で後続採用を明示する。今回の採用にはC2-S/F、head数、Attentionブロック、実施順・seed・学習予算の決定を含めない。テスト・モデルforward・GPU・学習・private読取り・新集計は行わない。

### 7.14 Step 4の残作業と後続Stepへの引継ぎ（v1.14）

**【現状】**：目的、C0、C1/C2四位置、自己window参照範囲、M=1、共通tokenizer/fusion・初期化は確定。Step 4全体は未完了。以下は残作業の整理であり、新たな採用決定ではない。

| 残作業 | 決める内容／完了条件 | 現在の推奨・位置付け |
| --- | --- | --- |
| R4-1 C2基本演算 | Q/KのみC2-SかQ/K/V/O C2-Fか。入力・出力32幅と内部射影幅、head数・1 head幅を明示 | §7.7の標準MHA C2-Fを第一候補として維持。未採用。全幅32のhead分割ならparameterはhead数で増えないが参照表現は変わる |
| R4-2 C2ブロック契約 | Attention適用回数、token残差・追加LN・FFN、Attention側bias/dropoutを固定 | MHA演算1回、C2専用残差/LN/FFNなしを推奨済み、未採用。共通token LN／point残差とは別。Bias/dropoutは明示決定が必要 |
| R4-3 境界・mask契約 | 当該stageの実在点mask、動画内token padding mask、M=0扱いを論理仕様として記す | GT非使用・非空windowのみは確定。全mask時の演算やNaNを避ける契約を後続で固定。後続自己除外のM=1 fallback・M=2解釈は独立仕様として残す |
| R4-4 構造・勾配・コストの最終整合 | 採用Attentionを9 architecture一覧へ反映。各source→token→context→fusion→後続処理と勾配経路、条件付き概算を照合し、Step 4採用／未決一覧を閉じる | SA3取得→FP1融合を保持。Zero-init初回とW2更新後を区別。Attention変更なら概算再計算。性能・VRAMの実測は不要かつ今回禁止 |

**【進め方の提案】**：R4-1／2を一つの具体的Attention仕様として議論し、R4-3を整理してR4-4で文書整合を確認する。既に採用済みのtokenizer/fusionを再探索せず、変更する場合のみ独立した設計判断として扱う。自己除外・learned pooling・複数token・FiLM・別backboneは初回へ自動追加しない。

| 後続段階 | 引継ぐ未決事項 |
| --- | --- |
| Step 5：比較・評価 | 同じ初期backboneと共通module初期値、seed、loss正規化、sampler/update/学習量、実施順・run予算、weighted CE条件、M=1／M≥2層別、FP/FN・不一致・誤予測一貫化・shortcut、採否規則。C1/C2差にはAttention容量差、C0差には融合MLP容量差が残ることを明示 |
| Step 6：実装・検証・資源計画 | Feature adapterの取得・再開interface、stage maskの実装、LN epsilon・初期化数値、fusion等価分割、同一初期値の実現、初期identity／更新後勾配・動画分離・paddingのparity/synthetic検証計画、full-gradient VRAM・dtype・recompute計画。テストや実測の実施は今は行わない |
| 後続独立実験 | 同じC2内の自己参照許可／禁止。対象位置・M=1 fallback・run数を事前指定。必要性が生じたpooling/token数/fusion変更やbackbone交換も別要因 |

数値上の実装既定値まで全てStep 4で決める必要はないが、後続段階・担当契約を明示して曖昧な自動補完を防ぐ。Step 4完了判断はAttentionと境界仕様を整理した後に行う。Step 5／6は未着手。最終の管理チャット向けreportは全Stepの整理後に作成する。

### 7.15 【v1.15確定】C2基本演算・幅・headとConfig要件（2026-10-12）

**【ユーザー決定】**：C2-F、32次元統一、4 heads／幅8を採用。実装時にConfig等で設定可能とする要望も採用要件とする。Q/K/Vは全幅32を4分割し、各headのscoreを√8で除してKey方向にsoftmax、Value集約を結合しO射影で32へ戻す。全C2四条件に同じ初回設定を適用。自己包含、1 token/window、C1自己包含、M=1通常演算、共通tokenizer/fusion・zero-init、9 architecture枠を保持。

**【理由・範囲】**：標準Q/K/V/O演算に基づき、幅探索を初回に増やさず複数の参照を表現する。4 headsが最適である証拠ではない。C1との差にはV/O・容量差も含まれる。実装時は全幅・head数を設定可能とし、head幅=全幅／head数と整除条件、tokenizer/fusion接続の整合、使用設定の記録を要件化。Configキー・実装はStep 6。将来変更できることと初回設定・探索の承認を区別し、head幅を矛盾する独立値として受け入れない。

**【残る条件】**：適用回数、Attention側bias/dropout、token残差・追加LN・FFNは未採用。§7.12のC2追加parameter表は基本演算・全幅が確定したが、biasあり・追加ブロックなしは条件付き。Biasあり4,224／なし4,096。固定全幅ならhead数変更でparameterは増えないが、明示Attention行列はHM²。M=1ではsoftmax=1でQ/Kによる参照選択のloss勾配はなく、V/O自己変換が残る。通常MHA採用はTransformer／SAB全体の採用ではない。

### 7.16 Attentionブロックの判断内容（v1.15、提案・未採用）

公開一次資料として[Transformer原論文](https://arxiv.org/html/1706.03762v7) §3.1〜3.3／§5.4と[Set Transformer](https://proceedings.mlr.press/v97/lee19d.html)を2026-10-12に再確認。Transformer encoderはMHAとtoken-wise FFNに残差・LNを組み合わせる。SABの詳細は既確認§7.7を参照。以下の最小接続は本研究向けの設計提案で、これらの完全ブロック再現ではない。

| 判断 | 選択肢・研究上の意味 | 初回推奨・未採用 |
| --- | --- | --- |
| MHA適用回数 | 1回なら全windowへ直接参照。複数回は更新tokenから再参照し容量・間接情報伝播を増やす。独立重み／共有重みも別仕様 | 1回。積層・反復なし |
| Token残差 | C=T+MHA(T)なら未混合の自己tokenをcontextへ直接残す。C=MHA(T)ならMHA出力を融合する。自己参照許可とは別要因 | 追加なし。共通point残差fusionは維持 |
| C2専用LayerNorm | 入力・出力または残差周辺を正規化し尺度を調整する。追加するなら位置を固定、残差ブロックならpre/post-norm等の順序も別判断 | 追加なし。共通tokenizerのLNは維持。出力尺度の安定性は未検証 |
| Token-wise FFN | 各tokenへ非線形変換。FFN自体はwindow間通信ではないが交換後の表現を再構成。幅・活性化・残差等とparameter増加を伴う | 追加なし。point fusion MLPは維持 |
| Q/K/V/O bias | ありは射影のoffsetを学習、なしは128 parameter減。本タスクでの優劣未証明 | 全4射影biasあり。既存コスト仮定に整合 |
| Attention dropout | Attention重みを訓練時に確率的に落とす。採用時は箇所・率・推論動作を固定。少数window・M=1でも挙動を変え、性能利得は未証明 | Attention重みdropout=0。C2専用出力dropoutもなし。既存backbone/headの条件は維持 |

**【推奨仕様】**：`T=Tokenizer(S)`、`C=MHA(T,T,T)`を1回、Q/K/V/O biasあり、Attention dropout=0、追加token残差／LN／FFN／出力dropoutなし、Cを共通fusionへ渡す。入力Tは既に共通LN済み。これによりMHAのO射影とFFN、token残差と点特徴残差を区別し、初回の比較要因を限定する。学習安定性が不足した際のブロック化・dropoutは独立後続判断であり自動切替しない。

**【留保】**：追加LNなしが最適とは証明されておらず、MHA出力尺度は学習で変わる。Bias・dropout・ブロック等を将来設定可能にする詳細範囲はStep 6で検討し、ユーザー採用済みの幅／headのConfig要件から全オプション実装を自動承認しない。Step 4はR4-2〜4が残り、Step 5／6未着手。モデル実装・テスト・forward・GPU・学習・private読取り・新集計なし。

### 7.17 【v1.16確定】Token側ブロック要素とConfig切替の採用（2026-10-12）

**【ユーザー決定】**：Token側の残差／追加LayerNorm／Token-wise FFNを初回すべて有効とし、将来実装時にConfigで個別オン／オフ可能とする。その他は§7.16推奨どおりMHA1回、全Q/K/V/O biasあり、Attention重みdropout=0・追加出力dropoutなし。既存backbone/headの条件、共通token LN／point残差fusion、zero-init、自己包含・M=1、C1/C2四条件対応を維持。

**【採用の意味】**：標準的なtoken更新ブロックに近づけ、未混合tokenの保持、尺度調整、交換後の非線形変換を加える判断。C1との差はMHAだけでなく残差／LN／FFNの処理・容量を含むため、初回結果を参照先選択だけの効果と呼ばない。Configの切替は将来の独立したablationに用いる要件であり、初回9条件へ全オン／オフ組合せを追加しない。C1へ同じFFN等を自動追加しない。

**【未指定の詳細】**：LNの位置・個数・pre/post-norm、残差のMHA側／FFN側への具体的接続、FFNの幅・活性化・biasは未決。例として`U=LN1(T+MHA(T))`、`C=LN2(U+FFN(U))`のpost-norm、FFN32→128→32・GELU・biasありを候補とするが、今回の要素採用からこの順序を確定しない。Pre-normは別候補。切替時に残差・LN・FFNが互いを暗黙に切り替えない契約と、使用Config記録をStep 6で具体化する。研究コードは今回変更しない。

**【コスト修正】**：従来C2追加値9,504／71,424／38,400／38,400は共通部＋MHAだけの小計であり、現在の初回C2総量ではない。2層FFNを32→f→32、biasありと仮定すると`64f+f+32=65f+32`、affine LN1個につき64 parameter追加。FFN幅128・LN2個という未採用候補なら8,352+128を加算し、C2総追加は17,984／79,904／46,880／46,880となる。MHA＋当該FFN＋LN2個は12,704。残差自体のparameterは0、FFN主要積和は64Mf、LN・残差はO(Md)。仕様確定後に事前仮定を更新し、実測値と区別する。初回fusion W2=0のcontext側勾配ゼロはブロック追加後も残る。

### 7.18 境界条件の判断内容（v1.16、提案・未採用）

境界契約は点の実在性、tokenの実在性、教師ラベルの有効性を区別する。以下は新規実測や実装調査ではなく、採用済み条件から必要となる仕様整理。

| 項目 | 採用済み前提 | 残る判断・推奨案（未採用） |
| --- | --- | --- |
| Stageの点padding | GT valid_mask非使用、実点のみmean/max | 各source段の実在代表点maskをadapterから取得。Mean分母は実在点数、maxでpaddingを候補から除外。入力point_indicesを各stage maskへ無条件転用しない |
| 空window | 非空windowのみcontext対象 | Tokenizer実行前に空windowを除外。元の非空windowで内部stageが0点になればsampling／adapter異常として検出し、通常の空windowと混同しない |
| 動画単位token padding | 他動画混入禁止 | 動画ごと独立Attentionを論理契約とする。Batch paddingがある場合は無効Key/Valueを除外し、無効Queryの出力をfusion/lossへ渡さない。残差／LN／FFN後もpadding行が実tokenとして復活しないよう最終出力で無効化 |
| M=1 | 通常演算とfusionを維持 | 新blockでもbypassなし。MHAの参照選択はなく、V/O・token残差／LN／FFN自己変換を含む結果として解釈。層別評価はStep 5 |
| M=0動画 | 未決 | 全mask softmaxを実行せずcontext経路をskipし、空であることを明示記録。予測点は0。Batchに有効動画がなくなった場合も学習経路をskipする論理案。Loss分母／optimizer-update数への扱いはStep 5で別途固定 |
| 非有限値・shape違反 | 未決 | NaN/InfやDs/Dt・head整除・点対応違反は明示的エラー。0 tokenへ黙って置換したり、無効window除外で隠さない。Sanitize方針が必要なら独立判断 |
| Overlap・短tail | 元point対応／確率mean維持、均等window平均 | 重複点はwindow内の実点として扱い、contextで暗黙dedupしない。短tailをpaddingと混同せず有効tokenにする |
| 後続自己除外 | 初回に導入しない独立要因 | M=1の参照先なしfallbackを事前指定。全mask softmax禁止。例：Attention出力0として残差／LN／FFNとfusionを通常実行する案はblock全bypassと異なるため、今は未決とする |

**【解消順の提案】**：①実点／非空window／token padding、②M=0と異常値、③後続自己除外の未決範囲を整理。新blockの順序・FFN詳細も確定してから最終コスト・勾配・9条件一覧を照合しStep 4を閉じる。境界案はPolicyへ確定事項として転記しない。Step 5／6未着手、実装・テスト・GPU・private読取りなし。

### 7.19 【v1.17確定】動画単位Batchと初回境界条件（2026-10-12）

**【ユーザー決定】**：Batchのデータ分割単位を動画とし、Batch Sizeを動画数として定義する。例えば2なら1 Batchにつき2動画。その他は§7.18の推奨を採用。例示された2を初回の確定Batch Size値とは扱わない。各動画の非空windowを動画単位で管理して動画ごと独立contextを計算する。動画単位Batchにしても、実装でwindowをflattenして全動画共通Attentionを行うことは禁止。C0にも同じ動画単位Batch契約を適用する。

**【採用境界】**：Stage実在点maskでpooling、空windowはtoken化前除外、非空入力から内部0点は異常検出、無効Key/Valueを除外・無効Query出力をfusion/lossへ渡さない、残差/LN/FFN後もpadding無効。M=1通常演算を維持。M=0は全mask softmaxを避けskipして記録し予測点0、Batch全体が無効なら学習経路もskip。NaN/Infやshape／対応違反は明示エラーで黙って置換しない。Overlap暗黙dedupなし、短tail有効、GT mask非使用。

**【採用範囲・留保】**：M=0のloss分母・optimizer更新回数、端数Batch、gradient accumulation、動画ごとのwindow／point数差とloss重みはStep 5。Mask実装・空入力表現・ConfigはStep 6。後続自己除外のM=1 fallbackは§7.18でも未決と提示していたため今回自動採用しない。初回の境界推奨採用はブロック順序／FFN詳細の採用とは別であり、研究実装・テスト・GPU・学習開始の承認とは扱わない。

### 7.20 Step 4の現行未決事項と完了条件（v1.17）

R4-1基本演算とR4-3初回境界契約は確定。R4-2はブロック要素の採用から具体的な処理式への仕様化が残り、R4-4最終整合はその後に行う。

| 残る主要判断 | 必要な具体化 | 推奨候補・未採用 |
| --- | --- | --- |
| ブロック順序・残差接続・LN | Pre-norm／post-norm、MHA／FFNのそれぞれに残差を接続するか、LNの個数と位置。Configオフ時の論理接続も明示 | 既提示のpost-norm：`U=LN1(T+MHA(T))`、`C=LN2(U+FFN(U))`。残差2箇所・LN2個、各オプションをオフにしたら当該加算／LN／FFNのみを外す。FFNオフ時に残る第2残差の扱いはidentity二重加算を避け、FFN側サブレイヤ自体をskipする契約案 |
| FFN仕様 | 層数、中間幅、activation、bias、FFN固有dropout | 2層32→128→32、GELU、biasあり、FFN dropout=0。幅128は4倍幅の設計候補で本タスク最適値の証拠ではない。将来ConfigでFFN中間幅を変える詳細はStep 6 |

LN／残差を共通フラグで両サブレイヤに適用するか別フラグにするか、FFNをオフにした際にLN2もskipする等の依存は明示する。ユーザー要望の個別オン／オフは、全ての組合せを初回に実験する指示ではない。切替とブロック順序は論理仕様をStep 4で決め、Configキーや実コードはStep 6へ残す。

**【完了前の整合確認：新規実験ではない】**：確定処理式を全C2四条件へ反映、C1は平均contextのまま／共通tokenizer・point fusion維持、C1/C2差にtokenブロック容量も含むことを比較契約へ引継ぎ、総parameter・MAC・activation仮定の再計算、zero-init初回と更新後の勾配経路の再確認、9 architecture一覧とConfig初回値の照合。仕様が閉じた後にStep 4完了とする。

**【Step 4完了を妨げない後続未決】**：Step 5は具体的Batch Size、seed・実施順・学習量、loss重み／正規化・empty batchとoptimizer、評価採否・M層別。Step 6はLN epsilon・初期化数値、adapter/mask/Config実装、parity／勾配／VRAM計画。後続自己除外fallbackは初回とは独立に事前決定する。これらを今の構造判断と混同しない。Step 4継続、Step 5／6未着手、実装・テスト・private読取りなし。

### 7.21 【v1.18確定】ブロック処理順・接続とFFN仕様（2026-10-12）

**【ユーザー決定】**：§7.20の未決2事項について、ともに推奨を採用。初回はpost-normで`U=LN1(T+MHA(T,T,T))`、`C=LN2(U+FFN(U))`。MHA／FFNのそれぞれに残差、追加affine LN32を2個。FFNはbiasあり2層32→128→32、GELU、dropout=0。C2-F全幅32・4 heads幅8、MHA1回・biasあり・Attention dropout=0、共通tokenizer LNとpoint残差fusionを維持。

**【コスト更新】**：§7.17の条件付き新概算は採用済み初回構造に対応する事前理論仮定となる。MHA4,224＋LN128＋FFN8,352=12,704 parameter。C1共通部へ加算し初回C2総追加17,984／79,904／46,880／46,880。FFN主要積和8,192M、LN／残差O(Md)。実測・実機検証ではない。各Config変更時は別概算。C1/C2差は参照重みだけでなく残差・LN・FFNと追加容量を含む。

**【残る仕様】**：Config切替単位、FFNオフ時の第2残差・LN2等の接続論理は今回の2事項採用から自動確定しない。§7.22で選択肢・推奨を明示。LN epsilon・初期化数値・Configキー・module生成／checkpoint等の実装詳細はStep 6。実装コード・テスト・GPU・学習・private読取りなし。

### 7.22 Configオン／オフ時の接続契約（v1.18、提案・未採用）

**【判断1：切替単位】**：初期候補はtoken残差フラグrをMHA側／FFN側に共通適用、追加LNフラグnをLN1／LN2に共通適用、FFNフラグfをFFNサブレイヤの有無へ適用する3フラグ。各サブレイヤ独立フラグ案は詳細ablationに有用だが条件を増やすため初回必須としない。共通tokenizer LN・point残差fusion・MHA自体はこの3フラグで変更しない。

**【判断2：残差オフの意味】**：r=0では入力加算だけを外す。`U=N_n(MHA(T,T,T)+rT)`、FFNが有効なら`C=N_n(FFN(U)+rU)`。N_nはn=1なら当該LN、n=0ならidentity。残差オフをAttention／FFNバイパスと解釈しない。

**【判断3：FFNオフ時のLN2・第2残差】**：f=0の候補は(a)FFN側サブレイヤ全体をskipしてC=U、(b)FFNだけ外しLN2は残してC=LN2(U)。第一案は(a)。r/nがオンでもFFNサブレイヤが存在しないので対応する残差／LN2は非適用と記録し、Config値を勝手に書き換えない。ゼロFFNをidentityとして残差へ加え2Uにする処理は採用しない。(b)はLN2だけの比較という別構造になる。これはグローバルLNフラグの自動オフとは異なりLN1は維持。

**【推奨接続式】**：`U=N_n(MHA(T,T,T)+rT)`、`f=1: C=N_n(FFN(U)+rU)`、`f=0: C=U`。r/n/fを独立設定し、存在するサブレイヤにだけ残差・LNを適用。全オンは採用済み処理式、全オフでもC=MHA(T,T,T)でありC0でもC1でもない。初回は全オン、オフ組合せは独立後続比較で初回9 architectureへ自動追加しない。

**【判断4：切替運用】**：Run開始時に構造を固定する案を推奨。学習途中の切替はoptimizer state・容量・実験解釈を変えるため別契約が必要。Resumeは同じConfigを原則とし、異なるConfigへの転移では不一致・新規初期化を明示。無効moduleを生成しないか保存のみして未使用にするかはStep 6で決めるが、有効parameterと保存parameterを区別し、silent loadを避ける。

**【判断5：記録と境界の維持】**：要求Configと有効構造の両方を記録する案を推奨。FFNオフならLN2／第2残差は非適用と明記。幅32／head4／FFN幅128、block順序、初期化条件も記録。どの組合せでも動画分離・point/token mask・M=0／1・zero-init契約を変えない。Configのbool・形状不整合は検出し、誤設定を黙って修正しない。Configキー・検証実装はStep 6。

Step 4の残る構造判断はこれらConfigの論理契約。採用後に9条件・勾配・コスト・境界の最終文書整合を確認して完了判断する。Step 5／6未着手、研究実装・テストなし。

### 7.23 【v1.19確定】Config切替・運用契約の採用（2026-10-12）

**【ユーザー決定】**：「あなたの推奨を全体的に採用します。文書を更新し、最終整合確認に進んでください」と指示。§7.22の推奨を採用。r＝両token残差、n＝両追加LN、f＝FFNサブレイヤの3フラグ。初回全オン。残差オフは入力加算だけを外し、LNオフは当該LNをidentityにする。FFNオフは第2サブレイヤ全体をskipし、LN2と第2残差は非適用、要求r/nは書き換えない。MHA、共通tokenizer LN、point残差fusionは維持。

`U=N1_n(MHA(T,T,T)+rT)`、`f=1: C=N2_n(FFN(U)+rU)`、`f=0: C=U`。

Run開始時に構造固定、途中切替は別契約。Resume同一Configが原則、異構造への転移では不一致・新規初期化を明示。要求Configと有効構造、幅／head／FFN幅／順序／初期化を記録。誤設定を黙って修正せず、動画分離・mask・M=0／1・zero-initを維持。無効moduleの生成／保存、optimizer/checkpoint実装はStep 6に残す。全組合せablationや学習開始は自動追加しない。Policyは現行確定仕様の全文として更新、履歴は本管理書に記録。

### 7.24 最終整合確認・Step 4完了判定（v1.19、2026-10-12）

**【確認方法・範囲】**：現行Policy全文、§7.5〜7.23の採用記録と後続未決を読み合わせ、shape／接続式・parameterと主要積和式を手計算で照合。新規研究コード・テスト・forward・GPU・学習・privateデータ・新集計は使用しない。以下の「整合」は文書上の論理確認であり実機parityではない。

| Architecture | Source→target | Ds／Dtの目安 | 融合後 | Context | 追加parameter：理論 |
| --- | --- | --- | --- | --- | ---: |
| C0 | Token/fusionなし | 既存backbone | 既存Head | なし、window独立 | 0 |
| C1-1 | 最終→最終 | 32／32 | Head | 自己包含mean | 5,280 |
| C1-2 | SA4→SA4 | 512／512 | FP1〜4→Head | 同上 | 67,200 |
| C1-3 | FP1→FP1 | 256／256 | FP2〜4→Head | 同上 | 34,176 |
| C1-4 | SA3→FP1 | 256／256 | FP2〜4→Head | 同上 | 34,176 |
| C2-1 | 最終→最終 | 32／32 | Head | 自己包含C2-F block | 17,984 |
| C2-2 | SA4→SA4 | 512／512 | FP1〜4→Head | 同上 | 79,904 |
| C2-3 | FP1→FP1 | 256／256 | FP2〜4→Head | 同上 | 46,880 |
| C2-4 | SA3→FP1 | 256／256 | FP2〜4→Head | 同上 | 46,880 |

**【構造照合】**：全C1/C2は1 token／mean+max→Linear→affine LN／d=32と32hidden残差point fusionを共通化。C2はQ/K/V/O全幅32、4 heads幅8、score尺度√8、MHA1回biasあり、post-norm、残差2箇所・LN2個、FFN32→128→32／GELU／biasあり、追加dropoutなし・明示PEなし。SA3取得→FP1融合はEncoder早期融合に変更しない。各条件で1箇所融合し、多段同時融合へ拡張しない。C0は新規token/fusionなし、同じ動画単位Batchと確率mean集約を使用。

**【Config全組合せの論理照合】**：rオフは加算のみ除去、nオフはLNのみ除去。fオフなら常にC=Uで二重加算もLN2単独実行もない。全オンは確定post-norm式、全オフはC=MHA(T,T,T)。3フラグで共通tokenizer LN／point fusionや自己window参照範囲は変わらない。残差rはparameter数を変えない。n/fとtoken block有効parameterは、(n,f)=(0,0):4,224、(1,0):4,288、(0,1):12,576、(1,1):12,704。各C1共通部へ加算する。保存module容量は実装次第なので有効parameter概算と区別する。

**【境界照合】**：動画数がBatch Sizeでありwindow数ではない。Batch Size=2は例、具体値は未決。動画内非空window集合だけでcontext、padding Key/Valueを除外し無効Query出力をfusion/lossへ渡さずブロック後も無効化。Stage実点maskはGT非依存、emptyはtoken化前除外、内部0点・NaN/Inf・対応違反は異常。M=0ではsoftmaxを実行しない、M=1は全block/fusion通常実行。Overlap暗黙dedupなし・短tail有効・既存point_indicesとsoftmax確率mean維持。後続自己除外は初回へ混ぜずfallback未決のまま保持。

**【勾配照合】**：Full-gradient graphを維持。Fusion W2/b2ゼロ初期化により初期finite入力でF_tilde=F。初回loss勾配はW2/b2へ流れ得る一方、fusion第1層・tokenizer・MHA/LN/FFNへのcontext経路はW2=0によりゼロ、backbone identity経路は残る。更新後context経路は学習可能だが全parameter非ゼロ保証はない。M=1ではsoftmaxが1でQ/Kの参照選択loss勾配はなく、V/O・残差・LN・FFN自己処理のみ。SA3→FP1はsource側SA3経路とtarget側SA4→FP1経路の両方を保持し、detach/cacheへ自動切替しない。初期identityは独立学習後C0との一致ではない。

**【コスト照合】**：P_tok=2Ds×32+96。P_fus=(Dt+32)×32+32+32Dt+Dt。MHA=4×32²+4×32=4,224、FFN=32×128+128+128×32+32=8,352、LN2個=128、計12,704。上表は既存backbone/headを除く各モデル別の追加分で、全モデル容量を合算しない。主要積和はpool射影2MDs×32、fusion Nt[(Dt+32)×32+32Dt]、MHA4M×32²+2M²×32、FFN8,192M。Pooling加算/max比較・LN/GELU/softmax・backward・kernel効率を含む全runtimeではない。明示Attention行列4M²、hidden activation等とfull-gradient backbone/skip保存を考慮するが、VRAM実測・最大Mは未確認。

**【比較解釈照合】**：C1-k/C2-kは位置・tokenizer・point fusion・自己包含が一致するが、差はMHA＋token残差／LN／FFNと容量を含み、参照先選択だけの効果とは断定しない。C0との差には追加point MLP局所容量も含む。位置1／2／3比較はsource/target/後段/幅が同時に変わる。3対4はtargetが同じでもsource生成時点と勾配経路が異なる。M=1改善はwindow間共有の証拠ではない。Context不足・希少特徴保持・過学習／shortcut抑制は実証されていない。

**【確認結果・完了判定】**：初回architectureとConfig論理契約について矛盾・未閉鎖の主要構造判断は見つからなかった。Policyの旧Config未決表記と旧「ブロック未決」を現行確定仕様へ更新し、管理書の過去提案は履歴として保持。Step 4は実装前の設計仕様・理論概算の文書確認スコープで完了（M-040）。実機動作・性能・VRAMやテスト合格を意味しない。

| 後続 | 明示して引き継ぐ未決事項 |
| --- | --- |
| Step 5 | 具体的動画Batch Size、loss正規化／動画・点重み、empty batchとoptimizer更新、端数Batch、gradient accumulation、学習量・seed・初期化元・実施順／予算、評価・採否・M層別、比較容量差の解釈 |
| Step 6 | Adapterの取得／後段再開と実在mask、Configキー・無効module生成／保存、LN epsilon／初期化数値・共通初期値、optimizer/checkpoint、fusion等価分割、parity／更新前後勾配／動画分離／padding検証計画、dtype／VRAM／recompute資源計画 |
| 後続独立比較 | 自己除外の対象位置・M=1 fallback・run数、必要時Config ablationやpooling／token数／fusion／別backbone変更。初回へ自動追加しない |

Step 5／6は未着手。総括管理チャット向け最終reportは全Stepの整理後に作成する。

## 8. Step 5：C0/C1/C2の比較契約・評価／採否基準【結果記録欄】

### 8.1 記録メタ情報

| 項目 | 記入欄 |
| --- | --- |
| 状態 | **完了：学習・初期化・③評価選択／数値・④採否手順を確定し、§8.22で最終文書整合確認** |
| 着手日／完了日 | `2026-10-12（JST）` / `2026-10-12（JST）` |
| 記録者・記録日時 | S5-19-0調査チャット／2026-10-12（JST） |
| 使用した既存契約・参照節 | Policy現行仕様、§4.11.1〜3／§4.12〜13の既存静的監査、§7.24 |
| 設計上の未確定事項 | 初回比較の評価／数値／採否論理は確定。実装Config・乱数派生／state管理・interface／parity／資源検証はStep6。B・自己除外等の後続独立実験条件は別判断で、初回へ追加しない |

### 8.2 比較契約の設計対象

- **C0**：動画単位sampler＋contextなし。S5-18のCE runをC0に流用せず、**sampler/update/正規化変更の効果**をcontextから分離する。
- **C1**：C0と同一条件の動画単位sampler＋mean/global pooled context。
- **C2**：C0と同一条件の動画単位sampler＋attention context。
- loss（開始時CE）、initial checkpoint、optimizer、seed、update数、point/video exposure、valid point normalization、augmentation、epoch、checkpoint selection、inference aggregationの**固定部分と差異**を明記する。
- video等重みとvalid point重みの違い、gradient accumulation・full-gradientの扱いを明示する。
- 旧「約2 videos/update」「20 epoch」「3 arm」は未確定の候補。計算と公平性から再提案する。

| 比較項目 | C0 | C1 | C2 | 固定する理由／許容する差 |
| --- | --- | --- | --- | --- |
| sampling / update / loss正規化 | 動画B1/K2・全window損失和A | 同左 | 同左 | Policy §3.1〜3.5、10更新境界・同seed動画順序共通 |
| checkpoint / optimizer / seed | 同一GN初期artifact・AdamW・42/100/200 | 同左＋共通token/fusion初期値 | 同左＋MHA標準初期化 | Policy §3.5〜3.6、既存値保持・新規state |
| epoch / update / exposure | 20動画epoch・3seed | 同左 | 同左 | 9条件27run、144動画前提で最大38,880予定更新、空groupskip別記録 |
| augmentation / aggregation / selection | Augなし・元point確率mean・選択未決 | 同左 | 同左 | 入力と集約維持、固定5/10/20＋補助best別表は確定、詳細は§8.16案 |

### 8.3 評価と採否の事前定義

- 主指標：**validation AUPRC、fixed-FPR recall、video-wise paired difference**。
- 補助：TP0、precision / recall / F1 / IoU、structured FP、overlap disagreement、train–validation gap、S5-17 geometry evaluator関連指標。
- disagreement単体の減少で採用しない。改善の動画間一貫性・偏り、過学習・shortcutの悪化を検証する設計とする。
- 「過学習が早まらない」「C1とC2が同程度」を**実験前に定量化**する。S5-18の採否閾値を無条件に転用しない。
- 採用条件未達なら**contextなしでS5-20へ進み、interfaceのみ保持**する案を残す。C1とC2が実質同程度なら簡素なC1を優先する案を検討する。

**現行の事前固定採否表・閾値・欠測／fixed epoch／best規則**：Policy §6.2〜6.6、§8.20〜8.22に確定仕様を記録。§8.3の初期候補・後続§8.4〜19の旧案は履歴として保持する。

**設計の現行結論**：ユーザー採用によりStep5完了。Step6の実装／検証／資源計画へ引き継ぐ。初回27runの実行・学習は今回許可／実施していない。

### 8.4 Step 5着手：公平な学習契約とloss正規化（2026-10-12、v1.20、未採用）

**【依頼・範囲】**：ユーザーのStep 5着手指示に基づく。今回は初回9条件の学習契約を中心に整理する。新規の実装監査・研究データ集計・実行は行わず、§4の文書／静的コード監査を参照し、以下を理論導出と設計提案として記録する。新たな採用判断がないためPolicyは更新しない。

#### 8.4.1 確定事項と提案の境界

確定済みはweighted CEの維持、train_core／validation、動画数をBatch Sizeとする管理、動画内全非空windowを管理する初回context、自己包含、同一動画以外混入禁止、full-gradient優先、point_indicesに基づくsoftmax確率mean。Batch Size=2、accumulation、epoch、optimizer詳細、lossの動画／point重みはまだ未採用。S5-18既存runをC0へ流用しない。

§4.11.2で確認したS5-18は、weighted CEのloss_sumをwindowごとにbackwardし、更新groupの全parameter勾配をクラス重み総和で割ってからclip／stepする。Video等重みでもwindow等重みでもなく、有効点のクラス重みで正規化する方式。これは既存監査記録の再確認で、新規コード実行ではない。

#### 8.4.2 Weighted CEの3種類の集約

動画v、window wの教師有効点集合V_vw、固定class weightα_yと点CEℓ_vwiを用い、`S_vw=Σ_(i∈V_vw) α_y ℓ_vwi`、`Z_vw=Σ_(i∈V_vw) α_y`。`S_v=Σ_w S_vw`、`Z_v=Σ_w Z_vw`とする。教師有効集合はlossだけに使い、token存在maskには使わない。

| 正規化案 | 1 optimizer update group Gの目的関数 | 長所 | 限界／追加要因 |
| --- | --- | --- | --- |
| A：クラス重み付き点寄与 | `L_A=Σ_(v∈G) S_v / Σ_(v∈G) Z_v` | S5-18の正規化原理を維持、batch/window切り分けによる暗黙重み変更を避ける | 有効点数・class構成・overlap出現数の大きい動画の影響が増える。各動画等重みではない |
| B：動画等重み | `L_B=(1/|G+|)Σ_(v∈G+) S_v/Z_v`、G+はZv>0の動画 | 動画ごとに1票として学習 | Aから目的関数が変わる。少数教師点の動画も同重み。Batchを動画単位にするだけではBにならない |
| C：window等重み | Zv_w>0のwindowごとにSv_w/Zv_wを均等平均 | window単位の影響を均す | window数の多い動画が強くなり、tailや少数教師点windowの重みも変わる。第一案にしない |

**【初回推奨・未採用】**：Aを全C0/C1/C2に共通採用する。動画単位sampler/updateという必要変更に、動画等重みへの目的関数変更を同時に加えない。動画等重みは必要性が生じた独立後続比較として保持。Aの全動画等重みでない性質と、overlapの同一元点重複寄与は明記する。Loss段階の重複補正も初回には導入しない案を推奨。Contextの均等window meanとlossの点重みは異なる演算で、一致させる必要はない。

各Batch／動画／windowのmean lossを単純平均するとAと一致しない。複数Batchをaccumulateする場合もgroup全体のΣS／ΣZで正規化し、grad clipは正規化後・optimizer.step直前とする案。C2等は全動画内contextの勾配を保ち、windowごとの独立backwardでgraphを破壊しない実装計画をStep 6へ渡す。

#### 8.4.3 空・教師有効点なしの扱い

- M=0は採用境界どおりcontextをskip。M>0でもZv=0になり得るため、点不存在と教師無効を区別する。
- Zv_w=0でも実点のあるwindowはcontext参照集合から外さない。有効教師点を持つ同動画の別windowからcontext経路のloss勾配が流れ得る。GTでtokenを選別しない。
- Update groupのΣZ=0ならloss除算・backward・optimizer.step・update単位schedulerを行わず記録する案を推奨。Lossを0としてoptimizerだけ進めるとweight decay等で更新され得るため同義ではない。Mixed groupでΣZ>0ならAの総和により更新する。
- Epochを動画走査と定義してM=0／Zv=0を含む訪問履歴と有効更新数を別記録する案。Empty groupの再充填・代替samplingを自動追加しない。Epoch単位schedulerを採るなら挙動を別途固定する。

これら更新詳細は未採用であり、Step 4で採用した空入力skipの論理境界を具体的なloss/update契約へ展開する候補である。

#### 8.4.4 Batch・更新・exposureの公平性

動画Batch Size B_vとaccumulation Kを別設定とし、通常は1更新あたりB_v K動画を扱うが、端数・無教師動画・empty groupで実効量は変わる。例えばB_v=2、K=4なら通常8動画/updateだが、数値は説明例で採用ではない。S5-18の8 windows/updateを8 videos/updateへ読み替えない。

全9条件で同一seedに対応する動画順序・update group・非空window集合・point入力を揃える案を推奨。Epochは各train_core動画1訪問、全非空window使用、drop_lastなしで端数groupを実際のΣZで更新する第一案。ただし具体的B_v／K・epoch／step数は未決。再サンプリングやwindow間contextの分割をOOM対策として無断導入しない。物理Batch変更が必要ならStep 6で勾配等価性と乱数・global update groupを検討し、C0/C1/C2比較契約を維持する。

公平性は等しいデータexposure・有効optimizer update・選択規則を中心に定義し、等しいwall-clockやFLOPsで訓練を打ち切る案を初回第一候補としない。構造の計算差は記録するが、遅い構造だけ学習機会が少なくならない契約を検討する。ArchitectureごとにBatch／epochをvalidation成績で調整しない。

#### 8.4.5 その他の共通契約候補

| 項目 | 初回推奨・未採用 | 後続判断 |
| --- | --- | --- |
| Backbone／head初期化 | 全9条件で同一の事前指定初期状態。S5-18と同じGN転移初期checkpointを第一候補として検討 | S5-18学習済みbest/lastからのwarm-startとは別。初期化元・継承key・由来を文書で固定、private checkpoint読取りなし |
| 共通module初期値 | 同じ位置のC1/C2でtokenizer・point fusionの初期値を一致させる | 同じseedだけで一致とは言えない。既存backbone乱数と新規module初期化を分離する実現方法はStep 6 |
| Optimizer／LR／wd／clip | 全条件同じoptimizer・hyperparameter・schedule。既存S5-18のAdamW lr1e-3／wd1e-4／clip10を参考候補 | 数値は過去記録で新採用ではない。新規parameterの特別LRを自動導入しない。Schedule時間軸と総予算は未決 |
| Augmentation | 初回noneを第一候補。既存S5-18の条件を維持する方向 | 将来変更なら動画内座標・window対応を維持し全arm共通。未採用 |
| Seed／実施順／学習量 | 同じseed群と共通epoch/update予算。条件ごとの独自early stoppingを初回第一案にしない | Seed数・予算・優先順は未決。42や20 epochsを自動確定しない |
| 推論・validation | 既存の元point別softmax確率mean aggregationを維持、threshold/selectionを全条件共通に固定 | Epochごとのvalidation頻度・bestと固定終点の役割・欠測処理を§8.5以降で決定 |

### 8.5 Step 5の進め方・評価採否の未決事項（v1.20）

**【順序提案】**：①loss正規化A/Bとupdate/empty/端数契約、②初期化・optimizer・Batch/accumulation・学習量/seed、③指標の算出単位・checkpoint選択、④採否基準・欠測・比較多重性とvalidation選択による楽観性を整理する。各段階で採用を確認しPolicyへ反映する。全未決を今回自動決定しない。

§8.3のvalidation AUPRC、fixed-FPR recall、video-wise paired differenceは候補であり未採用。PR-AUCの積分法／Average Precision、point pooled／video macro、positive GTなし動画での未定義指標、FPR目標・thresholdの決定場所、best checkpointの選択規則、fixed epochの役割、seed/videoの集約単位を明記する必要がある。評価は元pointに確率mean集約した後を基本候補とし、window指標・overlap不一致は別の補助評価として整理する。

FP/FNと不一致、TP0、過学習・shortcut・誤予測一貫化を含む採否契約、必要改善幅／許容悪化幅、C1とC2が実質同程度の場合の簡素性、9条件とseedのvalidation選択、少数動画による不確実性をStep 5後半で決める。Thresholdや採否の数値を既存S5-18から自動転用しない。Internal_testは封印。今回新規評価・集計・統計検定を行わない。

**【今回最初の判断対象】**：全9条件でクラス重み付き点寄与の正規化Aを維持するか、動画等重みBへ変更するか。第一推奨はA。学習の動画等重みと評価の動画単位paired/macro比較は独立に設計可能であり、Aを選んでも動画別の改善評価を放棄することにはならない。Step 5継続、Step 6未着手。

### 8.6 【v1.21確定】全windowの動画損失和と共有graphのbackpropagation（2026-10-12）

**【ユーザー判断】**：C1/C2の最終出力が他window特徴を利用することを踏まえ、同動画の全windowに対するloss総和から損失を算出し、これを正規化する方針が示された。動画内の全非空windowのweighted CE寄与をまず合算してS_vを作ることと、全共有graphをbackpropagation対象にすることを採用。公平な比較のためC0にも同じ集約単位を適用する。§8.4のA/B分母・Batch集約まで選択されたとは扱わない。

**【式・勾配経路】**：window uの取得特徴をH_vu、tokenをt_vu、window wの融合後最終logitsをz_vwとする。`S_v=Σ_w S_vw`、`S_vw=Σ_(i∈V_vw) α_y CE(z_vwi,y_vwi)`。C1/C2ではz_vwが同動画の複数H_vuへ依存するため、`∂S_v/∂H_vu=Σ_w ∂S_vw/∂H_vu`。自windowの局所／token経路に加え、他windowの予測損失からtoken→context経路を通る勾配寄与を合算する。Scalar normalizationを適用した場合はその尺度で勾配を調整する。通常のラベル由来分母は学習parameterに依存しない。

**【実装との区別】**：動画内全windowのgraphを保持して動画損失を形成し、その損失の勾配を反映する論理契約。実装では正規化した複数動画損失をBatchで1つにまとめてbackwardしてもよい。共有graphを保った分割backwardで同じ損失和の勾配を得ることも数学的には可能だが、graph lifetime・recompute・数値順序の契約と等価性検証をStep 6で定める。Windowごとの独立graph／detach／早期optimizer.stepは今回の全勾配契約と異なる。全windowを合算する判断とAPIのbackward呼出し回数を同一視しない。

**【境界との整合】**：教師有効点なしの非空windowもtoken集合に残し、同動画の別windowのlossから勾配を受け得る。全動画がZv=0なら正規化の分母0を処理する更新契約が必要で、§8.4案は未採用。Fusion W2=0の初回はcontext側loss勾配ゼロであり、共有graphを作ることだけで初回非ゼロ勾配を保証しない。M=1通常処理・M=0skip・他動画context混入禁止は保持。Lossは既存のwindow出力CE寄与を合算し、softmax mean後の元point予測にCEを掛け直す別目的関数へは変更しない。Overlapの点出現寄与は各windowに含まれ、補正の採用は別判断。

**【次の判断】**：動画損失和S_vをまず作ることはA/Bいずれでも共通。その後に(A)`Σ_v S_v/Σ_v Z_v`か、(B)各`S_v/Z_v`を動画間等重み平均するかを選ぶ。前者は既存正規化原理を維持、後者は動画等重みへ変更。第一推奨Aを維持するが未採用。Batch Sizeやaccumulation／更新詳細・学習量は未決。Policyは現行確定事項を全文更新、§10／13へ理由と履歴記録。実装・テスト・GPU・学習・private読取り・新集計なし。

### 8.7 Batchでの損失正規化／平均化の資料調査（2026-10-12、v1.22、提案未採用）

#### 8.7.1 一次資料と適用限界

| 出典 | 確認内容 | 本研究への接続・限界 |
| --- | --- | --- |
| [PyTorch CrossEntropyLoss公式：2.14](https://docs.pytorch.org/docs/2.14/generated/torch.nn.CrossEntropyLoss.html)、class-index targetの式 | Class-weight付きのunreduced損失、meanは非ignore targetに対応するweight総和で除算、sumは損失和。確率targetの式は分母が異なる | 本件のhard class-index／weighted CEと一致する正規化原理。Soft label／label smoothing等へ変更する場合は式を再確認。閲覧版は実機インストール版の確認ではない |
| [Hugging Face開発者解説：Fixing Gradient Accumulation](https://huggingface.co/blog/gradient_accumulation)、2024-10-16、Where does it stem from? | 可変長token taskではaccumulation対象全体のloss sum／非padding token数が、各Batch平均の平均と異なる | 全体分子・分母を集める原理を参考。本件では無重みtoken数ではなくclass-weight総和を用いる。記事の当時のTrainerバグを現プロジェクトのバグと主張しない |
| [McMahan et al., AISTATS 2017](https://proceedings.mlr.press/v54/mcmahan17a/mcmahan17a.pdf)、式(1)直後（PDF p.3） | 全標本平均の目的関数を、各groupの平均lossにgroup標本数nk/nを掛ける形へ書き直す | Group平均の均等平均と、全標本平均が異なることの一次論文例。Federated learningの性能結果を超音波segmentationへ転用せず、FedAvg実装も導入しない |
| [PyTorch AMP examples公式：2.14](https://docs.pytorch.org/docs/2.14/notes/amp_examples.html)、Gradient accumulation／Gradient clipping | Effective batchの更新境界、unscale／clipとstepのタイミング | AMP使用時の実装契約をStep 6へ引継ぐ資料。等分割のloss/K例を、本件の異なるZのBatchへ無条件適用しない。AMP使用そのものは未決 |

2026-10-12に公開資料を閲覧。PyTorch stable URLはversioned 2.14へredirectしたため固定版を確認。検索snippetでは確率targetの分母とclass-index式が混在し得るため本文のclass-index式を基準にした。以下の候補比較・数値例・勾配式は本研究向け理論導出で、いずれの論文にも本タスクのA案優位性の実証はない。

#### 8.7.2 前提と5つの候補

採用済みの`S_v=Σ_wΣ_(i∈V_vw) α_y ℓ_vwi`を使用する。`Z_v=Σ_wΣ_(i∈V_vw) α_y`、`N_v=Σ_w |V_vw|`、B+はZv>0の動画集合。Nv/Zvともoverlapによる各window内出現を含み、ユニーク元point数ではない。以下は固定class weight・hard labels・ΣZ>0を前提とする。

| 方法 | Batch loss | 意味・注意点 | 初回扱い |
| --- | --- | --- | --- |
| A：クラス重み総和で正規化 | `Σ_v S_v / Σ_v Z_v` | 同一Batch全教師点をまとめたweighted CE mean。`Σ_v [Zv/ΣZ](Sv/Zv)`と同値 | 第一推奨 |
| B：動画内正規化後に動画等重み平均 | `(1/|B+|)Σ_(v∈B+) S_v/Z_v` | 各動画の正規化lossを1票ずつ扱う。GT点量／class構成による動画間重みを抑えるが目的関数を変更 | 有力な独立比較候補 |
| C：正規化せず総和 | `Σ_v S_v` | 全寄与を合算するが、有効点量／class構成に応じlossと勾配尺度が増減 | 初回非推奨 |
| D：動画損失和を動画数だけで平均 | `(1/|B+|)Σ_(v∈B+) S_v` | 動画数の尺度のみ除去。動画内点量の影響は残る。「動画等重みの正規化平均B」と異なる | 初回非推奨 |
| E：weighted損失和を有効点数で除算 | `Σ_v S_v / Σ_v N_v` | Weighted arithmetic mean per point。Aとは分母が異なり、E=A×(ΣZ/ΣN) | PyTorch weighted CE meanとは別仕様。初回追加しない |

C/D/Eは数学的に不正なlossではない。ただし本件ではvariable M／point量／teacher coverage／class構成の尺度差が残り、既存Aから変更する根拠を必要とする。Cの勾配は同一Batchに対してAのΣZ倍、DはΣZ/|B+|倍、EはΣZ/ΣN倍になる。AdamW・clip・epsilon等を含む訓練では学習率を単純に調整すれば常に同等とは言えない。Aもvariance・norm・過学習を保証しない。

#### 8.7.3 A/Bの違いと数値例

本研究向け仮想例：動画1はZ1=100かつS1/Z1=0.2（S1=20）、動画2はZ2=900かつS2/Z2=1.0（S2=900）。A=(20+900)/(100+900)=0.92、B=(0.2+1.0)/2=0.6、C=920、D=460。実データ集計ではなく説明例。AではBatch内の動画正規化lossへの重みは0.1／0.9、Bでは0.5／0.5。どちらも動画内の全window損失和を利用し、context勾配を保持する。

**【注意】**：Aの動画重みZv/ΣZは当該optimizer update group内での係数であり、動画uniform sampling下で固定のdataset全体の点重みを厳密・不偏に再現する主張ではない。1更新に教師有効動画が1本しかなければA=B。そのためA/Bの差と実効動画数／sampling／accumulationは一緒に契約化する。動画が複数ある小Batchでratio normalizationを使うとgroup構成に依存する。Dataset全体の固定分母での正確なrisk estimatorを目指すならsampling probabilityと分母を別設計する必要があり、今回の初回推奨には自動追加しない。

Shared contextのbackpropagationは全window損失寄与の合算を要求する論理契約だが、その後のA/Bを一意に決めるものではない。AはBatch内の重み付き点寄与、Bは均等にサンプルされた動画の正規化riskを中心とする設計。いずれでも`∂L/∂θ`は各動画の共有graphを通る。動画内contextと動画間loss重みを混同しない。

#### 8.7.4 推奨・accumulation契約

**【推奨・未採用】**：初回9条件はA。動画内全windowのSvとZvを先に形成し、Batchで各Sv/Zvを単純平均するのではなく、全Svと全Zvを合算して1回正規化する。既存weighted CE原理を維持してsampler／contextの変更へ新たな動画等重み要因を重ねない。採用理由は比較設計の連続性であって、Aが本研究の汎化で優れているという論文証拠ではない。Bを将来の独立した正規化要因比較として保持する。

複数Batchをaccumulateするならoptimizer update group G全体で`L_G=Σ_(b∈G)Σ_(v∈b)Sv / Σ_(b∈G)Σ_(v∈b)Zv`。各Batchのmeanを平均する方法は同じ分母でない限り一致しない。ここまで正規化したlossへさらに動画数／Batch数／accumulation回数Kを無条件に割り掛けしない。各microbatch numeratorをgroup総分母で割って勾配加算する、またはnumerator勾配を加算後に総分母で正規化する等の実装はStep 6で等価性を計画する。AMP使用時は正規化・unscale・clipの順序を明示し、clipは全groupの正規化済み・unscale済み勾配に対して1回とする案。

ΣZ=0ではdivision/backward/optimizer.stepをskipして記録する案を維持し、scheduler／update count等は今後固定する。GT無効windowをtoken集合から除外しない。実装の共通初期値・randomness／batch-dependent操作・floating pointにより実機等価性が変わり得るため、公式解説の数学的accumulation原理だけで実機parity合格を宣言しない。

Training logでもAのepoch表示は全Sv／全Zvを集めた記述値とし、Batch lossの算術平均と混同しない案を推奨。ただしepoch中にparameterが更新されるため固定parameterでのdataset riskとは異なる。評価時の動画macro指標・paired比較は別に設計でき、学習Aの採用が動画別評価を排除するものではない。

**【判断待ち】**：A採用かB採用か、ΣZ=0と端数の更新・scheduler規則、実効動画数／accumulation／sampling、class weight・label smoothingの継承詳細、optimizer／学習予算／評価採否。新規採用なし、Policy内容変更なし（参照版同梱）。実装・テスト・GPU・学習・private読取り・新集計なし。

### 8.8 【v1.23確定】正規化Aと後続独立比較候補B（2026-10-12）

**【ユーザー決定】**：「今回はAを採用し、推奨に従いBについてはpolicy.mdにも明記しておきましょう。文書を更新してください」と指示。初回9 architectureのBatch損失をA＝`Σ_v S_v/Σ_v Z_v`とする。動画内全windowのweighted CE寄与をSvとして先に合算し、BatchのSv/Zvを均等平均せず分子と分母を合算。Accumulationを使う場合もoptimizer update group全体のΣS／ΣZとし、さらに動画数・Batch数・Kで除算しない。具体的Batch Size／Kは未決。

**【Bの保持】**：B＝教師有効動画の各Sv/Zvの均等平均を、後続の独立した正規化比較候補としてPolicyへ明記。B実験実施・対象条件・seed・予算は今回確定しない。初回9条件への追加なし。将来は正規化以外の条件を揃え、sampling／effective video count／accumulationを記録。1教師有効動画/updateならA=B。Bでも同動画全window損失和・full-gradient graphは維持する。

**【採用理由・限界】**：§8.7のPyTorch weighted CE mean定義と、既存§4.11の正規化原理に合わせ、動画単位samplingとcontext機構の変更へ動画等重み化を重ねない。Aの優位性を論文や実測で証明したとは扱わない。Batch内の動画寄与はZv/ΣZ、点量・class構成・overlap出現の影響が残る。小Batchのgroup構成に依存しdataset全体riskの厳密不偏性を保証しない。動画別の評価・paired差は別設計として保持する。

**【照合】**：Policy §3.1の動画損失和を保持し、旧分母未決表記を§3.2確定Aへ更新。§3.3にB候補保持の確定方針を記載。Class weightはlossの分子と分母に使い、context実在maskへGTを混入させない。既存C0/C1/C2構造・動画単位Batch・M=0／1・zero-init・確率mean推論は変更なし。

**【未決を保持】**：ΣZ=0には除算しない。空／無教師groupのoptimizer／scheduler／update count、端数group、clip順序の実施契約、具体的class weight／label smoothing継承、初期化・optimizer・学習予算・評価採否はStep 5の後続判断。A採用を§8.7の全更新詳細の一括承認に拡張しない。勾配集約・AMP・Config・checkpoint実装と検証計画はStep 6。Policyは現行確定事項の全文として更新し、理由／履歴は本管理書のみへ記録。実装・テスト・forward・GPU・学習・private読取り・新集計なし。

### 8.9 更新の境界条件の詳細判断（2026-10-12、v1.24、提案未採用）

**【前提・出典】**：初回A、動画損失Sv、クラス重みZv、動画単位Batchを保持。1更新group Gの`S_G=Σ_v Sv`、`Z_G=Σ_v Zv`。2026-10-12に[PyTorch AdamW公式](https://docs.pytorch.org/docs/2.14/generated/torch.optim.AdamW.html)、[Optimizer.zero_grad公式](https://docs.pytorch.org/docs/2.14/generated/torch.optim.Optimizer.zero_grad.html)、[torch.optim scheduler公式](https://docs.pytorch.org/docs/2.14/optim.html)を確認。AdamWにはweight decay・moment更新があり、zero gradientとgrad=Noneはoptimizerで挙動が異なる。Schedulerはoptimizer更新後に呼ぶ公式原則を参照。以下のempty／tail／group規則は本研究向け提案で、公式が唯一の研究契約として要求しているものではない。AMP詳細は既確認§8.7・公式AMP資料を参照し、使用決定はまだ行わない。

| 判断事項 | 選択肢 | 第一推奨・未採用 |
| --- | --- | --- |
| U5-1 Z_G=0の更新 | Dummy loss=0でstep／groupをskip／有効動画で再充填 | 分母0の除算・backward・clip・optimizer.stepを行わずskipと記録。Update単位scheduler・成功update countは進めない。Groupを終了して残勾配等を消去、再充填／再samplingなし |
| U5-2 Mixed group | Zv=0の動画を残す／除外してgroupを再形成 | 元のgroupを保持。Z_G>0なら全Sv／全ZvでAを計算、Zv=0の動画は直接loss0。無教師windowは同動画内に教師有効windowがあればcontext経路の勾配を受け得るためtoken集合から除外しない |
| U5-3 Accumulation groupの境界 | 予定K個の訪問Batchで区切る／教師有効BatchがK個になるまで延長 | データ順序で予定K訪問Batchをgroup化、無教師Batchも境界の枠として数える。実効teacher動画数と訪問数を区別、GTでgroupを再編しない |
| U5-4 最終端数Batch | Drop／repeatして満たす／実際の動画数で処理 | Drop/repeatなしの小Batch。予定Batch Sizeの不足分を損失分母へ加えない。Paddingするなら無効tokenで教師寄与0 |
| U5-5 K未満の端数group | 捨てる／次epochへ持ち越す／epoch末に更新 | 端数をepoch末にflush、Z_G>0なら実際のΣS／ΣZで1回更新、0ならskip。予定KやB_vKで再除算しない |
| U5-6 Epoch境界 | 未反映勾配を持ち越す／境界で解決 | 全groupを更新またはskipしてからvalidation・checkpointへ進む。次epochへ勾配持ち越しなし。Update前checkpointを通常のepoch完了と扱わない |
| U5-7 Clip・更新順 | Window/Batchごとclip／group全体に1回clip | 全groupの正規化済み勾配に1回clipしてからoptimizer.step。AMPならunscale済み勾配へ適用。Clip閾値・AMP使用・実装順の細部は後続 |
| U5-8 Scheduler／counter | Batch訪問・epoch・成功updateで進める | Update単位scheduleを採るなら実際にoptimizer.stepが行われた後だけ進める。Scheduler種類・LR curveは未決。Epoch/metric scheduleを後で選ぶ場合は別の明示契約へ変更 |
| U5-9 非有限値／異常 | 無効動画として捨てる／自動再試行／異常検出 | 既存の明示エラー方針維持。Input／logits／unscaled loss等のNaN/Infは通常のZ_G=0 skipと区別して停止・記録。AMP overflow専用skip／retry規則はAMP採用時に別途決定 |
| U5-10 全epochに教師寄与なし | 空のまま反復／失敗診断 | Epoch Z総和=0なら学習成立していないため停止・診断する案。通常の1空groupとは区別、データを自動差替えしない |

**【区別】**：Z_G=0は教師寄与がないケース。Positive大腿骨点が0でも有効background点があればZ_G>0で通常のweighted CE学習対象。Loss値や一部parameterの勾配が0であることもskip条件ではない。Zero-initでcontext側loss勾配が0の初回でも有効groupのoptimizer更新を実行する。個別parameterのoptimizer state／decay・None挙動はStep 6で実装定義し、全体group skipと混同しない。

**【推奨更新順：論理】**：Group開始時に前group勾配／集計状態をリセット→予定訪問Batchの各動画の全window損失Svを共有graphから計算しΣS／ΣZを集約→Z_G判定→正値ならAの勾配を反映して正規化済み／必要ならunscale済み勾配をclip→optimizer.step→成功update count／採用するupdate scheduler→勾配と集計状態を消去。0ならstep等を行わずskip記録し状態消去。Microbatch分割backwardや先に分母を取得する方法は等価な目的関数を保つ実装判断としてStep 6に残す。初回は全9条件で同じgroup境界とteacher規則を使用。

**【記録案】**：訪問Batch数、訪問動画数、有効教師動画数、生成group数、optimizer実行回数、Z=0 skip数、端数group数、各group ΣZ／実際の動画数、LR／epoch。正規化Aのtraining lossはΣS／ΣZという記述値として集計し、Batch meanの単純平均と区別する。AMP等による実行失敗／skipが生じた場合は理由別記録を追加し、同じ訪問量と同じupdate回数が一致しているとは自動主張しない。

**【仮想例】**：B_v=2、K=3、epochに7動画を訪問するならBatch動画数2／2／2／1、group動画数6／1で、各ΣZ>0なら2更新。数値設定を採用する例ではない。3番目のBatchが教師寄与0でもgroup境界は延長せず、最初の2BatchのΣS／ΣZで第1groupを更新する。端数の1動画groupはAの正規化を保つが、6動画groupとgradient varianceや1epoch内の動画寄与が同じにはならない。端数の影響は共通契約とログで透明化し、学習曲線・有効Batch規模は次の予算判断で検討する。

**【採用待ちの範囲】**：U5-1〜10の境界推奨と記録。Scheduler種類・B_v/K・具体epoch/update budget・optimizer hyperparametersはこの境界採用と別判断。既採用M=0skipを無教師M>0groupのoptimizer規則まで自動拡張しない。研究実装・テスト・学習・GPU・private読取り・新集計なし、Policy内容変更なし。

### 8.10 更新境界10項目の採用（2026-10-12、v1.25、確定判断）

**【ユーザー決定】**：「推奨処理を全10項目で採用します。②Batch・初期化・学習条件・予算に移るので、その前にまずは文書を更新してください。」に基づき、§8.9のU5-1〜10を全項目採用。§8.9は提案時点の選択肢・根拠・例を削除せず保持し、現在の確定状態は本節とPolicy §3.4で示す。

| 採用項目 | 現在の確定処理 |
| --- | --- |
| U5-1 | 更新groupのZ_G=0なら除算・backward・clip・optimizer.stepなし。更新単位scheduler／実更新counterは進めず、skipを記録して勾配・集計状態を消去。再充填／再samplingなし |
| U5-2 | 教師寄与あり／なしのmixed groupを再編せず、正の分母なら全ΣS／全ΣZでAを計算。教師なし非空windowもcontext集合へ残す |
| U5-3 | 予定K訪問Batchで蓄積groupを区切る。教師寄与0のBatchも訪問枠に数え、GTで境界を延長しない |
| U5-4 | 最終端数Batchをdrop／repeatせず実動画数で使用。不足枠は損失分母へ加えず、paddingは教師寄与0 |
| U5-5 | K未満の端数groupをepoch末に解決。分母正なら実ΣS／ΣZで1更新、0ならskip。固定K／Batch Sizeによる追加除算なし |
| U5-6 | 全groupの更新／skip後にvalidation・通常のepoch完了checkpointへ進む。次epochへ勾配を持ち越さない |
| U5-7 | 全groupの正規化済み勾配へ1回clipしてからoptimizer更新。AMP採用時はunscale後clip |
| U5-8 | 更新単位schedulerを選ぶ場合は実optimizer更新後のみ進める。Scheduler種類・LR曲線は未決、epoch／metric単位方式は対応契約を別途明示 |
| U5-9 | Input／logits／unscaled loss等のNaN/Infを分母0skipと区別して停止・記録。AMP overflow専用規則はAMP採用時の別判断 |
| U5-10 | Epoch全体のZ総和0なら停止・診断。空groupと区別し、データの自動差替えなし |

**【理由・比較契約】**：採用済みAと動画共有graphを保ち、教師の有無による再sampling／更新group再編を避ける。Dummy loss=0のoptimizer更新はAdamWのdecay／moment等によるparameter変更と同一ではないため、無教師groupは明示的にstepを行わない。端数を捨てず実分母で扱う一方、通常groupと端数groupの勾配分散・動画寄与が等しいとは主張しない。これらは§8.9の公式資料を参考に本研究向けに決めた契約で、文献が唯一の方法として要求するものではない。

**【記録と実装境界】**：§8.9の更新順・記録項目を採用処理に対応させ、Policy §3.4へ記載した。訪問Batch／動画、有効教師動画、生成group、実更新回数、分母0skip、端数group、各ΣZ／実動画数、LR／epochを区別する。Training lossはΣS／ΣZの集計とし、Batch meanの平均と区別する。陽性点0・loss0・一部勾配0をskip条件にしない。Fusion zero-init初回でも有効groupは更新する。M=0のBatchは学習経路をskipしても訪問枠を保持し、group全体Zで更新可否を判断する。勾配等価な分割backward、個別parameterのgrad=None／state／decay、AMP・Config・保存の具体実装はStep 6に残す。

**【未決・次の議題】**：②Batch・初期化・学習条件・予算へ進む。具体的Batch Size／K、sampler／動画順序、共通初期値・転移元・凍結範囲、class weight／label smoothingの具体値、optimizer／LR／clip閾値／scheduler種類／AMP、epoch／update budget／seed数は今回決定しない。§8.9のB_v=2、K=3は仮想例のまま。初回9 architectureと既確定C1-1〜4を保持し、追加実験を自動採用しない。Step 5継続、Step 6未着手。

**【文書整合】**：Policyを確定事項のみの全文として更新し、変更理由・履歴は本管理書へ記録。Policyの分母0／端数／更新境界未決記述を§3.4へ接続し、M=0の訪問枠と更新group判定も整合させた。旧提案・旧未決の記録は当時の履歴として保持する。Synced sourcesは変更せず新しいoutputs版として保存。研究コード変更・テスト・forward・GPU・学習・private読取り・新集計は実施していない。

### 8.11 Batch・window・初期化・学習条件・予算の根拠照合（2026-10-12、v1.26、提案未採用）

#### 8.11.1 読取り範囲と根拠

【文書確認】`sources/S5-19-0_docs_2610111837.zip`の全エントリ名・階層を先に列挙し、必要なMarkdownだけを選択して本文を読んだ。参照対象はStage 5全体管理6章、S5-18管理書§2〜3・5〜6、S5-18全体報告§2・4・5・8、S5-11終了報告§4〜8・11、S5-15報告冒頭・§8.14.2の後続訂正、S5-19-0 handoff§4.3・Step 5〜6。Step 1の§4.9・4.11〜4.13と照合した。S5-18管理書／全体報告のMarkdown参照コピーを同じ出力先の`references/`へ保存した。Docs ZIP以外の研究成果物・H5・checkpoint・新集計は読んでいない。

【公開一次資料確認】2026-10-12確認。以下は静的調査で、コードをimport／実行していない。

| 根拠 | 確認内容・本研究との違い |
| --- | --- |
| [PointNeXt NeurIPS 2022本文§4](https://papers.nips.cc/paper_files/paper/2022/file/9318763d049edf9a1f2779b2a59911d3-Paper-Conference.pdf) | 一般設定AdamW lr1e-3／wd1e-4／cosine／batch32にtask別例外あり。S3DISはlr0.01、batch8、24,000点の固定入力規模、100 epoch、dataset loop30。ScanNetはbatch2/GPU×8GPU、64,000点、loop6、100 epoch、multi-step。静的点群であり16-frame動画windowの推奨ではない |
| [PointNeXt補足Table I・III](https://papers.nips.cc/paper_files/paper/2022/file/9318763d049edf9a1f2779b2a59911d3-Supplemental-Conference.pdf) | S3DIS batch8／lr0.01／cosine／label smoothing0.2、ScanNet batch2／lr1e-3／multi-step等。Taskによって学習設定が異なる |
| [著者公式GitHub S3DIS default](https://github.com/guochengqian/PointNeXt/blob/master/cfgs/s3dis/default.yaml)、[PointNeXt-S yaml](https://github.com/guochengqian/PointNeXt/blob/master/cfgs/s3dis/pointnext-s.yaml) | 確認時masterのdefaultはbatch32、loop30、epoch100、lr0.01、wd1e-4、clip10、cosine、warmup0、smoothing0.2。Sのyamlはwidth32・nsample32・BN、Sではrotationをtrain listから外す。論文batch8との記載差を保持し、実際のrun／override／版の同一性は未確認。今回の固定OpenPoints commitと現在masterを同一と扱わない |
| [PyTorch GroupNorm](https://docs.pytorch.org/docs/2.14/generated/torch.nn.GroupNorm.html) | sampleごとのgroup統計、train/evalともinput統計。小BatchでBN統計を成立させる目的のBatch増量は今回のGN8モデルには当てはめない。小Batchの最適化性能保証ではない |
| [PyTorch Linear](https://docs.pytorch.org/docs/2.14/generated/torch.nn.Linear.html)、[LayerNorm](https://docs.pytorch.org/docs/2.14/generated/torch.nn.LayerNorm.html)、[MHAソースv2.14.0](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/nn/modules/activation.py) | Linear標準weight/biasは±1/√fan_inのuniform。LNはeps1e-5・γ1・β0。標準等幅MHAのpacked QKV weightはXavier uniform、projection biasは0、O weightはLinear初期化。全projectionを一律Xavierとしない。実装時runtime版固定はStep 6 |
| [PyTorch AdamW](https://docs.pytorch.org/docs/2.14/generated/torch.optim.AdamW.html) | betas(0.9,0.999)、eps1e-8、amsgradFalse。S5-18のwd1e-4はtorch既定wd0.01と異なるため明示指定が必要 |

【既存実測の文書記録】S5-18はpadding-freeの1 window/Batch・蓄積8、同じS3DIS partial→GN初期checkpointから20 epoch。AdamW lr1e-3／wd1e-4、scheduler／warmup／AMPなし、clip10、augmentationなし、seed42。CE群は20 epoch1,580更新（79/epoch）、学習16,575秒。これは既存文書値で、新計測ではない。S5-15旧50 epochでは汎化不足と整合する悪化があるが、同報告§8.14.2の訂正どおり最良epoch6〜10を今回の新sampler／contextへ一般化しない。S5-18もCE補助best11で、epoch20が最良ではない。

#### 8.11.2 Batch・windowの第一候補

**【既確定】**16-frame／stride8／tailありを維持する。PointNeXtはframe数を入力要件にしないため、論文から16が最適とは導けない。frame_orderの16は固定秒数・mmの範囲を意味しない。Window長を変えると点数、window数、overlap出現、GN統計、context参照数、loss寄与も変わるため、初回architecture比較へ混ぜない。8／32 frame等の探索・追加armは今回提案の初回枠に含めない。推論時の古いdefault12/6を使わず16/8/tailを明示する。

**【第一推奨・未採用】**Batch Size B_v=1動画、gradient accumulation K=2訪問Batch、通常groupは最大2動画/update。各動画の全非空windowで共有graphを保ち、backboneはwindowごとpaddingなしで処理する案。正規化Aの分母を2動画group全体で使い、動画別meanの平均へ変えない。動画間のgraphが独立なので、同じupdateまでparameterを固定して等価な分割backwardを使えれば、1動画のbackward後にgraphを解放できる。分母取得・勾配等価性はStep 6で検証計画を固定し、実現済みと扱わない。

B_v=2／K=1は同じ2動画groupでの代替。Graph分割／演算順次第でmemoryは変わるので、Batch名だけから2倍VRAMと断定しない。初回B_v=1案は同時保持する動画graphを減らす設計意図であり、1動画全windowだけでも成立するか未測定。複数windowを単に逐次forwardしてもgraphを保持する限り単一windowのmemoryにはならない。B_v=1／K=1はmemory上の代替というより動画重み・更新頻度が変わる別契約（そのgroupではA/B一致）。B_v=1／K=8は8動画/updateであり、S5-18の8 window/updateと別物。2動画/updateは旧handoffの候補とも整合するが、最適値の根拠ではない。多動画contextを作らず、動画間の特徴共有は一切ない。

動画samplerはtrain_coreの各動画を1 epochに1回、replacementなしでshuffleする案。GT陽性数・動画長によるoversampling／長動画windowの間引きは初回へ追加しない。全9条件で同じseedのepoch動画順序とgroup境界を明示的に共有し、module構築RNGとDataLoader／sampler RNGを分離する。異なるseedでは順序を変える。Batch値をモデル別に変えたりOOMで黙ってK・window長・detachへ変更したりしない。

#### 8.11.3 初期化の第一候補

【第一推奨・未採用】全9条件のbackbone／既存SegHeadを、S5-18が用いた学習開始前checkpoint `stage5_pointnext_s_s3dis_partial_init_groupnorm.pt`から同じ値で開始する。文書に記録されたSHA-256は`55ec6e6bcb39d58f398719b33826e80715a94bc6e7670d5b88623cd7c668438b`。今回は文字列記録のみ確認し、バイナリ・実機一致・現存は未確認。S5-18 best／lastやS5-15学習済み重みでwarm-startしない。初期optimizer stateは新規、epoch／update counterも0。S3DIS部分転移由来とは、全target parameter／2クラスheadがS3DISで学習済みという意味ではない。

旧backbone/head部分のkey／shape／値を厳密に照合し、新規tokenizer・context・fusion keyだけを意図した新規初期化として分ける案。Context付き全modelへのstrict=Falseだけでmissingを見逃さない。固定転移checkpointのGN affineを再初期化しない。Encoder・decoder・headを凍結せず全体を学習する第一候補とし、凍結＋adapter-onlyは別要因へ残す。

対応C1-k／C2-kでtokenizerとfusionの初期tensorを一致させる。同shapeのC1/C2-3と4も共通初期tensorを使う案。位置ごとのDs/Dtが違う層まで同一tensorを要求しない。C2の同shapeブロックは4位置でseedごとに同じ初期tensorを使う。単に同じglobal seedを設定して順にmoduleを構築するだけでは、C2追加moduleが乱数を消費し共通層の初期値がずれるため不十分。Module別乱数／共通初期stateのコピーとhash比較をStep 6の対象にする。

既採用のfusion最終Linear weight/bias zero-initを維持し、その他の新規Linearは上記torch標準初期化、LNはγ1／β0・eps1e-5を第一候補。MHAは標準moduleのQKV Xavier／O Linear／bias0を候補として明示する。全layerへ一律zero／Xavierを再適用しない。これはtorch標準に沿う研究設計案で、PointNeXt論文が本contextに指定した初期化ではない。初期fusion identityは有限値・同backboneの下での期待値であり、C0とのlogit parityはまだ未検証。

#### 8.11.4 学習設定の第一候補

| 要素 | 第一推奨・未採用 | 理由・留保 |
| --- | --- | --- |
| データ／教師／入力 | 既存teacher v7、固定train_core／validation分割、sanityはin-sample、intensity/confidence＋動画単位XYZ正規化、bbox_noncontour_ignore、ignore−1 | Dataset変更要因を増やさない。新定数算出・internal_test使用なし |
| Class weight／smoothing | `[0.06023312732577324,1.9397668838500977]`固定、label smoothing0 | S5-18の固定値を明示継承する案。再算出／autoなし。公式S3DIS smoothing0.2を不均衡2クラスへ自動転用しない |
| Optimizer | AdamW lr1e-3、wd1e-4、betas(0.9,0.999)、eps1e-8、amsgradFalse | 既存実績から共通基準を選ぶ案、最適値の保証なし。全trainable parameterに同じlr／wdを適用する第一候補、norm／biasのdecay除外やcontext専用lrは独立追加要因 |
| Scheduler／warmup | 初回なし、一定lr | 既存比較から追加変更を減らす。論文cosineを否定しないが、短期転移＋新contextへの効果は未測定。必要なら全9条件共通に事前変更、arm別の事後調整なし |
| Clip | Global norm10、group正規化後に1回 | 順序は採用済み、閾値10の継承は今回提案。Clip頻度を記録する案、norm型等の実装契約はStep 6 |
| 精度 | 初回float32、AMPなし | S5-18に揃え、非有限値・勾配照合を解釈しやすくする案。VRAM／速度利点はないため実機成立性はStep 6 |
| Augmentation／dropout | Augmentationなし、既存backbone/head dropout0、採用済みcontext dropout0 | RGB color-dropを超音波intensity削除へ置換しない。回転・sweep方向の意味を同一視しない。正則化の独立候補は後続 |
| Freeze／lr groups | Backbone／head／新規moduleすべてtrainable、共通lr | End-to-end context比較。部分凍結・差分lrは未採用の別条件 |
| Seed／保存／評価 | 初回paired seed42、各epoch保存・集約validation記録、固定epoch5/10/20＋補助bestの候補 | 同じseedでもGPU完全一致は保証しない。選択指標・停止・採否の詳細は残るStep 5で事前固定 |

公開S3DISの学習率0.01やbatch32を動画数へ変換する線形lr scalingは提案しない。各動画のwindow数・Z_v、pretrained状態、GN、重複点の相関が違い、batch数の比だけでlrを決められない。1e-3の高低を疑う場合はC0のみでの共通設定pilotを全9条件前に計画・判断し、C2だけのチューニングや評価を見たarm別変更にしない。Pilotの追加実施は今回未承認。

#### 8.11.5 学習予算・比較単位の候補

【第一推奨・未採用】初回は全9条件×paired 1 seed×20動画epochを候補とする。1 epochは全train_core動画を1回訪問し全非空windowを使う。主比較の候補は固定5/10/20、毎epochは学習曲線／過学習診断、補助bestは別表。20は最大比較期間の候補で、最良epoch・十分な収束の保証ではない。旧50 epochでの悪化を理由に新contextの20超が常に有害とはしない一方、100〜200へ自動延長しない。

既存文書の144動画とB_v=1／K=2を仮定すると、Z_G>0の全groupで1 epoch72更新、20 epoch1,440更新/run、2,880動画訪問/run。全9条件は180 architecture-epoch、25,920動画訪問、最大12,960予定更新。空groupによるskip分は実更新から差し引く。これは文書値からの理論的算術で、新データ集計ではない。S5-18は79更新/epoch・1,580/20epochなので、同じ20 epochでも更新回数は一致しない。各動画／windowの露出を揃えることを初回優先し、旧runとの厳密なupdate parityは主張しない。

3 seedを全9条件で行う場合は27 run・540 architecture-epoch・77,760動画訪問・最大38,880予定更新。初回1 seedは探索的で再現性／有意差の確認に不足するため、採用を判断する反復枠は別途定める。特定の勝者だけ反復する場合は選択後の検証と全9条件の反復比較を区別する。予算が許すなら全9条件paired3seedがより解釈しやすいが、seed値・実施量はまだ未採用。

同epoch／動画露出／更新group／初期化／LRを全9条件で揃える。Architectureごとのruntime差は結果として記録し、同じGPU時間で打ち切って学習露出を違わせない。Step 6の資源計画後に予算不足が分かれば、実験開始前に全条件の期間／seed数等を再判断する。9条件の採用を勝手に縮小しない。S5-18の4.6時間/runや旧3arm20epoch／1.1〜1.5unitを新9条件のruntime・VRAMへ外挿しない。Graph保持・checkpoint/recompute・評価・保存・位置別後段計算等のcost未測定。再実行費・検証費・保存容量も別枠で計画する。

**【今回の状態】**：本節は推薦案・未採用。Policyはv1.25確定内容の参照コピーで変更なし。初回9条件／更新境界10項目／full-gradient／16/8/tailを維持。研究コード変更・テスト・forward・GPU・学習・private読取り・新集計なし。次にB_v/Kと初期化元／凍結、学習数値、epoch／seed予算を順次採用判断し、評価採否・Step 6の実装資源計画へつなぐ。

### 8.12 Batch・window・学習条件と9条件3seed予算の採用（2026-10-12、v1.27、確定判断）

**【ユーザー決定】**：「Batch/window Size, 学習条件についてはあなたの推奨値を採用し、予算については9条件3 seedを採用しましょう。まずは文書を更新してください。」に基づき、§8.11の該当推奨を確定。初回1seed案ではなく全9条件paired3seedを採用する。§8.11の根拠・代替・旧候補は削除せず保持し、現在の有効仕様をPolicy §3.5に記載する。

| 項目 | 採用結果 |
| --- | --- |
| Batch／蓄積 | 1動画/Batch、K=2訪問Batch、通常最大2動画/update。正規化Aと採用済み10境界を保持 |
| Window／backbone処理 | 既確定16-frame／stride8／tailを再確認し維持。各windowをpaddingなしで処理し動画内共有graph保持、full-gradient優先 |
| Sampler／順序 | Train_core各動画を1epochに1回、replacementなしshuffle、全非空window使用。GT／動画長oversampling・間引きなし。同seed内は全9条件で動画順序／group境界を共通化、sampler RNGをmodule構築RNGから分離 |
| 入力／教師／loss数値 | Teacher v7、既存split・intensity/confidence・動画XYZ正規化・bbox_noncontour_ignore・ignore−1・2クラス。固定class weight `[0.06023312732577324,1.9397668838500977]`、smoothing0、再算出／autoなし |
| AdamW | lr1e-3、wd1e-4、betas(0.9,0.999)、eps1e-8、amsgradFalse。全trainable parameterへ共通lr／wd、norm／bias除外・context専用lrなし |
| 学習対象 | Encoder／Decoder／既存SegHead／新規moduleを全体trainable、部分凍結なし |
| Scheduler／warmup／clip | Scheduler・warmupなし、一定lr。Group正規化後global norm10を1回clip |
| 精度／augmentation／dropout | Float32、AMPなし、augmentationなし、backbone/head dropout0、採用済みcontext dropout0 |
| 予算 | 全9条件×同じ3seed×20動画epoch＝27run・540 architecture-epoch。20epochの自動延長や独立追加実験なし |
| Seed具体値 | 推奨seed42を1つとして保持。残る2seedは実験前固定、具体値未決。全9条件で同じ3seedを使い、結果から選び直さない |
| 保存／比較時点 | 各epoch checkpoint保存・確率mean集約validation記録、固定5/10/20比較、補助best別表。Best選択／同値／採否・追加停止規則は未決 |

**【理由・旧案との関係】**：既存S5-18の条件を共通基準とし、architecture比較へ別の最適化／正則化要因を混ぜない。小動画Batchと2動画updateを分離し、動画内full-gradientを維持する。Batch1は1動画graph保持の設計意図でありmemory成立性は未測定。公開PointNeXtのpointcloud Batchを動画Batchへ置き換えたりlrを線形拡大したりしない。全9条件の3seed反復を選ぶことで、1seed探索だけでなくseedによる変動を比較する枠を確保する。3seedで統計的有意性・汎化を保証する判断ではない。

**【理論量・実測の区別】**：既存文書の144動画を仮定し、1epoch72予定group、20epoch/run最大1,440予定更新・2,880動画訪問。27run総計77,760動画訪問・最大38,880予定更新。分母0skipを差し引いた実更新は別記録。既存S5-18の79更新/epochと一致しない。新データ集計なし、GPU時間／VRAM／保存量／評価・検証／再実行費はStep6に残す。S5-18の4.6時間/runを新27runへ掛け合わせて実行費としない。

**【採用範囲・未決】**：ユーザー指定はBatch/window・学習条件・予算。初期化そのものを一括採用したとは拡張せず、§8.11.3の学習開始前S3DIS→GN checkpoint選定、共通初期tensorの具体契約、Linear／MHAの初期化数値・LN eps1e-5は引き続き推奨未採用とする。既採用fusion zero-init／通常非ゼロ初期化方針／LN γ1β0は維持する。全体trainableは今回の学習条件として採用。42以外の2seed・実施順・best選択・評価採否・資源実装計画は後続判断。予算の27runは計画仕様であり、S5-19-0の実装・学習禁止解除ではない。

**【整合確認・作業範囲】**：Policyを確定事項のみの全文として更新し、Batch具体値／seed数／学習予算の旧未決表記を現行仕様へ接続。初回A、更新境界10項目、C0＋C1-1〜4＋C2-1〜4、自己包含・M0/1・full-gradient・元point確率meanを保持。Policyへ理由／履歴は記載せず、本節と§10 M-048、§13へ記録。Synced sourcesは変更せずoutputs新版本を作成。研究コード変更・テスト・forward・GPU・学習・private読取り・新集計は実施していない。

### 8.13 固定seed42・100・200の採用（2026-10-12、v1.28、確定判断）

**【ユーザー決定】**：「数値の打ち間違いを考慮して、42以外はシンプルに100, 200」と指定。全9条件で固定seed `[42,100,200]`を共通使用する。各run開始時に時刻から生成しない。同seedの動画順序／update groupは既採用契約どおり揃え、結果に基づくseed選び直しをしない。9条件×3seed×20epoch＝27runの予算は変更なし。

**【理由・以前の案】**：前回は固定値42/123/2026を管理しやすい候補として提示したが、ユーザーは入力ミス低減のため100/200を選択した。これらの数値に性能上の優位性やseed間の統計的独立性の保証を付与しない。ランダム生成後に固定・記録する方法も可能だったが、今回は明示固定値を採用。Seedの数値間隔や十進表記の似方だけで乱数列の質を評価しない。

【公開一次資料】[PyTorch再現性ガイド](https://docs.pytorch.org/docs/2.14/notes/randomness.html)を2026-10-12確認。PyTorch・Python・NumPy・worker等の乱数源管理と、同seedでもrelease／device等の完全再現保証がない留保を確認。固定seedの採用はdeterministic CUDA設定の採用と別。具体的乱数派生・worker設定・非決定的kernel・runtime固定はStep6で定める。Policyを現在の確定事項のみで全文更新し、seed未決表記を解消。研究コード・GPU実行なし。

### 8.14 初期化元・詳細の判断事項（2026-10-12、v1.28、推奨未採用）

**【前提】**：Fusion最終Linear weight/bias zero-init、その他の学習可能な射影は通常の非ゼロweight初期化、token LN γ1/β0は既採用。Backbone／head／新規moduleの全体trainableと共通lr/wdも採用済み。本節は初期化を再設計するのではなく、初期化元と比較契約・数値を固定するための判断材料。Step1 §4.9.2／4.11〜13、§8.11.3、Docs ZIP S5-18管理書§3.1を根拠とする。

| 判断 | 選択肢と第一推奨（未採用） | 研究上の意味・留保 |
| --- | --- | --- |
| I-1 初期化元 | S5-18の学習開始前S3DIS partial→GN初期checkpointを全27run共通に使用。S5-18学習済みbest/lastや新しいrandom backboneは初回へ追加しない | 同じ出発点からcontext構造を比較。文書hashのみ確認済み、バイナリ／現存／実機hash未確認 |
| I-2 既存moduleの読込み範囲 | Encoder／Decoder／既存2クラスSegHead／GN affineのcheckpoint内全target値を保持。Headだけの再初期化・GN affineリセットなし | 新規token／fusionだけが初期化差。Partial transfer由来でも全値がS3DISで学習済みとは限らず、2クラスhead来歴は固定初期artifactとして扱う |
| I-3 新規学習かresumeか | Weightだけを初期化に使い、optimizer state／scheduler state／epoch／update counterは新規。旧training RNG stateも流用せず42/100/200から開始 | Warm-start／resumeと新規比較を分離。転移checkpointにstateがあっても学習経過を引き継がない |
| I-4 初期tensorの対応 | 同seedの対応C1-k/C2-kのtokenizer／fusionは同一値。同shapeの位置3/4も同じ初期値、C2 blockは4位置で同じ初期値。Ds/Dtの違う位置間は同一tensorを要求しない | 同seedを指定するだけで済ませずmodule構築順の乱数消費差を防ぐ。Module別RNG／共通stateコピー・hash比較の実装はStep6 |
| I-5 新規moduleの数値初期化 | 非ゼロLinear weight/biasはtorch標準uniform、MHAは標準等幅packed QKV weight Xavier uniform・O weight Linear標準・projection bias0。Fusion最終層zeroは既採用維持 | 全層一律zero／Xavierは行わない。biasありとbias非ゼロは別。実装でQKVを別Linearへ分割する場合はpacked初期化と分布が自動一致しないため、同じ初期tensorへ対応させる |
| I-6 LN epsilon／affine | Tokenizer LNとC2の2個の追加LNはeps1e-5、γ1／β0。Checkpointからの既存GN affineはI-2で保持 | 新規LNの数値を共通化。既存backboneのnormalizationを変更する採用ではない |
| I-7 不一致・欠損時 | 期待する既存key／shape／hashの不一致は停止。新規context keyだけを明示許可。初期artifact欠損時も黙ってrandom初期化や転移再生成へ切替しない | 厳密なbackbone/head loadと新規module初期化を分離。全体strict=Falseで不一致を隠さず、再生成が必要なら別来歴・別判断 |

**【初期artifact識別】**：第一候補名`stage5_pointnext_s_s3dis_partial_init_groupnorm.pt`、S5-18管理書に記録されたSHA-256 `55ec6e6bcb39d58f398719b33826e80715a94bc6e7670d5b88623cd7c668438b`。この文字列は文書確認の結果で、実機ファイル検証を行ったという意味ではない。今回はcheckpoint本文を読まない。Partial transfer・BN→GNを再実行する提案でもない。

**【公開数値の根拠】**：[Linear公式](https://docs.pytorch.org/docs/2.14/generated/torch.nn.Linear.html)の初期値はweight/biasとも `U(-1/√fan_in,+1/√fan_in)`。[LayerNorm公式](https://docs.pytorch.org/docs/2.14/generated/torch.nn.LayerNorm.html)はeps1e-5、γ1／β0。[PyTorch MHA v2.14.0ソース](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/nn/modules/activation.py)の等幅packed QKVはXavier uniform、bias0、O weightはLinear初期化。§8.11で既確認の静的資料を再確認。Runtime版を2.14へ変更する採用ではなく、実装時に使用版を固定・照合する案。非ゼロ初期化は学習可能weightの分布を指し、全biasを非ゼロにする契約ではない。

**【Seed反復の解釈】**：I-1/I-2を採る場合、全27runの転移backbone/headの初期値は同一。Seedが変えるのは動画順序、新規moduleの乱数初期化、その他管理対象乱数であり、転移元checkpointの学習seed／転移前head乱数は反復しない。C0には新規moduleがないため主に学習順序等による変動となる。新規LN affineとfusion最終層はseedが違っても固定初期値。得られる3seed変動を「全初期化過程の不確実性」とは呼ばない。

**【Step6へ残す検証計画】**：既存key／tensorの読込み一致、対応初期stateの照合、初期fusion identityとC0のlogit parity、zero-init初回のcontext勾配0とW2更新後の勾配経路、checkpoint再読込み・Config切替互換。今回は計画対象の整理のみでテスト・forward・GPU実行なし。具体的初期state保存／module別seed派生／実装Config／数値許容差は未決。

**【今回の状態】**：確定更新はseed42/100/200のみ。I-1〜7は推奨未採用として管理書に記録し、Policyへ確定値として転記しない。初回9条件・学習数値・予算・制約を維持。初期化詳細の判断後、評価採否とStep6の実装・資源計画へ進む。

### 8.15 初期化I-1〜7の採用（2026-10-12、v1.29、確定判断）

**【ユーザー決定】**：「7点全て、推奨案を採用します。文書を更新し、続く評価と選択規則について判断事項を教えてください。」に基づき§8.14のI-1〜7を全採用。旧選択肢と根拠は削除せず、現行確定状態を本節とPolicy §3.6へ記載する。

| 採用項目 | 確定内容 |
| --- | --- |
| I-1 | S5-18の学習開始前S3DIS部分転移→GN初期checkpointを全27runで共通使用。文書記録のartifact名とSHA-256で識別 |
| I-2 | 初期checkpoint内のEncoder／Decoder／2クラスSegHead／GN affineを保持。Head再初期化・GN affineリセットなし |
| I-3 | Weightだけ使用しoptimizer／scheduler状態・epoch／update counter・旧training RNGを引き継がず、42/100/200で新規開始 |
| I-4 | 同seedの対応C1-k/C2-kでtokenizer/fusion初期tensor一致、同shape位置3/4も共通、C2 blockは4位置共通。異shapeには同一tensorを要求しない |
| I-5 | 新規Linear weight/biasは標準uniform、MHA packed QKV weight Xavier／O weight Linear標準／projection bias0。Fusion最終層weight/bias zeroは保持 |
| I-6 | Tokenizer LNと追加LN2個はeps1e-5／γ1／β0。転移済みGN affineは初期checkpointの値を保持 |
| I-7 | 既存key／shape／hash不一致は停止、新規module keyだけ明示初期化。Strict=Falseで隠さず、artifact欠損時random初期化／転移再生成へ自動切替なし |

**【理由・解釈】**：既存の出発点を揃え、Head再初期化／warm-start／特別初期化をarchitecture比較へ混ぜない。Module構築RNGの消費差を防ぎ、同seedの共通初期値を明示対応させる。3seedは固定した転移artifactの下での学習順序・新規module初期化等の変動を比較する。転移前の全不確実性を反復するものではない。数値根拠は§8.14のtorch公式、初期artifact来歴はStep1とS5-18文書。Checkpoint本文・実機一致は未確認であり、初期化仕様の採用を実測確認と混同しない。

**【文書整合】**：Policy §3.6を現行確定事項として全文へ組み込み、旧初期化元／数値未決表記を解消。既確定C1-1〜4、C2完全対応、Batch1/K2、A、更新10境界、学習数値、seed42/100/200・27runを保持。厳密load／module別seed派生／保存・hash比較・parity／zero-init前後勾配はStep6の計画対象。Synced sources変更なし、研究コード・テスト・forward・GPU・学習・private読取り・新集計なし。

### 8.16 評価・選択規則の判断事項（2026-10-12、v1.29、提案未採用）

**【既確定と今回の範囲】**：Validation分割、internal_test封印、元pointへのsoftmax確率mean aggregation、毎epoch保存・validation記録、固定epoch5/10/20と補助best別表、3seed全9条件は維持。以下は未決の指標定義・集約・比較／選択契約の提案。新評価・予測読取り・集計・統計検定は行っていない。S5-18のAP改善0.005／recall1pt等を自動転用しない。

| 判断 | 第一推奨（未採用） | 未決の細部／解釈 |
| --- | --- | --- |
| E-1 指標と評価単位 | 主指標は集約後の教師有効な元pointのpooled Average Precision（AP、非補間）。動画別AP／macro AP／paired差を併記。Loss用class weightを評価へ掛けず、元pointは1回数える | APと台形積分PR-AUCを区別、positiveなし動画のAPはnull・定義件数記録。動画macroはbinary関数のaverage='macro'ではなく動画別値の等平均 |
| E-2 Recall動作点 | 補助主要指標はrecall@FPR1/5/10%。ROC上の達成可能点でFPR≤目標の最大recall、tieを分割せず線形補間なしを第一候補 | Validation曲線からの比較用動作点で、未知動画へ配備可能なthresholdではない。ROCのscore≥tと既存argmaxのp>0.5を区別。閾値選定の詳細・既存器との一致は事前固定 |
| E-3 固定予測指標 | 既存argmax（同値background）でTP0、precision/recall/F1/IoU、FP/FNを記録。TP0は有効GT陽性を持つ動画でTP=0、分母を明示 | Negative-only動画をTP0失敗に数えず、FPの評価へ残す。指標の0分母はnull、入力欠測は正当未定義と別 |
| E-4 固定epochのまとめ方 | 5/10/20を全て比較し、architecture順位用の候補スコアQはpooled APの3epoch×3seed等平均。各時点・seedの値も必ず残す | Qは事前指定3時点の平均性能で、最終epoch性能・収束・予測ensembleと別。Epoch20単独primaryを代替案として保持。Qだけで悪化guardを免除しない |
| E-5 補助best | 各runのepoch1〜20のpooled AP最大、完全同値なら最早epoch。他指標へfallbackしない。主固定epochの採否を補助bestで上書きしない | 全20epochの評価とAP有限を要求する案。Best checkpointはvalidation選択の影響を受ける。後続に渡すcheckpointをbest／固定epochのどちらにするかも別途決定 |
| E-6 Seed／動画差の集約 | 同seed差を算出、3seed平均・標本SD・範囲・全seed値を表示。動画別はseedごとのpaired差とseed平均差の分布・勝敗／中央値を示す | 3seedから有意差や独立test性能を保証しない。動画×seedを独立54sampleとしない。同一検査の複数動画は独立患者でない。CI／検定／多重比較補正を入れる場合は方法と単位を事前決定 |
| E-7 改善と非悪化のgate | 各C1/C2をC0へ比較し、AP改善幅・seed方向の一貫性・動画改善の広がりと、recall／TP0／structured FP・geometryの非悪化を併用 | δ_AP、recall改善・悪化幅、TP0許容増、動画勝率、必要epoch/seed数、geometry対象と許容差は次に数値化。S5-18閾値を自動採用しない |
| E-8 共有・過学習の解釈 | M=1／M≥2を分ける。Overlap disagreementは元pointでwindow間確率差／label不一致をGT別に診断し、誤予測一貫化を成功としない。Train–validation曲線とearly peak後の悪化を記録 | M層別の定義件数・少数/未定義扱い、disagreement統計、過学習開始のmin_delta／連続epoch数と許容早期化幅を決める。曲線だけでvideo shortcutの機序を断定しない |
| E-9 C1対C2・位置選択 | 同位置のC2-k対C1-kを4組比較。まずC0への採用gateを満たす候補に限定し、その後Q等の事前順位規則で位置を選ぶ。C2の追加効果が実質小さいならC1を優先する案 | 同程度幅ε_AP／副指標条件／同順位tie-breakを数値化。位置と方式をvalidationで選ぶ楽観性を報告。Parameter/VRAM/runtimeのcostはStep6の記録と合わせ、性能gate前に費用だけで選ばない |
| E-10 欠測・異常・停止 | AP/入力/来歴/coverage失敗は欠測理由を記録し、0埋めや失敗seed置換なし。通常は全条件20epoch、成績に応じたarm別early stoppingなし | 正当な指標未定義とrun失敗を区別。失敗runの同seed再実行・技術修正・全比較の再確認規則とcollapse停止条件は事前決定、未完走は採否不能として扱う案 |
| E-11 採用なしの場合 | C0を保持してcontextなしで次段へ進む候補。Interfaceを残す。複数案がgateを満たす場合だけ選択規則を適用 | Contextを必ず選ぶ義務を置かない。後続へ渡す候補とproduction採用・internal_test解禁は別判断 |

**【公開一次資料確認】**：2026-10-12に[scikit-learn AP公式](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)で`AP=Σ(R_n−R_(n−1))P_n`の非補間定義と台形PR積分との差を確認。[ROC公式](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html)でscore≥thresholdによるFPR/TPRと、最初の∞threshold、drop_intermediateの仕様を確認。研究のpooled／動画macro／epoch・seed集約や採否gateは本研究向け提案で、これらの公式仕様が要求する研究判定ではない。Runtimeのsklearn版を更新する提案でもない。既存評価器の算出法との静的／将来parity照合はStep6で計画する。

**【順位候補の式】**：`Q_a=(1/9)Σ_(s∈{42,100,200})Σ_(e∈{5,10,20}) AP_pooled(a,s,e)`。C0対候補は同seed・同epochの差からΔQを求める。Mean of metricでありseed予測を平均したensemble APではない。動画別APのmacroとは別の平均。Qを採用するかepoch20 primaryかは今回判断待ち。

**【数値判断を分離】**：E-1〜6の定義・集約を先に決め、その後E-7〜11の改善幅・許容悪化・同程度・過学習・欠測と選択規則を具体化することを推奨。特にδ_APとε_APは点差の単位で定義し、percentage pointとrelative%を混同しない。臨床許容値はこのsegmentation validationだけから自動導出しない。数値を空欄のまま実験を開始しない。

**【今回の状態】**：評価・選択E-1〜11は未採用として管理書だけに追加。Policyの確定更新は初期化I-1〜7。新規評価・データ読取り・code実行・GPU・学習・検定なし。Step5は完了として扱わない。

### 8.17 非補間APの意味と領域mask目的・Dice評価の検討（2026-10-12、v1.30）

**【ユーザー意向】**：非補間Average Precisionの説明を求め、Stage5の最終目標は完全なPositive/Negative Map再現ではなく、大腿骨の存在領域mask程度の境界精度でよいと説明。Precision／Recall等の総合解析にDice係数を加えることで最終目的に適した評価になるとの意見を提示。本節はこの意図を評価設計へ反映する検討記録で、評価の数値契約や正式な主／副指標、GT target変更・training loss変更を自動採用しない。

**【APの説明】**：元pointの骨確率score順にthresholdを下げ、実際に達成するprecision Pとrecall Rを求める。非補間APは`Σ_n (R_n−R_(n−1)) P_n`。Recallが増えた区間を、その区間で得たprecisionで評価し、隣接点の間へ直線・仮想precisionを補わない。台形PR積分やprecision envelope補間APとは別方式。例えばscore0.4/GT陽性、0.3/陰性、0.2/陽性の3点なら、P/Rは1/0.5→0.5/0.5→(2/3)/1で、AP=0.5×1+0.5×(2/3)=5/6。手計算の仮想例で実測ではない。同点scoreはgroupとして扱い、任意順序で分割しない。

APは特定threshold1個へ依存せず、骨点を背景より高くscoreする能力を測る。ただし確率校正・固定thresholdでのmask品質・空間形状／連続性を直接測らない。上の例はAP約0.833でもp>0.5では全点background。Strictに単調なscore変換で順序を保てばAPは変わらず、固定thresholdのmaskは変わり得る。Pooled APは動画間scoreの比較も含み、動画内だけの順位と同一でない。APだけを最終maskの適否判定に使う案は再検討する。

**【DiceとF1の関係】**：同じ評価対象・同じ二値threshold・同じweightなし集約なら、positive Diceは`2|Pred∩GT|/(|Pred|+|GT|)=2TP/(2TP+FP+FN)`で、positive F1と同じ値。Precision／Recallの両方が定義される場合は`2PR/(P+R)`と等しい。異なるmacro集約のP/Rを後から調和平均してもmacro Diceにはならない。評価上のDiceと、S5-18で調べたprobability入力のsoft Dice lossは別。Diceを評価へ加えても採用済みweighted CE lossは維持する。

**【Diceは自動的な空間許容ではない】**：Diceはbackground TNの数に直接依存せずpositive集合の重なりを要約するが、細い骨の境界ずれや小さい領域の欠落にも反応する。境界近傍のFPも遠隔のartifact FPも、同じ1点なら式上同じ寄与。どこにどんな形でFP/FNがあるかを区別しない。同じDiceでも骨全体を連続して覆うmaskと点在した予測があり得る。領域maskという最終目的には、Dice単独ではなくcoverage・遠隔FP・欠落frame／TP0・2D断面幾何等を合わせる案が必要。

**【第一候補・未採用】**：①APをscore識別力の指標、②固定予測でpositive DiceとPrecision／Recallをmask品質の主要診断、③TP0・frame存在／欠落・structured FP・既存S5-17の2D断面幾何を領域有用性の診断として併用。APだけが改善してDice／領域診断が悪化する候補を自動採用しない。F1と同じ値のDiceはmask overlapの名称で明示してよいが、独立した2つの支持証拠に数えない。IoUも同じ二値集合ではDiceと単調対応し、独立改善の票を増やさない。

| Dice実施仕様の残る判断 | 第一候補と留保 |
| --- | --- |
| 点／pixel／voxelの単位 | 初回は既存の元point集約後・教師有効点でpoint Dice。点数重みでありdense2D mask面積や3D体積Diceと同一ではない。Pixel maskが目的なら投影／raster化／sampling／ignoreの契約が別途必要 |
| Threshold | 初回は既存argmax、同値background、すなわちp_femur>0.5。Threshold探索は初回へ自動追加しない。APのROC threshold列と区別 |
| 集約 | Pooled Diceと動画別Diceのmacro・中央値・paired差を併記する案。必要ならframe別も診断するが分母・重みを別決定。Pooled P/R/F1と動画macroの混同なし |
| GT陽性なし | GTなし／PredありはDice0、両方なしはnullとして件数記録する第一候補。GT陽性あり／PredなしはDice0。Negative-onlyもFP診断には残す。全ignore／未取得はこれらと区別 |
| Hard／soft Dice | 二値maskのhard Diceを第一候補。Soft Diceを追加するなら定義・smoothingを別途固定し、mask Dice・training lossと混同しない |
| 「粗いmask」の許容 | 対象が骨の予測点集合か、frameの2D ROI／包絡maskか、後続crop領域かを明記。許容境界幅／coverage不足／遠隔FP／連結性を事前定義する。BBox／膨張／convex hullを無断追加しない |
| 指標の選択上の役割 | AP単独の順位Q案は暫定として保持し、Dice・Recall・領域非悪化gateとの組合せを先に決める。Diceを主指標へ変更するか、APと共同評価するか、数値閾値は未決 |

教師ignore領域をbackgroundへ変えてDice計算しない。BBox内noncontour ignore等があるため、現在の有効点Diceは注釈対象の点についての一致であり完全なdense mask一致を保証しない。Pseudo3D座標の許容幅を物理mmに読み替えない。既存S5-17診断は2D断面由来で、FL精度・3D骨長を直接保証しない。新しい粗いtarget／境界許容を定義する場合はGT利用を評価内に限定し、context tokenの存在maskへ混入させない。

**【根拠】**：2026-10-12に[sklearn AP公式](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)と[F1公式](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html)を確認。AP非補間とF1式を根拠に、Diceとの式の一致・目的に応じた限界を整理。例は手計算。領域評価の設計提案は本研究向けで、今回実測した結果ではない。

**【文書状態・範囲】**：Policyはv1.29確定内容の参照コピーを保持し変更なし。§8.16のAP単独順位案は未確定の旧提案として残し、本節のユーザー目的を踏まえて次回評価契約を決める。研究コード・forward・GPU・学習・private読取り・新評価／集計なし。Step5進行中、Step6未着手。

### 8.18 Stage5のROI候補提示と既存出力形状の維持（2026-10-12、v1.31）

**【ユーザー説明】**：Stage5構想時の対象は「大腿骨断面を覆うROI mask」。精密な点集合でなくてもROI内の輪郭抽出等の論理処理をStage6以降に行い、立体を取得するという考えに基づく。現在のStage5モデルは各点の二値予測なので、出力形状を変更せず`[N,2]`のままでよいとの整理。今回の説明は既確定SegHead／point-wise出力維持と整合し、新しいBBox／画像mask出力headやDataset・GT変更を要求するものではない。

**【形状と用途を分離】**：各windowのhead出力は2クラスlogits。Softmax後の確率を既存point_indicesで元pointごとにmean集約し、動画のN点に対する2クラス確率を得る。二値化／座標・frame対応からROI候補を解釈する構想と、model tensorの`[N,2]`は両立する。Logits／確率tensor自体を「点集合」や完成したdense2D maskと同一視しない。Pointへの対応と元frameの座標関係を維持する。既存のlogits→softmax→確率mean→argmaxを変更しない。

**【Stageの役割】**：Stage5はROI候補の大腿骨被覆と余計な候補領域の抑制、Stage6以降はROI内の画像／輪郭情報に基づく境界処理・立体構築を目指す。ROIを得れば正しい輪郭・立体を必ず回復できるという実証ではなく、後続検証が必要な構想。ROIの骨取りこぼしや遠隔FP、別の骨様構造の包含、frame欠落は後段へ影響し得る。モデルの役割を精密輪郭再現と同一視しない一方、精密GTとの点評価を無意味としない。

**【評価の再整理・提案】**：

| 評価対象 | 指標候補と意味 | 限界・未決 |
| --- | --- | --- |
| 元point score／二値予測 | 非補間AP、Precision/Recall、point Dice/F1、IoU、TP0・FP/FN | 現行教師有効点に対する識別／一致の診断。精密GTなら有用なROI余白までFPとなり得るため、これだけでROI有用性の採否を決めない |
| 各frameのROI候補 | GT大腿骨断面をどれだけ覆うか、余分な領域の大きさ、遠隔FP／連結性、陽性frameの候補欠落、ROI overlap | ROI生成法・参照mask・評価support・ignore・frame重み・許容余白を事前定義する必要。Pixel面積と点数を混同しない |
| Stage6以降の結果 | 輪郭抽出・立体構築の成功、最終推定の品質 | 今回S5-19-0では実装・実測しない。Stage5 Diceから後段の成功や物理骨長精度を保証しない |

ROI候補Rと参照断面Gが同じpixel/frame supportで定義された場合の診断候補はcoverage=`|R∩G|/|G|`、ROI precision=`|R∩G|/|R|`、ROI Dice=`2|R∩G|/(|R|+|G|)`。これは候補式で正式採用ではない。骨を覆う余白付きROIでは、Gが精密輪郭ならROI Dice最大が用途の最適解とは限らない。G自体を粗い目標ROIとする案は新しいtarget／参照定義であり、無断でGT膨張／BBox／包絡線へ変更しない。

**【未決】**：予測点からROIへの生成法（直接投影／raster化／包絡等）、参照断面・元画像座標との対応、教師ignoreと欠測領域、距離／面積の尺度、許容余白・被覆不足・遠隔FP、point AP/DiceとROI指標の主副役割・採否。初回比較では同じROI変換を全9条件へ固定し、model別に後処理を選び直さない第一案。ROI変換の追加実装・後段輪郭抽出の開始は今回許可されていない。新しい集計が必要なら目的・範囲を事前に明示し承認範囲内で後続計画とする。

**【文書状態】**：ユーザー説明と評価上の含意を本節・M-054へ記録。既確定model出力／SegHead維持の再確認であり、未決評価の自動採用や新しいmodel仕様確定ではないためPolicy内容変更なし。v1.29の確定Policyを参照コピーとして保存。Weighted CE／初回9条件／固定seed42/100/200／27run維持。Synced sources変更なし、研究コード・test・forward・GPU・学習・private読取り・新集計なし。Step5継続、Step6未着手。

### 8.19 ③評価・選択規則の総整理と④採否基準への接続（2026-10-12、v1.32、提案未採用）

**【依頼・資料】**：ユーザーはチャット履歴・文書追記から③の判断を再整理し、決定後④へ進みStep5を完了する順序を指定。§8.15〜18と現行Policyを照合。Docs ZIPの全エントリ名を先に再列挙し、`docs/stage5/s5-17/stage5_s5_17_summary_report.md`の評価器／定義／使用契約・限界の必要箇所を再確認。保存予測／H5／JSON等は読んでいない。

**【既確定】**：Stage5の目標は大腿骨断面を覆うROI候補、精密輪郭処理はStage6以降の構想。Head N×2／確率mean集約／CE維持。固定validation・internal_test封印、全9条件・同seed42/100/200、20epoch、毎epoch保存／validation記録、固定5/10/20と補助best別表。AP/Dice正式役割や数値gateは未採用。

**【③と④の境界】**：③は何を・どの対象／単位／時点で測り、どう集計・checkpoint選択・順位表示するか。④はどれだけ改善すれば採用か、どれだけ悪化を許すか、C1/C2同程度時の採否、失敗／不確実性の結論を決める。Checkpoint bestの選択とarchitecture採用は別。③で順位を作っても④のgate前に勝者を採用しない。

| ③判断ID | 決める内容 | 第一推奨・未採用 |
| --- | --- | --- |
| C3-1 評価スコープ・ROIの扱い | 新しいdenseROI生成／参照mask評価をS5-19へ含めるか、既存point出力＋既存領域診断で初回を行うか | 初回は元point AP/P/R/DiceとS5-17のframe存在・instance検出・FP空間分類・2D幾何を併用。新BBox／膨張／包絡maskを追加せず、密ROI Dice・輪郭抽出成功の検証は別計画。点一致は代理診断と明示し、最終ROIの完成を主張しない。DenseROIを必須と選ぶなら生成・参照・座標・ignore・sampling supportの定義を③で完了する |
| C3-2 指標の役割 | AP、Dice、P/R、TP0等の主／補助・joint使用 | 非補間pooled APをscore識別の比較軸、positive hard DiceとP/Rを予測集合品質の必須併記、TP0・frame/instance/FP空間・2D幾何を目的整合診断。AP単独採用／Dice=F1二重投票なし。何を必須gateにするかは④ |
| C3-3 評価supportと二値化 | 集約前後、元point重複、class weight、GT ignore、threshold | 既存確率mean集約後に教師有効元pointを1回計数。Class weightなし、ignoreは除外しbackgroundへ置換なし。二値予測は既存argmax・同値background（p_femur>0.5）。Threshold探索を追加しない |
| C3-4 集計単位・empty | Pooled／動画macro／中央値／frame診断、指標別未定義 | AP/P/R/Diceのpooledと動画別値を保持、定義済み動画macro／中央値と件数を表示。APはGT陽性なしならnull、DiceはGTまたはPredに陽性があれば式どおり（重なり0は0）、両方空ならnull。Precisionは予測陽性0ならnull、RecallはGT陽性0ならnull。Negative-onlyはFP診断へ残し、全ignore／取得失敗は別区分。Macro Diceをmacro P/Rから再計算しない |
| C3-5 FPR動作点 | 目標FPR・threshold/tie・補間・解釈 | Recall@FPR1/5/10%併記。FPR≤目標の達成可能点で最大recall、tie scoreはまとめ、線形補間なし。ROCのscore≥tで定義し、固定argmaxとは別。目標・実FPR・thresholdを記録。Validation上の診断で、配備用thresholdではない。Positive/negative不足なら未定義 |
| C3-6 時点と順位集約 | 5/10/20、epoch20 primary、時点平均の役割 | 全固定時点を同seed比較し、3時点×3seedのpooled AP等平均Qを順位表示用候補として使用。Dice/P/R/領域診断も各時点と3seedを併記。Qは早期と終期を等重みにした指標で、epoch20単独primaryが代替。Qだけで採用せず④のguardと組み合わせる。旧AP単独選択案を確定として復活させない |
| C3-7 補助best・引渡しcheckpoint | Best指標・同値・欠測・seed／checkpoint選別 | 各runの1〜20epoch pooled AP最大、完全同値は最早、評価欠測/非有限でloss等へfallbackなし。補助bestで固定時点判定を上書きしない。後続評価候補は選ばれたarchitectureの3seed分を保持しbest seedを選ばない。どのepochをStage6等へ渡すかは用途に合わせ固定契約を別決定し、production化は別判断 |
| C3-8 Seed／動画paired比較 | 差の計算、ばらつき、統計単位 | 同seed同epochのC1/C2対C0、同位置C2-k対C1-kを比較。3seed平均・標本SD・範囲・全値。動画別はseed平均paired差の中央値／分布／勝敗とseed別差。54動画扱い・seed ensembleなし。同一検査内の複数動画を独立患者と呼ばない。初回は記述的比較を基本、formal検定／CIを要求するなら手法と多重比較を事前固定 |
| C3-9 領域・不一致・過学習の診断対象 | 既存S5-17範囲、M層別、曲線、disagreement統計 | S5-17 P0由来診断を基本とし、component定義やGT/予測matching・定数と件数を維持。P1〜3を各armで選び直さない。M=1／M≥2層別、GT陽性frame欠落、TP0、FP空間分類、元pointのwindow予測不一致、train/validation曲線を提示。既存sanity3はin-sampleでtrain_core全体の代表とは言わない。新しい統計の式・supportは仕様のみ決め、追加実装はStep6 |
| C3-10 欠測・失敗の表示 | 正当未定義、run失敗、比較成立条件 | 未定義をnull＋件数、run失敗を別状態。0埋め・失敗seed置換なし。必須固定checkpoint/seedが欠けたら完全比較として採用せず、途中結果は記述に限定。同seed再実行は技術原因と変更来歴を記録し性能都合の再試行をしない。具体停止gate／許可範囲は④／Step6で固定 |
| C3-11 選択結果の提示 | 順位・paired表・多重選択・後続 | Gate前の全9条件結果とQ順位、同位置4組、全8context対C0を提示。平均の最高値だけで採用せず、④で改善／非悪化／同程度の規則を適用後に候補を選ぶ。Validationによる方式・位置・epoch選択を開発上の選択と明示し、独立test性能と呼ばない |

**【C3-1の根拠・留保】**：S5-17全体報告§3／§5／§8では既存評価器のframe存在／instance検出／FP空間分類／2D幾何を確認できる。Instanceはlocal4px連結・5点以上の条件があるため、単に1点陽性があればframe成功とする定義とは別。保持被覆率は点数に依存し、BBoxと点GTの矩形も同じtargetでないとの留保を保持。既存評価器が任意のdenseROI DiceやStage6輪郭成功を測るとは扱わない。新runへの来歴・集約parityやS5-19適合はStep6の対象で、今回は実測なし。

**【③で閉じる必要がある事項】**：指標名称／式／support／分母・空集合、threshold、pooled/動画/frame/seed重み、固定時点／Qの有無、補助best、比較表、領域評価のスコープ。C3-9の新規disagreementを必須とする場合は、point vote数≥2を対象とし、その点のwindow間確率range／二値label不一致をGT別に集計する案を定義してから採用する。全点を0埋めして不一致率を薄めない。P0の定数と評価算出interfaceはStep6でparity計画を定める。

**【④へ移す判断】**：最小AP／Dice／Recall改善幅、許容AP／Dice／Recall悪化、TP0／frame欠落／遠隔FP／geometry非悪化、必要epoch／seed数と動画改善の広がり、C1/C2実質同程度幅とcost tie-break、過学習開始min_delta／連続epoch数・許容早期化、全崩壊停止・未完走の採否、判定不能／context不採用時の扱い。S5-18の数値を自動転用しない。Gate未達ならC0を保持する第一案を④で判断。

**【Step5完了条件】**：③の評価・選択契約と④の数値・採否表をユーザーが確定し、共通学習／初期化／27run契約との整合、未定義／失敗分岐、後続への引渡し範囲を照合できた時点でStep5を完了とする。ROIの密mask評価を今回必須にするなら未定義の生成・参照規則を単にStage6へ送って完了としない。実装方法・parity/synthetic/VRAMの計画はStep6で具体化するが、評価の意味・分母・数値採否を未決のまま渡さない。

**【今回の文書状態】**：C3-1〜11は再整理した未採用案、Policy内容変更なし。過去のE-1〜11／AP単独Q候補は履歴として保持し、本節を現行議論の入口とする。Synced sources変更なし、研究コード・test・forward・GPU・学習・private読取り・新評価／集計／検定なし。Step5継続、Step6未着手。

### 8.20 ③評価選択11項目と条件数値の採用（2026-10-12、v1.33、確定判断）

**【採用経緯】**：ユーザーはまず「③については11項目全て推奨案を採用、文書更新前に条件数値化も行う」と指示した。続いて「推奨する数値案で確定し、先の11項目とともに③を決定。④に移る前に文書更新」と指示した。C3-1〜11とチャットで提示した7区分の数値案を採用し、Policyを現行確定事項だけの全文として更新する。旧候補・根拠・変更経緯は保持する。

**【評価の確定範囲】**：新ROI生成は初回へ追加せず既存point output＋S5-17 P0領域診断。非補間APをscore識別の比較軸、hard DiceとP/Rを必須併記、TP0・frame存在／instance／FP空間分類・2D幾何・M層別・不一致・曲線を提示。教師有効元point1回計数、class weightなし、ignore除外、既存argmax／tie background。ROCのrecall@FPR1/5/10%は達成可能点・tie group・補間なし。Pooled／動画値と定義件数を記録、nullと0・run失敗を分離。密ROI maskや後段輪郭成功を検証したとしない。Point Dice=同support positive F1を独立二重証拠に数えない。

**【集約・選択の確定範囲】**：固定5/10/20、同seed42/100/200を比較。Epoch比較は3seed平均差、動画pairedは同epochのseed平均差。Qは3epoch×3seedのpooled AP等平均。各run bestは1〜20epochのAP最大／完全同値最早、全20AP有限・評価完備、fallbackなし。主固定判定を上書きせず最高seed選別／ensembleなし。候補選定後は各seedの補助best3組を後続へ保持。必須固定結果は各条件9組、欠測は完全採用判定不可。標本SD／範囲／全値とpaired表を提示し、独立54動画・独立患者・有意差と解釈しない。

| 数値区分 | 採用値／規則 |
| --- | --- |
| 改善epoch | Mean ΔAP≥+0.005、FPR3水準中2以上でmean Δrecall≥+0.01、動画seed平均ΔAP中央値>0・過半数勝ち、3seed中2以上でAP差>0をすべて満たす |
| 必要時点／floor | 3固定epoch中2以上が改善。残りepoch mean ΔAP≥−0.005、各seedの3固定epoch平均ΔAPも≥−0.005 |
| Dice／point Recall | 各固定epochでpooled hard Dice、共通集合video macro hard Dice、固定point Recallの3seed平均差がそれぞれ≥−0.01。Point Precisionは必須報告・単独拒否条件なし |
| TP0 | 各固定epochで3seed平均の増加なし、各seed増加は最大1動画。GT陽性動画が対象、分母明示 |
| Frame／遠隔FP／geometry | Frame presence P/Rの平均差≥−0.02、遠隔FP平均数≤C0平均数×1.05（C0=0なら0）、P0動画別絶対相対誤差中央値の増加mean≤0.05。全固定epochに適用 |
| 必須geometryの欠落 | C0で定義できたものが候補で未定義なら非悪化を通過させない。両者未定義は0置換せず判定不能 |
| Window不一致 | 2window以上の元point、確率max−min、陽性/陰性混在点割合、GT別・動画別平均／中央値／対象数。M1／M≥2層別。単独点を0埋めしない、単独採用gateにしない |
| 持続的validation退化 | 過去最高APより0.005以上低い状態が3epoch連続、開始はその最初。候補がC0より3epoch以上早い場合は採用保留して理由確認。未観測を仮のepochで埋めず、機序の証明なし |
| C1/C2同程度 | Q差<0.0025。C2優先は最良採用可能C1対ΔQ≥+0.0025、2固定epoch以上mean ΔAP>0、2seed以上期間平均ΔAP>0、C1対でも同非悪化条件通過。小差はC1優先 |
| 同方式tie | 同程度なら追加parameter少、なお同順位なら事前固定の条件番号順。異位置C1/C2比較は方式＋位置の統合比較 |
| 完走／引渡し／結論 | 通常性能変動ではarm別early stoppingなし20epoch共通。各条件必須固定9組、丸め前数値で判定、各seed補助best3組保持。Gate未達ならC0、未完走／必須未定義は効果なしと区別し判定不能 |

**【数値の理由・根拠】**：S5-18管理書§7.2と全体報告§5〜6を再確認し、AP+0.005・recall+1pt・2固定epoch・動画過半数・frame P/R−2pt・geometry+0.05を参考に今回再提案しユーザー採用を得た。自動継承ではない。既存CE AP約0.043〜0.056で+0.005は約9〜12%の相対差だが、新C0の性能は未知。Dice/point Recall−0.01、遠隔FP5%、TP0 seed平均非増・個別+1、退化0.005/3epoch/3epoch早期化、同程度0.0025は今回の運用仮定で実測から最適化した値ではない。3seed方向・floorを追加し、一つの良いrunだけで採用しない。ROI余白を精密GT一致と同一視せずPoint Precision単独拒否を避け、Dice／frame Precision／遠隔FPのguardと併読する。統計的有意性／臨床許容値を保証しない。

**【④へ進む意味】**：チャットの数値案は実質的に採否gateの値も含む。ユーザーはこれらを③として採用したため、Policyでは値を確定扱いとし、④で再度未決に戻さない。④は最終判定の順序・保留・判定不能・方式tieを閉じる確認とする。採用可能C1不在時、退化開始がseedで異なる／片側未観測時、共通評価可能集合と必須指標欠測、同程度群とtieの非推移性等は案の値だけでは一意に決まらないため、Policy §6.6に最終確認範囲として明示する。都合のよい新閾値や判定例外を自動追加しない。

**【更新結果・進捗】**：Policy §6.2〜6.5へ確定評価・数値を全文記載し、§3.5・§6・§8の旧未決表記を現行契約へ接続。§8.1の現在状態も更新。旧§8.16〜19の提案・未採用は当時の履歴として残す。Step5は④最終確認まで進行中、Step6未着手。Synced sourcesは変更せずoutputs新版本として保存。研究コード・test・forward・GPU・学習・private読取り・新評価・集計・検定なし。

### 8.21 ④採否基準6項目の採用（2026-10-12、v1.34、確定判断）

**【ユーザー決定】**：「6項目全てで、推奨案を採用します。文書を更新してください。」に基づき直前の④-1〜6を全採用。③の閾値は変更せず、以下の判定手順・例外をPolicy §6.6の現行仕様へ反映する。

| 採用項目 | 確定処理と理由 |
| --- | --- |
| ④-1 順序・状態 | 評価成立→非悪化→改善→退化確認→構成選択。採用候補／不採用／保留／判定不能を分離。Qで非悪化違反を相殺しない |
| ④-2 結果・未定義 | 全27runの必要結果が揃ってから正式順位／選択。途中pairedは記述可。GT陽性動画等の共通集合と定義数を固定し、都合のよい除外なし。幾何片側欠落は非悪化不可、両側必須未定義は判定不能。Nullと失敗を別に記録 |
| ④-3 退化例外 | 同seedで両側観測なら候補が3epoch以上早ければ保留、両側未観測／C0のみ観測は保留発動なし、候補のみ観測は確認対象として保留。1seedでも該当なら候補保留、仮epochへ置換・平均で隠す処理なし |
| ④-4 C1不在 | C1採用候補がなくても、C0への全条件と退化確認を通過したC2を選択可能。存在しないC1への追加効果は要求せず、同位置4組は採否にかかわらず報告 |
| ④-5 同程度選択 | 方式ごとにQ_maxを求めQ_max−Q<0.0025の集合、追加parameter最少、同数なら条件番号昇順。Pairwise近さの連鎖で範囲を広げない。C1/C2代表に既確定追加効果／非悪化を適用。Runtime/VRAMで事後tie規則変更なし |
| ④-6 結論・再実行 | 評価完備で候補なしならC0保持・基準未達、欠測は判定不能、保留解消前にそれを含む最終選択を確定しない。候補決定後は各seed補助best3組保持。技術失敗再実行は同seed同条件原則・原因来歴記録、成績都合の再実行なし、共通処理修正は影響範囲再確認 |

**【記録の意味】**：③の数値だけでは定まらなかった未観測退化・seed統合・C1不在・同程度群の非推移性・全27run成立を閉じるための設計判断。モデル性能の新しい結果ではない。保留の解除には記録した理由の確認が必要で、実験結果を見た閾値・seed・epochの再選択を許容しない。技術修正／再実行の具体的実装と運用はStep6計画・後続実行管理で確定仕様を保つ。

### 8.22 Step5の最終文書整合確認・完了（2026-10-12、v1.34）

**【確認対象】**：現行Policy全文と管理書の採用記録§8.8／8.10／8.12／8.13／8.15／8.20／8.21を照合。チャットで採用された①loss／更新境界、②Batch／学習／予算／初期化、③評価選択／数値、④採否順序／例外が現行Policyで接続されていることを確認した。研究model・評価器を実行した検証ではなく、仕様書の論理照合である。

| 照合 | 確認結果 |
| --- | --- |
| 実験枠・出力・目的 | C0＋C1-1〜4＋C2-1〜4＝9条件、27run。SA3→FP1を保持。N×2 head／確率mean／CE維持、ROI候補目的と精密点一致・密mask／後段成功を区別 |
| 学習・loss・初期値 | B1動画/K2、16/8/tail、全window損失和A、10更新境界、固定AdamW等、共通GN初期artifact、I-1〜7、seed42/100/200×20epochが共通。数値計画とGPU成立性を区別 |
| 評価・support | GT有効元point1回、class weightなし、ignore除外、AP非補間、hard Dice=positive F1、null／0／失敗、FPR動作点とargmax、pooled／video／seed／epoch重みを分離 |
| 時点・改善・非悪化 | 固定5/10/20、Q9項平均、同seed差、③の改善・floor・Dice/Recall/TP0/frame/遠隔FP/geometry数値を保持。補助bestは主判定を上書きしない |
| 選択・例外 | Gate順序と4状態、1seed退化保留／未観測4分岐、全27run成立、C1不在、Q_max固定集合とparameter/番号tie、C2追加効果・3seedbest保持が接続 |
| 履歴・作業境界 | Policyに変更履歴なし、管理書へ採用理由と§10／13履歴追記。Sources変更なし。実装・test・forward・GPU・学習・private読取り・新集計・検定なし |

**【完了判断】**：Step5の比較仕様／評価／採否の主要未決事項はユーザー採用と本照合で解消したため、実装前仕様策定としてStep5を完了に更新する。評価・採否を実データで実施した完了ではない。実験結果・性能・VRAMの保証はしない。§3チェック・§8.1現在状態と冒頭案内を更新し、旧進行中／未決の提案記録は当時の履歴として保持する。

**【Step6引継ぎ】**：Feature adapter／実在mask／取得と後段再開、video Dataset/samplerとgroup正規化／graph等価分割、Config無効module／state／初期値RNG・load／save、predict_videoと既存集約、評価・採否state／来歴、parity／synthetic／gradient計画、full-gradientのVRAM／recompute／時間・保存予算・将来preflightと実施順を具体化する。評価の意味・分母・数値採否は実装判断で変更しない。B正規化・自己除外・Config ablationは後続独立実験で初回へ追加しない。Step6は今回まだ着手せず、最終総括reportはStep6整理後に作成予定。

## 9. Step 6：実装境界・parity / synthetic test・資源検証計画【結果記録欄】

### 9.1 記録メタ情報

| 項目 | 記入欄 |
| --- | --- |
| 状態 | **2026-10-13着手、2026-10-18仕様策定として完了**。採用・補正・再監査・総括report/実装引継ぎ作成を§9.40で確認。実装と検証・正式学習は後続 |
| 着手日／完了日 | `2026-10-13（JST）` / `未完了` |
| 記録者・記録日時 | S5-19-0調査チャット／2026-10-13（JST） |
| 前提にした構造・コード版 | Step5完了Policy、§4のPointNeXt-S静的監査、初回9条件・27run。現在の実機コード／runtime差分は未確認 |
| 見積りと実測の区別 | 既採用parameter/MAC理論式を継承。VRAM／runtime／parityは未実測 |
| 実行に別途承認が必要な事項 | 実装変更、新規テスト／forward／benchmark、GPU preflight・学習・再推論、private H5／checkpoint等読取り、新規データ集計。今回は仕様と将来検証計画のみ |

### 9.2 予定する実装境界（本段階では変更しない）

```text
PointNeXt-specific feature adapter
  → backbone-independent tokenizer / context / fusion
  → video-unit Dataset / sampler / trainer
  → predict_video()への接続
  → evaluation / aggregation / provenance / comparison
```

### 9.3 設計すべき検証項目

- `context=none`と既存pipelineのpoint correspondence・window構成・final labelの完全一致。
- 固定`atol/rtol`によるlogit/probability parityと、集約出力・来歴の一致。
- variable window count、padding token追加への不変性、動画間feature混入防止。
- full-gradient時の**全windowに対するgradient flow**、初期fusionのidentity性。
- checkpoint save/load、S3DIS partial-transfer key維持、旧学習結果との互換性。
- CPU synthetic testのケース設計、実装後に実行する各検証の合格基準。

### 9.4 資源見積りと将来のpreflight（今回は実行禁止）

- 変数：window数`M`、点数`N`、特徴次元`D`、token次元`d`、parameter数、attentionの`O(M²d)`、token memory、point activations、full-gradient時の保持量。
- **token間attentionより、多windowのPointNeXt activation保持が支配的な可能性**を吟味する。train_coreの平均4.38 windowから最大window数を推定しない。
- small／median／maximum window-count videoでの**将来の**VRAM peak・forward/backward時間・OOM・recompute効果の測定計画を提案する。
- GPU不足時はまずgradientを維持したactivation checkpoint/recomputeを検討。stop-gradientの2-pass/cachingを無断で同じ条件として採用しない。

| 候補 | 追加parameter推定 | 時間計算量の推定 | activation/VRAM推定 | 前提・不確実性 |
| --- | --- | --- | --- | --- |
| C0 | 未記入 | 未記入 | 未記入 | 未記入 |
| C1 | 未記入 | 未記入 | 未記入 | 未記入 |
| C2 | 未記入 | 未記入 | 未記入 | 未記入 |

**実装順序、test matrix、合格基準、推奨preflightと停止条件（実行は別途承認）**：`[未記入]`

### 9.5 Step6の判断事項と検討順（2026-10-13、v1.35、未採用案）

**【ユーザー指示・範囲】**：「Step6に着手します：判断事項を教えてください。」に基づき、実装前仕様・将来の検証／資源計画の策定へ着手。Step5のarchitecture・学習・評価／採否の数値は再選択せず保持する。Step6への着手は現在のコード実装・テスト・GPU・privateアクセス禁止の解除ではない。

| 判断区分 | 決める具体事項 | 第一推奨・未採用 |
| --- | --- | --- |
| S6-1 実装構成・interface | Feature取得／fusion後再開、module所有、window/video metadata、stage存在mask、元point/skip対応、C0経路、backbone交換境界 | 既存`pointnext.*`の所有／key階層を保持し、PointNeXt固有adapterに取得・再開を閉じ込める。Tokenizer/context/fusionと動画単位管理・集約は共通部分へ分離。特徴・座標・実在mask・window/video識別・再開に必要なstateを明示。OpenPoints本体変更や二重module登録を初回第一案としない。具体API名／shape／例外は次の議論 |
| S6-2 Config・初期値・保存 | 9条件のpreset、幅/head整除、r/n/f切替、有効module、無効key、requested/active config、初期state共有、seed派生、load/save/resume | 事前固定preset＋明示検証、黙った補正なし。初期artifactの既存部分は厳密load、新規keyを限定管理。Module別RNG／共通初期tensorとsampler RNGを分離。Resumeは同じ有効構造・学習設定を原則。無効module生成／保存・optimizer登録と互換規則、manifest項目は具体化待ち |
| S6-3 動画graph・loss更新実装 | B1/K2の実装、全windowgraph、分母取得、分割backward、point padding回避、epoch端数／Z0／clip／counter、eval入口 | 同一動画全非空windowでgraph維持し、video間にcontextを混ぜない。2動画groupのΣS/ΣZを保ち、parameterをgroup内固定した等価なvideo単位backwardを第一候補。1動画のbackward後にgraph解放可能な設計を検討、成立性は未確認。CPU先読み等の分母取得・device/dtype/順序・RNG・parityを定義。Detach/cacheへ自動変更なし |
| S6-4 将来検証matrix・合格数値 | C0旧forward/infer parity、zero-init、更新前後gradient、動画分離／token padding、M0/M1、shape/map、state/config/resume、loss等価性・採否分岐 | 決定的なindex／map／labelは完全一致、浮動小数logit/probability/gradientは対象dtype別にatol/rtol／norm誤差等を事前固定。CPU合成→承認後GPU合成→限定private実機の順の計画。C0旧trainingと新video samplingは同一update契約でないため全学習過程一致を要求しない。初回context勾配0とW2更新後を分ける。M1等ではQ/Kの非ゼロ勾配を無条件要求しない |
| S6-5 VRAM／時間／保存・将来preflight | 最大規模の扱い、device/runtime情報、活性保持・dtype・recompute、memory余裕、時間計画、停止、27run＋検証/評価/再実行費 | 理論parameter/MACと実測を分離。Backbone graph保持を重点に小／中／最大規模の将来計測を計画し、平均window数から最大を推定しない。まず勾配を保つcheckpoint/recomputeと等価性を検討。B/K/window/precision/seed/9条件をOOMで黙って変更しない。選定に必要な点数/window数等の新集計は別途範囲を定める。GPU情報・許容memory余裕・計測上限は後続判断 |
| S6-5（v1.61追記） | M-1による時間予算 | R-3の2回目では、checkpointありの時間はなしの約2倍だった。報告書§33.5の「27 runで学習だけ約11日」は、合成点群Lのwindowあたり時間を630 windowへ外挿した暫定の概算であり、確定したスケジュールではない。実データの規模分布と、許可された実測で得る学習・validation・保存・I/O・起動・再実行の時間を反映して見積もり直す。必要なrun数が増えたときも見積もりを更新し、M-3の検討要否を判断する | （§9.30） |
| S6-6 実装・検証・27run順序／報告 | 改修順序、検証からpreflightへ進むgate、全9条件／3seedの実施順・共通修正扱い、中断／resume、成果物・報告・承認境界 | Adapter＋C0→共通token/fusion＋C1→C2/config→trainer/infer/eval/来歴を依存順で具体化。各段の将来検証gateを定義し、全9条件の共通契約を固定してから学習へ。成績による追加runや候補削減なし。技術修正の影響・同seed再実行を記録。総括reportへ仕様／未実測／禁止境界／資源計画を渡す |

**【最初の議論】**：S6-1の構成・責務・feature取得／再開interfaceを先に決め、S6-2とS6-3へ進む。Interfaceを定めてから検証matrixと許容誤差を具体化し、資源／実施順計画へ接続する。API・dtype・数値許容差・memory余裕・実施順は今回自動確定しない。

**【特に維持する比較境界】**：C0は新規video-unit学習対照でS5-18 run代用なし、mean probability集約／point対応を維持。Feature existence maskとGT validityを分離。C1/C2-4はSA3 token→FP1 fusion。Config全offでもC2=MHAでC0ではない。初期fusion identityと独立学習後一致を分離。評価は新denseROI生成を加えず既存point＋P0診断。Full-gradient・27run・採否数値を実装都合で変更しない。

**【完了条件】**：上記6区分の主要interface・Config/state・loss/graph契約、将来検証matrixと事前合格基準、資源測定計画／不足時分岐、実施順と実行gate、成果物／総括reportを確定仕様と整合させて提示できること。Step6の計画完了はテスト合格・GPU成立・実装／学習の許可を意味しない。今回は着手のみ、進行中。新方針採用がないためPolicy本文は更新せず、調査管理書に進捗／候補・M-059を記録する。

### 9.6 Weight-shared backboneの全window投入方法（2026-10-13、v1.36、考察・未採用）

**【ユーザー依頼】**：S6-1の実装構成として動画全windowをbatch並列処理する理想とmemory懸念を提示し、文書読取りからshared backboneの動かし方を考察するよう依頼。概算が難しければ実装チャットへ簡単な調査依頼も可能との追記。今回は§4.8〜4.9・§9.5・確定Policyのpadding-free／B1動画/K2／full-gradientを照合し公開torch仕様を静的確認した。調査依頼の可能性は記録し、宛先や実行範囲を未指定のまま他チャットへ送信しない。

**【3つの数を区別】**：B_v=1は動画Batch、M_vは動画内全非空window数、b_wはbackbone一回の呼出しで処理する内部window数。K=2はoptimizerまで蓄積する訪問動画Batch数。M/b_wを変えてもvideo単位のloss／contextとupdate境界を変更しない。Weight-sharingは同じ1つのPointNeXt-S parameter/moduleを全windowへ適用すること。一括でも逐次でもparameterとoptimizer stateはwindow数分コピーしない。別backbone clone、点方向concatして全windowを1点群として処理する方法は初回仕様と違う。

| 方法 | 利点 | Memory／整合上の制約 |
| --- | --- | --- |
| 全M windowを一括 | 大きなtensor処理でGPU利用効率が向上し得る | 通常tensorは同Nが必要。可変Nをpaddingすると既存FPS/Ball Query/GNがpadding点を処理し、loss/token maskだけでは影響を除けない。Full-gradient保存と一括workspaceが増え、収まるか未確認 |
| b_w個の小group | 並列効率と一時workspaceの折衷 | 異Nのpadding問題は同じ。通常autogradの保存activationはgroupをまたいで累積し、b_wだけのmemoryで終わらない |
| 1windowずつ | 既採用padding-free経路を維持し、window別shapeと中間adapterを扱いやすい | 一時workspaceを限定するが全windowのgraph保存は累積。Python／kernel起動のoverheadやGPU利用効率の不利があり得る、実測なし |
| 逐次＋activation checkpoint | 必要な境界tensorを保持し、内部をbackward時に再計算して勾配を維持するmemory/compute交換 | Custom ops・nested state・RNG／再計算一致、入力/output/skipの残存量を検証する必要。単一window相当VRAMを保証しない |

**【Paddingの監査根拠】**：§4.9.3で既存collateの0 padding／teacher-derived valid_maskと、backboneへpos/xのみ渡し存在maskを使わない経路を確認。FPS・Ball Query・GN内部ではpaddingの除外が保証されない。Token maskとloss ignoreを加えても前段特徴の変化を元に戻せない。Mask-aware化／固定Nへのsampling／ragged backboneへの変更は別実装・比較要因であり、初回へ自動追加しない。

**【Full-gradientの概算構造】**：パラメータ・勾配・optimizer state等の共通固定memoryをP、window wのbackward用保存をA_w、一時workspaceをW、一括context/fusion関連保存をCとした概念式は、checkpointなし逐次で概ね `P+Σ_w A_w+max_w W_w+C`、一括で `P+Σ_w A_w+W_batch+C`（paddingすればAも増え得る）。厳密なallocator peakやkernel storageの式ではない。逐次化が減らすのは主に一時領域で、graph保持総量とは別。Checkpoint時も入力・取得feature・skip等の境界tensorは残る。Point数/window数・runtime・custom kernel・adapter境界が未確定なので現時点でGBや速度を断定しない。

**【動作の第一案】**：1つのbackboneと既存headを共有し、動画のwindowリストを受け取る。各windowで取得／融合地点まで実行し、source tokenとfusion target・後段再開stateをgraph付きで保持。全windowのtokenが揃った時点で動画内C1/C2 contextを一度計算。各windowへfusionし後段decoder／headを再開、動画の全loss和からbackwardする。位置1はDecoder最終、位置2はSA4、位置3はFP1まで、位置4はSA3でsource token取得してSA4→FP1まで進めtargetを保持する。位置4のsource/target経路をdetachしない。

C0はcontext待合せ不要だが同じvideo/group目的関数と入力順を維持。C1/C2の全tokenが揃う前にwindow別lossで独立更新しない。K=2の別動画はfeature/contextで独立なため、group正規化とparameter固定を保つ勾配等価なvideo backwardなら第1動画graphを解放して第2動画へ進める。動画内のwindow分割と動画間のgraph解放を区別する。分割等価性・分母取得・RNGはS6-3/4で具体化する。

**【将来の並列化】**：同一動画内で実点数Nが完全に同じwindowだけをまとめれば追加point paddingなしのtensor batchが候補になる。GNはsampleごとの統計なのでBNのbatch-stat混合を導入しない。ただしsampling/kernelの結果・点順・数値・乱数順はparity対象。元window順をcontext・point対応へ戻し、全9条件の共通実行契約として事前検証する。Bucketのために点を削減／複製しない。初回はb_w=1を基準にし、b_w=2/4等の候補は将来の合成比較後に判断、今回新数値を採用しない。別stream／multi-GPU並列は初回第一候補にしない。

**【公開一次資料】**：[torch checkpoint公式](https://docs.pytorch.org/docs/2.14/checkpoint.html)は保存activationの代わりにbackward時に再計算する方法を説明し、use_reentrant=Falseを推奨。これを候補とし、runtime版とCustom ops／RNG／stage state／backward一致を検証計画へ含める。直接no_gradでtokenを作ってdetachする方式とは別。[GroupNorm公式](https://docs.pytorch.org/docs/2.14/generated/torch.nn.GroupNorm.html)はsample group統計・train/eval input統計を確認。Batch並列の速度優位や今回のcheckpoint可用性は公式から保証しない。

**【追加調査案】**：1window逐次の基準構成は静的監査で推奨できるが、memory成立性の確定には実装側の情報が必要。まず公開コード／既存許可文書だけで①GPU/torch/CUDA/OpenPoints版の文書情報、②stageごとの保存state、③既存window点数情報の有無、④custom op checkpoint適合性の静的論点、⑤将来のb_w1／同N group／checkpoint比較計画を調査する依頼案を用意した。情報がなければ不足として報告し、H5/checkpoint/GPU状態・新集計／forwardを勝手に読取り／実行しない。実測が必要なら次の調査として対象／規模／禁止境界を明示して別判断する。依頼案は同じ出力先の`stage5_s5_19_0_shared_backbone_static_inquiry.md`、未送信。

**【現在の結論】**：単一shared backbone＋padding-free逐次＋全動画contextを基準に、memoryの主対策は勾配を保つcheckpoint/recompute、並列化はpaddingなし・parity成立時の最適化として検討する。Config/APIへの具体反映は未採用。Policy設計本文変更なし、研究実装・test・forward・GPU・学習・private読取り・新集計なし。

### 9.7 逐次shared backboneを基準とする採用（2026-10-13、v1.37、確定判断）

**【ユーザー決定】**：「逐次処理を基準とするこの推奨案を採用します」に基づき、単一weight-shared PointNeXt-S／Headを全windowへ再利用し、内部window Batch b_w=1でpadding-free逐次処理、各取得／融合地点のstateとgraphを保持、全動画token完成後にcontext、各window fusion／後段再開という基準を採用。動画Batch B_v1／K2・full-gradient・全9条件／27runは維持。

**【解釈】**：重み共有と全M window同時投入は別。逐次でも保存activationは累積する。Checkpoint/recomputeと同N並列は検討するが、具体方式・Config・有効化は今回一括確定しない。Runtime/VRAMやparityの実測なし。SA3 source→FP1 targetを保持し、modelコピー／点方向concat／detach／固定N resamplingを基準に追加しない。Policyは現行確定事項で全文更新、進捗をStep6進行中へ反映する。

### 9.8 現行コードの異なる点数windowのBatch化（2026-10-13、v1.37、静的確認）

**【読取り手順・対象版】**：`sources/S5-19-0_shareFiles_2610091552.zip`内の対象名／階層を先に確認し、Dataset・collate・PointNeXt wrapper・train loader・launcherの選定ソースだけを静的に読んだ。実機最新版の差分確認ではなく共有snapshotの再確認。H5読取りを含む関数の本文は読んだが関数を呼び出していない。Import・test・model forwardなし。

| 場所 | 確認内容 |
| --- | --- |
| Dataset `_build_sample_index`：265〜302行付近 | Overlapでは各動画の各非空windowを独立sampleへ展開。現行DataLoaderのBatch数はwindow数であり、同動画全windowの集合ではない |
| `train_stage5.py`：360〜364行 | Overlap datasetはnum_points=Noneとして生成し、window点数を一律8192へ揃える指定ではない |
| `train_stage5.py`：391〜399行 | Overlapでは`pad_point_window_collate`を使用。通常のDataLoader batch_sizeでsampleをまとめ、drop_last=False。Trainはshuffle=True、同video group制約はこのloader定義にはない |
| `collate.py`：26〜55行 | Batch内max_pointsを求め、各sampleをそこまでpaddingしてstack。Points/features0、labels/frame_order/point_indices−1、valid_maskFalse。実点数はnum_pointsへ保存 |
| `pointnext_s_segmentor.py`：167〜205行 | `[B,N,3]`と`[B,N,C]`を受け、OpenPointsへposとxのみ渡す。Valid_mask／num_points／point_indicesによるwindowの切出し／存在mask伝達はしない。出力は`[B,N,2]` |
| `train_stage5.sh`：288〜292行 | BATCH_SIZE≠1を拒否し、padding-free baselineを要求。S5-18固定launcherも既存監査どおりphysical1window／蓄積8 |

**【仮想例】**：N=10,000/12,000/8,000の3windowなら、generic collateはpoints `[3,12000,3]`・features `[3,12000,C]`へstackし、実点数`[10000,12000,8000]`を保存。2,000/0/4,000点がpaddingで合計6,000の追加枠。実データ値ではない。B1ではmax_pointsがそのwindowの実Nなので、collate関数を通っても点数差による追加paddingは0。

**【Maskの役割】**：Padding labels−1／valid_maskFalseはloss対象から除くための情報で、Backbone内部が無効点を処理しない保証ではない。Valid_maskには実在するignore点も含まれるため、point存在maskへ流用しない。Num_pointsは実点数の保持・集計等に使えるが、現行wrapperはそれでforwardをN_wに切り詰めない。GT由来maskを使ったpadding-aware化を本確認で採用しない。

**【現行とS5-19を区別】**：現行generic collateは異N windowの0 paddingを実装する一方、承認済みPointNeXt学習経路はB1で追加paddingを回避する。S5-19の採用済みB1は「1動画」であり内部b_w1の各windowforwardとは別。既存loaderのbatch_sizeをそのまま動画数と読み替えず、video grouping interfaceとwindow実N保持を実装計画で定義する。同点数window並列はgeneric padding方式の継承ではなく、将来paddingなし条件で別parity確認する最適化候補。

**【参照コピー】**：collateとwrapperの本文を同出力先`references/collate.py.txt`・`references/pointnext_s_segmentor.py.txt`へソース参照用として保存。研究実装コードの編集ではない。今回新しい速度／memory／精度影響は測定していない。Policyへ新padding方式を追加せず、§9.7の逐次基準だけを確定反映した。

### 9.9 PointNeXt公式GitHubの異なる点数のBatch化（2026-10-13、v1.38、公開静的調査）

**【依頼・版】**：ユーザーはPointNeXt-S公式GitHubにも入力点群の異N Batch化があるか調査を依頼。PointNeXtの`.gitmodules`とsegmentation入口からOpenPointsのDataset／collate／crop／モデル入口を追跡。確認対象は公開masterのPointNeXt/OpenPoints、および取得できたOpenPoints固定commit `db31e0d94ede35bc672ef06d1b6e4073a9c269d5`のdataset関連3ファイル。実機申告固定commit `c237b59d1f6ca65d66bb53abed19434a2aa09eee`のdatasetファイルとPointNeXt `b7ec10fd...`のconfigは今回Web取得エラーとなり、同一性を確認していない。過去の7主要modelファイル一致をdatasetファイルの一致へ拡張しない。

| 根拠 | 確認した処理 |
| --- | --- |
| [PointNeXt .gitmodules](https://github.com/guochengqian/PointNeXt/blob/master/.gitmodules) | Dataset/modelライブラリは`guochengqian/openpoints` submodule。親repoだけで完結しない |
| [公式S3DIS config](https://github.com/guochengqian/PointNeXt/blob/master/cfgs/s3dis/default.yaml) | Train voxel_max24000、presampleFalse、val voxel_maxNone／presampleTrue／val_batch_size1。Train batch_size32は確認時の設定値で、論文のbatch8と混同しない |
| [S3DIS Dataset固定版](https://github.com/guochengqian/openpoints/blob/db31e0d94ede35bc672ef06d1b6e4073a9c269d5/dataset/s3dis/s3dis.py) | Variable既定False、trainのgetitemでcrop_pcへvoxel_max／variable／shuffleを渡す。データを同shapeに整えてから返す。独自collate_fnはこのclassにない |
| [crop_pc固定版](https://github.com/guochengqian/openpoints/blob/db31e0d94ede35bc672ef06d1b6e4073a9c269d5/dataset/data_util.py) | Voxel downsample後、N≥voxel_maxならtrainでrandom中心（非trainでN//2）を選び距離順にvoxel_max点へcrop。N不足・variableFalseなら既存indexをrandom choiceで再利用して不足数を埋める。座標だけでなくfeat/labelも同じindexで複製。N=targetでも順序変更あり |
| [DataLoader固定版](https://github.com/guochengqian/openpoints/blob/db31e0d94ede35bc672ef06d1b6e4073a9c269d5/dataset/build.py) | Dataset/configのcollate_fn指定があればそれを使い、なければ標準collate。S3DIS標準構成では固定N sampleをstackする経路。0 paddingや実点数maskをこのloaderが自動導入する処理はない |
| 同build.py concat_collate_fn | Commentはpoint transformer向け。Pos/x/yを点方向にcatして、累積offset`o`と各点のsample index`batch`を返す。可変Nを連結する処理はライブラリ内に存在するが、PointNeXt-S defaultのstackとは別 |
| [PointNeXtEncoder公開master](https://github.com/guochengqian/openpoints/blob/master/models/backbone/pointnext.py) | Forwardはpos/xを取得し、特徴を[B,C,N]へtranspose、SAでp.shape[1]//strideをsampling。Offsets／batch／point-existence maskを使う標準可変N flat経路ではない |
| [BaseSeg／VariableSeg公開master](https://github.com/guochengqian/openpoints/blob/master/models/segmentation/base_seg.py) | BaseSegはencoder→decoder→head。別にVariableSeg／VariableSegHeadを持ち、VariableSegはencoderからbatch情報も受ける。他backbone経路の機能をPointNeXt-Sへ自動適用できるとは扱わない |
| [公式segmentation main](https://github.com/guochengqian/PointNeXt/blob/master/examples/segmentation/main.py) | Dataset builderでtrain/val loaderを構築。Testの通常variableFalse経路では各coord_partへunsqueeze(0)してB1入力を作る。VariableTrue分岐にはoffset/batchを用意する別経路あり |

**【結論】**：異なる元点数を通常PointNeXt-SのBatchに揃える前処理は存在する。S3DIS標準学習では固定Nへのcropと不足時の実点複製であり、プロジェクトのcollateの「Batch内Nmaxまで座標0／label−1／maskFalseを付加」と異なる。公式data_utilのコメントにpaddingとあっても、無効dummy点ではなく実点と教師の複製。既定valはB1で可変Nのroomを扱い、標準PointNeXt-S本体がmask／offsetで異N sampleを同時処理する保証は確認できない。

**【範囲の留保】**：今回重点調査はPointNeXt-S semantic segmentation／S3DIS経路。OpenPoints全Dataset／全backboneに可変N機能がないと主張しない。VariableTrue指定だけで標準PointNeXt-Sへflat concatが適合するとしない。Tensor batchでのN可変（呼出しごとにNが異なる）と、1batch内sampleごとのN可変を分離する。実際のbatch run・CUDA kernel・dataset準備は実行していない。

**【S5-19への意味】**：公式の固定24000点化を取り入れると、window全点入力・少数骨点保持・point_indices・overlap損失寄与の契約が変わる。複製点はloss／pooling／GNにも作用し得る。従って公開方式の存在を今回のsampling採用とせず、b_w1／各window実N／padding-free逐次を維持。同N内部batchやmask-aware/ragged移植の議論とは別。速度／VRAM優位は未測定。

**【管理・作業】**：Policy変更なし、§9.9／M-063に調査を記録。公開ソースを静的閲覧したのみ、コード変更／import／test／forward／GPU／privateデータ／checkpoint読取り／新集計なし。

### 9.10 Codex実装チャット向け静的調査依頼の修正（2026-10-13、v1.39）

**【ユーザー補足】**：実装チャットはこのChatGPTプロジェクトではなくCodexに属し、S5-19-0関連文書を把握していない。既存ZIP内の文書・ファイルは閲覧済みで、今回渡す文書とともに読める依頼へ修正するよう指定した。

**【反映】**：依頼本文を独立して理解できる背景／現行仕様／優先順／調査項目／禁止範囲／報告形式へ再記述した。受領者を「既存実装は既読、S5-19-0最新決定は初見」と明示し、全project初見として説明したり既読ZIPを再添付したりしない。Policyの現行確定版と本管理書v1.39を同梱する。管理書の過去未採用表記／候補値より現行Policyと後続採用を優先する読み順を示す。元projectの絶対パス・会話履歴アクセスを前提にしない。

**【調査範囲】**：現在のコード版と監査snapshotの対応、4位置のsource/target取得／保持／処理再開、既存window Datasetからvideo単位入力への接続、checkpoint/recomputeの静的論点と必要保存量、将来の最小検証計画を求める。現在のlocal repositoryの許可ソース／metadataと既存文書を読める範囲で調査し、取得できない情報を未確認として報告する。GPU情報は既存文書からのみ、hardware照会／新集計を行わない。コード実装・test・forward・GPU・private H5/checkpoint・internal_testは引き続き禁止。

**【成果物と位置づけ】**：依頼名は`stage5_s5_19_0_shared_backbone_static_inquiry.md`、受領側に求める報告名は`stage5_s5_19_0_shared_backbone_static_audit_report.md`。S5-19-0全体の最終reportとは別で、その完成を装わない。確定条件の再設計・実装開始の依頼ではない。実装チャットへは未送信、userが渡す文書一式を用意した。連絡先の推定・新チャット作成・自動返信送信はしていない。

**【同梱（v1.39時点）】**：依頼書、現行Policy、管理書v1.39、READMEを`outputs/s5_19_20261013_codex_static_handoff/`へ保存してZIP化する。既存ZIP・研究成果binary・privateデータは含めない。Policy本文の新決定はないため、2026-10-13確定版を変更せずコピー。管理書へ§9.10／M-064／§13を追記し旧依頼案は旧出力版に保存。研究code変更・実行・測定なし。

### 9.11 共有backbone静的監査報告の受領（2026-10-16、v1.40、静的確認の記録）

**【受領物】**：`stage5_s5_19_0_shared_backbone_static_audit_report.md`（版1、2026-10-16）。依頼書v2の§4 A〜Eに対応する。専用の静的監査チャットが、repository内の文書・ソースとgitメタ情報だけを読んで作成した。Import・テスト・forward・GPU・private H5／checkpoint・ZIP本文の読取り・新規集計は行っていない。

| 区分 | 主な所見 |
| --- | --- |
| A コード版 | Stage5 `6cb39dc`、PointNeXt `b7ec10f`、OpenPoints `c237b59`がローカルのgitメタ情報と一致した。Stage5配下の追跡ソースは未変更。`c237b59`は`db31e0d`の子孫のmerge commitで、**treeが同一**（`42834d4…`）。§4.8の7ファイル一致は全ファイル一致へ強化され、§9.9の「dataset版一致は未確認」はローカルのファイル上で解消した。実行時のCUDA拡張のbuild版は未確認 |
| B 4位置 | 既存moduleを段階ごとに呼ぶadapterで実現でき、`pointnext.*` keyも維持できる。**`PointNextDecoder.forward`は呼出し元の特徴リストを書き換える**（`OP:models/backbone/pointnext.py:492-496`）。FP1〜FP4の出力がSA3〜stemのslotを同じshapeで上書きするため、位置4のSA3取得、再開、checkpointによる再計算の全てでリストのコピーが必須。§4.9.1の「decoder後のfに中間特徴が残る」という記録は読取り用途としては正しいが、再開・再計算への影響はこの点で補う |
| C 動画入力 | 既存Datasetを変えず、動画単位のbatch samplerとwindow listのcollateを新設する構成が最小。各windowは単独でcollateを通すのでpadding 0 |
| D memory | Checkpointなしの保存activationは約12 KB×Σ_w N_w（理論導出・float32）。16/8 windowでは`Σ_w N_w ≤ 2N_video`。動画ごとの規模は未確認。Checkpointの論点はリスト書換え、custom opのctx属性、CUDA専用op、内部0点、BNの二重更新 |
| E 検証計画 | 静的確認→合成検証（PointNeXt本体はGPUが必要）→限定実機の3段階。依頼候補R-1〜R-4 |

**【R-1〜R-4のデータ非共有条件（2026-10-16、ユーザー質問への回答）】**：4件とも、実データの読取りと計算を実機の中だけで行い、共有を集計値・合否・誤差値に限れば、元フレームを再現できるデータを共有せずに実行できる。R-3は、内部tensorのshapeが点数Nと固定nsampleで決まる構造のため、R-1の規模に合わせた合成点群でも計測できる見込み（未検証）。点・frame単位の出力、動画名・パスは共有しない。

**【R-1の実行許可と準備】**：ユーザーがR-1の先行実行を許可した。集計スクリプト`Stage5/checks/real_h5/check_stage5_s5_19_video_scale.py`（`.sh`付き、CPUのみ）を用意した。固定のtrain_core_144／validation_18リストに含まれるH5の`point_cloud/frame_order`だけを読み、動画数・window数、M_v・N_video・Σ_w N_w・N_wの分位点、小window件数、最大Σ動画のM_vと最大N_w、整合検査をJSONで標準出力へ出す。名前・パス・動画単位の行は出さない。手元では構文検査だけを行い、実行していない。結果は未受領。

### 9.12 S6-1実装interface I-1〜I-9の採用（2026-10-16、v1.40、確定判断）

**【ユーザー決定】**：「5-1にある9項目の判断事項について：全て文書に記載の推奨案を採用できます」。静的監査報告§5.1の推奨案I-1〜I-9を採用した。Policyに§7.1を新設し、§3.1〜3.5の分母取得の記述と§8の未確定境界を更新した（2026-10-16）。

| ID | 採用内容（Policy §7.1の要約） |
| --- | --- |
| I-1 | 段階呼出しのadapter（`encoder.forward_seg_feat`→`decoder.decoder[k][0]`→`head`）。OpenPointsは変更しない。`decoder.forward`の再利用はC0の全経路だけ。コピーしたリストで処理し、SA3はFP1の前に参照を取る |
| I-2 | 新規moduleは`pointnext`と同じ親moduleに別prefixで置く。Adapterは`nn.Module`にしない。既存keyは厳密に照合する |
| I-3 | 段の実在maskはshapeから作るbool `[1,N_s]`。`valid_mask`等は流用しない |
| I-4 | 使用する各段で`N_s≥1`を検査し、違反は停止する。`N_w<768`の扱いはR-1の後に決める |
| I-5 | 既存Datasetは変えず、動画単位のbatch samplerとwindow listのcollateを新設。専用generatorで動画順をshuffleする |
| I-6 | 動画ごとに`S_v`でbackwardし、group終了時に`Z_G`で1回だけ除してからclip・step。CEだけではCPUでの先読みを必須としない |
| I-7 | 初回は逐次・checkpointなし。有効化は計測後に判断。リストのコピーは常に必須 |
| I-8 | Fusionの点ごとの層はConv1d(k=1)、token側はLinear。Conv1dとLinearの間の共通初期tensorの照合はS6-2で定める |
| I-9 | dropout=0、GN8、decoder構造、float32・AMPなしを構成時に検査し、違反は停止する |

**【採用時に補った解釈】**：監査報告の推奨のうち、I-4の「必要ならN4≥3」は未決として残し、R-1の集計後に判断する。I-6の「どちらかに固定する」は、報告本文§3.2の推奨（事後除算）を採用内容とした。I-8の初期tensor照合は、Policy §3.6の論理契約を維持したままS6-2の具体化事項とした。

**【未決・後続】**：Checkpointの区間と有効化、同N window並列、`N_w<768`、Configキー・API名、S6-2（Config/state/初期値RNG）、S6-4（検証matrixと数値）、S6-5（資源計画）、S6-6（実施順）。本採用は実装・テスト・学習の開始承認ではない。

### 9.13 総括管理側の第1監査への対応（2026-10-16、v1.41）

**【受領】**：静的監査報告§7（総括管理チャットによる第1監査、報告書版3）。判定は「要修正。R-1の許可は維持し、現行スクリプトのままの実行は修正・再確認まで保留。I-1〜I-9の採用は維持し、境界条件を補う」。

**【対応（報告書版4 §8）】**：
- A1：R-1スクリプトは、H5を開く前に既存の`resolve_active_contract`（pin `s5_16_bprime`）・`assert_paths_allowed`（封印deny）・`roles.assert_list_is_role`（full identity SHA-256）・split間の重なりを照合する。失敗時は読取り0件で停止し、pin等を再生成しない。
- A2：失敗は固定error codeとsplit名だけで報告し、例外本文・パスは共有出力へ出さない。生のtracebackは明示的なprivate診断flagのときだけstderrへ出す。
- A3：`frame_order`の1次元・整数dtype・非負を変換せずに検証する。空はM=0として数える。630／87との不一致とcoverageの異常は`needs_review`（終了コード3）とし、資源判断に使わない。
- A4：source SHA-256・版・時刻・契約照合の合否・全体statusを記録する。実行コマンドではpipelineの側でpipefailを有効にする。
- 文書同期：Policy §1にR-1の限定許可を追記し、依頼書冒頭に後続許可への案内を付した。報告書の版・構文検査の記録・擬似コードのM=0・理論概算の注記を修正した。
- B1：訪問の母集合を全動画indexとし、M=0の動画を空のwindow listとして残す（Policy I-5）。B2：`N_w<256`はcustom opの前に停止し、`256≤N_w<768`はR-1の後に決める（Policy I-4）。B3・B4：検証計画の勾配と動画分離の基準を条件付きに改めた（報告書§5.3）。

**【状態】**：構文検査だけを実施し、R-1は未実行。R-1の実行準備完了は、総括管理側の再確認の後に判断する（ユーザーの許可は取り直さない）。B1〜B4は、interface実装・合成検証の開始前に解消する事項として残る。

### 9.14 総括管理側の第2監査への対応（2026-10-16、v1.42）

**【受領】**：静的監査報告§9（第2監査、報告書版5）。第1監査への主要な対応とB1〜B4の方針は確認済み。R-1の実行前の残件として、C1（高）とC2（中）が指摘された。

**【対応（報告書版6 §10）】**：
- C1：R-1は、repository内の固定pins（`stage5/config/split_contract_pins.json`）を`resolve_active_contract`へ`pins_path`として明示的に渡す。環境変数`STAGE5_SPLIT_CONTRACT_PINS`は参照されない。provenanceのhashと`contract`の記録も、同じpathを使う。
- C2：失敗し得る処理を含まない最小のreportを先に作り、provenanceはtryの中で、H5の読取りより前に取得する。必須sourceの不在・読取り失敗は`provenance_unavailable`（終了コード2）として停止する。
- §9.4：依頼書を版2.1（2026-10-16、依頼本文は版2のまま）とした。source hashに`split_identity.py`と`file_list_mode.py`を追加した。
- pins・registry・manifest・Policyは変更していない。構文検査だけを行い、R-1は未実行。

### 9.15 R-1の結果（2026-10-16、v1.44、既存実測）

**【受領】**：ユーザーが実機でR-1を実行した（2026-10-16T14:08:32Z、`exit=0`）。共有されたのはstdoutのJSONだけ。`script_version=3`、`status=ok`、`usable_for_resource_planning=true`、`review_flags`なしで、contractは全項目true、H5を照合前に開いていない。記録された8ファイルのSHA-256は、workspaceのファイルと全件一致した。

**【主要値】**（詳細は報告書§12.2）：
- train_core：144動画／630 window。M_vは中央値3・p90 8.7・最大15。Σ_w N_wは中央値487,896・p90 1,312,024・最大2,465,875。N_wは最小52,266・最大189,970。
- validation：18動画／87 window。M_vの最大は15。Σ_w N_wの最大は1,978,148。N_wは最小73,335・最大177,163。
- 両splitとも、空window・M=0・N_w<768は0件。coverageの異常は0件。非空window数はS5-18の記録（630／87）と一致する。

**【解釈（理論導出・保証ではない）】**：checkpointなしの保存activationは、最大の動画で約27.1〜27.8 GiBになる。S5-18の実測peakから線形に外挿すると約29.1 GiBで、記録上のGPU容量（約32 GB）に近い。中央値〜p90では約5.5〜14.8 GiBである。checkpointを入れた場合の境界の保持量は約0.7 GiB。I-7の基準を変えるかどうかはR-3の後に判断し、R-1だけでOOMとも成立とも断定しない。

**【判断事項（未採用、報告書§12.4）】**：
- J-1：`256≤N_w<768`を明示的に停止として扱う（対象データでは0件）。
- J-2：Σ_w N_wの最大・p90・中央値の規模で、R-3（checkpointあり／なし、C0と位置1）を依頼する。
- J-3：checkpointの2区間を、R-3の計測対象として事前に定義する。

### 9.16 J-1〜J-3の採用と、R-2の準備（2026-10-17、v1.45、確定判断）

**【ユーザー決定】**：「J-1, 2, 3は、全て推奨を採用して良いと考えます。ただし、R-3の前にR-2について検証し記録した方が良さそうです。」

| ID | 採用内容（Policyの反映先） |
| --- | --- |
| J-1 | `N_w<768`のwindowは、custom opの前に明示的に停止する。理由は、内部0点（`N_w<256`）と少近傍（`256≤N_w<768`）を区別して記録する。R-1では対象データに0件。internal_testや将来の推論データで該当した場合は別途判断する（Policy §7.1 I-4） |
| J-2 | R-3（動画単位のGPU計測）を承認する。合成点群で、R-1の規模（最大・p90・中央値）を使い、C0・位置1・位置2を、checkpointなし／区間A／区間A＋Bで比べる。計測用の実装は、学習経路から分けた計測専用harnessに限る。実施の前に、計測計画とharnessの確認を受ける。**R-2の結果が受け入れられた後に行う**（Policy §1） |
| J-3 | checkpointの計測区間を定義する。区間A：入力→取得・融合地点。区間B：融合後→Head。windowごとに適用し、勾配を保つ。採否はR-3の後に判断する（Policy §7.1 I-7） |

**【R-2の準備】**：`Stage5/checks/real_h5/check_stage5_s5_19_runtime_record.py`（`.sh`付き）を用意した。`train_stage5.sh`と同じ環境変数で、wrapperと同じimport経路を通し、次を記録する：Python・torch・CUDA・cuDNNの版、device 0の属性、`openpoints`と`pointnet2_batch_cuda`の読込み元、拡張binaryとrepository buildの一致、`torch.utils.checkpoint`の引数、監査時のcommitとの一致。データは読まない。GPUはcontextの初期化とdevice属性の読取りだけ。パスは伏せる。構文検査とgit比較コマンドの確認だけを行い、未実行（報告書§13）。

**【R-1スクリプト】**：実行後にファイル変更が通知されたが、SHA-256はR-1の記録と一致し、内容は変わっていない。

### 9.17 R-2の結果（2026-10-17、v1.46、既存実測）

**【受領】**：総括管理側のR-2監査で実行が承認された後、ユーザーが実機で実行した（2026-10-17T05:09:04Z）。共有されたのはstdoutのJSONだけ。`status=ok`、`review_flags`なし。データは読んでいない。記録されたスクリプトとwrapperのSHA-256は、workspaceのファイルと一致した。

**【主要値】**（詳細は報告書§14B.2。版11以前の表記では§14.2）：
- Stage5・PointNeXt・OpenPointsは、監査時のcommitと同一で、実行に関わるコードに差分なし。
- 起動環境は`train_stage5.sh`と同じ。Python 3.11.15、torch 2.7.1+cu128（CUDA 12.8）、cuDNN 90701、numpy 2.2.2、h5py 3.13.0。
- GPUはRTX 5090が1基（compute capability 12.0、arch listに`sm_120`あり）。総メモリは33,665,581,056 B（31.35 GiB）。
- `openpoints`はrepositoryのcheckoutから読まれる。`pointnet2_batch_cuda`はsite-packagesから読まれ、repository buildの`.so`とSHA-256が一致する。
- `torch.utils.checkpoint.checkpoint`の引数は`use_reentrant`（既定値`None`）、`determinism_check`（既定値`'default'`）、`debug`等。

**【解釈（理論導出・保証ではない）】**：最大の動画では、checkpointなしの理論値（約27.1〜29.1 GiB）と総メモリ31.35 GiBとの差は約2.2〜4.2 GiBにとどまる。成立するかはR-3で測る。R-3のharnessでは`use_reentrant=False`を明示する。`determinism_check`は値のずれを捕まえないので、checkpointの有無による勾配一致を別途確認する。U-48に続き、§1.3で未確認だった拡張binaryについて、install済みのbinaryとrepository内のbuild成果物がbyte一致することを確認した。**【v1.48訂正】**これは同じbinaryであることまでで、現在のソースからbuildされた来歴は未確認のまま（報告書§14B.5）。GPU容量の旧値との差の理由は断定しない。checkpointは引数の存在を確認しただけで、動作は未確認。`exit=0`はユーザーの報告による。

**【次】**：R-3の計測計画と計測専用harnessの範囲を文書化し、総括管理側の確認を受ける（報告書§14B.4）。

### 9.18 R-3計測計画の作成（2026-10-17、v1.47、計画・未承認）

**【作成物】**：`stage5_s5_19_0_r3_gpu_measurement_plan.md`（版1）。概要は報告書§15。
- 合成点群だけを使い、R-1の規模L・P90・MEDで、C0・位置1（C2-1）・位置2（C2-2）×checkpointなし／区間A／区間A＋Bを測る（21条件）。S5-18の実測と比べる較正を1件加える。
- harnessは`Stage5/checks/dummy/`の計測専用ファイルとし、`stage5/`パッケージと学習経路は変更しない。
- 勾配一致は、atomicAddの揺らぎを基準として測り、事前に固定した許容差で判定する。わざとリストをコピーしない対照で、検査の感度を確かめる。
- 判断依頼：K-1（安全余裕M_safe、総メモリの10%を提案）、K-2（C2を代表にし、位置3・4とC1を測らない）、K-3（対照G-negを含める）、K-4（harnessの置き場所）、K-5（許容差・較正範囲の固定）。

**【状態】**：総括管理側の監査待ち。harnessの実装は計画の確認後、実行はharnessの確認後に行う。

### 9.19 総括管理側の監査（報告書§14・§16）への対応（2026-10-17、v1.48）

**【受領】**：報告書§14（R-1結果とR-2実行前の監査）と§16（R-2結果・R-3計画とK-1〜K-5の監査）。§14.3（D1）は、R-2の実行前にR-1の結果を専用ファイルへ保全するよう求めていたが、実装チャットはこれを読まないまま、`.tmp/log.txt`へのteeを案内した。R-2の実行でR-1のファイルは上書きされた。

**【対応（報告書版12 §17）】**：
- R-1：実装チャットがR-1受領時にセッション内で読んだ全文から書き戻し、SHA-256が§14.2の記録値（`5f73f8c4…`）と完全に一致することを確認した。`stage5_s5_19_0_r1_video_scale_result.json`として読取り専用で保全した。来歴は「実機からの直接保存ではなく、hashの一致で同一性を確認」と記録する。
- R-2：`.tmp/log.txt`を`stage5_s5_19_0_r2_runtime_record_result.json`へ複製し、SHA-256（`59720c03…`）を確認して、読取り専用で保全した。
- R-1・R-2の`.sh`の使い方の説明を、専用ファイル・noclobber・hash表示へ改めた（`.py`は変更していない）。
- R-2の解釈の訂正（§9.17、報告書§14B.5）。D2の補強はR-2には適用せず（記録hashを保つため）、R-3のharnessに反映する。
- R-3計画を版2へ改訂した（E1〜E6、K-1〜K-3の条件、K-4・K-5の扱い、記録面の指摘）。主な変更：容量の判定を観測最大のpeakと`margin_effective`で行う、LをK=2で測る、seed表とstateのhash、G-negの再現条件とG-sens、archごとのG-noise、P1-A＋Bの追加（24条件）、K0・Gを先に行う保留規則、run専用ディレクトリへのJSONL保存。
- 報告書の重複した§14を整理し、実装チャットのR-2結果の節を§14Bへ改番した。依頼書を版2.2とした。

**【状態】**：R-3計画（版2）は再監査待ち。K-1〜K-5はユーザーの採用判断待ちで、Policyは変更していない。harnessは未実装、R-3は未実行。

### 9.20 R-3計画の判断事項K-1〜K-5の採用（2026-10-17、v1.49、確定判断）

**【ユーザー決定】**：「はい：管理側の追記に記述された推奨案を採用します。」報告書§16.4の推奨どおり、K-4はそのまま、K-1〜K-3は修正条件付き、K-5は初回の判定基準として条件付きで採用した。条件はR-3計画書版2に反映済み。

| ID | 採用内容 |
| --- | --- |
| K-1 | 安全余裕は総メモリの10%。運用上の事前余裕で、安全の保証ではない。観測最大のpeak reservedとdevice側の使用分から求めた`margin_effective`で判定する |
| K-2 | C2・位置1・位置2を初回スクリーニングの代表とする（位置1にも区間A＋B）。全9条件の成立・不成立の結論には使わない |
| K-3 | 意図的に誤らせる対照（G-neg）を、再現条件・期待される例外・inconclusiveの扱いを明示して含める。比較器の感度はG-sensで別に確かめる |
| K-4 | harnessを`Stage5/checks/dummy/`に置く。手動実行の計測で、一括のtestに登録しない |
| K-5 | 許容差とK0の範囲を初回の判定基準として事前に固定する。揺らぎの超過はinconclusive、K0はsanity check。変更は計画の別版で理由を付けて再判断する |

**【反映】**：Policy §1（R-3の項）、計画書のメタ情報と§13、報告書§18。計画の内容は版2から変更していない。

**【次】**：計画版2の再監査。harnessの実装は、計画の確認後に行う。

### 9.21 R-3計画の再監査への対応（2026-10-17、v1.50）

**【受領】**：報告書§19（計画版2の再監査）。主要な修正とK-1〜K-5の採用は確認済み。F1〜F3を計画へ補正することを条件に、harnessの実装へ進んでよいとの結論（ユーザーの再承認は不要）。

**【対応（計画書版3、報告書§20）】**：
- F1：G-sensの摂動を、許容差より明確に大きいもの（(a)は`(1+1e-2)`倍、(b)は相対L2=1e-4へ正規化した`S_sens`の雑音）に改め、摂動の事前確認とinconclusiveの扱いを加えた。許容差は変えていない。
- F2：G-negの検出基準を2つの節で統一した。通常比較だけの不一致は検出成功としない。意図した再計算の不一致による`CheckpointError`だけを成功に含める。正常な対照の通過を前提とする。
- F3：全ゲート（K0・G-parity・G-noise・G-ckpt・G-sens・G-neg）の通過を主計測の条件とし、未実行の条件を`not_run`として明示した。
- §19.4の実装上の要点を計画§7.3.1に記載した。`non_allocator_used`は自動判定せず、観測値をレビューに回す。

**【次】**：計画書§4.1の3ファイルの実装。実装後、harnessの監査を受けてからR-3を実行する。

### 9.22 R-3計測専用harnessの実装（2026-10-17、v1.51）

**【作業】**：報告書§19.5の結論に従い、計画書（版3）§4.1の3ファイルを`Stage5/checks/dummy/`に実装した（`s5_19_r3_harness_modules.py`、`check_dummy_s5_19_r3_video_memory.py`、`.sh`）。`stage5/`パッケージと学習・推論・評価のコードは変更していない。計画との対応は報告書§21.2。

**【確認】**：構文検査（`py_compile`、`bash -n`）だけを行った。workspaceにtorchがないため、動作の確認はしていない。harnessの監査で確認してほしい実装上の判断（context moduleの持ち方、素朴なfusion、G-negの再計算の判定方法、勾配比較の尺度）を報告書§21.3に挙げた。

**【次】**：harnessの監査 → ユーザーが実機でR-3を実行（`CONFIRM_R3=1`）。

### 9.23 harness実行前監査（報告書§22）への対応（2026-10-17、v1.52）

**【受領】**：報告書§22。R-3の実行を保留し、G1（子プロセスの異常終了の見落とし）、G2（非有限値）、G3（G-negの例外の帰属）、G4（不正な結果行）の修正を求めるもの。K-1〜K-5と許容差の変更は求めていない。

**【対応（報告書§23、計画書版4）】**：
- G1：子プロセスごとのinvocation記録（予定ID・行の範囲・終了コード）と、ゲート・要約での整合検査。`missing_output`の行は廃止。
- G2：loss・logits・勾配の非有限を、比較の前に`error/non_finite`へ分類。
- G3：G-negを区間Bだけのcheckpointで行い、同じプロセスの正しい対照の一致を前提にする。帰属できない例外は`error`。
- G4：厳密なJSONの読取りと、行のschema検査（ID別のstatus、run_id・version、必要なhash）。
- CPUの自己検査（`R3_SELFTEST=1`）を追加し、§22.2の確認例を実機で確かめられるようにした。G3は、R-3の実行時の出力で確認する。
- §22.3：時間の中央値とcheckpointなしに対する比、`non_allocator_used`が負の場合に判定のbooleanを`null`にする扱い。

**【確認】**：構文検査だけ。**【次】**：再監査 → 実機でのCPU自己検査 → R-3。

### 9.24 G1〜G4対応後の再監査（報告書§24）への対応（2026-10-17、v1.53）

**【受領】**：報告書§24。G1〜G4の対応は確認され、GPU計測は引き続き保留。H1（grad・negの`not_run`行が自分のschema検査で`error`になる）、H2（setup中のOOMが未取得のhashで`error`になる）と、§24.4の文書・schemaの補正を求めるもの。K-1〜K-5と許容差の変更は求めていない。

**【対応（報告書§25、計画書版5）】**：
- H1：`not_run`の行をIDの種類に応じたcheckで生成する。自己検査に、実際の生成処理を通す停止経路（preflight→全`not_run`、G-ckpt→G-negと主計測の`not_run`、先行するerror）を加えた。
- H2：CPUで構築してhashを確定してからGPUへ転送する。OOMの行のschemaを段階（device_init／setup以降）で分けた。自己検査にsetup・device_init・warmupのOOM、K0のOOMを加えた。
- §24.4：要約を`summary.json`へ分離、statusの型と16進hashの検査、中央値は完走した行だけ、shell冒頭の説明の更新、本書冒頭の状態欄の統一。

**【確認】**：構文検査だけ（自己検査の合格を意味しない）。**【次】**：実機でのCPU自己検査→結果の再確認→R-3の実行判断。

### 9.25 実機でのCPU自己検査の結果（2026-10-17、v1.54、既存実測）

**【受領】**：ユーザーが実機で`R3_SELFTEST=1`を実行し、**全33ケースpass、exit=0**（正常2、G1 5、H1 3、H2 5、G4 10、G2 8）。受領時に、workspaceのharness 3ファイルのSHA-256が報告書§25.1と一致することを確かめた。出力は`stage5_s5_19_0_r3_selftest_result_transcript.txt`に保存した（チャットへの貼付けからの転記であり、実機で直接保存したファイルではない）。

**【意味】**：結果管理・ゲート・schema・停止経路・非有限値の分類が、CPUで計画どおりに動くこと。GPU上の計測、G3、Gの各判定、K0は、R-3の実行時に確かめる（報告書§26.3）。

**【次】**：総括管理側の確認 → R-3の実行（`CONFIRM_R3=1`）。

### 9.26 R-3の1回目の実行結果（2026-10-17、v1.56、既存実測）

**【受領】**：run `20261017T085413Z`、`exit=3`（needs_review）。3ファイルのSHA-256はユーザーの報告と一致。41 IDがそろい、構造上の不正・errorなし。

**【結果】**（詳細は報告書§28.2）：
- K0：ok（peak allocatedのS5-18比0.997）。peak reservedはallocatedの約1.74倍。
- G-parity：C0・P1・P2ともlogitsがbitwiseに一致。
- G-noise：C0・P1・P2とも、checkpointなし2回の勾配の全体相対差が4.9e-5〜5.5e-5で、基準1e-5を超えた。lossとlogitsは完全に一致（forwardは決定的、backwardだけが揺らぐ）。
- G-ckpt：5つともinconclusive（全体相対差5.0e-5〜5.6e-5、揺らぎと同じ大きさ。logits・lossは一致）。
- G-sens：3つともdetected。
- G-negと主計測24条件：not_run（ゲートで停止）。

**【解釈】**：事前に固定した全体の基準1e-5は、このruntimeの勾配の揺らぎの下限より小さく、正しいcheckpointと誤ったcheckpointを区別できなかった。基準を事後に変えて今回の結果を合格とはしない（K-5）。

**【判断事項（未採用）】**：L-1（揺らぎを基準にした判定へ。推奨）、L-2（parameterごとの基準だけ）、L-3（backwardの決定化。許可範囲外で採らない）。どの案でも、harnessの修正→監査→R-3の再実行が必要。

### 9.27 L-1の採用（K-5の再判断、2026-10-17、v1.57、確定判断）

**【ユーザー決定】**：「L-1を採用し、文書を更新してください。管理チャット側で再確認した後に実装に着手しましょう。」

**【内容】**（計画書版6 §7.3・§7.4、報告書§29.2）：
- G-noise：checkpointなしを3回、3組を比べ、`noise_total`（全体相対差の最大）を求める。`noise_total > 1e-4`などで判定不能。
- G-ckptの全体の基準：`T = min(2e-4, max(1e-5, 2 × noise_total))`。lossとlogitsの基準、parameterごとの基準（1e-3）、照合の手順は変えない。
- G-sens(b)：摂動を1e-3へ。G-negの基準、K0の範囲、主計測・容量の判定は変えない。

**【限界】**：倍率2と上限2e-4は、1回目で観測した揺らぎを見た後に決めた値である。1回目の結果は版6の基準で合格と読み替えず、新しい実行で判定する。

**【反映】**：計画書版6、Policy §1のR-3の項、報告書§29。**【次】**：総括管理側の再確認 → harnessの修正 → 監査 → CPU自己検査 → R-3の再実行。

### 9.28 L-1計画の監査（報告書§30）への対応とharnessの改修（2026-10-17、v1.58）

**【受領】**：報告書§30。L-1の方針は妥当とされ、J1〜J3を計画へ同期してharnessを改修することが承認された（現行コードでのGPU再実行の承認ではない）。

**【対応（報告書§31、計画書版7）】**：
- L-1の実装：G-noiseを3回・3組に、閾値`T = min(2e-4, max(1e-5, 2×noise_total))`、`noise_total ≤ 1e-4`、G-ckptをTで判定、G-sens(b)を1e-3に。使った閾値を行に記録する。
- J1：G-negの正常なB-only対照は、同じrunの通過済み`grad:P2:noise`からTを引き継いで判定する。run_id・arch・fixtureのhash・source hash・行の一意性・通過状態・Tと`noise_total`の整合を照合し、合わなければ`error`で停止する。負例の検出基準は変えない。
- J2：G-sens(b)は全体の基準での検出を要求。通過した行に閾値の項目があることをschemaで検査。
- J3：報告書§28.3と計画書§7.4の表現を観測の範囲へ限定。
- CPU自己検査に22件を追加（合計55件の見込み）。`harness_version`を2へ。1回目のrunの3ファイルは変更なし。

**【確認】**：構文検査だけ。**【次】**：コード監査→実機でのCPU自己検査→新しいrunでのR-3。

### 9.29 CPU自己検査（55件）とR-3の2回目の結果（2026-10-18、v1.60、既存実測）

**【受領】**：CPU自己検査は全55件pass・exit=0（転記を`stage5_s5_19_0_r3_selftest_v2_result_transcript.txt`に保存）。R-3の2回目はrun `20261017T105121Z`、exit=0、3ファイルのSHA-256はユーザーの報告と一致。41 IDがそろい、構造上の不正・error・not_runなし。harnessは§31.1と同一。

**【ゲート】**（報告書§33.3）：K0の比0.997。G-parityはbitwiseに一致。G-noiseの`noise_total`は5.07e-5〜5.83e-5で、Tは1.015e-4〜1.166e-4。G-ckptの5条件はすべてT以内で一致（5.0e-5〜5.8e-5、loss・logitsは完全一致）。G-sensは検出。G-negは、誤った再計算で全体相対差1.81（Tの約1.5万倍）を検出。

**【主計測】**（報告書§33.4）：
- MED・P90：全条件でOOMなし、余裕はM_safe以上。
- L（K=2）：checkpointなしでは、P1がOOM、C0・P2は余裕0.24・0.09 GiBでM_safe（3.14 GiB）未満。区間A・A＋Bでは、全archで余裕22.2〜26.5 GiB。
- checkpointありの時間は、なしの約1.94〜1.98倍。allocator外の使用分は約1.0 GiB。

**【解釈】**：計画§8の目安では、区間A（またはA＋B）を採用する検討材料になる。合成点群・計測専用harnessでの値であり、位置3・4とC1は未計測。

**【判断事項（未採用）】**：M-1（区間Aを全条件共通で採用。推奨）、M-2（区間A＋B）、M-3（規模に応じた使い分け）、M-4（checkpointなし維持。データにより採れない）。

### 9.30 I-7のM-1による確定と、M-3の将来検討（2026-10-18、v1.61、確定判断）

**【ユーザー決定】**：「M-1を採用します」。報告書§34（管理返信）：初回の実装方針としてM-1を採用し、必要な学習回数が増えて時間予算への負担が大きくなった場合にM-3を検討する。M-3へ今すぐ切り替える決定ではない。

**【M-1の内容】**（Policy §7.1 I-7）：
- C0：各windowの入力からlogitsまでの全経路を1区間として再計算する（C1・C2の区間Aとは別の定義）。
- C1・C2の位置1〜4：各windowの入力から、token sourceとfusion targetの取得地点までの区間Aを再計算する。区間Bは含めない。
- 全学習動画に適用し、規模による切替はしない。full-gradient、動画単位のloss・正規化、K=2の更新境界は変えない。
- 「共通」は事前に定めた方式を一貫して適用するという意味で、境界・再計算量がarmによらず同じという意味ではない。

**【根拠と範囲】**：R-3の2回目（§9.29）。checkpointなしでは最大規模でP1がOOM、C0・P2も安全余裕を満たさない。checkpointありでは全条件で十分な余裕があり、勾配はT以内で一致。直接測ったのはC0とC2の位置1・2で、C1と位置3・4の成立は実測していない。最終実装で、全9条件の勾配・再計算の正しさと最大規模での容量を確かめる。1回目のrunのneeds_reviewの扱いは変えない。

**【M-2・M-3】**：M-2（区間A＋B）は初回の基準とせず、Aで余裕が足りない場合に追加の検証を伴う候補として再検討できる。M-3は、学習回数が増えてS6-5の総GPU時間の見積もりが許容予算を圧迫する場合に検討する。その際は、事前に固定した切替規則（Σ N_wだけでなく、window数・最大window点数・構造による容量差を確認）、同じ動画には全armで同じ判断、全9条件での安全余裕・勾配一致・切替境界付近の確認、R-1の分布と実測時間による短縮効果と分岐・検証の費用の見積もり、適用する実験群とコード・設定の版の記録を条件とし、M-1の比較へ無記録に混在させない。切替の回数・閾値は現時点では決めない。

**【S6-5への反映】**：§9.5の表にS6-5の追記を加えた。約11日という値は暫定の外挿であり、実データ・実測で見積もり直す。

---

### 9.31 S6-2のS2-1〜S2-6の採用（2026-10-18、v1.65、確定判断）

**根拠**：ZIP内S6-2原案版2、監査報告§40、現行Policyと本チャットの推奨を確認後、ユーザーが「6項目とも、推奨案を採用して良い」と決定した。確定仕様はPolicy §7.2。S6-2の仕様判断を完了し、実装・検証は後続とする。

| ID | 採用内容と理由 |
| --- | --- |
| S2-1 | `s519_context.{tokenizer,block,fusion}`で追加部分を識別。既存`pointnext.*`を保持し、既存重みと追加初期値の照合を分離 |
| S2-2 | SHA-256でrun seed・役割・shapeから専用CPU generatorのseedを導出。同seedの対応moduleを一致させ、samplerを構築順序と独立化。Policy §7.2.3で符号化・整数変換・生成順序まで`s519-init-v1`として具体化 |
| S2-3 | 初回27 runは9 presetだけを選び、構造の個別上書きを拒否。将来の幅/head/r/n/f設定機能は維持。要求と有効構造を別保存 |
| S2-4 | 無効moduleは生成・保存・optimizer登録しない。有効parameter数をPolicyの理論値と照合 |
| S2-5 | epoch完了・validation終了境界だけをresume対象とし、model/optimizerに加えsampler/RNG/counter/履歴/best/来歴を保存。構造と学習契約の両方を照合。中断なしのGPU学習経過のbitwise一致を要求しない |
| S2-6 | 変更可能項目は出力先とログ表示の冗長さだけ。原案のnum_workers等の広い候補は採用せず、num_workersを初回固定。入力・動画順・乱数の不変性を未検証のまま変更許可しない |

**【採用内容の具体化】**：導出入力は空白なしUTF-8 JSON配列`["s519-init-v1",run_seed,role,dimensions]`、SHA-256先頭8 byteのbig-endian整数を`2^63`で剰余。tokenizerはDs、fusionはDt、blockは空配列、samplerは1始まりepochをdimensionsとする。module別の生成順序を固定し、samplerはepoch派生seedで再構成する。途中状態からの継続は対象外のため、保存した完了epochのsampler状態を次epochの順列生成へ流用しない。これは採用された方法の再現可能な仕様化で、実行済みという意味ではない。

初期artifactはhash・state dict key集合・shape・dtypeを厳密照合後、pointnext部分へstrict=Trueで読込み。S5-19のresume/推論はmodel全体をstrict=Trueで読込み。初期artifactの中身は未読のままであり、実際のkey集合の照合は後続の許可された検証で行う。

**原案と履歴の扱い**：M-089・M-090とZIP内原案を当時の履歴として保持する。原案S2-1〜S2-5の方針を採用し、S2-6は本チャットの狭い推奨へ確定。原案§5.1の例示はPolicy §7.2.3の式・順序へ具体化した。S6-4のresume前提はS2-5採用により確定したが、S4-1〜S4-6、V-ADP-5の必須化、label近傍不一致の例外合格は未採用である。

**後続**：S6-4の合格基準・検証matrix、S6-5の実測を踏まえた時間予算、S6-6の実装順序。num_workersの具体値・adapter関数名等は実装／実行計画で決める。本更新は文書操作だけで、研究コード変更、新規テスト・forward・GPU・学習・private読取り・新集計は行っていない。sourcesは変更せず、更新版をoutputsへ保存した。

---

### 9.32 S6-4の検証項目・合格基準の検討（2026-10-18、v1.66、推奨・未採用）

ユーザーのS6-4着手指示により、ZIPの原案版2（43項目）を全文確認し、採用済みS6-2（Policy §7.2）とR-3計画版7の比較規則へ照合した。検討版を`stage5_s5_19_0_s6_4_verification_matrix_draft.md`版3として別保存した。確定Policyの内容は変更していない。

**推奨（未採用）**：S4-1 forwardはlogits/確率最大絶対差1e-5・loss相対差1e-6。S4-2 閾値近傍label不一致はneeds_reviewを維持し、自動例外合格なし。S4-3 CPU float64のloss勾配等価性は相対L2差1e-12。S4-4 R-3の結果管理・比較器自己検査を再利用。S4-5 実データ時間は正しさ検証の必須gate外としS6-5で判断。S4-6 複数更新後GPU parameter差を合否外とし、CPU継続一致とGPU復元直後／次backwardを必須。S4-7 位置4のSA3 source取り違え負例V-ADP-5を必須化する。

**照合上の補足**：S6-2の採用によりepoch完了resumeは確定前提になった。新しいseed導出・num_workers固定の検証を反映する。C0は既存forwardを使い、不要な段階adapterを追加しない。動画間分離はAだけのloss勾配で比較し、Bの教師寄与が変えるgroup分母と分離する。None/0不一致の比較器自己検査を追加提案。zero-init時のcontextのloss勾配とweight decayの値変化を区別する。r/n/fの将来用切替も合成fixtureで確認する。評価器一致は採用済み仕様・手計算可能な例と照合する。

**検証範囲案**：V0静的→V1 CPU合成→V2 GPU合成→V3限定実データ。小規模の全9条件勾配検証と、M-1での最大規模L/K=2容量検証を分ける。R-3のTを本番へ流用せず同条件で揺らぎを測る。全9条件の最大規模checkpointなし再実行は要求しない。原案の負例・label・記録のみ項目のgateを整合する。R-4はV3で別途実行範囲の承認が必要。新しい実装・検証・GPU・private読取りは実行していない。

---

### 9.33 S6-4の7項目採用とR-3実例の参照（2026-10-18、v1.67、確定判断）

**ユーザー判断**：「7項目全て推奨案を採用します。管理方式についての記述では、R-3実例ファイルを明記し実装時に参照できるようにしてください。」を受けて、§9.32のS4-1〜S4-7と整合補足を確定仕様へ反映した。正本はPolicy §7.3、詳細は`stage5_s5_19_0_s6_4_verification_matrix.md`版4。S6-4の仕様判断は完了し、実装・実行・合格確認は後続。

| ID | 採用内容・理由 |
| --- | --- |
| S4-1 | logits/確率の最大絶対差1e-5、loss相対差1e-6。R-3と同値を継承し、参照0・非有限の分岐も明示 |
| S4-2 | 閾値近傍label不一致はneeds_review、自動例外合格なし。確率・label完全一致・不一致件数を別報告 |
| S4-3 | 動画別backward＋事後除算の勾配等価性をCPU float64相対L2差1e-12で確認 |
| S4-4 | R-3のinvocation/results/summary、ID照合、schema、自己検査を再利用。実例ファイル名と役割をPolicy・詳細仕様・参照READMEへ記載 |
| S4-5 | 実データ時間は正しさの必須gate外。S6-5で必要性・実行範囲を判断 |
| S4-6 | 複数更新後GPU parameter差は初回合否外。CPU継続完全一致、GPU復元状態・forward・次backwardで確認 |
| S4-7 | V-ADP-5を必須化。C1-4/C2-4のSA3 sourceを直接照合し、非zero fusionの負例でFP1取り違えを識別 |

**結果管理の実例**：ZIP内基点`.tmp/s5_19_0_codex_static_handoff_20261013/`の`r3_runs/20261017T105121Z/{invocations.jsonl,results.jsonl,summary.json}`（主な実例）と`20261017T085413Z/`の同名3ファイル（needs_review/not_runの例）、計画版7、自己検査転記2件の計9ファイルを元byteのまま`references/r3/`へ選択コピー。元ZIP・sourcesは変更しない。READMEにSHA-256を記録。2回目summaryのokにはOOM1件を含み、計測完了を全条件成立と誤読しない。R-3の41 ID・30 invocationをS6-4の固定値として使わず、期待ID一覧を新設し、R-3結果を上書きしない。

**実装コード参照**：`Stage5/checks/dummy/check_dummy_s5_19_r3_video_memory.py`、`s5_19_r3_harness_modules.py`、`.sh`。コードは元ZIPにも今回同梱物にもない。実装環境で2回目resultsのpreflight.source_sha256と照合する。自己検査転記は実機直接保存ログとは区別し、片側None/他側0の追加caseは未実行とする。

**確定／未確認の分離**：前版原案・推奨・監査経緯を保持する。全9条件の勾配・最大容量、負例fixtureの識別力、初期artifact、R-4は未検証。S6-5の資源計画・S6-6の順序と、具体的fixture/error code/実行ID/実データ対象・上限は後続。本更新は文書と既存テキスト結果のコピーのみで、研究コード変更・新規テスト・GPU・forward・学習・private読取り・新集計を行っていない。

---

### 9.34 S6-5の資源・時間・保存計画へ着手（2026-10-18、v1.68、提案・未採用）

ユーザーのS6-5着手指示により、現行Policy §3.5・7.1〜7.3、元ZIPのR-1集計、R-3の結果・計画・監査報告を確認した。`stage5_s5_19_0_s6_5_resource_plan_draft.md`版1を作成。計画の検討のみでPolicyは変更していない。

**既存情報からの理論計算**：540 architecture-epoch、学習340,200 window、validation46,980 window、540 checkpoint。最大Lの83.7秒/30windowを全windowへ外挿すると約263.7時間＝11.0 GPU日（学習のみ）。実データ時間・上限・下限ではない。保存は実サイズ未測定で、仮に50MiB/checkpointなら540個で26.4GiB。既存R-1のvalidation元点平均から、確率2ch FP32だけなら1回約57.6MB、全540回約31.1GB、固定3epoch＋best最大108組なら約6.2GB（index等含まず）。新規private集計ではない。

**7項目の提案**：S5-1 GPU1枚/1run、num_workers=0。S5-2 V0〜V3後・別途正式学習承認後、seed42の各9条件第1epochを計測し、正常なら正式20epochの一部として利用、追加pilotなし。S5-3 学習・validation・保存/I/O・起動・検証を分け、未実行部分の基準時間に25%予備、全体上限は実測と利用可能枠で決定。S5-4 全540 checkpointと全epoch指標保持、best/latest重複保存を避け、point予測は固定3epoch＋bestを推奨。S5-5 RAM20%余裕/disk総見積り25%予備と実測を提案。S5-6 異常は停止・予算不足は一括実行保留、条件自動変更なし。S5-7 M-1を維持し、時間予算圧迫時だけ採用済み条件下でM-3再検討。

**限界・後続**：CPU RAM、保存実サイズ、利用可能GPU時間枠、実データの学習/validation/I/O時間は未確認。初回1epochを全期間上限としない。25%は運用予備で統計的保証ではない。point予測の保存方針は今回新規の提案で、checkpoint全epoch保存を減らさない。S6-6で実装順・対象・上限・成果物・開始と保留の境界を固定する。文書と理論計算のみで、研究コード変更・モデル実行・GPU・private読取り・新規集計・学習は行っていない。

---

### 9.35 S6-5の7項目採用（2026-10-18、v1.69、確定判断）

**ユーザー決定**：「7項目全てで推奨案を採用します。文書を更新してください。」に基づき、§9.34／資源計画原案版1のS5-1〜S5-7を採用した。現行の確定仕様はPolicy §7.4、詳細は`stage5_s5_19_0_s6_5_resource_plan.md`版2。原案と過去の記録は削除せず、計画採用と実測完了を区別する。

| ID | 確定内容と理由 |
| --- | --- |
| S5-1 | GPU1枚/1run、他GPU処理と同時実行なし、num_workers=0。入力・RAM・順序を単純化。最速という未実測の主張はしない |
| S5-2 | V0〜V3後・別途正式学習開始許可後、seed42の全9条件を各第1epochまで計測。正常なら正式20epochの一部として保存・利用。追加pilotと再初期化を避ける。初期枠は開始前、残り全体枠は計測後に確認 |
| S5-3 | 学習/validation/保存/I/O/起動/検証を分け、残り基準時間に25%の運用予備。全体時間上限は実測と利用可能枠で一括実行前に固定。約11日は総予算ではない |
| S5-4 | 全540 epoch checkpointと全epoch指標・採否診断・来歴を保持。best/latestは参照、point予測は5/10/20＋補助best、同epoch重複なし。best更新時の保存を利用し追加推論を前提にしない |
| S5-5 | CPU RSS/system available・保存実サイズを実測。RAMはavailable/total≥20%を運用目安、diskはfree≥1.25×残り必要量（一時保存含む）。GPUの10%と区別し、保証としない |
| S5-6 | OOM/非有限/保存失敗は停止・失敗記録。不足時は一括実行を保留、正常epoch完了から再開。条件・保存契約を黙って変更せず、未完了比較を正式完了としない |
| S5-7 | M-1維持。時間予算圧迫時のみI-7条件下でM-3再検討。短縮と追加検証費、全9条件検証、版と既runへの影響を評価 |

**同期・具体化**：Policy §3.5の未測定表現を本番全9条件に限定し、§7.2・§8のnum_workers未決表記を0へ更新。S6-5の式・保存方針とS6-2のepoch境界resume、S6-4の容量・実行gateを整合。R-3の参照ファイル9件とS6-4仕様をそのまま引継ぎ。個々の実行ID、error code、保存整理の実装、初期9条件内/その後の順序はS6-6へ残す。

**残課題**：利用可能GPU時間枠、実データepoch時間、実checkpointサイズ、host RAM/disk容量と全体の時間上限は未確認。数値を仮定で確定しない。S6-5の計画判断は完了、Step6全体は継続。S6-6と総括reportは後続。今回の作業は文書更新と既存参照コピーだけで、研究コード・新規検証・forward・GPU・学習・private読取り・新集計は実施していない。sourcesと旧outputsは保持。

---

### 9.36 S6-6の実装・検証・正式run順序へ着手（2026-10-18、v1.70、提案・未採用）

ユーザーのS6-6着手指示に基づき、現行Policy §7.1〜7.4・S6-4一覧版4・S6-5計画版2を照合し、`stage5_s5_19_0_s6_6_execution_plan_draft.md`版1へ具体化した。Policyは変更せず、Step6は進行中。

**8判断の推奨**（本区分内ID E6-1〜E6-8。既存区分名と区別）：①adapter/C0/動画入力→共通token/fusion/C1→C2/Config/state→trainer/推論/評価/来歴の実装順。②全体V0→V1→V2→V3→初期9epoch→予算確認→後続のgate。③arm順C0,C1-1,C2-1,C1-2,C2-2,C1-3,C2-3,C1-4,C2-4、seed42/100/200。④42の9runをepoch1まで→同順で各2〜20resume→100/200は各1〜20。⑤run/attempt分離、epoch完了manifest、best/latest参照、正常epochからresume。⑥学習に影響する共通修正は影響全runを共通修正版・初期状態から再実行、無影響修正と評価だけの修正は別扱い。⑦R-4はvalidationの3動画を既存Mで最小/中央値付近/最大から機械的選定、対象と許可範囲/上限は実行計画で固定。⑧設計/実装/検証/正式比較の完了を分離し、採用後の整合確認と総括reportを作成。

**整合と限界**：9+9×19+9×20+9×20=540epoch、27run維持。初期計測を別runに数えず再初期化しない。R-4で既存S5-18学習済み重みを使うことは正式C0初期化と別。R-1共有は集計のみで動画別選定metadataは含まれず、必要なら読取り範囲を別途固定する。学習に影響しない表示修正と、評価修正の再集計/再推論費を区別。R-3やS6-4の過去合格は新本番に無条件流用しない。

**成果物**：正式run台帳、保存manifest、検証証跡、コード/Config/hash、全540epoch指標とcheckpoint、固定比較とbest、失敗/予算を管理。旧best予測の整理は対象run内・記録付きで、固定epoch予測と全epochcheckpointは保持。原案は未採用で、総括reportとStep6最終整合は採用後。本更新は文書だけで、実装・新規検証・GPU・private読取り・学習・新集計・他チャット送信なし。

---

### 9.37 S6-6の8項目採用（2026-10-18、v1.71、確定判断）

**ユーザー決定**：「8項目とも推奨案を採用できます。文書を更新してください。」を受け、§9.36のE6-1〜E6-8を採用。現行正本はPolicy §7.5、詳細は`stage5_s5_19_0_s6_6_execution_plan.md`版2。原案と旧outputsを保持する。

| ID | 採用内容と理由 |
| --- | --- |
| E6-1 | adapter/C0/動画入力→共通token/fusion/C1→C2/Config/state→trainer/推論/評価/記録。依存関係に沿って差分を静的確認 |
| E6-2 | 全体V0→V1→V2→V3→初期9epoch→予算確認→後続。過去R-3代用なし、fail/保留/未実行を通過扱いしない。実際の実行許可範囲を計画へ記録 |
| E6-3 | C0,C1-1,C2-1,C1-2,C2-2,C1-3,C2-3,C1-4,C2-4、seed42→100→200。同位置比較を隣接、成績で並替えなし |
| E6-4 | seed42の全9runを各epoch1→予算確認→各2〜20resume→100/200各1〜20。9+171+180+180=540epoch、27論理run維持 |
| E6-5 | run/attempt分離。一時保存・整合確認後のepoch完了manifest、best/latest参照、正常epoch境界からresume。途中epochや未完了保存を再開元にしない |
| E6-6 | 学習影響のある修正は影響する全runを共通修正版・初期状態から再実行。無影響表示修正と評価のみ修正を分離、旧結果と混在しない |
| E6-7 | R-4はvalidationのM最小/中央値付近/最大の3動画を機械選定。metadataがなければ必要読取りを実行計画へ明記、GT/予測選定なし。R-4重みと正式C0初期化を区別 |
| E6-8 | 設計/実装/検証/正式比較の完了を分離し、全27run/540validation/保存・指標・来歴を照合。全体最終整合・総括reportは後続 |

**同期**：Policy §7.5を新設し、§5.2・§7.4・§8の順序/保存整理の未決表記を参照へ変更。S6-3の主要graph/loss契約はI-5〜I-7と§3で確定していることを区別し、本番成立性は未検証。S6-4/5の詳細仕様とR-3参照資料はbyteを変えず引継ぎ、S6-6詳細版2と一緒に共有用に保存する。

**残課題と境界**：Step6設計全体の最終整合確認、最終報告書と実装引継ぎは後続。R-4の具体動画identity・実行上限、fixture/error code/ID、実時間・容量・利用枠は実行計画/実測で確定。今回の更新は文書と既存参照コピーのみで、研究コード変更・新規検証・GPU・forward・学習・private読取り・新集計・他チャット送信なし。S6-6採用だけで実装/学習を開始しない。

---

### 9.38 ソースを用いた総括報告・引継ぎ前の整合確認（2026-10-18、v1.72、静的確認）

**依頼**：「総括報告書・引き継ぎ文書作成のため、まずはソースにあるファイルを用いて整合確認」を受け、sourcesのファイル一覧・ZIPの階層を先に列挙し、選定文書・ソース・既存共有記録を照合した。詳細は`stage5_s5_19_0_consistency_audit.md`版1、36件の証拠とhashは`reference_manifest.json`、既存記録の構造照合は`record_crosscheck.json`。

**版の確認**：sources正本名のPolicy/管理は返却ZIPとbyte一致、管理v1.64で後続採用未反映。新しいarchive名のZIP内本文は10/11・v1.8。現行採用仕様は本チャットv1.71/Policy §7.5まで。ソースの古い未決表記を優先せず、履歴/根拠と現行を分離した。

**整合**：上位D-043のCE維持、動画単位C0、C1/C2四位置（SA3→FP1）、自己包含と除外独立、token32/4head、共通fusionと追加parameter、full-gradient/正規化A、M-1、27run/540epochと固定評価。sources PolicyのStep5評価/採否本文は最新採用版と一致。検証43項目・ID重複なし。R-3再実行41ID/30invocation全終了0、OOM1件をsummaryと照合。snapshotのwrapper/model_factoryはpreflight source hashと一致。

**指摘**：A-01版同期（高）。A-02 backbone詳細（nsample32等）のPolicy明記と構造hash/resume照合（高）。A-03 2列argmaxと単列p>0.5を有限精度で同義とする表記（中、実データ発生の観測ではない）。A-04旧S6-2章番号・外部outputs参照を同梱Policyへ統一（中）。A-05旧状態とPolicy詳細履歴の役割整理（低）。A-06旧S5-18の実サイズ/時間の参考値も併記（低）。Policyの数値や演算を本監査で無言に変更せず、具体補記案を監査書へ記録した。

**推奨補記**：既存backbone条件width32/expansion4/radius0.1/nsample32/sa_layers2/residual/GN8/dropout0等を継承表・active hashへ含め、同shapeでもradius/nsample違いを拒否する。labelの正本は既存2列確率argmax・2列同値backgroundとし、p>0.5は厳密相補性の数学説明に限定する案。後者は閾値近傍needs_reviewを変更せず、実装の意味を揃える。追加parameter・評価採否・27runを変える提案ではない。

**次**：指摘補正後に総括reportと実装引継ぎを作成し、Step6設計完了を判断する。今回の整合監査は実行検証ではなく、Step6全体の完了や実装/学習開始を宣言しない。sourcesは編集せず、研究コード変更・テスト・GPU・forward・学習・private binary読取り・新規private集計・他チャット送信なし。

---

### 9.39 整合監査の補正とsources正本同期（2026-10-18、v1.73、ユーザー指示の反映）

**ユーザー指示**：「補正、およびsource/下の文書の更新」を受け、実在フォルダ`sources/`のPolicy/管理書2MDを、補正後の現行採用仕様へ置き換えた。従前のread-only運用に対する今回の明示的更新指示の範囲として、この2MDだけを更新対象とし、ZIP・handoff・コード等は変更しない。更新前の2MDはoutputsの`before_source_update/`へ退避し、旧archive/返却ZIPも保持する。

| 指摘 | 補正内容 |
| --- | --- |
| A-01 | sourcesを本チャットの全後続採用を含むPolicy・管理v1.73へ同期。現行正本と旧ZIP履歴をREADMEで一意に指定 |
| A-02 | Policy §2.1へ既存backbone全設定を明記。width32/expansion4/radius0.1/nsample32/sa_layers2/residual/GN8等を継承し、active.backboneに解決済み全構成を含める。weight key/shapeが同じradius/nsample差も構造hashで拒否。V-CFG/V-SRへ適用 |
| A-03 | Policy §6.2/7.3とV-INF-5の実装規則を2列確率argmax・2列同値backgroundへ統一。p_femur>0.5は厳密相補性を仮定した数学説明だけ。閾値近傍不一致needs_review・許容差・採否数値は変更しない |
| A-04 | S6-4の現行参照を同梱Policy §7.2.1〜7.2.5等へ更新。S6-5/6確定後のgate/選定/保存参照を同期。旧履歴の参照は当時の記録として保持 |
| A-05 | Policy §1からR-3初回→再判断の詳細経緯を除き、現行許可境界/L-1へ再記述。詳細は管理書と元監査書に保持。§11に設計/本番検証/研究仮説を分けた現行リスク要約を追加 |
| A-06 | S6-5版3へ旧S5-18のcheckpoint約9.6MB/20epoch約4.6h等の文書実測を参考併記。S5-19への転用はせず、実容量/時間未測定の留保と50MiB説明例を維持 |

**版**：Policy（2026-10-18補正版、§2.1/§7.2.1追加明確化）、管理v1.73、S6-4検証仕様版5、S6-5資源計画版3、S6-6実施計画版3。schemaは未実装の`s519-state-v1`の完全な定義へ補記し、`s519-init-v1`の乱数式・生成順序は変更しない。実行済みS5-19本番checkpointの互換性を確認したわけではなく、本番runは未実施。

**維持**：C0、C1/C2全4位置、自己包含、幅32/4head、共通tokenizer/fusion、weighted CE/正規化A/full-gradient、M-1、全27run/540epoch、評価・採否の数値は維持。演算の数学的略記を実装正本へ揃える補正であり、閾値探索や新規実験追加ではない。元監査A-03の反例は理論的な有限精度例で、実入力/GPU観測ではない。

**確認/残課題**：補正後の文書間照合とsourcesコピーのbyte一致を確認する。総括report/実装引継ぎを作成してStep6設計の完了を判断する段階は後続。fixture/ID/error code/R-4動画identityと実行上限、実データ時間・容量・利用枠、全本番検証は未確認。今回の作業は文書・テキストコピーだけで、研究コード変更・新規検証・GPU・forward・学習・private binary読取り・新規データ集計なし。

---

### 9.40 補正後の軽い再監査・総括report/実装引継ぎ作成と設計完了（2026-10-18、v1.74）

**ユーザー指示**：「軽く再監査を行いつつ、問題がなければ総括報告書・引き継ぎ文書の作成に移る」を受け、sourcesの補正済み正本と詳細仕様を再照合した。A-01〜A-06は文書/仕様として反映済み、文書作成を阻む重大な不整合なし。参照先、版5/3/4、43検証ID、loss/評価/初期化/実施順と未確認境界を確認した。新規実験や論文再調査は行っていない。

**成果物**：`stage5_s5_19_0_report_to_policy_chat.md`版1、`stage5_s5_19_implementation_handoff.md`版1、`stage5_s5_19_0_final_consistency_check.md`版1、`stage5_s5_19_execution_schedule.csv`（36セグメント・27論理run・540予定epoch、全行planned）。総括report付録はPolicy §6.3〜6.6を正確に転記し、引継ぎでは実装境界・最初の静的確認・許可範囲・検証・成果物を明示。R-1/R-2共有JSON、R-3実例、旧監査/上位根拠を同梱した。

**完了判定**：Step1〜6を実装前調査・仕様策定として完了に更新した。S6-3の動画graph/lossの主要契約はPolicy §3/7.1に、他区分は§7.2〜7.5に対応。補正後再監査と成果物作成で設計ゲートを満たす。旧記録の当時の未決/進行中を消去しない。総括提出物は作成済み・未送信・未受入であり、管理側受入済みとはしない。

**未実施・後続**：本番model/Dataset/Trainer等の実装、V1〜V3/R-4、全9条件勾配/容量、実artifact内容、実時間/保存容量/利用枠、27runと性能採否は未確認。fixture/ID/error code/R-4具体identityと上限は実行計画で固定する。文書完了をGPU成立・context改善・実行許可へ読み替えない。

今回も文書と予定表の作成・既存記録コピーだけで、研究コード変更・モデル実行・GPU・学習・private H5/重み/予測binary読取り・新規private集計・他チャット送信・コミットはしていない。最新版AGENTS.mdのsources/読取専用指定に従い、今回のv1.74と完了状態のPolicyはoutputs内へ保存する。sources/は前回補正版のまま変更しない。手動置換する場合の対象は同名2文書。

---

## 10. 判断・方針変更の履歴

> この表は**決定が行われた時点**を記録する。管理側の承認がない提案は「提案中」とする。過去方針からの変更には、変更前・変更後・根拠を記す。

| 日付（JST） | ID | 区分／承認状態 | 内容 | 根拠・影響 |
| --- | --- | --- | --- | --- |
| 2026-10-09 | M-001 | 文書確認／調査初期方針 | S5-19-0ではarchitectureを事前固定せず、6段階で監査・比較し、実装承認前に報告する | 直接依頼書・handoff。今回の管理書作成時点 |
| 2026-10-09 | M-002 | 文書確認／継承事項 | base lossはCE、S5-18の採否は`keep_ce`。context有効性は未立証 | handoff記載D-043。一次管理書との照合は後日 |
| 2026-10-09 | M-003 | 調査記録／承認なし | 更新ZIPの10ファイルを一次静的監査。Step 1は進行中、完了チェックは未変更 | 共有ZIP、§4.3〜4.6のコード行番号。実装案の承認・コード実行ではない |
| 2026-10-09 | M-004 | 静的調査記録／承認なし | 新ZIPの必要ソース一式と公式PointNeXt→OpenPoints submodule固定commitへの到達性を確認 | §4.7。詳細監査・実機版一致は未確認、Step 1未完了 |
| 2026-10-09 | M-005 | 静的監査記録／承認なし | 実機PointNeXt/OpenPoints commitを受領。公式submodule pointerとの差と7主要ファイルのblob一致、OpenPoints内部shape・context範囲を確認 | §4.8。未検証箇所は保留。Step 1完了・architecture採用判断ではない |
| 2026-10-09 | M-006 | ユーザー指示／遵守 | ZIPの全ファイル名・構造を先に一覧し、その後必要コードのみ読み取る。`.pt`/`.h5`と不要なJSON/CSVは読まない | §4.8。以降の全段階でも適用 |
| 2026-10-09 | M-007 | 静的監査記録／承認なし | OpenPoints本体を変更せずdecoder最終・中間・bottleneck特徴を得られる経路を確認。S3DIS/GN転移の既存key契約とcontext新規keyの注意点を記録 | §4.9。実装・parity・GPU測定なし。挿入位置・context構造は未承認 |
| 2026-10-09 | M-008 | 静的監査記録／承認なし | 既存window内context（階層SA・GN統計）を分離。ラベル有効性`valid_mask`とpoint存在maskの混同によるtoken入力漏洩リスクを確認し、annotation非依存のpooling maskを必須検討項目に追加 | §4.10。構造採用決定・実機テストではない |
| 2026-10-11 | M-009 | コード静的監査記録／承認なし | S5-18固定launcher、クラス重み正規化CEとaccumulation、非空windowとaggregation来歴を確認。shape付き統合フローを完成 | §4.11。記録当時は上位管理原本未読。2026-10-11の追加読取りはM-010参照 |
| 2026-10-11 | M-010 | 上位文書3原本の直接読取り・整合確認／承認なし | 文書ZIPから全体管理記録、S5-18管理書、S5-18全体報告書の原本を確認。D-036・D-038〜D-043、CE維持、baseline固定条件、loss正規化、S5-19引継ぎを照合 | §4.12。これはv0.8時点の記録。残る原本はM-011参照。実行・実装承認にはならない |
| 2026-10-11 | M-011 | Step 1静的監査完了／実装承認なし | S5-16指定節・S5-17全体報告・S5-18詳細15.12〜15.17を上位3原本と追加照合し、旧prototypeの更新時差を明示。Step 1のチェックを完了 | §4.13。数値parity・VRAM・実機差分は未検証として別段階に留保 |
| 2026-10-11 | M-012 | Step 2着手／仮説検証未完了 | 評価レポート9.8〜9.14の既存所見を用いてFP/FN/disagreement等の観測・原因仮説・改善条件・反証を一次整理 | §5.1〜§5.3。新しい集計／JSON読取り／テスト実行なし |
| 2026-10-11 | M-013 | Step 2既存所見・反証条件の照合完了／実装承認なし | S5-14/S5-15一次報告の最新管理訂正を優先してFP/FN/不一致/位置×輝度/過学習/2領域/S5-18を照合。支持度と反証判定を定義しStep 2チェック完了 | §5.4〜5.6。S5-15 8.14の32.5%/67.5%、記憶・因果解釈の訂正を優先。研究JSON未読・新集計なし |
| 2026-10-11 | M-014 | Step 3一次文献調査着手／構造未承認 | PointNet系・Deep Sets・PPFNet・Set Transformer・Attention MIL・FiLM・時空間点群の原著者資料と公開実装を調査。C0/C1/C2とpooling/position/maskの解釈を整理 | §6.1〜§6.5。公式コードの該当関数のみ静的閲覧、研究ZIP JSON・ログ/privateデータ未読。Step 3継続中 |
| 2026-10-11 | M-015 | Step 3一次研究の比較精査完了／architecture未承認 | PPFNetのglobal max→concat→MLP、Set TransformerのSAB/ISAB/PMAとmaskなし実装、Attention MILのweighted poolingを原論文・著者コードで追加確認。token生成とwindow間通信を別設計として整理しStep 3チェック完了 | §6.6〜6.7。PPFNet原著コード未特定、時空間モデルは概念確認まで。公開資料のみ・実行なし |
| 2026-10-11 | M-016 | Step 3補足調査／architecture未承認 | 2023〜2026年のwindow/patch間共有、point-cloud video跨ぎ伝播、線形RNN・adapterを公開一次資料から追加確認。space patch分割と16-frame動画windowの差を明示 | §6.8。簡易サーベイ／実データ集計・実装・実行なし。Step 3完了状態とStep 4未着手を維持 |
| 2026-10-11 | M-017 | Step 4 C0設計案／実装未承認 | C0を「video-unit sampler・window独立forward・context/token/fusionなし」と定義。挿入位置AはC1/C2へ備える任意adapter境界であってC0の新規層ではない。backbone交換時の加工と比較単位を整理 | §7.1・§7.3・§7.4。PointNet++/PointNeXt/PTv3/Point-CSA公開一次資料、§4コード監査。Step 4未完了・学習条件はStep 5で未確定 |
| 2026-10-11 | M-018 | Step 4 C1設計案／実装未承認 | head直前`[N,32]`のmean+max token（d=32例）、leave-one-out他window均等mean（M=1 bypass）、concat+residual zero-init fusionを暫定第一案に整理。global-all mean/FiLM等は代替、backbone差し替えAPIとfull-gradient/VRAM留保も記録 | §7.5。Deep Sets/PPFNet/PointNeXt/FiLM/Attention MIL/Point-CSA原論文。Step 4・5は未完了、コード変更・実行・計測なし |
| 2026-10-11 | M-019 | **ユーザー方針に沿ったC1三分割設計案／実装承認とは別** | 旧C1最終feature案をC1-1とし、C1-2 Encoder bottleneck、C1-3 Decoder第1 FP後を同じtokenizer/LOO/fusionで追加。PointNeXt FPは補間だけでなくskip+MLP/Normを含むと確認。3条件の解釈・parameter差・backbone交換要件を記録 | §7.3・§7.5.9。OpenPoints `c237b59`とStage5 decoder patchの静的ソース。数値計測・実装・学習なし |
| 2026-10-11 | M-020 | **C1のsource/target分離とEncoder中間対照の必要性検討／実装未承認** | 原論文のglobal-to-localの戻し先を照合。C1-1/2/3ですでにhead前・decoder中間・bottleneckにfusionするため新規fusion位置の網羅は不要。E3 SA3とFP1が同じ座標・shapeであることから、E3 token→FP1へ融合するC1-4候補を提案。既存3armは維持、実施有無はStep 5で判断 | §7.5.10。PointNet Fig.2、PPFNet Fig.2、PointNet++ §3.4、Point-CSA要旨、PT-WNO arXiv要旨。計測・学習なし |
| 2026-10-11 | **M-021** | **ユーザー決定／C1の4arm試験枠を採用。確定方針正本の新設** | **C1-1・C1-2・C1-3・C1-4をすべて実験対象として採用**し、各source/targetとfusion後の継続段を確定。特にC1-4はE3取得→F1融合でありE3早期融合ではない。同時に`stage5_s5_19_policy.md`を現時点の確定仕様正本として作成し、今後は**改訂時に全文書き直す**。変更詳細は本管理書の§10・§13に残す | ユーザー2026-10-11明示指示。§7.5.11・新方針正本。tokenizer幅/pooling/LOO/fusionやC2/学習契約・実機実行は未承認 |
| 2026-10-11 | **M-022** | **ユーザー決定／C2基本方針と独立実験要因の分離** | **C2は自己windowを含む通常Self-Attentionを優先し、自己window除外は後続の独立要因として検証**。方式と参照範囲を同時変更して効果を混同しない。C1-1〜4のsource/target・採用状態を保持し、方針書を全文再記述 | 参照チャットのユーザー発言と今回の直接依頼、§7.6。C1平均範囲・C2詳細・学習評価契約は未確定。Step 4全体未完了。コード実行・学習・GPU・privateデータ読取りなし |
| 2026-10-12 | **M-023** | **Attention構造比較・推奨／未承認** | C2-S（Q/Kのみ、V=T）とC2-F（標準Q/K/V/O）を定義し、MHA演算とTransformer／SABブロックを区別。初回は標準MHA演算1回を共通fusionへ接続する案を推奨。Sは限定した重み付け比較候補として保持 | §7.7、Transformer原論文§3.1〜3.3、Set Transformer原論文§3.1と著者modules.py静的確認。採用決定なし、Policy未更新、実行・計測なし |
| 2026-10-12 | **M-024** | **自己window参照範囲の比較設計／未承認** | 初回は自己包含C1対通常C2、M=1は通常演算維持と層別解釈を第一候補として提案。共通バイパス案も比較。後続C2除外の再正規化、singleton参照先なし、M=2で選択が退化する点、overlap・間接自己情報の限界を整理 | §7.8。Deep Sets／Transformerを設計原理として参照。C1包含・M=1処理・C2詳細は未採用、Policy未更新、実行・集計なし |
| 2026-10-12 | **M-025** | **ユーザー決定／C1自己包含とM=1通常演算を採用** | §7.8推奨を採用。初回C1自己包含平均と通常C2の参照集合を揃え、M=1でもcontext/fusion維持・層別解釈。除外は後続の同じC2内比較。C1-1〜4保持、Policy全文再記述 | 今回の直接指示、§7.9。C2-Fは別の未採用提案、詳細評価・除外fallbackは未決、実行禁止維持 |
| 2026-10-12 | **M-026** | **C2位置・実験数の考察／未承認** | C2-1〜4のsource/target・経路・勾配・コストを整理。完全対応9条件を第一案、C2-3/4の7条件案を資源制約時の代替として提案。3/4優先、1/2後続という順序案 | §7.10、PN++原論文・Set Transformer・既存コード監査。新規OpenPoints固定commit Web取得失敗。C2位置・実施数・優先順未採用 |
| 2026-10-12 | **M-027** | **ユーザー決定／C2完全対応を採用** | C2-1〜4すべてを対応C1と比較する実験対象として採用。C0を含む9 architecture枠。C2-4はSA3取得→FP1融合。Policy全文再記述 | 今回の直接指示、§7.11。Attention詳細・実施順・seed／予算は未決、実行禁止維持 |
| 2026-10-12 | **M-028** | **共通tokenizer／fusion・コスト提案／未承認** | Mean+max→Linear→LNの1 token、d=32、h_f=32の2層残差MLP、GELU、最終層zero-initを第一案。情報保持限界、初回gradient遮断、parameter／MAC／activationと分割Linearの理論等価性を整理 | §7.12。PointNet／PPFNet／MIL／FiLM一次資料。研究実装・テスト・GPU・private読取り・新集計なし |
| 2026-10-12 | **M-029** | **ユーザー決定／共通tokenizer・fusionと事前概算を採用** | §7.12第一候補の1 token／mean+max→Linear→LN／d=32、32hidden GELU残差MLP、最終層zero-init、初回追加norm/dropout/gate・明示PEなしを採用。概算をテスト開始前の仮定とする | §7.13。C2-F値は条件付き、Attention未採用。初回context勾配ゼロ・性能未検証・実行禁止を維持。Policy全文更新 |
| 2026-10-12 | **M-030** | **Step 4残作業の整理／新規構造決定なし** | Attention基本演算・ブロック、境界mask、最終architecture／勾配／コスト整合を残作業とし、学習評価はStep 5、実装数値・検証／VRAM計画はStep 6へ分ける | §7.14。既存Attention第一候補を維持、Step 4未完了・Step 5／6未着手 |
| 2026-10-12 | **M-031** | **ユーザー決定／C2基本演算・幅・head・Config要件** | C2-F、Q/K/Vと入出力の全幅32、4 heads／幅8を採用。実装時に幅・head数をConfig等で変更可能、整除・接続整合と設定記録を要求 | §7.15。ブロック・bias/dropoutは未決、テスト開始承認ではない。Policyを現行全文更新 |
| 2026-10-12 | **M-032** | **Attentionブロックの考察／未採用** | MHA1回、追加token残差/LN/FFNなし、Q/K/V/O biasあり、Attention dropout=0・追加出力dropoutなしを推奨。既存token LN／point残差MLPを保持 | §7.16、Transformer原論文、Set Transformer既確認。新規構造採用なし、実装・実行なし |
| 2026-10-12 | **M-033** | **ユーザー決定／Token残差・追加LN・FFNとConfig切替** | 初回3要素オン、Configで個別オン／オフ可能。MHA1回・全射影biasあり・Attention dropout=0・追加出力dropoutなしを採用 | §7.17。具体的順序・LN個数・FFN詳細未決。旧C2値は小計、Policy全文更新。実装開始はしない |
| 2026-10-12 | **M-034** | **境界条件考察／未採用** | Stage実点mask、空window、動画token padding、M=0、異常値、overlap/tail、後続自己除外fallbackを分離。ブロック詳細と総コストの残作業を保持 | §7.18。実測・実装・テストなし、Step 4継続 |
| 2026-10-12 | **M-035** | **ユーザー決定／動画単位Batch・初回境界契約** | Batch Size=動画数（2は例）、同一動画の非空windowを動画単位で管理し動画ごとcontextを分離。§7.18初回境界推奨を採用 | §7.19、Policy更新。M=0のloss/update詳細はStep 5、後続除外fallback未決。実装・学習なし |
| 2026-10-12 | **M-036** | **Step 4未決再整理／提案** | ブロック処理順／残差／LNの具体化とFFN詳細が主要判断。Config切替論理と総コスト・勾配・9条件整合を完了条件として整理 | §7.20。Post-norm・LN2個・FFN128/GELU等は未採用。Step 4継続 |
| 2026-10-12 | **M-037** | **ユーザー決定／ブロック順序とFFN詳細** | Post-norm・MHA/FFN残差2箇所・追加LN2個、FFN32→128→32・GELU・biasあり・dropout 0を採用。初回C2総コストを更新 | §7.21、Policy更新。Configオフ時接続は未決、実装なし |
| 2026-10-12 | **M-038** | **Config切替の論理契約考察／未採用** | 3共通フラグ、加算だけ外す残差オフ、FFNオフは第2サブレイヤskip、Run単位固定・有効構造記録を推奨 | §7.22。全オフでもMHAを維持。初回全オン保持、Step 4継続 |
| 2026-10-12 | **M-039** | **ユーザー決定／Config切替・運用契約を採用** | §7.22全体推奨を採用。3フラグ共通適用、FFNオフ第2サブレイヤskip、Run固定、Resume／転移の明示、要求Configと有効構造の記録、境界維持 | §7.23、Policy全文更新。実装詳細はStep 6、実行なし |
| 2026-10-12 | **M-040** | **最終文書整合確認／Step 4完了** | 初回9条件・shape/式・Config全組合せ・境界・zero-init勾配・parameter/MAC・比較解釈を照合。初回主要構造判断を閉鎖、後続未決を分離 | §7.24。文書／理論スコープの完了、実装・実機parity・性能／VRAM検証ではない。Step 5／6未着手 |
| 2026-10-12 | **M-041** | **Step 5着手／学習比較契約提案・未採用** | 動画Batchと動画等重みlossを区別。クラス重み付き点寄与ΣS／ΣZを全9条件で維持するA案を第一候補、動画等重みB案を独立候補。Update／empty／端数・初期化・exposureと評価採否の順序を整理 | §8.4〜8.5、既存§4.11〜13監査を参照。Policy内容変更なし。研究実装・テスト・GPU・private読取り・新集計なし |
| 2026-10-12 | **M-042** | **ユーザー判断／全windowの動画損失和と共有graphを採用** | 同動画全windowのweighted CE寄与を合算後に正規化、全出力lossから送信側特徴へのcontext勾配を合算。C0にも同じloss集約単位。A/B正規化は別判断として未決 | §8.6、Policy全文更新。Backward API呼出し回数と目的関数を区別。初回zero-init勾配ゼロ、GT mask非使用等を保持。実装なし |
| 2026-10-12 | **M-043** | **Batch loss正規化の一次資料調査／推奨未採用** | PyTorch weighted CE mean、HFの可変長accumulation解説、McMahan2017のgroup重み分解を確認。A/B/C/D/Eと目的関数・尺度・effective group依存を整理。全Sv／全Zvで正規化するAを第一推奨 | §8.7。1有効動画/updateならA=B、dataset risk不偏性は保証しない。Policy変更なし、実行・集計なし |
| 2026-10-12 | **M-044** | **ユーザー決定／初回正規化AとB候補保持** | 全9条件で動画Sv／ZvをBatch・update group全体で合算するAを採用。B＝動画内正規化後の動画等重み平均を後続独立比較候補としてPolicyへ明記 | §8.8、Policy §3.2〜3.3。B実施・更新詳細・学習条件は未決。Policy現行全文更新、実装・実行なし |
| 2026-10-12 | **M-045** | **Step 5更新境界の考察／未採用** | Z=0 skip、mixed group、予定K訪問Batch境界、端数drop/repeatなし・epoch末flush、clip順序、成功update counter／scheduler、異常と通常skipの区別を推奨 | §8.9、PyTorch AdamW／zero_grad／scheduler公式。Scheduler種類・Batch Size/K未決、Policy変更なし、実装・実行なし |
| 2026-10-12 | **M-046** | **Step 5更新境界10項目のユーザー採用** | U5-1〜10を全採用。分母0skip、mixed保持、予定K訪問境界、端数実分母・epoch末解決、group clip、実更新counter／条件付きscheduler、異常停止・全epoch無教師停止を確定 | ユーザー採用指示、§8.10、Policy §3.4。具体的Batch／初期化／学習条件／予算は未決。旧提案保持、実装・実行なし |
| 2026-10-12 | **M-047** | **Batch・初期化・学習条件・予算調査／未採用** | Docs ZIP原本・Step 1・PointNeXt本文／補足／公式yaml・torch仕様を照合。B_v1/K2、学習開始前GN転移重み、共通初期tensor、AdamW1e-3／wd1e-4・一定LR、20epoch／paired seed案を推奨 | §8.11。16/8/tailは既確定維持。公開batchは動画batchでない。Policy内容変更なし、実装・実測・private読取りなし |
| 2026-10-12 | **M-048** | **Batch・window・学習条件・9条件3seed予算のユーザー採用** | B_v1/K2、16/8/tail維持、固定CE数値、AdamW1e-3/wd1e-4・一定LR・clip10・全体trainable・FP32・augmentationなし、9条件paired3seed×20epochを確定 | §8.12、Policy §3.5。42以外2seed、初期化元／詳細、評価採否・資源計画は未決。旧候補保持、実装・実行なし |
| 2026-10-12 | **M-049** | **固定seed42/100/200のユーザー採用** | 入力ミス低減のため42に加え100/200を固定。全9条件で共通使用、時刻由来のrun時生成・結果からの再選定なし | §8.13、Policy §3.5。27run予算保持、初期化詳細は未決、実装・実行なし |
| 2026-10-12 | **M-050** | **初期化元・詳細の判断事項提示／未採用** | 同じ学習開始前GN転移artifact、既存head/GN保持、state新規、共通初期tensor、torch標準Linear/MHA・LN eps、欠損停止をI-1〜7で推奨 | §8.14、Step1監査・S5-18正本・torch公式。既採用zero-init維持、checkpoint本文未読、Policyへ未決値を転記せず |
| 2026-10-12 | **M-051** | **初期化I-1〜7のユーザー採用** | GN転移初期artifact／既存headとGN値保持／新規state／共通初期tensor／標準Linear・MHA／LN eps1e-5／欠損停止を全採用 | §8.15、Policy §3.6。初期artifact実機検証・実装／parityはStep6、旧候補保持、private読取り・実行なし |
| 2026-10-12 | **M-052** | **評価・選択規則の判断事項提示／未採用** | AP／FPR動作点・動画/seed集約・固定epochと補助best・非悪化gate・M層別/過学習・C1/C2選択・欠測をE-1〜11で整理 | §8.16、sklearn公式定義。改善幅・同程度幅等は未決、S5-18数値を自動転用せず、評価・検定・新集計なし |
| 2026-10-12 | **M-053** | **非補間AP解説・粗い領域mask目的とDice評価の検討** | ユーザーの目的とDice追加意向を記録。APの順位／mask品質差、hard Dice＝同集約positive F1、点Diceとpixel/volumeの違い、領域許容の未定義を整理 | §8.17。AP/P/R/Dice/領域診断併用を推奨、評価仕様・採否未決、CE維持、Policy内容変更なし、実行／新集計なし |
| 2026-10-12 | **M-054** | **Stage5 ROI候補の役割・N×2出力維持の説明** | 大腿骨断面を覆うROI候補とStage6以降の輪郭処理構想を記録。既存point-wise head形状・確率mean・CEを維持。Point AP/Diceとframe ROI被覆／遠隔FP等を分離 | §8.18。ROI生成法・参照mask／許容・採否は未決、後段成功未実証。Policy内容変更なし、実装・実測・新集計なし |
| 2026-10-12 | **M-055** | **③評価・選択規則と④採否基準の総整理／未採用** | 履歴と確定仕様・S5-17原本を照合しC3-1〜11へ整理。ROI評価スコープ、AP/Dice/P/R、support・empty・FPR・Q/best・seed/動画paired・診断・欠測を③、数値gateを④へ分離 | §8.19。Policy内容変更なし。③④採用と整合確認後にStep5完了予定、評価・実装・新集計なし |
| 2026-10-12 | **M-056** | **③評価選択11項目と数値案のユーザー採用** | C3-1〜11と改善／非悪化／seed時点／退化／同程度／引渡し数値を全採用、Policy全文更新。④は最終判定順序・例外分岐の確認へ | §8.20、Policy §6.2〜6.6。数値は運用仮定、Step5継続・Step6未着手。履歴保持、実装／評価／新集計なし |
| 2026-10-12 | **M-057** | **④採否6項目のユーザー採用** | 判定順序／4状態、必須結果・集合、退化seed別例外、C1不在時C2、Q_max同程度集合とtie、結論／再実行を全採用 | §8.21、Policy §6.6。③数値維持、旧候補保持、実装／実測なし |
| 2026-10-12 | **M-058** | **Step5最終文書整合・仕様策定完了** | ①loss/更新、②Batch/学習/予算/初期化、③評価選択/数値、④採否手順を照合しStep5チェック完了。Step6へ実装／検証／資源計画を引継ぎ | §8.22、現行Policy。Step1〜5完了・Step6未着手。27run実行許可／評価実測の完了ではない |
| 2026-10-13 | **M-059** | **Step6着手・判断事項提示／未採用** | S6-1〜6で構成/interface、Config/state/RNG、video graph/loss、将来検証matrix／数値、資源／preflight、実施順／総括reportを整理 | §9.5、Step5確定Policy・Step1監査。Policy本文変更なし、実装／テスト／GPU／private読取り／新集計なし |
| 2026-10-13 | **M-060** | **Shared backboneのwindow投入考察／未採用** | Video Batchと内部window batchを分離、一括／小group／逐次／checkpointを比較。Padding監査とfull-gradient保存累積を説明し、b_w1基準＋将来checkpoint／同N並列の案を整理 | §9.6、torch公式。静的調査依頼案作成・未送信。Policy変更なし、実装・実測・新集計なし |
| 2026-10-13 | **M-061** | **逐次shared backbone基準のユーザー採用** | 単一moduleを全windowへ再利用、b_w1 padding-free逐次、全動画token後context／fusion／後段再開を採用 | §9.7、現行Policy。Checkpoint／同N並列は具体未決、実装・実測なし |
| 2026-10-13 | **M-062** | **現行collateの可変N Batch化再確認** | Shared ZIPの選定sourceからNmax padding／stack、fill値／num_points、wrapper mask非伝達、launcher B1要求、現行window sample単位を確認 | §9.8、参照source snapshot。実機最新版・padding実影響未測定、privateアクセス／実行なし |
| 2026-10-13 | **M-063** | **公式PointNeXt/OpenPointsの異N Batch化調査** | S3DIS固定N crop／不足時実点複製と標準stack、val B1、別concat／VariableSeg経路を確認。標準PointNeXt-Sのoffset/mask対応とは区別 | §9.9、公式GitHub master／db31e0d固定dataset。実機c237 dataset版一致は未確認、Policy変更／sampling採用／実行なし |
| 2026-10-13 | **M-064** | **Codex向け静的調査依頼の前提・文書同梱修正** | 既存ZIP既読／S5-19-0文書未読というユーザー補足を反映し独立依頼本文へ修正。現行Policyと管理書を同梱、既読ZIPは再添付しない | §9.10、依頼書・README。未送信、新規方針採用なし、Policy内容不変、研究実装／GPU／private読取りなし |
| 2026-10-16 | **M-065** | **共有backbone静的監査報告の受領、R-1の実行許可** | コード版の一致とOpenPointsのtree同一、decoderのリスト書換え、動画入力の最小構成、保存activationの理論係数、R-1〜R-4のデータ非共有条件を記録。R-1は集計スクリプトを用意し、未実行 | §9.11、監査報告版1。Policy内容変更なし（M-066で更新）。研究実装・GPU・private読取りなし |
| 2026-10-16 | **M-066** | **S6-1実装interface I-1〜I-9のユーザー採用** | 段階呼出しadapter、module所有・key、実在mask、内部0点の停止、動画単位sampler/collate、動画単位backward＋Z_Gの事後除算、checkpointなしの基準、Fusion Conv1d、構成時検査を採用。Policy §7.1を新設し、§3と§8を更新 | §9.12、Policy（2026-10-16）。`N_w<768`・checkpoint・S6-2〜6は未決。実装・テスト・学習の承認ではない |
| 2026-10-16 | **M-067** | **総括管理側第1監査への対応** | R-1スクリプトに、H5を開く前の契約・封印・role照合、固定error code、frame_orderの検証、needs_review、provenanceを実装した。Policy §1にR-1の限定許可、I-4（custom op前の検査、`256≤N_w<768`は未決）、I-5（全動画index、M=0の訪問）を補った。検証計画のB2〜B4を修正した | §9.13、報告書版4 §8。構文検査のみ。R-1は再確認待ち・未実行 |
| 2026-10-16 | **M-068** | **総括管理側第2監査への対応** | R-1でpinsのpathを固定して照合と来歴を一致させた（C1）。provenanceの失敗を固定エラー・H5読取り前の停止とした（C2）。依頼書を版2.1とし、hash一覧を補強した | §9.14、報告書版6 §10。構文検査のみ。R-1は最終確認待ち・未実行 |
| 2026-10-16 | **M-069** | **第3監査：R-1の実行準備を受け入れ** | C1・C2の解消を確認し、新たな実行阻害事項なし。既存の許可に基づきR-1へ進める。結果は完全なJSON・script_version 3・exit 0・status ok・usable trueの場合だけ受け入れる | 報告書§11。R-1は未実行。R-2〜R-4・実装・GPU検証・学習は含まない |
| 2026-10-16 | **M-070** | **R-1の結果を受領** | 受入れ条件をすべて満たした。train_core 144／630、validation 18／87でS5-18の記録と一致。M=0・N_w<768は0件。Σ_w N_wの最大は2,465,875（M_v=15）。checkpointなしの理論保存量は最大で約27〜28 GiB | §9.15、報告書§12。集計値だけを共有。J-1〜J-3は未採用。Policyの変更なし |
| 2026-10-17 | **M-071** | **J-1〜J-3の採用、R-2→R-3の順の承認** | `N_w<768`はcustom opの前に停止。checkpointの計測区間A／Bを定義。R-3（合成点群、計測専用harness、計画の事前確認）を承認し、その前にR-2を行う。R-2スクリプトを準備した | §9.16、Policy（2026-10-17）、報告書§12.4・§13。R-2は未実行。checkpointの採否・R-4・学習は未承認 |
| 2026-10-17 | **M-072** | **R-2の結果を受領** | `status=ok`。コード版は監査時と同一、torch 2.7.1+cu128、RTX 5090（31.35 GiB）。拡張binaryはrepository buildと同一。checkpointの`use_reentrant`の既定値は`None` | §9.17、報告書§14B（版11以前は§14）。データは読んでいない。次はR-3の計測計画 |
| 2026-10-17 | **M-073** | **R-3計測計画の作成** | 合成点群3規模×C0・位置1・位置2×checkpointなし／A／A＋B、較正、勾配一致の検査（揺らぎの基準と対照つき）、数値だけの出力。判断依頼K-1〜K-5 | §9.18、計画書版1、報告書§15。harness未実装、R-3未実行 |
| 2026-10-17 | **M-074** | **総括管理側監査（§14・§16）への対応** | R-1・R-2の結果JSONを専用ファイルに保全（R-1はhash一致で原本と同一）。R-2の解釈を訂正。R-3計画を版2へ改訂（E1〜E6、24条件、保留規則、保存手順）。報告書の§14重複を整理 | §9.19、報告書版12 §17、計画書版2。K-1〜K-5は判断待ち。R-3未実行 |
| 2026-10-17 | **M-075** | **R-3計画のK-1〜K-5のユーザー採用** | 管理側の推奨どおり採用（K-4はそのまま、K-1〜K-3は修正条件付き、K-5は初回基準として条件付き）。Policy §1に記録 | §9.20、計画書版2 §13、報告書§18。計画の再監査待ち。harness未実装、R-3未実行 |
| 2026-10-17 | **M-076** | **R-3計画の再監査への対応** | F1（G-sensの摂動を境界から離す）、F2（G-negの基準の統一）、F3（全ゲート通過を主計測の条件に、`not_run`の明示）を反映し、計画を版3へ。`non_allocator_used`は自動判定しない | §9.21、計画書版3、報告書§20。harnessの実装へ進める。R-3未実行 |
| 2026-10-17 | **M-077** | **R-3計測専用harnessの実装** | 計画版3に従い3ファイルを実装（手動実行・`CONFIRM_R3=1`、ゲート、`not_run`、run専用ディレクトリ、要約の照合）。本番packageと学習経路は変更なし | §9.22、報告書§21。構文検査のみ。harnessの監査待ち、R-3未実行 |
| 2026-10-17 | **M-078** | **harness実行前監査（G1〜G4）への対応** | invocation記録と終了コードの整合、非有限値のerror化、G-negを区間Bだけのcheckpointへ、結果行のschema検査、CPUの自己検査を追加。計画を版4へ | §9.23、報告書§23、計画書版4。再監査待ち。R-3未実行 |
| 2026-10-17 | **M-079** | **再監査（H1・H2）への対応** | `not_run`行のcheckをIDの種類に合わせ、自己検査に実際の停止経路を追加。CPUでhashを確定してからGPUへ転送し、OOMのschemaを段階別に。要約を別ファイルへ。計画を版5へ | §9.24、報告書§25、計画書版5。CPU自己検査・R-3は未実行 |
| 2026-10-17 | **M-080** | **実機でのCPU自己検査：全33ケースpass** | 結果管理・ゲート・schema・停止経路（H1）・OOMの段階別schema（H2）・非有限値（G2）がCPUで計画どおりに動くことを確認。harnessのhashは§25.1と一致 | §9.25、報告書§26。GPU計測（R-3）は未実行 |
| 2026-10-17 | **M-081** | **R-3の実行承認（報告書§27）** | H1・H2の修正とCPU自己検査を受け入れ、計画版5に基づくGPU計測への着手を承認。K0と全Gが通過した場合だけ主計測24条件を実行する。harnessのhashは§25.1と一致 | 報告書§27。結果は未受領。checkpointの採否・R-4・学習は未承認 |
| 2026-10-17 | **M-082** | **R-3 1回目：needs_review** | K0・G-parity・G-sensは合格。G-noiseが基準1e-5を超え（約5e-5、backwardのatomicAddによる揺らぎ）、G-ckptはinconclusive。G-negと主計測はnot_run | §9.26、報告書§28。K-5の再判断（案L-1〜L-3、推奨L-1）が必要 |
| 2026-10-17 | **M-083** | **L-1の採用（K-5の再判断）** | G-noiseを3回・3組に、G-ckptの全体の基準を揺らぎから求める閾値Tへ、G-sens(b)を1e-3へ。他の基準は変更なし。1回目は合格と読み替えない | §9.27、計画書版6、Policy §1、報告書§29。総括管理側の再確認待ち。harness未修正 |
| 2026-10-17 | **M-084** | **L-1の実装とJ1〜J3への対応** | G-noise 3回とT、G-ckpt・G-sens(b)のTによる判定、G-negの正常な対照へのTの照合付き引継ぎ（照合できなければ停止）、閾値項目のschema、自己検査22件の追加。計画を版7へ | §9.28、報告書§31、計画書版7。コード監査待ち。R-3の再実行は未実施 |
| 2026-10-17 | **M-085** | **改修後のコード監査（報告書§32）** | 計画版7に対する改修を確認。CPU自己検査（55件）と、その合格を条件とする新しいrunでのR-3の再実行を承認。§31.4の`None`に関する記述は補正（片側だけ`None`のケースは自己検査に含まれない） | 報告書§32、§31.4の補正。自己検査・R-3は未実行 |
| 2026-10-18 | **M-086** | **R-3 2回目：ok** | 全ゲート通過（G-ckptはT以内で一致、G-negは差1.81で検出）。Lのcheckpointなしは容量不足（P1 OOM、C0・P2は余裕<M_safe）、区間A・A＋Bは全条件で余裕22〜27 GiB、時間は約2倍 | §9.29、報告書§33。I-7の判断（M-1〜M-4、推奨M-1）待ち |
| 2026-10-18 | **M-087** | **I-7をM-1で確定** | 初回は全9条件・全学習動画でcheckpoint（C0は全経路、C1・C2は区間A、区間Bなし、規模による切替なし）。M-2は初回基準外。M-3は時間予算を圧迫する場合の将来の検討事項（条件付き） | §9.30、Policy §7.1 I-7、報告書§34。C1・位置3・4の成立は最終実装で確認 |
| 2026-10-18 | **M-088** | **静的監査報告の最終要約** | 報告書§36に、確定事項（I-1〜I-9、J-1、I-7のM-1、R-3の判定規則）、R-1〜R-3の実測結果とファイルhash、静的所見、未確認事項、残課題（S6-2・S6-4の原案はこのチャットで作成、R-4はS6-4の実装後の検証へ）、引き継ぐファイルをまとめた | 報告書版30 §36。次はS6-2・S6-4の原案 |
| 2026-10-18 | **M-089** | **S6-2・S6-4の原案を作成（未採用）** | S6-2：preset固定・上書き禁止、`s519_context`の下のmodule、無効moduleを作らない、初期artifactは`pointnext`部分へ厳密に読込み、module別の乱数、保存とresumeの規則。S6-4：V0〜V3の4段階・39項目と合格基準、C1・位置3・4の検証、R-4をV-INF-2として組込み | 原案`stage5_s5_19_0_s6_2_config_state_draft.md`（`67bb95b968ad6b38…`）、`stage5_s5_19_0_s6_4_verification_matrix_draft.md`（`fc0b9819420054ab…`）、報告書§37。総括管理側の監査待ち |
| 2026-10-18 | **M-090** | **S6-2・S6-4原案を版2へ（共有前監査§38の反映）** | K1：学習契約の照合。K2：resumeはepoch完了の境界だけ。K3：L-1は同じ初期state・fixtureの勾配比較だけに使い、更新後のparameter差は合否外。K4：seedで変わる部分の限定。K5：最終labelをL-a・L-b・L-cに分け、L-cは暫定needs_review。K6：リストの所有を定めた負例fixture。§38.3の補足も反映。S6-4は43項目 | 原案S6-2版2（`456ac686755741dc…`）、S6-4版2（`92315cae1bb5a8e7…`）、報告書§39。本チャットへ共有できる状態。原案は未採用 |
| 2026-10-18 | **M-091** | **S6-2の6項目をユーザー採用** | prefix・SHA-256専用乱数・初回preset固定・無効moduleなし・epoch完了resume・変更可能項目の限定を確定。原案の例示式／生成順序を固定し、初期artifactとresumeの厳密読込み・構造／学習契約照合をPolicy §7.2へ記載 | §9.31。S2-6はnum_workers固定へ限定。S6-4は未採用、実装・実行許可なし |
| 2026-10-18 | **M-092** | **S6-4へ着手、7判断の推奨案** | 原案43項目をS6-2確定契約と照合。forward数値・label保留・loss等価性・記録・時間・resumeの範囲・SA3 source負例必須化を提案。版3 §7に比較／gate補足 | §9.32。全て未採用、Policy変更なし、新規実行なし |
| 2026-10-18 | **M-093** | **S6-4の7項目採用と実例参照** | S4-1〜S4-7と整合補足をPolicy §7.3・検証仕様版4へ確定。R-3の2run各3結果・計画・自己検査転記を参照コピーし、名前・役割・hash・所在を明記 | §9.33。仕様確定、検証未実行。S6-5・S6-6は後続 |
| 2026-10-18 | **M-094** | **S6-5へ着手・資源計画7項目を提案** | 既存R-1/R-3と確定540epochから時間・保存の理論量を計算。正式第1epoch計測、25%予備、保存・RAM/disk・停止・M-3再検討を提案 | §9.34、資源計画原案版1。未採用、Policy変更なし、新規実行なし |
| 2026-10-18 | **M-095** | **S6-5の7項目をユーザー採用** | GPU/worker、正式初期9epoch計測、25%予備、540checkpointと予測選択保存、RAM/disk、停止・M-3条件を確定。Policy §7.4・資源計画版2へ反映 | §9.35。計画確定・実行なし。利用可能枠・実測値・S6-6は後続 |
| 2026-10-18 | **M-096** | **S6-6へ着手、実施順8項目を提案** | 実装依存順、V0〜V3gate、固定arm/seed順、初期9epochの再利用、epoch保存と復旧、共通修正、R-4対象、成果物/完了分離を具体化 | §9.36、実施計画原案版1。未採用、Policy変更なし、新規実行なし |
| 2026-10-18 | **M-097** | **S6-6の8項目をユーザー採用** | 実装/検証順、固定arm/seed順、27run計540epoch、保存manifest/復旧、共通修正、R-4選定、成果物/完了分離を確定 | §9.37、Policy §7.5、実施計画版2。実行なし。全体最終整合・総括reportは後続 |
| 2026-10-18 | **M-098** | **総括・引継ぎ前のソース整合監査** | 版差と36証拠を特定、主方針・既存R-3結果・固定評価の整合を確認。継承backbone/hash、有限精度label規則、参照整理等A-01〜A-06を記録 | §9.38、整合監査版1。補正案は未反映、Policy変更なし、新規実行なし |
| 2026-10-18 | **M-099** | **監査補正とsources正本同期** | ユーザー指示でA-01〜A-06を補正。backbone全構成/hash、2列argmax、現行参照/リスク/旧参考値を整合。sources2MDをv1.73採用状態へ更新し更新前コピー保持 | §9.39。詳細版S6-4=5/S6-5=3/S6-6=3。研究実行なし、最終報告は後続 |
| 2026-10-18 | **M-100** | **軽い再監査・最終文書作成・Step1〜6設計完了** | 監査補正の反映と現行仕様を照合、総括report/実装引継ぎ/予定表を作成。Policy/管理の進捗を設計完了へ更新 | §9.40。文書未送信・未受入、実装・検証・学習未実施 |
| — | — | 未記入 | `[次の判断・変更を追記]` | — |



## 11. 情報不足・矛盾・リスク台帳

### 11.1 現行リスクの要約（v1.73）

下の旧台帳は削除せず履歴として保持し、現在の状態は本要約とPolicyを優先する。

| 対象 | 設計・根拠上の状態 | 残る確認 |
| --- | --- | --- |
| U-01・U-48 | 実装返却監査/R-2で対象版/import等、R-1でM/点数分布を確認済み | 将来実行時の実環境再照合、拡張のbuild来歴の限界 |
| U-03・U-29・U-46 | M-1と全9条件の容量基準を確定。R-3はC0/C2位置1/2の合成で成立 | 本番全9条件・C1/位置3/4・実時間/容量は未確認 |
| U-06・U-07・U-09〜11・U-14〜16・U-23・U-25〜26・U-36〜40・U-42 | paddingなし/shape実在mask/16-8-tail、初期化/厳密load、4位置、自己包含、C2構造、正規化A等は設計確定 | 本番でのV1〜V3とparity、性能の確認 |
| U-28・U-45・U-47 | zero-initと勾配検証、list所有/負例、全9条件checkpoint検証を確定 | 本番の勾配・負例fixtureの識別力は未確認。R-3結果を代用しない |
| U-04・U-05・U-19〜20・U-27・U-44 | 希少骨点情報・shortcut・過学習・誤予測整合化は研究上の継続リスク | 採用済みStep5の27run評価で検証。有効性は未証明 |
| U-12・U-22・U-30〜35・U-41・U-43 | 経路/幾何/因子の意味を整理済み | 他backboneへの一般化、因果効果、物理FL等は未証明 |
| U-49 | R-1復元記録のbyte一致は確認済み | 来歴上の制約を保持。run専用保存で再発防止 |
| U-50 | R-3のL-1再実行で判定可能・gate通過を確認済み | 本番fixture/runtimeごとの揺らぎとTの再確認 |
| 整合監査A-01〜A-06 | §9.39で補正、§9.40で再監査・最終文書作成を実施 | 設計として完了。本番実装・検証は後続 |

### 11.2 当時の台帳（履歴を保持）


> **【現行判断への案内（v1.65）】**：以下の旧状態・旧提案は当時の記録として保持する。S6-2に関わるkey互換・初期値・sampler・保存／resumeの設計判断は§9.31／M-091、Policy §7.2を優先する。設計確定と実機での照合完了は区別する。

| ID | 事項 | 影響 | 解消方法・必要な共有／判断 | 状態 |
| --- | --- | --- | --- | --- |
| U-01 | 実機commitはユーザー申告で特定：PointNeXt=`b7ec10f`、OpenPoints=`c237b59`。公式PointNeXtのsubmodule pointer=`db31e0d`と異なるが、主要7ファイルは両OpenPoints commitでblob一致 | 他の依存・working tree・ZIPのGit同一性を無条件に仮定できない | §4.8参照。実機に未コミット差分がないことの追加確認は必要時のみ依頼。監査はc237b59を基準とする | 一部解消・留保 |
| U-02 | 全体管理記録・S5-18管理書・全体報告・S5-16指定節・S5-17全体報告・S5-18詳細15.12〜15.17を直接照合済み | Step 1の文書未到達ブロッカーは解消。旧hand-offの技術的前提と現行コードの差が判明 | §4.12〜§4.13参照。実測parityや新実験の承認とは無関係 | 解消（Step 1静的監査） |
| U-03 | full-gradient時の最大window数・activationメモリが未確認 | sampler / update / VRAM対策の成立性 | 既存共有情報を確認し推定。必要なら次段階preflightを**提案のみ** | 未解消 |
| U-04 | 1 token/windowで希少な大腿骨特徴を保持できるか不明 | tokenization設計とC1/C2の意味に影響 | 論文・機構・shapeから比較し、実証は後続実験へ留保 | 未解消 |
| U-05 | window contextの改善仮説、shortcut・過学習リスクは未検証 | 採否の過大評価リスク | 既存失敗像に対応させ、反証条件と事前評価を定義 | 未解消 |
| U-06 | paddingした点をPointNeXtの`pos/x`へ送り、`valid_mask`を渡さない | lossのignoreではSA/grouping/GNによるpadding影響を防げない。数値的影響度は未測定 | §4.9。padding-free連続window forwardを候補とし、実装後synthetic parityを計画（今回は実行しない） | 構造原因確認・数値未確認 |
| U-07 | evaluateの16/8/tail Trueとtrain CLI既定12/6に差がある | 実行条件の取り違えによる比較不公平リスク | `train_stage5.sh:245-247`でS5-18 launcherの指定経路16/8/tailを確認、S5-18管理書の固定条件（§4.12）とも整合。S5-19実行契約には明示する | S5-18整合確認済み・S5-19契約未固定 |
| U-08 | `normalize_xyz`を動画全体に適用してからwindowへ切り出す | `center=mean(xyz)`、`scale=max(||xyz-center||)`の動画単位正規化だが学習特徴共有とは異なる | `feature_normalization.py:28-38`とDataset/infer経路でコード確認。§4.9参照 | コード上解消 |
| U-09 | C0/旧モデルと新しいcontext付きmodelのcheckpoint load互換性 | `strict=True`や旧BN→GN転移の「全target key既存」前提がcontext新規keyで破れる | `pointnext.*`を保持し、旧backboneの初期化と新規context初期化を別契約化。§4.9.2 | 設計判断待ち |
| U-10 | decoder中間特徴の「読取り」と「途中融合」の実装境界 | 中間`f`の事後参照は容易だが、途中でcontextを使って後段FPを変更するなら追加のforward制御が必要 | §4.9.1、Step 4の挿入位置比較で扱い、実装後parityを課す | 挿入位置判断待ち |
| U-11 | `valid_mask`がteacher/label policy由来のannotation有効性とpadding箇所のFalseを兼用 | Context tokenのpoint maskへ流用するとGT由来情報への依存や推論時の不一致につながり得る | §4.10.2。実点の存在は`num_points`/`point_indices`に基づく別maskとして定義。Step 4でannotation非依存を固定 | 構造区別は確認済み・設計未固定 |
| U-12 | 階層SAの局所受容範囲とGNの全window統計の関係 | 「既存にglobal情報なし」という過大な断定やwindow-context効果の誤帰属 | §4.10.1。GNは分布統計でありexplicit global tokenではない。実効受容野の測定は後続へ留保 | 静的解釈を整理、実測は未確認 |
| U-13 | 文書ZIPから全体管理記録・S5-18管理書・全体報告書の3原本取得に成功 | 従来の資料未到達ブロッカーは解消。残る資料の照合はU-02で管理 | §4.12。研究ZIPの個別JSON・ログは未読 | 解消（3原本の所在・読取り） |
| U-14 | weighted CEの正規化量は有効点数ではなく`Σ class_weight[label]`（S5-18はsmoothing=0） | C0/C1/C2の動画単位更新でloss正規化方式を変えるとcontext効果との混同になる | §4.11.2。point-weighted、video-equalの契約と差異をStep 5で事前固定する | コード確認・比較仕様未決 |
| U-15 | frame_orderの空windowはDatasetとmodel forwardでは除外されるが、infer window_summaryには含まれ得る | token数M、mask、window_id、予測来歴の不一致 | §4.11.3。非空windowのtoken集合とwindow_idを明示し、将来のsynthetic testで確認 | コード確認・設計未決 |
| U-16 | S5-16 §8.4のbottleneck注入にはOpenPoints内部修正が必要という当時の見立てと、現行コードの`forward_seg_feat`により中間features取得可能という結果の差 | 旧仕様を黙って復活させると不要なforkや変更が生じる | §4.13。取得は内部修正不要、途中注入にはadapter/decoderのforward制御が必要。設計比較はStep 4で実施 | 差異を明示・挿入位置判断待ち |
| U-17 | S5-14初回報告の「単調な時間低下」と同一動画paired補足結果が異なる | FNの改善仮説の重みづけに影響 | 評価レポート9.8.2の後続の比較を優先。詳細なS5-14/15の定義をStep 2で必要な範囲確認 | 解釈更新済み・Step 2継続 |
| U-18 | S5-15旧8.12.21の32.5%/67.5%・過学習の機序などは後続8.14で表現訂正 | 旧数値の説明率の確定やcontext原因論への誤用リスク | §5.4で後続訂正を優先。数値は限定した軸の記述的旧run結果で、上限・下限・因果ではない | 解釈更新済み |
| U-19 | H4のFP/TN二値disagreementは大きく異なるが、露出回数とFPRは近接し、joint層別は未検証 | 不一致の減少をcontext成功と誤判定するリスク | §5.4〜5.5。C0/C1/C2では主指標と同時改善、誤りの一貫化の有無で検証。新規集計はS5-19-0ではしない | 既存証拠の範囲確定・改善効果未検証 |
| U-20 | 1 token/windowのmeanは希少femur特徴を薄め、max/attention poolingは背景artifactやvideo shortcutを増強する可能性 | C1/C2の情報保持比較、単純modelへの過大な期待 | §6.4〜§6.5。mean/mean+max/learned poolingをStep 4で限定比較し、GT mask非使用とpoint存在maskを契約化 | 文献からの類推・未検証 |
| U-21 | Set Transformer著者コードの`SAB/ISAB/PMA` forwardは可変Mのpadding maskを直接扱わない | 他動画混入・padding依存、公式コードを無調整で流用不可 | §6.3〜§6.4。S5-19用mask・相対位置・padding不変性を独自実装仕様・synthetic testへ | 公式コード確認・実装未着手 |
| U-22 | 動的点群向けのtime/space対応をpseudo-3D超音波へ流用すると時間・物理座標の意味を誤る | 時空間neighborやcausal recurrenceの不適切な導入 | §6.3〜§6.5。最初は軽量window token共有を比較し、motion依存の全面置換は保留 | 公開論文確認・適用未検証 |
| U-23 | PMA/MIL poolingとSAB/ISABの役割を混同すると、token化の差とwindow間通信の差を誤帰属する | C1/C2比較の公平性低下、M個のwindow別contextを失う恐れ | §6.6〜6.7。共通tokenizer＋共通fusionとcontext operator差をまず分離してStep 4/5で式・shapeを定義 | 論文・著者コードで区別、設計未固定 |
| U-24 | PPFNet著者公式コードを今回確証できていない（原論文の§4/Fig.2は確認済み） | 実装固有の詳細を確定したように扱うリスク | 原論文に書かれたglobal max→local concat→MLPに限って参照。Stage 5用設計は独自仕様としてStep 4に記す | 原論文で主要構造確認、公式コード未確認 |
| U-25 | C0に新しいlearnable projection/FiLMやtokenizerを加えると「contextなし」の対照が崩れる。video-unitへの変更だけでもupdate頻度・window exposureが変わり得る | C0/C1/C2と旧S5-18の差の原因を混同 | §7.4でC0を既存forwardのpass-throughとし、同一backbone系列で比較。sampler/update/exposureの正式条件はStep 5、parityはStep 6で事前計画 | 設計案記録・比較条件未承認 |
| U-26 | C1の他window mean（LOO）と全window global mean（自己token含む）は異なる介入。M=1時は自己poolingをcontextと取り違える | C1の原因解釈・C2対照のmask条件を変える | §7.5.3でLOOを暫定第一案とし、all-windowを代替として管理判断待ち。C2のself参照範囲もStep 4/5で揃える | 仕様提案・未承認 |
| U-27 | mean+max／1 tokenから希少femur特徴を復元する保証なし。overlap点重複・短tailのwindow等重みがglobal統計を偏らせる | C1のtoken有効性・shortcut／negative transferのリスク | §7.5.2/7.5.8。GT非依存poolingの原則、別条件の比較要否をStep 5へ。今回は新集計・実行なし | 仮説・未検証 |
| U-28 | C1のzero-init residualは初期logits parityを可能にするが、初回updateでtokenizer/前半fusionのgradientが原則ゼロ | full-gradient test解釈と学習立上りに影響 | §7.5.4/7.5.8。初回と最後層更新後のgradient-flow確認をStep 6で計画。near-identity初期化は代替 | 仕様提案・未測定 |
| U-29 | C1で全windowのbackbone activationをfull-gradient保持する負担・M分布／N分布の極値が未計測 | VRAM不足・更新単位変更・recomputeの必要性 | §7.5.7。Step 6で理論見積りと後続preflight設計のみ実施、停止条件とcheckpointingを検討 | 設計上の主リスク・未測定 |
| — | `[追加]` | — | — | — |

| U-30 | C1-1/2/3は特徴取得位置とfusion位置、後続FP段数を同時変更 | 性能差を「Decoderの補間前後の特徴品質差」だけと誤帰属する | §7.5.9。3条件の比較は統合architectureのablationとして評価。後続のtoken source固定fusion実験が必要なら別途承認 | 構造差を明示、実証未実施 |
| U-31 | 各段のnative channelが32/512/256で追加parameterも5,280/67,200/34,176（`d=h=32`例） | 容量・optimization・過学習・activation差が挿入位置効果と混ざる | §7.5.9。固定可能な共通条件を維持し、parameter差を主比較に併記。必要なら同容量controlは別途計画 | 概算のみ・実測なし |
| U-32 | C1-2/3のcontextが後続FPの補間・skip・GroupNormを通過する | contextが減衰・変形または強化される可能性、parity・勾配・VRAM増 | §7.5.9。FP再開、skip preservation、zero-init identityと他window gradientの後続synthetic計画 | 静的に経路確認、振る舞い未検証 |
| U-33 | 「Encoder bottleneck」「第1 FP後」等のstage概念はbackboneを交換すると同一構造で対応できるとは限らない | PTv3や他segmentation backboneへの移植で比較意義が変化する | §7.5.9。最深／中間復元／head直前の**意味的段階**を各モデルで定義し、座標対応・復元・再開可能性を実装時に監査 | interfaceの要件を記録・未実装 |
| U-34 | C1-1/2/3のsourceとfusion先が同時移動するためDecoder補間の情報変化と融合深度の差を分離できない | 段間の単純優劣から原因を誤帰属する | §7.5.10〜11。**C1-4（E3取得→FP1融合）をユーザーが試験対象として正式採用**。C1-3との比較ではfusion位置を固定するがgradient差は残る | **4armの試験対象化は決定済み**・有効性未検証 |
| U-35 | SA3/FP1の点位置・幅が一致する性質はPointNeXt-S当該構成に依存。SA3早期融合はSA4まで変化させる | 他backbone移植や比較の因子固定に失敗する | §7.5.10〜11。C1-4の**E3読取り→FP1融合**を固定。E3-earlyは不採用。PTv3等では対象stageの座標対応・channelを別途監査 | **PointNeXt-Sでのarm定義は決定済み**・他backbone未検証 |


| U-36 | C1-1〜4の**source/target試験枠のみ採用済み**だが、旧研究管理書にはtokenizer/LOO/fusionの未承認設計値やC1-4「候補」の当時記録が存在 | 古い暫定値・候補状態を現在の採用済み仕様と混同する | 現行の確定値は`stage5_s5_19_policy.md`と§7.5.11/M-021を優先。今後の方針改修は**方針書を全文再記述**、経緯は本書§10／§13に追記 | 正本の役割を固定・詳細仕様は今後決定 |

| ID | 事項 | 影響 | 解消方法・必要な共有／判断 | 状態 |
| --- | --- | --- | --- | --- |
| U-37 | 自己除外平均C1対自己包含通常C2では方式と参照範囲が同時に変わる | 差を平均対Self-Attentionだけに誤帰属する | §7.6／M-022。主比較は参照範囲を揃え、除外は同じC2での後続比較に分離。旧U-26のLOO第一案は当時の未承認履歴 | 分離原則確定・C1平均範囲と具体的比較契約は未確定 |
| U-38 | 旧「C2未検討」表記や参照チャットのC2-1〜4提案と現行判断が混在する | 基本方針の確定を詳細構造・全条件実施の承認と誤認する | 方針正本と§7.6／M-022を優先し旧履歴を保持。通常C2優先と除外の独立検証のみ確定 | C2基本方針確定・詳細／Step 4全体未完了 |

| ID | 事項 | 影響 | 解消方法・必要な共有／判断 | 状態 |
| --- | --- | --- | --- | --- |
| U-39 | MHAとSABを同一視、S対Fを参照先選択だけの比較と解釈し得る | 射影・head・残差・LN・FFNの効果を誤帰属する | §7.7で演算／ブロックを分離、著者コードと標準式の差を明記。single-headの線形吸収可能性も留保 | 構造比較済み・採用未決 |

| ID | 事項 | 影響 | 解消方法・必要な共有／判断 | 状態 |
| --- | --- | --- | --- | --- |
| U-40 | M=1でC1/C2を動かしてもwindow間通信はない。除外C2には参照先がない | 自己特徴処理とwindow間共有・除外効果を混同 | §7.8。通常演算維持／共通バイパスを比較し、層別解釈・除外fallbackをStep 5／6で固定。異なるrun間のparityを保証しない | M=1処理未採用・評価契約未確定 |
| U-41 | 自己window除外後もoverlap point、Query/local feature、残差や多層間接経路に自己情報が残る | 自己情報の全面削除と誤解する | §7.8。Key/Value参照集合の変更として定義し、複数tokenではwindow block maskを指定。M=2のAttention選択退化も記録 | 意味を整理・詳細実装／後続実験未確定 |

| ID | 事項 | 影響 | 解消方法・必要な共有／判断 | 状態 |
| --- | --- | --- | --- | --- |
| U-42 | C2をC1最良位置だけに限定すると方式×位置を見落とし得る | 比較範囲の過大な一般化・validation選択依存 | §7.10の全4対応案／事前指定3/4縮小案を比較し、対象・予算・選択規則を固定 | C2位置／実験数未決 |
| U-43 | 取得・融合段・幅・後続FPが同時に変わり、VRAMは注入点数だけで決まらない | 位置の因果効果・資源節約を誤断定 | 対応C1/C2を主比較、3/4でsource比較。Full-gradient資源計画はStep 6 | 理論整理のみ・実機未測定 |

| ID | 事項 | 影響 | 解消方法・必要な共有／判断 | 状態 |
| --- | --- | --- | --- | --- |
| U-44 | Mean+maxと32ch圧縮で希少骨特徴を保持できる保証なし、max各channelは別点由来 | Artifact・shortcut・情報損失 | §7.12／7.13。Learned／複数tokenは独立後続要因。GT mask非使用 | M-029で構造採用済み／性能未検証、リスク継続 |
| U-45 | Zero-init fusionは初回context勾配を止め、hidden32は更新subspaceを制限 | Full-gradientの誤解、立上り・容量制約 | 初回／W2更新後を分けたStep 6検証計画。初期identityと訓練後C0一致を区別 | M-029で初期化採用済み／理論導出のみ、実機検証未実施 |
| U-46 | Parameter・MAC・注入点数が小さくても全VRAMを保証しない | 実機OOM・速度見積りの過大解釈 | §7.12／7.13の事前仮定とbackbone保存量を分け、分割Linear等の実装判断・実測は後続 | 事前概算の利用採用／実機未測定・資源計画未確定 |
| U-47 | `PointNextDecoder.forward`が呼出し元の特徴リストを同じshapeで上書きする | 位置4のSA3取得・再開・checkpointの再計算で、エラーなしに値が変わり得る | Policy §7.1のI-1・I-7でリストのコピーとSA3の事前参照を必須化。GPU合成検証で回帰テスト | M-066で契約化、検証は未実施 |
| U-48 | 動画ごとのM_v・Σ_w N_w・小window（N_w<768）の件数が未記録 | Full-gradientの成立性、checkpointの要否、I-4の閾値を判断できない | R-1の集計値（§9.11）。結果を受けてI-4の残りとS6-5を判断 | R-1で解消（§9.15）。動画単位の規模が判明した。残る資源判断はR-3（J-2） |
| U-49 | R-1の結果ファイルは、`.tmp/log.txt`の上書きで一度失われ、セッションの読取り内容から書き戻したもの | 実機から直接保存した原本ではない | 総括管理側が記録したSHA-256と完全一致することで、byte単位の同一性を確認（§9.19）。以後はrun専用ファイルへ保存し、上書きしない | 同一性は確認済み。来歴の制約として記録を残す |
| U-50 | 勾配比較の全体の基準1e-5が、このruntimeのbackwardの揺らぎ（約5e-5）より小さい | checkpointの正しさ（G-ckpt）を判定できず、主計測へ進めない | K-5の再判断（報告書§28.4、案L-1〜L-3）。計画の別版と新しい実行で判定し、今回の結果を事後に合格としない | 解消：R-3の2回目でG-noise・G-ckpt・G-negが判定でき、全ゲート通過（§9.29） |

## 12. 最終報告への引継ぎ・完了ゲート

### 12.1 報告書へ必ず引き継ぐ内容

`stage5_s5_19_0_report_to_policy_chat.md`に、以下を整理して集約する。

1. 受領時HEAD・読んだ資料とコード・確認不能なもの。
2. 現行Stage 5 / PointNeXt-Sのshape・point対応付き構造図と旧prototypeとの差。
3. 既存失敗像／context仮説／反証条件。
4. 一次文献と公式実装の根拠、今回のpseudo-3D超音波との相違。
5. C0/C1/C2と必要最小限の代替案：式・shape・token・position・fusion・gradient・挿入位置、推奨順位。
6. PointNeXt固有adapterとbackbone非依存interface、PTv3等への差し替え可能性。
7. parameter・計算時間・activation/VRAMの**推定**とその前提。
8. 公平な比較契約、評価・採否案、parity / synthetic test・将来のCPU/GPU preflight計画。
9. 未確定事項、管理チャット・ユーザーに求める判断（**各項目に選択肢・推奨・影響**）、S5-19の仕様固定に必要な条件。

### 12.2 S5-19-0の完了判定

- §3の6段階が根拠付きで完了し、§4〜§9の記録欄と§11の未解消事項が整理されている。
- 複雑な構造を先に正解として置かず、**第一候補と代替案を理由つきで提示**している。
- 不明なコード挙動や未実測の性能・VRAM値を断定せず、確認可能な根拠へ追跡できる。
- 最終報告書を作成し、**管理側が次の仕様確定・実装計画の判断に利用できる**状態にする。
- **S5-19本番の実装・V1〜V3/R-4・正式学習は行っていない。** 限定許可された既存R-1〜R-3は別記録として受領済み。設計完了は実装開始・context性能採用を意味しない。

**最終報告書の作成日／版／提出状態**：2026-10-18 JST、版1、作成済み・未送信・未受入。実装引継ぎ版1を併作。Step1〜6は設計として完了（§9.40）。

**管理チャットからの回答・承認待ち事項**：設計受入、実装範囲と段階別実行範囲、R-4の具体対象/上限、初期9epochの実行枠とその後の予算。既に許可された範囲の再承認は求めず、実際の範囲を照合する。今回の文書を他チャットへ送信していない。

---

## 13. 文書更新履歴

**最新更新：v1.74（2026-10-18 JST）**。§9.40／M-100に軽い再監査、総括report/実装引継ぎ/予定表作成とStep1〜6設計完了を記録。Policyと進捗/完了ゲートを同期。実施計画版4の状態表示を更新。未実測/未受入/実行境界を保持。文書操作のみ。

**v1.73更新記録（2026-10-18 JST）**。§9.39／M-099にA-01〜A-06補正とsourcesの2正本同期を記録。更新前退避を保持。Policy現行事項化、S6-4版5/S6-5版3/S6-6版3へ参照・規則を同期。§11の現行リスクと履歴を区別。研究実行なし、総括reportは後続。

**v1.72更新記録（2026-10-18 JST）**。§9.38／M-098でsourcesを用いた整合監査を記録。版差、主方針/結果の整合、6指摘と補正案を記載。証拠36件・hash・既存記録照合を別保存。Policy未変更、Step6最終文書化は継続。静的確認と文書操作だけを実施。

**v1.71更新記録（2026-10-18 JST）**。§9.37／M-097でE6-1〜E6-8採用を記録。Policyを現行確定仕様として全文保存し§7.5新設、未決境界を整合。実施計画版2へ同期。S6-4/5仕様・R-3参照を引継ぎ。Step6全体の最終整合・総括reportは後続。文書操作のみ。

**v1.70更新記録（2026-10-18 JST）**。§9.36／M-096にS6-6の8項目・整合・限界を記録。実施計画原案版1を作成。Step6進行中、Policy変更なし、文書操作のみ。

**v1.69更新記録（2026-10-18 JST）**。§9.35／M-095でS5-1〜S5-7採用を記録。Policyを現行確定事項として全文保存し§7.4新設、num_workersと未決境界を整合。資源計画版2へ確定表記を同期。S6-4・R-3参照を引継ぎ。文書操作のみ。

**v1.68更新記録（2026-10-18 JST）**。§9.34／M-094でS6-5着手・理論量・7提案・限界を記録。資源計画原案版1を作成。Policy変更なし、文書と既存値の理論計算のみ。

**v1.67更新記録（2026-10-18 JST）**。§9.33／M-093でS4-1〜S4-7採用を記録。Policyを現行確定仕様として全文保存、§7.3新設と未決境界を整合。検証仕様版4へ原案表記・gateを統一し、R-3実例9ファイルを参照用同梱。文書操作・既存記録コピーのみ。

**v1.66更新記録（2026-10-18 JST）**。§9.32／M-092にS6-4の着手・未採用推奨・S6-2との照合を記録。検討版3を別保存。Policy更新なし、文書操作のみ。

**v1.65更新記録（2026-10-18 JST）**。§9.31／M-091でS6-2の6項目採用・理由・原案との差を記録。Policyを現行確定事項として全文保存し、§7.2を新設、§8の未決境界と参照を整合。sources・ZIP・旧提案は保持。S6-4・資源・実施順は後続。文書操作以外の新規実行なし。

**v1.64更新記録（2026-10-18 JST）**。M-090として、共有前監査（報告書§38）を反映したS6-2・S6-4原案の版2を記録した。

**v1.63更新記録（2026-10-18 JST）**。M-089として、S6-2・S6-4の原案の作成を記録した。

**v1.62更新記録（2026-10-18 JST）**。M-088として、静的監査報告の最終要約（§36）の追加を記録した。

**v1.61更新記録（2026-10-18 JST）**。§9.30／M-087でI-7のM-1による確定を記録し、Policy §7.1 I-7・§3.5・§8を更新した。§9.5のS6-5に時間予算の追記を加えた。冒頭の状態・案内を更新した。

**v1.60更新記録（2026-10-18 JST）**。§9.29／M-086に、CPU自己検査とR-3の2回目の結果を記録した。U-50を解消とした。冒頭の状態・案内を更新した。

**v1.59更新記録（2026-10-17 JST）**。M-085として、報告書§32のコード監査と、自己検査・R-3再実行の承認を記録した。冒頭の状態・案内を更新した。

**v1.58更新記録（2026-10-17 JST）**。§9.28／M-084で、報告書§30への対応とharnessの改修を記録した。冒頭の状態・案内を更新した。Policyの変更なし。

**v1.57更新記録（2026-10-17 JST）**。§9.27／M-083でL-1の採用を記録し、Policy §1と計画書（版6）を更新した。U-50の状態を更新した。冒頭の状態・案内を更新した。

**v1.56更新記録（2026-10-17 JST）**。§9.26／M-082にR-3の1回目の結果を記録した。§11にU-50を追加した。冒頭の状態・案内を更新した。

**v1.55更新記録（2026-10-17 JST）**。M-081として、報告書§27によるR-3の実行承認を記録した。冒頭の状態・案内を更新した。

**v1.54更新記録（2026-10-17 JST）**。§9.25／M-080に、実機でのCPU自己検査の結果を記録した。冒頭の状態・案内を更新した。

**v1.53更新記録（2026-10-17 JST）**。§9.24／M-079で、再監査（報告書§24）への対応を記録した。冒頭の状態欄を現状に統一し、案内を更新した。Policyの変更なし。

**v1.52更新記録（2026-10-17 JST）**。§9.23／M-078で、harness実行前監査（報告書§22）への対応を記録した。冒頭の状態・案内を更新した。Policyの変更なし。

**v1.51更新記録（2026-10-17 JST）**。§9.22／M-077でR-3の計測専用harnessの実装を記録した。冒頭の状態・案内を更新した。Policyの変更なし。

**v1.50更新記録（2026-10-17 JST）**。§9.21／M-076で、R-3計画の再監査（報告書§19）への対応を記録した。冒頭の状態・案内を更新した。Policyの変更なし。

**v1.49更新記録（2026-10-17 JST）**。§9.20／M-075でK-1〜K-5の採用を記録し、Policy §1のR-3の項に追記した。冒頭の状態・案内を更新した。

**v1.48更新記録（2026-10-17 JST）**。§9.19／M-074で、総括管理側の監査（報告書§14・§16）への対応を記録した。§9.17の解釈を訂正し、報告書の参照を§14Bへ改めた。§11にU-49を追加した。冒頭の状態・案内を更新した。Policyの変更なし。

**v1.47更新記録（2026-10-17 JST）**。§9.18／M-073でR-3の計測計画の作成を記録した。冒頭の状態・案内を更新した。Policyの変更なし。

**v1.46更新記録（2026-10-17 JST）**。§9.17／M-072にR-2の結果を記録した。冒頭の状態・案内を更新した。PolicyのR-2の項に、実施済みと記録先を追記した。

**v1.45更新記録（2026-10-17 JST）**。§9.16／M-071で、J-1〜J-3の採用とR-2→R-3の順の承認を記録し、Policyの§1・§7.1 I-4・I-7・§8を更新した。R-2スクリプトを準備した（未実行）。冒頭の状態・案内を更新した。

**v1.44更新記録（2026-10-16 JST）**。§9.15／M-070にR-1の結果を記録し、U-48を解消とした。判断事項J-1〜J-3を提示した。冒頭の状態・案内を更新した。Policyの変更なし。

**v1.43更新記録（2026-10-16 JST）**。M-069として、第3監査（報告書§11）によるR-1実行準備の受け入れを記録した。冒頭の状態・案内を更新した。R-1は未実行。

**v1.42更新記録（2026-10-16 JST）**。§9.14／M-068で、第2監査（報告書§9）の残件C1・C2に対応した（R-1 script_version 3）。依頼書は版2.1とした。冒頭の状態・案内を更新した。Policyの変更なし。R-1は未実行。

**v1.41更新記録（2026-10-16 JST）**。§9.13／M-067で、静的監査報告§7（総括管理側の第1監査）に対応した。R-1スクリプトを修正し、Policyの§1・§7.1 I-4・I-5・§8を更新し、依頼書に案内を追記した。冒頭の状態・案内を更新し、構文検査とテストを区別した。R-1は未実行。

**v1.40更新記録（2026-10-16 JST）**。§9.11／M-065で共有backbone静的監査報告（版1）を受領し、R-1〜R-4のデータ非共有条件とR-1の実行許可・集計スクリプトの準備を記録した（未実行）。§9.12／M-066でS6-1のI-1〜I-9をユーザーが採用し、Policyへ§7.1を新設、§3.1〜3.5の分母取得の記述と§8を更新した（2026-10-16）。§11にU-47・U-48を追加。冒頭の状態・案内、§3のStep6、§9.1を更新。研究実装の変更・テスト・GPU・private読取り・新集計の実行なし。

**v1.39更新記録（2026-10-13 JST）**。§9.10／M-064でCodex実装チャットは既存ZIP既読・S5-19-0文書未読との前提を反映し、最新版2文書を同梱する静的依頼一式を作成。既読ZIP再添付なし・未送信。Policy内容不変、逐次基準保持。実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.38更新記録（2026-10-13 JST、調査記録）**。§9.9／M-063で公式S3DISの固定N crop／実点複製、default stack、val B1、別concat／VariableSegを静的確認。標準PointNeXt-Sのmask-aware異N対応とは区別、実機dataset版一致未確認。Policy変更なし、逐次基準保持。実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.37更新記録（2026-10-13 JST、確定・確認記録）**。§9.7／M-061で逐次shared backbone基準を採用しPolicy全文更新。§9.8／M-062で現行sourceのNmax padding／mask非伝達／B1 launcherとwindow sampleを再確認。Step6進行中、Checkpoint／同N並列具体未決、実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.36更新記録（2026-10-13 JST、当時の考察）**。§9.6／M-060でshared backboneのwindow投入、padding、graph保存累積、checkpoint／同N並列候補と静的調査依頼案を整理。当時具体案未採用・Policy本文変更なし。逐次基準の後続採用はv1.37／§9.7。依頼未送信、実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.35更新記録（2026-10-13 JST、着手記録）**。§9.1／9.5・M-059でStep6着手とS6-1〜6の判断事項を記録。Step1〜5完了を維持、Step6進行中。具体案未採用・Policy本文変更なし、旧履歴保持。実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.34更新記録（2026-10-12 JST、確定判断）**。§8.21／M-057で④採否6項目を採用、Policy全文更新。§8.22／M-058で①〜④の最終文書整合を確認しStep5完了、冒頭／§3／§8.1状態更新。当時Step1〜5完了・Step6未着手、後続着手はv1.35／§9.5。旧履歴保持、実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.33更新記録（2026-10-12 JST、当時の判断）**。§8.20／M-056で③評価選択11項目と数値案の採用を記録し、Policy全文更新。数値gateも確定扱い、当時は④の最終判定順序・未観測／欠測／C1不在／tie確認待ち。後続完了はv1.34／§8.21〜22。Step6未着手、実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.32更新記録（2026-10-12 JST、当時の提案）**。§8.19／M-055で③評価・選択契約C3-1〜11と④数値採否を再整理。S5-17文書の評価定義／限界を再確認。当時は未採用、Policy内容変更なし。後続採用はv1.33／§8.20。Step5は③④の確定・整合後に完了予定、実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.31更新記録（2026-10-12 JST、当時の説明）**。§8.18／M-054でStage5は大腿骨断面を覆うROI候補、Stage6以降に輪郭処理というユーザー構想を記録。既存N×2出力・確率mean・CE維持、point評価とROI評価の違いを整理。ROI生成・参照・許容・採否は未決、Policy内容変更なし。実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.30更新記録（2026-10-12 JST、当時の考察）**。§8.17／M-053で非補間APの解説・ユーザーの領域mask目的・Dice評価意向を記録。Dice＝同対象positive F1、空間許容とは別、point/pixel/voxelとignoreの区別を整理。評価仕様未決、Policy内容変更なし。初回9条件・学習・初期化・固定seed42/100/200・27run維持。実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.29更新記録（2026-10-12 JST、当時の判断）**。§8.15／M-051で初期化I-1〜7採用を記録しPolicy全文更新。§8.16／M-052で評価・選択規則E-1〜11を推奨未採用として整理。Step5の現行状態／比較表を更新、旧提案・履歴を保持。初回9条件・学習設定・固定seed42/100/200・27runを維持。Step5継続、Step6未着手、実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.28更新記録（2026-10-12 JST、当時の判断）**。§8.13／M-049で固定seed42/100/200のユーザー採用を記録しPolicy全文更新。§8.14／M-050で初期化元・詳細I-1〜7を推奨未採用として整理。後続採用はv1.29／§8.15。初回9条件・学習設定・27run予算保持。Step5継続、Step6未着手、実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.27更新記録（2026-10-12 JST、確定判断）**。§8.12／M-048でBatch・window・推奨学習条件・全9条件paired3seed×20epochのユーザー採用を記録。Policyを現在の確定事項のみで全文更新、旧提案・1seed候補を履歴保持。当時は初期化元／追加2seed値／評価採否／資源計画が未決。Seed値の後続確定はv1.28／§8.13。Step5継続、Step6未着手、実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.26更新記録（2026-10-12 JST、当時の提案）**。§8.11／M-047でBatch・window・初期化・学習設定・epoch／seed予算を原本と公開一次資料から調査し、第一候補と代替・限界を記録。当時は提案未採用、Policy内容変更なし。後続採用範囲はv1.27／§8.12／M-048。Step5継続、Step6未着手、実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.25更新記録（2026-10-12 JST、確定判断）**。§8.10／M-046で更新境界U5-1〜10のユーザー採用を記録し、Policyを確定事項のみで全文更新。分母0／mixed／端数／epoch／clip／scheduler・counter／異常・全epoch無教師の処理と記録を確定。具体的Batch／初期化／学習条件／予算は未決。Step 5継続、Step 6未着手、実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.24更新記録（2026-10-12 JST、当時の判断）**。§8.9／M-045で更新境界の詳細判断と推奨を記録。分母0／mixed／端数／epoch／clip／scheduler/counter・異常を分離。当時は未採用、Policy内容変更なし。後続の採用はv1.25／§8.10／M-046を参照。Step 5継続、実装・テスト・forward・GPU・学習・private読取りなし。

**v1.23更新記録（2026-10-12 JST、当時の判断）**。§8.8／M-044で初回正規化Aを採用し、Bの後続独立比較候補保持をPolicyへ明記。Policy §3.1〜3.3の現行損失契約を更新。空group更新等とB実施条件は当時未決。実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.22更新記録（2026-10-12 JST、当時の判断）**。§8.7／M-043へ公開一次資料によるBatch loss正規化A/B/C/D/Eの調査、仮想例・group依存・accumulation・尺度と推奨Aを記録。当時採用判断なし、Policy内容変更なし。実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.21更新記録（2026-10-12 JST、当時の判断）**。§8.6／M-042で全windowの動画損失和・共有graphのbackpropagationを採用、Policy全文更新。損失和とA/B正規化、backward API回数を区別。正規化・更新詳細は当時未決。実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.20更新記録（2026-10-12 JST、当時の判断）**。Step 5着手を§8.1へ反映、§8.4〜8.5／M-041にweighted CE正規化A/B、更新・exposure・共通初期化等の候補と評価採否への進め方を記録。当時新規採用なし、Policy内容変更なし。実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.19更新記録（2026-10-12 JST、当時の判断）**。§7.23／M-039でConfig切替・運用契約採用、Policy全文更新。§7.24／M-040で最終文書整合確認を完了しStep 4完了へ更新。Step 5／6は当時未着手。実装・テスト・forward・GPU・学習・private読取りなし。

**v1.18更新記録（2026-10-12 JST、当時の判断）**。§7.21／M-037でpost-norm・残差2箇所・LN2個・FFN詳細を採用、Policyと初回C2総コスト仮定更新。§7.22／M-038でConfig切替論理を考察、当時未採用。Step 4は当時継続、実装・テスト・forward・GPU・学習・private読取りなし。

**v1.17更新記録（2026-10-12 JST、当時の判断）**。§7.19／M-035で動画数をBatch Sizeとする契約と初回境界条件を採用、Policy更新。§7.20／M-036でブロック順序・FFN詳細と最終整合を整理、当時未決。Batch Size=2は例で具体値未決。後続除外fallback未決。実装・テスト・forward・GPU・学習・private読取りなし。

**v1.16更新記録（2026-10-12 JST、当時の判断）**。§7.17／M-033でtoken残差・追加LN・FFN初回オン、Config個別切替、MHA1回・biasあり・Attention dropout=0を採用。ブロック順序／LN個数／FFN詳細は未決。旧C2概算を共通部＋MHA小計として位置付け直し、条件付き新概算を記録。§7.18／M-034で境界条件を考察、当時未採用。実装・テスト・forward・GPU・学習・private読取りなし。

**v1.15更新記録（2026-10-12 JST、当時の判断）**。§7.15／M-031でC2-F・全幅32・4 heads／幅8・Config設定可能要件を採用しPolicy更新。§7.16／M-032でAttentionブロックの判断と推奨を記録、当時未採用。実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.14更新記録（2026-10-12 JST、当時の判断）**。§7.13／M-029で共通tokenizer/fusion・初期化を採用済みとし、概算をテスト開始前の仮定として位置付けた。Policyは現行確定仕様で全文更新。§7.14／M-030でStep 4残作業とStep 5／6への引継ぎを整理。Attentionは当時未採用、C2-F概算は条件付き。実装・テスト・forward・GPU・学習・private読取り・新集計なし。

**v1.13更新記録（2026-10-12 JST、当時の判断）**。§7.11／M-027でC2四条件完全対応を採用済みとしPolicyを現行確定仕様で全文再記述。§7.12／M-028／U-44〜46に共通tokenizer/fusion、幅・初期化の候補、情報保持・勾配・容量の限界、parameter／MAC／activation概算を追加。これら詳細とAttention方式は当時未採用、Step 4進行中。実装・実行・GPU・学習・private読取り・新集計なし。

**v1.12更新記録（2026-10-12 JST、当時の判断）**。§7.9／M-025でC1自己包含・M=1通常演算の採用を記録しPolicyを全文再記述。§7.10／M-026／U-42〜43でC2の4位置・完全対応9条件案と縮小7条件案を考察。C2-F・位置／実験数は当時未採用、確定C1-1〜4保持。実装変更・実行・GPU・学習・private読取り・新集計なし。

**v1.11更新記録（2026-10-12 JST）**。§7.8でC1/C2の参照集合整合、M=1の通常演算／共通バイパス案、後続除外実験、M=2の退化、自己情報・overlapの限界を整理。M-024／U-40／U-41に記録。当時はC1包含とM=1処理は推奨のみ、Policy未更新。確定C1-1〜4を保持。Step 4進行中、Step 5／6未着手。実装・実行・学習・GPU・privateデータ読取り・新規集計なし。

**v1.10更新記録（2026-10-12 JST）**。§7.7でC2-S／C2-F、MHA対ブロック、一次資料との対応、parameter／演算量／メモリ／勾配の理論比較と推奨案を追加。M-023／U-39に記録。C1-1〜4と通常Self-Attention優先の確定方針を保持。新規採用決定はなくPolicy未更新。Step 4進行中、Step 5／6未着手。研究コード変更・テスト・forward・学習・GPU・privateデータ読取りなし。

**v1.9更新記録（2026-10-11 JST）**。C2の通常Self-Attention優先と自己window除外の独立した後続検証をユーザー決定として記録。冒頭メタ情報、現行判断案内、§7.6、M-022、U-37／U-38を追加・更新した。旧提案・判断履歴およびC1-1〜4は保持。方針書は確定事項のみで全文再記述。研究コード実行・学習・GPU・privateデータ読取りなし。

| 版 | 更新日（JST） | 更新箇所 | 変更内容 |
| --- | --- | --- | --- |
| v0.1 | 2026-10-09 | 全体 | 依頼書とチャット内の合意済み調査方針に基づき、6段階の進捗管理、記録テンプレート、決定・未解消事項台帳を新設。実コード未確認のため結果欄は空欄。 |
| v0.2 | 2026-10-09 | 冒頭・§4・§10・§11 | HEAD申告・更新ZIP10ソースの一次静的監査と処理図・根拠行番号・未確認依存関係を記録。Step 1は継続中。|
| v0.3 | 2026-10-09 | 冒頭・§4.7・§10・§11 | 新ZIPの必要ソース所在・静的読取り可能性、公式PointNeXt/OpenPointsのsubmodule構造と参照commit、実機版一致未確認とprivate読取り境界を追記。詳細監査・Step 1は継続中。 |
| v0.4 | 2026-10-09 | 冒頭・§4.1/4.3/4.6/4.8・§10・§11 | 実機commit受領、submodule pointer差分と主要7ソースのblob一致、PointNeXt-Sのstem/SA/FP/headのshape付き静的監査、S5-18 launcherの実行条件、ユーザー指定のZIP閲覧安全手順を記録。Step 1は継続中。 |
| v0.5 | 2026-10-09 | 冒頭・§4.1/4.2/4.9・§10・§11 | decoder特徴取得の正確な境界とfリストの中間FP書戻し、OpenPoints本体を変えないadapter案、S3DIS/BN→GN転移key、padding-free動画単位処理・既存推論集約・loss接続を追加監査。数値的parity・実機preflightなし、Step 1継続。 |
| v0.6 | 2026-10-09 | 冒頭・§4.1/4.2/4.10・§10・§11 | 既存window内contextのSA/GN別整理、理論的空間経路上限と実効受容野の区別、annotation由来`valid_mask`とpoint存在maskの区別、上位管理原本未到達を記録。Step 1チェックは未完了。 |
| v0.7 | 2026-10-11 | 冒頭・§4.1/4.2/4.11・§10・§11 | コード上のS5-18固定実行条件、class-weighted CE正規化・accumulation、空window/aggregation整合、処理shapeを一体化した監査図を追加。当時は上位管理の承認原本未取得。 |
| v0.8 | 2026-10-11 | 冒頭・§4.1/4.2/4.12・§10・§11 | 新しい文書ZIPから上位3原本を特定・読取り。D-036・D-038〜D-043、S5-18のloss/固定条件/採否とS5-19引継ぎを直接照合。研究ZIPはエントリ名のみ、指定残文書の照合は後続。Step 1チェックは保留。 |
| v0.9 | 2026-10-11 | 冒頭・§3・§4.1/4.2/4.13・§5・§10・§11 | S5-16指定節、S5-17全体報告、S5-18詳細15.12〜15.17、既存評価レポート9.8〜9.14をMarkdown原本で照合。旧prototypeの時差、bottleneck技術想定の差、S5-18最新判断を記録してStep 1静的監査を完了。Step 2へ着手し既存失敗像の対応表を一次記入。privateデータ・研究JSON・実行は未実施。 |
| v1.0 | 2026-10-11 | 冒頭・§3・§5.1〜§5.6・§10・§11 | S5-14 H4原報告と補足、S5-15 8.12.11〜8.12.21および**後続管理訂正8.14**、S5-17/S5-18確定報告を照合し、観測と仮説・改善条件・反証を精緻化。Step 2チェック完了。研究ZIP JSON/CSV/ログ・H5/pt等の本文アクセス・新集計・実機実行なし。 |
| v1.1 | 2026-10-11 | 冒頭・§6.1〜6.5・§10・§11 | 公開一次論文と著者公式実装を基に、window内global-localとcross-windowの違い、C0/C1/C2、attention pooling/Set Transformer mask、希少点のpooling損失、pseudo-3D時空間前提の違いを記録。Step 3は着手・継続中。実装・実行・新集計なし。 |
| v1.2 | 2026-10-11 | 冒頭・§3・§6.1/6.5〜6.7・§10・§11・§13 | PPFNetの原論文§4/Fig.2、Set TransformerのSAB/ISAB/PMAと著者実装、Attention-based Deep MILのpoolingと著者実装を追加精査。token化・window間相互作用・global→local再融合を分離し比較を総括。Step 3を完了。PPFNet原著コードと実験効果は未確認・未実施のまま。 |
| v1.3 | 2026-10-11 | 冒頭・§6.8・§10・§13 | 2023〜2026年のSwin3D/OctFormer/PTv3/LION/Mamba4D/Point-CSA/4DSegStreamer/密度依存global–local attentionを補足調査。動画windowと空間patchの混同を避け、参考優先度とStep 4への示唆を記録。Step 3完了状態を維持。 |
| v1.4 | 2026-10-11 | 冒頭・§7.1・§7.3〜7.4・§10〜11・§13 | Step 4に着手し、C0の目的、関連原論文、shape・演算式、挿入位置の扱い、video wrapper/adapterのAPI、PointNeXt→PointNet++/PTv3等への交換加工、loss/勾配・parity・コストを具体化。C1/C2未検討のためStep 4チェックは未完了。実装・テスト・学習なし。 |
| v1.5 | 2026-10-11 | 冒頭・§7.1・§7.3・§7.5・§10〜11・§13 | C1について目標・一次文献の構造対応、decoder最終featureを用いるmean+max token、全window global meanと他window LOO mean、zero-init residual fusion、A/B/C挿入位置、別backboneへのadapter要件、式/shape/計算量/gradientとリスクを詳細定義。C1は提案・未承認、C2およびStep 4全体は未完了。コード変更・テスト・研究データ集計・GPU実行なし。 |
| v1.6 | 2026-10-11 | 冒頭・§7.1/7.3/7.5、§10〜11、§13 | ユーザー提案に従ってC1を **C1-1 Decoder最終 / C1-2 Encoder bottleneck / C1-3 Decoder第1 FP後** の3条件に拡張。同じmean+max / LOO / residual fusion、feature shape・残りFP・計算量／parameter・比較の交絡と他backbone要件を§7.5.9に記録。C2とStep 4は未完了。実装／実験／GPU未実施。 |
| v1.7 | 2026-10-11 | 冒頭・§7.5.10・§10〜11・§13 | 原論文(PointNet/PPFNet/PointNet++、Point-CSA要旨、PT-WNO 2026 arXiv要旨)のglobal特徴の生成元・融合先を再確認。C1-1/2/3で複数fusion深度は既に比較できる一方、SA3 Encoder中間とFP1 Decoder中間は同じ点位置・特徴幅であることから**SA3-token→FP1-fusionの単一追加対照C1-4候補**を提案。実験実施はStep 5承認待ち、C2未検討、コード・GPU・学習なし。 |
| **v1.8** | **2026-10-11** | 冒頭・§0・§7.1/7.3/7.5.11・§10〜11・§13 | **ユーザーがC1-1〜C1-4の4arm実験実施、source/targetの組合せを正式採用**。C1-4はSA3取得→FP1 fusionと固定。`stage5_s5_19_policy.md`を確定仕様の正本として新設し、改訂時は方針書全文を再記述し修正詳細を本管理書へ残す二文書体制を確定。token/fusion等の暫定値は未承認のまま、C2/Step 4未完了。新規学習・コード変更・実機テストなし。 |
