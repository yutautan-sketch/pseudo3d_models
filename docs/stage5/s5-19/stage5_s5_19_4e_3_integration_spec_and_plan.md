# S5-19 S19-4e-3 G比較規則の統合仕様と実装・検証計画

| 項目 | 内容 |
| --- | --- |
| 作成日 | 2026-11-04 JST |
| 最終更新日 | 2026-11-05 JST |
| 版 | 6（§149のGINT-R1・R2を反映） |
| 担当 | S5-19実装チャット |
| 状態 | **採用済みの統合仕様**（J1：ユーザーがA案を採用。J2〜J8：§145の管理判断でA案）。Policyと検証仕様版9へ同期済み。段階1・2aは§147で受入。2b・2cは§149の修正を反映し、CPU自己検査の結果と再監査を待つ。新しい規則でのV1・回帰・V2は未実行 |
| 対応する本体報告書の節 | [報告書](stage5_s5_19_report_to_policy_chat.md) §139（作成依頼）、§140（版1の提出）、§141（版1の監査）、§142（版2の提出）、§143（版2の再監査）、§144（版3の提出）、§145（版3の受入）、§146（J1の記録と段階1・2a）、§147（段階1・2aの受入）、§148（2b・2cの提出）、§149（コード監査）、§150（GINT-R1・R2への対応） |
| 根拠資料 | 報告書§116〜§141、[V-GRAD-2限定再検証計画](stage5_s5_19_4e_3_grad2_limited_revalidation_plan.md)版6、[GPU診断調査報告書](stage5_s5_19_4e_3_gpu_diagnostic_report.md) |

| 版 | 日付（JST） | 変更 |
| --- | --- | --- |
| 1 | 2026-11-04 | 初版（§140） |
| 2 | 2026-11-04 | §141を反映。H1の境界を測定済み規則へ統一（INT-R1）。測定条件の固定と規範参照を追加（INT-R2）。G記録からcase・summaryへの契約を追加（INT-R3）。processとpassの内訳、既存検査の実行分担を固定（INT-R4）。記録用scriptは編集せず説明を文書側に置く（補足）。J1〜J8に監査の推奨を反映 |
| 6 | 2026-11-05 | §149を反映。判定欄の値域と再計算（B6.2）、H1本文とmanifestのhashの区別、FIXの内容照合を追加。規則の数値とB4.1の類型は変更なし |
| 5 | 2026-11-05 | 2b・2cの実装に合わせ、B1・B6・B7へ配置と実装上の補足を追記（§148）。規則・数値・分類の期待値は変更なし |
| 4 | 2026-11-05 | J1〜J8の決定を記録。段階1の同期と2aの実装に合わせ、B1・B7へ2aの配置を追記。規則・数値・契約は変更なし |
| 3 | 2026-11-04 | §143を反映。記録の整合と測定上のgateを分離し、到達段階ごとの必須の証拠を固定（INT-R3a）。自己検査の期待値を類型別の表へ変更（INT-R3b）。数値基準、必須負例、J4・J5の方式は変更なし |

## 0. 要約と読み方

- **採用した内容**：V2でG比較を使う6型41条件について、L-1（揺らぎに基づく閾値）をやめる。D1＋参照backwardでの厳密な比較（G-R）を主とし、本番経路では揺らぎより十分大きな差の検出（G-P）と代表性の記録を行う。
- **根拠**：run `20261103T071400Z`（5型の識別力）と、run `20261104T095517Z`（V-GRAD-2の識別力）。**別run・別の負例設計の証拠であり、全6型が同じrunで通過したのではない。**
- **Policyとの関係**：Policy §7.3は勾配GにL-1を定めていたので、J1のA案によりPolicyも改訂した。V1のCPU stubはL-1のままである。
- **決定**：Part CのJ1〜J8はすべてA案。
- **本書で扱わないこと**：統合コードの変更、追加の測定。旧runの結果の読み替え。

本書の区分は次のとおりである。

| 記号 | 意味 |
| --- | --- |
| 【確定】 | Policy・検証仕様版8で確定済みで、本書でも変えない |
| 【採用候補】 | 今回、正式採用を求める。報告書で候補として固定し、識別力の検証で測定した |
| 【留保】 | 未解決の限界。採用しても解消しない |
| 【未決】 | 既存資料だけでは決められない。Part Cで判断をお願いする |

### §139.4の依頼との対応

| 依頼 | 本書の箇所 |
| --- | --- |
| 1. 型・経路・比較対象・数式・閾値・異常値・正常対照・負例・最終状態の一本化、版8からの変更と根拠節。V-GRAD-3は「許容差内の一致」を維持 | A1〜A5（表）、A7（変更点）、A8（根拠） |
| 2. V-GRAD-2の差分、K_GPの不採用、full scopeの扱い、統合後の対象・schema・必須集合・pass数、旧記録の保持 | A3.2、A6、B7 |
| 3. H1・W2・H4と代表性の留保の反映、識別力とcaseの合否の区別、旧15件の不変 | A5.3、A9、J4、J5 |
| 4. 変更対象ファイル、比較器・V2 caseへの対応、検証順序、停止・再相談条件、段階の境界 | Part B |

### §141の修正依頼との対応

| ID | 対応 | 本書の箇所 |
| --- | --- | --- |
| INT-R1 | H1は**1e-3以下で成立、超過で不成立**（`p_h1_stage()`の`peak <= H1_LIMIT`を継承）。未定義・構造異常・非有限値と分け、境界の直下・一致・直上を自己検査に入れる | A5.3、A2.5、B4 |
| INT-R2 | N3／N3c、T3の選択、注入型の反復、seed、fixture、R／Pの設定、V-GRAD-3の期待keyとゼロ分母を固定し、凍結したscriptの関数を規範参照とする | A2.2、A2.6 |
| INT-R3 | G targetの照合者、case行からの追跡、summaryでの再確認、改変・欠測の扱いを固定 | B6、B4 |
| INT-R4 | 112と1,214の意味を限定。前段・FIX・非G caseは別枠。既存検査の測定場所を固定 | A3.4、A6.1 |
| 補足 | 記録用scriptは編集せず、説明は`FILES.md`と本書に置く | A6 |

### §143の修正依頼との対応

| ID | 対応 | 本書の箇所 |
| --- | --- | --- |
| INT-R3a | 記録の整合と測定上のgateを分離。`g_evidence.ok`は記録の整合だけを表し、測定の結果は`g_evidence.measurement`とcaseの状態に置く。行の状態と到達段階ごとの必須の証拠を固定 | B6.0、B6.2、B6.4、B6.5、A4、A5.1 |
| INT-R3b | 自己検査の期待値を、記録の不整合、整合した非pass、要確認だけ、正常の類型に分け、B6と同じ値を検証する | B4.1 |

---

# Part A 統合仕様

## A1. 保証の分担

| 層 | 確かめること | 担当 | 限界 |
| --- | --- | --- | --- |
| (1) 参照演算の正しさ | 参照演算が意図した計算をしていること | U0、捕捉した呼出しのU2・U3、forwardの維持 | 捕捉は各設定の最初の数呼出しの標本である。標本外の呼出しの正しさは、モデル全体の比較と反復一致に依存する |
| (2) 識別力 | 指定した誤りを検出できること | G-R・G-Pの必須負例 | **検証した負例・fixture・seedに限る**。未検証の誤りを検出できることは示さない |
| (3) 本番の代表性 | 参照経路が本番経路をどこまで代表するか | H1（大きな不整合で止める）、W2・H4（記録） | 参照経路の一致だけでは、本番経路の数値の正しさまでは保証しない |

D1と参照backwardは**検証processの中だけ**で使う。本番の学習・推論のコードと設定は変えない。

## A2. 共通の規則

### A2.1 設定と反復【採用候補】

| 項目 | G-R（`R`） | G-P（`P`） |
| --- | --- | --- |
| 設定 | D1：`cudnn.deterministic=True`、`benchmark=False`、`deterministic_algorithms=False`、`CUBLAS_WORKSPACE_CONFIG`未設定。読み戻して確認 | 決定性の要求なし（同じ項目を読み戻して確認） |
| backward | grouping・three_interpolateを、単体検証で受理した参照backwardに差し替える | 本番のまま |
| 正常な試行 | 固定順`R,Q,R,Q,R,Q,R,R`（R 5回・Q 3回）を1回 | 同左 |
| process | 条件ごとに別process。U0は`U0-R`・`U0-P`の専用processで1回ずつ行い、各processは記録行を読み直してgateとする | 同左 |

### A2.2 G-Rの比較手順【採用候補】

parameter比較（V-GRAD-3以外）は、次の順に判定する。

| 順 | 内容 | 結果 |
| --- | --- | --- |
| 1 | 両側の名前の一覧（順序を含む）が、期待parameter集合と一致 | 不一致はfail（`grad_keys`） |
| 2 | 片側だけ`None`（値0のtensorは`None`ではない） | fail（`none_vs_tensor`） |
| 3 | dtype・shapeの一致 | 不一致はfail（`grad_dtype`・`grad_shape`） |
| 4 | 全要素が有限 | 非有限はerror（`grad_non_finite`） |
| 5 | 両側`None`を除外した結果、対象が空、または期待集合の群が空 | error（`empty_comparison`・`empty_group`） |
| 6 | 全parameterで値が完全一致（`torch.equal`。`-0.0`と`+0.0`は等しい。バイトの同一性は求めない） | pass |
| 7 | 極小parameter（参照側norm < 1e-12）：差のnorm < 1e-10なら丸めの水準、以上ならfail（`near_zero_mismatch`）。相対差は使わない | — |
| 8 | 通常parameter・各群・全体の相対L2差（float64、分母は参照側norm。群・全体には極小parameterも含める）。群・全体の分母が0で差が0でなければfail（`zero_reference_mismatch`） | — |
| 9 | 構造の理由がなく、極小はすべて丸めの水準、他はすべて相対差 ≤ R_REVIEW（1e-6） | needs_review |
| 10 | それ以外 | fail（`exact_rule`） |

構造の理由と数値の理由は別の欄に記録する。部分集合（V-GRAD-2）にも同じ手順を適用する。

**枝の和（V-GRAD-3）**：**これは厳密一致ではなく「許容差内の一致」である。** 次の順に判定する（規範：`compare_branch_sum()`）。

| 順 | 内容 | 結果 |
| --- | --- | --- |
| 1 | 両側のkeyの一覧がちょうど`["sa3"]` | 不一致はfail（`grad_keys`） |
| 2 | 片側だけ`None` | fail（`none_vs_tensor`） |
| 3 | 両側とも`None` | error（`empty_comparison`）。除外して続けることはしない |
| 4 | dtype・shapeの一致 | 不一致はfail（`grad_dtype`・`grad_shape`） |
| 5 | 全要素が有限 | 非有限はerror（`grad_non_finite`） |
| 6 | 全体：相対L2差（分母は全枝の勾配のnorm）。各channel：`dim=1`ごとの相対L2差（分母はそのchannelの全枝勾配のnorm） | — |
| 7 | 全体・各channelのどれかで、分母が0かつ差が0でない | fail（`zero_reference_mismatch`、値は`null`）。分母と差がともに0なら0 |
| 8 | 全体と全channelの相対差がB_TOL（1e-6）以下 | pass。超えた単位があればfail（`branch_sum`） |

needs_reviewはない。

### A2.3 G-Pの相対差と検出条件【採用候補】

揺らぎ・正常比較・負例の比較に共通の計算：

| 順 | 内容 | 扱い |
| --- | --- | --- |
| 1 | 名前の不一致、片側`None`、dtype・shapeの不一致 | 構造の不一致。正常比較はfail、揺らぎの組・負例の比較はerror |
| 2 | 非有限値 | error |
| 3 | 両側`None`を除外して対象が空 | error（`empty_comparison`） |
| 4 | 分母と差がともに0 | 0 |
| 5 | 分母が0で差が0でない | 未定義（`null`）。0やInfinityに置き換えない |
| 6 | それ以外 | 差のnorm／分母のnorm（float64、分母は前側） |

| 名前 | 定義 |
| --- | --- |
| 揺らぎ | R・Qそれぞれの最初の3回の3組の最大（`noise_R`・`noise_Q`）。`noise = max(noise_R, noise_Q)` |
| 閾値 | `max(DP_FLOOR, DP_FACTOR × noise)`＝`max(1e-3, 10 × noise)` |
| 正常比較 | R 1回目とQ 1回目の相対差 |
| D_P1 | 負例の比較（R 1回目と、負例を入れたQ 1回目）の相対差 ≥ 閾値 |
| D_P2 | 正常比較が定義済みで、閾値未満 |
| D_P3 | 負例の実効量・帰属の前提の成立（A2.4） |

未定義の場合：揺らぎはinconclusive（`noise_undefined`）、正常比較はinconclusive（`normal_comparison_undefined`）、負例の比較はその負例を`not_evaluated`とする。D_P2が不成立ならcaseをinconclusive（`production_normal_comparison_deviates`）とし、G-Rがpassでも通さない。

### A2.4 検出試験の分類【採用候補】

負例ごとに、負例内部の結果（`negative_outcome`）と検出試験の結果（`detection_test`）を別に記録する。**負例内部のfail・期待例外は、caseの状態に集約しない。**

| 順 | 状況 | `detection_test` |
| --- | --- | --- |
| 1 | 無関係な例外・非有限値・検証の異常 | `error`（前提不足に丸めない） |
| 2 | 正常対照・注入の帰属・実効量の前提が不成立、必要な値が未定義、必要な実変化が0 | `not_evaluated` |
| 3 | 前提が成立し、その検出種別の基準を満たす | `detected` |
| 4 | 前提が成立しているが、基準を満たさない | `missed` |

| 検出種別 | 使う場所 | 固有の証拠 | 勾配の実変化 |
| --- | --- | --- | --- |
| `numeric_fail` | G-R・G-P | G-R：対象の単位でfail（V-GRAD-3は`branch_sum`）。G-P：D_P1 | 注入型は定義済みで0でないことを要求 |
| `expected_checkpoint_error` | V-ADP-3（G-R・G-P） | 正常対照の成立後の負例注入、backward再計算中の`CheckpointError`、呼出し記録で区間Aの回数がwindow数を超える | 適用外 |
| `logits_detected` | V-ADP-3（G-Pのみ） | 定義済み・有限なlogits差 > 1e-5、注入の帰属 | 適用外 |

実効量（0.9〜1.1倍）はT3・T4・N1・N2・n1／n1g・G-Pの系統的摂動に適用する。N3・V-ADP-3は、各fixtureに定めた取り違え・書換え・呼出しの証拠を使う。

### A2.5 候補値【採用候補】

| 名前 | 値 | 適用 | 記録された観測 |
| --- | --- | --- | --- |
| R_REVIEW | 1e-6 | G-Rのneeds_reviewの上限 | run `20261103T071400Z`でneeds_reviewは0件 |
| B_TOL | 1e-6 | V-GRAD-3 | 正常差の最大7.03e-8。§120.8の条件（1/10以下）に対する余裕は約1.4倍（【留保】） |
| DP_FACTOR、DP_FLOOR | 10、1e-3 | G-P | D_P2は41条件で成立。V-GRAD-2の1e-3入力N1は下限に未達（A3.2） |
| H1_LIMIT | 1e-3 | 全41条件（全体・群、R・Q） | 全41条件の最大6.17e-4、余裕約1.6倍（【留保】） |
| N3_RATIO | 100 | V-GRAD-2 C2のN3 | §130.3 |
| N12_SIZE_GP_REQUIRED | 1e-2 | V-GRAD-2のG-P（必須） | 必須16件の閾値比の最小2.9倍（C1-1のN1） |
| N12_SIZE_GP_RECORD | 1e-3 | V-GRAD-2のG-P（参考） | 16件中`detected` 14件、`missed` 2件 |
| NEAR_ZERO_REF、NEAR_ZERO_DIFF、LOGITS_TOL | 1e-12、1e-10、1e-5 | G-R・V-ADP-3 | 現行値を継承。NEAR_ZERO_DIFFは適用先が差のnormへ変わる（A7） |

`K_GP`は採用しない。`realised_over_threshold`・`d_p1_over_threshold`は補助の記録で、判定に使わない。

**境界の扱い**（測定済みコードの不等号を継承する。移植で変えない）：

| 判定 | 成立の条件 | 値と一致した場合 |
| --- | --- | --- |
| H1 | 最大 ≤ H1_LIMIT | 成立 |
| D_P1 | 差 ≥ 閾値 | 検出 |
| D_P2 | 正常比較 < 閾値 | 不成立 |
| G-Rのneeds_review | 相対差 ≤ R_REVIEW | needs_review |
| B_TOL | 相対差 ≤ B_TOL | pass |
| N3 | 実変化 ≥ N3_RATIO × N3cの実変化 | 成立 |
| 実効量 | 0.9 × 指定量 ≤ 実効量 ≤ 1.1 × 指定量 | 成立 |
| 極小parameter | 参照側norm < 1e-12、差のnorm < 1e-10 | どちらも「未満」でないので、通常parameter、または`near_zero_mismatch` |
| V-ADP-3のlogits | 差 > LOGITS_TOL | 検出しない |

### A2.6 測定条件の固定【採用候補】

統合実装は、次の条件を変えない。**規範は、run `20261104T095517Z`の測定に使った記録用script `Stage5/checks/dummy/check_dummy_s5_19_v2_discrimination.py`（SHA-256 `38d8ab2ebbe18127d4ddceacb4372605ecea635ba2f2eec216c42466356bc131`）と、そのrunのsource一覧のファイルの、下表の関数である。** 表と関数が食い違う場合は、測定した関数を優先し、差を管理側へ報告する。

**設定（読み戻しの期待値）**：

| 項目 | `R`・`U0-R` | `P`・`U0-P`・`FIX` | 規範 |
| --- | --- | --- | --- |
| `cudnn.deterministic` | True | False | `dc.requested("D1")`、`li.DEFAULT_CONFIG` |
| `cudnn.benchmark` | False | False | 同上 |
| `deterministic_algorithms` | False | False | 同上 |
| `CUBLAS_WORKSPACE_CONFIG` | 未設定 | 未設定 | 同上 |

**fixtureと比較開始state**（各passの前に`fx.seed_verification_rng()`、比較開始stateを`gx.snapshot`から復元。規範：`build_condition()`、`build_sr2()`、`diag._setup_grad3()`）：

| 型 | 入力 | 比較開始state |
| --- | --- | --- |
| V-GRAD-4、V-ADP-3 | `gx.S_VIDEO`、seed `S_INPUT+1` | `gx.build_gpu`＋`gx.set_g_fixture`のsnapshot |
| V-GRAD-2 | `gx.S_VIDEO`、seed `S_INPUT+2` | 同上 |
| V-GRAD-3 | `gx.S_SINGLE`、seed `S_INPUT+1` | 同上（段階の計算は`diag._setup_grad3()`） |
| V-VID-1 | A：`(9000, 12000)`、seed `S_INPUT+11`。B1：`(6000, 8000, 7000)`、seed `S_INPUT+12`。B2：`(15000,)`、seed `S_INPUT+13` | 同上 |
| V-SR-2 | 次のbackwardの入力：`(6000, 5000)`、seed `S_INPUT+15`。fixtureは`FIX`が1回作りmanifestで照合 | R：保存しなかったmodelのsnapshot。Q：再開したmodelのsnapshot |

**seed**（規範：`seed_of()`）：

`seed = 20261103 + TYPES.index(型) × 10,000,000 + PRESETS.index(preset) × 100,000 + 負例番号 × 1,000 + j × 10 + r`

`TYPES = (V-GRAD-4, V-GRAD-2, V-GRAD-3, V-VID-1, V-ADP-3, V-SR-2)`、`PRESETS = (C0, C1-1, C1-2, C1-3, C1-4, C2-1, C2-2, C2-3, C2-4)`。実行する条件を絞っても、この順序は作り直さない。

| 負例 | 経路 | 負例番号 | j（大きさの順） | 備考 |
| --- | --- | ---: | --- | --- |
| T3 全体・局所・parameter | R | 1・2・3 | 1e-3＝1、1e-2＝2 | V-GRAD-3の番号3は適用外 |
| T4 | R | 10 | 1e-5＝1、1e-4＝2、1e-3＝3 | 全windowの再計算で同じseed |
| N1、N2 | R | 11、12 | 1e-5＝1、1e-4＝2、1e-3＝3 | window番号を`r`に足す |
| T4 | P | 20 | 1e-3＝1 | |
| N1、N2 | P | 21、22 | **1e-3＝1、1e-2＝2** | window番号を`r`に足す。実行順もこの順 |
| 全体の系統的摂動 | P | 23 | 1e-2＝1 | |
| N3・N3c、V-ADP-3、n1・n1g・n2 | R・P | なし | — | 乱数の誤差を使わない |

**負例の実行**：

| 負例 | 実行（論理pass） | 比較するもの | 前提・固有の証拠 | 規範 |
| --- | --- | --- | --- | --- |
| T3、G-Pの系統的摂動 | なし（保存した正常なQ 1回目に後から加算） | 摂動後のQ1 | 実dtypeで加えた後の実効量 | `perturb()`、`dm.make_error()`、`dm.apply_error()` |
| T4 | 誤りQ 3回＋正しいQ 1回 | 誤りQの1回目。実変化は正しいQとの差 | 各windowで呼出し2回、初回は無変更、注入1回。全注入の実効量 | `faulty_passes()` |
| N1、N2 | 誤りQ 3回＋正しいQ 1回 | 同上 | tokenizer（N1）・fusion（N2）の呼出しがwindow数と一致。全注入の実効量。入力normが0なら実効量は未定義 | `faulty_passes()` |
| N3、N3c | それぞれ誤りQ 3回＋正しいQ 1回（計8回。C2のみ） | N3の誤りQの1回目（whole）。実変化はそれぞれの正しいQとの差 | 下表 | `n3_negative()` |
| n1g | **誤りQ 3回のみ**（正しいQは追加しない） | 誤りQの1回目。実変化は正常なQ 1回目との差 | `n1_parameter()`（`pointnext.head`の`.weight`で`named_parameters`順の最後）を(1＋1e-3)倍。実効量 | `faulty_passes()` |
| n1、n2 | なし（状態の比較） | 状態E | n1：実効量。n2：RNGを7回進めて保存状態と異なることを確認し、torch CPUのRNG復元だけを省く | `sr2_state_negatives()` |
| V-ADP-3 | 1回 | 全体（勾配）、logits、または期待例外 | A2.4 | `adp3_negative()`、`adp3_early_result()` |

**N3の判定**：`order = [0, 2, 1]`で2番目と3番目のwindowのtokenを入れ替える（N3cは`mix`の出力を元の順へ戻す）。

| 状況 | `detection_test` |
| --- | --- |
| 比較がerror | `error` |
| G-Rの正常比較がpassでない、N3・N3cの`mix`の呼出しが`[3, 3, 3]`でない | `not_evaluated` |
| N3またはN3cの実変化が未定義 | `not_evaluated`（倍率を0やInfinityで補わない） |
| N3の実変化が0 | `not_evaluated` |
| 比較がwholeでfail、かつ、N3cの実変化が0でN3 > 0、またはN3cが0でなくN3 ≥ 100 × N3c | `detected` |
| 上の前提が成立しているが、比較がfailでない、または倍率を満たさない | `missed` |
| C1 | 適用外（N3は記録するが数えない） |

**T3の対象の選択**（規範：`t3_targets()`、`dm.choose_targets()`。基準は参照側の正常なR 1回目）：

| 単位 | 選択 |
| --- | --- |
| 全体 | 対象集合のうち、Rの勾配が`None`でないparameter全部 |
| 局所（parameter比較） | `diag.group_of()`の群のうち、normが0でなく最小の群。全parameterを比べる型では、`head`・`decoder_FP4`と、C1-1・C2-1のcontext群を候補から除く（`dm.deterministic_units()`）。V-GRAD-2では除外なし。同値は辞書順 |
| parameter | その群の中で、norm ≥ 1e-12の最小のparameter。同値は辞書順 |
| channel（V-GRAD-3） | normが0でなく最小のchannel。同値は小さい番号 |
| 選択できない場合 | `not_evaluated`（`valid_target`） |

誤差ベクトルは、`torch.randn`（CPU generator、float64）を、対象の参照normに対する指定の相対量へ揃える。比較の判定は、その対象の単位がfailになることを要求する（`gr_outcome()`）。全体の比較がfailでも、対象の単位にfailがなければ`numeric_fail`としない。

**正常な試行**：`dm.ORDER`（`R,Q,R,Q,R,Q,R,R`）、各passの有限性を確認（`dm.check_finite()`）。Rの1回目・Qの1回目が比較の基準である。正常な試行は負例の前に1回だけ行い、再利用する。

## A3. 型ごとの規則

### A3.1 対応表（条件・比較対象・正常対照）

| 型（条件数） | 比較（R対Q） | 対象集合 | G-Rの基準 | G-P：正常の検査 |
| --- | --- | --- | --- | --- |
| V-GRAD-4（9） | checkpointなし対あり | 全parameter | 完全一致（A2.2） | forward F、D_P2 |
| V-GRAD-2（8） | checkpointなし対あり | `s519_context.`の部分（W1は全parameter） | 完全一致 | forward F、D_P2 |
| V-GRAD-3（2） | 全枝対3枝の和 | SA3特徴勾配 | **B_TOL以内** | D_P2、差の記録 |
| V-VID-1（9） | 先行動画B1の後のA対B2の後のA | 全parameter | 完全一致 | 動画Aのlogitsの一致、感度、group分母、D_P2 |
| V-ADP-3（4） | checkpointなし対 正常な実装のあり | 全parameter | 完全一致 | forward F、D_P2 |
| V-SR-2（9） | 保存しなかったmodel対 再開したmodel（両側あり） | 全parameter | 完全一致 | 状態E、forward F、D_P2 |

W1は参照経路だけで、R内5回・Q内3回がそれぞれ再現することとする（R対Qは含めない）。G-PにW1は要求しない。

### A3.2 必須負例

| 型 | G-Rの必須負例 | G-Pの必須負例 | 件数（R＋P） |
| --- | --- | --- | ---: |
| V-GRAD-4 | T3（全体・局所・parameter × 1e-3・1e-2）、T4（1e-5・1e-4・1e-3） | T4（1e-3） | 81＋9＝90 |
| V-GRAD-2 | T3、N1・N2（1e-5・1e-4・1e-3）、N3（C2のみ） | **N1・N2（1e-2）** | 100＋16＝116 |
| V-GRAD-3 | SA3勾配の摂動（全体・channel局所 × 1e-3・1e-2）。parameter型は適用外 | 全体の摂動（1e-2） | 8＋2＝10 |
| V-VID-1 | T3 | 全体の摂動（1e-2） | 54＋9＝63 |
| V-ADP-3 | T3、リスト再利用の負例fixture | リスト再利用の負例fixture（勾配・logits・期待例外のいずれか） | 28＋4＝32 |
| V-SR-2 | T3、n1g | 全体の摂動（1e-2）、n1g、n1（状態E）、n2（状態E） | 63＋36＝99 |
| 合計 | | | **410** |

**V-GRAD-2の差分（§135・§139）**：

| 項目 | 版9案（run `20261103T071400Z`） | 統合仕様 |
| --- | --- | --- |
| G-PのN1・N2 | 1e-3（必須） | **1e-2（必須）**、1e-3（参考。実行順は1e-3→1e-2） |
| G-R | T3、N1・N2、N3 | 変更なし |
| 他の5型 | — | 変更なし |
| K_GP | — | 判定に導入しない |

参考負例の扱い：`detected`・`missed`、および理由がちょうど`["realised_change_nonzero"]`の`not_evaluated`は判定に影響しない。他の理由を含む`not_evaluated`はcaseをinconclusive（`record_only_measurement_invalid`）、`error`はerrorとする。**1e-2で検出できることは、「相対1e-2以上のずれを本番経路で検出できる」という一般の保証ではない。** C1-1・C2-1では、本番経路の検査は入力1e-3のN1を検出しなかった（同じ大きさのN1はG-Rで検出）。

### A3.3 V-SR-2の契約【確定＋採用候補】

(a) 状態E（完全一致）と(b) forward Fは版8のまま【確定】。(c) 次のbackward Gだけを、両側checkpointありのG-R・G-Pに置き換える【採用候補】。複数回の更新後のparameter差は合否に入れない【確定】。fixtureは`FIX`が条件ごとに1回作り、R・Pで共有してmanifestで照合する。

### A3.4 既存caseのG以外の検査

識別力の検証には、既存caseの検査のうち次のものが含まれていない。**すべてGのtargetの中で測り、記録行の`retained`に保存する。IDのprocessはGPUを使わず、再計算しない。** 測定済みの手順を変えないよう、正常な試行・H1・負例の順序は維持し、後ろに段階`retained`を加える。前の段階で止まった場合、`retained`は未実施と記録する（caseは既にpassにならない）。

| 既存caseの検査 | 測る場所と材料 | 追加の計算 | 保存する内容 | caseへの反映 |
| --- | --- | --- | --- | --- |
| V-GRAD-2 `update_classes` | `P`。正常なQ 1回目の勾配を入れ、`gx.restore`のあとAdamWを1回 | backwardなし。optimizer step 1回×8条件 | 3分類の件数・例、`consistent` | 不成立ならfail |
| V-GRAD-2 全parameterの比較（J6） | `R`：R1対Q1を`compare_exact`。`P`：R1対Q1を相対差で | なし（保存済みの勾配） | 状態、相対差 | 数値の差は記録のみ。**構造の不一致はfail、非有限・実行異常はerror** |
| V-GRAD-3 `manual_staging_equals_forward_video` | `P`。正常なR 1回目のlogitsと、`forward_video`（勾配なし）の比較 | forward 1回×2条件 | `compare_forward`の結果 | 不成立ならfail、非有限ならerror |
| V-GRAD-3 `branch_norms` | `P`。正常なQ 1回目の3枝の勾配のnorm | なし | 3つのnorm | 記録のみ。非有限はerror（値0のtoken枝を不成立としない） |
| V-VID-1の感度・group分母、forward F、状態E | `P`の正常の検査（測定済み） | V-VID-1の感度のforward 2回（先行動画Bと、変更した動画A）×9条件（測定済みの手順） | 既存の`gp.checks` | 不成立ならfail |

`retained`は正常な試行で保存した勾配・logitsだけを材料とし、負例の注入やoptimizer stepの後の状態を正常対照に使わない。行が`completed`なのに`retained`の結果がなければ、passとせず記録の不整合とする（B6.2）。

`update_classes`・manual staging・全parameterの記録は統合で新たに結合するので、V2の新runで初めて確かめる（B4）。これらの計算は論理passに数えない（A6.1）。

## A4. 前提と停止

| ID | 前提 | 不成立の場合 |
| --- | --- | --- |
| P1 | 同じrunのU0が成立 | 条件が未成立ならinconclusive（`u0_gate_not_met`）、U0の実行異常ならerror（`u0_error`）。どちらもR・Pの全段階を実行しない（B6.2） |
| P2 | 設定の読み戻しが要求どおりで、実行中に変わらない | 実行後に変わっていればinconclusive（`config_changed`）。開始時の読み戻しの不一致は、測定済みコードのとおり例外で止まるのでerror |
| P3 | 捕捉した演算のU2・U3と丸め積の変種（相対差 ≤ 1e-6）が受理され、未検証の演算を使わない | inconclusive。非有限値はerror |
| P4 | forwardが本番と同じ | inconclusive |
| P5 | W1 | inconclusive |
| P6 | H1（A5.3） | inconclusive。Pの負例を止め、Rの負例は集計から外す |

例外なしに条件が成り立たなかった場合だけをinconclusiveとする。例外・OOM・非有限値はerrorのまま記録し、前提未成立に丸めない。

## A5. 最終状態

### A5.1 caseの状態

優先順位は**error ＞ fail ＞ inconclusive ＞ needs_review ＞ pass**で、すべての理由を残す【確定：現行の`combine`を継承】。

| 状態 | 条件 |
| --- | --- |
| error | 例外、OOM、非有限値、`budget_exceeded`、`mapping_failed`、負例（必須・参考）の`error`、U0・FIXの実行異常（`u0_error`・`fix_error`）、記録の不整合（`g_record_problem`。B6.0） |
| fail | G-Rの正常比較の構造・数値の不一致、G-Pの正常対照のfail、状態Eの不一致 |
| inconclusive | P1〜P6の不成立（A4でerrorとするものを除く）、`production_normal_comparison_deviates`、`noise_undefined`、`normal_comparison_undefined`、必須負例の`missed`・`not_evaluated`、`record_only_measurement_invalid`、H1の参照ファイルの欠損・不一致、fixtureの不一致 |
| needs_review | G-Rの正常比較が丸めの水準（A2.2の順9） |
| pass | 上のいずれもない |

**needs_reviewについての注意**：G-Rの負例は正常比較の`pass`を前提とする（§124.1）。G-Rの正常比較がneeds_reviewなら、必須負例は`not_evaluated`になるので、caseの最終状態はinconclusiveになる（理由には両方が残る）。

### A5.2 識別力とcaseの合否の区別

| 概念 | 意味 | どこで決まるか |
| --- | --- | --- |
| 型の識別力 | その型の必須負例がすべて`detected` | 各caseの負例の集計 |
| caseの合否 | そのcaseの正常比較・前提・負例が成立 | A5.1 |
| V2全体の合格 | 全122件が検証仕様の基準を満たす | 新しいV2 runのsummary |
| S19-4e-3の受入 | V2全体の結果と、A9の留保の確認を踏まえた管理側の判断 | B3の段階6 |

識別力の成立をcaseの合格としない。caseの合格を、未検証の誤りの検出の保証としない。

### A5.3 H1・W2・H4

| ID | 定義 | 最終判定への反映 |
| --- | --- | --- |
| H1 | 参照の1回目と本番の各passの差の最大。R・Q、全体・各群。分母は参照側（`dm.distance()`） | **gate**。**全単位で最大 ≤ 1e-3なら成立**。1e-3を超える、または分母が0で差が0でない（値は未定義）ならinconclusive（`reference_production_gross_mismatch`）。分母と差がともに0は0で成立。**片側`None`・shape不一致・非有限値はH1の不成立ではなくerror**。参照ファイルの欠損・不一致はH1を判定せずinconclusive（`h1_reference_missing`・`h1_reference_mismatch`）。結果を見て緩めない |
| W2 | 本番の広がりに対する参照の差の比 | **gateから外し、記録とする**（W2-c、§117で条件付き推奨）。補完はU0・U2・U3、forwardの維持、H1、G-Pの負例による。範囲はA1の限界のとおり |
| H4 | W2の比が1.5を超える群 | 【未決】J4。推奨はcaseの状態を変えず、summaryの`review_required`に一覧を出し（B6）、S19-4e-3の受入判断で管理側が明示的に確認することを条件とする。未確認を自動承認にしない |
| B_TOLの余裕 | V-GRAD-3の正常差が1e-7を超える | 【未決】J5。推奨は合否をB_TOLで決め、1e-7超を同じ`review_required`に出す。1/10は候補の採否の条件であり、既存の合否条件ではない |

旧S3の`W2_not_met`（run `20261027T075505Z_D1`）は保持する。新しい規則のpassで書き換えない。

## A6. 記録と旧記録の扱い

| 項目 | 記録用script：`full` | 記録用script：`grad2` | 統合後のV2 |
| --- | --- | --- | --- |
| 位置づけ | 旧設計の証拠。**再実行しない** | 限定再検証の証拠。**再実行しない** | 正式の検証器 |
| 対象 | 41条件 | V-GRAD-2の8条件 | 41条件（V2全体は19 ID・122件のまま） |
| V-GRAD-2のG-P | 1e-3必須 | 1e-2必須、1e-3参考 | 1e-2必須、1e-3参考 |
| process | 93 | 18 | Gのtarget 93（U0 2、FIX 9、R 41、P 41）＋IDのprocess 19＝112（J3。内訳はA6.1） |
| 論理pass（**G測定の部分だけ**） | 1,150 | 480 | **1,214**（J2。内訳はA6.1） |
| 必須の検出試験 | 410 | 116 | **410**、参考16 |
| schema | `s5_19_discrimination_v1` | `s5_19_discrimination_grad2_v1` | caseの行は`s5_19_verify_result_v1`のまま。Gのtargetの行は新規`s5_19_g_target_v1` |
| 記録先 | `v2_discrimination/` | `v2_discrimination_grad2/` | `v2_runs/<UTC>/`に`g_records.jsonl`を追加 |

- 既存のrunの記録は保持し、新しいrunと1つのsummaryに混ぜない。旧runを新しいコードで集計し直さない（§137.3）。
- 記録用scriptの`full`は、V-GRAD-2が旧設計のままである。**scriptは編集しない**（旧runのsourceの再現性を保つため）。正式の検証に使わないことは、本書と`FILES.md`に記す。共通モジュールの変更後は、旧sourceの再現性を主張しない。
- V2のcatalog（19 ID・122件）は変えないので、`catalog_sha256`も変わらない。比較器の自己検査の件数（現行50件）は増える。件数は実装時に固定する。

### A6.1 processと計算量の内訳

**112はprocess数の内訳であり、1,214はG測定の論理passだけである。どちらもV2全体の上限や全GPU backward数ではない。** launcherの補助の呼出し（事前記録、自己検査、gate、summary）は112に含まない。

論理passの定義は§122.4のとおり（比較経路での1回のforwardとbackward。V-GRAD-3のQは3枝のbackwardを含み、V-VID-1は先行動画のforwardを含む）。

| 型 | 条件 | R（1条件） | P（1条件） | 小計 |
| --- | ---: | ---: | ---: | ---: |
| V-GRAD-4 | 9 | 20 | 12 | 288 |
| V-GRAD-2 C1 | 4 | 32 | 24 | 224 |
| V-GRAD-2 C2 | 4 | 40 | 24 | 256 |
| V-GRAD-3 | 2 | 8 | 8 | 32 |
| V-VID-1 | 9 | 8 | 8 | 144 |
| V-ADP-3 | 4 | 9 | 9 | 72 |
| V-SR-2 | 9 | 11 | 11 | 198 |
| 合計 | 41 | | | **1,214** |

内訳は、正常な試行656（8 × 2 × 41）と負例558である。J2のB案の656も、**Gの正常な試行だけ**の数であり、V2全体の量ではない。

| 別枠の計算（論理passに数えない） | 回数 |
| --- | --- |
| U0（2 process） | 各processでgradcheck 9件（CPU）、手計算例6件、GPU単体検証 4演算class×2例 |
| 前段（R・Pの82 process） | setup、forwardの維持の確認3回、捕捉1回、捕捉した8呼出しの単体検証 |
| FIX（9 process） | 学習CLIの1 epoch |
| 既存検査（A3.4） | V-GRAD-2のoptimizer step 8回、V-GRAD-3のforward 2回、V-VID-1の感度のforward 18回 |
| 非Gの13 ID（81件） | 既存のcaseのまま（V-CAP-1・2を含む） |

各targetは固定した論理pass数を超えない（超えたら`budget_exceeded`）。所要時間は見積もらず、実行の記録で確認する。

## A7. 正本からの変更点

| 正本の箇所 | 現行 | 変更案 | 根拠 |
| --- | --- | --- | --- |
| Policy §7.3「勾配G」 | L-1。`noise_total > 1e-4`は判定不能 | V2のGPU比較をG-R・G-Pへ。V1のCPU stubはL-1のまま（J1、J7） | §116〜§125 |
| Policy §7.3「parameter別勾配」 | 相対L2 ≤ 1e-3、極小は比較側norm < 1e-10 | 同上。V2はA2.2 | §120.2 |
| Policy §7.3「S4-6 resume」 | 次のbackwardをF/Gで確認 | 変更なし（Gの中身がA3.3になる） | §120.5 |
| 検証仕様 §1・§2 Gの行 | L-1 | V1：L-1。V2：G-R・G-P | §118 |
| 検証仕様 §3.3 V-GRAD-2〜4 | 基準G、Tを条件ごとに測る | A3の表を参照する形へ | §118.8 |
| 検証仕様 §3.2 V-ADP-3、§3.4 V-VID-1（V2）、§3.7 V-SR-2(c) | 基準G | 同上 | §120.5、§124 |
| 検証仕様 §7.1 | L-1の契約 | V1の契約として残し、V2の契約（A2）を追加 | §120〜§125 |
| 極小parameterの規則（V2） | 比較側norm | 差のnorm。**値の継承ではなく規則の変更** | §120.2 |
| `noise_total > 1e-4` | 判定不能の理由 | V2では理由にしない（記録のみ） | §118.4 |

変更しないもの：F・E・Z・L・C・Sの基準、V-GRAD-1、V-GRAD-5、V-ADP-5、V1のすべての基準（J7）、V3、複数更新後のparameter差を合否に入れないこと。

## A8. 根拠の対応表

| 仕様 | 根拠節 | 実測run |
| --- | --- | --- |
| G-R・G-Pの役割、W2-c | §116、§117、§118.6 | 調査報告書S62・S75・S88・S100・S113 |
| 比較手順、期待parameter集合、極小 | §120.2 | `20261103T071400Z`（自己検査と全41条件） |
| 検出試験の分類 | §120.3、§124.1、§125.2 | 同上 |
| G-Pの揺らぎ・未定義値 | §120.4、§122.3 | 同上 |
| V-SR-2 | §118.5、§120.5、§122.1 | 同上 |
| H1、丸め積のgate、errorの保存 | §120.6、§122.1、`p_h1_stage()` | 同上 |
| N3 | §118.8.1、`n3_negative()` | 同上 |
| T3の対象、seed、反復 | §118.8、§120.7、§122.4、`t3_targets()`、`seed_of()`、`faulty_passes()` | 同上 |
| W1 | §122.2 | 同上 |
| 反復・process・論理pass | §120.7、§122.4 | 同上 |
| 5型の識別力 | §130.3 | 同上（V-GRAD-4・3、V-VID-1、V-ADP-3、V-SR-2） |
| V-GRAD-2の旧設計の不成立 | §130.3、§130.5 | 同上（不成立のまま保持） |
| V-GRAD-2のA案 | §131〜§135、限定再検証計画 | `20261104T095517Z` |
| 限定再検証の受入と留保 | §138、§139 | 同上 |

## A9. 留保・未解決事項

| 事項 | 内容 | 採用後の扱い |
| --- | --- | --- |
| 証拠の分離 | 5型とV-GRAD-2は別run・別の負例設計である | 「全6型を同一runで通過」とは書かない。J2のA案なら、新しいV2 runで初めて同一runの証拠になる |
| H4の代表性 | 旧runでV-VID-1・V-SR-2の全条件に比1.51〜2.49。大半が`encoder_stage1`。原因は未確定 | J4。`all_required_pass=true`でも受入判断で確認する |
| H1の余裕 | 全41条件で約1.6倍。runごとに値が動く（C1-2：3.16e-4→4.04e-4） | 値は変えない。超えれば停止して相談する（B5） |
| B_TOLの余裕 | §120.8の条件に対して約1.4倍 | J5。1e-7超は受入判断で確認する |
| V-GRAD-2の余裕 | 必須負例の閾値比の最小2.9倍。1回のrunの観測で、安定性は未確認 | 値は変えない。`missed`なら停止して相談する |
| 1e-2の選定 | 旧runの観測も参考にして固定した | 記録を保持する |
| V-GRAD-2の全parameterのgate（J6のA案） | V-GRAD-4と異なる入力seed（`S_INPUT+2`）での全parameterのgateがなくなる。W1（全parameter）と記録は残る | 差分として記載する |
| 本番経路の検出範囲 | C1-1・C2-1で入力1e-3のN1を検出しない | 限界として記載する |
| 旧記録 | 初回V2の107 pass・15 inconclusive、旧runのV-GRAD-2不成立、旧S3の`W2_not_met`、D案全体の未成立 | **遡って変更しない**。旧15件は旧runの結果として残し、新しいrunの結果と別に報告する |

---

# Part B 実装・検証計画

## B1. 変更対象

| ファイル | 変更 | 段階 |
| --- | --- | --- |
| `Stage5/checks/dummy/s5_19_verify_common.py` | G-R・G-Pの純粋な関数（比較、検出分類、参考負例の扱い）と候補値を追加。L-1の関数とcatalogは維持 | 2a |
| `Stage5/checks/dummy/check_dummy_s5_19_selftest.py` | 新しい規則の自己検査を追加（A2の各順、優先順位、構造と数値の分離、未定義値、参考負例） | 2a |
| `Stage5/checks/dummy/check_dummy_s5_19_port_2a.py`（新規） | 2aで移した関数について、移植元と同じ入力に同じ結果を返すことの確認（B4）。V1・V2のsourceに含めない | 2a |
| `Stage5/checks/dummy/s5_19_v2_g_path.py`（新規） | Gのtarget：設定、U0、前段、正常な試行、H1、負例、既存検査（A3.4）、pass上限、記録。`evaluate_g_records()`（B6）と`finalize_case()` | 2b |
| `Stage5/checks/dummy/check_dummy_s5_19_v2_g_selftest.py`（新規） | B4.1の類型別の期待値と、CPUで確かめられるG targetの部分の自己検査。V2のsourceに含め、launcherのgateとする | 2b |
| `Stage5/checks/dummy/check_dummy_s5_19_port_2b.py`（新規） | 2bで移した関数の、移植元との比較（B4）。V1・V2のsourceに含めない | 2b |
| `Stage5/checks/dummy/s5_19_v2_cases_model.py`、`s5_19_v2_cases_run.py` | 6型のG部分を、`g_records.jsonl`からの確定へ置き換える。G以外の検査は維持（A3.4） | 2c |
| `Stage5/checks/dummy/check_dummy_s5_19_v2.py`、`.sh` | `run-g`のmode、sourceの一覧、launcherの順序、summaryの再確認（B6） | 2c |
| 検証仕様（版9）、Policy §7.3、管理書、`FILES.md` | 採用された内容の同期 | 1 |

変更しないもの：本番コード、`s5_19_v1_support.py`と`s5_19_v1_cases_*.py`（J7）、`s5_19_v2_reference_backward.py`（再利用）、調査用script、記録用script `check_dummy_s5_19_v2_discrimination.*`（証拠のsourceとして凍結）。

### 記録用scriptと統合後の検証器の役割

| 項目 | 記録用script | 統合後の検証器 |
| --- | --- | --- |
| 役割 | 候補規則の識別力の測定。合否を決めない | V2の合否を決める |
| 比較関数 | script内の候補（凍結） | 比較器（`s5_19_verify_common`） |
| 調査用scriptへの依存 | あり（5モジュール） | なし（J8） |
| 初回V2との同一性の照合 | `S5_19_V2_RUN_DIR`を読む | 読まない（J8） |
| 自己検査 | script独自の118項目 | 比較器の自己検査に統合 |

## B2. 依存関係

```
J1〜J8の判断 → 正本の同期（1）
            → 比較器と自己検査（2a） → Gのtarget（2b） → case・runner（2c）
            → 自己検査・静的確認・コード監査（3）
            → V1全件・回帰の新run（4） → V2全件の新run（5） → 受入判断（6）
```

2aを先に監査できるようにする（比較器が変わるとV1の来歴の照合が変わるため）。V1 runの後に2b・2cのファイルだけを修正する場合、V1のsource一覧に含まれないので、V1 gateは保たれる。比較器を修正した場合は、V1を新しいrunでやり直す。

## B3. 段階と境界

| 段階 | 内容 | 成果物 | 確認方法 | 完了条件 | 承認 |
| --- | --- | --- | --- | --- | --- |
| 0 | 本書の判断 | 管理回答（J1〜J8） | 管理側の監査 | 正式採用の可否と次の範囲が決まる | **管理側・ユーザー**（J1はPolicyの変更なのでユーザーの決定） |
| 1 | 正本の同期 | Policy、検証仕様版9、管理書 | 文書の照合 | A7の差分だけが反映される | 段階0の承認に含む |
| 2 | 統合の実装（2a→2b→2c） | B1のコード | `py_compile`、`bash -n`、`git diff --check` | B4のCPU部分の検査が実装済み | **実装の承認**（段階0で別に受ける） |
| 3 | 自己検査とコード監査 | 実機の自己検査の結果、本体報告書の節 | 実機CPU、静的監査（`retained`の材料がA3.4のとおりであることを含む） | 全項目の成功、実行を妨げる指摘がない | **コード監査** |
| 4 | V1全229件と回帰10件 | 新しい`v1_runs`・`regression_runs` | summary、gate | 全件pass（管理側が確認） | **実行の承認**（CPU） |
| 5 | V2全122件（V-CAPを含む） | 新しい`v2_runs` | B4のGPU部分 | 収集が完全で、結果を提出（合否によらない） | **GPU実行の別承認**。1回 |
| 6 | 結果の判断 | 本体報告書の節 | A5.2、A9 | S19-4e-3の受入の可否が決まる | **管理側** |

段階5の完了はS19-4e-3の受入ではない。4e-4への移行、実artifact・privateの読取り、正式学習は、本書の範囲外である。

## B4. 検証の内容

| 段階 | 検査 |
| --- | --- |
| 3（CPU） | A2の各順、A2.5の境界（**H1は1e-3の直下・一致・直上、未定義、構造異常、非有限値**）、V-GRAD-3のkey・両側`None`・全体／channelのゼロ分母、N3の判定表（N3cが0・未定義を含む）、T3の選択の規則、seedの固定値、優先順位、参考負例の表、L-1関数とcatalogの回帰 |
| 3（CPU、記録） | B6の照合を合成記録で確かめる。期待値はB4.1の類型ごとに固定する。正常記録はB6.2の必須の証拠を揃え、判定欄の未知値・欠落・矛盾と、hashの文字列が揃った内容の矛盾が記録の不整合になることを確かめる |
| 3（CPU、移植の確認） | B7の表の関数について、移植前後で同じ入力に同じ結果を返すことを確認し、報告する。V2の依存にはしない。`evaluate_records`はB6で分類を変えるので対象外とし、B4.1で確かめる |
| 4 | V1全229件が新しいsourceでpass。回帰10件。旧V1 runを流用しない |
| 5（順序） | GPU事前記録 → 比較器の自己検査 → V1 gate → Gのtarget（U0-R、U0-P、FIX 9、R・P各41） → 19 IDのprocess → summary（Gの再確認を含む）。自己検査かV1 gateの失敗では、Gのtargetを起動せず全件`not_run` |
| 5（確認） | `g_evidence.ok`（記録の整合）、`g_evidence.measurement`（U0・H1の成立、停止位置、未実施の負例）、収集、source、H1 manifest、全測定が完了した場合の1,214論理pass・必須410件・参考16件、A3.4の検査、`review_required`、状態の内訳。exit 0だけを根拠にしない |
| 5（参考） | R側の実変化を旧runの値と比べ、差があれば理由を報告する。合否には使わない |

### B4.1 記録の自己検査の期待値

G以外のcaseはpassとした合成記録で、`evaluate_g_records()`と`mode_summarize()`の両方を確かめる。

| 類型 | 合成記録 | 条件の結果 | `g_evidence.ok` | `collection_complete` | `all_required_pass` | summaryのcode | 追加の期待 |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| ① 記録の不整合 | B6.5の①の各行 | error（`g_record_problem`） | false | false | false | 2 | 不整合の行の値を測定結果として採用しない。確定後の改変では保存済みの行を書き換えず、再計算の結果を`g_evidence.problems`に出す |
| ②-1 前提未成立・途中停止 | B6.5の②-1の各行 | inconclusive | true | true | false | 4 | 未実施の必須負例は`not_evaluated`のままで、`detected`にならない。停止位置と未実施分が`condition`に出る |
| ②-2 記録された実行異常 | B6.5の②-2の各行 | error | true | true | false | 4 | 前提未成立に丸めない |
| ②-3 比較の不成立 | G-Rの正常比較のfail、`retained`のfail、状態Eの不一致 | fail | true | true | false | 4 | 記録の不整合として扱わない |
| ③ 要確認だけ | H4、B_TOLの余裕（1e-7超）だけがある正常完了 | pass | true | true | true | 0 | `review_required`が空でなく、caseの状態は変わらない。受入は管理側の確認待ち |
| ④ 正常完了 | 全段階の完了、証拠の一致、要確認なし | pass | true | true | true | 0 | `review_required`が空。受入は段階6の判断で別に決まる |

**同じ欠落でも到達段階で結果が変わる組**を、対にして確かめる。

| 記録の内容 | 整合した途中停止（②） | 記録の不整合（①） |
| --- | --- | --- |
| `retained`の結果がない | 前の段階で停止し、`retained`は`not_run` | 行は`completed` |
| 必須負例の行がない | 前の段階で停止 | 行は`completed` |
| pass数が固定値より少ない | 前の段階で停止 | 行は`completed` |
| H1の結果がない | 参照の欠損・不一致を理由つきで記録 | `h1`段階は`completed` |
| U0のgateが成立していない | U0行も未成立で、R・Pが`not_run_u0_gate` | U0行は成立なのにR・Pは未成立と記録、またはその逆 |

自己検査と同じ規則を記録用scriptで測ったことは、統合後のコードが同じように動くことの証明にはならない。段階5で確かめる。

## B5. 停止・再相談の条件

| 状況 | 対応 |
| --- | --- |
| 自己検査の失敗 | GPUに進まない。原因を報告し、修正はコード監査へ戻す |
| V1・回帰の失敗 | V2に進まない。報告する |
| V2のfail・error・inconclusive・needs_review | **閾値・対象・seed・試行数を変えない。** 記録を保持して管理側へ戻す |
| H1の超過、必須負例の`missed`、D_P2の不成立 | 同上。規則の問題か実装の問題かを断定せず、記録を提出する |
| 実装の誤りが判明 | 修正をコード監査へ戻し、新しいrunの承認を受ける。通過するまで再実行しない |
| 候補値の変更が必要 | 別の計画・別のrunとする（§120.8） |
| 調査が10節を超える見込み | 調査用サブステップ・専用文書・専用チャットへの分離を管理側に諮る（§115） |

## B6. G記録からcase・summaryまでの契約

現行の`mode_summarize()`はresultsとinvocationsを集計するだけで、G記録を検証しない。次の3か所で同じ純粋関数を使い、**中間の要約を信用せず、保存した行から毎回求める**。

### B6.0 記録の整合と測定上のgateの分離

| 区分 | 問い | 記録先 | caseの状態 | summary |
| --- | --- | --- | --- | --- |
| 記録の整合 | 必要な行と証拠が揃い、run・source・hashが対応し、行の内部と行の間に矛盾がないか | `g_evidence.ok`、`g_evidence.problems` | 不整合はerror（`g_record_problem:<内容>`） | `collection_complete=false`、`all_required_pass=false`、code 2 |
| 測定の結果 | 整合した記録のもとで、前提・gate・比較が成立したか | `g_evidence.measurement`、caseの`condition` | A4・A5.1の状態 | 収集は完全のまま。非passがあれば`all_required_pass=false`、code 4 |

- **`g_evidence.ok`は記録の整合だけを表す。** `ok=true`は、U0・H1の成立や全測定の完了を意味しない。
- 「収集完全」は、必要な記録と停止理由を回収できたという意味である。全測定の完了や全件合格を意味しない。
- 記録の整合を先に確かめ、不整合の行の値は測定結果として採用しない。記録を正常系へ補完せず、前提の未成立を隠さない。測定の不成立を記録の不整合へ読み替えることもしない。
- 記録の分類は本節を規範とする。A2.6の「測定した関数を優先」は測定条件に適用し、記録の分類には適用しない。**移植元の`evaluate_records`との差**は次の3点で、数値基準と検出の判定は変えない。

| 状況 | 移植元 | 本節 | 理由 |
| --- | --- | --- | --- |
| 開始時の設定の記録がない例外の行 | 記録の問題 | 整合した実行異常（error、収集完全） | 例外の前に設定を保存できない場合がある |
| `budget_exceeded`で停止した行のpass数（上限＋1） | 記録の問題 | 整合した実行異常（error、収集完全） | 上限を超えた時点で停止した記録である |
| U0の実行異常 | 条件はinconclusive、異常は別欄 | 条件をerror（`u0_error`） | 例外をA4の前提未成立へ丸めない。FIX（`fix_error`）も同じ |

終了codeは次のとおりである。

| 呼出し | code |
| --- | --- |
| G target | 0：`valid=true`かつ`state=completed`。3：それ以外（整合した途中停止を含む）。caseの状態は反映しない |
| IDのprocess | 現行の`EXIT_FOR_STATUS`（pass 0、error 2、needs_review 3、fail 4、inconclusive 5） |
| summary | 0：`all_required_pass=true`。2：`collection_complete=false`。4：収集は完全だが、非passがある |

**全G caseがnot_runの場合（実装で明確化）**：自己検査かV1 gateの失敗でGのtargetを1つも起動していない場合、G記録は空である。41件すべてが`not_run`で2ファイルが空なら、何も主張していないので記録の不整合としない（`ok=true`、`measurement.not_started=true`、code 4）。1件でも`not_run`以外があれば不整合とする。

### B6.1 ファイルと担当

| 担当 | 入力 | 出力 |
| --- | --- | --- |
| launcher | target一覧 | 新しいrunのディレクトリに`g_records.jsonl`・`g_invocations.jsonl`（`target`、`line_start`、`line_end`、`exit_code`）。最後に読取り専用とし、SHA-256をログに出す |
| `run-g --target <t>` | U0の行、FIX、H1のファイル | 1 targetで1行（schema `s5_19_g_target_v1`） |
| `evaluate_g_records()`（新規、torchもGPUも使わない） | 上の2ファイル、現在の`sources()` | 条件ごとの結果、記録の問題の一覧、測定の結果の一覧 |
| IDのprocess（`run --id`） | `evaluate_g_records()`の結果 | caseの行（schemaは現行のまま）。`values.g_evidence`に証拠を記録 |
| `mode_summarize()` | results、invocations、G記録の2ファイル | 現行の`vc.summarize()`の結果＋`g_evidence`＋`review_required`。再確認の結果で、収集の完全性と合否を訂正する |

### B6.2 `evaluate_g_records()`の照合

**全行に共通の照合**（不成立は記録の不整合）：

| 項目 | 内容 |
| --- | --- |
| target | 期待する93 targetが、固定の順で各1行。欠測・重複・未知は問題 |
| invocation | 行範囲の連続、targetの一致、exit codeがB6.0の値と一致 |
| 行の識別 | schema、run ID、`status`、`g_rules_version`（検証仕様の版）、`candidates`がA2.5と一致 |
| source | 全行で共通で、現在の`sources()`と一致 |
| 状態 | `valid`と`state`の対応。`state`と証拠が次の表に合う |
| 負例 | 重複・未知のIDなし。適用外の整合 |
| caseの状態 | 行の`case`が、行の値から求め直した状態と一致 |

**行の状態ごとの必須の証拠**：

| 行の`state` | 意味 | 必須の証拠 |
| --- | --- | --- |
| `completed` | 計画した全段階が完了 | `valid=true`。全段階が`completed`で、次の表の証拠がある。開始時の設定が期待値（A2.6）と一致し、`unchanged=true`。pass数が固定値（A6.1）と一致。`expected_negatives()`の必須・参考の全IDが1回ずつ |
| `gate_not_met`、`partial` | 前提の未成立、または段階の実行異常で停止 | `valid=false`。`measurement.stopped_at`・`stop_state`、`progress_at_stop`、停止段階の理由。先行の段階は`completed`、後続は`not_run`。完了した段階の証拠。開始時の設定が期待値と一致。pass数は上限以内（`budget_exceeded`の停止だけ上限＋1） |
| `not_run_u0_gate` | U0が未成立で未実行 | `valid=false`。`u0_gate.met=false`。全段階が`not_run`。pass数0。負例の行なし |
| `config_changed` | 実行後に設定が変化 | `valid=false`。`config.after`、`unchanged=false` |
| `exception` | 段階の外の例外 | `valid=false`。`reasons`。設定の記録は問わない（開始時の読み戻しの不一致を含む） |
| 上記以外（`not_standard_json`を含む） | 標準の行でない | 記録の不整合 |

**R・Pの段階の証拠**（段階が`completed`のときに必須。停止した段階と`not_run`の段階には要求しない）：

| 段階 | R | P |
| --- | --- | --- |
| `setup` | `capture_window`、`videos_built` | 同左 |
| `U2_U3` | `U2_U3`（forwardの維持、各演算の受理） | 同左 |
| `normal` | `normal`（`W1=true`、各hash）、`gr_normal`、`h1_reference.manifest_sha256`。V-SR-2は`fixture_manifest_sha256` | `normal`、`gp`（正常の検査、揺らぎ、D_P2）。V-SR-2は同左 |
| `h1` | 適用外 | `h1`（`judged=true`、`met=true`、全単位の`rows`、`limit`、`manifest_sha256`）、`w2` |
| `negatives` | 必須の全ID | 必須・参考の全ID |
| `retained` | A3.4の該当する結果 | 同左 |

**U0・H1・FIX**：

| 対象 | 整合した記録（測定の結果） | 記録の不整合 |
| --- | --- | --- |
| U0 | U0行が未成立を理由つきで記録し、R・Pが`not_run_u0_gate`で、`u0_gate`の`met`とSHA-256がU0行と一致。`stop_state`が`gate_not_met`ならinconclusive（`u0_gate_not_met`）、実行異常ならerror（`u0_error`） | `met`が`u0_line_gate()`の再計算と異なる。SHA-256が異なる。U0が成立しているのにR・Pが未実行。未実行の行に測定値がある。U0行がない |
| H1 | `judged=false`で理由が`h1_reference_missing`・`h1_reference_mismatch`、段階が`gate_not_met`：inconclusive。`judged=true`、`met=false`、値が再計算と一致：inconclusive（`reference_production_gross_mismatch`）。片側`None`・shape不一致・非有限値で段階が実行異常：error | `judged=true`で、manifestのSHA-256がRの`h1_reference`と異なる。`rows`が欠ける。`met`・各行が`peak ≤ limit`の再計算と矛盾する。`h1`が`completed`なのに`met=true`でない。`judged=false`で理由がない |
| FIX | FIX行が未完了を理由つきで記録し、V-SR-2のR・Pが`fixture_mismatch`で`gate_not_met`：inconclusive。FIX行が実行異常なら、条件はerror（`fix_error`）。R・Pが内容の不一致を検出して停止：inconclusive | FIXが`completed`なのに、manifest・SHA-256がない、またはsourceが異なる。R・Pの`normal`が`completed`なのに、使ったSHA-256がFIX行と異なる。FIX行がない |

H1の参照の欠損の原因（Rの停止、ファイルの喪失など）は判定しない。Rが保存を記録している場合も、A5.3のinconclusiveとし、理由とRの記録を`condition`に残す。

**判定欄の値域と根拠（§149 GINT-R1）**：未知の値や欠落を成功側に倒さない。測定をやり直さず、保存した根拠と分類の対応だけを確かめる。

| 対象 | 許容値 | 保存した値からの確認（不一致は記録の不整合） |
| --- | --- | --- |
| 段階の`state` | `completed`、`not_run`、`gate_not_met`、`unverified_op_used`、実行異常の状態 | — |
| 負例の行 | `state`：`started`、`completed`、`error`、`not_applicable`。`detection_test`：`detected`、`missed`、`not_evaluated`、`error` | `completed`の行は`negative_expected()`で、種別ごとに分類・理由・`negative_outcome`を求め直す（下表） |
| G-Rの正常比較 | `pass`、`needs_review`、`fail`、`error` | `pass`は理由なしで、全体の差が0（V-GRAD-3はB_TOL以内）。`needs_review`はR_REVIEW以内。`fail`・`error`は理由あり |
| G-Pの正常比較 | `normal_checks_status`：`pass`、`fail`、`error`。`state`：`measured`、`inconclusive` | 型ごとの検査の組、揺らぎの3組と最大、閾値、正常差からD_P2と状態を求め直す |
| `retained` | `pass`、`fail`、`error` | 期待のkeyがちょうど揃い、状態が各結果の内容と一致する |
| W2 | `met`、`not_met_needs_investigation`、`undefined` | 保存した距離から状態・比・H4の印と一覧を求め直す（要確認を隠さないため） |

| 負例の種別 | 根拠 |
| --- | --- |
| T3 | 対象単位の`target_unit_failed`、比較の状態、実効量、G-Rの正常比較 |
| G-Pの系統的摂動 | `gp.value`と行の閾値からのD_P1、実効量、G-Pの正常比較 |
| T4、N1、N2、n1g | 注入の記録（`logs`、`windows`）、`effective_values`、実変化。Rは比較、PはD_P1 |
| N3 | `mix`の呼出し、N3・N3cの実変化、比較（`n3_detection`） |
| V-ADP-3 | 区別して確認：`expected_checkpoint_error`（例外、有限なforward、呼出し数）、`numeric_fail`（勾配）、`logits_detected`（Pのみ。差 > 1e-5） |
| n1、n2 | `states_differ`、実効量。`rng_checks`、`pre_state_differs`。状態Eの正常対照 |

型が誤っていて読めない記録も記録の不整合とし、summaryは出力する。

**完了した段階の証拠とH1・FIXの内容（§149 GINT-R2）**：

| 対象 | 確認 |
| --- | --- |
| 正常な試行（完了した`normal`） | 8回の順序と状態、各passのhash、名前の集合（`expected_sorted_sha256`）、`R_not_identical`・`Q_not_identical`・W1の再計算、期待集合・family・比較開始state・fixture内容のhash |
| H1のR側 | 下の本文が、条件、run、source、D1の設定、Rの`normal`と一致する。`tensors_sha256`が、R 1回目とQ 1回目のpassのhashと一致する |
| H1のP側（判定済み） | `body_sha256`とファイルのhashがRと一致する。RとPの`normal`、本文が、期待集合・family・state・fixture内容・fixture・groupsで一致する |
| FIX（完了） | 保存したmanifestのhashが`manifest_sha256`と一致する。preset、run、source、設定、各ファイルのhash、入力が揃う |

**hashの区別**：H1のmanifestファイルは`tensors`を含み、`manifest_sha256`はファイルのhashである。行に保存する本文は`tensors`を除き、代わりに`tensors_sha256`を持つ。本文のhashは`body_sha256`で、ファイルのhashとは比べない。FIXの行のmanifestは、ファイルと同じ内容である。

測定で本当にkeyが一致しなかった場合は、hashの名前の不一致を記録の不整合とせず、A2.2の比較のfailとして残す。未到達の段階には証拠を要求しない（B4.1）。

**条件の結果**は、R・P・H1・既存検査の状態と、U0・FIXの測定の結果のうち、最も重いものとする。**その条件のR・P・FIX・U0の行に記録の不整合があれば、`error`（`g_record_problem:<内容>`）とする。** Rの負例は、R・Pの有効な完了、H1の成立、来歴の問題がない場合だけ採用する（§127のDISC-R2を継承）。

未実施の必須負例は`not_evaluated`とし、理由に`not_run:<停止段階>`、または`not_adopted:<理由>`を残す。`detected`にはしない。

### B6.3 caseの行からの追跡

`values.g_evidence`に次を記録する。

| 欄 | 内容 |
| --- | --- |
| `g_records_sha256`、`g_invocations_sha256` | 確定に使ったファイルのSHA-256 |
| `lines` | R、P、U0-R、U0-P、（V-SR-2は）FIXの行のSHA-256。行がなければ`null` |
| `g_rules_version`、`candidates` | 規則の版と候補値 |
| `record_problems` | この条件に関する記録の不整合（なければ空） |
| `condition` | 状態、すべての理由、U0・FIXの測定の結果、H1の結果、停止位置（経路、段階、`stop_state`）、未実施の負例のID |
| `detection_tests` | 必須の負例ごとの結果と理由、参考の結果と補助の比 |
| `retained` | A3.4の検査の結果。未実施なら`not_run` |
| `review` | H4の単位・比・本番の標本数、V-GRAD-3の全体とchannelの最大。未測定なら`not_measured` |

### B6.4 summaryでの再確認

`mode_summarize()`は、`vc.summarize()`の後に次を行い、結果を`g_evidence`に出す。

1. 2ファイルのSHA-256を求め、41件のcaseの`g_evidence`と一致することを確かめる。
2. `evaluate_g_records()`を再度実行し、93 targetの記録の整合を確かめる。
3. 41件それぞれについて、caseの状態・理由・`g_evidence`が、再計算の結果と一致することを確かめる。

| 欄 | 内容 | 反映 |
| --- | --- | --- |
| `g_evidence.ok` | 上の1〜3がすべて成立し、記録の不整合がない | falseなら`collection_complete=false`、`all_required_pass=false`、code 2 |
| `g_evidence.problems` | 不整合の一覧。確定後の改変では再計算の結果を含む | 同上 |
| `g_evidence.measurement` | U0-R・U0-Pの成立の状態、H1の成立・不成立・未判定の件数、停止した行と位置、未実施の必須負例の件数、条件の状態の内訳 | 合否は既存の`all_required_pass`（全required caseがpass）で決まる。この欄から別に判定しない |
| `review_required` | H4（case、経路、単位、比、本番の標本数）、B_TOLの余裕（case、全体、channelの最大）、未測定の条件 | 終了codeを変えない |

`g_evidence.ok=false`のとき、summaryの状態の内訳は保存した行の集計にすぎず、有効な結果として使わない。

**現行の`vc.summarize()`とV1のsummaryは変えない**（V2のmodeだけで加える）。**`all_required_pass=true`は、受入を意味しない。** 受入は、`review_required`の確認を含めて管理側が判断する（A5.2、J4、J5）。

### B6.5 異常の扱い

| 類型 | 状況 | caseの行 | summary |
| --- | --- | --- | --- |
| ① | targetの行の欠測・重複・未知、異run、source等の不一致、exit codeの不一致、標準でない行 | error（`g_record_problem`） | 不完全、code 2 |
| ① | `completed`の行の証拠の欠落（pass数の不足、負例、`retained`、`w2`、段階の証拠、設定） | error（`g_record_problem`） | 不完全、code 2 |
| ① | B6.2の表のU0・H1・FIXの不整合 | error（`g_record_problem`） | 不完全、code 2 |
| ① | G targetの完了後に、G記録が変わった | 確定時の`g_evidence`が残る | SHA-256の不一致で不完全、code 2 |
| ① | caseの行の改変 | 保存された行のまま | 再計算との不一致で不完全、code 2 |
| ① | launcherが途中で止まった | 行なし | summaryなし。不完全として扱う |
| ②-1 | 整合した前提の未成立・途中停止（U0、H1の超過・未定義・参照の欠損・不一致、W1、P3、P4、`config_changed`、fixtureの不一致、D_P2） | inconclusive。停止位置と未実施分を`condition`に記録 | 完全、`all_required_pass=false`、code 4 |
| ②-2 | 整合した実行異常（例外、OOM、非有限値、`budget_exceeded`、`mapping_failed`、U0・FIXの実行異常） | error | 完全、`all_required_pass=false`、code 4 |
| ②-3 | 整合した比較の不成立（G-Rの正常比較、G-Pの正常対照、状態E、`retained`） | fail | 完全、`all_required_pass=false`、code 4 |
| ③ | H4、B_TOLの余裕の要確認だけ | pass | 完全、`all_required_pass=true`、code 0、受入は管理側の確認待ち |
| ④ | 正常完了で証拠が一致 | pass | 完全、`all_required_pass=true`、code 0 |

G targetの実行異常が記録されずに行がなければ（プロセスの強制終了など）、②-2ではなく①である。

**限界**：これは取り違え・欠測・部分的な改変の検出である。すべてのファイルを整合させて書き換えることは検出しない。ログのSHA-256との照合を、提出時の確認に残す。

## B7. 移植の対応（J8のA案）

| 移植元（記録用script以外は調査用script） | 関数 | 移植先 |
| --- | --- | --- |
| `check_dummy_s5_19_v2_discrimination.py` | `compare_exact`、`compare_branch_sum`、`rel_pair`、`noise_of`、`dp_threshold`、`classify_detection`、`auxiliary_ratios`、`record_only_effect`、`effective_ok`、`w2_rows`、候補値 | `s5_19_verify_common.py` |
| 同上 | `expected_negatives`、`expected_passes`、`seed_of`、`build_condition`、`build_sr2`、`fix_run`、`load_fixture`、`t3_targets`、`perturb`、`faulty_passes`、`injected_negative`、`n3_negative`、`adp3_negative`、`adp3_early_result`、`sr2_state_negatives`、`gp_detect`、`gp_prerequisites`、各段階、`case_state`、`evaluate_records`（`evaluate_g_records`の元） | `s5_19_v2_g_path.py`。`full`／`grad2`のscopeは移さず、統合仕様の一覧だけにする |
| `check_dummy_s5_19_v2_reference_check.py`（`rc`） | `u0`、`setting_run`、`OPS`、`W2_FACTOR`、`w2_unit`、`tensor_sha256`、`line_sha256`、`GateNotMet`、依存する単体検証 | `s5_19_v2_g_path.py` |
| `check_dummy_s5_19_v2_determinism_check.py`（`dc`） | `requested`、`apply_variant`、`actual_config`、`hashing_run_trial`、`not_identical` | 同上 |
| `check_dummy_s5_19_v2_layer_isolation.py`（`li`） | `DEFAULT_CONFIG`、`check_default_config` | 同上 |
| `check_dummy_s5_19_v2_design_measure.py`（`dm`） | `ORDER`、`EFFECTIVE_RANGE`、`run_trial`、`make_error`、`apply_error`、`choose_targets`、`deterministic_units`、`distance`、`units_of`、`check_finite` | 同上 |
| `check_dummy_s5_19_v2_noise_diag.py`（`diag`） | `group_of`、`_setup_grad3`、`relative`、`_runtime` | 同上 |
| `s5_19_v2_reference_backward.py` | 全体 | 移植せず、そのまま使う |

`evaluate_records`は移植元であり、記録の分類はB6に従って変える（B6.0の差分）。

**2aでの配置の補足**：`w2_rows`が使う`w2_unit`・`W2_FACTOR`と、`dm.distance`（`g_distance`）、`diag.relative`（`g_relative`）は、純粋な関数なので`s5_19_verify_common.py`へ移した。A2.5の境界を単体で検査できるよう、測定済みの式を同じ不等号で`h1_unit`、`d_p1_met`、`d_p2_met`、`n3_detection`、`logits_detected`として切り出した。2bはこれらを呼び、式を重複させない。

**移植しないもの**：`diag.v2_identity`と`S5_19_V2_RUN_DIR`（初回V2との同一性）。正式の検証器は旧runを読まない。fixtureの内容は同じrunの中で記録し、R・P間で照合する。

**依存の向き（2bで決定）**：`StaleListRegionA`、`_raw_rng`、`_same_raw_rng`、`_saved_matches_raw`は`s5_19_v2_g_path.py`へ移し、依存はcase→G pathの一方向とした。case側の同名は、凍結した記録用scriptのimportが解決するように再公開するだけである。

---

# Part C 管理側への判断依頼

**決定：J1はユーザーがA案を採用した（2026-11-05、§146）。J2〜J8は§145.3の管理判断でA案とした。** 以下は判断時の記録である。

| ID | 事項 | 選択肢 | 推奨と理由 | 影響 |
| --- | --- | --- | --- | --- |
| **J1** | Policy §7.3のL-1との関係 | A：Policyの該当行を、V2のGPU比較についてG-R・G-Pへ改める。B：Policyを変えず、検証仕様で例外を定める | **A**。Policyは検証仕様に優先するので、Bでは矛盾が残る。§7.3の「勾配G」「parameter別勾配」に加え、Policy冒頭（§1の勾配比較の記述）と「S4-6 resume」の適用範囲、検証仕様の§0・§1も同じ判断で整理する。R-3当時の基準は履歴として残し、V1と新しいV2を区別する | ユーザーの決定が必要 |
| **J2** | V2に必須負例を含めるか | A：各G caseの中で負例も測る（1,214論理pass）。B：V2は正常な試行だけ（656論理pass）とし、旧runの識別力を参照する | **A**。統合後のコードで識別力を確かめられ、同じrunの証拠になる。Bは別source・別runの証拠に依存する | 1,214はG測定の論理passだけである（A6.1）。所要時間は保証しない（旧runの1,150論理passは約7分） |
| **J3** | 1 ID 1 processとの両立 | A：Gのtarget（93 process）が`g_records.jsonl`を作り、IDのprocessがそこからcaseの行を確定し、summaryが再確認する（B6）。B：caseの行そのものをR・P別にしてcatalogを変える | **A**。catalog（122件）とsummaryの形式を保てる | A：process数は112 |
| **J4** | H4の反映 | A：caseの状態は変えず、summaryに一覧を出し、S19-4e-3の受入判断で確認を必須とする。B：H4のある条件をneeds_reviewとする。C：W2をgateに戻す | **A**。原因が未確定のまま機械的に止めず、確認を省略もしない。一覧・値・群・理由を提示し、V2の全件passとは別に管理側の明示的な確認を受入条件にする。未確認を自動承認にしない。Bなら旧runの傾向から18条件が個別判断になる見込み。CはS3の問題が残り、V-VID-1・V-SR-2が先に進めない見込み | Aでは`all_required_pass=true`でも受入にならない |
| **J5** | B_TOLの余裕 | A：合否はB_TOL（1e-6）で決め、1/10（1e-7）超は要確認として表示。B：1/10超もinconclusive | **A**。§120.8の1/10は候補の採否の条件であり、既存の合否条件だったかのように書き換えない。1e-7超はH4と同様に受入判断で確認する | Bは余裕約1.4倍の条件で止まりやすくなる |
| **J6** | V-GRAD-2の`all_gradients_G` | A：gateから外し、全parameterの比較結果は記録する（版8の要求はcontext経路。全parameterはV-GRAD-4が担当）。B：G-Rの厳密一致のgateとして残す | **A**。全parameterの負例を測っていない比較をgateにしない。参考にするのは数値の比較だけで、構造の不一致・非有限値・実行異常は無視しない。全parameterのW1は維持する。**V-GRAD-4と異なるfixture seedでの全parameterの検査を外す差分は明記する**（A9） | Bは初回の測定になり、必須負例の設計が追加で必要 |
| **J7** | V1のCPU stubのG（V-VID-1、V-LOSS-2、V-LOSS-4） | A：L-1のまま。B：厳密な比較へ変える | **A**。stubに揺らぎの問題は確認されておらず、参照backwardの対象でもない。共通比較器の変更の影響はV1全件・回帰で確認する | Policy・検証仕様でV1とV2の規則が分かれる |
| **J8** | 実装の構成 | A：必要な関数を正式のモジュールへ移し、調査用scriptと旧runを読まない。B：調査用scriptをimportする | **A**。正式の検証器を調査用scriptと初回V2の記録に依存させない。fixtureの内容は同じrunの中で記録・照合する | 移植の対応はB7。同じ入力での比較をB4で確認する。共通モジュールの変更後は旧sourceの再現性を主張しない |

J1の採用と作業開始のユーザーの指示（§146）を受けて、段階1と2aを行った。**2b・2c、コード監査、V1・回帰の実行、V2のGPU実行は、B3のとおり段階ごとに別の確認・承認とする。**

本書は、追加のGPU実行、V2全体合格、S19-4e-3の完了、4e-4移行を意味しない。実artifact・privateの読取り、正式学習は承認されておらず、internal_testの封印を継続する。
