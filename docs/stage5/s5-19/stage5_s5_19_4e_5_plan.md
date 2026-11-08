# S5-19 S19-4e-5 計画：A-CMP-1〜12（比較・採否ロジックの追加検証）

| 項目 | 内容 |
| --- | --- |
| 作成日 | 2026-11-06 JST |
| 最終更新日 | 2026-11-06 JST |
| 版 | 11（§185の回答とV0-R1、V0-R2の修正を反映。§186） |
| 担当 | S5-19実装チャット |
| 根拠 | 報告書§176（再監査・CPU実行承認）、§174（実装監査）、§172（計画受入・実装承認）、§170（計画監査・K1〜K4回答）、§168.4（計画の依頼）、§9.3・§11.3・§36.5（期待case）、§37.1・§39.3（比較の監査）、Policy §6.3〜6.6・§7.5.1 |
| 状態 | **版2を§172で受入れ。§3の実装、C-1〜C-5の修正、構文・静的確認まで完了し、§174の修正まで反映し、§176で静的確認上の解消を確認（報告書§177）。A-CMPの開発時CPU実行（run `20261106T072516Z`、67件全pass）を含めて§179で4e-5を受入れた。これはS19-6の正式な判定ではなく、実データへの適用やV3の成立を示さない。** |

凡例：［コード］＝リポジトリのコードで確認、［文書］＝文書で確認。

## 0. 要約

- 4e-5は、`stage5/s519/comparison.py`と`compare_stage5_s5_19_runs.py`を、実結果を見る前に手計算可能な合成値で検証する。catalogの**12 ID・67 case**はそのまま使い、変更しない（43 IDとは別のsummary）。
- 期待値はfixtureに直接書き、比較関数から計算しない。境界は両側を確認する。
- **コードの静読で、Policyとの差または未確定の点を6件見つけた（§2）。** 回答（§9）に従い、C-1〜C-5を修正し、C-6は最終報告の工程へ送る。最も重要なC-1は、Frame P/Rの定義喪失の分類を実結果の前に固定するものである。**検出ゼロの候補が全体の選択を止めなくなることは保証しない（§2）。**
- A-CMPは入力の実体を読まない。CPUのみで、GPU、実artifact、H5、checkpointを使わない。
- 正式な合否は最終sourceのS19-6で判定する。実行順は selftest → A-CMP → V1 → 回帰 を推奨する（§7）。

## 1. 範囲

| 区分 | 内容 |
| --- | --- |
| 比較対象 | 候補とC0（同seed・同epoch）、C2とC1（追加効果）、同位置のC2-kとC1-k（記述のみ） |
| 検証対象 | `comparison.py`の全判定、`run_state.select_aux_best`、比較CLIの入力来歴と共有出力 |
| 含まない | 実結果への適用（全27run完了後）、表示の整形、43 ID、4e-4の入口・launcherの限定確認（4e-4計画§12で管理） |
| 触らない | catalog（`vc.ACMP_CASES`）、閾値（Policy §6.4〜6.6）、遠隔FPの定義（Q4d-1）、実行予定CSV |

**固定条件（Policy、実験前に確定済み）：** 固定epoch 5/10/20、seed 42/100/200、全20epoch、丸め前の値で比較、未定義の0埋めなし、seed置換なし。

## 2. コードの確認で分かった点

いずれも実結果を見る前の修正であり、閾値は変えない。扱いは§170の回答に従う。

| ID | 事実 | 影響 | 提案 |
| --- | --- | --- | --- |
| **C-1** | Frame存在Precisionは、候補がframeを1つも陽性としなければ未定義になる（`_geometry`の`tp + fp == 0`）。現行の`non_deterioration`は、これを未定義として扱う | Frame P/Rの定義喪失を失敗と分類する規則がなく、現在の実装が片側未定義を失敗とするのはP0の幾何だけである（§37.1-R3） | **K1：定義喪失の分類だけを§2.1のとおり固定する** |
| C-2 | TP0の比較出力に分母がない。CLIは`gt_positive_videos`を読むが［コード`compare_stage5_s5_19_runs.py:62`］、`comparison.py`はこれを使わない | Policy §6.4「GT陽性動画を対象とし分母を明示」を満たさない | 分母をseed・比較側ごとに出力する。分母の不一致は`ComparisonInputError`。件数は非負整数でTP0≦分母。欠測を0へ変換しない |
| C-3 | `_macro_on_common`は候補seed 42のkeyだけを見て`.get`で読む。`paired_video_ap`と異なり、keyの不一致を拒否しない［コード`comparison.py:170`］ | 片側にだけある動画を見落とす | 候補・基準の全seedでkey集合を照合する。**集合の不一致は入力不整合で拒否し、同じkey内の正当な未定義は共通集合からの除外とする。** 集合、件数、理由を保持する |
| C-4 | CLIは`PRESETS × SEEDS`の名前だけを読むので、`run_root`にある未知のrunディレクトリを無視する［コード`compare_stage5_s5_19_runs.py:181`］ | §9.3 A-CMP-12の「未知run」を検出しない。別条件のrunの混入に気づけない | 期待する論理run名の欠落は未完了、**未知名のrunディレクトリは`ComparisonStop`で停止する。** 同名ディレクトリが作れないことでは内容の重複・取り違えを防げないので、既存のpreset・seed・split照合も維持する |
| C-5 | `final`は両代表を返すが、位置の違いを明示しない | Policy §6.5「最良C1と最良C2の位置が違えば、方式＋位置を含む構成全体の比較と明示」 | 両代表があれば同位置／異位置を真偽値で出力する。**代表が片方しかなければnull（適用外）とし、falseと混同しない。** 異位置なら、方式だけの優劣と読めないことの説明を固定文で出力する |
| C-6 | 比較CLIはwindow不一致を読まない。値は`metrics.json`にある［コード`evaluation.py:417`］ | Policy §6.5は表示を求めるが採否に使わない。§9.3の入力schema案には含まれていた | **比較CLIへの追加は延期する。省略ではなく必須報告事項である。** 最終報告の工程で集計する。担当・成果物・完了条件は管理書「S19-11の必須報告」に記載（K4） |

補足（§183で訂正）：`parameters`にCLIが渡す`measured.total`は、`module_parameter_counts`が`s519_context`だけを数えるので、**追加parameter数そのものである**（C0は0）。版2〜8の「総数」は誤りだった。`comparison.py`のコメントも§184で直し、§185で承認された（D-12）。判定には影響しない。

### 2.1 K1の規則（§170.3）

**これは、検出ゼロの候補を不採用にして選択を進めるために判定順序を緩める決定ではない。** 正当なFrame指標の定義喪失をどう分類するかの事前固定である。今回変更するのはこの分類だけで、P0の「共通なし→喪失→平均」の順序、必須未定義を失敗より優先する契約、Pooled Dice・point Recall・P0幾何の扱いは変えない。

| 同seed・同epochのFrame P/R | 分類 |
| --- | --- |
| 基準で定義、候補で正当に未定義 | そのFrame項目の非悪化失敗（定義喪失） |
| 両側未定義 | 判定不能。0埋めしない |
| 基準だけ未定義 | 判定不能。0埋めしない |
| 欠測（keyなし）、入力失敗、表の停止 | 定義喪失に変換しない。判定不能（入力失敗と停止は評価成立の段階で止まる） |
| 複数seedで喪失と判定不能が併存 | **失敗情報を保持した判定不能** |

- C0比較だけでなく、**代表C2対C1の非悪化にも同じ規則を適用する**（同じ`non_deterioration`を通る）。
- **epochの結果：** Frameの喪失だけで他が定義済みなら`deteriorated`。別の必須未定義があれば`undetermined`で、失敗理由も保持する。
- **検出ゼロの候補への効果：** 予測が全くない候補では、P0幾何の共通集合もなくなり得る。その場合は既存の順序どおり`undetermined`のままで、**全体の選択は止まり得る。** この規則で必ず選択が進むとは説明しない。

## 3. 実装するファイル

| ファイル | 区分 | 内容 |
| --- | --- | --- |
| `checks/dummy/s5_19_acmp_fixtures.py` | 新規 | 手計算可能な9条件×3seed×20epochの表（§4）。stdlibのみ |
| `checks/dummy/s5_19_acmp_cases.py` | 新規 | A-CMP-1〜11（純粋関数）。stdlibのみ |
| `checks/dummy/s5_19_acmp_cases_cli.py` | 新規 | A-CMP-12（CLIと実ファイル）。Torchを使う |
| `checks/dummy/check_dummy_s5_19_acmp.py`・`.sh` | 新規 | V1と同じ形（1 process 1 ID、`ids`、`list-ids`、`run`、`not-run`、`summarize`、`coverage`） |
| `stage5/s519/comparison.py`、`compare_stage5_s5_19_runs.py` | 変更（K1〜K3の回答後） | C-1〜C-5 |
| `docs/stage5/FILES.md`、管理書、報告書 | 更新 | 記載の同期 |

## 4. fixtureと期待値

**基準表：** C0はepochごとにAP 0.50（退化なし）、Recall@FPR 0.40、Dice・Recall・Precision 0.60、TP0 1（分母17）、18動画のAP・Dice、Frame P/R 0.80、遠隔FP 100、動画別絶対誤差 0.10、幾何`status: ok`。「良い候補」はこれにAP +0.01、Recall@FPR +0.02、動画別AP +0.01を加えたもので、`adoptable`になる。各caseはここから1か所だけ変える。

**守ること：**

- **期待値はfixtureに数値で書く。** 比較関数やその定数から計算しない。例：`ap_mean_diff`の期待値は+0.0053、`wins`の期待値は10。
- **境界は両側を確認する。** 片側の値がちょうど閾値、もう片側がその1ulp外である。
- **浮動小数の扱い：** 0.005は2進で正確に表せず、`0.505 − 0.5`は閾値に一致しない場合がある。比較は許容差なしの`>=`のままとする。ちょうど閾値の値を作るときは片方の値を0とし（差が閾値そのものになる）、**平均後の値が閾値と厳密に等しいことをfixtureが確認し、そうでなければ`error`にする。** 許容差の追加は規則の変更になるので行わない。**例外は0.05である。** 現行の計算（`math.fsum`の後に3で除す）では、どの3値の平均も0.05にならない（等しい3値は上隣のfloat、和が1つ下なら下隣のfloatになる）。これはこの計算についての事実で、数学的平均や別の平均アルゴリズムへ一般化しない。この境界だけは、`math.nextafter`で求めた下隣のfloatが通過、上隣のfloatが失敗であることを厳密一致で確認する。fixtureがその値を作れなければ`error`とする。**各seedの増加が0.05でも通過するとは説明しない**（上隣へ丸まって失敗する）。許容差と平均アルゴリズムは変更しない（§174.3）。
- **失敗の理由を確認する。** 例えば2cは、`conditions`のうち`seed_direction`だけがFalseで他がTrueであること。
- **定数の確認：** `A-CMP-1:unrounded_values`で、`comparison.py`の閾値がPolicyの値と一致することを、Policyの数値を直接書いて確認する。

## 5. 期待case（catalogのとおり）

### A-CMP-1〜4：閾値と集約

| ID | case | 入力と期待結果 |
| --- | --- | --- |
| 1 | `ap_0_005_boundary` | 3seed平均差 ちょうど+0.005で`ap_mean`真、1ulp下で偽 |
| 1 | `recall_0_01_boundary` | ちょうど+0.01でその水準を数え、1ulp下で数えない |
| 1 | `ap_floor_boundary` | 改善epoch以外の平均差と各seedの期間平均差が、ちょうど−0.005で通過、1ulp下で不通過 |
| 1 | `dice_floor_boundary` | pooledとmacroが、ちょうど−0.01で通過、1ulp下で不通過 |
| 1 | `frame_floor_boundary` | Frame P/Rが、ちょうど−0.02で通過、1ulp下で不通過 |
| 1 | `remote_fp_1_05_boundary` | C0平均100に対し候補105で通過、(105, 105, 106)で不通過 |
| 1 | `geometry_0_05_boundary` | 中央値の増加の平均が、0.05の下隣のfloatで通過、上隣のfloatで不通過（厳密一致）。各seed 0.05は上隣で不通過（§4の例外） |
| 1 | `q_0_0025_boundary` | Q差 ちょうど0.0025は同程度でない（`<`）、1ulp下は同程度 |
| 1 | `unrounded_values` | 差+1e-9を丸めず扱う。閾値定数がPolicyの値と一致する |
| 2 | `same_seed_mean` | 平均差だけでは誤対応を検出できない（等重みならどの組合せでも同じ値になる）ので、**同seedの差ベクトル、正差のseed数、標本SDを独立の期待値と照合する。** base=(0.125, 0.375, 0.625)、candidate=(0.250, 0.500, 0.750)（seed順42/100/200）で、差(0.125, 0.125, 0.125)、平均0.125、正差3、標本SD 0。**baseを循環させた入力**では差(−0.125, −0.125, 0.625)、平均は同じ0.125、正差1で、seed方向が偽になる。辞書の挿入順を変えた対照では、seedキーの対応が保たれ、最初の結果と一致する。浮動小数の丸め誤差を検出の根拠にしない |
| 2 | `two_of_three_epochs` | 改善2 epochで成立、1 epochで不成立 |
| 2 | `other_epoch_floor` | 改善2 epochでも、残りのepochが下限未満なら不成立 |
| 2 | `seed_period_floor` | 1seedの期間平均が下限未満なら不成立 |
| 2 | `2a_one_positive_seed` | (+0.020, −0.001, −0.002)：seed方向のみ偽 |
| 2 | `2b_two_positive_seeds` | (+0.010, +0.006, −0.001)：seed方向は真 |
| 2 | `2c_zero_is_not_positive` | (+0.016, 0.0, −0.0001)：平均約+0.0053、正は1、seed方向のみ偽（§36.5） |
| 2 | `2d_unrounded_positive` | (+0.020, +1e-9, −0.004)：平均約+0.0053、正は2、seed方向は真（§36.5） |
| 2 | `2e_all_positive_mean_short` | (+0.004, +0.004, +0.004)：`ap_mean`のみ偽 |
| 3 | `median_and_majority` | 中央値>0でも過半数に届かなければ偽（9勝、1同値、8敗）。逆の「過半数で中央値≦0」は存在しないので、両方満たす場合と両方満たさない場合を対照とする |
| 3 | `ties_not_wins` | 差0は勝ちに数えず`ties`に入る |
| 3 | `eighteen_needs_ten` | 18動画で9勝は偽、10勝は真 |
| 3 | `common_set_exclusions` | GT陽性でない動画、1 runでも未定義の動画を除く。件数と理由をprivateに残す。集合の不一致は`ComparisonInputError` |
| 4 | `two_levels_required` | 1水準で偽、2水準で真、1水準＋未定義1水準で未確定（None）、0水準＋未定義1水準で偽 |

### A-CMP-5：非悪化

| case | 入力と期待結果 |
| --- | --- |
| `pooled_dice` | 下限の内外。失敗名が`pooled_dice`である |
| `macro_dice_common_set` | 共通集合だけで平均する。key集合の不一致を**候補・基準の全seed**で`ComparisonInputError`として拒否する。同じkey内の未定義は除外し、集合、件数、理由を保持する（C-3） |
| `point_recall` | −0.01の内外 |
| `tp0_mean_and_per_seed` | 平均が増えれば失敗。平均が同じでも1seedの増加が2なら失敗。増加1は通過。**分母がseed・比較側ごとに出力にある。分母の不一致、負の件数、TP0＞分母を拒否する。欠測は0にならない（C-2）** |
| `frame_presence` | P/Rそれぞれ−0.02の内外。§2.1の表の全行：喪失だけで他が定義済みなら`deteriorated`（失敗名を確認）、両側未定義・基準だけ未定義・keyなしは`undetermined`で値が0にならない、複数seedで喪失と判定不能の併存は`undetermined`で失敗情報を保持。C2対C1でも喪失は`not_satisfied`、判定不能は`undetermined` |
| `remote_fp` | 候補の平均がC0の1.05倍以下。`n_gt_near`、`n_gt_scale_undefined`を加えない |
| `remote_fp_c0_zero` | C0=0で候補0は通過、候補1は失敗 |
| `geometry_lost_fails` | C0で定義、候補で未定義は`deteriorated`（判定不能でない） |
| `geometry_seed_order_invariant` | seedの並びを変えても結果が同じ。優先順位は 共通なし → 喪失 → 平均 |
| `required_undefined_with_other_failure` | 必須未定義と別項目の失敗が併存すると`undetermined`で、失敗も列挙される（§37.1-R3）。**予測が全くない候補：Frameの喪失があってもP0幾何の共通集合がないseedがあれば`undetermined`で、喪失の失敗情報を保持し、全体の`final`も確定しない（§2.1）** |
| `point_precision_report_only` | Precisionが大きく下がっても失敗にならず、値は報告される |

### A-CMP-6〜11：欠測、退化、選択

| ID | case | 入力と期待結果 |
| --- | --- | --- |
| 6 | `missing_run` | runがなければ`undetermined`で`KeyError`にならない。Qは未定義 |
| 6 | `partial_epochs` | 途中までのrunは未完了で、0埋めしない |
| 6 | `missing_fixed_epoch` | 固定epochの指標欠測で`undetermined` |
| 6 | `missing_geometry` | 幾何記録の欠測で`undetermined` |
| 6 | `geometry_input_failure` | 幾何の入力失敗で`undetermined`（理由を保持） |
| 6 | `geometry_suspended` | 表の停止で`undetermined` |
| 6 | `no_final_winner` | 1runでも欠ければ、残りが良くても`final`は確定せず、順位は`provisional_descriptive`で`rank`がnull |
| 7 | `three_consecutive` | 過去最高より0.005以上低い状態が2 epochでは未観測、3 epochで観測。途中で戻ると数え直す |
| 7 | `onset_first` | 開始は3 epochの最初 |
| 7 | `both_observed_3_earlier` | 候補が3 epoch早ければ保留、2 epoch早ければ保留しない |
| 7 | `candidate_only_observed` | 保留 |
| 7 | `c0_only_observed` | 保留しない |
| 7 | `neither_observed` | 保留しない |
| 7 | `final_pending_with_formal_ranking` | 全run完備で保留があると、順位は`formal`のまま`final`は`pending`（Policy §6.6、§39.3） |
| 8 | `q_nine_points` | Qは9点の平均で、全20epochの値を使わない |
| 8 | `same_level_not_chained` | Q 0.0050、0.0030、0.0010で、0.0010は同程度に入らない（連鎖しない） |
| 8 | `fewest_parameters` | 同程度の中で最少parameterを選ぶ。Qが最高でなくてもよい |
| 8 | `condition_number` | parameterが同数なら条件番号が小さい方 |
| 9 | `c2_extra_effect` | 4条件すべて満たしてC2を選ぶ。**両代表が同位置なら位置の違いは偽（C-5）** |
| 9 | `c2_not_satisfied_prefers_c1` | ΔQ、epoch数、seed数、C1に対する非悪化のそれぞれが欠けるとC1を選ぶ。**両代表が異位置なら真で、方式だけの優劣と読めない説明が出力される（C-5）** |
| 9 | `c2_undetermined_vs_c1` | 数値条件は満たすがC1に対する非悪化が未定義なら`undetermined`（§37.1-R3）。**あるepochが失敗、別のepochが未定義でも`undetermined`で、失敗は保持する。数値条件が不成立なら`not_satisfied`のまま（J-3）** |
| 9 | `no_adoptable_c1` | 採用可能なC1がなければ追加効果を要求せずC2を選ぶ。**位置の違いはnull（適用外）で、falseではない（C-5）** |
| 10 | `held_blocks_final` | 保留があれば、他に採用候補があっても確定しない |
| 10 | `none_keeps_c0` | 全候補が不採用（判定不能なし）でC0を保持する。判定不能とは区別する |
| 11 | `aux_best_max` | 全20epochの最大AP |
| 11 | `aux_best_earliest_tie` | 同値は最も早いepoch |
| 11 | `aux_best_no_fallback` | epochの欠け、None、NaNで`undetermined`。他のepochに替えない |

### A-CMP-12：入力来歴（実ファイル）

| case | 入力と期待結果 |
| --- | --- |
| `identity_mismatch` | `run.json`のpreset、seed、split hashの不一致で停止。**未知名のrunディレクトリで停止する（C-4）。`load_run`の差替えでなく、実際の合成ディレクトリ一覧に対して確認する。** 期待する名前の欠落は停止せず未完了**同seedの学習契約、同presetの構造の不一致で停止し、欠けたrunは差異としない。コードの違いは止めず、`code_consistency`に件数を出す（J-4）。dirtyは全attemptの明示的な`dirty=True`を数え、不明は`attempts_with_unknown_dirty`に分けてcleanと読ませない（V0-R2）。別名runの拒否の確認は維持する（V0-R1）。** |
| `checkpoint_hash_binding` | 幾何記録を改変するとcoverageのhash照合でCLIが停止する。coverageも整合させた場合（合成fixtureの操作として記録する。実データの来歴不一致を補正して通す手順にはしない）、checkpoint hash・label・生成元が異なれば、そのrunは未完了となり候補は`undetermined`。manifestのhash改変は`verify_run`で停止 |
| `run_complete_boundary` | `run_complete`があり`attempt_end`がないrunは完了。`technical_failure`があっても`run_complete`があれば完了。`run_complete`がなければ未完了（§35.2-1） |
| `shared_has_no_private` | 共有JSONに`private`、動画別の行、identity、pathがない。`geo.write_shared_json`の検査を通る |
| `seed_stats_and_distributions` | 平均、標本SD、範囲、分布要約、件数が手計算の値と一致し、共有JSONにある（§37.1-R4） |
| `ranking_status_fields` | `q_computable`、`all_runs_complete`、`all_required_values_established`、`formal_comparison_complete`が分かれる（§39.3） |

**A-CMP-12の組み方（K3）：** 1個のC0 runを合成CLIで20 epoch作り、固定3 epochの幾何記録を`diagnose-s519`で実際に生成して、`load_run`を実ファイルで通す。残りの26 runは無いものとして欠測経路を確認する。全27条件の集約は、`load_run`だけをfixtureの結果に置き換えて`run_comparison`を通す。**どの経路で何を差し替えたかを各caseの`values`に記録する。**

**確認できない範囲：** 実学習の指標、実データでの幾何、27本の実ディレクトリの同時読取りは、合成の検証では確認できない。fixture経路で全体の選択が正しくても、実ファイル27runの読取りを確認済みとはしない。実データへの適用は全27run完了後である。

## 6. 結果の記録

V1と同じ結果管理を使う（`vc.make_record`、`stage="ACMP"`、`vc.summarize`）。

| 項目 | 内容 |
| --- | --- |
| 出力 | `.tmp/s5_19_verify/acmp_runs/<UTC>/`：`selftest.jsonl`、`results.jsonl`、`invocations.jsonl`、`summary.json` |
| 判定 | `collection_complete`と`all_required_pass`を分ける。終了codeは0、4、2 |
| source | V1と同じ範囲（`stage5/s519/*.py`、比較CLI、幾何CLI）＋A-CMPのharness＋`check_dummy_s5_19_v1.py`、`check_dummy_geometry_cli_guard.py`。依存の一覧はV1の`CODE_FILES`を継承する（§174 ACMP-R2、§181 V0-2） |
| 値 | 合成の値だけなので既存の`values`を使う。動画は合成番号で、実identityを含まない |
| 前提 | V1と同じ比較器の自己検査が失敗すれば、全caseを`not_run`にする |

## 7. V1・回帰との関係（K2：§170で採用）

| 事項 | 内容 |
| --- | --- |
| sourceの依存 | `comparison.py`と比較CLIは既にV1・V2のsourceに含まれる［コード`check_dummy_s5_19_v1.py`］。**C-1〜C-5の修正でV1・V2のsourceは変わる**が、現行runは4e-4の変更で既に再実行が決まっているので、新たな負担はない |
| A-CMPのharness | V1・V2のsourceに入れない。harnessの修正で前段を無効にしない |
| 実行順（S19-6） | **selftest → A-CMP → 4e-4自己検査 → V1 → 回帰**（§181 V0-3）。A-CMPは短時間で、ここで`comparison.py`を直す場合に、V1より先に分かる |
| 開発時の実行 | 4e-5の実装確認として1回実行する（4e-4と同じ扱い）。S19-6の正式な判定は、最終sourceで改めて行う |
| 回帰 | `check_dummy_s5_19_regression.sh`のlistは変えない。`check_dummy_shell_syntax`が新しい`.sh`も検査する |
| gate | V2・V3のgateにA-CMPを追加しない。Policy §7.5.1は「正式初期9epochの開始条件」としているので、**S19-6の監査とS19-9の開始承認で、最終sourceとの一致、12 ID・67 caseの収集完了と全必須pass、自己検査の成立を確認する。run IDが存在するだけでは承認しない。** 共通sourceが変わったときは、影響する検証を再確認する |

全体の順序は変えない：4e-4の残作業・4e-5の実装 → V0 → V1・A-CMP・回帰 → V2 → `input_check`・V3（K1の順序、§157）。

## 8. 実行の順序

| 順 | 内容 | 実行者 | 承認 |
| --- | --- | --- | --- |
| 1 | 本計画の監査、K1〜K4の回答（§170で回答済み）、版2の再確認 | 管理チャット | — |
| 2 | §3の実装、`py_compile`、静的確認 | 実装チャット | 本計画の承認 |
| 3 | コード監査 | 管理チャット | — |
| 4 | A-CMPの開発時実行（CPU、合成のみ） | ユーザー | §176で承認済み |
| 5 | S19-5（V0）以降 | — | 別途 |

失敗したときは閾値も期待値も結果に合わせない。fixtureの不備なのか比較関数の不備なのかを分類して報告する。

**J-3、J-4（ユーザー採用、§184で適用、§185で方針を受入。動作は未実行）：** J-3でC2対C1の判定は、数値条件の不成立 → `not_satisfied`、次に必須の未定義 → `undetermined`、次に非悪化の失敗 → `not_satisfied`の順になる。§37・§38の回答のうち、数値条件が成立し失敗と未定義が別のepochに共存する場合の優先順を§185.3で改定した。**閾値は変えないが判定の挙動は変わる。** J-4の不一致の判定はfixtureの値でだけ確認し、27 runの実測の一致は確認済みとしない。case数は変わらない。

## 9. 管理判断の結果（§170）

| ID | 事項 | 判断 | 反映先 |
| --- | --- | --- | --- |
| **K1** | Frame存在P/Rの片側未定義 | **限定して採用。** 定義喪失の分類だけを固定する。判定順序は緩めない | §2.1、§5、Policy §6.4 |
| **K2** | 実行順とgate | **採用。** selftest→A-CMP→V1→回帰。gateに追加せず、S19-6の監査とS19-9の承認で確認する | §7 |
| **K3** | A-CMP-12の組み方とC-2〜C-5 | **採用。** §170.4の補足条件つき | §2、§5 |
| **K4** | window不一致の表示 | **比較CLIへの追加は延期。必須報告事項であり省略ではない** | §2、管理書「S19-11の必須報告」 |
| ACMP-P1 | `same_seed_mean`の期待値 | 差ベクトル、正差の数、標本SDで照合する | §5 |
| ACMP-P2 | K1の適用範囲と説明 | 効果の説明を修正し、両方の結果を既存case内で確認する | §0、§2.1、§5 |

本計画は4e-5の実装、A-CMPの実行、実データの読取り、GPU実行、正式学習を承認するものではない。閾値、12 ID・67 case、固定epoch・seed、遠隔FPの定義を変更しない。4e-3の受入、最終sourceでの再検証、H4の原因未確定の留保、internal_testの封印を維持する。
