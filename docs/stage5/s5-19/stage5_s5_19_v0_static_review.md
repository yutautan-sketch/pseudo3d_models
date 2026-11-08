# S5-19 V0残範囲の静的照合（残事項(5)）

| 項目 | 内容 |
| --- | --- |
| 作成日 | 2026-11-08 JST |
| 版 | 6（§210：R5-6の解消と(5)の完了。§211） |
| 担当 | S5-19実装チャット |
| 根拠 | 残事項計画§5、報告書§195.3・§198.4（着手承認）、並行作業報告§1.3（未読範囲） |
| 状態 | **(5)は§210で完了。** 一覧（§8）は§207で受入、R5-1は§205、R5-6は§210で解消。R5-2〜5は記録のみ（§202.4）。区分B・Cの確認は§8の期限で行う。§1〜§6は版1時点の記録で、現行の整理は§8にある。差異がないことの証明ではない |

**方法：** リポジトリのファイルを読んで、Policy（`stage5_s5_19_policy.md`）・検証仕様（`stage5_s5_19_0_s6_4_verification_matrix.md`版9）と照合した。補助として、stdlibだけの短い走査（error codeの定義と使用、catalogと検証仕様のIDと段階の対応）をscratchpadで実行した。コードは実行していない。実データ、checkpoint、private領域は読んでいない。

## 1. 対象と結果の要約（版1時点の記録。現行は§8）

| 対象 | 照合した先 | 結果 | 本書の節 |
| --- | --- | --- | --- |
| `stage5/s519/errors.py`（全体） | V-STOP-1、各raise | 未定義codeのraiseはない。定義だけで未使用のcodeが1件（R5-3） | §2 |
| `stage5/s519/evaluation_records.py`（全体） | 報告書§11.1・§30.3のlabel規則、Q1 | 差異なし。件数の照合は消費側（diagnose-s519）にある（R5-4） | §2 |
| `infer_stage5_s5_19.py`（全体） | Q1、Policy §7.2.5、V-INF-3 | labelとrunの対応を書込み時に確かめない（R5-2） | §2 |
| `train_stage5_s5_19.sh`（全体） | Policy §7.5、他のGPU launcher | 版1時点で、子の環境に`LD_LIBRARY_PATH`（torchのlib）等を渡さなかった（R5-1、§203で修正、§205で解消） | §2 |
| `evaluate_stage5_geometry.py`の`diagnose-s519` | 報告書§9.2・§11.1・§30.3・§37.1、Policy §6.2 | 差異なし。`training_retained`だけを受ける（R5-5） | §2 |
| `stage5/geometry/*` | — | S5-19の基準commitより前の`9902b3d`のままで、基準以降の変更なし。S5-19からはdiagnose-s519の呼出しだけで使う | §3 |
| V1・V2のcase | 検証仕様§3（43 ID）、Policy §7.3 | IDと段階は43件すべて一致。V1の一部の本体を読み、差異なし | §4 |
| Policy §1〜2、§7.3 | コード | 主要な継承条件の固定値と、§7.3の結果管理の区別を確認。差異なし | §5 |

## 2. 差異と判断事項

| ID | 重さ | 箇所 | 内容 | 影響 | 案 |
| --- | --- | --- | --- | --- | --- |
| **R5-1** | 中（§202で案1を採用、§203で修正、§205で解消） | `train_stage5_s5_19.sh`の最後（`env -i`） | **以下は修正前（§201時点）の所見。** 子に渡す変数は`PATH HOME USER LOGNAME LANG LC_ALL LC_CTYPE TERM CUDA_VISIBLE_DEVICES`だけで、`LD_LIBRARY_PATH`、`CONDA_PREFIX`、`CUDA_HOME`、`TORCH_CUDA_ARCH_LIST`を渡さない。PointNeXtをGPUで動かした既存のlauncher（`train_stage5.sh`、`check_dummy_s5_19_v2.sh`、`check_dummy_s5_19_r3_video_memory.sh`）は、どれもtorchの`lib`を`LD_LIBRARY_PATH`の先頭に置く。V3のlauncherも`env -i`の下で明示的に渡し、4e-4の確認はそれを検査する（`v3_sh:environment`）。学習launcherの確認は、引数と変数の非伝達だけを見る（`train_sh:*`） | 正式runの子でPointNeXtのCUDA拡張の読込みに失敗する可能性がある。**実機で確かめていない。** 失敗なら起動時に止まり、記録を壊す種類ではない | 案1：V3のlauncherと同じく、torchの`lib`と`CONDA_PREFIX`を求めて`env -i`の子に渡し、4e-4の`train_sh`の確認に`LD_LIBRARY_PATH`の項目を加える（学習launcherと4e-4の確認の2ファイルを変える。学習launcherは98ファイルの集合に入る）。案2：変えずに、S19-9の前の起動確認で実機の挙動を見る。**案1を推奨する** |
| R5-2 | 低 | `infer_stage5_s5_19.py`の`main` | `--label`が、runのpreset・seed、`--epoch`、`--with_sanity`（collection）と合うかを書込み時に確かめない。runの同一性は対象epochのmanifestから取り、`run.json`とは比べない（`verify_run`がmanifestの鎖とその同一性の一致を確かめる） | 誤ったlabelの評価directoryが書かれうる。読む側の`verify_evaluation_directory`がlabel・preset・seed・epoch・collectionを照合して拒否するので、比較やdiagnosisに入ることはない。再推論は別の承認が要る経路である（Q1） | 再推論の承認の時に、`parse_label`によるlabelとrunの照合、`run.json`との同一性の照合を推論CLIの先頭へ加える。今回は変えない |
| R5-3 | 情報 | `errors.py` | `preset_not_implemented`は定義されているが、どこからもraiseされず、検査も参照しない | なし | 定義を残す（削除はすべての記録の集合のsourceを変える）。V-STOP-1の対象でないことを記録する |
| R5-4 | 情報 | `evaluation_records.verify_evaluation_directory` | 記録の`videos`はkeyの集合だけを照合し、件数は見ない | diagnose-s519が、空の動画の数を記録と照合し、`h5_metrics.csv`の行と期待する動画集合の完全一致を確かめる。比較CLIはdiagnosisのinventoryを照合する。消費側で閉じている | 変更しない |
| R5-5 | 情報 | `cmd_diagnose_s519` | `verify_evaluation_directory`を既定の`allowed_generations=("training_retained",)`で呼ぶので、承認された再推論（`approved_reinference`）の評価はdiagnosisできない | 通常の経路は学習時の予測だけを使う（Q1）ので、現在の手順と合う | 再推論を承認する時に、diagnosisの受け入れ方を別に決める |

### 2.1 §202の回答と対応

| ID | 回答（§202） | 対応 |
| --- | --- | --- |
| R5-1 | 案1。V3と同じ環境契約で必要な変数を明示的に渡す。親の環境を無制限に継承しない。合成確認は環境の組立てと伝達までで、実機GPUでの拡張の読込みの成立は後続の承認済み検証で確かめる | §203で修正。学習launcherは`env -i`のまま、torchのlibを使用中のPythonから求め、`CONDA_PREFIX`、`CUDA_HOME`、`TORCH_CUDA_ARCH_LIST=12.0`、`LD_LIBRARY_PATH`（torchのlibを先頭）を加えた。求められなければ`torch_unavailable`で止まり、子を起動しない。4e-4の`train_sh`に2項目（`library_environment`、`no_torch_library_starts_nothing`）を加え、非伝達の確認に`PYTHONPATH`と`TEACHER_EXPECTED_JSON`を加えた |
| R5-2 | 今回は変えない。再推論の承認の前に、labelとpreset・seed・epoch・collectionの対応、`run.json`とmanifestの同一性の照合を必須の確認事項とする。消費側の拒否は誤った評価directoryを作ってよい理由にならない | 記録のみ |
| R5-3 | 残してよい。検査済み経路とは数えない | 記録のみ |
| R5-4 | 消費側の照合の分担を維持。消費側を経由しない利用を加えるなら確認の責任を別に決める | 記録のみ |
| R5-5 | `training_retained`に限る仕様を維持。再推論の承認時に、diagnosis側の受入条件と検証も合わせて決める | 記録のみ |

## 3. `stage5/geometry/*`

`git log`で、`stage5/geometry/`の最後の変更は`9902b3d`（S5-17の幾何診断の追加）であり、S5-19の基準`69a23192`の祖先である。基準からの差分も、未コミットの変更もない。S5-19はこれらを`diagnose-s519`から既存の関数（`analyze_prediction_video`、`aggregate_predictions`、`pp.POSTPROCESSES`、`fl.REP_AXIS`）として呼ぶだけである。モジュールの中身（約2,500行）はS5-17・S5-18の既存回帰（`check_dummy_geometry_core`、`..._supplement`など10件）の対象で、本照合ではS5-19のPolicyとの照合として中身を読み直していない（§6）。

## 4. V1・V2のcase（版1時点の記録。現行は§8.1）

**IDと段階：** 検証仕様§3の43 IDと、`s5_19_verify_common.py`のcatalog（V1 30 ID、V2 19 ID、V3 2 ID）を機械的に突き合わせた。各IDの段階はすべて一致した（V-CAP-2は検証仕様で「V2（V3は任意）」、catalogはV2）。catalogにだけあるIDはない。V-INF-3はV1とV2の両方にある（Policy §7.3.1）。

**本体（V1、読んだ部分）：**

| ID | 確認したこと | 結果 |
| --- | --- | --- |
| V-KEY-1 | `pointnext.*`のkey・shape・dtypeをS5-18の参照と順序まで比べる。新規keyは`s519_context.*`だけ、C0は新規keyなし、bufferなし。parameter数は`policy_parameter_count`（Policy §5.5の式を独立に書いたもの） | 式はPolicy §5.5と一致（C1の位置1で5,280、C2 blockで12,704になる）。差異なし |
| V-INIT-1b／1c | 固定部分（fusion `conv2`、MHAのprojection bias、tokenizer LNと追加LN 2個のγ・β）を3 seedで値まで比べる。乱数部分（tokenizer proj、fusion `conv1`、packed QKV、O、FFN）の集合のhashが3 seedで異なる | Policy §3.6・§5.4・§7.2.3の固定値と乱数の区分に一致 |
| V-VID-1 | Aを固定し、Bのwindow数と特徴を変えて、AのlogitsとS_Aの勾配を比べる。L-1の雑音は同じ状態のcheckpointなし3回。Aを変えた感度確認、group分母の違いの記録 | 検証仕様§3.4とPolicy §7.3.1（入れ替えだけでは合格としない）に一致 |
| V-SR-1・V-SR-3 | 本チャットが§186〜§196で変更・確認したcase | 既存の受入どおり |

V2のcase本体（`s5_19_v2_cases_model.py`、`..._run.py`）は、版1では読んでいなかった（版3の§8.1で照合済み）。V2の結果は§155のH4の留保を含めて既存の受入のとおりである。

## 5. Policy §1〜2・§7.3とコード

| Policyの条件 | コード | 結果 |
| --- | --- | --- |
| §2.1 radius 0.1／nsample 32（wrapperの既定16を使わない）、dropout 0 | `stage5/s519/model.py`に明記。構造は解決したmoduleから記録し、radius・nsampleの違いはhashを変える（V-CFG-2の`backbone_*_same_shape`、V-SR-3の`radius_nsample_same_shape`） | 一致 |
| §2.1 float32、AMPなし | `config.py`の`precision`が`{"dtype": "float32", "amp": False}`。`stage5/s519/`、学習CLI、推論CLIに`autocast`、`GradScaler`、半精度への変換はない | 一致 |
| §2 Full-gradient、stop-gradientの2-pass・cacheへ自動で切り替えない | `model.py`、`adapter.py`に`detach`、`no_grad`による切替えはない | 一致 |
| §2 空windowは処理しない、M=0の動画も訪問 | V-VID-2、V-VID-5 | 一致 |
| §2 tokenの点の存在判定にGT・`valid_mask`を使わない | V-VID-4 | 一致 |
| §7.3.1 V3の前にV1・V2の必須検証が合格 | V3の実行scriptのgate（4e-4計画） | 既存の受入どおり |
| §7.3.3 記録収集の完了と全必須検証の合格を別に表示し、fail等をpassにまとめない | `vc.summarize`の`collection_complete`と`all_required_pass`、`status_counts` | 一致（§197のsummaryで確認） |

## 6. 未確認の範囲（版1時点の記録。現行の整理は§8）

次は版1の時点で読んでいなかった、または一部だけ読んだ範囲である。版3で§8の区分A・B・Cに整理した。

- V2のcase本体（約650行）。V1のcase本体のうち§4の表にないもの。
- `stage5/geometry/*`の中身（S5-19のPolicyとの照合として）。
- 検証仕様の§4〜§8（段階と進め方、B1〜B4との対応、補正、採用判断、7.1a以外の比較契約の細部）。§3と§7.1aは読んだ。
- Policy §2のうち、Pseudo-3DやOverlapの解釈の注意（記述上の注意で、コードの対応がないもの）。
- 並行作業報告§1.3の「一部のみ」の範囲（`input_check.py`の後半、`check_stage5_s5_19_v3.py`のgate以外、`check_stage5_s5_19_inputs.py`の300〜395行、A-CMP caseのC2以外）。これらは4e-4・A-CMPの確認と監査の対象として既に受け入れられているが、本照合では読み直していない。

### 6.1 区切りの条件（§202.3）

各対象を「今回照合済み」「既存の証拠に依拠し、接続・差分を確認済み」「後続の工程で確認する（理由と期限を明示）」のいずれかに整理する。根拠のない未確認の項目を残したまま(5)を完了とはしない。

| 対象 | 確認の重点（§202.3） | 状態 |
| --- | --- | --- |
| V1・V2の未読のcase本体 | 検証仕様との対応、fixture・実経路・置換箇所、期待値、失敗と未定義の扱い。IDと段階の一致で本体の確認に代えない | **§8.1**（照合済みと、既存の証拠に依拠するものに分けた） |
| 検証仕様§4〜§8 | 現行の段階・実行条件・比較契約・採否・記録の扱い。管理回答による改定は現行の判断と根拠を示す | **§8.2**（照合済み。R5-6） |
| 既存のgeometry、受入済みのinput_check・V3・A-CMPなど | 過去の監査・回帰の証拠と現行sourceの対応、S5-19との接続、以後の変更、既存の証拠で覆えない箇所。変更がないことだけを仕様適合の証明にしない | **§8.3**（既存の証拠に依拠し、接続・差分を確認済み） |
| Policyの解釈上の注意 | コードを無理に作らず、実験・報告・判断のどこに反映されるかを記す | **§8.4**（後続の工程で確認。期限はS19-11） |

## 7. 次の工程

1. R5-1の開発時の確認（報告書§203のコマンド）。**済（§204：A-CMP 67、4e-4 388、V1 229がすべてpass。§205で受入）。**
2. §6.1の区分で照合を続け、版3で一覧を更新する。**済（§8、報告書§206）。**
3. R5-6の判断を受ける。**済（§207：案1）。§208でV1の検査を追加。**
4. R5-6のV1の開発時の結果の確認を受けた後、(5)の完了とV0の完了・最終固定の判断を受ける。**済（§210：R5-6の解消、(5)の完了、V0静的監査通過／最終固定作業待ち）。**

V0完了、最終source固定、正式S19-6は保留のままである。

## 8. 版3の照合（§202.3の区分）

区分：**A**＝今回照合済み、**B**＝既存の証拠に依拠し、接続・差分を確認済み、**C**＝後続の工程で確認する（理由と期限を明示）。

### 8.1 V1・V2のcase本体

| 範囲 | 区分 | 確認したこと | 結果 |
| --- | --- | --- | --- |
| V2 `s5_19_v2_cases_model.py`（V-INIT-4、V-ADP-1・2・4・5、V-GRAD-1・5、V-VID-3・4） | A | 実PointNeXt-S（GPU）と合成点群。V-INIT-4はconv2が0であることを先に確かめ（そうでなければerror）、C0とのlogitsをF。V-ADP-1は既存`segmentor.forward`・wrapperと一致し、C0が段階adapterを呼ばないことを数える。V-ADP-2は4位置のshape、位置4でsourceが`f[SA3]`そのもの・targetが別tensor、再開が既存forwardとF。V-ADP-5は正常対照の一致→sourceの直接照合→誤source（FP1）の差>1e-5の順で、正常対照不一致はinconclusive、非有限・形の崩れはerror。V-GRAD-1は`conv2`を除くcontext経路のZと、教師ありのbackbone norm>0。V-VID-3はM=1でmixとfusionが1回ずつ呼ばれ、手計算の経路とF、バイパスと異なる。V-VID-4はlabels・valid_maskだけを変えたforwardをF | 検証仕様§3.1〜3.4、§7.2と一致 |
| V2 `s5_19_v2_cases_run.py`（V-INF-1・3、V-CAP-1・2） | A | V-INF-1は独立に書いた窓の点index（24 frame、16/8/tail）と、S5-19の入力・集約・既存2経路の実際のindexをE、票数をE、確率とlabelをL。V-INF-3はC1・C2のcheckpointを保存・読込みして保存presetで再構築、直接推論と票数E・L。V-CAP-1は予備1＋計測3のK=2 groupで、updateが成立したgroupだけを計測とし、OOMはfail、`margin_effective`で判定。V-CAP-2は記録のみ | 一致 |
| V2のG比較（V-ADP-3、V-GRAD-2〜4、V-VID-1、V-SR-2。`s5_19_v2_g_path`の`finalize_case`） | B | 本版では読み直していない。§146〜§155でG-R・G-Pの実装、記録、122件の結果（H4の54行の留保を含む）を監査・受入済み。現行sourceとの対応は、V2の記録の集合（82ファイル）に§196・§203の変更（学習CLI、`runtime.py`、比較CLI、学習launcherなど）が入るので、**§153・§155のrunは現行sourceと一致しない**。V2の再実行はGPUで未承認 | 既存の受入どおり。S19-7（V2）で現行sourceに対して再実行して確かめる（区分C：期限はS19-7） |
| V1 `s5_19_v1_cases_train.py`（V-LOSS-1〜4、V-SMP-1・2） | A | V-LOSS-1は実`train_epoch`の捕捉したstep勾配と、float64のΣS/ΣZにclip係数を掛けた参照を比較（1 groupでなければerror）。V-LOSS-2はPolicy §3.4の10項目を、事象の順序（visit、forward、clip、step）と記録で確かめる。項目9は教師なし動画の非有限入力が`non_finite_input`で止まる（skipしない）、項目10は`epoch_zero_supervision`。V-LOSS-4はgroup内でstepしないこと、clipが除算の後に1回。V-SMP-1は全presetで同じ順序と更新group、seed間で異なる、module構築の乱数と独立。V-SMP-2は20 epochの順列と1回ずつの訪問、windowの間引きなし | 一致 |
| V1 `s5_19_v1_cases_model.py`（V-KEY-1、V-INIT-1a〜3、V-VID-1・2・5） | A | V-INIT-3はtokenizer（fan_in 2Ds）、fusion `conv1`（fan_in Dt+32）、packed QKVのXavier（bound √(6/(D+3D))）、O、FFNを規範の生成器（同じderive・順序）とtensorで完全一致、Conv1dは`[out,in]`のview。V-VID-2はM=0の動画が空のwindow listで訪問され、softmaxなし・寄与0、全動画が空なら`video_all_empty`。V-VID-5は既存Datasetの展開とwindow id、sample、ordinal、点indexを照合。その他は版1の§4 | Policy §3.6・§7.2.3、検証仕様§3と一致 |
| V1 `s5_19_v1_cases_eval.py`（V-INF-4・5、V-STOP-1） | A | V-INF-4は同点scoreのAP 7/12、FPR動作点の全負例、Dice等の未定義、pooledとmacro、窓の不一致の手計算、領域診断の分類。V-INF-5は[0.5,0.5]→background、`nextafter(0.5,0)`との組をfemur／backgroundで確かめ、単列p>0.5の規則と異なることを示す。V-STOP-1は構成、小window、位置、region state、Config、初期artifact、resume、記録、資源の各codeを固定codeで照合 | 一致 |
| V1のうち上記以外の本体（V-CFG-1・2、V-KEY-2、V-INIT-2、V-ADP-2・4、V-GRAD-5、V-VID-3・4、V-LOSS-3、V-SR-1・3、V-INF-3、V-PROV-1） | B | 一部は§186〜§204で本チャットが変更・確認した（V-SR-1・3、V-PROV-1の関係する条件）。それ以外はS19-4の受入（§153、§179、§188など）とV1の現行source（`20261108T114818Z`、74ファイル一致、229 pass）による。本版では本体を全行は読み直していない | 既存の受入と現行の合格に依拠 |

V2のcase本体についての情報（変更は提案しない）：V-GRAD-5のV2側は非有限の入力・logitsと比較器の停止を確かめ、非有限のlossと勾配はV1側で確かめる。V-INF-3の「windowの設定の不一致で停止」はV1側（`saved_window_mismatch`）で確かめ、V2側は保存presetでの再構築と推論の一致を確かめる。検証仕様の「V1・V2」は、両段階で条件を分担する形で満たされている。

### 8.2 検証仕様§4〜§8

| 節 | 区分 | 照合 | 結果 |
| --- | --- | --- | --- |
| §4 段階と進め方 | A | 段階別のID数（V1 30、V2 19、V3 2）、V1・V2共通7件、V1・V3共通1件、ユニーク43はcatalogと一致（版1 §4）。前段の不合格・判定不能で次へ進まないこと、R-3と同じ結果管理（invocation、schema、summary、not_run、比較器の自己検査）は`vc.summarize`と各runのsummaryで確認。比較・採否ロジックを43 IDと別の追加検証（A-CMP、12 ID・67件）にしていることも一致 | 一致 |
| §5 B1〜B4・R-4・I-7との対応 | A | V-VID-2、V-ADP-4、V-GRAD-1〜3、V-VID-1・V-LOSS-1〜4、V-INF-2、V-GRAD-4・V-CAP-1・V-ADP-3がcatalogにある | 一致 |
| §6 監査上の補正K1〜K6 | A | K1（V-SR-3の契約の各条件、V-PROV-1）、K2（`not_epoch_boundary`）、K3（V-SR-1はCPU stubの継続の完全一致、V-SR-2は復元直後に限る）、K4（V-INIT-1a〜1c）、K5（V-INF-5、L-a〜L-c）、K6（V-ADP-3・5の正常対照と負例）がcaseにある | 一致 |
| §7 S4-1〜S4-7、§7.1、§7.1a | A／B | 閾値は`vc`の定数と比較器で、S4-1〜S4-3と一致（版1までに確認、`vc`は§140〜§155で監査済み）。§7.1aのG-R・G-P・H1・W2・H4・B_TOL・必須負例410件・最終状態の順は、§146の改訂と§155の受入のとおり（区分B） | 一致 |
| §7.2 検証の範囲・適用条件 | A | V-ADP-1のC0が既存forward、V-VID-1のS_A、V-VID-4、num_workersの拒否と出力先・表示の許可（V-SR-3）、b_w=1・point paddingなし、V-INF-4の手計算例、V-ADP-3・5の正常対照、全9条件の小規模勾配と最大規模の容量、gateの順、容量基準。**将来用Configのr/n/f切替を独立した合成fixtureで照合する項目が見つからない（R5-6）** | R5-6のほかは一致 |
| §7.3 結果管理とR-3の実例 | B | 結果管理の方式はR-3と同じ作りで、§140台の監査で受入済み。R-3の結果は上書きしていない | 既存の受入どおり |
| §8 変更履歴 | A | 現行は版9（§146）。V1はL-1、V2はG-R・G-Pで、本照合で読んだcaseはこの区分に従う | 一致 |

### 8.3 既存の証拠に依拠する範囲（接続と差分）

| 対象 | 既存の証拠 | 現行sourceとの対応 | S5-19との接続 | 既存の証拠で覆えない点 |
| --- | --- | --- | --- | --- |
| `stage5/geometry/*` | S5-17・S5-18の回帰10件（`check_dummy_geometry_core`、`..._supplement`、`..._cli_guard`など） | 基準`69a23192`以降の変更なし（`9902b3d`のまま）。回帰は§197で10件exit 0、直前の照合で98件一致 | diagnose-s519は既存の`analyze_prediction_video`、`aggregate_predictions`、`pp.POSTPROCESSES`、`fl.REP_AXIS`を呼ぶだけ。A-CMP-12は実diagnose-s519で記録を作って読む（§204でpass）。V-INF-4の`diagnose_s519_*`の3条件 | 幾何の指標そのものの妥当性（S5-17の仕様）。S5-19の採否には§6.4の非悪化の値として入る。Policyの「2D断面の診断でFLの精度ではない」の注記は比較CLIの`limits`にある |
| `input_check.py`の後半、`check_stage5_s5_19_inputs.py`の300〜395行 | 4e-4の受入（§168、§179）、自己検査input_check 261件 | §204の4e-4 run（93ファイル一致、388件pass） | 学習CLIが`verify_entry`・`verify_history`を呼ぶ（Datasetの前、check A・B） | 実データでの照合（E4は未実行） |
| `check_stage5_s5_19_v3.py`のgate以外 | 4e-4の受入、v3_selftest 127件 | 同上 | V3はV1・V2のsummaryを入力にとる | V3の実行（S19-8、未承認） |
| A-CMPのC2以外のcase | A-CMPの受入（§179、§189、§192、§198）、67件 | §204のA-CMP run（75ファイル一致、67件pass） | 比較CLIと`stage5.s519.comparison` | 27 runの実結果（S19-11） |

### 8.4 Policyの解釈上の注意（コードの対応がないもの）

| Policyの注意 | 反映する工程・場所 | 区分 |
| --- | --- | --- |
| §1 誤予測の一貫化を改善とみなさない、性能改善から共有の因果効果を断定しない | window不一致の集計の`meaning`（「小さい不一致は改善ではない」）。S19-11の総括で解釈として書く | C（期限：S19-11） |
| §1 汎化悪化・過学習・video-level shortcutも検証対象 | train_sanityの表をvalidationと分けて出す（比較、window集計）。解釈はS19-11 | C（期限：S19-11） |
| §2 Overlap：全window平均を全ユニーク点の平均と同一視しない | 推論の集約はpoint index単位の平均（V-INF-1、V-VID-5）、lossはwindowごとの出現（V-LOSS-3）。window不一致は2票以上の点を分母にする | A（コードで反映済み） |
| §2 Pseudo-3D：sweep方向を物理的な運動方向・骨長軸と同一視しない | 報告の表現で守る。幾何の比較CLIの`limits`に「2D断面の診断」とある | C（期限：S19-11） |
| §2 S5-18の結果をcontext改善の証拠とせず、epoch・閾値を無断転用しない | 採否の閾値はPolicy §6.4〜6.6の値（`stage5.s519.comparison`、A-CMPで照合）。S5-18はV3のparity（R-4）にだけ使う | A（コード）／C（報告の表現、S19-11） |

### 8.5 新たな差異

| ID | 重さ | 内容 | 案 |
| --- | --- | --- | --- |
| **R5-6** | 低〜中（§207で案1を採用、§208で検査を追加、§210で解消） | Policy §7.3.1と検証仕様§7.2は、将来用Configのr/n/f切替（residual、layer_norm、ffn）を「独立した合成fixtureで、Policy §5.6の論理とmodule不在・保存key・有効parameterを照合する」としている。V1のcaseには、`experimental_spec`で`residual`・`layer_norm`・`ffn`のいずれかを`False`にしたmodelを作り、作られないmodule、保存key、parameter数を照合する確認が見つからない（`experimental_spec`は整除違反の停止（V-CFG-2）、resumeでの拒否（V-SR-3）、hashの違いでだけ使われる）。初回27 runは全オンの固定presetで、切替は初回CLIから到達しないので、正式runの計算には影響しない | 案1：V1の既存の条件（例：V-CFG-2の`spec_field_type`の近く、またはV-KEY-1）に確認項目を加える。catalogの件数（229）は変えない。V1の記録の集合のsourceが変わるのでV1を再実行する。案2：初回では検証しない理由（初回CLIから到達しない）を記録し、将来の独立実験の承認時に検証する。**どちらかの判断をお願いする。** 本チャットは案1を推奨する（Policy §7.3.1がV1の範囲に挙げているため） |

### 8.6 (5)の区切り

§6.1の4区分について、各対象をA・B・Cのいずれかに整理した。区分Bは既存の受入と現行sourceでの合格に依拠し、区分Cは期限（S19-7、S19-11）を示した。根拠のない未確認の項目は残していない、と本チャットは判断する。R5-6の判断と、本一覧の確認を受けて、(5)の完了を判断していただきたい。

### 8.7 R5-6の検査の追加（§207.3、報告書§208）

`checks/dummy/s5_19_v1_cases_model.py`のV-KEY-1の条件`C2-1`に、従来の確認（`keys`）と並べて、r/n/fの8組合せの確認を組合せ別の部分結果（`r1n1f1`〜`r0n0f0`）と`controls`として加えた。1つでも部分結果が失敗すれば、この条件は失敗する（`combine`）。catalogの件数229は変えない。本番のコードは変えていない。

| 確認 | 内容 |
| --- | --- |
| 構造（各組合せ） | `experimental_spec("C2-1", ...)`で作ったmodelについて、block直下に作られたmodule、`s519_context.block.*`のstate keyとshape、有効な`named_parameters`と保存keyの一致、parameter数を、フラグから独立に書いた期待（`rnf_expected_keys`、MHA 4D²+4D、LN 2D、FFN DF+F+FD+D）と完全一致で照合。tokenizer LNとfusionが残ること。要求したr/n/fがspecと有効構造の記録で変わらないこと（f=Falseでもr・nを変えない）。記録のblock順序をPolicy §5.6から独立に書いた順序と照合。作成moduleの記録と実moduleの一致、`experimental`の印、MHA経路であること |
| 計算（各組合せ） | blockの出力を、blockのparameterを使ってPolicy §5.1・§5.6の式をfloat64で独立に書いた参照（packed QKV、4 head・幅8、softmax、O射影、exact GELU、post-norm LN eps 1e-5、rは入力加算だけ、nはLNの有無、f=0は第2サブレイヤ全体をskip）とF（既存の`compare_forward`、logits最大絶対差≤1e-5）で比較。fusionの最終logitsでは判定しない（zero-initが差を隠すため） |
| 対照 | 全オンが初回の`C2-1`のblockと出力まで完全一致（正常対照）。n・fを固定してrだけ変えると出力が変わる（4組）。全オフはtokenそのものでもtokenの平均（C1）でもない。8組合せの構造hashがすべて異なり、初回の`C2-1`とも異なる。初回の入口は切替の指定を`config_override_refused`で拒否 |

閾値は新設・緩和していない。module構造・key・parameter数は完全一致、数値は既定のF。

**結果（§209）：** V1 `20261108T121609Z`で229件全pass。`C2-1`の`keys`、8組合せ（構造11項目ずつ、参照とのlogits最大絶対差2.2e-8〜6.3e-7）、`controls`（5項目）がすべてpass。parameter数は12,704／12,576／4,288／4,224（f・nの組）で期待と一致し、rでは変わらない。
