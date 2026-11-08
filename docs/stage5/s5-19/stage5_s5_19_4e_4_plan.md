# S5-19 S19-4e-4 計画：V3と`input_check`、正式入口への接続

| 項目 | 内容 |
| --- | --- |
| 作成日 | 2026-11-06 JST |
| 最終更新日 | 2026-11-06 JST |
| 版 | 18（P1表の共有しない項目を§4.2・§7に揃えた。§190） |
| 担当 | S5-19実装チャット |
| 根拠 | 報告書§176（再監査・CPU実行承認）、§168（CPU結果の受入）、§165（CPU検査承認）、§163（再監査）、§161（コード監査）、§159（再監査）、§157（計画監査）、§155.5（計画の提出依頼）、§42.1（4e-4の範囲）、§31.3・§32.2・§33.3・§34.2（`input_check`）、Policy §7.2.4・§7.3・§7.5.5、検証仕様版9 §3・§4 |
| 状態 | **§159で受入済み。** §3の実装、§8の合成case作成、§161・§163・§165の修正、構文・静的確認まで完了（報告書§166）。**§8のCPU検査（run `20261106T061522Z`、306件全pass）は§168で受入済み。これは合成データでの実装確認であり、4e-4全体の完了、V-INF-2の実数値、V3の成立を示さない。残作業は§12の入口・launcherの限定合成確認で、§174の修正まで完了し、CPU実行（run `20261106T072533Z`、385件全pass、うち追加79件）を含めて§179で受入れた。実E1〜E4とV3の成立は未確認である。実データ実行の前に結果の監査を受ける。** 準備読取り、実artifact・checkpoint・H5の読取り、V3、正式学習はいずれも別の承認を要し、未実行 |

凡例：［コード］＝リポジトリのコードで確認、［文書］＝文書で確認、［実機未確認］＝実データを読まないと確かめられない事項。

## 0. 要約

- 4e-4で作るものは3つある。**V3の検証script**（V-KEY-2の実artifact、V-INF-2＝R-4）、**読取り専用の`input_check`**、**学習CLIの`--input_check_record`** である。
- **最大の論点は順序である。** 学習CLIとV1 fixtureはV1・V2のsource hashの対象なので、接続を実装すると受入済みのV1 run・V2 runはgateを通らなくなる（§2）。したがってV1とV2の再実行が必要になる。
- **推奨は、4e-4と4e-5の実装を固めてから、S19-5（V0）→S19-6（V1とA-CMP）→S19-7（V2）→S19-8（`input_check`とV3）と進めることである（K1）。** 管理書のステップの順序そのものであり、V2の再実行は1回の予定である（不具合やsourceの変更があれば再判断する）。
- 実データの読取りは、準備読取りP1・P2で対象を固定してから、E1〜E4の段階ごとに上限を固定し、読取り範囲の狭い順に進める（§6、§10）。
- 共有する項目は許可項目の列挙で定める。動画identity、path、QC集計、動画ごとのhashは共有しない。実データに触れる出力は領域A（`stage5_private_work`）に置く。領域Aはこの実装チャットのworkspaceの外にある（§7）。
- K1〜K7と追加3事項は§157で回答済みである（§11）。

## 1. 範囲

| 区分 | 内容 |
| --- | --- |
| 含む | §3のファイルの実装、合成データによるCPU検査（§8。実行はコード監査後）、準備読取り・V3・`input_check`の実行手順と上限の設計 |
| 含まない | 4e-5（A-CMP-1〜12）、正式学習、初期9epoch、C1・C2のcheckpoint、V-CAP-2の実データ版（検証仕様で任意、Policy S4-5で必須にしない。§181 V0-5で今回は選ばないと確定）、43 IDと閾値の変更 |
| 触らない | `train_stage5.sh`、S5-18のlauncher、期待値ファイル、split関連ファイル、internal_test |

## 2. 計画を左右する事実

| 事実 | 根拠 | 計画への影響 |
| --- | --- | --- |
| `train_stage5_s5_19.py`・`.sh`はV1の50ファイルとV2の61ファイルの両方に含まれる | ［コード］run `20261105T135745Z`・`20261105T141026Z`のsource記録 | 変更するとV1 gateの`sources_unchanged_now`が失敗する |
| CLIの引数を増やすと`SyntheticRun.argv`（`s5_19_v1_fixtures.py`）の変更が要る。V2の`GpuRun`とG経路のFIXはこれを継承する | ［コード］`s5_19_v1_fixtures.py`、`s5_19_v2_fixtures.py:222`、`s5_19_v2_g_path.py:955` | fixtureもV1・V2のsourceなので、同じくV1・V2の再確認の対象になる |
| V-SR-2とG経路のFIXは`cli.main`を実際に通る | ［コード］ | 接続の変更はV2の実行経路に入る。無関係とは言えない |
| 凍結した`check_dummy_s5_19_v2_discrimination.py`も`GpuRun`経由で`cli`を使う | ［コード］同1048行付近 | 変更しないが、接続後は挙動の再現を保証しない。再実行の予定はない（履歴として固定） |
| `V3_CASES`は既に`V-KEY-2:real_initial_artifact`と`V-INF-2:m_min・m_median・m_max`の4件を定義している | ［コード］`s5_19_verify_common.py:133` | catalogを変えずに実装できる |
| V3に必要な新規ファイルはV1・V2のsourceに含まれない | ［コード］ | V3と`input_check`のscript自体の修正はV1・V2を無効にしない |
| 既存のteacher照合は`train_stage5.sh`内のheredocで、失敗文にH5のpathを含む。QC集計は成否にかかわらず共有しない方針 | ［コード］`train_stage5.sh:402-797`（報告10.10.3） | 出力の分離が必須（§4、§7） |
| 期待値ファイルは`bound_to`を持つが、heredocはこれを読むだけで照合しない | ［コード］`train_stage5.sh:439` | 新しいQC規則には追加しない。期待値の正当性を確認済みという意味ではないので、K3の対象固定とroleの照合を別に行う。生値は領域Aだけに残す |
| 期待値ファイルのSHA-256を固定した記録は文書に見当たらない | ［文書］検索の範囲 | K3。観測したhashはS5-18当時の同一性の証明にならない（§10.1） |
| `train_stage5.sh`には`<<'PY'`が2つある（32行、401行）。teacher規則は`"${PREFLIGHT_PRIVATE_LOG}" <<'PY'`の後で、引数は20個 | ［コード］ | 抽出は開始行の一致で一意に定め、複数・欠落を拒否する（§4.1） |
| 実データの固定値をコードの定数にすると、V1・V2のsource hashが変わる | ［コード］`gate_v1`の`sources_unchanged_now` | 固定値はV1・V2のsourceに含まれない専用ファイルに置く（§3、§10.2） |
| V2の記録の照合は`recheck_summary`にあり、`vc.summarize`だけではG記録を検証しない | ［コード］`s5_19_v2_g_path.py:3325` | V2 gateに必須（§6.1） |
| `finalize_only`はepoch 20の後に`_finalize`だけを行い、H5を読まない。ただし`_inputs`はmodeの分岐より前に全経路で実行される | ［コード］`train_stage5_s5_19.py:211,174,293` | 入力の確認も同じ位置に置く（§5） |
| 初期artifactの実key集合とS5-18 checkpointのkey形式は未確認 | ［実機未確認］Policy §7.2.4 | 不一致は修正せず停止して報告する。V3で初めて分かる |

## 3. 実装するファイル

| ファイル | 区分 | 内容 |
| --- | --- | --- |
| `checks/real_h5/check_stage5_s5_19_inputs.py`・`.sh` | 新規 | `input_check`（§4） |
| `checks/real_h5/check_stage5_s5_19_v3.py`・`.sh` | 新規 | V3のgate、動画の選定、V-KEY-2、V-INF-2（§6）。§24.1の予定名のまま |
| `stage5/s519/input_check.py` | 新規 | 記録の検証と`input_content_fingerprint`の計算。学習CLIと`input_check`で共用する（§5）。heredocの固定SHA-256はここに持つ |
| `checks/real_h5/s5_19_real_common.py` | 新規（実装時に追加。§160.2） | `input_check`とV3が共用する親processの上限、固定コード、共有側の書込み |
| `checks/real_h5/s5_19_real_pins.json` | 新規（値は§10.2の準備読取りの後に記入） | 実行承認で固定する値。**V1・V2のsourceに含めない。** V3のsourceと`input_check`の記録には含める（§10.2） |
| `train_stage5_s5_19.py`・`.sh` | 変更 | `--input_check_record`（必須）、attempt開始の記録 |
| `checks/dummy/s5_19_v1_fixtures.py`、`s5_19_v2_fixtures.py` | 変更 | 合成runの引数と置換。**V1・V2の期待caseと判定は変えない** |
| `checks/dummy/check_dummy_s5_19_v1.py` | 変更 | `CODE_FILES`に新モジュールと実際の検査依存を追加し、規則の抽出元の`train_stage5.sh`のhashも記録する（source記録が増える） |
| `checks/dummy/check_dummy_s5_19_input_check.py`、`check_dummy_s5_19_v3_selftest.py` | 新規 | 合成データのCPU検査（§8）。43 IDとは別に管理する |
| `docs/stage5/FILES.md`、管理書、報告書 | 更新 | 記載の同期 |

## 4. `input_check`

**目的：** S5-19が実際に使う入力を、S5-18と同じ期待値・同じ規則で確認し、結果を入力の内容に結び付けて記録する（§31.3、§33.3）。

処理の順序は次のとおりで、途中の失敗はそこで停止し、後段へ進まず、自動で再実行しない。

| # | 処理 | 開くもの |
| --- | --- | --- |
| 1 | 固定pin `s5_16_bprime`の契約を解決し、封印を拒否する。train_core・validation・sanity3のroleをidentityで照合する（`_inputs`と同じ関数）。train_core＋validationが重複なしの162件であることを確認する | listとmanifestのみ。**H5は開かない** |
| 2 | 期待値ファイルのSHA-256が`s5_19_real_pins.json`の固定値と一致することを確認する（K3、§10.1）。未記入や不一致なら検査しない | 期待値ファイル（**hashの計算のみ**） |
| 3 | 162件の固定listを領域Aに作り、そのhashを記録する | — |
| 4 | **検査前のhash：** 162件それぞれのファイル全体のSHA-256を計算する | **ファイル全体のbyte列** |
| 5 | 照合規則を実行する（§4.1） | §4.1のdatasetと属性 |
| 6 | **検査後のhash：** 手順4を繰り返し、固定list、対象集合、全ファイルの内容hash、期待値ファイルのhashが検査前と同じことを確認する。違えば`input_changed_during_check`で失敗とする | **ファイル全体のbyte列** |
| 7 | （identity、SHA-256）の組から`input_content_fingerprint`を計算し、**暫定記録**を書き出す。既存ファイルは上書きしない。領域Aの一時listは手順6の後に削除する | — |
| 8 | **親processが**、子の正常終了と上限内の完了、暫定記録とpinsの一致、共有要約のschemaを確認した後に、確定記録を不可分に作る（既存ファイルは上書きしない）。**正式入口が受け付けるのは確定記録だけである** | — |

**記録の確定（§161 E4-R2）：** 暫定記録は`status: provisional`で、正式入口は拒否する。確定記録は`status: pass`と`finalized`（暫定記録のhash、run ID）を持つ。子の後の時間超過、異常終了、出力超過、schema拒否、確定の失敗では確定記録が残らない。要約を書けなければ確定記録を取り消す。

**確定の境界（§163 E4-R2a）：** `os.link`の成功が確定の時点である。その後の一時ファイル削除の失敗は確定を失敗に戻さず、要約の`final_record_temporary_left`に記録する（残った名前は確定記録と同一のファイル）。linkの前に失敗した一時ファイルと、取り消す確定記録は、先に中身を空にしてから削除する。削除できなくても入口は受理しない。取り消すのはこのprocessがlinkしたものだけで、既存のファイルには触れない。確定後の取消しでも、linkの失敗後の一時ファイル（§165 E4-R2b）でも、空にも削除もできず記録の残存を排除できない場合は`record_retract_failed`で停止する。

**既知の限界と運用：** ファイルシステムが無効化と削除をともに拒否すると、正式入口が受理できる記録が残り得る。**入口はこの記録を自動では拒否できない。`record_retract_failed`が報告されたrunの記録は、どの名前のものも利用しない。**

**検査と内容の結び付け（R2）：** 前後hash方式を採用する。不変snapshotは、162件の複製に大きな領域が要り、検査するpathと学習で使うpathが異なるため採らない。**前後hash方式でも並行した変更を完全には検出できない**（検査中に変更して元に戻した場合など）ので、実行中は入力を更新しないことを実行の前提に残す。全ファイルを2回読むI/OはE4の予算に含める。

### 4.1 照合規則の実現（K2）

**`train_stage5.sh`のheredocを、複製・改変せず、hashを固定して実行する。** `train_stage5.sh`全体は実行せず、学習へ流れる経路を持たない。

| 項目 | 固定する内容 |
| --- | --- |
| 抽出 | `"${PREFLIGHT_PRIVATE_LOG}" <<'PY'`の行の次から、最初の`PY`単独行の前まで。開始行か終了行の欠落、開始行の複数一致は実行前に拒否する |
| hash | 抽出した本文が固定SHA-256と一致したときだけ、子processで実行する。不一致なら実行しない |
| 引数 | 20個を`train_stage5.sh`と同じ順序で渡す。値は`train_stage5.sh`の既定値をscript内に列挙する。入力は手順3の固定listとし、ディレクトリを走査しない |
| 期待値 | 固定hashを確認した既存の期待値ファイルを必須とする |
| `EMIT` | `EMIT_TEACHER_EXPECTED`に当たる第19引数は常に空文字列とする |
| 環境変数 | 子processには許可した項目だけを渡す。`EMIT_TEACHER_EXPECTED`、期待値、pin、listを環境変数で差し替える経路を持たない。scriptは差し替え用の環境変数が設定されていれば実行前に拒否する |
| 出力 | stdout、stderr、`PREFLIGHT_PRIVATE_LOG`はすべて領域Aへ書く。共有側には固定のコードだけを出す（失敗文にpathが含まれるため） |

読み取る範囲は、heredocが開くものに限る：ファイル属性、`annotation`の属性、`point_cloud/frame_order`、`annotation/point_label`・`valid_mask`、`frame_annotation/frame_order`、`manual_review_fullvideo_frames`、`xml_annotation_invalidation`、`crop_quality_invalidation`の各項目。座標や特徴量は規則の検査では読まない。ただし**手順4・6のSHA-256はファイル全体を読む。** これは内容の照合に必要な読取りで、値を解釈も共有もしない。

### 4.2 記録

| 項目 | 記録先 | 内容 |
| --- | --- | --- |
| 完全な記録 | 領域A | 共有用の全項目に加えて、動画ごとの内容SHA-256（検査前後）、identity、規則の結果、子processの出力 |
| 共有用の要約 | `.tmp/s5_19_verify/input_check/<UTC>/` | 次の許可項目だけ |

**共有用の要約の許可項目（R3）：** schema、status、固定の失敗コード、ファイル数162、前後の一致の真偽、`pins`の一致の真偽、段階別の所要時間、git revision、および次のhash：検査script、heredoc、`train_stage5.sh`、期待値ファイル、`s5_19_real_pins.json`、固定list全体、train_core・validationのidentity集合全体、`input_content_fingerprint`、完全な記録全体。

**共有しないもの：** 動画ごとの内容hashとidentity hashの一覧（匿名のhashでも動画ごとの対応表は共有しない）、QC集計、path。`bound_to`は読まないので、生値は完全な記録にも共有用の要約にも入らない（J-5、D-20）。

## 5. 正式入口への接続

`train_stage5_s5_19.py`に必須引数`--input_check_record`を追加する。確認は2か所に置き、どれかが外れたら固定コードの`S519Error`で停止する。失敗文にpathとidentityを含めない。

**確認A：`_inputs`（封印・role確認）の直後。** modeの分岐、model構築、学習用Datasetの読取りより前で、全modeに共通である。この確認では全162件のファイルbyteを読む（H5としては解釈しない）。

| # | 確認 | 拒否する状況 |
| --- | --- | --- |
| 1 | 記録のschemaが正しく、statusがpassで、親が確定しており、前後の一致が真 | 記録なし、失敗の記録、暫定記録、壊れた記録 |
| 2 | pins全体のdigestが承認記録の値（`--approved_pins_sha256`）および記録の値と一致し、期待値ファイルのhashがpinsの固定値、記録の値の両方と一致 | 未承認のpins、別のpinsで作った記録、別の期待値 |
| 3 | 検査script・heredocのhashが現在のものと一致 | 古い規則での結果 |
| 4 | split manifestのhash、train_core・validationのidentity集合が`_inputs`の結果と一致 | 別の契約・role |
| 5 | 今回のtrain_list＋val_listが重複なしの162件で、記録の集合と一致 | 別の入力、重複、件数の違い |
| 6 | **162件のH5の内容SHA-256を計算し直し、`input_content_fingerprint`が一致** | path・identityが同じで内容が変わった場合 |

**確認B：既存runの過去のattemptとの比較。** 確認Aの直後、学習用Datasetの読取りと`attempt_start`の書込みより前に行う。

**順序（§159.3-1）：** 封印・role確認 → 確認A（ファイルbyteの読取り） → 確認B → 学習用Datasetの読取り → `attempt_start`。hash計算をeventの記録後へ移さない。封印・role確認で拒否される場合は、`h5py.File`だけでなくhash用のファイルopenも行わない。

- 比較対象は`events`にある**同じrunの全`attempt_start`の`input_content_fingerprint`**である。全attemptが同じ値を持ち、今回の値とも一致することを要求する。
- 値がないattemptがあれば`input_check_history_broken`で停止し、一致しなければ`input_content_changed`で停止する。

| mode | 確認A | 確認B | 理由 |
| --- | --- | --- | --- |
| 新規開始 | する | 対象なし | 最初の値を記録する |
| `restart_before_first_epoch` | する | する | 失敗した前のattemptと入力を揃える |
| resume | する | する | 途中で入力が変わった場合を拒否する |
| `finalize_only` | する | する | 学習用Datasetの内容は学習に使わないが、確認Aの全ファイルhash読取りは行う。`run_complete`を変更された入力に結び付けないため、全modeで同じ規則とする |

- **検査の再実施と入力の変更の区別：** `attempt_start`（`finalize_only`を含む）に、記録のSHA-256、fingerprint、再計算の所要時間を残す。`identity`には入れない。**記録hashだけの変化は許し、eventに残す**（検査の正当な再実施）。**fingerprintの変化は停止する**（入力内容の変更）。
- `_inputs`とは別の関数にする。合成runは`_inputs`と同様にこの関数を置き換えるので、V1・V2の判定は変わらない。
- 値の欠落を黙って補わず停止する。合成fixtureには新契約に沿った値を与え、過去の実runのeventを遡及して改変しない。
- **既知の限界：** 入口の確認後にファイルが変わる可能性は残る（§34.2の留保を維持）。epochごとの再検査は追加しない。
- **費用：** 全162件のhashをattemptごとに計算する。費用が大きい場合の代替は実測値を示して別途判断を仰ぐ（§34.2）。暗黙にpath照合へ戻さない。

## 6. V3

### 6.1 共通のgate

launcherは次の順に確認し、通らなければ実データを開かず、全caseを`not_run`として記録する。

1. `CONFIRM_S5_19_V3=1`、V1 summary、V2 summaryの指定
2. V3の自己検査（§8）
3. V1 gate（`gate_v1`と同じ方式）
4. V2 gate（下表）
5. `s5_19_real_pins.json`の記入済みの値と、指定したrunの一致（§10.2）
6. GPU事前記録

**V2 gate（R1）：** `vc.summarize`の再集計に加えて、`g_records.jsonl`と`g_invocations.jsonl`を`recheck_summary`で照合する。

| 確認 | 拒否する状況 |
| --- | --- |
| summaryのschema、stage＝V2、catalog、全行で1つのsource記録 | 別のrun、別のcatalog |
| 全source fileが現在も同じhash | source不一致 |
| 再集計で収集完全、122件全pass。summaryの主張と一致 | 結果行の改変・欠落 |
| `g_records.jsonl`・`g_invocations.jsonl`があり、`recheck_summary`の`g_evidence.ok`が真で、`not_started`でない | G記録の改変・欠落、caseとの食違い |
| 各G caseの記録hash・G証拠が再計算と一致 | caseだけの改変 |
| summaryの`review_required`が再計算と一致 | review一覧の食違い |

**H4が空であることは要求しない。** 54行のように行が残っていてもgateは通し、内容は管理側が確認する。

gateが確認するのは記録の整合までである。**管理側のV2受入（H4の確認を含む）はgateでは判定できないので、受入済みのrun IDとsummaryのSHA-256を実行承認で`s5_19_real_pins.json`に固定し、gateで指定のrunと照合する。**

### 6.2 段階と読取り範囲

各段階の完了後に次へ進む。前段が不合格、時間超過、形式不一致なら、後段は`not_run`にして実データを開かない。自動の再実行はしない。E1〜E3は1回の承認で順に実行し、E4は別の承認とする（§157.4）。E1〜E3の承認は、artifact、checkpoint・provenance、コード、読取り範囲、上限が固定済みのときに限る。

| 段階 | 内容 | 読むもの | 実データの性質 |
| --- | --- | --- | --- |
| **E1** | V-KEY-2 | 初期artifact 1ファイル | 重み。H5は開かない |
| **E2** | R-4の動画の選定 | validation 18動画の`point_cloud/frame_order`のみ | R-1と同じ範囲だが、**R-1の許可は流用しない** |
| **E3** | V-INF-2 | 選定した3動画のH5、S5-18 checkpoint 1ファイル | §6.5 |
| **E4** | `input_check`（§4） | 162件 | §4 |

E4はV3の43 IDではなく初期9epochの前提条件なので、V3の合否とは別に記録する。

### 6.3 V-KEY-2（E1）

- `load_initial_artifact`（本番の入口）を、Policyの64桁の固定hash `55ec6e6bcb39d58f398719b33826e80715a94bc6e7670d5b88623cd7c668438b`で呼ぶ。hash、key集合の完全一致、shape、dtype、有限性、`strict=True`の読込みを本番のコードで確認する。
- **全9 presetで確認する（K6）。** 既存の1 case `V-KEY-2:real_initial_artifact`の中に9条件の結果を記録し、全条件の厳密読込みと`pointnext`のstate一致（9条件の間、およびartifactの値との一致）を合格条件とする。catalog IDは追加しない。
- 異常なartifactの拒否はV1で確認済みなので、実artifactを改変した負例は作らない。
- 共有：status、key数、key集合のhash、9条件それぞれの合否、state hash、metadata keyの数と名前集合のhash。metadata keyの名前は、**固定した許可名簿にある名前だけ**を共有し、名簿にない名前は件数だけを共有する（R3）。

### 6.4 動画の選定（E2）

Policy §7.5.5の規則を機械的に実行する。

1. 契約、封印、validationのroleを、H5を開く前に確認する。
2. R-1と同じ関数で、18動画の非空window数Mをmanifest順に求める。**ΣM＝87（S18-4の実測）を確認**し、違えば選定せず`needs_review`で止めて報告する。期待値を自動で更新しない。
3. 最小M → 18動画の中央値に最も近いM → 最大Mの順に選ぶ。同点はmanifestの先頭、重複はその役割の次の未選択候補とする。
4. 3動画のidentity、manifestのhash、固定pinを含む選定記録を領域Aへ書き、**記録全体のSHA-256を共有する。** これでE3の開始前に対象を凍結する。結果を見てから選び直せないようにする。
5. **E2の完了と凍結がE3のgateである。** E3は開始時に、契約、封印、role、選定記録のhashを改めて確認し、1つでも外れれば停止する。

GT、予測、成績は読まない。共有（K7）：status、選定記録全体のhash、min・median・maxの3役割のM、validation全体のΣM。動画別の点数、全18動画のMの一覧、identity、path、役割と動画の対応は共有しない。

### 6.5 V-INF-2（E3）

| 項目 | 内容 |
| --- | --- |
| 重み（K5） | S5-18 arm A（CE）の固定epoch 20：`stage5_runs/261005/pointnext_s_EX261005_s5_18_a_ce_gn8_cwtraincore_lr1e3_ep20_bs1_acc8_nopad/checkpoint_epoch_0020.pt`。bestや今回のparity結果で選ばない。parity専用で、正式C0の初期化元にしない |
| 経路（K4） | 新：`predict_split`（C0）。旧：`predict_h5`、`predict_frame_windows`。3経路を同じ重み・同じ入力条件で実行する |
| 回数 | 各動画×各経路で1回。合格するまでの反復はしない |
| 読込みの前提 | `checkpoint_entry`・`verify_checkpoint`の契約（epochの一意性、file_name、SHA-256）で照合する。hash、epoch、configは§10.2で実行前に固定する。S5-18のconfig（backbone、norm、特徴量、正規化、window 16/8/tail）がS5-19の固定値と一致しなければ停止する。3経路の読込み後のstate hashの完全一致を確認してから推論する。形式が合わなければ緩めず停止する |
| 判定 | 比較対象、元のpoint対応、window構成、票数を揃え、完全一致（E）を確認する。確率と最終labelはL-a・L-b・L-c（`compare_labels`）。L-cは`needs_review`のままで、自動の例外合格はない。非有限値はerror |
| H5の読取り | `load_stage5_pointcloud_h5`と`load_pointcloud_for_inference`が読むkey。**GTのdatasetも読み込まれるが**（既存loaderの範囲に限る）、選定、合否、共有には使わない。lossなど教師由来の値は共有しない |
| 保存 | **予測は保存しない。** メモリ上で比較して捨てる |

### 6.6 判定と終了code

V1・V2と同じ結果の集計（`results.jsonl`、`invocations.jsonl`、`summary.json`、1 process 1 ID）を使う。**測定値の保持と段階の正常終了は別に扱う（§161 E4-R1）：** E3が正常に終わらなければ、保存済みの結果がpassでも全caseをerrorとし、固定コードを`reasons`に残す。測定済みの`values`は残す。終了codeは0＝全件pass、4＝収集完全で非pass、2＝収集不完全である。`all_required_pass=true`は受入ではない。行の形式は既存のものに合わせるが、値は§7の許可項目だけを入れる。

### 6.7 上限

| 対象 | walltime | GPU | 共有出力 | private出力 |
| --- | --- | --- | --- | --- |
| P1・P2（§10） | 各10分（P1は期待値ファイルのhashのみ） | 使わない | 100 KB | 100 KB |
| E1 | 10分 | 使わない | 合計に含む | 100 KB |
| E2 | 10分 | 使わない | 合計に含む | 100 KB |
| E3（3動画×3経路） | 60分 | 専有。OOMは再試行せずerror | 合計に含む | 1 MB（予測は保存しない） |
| E4 | **仮置き120分。確定上限ではない** | 使わない | 100 KB | 10 MB |

**共有出力はE1〜E3で1つのrunディレクトリに書き、上限はその合計1,229 KBとして強制する。段階別の共有上限は保証しない。**V3の自己検査はE1の前に子processで実行し、walltime 30分、ファイル上限200 MBとする。

E3は、validation全体が87 windowなので、最悪でも推論は87×3回を超えない。E4は全H5を2回hashし、heredocも実行する。合計サイズを実装チャットは把握していないので、ユーザーが合計サイズを確認し、このI/O量を踏まえて**E4の実行承認時に上限を固定する。**

**超過時の停止方法（R4）：** 上限は注意書きではなく、親processが次のように強制する。

| 事象 | 方法 | 固定コード |
| --- | --- | --- |
| walltime超過 | 各段階を新しいprocess groupの子processで実行し、親が監視する。待機は残り時間で制限し、超過でgroupを停止する。**上限の後に正常終了した子も`walltime_exceeded`とする**（§161 E4-R4）。walltimeは成功と扱う時間予算で、停止の猶予と回収はこれに含めない | `walltime_exceeded` |
| private出力の超過 | 個々のファイルは子の`RLIMIT_FSIZE`で制限する（SIGXFSZ・EFBIGを分類）。ディレクトリ合計は親が2秒ごとに確認し、超過でgroupを停止する | `private_file_limit_exceeded`、`private_output_limit_exceeded` |
| 共有出力の超過 | 共有側へは親だけが書く。書く前に許可項目と合計サイズを確認し、超過すれば内容を書かない。固定errorのために4 KBを予約し、通常の書込みはこれを使わない | `shared_output_limit_exceeded` |
| OOM、起動失敗、異常終了、signal | 親が子の終了状態と領域Aの記録から分類する | `gpu_oom`、`child_start_failed`、`child_failed` |

**上限の意味（§159.3-2）：** `RLIMIT_FSIZE`は個々のファイルの上限で、ディレクトリ合計の厳密な上限ではない。親の監視には検出までの遅れがあるので、private出力の合計は上限を一時的に超えることがあり得る（合計が1 byteも超えないことは保証しない）。共有出力の合計は書込み前に拒否する。

どの事象でも、停止後に子processを回収し（SIGTERM、猶予の後にSIGKILL）、固定コードを共有側の記録に残し、後段を`not_run`にして終了する。延長と再実行はしない。

## 7. 共有の境界

| 出力 | 場所 | 実装チャットが読むか |
| --- | --- | --- |
| 動画identity、選定記録、動画ごとの内容hash、QC集計、例外の全文、子processのstdout・stderr | 領域A `/mnt/data/3d_projects/stage5_private_work/s5_19_v3/<UTC>/` | **読まない**（workspaceの外） |
| §4.2と下記の許可項目 | `.tmp/s5_19_verify/v3_runs/<UTC>/`、`input_check/<UTC>/` | 読む |
| 端末とログ | ユーザーが`tee`で`.tmp/`へ保存する想定 | 読む |

**実装の方式（R3）：**

- **共有schemaは許可項目の列挙で構成する。** 親processがこの列挙で検証してから書く。列挙にない項目やcaseごとに未定義の`values`があれば、書かずに`shared_schema_violation`で停止する。
- **既存`validate_record`の必須欄は省略も緩和もしない（§159.3-3）。** schema、harness、harness_version、catalog_sha256、run_id、stage、id、verification_id、status、reasons、values、source_sha256、fixture_sha256、runtimeは行の固定欄として許可し、可変の値は列挙・型・値域で制限する。
- **既存harnessのsource、runtime、fixture_content、例外文字列を無条件に転載しない。** V3の可変の許可項目は次に限る。

| 区分 | 許可項目 |
| --- | --- |
| 共通 | run ID、case ID、status、固定の理由コード、所要時間、catalog hash |
| source | 固定したrepo内相対名とSHA-256 |
| runtime | Python・torch・CUDAのversion、GPUの機種名。hostname、環境変数、pathは入れない |
| fixture | `fixture_content`は入れない。`fixture_sha256`は`s5_19_real_pins.json`のSHA-256とする |
| V-KEY-2 | §6.3の共有項目 |
| 選定 | §6.4の共有項目 |
| V-INF-2 | 3役割ごと・3経路ごとの合否、L-a・L-b・L-cの判定、確率の最大差、label不一致数、state一致の真偽、checkpointのhash |

- **隔離：** 子processのstdout・stderr、timeout、OOM、起動失敗を含めてすべて領域Aへ送る。端末には固定の進行表示と固定コードだけを出す。例外は固定の失敗コードに変換する（R-1の方式）。
- `.tmp/`はworkspace内にある。初期artifactとS5-18のrunの実体を実装チャットは読まず、実機でユーザーが実行したscriptの要約だけを受け取る。
- **事後の検索は補助検査である。** ユーザー実行のコマンドで共有ファイルに`.h5`・`/mnt/`・`video_name`形式の文字列がないことを確認するが（§10.3）、上記の実装の代用にはしない。

## 8. 合成データのCPU検査

いずれも実データを読まず、コード監査の後にユーザーが実機で実行する（Torchが必要なため）。43 IDには入れず、catalogも変えない。一覧と結果を記録し、V1・V2・V3の代用にしない。

| 区分 | case（代表） |
| --- | --- |
| `input_check`の規則 | 正常な合成H5（heredocの要件を満たすもの）でpass。teacher名、label値、`valid_mask`の不一致、無効化frameの残存、manifest identityの不一致、件数の不一致、除外動画の混入ごとにfail |
| 実行方式 | heredocのhash不一致、開始行の複数一致・欠落、終了行の欠落で実行しない。第19引数が常に空で、差し替え用の環境変数を拒否する。期待値ファイルの欠落、固定値の未記入・不一致で検査しない。既存の記録を上書きしない |
| 検査中の変更（R2） | 規則の実行中に合成H5を1 byte変更、削除、期待値ファイルを変更したとき、規則がpassでも`input_changed_during_check`で失敗し、passの記録を残さない |
| 順序 | 封印された動画、roleの不一致で**H5を一度も開かない**（`h5py.File`の呼出しを記録して確認） |
| 漏洩（R3） | 成功、失敗、timeout、OOM、起動失敗の全caseで、共有要約、V3の共有行、端末出力に、合成identity、path、QC集計、動画ごとのhash、未許可のmetadata key名、例外文字列が含まれない。未許可の項目を渡すと`shared_schema_violation`で書かない |
| 上限（R4） | walltime、private出力、共有出力の超過で停止し、固定コードを残し、後段が`not_run`になる。自動の再実行が起きない |
| 正式入口（R2） | §5の確認Aの各行を拒否：記録なし、fail、前後不一致の記録、別list、重複、件数の違い、別期待値、固定値との不一致、古いscript、別のrole、**同じpathで内容を1 byte変更**。確認Bを拒否：過去のattemptとfingerprintが異なる、値のないattemptがある。新規開始、`restart_before_first_epoch`、resume、`finalize_only`の4経路で確認。**再実施で記録hashだけが変わった場合は許可**され、eventに残ること。正常時のattempt記録 |
| 選定 | M最小の同点、中央値の同点（偶数個の中央値を含む）、役割の重複、全動画同じM、ΣMの不一致。**frame_order以外のdatasetを読まない**（読取りの記録で確認）。E3の開始時に選定記録の改変、封印、roleの不一致で停止する |
| V-KEY-2 | 正常な合成artifactで全presetの一致を1 caseに記録する。不一致はV1のcaseに委ねる |
| V-INF-2 | CPU stubで全体の流れを通す。合成checkpointで正常、configの不一致、S5-19 checkpointの拒否、hash・epoch・file_nameの不一致、weight差の注入によるfailの検出、閾値付近のlabel差による`needs_review` |
| gate（R1） | V1・V2のsummaryの改変、source変更、未指定で`not_run`になり、実データの関数を呼ばない。**V2について：** G記録だけの改変、G記録の欠落、caseとG証拠の食違い、`review_required`の食違い、`not_started`のrun、固定した受入runとの不一致を拒否する。**H4の行があるだけでは拒否しない** |

**CPU stubの限界：** V-INF-2の実数値はCPU stubでは確かめられない。流れと判定の確認であり、V-INF-1（V2）とV3の代わりにしない。

## 9. 実行の順序

| 順 | 内容 | 実行者 | 承認 |
| --- | --- | --- | --- |
| 1 | §3の実装、`py_compile`、§8のcase作成 | 実装チャット | 本計画の承認（K1） |
| 2 | §8のCPU検査（`check_dummy_s5_19_4e4_selftests.sh`） | ユーザー | §165で承認済み |
| 3 | 4e-5（A-CMP）の計画（[4e-5計画](stage5_s5_19_4e_5_plan.md)）・実装 | 実装チャット | 計画作成は§168で承認、実装は別途 |
| 4 | S19-5（V0）：全体の静的監査とsourceの固定 | 管理チャット | — |
| 5 | S19-6：selftest→A-CMP→4e-4自己検査→V1→回帰（§181 V0-3。4e-4自己検査は43 IDとA-CMPに混ぜず独立の結果とする） | ユーザー | 別途 |
| 6 | S19-7：V2全122件の新run、**H4の再確認を含む結果監査** | ユーザー、管理チャット | 別途 |
| 7 | S19-8の準備：P1・P2（§10.1）と`s5_19_real_pins.json`の固定 | ユーザー、管理チャット | **準備読取りの承認** |
| 8 | S19-8：E1→E2→E3 | ユーザー | **一括の実行承認**（固定が済んでいるとき） |
| 9 | S19-8：E4 | ユーザー | **別の実行承認** |
| 10 | S19-9の判断 | 管理チャット | 別途 |

V1・V2のrun（`20261105T135745Z`、`20261105T141026Z`）は、当時のsourceに対するS19-4e-2・4e-3の受入証拠として残し、S19-6・S19-7の完了とは扱わない（§157.4）。受入は取り消さない。再実行は**コードの変更に伴う確認**であり、結果を理由とする再実行ではない。§155の「追加runを要求しない」は当時のH4等を理由とする反復についての判断で、後続のコード変更後の検証を免除しない。閾値と期待値は変えない。新runでH4が変わっても、旧runの判断を書き換えず、そのrunについて改めて確認する。各1回の実行は予定であり、不具合やsourceの変更があれば再判断する。

## 10. 実行前に固定する条件

### 10.1 準備読取り（R4、K3、K5）

次の2つは、限定された実データの読取りである。**文書監査を根拠に実装チャットが読むことはせず、対象と出力を将来の承認で固定し、ユーザーが実機で実行する。** 今回は承認されていない。

| ID | 対象 | 確認すること | 共有 | 領域Aだけ |
| --- | --- | --- | --- | --- |
| **P1** | 期待値ファイル | 所在、既存用途（`run_stage5_s5_18_arm.sh`の参照先との一致。`train_stage5.sh`側の既定は空で、同じ変数を受ける）、SHA-256、過去の独立したhashの有無と一致 | hash、各確認の真偽 | path等。`bound_to`は取得・記録しない |
| **P2** | S5-18 runの`run_provenance.json`、`checkpoint_epoch_0020.pt` | `checkpoint_entry`・`verify_checkpoint`でのepoch、file_name、SHA-256の照合、`verify_run_contract`、configとS5-19の固定値の一致 | hash、epoch、各確認の真偽 | provenanceの全文 |

**K3の扱い：**

- P1で得るhashは**観測値であり、S5-18当時の同一性の証明ではない。** hashの同一性を、内容や役割の結合の確認とは呼ばない（§185.4）。
- 過去の独立したhashがあれば照合し、不一致なら停止する。
- 過去のhashがなければその限界を記録し、管理側が明示的に受け入れたうえで、既存ファイルを今後の基準として固定する。
- **E4の検査前に固定する。** 成功した検査の結果から期待値を採用したり再生成したりしない。以後の`input_check`とCLIは同じ固定値を要求する。

P2の固定が済んでいなければ、E1〜E3の一括承認は出さず、準備の範囲を先に確定する。

### 10.2 固定値の置き場所

`s5_19_real_pins.json`に、管理側が受け入れた次の値を、P1・P2の後で記入する。

| 項目 | 由来 |
| --- | --- |
| 受入済みのV1・V2のrun IDとsummaryのSHA-256 | S19-6・S19-7の監査 |
| 期待値ファイルのSHA-256と、過去のhashの有無 | P1 |
| S5-18 checkpointのSHA-256、epoch、file_name、provenanceのSHA-256 | P2 |
| 受入の根拠（報告書の節番号） | 管理回答 |

**pinsの役割（§159.3-4）：** 未記入、不正な型、未承認の差替えを自動で補完しない。V3と`input_check`が観測した値をこのファイルへ書く経路を持たない（読取り専用）。使用時にファイル全体のSHA-256を記録し、以後の変更は承認記録と照合する。閾値や判定コードをここへ移さない。読取り・検証のコードはsource対象である。

**承認済みdigestの渡し方（§161 E4-R3）：** ファイル内の`status`と節番号は承認の証拠にしない。承認記録に固定したpins全体のSHA-256を、`input_check`、V3、正式入口の各起動で引数（launcherでは`S5_19_APPROVED_PINS_SHA256`、`APPROVED_PINS_SHA256`）として受け取り、現在のファイルと照合する。既定値はなく、ファイルから導出せず、不一致は停止する。V3のE3と`input_check`の親は、この値で再度照合する。

更新の手順：(1) ユーザーがP1・P2と受入結果からpinsを記入し、`sha256sum`の値を提出する。(2) 管理チャットが内容とdigestを報告書に記録する（これが承認）。(3) 実行ではその節の値を指定する。(4) pinsを変更したら新しいdigestの承認を受け、`input_check`を再実行する（確定記録は作成時のpinsに結び付くため）。内容が同じならfingerprintは変わらず、既存runのresumeは妨げられない。

**コードの定数にしない理由：** 値が決まるのはV1・V2の後なので、V1・V2のsourceに入ると、記入によって受入済みのrunがgateを通らなくなる。合成runは`input_check`の確認を置き換えるので、V1・V2はこのファイルを読まない。V3のsource記録と`input_check`の記録には含めるので、変更は検出される。`s5_19_real_pins.json`には**hashなどの値だけを入れ、pathやidentityは入れない。**

### 10.3 条件の一覧

| 条件 | 固定の方法 | 時点 |
| --- | --- | --- |
| 対象コード | V3のsource hashをrunごとに記録。commit済みでdirtyでないことを確認 | E1の前 |
| 前段 | §9の新しいV1・V2が受入済みで、run IDとsummaryのhashを`s5_19_real_pins.json`に固定 | P1・P2の承認時 |
| 初期artifact | Policyの64桁の固定hash | 済み |
| 期待値ファイル | P1の値を`s5_19_real_pins.json`に固定 | E4の前（E1の前にまとめて行う） |
| S5-18 checkpoint | P2の値を`s5_19_real_pins.json`に固定 | E1〜E3の一括承認の前 |
| 3動画 | 選定のidentity・pinと選定記録のhashを凍結 | E2の完了時（E3の開始前） |
| 読取りkey | §4.1、§6 | 本計画 |
| 上限 | §6.7。E4はユーザーが合計サイズを確認して固定 | E4の承認時 |
| GPU | 専有。事前記録を残す（実行中の他processは監視しない） | E3の実行時 |
| 入力 | E4とE3の実行中に入力を更新しない | 各実行 |
| ログ | 新しい名前で保存し、`PIPESTATUS[0]`を記録 | 各実行 |
| 共有前の確認 | 共有ファイルのpath・identity形式の文字列の検索（補助検査） | 各実行後 |

**P1・P2のscript：** 下書きあり（`checks/real_h5/check_stage5_s5_19_prepare.py`・`.sh`。**未受入。合成の確認のみ実行、実読取りとlauncherは未実行。** 報告書§183）。P1は期待値ファイルのhashだけを取り、JSONとして解釈しないので`bound_to`も読まない（J-5。§6.7に一致）。P2はprovenanceの全文を領域Aへ複製せず、原本のpathとhashで特定する（J-6）。過去の独立したhashは`none`か64桁を実行承認で固定して渡す（J-7）。準備読取りの実行承認の前に、script、対象、出力、上限をレビューできる状態にする。

**下書きの受入の条件（§185.5）：** (1) 次の合成確認で、実行したscriptと依存sourceのhashを結果に対応付ける。(2) 現在のstage関数とfake childによるparentの確認に加え、shell・通常worker経路と契約・checkpoint読込みの接続を合成ファイルで確認する範囲を定義する。実privateデータは使わない。**下書きの合格はP1/P2の実読取りの承認に置き換わらない。**

**結果の扱い：** 不合格、判定不能、`needs_review`、時間超過、形式不一致のときは次へ進まず、閾値や期待値を変えず報告する。再実行するときは、技術的な原因と変更を記録して承認を得る（Policy §7.5.5）。実artifactやcheckpointの形式の不一致を、読込み側を緩めて通すことはしない。

## 11. 管理判断の結果（§157）

| ID | 事項 | 判断 | 反映先 |
| --- | --- | --- | --- |
| **K1** | 順序 | **A採用。** 実装を固めてからV0→V1・A-CMP・回帰→V2→`input_check`・V3 | §9 |
| **K2** | 照合規則 | **A採用。** heredocを複製・改変せずhash固定で実行 | §4.1 |
| **K3** | 期待値ファイル | **修正して採用。** 検査前に対象を確認して固定する。観測値は同一性の証明にしない | §4手順2、§10.1 |
| **K4** | V-INF-2の旧経路 | **両方** | §6.5 |
| **K5** | R-4の重み | **arm A、固定epoch 20。** provenanceの契約で照合 | §6.5、§10.1 |
| **K6** | V-KEY-2のpreset | **全9条件を1 case内に記録。** 64桁の固定hash | §6.3 |
| **K7** | 共有する値 | **3役割のMとΣMは共有可。** 動画別の点数、全18動画のM、対応表は不可 | §6.4 |

| 必須補足 | 内容 | 反映先 |
| --- | --- | --- |
| **R1** | V2 gateをG記録込みで定義 | §6.1、§8 |
| **R2** | 検査した入力とfingerprintの結び付け、入口の確認の詳細 | §4、§5、§8 |
| **R3** | 共有出力の列挙、V3への適用、隔離 | §4.2、§6.3、§7、§8 |
| **R4** | 準備読取り、E2の凍結、上限の強制方法 | §6.2、§6.4、§6.7、§10 |

追加3事項：(1) 現行のV1・V2 runはS19-6・S19-7の完了としない。(2) §8のCPU検査は43 IDと別に管理し、catalogを変えない。(3) 将来E1〜E3を一括で承認し、E4を別に承認する。これは承認単位の合意であり、E1〜E4の実行許可ではない。

**§157から補った設計（実装チャットの判断）：** 前後hash方式の採用（§4）、`finalize_only`にも同じ確認を課すこと（§5）、固定値の専用ファイル（§10.2）、上限の強制方法（§6.7）、V3の許可項目の内容（§7）。

本計画は実データの読取り、V3の実行、正式学習を承認するものではない。4e-5は別の計画・承認とする。旧run、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、H4の原因未確定の留保、internal_testの封印を維持する。

## 12. 残作業：入口・launcherの限定合成確認（§168.3）

§167.4で未実行とした経路を、実データ実行の前に合成入力で確認する。**§179で受入済み（run `20261106T072533Z`）。実`Config`、実データ、実interpreterの接続は未確認。** 新しい調査書は作らず、本計画と報告書で管理する。

| 対象 | 確認すること |
| --- | --- |
| `check_stage5_s5_19_inputs.py`・`check_stage5_s5_19_v3.py`の`main()` | 必須引数・承認digestの欠落や不正を拒否する。親からworkerへ同じ承認digestと必要な引数が渡る。`--worker`の分岐が意図した処理につながる |
| E4・V3のlauncher、`train_stage5_s5_19.sh` | 承認digestが必須である。環境からCLIへ値が渡る。引数が保持される。子の失敗が呼出側へ伝わる。現在のpinsからdigestを自動生成しない |
| 正常対照 | 合成Configとstubで接続が通ることを確認する。実モデルの推論や正式入口の全経路を確認したとは説明しない |

**守ること：** 実データのある固定Configを無変更で起動し「pinsで止まるはず」と仮定する方法は採らない。合成領域とstubで実読取り、GPU、学習を遮断し、禁止された読取りや処理へ到達すればcase失敗とする。実運用の固定Configや承認契約を検査の都合で緩めない。実装報告には、対象コード、隔離方法、期待する停止位置、確認できない範囲を記載する。

**実装（§173.3）：** `check_dummy_s5_19_input_check.py`の`main_cases`・`launcher_cases`、`check_dummy_s5_19_v3_selftest.py`の`main_cases`。

| 項目 | 内容 |
| --- | --- |
| 隔離 | 下表のとおり。guardは`checks/dummy/s5_19_real_read_guard.py`。拒否は例外の前に記録するので、workerが例外を握りつぶしても失われず、1件でもcase失敗 |
| 期待する停止位置 | 引数・digestの欠落と不正は親でexit 2（workerは起動しない）。未承認のdigestはE4ではworkerの`pins_invalid`（exit 4）、V3ではgateで全case`not_run`（exit 4、workerは起動しない）。launcherの前提欠落はexit 2（`train_stage5_s5_19.sh`はexit 1）でstubを呼ばない |
| 確認できない範囲 | 実`Config`と実データの組合せ、実モデルの推論、launcherの背後の実interpreter、launcherの固定pathの正しさ、正式入口の全経路 |
| 注意 | `train_stage5_s5_19.sh`は固定listの存在を`[[ -f ]]`で確認する（openしない）ので、実機にlistがなければ`train_sh:`のcaseはそこで止まる |

**経路ごとの制限（§174 ACMP-R1）：**

| 経路 | 制限の方法 |
| --- | --- |
| Pythonの`open`・`os.open`・`scandir`・`listdir`（親、worker） | audit hookで実行前に拒否し記録する。相対path、`..`、symbolic linkを解決してから照合し、同じprefixの別ディレクトリは対象外 |
| `h5py.File`（native I/Oでaudit eventがない） | guardの有効中は差し替えて実行前に拒否し記録する |
| processの起動 | audit hookで許可したprogramだけ（shim、Python、git、bash。stubはlauncherのshellが起動する）。引数とcwdが禁止領域なら拒否。例外は規則の第1引数の固定文字列だけで、listがあれば使われない |
| caseの`Config` | 起動前に、入力・出力・artifact・runの全pathとlistの内容が合成領域にあることを照合する。実`Config`がこの照合で拒否されることもcaseにする（pathの比較だけで開かない） |
| 規則の子process（`python -`） | hookの対象外。入力は上記で照合した引数とlistだけ |
| launcherのshell（`cd`、`[[ -f ]]`） | hookの対象外。**親Pythonのhookはshellを監視しない。** interpreterをstubにするので実検査は起動せず、固定pathの存在確認だけが実機に依存する |
| ライブラリのその他のnative I/O | **制限しない。** OS隔離ではない |

guardの負例は合成の禁止領域で確認し、実データを開いて試さない（`guard:`のcase）。

**結果の扱い（§176）：** 全面的なOS隔離とは扱わない。固定listの`[[ -f ]]`で停止したcaseを実行成功として扱わない。正常なmain・worker経路でguardの拒否が起きた場合、または想定外の実領域への到達が判明した場合は、原因を確認するまで先へ進めない（`guard:`の負例で意図した拒否とは区別する）。
