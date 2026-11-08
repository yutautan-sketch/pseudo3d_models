# S5-19 V0残事項の計画

| 項目 | 内容 |
| --- | --- |
| 作成日 | 2026-11-07 JST |
| 版 | 14（§213：V0完了。§214） |
| 担当 | S5-19実装チャット |
| 根拠 | 報告書§192.5（次工程）、§185.5（下書きの受入条件）、§185.4（D-14／15）、§195（本計画への回答）、並行作業報告§1.3・§6.4・§13 |
| 状態 | **(1)〜(5)はすべて受入（§195、§198、§210）。** (1)は親process内の範囲、(2)〜(4)と下書き6ファイルは合成入力と確認した経路の範囲。(5)は[静的照合](stage5_s5_19_v0_static_review.md)の一覧（§207）とR5-6の解消（§210）で完了。V0は静的監査通過／最終固定作業待ち。後続の確認（期限と承認境界）：V2を現行sourceに対してS19-7、V3をS19-8、P1/P2の実読取りとE4はそれぞれの承認の前、学習launcherの実機GPUでのCUDA拡張の読込みは承認済みの後続検証、27 runの実結果・解釈上の注意はS19-11。R5-2（再推論の承認前の必須確認）、R5-3〜5は記録のみ。正式S19-6の実行、P1/P2実読取り・実E1〜E4・GPU・正式学習は未承認。S19-4受入、H4の留保、旧結果、internal_test封印を維持する。 |

## 0. 対象と区分

| 番号 | 事項 | 区分（監査資料§8.1） | 期限 |
| --- | --- | --- | --- |
| (1) | 下書きの合成確認の結果とsource hashの対応付け | 後続の独立確認 | 下書きの受入の前 |
| (2) | P1/P2の入口からの合成確認の範囲 | 後続の独立確認 | P1/P2の実読取りの承認の前 |
| (3) | window集計の入力来歴の手順 | 後続の独立確認 | S19-9の前 |
| (4) | D-14／15：起動・復元の時間とpeak RAMの測定方法 | 方法次第で最終固定に含める | S19-9の予算確認の前 |
| (5) | V0の残監査範囲 | 最終固定の前 | 最終固定の前 |

下書き6ファイルと新規の補助モジュールは、98ファイルの記録の集合に入れない。(3)、(4)で記録の集合のファイルを変える案は、それぞれ明示する。

## 1. 下書きの結果とsource hash（報告書§194で実行、§195で受入）

新設の`checks/dummy/s5_19_draft_sources.py`の`loaded_sources()`を、下書きの合成確認3本の最後の集計行から呼ぶ。全caseの実行後に、そのprocessがStage5から読み込んだPythonファイル（`external/`を除く）のSHA-256を、集計行の`source_sha256`に出す。依存を手で列挙しないので、読み込んだものは漏れない。

**対象外（結果の横に明記する）：**

- 子processだけが読み込むファイル。P1/P2の確認の偽の子は`sys.executable -c`のインラインのプログラムで、Stage5のファイルを読み込まない。
- 実行しないshell。`check_stage5_s5_19_prepare.sh`は呼ばない（(2)で扱う）。
- データとして開くファイル。

36 caseの旧ログは開発時の証拠として保持し、現在のsourceの合格としては扱わない。

**受入の範囲（§195.2）：** 終了時点の親processのmodule一覧と、その時点のディスク上のsourceの記録である。実行中に変更がなかったことや、途中でmodule一覧から除かれたものは保証しない。検査中はsourceを編集しない。この限界を補助モジュールのdocstringに書いた（§196）。

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_261107_s193_drafts.log
P=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
{ CUDA_VISIBLE_DEVICES="" ${P} checks/dummy/check_dummy_s5_19_window_disagreement.py; echo "window exit=$?"
  CUDA_VISIBLE_DEVICES="" ${P} checks/dummy/check_dummy_s5_19_window_disagreement_writer.py; echo "writer exit=$?"
  CUDA_VISIBLE_DEVICES="" ${P} checks/dummy/check_dummy_s5_19_prepare.py; echo "prepare exit=$?"; } 2>&1 | tee ${L}
```

## 2. P1/P2の入口からの合成確認（§195.3で着手可、§196で実装）

並行作業報告§6.4で通っていない経路を、合成ファイルと実読取りのガード（`s5_19_real_read_guard.Guard`。4e-4の入口caseと同じ方式）の下で確かめる。実privateデータは使わない。case名は`check_dummy_s5_19_prepare.py`に追加し、件数は実装時に明記する。

| 経路 | 確認の方法 | 確かめること | 確かめられないこと |
| --- | --- | --- | --- |
| `check_stage5_s5_19_prepare.sh` | `PYTHON`を引数と環境変数を記録するstubにして実行する。`cd`先はrepositoryで、実データの領域ではない | stageや`CONFIRM_S5_19_PREPARE`、P1の過去hashの欠落で、Pythonを起動する前に停止する。`env -i`で許可した変数だけが渡る。引数がそのまま渡る | 実interpreterでの動作 |
| 親と子の起動（`supervise`→`rc.run_child`→`worker_main`） | 合成のConfigで`worker_main`を呼ぶ小さな起動scriptを子として、実processで起動する | 子の結果の受渡し、上限、privateの出力先、親による共有側の制限、子の失敗時の`child_failed` | `main`が既定のConfig（実path）を組む部分。そこは引数の拒否と静的な確認に留まる |
| `_active_contract` | 合成のsplit manifestとpinsを`resolve_active_contract`に渡す | 契約の解決、役割の照合、list・H5を開かないこと（ガードの記録で確認） | 実manifestの内容 |
| `_load_checkpoint_cpu` | 合成のcheckpointを`infer_stage5.load_checkpoint`でCPUに読む | CPUでの読込み、`epoch`の取出し、`verify_checkpoint`との接続 | 実checkpointの内容 |

**設計上の制約：** 実読取り用のscriptに、pathを差し替える引数や環境変数を足さない（4e-4計画§4.1）。そのため、`main`が実pathのConfigを組む経路は合成では通らない。**この経路は実読取りで初めて通り、失敗しても自動で再実行しない**（並行作業報告§6.4）。

**実装（§196）：** `check_dummy_s5_19_prepare.py`に5 caseを加えた（16→21件）。本体の`check_stage5_s5_19_prepare.py`と`.sh`は変えていない。

| case | 経路 | 記録するもの |
| --- | --- | --- |
| `launcher_refuses_before_python_and_passes_only_the_arguments` | bashでlauncherを実行し、`PYTHON`はstub | stage・確認変数・P1の過去hashの欠落でPython起動前に停止、P1/P2の引数、`env -i`で渡らない変数、空白を含む値、stderrの非表示、子のexit 4・7の伝達 |
| `entry_p1_main_and_worker_as_processes` | 実`main`（Configだけ合成に置換）→`rc.run_child`で実process→shim→実`main`の`--worker`分岐 | 親の起動命令と子の受け取ったargv、private記録の位置、共有summaryの合格、端末の固定行 |
| `entry_p2_real_contract_and_checkpoint_loader` | 同上。`contract_fn`・`load_checkpoint_fn`・`config_check_fn`はNone（実関数） | 合成の契約を実`resolve_active_contract`で解決、`torch.save`した合成checkpointを実`_load_checkpoint_cpu`で読む、実V3のconfig規則 |
| `entry_p2_failures_of_the_real_functions_stop_with_their_codes` | 同上 | 別契約のprovenance→`provenance_rejected`、pinと違うmanifest→`contract_unresolved`、torchで読めないfile→`checkpoint_rejected`、別config→`checkpoint_config_mismatch` |
| `entry_the_real_config_is_not_synthetic` | 既定のConfigを比べるだけで、起動しない | 既定のpathがすべて合成の外にあること |

- **ガード：** 親も子も`s5_19_real_read_guard`の下で動かし、拒否の記録が1件でもあればcaseは失敗する。子は拒否を記録fileに書いてから例外にするので、子が例外を握っても残る。
- **結果とsourceの対応：** 子は終了時に自分の`loaded_sources()`をprivate外のfileに書く。集計行に`child_source_sha256`（子の和集合。子の間で同じfileのhashが違えば失敗）と`executed_script_sha256`（実行したlauncher）を出す。shimはこのcheck fileが生成するので、check fileのhashに含まれる。
- **示さないこと：** 既定のConfig（実path）での`main`、launcherの後ろの実interpreter、launcherの固定path（`cd`先）が正しいこと。

## 3. window集計の入力来歴（§195.3でA案を採用、§196で実装）

**問題：** 現在の下書きは、`metrics.json`を各epochのmanifestのhashとだけ照合する。manifestのchainや、run・split契約の検証の完了は保証しない（§185.5）。

| 案 | 内容 | 記録の集合への影響 |
| --- | --- | --- |
| **A（推奨）** | 比較CLIの`load_run`は、`verify_run`と同一性の確認を済ませている。その結果に、固定epochごとのmanifestのSHA-256と、run.jsonの`active_sha256`、`training_contract_sha256`、`split_manifest_sha256`を加え、privateのJSONに記録する。集計は、このprivateのJSONとそのSHA-256（報告に記載した値）を必須の入力とし、各runと固定epochについて、manifestのhashと`metrics.json`のhashがこの記録と一致しなければ停止する。記録にないrunは読まない | 比較CLI（98ファイルの集合に入る）を変える。最終固定の前に入れ、A-CMPを再実行する |
| B | 集計が`verify_run`と同一性の確認を自分で行う（torchが必要になる） | 集計だけ変わる。ただし「別途検証した集合」ではなく、同じ確認の重複になる |

どちらの案でも、ローカルのh5 index集合の一致を同一動画群の証明にはしない。同一性はsplit manifestのhashと、run.jsonの契約のhashによる。来歴（入力のprivate JSONのhash、run・epochごとのmanifestのhash）は、S19-11の報告に示す。**採否の条件には使わない。**

**実装（§196）：**

| 側 | 内容 |
| --- | --- |
| 比較CLI（98ファイルの集合） | `load_run`が、固定epochごとにmanifestのSHA-256と、manifestが記すmetricsのSHA-256を保持する。比較の完了後に`s5_19_verified_runs_DO_NOT_SHARE.json`（schema `stage5_s5_19_verified_runs_v1`）をprivateに書き、そのSHA-256だけを端末に出す。27 runそれぞれに`status`（`verified`／`missing`）、同一性6項目、`run_complete`、`completed_epochs`、固定epochのhashを持つ。採否の規則、共有JSON、既存のprivate JSONは変えない |
| 集計（下書き） | `--verified_runs`と`--verified_runs_sha256`を必須にした。期待hashは比較CLIが出した値を引数で渡し、集計はfileからhashを作って期待値にしない。schema、27 runの過不足、重複key、項目の過不足を検査する。run.jsonの同一性6項目、完了状態、固定epochのmanifestとmetricsのhashが記録と一致しなければ停止する。記録外のrun・epochがあれば停止し、記録で欠落のrun・epochは`missing`に示して0で埋めない |
| 共有と非共有 | 共有JSONに足したのは入力の`verified_runs_sha256`の1値だけ。run・epochごとのhashは集計のprivate fileに置く |

**合成確認（§196）：** 手計算の確認に7 caseを加えた（17→24件）。hashの固定（別hash・不正値・編集後・欠落）、27 runの過不足と重複、別run・別契約・別split、検証後のmanifest・metricsの変更、記録外のrun・epoch・削除・完了状態の変化、記録で欠落の表示、共有と非共有の分離を確かめる。writerの確認に、比較CLIの`verified_runs_record`と実writerで書いた記録を集計に渡す1 caseを加えた（3→4件）。A-CMP-12の`shared_has_no_private`に、実file経路で書かれた記録の項目を加えた（caseの数は67のまま）。

**受入の区分：** 比較CLIの変更は98ファイルの集合とA-CMPに反映する。集計と2本の確認は集合に入れず、下書きのままとする。

## 4. D-14／15：起動・復元の時間とpeak RAM（§195.3でa案を採用、§196で実装）

| 案 | 内容 | 記録の集合への影響 |
| --- | --- | --- |
| **a（推奨）** | 学習CLIの`main`の入口で取った時刻を、`process_start_utc`として`attempt_start`に記録する。`attempt_start`の`utc`との差が、構築・復元の時間になる。`resource_snapshot`に、epoch境界の`VmRSS`に加えて`VmHWM`（processの最大RSS）を記録する | 学習CLIと`runtime.py`を変える。最終固定の前に入れ、V1、4e-4などを再実行する |
| b | S19-9の実行で、launcherの外側から`/usr/bin/time -v -o <file>`で測る（elapsedと最大RSS） | sourceは変えない。値はrunの記録と自動では結び付かず、run単位でしか得られない |

どちらの案でも、測れるのは主processのRSSである。子processがあれば、そのRSSは含まない。epoch境界の`VmRSS`をpeakとは呼ばない。測定値がない状態で、資源の成立を確定しない。

**実装（§196、§195.3の補足条件に合わせて名前と定義を直した）：**

| 記録 | 場所 | 定義 |
| --- | --- | --- |
| `startup.main_entry_utc` | 全`attempt_start`（新規、resume、epoch 1前の再開始、finalize-only） | 学習CLIの`main()`に入った時刻。**OS processの開始時刻ではない**（Pythonの起動とimportを含まない） |
| `startup.main_entry_to_attempt_start_seconds`、`startup.clock` | 同上 | 同じ区間を`time.monotonic`で測った秒数。入力確認、Datasetとmodelの構築、記録の確認、復元などを含む**起動準備時間**で、純粋な構築・復元の時間とは呼ばない |
| `rss_high_water_bytes` | `epoch_complete`の`resources` | `/proc/self/status`の`VmHWM`（kB×1024）。**主processの開始から取得時点までの最大RSS**で、epoch単独のpeakではない。取得できなければNone |
| `process_memory`（`rss_bytes`、`rss_high_water_bytes`） | 全`attempt_end`（完了、epoch境界の停止、資源の保留、技術的失敗） | 同上。完了のattempt_endでは最後のepoch境界より後の処理（finalize）を含む |

- **限界：** `attempt_start`より前に失敗したattemptは、これらを記録しない。子processのRSSは含まない（主processの値だけで全体のRAMの成立を判断しない）。CPUの合成確認で同じprocessが`main`を何度も呼ぶと、`VmHWM`は前の呼出しを含む。合成確認は値の形だけを見る。
- **学習の計算、採否条件、資源の停止条件は変えていない。** 案bについても、`time`の測定対象を確かめずに「子を含まない」とは断定しない（§195.3）。
- **合成確認：** V1の`V-SR-1`の`restart_before_first_epoch`と`finalize_after_*`の各条件に、上の記録の有無と形の項目を加えた（caseの数は229のまま）。

## 5. V0の残監査範囲

並行作業報告§1.3で読んでいない範囲は次のとおり。

- `evaluation_records.py`、`errors.py`の全体
- `infer_stage5_s5_19.py`、`train_stage5_s5_19.sh`の全体
- `evaluate_stage5_geometry.py`の`diagnose-s519`、`stage5/geometry/*`
- V1・V2のcase本体
- Policy §1〜2・§7.3、検証仕様の残りの節

**案：** 本チャットでこれらをPolicy・検証仕様と静的に照合し、差異の一覧を監査の材料として提出する（並行作業報告§2と同じ形式）。差異がないことの証明にはしない。修正は一覧の監査の後に行う。

**§195.3：** 着手を承認。対象・Policy／検証仕様との対応・確認結果・未確認部分を一覧で提出する。承認で未読範囲を監査済みにはしない。新たな挙動修正は一覧の判断の後に行う。**§196の時点で未着手。§201で第1版を提出した：**[V0残範囲の静的照合](stage5_s5_19_v0_static_review.md)（差異R5-1〜5、未確認の範囲は同§6）。

## 6. 順序と承認

1. (1)の確認の実行（開発時。実データなし）。**済（§194、§195で受入）。**
2. 本計画の監査。(3)と(4)の案の選択。**済（§195：A案、a案）。**
3. (2)〜(4)の実装と、開発時の合成確認。**済（§196、§197）。§198で受入。** 受入はP1/P2の既定実path、実データの内容、実学習の時間・RAMの成立を含まない。 (5)の静的照合は続けて行う。
4. 全体の残項目の解消の後、別commitで最終revisionとhash集合を固定する。 **済（`75b794d`、§212で証跡）。**

P1/P2の実読取り、正式なS19-6、GPU実行、正式学習は、それぞれ別の承認とする。

## 7. (2)〜(4)の開発時の確認（§196）

98ファイルのうち5ファイルのhashが変わった（`compare_stage5_s5_19_runs.py`、`train_stage5_s5_19.py`、`stage5/s519/runtime.py`、`checks/dummy/s5_19_acmp_cases_cli.py`、`checks/dummy/s5_19_v1_cases_train.py`）。学習CLIと`runtime.py`はV1、V2、A-CMP、V3、4e-4の記録に入るので、§191の開発時のrunは現在のsourceと一致しなくなった。次を実機で実行する。正式なS19-6ではない。実データ、GPU、学習は使わない。V2はGPUを使い未承認なので実行しない。

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_261107_s196
P=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
sha256sum -c ../docs/stage5/s5-19/stage5_s5_19_v0_source_candidate.sha256 > ${L}_sources.log 2>&1; echo "exit=$?" | tee -a ${L}_sources.log
CUDA_VISIBLE_DEVICES="" ${P} checks/dummy/check_dummy_s5_19_git_state.py 2>&1 | tee ${L}_git_state.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" | tee -a ${L}_git_state.log
bash checks/dummy/check_dummy_s5_19_regression.sh 2>&1 | tee ${L}_regression.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" | tee -a ${L}_regression.log
bash checks/dummy/check_dummy_s5_19_acmp.sh 2>&1 | tee ${L}_acmp.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" | tee -a ${L}_acmp.log
bash checks/dummy/check_dummy_s5_19_4e4_selftests.sh 2>&1 | tee ${L}_cpu_4e4.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" | tee -a ${L}_cpu_4e4.log
bash checks/dummy/check_dummy_s5_19_v1.sh 2>&1 | tee ${L}_v1.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" | tee -a ${L}_v1.log
{ CUDA_VISIBLE_DEVICES="" ${P} checks/dummy/check_dummy_s5_19_window_disagreement.py; echo "window exit=$?"
  CUDA_VISIBLE_DEVICES="" ${P} checks/dummy/check_dummy_s5_19_window_disagreement_writer.py; echo "writer exit=$?"
  CUDA_VISIBLE_DEVICES="" ${P} checks/dummy/check_dummy_s5_19_prepare.py; echo "prepare exit=$?"; } 2>&1 | tee ${L}_drafts.log
```

**結果（§197）：** source照合98件OK、`git_state` 17、回帰10、A-CMP 67（`20261107T140610Z`）、4e-4 386（`20261107T140627Z`）、V1 229（`20261107T140823Z`）、下書きwindow 24・writer 4・prepare 21がすべてpassし、記録したsource hashはすべて現在と一致した。

期待する件数：A-CMPは67 case、4e-4は386 case、V1は229 case（いずれも件数は変わらず、確認項目が増えた）、下書きはwindow 24、writer 4、prepare 21。失敗は報告し、期待値は緩めない。
