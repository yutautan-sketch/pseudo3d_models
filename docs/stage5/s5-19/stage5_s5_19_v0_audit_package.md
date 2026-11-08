# S5-19 S19-5（V0）監査資料

| 項目 | 内容 |
| --- | --- |
| 作成日 | 2026-11-06 JST |
| 版 | 18（§210の回答：V0静的監査通過／最終固定作業待ち。§211） |
| 担当 | S5-19実装チャットが整理し、総括管理チャットが全体差分を監査する |
| 根拠 | 報告書§181（V0-1〜5の回答）、§179.4、検証仕様§4（V0＝静的、Policyと照合）、Policy §7.5.1、管理書§5 |
| 状態 | **V0静的監査通過／最終固定作業待ち（報告書§210）。sourceは未固定のcandidate。** V0-2、J-3、J-4、V0-R1〜6、残事項(1)〜(5)、R5-1・R5-6、下書き6ファイルは受入（§189、§192、§195、§198、§205、§207、§210。下書きと(2)〜(4)は合成入力と確認した経路の範囲）。S19-5の完了は、別commitでの固定の証跡の確認の後。正式検証（S19-6以降）は未実行 |

本資料はV0の完了を示さない。部分監査をV0に代えない（§179.4）。集計はリポジトリから機械的に取得した。**以下の整合確認はいずれも静的なもので、検証の実行ではない。**

## 0. 要約

| 項目 | 状況 |
| --- | --- |
| 期待ID | 43 ID（V1 30 ID・229 case、V2 19 ID・122 case、V3 2 ID・4 case）、別管理のA-CMP 12 ID・67 case。catalog SHA-256 `cf1da5ceed57af950bd3f1d60f6335449a02a07e511a1aafbd22d988af9d0b1a`。検証仕様のID集合と一致 |
| 実装の登録 | V1・V2の全IDにcase実装がある（`@case`の静的照合）。V3はcheck_stage5_s5_19_v3、A-CMPは12 IDとも実装済み（§179の照合） |
| 構文 | `stage5/s519/`、学習・推論・評価・比較CLI、`*s5_19*`の全Python：`py_compile`成功。`*s5_19*`の全shell：`bash -n`成功。`git diff --check`問題なし |
| source固定 | 保存commit `2e47da7`の後にV0-2を修正した。**最終固定は全体監査の後の別commitである**（§181）。`2e47da7`は実行承認でも最終固定でもない |
| 判断事項 | §7のV0-1〜5は§181で回答済み。V0-R1〜6は§189・§192・§195で受入。残事項(1)〜(5)は§195・§198・§207・§210で受入（[V0残事項の計画](stage5_s5_19_v0_remaining_plan.md)、[静的照合](stage5_s5_19_v0_static_review.md)）。残る作業は§9の固定と、§8の後続の確認 |

## 1. 監査対象の状態

| 項目 | 内容 |
| --- | --- |
| 保存commit | `2e47da7`（S19-4受入までの現状保存。V0修正前の基点） |
| S19-0の基準 | `69a23192febd79e35bbdee4e24d0810f79794a18` |
| 作業ツリー | `2e47da7`にV0-2の修正と文書の更新を加えたもので、未コミット |
| 候補のsource | [stage5_s5_19_v0_source_candidate.sha256](stage5_s5_19_v0_source_candidate.sha256)（98ファイル、`Stage5`で`sha256sum -c`）。**現在の作業ツリーの値で、固定ではない** |

開発時の検証（§6）は未コミットの作業ツリーで実行した。対象sourceはSHA-256で特定できる。commitはファイルhash確認の代替ではなく、未コミットだったことは既にhashで特定された開発時結果を無効にしない（§181.3）。

### 1.1 外部依存

**`Stage5/external/`は`Stage5/.gitignore`で除外され、独自の`.git`を持つ。リポジトリのcommitはbackboneのコードを固定しない。** ファイルhashで記録するのは`pointnext.py`、`build.py`、`base_seg.py`の3ファイルだけで、`external/`の残りはrevisionの記録と対応させる。

| 対象 | 今回の読取り（`git`の読取りのみ） | 基準（管理書§3、引継ぎ） |
| --- | --- | --- |
| PointNeXt | `b7ec10fd8b9acdb1c3b18e557f0d3465eb919164` | 一致 |
| OpenPoints | `c237b59d1f6ca65d66bb53abed19434a2aa09eee`、変更なし | 一致 |
| PointNeXtのpointer | `openpoints`は` M`（recorded pointerと異なる）。`db31e0d^{tree}`と`HEAD^{tree}`はともに`42834d4120c6bd7ba8d767651cbd83acc92af9d8`で、差分は空 | **一致。** 差はpointerだけで、ファイルの内容は基準と同じ |
| PointNeXtの未追跡 | `openpoints_failed_submodule/`、`weight/` | importの経路に入らない（Pythonファイルなし、参照は過去のscriptだけ。並行作業報告§3.3） |
| native拡張 | `pointnet2_batch_cuda`（FPSとball query）。`build/`は`.gitignore`で除外 | **hashでもrevisionでも固定されない。実機の読込み先は未確認**（D-01） |

確認コマンドと記録の対象は並行作業報告§3.4のとおりで、`git --no-optional-locks`を使う（`git status`が`.git`のmtimeを変えるため。D-17）。対象はrevision 2つ、`openpoints`の解決先、native拡張のpathとSHA-256である。自動照合は実装せず（§181.3）、**S19-6以降の各段階の前に実機で確認し記録する（J-1、ユーザー採用）。** 本節の値はこのworkspaceの読取りで、実機のものとは確認していない。

## 2. 変更一覧（基準との差、`Stage5`）

基準から、既存の変更3、新規53（commit済み・未コミットの追跡分を含む）、未追跡22である。

| 区分 | ファイル | 内容 |
| --- | --- | --- |
| 既存の変更（3件のみ） | `evaluate_stage5_geometry.py` | `diagnose-s519`の追加 |
| | `stage5/evaluation/shared_schema.py` | `s5_19_geometry_spec`の追加 |
| | `stage5/models/model_factory.py` | S5-19 checkpointを旧経路で読むことの拒否 |
| 本番（新規） | `stage5/s519/`の21ファイル | §3 |
| | `train_stage5_s5_19.py`・`.sh`、`infer_stage5_s5_19.py`、`compare_stage5_s5_19_runs.py` | 学習、推論、比較の入口 |
| 検証（正式手順で使う） | `checks/dummy/check_dummy_s5_19_v1.py`・`.sh`、`s5_19_v1_*`、`check_dummy_s5_19_v2.py`・`.sh`、`s5_19_v2_cases_*`、`s5_19_v2_fixtures.py`、`s5_19_v2_g_path.py`、`s5_19_v2_reference_backward.py`、`check_dummy_s5_19_acmp.py`・`.sh`、`s5_19_acmp_*`、`s5_19_verify_common.py`、`check_dummy_s5_19_selftest.py`・`.sh`、`check_dummy_s5_19_v2_g_selftest.py`、`check_dummy_s5_19_regression.sh` | V1、V2、A-CMP、回帰 |
| 実データ段階（未実行） | `checks/real_h5/check_stage5_s5_19_inputs.py`・`.sh`、`check_stage5_s5_19_v3.py`・`.sh`、`s5_19_real_common.py`、`s5_19_real_pins.json`（未承認・値は空） | E4、V3 |
| 自己検査 | `check_dummy_s5_19_input_check.py`、`check_dummy_s5_19_v3_selftest.py`、`s5_19_real_read_guard.py`、`check_dummy_s5_19_4e4_selftests.sh` | S19-6で独立の結果として実行（V0-3） |
| 履歴・診断（正式手順で使わない） | `check_dummy_s5_19_r3_video_memory.*`、`s5_19_r3_harness_modules.py`、`check_dummy_s5_19_v2_design_measure.*`、`_determinism_check.*`、`_discrimination.*`、`_layer_isolation.*`、`_noise_diag.*`、`_reference_check.*`、`_s3_w2_probe.*`、`check_dummy_s5_19_port_2a.py`・`2b.py`、`checks/real_h5/check_stage5_s5_19_runtime_record.*`、`check_stage5_s5_19_video_scale.*` | 過去の判断の証拠。`video_scale.py`だけはE2が関数を使うのでV3のsourceに含まれる |

## 3. Policyとの対応

| 実装（`stage5/s519/`） | Policy | 内容 |
| --- | --- | --- |
| `rng.py` | §7.2.3 | 派生seed |
| `video_data.py` | §3.5 | 動画index、sampler、window collate |
| `adapter.py` | §4.1、§7.1 | 既存backboneとの接続、小windowの停止 |
| `context.py` | §4、§5.1、§7.2.2、§7.2.3 | tokenizer、fusion |
| `presets.py`、`config.py`、`model.py` | §2.1、§3.2、§4.1、§5.1、§5.5、§5.6、§7.2.1、§7.5.2 | 9 preset、有効Config、構造・学習契約のhash |
| `init.py` | §3.6、§7.2.3 | 初期化 |
| `state.py` | §3.6、§7.2.1、§7.2.4、§7.2.5 | 初期artifact、checkpoint、resumeの契約 |
| `loss.py`、`trainer.py` | §3.1、§3.4 | 動画loss、更新 |
| `inference.py`、`evaluation.py`、`evaluation_records.py`、`records.py` | §6.1、§6.2、§6.5、§7.2.4 | 推論、集約、評価記録 |
| `run_state.py`、`runtime.py` | §6.3、§7.2.5、§7.4.3 | 保存、manifest、resume、資源の停止 |
| `comparison.py`、`compare_stage5_s5_19_runs.py` | §6.3〜6.6（K1の追記を含む） | 改善・非悪化、退化、選択 |
| `input_check.py` | 報告書§31.3、§33.3、§157、§161、§163、§165 | 正式入口の入力確認。Policyの条項はない |
| `errors.py` | 各節 | 固定の停止コード |

上の表は入口であり、対応を尽くしていない（D-19）。特に次の対応を補う：`context.py`の§5.4、`loss.py`・`trainer.py`の§3.2、§3.5、I-6、`video_data.py`のI-5、§6.1。**未監査の範囲は並行作業報告§1.3、§13のとおりで、この資料でも解消していない。**

### 43 IDと実装（`vc`のcatalogと報告書§4.2から生成）

| ID | 段階とcase数 | 対象（§4.2） | fixture（§4.2） | case実装 |
| --- | --- | --- | --- | --- |
| V-CFG-1 | V1 9 | presets・config（S19-3） | FX-CFG | v1_cases_model |
| V-CFG-2 | V1 10 | presets・config（S19-3） | FX-CFG | v1_cases_model |
| V-KEY-1 | V1 9 | model・context（S19-2/3） | 実PointNeXtのCPU構築（forwardなし） | v1_cases_model |
| V-KEY-2 | V1 10 V3 1 | state（S19-3） | FX-ART（V1）、FX-REAL（V3） | v1_cases_model check_stage5_s5_19_v3 |
| V-INIT-1a | V1 3 | init（S19-3） | FX-ART | v1_cases_model |
| V-INIT-1b | V1 3 | init・state（S19-3） | FX-ART | v1_cases_model |
| V-INIT-1c | V1 1 | init（S19-3） | FX-ART | v1_cases_model |
| V-INIT-2 | V1 3 | init（S19-3） | FX-ART | v1_cases_model |
| V-INIT-3 | V1 8 | init（S19-3） | テスト側生成器 | v1_cases_model |
| V-INIT-4 | V2 8 | model・adapter（S19-2/3） | FX-GPU-S | v2_cases_model |
| V-ADP-1 | V2 1 | adapter・model（S19-1） | FX-GPU-S | v2_cases_model |
| V-ADP-2 | V1 4 V2 8 | adapter（S19-1/2） | FX-STUB（V1、shape）、FX-GPU-S（V2） | v1_cases_model v2_cases_model |
| V-ADP-3 | V2 4 | adapter（S19-1/2） | FX-NEG-LIST | v2_cases_model |
| V-ADP-4 | V1 18 V2 9 | adapter（S19-1） | FX-STUB（停止）、FX-GPU-S（768） | v1_cases_model v2_cases_model |
| V-ADP-5 | V2 2 | adapter・model（S19-2） | FX-NEG-SRC | v2_cases_model |
| V-GRAD-1 | V2 8 | model（S19-2/3） | FX-GPU-S | v2_cases_model |
| V-GRAD-2 | V2 8 | model（S19-2/3） | FX-GPU-S（M≥2、非対称） | v2_cases_model |
| V-GRAD-3 | V2 2 | model（S19-2） | FX-GPU-S | v2_cases_model |
| V-GRAD-4 | V2 9 | model（S19-1〜3） | FX-GPU-S | v2_cases_model |
| V-GRAD-5 | V1 5 V2 1 | 比較器・trainer（S19-4） | FX-STUB、FX-GPU-S | v1_cases_model v2_cases_model |
| V-VID-1 | V1 9 V2 9 | model・trainer（S19-2〜4） | FX-STUB（V1）、FX-GPU-S（V2） | v1_cases_model v2_cases_model |
| V-VID-2 | V1 10 | video_data・model・trainer | FX-H5 | v1_cases_model |
| V-VID-3 | V1 8 V2 8 | model（S19-2/3） | FX-STUB、FX-GPU-S | v1_cases_model v2_cases_model |
| V-VID-4 | V1 9 V2 9 | adapter・model | FX-STUB、FX-GPU-S | v1_cases_model v2_cases_model |
| V-VID-5 | V1 3 | video_data（S19-1） | FX-H5 | v1_cases_model |
| V-LOSS-1 | V1 3 | loss・trainer（S19-4） | FX-STUB（float64） | v1_cases_train |
| V-LOSS-2 | V1 10 | trainer（S19-4） | FX-STUB、FX-H5 | v1_cases_train |
| V-LOSS-3 | V1 4 | loss（S19-4） | FX-H5 | v1_cases_train |
| V-LOSS-4 | V1 2 | trainer（S19-4） | FX-STUB | v1_cases_train |
| V-SMP-1 | V1 3 | video_data・rng（S19-1） | FX-H5 | v1_cases_train |
| V-SMP-2 | V1 1 | video_data（S19-1） | FX-H5 | v1_cases_train |
| V-SR-1 | V1 7 | state・trainer（S19-3/4） | FX-STUB、FX-H5 | v1_cases_train |
| V-SR-2 | V2 9 | state・trainer | FX-GPU-S | v2_cases_run |
| V-SR-3 | V1 31 | state（S19-3/4） | FX-STUB | v1_cases_train |
| V-INF-1 | V2 1 | inference・evaluation（S19-4） | FX-GPU-S | v2_cases_run |
| V-INF-2 | V3 3 | inference（S19-4） | FX-REAL | check_stage5_s5_19_v3 |
| V-INF-3 | V1 11 V2 8 | inference・state（S19-4） | FX-STUB（V1）、FX-GPU-S（V2） | v1_cases_eval v2_cases_run |
| V-INF-4 | V1 19 | evaluation（S19-4） | FX-EVAL | v1_cases_eval |
| V-INF-5 | V1 3 | evaluation（S19-4） | FX-EVAL | v1_cases_eval |
| V-CAP-1 | V2 9 | model・trainer | FX-GPU-L | v2_cases_run |
| V-CAP-2 | V2 9 | trainer | FX-GPU-L | v2_cases_run |
| V-PROV-1 | V1 3 | config・state・trainer | FX-STUB、FX-H5 | v1_cases_train |
| V-STOP-1 | V1 10 | 全module | FX-CFG、FX-ART、FX-STUB | v1_cases_eval |

§4.2との差は1件だけで、`V-CAP-2`は§4.2では「V2（V3任意）」、catalogではV2のみである（V0-5の回答で確定）。A-CMP-1〜12は[4e-5計画](stage5_s5_19_4e_5_plan.md)§5に全67 caseの期待結果がある。

## 4. fixture

| fixture | 内容 | 使う段階 |
| --- | --- | --- |
| FX-STUB | CPU stub backbone（`s5_19_v1_fixtures.py`）。S19-6のCPU検査だけで使い、V2では導入されていないことを確認する | V1、A-CMP-12、自己検査 |
| FX-CFG、FX-ART、FX-H5ほか | 報告書§4.1〜4.2の定義。実装は`s5_19_v1_fixtures.py`、`s5_19_v2_fixtures.py` | V1、V2 |
| 手計算の表 | `s5_19_acmp_fixtures.py`（stdlibのみ、期待値は数値で記述） | A-CMP-1〜11 |
| 合成の世界 | `check_dummy_geometry_cli_guard.World`、`SyntheticRun`（入力、契約、artifactの置換） | A-CMP-12、V1 |
| FX-REAL | 実データ。**未実行で未承認** | V3 |

## 5. 出力形式（固定の対象）

| 出力 | schema | 場所 |
| --- | --- | --- |
| 検証の結果行、要約 | `s5_19_verify_result_v1`、`s5_19_verify_summary_v1` | `results.jsonl`、`invocations.jsonl`、`summary.json`（`.tmp/s5_19_verify/<段階>_runs/<UTC>/`） |
| V2のG記録 | `s5_19_g_target_v1` | `g_records.jsonl`、`g_invocations.jsonl` |
| 学習run | `s519-run-v1`、`s519-epoch-manifest-v1`、`s519-state-v1` | `<root>/<logical_run_id>/`（`run.json`、`ledger.jsonl`、`epochs/`、`manifests/`、`pointers/`、`retention.jsonl`、`aux_best.json`） |
| 評価 | `stage5_s5_19_evaluation_provenance_v1` | `epochs/epoch_XXXX/evaluation/` |
| 比較 | `stage5_s5_19_comparison_v1`（共有）、`s5_19_comparison_DO_NOT_SHARE.json`（private） | 比較CLIの引数 |
| 入力確認 | `s5_19_input_check_record_v1`（private）、`s5_19_input_check_summary_v1`（共有） | 領域A、`.tmp/s5_19_verify/input_check/<UTC>/` |
| V3 | `s5_19_v3_gate_v1`、`s5_19_v3_selection_v1`（共有）、`s5_19_r4_selection_v1`（private）、`s5_19_real_failure_v1` | 領域A、`.tmp/s5_19_verify/v3_runs/<UTC>/` |
| pins | `s5_19_real_pins_v1` | `checks/real_h5/s5_19_real_pins.json` |

判定の扱い：`fail`、`error`、`inconclusive`、`needs_review`、`not_run`をpassに含めない。`collection_complete`と`all_required_pass`を分ける。終了codeは0、4、2。`all_required_pass=true`は受入ではない。

## 6. 実行済みのrunと対象source

**どれもS19-6〜8の正式な検証ではない。** 記録されたsourceは変更しない。

「現在のsourceとの差」の列は、各行の結果の節の**確認時点**のものである。現行source（§209時点）との対応は、本節末尾の表による。

| run | 内容 | 結果 | 確認時点のsourceとの差 |
| --- | --- | --- | --- |
| V1 `20261105T135745Z` | 229 case | 全pass（§153） | 50ファイル中10が変更 |
| V2 `20261105T141026Z` | 122 case | 全pass、H4 54行は原因未確定で留保（§155） | 61ファイル中12が変更 |
| 回帰 `20261105T135859Z` | 10件 | 全exit 0 | 記録にhashがない。4e-4・4e-5の変更の前の実行 |
| 4e-4 `20261106T061522Z` | 306 case | 全pass（§168） | 検査本体の差あり（合成caseの追加） |
| A-CMP `20261106T072516Z` | 自己検査128、67 case | 全pass（§179） | 62ファイル中9が変更（V0-2、J-3、J-4、V0-R1〜3の修正）：`checks/dummy/check_dummy_s5_19_acmp.py`, `checks/dummy/check_dummy_s5_19_selftest.py`, `checks/dummy/check_dummy_s5_19_v1.py`, `checks/dummy/s5_19_acmp_cases.py`, `checks/dummy/s5_19_acmp_cases_cli.py`, `checks/dummy/s5_19_verify_common.py`, `compare_stage5_s5_19_runs.py`, `stage5/s519/comparison.py`, `train_stage5_s5_19.py` |
| 4e-4 `20261106T072533Z` | 385 case | 全pass（§179） | 16ファイル中4が変更：`train_stage5_s5_19.py`, `checks/real_h5/check_stage5_s5_19_v3.py`, `checks/dummy/check_dummy_s5_19_v3_selftest.py`, `checks/dummy/check_dummy_s5_19_4e4_selftests.sh` |
| A-CMP `20261106T155957Z` | selftest、67 case | 全pass（§187）。V0-R1〜3の修正後 | 75ファイルすべて一致 |
| 4e-4 `20261106T160014Z` | 386 case | 全pass（§187）。V0-R1〜3の修正後 | 93ファイル中1が変更：`checks/dummy/s5_19_v1_cases_train.py`（V1のcaseで、この検査では実行しない） |
| V1 `20261106T160210Z` | 229 case | 226 pass、3 fail（§187）。確認の期待値の誤りで、`20261106T201522Z`に置き換わる。記録は保持する | 74ファイル中1が変更：`checks/dummy/s5_19_v1_cases_train.py` |
| V1 `20261106T201522Z` | selftest、229 case | **全pass（§188）。** V0-R1〜3と確認の修正の後 | 74ファイルすべて一致 |
| 回帰 `20261107T100423Z` | 10件 | 全exit 0（§191） | 記録にhashはない。実行前の`sha256sum -c`で98ファイルすべて一致 |
| `git_state`の確認 | 17件 | 全pass（§191） | 結果の4ファイルのhashが現在と一致 |
| A-CMP `20261107T100504Z` | selftest、67 case | 全pass（§191）。V0-R4、V0-R5の修正後 | 75ファイルすべて一致 |
| 4e-4 `20261107T100521Z` | 386 case | 全pass（§191） | 93ファイルすべて一致 |
| V1 `20261107T100717Z` | selftest、229 case | 全pass（§191） | 74ファイルすべて一致 |

**§196の変更：** `compare_stage5_s5_19_runs.py`、`train_stage5_s5_19.py`、`stage5/s519/runtime.py`、`checks/dummy/s5_19_acmp_cases_cli.py`、`checks/dummy/s5_19_v1_cases_train.py`のhashが変わった。§191の`git_state`、A-CMP、4e-4、V1の記録は現在のsourceと一致しない。受入は当時のsourceに対して維持し、修正後の合格の代わりにしない。再確認の結果は次の表のとおり（§197）。

| run | 内容 | 結果 | 確認時点（§197）のsourceとの差 |
| --- | --- | --- | --- |
| 回帰（§197） | 10件 | 全exit 0 | 記録にhashはない。実行前の`sha256sum -c`で98ファイルすべて一致 |
| `git_state`の確認（§197） | 17件 | 全pass | 結果の4ファイルのhashが現在と一致 |
| A-CMP `20261107T140610Z` | selftest、67 case | 全pass（§197） | 75ファイルすべて一致 |
| 4e-4 `20261107T140627Z` | 386 case | 全pass（§197） | 93ファイルすべて一致 |
| V1 `20261107T140823Z` | selftest、229 case | 全pass（§197） | 74ファイルすべて一致 |

差の中身はsource一覧の定義、`vc.summarize`の`missing`の拒否、自己検査のcaseの追加、J-3（C2対C1の優先順）、J-4（27 run間の一致の確認とコードの件数）、V0-R3（学習CLIの`attempt_start`の`changed_settings`）である。**比較ロジック、比較CLI、学習CLIの来歴の記録は変わった。学習の計算と推論の本体は変更していない。** 開発時の結果の受入は当時のsourceに対して維持し、修正後の合格の代わりにしない。

**現行source（§209時点）との対応：**

| run | 結果 | 現行sourceとの対応 |
| --- | --- | --- |
| A-CMP `20261108T114603Z` | 67件全pass（§204） | 75ファイルすべて一致 |
| 4e-4 `20261108T114622Z` | 388件全pass（§204） | 93ファイル中1が変更：`checks/dummy/s5_19_v1_cases_model.py`（§208のR5-6。V1のcaseで、この検査では実行しない） |
| V1 `20261108T121609Z` | 229件全pass（§209） | 74ファイルすべて一致 |
| `git_state`の確認（§197） | 17件全pass | 結果の4ファイルのhashが現行と一致（§196以降は変更なし） |
| 回帰（§197） | 10件全exit 0 | 記録にhashはない。§197の直前の照合による対応で、その後に変わったファイルとの関係は正式S19-6で確かめる |
| V2 `20261105T141026Z` | 122件全pass、H4の留保（§155） | 現行sourceとは一致しない。S19-7で現行sourceに対して確かめる |

いずれもsource固定の前の開発時の証拠で、正式S19-6の合格ではない（§210.1）。

**未実行：** V3、E4、P1/P2、正式学習。旧run（初回V2の15 inconclusive、旧S3のW2不成立、D案全体の未成立）は履歴として維持する。

## 7. V0-1〜5の回答と反映（§181）

| ID | 回答 | 反映 |
| --- | --- | --- |
| V0-1 | 最終固定は指摘の解消後。現状保存のcommitは先に行ってよい | 保存commit `2e47da7`。最終revisionとhash集合は全体監査の後の別commitで固定する。候補はcandidateのまま。commit自身のSHAはそのcommitに書かず、次の記録に書く |
| V0-2 | source記録の補強を採用 | §7.1 |
| V0-3 | **S19-6の正式順序は selftest→A-CMP→4e-4自己検査→V1→回帰** | 4e-4自己検査は43 IDやA-CMPの67 caseへ混ぜず、独立の結果として管理する。CLI・E4の直前に毎回走らせるgateは加えない。S19-6の受入で対象source、自己検査の結果、全case、終了codeを照合する |
| V0-4 | 履歴・診断scriptは保存し、再実行しない | 現行fixtureで過去と同じ結果を再現できるとは説明しない。証拠は過去のrunと記録されたsourceである。**現役の依存は履歴に含めない：** E2が使う`check_stage5_s5_19_video_scale.py`、V2の`s5_19_v2_reference_backward.py`はsource固定と監査の対象である |
| V0-5 | V-CAP-2をV3へ追加しない | catalogのV2 9 caseを維持し、V3はV-KEY-2の1 caseとV-INF-2の3 caseのまま。**任意枠は今回選ばない。** V2の合成の容量・時間の測定を、実データの所要時間や資源の保証へ一般化しない |

### 7.1 V0-2の修正

V1の`CODE_FILES`を1か所の正とし、V2、A-CMP、V3はこれを継承する。

| 記録 | 変更前 | 変更後 | 変更 |
| --- | --- | --- | --- |
| V1 | 52 | 74 | `CODE_FILES`へ22件を追加（指摘8件と段階間の漏れ。`external/`の`build.py`、`base_seg.py`を含む） |
| V2 | 63 | 82 | 独自の追加3件を廃止し、V1を継承 |
| A-CMP | 62 | 75 | `CLI_FILES`を廃止し、V1を継承 |
| V3 | 30 | 89 | 手書きの一覧を、自身のファイル＋V2の全一覧（`stage5/s519/*.py`全部を含む）へ変更 |
| 4e-4（`sources.txt`） | 16 | 93 | V3の一覧＋自己検査だけが使う4件。launcherがV3の定義から生成する |

**`missing`の拒否：** `vc.summarize`は、記録に`missing`があれば`sources_missing:<件数>`を問題として収集不完全にする（V1、V2、A-CMP、V3に共通）。V3は実データを開く前のgateでも拒否する（`sources_present`）。合成case：`R:summary_refuses_a_missing_source`、`parent:a_listed_source_missing_opens_nothing`。現在の候補に`missing`はない。

**確認した範囲：** Python ASTによる、リポジトリ内で解決できるimportの推移的な走査（関数内のimportを含む）。修正後、V1、V2、V3の記録の外に出るファイルはない。A-CMPの外に`s5_19_v1_cases_*`が残るが、`v1.registry()`の中だけのimportで、A-CMPは呼ばない。

**確認していない範囲：** 動的なimport、データファイル、インストール済みパッケージ。`openpoints.*`の内部は並行作業でASTで走査した（到達62／187 module、ファイルhashの対象は3ファイルで、残り59はrevisionに依存。並行作業報告§3）。native拡張の実体は§1.1のとおり未確認である。**V3のgateがV1・V2のsourceを再確認しても、一覧の外の変更を検出する保証はない。**

## 8. 後続の残作業（§179.4、§181.3）

「以後コード変更なし」とは宣言しない。追加や変更のたびに、記録の集合との交差と影響を確認する。**新規ファイルなら常に無影響とは判断しない。**

| 残作業 | 時点 | 固定sourceとの関係 |
| --- | --- | --- |
| P1/P2の準備script | 準備読取りの実行承認前 | **§198で実装・合成検証の範囲を受入。** launcherの実shell＋stub、合成Configの親`main`と実processの子、実契約解決・合成checkpoint読込みを確認（§197）。既定Configの実path経路、実manifest・checkpointの内容は未確認で、受入はP1/P2の実読取りの承認に代わらない。98ファイルの集合には入らない |
| `s5_19_real_pins.json`の記入 | V1・V2の受入後、P1/P2の後 | V3と4e-4の記録、`input_check`の記録に含まれる。V1、V2、A-CMPには含まれない |
| E4の上限 | 実E4の前 | 起動引数である |
| window不一致の集計 | S19-11 | **§198でA案の実装・合成検証を受入。** 比較CLIの検証記録（private）と事前固定のhashを必須入力にする。運用では比較・集計中に対象runを更新せず、期待hashは検証記録から事前に固定する。証跡は対象固定epochの検証済みsnapshotで、全checkpointや非対象epochの再監査ではない。集計は98ファイルの集合に入らず、比較CLIの変更は入る。採否条件へ追加しない。退化の開始時点、補助bestなどの集計scriptは未作成（J-12） |
| J-3、J-4、D-12 | V0の修正 | **§185で方針、§189で修正を受入。** J-3の改定で、§37・§38の回答のうち、数値条件が成立し失敗と未定義が別のepochに共存する場合の優先順が変わる。開発時のA-CMPでpass（§187、§191）。正式検証は未実行 |

| V0-R3（D-04） | V0の修正 | **§189で受入。** `attempt_start`に`changed_settings`を記録する。finalize-onlyの拒否の確認はV0-R4で直し、§192で受入。開発時のV1でpass（§191）。正式検証は未実行 |
| V0-R5（`git_state`） | V0の修正 | **§192で受入。** status取得の失敗を`dirty=None`とし、geometry側は共通関数に委譲した。旧記録の`False`は失敗と区別できない。J-2では不明を開始条件の充足と認めない。`check_dummy_s5_19_git_state.py`は98ファイルの集合に入らない独立の開発用検査 |
| 外部依存の記録（D-01、D-07、J-1） | 各正式段階の前 | 手動で記録する。revisionだけで実機の未コミット変更やビルド成果物を保証しない。未追跡ディレクトリは実import先との関係で扱う |
| 正式段階の開始条件（D-08、D-09、J-2） | 各正式段階の前 | commit済み、本体cleanの証跡をrunに対応付ける。V3への自動dirty gateは今回追加しない |
| 退化の開始時点、補助bestの表（D-05、D-06、J-12） | S19-11 | 集計で対応し、比較CLIの採否条件は変えない |
| 起動・復元の時間、peak RAM（D-14、D-15） | S19-9の予算確認の前 | **§198でa案の測定方法と実装を受入。** `main()`入口のUTCとmonotonicの起動準備時間、主processの`VmHWM`（epoch_completeとattempt_end）。V1の確認は値の形と記録経路で、実学習の時間・RAM上限の成立ではない。主process累積peak、同一processの過去呼出しを含む、子processを含まない、attempt開始前の失敗は未記録、の限界を維持する |
| LRの記録（D-13） | 対応なし | 固定LRの契約と`check_optimizer`から説明する。epochごとの実測ログがあるようには表現しない |

**単位（D-16）：** 容量はGiB（2^30 bytes）で統一する。§154.7の4.30〜9.02は**GB**（10^9 bytes）で、換算すると9.02 GB ≒ 8.40 GiBである。報告書の過去の節は書き換えない。

### 8.1 最終固定に含める範囲と、後続の独立確認の範囲（§185.5）

| 区分 | 対象 | 条件 |
| --- | --- | --- |
| 最終固定に含める | 付録の98ファイル（V0-R1〜6、残事項(3)・(4)、R5-1、R5-6の修正を含む） | §210で静的監査通過。固定は別commitで、revisionと98ファイルのhash一覧、fixture・期待ID・出力形式を対応させる |
| 含めない、後続の独立確認 | P1/P2の準備script（`check_stage5_s5_19_prepare.py`、`.sh`、`check_dummy_s5_19_prepare.py`） | **§198で実装・合成検証の範囲を受入。** 受入だけで98ファイルの集合に自動では加えない。P1/P2の実読取りは別の承認で、下書きの合格で置き換えない |
| 含めない、後続の独立確認 | window不一致の集計（`summarize_stage5_s5_19_window_disagreement.py`、`check_dummy_s5_19_window_disagreement.py`、`..._writer.py`） | **§198で実装・合成検証の範囲を受入。** 受入だけで98ファイルの集合に自動では加えない。実結果への適用はS19-11。来歴はS19-11の報告で示し、ローカルh5 index集合の一致を同一動画群の証明にしない |

`.tmp/log_261106_parallel_selfchecks.log`の36 passは開発時の証拠として保持する。実行時のsource hashがないので、現在の下書きの合格とは扱わない。

## 9. V0の後の手順

1. 更新差分とsource集合の監査、全体静的監査の残指摘の解消。**済（§210：V0静的監査通過）。**
2. 別commitで最終revisionとhash集合を固定する（`.sha256`を再生成する。固定は、revision、path集合、hash、fixture・期待ID・出力形式を対応させる）。下書き6ファイル、補助検査、文書も履歴として同じcommitに保存してよいが、受入だけを理由に98ファイルの集合へ加えない。**commitは管理チャットとユーザーの手順で行う（§210.5）。** commitの後に、固定revision、候補一覧の全件一致、本体のclean状態、固定対象と後続対象の区分を報告する。外部依存はJ-1の記録で正式段階の前に対応付ける。
3. S19-6（selftest→A-CMP→4e-4自己検査→V1→回帰）、S19-7、準備読取りとpinsの固定、S19-8。それぞれ別の承認で行う。**正式な各段階はcommit済みでdirtyでない状態で始め、`git_dirty`を受入で確認し（J-2）、§1.1の外部依存を確認して記録する（J-1）。**
4. 共有コードを変えたときは、source記録の差から再検証の範囲を確認する。

## 付録：source候補（98ファイル）

列は、各検証のsource記録に含まれるかを示す。全桁は`.sha256`にある。**candidateであり固定ではない。**

| ファイル | SHA-256（先頭12桁） | V1 | V2 | A-CMP | V3 | 4e-4 |
| --- | --- | --- | --- | --- | --- | --- |
| `checks/dummy/check_dummy_geometry_cli_guard.py` | `2f83185d49a7` | ○ | ○ | ○ | ○ | ○ |
| `checks/dummy/check_dummy_s5_19_4e4_selftests.sh` | `47d02875c743` |  |  |  |  | ○ |
| `checks/dummy/check_dummy_s5_19_acmp.py` | `3c7055acbeee` |  |  | ○ |  |  |
| `checks/dummy/check_dummy_s5_19_acmp.sh` | `9833aec6b8da` |  |  | ○ |  |  |
| `checks/dummy/check_dummy_s5_19_input_check.py` | `5a087835de7a` |  |  |  |  | ○ |
| `checks/dummy/check_dummy_s5_19_selftest.py` | `8a3ad1f0ee49` | ○ | ○ | ○ | ○ | ○ |
| `checks/dummy/check_dummy_s5_19_v1.py` | `0bf661a4c251` | ○ | ○ | ○ | ○ | ○ |
| `checks/dummy/check_dummy_s5_19_v1.sh` | `eadd6d6adb6b` | ○ | ○ |  | ○ | ○ |
| `checks/dummy/check_dummy_s5_19_v2.py` | `3c0f68dd1e51` |  | ○ |  | ○ | ○ |
| `checks/dummy/check_dummy_s5_19_v2.sh` | `379fbb35a9d1` |  | ○ |  | ○ | ○ |
| `checks/dummy/check_dummy_s5_19_v2_g_selftest.py` | `401b9b526014` |  | ○ |  | ○ | ○ |
| `checks/dummy/check_dummy_s5_19_v3_selftest.py` | `dbce86630242` |  |  |  | ○ | ○ |
| `checks/dummy/s5_19_acmp_cases.py` | `f489d5d88183` |  |  | ○ |  |  |
| `checks/dummy/s5_19_acmp_cases_cli.py` | `4b45173b397a` |  |  | ○ |  |  |
| `checks/dummy/s5_19_acmp_fixtures.py` | `b47a5021f589` |  |  | ○ |  |  |
| `checks/dummy/s5_19_real_read_guard.py` | `e1ce83005930` |  |  |  | ○ | ○ |
| `checks/dummy/s5_19_v1_cases_eval.py` | `f6fc62663765` | ○ | ○ |  | ○ | ○ |
| `checks/dummy/s5_19_v1_cases_model.py` | `7fd17d61a2de` | ○ | ○ |  | ○ | ○ |
| `checks/dummy/s5_19_v1_cases_train.py` | `bf2646d12ae9` | ○ | ○ |  | ○ | ○ |
| `checks/dummy/s5_19_v1_fixtures.py` | `6ee65b812272` | ○ | ○ | ○ | ○ | ○ |
| `checks/dummy/s5_19_v1_support.py` | `5640a680c9e7` | ○ | ○ | ○ | ○ | ○ |
| `checks/dummy/s5_19_v2_cases_model.py` | `065fa4ba35df` |  | ○ |  | ○ | ○ |
| `checks/dummy/s5_19_v2_cases_run.py` | `7cbe3890ee1d` |  | ○ |  | ○ | ○ |
| `checks/dummy/s5_19_v2_fixtures.py` | `6f6a634fcd83` |  | ○ |  | ○ | ○ |
| `checks/dummy/s5_19_v2_g_path.py` | `39d9e02dcf0a` |  | ○ |  | ○ | ○ |
| `checks/dummy/s5_19_v2_reference_backward.py` | `791871b1eac2` |  | ○ |  | ○ | ○ |
| `checks/dummy/s5_19_verify_common.py` | `152c7d36ee80` | ○ | ○ | ○ | ○ | ○ |
| `checks/real_h5/check_stage5_s5_19_inputs.py` | `e2fa20f11dba` |  |  |  |  | ○ |
| `checks/real_h5/check_stage5_s5_19_inputs.sh` | `3fbc3a4d6a9c` |  |  |  |  | ○ |
| `checks/real_h5/check_stage5_s5_19_v3.py` | `4af63396d3c1` |  |  |  | ○ | ○ |
| `checks/real_h5/check_stage5_s5_19_v3.sh` | `53f8adb38fbf` |  |  |  | ○ | ○ |
| `checks/real_h5/check_stage5_s5_19_video_scale.py` | `7480dc083a6d` |  |  |  | ○ | ○ |
| `checks/real_h5/s5_19_real_common.py` | `1c56ea46c0c9` |  |  |  | ○ | ○ |
| `checks/real_h5/s5_19_real_pins.json` | `105ea7bb6fad` |  |  |  | ○ | ○ |
| `compare_stage5_s5_19_runs.py` | `6389cec2186d` | ○ | ○ | ○ | ○ | ○ |
| `evaluate_stage5.py` | `29687371f085` | ○ | ○ | ○ | ○ | ○ |
| `evaluate_stage5_geometry.py` | `aac66baadd39` | ○ | ○ | ○ | ○ | ○ |
| `external/PointNeXt/openpoints/models/backbone/pointnext.py` | `7772c619267a` | ○ | ○ | ○ | ○ | ○ |
| `external/PointNeXt/openpoints/models/build.py` | `4ed3027d2619` | ○ | ○ | ○ | ○ | ○ |
| `external/PointNeXt/openpoints/models/segmentation/base_seg.py` | `2cad9a1aa75f` | ○ | ○ | ○ | ○ | ○ |
| `infer_stage5.py` | `94fd3c83fd75` | ○ | ○ | ○ | ○ | ○ |
| `infer_stage5_s5_19.py` | `ab1d6ff422a7` | ○ | ○ | ○ | ○ | ○ |
| `stage5/datasets/collate.py` | `ca7b0428d848` | ○ | ○ | ○ | ○ | ○ |
| `stage5/datasets/pseudo3d_pointcloud_dataset.py` | `e3edd37f3d22` | ○ | ○ | ○ | ○ | ○ |
| `stage5/evaluation/provenance.py` | `61fe19230cad` | ○ | ○ | ○ | ○ | ○ |
| `stage5/evaluation/roles.py` | `406dc868444f` | ○ | ○ | ○ | ○ | ○ |
| `stage5/evaluation/shared_schema.py` | `e51437aca69e` | ○ | ○ | ○ | ○ | ○ |
| `stage5/evaluation/threshold_free.py` | `21481f2e9cf6` | ○ | ○ | ○ | ○ | ○ |
| `stage5/geometry/fl_estimate.py` | `7959b5f29bd1` | ○ | ○ | ○ | ○ | ○ |
| `stage5/geometry/frame_geometry.py` | `6d7039460d34` | ○ | ○ | ○ | ○ | ○ |
| `stage5/geometry/matching.py` | `3b2fbdd8601d` | ○ | ○ | ○ | ○ | ○ |
| `stage5/geometry/metrics.py` | `abeeca5b8096` | ○ | ○ | ○ | ○ | ○ |
| `stage5/geometry/postprocess.py` | `79234597e210` | ○ | ○ | ○ | ○ | ○ |
| `stage5/geometry/prior.py` | `83c536d970e5` | ○ | ○ | ○ | ○ | ○ |
| `stage5/geometry/transform.py` | `4d1c13134be0` | ○ | ○ | ○ | ○ | ○ |
| `stage5/geometry/types.py` | `0a579b51730d` | ○ | ○ | ○ | ○ | ○ |
| `stage5/models/base_segmentor.py` | `6656fc31ce34` | ○ | ○ | ○ | ○ | ○ |
| `stage5/models/mlp_baseline_segmentor.py` | `0aa76f9b6e06` | ○ | ○ | ○ | ○ | ○ |
| `stage5/models/model_factory.py` | `4e67255c93de` | ○ | ○ | ○ | ○ | ○ |
| `stage5/models/norm_layers.py` | `a887a41d0189` | ○ | ○ | ○ | ○ | ○ |
| `stage5/models/pointnext_decoder_patch.py` | `fc7f26d5deee` | ○ | ○ | ○ | ○ | ○ |
| `stage5/models/pointnext_s_segmentor.py` | `65349858019d` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/__init__.py` | `0b5cfbda57f4` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/adapter.py` | `a776be7a7e68` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/comparison.py` | `6139d134dfa2` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/config.py` | `d061eb3dd0c1` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/context.py` | `31d1c6162d30` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/errors.py` | `fcd3f29bc894` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/evaluation.py` | `d0dd43d9d049` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/evaluation_records.py` | `218c15b2fa10` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/inference.py` | `793a40978098` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/init.py` | `3b83ec4e0722` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/input_check.py` | `6d56b1ad7a1b` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/loss.py` | `9ccdebeabaf3` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/model.py` | `feaf9abb8191` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/presets.py` | `f1fea2558bf4` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/records.py` | `40f5e146c984` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/rng.py` | `9986b633f543` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/run_state.py` | `3794a03d9490` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/runtime.py` | `6ffe95332314` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/state.py` | `198b7949118c` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/trainer.py` | `4ee2a6e2cefc` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/video_data.py` | `729fbb35ae9b` | ○ | ○ | ○ | ○ | ○ |
| `stage5/training/losses.py` | `366c54d1cacb` | ○ | ○ | ○ | ○ | ○ |
| `stage5/utils/feature_normalization.py` | `7e2c572c00a4` | ○ | ○ | ○ | ○ | ○ |
| `stage5/utils/file_list_mode.py` | `4f047081beb5` | ○ | ○ | ○ | ○ | ○ |
| `stage5/utils/frame_windows.py` | `8d0c1712b15a` | ○ | ○ | ○ | ○ | ○ |
| `stage5/utils/geometry_inputs.py` | `26f90ee37aa5` | ○ | ○ | ○ | ○ | ○ |
| `stage5/utils/h5_io.py` | `3f94e217afdc` | ○ | ○ | ○ | ○ | ○ |
| `stage5/utils/label_policy.py` | `efb293398832` | ○ | ○ | ○ | ○ | ○ |
| `stage5/utils/point_sampling.py` | `0c31044cb878` | ○ | ○ | ○ | ○ | ○ |
| `stage5/utils/rotation_augmentation.py` | `c5ea8ae0739d` | ○ | ○ | ○ | ○ | ○ |
| `stage5/utils/split_contract.py` | `6a35f2459e74` | ○ | ○ | ○ | ○ | ○ |
| `stage5/utils/split_identity.py` | `254d66d509c3` | ○ | ○ | ○ | ○ | ○ |
| `stage5/utils/visualization_export.py` | `c77e7ce946cd` | ○ | ○ | ○ | ○ | ○ |
| `train_stage5.sh` | `54148f04e74e` | ○ | ○ | ○ | ○ | ○ |
| `train_stage5_s5_19.py` | `bb43a16398ca` | ○ | ○ | ○ | ○ | ○ |
| `train_stage5_s5_19.sh` | `e95d04e0b0cc` | ○ | ○ | ○ | ○ | ○ |
