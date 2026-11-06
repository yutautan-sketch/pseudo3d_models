# S5-19 S19-5（V0）監査資料

| 項目 | 内容 |
| --- | --- |
| 作成日 | 2026-11-06 JST |
| 版 | 1（監査待ち） |
| 担当 | S5-19実装チャットが整理し、総括管理チャットが全体差分を監査する |
| 根拠 | 報告書§179.4、検証仕様§4（V0＝静的、Policyと照合）、Policy §7.5.1、管理書§5 |
| 状態 | **資料の提出のみ。** V0は未完了で、sourceは未固定。本資料の作成でコードは変更していない |

本資料はV0の完了を示さない。部分監査をV0に代えない（§179.4）。集計はリポジトリから機械的に取得した。**以下の整合確認はいずれも静的なもので、検証の実行ではない。**

## 0. 要約

| 項目 | 状況 |
| --- | --- |
| 期待ID | 43 ID（V1 30 ID・229 case、V2 19 ID・122 case、V3 2 ID・4 case）、別管理のA-CMP 12 ID・67 case。catalog SHA-256 `cf1da5ceed57af950bd3f1d60f6335449a02a07e511a1aafbd22d988af9d0b1a`。検証仕様のID集合と一致 |
| 実装の登録 | V1・V2の全IDにcase実装がある（`@case`の静的照合）。V3はcheck_stage5_s5_19_v3、A-CMPは12 IDとも実装済み（§179の照合） |
| 構文 | `stage5/s519/`、学習・推論・評価・比較CLI、`*s5_19*`の全Python：`py_compile`成功。`*s5_19*`の全shell：`bash -n`成功。`git diff --check`問題なし |
| **source固定の障害** | **S19-4e-3以降のコードが未コミットである**（§1） |
| **監査で判断してほしい点** | §7の5件。特に**V0-2：source記録の外に学習の中核の依存がある**、**V0-3：`input_check`自己検査が正式手順にない** |

## 1. 監査対象の状態

| 項目 | 内容 |
| --- | --- |
| HEAD | `31a5722d8ea33174842be64059864dbf0795ad9f` |
| S19-0の基準 | `69a23192febd79e35bbdee4e24d0810f79794a18`（HEADまで13 commit） |
| 作業ツリー | **dirty。** 追跡ファイルの変更14（`Stage5`）、未追跡22（`Stage5`）、文書の変更・新規あり |
| 候補のsource | [stage5_s5_19_v0_source_candidate.sha256](stage5_s5_19_v0_source_candidate.sha256)（88ファイル、`Stage5`で`sha256sum -c`）。**現在の作業ツリーの値で、固定ではない** |

開発時の検証（§6）は、すべてこの未コミットの作業ツリーで実行した。`git`のcommitとの対応はないが、対象sourceはSHA-256で特定できる。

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
| 自己検査 | `check_dummy_s5_19_input_check.py`、`check_dummy_s5_19_v3_selftest.py`、`s5_19_real_read_guard.py`、`check_dummy_s5_19_4e4_selftests.sh` | §7のV0-3 |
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

§4.2との差は1件だけで、`V-CAP-2`は§4.2では「V2（V3任意）」、catalogではV2のみである（§7のV0-5）。A-CMP-1〜12は[4e-5計画](stage5_s5_19_4e_5_plan.md)§5に全67 caseの期待結果がある。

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

**どれもS19-6〜8の正式な検証ではない。**

| run | 内容 | 結果 | 現在のsourceとの差 |
| --- | --- | --- | --- |
| V1 `20261105T135745Z` | 229 case | 全pass（§153） | 50ファイル中**7が変更**：`check_dummy_s5_19_v1.py`、`s5_19_v1_fixtures.py`、`compare_stage5_s5_19_runs.py`、`comparison.py`、`errors.py`、`train_stage5_s5_19.py`・`.sh` |
| V2 `20261105T141026Z` | 122 case | 全pass、H4 54行は原因未確定で留保（§155） | 61ファイル中**8が変更**：上記＋`s5_19_v2_fixtures.py` |
| 回帰 `20261105T135859Z` | 10件 | 全exit 0 | 記録にhashがない。4e-4・4e-5の変更の前の実行 |
| 4e-4 `20261106T061522Z` | 306 case | 全pass（§168） | 検査本体の差あり（合成caseの追加） |
| A-CMP `20261106T072516Z` | 自己検査128、67 case | 全pass（§179） | 62ファイルすべて一致 |
| 4e-4 `20261106T072533Z` | 385 case | 全pass（§179） | 16ファイルすべて一致 |

**未実行：** V3、E4、P1/P2、正式学習。旧run（初回V2の15 inconclusive、旧S3のW2不成立、D案全体の未成立）は履歴として維持する。

## 7. 監査で判断してほしい点

| ID | 事項 | 事実 | 提案 |
| --- | --- | --- | --- |
| **V0-1** | commitとsource固定 | S19-4e-3以降のコードが未コミット。計画は「commit済みでdirtyでないこと」を実データ段階の条件としている | V0の指摘を解消した後にcommitし、そのrevisionとhash一覧を固定する。commitはユーザー・管理チャットが行う |
| **V0-2** | source記録の直接依存 | 手書きの一覧なので、記録の外に直接importされるファイルがある（1段のASTの調査）。**どの記録にもないもの8件：`stage5/training/losses.py`（`s519/loss.py`が使う）、`stage5/models/base_segmentor.py`、`mlp_baseline_segmentor.py`、`stage5/utils/label_policy.py`、`point_sampling.py`、`rotation_augmentation.py`（Datasetが使う）、`stage5/geometry/matching.py`、`stage5/utils/visualization_export.py`。** ほかに、一部の記録にだけあるものがある（V1に`h5_io.py`がない等）。V3は`stage5/s519/`の一部しか列挙していない。V3のgateがV1・V2のsourceを再確認するので、実害はV1・V2の共通の抜けに限られる | **V1の`CODE_FILES`に8件と一部記録の分を加え、V3は`stage5/s519/*.py`の全部を使う。** 全runを再実行する前なので、今が最も安く直せる。ACMP-R2と同種の問題である。今回はコードを変更していない。2段以上の依存と`external/`の内部は調べていない |
| **V0-3** | `input_check`自己検査の位置 | §170 K2の順序は selftest→A-CMP→V1→回帰 で、`check_dummy_s5_19_4e4_selftests.sh`が入っていない。V3のgateはV3の自己検査だけを実行し、E4にはgateがない。**正式入口の確認A・B、確定記録、launcherの確認は、最終sourceで一度も実行されない可能性がある** | S19-6の順序を selftest→A-CMP→**4e-4自己検査**→V1→回帰 とする。E4とCLIの直前にはV3のgateのような再実行を要求せず、S19-6の結果で確認する |
| V0-4 | 履歴・診断scriptの扱い | §2の履歴scriptは`GpuRun`等の現行fixtureを使うものがあり、再実行で同じ結果を保証しない。source記録に入らない | 変更せず、そのままcommitして履歴とする。再実行しない |
| V0-5 | `V-CAP-2`のV3 | §4.2は「V3任意」、計画4e-4§1とcatalogは対象外（Policy S4-5で必須にしない） | catalogのとおりV3に含めない |

## 8. 後続の残作業（§179.4）

「以後コード変更なし」とは宣言しない。

| 残作業 | 時点 | 固定sourceへの影響 |
| --- | --- | --- |
| P1/P2の準備script | 準備読取りの実行承認前 | 新規ファイルなら V1・V2・A-CMPのsourceに影響しない。共有コードを変えるなら再検証の範囲を確認する |
| `s5_19_real_pins.json`の記入 | V1・V2の受入後、P1/P2の後 | V3のsourceと`input_check`の記録だけが変わる（V1・V2には入らない） |
| E4の上限 | 実E4の前 | 起動引数なのでsourceに影響しない |
| window不一致の集計 | S19-11 | 新規scriptなら影響しない。採否条件へ追加しない |
| §7の修正 | V0 | source集合と記録の変更。S19-6の前なので再実行の追加はない |

## 9. V0の後の手順（案）

1. §7の指摘を解消する。
2. commitし、revisionと`stage5_s5_19_v0_source_candidate.sha256`を更新して固定する。
3. S19-6（V0-3の回答に従う順序）、S19-7、準備読取りとpinsの固定、S19-8。それぞれ別の承認で行う。
4. 共有コードを変えたときは、source記録の差から再検証の範囲を確認する。

## 付録：source候補（88ファイル）

列は、各検証のsource記録に含まれるかを示す（4e-4は`sources.txt`と`input_check`自己検査）。全桁は`.sha256`にある。

| ファイル | SHA-256（先頭12桁） | V1 | V2 | A-CMP | V3 | 4e-4 |
| --- | --- | --- | --- | --- | --- | --- |
| `checks/dummy/check_dummy_geometry_cli_guard.py` | `2f83185d49a7` | ○ | ○ | ○ |  |  |
| `checks/dummy/check_dummy_s5_19_4e4_selftests.sh` | `361e81384182` |  |  |  |  | ○ |
| `checks/dummy/check_dummy_s5_19_acmp.py` | `57ef07311d17` |  |  | ○ |  |  |
| `checks/dummy/check_dummy_s5_19_acmp.sh` | `9833aec6b8da` |  |  | ○ |  |  |
| `checks/dummy/check_dummy_s5_19_input_check.py` | `e2331c4b4026` |  |  |  |  | ○ |
| `checks/dummy/check_dummy_s5_19_selftest.py` | `a105ef6c78ec` | ○ | ○ | ○ |  |  |
| `checks/dummy/check_dummy_s5_19_v1.py` | `13fce04b8169` | ○ | ○ | ○ |  |  |
| `checks/dummy/check_dummy_s5_19_v1.sh` | `eadd6d6adb6b` | ○ | ○ |  |  |  |
| `checks/dummy/check_dummy_s5_19_v2.py` | `57f39ff60610` |  | ○ |  | ○ |  |
| `checks/dummy/check_dummy_s5_19_v2.sh` | `379fbb35a9d1` |  | ○ |  |  |  |
| `checks/dummy/check_dummy_s5_19_v2_g_selftest.py` | `401b9b526014` |  | ○ |  |  |  |
| `checks/dummy/check_dummy_s5_19_v3_selftest.py` | `c59bf7183c75` |  |  |  | ○ | ○ |
| `checks/dummy/s5_19_acmp_cases.py` | `cb824b18f7f8` |  |  | ○ |  |  |
| `checks/dummy/s5_19_acmp_cases_cli.py` | `ef092f3f9541` |  |  | ○ |  |  |
| `checks/dummy/s5_19_acmp_fixtures.py` | `b47a5021f589` |  |  | ○ |  |  |
| `checks/dummy/s5_19_real_read_guard.py` | `e1ce83005930` |  |  |  | ○ | ○ |
| `checks/dummy/s5_19_v1_cases_eval.py` | `f6fc62663765` | ○ | ○ |  |  |  |
| `checks/dummy/s5_19_v1_cases_model.py` | `285f1ee96ded` | ○ | ○ |  |  |  |
| `checks/dummy/s5_19_v1_cases_train.py` | `81a983785e87` | ○ | ○ |  |  |  |
| `checks/dummy/s5_19_v1_fixtures.py` | `6ee65b812272` | ○ | ○ | ○ |  | ○ |
| `checks/dummy/s5_19_v1_support.py` | `5640a680c9e7` | ○ | ○ | ○ |  |  |
| `checks/dummy/s5_19_v2_cases_model.py` | `065fa4ba35df` |  | ○ |  |  |  |
| `checks/dummy/s5_19_v2_cases_run.py` | `7cbe3890ee1d` |  | ○ |  |  |  |
| `checks/dummy/s5_19_v2_fixtures.py` | `6f6a634fcd83` |  | ○ |  |  |  |
| `checks/dummy/s5_19_v2_g_path.py` | `39d9e02dcf0a` |  | ○ |  | ○ |  |
| `checks/dummy/s5_19_v2_reference_backward.py` | `791871b1eac2` |  | ○ |  |  |  |
| `checks/dummy/s5_19_verify_common.py` | `f3c452aadd9e` | ○ | ○ | ○ | ○ |  |
| `checks/real_h5/check_stage5_s5_19_inputs.py` | `e2fa20f11dba` |  |  |  |  | ○ |
| `checks/real_h5/check_stage5_s5_19_inputs.sh` | `3fbc3a4d6a9c` |  |  |  |  | ○ |
| `checks/real_h5/check_stage5_s5_19_v3.py` | `9a613aea6849` |  |  |  | ○ | ○ |
| `checks/real_h5/check_stage5_s5_19_v3.sh` | `53f8adb38fbf` |  |  |  | ○ | ○ |
| `checks/real_h5/check_stage5_s5_19_video_scale.py` | `7480dc083a6d` |  |  |  | ○ |  |
| `checks/real_h5/s5_19_real_common.py` | `1c56ea46c0c9` |  |  |  | ○ | ○ |
| `checks/real_h5/s5_19_real_pins.json` | `105ea7bb6fad` |  |  |  | ○ | ○ |
| `compare_stage5_s5_19_runs.py` | `ddea390ea4bd` | ○ | ○ | ○ |  |  |
| `evaluate_stage5.py` | `29687371f085` | ○ | ○ | ○ | ○ |  |
| `evaluate_stage5_geometry.py` | `51b86439b3ca` | ○ | ○ | ○ |  |  |
| `external/PointNeXt/openpoints/models/backbone/pointnext.py` | `7772c619267a` | ○ | ○ | ○ | ○ |  |
| `infer_stage5.py` | `94fd3c83fd75` |  | ○ |  | ○ |  |
| `infer_stage5_s5_19.py` | `ab1d6ff422a7` | ○ | ○ | ○ |  |  |
| `stage5/datasets/collate.py` | `ca7b0428d848` | ○ | ○ | ○ |  |  |
| `stage5/datasets/pseudo3d_pointcloud_dataset.py` | `e3edd37f3d22` | ○ | ○ | ○ |  |  |
| `stage5/evaluation/provenance.py` | `3a7d1d8247a7` | ○ | ○ | ○ | ○ |  |
| `stage5/evaluation/roles.py` | `406dc868444f` | ○ | ○ | ○ | ○ |  |
| `stage5/evaluation/shared_schema.py` | `e51437aca69e` | ○ | ○ | ○ |  |  |
| `stage5/evaluation/threshold_free.py` | `21481f2e9cf6` | ○ | ○ | ○ |  |  |
| `stage5/geometry/fl_estimate.py` | `7959b5f29bd1` |  |  | ○ |  |  |
| `stage5/geometry/frame_geometry.py` | `6d7039460d34` | ○ | ○ | ○ |  |  |
| `stage5/geometry/metrics.py` | `abeeca5b8096` | ○ | ○ | ○ |  |  |
| `stage5/geometry/postprocess.py` | `79234597e210` |  |  | ○ |  |  |
| `stage5/geometry/prior.py` | `83c536d970e5` |  |  | ○ |  |  |
| `stage5/geometry/transform.py` | `4d1c13134be0` |  |  | ○ |  |  |
| `stage5/geometry/types.py` | `0a579b51730d` |  |  | ○ |  |  |
| `stage5/models/model_factory.py` | `4e67255c93de` | ○ | ○ | ○ | ○ |  |
| `stage5/models/norm_layers.py` | `a887a41d0189` | ○ | ○ | ○ |  |  |
| `stage5/models/pointnext_decoder_patch.py` | `fc7f26d5deee` | ○ | ○ | ○ |  |  |
| `stage5/models/pointnext_s_segmentor.py` | `65349858019d` | ○ | ○ | ○ | ○ |  |
| `stage5/s519/__init__.py` | `0b5cfbda57f4` | ○ | ○ | ○ |  |  |
| `stage5/s519/adapter.py` | `a776be7a7e68` | ○ | ○ | ○ |  |  |
| `stage5/s519/comparison.py` | `0cb998a875c5` | ○ | ○ | ○ |  |  |
| `stage5/s519/config.py` | `d061eb3dd0c1` | ○ | ○ | ○ | ○ |  |
| `stage5/s519/context.py` | `31d1c6162d30` | ○ | ○ | ○ |  |  |
| `stage5/s519/errors.py` | `fcd3f29bc894` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/evaluation.py` | `d0dd43d9d049` | ○ | ○ | ○ | ○ |  |
| `stage5/s519/evaluation_records.py` | `218c15b2fa10` | ○ | ○ | ○ |  |  |
| `stage5/s519/inference.py` | `793a40978098` | ○ | ○ | ○ |  |  |
| `stage5/s519/init.py` | `3b83ec4e0722` | ○ | ○ | ○ | ○ |  |
| `stage5/s519/input_check.py` | `6d56b1ad7a1b` | ○ | ○ | ○ | ○ | ○ |
| `stage5/s519/loss.py` | `9ccdebeabaf3` | ○ | ○ | ○ |  |  |
| `stage5/s519/model.py` | `feaf9abb8191` | ○ | ○ | ○ | ○ |  |
| `stage5/s519/presets.py` | `f1fea2558bf4` | ○ | ○ | ○ |  |  |
| `stage5/s519/records.py` | `40f5e146c984` | ○ | ○ | ○ |  |  |
| `stage5/s519/rng.py` | `9986b633f543` | ○ | ○ | ○ |  |  |
| `stage5/s519/run_state.py` | `3794a03d9490` | ○ | ○ | ○ |  |  |
| `stage5/s519/runtime.py` | `bdfdd1910f2e` | ○ | ○ | ○ |  |  |
| `stage5/s519/state.py` | `198b7949118c` | ○ | ○ | ○ | ○ |  |
| `stage5/s519/trainer.py` | `4ee2a6e2cefc` | ○ | ○ | ○ |  |  |
| `stage5/s519/video_data.py` | `729fbb35ae9b` | ○ | ○ | ○ | ○ |  |
| `stage5/utils/feature_normalization.py` | `7e2c572c00a4` |  | ○ |  | ○ |  |
| `stage5/utils/file_list_mode.py` | `4f047081beb5` |  |  | ○ |  |  |
| `stage5/utils/frame_windows.py` | `8d0c1712b15a` | ○ | ○ | ○ | ○ |  |
| `stage5/utils/geometry_inputs.py` | `26f90ee37aa5` |  |  | ○ |  |  |
| `stage5/utils/h5_io.py` | `3f94e217afdc` |  | ○ |  | ○ |  |
| `stage5/utils/split_contract.py` | `6a35f2459e74` |  |  | ○ | ○ |  |
| `stage5/utils/split_identity.py` | `254d66d509c3` |  |  | ○ | ○ |  |
| `train_stage5.sh` | `54148f04e74e` | ○ | ○ | ○ |  | ○ |
| `train_stage5_s5_19.py` | `15bc328fb421` | ○ | ○ | ○ |  | ○ |
| `train_stage5_s5_19.sh` | `dcc8d0506568` | ○ | ○ | ○ |  | ○ |
