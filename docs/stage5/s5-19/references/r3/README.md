# S6-4実装時に参照するR-3実例

本フォルダは既存結果の参照用コピーで、S6-4検証の実行結果ではない。元ZIPは`s5_19_0_documents_and_results_20261018_144737.zip`、ZIP内の基点は`.tmp/s5_19_0_codex_static_handoff_20261013/`。実装環境側でも同じ基点に保存された記録を参照できる。以下は元ZIPから選択したテキストだけをbyteを変えずにコピーしたもの。harnessの実装コードはこのZIPに含まれない。

## 参照するrunと役割

- 主な参照：`r3_runs/20261017T105121Z/`（harness_version 2）。全41 ID、30 invocation、計画どおり完了。summaryはokだが、`main:L:P1:none`のOOMが1件ある。計測完了と全条件成立の違いを示す実例。
- 保留の参照：`r3_runs/20261017T085413Z/`（harness_version 1）。needs_review、主計測not_run。判定不能から未実行へ伝播する記録の実例。当時の閾値を現行基準として復活させない。
- 各runの`invocations.jsonl`：label・expected_ids・line_start/line_end・exit_code。起動と結果行の対応、終了コードを照合する実例。
- 各runの`results.jsonl`：ID別の条件、source/runtime/state、比較差、status、OOM、memory/time等。項目別に適用されるschemaの実例。
- 各runの`summary.json`：期待行数、受領ID、欠損／重複／想定外ID、error／review／not_run、OOM件数・対象ID等。ID数や起動数はS6-4では検証計画に合わせて作り直す。
- `stage5_s5_19_0_r3_gpu_measurement_plan.md`版7：§7.3〜7.4は比較器・許容差、§8はmemory、§9は結果・schema・自己検査。
- 自己検査転記2ファイル：33件／55件passの記録。チャット貼付けからの転記であり、実機が直接保存したログとは区別する。片側None／他側0の追加caseは後続S6-4の要件で、この記録では実施済みとしない。

## 実装コードの参照先（本同梱物にはない）

実装環境のStage5 repository内：

- `checks/dummy/check_dummy_s5_19_r3_video_memory.py`：比較・schema・集計・自己検査。
- `checks/dummy/s5_19_r3_harness_modules.py`：計測用module。
- `checks/dummy/check_dummy_s5_19_r3_video_memory.sh`：実行入口。

コードhashは2回目の`results.jsonl`の`preflight.source_sha256`と照合する。参照コードがない／違う場合は記録し、未確認のまま同一実装と扱わない。S6-4は新しいrun IDと検証IDで別保存し、R-3結果を上書きしない。

## ファイルSHA-256（元ZIPと一致）

| 相対パス | SHA-256 |
| --- | --- |
| `r3_runs/20261017T085413Z/invocations.jsonl` | `1801b2edbe9aea7ac8cae4ed5326036732377d07e0d2ca753e26374f1b99739e` |
| `r3_runs/20261017T085413Z/results.jsonl` | `cff96d1fc7e68e3e0b1f7f8afbb26838568a9b5699820ff4dca7c271fbb2ad94` |
| `r3_runs/20261017T085413Z/summary.json` | `8a82033634410a9beedb94eced67a453bae0f6eb8e7d26f28b47621a572456a3` |
| `r3_runs/20261017T105121Z/invocations.jsonl` | `79ecee04337143d1f07675e29ff0c00e449e2f0baa398e17b47c6f9bf84b63f3` |
| `r3_runs/20261017T105121Z/results.jsonl` | `516b0bf3adca3b086102630a4c3b646bca429a2d539d0db1375b676e94bcd379` |
| `r3_runs/20261017T105121Z/summary.json` | `4e00a4149d2cda6cca92e47204b4911d5b1c93816d6a6fc9dfeb089a36ed70a9` |
| `stage5_s5_19_0_r3_gpu_measurement_plan.md` | `d5754ded1a4ce1ccc130abf014f173941ddf62e7be56c44c79cd35433d70b179` |
| `stage5_s5_19_0_r3_selftest_result_transcript.txt` | `7ab420b9f1af49e4b34af1a6b015377d7125fde84ec99f09bd262d95fcacf477` |
| `stage5_s5_19_0_r3_selftest_v2_result_transcript.txt` | `018f1a267e1be8723edf1cedb9f75ce52a9693a5919e051efd93f7f14037b735` |
