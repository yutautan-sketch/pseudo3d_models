<!-- Draft of report section 15.3 (git-ignored). Revision 2 (after the management check of draft 1).
     It goes into the report only after arm B has FINISHED (15.2.4 (c): no tracked-file change until the
     adopted A and B have both finished running). Until then, relay this text to the management chat as is. -->

### 15.3 arm Aの再起動の記録と、arm Bの承認の依頼（2026-10-05）

担当: S5-18実装チャット。状態: **arm Aは、15.2.4の手順で再起動し、正常に完走した。arm Bの起動について承認を依頼する。** 本節の値は、ユーザーが実機で実行したコマンドの出力（15.1.4の(2)のJSONほか）から転記した。

**記録の場所について:** 15.2.4の(c)でrevisionを固定してから、採用するAとBの両方の実行が終わるまで、tracked fileは変更しない。そのため本節は、その間、gitの管理外（`.tmp/`）の下書きとして管理チャットへ渡している。**報告書への転記は、Bの実行が終わった後に行う（本稿の時点では未実施）。** 管理側の返信も、それまでは報告書に書かない。

#### 15.3.1 再起動までの確認（15.2.4の(a)〜(d)）

| 段階 | 結果 |
| --- | --- |
| (a) プロセスと再実行の経路 | 学習とlauncherのプロセスはない。tmuxは既定のソケットだけで、sessionは`mem_obs`（`watch`）、`test_01`、`train_01`、`train_02`。どのpaneも、シェルの待機中か`watch`だった。tmux設定に自動復元プラグイン（resurrect、continuum）はなく、cronへの登録もない。synchronize-panesは、すべてのwindowでoff。ユーザーによれば、最初の起動（とS5-18のそれまでの作業）は`train_01`、2回目の起動（15:10:27）は`train_02`で行われた。**2回目の起動の経路は未特定。** ユーザーは、機器の問題に伴うSSHの同期処理が原因と推測しているが、PCからは確かめられないので保留とする［推論・未確認］。**独立したtmuxサーバーで再起動し、二重起動なしに完走したことは確認した事実である。しかし、それは原因が解消したことを意味しない。** Bでも同じ予防（独立したサーバー、起動前のプロセス確認）を続ける |
| (b) 退避 | `.interrupted_20261005T150943`の付いた名前へ`mv -n`で移した。移動元なし、移動先あり、ファイル8件。試行dir（2つ）と起動manifest（1件）は保持した |
| (c) 最終確認 | `git status --porcelain`は0行。HEADは`c590c7688d9ce372…`（`d9b339e`からの`Stage5/`の差分なし）。空き容量4,758,749,560,832 B。GPUは346 MiB / 32,607 MiB。プロセスなし。**revisionはこの時点から固定している** |
| (d) 起動 | tmuxサーバー`train_03`（`-L train_03 -f /dev/null`で新しく起動）、session `s5_18_a_restart`で起動した。起動前に、session内のsocketとsession名、`train_03`にsessionが1つだけであること、既定サーバーが変わっていないこと、controlled variableが0件であることを確かめた（condaの`dualtrack311`を有効にしていたが、launcherはPythonを固定パスで、`env -i`で起動するので影響しない）。試行名は`train_a_261005_20261005T154526`。起動後、`run_provenance.json`の`git`は`c590c7688d9ce372`、`dirty: false`で、(c)と一致した |

**命名についての記録:** 慣習では、session名を`train_03`とするところだった。今回はサーバー名を`train_03`、session名を`s5_18_a_restart`とした（ユーザーの判断で、訂正は後回しとした）。記録は、実際に使った名前のとおりとする。

#### 15.3.2 arm Aの結果（15.1.5の項目）

| 項目 | 結果 | 種類 |
| --- | --- | --- |
| 正常に完走したか | **`completed_normally: true`。** 終了コード0。停止記録なし。`metrics.jsonl`と`history.json`のepochの列は1〜20で一致。必須値の欠落なし、非有限値なし。optimizer stepは各epoch 79、合計1,580 | 計測 |
| checkpoint | 記録数20、hashが一致した数20、epoch 1〜20。`best.pt`なし | 計測 |
| 補助best | `selected`、epoch 11、AP 0.05569952188939833 | 計測 |
| git | `head`の先頭16桁`c590c7688d9ce372`（(c)と一致）、`dirty: false` | 計測 |
| 総時間 | 16,575 s（4時間36分15秒。2026-10-05 15:45:26〜20:21:41 JST） | 計測 |
| epoch間隔 | 19区間で、最小827.96 s、中央値828.15 s、最大828.42 s（約13.8分。validationとcheckpointの保存を含む）。初回epochと終了処理は含まない | 参考値 |
| 容量 | checkpointの見かけのサイズは1個9,595,811 B（20個すべて同じ）、合計191,916,220 B。run dirのディスク使用量202,219,520 B、見かけのサイズ202,170,997 B。空き容量は起動前（(c)）4,758,749,560,832 B、A終了後4,758,544,789,504 B（差は204,771,328 B） | 計測 |

S18-4の見積り（14.19、14.21.1）との比較: 学習時間の参考見積りは1 armあたり約6.4時間（最大点数のwindowでの値で、上限寄り）だった。実測は、validationとcheckpointの保存を含めて約4.6時間だった。

**学習の推移**（参考。採否の判定には使わない）:

| epoch | train `loss_ce` | val AP（集約） | TP0（/18） |
| --- | --- | --- | --- |
| 1 | 0.5699 | 0.0288 | 6 |
| 2 | 0.5045 | 0.0251 | 5 |
| 3 | 0.4768 | 0.0309 | 1 |
| 4 | 0.4571 | 0.0491 | 0 |
| 5 | 0.4420 | 0.0431 | 0 |
| 6 | 0.4191 | 0.0431 | 2 |
| 7 | 0.3990 | 0.0476 | 0 |
| 8 | 0.3925 | 0.0548 | 1 |
| 9 | 0.3784 | 0.0511 | 0 |
| 10 | 0.3500 | 0.0510 | 1 |
| 11 | 0.3315 | 0.0557 | 1 |
| 12 | 0.3152 | 0.0424 | 1 |
| 13 | 0.3170 | 0.0512 | 0 |
| 14 | 0.2929 | 0.0487 | 1 |
| 15 | 0.2785 | 0.0401 | 1 |
| 16 | 0.2586 | 0.0416 | 2 |
| 17 | 0.2514 | 0.0369 | 3 |
| 18 | 0.2416 | 0.0398 | 1 |
| 19 | 0.2276 | 0.0447 | 2 |
| 20 | 0.2120 | 0.0450 | 4 |

（数値は4桁に丸めて表示した。丸める前の値は、抽出したJSONにある。）

- trainの`loss_ce`は、ほぼ単調に下がった。
- validationの集約APは、epoch 11で最大（0.0557）になり、その後は0.037〜0.051の範囲だった。
- TP0は、どのepochでも18/18にならず、停止条件には達していない（最大はepoch 1の6）。

**参考所見:** trainのlossは下がり続けたが、validationの集約APはepoch 11の後は改善が続かず、epoch 20ではTP0が4に増えた。これは参考所見として記録するにとどめる。固定epoch（5・10・20）、補助bestの規則、採否の基準は変更しない。これらの値は学習中の集約値で、公式評価の値ではない。公式評価と、T案の照合（段階4）で確かめる。

#### 15.3.3 arm Bの起動手順（承認を依頼する）

Aと同じ固定revision `c590c7688d9ce372…`、同じ固定条件で起動する。違いは`ARM=b`（`loss=ce_dice`、λ＝1.0、ε＝1.0、D0）だけで、Dice の設定はlauncherの内部定数である。

1. **起動前の確認**（15.2.4の(a)と(c)に相当する。どれも読むだけである）
```bash
pgrep -af "train_stage5|run_stage5_s5_18_arm" || echo "no process"
cd /mnt/data/3d_projects/models
git status --porcelain | wc -l          # 0
git rev-parse HEAD                      # c590c7688d9ce372 で始まること（Aと同じ）
df -B1 --output=avail /mnt/data/3d_projects/stage5_runs | tail -1
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
ls /mnt/data/3d_projects/stage5_runs/261005/ | grep -c '_s5_18_b_'   # 0（Bの出力dirがまだないこと）
```
   **revisionの固定:** 15.2.4の(c)から続いており、**Bの実行が終わるまで**続ける。本節を含め、管理側の返信も、それまでは報告書へ書かない。`.tmp/`の下書きか、チャットでのやりとりにとどめる（15.1.2の2案のうち、gitの管理外に書く案。stashによる退避は使わない）。
2. **起動の場所:** `train_03`サーバーに、B用の新しいsessionを作る（サーバーは`-f /dev/null`で起動済み）。
```bash
tmux -L train_03 new-session -s s5_18_b     # session名は、慣習に合わせて変えてもよい
env | grep -cE '^(EXPERIMENT_NAME=|OUTPUT_DIR=|SEED=|STAGE5_|SPLIT_|EMIT_TEACHER)' || true   # 0
```
3. **起動**（1回だけ）: 15.1.4の(1)のコマンドで、次の2か所だけを変えて実行する。
   - `ATTEMPT="${LOGROOT}/train_a_261005_…"` → `ATTEMPT="${LOGROOT}/train_b_261005_$(date +%Y%m%dT%H%M%S)"`
   - `ARM=a` → `ARM=b`（`EX_DATE=261005`、`MODE=training`、`CONFIRM=1`はそのまま）
4. **起動直後の確認:** Bの`run_provenance.json`ができたら、**Aの来歴と完全なhashで比較する**（共有は先頭16桁と真偽値だけ）。
```bash
python3 - <<'PY'
import json
root = "/mnt/data/3d_projects/stage5_runs/261005/pointnext_s_EX261005_s5_18_"
tail = "_gn8_cwtraincore_lr1e3_ep20_bs1_acc8_nopad/run_provenance.json"
a = json.load(open(root + "a_ce" + tail))["git"]
b = json.load(open(root + "b_cedice_l1_e1_d0" + tail))["git"]
print("b_head16", b["head"][:16], "full_head_equal_to_a", b["head"] == a["head"],
      "a_dirty", a["dirty"], "b_dirty", b["dirty"])
PY
```
   `full_head_equal_to_a True`、`a_dirty False`、`b_dirty False`であることを確かめる。そうでなければ、その時点で報告する。この後も、Bの実行が終わるまで、tracked fileは変更しない。
5. **完了後:** 15.1.4の(2)を、次の3点を変えて実行する。
   - `run`のパス: `..._s5_18_a_ce_gn8_...` → `..._s5_18_b_cedice_l1_e1_d0_gn8_cwtraincore_lr1e3_ep20_bs1_acc8_nopad`
   - `ATTEMPT_NAME`: Bの試行名
   - `REQUIRED`に、Bの必須値として次の5つを加える。`("train", "loss_dice")`、`("train", "loss_objective_mean")`、`("train", "normalizer_rel_diff_max")`、`("train", "normalizer_groups_exact")`、`("train", "normalizer_groups_within_tolerance")`。Dice項、目的関数、normalizer（`N_pre`と`N_obs`）の照合結果が、epochごとに記録され、有限であることを確かめる。
   - 出力の最後に、次の行を加える（epochごとに、完全一致群と許容内群の和が79であることと、`normalizer_rel_diff_max`の全epochでの最大値を出す）。
```python
out["normalizer_groups_sum_is_79_every_epoch"] = all(
    finite(e["train.normalizer_groups_exact"]) and finite(e["train.normalizer_groups_within_tolerance"])
    and int(e["train.normalizer_groups_exact"]) + int(e["train.normalizer_groups_within_tolerance"]) == UPDATES_PER_EPOCH
    for e in per_epoch) if per_epoch else None
out["normalizer_rel_diff_max_over_epochs"] = max(
    (e["train.normalizer_rel_diff_max"] for e in per_epoch if finite(e["train.normalizer_rel_diff_max"])), default=None)
```
     この2行は、`print`の直前、`completed_normally`の後に置く。Bの`completed_normally`は、Aと同じ条件で判定する（normalizerの2項目は、別に報告する）。

**見込み:** 学習量は、正常に完走すれば1,580 update／12,600 microbatch（Aと同じ）。時間は、Aの実測（約4.6時間）と同程度と見込む［推論。Dice項の計算は軽いが、未計測］。容量はAと同程度（約0.2 GB）［推論］。teacherの入力確認の読取りは1回。

**停止時の扱い:** 14.30の3のとおり。停止条件（非有限値、normalizerの不一致、epoch 3以降のTP0 18/18、空epoch、集約の不整合）は、すべて有効のままにする。異常時はその時点で報告し、自動的には再実行しない。

**Bの後:** 段階3以降（parity、公式評価、T案照合、幾何診断、比較）は、別途承認を依頼する（14.30の5）。
