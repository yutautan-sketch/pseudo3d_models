# S5-19 並行作業報告（V0再監査待ちの間の調査と下書き）

| 項目 | 内容 |
| --- | --- |
| 作成日 | 2026-11-06 JST |
| 版 | 4（伝達前の整合確認で、古い記述と§9の不一致を修正。結論は版3と同じ）。版3：合成の確認の実機結果を§6.4に記録。版2：J-1〜J-12のユーザー判断を§9に反映、J-8の結合caseを追加、J-3、J-4の修正案を§9.2に記載 |
| 担当 | S5-19並行作業チャット（判断はユーザー。本体の実装チャットへは結果を最後に伝達する） |
| 状態 | **調査と下書きの提出。受入も検証も受けていない。** 合成の確認3本はユーザーが実機で実行し全36 case passだった（§6.4。開発時の確認で、受入ではない）。P1/P2の本体とlauncher、実結果に対する集計は未実行。V0は未完了で、sourceは未固定 |
| 基点のcommit | `2e47da7`（S19-4受入までの保存commit）＋その後の未コミットのV0-2修正。候補一覧98ファイルが開始時の値と一致する作業ツリー |

**読み方：** 「コードで確認」は該当行を読んで確かめたこと、「記録で確認」は保存済みのJSONやログで確かめたこと、「未確認」は確かめていないことを指す。どの差異も修正していない。閾値、catalog、期待ID、固定条件も変更していない。

## 0. 要約

| 作業 | 結果 | 状態 |
| --- | --- | --- |
| A1 Policyとコードの照合 | 数値、preset、初期化、loss、更新、評価、採否の式に、Policyと矛盾する箇所は見つからなかった。**記録の不足と規則の優先順の疑問を§7に一覧した** | 主要moduleは読了。未読は§1.3 |
| A2 `openpoints.*`の依存 | 到達するのは62 module（全187のうち）で、hashで記録するのは3ファイルだけ。`openpoints_failed_submodule/`と`weight/`はimportされない。**FPSなどのnative拡張`pointnet2_batch_cuda`は、hashでもrevisionでも固定されない** | 静的確認まで。実機の読込み先は未確認 |
| A3 H4の54行 | 条件別、unit別に集計した。§154.6の数と一致する。**原因は未確定のままで、結論も状態も変えない** | 集計のみ |
| A4 記録と資源計画 | 理論量は計画と一致する。起動時間とpeak RSSは今の記録からは取れない。V2の合成測定は実データの保証に使わない | 見比べのみ |
| B5 P1/P2 | script、launcher、合成の確認を下書きした。pinsへ書く経路はない | 合成の確認は16 case pass（§6.4）。**実読取りとlauncherは未実行、未受入** |
| B6 window不一致 | 集計scriptと合成の確認を下書きした。採否条件ではない | 合成の確認は17＋3 case pass（§6.4）。**実結果には未適用、未受入** |
| B7 E4の上限 | 合計サイズの確認手順まで。上限は実行承認で固定する | **未実行** |

**判断の状況：** J-1〜J-12の推奨はユーザーが採用した（2026-11-06）。**V0の修正範囲に関わるJ-3とJ-4は候補一覧のコードを変える必要があるので、本チャットでは適用せず、修正案を§9.2に載せた。** Policyの変更は行っておらず、これらに必要でもない。

## 1. 開始時の確認と作業の範囲

### 1.1 開始時の確認

`Stage5`で`sha256sum -c ../docs/stage5/s5-19/stage5_s5_19_v0_source_candidate.sha256`を実行し、**98件すべてOK**だった。終了時の結果は§10.2にある。

### 1.2 実行したもの（事実）

依頼の範囲を明確にするため、実行したものを全部書く。

| 種類 | 内容 |
| --- | --- |
| 指定どおり | `sha256sum -c`、新規Pythonの`py_compile`（`PYTHONPYCACHEPREFIX=/workspace/.tmp/s519_static_compile`）、新規shellの`bash -n` |
| **読み取りの補助として実行した（追認済み）** | A2のASTによるimport走査、A3の`summary.json`の集計、A4の`results.jsonl`の抽出、資料付録の○の数と候補一覧の照合を、stdlibだけの短いPythonで実行した。走査用のscriptはscratchpadに置いたもので、リポジトリには入れていない。依頼の「実行は`py_compile`と`bash -n`に限る」は実機が必要なコードの話と解釈して、A2・A3の読み取りの手段に使った。**ユーザーが追認した（J-11）。** このworkspaceのライブラリは実機より意図的に少ないので、`py_compile`と`bash -n`以外の静的確認や実行確認は、環境が原因で失敗することがある |
| 外部の読取り | `Stage5/external/`の読取り（`git rev-parse`、`git log`、`git diff --stat`、`git status`、`ls`、`find`、ファイル内容、`build/`にある`.so`のsha256sum）。`weight/`はファイル名の一覧だけで、中身は読んでいない |

**読取りの副作用（事実）：** `git status`を実行した影響と見られるが、`external/PointNeXt/.git`と`openpoints/.git`のディレクトリのmtimeが本作業中の時刻（08:28、08:29 UTC）に更新された。`index`のmtimeは2026-07-10のまま、追跡ファイルの変更はなく、`openpoints`の`git status --short`は空である。資料§1.1の確認コマンドは`git --no-optional-locks status`にするほうがよい（D-17）。

**行っていないこと：** 実H5、実artifact、S5-18のcheckpoint・provenance、期待値ファイル、`stage5_private_work`、internal_test、`/input`、`/output`、workspace外へのアクセス。S19-6〜8の正式実行、GPU実行、P1/P2の実読取り、E1〜E4、正式学習、commit。本チャットでは新規scriptも実行していない（合成の確認はユーザーが実機で実行した。§6.4）。

### 1.3 確認していない範囲（A1）

| 区分 | 対象 |
| --- | --- |
| 読了 | `stage5/s519/`のうち`adapter`、`comparison`、`config`、`context`、`evaluation`、`inference`、`init`、`loss`、`model`、`presets`、`records`、`rng`、`run_state`、`state`、`trainer`、`video_data`、`runtime`（60行目以降の主要部）。`train_stage5_s5_19.py`、`compare_stage5_s5_19_runs.py`。Policy §3〜6、§7.1〜7.2、§7.4、§7.5、4e-4計画の指定節 |
| 一部のみ | `input_check.py`（前半）、`check_stage5_s5_19_v3.py`（gateの先頭とS5-18読込み）、`check_stage5_s5_19_inputs.py`（1〜300行、396行以降）、検証仕様（§3.9、§4のみ）、A-CMP case（C2関係のみ） |
| **読んでいない** | `evaluation_records.py`、`errors.py`の全体、`infer_stage5_s5_19.py`、`train_stage5_s5_19.sh`の全体、`evaluate_stage5_geometry.py`の`diagnose-s519`、`stage5/geometry/*`、V1・V2のcase本体、Policy §1〜2・§7.3、検証仕様のその他の節 |

全体監査の代わりにはならない。**ここに差異がないことは、差異がないことの証明ではない。**

## 2. A1：Policy・検証仕様とコードの事前照合

監査資料§3の対応表に沿って読んだ。すべてコードで確認した。動作は実行していない。

| 実装 | Policy | 照合した内容 | 結果 |
| --- | --- | --- | --- |
| `rng.py` | §7.2.3 | `["s519-init-v1",seed,role,dims]`の空白なしJSON、SHA-256先頭8byte、big-endian、mod 2^63 | 差異なし |
| `video_data.py` | §3.5、I-5 | 全動画の訪問、`window_id`順、`randperm`、K=2、端数group、Datasetの固定条件 | 差異なし |
| `adapter.py` | §4.1、I-1、I-3、I-4、I-9 | リストのコピー、SA3の先取り、256・768の停止、形状からのmask、段ごとのFP | 差異なし |
| `context.py`、`init.py` | §5.1、§5.4、§3.6、§7.2.3 | tokenizer、mean、MHA、post-norm、fusionのout-of-place、乱数の消費順、bound、zero-init | 差異なし |
| `presets.py`、`config.py`、`model.py` | §5.5、§7.2.1、§7.2.5 | 理論parameter（4,224、8,352、12,704、5,280等を式で確認）、上書きの拒否、hash、学習契約の項目 | 差異なし。コメント1件（D-12） |
| `state.py` | §3.6、§7.2.4、§7.2.5 | hash→load、key完全一致、shape・dtype・有限性、strict、resume照合 | 差異なし |
| `loss.py`、`trainer.py` | §3.1〜3.5、I-6 | `S_v`・`Z_v`、1回の除算、clip、skip、端数、epoch全体の0 | 式は差異なし。LRの記録（D-13） |
| `evaluation.py` | §6.1、§6.2、§6.5 | 2列argmax、float32/64、未定義の規則、`vote≥2`の分母 | 差異なし。`all`群はignore点を含む（§6.5の記述と矛盾はしない。B6に明記） |
| `run_state.py` | §6.3、§7.2.5、§7.5.3 | manifestを最後に公開、同値は最早epoch、復元順、保持 | 差異なし |
| `train_stage5_s5_19.py` | §7.2.5、§7.4 | 起動順、新規開始とresume、資源停止 | 変更設定の来歴（D-04）、起動時間（D-14） |
| `comparison.py` | §6.3〜6.6 | Q、改善、非悪化、TP0、Frame、遠隔FP、P0幾何、退化、代表、C2追加効果、最終選択。閾値はPolicyどおり | 数値は差異なし。優先順の疑問（D-03）、退化の記録（D-05） |
| `compare_stage5_s5_19_runs.py` | §6.3〜6.6 | 入力の抽出、幾何の照合、共有出力 | 27 run間の一致を見ない（D-02）、共有表（D-06） |
| `runtime.py` | §7.2.5、§7.4.3 | RAM 0.20、disk 1.25、RNG、来歴 | 来歴の範囲（D-07、D-08）、RSS（D-15） |
| `input_check.py` | 報告書§31.3等 | 前半のみ | 全体は未照合 |

資料付録の集計は機械的に確かめた。○の数はV1 74、V2 82、A-CMP 75、V3 89、4e-4 93で資料§7.1と一致し、付録98行の集合は候補一覧と一致する。`stage5/s519/`は21ファイルで資料§2と一致する。

## 3. A2：`openpoints.*`内部の依存

### 3.1 調べた方法と範囲

Stage5から参照される`openpoints.models`、`openpoints.models.backbone.pointnext`、`openpoints.models.build`を起点に、ASTでimportを推移的に追跡した（関数内のimport、親packageの`__init__`を含む）。**静的な走査であり、実機のimportは行っていない。**

### 3.2 結果（コードで確認）

| 項目 | 結果 |
| --- | --- |
| 到達するmodule | **62／187**。うち61はimport時に実行され、1つ（`models/backbone/resnet`）は関数内だけ。到達するのは`models`、`models/layers`、`models/backbone`の各backbone、`models/classification`、`models/reconstruction`、`models/segmentation`、`loss`、`transforms`、`utils`、`cpp` |
| hashで記録する3ファイルとの差 | 到達する62のうち59はファイルhashの対象外で、revisionの記録に依存する（`models/layers/*`のsubsample、group、upsampling、local_aggregation、conv、normなど計算に関わるものを含む） |
| 解決できないimport | `openpoints.models.layers.layer3d`のみ。`layers/group.py:365`の`if __name__ == "__main__":`の中で、到達しない |
| importの動的な経路 | `importlib`、`__import__`、`exec`はない。`eval`は`backbone/pointnext.py:351,524`（設定のblock名を同じmodule内で解決）と`transforms/transforms_factory.py:50`（`compose_fn`）。`torch.load`は`utils/ckpt_util.py`だけで、Stage5の経路では`s519/`・`pointnext_s_segmentor.py`・`base_seg.py`・`build.py`からの呼出しはない（grepで確認） |
| import時の副作用 | 到達するmoduleのmodule直下に、seed、`environ`、`sys.path`、`backends`、`set_default`を変更する文はない。`debug_invvit.py`の`sys.path.append`は到達しない。`kmeans.py`のものは`__main__`の中 |
| 第三者パッケージ（無条件のimport） | torch、numpy、scipy、sklearn、easydict、multimethod、shortuuid、termcolor、yaml、`distutils`（`layers/conv.py:1`） |
| 条件付き | `wandb`、`socket`（関数内）、native拡張の`chamfer`、`pointnet2_batch_cuda`（try／except） |
| `distutils` | Python 3.12で削除されたもの。V2の記録はPython 3.11.15で、現状は問題にならない（記録で確認） |

### 3.3 `openpoints_failed_submodule/`と`weight/`

| 対象 | 中身（名前のみ） | importの経路 |
| --- | --- | --- |
| `openpoints_failed_submodule/` | `.git`（gitfile）だけ。Pythonファイルなし | **入らない。** 誰もimportしない |
| `weight/` | `s3dis-seg/`、`pointnext-s/`のcheckpointとログ。Pythonファイル0 | **入らない。** 参照は`checks/s3dis/`、`checks/transfer/`、`checks/inspection/`の過去のscriptだけで、S5-19のコードにはない |

`pointnext_s_segmentor.py:44-45`は`external/PointNeXt`を`sys.path`の先頭に入れる。そのため同じ階層の`tools`、`tests`、`data`、`script`、`docs`、`examples`、`metadata`、`notebooks`、`cfgs`、`pointnext_official`も理論上はimportできる。`stage5/`、Stage5直下の`*.py`、`checks/**/*s5_19*.py`を走査した範囲では、これらをimportするものはない。第三者パッケージの中は確認していない。

### 3.4 native拡張（D-01）

PointNeXt-Sの経路はFPSとball queryで`pointnet2_batch_cuda`を呼ぶ（`layers/subsample.py:8,96`、`layers/group.py:10`）。encoderの既定は`sampler='fps'`（`backbone/pointnext.py:94,136`）である。`build/`はOpenPointsの`.gitignore:22`で除外されており、**ファイルhashの対象でもrevisionの対象でもない。** ソースの`.cu`はrevisionで固定されるが、ビルド物とビルド条件は固定されない。

| 確認 | 結果 |
| --- | --- |
| workspaceの`build/`にあるもの | `pointnet2_batch_cuda.cpython-311-x86_64-linux-gnu.so`、SHA-256 `b5be00ae267632eb2dcad4bf88328056faec6ed449804561e2bc3c3c65ae293d`、2026-07-10。**観測値であり、実機で読み込まれるものとは確認していない** |
| 読込み先 | **未確認。** `build/lib…`は`sys.path`にないので、実際の読込み先は環境のsite-packages等の可能性がある。`pointnet2_cuda.egg-info`があることだけは確認した |
| `openpoints`の解決先 | **未確認。** `sys.path`の先頭に入るので通常は`external/`のものだが、別のものが先にimportされている場合は変わる |
| 拡張がない場合 | `cpp/pointnet2_batch/__init__.py`は代替objectへ差し替え、使用時にImportErrorを出す。静かに別の処理へ切り替わる経路ではない（コードで確認） |

**実機での確認コマンド（実行していない。ユーザーの指示があるまで実行を前提にしない）：**

```bash
cd /mnt/data/3d_projects/models/Stage5
git --no-optional-locks -C external/PointNeXt rev-parse HEAD
git --no-optional-locks -C external/PointNeXt/openpoints rev-parse HEAD
git --no-optional-locks -C external/PointNeXt/openpoints status --short
/home/kodaira/anaconda3/envs/dualtrack311/bin/python - <<'EOF'
import hashlib, sys
sys.path.insert(0, "external/PointNeXt")
import openpoints, pointnet2_batch_cuda as native
print("openpoints", openpoints.__file__)
print("native", native.__file__, hashlib.sha256(open(native.__file__, "rb").read()).hexdigest())
EOF
```

### 3.5 treeの同一性（読取りで確認）

`db31e0d^{tree}`と`HEAD^{tree}`はともに`42834d4120c6bd7ba8d767651cbd83acc92af9d8`で、`git diff --stat db31e0d HEAD`は空である。`c237b59`は`db31e0d`を取り込んだmerge commitである。資料§1.1の「treeの同一性は今回確かめていない」を更新できる（§12）。

## 4. A3：V2 H4の54行の集計

**対象：** `.tmp/s5_19_verify/v2_runs/20261105T141026Z/summary.json`の`review_required.h4`。**原因は未確定のまま。本節は結論も状態も変えない。§155は追加診断を求めておらず、本節はその求めに応じたものではない。** 全行の分母は§154.6の882行で、今回は再計算していない。

**§154.6との照合（記録で確認）：** ID別の26・21・4・2・1、unit別の32・7・5・5・3・1・1、比の区分44・9・1、最小1.51、中央値1.75、最大3.77は一致する。

### 4.1 条件×unit

| 条件 | encoder_stage1 | decoder_FP2 | decoder_FP3 | whole | context_tokenizer | context_block | context_fusion | 計 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 | 4 | 0 | 0 | 1 | 0 | 0 | 0 | 5 |
| C1-1 | 2 | 1 | 0 | 0 | 0 | 0 | 0 | 3 |
| C1-2 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| C1-3 | 4 | 1 | 1 | 1 | 1 | 0 | 1 | 9 |
| C1-4 | 4 | 0 | 1 | 0 | 2 | 0 | 0 | 7 |
| C2-1 | 3 | 1 | 1 | 1 | 0 | 0 | 0 | 6 |
| C2-2 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C2-3 | 4 | 0 | 1 | 1 | 1 | 1 | 0 | 8 |
| C2-4 | 4 | 0 | 3 | 1 | 1 | 0 | 0 | 9 |
| **計** | **32** | **3** | **7** | **5** | **5** | **1** | **1** | **54** |

### 4.2 ID×unit、経路×unit

| 区分 | encoder_stage1 | decoder_FP2 | decoder_FP3 | whole | context_tokenizer | context_block | context_fusion | 計 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V-SR-2 | 17 | 1 | 1 | 5 | 1 | 0 | 1 | 26 |
| V-VID-1 | 15 | 2 | 4 | 0 | 0 | 0 | 0 | 21 |
| V-ADP-3 | 0 | 0 | 1 | 0 | 3 | 0 | 0 | 4 |
| V-GRAD-2 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 2 |
| V-GRAD-4 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 |
| 経路Q（本番標本3） | 16 | 2 | 5 | 5 | 4 | 1 | 1 | 34 |
| 経路R（本番標本5） | 16 | 1 | 2 | 0 | 1 | 0 | 0 | 20 |

### 4.3 ID×条件

| ID | C0 | C1-1 | C1-2 | C1-3 | C1-4 | C2-1 | C2-2 | C2-3 | C2-4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V-SR-2 | 3 | 2 | 2 | 6 | 3 | 3 | 1 | 3 | 3 |
| V-VID-1 | 2 | 1 | 2 | 3 | 2 | 3 | 2 | 3 | 3 |
| V-ADP-3 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 2 |
| V-GRAD-2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 |
| V-GRAD-4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |

**読むときの注意（事実のみ）：** ID別の行数は測定の型ごとのunit数と条件数に依存し、§154.6の全行数も異なる。経路と本番標本の数は完全に対応する（Qは常に3、Rは常に5）ので、この表だけでは経路と標本数を切り分けられない。**傾向の説明はしない。**

## 5. A4：既存の記録と資源計画の見比べ

**V2の合成測定を実データの所要時間や資源の保証へ一般化しない（§181 V0-5）。** 下の表は記録どうしの照合である。

| 項目 | 計画（S6-5、Policy §7.4） | 記録（V2 run `20261105T141026Z`、記録で確認） | 見比べの結果 |
| --- | --- | --- | --- |
| GPU総容量 | torch総メモリ約31.35 GiB | `total_bytes` 33,665,581,056（= 31.35 GiB）、RTX 5090 | 一致 |
| 実効余裕 | 10%以上 | `m_safe` 3,366,558,106 byte、`margin_effective` 23.55〜28.29 GB（全9条件） | 基準との関係はV-CAP-1のとおり。合成Lの値 |
| peak reserved | R-3は3.89／5.71／8.12 GiB（C0とC2位置1・2のみ） | §154.7は4.30〜9.02 **GB** | **単位が違う**（GBとGiB）。比べるときは換算が必要（9.02 GB ≒ 8.40 GiB）（D-16） |
| 時間 | R-3の2.79秒／window、学習のみの暫定外挿約11 GPU日 | V-CAP-2は2.746〜2.787秒／window（全9条件、30 window×2 group、記録のみ） | 近い値だが、**実データの時間の裏付けにはしない。** 記録の`note`も「not a real-data time」である。実データの時間は正式初期9epochで測る |
| 理論量 | 学習340,200、validation 46,980、訪問77,760／9,720、更新38,880 | — | 式を再計算して一致（630×540、87×540、144×540、18×540、72×540）。新しい測定ではない |
| RAM | 監視時点でavailable／total≥0.20 | 実装は0.20（コードで確認） | 一致。**RAMの実測はV2にない** |
| disk | free≥1.25×残り | 実装は1.25。`estimate_remaining_bytes`は構成要素別 | 一致。**checkpointの実サイズは未測定** |

**今の記録から取れないもの（コードで確認）：**

| 項目 | 計画の要求 | 現状 | 差異 |
| --- | --- | --- | --- |
| run起動・復元の時間 | Policy §7.4.2「run起動・復元は別記」、S6-5 §4.2「初回構築…を分ける」 | `attempt_start`はDatasetとmodelの構築の後（`train_stage5_s5_19.py:349`）で、その前の時刻の記録がない | D-14 |
| CPU RAMのpeak | S6-5 §4.4「入力コピー…を含む実測」 | epoch境界の`VmRSS`だけ（`runtime.py:136`）で、`VmHWM`はない | D-15 |
| sanity3の時間 | S6-5 §4.3「学習時間とは別に記録」 | `seconds.validation`はsanity3を含むが、`metrics.json`の各splitの`seconds`から分けられる | 差異なし |

**4e-4計画の上限との関係：** E3の60分とE4の仮120分は、V2の秒／windowから導かれたものではなく、V2は勾配つきの学習処理の測定である。推論の時間に転用しない。

## 6. B：新規ファイルの下書き

**すべて未受入。** 合成の確認だけをユーザーが実機で実行した（§6.4）。P1/P2の実読取り、launcher、実結果への適用は未実行で、受入と実行は監査の後である。

### 6.1 B5：P1/P2の準備script

ファイル：`checks/real_h5/check_stage5_s5_19_prepare.py`、`.sh`、`checks/dummy/check_dummy_s5_19_prepare.py`

| 項目 | P1 | P2 |
| --- | --- | --- |
| 対象 | 期待値ファイル | S5-18 arm A runの`run_provenance.json`、`checkpoint_epoch_0020.pt`（runの定義は`check_stage5_s5_19_v3.S5_18_RUN`を使い、複製しない） |
| 開くもの | `train_stage5.sh`、S5-18 launcher（テキスト）、pins（hashのみ）、期待値ファイル（**hashのみ。JSONとして解釈しない**） | split契約とmanifest（listとH5は開かない）、pins（hashのみ）、provenance（解釈する）、checkpoint（hash、その後CPUで読み`epoch`と`config`を確認） |
| 確認すること | S5-18 launcherの参照先との一致、`train_stage5.sh`が同じ変数を受けること、heredocのhash固定、通常ファイルであること、SHA-256、過去のhash（`none`または64桁を明示的に指定） | `load_run_provenance`、`checkpoint_entry`、`verify_checkpoint`、`verify_run_contract`、S5-19のcheckpointの拒否、epoch 20、`v3.check_s5_18_config` |
| 共有（列挙のみ） | hash、各確認の真偽、`independent_past_hash`（`matched`／`none_recorded`／`mismatch`）、pinsのhashと不変の真偽 | hash、epoch、各確認の真偽、pinsのhashと不変の真偽 |
| 領域Aだけ | path、サイズ、mtime | runのpath、checkpointのentry、サイズ |
| 上限（§6.7、optionなし） | 10分、private 100 KB、shared 100 KB、GPUなし | 同じ |
| 出力先 | `.tmp/s5_19_verify/prepare/<UTC>/summary.json`、`stage5_private_work/s5_19_v3/<UTC>/p1/` | 同じ（`p2/`） |
| 停止コード（既存の`FAILURE_CODES`のみ） | `teacher_expected_missing`、`teacher_expected_mismatch`、`teacher_rules_mismatch`、`pins_invalid` | `contract_unresolved`、`role_identity_mismatch`、`provenance_rejected`、`checkpoint_rejected`、`s5_19_checkpoint_refused`、`checkpoint_config_mismatch`、`pins_invalid` |

**設計の要点：**

- `s5_19_real_common.py`の方式（子processで作業、親だけが共有側へ書く、`rc.fields`の列挙、例外文は端末へ出さない）をそのまま使う。**共有コードは変更していない。** 新しい停止コードも加えていない。
- **pinsへ書く経路はない。** hashを取るだけで、前後の不一致は`pins_invalid`で停止する。合成の確認で、書込みに関わる行にpinsの名前がないことも見る。
- 親は、子が成功と報告しても全確認が真でなければ`child_failed`にする。
- launcherは`CONFIRM_S5_19_PREPARE=<同じ段階>`を要求し、`env -i`で起動する。
- **K3：** P1のhashは観測値で、S5-18当時の同一性の証明ではない。過去のhashがなければ`none_recorded`と記録するだけで、合格の根拠にしない。pinsの記入は§10.2の手順のままである。
- 過去の独立したhash：`docs/`で`teacher_preflight_expected_162`と64桁のhashが同じ行にあるものは見つからなかった（同じ行に限った検索で、網羅的な証明ではない）。§156の記載と矛盾しない。

**実機での合成の確認（結果は§6.4）：** `CUDA_VISIBLE_DEVICES="" python checks/dummy/check_dummy_s5_19_prepare.py; echo "exit=$?"`

### 6.2 B6：window不一致の集計（S19-11の必須報告）

ファイル：`checks/real_h5/summarize_stage5_s5_19_window_disagreement.py`、`checks/dummy/check_dummy_s5_19_window_disagreement.py`

| 要求（Policy §6.5、管理書） | 実現 |
| --- | --- |
| 複数windowから予測された点だけが分母 | `evaluation.py`の`vote_count≥2`の値を読む。**単独予測点を加えない。** 点が0なのに値がある入力（0埋め）は`zero_filled_value`で停止、M=1の動画に対象点があれば`single_window_point_counted`で停止 |
| 骨確率max−min、陽性／陰性が両方ある点の割合 | `spread_mean`、`spread_median`、`mixed_rate`（pool）。動画別は`video_*` |
| GT陽性／陰性別 | `all`、`gt_positive`、`gt_negative`。**`all`はignore点を含み、両群の和にならない**（`evaluation.DISAGREEMENT_GROUPS`） |
| 動画別の平均・中央値・対象点数 | 動画の値の平均と中央値、対象点の数。**対象点のある動画だけで計算し、0を平均に入れない。** 対象のない動画は件数で示す |
| M=1／M≥2の層別 | `all`、`M1`、`M2plus`。M=1は定義上`points=0`でnull、理由つき |
| 全27runの固定epoch | epoch 5、10、20のみ読む。`metrics.json`を各epoch manifestのhashと照合する。**manifestのchain自体は`verify_run`の役割で再確認しない（stdlibに留めるため）** |
| 同位置4組 | C1-kとC2-k、同seed差。採否にかかわらず常に出す |
| 採否に使わない | 閾値、判定、改善の語はない。`meaning`に明記し、合成の確認でkey名を検査する。比較CLIはこの出力を読まない |
| 欠測 | runや epochの欠けは`missing`に載せ、終了code 4。平均は算出せずnull |
| 共有の境界 | 列挙schemaで検証し、動画の行、h5 index、pathを出さない。動画別の行はprivateのみ（J-9） |
| validationとtrain_sanity | 別の表で、混ぜない（§6.2） |

**動画別の行の検算：** `evaluation.py`が書く集計と動画別の行から再計算した値が一致しなければ`aggregate_differs_from_per_video`で停止する。

**合成データの確認（結果は§6.4）：** 手計算の点表（ヘッダのdocstring）から`metrics.json`を作る。分母が8ではなく5であること、平均が.26で.1625ではないこと等を17 caseで見る。stdlibのみで実データを読まない。手計算の形式は`evaluation.py`を読んで合わせた。J-8により、実際の`split_metrics`へ同じ手計算の表を通して照合する`checks/dummy/check_dummy_s5_19_window_disagreement_writer.py`（3 case、torchが必要なので実機用）を追加した。結果は§6.4。

```bash
python checks/dummy/check_dummy_s5_19_window_disagreement.py; echo "exit=$?"
CUDA_VISIBLE_DEVICES="" python checks/dummy/check_dummy_s5_19_window_disagreement_writer.py; echo "exit=$?"
```

### 6.3 B7：E4の上限の見積り手順

**ここで示すのは手順まで。上限の値は決めない。実行承認で固定する（§6.7）。** 実機で実行する。

**手順1：合計サイズの確認（H5の中身は読まない。`stat`のみ。pathは出力しない）**

```bash
SPLIT_DIR=/mnt/data/3d_projects/stage5_splits/s5_16_step0_bprime
cat "${SPLIT_DIR}/train_core_144.txt" "${SPLIT_DIR}/validation_18.txt" \
  | grep -v -E '^[[:space:]]*(#|$)' \
  | xargs -d '\n' stat -L -c '%s' 2>/dev/null \
  | awk '{n++; s+=$1; if ($1>m) m=$1} END {printf "files=%d total_bytes=%d total_GiB=%.3f largest_GiB=%.3f\n", n, s, s/2^30, m/2^30}'
```

- **`files=162`を確認する。** 違えば（読めないファイルや相対path等）、値を使わず報告する。`read_path_list`は相対pathをlistのディレクトリ基準で解決するが、上のコマンドは解決しない。実機のlistが絶対pathであることは未確認。
- 出力は集計の1行だけで、動画のidentityを含まない。`2>/dev/null`は失敗文のpathを出さないためである。

**手順2：見積りの式（値は入れない）**

```
T_E4 ≈ T_contract + 2 × (B / R_hash) + T_rules + T_finalize
```

| 記号 | 内容 | 状況 |
| --- | --- | --- |
| `B` | 手順1の`total_bytes` | 実機で確認 |
| `R_hash` | 実機のSHA-256の読取り速度。`input_check.file_sha256`は1 MiB単位の逐次処理で、並列にしない | **未測定** |
| `T_rules` | heredocの実行時間（指定のkeyだけを読む） | **未測定。** S5-18のpreflightの実績があれば参考になるが、私は読んでいない |
| 係数2 | 手順4と手順6の2回 | 計画§4 |

**注意：** 2回目はOSのキャッシュで速くなり得るので、1回目の速度を基準にする。これは計画ではなく私の注意書きで、未測定である。`--walltime_minutes`は1〜1440の整数で、launcherの`S5_19_E4_WALLTIME_MINUTES`から受ける（コードで確認）。超過時は`walltime_exceeded`で、再実行も延長もしない。

**手順3：** ユーザーが`total_bytes`と`largest_GiB`を提出し、管理チャットが実行承認で上限を固定する。`R_hash`の測定方法はJ-10。

### 6.4 合成の確認の実機結果（2026-11-06）

ユーザーが§11のコマンドを実機で実行した。**全36 caseがpass、3本ともexit 0で、下書きの修正は不要だった。** 開発時の確認であり、受入でも正式な検証でもない。

| script | case | 結果 | exit |
| --- | ---: | --- | ---: |
| `check_dummy_s5_19_window_disagreement` | 17 | 全pass | 0 |
| `check_dummy_s5_19_window_disagreement_writer` | 3 | 全pass | 0 |
| `check_dummy_s5_19_prepare` | 16 | 全pass | 0 |

**記録：** `.tmp/log_261106_parallel_selfchecks.log`（3,563 byte、SHA-256 `3c6adda95f97e013848890a86946668b2fa9510246b400d3610e63d34c982f5a`）。Traceback、warningはない。`[P1] stopped …`の4行と`[P2] stopped …`の1行、`[P1] passed`の1行は、親の動作と引数の拒否を確かめるcaseの固定の進行行で、想定どおりである。

**対象sourceの特定の限界：** ログにはsourceのhashがない。対象ファイルの更新時刻はログ（09:08 UTC）より前で、その後は変更していない。参考として現在のSHA-256を示す。

| ファイル | SHA-256（現在の値） |
| --- | --- |
| `checks/real_h5/check_stage5_s5_19_prepare.py` | `665245240f69d14fd31691d00293cebc66f7b82c858174e0e96a4400c77d43f6` |
| `checks/real_h5/check_stage5_s5_19_prepare.sh` | `fa82c24955117db22aace90138b7623782aa72744c29c1c360540151b7f3b043` |
| `checks/dummy/check_dummy_s5_19_prepare.py` | `95150630d1bb9ff4076041c4646393f8caabf550133a2d882e76ae8e0f420d59` |
| `checks/real_h5/summarize_stage5_s5_19_window_disagreement.py` | `77589491d4aa76ab991618858d34f957a6944011cf529743ff15c8d012ce2bdc` |
| `checks/dummy/check_dummy_s5_19_window_disagreement.py` | `3ffc30daed3442329730793d080ecce48c2c77ead461ff040a87d04221b8b41e` |
| `checks/dummy/check_dummy_s5_19_window_disagreement_writer.py` | `82df843d10aeea4b1a3a28ab25278524dbc2982f268795675cc97ce17fe4f5c1` |

**確認できたこと（合成データの範囲）：**

- window不一致：手計算の表どおりの値になり、単独予測点が分母に入らず、0埋めや集計の不一致で停止する。実際の`split_metrics`の出力をそのまま読め、手作りの形式とkeyが一致する。
- P1/P2：段階の処理の停止コード、pinsを書かないこと、親のschemaによる共有の制限、`v3.check_s5_18_config`との接続。

**このrunで通っていない経路（コードで確認）：**

| 経路 | 理由 | 確認される時点 |
| --- | --- | --- |
| `check_stage5_s5_19_prepare.sh` | 合成の確認は呼ばない（`bash -n`のみ） | 実読取り |
| `worker_main`と`main`の親子の起動 | 段階の処理は同じprocessで呼び、親の確認は偽の子を使う。`main`は引数の拒否までを通る | 実読取り |
| `_active_contract`、`_load_checkpoint_cpu` | 合成の確認で差し替えた | P2の実読取り |
| 実際のS5-18 launcherと`train_stage5.sh`の照合 | 合成の確認は同じ形の合成ファイルを使う（実ファイルの該当行はgrepで確認済み） | P1の実読取り |
| 集計の実結果への適用、`run_state`が実際に書くmanifestとledger | 合成のrunは最小の形を手で作った（コードを読んで合わせた） | 学習のrunの後 |

実読取りで初めて通る経路があるので、**P1/P2で失敗しても自動で再実行せず、固定コードを見て判断する。**

## 7. 差異・不具合の一覧（**すべて修正していない**）

重要度は実行の妨げと影響の範囲で私が付けた暫定のもので、判定は管理チャットが行う。

| ID | 重要度 | ファイルと行 | 内容と根拠 | 影響 | 提案 |
| --- | --- | --- | --- | --- | --- |
| D-01 | **中** | `external/.../layers/subsample.py:8,96`、`layers/group.py:10`、`openpoints/.gitignore:22` | FPSとball queryのnative拡張がhashでもrevisionでも固定されない（§3.4）。§181.3の外部依存の確認の抜け | 同じrevisionでも別のビルドで動き得て、run間で気づけない | J-1 |
| D-02 | **中** | `compare_stage5_s5_19_runs.py:134-139` | 比較CLIは`run.json`の値を、そのrun自身のmanifestと照合するだけである。preset、seed、splitは期待値と比べるが、**同seedの`training_contract_sha256`の一致、presetごとの`active_sha256`の一致、27 run間のコード（`code`）の一致を見ない。** Policy §7.5.4は旧評価と修正評価を混ぜないとする。A-CMP-12の`identity_mismatch`も同じ3項目（計画§5） | 別のコードや契約で作ったrunが比較へ気づかれず入り得る | J-4 |
| D-03 | **中（疑問点）** | `comparison.py:505-509` | C2対C1で、ある固定epochが`deteriorated`、別のepochが`undetermined`のとき`not_satisfied`となりC1を選ぶ。同じepoch内なら`undetermined`（`:337`）、C0比較なら`established`で`undetermined`（`:466-468`）。Policy §6.4（K1）は「C2対C1でも同じ規則」「別の必須未定義があれば失敗理由を保持した判定不能」とする。**一方、S19-4d-R3の指摘と修正（報告書§37、§38。既知の値で成否が決まるものは`not_satisfied`）と4e-5計画§5の`not_satisfied`は受入済みで、不具合と断定しない。** A-CMP-9の`_undetermined_vs_c1`はこの組合せを含まない | まれな条件で最終選択が変わる | J-3 |
| D-04 | 低 | `train_stage5_s5_19.py:302,343-344` | Policy §7.2.5は「変更は来歴へ記録する」。実際は`_log`で表示するだけで、`--verbosity quiet`なら何も残らず、`attempt_start`にも載らない。epoch 1完了前の再開始（`restart_before_first_epoch`）の経路では戻り値を捨てる | 出力先の変更の履歴が残らない。計算には影響しない | `attempt_start`へ`changed_settings`を追加 |
| D-05 | 低 | `comparison.py:475-476` | Policy §6.5「各seedで…持続的な退化として記録する」。実際は非悪化と改善を通った候補だけを計算し、C0、不採用、判定不能の開始時点が出ない。採否の判定には影響しない | S19-11の報告に不足 | J-12 |
| D-06 | 低 | `compare_stage5_s5_19_runs.py:157,175-177` | Policy §6.3の比較表「全9条件の結果」、補助bestの別表。共有JSONにpooled APの条件別の値（差のみ）と`aux_best`がない。privateにはある。CLIのコメントどおり表示は最小で、§7.5.1は表示の整形を後回しにできるとする | S19-11の報告に追加作業 | J-12 |
| D-07 | **中** | `runtime.py:209-210` | run・checkpointの`code`は本体リポジトリの`git_state`だけで、`external/`のrevisionがない。資料§1.1は実機で別途記録する案 | run単体の記録からbackboneのrevisionを特定できない | J-1 |
| D-08 | **中** | `runtime.py:39-53,182-189` | runごとの`source_sha256`は34ファイルで、候補のうち本番30ファイルが対象外（§7.1）。例：`stage5/training/losses.py`、`h5_io.py`、`label_policy.py`、`split_contract.py`、`build.py`。V0-2の補強は検証の記録だけが対象で、run自体の記録は変わっていない。dirtyでないcommitなら`git`で特定できるが、`external/`の`build.py`は別 | 未コミットで動かすとrun単体で特定できない | J-2 |
| D-09 | **中** | `check_stage5_s5_19_v3.py`、`.sh`（`git`、`dirty`の語なし） | 4e-4計画§10.3「commit済みでdirtyでないことを確認（E1の前）」。V3はgitの値を記録せず拒否もしない。`input_check`も記録だけ。手順で確認するなら手順書が必要 | §10.3の条件が機械的に守られない | J-2 |
| D-10 | 低 | 4e-4計画§6.7と§10.1 | §6.7は「P1は期待値ファイルのhashのみ」、§10.1は領域Aに`bound_to`の生値。後者はJSONの解釈が必要 | 計画の内部の差。下書きはhashのみ | J-5 |
| D-11 | 低 | 4e-4計画§10.1、`train_stage5.sh:98`、`run_stage5_s5_18_arm.sh:47` | 「`train_stage5.sh`の参照先」とあるが、同script側の既定は空で、pathは`run_stage5_s5_18_arm.sh`にある。下書きはlauncherの値と照合する | 文言のみ | 計画の文言を修正 |
| D-12 | 低 | `comparison.py:14-15`、`config.py:235-244` | コメントは「CLIはmeasured TOTAL（共通backboneを含む）を渡す」。実際の`module_parameter_counts`は`s519_context`だけを数える（追加分そのもの）。順序は同じで判定に影響しない | コメントの誤り | コメントを修正 |
| D-13 | 低 | `trainer.py:91-94` | Policy §3.4「LR・epochを記録」。epochの記録にLRがない。契約と`check_optimizer`で1e-3に固定され、checkpointのoptimizer stateにはある | 実害は小さい | 記録に追加、または現状維持を明記 |
| D-14 | 低 | `train_stage5_s5_19.py:349` | §5の表。起動・復元の時間がledgerから取れない | S19-9の予算確認で別途必要 | process開始の時刻を記録、またはlauncherの時刻を使う |
| D-15 | 低 | `runtime.py:136-144` | §5の表。`VmHWM`がない | peak RAMが不明 | 必要なら`VmHWM`を追加 |
| D-16 | 低 | 報告書§154.7とS6-5 §1 | GBとGiBの混在 | 比較時の誤読 | 単位を明記 |
| D-17 | 低 | 監査資料§1.1 | 確認コマンドの`git status`は`.git`のmtimeを変えると見られる（§1.2） | 「読み取りのみ」の説明と少しずれる | `--no-optional-locks`を付ける |
| D-18 | 低 | 報告書§182.1、`runtime.py:39-53`、`check_dummy_s5_19_v1.py:61` | 「`build.py`と`base_seg.py`（`runtime.SOURCE_FILES`に既にある）」とあるが、`runtime`にあるのは`base_seg.py`と`pointnext.py`で、`build.py`はない | 文言のみ | §182の記述を訂正（履歴の扱いは本体チャットの判断） |
| D-19 | 低 | 監査資料§3の表 | 要約のため一部の節を省く（`context.py`の§5.4、`loss`・`trainer`の§3.2・§3.5・I-6、`video_data`のI-5・§6.1など） | 監査の入口として少し不足 | 表に追記 |

## 8. 下書きの実装上の留意点

| 事項 | 内容 |
| --- | --- |
| `git_dirty` | **新規6ファイルと本報告書は未コミットで、`git status --short`に出る。** `prov.git_state`の`dirty`は、commitされるまで真になる（今の作業ツリーは元から真） |
| P2のimport | workerで`check_stage5_s5_19_v3`をimportする（`check_dummy_s5_19_v2`へ連鎖する）。合成の確認ではimportが成功した。torchのない環境での動作は確かめていない |
| `load_checkpoint` | `infer_stage5.load_checkpoint`は`weights_only`を指定せず`torch.load`する。V3のE3と同じ呼び方で、実機のtorch 2.7.1では既定の`weights_only=True`（記録とtorchの既定から。実行では未確認）。形式が合わなければ`checkpoint_rejected`で止まり、読込みを緩めない |
| 合成の確認の表示 | `check_dummy_s5_19_prepare.py`の出力には、固定の進行行`[P1] stopped …`が混ざる |

## 9. 判断事項

**2026-11-06にユーザーが全項目の推奨を採用した。** 判断はこのチャットでユーザーが行い、本体の実装チャットへは結果を最後に伝達する。Policyの変更はこのチャットでは行わず、必要になればユーザーへ共有して、本体チャットと管理チャットへの伝達の後に判断する。今回の採用に必要なPolicyの変更はない（J-3は既存の§6.4の文言に沿う実装の変更である）。

### 9.1 採用した内容と反映の状況

| ID | 反映の状況 |
| --- | --- |
| J-1、J-2 | 実行手順の事項。S19-6以降の手順へ入れるのは本体チャット（§12）。コードは変更なし |
| J-3、J-4 | **候補一覧のコードの変更が必要なので未適用。** §9.2の修正案を本体チャットへ渡す |
| J-5、J-6、J-7 | 下書きが既にこの内容（P1はhashのみ、provenanceは複製しない、過去のhashは明示の指定） |
| J-8 | 結合caseを追加し、実機で3 case pass（§6.4）。受入は監査の後 |
| J-9 | 下書きが既にこの内容（共有は集計のみ） |
| J-10 | 追加の読取りをしない。上限は`B`から保守的に実行承認で決める。§6.3の手順のまま |
| J-11 | 補助の実行は追認された。合成の確認はこの環境で実行していない |
| J-12 | 比較CLIは変えない。S19-11の集計scriptは未作成で、残作業である |

### 9.2 J-3、J-4の修正案（**未適用、`py_compile`も未実施**）

**J-3：`comparison.py`の`c2_extra_effect`（現行506〜511行を置き換える。505行の`statuses`は残す）**

```python
    if not numeric:
        status = "not_satisfied"   # the numeric conditions alone already decide it
    elif any(s == "undetermined" for s in statuses.values()):
        status = "undetermined"    # non-deterioration against C1 not established; failed epochs stay in non_deterioration_vs_c1
    elif any(s == "deteriorated" for s in statuses.values()):
        status = "not_satisfied"
    else:
        status = "satisfied"
```

- 変わるのは「数値条件は満たし、あるepochが`deteriorated`、別のepochが`undetermined`」の場合だけで、`not_satisfied`から`undetermined`になる。失敗の情報は`non_deterioration_vs_c1`に残る。
- **数値条件が不成立の場合は`not_satisfied`のままとする（ユーザーの判断、2026-11-06）。** 必須未定義を解消しても結論が変わらないためである。
- 確認：A-CMP-9の`c2_undetermined_vs_c1`のverdictへ、この組合せのkeyを追加する。**case名を増やさないので、12 ID・67 caseとcatalogは変わらない。**
- 文書：4e-5計画§5（C2対C1の説明）へ同期する。

**J-4：`compare_stage5_s5_19_runs.py`**

```python
# load_run: after the identity check, keep what the comparison between runs needs
    result["identity"] = identity

def check_run_consistency(results) -> None:
    """Within a seed one training contract, within a preset one structure; a missing run is incomplete, not a difference."""
    for seed in cmp.SEEDS:
        found = {results[p][seed]["identity"]["training_contract_sha256"] for p in cmp.PRESETS if "identity" in results[p][seed]}
        if len(found) > 1:
            raise ComparisonStop(f"seed {seed}: the runs hold different training contracts")
    for preset in cmp.PRESETS:
        found = {results[preset][s]["identity"]["active_sha256"] for s in cmp.SEEDS if "identity" in results[preset][s]}
        if len(found) > 1:
            raise ComparisonStop(f"{preset}: the runs hold different structures")
```

- `run_comparison`で`cmp.compare_all`の前に呼ぶ。コードの一致は止めず、各runの`ledger.jsonl`の`attempt_start`にある`git`から、異なるheadの数とdirtyの有無を共有JSONへ要約する（判定は管理側。共有schemaの追加が要る）。
- 根拠（コードで確認）：`build_training_contract`の可変部分はseedとsplit関係で、presetを含まない。`active_record`はseedを含まない。
- 確認：A-CMP-12の`identity_mismatch`のverdictへkeyを追加する（case数は変わらない）。**A-CMPの合成runが同じ条件を満たすかは確認していない**（`_copy_runs`の周辺は未読）。固定の値が条件ごとに異なるfixtureなら合わせる必要がある。

**影響：** どちらも候補一覧のファイルの変更なので、source候補の再生成と監査の対象になる。比較ロジックの変更なので、A-CMPは最終sourceで確認する（S19-6の順序のとおり）。

### 9.3 判断事項の一覧（採用済み）

| ID | 事項 | 推奨 | 理由 |
| --- | --- | --- | --- |
| **J-1** | native拡張と`external/`のrevisionの記録（D-01、D-07、§182.2の提案） | **S19-6以降の各段階の前に、§3.4のコマンドで実機の確認と記録を行う。** revision 2つ、`openpoints`の解決先、`.so`のpathとSHA-256を対象にする。自動照合は実装しない | §181.3の範囲で済み、コード変更が不要。runの記録へ入れる案もあるが`runtime.py`の変更はsource全体に及ぶので、必要なら本V0の修正に含める |
| J-2 | runの`source_sha256`の範囲とdirtyの確認（D-08、D-09） | **正式な段階（S19-6以降）は、commit済みでdirtyでない状態で始めることを実行手順に明記し、`git_dirty`の値を受入で確認する。** コードは変えない | commitとdirtyの確認があれば`git`で本体のコードを特定できる。§10.3とも一致する。`external/`はJ-1で扱う |
| **J-3** | C2対C1での失敗と未定義の優先（D-03） | **Policy §6.4（K1）を優先し、別の固定epochに必須未定義があれば`undetermined`とする。** 失敗の情報は保持する。既存caseのverdictへkeyを追加する | C0比較、同epoch内と同じ扱いになる。必須未定義のまま最終選択を確定しない（S19-4d-R3の趣旨）。ΔQ等の数値条件で既に不成立の場合は未定義を解消しても結論が変わらないので、`not_satisfied`のままとする（ユーザーの判断） |
| **J-4** | 27 run間の一致の確認（D-02） | **比較CLIで`compare_all`の前に、同seed内の`training_contract_sha256`の一致、同presetの`active_sha256`の一致を確認し、不一致で停止にする。** コードの一致は共有JSONに要約を出し、判定は管理側で行う | 契約の不一致は比較の前提を壊す。コードの違いはPolicy §7.5.4で影響の判断が必要で、機械的に止められない。A-CMP-12の既存caseのverdictへkeyを追加する |
| J-5 | P1で`bound_to`を読むか（D-10） | **読まない（hashのみ）。** 必要になったら別の承認で追加する | §6.7と一致し、読取りが最小になる。§156は「読まれるだけで照合されない」としている |
| J-6 | P2でprovenanceの全文を領域Aに複製するか | **複製しない。** 原本のpathとhashで特定する | 複製の必要がなく、private 100 KBの制限にも触れない。§10.1の「領域Aだけ」は共有しないという趣旨と読んだ |
| J-7 | P1の過去のhashの与え方 | **`none`か64桁を実行承認で固定して渡す。** 既定値を置かず、script自身が探さない | K3。結果を見て基準を選べないようにする |
| J-8 | 下書きの受入と実行の位置 | **P1/P2の合成の確認はP1/P2の承認の前に独立して1回。** V0-3の順序や43 ID、A-CMPに混ぜない。window不一致はS19-9の前までに実機の`evaluation`の出力との結合caseを追加して受け入れる | V0-3の判断と同じ管理の仕方。`metrics.json`の形式は学習が始まる前に確かめておくのが安全 |
| J-9 | window不一致の共有の粒度 | **共有は集計だけ。動画別の行（h5 indexつき）はprivateのみ。** 動画別の対象点数は平均と中央値で共有 | K7、§37.1-R4の方針と同じ。集計の粒度が足りなければ管理側が指定 |
| J-10 | E4の`R_hash`の測定 | **実データの追加読取りをせず、`B`から保守的に上限を決める。** どうしても測るなら1ファイルのhashを別の承認で行う | 読取りの承認の境界を増やさない。超過しても`walltime_exceeded`で止まるだけで安全側である（再実行は別の承認が要る） |
| J-11 | 本作業の補助の実行の解釈（§1.2）、stdlibだけの合成の確認をこの環境で動かすか | **補助の実行は追認された。** 合成の確認はこの環境で動かさず、ユーザーが実機で実行した（§6.4） | 依頼の「`py_compile`と`bash -n`に限る」を厳密に読むと補助の実行も外れるため、確認を求めた |
| J-12 | 退化の開始時点と補助bestの表（D-05、D-06） | **比較CLIを変えず、S19-11の集計scriptで`metrics.json`と`aux_best.json`から作る** | 採否に影響せず、§7.5.1の「表示の整形は後回し」と一致する。比較本体の再検証を増やさない |


## 10. 作成・変更したファイル

### 10.1 一覧

| ファイル | 種別 | 確認 |
| --- | --- | --- |
| `Stage5/checks/real_h5/check_stage5_s5_19_prepare.py` | 新規（P1/P2、実データ用。合成データで段階の処理と親のみ実行、実読取りは**未実行**） | `py_compile` |
| `Stage5/checks/real_h5/check_stage5_s5_19_prepare.sh` | 新規（launcher、**未実行**） | `bash -n` |
| `Stage5/checks/dummy/check_dummy_s5_19_prepare.py` | 新規（合成の確認、実機で16 case pass） | `py_compile` |
| `Stage5/checks/real_h5/summarize_stage5_s5_19_window_disagreement.py` | 新規（S19-11の集計、合成データでのみ実行、実結果には**未適用**） | `py_compile` |
| `Stage5/checks/dummy/check_dummy_s5_19_window_disagreement.py` | 新規（合成の確認、実機で17 case pass） | `py_compile` |
| `Stage5/checks/dummy/check_dummy_s5_19_window_disagreement_writer.py` | 新規（J-8の結合case、torchが必要、実機で3 case pass） | `py_compile` |
| `docs/stage5/s5-19/stage5_s5_19_parallel_work_report.md` | 新規（本報告書） | — |

`py_compile`の副産物は`.tmp/s519_static_compile`に出る（`.tmp/`はgit管理外）。編集を禁じられた文書（報告書、管理書、Policy、検証仕様、計画、監査資料、`FILES.md`）は変更していない。

### 10.2 候補一覧との関係

| 確認 | 結果 |
| --- | --- |
| 候補一覧のファイル | 終了時の`sha256sum -c`：**98件すべてOK**（版4の修正の後に再確認。本報告書は候補一覧の対象外） |
| `stage5/s519/` | 新規ファイルなし。21ファイルのまま |
| 記録の集合との交差 | 新規6ファイルはV1の`CODE_FILES`・`HARNESS_FILES`、V2、A-CMP、V3の`SOURCE_FILES`、`sources.txt`のいずれにも入らない（明示の一覧とコードで確認）。**globで拾うのは`stage5/s519/*.py`だけで、`checks/`は対象外** |
| importの向き | 新規から既存への一方向（`s5_19_real_common`、`input_check`、`errors`、`provenance`、`roles`、`split_contract`、`comparison`、`check_stage5_s5_19_v3`、`infer_stage5`）。既存から新規へのimportはない |
| 回帰 | `check_dummy_shell_syntax`は新規`.sh`も検査する。`bash -n`は通る。回帰自体は実行していない |

## 11. 実機での実行コマンド（2026-11-06にユーザーが実行済み。結果は§6.4）

```bash
cd /mnt/data/3d_projects/models/Stage5
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
LOG=../.tmp/log_261106_parallel_selfchecks.log
# 実データを読まない合成の確認（GPUなし）
for name in check_dummy_s5_19_window_disagreement check_dummy_s5_19_window_disagreement_writer check_dummy_s5_19_prepare; do
  CUDA_VISIBLE_DEVICES="" "${PY}" "checks/dummy/${name}.py" 2>&1 | tee -a "${LOG}"
  echo "${name} exit=${PIPESTATUS[0]}" | tee -a "${LOG}"
done
```

実データを読むP1/P2は、§6.1のlauncherのコメントにあるとおりで、**準備読取りの承認の後に限る。**

## 12. 本体チャットへ戻す際に統合してほしい内容

| # | 統合先 | 内容 |
| --- | --- | --- |
| 1 | 監査資料§1.1、報告書 | **OpenPointsのpointer `db31e0d`とHEAD `c237b59d`のtree SHAは同じ`42834d4120c6bd7ba8d767651cbd83acc92af9d8`で、差分は空**（§3.5）。「treeの同一性は今回確かめていない」を更新する |
| 2 | 監査資料§1.1、§7.1 | `openpoints_failed_submodule/`と`weight/`はimportの経路に入らない（§3.3）。`openpoints.*`の到達62 module、第三者パッケージの一覧（§3.2）。**native拡張とインストール済みパッケージの実体は未確認のまま** |
| 3 | 監査資料§6、報告書 | **開発時のA-CMP・4e-4 runはV0-2の修正前のsourceに対するもので、修正後の定義はまだ実行していない。** 再実行は承認の扱いが未確定で、本チャットでは行っていない |
| 4 | 判断の結果 | **§9のJ-1〜J-12はユーザーが採用済み（依頼ではなく結果の伝達）。** J-3、J-4は§9.2の修正案の適用をV0の修正に含める。**どちらも候補一覧のコードを変えるので、再監査に出す§182のsource集合との前後関係は本体チャットで確認する。J-3は§37・§38で受入済みの扱いの一部を変える。** J-3の線引きは、数値条件が不成立なら`not_satisfied`のままである。J-1、J-2は実行手順へ入れる。J-12の集計scriptは残作業 |
| 5 | 全体監査の材料 | §7のD-01〜D-19。修正は本体チャットの判断で、本チャットでは行っていない |
| 6 | 4e-4計画 | D-10、D-11の文言。P1・P2のscriptが「未実装」から「下書き（未受入。合成の確認のみ実行、実読取りは未実行）」に変わる。**受入済みとは書かない** |
| 7 | `docs/stage5/FILES.md` | 新規6ファイルの記載（本チャットでは編集禁止なので未記入）。受入後に追加 |
| 8 | 管理書「S19-11の必須報告」 | 集計scriptの下書きがあること。`split_metrics`の出力との結合は合成データで確認した（§6.4）が、実結果には未適用で未受入であること |
| 9 | H4の扱い | §4の集計は参考。**§155の判断（54行は確認済み、原因未確定、追加診断なし）は変わらない。** H4の留保を維持する |
| 9a | 合成の確認の結果 | §6.4の36 case passとログのSHA-256。**開発時の確認であり、受入でも正式な検証でもない。修正は不要だった** |
| 10 | commit | 本チャットではcommitのコマンドを提案しない。新規ファイルの取り込みの時期はユーザーか管理チャットの判断。§8の`git_dirty`に注意 |

**維持している事項：** S19-4の受入、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印。V1・V2・A-CMP・4e-4自己検査の正式実行、P1/P2の準備読取り、E1〜E4、GPU実行、正式学習は未承認で、実行していない。

## 13. 残っている確認事項

| 事項 | 内容 | 現在の扱い |
| --- | --- | --- |
| 合成の確認で通っていない経路 | §6.4の表。launcher、実processの`worker_main`、既定の契約解決とcheckpoint読込み | P1/P2の承認の前のレビューで扱うか、実読取りで初めて確認されると明記する |
| J-12 | 退化の開始時点、補助best、条件別のpooled APの表を作る集計script | 未作成。S19-11の残作業 |
