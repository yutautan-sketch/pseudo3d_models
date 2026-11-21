# S5-19 報告書（実装チャット → 総括管理チャット）

| 項目 | 内容 |
| --- | --- |
| 作成日 | 2026-10-20 JST |
| 最終更新日 | 2026-11-20 JST |
| 版 | 329.2（§329.7：合成検査の3件failの真の原因と訂正） |
| 担当 | S5-19実装チャット |
| 対象依頼 | [実装引継ぎv2](stage5_s5_19_implementation_handoff.md) §10のS19-0、および2026-10-20の実装チャット開始依頼 |
| 状態 | **§328でVB-G2を実装（CPU合成検査70件pass）。§329：VB-G3はGTからloss・勾配を作って合否に使うため、V3の承認（GTは合否に使わない）を超える読取りの用途の拡張としてユーザー判断を依頼（読むkeyと3動画は同じ、共有は列挙した値だけ）。VB-G1/G2の外側の手順の合成検査19件を追加。予算は約16.1時間／20時間、＋5時間の判断待ち。** GPU検証、memo方式の正式受入、段階III・IV（360epoch）の開始は未承認。性能値は全27 runの完了まで共有しない（K10-2）。既存の留保とinternal_testの封印を維持 |
| 現行方針の正本 | [実装・検証管理書](stage5_s5_19_implementation_management.md)（現行状態）、[Policy](stage5_s5_19_policy.md)（確定仕様） |

本書は提案、判断依頼、管理回答、修正の経緯、実行結果を時系列で追記する報告書である。現行の方針と進捗だけを保持する管理書とは分ける。§3〜4は提出時点の提案として保持する。Q1〜Q5の採用内容・補足条件は§8を参照し、管理回答で採用された内容だけを管理書へ同期する。計画全体の受入・着手状態と個別判断の採用を区別する。

記号：［コード］＝本チャットがリポジトリのソースを静的に読んで確認、［文書］＝文書上の確定事項、［未確認］＝実機でしか確認できない事項、［提案］＝本チャットの案。

---

## 1. プロジェクトとS5-19の理解

### 1.1 目的と範囲

Stage 5はStage 4のpseudo-3D点群から各点の大腿骨確率を推定し、Stage 6以降へROI候補を渡す段階である。S5-19は、同一動画の16-frame／stride8／tail window間でforward中に特徴を共有することで、FP・FN・同じ元pointに対するwindow間の予測不一致が改善するかを検証する［文書］。誤予測が揃うことは改善とみなさない。出力は既存の[N,2] logits、既存SegHead、softmax確率のmean集約のままとし、head・ROI生成・臨床FL・taskは変えない。

S5-19の成果は「仕様完了（S5-19-0で済み）」「実装完了」「検証完了（V0〜V3）」「正式比較完了（27run・540epochと採否）」の4段階で別々に記録する。本書の時点で完了しているのは仕様だけである。

### 1.2 比較する9条件と固定事項

| preset | source → fusion target | Ds/Dt | 追加parameter（理論） |
| --- | --- | --- | ---: |
| C0 | なし（既存forward、動画単位管理） | — | 0 |
| C1-1 / C2-1 | Decoder最終 → Decoder最終 | 32/32 | 5,280 / 17,984 |
| C1-2 / C2-2 | SA4 → SA4 | 512/512 | 67,200 / 79,904 |
| C1-3 / C2-3 | FP1後 → FP1後 | 256/256 | 34,176 / 46,880 |
| C1-4 / C2-4 | **SA3 → FP1後** | 256/256 | 34,176 / 46,880 |

理論parameter数はPolicy §5.5の式（`P_tok=2Ds·32+96`、`P_fus=(Dt+32)·32+32+32·Dt+Dt`、C2 block 12,704）で再計算し、全8条件で一致することを確かめた［文書］。

依頼§3の確定事項（自己window包含、C0の新規対照、位置4の取得・融合点、CE・動画別backward・K=2、M-1、Policy §7.2の初期化・Config・厳密load・保存/resume、R-3の位置づけ、V0→V3の順序、27run・初期9epochの扱い、internal_test封印）は、[管理書](stage5_s5_19_implementation_management.md)§2に現行の固定事項として転記した。本書ではこれらを再提案しない。

### 1.3 読んだ文書

依頼§1の順に、作業ルール（`CLAUDE.md`、メモリ）、Stage5 README、全体管理記録（§1〜3、S5-19-0節、D-040〜D-044、§8）、受領記録、実装引継ぎv2（全文）、Policy（全文）、S5-19-0総括報告（全文）、検証仕様版5・資源計画版3・実施計画版4（全文）、実行予定CSVを読んだ。調査管理書v1.74は現行案内、§9.30、§9.38〜9.40、§11.1を確認した。S5-18の管理書・報告書は文書形式の確認のために冒頭を参照した。

---

## 2. 確認したコード版と調査時点との差

### 2.1 版の照合［コード］

| 対象 | 調査時点の基準 | 現在（2026-10-20） | 判定 |
| --- | --- | --- | --- |
| リポジトリHEAD | `6cb39dc3ae2dd09818052003ada578c9dae10db5` | `69a23192febd79e35bbdee4e24d0810f79794a18` | 4コミット後。下記の差のみ |
| Stage5パッケージ・CLI（`Stage5/stage5/`、`Stage5/*.py`、`Stage5/*.sh`） | — | `git diff 6cb39dc HEAD`で差分なし | **同一** |
| PointNeXt | `b7ec10fd8b9acdb1c3b18e557f0d3465eb919164` | 同一 | 同一。作業ツリーは`openpoints`のpointer差（M）と未追跡`openpoints_failed_submodule/`、`weight/` |
| OpenPoints | checkout `c237b59d…`、gitlink `db31e0d…`、tree同一 | checkout `c237b59d…`、gitlink `db31e0d…`、tree `42834d41…`が両者で一致 | 同一。OpenPoints作業ツリーはclean |
| R-3の参照ソース9件 | R-3 2回目`results.jsonl`の`preflight.source_sha256` | 現在のファイルのSHA-256 | **9件すべて一致**（harness 3件、wrapper/decoder patch/norm/model_factory、OpenPointsの`pointnext.py`/`base_seg.py`） |

基準からHEADまでの差は、R-1〜R-3のスクリプト登録（`checks/dummy/*s5_19_r3*`、`checks/real_h5/check_stage5_s5_19_{runtime_record,video_scale}.*`）、`research/stage5/s5-18/`のJSON、文書だけである。調査時点に「実装環境側にあり元ZIPに含まれない」とされたR-3のharness 3件は、現在Gitで追跡されている（`69a2319`）。

作業ツリーは、`docs/stage5/s5-19/`の受領記録と実装引継ぎv2が未コミットで変更されている（管理側の更新）。本チャットが追加したのは本書と管理書の2件だけである。

### 2.2 同一視しないこと

- 実機のruntime（torch・CUDA・cuDNNの版、拡張binaryのbuild来歴）は本チャットから確認できない［未確認］。R-2の記録（torch2.7.1+cu128、RTX5090約31.35GiB）を現在の実機と同一とみなさない。V1/V2の各実行で版を来歴に記録する。
- workspaceには`pointnet2_batch`のbuild済み`.so`（cpython-311）が存在するが、そのbyte一致・build来歴は確認していない。
- 初期artifactの実際のkey集合・hashは読んでいない（V3で照合）。

---

## 3. 既存コードの流れとS19-1〜4の変更計画［提案］

### 3.1 既存の流れ（静的読取りの要点）［コード］

| 経路 | 既存の実装 | S5-19への影響 |
| --- | --- | --- |
| 入力 | `Pseudo3DPointCloudDataset`はoverlapモードで非空windowだけを`samples`に積む（`h5_index`ごとにwindow_id昇順）。全sampleが空なら構築時に停止。`__getitem__`はwindowごとにH5全体を読み、動画単位のXYZ正規化後にwindowの点を切り出す。`meta`に`h5_index`、`window_id`、`num_source_points`を持つ | 動画wrapperは`h5_paths`を母集合とし、`samples`をh5_indexで束ねる。M=0の動画も訪問枠に残す。Datasetは変更しない |
| collate | `pad_point_window_collate`は可変Nをpadding | 各windowを単独でcollateすればpaddingは0。window listとして保持 |
| モデル | `PointNeXtSSegmentor.pointnext`＝OpenPoints `BaseSeg`。wrapperとCLIの既定は`dropout=0.1`・`nsample=16`。S5-18は`train_stage5.sh`で`DROPOUT=0.0`・`POINTNEXT_NSAMPLE=32`を明示 | S5-19は既定値に頼らず、presetから全値を明示して`s519.active.backbone`とhashへ入れる |
| encoder | `forward_seg_feat`はp/fを長さ6のlistで返す：[0]入力、[1]stem(32,N)、[2]SA1(64,N/4)、[3]SA2(128,N/16)、[4]SA3(256,N/64)、[5]SA4(512,N/256)。各SAはFPSで`N//4`点 | I-4の`N_w//4…//256`と一致 |
| decoder | `PointNextDecoder.forward`はi=−1…−4で`f[i-1]`を上書きし、FP1の出力がSA3のslot（[4]）を上書きする。各段は単一FP（`decoder[i][1:]`は空） | **位置4のSA3はFP1の前に参照を取る必要がある**（I-1を確認）。adapterはlistのコピーで処理する |
| loss | `CrossEntropySegmentationLoss`は`loss_sum=mean×Σweight`、`loss_normalizer=Σweight`を返す | S_v・Z_vの元。S5-19では`reduction="sum"`で直接作り、既存値との一致をV1で確認する |
| 学習 | `train_stage5.py`は全windowをshuffleしてwindow単位で蓄積（S5-18は8 window/update）。`last.pt`は毎epoch上書き、`checkpoint_epoch_XXXX.pt`はsave_everyごと | 動画単位sampler、K=2訪問Batch、動画別backward、epoch完了manifestは新規実装 |
| validation集約 | `ValidationAggregator`はfloat64でmean→float32、2列argmax（同値はbackground）、pooled AP・Recall@FPR・TP0 | 集約規則は同じ。動画別AP、Dice/P/R、window不一致、M=1/M≥2層別を追加する |
| 推論・評価 | `infer_stage5.predict_frame_windows`、`evaluate_stage5.predict_h5`はwindowごとに独立forward。モデルはcheckpointのconfigから構築し、`load_stage5_checkpoint`の既定は`strict=False`。window設定はCLIで上書きできる | C1/C2は動画単位のforwardが必要。S5-19のcheckpointを旧経路で読むと、新規keyの欠落を見逃す恐れがある（§5.1 N-2） |
| 来歴 | `provenance.canonical_sha256`はkey辞書順・空白なし・UTF-8・`allow_nan=False` | Policy §7.2.1のhash正規化と同じ規則。再利用できる |
| 初期artifact | `check_stage5_batchnorm_to_groupnorm_transfer.py`は`{"model": wrapper.state_dict(), "config", "transfer"}`を保存する。stateのkeyは`pointnext.*` | Policy §7.2.4の「`pointnext.`付きkey集合と完全一致」と整合。埋め込み`config`はnsample既定16から作られた可能性があり、構造の根拠にしない（§5.1 N-3） |

### 3.2 方針

- 既存のlegacy／s5_18の学習・評価経路（`train_stage5.py`、`val_aggregation.py`等）は変更しない。S5-18の凍結テスト（`check_dummy_s5_18_trainer`等）の前提を崩さないためである。
- S5-19の実装は新しいサブパッケージ`Stage5/stage5/s519/`と新CLIにまとめる。既存の部品（Dataset、collate、frame window、threshold-free指標、split契約・role照合、来歴hash）はimportして使う。
- OpenPoints本体、`pointnext_s_segmentor.py`、`pointnext_decoder_patch.py`は変更しない。
- この構成自体を判断依頼Q3とした（§5.2）。

### 3.3 新規ファイル案と責務

以下のパスはすべて`Stage5/`起点。ステップはA〜D（実施計画E6-1）に対応する。

| ファイル | ステップ | 責務 |
| --- | --- | --- |
| `stage5/s519/rng.py` | S19-1〈A〉 | `s519-init-v1`の派生seed（`["s519-init-v1", seed, role, dims]`→空白なしJSON→SHA-256先頭8byte→big-endian mod 2^63）と専用CPU generator。samplerと初期化の共通部品 |
| `stage5/s519/video_data.py` | S19-1 | 動画index（全`h5_paths`、M=0を含む）、epochごとの専用generatorによる動画順列、K=2の訪問group境界、window list collate（window_id、非空ordinal、実N、point_indices、frame_order、h5_index）、sampler状態の保存・復元 |
| `stage5/s519/adapter.py` | S19-1（位置別の区間AはS19-2） | `nn.Module`にしないPointNeXt-S adapter。小window検査（`N_w<256`内部0点、`256≤N_w<768`少近傍。custom opの前に停止）、`encode`、FP段の個別呼出し、コピーしたlistでの`decode_from`、head。C0は既存`forward`を呼ぶ。位置1〜4の区間A関数は呼出しごとに新しいlistを作り、(source, target, 再開state)を返す。構成時検査（I-9：dropout0、GN8、単一FP、float32） |
| `stage5/s519/model.py` | S19-1（C0）→S19-2（C1）→S19-3（C2） | `PointNeXtSSegmentor`を継承した親module。`pointnext`はそのまま、`s519_context`をC1/C2だけ登録。動画forward：各windowの区間A（M-1、`use_reentrant=False`）→shape由来の実在maskでtoken→mean／C2 context→out-of-place fusion→後段再開。M=0はcontextを計算しない。C0は各windowの全経路を1区間でcheckpoint |
| `stage5/s519/context.py` | S19-2（tokenizer・fusion・mean）、S19-3（C2） | `tokenizer.{proj,norm}`、parameterなしのmean context、`block.{attn,norm1,ffn.fc1,ffn.fc2,norm2}`（r/n/fで無効な部分は生成しない）、`fusion.{conv1,conv2}`（Conv1d k=1） |
| `stage5/s519/presets.py` | S19-3〈C〉 | 9 presetの定義、初回入口での個別上書きの拒否（同値指定も拒否）、未知preset・整除違反の停止。将来用の幅・head・r/n/f指定は初回CLIから到達しない別関数 |
| `stage5/s519/config.py` | S19-3 | `s519.requested`／`active`（構築したmoduleから解決したbackbone全属性を含む）、`active_sha256`、`parameter_counts`と理論値照合、`training_contract`とhash、schema `s519-state-v1` |
| `stage5/s519/init.py` | S19-3 | roleごとのgenerator、乱数消費順、分布（U(±1/√fan_in)、packed QKVのXavier、0/1固定値）、初期state hash（既存部分・module別・全体） |
| `stage5/s519/state.py` | S19-3（契約）、S19-4（保存・manifest） | 初期artifactの読込み（ファイルhash→key集合・shape・dtype照合→`model.pointnext`へ`strict=True`）、S5-19 checkpointのmodel全体strict load、resume（契約照合→構築→strict→optimizerとparam_groups照合→counter・履歴・best→sampler→最後にRNG）、変更可能項目は出力先と表示冗長さだけ |
| `stage5/s519/loss.py` | S19-4〈D〉 | windowごとのweighted CE和（ignore −1、class weight固定、smoothing0）とZ_w、S_v／Z_v、非有限値の停止 |
| `stage5/s519/trainer.py` | S19-4 | 訪問group処理（Z_v>0なら動画ごとにbackwardしてgraph解放、group末にZ_Gで1回除算、clip10を1回、AdamW step）、Policy §3.4の10項目、counter、epoch後のvalidation、epoch完了保存、時間区分とRSS/available RAM/GPU peakの記録 |
| `stage5/s519/evaluation.py` | S19-4 | 動画単位の確率mean集約（float64→float32、2列argmax）、pooled・動画別AP、Recall@FPR1/5/10、hard Dice/P/R、TP0、window不一致（M=1/M≥2層別）、未定義と失敗の区別、固定epochと新bestの予測保持 |
| `stage5/s519/inference.py` | S19-4 | 保存済みS5-19 checkpointからの動画単位推論。保存presetでmodelを構築しmodel全体をstrict load、window設定が記録と違えば停止 |
| `train_stage5_s5_19.py`、`train_stage5_s5_19.sh` | S19-4 | 起動入口。preset・seed・出力先・表示冗長さだけを受け付け、split契約とrole照合を先に行う。S5-18 launcherをそのまま使わない |
| `infer_stage5_s5_19.py` | S19-4 | `inference.py`のCLI（V-INF-3、R-4用） |
| `checks/dummy/s5_19_cpu_stub_backbone.py` | S19-4 | V1用のCPU stub。OpenPointsと同じinterface（`forward_seg_feat`のp/f list、FP段、head、channel 32/64/128/256/512）をcustom opなしで再現。テスト専用 |
| `checks/dummy/s5_19_verify_common.py` | S19-4 | 検証の結果管理（invocation・result行・summaryのschema、期待caseの展開と欠損/重複/未知IDの検査）、比較器F/G/Z/L/Cと自己検査（片側None／他側0を含む） |
| `checks/dummy/check_dummy_s5_19_v1.py`／`.sh` | S19-4 | V1の各ID（§4） |
| `checks/dummy/check_dummy_s5_19_v2.py`／`.sh` | S19-4 | V2の各ID |
| `checks/real_h5/check_stage5_s5_19_v3.py`／`.sh` | S19-4（実行はS19-8） | V-KEY-2の実artifact、V-INF-2（R-4）。対象と上限は実行計画で固定 |

### 3.4 既存ファイルの変更案

| ファイル | 変更 | ステップ |
| --- | --- | --- |
| `infer_stage5.py`、`evaluate_stage5.py` | checkpointに`s519`記録があれば停止し、S5-19経路を使うよう案内する（旧経路で新規keyを欠落させない） | S19-4 |
| `evaluate_stage5_geometry.py`（必要なら`compare`系） | S5-19の保持予測と生成時来歴を読む評価profileの追加（Q1の回答による） | Q1回答後に決定 |
| `docs/stage5/FILES.md` | 新規ファイルの記載 | 各ステップの差分と同時 |

変更しないもの：OpenPoints、`stage5/models/*`、`stage5/datasets/*`、`stage5/utils/frame_windows.py`、`stage5/training/{losses,metrics,val_aggregation}.py`、`stage5/evaluation/threshold_free.py`、`train_stage5.py`／`.sh`、S5-18のlauncherと凍結テスト。

### 3.5 依存関係と順序

```text
S19-1: rng ─┬─> video_data (sampler)
            └─> (S19-3 init)
       adapter (C0・小window・I-9) ─> model (C0)
S19-2: context (tokenizer / mean / fusion) + adapter区間A(位置1〜4) ─> model (C1)
S19-3: context (C2 block) + presets ─> config ─> init ─> state(初期artifact・契約・resume)
S19-4: loss ─> trainer (video_data + model + state) ─> evaluation / inference ─> CLI
       検証harness（stub backbone・比較器・V1/V2/V3）
```

S19-1〜3の各差分ごとに静的確認を受け、S19-4で全体を接続してからS19-5（V0）へ進む。各段階でworkspaceでは`py_compile`だけを行う。

---

## 4. 43検証項目と実装・fixture・実行段階の対応［提案］

43は検証IDの数であり、検査case数やGPU起動回数ではない。各IDを条件（preset）・fixture・段階へ展開した期待case一覧を`s5_19_verify_common.py`で固定し、結果の欠損・重複・未知IDを検査する。V0（S19-5）では43IDすべてについて、対象コードとfixtureの対応を静的に照合する。基準記号は検証仕様§2（E完全一致、F forward、G勾配L-1、Z構造上0、L最終label、C容量、S停止）。

### 4.1 fixture

| ID | 内容 | 使用段階 |
| --- | --- | --- |
| FX-CFG | preset・不正Config・上書き・backbone逸脱（同shapeのradius/nsample差を含む）の列挙 | V1 |
| FX-STUB | CPU stub backbone（custom opなし）と小さな合成動画。float32とfloat64の両方 | V1 |
| FX-H5 | 一時ディレクトリに書く合成H5（M=0、M=1、短tail、overlap、無教師window、陽性0の動画を含む）。既存Datasetを通す | V1 |
| FX-ART | 合成の初期artifact（正常、key欠損、`s519_context.*`等の余分なkey、shape・dtype不一致、hash不一致、ファイル欠損） | V1 |
| FX-EVAL | 手計算できる予測と教師（同点score、ignore、全陰性動画、未定義例、FPR動作点、`[0.5,0.5]`等の2列確率） | V1 |
| FX-GPU-S | GPU用の小規模合成点群（R-1の規模を反映、非対称、有効教師あり、M≥2とM=1） | V2 |
| FX-GPU-L | 最大規模L（K=2の更新group）。R-3計画版7の定義を本番実装へ適用 | V2 |
| FX-NEG-LIST | V-ADP-3用：区間Aの特徴listをwindow stateに保持し再計算で再利用、FP1呼出しで書換える負例と、毎回新しいlistを作る正常対照 | V2 |
| FX-NEG-SRC | V-ADP-5用：検証専用に`fusion.conv2`を非0にし、SA3の代わりにFP1出力からtokenを作る負例 | V2 |
| FX-REAL | 実初期artifact、S5-18学習済みcheckpoint1件、R-4規則で選ぶvalidation3動画 | V3 |

負例fixtureと非0 fusionはテスト側だけで構成し、本番コードに検証用の分岐を入れない。

### 4.2 対応表

| # | ID | 検証内容（要約） | 対象実装（ステップ） | fixture | 段階 | 条件への展開 | 基準 |
| ---: | --- | --- | --- | --- | --- | --- | --- |
| 1 | V-CFG-1 | presetから導いた有効Config | presets・config（S19-3） | FX-CFG | V1 | 9 preset | E |
| 2 | V-CFG-2 | 不正Configの停止、backbone全構成がactive.backboneとhashに入る | presets・config（S19-3） | FX-CFG | V1 | 9 preset×不正case | S |
| 3 | V-KEY-1 | `pointnext.*`のkey/shape/dtypeがS5-18と同一、新規keyは`s519_context.*`だけ、parameter数が理論値 | model・context（S19-2/3） | 実PointNeXtのCPU構築（forwardなし） | V1 | 9 preset | E |
| 4 | V-KEY-2 | 初期artifactのhash・key集合・shape・dtype照合と`pointnext`へのstrict load、異常で停止 | state（S19-3） | FX-ART（V1）、FX-REAL（V3） | V1、V3 | C0と代表context presetで共通の読込み経路 | E・S |
| 5 | V-INIT-1a | 同seed対応moduleの初期tensor一致（C1-k/C2-k、位置3/4、C2の4位置） | init（S19-3） | FX-ART | V1 | 8 context preset×3 seed | E（hash） |
| 6 | V-INIT-1b | seedによらず固定の部分（`pointnext.*`、conv2の0、MHA bias0、LN）が3seedで同一 | init・state（S19-3） | FX-ART | V1 | 9 preset×3 seed | E（hash） |
| 7 | V-INIT-1c | 乱数部分の集合が3seed間で異なる | init（S19-3） | FX-ART | V1 | 8 context preset×3 seed | E（hash差） |
| 8 | V-INIT-2 | 構築順・presetを変えても同じ初期tensor | init（S19-3） | FX-ART | V1 | 順序を変えた構築 | E |
| 9 | V-INIT-3 | テスト側で独立に書いた規範生成器と一致（packed QKV含む、Conv1dは`[out,in]` view） | init（S19-3） | テスト側生成器 | V1 | 4位置×C1/C2 | E |
| 10 | V-INIT-4 | zero-init直後のlogitsがC0と一致 | model・adapter（S19-2/3） | FX-GPU-S | V2 | 8 context preset | F |
| 11 | V-ADP-1 | C0が既存`forward`を使い、既存経路とlogits一致 | adapter・model（S19-1） | FX-GPU-S | V2 | C0 | F |
| 12 | V-ADP-2 | 4位置の取得・再開地点（shape、点対応、位置4はFP1前のSA3） | adapter（S19-1/2） | FX-STUB（V1、shape）、FX-GPU-S（V2） | V1、V2 | 8 context preset | E |
| 13 | V-ADP-3 | 特徴list所有の誤りの検出。正常対照が先にG基準で一致 | adapter（S19-1/2） | FX-NEG-LIST | V2 | 位置3・4（C1-3、C2-3、C1-4、C2-4） | R-3 G-negと同じ |
| 14 | V-ADP-4 | `N_w`=255・767でcustom op前に停止（理由を区別）、768で通常動作 | adapter（S19-1） | FX-STUB（停止）、FX-GPU-S（768） | V1、V2 | 9 preset | S・F |
| 15 | V-ADP-5 | 位置4のsource取り違えの検出（必須） | adapter・model（S19-2） | FX-NEG-SRC | V2 | C1-4、C2-4 | logits差>1e-5 |
| 16 | V-GRAD-1 | zero-init直後の最初のbackwardでconv2より上流のcontext勾配が厳密に0、backbone normは非0 | model（S19-2/3） | FX-GPU-S | V2 | 8 context preset | Z |
| 17 | V-GRAD-2 | W2更新後、context経路の勾配がcheckpointなし参照と一致 | model（S19-2/3） | FX-GPU-S（M≥2、非対称） | V2 | 8 context preset | G |
| 18 | V-GRAD-3 | 位置4の3経路（SA4経由、FP1 skip、token）の和が全体と一致 | model（S19-2） | FX-GPU-S | V2 | C1-4、C2-4 | G |
| 19 | V-GRAD-4 | checkpointあり／なしの勾配一致（C0は全経路、C1/C2は区間A）。条件ごとに3回の揺らぎからT | model（S19-1〜3） | FX-GPU-S | V2 | **9 preset** | G |
| 20 | V-GRAD-5 | 非有限値は比較前にerrorで停止 | 比較器・trainer（S19-4） | FX-STUB、FX-GPU-S | V1、V2 | 代表preset | S |
| 21 | V-VID-1 | 動画Aを固定し動画Bだけを変えてもAのlogitsとS_Aの勾配が一致 | model・trainer（S19-2〜4） | FX-STUB（V1）、FX-GPU-S（V2） | V1、V2 | 9 preset | F・G |
| 22 | V-VID-2 | M=0動画の訪問（softmaxなし、予測0点、loss寄与0、Z=0）、全動画空で停止 | video_data・model・trainer | FX-H5 | V1 | 9 preset | E |
| 23 | V-VID-3 | M=1で通常演算とfusion（バイパスなし） | model（S19-2/3） | FX-STUB、FX-GPU-S | V1、V2 | 8 context preset | E・F |
| 24 | V-VID-4 | 実在maskはshape由来。labels・valid_maskだけを変えてもlogits不変 | adapter・model | FX-STUB、FX-GPU-S | V1、V2 | 9 preset | F（差0） |
| 25 | V-VID-5 | window順・window_id・非空ordinal・point_indicesが既存Dataset展開と一致 | video_data（S19-1） | FX-H5 | V1 | preset非依存 | E |
| 26 | V-LOSS-1 | 動画別backward＋Z_G事後除算＝ΣS/ΣZの勾配（float64） | loss・trainer（S19-4） | FX-STUB（float64） | V1 | C0と代表context preset | 相対L2≤1e-12 |
| 27 | V-LOSS-2 | 更新境界10項目（Z_G=0 skip、混在、K境界、端数Batch・group、epoch境界、clip1回、schedulerなし、非有限停止、epoch全体0停止） | trainer（S19-4） | FX-STUB、FX-H5 | V1 | preset非依存（C0で実施） | E |
| 28 | V-LOSS-3 | overlapの各window出現がlossへ寄与 | loss（S19-4） | FX-H5 | V1 | preset非依存 | E |
| 29 | V-LOSS-4 | group途中でstepしない、clipは正規化後に1回 | trainer（S19-4） | FX-STUB | V1 | preset非依存 | E |
| 30 | V-SMP-1 | 同seedなら9 presetで動画順・groupが同一、seedが違えば異なる、構築乱数と独立 | video_data・rng（S19-1） | FX-H5 | V1 | 9 preset×3 seed | E |
| 31 | V-SMP-2 | 各動画を1epochに1回、replacementなし | video_data（S19-1） | FX-H5 | V1 | preset非依存 | E |
| 32 | V-SR-1 | CPU決定的stubで保存→再開と中断なしが数epoch完全一致 | state・trainer（S19-3/4） | FX-STUB、FX-H5 | V1 | C0と代表context preset | E |
| 33 | V-SR-2 | GPUで復元直後の状態一致、forward一致、次のbackward一致（複数更新後の差は合否外） | state・trainer | FX-GPU-S | V2 | 9 preset（小規模）を提案 | E・F・G |
| 34 | V-SR-3 | resumeの拒否（構造hash、学習契約、optimizer設定、epoch境界外、num_workers変更）。出力先・表示冗長さだけは許可 | state（S19-3/4） | FX-STUB | V1 | 拒否case列挙 | S |
| 35 | V-INF-1 | 新しい動画単位C0推論と既存`predict_frame_windows`・`predict_h5`の比較 | inference・evaluation（S19-4） | FX-GPU-S | V2 | C0 | E・L |
| 36 | V-INF-2 | R-4：validation3動画で旧推論と新C0の比較 | inference（S19-4） | FX-REAL | V3 | C0 | E・L |
| 37 | V-INF-3 | C1/C2 checkpointの推論が保存presetで動き、window設定不一致で停止 | inference・state（S19-4） | FX-STUB（V1）、FX-GPU-S（V2） | V1、V2（Q4） | 8 context preset | S |
| 38 | V-INF-4 | 評価指標（AP、Dice、P/R、FPR動作点、領域診断）と既存評価器との一致・手計算例 | evaluation（S19-4） | FX-EVAL | V1 | preset非依存 | E（1e-12） |
| 39 | V-INF-5 | 2列確率argmax（`[0.5,0.5]`→background、有限精度で非相補の2例） | evaluation（S19-4） | FX-EVAL | V1 | preset非依存 | E |
| 40 | V-CAP-1 | M-1・L・K=2で全9条件がOOMなし、`margin_effective≥`総メモリの10% | model・trainer | FX-GPU-L | V2 | **9 preset** | C |
| 41 | V-CAP-2 | 本番実装の時間（1windowあたり）を記録 | trainer | FX-GPU-L | V2（V3任意） | 9 preset | 記録のみ |
| 42 | V-PROV-1 | 要求・有効Config、学習契約、各hash、初期state hash、初期化版、コード版、runtime版の記録 | config・state・trainer | FX-STUB、FX-H5 | V1 | 代表preset | E |
| 43 | V-STOP-1 | 構成時検査・小window・非有限・Config不整合・artifact不一致・resume拒否で指定error codeにより停止 | 全module | FX-CFG、FX-ART、FX-STUB | V1 | case列挙 | S |

段階ごとのID数（重複を含む）：V1 30、V2 19、V3 2。V1とV2の両方で使うIDは7件（V-ADP-2、V-ADP-4、V-GRAD-5、V-VID-1、V-VID-3、V-VID-4、V-INF-3）、V1とV3はV-KEY-2の1件。ユニークIDは43（30＋19＋2−7−1）。（v3でQ4の回答に同期。提出時v1はV2 18・共通6件と記載）

### 4.3 結果管理［提案］

- R-3のharnessと同じ構成（1 processで1検証group、`invocations.jsonl`、`results.jsonl`、`summary.json`、`not_run`、比較器のCPU自己検査）とし、S5-19専用のrun IDと保存先を使う。R-3の記録は上書きしない。
- 期待case一覧（ID×preset×fixture×段階）をコードで固定し、そのhashを各runの来歴に残す。R-3の41ID・30invocationは流用しない。
- summaryでは「記録の収集完了」と「全必須項目のpass」を別欄にする。fail、error、inconclusive、needs_review、not_runを個別に数える。
- 比較器の自己検査はV1の前提条件として実施し、R-3の55件に加えて片側None／他側0tensorのcaseを入れる。自己検査は43IDとは別の検査として記録する。
- 勾配のTは、各条件・各fixtureで比較直前に3回の揺らぎから求める。R-3の数値Tは使わない。

---

## 5. 未解決事項と判断依頼

### 5.1 文書とコードの不整合・注意点（仕様変更を求めないもの）

| ID | 内容 | 根拠 | 扱い |
| --- | --- | --- | --- |
| N-1 | wrapper・CLIの既定は`dropout=0.1`、`nsample=16`。Policy §2.1は0と32 | `pointnext_s_segmentor.py`の`pointnext_s()`、`train_stage5.py`の`--dropout`／`--pointnext_nsample`既定 | presetから明示し、active.backboneに構築後のmodule属性を記録。既定値に頼らない |
| N-2 | 旧経路の`load_stage5_checkpoint`は既定`strict=False`。`evaluate_stage5`／`infer_stage5`はconfigからlegacy modelを構築するため、S5-19のcheckpointを読むと新規keyを欠落させ得る | `model_factory.py`、`evaluate_stage5.model_from_checkpoint`、`infer_stage5.resolve_model_kwargs` | 旧CLIに`s519`記録を見たら停止するguardを入れる（§3.4） |
| N-3 | 初期artifactの埋め込み`config`は転移元configから作られ、nsampleの既定16を引き継いでいる可能性がある | `check_stage5_batchnorm_to_groupnorm_transfer.py`のmodel_kwargs | artifactからはmodel stateだけを使い、構造はpresetから決める。state取出しは`"model"` keyに限定し、既存の推測的な抽出（`model_state_dict`等）を使わない |
| N-4 | Datasetはwindowごとに動画H5全体を読み直す（`cache_data=False`時） | `Pseudo3DPointCloudDataset._load` | Policy I-5（動画単位のI/O最適化は初回に含めない）とS5-1（全データcacheなし）に従い、そのまま使う。時間は実測値として扱う |
| N-5 | 既存trainerは`last.pt`／`best.pt`をコピーとして保存する | `train_stage5.save_checkpoint`の呼出し | S5-19はepochファイルを1つだけ保存し、best/latestはmanifestの参照にする（Policy §7.5.3） |
| N-6 | `infer_stage5`のwindow設定はCLIで上書きできる | `resolve_window_settings` | S5-19推論は保存記録から決め、要求と違えば停止（V-INF-3） |
| N-7 | R-3のharnessはcontext moduleをsegmentorと別に登録している | `s5_19_r3_harness_modules.py`の`all_parameters` | 本番は`pointnext`と同じ親に`s519_context`を登録する（I-2）。R-3コードは参照に留め、本番へ流用しない |
| N-8 | 検証仕様V-PROV-1の根拠欄「Policy §7.2.1.2」はPolicyに存在しない節番号 | 検証仕様§3.10 | Policy §7.2.1〜7.2.5と読む。仕様の内容は変わらない |

### 5.2 管理側への判断依頼

**Q1：各epochのvalidationで計算する範囲と、領域診断の実施方法**

- 背景：引継ぎ§8は「各epochのvalidationは…AP/Dice/P/R/FPR・TP0・frame/FP/幾何・window不一致を評価」とする。一方、Policy §6.3〜6.6で全epochを要するのは補助best（AP）と退化判定（AP）で、frame存在・遠隔FP・P0幾何は固定epoch5/10/20の非悪化判定に使う。S5-17の幾何診断はteacher・intermediate H5と評価器の生成時来歴を読む別CLIで、S5-18では1件36〜73秒かかった。資源計画§7.4.3は「全epochのvalidation指標・採否に必要な診断」を保存するとしている。
- 推奨案：(a) 毎epoch、trainer内で点単位の全指標（pooled・動画別AP、Recall@FPR1/5/10、hard Dice/P/R、TP0、window不一致、M=1/M≥2層別）を計算・保存する。(b) frame存在・FP空間分類・P0幾何は、保持する予測（固定5/10/20と補助best）に対して事後に計算する。予測の保持形式はS5-18の評価記録（NPZ＋生成時来歴）と互換にし、幾何CLIにS5-19用profileを追加する。再推論はしない。(c) sanity3はS5-18と同じく固定epochの別表とし、毎epochのvalidationに含めない。
- 影響：(b)を毎epochにすると、trainer内で幾何診断を回すか540回の外部起動が必要になり、時間・実装量が増える。

**Q2：27runの比較・採否ツールの実装時期と検証**

- 背景：Policy §6.3〜6.6（Q、paired差、退化、構成選択）を機械的に適用する比較CLIは、S5-18の`compare_stage5_s5_18_arms.py`（2arm・1seed固定）を拡張できない規模で、新規実装が必要になる。43検証IDのうちV-INF-4は指標の計算だけを対象とし、比較・採否規則の検証IDはない。
- 推奨案：毎epochの指標と保持予測はS19-4で実装し、V-INF-4で検証する。比較・採否CLIはV3通過後、S19-11より前の別サブステップで実装し、手計算可能な合成例による追加検証を「43IDとは別の追加検証」として記録する（V0〜V3のgateは変えない）。学習経路から独立しているため、正式学習の開始を遅らせない。
- 代替：S19-4に含め、V0の対象に入れる（開始は遅れるが、全体の静的監査が1回で済む）。

**Q3：ファイル構成**

- 推奨案：§3.3〜3.4のとおり、新サブパッケージ`stage5/s519/`と新CLI`train_stage5_s5_19.py`／`.sh`、`infer_stage5_s5_19.py`を作る。既存の`train_stage5.py`・評価CLIは、S5-19 checkpointを拒否するguard以外は変えない。
- 理由：既存trainerはS5-18の凍結テストで挙動を固定しており、動画単位のsampler・backward・保存契約を同じファイルへ入れると、legacy／s5_18 profileへの影響の監査範囲が広がる。

**Q4：V-INF-3の実施段階**

- 背景：検証仕様§3.8の表ではV-INF-3の段階は「V1・V2」だが、§4のV2一覧に含まれていない。
- 推奨案：表のとおりV1（stub）とV2（実PointNeXt）の両方で実施し、V2の必須gateに含める。gateを緩める変更ではない。

**Q5：sampler順列の生成規則と全体RNGの扱い**

- 背景：Policy §7.2.3は派生seedと専用generatorを確定しているが、順列を作る関数は定めていない。またglobal RNGのseed設定についての記載はない。
- 推奨案：規則版を`s519-sampler-v1`とし、「`torch.Generator`（CPU）を派生seedで初期化し、`torch.randperm(len(h5_paths), generator=g)`でDatasetの全動画index順を並べ替える」と固定して保存記録に残す。global RNG（Python・NumPy・torch CPU/CUDA）は、Policyの対象外の偶発的な消費に備えて run seedで初期化し、その状態をcheckpointに保存する。sampler・新規module初期化の結果はglobal RNGに依存しない（V-SMP-1、V-INIT-2で確認）。

### 5.3 後段で固定する事項（現時点では判断を求めない）

| 事項 | 固定する段階 |
| --- | --- |
| 実機runtimeの版・拡張binaryの来歴 | V1/V2の各実行の来歴 |
| 初期artifactの実key集合・hash | S19-8（V3） |
| R-4の3動画（R-1共有結果に動画別名簿がないため、frame_order読取り範囲の明記が必要）と、parityに使うS5-18学習済みcheckpointの選定 | S19-8の実行計画 |
| V1/V2/V3それぞれの実行範囲・上限 | 各段階の開始前 |
| 実データのepoch時間、checkpoint実サイズ、RAM/disk、GPU利用枠 | S19-9 |

---

## 6. 作成文書とS19-1着手前の確認事項

### 6.1 作成した文書

| 文書 | 内容 |
| --- | --- |
| [stage5_s5_19_implementation_management.md](stage5_s5_19_implementation_management.md) | 現行の固定事項、基準版、実行可能範囲、S19-0〜11の完了条件と状態 |
| 本書 | S19-0の提出（理解、版差、変更計画、43対応表、判断依頼） |

`docs/stage5/README.md`と`docs/stage5/s5-19/README.md`への索引追加はしていない。管理側で必要なら追加する。

### 6.2 S19-1へ進む前に確認していただきたい事項

1. §3の変更計画とQ3のファイル構成でS19-1〜4を始めてよいか。
2. Q1・Q2の回答。S19-1〜3には影響しないため、S19-4の開始までに回答があれば足りる。
3. Q4・Q5の扱い。Q5はS19-1（sampler）に影響する。
4. S19-1〜4の進め方：各ステップの差分を`py_compile`で確認し、変更ファイルと静的確認の結果を本書へ追記して報告する。CPU/GPUでの実行はS19-5（V0）の後に、実行範囲を確認してから行う。

---

## 7. 更新履歴

| 版 | 日付（JST） | 内容 |
| --- | --- | --- |
| 1 | 2026-10-20 | S19-0の提出。文書・既存ソースの静的読取り、基準版との照合、S19-1〜4の変更計画、43検証項目の対応表、不整合N-1〜N-8、判断依頼Q1〜Q5。コード変更・検証実行・private読取り・学習なし |
| 2 | 2026-10-20 | ユーザー採用に基づき§8へQ1〜Q5の管理回答を追記。Q2は判定ロジック・合成検証を正式学習前へ変更。文書同期事項を明記。コード変更・検証実行・private読取り・学習なし |
| 3 | 2026-10-21 | §8への対応。管理書・Policy・実装引継ぎ・検証仕様・実施計画・資源計画・受領記録を同期し、§4.2の件数をQ4に合わせて更新。§9にQ1〜Q5の対応計画（評価・保存対象表、幾何profileの入力契約案、追加検証A-CMP、guard位置、段階表、sampler契約）を追記。コード変更・検証実行・private読取り・学習なし |
| 4 | 2026-10-21 | §10へ第2回管理回答を追記。bestと固定epochの参照、manifest hashの対象、seed方向の合成検証、現行参照版の4件を修正事項として記録。S19-0の最終受入は対応確認後。コード変更・検証実行なし |
| 5 | 2026-10-21 | §10（第2回管理回答）への対応を§11に記録。R2-1・R2-2は§9.2の計画を修正し、Policy・実施計画・資源計画へ反映。R2-3はA-CMP-2の期待caseを追加。R2-4は現行参照を引継ぎv4・検証仕様版7・資源計画版5・実施計画版6へ同期。コード変更・検証実行・private読取り・学習なし |
| 6 | 2026-10-21 | §12へ管理回答を追記。R2-1〜4の対応計画を確認しS19-0受入・S19-1着手を承認。A-CMP-2cの数値補正と保存整理後のmanifest検証はS19-4までの補足事項として記録。検証・学習実行なし |
| 7 | 2026-10-21 | §12（S19-0受入・S19-1着手承認）を確認し、管理書を版4へ同期。§13にS19-1の実装方針・境界・静的確認項目を記録。§12.2の補足2件はS19-4までの対応事項として管理書へ記録。コード変更・検証実行・private読取り・学習なし |
| 8 | 2026-10-21 | S19-1を実装（`Stage5/stage5/s519/`の6ファイル、`FILES.md`）。§14に変更ファイル・Policyとの対応・構文確認・静的確認・残課題を記録し、静的監査を依頼。CPU/GPU実行・private読取り・学習なし |
| 9 | 2026-10-21 | §15へS19-1の静的監査回答を追記。samplerの形式検査、decoder再開段の検査、sampler保存記録の担当を補足事項として記録。新規6ファイルの構文確認成功。モデル実行なし |
| 10 | 2026-10-21 | §15（S19-1第1回静的監査）への対応を§16に記録。R1：samplerの保存状態の型・形式を一致判定の前に検査。R2：`decode_from`／`fp_stage`の不正な再開段を`resume_stage_invalid`で拒否。R3：完了epochと順列hashの記録を`epoch_record`／`verify_epoch_record`で提供し、保存はS19-4のcheckpoint・来歴が担当。`py_compile`成功。CPU/GPU実行・private読取り・学習なし |
| 11 | 2026-10-21 | §17に再監査結果を追記。R1〜R3を受入、6ファイル構文確認成功。S19-1受入、コミット完了確認後のS19-2実装着手を承認。実行検証は後続 |
| 12 | 2026-10-21 | §17（S19-1受入）を確認し、コミット`bab0e55`・作業ツリーcleanを確認してS19-2に着手。共通tokenizer・mean context・fusion、位置1〜4の区間Aと再開、C1の動画forward、tokenizer/fusionの初期化を実装。§18に差分・仕様対応・残課題を記録し静的監査を依頼。CPU/GPU実行・private読取り・学習なし |
| 13 | 2026-10-22 | §19にS19-2の静的監査結果を追記。C1四位置・tokenizer・fusion・初期化・M-1境界を確認し、実装範囲で受入。8ファイルの構文確認成功。非阻害の補足と後続検証を記録し、文書同期・コミット完了確認後のS19-3実装着手を承認。モデル実行なし |
| 14 | 2026-10-22 | §19（S19-2受入）の管理書同期後、コミット`7c9e7c1`を確認してS19-3に着手。presets・C2 block・C2初期化・初期state hash・Config/active/学習契約・state契約を実装し、§20に差分・仕様対応・残課題を記録して静的監査を依頼。CPU/GPU実行・private読取り・学習なし |
| 15 | 2026-10-22 | §21にS19-3静的監査を追記。固定契約の共有参照、有効context構造の照合、保存spec・seedの検査、optimizer設定の検査を修正依頼として記録。checkpoint tensor検査を補強推奨。全11ファイル構文確認成功。S19-3受入・S19-4着手は修正確認まで保留 |
| 16 | 2026-10-22 | §21（S19-3監査）への対応を§22に記録。R1：固定契約の深いコピー。R2：構築済みcontextの実属性を有効構造に記録しspecと照合。R3：保存specへの共通validator、初回入口でのexperimental拒否とpreset・seed・上書き記録の再検査。R4：AdamWの全group optionを固定・照合。補強：学習済みcheckpointのtensor事前検査。§20.3のファイル数を11へ訂正、`presets.py`・`init.py`の末尾空行を修正。`py_compile`成功。CPU/GPU実行・private読取り・学習なし |
| 17 | 2026-10-22 | §23に再監査結果を追記。R1〜R4とcheckpoint tensor検査の対応を受入。全11ファイル構文確認・diff check成功。S19-3を実装・静的監査の範囲で受入、管理書を同期しコミット完了確認後のS19-4実装着手を承認。要求記録のseed型検査は非阻害の補足として引継ぎ |
| 18 | 2026-10-23 | §23（S19-3受入・S19-4着手承認）を確認し、コミット`42c168f`・作業ツリーcleanを確認してS19-4に着手。§24にS19-4の分割計画（4a〜4e）とS19-4aの差分・仕様対応・残課題を記録し、静的監査を依頼。CPU/GPU実行・private読取り・学習なし |
| 19 | 2026-10-23 | §25にS19-4aの監査・受入を記録。5段階の分割を確認しS19-4b着手を承認。ゼロ損失生成・labels shape・正式学習入口の契約接続を非阻害の補足として引継ぎ。14ファイル構文確認・diff check成功。実行検証なし |
| 20 | 2026-10-23 | §25（S19-4a受入・4b着手承認）を管理書へ同期し、§25.2のloss補強2件を反映。S19-4b（`evaluation.py`・`inference.py`）を実装し、§26に差分・仕様対応・残課題を記録して静的監査を依頼。S19-4aは未コミットのため、4a・4bのファイル区分を明記。CPU/GPU実行・private読取り・学習なし |
| 21 | 2026-10-23 | §27にS19-4b監査結果を追記。動画別Recall@FPR、window不一致の動画別内訳、点単位指標のM層別を修正依頼として記録。推論CLIの4c移管と4aのloss補強を確認。15ファイル構文確認・diff check成功。4b受入・4c着手は修正確認まで保留 |
| 22 | 2026-10-23 | §27（S19-4b監査）への対応を§28に記録。R1：動画別Recall@FPRとmacro。R2：動画別のwindow不一致内訳。R3：M=1／M≥2層別の点単位指標。非阻害補足：Datasetのwindow設定の型検査。4c着手は再監査後とする。CPU/GPU実行・private読取り・学習なし |
| 23 | 2026-10-23 | §29に4b再監査結果を追記。R1〜R3とwindow設定型検査の対応を受入。15ファイル構文確認・diff check成功。管理書を同期し、修正コミット完了確認後の4c実装着手を承認。overall・空の層の出力形式を後続へ引継ぎ |
| 24 | 2026-10-23 | §29（S19-4b受入・4c着手承認）とコミット`1643a45`・作業ツリーcleanを確認してS19-4cに着手。保存・manifest・予測保持と整理・補助best・resume・台帳・来歴/資源・学習CLI/launcher・推論CLI・評価記録を実装し、§30に差分・仕様対応・判断依頼・残課題を記録。CPU/GPU実行・private読取り・学習なし |
| 25 | 2026-10-23 | §31に4c監査結果を追記。空動画保存、未完了attempt復旧、整理記録検証、checkpoint型、disk見積り、生成元来歴をR1〜R6として修正依頼。Q4c-1の専用input_check案を条件付き採用。21ファイル構文確認・bash構文確認・diff check成功。4c受入・4d着手は保留 |
| 26 | 2026-10-23 | §31（S19-4c監査）への対応を§32に記録。R1：空動画（M=0）の明示と訪問の網羅検査。R2：epoch1完了前の失敗からの再開始と、epoch20後の確定処理だけの再実行。R3：整理記録と後継best・manifestの照合、現在bestの保護。R4：版文字列の正規化とcheckpoint全体の型検査。R5：disk残り必要量の成分別見積り。R6：生成元（学習時保持／承認された再推論）の記録。補足2件。Q4c-1の接続計画。CPU/GPU実行・private読取り・学習なし |
| 27 | 2026-10-23 | §33に4c第2回静的監査を追記。R1・R3・R6と補足を確認。OrderedDictの保存前拒否、最終確定処理の復旧、整理後のdisk見積りを残修正事項とし、input_checkの入力内容への結び付けを補足。21ファイル構文確認・bash構文確認・diff check成功。4c受入・4d着手は保留 |
| 28 | 2026-10-23 | §33（S19-4c第2回監査）への対応を§34に記録。R4a：`OrderedDict`（state dict）と`_metadata`を厳密に許可。R2a：確定処理の冪等化（pointerの確認・修復、既存auxの一致検査、`run_complete`記録、finalize-onlyの失敗記録）。R5a：manifestへ公開時のfile sizeを記録し、整理後も観測sizeを使う。§32.1のR6記述を訂正。Q4c-1にH5内容のfingerprintを追加。CPU/GPU実行・private読取り・学習なし |
| 29 | 2026-10-23 | §35に第3回静的監査を追記。R4a・R2a・R5aの修正と文書同期を確認し、4cを実装・静的監査の範囲で受入。完了境界とfile size検査を非阻害の補足として記録。コミット完了確認後の4d実装着手を承認。実行検証なし |
| 30 | 2026-10-23 | §35（S19-4c受入・4d着手承認）とコミット`a41b63b`・作業ツリーcleanを確認してS19-4dに着手。`diagnose-s519`・S5-19共有schema・評価記録reader・比較・採否ロジック・比較CLIを実装し、§35.2の完了境界と`file_bytes`検査を接続。§36に差分・仕様対応・判断依頼Q4d-1・A-CMP-2c/2dの具体値・残課題を記録。CPU/GPU実行・private読取り・学習なし |
| 31 | 2026-10-23 | §37にS19-4d静的監査を追記。欠測runのQ計算、幾何入力失敗の伝達、必須未定義の判定、必須比較集計をR1〜R4として修正依頼。ユーザー採用に基づきQ4d-1の遠隔FP定義と併記条件を確定。26ファイル構文確認・bash構文確認・diff check成功。4d受入・4e着手は保留 |
| 32 | 2026-10-23 | §37（S19-4d監査）への対応を§38に記録。R1：欠測時のQ未定義と途中順位の明示。R2：幾何の診断対象・入力失敗・停止状態の記録と比較入口での照合。R3：評価成立を先に確認、C2追加効果の3状態。R4：seed値・標本SD・範囲、動画別paired差の分布とseed別差。Q4d-1をPolicy §6.4・検証仕様版8へ同期し、参照版を引継ぎv5・資源計画版6・実施計画版7へ同期。CPU/GPU実行・private読取り・学習なし |
| 33 | 2026-10-23 | §39に4d第2回静的監査を追記。R1・R2と遠隔FPの仕様同期を確認。幾何判定のseed順依存、必須比較集計・評価集合の残件をR3a・R4aとして修正依頼。順位の成立状態を補足。4d受入・4e着手は保留。実行検証なし |
| 34 | 2026-10-23 | §39（S19-4d第2回監査）への対応を§40に記録。R3a：P0幾何の判定を全seedの状態収集後の総合判定へ変更（seed順に依存しない）。R4a：必須指標のseed別比較集計、point Precisionの報告、P0幾何・macro Diceの除外内訳。§39.3：Qの算出可否と正式比較の成立を別fieldへ。CPU/GPU実行・private読取り・学習なし |
| 35 | 2026-10-23 | §41に4d第3回静的監査・受入を追記。R3a・R4aと順位表示の対応を確認。評価・順位成立と最終選択確定の区別を補足し、管理書を同期。コミット成功・作業ツリーclean確認後の4e実装着手を承認。実行検証なし |
| 36 | 2026-10-23 | §41（S19-4d受入・4e着手承認）とコミット`466492d`・作業ツリーcleanを確認してS19-4eに着手。4eの分割計画と4e-1（期待case一覧、結果管理、比較器、自己検査）を§42に記録し静的監査を依頼。CPU/GPU実行・private読取り・学習なし |
| 37 | 2026-10-24 | §43に4e-1の静的監査を追記。loss等価性のshape検査、結果管理の不正行・schema検査、失敗結果のJSON保存、勾配比較の閾値入力検査をR1〜R4として修正依頼。4e-1受入・4e-2着手は保留。自己検査は未実行 |
| 38 | 2026-10-24 | §43（S19-4e-1監査）への対応を§44に記録。R1：loss等価性のshape検査を演算前に。R2：不正行でもsummaryを生成、必須field・型・fixture hashの適用外の明示、invocation範囲の検査。R3：有限値の不一致の比率を`null`にし、recordは標準JSONに限定。R4：noise・閾値の入力検査。自己検査を33→50 caseに。構文確認のみ、自己検査は未実行。4e-2は未着手 |
| 39 | 2026-10-24 | §45に4e-1再監査・受入を追記。R1〜R4と追加自己検査を確認し、管理書を同期。4e-2の実装着手を承認。自己検査50 caseは未実行で、正式検証の合格ではない |
| 40 | 2026-10-24 | §45（4e-1受入・4e-2着手承認）を確認し、S19-4e-2を実装して§46に記録。FX-STUB（CUDA専用custom opをCPUで再現せず、OpenPointsの2つのmethodを検証processだけで置換）、合成H5・合成初期artifact・合成CLI run、V1の30ID・229 case全件の実装（1 process 1 ID）、自己検査gate付きlauncher、既存dummy testの回帰一覧。構文確認と静的照合のみで、V1・自己検査・回帰はいずれも未実行 |
| 41 | 2026-10-25 | §47に4e-2監査・管理回答を追記。ユーザー提示ログと保存JSON・source hashを照合。自己検査50件成功、V1は228 pass／1 fail、回帰10件成功。window期待値、L-1の測定・異常伝播、fixture再現性・hash、文書同期をR1〜R4として修正依頼。Q4e2-1/2の方式は採用可、4e-2受入・4e-3移行は保留。管理側での実行テストなし |
| 42 | 2026-10-25 | §47（4e-2監査）への対応を§48に記録。初回実行（run `20261025T102501Z`）の結果と唯一のfailの原因を追記。R1：24 frameは2 windowsとし、範囲・点数・重複点数を独立に検査。R2：G判定3箇所でcheckpointなし3回・3組からL-1のnoise・Tを求め、比較器の異常・欠落を0へ変換せず伝播。R3：検証用global seedの固定と、生成レシピhashとは別のfixture内容hash（構築modelの初期state、H5の値・shape・dtype、合成artifact）の記録。R4：文書同期。構文確認のみで、修正後のV1は未実行 |
| 43 | 2026-10-25 | §49に4e-2再監査・受入を追記。修正後V1（`20261025T104759Z`）全229件pass、自己検査50件成功、回帰（`20261025T104902Z`）10件成功を確認。R1〜R3のコード修正と結果・source hashの整合を確認し、4e-2を受入。管理書の最新結果・状態の同期後、4e-3の実装・構文確認・静的確認へ着手可。GPU実行等は別承認。管理側での実行テストなし |
| 44 | 2026-10-25 | 管理書の同期を含むコミット`2859ccd`を確認し、S19-4e-3を実装して§50に記録。V2の19ID・122 case全件の実装（実PointNeXt-S、FX-STUBは同居させない）、FX-GPU-S（R-3 §5.3の合成点群）・FX-GPU-L（R-3のL、K=2）、負例FX-NEG-LIST（V-ADP-3）・FX-NEG-SRC（V-ADP-5）、自己検査とV1合格のgate付きGPU launcher（`CONFIRM_S5_19_V2=1`必須）。構文確認と静的照合のみで、V2は未実行 |
| 45 | 2026-10-25 | §51に4e-3静的監査を追記。負例の正常対照・有限性、resumeの状態完全一致、推論の点対応、V1 gateのsource照合、容量検査の非有限勾配停止をR1〜R5として修正依頼。比較時state hashの記録を補足。Q4e3-1/2は条件付き採用可、4e-3受入・GPU実行は再監査まで保留。構文検査・diff check成功、実行検証なし |
| 46 | 2026-10-25 | §51（4e-3静的監査）への対応を§52に記録。R1：V-ADP-5で正常対照のF一致を先に確認し、shape・有限性を明示検査。R2：V-SR-2で保存境界の実RNG（Python・NumPy・torch CPU/CUDA）とsampler全状態を捕捉し、保存内容との一致とresume直後の一致を照合。R3：V-INF-1で各windowの元点index・集約先index・既存2経路のindexを独立の期待値と完全一致で照合。R4：V1 gateでresults・invocationsからsummaryを再計算し、記録ソースを現行fileと照合。R5：容量・時間検査のgroupで勾配normの有限性・更新・処理window数を確認。§51.3：artifact読込み後・G fixture後・比較開始時のstate hashを記録。構文確認のみで、V2は未実行 |
| 47 | 2026-10-25 | §53に4e-3再監査での修正解消・実装受入・合成GPU実行承認と、ユーザーによる初回V2（`20261025T122124Z`）の結果確認を記録。全122件収集、107 pass・15 inconclusive、終了code 4。6結果ファイルと現行ソース58件のhash一致を確認。全9条件のL・K=2容量検査は成功。判定不能15件の反復勾配診断を次の方針とし、V2全体合格・4e-4移行は未承認。管理側でのGPU実行なし |
| 48 | 2026-10-26 | §53を確認し、管理書を同期（版35）。V2判定不能15件の揺らぎの発生箇所を調べる診断計画を§54に記録（V2の合否判定とは別の診断専用script、L-1基準・上限は変えない、閾値緩和・合格までの再実行なし）。計画の確認を依頼。実装・実行はまだ行っていない |
| 49 | 2026-10-26 | §55に診断計画の監査回答を追記。case別の勾配対象、初回runとの同一性照合、custom op診断の固定条件・上限・解釈、診断の有効性・欠測記録、forward一致の根拠範囲の5点を補足。反映後の診断script実装着手を承認。GPU実行は実装後の監査で判断。V2合格・4e-4移行は未承認 |
| 50 | 2026-10-26 | §55（診断計画監査・条件付き実装承認）のD-R1〜D-R5を計画へ反映し、§54.2のforward一致の表現を補正。診断script（`check_dummy_s5_19_v2_noise_diag.py`／`.sh`）を実装して§56に記録（case別の反復経路、初回V2との同一性照合、D1〜D5、`valid`・状態・反復数の記録）。構文確認のみで、診断は未実行 |
| 51 | 2026-10-26 | §57に診断script監査を追記。動画Bの計算グラフ保持期間、途中失敗時の測定結果保持、出力行・終了code・収集記録の整合、初回runとの来歴照合を修正依頼。D4の最初のwindowへの限定と未観測opの明示を補足。構文検査・diff check成功。診断GPU実行は修正後の再監査まで保留 |
| 52 | 2026-10-26 | §57（診断script静的監査）への対応を§58に記録。DIAG-R1：V-VID-1の反復で動画Bの損失とgraphを保持してから解放。DIAG-R2：段階別の結果・完了回数・失敗理由の保存と、測定前の同一性確認。DIAG-R3：保存した行からの終了code、invocationとの照合、収集と有効完了の分離。DIAG-R4：共通コードの一致・参照ファイルhash・対象行の一意性の確認。§57.3：D4の対象window・呼出し数・捕捉数・未観測の明示。構文確認のみで、診断は未実行 |
| 53 | 2026-10-26 | §59に診断script第2回監査を追記。B1 graph保持、段階別記録、保存行と終了code、invocation照合、共通コード・参照hash照合、D4範囲明示を確認。B2入力の保持期間、最終CUDA同期失敗時の結果保持、不正target型でのsummary例外を残修正事項として記録。構文検査・diff check成功。診断GPU実行は保留 |
| 54 | 2026-10-26 | §59（診断script第2回監査）の残修正を§60に記録。DIAG-R1a：V-VID-1・D5で動画B2の入力を診断の終了まで保持。DIAG-R2a：結果を段階的に行へ書き込み、最終同期も段階として記録、段階外の例外でも取得済みの結果と反復数を保持。DIAG-R3a：summaryでtargetを文字列かつ期待一覧内として、`valid`を厳密なboolとして検査してから集約。構文確認のみで、診断は未実行 |
| 55 | 2026-10-26 | §61に診断script第3回監査を追記。B2入力保持、最終同期・外側例外時の取得済み結果保持、不正target型・valid型の検査を確認し、DIAG-R1a〜R3aを解消と判断。構文検査・diff check成功、V2記録対象58ファイルの一致を確認。15対象＋D5の3条件の合成GPU診断を承認。V2全体合格・4e-4移行は未承認 |
| 56 | 2026-10-26 | §61（診断script受入・診断GPU実行承認）に基づくユーザー実行の診断run `20261026T105435Z`の結果を§62に記録。18 targetすべて有効に完了し、初回V2との同一性も全件成立。custom op（grouping・three_interpolate）のbackwardは単体でも反復ごとに一致せず、勾配の完全一致はbackward順で最初のcustom opより前（head・FP4・位置1のcontext）に限られた。noise_totalは約8.9e-5〜2.6e-4で上限1e-4付近に分布。V2の方法の見直し候補を示し判断を依頼。V2の15件はinconclusiveのまま |
| 57 | 2026-10-26 | §63にユーザー採用の管理方針を追記。診断結果を確認し、B案（noise・許容差設計の具体化）を主軸、C案（決定的部分の厳密検査）を併用、識別力不足時にD案を検討する。比較対象別規則・正常対照・負例・固定手順の計画作成を依頼。具体的数値の緩和や既存結果の合格への変更は承認せず、仕様固定後の新run検証を要求 |
| 58 | 2026-10-26 | §63（B＋C方針の採用）を確認し、管理書を同期。V2のG比較49件（41 case）の一覧、揺らぎに対する相対検定を軸にしたB案の判定規則と数値の導き方、C案の決定的部分の扱い、正常対照・負例・識別力の確認手順、設計測定と確認実行の分離、来歴・集計を§64に提案。コード・判定値・GPU実行は変更・実施していない |
| 59 | 2026-10-26 | §65に§64の管理監査を追記。反復差に基づく比較の統計的位置づけ、N_abs導出の仮定、決定的群・parameter別検査の保護、追加測定の固定条件について修正を依頼。相対比較の設計方針と更新後catalog全件再検証に賛成するが、数値・改訂仕様・追加GPU実行の承認は保留。文書更新のみ |
| 60 | 2026-10-26 | §65（B＋C計画の監査）のBC-R1〜R4への対応と、修正した判定候補、対象・試行数・seed・摂動・停止条件・設計判断の基準を固定した設計用測定計画を§66に提出。合成fixtureの値を他の入力条件・実データへ一般化しない留保を明記。コード・判定値・GPU実行は変更・実施していない |
| 61 | 2026-10-27 | §67に§66の再監査を追記。BC-R1〜R4の対応進展を確認し、比較経路、S7の適用外項目、局所摂動の必須検出条件、実行量・再現条件、摂動の実効量について残件を提示。候補値の組合せと優先順位の明確化も依頼。計画承認・追加GPU実行は保留。文書更新のみ |
| 62 | 2026-10-27 | §67（設計用測定計画の再監査）のBC-R5〜R9と§67.3への対応を§68に記録。S1〜S9ごとのR・Q・T1・T2と元の検証目的、S7（SA3勾配）専用の局所摂動と適用外の扱い、局所摂動1e-3の必須検出への復帰とparameter別検査の置換判断の分離、処理回数と時間の見積もりの修正、実dtypeでの摂動量の確認と系統的摂動の作り方、αとN_absの独立な組合せと選択の優先順位を固定。コード・判定値・GPU実行は変更・実施していない |
| 63 | 2026-10-27 | §69に§68の監査結果を追記。S67の主要指摘への対応とS8・S9の比較経路を受け入れ、局所対象の選択、摂動seed、N_absの正確な値、処理回数の説明の修正を条件に設計用測定scriptの実装を承認。追加GPU実行・正式な閾値採用・V2全体合格は未承認。文書更新のみ |
| 64 | 2026-10-27 | §69（設計用測定計画の監査・条件付き実装承認）に基づき、BC-R10〜R13を反映した設計用測定script（`check_dummy_s5_19_v2_design_measure.py`／`.sh`）を実装し§70に記録。S1〜S9の経路、T0〜T4、候補6通りの事後判定、事前に固定した設計判断と選択順をsummaryに実装。構文確認のみで、GPU実行は未承認・未実施 |
| 65 | 2026-10-27 | §71に設計用測定scriptの静的監査結果を追記。BC-R10〜R13の反映とPython・shell構文検査、diff check成功を確認。非有限値の停止、例外時の打切りと途中記録保持、T4の実注入確認、T3の判定根拠保存を修正依頼し、GPU実行は修正後の再監査まで保留。文書更新のみ |
| 66 | 2026-10-27 | §71（設計用測定scriptの静的監査）への対応を§72に記録。DESIGN-R1：各反復の勾配の有限性を検査し非有限はerrorで設定を打ち切る。DESIGN-R2：最初に失敗した段階で設定を打ち切り、完了した試行・進行中の試行の反復数・完了したε条件を逐次保持。DESIGN-R3：T4でwindowごとの呼出し・注入・実効量を記録し、注入が計画どおりでなければ無効。DESIGN-R4：T3でも差（w・q・c）と、parameter型では対象parameterの実測差を保存。構文確認のみで、GPU実行は未承認・未実施 |
| 67 | 2026-10-27 | §73に§72の再監査結果を追記。非有限値検出・段階失敗後の停止、T4注入検証、T3の差保存の改善を確認。DESIGN-R2の残件としてT4の進行中ε条件・Q注入ログ、T3の完了済み摂動の例外時保持を修正依頼。Python・shell構文検査とdiff check成功。GPU実行は引き続き保留 |
| 68 | 2026-10-27 | §73（設計用測定scriptの再監査）の残修正DESIGN-R2a〜R2cへの対応を§74に記録。T4のε条件の記録を開始時に登録して直接更新、各Qの注入ログを実行前に接続、T3の保存先を先に登録して摂動ごとに更新。例外時もε条件の状態・反復数・ログと完了済み摂動を保持。構文確認のみで、GPU実行は未承認・未実施 |
| 69 | 2026-10-27 | §75に§74の再監査受入・設計用GPU実行承認と、ユーザー実行run `20261026T234210Z` の結果確認を記録。9設定の有効完了、3ファイルのhash一致、記録source31件の現行一致、候補判定1,050件の保存差からの再計算一致を確認。4比較型すべて候補なし。正常対照の判定不能・局所誤差の見逃しを分け、D案の具体化を依頼。V2全体合格・4e-4移行は未承認 |
| 70 | 2026-10-27 | §75（設計用測定の受入、6候補は未成立、D案の具体化依頼）を確認し、管理書を同期。D案の切り分け計画を§76に提案（対象演算と適用範囲、参照演算の正しさの確認、本番CUDA経路との対応、決定性の確認、局所・parameter誤差の検出、事前に固定する受入条件、時間・メモリ見積もり、停止条件）。実装・GPU実行は行っていない |
| 71 | 2026-10-27 | §77にD案計画の監査を追記。現行CUDAのfloat32契約に対するU1分離、参照加算の独立検証、U2/U3とW2の数値解釈、経路別測定と局所感度、実行範囲・資源計画を補正する条件で参照演算・記録用scriptの実装を承認。GPU実行・正式閾値・V2への適用は未承認。管理書を同期 |
| 72 | 2026-10-27 | §77（D案計画の監査・条件付き実装承認）とコミット`d124015`を確認。D-R1〜D-R6を計画へ反映し、検証専用の参照backward（`s5_19_v2_reference_backward.py`）と記録用検証script（`check_dummy_s5_19_v2_reference_check.py`／`.sh`）を実装して§78に記録。実行量・範囲・候補条件を固定。構文確認のみで、GPU実行は未承認・未実施 |
| 73 | 2026-10-27 | §79にD案新規3ファイルの静的監査を追記。Python・shell構文検査とdiff check成功。前提未成立時の停止、正常対照を要する負例判定、S7の判定統一、途中記録、単体検証の適用範囲、演算単体の来歴・受入条件を修正依頼。GPU実行は修正後の再監査まで保留 |
| 74 | 2026-10-27 | §79（D案実装の静的監査）を確認し、REF-R1〜R6に§77の承認範囲で対応して§80に記録。U0の結果を後続processへ引き継ぐgateと設定内の段階gate、正常対照・定義済みの差・有効な摂動を要する検出判定（T3・T4・S7）、途中記録の逐次保存、全4演算classのGPU単体検証と未検証演算の差替え拒否、S8・S9の捕捉、入力・上流勾配のhashと演算単体の受入条件を実装。構文確認のみで、GPU実行は未実施 |
| 75 | 2026-10-27 | §81に§80の再監査結果を追記。U0と設定内gate、未検証演算の拒否、正常対照を伴う検出、S7 channel検査、演算単体の来歴・逐次保存の主要対応を確認。識別力未成立でも候補条件成立となる集計、失敗時のprogress消去、U0内部の段階間gateを修正依頼。構文検査・diff check成功。GPU実行は保留 |
| 76 | 2026-10-27 | §81（D案実装の再監査）を確認し、残件REF-R1a・R4a・R1bに対応して§82に記録。段階の完了と識別力（必須負例の検出・見逃し・未評価）を分けて集計し、候補条件の成立に識別力の成立を必須化。停止時の進捗を保持。U0をU1→手計算例→GPU単体検証の段階gateに分割。構文確認のみで、GPU実行は未実施 |
| 77 | 2026-10-27 | §83に§82の再監査結果を追記。S81の3点の主要対応を確認したが、D案の必須parameter負例がB＋C用dm.REQUIREDの流用によりrecord_onlyとなる残件を指摘。D案専用の必須負例一覧、S7適用外、1e-2等の位置づけの固定を依頼。構文検査・diff check成功。GPU実行は保留 |
| 78 | 2026-10-27 | §83（必須負例の範囲の再監査）を確認し、REF-R1cに対応して§84に記録。B＋C用の`dm.REQUIRED`をやめ、§76.4に合わせて全体・局所・parameterの系統的摂動1e-3・1e-2とS1〜S5のT4全εを必須に固定（全体1e-2は設計用測定の関数で追加、S7のparameterは適用外、小さい全体摂動は参考）。構文確認のみで、GPU実行は未実施 |
| 79 | 2026-10-27 | §85に§84の再監査結果を追記。D案専用の必須6種、S7 parameter適用外、全体系統1e-2の追加と実効量確認、見逃し・未評価・未分類の総括への反映を確認し、REF-R1cを解消と判断。構文検査・diff check成功。§78.3・§80.2の合成データ・記録用GPU実行を承認。正式閾値・V2合格は未承認 |
| 80 | 2026-10-27 | §85の承認でユーザーがD案のGPU検証を実行（run `20261027T004331Z`）。U1 9件・手計算6例は成立したが、GPU単体検証がOpenPointsのimport失敗で例外となり、U0のgateによりS1〜S9は`not_run`。記録の整合を確認し、本番のpath関数を通してimportするよう修正して§86に記録。再実行は未実施・承認待ち |
| 81 | 2026-10-27 | §87に§86の監査を追記。ログ・3結果ファイルのhash、invocation、U0行hashと各設定のgateを照合。U0のimport例外と後続未実行、取得済み結果保持を確認。本番のimport補助関数を使う修正を受け入れ、判定基準を変えず同一範囲の新run再実行を承認。構文検査・diff check成功 |
| 82 | 2026-10-27 | §87の承認による再実行（run `20261027T010530Z`）の記録を照合して§88に記録。U0成立（4演算class・8例）、捕捉72呼出しはすべて受理（U2≤2.7e-8、U3≤1.9e-7）、forwardは全設定で維持。W1はS4〜S7で正確に成立し、S1〜S3・S8・S9では1つのencoder段のconv weight 1〜2個の残差で不成立。W2は全設定で成立。S6・S7は識別力成立、S4・S5はT3全検出・T4は勾配の実変化0で未評価。残差の調査案とcontext族のT4の扱いを判断依頼。追加実行なし |
| 83 | 2026-10-27 | §89に§88の監査結果を追記。3結果ファイルのhash・invocation・現行source34件・初回V2との同一性を確認し、今回の調査記録を受入。D案全体は未成立。W1残差は決定性設定による調査を先に計画し、必要なら層単位調査へ進む方針を提示。context族のT4は旧記録を保持し、影響する経路の負例を設計してから適用範囲を判断。追加GPU実行は未承認 |
| 84 | 2026-10-27 | §89（再実行の監査・次の調査方針）を確認し、§90にW1残差の切り分け計画（段階A：検証processだけでD1＝cuDNNの決定性、D2＝torch全体の決定性を要求してS1〜S3・S8・S9と対照S6のWを再測定、勾配hashを記録。段階B：残差の層で入力・上流勾配を固定した層単位の比較）と、context勾配に影響する負例（N1・N2：checkpoint経路で区間Aのsource・targetのforwardの値をずらす、N3：windowの取り違え）および旧T4との対応表の案を提出。§88.4の発生源の記述の断定を取り下げ。実装・GPU実行なし |
| 85 | 2026-10-27 | §91に§90の監査結果とユーザー指定の作業順序を追記。段階A実装に先んじて段階Bの原因判定・捕捉対応・単独比較・実行条件を設計修正するよう依頼。段階Aの分岐と対照、N1/N2のalias、N3の形状・対応関係の残件も明記。今回の範囲は計画修正で、実装・追加GPU実行は行わない |
| 86 | 2026-10-27 | §91（段階B設計修正の先行依頼）を確認し、§92に修正版を提出。段階B：判定の方向を入力側／出力側に改め、入力の活性と上流の勾配を独立に捕捉・対応付け、固定入力での層単独の計算（M1：`conv2d_weight`、M2：単独autograd）を決定性あり／なし各10回、対象・回数（B-1 25 pass、B-2 680回）・停止条件を固定し、上流への無制限のさかのぼりを撤回。段階A：D1の結果を5状態に分類し、D2へはW1残差だけを送り、S6はD1・D2の両方で測定、段階Bは有効なWを返した残差5設定で実施。N1・N2を消費側への注入に、N3を固定長tokenの取り違え（C2のみ、並べ替えだけの対照付き）に修正。実装・GPU実行なし |
| 87 | 2026-10-27 | §93に§92の監査結果を追記。原因切り分け・捕捉と単独計算の分離・範囲限定の主要対応を確認。対象Conv2dにbiasがない場合のM2の勾配対象と、対照S6にもD1の停止条件を優先することの2点を文書修正依頼。ユーザー指定により文書修正の確認まで段階A実装は保留。コード変更・GPU実行なし |
| 88 | 2026-10-27 | §93（段階B修正版の監査）を確認し、§94で文書修正。B-R1：対象Conv2dが正規化層付きで`bias=False`であることをコードで確認し、B-1でbiasの有無を記録、M2はbiasがなければ`bias=None`・勾配対象`[input, weight]`（人工biasなし）。B-R2：S6も前段の条件・例外・W2の停止条件を優先し、D1が`W1_residual`・`W1_holds`の場合だけD2へ送ると明記し、§92.1の対応表を同期。§92の該当箇所は§94で置き換え。実装・GPU実行なし |
| 89 | 2026-10-27 | §95に§94の確認結果を追記。B-R1・B-R2の解消と管理書への同期を確認し、段階Aの実装着手を承認。§94.1のBatchNorm表記を現行のStage5GroupNorm（8 groups）へ訂正するよう依頼し、モデル全体の状態復元・同一性確認は維持する旨を明記。GPU実行、段階B・新負例の実装は別途判断 |
| 90 | 2026-10-27 | §95（段階A実装着手承認）を確認し、§94.1の正規化層の表記をGroupNorm（`Stage5GroupNorm`、8 groups）に訂正。段階Aの記録用script・launcher（`check_dummy_s5_19_v2_determinism_check.py`／`.sh`）を新規に実装し、参照検証scriptに後方互換の引数（`through`、`u0_gate`のschema）を追加して§96に記録。D1・D2の設定と読み戻し、勾配hash、5状態の分類、D2への送付、段階Bの対象の判定、前回runとの照合を実装。構文確認のみで、GPU実行は未実施 |
| 91 | 2026-10-27 | §97に段階A実装の監査結果を追記。決定性設定の読み戻し・別process実行・S6送付条件・Wまでの実行範囲を確認。一方、W判定による最終同期例外の見落とし、試行途中停止時の取得済み勾配hash欠落、D1記録およびD2参照来歴の検証不足の3件を修正依頼。D1 GPU実行承認は保留。Python構文検査・bash -n・diff check成功、GPU未実行 |
| 92 | 2026-10-27 | §97（段階A実装の監査）を確認し、A-R1〜A-R3を修正して§98に記録。分類は`final_sync`を含む全段階の前段停止・例外を先に判定してからW2・W1を判定。勾配hashは有限性の確認の直後にpassごとに登録し、途中停止時も完了済みpassを保持。D1の記録を全体照合してから送付し、D2各行が参照したD1のrun ID・SHA-256をsummaryで照合。構文確認のみで、GPU実行は未実施 |
| 93 | 2026-10-27 | §99に§98の再監査結果を追記。最終同期例外をW判定より先に確認する分類、有限性確認直後のpass別hash記録と途中結果保持、D1記録の共通照合とD2参照来歴照合を確認し、A-R1〜A-R3を解消と判断。D1のみ合成データ・記録用GPU実行を承認。D2はD1記録確認後の別判断。Python構文検査・bash -n・diff check成功、管理側でGPU未実行 |
| 94 | 2026-10-27 | §99の承認でユーザーがD1を実行（run `20261027T075505Z_D1`）。記録を照合して§100に記録。収集・整合・決定性の設定・U0・同一性・前回runとの対応は成立。D1で、前回残差のあった5設定すべての参照経路の反復が正確に一致（勾配hashも全parameterで一致）、本番の揺らぎ（約1e-4）は残った。S1・S2・S8・S9・S6は`W1_holds`、S3はW2がR経路の`decoder_FP3`で不成立（比1.58）で`W2_not_met`。D2の送付対象はS6のみ、段階Bの候補はS1・S2・S8・S9。D2・段階B・S3の扱いの判断を依頼。追加実行なし |
| 95 | 2026-10-27 | §101にD1結果の管理確認とユーザー採用方針を追記。保存JSON・ログのhash、現行ソース、勾配hashの反復一致とS3のW2不成立を照合して調査記録を受入。D2はU0＋対照S6の記録用GPU実行を承認。段階BはS1・S2・S8・S9の実装を承認し、実行はコード監査後とする。S3は除外・閾値緩和をせず、既存記録分析と目的・回数・評価方法を固定した追加調査計画を依頼。D案全体は未成立を維持 |
| 96 | 2026-10-27 | §101（D1結果の受入と次の方針）を確認し、§102に3件を分けて記録。D2：既存launcherのD2 routingでU0＋S6を測る実行コマンドを提示（ユーザー実行待ち）。段階B：記録用script・launcher（`check_dummy_s5_19_v2_layer_isolation.py`／`.sh`）を実装し、参照検証scriptに後方互換の`extra_stages`を追加（B1：forward hookとtensor hookで活性・上流勾配を捕捉・照合、B2：固定入力でM1・M2を決定性あり／なし各10回）。S3：前回・D1の記録から、R経路`decoder_FP3`の不成立は基準側（本番の差の最大）の低下が大きく効いていること、同群が両run・両経路で比1超であることを示し、既存記録では標本の揺らぎと系統的なずれを区別できないため、重心距離と積の丸めの変種による追加調査の計画を提出。構文確認のみで、GPU実行なし |
| 97 | 2026-10-27 | ユーザーがD2を実行（run `20261027T083738Z_D2`）。記録を照合して§103に記録。収集・整合・決定性の設定（torch全体の決定性、`CUBLAS_WORKSPACE_CONFIG=:4096:8`）・D1 routingの全体照合と来歴の一致・U0・S6の前段はすべて成立。送付はS6だけで、他の5設定は測定なし。決定的な実装のない演算の例外は出ず、S6は`W1_holds`、本番モードの揺らぎ（約7.6e-5）は残った。段階Aは計画どおり終了（S1・S2・S8・S9は`W1_holds`、S3は`W2_not_met`、段階Bの候補はS1・S2・S8・S9）。追加実行なし |
| 98 | 2026-10-27 | §104に管理確認・監査結果を追記。D2のJSON・ログ・ソースhashを照合し記録を受入、段階Aの計画完了を確認。段階Bには非有限時の記録保持、配置復元とtensor再利用、初回／再計算不一致時の停止、window対応の完全照合等を修正依頼。S3計画には重心距離の解釈、距離定義、Q分割と実行順、参照2変種の反復一致、丸め介入の因果解釈を修正依頼。段階B・S3のGPU実行は保留、D案全体未成立を維持 |
| 99 | 2026-10-27 | §104を確認し、§105に3件を分けて記録。段階A：D2受入・計画された調査の完了を記録（S3のW2不成立、D案全体の未成立を維持）。段階B：LB-R1（非有限値をnullと理由で記録）、LB-R2（stride・memory formatの記録と復元・照合、M2のleafの再利用）、LB-R3（初回と再計算の不一致を独立した異常としてB2へ進めない）、LB-R4（fixtureからwindow対応を固定し、各passで過不足なく照合、5 passそろってから判定）、LB-R5（`mapping_failed`の状態を保存、B2の相対差を記録）を修正。S3：6試行48 passの順序固定、重心分析の距離の定義、既存W2型の再計算の別欄、2変種のモデル全体の反復一致の前提、解釈の表現と限界を反映した修正版計画を提出。構文確認のみで、GPU実行なし |
| 100 | 2026-10-27 | §106に§105の再監査受入と、チャット上で承認後にユーザーが実行した段階Bの結果を追記。全4設定・6層で入力と上流勾配の一致、weight勾配の揺らぎを確認。固定入力のM1・M2でも既定条件で再現し、決定性ありでは全組の10反復が一致。B1 20 pass・B2 560回の調査記録を受入。S3修正版計画に基づくscript実装着手を承認し、D1設定の完全な読み戻しとNoneの扱いの明確化を付記。S3 GPU実行・D案全体成立は未承認 |
| 101 | 2026-10-27 | §106（段階B結果受入・S3調査script実装着手承認）を確認し、段階Bの記録のhashと総括を照合。S3の調査script・launcher（`check_dummy_s5_19_v2_s3_w2_probe.py`／`.sh`）を実装して§107に記録。D1の設定を全項目で適用・読み戻し、前段gateの後に本番4試行→既定参照→丸め参照の順で48 pass、passごとのhash、2変種の反復一致の前提、重心からの絶対・正規化距離、`None`・形状の扱い、既存W2の試行別再計算、解釈の表現と限界を実装。構文確認のみで、GPU実行なし |
| 102 | 2026-10-27 | §108にS3調査scriptの監査結果を追記。D1設定・前段gate・48 pass・反復一致確認・距離定義・既存W2再利用を確認。一方、前提不成立時等の解釈無効化、本番距離範囲の下限を含む判定、途中集計保持を修正依頼。D1参考比較の読取り・一意性・来歴確認も依頼。GPU実行承認は保留。Python構文検査・bash -n・diff check成功、GPU未実行 |
| 103 | 2026-10-28 | ユーザーの監査結果追記依頼を受け、既存§108が管理回答のSP-R1〜SP-R4・確認範囲・GPU実行保留を収録済みであることを照合。重複節を作らず、§108.5に収録確認を記録し最終更新日を同期。新たなコード監査・GPU実行・承認変更なし |
| 104 | 2026-10-28 | §108（S3調査scriptの監査）を確認し、SP-R1〜SP-R4を修正して§109に記録。数値と解釈を分離し、全条件（段階・final_sync・設定不変・前提・全集計完了）の成立時だけ所見を作り、summaryで再計算・照合。範囲を下・内・上の3区分で記録。距離とW2の保存先を事前登録し群・試行ごとに逐次記録。D1参考比較は記録の全体照合と試行・passの形の確認後に限定。構文確認のみで、GPU実行なし |
| 105 | 2026-10-28 | §110に§109の再監査結果を追記。SP-R1・SP-R2・SP-R4の対応、重心距離の群別保存を確認。W2は試行・経路の保存先を登録したがrc.w2内の全群計算後に一括代入するため、同経路内の途中結果と停止群の記録が残件（SP-R3a）。修正後に再監査し、GPU実行承認は保留。構文検査・bash -n・diff check成功、GPU未実行 |
| 106 | 2026-10-28 | §110（S3調査scriptの再監査）を確認し、SP-R3aを修正して§111に記録。参照検証の`w2()`から1群分の`w2_unit()`を切り出し（数式・基準・返り値は不変）、S3調査のW2を試行・経路・群ごとに事前登録・逐次保存、所見の条件に全群の完了を追加。構文確認のみで、GPU実行なし |
| 107 | 2026-10-28 | §112に§111の再監査結果を追記。w2_unitへの切出しで既存の数式・返却値を維持し、W2の試行・経路・群ごとの事前登録と完了結果保持、未完了時の解釈抑止、summary表示の更新を確認。SP-R3aを解消と判断し、S3の合成データ・記録用GPU実行を固定回数1回で承認。構文検査・bash -n・diff check成功、管理側でGPU未実行 |
| 108 | 2026-10-28 | §112の承認でユーザーがS3調査を1回実行（run `20261028T133433Z`）。記録を照合して§113に記録。収集・D1設定・前段・6試行48 pass・集計・前提（参照2変種の反復一致、丸め積の単体受入）がすべて成立し、参照はD1 runのS3とhashが一致。REFが本番の重心距離の範囲の上にあったのはR・Qの`decoder_FP3`だけ（他の26は範囲内）、REF_ROUNDEDはR・Qとも重心に近づきRは範囲内・Qは上に残った。試行別の既存W2比は`decoder_FP3`で1.06〜1.62（8つ中2つが1.5超）。所見は補助的なもので原因は未確定。S3の扱いの判断を依頼。追加実行なし |
| 109 | 2026-10-28 | §114にS3実行記録の確認とユーザー採用方針を追記。48 pass・前段・参照2変種の反復一致・集計とファイルhashを確認して調査記録を受入。原因未確定の留保付きで限定調査を完了・クローズとし、既存W2不成立を維持。次はW2の位置づけを含むG比較規則・参照経路の受入条件の設計議論とする。追加GPU実行・gate変更・参照経路の正式採用は未承認 |
| 110 | 2026-10-28 | S54〜S113の60節を番号・本文を維持してGPU診断調査報告書へ移管。旧見出しと移動案内を保持。S115に本題への復帰と今後の長期調査の分離方針を記録。 |
| 111 | 2026-11-01 | §114・§115を受け、既存の記録だけから§116に設計案を提出。判定不能15件と既存調査の対応・不足、G比較の保証の3層、G比較規則（参照経路＋D1での厳密一致G-Rと、本番経路での誤り検出と記録G-P）、W2の3案（推奨はgateから外し代表性の記録とする案、失われる保証と補うものを明示）、比較の型ごとの必須負例、判定不能の条件、確定後の検証と影響範囲（V2全件の新run）を整理。コード変更・GPU実行なし |
| 112 | 2026-11-01 | §117に§116の監査結果を記録。負例検出と判定の整合、本番経路の必須検査、比較の境界条件、保存再開の識別力、W2-cの補完保証、再検証範囲の6点を補足依頼。G-R/G-P分離を支持し、W2-cを条件付きで推奨。仕様修正・計画提出へ進めるが、規則の正式採用・コード変更・GPU実行は承認しない。 |
| 113 | 2026-11-01 | §117（G比較規則設計案の監査）を確認し、G-R1〜G-R6を反映した版9案と識別力の検証計画を§118に提出。結果の状態の用語（検知と検出の区別、負例にはfailを要求）、G-Rの前提P1〜P6と比較手順（現行比較器の順序を継承、構造と数値の理由を分離、分母0・極小・空の比較）、比較の型ごとのG-Pの正常対照・負例・検出条件（本番の揺らぎの10倍かつ1e-3以上、正常対照で不成立）、V-SR-2の既存契約の維持と負例、W2-cの確認範囲と限界・停止条件H1〜H4、優先順位（error＞fail＞inconclusive＞needs_review）、41条件の必須負例とN3の扱い、自己検査・V1全件・V2全件の新run。検証仕様の正本は未変更、コード変更・GPU実行なし |
| 114 | 2026-11-01 | §119に§118の再監査を記録。検知と検出の区別、41条件への展開、V1/V2全件再検証の対応を確認。極小値・対象集合、期待例外、G-P正常対照とノイズ、保存再開のG-P、候補値と測定計画の残件を修正依頼。記録用script実装・GPU実行は保留。 |
| 115 | 2026-11-02 | §119（版9案の再監査）を確認し、G9-R1〜G9-R6を反映した改訂を§120に提出。期待parameter集合と群の事前固定、値の完全一致の定義、極小parameterの絶対判定と現行規則からの変更点、負例内部の結果と検出試験の分離（V-ADP-3の期待`CheckpointError`を有効な検出種別に）、G-Pの揺らぎの組と本番正常比較のずれによる独立したinconclusive、V-SR-2のE・Gの負例とG-P、丸め積の必須gate、H1の根拠・限界・境界、errorの保存、P5をR5・Q3全passに固定、G-R・G-Pの別process化、case別実行数（1,150 pass）と上限・途中停止時の集計、候補値の事前固定と採否の判断。検証仕様の正本・コードは未変更、GPU実行なし |
| 116 | 2026-11-03 | §121に§120の監査結果を追記。極小parameter・期待例外・G-P正常対照・保存再開・丸め積gate・候補値固定の主要修正を確認。別process間のH1照合と実行順、W1の判定範囲、G-Pのゼロ分母等、前段処理を含む実行量の残件を修正依頼。実装・GPU実行は保留。 |
| 117 | 2026-11-03 | §121（版9案改訂の監査）を確認し、残件4点への対応を§122に記録。G9b-R1：U0専用・fixture・G-R・G-Pのprocess構成と順序、負例を先に記録し採否を後から判定する方式（§118.9の停止の記述を置換）、H1のための参照1回目の勾配の保存とmanifestによる照合・欠損時の扱い、V-SR-2の条件ごとに1回作るfixtureの共有。G9b-R2：W1を参照経路のR内・Q内の再現に限定し、caseごとの反復対象を明記。G9b-R3：G-Pの相対差の構造・非有限・分母0の扱いと未定義時のinconclusive・not_evaluated、検出と数える前提の表。G9b-R4：U0の専用2 process、論理passの定義（1,150）、別枠の処理（93 process等）、回数の上限と期待件数。検証仕様の正本・コードは未変更、GPU実行なし |
| 118 | 2026-11-03 | §123に§122の監査結果を記録。H1のprocess間保存・照合と事後判定、共通fixture、W1の範囲、未定義値処理、U0専用2 processと93 process構成を確認。V-ADP-3の期待例外・logits検出にも勾配実変化を必須とする矛盾を1件修正依頼。設計の拡張や追加測定は求めず、実装・GPU実行は保留。 |
| 119 | 2026-11-03 | §123（残件対応の監査）を確認し、G9c-R1を§124で修正。§122.3の検出の前提を、共通の前提（正常対照・注入の帰属・実効量）と検出種別ごとの固有の証拠に分け、勾配の実変化は勾配による検出（注入型）だけに要求、V-ADP-3の期待`CheckpointError`とG-Pのlogitsによる検出では適用外として記録。§123.4の実装時の確認事項4点の扱いを明記。検証仕様の正本・コードは未変更、GPU実行なし |
| 120 | 2026-11-03 | §125で最新の修正§124を監査し、期待例外・logits検出への勾配実変化要求の解除を確認。注入型の入力摂動量検査とmissed／not_evaluatedの区別を承認条件として明記し、記録用script実装を承認。GPU実行・正式規則採用は別判断。管理書へ現行状態を同期。 |
| 121 | 2026-11-03 | §125の承認と補足2点（注入と数値摂動の両方の確認、検出基準未達はmissed）を反映し、識別力の検証の記録用script・launcher（`check_dummy_s5_19_v2_discrimination.py`／`.sh`）を新規に実装して§126に記録。候補の比較関数（G-R厳密一致・枝の和・G-Pの相対差と未定義）、自己検査30項目、93 process（U0専用2・FIX 9・R／P各41）、正常な試行とW1、H1の保存・照合・削除、必須負例、検出の分類、caseの状態、論理pass上限1,150、集約。V-SR-2の同一性の範囲などの具体化・変更点を理由付きで記載。既存ファイルは未変更、自己検査・GPU実行は未実施 |
| 122 | 2026-11-03 | §127に§126と新規script・launcherの監査結果を追記。ユーザー提示の自己検査30件成功と、管理側の構文・shell構文・diff検査成功を区別して記録。集約・期待例外・W2記録等の5点を修正依頼し、対応する自己検査追加と再監査までGPU実行承認を保留。 |
| 123 | 2026-11-03 | §127（識別力検証scriptのコード監査）を確認し、DISC-R1〜DISC-R5を修正して§128に記録。必須負例のIDと試行数の固定・照合（期待一覧に対する集計、欠落は未評価）、Rの負例の採用条件（R・Pの有効完了、H1、来歴）、V-ADP-3の期待例外の枝での非有限値のerror、W2・H4の代表性の記録（判定は止めない）、sourceとFIXの来歴の照合。集約を`evaluate_records()`に切り出し、合成記録による集約の自己検査12項目を含め計52項目に拡充。構文確認のみで、修正後の自己検査・GPU実行は未実施 |
| 124 | 2026-11-03 | §129に§128の再監査結果を記録。必須負例catalog・完了回数、P完了を含むR採用条件、期待例外の非有限値優先、W2/H4記録、source/FIX来歴照合の対応を確認。ユーザー実行の自己検査52件成功、管理側の構文・shell構文・diff確認成功を記録し、固定範囲の合成・記録用GPU実行を承認。正式規則採用とV2合否は別判断。 |
| 125 | 2026-11-03 | §129の承認でユーザーが識別力の検証を1回実行（run `20261103T071400Z`、約7分）。記録を照合して§130に記録。自己検査52項目成功、93 processの収集・来歴・論理pass 1,150が成立。41条件でW1、G-Rの正常比較（39条件は厳密一致、V-GRAD-3の2条件は許容差内の一致）、G-Pの正常の検査、H1が成立。V-GRAD-3の正常差はB_TOLの1/10以下。識別力はV-GRAD-4・V-GRAD-3・V-VID-1・V-ADP-3・V-SR-2で成立、V-GRAD-2はC1-1・C2-1の本番経路N1が検出の下限1e-3に届かず不成立。V-VID-1・V-SR-2でH4（主にencoder_stage1）。ユーザー採用の扱い3点（V-GRAD-2は閾値を変えず不成立、H4は記録、H1・B_TOLの余裕の小ささを付記）を記録。追加実行なし |
| 126 | 2026-11-03 | §130冒頭に管理確認、未解決事項、G-R正常比較の訂正（39条件厳密一致・枝の和2条件許容差内）を追記し、本文・履歴の表現も修正。§131にA案を中心とする仕様・限定再検証計画の新規ファイル作成依頼、既存チャット継続、停止・復帰条件と承認境界を記録。 |
| 127 | 2026-11-03 | §131を受け、新規ファイル`stage5_s5_19_4e_3_grad2_limited_revalidation_plan.md`（版1、案）を作成し、§132で提出。A案（G-RとG-Pの保証の分担、G-Pの要求の下限を相対1e-2級とする）、V-GRAD-2のG-PのN1・N2を1e-2必須・1e-3記録のみ、実変化がK_GP（2）倍以上の前提、B案との比較、18 process・480論理passの限定再検証、判定表・停止条件・本題への復帰条件。管理書・FILES.mdに参照を追加。コード変更・GPU実行なし |
| 128 | 2026-11-03 | §133に§132・限定再検証計画版1の監査を追記。8条件・18 process・480論理pass、1回で区切る方針を支持。故障規模の根拠・保証範囲、K_GPの判定前提化、scope別の既定動作、記録のみの負例の集約を修正依頼。計画修正後に実装可否を判断する。 |
| 129 | 2026-11-04 | §133（限定再検証計画の監査）を確認し、計画書を版2へ修正して§134に記録。保証を指定fixture・seed・負例での検出に限定し、誤りの種類と数値の対応表を削除（1e-2は固定の合成ストレス量の候補）、旧計画の必須負例1e-3の不成立を維持。K_GPを前提から外し補助記録に。full・grad2のscope契約とseedの固定、比例関係の記述の訂正。記録のみの負例について記録の完全性・実行異常・識別力を分離。コード変更・GPU実行なし |
| 130 | 2026-11-04 | §135に計画版2の再監査結果を追記。LR-R1〜R4の対応を確認し、A案・固定合成ストレス1e-2、K_GPの判定からの除外、scope分離、記録のみの負例の扱いを限定再検証の設計として受入。専用script・launcherと自己検査の実装を承認。GPU実行・規則正式採用は別判断。計画書・管理書へ承認状態を同期。 |
| 131 | 2026-11-04 | §136にV-GRAD-2限定再検証のscope実装（計画§6.1・§6.2）を提出。静的確認は成功、実機の自己検査は118項目すべて成功、GPU未実行。コード監査を依頼 |
| 132 | 2026-11-04 | §137にscope実装監査を追記。scope別契約、参考負例と異常の分離、判定表を確認し、実機自己検査118件成功を保存JSONで照合。§136.4の4点を受入。grad2に限る1回の記録用GPU実行を承認し、終了コードと限定検証成立の区別を明記。 |
| 133 | 2026-11-04 | §138にV-GRAD-2限定再検証のGPU実行結果を記録（run `20261104T095517Z`）。判定表は5行すべて成立、必須116件`detected`、記録のみのN1 1e-3はC1-1・C2-1で`missed`。監査を依頼 |
| 134 | 2026-11-04 | §139にGPU結果監査を追記。限定再検証を受け入れ、正式採用用の統合仕様・実装計画の文書化へ復帰。管理書・限定計画の状態表記を同期 |
| 135 | 2026-11-04 | ユーザー確認を受け、§139.4の依頼表題を明確化し、§139.6に実装チャットへの提出物・文書作成の完了条件を追記 |
| 136 | 2026-11-04 | §140に統合仕様と実装・検証計画（版1、正式採用前の案）の提出を記録。判断事項J1〜J8を依頼。Policy §7.3のL-1との関係を判断事項とした |
| 137 | 2026-11-04 | §141に統合仕様版1の監査を追記。INT-R1〜R4の修正依頼とJ1〜J8への監査上の推奨を記録。正式採用・実装着手は保留 |
| 138 | 2026-11-04 | §142に統合仕様・実装計画版2の提出を記録（INT-R1〜R4と補足に対応）。J1〜J8の正式判断を依頼 |
| 139 | 2026-11-04 | §143に版2の再監査を追記。INT-R1・R2・R4の解消を確認し、INT-R3a・R3bを依頼。正式採用・実装着手は保留 |
| 140 | 2026-11-04 | §144に統合仕様・実装計画版3の提出を記録（INT-R3a・R3bに対応）。J1〜J8の正式判断を依頼 |
| 141 | 2026-11-05 | §145に版3再監査を追記。残件解消・統合設計受入、J2〜J8のA案採用、J1のユーザー判断と実装承認の区別を記録 |
| 142 | 2026-11-05 | §146にユーザーのJ1（A案）の採用を記録。Policy・検証仕様版9・統合仕様版4へ同期（段階1）。比較器と自己検査（2a）の実装を提出 |
| 143 | 2026-11-05 | §146.6に2aの実機確認の結果を記録（自己検査128件、移植の確認ともexit 0）。2aの監査を依頼 |
| 144 | 2026-11-05 | §147に段階1・2aの監査を追記。正本同期・比較器・CPU結果を受け入れ、2b・2c実装とCPU合成自己検査への着手を承認 |
| 145 | 2026-11-05 | §148に2b・2cの実装を提出。実機のCPU確認とコード監査を依頼 |
| 146 | 2026-11-05 | §148.6に実機のCPU確認の結果を記録（3コマンドともexit 0）。コード監査を依頼 |
| 147 | 2026-11-05 | §149に2b・2c監査を追記。CPU結果・hashを確認し、GINT-R1・R2の修正と合成検査を依頼。次段階の実行承認は保留 |
| 148 | 2026-11-05 | §150にGINT-R1・R2への対応を提出。実機のCPU確認と再監査を依頼 |
| 149 | 2026-11-05 | §150.5に実機のCPU確認の結果を記録（3コマンドともexit 0）。再監査を依頼 |
| 150 | 2026-11-05 | §151にGINT-R1・R2の再監査結果を追記。2b・2cを受け入れ、CPUのV1全229件・回帰10件への着手を承認。V2 GPU実行は別承認 |
| 151 | 2026-11-05 | §152に新sourceのV1全229件・回帰10件の結果を記録。V2のGPU実行の判断を依頼 |
| 152 | 2026-11-05 | §153にV1・回帰の監査結果を追記。両結果を受け入れ、自己検査・V1 gate通過を条件にV2の新run 1回を承認 |
| 153 | 2026-11-05 | §154にV2全122件のGPU合成検証の結果を記録（run `20261105T141026Z`、全件pass、exit 0、H4 54行）。受入とH4の扱いの判断を依頼 |
| 154 | 2026-11-06 | §155に独立した記録照合とH4等の管理判断を追記。V2結果・S19-4e-3を受け入れ、4e-4の計画提出を依頼 |
| 155 | 2026-11-06 | §156にS19-4e-4の計画（版1）を提出。V1・V2の再確認を含む順序とK1〜K7の判断を依頼。実装・実データ読取りは未実施 |
| 156 | 2026-11-06 | §157にK1〜K7と追加3事項への回答、計画の必須補足R1〜R4、反映後の限定実装承認を追記 |
| 157 | 2026-11-06 | §158に§157の計画への反映を報告（計画版2）。実装・CPU検査・実データ読取りは未実施 |
| 158 | 2026-11-06 | §159に計画版2の再監査結果を追記。追加設計を受入れ、読取り順序等の補足を示して限定実装への着手可を確認 |
| 159 | 2026-11-06 | §160に4e-4の実装と合成caseの作成を報告（計画版4）。構文・静的確認のみで、CPU検査・実データ読取りは未実施。コード監査を依頼 |
| 160 | 2026-11-06 | §161に4e-4コード監査結果を追記。修正必須4件を依頼し、受入・CPU検査着手を保留 |
| 161 | 2026-11-06 | §162にE4-R1〜R4の修正を報告（計画版5）。構文・静的確認のみで、CPU検査・実データ読取りは未実施。再監査を依頼 |
| 162 | 2026-11-06 | §163に再監査結果を追記。E4-R1・R3・R4の修正を確認し、確定後の一時ファイル削除例外に関するE4-R2aを依頼。CPU検査承認は保留。構文・静的確認のみ |
| 163 | 2026-11-06 | §164にE4-R2aの修正を報告（計画版6）。構文・静的確認のみで、CPU検査・実データ読取りは未実施。再監査を依頼 |
| 164 | 2026-11-06 | §165にS164の再監査結果を追記。E4-R2aの主経路の解消を確認しCPU合成検査着手を承認。複合失敗時の報告コード整合をE4-R2bとして依頼し、実データ実行前の対応条件を明記 |
| 165 | 2026-11-06 | §166にE4-R2bの修正とCPU検査の実行手順を報告（計画版7）。構文確認のみで、CPU検査はユーザーの実行待ち |
| 166 | 2026-11-06 | §167にCPU合成検査（run `20261106T061522Z`）の結果を報告。306件全pass。結果の監査を依頼 |
| 167 | 2026-11-06 | §168にS166・S167の監査と判断回答を追記。E4-R2b・CPU合成306件を受入。入口・launcherの限定合成確認と4e-5計画作成の範囲を明記 |
| 168 | 2026-11-06 | §169に4e-5計画（版1）の提出を記録。§168を管理書・4e-4計画（版9）へ同期。C-1〜C-6とK1〜K4の判断を依頼。実装・実行は未実施 |
| 169 | 2026-11-06 | §170にS169・4e-5計画版1の監査とK1〜K4回答を追記。seed対応の期待値と片側未定義の判定範囲を修正依頼。計画同期後の再確認まで4e-5実装を保留 |
| 170 | 2026-11-06 | §171にACMP-P1・P2とK1〜K4の反映を報告（4e-5計画版2、Policy §6.4、管理書）。再確認を依頼。4e-5の実装・実行は未実施 |
| 171 | 2026-11-06 | §172にS171・4e-5計画版2の再確認結果を追記。ACMP-P1・P2とK1〜K4の反映を確認し、4e-5実装着手を承認。CPU実行はコード監査後 |
| 172 | 2026-11-06 | §173に4e-5の実装とC-1〜C-5の修正、4e-4の入口・launcher case作成を報告（4e-5計画版3、4e-4計画版10）。構文・静的確認のみで未実行。コード監査を依頼 |
| 173 | 2026-11-06 | §174にS173のコード監査を追記。隔離の事後検出、A-CMP source記録の不足、幾何境界caseの期待値を修正依頼。計画との差3事項へ回答し、CPU実行を保留 |
| 174 | 2026-11-06 | §175にACMP-R1〜R3と記述修正の反映を報告（4e-5計画版4、4e-4計画版11）。構文・静的確認のみで未実行。再監査を依頼 |
| 175 | 2026-11-06 | §176にS175・計画・コードの再監査を追記。ACMP-R1〜R3を静的確認上受入、A-CMPおよび追加入口caseを含むCPU合成検査を承認。隔離の限界と結果提出条件を維持 |
| 176 | 2026-11-06 | §177に§176の同期とCPU実行のコマンドを記録。コード変更なし、CPU検査はユーザーの実行待ち |
| 177 | 2026-11-06 | §178にA-CMP（run `20261106T072516Z`、67件）と4e-4のCPU合成検査（run `20261106T072533Z`、385件）の結果を報告。全pass。結果の監査を依頼 |
| 178 | 2026-11-06 | §179にS178と保存ログの監査結果を追記。4e-4・4e-5とS19-4実装段階を受入。管理書の古い進捗表の同期、S19-5への移行、後続残作業と正式検証の境界を明記 |
| 179 | 2026-11-06 | §180にS19-5（V0）監査資料の提出を記録。§179を管理書・計画・索引へ同期。V0-1〜V0-5の判断を依頼。コード変更なし |
| 180 | 2026-11-06 | §181にV0-1〜5への回答を追記。現状保存コミットと最終source固定を区別。source依存補強、4e-4自己検査の正式手順追加、履歴script保持、V-CAP-2のV3非追加を決定 |
| 181 | 2026-11-06 | §182にV0-2の修正とV0-3〜5の同期を報告（監査資料版2）。構文・静的確認のみ。source集合の監査を依頼 |
| 182 | 2026-11-06 | §183に並行作業の結果の確認と統合を記録（監査資料版3、4e-4計画版16、4e-5計画版9）。§171・§173・§182の記述を訂正。J-3、J-4は未適用。コード変更なし |
| 183 | 2026-11-06 | §184にJ-3、J-4、D-12の適用を報告（監査資料版4、4e-5計画版10）。構文・静的確認のみ。監査を依頼 |
| 184 | 2026-11-06 | §183.8にS182再監査結果を追記。既存§183・§184を保持し、確認時点と対象を区別。V0-2〜5の反映確認、外部依存手順・tree一致・旧集計への補足を記録。V0完了・最終固定は未承認 |
| 185 | 2026-11-06 | §185にS182〜S184と並行作業の統合再監査を追記。J-3改定を受入、A-CMP変数衝突・dirty集計・設定変更来歴の修正を依頼。D/J事項と下書き受入条件を整理。V0完了・最終固定は保留 |
| 186 | 2026-11-06 | §186にV0-R1〜3の修正、§185.4・§185.5の文書同期、合成確認の計画を報告（監査資料版5、4e-4計画版17、4e-5計画版11）。構文・静的確認のみ |
| 187 | 2026-11-06 | §187に合成確認の結果を報告。A-CMP 67件、4e-4 386件はpass、V1は226 pass・3 fail。fail 3件は確認の期待値の誤りとして修正し、V1の再実行待ち |
| 188 | 2026-11-06 | §188にV1の再実行の結果を報告（229件全pass）。§182〜§187の再監査を依頼 |
| 189 | 2026-11-07 | §189にS186〜S188の再監査を追記。開発時の合格記録とsourceを照合。finalize-onlyの拒否方針を承認し、負例経路・Git取得失敗・文書同期をV0-R4〜6として依頼。V0完了・最終固定は保留 |
| 190 | 2026-11-07 | §190にV0-R4〜6の修正と合成確認の計画を報告（監査資料版8、4e-4計画版18）。構文・静的確認のみ |
| 191 | 2026-11-07 | §191に修正後の合成確認の結果を報告（source照合、`git_state`、回帰、A-CMP、4e-4、V1のすべてがpass）。§189〜§191の再監査を依頼 |
| 192 | 2026-11-07 | §192にS190・S191の再監査を追記。V0-R4・R5を受入、合成結果とsourceを照合。V0-R6の局所的な文書同期を依頼。V0完了・最終固定は引き続き保留 |
| 193 | 2026-11-07 | §193にV0-R6の残りの同期、下書きの結果とsource hashの対応付けの実装、V0残事項の計画版1を報告。構文確認のみ |
| 194 | 2026-11-07 | §194に下書きの合成確認の結果を報告（3本・36件全pass、記録したsource hashは現在と一致）。計画版1の監査を依頼 |
| 195 | 2026-11-07 | §195にS193・S194の管理監査を追記。V0-R6解消、36件・source延べ64項目の対応確認。残事項計画A案・a案を補足条件付きで採用し、限定実装・静的照合の範囲を承認 |
| 196 | 2026-11-07 | §196にV0残事項(2)〜(4)の実装を報告（計画版3、監査資料版11）。構文・静的確認のみ。(5)は未着手 |
| 197 | 2026-11-07 | §197に(2)〜(4)の開発時の確認の結果を報告（すべてpass、source hash一致）。§195〜§197の監査を依頼 |
| 198 | 2026-11-07 | §198にS196〜S197の監査を追記。(2)〜(4)・下書き6ファイルを限定受入。合成結果とsource一致を確認し、親source33件・延べ119項目へ訂正。(5)継続、V0完了・固定は保留 |
| 199 | 2026-11-07 | §199に§198の同期と件数の確認を報告（親source 33へ訂正、延べ項目数は118のまま）。(5)を継続 |
| 200 | 2026-11-08 | §200にS199の監査を追記。管理側S198の総数119を118へ訂正し、文書同期を受入。管理書の計画版参照に軽微な同期依頼。(5)継続、V0完了・固定は保留 |
| 201 | 2026-11-08 | §201に残事項(5)の静的照合の第1版を報告（差異5件、うち判断事項R5-1）。§200.3の管理書の版表記を修正 |
| 202 | 2026-11-08 | §202にS201の確認結果と管理回答を追記。R5-1案1を採用し、残静的照合の範囲・区切りとR5-2〜5の扱いを指定。V0完了・固定は保留 |
| 203 | 2026-11-08 | §203にR5-1の修正（学習launcher、4e-4の確認）と§202の同期を報告。構文・静的確認のみ。(5)は継続 |
| 204 | 2026-11-08 | §204にR5-1の修正後の開発時の確認の結果を報告（すべてpass、source hash一致）。(5)は継続 |
| 205 | 2026-11-08 | §205にS203・S204の監査を追記。R5-1を環境組立て・伝達の範囲で受入。A-CMP 67、4e-4 388、V1 229とsourceを照合。残静的照合を継続、V0完了・固定は保留 |
| 206 | 2026-11-08 | §206に残事項(5)の静的照合 版3を報告（3区分の整理、R5-6）。§205.4の状態表記を同期 |
| 207 | 2026-11-08 | §207にS206の監査とR5-6への回答を追記。照合範囲の整理を受入、案1の限定検査追加を承認。全8組合せ・独立参照・source対応を指定。追加のユーザー判断不要、V0完了・固定は保留 |
| 208 | 2026-11-08 | §208にR5-6の検査の追加（V-KEY-1 `C2-1`、r/n/fの8組合せ）と§207.4の文書同期を報告。構文・静的確認のみ |
| 209 | 2026-11-08 | §209にR5-6の検査を含むV1の開発時の結果を報告（229件全pass、8組合せと対照がpass、source一致）。(5)の完了の判断を依頼 |
| 210 | 2026-11-08 | §210にS208・S209監査を追記。全8組合せ・V1 229件とsourceを確認し、R5-6・(5)を受入。V0静的監査通過、最終固定作業への移行を承認。正式実行は別途 |
| 211 | 2026-11-08 | §211に§210の同期と最終固定の準備（作業ツリーの状態、98ファイルの追跡の内訳）を報告。コードの変更なし |
| 212 | 2026-11-08 | §212に固定commit `75b794d`の証跡とJ-1の記録の準備、S19-6の開始範囲の整理を報告。S19-5の完了の判断を依頼 |
| 213 | 2026-11-08 | §213に固定commitの確認と管理回答を追記。S19-5完了、J-1の限定読取りと条件充足後の正式S19-6を承認。現在の文書dirtyと固定sourceを区別し、手順修正・実行revisionの記録を指定 |
| 214 | 2026-11-08 | §214に§213の同期と修正済みJ-1の手順を報告。文書のcommitを依頼。J-1・S19-6は未実行 |
| 215 | 2026-11-08 | §215にJ-1の実機記録の結果を報告（環境は想定どおり、本体cleanは未充足）。dirtyで止まるJ-1に修正し、文書commitの後の再実行を依頼 |
| 216 | 2026-11-08 | §216に修正済みJ-1の実行結果を報告（clean検査で停止、exit=1）。文書commitの後の再実行を依頼 |
| 217 | 2026-11-08 | §217に文書commit（`f668d3d`）とJ-1の結果を記録し、開始条件の充足を報告。正式S19-6の手順を提出（未実行） |
| 218 | 2026-11-08 | §218に文書commit・J-1の受入と正式CPU検証手順の監査を追記。失敗伝達、run特定・段階間照合、環境対応の3点を修正依頼。追加のユーザー判断不要 |
| 219 | 2026-11-08 | §219に§218のR1〜R3の反映（実行手順と照合スクリプト、合成の動作確認）と正式S19-6の実行計画を報告。§217.3は廃止。正式S19-6は未実行 |
| 220 | 2026-11-09 | §220に正式S19-6の結果を報告（5段階・6つのgateすべて通過、独立の照合も一致）。S19-6完了の判断を依頼 |
| 221 | 2026-11-09 | §221にS219の手順とS220正式結果の監査を追記。正式S19-6を受入・完了。S19-7の計画作成へ移行し、GPU等の実行承認は分離 |
| 222 | 2026-11-09 | §222にS19-7（V2）の実行計画、事前確認（開発時V2は現行sourceと不一致で結果に数えない、照合スクリプトの合成確認）、実行手順・照合スクリプトを提出。計画・3時間上限・GPU実行の判断を依頼 |
| 223 | 2026-11-09 | §223にS222監査を追記。対象・比較方針は整合。実行環境の束縛、中断時の子process停止、照合の件数・対応を修正依頼。GPU実行は保留、3時間＋終了猶予のユーザー判断を依頼 |
| 224 | 2026-11-09 | §224に§223のR1〜R3と補足の反映（実行手順の関数化、照合の追加、実機の合成確認2件）を報告。GPU実行は未承認 |
| 225 | 2026-11-09 | §225にcommitと合成確認の結果（check test 14件pass、lib test 2件FAIL）、原因（`s7_start`）と修正、lib testの再実行を報告 |
| 226 | 2026-11-09 | §226にlib test再実行の結果（12件pass、ダミーの残りなし）と観察（watchdogのKILL表示）を報告し、再監査・時間予算・GPU実行の判断を依頼 |
| 227 | 2026-11-09 | §227にS224〜S226再監査を追記。R1〜R3と26件の合成確認を受入。watchdog通知の扱いを限定し、時間予算了承・文書commit・gate充足後のV2 1回を条件付き承認 |
| 228 | 2026-11-09 | §228に§227の同期（§224.3の訂正、証拠の範囲、lib testの後片付けの注記）と正式V2の実行条件・提出内容を報告。GPUは未実行 |
| 229 | 2026-11-09 | §229に正式V2（run `20261109T015726Z`）の結果を報告：両gate通過、122件pass、G evidence成立、V-CAP-1全9条件で余裕10%以上、exit 0、H4 45行。§222.2の余裕の記載（26〜28 GB→23.55〜28.29 GB）を訂正。受入とH4の扱いの判断を依頼 |
| 230 | 2026-11-09 | §230にS228〜S229監査を追記。正式V2とS19-7を受入・完了。H4 45行を確認し留保継続、旧runの範囲表記を訂正。次はS19-8計画作成、実読取りは未承認 |
| 231 | 2026-11-09 | §231に§230の同期（管理書版157、訂正3点）とS19-8（V3）の計画を報告：工程S8-0〜S8-4、読取り範囲と上限、外側の手順、失敗の扱い、pins記入の影響（prepareの34件の一致を確認）。判断J8-1〜5を依頼。実データ・GPUは未実行 |
| 232 | 2026-11-09 | §232にS231とcommitの監査、J8-1〜5回答を追記。外側手順実装・S8-0を承認し、実読取りは別承認を維持。pins例外の照合方法と出力上限・checkpoint読込みの記述を明確化 |
| 233 | 2026-11-09 | §233にS19-8の外側の手順・関数・照合スクリプト・S8-0(a)のgate確認・合成確認2件（lib 18件、check 52件）の実装とhash、S8-0の実行手順を報告。実データ・GPUは未実行 |
| 234 | 2026-11-09 | §234にcommit `6b352cd`とS8-0の結果（(a)gate pass・拒否0・34件一致、(b)lib 18件・check 52件pass）、J8-2の回答（過去hashなし）を報告し、S8-1の承認を依頼 |
| 235 | 2026-11-09 | §235にS233〜S234・commit・外側手順の監査を追記。S8-0受入、J8-2回答を受領。文書commit・gate充足後のS8-1を限定承認。pins採用と実V3は別判断 |
| 236 | 2026-11-09 | §236に§235の同期とS8-1の実行手順（外側6ファイルのhash照合、`prepare --past none`）、報告する内容を記載。実データは未実行 |
| 237 | 2026-11-09 | §237にS8-1の結果を報告：P1通過、P2はrun IDの衝突で実データを読む前に停止。外側の手順を修正（`s8_after_newest`、lib test 22件）し、再監査と再実行の方法の判断を依頼 |
| 238 | 2026-11-09 | §238に修正のcommit `c82506d`とlib testの再実行の結果（22件すべてpass）を報告し、再監査と再実行の方法の判断を再度依頼 |
| 239 | 2026-11-09 | §239にS236〜S238監査を追記。P1成功とP2の読取り前停止を確認、秒待ち修正・合成22件を受入。案Aを追加1回承認、旧記録保持と版・ログ更新を指定 |
| 240 | 2026-11-09 | §240に§239の同期（秒待ちの保証範囲の訂正、並行実行しない条件）と、修正版のhash照合つきの追加1回の実行手順を記載。未実行 |
| 241 | 2026-11-09 | §241にS8-1の追加1回の結果（両gate通過、P1・P2とも通過、exit 0。P1のhashは初回と一致、P2のhashとepoch）を報告し、S8-1の受入とS8-2への移行の判断を依頼。pinsの値の案を記載 |
| 242 | 2026-11-09 | §242にS240〜S241監査を追記。S8-1受入、観測hashの将来基準への採用、S8-2記入・提出を承認。pins全体digestと実V3は別承認 |
| 243 | 2026-11-09 | §243に§242の同期と、`independent_past_hash`の値の不整合（`none`は本番で不可）の訂正依頼、照合スクリプトの修正（check test 54件）、完成pinsの案（digest `7cfaf437…4690`）と記入手順を報告。pinsは未記入 |
| 244 | 2026-11-09 | §244に照合スクリプト修正のcommit `9f36564`とcheck testの再実行の結果（54件すべてpass）を報告し、値の訂正・再監査・記入の指示を再度依頼 |
| 245 | 2026-11-09 | §245にS243〜S244監査を追記。S242のnoneをnone_recordedへ訂正、checker修正・54件合格を受入。訂正版pinsの記入と確認を承認、全体digest承認は実ファイル提出後 |
| 246 | 2026-11-09 | §246に§245の同期とpinsの記入・確認の手順（§243.6、pinsはcommitしない）を記載 |
| 247 | 2026-11-09 | §247にpinsの記入と確認の結果（digest `7cfaf437…4690`、738 bytes、外側確認2件と本番`load_pins`がexit 0、変更はpinsだけ）を報告し、§242.5でのdigest承認を依頼 |
| 248 | 2026-11-10 | §248にS246〜S247監査を追記。実ファイル・提出案・ログ・共有summary・残り97件を照合し、§242.5で完成pinsのdigestを承認。固定完了とV3実行は別判断 |
| 249 | 2026-11-10 | §249に§248の同期、V3 gateの差分照合の不具合（`git diff`が根からのpathを出す）と`run.sh`の1行修正、pins・修正・文書の3つのcommitと固定確認の手順、J8-4の了承予定の記録を記載 |
| 250 | 2026-11-10 | §250に3つのcommit（`5611169`・`ac0e313`・`b8b269a`）とS8-2の固定確認（clean、`--relative`の差はpins 1件でstage5_diff ok、97件一致、digest一致、すべてexit 0）を報告 |
| 251 | 2026-11-10 | §251にS249〜S250監査を追記。gateの相対path修正とcommit後の固定確認を受入、S8-2完了。S8-3手順提出と時間予算の明示了承を次の条件とし、冒頭の旧状態を訂正 |
| 252 | 2026-11-10 | §252に§251の同期（管理書版171、古い表記の訂正）、S8-3の実行手順・開始gate・コマンド（承認digestを明示、外側ツール3件のhash確認、1回、自動再実行なし）を記載し、V3（E1〜E3）の実行承認を依頼 |
| 253 | 2026-11-10 | §253にS252の手順・gate監査を追記。固定hashと構文・コードとの整合を確認し、同期・commit・cleanと開始gateを条件にV3 E1〜E3を1回承認。追加ユーザー判断不要、E4・正式学習は対象外 |
| 254 | 2026-11-10 | §254に§253の同期（管理書版172）、§252.2-6の「確認フラグ＋3入力」への表記訂正、実行の条件と実行後の照合を記載 |
| 255 | 2026-11-10 | §255にV3（E1〜E3）の実行結果（session `20261109T173209Z_v3`、run `20261109T173211Z`、HEAD `497deec`、両gate通過、4件pass、ΣM 87、E3の差0、exit 0）を報告し、S8-4の受入を依頼 |
| 256 | 2026-11-10 | §256にS254〜S255監査を追記。共有run・ログ・session・sourceを照合し正式V3を受入、S8-4完了。E1 runtimeの意味を確認し、E4の別承認用計画とS19-9開始条件整理を依頼 |
| 257 | 2026-11-10 | §257に§256の同期（管理書版174）、E4の計画（固定済み本体は変えない、walltimeの決め方、外側の手順への`e4`の追加、確定記録の受渡し、承認・停止・受入条件）、S19-9の開始条件（A-CMPの75 sourceが現在と一致）を記載し、K9-1〜K9-3を依頼。§256の追記で冒頭の状態行に置き換わっていた過去の表の5行と更新履歴の見出し行を、HEADの内容に復元 |
| 258 | 2026-11-10 | §258にS257監査とK9-1〜3回答を追記。D0限定確認・外側e4実装・予算算定方式を条件付き採用。対象確認、summaryとsourceの結合、外側合成検査、具体上限の承認を指定 |
| 259 | 2026-11-10 | §259に§258の同期（管理書版175、§257.1の環境説明の訂正）、D0の手順（`d0_size.py`、合成テスト15件、コマンド、上限5分）、外側e4の実装方針を記載。§258の追記で置き換わっていた6行を再度HEADから復元 |
| 260 | 2026-11-10 | §260にS259監査を追記。D0の限定読取り・算定・出力を確認。timeoutへのKILL猶予追加を条件に合成検査後のD0を1回承認。過去6行の復元を確認し、今回のメタ更新を冒頭に限定 |
| 261 | 2026-11-10 | §261に§260の同期（管理書版176）、D0のtimeoutを`--kill-after=60s 300s`へ修正したコマンド、caseの名前と重複検査の範囲の補足を記載 |
| 262 | 2026-11-10 | §262にD0の結果（合成15件pass、162件、B＝810,648,410 byte、W＝120分、外側130分、exit 0）とWの算定を記載し、E4の時間予算へのユーザー了承を依頼 |
| 263 | 2026-11-10 | §263にS261〜S262監査を追記。3ログと固定hash・算定を照合しD0を受入。内側120分・外側130分等へのユーザー了承を記録。E4実行はコード・合成結果・手順の受入後に別承認 |
| 264 | 2026-11-10 | §264に§263の同期（管理書版178）、外側e4の実装（run.sh `54553d0e…7477`、check.py `c2faa358…4a5a`、check test 95件、run test 43件（4行だけ差し替えた複製）、e4_record）と合成検査のコマンドを記載し、コード監査を依頼 |
| 265 | 2026-11-10 | §265に合成検査の結果（commit `afc5719`、check test 95件pass、run test 35件pass・8件FAIL）、原因（すぐに終わるcaseの直後に同じ秒でsession名が衝突し、gateの前で拒否）、`run_test.sh`の修正（`next_second()`、`6f645ff5…02ed2`）と再実行のコマンドを記載 |
| 266 | 2026-11-10 | §266にrun testの再実行の結果（commit `c8d20f9`、43件pass、exit 0）とE4の実行手順（外側ツール6件のhash確認、`run.sh e4 --approved 7cfaf437…4690 --walltime 120`、通過時だけ`e4_record.py`）を記載し、§264のコード監査とE4の1回の実行承認を依頼 |
| 267 | 2026-11-10 | §267にS264〜S266のコード・ログ監査を追記。外側接続43件成功を確認し、summary整数型照合の不足E4-O1を指摘。型修正・checker再検査・hash同期後にE4実行承認を判断。予算了承は継続 |
| 268 | 2026-11-10 | §268に§267の同期（管理書版181）、E4-O1の修正（walltimeとfile_countを`type(value) is int`で照合、check.py `5da029cb…0848`、check test 102件 `7fac2e27…fc00`）、check testの再実行のコマンド、E4の実行手順の更新（check.pyのhash、期待する結果の説明）を記載 |
| 269 | 2026-11-10 | §269にE4-O1の修正のcommit（`38b5412`）とcheck testの再実行の結果（102件pass、追加7件を含む、exit 0）を記載し、E4の1回の実行承認の判断を依頼 |
| 270 | 2026-11-10 | §270にS268〜S269再監査を追記。E4-O1解消、102件成功と実行手順のhash整合を確認。同期・commit・cleanと開始gateを条件にE4を1回承認、成功後の確定記録hash照合も対象。追加ユーザー判断不要 |
| 271 | 2026-11-10 | §271に§270の同期（管理書版183）と、E4の実行の条件・読取り範囲・停止時の扱い・提出物を記載 |
| 272 | 2026-11-10 | §272にE4の実行結果（HEAD `7479ba0`、session `20261109T200157Z_e4`、run `20261109T200158Z`、summary `ab2b3976…d6e4`、両gate通過、162件、内容不変、fingerprint `e7ea4b9f…a1b9`、record `d818730b…0622`がsummaryと一致、launcher約2秒）と所要時間の検討を記載し、E4の受入と値の固定を依頼 |
| 273 | 2026-11-10 | §273にS271〜S272監査を追記。E4・確定記録hash照合を受入、後続用4値を固定。約2秒の解釈と検証限界を記録し、S19-9計画提出を依頼。正式学習は未承認 |
| 274 | 2026-11-10 | §274に§273の同期（管理書版185）とS19-9の計画（seed42の9条件を各epoch1まで逐次、gateにE4・A-CMP（summary `9eb1659f…6dfd`）の照合、RUN_ROOT案、性能指標は共有しない、runごと90分の上限案、disk 20 GB以上、新しい外側スクリプト案）を記載し、K10-1〜K10-5を依頼 |
| 275 | 2026-11-10 | §275にS274計画監査・K10-1〜5回答を追記。private RUN_ROOT、共有制限、新規外側手順を採用。最終epochのresource_stops、private生ログ、容量・時間外挿の補強を指定。学習予算はユーザー了承待ち |
| 275.1 | 2026-11-10 | §275.5にK10-3の時間予算へのユーザー了承を追記。現行の了承待ち表記を更新し、正式学習の実行承認は別途とする境界を維持 |
| 276 | 2026-11-10 | §276に§275の同期（管理書版186）とS19-9段階Iの外側の手順（`stage5_s5_19_s19_9_run.sh` `c07723b7…bd74`、extract `41a2833b…bbb9`、check `81517c6e…55b0`、check test 65件、run test 42件）、P1〜P4の反映、合成検査のコマンドを記載 |
| 277 | 2026-11-10 | §277に段階Iの合成検査の結果（commit `7019340`、check test 65件pass、run test 42件pass、本物のA-CMP・E4共有記録の照合を含む）と実行手順（外側ツール9件のhash確認、`stage5_s5_19_s19_9_run.sh phase1 --approved 7cfaf437…4690`）を記載し、コード監査と段階Iの1回の実行承認を依頼 |
| 278 | 2026-11-10 | §278にS276〜277監査を追記。合成65件・42件とhash一致を確認。P1-A〜Cの修正を依頼し、段階I実行を再監査まで保留。時間予算の再了承は不要 |
| 279 | 2026-11-10 | §279に§278の同期（管理書版188）とP1-A（A-CMPの67 caseを固定catalogと完全照合）、P1-B（共有前の厳密な型検査、runの外を読まない、privateのpathを含むエラー出力をprivateへ）、P1-C（ledgerの順序・件数、identityのhash、厳密な整数・bool）の修正、合成検査のコマンド（check test 107件、run test 47件）を記載 |
| 280 | 2026-11-10 | §280に修正後の合成検査の結果（commit `e447ee1`、check test 107件pass、run test 47件pass）と、新しいhashの段階Iの実行手順を記載し、再監査と実行承認を依頼 |
| 281 | 2026-11-10 | §281にS279〜280再監査を追記。P1-A〜C修正、合成107件・47件、実行用9ツールのhashを確認。段階Iの1回の実行を承認し、段階II以降・再実行の判断を分離 |
| 282 | 2026-11-10 | §282に§281の同期（管理書版190）と、段階Iの実行の条件・停止時の扱い・正常終了後の照合と予算gateの材料を記載 |
| 283 | 2026-11-10 | §283に段階Iの実行結果（HEAD `b27b96f`、9 runすべてepoch1完了、両gate通過、exit 0、1 run 1551〜1575秒、GPU peak reserved 6.68〜6.96 GiB、RAMの空き約83%、run約46 MB）と予算gateの材料（残り531 epoch 229.9時間、予備込み287.4時間、disk約15 GB、段階IIのrunごとの上限案10.5時間、phase2の外側の手順の実装が必要）を記載し、受入と判断を依頼 |
| 284 | 2026-11-10 | §284にS282〜283監査・判断1〜5への回答を追記。段階I受入、段階II外側実装を承認。全体暫定予算と段階II上限はユーザー了承待ち、学習実行は別途判断 |
| 284.1 | 2026-11-10 | §284.6にユーザー判断を追記。段階II171epochの時間予算を了承済みへ更新。残り360epochは段階II完了時に判断し、全体予算の一括承認とはしない |
| 285 | 2026-11-10 | §285に§284の同期（管理書版192）と段階IIの外側の手順（`phase2_run.sh` `623b8101…9c4d`、extract `abefc093…480f`、check `7ad1a1e3…6ecc`、check test 78件、run test 41件。段階Iのファイルは変えず再利用）、合成検査のコマンドを記載 |
| 286 | 2026-11-10 | §286にphase2の合成検査の結果（commit `1bc32ea`、run test 41件pass、check test 76件pass・2件FAIL）、原因（照合スクリプトの要約が不正値でTypeError、テストのrootの名前の長さでrun_dir_bytesが変化）と修正（check `11b5f293…1859`、check test 79件 `00dc3af2…27c1`）、再実行のコマンドを記載 |
| 287 | 2026-11-10 | §287にcheck testの再実行の結果（commit `f51af45`、79件pass、run test 41件と合わせ合成検査すべて通過）と段階IIの実行手順（外側ツール11件のhash確認、`phase2_run.sh phase2 --approved 7cfaf437…4690`）を記載し、コード監査と段階IIの1回の実行承認を依頼 |
| 288 | 2026-11-10 | §288にS285〜287コード監査結果を追記。P2-R1（評価成果物照合）、P2-R2（予算計測範囲）の修正と計測表記の補足を依頼。段階II実行は再監査まで保留、予算了承は維持 |
| 289 | 2026-11-10 | §289にユーザー採用の2並列事前検証方針と計画作成依頼を追記。比較・停止・本題復帰条件を先に固定し、正式run保持と実行承認の境界を明記 |
| 290 | 2026-11-10 | §290に§288・§289の同期（管理書版195）、P2-R1（固定epochと残る仮bestの評価を評価の契約で照合、`fixed_evaluations_verified`）、P2-R2（予算はlauncherの時間だけ、取出し・照合は別に計測）、§288.4の表記（validationとsanity3の合算）、合成検査のコマンド（check test 96件、run test 45件）、2並列の事前検証の計画書`stage5_s5_19_s19_9_parallel_pilot_plan.md`版1の要約とK11-1〜K11-6を記載 |
| 291 | 2026-11-10 | §291に修正後の合成検査の結果（commit `639816c`、check test 96件pass、run test 45件pass）と、新しいhashの段階IIの実行手順（逐次に戻る場合に使う）を記載し、再監査とK11-1〜6の判断を依頼 |
| 292 | 2026-11-10 | §292にS290〜291監査を追記。P2-R1・R2受入、K11-1〜6へ条件付き回答。epoch 1は予備比較に限定し、pilot計画修正・予算了承・実行監査を分離 |
| 292.1 | 2026-11-10 | §292.5にpilot時間予算のユーザー了承を追記。通常最大4.5時間・限定追加込み最大6時間の経過時間枠を確定。計画修正・実装監査・GPU実行承認の条件は維持 |
| 293 | 2026-11-10 | §293に§292の同期（管理書版197）と、PP-R1〜R4を反映した2並列の予備比較の計画書版2（比較の前提の確認、groupごとの数値差、launcherの区間による短縮率、区間の重なりの記録、停止の条件、経過時間の枠とlauncherの時間の総和の区別、P2の段階）を記載し、再監査を依頼 |
| 294 | 2026-11-10 | §294にS293・pilot計画版2監査を追記。P1外側実装を補足条件付き承認。記録の参照階層、正当なnorm未定義、区間推定の限界、資源閾値を指定。追加ユーザー判断なし、GPU実行は未承認 |
| 295 | 2026-11-10 | §295に§294の同期（管理書版198）、計画書版3（PP2-A〜C）、P1の外側の実装（`pilot_run.sh` `6a9e66c1…025f`、compare `19b6de99…c1e4`、check `777fb4e2…a417`、check test 69件、run test 53件。所有PGIDの監視と停止、launcherの区間の分離、停止時も判定を記録、追加の1回の可否）と合成検査のコマンドを記載 |
| 296 | 2026-11-10 | §296にP1の合成検査の結果（commit `4c59a42`、check test 69件pass、run test 30件pass・23件FAIL）、原因（テストの偽のnvidia-smiがprocessのないときexit 1、監視は規則どおり`monitor_failure`で停止）、テストの修正（`exit 0`、起動の記録を先に書く。`ed9e5b83…a355c`）と再実行のコマンドを記載 |
| 297 | 2026-11-10 | §297にrun testの再実行の結果（commit `6c1e982`、53件pass、check test 69件と合わせ合成検査すべて通過）とP1の実行手順（外側ツール11件のhash、`pilot_run.sh pilot --approved 7cfaf437…4690`、見込み1.5〜2時間）を記載し、コード監査とP1の1回の実行承認を依頼 |
| 298 | 2026-11-10 | §298にS295〜297監査を追記。合成69件・53件と実行用hash一致を確認。P1-R1〜R3の修正を依頼しGPU実行は保留。時間予算の再了承は不要 |
| 299 | 2026-11-10 | §299にP1-R1〜R3と§298.5の修正を記載（pilot_run `d21602ca…e8c5`：起動のhandshake、一覧の後に所有の記録を読む、終了した群を許さない、同時のTERMと共通の期限、`stops.txt`、`procs`と`owned_read_failures`。compare `573dd80d…9e6b`：分岐ごとの閾値と集計、負の値、`train.groups`。check `c1f9286b…5051`。check test 87件・run test 73件の見込み、計画書版4）。合成検査の手順を提出 |
| 300 | 2026-11-10 | §300に§299の合成検査の結果（commit `6239392`、check test 87件・run test 73件すべてpass、handshake・一覧の取得中の起動・存在しないPID・取り直しの失敗・TERMの無視の各caseを含む）と、更新したhashによるP1の実行手順（§297.1に代わる）を記載し、再監査と1回の実行承認を依頼 |
| 301 | 2026-11-11 | §301にS299〜S300の管理監査を追記。P1-R1〜R3と計測記録の補足、合成87件・73件、ログと実行用hashを確認し受入。文書同期・commit・clean確認を条件に§300.1のP1を1回承認。retry_parallel・P2・正式段階II・本番並列は対象外 |
| 302 | 2026-11-11 | §302にP1の実行結果を記載（commit `bb9046b`、session `20261110T155015Z_pilot`、exit 0、判定`return_to_sequential`：S 0.9791、f 2.0285／2.0436、GPU最大47.9%、peak合計43.5%、RAM最小78.6%、GPU使用率ほぼ100%で計算が律速、数値の差は警戒値超だが判定の理由ではない）。計画書§9により逐次の段階IIへ戻り、§291の手順による実行承認を依頼 |
| 303 | 2026-11-11 | §303にP1の共有ログ・session再監査と判断3件への回答を追記。S=0.9791、f=2.0285/2.0436を再計算し逐次復帰を確認。数値差は記録保持、計算律速・処理重複の断定を補足。段階IIの逐次171epochを既承認予算内で1回承認 |
| 304 | 2026-11-16 | §304に段階IIの実行結果を記載（HEAD `694031e`、session `20261110T224836Z_phase2`、9 runすべて`phase2_complete`、両gate・照合通過、exit 0、launcher合計266,776秒）。学習高速化の調査（版5）とscript案をdocsへ移して提出し、段階II・調査の受入、script監査、§9の合成測定の1回の実行承認を依頼 |
| 305 | 2026-11-17 | §305にS304の管理監査を追記。段階IIの9 run・171epochを受入。高速化調査は仮説を含む静的記録として受入。測定scriptの基準設定・検証判定・途中記録・実行境界・メモリ計測にSP-R1〜R5を依頼しGPU測定を保留。段階III・IVは測定結果後に判断 |
| 305.1 | 2026-11-17 | §305.6にユーザーの予算回答を追記。合成測定の小試行＋本測定、合計最大2時間を承認。SP-R1〜R5修正・再監査とGPU実行承認は引き続き必要 |
| 306 | 2026-11-17 | §306に§305の同期と測定scriptのSP-R1〜R5の修正を記載（検証の段と速度の段の分離、不一致での停止、逐次の記録、実行の境界と合計7200秒の上限、メモリの基準）。外側の手順とCPU検査（66件）を追加し、実行の手順を提示 |
| 307 | 2026-11-17 | §307にCPU検査の結果を記載（commit `197b850`、66件すべてpass、exit 0）。検査の範囲と未確認の事項（GPU上の動作は小試行で確かめる）を示し、再監査、§307.2の手順による合成測定のGPU実行、`none`の予算12 GiBの判断を依頼 |
| 308 | 2026-11-17 | §308にS306〜307再監査を追記。CPU66件・提出hashの一致を確認。SP2-R1〜R4の追加修正を依頼しGPU実行保留。noneの推定予算12 GiBを採用。合計7200秒の了承を維持、追加ユーザー判断なし |
| 309 | 2026-11-17 | §309に§308の同期とSP2-R1〜R4の修正を記載（勾配の欠落を消さない収集と比較、固定設定と記録の完全照合・来歴の照合、時間の記録の検査と外側の手順の終了コードの修正、共有出力のpath・process名の除去と実行可能なコマンド）。CPU検査110件・外側の手順の合成検査28件と実行の手順を提示 |
| 310 | 2026-11-17 | §310にCPU検査の結果を記載（commit `93058b3`、CPU検査110件・外側の手順の合成検査28件すべてpass、exit 0）。再監査と§309.4の手順による合成測定のGPU実行の承認を依頼 |
| 311 | 2026-11-17 | §311にS309〜310の再監査を追記。SP2-R1〜R4、CPU110件・shell28件、hash・構文を確認して受入。小試行1回と結果確認後の本測定1回を承認。既存ログを切り詰めるtee手順を排他作成へ置換、予算の再了承不要 |
| 312 | 2026-11-17 | §312に合成測定の結果を記載（HEAD `fc28704`、小試行25行・本測定152行、exit 0、`check_record`通過）。検証12 caseすべてpass、memo÷m1＝0.51〜0.52、none÷m1＝0.50〜0.51（3 window）、memoのpeakはm1とほぼ同じ、FPSがCUDA時間の93〜95%、勾配の差は逐次同士と同じ桁。共有ログのworkspace絶対path（warning）を報告。方式A／B／Cの材料を示し、受入と判断を依頼 |
| 313 | 2026-11-17 | §313にS312と小試行・本測定の確認結果を追記。hash・時間・速度比・全再生検証を確認して合成測定を受入。絶対path逸脱を記録保持、A/B方式選択と残り360epochの実行承認は分離 |
| 313.1 | 2026-11-17 | §313.6にB採用とseed 42との経路差の容認を記録。実装・CPU検査・監査の作業10〜20時間、GPU検証3〜8時間を概算として提示。具体計画でケース・予算・終了条件を確定する |
| 313.2 | 2026-11-17 | §313.7に実作業20時間・GPU検証8時間のユーザー承認を記録。後続検証にも及ぶ短縮効果への期待を根拠とし、seed 100で問題が生じた場合はmemo継続を中断してM-1の360epoch学習を優先する条件を追加 |
| 314 | 2026-11-17 | §314に§313の同期と、座標演算memo（B）の統合仕様・実施計画（版1）の提出を記載（新module・学習の契約への記録・新固定source R_B・CPU/GPU検証・seed 100/200の手順・停止と復帰・予算の記録）。監査、判断J-B1〜B6、P1着手の承認を依頼 |
| 315 | 2026-11-17 | memo計画版1を監査。J-B1〜B6へ回答し、予算範囲・M-1復帰手順・勾配判定・memo検査と回帰範囲の明確化（MB-R1〜R4）を依頼。P1は修正版確認まで保留 |
| 316 | 2026-11-17 | §316に§315の同期と、memo計画版2（MB-R1：実作業の範囲、MB-R2：外側の手順の2分岐と復帰用source、MB-R3：G-R・G-P・統合・実データの検証契約、MB-R4：常時の検査・関数の復元・既存検証の分類）、J-B1〜B6・§315.4の反映、Policy I-7aの追加を記載。P1着手の承認を依頼 |
| 317 | 2026-11-17 | S316・memo計画版2を再監査。MB-R1〜R4の主要修正を確認し、補足条件付きでP1実装・CPU検査へ着手承認。入力照合・異常回収・実データ勾配比較等の確認事項と管理側工数推定を記録 |
| 318 | 2026-11-17 | §318に§317の同期を記載（memo計画版3：値の照合を更新の前に確定、flagと参照の寿命、in-placeの拒否、出力の仕様の照合、実データのM-1対memoのG-P、負例N-M1・N-M2a・N-M2b、resumeのS4-6、継承の門、外側の手順の置き場所。Policy I-7aの照合の時点）。P1に着手 |
| 319 | 2026-11-17 | §319にP1の1段目を記載（`geometry_memo.py`新規、`model.py`・`trainer.py`・`config.py`・`state.py`・`errors.py`・入口・`.sh`の変更、CPU検査35件、V1・input_checkの回帰の更新）。計画からの具体化6点と実機の実行手順を提示 |
| 320 | 2026-11-17 | §320にP1の1段目の実機の結果を記載（memoのCPU検査35件・V1 229件pass、4e4のV3自己検査127件pass、input_check自己検査263件中1件fail）。failはpinsの承認（commit `5611169`）以降の自己検査の期待値の不整合で、今回の変更によらないと分析し、修正の案の判断を依頼 |
| 321 | 2026-11-17 | S318〜S320と本体差分・CPUログを監査。成功結果を確認、pinsの古い自己検査期待値の修正を承認。保存recomputeのschema検証と負例追加を依頼し、P1開発継続とGPU未承認を明記 |
| 322 | 2026-11-17 | §322に§321の同期を記載（pinsの自己検査を承認値で確かめる形へ置換、MB-C1：記録した`recompute`の厳密なschema、CPU検査52件、計画版4、GPUでしか確かめられない項目の一覧、2段目の着手） |
| 323 | 2026-11-17 | §323にP1の修正の再検査の結果（memo 52件、input_check自己検査263件、V3自己検査127件、4e4 exit 0）と、2段目の順序の変更（2b→2c→2a）と道具の設計（計画版5 §3.3）を記載 |
| 324 | 2026-11-17 | S323の修正再検査を受入。pins期待値・MB-C1を解消と判定。2段目の順序変更と独立検証器を了承し、設定復元・集計完全性・source照合の実装条件を付記 |
| 325 | 2026-11-17 | §325に2bの1段目を記載（VB-G1の検証器、`geometry_memo.py`の区間・演算ごとの記録数、CPU合成検査45件、外側の手順）。U0の継承の選択と、予算の見通し（約20〜20.5時間）と範囲を絞る案(a)(b)の判断を依頼 |
| 326 | 2026-11-20 | S325のVB-G1に3件の修正を依頼。U0継承・削減案(a)(b)へ回答し、CPU結果の提出と残作業の再見積りを依頼。GPU実行未承認を維持 |
| 327 | 2026-11-20 | §327に§325のCPU検査の実機結果（memo 52件、VB-G1検査45件）、MB-G1（更新group全体の容量、state作成と保持の2 group）・MB-G2（capacityも9条件）・MB-G3（G-Rの反復の一致を必須）の修正（検査52件）、U0の継承の根拠（V2のU0記録とsourceのhashの一致）、予算の更新（見込み約23.3時間）と実作業＋5時間の追加の上限案を記載 |
| 328 | 2026-11-20 | §328に§327のCPU検査の実機結果（52件）と、VB-G2の実装（GPUの合成CLI runでmemoの新規・resume・方式違いの拒否、S4-6の復元の完全一致、次のF・G、更新前の勾配のG-P、更新後の差は参考）、集計の3種9条件、CPU合成検査70件、予算（約15.1時間）を記載 |
| 329 | 2026-11-20 | §329に§328のCPU検査の実機結果（70件）、VB-G3の読取りの範囲の照合（GTの用途がV3の承認を超えるため拡張の判断を依頼）と設計の案、VB-G1/G2の外側の手順の合成検査19件、予算（約16.1時間）を記載 |
| 329.1 | 2026-11-20 | §329.6に外側の手順の合成検査の実機結果（19件中3件fail）を追記。原因は検査のrunが同じUTCの秒に重なりlauncherが既存のdirectoryを拒否したこと（launcherは仕様どおり）。検査に実行間隔・pid fileの必須・失敗時の出力表示・同秒の拒否の1件を加え（20件）、launcherのdirectory作成を原子的にした |
| 329.2 | 2026-11-21 | §329.7に再実行の結果（20件中3件fail）と原因の訂正を追記。真の原因は検査の関数`calls`を`bash -c`の中で呼んでいたこと（launcherは期待どおり）。§329.6の「同じ秒」の説明は主因ではなかった。`export -f`で修正 |
| 251.1 | 2026-11-10 | §251.4にJ8-4の時間予算へのユーザー了承を追記し、現行の了承待ち表記を更新。実行手順の確認と管理側の実行承認は引き続き必要 |
| 227.1 | 2026-11-09 | §227.4にユーザーの時間予算・GPU実行承認を追記。了承待ち表記を更新し、文書commit・clean・gateの開始条件を維持 |

## 8. 第1回管理回答：Q1〜Q5（2026-10-20 JST）

総括管理チャットで提示した推奨案をユーザーが採用したため、§5.2への回答として記録する。§3〜5の原提案は履歴として保持し、以下を現行の管理判断として対応文書へ反映する。

| ID | 管理判断 | 主な反映事項 |
| --- | --- | --- |
| Q1 | 毎epochの点単位評価と、保持予測からの領域診断の事後計算を条件付き採用 | 保存対象・生成時来歴・sanity3の評価／保持範囲を明示。固定比較の必須診断は維持 |
| Q2 | 原提案の後回し案を修正し、判定ロジックと合成検証を正式学習前に完成させる | S19-4で実装、S19-5で静的監査、S19-6で43IDとは別の追加検証。S19-11で実結果へ適用 |
| Q3 | `stage5/s519/`と専用CLIによる構成を採用 | 旧経路のcheckpoint拒否、共有評価器の変更・回帰範囲を具体化 |
| Q4 | V-INF-3をV1・V2の両方で必須実施 | 検証仕様§4のV2一覧と報告書の件数説明を同期。ユニーク43IDは維持 |
| Q5 | 専用CPU generator＋`torch.randperm`、global RNGの初期化・保存を補足付きで採用 | 既存の派生seed式を維持し、順列生成方式の版・resume順序を明記 |

### 8.1 Q1：毎epoch評価と事後の領域診断

毎epoch、pooled・動画別AP、Recall@FPR1/5/10、hard Dice/P/R、TP0、window不一致、M=1／M≥2層別等の点単位指標を計算・保存する。全20epochのAPを、補助bestと退化判定に用いる。

frame存在・instance検出・FP空間分類・P0幾何は、固定epoch5／10／20と補助bestの保持予測から事後計算する案を採用する。評価時点・評価対象は固定し、事後計算へ移すことで必須評価を省略しない。固定epochの領域診断が揃うまで正式比較完了としない。最終bestを得るための追加再推論は前提にしない。

条件は次のとおり。

1. S19-4で、事後診断に必要な予測・point/frame対応・評価集合・生成時来歴を保存する。NPZ等の形式互換だけでなく、checkpoint／run／epoch／対象集合との対応を確認する。
2. 平均確率だけからwindow不一致は復元できないため、不一致は毎epochの集約中に算出し、対象点数・分母とともに記録する。
3. sanity3はin-sampleの別表とし、validationの採否集計に混ぜない。固定epochの別表とする案を採用する。ただし、**補助bestにsanity3予測を保持するかどうかはまだ固定していない**。既存幾何CLIにはvalidation18＋sanity3を要求する部分があるため、S19-4前に評価時点別の保存対象表とS5-19用profileの入力契約を提示する。既存profileの要求を黙って緩めない。
4. 固定5／10／20とbestが同じepochの場合の扱いを明示し、不要な再推論・重複評価を前提にしない。評価集合・定数・未定義の扱いは既存Policyを維持する。
5. 引継ぎ§8の「各epochで幾何まで評価する」と読める記述を、毎epoch評価と保持予測の事後診断に分けて修正する。Policy・資源計画の対応箇所にも実施時点を整合させる。

### 8.2 Q2：比較・採否ツールの実装時期

比較処理が学習から独立している点は妥当だが、採否ロジックを正式学習開始後へ送る案は採用しない。必要な入力の不足や判定分岐の解釈漏れを実結果取得後に発見することを避け、**実結果を見る前にロジックと合成検証を固定する**。

| ステップ | 実施内容 |
| --- | --- |
| S19-4 | 比較入力schema、判定関数、最小CLI、手計算可能な合成fixtureを実装。必要な値・集合・来歴が学習／評価出力に存在することを確認 |
| S19-5 | Policy §6.3〜6.6との対応を静的監査 |
| S19-6 | 43IDとは区別した追加検証としてCPU合成検証を実施し、正式学習前に合格を確認 |
| S19-11 | 全27runの実結果へ適用し、比較表・総括報告を作成 |

追加検証には、閾値境界（丸め前の値と比較演算）、3seed・固定3epochの集約、共通評価集合、欠測・必須未定義、退化観測／未観測による保留、Qの同程度集合、parameter数・条件番号のtie-break、C2追加効果、採用可能C1不在、保留候補を含む最終選択の禁止を含める。具体的な追加検証ID・期待結果は実装計画で定め、既存43IDやV-INF-4へ曖昧に吸収しない。

表示の整形は後回しにできるが、判定ロジック・入力契約・最小CLIと追加合成検証の完了は正式初期9epochの開始前に必要とする。V0→V1→V2→V3の順序は変更しない。

### 8.3 Q3：専用パッケージとCLI

`stage5/s519/`、`train_stage5_s5_19.py`／`.sh`、`infer_stage5_s5_19.py`の構成案を採用する。既存Dataset・frame window・指標等をimportして再利用し、動画単位の入力・backward・保存／resumeを専用経路へ分ける。

以下を変更計画へ補足する。

- 旧経路はS5-19 checkpointの誤投入を拒否する。`s519`メタ情報に加え、context keyが存在する場合も確認対象とし、メタ情報破損をlegacyとして黙って読み込まない。C0にはcontext keyがないため、S5-19形式の識別・schema検査も明示する。
- §3.4の対象一覧とQ3本文を統一する。推論・評価・学習／resume等、実際にcheckpointを受け入れる入口を調査し、どこへguardを置くかを列挙する。既存trainerを変更しない方針とguard追加の例外を曖昧にしない。
- Q1による幾何profile追加は許容する。既存S5-17／18 profileの挙動を保持し、共有部分に影響する変更は適切に回帰確認する。変更対象・責務・依存方向・既存テストへの影響を示す。

### 8.4 Q4：V-INF-3の適用段階

V-INF-3は検証仕様§3.8の表どおり、V1とV2の両方で必須実施する。§4のV2一覧の記載漏れとして修正する。

- V1：stubで保存preset・window設定の照合と不一致拒否を検証。
- V2：実PointNeXtでC1/C2の保存・読込み後の推論経路を検証。

新規IDは追加せず、ユニークID数43を維持する。報告書§4.2の段階別件数はV1 30、V2 19、V3 2、V1・V2共通7件、V1・V3共通1件へ同期する。Q2の追加検証はこの件数とは別に管理する。

### 8.5 Q5：sampler順列とglobal RNG

順列生成方式の版を`s519-sampler-v1`とし、専用CPU `torch.Generator`と`torch.randperm`で全動画indexの順列を生成する案を採用する。これは**順列生成方式の版**であり、Policy §7.2.3の派生seed式を置き換えるものではない。

- 派生seedは`["s519-init-v1", run_seed, "sampler", [epoch]]`を既定どおり空白なしJSON→UTF-8→SHA-256先頭8byte→符号なしbig-endian→mod 2^63で生成する。epochは1始まり。
- 各epochで専用CPU generatorを初期化し、`torch.randperm(len(h5_paths), generator=g)`を使用する。固定されたDatasetの全動画index順が基準であり、M=0動画も含む。presetやmodule構築順で動画順を変えない。
- 新規開始時にPython・NumPy・torch CPU/CUDAのglobal RNGをrun seedで初期化し、状態をcheckpointへ保存する。samplerと新規module初期化は専用generatorを使い、global RNGの消費に依存させない。
- resumeはPolicy §7.2.5どおり構造・学習契約・model・optimizer・counter・履歴・sampler等を復元し、最後に保存したglobal RNG状態を復元する。その後にrun seedで再初期化しない。次epochのsamplerは当該epochの派生seedから再構成し、前epochのgenerator状態を使い回さない。
- 順列生成方式の版と基準index順・契約の対応を保存記録へ含め、V-SMP-1、V-INIT-2、保存／resume検証で独立性と再現性を確認する。

global RNGの固定を、CUDA演算の全経過のbitwise一致保証とは扱わない。GPUの復元確認範囲は既定V-SR-2を維持する。

### 8.6 文書同期と次の報告

実装チャットは本回答を管理書へ同期し、報告書に対応箇所を追記する。Policy、実装引継ぎ、検証仕様、実施計画・資源計画の該当箇所を整合させ、変更した文書の版・最終更新日を更新する。提出時SHA256SUMSは原本の記録として保持し、現在版との差は受領記録とGitで追えるようにする。N-8の存在しない節番号も対応時に訂正する。

次の報告には、Q1の評価／保存対象表、Q2の比較ツールと追加検証の計画、Q3のguard・既存変更対象一覧、Q4の段階表と件数、Q5のsampler契約を示す。Q1・Q2の詳細はS19-4開始までに確定できるが、Q5とS19-1に関係する計画は着手前に同期する。

本返信はQ1〜Q5の採用内容を記録するもの。S19-0全体の受入・S19-1〜4の着手状態は、対応結果の確認と区別して管理書に明示する。CPU/GPU検証・private読取り・正式学習の実行許可を追加するものではない。

## 9. 管理回答への対応（2026-10-21 JST）

§8の回答を受けて文書を同期し、§8.6で求められた計画を以下に示す。§9.2〜9.6は**提案**であり、管理確認後に管理書へ同期する。コードの変更・実行はしていない。

### 9.1 文書の同期

| 文書 | 変更箇所 | 版・最終更新日 |
| --- | --- | --- |
| [管理書](stage5_s5_19_implementation_management.md) | §2へQ1〜Q5の採用事項、§5の状態、§6の現行計画 | 版2、2026-10-21 |
| [Policy](stage5_s5_19_policy.md) | §6.2（領域診断の事後計算、sanity3別表、「実施時点」行を追加）、§7.2.3（`s519-sampler-v1`、global RNG）、§7.3.1（V2にV-INF-3）、§7.4.3（事後診断用の保存対象）、§7.5.1（比較・採否ロジックの事前検証） | 最終更新日2026-10-21 |
| [実装引継ぎ](stage5_s5_19_implementation_handoff.md) | §6のV2行、§8の評価時点の記述（Q1条件5）、§10.1のS19-4・S19-6 | 版3 |
| [検証仕様](stage5_s5_19_0_s6_4_verification_matrix.md) | §4のV2一覧にV-INF-3、段階別件数、追加検証の位置づけ、V-PROV-1の参照節（N-8） | 版6 |
| [実施計画](stage5_s5_19_0_s6_6_execution_plan.md) | §2のD、§3のV1・V3行、§5の評価・保存 | 版5 |
| [資源計画](stage5_s5_19_0_s6_5_resource_plan.md) | §4.3に事後診断・sanity3推論の時間区分 | 版4 |
| [受領記録](stage5_s5_19_0_receipt.md) | SHA256SUMSと一致しなくなった5文書の一覧 | 2026-10-21追記 |

Policyは従来、変更理由を調査管理書へ記録する運用だったが、S5-19-0はクローズ済みのため、本番での変更経緯は本書に記録する（Policyのメタ情報に本書の節を記載）。比較条件・合否基準・27run計画は変更していない。§4.2の段階別件数はQ4に合わせて更新した。

### 9.2 Q1：評価時点別の保存対象と、幾何profileの入力契約

#### 評価時点別の計算・保存対象［提案］

| 時点 | 毎epochの点単位指標・window不一致 | validation予測（NPZ）と評価記録 | sanity3の推論・予測 | 領域診断（frame・instance・FP空間・P0幾何） |
| --- | --- | --- | --- | --- |
| 全epoch（1〜20） | 計算し`metrics`へ保存 | 一時出力のみ | 行わない | 行わない |
| 固定epoch 5／10／20 | 同上 | 評価ディレクトリとして保持 | **推論して保持**（別表用） | 事後計算（validation＋sanity3） |
| 暫定bestの更新時 | 同上 | 保持（後に固定epochでも最終bestでもなくなれば、自run生成物として整理し記録） | 行わない（Q1-a） | — |
| 最終の補助best | — | 保持済みのものを使用 | Q1-aによる | 事後計算（validation） |

- 補助bestが固定epochと同じepochなら、その固定epochの評価ディレクトリを参照し、予測・評価・診断を重複させない（S5-18の`resolve_targets`と同じ規則）。best側のラベルには参照先epochを記録する。
- 学習中のbest候補は「pooled APが過去最大を真に上回った場合」だけ更新する（同値は最早epochを保つ規則と一致）。
- window不一致（点ごとの骨確率max−min、陽性・陰性の混在割合、GT陽性/陰性別、動画別、M=1／M≥2層別、対象点数・分母）は毎epochの集約中に計算し、`metrics`へ残す。保持予測からは再計算しない。

**Q1-a（判断依頼）：補助bestでsanity3予測を保持するか。** 推奨は「保持しない」。sanity3はPolicy上in-sampleの別表で採否に使わず、固定epochで3時点分そろう。保持する場合は、暫定bestの更新ごとにsanity3の3動画を追加推論することになり、更新回数に比例して時間・容量が増える。最終bestのcheckpointは全epoch分残るため、後で必要になれば許可を得て再推論できる。

#### 評価ディレクトリの構成［提案］

trainerがvalidation（固定epochではsanity3も）の後に、S5-18の評価記録と同じファイル名・NPZ keyで書き出す。

- `summary.json`（checkpointファイル名・epoch、window設定、`selected_train_files`、`validation_files`）、`h5_metrics.csv`、`window_metrics.csv`。
- `predictions/validation/*.npz`、固定epochのみ`predictions/train_sanity/*.npz`。NPZのkeyは既存どおり`point_indices`（`arange(N)`、H5の点順）、`prob_femur`（float32）、`pred_label`（2列argmax）、`vote_count`。
- 生成時来歴`evaluation_provenance.json`（新schema `stage5_s5_19_evaluation_provenance_v1`）：論理run ID・attempt ID、preset、seed、epoch、checkpointのファイル名とSHA-256、`s519.active_sha256`、`training_contract_sha256`、manifestのSHA-256、validation・sanity3の集合fingerprint、window、git、各成果物のSHA-256、coverageのSHA-256、収録集合（`validation`または`validation+train_sanity`）。
- 生成時coverage（動画identityはprivate）。
- 書込み順：validation→checkpointの一時保存とhash→評価記録（checkpoint hashを含む）→epoch完了manifestを最後に公開。

#### 幾何CLIのS5-19用profile［提案］

- `evaluate_stage5_geometry.py`に新しいsubcommand `diagnose-s519`を追加し、既存の`register-coverage`・`audit`・`run`・`verify-constants`・`diagnose`は変更しない。
- 入力契約：`--checkpoint_label`は`^(C0|C1-[1-4]|C2-[1-4])_s(042|100|200)_e(05|10|20|[0-9]{2}_best)$`の形式、`--expected_epoch`・`--expected_checkpoint_sha256`は必須で、生成時来歴と一致しなければ停止。validation18は常に必須。sanity3は**固定epochラベルでは必須**、bestラベルでは来歴の収録集合が`validation`であることを確認してvalidationだけを解析し、sanity3表を「契約上対象外」と明示する（既存`diagnose`の要求を緩めるのではなく、別profileの契約として定める）。S5-17の定数、P0、表現(c)主・(b)(d)副、後処理、未定義の扱いは既存のまま。
- 共有部分（動画入力・予測読込み・解析・集計の関数）は呼ぶだけで変更しない。S5-19来歴の読取りは`stage5/s519/evaluation_records.py`（stdlibのみ）に置き、CLI→`stage5.s519`の一方向の依存とする。共有JSONの項目表は`shared_schema.py`へ`S5_19_GEOMETRY_SPEC`を追加する（既存表は変更しない）。
- 回帰確認：`check_dummy_geometry_core`、`check_dummy_geometry_cli_guard`、`check_dummy_geometry_supplement`、`check_dummy_s5_18_geometry_producer`、`check_dummy_s5_18_shared_schema`、`check_dummy_s5_18_compare`、`check_dummy_s5_18_val_agreement`を変更後に実機で再実行する。

### 9.3 Q2：比較・採否ツールと追加検証の計画

| 部品 | 内容 |
| --- | --- |
| `stage5/s519/comparison.py` | numpy/stdlibのみの判定関数。入力は丸め前の値。Policy §6.3〜6.6の評価成立→非悪化→改善→退化→構成選択を順に適用 |
| `compare_stage5_s5_19_runs.py` | 最小CLI。全27runの台帳・各epochの`metrics`・固定epochの幾何診断private記録を来歴付きで読み、判定とprivate/共有JSONを出力。表示の整形は後回し可 |
| 入力schema | run台帳（preset、seed、run ID、attempt、完了epoch、checkpoint hash）、各epochのpooled・動画別AP、Recall@FPR、Dice/P/R、TP0、window不一致、固定epochの領域診断、追加parameter数、条件番号 |
| 合成fixture | 手計算可能な9条件×3seed×20epochの指標表と幾何表 |

追加検証のIDは`A-CMP-*`とし、43IDとは別のsummaryで管理する。

| ID | 検証内容 |
| --- | --- |
| A-CMP-1 | 閾値境界：丸め前の値に対し、≥・>・≤の区別（AP+0.005、Recall+0.01、−0.005、−0.01、−0.02、1.05倍、幾何+0.05、Q差0.0025） |
| A-CMP-2 | 集約：同seed差→3seed平均、改善は固定3epoch中2以上、残りepochの平均−0.005、各seedの3固定epoch平均−0.005 |
| A-CMP-3 | 動画別AP：GT陽性ありの共通集合、paired差の中央値>0、過半数で>0（同値は勝ちにしない、18動画なら10以上） |
| A-CMP-4 | Recall@FPR1/5/10の「2水準以上」 |
| A-CMP-5 | 非悪化：Dice（pooled・macroの共通集合）、Recall、TP0（3seed平均と各seed+1以内）、frame P/R、遠隔FP（C0=0なら候補も0）、幾何の片側・両側未定義 |
| A-CMP-6 | 欠測・必須未定義→判定不能（0埋め・seed置換なし）、27run未完了で最終選択しない |
| A-CMP-7 | 退化：3epoch連続、開始epoch、4分岐（両方観測で3epoch以上早ければ保留、候補のみ観測で保留等） |
| A-CMP-8 | Q：9点平均、方式ごとの同程度集合（Q_max−Q<0.0025、連鎖させない）、parameter数→条件番号のtie-break |
| A-CMP-9 | C2追加効果（ΔQ≥0.0025、2固定epoch、2seed、C1に対する非悪化）、採用可能C1がない場合のC2選択 |
| A-CMP-10 | 保留候補を含む最終選択の禁止、採用候補なし→C0保持 |
| A-CMP-11 | 補助best：全20epochの有限AP、最大・同値は最早、欠測・非有限でfallbackしない |
| A-CMP-12 | 入力来歴：run・epoch・checkpoint hashの一致、欠損・重複・未知run、学習・評価出力に必要な値と集合がそろうこと |

実施：S19-4で実装、S19-5で静的監査、S19-6でCPU合成検証。合格は正式初期9epochの開始条件（Policy §7.5.1）。

### 9.4 Q3：guardの位置と既存ファイルの変更対象

旧経路でモデルの重みを読む入口を調べた結果、すべて`stage5/models/model_factory.py`の`_extract_state_dict`を通る［コード］。

| 入口 | 経路 |
| --- | --- |
| `evaluate_stage5.py`（`model_from_checkpoint`） | `_extract_state_dict` |
| `model_from_checkpoint`を使う実データcheck 6件（`check_stage5_batchnorm_mode_parity`、`_batchnorm_recalibration`、`_coordinate_transform_diagnostics`、`_label_policy_ablation_eval`、`_overlap_aggregation`、`_per_window_context_diagnostics`） | 同上 |
| `infer_stage5.py` | `_extract_state_dict` |
| `train_stage5.py --checkpoint`、`build_stage5_model(checkpoint=…)`を使うcheck（transfer、padding parity、S5-15 preflight等） | `load_stage5_checkpoint`→`_extract_state_dict` |
| 重みを読まない入口（`check_stage5_checkpoint_identity`、`inspect_pointnext_checkpoint`、`check_stage5_s5_18_parity`のepoch読取り、S5-18の幾何・比較のhash照合） | guard対象外。S5-18用の比較・幾何は既存のラベル規則でS5-19ラベルを受け付けない |

guardは`_extract_state_dict`に1か所だけ追加する［提案］。次のいずれか1つでもあればS5-19形式として停止し、S5-19専用経路を案内する：(1) top-levelの`schema`が`s519-state-`で始まる、(2) top-levelに`s519`記録がある、(3) `config`に`s519`記録がある、(4) state dictに`s519_context.`で始まるkeyがある。C0はcontext keyを持たないため(1)〜(3)で識別する。逆にS5-19専用の読込みは(1)〜(3)すべてがそろい、schemaと構造hashが一致することを要求し、どれかが欠けたcheckpointをlegacy扱いで読まない。(1)〜(4)がすべて除去されたC0 checkpointは旧経路で読めてしまうが、その重みは同じPointNeXt-S構造であり、失われるのは来歴である。この残余は記録しておく。

`train_stage5.py`のファイル自体は変更しない。共有loaderのguardにより、`--checkpoint`にS5-19のcheckpointを渡した場合だけ停止するようになる（S5-19以外の入力の挙動は変わらない）。これが「既存trainerを変更しない」方針の唯一の例外である。

既存ファイルの変更対象（確定案）：

| ファイル | 変更 | 回帰確認（実機） |
| --- | --- | --- |
| `stage5/models/model_factory.py` | `_extract_state_dict`にS5-19形式の拒否を追加 | `check_dummy_training`、`check_dummy_inference`、`check_dummy_pointnext_s_training`、`check_dummy_pointnext_s_groupnorm`、`check_dummy_s5_18_evaluator_provenance`、`check_dummy_s5_18_trainer`、新規guardテスト |
| `evaluate_stage5_geometry.py` | `diagnose-s519`の追加（§9.2） | §9.2の7件 |
| `stage5/evaluation/shared_schema.py` | `S5_19_GEOMETRY_SPEC`の追加 | `check_dummy_s5_18_shared_schema` |
| `docs/stage5/FILES.md` | 新規・変更ファイルの記載 | — |

`infer_stage5.py`・`evaluate_stage5.py`の本体は、共通loaderのguardで足りるため変更しない（§3.4の案から縮小）。

### 9.5 Q4：段階表

| 段階 | ID数 | 内訳 |
| --- | ---: | --- |
| V1 | 30 | §4.2の#1〜9、12、14、20〜32、34、37〜39、42、43 |
| V2 | 19 | #10〜21、23、24、33、35、37、40、41 |
| V3 | 2 | #4、36 |
| V1・V2共通 | 7 | V-ADP-2、V-ADP-4、V-GRAD-5、V-VID-1、V-VID-3、V-VID-4、V-INF-3 |
| V1・V3共通 | 1 | V-KEY-2 |
| ユニーク | 43 | A-CMP-1〜12は別管理 |

### 9.6 Q5：sampler契約

- 方式の版：`s519-sampler-v1`。派生seedは`["s519-init-v1", run_seed, "sampler", [epoch]]`（epochは1始まり）をPolicy §7.2.3の式でseed化し、各epochで新しいCPU `torch.Generator`を作って`torch.randperm(len(h5_paths), generator=g)`を得る。基準はDatasetの全動画index順（M=0を含む）。
- 訪問Batchは順列の順に1動画ずつ、K=2で更新groupに区切る。端数はPolicy §3.4。
- 保存：方式の版、基準index順のhash（h5_pathsのidentity列）、完了epoch・次epoch、そのepochの順列のhash。resume時は次epochの派生seedから順列を作り直し、保存された前epochのgenerator状態は使わない。
- global RNG：新規開始時にPython・NumPy・torch CPU/CUDAをrun seedで初期化し、epoch完了時の状態を保存する。resumeでは最後に復元し、run seedで再初期化しない。
- 確認：V-SMP-1（同seed・9 presetで同一、seed間で異なる、構築乱数と独立）、V-INIT-2、V-SR-1（CPUでの継続一致）、V-SR-2(a)。

### 9.7 確認していただきたい事項

1. S19-0全体の受入と、S19-1（動画入力・adapter・C0）への着手可否。Q5はPolicyと§9.6に同期済みで、S19-1はこの契約で進める。
2. Q1-a（補助bestでsanity3予測を保持しない案）。S19-4の開始までに回答があれば足りる。
3. §9.2の評価ディレクトリ・`diagnose-s519`の入力契約、§9.3のA-CMP-1〜12、§9.4のguard位置。いずれもS19-4までに確定すればよい。

## 10. 第2回管理回答：§9の対応確認（2026-10-21 JST）

更新された管理書・報告書・Policy・詳細仕様を確認した。Q1〜Q5の主要な回答は反映されている。S19-0の最終受入前に、以下の4件を修正・明確化する。§9は提出時点の計画として保持し、対応結果を本報告書へ追記して現行文書へ同期する。

### 10.1 修正・明確化事項

| ID | 対象 | 確認結果と必要な対応 |
| --- | --- | --- |
| R2-1 | §9.2：bestと固定epochの入力契約 | 固定epochの成果物をbestでも再利用する規則と、bestラベルでは収録集合を`validation`に限定する規則が矛盾する。固定epochの成果物は`validation+train_sanity`なので、現案のままでは拒否される。**固定epochと一致するbestは、固定epochの成果物・診断を参照する別名として扱い、再計算しない。固定epoch以外のbestだけをvalidation専用とする。** ラベル解決・収録集合の検査・診断出力の参照を一貫させる |
| R2-2 | §9.2：評価来歴のmanifest hashと保存順序 | `evaluation_provenance.json`に含める「manifestのSHA-256」の対象が不明確。最後に公開するepoch完了manifestを指し、そのmanifestも評価来歴のhashを持つなら循環参照になる。**split manifestとepoch完了manifestを名称・フィールドで区別する。epoch完了manifestがcheckpoint・評価来歴・成果物のhashを保持し、評価来歴からそのepoch完了manifestのhashを逆参照しない構成を推奨する。** 各ファイルのhash対象と生成・確定順序を明記する |
| R2-3 | §9.3：A-CMPのseed方向検証 | Policy §6.4の改善条件「同epochのAP差が3seed中2seed以上で正」の確認が明示されていない。A-CMP-2等へ、**平均改善は満たすが正方向が1seedしかない場合は改善epochと判定しない**ケースを追加する。差が0のseedを正方向に数えない境界も含める。追加検証IDを増やすこと自体は必須ではなく、期待caseを明示すればよい |
| R2-4 | 現行文書の参照版 | 本体は更新されているが、管理書の文書一覧、引継ぎの参照欄、Policyの詳細仕様参照、実施計画の確定仕様欄等に旧版表記が残る。**現行参照を引継ぎv3・検証仕様v6・資源計画v4・実施計画v5へ同期する。** 今回の修正で版を上げる場合は、その修正後の対応版へ揃える。提出時点の履歴表記は保持する |

### 10.2 Q1-aおよび妥当と確認した対応

Q1-aの「補助bestのためにsanity3を追加推論しない」案は、R2-1の補足付きで妥当と判断する。固定epochと一致したbestに既存のsanity3予測が付随することまで禁止する意味ではない。固定epochの別表とvalidationの採否集計を分離し、重複推論・重複診断を行わない契約へ整理する。

以下の対応は妥当である。

- **Q2：** 比較・採否ロジックをS19-4で実装、S19-5で静的監査、S19-6で43IDとは別に合成検証する計画。A-CMP-1〜12は概ね必要な分岐をカバーしており、R2-3を補足する。
- **Q3：** `_extract_state_dict`へ旧経路の拒否guardを集約する方針。確認した`infer_stage5.py`・`evaluate_stage5.py`・共通loaderはこの関数を通る。guardの実装成立と既存経路への影響は後続の静的監査・回帰検証で確認する。
- **Q4：** V2を19ID、V1・V2共通を7IDとし、ユニーク43IDを維持した件数整理。
- **Q5：** 既存の派生seed式を維持する専用sampler方式と、resume時に最後にglobal RNGを復元する契約。

### 10.3 S19-0受入・S19-1着手の扱い

S19-1の動画入力・adapter・C0の方針に、新たな阻害要因は見つかっていない。R2-1〜3は主としてS19-4の評価・保存・比較に関する詳細事項であり、S19-1開始前にそのコードを完成させる要求ではない。

ただし、対応計画にR2-1〜3の修正を明示し、R2-4の現行参照を揃えた上でS19-0を最終受入する。**本返信時点では対応結果の確認待ちであり、S19-0全体の最終受入とS19-1着手承認はまだ記録しない。** 実装チャットは各IDの対応先を報告すること。今回の確認は文書・既存コードの静的確認で、CPU/GPU検証、private読取り、正式学習の実行は行っていない。

## 11. 第2回管理回答への対応（2026-10-21 JST）

§10のR2-1〜R2-4に対応した。§9は提出時点の計画として保持し、以下で修正した部分が現行の計画である。比較条件・合否基準・27run計画は変更していない。コード変更・実行はしていない。

| ID | 対応 | 反映先 |
| --- | --- | --- |
| R2-1 | 固定epochと一致する補助bestは、固定epochの成果物・診断を参照する別名とし、再推論・再診断しない。固定epoch以外の補助bestだけをvalidation専用とする。ラベル解決・収録集合の検査・診断出力の参照を§11.1で統一 | 本書§11.1、Policy §7.4.3、実施計画版6 §5、資源計画版5 §4.3、管理書§2 |
| R2-2 | split manifestとepoch完了manifestを名称・フィールドで区別し、hash参照を一方向にした。生成順と各ファイルのhash対象を§11.2に明記 | 本書§11.2、実施計画版6 §5、管理書§2 |
| R2-3 | A-CMP-2にseed方向の期待caseを追加（IDは増やさない） | 本書§11.3、管理書§2 |
| R2-4 | 現行参照を引継ぎv4・検証仕様版7・資源計画版5・実施計画版6へ同期（今回の修正で版を上げたため、修正後の版へ揃えた）。提出時点の履歴表記は保持 | §11.4の一覧 |

### 11.1 R2-1：補助bestのラベル解決と収録集合

| ラベル | 解決 | 要求する収録集合 | 領域診断 |
| --- | --- | --- | --- |
| `<preset>_s<seed>_e05`／`e10`／`e20`（固定epoch） | そのepochの評価ディレクトリ | `validation+train_sanity` | `diagnose-s519`で1回だけ実行（validation＋sanity3別表） |
| `<preset>_s<seed>_e<NN>_best`、NNが05・10・20のいずれか | 固定epochラベルへの**別名**。補助best記録に参照先の固定ラベルと、そのepoch完了manifestのSHA-256を記録 | 参照先の固定epochと同じ（`validation+train_sanity`） | 実行しない。`diagnose-s519`はこのラベルを受け付けず、固定ラベルを使うよう案内して停止する。比較CLIは固定ラベルの診断記録を参照する |
| `<preset>_s<seed>_e<NN>_best`、NNが固定epoch以外 | そのepochの評価ディレクトリ（暫定best時に保持したもの） | `validation`だけ。`train_sanity`が含まれていれば不一致として停止 | `diagnose-s519`で1回だけ実行（validationのみ。sanity3表は契約上対象外と記録） |

- 収録集合は評価来歴の`collection`フィールド（`validation`／`validation+train_sanity`）で宣言し、`summary.json`の`selected_train_files`の有無とNPZのディレクトリ構成がこれと一致することを確認する。
- 固定epochでbestと一致したepochには、sanity3予測が固定epochの成果物として付随する。これは別表用であり、validationの採否集計には含めない。bestのために追加推論・追加診断はしない。
- §9.2の「bestラベルでは収録集合が`validation`であることを確認」は、上表の3行目（固定epoch以外のbest）だけに適用するよう修正する。

### 11.2 R2-2：manifestの区別とhashの生成順

| 名称 | 内容 | 持つhash | 持たないhash |
| --- | --- | --- | --- |
| `split_manifest_sha256` | Step 0で確定したsplit manifest（pin済み）のSHA-256。学習契約・評価来歴・epoch完了manifestがフィールドとして持つ | — | — |
| 評価成果物 | `summary.json`、`h5_metrics.csv`、`window_metrics.csv`、`predictions/**/*.npz`、そのepochの指標記録 | なし | — |
| checkpoint `epoch_XXXX.pt` | model、optimizer、そのepochの`val_metrics`、counter、RNG、履歴、構造・学習契約hash等（Policy §7.2.5） | `split_manifest_sha256`（学習契約経由） | 評価来歴、epoch完了manifest |
| coverage | 評価成果物と動画identityの対応（private） | 各成果物のSHA-256 | 評価来歴、epoch完了manifest |
| 評価来歴`evaluation_provenance.json` | run・attempt・preset・seed・epoch・収録集合 | `split_manifest_sha256`、checkpointのSHA-256、各評価成果物のSHA-256、coverageのSHA-256、構造・学習契約hash | epoch完了manifest |
| epoch完了manifest `epoch_XXXX_complete.json` | そのepochの論理的な完了標識 | checkpoint、評価来歴、coverage、各評価成果物・指標のSHA-256、`split_manifest_sha256`、構造・学習契約hash、前epochの完了manifestのSHA-256 | — |
| best・latestの参照 | epoch完了manifestを指す参照ファイル | 参照先のepoch完了manifestのSHA-256 | — |

生成・確定の順序：(1) validation（固定epochではsanity3の推論も）と評価成果物の一時書込み→(2) checkpointの一時書込みとSHA-256→(3) coverage→(4) 評価来歴→(5) 全ファイルのhashを再計算して照合→(6) epoch完了manifestを最後に公開→(7) best・latestの参照を更新。各ファイルは自分より前に確定したファイルのhashだけを持つため、循環参照は生じない。hashはファイルのbyte列のSHA-256とする。JSONの内容hash（構造・学習契約）はPolicy §7.2.1の正規化を使う。§9.2で「manifestのSHA-256」と書いた評価来歴の項目は`split_manifest_sha256`を指す。

### 11.3 R2-3：A-CMP-2の期待case

A-CMP-2を「集約とseed方向」とし、次の期待caseを固定する。

| case | 入力（同epochのseed別AP差、他の改善条件は満たす） | 期待結果 |
| --- | --- | --- |
| 2a | 3seed平均差≥+0.005だが、正のseedが1つだけ（例：+0.020、−0.001、−0.002） | その固定epochは改善epochと判定しない |
| 2b | 正のseedが2つ（例：+0.010、+0.006、−0.001） | seed方向の条件を満たす |
| 2c | 差がちょうど0のseedを含む（例：+0.015、0.0、−0.0001） | 0は正方向に数えず、正は1seed→改善epochと判定しない |
| 2d | 表示上は丸めると0になるが、丸め前は正の差（例：+1e-9） | 丸め前の値で比較し、正方向に数える |
| 2e | 3seedすべて正だが平均差<+0.005 | 平均の条件で不成立（seed方向だけでは改善としない） |

既存のA-CMP-2の内容（同seed差→3seed平均、固定3epoch中2以上、残りepochの平均−0.005、各seedの3固定epoch平均−0.005）は維持する。

### 11.4 R2-4：参照版の同期

| 文書 | 修正した参照 | 文書自身の版 |
| --- | --- | --- |
| 管理書 | 文書一覧（引継ぎv4・検証仕様版7・資源計画版5・実施計画版6）、§5の「実装引継ぎv4 §10.1」 | 版3 |
| 実装引継ぎ | 詳細欄、§6、§10、§11の参照。詳細欄に管理書を追加。末尾のSHA256SUMS注記を現行版v4へ | 版4 |
| Policy | §7.3（検証仕様版7）、§7.4（資源計画版5）、§7.5（実施計画版6）、メタ情報 | 最終更新日2026-10-21 |
| 検証仕様 | 参照の定義（資源計画版5、実施計画版6） | 版7 |
| 資源計画 | §6のS6-4参照（版7） | 版5 |
| 実施計画 | 確定仕様欄（検証仕様版7、資源計画版5） | 版6 |
| 受領記録 | 「現在の文書と優先関係」に提出時版と現行版を併記、2026-10-21追記の版一覧 | 2026-10-21 |

保持したもの：提出時点の`README.md`（S5-19-0提出パッケージ案内）、各文書の更新履歴の行、本書§1〜10の当時の記載（例：対象依頼の「実装引継ぎv2」）。本チャットの担当範囲外のため、`docs/stage5/README.md`（S5-19節）と全体管理記録のS5-19-0節に残る「検証仕様版5・資源計画版3・実施計画版4」は変更していない。現行版へ更新する場合は管理側での対応をお願いしたい。

### 11.5 確認していただきたい事項

1. §11.1〜11.3の対応内容。
2. S19-0の最終受入と、S19-1（動画入力・adapter・C0）の着手承認。承認後は、S19-1の差分を`py_compile`で確認し、変更ファイルと静的確認の結果を本書へ追記して報告する。


## 12. 第3回管理回答：S19-0受入・S19-1着手承認（2026-10-21 JST）

§11と管理書・Policy・詳細仕様への反映を確認した。**S19-0（開始前確認・実装計画）を受け入れ、S19-1（動画入力・adapter・C0）のコード実装への着手を承認する。** これは計画・仕様対応の受入であり、本番コードや検証結果を受け入れた意味ではない。

### 12.1 R2-1〜R2-4の確認結果

| ID | 判断 |
| --- | --- |
| R2-1 | 対応を受入。固定epochと一致するbestを別名として固定成果物・診断へ解決し、固定epoch以外のbestのみvalidation専用とする契約は整合している。`diagnose-s519`で固定epochのbestラベルを拒否して固定ラベルへ案内し、比較CLIが参照を解決する案を採用する。Q1-aはこの条件で確定し、bestのためのsanity3追加推論は不要 |
| R2-2 | hash参照の一方向化と生成順を受入。評価来歴のmanifest hashをsplit manifestに限定し、epoch完了manifestを逆参照しないことで循環は解消。具体的な保存・復旧コードはS19-4以降で検証する |
| R2-3 | seed方向を独立して確認するcase追加を受入。ただしcase 2cの数値は§12.2のとおり補正する。これはS19-1の阻害事項ではない |
| R2-4 | 本番管理書・Policy・詳細仕様の現行参照が引継ぎv4・検証仕様版7・資源計画版5・実施計画版6へ同期されたことを確認。提出時の履歴表記を保持する扱いは妥当。総括側の索引には現行文書を案内する |

### 12.2 S19-4までに反映する補足

1. **A-CMP-2cの例を補正する。** 現在の`(+0.015, 0.0, −0.0001)`は3seed平均が約0.0049667であり、「他の改善条件は満たす」という前提に反する。例えば`(+0.016, 0.0, −0.0001)`なら平均0.0053でAP平均条件を満たし、正方向が1seedしかないことだけで当該条件を不成立にできる。他の改善条件もfixtureで成立させ、失敗理由がseed方向であることを確認する。2dも実際の3seed値と他条件を具体化して検証する。
2. **予測整理とmanifest照合の両立を明記する。** 全epochの完了manifestが一時予測や旧暫定bestのhashを持つ一方、それらはPolicyに従い後で整理できる。正式に整理された予測を破損と誤認せず、不正な欠損を見逃さないよう、永続保持物と整理可能な予測、整理記録、resume／監査時の照合対象を区別する。過去manifestを書き換えてhash連鎖を壊す方式は避ける。固定epoch・現best予測、全epoch checkpoint・指標・来歴の保持条件は維持する。具体案と合成検証をS19-4で提示する。

この2点は評価・保存・追加検証の具体化であり、S19-0の受入やS19-1の着手を止める条件とはしない。追加検証A-CMP-1〜12は既存43IDと分離し、正式初期9epoch前に合格させる既定方針を維持する。

### 12.3 承認範囲と次の報告

今回承認するのはS19-1の実装とworkspaceでの構文確認・静的確認である。採用済みsampler契約に従い、全動画index、M=0の訪問、window metadata、paddingなしcollate、共有backbone・C0、adapterと小window事前停止を実装する。変更ファイル・責務・Policyとの対応・構文確認結果・残課題を本報告書へ追記し、S19-1完了時に静的監査を依頼する。

S19-2〜4への一括着手承認や、CPU/GPU検証・private/checkpoint読取り・正式学習の実行許可を追加するものではない。internal_testの封印を継続する。管理書のS19-0を受入済み、S19-1を着手承認済みへ同期し、実作業開始・完了は実績に応じて更新する。

## 13. S19-1の実装方針・境界・静的確認項目（2026-10-21 JST）

§12の受入・承認を確認した。§12.2の補足2件（A-CMP-2c・2dの数値の具体化、予測整理とepoch完了manifest照合の両立）はS19-4までの対応事項として管理書§6へ記録した。S19-1の着手前に、§3.3の計画をS19-1の範囲へ絞り、方針を以下に固定する。

### 13.1 範囲と境界

| 区分 | 内容 |
| --- | --- |
| 実施する | 動画単位入力（全動画index、M=0の訪問、window metadata、paddingなしのwindow list）、`s519-sampler-v1`、共有backboneの親module、C0の動画forward（M-1の全経路checkpoint）、adapterの段階呼出しと小window事前停止、構成時検査（I-9）、`docs/stage5/FILES.md`への記載、`py_compile` |
| 実施しない | C1/C2のmodule・区間A・fusion（S19-2〜3）、preset・Config・hash・初期化・保存/resume（S19-3）、loss・trainer・評価・CLI・旧経路guard（S19-4）、検証harnessの作成と実行（S19-4〜6）、CPU/GPU実行、private・checkpointの読取り |
| 変更しない既存ファイル | OpenPoints、`stage5/models/*`、`stage5/datasets/*`、`stage5/utils/*`、`stage5/training/*`、`stage5/evaluation/*`、`train_stage5.py`／`infer_stage5.py`／`evaluate_stage5.py`とlauncher |

### 13.2 新規ファイルと責務

| ファイル | 責務 | 対応する仕様 |
| --- | --- | --- |
| `stage5/s519/__init__.py` | パッケージ宣言のみ（重いimportをしない） | — |
| `stage5/s519/rng.py` | `INIT_SPEC_VERSION="s519-init-v1"`。`derive_seed(run_seed, role, dimensions)`：`[版, run_seed, role, dimensions]`を空白なしJSON→UTF-8→SHA-256先頭8byte→big-endian→mod 2^63。roleは`tokenizer`・`fusion`・`c2_block`・`sampler`のASCIIに限定し、run_seed・dimensionsは整数（boolは拒否）。専用CPU `torch.Generator`の生成 | Policy §7.2.3 |
| `stage5/s519/video_data.py` | (1) 動画index：overlapモード・16/8/tailのDatasetを受け、`h5_paths`の全動画を母集合として`samples`をh5_indexごとに束ねる。各動画のsample indexをwindow_id昇順に並べ、非空ordinalを付ける。M=0の動画も空listで残す。(2) sampler `s519-sampler-v1`：各epochで`derive_seed(seed,"sampler",[epoch])`の新しいgeneratorから`torch.randperm(動画数)`。状態は方式版・run seed・動画数・基準index順のfingerprint・次epochで、前epochのgenerator状態を持ち越さない。(3) K=2の訪問group分割（端数は実動画数のまま）。(4) 動画の取得：各windowを`dataset[i]`→既存`pad_point_window_collate([sample])`で単独collateし、padding 0（`num_points`＝点数）を確認。window_id、非空ordinal、実N、`point_indices`、`frame_order`、window範囲、h5_indexを保持し、h5_indexの不一致は停止 | Policy §3.5、I-5、§6.1、§7.2.3 |
| `stage5/s519/adapter.py` | `nn.Module`にしないPointNeXt-S adapter。`check_window_points(N_w)`：custom opより前に、`N_w<256`を`window_internal_stage_empty`、`256≤N_w<768`を`window_too_few_fp_neighbors`として区別して停止。段階呼出し：`encode`（`forward_seg_feat`の結果をlistコピー）、FP段の個別呼出し、コピーしたlistでの`decode_from`、head。SA3（`f[4]`）はFP1の実行前に参照を取る。shape由来の実在mask `[1,N_s]`。`check_construction`（I-9：dropoutのmodule不在、全normが`Stage5GroupNorm`・group 8でBatchNormなし、decoder各段が単一FP、parameterがfloat32） | I-1、I-3、I-4、I-9 |
| `stage5/s519/model.py` | `PointNeXtSSegmentor`を継承した親module。backboneは§2.1の値（width32、expansion4、dropout0、radius0.1、nsample32、sa_layers2、residualあり、GN8、2特徴・2クラス）を明示して構築し、`pointnext.*`のkeyを変えない。S19-1で受け付けるpresetはC0だけ（C1/C2は未実装として停止）。`forward_video(windows)`：M=0なら空を返す。各windowで小window検査→学習時は既存`forward`の全経路を`checkpoint(..., use_reentrant=False)`で1区間、推論時はcheckpointなし。入力の非有限値は停止。既存`forward(batch)`はそのまま | §3、I-1、I-2、I-7（C0） |

stage点数はI-4どおり`N//4`の繰返しで求める（FPSの`N//stride`と一致）。エラーはコード付きの例外クラスにまとめ、S19-3のV-STOP-1で列挙できる形にする。動画identityやパスは共有出力へ出さない（metadataとして保持するだけ）。

### 13.3 S19-1完了時の静的確認項目

| 完了条件（管理書§5） | 確認方法（静的） |
| --- | --- |
| point paddingなし | 単独collateであること、`num_points`と点数の一致を検査するコード |
| 全非空windowの保持 | 動画indexが`samples`全件を過不足なく1回ずつ含むことを構築時に検査するコード |
| 空動画の訪問 | M=0動画が順列・訪問groupに含まれ、forwardが空を返す分岐 |
| 小windowの事前停止 | `check_window_points`がencoder呼出しより前にあること、境界値255・256・767・768の分岐 |
| 既存state key | 親moduleが`pointnext`以外のparameter・bufferを持たない（C0） |
| SA3取得とdecoder listの所有 | adapterがlistをコピーして処理し、SA3の参照をFP1より前に取る箇所 |
| sampler | 派生seed・新しいgenerator・`randperm`・状態の内容が§9.6と一致 |
| 構文 | 新規ファイルすべての`python3 -m py_compile` |

実行による確認（V-VID-2・V-VID-5・V-SMP-1・V-SMP-2・V-ADP-2のshape・V-ADP-4の停止はV1、V-ADP-1・V-ADP-4の768はV2）は、S19-4でharnessを作り、全体V0の後に実行範囲を確認してから行う。S19-1の時点ではpassを記録しない。

### 13.4 報告の予定

S19-1の完了時に、変更ファイル、責務、Policyとの対応、`py_compile`の結果、残課題を本書§14として追記し、静的監査を依頼する。S19-2へはその監査と着手確認の後に進む。

## 14. S19-1の実装結果と静的監査の依頼（2026-10-21 JST）

対象HEAD：`a9abb87`（S19-0受入のコミット）。§13の範囲どおり実装した。既存のコードファイルは変更していない。

### 14.1 変更ファイル

| ファイル | 区分 | 内容 |
| --- | --- | --- |
| `Stage5/stage5/s519/__init__.py` | 新規 | パッケージ宣言のみ（importなし） |
| `Stage5/stage5/s519/errors.py` | 新規 | `S519Error(code, message)`と固定のエラーコード一覧。未登録コードでの送出自体を拒否する（V-STOP-1で列挙するため） |
| `Stage5/stage5/s519/rng.py` | 新規 | `derive_seed`、`make_generator`（Policy §7.2.3） |
| `Stage5/stage5/s519/video_data.py` | 新規 | `VideoIndex`、`ordered_index_fingerprint`、`order_sha256`、`VideoEpochSampler`（`s519-sampler-v1`）、`visit_groups`、`load_video`（Policy §3.5、§6.1、I-5） |
| `Stage5/stage5/s519/adapter.py` | 新規 | `check_window_points`、`check_window_input`、`exists_mask`、`PointNeXtSAdapter`、`check_construction`（I-1、I-3、I-4、I-9） |
| `Stage5/stage5/s519/model.py` | 新規 | `S519Segmentor`（C0のみ）、`forward_video`（I-1、I-2、I-7のC0） |
| `docs/stage5/FILES.md` | 追記 | `stage5/s519/`の記載 |

### 14.2 完了条件との対応（静的確認）

| 完了条件 | 実装箇所 | 確認結果 |
| --- | --- | --- |
| point paddingなし | `video_data.load_video` | 各windowを既存`pad_point_window_collate([sample])`で単独collateし、`points`が`[1,N,3]`、`num_points`がN、`point_indices`が`[1,N]`であることを検査。違反は`video_window_padded` |
| 全非空windowの保持 | `VideoIndex.__init__` | `samples`をh5_indexで束ね、window_id昇順に並べる。window_idの重複と、件数が`samples`全件と一致しない場合は`video_index_inconsistent` |
| 空動画の訪問 | `VideoIndex`、`VideoEpochSampler.order`、`visit_groups`、`forward_video` | 母集合は`h5_paths`の全動画で、M=0の動画も空listで順列・訪問groupに残る。`forward_video`は空listなら何も計算せず空を返す |
| 小windowの事前停止 | `adapter.check_window_points`／`check_window_input` | `forward_video`と`prepare`の冒頭（encoderやcustom opより前）で実行。N≤0は`window_empty`、N<256は`window_internal_stage_empty`、256≤N<768は`window_too_few_fp_neighbors`、768以上は通過。shape・float32・非有限値も同じ位置で検査 |
| 既存state key | `S519Segmentor.__init__` | `PointNeXtSSegmentor`を継承し、§2.1の値（dropout0、nsample32等）を明示して構築。state dictが`pointnext.*`以外を含めば停止。adapterは`nn.Module`ではない通常属性で、backboneを二重登録しない |
| SA3取得とdecoder listの所有 | `PointNeXtSAdapter` | `encode`はencoderの結果を新しいlistにして返す。`fp_stage`はlistへ書き込まない。`decode_from`はlistをコピーして処理する。`run_staged`はSA3（slot 4）をFP1の実行前に読み、FP1の出力を別tensorとして持つ |
| sampler | `VideoEpochSampler` | 各epochで`derive_seed(seed,"sampler",[epoch])`から新しいCPU generatorを作り`torch.randperm(動画数)`。global RNGは消費しない。状態は方式版・run seed・動画数・基準index順fingerprint・次epochだけで、resume時は全項目の一致を要求し（不一致は`sampler_state_mismatch`）、generator状態は復元しない |
| C0の経路 | `S519Segmentor.forward_video` | 各windowで既存wrapperの`forward`を呼ぶ。`use_checkpoint=True`なら入力→logitsの全経路を`checkpoint(..., use_reentrant=False)`の1区間とする。`use_checkpoint`は呼出し側が明示する必須の引数 |
| 構成時検査（I-9） | `adapter.check_construction` | dropout moduleの存在、BatchNorm、`Stage5GroupNorm`以外・group 8以外・affineなしのGroupNorm、単一FPでないdecoder段、5段でないencoder、float32でないparameterを列挙して`construction_invalid`で停止 |

### 14.3 構文確認

`python3 -m py_compile`を新規6ファイルに実行し、すべて成功した（生成した`__pycache__`は削除）。workspaceにはtorchがないため、torchを使う部分は実行していない。あわせて`derive_seed`（stdlibのみ）の値を参考として算出した（例：seed42・sampler・[1]→`5624893416583265160`）。これは検証の合格ではなく、V-INIT-3の独立した規範生成器との照合はV1で行う。

### 14.4 残課題とS19-2以降への引継ぎ

| 項目 | 扱い |
| --- | --- |
| run seedの値域（42/100/200）、Datasetの`cache_data=False`・augmentationなし・label policy等の検査 | 学習契約の一部として、S19-3（Config）とS19-4（CLI）で入口検査する。S19-1の部品は値の妥当性を前提にしない |
| 基準index順のfingerprintに使う動画identity | S19-4のCLIで既存`roles.list_identities`から作り、hashだけを記録する |
| windowごとのH5読直し（§5.1 N-4） | Datasetを変えず、そのまま使う。時間は実測値として扱う |
| `PointNeXtSAdapter.prepare`／`run_staged` | C0の学習・推論経路では使わない。V-ADP-2（位置の取得・再開）と、S19-2の位置別区間Aで使う |
| 実行による確認 | V-VID-2・V-VID-5・V-SMP-1・V-SMP-2・V-ADP-2（shape）・V-ADP-4（停止）はV1、V-ADP-1・V-ADP-4（768）はV2で、S19-4でharnessを作り全体V0の後に行う。S19-1ではpassを記録しない |

### 14.5 依頼

S19-1の差分の静的監査をお願いしたい。指摘があれば修正して本書へ追記する。S19-2（共通tokenizer・fusion・C1）には、監査と着手の確認を受けてから進む。


## 15. 第4回管理回答：S19-1の第1回静的監査（2026-10-21 JST）

報告書§14、新規`Stage5/stage5/s519/`の6ファイル、接続先の既存Dataset・collate・PointNeXt wrapper／encoder／decoderを確認した。**通常のC0経路に明確な不整合は見つからなかったが、入力・復元契約について次の3件を補正・明記する。** 数値一致・勾配・容量の実行による合格判定は行っていない。

### 15.1 補足事項

| ID | 対象 | 確認結果・対応依頼 |
| --- | --- | --- |
| S19-1-R1 | `video_data.py`：`VideoEpochSampler.__init__`／`from_state_dict` | `index_fingerprint`は長さ64だけを確認しているため、16進文字でない64文字も通過する。また保存値と要求値の比較がPythonの値比較だけなので、保存された`42.0`と要求値`42`を区別しない。**SHA-256の文字形式と、保存されたrun seed・動画数等の型を検査してから一致判定する。** 整数項目ではboolも拒否し、型・形式の異常と契約値の不一致をエラーコードに沿って区別する |
| S19-1-R2 | `adapter.py`：`PointNeXtSAdapter.decode_from` | `first_stage=6`等ではループが実行されず、未処理の特徴を返す。現在の`run_staged`は2を渡すため通常経路で問題はないが、S19-2で再開経路が増える前に、**不正な再開段を明示的に拒否する。** 最終段処理済みを表す値を許す場合は、その意味・許可範囲・入力stateの前提を明記する。整数以外やboolを暗黙に受け入れない |
| S19-1-R3 | sampler保存記録と§14.4の残課題 | §9.6で予定した「完了epoch・当該epoch順列のhash」は、現在のsamplerの`state_dict()`には含まれない。次epochの派生seedから順序を再生成する実装自体は妥当。**これらをsampler自身で保存するか、S19-4のcheckpoint／来歴側で保存するかを明示する。** 後者なら§14.4に残課題と担当を追記し、保存・resume検証へ対応付ける。前epochのgenerator状態を次epochへ持ち越さない契約は維持する |

R1・R2の異常入力とR3の保存記録について、後続のV1で検査できるよう期待caseを検証計画へ接続する。今回の返信によりCPU/GPU検証の実行を前倒しするものではない。

### 15.2 静的に確認できた事項

- 全動画indexを訪問母集合とし、M=0も空のwindow listとして訪問枠へ保持する構成。
- 各windowの単独collateと、点数・shapeによるpaddingなしの確認。
- 確定した派生seed式、各epochの新しい専用CPU generator、`torch.randperm`によるsampler。
- C0で既存wrapperのforwardを呼び、入力からlogitsまでを1区間のnon-reentrant checkpointとする構成。
- adapterを`nn.Module`にせず、backboneを二重登録しない構成。
- SA3をFP1の前に取得し、decoder処理では特徴listをコピーして扱う構成。
- 小windowをsampling／custom opより前に停止し、内部0点と少近傍の理由を分離する構成。

新規6ファイルに対する`py_compile`は管理側でも成功した。torchによるimport・forward・backward、CPU/GPU合成検証、privateデータ・checkpoint読取り、学習は実施していない。構文確認はV1／V2のpassではなく、実行時のparity・勾配・容量は後続で確認する。

### 15.3 受入と次の報告

上記3点の補正・明記を確認した後に、S19-1の受入とS19-2（共通tokenizer・fusion・C1）の着手を確定する。**現時点は対応確認待ちであり、S19-2着手はまだ承認しない。** 実装チャットは各IDの対応箇所、構文確認結果、後続検証への対応を本報告書に追記し、管理書の状態を同期すること。

今回の管理側作業は静的監査・構文確認と報告書への回答追記であり、実装コードは変更していない。

## 16. S19-1静的監査（§15）への対応（2026-10-21 JST）

§15の3件を補正・明記した。変更したのは`Stage5/stage5/s519/`の`video_data.py`、`adapter.py`、`errors.py`だけで、C0の通常経路の処理は変えていない。

### 16.1 対応箇所

| ID | 対応 | 箇所 |
| --- | --- | --- |
| S19-1-R1 | 型・形式の検査を一致判定より前に行うようにした。整数項目（`run_seed`、`num_videos`、`next_epoch`、`epoch`）は`int`だけを受け付け、`bool`・`float`（例：`42.0`）・文字列を拒否する。`index_fingerprint`と`order_sha256`は小文字16進64文字（`hashlib.hexdigest()`の形式）を要求する。`version`は文字列であることを先に確認する。型・形式の異常は`sampler_invalid_state`、型が正しく値が違う場合は`sampler_state_mismatch`とし、保存された`42.0`が要求値`42`と一致扱いになることはない。要求側の値（コンストラクタ引数）にも同じ検査を適用する | `video_data.py`：`_require_strict_int`、`_require_sha256_hex`、`VideoEpochSampler.__init__`／`order`／`state_dict`／`from_state_dict` |
| S19-1-R2 | `decode_from`の`first_stage`は1〜4の`int`だけを受け付ける（1＝encoderの出力から、4＝FP4だけが残る状態）。「全段処理済み」は再開点として認めず、最終特徴を持つ呼出し側は`head_logits`を直接呼ぶ。範囲外・`bool`・`float`は新しいエラーコード`resume_stage_invalid`で停止する。再開stateが6 slotのlistであることも検査する。`fp_stage`の段番号も同じ規則に揃えた（従来の`construction_invalid`から変更） | `adapter.py`：`fp_stage`、`decode_from`（docstringに再開stateの前提を記載）、`errors.py` |
| S19-1-R3 | samplerの`state_dict()`は、次epochの順序を作り直すのに必要な項目（方式版、run seed、動画数、基準index順fingerprint、次epoch）だけを持つ。完了epochとその順列hashは`epoch_record(epoch)`が`{version, epoch, order_sha256}`として返し、**保存はS19-4のepoch checkpointと来歴が担当する**。resume時は`verify_epoch_record(record)`で最後の完了epochの順列を作り直してhashの一致を確認し、その後に次epochを派生seedから生成する。前epochのgenerator状態は保存も復元もしない | `video_data.py`：`epoch_record`、`verify_epoch_record`、クラスdocstring。§14.4の残課題に下記の行を追加 |

§14.4への追記：

| 項目 | 扱い |
| --- | --- |
| samplerの完了epoch記録（`epoch_record`）の保存と、resume時の`verify_epoch_record` | S19-4でepoch checkpoint（Policy §7.2.5のsampler状態）と来歴に保存し、resume手順のsampler復元段で照合する。V-SR-1・V-SR-3で検証する |

### 16.2 後続のV1検証への接続

S19-4のharnessで、次の期待caseを該当IDの展開に含める。今回は実行していない。

| 対象 | 期待case | ID |
| --- | --- | --- |
| R1 | 保存状態の`run_seed`が`42.0`・`True`・`"42"`、`num_videos`が0・`True`・浮動小数、`next_epoch`が0・`True`、fingerprintが64文字の非16進・大文字・長さ違い、`version`が非文字列、項目の欠落・余分 → `sampler_invalid_state`。型が正しく値だけ違う（seed、動画数、fingerprint、version）→ `sampler_state_mismatch`。要求側の不正値も`sampler_invalid_state` | V-SR-3、V-STOP-1 |
| R2 | `first_stage`が0・5・6・`True`・`1.0`・`"2"`、6 slotでない再開state → `resume_stage_invalid`。1〜4は通過し、`first_stage=1`の結果が既存`decoder.forward`の結果と一致すること（V2） | V-STOP-1、V-ADP-2 |
| R3 | 保存した`epoch_record`による再開で次epochの順序が中断なしと一致、順列hashの改変・epoch違い・version違い → `sampler_state_mismatch`、形式異常 → `sampler_invalid_state` | V-SR-1、V-SR-3、V-SMP-1 |

### 16.3 構文確認

`python3 -m py_compile`を`Stage5/stage5/s519/`の全6ファイルに実行し、成功した（`__pycache__`は削除）。torchを使う部分は実行していない。

### 16.4 依頼

上記の確認と、S19-1の受入・S19-2（共通tokenizer・fusion・C1）の着手判断をお願いしたい。


## 17. 第5回管理回答：S19-1再監査・受入（2026-10-21 JST）

§16と修正された`video_data.py`・`adapter.py`・`errors.py`、管理書・FILESの対応を確認した。**S19-1をコード実装・静的監査の範囲で受け入れる。今回の変更のコミット完了を実装チャットが確認した後、S19-2（共通tokenizer・fusion・C1）の実装へ着手してよい。** V0全体監査やV1／V2の合格を意味しない。

### 17.1 再監査結果

| 指摘 | 確認結果 | 判断 |
| --- | --- | --- |
| S19-1-R1 | 要求側・保存側とも整数型を先に確認し、bool・float・文字列を拒否。fingerprint／順列hashは小文字16進64文字を要求。version型・フィールド集合を確認した後に値を比較し、形式異常と契約不一致を区別する | 対応受入 |
| S19-1-R2 | `fp_stage`／`decode_from`の段を整数1〜4に限定し、bool・float・範囲外を`resume_stage_invalid`で拒否。再開stateの6 slot確認とdocstringが追加され、最終特徴からはheadを直接呼ぶ契約が明確 | 対応受入 |
| S19-1-R3 | `epoch_record`と`verify_epoch_record`を追加し、完了epochと順列hashの保存・resume時の接続をS19-4の担当として明記。V-SR-1・V-SR-3・V-SMP-1への検証接続も記載 | 部品実装と担当分担を受入。checkpointへの統合はS19-4の残務 |

管理側でも全6ファイルの`py_compile`が成功した。実モデルのimport・forward・backward、CPU/GPU合成検証、privateデータ・checkpoint読取り、学習は行っていない。現在の静的監査範囲でS19-2への移行を妨げる指摘は残っていない。

### 17.2 S19-4での統合上の確認

`verify_epoch_record`は、記録内のepochから再生成した順列とhashの自己整合を確認する関数である。checkpointの期待epochを引数として受け取らないため、**S19-4のresume側で、checkpointの完了epoch＝epoch_record.epoch、sampler.next_epoch＝完了epoch＋1、および履歴・manifestのepochが一致することを別途照合する。** 他epochの正しいrecordを丸ごと差し替えた場合も拒否するcaseをV-SR-3へ含める。§16.2の「epoch違いで停止」は、この統合照合を含めて確認するものとする。これは現在の部品設計を変更する要求ではなく、保存・復元を接続する際の責務の明確化である。

### 17.3 コミットと次の着手範囲

今回のコード6ファイル、FILES、管理書、本報告書をコミットし、実装チャットでrevisionと作業ツリーを確認してからS19-2を開始する。コミット完了前にS19-2の差分を混在させない。

S19-2は、採用済みのmean＋max tokenizer、幅32のtoken、zero-initの残差fusion、自己window包含のC1四位置とその接続を対象とする。位置4はSA3取得→FP1融合、特徴listの所有、GT非依存の実在mask、M=1の通常演算、full-gradientとM-1の契約を維持する。構文確認と静的確認を行い、差分・仕様対応・残課題を報告して監査を受ける。

今回の承認はS19-2の実装・構文確認・静的確認まで。S19-3以降の一括着手、CPU/GPU検証、private読取り、正式学習の実行許可は追加しない。internal_testは封印を継続する。

## 18. S19-2の実装結果と静的監査の依頼（2026-10-21 JST）

§17を確認し、S19-1のコミット`bab0e55`と作業ツリーがcleanであることを確かめてから着手した。§17.2（resume時にcheckpointの完了epoch・`epoch_record.epoch`・`next_epoch`・履歴・manifestのepochを照合し、他epochのrecordの差替えをV-SR-3で拒否する）はS19-4の残務として管理書へ記録した。

### 18.1 変更ファイル

| ファイル | 区分 | 内容 |
| --- | --- | --- |
| `Stage5/stage5/s519/init.py` | 新規 | tokenizer・fusionの明示初期化（Policy §3.6・§5.4・§7.2.3） |
| `Stage5/stage5/s519/context.py` | 新規 | `Tokenizer`、`MeanContext`、`Fusion`、`S519Context`、`c1_parameter_count` |
| `Stage5/stage5/s519/adapter.py` | 変更 | 位置1〜4の`region_a`／`split_region_a`／`resume`と`POSITION_CHANNELS`を追加。S19-1の部分は変更なし |
| `Stage5/stage5/s519/model.py` | 変更 | `run_seed`を必須引数に追加、C1-1〜4の構築と動画forward、context presetでの`forward`の拒否、新規parameter数の照合 |
| `Stage5/stage5/s519/errors.py` | 変更 | `video_forward_required`を追加 |
| `docs/stage5/FILES.md` | 追記 | S19-2の記載 |

### 18.2 仕様との対応（静的確認）

| 完了条件・仕様 | 実装 | 確認結果 |
| --- | --- | --- |
| tokenizer（Policy §5.4） | `Tokenizer.forward` | 実在点のchannel-wise meanとmaxを結合し、`Linear(2Ds→32, bias)`→`LayerNorm(32, eps=1e-5)`で1 token/window。mean分母は実在点数、maxは非実在点を−∞で除外（初回はpaddingなしで全点実在） |
| GT非依存の実在mask（I-3） | `adapter.exists_mask`→`Tokenizer` | maskはsource stageのtensor shapeだけから作る。labels・`valid_mask`・`point_indices`を参照する経路はない |
| 自己包含のmean context（§4） | `MeanContext` | 同一動画の全非空windowのtokenを均等平均し、全windowに同じcontextを返す。自己windowを除外しない。parameterなしでstate keyを作らない |
| M=1（§6） | `MeanContext`、`_forward_video_context` | M=1でも同じ演算（c=t）とfusionを行い、バイパスしない |
| M=0（§6.1） | `_forward_video_context` | tokenがなければcontextを計算せず空を返す |
| 動画分離（§6.1） | `_forward_video_context` | contextは1回の呼出し（1動画）のtokenだけから作る。動画をまたぐ状態を持たない |
| fusion（§5.4、I-8） | `Fusion.forward` | `[F; c]`→`Conv1d(Dt+32→32, k=1)`→GELU→`Conv1d(32→Dt, k=1)`の結果をFへout-of-placeで加算 |
| zero-init（§5.4） | `init.init_fusion_` | `conv2`のweight・biasを0。初期状態でfusionはidentity（`F+0`）。最初のbackwardで上流のcontext勾配が0になる性質はV-GRAD-1で確認する |
| 初期化（§3.6、§7.2.3） | `init.py`、`context.py` | moduleは`skip_init`で作り、global RNGを消費しない。tokenizerは`derive_seed(seed,"tokenizer",[Ds])`のgeneratorで`proj.weight`→`proj.bias`の順にU(±1/√2Ds)、LNはγ=1・β=0。fusionは`derive_seed(seed,"fusion",[Dt])`で`conv1.weight`（`[32,Dt+32,1]`）→`conv1.bias`の順にU(±1/√(Dt+32))、`conv2`は0。C1-k/C2-kと位置3・4の共通初期tensorは、同じ派生seed・同じ生成順から得られる |
| source／target（§4.1） | `adapter.region_a`、`split_region_a`、`POSITION_CHANNELS` | 位置1：decoder最終→最終（32/32）、2：SA4→SA4（512/512）、3：FP1→FP1（256/256）、4：SA3→FP1（256/256）。幅を検査し、不一致は`window_shape_invalid` |
| 位置4（§4.1） | `region_a`の位置3・4分岐 | SA3（slot 4）をFP1の実行前に取り、FP1の出力は別tensorとして持つ。SA3そのものへは融合せず、融合先はFP1後 |
| 特徴listの保持・再利用（I-1） | `region_a`、`resume` | `region_a`は呼出しごとにencoderから新しいlistを作り、tensorのtupleだけを返す（checkpointの再計算でも新しいlist）。`resume`は返されたtensorから新しいlistを組み、`decode_from`がさらにコピーして処理する。listを呼出し間で保持・再利用する経路はない |
| 再開点 | `resume` | 位置1：head、位置2：FP1〜FP4＋head（`first_stage=1`）、位置3・4：FP2〜FP4＋head（`first_stage=2`、FP1後の融合結果をSA3 slotに置く。decoderの書換え後の配置と同じ） |
| M-1（I-7） | `_forward_video_context` | `use_checkpoint=True`なら、各windowの区間A（入力→source／target）を`checkpoint(..., use_reentrant=False)`の1区間とする。区間B（fusion以降）はcheckpointしない |
| full-gradient | `_forward_video_context` | 動画の全windowのtoken・target・再開stateをgraph付きで保持し、detach・`no_grad`を使わない |
| 既存state key・新規key（I-2、§7.2.2） | `S519Segmentor.__init__` | C0は`pointnext.*`だけ。C1は`pointnext.*`と`s519_context.tokenizer.*`・`s519_context.fusion.*`だけで、blockはない。それ以外のkeyは停止 |
| parameter数（§5.5） | `c1_parameter_count`との照合 | 位置1〜4で5,280／67,200／34,176／34,176と一致しなければ`construction_invalid` |
| 誤用の防止 | `S519Segmentor.forward` | context presetで既存のwindow単位`forward`を呼ぶとcontextが黙って抜けるため、`video_forward_required`で停止する。C0の`forward`は従来どおり |

### 18.3 構文確認

`python3 -m py_compile`を`Stage5/stage5/s519/`の全8ファイルに実行し、成功した（`__pycache__`は削除）。torchを使う部分は実行していない。

### 18.4 残課題・S19-3以降への引継ぎ

| 項目 | 扱い |
| --- | --- |
| backbone構築時のglobal RNG消費 | OpenPointsのmodule構築は既定初期化でglobal RNGを消費する。消費量は全presetで同一で、値は初期artifactの厳密読込みで上書きされる。新規moduleは消費しない。global RNGをrun seedで初期化する時点（model構築の前か後か）と保存する状態の関係は、S19-3／S19-4の学習契約で固定する |
| presetの入口検査・Config・hash・初期state hash | S19-3。現在の`S519Segmentor`は`preset`と`run_seed`だけを受け、run seedの値域（42/100/200）や上書き拒否は検査しない |
| C2 block（`c2_block`の初期化を含む） | S19-3。`S519Context`は`method="mean"`以外を`preset_not_implemented`で停止する |
| 非有限値の検査 | 入力はadapterで検査済み。logits・lossはS19-4のtrainerで検査する |
| 実行による確認 | V-INIT-1a〜3（V1）、V-INIT-4・V-ADP-2・V-ADP-3・V-ADP-5・V-GRAD-1〜4・V-VID-1・3・4（V2）等。S19-4でharnessを作り、全体V0の後に行う。S19-2ではpassを記録しない |
| 検証用の負例（V-ADP-3・V-ADP-5） | V-ADP-3（list所有）・V-ADP-5（位置4のsource取り違え）の負例は、本番コードに分岐を入れず、テスト側で`region_a`を差し替えて作る |

### 18.5 依頼

S19-2の差分の静的監査をお願いしたい。S19-3（C2・Config・初期化・state契約）には、監査と着手の確認を受けてから進む。


## 19. 第6回管理回答：S19-2静的監査・受入（2026-10-22 JST）

§18、`Stage5/stage5/s519/`の実装、接続先の既存PointNeXt wrapper・encoder・decoder、およびPolicy・管理書・FILESを照合した。**S19-2をコード実装・静的監査の範囲で受け入れる。今回の範囲で移行を妨げる不整合は見つからなかった。** 以下はソースからの判断であり、数値一致・勾配・実行容量の検証合格ではない。

### 19.1 監査結果

| 対象 | 確認結果・判断 |
| --- | --- |
| tokenizer／実在mask | sourceのshape由来のbool maskを使い、実在点のmean・max→Linear(2Ds→32)→LayerNorm(eps=1e-5)。GT・valid_maskへの依存はない。実在点0の停止もある。Policyと整合 |
| C1／動画単位forward | 全windowのtokenを集めてから、自己windowを含む均等meanを計算する。M=1でもfusionを通り、M=0は空を返す。contextは呼出し内の局所状態で、動画間へ持ち越さない |
| fusion | kernel=1のConv1d→GELU→Conv1dとout-of-place残差加算。最後のConvのweight・biasを0にする。有限な中間値を前提とする初期identityの設計は整合。実logitsのC0一致はV-INIT-4で確認する |
| 初期化 | tokenizer／fusionを別roleの専用CPU generatorで生成し、weight→biasの生成順、分布、LNの1/0、conv2の0がPolicyに一致。`skip_init`後に各parameterを明示初期化する構成。global RNGの非消費と対応module間の実tensor一致は後続の実行確認事項 |
| 4位置の取得・再開 | 位置1はdecoder最終→head、位置2はSA4→FP1〜FP4→head、位置3はFP1→FP2〜FP4→head。位置4は**FP1実行前のSA3をsourceに保持し、FP1出力へ融合**する。channel幅32/512/256/256、再開stateのslot配置は既存decoderと整合 |
| 特徴list・座標 | 区間Aは毎回新しいlistからtensor tupleを返し、再開時もlistを再構築する。既存stemが入力座標を保持することと、その前提を`_encode_checked`で検査することを確認。位置3・4で空にするSA4 slotはFP2以降では参照しない |
| M-1／勾配経路 | 各windowの区間Aだけをnon-reentrant checkpoint化し、tokenizer・context・fusion・残りのdecoderは区間外にある。forward中のdetach・no_gradはなく、全windowのgraphを保持する設計。checkpointあり／なしの数値・勾配一致は未検証 |
| state／parameter数 | C0の`pointnext.*`を維持し、C1の追加stateをtokenizer・fusionへ限定。mean moduleにparameter／bufferはない。理論式を独立再計算し、追加数5,280／67,200／34,176／34,176と一致。実moduleの構築時照合はコード上にあり、実行確認は後続 |
| 入口・未実装範囲 | context presetのwindow単位`forward`は明示停止する。C2は未実装として停止し、Config・固定seed値域・初期artifact厳密load等は§18.4の後続担当として明示されている。今回の完了範囲と整合 |

### 19.2 非阻害の補足と後続への引継ぎ

1. **adapter境界の異常入力検査を補強することを推奨する。** 新しい`region_a`／`split_region_a`／`resume`のposition判定は値比較なので、直接呼ぶと`True`や`1.0`を位置1として扱う。また`region_a`は不正positionを判定する前にencoderを実行する。現在の本番呼出し元はpresetから整数1〜4を生成するため、通常経路の受入を妨げない。S19-4の負例作成までに、共通入口で厳密な整数1〜4を演算前に検査する対応を検討する。
2. `split_region_a`はsource／targetの次元数・channel幅を検査するが、tuple長そのものは検査していない。位置1〜4の期待長はそれぞれ1／9／7／8であり、不足はIndexError等、位置1の余分な要素は無視になる。現行`region_a`の返却はこの長さに一致するため非阻害。負例fixtureの誤構成と意図した失敗を区別するため、tuple長・再開state長の明示検査を後続で検討する。
3. `S519Context`のdocstringにある「the mean has no module」は、実際には`MeanContext`を登録しているので「parameter／state keyを持たない」の意味へ修正することを推奨する。state契約の実装上の問題ではない。
4. §18.4の責務分担を維持する。S19-3でC2・Config・初期artifact厳密load・初期state hashを接続し、S19-3／4でglobal RNG初期化の時点を固定する。S19-4でlogits／lossの有限値検査と検証harnessを接続する。zero-init直後の上流勾配0と、更新後のwindow間勾配伝播は分けて検証する。

以上は現行の正常なC1経路の欠陥を示す指摘ではなく、後続統合・検証での確認事項である。管理書には担当と未完了状態を同期し、今回の静的受入を実行検証のpassへ読み替えない。

### 19.3 検証範囲と次の着手

管理側でも`Stage5/stage5/s519/`の全8ファイルに対する`py_compile`が成功した。torchのimport・forward・backward、CPU/GPU合成検証、privateデータ・checkpoint読取り、学習は行っていない。V-INIT・V-ADP・V-GRAD・V-VID等の実行結果は未確認のまま後続へ引き継ぐ。

**本回答の管理書への同期と今回の変更のコミット完了を実装チャットが確認した後、S19-3（C2・Config・初期化・state契約）の実装・構文確認・静的確認へ着手してよい。** S19-4以降の一括着手やCPU/GPU検証、実artifact・privateデータの読取り、正式学習を追加承認するものではない。internal_testの封印は継続する。

今回の管理側変更は本報告書のメタ情報・履歴更新と§19追記だけであり、実装コードは変更していない。

## 20. S19-3の実装結果と静的監査の依頼（2026-10-22 JST）

§19を管理書へ同期し、コミット`7c9e7c1`と作業ツリーがcleanであることを確認してから着手した。§19.2-3（`S519Context`のdocstring）は本差分で修正した。§19.2-1・2（adapter入口の厳密検査、tuple長の検査）はS19-4の負例fixture作成までの残務のまま。

### 20.1 変更ファイル

| ファイル | 区分 | 内容 |
| --- | --- | --- |
| `Stage5/stage5/s519/presets.py` | 新規 | 9 preset、`ContextSpec`、`initial_spec`（上書き拒否）、`experimental_spec`（将来用）、`check_run_seed`、`theoretical_parameter_counts`、arm順 |
| `Stage5/stage5/s519/config.py` | 新規 | schema `s519-state-v1`、`requested_record`、`active_record`（active・active_sha256・parameter_counts）、`resolve_backbone`、`build_training_contract`、`FIXED_TRAINING_CONTRACT` |
| `Stage5/stage5/s519/state.py` | 新規 | `load_initial_artifact`、`s519_record`、`spec_from_record`、`build_model_from_checkpoint`、`check_resume_request`、`check_resume_settings`、`check_optimizer` |
| `Stage5/stage5/s519/context.py` | 変更 | `C2Block`・`FeedForward`を追加、tokenizer・fusion・meanを幅のparameter化、`S519Context`を`ContextSpec`から構築し`mix`でmean／blockを切替、docstring修正（§19.2-3） |
| `Stage5/stage5/s519/init.py` | 変更 | `init_c2_block_`、`state_sha256`、`initial_state_hashes` |
| `Stage5/stage5/s519/model.py` | 変更 | `S519Segmentor(spec, run_seed=)`へ変更、C2を構築可能に、初回入口`build_initial_model(preset, run_seed)`、新規parameter数を§5.5の式と照合 |
| `Stage5/stage5/s519/errors.py` | 変更 | Config・初期artifact・checkpoint・resumeのエラーコードを追加 |
| `docs/stage5/FILES.md` | 追記 | S19-3の記載 |

S19-2で`model.py`にあった`PRESETS`・`IMPLEMENTED_PRESETS`・`parse_preset`と`context.c1_parameter_count`は`presets.py`へ移し、削除した。`preset_not_implemented`のエラーコードは未使用になったが、コードの再利用を避けるため一覧に残した。

### 20.2 仕様との対応（静的確認）

| 完了条件・仕様 | 実装 | 確認結果 |
| --- | --- | --- |
| 9 presetと有効構造（§7.2.1） | `presets._build` | C0は方式なし・checkpoint `full`。C1-kは`mean`、C2-kは`attention`、いずれも位置kのsource/target・Ds/Dt（§4.1）とcheckpoint `A`。C2は幅32・4 heads・head幅8・FFN 128・r/n/f全オン |
| 初回入口の上書き拒否 | `initial_spec`、`build_initial_model` | `overrides`が空でなければ値が同じでも`config_override_refused`。run seedは42/100/200以外を`config_invalid_seed`、未知presetは`config_unknown_preset` |
| 将来用の切替（§5.6） | `experimental_spec`、`C2Block` | 幅・head・FFN幅・r/n/fを受けるが、`experimental=True`が有効構造に入りhashが初回presetと必ず異なる。初回CLIからは呼ばない。整除違反は停止 |
| C2 block（§5.1） | `C2Block.forward` | `U=N1(MHA(T,T,T)+rT)`、`f=1: C=N2(FFN(U)+rU)`、`f=0: C=U`。MHAはpacked QKV・bias付き・dropout0・`batch_first`、対角maskなしで自己tokenを含む。tokenは1動画分`[1,M,d]`だけ |
| 無効moduleの扱い（§7.2.2） | `C2Block.__init__` | nオフならLNを作らず、fオフならFFNとnorm2を作らない（state key・optimizer登録なし）。初回は全部作る |
| 保存key（§7.2.2） | `S519Segmentor.__init__` | C0は`pointnext.*`、C1は＋`s519_context.tokenizer/fusion`、C2は＋`s519_context.block.{attn,norm1,ffn.fc1,ffn.fc2,norm2}`。それ以外のkeyは停止 |
| parameter数（§5.5） | `theoretical_parameter_counts`、`module_parameter_counts`、`active_record` | module別（tokenizer、block.attn／norm1／ffn／norm2、fusion）と合計を理論式と照合し、不一致は停止。初回C2は17,984／79,904／46,880／46,880（MHA 4,224、LN 2個128、FFN 8,352） |
| C2の初期化（§3.6、§7.2.3） | `init_c2_block_` | `derive_seed(seed,"c2_block",[])`のgeneratorで、packed `in_proj_weight`（Xavier uniform、fan_in d・fan_out 3d）→`out_proj.weight`（U(±1/√d)）→`ffn.fc1` weight→bias（U(±1/√d)）→`ffn.fc2` weight→bias（U(±1/√128)）。`in_proj_bias`・`out_proj.bias`は0、LNは1/0（乱数を消費しない） |
| 共通初期tensor（§3.6） | 派生seedの設計 | 同seedのC1-k/C2-kのtokenizer・fusion、位置3/4のtokenizer・fusion（Ds=Dt=256）、C2の4位置のblockは、同じroleとdimensionsの派生seed・同じ生成順から作られる。block用のgeneratorは別なので、C2でもtokenizer・fusionの値は変わらない |
| 初期state hash（§7.2.3） | `state_sha256`、`initial_state_hashes` | 方式`s519-state-hash-v1`：keyの辞書順に、key・dtype・shape・CPU連続配置の値のbyte列を連結したSHA-256。`pointnext`、新規module別（module相対のkey）、model全体を、方式名とtorch版とともに返す |
| 構造の記録とhash（§7.2.1） | `active_record`、`resolve_backbone` | `active`はspec（方式、位置、source/target、Ds/Dt、幅、head、FFN、r/n/f）、作成module一覧、block順序、初期化仕様版、checkpointの方式・区間・`use_reentrant=false`、backboneを含む。backboneは構築済みmoduleから読み、wrapper値、encoderの段別radius・nsample・blocks・strides等、各conv・norm・活性化・grouper・SAの属性を記録する。radius・nsampleだけが違う同shapeのmodelもhashが変わる。hashは既存`canonical_sha256`（key辞書順・空白なし・UTF-8・非有限値拒否） |
| 学習契約（§7.2.5） | `build_training_contract` | 固定部分（teacher、label policy、特徴、正規化、window、loss・class weight・ignore・smoothing・正規化A、動画Batch・K・端数・分母0、clip・scheduler、AdamWとparameter group、float32・AMP、augmentation・dropout、full-gradient、20 epoch、sampler版、初期artifactのhash・初期化仕様版、`num_workers=0`、`cache_data=False`）に、run seed・派生規則版・split manifestとそのhash・train_core/validationのidentity hash・基準index順fingerprintを加え、hashを付ける |
| 初期artifactの厳密load（§7.2.4） | `load_initial_artifact` | ファイル欠損は`init_artifact_missing`（random fallbackなし）。ファイルhashを`torch.load`の前に照合。`weights_only=True`で読み、`model`のkey集合が`"pointnext."`＋`model.pointnext`のkeyと完全一致（`s519_context.*`等の余分なkeyも停止）、shape・dtype一致、有限値を確認してから`model.pointnext`へ`strict=True`。metadataはkeyと混同せず別に記録。optimizer・epoch・RNGは使わない |
| S5-19 checkpointの読込み（§7.2.4） | `s519_record`、`spec_from_record`、`build_model_from_checkpoint` | schemaと、保存されたrecordとhashの自己整合を確認。保存specから再構築し（初回presetなら`initial_spec`と一致すること）、再計算した構造hashが保存値と一致しなければ停止。model全体のkey集合を照合して`strict=True` |
| resumeの拒否（§7.2.5） | `check_resume_request`、`check_resume_settings`、`check_optimizer` | 構造hashの不一致は`resume_structure_mismatch`、学習契約の不一致（固定値からの逸脱を含む）は`resume_contract_mismatch`で、別々に判定。変更を許すのは出力先と表示の冗長さだけで、`num_workers`等は`resume_change_refused`。optimizerはAdamW・1 group・設定値・modelのparameterと同一順・全parameterがtrainable |

### 20.3 構文確認

`python3 -m py_compile`を`Stage5/stage5/s519/`の全11ファイルに実行し、成功した（`__pycache__`は削除）。（2026-10-22訂正：提出時に「全12ファイル」と記載したが、実際のファイル数は11。§21.3の指摘による）torchを使う部分、実PointNeXtの構築、初期artifactの読込みは実行していない。

### 20.4 残課題・S19-4への引継ぎ

| 項目 | 扱い |
| --- | --- |
| global RNGの初期化時点 | 学習契約は「新規開始時にrun seedで初期化し、resumeでは最後に復元」を記録している。backbone構築（OpenPointsの既定初期化がglobal RNGを消費）との前後は、S19-4のtrainerで「model構築・初期artifact読込みの後にrun seedで初期化」と固定する案とし、S19-4の差分で確定する |
| checkpointの書込み・epoch完了manifest・復元順（counter・sampler・RNG）・epoch照合（§17.2） | S19-4。S19-3は`s519`記録の必須keyと照合関数だけを定義した |
| 初期artifactの実key集合 | 実ファイルは読んでいない。V3（V-KEY-2）で確認する。V1では合成artifactで確認する |
| MHAの計算経路 | PyTorchの`MultiheadAttention`は、推論時（no_grad・eval）に高速経路を使う場合があり、学習時の経路とは浮動小数の丸めが異なりうる。推論と学習の数値比較（V-INF・V-GRAD）ではこの点を考慮し、許容差は既定のS4-1（logits 1e-5）を変えない |
| adapter入口の厳密検査・tuple長（§19.2-1・2） | S19-4の負例fixture作成まで |
| 実行による確認 | V-CFG-1・2、V-KEY-1・2、V-INIT-1a〜3、V-SR-3、V-PROV-1、V-STOP-1（V1）、V-INIT-4・V-GRAD（V2）等。S19-4でharnessを作り、全体V0の後に行う。S19-3ではpassを記録しない |

### 20.5 依頼

S19-3の差分の静的監査をお願いしたい。S19-4（学習・推論・評価・記録の統合、比較・採否ロジック、検証harness）には、監査と着手の確認を受けてから進む。

## 21. 第7回管理回答：S19-3静的監査・修正依頼（2026-10-22 JST）

報告書§20、S19-3の新規・変更コード、接続先の既存PointNeXt実装、Policy §7.2、管理書を照合した。**C2の演算順序・自己包含・初期化・parameter数は静的には方針と整合する。一方、保存・復元時の契約検査に不足があるため、S19-3の受入およびS19-4着手は、以下の修正確認まで保留する。**

### 21.1 修正依頼

| ID | 対象 | 確認結果・影響 | 対応依頼 |
| --- | --- | --- | --- |
| S19-3-R1 | `config.py`：`build_training_contract` | `dict(FIXED_TRAINING_CONTRACT)`は浅いコピーであり、返却した契約の`optimizer.lr`やloss内のclass weight等を変更すると固定契約の原本・別runの契約も変わる。固定値からの逸脱を検出するresume検査の基準まで変化し得る | 深いコピーまたは毎回独立した構造を生成する。返却値のnested dict／listを変更しても原本と別runへ伝播しないことを後続の負例に含める |
| S19-3-R2 | `config.py`：`active_record` | contextの有効構造は主に引数`spec`から記録し、実moduleとの照合はmodule一覧・parameter数に限られる。実際のMHA head数・dropout・LN epsilon・残差設定等が変わっても、同parameter数なら構造hashが変わらない場合がある | 構築済みcontextの実属性を記録し、specおよび固定仕様と照合する。同shape・同parameter数の構造変更でも停止または構造hash不一致となるcaseをV-CFG系へ接続する |
| S19-3-R3 | `state.py`：`spec_from_record`／`build_model_from_checkpoint` | 保存specをdataclassへ直接渡し、`experimental`が真ならpresetとの照合を省略する。厳密な型・整除・位置対応の共通再検査がなく、初回checkpointのrun seedも復元入口では42/100/200に限定されない。保存hashの自己整合だけでは、保存値の仕様上の妥当性は保証されない | 保存specにも共通validatorを適用する。初回と将来実験の入口を明確に分け、初回resumeでは固定preset・seedを再検査する。未知・欠損・型不正・不正なexperimental指定等を明示的なエラーとして扱う |
| S19-3-R4 | `state.py`：`check_optimizer`、`config.py`：optimizer契約 | `lr`・weight decay・betas・eps・amsgrad・parameter対応は検査するが、`maximize`は対象外。更新方向が逆になる設定でも、現在の列挙項目が一致すれば通過する | 少なくとも`maximize=False`を固定契約と検査へ追加する。その他のoptimizer実行オプションについても、固定・記録・照合する範囲を明示する。保存状態読込み後に異なる設定を検出する負例をV-SR系へ含める |

負例の実行は既定のV0→V1以降の順序に従う。今回の修正依頼は、CPU/GPU検証を前倒しする許可ではない。

### 21.2 追加の補強推奨

`state.py`の`build_model_from_checkpoint`はkey集合を照合した後に`strict=True`で読み込むが、初期artifact用にあるtensorのdtype・有限値の事前検査がない。**学習済みcheckpointにもtensor型・shape・dtype・有限値の事前検査を追加することを推奨する。** `strict=True`だけではdtypeの暗黙変換やNaN／Infの混入を拒否できない。これはR1〜R4とは分けた補強推奨として記録し、対応する場合は負例と停止理由を明記する。

§19.2のadapter入口・tuple長の補足は、予定どおりS19-4の負例fixture作成までの残務とする。§20.4のglobal RNG初期化時点・epoch境界保存／復元順等も引き継ぎ、今回の監査で実装・検証済みへ変更しない。

### 21.3 文書・構文確認

管理側の`py_compile`は`Stage5/stage5/s519/`の**全11ファイルで成功**した。§20.3の「全12ファイル」は現状のファイル数と異なるため、実装側の記録を確認して訂正すること。

監査時の`git diff --check`では、`init.py`と本報告書の末尾空行が指摘された。本回答追記時に本報告書の末尾を整えた。`init.py`の末尾空行は実装側で修正すること。また本報告書§7で版14が版13の前に入り表が分断されていたため、内容を保持して版順に整え、版15を追加した。

torchのimport・モデル構築・forward／backward、CPU/GPU合成検証、実artifact・private・checkpoint読取り、学習は実施していない。数値parity・勾配・再開後の継続一致の合格判定は行っていない。

### 21.4 次の対応

実装チャットはR1〜R4の対応箇所、追加補強の扱い、構文確認結果、後続検証への対応を本報告書へ追記し、管理書を修正対応待ちの現行状態へ同期すること。対応の再監査後にS19-3受入とS19-4着手を判断する。internal_testの封印は継続する。

今回の管理側編集は本報告書のメタ情報・履歴・§21のみであり、実装コードは変更していない。

## 22. S19-3監査（§21）への対応（2026-10-22 JST）

§21の修正依頼R1〜R4と、§21.2の補強推奨に対応した。変更は`Stage5/stage5/s519/`の`config.py`、`state.py`、`presets.py`、`context.py`、`model.py`、`errors.py`、`init.py`（末尾空行のみ）。C2の演算・初期化・parameter数は変えていない。

### 22.1 対応箇所

| ID | 対応 | 箇所 |
| --- | --- | --- |
| S19-3-R1 | 固定契約の原本を非公開の`_FIXED_TRAINING_CONTRACT`とし、外へは`fixed_training_contract()`が毎回`copy.deepcopy`した独立の構造だけを渡す。`build_training_contract`はその深いコピーにrun固有の値を加える。resume検査の基準（`check_resume_request`）も毎回新しいコピーと比較するため、返却された契約のnested dict・listを書き換えても、原本・別runの契約・検査基準は変わらない | `config.py`：`_FIXED_TRAINING_CONTRACT`、`fixed_training_contract`、`build_training_contract`。`state.py`：`check_resume_request` |
| S19-3-R2 | 有効構造`active`に`context`を追加した。`s519_context`配下の全moduleを構築後のmoduleから読み、属性を記録する（MHA：embed_dim・num_heads・head_dim・dropout・batch_first・packed QKV・kdim/vdim・各bias・bias_kv・add_zero_attn。LN：shape・eps・affine。Linear・Conv1d：shape・bias・kernel等。C2Block：r/n/f。FFN・fusion：GELUの形式。tokenizer・mean：幅）。これをspecと固定設計（Policy §5.1〜5.4）から作った期待一覧と照合し、moduleの過不足や属性の違いがあれば`construction_invalid`で停止する。記録はhashの対象なので、同shape・同parameter数でもhead数・dropout・eps・残差・GELU形式が変われば構造hashも変わる。GELUの形式を記録できるよう、`FeedForward`と`Fusion`に`gelu_approximate="none"`を属性として持たせ、forwardでそれを使う（演算は従来と同じ厳密GELU） | `config.py`：`_module_entry`（MHA・S5-19 module対応）、`resolve_context`、`_expected_context`、`check_context_structure`、`active_record`。`context.py`：`GELU_APPROXIMATE` |
| S19-3-R3 | `presets.validate_spec`を新設し、新規構築（`S519Segmentor`）と保存specの両方に適用する。各fieldの型を厳密に検査し（intとboolを区別）、初回specは`initial_spec(preset)`との完全一致、将来用specは同じ設定から`_build`で作り直したものとの一致を要求する（整除・位置対応・幅を含む）。保存specは`spec_from_mapping`でfield集合の完全一致を確認してから構築する。`build_model_from_checkpoint`は`allow_experimental=False`（初回の入口）が既定で、experimental specは`checkpoint_experimental_refused`。初回では、保存run seedが42/100/200であること、`requested`がpreset・seedと一致し上書き記録が空であることを再検査する。不正はすべて`checkpoint_spec_invalid`として理由を付けて停止する | `presets.py`：`validate_spec`、`spec_from_mapping`。`state.py`：`spec_from_record`、`build_model_from_checkpoint`。`model.py`：構築時に`validate_spec` |
| S19-3-R4 | 学習契約のoptimizerに`maximize=False`、`foreach=None`、`capturable=False`、`differentiable=False`、`fused=None`を追加し、AdamWのgroup option全体を固定した（torchの既定値を明記）。`check_optimizer`は型が厳密にAdamW・1 group・modelのparameterと同一順・全parameterがtrainableであることに加え、上記10項目すべてを契約と比較する。groupに未知のoptionがある、または既定のoptionが欠けている場合も停止する（torchの版でoptionが増えた場合に黙って受け入れないため）。`decoupled_weight_decay`は存在する版ではTrueであることを確認する。新規構築時に加え、resumeで`optimizer.load_state_dict`の後にも呼ぶ（読み込まれたgroup optionが構築時の値を置き換えるため、別設定で保存されたcheckpointを検出できる）ことをdocstringに明記 | `config.py`：optimizer契約。`state.py`：`OPTIMIZER_GROUP_OPTIONS`、`OPTIMIZER_GROUP_OPTIONAL_FIXED`、`check_optimizer` |
| 補強推奨（§21.2） | 対応した。`build_model_from_checkpoint`はkey集合の照合の後、`strict=True`の前に、保存された全tensorについて型（tensorであること）、shape・dtypeの一致、浮動小数の有限値を検査する。不一致は`checkpoint_tensor_mismatch`、NaN・Infは`checkpoint_non_finite`で停止する（`strict=True`だけではdtypeの暗黙変換や非有限値を拒否できないため） | `state.py`：`_check_saved_tensors` |

追加したエラーコード：`checkpoint_spec_invalid`、`checkpoint_experimental_refused`、`checkpoint_tensor_mismatch`、`checkpoint_non_finite`。

### 22.2 後続検証への接続（V1で実行。今回は未実行）

| 対象 | 期待case | ID |
| --- | --- | --- |
| R1 | `build_training_contract`の返却値で`optimizer.lr`・`loss.class_weight[0]`・`window`を書き換えても、`fixed_training_contract()`・別runの契約・`check_resume_request`の基準が変わらないこと | V-CFG-1、V-SR-3 |
| R2 | 同shape・同parameter数のまま、MHAのhead数（4→2、8）、dropout、LNのeps、C2Blockの残差フラグ、GELUの形式を変えたcontextが`construction_invalid`で停止すること。正常構築では`active.context`が期待一覧と一致し、9 presetの構造hashが互いに異なること | V-CFG-1、V-CFG-2 |
| R3 | 保存specのfield欠落・未知field・boolのint・intのbool、Ds/Dtや位置の不整合、head整除違反、初回specのpreset外の値、experimental=Trueの初回入口、run seed 7・`42.0`、`requested`のpreset・seed不一致や上書き記録あり → `checkpoint_spec_invalid`／`checkpoint_experimental_refused` | V-SR-3、V-STOP-1 |
| R4 | optimizerを`maximize=True`・`foreach=True`・`fused=True`・`capturable=True`・異なるlr等で作ったもの、別設定で保存したstateを`load_state_dict`したもの、parameter順の入替え、未知optionの追加、Adam（非AdamW） → `resume_contract_mismatch` | V-SR-3 |
| 補強 | 保存tensorのdtypeをfloat64に変えたもの、shape違い、NaN・Infを含むもの、tensorでない値 → `checkpoint_tensor_mismatch`／`checkpoint_non_finite`。正常な保存checkpointは通過 | V-SR-3、V-STOP-1 |

### 22.3 構文・文書の確認

- `python3 -m py_compile`を`Stage5/stage5/s519/`の全11ファイルに実行し、成功した（`__pycache__`は削除）。§20.3の「全12ファイル」は誤りで、11へ訂正した。
- `init.py`の末尾空行を削除した。新規ファイルを含む全11ファイルで、行末空白・末尾空行がないことを確認した（`git diff --check`は追跡済みファイルで問題なし。未追跡の新規ファイルは個別に確認）。新規の`presets.py`にも末尾空行があったため、同時に修正した。

### 22.4 残課題（変更なし）

§19.2-1・2（adapter入口・tuple長）はS19-4の負例fixture作成まで。§20.4（global RNGの初期化時点、checkpointの書込み・epoch完了manifest・復元順・epoch照合、初期artifactの実key、MHAの計算経路）はS19-4以降の担当のまま。今回の対応で実装・検証済みとはしない。

### 22.5 依頼

上記の再監査をお願いしたい。S19-3の受入とS19-4の着手は、その判断を受けてから進める。

## 23. 第8回管理回答：S19-3再監査・受入とS19-4着手承認（2026-10-22 JST）

§22と対応するコード・管理書を再監査した。**R1〜R4および追加補強への対応を確認し、S19-3をコード実装・静的監査の範囲で受け入れる。** 移行を妨げる問題は見つからなかった。CPU/GPU実行や数値・勾配・復元後の継続一致の検証合格を意味しない。

### 23.1 再監査結果

| 項目 | 確認結果・判断 |
| --- | --- |
| R1：固定契約の共有参照 | `fixed_training_contract()`が毎回深いコピーを返し、契約生成・resume検査とも独立した構造を使う。返却値から原本・別runへの変更伝播を防ぐ実装として受入 |
| R2：実context構造 | 構築済みmoduleのMHA・LN・Linear／Conv・残差・FFN・GELU等の属性を取得し、期待構造と照合。`active.context`として構造hashにも含む。対応受入 |
| R3：保存spec・seed | 新規構築と保存specに共通validatorを適用。初回読込み入口ではexperimentalを拒否し、保存run seedを42/100/200に限定、要求preset・seed・空の上書き記録を照合。対応受入。要求記録のseed型には下記の非阻害補足あり |
| R4：optimizer | `maximize`等を固定契約へ追加し、未知／欠落optionも停止。新規構築後と状態読込み後に検査する責務を明記。対応受入。trainerからの実呼出しはS19-4で接続する |
| checkpoint tensor検査 | strict load前にtensor型・shape・dtype・有限値を検査する経路を確認。追加補強を受入 |
| 文書・形式 | §20.3の対象数を11へ訂正。全11ファイルの構文確認と`git diff --check`は管理側でも成功。末尾空行の指摘は解消 |

### 23.2 非阻害の補足と引継ぎ

`state.spec_from_record`の`requested.run_seed`は値比較のため、`42.0`も整数42と一致する。実際に使用する`training_contract.run_seed`は厳密検査済みなので受入を妨げないが、**要求記録にもboolを除く整数型の検査を揃えることを推奨する。** S19-4の入口・保存記録の統合時に対応し、`requested.run_seed=42.0`等の負例をV-SR-3へ含める。

S19-4では既存の残課題を引き継ぐ。adapterのposition／tuple長検査、global RNG初期化の時点、logits／loss有限値検査、optimizer復元後の設定検査、epoch完了manifest・counter・履歴・sampler・RNGの復元順とepoch照合を接続する。§22.2の負例は検証harnessへ含め、実行前の段階でpassとは記録しない。初期artifactの実key集合・MHAの実行経路と数値parityも未確認のままである。

### 23.3 次の着手範囲

**今回のS19-3コード・文書変更のコミット成功と作業ツリーがcleanであることを実装チャットが確認した後、S19-4へ着手してよい。** 承認範囲は、採用済み計画に沿う学習・推論・評価・記録の統合、比較・採否ロジックと合成fixture、検証harnessの実装、構文確認・静的確認までとする。

S19-4完了時は、仕様対応、残課題、43検証IDおよび比較・採否の追加検証への接続を報告して監査を受ける。CPU/GPU検証、実artifact・private・checkpoint読取り、正式学習は別のgate・承認に従い、今回の承認で開始しない。internal_testの封印は継続する。

本回答に合わせて管理書の状態・承認範囲・残課題を同期した。管理側で実装コードは変更していない。

## 24. S19-4の分割計画とS19-4aの実装結果（2026-10-23 JST）

§23を確認し、S19-3のコミット`42c168f`と作業ツリーがcleanであることを確かめてから着手した。

### 24.1 S19-4の分割

S19-4は対象が広いため、差分を監査しやすい大きさにするため、次の順に小段階で実装し、段階ごとに`py_compile`・静的確認を行って報告する。順序は依存関係による。承認範囲（§23.3：実装・構文確認・静的確認まで）は変えない。全段階の完了時にS19-4全体として43検証IDと追加検証への接続を報告し、S19-5（V0）の対象を固定する。

| 段階 | 内容 | 主なファイル |
| --- | --- | --- |
| 4a | 動画loss、学習epochの中核（訪問group・Z_G除算・clip・step・Policy §3.4の境界・counter）、global RNGの初期化、旧経路guard、§19.2・§23.2の持越し検査 | `s519/loss.py`、`s519/trainer.py`、`models/model_factory.py`、`s519/adapter.py`、`s519/state.py` |
| 4b | validationの動画単位推論と確率mean集約、毎epochの点単位指標（pooled・動画別AP、Recall@FPR、Dice/P/R、TP0）とwindow不一致・M層別、保存checkpointからの推論 | `s519/evaluation.py`、`s519/inference.py`、`infer_stage5_s5_19.py` |
| 4c | epoch checkpointの保存（R2-2の一方向hash・epoch完了manifest）、予測の保持と整理（§12.2-2）、補助best、resumeの復元順とepoch照合（§17.2）、run台帳、来歴・資源計測、学習CLI・launcher | `s519/run_state.py`（仮）、`train_stage5_s5_19.py`／`.sh` |
| 4d | 比較・採否ロジック（Policy §6.3〜6.6）と最小CLI、`diagnose-s519`と共有schema | `s519/comparison.py`、`compare_stage5_s5_19_runs.py`、`evaluate_stage5_geometry.py`、`evaluation/shared_schema.py` |
| 4e | 検証harness：結果管理（invocation・result・summary、期待case展開）、比較器と自己検査、CPU stub backbone、V1・V2・V3の各script、A-CMP-1〜12の合成fixture | `checks/dummy/s5_19_*.py`、`checks/real_h5/check_stage5_s5_19_v3.*` |

### 24.2 S19-4aの変更ファイル

| ファイル | 区分 | 内容 |
| --- | --- | --- |
| `Stage5/stage5/s519/loss.py` | 新規 | `window_loss_terms`、`video_loss`、`VideoLoss` |
| `Stage5/stage5/s519/trainer.py` | 新規 | `train_epoch`、`seed_global_rng`、`TrainEpochResult`、`GroupRecord`、`move_window_batch` |
| `Stage5/stage5/models/model_factory.py` | 変更（既存） | `_extract_state_dict`の冒頭にS5-19 checkpointの拒否を追加（`S519CheckpointRefused`、`_is_s519_checkpoint`） |
| `Stage5/stage5/s519/adapter.py` | 変更 | `check_position`、`REGION_A_LENGTH`、`RESUME_STATE_LENGTH`。`region_a`はencoder実行前にpositionを検査、`split_region_a`・`resume`はtuple長を検査 |
| `Stage5/stage5/s519/state.py` | 変更 | `spec_from_record`で`requested.run_seed`もbool以外のintに限定 |
| `Stage5/stage5/s519/errors.py` | 変更 | `position_invalid`、`region_state_invalid`、`non_finite_logits`、`non_finite_loss`、`non_finite_gradient`、`group_state_invalid`、`epoch_zero_supervision` |
| `docs/stage5/FILES.md` | 追記 | S19-4aの記載 |

### 24.3 仕様との対応（静的確認）

| 仕様 | 実装 | 確認結果 |
| --- | --- | --- |
| 動画loss（§3.1、§3.2） | `window_loss_terms`、`video_loss` | 教師有効点（labels≠−1かつ`valid_mask`）に対し、`S_w`＝class weight付きCEの和（`reduction="sum"`、smoothing0）、`Z_w`＝class weightの和。`S_v`・`Z_v`は動画の全非空windowの和で、overlapの各出現を別に数える（dedupなし）。教師点のないwindowも値0のままgraphに残り、contextを通じて他windowの勾配を受け得る。class weightは固定値`[0.06023312732577324, 1.9397668838500977]` |
| 動画別backward（I-6） | `train_epoch` | 動画ごとに`forward_video`（`use_checkpoint=True`でM-1）→`video_loss`→`Z_v>0`なら`S_v.backward()`でその動画のgraphを解放。windowごとにbackwardを分けない |
| 正規化A・更新（§3.2、§3.4項目7） | `train_epoch` | group末に`Z_G>0`なら全勾配を`Z_G`で1回だけ除し、global norm 10でclipを1回、AdamW stepを1回 |
| 更新境界10項目（§3.4） | `train_epoch` | 1：`Z_G=0`は除算・clip・stepなしでskip数を記録し、更新数を進めない（勾配が残っていれば`group_state_invalid`）。2：教師あり／なしが混在するgroupはそのまま。3：K=2の訪問で区切り、`Z_v=0`の訪問も数える。4：Batchは1動画なので端数Batchは生じない。5：最後のgroupが2動画未満でも実際の`S_G/Z_G`で処理し、端数groupとして記録。6：全groupの処理後にepochを返す（validationは呼出し側が後で行う）。7：上記。8：schedulerなし・実更新数を記録。9：logits・loss・勾配normの非有限値は停止（入力はadapterで停止済み）。10：epochの`Z`合計0は`epoch_zero_supervision`で停止 |
| M=0（§6.1） | `train_epoch` | 訪問数・空動画数に数え、forwardを行わない |
| 記録（§3.4末尾） | `TrainEpochResult`、`GroupRecord` | 訪問数、空動画数、教師あり動画数、window数、group数、実更新数、分母0のskip数、端数group数、各groupのΣZ・ΣS・動画・clip前norm、epochの順列hash、training loss（ΣS/ΣZ）、所要時間 |
| global RNG（§20.4、Q5） | `seed_global_rng` | 新規開始時、model構築と初期artifact読込みの**後**に、Python・NumPy・torch CPU/CUDAをrun seedで初期化する（OpenPointsの構築によるglobal RNG消費の影響を受けない）。resumeでは呼ばず、保存状態を最後に復元する（4c）。samplerと新規module初期化は専用generatorを使う |
| 旧経路guard（Q3、§9.4） | `model_factory._extract_state_dict` | top-levelの`schema`が`s519-state-`で始まる、top-levelに`s519`、`config`に`s519`、state dictに`s519_context.`のkeyのいずれかがあれば、keyを読む前に`S519CheckpointRefused`（`ValueError`の派生）で停止する。S5-19以外の入力の挙動は変わらない |
| adapter入口（§19.2-1・2） | `check_position`、`split_region_a`、`resume` | positionは`bool`・`float`・文字列を拒否する厳密なint 1〜4とし、`region_a`ではencoderの実行前に検査する。区間Aの出力は位置1〜4で1／9／7／8個、再開stateは0／8／6／6個のtensorであることを検査し、違反は`region_state_invalid` |
| 要求記録のseed（§23.2） | `state.spec_from_record` | `requested.run_seed`もbool以外のintで、保存run seedと一致することを要求する（`42.0`は不一致） |

### 24.4 構文確認

`python3 -m py_compile`を`Stage5/stage5/s519/`の全13ファイルと`Stage5/stage5/models/model_factory.py`に実行し、成功した（`__pycache__`は削除）。`git diff --check`も問題なし。torchを使う処理は実行していない。

### 24.5 後続検証への接続と残課題

| 対象 | 期待case（V1で実行、今回は未実行） | ID |
| --- | --- | --- |
| loss・更新 | 動画別backward＋Z_G事後除算とΣS/ΣZの勾配がfloat64で一致。Policy §3.4の10項目（Z_G=0、混在、K境界、端数group、epoch境界、clip1回、schedulerなし、非有限停止、epoch全体0停止）。overlap出現の重複寄与。group途中でstepしないこと | V-LOSS-1〜4、V-GRAD-5 |
| 旧経路guard | 4種の識別子それぞれを持つcheckpointが`evaluate_stage5`・`infer_stage5`・`load_stage5_checkpoint`で停止。S5-19以外のcheckpointは従来どおり読める（既存のdummy testの回帰：`check_dummy_training`、`check_dummy_inference`、`check_dummy_pointnext_s_training`、`check_dummy_pointnext_s_groupnorm`、`check_dummy_s5_18_evaluator_provenance`、`check_dummy_s5_18_trainer`） | V-STOP-1、既存回帰 |
| adapter入口 | position `True`・`1.0`・`"1"`・0・5、区間A出力・再開stateの長さ違い・非tensor → `position_invalid`／`region_state_invalid`。正常な位置1〜4は通過 | V-STOP-1、V-ADP-2 |
| 要求seed | `requested.run_seed`が`42.0`・`True`・`"42"` → `checkpoint_spec_invalid` | V-SR-3 |

残課題：validationと評価（4b）、保存・resume・台帳・CLI（4c）、比較・幾何（4d）、harness（4e）。optimizer復元後の`check_optimizer`呼出し、epoch照合（§17.2）、予測整理とmanifest照合（§12.2-2）、A-CMP-2c・2dの数値（§12.2-1）は該当段階で接続する。

### 24.6 依頼

S19-4aの差分の静的監査をお願いしたい。監査の後、4bへ進む（S19-4全体の承認範囲内であり、各段階の監査結果を待ってから次へ進む）。

## 25. 第9回管理回答：S19-4a受入・S19-4b着手承認（2026-10-23 JST）

報告書§24、新規`loss.py`・`trainer.py`、変更された`model_factory.py`・`adapter.py`・`state.py`・`errors.py`、関連文書と接続先を監査した。**S19-4aをコード実装・静的監査の範囲で受け入れ、S19-4bの実装・構文確認・静的確認への着手を承認する。** 通常の学習経路を妨げる問題は見つからなかった。

### 25.1 分割計画と監査結果

§24.1の4a（学習中核）→4b（評価・推論）→4c（保存・復元・CLI）→4d（比較・幾何）→4e（検証harness）の分割は、依存関係と既存の承認範囲に整合する。各段階で差分を監査し、全段階完了時にS19-4全体の43検証ID・追加検証への接続とS19-5（V0）の対象を確認する。

| 対象 | 確認結果 |
| --- | --- |
| loss・更新 | overlapの各出現を数えるweighted CEの和と重み分母、動画別backward、group末のΣZ除算・clip・step各1回を確認。正規化AとI-6に整合 |
| 更新境界 | 無教師動画もK=2の訪問枠に含め、分母0のgroupは更新せず、端数groupは実分母で処理。M=0の訪問・記録、epoch全体無教師の停止も整合 |
| 旧経路guard | schema・top-level s519・config.s519・context state keyの4種類による拒否と、既存evaluate／infer／checkpoint loaderからの接続を確認 |
| 持越し検査 | adapterのposition・tuple長・tensor検査、`requested.run_seed`のboolを除く整数検査を確認。§19.2・§23.2の対応として受入 |
| global RNG | 新規開始時にmodel構築・初期artifact読込み後にseedを設定し、resumeでは保存状態を最後に復元する方針と関数を確認。実呼出しの接続は4c |

### 25.2 非阻害の補足と担当

以下はS19-4a受入・4b着手を妨げない補足として引き継ぐ。

| 項目 | 対応内容 | 担当・確認時点 |
| --- | --- | --- |
| 教師なしwindowのゼロ損失 | `loss.window_loss_terms`の`flat.sum() * 0.0`は、各logitが有限でも総和がoverflowするとNaNになる。`(flat * 0.0).sum()`等、graphを保持しつつ総和のoverflowを避ける生成方法を推奨する | loss部品の補強としてS19-4全体監査までに反映し、4eで有限な大きいlogits・教師なしwindowのcaseを用意する |
| labelsのshape | flatten後の総要素数だけでなく、flatten前に`labels.shape == logits.shape[:2]`を確認することを推奨する。現状は誤った`[N,1]`等も要素数が同じなら通過する。既存collateの正常出力には影響しない | loss部品の補強としてS19-4全体監査までに反映し、4eでshape違反の負例を用意する |
| 正式学習入口への契約接続 | `train_epoch(use_checkpoint=False)`は比較検証用に残せるが、正式学習CLIではM-1を固定する。optimizer構築後／復元後の契約検査、新規開始時のmodel構築・初期artifact読込み後のRNG初期化を必ず接続する | 4cのCLI・保存／復元統合で接続し、4eの検証対象に含める |

### 25.3 確認範囲と次の作業

管理側でも`Stage5/stage5/s519/`全13ファイルと`model_factory.py`の**計14ファイルの構文確認**、`git diff --check`が成功した。CPU/GPU実行、勾配一致、旧経路の回帰検証、実artifact・private・checkpoint読取り、学習は実施していない。

実装チャットは本回答を管理書へ同期し、4b（validationの動画単位推論・確率mean集約、毎epochの点単位指標・window不一致・M層別、保存checkpointからの推論）の実装へ進んでよい。完了時は差分・仕様対応・残課題を報告して次段階の監査を受ける。今回の承認は実装・構文確認・静的確認までであり、S19-4全体の完了や実行検証の合格を意味しない。実行は既定のgate・承認に従い、internal_testの封印を継続する。

今回の管理側編集は本報告書のメタ情報・履歴・§25追記のみ。実装コードは変更していない。

## 26. S19-4bの実装結果（2026-10-23 JST）

§25の承認を受けて4bを実装した。**S19-4aの差分はまだコミットされていない（HEAD `42c168f`）。** 4aと4bを分けてコミットできるよう、下表に区分を示す。§25.2のloss補強2件は4aのファイル（`loss.py`）への変更である。

### 26.1 変更ファイル

| ファイル | 区分 | 段階 | 内容 |
| --- | --- | --- | --- |
| `Stage5/stage5/s519/loss.py` | 変更 | 4a（§25.2補強） | labels・`valid_mask`のshapeをflatten前に`logits.shape[:2]`と照合。教師なしwindowのゼロ損失を`(flat * 0.0).sum()`で作り、大きな有限logitsの総和overflowを避ける |
| `Stage5/stage5/s519/evaluation.py` | 新規 | 4b | `VideoPrediction`、`SplitPrediction`、`predict_video`、`predict_split`、`split_metrics`、`hard_metrics`、`window_disagreement` |
| `Stage5/stage5/s519/inference.py` | 新規 | 4b | `load_s519_checkpoint`、`saved_window`、`check_requested_window`、`check_dataset_window`、`model_for_inference`、`infer_split` |
| `Stage5/stage5/s519/errors.py` | 変更 | 4b | `aggregation_invalid`、`inference_window_mismatch`、`checkpoint_hash_mismatch` |
| `docs/stage5/FILES.md` | 追記 | 4b | S19-4bと§25.2補強の記載 |

4aの他のファイル（`trainer.py`、`model_factory.py`、`adapter.py`、`state.py`、`errors.py`の4a分）は§24のとおりで、今回は変更していない。`errors.py`は4aと4bの両方の追記を含む。

**計画からの変更**：§24.1で4bに置いた推論CLI`infer_stage5_s5_19.py`は、予測・評価記録の書出し形式（評価ディレクトリ、生成時来歴、§11.1〜11.2）と一体で作るため、4cへ移した。4bは推論のlibraryまでとする。

### 26.2 仕様との対応（静的確認）

| 仕様 | 実装 | 確認結果 |
| --- | --- | --- |
| 動画単位の推論（§6.1、I-5） | `predict_split`、`predict_video` | Datasetの全動画index順（固定、shuffleなし）に、eval mode・`no_grad`で`forward_video(use_checkpoint=False)`。C1/C2は動画の全windowのcontextを使う。M=0の動画は予測点がなく、空動画数に数える。終了時にmodelの学習状態を元へ戻す |
| 確率mean集約（§2、§6.2） | `_VideoAccumulator` | windowごとのsoftmax（float32）を元point（`point_indices`）へfloat64で加算し、票数で割ってfloat32に保存。labelは2列argmaxで同値はbackground（`np.argmax`の最初の最大）。単列の`p_femur>0.5`は使わない。票0の点、window内の重複index、範囲外index、window間でlabel・valid flagが違う点は`aggregation_invalid`で停止（`evaluate_stage5.predict_h5`・`ValidationAggregator`と同じ規則） |
| window不一致（§6.5、Q1条件2） | `_VideoAccumulator.add`、`window_disagreement` | 平均確率からは復元できないため、集約中に点ごとのwindow `p_femur`の最小・最大、window argmaxの陽性・陰性の有無を記録する。2window以上から予測された点だけを対象とし、単独予測点を0埋めしない。全点・GT陽性・GT陰性（教師有効点）別に、骨確率max−minの平均・中央値、陽性／陰性が混在する点の割合、動画別平均の平均・中央値、対象点数・動画数を、全体・M=1・M≥2の層別に出す |
| 点単位指標（§6.2） | `split_metrics`、`_video_metrics`、`hard_metrics` | supportは教師有効な元pointを1回ずつ、class weightなし、ignoreをbackgroundへ置換しない。pooled：非補間AP（同点scoreをまとめる）、AUROC、Recall@FPR 1/5/10%（全陰性の動作点を含む）、hard Dice・Precision・Recall。動画別：AP・Dice・P・R・TP・FP・FN、M・層。macro：動画別値の平均・中央値・定義件数・未定義件数（macro DiceをmacroP/Rから再計算しない）。TP0：GT陽性動画のうちTP=0の数と分母 |
| 未定義と失敗（§6.2） | `hard_metrics`、`threshold_free` | APはGT陽性なしで未定義、Precisionは予測陽性0、RecallはGT陽性0、Diceは両方空で未定義。未定義は`None`と理由、失敗（非有限・集約異常）は停止で、0で埋めない |
| validation loss | `predict_video`、`SplitPrediction.loss` | 学習と同じ`video_loss`の`ΣS/ΣZ`（曲線の記録用。backwardなし） |
| 保存checkpointからの推論（§7.2.4、V-INF-3） | `inference.py` | 記録されたhashがあれば先に照合し、`torch.load(weights_only=True)`。`build_model_from_checkpoint`で保存presetから再構築し全体をstrict load（experimental specは拒否）。window設定は保存された学習契約から取り、固定の16/8/tailであることを確認する。要求された設定・Datasetのwindowが違えば`inference_window_mismatch`で停止 |
| 領域診断（Q1） | 対象外 | frame存在・FP空間分類・P0幾何は、保持予測から4dの`diagnose-s519`で事後計算する |

### 26.3 構文確認

`python3 -m py_compile`を`Stage5/stage5/s519/`の全15ファイルに実行し、成功した（`__pycache__`は削除）。`git diff --check`も問題なし。torchを使う処理は実行していない。

### 26.4 後続への接続と残課題

| 項目 | 内容 | 担当 |
| --- | --- | --- |
| 検証 | 新しいC0の動画単位推論と既存`predict_frame_windows`・`predict_h5`の比較（window構成・点対応・票数の完全一致、確率・labelのL-a／L-b／L-c）。C1/C2 checkpointの推論とwindow不一致の停止。指標の手計算例（同点score、ignore、未定義、FPR動作点、2列argmaxの`[0.5,0.5]`等）と既存`ValidationAggregator`・評価器との一致。§25.2のloss補強の負例（大きな有限logitsの教師なしwindow、`[N,1]`のlabels） | V-INF-1・3・4・5（V1/V2）、V-INF-2（V3）。4eで用意 |
| checkpointの保存形式 | 推論は`weights_only=True`で読むため、4cのcheckpointにはtensor・数値・文字列・list・dictだけを入れる（Python・NumPyのRNG状態もlist等へ変換して保存する） | 4c |
| 推論CLI・評価記録の書出し | 評価ディレクトリ（`summary.json`、`h5_metrics.csv`、`window_metrics.csv`、NPZ、生成時来歴、coverage）、固定epochのsanity3推論、予測の保持と整理 | 4c |
| 正式学習入口（§25.2） | M-1の固定、optimizer構築後・復元後の契約検査、RNG初期化の接続 | 4c |

### 26.5 依頼

S19-4bの差分の静的監査をお願いしたい。4aの差分のコミット後、または4a・4bを区分してコミットした後に、監査結果を受けて4cへ進む。

## 27. 第10回管理回答：S19-4b静的監査・修正依頼（2026-10-23 JST）

§26、`evaluation.py`・`inference.py`、4aへのloss補強、関連する既存Dataset・評価器・Policyを確認した。**確率mean集約とcheckpoint読込みの基本経路は整合するが、毎epochの評価出力に不足がある。S19-4b受入とS19-4c着手は、以下のR1〜R3の修正確認まで保留する。**

### 27.1 修正依頼

| ID | 対象・確認結果 | 対応依頼 |
| --- | --- | --- |
| S19-4b-R1 | `evaluation._video_metrics`／`split_metrics`：Recall@FPR1/5/10はpooledのみで、動画別値とmacro・中央値・定義／未定義件数がない。Policy §6.2の集計契約に不足 | 動画別にもRecall・実FPR・threshold・未定義理由を記録し、各FPR水準の動画間集計を追加する。単一class・教師有効点0の動画を0埋めせず、理由付き未定義として数える |
| S19-4b-R2 | `evaluation.window_disagreement`／`_disagreement`：全体集計はあるが各動画の内訳がない。`video_spread_median`は「動画別平均の中央値」であり、Policy §6.5の各動画の平均・中央値・対象点数を代替しない | 動画IDごとに全点／GT陽性／GT陰性の対象点数、spread平均・中央値、陽陰性混在率を返す。対象点0では理由付き未定義を保持する。全体集計と動画別内訳を区別し、毎epochの記録へ渡せるようにする |
| S19-4b-R3 | `evaluation.split_metrics`：点単位指標の`strata`はM1／M2plusの動画数のみであり、層別の評価値はwindow不一致にしかない | 採用済みの毎epoch評価計画に沿い、M=1／M≥2それぞれの点単位指標、評価対象数、定義／未定義件数を追加する。空の層は理由付き未定義とし、全体の失敗と区別する |

4eでは、動画別とpooledが異なる手計算例、動画別平均の中央値と各動画の中央値を区別できる例、対象点0、M=1のみ／M≥2のみの例を用意する。指標の出力仕様・報告書・管理書を実装と揃える。今回の依頼は実行検証を前倒しする許可ではない。

### 27.2 確認済み事項と非阻害の補足

- float32 softmax→float64加算・平均→float32保存、2列argmaxによる二値化を確認した。
- 重複index・範囲外index・票0・window間の教師不一致の停止、eval／no_grad、終了時の学習状態復元を確認した。
- 保存presetからの再構築・strict load、保存window設定との照合を確認した。
- §25.2のゼロ損失生成とlabels／valid_maskのflatten前shape検査は反映済みであり、対応を受け入れる。実行による負例確認は4e以降。
- 推論CLIを保存・来歴と一体化するため4cへ移す計画変更は妥当。4bの完了範囲は推論libraryまでとし、CLIは4cの残務として保持する。

非阻害の補足：`inference.check_dataset_window`は比較前に`int()`・`bool()`へ変換するため、例えば16.9を16として扱う。通常のDatasetでは型が確定しているが、契約検査としては変換前の型・値を確認することを推奨する。

### 27.3 検証範囲・コミットと次の対応

管理側でも`Stage5/stage5/s519/`全15ファイルの構文確認と`git diff --check`が成功した。CPU/GPU実行、数値parity、既存経路の回帰検証、実artifact・private・checkpoint読取り、学習は実施していない。

4aと4bの変更は分割してコミットしてよい。4aは受入済みの学習中核・旧経路guard・持越し検査・loss補強、4bは評価・推論libraryと対応するエラー定義を対象とする。現行の文書更新は4b側にまとめ、4a受入と4b修正待ちの区別を本書に保持する。**4bのコミットは作業記録であり、受入・4c着手の承認ではない。**

実装チャットはR1〜R3の対応を追記して再監査を依頼し、管理書を修正対応待ちへ同期すること。internal_testの封印を継続する。今回の管理側編集は本報告書のみで、実装コードは変更していない。

## 28. S19-4b監査（§27）への対応（2026-10-23 JST）

4a・4bの分割コミット（`e4e2864`、`af10165`）を確認した。§27では**S19-4b受入とS19-4c着手がR1〜R3の修正確認まで保留**とされているため、今回はR1〜R3と非阻害の補足に対応し、4cには着手していない。変更は`Stage5/stage5/s519/evaluation.py`（指標部分の再構成）と`inference.py`だけで、集約・推論の経路は変えていない。

### 28.1 対応箇所

| ID | 対応 | 箇所 |
| --- | --- | --- |
| S19-4b-R1 | 各動画にRecall@FPR 1/5/10%を追加した。各水準の値・実FPR・threshold・動作点（観測thresholdか全陰性か）、または理由付きの未定義（陽性なし・陰性なし・教師有効点なし）を記録する。動画間集計として、各水準のmacro（平均・中央値・定義件数・未定義件数・未定義理由の内訳）を追加した。未定義の動画は0埋めせず件数に数える | `_recall_at_fpr`、`_video_metrics`、`point_metrics`の`macro.recall_at_fpr`、`_macro`（理由の内訳を追加） |
| S19-4b-R2 | 各動画の結果に`window_disagreement`を追加し、全点・GT陽性・GT陰性ごとに対象点数、spreadの平均・中央値、陽陰性混在率を返す。2window以上の点がなければ値を`None`とし、理由`no_point_with_two_or_more_votes`を付ける。split全体の集計（全点の平均・中央値・混在率、層別）は`window_disagreement`として別に残し、動画別内訳と区別した。全体集計で従来`video_spread_median`としていた量は「動画別spread平均の中央値」であることが分かるよう`video_spread_mean_median`へ改名し（平均も`video_spread_mean_mean`）、各動画の中央値は動画別内訳に置く | `video_disagreement`、`_disagreement_values`、`_disagreement`、`window_disagreement`、`_video_metrics` |
| S19-4b-R3 | `split_metrics`の出力を`overall`（全動画）と`strata`（`M1`・`M2plus`）に分けた。各層はoverallと同じ点単位指標（pooledのAP・AUROC・Recall@FPR・Dice/P/R、macroのAP・Recall@FPR・Dice・P・R、TP0、動画数）を持つ。動画のない層は`empty_stratum`、教師有効点のない層は`no_supervised_point`の理由付き未定義とし、split全体の失敗（停止）とは区別する | `point_metrics`、`split_metrics` |
| 非阻害補足（§27.2） | `check_dataset_window`は、window幅・strideがbool以外のint、tailがboolであることを、値の比較の前に確認する。`16.9`や`True`を整数として扱わない | `inference.check_dataset_window` |

### 28.2 `split_metrics`の出力（現行）

| key | 内容 |
| --- | --- |
| `overall` | 全予測動画の`pooled`（points、positive、AP、AUROC、Recall@FPR、TP・FP・FN・TN、Dice・P・R）、`macro`（AP、Recall@FPRの各水準、Dice、P、R）、`tp0`、`videos` |
| `strata.M1`／`strata.M2plus` | 同じ構成。空・教師なしの層は`videos`と`undefined_reason` |
| `window_disagreement` | split全体と層別の集計（全点・GT陽性・GT陰性） |
| `per_video` | 各動画のAP、Recall@FPR、TP・FP・FN・TN、Dice・P・R、TP0、M・層、window不一致内訳 |
| `videos`・`empty_videos`・`windows`・`loss`・`seconds` | 件数、validation loss（ΣS/ΣZ）、所要時間 |

### 28.3 構文確認

`python3 -m py_compile`を`Stage5/stage5/s519/`の全15ファイルに実行し、成功した（`__pycache__`は削除）。`git diff --check`も問題なし。torchを使う処理は実行していない。

### 28.4 4eでの検証caseへの接続

§27.1の指定どおり、次の手計算例をV-INF-4のfixtureに含める：動画別とpooledでAP・Recall@FPRが異なる例、動画別spread平均の中央値と各動画のspread中央値が異なる例、2window以上の点が0の動画、陽性のみ・陰性のみの動画（Recall@FPRの未定義理由）、M=1のみ・M≥2のみのsplit（片方の層が`empty_stratum`）、教師有効点のない層。あわせてDatasetのwindow設定の型違反（`16.9`、`True`）をV-INF-3の負例に含める。

### 28.5 依頼

§28の再監査をお願いしたい。S19-4bの受入と4cの着手判断を受けてから4cへ進む。

## 29. 第11回管理回答：S19-4b再監査・受入と4c着手承認（2026-10-23 JST）

§28、修正された`evaluation.py`・`inference.py`と関連文書を再監査した。**R1〜R3および非阻害補足への対応を確認し、S19-4bをコード実装・静的監査の範囲で受け入れる。** 移行を妨げる問題は見つからなかった。

### 29.1 再監査結果

| 項目 | 確認結果・判断 |
| --- | --- |
| R1：動画別Recall@FPR | 各水準のRecall・実FPR・threshold・動作点／未定義理由と、macro・中央値・定義／未定義件数・理由内訳を追加。対応受入 |
| R2：動画別window不一致 | 各動画の全点／GT陽性／GT陰性別に、spread平均・中央値・対象点数・混在率を追加。対象点0の未定義理由、全体集計との区別、動画別平均を集約するkeyの改名も確認。対応受入 |
| R3：M層別評価 | M1／M2plusに点単位指標・macro・TP0を追加。動画なし／教師有効点なしの層は理由付き未定義として全体の失敗と区別。対応受入 |
| window設定の型検査 | Dataset設定の暗黙変換を除去し、値比較前に整数・boolを検査する対応を確認。非阻害補足への対応受入 |

管理側でも全15ファイルの構文確認と`git diff --check`が成功した。CPU/GPU実行、指標の手計算例との照合、数値parity、既存経路の回帰検証、実artifact・private・checkpoint読取り、学習は実施していない。§28.4のfixtureは4eで用意し、既定のgateに従って検証する。

### 29.2 後続への出力契約の引継ぎ

4cの記録処理・4dの比較器は、§28.2の現行出力形式を使用する。全体指標は`overall.pooled`・`overall.macro`・`overall.tp0`に置かれ、旧形式のtop-level `pooled`等は参照しない。

`strata.M1`／`strata.M2plus`が空または教師有効点なしの場合は、`videos`と`undefined_reason`を持ち、`pooled`・`macro`・`tp0`は存在しない。この分岐を明示的に処理し、欠損エラーや0への置換にしない。各動画のwindow不一致と、動画別spread平均をさらに集約した値を混同せず保存する。4eでは記録・読戻しを含め、未定義理由と件数が保持されることを確認する。

### 29.3 次の着手範囲

本回答に合わせて管理書を同期した。**今回の修正コミット成功と作業ツリーがcleanであることを実装チャットが確認した後、S19-4cへ着手してよい。** 範囲は、§24.1・§26.4で予定したepoch checkpoint・epoch完了manifest・予測保持／整理・補助best・resume復元順／epoch照合・run台帳・来歴／資源計測・学習CLI／launcher、および4bから移した推論CLIと評価記録の書出しの実装・構文確認・静的確認とする。

既存の残課題と正式学習入口のM-1・optimizer検査・RNG契約を接続し、完了時に仕様対応と差分を報告して監査を受ける。S19-4全体の受入、CPU/GPU検証、実artifact・private読取り、正式学習の承認は追加しない。internal_testは封印を継続する。今回の管理側変更は文書のみであり、実装コードは変更していない。

## 30. S19-4cの実装結果（2026-10-23 JST）

§29を確認し、コミット`1643a45`と作業ツリーがcleanであることを確かめてから着手した。§29.2の出力契約（全体指標は`overall.*`、空・教師なしの層は`videos`と`undefined_reason`だけ）に従って記録処理を書いた。

### 30.1 変更ファイル

| ファイル | 区分 | 内容 |
| --- | --- | --- |
| `Stage5/stage5/s519/runtime.py` | 新規 | RNG状態の取得・復元（`weights_only=True`で読める形）、資源snapshotとepoch境界の閾値判定、コード・runtimeの来歴 |
| `Stage5/stage5/s519/records.py` | 新規 | 評価ディレクトリの書出し（`write_evaluation_directory`）、`video_name_of`、`RunIdentity`、`SplitInput` |
| `Stage5/stage5/s519/run_state.py` | 新規 | run directory、checkpointの内容と保存、epoch完了manifest、`verify_run`、予測整理（`prune_provisional_best`）、補助best、epoch照合、`resume_run` |
| `Stage5/train_stage5_s5_19.py` | 新規 | 学習CLI（1論理run） |
| `Stage5/train_stage5_s5_19.sh` | 新規 | launcher（入力固定、既定dry_run、`CONFIRM=1`、`env -i`） |
| `Stage5/infer_stage5_s5_19.py` | 新規 | 推論CLI（4bから移動） |
| `Stage5/stage5/s519/evaluation.py` | 変更（4b受入済み） | 各動画にwindow単位の混同行列行（`window_rows`）を追加。集約・指標は不変 |
| `Stage5/stage5/s519/video_data.py` | 変更 | `make_s519_dataset`（固定の入力契約でDatasetを作る） |
| `Stage5/stage5/s519/errors.py` | 変更 | 記録・resume・資源のエラーコード |
| `docs/stage5/FILES.md` | 追記 | S19-4cの記載 |

既存の`train_stage5.py`・`evaluate_stage5.py`・`infer_stage5.py`・launcherは変更していない。

### 30.2 仕様との対応（静的確認）

| 仕様 | 実装 | 確認結果 |
| --- | --- | --- |
| 学習CLIの入力（§7.2.1、§25.2） | `train_stage5_s5_19.parse_args`、`main` | 受け付けるのはpreset、seed（42/100/200）、new/resume、停止epoch（1〜20）、入力list・manifest pin・初期artifactのpath、出力root、表示の冗長さだけ。上書き用のflagはない。`train_epoch(use_checkpoint=True)`を固定し、M-1を変えられない |
| 入力の契約（Step 0封印） | `_inputs` | H5を開く前に、split manifestのpin解決、新規学習の可否、train/val/sanityの各pathの封印照合、train_core・validationのrole（完全なidentity hash）、Step 0 sanity listのhashとtrain_core内3動画を確認する。基準index順のfingerprintは`roles.list_identities`の順序付きhash |
| 新規開始（§3.6、§7.2.4、§20.4） | `main`（new） | presetを構築→初期artifactの厳密load→`seed_global_rng`→deviceへ→AdamW構築→`check_optimizer`。run directoryが空でなければ停止 |
| resume（§7.2.5、§17.2） | `run_state.resume_run` | 全完了epochを`verify_run`で照合→最新manifestのhashと一致するcheckpointを`weights_only=True`で読む→構造hash・学習契約を別々に照合→変更可能設定（出力先・表示）以外の変更を拒否→epoch照合（checkpointのepoch＝完了epoch＝`epoch_record.epoch`＝manifestのepoch＝履歴の最後、履歴長＝完了epoch、`next_epoch`＝完了＋1を記録とsamplerの両方で）→model全体strict load→optimizer構築と`load_state_dict`の後に`check_optimizer`→counter・履歴・best→samplerの復元と`verify_epoch_record`→最後にRNG。他epochの正しいrecordへの差替えはepoch照合で停止する |
| checkpointの内容（§7.2.5） | `checkpoint_payload`、`s519_epoch_record` | 既存key（`model`・`optimizer`・`config`・`epoch`・`train_metrics`・`val_metrics`・`best_score`）に、`schema`と`s519`（要求・有効構造・hash・parameter数・学習契約・初期state hash・初期artifact記録・コード/runtime、`epoch_complete`、完了epoch・次epoch・attempt、累計counter、sampler状態、epoch_record、履歴、best、RNG）を加える。`config.s519`も入れ、旧経路guardの識別子を全部持つ。中身はtensor・数値・文字列・list・dict・Noneだけで、`weights_only=True`で読める |
| epoch完了manifest（R2-2、§11.2） | `write_epoch_manifest`、`verify_run` | 書出し順はcheckpoint→metrics→（評価ディレクトリ：成果物→coverage→評価来歴）→全fileの再hashと照合→manifestを最後に公開→pointer更新。manifestはrun識別（論理run ID、preset、seed、構造・学習契約hash、`split_manifest_sha256`）、前epochのmanifestのhash、file一覧（`permanent`／`prunable`）、checkpointのhash、評価の扱い、validation APを持つ。評価来歴はepoch完了manifestを参照しない。manifest・checkpoint・評価記録は上書きしない（既存なら停止） |
| 予測の保持と整理（§7.4.3、§12.2-2） | `main`、`prune_provisional_best`、`verify_run` | 毎epochの予測はメモリ上で評価し、固定epoch5/10/20か新しい暫定bestのときだけ評価ディレクトリを書く。固定epochのfileは`permanent`、固定epoch以外の暫定bestは`prunable`。新bestのmanifest公開とpointer移動の後に、旧暫定bestが固定epochでなければ、その評価ディレクトリだけを削除する。削除前に、全fileがmanifestのhashと一致し、ディレクトリにmanifest外のfileがないことを確認し、削除するfileとhash・理由・後継epochとそのmanifest hashを`retention.jsonl`へ書いて同期してから消す。監査・resumeでは、`prunable`のfileが存在してhash一致するか、`retention.jsonl`に同じhashで記録されていれば正常、どちらでもなければ`run_record_broken`。過去のmanifestは書き換えない。checkpoint・metrics・固定epochの予測は削除しない |
| 補助best（§6.3、R2-1） | `update_best`、`select_aux_best` | 学習中は有限なpooled APが過去最大を真に上回ったときだけ更新する（同値は早いepochを維持）。epoch20の後、全20epochの有限APを要求して最大・同値は最早で選び、実行中のbestと一致しなければ停止する。`aux_best.json`に、epoch・AP・manifest hash、ラベル（`…_eNN_best`）、固定epochとの別名か否か、読むべき評価ラベル（固定epochならその固定ラベル）を記録する。欠測・非有限時はloss等へfallbackせず`undetermined` |
| 評価ディレクトリ（Q1、§11.1） | `records.write_evaluation_directory` | `summary.json`・`h5_metrics.csv`・`window_metrics.csv`・`predictions/<split>/<video>.npz`（`point_indices`＝`arange(N)`、`prob_femur`、`pred_label`、`vote_count`）をevaluate_stage5と同じ構成で書く。収録集合は固定epochで`validation+train_sanity`、それ以外の暫定bestで`validation`。ラベルは固定epochが`<preset>_s<seed>_eNN`、暫定bestが`…_eNN_best`。生成時coverage（動画identityはprivate）と、S5-19の評価来歴（論理run・attempt・preset・seed・構造/学習契約hash、`split_manifest_sha256`、role、window、成果物・予測NPZ・coverageのhash、git）を書く |
| sanity3（Q1、§12.1） | `main` | 固定epochだけsanity3を推論して別表に保持し、validationの採否集計に混ぜない。暫定bestのためには推論しない |
| 台帳（E6-5） | `RunDirectory.event`、`run.json` | `run.json`にrunの識別と変更可能設定、`ledger.jsonl`へattemptの開始（mode、次epoch、停止epoch、resume元、構造・契約hash、git）、epochの完了（manifest hash、AP、新best、学習・validation・保存の時間区分、資源snapshot、資源による停止理由）、attemptの終了（completed／stopped_at_epoch_boundary／held_for_resources／technical_failure）を追記する。attempt IDは開始回数から`a001`…。論理run IDは予定CSVと同じ`s519_<preset>_seed<seed>` |
| 失敗とattempt（§7.5.3） | `main`、`RunDirectory.set_aside_incomplete` | 例外（OOM・非有限・記録の異常を含む）はprivateな停止記録とledgerに残して再送出し、続行しない。manifestのないepoch directoryは次のattemptが`…incomplete_before_<attempt>`へ移して保持し、そのepochを最初からやり直す。epoch途中からの再開はない |
| 資源（§7.4.3） | `runtime.resource_snapshot`、`check_resources` | epochごとにprocess RSS、system available／total RAM、GPUのpeak reserved・allocated（epoch開始時にreset）とdeviceのfree／total、diskのfree／totalを記録する。epoch境界で、RAM available／total＜0.20、またはdisk free＜1.25×（そのepochの保存量×残りepoch数）なら、そのepochの完了後に`held_for_resources`で止める（完了epochからresume可能）。設定は自動変更しない |
| 推論CLI（§26.1の移動分） | `infer_stage5_s5_19.py` | runの全完了epochを照合したうえで、指定epochのcheckpointとhashをmanifestから取り、保存presetで再構築・全体strict load・保存windowで推論し、新しい評価ディレクトリへ書く。入力は封印・roleを先に照合する。通常の経路（学習中に保持した予測）では使わず、別途承認された再推論だけに使う |
| 旧経路との分離 | — | 既存CLIは変更していない。S5-19のcheckpointは旧loaderのguard（4a）で拒否される |

### 30.3 §11.2からの変更点（2件）

1. **書出し順**：§11.2では「評価成果物→checkpoint」としたが、実装はcheckpoint→評価成果物の順にした。予測はメモリ上にあり、評価来歴がcheckpointのhashを持つためである。hashの参照は一方向のまま（成果物はcheckpointを参照せず、評価来歴が両方を参照し、epoch完了manifestが全fileを参照する）で、循環は生じない。
2. **暫定bestのラベル**：固定epoch以外の暫定bestは、評価ディレクトリの作成時から`…_eNN_best`のラベルにした（§11.1の表どおり、後から名前を変えないため）。固定epochと一致するbestは別ディレクトリを作らず、`aux_best.json`で固定ラベルを参照する。

### 30.4 判断依頼

**Q4c-1：teacher v7の入力preflightの扱い**

- 背景：S5-18では`train_stage5.sh`の中のinline Pythonが、学習前にteacher v7の内容（`contour_teacher_schema`、label source、件数等）を固定の期待値ファイルと照合していた。S5-19の学習CLIはsplit manifest・封印・role（identity hash）を照合するが、この内容照合は持たない。既存の照合処理はS5-18のlauncher環境と一体で、そのまま呼び出すと`RUN_PROFILE=s5_18`等の環境が必要になる。
- 推奨案：照合処理を共通の関数として切り出すのではなく、S5-19用の`input_check`（読取り専用）として、同じ期待値ファイルと同じ照合規則をS5-19 launcherから実行する小さなscriptを4eで追加し、正式初期9epochの前提条件にする。既存`train_stage5.sh`は変更しない。
- 代替：S5-18の`run_stage5_s5_18_arm.sh MODE=input_check`の結果（同じtrain_core・validation・teacher）を前提として流用する（新しいscriptは作らないが、S5-19の入力で再確認したことにはならない）。

### 30.5 構文確認

`python3 -m py_compile`を`Stage5/stage5/s519/`の全18ファイル、`train_stage5_s5_19.py`、`infer_stage5_s5_19.py`、`stage5/models/model_factory.py`に実行し、成功した。`bash -n train_stage5_s5_19.sh`も成功。`git diff --check`と、未追跡の新規fileの行末空白・末尾空行も問題なし。torchを使う処理、launcherの実行は行っていない。生成した`__pycache__`は削除した（その際、`Stage5/`直下に以前からあった未追跡のbytecode cacheも削除した。Gitの管理外で、実行時に再生成される）。

### 30.6 後続への接続と残課題

| 項目 | 内容 | 担当 |
| --- | --- | --- |
| 検証 | 新規開始・resume・中断後の継続（CPU stubで数epochの完全一致）、resumeの拒否（構造・契約・optimizer設定・epoch境界外・epoch差替え・`num_workers`、変更可能設定だけの許可）、manifestの連鎖・改変検出、予測整理の記録と監査（正常な整理／記録なしの欠損／hash違い）、checkpointの`weights_only=True`読込み、来歴の記録、資源閾値による停止、推論CLIのwindow照合 | V-SR-1・3、V-PROV-1、V-STOP-1、V-INF-3（V1）、V-SR-2（V2）。4e |
| 幾何の事後診断 | `diagnose-s519`（§11.1の入力契約、固定epochラベルの別名拒否）と共有schema | 4d |
| 比較・採否 | `aux_best.json`・各epochの`metrics.json`・評価来歴を入力とする比較CLI（A-CMP、§12.2-1の2c・2d） | 4d |
| teacher v7の入力preflight | Q4c-1の回答による | 4e（推奨案の場合） |
| 実データでの保存量・時間 | epochごとのsnapshotとledgerに記録される。初期9epochで確認 | S19-9 |

### 30.7 依頼

S19-4cの差分の静的監査と、Q4c-1の判断をお願いしたい。監査結果を受けて4dへ進む。

## 31. 第12回管理回答：S19-4c静的監査・修正依頼とQ4c-1回答（2026-10-23 JST）

§30、保存・来歴・runtime・学習／推論CLI・launcherと関連実装を監査した。保存・復元の基本順序は整っているが、異常終了からの復旧と記録検証等に不足がある。**S19-4cの受入およびS19-4d着手は、以下の修正確認まで保留する。**

### 31.1 修正依頼

| ID | 対象・確認結果・影響 | 対応依頼 |
| --- | --- | --- |
| S19-4c-R1 | `records.write_evaluation_directory`は予測動画indexと入力list全体の完全一致を要求する。一方、`predict_split`はM=0動画を予測listから除くため、空動画を含む集合は保存時に停止する | 空動画のidentity・indexを明示的に保持し、予測対象と空動画を合わせて全入力の訪問を検証する。欠落とM=0を区別し、coverageと評価記録にもその区別を保持する |
| S19-4c-R2 | 学習CLIではepoch1完了前の失敗後、`new`は既存runを拒否し、`resume`は完了epochなしで拒否する。またepoch20のmanifest公開後に`aux_best.json`作成等で失敗すると、次epoch=21の検査で再開できない | 完了epochなしの技術再試行と、最終epoch後の確定処理の再実行を定義する。失敗記録を保持し、新しいattemptとして復旧する。完了epochを再学習せず、manifest公開後の確定処理を再実行できるようにする |
| S19-4c-R3 | `run_state.verify_run`は整理記録のfile名・hashだけを用い、理由・後継epoch・後継manifest hashを照合しない。不正な整理記録でも予測欠損を正常と扱い得る | 正式な後継bestへの移行、後継manifestとの一致、整理対象範囲を照合する。現在必要なbest予測の欠損を整理済みとして通さない。固定epochの保護は維持する |
| S19-4c-R4 | `runtime.runtime_record`と`init.initial_state_hashes`が`torch.__version__`をそのままcheckpointへ入れる。torch版によっては`TorchVersion`型であり、`weights_only=True`で読める組込み型だけという契約を保証できない | `str(torch.__version__)`へ正規化する。checkpoint全体の保存→`weights_only=True`読込みを4eの必須caseにし、runtime・初期hash・RNG等を含む実際のpayloadで確認する。今回、対象runtimeでの読込み失敗を実測したという意味ではない |
| S19-4c-R5 | 残りdisk必要量を「今回のepoch保存量×残りepoch数」で見積もる。予測を保存しないepochでは、将来の固定epoch・sanity3・best更新時の同時保持量を過小評価する | checkpoint、固定予測、暫定bestの新旧同時保持、一時保存等を分け、Policy §7.4.3の残り必要量へ接続する。既保存分と残り分を区別し、実測値・未確定の仮定と見積りの対象範囲を記録する |
| S19-4c-R6 | `records.write_evaluation_directory`は推論CLIから呼ばれてもcoverage・評価来歴のproducerを`train_stage5_s5_19`と記録する。再推論成果物を学習時生成と区別できない | producer・生成方式を呼出し元から渡し、学習時保持と承認された再推論を明確に区別する。coverageと評価来歴の両方へ整合して反映する |

4eの検証には、M=0と欠落の区別、epoch1完了前の失敗、epoch20のmanifest公開後の確定処理失敗、整理記録の後継epoch／hash／理由の不正、現在bestの不正欠損、全payloadのweights-only読戻し、非保存epochを挟むdisk見積り、学習と再推論の生成元の区別を含める。今回の修正依頼によって検証実行を前倒ししない。

### 31.2 追加補足

- `runtime.source_hashes()`に、新しい学習CLI・推論CLI・launcherを追加することを推奨する。実行経路の来歴として、package内だけでなく入口のsourceも記録する。
- 推論CLIの`--with_sanity`時は、`--sanity_list`の必須確認を`read_path_list(args.sanity_list)`より前に行い、意図した引数エラーで停止させる。

### 31.3 Q4c-1：teacher v7入力preflight

**S5-19専用の読取り専用`input_check`を4eで追加する推奨案を条件付きで採用する。** S5-18の既存launcherは変更せず、過去のS5-18の検査結果だけでS5-19入力を検査済みとは扱わない。

条件は次のとおり。

1. 封印・roleを確認した後、実際のS5-19入力を、既存と同じ期待値ファイル・照合規則で検査する。期待値の再生成や更新を検査成功の代用にしない。
2. 入力・期待値・検査コードのhashと結果を記録する。
3. 正式学習入口で検査成功と対象の一致を確認し、古い結果や別入力の結果を流用しない。
4. 検査の実行自体は既定の実データ読取り承認に従う。今回の判断は実装方針の採用であり、H5読取りや学習開始の追加承認ではない。

### 31.4 計画変更と確認範囲

§30.3のcheckpointを評価成果物より先に保存する変更、および暫定bestを作成時から`…_eNN_best`とするラベル方式は、一方向のhash参照・固定epochとの別名関係を維持しており妥当と判断する。

管理側でも、`stage5/s519/`全18ファイルと学習CLI・推論CLI・`model_factory.py`の**計21ファイルのPython構文確認**、launcherの`bash -n`、`git diff --check`が成功した。torch処理・launcherの実行、CPU/GPU合成検証、実artifact・private・checkpoint読取り、学習は行っていない。

実装チャットはR1〜R6と補足の対応、Q4c-1の検証・正式入口への接続計画を報告し、管理書へ現行状態を同期して再監査を依頼すること。4dへの着手は修正確認後に判断する。internal_testは封印を継続する。今回の管理側編集は本報告書のメタ情報・履歴・§31のみで、実装コードは変更していない。

## 32. S19-4c監査（§31）への対応（2026-10-23 JST）

§31の修正依頼R1〜R6と補足2件に対応し、Q4c-1の接続計画を記した。S19-4dには着手していない。なお、§30の時点で変更した`evaluation.py`（window単位の混同行列行）、`FILES.md`、管理書はコミット`5e92830`に含まれていることを確認した。今回の差分は、その後の変更と、4cの未コミットの新規fileである。

### 32.1 対応箇所

| ID | 対応 | 箇所 |
| --- | --- | --- |
| S19-4c-R1 | `SplitPrediction`に、訪問したM=0動画のindex（`empty_h5_indices`）を追加した。評価記録の書出しでは、予測動画と空動画が重複なく合わせて入力listの全動画になることを要求し、どちらにもない動画（欠落）は`record_invalid`で停止する。空動画はNPZを作らず、`h5_metrics.csv`の新しい列`video_status`（`predicted`／`empty_no_window`）を持つ行で表す。split別の件数（list・予測・空）と空動画名を`summary.json`の`s519.videos`と評価来歴の`videos`に記録し、coverageには空動画を含む全訪問動画のidentityを入れる | `evaluation.predict_split`、`records.write_evaluation_directory`、`_empty_row` |
| S19-4c-R2 | `--mode resume`の判断を3つに分けた。(1) 完了epochがない（epoch1完了前に失敗した）runは、`run.json`の識別と変更可能設定を照合したうえで、同じ初期artifact・seedから新しいattemptとして開始し直す（mode `restart_before_first_epoch`）。初期state hash・初期artifact記録・parameter数・要求記録が最初のattemptと一致しなければ停止する。(2) epoch20まで完了して`aux_best.json`がないrunは、学習せずに確定処理だけを新しいattemptで行う（mode `finalize_only`。最終checkpointのepoch照合を経て履歴とbestを読む）。完了済みなら停止する。(3) それ以外は従来の`resume_run`。いずれも先行attemptの停止記録・ledger・未完了epoch directoryは保持し、完了epochを学習し直さない。確定処理は`_finalize`にまとめ、通常完了と(2)で同じ処理を使う | `train_stage5_s5_19.main`、`_finalize`、`run_state.read_completed_run` |
| S19-4c-R3 | epoch完了manifestに`best_update`（そのepochで暫定bestが更新されたか）を追加し、監査で各epochのAP列から再計算して一致を確認する。整理記録は次をすべて満たすときだけ有効とする：理由が`superseded_provisional_best`、対象epochが固定epochでなくbest更新epoch、後継epochがそれより後の完了epochでbest更新epoch、記録の後継manifest hashがそのmanifestの実hashと一致、後継のAPが対象より真に大きい、記録したfile一覧が対象manifestの`prunable`と完全一致、同じepochの記録が重複しない。現在のbest（最後のbest更新epoch）の整理記録があれば停止し、その予測が欠損していれば整理済みとしては通さない。`prunable`を持てるのは固定epoch以外のbest更新epochだけであることを、manifestの書出し時にも確認する | `run_state._check_retention`、`verify_run`、`write_epoch_manifest` |
| S19-4c-R4 | `torch.__version__`等を`str`（cuDNN版は`int`、GPU名は`str`）へ正規化した。さらに、checkpointの保存前に、payload全体の値が組込みの`dict`・`list`・`tuple`・`str`・`int`・`float`・`bool`・`None`とtensorだけ（型は厳密に一致。`str`の派生型の`TorchVersion`やNumPyのscalarは拒否、dictのkeyはstrかint）であることを検査し、違反は保存前に`record_invalid`で停止する。保存→`weights_only=True`読込みの実payloadでの確認は4eの必須caseとする | `runtime.runtime_record`、`init.initial_state_hashes`、`runtime.check_weights_only_payload`、`run_state.save_checkpoint` |
| S19-4c-R5 | 残りdisk必要量を成分別に見積もる：残りepoch数×（checkpoint＋metrics）、残りの固定epoch数×固定epochの評価（validation＋sanity3）、暫定bestの新旧が同時に存在する分として検証のみの評価2個分、保存中の一時checkpoint1個分。各sizeはこのrunで観測した値を使い、未観測のものは仮定を明記する（例：固定epochの評価が未観測なら、検証のみの評価×(1＋3/18)）。既保存量（run directoryの総量）と残り量を分け、成分・観測値・仮定をepochごとのledgerに記録する。判定は従来どおり、disk free＜1.25×残り必要量で停止 | `run_state.estimate_remaining_bytes`、`run_size_bytes`、`train_stage5_s5_19.main` |
| S19-4c-R6 | `write_evaluation_directory`に必須の`generation`（`training_retained`＝学習中に保持、`approved_reinference`＝承認された再推論）を追加し、producer（`train_stage5_s5_19`／`infer_stage5_s5_19`）をそれから決める。coverageにはproducer、`summary.json`の`s519`にはgeneration、評価来歴にはproducerとgenerationの両方を記録する（2026-10-23訂正：提出時は「coverage・評価来歴・summaryに同じ値」と記載したが、実装のkey配置はこのとおり。§33.1による）。学習CLIと推論CLIがそれぞれの値を渡す | `records.GENERATIONS`、`write_evaluation_directory`、両CLI |
| 補足1（§31.2） | 来歴の`source_sha256`に`train_stage5_s5_19.py`・`train_stage5_s5_19.sh`・`infer_stage5_s5_19.py`を追加 | `runtime.SOURCE_FILES` |
| 補足2（§31.2） | 推論CLIで、`--with_sanity`のときの`--sanity_list`必須の確認を、listを読む前に行う | `infer_stage5_s5_19.main` |

追加・変更したerror code：なし（既存の`record_invalid`、`run_record_broken`、`run_identity_mismatch`、`config_invalid`等を使用）。

### 32.2 Q4c-1：teacher v7入力preflightの接続計画（4eで実装）

§31.3の条件付き採用に従い、次の形で4eに実装する。

| 項目 | 内容 |
| --- | --- |
| script | `checks/real_h5/check_stage5_s5_19_inputs.py`（＋`.sh`）。読取り専用。split manifestのpin・封印・role（train_core・validation・Step 0 sanity3）を先に確認してから、実際のS5-19入力H5を、S5-18と同じ期待値ファイル（`teacher_preflight_expected_162.json`）・同じ照合規則で検査する。照合規則は`train_stage5.sh`内のinline処理と同じ項目・同じ判定にし、期待値の再生成・更新はしない |
| 記録 | private JSON：入力list file・期待値fileのSHA-256、各role集合のidentity hash、検査script自身のsource SHA-256、照合項目ごとの結果・件数、全体の合否、実行時刻・git |
| 正式入口への接続 | 学習CLIに必須引数`--input_check_record`を追加し、新規開始・再開始・resumeの前に、(1) 合否がpass、(2) 記録された入力list・期待値fileのhashが今回の入力と一致、(3) 記録された検査scriptのsource hashが現在のscriptと一致することを確認する。不一致・失敗・記録なしは停止する。確認結果と記録のhashをledgerのattempt開始に残す |
| 実行 | 検査の実行は実データ読取りであり、既定の承認に従う。正式初期9epochの前提条件とする |

### 32.3 構文確認

`python3 -m py_compile`を`Stage5/stage5/s519/`の全18ファイル、`train_stage5_s5_19.py`、`infer_stage5_s5_19.py`に実行し成功、`bash -n train_stage5_s5_19.sh`も成功した。`git diff --check`と新規fileの行末空白も問題なし。torchの処理、launcherの実行は行っていない（生成した`__pycache__`は削除）。

### 32.4 4eで用意する検証case（§31.1の指定と対応）

M=0動画を含む集合の書出しと欠落の区別、epoch1完了前の失敗からの再開始（初期state不一致の拒否を含む）、epoch20のmanifest公開後の確定処理失敗とその再実行（完了済みの拒否を含む）、整理記録の不正（理由・後継epoch・後継hash・AP・file一覧）と現在bestの不正な欠損、`best_update`の改変、checkpoint全体の保存→`weights_only=True`読戻し（runtime・初期hash・RNG・optimizer・指標を含む実payload）と型検査の負例（`TorchVersion`・NumPy scalar・非str key）、予測を保存しないepochを挟むdisk見積り、学習時保持と再推論の生成元の区別。いずれもV-SR-1・3、V-PROV-1、V-STOP-1、V-INF-3の展開に含める。

### 32.5 依頼

§32の再監査をお願いしたい。S19-4cの受入と4dの着手判断を受けてから4dへ進む。


## 33. 第13回管理回答：S19-4c第2回静的監査（2026-10-23 JST）

§32、更新された実装・管理書を照合した。R1・R3・R6と補足2件の対応は確認できた。一方、checkpoint保存を阻害する型検査と、復旧・資源見積りに以下の残件がある。**S19-4c受入およびS19-4d着手は、残件の修正確認まで保留する。** 以下はコードの静的確認による判断であり、実機で障害を再現した結果ではない。

### 33.1 対応確認

| 項目 | 確認結果 |
| --- | --- |
| R1 | `predict_split`がM=0のindexを保持し、writerが予測index＋空indexによる重複なしの全入力網羅を確認する。CSVの`video_status`、summary・評価来歴の空動画情報、全訪問identityを含むcoverageを確認。静的対応受入 |
| R3 | AP列から`best_update`を再計算し、整理理由・後継epoch／manifest hash・APの改善・file一覧・重複・固定epoch保護・現在bestの整理拒否を確認。静的対応受入 |
| R6 | 両CLIから異なる`generation`を必須で渡し、そこからproducerを決定する。coverageのproducerと評価来歴のproducerが整合し、summary・評価来歴にgenerationを保存するため、学習時保持と再推論を識別できる。静的対応受入。ただし§32.1の「coverage・評価来歴・summaryに同じ値」の記述は実際のkey配置に合わせて訂正すること。coverageはproducer、summaryはgeneration、評価来歴は両方であり、全てに同じkeyが入る実装ではない |
| §31.2の補足 | `SOURCE_FILES`への学習CLI・launcher・推論CLI追加、および`--with_sanity`時のlist読取り前の必須引数確認を確認 |
| R2・R4・R5 | 修正方針は妥当だが、以下の残件があり完了扱いにはしない |

### 33.2 残修正事項

| ID | 根拠・具体的な発生経路 | 修正条件 |
| --- | --- | --- |
| S19-4c-R4a（優先） | `run_state.checkpoint_payload`は`model.state_dict()`をそのまま`model`に保存する。標準の`nn.Module.state_dict()`は`OrderedDict`を返すが、`runtime.check_weights_only_payload`は`type(value) is dict`だけを認めるため、その正規のmodel stateを`record_invalid`で拒否する。外側だけの`dict(payload)`では内側は変換されない。版文字列の正規化は確認できたが、新しい型検査がepoch checkpoint保存を阻害する | 正規のstate dictを安全に保存できる契約に修正する。例えば厳密に`OrderedDict`を許可して要素と`_metadata`も検査する。単純なdict変換を採る場合はmoduleのversion metadataを失ってよいか確認し、必要なmetadataを保持する。任意の派生型を一律許可して元の問題を戻さない。4eでは手作りdictだけでなく、実際の`checkpoint_payload`が生成したmodel・optimizer・RNG等の全payloadを保存してweights-only読戻しとstrict loadまで確認する |
| S19-4c-R2a | 完了epochなしの再開始と、`aux_best.json`未作成時の`finalize_only`分岐は追加された。ただし後者は通常の例外捕捉の外にあり、失敗時の停止記録・`technical_failure`が残らない。またaux書出し後に`attempt_end`記録で失敗すると、次回はauxの存在だけで「already complete」と拒否する。epoch20 manifest公開後・pointer更新前の失敗でも、finalize-onlyはlatest／best pointerを復旧せずcompletedを記録し得る | 最終確定処理を冪等にし、検証済みmanifest／履歴からpointerとauxの整合を確認・復旧した後に完了を記録する。既存auxは期待内容との一致を検査し、不一致は停止する。auxの存在だけで正常完了と判定しない。finalize-onlyにも停止記録・attempt終了記録を接続し、書込み先自体の障害で記録できない場合はその限界を明記する。既存成果物や失敗記録を保持し、完了epochを再学習しない |
| S19-4c-R5a | `estimate_remaining_bytes`の`size_of`は削除済みfileを0として集計する。例えばepoch1の暫定bestをepoch5の固定bestが置き換えて整理すると、過去の非空`prunable`から`provisional=[0]`となる。`validation_only=0`なので`is None`による固定評価sizeへのfallbackに入らず、残りepochがあっても暫定best同時保持のreserveが0になる。実際の呼出し順もprune→見積りであり、この経路が成立する | 整理前の観測sizeを永続記録して参照するか、削除済み／不完全な評価を有効なsize観測と扱わず、現存する完全な評価または固定評価の上界へfallbackする。欠損を「観測された0 byte」と扱わない。既保存分と残り分の区別、仮定・観測値のledger記録は維持する |

4eの必須caseに、上表の正規OrderedDict payload、epoch20 manifest公開直後／pointer更新途中／aux公開直後の失敗、finalize-only自体の失敗と再試行、固定epochが暫定bestを置き換えて旧評価を整理した直後のdisk見積りを追加する。正常完了済みの再起動拒否と、未完了の確定処理の復旧を区別して検証する。

### 33.3 Q4c-1接続計画への補足

§32.2の専用script・封印とroleを先に確認する順序・同一期待値と規則・正式入口でpassとhashを照合する方針は、§31.3と整合する。ただし、**入力listのhashと動画identityだけでは、同じpathのH5内容が変更された場合を検出できない。** 「古い結果や別入力を流用しない」条件を満たすため、検査対象のH5内容に結び付くfingerprint（内容hash、または内容hashで固定されたデータmanifest等）を記録し、入口でも一致を確認する方式を4eの計画に明記する。全H5を毎回hashする必要性とコストは方式選択で検討してよいが、path／identityの一致だけを内容の一致と扱わない。実行時刻の記録だけでも代用にならない。

これは4eの実装条件の明確化であり、今回のprivate読取り・input_check実行・正式学習を承認するものではない。

### 33.4 確認範囲と次の依頼

管理側でも`stage5/s519/`全18ファイル、学習CLI・推論CLI・`model_factory.py`の計21ファイルのPython構文確認、launcherの`bash -n`、`git diff --check`が成功した。構文確認の出力は`.tmp/s519_static_compile/`に置いた。torch処理、CPU/GPU合成検証、launcher実行、実artifact・private・checkpoint読取り、学習は実施していない。

実装チャットはR4a・R2a・R5aの修正と検証caseの更新、§33.1の記述訂正、§33.3の接続計画補足を行い、管理書へ現行状態を同期して再監査を依頼すること。internal_testの封印と既定の検証gateを維持する。今回の管理側編集は本報告書のメタ情報・履歴・§33のみであり、実装コードは変更していない。

## 34. S19-4c第2回監査（§33）への対応（2026-10-23 JST）

§33の残件R4a・R2a・R5aを修正し、§32.1のR6の記述を訂正（§32.1の該当行に訂正注記）、Q4c-1の接続計画を補足した。S19-4dには着手していない。

### 34.1 対応箇所

| ID | 対応 | 箇所 |
| --- | --- | --- |
| S19-4c-R4a | 型検査は、`dict`に加えて**厳密に`collections.OrderedDict`**（`nn.Module.state_dict()`の戻り値で、`torch.load(weights_only=True)`が読む型）を許可する。要素（keyはstrかint、値は再帰的に同じ検査）に加え、state dictが持つmoduleのversion metadata（`_metadata`）も変換せずに保持し、同じ検査を適用する。`_metadata`を持つのは`OrderedDict`だけを認める。その他のdict派生型は引き続き拒否し、元の問題（組込み型以外の混入）を戻さない。state dictを`dict`へ変換する方式は採らない（metadataを失わないため） | `runtime.check_weights_only_payload` |
| S19-4c-R2a | 確定処理（`_finalize`）を冪等にした。検証済みmanifestとepoch20のcheckpointから期待値を作り、(1) latest pointer（epoch20のmanifest）とbest pointer（最後のbest更新epochのmanifest・AP・評価ラベル）を確認し、違えば置き換えて修復したことを記録する（checkpointのbestとmanifestのbest更新が食い違えば停止）。(2) `aux_best.json`がなければ書き、あれば期待内容との完全一致を検査し、不一致なら停止する。(3) その後に`run_complete`（`aux_best.json`のSHA-256、auxの状態、修復したpointer）をledgerへ記録する。正常完了の判定は「`aux_best.json`が存在し、かつ`run_complete`がその現在のhashを記録していること」とし、auxの存在だけでは完了としない。完了済みrunの再起動は拒否し、未完了の確定処理（epoch20のmanifest公開直後、pointer更新途中、aux公開直後、`run_complete`記録前の失敗）は`--mode resume`で確定処理だけをやり直す。finalize-onlyにも停止記録と`technical_failure`のattempt終了を接続した（通常のepoch処理と同じ`_record_failure`）。run directory自体に書けない障害では、再送出される例外だけが手がかりになるという限界をdocstringに明記した。完了epochは学習し直さず、既存の成果物・失敗記録は保持する | `train_stage5_s5_19._finalize`、`_expected_aux`、`_expected_pointers`、`_run_complete`、`_record_failure`、`main` |
| S19-4c-R5a | epoch完了manifestに、公開時の各fileのsize（`file_bytes`、全`permanent`・`prunable`）を記録する。disk見積りはこの記録sizeを使うため、整理済みの暫定bestも観測sizeのまま数え、欠損を0 byteとして扱わない。監査（`verify_run`）では`file_bytes`のkeyがfile一覧と一致することを確認する。既保存量と残り量の区別、成分・観測値・仮定のledger記録は維持し、観測の出所（manifestの公開時size）も記録する | `run_state.write_epoch_manifest`、`verify_run`、`estimate_remaining_bytes` |
| §33.1（R6の記述） | §32.1のR6の行を、実際のkey配置（coverage＝producer、summary＝generation、評価来歴＝両方）に訂正した | §32.1 |

### 34.2 Q4c-1接続計画の補足（§33.3）

§32.2の計画に、H5の内容に結び付くfingerprintを加える。

| 項目 | 内容 |
| --- | --- |
| 検査時 | `input_check`は、検査したS5-19入力H5（train_core・validation。sanity3はtrain_coreに含まれる）のそれぞれについて、ファイル内容のSHA-256を計算して記録する。あわせて、（identity、内容SHA-256）の組を並べた`input_content_fingerprint`を記録する |
| 正式入口 | 学習CLIは、新規開始・再開始・resumeの前に、同じ入力H5の内容SHA-256を計算し直して`input_content_fingerprint`を作り、検査記録と一致することを確認する。path・identity・時刻の一致だけを内容の一致とは扱わない |
| 費用 | 全入力H5の内容hashを各attemptの開始時に計算する費用（時間）は、ledgerに記録する。費用が大きい場合の代替（例：内容hashで固定したデータmanifestを読取り専用の場所に置き、その照合に置き換える）は、実測値を示して別途判断を仰ぐ。暗黙にpath照合へ戻さない |
| 限界 | 入口の照合とDatasetによる読取りの間にファイルが変わる可能性（検査と使用の時点差）は残る。必要なら各epochの開始時の再照合を追加の選択肢として示す |

### 34.3 構文確認

`python3 -m py_compile`を`Stage5/stage5/s519/`の全18ファイル、`train_stage5_s5_19.py`、`infer_stage5_s5_19.py`に実行し成功、`bash -n train_stage5_s5_19.sh`も成功した。`git diff --check`と新規fileの行末空白も問題なし。torchの処理・launcherは実行していない。

### 34.4 4eの検証caseの追加（§33.2の指定）

- 実際の`checkpoint_payload`が生成した全payload（`OrderedDict`のmodel state と`_metadata`、optimizer、RNG、runtime、初期hash、指標）を保存し、`weights_only=True`で読み戻して、model全体のstrict loadまで行う。`OrderedDict`以外のdict派生型・`_metadata`を持つ`dict`・`TorchVersion`・NumPy scalarの負例。
- epoch20のmanifest公開直後、latest・best pointer更新の途中、`aux_best.json`公開直後、`run_complete`記録前のそれぞれで失敗させ、`--mode resume`で確定処理だけが完了すること。finalize-only自体の失敗と再試行、既存auxの改変（不一致で停止）、正常完了済みrunの再起動拒否。
- 固定epochが暫定bestを置き換えて旧評価を整理した直後のdisk見積りが、整理前の観測sizeを使い、暫定best同時保持の予備を0にしないこと。

### 34.5 依頼

§34の再監査をお願いしたい。S19-4cの受入と4dの着手判断を受けてから4dへ進む。


## 35. 第14回管理回答：S19-4c第3回静的監査・受入（2026-10-23 JST）

§34と関連実装・管理書を再監査した。前回の阻害事項は解消されており、**S19-4cを実装・静的監査の範囲で受け入れる。** 実行検証の合格やS19-4全体の完了を意味しない。

### 35.1 再監査結果

| 項目 | 確認結果・判断 |
| --- | --- |
| R4a：checkpoint型検査 | `runtime.check_weights_only_payload`で厳密に`OrderedDict`を許可し、要素と`_metadata`を再帰検査してmetadataを保持することを確認。対応受入 |
| R2a：最終確定処理 | `_finalize`で検証済みmanifestと最終checkpointからpointerを復旧し、既存auxの期待内容との一致を検査してから`run_complete`を記録する。auxの存在だけでは完了にせず、finalize-onlyの例外にも停止記録を接続した。対応受入。完了境界については§35.2を参照 |
| R5a：disk見積り | manifest公開時の`file_bytes`を記録し、整理後もその観測sizeを見積りに使用する。既保存量と残り量の区別も維持。対応受入 |
| 文書・入力検査計画 | §32.1のR6のkey配置訂正、§34.2のH5内容hashと正式入口での再照合計画、管理書への同期を確認。4eで実装する計画として受入 |

### 35.2 後続への非阻害補足

1. **完了境界**：`run_complete`の記録後に`attempt_end`が失敗した場合、次回の入口ではrunを完了扱いにする。成果物の確定とattempt終了記録を区別するこの境界を4eでも検証すること。`run_complete`前の失敗からの復旧だけでなく、記録後・`attempt_end`前の失敗を含め、終了記録の欠落や`technical_failure`だけから成果物を未完了と誤判定しないよう後続の読取り側にも引き継ぐ。
2. **file sizeの検査補強**：`verify_run`は`file_bytes`のkey集合を検査するが、値の型と実sizeは照合していない。非負整数（bool除外）の検査と、現存fileの実sizeとの照合を追加することを推奨する。整理済みfileは公開時の記録値を使う契約を維持し、0へ置き換えない。

上記は今回の受入を妨げない。§34.4の全payload読戻し・strict load、確定処理の各失敗境界と再試行、整理後のdisk見積りの検証caseを4eへ引き継ぐ。

### 35.3 確認範囲

管理側で`stage5/s519/`全18ファイル、学習CLI・推論CLI・`model_factory.py`の計21ファイルのPython構文確認、launcherの`bash -n`、`git diff --check`が成功した。torch処理、CPU/GPU合成検証、launcher実行、実artifact・private・checkpoint読取り、学習は行っていない。

### 35.4 次の着手範囲

管理書を本回答に同期した。**今回の変更のコミット成功と作業ツリーがcleanであることを実装チャットが確認した後、S19-4dへ着手してよい。** 範囲は、既定の分割計画に基づく幾何の事後診断と比較・採否処理の実装・構文確認・静的確認とする。4cの評価出力、manifest・aux best・生成元来歴と、§35.2の完了境界を引き継ぐ。

S19-4全体の受入、CPU/GPU検証、実artifact・private読取り、正式学習の追加承認は行わない。internal_testの封印と既定の検証gateを維持する。今回の管理側編集は本報告書と管理書のみであり、実装コードは変更していない。

## 36. S19-4dの実装結果（2026-10-23 JST）

§35を確認し、コミット`a41b63b`と作業ツリーがcleanであることを確かめてから着手した。§35.2の2件（完了境界の読取り側への引継ぎ、`file_bytes`の値の検査）もこの差分で接続した。

### 36.1 変更ファイル

| ファイル | 区分 | 内容 |
| --- | --- | --- |
| `Stage5/stage5/s519/evaluation_records.py` | 新規 | S5-19評価ディレクトリのstdlib専用reader（`parse_label`、`verify_evaluation_directory`）。torchをimportしないため、幾何CLIから使える。共有定数（schema名、生成元、空動画の状態、収録集合）をここへ移し、`records.py`はここからimportする |
| `Stage5/stage5/s519/comparison.py` | 新規 | Policy §6.3〜6.6の判定関数（stdlibのみ） |
| `Stage5/compare_stage5_s5_19_runs.py` | 新規 | 最小の比較CLI |
| `Stage5/evaluate_stage5_geometry.py` | 変更（既存） | subcommand `diagnose-s519`と、その補助関数（`_check_s519_record_roles`、`load_evaluation_run_s519`、`cmd_diagnose_s519`）を追加。既存のsubcommand・関数は変更していない |
| `Stage5/stage5/evaluation/shared_schema.py` | 変更（既存） | `s5_19_geometry_spec(groups)`を追加。既存のspecは変更していない |
| `Stage5/stage5/s519/run_state.py` | 変更（4c受入済み） | `run_is_complete`（学習CLIから移動）、`verify_run`で`file_bytes`の値（boolを除く非負int）と現存fileの実sizeを照合 |
| `Stage5/stage5/s519/records.py` | 変更 | 共有定数を`evaluation_records`からimport（内容は不変） |
| `Stage5/train_stage5_s5_19.py` | 変更 | 完了判定を`run_state.run_is_complete`に置換（内容は不変） |
| `docs/stage5/FILES.md` | 追記 | S19-4dの記載 |

### 36.2 `diagnose-s519`（Q1、§11.1、R2-1）

| 項目 | 実装 |
| --- | --- |
| ラベル | `<preset>_s<seed>_eNN`（固定epoch5/10/20、収録集合`validation+train_sanity`）または`<preset>_s<seed>_eNN_best`（固定epoch以外、`validation`だけ）。固定epochの`_best`は別名なので拒否し、固定ラベルの使用を案内する |
| 入力の照合（読む前） | 評価来歴のschema・ラベル・収録集合・生成元（既定は学習時保持だけを受け付ける）・preset/seed・checkpointのepochとSHA-256（引数で与える期待値＝epoch完了manifestの値）・window、coverageと全成果物・全予測NPZのhash、予測fileの集合が記録と一致、split別の件数の記録。manifest上のvalidation role、split manifestのhash、sanity3の集合（固定epochのみ。validationだけの記録にsanity roleがあれば停止） |
| 読込み | `summary.json`の各listが収録集合と完全一致（収録外のsplitにvideoがあれば停止）。`h5_metrics.csv`の`video_status`で予測済みと空動画（M=0）を分け、両方合わせて期待集合と一致し、空動画数が評価来歴と一致することを確認。checkpoint fileのhashを再照合 |
| 解析 | 既存の`analyze_prediction_video`・`aggregate_predictions`・GT側の記述を変更せずに使う。空動画は解析せず、表に`videos`（list・空・解析数）として残す |
| 出力 | 共有JSON（schema `stage5_s5_19_geometry_diagnosis_v1`、ラベル・preset・seed・epoch・収録集合・生成元、来歴は16桁に短縮したhash）を`s5_19_geometry_spec`（収録集合に応じたgroup）で検査してから書く。private記録（per-videoの結果、空動画、評価来歴）と生成時coverageは既存と同じ方式で、上書きしない |

### 36.3 比較・採否ロジック（Policy §6.3〜6.6）

| Policy | 関数 | 実装の要点 |
| --- | --- | --- |
| §6.4 改善した固定epoch | `improvement` | (1) pooled APの3seed平均差≥+0.005、(2) Recall@FPR1/5/10の3seed平均差≥+0.01が2水準以上、(3) 動画別APの3seed平均paired差の中央値>0かつ過半数（同値は勝ちに数えない、`n//2+1`以上）、(4) AP差が正のseedが2以上（0は正に数えない）。全て丸め前の値で比較。条件の判定に未定義値が関わる場合は判定不能 |
| §6.4 改善の総合 | `judge_against` | 改善epochが固定3epoch中2以上、残りのepochの3seed平均AP差≥−0.005、各seedの3固定epoch平均AP差≥−0.005 |
| §6.4 非悪化 | `non_deterioration`、`geometry_median` | 固定5/10/20の全てで：pooled Dice差≥−0.01、動画macro Dice（6runすべてで定義される共通集合、件数を記録）差≥−0.01、point Recall差≥−0.01、TP0（3seed平均で増加なし、各seedの増加≤1）、frame存在Recall・Precision差≥−0.02、遠隔FPの3seed平均≤C0の1.05倍（C0の平均が0なら候補も0）、P0幾何（各seedで両側定義の動画の絶対相対誤差中央値の差、その3seed平均≤0.05。C0で定義され候補で未定義の動画があれば非悪化不通過、共通集合が空なら判定不能）。Point Precisionは記録のみ |
| §6.5 退化 | `degradation_onset`、`degradation_hold` | 各seedで、それまでの最高APより0.005以上低いepochが3連続したら持続的退化とし、開始はその最初のepoch。§6.6の表どおり、両方観測で候補が3epoch以上早い、またはC0は未観測で候補のみ観測なら保留 |
| §6.3 Q・順位 | `q_score`、`compare_all` | Q＝9点（3seed×固定3epoch）のpooled AP平均。全9条件のQ順位、全8 context対C0、同位置C2-k対C1-kの4組（記述） |
| §6.6 判定順序 | `judge_candidate` | 評価成立（全run完了・20epochの有限AP・固定epochの幾何）→非悪化→改善→退化→採用可能。状態は採用候補／不採用／保留／判定不能 |
| §6.5〜6.6 構成選択 | `representative`、`c2_extra_effect`、`final_selection` | 方式ごとに`Q_max−Q<0.0025`の同程度集合（Q_maxとの差だけで判定し、連鎖させない）から、追加parameter最少、次に条件番号（位置k）の小さい順。C1・C2の代表がそろえば、C2の追加効果（ΔQ≥0.0025、平均AP差>0の固定epochが2以上、期間平均AP差>0のseedが2以上、C1に対する§6.4の非悪化）を満たすときだけC2、それ以外はC1。採用可能なC1がなければC2の代表、C1だけならその代表、どちらもなければC0を保持。判定不能の候補があれば最終選択は判定不能、保留の候補があれば保留解消まで確定しない |
| §6.3 補助best | 比較CLI | 各runの`aux_best.json`をprivate記録に入れる（主判定は上書きしない） |

比較CLIは、各runを`verify_run`で照合し、完了は`run_is_complete`（`run_complete`記録）で判定する（§35.2-1：`attempt_end`の欠落や後続の`technical_failure`記録だけで未完了とはしない）。epochごとの値はmanifestに載った`metrics.json`から、固定epochの幾何は`diagnose-s519`のprivate記録から読み、coverageでguardし、評価来歴のラベル・checkpoint hash（manifestの値）・生成元（学習時保持）と結び付ける。runや記録が欠ければ不完全として扱い、0で補わない。出力はprivate JSON（全値）と、集計だけの共有JSON（既存のprivacy検査を通す）。表示の整形は最小限。

### 36.4 判断依頼

**Q4d-1：「遠隔FP」の定義**

- 背景：Policy §6.4は非悪化条件に「遠隔FP数（同じ固定評価対象で3seed平均がC0の1.05倍以下）」を置き、§6.2で「既存S5-17 P0由来の…FP空間分類」を使うとしているが、S5-17のFP空間分類の4区分（`gt_near`：同frameのGT断面の近傍、`gt_frame_far`：同frameだがGTから遠い、`gt_absent_frame`：GT陽性がないframe、`gt_scale_undefined`：GTの尺度が定義できず分類不能）のどれを「遠隔」とするかは、文書で固定されていない。
- 推奨案：遠隔FP＝P0の`gt_frame_far`＋`gt_absent_frame`（GT断面の近傍でないFPのすべて）。`gt_near`はROI余白として扱い遠隔に含めない（Policy §6.4の「ROI余白と有害な過剰領域を区別」に対応）。`gt_scale_undefined`は分類できないので遠隔に含めず、件数をprivate記録で確認できる（非悪化の判定には使わない）。
- 代替：(a) `gt_frame_far`だけ（GT陽性のないframeのFPを除く）。(b) 推奨案に`gt_scale_undefined`も加える（分類不能を保守的に遠隔へ）。
- 実装：`comparison.REMOTE_FP_CLASSES`の1か所で定める。回答に合わせて固定し、実結果を見る前に確定する。

### 36.5 A-CMP-2の具体値（§12.2-1）

§11.3のcase 2c・2dを次の値に改める（他の改善条件は満たすfixtureを作り、失敗理由がseed方向だけであることを確認する）。

| case | seed別AP差（42、100、200） | 3seed平均 | 正のseed | 期待結果 |
| --- | --- | --- | --- | --- |
| 2c | +0.016、0.0、−0.0001 | 約+0.0053（≥0.005） | 1（0は正に数えない） | seed方向の条件だけが不成立で、改善epochと判定しない |
| 2d | +0.020、+1e-9、−0.004 | 約+0.0053（≥0.005） | 2（丸め前の+1e-9を正に数える） | seed方向を満たす（表示上の丸めで0に見えても正） |

### 36.6 構文確認

`python3 -m py_compile`を`Stage5/stage5/s519/`の全20ファイル、学習・推論・比較の各CLI、`evaluate_stage5_geometry.py`、`stage5/evaluation/shared_schema.py`、`stage5/models/model_factory.py`に実行し成功、`bash -n train_stage5_s5_19.sh`も成功した。`git diff --check`と新規fileの行末空白も問題なし。torch・numpyを使う処理、CLIは実行していない。

### 36.7 後続への接続と残課題

| 項目 | 内容 | 担当 |
| --- | --- | --- |
| A-CMP-1〜12 | §9.3・§11.3・§36.5の期待caseを合成fixtureで実装し、`comparison.py`をCPUで検証する（正式初期9epochの開始条件） | 4e（実行はS19-6） |
| `diagnose-s519` | 合成の評価ディレクトリで、固定epoch・暫定bestの両方、別名ラベルの拒否、空動画、収録外splitの拒否、hash改変・生成元の拒否、共有JSONのspec検査を確認 | 4e |
| 既存の回帰 | `evaluate_stage5_geometry.py`・`shared_schema.py`を変更したため、`check_dummy_geometry_core`、`check_dummy_geometry_cli_guard`、`check_dummy_geometry_supplement`、`check_dummy_s5_18_geometry_producer`、`check_dummy_s5_18_shared_schema`、`check_dummy_s5_18_compare`、`check_dummy_s5_18_val_agreement`を実機で再実行する | 4e・S19-6 |
| 完了境界（§35.2-1） | `run_complete`記録後に`attempt_end`が欠けたrunを完了と読み、`technical_failure`記録だけで未完了としないこと（比較CLI・学習CLIの両方） | 4e |
| Q4d-1 | 回答に合わせて`REMOTE_FP_CLASSES`を固定 | 回答後 |

### 36.8 依頼

S19-4dの差分の静的監査と、Q4d-1の判断をお願いしたい。監査結果を受けて4eへ進む。


## 37. 第15回管理回答：S19-4d静的監査・Q4d-1正式回答（2026-10-23 JST）

§36と更新11ファイル、関連する評価出力・既存幾何処理・Policy §6.2〜6.6を照合した。基本構成と数値条件は概ね妥当だが、欠測・入力失敗・必須未定義の扱いと必須報告に不足がある。**S19-4d受入とS19-4e着手は、R1〜R4の修正確認まで保留する。** Q4d-1はユーザーが推奨案を採用したため、§37.3を正式回答とする。

### 37.1 修正依頼

| ID | 根拠・影響 | 対応依頼 |
| --- | --- | --- |
| S19-4d-R1 | 比較CLIの`load_run`はrun欠測時に`epochs={}`を返す。一方、`comparison.q_score`は固定epochを直接参照するため、`judge_candidate`が判定不能を返しても、`compare_all`の順位計算で`KeyError`となる。途中runでも固定epochがなければ同様 | 欠測時のQは未定義とし、欠測理由を保持して比較結果を出す。全27runが揃う前の順位は途中の記述と明示し、欠けた候補を除外して正式順位・最終選択を確定しない。runなし、epoch途中、固定epoch欠測のcaseを追加する |
| S19-4d-R2 | `cmd_diagnose_s519`は`input_failure`の動画をskipする。入力停止判定は共有JSONにはあるが、比較器が読むprivate診断記録に渡らない。比較CLIの`_geometry`は残った`prediction_records.validation`だけで集計するため、失敗動画が両側で落ちれば幾何の共通集合からも消え、frame指標・遠隔FPを縮小した集合で比較し得る | private記録にも期待集合・解析集合・入力失敗と理由・停止状態を保存し、比較入口で固定評価対象と一致することを検査する。入力失敗、正当なM=0、幾何手法の未定義を区別する。失敗による必須評価の欠落を、正常な動画除外や0として扱わず判定不能へ伝える |
| S19-4d-R3 | `non_deterioration`は別項目に失敗があれば必須未定義より`deteriorated`を優先し、候補を不採用にする。`evaluation_complete`も幾何keyの存在だけでは必須値の成立を保証しない。また`c2_extra_effect`はC1に対する非悪化が未定義でも単なるFalseにし、最終選択をC1に確定し得る | Policy §6.6の評価成立を先に確認し、必須未定義と有効評価での基準未達を区別する。C2追加効果にも成立・不成立・判定不能を持たせ、必要な比較が未定義のまま最終選択を確定しない。ただし§6.4で明示された「C0で定義された必須幾何が候補で未定義なら非悪化不通過」の扱いは維持する。閾値条件が既知の値だけで確定できる場合と、判定に必要な値の未定義を区別し、機械的に全nullを同一扱いにしない |
| S19-4d-R4 | Policy §6.3で要求する標本SD・範囲、動画別paired差の分布・seed別差が比較出力にない。共通集合も件数中心で、対象集合を追跡できない。生値を保存するだけでは必須の比較集計を提示したことにならない | privateに比較対象の共通集合・除外理由・動画別paired差とseed別差を保存し、共有側には平均・標本SD・範囲・分布要約・件数を追加する。動画identityや対応を復元できる動画別行は共有へ出さない。表示整形は最小限でよいが、必須情報は省略しない |

R1〜R3は、欠測・未定義・失敗を「効果なし」や確定した勝者に変換しないための修正である。4eには上記の欠測case、両側／片側の入力失敗、必須未定義と別項目失敗の併存、C2対C1の必須非悪化未定義、比較集合・集計値の照合を追加する。今回の修正依頼によって検証実行を前倒ししない。

### 37.2 対応確認できた事項

- 固定epoch／補助bestラベルと収録集合の分離、固定epochの`_best`別名拒否。
- Q、改善の数値条件、退化開始、Q_maxを基準にした同程度集合、追加parameter数による代表選択の基本ロジック。
- `run_complete`による完了判定の共通化。`attempt_end`欠落だけで未完了としない契約の引継ぎ。
- `file_bytes`の非負整数（bool除外）検査と現存fileの実size照合。
- §36.5のA-CMP-2c・2dの修正値と、丸め前のseed方向判定。

### 37.3 Q4d-1：遠隔FPの定義（ユーザー採用・確定）

**遠隔FP＝P0の`gt_frame_far`＋`gt_absent_frame`とする。** 実装keyは`n_gt_frame_far`＋`n_gt_absent_frame`で、数える単位は教師有効background点に対するFPの**点数**である。frame数・instance数ではない。現行の`comparison.REMOTE_FP_CLASSES`の組合せを正式定義として固定する。

同frame内でGTから離れたFPと、GT陽性がないframeのFPの両方を評価する。`gt_frame_far`だけでは後者を見落とし、`gt_scale_undefined`まで加える案は分類不能を遠隔と断定するため採用しない。

付記条件は次のとおり。

1. `gt_near`は遠隔FPへ加算せず、「GT近傍のFP」と記述する。有用なROI余白であることや後段処理への無害性を保証する表現にしない。
2. `gt_scale_undefined`は遠隔FPへ加算しない。4区分の点数・総FP点数・分類不能率（`n_gt_scale_undefined / n_fp`）を比較結果にも併記する。総FP=0なら分類不能率は未定義として扱い、0へ置換しない。privateに詳細を保持し、共有にも集計値を出す。
3. 同じGT・座標系・既存距離規則・固定評価集合で比較する。分類不能は近傍とも安全ともみなさず、その除外の影響を明示する。入力失敗による除外はR2で別途扱う。
4. 非悪化の閾値はPolicyどおり、同じ固定評価対象の3seed平均がC0の1.05倍以下、C0平均が0なら候補も0とする。結果を見て分類・距離閾値・評価集合を選び直さない。分類不能率について新しい自動拒否閾値は追加しない。

実装チャットはPolicy §6.4および関連する検証仕様へこの定義を同期し、4区分の総和が総FPと一致すること、遠隔FPの和、C0=0の分岐、分類不能の併記を4eのcaseへ反映すること。

### 37.4 確認範囲と次の依頼

管理側で`stage5/s519/`全20ファイル、学習・推論・比較CLI、幾何CLI、`shared_schema.py`、`model_factory.py`の計26ファイルのPython構文確認、launcherの`bash -n`、`git diff --check`が成功した。torch・numpy処理、CPU/GPU合成検証、CLI実行、実artifact・private・checkpoint読取り、学習は行っていない。

実装チャットはR1〜R4の対応、Q4d-1の仕様同期と報告への接続を行い、管理書を更新して再監査を依頼すること。internal_testの封印と既定の検証gateを維持する。今回の管理側編集は本報告書と管理書のみであり、実装コードは変更していない。

## 38. S19-4d監査（§37）への対応（2026-10-23 JST）

§37の修正依頼R1〜R4に対応し、Q4d-1の正式定義を仕様文書へ同期した。S19-4eには着手していない。

### 38.1 対応箇所

| ID | 対応 | 箇所 |
| --- | --- | --- |
| S19-4d-R1 | `q_score`は欠けたepoch・APを`KeyError`にせず、9点のいずれかが欠ければQを未定義（`None`）にする。`evaluation_complete`も欠けたepochを安全に扱い、runなし・epoch途中・固定epoch欠測を欠測理由（runの注記を含む）として列挙する。`compare_all`は、27runのどれかが不完全なら順位を`provisional_descriptive`（途中の記述）とし、順位番号を付けない（全runが完全なときだけ`formal`で順位を付ける）。不完全なrunを`incomplete_runs`として出力する。最終選択は、判定不能の候補がある間は従来どおり`undetermined`で、欠けた候補を除いて勝者を決めない | `comparison.q_score`、`evaluation_complete`、`compare_all` |
| S19-4d-R2 | `diagnose-s519`のprivate記録に、groupごとの`inventory`（固定評価対象のlist、M=0の動画、入力失敗の動画とその理由、解析した動画、入力停止判定）を保存する。共有表にも入力失敗数を加えた。比較CLIは、`inventory.listed`がmanifestのvalidation（固定評価対象）と一致し、解析・M=0・入力失敗が重複なくその全体を分けること、private結果のkeyが解析集合と一致すること、FPの4区分の和が総FP数と一致することを検査し、違えば停止する。入力失敗が1件でもある、または表が停止状態なら、その幾何記録の状態を`input_failure`／`suspended`とし、`evaluation_complete`がその候補（とC0）の評価を不成立にする（判定不能へ伝わる）。正当なM=0は除外として記録し、幾何手法の未定義（表現の`failure`）は従来どおり動画別の`None`で、§6.4の規則（C0で定義・候補で未定義なら非悪化不通過、両側未定義は除外）で扱う。S5-18の共有記録ではvalidation18の全動画が評価可能だった | `evaluate_stage5_geometry.cmd_diagnose_s519`、`compare_stage5_s5_19_runs._geometry`、`comparison.evaluation_complete` |
| S19-4d-R3 | 候補の判定では、run単位の評価成立に加えて、必要な値の成立を先に確認する（`established`）。非悪化のいずれかの値、または改善条件の判定に必要な値が未定義なら、別の項目が既に基準未達でも状態は`undetermined`（判定不能。基準未達の項目も記録する）。値がそろってから非悪化→改善→退化の順に判定する。C0で定義され候補で未定義のP0幾何は、Policy §6.4どおり未定義ではなく非悪化の不通過として扱う。非悪化の各項目は、既知の値で閾値の成否が決まるもの（True／False）と、必要な値の未定義（None）を分けて持つ。C2追加効果は`satisfied`／`not_satisfied`／`undetermined`の3状態とし、既知の値（ΔQ・epoch・seedの条件、またはC1に対する非悪化の不通過）で決まる場合はそれに従い、C1に対する非悪化が未定義なら`undetermined`として最終選択を確定しない | `comparison.non_deterioration`、`established`、`judge_candidate`、`c2_extra_effect`、`final_selection` |
| S19-4d-R4 | 各固定epochで、AP差の3seed値・平均・標本SD・範囲（`ap_seed_stats`）、Recall@FPR各水準の同じ集計、動画別paired差の分布（最小・四分位・中央値・最大、正負0の件数）とseed別の分布（`per_seed`）、macro Diceのseed別差と集計を出力する。共通集合・除外した動画とその理由（どのrunで未定義か）・動画別のpaired差とseed別差は`private`として結果に保持し、比較CLIはprivate JSONに残して、共有JSONからは`private`を全て除く（動画identityや対応を復元できる行を共有へ出さない）。C2追加効果にも期間平均AP差のseed集計を加えた | `comparison.seed_stats`、`distribution`、`paired_video_ap`、`improvement`、`_macro_on_common`、`c2_extra_effect`、`compare_stage5_s5_19_runs._strip_private`、`_shared_view` |

### 38.2 Q4d-1の仕様同期（§37.3）

- Policy §6.4の「遠隔FP数」の行に、定義（P0の`gt_frame_far`＋`gt_absent_frame`の**点数**、frame・instance数ではない）、`gt_near`の記述上の扱い、`gt_scale_undefined`を加えず4区分・総FP・分類不能率（総FP=0なら未定義）を併記すること、同じGT・座標系・距離規則・固定評価集合での比較と事後の選び直し禁止、分類不能率に自動拒否閾値を置かないことを追記した。
- 検証仕様を版8とし、V-INF-4に、遠隔FPの定義と、4区分の和＝総FP、遠隔FPの和、C0平均0の分岐、分類不能の併記を手計算例で照合することを追加した。ID数43と基準は変えていない。
- 実装：`comparison.REMOTE_FP_CLASSES`を正式定義としてコメントを更新した。比較CLIは4区分の点数・総FP・分類不能率（総FP=0なら`None`）を各幾何記録に持ち、非悪化の値（`fp_classes`）として候補・C0の両側をseed別に出力する。
- 検証仕様の版を上げたため、参照する文書を同期した：実装引継ぎv5、資源計画版6、実施計画版7、Policy（§7.3〜7.5の参照、最終更新日）、管理書、受領記録。内容の変更は遠隔FPの定義だけである。

### 38.3 構文確認

`python3 -m py_compile`を`Stage5/stage5/s519/`の全20ファイル、学習・推論・比較CLI、`evaluate_stage5_geometry.py`、`shared_schema.py`、`model_factory.py`に実行し成功した。`git diff --check`と新規fileの行末空白も問題なし。CLI・torch・numpyの処理は実行していない。

### 38.4 4eの検証caseへの追加（§37.1）

runなし・epoch途中・固定epoch欠測での比較出力（Qの未定義、途中順位、最終選択なし）、片側・両側の入力失敗と停止状態（判定不能へ伝わること、M=0の正当な除外との区別）、inventoryの不一致での停止、必須未定義と別項目の基準未達の併存（判定不能）、C2対C1の必須非悪化が未定義の場合（最終選択なし）、比較集合・除外理由・seed集計・分布の照合と、共有JSONに`private`が残らないこと。遠隔FPは4区分の和、C0平均0の分岐、分類不能率の未定義（総FP=0）を含める。

### 38.5 依頼

§38の再監査をお願いしたい。S19-4dの受入と4eの着手判断を受けてから4eへ進む。


## 39. 第16回管理回答：S19-4d第2回静的監査・残修正事項（2026-10-23 JST）

§38、修正コードおよび関連仕様を再監査した。R1・R2とQ4d-1の対応は確認できたが、R3・R4に残件がある。**S19-4d受入とS19-4e着手は、以下の修正確認まで保留する。** 指摘は静的読解によるもので、実行による再現結果ではない。

### 39.1 対応確認

| 項目 | 確認結果 |
| --- | --- |
| R1：欠測run | `q_score`が欠けた固定epoch・APを安全に未定義とし、欠測理由、途中順位、最終選択を区別する修正を確認。§39.3の状態表示補足は残る |
| R2：幾何入力失敗 | 診断private記録のinventory、固定集合と解析・空動画・入力失敗の分割照合、停止状態と入力失敗の判定不能への伝達を確認 |
| R3：必須未定義 | `established`による評価成立の先行確認、C2追加効果の3状態化を確認。ただし幾何関数内部の早期returnにR3aが残る |
| R4：比較報告 | AP・Recall@FPR・macro Diceのseed集計、動画別AP差の分布とprivateな対応表、共有からの`private`除去を確認。残る出力不足はR4a |
| Q4d-1 | 遠隔FP＝P0の`gt_frame_far`＋`gt_absent_frame`の点数、4区分・総FP・分類不能率（総FP=0なら未定義）の出力、Policy・検証仕様と参照版の同期を確認。定義・閾値は変更しない |

### 39.2 残修正事項

| ID | 根拠・具体例 | 修正条件 |
| --- | --- | --- |
| S19-4d-R3a | `comparison.geometry_median`は、最初に見つかった片側未定義（`lost`）または共通集合なしで即座にreturnする。例えばseed42が「C0で定義・候補で未定義」、seed100が「共通評価可能動画なし」なら、後者を調べず非悪化不通過になる。両状況のseedを交換すると判定不能になる。したがって3seed全体の成立状態が確認されず、seedの確認順で判定が変わる | 全3seedの状態・失敗・未定義を収集してから、評価成立を先に確認する既定の優先順で総合判定する。必要値の未定義が残る場合は判定不能とし、既に確認できた非悪化不通過も別途記録する。「C0で定義・候補で未定義」は引き続き既知の非悪化不通過として扱う。早期returnで他seedの状態を隠さない |
| S19-4d-R4a | pooled Dice、point Recall／Precision、frame指標等のseed別比較・標本SD・範囲はまだ揃っていない。Point Precisionはprivateの生値にあるが共有比較結果にない。またP0幾何のseed別共通集合・除外内訳がなく、macro Diceも除外した動画のlistだけで、どの側・seedの未定義による除外かが記録されない | Policy §6.3の必須指標について同seed差・3seed平均・標本SD・範囲・全値の比較集計を揃える。point Precisionは報告項目として追加し、単独の拒否条件にはしない。P0幾何のseed別共通集合・片側／両側未定義の内訳、macro Diceの除外理由をprivateへ保存し、共有には件数・集計値だけを出す。入力失敗と正当な未定義を混同せず、未定義を0に置換しない |

4eの検証caseには、片側幾何未定義と別seedの共通集合なしを併存させ、seedへの割当てを交換しても総合判定が変わらないことを追加する。全seedの状態が記録されること、全て成立した場合の中央値差・3seed平均が従来の式と一致することも確認する。R4aは各指標の全値・平均・標本SD・範囲と評価集合を手計算例で照合し、共有へ動画対応情報が残らないことを確認する。

### 39.3 順位の成立状態への補足

`compare_all`の`q_ranking_status`は`evaluation_complete`によるrun単位の完備性だけで`formal`になる。全runと幾何記録が存在しても、必須値が未定義で採否が判定不能の場合がある。Q自体を算出できることと、正式比較全体が成立したことを区別し、状態表示を補足すること。例えばQ算出可否と必須評価成立を別fieldにし、未定義が残る場合には正式比較完了ではない旨と理由を明示する。欠けた候補を除いて最終選択を確定しない契約は維持する。

### 39.4 確認範囲と次の依頼

管理側でPython計26ファイル、launcherの`bash -n`、`git diff --check`が成功した。対象は`stage5/s519/`全20ファイル、学習・推論・比較CLI、幾何CLI、`shared_schema.py`、`model_factory.py`。torch・numpy処理、CPU/GPU合成検証、CLI実行、実artifact・private・checkpoint読取り、学習は行っていない。

実装チャットはR3a・R4aと順位表示の補足に対応し、管理書・検証caseを同期して再監査を依頼すること。internal_testの封印と既定の検証gateを維持する。今回の管理側編集は本報告書と管理書のみで、実装コードは変更していない。

## 40. S19-4d第2回監査（§39）への対応（2026-10-23 JST）

§39の残件R3a・R4aと§39.3の補足に対応した。変更は`Stage5/stage5/s519/comparison.py`と`Stage5/compare_stage5_s5_19_runs.py`だけである。S19-4eには着手していない。

### 40.1 対応箇所

| ID | 対応 | 箇所 |
| --- | --- | --- |
| S19-4d-R3a | `geometry_median`は早期returnをやめ、全3seedについて、共通集合（両側定義）、候補だけ未定義（C0で定義・候補で未定義＝既知の不通過）、C0だけ未定義、両側未定義、および共通集合がある場合の中央値差を先に集める。そのうえで既定の優先順で総合判定する：いずれかのseedに共通集合がなければ`undetermined`（判定不能。既知の不通過があるseedも`seeds_with_lost`に記録する）、そうでなく片側未定義（候補だけ未定義）のseedがあれば`deteriorated`、どちらもなければ3seed平均の中央値差≤0.05で判定する。判定はseedの並び順に依存しない。全seedで成立した場合の中央値差と3seed平均は従来と同じ式 | `comparison.geometry_median` |
| S19-4d-R4a | 新しい`seed_comparison`で、各指標について候補・C0のseed別の値、同seed差、その平均・標本SD・範囲・全値、未定義だった側とseedを出す。これをpooled Dice、point Recall、point Precision（報告項目。単独の拒否条件にはしない）、frame存在のRecall・Precisionに使う。TP0と遠隔FPにも候補・C0のseed値と差の集計（遠隔FPは両側の3seed平均も）を加えた。AP・Recall@FPR・macro Diceの集計（§38）は維持。P0幾何はseedごとに共通集合・片側／両側未定義の動画を`private`に、件数（共通・候補だけ未定義・C0だけ未定義・両側未定義）と中央値差、3seedの集計を通常の出力に持つ。macro Diceの除外動画は、どの側・seedで未定義だったかを`private`に保存する。共有JSONは`private`を全て除くので、件数と集計値だけが出る。入力失敗は§38のとおり評価不成立として別に扱い、ここでの未定義（幾何手法の未定義、Diceの両側空）と混同しない。未定義を0にしない | `comparison.seed_comparison`、`non_deterioration`、`_macro_on_common`、`geometry_median` |
| §39.3 | `compare_all`に`status`（`q_computable`：全9条件のQが算出できる、`all_runs_complete`、`all_required_values_established`：判定不能の候補がない、`formal_comparison_complete`：その両方、`not_complete_because`：理由）を追加した。順位は`formal_comparison_complete`のときだけ`formal`で順位番号を付け、それ以外は`provisional_descriptive`とする（全runと幾何記録がそろっても、必須値が未定義なら正式比較完了としない）。欠けた候補・判定不能の候補を除いて最終選択を確定しない契約は維持する。比較CLIの共有JSONにも`status`を出す | `comparison.compare_all`、`compare_stage5_s5_19_runs._shared_view` |

使わなくなった`_seed_mean_diff`は削除した。

### 40.2 構文確認

`python3 -m py_compile`を`Stage5/stage5/s519/`の全20ファイル、学習・推論・比較CLI、`evaluate_stage5_geometry.py`、`shared_schema.py`、`model_factory.py`に実行し成功した。`git diff --check`と変更fileの行末空白も問題なし。CLIの実行やtorch・numpyの処理はしていない。

### 40.3 4eの検証caseへの追加（§39.2）

- seed42に「C0で定義・候補で未定義」、seed100に「共通評価可能動画なし」を置いたcaseと、そのseedの割当てを入れ替えたcaseで、総合判定がどちらも`undetermined`で、既知の不通過がどちらも記録されること。全seedの状態（件数）が出力されること。全seedで成立した場合の中央値差・3seed平均が手計算と一致すること。
- pooled Dice、point Recall・Precision、frame存在Recall・Precision、TP0、遠隔FPの各指標で、seed値・差・平均・標本SD・範囲を手計算例と照合する。未定義のseedがある場合に差が未定義となり、0にならないこと。P0幾何・macro Diceの除外内訳がprivateに残り、共有JSONに動画対応が残らないこと。
- 全runがそろい必須値に未定義が残る場合に、`q_computable`は真でも`formal_comparison_complete`は偽で、順位が途中の記述になり、理由が出力されること。

### 40.4 依頼

§40の再監査をお願いしたい。S19-4dの受入と4eの着手判断を受けてから4eへ進む。


## 41. 第17回管理回答：S19-4d第3回静的監査・受入（2026-10-23 JST）

§40、修正コード・管理書を再監査した。**R3a・R4aの対応を確認し、S19-4dを実装・静的監査の範囲で受け入れる。** 実行検証の合格やS19-4全体の完了を意味しない。

### 41.1 再監査結果

| 項目 | 確認結果・判断 |
| --- | --- |
| R3a：seed順依存 | `geometry_median`が全3seedの状態を収集してから総合判定し、必要値の未定義と既知の不通過を両方記録する修正を確認。対応受入 |
| R4a：必須比較集計 | pooled Dice・point Recall／Precision・frame存在Recall／Precision・TP0・遠隔FPのseed値と差の集計、P0幾何・macro Diceの比較集合と除外理由を確認。point Precisionを単独の拒否条件にしていない。対応受入 |
| 共有情報 | 動画対応情報を`private`に保持し、共有出力から再帰的に除去する接続を確認。件数と集計値は共有に残す |
| §39.3：順位表示 | Q算出可否、run完備性、必須値の成立を分け、候補の必須未定義が残る場合に途中順位とする修正を確認 |
| 既受入の修正・Q4d-1 | §39.1のR1・R2と遠隔FPの確定定義・仕様同期を引き継ぐ。今回、定義や閾値を変更しない |

### 41.2 後続への非阻害補足

`formal_comparison_complete`は退化による保留候補があっても真になる。後続の表示・読取りでは、**評価・順位の成立と最終選択の確定を分け、最終判断には`final.status`を使う**こと。順位がformalという理由だけで採用確定・次段階への引渡しを行わない。4eでは評価成立・Q算出可能でも退化により`final.status=pending`となるcaseを確認する。これは今回の受入を妨げない補足である。

§40.3のseed割当て交換による判定不変性、各指標の手計算との照合、評価集合と除外内訳、未定義の保持、共有JSONからの動画対応情報除去、Q算出可否と必須値成立の区別を4eへ引き継ぐ。

### 41.3 確認範囲

管理側で`stage5/s519/`全20ファイル、学習・推論・比較CLI、幾何CLI、`shared_schema.py`、`model_factory.py`の計26ファイルのPython構文確認、launcherの`bash -n`、`git diff --check`が成功した。torch・numpy処理、CPU/GPU合成検証、CLI実行、実artifact・private・checkpoint読取り、学習は行っていない。

### 41.4 次の着手範囲

管理書を本回答に同期した。**今回の4d実装・修正・文書更新のコミット成功と作業ツリーがcleanであることを実装チャットが確認した後、S19-4eへ着手してよい。** 範囲は、既定の分割計画に基づく検証harness・合成fixture・専用input_checkと正式入口への接続の実装、構文確認・静的確認とする。比較・採否のA-CMP、4cの保存／復旧、4dの幾何・比較・共有出力、既存経路の回帰caseを対応付ける。

検証実行は既定のV0〜V3のgateと承認範囲に従う。S19-4全体の受入、CPU/GPU検証、実artifact・private読取り、正式学習の追加承認は行わない。internal_testの封印を継続する。今回の管理側編集は本報告書と管理書のみで、実装コードは変更していない。

## 42. S19-4eの分割計画と4e-1の実装結果（2026-10-23 JST）

§41を確認し、4dのコミット`466492d`と作業ツリーがcleanであることを確かめてから着手した。§41.2（評価・順位の成立と最終選択の確定を分け、最終判断には`final.status`を使う）は、A-CMP-7の期待case（`final_pending_with_formal_ranking`）として一覧に入れた。

### 42.1 S19-4eの分割

4eは、検証harnessの全体（V1・V2・V3とA-CMP）と専用input_checkを含み、量が多いため、次の小段階で実装し、段階ごとに構文確認・静的確認を行って報告する。順序は依存関係による（すべての検証scriptが4e-1の結果管理と比較器を使う）。承認範囲（§41.4：実装・構文確認・静的確認まで）は変えない。全段階の完了時に、S19-4全体として43IDとA-CMPの対応、S19-5（V0）の対象を固定する。

| 段階 | 内容 |
| --- | --- |
| 4e-1 | 期待case一覧（43IDの条件・fixture・段階への展開、A-CMPは別管理）、結果管理（results／invocations／summary、収集完了と全必須pass の分離）、比較器（F・G・Z・L・C・loss等価性）と自己検査 |
| 4e-2 | CPU stub backbone、合成H5・合成artifactのfixture、V1の各script（Config・key・初期化・動画・loss・sampler・保存／resume・推論の停止・評価指標・来歴・停止）と4c・4dの記録関係のcase、既存dummy testの回帰一覧 |
| 4e-3 | V2の各script（実PointNeXt・合成点群：位置・zero-init・勾配・負例・動画分離・resume・推論・容量） |
| 4e-4 | V3（実初期artifact照合、R-4）と専用`input_check`（Q4c-1、§31.3・§33.3）、学習CLIの`--input_check_record`による正式入口への接続 |
| 4e-5 | A-CMP-1〜12の合成fixtureと検証script |

### 42.2 4e-1の変更ファイル

| ファイル | 区分 | 内容 |
| --- | --- | --- |
| `Stage5/checks/dummy/s5_19_verify_common.py` | 新規 | 期待case一覧、結果管理、比較器、自己検査case一覧 |
| `Stage5/checks/dummy/check_dummy_s5_19_selftest.py`／`.sh` | 新規 | 比較器と結果管理の自己検査（CPU、合成tensorのみ）。V1の前提条件 |
| `docs/stage5/FILES.md` | 追記 | 上記の記載 |

### 42.3 期待case一覧（`expected_cases`）

- 43IDを、報告書§4.2の対応表（Q4によりV-INF-3はV1・V2の両方）に従って、条件（preset・seed・位置・境界値・負例）へ展開した。件数はV1 229、V2 122、V3 4。A-CMP-1〜12は43IDと別の一覧（67 case）で管理する。43IDがすべて一覧に現れることは自己検査（`R:catalog_covers_43_ids`）で確認する。
- 監査・管理回答で4eへ引き継いだcaseを、該当IDの条件として明示した。例：4cの保存・復旧（確定処理の各失敗地点、完了境界、`run_complete`後の`attempt_end`欠落、manifest連鎖・整理記録・現在bestの保護・`best_update`改変・`file_bytes`、checkpoint全payloadの`weights_only`読戻しと型検査）はV-SR-1・V-SR-3、4bの指標（動画別・層別・window不一致・空の層）と4dの幾何・遠隔FP（4区分の和・分類不能率・`diagnose-s519`のラベルとinventory）はV-INF-4、旧経路guardはV-INF-3、各error codeはV-STOP-1。A-CMPには§36.5の2c・2d、§37〜§41の欠測・入力失敗・必須未定義・seed順不変・`final.status=pending`を含めた。
- 一覧はcodeで固定し、そのSHA-256を全結果行に記録する。R-3の41ID・30起動は流用しない。

### 42.4 結果管理

- R-3と同じ形（S4-4）：1行1caseの`results.jsonl`、子processごとの`invocations.jsonl`（期待case・行範囲・終了code）、別fileの`summary.json`。各行はschema・harness版・一覧hash・run ID・段階・case・状態・理由・値・source hash・fixture hash・runtimeを持つ。非標準のJSON定数（NaN等）は読込みで拒否する。
- summaryは、**収集完了**（全期待caseが1回ずつ、schemaが正しい、行範囲と終了codeが整合）と、**全必須pass**（記録のみのV-CAP-2を除く全caseがpass）を別の項目で示す。fail・error・inconclusive・needs_review・not_runはpassに数えない。欠損・重複・未知caseを列挙する。
- 終了codeは、起動内の最も重い状態（error→fail→inconclusive→needs_review→not_run→passの順）で決める。

### 42.5 比較器（検証仕様§2・§7.1）

| 比較器 | 規則 |
| --- | --- |
| F | logits最大絶対差≤1e-5、loss相対差≤1e-6（参照0なら比較側も厳密に0）。非有限値は比較前にerror |
| G | L-1：`T=min(2e-4, max(1e-5, 2×noise))`、noise>1e-4は判定不能。key・shape→`None`とtensorの区別（0 tensorは`None`と一致しない）→有限性→参照0→全体相対L2≤T、parameter別≤1e-3（参照norm<1e-12なら比較側norm<1e-10） |
| Z | 指定したcontext経路の勾配がすべてtensorで厳密に0。`None`を0へ変換しない |
| L | L-a（確率最大絶対差≤1e-5）、L-b（label完全一致）、L-c（不一致点がすべて両経路で`p_femur∈[0.5−1e-5, 0.5+1e-5]`）。L-a・L-b成立でpass、L-cだけならneeds_review（自動の例外合格なし）、それ以外はfail |
| C | `margin_effective＝総メモリ−予備込み最大peak reserved−境界観測のallocator外使用≥総メモリの10%`。不正値はerror（0で補わない） |
| loss等価性 | float64の勾配で全体相対L2≤1e-12、参照norm0なら比較側も厳密に0。key・`None`・dtype・有限性を先に検査 |

自己検査（`SELFTEST_CASES`、33 case）は、R-3の自己検査に、片側`None`／他側0、label近傍・遠方、容量、loss等価性、結果管理（欠損・重複・未知・終了code不整合・not_run）、一覧の網羅を加えたもの。全caseがpassしなければV1へ進まない。

### 42.6 構文確認

`python3 -m py_compile`を新規2ファイルに、`bash -n`を`.sh`に実行し、成功した。torch・numpyを使う自己検査は実行していない。期待case一覧が43IDを網羅すること（件数を含む）は、stdlibだけで一覧を数えて参考として確かめた（S19-1の`derive_seed`のときと同じく、構文確認を少し超える参考の確認であり、合格の記録ではない。正式な確認は自己検査の`R:catalog_covers_43_ids`で行う）。`git diff --check`・行末空白も問題なし。

### 42.7 依頼

4e-1の静的監査をお願いしたい。監査の後、4e-2へ進む。


## 43. 第18回管理回答：S19-4e-1静的監査・修正依頼（2026-10-24 JST）

§42、新規3ファイルと関連仕様を監査した。4e-1〜4e-5の分割は依存関係に沿っており妥当である。一方、後続の全検証が使用する共通比較器・結果管理に以下の問題がある。**4e-1受入と4e-2着手はR1〜R4の修正確認まで保留する。** 以下は静的読解による指摘であり、自己検査や障害再現の実行結果ではない。

### 43.1 修正依頼

対象は主に`Stage5/checks/dummy/s5_19_verify_common.py`と自己検査`check_dummy_s5_19_selftest.py`である。

| ID | 根拠・影響 | 修正条件 |
| --- | --- | --- |
| S19-4e-1-R1 | `loss_equivalence`はshape一致を検査せずに引き算するためbroadcastが起きる。例えば同じkeyのfloat64 tensor `[1]`と`[1,1]`はshapeが異なっても差0でpassになり得る。broadcastできない不一致は意図した判定でなく例外となる | 各parameterのshape一致を演算前に検査する。key・None・dtype・有限性の契約も維持する。broadcast可能／不可能のshape不一致を自己検査に加え、どちらも明示的な不一致として検出する |
| S19-4e-1-R2 | `summarize`はstatus異常を`validate_record`で検出しても、その行のstatusで`by_status`を参照するため、未知statusやstatus欠落で集計自体が例外終了する。また`values`・`runtime`・fixture hash等の必須field・型を検査していない。invocationの範囲もbool・負値・逆転・範囲外を明示的に拒否しない | 不正行をproblemsへ記録してsummary生成を継続し、収集完了・全必須passを偽にする。必須fieldと型を検査する。fixture hash等の適用外は明示的に定義し、欠落と区別する。invocationは整数からboolを除き、`0 <= start <= end <= 結果行数`、連続性・期待ID・終了codeとの整合を確認する。未知／欠落status、必須field欠落・型異常、不正な行範囲を自己検査へ追加する |
| S19-4e-1-R3 | `compare_forward`は参照loss=0・比較loss≠0のとき、`compare_gradients`は参照norm=0・比較norm≠0のときに`math.inf`を返す。一方、`write_record`は`allow_nan=False`なので、その失敗結果をvaluesに入れると保存できない。自己検査は戻り値を文字列化するためこの接続不良を検出しない | 有限値の不一致はfailを維持し、比率は`null`と理由等、標準JSONで表現できる形にする。入力自体のNaN/Infによるerrorと区別する。比較結果を文字列にせずrecord化→書出し→読戻し→summaryまで通す自己検査を追加する。JSONのNaN/Infinity許可で回避しない |
| S19-4e-1-R4 | `gradient_threshold`は負のnoiseを受け付け、`compare_gradients`はNaNや規定範囲外の閾値を受け付ける。NaN閾値では全体相対誤差の`> threshold`が偽となり、parameter別基準には収まるが全体基準を超える差を見逃し得る | noiseが有限・非負、比較へ渡す閾値が有限かつ規定範囲内であることを検査し、不正値はerrorにする。L-1の式とnoise>1e-4の判定不能は維持する。負のnoise、NaN/Inf、範囲外閾値を自己検査に加える |

### 43.2 確認できた構成と後続への引継ぎ

43検証IDとA-CMPを別管理するcase一覧、収集完了と全必須passの分離、L-cを自動合格にせず`needs_review`とする処理、遠隔FP・保存／復旧境界・採否判定のcase引継ぎを確認した。ただし、**IDの網羅は各caseの実装・実行・合格を意味しない。** 4e-2以降でcaseと実際のfixture・検査処理を対応付け、全段階完了時に43IDとA-CMPの接続を確認する。

R1〜R4の負例を追加する際は、`SELFTEST_CASES`、case件数、報告書・管理書の記載を同期する。自己検査の成功を正式検証全体の合格と混同しない。既定の実装範囲と検証実行gateは変えない。

### 43.3 確認範囲と次の依頼

直前の監査で管理側も、新規Python2ファイルの構文確認、`check_dummy_s5_19_selftest.sh`の`bash -n`、`git diff --check`の成功を確認した。torch・numpyを使う自己検査、CPU/GPU合成検証、CLI実行、実artifact・private・checkpoint読取り、学習は行っていない。

実装チャットはR1〜R4の対応と自己検査caseの追加を報告し、管理書を同期して再監査を依頼すること。internal_testの封印と既定の検証gateを維持する。今回の管理側編集は本報告書と管理書のみで、実装コードは変更していない。


## 44. S19-4e-1監査（§43）への対応（2026-10-24 JST）

§43を確認し、R1〜R4を`s5_19_verify_common.py`と`check_dummy_s5_19_selftest.py`で修正した。4e-2には着手していない。

### 44.1 修正内容

| ID | 修正 | 追加した自己検査case |
| --- | --- | --- |
| S19-4e-1-R1 | `loss_equivalence`：key→`None`→**shape**→dtype→有限性の順に、引き算の前に各parameterのshape一致を検査し、不一致は`fail`（`grad_shape`）とする。key・`None`・dtype・有限性の契約は変えない | `E:shape_broadcastable_mismatch`（`[1]`と`[1,1]`）、`E:shape_non_broadcastable_mismatch`（`[3]`と`[4]`）。どちらも`fail`・`grad_shape`で、例外にならない |
| S19-4e-1-R2 | `validate_record`：必須14 fieldの欠落・未知fieldを列挙する。`reasons`は文字列のlist、`values`・`runtime`はdict、`fixture_sha256`は64桁hexか明示の`"not_applicable"`（`FIXTURE_NOT_APPLICABLE`）で、欠落や`None`は不正とする。`make_record`は`fixture_sha256`と`runtime`を必須引数にした（適用外も明示的に渡す）。`summarize`：不正行は`problems`に記録して集計を続け、`by_status`に入れず`invalid_lines`に列挙する。その行があれば収集完了・全必須passはどちらも偽。invocationは`line_start`・`line_end`・`exit_code`を整数（boolは除く）とし、`0 <= start <= end <= 結果行数`、未知の終了code、連続性、期待ID、終了codeとの整合を検査する | `R:summary_unknown_status`、`R:summary_missing_status`、`R:summary_missing_field`（`runtime`欠落）、`R:summary_field_type`（`reasons`が文字列／非文字列要素、`values`がlist、`runtime`が`None`）、`R:summary_line_range_bool`（`line_start`・`exit_code`がbool、`line_end`がfloat）、`R:summary_line_range_negative`、`R:summary_line_range_reversed`、`R:summary_line_range_beyond`、`R:fixture_not_applicable_vs_missing`（`None`・空・63桁・非hexを`make_record`が拒否、行のfield欠落と`None`を区別して検出、`"not_applicable"`の正常行は全必須pass）。各caseは、summaryが例外にならないこと、両方の判定が偽になること、期待したproblemが出ることを確認する |
| S19-4e-1-R3 | `compare_forward`：参照loss=0で比較loss≠0なら`fail`（`loss_zero_reference_mismatch`）、`loss_rel`は`null`。`compare_gradients`：参照norm=0で比較norm≠0なら`fail`（`grad_total_zero_reference`）、`grad_total_rel`は`null`。入力のNaN/Infは比較前の`error`のままで、有限値の不一致（fail）と区別する。`make_record`は`allow_nan=False`かつ`default=str`なしでdumpを試し、非有限値や非JSON値を含むrecordを作らない（`write_record`も`default=str`を外した）。JSONのNaN/Infinityは許可しない | `R:record_roundtrip_zero_reference`：2つの比較結果（上の2つのfail）を文字列化せずに`values`へ入れ、record化→書出し→読戻し→summaryまで通す。読み戻した比率が`null`で、収集完了は真、全必須passは偽、fail件数は2であることを確認する。`values`に`inf`を入れた`make_record`が拒否されることも確認する。既存の`F:loss_zero_reference_exact`は、新しい理由名と`loss_rel=null`で判定するようにした |
| S19-4e-1-R4 | `gradient_threshold`：noiseが数値（boolは除く）・有限・非負でなければ`error`（`noise_non_finite`／`noise_negative`）。`compare_gradients`：閾値が数値・有限・`[T_MIN, T_MAX]`内でなければ、比較前に`error`（`threshold_invalid`）。L-1の式とnoise>1e-4の判定不能は変えない | `G:negative_noise_error`、`G:non_finite_noise_error`（NaN・±Inf・`None`・bool）、`G:threshold_nan_error`（NaN・Inf・`None`・bool）、`G:threshold_out_of_range_error`（`T_MIN/2`・`2·T_MAX`・0・負値はerror、境界値`T_MIN`・`T_MAX`はpass） |
| 補足 | `compare_forward`は、lossを片側だけ渡されたとき（`float(None)`で例外になっていた）を`error`（`loss_one_sided`）とした | `F:loss_one_sided_error` |

### 44.2 自己検査の件数

`SELFTEST_CASES`は33から50 caseになった（R1 2件、R2 9件、R3 1件、R4 4件、補足1件）。自己検査scriptが登録する名前と一覧が一致することは、stdlibで両方の文字列を抽出して確かめた（参考の確認で、合格の記録ではない）。一覧外・未実行のcaseは自己検査のsummaryで`unknown`・`missing`になりfailする。自己検査のpassは比較器と結果管理の前提条件であり、正式検証全体の合格ではない。§43.2のとおり、43IDの網羅は各caseの実装・実行・合格を意味しない。

### 44.3 確認範囲

`python3 -m py_compile`を2ファイルに、`bash -n`を`.sh`に実行し、成功した。`git diff --check`・行末空白も問題なし。torch・numpyを使う自己検査は実行していない。実機での確認コマンド：

```bash
bash checks/dummy/check_dummy_s5_19_selftest.sh; echo "exit=$?"
```

CPU/GPU合成検証、実artifact・private・checkpoint読取り、学習は行っていない。

### 44.4 依頼

R1〜R4の再監査をお願いしたい。受入後に4e-2へ進む。


## 45. 第19回管理回答：S19-4e-1再監査・受入（2026-10-24 JST）

§44、修正コード・追加自己検査・管理書を照合した。**R1〜R4の対応を確認し、S19-4e-1を実装・静的監査の範囲で受け入れる。** 今回の受入は自己検査の実行合格、正式検証の合格、S19-4e全体の完了を意味しない。

### 45.1 再監査結果

| 項目 | 確認結果・判断 |
| --- | --- |
| R1：loss等価性のshape検査 | 演算前のshape検査と、broadcast可能／不可能な不一致を`grad_shape`として検出する自己検査を確認。対応受入 |
| R2：結果管理 | 不正行をproblemsへ記録して合格集計から除外する処理、必須field・型・fixture適用外の明示、invocationの整数型・範囲・連続性・期待ID・終了code検査を確認。対応受入 |
| R3：失敗結果のJSON保存 | 参照0の有限な不一致をfailと比率nullで表現し、入力の非有限値errorと区別する修正を確認。比較結果を文字列化せずrecordへ入れ、書出し・読戻し・summaryまで通す自己検査を確認。対応受入 |
| R4：noise・閾値検査 | 負のnoise、非有限値、不正型、規定範囲外閾値を比較前に拒否し、境界値を含む自己検査を追加したことを確認。対応受入 |
| 補足 | forward lossが片側だけ指定された場合の`loss_one_sided`への対応と自己検査を確認 |

自己検査を50 caseへ更新したことと管理書への同期を確認した。**50 caseは未実行であり、50件の合格を確認したという意味ではない。** 43検証IDの網羅と各caseの実装・実行・合格を区別する契約も維持する。

### 45.2 確認範囲

管理側でも新規Python2ファイル（`s5_19_verify_common.py`、`check_dummy_s5_19_selftest.py`）の構文確認、`check_dummy_s5_19_selftest.sh`の`bash -n`、`git diff --check`が成功した。torch・numpyを使う自己検査、CPU/GPU合成検証、CLI実行、実artifact・private・checkpoint読取り、学習は行っていない。

### 45.3 次の着手範囲

本回答に管理書を同期した。**S19-4e-2の実装へ着手してよい。** 範囲は§42.1のCPU stub backbone、合成H5・合成artifactのfixture、V1の各script、4c・4dの記録関係のcase、既存dummy testの回帰一覧の実装・構文確認・静的確認とする。4e-1のcase一覧・結果schema・比較器と接続し、実装したcaseと残るcaseを明示する。

自己検査および後続検証の実行は既定のgateと承認範囲に従う。本回答はCPU/GPU検証、実artifact・private読取り、正式学習の追加承認ではない。internal_testの封印を継続する。今回の管理側編集は本報告書と管理書のみで、実装コードは変更していない。


## 46. S19-4e-2の実装結果（2026-10-24 JST）

§45を確認して着手した。4e-1の3ファイル（`s5_19_verify_common.py`、`check_dummy_s5_19_selftest.py`／`.sh`）は作業ツリー上で未コミットのままで、4e-2はその上に追加している。承認範囲（実装・構文確認・静的確認）は変えていない。V1・自己検査・回帰のいずれも実行していない。

### 46.1 変更ファイル

| ファイル | 区分 | 内容 |
| --- | --- | --- |
| `Stage5/checks/dummy/s5_19_v1_fixtures.py` | 新規 | FX-STUB、合成H5、合成初期artifact、合成CLI run（`SyntheticRun`）、run directoryの複製 |
| `Stage5/checks/dummy/s5_19_v1_support.py` | 新規 | case結果・停止codeの判定・登録の共通部 |
| `Stage5/checks/dummy/s5_19_v1_cases_model.py` | 新規 | V-CFG・V-KEY・V-INIT・V-ADP-2/4・V-GRAD-5・V-VID |
| `Stage5/checks/dummy/s5_19_v1_cases_train.py` | 新規 | V-LOSS・V-SMP・V-SR-1・V-SR-3・V-PROV-1 |
| `Stage5/checks/dummy/s5_19_v1_cases_eval.py` | 新規 | V-INF-3/4/5・V-STOP-1 |
| `Stage5/checks/dummy/check_dummy_s5_19_v1.py`／`.sh` | 新規 | V1 runner（1 process 1 ID）とlauncher（自己検査gate、invocation記録、summary） |
| `Stage5/checks/dummy/check_dummy_s5_19_regression.sh` | 新規 | 既存dummy testの回帰一覧（10件） |
| `docs/stage5/FILES.md` | 追記 | 上記の記載 |

本番コード（`stage5/`、学習・推論・評価CLI）は変更していない。

### 46.2 FX-STUB（CPUのstub backbone）

実施計画（「CUDA専用custom opを無理にCPUで再現しない」）に従い、FPS・ball query・three_nn等をCPUで書き直すことはしていない。代わりに、**検証processの中だけ**で、custom opに到達するOpenPointsの2つのmethodをclass単位で置き換える。

| 置換 | stubの処理 |
| --- | --- |
| `PointNextEncoder.forward_seg_feat` | 既存と同じlist構成（p・fは長さ6、`p[1] is p[0]`、各SAで`N//4`点）。点は先頭`N//4`点を取る索引の間引き（FPSと同じ点数）、特徴は専用CPU generatorで作る固定射影（global RNGを使わない、登録しないのでstate keyは増えない）で32/64/128/256/512ch。stem出力をencoderの最初のparameterの有界な関数で拡縮し、区間Aが学習parameterに依存するようにした |
| `FeaturePropogation.forward`（補間の枝） | three_nn／three_interpolateの代わりに索引による拡大を行い、そのmoduleの既存convsへ渡す |

それ以外はすべて本番の実装で動く：`S519Segmentor`の構築（OpenPoints module、state key、S5-19 context）、adapter、区間A／B、fusion、decoderのconv、SegHead、loss、trainer、run記録、checkpoint、推論・評価。さらにcustom opの`Function.forward`を「到達したら例外」に置き換え、stubが覆っていない経路に入れば必ず止まるようにした。FX-STUBの数値はPointNeXtの結果として扱わない（実backboneはV2）。

### 46.3 合成fixtureと合成CLI run

- **合成H5**：teacherの配置（`point_cloud`／`annotation`）。identityは`20990101_<6桁>_1`の合成値で、実動画名は使わない。1 frame 100点で、8 frameは1 window（800点）、24 frameは3 window（1600/1600/800点、overlapあり）、0 frameはM=0の動画になる。labelは混在／全ignore／全背景／全陽性を選べ、NaN特徴の動画も作れる。
- **合成初期artifact**：固定global seedで構築したC0の`pointnext.*`（seedは構築後に元へ戻す）。負例は保存済みartifactを読み、key・shape・dtype・値を変えて保存し直す。
- **合成CLI run**（`SyntheticRun`）：`train_stage5_s5_19.main`をCPUでそのまま実行する。置き換えるのは`_inputs`（list・split契約・role許可一覧。合成値のhashを返す）と初期artifactの期待hashの2点だけで、どちらもV3／`input_check`（4e-4）で実データに対して確認する事項である。それ以外の記録・再開・確定処理は本番の経路になる。
- run directoryの複製では、書き換えないcheckpointをhard link、追記・置換されるledger・retention・pointer等を通常の複製にしている。
- fixture hash：h5pyはファイルに作成時metadataを書くので、H5のbyteではなく、全V1 fileのSHA-256と検証IDから決まる値を記録する。fixtureを使わないID（V-CFG-1/2、V-KEY-1、V-INIT-1a/1c/2/3、V-INF-5）は`not_applicable`を明示する。

### 46.4 runnerとlauncher

- **1 process 1検証ID**（検証仕様§4、R-3の形）。`ids`・`list-ids`・`run`・`not-run`・`summarize`・`coverage`の6 mode。
- 結果行は元のstdoutの複製へ書き、case実行中はfd 1をstderrへ向ける。学習CLIの表示やlibraryの出力が`results.jsonl`へ混ざらない（V-SR-3では`--verbosity normal`のresumeも行うため）。
- 各行は4e-1の`make_record`で作る（標準JSONのみ。非有限値が残っていればerrorへ変換し、隠さない）。case内の例外とsetupの失敗はerror、検査の不成立はfail、L-1のnoise>1e-4はinconclusiveのまま。
- `source_sha256`は、harness・S5-19 package・casesが通る本番コード（学習・推論・評価CLI、model、Dataset、評価・幾何、OpenPointsのpointnext.py）のSHA-256。
- launcherは新しい`../.tmp/s5_19_verify/v1_runs/<UTC>/`を作る（既存なら停止）。まず4e-1の比較器自己検査を実行し、失敗すればV1の全caseを`not_run`（`comparator_selftest_failed`）として書く。成功すれば30IDを順に子processで実行してinvocationを記録し、summaryを別fileに書いてから4 fileを読取り専用にする。作業fileは最後に消し、4 fileのSHA-256を表示する。終了codeは、0＝全件収集かつ全必須pass、4＝収集済みだが未合格あり、2＝収集不完全。

### 46.5 caseの対応（V1：30ID、229 case）

| ID（case数） | 実装した検査 |
| --- | --- |
| V-CFG-1（9） | spec・active spec・checkpoint方式・作成module・C2のblock順・初期化仕様版を、Policy §4.1・§5の値（テスト側に独立に記述）と照合 |
| V-CFG-2（10） | 未知preset、同値／別値の上書き、seedの範囲外・bool・float、headの不整合、specの型（float・int・bool・初期値以外）の停止。radius／nsampleだけを変えた構築でweight shapeが同じままhashが変わること、active.backboneに継承構成が入りhashへ反映されること |
| V-KEY-1（9） | S5-18と同じ継承値で独立に構築したmodelとの`pointnext.*`のkey・shape・dtype・順序の一致、新規keyが`s519_context.*`だけ（C0はなし）、parameter数がPolicy §5.5の式（テスト側で再記述）と一致、contextのbufferなし |
| V-KEY-2（10） | 合成artifactの正常読込み（値の一致・contextが変わらない）、欠損file・hash不一致・key欠損・`s519_context.*`の余分なkey・shape・dtype・非有限値・形式不正の各停止。停止時にmodelが変わらない（部分読込み・randomへの代替なし）、metadataはkeyとして扱われない |
| V-INIT-1a（3）／1b（3）／1c（1） | seed別：C1-kとC2-kのtokenizer・fusion、位置3と4、C2 blockの4位置の一致（Dsが違えば異なるという対照つき）／artifact読込み後の`pointnext.*`と固定部分（conv2・MHA bias＝0、LNのγ＝1・β＝0）が全preset・全seedで一致／乱数部分の集合hashが全8条件で3 seed互いに異なる |
| V-INIT-2（3） | 構築順の逆転・他presetの構築後でも同じ初期値。context presetの構築でglobal RNGの消費がC0と同じ、context自体の構築はglobal RNGを消費しない（torch・NumPy・Python） |
| V-INIT-3（8） | テスト側で独立に書いた規範の生成器（derive・生成順・分布）と実装の初期値の完全一致（tokenizer 32/256/512、fusion conv1 32/256/512は`[out,in]`のview、C2のpacked in_proj（Xavier）・out_proj・FFN）、Conv1dのweightの配置。値域の確認は補助扱い |
| V-ADP-2（4） | 位置1〜4のsource／target shape、区間Aのtuple長、位置4ではsourceがFP1前のSA3でtargetがFP1と一致、段階再開と既存の段階経路のlogits一致（F） |
| V-ADP-4（18） | 9 preset×N=255／767の停止codeの区別と、backbone（stub）が呼ばれる前に止まること |
| V-GRAD-5（5） | 非有限の入力（backboneより前）・logits・loss（有限logitsからの和のoverflow）・勾配（trainerのclip）の各停止、比較器が非有限値を比較前にerrorにすること |
| V-VID-1（9） | 動画Aを固定し、同じgroupで先に処理する動画Bの窓数・特徴を変えても、Aのlogitsが一致（F）、S_Aだけの勾配が一致（G。閾値はAの3回反復で測ったnoiseからL-1で算出）。Bを含むgroup Zは変わること、A自身を変えればlogitsが変わること（感度）も確認 |
| V-VID-2（10） | 各preset：M=0の動画が索引・訪問・groupに残り、forwardもsoftmax（mix）も実行されず、loss寄与0・予測点0として記録される。全動画空：Datasetが拒否し、`VideoIndex`は`video_all_empty`で停止 |
| V-VID-3（8） | M=1でmixが[1,d]で1回、fusionが1回呼ばれ、手で再現した経路とlogitsが一致（F）、fusionを飛ばした経路とは一致しない（非0 fusionで確認）、C1ではmeanがtokenと一致 |
| V-VID-4（9） | 点入力を固定し`labels`・`valid_mask`だけを変えたときlogitsの差が厳密に0 |
| V-VID-5（3） | 窓の順・`window_id`・ordinal・`point_indices`・frame範囲がDatasetの展開（frame_windowsで独立に計算）と一致、M=0の動画の訪問、索引の不整合3種（範囲外・window id重複・metadata不一致）の停止 |
| V-LOSS-1（3） | C0・C1-1・C2-4（非0 fusion）をfloat64にし、trainerの動画別backward＋Z_G事後除算と、ΣS/ΣZの直接勾配を`loss_equivalence`（≤1e-12）で比較。clip係数は両側へ同じに適用し、float32の入力検査はfloat32の写しに対して行う（V-LOSS-1だけの検証用patch） |
| V-LOSS-2（10） | Policy §3.4の10項目（Z_G=0のskip、混在、Kの境界、端数Batch、端数group、epoch境界、clip 1回→step、scheduler・counter、非有限は停止でありskipではない、epoch全体のZ=0の停止）。groupの構成はsampler順から教師なし動画の位置を決めて制御し、visit・forward・clip・stepの順序を記録して確認する。端数groupの勾配は、自身のS/Zの参照勾配とG（T_MIN）で照合する |
| V-LOSS-3（4） | overlapの各出現がSとZに入ること（重複除去した値と区別）、教師なしwindowが0の項としてgraphに残りcontextにも入ること、大きなlogitsでも0のまま有限、labelsのshape（`[N,1]`・平坦）の拒否 |
| V-LOSS-4（2） | group内でstepしないこと（event列の完全一致）、clipは除算後に1回（clip時の勾配とS_G/Z_Gの参照のG照合） |
| V-SMP-1（3）／V-SMP-2（1） | 9 presetで2 epochの訪問順・groupが同一でsampler順と一致、seedが違えば順が異なる、module構築やglobal RNG消費の影響を受けない／20 epochが置換、各動画1回、windowを間引かない |
| V-SR-1（7） | 4c・§33〜§35の引継ぎ。C0とC2-4：中断しない4 epochと「2 epochで停止→resume」の3・4 epoch目で、model・optimizer・counter・履歴・best・sampler・epoch record・RNG・データ順とgroup・validationが一致。epoch1完了前の失敗からの再開始（不完全epochの退避、中断しないrunとの一致）。epoch20の確定処理を、manifest後・pointer後・`aux_best.json`後で失敗させ、再実行で完了し再学習しないこと、中断しない完了runと`aux_best`・pointerが一致すること。`run_complete`後の`attempt_end`欠落でも完了扱いで、resumeは「完了済み」で停止 |
| V-SR-3（31） | 構造hash、同shapeのradius／nsample（要求側と再構築側）、学習契約（class weight・K・lr・seed・split identity・num_workers）、optimizer（設定・maximize・未知option、正常な読戻しの対照）、epoch境界でない／manifestなし、他epochの正しいrecordへの差替えと順序が再現されないrecord、出力先・表示冗長さだけの変更は許可（関数と実CLI resume）、sampler stateの型、要求seedのfloat、specの未知field・experimental、checkpoint tensorのdtype・NaN、全payloadのweights_only読戻しと型の拒否（OrderedDictの`_metadata`は許可）、manifest連鎖・整理記録・現在bestの整理・`best_update`・`file_bytes`（負・bool・不一致）の改変検出、完了済みrunの拒否、`aux_best`不一致での停止、固定契約のdeep copy。setupで、変更しない要求のresume成功（正の対照）を確認する |
| V-PROV-1（3） | 新規開始：run.jsonとcheckpointの要求Config・有効Config・学習契約とhash（再計算で一致）、初期state hash（方式・torch版）、初期化仕様版、初期artifact hash、code（git・source hash）、runtime、ledger。resume：run.jsonが変わらず、元のcode・runtimeを保持したまま`resumed_code`・`resumed_runtime`を記録。評価の来歴：epoch5の評価directoryのgeneration・producer・checkpoint hashの連鎖・run hash・split manifest・window・gitと`verify_evaluation_directory`の成功。S5-19はrun構成を`run.json`とcheckpointの`config`に持ち、`config.json`はない（値に注記） |
| V-INF-3（11） | 8 context preset：保存checkpointから保存presetを再構築して推論し、元のmodelの推論と票数が一致、確率・labelがL基準でpass、記録hashとの不一致で停止。保存・要求のwindow不一致、Datasetのwindow設定の型（float・bool・int・mode）の停止、旧loaderの拒否 |
| V-INF-4（19） | 4b・4dの引継ぎ。同点scoreのAP（7/12）、FPR動作点の全陰性点、Dice・P/Rの未定義、pooledとper-video macro（8/15と13/24）、未定義動画の件数（0で埋めない）、window不一致の動画別内訳と動画平均の平均・中央値、2票以上の点がない場合、空・教師なしの層、単一classの動画、既存の`evaluate_stage5.predict_h5`との一致（窓構成・票数はE、確率・labelはL）、M=0動画の評価記録、遠隔FP（4区分、遠隔＝far＋absent、総和＝総FP、分類不能率と総FP=0の未定義）、diagnose-s519のlabel規則・別名の拒否、合成worldでのdiagnose-s519実行によるinventory（固定validation集合の分割：解析・M=0・入力失敗） |
| V-INF-5（3） | 2列argmax：`[0.5,0.5]`→background、`[0.4999999701976776,0.5]`→femur（単列`p>0.5`とは異なる結果になることも確認）、`[0.5,0.4999999701976776]`→background |
| V-STOP-1（10） | 構築検査（dropout・BatchNorm・MHA dropout）、小window・shape・dtype、位置（bool・範囲外・float・文字列、encoder前）、区間Aの状態・再開段、Config、初期artifact、resume（構造・契約・保存された固定値・設定変更・境界・epoch不一致・RNG）、記録（既存・型・非連続・run identity）、資源（RAM・diskと、実CLIがepoch境界で保留して終了code 3）、旧loaderのmarker 4種 |

**実装したcaseと残るcase**：V1の期待case一覧（30ID・229 case）は全件に実装がある（`coverage` modeで静的に確認できる）。V1内で未実装のまま残したcaseはない。V1以外は後続段階：V2の122 caseは4e-3、V3の4 caseと`input_check`・`--input_check_record`は4e-4、A-CMPの67 caseは4e-5。ただし、**実装は実行でも合格でもない**。V1は未実行で、全caseの結果は実機での実行による。

### 46.6 検証用patchの一覧（明示）

本番コードは変えず、次のpatchを検証processの中だけで使う。いずれもcaseの値に明記している。

| 対象 | 使うcase | 理由 |
| --- | --- | --- |
| OpenPointsの2 method（FX-STUB）、custom opは到達時に例外 | forwardを行うcase | CPUでcustom opを再現しない |
| `train_stage5_s5_19._inputs`、初期artifactの期待hash | CLIを使うcase | 合成入力（split契約・roleはV3／`input_check`の範囲） |
| `check_window_input`へfloat32の写しを渡す | V-LOSS-1のみ | float64で集約の等価性を比べるため |
| `BACKBONE_KWARGS`のradius／nsample | V-SR-3 radius_nsample | 同じshapeで構成の違う再構築を作るため |
| 一度だけ失敗させる差込み（`predict_split`、`_finalize`、`_expected_aux`、`run_complete`の記録、`check_resources`） | V-SR-1、V-STOP-1 | 指定した失敗地点・資源不足を作るため |
| 訪問・forward・clip・stepの記録 | V-LOSS-2/4、V-SMP | 順序・回数の確認 |
| 非0 fusion（`set_nonzero_fusion`） | V-VID-1/3/4、V-LOSS-1/3、V-INF-3 | contextをlogitsへ届かせるため（検証仕様§7.2。学習開始時のzero-initは変えない） |

### 46.7 既存dummy testの回帰一覧

`check_dummy_s5_19_regression.sh`は、S5-19が`stage5/s519`の外で変更・拡張したコード（`evaluate_stage5_geometry.py`のdiagnose-s519、`shared_schema.py`の`s5_19_geometry_spec`、`model_factory.py`のS5-19 guard）と、全shell scriptの構文を対象に、次の10件をそのまま実行し、終了codeを記録する。shell syntax、geometry_core、geometry_cli_guard、geometry_supplement、s5_18_geometry_producer、s5_18_shared_schema、s5_18_compare、s5_18_val_agreement、s5_18_evaluator_provenance、s5_18_val_aggregation。この一覧の成功はV1の合格ではない。

### 46.8 確認範囲

- `python3 -m py_compile`を新規Python 6ファイルに、`bash -n`を新規`.sh` 2ファイルに実行し、成功した。
- stdlibだけの静的照合（参考の確認で合格の記録ではない）：登録された検証IDがV1の30IDと過不足・重複なく一致し、229 caseの条件名がすべてcaseの分岐に現れる（単一条件の3IDは分岐なしで処理）。
- `git diff --check`・行末空白も問題なし。
- torch・numpyを使う実行（自己検査・V1・回帰）、CPU/GPU合成検証、実artifact・private・checkpointの読取り、学習は行っていない。

実機での確認コマンド（実行は既定のgateと承認に従う）：

```bash
bash checks/dummy/check_dummy_s5_19_selftest.sh; echo "exit=$?"
bash checks/dummy/check_dummy_s5_19_v1.sh; echo "exit=$?"
bash checks/dummy/check_dummy_s5_19_regression.sh; echo "exit=$?"
```

### 46.9 確認をお願いしたい点

- **Q4e2-1（FX-STUBの範囲）**：V1の「stubのbackbone」を、§46.2の形（OpenPointsのmoduleとparameterは本物、custom opに到達する2 methodだけを置換）としてよいか。backbone全体を独自stubへ置き換える案と比べ、S5-19のadapter・区間A／B・state keyを本番どおり通せる。
- **Q4e2-2（合成CLI runの置換範囲）**：V1で学習CLIを通すcaseに限り、`_inputs`と初期artifactの期待hashを合成値へ置き換えてよいか（split契約・role・実artifactはV3と`input_check`の範囲）。

### 46.10 依頼

4e-2の静的監査をお願いしたい。受入後に4e-3（V2）へ進む。


## 47. 第20回管理回答：S19-4e-2監査・判断依頼への回答（2026-10-25 JST）

### 47.1 結論と確認範囲

**S19-4e-2の受入は保留する。** FX-STUBと合成CLI runの方式は採用可だが、§47.3の修正と再検証を必要とする。4e-3（V2）への移行承認も保留する。

§46、関連実装・検証仕様・管理書、およびユーザー提示の検証ログ[`.tmp/log_261025.log`](../../../.tmp/log_261025.log)と保存済みJSONを照合した。以下はユーザーによる実機実行の記録を管理側で監査した結果であり、管理側がテストを実行したものではない。§46の「未実行」は提出時点の履歴として保持する。

### 47.2 検証結果と来歴の照合

| 検証 | 確認結果 |
| --- | --- |
| 比較器自己検査 | 50件成功。V1 launcher内の自己検査gateも成功 |
| V1：30 ID・229 case | 229件収集、228 pass・1 fail、終了code 4。`collection_complete=true`、`all_required_pass=false`。欠落・重複・未知case・不正行・収集上のproblemsなし |
| 既存回帰検査 | 10件成功、終了code 0 |
| source照合 | V1の全結果行が同じsource hashを保持し、記録対象50ファイルのSHA-256が現在のファイルとすべて一致 |

V1記録は[`.tmp/s5_19_verify/v1_runs/20261025T102501Z/`](../../../.tmp/s5_19_verify/v1_runs/20261025T102501Z/)、回帰記録は[`.tmp/s5_19_verify/regression_runs/20261025T102603Z/regression.jsonl`](../../../.tmp/s5_19_verify/regression_runs/20261025T102603Z/regression.jsonl)。V1の`selftest.jsonl`・`results.jsonl`・`invocations.jsonl`・`summary.json`のSHA-256は提示ログと一致した。回帰記録もログの10件成功と整合している。

唯一のfailは`V-LOSS-3:overlap_occurrences`の`overlap_present`である。記録値は`z_v=1927.5582885742188`、`z_manual=1927.5582665540278`、`z_deduplicated=1449.9578839950264`。`s_counts_every_occurrence`と`z_counts_every_occurrence`は成功している。現時点の失敗はテスト側のwindow数の期待値に起因し、本番lossの重複寄与計算の不具合を示すものではない。ただし、失敗をpassへ読み替えず、修正後の新runで確認する。

### 47.3 修正依頼

| ID | 指摘・根拠 | 対応内容 |
| --- | --- | --- |
| S19-4e-2-R1 | `s5_19_v1_cases_train.py`の`loss_3`が24 frameに対して`len(batches)==3`を要求している。現行`generate_frame_order_windows`は最終frame到達時に終了するため、サイズ16・stride8では`[0–15]`と`[8–23]`の2 windows（各1600点）となる。§46.3、fixtureのコメント・`SyntheticRun`の説明にも同じ誤認がある | テスト期待値と説明を2 windowsへ修正する。本番window生成規則は変更しない。window数・範囲・重複点数を独立に検査・記録し、S・Zの各出現の寄与と重複除去との差の検査を保持する |
| S19-4e-2-R2 | `s5_19_v1_cases_model.py`の`vid_1`はcheckpointあり3回でnoiseを測定しており、検証仕様の「checkpointなし3回・3組」と一致しない。また比較器の結果から`grad_total_rel`を取得する際の`or 0.0`が、欠落・nullをnoise 0に変換し、構造不一致・非有限値等の異常を隠す余地がある。`s5_19_v1_cases_train.py`のV-LOSS-2 item5とV-LOSS-4もnoise測定なしで`T_MIN`を使用している | G基準を使う各条件で、同じstate・入力を固定したcheckpointなし3回・3組からL-1のnoise・Tを求める。比較器の異常と欠落・nullを0へ変換せず、error／不成立・inconclusiveを適切に伝播する。noiseが上限超過なら合格を出さない。比較用のcheckpoint経路とnoise測定経路を区別し、測定値・判定根拠を結果に残す |
| S19-4e-2-R3 | `s5_19_v1_fixtures.py`の`fixture_identity`はソースと検証IDのhashだが、`fx.build`から構築するbackboneの初期値にはglobal RNGが使われる。runnerではそのseedを固定していないため、同じfixture hashでも初期stateが異なる可能性がある。固定seedで作る合成初期artifactとは別の問題である | 検証用seedを明示・固定し、fixtureの再現性を補強する。生成レシピのhashと、実際の初期state・入力内容を識別するhashを区別して記録することを推奨する。H5の作成時metadataを避ける場合はdatasetの値・shape・dtypeをhash対象とする。RNG消費を検証するcaseの意図を壊さず、本番初期化契約は変更しない |
| S19-4e-2-R4 | §46と管理書の「未実行」は提出時点の状態で、今回提示された実行結果をまだ反映していない | 提出時点の履歴を保持し、今回のrun ID・結果・失敗原因・修正後の再検証状況を追記する。管理書は現行状態とメタ情報を同期する。収集完了・全必須合格・実装受入・正式検証gate通過を区別する |

### 47.4 §46.9への回答

| 判断依頼 | 管理判断 | 適用範囲・留保 |
| --- | --- | --- |
| Q4e2-1：FX-STUBの範囲 | **採用可** | 検証process内でOpenPointsの2 methodを置換し、実module・state key・adapter・context・decoder conv等を通す現在の方式を採用する。encoderの大部分の演算とparameter勾配は確認対象外であり、CPU stubの成功を実PointNeXtの数値・勾配・性能の成立と扱わない。実backboneの確認はV2に残す |
| Q4e2-2：合成CLI runの置換範囲 | **採用可** | V1の合成CLI検査に限定し、`_inputs`と初期artifactの期待hashを合成値へ置き換える方式を採用する。合成runの成功はsplit契約・role・実artifactの検証通過を示さない。それらはV3／`input_check`で確認する |

方式の採用と4e-2の受入は別判断である。Q4e2-1/2の採用によって§47.3の修正依頼を免除しない。

### 47.5 再検証と次段階

修正後は既存結果を上書きせず、新しいrunで自己検査gateを含むV1を再実行し、全229 caseの結果・invocation・summary・source hashを提示して再監査を依頼する。今回の回帰10件成功は記録として保持し、修正の影響範囲に応じて必要な回帰を実施する。成功したcaseについてもR2・R3に関わる証拠は修正後の結果で確認する。

管理側の監査では新規Python 6ファイルの構文検査、shell 2ファイルの`bash -n`、`git diff --check`が成功した。実行テスト・GPU実行・private読取り・正式学習は管理側では行っていない。本回答はGPU検証・実artifact/private読取り・正式学習の追加承認ではなく、internal_testの封印も継続する。


## 48. S19-4e-2監査（§47）への対応（2026-10-25 JST）

§47と`.tmp/log_261025.log`を確認した。§46は提出時点の記録（その時点では未実行）として残し、ここに初回実行の結果と修正を追記する。4e-3には着手していない。

### 48.1 初回実行（修正前）の記録

ユーザーが実機で実行した結果（§47.2で管理側がlog・保存JSON・source hashと照合済み）。

| 検証 | 結果 |
| --- | --- |
| 比較器自己検査 | 50件pass、終了code 0。V1 launcher内の自己検査gateもpass |
| V1（run `20261025T102501Z`） | 229件収集、228 pass・1 fail、終了code 4。`collection_complete=true`、`all_required_pass=false` |
| 回帰一覧（run `20261025T102603Z`） | 10件pass、終了code 0 |

logの警告はOpenPoints由来の`torch.cuda.amp.custom_fwd`に関する`FutureWarning`だけで、caseの結果には影響していない。

**唯一のfail**は`V-LOSS-3:overlap_occurrences`の`overlap_present`である。原因はテスト側の期待値で、現行の`generate_frame_order_windows`は最終frameを含むwindowで終了するため、24 frame（サイズ16・stride8）は`[0–15]`と`[8–23]`の**2 windows**（各1600点）になる。`len(batches)==3`を要求したのが誤りだった。同じ誤認は§46.3（「24 frameは3 window（1600/1600/800点）」）、fixtureのコメント、`SyntheticRun`の説明（M=3）にもある。§46.3の記述は提出時点の記録として残し、正しくは本節のとおりとする。本番のwindow生成規則とlossには問題がない（S・Zの出現ごとの検査はpass）。このfailをpassへ読み替えることはせず、修正後の新runで確認する。

### 48.2 修正内容

| ID | 修正 |
| --- | --- |
| S19-4e-2-R1 | `loss_3`（overlap_occurrences）の期待値を2 windowsへ直し、window数・範囲（`[(0,15),(8,23)]`）・点数（1600・1600）・重複点数（frame 8〜15の800点が2回ずつ）を、生成器を使わずテスト側に書いた値で検査し、値を記録する。S・Zの各出現の寄与の検査と、重複除去した値との差の検査は残した。fixtureのコメントと`SyntheticRun`の説明（M=2）も修正した。本番のwindow生成規則は変更していない |
| S19-4e-2-R2 | 共通の`l1_threshold`／`g_compare`を`s5_19_v1_support.py`に追加した。G判定は、同じstate・入力で行った**checkpointなし3回の反復の3組**からnoise_totalを求め、L-1のTを算出してから比較する。比較器のerror、構造不一致（key・None・shape）、`grad_total_rel`の欠落・nullはerrorとし、0へは変換しない。反復どうしが比較器で不一致になるもの、およびnoise>1e-4はinconclusiveとして合格を出さない。比較側の経路（学習と同じM-1 checkpoint）とnoise測定の経路（checkpointなし）は分けて記録し、各組の値・方法・Tを結果に残す。適用先は3箇所：V-VID-1（`or 0.0`を削除し、noiseはcheckpointなしで測定）、V-LOSS-2 item5、V-LOSS-4 clip_once_after_division（どちらも`T_MIN`の固定使用をやめ、参照勾配の関数に`use_checkpoint`を明示引数として追加）。V-GRAD-5の比較器検査は、非有限値での比較前停止を確かめるものでG判定ではないので変えていない |
| S19-4e-2-R3 | 検証用global seed（`VERIFICATION_SEED = 519`）をfixtureで明示し、runnerがsetupの前と各caseの前にPython・NumPy・torchを再seedする。これで`fx.build`がOpenPointsの構築時にglobal RNGから引く初期値は、同じレシピなら同じになる。RNG消費を調べるcase（V-INIT-2、V-SMP-1）は内部で自分のseed・消費を行うので、意図は変わらない。`fixture_sha256`（生成レシピ＝V1全fileのhashと検証ID）とは別に、各caseの値`fixture_content`へ、setupとcaseで実際に作ったもののhashを記録する：構築したmodelの初期state（`s519-state-hash-v1`）、H5（作成時metadataを含めず、各datasetの名前・dtype・shape・値と属性）、合成初期artifactのstate。runtimeには`verification_seed`を記録する。本番の初期化契約は変更していない。CLI内部で構築するmodelの初期stateは、`pointnext.*`が合成artifactで上書きされ、contextが専用generatorで決まるため、global RNGに依存しない（run.jsonの`initial_state_hashes`に記録される） |
| S19-4e-2-R4 | §46を提出時点の記録として保持し、本節に初回のrun ID・結果・失敗原因・修正を追記した。管理書の版・状態を同期した。次のものはそれぞれ別の事項として扱う：収集完了（初回は真）、全必須合格（初回は偽、修正後の新runで確認）、4e-2の実装受入（再監査による）、正式検証gateの通過（V1は修正後の新runの全229件passが前提で、まだ通過していない） |

### 48.3 確認範囲

- `python3 -m py_compile`を変更した6ファイルに実行し成功、`git diff --check`も問題なし。
- 修正後のV1・自己検査・回帰はまだ実行していない。初回結果は上書きせず、新しいrun directoryで実行する。

```bash
bash checks/dummy/check_dummy_s5_19_v1.sh; echo "exit=$?"
```

V1のlauncherは自己検査gateを含む。修正は`checks/dummy`のV1関係fileだけなので、既存の回帰10件の対象コードは変わっていない。ただし、念のため同じ回帰も再実行して記録をそろえることを勧める（`bash checks/dummy/check_dummy_s5_19_regression.sh`）。

### 48.4 依頼

新runのV1結果（selftest・results・invocations・summaryとSHA-256）がそろった時点で、R1〜R4の再監査をお願いしたい。受入後に4e-3（V2）へ進む。


## 49. 第21回管理回答：S19-4e-2再監査・受入（2026-10-25 JST）

### 49.1 結論と確認範囲

**S19-4e-2を受け入れる。** §48の修正、関連コード、および[再検証ログ](../../../.tmp/log_261025.log)の725行目以降と保存済みJSONを確認した。前回のコード上の指摘は解消され、再検証も全件成功している。受入を妨げる新たな問題は見つからなかった。

今回の実行結果はユーザーによる実機実行の記録を管理側で監査したものである。§48.3の「修正後は未実行」は提出時点の履歴として保持し、本節をその後の結果と判断とする。

### 49.2 再検証結果と来歴

| 対象 | 結果 |
| --- | --- |
| 比較器自己検査（V1 launcher内のgate） | 50件成功、終了code 0 |
| V1：run `20261025T104759Z` | 30 ID・229 caseすべてpass、終了code 0。`collection_complete=true`、`all_required_pass=true` |
| 収集整合性 | 30 invocationの期待ID・行範囲・終了codeを照合。229件に欠落・重複・未知case・不正行なし、summaryのproblemsなし |
| 回帰：run `20261025T104902Z` | 10件成功、終了code 0 |
| source hash | V1全結果行のsource hashが一致し、記録対象50ファイルのSHA-256が現在の内容と一致 |
| 結果ファイルのhash | V1のselftest・results・invocations・summary、および回帰記録のSHA-256が提示ログと一致 |
| fixture内容記録 | 各caseのsetup／caseについて、内容記録の件数と集約hashに不整合なし。全caseのruntimeに`verification_seed=519`を確認 |

根拠ファイル：

- [V1 summary](../../../.tmp/s5_19_verify/v1_runs/20261025T104759Z/summary.json)
- [V1 results](../../../.tmp/s5_19_verify/v1_runs/20261025T104759Z/results.jsonl)
- [V1 invocations](../../../.tmp/s5_19_verify/v1_runs/20261025T104759Z/invocations.jsonl)
- [V1 selftest](../../../.tmp/s5_19_verify/v1_runs/20261025T104759Z/selftest.jsonl)
- [回帰記録](../../../.tmp/s5_19_verify/regression_runs/20261025T104902Z/regression.jsonl)

### 49.3 前回指摘への判定

| ID | 判定 | 確認内容 |
| --- | --- | --- |
| S19-4e-2-R1 | **解消** | 2 windowsの範囲`[0–15]`・`[8–23]`、各1600点、重複800点・各2回を独立な期待値で検査し成功。S・Zへの重複寄与と重複除去との差も成功。本番window生成規則の変更なし |
| S19-4e-2-R2 | **解消** | `l1_threshold`／`g_compare`により、checkpointなし3回・3組からのL-1測定を対象3箇所に適用。比較器の異常・構造不一致・欠落・nullをnoise 0へ変換せず、error／inconclusiveを伝播する。noise測定経路と比較経路を分離して記録 |
| S19-4e-2-R3 | **解消** | setup・各case前のPython／NumPy／torchの検証seed固定（519）、生成レシピhashと生成内容hashの分離を確認。model初期state・H5内容・合成artifact stateの記録を追加。本番初期化契約は変更していない |
| S19-4e-2-R4 | **最新結果の文書同期のみ残存** | §48で初回結果・修正内容を記録済み。本節で再検証成功と受入判断を記録した。管理書の「再実行待ち」「自己検査50 caseは未実行」等の旧状態を最新結果へ同期する。コード上の受入阻害事項ではない |

R2の対象11 case（V-VID-1の9 preset、V-LOSS-2 item5、V-LOSS-4 clip_once_after_division）は、いずれも`noise_total=0`、`T=1e-5`で合格した。V-VID-1の勾配全体相対差は全9条件で0、V-LOSS-2 item5は約`4.47e-7`、V-LOSS-4は約`2.91e-7`だった。これらは今回のCPU stub・固定fixtureでの測定値であり、V2の閾値へ流用しない。

### 49.4 文書同期と次段階の承認範囲

**管理書への文書同期後、S19-4e-3の実装・構文確認・静的確認へ進めてよい。** 管理書は最新の再検証結果、4e-2受入、4e-3着手範囲とメタ情報を更新し、現行状態欄に残る旧未実行表記を整理する。更新経緯と実行ログは本報告書で保持する。

今回の受入は4e-2の実装と提示されたCPU合成検証の範囲である。S19-4全体の完了、S19-5以降の正式検証手続き完了、実PointNeXt backboneの成立確認を意味しない。Q4e2-1/2の方式採用と留保（§47.4）は維持する。GPU実行の承認は別途とし、実artifact/private読取り・正式学習の追加承認は行わない。internal_testの封印も継続する。

管理側では変更Python 6ファイルの構文検査と`git diff --check`が成功した。管理側での実行テストは行っていない。


## 50. S19-4e-3の実装結果（2026-10-25 JST）

§49を確認し、管理書の同期を含むコミット`2859ccd`と作業ツリーがcleanであることを確かめてから着手した。承認範囲（実装・構文確認・静的確認）は変えていない。**V2は実行していない**（GPU実行は別途の承認による）。V1の受入済みファイルは変更していない（変更すればV1のsource hashが変わり、§49で照合した記録と一致しなくなるため）。

### 50.1 変更ファイル

| ファイル | 区分 | 内容 |
| --- | --- | --- |
| `Stage5/checks/dummy/s5_19_v2_fixtures.py` | 新規 | FX-GPU-S／FX-GPU-L、合成初期artifactによる構築、Gの非0 fixture、stateのsnapshot・復元とhash確認、GPU上の合成CLI run（`GpuRun`） |
| `Stage5/checks/dummy/s5_19_v2_cases_model.py` | 新規 | V-INIT-4、V-ADP-1〜5、V-GRAD-1〜5、V-VID-1/3/4 |
| `Stage5/checks/dummy/s5_19_v2_cases_run.py` | 新規 | V-SR-2、V-INF-1、V-INF-3、V-CAP-1、V-CAP-2 |
| `Stage5/checks/dummy/check_dummy_s5_19_v2.py`／`.sh` | 新規 | V2 runner（1 process 1 ID、`gate-v1`）とlauncher（`CONFIRM_S5_19_V2=1`必須、自己検査gate、V1合格gate、GPU状態の事前記録） |
| `docs/stage5/FILES.md` | 追記 | 上記の記載 |

本番コードは変更していない。

### 50.2 fixture

- **実backbone**：V2のprocessはFX-STUBが入っていれば停止する（`require_cuda`）。OpenPointsのcustom opを含む実PointNeXt-Sをそのまま使う。
- **FX-GPU-S**（R-3計画版7 §5.3）：window wは`x, y ~ U(-0.5,0.5)`、`z ~ U(c_w-0.1, c_w+0.1)`（`c_w`は-0.8〜0.8の等間隔）、intensity・confidenceは`U(0,1)`、labelはfemur 3%・背景97%ですべて有効（両classを必ず含む）。入力seedは`S_input = 20261100 + 番号`。非対称なM=3（20,000／17,000／14,000点）とM=1（20,000点）、ほかにcase別の大きさを使う。
- **FX-GPU-L**（R-3のL）：K=2の2動画。各15 window（181,628点×1、163,161点×7、163,160点×7）、入力seedはL-a＝20261104、L-b＝20261105。CPUに置き、GPUへは1動画ずつ転送する。
- **初期値**：`pointnext.*`はV1の合成初期artifactをstrict読込み（全presetで同一）、新規moduleは`s519-init-v1`。検証用global seed 519（§48 R3）はV2でも同じく、setupと各caseの前に再設定する。
- **Gの非0 fixture**（R-3の`S_Gfix = 20261019`）：`fusion.conv2`を`N(0, 0.02²)`で上書きする。勾配・負例・context到達の検査だけで使い、学習開始時のzero-initは変えない。
- 勾配比較の各回の前に、CPUへ退避した初期stateを読み戻し、そのhashの一致を確認する（R-3 §7.3.1）。fixtureの記録は§48 R3と同じ形（生成レシピhashと、実際に作った入力・初期stateのhashを分ける）。

### 50.3 caseの対応（V2：19ID、122 case）

| ID（case数） | 実装した検査 |
| --- | --- |
| V-INIT-4（8） | zero-initのcontext presetとC0のlogitsの一致（F）。conv2が0であることを前提として確認 |
| V-ADP-1（1） | C0の`forward_video`が既存`PointNeXtSSegmentor.forward`・wrapperの`forward`とlogits一致（F）、C0で段階adapterが一度も呼ばれない |
| V-ADP-2（8） | 実backboneで、source／targetのshape、区間Aのtuple長、再開stateの位置tensorがencoder自身のslot（点の対応、同一object）、位置4のsourceがFP1前のSA3と同一objectでtargetは別tensor、段階再開と既存forwardのlogits一致（F） |
| V-ADP-3（4） | FX-NEG-LIST：区間Aが最初の呼出しのencoder listをwindow state（入力objectごと）に保持して再計算で再利用し、FP1の段階呼出しでそのlistを書き換える負例。先に正常な対照（毎回新しいlist）がcheckpointなしとG（L-1）・Fで一致することを確かめ、一致しなければinconclusive。検出は検証仕様どおり、全体相対差≥1e-3、logits差>1e-5、またはbackward中で再計算が始まった後（呼出し回数＞window数）の`CheckpointError`。どれも満たさなければinconclusive、forward中の`CheckpointError`やその他の例外はerror（成功に数えない） |
| V-ADP-4（9） | 9 presetでN=768が通常どおり動く：shape・有限性、checkpointあり／なしのlogits一致（F）、C0は既存forwardとも一致 |
| V-ADP-5（2） | FX-NEG-SRC：位置4でsourceを`split_region_a`の出力からFP1へ差し替えた負例。sourceがSA3と同一objectであることの直接照合に加え、非0 fusionで正しい参照とのlogits差>1e-5なら検出。区別できなければinconclusive。zero-initでの差は参考として記録 |
| V-GRAD-1（8） | zero-init直後の最初のbackward（M-1、教師あり、M=3）で、conv2より上流のcontext経路（tokenizer・C2 block・fusion conv1）の勾配がすべてtensorで厳密に0（Z、Noneを0にしない）、backboneの勾配normが0でない |
| V-GRAD-2（8） | W2を非0にした後、非対称・教師あり・M=3で、checkpointあり（区間A）とcheckpointなし参照の勾配がG（全体とcontext経路のそれぞれでL-1）。そのうえで1回のAdamW stepにより、contextのparameterをgrad None（変化なし）、0勾配（weight decayだけの変化：`new = old × (1 − lr·wd)`）、通常の更新に分けて件数を記録し、前2者が記述どおりに振る舞うことを確認 |
| V-GRAD-3（2） | 位置4で、SA3から出る3つの枝（SA4、FP1のskip、token）をそれぞれ単独で残し他をdetachした勾配（SA3 tensorに対する）の和が、全枝の勾配と一致（G。L-1は全枝の3回反復から）。この段階計算が`forward_video`とlogits一致することを先に確認（F）。各枝のnormを記録（zero-initでtoken枝が非0であることは求めない） |
| V-GRAD-4（9） | 全9条件で、checkpoint（C0は全経路、C1/C2は区間A）あり／なしのlogits・loss（F）と勾配（G）。各条件で、同じ初期stateへ戻したcheckpointなし3回・3組からTを決める |
| V-GRAD-5（1） | GPU上で、NaN入力がcustom opの前に`non_finite_input`、無限大のlogitsが`non_finite_logits`で停止し、比較器はGPU tensorの非有限値を比較前にerrorにする |
| V-VID-1（9） | V1と同じ構成を実backboneで：Aのlogits（F）とS_Aの勾配（G。noiseはcheckpointなし3回）、Bを含むgroup Zの変化、Aを変えた感度 |
| V-VID-3（8） | M=1でmixが[1,d]で1回、fusionが1回、手で再現した経路とlogits一致（F）、fusionを飛ばした経路とは不一致、C1ではmean＝token |
| V-VID-4（9） | 点入力を固定し`labels`・`valid_mask`だけを変えたときのlogits（F。観測差を記録し、期待値は0） |
| V-SR-2（9） | GPU上の合成CLI runでepoch1の境界を保存し`resume_run`で再開する。checkpointのpayloadを作る時点の学習中model・optimizer・RNG（＝保存しなかったmodel）を捕捉して、(a) model・optimizer・counter・sampler・CPU/CUDA RNGが完全一致（E）、(b) 同じ入力のlogits・loss（F）、(c) 次の1回のbackwardの勾配（G。保存しなかったmodelのcheckpointなし3回からL-1、比較側はresume後のmodelのM-1経路）。複数回更新後のparameter差は合否に含めない |
| V-INF-1（1） | 合成H5（24 frame×1,000点、2 windows）で、新しい動画単位のC0推論と既存の`infer_stage5.predict_frame_windows`・`evaluate_stage5.predict_h5`の両方を比較する。window構成（id・範囲・点数）・点の対応・票数はE、確率・labelはL |
| V-INF-3（8） | 8 context presetの合成checkpointをGPUで推論し、保存presetで再構築されること、元のmodelの推論と票数が一致し確率・labelがL基準でpassすること |
| V-CAP-1（9） | FX-GPU-LのK=2 groupを、trainerと同じ手順（各動画を1 graph・M-1・backwardでgraph解放、Z_Gで1回除算、clip 1回、step）で予備1回＋計測3回処理する。全4回の`max_memory_reserved`の最大と、各測定境界の`(total − free) − reserved`の最大から`margin_effective ≥ 総メモリの10%`をC基準で判定。OOMはfail |
| V-CAP-2（9） | 記録のみ：予備1 groupの後に1 groupを計時し、1 windowあたりの秒数を記録。合成点群の時間であり、実データの時間とはしない |

**実装したcaseと残るcase**：V2の期待case（19ID・122 case）は全件に実装がある（`coverage` modeで静的に確認できる）。V2内で未実装として残したcaseはない。V3の4 caseと`input_check`・`--input_check_record`は4e-4、A-CMPの67 caseは4e-5。V2は未実行で、どのcaseの合格も主張しない。

### 50.4 runnerとlauncher

- runnerはV1と同じ形（1 process 1 ID、結果行は複製したstdoutへ、標準JSONのrecord、例外はerror）。stageに依存しない部分はV1 runnerの関数を流用し、V2の期待case・record・GPU確認を新しく書いた。CUDAが使えない、またはFX-STUBが入っている場合はsetupでerrorになる。
- runtimeにはtorch・CUDA・cuDNNの版、GPU名と総メモリ、backboneが実物であること、`verification_seed`を記録する。`source_sha256`には、V1の対象に加えてV2 harness・`infer_stage5.py`・特徴量正規化・H5読込みを含める。
- launcherは`CONFIRM_S5_19_V2=1`がなければ起動しない。R-3と同じCUDA環境を設定し、新しい`../.tmp/s5_19_verify/v2_runs/<UTC>/`に、まず`nvidia-smi`のGPU状態を記録する。次に比較器自己検査と**V1 gate**を実行する。V1 gateは`S5_19_V1_SUMMARY`のsummaryについて、同じcatalogue・stage V1・収集完了・全必須合格・期待case数229を確かめ、そのSHA-256を記録する。どちらかが失敗すればV2の全caseを`not_run`として書く。その後19IDを順に子processで実行し、summaryを別fileに書いてから6 fileを読取り専用にし、SHA-256を表示する。
- V-CAP-1／V-CAP-2は9 presetでLを繰り返すため長く、R-3のLの約84秒／groupからの目安で合わせて1時間程度かかる。GPUを専有して実行することを勧める。

### 50.5 確認範囲

- `python3 -m py_compile`を新規Python 4ファイルに、`bash -n`を新規`.sh`に実行し、成功した。
- stdlibだけの静的照合（参考で、合格の記録ではない）：登録された検証IDがV2の19IDと過不足・重複なく一致する（全122 case）。
- `git diff --check`も問題なし。
- GPU・CPUの実行、実artifact・private・checkpointの読取り、学習は行っていない。

実機での実行コマンド（GPUの使用承認後）：

```bash
CONFIRM_S5_19_V2=1 S5_19_V1_SUMMARY=../.tmp/s5_19_verify/v1_runs/20261025T104759Z/summary.json \
  bash checks/dummy/check_dummy_s5_19_v2.sh; echo "exit=$?"
```

### 50.6 確認をお願いしたい点

- **Q4e3-1（V-CAP-1/2の更新groupの実行方法）**：FX-GPU-LはR-3と同じくwindowの点数で定義され、H5のframe窓からは作れない。そのため、`train_epoch`は呼ばず、本番の`forward_video`・`video_loss`を使い、trainerと同じgroup手順（§50.3）をcase内で行う方法としてよいか。
- **Q4e3-2（V-SR-2の「保存しなかったmodel」）**：学習CLIが`checkpoint_payload`を作る時点のmodel stateとoptimizer stateを捕捉し、それを保存しなかったmodelとしてresume後と比べる方法でよいか。
- **Q4e3-3（実行の承認）**：本launcherの実行（GPUの使用、合成データのみ、所要約1〜1.5時間）を承認するか。

### 50.7 依頼

4e-3の静的監査と、Q4e3-1〜3の判断をお願いしたい。受入後に4e-4（V3と`input_check`）へ進む。


## 51. 第22回管理回答：S19-4e-3静的監査・判断依頼への回答（2026-10-25 JST）

### 51.1 結論と確認範囲

**S19-4e-3の受入とGPU実行は、修正後の再監査まで保留する。** §50と新規5ファイル（Python 4・shell 1）、関連する本番コード・検証仕様を確認した。検査の構成は揃っているが、検証の取りこぼしや誤判定につながる箇所があるため、実行前に以下を修正する。

本番コード・受入済みV1コードの変更はなく、V1 run `20261025T104759Z`の記録対象50ファイルは現在の内容と一致している。V1の受入と既存の成功記録は維持する。今回の監査でGPU実行は行っていない。

### 51.2 実行前の修正依頼

| ID | 指摘・根拠 | 対応内容 |
| --- | --- | --- |
| S19-4e-3-R1 | `s5_19_v2_cases_model.py`のV-ADP-5は正常／誤sourceの差だけを測り、正常経路自身の一致を先に確認していない。また`difference`がNaNなら`difference <= 1e-5`が偽となってpassへ進む構造になっている | 同じstate・入力で正常対照がF基準を満たすことを先に確認し、正常経路の揺らぎと負例による差を区別する。正常・負例のshapeと有限性を明示検査し、非有限値を検出成功にしない。正常対照不成立・負例を識別できない場合もpassにしない |
| S19-4e-3-R2 | `s5_19_v2_cases_run.py`のV-SR-2でsamplerはnext epochとseedだけ、RNGはtorch CPU/CUDAだけを照合している。Python・NumPy RNGとsampler全状態が対象外で、保存時のRNG参照もpayloadから取得している | 保存境界のsampler全状態・Python／NumPy／torch CPU/CUDA RNGを捕捉し、resume直後と完全一致で照合する。RNGの参照をpayloadだけから取らず、保存前の実状態と保存内容の一致も確認する。model・optimizer・counterの照合と、復元直後のforward／次の1回のbackward比較は維持する |
| S19-4e-3-R3 | `s5_19_v2_cases_run.py`のV-INF-1で`point_correspondence`は確率配列のshape比較だけであり、点順の入れ替わりを検出できない | 各windowの元点indexと集約先indexを、独立した期待値または経路の記録と完全一致で照合する。shape・window構成・票数・確率／labelの比較だけを点対応の検証完了と扱わない |
| S19-4e-3-R4 | `check_dummy_s5_19_v2.py`の`mode_gate_v1`はsummaryの宣言だけを確認し、過去の別ソースで成功したsummaryもcatalogが同じなら通過する | 対応するresults・invocationsから収集完了・全必須合格を再確認し、V1の記録対象ソースを現行ファイルと照合する。今回指定のrunは一致しているが、gate自体にも検査を組み込む。再確認に用いた記録とhashを保存する |
| S19-4e-3-R5 | `s5_19_v2_cases_run.py`の容量検査用`_group`に、本番trainerの非有限勾配停止がない。`clip_grad_norm_`の戻り値を確認せずstepするため、不成立な更新でもメモリ条件だけでpassになり得る | 本番と同様に勾配normの有限性を確認し、異常時は容量合格にしない。更新回数・処理window数も期待値と照合する。容量・時間検査が前提とするK=2の更新groupが実際に成立したことを記録する |

### 51.3 比較に使ったstateの記録

`build_gpu`でfixture内容に記録されるmodel hashはartifact読込み前のstateであり、G fixture適用後のsnapshot hashも結果へ出力されない。実際に比較したstateを追跡できるよう、**artifact読込み後およびG fixture適用後のstate hashを保存する**。生成レシピhash、構築直後のstate、実際の比較開始stateを区別する。既存のsnapshot復元時のhash一致確認は維持する。

### 51.4 §50.6への回答

| 判断依頼 | 管理判断 | 条件・留保 |
| --- | --- | --- |
| Q4e3-1：V-CAP-1/2の更新groupの実行方法 | **条件付き採用可** | FX-GPU-Lを直接構築し、本番`forward_video`・`video_loss`を通して同じgroup更新手順で容量・時間を測る方式は妥当。R5を修正し、「trainer全体の検証」ではなく「同じ更新手順による容量・時間検査」と明記する |
| Q4e3-2：V-SR-2の「保存しなかったmodel」 | **条件付き採用可** | 保存境界の実model stateをCPUへ複製して参照modelを再構築する方法は妥当。R2のsampler・RNGを含む状態照合を補完する。複数回更新後のparameter差を合否対象へ追加しない |
| Q4e3-3：GPU実行の承認 | **保留** | §51.2・§51.3の修正を再監査してから、合成データに限定したGPU実行へ進む。現状のlauncherによるGPU実行を本回答では承認しない |

方式の条件付き採用と4e-3の受入・GPU実行許可は別判断である。4e-4への移行も今回の回答では承認しない。実artifact/private読取り・正式学習の追加承認はなく、internal_testの封印を継続する。

### 51.5 確認結果と次の依頼

Python 4ファイルの`py_compile`、新規shellの`bash -n`、`git diff --check`は成功した。静的な登録確認ではV2の19 IDに重複はなかった。構文・登録の確認はGPU検査の実行成功を意味しない。

修正内容と文書同期を報告書へ追記し、GPU実行前の再監査を依頼する。管理側では実行テスト・GPU実行を行っていない。


## 52. S19-4e-3監査（§51）への対応（2026-10-25 JST）

§51を確認し、R1〜R5と§51.3を修正した。変更したのはV2の新規ファイル（`s5_19_v2_fixtures.py`、`s5_19_v2_cases_model.py`、`s5_19_v2_cases_run.py`、`check_dummy_s5_19_v2.py`）だけで、本番コードとV1の受入済みファイルは変更していない。V2は実行していない。

### 52.1 修正内容

| ID | 修正 |
| --- | --- |
| S19-4e-3-R1 | V-ADP-5は次の順で判定する。①同じstate・入力で正常経路を2回実行し、F基準で一致すること（正常対照）。②正常・正常の再実行・負例・zero-initの両経路のすべての出力について、shape（`[1, N_w, 2]`）と有限性を明示検査し、異常があればerror（非有限値を検出成功にしない）。③sourceがFP1前のSA3と同一objectであること。④負例と正常経路の差が1e-5を超えれば検出（pass）。正常対照が一致しなければinconclusive、負例を識別できなければinconclusiveで、どちらもpassにしない。正常経路の揺らぎ（再実行との差）と負例による差を分けて記録する |
| S19-4e-3-R2 | V-SR-2で、保存境界の実状態を2か所で捕捉する。`s519_epoch_record`の直前でPython・NumPy・torch CPU／CUDAのglobal RNGの実状態と、sampler objectの全状態（`state_dict`、完了epochの`epoch_record`、次epochの順序）を、`checkpoint_payload`で保存されるmodel・optimizer・RNG記録・sampler記録・counterを取る。照合内容：保存されたRNG記録が実状態と一致すること（保存内容の検証）、resume直後の実RNG 4種が保存境界の実状態と完全一致すること、保存されたsampler記録が実objectの状態と一致すること、resume後のsamplerの`state_dict`・`epoch_record`・次epochの順序が保存境界と一致すること。model・optimizer・counterの完全一致、復元直後のforward（F）と次の1回のbackward（G）の比較は維持し、複数回更新後のparameter差は合否に含めない |
| S19-4e-3-R3 | V-INF-1の点対応を、各windowの元点indexの期待値（24 frame・16/8/tailで`[0–15]`と`[8–23]`、`frame_order`から独立に計算）との完全一致で照合する。対象は次の4つ：S5-19のwindow入力の`point_indices`、S5-19の集約が書き込んだindex（`_VideoAccumulator.add`の記録）、既存`predict_frame_windows`・`predict_h5`が使ったindex（`point_indices_for_window`の呼出しの記録。`predict_frame_windows`は予測とsummaryで2回呼ぶので両方を照合）。全配列がH5の点順で同じ長さであることは補助の確認とし、shape・window構成・票数・確率／labelの一致だけで点対応の検証完了とは扱わない |
| S19-4e-3-R4 | V1 gateは、summaryと同じdirectoryの`results.jsonl`・`invocations.jsonl`を`summarize`で再計算する。全V1行が1種類のsource記録を持つこと、その記録のSHA-256が現行ファイルと全件一致すること、再計算の収集完了・全必須合格・期待／受領229件を確かめ、summaryの記載とも一致することを要求する。gate記録（`v1_gate.json`）には、summary・results・invocationsのSHA-256、変化したソース、再計算の結果とproblemsを保存する |
| S19-4e-3-R5 | 容量・時間検査の`_group`は、本番trainerと同じく勾配normの有限性を確認し、非有限ならstepせずに記録する（trainerの`non_finite_gradient`停止に相当）。各groupについて、訪問2動画・処理30 window・Z_G>0・更新1回・有限なnormを照合する。V-CAP-1では全4 groupが成立した場合に限りC基準を判定し、成立しなければfail（メモリだけで合格にしない）。V-CAP-2では予備・計時の2 groupが成立しなければerror。各groupの記録を結果に残し、範囲は「trainerと同じ更新手順による容量・時間検査（`train_epoch`の検証ではない）」と明記した（Q4e3-1の条件） |
| §51.3 | 比較に使ったstateのhashを、fixture内容記録に区別して残す：構築直後（従来）、artifact読込み後（`model_after_artifact`）、G fixture適用後（`model_after_g_fixture`）、比較開始時のsnapshot（`comparison_start_state`）。生成レシピhash（`fixture_sha256`）とは別。snapshot復元時のhash一致確認は維持 |

### 52.2 確認範囲

- `python3 -m py_compile`を変更した4ファイルに実行し成功、`git diff --check`も問題なし。
- V2・V1 gateを含め、何も実行していない。V1 gateはGPUを使わないので、GPU実行の前に次のコマンドで単独に確認できる（出力の`status`が`pass`であること）：

```bash
python checks/dummy/check_dummy_s5_19_v2.py gate-v1 --summary ../.tmp/s5_19_verify/v1_runs/20261025T104759Z/summary.json
```

（実機ではdualtrack311のpythonで実行する。）

### 52.3 依頼

GPU実行前の再監査をお願いしたい。Q4e3-3（合成データに限定したGPU実行）は、再監査の判断に従う。


## 53. 第23回管理回答：4e-3再監査・GPU初回結果確認（2026-10-25 JST）

### 53.1 再監査と実行承認の記録

§52への再監査で、§51のR1〜R5および比較開始state hash記録への対応を確認した。正常対照・有限性検査、保存境界の実RNGとsampler全状態の照合、独立した点indexとの一致検査、V1記録の再集計・source照合、容量検査の更新成立確認が追加されている。Python 4ファイル・shellの構文検査と`git diff --check`は成功した。

管理チャットでは、**4e-3を実装・静的監査の範囲で受け入れ、合成データに限定したGPU実行を承認した**。Q4e3-1/2の条件は充足、Q4e3-3の実行保留を解除した。ユーザー提示の単独V1 gateもpassで、対象runの229件pass、記録ソース50ファイルと現行内容の一致、results・invocations・summaryのhash一致を確認した。

その承認後、ユーザーがV2を実機で実行し、[`.tmp/log_261025.log`](../../../.tmp/log_261025.log)の1386行目以降に結果を提示した。以下はそのログと保存済みJSONの確認結果であり、管理側がGPU実行したものではない。§52の未実行・再監査待ちは提出時点の履歴として保持する。

### 53.2 初回V2の収集結果・来歴

対象run：`20261025T122124Z`。

| 項目 | 結果 |
| --- | --- |
| 収集 | 19 ID・122 caseを収集。`collection_complete=true`。欠落・重複・未知case・不正行・problemsなし |
| pass | 107件（V-CAP-2の記録のみ9件を含む） |
| inconclusive | 15件（§53.3） |
| fail／error／needs_review／not_run | すべて0件 |
| 全体判定 | `all_required_pass=false`、launcher終了code 4。**完走したが、V2全体は未合格** |
| 前提gate | 比較器自己検査とV1 gateは終了code 0 |
| 来歴 | 保存6ファイルのSHA-256が提示ログと一致。全結果行のsource記録が一致し、対象58ファイルのSHA-256が現在の内容と一致 |

根拠ファイル：

- [summary.json](../../../.tmp/s5_19_verify/v2_runs/20261025T122124Z/summary.json)
- [results.jsonl](../../../.tmp/s5_19_verify/v2_runs/20261025T122124Z/results.jsonl)
- [invocations.jsonl](../../../.tmp/s5_19_verify/v2_runs/20261025T122124Z/invocations.jsonl)
- [selftest.jsonl](../../../.tmp/s5_19_verify/v2_runs/20261025T122124Z/selftest.jsonl)
- [v1_gate.json](../../../.tmp/s5_19_verify/v2_runs/20261025T122124Z/v1_gate.json)
- [gpu_preflight.txt](../../../.tmp/s5_19_verify/v2_runs/20261025T122124Z/gpu_preflight.txt)

### 53.3 判定不能15件の内訳と解釈

| 対象 | 件数 | 記録された理由・値 |
| --- | ---: | --- |
| V-ADP-3：C2-4 | 1 | 正常対照の`noise_total`が約`1.037e-4`でL-1の上限を超過。正常対照のforward・loss差は0だが、負例の判定には進めない |
| V-GRAD-2：C1-2／C2-2 | 2 | 全parameterのG比較はpass。context部分だけの`noise_total`が約`1.880e-4`／`1.368e-4`で判定不能 |
| V-GRAD-3：C1-4／C2-4 | 2 | 反復の最初の組（0,1）の勾配全体相対差が約`2.406e-4`／`2.567e-4`で`noise_pair_01_not_reproducible`。この時点で判定を打ち切っており、3組全体の最大値ではない。手動の段階計算と本番forwardのlogits差は0 |
| V-GRAD-4：C1-3 | 1 | `noise_total`が約`1.006e-4`で上限を超過。checkpointあり／なしのforward・loss差は0 |
| V-VID-1：全9条件 | 9 | `noise_total`が約`1.018e-4〜1.378e-4`で上限を超過。動画Aのlogits一致、Aを変更した感度、Bによるgroup分母の変化の検査はpass |

判定不能はすべて、勾配比較の前提となる反復の揺らぎに関係している。現時点でcheckpointや動画分離の不具合を確定する結果ではない。**比較対象の差を評価する前に、参照反復の安定性条件を満たせなかった**という意味で扱う。逆に、forwardの一致だけで勾配の一致を確認済みとはしない。

### 53.4 確認できた成果と容量・時間

zero-init、adapterの正常経路、誤source負例、保存・再開、推論一致などは成功した。ただし個別IDの一部だけが成功しているものは§53.3の留保を適用する。

**最大規模FX-GPU-L・K=2のV-CAP-1は全9条件でpass、OOMなし。** 予備1回＋計測3回の更新groupを含む記録で、peak reservedは約4.01〜8.40 GiB、最小`margin_effective`は約21.94 GiBだった。必要余裕（総メモリの10%）は約3.14 GiBで、全条件が上回っている。allocator外使用分は測定境界での観測であり、連続最大を観測したとは扱わない。

V-CAP-2の合成L処理時間は約82.35〜83.61秒/group（30 windows）、約2.74〜2.79秒/window。これは合成点群と所定の更新手順での時間記録であり、実データの学習時間には置き換えない。

### 53.5 次の調査方針と受入境界

次は判定不能15件を対象に、反復ごとの勾配norm・差・parameter別内訳を記録し、揺らぎの発生箇所を調査する。特にV-GRAD-3は最初の組で判定を打ち切っているため、診断用には残り2組も記録すると有用である。診断値の収集と既存基準による合否判定を分け、現在のinconclusiveをpassへ読み替えない。

閾値の緩和や、成功するまでの再実行による合格扱いは現時点では行わない。初回runの記録を保持し、診断方法・変更内容を明示して次の検証を計画する。今回成功した容量・時間検査を含む全件再実行を、原因調査に先立って要求するものではない。

4e-3の実装・静的監査での受入と、V2全体の合格は区別する。V2全体合格・4e-4への移行は未承認である。実artifact/private読取り・正式学習の追加承認はなく、internal_testの封印を継続する。管理書には本節の現行状態を同期し、実行履歴・診断経緯は本報告書へ記録する。


## 54. V2判定不能15件の診断計画（2026-10-26 JST）

<a id="541-目的と変えないもの"></a>
<a id="542-記録から分かっていること"></a>
<a id="543-診断の方法"></a>
<a id="544-結果の使い方"></a>
<a id="545-依頼"></a>
本文は[GPU診断調査報告書 S54](stage5_s5_19_4e_3_gpu_diagnostic_report.md#54-v2判定不能15件の診断計画2026-10-26-jst)へ移管。

## 55. 第24回管理回答：V2診断計画監査・条件付き実装着手承認（2026-10-26 JST）

<a id="551-判断"></a>
<a id="552-計画への補足事項"></a>
<a id="553-d5の留保と次の手順"></a>
本文は[GPU診断調査報告書 S55](stage5_s5_19_4e_3_gpu_diagnostic_report.md#55-第24回管理回答v2診断計画監査条件付き実装着手承認2026-10-26-jst)へ移管。

## 56. V2診断計画への補足の反映と診断scriptの実装（2026-10-26 JST）

<a id="561-542の表現の補正d-r5"></a>
<a id="562-補足の反映計画の確定版"></a>
<a id="563-実装"></a>
<a id="564-確認範囲"></a>
<a id="565-依頼"></a>
本文は[GPU診断調査報告書 S56](stage5_s5_19_4e_3_gpu_diagnostic_report.md#56-v2診断計画への補足の反映と診断scriptの実装2026-10-26-jst)へ移管。

## 57. 第25回管理回答：V2診断script静的監査・修正依頼（2026-10-26 JST）

<a id="571-結論と確認範囲"></a>
<a id="572-修正依頼"></a>
<a id="573-d4の対象範囲の補足"></a>
<a id="574-次の手順と承認境界"></a>
本文は[GPU診断調査報告書 S57](stage5_s5_19_4e_3_gpu_diagnostic_report.md#57-第25回管理回答v2診断script静的監査修正依頼2026-10-26-jst)へ移管。

## 58. V2診断scriptの監査（§57）への対応（2026-10-26 JST）

<a id="581-修正内容"></a>
<a id="582-確認範囲"></a>
<a id="583-依頼"></a>
本文は[GPU診断調査報告書 S58](stage5_s5_19_4e_3_gpu_diagnostic_report.md#58-v2診断scriptの監査57への対応2026-10-26-jst)へ移管。

## 59. 第26回管理回答：V2診断script第2回監査・残修正事項（2026-10-26 JST）

<a id="591-結論と確認済みの対応"></a>
<a id="592-残修正事項"></a>
<a id="593-再監査の範囲"></a>
本文は[GPU診断調査報告書 S59](stage5_s5_19_4e_3_gpu_diagnostic_report.md#59-第26回管理回答v2診断script第2回監査残修正事項2026-10-26-jst)へ移管。

## 60. V2診断scriptの残修正（§59）への対応（2026-10-26 JST）

<a id="601-修正内容"></a>
<a id="602-確認範囲"></a>
<a id="603-依頼"></a>
本文は[GPU診断調査報告書 S60](stage5_s5_19_4e_3_gpu_diagnostic_report.md#60-v2診断scriptの残修正59への対応2026-10-26-jst)へ移管。

## 61. 第27回管理回答：V2診断script第3回監査・診断GPU実行承認（2026-10-26 JST）

<a id="611-結論"></a>
<a id="612-残修正への判定"></a>
<a id="613-確認範囲"></a>
<a id="614-承認する実行と結果の確認方法"></a>
本文は[GPU診断調査報告書 S61](stage5_s5_19_4e_3_gpu_diagnostic_report.md#61-第27回管理回答v2診断script第3回監査診断gpu実行承認2026-10-26-jst)へ移管。

## 62. V2判定不能15件の診断結果（2026-10-26 JST）

<a id="621-収集と来歴"></a>
<a id="622-結果"></a>
<a id="623-解釈留保つき"></a>
<a id="624-v2の方法についての判断材料候補"></a>
<a id="625-依頼"></a>
本文は[GPU診断調査報告書 S62](stage5_s5_19_4e_3_gpu_diagnostic_report.md#62-v2判定不能15件の診断結果2026-10-26-jst)へ移管。

## 63. 第28回管理回答：B＋C方針の採用と次の検証計画（2026-10-26 JST）

<a id="631-採用する方針と診断結果の位置づけ"></a>
<a id="632-次に実装チャットで作成する計画"></a>
<a id="633-検証を進める順序"></a>
<a id="634-今回の依頼範囲"></a>
本文は[GPU診断調査報告書 S63](stage5_s5_19_4e_3_gpu_diagnostic_report.md#63-第28回管理回答bc方針の採用と次の検証計画2026-10-26-jst)へ移管。

## 64. B＋CのG判定規則と検証計画の提案（2026-10-26 JST）

<a id="641-v2のg比較の一覧対象は判定不能15件に限らない"></a>
<a id="642-b案の判定規則揺らぎに対する相対検定"></a>
<a id="643-数値の導き方観測の最大値に合わせない"></a>
<a id="644-c案決定的な部分の扱いと群別判定"></a>
<a id="645-正常対照"></a>
<a id="646-負例と識別力"></a>
<a id="647-進め方633の順序"></a>
<a id="648-来歴"></a>
<a id="649-依頼"></a>
本文は[GPU診断調査報告書 S64](stage5_s5_19_4e_3_gpu_diagnostic_report.md#64-bcのg判定規則と検証計画の提案2026-10-26-jst)へ移管。

## 65. 第29回管理回答：B＋C判定規則・検証計画の監査（2026-10-26 JST）

<a id="651-結論と確認範囲"></a>
<a id="652-修正事項"></a>
<a id="653-649の4項目への回答"></a>
<a id="654-データ条件の適用範囲と次の提出"></a>
本文は[GPU診断調査報告書 S65](stage5_s5_19_4e_3_gpu_diagnostic_report.md#65-第29回管理回答bc判定規則検証計画の監査2026-10-26-jst)へ移管。

## 66. BC-R1〜R4への対応と設計用測定計画（2026-10-26 JST）

<a id="661-修正事項への対応"></a>
<a id="662-修正後の判定候補設計測定で比べる範囲"></a>
<a id="663-設計用測定の計画記録のみ合否に使わない"></a>
<a id="664-実装の範囲と次の手順"></a>
<a id="665-依頼"></a>
本文は[GPU診断調査報告書 S66](stage5_s5_19_4e_3_gpu_diagnostic_report.md#66-bc-r1r4への対応と設計用測定計画2026-10-26-jst)へ移管。

## 67. 第30回管理回答：設計用測定計画の再監査（2026-10-27 JST）

<a id="671-結論と確認範囲"></a>
<a id="672-残修正事項"></a>
<a id="673-候補値と選択規則の補足"></a>
<a id="674-次の手順と承認範囲"></a>
本文は[GPU診断調査報告書 S67](stage5_s5_19_4e_3_gpu_diagnostic_report.md#67-第30回管理回答設計用測定計画の再監査2026-10-27-jst)へ移管。

## 68. 設計用測定計画の残修正（§67）への対応（2026-10-27 JST）

<a id="681-設定ごとの比較対象bc-r5"></a>
<a id="682-s7sa3勾配の摂動と適用外bc-r6"></a>
<a id="683-局所摂動の必須条件bc-r7"></a>
<a id="684-処理回数と時間の見積もりbc-r8"></a>
<a id="685-摂動の作り方と実効量の確認bc-r9"></a>
<a id="686-候補の組合せと選び方673"></a>
<a id="687-依頼"></a>
本文は[GPU診断調査報告書 S68](stage5_s5_19_4e_3_gpu_diagnostic_report.md#68-設計用測定計画の残修正67への対応2026-10-27-jst)へ移管。

## 69. 第31回管理回答：設計用測定計画の監査と条件付き実装承認（2026-10-27 JST）

<a id="691-結論と受入範囲"></a>
<a id="692-実装に反映する細部修正"></a>
<a id="693-次の提出と承認境界"></a>
本文は[GPU診断調査報告書 S69](stage5_s5_19_4e_3_gpu_diagnostic_report.md#69-第31回管理回答設計用測定計画の監査と条件付き実装承認2026-10-27-jst)へ移管。

## 70. 設計用測定scriptの実装結果（2026-10-27 JST）

<a id="701-実装したファイル"></a>
<a id="702-692の細部への対応"></a>
<a id="703-判定と設計判断の実装"></a>
<a id="704-確認範囲"></a>
<a id="705-依頼"></a>
本文は[GPU診断調査報告書 S70](stage5_s5_19_4e_3_gpu_diagnostic_report.md#70-設計用測定scriptの実装結果2026-10-27-jst)へ移管。

## 71. 第32回管理回答：設計用測定scriptの静的監査（2026-10-27 JST）

<a id="711-結論と確認範囲"></a>
<a id="712-修正事項"></a>
<a id="713-実行コマンドと次の手順"></a>
本文は[GPU診断調査報告書 S71](stage5_s5_19_4e_3_gpu_diagnostic_report.md#71-第32回管理回答設計用測定scriptの静的監査2026-10-27-jst)へ移管。

## 72. 設計用測定scriptの監査（§71）への対応（2026-10-27 JST）

<a id="721-修正内容"></a>
<a id="722-確認範囲"></a>
<a id="723-依頼"></a>
本文は[GPU診断調査報告書 S72](stage5_s5_19_4e_3_gpu_diagnostic_report.md#72-設計用測定scriptの監査71への対応2026-10-27-jst)へ移管。

## 73. 第33回管理回答：設計用測定scriptの再監査（2026-10-27 JST）

<a id="731-結論と確認範囲"></a>
<a id="732-design-r2の残修正事項"></a>
<a id="733-次の手順と承認範囲"></a>
本文は[GPU診断調査報告書 S73](stage5_s5_19_4e_3_gpu_diagnostic_report.md#73-第33回管理回答設計用測定scriptの再監査2026-10-27-jst)へ移管。

## 74. 設計用測定scriptの残修正（§73）への対応（2026-10-27 JST）

<a id="741-修正内容"></a>
<a id="742-確認範囲"></a>
<a id="743-依頼"></a>
本文は[GPU診断調査報告書 S74](stage5_s5_19_4e_3_gpu_diagnostic_report.md#74-設計用測定scriptの残修正73への対応2026-10-27-jst)へ移管。

## 75. 第34回管理回答：設計用測定の実行前監査受入と結果確認（2026-10-27 JST）

<a id="751-実行前の再監査と承認の記録"></a>
<a id="752-証拠収集有効性"></a>
<a id="753-候補の成立状況と原因の整理"></a>
<a id="754-負例t4の解釈"></a>
<a id="755-管理判断と次の依頼"></a>
本文は[GPU診断調査報告書 S75](stage5_s5_19_4e_3_gpu_diagnostic_report.md#75-第34回管理回答設計用測定の実行前監査受入と結果確認2026-10-27-jst)へ移管。

## 76. D案（決定的な参照backward）の切り分け計画（2026-10-27 JST）

<a id="761-ねらいと位置づけ"></a>
<a id="762-対象の演算と適用範囲"></a>
<a id="763-参照演算の正しさと本番経路との対応事前に固定する受入条件"></a>
<a id="764-参照経路でのg比較の規則候補と識別力"></a>
<a id="765-停止条件"></a>
<a id="766-時間メモリの見積もり"></a>
<a id="767-進め方"></a>
<a id="768-依頼"></a>
本文は[GPU診断調査報告書 S76](stage5_s5_19_4e_3_gpu_diagnostic_report.md#76-d案決定的な参照backwardの切り分け計画2026-10-27-jst)へ移管。

## 77. 第35回管理回答：D案計画の監査と条件付き実装承認（2026-10-27 JST）

<a id="771-結論と確認範囲"></a>
<a id="772-実装と計画に反映する条件"></a>
<a id="773-768への回答と次の提出"></a>
本文は[GPU診断調査報告書 S77](stage5_s5_19_4e_3_gpu_diagnostic_report.md#77-第35回管理回答d案計画の監査と条件付き実装承認2026-10-27-jst)へ移管。

## 78. D案の計画調整と参照backward・検証scriptの実装（2026-10-27 JST）

<a id="781-本番の演算の確認"></a>
<a id="782-条件への対応"></a>
<a id="783-実行量と範囲実行前に固定"></a>
<a id="784-メモリと時間の見積もり未実測"></a>
<a id="785-実装したファイル"></a>
<a id="786-確認範囲"></a>
<a id="787-依頼"></a>
本文は[GPU診断調査報告書 S78](stage5_s5_19_4e_3_gpu_diagnostic_report.md#78-d案の計画調整と参照backward検証scriptの実装2026-10-27-jst)へ移管。

## 79. 第36回管理回答：D案実装の静的監査（2026-10-27 JST）

<a id="791-結論と確認範囲"></a>
<a id="792-修正事項"></a>
<a id="793-次の手順と承認範囲"></a>
本文は[GPU診断調査報告書 S79](stage5_s5_19_4e_3_gpu_diagnostic_report.md#79-第36回管理回答d案実装の静的監査2026-10-27-jst)へ移管。

## 80. REF-R1〜R6への対応（2026-10-27 JST）

<a id="801-修正事項への対応"></a>
<a id="802-実行量の変更783からの差分実行前に固定"></a>
<a id="803-確認範囲"></a>
<a id="804-依頼"></a>
本文は[GPU診断調査報告書 S80](stage5_s5_19_4e_3_gpu_diagnostic_report.md#80-ref-r1r6への対応2026-10-27-jst)へ移管。

## 81. 第37回管理回答：D案実装の再監査（2026-10-27 JST）

<a id="811-結論と確認範囲"></a>
<a id="812-残修正事項"></a>
<a id="813-次の手順と承認範囲"></a>
本文は[GPU診断調査報告書 S81](stage5_s5_19_4e_3_gpu_diagnostic_report.md#81-第37回管理回答d案実装の再監査2026-10-27-jst)へ移管。

## 82. REF-R1a・REF-R4a・REF-R1bへの対応（2026-10-27 JST）

<a id="821-残修正事項への対応"></a>
<a id="822-確認範囲"></a>
<a id="823-依頼"></a>
本文は[GPU診断調査報告書 S82](stage5_s5_19_4e_3_gpu_diagnostic_report.md#82-ref-r1aref-r4aref-r1bへの対応2026-10-27-jst)へ移管。

## 83. 第38回管理回答：D案必須負例の範囲に関する再監査（2026-10-27 JST）

<a id="831-結論と確認範囲"></a>
<a id="832-残修正事項"></a>
<a id="833-次の手順と承認範囲"></a>
本文は[GPU診断調査報告書 S83](stage5_s5_19_4e_3_gpu_diagnostic_report.md#83-第38回管理回答d案必須負例の範囲に関する再監査2026-10-27-jst)へ移管。

## 84. REF-R1cへの対応：D案専用の必須負例（2026-10-27 JST）

<a id="841-d案の必須参考適用外実行前に固定"></a>
<a id="842-確認範囲"></a>
<a id="843-依頼"></a>
本文は[GPU診断調査報告書 S84](stage5_s5_19_4e_3_gpu_diagnostic_report.md#84-ref-r1cへの対応d案専用の必須負例2026-10-27-jst)へ移管。

## 85. 第39回管理回答：D案必須負例の再監査受入と記録用GPU実行承認（2026-10-27 JST）

<a id="851-結論と確認範囲"></a>
<a id="852-修正の確認結果"></a>
<a id="853-実行範囲と結果の確認"></a>
本文は[GPU診断調査報告書 S85](stage5_s5_19_4e_3_gpu_diagnostic_report.md#85-第39回管理回答d案必須負例の再監査受入と記録用gpu実行承認2026-10-27-jst)へ移管。

## 86. D案記録用GPU検証の初回実行：U0の実行環境の不備による停止と修正（2026-10-27 JST）

<a id="861-run記録の確認"></a>
<a id="862-原因と修正"></a>
<a id="863-依頼"></a>
本文は[GPU診断調査報告書 S86](stage5_s5_19_4e_3_gpu_diagnostic_report.md#86-d案記録用gpu検証の初回実行u0の実行環境の不備による停止と修正2026-10-27-jst)へ移管。

## 87. 第40回管理回答：初回停止とimport修正の監査・再実行承認（2026-10-27 JST）

<a id="871-結論と確認範囲"></a>
<a id="872-実行記録の監査"></a>
<a id="873-修正コードの確認"></a>
<a id="874-再実行の承認範囲"></a>
本文は[GPU診断調査報告書 S87](stage5_s5_19_4e_3_gpu_diagnostic_report.md#87-第40回管理回答初回停止とimport修正の監査再実行承認2026-10-27-jst)へ移管。

## 88. D案記録用GPU検証の再実行結果（2026-10-27 JST）

<a id="881-run記録の照合"></a>
<a id="882-結果の概要"></a>
<a id="883-u0と演算単体u2u3"></a>
<a id="884-w参照経路の決定性w1と本番の揺らぎとの対応w2"></a>
<a id="885-識別力t3t4"></a>
<a id="886-解釈と次の判断事項提案実行はしていない"></a>
<a id="887-依頼"></a>
本文は[GPU診断調査報告書 S88](stage5_s5_19_4e_3_gpu_diagnostic_report.md#88-d案記録用gpu検証の再実行結果2026-10-27-jst)へ移管。

## 89. 第41回管理回答：D案再実行の監査と次の調査方針（2026-10-27 JST）

<a id="891-結論と証拠の確認"></a>
<a id="892-w1残差の調査方針"></a>
<a id="893-s4s5のt4の扱い"></a>
<a id="894-次の提出と承認範囲"></a>
本文は[GPU診断調査報告書 S89](stage5_s5_19_4e_3_gpu_diagnostic_report.md#89-第41回管理回答d案再実行の監査と次の調査方針2026-10-27-jst)へ移管。

## 90. W1残差の切り分け計画と、context勾配に影響する負例の設計（2026-10-27 JST）

<a id="901-記録から分かっていること計画の前提"></a>
<a id="902-w1残差の切り分け計画"></a>
<a id="903-context勾配に影響する負例の設計"></a>
<a id="904-旧t4新しい負例の対応案実行前に固定するもの"></a>
<a id="905-依頼"></a>
本文は[GPU診断調査報告書 S90](stage5_s5_19_4e_3_gpu_diagnostic_report.md#90-w1残差の切り分け計画とcontext勾配に影響する負例の設計2026-10-27-jst)へ移管。

## 91. 第42回管理回答：段階B設計修正の先行依頼（2026-10-27 JST）

<a id="911-作業順序と今回の依頼"></a>
<a id="912-段階bの修正要件"></a>
<a id="913-段階aとの接続条件"></a>
<a id="914-新負例n1n3の未解決事項"></a>
<a id="915-次の提出と承認範囲"></a>
本文は[GPU診断調査報告書 S91](stage5_s5_19_4e_3_gpu_diagnostic_report.md#91-第42回管理回答段階b設計修正の先行依頼2026-10-27-jst)へ移管。

## 92. 段階Bの修正版計画、段階Aからの移行条件、監査指摘への対応（2026-10-27 JST）

<a id="921-監査指摘への対応表"></a>
<a id="922-段階a設定ごとの状態分類と段階bへの移行条件"></a>
<a id="923-段階bの修正版計画"></a>
<a id="924-n1n3の修正設計実装承認の対象外914への回答"></a>
<a id="925-依頼"></a>
本文は[GPU診断調査報告書 S92](stage5_s5_19_4e_3_gpu_diagnostic_report.md#92-段階bの修正版計画段階aからの移行条件監査指摘への対応2026-10-27-jst)へ移管。

## 93. 第43回管理回答：段階B修正版の監査と文書修正の先行依頼（2026-10-27 JST）

<a id="931-結論と作業順序"></a>
<a id="932-文書修正依頼"></a>
<a id="933-受け入れ可能と判断した修正"></a>
<a id="934-次の提出と承認範囲"></a>
本文は[GPU診断調査報告書 S93](stage5_s5_19_4e_3_gpu_diagnostic_report.md#93-第43回管理回答段階b修正版の監査と文書修正の先行依頼2026-10-27-jst)へ移管。

## 94. 段階B計画の文書修正（B-R1・B-R2）（2026-10-27 JST）

<a id="941-b-r1対象層のbias"></a>
<a id="942-b-r2d2への送付とs6"></a>
<a id="943-921の対応表の該当行の置き換え"></a>
<a id="944-依頼"></a>
本文は[GPU診断調査報告書 S94](stage5_s5_19_4e_3_gpu_diagnostic_report.md#94-段階b計画の文書修正b-r1b-r22026-10-27-jst)へ移管。

## 95. 第44回管理回答：文書修正の受入と段階A実装着手承認（2026-10-27 JST）

<a id="951-確認結果と判断"></a>
<a id="952-軽微な表記訂正と維持条件"></a>
<a id="953-承認範囲と次の提出"></a>
本文は[GPU診断調査報告書 S95](stage5_s5_19_4e_3_gpu_diagnostic_report.md#95-第44回管理回答文書修正の受入と段階a実装着手承認2026-10-27-jst)へ移管。

## 96. 段階Aの実装（2026-10-27 JST）

<a id="961-ファイル"></a>
<a id="962-計画への対応"></a>
<a id="963-実行量902から変更なし"></a>
<a id="964-確認範囲"></a>
<a id="965-依頼"></a>
本文は[GPU診断調査報告書 S96](stage5_s5_19_4e_3_gpu_diagnostic_report.md#96-段階aの実装2026-10-27-jst)へ移管。

## 97. 第45回管理回答：段階A実装の監査と修正依頼（2026-10-27 JST）

<a id="971-結論と監査範囲"></a>
<a id="972-修正依頼"></a>
<a id="973-確認できた対応と検証範囲"></a>
<a id="974-次の提出と承認範囲"></a>
本文は[GPU診断調査報告書 S97](stage5_s5_19_4e_3_gpu_diagnostic_report.md#97-第45回管理回答段階a実装の監査と修正依頼2026-10-27-jst)へ移管。

## 98. 段階A実装の修正（A-R1〜A-R3）（2026-10-27 JST）

<a id="981-修正事項への対応"></a>
<a id="982-確認範囲"></a>
<a id="983-依頼"></a>
本文は[GPU診断調査報告書 S98](stage5_s5_19_4e_3_gpu_diagnostic_report.md#98-段階a実装の修正a-r1a-r32026-10-27-jst)へ移管。

## 99. 第46回管理回答：段階A再監査の受入とD1記録用GPU実行承認（2026-10-27 JST）

<a id="991-結論と確認範囲"></a>
<a id="992-修正の確認結果"></a>
<a id="993-静的確認と実行後の確認事項"></a>
<a id="994-承認範囲と次の提出"></a>
本文は[GPU診断調査報告書 S99](stage5_s5_19_4e_3_gpu_diagnostic_report.md#99-第46回管理回答段階a再監査の受入とd1記録用gpu実行承認2026-10-27-jst)へ移管。

## 100. 段階A D1の実行結果（2026-10-27 JST）

<a id="1001-記録の照合"></a>
<a id="1002-各設定の結果段階aの分類"></a>
<a id="1003-s3のw2不成立"></a>
<a id="1004-d2への送付と段階bの候補記録が示すもの自動の承認ではない"></a>
<a id="1005-次の判断事項提案実行はしていない"></a>
本文は[GPU診断調査報告書 S100](stage5_s5_19_4e_3_gpu_diagnostic_report.md#100-段階a-d1の実行結果2026-10-27-jst)へ移管。

## 101. 第47回管理回答：D1結果の受入と次の調査方針（2026-10-27 JST）

<a id="1011-確認結果"></a>
<a id="1012-ユーザー採用による判断"></a>
<a id="1013-s3の調査計画に求める区別"></a>
<a id="1014-次の提出と維持事項"></a>
本文は[GPU診断調査報告書 S101](stage5_s5_19_4e_3_gpu_diagnostic_report.md#101-第47回管理回答d1結果の受入と次の調査方針2026-10-27-jst)へ移管。

## 102. §101への対応：D2の実行準備、段階Bの実装、S3の既存記録の分析と調査計画（2026-10-27 JST）

<a id="1021-d2実行の準備"></a>
<a id="1022-段階b実装"></a>
<a id="1023-s3既存記録の分析"></a>
<a id="1024-s3追加の調査計画案実行の承認は求めるが未実施"></a>
<a id="1025-依頼"></a>
本文は[GPU診断調査報告書 S102](stage5_s5_19_4e_3_gpu_diagnostic_report.md#102-101への対応d2の実行準備段階bの実装s3の既存記録の分析と調査計画2026-10-27-jst)へ移管。

## 103. 段階A D2の実行結果（2026-10-27 JST）

<a id="1031-記録の照合"></a>
<a id="1032-結果"></a>
<a id="1033-段階aのまとめ"></a>
<a id="1034-依頼"></a>
本文は[GPU診断調査報告書 S103](stage5_s5_19_4e_3_gpu_diagnostic_report.md#103-段階a-d2の実行結果2026-10-27-jst)へ移管。

## 104. 第48回管理回答：段階A完了の確認、段階Bコード・S3調査計画の監査（2026-10-27 JST）

<a id="1041-d2記録の受入と段階a完了"></a>
<a id="1042-段階bコードの監査と修正依頼"></a>
<a id="1043-s3既存記録分析の確認"></a>
<a id="1044-s3追加調査計画1024の監査と修正依頼"></a>
<a id="1045-次の提出と承認範囲"></a>
本文は[GPU診断調査報告書 S104](stage5_s5_19_4e_3_gpu_diagnostic_report.md#104-第48回管理回答段階a完了の確認段階bコードs3調査計画の監査2026-10-27-jst)へ移管。

## 105. §104への対応：段階Aの完了、段階Bのコード修正（LB-R1〜LB-R5）、S3の修正版計画（S3-R1〜S3-R5）（2026-10-27 JST）

<a id="1051-段階a"></a>
<a id="1052-段階blb-r1lb-r5への対応"></a>
<a id="1053-s3修正版の調査計画s3-r1s3-r5を反映"></a>
<a id="1054-確認範囲"></a>
<a id="1055-依頼"></a>
本文は[GPU診断調査報告書 S105](stage5_s5_19_4e_3_gpu_diagnostic_report.md#105-104への対応段階aの完了段階bのコード修正lb-r1lb-r5s3の修正版計画s3-r1s3-r52026-10-27-jst)へ移管。

## 106. 第49回管理回答：段階B結果の受入とS3調査script実装着手承認（2026-10-27 JST）

<a id="1061-105再監査と実行承認の記録"></a>
<a id="1062-記録の照合"></a>
<a id="1063-結果と受入判断"></a>
<a id="1064-s3調査scriptの実装着手承認"></a>
<a id="1065-維持事項"></a>
本文は[GPU診断調査報告書 S106](stage5_s5_19_4e_3_gpu_diagnostic_report.md#106-第49回管理回答段階b結果の受入とs3調査script実装着手承認2026-10-27-jst)へ移管。

## 107. S3調査scriptの実装（2026-10-27 JST）

<a id="1071-ファイル"></a>
<a id="1072-計画補足への対応"></a>
<a id="1073-実行量"></a>
<a id="1074-確認範囲"></a>
<a id="1075-依頼"></a>
本文は[GPU診断調査報告書 S107](stage5_s5_19_4e_3_gpu_diagnostic_report.md#107-s3調査scriptの実装2026-10-27-jst)へ移管。

## 108. 第50回管理回答：S3調査scriptの監査と修正依頼（2026-10-27 JST）

<a id="1081-結論と確認範囲"></a>
<a id="1082-修正依頼"></a>
<a id="1083-確認できた実装と検証範囲"></a>
<a id="1084-次の提出と維持事項"></a>
<a id="1085-収録内容の確認2026-10-28-jst"></a>
本文は[GPU診断調査報告書 S108](stage5_s5_19_4e_3_gpu_diagnostic_report.md#108-第50回管理回答s3調査scriptの監査と修正依頼2026-10-27-jst)へ移管。

## 109. S3調査scriptの修正（SP-R1〜SP-R4）（2026-10-28 JST）

<a id="1091-修正事項への対応"></a>
<a id="1092-確認範囲"></a>
<a id="1093-依頼"></a>
本文は[GPU診断調査報告書 S109](stage5_s5_19_4e_3_gpu_diagnostic_report.md#109-s3調査scriptの修正sp-r1sp-r42026-10-28-jst)へ移管。

## 110. 第51回管理回答：S3調査scriptの再監査とW2群別記録の修正依頼（2026-10-28 JST）

<a id="1101-結論と確認範囲"></a>
<a id="1102-確認できた対応"></a>
<a id="1103-残件sp-r3aw2の群ごとの途中結果保持"></a>
<a id="1104-検証範囲と次の提出"></a>
本文は[GPU診断調査報告書 S110](stage5_s5_19_4e_3_gpu_diagnostic_report.md#110-第51回管理回答s3調査scriptの再監査とw2群別記録の修正依頼2026-10-28-jst)へ移管。

## 111. S3調査scriptの修正（SP-R3a：W2の群ごとの途中結果保持）（2026-10-28 JST）

<a id="1111-対応"></a>
<a id="1112-確認範囲"></a>
<a id="1113-依頼"></a>
本文は[GPU診断調査報告書 S111](stage5_s5_19_4e_3_gpu_diagnostic_report.md#111-s3調査scriptの修正sp-r3aw2の群ごとの途中結果保持2026-10-28-jst)へ移管。

## 112. 第52回管理回答：S3調査再監査の受入と記録用GPU実行承認（2026-10-28 JST）

<a id="1121-結論"></a>
<a id="1122-更新箇所の確認"></a>
<a id="1123-実行承認の範囲"></a>
<a id="1124-維持事項"></a>
本文は[GPU診断調査報告書 S112](stage5_s5_19_4e_3_gpu_diagnostic_report.md#112-第52回管理回答s3調査再監査の受入と記録用gpu実行承認2026-10-28-jst)へ移管。

## 113. S3調査の実行結果（2026-10-28 JST）

<a id="1131-記録の照合"></a>
<a id="1132-重心からの距離絶対l2距離"></a>
<a id="1133-所見補助的なもの原因の確定ではない"></a>
<a id="1134-既存w2の試行別の再計算探索的合否の試験ではない"></a>
<a id="1135-まとめと次の判断事項提案実行はしていない"></a>
本文は[GPU診断調査報告書 S113](stage5_s5_19_4e_3_gpu_diagnostic_report.md#113-s3調査の実行結果2026-10-28-jst)へ移管。

## 114. 第53回管理回答：S3限定調査の完了とG比較規則の設計議論への移行（2026-10-28 JST）

### 114.1 実行記録の確認

§113と`.tmp/s5_19_verify/v2_s3_w2_probe/20261028T133433Z/`の保存JSONを確認した。3ファイルのSHA-256は§113.1の記載と一致し、記録されたソースhashと確認時の現行ファイルに差はなかった。これは保存ファイルとの照合であり、別途のlauncher出力ログとの照合を行ったという意味ではない。

U0・S3の記録収集、前段検証、6試行・48 pass、参照2変種のR内・Q内の反復一致、距離・W2の集計、最終同期が完了していることを確認した。REFの8 passはD1 run `20261027T075505Z_D1`のS3参照勾配とhashが一致する。**今回の調査記録を受け入れる。**

### 114.2 §113.5事項3への回答：限定調査のクローズ

ユーザーは管理側の推奨案を採用した。**(a)今回の限定調査を完了・クローズとし、(b)W2の位置づけをG比較規則・参照経路の受入条件の検討で別議題として扱う。** 同じ測定を繰り返して通過を探す追加実行は行わない。

クローズ時の説明は、原因を確定したように読める「小さな系統的なずれと標本依存が重なったもの」という表現ではなく、以下とする。

> S3のW2不成立について、`decoder_FP3`で参照と本番の差を示す補助所見と、W2の比が本番標本に依存して基準をまたぐことを確認した。積の丸めも差に寄与する候補として支持されたが、不成立の原因・各要因の寄与は未確定。今回の限定調査は完了とし、既存の`W2_not_met`は維持する。

根拠は、同じ参照勾配に対して本番の標本を替えると比が約1.06〜1.62となり事前基準1.5をまたいだこと、REFの重心距離がR・Qの`decoder_FP3`で観測範囲を超え、積の丸めを変えると距離が縮まったがQでは範囲外に残ったことである。有限標本・重心の自己包含・丸め変種の加算が本番とは異なるという限界を維持する。

「限定調査完了」は、S3の問題解消、S3の再合格、参照経路の採用、D案全体の成立を意味しない。

### 114.3 W2の位置づけと次の設計議題

W2は本番の少数反復の最大差に基づくため、同じ参照でも標本によって成立・不成立が変動することが今回示された。ただし、現行W2はT3・T4へ進むためのgateであり、「補助基準だから参考扱いにする」と直ちに変更すると、S3の不成立を事後的に回避することになる。現行gateは、別途の設計判断があるまで維持する。

次の規則案では、以下の3つを分けて整理する。

| 確認すること | 必要な根拠 |
| --- | --- |
| 参照演算が意図した計算をしているか | 演算単体検証、forward維持、差し替え範囲 |
| 参照経路で実装上の誤りを検出できるか | 正常対照とT3・T4／代替負例の識別力 |
| 参照経路が本番経路をどこまで代表するか | W2を含む差の記録、丸め・加算順の違い、適用限界 |

参照経路で厳密に一致することだけでは、本番経路の正しさまで保証できない。W2を維持・再設計・参考指標化するいずれの案でも、失われる保証を何で補うかを先に定義する。§76.4の候補と既存調査結果を踏まえ、必要な保証、受入条件、未解決事項、追加検証が必要となる場合の範囲を明示する。今回の結果だけを理由に閾値を緩めたり、丸め参照を正式採用したりしない。

### 114.4 次の提出と維持事項

実装チャットは、管理書へ限定調査の完了と未解決状態を同期し、**追加GPU測定ではなく、既存結果を踏まえたG比較規則・参照経路の受入条件の設計案**を提出する。設計案でW2の扱いを独立した判断事項として整理し、今回のS3不成立の記録を保持する。

今回、新たなコード変更・GPU実行・gate変更は承認しない。段階A・段階BおよびS3限定調査の記録受入と、D案全体の成立を区別する。S3の既存`W2_not_met`、T3・T4等の識別力の未解決事項、D案全体未成立を維持する。参照経路のG比較規則の確定、V2への正式適用、既存V2・比較器の変更、V2全体合格・4e-4移行・実artifact/private読取り・正式学習の追加承認は含めない。初回V2の107 pass・15 inconclusive、設計用測定の6候補未成立、internal_testの封印を維持する。

## 115. 管理回答：調査記録の分離とS19-4e-3への復帰（2026-10-28 JST）

ユーザーの採用方針に従い、S54〜S113を[GPU診断調査報告書](stage5_s5_19_4e_3_gpu_diagnostic_report.md)へ移管した。番号と本文は維持し、本体の更新履歴も保持する。更新履歴等のS54〜S113参照は移管先の同番号を指す。S114の判断は本体に残す。

S5-19実装チャットは新規開設せず継続し、S19-4e-3へ戻る。原因の完全解明を復帰の必須条件とせず、次は判定不能15件と既存調査の対応・不足を整理し、G比較規則、参照経路の役割、W2の扱い、正常対照・負例の識別力、判定不能条件を設計する。設計判断後に必要な識別力検証とV2への統合・影響範囲の再検証へ進む。今回の復帰はV2全体合格・4e-4移行の承認ではない。追加GPU実行等の承認境界はS114を維持する。

今後、診断の長期化が見込まれる場合（例えば報告が10節を超える見込み）は、途中の調査用サブステップを設ける。開始前に目的・対象範囲・成果物・調査の上限と停止条件、特に「何を満たしたら本題へ戻るか」を固定し、調査文書と専用実装チャットを用意する。既存の調査報告書を継続するか新規作成するかは内容に応じて判断し、本体には調査先・進捗・復帰判断を記録する。今回は既存60節の記録整理であり、新たな調査チャットは開設しない。

## 116. S19-4e-3：G比較規則・参照経路の受入条件の設計案（2026-11-01 JST）

§114・§115を確認し、コミット`31a5722`の後に、既存の記録だけを使って設計案をまとめた。**コードの変更、GPU実行、gateの変更はしていない。** 以下で「調査報告書S○○」は[GPU診断調査報告書](stage5_s5_19_4e_3_gpu_diagnostic_report.md)の同じ番号の節を指す。数値はすべて合成fixture・今回の実装と環境（RTX 5090、torch 2.7.1+cu128）での観測であり、実データ・別条件へ一般化しない。

本節は設計案であり、採用を求める規則・数値はすべて候補である。初回V2（run `20261025T122124Z`）の107 pass・15 inconclusive、設計用測定の6候補未成立、S3の`W2_not_met`、D案全体の未成立は変えない。採用された規則は、検証仕様の別版として固定し、新しいrunで確認する。過去の結果を新しい規則で読み替えることはしない。

### 116.1 判定不能15件と既存調査の対応・不足

設計用測定・参照検証の設定（S1〜S9）は、初回V2のcaseと次のように対応する。S1はV-GRAD-4:C0、S2はV-GRAD-4:C1-3、S3はV-GRAD-4:C2-4、S4〜S6はV-GRAD-2:C1-2・C2-2・C1-4、S7はV-GRAD-3:C1-4、S8・S9はV-VID-1:C0・C2-1（調査報告書S68.1）。

| case（初回V2の判定不能） | 確かめる内容 | 既存調査で分かったこと | 足りないこと |
| --- | --- | --- | --- |
| V-ADP-3 C2-4（1件） | 特徴リストの所有の誤り（負例fixture）を検出できること。前提として、正常な対照がG基準で一致すること | 本番経路の揺らぎ（`noise_total`約1.05e-4）は、OpenPointsのgrouping・three_interpolateのbackward（`atomicAdd`）から来るという強い傍証がある（S62）。同じpreset・同じcheckpoint区間の経路（S3＝V-GRAD-4:C2-4）は、D1の参照経路で反復が正確に一致した（S100） | V-ADP-3の正常な対照と負例fixtureを、参照経路では測っていない。負例の検出基準（全体≥1e-3等）は揺らぎより十分大きいが、正常な対照が判定できないために、負例の判定まで進めていない |
| V-GRAD-2 C1-2・C2-2（2件） | checkpointの有無でcontext経路の勾配が変わらないこと | 参照経路（既定の設定）でS4・S5のcontext族は反復・R×Qとも正確に一致し、W2も成立した（S88）。T3の必須負例はすべて検出した。T4（再計算時の入力のずれ）は、構造上context族の勾配に届かず、未評価（S88・S89） | context族に効く負例（N1・N2：tokenizer・fusionへの入力のずれ、N3：C2のtokenの取り違え）は設計だけで、未実装（S92.4・S93）。S4・S5はD1では測っていない（既定の設定で一致していたため） |
| V-GRAD-3 C1-4・C2-4（2件） | SA3の3つの枝の勾配の和が、全体の勾配と一致すること | S7（C1-4）は、参照経路で反復が正確に一致し、枝の和と全体の差は全体4.5e-8・channel最大6.9e-8（候補1e-6以下）。全体とchannel局所の必須負例をすべて検出した（S88） | C2-4は参照経路で測っていない |
| V-GRAD-4 C1-3（1件） | checkpointの有無で全parameterの勾配が変わらないこと | S2（C1-3）は、参照経路（既定の設定）では1つのconv weightに残差があったが、D1（cuDNNの決定性）で反復が正確に一致し、W2も成立した（S100）。残差は、そのconvのweight勾配の計算で、固定入力でも再現し、cuDNNの決定性で消えた（S106） | D1の参照経路でのT3・T4（識別力）を測っていない。V-GRAD-4の他の8条件（初回V2でpass）も、新しい規則では測っていない |
| V-VID-1 全9条件（9件） | 先行動画Bを替えても、動画Aの勾配が変わらないこと | S8（C0）・S9（C2-1）は、D1の参照経路で反復が正確に一致し、W2も成立した（S100）。初回V2では、動画Aのlogitsの一致、Aを変えたときの感度、group分母の変化の検査はpassしている | 他の7条件を参照経路で測っていない。D1の参照経路でのT3を測っていない |

**関連する記録**：S3（V-GRAD-4:C2-4、初回V2ではpass）は、D1の参照経路で反復は正確に一致したが、W2が`decoder_FP3`で不成立だった。限定調査（S113・S114）で、同じ群に参照の小さな系統的なずれの補助所見と、W2の比が本番の標本で基準をまたぐことが確認されたが、原因は未確定である。

**15件に共通すること**：判定不能はすべて、比べる前の反復の揺らぎ（L-1の`noise_total`＞1e-4）による。forward・lossは反復で完全に一致し（S62）、checkpointや動画の分離に不具合があることを示す所見は、どの調査にもない。ただし、それは不具合がないことの確認ではない。

### 116.2 G比較が保証すべきこと（3つの層）

§114.3に従い、G比較の根拠を3つに分ける。

| 層 | 確かめること | 既存の根拠 | 不足 |
| --- | --- | --- | --- |
| (1) 参照演算の正しさ | 参照演算が意図した計算をしているか | U0（gradcheck、手計算例、4演算classのGPU単体検証）、捕捉した呼出しのU2・U3、forwardの維持、差し替えの範囲の記録（S88・S100） | 捕捉は各設定の最初のwindowの最初の数回だけ。gatherはモデル内で呼ばれず、合成入力でだけ確認 |
| (2) 識別力 | 参照経路で、実装上の誤りを検出できるか | 参照経路（既定の設定）でのT3：S4〜S7で必須負例をすべて検出（S88） | D1でのT3・T4、context族の負例（N1〜N3）、V-ADP-3の負例fixture、V-VID-1の他の条件、V-GRAD-3 C2-4 |
| (3) 本番の代表性 | 参照経路が本番経路をどこまで代表するか | W2の記録、U3（本番backwardの単体の差）、丸め積の変種（S113）、forwardが本番と同じこと | S3の`decoder_FP3`で、参照が本番の分布の中心から少しずれる補助所見がある（原因未確定）。積の丸め以外（加算の順序・精度）の違いは残る |

参照経路での厳密一致は(1)・(2)の上に成り立つ。それだけでは、本番経路の正しさ（(3)）までは保証しない。

### 116.3 G比較規則の案

**基本の考え方**：S5-19が確かめたいのは、checkpoint・動画の分離・枝の切り分け・保存と再開という**計算の組み立て（グラフ）の正しさ**である。本番経路では、OpenPointsの演算の揺らぎ（約1e-4）が、確かめたい差と同じ大きさになり、L-1の考え方では判定できない（S62・S75）。そこで、勾配の比較そのものは揺らぎのない**参照経路**で行い、本番経路では、揺らぎより十分大きな誤りの検出と、代表性の記録を行う。

| 名前 | 経路と条件 | 規則（候補） |
| --- | --- | --- |
| G-R（主たるG比較） | 検証processだけで、cuDNNの決定性（D1：`cudnn.deterministic=True`、`benchmark=False`、読み戻して記録）を要求し、grouping・three_interpolateのbackwardを参照に差し替える（単体検証で受理された演算だけ）。前提として、U0、forwardの維持、捕捉した演算の受入、反復の正確な一致（W1）を確かめる | checkpointの有無・先行動画B1／B2・保存と再開の比較：全体・各module群・各parameterで**厳密に一致**すればpass。差が0でなく、すべて相対1e-6以下ならneeds_review（自動ではpassにしない）。それを超えればfail。枝の和と全体の比較（V-GRAD-3）：全体と各channelで相対L2差 ≤ 1e-6ならpass、超えればfail（S7で測った4.5e-8・6.9e-8に基づく候補。C2-4で確かめてから固定する） |
| G-P（本番経路の補助） | 本番経路のまま（決定性の要求なし） | 現行のL-1の測定（`noise_total`とT）を記録として残す。揺らぎより十分大きな誤りの検出（G-neg：全体≥1e-3、logitsの差＞1e-5、意図した`CheckpointError`）は、本番経路でも必須とする。L-1の`noise_total`＞1e-4は、G-Pではinconclusiveではなく「本番経路の揺らぎの記録」とする |
| F（forward） | 本番経路 | 現行どおり（logits・lossの一致）。参照経路の差し替えはbackwardだけなので、forwardの比較は本番経路の結果がそのまま使える |

G-Rに必要な前提（どれかが成立しなければ、そのcaseはinconclusive。116.6）：

1. U0（gradcheck、手計算例、4演算classのGPU単体検証）が同じrunで成立している。
2. 決定性の設定が要求どおりで、実行中に変わらない（読み戻しで確認）。
3. その設定で捕捉した演算の単体検証が受理され、モデルが使う演算はすべて検証済みである（未検証の演算は差し替えずに止める）。
4. forwardが本番と同じである（forward属性が不変、差し替えの有無でモデル出力が正確に一致）。
5. 比べる経路のそれぞれで、反復が正確に一致する（W1）。

### 116.4 W2の扱い（独立した判断事項）

W2は、参照経路の勾配が本番経路の反復の広がりの中にあることを、本番5回の差の最大×1.5で確かめる。現行では、T3・T4へ進むためのgateである。S3の限定調査で、同じ参照に対して本番の標本を替えるだけで比が1.06〜1.62と動き、基準をまたぐことが分かった（S113）。§114.3のとおり、S3の不成立を理由にgateを外すことはしない。いずれの案でも、失われる保証を何で補うかを先に示す。

| 案 | 内容 | 失われる保証 | 補うもの | 注意 |
| --- | --- | --- | --- | --- |
| W2-a：現行のgateを維持 | 本番5回の差の最大×1.5を、全設定でgateとする | なし | — | 標本によって成立・不成立が分かれる位置にある群（S3の`decoder_FP3`）では、同じ実装でも結果が変わる。S3は先へ進めない |
| W2-b：gateとして再設計 | 本番の反復数を増やし（例：R 20回・Q 12回）、事前に固定した分布の指標（例：本番の各passから重心までの距離の範囲や上位分位点）と比べる | 小さい | — | 測定量が増える。分布の端に依存する点は残る。新しい基準も結果を見てから決めることになるので、根拠と固定の手順が要る |
| W2-c：gateから外し、代表性の記録とする | W2（とその比）を各設定で記録し、基準を超えた群は「代表性の要確認」として報告するが、T3・T4やG-Rの判定は止めない | 「参照の勾配が本番の広がりの中にある」ことを、先へ進む条件にしなくなる | (i) 演算単体で、参照と本番backwardが高精度の別算法とそれぞれ一致する（U2≤1e-6、U3≤1e-5、捕捉した全呼出し）。(ii) forwardが本番と同じで、差し替えはbackwardの2演算だけ。(iii) 本番経路のG-Pで、揺らぎより大きな誤り（G-neg）を検出できる。(iv) 基準を超えた群を記録に残し、原因が未確定であることを明記する | S5-19が確かめたいのはグラフの正しさであり、参照と本番で同じグラフ・同じ演算（backwardの加算順と精度だけが違う）を使うことは、(i)・(ii)で確かめている。ただし、本番経路の数値の正しさそのものは、参照経路の一致では保証されない |

**本チャットの見立て**：W2-cを推奨する。ただし、採用する場合も、S3の`W2_not_met`の記録は残す。新しい規則は、事前に版を固定してから、新しいrunで全設定に同じように当てはめる。W2-bは、代表性をgateとして残したい場合の選択肢になる。判断は管理側に委ねる。

### 116.5 正常対照と負例（識別力）

G-Rは厳密一致の規則なので、正常対照は「摂動のない比較で差が正確に0（V-GRAD-3は1e-6以下）」であり、負例は「摂動を加えた比較で差が0でない（V-GRAD-3は1e-6を超える）」ことで検出とする。検出に数えるのは、正常対照の成立、すべての差が定義済み、摂動の実効量が範囲内（0.9〜1.1倍）、の3つがそろった場合だけで、未定義・適用外は検出にも見逃しにも数えない（参照検証で実装済みの規則。S80〜S84）。

| 比較の型 | 必須の負例（案） | 状態 |
| --- | --- | --- |
| checkpoint・全parameter（V-GRAD-4） | T3：全体・局所・parameterの系統的摂動1e-3・1e-2。T4：再計算時だけの入力のずれ ε＝1e-5・1e-4・1e-3（勾配の実変化が0なら数えない） | 参照経路（既定の設定）ではW1が未成立で測れていない。D1で測る |
| checkpoint・context（V-GRAD-2） | T3（同上）。N1（tokenizerへの入力のずれ）、N2（fusionへの入力のずれ）、N3（C2だけ：tokenの取り違え。並べ替えだけの対照N3cより十分大きいこと）。旧T4は、context族の勾配に構造上届かないので、適用外として記録する | T3は検出済み（S88）。N1〜N3は未実装。N3の倍率は未固定 |
| 枝の和（V-GRAD-3） | T3：全体とchannel局所の系統的摂動1e-3・1e-2（1e-6を超えれば検出）。parameter型は適用外 | C1-4は検出済み（S88）。C2-4は未測定 |
| 動画の分離（V-VID-1） | T3（同上）。初回V2の感度の検査（動画Aを変えたときの変化、Bによるgroup分母の変化）は維持する | S8・S9のD1でのT3は未測定。他の7条件は未測定 |
| リストの所有の負例（V-ADP-3） | 既存の負例fixture（リストの再利用と書換え）。検出基準は現行どおり（全体≥1e-3、logitsの差＞1e-5、意図した`CheckpointError`）。正常な対照はG-Rで厳密に一致すること | 参照経路で未測定 |

### 116.6 判定不能（inconclusive）の条件

新しい規則で、caseをinconclusiveとするのは次の場合に限る。いずれもpassへは読み替えない。

| 条件 | 扱い |
| --- | --- |
| G-Rの前提（116.3の1〜5）のどれかが成立しない | inconclusive（理由を記録）。W1が成立しない場合は、どのparameter・群で一致しないかを記録する |
| 決定的な実装のない演算の例外、OOM、非有限値 | error（inconclusiveとは分ける） |
| 差がすべて相対1e-6以下で0でない（V-GRAD-3以外） | needs_review |
| その比較の型の識別力の検証（116.5）で、必須負例の見逃し・未評価が残っている | その型のG-Rの結果はinconclusive（識別力が確認できていない規則では合格にしない） |
| W2-a・W2-bを採用した場合のW2の不成立 | 後続へ進まずinconclusive（W2-cでは記録のみ） |

G-Pの`noise_total`＞1e-4は、新しい規則ではinconclusiveの理由にしない（116.3）。G-Pのfail（G-negの見逃し）は、G-Rの結果によらずfailとする。

### 116.7 設計の確定後に必要な検証と影響範囲（実行の承認は求めない）

1. **検証仕様の別版の固定**：116.3〜116.6のうち採用されたものを、版を上げて固定する。比較器（`s5_19_verify_common`）にG-R・G-Pの判定を加え、自己検査に新しい規則の負例（厳密一致・needs_review・前提の不成立・W1の不成立）を加える。
2. **識別力の検証**（設計用の測定、記録のみ）：比較の型ごとに、116.5の必須負例をD1の参照経路で測る。N1〜N3の実装、V-GRAD-3 C2-4、V-VID-1の他の条件を含む。ここで見逃し・未評価が残れば、その型の規則は採用しない。
3. **V2への統合**：V2でG比較（`g_compare`）を使うcase（V-ADP-3・V-GRAD-2・V-GRAD-3・V-GRAD-4・V-VID-1・V-SR-2）を、G-R・G-Pで判定するように変える。比較器そのものを検査するV-GRAD-5には、新しい規則の判定の検査を加える。
4. **影響範囲の再検証**：比較器とV2 caseが変わるので、V2は新しいrunで全122件をやり直す。初回V2でpassしたG比較（V-GRAD-4の8条件等）も、新しい規則で判定し直す（旧runの結果と混ぜない）。V1（CPU stub）は、比較器の変更の影響を受ける項目と自己検査・回帰を再実行する。容量・時間（V-CAP）は、G比較の変更の影響を受けないので、旧runの結果を流用できるかを、source差分の根拠とともに別に示す。
5. 各段階は、計画・実装・コード監査・GPU実行の承認を分けて受ける。

### 116.8 判断を求める事項

1. G比較の主たる規則を、参照経路（D1＋参照backward）での厳密一致（G-R）とし、本番経路は誤りの検出と記録（G-P）とする方向（116.3）。
2. W2の扱い：W2-a（維持）・W2-b（gateとして再設計）・W2-c（gateから外し記録とする、推奨）のどれにするか（116.4）。
3. 比較の型ごとの必須負例と、N3の対照との倍率を、識別力の検証の前に固定すること（116.5）。
4. 判定不能・needs_review・errorの条件（116.6）。
5. 116.7の進め方。まず1〜4の判断を受け、検証仕様の別版の案と、識別力の検証の計画を提出する。

参照経路でのG比較の規則の確定、V2への正式適用、既存V2・比較器の変更、V2全体合格・4e-4移行・実artifact/private読取り・正式学習は、この判断の後の別の承認とする。internal_testの封印を継続する。

## 117. 管理回答：G比較規則設計案の監査と仕様補足依頼（2026-11-01 JST）

### 117.1 監査対象と結論

§116、[検証仕様](stage5_s5_19_0_s6_4_verification_matrix.md)、`Stage5/checks/dummy/s5_19_verify_common.py`、`Stage5/checks/dummy/check_dummy_s5_19_v2_reference_check.py`、[GPU診断調査報告書](stage5_s5_19_4e_3_gpu_diagnostic_report.md)を照合した。今回は文書・コードの静的確認であり、新たな合成テスト・GPU実行は行っていない。

**設計の方向性は妥当だが、正式採用・実装着手の前に以下の仕様補足が必要である。** 過去の結果を保持し、新規則を別版・新runで検証する方針は§114・§115と整合する。追加の原因調査を先行させる必要はなく、既存記録に基づきS19-4e-3の完了条件を定義する作業として進める。

### 117.2 修正・補足事項

| ID | 対象 | 指摘と必要な対応 |
| --- | --- | --- |
| G-R1 | §116.3・§116.5：負例検出と判定結果 | §116.5は差が0でなければ検出とする一方、§116.3では差が相対1e-6以下なら`needs_review`となる。「非passとして異常を検知した」と「failとして検出した」を分け、必須負例に要求する結果を固定する。単に差が非0という理由だけで、規則の識別力が成立したと扱わない。 |
| G-R2 | §116.3・§116.6：G-Pの必須検査 | G-negの勾配差≥1e-3、logits差、意図した`CheckpointError`は元来リスト所有の負例向けであり、checkpoint・動画分離・保存再開へ一律には適用できない。比較型ごとに本番経路の正常対照・負例・検出条件を固定する。各条件の論理関係と、揺らぎだけを負例の検出として数えない条件も明示する。 |
| G-R3 | §116.3・§116.6：G-R比較の境界条件 | 現行比較器のkey・shape・`None`とゼロtensorの区別、有限性、参照normがゼロの場合の扱いを明示的に継承する。相対差の分母がゼロ・極小の場合、群・parameterの欠落、比較対象が空の場合の扱いも固定する。厳密一致・`needs_review`・failの判定に構造上の不一致を紛れ込ませない。 |
| G-R4 | §116.5・§116.7：保存・再開 | V-SR-2を変更対象に挙げているが、必須負例表に保存・再開の項目がない。復元直後のmodel・optimizer・counter・sampler・RNG状態の完全一致、forward、次の1回のbackwardという既存契約を維持し、G-R/G-Pの適用方法と識別力検証を追加する。複数回更新後のparameter差を新たな合否項目にはしない。 |
| G-R5 | §116.4：W2-cの補完保証 | U2/U3は捕捉した呼出しの検査であり、全window・全backward呼出しを検証したものではない。演算種類の網羅と入力例の網羅を区別し、「同じグラフ・同じ演算を確認済み」と一般化せず、確認範囲と限界を明記する。W2超過の記録だけで本番の大きな不整合も通過しないよう、G-P等で何を停止・不合格とするかを事前に定義する。 |
| G-R6 | §116.7：再検証範囲と来歴 | 新runで全122件をやり直す記述と、V-CAPの旧結果を流用する可能性が併記されている。今回は全122件を新runで実施する方針への統一を推奨する。V1を一部再実行とする場合は、共有比較器変更後の既存V1 gateのソース来歴条件を満たす方法を明示する。旧runの結果を新runのpassとして混在させない。 |

### 117.3 §116.8の5事項への回答

| 事項 | 管理側の判断・推奨 |
| --- | --- |
| 1. G-R/G-Pの分離 | **方向性を支持する。** 参照経路で確認できる保証と本番経路に残る保証を分ける。G-R1〜G-R4を反映した仕様の確認後に正式採用を判断する。 |
| 2. W2の扱い | **W2-cを条件付きで推奨する。** G-R2・G-R5の補完条件を先に固定する。旧`W2_not_met`は維持し、新規則による合格と区別する。この推奨だけで現行W2 gateを変更しない。 |
| 3. 必須負例の事前固定 | **支持する。** 対象case・preset・反復数・検出条件を一覧化し、N3の対照との倍率と、N3cの差がゼロの場合の扱いも測定前に固定する。 |
| 4. 判定不能・needs_review・error | **補足後に採用を判断する。** 前提未成立、明確な不一致、異常終了、識別力未確認を分け、複数の状態が発生した場合の優先順位も固定する。 |
| 5. 進め方 | **修正版の仕様案と識別力検証計画の提出へ進めてよい。** 現時点で比較器の変更・GPU実行の承認には進めない。 |

### 117.4 次の提出と承認境界

実装チャットはG-R1〜G-R6の対応を含む仕様案・検証計画を提出する。候補値と採用済みの値を分け、検証仕様の現行正本を未承認の案で上書きしない。必要な保証・正常対照・必須負例・判定規則・実行範囲・完了条件を事前に固定し、次の監査対象を明確にする。

原因解析の完全解消を待つのではなく、S19-4e-3を完了とする保証と条件の設計を進める。初回V2の107 pass・15 inconclusive、既存S3のW2不成立、D案全体未成立を維持する。今回の回答は規則の正式採用、V2への正式適用、既存V2・比較器の変更、追加GPU実行、V2全体合格、4e-4移行、実artifact/private読取り、正式学習を承認するものではない。internal_testの封印を継続する。

## 118. G比較規則の修正版仕様案と識別力の検証計画（G-R1〜G-R6への対応）（2026-11-01 JST）

§117を確認した。§116の設計案を、G-R1〜G-R6と§117.3の回答に沿って補い、検証仕様の別版（以下「版9案」）として提出する。**本節はすべて案であり、[検証仕様](stage5_s5_19_0_s6_4_verification_matrix.md)の現行正本は変更していない。** コードの変更・GPU実行もしていない。数値は、既存の値（現行の比較器にあるもの）と、今回の候補（「候補」と記す）を分けて示す。初回V2の107 pass・15 inconclusive、S3の`W2_not_met`、D案全体の未成立は維持する。

### 118.1 指摘への対応表

| ID・事項 | 対応 | 本節 |
| --- | --- | --- |
| G-R1 | 結果の状態を「異常を検知（pass以外）」と「failとして検出」に分ける。必須負例には**fail**を要求し、needs_reviewは負例の検出に数えない | 118.2・118.8 |
| G-R2 | G-Pの正常対照・負例・検出条件を比較の型ごとに固定する。勾配差による検出は、同じ経路の本番の揺らぎの10倍以上かつ1e-3以上（候補）に限り、正常対照で同じ条件が成立しないことを前提とする | 118.4 |
| G-R3 | 現行の比較器の順序（key → `None`とtensor → shape → 有限性）を継承し、構造の不一致は数値の判定と別の理由で記録する。分母が0・極小、群・parameterの欠落、比較対象が空の場合を固定する | 118.3 |
| G-R4 | V-SR-2の既存の契約（復元直後の状態E、forward F、次の1回のbackward G）を維持し、G-R・G-Pの適用方法と負例を加える。複数回の更新後のparameter差は合否に入れない | 118.5 |
| G-R5 | W2-cの補完保証について、演算の種類の網羅と入力例の網羅を分け、確認範囲と限界を書く。本番との大きな不整合で止める条件を事前に定義する | 118.6 |
| G-R6 | 再検証は、自己検査・V1全229件・V2全122件を、すべて新しいrunで行う方針に統一する。V-CAPの旧結果は流用しない | 118.10 |
| §117.3-3 | 必須負例の対象case・preset・反復数・検出条件と、N3の対照との倍率・N3cの差が0の場合を、測定前に固定する | 118.8 |
| §117.3-4 | 前提未成立・明確な不一致・異常終了・識別力未確認を分け、複数の状態が出た場合の優先順位を固定する | 118.7 |

### 118.2 結果の状態の用語（G-R1）

| 状態 | 意味 |
| --- | --- |
| pass | 規則を満たした |
| needs_review | 規則上の不一致はあるが、丸めの水準以内（118.3）。自動ではpassにしない。**異常を検知したが、failとして検出したのではない** |
| fail | 規則に明確に反した（構造の不一致を含む）。**failとして検出した** |
| inconclusive | 前提が成立しない、または識別力が確認できていないため、判定しない |
| error | 例外・OOM・非有限値・決定的な実装のない演算の例外・規則の入力不正 |

必須負例の検出は、その負例の比較で規則がfailを返し、かつ負例の対象（全体・群・parameter・channel）でfailの理由が出た場合だけ数える。needs_reviewは、異常の検知として記録するが、検出には数えない。差が0でないことだけで、規則の識別力が成立したとはしない。

### 118.3 G-R：参照経路での比較の仕様（G-R3）

**前提**（どれかが成立しなければ、そのcaseのG-Rは`inconclusive`。理由を記録する）：

| ID | 前提 |
| --- | --- |
| P1 | 同じrunのU0（gradcheck、手計算例、4演算classのGPU単体検証）が成立している |
| P2 | 決定性の設定（D1：`cudnn.deterministic=True`・`benchmark=False`・`deterministic_algorithms=False`・`CUBLAS_WORKSPACE_CONFIG`未設定）が読み戻しで確認され、実行中に変わらない |
| P3 | そのcaseで捕捉した演算の単体検証（U2・U3・forwardの対応・参照の反復一致・three_interpolateの丸め積の変種）が受理され、モデルが使う演算はすべて検証済み（未検証の演算は差し替えずに止める） |
| P4 | forwardが本番と同じ（forward属性が不変、差し替えの有無でモデル出力が正確に一致） |
| P5 | 比べる両側の経路のそれぞれで、反復（R 3回以上）の勾配が全parameterで正確に一致する（W1） |
| P6 | 本番との大きな不整合がない（118.6のH1） |

**比較の手順**（順序は現行の`compare_gradients`を継承する。最初に該当した理由で止める）：

| 順 | 内容 | 結果 |
| --- | --- | --- |
| 1 | 両側のparameter名の一覧（順序を含む）が一致する | 不一致はfail（`grad_keys`、構造） |
| 2 | parameterごとに、片側だけ`None` | fail（`none_vs_tensor`、構造）。値0のtensorは`None`ではない（現行どおり） |
| 3 | shapeが一致する | 不一致はfail（`grad_shape`、構造） |
| 4 | 両側の全要素が有限 | 非有限はerror（`grad_non_finite`） |
| 5 | 比べる対象：両側とも`None`のparameterは除外し、一覧を記録する。対象が1つもない（全parameterが両側`None`、または比べる部分集合が空） | error（`empty_comparison`。fixtureの誤りとして扱う） |
| 6 | 対象の全parameterで、値がビット単位で一致する（`torch.equal`） | pass |
| 7 | 一致しない場合：全体・各module群（現行の`group_of`による固定の群）・各parameterについて、相対L2差（float64、分母は参照側のnorm）を計算する | — |
| 8 | 分母が0：差も0なら0、差が0でなければfail（`zero_reference_mismatch`、比は`null`）。分母が極小（parameterの参照norm < 1e-12、現行の`NEAR_ZERO_REF`）：差のnorm < 1e-10（現行の`NEAR_ZERO_OTHER`）なら丸めの水準、それ以上ならfail（`near_zero_mismatch`） | — |
| 9 | 全体・全群・全parameterの相対差が、すべてR_REVIEW以下（候補：1e-6） | needs_review |
| 10 | それ以外 | fail（`exact_rule`、数値）。どの単位で超えたかを記録する |

- 構造の理由（`grad_keys`・`none_vs_tensor`・`grad_shape`・`zero_reference_mismatch`・`empty_comparison`）は、数値の理由（`exact_rule`）と別の欄に記録する。needs_reviewの判定に構造の不一致が入ることはない（手順1〜5・8が先に止める）。
- 比べる部分集合（V-GRAD-2のcontext部分など）にも、同じ手順をそのまま適用する。

**枝の和（V-GRAD-3、SA3特徴勾配）**：手順1〜5は1つのtensorに対して行う。その後、全体と各channel（256）の相対L2差（float64、分母は全枝の勾配のnorm）が、すべてB_TOL以下ならpass、超えればfail（`branch_sum`）とする。channelの分母が0の場合は、差も0なら0、そうでなければfail。B_TOLの候補は1e-6で、識別力の検証（118.9）でC1-4・C2-4の正常対照の値を測ってから固定する。測った値がB_TOLに近い（B_TOLの1/10を超える）場合は固定せず、管理側へ戻す。

### 118.4 G-P：本番経路の正常対照・負例・検出条件（G-R2）

G-Pは、本番経路（決定性の要求なし）での**揺らぎより十分大きな誤り**の検出である。勾配の差による検出は、次の条件D_Pをすべて満たす場合だけ数える。

- D_P1：負例を入れた比較の、対象の単位の相対L2差 ≥ max(1e-3, 10 × その経路の`noise_total`)（候補）。`noise_total`は現行のL-1と同じ測り方（同じ状態・fixtureで、比較の直前の3反復・3組の最大）で、同じ経路で測る。
- D_P2：同じ比較を負例なし（正常対照）で行ったとき、D_P1が成立しない（揺らぎだけでは検出にならないことの確認）。
- D_P3：負例の実効量の検査が成立する（摂動の場合は0.9〜1.1倍、注入の場合は注入の記録）。

logitsの差・`CheckpointError`による検出は、それを持つ負例（V-ADP-3）だけに使う。

| 比較の型（case） | 本番経路の正常対照 | 本番経路の負例 | 検出の条件 |
| --- | --- | --- | --- |
| checkpoint・全parameter（V-GRAD-4） | forward F（logits・lossの一致、現行）。L-1の`noise_total`を記録 | T4（再計算時だけの入力のずれ）ε＝1e-3（注入が記録どおりで、勾配の実変化があること） | D_P1〜D_P3 |
| checkpoint・context（V-GRAD-2） | 同上（context部分の`noise_total`も記録） | N1・N2（tokenizer・fusionへの入力のずれ）1e-3 | D_P1〜D_P3（対象はcontext部分） |
| 枝の和（V-GRAD-3） | 全枝と単独枝の和の相対差（SA3勾配）を記録 | SA3勾配への系統的摂動（全体）1e-2 | D_P1〜D_P3 |
| 動画の分離（V-VID-1） | 動画Aのlogitsの一致、Aを変えたときの感度、Bによるgroup分母の変化（現行の3検査） | 勾配への系統的摂動（全体）1e-2 | 現行の3検査がpass、かつD_P1〜D_P3 |
| リストの所有（V-ADP-3） | forward F（正常な実装、checkpointあり） | 既存の負例fixture（リストの再利用と書換え） | 現行どおり、(全体の相対差 ≥ 1e-3 かつ ≥ 10 × `noise_total`) **または** logitsの差 > 1e-5 **または** backwardの再計算中の意図した`CheckpointError`。無関係な例外はerror |
| 保存・再開（V-SR-2） | 状態Eの完全一致、forward F（現行） | 118.5 | 118.5 |

- G-Pの正常対照（forward F・現行の検査）がfailならfail。負例が検出されなければ、そのcaseは`inconclusive`（本番経路の識別力が不足）とする。
- L-1の`noise_total`が1e-4を超えることは、新しい規則ではinconclusiveの理由にしない（記録のみ）。

### 118.5 V-SR-2（保存・再開）の扱い（G-R4）

現行の契約（state Eの完全一致、forward F、次の1回のbackward G）をそのまま維持する。複数回の更新後のparameter差は、合否に入れない（検証仕様K3、現行どおり）。

| 部分 | 現行 | 版9案 |
| --- | --- | --- |
| (a) 状態E | model・optimizer・counter・sampler（状態・epoch記録・次のorder）・RNG（保存値＝保存直前の実状態、復元直後＝保存直前）の完全一致 | 変更なし |
| (b) forward F | 保存しなかったmodelと再開したmodelのlogits・loss | 変更なし（本番経路） |
| (c) 次のbackward G | 保存しなかったmodel（checkpointなし）の3反復でL-1を測り、再開したmodel（checkpointあり）と比べる | G-R：同じ経路（両側ともcheckpointあり）で、保存しなかったmodelと再開したmodelの次の1回のbackwardを比べる（前提P5は両方のmodelで確かめる）。checkpointの有無の一致はV-GRAD-4で確かめるので、ここでは混ぜない。G-P：両側の本番経路の勾配の差と`noise_total`を記録する |

負例（識別力の検証で測る）：(n1) 再開後に、1つのparameterを相対1e-3だけ変える（Eがfail、G-Rがfail）。(n2) RNGの復元を1つ省く（Eがfail）。(n3) 次のbackwardの勾配への系統的摂動（全体・局所・parameter）1e-3・1e-2（G-Rがfail）。(a)のEで検出できる負例と、(c)のGで検出できる負例を、別々に記録する。

### 118.6 W2-cを採用する場合の補完保証と停止条件（G-R5）

**確認範囲と限界**（W2-cの根拠として書く内容）：

| 項目 | 確認したこと | 限界 |
| --- | --- | --- |
| 演算の種類 | モデルのbackwardで差し替えたのはgroupingとthree_interpolateの2種類だけで、どちらも単体検証の範囲内（op_coverage）。gatherはモデル内で呼ばれなかった | 測ったfixture・presetでの観測。新しいpreset・入力条件では、caseごとにop_coverageを記録し、未検証の演算は差し替えずに止める（P3） |
| 入力例 | 各設定の最初のwindowの1回のforwardで、各演算の最初の4呼出し（合計72呼出し）と、合成入力の8例 | 全window・全呼出しを検証したものではない。標本の外の呼出しの正しさは、モデル全体の比較（G-R）と反復一致（P5）に依存する |
| 参照と本番の違い | 差し替えるのはbackwardの加算の順序と精度（参照は正確な積・float64の固定順、本番はfloat32の積と`atomicAdd`）。forwardは同じ | 本番経路の数値の正しさそのものは、参照経路の一致では保証されない。S3の`decoder_FP3`に、参照の小さな系統的なずれの補助所見がある（原因未確定） |

「同じグラフ・同じ演算を確認済み」とは一般化せず、上の範囲を各runの記録とsummaryに書く。

**停止・不合格の条件**（W2を記録とした場合でも止めるもの）：

| ID | 条件 | 結果 |
| --- | --- | --- |
| H1 | 参照と本番の差（W2のacross）が、いずれかの群で相対1e-3以上（候補） | そのcaseのG-Rは`inconclusive`（大きな不整合。どちらの経路の誤りかを決めない）とし、管理側へ戻す |
| H2 | G-Pの正常対照（forward F、現行の検査）がfail | fail |
| H3 | G-Pの必須負例が検出されない | inconclusive |
| H4 | W2の比が1.5を超える群がある（現行の基準） | 記録し、summaryに「代表性の要確認」として群・比・本番の標本数を表示する。判定は止めない |

H4の記録は、旧`W2_not_met`（S3、run `20261027T075505Z_D1`）と区別して保存する。新しい規則のpassは、旧記録を書き換えない。

### 118.7 判定不能・needs_review・errorの条件と優先順位（§117.3-4）

| 分類 | 条件 | 状態 |
| --- | --- | --- |
| 異常終了 | 例外・OOM・非有限値・決定的な実装のない演算の例外・`empty_comparison`・規則の入力不正 | error |
| 明確な不一致 | G-Rの構造の不一致・`exact_rule`・`zero_reference_mismatch`・`near_zero_mismatch`・`branch_sum`。G-Pの正常対照のfail（H2）。V-SR-2の状態Eの不一致 | fail |
| 前提未成立 | G-Rの前提P1〜P6のどれか（H1を含む）。G-Pの負例が検出されない（H3） | inconclusive |
| 識別力未確認 | そのcaseの比較の型で、識別力の検証（118.9）の必須負例に見逃し・未評価が残っている | inconclusive |
| 丸めの水準の不一致 | G-Rの手順9 | needs_review |

1つのcaseに複数の状態が出た場合は、現行の`combine`と同じく、**error > fail > inconclusive > needs_review > pass**の順で最も重いものをcaseの状態とし、すべての理由を記録する。例：前提未成立（inconclusive）とG-Pの正常対照のfailが同時に出れば、caseはfailとし、前提未成立の理由も残す。

### 118.8 必須負例の一覧（測定前に固定する案）（§117.3-3）

対象は、V2でG比較を使う全41条件である（V-ADP-3：C1-3・C2-3・C1-4・C2-4、V-GRAD-2：C1-1〜C2-4の8、V-GRAD-3：C1-4・C2-4、V-GRAD-4・V-VID-1・V-SR-2：各C0〜C2-4の9）。反復は、各経路でR 5回・Q 3回（設計用測定・参照検証と同じ固定順`R,Q,R,Q,R,Q,R,R`）。摂動のseedは設計用測定の規則（`seed_for`）による。

| 比較の型 | 経路 | 必須の負例（大きさ） | 要求する結果 |
| --- | --- | --- | --- |
| V-GRAD-4 | G-R | T3：全体・局所（最小normの群）・parameter（その群の最小normのparameter）の系統的摂動（1e-3・1e-2）。T4：ε＝1e-5・1e-4・1e-3（実変化が0なら数えない） | 対象の単位でfail |
| V-GRAD-4 | G-P | T4 ε＝1e-3 | D_P1〜D_P3 |
| V-GRAD-2 | G-R | T3（context部分で同上）。N1・N2（1e-5・1e-4・1e-3）。N3（C2 presetだけ） | 対象の単位でfail。N3は118.8.1 |
| V-GRAD-2 | G-P | N1・N2（1e-3） | D_P1〜D_P3 |
| V-GRAD-3 | G-R | SA3勾配への系統的摂動：全体・channel局所（最小normのchannel）（1e-3・1e-2）。parameter型は適用外 | 全体または対象channelでfail（`branch_sum`） |
| V-GRAD-3 | G-P | 全体の系統的摂動1e-2 | D_P1〜D_P3 |
| V-VID-1 | G-R | T3（全体・局所・parameter、1e-3・1e-2） | 対象の単位でfail |
| V-VID-1 | G-P | 全体の系統的摂動1e-2 | D_P1〜D_P3 |
| V-ADP-3 | G-R・G-P | 既存の負例fixture | G-R：fail。G-P：現行の検出条件（118.4） |
| V-SR-2 | G-R・E | n1・n2・n3（118.5） | n1：EとG-Rでfail。n2：Eでfail。n3：対象の単位でfail |

**118.8.1 N3（C2のtokenの取り違え）の扱い**：N3（2番目と3番目のwindowのtokenを入れ替える）と、その対照N3c（同じく入れ替えたあと、mixの出力を元の順へ戻す：対応は正しく、加算の順序だけが変わる）を、同じ条件で測る。それぞれ、誤りを入れない正しい実行との勾配の差（実変化）を記録する。

- N3cの実変化が0でない場合：N3の実変化 ≥ 100 × N3cの実変化（候補）のとき、N3の比較でfailが出ていれば検出に数える。
- N3cの実変化が0の場合：N3の実変化が0でなく、N3の比較でfailが出ていれば検出に数える。
- N3の実変化が0の場合：検出にも見逃しにも数えない（未評価）。この場合、C2のV-GRAD-2の識別力は未確認として扱う。
- C1（mean）はtokenの順序に依存しないので、N3は適用外として記録する（検出に数えない）。

### 118.9 識別力の検証計画（記録のみ、実行の承認は求めない）

| 項目 | 内容 |
| --- | --- |
| 目的 | 118.8の必須負例が、版9案の規則（G-R・G-P）で、全41条件それぞれについて要求どおりに検出されるかを確かめる。あわせて、G-Rの正常対照（P5・比較の値）、V-GRAD-3のB_TOLの根拠となる値（C1-4・C2-4）、W2（H1・H4）を記録する |
| 実装 | 参照検証・段階A（D1）・S3調査の記録管理（1 targetを1 process、U0が1行目、invocationとの照合、逐次保存、読取り専用化、設定の読み戻し）をそのまま使う、新しい記録用scriptとして実装する。比較器（版9案のG-R・G-P）は、検証仕様の現行正本の比較器とは別の関数として、このscriptの中に置く（既存V2・比較器は変えない） |
| 対象 | U0と、41条件（118.8）。条件ごとに、G-R（D1＋参照backward）とG-P（本番経路）の両方を測る |
| 実行量の見込み（未実測） | 1条件あたり、参照・本番の各8 pass（R 5・Q 3）と、T4・N1〜N3・V-ADP-3・V-SR-2の負例の追加pass。合計でおよそ700〜900 pass。T3の摂動は保存した勾配への後からの加算で、GPUの計算を増やさない。所要時間は、設計用測定（739処理）の実績から1〜2時間程度と見込む |
| 停止条件 | 前提（P1〜P6）が成立しない条件は、その条件の後続を止めて`inconclusive`として記録する。例外・OOM・非有限値はその条件を止めて記録する。条件の失敗で全体を止めることはしない |
| 結果の扱い | 比較の型ごとに、必須負例の検出・見逃し・未評価を集計する。見逃し・未評価が1つでもある型は、その型の規則を採用しない（118.7の「識別力未確認」）。結果によらず、記録を添えて管理側へ戻す。候補値（R_REVIEW＝1e-6、B_TOL＝1e-6、D_P1の10倍・1e-3、H1の1e-3、N3の100倍）は、この検証の前に固定し、結果を見て変えない。変える必要が出た場合は、新しい計画として提出する |
| 合格の扱い | この検証は規則の識別力の確認であり、V2のcaseの合格ではない。V2の合否は、規則の採用後の新しいV2 run（118.10）で決める |

### 118.10 再検証の範囲と来歴（G-R6）

規則が採用され、比較器（`s5_19_verify_common`）とV2のcaseを変更した後は、次をすべて新しいrunで行う。

1. **比較器の自己検査**：版9案の判定（118.3の各手順、118.7の優先順位、構造と数値の理由の分離、空の比較・分母0・極小）を含めて、新しいrunで行う。
2. **V1全229件**：V1 gateは、記録したsourceのhashと現行ファイルの一致を照合する（§51.2-R4）。共有の比較器を変更すると旧V1 runはこの照合を通らないので、V1は**全件を新しいrunで**やり直す（一部だけの再実行はしない）。回帰10件も新しいrunで行う。
3. **V2全122件**：V-CAP（容量・時間）を含め、全件を新しいrunで行う（旧runの結果は流用しない）。初回V2でpassしたG比較も、版9案の規則で判定し直す。
4. 旧run（V1 `20261025T104759Z`、V2 `20261025T122124Z`、診断・調査の各run）は保持し、新しいrunの結果と1つのsummaryに混ぜない。旧runのpassを新しいrunのpassとして扱わない。

### 118.11 判断を求める事項

1. 版9案のG-R（118.3）・G-P（118.4）・V-SR-2（118.5）・状態と優先順位（118.2・118.7）の仕様。
2. W2-cを採用する場合の補完保証の記述と、停止条件H1〜H4（118.6）。
3. 必須負例の一覧とN3の扱い（118.8）、候補値（R_REVIEW・B_TOL・D_P1・H1・N3の倍率）の事前固定。
4. 識別力の検証計画（118.9）。承認されれば、記録用scriptを実装し、コード監査とGPU実行の承認を改めて受ける。
5. 再検証の範囲（118.10）：自己検査・V1全件・V2全件を新しいrunで行う。

規則の正式採用、V2への正式適用、既存V2・比較器の変更、追加のGPU実行、V2全体合格・4e-4移行・実artifact/private読取り・正式学習は、この判断の後の別の承認とする。internal_testの封印を継続する。

## 119. 管理回答：版9案・識別力検証計画の再監査（2026-11-01 JST）

### 119.1 対象と結論

§118、§117の修正依頼、検証仕様の現行正本、`s5_19_verify_common.py`、`s5_19_v2_cases_model.py`（V-ADP-3）、`s5_19_v2_cases_run.py`（V-SR-2）、参照検証・D1検証のコードを照合した。変更は報告書と管理書のみで、検証仕様正本・コードの変更はない。今回も静的監査であり、CPU/GPUテストは実行していない。

**対応は進んでいるが、版9案はまだ実装へ渡せるほど判定が一意になっていない。以下を文書で修正し、再監査する。記録用scriptの実装着手とGPU実行は保留する。** 原因調査への逆戻りは不要で、比較規則と実行計画の定義を修正する。

### 119.2 確認できた対応

- G-R1：異常の検知とfailによる検出を分け、通常の数値負例には対象単位でのfailを要求した点は適切。ただし期待例外を持つfixtureは119.3の扱いが必要。
- G-R2・G-R5：本番の正常対照と負例を比較型ごとに分け、ノイズに対する倍率、H1の停止条件、標本検証の限界を明記した方向性は支持する。数値の正式採用を意味しない。
- G-R3・G-R4：構造・数値・空比較の分類、保存再開の状態E／forward F／backward Gの分離を追加した点は適切。残件は下表のとおり。
- G-R6：自己検査・V1全229件・回帰10件・V2全122件を新runで再実行し、V-CAPも流用しない方針は受け入れる。これは将来の再検証範囲の承認であり、今回の実行承認ではない。自己検査追加でcatalog件数が変わる場合は、改訂版の期待集合と件数を固定する。
- 対象41条件（4＋8＋2＋9＋9＋9）の算術と対象caseの列挙は整合する。候補規則の検証とV2本検証の結果を分離する方針も適切。

### 119.3 実装前の残件

| ID | 対象 | 指摘と修正依頼 |
| --- | --- | --- |
| G9-R1 | §118.3：極小値・比較対象・一致の定義 | 手順8で極小parameterの絶対差を「丸めの水準」としても、手順9の「全parameterの相対差≤1e-6」を併用すると結局failとなり得る。極小parameterを相対判定から除外するのか、絶対・相対の両条件を要求するのか、全体・群の集計への扱いも含めて一意に定める。また現行コードは極小参照に対して相手側normを判定しており、案の差normとは異なるため、値の継承と規則の変更を区別する。両側が同じkeyを欠く・同じ群を落とす場合も検出できるよう期待parameter集合・群への割当を固定する。`torch.equal`は値の完全一致であってバイト単位の同一性ではないので、「ビット単位」を修正するかdtype・バイト照合を別途定義する。 |
| G9-R2 | §118.2・§118.7・§118.8：V-ADP-3の期待例外 | G-Pでは意図した`CheckpointError`を検出とするが、G-Rは一律failを要求し、例外はerrorとするため、同じ正当な検出が拒否される。現行V-ADP-3と同様、正常対照成立後、負例注入済み・backward再計算中・呼出し記録による帰属確認を満たす期待例外を、数値比較failと別の有効な検出種別として定義する。無関係な例外はerrorを維持する。負例内部のfail／期待例外と、検出試験自体の成功を別の欄に記録し、負例のfailをcase全体のfailとして単純集約しない。 |
| G9-R3 | §118.4・§118.7：本番正常対照とノイズの適用 | 正常対照でD_P1が成立した場合、負例だけでなく本番の正常比較が大きくずれている。これを単なる「負例未検出」へ吸収せず、少なくとも独立理由付きinconclusiveとして止め、G-Rがpassでもcaseを通さない。対象がcontext・SA3等の場合、差とノイズは同じ対象集合・同じ正規化で測る。どちらの経路の反復を使うか、両側で揺らぎが異なる場合の扱い、3反復とR5/Q3の記録から使う組を固定する。V-ADP-3のOR条件でも正常対照・注入帰属の前提を省略しない。 |
| G9-R4 | §118.5・§118.8：V-SR-2のG-P未定義 | G-P欄の参照先118.5には本番勾配差・noiseの記録しかなく、負例一覧もG-R・Eだけである。全41条件でG-R/G-Pを検証するという計画を満たすよう、V-SR-2にも本番経路の負例・正常対照・D_P等の検出条件を定義する。またn1のparameter変更はEで確実に検出できても、任意のparameter変更が必ず勾配を変えるとは限らない。対象parameterと実効変化を保証するfixtureを固定するか、n1をEの負例、n3をGの負例として分ける。RNG復元省略も保存状態と異なる状態を用意し、省略しても偶然一致する試験にしない。 |
| G9-R5 | §118.3・§118.6：前提と停止条件 | P3に追加した丸め積変種の受理条件が未定義である。独立の必須gateか参考記録かを明記し、必須なら閾値・適用対象・未定義時の扱いを固定する。H1の相対1e-3は旧W2比とは異なる新たな上限なので根拠と限界を示す。R/Qのどちらを対象とするか、全体・群・parameterの範囲、分母0・未定義・非有限値の扱いも明示する。W1不成立やU0不成立をinconclusiveとする規則と、非有限・例外をerrorとする規則では、元のerrorを前提未成立へ丸めず保存する。 |
| G9-R6 | §118.8・§118.9：反復・候補値・実行量 | P5の「R3回以上」と実行計画R5/Q3の関係、各負例の実行回数と正常対照の再利用を固定する。B_TOLは「測ってから固定」と「測定前に固定し変更しない」が併記されているため、事前固定した候補の採否を測定後に判断する、と統一する。41条件×参照/本番×8だけで656 passあり、700〜900 passの概算にはU0/U2/U3、forward照合、負例追加分の内訳がない。case別の実行数と上限、途中停止時の集計を提示する。G-RのD1設定がG-Pへ残らないよう、両経路の設定・復元・読戻しを固定する。 |

補足：枝の和のchannel比較の分母は、そのchannelの全枝勾配normなのか全tensorのnormなのかを明記する。局所負例の識別力に関わるため、既存S7のchannel比較と同じ定義を継承するなら、その旨を明示する。

### 119.4 §118.11への回答と次の範囲

1. **G-R・G-P・V-SR-2・状態分類**：方向性は支持するが、G9-R1〜G9-R4の修正前に仕様の確定はしない。状態の優先順位自体は支持し、期待する負例の結果と検証異常の集約を分ける。
2. **W2-c・H1〜H4**：条件付き推奨を維持する。G9-R3・G9-R5を補い、W2を記録扱いにした後も本番の正常比較の異常を見落とさない設計とする。候補H1を今回正式採用したとは扱わない。
3. **必須負例・候補値**：事前固定する方針を支持する。修正版に候補値の根拠、適用単位、境界値・未定義の扱いをまとめる。測定後に値を変える場合は別計画・別runとする。
4. **識別力検証計画**：記録用scriptの実装着手は保留。上記残件と実行量の内訳を文書で修正して再提出する。追加の原因解析やGPU測定を先行させる必要はない。
5. **再検証範囲**：119.2のとおり全件を新runで行う方針を受け入れる。実装・コード監査・GPU実行は段階ごとの別承認とする。

次は既存実装チャットで仕様の曖昧さを解消し、記録用scriptを実装できる条件を固定する。既存の107 pass・15 inconclusive、S3の`W2_not_met`、D案全体未成立は維持する。検証仕様正本・既存比較器・V2コードの変更、追加GPU実行、V2合格、4e-4移行、実artifact/private読取り、正式学習は今回承認しない。internal_testの封印を継続する。

## 120. 版9案の改訂（G9-R1〜G9-R6への対応）（2026-11-02 JST）

§119を確認した。§118の版9案のうち、指摘のあった箇所を本節で置き換える（§118の本文は提出時の記録として残す。本節に書かない部分は§118のとおり）。**本節も案であり、検証仕様の現行正本・既存の比較器・V2のコードは変更していない。** コードの変更・GPU実行もしていない。数値は、現行の比較器・参照検証から**継承する値**と、今回の**候補**を分けて示す。

### 120.1 対応表

| ID | 対応 | 本節 |
| --- | --- | --- |
| G9-R1 | 一致の定義（値の完全一致。バイト単位とは言わない）、期待parameter集合と群の割当の事前固定、極小parameterの扱い（絶対の条件だけで判定し、相対の判定から外す。全体・群の集計には含める）を一意にした。現行の極小規則（相手側のnorm）からの変更点を明記した | 120.2 |
| G9-R2 | 負例の結果を「負例内部の結果」と「検出試験の結果」に分け、V-ADP-3の期待`CheckpointError`を、数値のfailと別の有効な検出種別として定義した。負例のfailはcaseのfailに集約しない | 120.3 |
| G9-R3 | 本番の正常比較がずれた場合を、独立した理由付きのinconclusiveとして止める。差と揺らぎを同じ対象集合・同じ正規化で測り、使う反復の組を固定した | 120.4 |
| G9-R4 | V-SR-2に本番経路の正常対照・負例・検出条件を定義し、状態Eの負例と勾配Gの負例を分けた。RNGの負例は、保存状態と異なる状態を作ってから行う | 120.5 |
| G9-R5 | 丸め積の変種の受入を必須のgateとして、閾値・対象・未定義の扱いを固定した。H1の根拠・限界・対象・境界の扱いを書いた。前段のerrorを前提未成立へ丸めない | 120.6 |
| G9-R6 | P5をR 5回・Q 3回の全passに固定し、各負例の実行回数、正常対照の再利用、case別の実行数と上限、途中停止時の集計、B_TOLの扱い、G-RとG-Pの設定の分離を固定した | 120.7・120.8 |
| 補足 | 枝の和のchannel比較の分母は、そのchannelの全枝勾配のnorm（既存のS7のchannel比較を継承） | 120.2 |

### 120.2 G-Rの比較手順（§118.3の置換）（G9-R1・補足）

**期待parameter集合と群**：caseごとに、比べるmodelを構築した直後の`named_parameters()`（`requires_grad=True`のもの）の名前の一覧と順序を**期待parameter集合**として記録し、そのSHA-256を残す。部分集合を比べるcase（V-GRAD-2のcontext部分等）は、事前に決めた接頭辞（`s519_context.`）でこの集合から切り出す。各parameterの群は、現行の`group_of`で割り当て、群の一覧と割当を記録する。

**一致の定義**：2つのtensorの「値の完全一致」は、dtypeとshapeが同じで、全要素が等しいこと（`torch.equal`。有限性は先に確かめるので、NaNは含まない。`-0.0`と`+0.0`は等しいとみなす）とする。メモリ上のバイトが同一であることは求めない（この区別を記録の定義欄に書く）。

| 順 | 内容 | 結果 |
| --- | --- | --- |
| 1 | 両側のparameter名の一覧（順序を含む）が、それぞれ期待parameter集合と一致する（両側が同じkeyを欠く場合も検出する） | 不一致はfail（`grad_keys`、構造） |
| 2 | parameterごとに、片側だけ`None` | fail（`none_vs_tensor`、構造）。値0のtensorは`None`ではない |
| 3 | dtypeとshapeが一致する | 不一致はfail（`grad_dtype`・`grad_shape`、構造） |
| 4 | 両側の全要素が有限 | 非有限はerror（`grad_non_finite`） |
| 5 | 両側とも`None`のparameterは比較から除外し、一覧を記録する。除外の結果、期待parameter集合に属する群のどれかが空になるか、比較対象が1つもない | error（`empty_comparison`／`empty_group`） |
| 6 | 対象の全parameterで値が完全一致する | pass |
| 7 | 一致しない場合：参照側のnorm（float64）で、各parameterを分類する。**極小parameter**：参照側のnorm < 1e-12（現行の`NEAR_ZERO_REF`を継承）。**通常parameter**：それ以外 | — |
| 8 | 極小parameter：差のnorm‖a − b‖₂ < 1e-10（現行の`NEAR_ZERO_OTHER`の値を継承）なら丸めの水準、それ以上ならfail（`near_zero_mismatch`）。相対差は計算しない。**現行の規則からの変更**：現行は相手側のnorm‖b‖₂を判定に使うが、版9案は差のnormを使う（参照が極小のとき両者はほぼ同じ値になるが、規則としては変更として扱う） | — |
| 9 | 通常parameter・各群・全体：相対L2差（float64、分母は参照側のnorm）を計算する。群・全体の分母と差には、極小parameterも含める。群・全体の分母が0：差も0なら0、差が0でなければfail（`zero_reference_mismatch`、比は`null`） | — |
| 10 | 次がすべて成り立てばneeds_review：構造の理由がない、極小parameterはすべて丸めの水準、通常parameter・全群・全体の相対差がすべてR_REVIEW（候補1e-6）以下 | needs_review |
| 11 | それ以外 | fail（`exact_rule`）。超えた単位を記録する |

構造の理由（`grad_keys`・`none_vs_tensor`・`grad_dtype`・`grad_shape`・`zero_reference_mismatch`）と数値の理由（`near_zero_mismatch`・`exact_rule`）は別の欄に記録する。

**枝の和（V-GRAD-3）**：SA3特徴勾配（1つのtensor）に、手順2〜4と同じ検査をする。全体の相対L2差（分母は全枝の勾配のnorm）と、各channelの相対L2差（**分母はそのchannelの全枝勾配のnorm**。既存のS7のchannel比較`channel_distances`を継承）を計算する。全体と全channelがB_TOL以下ならpass、超えればfail（`branch_sum`）。channelの分母が0の場合は、差も0なら0、そうでなければfail。B_TOLは120.8のとおり事前に固定する。

### 120.3 負例の結果の記録と集約（§118.2・§118.7・§118.8の補足）（G9-R2）

負例ごとに、次の2つを別の欄に記録する。

| 欄 | 値 |
| --- | --- |
| 負例内部の結果（`negative_outcome`） | `numeric_fail`（規則がfailを返し、対象の単位にfailの理由がある）、`expected_checkpoint_error`（V-ADP-3だけ。下記の条件をすべて満たす）、`logits_detected`（V-ADP-3のG-Pだけ。logitsの差 > 1e-5）、`needs_review`、`pass`、`error` |
| 検出試験の結果（`detection_test`） | `detected`・`missed`・`not_evaluated`（前提・正常対照・実効量が成立しない、実変化が0）・`error`（無関係な例外・非有限値等） |

- `numeric_fail`・`expected_checkpoint_error`・`logits_detected`は`detected`とする。`needs_review`・`pass`は`missed`とする。
- **V-ADP-3の期待例外**：次をすべて満たす`CheckpointError`だけを`expected_checkpoint_error`とする（現行のV-ADP-3と同じ帰属の条件）。(a) 正常な対照が先に成立している（G-Rは厳密一致、G-Pは現行の検査）。(b) 負例fixture（リストを再利用・書換えする区間A）を注入した後である。(c) backwardの段階（checkpointの再計算中）で起きた。(d) 負例の呼出し記録で、区間Aの呼出し回数がwindow数を超えている（再計算への帰属）。それ以外の例外、forwardの段階の例外は`error`とする。G-R・G-Pの両方で、この検出種別を使う。
- **集約**：負例の内部の`fail`・期待例外は、caseの状態に集約しない。caseの状態は、正常対照の比較（G-R・G-Pの正常比較）と、検出試験の結果（`missed`・`not_evaluated`ならinconclusive、`error`ならerror）から決める（120.6の優先順位）。

### 120.4 G-Pの正常対照と揺らぎの測り方（§118.4の補足）（G9-R3）

- **対象集合と正規化**：差も揺らぎも、そのcaseの比較と同じ対象集合（全parameter、V-GRAD-2はcontext部分、V-GRAD-3はSA3特徴勾配）で、同じ正規化（相対L2、分母は比べる組の前側のnorm。現行の`compare_gradients`の全体の相対差と同じ）で測る。
- **揺らぎ**：各比較の両側の経路のそれぞれで、R 5回・Q 3回の記録のうち**最初の3回**を使い、3組（1-2・1-3・2-3）の相対差の最大を`noise_R`・`noise_Q`とする。D_P1の揺らぎには、`max(noise_R, noise_Q)`を使う（両側で揺らぎが異なる場合は大きい方）。
- **正常比較**：R 1回目とQ 1回目の相対差を、本番の正常比較の値とする。
- **D_P1**：負例を入れた比較（R 1回目と、負例を入れたQ 1回目）の相対差 ≥ max(1e-3, 10 × max(noise_R, noise_Q))（候補）。
- **D_P2（正常対照）**：本番の正常比較の値が、同じD_P1の条件を**満たさない**こと。満たした場合（負例なしで本番の比較が大きくずれている）は、負例の検出に数えないだけでなく、**caseを独立した理由（`production_normal_comparison_deviates`）でinconclusiveとし、G-Rがpassでもcaseを通さない**。
- **V-ADP-3**：(全体の相対差 ≥ max(1e-3, 10 × 揺らぎ)) または logitsの差 > 1e-5 または期待`CheckpointError`。どの条件でも、120.3の(a)正常対照の成立と(b)・(d)の注入の帰属を前提とし、省略しない。勾配の条件は、D_P2も前提とする。

### 120.5 V-SR-2の負例とG-P（§118.5の置換）（G9-R4）

比較の形は、R＝保存しなかったmodel（checkpointあり）5回、Q＝再開したmodel（checkpointあり）3回とする（G-R・G-Pとも同じ形）。状態E・forward Fは現行どおり。

| ID | 対象 | 負例 | 要求する結果 |
| --- | --- | --- | --- |
| n1（Eの負例） | 状態E | 再開した直後に、固定したparameter（`pointnext.head`の最終層のweight。名前を事前に固定し、記録する）を相対1e-3だけ変える | Eのmodel比較がfail |
| n2（Eの負例） | 状態E | 再開の前に、Python・NumPy・torch（CPU・CUDA）のRNGを固定回数進めて、**保存状態と異なる**状態にする（異なることをhashで確かめ、同じなら`not_evaluated`）。そのうえで、torch CPUのRNGの復元だけを省く | EのRNG比較（`rng_resumed_equals_live_torch_cpu`）がfail |
| n1g（Gの負例） | 次のbackward | n1と同じparameter変更をしたmodelで、Q 3回を測る | 実変化（正しい再開のQ 1回目との差）が0でないこと（0なら`not_evaluated`）。G-R：`numeric_fail`。G-P：D_P1〜D_P3 |
| n3（Gの負例） | 次のbackward | 勾配への系統的摂動（全体・局所・parameter、1e-3・1e-2。G-Pは全体1e-2だけ）を、正しい再開のQに後から加える | G-R：対象の単位で`numeric_fail`。G-P：D_P1〜D_P3 |

G-Pの正常対照は、R 1回目とQ 1回目の本番の相対差（120.4のD_P2）と、状態E・forward Fである。

### 120.6 前提・停止条件・状態の優先順位（§118.3・§118.6・§118.7の補足）（G9-R5）

**P3の丸め積の変種**：three_interpolateの捕捉した各呼出しと、U0の合成入力の各例で、丸め積の変種（`rounded_product=True`）の参照と、long doubleで丸め積を逐次加算した値との相対L2差が1e-6以下（参照検証の`U2_REL_CANDIDATE`を継承）であることを、**必須のgate**とする。相対差が未定義（分母0で差が0でない）なら不受理、非有限値はerrorとする。現行の参照検証の受入条件（`acceptance.U2_rounded_product`）と同じである。

**H1（参照と本番の大きな不整合）**：

| 項目 | 内容 |
| --- | --- |
| 定義 | 既存のW2と同じ距離（`dm.distance`：参照の1回目を基準とし、分母は参照側のnorm）で、参照の1回目と本番の各pass（R 5回・Q 3回のそれぞれの経路）の相対差の最大 |
| 対象 | R・Qの両方の経路、全体と各群（parameter単位には適用しない。parameter単位は揺らぎが大きく、根拠となる観測がないため） |
| 候補値と根拠 | 1e-3。既存の記録では、本番の群別の揺らぎの最大は約5.6e-4（設計用測定、調査報告書S75）、参照と本番の群別の差の最大は約3.8e-4（S3、調査報告書S102）だった。1e-3はこれらの約1.8〜2.6倍で、G-negの検出基準（全体≥1e-3）と同じ大きさである |
| 限界 | 小さい群では余裕が約1.8倍しかない。測っていないpreset・入力条件で揺らぎがこれを超える可能性がある。H1は「大きな不整合」の停止条件であり、代表性の確認ではない。旧W2の比（1.5×本番の最大）とは別の上限である |
| 境界 | 分母（参照側のnorm）が0で差が0でない場合は、H1の成立（大きな不整合）として扱う。非有限値はその前の段階でerrorとして止まる |
| 結果 | 成立した場合、そのcaseのG-Rはinconclusive（理由`reference_production_gross_mismatch`）とし、管理側へ戻す |

**前段のerrorの保存**：U0・P1〜P6・正常比較・負例の各段階で、例外・OOM・非有限値・決定的な実装のない演算の例外が出た場合は、**errorのまま記録する**。前提未成立（inconclusive）に丸めない。U0の不成立・W1の不成立のように、例外なしに条件が成り立たなかった場合だけをinconclusiveとする。

**caseの状態の優先順位**（§118.7を継承し、120.3・120.4を加える）：error ＞ fail ＞ inconclusive ＞ needs_review ＞ pass。

| 分類 | 状態 |
| --- | --- |
| 前段・正常比較・検出試験の異常終了 | error |
| G-Rの正常比較の構造・数値の不一致、G-Pの正常対照（forward F・現行の検査・V-SR-2の状態E）のfail | fail |
| 前提P1〜P6の不成立（H1を含む）、本番の正常比較のずれ（`production_normal_comparison_deviates`）、検出試験の`missed`・`not_evaluated`、その型の識別力未確認 | inconclusive |
| G-Rの正常比較が丸めの水準（120.2の手順10） | needs_review |

負例内部のfail・期待例外は、caseの状態の計算に入らない（120.3）。

### 120.7 反復・実行回数・設定の分離（§118.8・§118.9の補足）（G9-R6）

- **P5**：W1は、R 5回・Q 3回の**全pass**で、全parameterの値が完全一致することとする（§118の「R 3回以上」を置き換える）。
- **正常対照の再利用**：各経路の正常な試行（R 5回・Q 3回）は1回だけ行い、T3の摂動（保存した勾配への後からの加算）と、R側の基準には、これを使い回す。注入型の負例（T4・N1〜N3・n1g・V-ADP-3）は、正常なRを使い回し、負例を入れたQと、必要な場合は正しいcheckpoint実行1回を新たに測る。
- **設定の分離**：G-RとG-Pは**別のprocess**で行う（target＝条件×経路）。G-Rのprocessは開始時にD1を適用して読み戻し、G-Pのprocessは決定性を何も要求しない設定（`cudnn_deterministic=False`・`benchmark=False`・`deterministic_algorithms=False`・`CUBLAS_WORKSPACE_CONFIG`未設定）であることを読み戻しで確かめる。どちらも実行後に読み戻し、変わっていればその条件を止める。U0は、G-R用（D1）とG-P用（既定）のそれぞれで1回ずつ行う。

**case別の実行数（pass数、固定）**：

| 比較の型 | 条件数 | G-R（正常8＋負例） | G-P（正常8＋負例） | 1条件 | 小計 |
| --- | ---: | --- | --- | ---: | ---: |
| V-GRAD-4 | 9 | 8＋T4 3ε×4（誤りQ 3＋正しい実行1）＝20 | 8＋T4 1ε×4＝12 | 32 | 288 |
| V-GRAD-2（C1） | 4 | 8＋N1・N2 3大きさ×2×4＝32 | 8＋N1・N2 1大きさ×2×4＝16 | 48 | 192 |
| V-GRAD-2（C2） | 4 | 上記＋N3・N3c 2×4＝40 | 16 | 56 | 224 |
| V-GRAD-3 | 2 | 8（Qは3本の枝を1回と数える） | 8 | 16 | 32 |
| V-VID-1 | 9 | 8 | 8 | 16 | 144 |
| V-ADP-3 | 4 | 8＋負例1 | 8＋負例1 | 18 | 72 |
| V-SR-2 | 9 | 8＋n1g 3 | 8＋n1g 3 | 22 | 198 |
| 合計 | 41 | | | | **1,150** |

- 上の表以外に、各processで、U0（G-R用・G-P用の2回）、前段（setup、forwardの維持の確認3回のforward、捕捉1回のforward、捕捉した呼出しのU2・U3）を行う。V-SR-2は、条件ごとに保存・再開のfixture（学習CLIの1 epoch、現行のV-SR-2と同じ）を1回作る。
- **上限**：各processは、上の表の回数を超えて試行しない（scriptが回数を固定し、記録する）。§118.9の「700〜900 pass」は内訳を誤っていたので、1,150 passに改める。所要時間は、設計用測定（739処理）の実績からの推定で2〜3時間程度（未実測）。
- **途中停止時の集計**：条件・経路ごとに、完了した試行・負例と、止まった位置を記録する（参照検証・段階Aと同じ逐次保存）。止まった条件の負例は`not_evaluated`として集計し、その比較の型の識別力は「未確認」とする（型の規則は採用しない）。他の条件の測定は続ける。

### 120.8 候補値の扱い（§118.9の補足）（G9-R6）

R_REVIEW＝1e-6、B_TOL＝1e-6、D_P1の10倍・1e-3、H1の1e-3、N3の100倍は、**測定の前に固定する候補**である。識別力の検証の後に、それぞれの候補を採用するかどうかを判断する。B_TOLは、V-GRAD-3の正常対照（C1-4・C2-4の全体と各channelの相対差）がB_TOLの1/10を超えた場合は採用しない（候補を変えて測り直す場合は、別の計画・別のrunとする）。§118.3の「測ってから固定する」という記述は、この扱いに置き換える。

### 120.9 判断を求める事項

1. 120.2〜120.6の仕様の補足（期待parameter集合・一致の定義・極小parameter、負例の結果の分離とV-ADP-3の期待例外、G-Pの揺らぎと正常比較のずれの扱い、V-SR-2の負例、丸め積のgate・H1・errorの保存）。
2. 120.7の反復・実行回数（1,150 pass）・設定の分離、120.8の候補値の扱い。
3. 承認されれば、識別力の検証の記録用scriptを実装し、コード監査とGPU実行の承認を改めて受ける。

検証仕様の正本・既存の比較器・V2のコードの変更、追加のGPU実行、V2合格、4e-4移行、実artifact/private読取り、正式学習は、この判断の後の別の承認とする。初回V2の107 pass・15 inconclusive、S3の`W2_not_met`、D案全体の未成立を維持し、internal_testの封印を継続する。

## 121. 管理回答：版9案改訂の監査（2026-11-03 JST）

### 121.1 対象と結論

§120と継承元§118、§119の指摘、現行比較器、V-ADP-3・V-SR-2、参照検証の演算単体受入条件、D1の設定を静的に照合した。検証仕様正本・コードは未変更で、今回CPU/GPU検証は実行していない。

**主要修正は確認できた。ただし、別process化したG-R/G-Pを結ぶH1の判定手順等に実装上の解釈が分かれる残件がある。下記4点を文書で修正し、再監査する。記録用scriptの実装着手・GPU実行は保留する。** 原因解析の再開や候補値を探す追加測定は不要である。

### 121.2 確認できた対応

| §119の指摘 | 確認結果 |
| --- | --- |
| G9-R1 | 極小parameterは絶対差で判定してparameter相対判定から外し、全体・群には含める規則が明確になった。相手側normから差normへの変更も明記した。期待parameter集合と群の記録、dtype・shapeを含む値の一致の定義、channelごとの分母の明記を確認した。 |
| G9-R2 | 負例内部の結果と検出試験を分離し、V-ADP-3の期待例外について正常対照・注入・backward再計算・呼出し記録による帰属を要求した。現行V-ADP-3と整合する方向であり、負例のfailをcaseのfailへ混入させない扱いも適切。 |
| G9-R3 | 本番正常比較のずれを独立したinconclusiveとして止め、差とノイズの対象集合を揃え、両側の最初の3反復から最大ノイズを使う規則を確認した。未定義値の扱いは下記R3で補う。 |
| G9-R4 | V-SR-2にG-Pを追加し、Eの負例n1・n2とGの負例n1g・n3を分離した。n1gの実変化0は未評価、RNGは保存状態との差を確認してから復元省略する方針を確認した。n1gの成立はまだ未検証であり、Eでの検出だけをGの検出としない。 |
| G9-R5 | 丸め積変種のU2受入条件は現行`acceptance.U2_rounded_product`と整合する。H1の対象・候補値の根拠と限界、旧W2比との区別、前段errorの保存を確認した。H1のprocess間実装契約は下記R1で補う。 |
| G9-R6 | R5/Q3、正常対照の再利用、経路別process、候補値を測定前に固定し測定後に採否を判断する方針を確認した。表の小計288＋192＋224＋32＋144＋72＋198＝1,150は正しい。ただし前段処理等は別枠であり、総GPU処理数が1,150という意味ではない。 |

これらは修正内容の確認であり、候補閾値の性能実証や版9規則の正式採用ではない。自己検査・V1・回帰・V2全件を新runで再検証する方針は引き続き支持する。

### 121.3 実装前に固定する残件

| ID | 対象 | 修正依頼 |
| --- | --- | --- |
| G9b-R1 | §120.6・§120.7：別process間のH1判定と実行順 | H1は参照の1回目と本番各passの勾配の距離を要するが、別process間で何を保存し、どこで照合するかが未定義である。hashだけでは距離を再計算できない。対象tensor等の必要な保存物、条件・R/Q・parameter集合・初期state・fixture・source・設定の対応、欠損・不一致時の扱いを固定する。G-R/G-Pの正常測定→照合→H1判定→負例測定の順とするか、負例を先に記録して後から採否を判定するかを選ぶ。後者なら「P6不成立で後続を止める」という§118.9の記述を修正する。V-SR-2についても、両processが同じ保存fixture・比較開始stateを使う方法を固定し、独立に学習した2つのstateの差をH1へ混入させない。 |
| G9b-R2 | §120.7：W1の判定範囲 | 「R5回・Q3回の全passで全parameterが完全一致」は、RとQの間まで完全一致を要求するようにも読める。W1は参照経路でR内の5回、Q内の3回がそれぞれ再現することとし、R対Qの同値判定はG-Rへ分ける。本番G-PにはW1の厳密一致を要求しない。またV-GRAD-3はR＝全枝、Q＝枝の和のSA3特徴勾配であり、parameter勾配の全枝間一致を要求しない。各caseの反復対象を明記する。 |
| G9b-R3 | §120.3・§120.4：G-Pの未定義値と検出前提 | H1・G-Rにある分母0の扱いが、G-Pのnoise・正常差・負例差には明記されていない。両方0、参照0で相手が非0、片側None・集合不一致、非有限値の扱いを固定し、未定義の比を0やInfinityへ置き換えてD_P1を成立させない。負例内部が`numeric_fail`等でも、正常対照・実効量・注入帰属・実変化の前提成立時だけ`detected`とすることを§120.3の変換規則にも明記する。V-ADP-3のlogits／期待例外の枝でも、正常対照のD_P2不成立を独立inconclusiveとする規則は維持する。 |
| G9b-R4 | §120.7：前段処理・fixtureを含む実行量 | 「U0は経路ごとに1回、計2回」と「各processでU0を行う」が混在している。U0専用2 processの証跡を各targetへ渡すのか、各targetで再実行するのかを統一する。1,150を論理pass数と明記し、V-GRAD-3のQは3本の枝の計算を含むこと、U0/U2/U3・forward照合・捕捉・V-SR-2の合成fixture生成は別枠であることを表に分ける。fixtureを条件ごとに1回作って共有するのか経路別に作るのかをR1と合わせて固定する。各処理の回数上限と途中停止時の期待件数を定め、未実測の2〜3時間は見込みとして扱う。 |

### 121.4 次の提出・承認範囲

§120.9の仕様補足・反復計画の方向性を支持するが、G9b-R1〜R4の修正前に記録用scriptの実装は承認しない。次は4点に絞った文書修正を提出する。新たな原因調査や数値探索は求めない。修正後、記録用script実装の可否を判断し、コード監査・GPU実行は別途判断する。

検証仕様正本・既存比較器・V2コードの変更、追加GPU実行、V2合格、4e-4移行、実artifact/private読取り、正式学習は今回承認しない。初回V2の107 pass・15 inconclusive、S3の`W2_not_met`、D案全体未成立を維持し、internal_testの封印を継続する。

## 122. 版9案の残件（G9b-R1〜G9b-R4）への対応（2026-11-03 JST）

§121を確認し、4点を文書で修正した。§118・§120の該当箇所を本節で置き換える（両節の本文は提出時の記録として残す。本節に書かない部分は§120のとおり）。**本節も案であり、検証仕様の正本・既存の比較器・V2のコードは変更していない。** コードの変更・GPU実行もしていない。新しい原因調査・数値探索はしていない。

### 122.1 G9b-R1：process間のH1判定、実行順、V-SR-2のfixture

**process の構成と順序**（1つのrunの中で、この順に実行する）：

| 順 | process | 設定 | 内容 |
| --- | --- | --- | --- |
| 1 | `U0-R` | D1 | U0（G-R用） |
| 2 | `U0-P` | 決定性の要求なし | U0（G-P用） |
| 3 | 条件ごとに：`FIX:<条件>`（V-SR-2の9条件だけ） | 決定性の要求なし（現行のV-SR-2のfixtureと同じ） | 保存・再開のfixtureを1回作る（下記） |
| 4 | 条件ごとに：`R:<条件>` | D1 | G-Rの前段、正常な試行（R 5・Q 3）、参照の1回目の勾配の保存（下記）、G-Rの負例 |
| 5 | 条件ごとに：`P:<条件>` | 決定性の要求なし | G-Pの前段、正常な試行（R 5・Q 3）、参照の1回目の勾配との照合とH1の判定、G-Pの負例 |

**負例を先に記録し、採否を後から判定する**方式とする。G-Rの負例は`R:<条件>`の中でH1の判定より先に記録される。H1は`P:<条件>`で判定し、成立した場合（大きな不整合）は、その条件のcaseをinconclusive（`reference_production_gross_mismatch`）とする。その条件のG-Rの負例の記録は残すが、識別力の集計には使わない（その比較の型は「識別力未確認」として扱う）。§118.9の「前提（P1〜P6）が成立しない条件は、その条件の後続を止める」は、次のとおり置き換える。**P1〜P5が成立しない場合は、そのprocessの後続（負例）を止める。P6（H1）は`P:<条件>`の正常な試行の後に判定し、成立しない場合は、そのprocessのG-Pの負例を止め、`R:<条件>`で記録済みのG-Rの負例は集計から外す。**

**H1のための保存物**（`R:<条件>`が、正常な試行の直後に保存する）：

| 項目 | 内容 |
| --- | --- |
| 保存するtensor | 参照経路のR 1回目とQ 1回目の勾配（比較の対象集合の全parameter、V-GRAD-3はSA3特徴勾配）。CPU・元のdtype（float32）・元のshapeのまま、`S5_19_VERIFY_WORK`（runごとのwork領域）に、条件・経路ごとの1ファイルとして保存する |
| manifest（同じ場所に保存し、`R:<条件>`の記録行にも入れる） | 条件ID（caseとpreset）、R／Qの別、期待parameter集合の名前一覧とそのSHA-256、tensorごとのdtype・shape・SHA-256、ファイル全体のSHA-256、比較開始stateのSHA-256（snapshot）、fixtureの内容の記録（`content_record`のSHA-256）、初回V2との同一性の結果、source（`source_sha256`）、D1の設定の読み戻しの値、run ID |
| 照合（`P:<条件>`が、H1の判定の前に行う） | manifestとファイルのSHA-256、条件ID、期待parameter集合のSHA-256、比較開始stateのSHA-256、fixtureの内容の記録のSHA-256、sourceが、`P:<条件>`自身の値と一致すること。run IDが同じであること |
| 欠損・不一致 | ファイルやmanifestがない、またはどれかが一致しない場合は、H1を判定せず（`h1_reference_missing`・`h1_reference_mismatch`）、その条件のcaseをinconclusiveとする。H1を成立・不成立のどちらにも数えない |
| summaryでの照合 | `R:<条件>`の記録行のmanifestのSHA-256と、`P:<条件>`の記録行が照合に使ったSHA-256が一致することを確かめる。一致しなければ`problems`に記録する |
| 後片付け | 保存したtensorは、`P:<条件>`が照合とH1の計算を終えた後に削除し、削除したことを記録する。launcherは最後にwork領域を削除する（既存の処理） |

**V-SR-2のfixture**：`FIX:<条件>`が、現行のV-SR-2と同じ手順（学習CLIで1 epochを実行し、checkpointの作成時に保存しなかったmodelの状態・optimizer・RNG（保存値と保存直前の実状態）・sampler・counterを捕捉する）で、fixtureを**条件ごとに1回だけ**作る。checkpoint一式と捕捉した状態をwork領域に保存し、manifest（各ファイルのSHA-256、条件ID、source、設定の読み戻しの値）を記録する。`R:<条件>`と`P:<条件>`は、どちらもこの同じfixtureから再開し、manifestのSHA-256を照合してから使う。照合に失敗すれば、その経路のV-SR-2をinconclusive（`fixture_mismatch`）とする。G-RとG-Pが、それぞれ独立に学習したstateを使うことはない。H1は、同じfixtureの保存しなかったmodelの勾配（R）と再開したmodelの勾配（Q）の参照の1回目を、上と同じ方法で保存・照合して判定する。

### 122.2 G9b-R2：W1（反復の再現）の範囲

W1（前提P5）は、**参照経路（`R:<条件>`）だけ**で、**R内の5回がすべて同じ値**であり、**Q内の3回がすべて同じ値**であること（それぞれの内側の再現）とする。RとQの間の比較はW1に含めず、G-Rの比較（§120.2）で判定する。本番経路（`P:<条件>`）にはW1を要求しない（本番の反復の差は、揺らぎとして120.4で使う）。

| case | 反復の対象（R） | 反復の対象（Q） | 値の一致の単位 |
| --- | --- | --- | --- |
| V-GRAD-4 | checkpointなしの経路の勾配（期待parameter集合） | checkpointありの経路の勾配（同） | 全parameter |
| V-GRAD-2 | 同上（比較はcontext部分。W1は期待parameter集合の全体で確かめる） | 同上 | 全parameter |
| V-GRAD-3 | 全枝の経路でのSA3特徴勾配（1つのtensor） | 3本の単独枝の勾配を`(SA4 + skip) + token`の順に加えたSA3特徴勾配 | SA3特徴勾配のtensor（parameter勾配や、枝どうしの一致は求めない） |
| V-VID-1 | 先行動画B1の後の動画Aの勾配（checkpointあり） | 先行動画B2の後の動画Aの勾配（checkpointあり） | 全parameter |
| V-ADP-3 | checkpointなしの経路の勾配 | 正常な実装（毎回新しいリスト）でのcheckpointありの経路の勾配 | 全parameter |
| V-SR-2 | 保存しなかったmodelの次の1回のbackward（checkpointあり） | 再開したmodelの次の1回のbackward（checkpointあり） | 全parameter |

### 122.3 G9b-R3：G-Pの未定義値と、検出と数える前提

**G-Pの相対差の計算**（揺らぎ・正常比較・負例の比較のすべてに共通）：

| 順 | 内容 | 扱い |
| --- | --- | --- |
| 1 | 両側のparameter名の一覧が期待parameter集合と一致しない、片側だけ`None`、dtype・shapeの不一致 | 構造の不一致。正常比較なら、そのcaseをfail（G-Pの正常対照の不成立）。揺らぎの組・負例の比較ならerror（fixtureの誤り） |
| 2 | 非有限値 | error |
| 3 | 両側とも`None`のparameterは除外する。対象が空 | error（`empty_comparison`） |
| 4 | 分母（前側のnorm）と差がともに0 | 相対差0 |
| 5 | 分母が0で、差が0でない | **未定義**（`null`）。0やInfinityで置き換えない |
| 6 | それ以外 | 差のnorm／分母のnorm（float64） |

**未定義の扱い**：揺らぎの3組（`noise_R`・`noise_Q`）のどれかが未定義なら、揺らぎは未定義とし、その条件のG-Pをinconclusive（`noise_undefined`）とする（D_P1の閾値を決められないため）。正常比較の値が未定義なら、D_P2を判定できないので、caseをinconclusive（`normal_comparison_undefined`）とする。負例の比較の値が未定義なら、その負例は`not_evaluated`とする。いずれも、D_P1を成立させない。

**検出と数える前提**（§120.3の変換規則を、次のとおり補う）：負例内部の結果が`numeric_fail`・`expected_checkpoint_error`・`logits_detected`であっても、次の前提が**すべて**成立したときだけ`detected`とし、1つでも成立しなければ`not_evaluated`とする。

| 前提 | G-R | G-P |
| --- | --- | --- |
| 正常対照の成立 | その経路のG-Rの正常比較が`pass`（厳密一致。V-GRAD-3はB_TOL以下）。`needs_review`は成立としない | D_P2が成立（正常比較の値が定義済みで、D_P1を満たさない）。G-Pの正常対照の検査（forward F・現行の検査・V-SR-2の状態E）がpass |
| 実効量 | 摂動型：実dtypeで加えた後の実効量が0.9〜1.1倍 | 同左 |
| 注入の帰属 | 注入型（T4・N1〜N3・n1g・V-ADP-3）：注入の記録どおり（呼出し回数、初回の無変更、注入回数） | 同左 |
| 実変化 | 注入型：正しい実行との勾配の差が0でない（N3は§118.8.1のN3cとの比較） | 注入型：正しい実行との差が定義済みで0でない |

V-ADP-3のlogitsの枝・期待例外の枝でも、G-Pの正常対照のD_P2が成立しない場合は、`detected`にせず、caseを独立した理由（`production_normal_comparison_deviates`）でinconclusiveとする規則（§120.4）を維持する。

### 122.4 G9b-R4：U0の扱いと実行量

**U0**：U0は、`U0-R`（D1）と`U0-P`（決定性の要求なし）の**専用の2 process**で、それぞれ1回だけ行う。`R:<条件>`は`U0-R`の記録行を、`P:<条件>`は`U0-P`の記録行を、同じrunの`records.jsonl`から読み直してgateとする（既存の`u0_gate`と同じ照合。行のSHA-256を各行に残し、summaryで照合する）。各targetでU0を再実行することはしない。`FIX:<条件>`はU0のgateを使わない（fixtureの作成だけで、参照backwardを使わないため）。

**論理pass数**（§120.7の表を、次の定義のもとで維持する）：1論理passは、比較の経路での1回のforwardとbackward（勾配を得るまで）とする。V-GRAD-3のQの1論理passは、3本の単独枝のbackwardの計算を含む。V-VID-1の1論理passは、先行動画Bのforwardを含む。T4・N1〜N3・n1gの「正しい実行」は1論理passと数える。合計は**1,150論理pass**であり、総GPU処理数ではない。

**論理pass以外の処理**（別枠、回数は固定）：

| 処理 | 回数 |
| --- | --- |
| process数 | `U0-R`・`U0-P`の2、`FIX`の9、`R`・`P`の各41で、合計93 |
| U0（各U0 process） | gradcheck 9件（CPU）、手計算例6件、GPU単体検証 4演算class×2例（参照backward 2〜3回、本番backward 5回） |
| 前段（`R`・`P`の各process） | setup（model構築・同一性の確認）、forwardの維持の確認（勾配なしのforward 3回）、呼出しの捕捉（勾配なしのforward 1回）、捕捉した呼出しの単体検証（1条件あたりgrouping 4・three_interpolate 4の8呼出し、各呼出しで参照backward 2〜3回・本番backward 5回） |
| V-SR-2のfixture（`FIX`） | 学習CLIの1 epoch（現行のV-SR-2と同じ合成fixture）×9条件 |
| H1の保存と照合 | `R`で保存（1条件あたりR・Qの2ファイル）、`P`で照合・計算・削除 |

**回数の上限と途中停止時の期待件数**：

- 各processは、上の表と§120.7の表の回数を超えて試行しない。回数は、scriptの中で条件・経路ごとに固定し、記録する。
- summaryは、期待する記録として、93行（process数）、各`R`・`P`の正常な試行（R 5・Q 3の8 pass）、§120.7の表の負例ごとの試行数と、比較の型ごとの負例の件数を持つ。記録が期待件数に満たないものは、欠落として数え、その負例は`not_evaluated`、その比較の型の識別力は「未確認」とする。
- 所要時間の2〜3時間は、設計用測定（739処理）の実績から推定した見込みであり、実測ではない。U0・前段・fixtureの時間を含めた実際の値は、実行時の記録で確認する。

### 122.5 判断を求める事項

1. 122.1：process構成と順序、負例を先に記録して採否を後から判定する方式、H1のための保存物・照合・欠損時の扱い、V-SR-2のfixtureの共有。
2. 122.2：W1の範囲と、caseごとの反復の対象。
3. 122.3：G-Pの未定義値の扱いと、検出と数える前提。
4. 122.4：U0の専用process、論理passの定義、別枠の処理、回数の上限と期待件数。
5. 承認されれば、識別力の検証の記録用scriptを実装し、コード監査とGPU実行の承認を改めて受ける。

検証仕様の正本・既存の比較器・V2のコードの変更、追加のGPU実行、V2合格、4e-4移行、実artifact/private読取り、正式学習は、この判断の後の別の承認とする。初回V2の107 pass・15 inconclusive、S3の`W2_not_met`、D案全体の未成立を維持し、internal_testの封印を継続する。

## 123. 管理回答：残件対応の監査と検出前提の修正依頼（2026-11-03 JST）

### 123.1 対象と結論

§122、継承元§118・§120、§121の4点、現行のV-ADP-3（`s5_19_v2_cases_model.py`）と参照検証のU0・記録方式を静的に確認した。報告書・管理書以外の変更はなく、CPU/GPU検証は実行していない。

**G9b-R1・R2・R4、およびR3の未定義値処理への対応は確認できた。残る必須修正は、V-ADP-3の検出種別と勾配実変化の前提の矛盾1点である。** この文書修正後に記録用script実装の可否を判断する。新しい原因解析・数値探索・追加GPU測定は求めない。

### 123.2 確認した対応

| 指摘 | 確認結果 |
| --- | --- |
| G9b-R1 | 正常試行後の参照R/Q勾配を保存し、条件・対象集合・state・fixture・source・runのmanifest照合後に本番processでH1を計算する方式が明記された。G-Rの負例を先に記録し、H1未充足なら採用集計から外す方式も明示された。V-SR-2は条件ごとに1回作る同一fixtureを共有し、独立学習stateの混入を避ける方針を確認した。 |
| G9b-R2 | W1を参照経路のR内5回・Q内3回の再現性に限定し、R対Qの比較を分離した。G-PにはW1を要求せず、V-GRAD-3の対象もSA3特徴勾配とした。 |
| G9b-R3（数値の境界） | 構造不一致・非有限・空比較・分母0を区別し、未定義のnoiseや正常比較をinconclusive、未定義の負例差を未評価とする扱いを確認した。Infinityや0への置換で検出を成立させない方針は適切。検出前提の一律適用だけは123.3の修正を要する。 |
| G9b-R4 | U0を専用2 processに限定し、各targetは同じrunの証跡を照合する構成を確認した。2＋9＋41＋41＝93 processは整合する。1,150は論理pass数であり、U0・捕捉・単体検証・fixture生成等が別枠であることも明確になった。2〜3時間は未実測の見込みとして扱う。 |

上記は設計の確認であり、manifest照合・状態集約・回数制限がコードで正しく働くことは実装後に監査する。候補閾値の正式採用やV2合格を意味しない。

### 123.3 必須修正：G9c-R1（V-ADP-3の検出種別ごとの前提）

§122.3は、注入型の全負例に「正しい実行との勾配の差が定義済みで0でない」ことを要求している。しかしV-ADP-3の期待`CheckpointError`はbackward再計算を停止させるため、正常終了した負例の勾配は得られない。この条件を一律に要求すると、§120.3で有効とした期待例外が必ず`not_evaluated`になる。同様に、G-Pのlogitsによる検出も独立のOR条件であり、勾配差の成立を追加必須条件にしてはいけない。

現行V-ADP-3も、期待例外を帰属確認して検出した場合は勾配差を計算せず、正常にbackwardが終わった場合に勾配差またはlogits差を評価している。次のように前提を検出種別ごとに分ける。

| 検出種別 | 必要な固有の証拠 | 勾配実変化の扱い |
| --- | --- | --- |
| 勾配による検出（`numeric_fail`） | G-Rの対象単位でのfail、またはG-PのD_P1〜D_P3等、当該負例に定めた条件 | 注入型では勾配実変化が定義済み・非0であることを要求する |
| V-ADP-3の`expected_checkpoint_error` | 正常対照成立後の負例注入、backward再計算中の`CheckpointError`、呼出し記録による帰属（§120.3の条件） | 不要。未取得を失敗・未評価とせず、当該検出種別では適用外として記録する |
| V-ADP-3のG-P `logits_detected` | 定義済み・有限なlogits差が1e-5を超え、注入の帰属が確認できること | 不要。logitsの実変化を証拠とする。無関係な例外・非有限値をこの枝で救済しない |

共通の正常対照・G-PのD_P2・注入帰属は省略しない。実効量の条件は摂動型に適用し、期待例外だけを理由に無関係な異常を検出扱いにしない。`error`を前提不足の`not_evaluated`へ丸めない既存方針も維持する。

### 123.4 実装時の確認事項と次の範囲

以下は追加の調査議題ではなく、採用した設計を実装する際の確認事項とする。

- H1未判定・manifest欠損／不一致・本番process未完了の場合も、先に保存したG-Rの負例を有効な識別力の根拠として採用しない。summaryの来歴照合の問題があるrunを有効完了としない。
- H1未充足のinconclusiveは既存のerror・正常比較failを上書きしない。状態の優先順位と全理由の保存を維持する。
- G-Pのmanifest照合ではG-RのD1値をG-P自身の設定値と同一扱いにせず、各経路の期待設定として検証する。source・state・fixture等の共通項目と経路別設定を区別する。
- 途中停止の欠測を埋めて再実行したように扱わず、期待93 processと各targetの試行・負例の完了状態を分けて記録する。

§122.5の1・2・4の設計方針と、3の未定義値処理は受け入れる。3の検出前提はG9c-R1の修正を依頼し、5の記録用script実装はその修正確認まで保留する。修正範囲をこの1点に絞り、次は実装へ移れる仕様に整える。

今回、検証仕様正本・既存比較器・V2コードの変更、追加GPU実行、V2合格、4e-4移行、実artifact/private読取り、正式学習は承認しない。初回V2の107 pass・15 inconclusive、S3の`W2_not_met`、D案全体未成立、internal_testの封印を維持する。

## 124. 検出種別ごとの前提（G9c-R1）への対応（2026-11-03 JST）

§123を確認し、1点（G9c-R1）を文書で修正した。§122.3の「検出と数える前提」の表を、本節の表で置き換える（§122の本文は提出時の記録として残す）。§122.3のG-Pの相対差の計算と未定義値の扱いは、変えない。**本節も案であり、検証仕様の正本・既存の比較器・V2のコードは変更していない。** コードの変更・GPU実行もしていない。

### 124.1 検出と数える前提（§122.3の表の置換）

負例内部の結果（§120.3の`negative_outcome`）を、次の表の**共通の前提**と、**その検出種別に固有の証拠**が**すべて**成立したときだけ`detected`とする。1つでも成立しなければ`not_evaluated`とする。例外・非有限値・無関係な異常は`error`のまま記録し、`not_evaluated`に丸めない（§120.6を維持）。

**共通の前提**（すべての検出種別に適用し、省略しない）：

| 前提 | G-R | G-P |
| --- | --- | --- |
| 正常対照の成立 | その経路のG-Rの正常比較が`pass`（厳密一致。V-GRAD-3はB_TOL以下）。`needs_review`は成立としない | D_P2が成立（正常比較の値が定義済みで、D_P1を満たさない）。G-Pの正常対照の検査（forward F・現行の検査・V-SR-2の状態E）がpass |
| 注入の帰属（注入型の負例：T4・N1〜N3・n1g・V-ADP-3） | 注入の記録どおり（呼出し回数、初回の無変更、注入回数、V-ADP-3は負例fixtureの注入後の呼出し記録） | 同左 |
| 実効量（摂動型の負例：T3・n3、G-Pの系統的摂動） | 実dtypeで加えた後の実効量が0.9〜1.1倍 | 同左 |

摂動型の負例には注入の帰属を、注入型の負例には実効量を適用しない（それぞれ該当しないため）。

**検出種別ごとの固有の証拠**：

| 検出種別 | 使う経路・負例 | 固有の証拠 | 勾配の実変化 |
| --- | --- | --- | --- |
| 勾配による検出（`numeric_fail`） | G-R・G-Pのすべての負例（V-ADP-3で、backwardが正常に終わった場合を含む） | G-R：負例の対象の単位で規則がfail（V-GRAD-3は`branch_sum`）。G-P：D_P1〜D_P3（V-ADP-3は全体の相対差 ≥ max(1e-3, 10 × 揺らぎ)） | 注入型では、正しい実行との勾配の差が定義済みで0でないことを要求する（N3は§118.8.1のN3cとの比較）。摂動型では、実効量の検査がこれに当たる |
| 期待`CheckpointError`（`expected_checkpoint_error`） | V-ADP-3だけ（G-R・G-P） | §120.3の条件：正常な対照が先に成立した後に負例fixtureを注入し、backwardの段階（checkpointの再計算中）で`CheckpointError`が起き、負例の呼出し記録で区間Aの呼出し回数がwindow数を超えている（再計算への帰属） | **適用外**。backwardが止まるので勾配は得られない。未取得を失敗・`not_evaluated`とせず、記録には`gradient_change: not_applicable_for_expected_checkpoint_error`と書く |
| logitsによる検出（`logits_detected`） | V-ADP-3のG-Pだけ | 負例のlogitsと正常なlogitsの差が、定義済み・有限で、1e-5を超える。注入の帰属が確認できる | **適用外**。logitsの実変化を証拠とする。記録には`gradient_change: not_applicable_for_logits_detection`と書く |

- V-ADP-3では、現行のV-ADP-3と同じ順に判定する。backwardの段階で期待`CheckpointError`が起き、帰属が確認できれば`expected_checkpoint_error`とし、勾配の差は計算しない。backwardが正常に終われば、G-Rでは勾配による検出、G-Pでは勾配による検出またはlogitsによる検出（どちらか一方の成立で足りる。互いを追加の必須条件にしない）を評価する。
- forwardの段階の例外、帰属を確認できない`CheckpointError`、その他の例外は`error`とする（現行どおり）。非有限のlogits・勾配は`error`とし、logitsの枝・期待例外の枝で検出として救済しない。
- G-Pの正常対照のD_P2が成立しない場合は、どの検出種別でも`detected`にせず、caseを独立した理由（`production_normal_comparison_deviates`）でinconclusiveとする（§120.4を維持）。

### 124.2 §123.4の確認事項（実装時に守ること）

§123.4の4点は、記録用scriptの実装で次のとおり扱い、コード監査で確認を受ける。

| 確認事項 | 実装での扱い |
| --- | --- |
| H1未判定・manifestの欠損や不一致・`P:<条件>`が未完了の場合 | 先に記録した`R:<条件>`のG-Rの負例を、識別力の根拠として採用しない（その比較の型は「識別力未確認」）。summaryの来歴の照合に問題があるrunは、有効な完了としない |
| H1のinconclusiveと他の状態 | H1による`inconclusive`は、既存の`error`・正常比較の`fail`を上書きしない。優先順位（error ＞ fail ＞ inconclusive ＞ needs_review ＞ pass）で集約し、すべての理由を残す |
| manifestの照合と設定 | 共通の項目（source・比較開始state・fixture・期待parameter集合・run ID・条件ID）は一致を照合する。設定は、G-Rのmanifestに記録したD1の値を、G-RのD1の期待値と照合し、`P:<条件>`自身の設定は、G-Pの期待値（決定性の要求なし）と照合する。G-RのD1の値をG-Pの設定と同じものとして扱わない |
| 途中停止の欠測 | 欠測を埋めたり、再実行したように扱ったりしない。期待する93 processの収集状態と、各targetの試行・負例の完了状態を、別々に記録する |

### 124.3 判断を求める事項

124.1の検出種別ごとの前提の確認をお願いしたい。確認が得られれば、§118〜§124で固めた仕様に沿って、識別力の検証の記録用scriptを実装し、コード監査とGPU実行の承認を改めて受ける。

検証仕様の正本・既存の比較器・V2のコードの変更、追加のGPU実行、V2合格、4e-4移行、実artifact/private読取り、正式学習は、この判断の後の別の承認とする。初回V2の107 pass・15 inconclusive、S3の`W2_not_met`、D案全体の未成立を維持し、internal_testの封印を継続する。

## 125. 管理回答：検出前提の修正確認と記録用script実装着手承認（2026-11-03 JST）

### 125.1 監査対象と結論

依頼ではS122との記載だったが、最新の修正は§124（G9c-R1対応）として追記されているため、§122〜§124および継承仕様を対象とした。現行V-ADP-3の期待例外・logits検出と参照検証の検出／見逃し／未評価の分類に照らして静的に確認した。コード変更・CPU/GPU実行は行っていない。

**G9c-R1の解消を確認する。下記125.2の補足を仕様として反映する条件で、識別力検証の記録用scriptの実装着手を承認する。** 文書だけの再提出をもう一度先行する必要はなく、補足の反映と実装を同じ作業で行い、実装完了時にコード監査を受ける。

確認できた点：

- V-ADP-3の期待`CheckpointError`は正常対照・負例注入・backward再計算・呼出し記録で帰属を確認し、勾配の取得・実変化を適用外としている。
- G-Pのlogits検出は有限なlogits差を証拠とし、勾配差の成立を追加必須条件としていない。
- 勾配による検出では注入型の勾配実変化を確認し、正常対照・D_P2・注入帰属を省略しない。
- 無関係な例外・非有限値を検出として救済しない。§124.2でH1の採用条件、状態の優先順位、共通来歴と経路別設定、欠測の記録を維持している。

### 125.2 実装へ引き継ぐ補足2点（本節を優先）

**1. 注入型と数値摂動の属性を排他的にしない。**

§124.1の「注入型の負例には実効量を適用しない」は範囲が広すぎる。T4・N1・N2は入力に指定量の数値摂動を注入するため、従来の入力摂動量の0.9〜1.1倍の検査を維持する。n1／n1gも指定したparameter変更量の成立を確認する。注入の帰属と数値的実効量は、該当する負例では両方必要である。

T3・n3等は勾配に加えた実効量を確認する。N3のtoken取り違えやV-ADP-3のリスト所有の誤りには、数値摂動量の倍率を要求せず、各fixtureに定めた取り違え・書換え・呼出し等の証拠を使う。期待例外／logits検出への勾配取得要求は復活させない。

**2. 有効な負例の検出基準未達は`missed`とする。**

§124.1冒頭の「1つでも成立しなければnot_evaluated」は、検出基準そのものの未達まで未評価へまとめないよう限定する。§120.3の区別を維持し、次の順で分類する。

| 状況 | 検出試験の結果 |
| --- | --- |
| 無関係な例外・非有限値・検証異常 | error（前提不足へ丸めない） |
| 正常対照・注入帰属・実効量等の評価前提が不成立、必要な値が未定義、必要な実変化が0 | not_evaluated |
| 評価前提が成立し、当該種別の検出基準を満たす | detected |
| 評価前提が成立しているが、比較がpass／needs_review、D_P1未達などで検出基準を満たさない | missed |

V-ADP-3のG-Pは勾配／logitsの有効なOR条件を維持し、一方の基準未達だけで他方の成立を拒否しない。適用外の証拠を前提不足として扱わない。missedとnot_evaluatedはいずれも識別力成立には数えないが、理由を区別して保存する。

### 125.3 承認する作業と完了後の提出

承認するのは、§118・§120・§122・§124を本節の補足で上書きした候補仕様に基づく、**独立した識別力検証用の記録script・launcher・記録集約とその自己検査の実装**である。既存の比較器・V2の合否規則を変更せず、候補比較関数は記録用script側に置く。今回の2点は文書と実装へ反映し、対応箇所を報告する。

対象41条件、U0専用2・FIX9・R41・P41の計93 process、1,150論理passと別枠の前段処理、事前固定した候補値を維持する。変更が必要なら理由を示し、測定結果を見て閾値や対象を差し替えない。共通fixtureとmanifest照合、H1未確定時の集計除外、error保存、逐次記録、欠測・重複等の収集検査を実装する。

実装後は、変更ファイル、仕様との対応、自己検査の内容と実施結果／未実施範囲を提出してコード監査を受ける。GPU実行はコード監査後の別承認とする。今回の承認は規則候補の実装を具体化するためのもので、版9規則・候補閾値の正式採用ではない。

### 125.4 維持する承認境界

検証仕様正本・既存比較器・V2コードの合否規則変更、追加GPU実行、V2全体合格、4e-4移行、実artifact/private読取り、正式学習は今回承認しない。初回V2の107 pass・15 inconclusive、S3の`W2_not_met`、D案全体未成立、internal_testの封印を維持する。

## 126. 識別力の検証の記録用scriptの実装（2026-11-03 JST）

§125を確認し、§118・§120・§122・§124を§125.2の補足で上書きした候補仕様に沿って、識別力の検証の記録用script・launcher・集約・自己検査を実装した。**GPU実行はしていない（未承認）。** 既存の比較器（`s5_19_verify_common`）、V2のcaseと合否規則、検証仕様の正本、参照検証・段階A・段階B・S3調査のscript、本番コード、既存のrun記録は、いずれも変更していない（今回の変更は新規2ファイルと文書だけ）。候補の比較関数は、記録用scriptの中に置いた。

### 126.1 §125.2の補足の反映

| 補足 | 仕様（本節で§124.1を置き換える） | 実装 |
| --- | --- | --- |
| 1. 注入型と数値摂動の属性を排他にしない | 注入の帰属と数値の実効量は、該当する負例では両方を要求する。T4・N1・N2：注入の帰属（呼出し回数・初回の無変更・注入回数、またはwindowごとの呼出し回数）と、入力に加えた摂動量の0.9〜1.1倍の検査の両方。n1・n1g：指定したparameter変更量の成立（相対1e-3の0.9〜1.1倍）。T3・n3（G-Pの系統的摂動を含む）：勾配に加えた実効量。N3・V-ADP-3：数値の倍率は要求せず、fixtureの証拠（N3：`mix`の呼出し回数とtoken数3、V-ADP-3：負例の区間Aの呼出し回数＞window数） | `injected_negative()`は`injection_attributed`と`effective_size`の両方を前提に入れる。`perturb()`を使う摂動は`effective_size`だけ。`n3_negative()`・`adp3_negative()`は、呼出しの記録だけを帰属の証拠にする。期待例外・logitsの検出に勾配の取得は要求しない（§124.1を維持） |
| 2. 検出基準の未達は`missed` | 検出試験の結果は、次の順で決める。(1) 無関係な例外・非有限値・検証の異常は`error`（前提不足に丸めない）。(2) 評価の前提（正常対照・注入の帰属・実効量・必要な値の定義・必要な実変化が0でない）のどれかが成立しなければ`not_evaluated`。(3) 前提が成立し、その種別の検出基準を満たせば`detected`。(4) 前提が成立しているのに検出基準を満たさなければ（比較がpass・needs_review、D_P1の未達など）`missed`。V-ADP-3のG-Pでは、勾配とlogitsのどちらか一方の成立で足り、一方の未達で他方の成立を拒否しない | `classify_detection()`がこの順で分類する（自己検査で順序を確認）。`missed`と`not_evaluated`は理由を分けて保存し、どちらも識別力の成立には数えない |

### 126.2 ファイル

| ファイル | 内容 |
| --- | --- |
| `Stage5/checks/dummy/check_dummy_s5_19_v2_discrimination.py`（新規） | 記録用script（`targets`・`selftest`・`run --target`・`summarize`） |
| `Stage5/checks/dummy/check_dummy_s5_19_v2_discrimination.sh`（新規） | launcher。`CONFIRM_S5_19_V2_DISCRIMINATION=1`と`S5_19_V2_RUN_DIR`が必要。`CUBLAS_WORKSPACE_CONFIG`を外して起動する。最初に自己検査（CPU）を行い、失敗すればGPUのprocessを1つも起動せずに終了する。新しい`../.tmp/s5_19_verify/v2_discrimination/<UTC>/`に`selftest.json`・`records.jsonl`・`invocations.jsonl`・`summary.json`を書き、読取り専用にする |

### 126.3 仕様との対応

| 仕様 | 実装 |
| --- | --- |
| 候補値（§118.8・§120.8）：R_REVIEW 1e-6、B_TOL 1e-6、D_P1の10倍・1e-3、H1 1e-3、N3の100倍 | 定数として固定し、全行に`candidates`として記録する。summaryで、全行の値が同じであることを照合する。継承する値（極小の1e-12・1e-10、logitsの1e-5）も同じ欄に入れる |
| G-Rの比較手順（§120.2） | `compare_exact()`：期待parameter集合との一致（両側が同じkeyを欠く場合を含む）→ `None`とtensor → dtype・shape → 有限性 → 両側`None`の除外・空の比較・空の群 → 値の完全一致（`torch.equal`）→ 極小parameter（参照norm < 1e-12）は差のnorm < 1e-10で判定し、parameterの相対判定から外して、全体・群の集計には含める → 全体・群の分母0 → R_REVIEWでneeds_review／fail。構造の理由と数値の理由を別の欄に記録する。期待parameter集合は、modelの`named_parameters()`の一覧で、そのSHA-256を記録する |
| 枝の和（§120.2） | `compare_branch_sum()`：全体と各channel（分母はそのchannelの全枝勾配のnorm、既存の`channel_distances`と同じ）をB_TOLで判定する |
| G-Pの相対差と未定義（§122.3） | `rel_pair()`：構造・非有限・空を区別し、分母0で差が0でなければ`null`（0やInfinityにしない）。`noise_of()`：両側の最初の3回の3組の最大。未定義の揺らぎは`noise_undefined`、未定義の正常比較は`normal_comparison_undefined`でinconclusive。`dp_threshold()`＝max(1e-3, 10×揺らぎ) |
| 本番の正常比較のずれ（§120.4） | D_P2が成立しなければ、`production_normal_comparison_deviates`でG-Pをinconclusiveとし、負例を実行しない（`not_run`） |
| process構成と順序（§122.1・§122.4） | `U0-R`（D1）→`U0-P`（要求なし）→`FIX:V-SR-2:<preset>`×9→条件ごとに`R:<case>`→`P:<case>`。合計93 process。各processは自分の設定を適用・確認し、開始時と終了時に読み戻す |
| U0の専用process（§122.4） | `R`・`P`の各processは、同じrunの`records.jsonl`から`U0-R`・`U0-P`の行を読み直してgateにする（schema・run ID・状態・候補条件・4演算classの検証済み・設定）。行のSHA-256を各行に残し、summaryで照合する |
| 前段 | 参照検証の`setting_run(through="U2_U3", extra_stages=...)`を使い、setup（初回V2との同一性）・forwardの維持・呼出しの捕捉・演算単体の検証（丸め積の変種を含む必須gate）を同じ規則で行う。41条件は、このprocessの中だけで設計用測定の設定表に登録する（設計用測定のファイルは変えない） |
| 正常な試行とW1（§122.2） | 固定順`R,Q,R,Q,R,Q,R,R`。passごとの勾配hash（段階Aの`hashing_run_trial()`）から、参照経路のR内5回・Q内3回のそれぞれの再現を判定する。不成立なら`R`の負例を止める（W1の不成立） |
| H1（§120.6・§122.1） | `R`が正常な試行の直後に、参照のR 1回目・Q 1回目の勾配とmanifest（条件・run ID・期待parameter集合・比べる集合・比較開始state・fixtureの内容・source・D1の読み戻し値・V-SR-2のfixtureのmanifest・ファイルのSHA-256）を保存する。`P`は、manifestを自分の値と照合し（Rの設定はD1の期待値と、Pの設定は既定の期待値と、それぞれ別に照合する。§123.4）、全体と各群・R／Qで、既存の`dm.distance`による参照と本番の差の最大を1e-3と比べる。分母0で差が0でない場合は大きな不整合として扱う。照合後にファイルを削除し、その旨を記録する。欠損・不一致は`h1_reference_missing`・`h1_reference_mismatch`でinconclusive |
| 負例を先に記録し、採否を後から判定（§122.1・§123.4） | summaryで、条件ごとに`P`のH1が判定済み・成立・manifestのSHA-256が`R`の記録と一致、かつ`R`が完了している場合だけ、`R`の負例を識別力の集計に使う。それ以外は`not_evaluated`として集計する |
| 必須負例（§118.8・§120.5・§120.7） | G-R：T3（全体・局所・parameter、1e-3・1e-2。V-GRAD-3のparameter型は`not_applicable`として記録）、T4（V-GRAD-4、ε 1e-5・1e-4・1e-3）、N1・N2（V-GRAD-2、1e-5・1e-4・1e-3）、N3・N3c（V-GRAD-2のC2だけ。C1は`not_applicable`）、V-ADP-3の負例fixture、n1g（V-SR-2）。G-P：T4 1e-3、N1・N2 1e-3、全体の系統的摂動1e-2（V-GRAD-3・V-VID-1・V-SR-2）、V-ADP-3、n1g、状態Eの負例n1・n2（V-SR-2） |
| 負例の結果の記録（§120.3） | 負例ごとに`negative_outcome`（`numeric_fail`・`expected_checkpoint_error`・`logits_detected`・`needs_review`・`pass`・`fail_not_on_target`・`error`）と`detection_test`を別の欄に記録する。負例の内部のfail・期待例外はcaseの状態に入れない |
| caseの状態（§120.6） | `case_state()`：error ＞ fail ＞ inconclusive ＞ needs_review ＞ pass。G-Rの正常比較、G-Pの正常の検査、前提・停止、検出試験の`missed`・`not_evaluated`・`error`から決め、すべての理由を残す。summaryで、行に保存した状態と計算し直した状態を照合する |
| 回数の上限と欠測（§122.4） | 各processの論理pass数を固定し（合計1,150）、超えた時点で`budget_exceeded`として止める。各行に数えたpass数を記録し、summaryで上限との関係を照合する。欠けた行・未完了の負例は`not_evaluated`として集計し、埋めない |
| 比較の型ごとの識別力 | summaryの`types`に、型ごとの検出試験の件数を出す。採用された検出試験がすべて`detected`の型だけを`discrimination_confirmed`とする |
| 記録管理 | 1 targetを1 process、行の順序がtargetの順と一致、invocationとの行範囲・target・終了code、`valid`と`state`の整合、逐次保存（参照検証の段階処理）、読取り専用化 |

### 126.4 仕様から具体化・変更した点（理由付き）

| 点 | 内容と理由 |
| --- | --- |
| V-SR-2と初回V2との同一性 | V-SR-2の比較開始stateは、学習CLIで1 epoch学習した結果である。GPU上の学習は決定的でないので、新しく作るfixtureのstateは初回V2のstateと一致しない。そのため、V-SR-2の同一性の照合は、入力（gpu_video）・model-after-artifact・共有コードに限り、比較開始stateは今回のFIXのmanifest（SHA-256）で照合する。既存の照合の結果も`valid_v2_rule`として残す |
| V-SR-2のforward F | 現行のV-SR-2は、勾配なしのforward（checkpointなし）で比べている。本scriptでは、正常な試行のR 1回目（保存しなかったmodel）とQ 1回目（再開したmodel）のlogits・lossを比べる（どちらもcheckpointあり）。同じ状態のforwardの比較であり、論理passを増やさないため |
| V-VID-1の感度の検査 | 現行は動画Aを変えたpassを勾配まで計算するが、本scriptでは勾配なしのforward（checkpointなし）で、変えたAのlogitsが正常なAのlogitsと異なることを確かめる。論理passを増やさないため |
| V-GRAD-3のG-Pの正常の検査 | 現行のcaseにforwardの検査がないので、枝の和の本番の相対差を記録だけする（§118.4のとおり） |
| N1・N2の誤差 | windowごとに、条件・大きさごとのseedにwindowの番号を足したseedでノイズを作り、同じwindowには毎回同じ誤差を加える |
| n1・n1gのparameter | `named_parameters()`の順で最後の`pointnext.head`のweightとし、名前を記録する |
| n2 | 再開の前に、Python・NumPy・torch（CPU・CUDA）のRNGを7回進め、torch CPUの状態が保存状態と異なることを確かめる（同じなら`not_evaluated`）。そのうえで、`resume_run`の間だけ`torch.set_rng_state`を何もしない関数に置き換え、torch CPUのRNGの復元だけを省く |
| `P`の前段 | `P`でも参照検証の`setting_run`の前段（演算単体の検証を含む）を行う（§122.4の前段の表のとおり。G-Pでは差し替えを使わないが、同じ規則で記録する） |

### 126.5 自己検査

`selftest`は、候補の比較関数と分類をCPUの小さなtensorで確かめる（30項目）。項目は次のとおり。

- **一致の判定**：完全一致→pass、`-0.0`と`+0.0`→pass、丸めの水準→needs_review、明確な差→fail（`exact_rule`と対象のparameter）。
- **構造の不一致**：期待keyとの不一致（両側が同じkeyを欠く場合を含む）、`None`とtensor、dtype、非有限→error、空の比較、空の群。
- **極小parameter**：絶対の条件の内側と外側。群の分母0。
- **枝の和**：一致、channel局所の差、丸めの水準。
- **G-Pの相対差**：両側0、分母0で差が0でない場合、構造。揺らぎの未定義。D_P1の閾値（下限と10倍）。
- **分類と優先順位**：error→not_evaluated→detected／missedの順、状態の優先順位、実効量の範囲。

**この環境にはtorchがないので、自己検査はまだ実行していない。** launcherは最初に自己検査を行い、失敗すればGPUのprocessを起動しない。単独で確かめる場合は、実機で次を実行する。

```bash
cd /mnt/data/3d_projects/models/Stage5
/home/kodaira/anaconda3/envs/dualtrack311/bin/python checks/dummy/check_dummy_s5_19_v2_discrimination.py selftest
```

### 126.6 確認範囲

- `python3 -m py_compile`（新規script、および読み込む参照検証・段階A・段階Bのscript）、`bash -n`（新規launcher）、`git diff --check`、末尾空白の検査は成功した。
- torchを使わない`targets`の表示で、93 targetが規定の順（`U0-R`・`U0-P`・FIX 9・各条件のR→P）に並ぶことを確かめた。module読込み時のassertで、41条件・93 target・論理pass合計1,150を確かめた。
- 自己検査、GPU実行、torchを使った動作の確認は行っていない。hookやpatch（T4の区間A・C0、N1・N2の`forward`、N3の`mix`、n2の`torch.set_rng_state`）が意図どおり働くか、各processの所要時間は、実行で初めて確認できる。

### 126.7 依頼

記録用scriptのコード監査と、実行（自己検査を含む、合成データのみ・記録のみ）の承認の判断をお願いしたい。126.4の具体化・変更点の確認もお願いしたい。版9規則・候補値の正式採用、V2への正式適用、既存V2・比較器の変更、V2全体合格、4e-4移行、実artifact/private読取り、正式学習は、この後の別の判断とする。初回V2の107 pass・15 inconclusive、S3の`W2_not_met`、D案全体の未成立を維持し、internal_testの封印を継続する。

## 127. 管理回答：識別力検証scriptのコード監査と修正依頼（2026-11-03 JST）

### 127.1 対象・確認範囲・結論

§126と、新規の`Stage5/checks/dummy/check_dummy_s5_19_v2_discrimination.py`・同名`.sh`を、§118〜§125の候補仕様および既存の比較器・参照検証・V2 caseと照合した。

ユーザー提示の実機出力により、`selftest`の**30項目すべてが成功（count=30、passed=true）**したことを確認した。これは§126.5・§126.6の提出時点の未実施状態に対する後続の実行結果である。管理側は自己検査を再実行しておらず、`python3 -m py_compile`、`bash -n`、`git diff --check`の成功を確認した。GPU実行は行っていない。

**GPU実行承認は保留する。** 自己検査は比較関数・分類の確認には有効だが、下記の集約・来歴・期待例外の分岐までは確認できていない。実装を修正し、対応する自己検査を追加した後に再監査する。

### 127.2 修正依頼

| ID | 重要度 | 対象 | 指摘・必要な修正 |
| --- | --- | --- | --- |
| DISC-R1 | 高 | `mode_summarize()`：必須負例と試行数 | 実際に存在する負例だけを集計し、pass数も上限超過しか確認していない。必須負例が欠落していても、残ったものがすべて検出済みなら`discrimination_confirmed=true`となり得る。条件・経路別の期待負例IDと試行数を固定し、欠損・重複・未知ID、正常完了時の回数不足を照合する。途中停止は停止位置と未実施分を記録し、欠けた負例を採用済み集合から消さない。収集完了と識別力成立を分ける。 |
| DISC-R2 | 高 | `mode_summarize()`：`R_negatives_adopted` | H1成立とR完了だけでR負例の採用を決めており、§124.2の「P未完了なら採用しない」が反映されていない。Pの有効完了と来歴検査の成立も採用条件に入れる。H1を判定した後でPが例外・設定変更・記録不整合等により未完了となった場合、先行Rの負例を識別力成立の根拠にしない。 |
| DISC-R3 | 高 | `adp3_negative()`：期待例外の枝 | 期待`CheckpointError`を捕捉すると、取得済みlogitsの有限性を確認せず`detected`へ進む。§124.1・§125の「非有限値を期待例外で救済しない」と整合しない。取得済みlogits・loss等の値を検査し、非有限値があればerrorを優先する。期待例外で取得できない勾配まで要求する変更は行わない。 |
| DISC-R4 | 中 | `p_h1_stage()`・summary：W2/H4の代表性記録 | H1の絶対上限判定はあるが、継承仕様のW2比、本番内の広がり、H4の「代表性の要確認」が保存されていない。参照tensor削除前にR/Q・群別のW2を計算し、across・within・基準・比・標本数・未定義理由を記録してsummaryへ反映する。H1の停止条件と、判定を止めないW2/H4の記録を区別し、旧W2不成立を上書きしない。 |
| DISC-R5 | 中 | `mode_summarize()`：sourceとFIX来歴 | 各行にsourceを保存しているが、summaryで全行のソース整合を照合していない。FIX記録のmanifestと、R/Pが利用したfixtureのmanifestの対応も集約確認が必要。同一runのソース、FIX証跡、利用側の対応を照合し、欠損・不一致があれば有効完了としない。R/P間の相互一致だけでなく生成元の証跡へ結び付ける。 |

### 127.3 §126.4の具体化・変更点

V-SR-2の学習済みstateを初回V2のstateと完全一致させず、今回1回だけ作る共通FIXのstateでR/Pを照合する方針は妥当である。入力・初期model・共有コードについての初回V2との照合は維持し、今回のstateの来歴はDISC-R5で補強する。

V-SR-2のforwardを正常試行のlogits・lossで比較すること、V-VID-1の動画A変更への感度を勾配なしのforwardで確認することは、必要な検査内容と同一stateを維持する範囲で支持する。これは複数更新後の学習軌道の一致を新たに保証するものではない。他の具体化も、今回の静的確認だけでhook・patchの実動作まで検証済みとは扱わず、修正後のコード監査と承認後の合成GPU記録で確認する。

### 127.4 必要な自己検査と次の範囲

比較関数の30項目に加えて、少なくとも以下の集約・分岐の検査を追加する。可能なものは小さな合成記録・mockで行い、GPU測定の先行を必要としない。

- 必須負例を1件削除・重複・未知IDへ変更した記録、正常完了なのに試行数が不足した記録を、識別力成立にしない。
- H1成立後にPが途中停止した記録では、R負例を採用しない。
- 非有限logitsと期待`CheckpointError`が併存する場合はerror。正常な期待例外は勾配未取得でも有効な検出とする。
- W2の通常値・withinが0・未定義・H4超過を保存し、H1の状態と混同しない。
- source不一致、FIX manifestとR/P利用記録の不一致・欠損を有効完了としない。

実装チャットはDISC-R1〜R5の対応箇所と検査結果を報告する。GPU実行は修正後の再監査まで保留する。版9規則・候補値の正式採用、既存比較器・V2合否規則の変更、V2全体合格、4e-4移行、実artifact/private読取り、正式学習は承認しない。初回V2の107 pass・15 inconclusive、S3の`W2_not_met`、D案全体未成立、internal_testの封印を維持する。

## 128. 識別力の検証scriptの修正（DISC-R1〜DISC-R5）（2026-11-03 JST）

§127を確認し、§125の承認範囲で`check_dummy_s5_19_v2_discrimination.py`を修正した。launcher、既存の比較器・V2のcase・参照検証・段階A・段階B・S3調査のscript、本番コード、既存のrun記録は変更していない。**GPU実行はしていない（未承認）。** 候補値・対象の41条件・93 process・1,150論理passは変えていない。ユーザーが実機で実行した自己検査30項目の成功（§127.1）は、修正前のコードに対する結果である。修正後の自己検査は、まだ実行していない（この環境にtorchがないため）。

### 128.1 修正事項への対応

| ID | 対応（関数） |
| --- | --- |
| DISC-R1 | **必須負例のIDと試行数を固定した。** `expected_negatives(target)`が、R・Pのprocessごとに記録すべき負例のIDを返す（IDは`negative_id()`で、負例の名前と大きさから決める。例：`T3:global_systematic:0.001`、`T4:1e-05`、`N1:0.001`、`N3`、`V-ADP-3:stale_list`、`GP:global_systematic:0.01`、`n1g:0.001`、`n1`、`n2`）。V-GRAD-3のparameter型とC1のN3は「適用外でしか記録してはならない」IDとして扱う。各負例の記録は、実行の前にIDを付けて登録する（`record_negative()`）。summary（`evaluate_records()`）は、行ごとにIDの重複・未知のID・（正常に完了したprocessでの）欠落・適用外の規則違反を問題として記録する。完了したprocessの論理pass数が固定値に満たない場合も問題とする（`passes_short`）。集計は、記録された行ではなく**期待するIDの一覧**に対して行い、欠けた負例・重複した負例は`not_evaluated`として数える（集合から消さない）。途中で止まったprocessの停止位置は、既存の`progress_at_stop`と段階の状態に残る。`all_targets_collected`（収集と記録の整合）と、型ごとの`discrimination_confirmed`は、別の欄で示す |
| DISC-R2 | **Rの負例の採用条件を広げた。** 条件ごとに、次をすべて満たす場合だけ、Rの負例を識別力の集計に使う（`R_negatives_adopted`）。(1) Rが有効に完了（`valid`かつ`completed`）。(2) Pも有効に完了。(3) PのH1が判定済み・成立で、使ったmanifestのSHA-256がRの記録と一致。(4) V-SR-2では、FIXの行が完了。(5) R・P・FIXのどの行にも、記録上の問題（来歴・設定・source・ゲート・状態の不整合など）がない。設定の不変は、完了した行で`config.unchanged`が真であることを照合する。H1の判定後にPが例外・設定の変更・記録の不整合で完了しなかった場合は、Rの負例を採用しない。Pの負例も、Pが有効に完了し（V-SR-2はFIXも有効）、行に問題がない場合だけ使う |
| DISC-R3 | **期待例外の枝でも非有限値を救済しない。** V-ADP-3の負例で、backwardの前に、取得したlogitsとlossがすべて有限かを記録する（`forward_finite`）。判定の前半を`adp3_early_result()`に切り出し、無関係な例外→`error`、forwardが非有限→`error`（期待`CheckpointError`と併存しても`error`）、そのうえで期待例外は勾配の取得なしで有効な検出、の順にした。勾配の枝（G-R）でも、forwardが非有限ならここで`error`になる |
| DISC-R4 | **W2・H4の代表性を記録した。** `P`のH1の段階で、参照のファイルを削除する前に、R・Q、全体・各群ごとに、継承したW2（参照検証の`w2_unit`：acrossは参照の1回目と本番の各pass、withinは本番どうしの全組、基準はwithinの最大×1.5、withinが0なら厳密一致）を計算する。across・within・基準・状態に加えて、比（withinが0なら`null`）・本番の標本数・未定義の理由を記録し、基準を超えた群を`h4_review`（代表性の要確認）とする。この記録はH1の停止条件とは別で、判定を止めない。旧W2（S3の`W2_not_met`）は上書きしない。summaryでは、条件ごとの`w2_h4_review_units`・`w2_undefined_units`と、型ごとの`representativeness_review_conditions`に出す |
| DISC-R5 | **sourceとFIXの来歴をsummaryで照合する。** 全行の`source_sha256`が同じであることを照合し、違う行があれば問題とする（`common_source_sha256`）。V-SR-2では、各FIX行が完了していて、manifestのSHA-256があり、manifestに記録したsourceが共通のsourceと一致することを照合する。R・Pの正常な試行の記録に、使ったfixtureのmanifestのSHA-256（`fixture_manifest_sha256`）を残し、FIX行のSHA-256と一致することを照合する。欠損・不一致があれば問題とし、有効な完了・負例の採用の根拠にしない |

### 128.2 自己検査の追加（§127.4）

自己検査は52項目になった（比較関数と分岐40、集約12）。

| 区分 | 追加した項目 |
| --- | --- |
| V-ADP-3（DISC-R3） | 期待例外とforwardの非有限の併存→`error`。正常な期待例外→勾配なしで`detected`（勾配の変化は適用外と記録）。無関係な例外→`error`。期待例外なし→勾配の枝へ進む。期待例外でも帰属が成立しない→`not_evaluated` |
| W2・H4（DISC-R4） | withinが0で参照も同じ→成立・比なし。withinが0で参照が違う→不成立・H4。通常の値→成立・比あり。基準超え→H4。参照のnormが0→未定義 |
| 集約（DISC-R1・R2・R5、`selftest_records()`） | 93 targetの一貫した合成runを作り（`_mock_run()`）、次を確かめる。基準のrun→収集が完了し全型の識別力が成立。必須負例の削除・重複・未知のID→収集不成立・型の不成立。完了したprocessの論理pass数の不足→収集不成立。H1の成立後にPが途中で止まった→Rの負例を採用しない・型の不成立。1行だけsourceが違う→収集不成立・採用しない。R・Pが使ったfixtureのmanifestの不一致、FIX行のmanifestの欠落→収集不成立・採用しない。適用外でしか記録してはならない負例が検出として記録された→収集不成立。負例の`missed`→収集は完了・型は不成立・caseはinconclusive。H4の記録→収集・型の成立は変わらず、代表性の要確認として表示 |

集約の検査は合成の記録だけを使い、GPU測定を必要としない。自己検査は、launcherが最初に実行する（失敗すればGPUのprocessを起動しない）。単独では、実機で次を実行する。

```bash
cd /mnt/data/3d_projects/models/Stage5
/home/kodaira/anaconda3/envs/dualtrack311/bin/python checks/dummy/check_dummy_s5_19_v2_discrimination.py selftest
```

### 128.3 確認範囲

- `python3 -m py_compile`（記録用script）、`bash -n`（launcher）、`git diff --check`、末尾空白の検査は成功した。
- 修正後の自己検査（52項目）、GPU実行、torchを使った動作の確認は行っていない。§127.3のとおり、hook・patchの実際の動作は、承認後の合成GPU記録で確認する。

### 128.4 依頼

DISC-R1〜DISC-R5への対応の再監査と、修正後の自己検査の結果を踏まえたGPU実行（合成データのみ、記録のみ）の承認の判断をお願いしたい。版9規則・候補値の正式採用、既存比較器・V2合否規則の変更、V2全体合格、4e-4移行、実artifact/private読取り、正式学習は、この後の別の判断とする。初回V2の107 pass・15 inconclusive、S3の`W2_not_met`、D案全体の未成立を維持し、internal_testの封印を継続する。

## 129. 管理回答：DISC-R1〜R5の再監査と記録用GPU実行承認（2026-11-03 JST）

### 129.1 対象・確認範囲・結論

§128と`check_dummy_s5_19_v2_discrimination.py`の修正箇所、launcher、§127の修正依頼および継承仕様を静的に照合した。新規scriptはGit上では未追跡のため、HEADとの差分だけでなく現行ファイルの対象関数を読んで確認した。既存比較器・V2 case・本番コードに変更はない。

ユーザー提示の実機出力で、修正後の自己検査**52項目すべて成功（count=52、passed=true）**を確認した。§128の「修正後自己検査未実施」は提出時点の記録であり、この実行結果で更新される。管理側では自己検査・GPU実行を再実行していない。Python構文検査、launcherの`bash -n`、`git diff --check`は成功した。

**DISC-R1〜R5の修正を受け入れ、今回の固定範囲の合成データ・記録用GPU実行を承認する。** 今回の静的監査で、当該修正について実行を妨げる残件は確認されなかった。hook・patch・GPU上の反復一致・識別力が実動作で成立したという判断ではなく、それらを確認する測定の開始承認である。

### 129.2 修正の確認結果

| ID | 確認結果 |
| --- | --- |
| DISC-R1 | `expected_negatives()`による条件・経路別IDを基準に集約し、欠落・重複・未知ID・適用外違反を検査する。完了processの論理pass数は固定値と一致を要求し、不足を問題として記録する。欠落した負例は期待集合から消さず未評価として扱う。対応する合成記録の自己検査成功を確認した。 |
| DISC-R2 | `R_negatives_adopted`にR/P両方の有効完了、H1とmanifest一致、FIXの完了、対象行の問題なしを要求する。H1成立後にPが途中停止したケースでRを採用せず型の識別力も不成立とする自己検査を確認した。 |
| DISC-R3 | backward前にlogits・lossの有限性を取得し、`adp3_early_result()`で異常・非有限値を期待例外より優先する。期待例外＋非有限forwardはerror、正常な期待例外は勾配なしで検出となる分岐の自己検査を確認した。 |
| DISC-R4 | 参照ファイル削除前にR/Q・全体・群別の継承W2を計算する。within・acrossの最大、基準、比、標本数、未定義理由、H4の要確認を保存し、H1とは分ける。withinゼロ・未定義・H4超過の自己検査を確認した。旧S3のW2不成立記録は変更しない。 |
| DISC-R5 | 全行のsource整合を集約で照合し、FIXのmanifestとR/P正常試行が利用したfixture manifestを結び付ける。不一致・欠損を有効完了・負例採用の根拠にしない。source不一致・FIX不一致・manifest欠損の自己検査を確認した。 |

付随変更として、比較・分類の単体検査に加え、集約を`evaluate_records()`として分離し合成記録で検査する構成を確認した。候補値、41条件、93 process、1,150論理passを変更していない。W2/H4は記録のみであり、その超過だけを理由に測定を不合格へ変更しない一方、H1等の停止条件は維持する。

### 129.3 承認する実行範囲

現行の専用launcher `checks/dummy/check_dummy_s5_19_v2_discrimination.sh`による、**1つの新runへの記録用実行**を承認する。

- U0-R／U0-Pの2 process、V-SR-2の合成FIX 9 process、41条件のR/P各process、計93 process。1,150論理passと、仕様に記載したU0・演算単体検証・forward確認・fixture生成等の別枠処理を含む。
- V-SR-2の学習CLI使用は合成fixture作成のための1 epoch×9条件に限定する。実データによる正式学習の承認ではない。
- launcher冒頭の自己検査を維持し、失敗時はGPU測定へ進めない。既存runを上書きせず、候補値・対象・試行上限を固定する。
- 条件単位の停止・未評価は設計どおり記録する。結果を見て閾値を変更したり、通過するまで追加測定したりしない。全体の実行が完了したら、成功・未評価・失敗のいずれでも管理側へ戻す。

### 129.4 実行後の確認順序と提出物

まず`selftest.json`、`records.jsonl`、`invocations.jsonl`、`summary.json`とlauncherの終了コード・SHA-256を確認する。収集と来歴の確認を先に行い、`all_targets_collected=true`、欠落・重複・未知targetなし、`problems`なしを確認したうえで各条件・型の内容を読む。収集完了は全条件の成功を意味せず、途中停止が正しく記録されたrunでも収集自体は完了し得る。

逆に、収集・来歴の検査が不成立の場合は、型別欄に`discrimination_confirmed=true`があっても規則採用の根拠にしない。型別の欄は条件単位の集計であり、run全体の記録上の問題と独立に出力されるため、必ず両方を確認する。

その後、R/Pの完了・case状態・必須負例のdetected／missed／not_evaluated／error、W1、H1、W2/H4、V-SR-2の状態Eを確認する。V-GRAD-3については、B_TOL内でのpassだけでなく、候補採用条件として正常差がB_TOLの1/10を超えていないかも保存値から確認する（§120.8）。実際の論理pass数と停止位置、前段処理を含む所要時間も報告する。

今回の測定は候補規則の識別力を調べるものであり、V2本検証ではない。版9規則・候補閾値の正式採用、既存比較器・V2合否規則の変更、V2全体合格、4e-4移行、実artifact/private読取り、正式学習は引き続き別判断とする。初回V2の107 pass・15 inconclusive、S3の`W2_not_met`、D案全体未成立、internal_testの封印を維持する。

## 130. 識別力の検証の実行結果（2026-11-03 JST）

> **管理側確認・判定表現の訂正（2026-11-03 JST、次の依頼は§131）**
>
> 保存4ファイルのSHA-256とログの一致、記録されたsourceと現行コードの一致、93 processの完了・1,150論理pass・収集上の問題なしを確認した。今回の測定記録は確認できたが、版9規則全体の正式採用やV2合格を意味しない。
>
> **G-R正常比較は39条件が厳密一致、V-GRAD-3の2条件は許容差内の一致である。** 41条件すべてが厳密一致という表現を訂正する。W1（R内・Q内の反復再現）は全41条件で成立しており、R対Qの一致とは区別する。
>
> **未解決事項**：V-GRAD-2のC1-1・C2-1でG-PのN1がmissedであり、型全体の識別力は不成立。指定どおりの入力摂動1e-3による勾配変化は約4.49e-4・4.19e-4で、検出下限1e-3に届かなかった。入力摂動量と勾配変化量は同一ではない。検出下限・負例の大きさ・G-Pに要求する検出能力の関係を別計画で定義する。今回のmissedを遡って合格へ変更しない。
>
> H4の原因は未確定で、本番経路の代表性の限界として保持する。D1のアルゴリズム差という説明は仮説にとどめる。H1とB_TOL採用条件は今回満たしたが余裕が小さく、他条件への一般化はしない。現時点ではH4の原因追究を追加せず、規則の採否・V2再検証への移行は§131の仕様・計画確認後に判断する。


§129の承認で、ユーザーが識別力の検証を1回実行した（ログ`.tmp/log_261103_discrimination.log`、run `20261103T071400Z`）。本節は、§129.4の順序で記録を確認した結果である。値は合成入力・この実装と環境でのもので、一般化しない。本節の3つの扱い（130.5）は、ユーザーが採用した方針である。実装チャットは、この後コードの変更も追加の実行もしていない。

今回の測定は候補規則（版9案）の識別力を調べるもので、V2本検証ではない。候補値・対象・試行上限は変えていない。

### 130.1 収集と来歴

| 項目 | 内容 |
| --- | --- |
| run | `../.tmp/s5_19_verify/v2_discrimination/20261103T071400Z`（4ファイルとも読取り専用） |
| SHA-256 | selftest `0d410746…600d`、records `af5b5133…6068`、invocations `5e4240ee…a6d5`、summary `8a02bda6…c56d`（ログの値とファイルが一致） |
| 自己検査 | 52項目すべて成功（`passed=true`）。その後にGPUのprocessを開始した |
| 終了code | 93 processすべて0。launcherも0 |
| 収集 | `all_targets_collected=true`。受信93行、欠落・重複・未知のtargetなし、`problems`は空 |
| 来歴 | U0のgate（`U0-R`・`U0-P`）はどちらも成立し、各行が使ったU0の行のSHA-256と一致。sourceは全行で共通（`5533386c…`）。V-SR-2のFIX 9件は完了し、R・Pが使ったfixtureのmanifestと一致。各processの設定は、Rと`U0-R`がD1、Pと`U0-P`・FIXが決定性の要求なしで、実行後も不変 |
| 論理pass | 1,150／1,150（各processとも固定値どおり） |
| 所要時間 | ファイルの時刻から、自己検査の開始（07:14）からsummaryの作成（07:21）までの約7分（前段・fixtureの作成を含む）。見込み（数時間）より短かったので、負例が実際に動いた記録（T3の実効量、T4の実変化、N3とN3cの差、論理pass数）を確認した |

### 130.2 正常比較・前提

| 項目 | 結果 |
| --- | --- |
| W1（参照経路のR内5回・Q内3回の再現） | 41／41で成立 |
| G-Rの正常比較（R 1回目とQ 1回目） | 41／41でpass（39条件は厳密一致、V-GRAD-3の2条件は許容差内の一致。needs_reviewは0）。checkpointの有無・先行動画B1／B2・保存と再開・リストの所有の正常な実装のいずれも、D1と参照backwardのもとで厳密に一致した |
| V-GRAD-3（枝の和）の正常差 | C1-4：全体4.47e-8・channel最大6.94e-8。C2-4：全体4.47e-8・channel最大7.03e-8。B_TOL（1e-6）以内で、§120.8の採用条件（B_TOLの1/10＝1e-7以下）も満たす。ただし、channel最大は1e-7の約0.7倍で、余裕は約1.4倍である |
| G-Pの正常の検査 | 41／41でpass（forward F、V-VID-1の感度とgroup分母、V-SR-2の状態E 9／9）。D_P2（本番の正常比較のずれなし）も41／41で成立 |
| H1（参照と本番の大きな不整合） | 41／41で成立（manifestの照合も成立）。参照と本番の差の最大は6.17e-4（V-VID-1:C2-2、R経路の`context_tokenizer`）で、上限1e-3に対する余裕は約1.6倍である |

### 130.3 型ごとの識別力

| 型 | 条件数 | 検出試験の結果 | 識別力 |
| --- | ---: | --- | --- |
| V-GRAD-4 | 9 | detected 90 | 成立 |
| V-GRAD-2 | 8 | detected 114、missed 2 | **不成立** |
| V-GRAD-3 | 2 | detected 10（parameter型は適用外） | 成立 |
| V-VID-1 | 9 | detected 63 | 成立 |
| V-ADP-3 | 4 | detected 32（勾配による検出24、期待`CheckpointError`による検出8） | 成立 |
| V-SR-2 | 9 | detected 99 | 成立 |

- 検出された負例の例：V-GRAD-4のT4は、ε＝1e-5でも勾配の実変化が約3e-2あった。V-GRAD-2のN3（C2）は、実変化1.1e-2・2.3e-2に対して、対照N3cは3.0e-7・1.3e-8で、100倍の条件を満たした。
- 全41条件で、Rの負例は採用条件（R・Pの有効完了、H1、来歴）を満たした。

**V-GRAD-2の不成立の内訳**：position 1のC1-1・C2-1で、本番経路（G-P）のN1（tokenizerへの入力の1e-3のずれ）が`missed`だった。

| 条件 | 本番経路の揺らぎ | 検出の閾値 | N1による差 | N2による差 |
| --- | --- | --- | --- | --- |
| C1-1 | 0 | 1e-3（下限） | 4.49e-4（missed） | 3.14e-3（detected） |
| C2-1 | 0 | 1e-3（下限） | 4.19e-4（missed） | 2.23e-3（detected） |
| 参考：C1-2 | 1.48e-4 | 1.48e-3 | 1.38e-2（detected） | 3.22e-2（detected） |

position 1では、context族がbackwardで最初のcustom opより前にあり、本番経路でもその勾配の揺らぎが0だった（調査報告書S62のD2と整合）。そのため、検出の閾値が候補値DP_FLOORの下限1e-3となり、N1の1e-3の入力摂動が勾配に与えた変化（約4e-4）がこれに届かなかった。同じ条件で、N2と、参照経路（G-R）でのN1（1e-5・1e-4・1e-3）は、すべて検出された。2つの条件のcaseは、規則どおりinconclusiveである。

### 130.4 W2・H4（代表性の記録、判定は止めない）

V-VID-1とV-SR-2の全条件で、W2の比が1.5を超える群（H4：代表性の要確認）があった。比は1.51〜2.49で、大半が`encoder_stage1`である（他に`decoder_FP2`・`decoder_FP3`、V-SR-2の一部で全体）。例：V-VID-1:C0のR経路の`encoder_stage1`は、参照と本番の差の最大5.14e-4に対して本番どうしの差の最大2.64e-4（比1.95、本番5回）。V-SR-2:C1-2のQ経路の`encoder_stage1`は比2.49（本番3回）。V-GRAD-4・V-GRAD-2・V-GRAD-3・V-ADP-3には、H4はなかった。W2が未定義の群はなかった。

### 130.5 採用した扱い（ユーザー採用）

1. **V-GRAD-2の識別力は不成立として記録する。** §129.3のとおり、結果を見て閾値を変えない。不成立は候補値DP_FLOOR（1e-3）の性質による。揺らぎのない経路では、N1の1e-3の入力摂動の効果がこの下限に届かない。下限の扱いを見直すかどうかは、別の計画として管理側の判断に委ねる。
2. **H4は記録として報告する。** `encoder_stage1`への集中は、以前の調査で参照経路の残差が出ていた層（S8・S9のencoder stage1のconv。調査報告書S88・S106）と同じ段である。D1（cuDNNの決定性）でアルゴリズムが変わることによる系統的な差の可能性があるが、確かめていない。
3. **H1とB_TOLは条件を満たしたが、余裕が小さいことを書き添える。** H1は約1.6倍、V-GRAD-3のB_TOLの採用条件（1/10）は約1.4倍である。

### 130.6 次の判断事項

1. 候補規則（版9案）の扱い：V-GRAD-4・V-GRAD-3・V-VID-1・V-ADP-3・V-SR-2では、識別力が成立した。V-GRAD-2は、position 1の本番経路の識別力が不成立である。正式採用、V-GRAD-2の扱い（DP_FLOORの見直しの要否を含む）、§118.10の再検証（自己検査・V1全件・V2全件の新run）へ進むかどうかの判断をお願いしたい。
2. H4（`encoder_stage1`への集中）と、H1・B_TOLの余裕の小ささを、規則の採否の判断の材料として扱うかどうか。

版9規則・候補値の正式採用、既存比較器・V2合否規則の変更、V2全体合格、4e-4移行、実artifact/private読取り、正式学習は、この判断の後の別の承認とする。初回V2の107 pass・15 inconclusive、S3の`W2_not_met`、D案全体の未成立を維持し、internal_testの封印を継続する。

## 131. 管理回答・依頼：V-GRAD-2の仕様整理と限定再検証計画の作成（2026-11-03 JST）

### 131.1 現状と次段階

§130の測定は正常に記録され、6型中5型では候補規則の識別力が成立した。残件はV-GRAD-2の本番経路で、position 1のN1入力摂動の勾配への影響が検出下限に達しなかったことである。負例の未実行・測定失敗ではなく、今回の候補規則による見逃しである。参照経路では当該誤りを検出している。

次は、原因の完全解明を目指す追加解析ではなく、**G-Pに要求する検出能力を固定する仕様書と限定再検証計画の作成**とする。今回のV-GRAD-2の不成立を保持し、測定済み結果に新基準を遡及適用しない。成立した5型の記録は維持するが、この時点で版9全体を正式採用したり、V2全件再実行へ進んだりはしない。

### 131.2 新規ファイルの作成依頼と管理方法

実装チャットは、次の新規ファイルを作成して提出する。

`docs/stage5/s5-19/stage5_s5_19_4e_3_grad2_limited_revalidation_plan.md`

このファイルに仕様案と限定再検証計画をまとめる。作成日・最終更新日（JST）・版・担当・状態（案／確認待ち／承認済み等）・対応する本体報告書の節を明記する。未承認の案と採用済みの規則、現行値と変更候補を区別し、関連索引・管理書に参照を追加する。検証仕様の現行正本を未承認案で上書きしない。

[旧GPU診断調査報告書](stage5_s5_19_4e_3_gpu_diagnostic_report.md)は根拠資料として参照するが、その末尾に今回の計画を継ぎ足さない。新しい計画書は現行仕様・手順・完了条件を読める形で管理し、判断依頼・回答・実行結果の要約は本体報告書へ記録する。

**今回はS5-19の既存実装チャットを継続し、新規チャットは開設しない。** 「仕様・計画を固定 → 管理承認 → 限定検証 → 採否判断」を一区切りとする。検証不成立後に複数案の探索・追加原因調査が必要となり長期化が見込まれる場合（例えば10節を超える見込み）は、開始前に調査用サブステップ・専用文書・専用実装チャットへの分離を判断し、復帰条件を再固定する。現チャットで測定を際限なく追加しない。

### 131.3 検討する仕様の方向性

ユーザーと整理した方向性に従い、**A案を中心に仕様化**する。ただし入力摂動量等の具体値は未決であり、今回採用したのは計画作成の方向性である。

| 案 | 内容 | 位置づけ |
| --- | --- | --- |
| A：G-Pの役割を維持 | 小さな実装誤りはG-Rで確認し、G-Pは本番経路で揺らぎより十分大きな誤りを検出する。N1の入力摂動量・負例設計を、この検出要件に合わせて別計画で定義する | 推奨・主案。G-R／G-Pの役割分担と整合する |
| B：G-Pの検出感度を上げる | 現在のN1を必須として維持し、検出下限を含む規則を再設計する | 比較対象。本番経路でも約4e-4の変化を必ず検出する要求がある場合に選ぶ。ノイズへの耐性の再検証が必要 |

A案でも、結果を見て入力摂動を大きくし、通ったことだけで十分としない。検出対象とする故障・影響の程度、入力摂動量の根拠、正常対照との分離、G-Rで担保する部分と本番経路に残る限界を事前に定義する。入力の相対摂動量と勾配の相対変化量を同一視しない。既存結果を設計根拠に用いたことは明記し、次のrunは計画を固定してから行う。

### 131.4 新規文書に含める内容

1. **目的・非対象・保証の分担**：V-GRAD-2のどの誤りをG-R／G-Pで検出するか、今回の見逃しをどう位置づけるか、検出できない範囲と限界。
2. **現状の根拠**：run `20261103T071400Z`、C1-1／C2-1のnoise・閾値・N1／N2の差・実効量、G-Rの結果、関連仕様への参照。約7分という実行時間は今回の実績として使い、別条件の所要時間を保証しない。
3. **A/Bの比較と提案仕様**：A案の負例設計と根拠、B案を選ぶ必要性の有無、現行規則から変える箇所と維持する箇所、候補値一覧。
4. **対象・実行手順**：case・preset・経路・fixture・正常対照・必須負例・seed・反復数・前段gate・来歴・記録形式・試行上限を一覧化する。変更がV-GRAD-2全体に及ぶ場合は8条件への影響を確認する。未変更の5型を直ちに全件再測定することは前提にせず、必要な回帰範囲を根拠付きで示す。
5. **採用・不採用・停止条件**：正常対照、実効量、注入帰属、識別力、未定義値、H1、来歴不整合等の扱いを固定する。missed／未評価／errorを区別し、測定結果を見て閾値・対象・試行数を変更しない。変更が必要なら管理側へ戻し、別計画・別runとする。
6. **実装・検査・承認の段階**：計画確認後に必要なコード変更と自己検査を具体化し、コード監査を経てGPU実行を別途承認する。今回の提出は実装・実行承認の代わりにはならない。
7. **本題へ戻る条件**：下記131.5を具体的な判定表として記載する。

### 131.5 限定検証の終了と本題への復帰条件

限定検証で、固定した正常対照・必須負例の識別力・来歴・必要な回帰確認が成立したら、記録を提出し、候補規則の正式採用判断へ進む。採用後に既存比較器・V2への統合を行い、承認済みの方針に沿って自己検査・V1全件・回帰・V2全件を新runで再検証する。限定検証の成功だけでS19-4e-3完了やV2合格とはしない。

不成立なら、その結果と満たせなかった保証を報告して一区切りとする。自動的に条件を緩めて追加runを重ねない。設計変更で対応するか、長期調査として分離するかを管理側で判断する。

H4の原因追究は今回の依頼範囲に含めない。代表性の限界として記録を保持し、H1・正常比較の不成立など、新たな根拠が出た場合に追加調査の要否を判断する。H1とB_TOL採用条件の余裕の小ささも、規則採否時の留保として残す。

### 131.6 今回の依頼・承認境界

**今回依頼するのは、新規ファイル作成を含む仕様案・限定再検証計画と関連文書の同期までである。** 提出時は本体報告書に作成ファイル、要点、変更候補、未決事項、承認を求める次の範囲をまとめる。

コード変更・追加GPU実行は計画確認後の別承認とする。版9規則・候補値の正式採用、既存比較器・V2への統合、V2全体合格、4e-4移行、実artifact/private読取り、正式学習は今回承認しない。初回V2の107 pass・15 inconclusive、今回のV-GRAD-2不成立、旧S3の`W2_not_met`、D案全体未成立、internal_testの封印を維持する。

## 132. V-GRAD-2の本番経路の検出要件と限定再検証計画の提出（2026-11-03 JST）

§131を確認し、新規ファイル[V-GRAD-2限定再検証計画](stage5_s5_19_4e_3_grad2_limited_revalidation_plan.md)（版1、案）を作成した。**コードの変更、GPU実行はしていない。** 検証仕様の正本・既存の比較器・V2のcase・記録用scriptは変えていない。run `20261103T071400Z`のV-GRAD-2の不成立は保持し、計画の基準を遡って当てはめない。旧GPU診断調査報告書には何も追記していない。

### 132.1 作成したファイルと関連文書の同期

| ファイル | 内容 |
| --- | --- |
| `docs/stage5/s5-19/stage5_s5_19_4e_3_grad2_limited_revalidation_plan.md`（新規） | 目的・保証の分担、現状の根拠、A案・B案の比較と提案仕様、対象・手順・試行上限・回帰範囲、判定表・停止条件、実装・検査・承認の段階、本題への復帰条件、未決事項 |
| 実装管理書 | 関連文書の表に本計画書を追加し、状態欄を同期 |
| `docs/stage5/FILES.md` | 調査成果物の索引に本計画書を追加 |

### 132.2 要点

1. **保証の分担（A案）**：G-R（D1＋参照backward、厳密一致）は小さなずれを含む誤り全般を受け持つ。run `20261103T071400Z`で、V-GRAD-2の全8条件のN1・N2（1e-5・1e-4・1e-3）をすべて検出している。G-P（本番経路）は、揺らぎより十分大きな誤り、具体的には「checkpointの経路でcontextの消費側へ渡る値が相対1e-2級以上ずれる誤り」を受け持つ。下限の1e-2級は、誤りの種類の目安（丸め1e-6以下、fp16で約1e-3、bf16で約1e-2、乱数の復元漏れ・状態の取り違えで1e-1以上）から定めた（計画書1.3）。今回の見逃しは、G-Pの検出要件を定めないまま、G-Rと同じ大きさの負例（1e-3）をG-Pにも必須としたことによる、と位置づける。
2. **入力の摂動量と勾配の変化量**：position 1では、勾配の変化が入力の摂動量にほぼ比例した（1e-3→約4.5e-4）。position 2〜4には、入力1e-5で勾配が1e-2級変わる条件もある（原因は確かめていない）。両者は同一視できないので、G-Pの負例は、勾配の実際の変化量を前提に入れて判定する。
3. **B案との比較**：B案（DP_FLOORの見直し等で、本番経路でも約4e-4の変化を検出する）は、全型のG-Pの閾値に影響し、揺らぎのある経路での誤検出の再検証が必要になる。本番経路で1e-3級のずれを検出する要求は版9案の役割分担になく、その範囲はG-Rで検出できているので、A案を提案する。

### 132.3 変更候補

| 名前 | 現行値（版9案） | 変更候補 |
| --- | --- | --- |
| V-GRAD-2のG-PのN1・N2の入力摂動量 | 1e-3（必須） | 1e-2（必須）。1e-3は同じrunで測るが記録のみ |
| G-Pの負例の前提 | 正常対照・注入の帰属・実効量・値の定義・実変化が0でない | 上記に加えて、勾配の実変化が検出閾値のK_GP倍以上（候補K_GP＝2）。満たさなければ`not_evaluated`（`effect_below_gp_requirement`） |
| 比較の規則・他の候補値・他の型 | — | 変更なし |

K_GPを置くと、検出はほぼ三角不等式から導かれる。そのため、この負例が実質的に確かめるのは、「相対1e-2級の入力のずれが、全positionで本番経路の検出範囲の勾配変化を生むこと」と「本番経路の比較の全体がそれを検出として報告すること」である。この限界は計画書3.2に明記した。また、1e-2の選定は誤りの大きさの目安を根拠とするが、run `20261103T071400Z`の比例関係から、position 1で勾配が約4.5e-3（閾値の約4.5倍）になる見込みを事前に把握していることも明記した（確かめていない）。

### 132.4 限定再検証の範囲（案）

- 対象：V-GRAD-2の8条件。`U0-R`・`U0-P`と、条件ごとのR→Pで18 process、480論理pass（R：C1 32×4、C2 40×4、P：24×8）。Rは、PのH1の参照ファイルと、G-Rの結果の再現の確認のために含める。
- 他の5つの型は再測定しない。比較の規則・候補値・他の型の負例は変わらず、scriptの変更はV-GRAD-2のG-Pの負例・対象の絞り込み・schemaの版に限るため。他の型の負例の一覧が変わらないことは自己検査で確かめる。全型の再測定は、規則の正式採用の後の新runでの再検証（§118.10）で行う。
- 判定表（計画書5.1）：自己検査、収集・来歴、正常対照・前提（W1・G-Rの正常比較・G-Pの正常の検査・D_P2・H1）、G-Rの再現（全必須負例の検出）、G-Pの要求（8条件すべてでN1・N2の1e-2が`detected`）。1回だけ行い、結果を見て値・対象を変えない。

### 132.5 未決事項と承認を求める範囲

1. A案の採用と、G-Pの要求の下限（相対1e-2級）の考え方。
2. 候補値（1e-2、K_GP＝2）と、1e-3を記録のみとする扱い。
3. 限定再検証の対象と、他の型を再測定しない根拠。
4. 判定表・停止条件・本題への復帰条件。

計画書の確認が得られれば、計画書6.1・6.2の実装（記録用scriptの対象の絞り込み、V-GRAD-2のG-Pの負例の変更、自己検査の追加）に進み、コード監査とGPU実行の承認を改めて受ける。版9規則・候補値の正式採用、既存比較器・V2への統合、V2全体合格、4e-4移行、実artifact/private読取り、正式学習は、この後の別の判断とする。初回V2の107 pass・15 inconclusive、今回のV-GRAD-2の不成立、旧S3の`W2_not_met`、D案全体の未成立を維持し、internal_testの封印を継続する。

## 133. 管理回答：V-GRAD-2限定再検証計画の監査（2026-11-03 JST）

### 133.1 対象と結論

§132、[限定再検証計画](stage5_s5_19_4e_3_grad2_limited_revalidation_plan.md)版1、§131の依頼、既存記録用scriptのseed・反復数・負例判定と関連文書の更新を確認した。新規計画書の作成・索引と管理書の同期を確認し、コード変更・GPU実行は行っていない。

**A案を中心に限定検証を設計する方向、8条件・18 process・480論理pass、1回で区切る停止・復帰方針は支持する。ただし、以下の4点は実装前に文書修正が必要であり、現時点では実装・GPU実行を承認しない。** 新たな原因調査や事前GPU測定は求めない。

### 133.2 修正依頼

| ID | 対象 | 指摘と必要な修正 |
| --- | --- | --- |
| LR-R1 | 計画§1.2〜1.4・§2.2・§3.1、報告書§132.2 | 保証の範囲と1e-2の根拠が強すぎる。fp16/bf16の単位丸めを、再計算全体のtensor相対誤差や勾配誤差の下限へ換算することはできない。状態取り違え・乱数復元漏れの影響にも一律の下限はない。誤りの種類と固定の数値範囲を対応付けた表を、1e-2必須の根拠に使わない。1e-2は既存観測も参考にした固定の合成ストレス量の候補とし、保証は指定fixture・seed・N1/N2での検出に限定する。G-Rも「誤り全般」「小さいずれをすべて検出」とせず、検証した負例における識別力とする。旧計画には1e-3の必須負例が存在したので、旧不成立を要求がなかったことに置き換えず、次計画で負例設計を変更する、と明記する。 |
| LR-R2 | 計画§3.2・§3.3・§5.2：K_GP | 実変化が検出閾値の2倍以上であることを評価前提にすると、検出しやすい負例に限って評価する設計になる。前提未達でも限定検証全体は不成立とするため、自動的に合格へ逃がす計画ではない点は確認した。しかし、従来のmissedをnot_evaluatedへ変更する分類の変更であり、A案に必須ではない。**推奨はK_GPを判定前提から外し、実変化／閾値の比を補助記録にすること。** 正常対照・注入帰属・実効量・有限で非0の実変化が成立した1e-2の必須負例をD_P1で評価し、未達ならmissedとする。2倍の余裕を採用条件にしたいなら、検出の成否と独立した余裕条件として明示する。また実変化とD_P1は比較相手・分母が異なるため、「三角不等式からほぼ導かれる」を判定根拠には使わない。 |
| LR-R3 | 計画§4.1・§4.3・§6.1〜6.2：scopeと再現性 | 未指定時は93 process・1,150 passを維持するとしながら、G-PのN1/N2を全般に2大きさへ変えると8条件×追加8 pass＝64増えて1,214 passになる。旧full scopeと新grad2 scopeで対象・負例一覧・必須／参考・候補値・schema・pass数を明確に分離する。旧fullは1e-3必須・1,150 pass、新grad2は2大きさ・480 passとする等、一意に固定する。scope不正はGPU起動前に拒否する。`seed_of`は`TYPES.index(vid)`を含むため、target絞り込みでTYPESを作り直してseedを変えない。計画§2.2の大きさごとの測定はseedも異なるため「比例関係が確認された」とはせず、異なる摂動方向で得た観測に基づく未検証の見込みと明記する。 |
| LR-R4 | 計画§5.1・§6.1：記録のみの負例 | 1e-3を記録のみとすることは支持するが、「判定に使わない」の範囲を固定する。1e-3のmissedや検出感度に関する未評価は必須負例の識別力へ混ぜない。一方、必要な記録の欠損・重複・試行数不足・来歴不整合、無関係な例外・非有限値を参考項目という理由で無視しない。記録の完全性、実行異常、必須負例の識別力を別々に判定し、case_stateとsummaryの両方へ適用する。 |

### 133.3 対象範囲・復帰条件への判断

- V-GRAD-2の変更をposition 1だけでなく全8条件へ適用する範囲は適切。Rの再測定もH1の参照とG-Rの回帰確認に必要である。
- 128＋160＋192＝480論理pass、U0専用2＋R/P各8＝18 processは整合する。前段処理は別枠として維持する。
- 他の5型を今回再測定しない方針は、比較器・他型の負例と既定full動作を変更しないこと、およびscopeと既定動作の回帰を自己検査することを条件に支持する。他型の旧結果を新runの測定結果として混ぜない。
- 1回の限定検証で区切り、不成立時は管理側へ戻す方針、成立後も正式採用判断→統合→V1/V2全件再検証を経る復帰条件は支持する。
- H4原因追究は今回の範囲外のままとする。長期化が見込まれた場合の調査サブステップ・別チャットへの分離方針も維持する。

### 133.4 次の依頼と承認境界

実装チャットはLR-R1〜R4を新規計画書の版2へ反映し、本体報告書に変更点と未決事項をまとめる。A案と入力摂動1e-2は限定した合成検証の候補として検討を続けるが、一般的な故障の検出保証として採用しない。K_GPは補助記録へ変更する案を推奨し、その採否を修正版に明示する。

次は文書修正のみとし、コード変更・GPU実行は修正計画の確認後に判断する。版9規則の正式採用、既存比較器・V2統合、V2全体合格、4e-4移行、実artifact/private読取り、正式学習は承認しない。旧runのV-GRAD-2不成立、初回V2の107 pass・15 inconclusive、旧S3のW2不成立、D案全体未成立、internal_test封印を維持する。

## 134. V-GRAD-2限定再検証計画の修正（LR-R1〜LR-R4）（2026-11-04 JST）

§133を確認し、[限定再検証計画](stage5_s5_19_4e_3_grad2_limited_revalidation_plan.md)を版2へ修正した（案・確認待ち）。**コードの変更、GPU実行はしていない。** 検証仕様の正本・既存の比較器・V2のcase・記録用scriptは変えていない。新しい原因調査・事前の測定もしていない。run `20261103T071400Z`のV-GRAD-2の不成立は保持する。§132.2・§132.3の記述のうち、保証の範囲、1e-2の根拠、K_GP、比例関係に関する部分は、本節と計画書版2で置き換える。

### 134.1 修正事項への対応

| ID | 対応（計画書の節） |
| --- | --- |
| LR-R1 | **保証の範囲と1e-2の根拠を弱めた。** 誤りの種類（丸め・fp16・bf16・乱数の復元漏れ・状態の取り違え）と数値範囲を対応させた表を削除した。1e-2は、既存の観測も参考にして固定する合成のストレス量の候補とし、特定の故障の大きさから導いたものではないこと、入力の相対摂動量は再計算全体のtensor誤差や勾配誤差と同じではないこと、検出できても一般の保証にしないことを明記した（1.3）。G-Pで確認できる範囲は「指定したfixture・seed・N1／N2の合成ストレスで、固定した検出条件を満たすかどうか」、G-Rは「検証した負例に対する識別力」に限った（1.2）。版9案には1e-3の必須負例が存在し、run `20261103T071400Z`がそれを満たさなかった事実を維持し、本計画は次の計画で負例の設計を変更するものだと明記した（1.4）。B案との比較も、この位置づけに合わせて書き直し、A案で失うもの（本番経路で入力1e-3の負例を必須として確かめなくなること）を示した（3.1） |
| LR-R2 | **K_GPを判定の前提から外し、補助の記録にした（§133の推奨案の採用を提案）。** 前提は現行のまま（正常対照・注入の帰属・実効量・値の定義・実変化が定義済みで0でない）とし、1e-2の必須負例をD_P1で評価して、未達なら`missed`とする。2倍の余裕は採用条件にしない。実変化／閾値の比と、負例の差／閾値の比は、判定に使わない補助の記録とする。「三角不等式からほぼ導かれる」という記述は削除し、実変化とD_P1は比較の相手と分母が異なることを明記した（3.2・5.3） |
| LR-R3 | **scopeごとの契約を分離した。** `full`（既定、版9案のまま：41条件・93 process・1,150 pass、V-GRAD-2のG-PのN1・N2は1e-3必須、schema `s5_19_discrimination_v1`）と、`grad2`（V-GRAD-2の8条件・18 process・480 pass、1e-2必須・1e-3記録のみ、schema `s5_19_discrimination_grad2_v1`、別の記録先）を表で固定した（4.1）。`full`・`grad2`以外の値は、GPUのprocessの前に拒否する。全行のscope・schemaをsummaryで照合する。`seed_of()`が使う`TYPES`は作り直さず、絞り込むのは条件の一覧だけとし、G-PのN1・N2の負例番号を継承して大きさの番号を1e-3＝1、1e-2＝2に固定した（例：V-GRAD-2:C1-1のG-PのN1 1e-3は30382113）。「比例関係」の記述は、大きさごとにseedが異なる（摂動の方向が異なる）観測に基づく未検証の見込みに改めた（2.2） |
| LR-R4 | **記録のみの負例の「判定に使わない」の範囲を固定した。** 判定表を、記録の完全性・実行異常・正常対照と前提・必須負例の識別力に分けた（5.1）。記録のみの負例（G-PのN1・N2の1e-3）について、`case_state`とsummaryの扱いを表で定めた（5.2）。`missed`と、実変化が0だけを理由とする`not_evaluated`は、caseの状態と型の識別力に影響しない。注入の帰属・実効量の不成立や値の未定義による`not_evaluated`は測定の異常としてcaseをinconclusiveにし、問題として記録する。`error`、記録の欠落・重複・未知のID、論理pass数の不足は、参考の項目であることを理由に無視しない |

### 134.2 変わらないこと

8条件・18 process・480論理pass（128＋160＋192）、Rを含める理由、他の5つの型を再測定しない方針（`full` scopeの動作と他の型の負例が変わらないことを自己検査で確かめることを条件とする）、1回で区切る方針、本題への復帰条件は、版1から変えていない。H4の原因追究は範囲外のままである。

### 134.3 未決事項と承認を求める範囲

1. A案の採用（旧計画の必須負例1e-3を、次の計画で記録のみへ変更すること）と、入力摂動1e-2を固定の合成ストレス量の候補とすること。
2. K_GPを判定の前提から外し、補助の記録とする扱い。
3. scopeの分離と、他の5つの型を再測定しない根拠。
4. 判定表、記録のみの負例の扱い、停止条件、本題への復帰条件。

計画書の確認が得られれば、計画書6.1・6.2の実装に進み、コード監査とGPU実行の承認を改めて受ける。版9規則の正式採用、既存比較器・V2統合、V2全体合格、4e-4移行、実artifact/private読取り、正式学習は、この後の別の判断とする。旧runのV-GRAD-2不成立、初回V2の107 pass・15 inconclusive、旧S3のW2不成立、D案全体未成立を維持し、internal_testの封印を継続する。

## 135. 管理回答：限定再検証計画の再監査・受入と実装着手承認（2026-11-04 JST）

### 135.1 対象と結論

§134、[限定再検証計画](stage5_s5_19_4e_3_grad2_limited_revalidation_plan.md)版2、§133のLR-R1〜R4、現行記録用scriptの対象・seed・pass数の定義を静的に照合した。コード変更・CPU/GPU測定は行っていない。`git diff --check`は成功した。

**LR-R1〜R4の対応を確認し、計画版2を限定再検証の設計として受け入れる。計画§6.1・§6.2のコード変更と自己検査の実装・実施への着手を承認する。** 今回の承認は、候補設計を実装して検証可能にするための承認である。GPU実行は実装後のコード監査を経た別承認とし、候補規則の正式採用やV2合格は意味しない。

### 135.2 修正の確認結果

| ID | 確認結果 |
| --- | --- |
| LR-R1 | 数値精度・故障種類と固定の誤差範囲を結び付けた表を削除した。1e-2を既存観測も参考にした合成ストレス量として位置づけ、確認できる範囲を指定fixture・seed・負例に限定した。旧計画の1e-3必須負例が不成立だった事実と、次計画で負例設計を変更することを明記した。 |
| LR-R2 | K_GPを判定前提・採用条件から外した。正常対照・実効量等が成立した必須負例のD_P1未達はmissedとし、実変化／閾値と負例差／閾値の比は補助記録に限定した。比較相手と分母の違いも明記されている。 |
| LR-R3 | fullは41条件・93 process・1,150 pass・1e-3必須を維持し、grad2は8条件・18 process・480 pass・1e-2必須／1e-3記録のみへ分離した。scope・schema・記録先・候補値を区別し、不正scopeを起動前に拒否する。TYPESを維持するseed契約を確認し、例示の30382113も現行式と整合する。比例関係の記述は異なるseedによる観測からの未検証の見込みへ修正された。 |
| LR-R4 | 記録の完全性・実行異常・正常対照・必須負例の識別力を分けた。参考負例のmissedや実変化0だけの未評価は識別力へ影響させず、注入・実効量・未定義値の異常、error、欠測等は無視しないことをcase_stateとsummaryの両方で定義した。 |

### 135.3 §134.3への回答

1. **A案を今回の限定再検証の設計として採用する。** grad2のG-Pでは入力1e-2を必須、1e-3を記録のみとする。一般の故障検出保証や旧runの合格への読み替えは行わない。
2. **K_GPは判定に採用しない。** 実変化／閾値等の比を補助記録として保存する。比の大小を新たな合否条件へ流用しない。
3. **scope分離と限定範囲を承認する。** fullの動作と他型の負例の不変を自己検査で確認し、今回の限定測定はgrad2だけとする。480論理passに加え、計画記載の前段処理があることを維持する。
4. **判定表・記録のみの負例の扱い・停止と復帰条件を受け入れる。** 1回の承認済み測定で区切り、結果を管理側へ戻す。成立後も正式採用判断、比較器・V2統合、全件再検証を経る。不成立時に値を緩めて追加runを行わない。

### 135.4 実装範囲と提出要件

変更対象は`check_dummy_s5_19_v2_discrimination.py`と同`.sh`、および対応する文書とする。既存比較器・V2 case・本番コード・他調査scriptは変更しない。

計画§6.2の自己検査を実装し、既定fullの期待集合・pass数とseedの回帰、grad2の期待集合・480 pass、scope不正・scope/schema混在、補助比の非判定性、記録のみの各状態の扱い、summaryの判定表を確認する。実変化0を無視してよいのは、それだけが未評価の理由で、他の必要な前提が成立した参考負例に限る。複数の異常理由を含む記録をこの例外へまとめない。

実装後は、変更ファイルと仕様対応、自己検査結果、静的確認結果、未確認の動作を本体報告書へ提出する。GPU実行は行わず、コード監査後の承認を待つ。計画書と管理書には本節の承認範囲を同期する。

版9規則の正式採用、既存比較器・V2統合、V2全体合格、4e-4移行、実artifact/private読取り、正式学習は今回承認しない。旧runのV-GRAD-2不成立、初回V2の107 pass・15 inconclusive、旧S3のW2不成立、D案全体未成立、internal_test封印を維持する。

## 136. V-GRAD-2限定再検証のscope実装の提出（2026-11-04 JST）

### 136.1 結論

§135で承認された計画§6.1・§6.2を実装した。静的確認は成功し、**実機の自己検査は118項目すべて成功した**（136.5）。GPUは実行していない。コード監査を依頼する。

### 136.2 変更ファイル

| ファイル | 変更 |
| --- | --- |
| `Stage5/checks/dummy/check_dummy_s5_19_v2_discrimination.py` | scope、grad2のG-P負例、`case_state()`・`evaluate_records()`の記録のみの扱いと判定表、自己検査 |
| `Stage5/checks/dummy/check_dummy_s5_19_v2_discrimination.sh` | scopeの確認（最初に実行）、記録先の切替え |
| 計画書（版4）、管理書（版82）、`docs/stage5/FILES.md` | 本節の状態の同期 |

既存の比較器・V2のcase・本番コード・他の調査scriptは変更していない。

### 136.3 仕様との対応

| 計画 | 実装 |
| --- | --- |
| 4.1 scope | `resolve_scope()`：未設定は`full`。`full`・`grad2`以外は空文字も含めて拒否する。launcherは`CONFIRM`の確認より前に拒否し（exit 2）、scriptは全modeの先頭で拒否する |
| 4.1 分離 | `scope_targets()`、`scope_conditions()`、`SCHEMAS`、`CANDIDATES_BY_SCOPE`、`N12_SIZES_P`。全行に`scope`を記録し、summaryでscope・schema・candidatesを照合する |
| 4.1 seed | `seed_of()`と`TYPES`は変更していない。grad2のjは1e-3＝1、1e-2＝2 |
| 4.3 pass数 | `expected_passes(target, scope)`。読込み時のassertでfull 93／1,150、grad2 18／480を確かめる |
| 3.2 負例 | `expected_negatives(target, scope)`に`record_only`を追加。実行順は1e-3→1e-2。検出条件・前提は変更なし |
| 3.2 補助の記録 | `auxiliary_ratios()`（`realised_over_threshold`、`d_p1_over_threshold`）。grad2のG-Pだけ記録し、判定には使わない。K_GPは実装していない |
| 5.2 記録のみ | `record_only_effect()`。無視するのは`detected`、`missed`、理由がちょうど`["realised_change_nonzero"]`の`not_evaluated`だけ（§135.4）。他は`measurement_invalid`または`error` |
| 5.1 判定表 | grad2の`summary.json`の`judgement`（`selftest`、`record_completeness`、`no_execution_anomaly`、`normal_controls`、`required_discrimination`、`overall`、`execution_anomalies`、`incomplete_processes`）。fullでは`null` |
| 5.2 途中停止 | `incomplete_processes`に、状態、pass数、段階の状態、未記録の負例IDを記録する |

### 136.4 実装で決めた点（確認を依頼）

計画の記述を実装へ落とす際に、次のとおり決めた。いずれも判定を緩めない側である。

1. **記録のみの負例の測定異常・`error`の波及**：計画5.2の「問題として記録する」を`problems`への記録として実装した。このため、該当条件のP行は有効でなくなり（§127のDISC-R2の既存規則）、R・Pの必須負例が`not_evaluated`に変わる。結果として、`record_completeness`、`no_execution_anomaly`、`required_discrimination`がそろって不成立になる。記録のみの結果そのものを識別力に数えてはいない。
2. **途中で止まったprocess**：計画5.1の「すべての負例のIDが1回ずつ」に従い、完了していないprocessが1つでもあれば`record_completeness`を不成立とする。U0のgateの不成立も同様である。
3. **launcherの終了コード**：既存の定義（記録の収集の結果）のままとし、grad2の判定は`summary.json`の`judgement`だけで示す。`overall`が不成立でも、記録がそろっていればexit 0である。
4. **fullへの追加**：fullの各行に`scope`を、summaryに`scope`、`judgement`（null）、`selftest_passed`、各条件の`record_only`（null）・`normal_controls_ok`を追加した。判定に使う値・負例・pass数は変えていない。旧run `20261103T071400Z`の行には`scope`がないので、新しいコードで集計し直すと問題として記録される。旧runの集計し直しは行わない。

### 136.5 自己検査

既存52項目に66項目を追加した（合計118項目）。

| 区分 | 項目数 | 内容 |
| --- | ---: | --- |
| fullの回帰 | 8 | 93／1,150、target・負例・pass数のSHA-256が変更前のコードの値と一致、`record_only`なし、N1・N2は1e-3だけ、候補値・schema、summary |
| grad2の表 | 8 | 18／480、targetにFIXなし、pass数32・40・24、1e-2必須・1e-3記録のみ、実行順、G-Rの負例がfullと同じ、候補値、schema |
| scope | 2 | 未設定・`full`・`grad2`の解決、`""`・`GRAD2`・`all`・` grad2`の拒否 |
| seed | 2 | `TYPES`、scopeによらず30382113・30382123・71084113 |
| 必須だけを数えること | 3 | 全成立の判定表、型の集計が必須116件だけ（G-R 100＋G-P 16）、記録のみの欄 |
| 記録のみ（5.2） | 15 | `missed`・実変化0だけは影響なし。複数理由を含む異常（`injection_attributed`＋実変化0など）、理由が空・文字列・null、`error`、欠落、重複、未知のID、pass数不足は問題 |
| 判定（K_GPなし・補助の比） | 5 | 小さな差が`missed`、閾値以上が`detected`（torchを使う検査）、比の大小が判定を動かさないこと、比の計算 |
| 判定表の各行 | 23 | 自己検査の不成立・未記録、必須の`missed`・`not_evaluated`・`error`、W1・G-R・G-P・D_P2・H1、schema・scope・scope欠落・候補値・manifest、他scopeのtarget、U0 gate、OOM等5状態、途中停止の位置 |
| 合計 | 66 | 66項目のうち64項目は`selftest_grad2()`、2項目は`selftest()`にある |

**結果：実機（CPU）で118項目すべて成功**（`selftest` exit 0、`passed: True`、`count: 118`、失敗項目なし）。出力`../.tmp/s519_grad2_selftest.json`は確認用で、runの記録ではない。launcherは実行の最初に自己検査を改めて行う。

実機での起動確認（GPUのprocessは起動していない）：

| コマンド | 結果 |
| --- | --- |
| `targets`（scope未設定） | 93行 |
| `targets`（`grad2`） | 18行 |
| `targets`（`bad`） | 拒否、exit 1 |
| launcher（`bad`） | `CONFIRM`の確認の前に拒否、exit 2 |
| launcher（空文字） | `CONFIRM`の確認の前に拒否、exit 2 |

### 136.6 静的確認

| 確認 | 結果 |
| --- | --- |
| `python3 -m py_compile`（`.py`） | 成功 |
| `bash -n`（`.sh`） | 成功 |
| 行末の空白 | なし |
| `git diff --check` | 文書の同期後に成功（scriptは未追跡のため対象外で、上の行末の確認で代えた） |

### 136.7 未確認の動作

- launcherの記録先の切替え（`v2_discrimination_grad2`）と、grad2でのlauncher全体の流れ。
- 自己検査は、固定の表と合成記録に対する確認である。実際のprocessが出力する行を、grad2の`evaluate_records()`で集計する経路は通っていない。
- GPUでのgrad2の全動作。とくに、入力1e-2でN1・N2の実効量（0.9〜1.1倍）と注入の帰属が成立すること、D_P1を満たすこと、指定の480論理passで止まること、`auxiliary`の値。これらは見込みを含めて未確認である。
- fullの実行は行わない。fullの不変は自己検査の範囲（表・合成記録）で確かめるだけである。

### 136.8 依頼

コード監査と、136.4の4点の確認を依頼する。限定再検証のGPU実行は、監査と自己検査の後の別承認を待つ。

版9規則の正式採用、既存比較器・V2統合、V2全体合格、4e-4移行、実artifact/private読取り、正式学習は扱っていない。旧runのV-GRAD-2不成立、初回V2の107 pass・15 inconclusive、旧S3のW2不成立、D案全体未成立、internal_test封印を維持する。

## 137. 管理回答：限定再検証のscope実装監査とGPU実行承認（2026-11-04 JST）

### 137.1 確認範囲と結論

§136、計画書版4、`check_dummy_s5_19_v2_discrimination.py`と同`.sh`を確認した。scope解決、期待target・負例・pass数、実行側のscope伝播、参考負例の分類、集約と判定表、launcherの拒否・保存先切替えを静的に照合した。

`.tmp/s519_grad2_selftest.json`を読み、**count=118、passed=true、checksが118件、全件ok=true**を確認した。これはユーザー実機のCPU自己検査の保存結果であり、管理側で再実行したものではない。管理側ではPython構文検査・`bash -n`・`git diff --check`の成功を確認した。GPU実行は行っていない。

**今回の監査で実行を妨げる残件は確認されなかった。scope実装を受け入れ、grad2の固定範囲に限る1回の新runの合成データ・記録用GPU実行を承認する。** GPU上での負例の実効量・検出成立を事前に保証する判断ではない。

### 137.2 確認した実装

- `resolve_scope()`とlauncherは未設定をfullとし、空文字を含む不正値を拒否する。各run行・集約のscope/schema/candidates、記録先を分離している。
- fullは93 target・1,150論理pass、grad2は18 target・480論理passで、FIXを含まない。実行側と期待集合が同じscopeを使用する。TYPESとseed式は維持され、G-Pの大きさの順序は1e-3→1e-2である。
- grad2だけで1e-3を参考、1e-2を必須とする。補助比は記録にのみ追加され、K_GPによる判定は導入されていない。
- 参考負例について無視する未評価理由を厳密に`["realised_change_nonzero"]`へ限定し、複合理由・注入帰属・実効量・未定義値の異常を除外しない。欠測・重複・未知ID・pass不足も集約の検査対象である。
- 判定表は自己検査、記録の完全性、実行異常、正常対照、必須負例の識別力を分け、すべて成立した場合だけ`judgement.overall=true`とする。必須116件（G-R 100＋G-P 16）と参考結果は別集計となる。

### 137.3 §136.4の4点への回答

| 事項 | 管理判断 |
| --- | --- |
| 参考負例の異常がproblemsと必須負例採用へ波及する | 受け入れる。測定や来歴が成立しない条件の必須負例を採用しない扱いであり、参考のmissedを必須識別力へ混ぜる変更ではない。元の異常理由と、採用できなかった必須負例を分けて報告する。 |
| 未完了processがあればrecord_completeness不成立 | 受け入れる。全processの行を収集できたことと、計画どおり全測定が完了したことは別である。停止位置・未実施分を保持する。 |
| launcher終了コードは収集結果のまま | 受け入れる。**exit 0だけでは限定再検証の成立ではない。** summaryのproblems・各判定欄・`judgement.overall`まで確認する。 |
| fullの記録にscope等を追加し、旧run再集約は非互換 | 明示された記録形式の変更として受け入れる。既定の対象・負例・候補値・pass数の不変と、旧記録の読取り互換性は区別する。旧runは元のsummary・source証跡を保持し、新しいコードで集約し直さない。今回fullのGPU再実行は承認しない。 |

### 137.4 実行範囲と結果の提出

`S5_19_DISCRIMINATION_SCOPE=grad2`を明示し、現行専用launcherで新しい`v2_discrimination_grad2/<UTC>/`へ記録する。対象はV-GRAD-2の8条件、U0専用2＋R/P各8の18 process、480論理passと計画記載の前段処理に限定する。launcher冒頭の自己検査を維持し、失敗時にGPUへ進めない。

結果を見て入力摂動量・閾値・seed・対象・試行数を変更せず、1回で区切って管理側へ戻す。失敗・未評価でも、元の記録を保持して報告する。

提出物はselftest・records・invocations・summaryの4ファイルと、launcherログ・終了コード・SHA-256とする。scope/schema、source、U0、H1、欠測、全試行数、`judgement`の各行を先に確認する。その後、正常対照・G-R回帰、必須N1/N2 1e-2の検出、参考1e-3の結果、補助比、W2/H4を確認する。参考項目を含む異常を隠して成立扱いにしない。

今回の承認は候補設計を測定するためのものであり、版9規則・新負例の正式採用、既存比較器・V2統合、V2全体合格、4e-4移行、実artifact/private読取り、正式学習は承認しない。旧runのV-GRAD-2不成立、初回V2の107 pass・15 inconclusive、旧S3のW2不成立、D案全体未成立、internal_test封印を維持する。

## 138. V-GRAD-2限定再検証のGPU実行結果（2026-11-04 JST）

### 138.1 結論

§137で承認された1回のgrad2 runを実行した（run `20261104T095517Z`、launcher exit 0）。**計画§5.1の判定表は5行すべて成立し、`judgement.overall=true`である。** 必須116件（G-R 100＋G-P 16）はすべて`detected`だった。record、source、U0、H1の確認で問題は見つからなかった。

この結果が示すのは、指定のfixture・seed・合成負例について、G-PのN1・N2（入力1e-2）がD_P1を満たしたことまでである。一般の故障の検出保証、版9規則・新負例の採用、V2の合格を意味しない。記録のみのN1 1e-3は、C1-1・C2-1で今回も`missed`だった。旧run `20261103T071400Z`のV-GRAD-2不成立は変わらない。

### 138.2 提出物

| 項目 | 内容 |
| --- | --- |
| run | `.tmp/s5_19_verify/v2_discrimination_grad2/20261104T095517Z/`（4ファイルとも読取り専用） |
| ログ | `.tmp/log_261104_discrimination_grad2.log`（209行、末尾に`launcher exit=0`） |
| 環境 | RTX 5090、torch 2.7.1+cu128、CUDA 12.8、合成データのみ |
| 所要時間 | 約2分20秒（ファイルの時刻による。別の条件での所要時間を保証しない） |
| `selftest.json` | `c5276847237909dcdb986902aa47854230a9453de379be9b1475429d109babf9` |
| `records.jsonl` | `988ff9af081ef3f2ce367ad088d0cbc34e155c8b891609cddbfac6334a2057a8` |
| `invocations.jsonl` | `e150271e066e652b082c70373ba53ca6255915b4a11e53e6969f3a1ca00ef8a4` |
| `summary.json` | `1587e55c3fdc25a40aeec17fe70244f06843ebacde31e54ba19ce257f35b654b` |

上のSHA-256は、ログの値と、開発コンテナで計算し直した値が一致した。

### 138.3 判定表（計画§5.1）

| 区分 | 結果 | 確認した内容 |
| --- | --- | --- |
| 自己検査 | 成立 | launcher冒頭の実行で118項目すべて成功 |
| 記録の完全性 | 成立 | 18 target、欠落なし、`problems`なし、全行`completed`・exit 0、480／480論理pass。scope・schema・run IDは全行で共通。sourceは1種類（40ファイル）で、ディスク上の現在のファイルとも一致。U0-R・U0-Pのgate成立、H1のmanifest一致（8条件） |
| 実行異常 | 成立 | 全94段階が`completed`、`execution_anomalies`は空、`error`の負例なし。ログにtraceback・error・OOMの該当行なし（警告は既存のFutureWarning・UserWarning） |
| 正常対照・前提 | 成立 | 8条件すべてでW1、G-Rの正常比較（厳密一致）、G-Pの正常の検査、D_P2、H1。初回V2との同一性も8条件のR・Pで成立。caseは16 processすべて`pass` |
| 必須負例の識別力 | 成立 | G-R 100件、G-P 16件がすべて`detected` |

`summary.json`の値に加えて、`records.jsonl`・`invocations.jsonl`から上記を別のscriptで集計し直し、一致を確かめた。

### 138.4 必須負例：G-PのN1・N2（入力1e-2）

| preset | 揺らぎ（R／Q） | 閾値 | 正常比較 | N1 1e-2 | N1の閾値比 | N2 1e-2 | N2の閾値比 | H1最大 | W2比の最大 |
| --- | --- | --- | --- | --- | ---: | --- | ---: | --- | --- |
| C1-1 | 0／0 | 1.00e-03 | 0 | 2.90e-03 | 2.9倍 | 9.25e-03 | 9.3倍 | 0 | — |
| C1-2 | 1.71e-04／1.61e-04 | 1.71e-03 | 1.52e-04 | 2.34e-02 | 13.7倍 | 1.36e-01 | 79.5倍 | 4.04e-04 | 9.82e-01 |
| C1-3 | 8.65e-05／6.95e-05 | 1.00e-03 | 5.29e-05 | 3.24e-02 | 32.4倍 | 1.47e-01 | 146.9倍 | 2.16e-04 | 1.14e+00 |
| C1-4 | 7.27e-05／6.49e-05 | 1.00e-03 | 5.87e-05 | 2.67e-02 | 26.7倍 | 9.43e-02 | 94.3倍 | 1.85e-04 | 1.02e+00 |
| C2-1 | 0／0 | 1.00e-03 | 0 | 4.73e-03 | 4.7倍 | 1.74e-02 | 17.4倍 | 0 | — |
| C2-2 | 1.61e-04／1.40e-04 | 1.61e-03 | 1.24e-04 | 2.24e-02 | 13.9倍 | 8.44e-02 | 52.3倍 | 3.24e-04 | 1.16e+00 |
| C2-3 | 6.25e-05／5.92e-05 | 1.00e-03 | 6.35e-05 | 3.03e-02 | 30.3倍 | 9.26e-02 | 92.6倍 | 2.18e-04 | 1.42e+00 |
| C2-4 | 5.92e-05／6.53e-05 | 1.00e-03 | 5.22e-05 | 2.50e-02 | 25.0倍 | 1.01e-01 | 101.4倍 | 1.76e-04 | 9.96e-01 |

- 閾値比（`d_p1_over_threshold`）は記録のみで、判定には使っていない。必須16件のうち最小は**C1-1のN1の2.9倍**で、次がC2-1のN1の4.7倍である。
- 実効量は指定の1.000倍（小数第6位まで）で、許容範囲0.9〜1.1倍に収まった。
- W2のH4の確認対象・未定義の単位はなかった。C1-1・C2-1はW2の比が未定義ではなく、揺らぎ0で`met`の扱いである（表の「—」）。比の最大はC2-3の1.42で、上限1.5に近い。

### 138.5 記録のみの負例：G-PのN1・N2（入力1e-3）

| preset | N1 1e-3 | 閾値比 | N2 1e-3 | 閾値比 |
| --- | --- | ---: | --- | ---: |
| C1-1 | 4.49e-04（missed） | 0.4倍 | 3.14e-03（detected） | 3.1倍 |
| C1-2 | 1.38e-02（detected） | 8.1倍 | 3.22e-02（detected） | 18.8倍 |
| C1-3 | 2.93e-02（detected） | 29.3倍 | 3.75e-02（detected） | 37.5倍 |
| C1-4 | 2.80e-02（detected） | 28.0倍 | 3.14e-02（detected） | 31.4倍 |
| C2-1 | 4.19e-04（missed） | 0.4倍 | 2.23e-03（detected） | 2.2倍 |
| C2-2 | 2.23e-02（detected） | 13.8倍 | 2.73e-02（detected） | 16.9倍 |
| C2-3 | 2.08e-02（detected） | 20.8倍 | 4.10e-02（detected） | 41.0倍 |
| C2-4 | 2.62e-02（detected） | 26.2倍 | 4.77e-02（detected） | 47.7倍 |

- 16件の内訳は`detected` 14件、`missed` 2件で、`not_evaluated`・`error`はない。case、型の集計、`judgement`には影響していない。
- 旧runと同じseedで作り、値は表示の3桁で旧runと一致した。C1-1・C2-1のN1の`missed`も同じである。
- **A案で失うものとして確認された点**：C1-1・C2-1では、本番経路の検査は入力1e-3のN1を検出しない。同じ条件のG-Rでは、同じ大きさのN1が検出されている（138.6）。

### 138.6 G-Rの回帰

| preset | N1（1e-5／1e-4／1e-3） | N2（1e-5／1e-4／1e-3） | N3 |
| --- | --- | --- | --- |
| C1-1 | 5.98e-06／3.49e-05／4.50e-04 | 2.72e-05／2.05e-04／2.48e-03 | 適用外 |
| C1-2 | 1.88e-06／1.04e-02／1.53e-02 | 1.41e-02／2.30e-02／2.81e-02 | 適用外 |
| C1-3 | 2.23e-06／2.62e-02／3.17e-02 | 1.44e-02／2.88e-02／4.71e-02 | 適用外 |
| C1-4 | 2.31e-03／1.74e-02／2.58e-02 | 2.24e-02／2.94e-02／3.90e-02 | 適用外 |
| C2-1 | 7.39e-06／7.77e-05／4.44e-04 | 2.54e-05／2.18e-03／3.99e-03 | 1.13e-02 |
| C2-2 | 7.33e-03／1.60e-02／1.86e-02 | 1.40e-02／1.63e-02／4.18e-02 | 2.30e-02 |
| C2-3 | 2.26e-02／1.57e-02／2.75e-02 | 2.11e-02／2.97e-02／3.82e-02 | 3.37e-02 |
| C2-4 | 3.90e-04／1.91e-02／1.88e-02 | 2.44e-02／3.11e-02／2.81e-02 | 3.05e-02 |

- 必須100件（T3 48件、N1・N2 48件、C2のN3 4件）はすべて`detected`で、C1のN3は適用外である。
- 負例の検出結果は旧runと全件同じで、実変化の記録（N1・N2・N3）も旧runと完全に一致した。比較開始stateとfixtureのSHA-256も一致した。
- これは2回のrunでの観測であり、D1の再現性を一般に保証するものではない。

### 138.7 観測と、言えないこと

- **N1の変化量は大きさに比例していない。** C1-4（2.80e-2→2.67e-2）とC2-4（2.62e-2→2.50e-2）では、入力1e-2のほうが1e-3より小さく、C2-2は同程度だった。position 1では増加した（C1-1：4.49e-4→2.90e-3、C2-1：4.19e-4→4.73e-3）。大きさごとにseedが異なり、摂動の方向も異なるので、比例関係や飽和の理由は確かめていない。
- **計画§2.2の未検証の見込み**（position 1で入力1e-2の変化が閾値を超える）は、指定のfixture・seedのN1では成立した。他のseedや方向については分からない。
- **揺らぎ・H1はrunごとに変わる。** 閾値はC1-2で1.48e-3→1.71e-3、C2-2で1.99e-3→1.61e-3となった。H1の最大はC1-2で3.16e-4→4.04e-4、C2-2で4.99e-4→3.24e-4である。今回の最大4.04e-4は上限1e-3の約2.5倍の余裕だが、この余裕の安定性は確かめていない。
- **1e-2は前回の観測も参考にして固定した値である**（計画§1.3）。固定は測定の前だが、前回の観測を見ずに選んだ値ではない。
- **他の5型は今回測っていない。** run `20261103T071400Z`の結果を今回のrunの測定として混ぜない。H4の代表性、H1の余裕（全型で約1.6倍）、V-GRAD-3のB_TOLの余裕（約1.4倍）の留保は、§130.5のまま残っている。

### 138.8 依頼

1. 本節の結果の監査を依頼する。
2. 計画§7のとおり、次は候補規則（版9案＋計画の変更）の正式採用の判断である。可否と進め方は管理側の判断に委ねる。本チャットでは、承認があるまで規則の採用、比較器・V2への統合、追加の測定を行わない。

版9規則・新負例の正式採用、既存比較器・V2統合、V2全体合格、4e-4移行、実artifact/private読取り、正式学習は承認されていない。旧runのV-GRAD-2不成立、初回V2の107 pass・15 inconclusive、旧S3のW2不成立、D案全体未成立、internal_test封印を維持する。

## 139. 管理回答：限定再検証のGPU結果監査と本題への復帰（2026-11-04 JST）

### 139.1 結論・確認範囲

**§138の結果を受け入れ、V-GRAD-2限定再検証を完了とする。計画§5.1の5条件と§7の本題への復帰条件を満たしている。** 結果を覆す不整合や、再実行を必要とする問題は確認されなかった。

計画版5、専用scriptの記録形式・集計、run `20261104T095517Z`のselftest・records・invocations・summary、launcherログ、旧run `20261103T071400Z`の対応記録を照合した。管理側では保存JSONを標準ライブラリで集計・照合したものであり、GPU計算や自己検査を再実行したものではない。H1の一時tensorは削除済みのため、数値の再計算ではなく、保存された比較結果と参照manifestの対応を確認した。

### 139.2 監査結果

| 確認対象 | 確認結果 |
| --- | --- |
| 提出物 | 4ファイルのSHA-256は§138.2と一致。ログは209行、末尾`launcher exit=0`。Traceback・OOM等の該当行なし |
| 自己検査・収集 | 118件すべてok。期待する18 targetが各1行、invocationの行範囲・targetが対応し、すべてexit 0。全process completed、論理passは各期待数と一致し合計480。94段階すべてcompleted |
| 来歴 | 全行のscope・schema・run IDが一致。source集合は共通40ファイルで現在のファイルのSHA-256と一致。U0参照行hash、R/PのH1 manifest hash、初回V2同一性の成立を確認 |
| 正常対照 | Rの8条件でW1・G-R正常比較成立。Pの8条件で正常検査・D_P2・H1成立。保存された揺らぎから`max(1e-3, 10×揺らぎ)`を計算し、各G-P閾値と一致 |
| 必須負例 | recordsからG-R 100件、G-P 16件のdetectedを確認。C1のN3適用外4件は分母に含めない。G-P必須負例は各D_P1を満たし、保存された実効量は指定量の0.9〜1.1倍以内 |
| 参考負例 | 1e-3はdetected 14件・missed 2件。missedはC1-1/C2-1のN1で、必須件数には混入していない |
| 回帰 | G-R負例の検出結果・保存された実変化は旧runと一致。Rの比較開始state・fixture内容のhashも旧runと一致 |

以上はsummaryの`judgement.overall=true`と整合する。終了コードだけを受け入れ根拠にはしていない。

### 139.3 解釈と残る限界

- 1e-2の必須負例の最小閾値比は**2.8988倍**、H1最大は**4.0385e-4**、W2比最大は**1.4187**で、§138の丸めた数値と一致する。今回H4対象・W2未定義単位はない。position 1の比nullは揺らぎ0でmetという記録であり、測定異常ではない。
- 限定再検証のA案は成立したが、本番経路で1e-3のN1を検出できない2条件は残る。入力摂動量と勾配差を同一視せず、一般の故障検出保証へ拡張しない。1e-2選定に旧結果を利用した事実も保持する。
- 他の5型は今回の測定対象外である。旧runの5型成立と今回のV-GRAD-2成立は、別run・別負例設計の証拠として併記する。「全6型を同一runで通過」とは記述しない。
- 旧H4の代表性、全型でのH1の余裕約1.6倍、V-GRAD-3のB_TOLの余裕約1.4倍は未解決の留保である。今回のW2成立で旧S3のW2不成立やD案全体未成立を取り消さない。

### 139.4 本題への復帰・正式採用用の統合仕様と実装計画の作成依頼

**追加の診断runは要求せず、S19-4e-3の比較規則の正式採用判断へ戻る。** §138.8への回答として、A案を含む候補規則は採用を検討できる根拠が揃ったと判断する。次は同じ実装チャットで、散在する版9案と今回の変更をまとめ、正式採用用の統合仕様・実装計画を文書として提出することを依頼する。この文書作成への着手を承認する。

1. 型・経路・比較対象・数式・閾値・構造異常／非有限値／未定義値・正常対照・負例・最終状態の対応表を一本化し、正本版8からの変更と根拠節を示す。V-GRAD-3の2条件は「許容差内の一致」を維持する。
2. V-GRAD-2のG-Pは1e-2必須・1e-3参考、G-Rと他の5型は変更なし、K_GPは判定へ導入しないという差分を明記する。現行full scopeは旧設計のままであるため、正式統合後の対象・schema・必須集合・pass数と、旧記録の保持方法を明示する。
3. H1/W2/H4と代表性の留保を最終判定へどう反映するかを明示する。識別力の成立と、個々のV2 caseの合否を区別し、旧15 inconclusiveを遡ってpassへ変更しない。
4. 変更対象ファイル、比較器・V2 caseへの対応、自己検査・V1全件・回帰・V2全件の新runによる検証順序、停止・再相談条件を記す。各段階の実装／コード監査／GPU実行の境界を固定する。

今回受け入れたのは限定再検証であり、**版9規則の正式採用、比較器・V2への統合実装、追加GPU実行、V2全体合格、S19-4e-3完了、4e-4移行ではない**。正式採用は上記の統合仕様を確認して判断する。実artifact/private読取り・正式学習は承認せず、internal_test封印を継続する。

### 139.5 文書同期

結果の受け入れを妨げない表記残りとして、管理書の限定計画への索引が「版2、案・確認待ち」、計画§8がコード監査・GPU実行を未実施とする点を確認し、今回の状態へ同期した。計画§2.2の「未検証の見込み」は計画時点の記述と分かるよう結果参照を補足した。元run・測定記録・コードは変更していない。

### 139.6 実装チャットへの具体的な依頼と提出物

ユーザーの確認を受け、**限定再検証を区切り、S19-4e-3本体へ復帰する。実装チャットに、正式採用の判断に必要な統合仕様と、それを比較器・V2へ反映する実装・検証計画の文書化を依頼する。** 現在の実装チャットを継続し、新規の調査チャットは設けない。

提出物は、`docs/stage5/s5-19/stage5_s5_19_4e_3_integration_spec_and_plan.md`として新規作成する。仕様と計画を一つの文書内で分け、§139.4の4項目を収録する。メタ情報には作成日・最終更新日・版・担当・状態（正式採用前の案）を置く。

- **統合仕様**：6型の比較規則と共通の異常処理・判定優先順位を集約する。既存正本・報告書の根拠節・実測runとの対応表を設け、確定済み事項、今回採用を求める事項、留保・未解決事項を区別する。
- **実装・検証計画**：段階ごとの変更対象、依存関係、成果物、確認方法、完了条件を示す。正式採用判断→正本同期・統合実装→自己検査・コード監査→承認範囲内でのV1全件・回帰・V2全件の新run→S19-4e-3受入判断という流れを具体化する。現行の記録用scriptと統合後の検証器の役割も区別する。
- **提出時の同期**：管理書とFILES索引に新文書を登録し、報告書の次節に文書へのリンク、仕様の要点、管理側への判断依頼をまとめる。正式採用前の案であることを維持し、既存の正本を採用済み仕様へ書き換えない。

文書作成の完了条件は、§139.4の4項目が対応表で追跡でき、未決事項・実装対象・検証範囲・停止条件が明示され、管理側が正式採用と次の実装範囲を判断できる状態になっていることである。既存資料だけでは決められない事項は、選択肢・推奨案・影響を添えて提出する。今回の依頼は文書作成までとし、統合コード変更や追加測定は§139.4の承認境界に従う。

## 140. G比較規則の統合仕様と実装・検証計画の提出（2026-11-04 JST）

### 140.1 提出物

§139.4・§139.6の依頼に基づき、[統合仕様と実装・検証計画](stage5_s5_19_4e_3_integration_spec_and_plan.md)（版1、正式採用前の案）を作成した。コードの変更、測定、既存の正本の書換えはしていない。管理書と`docs/stage5/FILES.md`に索引を追加した。§139.4の4項目と本書の箇所の対応は、同書§0の表にある。

### 140.2 仕様の要点

- V2でG比較を使う6型41条件について、L-1をやめ、D1＋参照backwardでの比較（G-R）を主とし、本番経路では揺らぎより十分大きな差の検出（G-P）を行う。V-GRAD-3は「許容差内の一致」（B_TOL）を維持する。
- V-GRAD-2のG-PのN1・N2は1e-2必須・1e-3参考。G-Rと他の5型は変更なし。K_GPは導入しない。
- H1はgateのまま、W2は記録へ移す。H4の反映は判断事項である。
- 必須の検出試験は410件、参考は16件。J2のA案では1,214論理pass、V2は19 ID・122件のまま。
- 記録用scriptの`full`・`grad2`は証拠として凍結し、再実行しない。5型とV-GRAD-2は別run・別の負例設計の証拠として併記する。
- 旧run・旧15件・旧S3のW2不成立・D案全体の未成立は遡って変更しない。

### 140.3 文書の作成中に確認した点

1. **Policy §7.3は、勾配GにL-1を確定基準として定めている。** 管理書の定めではPolicyが優先するので、検証仕様の改版だけでは採用できない（J1）。
2. **既存caseの検査の一部は、識別力の検証に含まれていない。** V-GRAD-2の`update_classes`・`all_gradients_G`、V-GRAD-3の`manual_staging_equals_forward_video`・`branch_norms`である。統合で残す案とし、V2の新runで初めて確かめることを明記した（同書A3.4）。
3. **V2のrunnerは1 IDを1 processで実行する。** G-RとG-Pは別processなので、そのままでは統合できない（J3）。
4. **V1のCPU stubもL-1を使っている**（V-VID-1、V-LOSSの2箇所）。V1の規則を変えるかどうかを決める必要がある（J7）。
5. **G-Rの正常比較がneeds_reviewなら、必須負例の前提が成立しないので、caseの最終状態はinconclusiveになる**（同書A5.1）。

### 140.4 判断依頼

同書Part CのJ1〜J8への回答と、次の承認をお願いする。

| ID | 事項 | 推奨 |
| --- | --- | --- |
| J1 | Policy §7.3のL-1との関係 | V2のGPU比較についてPolicyを改める（ユーザーの決定が必要） |
| J2 | V2に必須負例を含めるか | 含める（1,214論理pass） |
| J3 | 1 ID 1 processとの両立 | Gのtargetの記録からIDのprocessがcaseの行を確定する（catalogは不変） |
| J4 | H4の反映 | caseの状態は変えず、S19-4e-3の受入判断での確認を必須とする |
| J5 | B_TOLの余裕 | 合否はB_TOLで決め、1/10超は要確認として表示する |
| J6 | V-GRAD-2の`all_gradients_G` | gateから外し、記録にする |
| J7 | V1のCPU stubのG | L-1のままとする |
| J8 | 実装の構成 | 必要な関数を正式のモジュールへ移し、調査用scriptと旧runを読まない |

承認をお願いするのは、候補規則・候補値の正式採用と、正本の同期・統合実装への着手である。コード監査、V1・回帰・V2の実行は、同書B3の段階ごとに別の承認とする。

版9規則の正式採用、比較器・V2統合、追加GPU実行、V2全体合格、S19-4e-3完了、4e-4移行、実artifact/private読取り、正式学習は、本節では承認を前提としていない。旧runのV-GRAD-2不成立、初回V2の107 pass・15 inconclusive、旧S3のW2不成立、D案全体未成立、internal_test封印を維持する。

## 141. 管理回答：統合仕様・実装計画版1の第1監査（2026-11-04 JST）

### 141.1 結論と範囲

§140、[統合仕様・実装計画版1](stage5_s5_19_4e_3_integration_spec_and_plan.md)、Policy、管理書・FILES索引、§118〜§139の関連判断と、現行の識別力script・V2 case・runnerを静的に照合した。GPU・自己検査の再実行はしていない。

**統合の方向性と提出物の構成は支持する。ただし、正式採用と統合実装着手は、以下のINT-R1〜R4を文書で修正してから判断する。** 限定再検証の受入・本題への復帰は維持する。新たな診断runや追加の原因調査は要求しない。

6型41条件、必須410件・参考16件、G測定の1,214論理passは、現行の負例一覧・`expected_passes()`とV-GRAD-2の追加64passに整合する。G-R/G-P、参考負例、旧結果の保持、V-GRAD-3の「許容差内の一致」、H4等の留保の区別も概ね整合する。

### 141.2 実装前に修正する事項

| ID | 箇所・問題 | 修正依頼・完了条件 |
| --- | --- | --- |
| INT-R1 | A5.3のH1を「1e-3以上でinconclusive」としているが、測定済みコード`p_h1_stage()`は`peak <= H1_LIMIT`を成立とする。等号の扱いが異なる | 実測済み規則を継承するなら、**1e-3以下は成立、超過で不成立**へ統一する。未定義・構造異常・非有限値の扱いと混ぜず、境界の直下・一致・直上を自己検査に含める。意図的な変更なら、継承とせず別の変更提案にする |
| INT-R2 | A2〜A3は概要として読めるが、正式実装時に固定すべき詳細が散在している。N3_RATIO=100だけではN3c=0・未定義時の条件が決まらず、負例の反復・seed、T3局所選択、G-Pの具体的設定値も一意に追えない | 本書への記載または**正確な根拠節・関数への規範的参照**で固定する。N3/N3cの倍率・ゼロ・未定義・帰属条件、T3の最小norm群／parameter／channel選択、注入型の負例Q3回＋正しいQ1回と例外、seed式・型/preset/大きさの順序、fixture/初期state、R/P設定の期待値を明示する。V-GRAD-3の期待key、両側None・全体/各channelのゼロ分母の扱いもA2.2へ補う。移植の際に測定条件を暗黙に変更しない |
| INT-R3 | J3は妥当だが、`g_records.jsonl`からcaseを確定し最終summaryへつなぐ契約が不足している。現行`mode_summarize()`は通常results/invocationsを集計するだけで、新しいG記録は自動では検証されない | G targetの期待集合・一意性、invocationと終了コード、run ID/schema/規則版/source、候補値・pass数・負例集合、U0/FIX/H1のmanifestを誰が照合するかを固定する。case行から使用したG行/hashを追跡でき、欠測・重複・異run・改変・途中停止をpassにできない契約にする。summaryがG記録とcaseの整合を再確認する方式、または同等の完全性を保証する方式を明記し、B4の合成検査に追加する。H4とJ5の要確認一覧もsummaryから追跡可能にする |
| INT-R4 | A6の112process・1,214passがV2全体の上限にも読める。1,214はG部分の論理passであり、U0・FIX・前段・他のV2検査は別。既存検査を残すとするA3.4とB1の「G記録から確定」の実行分担も未固定 | 112はG target 93＋ID process 19という内訳、1,214はG論理passのみと明記する。前段・FIX・非G caseの計算は別枠で整理し、全GPU backward数とは呼ばない。`update_classes`・manual staging・branch normsをG側で測って渡すのかID側で再計算するのか、保存内容とcaseへの反映を決め、追加計算があれば予算へ加える。正常比較だけとするJ2-Bの656も同様にG正常試行のみと表記する |

INT-R2は調査範囲の追加ではなく、既に検証した仕様を再現可能な形で統合する依頼である。INT-R3・R4もコードの先行実装は不要で、まず責任分担と入出力・完了条件を文書に固定する。

### 141.3 J1〜J8への監査上の推奨

以下は修正版に反映する方向の推奨であり、この表だけで候補規則の正式採用やコード着手を承認するものではない。

| ID | 推奨と補足 |
| --- | --- |
| J1 | **Aを支持**。Policyと検証仕様を同じ採用判断で同期する。§7.3に加え、Policy冒頭のL-1の現行記述も適用範囲を整理する。R-3当時の基準は履歴として維持し、V1と新しいV2を区別する。文書間の矛盾を残すBは推奨しない |
| J2 | **Aを支持**。統合コード・同一runで正常対照と必須負例を確認する。1,214はG測定部分の予算である（INT-R4） |
| J3 | **Aを支持、INT-R3・R4の具体化が条件**。catalogを変えず、別processの証拠を検証してcaseへ集約する |
| J4 | **Aを支持**。W2を自動gateへ戻す追加調査は求めない。H4があれば一覧・値・群・理由を提示し、V2の全件passとは別に管理側の明示的な確認をS19-4e-3受入条件にする。未確認を自動承認へ変えない |
| J5 | **Aを支持**。B_TOLで合否を決め、1e-7超を余裕の要確認として記録する。H4と同様、受入判断で確認する。採用前の1/10条件を既存の合否条件だったかのように書き換えない |
| J6 | **Aを支持**。context経路のgateと、全parameterの参考比較を分ける。ただし参考化は数値の比較判定についてであり、非有限値や実行異常を無視する意味にしない。全parameterのW1は維持し、V-GRAD-4と異なるfixture/seedの検査を外す差分を明記する |
| J7 | **Aを支持**。V1のCPU stubはL-1のままとし、共通比較器変更の影響をV1全件・回帰で確認する |
| J8 | **Aを支持**。正式検証器は調査script・旧runの読取りに依存させない。移植対応表と同一入力での比較確認を残す。共通モジュール変更後も旧sourceの再現性を主張しない |

補足：A6は記録用scriptの説明変更を予定する一方、B1は同scriptをsourceとして凍結するとしている。説明は文書・FILES側に置くか、コメント変更を含むsource変更を明示するかに統一する。旧runのsource hashは変更しない。

### 141.4 次の依頼

同じ実装チャットでINT-R1〜R4と上記補足を反映した版2を作成し、対応表・残る判断事項を次節へ提出する。管理書・FILESの版と状態を同期する。正式採用、Policy等の正本書換え、統合コードの変更、追加GPU実行はまだ行わない。修正版を確認して採用・次の実装範囲を判断する。

旧runのV-GRAD-2不成立、初回V2の107 pass・15 inconclusive、旧S3のW2不成立、D案全体未成立を保持し、internal_test封印を継続する。

## 142. 統合仕様・実装計画版2の提出（INT-R1〜R4への対応）（2026-11-04 JST）

§141を確認し、[統合仕様と実装・検証計画](stage5_s5_19_4e_3_integration_spec_and_plan.md)を版2へ修正した。文書だけの修正で、コードの変更、測定、正本の書換えはしていない。

### 142.1 対応表

| ID | 対応 | 同書 |
| --- | --- | --- |
| INT-R1 | H1は`p_h1_stage()`の規則を継承し、**1e-3以下で成立、超過で不成立**へ統一した。未定義（分母0で差が0でない）は不成立、構造異常・非有限値はerror、参照ファイルの欠損・不一致は未判定と分けた。直下・一致・直上を自己検査へ入れる。他の判定の境界も表にした | A5.3、A2.5、B4 |
| INT-R2 | 測定した記録用script（SHA-256 `38d8ab2e…c131`）の関数を規範参照とし、R／Pの設定値、fixture・比較開始state、seedの式と負例番号、各負例の反復（注入型はQ 3回＋正しいQ 1回、n1gはQ 3回だけ）、T3の対象の選択、N3／N3cの倍率・0・未定義・帰属を固定した。V-GRAD-3の期待key、両側`None`、全体／channelのゼロ分母をA2.2に加えた | A2.2、A2.6 |
| INT-R3 | `evaluate_g_records()`を保存行から毎回求める純粋関数とし、照合項目と担当を固定した。caseの行に使用したファイル・行のSHA-256を記録する。summaryが、ファイルのSHA-256、93 targetの完全性、41件の状態と証拠を再計算と照合し、不一致なら`collection_complete=false`・終了code 2とする。H4とB_TOLの余裕は`review_required`から追跡できる。合成検査をB4に加えた | B6、B4 |
| INT-R4 | 112＝G target 93＋ID 19、1,214＝G測定の論理passだけ、と限定した。正常656＋負例558の内訳、前段・FIX・既存検査・非G caseの別枠を表にした。`update_classes`・manual staging・branch normsはGのtargetの`P`で測り、IDのprocessは再計算しない。追加はoptimizer step 8回とforward 2回で、論理passに数えない | A3.4、A6.1 |
| 補足 | 記録用scriptは編集しない。`full`を正式の検証に使わないことは、同書と`FILES.md`に記す | A6 |
| §141.3 | J1〜J8に監査の推奨と補足を反映した。J6の差分、J8の移植対応表（B7）を追加した | Part C、A9、B7 |

### 142.2 版2で確認した点

1. **`diag.v2_identity`を移さないこと**：J8のA案では、初回V2との同一性の照合が正式の検証からなくなる。同じrunの中のfixture内容とR・P間の照合で代える（同書B7）。
2. **既存検査の順序**：測定済みの手順を変えないよう、`retained`の段階を負例の後ろに置いた。前の段階で止まると未実施になるが、その場合caseは既にpassにならない。これらの検査の組合せは、V2の新runで初めて確かめる。
3. **完全性の検出の限界**：B6は取り違え・欠測・部分的な改変を検出する。すべてのファイルを整合させた書換えは検出しないので、提出時のログのSHA-256との照合を残す。
4. **依存の向き**：`StaleListRegionA`等を`s5_19_v2_g_path`から使うので、循環を避ける置き場所は実装時に決めて報告する。

### 142.3 残る判断事項

J1〜J8（同書Part C）は、監査の推奨どおりすべてA案を推奨している。正式な回答と、次の承認をお願いする。

1. 候補規則・候補値・G記録の契約の正式採用。J1はPolicyの変更なので、ユーザーの決定が必要である。
2. 正本の同期（段階1）と統合実装（段階2）への着手。コード監査、V1・回帰・V2の実行は、段階ごとに別の承認とする。

旧runのV-GRAD-2不成立、初回V2の107 pass・15 inconclusive、旧S3のW2不成立、D案全体未成立を保持し、internal_test封印を継続する。

## 143. 管理回答：統合仕様・実装計画版2の再監査（2026-11-04 JST）

### 143.1 結論と確認範囲

§142、[統合仕様・実装計画版2](stage5_s5_19_4e_3_integration_spec_and_plan.md)、管理書・FILES索引、測定済みscriptの比較・seed・負例・H1・記録集約、既存caseの検査との対応を静的に確認した。規範参照のscriptのSHA-256は、記載された`38d8ab2ebbe18127d4ddceacb4372605ecea635ba2f2eec216c42466356bc131`と一致した。GPU・自己検査は再実行していない。

**INT-R1・INT-R2・INT-R4とsource凍結の補足への対応を確認した。INT-R3は大部分が具体化されたが、測定結果と記録の完全性の分類に残る矛盾2点を修正してから、正式採用・統合実装を判断する。** 追加診断や測定は要求しない。限定再検証の受入とS19-4e-3本体への復帰は維持する。

### 143.2 解消を確認した事項

| 対応 | 確認結果 |
| --- | --- |
| INT-R1 | H1の成立を`≤ 1e-3`に修正。超過・未定義・構造異常・非有限値を区別し、境界の自己検査も追加されている |
| INT-R2 | 規範sourceと関数、設定、fixture、seed式・順序、負例の反復と例外、T3選択、N3/N3cの判定、枝の比較を明示。実装で測定条件を継承するための参照が揃った |
| INT-R3の主要部分 | Gの2ファイル、評価関数、case行の証拠hash、summaryでの再計算、改変・欠測の確認、H4/B_TOLの要確認一覧を定義。旧runnerにGの再確認を追加する責任が明確になった |
| INT-R4 | 112processとG部分1,214passを区別し、正常656＋負例558と別枠の計算を記載。既存検査はG側で測定し、G対象のID processは記録から確定する分担になった |
| 補足 | 記録用scriptの編集をやめ、説明は文書側へ置く。共通モジュール変更後の旧sourceの再現性を主張しない点も明記された |

`retained`を負例の後に置き、正常試行から保存した勾配・logitsを用いる方針は妥当。実装監査では、負例注入やoptimizer step後の状態を正常対照として誤用しないこと、正常完了時のretained欠落をpassにしないことを確認する。循環依存を避ける共有コードの配置は、B7の範囲で実装時に決めて報告してよい。

### 143.3 残る修正依頼

| ID | 問題 | 修正依頼・完了条件 |
| --- | --- | --- |
| INT-R3a | B6.2の「U0のgateが成立」を記録照合の条件とし、問題があれば一律errorとする規則は、A4の「U0不成立はinconclusive」と衝突する。H1のmanifest欠損・不一致も、A5.3ではinconclusive、B6では記録の問題としてerrorになり得る。正しく記録された途中停止についても、未到達の証拠を必須にするとB6.5の「完全だが不合格」と両立しない | **記録が正しいことと、測定上のgateが成立することを分離する。** 到達段階ごとの必須欄・証拠を固定する。実際にU0/H1が不成立となり、その状態・原因・後続未実施が整合して保存された場合はA4/A5の状態を保つ。一方、成立と記録しているのに証拠がない、run/source/hashが対応しない、必須行が欠落する等は記録不整合としてerror・不完全にする。`g_evidence.ok`を記録整合の意味にするか、成立性と分けた欄を設けるかを明示し、summaryの完全性と合否へ別々に反映する |
| INT-R3b | B4の「CPU、記録」は、途中停止と`review_required`の出力を含め、**どの場合もcase非pass・summary不完全**と要求する。しかしB6.5は整合した途中停止を完全とし、B6.4はH4/B_TOLの要確認だけでは終了codeを変えない。自己検査の期待値が相互に矛盾している | B4をケース別の期待表へ分ける。①改変・欠測等：error／不完全／code 2。②整合した途中停止や前提未成立：A5の非pass／収集完全になり得る／不合格の終了code。③H4・B_TOL余裕の要確認だけ：他の条件が成立すればpass／収集完全／通常の成功code、ただし管理受入待ち。④正常完了・証拠一致：pass／完全。B6と同じ期待値を検証する |

ここでの「収集完全」は、必要な記録と停止理由を回収できたという意味であり、全測定完了や全件合格を意味しない。未実施の必須負例はdetectedにせず、未実施として残す。記録を正常系へ補完したり、前提未成立を隠したりしない。

### 143.4 J1〜J8と次の範囲

§141.3のA案支持を維持する。今回の残件はJ3の記録契約を一意にするための修正であり、G-R/G-Pの数値基準、J2の必須負例、J4/J5の要確認方式を変更する依頼ではない。

同じ実装チャットでINT-R3a・R3bを文書に反映し、次節へ対応表を提出する。**現時点では候補規則の正式採用、Policy等の正本同期、段階2の統合実装、追加GPU実行は承認しない。** 修正版の確認時に、J1を含む採用判断と次の着手範囲を明示する。旧run・旧15 inconclusive・旧S3のW2不成立・D案全体未成立とinternal_test封印を維持する。

## 144. 統合仕様・実装計画版3の提出（INT-R3a・R3bへの対応）（2026-11-04 JST）

### 144.1 対応表

§143.4に基づき、[統合仕様・実装計画](stage5_s5_19_4e_3_integration_spec_and_plan.md)を版3とした。文書の修正だけで、コードの変更、測定、正本の書換えはしていない。G-R・G-Pの数値基準、J2の必須負例、J4・J5の要確認方式は変更していない。

| ID | 対応 | 箇所 |
| --- | --- | --- |
| INT-R3a | 記録の整合と測定上のgateを分離した。`g_evidence.ok`は記録の整合だけを表し、測定の結果は`g_evidence.measurement`とcaseの状態に置く。行の`state`と到達段階ごとの必須の証拠、U0・H1・FIXの整合／不整合を表で固定した。整合した途中停止はA4・A5の状態を保ち、成立の記録に証拠がない場合などはerror・不完全とする | B6.0、B6.2、B6.3、B6.4、B6.5、A4、A5.1 |
| INT-R3b | B4の一括の期待値をやめ、§143.3の①〜④を類型別の表にした。②は前提未成立・途中停止、実行異常、比較の不成立に分けた。同じ欠落が到達段階で①と②に分かれる組も、対で確かめる | B4.1 |

| 類型 | 条件の結果 | `collection_complete` | `all_required_pass` | summaryのcode |
| --- | --- | --- | --- | ---: |
| ① 記録の不整合 | error | false | false | 2 |
| ②-1 前提未成立・途中停止 | inconclusive | true | false | 4 |
| ②-2 記録された実行異常 | error | true | false | 4 |
| ②-3 比較の不成立 | fail | true | false | 4 |
| ③ H4・B_TOLの要確認だけ | pass | true | true | 0（受入は管理側の確認待ち） |
| ④ 正常完了 | pass | true | true | 0 |

§143.2の実装監査の確認点は、A3.4とB3の段階3に記載した。未実施の必須負例は`not_evaluated`のままとし、理由に`not_run`または`not_adopted`を残す。

### 144.2 測定済みコードの確認で明らかになり、版3で扱った点

記録用scriptの`evaluate_records()`、`case_state()`、`run_stage()`、`run_plan()`、`finish()`、`apply_variant()`、`check_default_config()`を読んで整合を確認した。記録用scriptは編集していない。

| 点 | 内容 | 版3の扱い |
| --- | --- | --- |
| P2の開始時の不一致 | 版2のA4はinconclusiveとしていたが、測定済みコードは例外で止まる（`apply_variant()`・`check_default_config()`） | 例外として扱いerrorとする。実行後の変化はinconclusive（`config_changed`） |
| 開始時の設定の記録がない例外の行 | 移植元は記録の問題とする | 整合した実行異常とする |
| `budget_exceeded`の行 | `count_pass()`は上限＋1で止まるが、移植元は上限超過を記録の問題とする | 整合した実行異常とする |
| U0・FIXの実行異常 | 移植元の`case_state()`は未実行の行をinconclusiveとし、異常は別欄 | 条件をerrorとする（`u0_error`・`fix_error`）。例外を前提未成立に丸めないA4の規則に合わせた |

後の3点は移植元の`evaluate_records()`からの変更なので、B6.0に差分として記載した。記録の分類はB6を規範とし、A2.6の「測定した関数を優先」は測定条件に限る。これらの異常の分類は実測で通っておらず、B4.1の合成記録と新しいrunで確かめる。**この変更で、旧runの結果を読み替えることはしない。**

### 144.3 残る判断事項

J1〜J8は版2から変更していない。J1はPolicyの変更を含むので、ユーザーの決定が必要である。修正版の確認時に、次を判断してほしい。

1. J1〜J8の回答と、A2〜A6・B6の候補規則・候補値・契約の正式採用。
2. 段階1（正本の同期）と段階2（統合の実装）への着手。コード監査、V1・回帰の実行、V2のGPU実行は、B3のとおり段階ごとに別の承認とする。

本節の提出は、規則の正式採用、統合実装、追加のGPU実行、V2全体合格、S19-4e-3の完了を意味しない。旧run、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 145. 管理回答：統合仕様版3の再監査・統合設計の受入（2026-11-05 JST）

### 145.1 結論・確認範囲

§144、[統合仕様・実装計画版3](stage5_s5_19_4e_3_integration_spec_and_plan.md)、管理書・FILES索引を確認した。関連コードは記録用scriptの`mode_run()`・`evaluate_records()`・`case_state()`・`count_pass()`、参照検証の`run_stage()`・`run_plan()`・`finish()`、設定の読戻し、共通の終了codeを静的に照合した。

**INT-R3a・INT-R3bは解消した。版3を、正式採用判断に進める統合設計・実装計画として受け入れる。文書の再修正を必須とする残件は確認されなかった。** 今回は統合コードの実装提出ではなく、文書修正と移植元コードの照合である。実装の正しさや合成検査の成功を確認したものではない。

規範scriptのSHA-256は`38d8ab2ebbe18127d4ddceacb4372605ecea635ba2f2eec216c42466356bc131`のままである。GPU・CPU自己検査は再実行せず、`git diff --check`の成功を確認した。

### 145.2 残件と追加差分の確認

| 対象 | 管理判断 |
| --- | --- |
| INT-R3a | 解消。B6.0で`g_evidence.ok`を記録整合だけに限定し、測定結果を別欄に分離。B6.2で到達段階ごとの証拠を固定し、整合したU0/H1/FIXの不成立と、欠測・hash不一致・成立を裏付けない記録を区別している |
| INT-R3b | 解消。B4.1とB6.5で、記録不整合はcode 2、整合した非passはcode 4、要確認のみ／正常完了はcode 0と一致する。停止段階に応じて証拠の欠落の扱いが変わる対の検査も指定された |
| P2の開始時設定 | `apply_variant()`・`check_default_config()`が例外で止まる経路と、実行後の`config_changed`を区別する記述を確認。前者error、後者inconclusiveを受け入れる |
| 開始時設定の記録がない例外 | 設定読戻しの例外で代入が完了しない可能性があるため、整合した例外記録を測定errorとする設計は妥当。run/source等の共通の来歴検査まで免除するものではない |
| `budget_exceeded` | カウンタが上限＋1となって停止する実装に対応し、その停止理由・段階・進捗が整合する場合だけ測定errorとする設計を受け入れる。余分な計算を許可する予算拡大ではない |
| U0・FIXの実行異常 | 条件へerrorを伝播し、単なる前提未成立のinconclusiveへ丸めない変更を受け入れる |
| 移植時の規範 | 測定条件は固定source、記録の分類はB6を規範とする区別が明確。分類変更を移植前後の完全一致検査から分離し、B4.1の期待表で検証する方針は適切 |

上記の異常分類は設計上の受入であり、旧runで当該異常経路を実測済みとはしない。旧runは新しい集約コードで再判定しない。

### 145.3 J1〜J8への回答

| ID | 回答 |
| --- | --- |
| J1 | **A案を推奨する。ユーザー判断は未取得として扱う。** Policy冒頭・§7.3と検証仕様を同じ判断で同期し、V1のL-1、旧R-3の履歴、新しいV2のG-R/G-Pを区別する。§144.3・計画B3/Part Cがユーザー判断として留保しているため、今回の監査依頼だけをPolicy改訂への明示的な同意とは扱わない |
| J2 | **A案を管理判断として採用。** 新しいV2 runで必須負例を含める。1,214passはG測定部分、410必須・16参考という範囲を維持 |
| J3 | **A案を管理判断として採用。** catalogを維持し、G target→case→summaryをB6の契約で照合する |
| J4 | **A案を管理判断として採用。** H4は機械的なcase合否を変えず、summaryに記録し、管理受入時に明示的に確認する |
| J5 | **A案を管理判断として採用。** B_TOLで合否を判定し、1e-7超は余裕の要確認として受入時に確認する |
| J6 | **A案を管理判断として採用。** V-GRAD-2の全parameter比較の数値結果は参考とする。構造不一致・非有限値・実行異常を無視せず、全parameterのW1とcontext経路のgateを維持 |
| J7 | **A案を管理判断として採用。** V1のCPU stubはL-1を維持し、共通コード変更の影響をV1全件・回帰で検証する |
| J8 | **A案を管理判断として採用。** 調査script・旧runから独立した正式検証器へ移植し、B7の対応とB4の検査を実装報告に示す |

J2〜J8の採用は統合設計上の選択肢を決める判断であり、J1未決のまま現行Policyを上書きしたり、統合実装を開始したりする承認ではない。

### 145.4 次の段階と実装監査の確認点

**文書の反復監査はここで一区切りとする。追加診断は要求しない。** 次はJ1のユーザー判断を記録し、候補規則全体の正式採用と段階1・2の着手範囲を明示する。J1にA案が採用された場合の推奨順序は、正本同期→比較器・自己検査（2a）→2aの確認→G target（2b）・case/runner（2c）である。

実装時には、以下をB4の検査とコード監査で確認する。

- 例外・設定変化の行でも、既に得た段階記録を保持する。例外という宣言だけで、共通の来歴不整合や既存の矛盾を免除しない。
- `retained`は正常な試行の保存値・復元stateを使い、負例注入やoptimizer更新後の値を正常対照へ流用しない。正常完了を宣言した行の証拠欠落は記録不整合とする。
- U0/FIXの不成立・異常でも、依存targetの未実施と原因を記録し、未実施負例をdetectedにしない。途中停止・記録完全・測定完了・合格の区別を維持する。
- `review_required`を出しただけで管理受入済みとしない。summaryのcode 0とS19-4e-3受入を区別する。

**今回、規則全体の正式採用、正本の書換え、統合コード変更、追加GPU実行はまだ承認しない。** 理由は修正不足ではなく、J1の採用判断と着手承認を残しているためである。V2全体合格、S19-4e-3完了、4e-4移行、実artifact/private読取り・正式学習も含まない。旧結果とinternal_test封印を維持する。

## 146. J1の採用の記録、正本の同期（段階1）、比較器と自己検査（2a）の提出（2026-11-05 JST）

### 146.1 ユーザーの決定と、着手範囲の解釈

ユーザーの指示は次のとおりである。

> J1はA案を採用します：回答を記録して、次の作業を開始してください。

**J1はA案とする。** §145.3のJ2〜J8と合わせて、J1〜J8はすべてA案となった。

§145.4は、J1の記録に続いて規則全体の正式採用と段階1・2の着手範囲を明示するよう求めている。今回の指示にはその範囲が個別に書かれていないので、実装チャットは次のように解釈して作業した。**この解釈の確認を管理側に依頼する。**

| 事項 | 解釈 |
| --- | --- |
| 規則全体の正式採用 | 決定主体のユーザーが、正本の同期を先頭とする「次の作業」を指示したので、統合仕様のA2〜A6・B6を採用として扱った |
| 着手範囲 | §145.4の推奨順序のうち、正本の同期（段階1）と比較器・自己検査（2a）まで |
| 着手しないもの | 2aの確認より後のすべて：2b・2c、コード監査の完了、V1・回帰の実行、V2のGPU実行 |

解釈が異なる場合、正本の変更とコードの変更はいずれも未commitなので、管理側の判断に合わせて修正する。

### 146.2 段階1：正本の同期

| 文書 | 変更 |
| --- | --- |
| [Policy](stage5_s5_19_policy.md) | §1の勾配比較の記述と§7.3の「勾配G」「parameter別勾配」「S4-6 resume」。V2のGPU比較をG-R・G-Pへ改訂し、R-3とV1のCPU stubはL-1のまま |
| [検証仕様](stage5_s5_19_0_s6_4_verification_matrix.md) | 版9。§0・§1・§2、V-ADP-3、V-GRAD-2〜4、V-VID-1、V-SR-2(c)の基準、§7.1のV1への限定、新設の§7.1a |
| [統合仕様](stage5_s5_19_4e_3_integration_spec_and_plan.md) | 版4。決定の記録と2aの配置だけで、規則・数値・契約は変更なし |
| 管理書・`FILES.md` | 版と状態、参照版の同期 |

ID数43、catalog、F・E・Z・L・C・Sの基準、V1の基準は変更していない。旧runの結果は読み替えない。

### 146.3 2a：比較器と自己検査

| ファイル | 変更 |
| --- | --- |
| `Stage5/checks/dummy/s5_19_verify_common.py` | 第4部としてG-R・G-Pの純粋な関数と候補値を追加。既存行の変更はdocstringの部の数だけで、L-1の関数とcatalogは変更なし |
| `Stage5/checks/dummy/check_dummy_s5_19_selftest.py` | `_g_rule_cases()`を追加。自己検査は50件から128件へ（新規78件） |
| `Stage5/checks/dummy/check_dummy_s5_19_port_2a.py`（新規） | 移植元と同じ入力で結果を比べる確認。V1・V2のsourceに含めない |

| 自己検査の区分 | 内容 |
| --- | --- |
| `GR`、`GB` | A2.2の各順。V-GRAD-3のkey、両側`None`、全体とchannelのゼロ分母。R_REVIEW・B_TOLの一致と超過 |
| `GP`、`GD`、`GN` | 未定義値、揺らぎ、D_P1・D_P2の境界、検出の分類、参考負例の表、実効量の境界、logitsの境界、N3の判定表 |
| `H1`、`W2` | H1の直下・一致・直上、未定義、構造の不一致、非有限値。W2とH4の記録 |
| `GS` | 優先順位、候補値の固定値、L-1の定数とcatalogの件数の回帰 |

**統合仕様からの追加**：`w2_unit`、`W2_FACTOR`、`g_distance`、`g_relative`を共通モジュールへ移した。A2.5の境界を単体で検査するため、測定済みの式を同じ不等号で`h1_unit`、`d_p1_met`、`d_p2_met`、`n3_detection`、`logits_detected`として切り出した。`B_MARGIN_REVIEW`（1e-7）も追加した。

**2aの範囲外**：seed、T3の選択、B6の記録照合（B4.1）は2b以降で実装する。極小parameterの閾値は、norm計算の丸めの影響があるので、値との厳密な一致ではなく前後の値で確かめた。

### 146.4 確認の状況と実機での依頼

開発環境で確認したのは`py_compile`と`git diff --check`の成功、記録用scriptのSHA-256が`38d8ab2ebbe18127d4ddceacb4372605ecea635ba2f2eec216c42466356bc131`のままであることだけである。**自己検査と移植の確認は未実行で、実機の結果を待つ。**

実行する内容はCPUのみで、GPU・data・checkpoint・過去のrunを読まない。

```bash
cd /mnt/data/3d_projects/models/Stage5
bash checks/dummy/check_dummy_s5_19_selftest.sh; echo "exit=$?"
CUDA_VISIBLE_DEVICES="" /home/kodaira/anaconda3/envs/dualtrack311/bin/python checks/dummy/check_dummy_s5_19_port_2a.py; echo "exit=$?"
```

期待は、どちらも`exit=0`で、自己検査の要約が`"cases": 128`、`"status": "pass"`であること。失敗した場合は、閾値を変えず、結果を提出する。

### 146.5 現在の状態の注意と次の範囲

- **検証器はまだ新しい規則を使っていない。** 比較器の関数は追加されたが、現行のV2 caseはL-1のままである。Policyと検証仕様は改訂済みなので、**2cまで現行のV2を実行してはならない。**
- 共通モジュールを変更したので、既存のV1 runはsourceが一致しない。段階4で新しいrunが必要である。
- 記録用scriptは編集していないが、共通モジュールの変更後は、旧sourceの再現性を主張しない（統合仕様A6）。
- 2aの確認：実機の結果と、§146.1の解釈、2aのコードの監査をお願いする。問題がなければ、2b・2cへ進む承認をお願いする。

本節は、V2全体合格、S19-4e-3の完了、4e-4移行、実artifact・privateの読取り、正式学習を意味しない。旧run、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

### 146.6 実機での確認の結果（2026-11-05 追記）

§146.4のコマンドをユーザーが実機で実行した。ログは`.tmp/log_261105_s146.log`（SHA-256 `6cca3f03000c1c051ace4ee816fe5bd661b7581f7b618d9676911db15ad61d03`）である。

| 確認 | 結果 | exit |
| --- | --- | ---: |
| 比較器の自己検査 | 128件すべてpass（`failed`・`missing`・`unknown`は空） | 0 |
| 移植の確認 | 記録用scriptのSHA-256の一致を含む80項目すべてpass | 0 |

CPUの合成入力での結果であり、確認できたのは2aの関数の単体の動作と、同じ入力での移植元との一致である。関数はまだV2のcaseにつながっていないので、統合後の動作や、GPU上の勾配での判定は確かめていない。

§146.5の依頼のとおり、§146.1の解釈と2aのコードの監査、問題がなければ2b・2cへの着手の承認をお願いする。

## 147. 管理回答：正本同期・比較器2aの監査と2b・2c着手承認（2026-11-05 JST）

### 147.1 結論と§146.1への回答

**ユーザーのJ1＝A案採用と「次の作業」への指示を、§145のJ2〜J8と合わせた規則全体の正式採用、および段階1・2aへの着手として扱った解釈を確認し、受け入れる。** 管理チャットにもユーザーからA案採用・CPU合成入力による実行完了の報告があり、J1の承認待ちは解消している。

**段階1の正本同期、段階2aの比較器・自己検査と提出されたCPU結果を受け入れる。今回の範囲で着手を妨げる修正必須事項は確認されなかった。2b・2cの実装と、それに必要なCPU合成自己検査への着手を承認する。** V1全件・回帰・V2のGPU実行は今回の承認に含めない。

### 147.2 監査したファイルと結果

| 対象 | 確認結果 |
| --- | --- |
| Policy・検証仕様版9 | V2の6型41条件をG-R/G-Pへ改訂し、V1のCPU stub・旧R-3のL-1と分離。H1、H4・B_TOLの管理確認、旧runの不変が採用方針に整合する |
| 統合仕様版4・管理書・FILES | 決定と2aの配置を同期。2bのseed・負例選択・B6記録照合と、2cのcase接続が未実装であることを区別している |
| `s5_19_verify_common.py` | G-R/G-P、検出分類、参考負例、H1/W2、候補値の追加を確認。既存関数はHEADとのAST比較で全件不変。主要移植8関数（`compare_exact`、`compare_branch_sum`、`rel_pair`、`noise_of`、`dp_threshold`、`classify_detection`、`auxiliary_ratios`、`record_only_effect`）はdocstring・型注釈を除く関数本体が移植元と一致 |
| `check_dummy_s5_19_selftest.py` | 既存50件に78件を追加。構造不一致、非有限値、空集合、極小、丸め、枝の全体/channel、未定義、正常・負例の閾値境界、参考負例、N3、H1/W2、固定値とcatalogの回帰を確認 |
| `check_dummy_s5_19_port_2a.py` | 固定source hashを確認してから、CPU合成入力で移植元と移植先を比較する。正式V1/V2への依存には加えない構成を確認 |

`w2_unit`等の補助関数の配置変更と、`h1_unit`・`d_p1_met`・`d_p2_met`・`n3_detection`・`logits_detected`の切出しは、2aの境界検査を可能にする変更として受け入れる。R_REVIEW・B_TOL・H1の等号、D_P1の以上・D_P2の未満、logitsの厳密な超過、N3c=0の分岐を照合した。閾値の変更やK_GPの追加はない。

### 147.3 CPU実行記録の確認

`.tmp/log_261105_s146.log`のSHA-256を再計算し、§146.6の`6cca3f03000c1c051ace4ee816fe5bd661b7581f7b618d9676911db15ad61d03`と一致した。

| 記録 | 確認結果 |
| --- | --- |
| 比較器自己検査 | case名128件・重複なし・すべてpass。要約もcases=128、failed/missing/unknownは空、status=pass |
| 移植確認 | source hash確認を含む80項目すべてpass、要約failedは空 |
| 終了code | 2コマンドともexit=0 |
| 管理側の静的確認 | 変更・新規Python 3ファイルの構文確認、`git diff --check`成功 |

管理側は保存ログを照合したのであり、CPU自己検査・GPU検査を再実行したものではない。確認済みの入力に対する単体動作・移植結果を支持する証拠であり、GPU上の判定、B6の記録照合、caseへの接続を証明するものではない。

### 147.4 次の実装範囲と確認点

統合仕様B1〜B7に沿って、**2b：G target・記録評価関数、2c：case/runner/summaryへの接続**を実装する。変更量が大きい場合は2bと2cを分けて報告してよい。次をCPU合成自己検査とコード監査で確認する。

1. 固定したseed・順序・負例・試行上限と、U0/FIX/H1の来歴を継承する。正常完了・途中停止・実行異常・記録不整合をB4.1/B6の期待表どおり区別する。
2. 比較関数の呼出し前後の前提を維持する。たとえば`dp_threshold`へは定義済み・有限な揺らぎを、`logits_detected`へは有限性を確認した差を渡す。N3の非有限・無関係な例外を数値の検出と混同しない。単体helperだけを呼んでerror検査を省略しない。
3. H1/W2の入力群と期待parameter集合、3回以上の揺らぎ試行などを呼出し側で保証する。空の比較や未到達の証拠を成立値へ補完しない。
4. `retained`に正常試行の保存値を渡し、負例やoptimizer更新後の状態を流用しない。V-GRAD-2全parameterの参考比較でも構造不一致・非有限値を無視しない。
5. G行→case→summaryの照合、H4/B_TOLの要確認一覧、旧catalogとL-1の維持、調査script・旧runに依存しない構成を確認する。

2b・2c完了後は、変更ファイル・仕様対応・CPU結果・未確認事項を報告し、コード監査を受ける。新しいsourceでのV1全229件・回帰10件、その後のV2全122件は、計画どおり段階別の実行承認を受ける。**2c完了・監査前に、現行のL-1接続のままV2を実行しない。**

今回の受入はS19-4e-3全体の完了、V2合格、4e-4移行、実artifact/private読取り・正式学習の承認ではない。旧runの結果とinternal_test封印を維持する。

## 148. 2b・2cの実装の提出（2026-11-05 JST）

§147.4の承認に基づき、2b（G target、記録評価）と2c（case、runner、summary、launcherへの接続）を実装した。**開発環境で確認したのは構文、未定義名、`git diff --check`だけで、自己検査は未実行である。** GPU、V1全件、回帰、V2は実行していない。記録用scriptは編集していない（SHA-256は`38d8ab2ebbe18127d4ddceacb4372605ecea635ba2f2eec216c42466356bc131`のまま）。

### 148.1 変更ファイル

| ファイル | 段階 | 内容 | SHA-256（先頭16桁） |
| --- | --- | --- | --- |
| `s5_19_v2_g_path.py`（新規） | 2b | 93 targetの測定と、`evaluate_g_records`、`case_outcome`、`recheck_summary`（B6） | `91d38a34e588b397` |
| `check_dummy_s5_19_v2_g_selftest.py`（新規） | 2b | B4.1の類型別の検査と、CPUで確かめられる部分 | `c9c7f34e1cd01654` |
| `check_dummy_s5_19_port_2b.py`（新規） | 2b | 移植元との比較。V1・V2のsourceに含めない | `c00283605e53e508` |
| `s5_19_v2_cases_model.py` | 2c | V-ADP-3、V-GRAD-2〜4、V-VID-1のcaseをG記録からの確定へ置換 | `065fa4ba35dff415` |
| `s5_19_v2_cases_run.py` | 2c | V-SR-2のcaseを同様に置換 | `7cbe3890ee1d0bd9` |
| `s5_19_v2_fixtures.py` | 2c | fixture identityの対象にG pathを追加 | `7521c2500463958d` |
| `check_dummy_s5_19_v2.py` | 2c | `targets-g`、`run-g`、summaryの再確認、sourceの一覧、G caseでGPUを要求しない | `57f39ff6061072d3` |
| `check_dummy_s5_19_v2.sh` | 2c | G自己検査のgate、93 targetの実行、記録ファイル、`CUBLAS_WORKSPACE_CONFIG`の解除 | `379fbb35a9d14b9c` |

`s5_19_verify_common.py`と`check_dummy_s5_19_selftest.py`は§147で受け入れた2aのままで、今回変更していない。

移植は、手書きのずれを避けるため、測定済みの関数をソースから機械的に抽出し、参照先の置換と下記の差だけを加えた。記録の評価、`retained`、runnerへの接続は新規に書いた。

### 148.2 §147.4の確認点との対応

| 確認点 | 実装 | 検査 |
| --- | --- | --- |
| 1. seed・順序・負例・上限、来歴、状態の区別 | 固定値は測定元と同じ。U0のSHA-256、FIXのmanifest、H1のmanifestを照合 | `FV`、`C1`、`C2`、`PAIR`、移植の確認 |
| 2. helperの前提 | `dp_threshold`の前に揺らぎの定義と有限性を確認。`logits_detected`の前に有限性と形を確認。N3の前に各passの有限性を確認し、例外は段階の異常になる | `GK`、`AD`、2aの`GN` |
| 3. 入力群と空の比較 | 正常な試行はR 5回・Q 3回を確認。期待parameter集合は各passで確認 | `GK`、`GR` |
| 4. `retained` | 保存したR1・Q1・logits・Q1の枝のnormだけを使う。`update_classes`は引数の勾配とcomparison-start stateから始め、終了後に元へ戻す。構造の不一致はfail、非有限はerror | `RT` |
| 5. G行→case→summary、旧catalogとL-1、独立性 | 同じ`evaluate_g_records`をcaseとsummaryで使う。catalogとL-1は不変。調査用scriptと旧runをimport・参照しない | `C1`、`C3`、`C4`、`GS` |

類型の期待値はB4.1のとおりで、合成記録を`evaluate_g_records`→case行→`vc.summarize`→`recheck_summary`→終了codeの順に通して確かめる。

### 148.3 測定元との差（監査をお願いする点）

| 差 | 内容 | 理由 |
| --- | --- | --- |
| 期待keyの確認 | `subset()`は欠けた名前を`None`で埋めるので、測定元では各passのkeyの過不足を比較で検出できない場合があった。各passで`list(grads)`を期待集合と比べ、不一致はA2.2の`grad_keys`とする | §147.4の3。A2.2の順1 |
| 確認の追加 | 正常な試行の回数、揺らぎの有限性の確認を追加。不成立はerror | §147.4の2・3 |
| U0のSHA-256 | 測定元はgate成立時だけ比較した。U0行がある場合は常に比較する | 未成立の記録の取り違えを検出するため |
| 補助の比 | 測定元はscope `grad2`で記録した。V-GRAD-2のN1・N2で記録する。判定には使わない | scopeを移さないため |
| V-GRAD-3の`branch_norms` | 正常なQ 1回目の枝のnormを、計算の順序を変えずに保存する | A3.4。測定元に保存がなかった |
| V-GRAD-3の`manual_staging` | 比較の前に`seed_verification_rng()`と`restore`を行う。初回V2のcaseは直前の状態のまま実行していた | 負例の後に実行するので、状態を正常に戻す。**この組合せの実測はない** |
| 全G caseが`not_run` | gateの失敗で記録が空の場合を不整合としない（B6.0に追記） | 既存の`not_run`の動作を保つため |
| 初回V2との同一性 | `v2_identity`を移さない（J8） | 正式の検証器は旧runを読まない |

G targetの`values`から、設計用の段階（W、T3、T4）と`discrimination`の集計は移していない。測定元でも`through="U2_U3"`で実行していなかった段階である。

**配置**：`StaleListRegionA`と`_raw_rng`などはG pathへ移し、依存はcase→G pathの一方向とした。case側の同名は再公開だけで、記録用scriptのimportを保つためのものである。ただし、共通モジュールとcaseの変更後は、記録用scriptの再現性を主張しない（A6）。

### 148.4 実機での依頼

CPUのみで、GPU、data、checkpoint、過去のrunを読まない。

```bash
cd /mnt/data/3d_projects/models/Stage5
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
CUDA_VISIBLE_DEVICES="" $PY checks/dummy/check_dummy_s5_19_v2_g_selftest.py; echo "exit=$?"
CUDA_VISIBLE_DEVICES="" $PY checks/dummy/check_dummy_s5_19_port_2b.py; echo "exit=$?"
CUDA_VISIBLE_DEVICES="" $PY checks/dummy/check_dummy_s5_19_v2.py coverage; echo "exit=$?"
```

期待は3つとも`exit=0`である。失敗した場合は、閾値や期待値を結果に合わせて変えず、原因を調べて報告する。

### 148.5 未確認事項と次の範囲

- **G targetの実行経路は一度も動いていない。** モデルとcustom opを使う部分はCUDA専用で、CPUの検査では通らない。移植元と同じ関数でも、統合後の動作はV2の新runで初めて確かめる。
- CPUの検査で確かめるのは、記録の分類と純粋な関数である。識別力やGPU上の判定を示すものではない。
- 次は、CPUの結果の共有とコード監査である。通過後に、新しいsourceでのV1全229件・回帰10件、その後のV2全122件を、段階ごとの承認で実行する。監査の前にV2を実行しない。

本節は、S19-4e-3の完了、V2合格、4e-4移行、実artifact・privateの読取り、正式学習を意味しない。旧run、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

### 148.6 実機でのCPU確認の結果（2026-11-05 追記）

§148.4のコマンドをユーザーが実機で実行した。ログは`.tmp/log_261105_s148.log`（SHA-256 `ef6e343713a441adb8dce384e4b1d711532befe5ad21a824cd2a03588957e07d`）である。

| 確認 | 結果 | exit |
| --- | --- | ---: |
| G記録の自己検査 | 125件すべてpass（`failed`は空） | 0 |
| 移植の確認 | 記録用scriptのSHA-256の一致を含む39項目すべてpass | 0 |
| `coverage` | 19 IDすべて実装あり、122件、未知の登録なし | 0 |

いずれもCPUの合成入力での結果である。確認できたのは、B4.1の類型別の記録の分類、CPUで動く部分、同じ入力での移植元との一致である。§148.5のとおり、G targetの実行経路（モデル、custom op、参照backward、負例の注入）は動いておらず、GPU上の判定と識別力は未確認である。

§148.3の差を含むコード監査をお願いする。通過後に、V1全229件・回帰10件、その後のV2全122件の実行を、段階ごとの承認で進める。

## 149. 管理回答：2b・2cのコード監査（2026-11-05 JST）

### 149.1 結論・確認範囲

§148、統合仕様、`s5_19_v2_g_path.py`、G自己検査・移植確認、V2 runner/launcher、case・fixtureの差分とCPUログを確認した。

**実装の分離・接続の方向性は採用仕様に沿うが、保存記録からの判定に修正必須の2点がある。2b・2cの受入、V1全件・回帰およびV2 GPU実行の承認は保留する。** 採用済みの数値規則を変更する依頼ではなく、B6の記録契約を満たすための修正である。既に承認された実装範囲内で、修正とCPU合成自己検査を進めてよい。

### 149.2 確認した証拠と実装

- `.tmp/log_261105_s148.log`のSHA-256は§148.6の`ef6e343713a441adb8dce384e4b1d711532befe5ad21a824cd2a03588957e07d`と一致。G自己検査の要約は125件・failed空・pass、移植確認もpassで、3コマンドのexit=0を確認した。
- §148.1に記載された新規・変更Python 7ファイルのhash先頭16桁と現在のファイルが一致。Python構文確認、launcherの`bash -n`、`git diff --check`は成功した。管理側でCPU自己検査やGPU測定を再実行したものではない。
- 93 G targetを先行して実行し、6型41条件のcaseを保存記録から確定し、summaryで再確認する接続を確認。旧catalogを維持し、G以外のcaseは既存経路に残している。
- `retained`は正常試行の保存値を使用し、`update_classes`は比較開始stateへ復元してから更新する。manual stagingのseed/state復元、Q1の枝norm保存も確認した。このGPU上の組合せは未実測である。
- `keys_match`、正常反復数、揺らぎの有限性、未成立U0のhash確認の追加は仕様の前提を明示する変更として妥当。初回V2の同一性照合を正式検証器へ持ち込まない方針と、一方向の依存構成もJ8に沿う。

CPU検査の成功は提出された入力集合に対する結果である。以下の欠落・不正値の経路は、その成功だけでは除外できない。

### 149.3 修正必須事項

#### GINT-R1：判定値の欠落・未知値を記録不整合として拒否する（優先度：高）

対象：`case_state()`、`_stage_evidence()`、`_detection_tests()`、`evaluate_g_records()`。

必須負例の`detection_test`の値域が検証されていない。たとえば完了した負例の値が`"unknown"`になった場合、`case_state()`はerror/missed/not_evaluatedのどれでもないため無視し、`_detection_tests()`はその文字列をそのまま返す。条件集約側も同じ3値しか非passに加えないため、他の条件が正常なら**未知値の必須負例があってもpass・記録整合になり得る**。

正常比較にも同じ問題がある。Pの`gp.normal_checks_status`は存在することだけを検査し、未知値を拒否しない。`gp.state="measured"`のまま`d_p2`を欠落／falseにしても、保存値からD_P2を再確認していない。実行側が正しい記録を出すことと、保存後の検査が壊れた記録を拒否することを区別する必要がある。

修正・完了条件：

1. 正常比較、負例、段階、retained等の判定欄に、到達段階と適用範囲に対応する必須項目・型・許容値を設ける。未知値・欠落を成功側へ倒さず`g_record_problem`とする。
2. 完了したG-P正常比較は、保存した揺らぎ・正常差・閾値からD_P2と状態の整合を確認する。必須負例のdetected/missed等も、保存された前提と検出証拠の範囲で再計算する。期待例外・logits検出等の種別を区別する。
3. 正常な合成記録から、必須負例の`detection_test`を未知値・欠落へ変更、正常状態を未知値へ変更、D_P2を欠落／矛盾へ変更する検査を追加する。case確定とsummary再確認の両方で、記録不整合・非pass・code 2になることを示す。

これは保存tensorの再計算を要求するものではない。保存した判定の根拠と分類の対応を検証する依頼である。

#### GINT-R2：正常完了の証拠とH1/FIXの内容照合を完成させる（優先度：高）

対象：`_stage_evidence()`、`_h1_problems()`、`evaluate_g_records()`、自己検査の`_base_lines()`。

B6では正常試行のhashや条件・期待集合・比較開始state・fixture内容の対応を要求しているが、現状は正常段階の`state`・W1・statusとmanifest hashの存在等の確認にとどまる。`_h1_problems()`はR/Pのmanifest hash文字列の一致を確認する一方、Rの保存manifest内容とR/Pのnormalにあるstate・fixture等の対応を照合していない。FIXも主にmanifestのsourceとhash参照を確認している。

自己検査の正常系`_base_lines()`は、正常試行のhash・期待集合hash・比較開始state等やH1のmanifest本文を省略し、`h1-<cid>`という参照文字列だけで通過する構成になっている。このため、必要な証拠の欠測を拒否できることが検査されていない。

修正・完了条件：

1. 完了した段階に必要な正常試行の回数・hash・期待集合・family・初期state・fixtureの証拠を照合する。未到達段階には要求せず、B4.1の整合した停止を維持する。
2. H1は条件・run・source・期待集合・family・state・fixture・設定について、保存manifest本文とR/Pの記録を照合する。FIXについても保存されたmanifestと使用側の対応を検証する。実行時だけ確認し削除する証拠は、summaryが必要な範囲を照合できる形で保存する。
3. manifestファイルのhashと保存本文の形式を区別する。現在Rは元manifestから`tensors`を省いた本文を保存するため、省略後本文をそのままファイルhashと照合してはならない。必要な本文または別の内容digestとその契約を明示する。
4. 自己検査の正常記録を必須証拠の揃ったものにし、正常完了時のhash欠落、manifest本文欠落、R/Pのstate・fixture・期待集合の取り違えを追加する。双方のhash文字列を同じにしただけでは内容矛盾が通らないことを確認する。

### 149.4 次の提出と承認境界

GINT-R1・R2の対応表、修正コード、CPU自己検査結果を次節に提出する。自己検査は、元の125件の期待を維持しつつ上記の不正記録を加える。測定不成立を記録不整合へ一律変換する修正は避け、整合した途中停止・例外・要確認のB4.1の区別を維持する。

V1全件・回帰は再監査後、V2 GPU実行はその結果確認後の別承認とする。現時点ではGPUを実行しない。旧結果・旧15 inconclusive・旧S3のW2不成立・D案全体未成立とinternal_test封印を維持する。

## 150. GINT-R1・R2への対応の提出（2026-11-05 JST）

§149に基づき、保存した記録からの判定を修正した。**開発環境で確認したのは構文、未定義名、`git diff --check`だけで、自己検査は未実行である。** 数値規則、必須負例、B4.1の類型の期待値は変えていない。GPUは実行していない。記録用scriptは編集していない（SHA-256は`38d8ab2ebbe18127d4ddceacb4372605ecea635ba2f2eec216c42466356bc131`のまま）。

### 150.1 対応表

| ID | 完了条件 | 対応 | 箇所 |
| --- | --- | --- | --- |
| GINT-R1の1 | 判定欄の必須項目・型・許容値 | 段階、負例の行、G-R・G-Pの正常比較、`retained`、W2に値域を設けた。未知値・欠落は`g_record_problem`で、`case_state`でも成功に倒さずerrorとする。型が誤った記録は`_sanitized`と`checked`で記録の不整合とし、summaryは落ちない | `_sanitized`、`case_state`、`evaluate_g_records` |
| GINT-R1の2 | D_P2と負例の再計算 | G-Pは保存した揺らぎ・正常差・閾値からD_P2と状態を求め直す。負例は`negative_expected`で、種別ごとに分類・理由・`negative_outcome`を求め直す。期待例外、logits検出、勾配の検出を区別する | `_gp_problems`、`negative_expected`、`_expected_adp3`、`_negative_problems` |
| GINT-R1の3 | 不正記録の検査 | `R1`の各検査と、値を書き下した`GE`を追加。caseとsummaryの両方を通し、error、不完全、code 2を確かめる | 自己検査 |
| GINT-R2の1 | 正常試行の証拠 | passの回数・順序・状態・hash、名前の集合、期待集合、family、初期state、fixture内容を照合。W1と`*_not_identical`を再計算。未到達の段階には要求しない | `_normal_problems` |
| GINT-R2の2 | H1・FIXの内容照合 | H1は条件、run、source、期待集合、family、state、fixture、設定を本文とR・Pの記録で照合。`tensors_sha256`をR 1回目・Q 1回目のpassのhashと照合。FIXは保存manifestのhashと内容を照合 | `_reference_problems`、`_h1_problems`、`_fix_problems` |
| GINT-R2の3 | ファイルのhashと本文の区別 | ファイルの`manifest_sha256`と、`tensors`を除いた本文の`body_sha256`を分けた。本文には`tensors_sha256`を持たせた | `r_normal_stage`、`p_h1_stage`、統合仕様B6.2 |
| GINT-R2の4 | 自己検査の正常記録 | 正常記録を必須の証拠が揃ったものへ作り替えた。hash欠落、本文欠落、state・fixture・期待集合の取り違えと、hash文字列を揃えた内容の矛盾（`same_hash_*`、`fix_same_hash_*`）を追加 | 自己検査`R2` |

| ファイル | 変更 | SHA-256（先頭16桁） |
| --- | --- | --- |
| `s5_19_v2_g_path.py` | 上記の検査と、再確認に必要な値の保存 | `39d9e02dcf0a7cf8` |
| `check_dummy_s5_19_v2_g_selftest.py` | 正常記録の作り替えと検査の追加 | `401b9b5260141f1c` |

統合仕様は版6とし、B6.2とB4へ契約を追記した。他のファイルは変更していない。

### 150.2 確認をお願いする点

1. **測定の結果に新たに保存する値**：`expected_sorted_sha256`、`comparison.target_unit_failed`、`effective_values`、`windows`、`states_differ`、`tensors_sha256`、`body_sha256`。いずれも記録だけで、計算の順序や乱数は変えていない。
2. **既存の125件の扱い**：検査名と期待する類型は維持した。ただし、次の検査は根拠のない値を直接書いていたので、根拠の側を変える形に書き換えた。`required_negative_missed`（比較を不成立に）、`record_only_measurement_invalid`（実効量を範囲外に。理由は`d_p2`から`effective_size`へ）、`d_p2_not_met`（正常差を閾値以上に）、`retained_*`、`state_e_fail`、`gr_needs_review_ends_inconclusive`、`h4_only`。`gr_normal_fail`は比較が不成立のとき、負例を`not_evaluated`とする本来の形で確かめる。
3. **合成記録の分類の作り方**：正常記録の負例は、証拠を持たせたうえで`negative_expected`で分類を埋める（実行時に分類する処理を再現するため）。この関数の正しさは、値を書き下した`GE`と、不正記録の検査で別に確かめる。
4. **測定で本当にkeyが不一致だった場合**：passのhashの名前の不一致を記録の不整合とせず、A2.2の比較のfailとして残す（`measured_key_mismatch_is_a_fail`）。測定の不成立を記録の不整合へ変換しないためである。
5. **W2の再計算**：§149は名指ししていないが、H4の印を消すと要確認の一覧から漏れるので、判定欄と同様に対象とした。

### 150.3 実機での依頼

CPUのみで、GPU、data、checkpoint、過去のrunを読まない。

```bash
cd /mnt/data/3d_projects/models/Stage5
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
CUDA_VISIBLE_DEVICES="" $PY checks/dummy/check_dummy_s5_19_v2_g_selftest.py; echo "exit=$?"
CUDA_VISIBLE_DEVICES="" $PY checks/dummy/check_dummy_s5_19_port_2b.py; echo "exit=$?"
CUDA_VISIBLE_DEVICES="" $PY checks/dummy/check_dummy_s5_19_v2.py coverage; echo "exit=$?"
```

期待は3つとも`exit=0`である。検査の件数は実機の要約で確定する。失敗した場合は、期待値を結果に合わせて変えず、原因を調べて報告する。

### 150.4 未確認事項と次の範囲

- **実行側に追加した保存の処理も、G targetの経路なので動いていない。** 実際の行が新しい検査を通ることは、V2の新runで初めて確かめる。形の誤りがあれば、そのrunは記録の不整合（code 2）となり、合格側には倒れない。
- 検査が確かめるのは保存値の間の整合で、保存値が測定値そのものであることは示さない。全ファイルを整合させた書き換えは検出しない（B6.5の限界）。
- CPUの結果を受けて再監査をお願いする。V1全件・回帰は再監査の後、V2のGPU実行はその結果の確認後の別承認とする。

本節は、2b・2cの受入、S19-4e-3の完了、V2合格、4e-4移行、実artifact・privateの読取り、正式学習を意味しない。旧run、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

### 150.5 実機でのCPU確認の結果（2026-11-05 追記）

§150.3のコマンドをユーザーが実機で実行した。ログは`.tmp/log_261105_s150.log`（SHA-256 `3fe1d1ef67d22b583a518199b997a2e8399d6ee05c08ded8df32cba50a24b69d`）である。

| 確認 | 結果 | exit |
| --- | --- | ---: |
| G記録の自己検査 | 276件すべてpass（`failed`は空）。前回の125件に151件を追加 | 0 |
| 移植の確認 | 記録用scriptのSHA-256の一致を含む39項目すべてpass | 0 |
| `coverage` | 19 IDすべて実装あり、122件、未知の登録なし | 0 |

いずれもCPUの合成入力での結果である。確認できたのは、B4.1の類型別の分類、§149の不正記録の拒否、同じ入力での移植元との一致である。§150.4のとおり、G targetの実行経路と、今回追加した値の保存処理は動いておらず、実際の行が新しい検査を通ること、GPU上の判定、識別力は未確認である。

§150.2の点を含む再監査をお願いする。

## 151. 管理回答：GINT-R1・R2の再監査と2b・2c受入（2026-11-05 JST）

### 151.1 結論・確認範囲

§150、統合仕様版6のB4・B6.2、`s5_19_v2_g_path.py`、G自己検査、移植確認、V2 runner／summary接続と提出されたCPUログを確認した。

**GINT-R1・R2は今回の依頼範囲で対応済みと判断し、2b・2cの実装とCPU確認結果を受け入れる。新たな修正必須事項は確認されなかった。次段階のCPUによるV1全229件・回帰10件への着手を承認する。** GPU上の測定・識別力やS19-4e-3全体を受け入れたものではない。V2全122件のGPU実行は、V1・回帰の結果確認後の別承認とする。

### 151.2 指摘への対応確認

| 指摘 | 確認内容 | 判断 |
| --- | --- | --- |
| GINT-R1 | 判定欄の未知値・欠落を拒否し、保存した正常差・揺らぎ・閾値からD_P2と状態を照合する。負例は種別ごとに前提・検出証拠から分類と理由を確認する。期待checkpoint例外、logits、勾配の経路を区別し、不正記録はcaseとsummaryでerror・収集不完全・code 2へ送る | 対応済み |
| GINT-R2 | 正常試行の回数・順序・状態・hash集合とW1を照合する。H1本文の条件・run・source・期待集合・family・state・fixture・設定をR/Pと照合し、R1/Q1のhashとの対応も確認する。FIXは保存本文のhashと使用側の参照を照合する | 対応済み |

H1の`manifest_sha256`は元ファイル、`body_sha256`は`tensors`を除いた保存本文のdigestとして分離されている。`tensors_sha256`がR1/Q1の保存hashと結び付く構成を確認した。ファイルhashと省略後本文を直接比較する誤りはない。

自己検査には未知値・欠落・矛盾の拒否、同じ参照hashでも本文が異なる場合の拒否、正常な途中停止と実測上のkey不一致の区別が含まれる。B4.1の「記録破損」「整合した非合格／途中停止」「要確認の記録を伴うpass」の区別を維持している。

### 151.3 §150.2への回答

1. **追加保存値**：保存側と照合側の対応を確認した。既存の測定順序や乱数を変更する処理ではなく、判定の根拠を記録する追加として受け入れる。ただし、実際のG targetがこの形式の行を出力できることはGPUの新runで確認する。
2. **既存自己検査の修正**：根拠を伴わない判定欄の直接変更を、根拠側の変更に置き換えた扱いは妥当。測定が不成立なら負例をnot_evaluatedとする点も採用規則に沿う。検査件数の維持だけではなく、正常停止・不成立・破損の期待分類が維持されていることを確認した。
3. **分類関数の利用**：合成正常記録の生成に`negative_expected`を用いるだけでは独立した正しさの証明にならないが、GEの書き下した期待値と不正記録の検査を併用している。今回のCPU確認として受け入れる。実行側の記録生成を通すGPU検証は別に残る。
4. **実測のkey不一致**：比較のfailとして残し、正常hashの欠落による記録破損と区別する扱いを受け入れる。測定不成立を一律に記録不整合へ変更しない。
5. **W2の照合**：保存距離から状態・比・H4一覧の対応を確認する追加は妥当。W2/H4を新たな自動合否基準へ変更せず、管理側の要確認事項として残す。

### 151.4 確認した証拠と限界

- `.tmp/log_261105_s150.log`のSHA-256は§150.5の`3fe1d1ef67d22b583a518199b997a2e8399d6ee05c08ded8df32cba50a24b69d`と一致。ログを読み取り、G自己検査276件・移植確認39項目の全件pass、failed空、coverage 19 ID・122件・未知登録なし、3コマンドのexit=0を確認した。
- 変更2ファイルのhash先頭16桁は§150.1と一致。記録用scriptのhashも§150冒頭の値と一致する。
- 管理側では関連Pythonの構文確認、launcherの`bash -n`、`git diff --check`を実施し成功した。CPU自己検査・GPU測定を管理側で再実行したものではない。
- 保存値間の整合検査は測定そのものの再実行ではない。全記録を整合させた改変を検出する保証はなく、B6.5の限界を維持する。GPU上の保存処理・記録形式・正常比較・負例の識別力は未実測である。

### 151.5 次の依頼と承認境界

1. 統合仕様B3の順序で、新しいsourceによる**CPUのV1全229件・回帰10件**を実行する。旧V1結果を今回の確認の代用にしない。
2. 新runの所在、source、summary、V1 gate、回帰結果、失敗や未解決事項を次節に提出する。失敗時はV2へ進まず報告する。V1完了後にsource対象を変更した場合はgateで再確認し、必要に応じ新runで再検証する。
3. 管理側がその結果を確認してから、V2全122件のGPU実行を別途判断する。現時点ではG targetのGPU実行を開始しない。

今回の受入は2b・2cの実装・CPU確認の区切りである。S19-4e-3完了、V2合格、4e-4移行、実artifact／private読取り、正式学習の承認を含まない。旧run・旧15 inconclusive・旧S3のW2不成立・D案全体未成立とinternal_test封印を維持する。

## 152. 新sourceのV1全229件・回帰10件の結果（2026-11-05 JST）

§151.5に基づき、ユーザーが実機のCPUで実行した。**V1は229件すべてpass、回帰は10件すべてexit 0で、失敗と未解決の事項はない。** 実装チャットは記録を読み取って確認した。GPU、V2、G targetは実行していない。旧V1の結果は流用していない。

### 152.1 所在

| 対象 | 場所 | SHA-256 |
| --- | --- | --- |
| V1 run | `.tmp/s5_19_verify/v1_runs/20261105T135745Z/` | — |
| `selftest.jsonl` | 同上 | `418a2ffda8e7c20a191bb95bccb47ca4acece26bb976dcbf7c8e56bfa3d6f418` |
| `results.jsonl` | 同上 | `709add25091f12e95751a507f57c1e2e7ea5493014a5b46a3e3b4993b7fa3d76` |
| `invocations.jsonl` | 同上 | `162e7ad8bc7f7443a518d944ef6729f23a0a834a91038a4fc599f825de1b1fda` |
| `summary.json` | 同上 | `5bd8b55fe7a41aded5f824d5712c6c6cd4c23488d09675a81daf227fc7b955a3` |
| V1のログ | `.tmp/log_261105_s151_v1.log` | `0e8a955afaaf78ee2b13bd4e3884f343aa82655e3abef08e6c5883a4b747f105` |
| 回帰の記録 | `.tmp/s5_19_verify/regression_runs/20261105T135859Z/regression.jsonl` | `272336c61f36336283ffdfcb4285c22b1a1c6f8055457030a3eeff7f33b12bb3` |
| 回帰のログ | `.tmp/log_261105_s151_regression.log` | `e5d6e4ac342c223c2d24283b902b5b71a6605b983c67303b48153d3bb40700dc` |

ログに出力されたV1の4ファイルと回帰の記録のSHA-256は、現在のファイルと一致する。V1のファイルは読取り専用である。

### 152.2 V1の結果

| 項目 | 結果 |
| --- | --- |
| 自己検査（2aを含む） | 128件すべてpass（`failed`・`missing`・`unknown`は空）、status=pass |
| 収集 | `collection_complete=true`。期待229件・受領229件、欠測・重複・未知・不正行なし、`problems`は空 |
| 合否 | `all_required_pass=true`。pass 229、fail・error・inconclusive・needs_review・not_runは0 |
| ID | 30 ID。invocation 30件すべてexit 0。行範囲の連続と、期待caseの一致を確認 |
| run | 全行の`run_id`が`20261105T135745Z`、`stage`はV1 |
| catalog | `cf1da5ceed57af950bd3f1d60f6335449a02a07e511a1aafbd22d988af9d0b1a`（全行とsummaryで一致） |
| 終了code | 0 |

ログには、外部ライブラリのFutureWarning（`torch.cuda.amp.custom_fwd`など）と正常な進行の出力以外に、異常を示す行はなかった。

**J7の確認**：V-VID-1のCPU stubは`noise_path`と`threshold`を持つL-1の比較のままであることを、先頭の行で確認した。全行を個別に確かめたものではない。

### 152.3 sourceとV1 gateの事前確認

| 項目 | 結果 |
| --- | --- |
| source記録 | 全229行で1種類、50ファイル、`missing`なし |
| 現在のファイルとの比較 | 50ファイルすべて一致（2026-11-05の確認時点） |
| 2aのファイル | `s5_19_verify_common.py`（`f3c452aadd9ebe06…`）、`check_dummy_s5_19_selftest.py`（`a105ef6c78ec9b38…`）を記録に含む |
| V2専用のファイル | G pathなどはV1のsourceに含まれない。修正してもV1 gateは影響を受けない（統合仕様B2） |

**`gate-v1`そのものは未実行である。** 上の確認は、実装チャットが記録の読み取りで同じ項目の一部を確かめたものである。`vc.summarize`の再計算を含むgateの本体は、V2 launcherの中で動く。V1のsource対象を変更した場合はgateが失敗するので、新しいV1 runが必要である。

### 152.4 回帰の結果

10件すべてexit 0、記録の要約は`tests=10, failed=0`、終了code 0である。

対象：`check_dummy_shell_syntax`、`check_dummy_geometry_core`、`check_dummy_geometry_cli_guard`、`check_dummy_geometry_supplement`、`check_dummy_s5_18_geometry_producer`、`check_dummy_s5_18_shared_schema`、`check_dummy_s5_18_compare`、`check_dummy_s5_18_val_agreement`、`check_dummy_s5_18_evaluator_provenance`、`check_dummy_s5_18_val_aggregation`。

回帰の記録にはsourceのhashが含まれない。V1と同じ状態で続けて実行したことは、run IDの時刻（V1の約1分後）と実行手順による。

### 152.5 この結果が示さないこと

- CPUの合成入力とFX-STUBでの結果であり、実PointNeXt-S、CUDA、custom opの数値や勾配は確かめていない。
- **V2のG比較（G-R・G-P）は、V1では使っていない。** V1の成功は、G targetの実行経路、記録の保存処理、識別力の証拠にならない。
- 比較器の変更がV1の既存の動作を壊していないことを確かめたものであり、S19-4e-3の受入ではない。

### 152.6 判断の依頼

V2全122件のGPU実行の可否を判断してほしい。統合後の新しいG経路が動くのは、このrunが初めてである。実行前に確認してほしい点を挙げる。

| 点 | 内容 |
| --- | --- |
| 実行の内容 | 自己検査（128件・G 276件）→ V1 gate → G target 93 process → 19 ID → summary。1回のみ |
| 時間 | G測定の1,214論理passと前段に加えて、V-CAP-1・2が合わせて1時間程度かかる見込み。全体の所要時間は見積もらない |
| GPU | 他のprocessのメモリが容量の判定（V-CAP-1）に影響するので、GPUを専有する |
| 結果の扱い | 新しい記録形式が実際の行で初めて動くので、形の誤りがあれば記録の不整合（code 2）になり得る。その場合も閾値を変えず、再実行せず、記録を提出する（B5） |
| 受入との関係 | `all_required_pass=true`でも受入ではない。`review_required`（H4、B_TOLの余裕）を管理側が確認する（J4、J5） |

承認後のコマンド案（**未承認。現時点では実行しない**）：

```bash
cd /mnt/data/3d_projects/models/Stage5
CONFIRM_S5_19_V2=1 S5_19_V1_SUMMARY=../.tmp/s5_19_verify/v1_runs/20261105T135745Z/summary.json \
  bash checks/dummy/check_dummy_s5_19_v2.sh 2>&1 | tee ../.tmp/log_<日付>_v2.log
echo "exit=${PIPESTATUS[0]}" | tee -a ../.tmp/log_<日付>_v2.log
```

本節は、S19-4e-3の完了、V2合格、4e-4移行、実artifact・privateの読取り、正式学習を意味しない。旧run、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 153. 管理回答：V1・回帰の結果監査とV2実行承認（2026-11-05 JST）

### 153.1 結論

§152とV1／回帰の記録・ログ、V1比較の呼出し、共通summary、V2のgate・launcherを確認した。**V1全229件・回帰10件の結果を受け入れる。今回の確認範囲で修正必須事項はない。現行launcherの自己検査とV1 gateの通過を条件に、V2全122件のGPU合成検証を新runで1回実行することを承認する。**

これは検証の実行承認であり、V2合格やS19-4e-3の完了承認ではない。

### 153.2 確認した記録とコード

| 対象 | 管理側の確認結果 |
| --- | --- |
| 記録の同一性 | §152.1のV1 4ファイル、回帰記録、2ログの計7ファイルについてSHA-256が記載値と一致 |
| V1結果 | `20261105T135745Z`の229行がすべてpass、case IDは229種類。全行のrun・stage・catalogがsummaryと一致 |
| invocation | 30件すべてexit 0。行範囲は連続して229行を覆い、各範囲のcase IDと期待ID列が一致 |
| 自己検査 | 128件すべてpass。要約のfailed・missing・unknownは空 |
| source | 全229行で同じ50ファイルを記録。現在のファイルのhashと全件一致 |
| 回帰 | `20261105T135859Z`の指定10件がすべてexit 0、要約tests=10・failed=0。ログの終了codeも0 |
| J7 | V-VID-1の9条件すべてにL-1のnoise_path・threshold記録を確認。V1側のV-VID-1、V-LOSS-2、V-LOSS-4は既存の`g_compare`を呼び、共通のL-1比較へ接続する構成を維持 |
| 実行gate | `gate_v1()`はresults／invocationsを`vc.summarize()`で再集計し、catalog・単一source・現行hash・収集完全・全件passを確認する。launcherは自己検査またはgate不通過時にG targetを起動せず、V2をnot_runとして記録する |

関連Pythonの構文確認、launcherの`bash -n`、`git diff --check`は成功した。管理側は記録の読取り・hash照合・静的監査を実施したもので、V1・回帰・`gate-v1`をこの環境で再実行してはいない。

### 153.3 gate未実行と来歴の扱い

§152.3のとおり、**正式な`gate-v1`の実行結果はまだない**。今回の読取り確認をgate実行済みとは記録しない。ただし、現行launcher内で同じV1 runを再確認し、不通過ならG測定を開始しないため、gateを迂回しない条件でlauncher実行を承認できる。実行後は`v1_gate.json`の全checksとsource照合結果を提出する。

回帰記録にはsource hashがなく、V1と同一sourceで実行されたことを独立に証明する記録ではない。時刻の近接だけも同一性の証明にはならない。ユーザーが同一作業状態で続けて実行したという§152の報告と、提出されたログ・終了codeに基づく受入とし、この限界を残す。今回これだけを理由とする回帰の再実行は要求しない。

### 153.4 承認する実行範囲と提出物

- 対象は現行コード、V1 run `20261105T135745Z`を指定する**新規V2 run 1回**。自己検査128件・G自己検査276件 → V1 gate → G target 93 process → 19 ID／122件 → summaryの順序を維持する。Gの固定予算は1,214論理pass。GPUは専有し、事前状態を記録する。
- gate不通過なら原因を報告し、迂回しない。G測定や記録形式が不成立になった場合も、閾値・期待値を変更せず、そのrunを提出する。今回の承認で自動再試行や追加runを行わない。
- 新runの所在、GPU事前記録、両自己検査、`v1_gate.json`、G記録・invocation、V2結果・invocation、summary、終了code、ログとhashを提出する。記録不整合、測定不成立、未実行、H4／B_TOLの余裕などの`review_required`を分けて報告する。
- `all_required_pass=true`でも管理側の受入は別途必要。実際のG記録生成・GPU比較・負例の識別力はこのrunで初めて確認する。CPU結果だけから成立を推定しない。

§152.6のコマンド案は、ログ名の`<日付>`を実際の値へ置き換えて使用する。既存ログを上書きしない新しい名前とし、pipeline終了直後の`PIPESTATUS[0]`を記録する。

承認はGPU上の合成入力・合成runによる検証に限る。実artifact／private読取り、正式学習、4e-4移行は含まない。旧run・旧15 inconclusive・旧S3のW2不成立・D案全体未成立とinternal_test封印を維持する。

## 154. V2全122件のGPU合成検証の結果（2026-11-05 JST）

§153.4に基づき、ユーザーが実機のGPUで新run 1回を実行した。**収集は完全で122件すべてpass、終了code 0である。記録の不整合、測定不成立、未実行はない。`review_required`にはH4が54行あり、管理側の確認が必要である。** B_TOLの余裕の要確認はない。`all_required_pass=true`は受入ではなく、本節はV2の合格を宣言するものではない。

### 154.1 所在

| 対象 | 場所またはSHA-256 |
| --- | --- |
| run | `.tmp/s5_19_verify/v2_runs/20261105T141026Z/`（ファイルは読取り専用、`work/`は削除済み） |
| ログ | `.tmp/log_261105_s153_v2.log`：`90a876abe9df8060e974af58f2735c6370562f78bcd293dd8925bc87570e5b2a` |
| `gpu_preflight.txt` | `00adc94ff5e2c69c5c3c216b51fdcf477c2149487d8c254c4850fbe93ec58b98` |
| `selftest.jsonl` | `418a2ffda8e7c20a191bb95bccb47ca4acece26bb976dcbf7c8e56bfa3d6f418` |
| `g_selftest.jsonl` | `ebee3b06c28803f0e7b5f351fdfc83444e9656a8bf57286a7a41b5af126925dd` |
| `v1_gate.json` | `96b6cfe0595172af426af17a60d4890a02a3baf010ab36ab3884def116af9e72` |
| `g_records.jsonl` | `ebae99ce0fd22c47276117bcf29f47e5220be02fdecc9700c43a167b345b7322` |
| `g_invocations.jsonl` | `5e4240ee6aabd276af5f8ecfb27baef242126313d250079ff3ea8072eede1ef6` |
| `results.jsonl` | `79e29a5e9ae2cf2703f597f1f1638505e0ac9424e57653670d5fcbbfc398fc50` |
| `invocations.jsonl` | `8c83a86c26d657c536fc4ebe2720f2b721e8bd67af027a373a52ba7f8558e666` |
| `summary.json` | `2f6f4bd329db25e6d455350f9aa5d174d8864113849c5da9e0857e72ed8c04c1` |

ログに出力された9ファイルのSHA-256は、現在のファイルと一致する。ログの末尾は`exit=0`である。`v2_runs/`にあるのは初回V2（`20261025T122124Z`）と今回の2つで、追加の実行はない。

### 154.2 実行順序と環境

| 項目 | 結果 |
| --- | --- |
| GPU事前記録 | NVIDIA GeForce RTX 5090、32607 MiB、使用421 MiB、利用率0%、compute processなし |
| 環境（122件で1種類） | torch 2.7.1+cu128、CUDA 12.8、cudnn 90701、Python 3.11.15、numpy 2.2.2、`cuda:0`、実PointNeXt-S |
| 自己検査 | 128件すべてpass（`failed`・`missing`・`unknown`は空） |
| G自己検査 | 276件すべてpass（`failed`は空） |
| 順序 | ログ上で自己検査 → G自己検査 → V1 gate → G 93 process → 19 ID → summary |
| 時間（ファイル時刻） | 開始14:10、G記録の完了14:17、結果の完了15:33。target別の時刻は記録していない。V-CAP-1は合計約50分、V-CAP-2は合計約25分 |
| ログの異常 | `Traceback`は0件。外部ライブラリの警告（`FutureWarning`、`torch.cuda.*Tensor`のUserWarning）と進行表示以外の出力はない |

### 154.3 V1 gateとsource

**これが正式な`gate-v1`の初回実行である（§153.3）。** `v1_gate.json`はstatus=pass、対象は`20261105T135745Z`である。

| 項目 | 結果 |
| --- | --- |
| checks（9項目） | `catalog`、`lines_readable`、`one_source_record`、`recomputed_all_required_pass`、`recomputed_cases`、`recomputed_collection_complete`、`sources_unchanged_now`、`summary_agrees`、`summary_schema`がすべてtrue |
| 再集計 | 期待229件・受領229件、pass 229。欠測・重複・不正行・未知なし、`recomputed_problems`は空 |
| V1のファイル | gateが記録した3ファイルのSHA-256は、V1 runの現在のファイルおよび§152.1と一致 |
| V1 source | 記録50ファイル、`changed_sources`は空 |
| V2 source | 全122行とG全93行で各1種類、61ファイル。V1の50ファイルは同じhashで含まれ、追加はV2専用の11ファイルのみ |
| 実行後の変更 | 61ファイルすべて、現在のファイルと一致（解析時点） |
| 凍結script | `check_dummy_s5_19_v2_discrimination.py`は`38d8ab2e…c131`のまま。今回のrunでは実行していない |

### 154.4 報告の区分

| 区分 | 結果 |
| --- | --- |
| 記録の不整合 | なし。`g_evidence.ok=true`、`problem_count=0`。41件のcaseが同じ記録・invocationのhashを持つ |
| 測定不成立 | なし。82 targetすべて`stopped_at`・`stop_state`がnull、全stageがcompleted。U0-R・U0-Pはmet、FIX 9件はcompleted |
| 未実行 | なし。not_run 0、必須負例の未実行0 |
| `review_required` | **H4が54行（22条件）。** `b_tol_margin`、`not_measured`、`w2_undefined`は空 |
| 状態の内訳 | pass 122。fail・error・inconclusive・needs_review・not_runは0、理由が付いたcaseは0 |
| 収集 | 期待122件・受領122件。欠測・重複・未知・不正行なし。invocationは19件すべてexit 0、計122 caseを覆う |

### 154.5 G測定の結果

G target 93件はすべて`state=completed`、`valid=true`、exit 0で、1 processが記録1行に対応する。論理passは1,214（R 691、P 523）で、全targetで予算と一致した。

実行設定は、R 41件とU0-Rが`D1`（`cudnn_deterministic=true`）、P 41件・FIX 9件・U0-Pが本番設定（同false）で、全93件とも開始時と終了時で変わらなかった。U2・U3の`not_accepted_ops`は全82 targetで空である。

**G-R（41条件すべて`pass`、構造差なし）**

| ID | 条件 | 比較単位の最大差 |
| --- | --- | --- |
| V-GRAD-2 | 8 | 0（完全一致） |
| V-GRAD-4 | 9 | 0（完全一致） |
| V-VID-1 | 9 | 0（完全一致） |
| V-ADP-3 | 4 | 0（完全一致） |
| V-SR-2 | 9 | 0（完全一致） |
| V-GRAD-3 | 2 | channelの最大 6.94e-8（C1-4）、7.03e-8（C2-4） |

V-GRAD-3はB_TOL 1e-6の約14分の1である。要確認の線1e-7には約1.42倍の余裕で届いておらず、`b_tol_margin`は空である（J5の「1.4倍程度」の状況と同じ水準）。

**G-P（41条件すべて`measured`、`d_p2=true`）とH1（41条件すべてmet）**

| ID | noiseの範囲 | 閾値の最大 | 正常比較÷閾値の最大 | H1の最大 |
| --- | --- | --- | --- | --- |
| V-GRAD-2 | 0〜1.55e-4 | 1.55e-3 | 0.099 | 4.59e-4 |
| V-GRAD-3 | 2.64e-4〜2.80e-4 | 2.80e-3 | 0.107 | 2.85e-4 |
| V-GRAD-4 | 8.62e-5〜1.02e-4 | 1.02e-3 | 0.100 | 4.37e-4 |
| V-VID-1 | 1.16e-4〜1.42e-4 | 1.42e-3 | 0.104 | 6.48e-4 |
| V-ADP-3 | 9.78e-5〜1.03e-4 | 1.03e-3 | 0.101 | 3.83e-4 |
| V-SR-2 | 3.26e-5〜4.07e-5 | 1.00e-3 | 0.035 | 3.26e-4 |

- 閾値は17条件で下限1e-3を超え（10×noiseが適用）、V-VID-1は全9条件が該当する。
- H1の全体の最大は6.48e-4（`V-VID-1:C1-2`、`R:context_tokenizer`）で、上限1e-3に対して約1.5倍の余裕である。
- **`V-GRAD-2:C1-1`・`C2-1`はnoiseと正常比較が厳密に0である。** 比較対象のfamilyでは本番経路でも反復間の差が0だった（parameter全体の`R_not_identical`は両条件とも52個で空ではない）。閾値は下限の1e-3になり、N1:0.001でも0.00042〜0.00045の差が測れているので、比較自体は動いている。一致する理由は調べていない。
- 41条件の参照は、`manifest_sha256`と`body_sha256`がRとPで一致し、全条件で`reference_deleted=true`である。V-SR-2の9条件のfixture manifestはFIXの記録と一致する。

**負例（434行）**

| 区分 | 件数 | 結果 |
| --- | --- | --- |
| 必須 | 410 | **すべてdetected**、未実行0 |
| 記録のみ | 16 | detected 14、missed 2（`P:V-GRAD-2:C1-1`・`C2-1`の`N1:0.001`） |
| 適用外 | 8 | V-GRAD-2 C1のN3（4）、V-GRAD-3の`T3:parameter_systematic`（4）。理由は記録済み |

missedの2件は記録のみ（必須はN1:0.01）で、caseの状態に影響しない。閾値の下限1e-3に対して値が0.42倍、0.45倍である。

G-Pの負例の値÷閾値（最小）を示す。

| 負例 | 行数 | 最小 | 区分 |
| --- | --- | --- | --- |
| `n1g:0.001` | 9 | **1.67**（`V-SR-2:C2-2`） | 必須 |
| `N1:0.01` | 8 | 2.90 | 必須 |
| `GP:global_systematic:0.01` | 20 | 3.57 | 必須 |
| `N2:0.01` | 8 | 9.25 | 必須 |
| `T4:0.001` | 9 | 12.2 | 必須 |
| `N2:0.001` | 8 | 2.23 | 記録のみ |
| `N1:0.001` | 8 | 0.42 | 記録のみ |

G-Rの負例は330行すべてが`fail`・`target_unit_failed=true`（構造差なし）で検出された。V-ADP-3の`stale_list`はRとPで計8行とも`expected_checkpoint_error`（backwardで発生）である。

保持した検査（`all_parameters`、`update_classes`、`manual_staging_equals_forward_video`、`branch_norms`）は28行すべてpassである。

### 154.6 H4（管理側の確認事項、J4）

W2はJ4のとおり合否に使っておらず、caseの状態を変えない。882行のうち828行がmet、**54行（6.1%）が`not_met_needs_investigation`** である。`undefined`はない。

| ID | H4行／全行 | 該当条件 |
| --- | --- | --- |
| V-SR-2 | 26／238 | 9／9 |
| V-VID-1 | 21／238 | 9／9 |
| V-ADP-3 | 4／108 | 2／4 |
| V-GRAD-2 | 2／56 | 1／8 |
| V-GRAD-4 | 1／238 | 1／9 |
| V-GRAD-3 | 0／4 | 0／2 |

- **比の分布：** 1.5〜2が44行、2〜3が9行、3以上が1行。最小1.51、中央値1.75、最大3.77。
- **単位：** `encoder_stage1` 32行、`decoder_FP3` 7行、`context_tokenizer` 5行、`whole` 5行（すべてV-SR-2のQ）、`decoder_FP2` 3行、`context_block` 1行、`context_fusion` 1行。
- **絶対値：** H4行の`across_max`の最大は5.93e-4でH1の上限1e-3を下回り、その条件のG-P閾値に対しては最大0.46倍である。比が最大の行は、`across_max` 2.90e-5、`within_max` 7.71e-6である。
- **旧runとの比較：** V-VID-1・V-SR-2の全条件に出て`encoder_stage1`が多い点は、統合仕様に記載の旧run（比1.51〜2.49）と同じである。旧runの範囲を超えた行は3つある（`V-VID-1:C2-1` R `decoder_FP3` 3.77、`V-VID-1:C2-3` R `decoder_FP3` 2.77、`V-SR-2:C2-1` Q `encoder_stage1` 2.62）。
- **原因：未確定である。** 今回のrunには原因を切り分ける測定が含まれない。本番標本はRが5、Qが3である。

全54行の一覧を示す（経路、単位、比）。同じ内容が`summary.json`の`review_required.h4`にあり、本番の標本数も記載されている。

| 条件 | H4 |
| --- | --- |
| `V-ADP-3:C1-4` | Q context_tokenizer 1.67、R context_tokenizer 1.51 |
| `V-ADP-3:C2-4` | Q decoder_FP3 2.24、Q context_tokenizer 1.55 |
| `V-GRAD-2:C2-3` | Q context_block 1.64、Q context_tokenizer 1.64 |
| `V-GRAD-4:C2-4` | Q decoder_FP3 2.47 |
| `V-SR-2:C0` | R encoder_stage1 2.26、Q encoder_stage1 2.09、Q whole 1.55 |
| `V-SR-2:C1-1` | Q encoder_stage1 1.87、R encoder_stage1 1.85 |
| `V-SR-2:C1-2` | Q encoder_stage1 2.01、R encoder_stage1 1.75 |
| `V-SR-2:C1-3` | Q context_tokenizer 2.22、Q encoder_stage1 1.95、R encoder_stage1 1.81、Q context_fusion 1.75、Q whole 1.59、Q decoder_FP2 1.53 |
| `V-SR-2:C1-4` | Q decoder_FP3 1.82、Q encoder_stage1 1.81、R encoder_stage1 1.64 |
| `V-SR-2:C2-1` | Q encoder_stage1 2.62、Q whole 1.74、R encoder_stage1 1.66 |
| `V-SR-2:C2-2` | Q encoder_stage1 1.65 |
| `V-SR-2:C2-3` | Q encoder_stage1 2.18、R encoder_stage1 1.65、Q whole 1.52 |
| `V-SR-2:C2-4` | Q encoder_stage1 1.99、R encoder_stage1 1.62、Q whole 1.52 |
| `V-VID-1:C0` | R encoder_stage1 1.66、Q encoder_stage1 1.66 |
| `V-VID-1:C1-1` | Q decoder_FP2 1.51 |
| `V-VID-1:C1-2` | Q encoder_stage1 1.64、R encoder_stage1 1.63 |
| `V-VID-1:C1-3` | Q encoder_stage1 1.80、R encoder_stage1 1.79、Q decoder_FP3 1.72 |
| `V-VID-1:C1-4` | R encoder_stage1 1.72、Q encoder_stage1 1.64 |
| `V-VID-1:C2-1` | R decoder_FP3 3.77、R decoder_FP2 1.75、R encoder_stage1 1.65 |
| `V-VID-1:C2-2` | R encoder_stage1 1.98、Q encoder_stage1 1.81 |
| `V-VID-1:C2-3` | R decoder_FP3 2.77、Q encoder_stage1 1.81、R encoder_stage1 1.65 |
| `V-VID-1:C2-4` | Q encoder_stage1 1.95、Q decoder_FP3 1.93、R encoder_stage1 1.90 |

### 154.7 G以外のcase（81件）とV-CAP

G以外の81件はすべてpassである。

| 項目 | 結果（9条件の範囲） |
| --- | --- |
| V-CAP-1 実効余裕 | 23.55〜28.29 GB（必要な余裕`m_safe`は3.37 GB）。全条件`C`=pass |
| V-CAP-1 `peak_reserved_max` | 4.30〜9.02 GB（総容量33.67 GB） |
| V-CAP-1 `non_allocator_used_max` | 1.08〜1.10 GB |
| V-CAP-2（記録のみ） | 2.75〜2.79秒／window。合成Lの値で、実データの時間ではない |

### 154.8 初回V2との差

| 初回V2 → 今回 | 件数 |
| --- | --- |
| pass → pass | 107（G以外81、G 26） |
| inconclusive → pass | 15（V-VID-1 9、V-GRAD-2 2、V-GRAD-3 2、V-ADP-3 1、V-GRAD-4 1） |

15件は、J1〜J8で採用した新しい比較規則（G-R・G-P）のもとで新しいrunを測定した結果である。**旧runの記録を読み替えたものではない。** 旧15 inconclusive、旧run V-GRAD-2不成立、旧S3のW2不成立はそのまま維持する。

### 154.9 実装チャットの確認方法と限界

実装チャットは、保存された記録を読み取り、標準ライブラリだけの解析scriptで次を確認した。**実装の判定コードは再実行していない。** `recheck_summary`はlauncherの中で動いた結果を確認しただけで、この再計算は実装と独立に書いたものである。テストやGPU処理の実行もしていない。

- G-Pの閾値（`max(1e-3, 10×noise)`）、noiseの最大、`d_p2`、H1の判定、W2のlimit・状態・H4の印を保存値から再計算し、すべて記録と一致した。
- R・Pの`expected`・`family`・`snap`・`content`・fixture manifestのhashの一致、参照manifestの一致、負例のG-P閾値と`met`の一致を確認し、不一致はなかった。
- `invocations`の行範囲と順序、`passes`の合計を確認した。

このrunが示さないことを挙げる。

- **合成入力に限る。** 実データ、実artifact、private、正式学習の経路は通っていない。G測定の入力は小さく（例：20000、17000、14000点）、V-CAPとは規模が違う。
- **H1・H4は代表性の確認である。** 参照経路が本番経路をどこまで代表するかを見るものであり、本番経路の数値の正しさまでは保証しない（統合仕様の留保）。
- **負例は定義した注入に対する識別力である。** あらゆる誤りを検出できることを示さない。
- **GPU専有の根拠は実行開始時の事前記録だけである。** 実行中の他processは監視していない。`non_allocator_used_max`（約1.1 GB）が事前記録（421 MiB）より大きい理由の内訳は、記録からは分からない。
- 反復は今回の1 runだけであり、runを超えた再現性は示していない。

### 154.10 判断の依頼

1. 本run（V2全122件）の受入の可否を判断してほしい。
2. **H4の54行を明示的に確認し、扱いを決めてほしい（J4）。** 特に、原因が未確定のままS19-4e-3を受け入れてよいか、旧runの範囲を超えた3行と`whole`の5行（V-SR-2のQ）を追加で調べるかを判断してほしい。
3. V-GRAD-3（7.03e-8、要確認の線の約0.70倍）と、`V-GRAD-2:C1-1`・`C2-1`のnoiseが厳密に0である点について、追加の確認が要るかを判断してほしい。

実装チャットの所見を述べる。今回の記録には、閾値・期待値の変更や再実行を要する事項はない。H4の絶対値はH1の上限とG-Pの閾値を下回るが、それは原因の説明にはならないので、採否は管理側に委ねる。

本節は、S19-4e-3の完了、V2合格、4e-4移行、実artifact・privateの読取り、正式学習を意味しない。旧run、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。追加のrunや再実行はしていない。

## 155. 管理回答：V2結果の監査、H4の確認とS19-4e-3受入（2026-11-06 JST）

### 155.1 結論

§154、実行ログ、run `20261105T141026Z`の9記録ファイルを確認した。**V2全122件の結果を受け入れ、統合仕様B3の段階6としてS19-4e-3の完了を承認する。** 今回の受入を妨げる記録不整合・修正必須事項は確認されなかった。

J4のH4 54行は本節で明示的に確認し、原因未確定という留保を残したうえで受け入れる。追加診断や反復runを今回の完了条件にしない。これはW2成立や本番経路の数学的な正しさの証明ではなく、採用済み規則に基づく合成検証の受入である。4e-4の実行、実artifact／private読取り、正式学習は別承認とする。

### 155.2 独立に照合した内容

管理側は標準ライブラリで保存JSONを読み取り、hash・件数・保存数値の関係を照合した。実装の判定関数、CPUテスト、GPU測定の再実行はしていない。

| 項目 | 確認結果 |
| --- | --- |
| ファイル・source | runの9ファイルとログのSHA-256が§154.1と一致。V2全122行とG全93行のsourceは同一61ファイルで、現在のファイルとも全件一致 |
| V1 gate・自己検査 | gateは9 checksすべてtrue、V1 229件passを再集計した記録あり。自己検査128件、G自己検査276件の要約はpass・failed空 |
| V2の収集 | 122行・122種類のIDすべてpass。19 invocationすべてexit 0、行範囲が連続し期待ID列と一致。ログ末尾exit=0、Tracebackなし |
| Gの実行 | 93 targetすべてcompleted・valid=true、93 invocationすべてexit 0。論理pass合計1,214、各targetの予算と一致。全stage completed、設定変更なし、U2/U3のnot_accepted_opsなし |
| Gの記録照合 | summaryのG記録・invocation hashが実ファイルと一致。R/PのH1参照hash・本文digestと期待集合／family／state／content／fixtureが一致。保存本文digest、R1/Q1のtensor hashとの対応、FIX参照も整合 |
| Gの数値 | G-R全41条件pass。G-Pのnoise・閾値・D_P2を保存値から計算し一致。H1各行の判定も一致し、最大6.48165e-4で上限1e-3以内 |
| 負例 | 必須410件すべてdetected、参考16件はdetected 14・missed 2、適用外8件。保持検査28件すべてpass |
| H4 | W2全882行のlimit・比・状態・H4印を保存値から照合。H4は54行・22条件で、summaryの一覧とcase・経路・単位・比・標本数がすべて一致。他の要確認一覧は空 |

G以外81件のpassも確認した。V-CAPは合成最大Lに対する容量・時間の記録として扱い、実データでの時間や実運用のGPU専有保証へ一般化しない。GPU事前記録はcompute processなしを示すが、実行中の他process監視ではないという§154.9の留保を維持する。

### 155.3 H4の判断（§154.10-2、J4）

**54行は確認済みとし、今回追加調査を要求しない。** 判断理由は、事前採用したJ4がW2を自動合否gateにせず管理確認事項とすること、今回H1・G-R・G-P正常比較・必須負例がいずれも成立していること、H4を隠さず記録と結び付けて評価できることである。

特に次を確認した。

- 旧runの記載範囲2.49を超える3行は、V-VID-1:C2-1のR／decoder_FP3（3.76558）、同C2-3（2.77311）、V-SR-2:C2-1のQ／encoder_stage1（2.62295）。旧runの最大値は新しい拒否閾値ではない。最大比の行はacross約2.90e-5、within約7.71e-6で、比の増大と絶対差を区別する。
- wholeの5行はV-SR-2のQ、C0・C1-3・C2-1・C2-3・C2-4で、比は約1.52〜1.74。局所群だけの現象ではない点を留保として残すが、各条件のH1・正常比較・負例・保持検査の成立を覆す証拠は今回の記録にはない。
- H4行のacross最大は5.93338e-4、同条件のG-P閾値に対する比の最大は0.45827。これらは受入の補助材料であり、H4の原因説明でも、H1やD_P2の代用判定でもない。各比較の相手・集約方法が異なることを維持する。

**原因は未確定のまま残す。** 標本数R=5・Q=3の今回の測定から、偶然変動が原因と断定したり、将来の入力・runでも同程度と保証したりしない。旧S3のW2不成立も解消済みには変更しない。将来H1の不成立、正常比較・必須負例の不成立、実経路の不具合など新たな阻害証拠が出たときは、該当結果を報告して再判断する。長期診断に移る場合は、既定の方針どおり目的・本題への復帰条件を固定した調査サブステップに分離する。

### 155.4 B_TOLの余裕とnoise=0の判断（§154.10-3）

- **V-GRAD-3**：channel最大6.94215e-8／7.032e-8程度はB_TOL=1e-6以内かつ要確認線1e-7以下である。厳密一致とは扱わず「許容差内の一致」とする。1e-7に対する余裕は約1.42倍で、十分大きな余裕やrun間安定性を証明したとは言わない。事前のJ5を満たしており、追加runを要求しない。
- **V-GRAD-2:C1-1・C2-1のnoise=0**：比較familyは8／20 parameterで空ではなく、正常比較はdefined・0、全parameterのR反復hashでは各52 parameterに差がある。familyと全parameterを混同しない。N1:0.001では約4.49e-4／4.19e-4の差が記録され、N1:0.01では約2.90e-3／4.73e-3で必須検出が成立している。したがって、この記録から比較が無効・空と判断する根拠はない。厳密に0となる原因までは確定しないが、追加調査は受入条件にしない。
- N1:0.001のmissed 2件は事前に参考扱いへ確定した範囲であり、今回の結果を見て除外したものではない。必須条件を変更せず受け入れる。

### 155.5 次の作業と承認境界

S19-4e-3を完了として現行管理状態へ同期し、**次はS19-4e-4の範囲・検証計画・実行前条件を提出する**。今回の受入だけで4e-4の実装・実行やデータ読取りを開始しない。追加GPU run・閾値変更は要求しない。

今回の新runの合格と、旧15 inconclusive・旧runのV-GRAD-2不成立・旧S3のW2不成立・D案全体未成立を区別する。旧結果を再分類しない。実データでの性能改善、実artifact／private経路、正式学習は未検証・未承認であり、internal_test封印を維持する。

文書上の補足：§154.2の14:10〜15:33はrun IDのUTC基準として読む場合、JSTでは2026-11-05 23:10〜2026-11-06 00:33に相当する。タイムゾーンのない時刻をJST実行時刻と誤読しないよう、以後の集約では基準を明記する。

## 156. S19-4e-4の計画の提出（2026-11-06 JST）

§155.5に基づき、[S19-4e-4計画](stage5_s5_19_4e_4_plan.md)（版1）を提出する。**計画の提出のみで、実装、実データの読取り、検証の実行はしていない。** コードは変更していない。実装チャットが確認したのは文書とコードで、初期artifact、S5-18 checkpoint、H5、期待値ファイルは読んでいない。

### 156.1 範囲

V3の検証script（V-KEY-2の実artifact、V-INF-2＝R-4）、読取り専用の`input_check`、学習CLIの`--input_check_record`である（§42.1）。43 IDと閾値は変えない。

### 156.2 計画で最も重要な点

**接続を実装すると、受入済みのV1・V2 runはgateを通らなくなる。** `train_stage5_s5_19.py`・`.sh`と`s5_19_v1_fixtures.py`はV1・V2のsource記録に含まれ、V-SR-2とG経路のFIXは`cli.main`を実際に通る。これは結果を理由とする再実行ではなく、コード変更に伴う再確認である（実施計画§3「修正があれば影響する前段検証も再確認」）。§155の「追加GPU runを要求しない」はH4等の判断についての記載と理解している。この理解でよいか確認してほしい。

推奨する順序は、4e-4・4e-5の実装を固めてから、S19-5（V0）→S19-6（V1とA-CMP）→S19-7（V2）→S19-8（`input_check`とV3）である。

### 156.3 実データの読取りの段階

| 段階 | 内容 | 読むもの |
| --- | --- | --- |
| E1 | V-KEY-2 | 初期artifact |
| E2 | R-4の動画の選定 | validation 18動画の`frame_order`のみ |
| E3 | V-INF-2 | 選定した3動画のH5、S5-18 checkpoint 1件 |
| E4 | `input_check` | 162件（規則の検査はheredocが開くdataset、内容hashはファイル全体） |

### 156.4 既存の照合規則について見つけた点

- heredocの失敗文にはH5のpathが含まれ、QC集計は成否にかかわらず共有しない方針である。子processの出力はすべて領域Aへ送り、共有側には固定コードだけを出す。
- 期待値ファイルの`bound_to`は読まれるだけで照合されない。同じ規則の範囲外なので追加せず、記録だけする。
- 期待値ファイルのSHA-256を固定した記録は、文書の検索の範囲では見つからなかった（K3）。

### 156.5 判断の依頼

| ID | 事項 | 推奨 |
| --- | --- | --- |
| K1 | 順序 | A：実装を固めてからV0→V1→V2→V3 |
| K2 | 照合規則 | A：`train_stage5.sh`のheredocをhash固定で実行（移植しない） |
| K3 | 期待値ファイルの固定 | 初回の`input_check`でhashを記録し、以後固定。再生成しない |
| K4 | V-INF-2の旧経路 | `predict_h5`と`predict_frame_windows`の両方 |
| K5 | R-4の重み | S5-18 arm Aの固定epoch 20 |
| K6 | V-KEY-2のpreset | 全9条件 |
| K7 | 共有する値 | 3役割のM、ΣMは共有。動画別の点数は共有しない |

あわせて、次の3点を確認してほしい（計画§11）。

1. 現行のV1・V2 runをS19-6・S19-7の完了と扱わないという理解でよいか。
2. 合成データのCPU検査を43 IDと別に管理し、catalogを変えない方針でよいか。
3. E1〜E3を1回の承認で順に実行し、E4を別の承認とする案でよいか。

### 156.6 未確定の事項

- E4の上限120分は仮の値である。全H5の合計サイズを実装チャットは把握していないので、実行前にユーザーが確認する。
- S5-18 checkpointのkey形式、実artifactのkey集合、`weights_only=True`での読込みの可否は実機で初めて分かる。不一致は読込み側を緩めず、停止して報告する。
- CPU stubではV-INF-2の実数値を確かめられない。

本節はS19-4e-4の実装の開始、実データの読取り、V3の実行、正式学習を意味しない。旧run、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、H4の原因未確定の留保、internal_testの封印を維持する。

## 157. 管理回答：4e-4計画監査とK1〜K7への回答（2026-11-06 JST）

### 157.1 結論と監査範囲

§156、[4e-4計画版1](stage5_s5_19_4e_4_plan.md)、Policy §7.5.5、統合仕様、既存のteacher heredoc、S5-19 CLIの入力確認・attempt経路、S5-18 provenance照合、V2の記録再検査を確認した。実artifact・checkpoint・H5・期待値ファイルは読んでいない。

**計画の基本方針は妥当。K1・K2・K4〜K7の推奨を採用し、K3は検査前の対象固定を加えて採用する。§157.3の必須補足を計画へ反映した後、4e-4の実装・合成case作成・構文／静的確認への着手を承認する。** 本回答どおりの反映だけなら、計画承認のための再提出は不要。異なる方式を選ぶ場合は相違を報告する。CPU検査の実行は計画§9どおりコード監査後とし、実データ読取り・V3実行は今回承認しない。

### 157.2 K1〜K7への回答

| ID | 判断 | 採用条件・理由 |
| --- | --- | --- |
| K1 | **Aを採用** | 4e-4・4e-5の実装を固め、V0→V1／A-CMP／回帰→V2→input_check／V3へ進む。CLIとfixtureの変更は実際のV2経路に影響するため、最終sourceで前段を再確認する。§155の追加run不要は当時のH4等を理由とする反復を要求しない判断であり、後続コード変更後の検証を免除しない。旧runの受入は当時のsourceに対して維持する。「再実行は1回で済む」は予定であり、不具合やsource変更があれば再判断する |
| K2 | **Aを採用** | 既存heredocを複製・改変せずhash固定で実行する。対象blockは一意に抽出し、欠落・複数候補・hash不一致は実行前に拒否。引数の順序と値、162件の固定list、期待値ファイル必須、EMIT禁止を固定する。環境変数で生成モードや期待値を差し替えない。既存shell全体を実行して学習へ流さない |
| K3 | **修正して採用** | 初回に既存期待値ファイルのhashを取得することは可。ただし、それは観測値であってS5-18当時の同一性の証明ではない。E4の検査前に対象の所在・既存用途・hashを確認し、今回の固定値として明示的に受け入れてから検査する。過去の独立したhashがあれば照合し、不一致は停止。過去hashがなければ、その限界を記録して既存ファイルを今後の基準として固定する。成功した検査結果から期待値を採用・再生成しない。以後のinput_check・CLIも同じ固定値を要求する |
| K4 | **両旧経路を採用** | 新`predict_split(C0)`、旧`predict_h5`、旧`predict_frame_windows`の3経路を同じ重み・入力条件で各動画1回ずつ実行する。比較対象・元point対応・window・票数を揃え、L-cはneeds_reviewのまま。GTは既存loaderが読む範囲に限定し、選定・合否・共有に使わない |
| K5 | **arm A固定epoch 20を採用** | bestや今回のparity結果で選ばない固定値として妥当。S5-18の`checkpoint_entry`／`verify_checkpoint`にはepochの一意性・file_name・SHA-256の照合があるため、その契約を使用する。実行前にcheckpointとprovenanceのhash、epoch、configを固定し、3経路の読込みstate一致を要求する。parity専用であり、正式C0の初期化元にしない。形式不一致時は緩和せず停止 |
| K6 | **全9 presetを採用** | V-KEY-2の既存1 case内に9条件の結果を記録し、全条件の厳密読込み・pointnext state一致を合格条件とする。9件の新catalog IDを追加しない。固定artifact hashは省略形でなくPolicyの64桁を実装する |
| K7 | **採用** | min／median／maxの3役割のMとvalidation全体のΣMを共有可とする。動画別点数・全18動画のM一覧・identity・pathは共有しない。3役割を実動画へ対応させる選定記録は領域Aに置き、共有はその記録全体のhashに限る |

`bound_to`を既存heredocが照合しない点は確認した。今回これを新しいQC規則へ追加しない。ただし、期待値の正当性が確認済みという意味ではなく、K3の対象固定と現在のrole／入力集合の照合を別に実施する。`bound_to`の生値は領域Aだけに残す。

### 157.3 計画に反映する必須補足

**R1：V2 gateをG記録込みで定義する（計画§6.1・§8）。**

V1と同じ`vc.summarize()`だけでは、V2のG記録とcaseの対応を検証できない。V2 gateは通常の再集計に加えて、`g_records.jsonl`・`g_invocations.jsonl`から既存の`recheck_summary`相当の照合を行う。記録hash、G証拠、case、review_requiredの対応と現行sourceを確認し、欠落・改変・source不一致は実データ読取り前に拒否する。H4が空であることは要求しない。指定runの管理側受入を実行承認に結び付ける。G記録だけの改変・欠落、caseとの食違い、review一覧の食違いも合成gate検査に加える。

**R2：検査した入力とfingerprintを結び付ける（計画§4・§5・§8）。**

heredoc検査後に初めて内容hashを計算するだけでは、検査中に入力が変更された場合に未検査の内容へpassを結び付け得る。検査前後で対象集合・内容hashが同じことを確認する方式、または検査とhashが同じ不変snapshotを読む方式を明記する。前後hash方式でも完全な並行変更検出を保証するものではないため、実行中は入力を更新しない前提を残す。追加I/OはE4の予算へ含め、検査途中の変更を拒否する合成caseを設ける。

正式入口では、既存`_inputs`の封印・role確認後、Dataset読取りより前に検証する。記録のschema／passだけでなく、固定期待値hash、規則hash、manifest／role集合、162件の重複なしの集合とfingerprintを確認する。新規・再開始・resume、および`finalize_only`の扱いを明記し、過去attemptとの比較対象も固定する。正当に検査を再実施した際の記録hash変更と入力内容変更を区別する。入口確認後の入力変更という既存の留保は維持し、epochごとの再検査は追加しない。

**R3：共有用出力を列挙し、V3にも適用する（計画§4.2・§6・§7・§8）。**

§4.2の「上記のhash」は曖昧なので、共有可はscript／規則／承認対象artifact等のhashと、入力集合・検査記録・選定記録の全体digestであることを明記する。動画ごとの内容hash・identity hashの一覧は領域Aだけとする。匿名hashであっても動画ごとの対応表を共有しない。

V3は既存harnessのsource／runtime／fixture_content／例外文字列を無条件に転載しない。共有schemaを許可項目の列挙で構成し、metadata key名も任意の文字列をそのまま共有しない。子processのstdout・stderr、timeout、OOM、起動失敗を含めて領域Aへ隔離し、端末には固定コードだけを出す。事後の`.h5`等の検索は補助検査であり、共有境界の実装の代用ではない。

**R4：実行前固定と上限の運用を明確にする（計画§6.2・§6.7・§10）。**

K3の既存期待値hash確認、K5のprovenance読取りも実データ実行前の限定した準備読取りであり、今回の文書監査を根拠に実装チャットが読まない。将来の実行承認で対象と出力を固定する。E2で選定したidentity／pinと選定記録hashをE3開始前に凍結し、E3側でも契約・封印・role・記録hashを再確認する。ΣM=87不一致は報告して停止し、期待値を自動更新しない。

walltime・出力上限は注意書きだけでなく、超過時に停止し固定errorを残す方法を設計する。E4の120分は確定上限ではなく仮置きであり、hash計算を含むI/O量を踏まえて実行承認時に固定する。時間超過・形式不一致等で後段へ進まず、再実行を自動化しない。

### 157.4 追加3事項への回答

1. **現行runをS19-6／S19-7完了としない理解でよい。** S19-4e-2／4e-3の受入証拠として保存し、4e-4／4e-5の変更を含む最終sourceで正式検証を行う。過去の受入を取り消すものではない。
2. **CPU合成検査は43 IDと別管理、catalog不変でよい。** 追加自己検査の一覧・結果を記録し、V1／V2／V3の代用にしない。source集合には新モジュールと実際の検査依存を含め、規則抽出元のhashも記録する。
3. **将来E1〜E3を一括承認し、E4を別承認にする運用案を採用する。** ただし一括承認時にartifact・checkpoint／provenance・コード・読取り範囲・上限を固定済みとする。E2の機械的選定と凍結をE3へのgateとし、失敗なら停止する。E3のcheckpoint固定が未了なら、一括承認を出さず準備範囲を先に確定する。今回は将来の承認単位の合意であり、E1〜E4の実行許可ではない。

### 157.5 次の依頼と境界

実装チャットは本回答を計画の現行仕様へ反映し、版・最終更新日・状態を更新する。反映後は、計画§3に限定した4e-4実装と§8の合成case作成、構文／静的確認に進んでよい。対応表・変更ファイル・未確定事項を報告し、CPU検査前にコード監査を受ける。4e-5は別の計画・承認とする。

今回、テスト・GPU・実artifact・checkpoint・H5・期待値ファイルの読取りは実行していない。旧run、H4原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体未成立とinternal_test封印を維持する。

## 158. §157の4e-4計画への反映（2026-11-06 JST）

[4e-4計画](stage5_s5_19_4e_4_plan.md)を版2に更新した。今回の作業は文書の更新と、コードを読んだ確認だけである。コードの変更、テスト、GPU、実artifact・checkpoint・H5・期待値ファイルの読取りは行っていない。

### 158.1 対応表

| §157 | 反映内容 | 計画 |
| --- | --- | --- |
| K1 | 順序を維持し、旧runの扱いと「各1回は予定」を明記 | §9 |
| K2 | 一意の抽出、引数20個、固定list、期待値必須、第19引数は空、環境変数の許可制、`train_stage5.sh`全体を実行しない | §4.1 |
| K3 | 検査前の固定（手順2）、観測値は同一性の証明にしない、過去hashの照合、限界の記録 | §4、§10.1 |
| K4 | 3経路を同じ重み・同じ入力条件で各1回、L-cは`needs_review`のまま | §6.5 |
| K5 | `checkpoint_entry`・`verify_checkpoint`の使用、実行前の固定、形式不一致で停止 | §6.5、§10.1 |
| K6 | 既存の1 case内に9条件を記録、64桁の固定hash | §6.3 |
| K7 | 3役割のMとΣMのみ。全18動画のMと対応表は領域A | §6.4 |
| `bound_to` | 規則に追加しない。生値は領域Aだけ | §2、§4.2 |
| R1 | V2 gateに`recheck_summary`、`g_evidence`、`review_required`の照合を追加。H4は空を要求しない。受入runを固定 | §6.1、§8 |
| R2 | 検査前後のhash、検査中の変更を拒否、入口の確認A・B、4 modeの扱い、記録hashとfingerprintの区別 | §4、§5、§8 |
| R3 | 共有項目の列挙、動画ごとのhashを共有しない、V3の許可項目、metadata key名の許可名簿、子processの隔離 | §4.2、§6.3、§7、§8 |
| R4 | 準備読取りP1・P2、E2の凍結とE3の再確認、ΣM不一致で停止、上限の強制方法、E4の仮置き | §6.2、§6.4、§6.7、§10 |
| §157.4 | 追加3事項を反映 | §9、§8、§6.2、§11 |

### 158.2 §157から補った設計

§157が方式を実装側に委ねた点、または明示していない点である。異なる判断が必要なら、実装の前後を問わず指摘してほしい。

| 事項 | 採用した案 | 理由 |
| --- | --- | --- |
| 検査と内容の結び付け | 前後hash方式。全ファイルを2回読む | 不変snapshotは162件の複製が要り、検査と学習でpathが変わる |
| 固定値の置き場所 | 新しい`checks/real_h5/s5_19_real_pins.json`。V1・V2のsourceに含めない | 固定値が決まるのはV1・V2の後である。コードの定数にすると、記入によって受入済みのV1・V2がgateを通らなくなる |
| `finalize_only` | 確認A・Bを他のmodeと同じく課す | H5は読まないが、`run_complete`を変更された入力に結び付けないため。再計算の費用がかかる |
| 過去のattemptとの比較 | 同じrunの全`attempt_start`の値を比較し、値がなければ停止 | 比較対象を1つに固定する |
| 上限の強制 | 親processがprocess groupと`RLIMIT_FSIZE`で監視し、共有側へは親だけが書く | 共有境界と上限を同じ場所で守れる |

### 158.3 コード確認で分かった点

- `train_stage5.sh`には`<<'PY'`が2つある（32行、401行）。teacher規則の開始行は`"${PREFLIGHT_PRIVATE_LOG}" <<'PY'`で特定する。
- `s5_19_real_pins.json`への記入でgit revisionは変わるが、V1・V2のsource hashは変わらない。

### 158.4 未確定の事項

| 事項 | 確定の時点 |
| --- | --- |
| E4の上限（120分は仮置き） | E4の実行承認時。全H5を2回読むので、仮の値では足りない可能性がある |
| 実artifactのmetadata key名の許可名簿 | 実装時に読込み側の既知の項目で定める。名簿外の名前は件数だけを共有する |
| 過去の独立した期待値hashの有無、S5-18 checkpointのkey形式 | P1・P2、E3 |
| CLIの再計算の実測時間（attemptごとに全162件） | E4の実測後。費用が大きければ代替を別途判断する |

### 158.5 次の作業と境界

計画の承認条件を満たしたので、次は計画§3の4e-4実装と§8の合成case作成、構文・静的確認である。完了後に対応表、変更ファイル、未確定事項を報告し、CPU検査の前にコード監査を受ける。4e-5は別の計画・承認とする。

旧run、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 159. 管理回答：4e-4計画版2の再監査（2026-11-06 JST）

### 159.1 結論

§158と[4e-4計画版2](stage5_s5_19_4e_4_plan.md)を、§157の回答、既存CLI、teacher heredoc、V2記録再検査・共通schemaと照合した。

**K1〜K7およびR1〜R4の主要な要求は反映されており、計画を受け入れる。§159.3の文言・実装条件を同期し、既に承認された4e-4の実装・合成case作成・構文／静的確認へ進んでよい。** 補足は方式の再選定を要求するものではなく、反映だけのために計画再監査を待つ必要はない。実装後のコード監査は必要である。

### 159.2 反映と追加設計の判断

| 対象 | 確認・判断 |
| --- | --- |
| K1〜K7 | 最終sourceでの再確認、heredoc一意抽出と固定引数、期待値の検査前固定、3推論経路、arm A固定epoch 20、全9 presetを既存1 case内で確認、Mの限定共有を確認。§157の判断と整合する |
| R1 | V2 gateに通常再集計、G記録・caseの再照合、review_requiredの照合、受入runの固定を明記。not_startedを拒否し、H4の存在自体は拒否しない点も妥当 |
| R2 | 前後hashと対象集合の照合、変更時の停止、CLI確認A・B、4 modeの確認、再実施による記録hash変更と入力変更の区別を反映。前後hash方式は採用可で、並行変更の限界と更新禁止の前提を維持する |
| R3 | 共有項目の列挙、動画別hash非共有、metadata名の許可名簿、子の出力隔離、失敗時の固定コードを反映。既存fixture_contentや例外の無条件転載を禁止する設計を確認 |
| R4 | P1/P2の別承認、E2の凍結とE3の再確認、上限超過で停止する方式、E4予算の未確定を反映。準備読取りを今回の許可へ含めていない |
| 専用pinsファイル | **採用可。** 固定値の確定でV1/V2を再度無効化する循環を避けられる。V1/V2の合成経路が読まず、読取り・検証コード自体はsource対象であることが条件。V3・input_check・正式入口では承認された固定値を検証し、使用したpinsのhashを記録する。閾値・判定コードをこのファイルへ移してsource確認から外してはならない |
| finalize_only／全attempt照合 | **採用可。** finalize_onlyにもA/Bを課し、同一runの全attempt_startのfingerprintを比較する。値の欠落を黙って補わず停止する。旧合成fixtureには新契約に沿った値を与え、過去実runのeventを遡及改変しない |
| 親processによる上限・出力管理 | **方式として採用可。** process group停止、共有側の書込みを親へ限定する方針は妥当。上限の意味と終了処理は次項を実装条件とする |

### 159.3 同期する補足とコード監査で確認する点

1. **H5のbyte読取りとDataset読取りを区別する。** 計画§5の「attempt_startより前にH5が開かれない」は、確認Aで全162件をhashする設計と文字どおりには両立しない。正しい順序は、封印・role確認 → 確認Aに必要なファイルbyte読取り → 確認B → attempt_startであり、学習用Datasetの読取りはA/B通過後とする。hash計算をevent記録後へ移す意味ではない。`finalize_only`の「H5は読まない」も「学習用Datasetは読まないが、確認Aの全ファイルhash読取りは行う」と明記する。封印・role拒否時の検査では、`h5py.File`だけでなくhash用のファイルopenも呼ばれていないことを確認する。
2. **private出力上限の意味を正確にする。** `RLIMIT_FSIZE`は個々のファイルの上限であり、ディレクトリ合計の厳密な上限ではない。親の定期監視は検出まで一時的な超過があり得るため、「合計が1 byteも上限を超えない保証」とは記述しない。監視間隔、超過・SIGXFSZ等の分類、停止後の子process回収、後段not_run、固定errorを書ける予約領域を実装で定める。共有出力は合計サイズを見て書込み前に拒否する。
3. **共有schemaと既存harnessの必須欄を両立させる。** 計画§7の許可項目は業務上の共有値として妥当だが、既存`validate_record`が要求するschema、harness、harness_version、stage、verification_id等の固定メタデータも明示的に許可する。既存schemaを省略して収集不完全にしたり、共有検査のために共通validatorを緩めたりしない。可変値は引き続き列挙・型・値域で制限する。
4. **pinsの役割を維持する。** 未記入・不正型・未承認の差替えを自動補完しない。V3/input_checkが自分で観測した値をpinsへ書いて通す経路を持たせない。承認時のpins全体のhashも記録し、以後の変更は承認記録と照合する。検査の正当な再実施でinput_check記録hashだけが変わった場合を許容する既定の方針は変えない。

これらは承認済み範囲を実装可能な形へ明確化する補足である。追加のGPU診断や実データ確認を要求するものではない。

### 159.4 次の提出と承認境界

計画を上記と同期し、実装・合成case作成を進める。次は対応表、変更ファイル、実装上の追加判断、未確定事項を報告し、CPU検査前にコード監査を受ける。P1/P2の準備読取り、E1〜E4、GPU実行、正式学習は今回も未承認。4e-5は別計画とする。

本監査は文書・コードの読取りのみで、テスト・実artifact・checkpoint・H5・期待値ファイルの読取りは行っていない。4e-3の受入、H4原因未確定の留保、旧run・旧15 inconclusive・旧S3のW2不成立・D案全体未成立、internal_test封印を維持する。

## 160. S19-4e-4の実装の提出（2026-11-06 JST）

計画§3の実装と§8の合成caseを作成し、[計画](stage5_s5_19_4e_4_plan.md)を版4に更新した。**行った確認は`py_compile`、`bash -n`、JSON構文、未使用import・未定義名の簡易検査だけである。合成caseも実行しておらず、動作は未確認である。** テスト、GPU、実artifact、checkpoint、H5、期待値ファイル、provenanceは読んでいない。CPU検査の前にコード監査を依頼する。

### 160.1 §157・§159との対応

| 要求 | 実装 | 合成case（接頭辞） |
| --- | --- | --- |
| K2 heredoc | `input_check.py`の`extract_teacher_rules`（開始行で一意に抽出、固定SHA-256 `2ad21b23…fbe0`）、`check_stage5_s5_19_inputs.py`の`run_rules`（`python -`にstdinで渡す、`train_stage5.sh`と同じ形）、引数20個、第19引数は空、既定値18項目を`train_stage5.sh`と照合 | `exec:` `rules:` |
| K3 期待値 | `s5_19_real_pins.json`の承認済みの値と検査前に照合。観測値を書く経路はない | `exec:` `pins:` |
| K4・K5 V-INF-2 | `compare_one_video`（3経路各1回）、`load_s5_18_checkpoint`（pins、`verify_checkpoint`、`verify_run_contract`をtorch.loadの前に）、3経路のstate hash一致 | `e3:` |
| K6 V-KEY-2 | `stage_e1`。9条件を1 caseに記録。64桁の固定hash | `e1:` |
| K7 共有値 | E2の共有は3役割のM、ΣM、記録全体のhashのみ | `e2:` `parent:` |
| R1 V2 gate | `gate_v2`（再集計、`recheck_summary`、`g_evidence`、`review_required`、`not_started`の拒否）、`gate_pins`（受入runの固定）。H4の行では拒否しない | `gate_v2:` `parent:` |
| R2 入力の結び付け | 検査の前後でhash（手順4・6）、変更で`input_changed_during_check`。CLIの確認A（`verify_entry`）、確認B（`verify_history`）、4 mode | `during:` `entry:` `history:` `cli:` |
| R3 共有境界 | `SharedWriter`（親だけが書く、許可項目の列挙、自由文のvalidatorなし）、V3の行・gate・選定・要約のschema | `shared:` `leak:` `parent:` |
| R4 上限 | `run_child`（walltime、`RLIMIT_FSIZE`、合計の監視、group停止と回収）、E2の凍結とE3の再確認、ΣM不一致で停止 | `limit:` `guard:` `e2:` `e3:` |
| §159.3-1 順序 | `_inputs` → 確認A → 確認B（resumeのみ）→ Dataset → `attempt_start`。封印・role拒否で`h5py.File`もhash用openも呼ばない（audit hookで確認） | `order:` `cli:order_*` |
| §159.3-2 上限の意味 | `s5_19_real_common.py`の冒頭に明記。監視は2秒間隔、SIGTERMの猶予10秒の後にSIGKILL、SIGXFSZ・EFBIGを分類、共有側に固定error用の4 KBを予約 | `limit:` `shared:` |
| §159.3-3 必須欄 | `RESULT_LINE`で`validate_record`の全欄を固定欄として許可。`vc`は変更していない | `parent:line_keeps_the_fixed_fields` |
| §159.3-4 pins | `load_pins`は読取り専用。未記入、不正な型、未承認、未知のkeyで停止。全体のhashを記録とeventに残す | `pins:` |

### 160.2 実装上の追加判断

指摘があれば変更する。

| 事項 | 判断 | 理由 |
| --- | --- | --- |
| `checks/real_h5/s5_19_real_common.py`の追加 | 計画§3にないファイルを1つ追加した | 上限と共有側の書込みを`input_check`とV3で共用するため |
| E4のwalltime | launcherの必須の環境変数`S5_19_E4_WALLTIME_MINUTES`で渡し、共有要約に記録する。既定値は持たない | 実行承認で固定する値で、pinsへは入れない。判定には関わらない |
| pinsの置き場所のkey | `v1`、`v2`、`teacher_expected`、`s5_18_checkpoint`、`status`、`approval_report_section` | `s5_19_real_pins.json`は`status: unapproved`、全値nullで作成した。この状態では実データ段階へ進めない |
| 共有出力の上限 | E1〜E3で1つのrunディレクトリなので、段階別ではなく合計1.2 MBとして強制する | 計画§6.7の値の和。私的出力は段階別のまま |
| V3の自己検査 | 親processが子として実行する（walltime 30分、ファイル上限200 MB） | 結果を親が直接判定でき、出力を領域Aへ隔離できる |
| metadata許可名簿 | `config`、`transfer` | artifactの作成script（`check_stage5_batchnorm_to_groupnorm_transfer.py`）の保存項目から定めた。実artifactの内容は未確認 |
| S5-18 configの照合項目 | backbone、norm、`dropout`、特徴量、正規化、window、`ignore_index`を、値と型の完全一致で照合 | 型の違いも形式不一致として停止する。緩めない |
| 確認Bの順序 | run identityの照合より前に行う | Datasetより前に置くため。identityが異なるrunでは`input_content_changed`が先に出る場合がある |
| 既存の非対応ファイル | `check_dummy_s5_19_v2_discrimination.py`は変更していない（`GpuRun`経由で新しいfixtureを使う）。`check_stage5_s5_18_parity.py`は参照のみ | 凍結の方針どおり |

### 160.3 変更ファイル

| 区分 | ファイル |
| --- | --- |
| 新規 | `stage5/s519/input_check.py`、`checks/real_h5/s5_19_real_common.py`、`checks/real_h5/s5_19_real_pins.json`、`checks/real_h5/check_stage5_s5_19_inputs.py`・`.sh`、`checks/real_h5/check_stage5_s5_19_v3.py`・`.sh`、`checks/dummy/check_dummy_s5_19_input_check.py`、`checks/dummy/check_dummy_s5_19_v3_selftest.py` |
| 変更 | `train_stage5_s5_19.py`・`.sh`、`stage5/s519/errors.py`（固定コード8件）、`checks/dummy/s5_19_v1_fixtures.py`、`s5_19_v2_fixtures.py`、`check_dummy_s5_19_v1.py`（`CODE_FILES`に`train_stage5.sh`） |
| 文書 | 計画（版4）、本報告書、管理書、`FILES.md` |

catalog、43 ID、閾値、V1・V2の期待caseと判定、`train_stage5.sh`、S5-18のlauncher、期待値ファイル、split関連ファイルは変更していない。**この変更でV1・V2のsourceが変わるので、現行のrun（`20261105T135745Z`、`20261105T141026Z`）はgateを通らなくなる。** 受入は当時のsourceに対して維持され、再実行はS19-6・S19-7で行う（K1）。

### 160.4 未実装と未確定の事項

| 事項 | 状態 |
| --- | --- |
| P1・P2の準備読取りのscript | **未実装。** 計画§3にないので作っていない。対象と出力を固定する承認の時点で作成する。E3の`load_s5_18_checkpoint`は照合の実装を含む |
| E4の上限 | 未確定（120分は仮置き）。全H5を2回読む |
| 実artifactのmetadata名、S5-18 checkpointのkey形式とconfigの型 | 実機で初めて分かる。不一致は停止して報告する |
| V-INF-2の実数値 | CPU stubでは確認できない。合成caseは流れと判定の確認である |
| 合成caseの動作 | 未実行。実行すると、テスト側の不備が見つかる可能性がある |
| CLIの再計算時間 | E4の実測後に評価する（§34.2） |
| 4e-5（A-CMP） | 別の計画・承認 |

### 160.5 次の依頼と境界

コード監査を依頼する。特に確認してほしい点は、(1) §160.2の判断、(2) `run_child`の分類と回収、(3) `gate_v2`の照合の網羅性、(4) 確認Aで読むのがファイルbyteだけであること、である。監査後にCPU検査のコマンドを提示する。

P1/P2の準備読取り、E1〜E4、GPU実行、正式学習はいずれも未承認で、実行していない。4e-3の受入、H4の原因未確定の留保、旧run、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 161. 管理回答：4e-4実装のコード監査（2026-11-06 JST）

### 161.1 結論と確認範囲

§160、計画版4、`input_check.py`、E4／V3のscript・launcher、`s5_19_real_common.py`、CLI・fixtureの差分、合成caseを確認した。

**修正必須事項が4件あるため、4e-4の受入とCPU検査の着手承認を保留する。** 承認済みの実装範囲内で修正・合成case追加・構文／静的確認を進め、対応表を提出して再監査を受ける。以下は静的に確認した経路であり、実行によって再現した結果ではない。

### 161.2 修正必須事項

#### E4-R1：E3の異常終了を最終判定へ反映する（高）

対象：`check_stage5_s5_19_v3.py`の`_run_stages()`（提出時813〜827行）。

E3の`ChildResult.code`が非nullでも、`result.cases`にその役割があれば保存されたstatusを採用し、子の異常終了を反映しない。`stage_e3()`は動画ごとに途中結果を書き、3件目の保存後にも最終outcome書出し・終了処理がある。この間にtimeout・出力上限超過・異常終了が起きると、3件のpassが残り、V3全体もpass・exit 0になり得る。

修正条件：測定済みの値を保持することと、段階が正常終了したことを分離する。`e3.code`が非nullなら必ず共有記録に固定コードを残し、最終判定を非passにする。catalogを増やす必要はないが、既存case／summaryの判定に反映し、全件passへ隠れない契約を定める。

合成case：3役割すべてのpass結果を保存済みの状態で、timeout、異常終了、出力上限超過を注入し、共有記録に原因が残りexit 0にならないことを確認する。正常終了の対照も維持する。

#### E4-R2：親が成功を確認した後にinput_check記録を確定する（高）

対象：`check_stage5_s5_19_inputs.py`の`execute()`（提出時257〜258行）、`supervise()`、`input_check.py`の`verify_entry()`。

子は親による終了状態・出力上限・共有schemaの確認より前に、CLIが受け付ける`status=pass`の記録を書き出す。その後に親がtimeout・出力超過・schema拒否等で失敗と判断しても、private側に残ったpass記録はCLIから利用できる。共有summaryがstoppedであることを、現在のCLIは確認していない。

修正条件：子の記録を暫定として扱い、親が必要な確認を通過した後に受入可能な記録を確定するか、親の正常完了を示す証拠をCLIで必須照合する。単なるファイル名変更や共有summaryの表示だけで済ませず、暫定／失敗runの記録を入口で拒否する。確定途中の失敗も未完了として扱い、既存ファイルは上書きしない。

合成case：子が記録を書いた後のtimeout、異常終了、出力上限超過、共有schema拒否について、残存記録を`verify_entry()`へ渡しても拒否することを確認する。正常確定した記録と、同じ入力で正当に再検査した新記録は許可する。

#### E4-R3：pinsを承認時のdigestと照合する（高）

対象：`input_check.py`の`load_pins()`・`verify_entry()`、E4／V3の親子間のpins引渡し。

現状はpinsファイル内の`status="approved"`と節番号を検査し、現在の全体hashを計算・記録しているが、§159.3-4で求めた承認時の全体hashとの照合がない。`verify_entry()`も記録内の`pins_sha256`と現在のpinsの一致を確認していない。V3では親のgateとE3が別々にpinsを読むため、途中でpinsが変更された場合に、承認・gateで確認した値と別の値を使用し得る。

修正条件：承認記録に固定されたpins全体digestを、現在のpins自身から導出しない方法で受け取り照合する。E4・V3・正式入口で使用するpinsをそのdigestに結び付け、記録との食違い・親子間の差替えを拒否する。V1/V2のsourceへ後決めの値を埋め込んで再検証の循環を作る必要はない。承認済みdigestの渡し方と更新手続きを明記し、自動補完・観測値の自動採用を禁止する。

合成case：status・節番号が正しくても未承認digestのpinsを拒否すること、input_check記録とのpins不一致、gate後のpins差替えを拒否することを確認する。input_check記録hashだけの正当な変更を許す既定の条件は維持する。

#### E4-R4：正常終了時にもwalltimeを照合する（中）

対象：`s5_19_real_common.py`の`run_child()`（提出時185〜203行）。

`process.wait(timeout=poll_seconds)`が正常終了すると直ちにloopを抜け、walltime判定を行わない。上限を超えた後、次のpoll期限までに子が正常終了した場合、成功扱いになる。出力合計は終了時にも確認しているが、walltimeには同等の確認がない。

修正条件：終了時にも経過時間を照合し、上限超過を`walltime_exceeded`として返す。可能なら待機時間を残り時間で制限する。監視・終了処理の猶予と、処理を成功と扱う時間予算を区別する。

合成case：上限を超えるがpoll間隔内に正常終了する子と、上限内に正常終了する子を用意する。前者を超過、後者を成功と分類する。既存の停止・SIGTERM無視・子process回収の検査も維持する。

### 161.3 §160.2の追加判断への回答

- 共通モジュールの追加は、親の出力制御と監視を重複実装しない構成として妥当。
- E4時間上限を必須指定・既定値なしとする方式は妥当。実行承認値との一致を実行手順で固定する。
- E1〜E3の共有出力を1ディレクトリの合計上限として管理する変更は採用可。段階別上限を個別に保証する表現は避け、使用単位・合計値を計画と実装で揃える。
- metadata名の許可名簿、S5-18 configの厳密照合、確認BをDatasetより前へ置く判断は妥当。実checkpointの形式が合わない場合は緩和せず報告する。
- V3自己検査を子processで隔離する方式、未承認pinsの雛形、凍結scriptを編集しない方針は妥当。ただし、pinsの承認確認はE4-R3の修正が必要。
- P1/P2の準備script未実装は未完了事項として残す。準備読取りの実行承認前に、具体的なscript／コマンドと対象・出力・上限をレビュー可能な状態にする。

### 161.4 確認結果と次の提出

関連Python 11ファイルの構文、3本のshellの`bash -n`、pins JSON構文、`git diff --check`は成功した。動作テスト、GPU、実artifact・checkpoint・H5・期待値・provenanceの読取りは実施していない。構文確認をCPU合成caseの成功とは扱わない。

E4-R1〜R4の対応表、修正コード、追加case、未確定事項を提出する。再監査まではCPU検査を開始しない。P1/P2・E1〜E4・GPU・正式学習は引き続き別承認。旧runの受入、H4原因未確定の留保、旧15 inconclusive・旧S3のW2不成立・D案全体未成立、internal_test封印を維持する。

## 162. E4-R1〜R4の修正の提出（2026-11-06 JST）

§161の4件を修正し、合成caseを追加した。[計画](stage5_s5_19_4e_4_plan.md)は版5である。**確認は`py_compile`、`bash -n`、未使用import・未定義名の簡易検査だけで、修正も合成caseも実行していない。** 実データは読んでいない。再監査を依頼する。

### 162.1 対応表

| 指摘 | 修正 | 追加した合成case |
| --- | --- | --- |
| **E4-R1** E3の異常終了 | `_run_stages`で測定値と段階の完了を分離した。`e3.code`が非nullなら、保存済みの結果がpassでも全caseをerrorとし、`reasons`に固定コードを加え、`values`は残す。`stage_e3`の途中結果に`completed: false`、最後の結果に`true`を入れ、code無しで`completed`が真でない終わり方も`child_failed`とする | `parent:saved_passes_*`：3役割のpassを保存した後のtimeout、異常終了、出力上限、exit 0で最終結果なし。原因が共有記録に残り、exit 0にならず、`values`が残ること。対照として正常終了 |
| **E4-R2** 記録の確定 | 子は`input_check_PROVISIONAL_DO_NOT_SHARE.json`（`status: provisional`）だけを書く。親は`prepare_final`（子の報告hash、schema、件数、pins）→`shared.prepare`（要約のschemaとサイズ）→`write_final_record`（一時ファイルと`os.link`で不可分、上書きなし）→要約の書込みの順に進む。要約を書けなければ確定記録を取り消す。`verify_entry`は`status: pass`と`finalized`を必須とする | `final:*`：子が記録を書いた後のtimeout、異常終了、出力上限、schema拒否、子の報告hashの不一致、検査中のpins差替えで、残った記録を入口が拒否すること。正常な確定、暫定記録の拒否、既存ファイル非上書き、確定の失敗、要約の失敗による取消し、同じ入力の再検査の許可。`entry:provisional_status`、`not_made_final`、`finalized_altered` |
| **E4-R3** pinsの承認digest | `load_pins`は、節を要求するとき`approved_sha256`を必須とし、ファイルから導出しない。各入口に必須の引数を追加した（`--approved_pins_sha256`）。launcherは未指定を拒否し、計算しない。`verify_entry`は記録の`pins_sha256`とも照合する。V3のE3と`input_check`の親は同じ値で読み直す | `pins:status_and_section_right_digest_not`、`digest_of_the_file_itself_is_not_implied`、`exec:unapproved_digest_runs_nothing`、`entry:other_pins`、`pins_file_replaced`、`pins_replaced_and_digest_approved_record_still_differs`、`cli:new_refused_with_another_digest`、`e3:pins_changed_after_the_approval`、`parent:pins_say_approved_but_another_digest`、`parent:pins_replaced_after_the_gate`、`final:pins_replaced_during_the_check`。記録hashだけの変更の許可は`final:a_repeated_check_*`、`cli:record_hash_changed_fingerprint_same` |
| **E4-R4** 終了時のwalltime | `run_child`は待機を残り時間で制限し、子の終了直後にも経過時間を照合する。walltimeは成功と扱う時間予算で、猶予と回収は含めないと明記した | `limit:ended_well_after_the_budget`、`ended_well_within_the_budget`（時計を差し替えて終了時の判定を確定的に確認）、`wait_bounded_by_the_time_left`、`in_time_success`。既存の停止、SIGTERM無視、回収のcaseは維持 |

既存の`parent:e3_partial_results_kept_after_oom`は、E4-R1の契約に合わせて期待値を変えた（OOMの前に保存した1件もerrorになり、値は残る）。

### 162.2 修正に伴う判断

| 事項 | 判断 | 理由 |
| --- | --- | --- |
| digestの渡し方 | 起動ごとの必須引数。更新の手順は計画§10.2に記載 | ファイルの外から受け取れる、最も単純な方法である。値を入れるのは承認後なので、V1・V2のsourceは変わらない |
| 正式入口の引数の追加 | `--approved_pins_sha256`を必須にした。合成fixtureは合成の値を渡す | §161が正式入口も対象としている |
| pinsの変更後 | 新しいdigestの承認と`input_check`の再実行を要する | 確定記録は作成時のpinsに結び付く。確認Bはfingerprintだけを比較するので、内容が同じなら既存runのresumeは妨げられない |
| 親の確定の証拠 | CLIは共有要約を読まず、確定記録の`status`と`finalized`を確認する | 入口の判定を記録1つで閉じる。JSONを手で編集する行為は防げず、それは防御の対象外とする |
| E3以外の段階 | E1、E2は結果を途中保存しないので、`code`が非nullなら結果を使わない既存の判定のままとした | E4-R1の経路はE3にしかない |
| 共有上限の値 | `SHARED_BYTES`を1,229 KBと明記し、計画の表から段階別の共有上限を除いた | §161.3 |

### 162.3 未確定の事項

§160.4から変更はない。P1・P2のscriptは未実装で、準備読取りの実行承認の前にレビューできる状態にする。E4の上限、実機のkey形式、V-INF-2の実数値、CLIの再計算時間は未確定である。合成caseが動作するかは、CPU検査で初めて分かる。

### 162.4 変更ファイル

`checks/real_h5/s5_19_real_common.py`、`check_stage5_s5_19_inputs.py`・`.sh`、`check_stage5_s5_19_v3.py`・`.sh`、`stage5/s519/input_check.py`、`train_stage5_s5_19.py`・`.sh`、`checks/dummy/s5_19_v1_fixtures.py`、`check_dummy_s5_19_input_check.py`、`check_dummy_s5_19_v3_selftest.py`、計画、本報告書、管理書、`FILES.md`。

再監査まではCPU検査を開始しない。P1/P2の準備読取り、E1〜E4、GPU実行、正式学習は未承認で、実行していない。旧runの受入、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 163. 管理回答：E4-R1〜R4の再監査（2026-11-06 JST）

### 163.1 結論と確認範囲

§162、計画版5、入力検査・V3・共通supervisor・正式CLI・launcher・fixture・追加合成caseを静的に確認した。**E4-R1・E4-R3・E4-R4は静的確認上解消。E4-R2の主要修正は確認したが、残件E4-R2aがあるため、4e-4のコード受入とCPU検査への着手承認は保留する。** 合成caseは追加済みであり、成功を実測したという判定ではない。

| 指摘 | 再監査結果 |
| --- | --- |
| E4-R1 | 保存済み3役割のpassがあっても、`e3.code`が非nullなら全caseをerrorとし、測定値と停止理由を残す。正常終了時にも`completed: true`を要求する。対応する異常終了・途中結果・正常対照caseを確認した |
| E4-R2 | 子の暫定記録、親のhash/schema/pins照合、共有要約の事前検証、確定記録の非上書き、要約書込み失敗時の取消し、入口での暫定記録拒否を確認した。ただし下記E4-R2aが残る |
| E4-R3 | 承認digestを外部引数で要求し、pins実体・確定記録・正式入口で照合する。launcherが現在ファイルから承認値を自動生成せず、親子に同じ指定値を渡す実装を確認した |
| E4-R4 | 待機を残り予算で制限し、正常終了直後にもwalltime超過を判定する。時計差替えによる終了時境界・待機上限のcaseを確認した |

### 163.2 残修正E4-R2a：確定後のcleanup例外

**重要度：高。** `checks/real_h5/check_stage5_s5_19_inputs.py`の`write_final_record`では、`os.link(temporary, target)`に成功した後、`finally`の`temporary.unlink(missing_ok=True)`が`OSError`を送出し得る。この場合は確定済みtargetが存在していても関数が戻らず、`supervise`の`final_path`は`None`のままとなる。親は`record_finalize_failed`（`FileExistsError`なら`record_exists`）として停止を記録するが、targetを取り消さない。残った記録には`status: pass`と`finalized`があり、他の検査条件が成立すれば正式CLIが受理する。

これは手編集・悪意ある差替えの想定ではなく、現行の例外処理で起こる確定状態と停止状態の不一致である。追加済み`final:writing_it_fails`は関数を**書込み前に失敗するstub**へ差し替えるため、この経路を検査していない。

修正はこの境界に限定してよい。確定targetの作成成功をcleanup結果から分離し、一時ファイル削除の失敗だけで確定処理の失敗へ戻さない方式を推奨する。確定成功を呼出側へ返したうえで要約の確定へ進み、一時ファイルの残存は固定コード等で扱う。停止扱いにする方式を選ぶ場合は、自分が作ったtargetの取消し・入口での拒否まで保証すること。既存targetの非上書き・非削除を維持する。

追加合成caseは、**link成功後の一時ファイルunlinkだけを失敗させる**条件を置き、最終記録・親の戻り値・共有要約・入口判定が一致することを確認する。さらに同条件と要約書込み失敗を組み合わせ、停止後に利用可能な確定記録が残らないことを確認する。正常確定と既存target保護の対照caseも維持する。GPU検査や新しい診断系統を必要とする修正ではない。

### 163.3 §162.2の判断と承認範囲

外部承認digestの必須化、正式入口への引数追加、pins更新時の再承認・入力再検査、同一fingerprintでのresume許可、E1/E2の既存停止判定維持は妥当と判断する。CLIを確定記録単体で判定する設計も、E4-R2aを解消し、手編集を防御対象外と明記する現在の範囲では採用可能である。承認digestの具体値や実データ実行の承認を今回与えるものではない。

実装チャットはE4-R2aの局所修正と合成case追加、構文確認を行い、再監査へ提出する。CPU検査はその確認後とする。P1/P2の準備読取り、E1〜E4の実データ検査、GPU実行、正式学習は引き続き別承認。4e-3の既存受入、最終sourceでの再検証（K1）、H4の原因未確定等の留保、internal_test封印は変更しない。

### 163.4 実施した確認

関連Python 11ファイルのAST構文確認、launcher 3本の`bash -n`、pins JSONの構文確認、`git diff --check`に問題なし。CPU合成検査・GPU検査・privateデータ読取り・学習は実行していない。今回の変更は本回答と管理書の現行状態同期のみで、実装コードは変更していない。

## 164. E4-R2aの修正の提出（2026-11-06 JST）

§163のE4-R2aを修正し、合成caseを追加した。[計画](stage5_s5_19_4e_4_plan.md)は版6である。**確認は`py_compile`、`bash -n`、未使用import・未定義名の簡易検査だけで、修正も合成caseも実行していない。** 実データは読んでいない。再監査を依頼する。

### 164.1 修正

推奨された方式（確定の成功をcleanupから分離する）を採用した。変更は`check_stage5_s5_19_inputs.py`の`write_final_record`と`supervise`の確定部分、共有要約の1項目、固定コード1件である。

| 経路 | 修正後の動作 | 合成case |
| --- | --- | --- |
| link成功後、一時ファイルのunlinkだけが失敗 | 確定は成功のまま。exit 0、要約はpassで`final_record_temporary_left: true`、入口は受理。残った名前は確定記録と同一のファイル | `r2a:cleanup_fails_finalisation_stands`、`cleanup_fails_entry_agrees`、`left_name_is_the_same_record`、`reported_without_a_failure_file` |
| 同上＋要約の書込み失敗 | exit 4、`failure.json`に固定コード。確定記録を取り消し、残った一時ファイルは空で、どの名前も入口が拒否 | `r2a:with_summary_failure_stops`、`with_summary_failure_no_usable_record` |
| 既存targetがある | 上書きせず`record_exists`。要約の失敗でも取り消さない | `r2a:existing_target_kept_temporary_not_a_record`、`existing_target_not_taken_back_on_summary_failure`、既存の`final:existing_final_not_overwritten` |
| 正常確定 | 変更なし | 既存の`final:normal_is_accepted`、`no_unfinished_file_left` |

### 164.2 §163の指摘に加えて塞いだ経路

修正の過程で、同じ境界に次の2つの経路があることを確認した。いずれも§163の記載にはないが、確定状態と停止状態の不一致なので同時に修正した。

1. **取消し後に残る一時ファイル。** 一時ファイルは確定記録と同じ内容（`status: pass`、`finalized`あり）を持つ。targetだけを削除すると、unlinkできなかった`.unfinished`が受理可能な記録として残る。そのため、取消しは**先に`os.truncate`で中身を空にしてから**削除する。targetと一時ファイルは同じinodeなので、両方の名前が同時に無効になる（`r2a:nothing_can_be_removed_still_not_usable`）。
2. **link失敗時の一時ファイル。** 修正前は、linkの失敗とunlinkの失敗が重なると、確定していない完全な記録が`.unfinished`として残った。これも空にしてから削除する（`r2a:link_fails_temporary_left_is_not_a_record`）。

`temporary.open("xb")`が既存ファイルで失敗した場合は、自分のファイルではないので触れない（`r2a:existing_temporary_not_touched`）。

### 164.3 判断と既知の限界

| 事項 | 判断 |
| --- | --- |
| 一時ファイルの残存の扱い | 固定コードにせず、要約の真偽値`final_record_temporary_left`とした。確定は成立しており、残った名前の内容も同一なので、停止の理由にしないため。exit codeは0のまま |
| 新しい固定コード | `record_retract_failed`（空にすることも削除もできなかった場合） |
| **既知の限界** | ファイルシステムがtruncateとunlinkの両方を拒否すると、確定記録は受理可能なまま残る。この場合はexit 4と`record_retract_failed`で報告し（`r2a:retraction_impossible_is_reported_as_such`）、利用しないことを運用で守る。入口を要約に依存させない設計（§163.3で採用可）の帰結である |

要約の項目追加に伴い、`final_record_temporary_left`を`SUMMARY_SCHEMA`に加えた。値の更新で要約の再検査を行うが、`true`は`false`より短いので事前に確認したサイズに収まる。

### 164.4 変更ファイル

`checks/real_h5/check_stage5_s5_19_inputs.py`、`checks/real_h5/s5_19_real_common.py`（固定コード1件）、`checks/dummy/check_dummy_s5_19_input_check.py`、計画、本報告書、管理書、`FILES.md`。正式CLI、V3、`input_check.py`は変更していない。

未確定の事項は§162.3から変更がない。再監査まではCPU検査を開始しない。P1/P2の準備読取り、E1〜E4、GPU実行、正式学習は未承認で、実行していない。4e-3の受入、最終sourceでの再検証（K1）、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 165. 管理回答：E4-R2a再監査とCPU合成検査着手承認（2026-11-06 JST）

### 165.1 判定

§164、計画版6、`check_stage5_s5_19_inputs.py`、`s5_19_real_common.py`、`check_dummy_s5_19_input_check.py`を確認した。**E4-R2aの主経路は静的確認上解消しており、計画§8のCPU合成検査への着手を承認する。** 合成caseの成功や4e-4全体の完了を認定するものではなく、実測結果の受入は検査後に判断する。

| 確認対象 | 結果 |
| --- | --- |
| link成功後の一時ファイル削除失敗 | 確定成功を維持し、残存を`final_record_temporary_left`で報告する。親の確定状態をcleanup例外で失敗へ戻さない修正を確認 |
| 要約書込み失敗時の取消し | 先に内容を空にすることで、同一inodeの一時ファイルも無効化する。取消し不能を`record_retract_failed`として報告する経路を確認 |
| 既存ファイルの保護 | 既存targetの非上書き・非取消し、既存一時ファイルの非変更を確認 |
| 合成case | cleanup失敗、要約失敗との併発、削除不能、取消し不能、link失敗、既存ファイル保護のcase追加を確認。正常確定の対照も維持 |

### 165.2 補足修正E4-R2b：link失敗時の複合cleanup失敗

**重要度：中。CPU合成検査の開始は妨げないが、実データ実行前に対応を要する。** `write_final_record`のlink失敗経路では、`_empty_quietly`と`_unlink_quietly`の両方が失敗しても、残存確認をせず元の例外を再送出する。そのため、完全な確定形式の一時記録が残っても、親は`record_finalize_failed`、または元の例外によっては`record_exists`として報告する。§164.3が示した「空にも削除もできなかった場合は`record_retract_failed`」という扱いと一致しない。

自分が作成した一時ファイルについて、link失敗後の無効化・削除の成否を確認し、利用可能な記録の残存を排除できない場合は`record_retract_failed`として伝えるよう整合させること。既存target・既存一時ファイルは引き続き保護する。link失敗とtruncate・unlinkの両方の失敗を組み合わせた合成caseを追加し、停止codeと残存記録の状態を確認する。

§164.3の既知の限界、すなわちファイルシステムが無効化と削除をともに拒否するとCLIが受理可能な記録が残り得ることは維持する。今回の承認はその記録の利用を許可するものではない。取消し不能が報告されたrunの記録を利用しない運用を明記し、入口が自動拒否できるという説明にはしない。

### 165.3 次作業と承認範囲

実装チャットは本回答を管理書・計画の現行状態へ同期し、計画§8の合成データによるCPU検査へ進んでよい。E4-R2bの局所修正とcase追加も承認範囲とする。検査後は、実行コマンド、対象source、case件数・失敗・未実施、修正後の再検査結果を報告する。CPU stubによる確認をV-INF-2の実数値やV3の成立の証拠にはしない。

P1/P2の準備読取り、E1〜E4の実データ検査、GPU実行、正式学習は引き続き別承認。4e-3の受入、最終sourceでの再検証（K1）、H4の原因未確定等の既存留保、internal_test封印は変更しない。

### 165.4 確認記録

今回の再監査では関連Python 3ファイルのAST構文確認と`git diff --check`に問題なし。CPU・GPU検査、privateデータ読取り、学習は実行していない。本追記では報告書の版・状態・更新履歴を更新し、実装コードは変更していない。

## 166. E4-R2bの修正とCPU検査の手順（2026-11-06 JST）

§165に基づき、E4-R2bを修正し、§165の内容を計画（版7）と管理書へ同期した。**確認は`py_compile`、`bash -n`、未使用import・未定義名の簡易検査だけである。** CPU検査はこの環境（Torchなし）では実行できないので、ユーザーが実機で実行する。実データは読んでいない。

### 166.1 E4-R2bの修正

`write_final_record`のlink失敗経路で、一時ファイルを空にして削除した後に残存を確認する。記録の残存を排除できなければ、元の例外（`FileExistsError`を含む）にかかわらず`TemporaryRecordLeft`を送出し、`supervise`が`record_retract_failed`、`final_record_temporary_left: true`、exit 4として報告する。既存target・既存一時ファイルの保護は変更していない。

| 合成case | 確認すること |
| --- | --- |
| `r2b:link_and_both_cleanups_fail_code`・`_files` | linkとtruncateとunlinkがすべて失敗したときの停止codeと、残存記録の状態 |
| `r2b:known_limit_the_entry_does_not_refuse_it` | **残った記録を入口が受理することを、既知の限界として確認する。** 入口が拒否できるとは説明しない |
| `r2b:existing_target_kept_and_code_is_not_record_exists` | 既存targetがある場合も、targetを変えず`record_retract_failed`とする |
| `r2b:emptying_fails_removal_works`・`removal_fails_emptying_works` | どちらか一方が成功すれば、従来どおり`record_finalize_failed`で、残った名前を入口が拒否する |

**運用（§165.2）：** `record_retract_failed`が報告されたrunの記録は、どの名前のものも利用しない。計画§4と`check_stage5_s5_19_inputs.sh`・`.py`の冒頭に明記した。

### 166.2 CPU検査の実行

新しいlauncher `checks/dummy/check_dummy_s5_19_4e4_selftests.sh`が、合成caseの2本を`env -i`で順に実行し、対象sourceのSHA-256、case結果、stderrを新しいディレクトリ`.tmp/s5_19_verify/cpu_4e4/<UTC>/`に残す。

```bash
cd /mnt/data/3d_projects/models/Stage5
bash checks/dummy/check_dummy_s5_19_4e4_selftests.sh 2>&1 | tee ../.tmp/log_261106_s166_cpu_4e4.log; echo "exit=${PIPESTATUS[0]}"
```

実データ、GPU、V1・V2のrunは使わない。`/tmp`（または`TMPDIR`）に合成の一時ファイルを作り、終了時に削除する。V1・V2の再実行は含まない（S19-6・S19-7で最終sourceに対して行う）。

### 166.3 結果の扱い

- 合成caseは初めて実行するので、テスト側の不備が見つかる可能性がある。失敗は原因を分類し、修正内容を記録して再検査を報告する。期待値を結果に合わせて緩めない。
- CPU stubによる確認は、V-INF-2の実数値やV3の成立の証拠にしない。
- 検査後に、実行コマンド、対象source、case件数・失敗・未実施、修正後の再検査結果を報告する（§165.3）。

P1/P2の準備読取り、E1〜E4、GPU実行、正式学習は未承認で、実行していない。P1・P2のscriptは未実装のままである。4e-3の受入、最終sourceでの再検証（K1）、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 167. CPU合成検査の結果（2026-11-06 JST）

§165で承認された計画§8のCPU合成検査を、ユーザーが実機で実行した。**306件すべてpassで、修正と再実行はなかった。** ただし検査の対象は合成データとCPU stubであり、§167.4の経路は実行していない。受入の判断を依頼する。

### 167.1 実行

| 項目 | 内容 |
| --- | --- |
| コマンド | `bash checks/dummy/check_dummy_s5_19_4e4_selftests.sh 2>&1 \| tee ../.tmp/log_261106_s166_cpu_4e4.log; echo "exit=${PIPESTATUS[0]}"`（`Stage5`で実行。ユーザーの報告では正常終了。ログには`exit=`の行が残っていない。launcherの各self-checkのexitは0） |
| run | `.tmp/s5_19_verify/cpu_4e4/20261106T061522Z`（開始はUTC 06:15:22、JST 15:15） |
| 所要時間（ファイル時刻による） | `input_check` 約35秒、V3 self-check 約75秒 |
| 回数 | 初回で完了。再実行なし |
| 対象source | `sources.txt`の15ファイル。**本報告の時点で15件すべて現在のファイルと一致**（`sha256sum -c`）。commit前の作業ツリーでの実行 |

### 167.2 結果

| self-check | case | pass | fail | 未実施 | `jsonl`のSHA-256 |
| --- | --- | --- | --- | --- | --- |
| `check_dummy_s5_19_input_check.py` | 194 | 194 | 0 | 0 | `286504ce…2a3b` |
| `check_dummy_s5_19_v3_selftest.py` | 112 | 112 | 0 | 0 | `d66096d0…5889` |
| 合計 | **306** | **306** | **0** | **0** | |

内訳（接頭辞別）は次のとおりである。

- `input_check`：rules 11、exec 26、pins 13、during 3、order 5、entry 31、history 8、limit 20、guard 5、shared 10、leak 9、final 14、r2a 12、r2b 6、cli 21
- V3：select 9、gate_v2 13、gate_v1 5、e1 8、e2 9、e3 30、parent 38

### 167.3 結果について確認したこと

- どちらも`:raised`（case群全体の例外）がなく、case名の重複もない。
- §161〜§165が求めたcaseが実際に実行されpassしていることを、結果ファイルで名前ごとに確認した。保存済みpassの後のtimeout・異常終了・出力上限・最終結果なしのexit 0とその対照（E4-R1）、子が記録を書いた後の4経路と正常確定・再検査（E4-R2）、未承認digest・記録との不一致・gate後の差替え（E4-R3）、終了時のwalltimeの上限内外（E4-R4）、cleanup失敗の各組合せ（E4-R2a・R2b）である。
- stderrはPointNeXtの`FutureWarning`と推論の進捗表示だけで、`Traceback`も`Error`もない。
- 結果ファイルに`/mnt/`や`.h5`の文字列はない。
- `r2b:known_limit_the_entry_does_not_refuse_it`のpassは、**記録が残った場合に入口が受理する**という既知の限界を確認したものであり、安全性の確認ではない。

### 167.4 この結果が示さないこと

| 事項 | 状態 |
| --- | --- |
| V-INF-2の実数値、V3の成立 | CPU stubでは確認できない（§165.3） |
| V-KEY-2の実artifact、実checkpointのkey形式とconfigの型、実H5の規則の結果 | 未確認。合成の形式でのみ確認した |
| **実行用の`main()`と実際のworker起動経路** | **未実行。** `check_stage5_s5_19_inputs.py`・`check_stage5_s5_19_v3.py`の`main()`と`--worker`の引数、固定の実`Config`は、self-checkでは使っていない（fixtureのworkerに置き換えている）。自動化された確認がなく、実データ段階で初めて動く |
| **launcher** | `check_stage5_s5_19_inputs.sh`、`check_stage5_s5_19_v3.sh`は`bash -n`のみ。`train_stage5_s5_19.sh`の`APPROVED_PINS_SHA256`の経路も未実行 |
| 実GPUでのOOM、CUDAのある環境でのE3 | 文字列を模した例外で分類を確認しただけである |
| V1・V2 | 再実行していない。`SyntheticRun`・`GpuRun`のfixture変更は、CLIの合成caseでの`SyntheticRun`の利用を除いて未実行。S19-6・S19-7で最終sourceに対して行う |
| E4の所要時間、CLIの再計算時間 | 未測定。E4の上限は未確定 |

実行用の`main()`とlauncherの未確認は、実データに触れない形で確認できる余地がある（固定の入力が無い環境で、未承認のpinsにより実データを開く前に止まることの確認など）。計画§8に含まれていないので、今回は実施も追加もしていない。必要なら判断してほしい。

### 167.5 次の依頼と境界

本結果の監査を依頼する。次の工程は計画§9の順序どおり、4e-5（A-CMP）の計画であり、指示を待つ。P1・P2のscriptも未実装である。

4e-5、P1/P2の準備読取り、E1〜E4、GPU実行、正式学習は未承認で、実行していない。4e-3の受入、最終sourceでの再検証（K1）、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 168. 管理回答：S166・S167の監査、CPU合成検査の受入（2026-11-06 JST）

### 168.1 判定と確認した証拠

**E4-R2bの修正と、計画§8のCPU合成検査結果を受け入れる。** S166・S167、関連コード、run `.tmp/s5_19_verify/cpu_4e4/20261106T061522Z/`、集約ログ`.tmp/log_261106_s166_cpu_4e4.log`を確認した。これは合成データでの実装確認の受入であり、4e-4全体の完了、V-INF-2の実数値、V3成立の認定ではない。

| 証拠 | 管理側の確認 |
| --- | --- |
| input_check JSONL | case名194件が重複なく存在し、全件pass。summaryの194件・failed空と一致 |
| V3 self-check JSONL | case名112件が重複なく存在し、全件pass。summaryの112件・failed空と一致 |
| 合計 | 306件全pass、failなし、`:raised`なし。S167の件数と一致 |
| 結果hash | input_check=`286504ce808cb303134efa26a4863688b499aeaec50e88831ea6c79f404b2a3b`、V3=`d66096d0a4280a67931ad5d31e1d15e9ee56dd8acf6b922db8bf84878d815889`。集約ログと一致 |
| source | `sources.txt`の15件を現在のファイルから再計算し、全件一致。これは記録された15件の照合であり、全依存ライブラリの固定を証明するものではない |
| 終了状態 | 集約ログの各self-checkはexit 0。外側の`exit=`は記録されていないというS167の説明も正しい。case結果・summary・個別終了状態が一致しており、この欠落だけを理由に再実行は要求しない |

E4-R2bでは、link失敗後の残存を`_holds_a_record`で確認し、`TemporaryRecordLeft`を親が`record_retract_failed`へ変換する実装を確認した。既存target保護、どちらかのcleanupが成功した場合との区別を含むr2bの6件もpassしている。**既知の限界を確認するcaseのpassを、安全に拒否できた証拠とは扱わない。** `record_retract_failed`のrunの記録は、どの名前でも利用しない運用を維持する。

### 168.2 判断事項への回答

| 判断事項 | 回答 |
| --- | --- |
| CPU合成検査の受入 | 上記の範囲で受け入れる。既存306件の無条件な再実行は不要。修正によって影響する場合は対象を明記して再検査する |
| main・worker・launcherの追加確認 | **実施する。** 実データ実行前の限定した合成確認として、case作成と手順の文書化を承認する。追加コードの確認後にCPU実行を承認する。実データ段階で初めて引数・環境変数の接続不良を発見することを避けるためであり、新たな長期診断やGPU実験にはしない |
| 4e-5（A-CMP）への移行 | **計画作成への着手を承認する。** 上記追加caseの作成と並行してよい。4e-5の実装・実行は計画レビュー後の別承認とする |
| P1/P2 | 今回は準備読取りを承認しない。script未実装は既知の残作業として維持し、準備読取りの実行承認前に対象・出力・境界をレビューできる状態にする |

### 168.3 入口・launcherの限定確認範囲

追加確認は次の接続に絞り、合成入力だけを使う。

1. `check_stage5_s5_19_inputs.py`・`check_stage5_s5_19_v3.py`の`main()`：必須引数・承認digestの欠落や不正を拒否すること、親からworkerへ同じ承認digestと必要引数が渡ること、`--worker`の分岐が意図した処理につながること。
2. E4・V3 launcher、および`train_stage5_s5_19.sh`：承認digestの必須化、環境からCLIへの値の受渡し、引数の保持、子の失敗が呼出側へ伝わること。launcherが現在のpinsから承認digestを自動生成しないこと。
3. 異常系だけでなく、合成Config・stubによる接続の正常対照を置く。ただし実モデルの推論成立や正式入口の全経路を確認したとは説明しない。

実データのある固定Configを無変更で起動し、「たぶんpinsで止まる」という前提には依存しない。合成領域とstubで実読取り・GPU・学習を遮断し、禁止された読取りや処理へ到達した場合はcase失敗にする。実運用の固定Configや承認契約を検査の都合で緩めない。対象コード、隔離方法、期待する停止位置、確認できない範囲を実装報告に記載する。

追加確認は4e-4の残作業として既存計画・報告書で管理し、新しい調査書・チャットは不要。4e-5の計画作成を止めず、実データ実行前には結果を監査する。

### 168.4 次工程と留保

実装チャットは本回答を管理書と4e-4計画へ同期し、4e-5計画ではA-CMPの比較対象、固定条件、期待値・判定、必要な実装、合成case、結果記録、V1・回帰との関係を明記する。4e-4のCPU結果受入と、実データ・V3等の未確認を区別して管理する。

P1/P2の準備読取り、E1〜E4、GPU実行、正式学習は引き続き別承認。最終sourceでのV0→V1/A-CMP/回帰→V2→V3の確認順序（K1）、4e-3の受入、H4の原因未確定等の留保、internal_test封印は変更しない。

管理側では記録ファイルの読取り・集計・hash照合、修正Python 2ファイルのAST構文確認、新CPU launcherの`bash -n`、`git diff --check`を行った。CPU合成検査そのものの再実行、GPU実行、privateデータ読取り、学習は行っていない。

## 169. S19-4e-5計画の提出（2026-11-06 JST）

§168を確認し、[4e-5計画（版1）](stage5_s5_19_4e_5_plan.md)を作成した。§168を管理書と[4e-4計画（版9）](stage5_s5_19_4e_4_plan.md)へ同期し、入口・launcherの限定合成確認を4e-4計画§12へ記載した。**今回は文書の作成だけで、コードは変更しておらず、4e-5の実装、A-CMPの実行、限定確認のcase作成は行っていない。**

### 169.1 計画の要点

| §168.4の項目 | 計画の内容 | 計画の節 |
| --- | --- | --- |
| 比較対象 | 候補とC0、C2とC1、同位置の組（記述のみ） | §1 |
| 固定条件 | Policy §6.3〜6.6の閾値、固定epoch、seed、丸め前の比較、遠隔FPの定義を変更しない | §1 |
| 期待値・判定 | 既存catalogの12 ID・67 caseそれぞれの入力と期待結果。期待値はfixtureに数値で書き、境界は両側を確認する | §4、§5 |
| 必要な実装 | harness、fixture、case（新規5ファイル）と、判断後の`comparison.py`・比較CLIの局所修正 | §3 |
| 合成case | A-CMP-1〜11は純粋関数。A-CMP-12は合成CLIのC0 run 1本と`diagnose-s519`の実記録 | §5 |
| 結果記録 | V1と同じ結果管理。`.tmp/s5_19_verify/acmp_runs/<UTC>/` | §6 |
| V1・回帰との関係 | S19-6の順序は selftest → A-CMP → V1 → 回帰。harnessはV1・V2のsourceに入れない | §7 |

### 169.2 コードの確認で見つけた点

静読で確認した。実行による再現ではない。

| ID | 内容 | 計画の扱い |
| --- | --- | --- |
| **C-1** | 候補がframeを1つも陽性としないとFrame存在Precisionが未定義になり、未定義を失敗より優先する規則によって`undetermined`になる。**検出ゼロの候補1件で全体の最終選択が止まる。** Policy §6.4の「必須幾何指標」にFrame存在が含まれるかを文書から確定できない | K1 |
| C-2 | TP0の比較出力に分母がない（Policy §6.4「分母を明示」） | K3（修正） |
| C-3 | `_macro_on_common`が動画集合の不一致を拒否しない | K3（修正） |
| C-4 | 比較CLIが`run_root`の未知のrunを無視する（§9.3 A-CMP-12「未知run」） | K3（修正） |
| C-5 | 代表の位置の違いを明示しない（Policy §6.5） | K3（修正） |
| C-6 | 比較CLIがwindow不一致を読まない（Policy §6.5は表示を要求、採否には使わない） | K4（変更しない案） |

### 169.3 判断の依頼

| ID | 事項 | 推奨 |
| --- | --- | --- |
| **K1** | Frame存在P/Rの片側未定義 | C0で定義され候補で未定義なら非悪化の失敗、両側未定義は判定不能のまま。**Policyの解釈なので、実結果を見る前に確定してほしい** |
| K2 | 実行順とgate | S19-6は selftest → A-CMP → V1 → 回帰。V2・V3のgateに追加せず、S19-9の承認で最終sourceのrun IDを確認する |
| K3 | A-CMP-12の組み方とC-2〜C-5 | 計画§5の組み方で、C-2〜C-5を修正する |
| K4 | window不一致の表示 | 比較CLIに加えず、最終報告の工程で集計する |

### 169.4 次の作業と境界

計画の監査を依頼する。§168.2で、入口・launcherの限定合成確認のcase作成は4e-5計画と並行してよいとされているので、指示があれば着手する。P1・P2のscriptは未実装のままである。

4e-5の実装・実行、P1/P2の準備読取り、E1〜E4、GPU実行、正式学習は未承認で、実行していない。最終sourceでの再検証（K1、§157）、4e-3の受入、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 170. 管理回答：4e-5計画監査とK1〜K4の判断（2026-11-06 JST）

### 170.1 結論と確認範囲

S169、[4e-5計画版1](stage5_s5_19_4e_5_plan.md)、4e-4計画§12、Policy §6.3〜6.6、`comparison.py`、比較CLI、`ACMP_CASES`を照合した。手計算可能な合成入力、独立した期待値、結果と来歴の記録、最終sourceでの再検証という大枠は妥当である。catalogの**12 ID・67 case**も一致する。

ただし下記ACMP-P1・P2は実装前に計画へ反映する必要がある。**K1〜K4は本節の条件で回答するが、4e-5実装・実行の承認は、計画と正本の同期を再確認するまで保留する。** 既に承認した4e-4の入口・launcherの限定合成case作成は着手してよく、追加の許可待ちにはしない。CPU実行は追加コードの確認後とする。

### 170.2 必須修正

**ACMP-P1（重要度：中）：`same_seed_mean`の期待値。** 計画§5は「seedを入れ替えた組合せと結果が異なる表」とするが、等重み・欠測なしの平均差は、どの組合せでも`mean(candidate) − mean(base)`となる。平均値の差だけでは誤ったseed対応を検出できない。浮動小数の丸め誤差を検出根拠にもしない。

同じcase IDの中で、同seedの差ベクトル、正差のseed数、標本SD等を独立した期待値と照合する。例としてseed順42/100/200でbase=(0.125, 0.375, 0.625)、candidate=(0.250, 0.500, 0.750)なら正しい差は(0.125, 0.125, 0.125)、平均0.125、正差3、標本SD 0である。baseを循環して誤対応させると差は(−0.125, −0.125, 0.625)、平均は同じ0.125だが正差1になる。辞書の挿入順を変えてもseedキーによる対応が保たれる対照も含める。ID数を増やす必要はない。

**ACMP-P2（重要度：高）：K1の適用範囲と最終判定の説明。** Frame P/Rの片側未定義を失敗に変更しても、「検出ゼロの候補は全体の選択を止めなくなる」とは保証できない。現行`geometry_median`は共通評価動画がないseedを優先して`undetermined`とし、`non_deterioration`も別の必須未定義があれば失敗と併存したまま`undetermined`とする。候補の予測が全くない場合にはP0幾何の共通集合もなくなり得る。

今回変更するのはFrame P/Rの定義喪失の分類だけである。P0の「共通なし→喪失→平均」の順序や、必須未定義を失敗より優先する既存契約を一緒に変更しない。計画のC-1・K1の効果説明を修正し、Frameの喪失だけで他が定義済みなら`deteriorated`、別の必須未定義があれば失敗理由も保持して`undetermined`となる両方を既存case内で確認する。

### 170.3 K1〜K4への回答

| ID | 管理回答 |
| --- | --- |
| **K1** | **限定して推奨案を採用する。** 同seed・同epochについて、基準側で定義されたFrame P/Rが候補で正当に未定義となった場合は、そのFrame項目の非悪化失敗として記録する。C0比較だけでなく、代表C2対C1の非悪化でも同じ規則とする。両側未定義、基準側だけ未定義は判定不能とし、0埋めしない。欠測・入力失敗・表の停止を「定義喪失による既知の失敗」へ変換しない。複数seedで喪失と判定不能が併存した場合は、失敗情報を保持した判定不能とする。Pooled Dice・point Recall・P0幾何の扱いは変えない。Policy §6.4と関連仕様にこの解釈を明記し、ACMP-P2を反映する |
| **K2** | **推奨案を採用する。** S19-6はselftest→A-CMP→V1→回帰。V2・V3のgateにA-CMPを追加しない。S19-6の監査とS19-9の開始承認で、最終sourceとの一致、12 ID・67 caseの収集完了・全必須pass、自己検査成立を確認する。run IDが存在するだけでは承認しない。共通source変更時は影響する検証を再確認する |
| **K3** | **組み方とC-2〜C-5の修正を採用する。** 合成C0の実ファイルと実`diagnose-s519`経路を1本通し、全27条件の集約はfixtureで確認する構成でよい。下記の入力境界と出力の期待値を計画に補足する。27本の学習run作成は要求しない |
| **K4** | **比較CLIへの今回の追加は延期してよい。** ただしwindow不一致は必須報告事項であり、省略ではない。最終報告工程の担当・成果物・完了条件を管理書へ明記する。GT陽性／陰性別、動画別平均・中央値・対象点数、M=1／M≥2、複数予測点だけを分母にする規則を維持し、同位置4組の提示とともに最終報告の受入時に確認する |

K1は「検出ゼロの候補を不採用にして選択を進める」ために判定順序を緩める決定ではなく、正当なFrame指標の定義喪失をどう分類するかの事前固定である。

### 170.4 K3の補足条件と記録

- **C-2：** TP0の分母をseed・比較側ごとに出力し、同じ固定評価対象として整合することを確認する。分母不一致の拒否、件数が非負整数かつTP0≦分母であることも合成入力で確認する。欠測を0へ変換しない。
- **C-3：** macro Diceの動画key集合を候補・基準の全seedで照合する。集合の不一致は入力不整合、同じkey内の正当な未定義は共通集合からの除外として区別し、集合・件数・理由を保持する。
- **C-4：** 期待する論理run名の欠落は未完了、未知名のrunディレクトリは停止とする。未知runのcaseは`load_run`の差替えだけで済ませず、実際の合成ディレクトリ一覧に対する拒否を通す。同名ディレクトリが作れないことだけでは内容の重複・取り違えを防げないので、既存のpreset・seed・split照合も維持する。
- **C-5：** 両代表がある場合の同位置／異位置を明示し、代表が片方しかない場合は比較不能をfalseと混同しない（null等で適用外とする）。異位置なら方式だけの優劣と読めない説明を出力する。既存case内で確認する。
- A-CMP-12の全27条件のfixture経路と実ファイル1runの経路は、どこを差し替えたか記録する。fixture側で全体の選択が正しくても、実ファイル27runの読取りを確認済みとはしない。
- 新計画には最終更新日のメタ情報を追加する。K4の残作業、追加確認、計画の承認状態を管理書・関連仕様と同期する。比較CLIのparameter数の説明修正は、共通backbone下で順位が同じという前提を明記し、実際に出力する値が総数か追加数かを誤記しない。

### 170.5 次作業と境界

実装チャットはACMP-P1・P2および本回答の条件を計画・Policy等へ同期し、対応箇所を報告する。短い再確認後に4e-5実装の着手可否を判断する。閾値、12 ID・67 case、固定epoch・seed、遠隔FP定義は変更しない。新しい長期調査やGPU実験は不要である。

今回の監査は文書・コードの静読とcatalog定義の静的照合であり、テスト・実データ読取り・GPU実行・学習は行っていない。P1/P2の準備読取り、E1〜E4、GPU実行、正式学習は別承認。既存の受入・H4等の留保、最終sourceでの再検証、internal_test封印を維持する。

## 171. ACMP-P1・P2とK1〜K4の反映（2026-11-06 JST）

§170の必須修正2件と回答を文書へ反映した。**今回の変更は文書だけで、コードは変更していない。** 4e-5の実装とA-CMPの実行は行っていない。再確認を依頼する。

### 171.1 必須修正

| 指摘 | 修正 | 箇所 |
| --- | --- | --- |
| **ACMP-P1** `same_seed_mean` | 「seedを入れ替えると結果が異なる」という誤った期待を削除した。§170の数値で、差ベクトル、平均、正差のseed数、標本SDを独立の期待値と照合する。baseを循環させた入力（差(−0.125, −0.125, 0.625)、平均は同じ0.125、正差1）と、辞書の挿入順を変えた対照を同じcaseに含める。ID数は増やさない | [4e-5計画](stage5_s5_19_4e_5_plan.md)§5 |
| **ACMP-P2** K1の適用範囲 | 「検出ゼロの候補は全体の選択を止めない」という効果の説明を**撤回した**。予測が全くない候補ではP0幾何の共通集合もなくなり得るので、`undetermined`のまま選択が止まり得る。変更するのはFrame P/Rの定義喪失の分類だけで、P0の順序と、必須未定義を失敗より優先する契約は変えないと明記した。喪失だけなら`deteriorated`、別の必須未定義があれば失敗理由を保持した`undetermined`となる両方を、既存case（`frame_presence`、`required_undefined_with_other_failure`）で確認する | 計画§0、§2、§2.1、§5 |

計画版1のK1は、推奨案で検出ゼロの候補が全体の選択を止めなくなるかのように説明していた。この説明は誤りで、上記が正しい。

### 171.2 K1〜K4の反映

| ID | 反映 | 箇所 |
| --- | --- | --- |
| K1 | §2.1に分類の表を置いた（喪失、両側未定義、基準だけ未定義、欠測・入力失敗・停止、複数seedの併存）。C2対C1にも同じ規則。**Policy §6.4に解釈を明記し、最終更新日を更新した** | 計画§2.1、[Policy](stage5_s5_19_policy.md) §6.4 |
| K2 | S19-6の監査とS19-9の開始承認で確認する内容（最終sourceとの一致、12 ID・67 caseの収集完了と全必須pass、自己検査の成立）を記載した。run IDの存在だけでは承認しない | 計画§7、管理書 |
| K3 | §170.4のC-2〜C-5の条件を計画の表とcaseへ反映した（下表）。A-CMP-12では差し替えた箇所を記録し、fixture経路を実ファイル27runの読取りの確認としない | 計画§2、§5 |
| K4 | 比較CLIへの追加は延期し、必須報告事項として管理書に担当・成果物・完了条件を記載した | 管理書「S19-11の必須報告」 |

| §170.4 | 反映したcase |
| --- | --- |
| C-2 TP0の分母 | `tp0_mean_and_per_seed`：seed・比較側ごとの出力、不一致の拒否、負の件数とTP0＞分母の拒否、欠測を0にしない |
| C-3 macro Dice | `macro_dice_common_set`：全seedでkey集合を照合。集合の不一致と正当な未定義を区別 |
| C-4 未知run | `identity_mismatch`：実際の合成ディレクトリ一覧で確認。欠落は未完了、未知名は停止。既存のpreset・seed・split照合を維持 |
| C-5 位置 | `c2_extra_effect`（同位置で偽）、`c2_not_satisfied_prefers_c1`（異位置で真と説明文）、`no_adoptable_c1`（null） |
| メタ情報 | 計画に最終更新日を追加した |
| parameter数 | 実際に出力する値は総数で、共通backboneのもとで順位が同じという前提を明記した。値は変えず、説明の文言だけを実装時に直す |

閾値、12 ID・67 case、固定epoch・seed、遠隔FPの定義は変更していない。

### 171.3 次の作業と境界

本版の再確認を依頼する。4e-5の実装は再確認の後に判断される。§170.1で、4e-4の入口・launcherの限定合成case作成は追加の許可待ちにしないとされているので、指示があれば着手する（未着手）。CPU実行は追加コードの確認後である。

P1/P2の準備読取り、E1〜E4、GPU実行、正式学習は未承認で、実行していない。既存の受入・H4の留保、最終sourceでの再検証、internal_testの封印を維持する。

## 172. 管理回答：4e-5計画版2の受入と実装着手承認（2026-11-06 JST）

### 172.1 再確認結果

S171、[4e-5計画版2](stage5_s5_19_4e_5_plan.md)、Policy §6.4、管理書、`FILES.md`を確認した。**S170の修正条件は反映されており、計画版2を受け入れ、4e-5の実装着手を承認する。** 追加の阻害事項はない。

| 対象 | 確認結果 |
| --- | --- |
| ACMP-P1 | `same_seed_mean`を平均値だけの検査から、seed別差・正差件数・標本SDの独立期待値との照合へ修正。誤対応の対照と辞書の挿入順変更の対照を同じcaseに収録 |
| ACMP-P2・K1 | Frame P/Rの正当な定義喪失と欠測等の判定不能を区別。喪失と別の必須未定義が併存すれば、失敗情報を保持した判定不能とする。P0幾何と全体の判定順序を維持し、全体の選択が必ず進むという説明を撤回。C2対C1への適用を含めPolicy §6.4にも同期済み |
| K2 | selftest→A-CMP→V1→回帰の順序と、最終source・12 ID／67 caseの収集完了・全必須pass・自己検査成立の確認を記載。run IDの存在だけでは承認しない |
| K3 | TP0の分母・件数、全seedの動画key集合、実際の合成ディレクトリによる未知run拒否、代表位置の同位置／異位置／適用外を計画と期待caseへ反映。fixtureで差し替える範囲と実ファイル検証の限界も明記 |
| K4 | window不一致は省略せず、管理書のS19-11必須報告として担当・成果物・集計規則・完了条件を明記 |
| メタ情報・索引 | 計画の最終更新日、版2、関連文書と索引の参照を確認 |

### 172.2 承認範囲と次作業

承認するのは、計画§3のharness・fixture・合成caseの実装、C-1〜C-5に対応する比較ロジック／比較CLIの修正、構文・静的確認、関連文書の同期までである。実装後に変更ファイル、各修正・caseの対応、未確認事項を報告し、コード監査を受ける。**A-CMPの開発時CPU実行はコード監査後に承認する。** 計画の受入を実装の正しさや検証完了の認定にはしない。

4e-4の入口・launcherの限定合成case作成は既承認の範囲で並行して進めてよく、追加の許可待ちにはしない。そのCPU実行も追加コードの確認後とする。実装チャットは本回答を管理書・計画・索引の現行承認状態へ同期する。

閾値、12 ID・67 case、固定epoch・seed、遠隔FPの定義は変更しない。P1/P2の準備読取り、E1〜E4の実データ検査、GPU実行、正式学習は引き続き別承認。最終sourceでの再検証、4e-3の受入、H4等の既存留保、internal_test封印を維持する。

### 172.3 確認の限界

今回の再確認は文書の反映・整合確認であり、新しい実装コードの監査やテスト実行ではない。確認時の`git diff --check`に問題なし。本追記では報告書の版・状態・更新履歴を更新し、実装コードは変更していない。

## 173. S19-4e-5の実装の提出（2026-11-06 JST）

§172に基づき、計画§3のharness・fixture・合成case、C-1〜C-5の修正を実装し、4e-4の入口・launcherの限定合成caseも作成した。**確認は`py_compile`、`bash -n`、未使用import・未定義名の簡易検査、catalogの67 caseがすべて実装にあることの静的照合だけである。A-CMPも追加caseも実行しておらず、動作は未確認である。** 実データは読んでいない。コード監査を依頼する。

### 173.1 C-1〜C-5の修正

| ID | 修正（`stage5/s519/comparison.py`、C-4のみ`compare_stage5_s5_19_runs.py`） | 確認するcase |
| --- | --- | --- |
| C-1（K1） | `frame_presence`を新設。seedごとに定義喪失と判定不能を分ける。keyなし・非有限は判定不能で、喪失にしない。喪失と判定不能の併存は`failed`に残したまま`undetermined`。`non_deterioration`を通るのでC2対C1にも同じ規則が働く | `A-CMP-5:frame_presence`、`required_undefined_with_other_failure` |
| C-2 | `tp0_counts`を新設。分母をseed・比較側ごとに出力する。分母の不一致、負の値、boolの値、TP0＞分母は`ComparisonInputError`。欠測は`None`のまま | `A-CMP-5:tp0_mean_and_per_seed`、`A-CMP-12:seed_stats_and_distributions` |
| C-3 | `_macro_on_common`で全seed・両側のkey集合を照合する。同じkey内の未定義は除外で、理由を保持 | `A-CMP-5:macro_dice_common_set` |
| C-4 | `check_run_root`を新設し、`run_comparison`の冒頭で実際のディレクトリ一覧を照合する。未知名のディレクトリは停止、欠落は未完了、通常ファイルは対象外。既存のpreset・seed・split照合は維持 | `A-CMP-12:identity_mismatch` |
| C-5 | `representative_positions`を新設。両代表があれば真偽値と異位置の説明文、片方だけなら`None`。`final`の全分岐に付く | `A-CMP-9`の全case、`A-CMP-10:none_keeps_c0` |

`parameters`の説明は、CLIが総数を渡すこと、共通backboneのもとで順序が同じことを明記する形に直した（値は変えていない）。判定順序、閾値、P0幾何の順序、遠隔FPの定義は変更していない。

### 173.2 実装で分かった計画との相違

計画版3へ反映した。判断が必要なら指摘してほしい。

| 事項 | 計画版2 | 実装 | 理由 |
| --- | --- | --- | --- |
| **`geometry_0_05_boundary`** | ちょうど0.05で通過、1ulp上で不通過 | **0.05以下の最大の平均で通過、その1つ上で不通過** | 3つのdoubleの平均はどの組合せでも0.05に一致しない（数値のみ計算して確認）。等しい3値0.05の平均は`0.05000000000000001`になる。**したがって、3seedの増加がちょうど0.05のとき、実装は1ulp差で`deteriorated`と判定する。** 許容差の追加は規則の変更になるので行っていない。実データで起きる見込みは低いが、固定の性質として報告する |
| `median_and_majority` | 片方だけでは偽 | 「中央値>0で過半数未満」のみ確認し、両方満たす・両方満たさない場合を対照にした | 正の差が過半数なら中央値は必ず正で、逆の組合せは存在しない |
| `checkpoint_hash_binding` | 記録が異なれば、そのrunは未完了 | **記録の改変だけならcoverageのhash照合でCLI全体が停止する。** coverageも整合させた場合にのみ、未完了となる | `ArtifactCoverage.lookup`が内容hashを照合するので、実動作は計画より強い。両方を確認する |

### 173.3 4e-4の入口・launcherの限定合成case（§168.3）

| 項目 | 内容 |
| --- | --- |
| 対象 | `check_stage5_s5_19_inputs.py`・`check_stage5_s5_19_v3.py`の`main()`と`--worker`の分岐、E4・V3のlauncher、`train_stage5_s5_19.sh` |
| 隔離 | `main()`は`Config`を合成に置換し、worker起動はshim経由で同じ置換のもと実物の`main(--worker)`へ入る。shimはscriptのpathが実物であることも確認する。launcherは`PYTHON`を引数と環境を記録するだけのstubにする。実データ領域のopenをaudit hookで数え、1件でもcase失敗 |
| 正常対照 | E4：`main`→worker→確定記録→`verify_entry`の受理まで。V3：`main`→gate→E1・E2・E3（FX-STUB）→全4 case pass。launcher：引数の保持と環境の遮断 |
| 期待する停止位置 | 計画4e-4 §12の表のとおり |
| 確認できない範囲 | 実`Config`と実データの組合せ、実モデルの推論、launcherの背後の実interpreter、固定pathの正しさ、正式入口の全経路。**これらは確認済みと説明しない** |

launcherのdigestについては、未指定で拒否してstubを呼ばないこと、非コメント行に`sha256sum`・`s5_19_real_pins`・`hashlib`がないことを確認するcaseを置いた。

`train_stage5_s5_19.sh`は固定listの存在を`[[ -f ]]`で確認する。内容は開かないが、実機の固定pathを見に行くので報告する。

### 173.4 変更ファイル

| 区分 | ファイル |
| --- | --- |
| 新規 | `checks/dummy/s5_19_acmp_fixtures.py`、`s5_19_acmp_cases.py`、`s5_19_acmp_cases_cli.py`、`check_dummy_s5_19_acmp.py`・`.sh` |
| 変更（判定・CLI） | `stage5/s519/comparison.py`、`compare_stage5_s5_19_runs.py` |
| 変更（合成case） | `checks/dummy/check_dummy_s5_19_input_check.py`、`check_dummy_s5_19_v3_selftest.py` |
| 文書 | 4e-5計画（版3）、4e-4計画（版10）、本報告書、管理書、`FILES.md` |

catalog、閾値、12 ID・67 case、固定epoch・seed、遠隔FPの定義、V1・V2の期待caseと判定は変更していない。`comparison.py`と比較CLIはV1・V2のsourceに含まれるが、現行runは既に再実行が決まっている（K2）。A-CMPのharnessはV1・V2のsourceに含めていない。CPU検査306件のうち、`input_check`とV3のself-checkは対象sourceが変わった（合成caseの追加）ので、次の実行は追加caseと既存caseを合わせて記録される。

### 173.5 未確定・未確認の事項

| 事項 | 状態 |
| --- | --- |
| A-CMP-1〜12、入口・launcher caseの動作 | 未実行。初回の実行でテスト側の不備が見つかる可能性がある |
| A-CMP-12の実ファイル経路 | 比較CLIの`load_run`と`_geometry`を実ファイルで通すのは初めてである。これまで合成でも通っていない経路なので、CLI本体の不備が見つかる可能性もある |
| 実ファイル27runの同時読取り | 合成でも確認しない（K3） |
| window不一致の集計 | S19-11の必須報告（K4）で未実装 |
| P1・P2のscript、E4の上限 | 未実装・未確定のまま |

### 173.6 次の依頼と境界

コード監査を依頼する。特に確認してほしい点は、(1) §173.2の相違、特に0.05の丸めの扱い、(2) `frame_presence`の分類がK1の表と一致すること、(3) A-CMP-12で差し替えた箇所と確認できない範囲、(4) §173.3の隔離が十分であること、である。監査後にCPU実行のコマンドを提示する。

A-CMP・追加caseのCPU実行、P1/P2の準備読取り、E1〜E4、GPU実行、正式学習は未承認で、実行していない。4e-3の受入、最終sourceでの再検証、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 174. 管理回答：S173の実装監査（2026-11-06 JST）

### 174.1 判定

S173、4e-5計画版3、比較ロジック・比較CLI、A-CMPのharness／fixture／case、4e-4の追加入口・launcher caseを静的に確認した。**主要なC-1〜C-5の修正は計画に沿うが、下記ACMP-R1〜R3の修正・再監査まで、A-CMPと追加入口caseのCPU実行承認は保留する。** 実装修正・合成case追加・構文確認は既承認の範囲で継続してよい。

### 174.2 修正事項

| ID | 重要度 | 根拠と必要な修正 |
| --- | --- | --- |
| **ACMP-R1** | 高 | `check_dummy_s5_19_input_check.py`と`check_dummy_s5_19_v3_selftest.py`の`_real_root_audit`は、禁止領域への`open`をリストに追加するだけで例外を送出しない。読取り後にcaseを失敗させる仕組みであり、S168・計画の「実読取りを遮断」を満たさない。さらにPythonのaudit hookは別processのshellや任意のnative I/Oまで監視する保証がなく、`launcher:no_real_root_opened_here`はlauncher子processの無読取りを証明しない。下記の限定した隔離補強と確認表現の修正を行う |
| **ACMP-R2** | 中 | `check_dummy_s5_19_acmp.py`は`check_dummy_s5_19_v1`から実行・記録用helperを利用するが、そのファイルがA-CMPの`HARNESS_FILES`にない。A-CMP-12の`_build`が実際に使う`checks/dummy/check_dummy_geometry_cli_guard.py`の`World`・予測fixtureも記録対象にない。この2ファイルが変わってもA-CMPのsource照合で検出できない。直接利用するhelper／fixtureをA-CMP側のsourceへ追加し、他の直接依存にも同様の漏れがないか確認する。V1・V2へA-CMP harnessを追加する必要はない |
| **ACMP-R3** | 中 | `s5_19_acmp_cases.py::_geometry_boundary`は「直近の値」を`0.05 ± 2e-17`の幅で確認しており、最大の許容側・最小の超過側であることを保証しない。`math.nextafter(0.05, -inf)`と`math.nextafter(0.05, +inf)`への厳密一致など、隣接floatを独立した期待値として照合する。fixtureがその値を作れなければerrorとし、近傍の別値をpassにしない。判定本体へ許容差を加えない |

**ACMP-R1の対応範囲：** 親とworkerで、禁止対象へのPython openは実行前に拒否し、試行をcase失敗へ結び付ける。単純な文字列prefixだけに頼らず、相対path等を考慮した対象照合を行う。Configの入力・出力・artifact・run pathが合成領域にあること、subprocessが意図したshim／stubと合成引数を使うことを起動前に検査する。安全な合成の禁止対象で遮断の負例を作り、実データを開いてguardを試さない。workerの例外時も違反を見失わないよう記録する。

launcherは実interpreterを起動しないstub方式を維持する。親PythonのhookがshellのI/Oも監視しているとは説明しない。固定listへの`[[ -f ]]`は内容読取りとは区別し、現方式を残すなら、その存在確認だけは実機pathに依存するという制約を維持する。新しいOS隔離基盤の開発は要求しないが、どの経路をstub・事前照合・hook・静的確認で制限するかを明記する。

### 174.3 S173.2の相違への回答

1. **0.05境界：現行の平均計算・厳密比較を維持する扱いを採用する。** 現行の`math.fsum(values) / len(values)`では、各seedの増加値がfloatの0.05であっても、平均がその上側へ丸まり得る。したがって「各seedが0.05なら必ず通過」と説明しない。今回、許容差や平均アルゴリズムを変更しない。到達可能な閾値直下・直上で判定を確認する案は妥当だが、ACMP-R3を反映する。「どんな3 doubleでも平均が0.05にならない」という説明は現行のfsum後に3で除す計算に限定し、数学的平均や別の平均アルゴリズムへ一般化しない。
2. **中央値と過半数：変更を採用する。** 正の差が過半数なら中央値も正なので、その逆の片側成立例は要求しない。中央値だけ正、両方成立、両方不成立の対照でよい。
3. **checkpoint binding：変更を採用する。** coverage hash不一致による入口停止と、coverageが整合していても評価来歴が違う場合の未完了を分けたcaseは妥当。後者のためにcoverageを変更したことは合成fixtureの操作として記録し、実データの来歴不一致を補正して通す手順にはしない。

### 174.4 確認できた内容と補足

- `frame_presence`はkey欠落・非有限・基準側未定義と、候補側の正当なNoneによる喪失を区別する。喪失と判定不能の併存を`failed`に保持したまま`undetermined`にする処理はK1に沿う。評価の入力失敗・停止は上位の評価成立判定で拒否する契約を維持する。
- TP0の分母と非負整数／bool拒否／TP0上限の照合、macro Diceの全seedのkey集合照合、未知runディレクトリ拒否、両代表の位置比較は主要要件に沿う。
- A-CMP-12は合成C0 runと実`diagnose-s519`・`load_run`の経路、全27条件の`load_run`差替え経路を分離している。未知runも実際の合成ディレクトリで確認する。実ファイル27runの同時読取りを確認済みとはしない限界を維持する。
- **軽微な記述修正：** S173.1のC-5は「finalの全分岐に付く」とするが、`final_selection`の最初の`undetermined`／`pending`分岐は位置項目を返さない。代表選択前に停止する分岐であることを説明し、報告を実装に合わせる。現契約上、このために代表を無理に選んだり採否ロジックを変えたりする必要はない。

### 174.5 確認記録と次作業

Python 8ファイルのAST構文確認、A-CMP launcherの`bash -n`、`git diff --check`に問題なし。CPUテスト・モデル推論・GPU・privateデータ読取り・学習は実行していない。今回の所見は静的監査であり、caseの実行成功を認定するものではない。

実装チャットはACMP-R1〜R3と記述修正を反映し、対応箇所・隔離の方法・構文確認結果を報告する。再監査後にCPU実行の可否を判断する。P1/P2の準備読取り、E1〜E4、GPU実行、正式学習は別承認。既存受入、最終sourceでの再検証、H4等の留保、internal_test封印は変更しない。

## 175. ACMP-R1〜R3の修正の提出（2026-11-06 JST）

§174の3件と記述修正を反映した。**確認は`py_compile`、`bash -n`、未使用import・未定義名の簡易検査と、隣接floatが作れることの数値計算だけである。修正も合成caseも実行していない。** 実データは読んでいない。再監査を依頼する。

### 175.1 対応表

| 指摘 | 修正 | 箇所 |
| --- | --- | --- |
| **ACMP-R1** 遮断 | 記録だけのhookを廃止し、共通の`s5_19_real_read_guard.py`を新設した。禁止対象を**実行前に拒否**し、例外の前に記録ファイルへ書く。parent・workerの両方で有効にし、1件でもcase失敗とする（`main:nothing_refused_in_any_parent_or_worker`）。§175.2の経路ごとに制限する | guard、`check_dummy_s5_19_input_check.py`、`check_dummy_s5_19_v3_selftest.py` |
| **ACMP-R1** 確認表現 | `launcher:no_real_root_opened_here`を`launcher:the_parent_python_was_refused_nothing`に改め、親Pythonのhookがshellを監視しないことをコードと計画に明記した | 同上、4e-4計画§12 |
| **ACMP-R2** source | `check_dummy_s5_19_v1.py`、`check_dummy_geometry_cli_guard.py`を`HARNESS_FILES`に追加した。他の漏れをASTで機械的に調べ、比較CLI・幾何CLI・harnessが直接importする9ファイル（`stage5/geometry/`の`fl_estimate`、`postprocess`、`prior`、`transform`、`types`、`stage5/utils/`の`file_list_mode`、`geometry_inputs`、`split_contract`、`split_identity`）を`CLI_FILES`として追加した。V1・V2のsourceは変更していない | `check_dummy_s5_19_acmp.py` |
| **ACMP-R3** 0.05 | `mean_adjacent`（`mean_at_most`を置換）で、`math.nextafter`の隣接floatに平均が厳密一致する3値を作り、作れなければ`FixtureError`。caseは下隣で通過、上隣で失敗を厳密一致で確認する。各seed 0.05が上隣へ丸まって失敗することも確認項目にした。判定本体は変更していない | `s5_19_acmp_fixtures.py`、`s5_19_acmp_cases.py` |

調査の範囲は1段の直接importである。`check_dummy_s5_19_v1.py`が遅延importする`s5_19_v1_cases_*`は`registry()`の中だけで、A-CMPは呼ばないので加えていない。

### 175.2 隔離の方法（§174.2）

| 経路 | 制限の方法 |
| --- | --- |
| Pythonの`open`・`os.open`・`scandir`・`listdir` | audit hookで実行前に拒否し記録。相対path、`..`、symbolic linkを解決してから照合し、同じprefixの別ディレクトリは対象外 |
| `h5py.File`（audit eventなし） | guardの有効中は差し替えて実行前に拒否し記録 |
| processの起動 | 許可したprogramだけ（shim、Python、git、bash。stubはlauncherのshellが起動する）。引数とcwdが禁止領域なら拒否。例外は規則の第1引数の固定文字列だけ（listがあれば使われない） |
| caseの`Config` | 起動前に全pathとlistの内容が合成領域にあることを照合。実`Config`がこの照合で拒否されることもcaseにした（pathの比較だけで開かない） |
| 規則の子process（`python -`） | hookの対象外。入力は照合済みの引数とlistだけ |
| launcherのshell | hookの対象外。stubなので実検査は起動しない。`cd`と`[[ -f ]]`の存在確認だけが実機pathに依存する |
| ライブラリのその他のnative I/O | **制限しない。** OS隔離ではなく、そう説明しない |

禁止領域は、従来の5領域に、実初期artifactのある`models/Stage5/work_dirs`を加えた。

**負例（`guard:`のcase）：** 合成の禁止領域だけを使う。絶対path、相対path、`..`、symbolic link、bytes path、`pathlib`、`os.open`、`scandir`、`listdir`、`h5py`（作成前に拒否）、未許可のprogram、引数、cwdを拒否し、同じprefixの別ディレクトリ、許可ファイル、exemptの引数を拒否しないことを確認する。**例外を握りつぶして正常終了するworkerでも記録に残ること**を、別processのprobeで確認する。

### 175.3 §174の記述修正と§173の訂正

- **§173.1のC-5は不正確だった。** 「`final`の全分岐に付く」と書いたが、`final_selection`の最初の`undetermined`・`pending`の分岐は代表を選ぶ前に止まるので、位置の項目を返さない。位置の項目が付くのは、代表を選んだ後の分岐である。採否ロジックは変更していない。
- **§173.2の0.05の説明を限定する。** 「3つのdoubleの平均はどの組合せでも0.05に一致しない」は、現行の計算（`math.fsum`の後に3で除す）についての事実である。数学的平均や別の平均アルゴリズムへ一般化しない。
- `checkpoint_hash_binding`でcoverageを整合させる操作は、合成fixtureの操作としてcaseの`values`に記録する。実データの来歴不一致を補正して通す手順にはしない。

### 175.4 変更ファイル

新規：`checks/dummy/s5_19_real_read_guard.py`。変更：`check_dummy_s5_19_input_check.py`、`check_dummy_s5_19_v3_selftest.py`、`check_dummy_s5_19_4e4_selftests.sh`（source記録）、`check_dummy_s5_19_acmp.py`、`s5_19_acmp_fixtures.py`、`s5_19_acmp_cases.py`、`s5_19_acmp_cases_cli.py`、`checks/real_h5/check_stage5_s5_19_v3.py`（source記録）。文書：4e-5計画（版4）、4e-4計画（版11）、本報告書、管理書、`FILES.md`。

`comparison.py`、比較CLI、catalog、閾値、V1・V2は今回変更していない。

### 175.5 次の依頼と境界

再監査を依頼する。CPU実行の可否は再監査後の判断で、コマンドはその後に提示する。未確定の事項は§173.5から変更がない。

A-CMP・追加入口caseのCPU実行、P1/P2の準備読取り、E1〜E4、GPU実行、正式学習は未承認で、実行していない。既存の受入、最終sourceでの再検証、H4の原因未確定の留保、internal_testの封印を維持する。

## 176. 管理回答：ACMP-R1〜R3再監査とCPU実行承認（2026-11-06 JST）

### 176.1 判定

S175、4e-5計画版4、4e-4計画版11、共通guard、追加入口case、A-CMPのsource記録・幾何境界case、関連launcherとV3のsource記録を確認した。**ACMP-R1〜R3は静的確認上解消と判断し、A-CMPの開発時CPU実行と、4e-4の追加入口caseを含むCPU合成検査への着手を承認する。** 新たな実行阻害事項は認めない。caseの実行成功や4e-4／4e-5の完了は、実行結果の確認後に判断する。

### 176.2 修正の確認

| 指摘 | 再監査結果 |
| --- | --- |
| ACMP-R1 | 共通guardがPythonのopen・ディレクトリ列挙を実行前に例外で拒否し、worker側も拒否記録を残す。pathを正規化し、h5py.Fileのwrapper、processのprogram・引数・cwd照合、親側での合成Configとlist内容の事前確認を追加した。guardの負例は合成領域に限定し、例外を握りつぶしたworkerの記録確認も追加。事後記録だけだった前回の実装から改善されている |
| ACMP-R2 | `check_dummy_s5_19_v1.py`、`check_dummy_geometry_cli_guard.py`と直接依存の9ファイルをA-CMPのsource記録へ追加。HARNESS_FILES 11件・CLI_FILES 9件のファイル実在も確認。V1・V2へA-CMP harnessを追加しない境界を維持 |
| ACMP-R3 | `mean_adjacent`が隣接floatを作れない場合はFixtureErrorとし、caseで`nextafter(0.05, ±inf)`との厳密一致を確認する。各seed 0.05の平均が上側へ丸まる対照も追加。比較本体・閾値・許容差は変更していない |
| 記述修正 | C-5の位置項目が代表選択後の分岐に付くこと、0.05の説明が現行のfsum後に3で除す計算に限ること、coverage整合が合成fixtureだけの操作であることを明記 |

今回の隔離は、合成Config・stub・事前照合と限定したhookを組み合わせた、対象caseのための制限として受け入れる。**OSによる全面的な隔離とは扱わない。** 規則の子process、launcherのshell、その他native I/Oがhookの対象外であるという計画の説明を維持する。固定listの`[[ -f ]]`は内容読取りではないが、実機pathの存在に依存するため、そこで停止したcaseを実行成功として扱わない。

### 176.3 実行範囲と提出物

実装チャットは本回答を管理書・計画の現行状態へ同期し、ユーザー向けのCPU実行コマンドを提示してよい。対象は次の2本とする。

- `checks/dummy/check_dummy_s5_19_acmp.sh`：自己検査を前提としたA-CMP 12 ID・67 caseの開発時確認。
- `checks/dummy/check_dummy_s5_19_4e4_selftests.sh`：既存caseと追加入口・launcher・guard caseを含むCPU合成確認。

新しいrunディレクトリへ記録し、実行コマンド、実際の終了code、source hash、case件数とstatus、収集完了、未実施・例外、stderrを提出する。A-CMPは自己検査成立・収集完了・全必須passを別々に確認する。4e-4は追加で件数が増えるため、旧306件との対応と新規caseの結果を示す。guardの拒否が正常なmain／worker経路で発生した場合、または想定外の実領域への到達が判明した場合は、原因を確認するまで先へ進めない。guard自身の負例で意図した拒否はこれと区別する。

失敗時はfixture・harnessの不備と比較ロジックの不備を分類し、閾値や期待値を結果へ合わせない。修正後は影響するcaseを再確認し、最終提出では対象sourceと結果の対応を示す。旧runを上書きしない。

この承認は合成CPU検査に限定する。P1/P2の準備読取り、実E1〜E4、実GPU検査、正式学習は承認していない。実Configと実データの組合せ、V-INF-2の実数値、V3成立、実ファイル27runの同時読取りも未確認のままとする。S19-6以降の最終sourceでの正式な再検証を免除しない。

### 176.4 管理側の確認記録

Python 8ファイルのAST構文確認、A-CMP／4e-4 CPU launcher 2本の`bash -n`、source記録対象の実在確認、`git diff --check`に問題なし。CPU合成caseそのもの、GPU、privateデータ読取り、学習は管理側では実行していない。今回の編集は報告書の本回答・版・状態・更新履歴のみである。既存受入、H4等の留保、internal_test封印を維持する。

## 177. §176の同期とCPU実行の手順（2026-11-06 JST）

§176を管理書、4e-5計画（版5）、4e-4計画（版12）へ同期した。コードは変更していない。実行前の確認は文書の同期だけで、合成caseは未実行である。

### 177.1 実行コマンド

承認された2本である（`Stage5`で実行）。§167で外側の`exit=`がログに残らなかったので、実際の終了codeをログへ追記する形にした。

```bash
cd /mnt/data/3d_projects/models/Stage5
bash checks/dummy/check_dummy_s5_19_acmp.sh 2>&1 | tee ../.tmp/log_261106_s177_acmp.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" | tee -a ../.tmp/log_261106_s177_acmp.log
bash checks/dummy/check_dummy_s5_19_4e4_selftests.sh 2>&1 | tee ../.tmp/log_261106_s177_cpu_4e4.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" | tee -a ../.tmp/log_261106_s177_cpu_4e4.log
```

| 項目 | A-CMP | 4e-4のCPU合成検査 |
| --- | --- | --- |
| 出力 | `.tmp/s5_19_verify/acmp_runs/<UTC>/` | `.tmp/s5_19_verify/cpu_4e4/<UTC>/` |
| 使うもの | 合成の表、合成のC0 run 1本、`diagnose-s519` | 合成H5、FX-STUB、記録専用のstub。launcherは固定listの存在を`[[ -f ]]`で確認する |
| 使わないもの | GPU、実データ | GPU、実データ（中身）、実interpreterでの実検査 |

旧run（`20261106T061522Z`）は上書きしない。

### 177.2 結果の報告（§176.3）

実行コマンド、実際の終了code、source hash、case件数とstatus、収集完了、未実施・例外、stderrを報告する。A-CMPは自己検査の成立、収集完了、全必須passを別々に確認する。4e-4は旧306件との対応と新規caseの結果を示す。

- 正常なmain・worker経路でguardの拒否が起きた場合、または想定外の実領域への到達が分かった場合は、原因を確認するまで先へ進めない。`guard:`の負例で意図した拒否とは区別する。
- `[[ -f ]]`で停止した`train_sh:`のcaseを実行成功として扱わない。
- 失敗は、fixture・harnessの不備と比較ロジックの不備に分類する。閾値や期待値を結果に合わせない。修正後は影響するcaseを再確認し、最終提出で対象sourceと結果の対応を示す。

P1/P2の準備読取り、E1〜E4、GPU実行、正式学習は未承認である。S19-6以降の最終sourceでの正式な再検証は免除されない。既存の受入、H4の留保、internal_testの封印を維持する。

## 178. A-CMPと4e-4のCPU合成検査の結果（2026-11-06 JST）

§176で承認された2本を、ユーザーが実機で実行した。**どちらも終了code 0で、A-CMPは67件、4e-4は385件がすべてpassした。初回の実行で、修正と再実行はない。** 対象は合成データとCPU stubである。結果の監査を依頼する。

### 178.1 実行

| 項目 | A-CMP | 4e-4のCPU合成検査 |
| --- | --- | --- |
| コマンド（`Stage5`で実行） | `bash checks/dummy/check_dummy_s5_19_acmp.sh 2>&1 \| tee ../.tmp/log_261106_s177_acmp.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" \| tee -a ...` | `bash checks/dummy/check_dummy_s5_19_4e4_selftests.sh 2>&1 \| tee ../.tmp/log_261106_s177_cpu_4e4.log; rc=...`（同じ形） |
| run | `.tmp/s5_19_verify/acmp_runs/20261106T072516Z` | `.tmp/s5_19_verify/cpu_4e4/20261106T072533Z` |
| 開始（UTC、JST） | 07:25:16、16:25:16 | 07:25:33、16:25:33 |
| 所要時間（ファイル時刻による） | 約17秒 | `input_check` 約36秒、V3 self-check 約80秒 |
| **実際の終了code（ログの`exit=`）** | **0** | **0** |
| 回数 | 1回 | 1回 |

環境はPython 3.11.15、CPU（`CUDA_VISIBLE_DEVICES`は空）である。旧run `20261106T061522Z`は上書きしていない。

### 178.2 A-CMP

| 確認 | 結果 |
| --- | --- |
| 自己検査の成立 | **成立**：128件pass、`status: pass`（SHA-256 `418a2ffd…f418`） |
| 収集完了 | **完了**：期待67、受信67。欠落、重複、未知、不正行、`problems`はいずれもなし |
| 全必須pass | **全pass**：pass 67、fail・error・inconclusive・needs_review・not_runはいずれも0 |
| invocation | 12件すべてexit 0 |
| caseの内部 | 全caseの`checks`にFalseなし |
| source | 1つのsource記録に62ファイル、`missing`なし。**現在のファイルと全件一致** |
| 共有の文字列 | `results.jsonl`に`/mnt/`、`.h5`、`/tmp`なし |

| ID | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 計 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| case | 9 | 9 | 4 | 1 | 11 | 7 | 7 | 4 | 4 | 2 | 3 | 6 | 67 |
| pass | 9 | 9 | 4 | 1 | 11 | 7 | 7 | 4 | 4 | 2 | 3 | 6 | 67 |

結果ファイルのSHA-256：`results.jsonl` `a25695ca…1129`、`invocations.jsonl` `4d0600af…df86`、`summary.json` `3f4181c1…a80a`。

**値の確認：** `geometry_0_05_boundary`の下隣は`0.049999999999999996`、上隣は`0.05000000000000001`で、§174のとおり厳密一致した。`checkpoint_hash_binding`は、`load_run`の記録に`the geometry record belongs to another evaluation`、manifest改変に`run_record_broken`を残した。

**A-CMP-12の経路：** 実ファイルの経路は、合成CLIのC0 run 1本と実`diagnose-s519`の3記録（e05、e10、e20）で`load_run`と`_geometry`を初めて通し、CLI本体の不備は出なかった。差替えは各caseに記録した（`shared_has_no_private`、`seed_stats_and_distributions`、`ranking_status_fields`のfixture経路で`load_run`）。

### 178.3 4e-4のCPU合成検査

| self-check | 旧run | 今回 | 追加 | 今回のpass | fail | `:raised` | `jsonl`のSHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `check_dummy_s5_19_input_check.py` | 194 | 259 | 65 | 259 | 0 | 0 | `02302597…4aeb` |
| `check_dummy_s5_19_v3_selftest.py` | 112 | 126 | 14 | 126 | 0 | 0 | `60bc5f04…a6fa3` |
| 合計 | **306** | **385** | **79** | **385** | **0** | **0** | |

**旧306件との対応：** 旧306件はcase名ですべて今回もあり、すべてpassである。名前が消えたcaseはない。

| 追加79件 | 件数 |
| --- | --- |
| `guard:`（guardの負例と対照。旧`guard:`5件はworker_guardで別物） | 21 |
| `main:`（`input_check`の`main()`とworker） | 15 |
| `main:`（V3の`main()`とworker） | 14 |
| `train_sh:` | 9 |
| `e4_sh:` | 8 |
| `v3_sh:` | 8 |
| `no_digest_computed:` | 3 |
| `launcher:` | 1 |

**§176.3の確認：**

| 事項 | 結果 |
| --- | --- |
| 正常なmain・worker経路でのguardの拒否 | **なし**。`main:nothing_refused_in_any_parent_or_worker`が両self-checkでpass（親の`violations`と、worker共通の記録ファイルの両方が空） |
| guardの意図した拒否 | 合成の禁止領域だけで発生。`guard:`の21件でpass。握りつぶすworkerの記録も`guard:worker_swallowing_it_exits_0_and_the_record_shows_it`でpass |
| 実領域への到達 | 親とworkerのPython経路・`h5py.File`では拒否の記録なし。結果ファイルに`/mnt/`、`.h5`なし。**規則の子process、launcherのshell、その他のnative I/Oはhookの対象外で、これは到達がないことの証明ではない** |
| `[[ -f ]]`での停止 | **なし**。`train_sh:`は引数の保持と子の終了codeまで9件すべてpassしたので、固定listの存在確認を通過している。これは実機にlistが存在することだけを示す |
| stderr | `input_check` 1,091 byte、V3 2,054 byte。PointNeXtの`FutureWarning`と推論の進捗表示だけで、`Traceback`、`Error`なし |
| source | `sources.txt`の16ファイルが現在のファイルと全件一致 |

### 178.4 この結果が示さないこと

| 事項 | 状態 |
| --- | --- |
| S19-6の正式な判定 | **示さない。** 開発時の実行である。`comparison.py`等を含む最終sourceで、V0の後に selftest → A-CMP → V1 → 回帰 を改めて行う。管理書の「A-CMP 0 pass」は正式な件数なので変更していない |
| 比較ロジックの正しさ全般 | 手計算の表で確認した分岐に限る。閾値の定数と境界は両側を確認したが、判定本体を故意に壊して検出力を測る試験は行っていない |
| V-INF-2の実数値、V3、実データの形式 | 未確認。CPU stubの結果は証拠にしない |
| 実`Config`と実データの組合せ、launcherの背後の実interpreter、固定pathの正しさ | 未確認 |
| 実ファイル27runの同時読取り | 未確認。fixture経路は`load_run`を置き換えている |
| 全面的な隔離 | OS隔離ではない（§176.2） |
| V1・V2 | 未実行。`comparison.py`、比較CLI、学習CLI、fixtureの変更後の実行は最終sourceで行う |

未完了の事項：P1・P2のscript（未実装）、E4の上限（未確定）、window不一致の集計（S19-11の必須報告、未実装）。

### 178.5 次の依頼と境界

本結果の監査を依頼する。計画の順序では、次は4e-4・4e-5の受入の判断と、S19-5（V0）である。受入と次工程の指示を待ち、着手していない。

P1/P2の準備読取り、E1〜E4、GPU実行、正式学習は未承認で、実行していない。4e-3の受入、最終sourceでの再検証、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 179. 管理回答：CPU合成結果の監査とS19-4実装段階の受入（2026-11-06 JST）

### 179.1 受入判断

S178、A-CMP run `20261106T072516Z`、4e-4 CPU run `20261106T072533Z`、対応する集約ログ・source記録を確認した。**S19-4e-5を受け入れ、4e-4の追加入口・launcher確認も受け入れる。既存の4a〜4d・4e-1〜3の受入と合わせ、S19-4全体を「実装・開発時確認の段階」として完了・受入とする。** 今回の結果に受入を妨げる不整合は見つからなかった。

S19-4の完了条件は、学習・推論・評価・保存・再開・比較ロジックと検証harnessが揃い、後続の検証を実行できる状態である。今回の受入は、最終sourceでのS19-6〜8の正式検証、実データでの成立性や性能改善、正式学習の完了・承認を意味しない。

### 179.2 保存記録から照合した内容

| 対象 | 管理側の確認 |
| --- | --- |
| A-CMP収集 | 現行catalogから期待集合を静的に取得し、12 ID・67 caseが重複なく全て存在することを照合。全67件passでsummaryと一致 |
| invocation | 12件全てexit 0。各行範囲の結果ID列と期待ID列が一致 |
| 自己検査 | 記録のsummaryは128件・pass、failed／missing／unknownは空 |
| A-CMP source | 全結果行で同一の62ファイルを記録し、現在の各ファイルから再計算したSHA-256と全件一致 |
| 4e-4 CPU | input_check 259件、V3 self-check 126件、計385件が重複なく全pass。各summaryと一致 |
| 旧306件との対応 | 旧run `20261106T061522Z`のcase名が全て残り、今回も全pass。追加は65＋14＝79件 |
| 入口・隔離 | 両self-checkの`main:nothing_refused_in_any_parent_or_worker`はpass。これをhook対象外のshell・規則子process・その他native I/Oの全面的な無読取り証明にはしない |
| 4e-4 source | `sources.txt`の16件は現在のファイルと全件一致 |
| 終了・stderr | 両集約ログに`exit=0`あり。4e-4の両stderrにTraceback／Errorなし |
| ファイルhash | A-CMP results=`a25695ca8f1f3922cc57465e04fe41545c1cab17de5c0158292595c3dcae1129`、summary=`3f4181c1036cb203e16dd596b52f9a2af99c6849aa22e97c12706358d04fb80a`。4e-4 input_check=`02302597ad0877560c3e5bc3271bfb396cc519e64a968456969b07480deb4aeb`、V3 self-check=`60bc5f0452ba6a68244a06afeec851a48a4d7a1b3dd4a0369d1e99dc79da6fa3`。S178と一致 |

開発時結果の成立を確認したので、同じsource・同じ目的での追加反復や、判定本体のmutation testを今回の受入条件には加えない。S19-6で最終sourceに対して予定された再検証は別である。

### 179.3 S19-4全体の受入範囲

| 部分 | 受入の根拠・範囲 |
| --- | --- |
| 4a〜4d | §25・§29・§35・§41の既存受入を維持。今回の比較ロジック修正は§170〜176の監査と今回のA-CMP結果を追加の根拠とする |
| 4e-1・2 | §45・§49の既存受入を維持。後続変更後の正式V1はS19-6で確認する |
| 4e-3 | §155の受入を維持。初回V2の15 inconclusiveだけを現行状態として表示しない。旧結果を新しい合格へ読み替えることもしない。H4等の留保は継続 |
| 4e-4 | 入力検査・V3 harnessの実装と、既存306件および追加79件のCPU合成確認を受入。実E1〜E4・V3成立は未確認 |
| 4e-5 | 比較ロジック・CLI修正、A-CMP harness、開発時67件の合成検証を受入。実ファイル27runの同時読取りや実結果への適用は未確認 |

### 179.4 次工程と文書同期

**次はS19-5（V0）の全体静的監査へ進んでよい。** 実装チャットは監査対象の変更一覧、Policy・検証仕様との対応、fixture・期待ID・出力形式、実行済みrunと対象source、後続残作業を整理する。管理側で全体差分を監査し、指摘解消とsource固定を確認する。今回の部分監査をV0完了には代えない。

現行管理書の進捗表S19-4行に「4e-4〜4e-5未着手」「V2・V3・A-CMP未実行」等の古い記載が残っている。実装チャットは本回答を受け、**進捗表・現行状態・4e-4／4e-5計画・索引を同期する。** 開発時A-CMPは67件pass、正式S19-6は未実施と分ける。V3についてもCPU self-checkと実V3を分ける。過去の報告節は履歴として保存し、現行状態だけを更新する。

| 後続残作業 | 完了・判断が必要な時点 |
| --- | --- |
| P1/P2の準備script | 準備読取りの実行承認前に実装・監査。実データを読まない設計・準備と、実読取りの許可を分ける |
| E4の時間等の上限 | 実E4実行前に固定し、別承認を得る |
| window不一致の集計 | S19-11の必須報告として実装・集計・受入。採否条件へ追加しない |
| 最終sourceでの正式検証 | V0の後、selftest→A-CMP→V1→回帰、V2、準備読取りとpins固定を経たV3／E4を、それぞれの承認単位で確認する |

後続scriptの追加や共有コード変更がsource集合・実行経路へ影響する場合は、固定済みsourceとの差と再検証範囲を確認する。P1/P2未実装等を隠して「以後コード変更なし」と宣言しない。これはS19-4の既承認範囲の受入を取り消すものではない。

### 179.5 留保・実施記録

P1/P2の準備読取り、E1〜E4、GPU実行、正式学習は今回承認していない。最終sourceでの正式検証、実Config・実データ・実interpreterの接続、V-INF-2の実数値、V3成立は後続で確認する。H4の原因未確定、旧結果の留保、internal_test封印を維持する。

管理側では保存JSON／JSONL・ログの読取り、case集合・件数・invocationの照合、sourceと結果ファイルのhash再計算を行った。検証スクリプト、CPU合成case、GPU・学習の再実行は行っていない。本追記は報告書の版・状態・更新履歴を含む文書変更だけである。

## 180. S19-5（V0）監査資料の提出（2026-11-06 JST）

§179を確認し、[V0監査資料](stage5_s5_19_v0_audit_package.md)と[source候補](stage5_s5_19_v0_source_candidate.sha256)（88ファイル）を作成した。§179を管理書の進捗表・現行状態、4e-4計画（版14）、4e-5計画（版7）、`FILES.md`へ同期した。**コードは変更していない。** 集計はリポジトリからの機械的な取得で、検証は実行していない。実データは読んでいない。V0の監査を依頼する。

### 180.1 §179.4の項目と資料の対応

| 項目 | 資料 |
| --- | --- |
| 監査対象の変更一覧 | §1、§2 |
| Policy・検証仕様との対応 | §3（実装とPolicy、43 IDの表を生成）。A-CMPは4e-5計画§5 |
| fixture・期待ID・出力形式 | §0、§3、§4、§5 |
| 実行済みrunと対象source | §6、付録 |
| 後続残作業 | §8（「以後コード変更なし」とは宣言しない） |

### 180.2 確認できた静的な整合

catalog（SHA-256 `cf1da5ceed57…`）は43 ID・V1 229、V2 122、V3 4、A-CMP 67 caseで、検証仕様のID集合と一致した。V1・V2の全IDにcase実装がある。`*s5_19*`の全Pythonと全shellの構文確認、`git diff --check`に問題はない。§4.2とcatalogの差は`V-CAP-2`の「V3任意」だけである。

### 180.3 判断を依頼する点

| ID | 事項 | 提案 |
| --- | --- | --- |
| **V0-1** | S19-4e-3以降のコードが未コミットで、sourceを固定できない | 指摘の解消後にcommitし、revisionとhash一覧を固定する |
| **V0-2** | source記録の外に直接の依存がある。どの記録にもないものが8件あり、`stage5/training/losses.py`（`s519/loss.py`が使う）やDatasetの依存を含む。V3は`stage5/s519/`の一部しか列挙していない | V1の`CODE_FILES`へ追加し、V3は`stage5/s519/*.py`の全部を使う。全runの再実行の前なので今が最も安い。**コードは未変更で、回答を待つ** |
| **V0-3** | §170 K2の順序に`check_dummy_s5_19_4e4_selftests.sh`がない。正式入口の確認A・B、確定記録、launcherの確認は、最終sourceで実行されない可能性がある | S19-6を selftest→A-CMP→4e-4自己検査→V1→回帰 とする |
| V0-4 | 履歴・診断scriptの扱い | 変更せずcommitし、再実行しない |
| V0-5 | `V-CAP-2`の「V3任意」 | catalogのとおり含めない |

V0-2の調査は1段の直接importに限る。2段以上の依存と`external/`の内部は調べていない。

### 180.4 境界

本資料の提出はV0の完了ではない。P1/P2の準備読取り、E1〜E4、V1・V2の正式実行、GPU実行、正式学習は未承認で、実行していない。4e-3の受入、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 181. 管理回答：V0-1〜5とコミットの扱い（2026-11-06 JST）

### 181.1 確認範囲と結論

S180、V0監査資料、source候補、V1／V2のsource定義、学習loss・Datasetの直接importを確認した。source候補88ファイルのhashは現在の作業ツリーと全件一致する。ただし依存の抜けは残っており、**候補の一致を最終source固定やV0完了とは認定しない。** 今回は判断事項への回答であり、S19-1〜4全差分のV0監査を完了したという意味ではない。

### 181.2 V0-1〜5への回答

| ID | 判断 | 条件・次作業 |
| --- | --- | --- |
| **V0-1** | **最終固定は指摘解消後とする案を採用。ただし今回、現状保存のコミットを先に行ってよい。** | S19-4受入までのコード・文書・履歴scriptとV0資料・本回答を保存する。これはV0修正前の基点で、実行承認や最終固定ではない。V0-2等の修正・全体監査後に別commitで最終revisionとhash集合を固定する。候補一覧は現状ではcandidateのまま保持する |
| **V0-2** | **source記録の補強を採用し、実装・構文／静的確認への着手を承認する。** | V1の`CODE_FILES`に指摘8件と段階間で漏れていた直接依存を加える。V2とA-CMPへの継承を確認し、V3は`stage5/s519/*.py`全体を記録する。V3固有の直接依存も点検する。source集合の変更前後を提示し、候補一覧と資料を再生成する。記録対象の欠落を`missing`のまま固定しない。修正後のコード監査を経てV0を継続する |
| **V0-3** | **採用する。** S19-6の正式順序を **selftest→A-CMP→4e-4自己検査→V1→回帰** とする | 最終sourceでinput_check・確認A/B・確定記録・入口・launcherも確認する。4e-4自己検査は43 IDやA-CMPの67 caseへ混ぜず、独立した結果として管理する。CLI／E4の直前に同検査を毎回走らせる新gateは加えない。S19-6の受入で対象source・自己検査結果・全case・終了codeを照合し、以後の変更が影響する場合だけ再検証範囲を判断する |
| **V0-4** | **履歴・診断scriptは現状を保存し、再実行しない案を採用する。** | 現行fixtureで過去と同じ結果を再現できるとは説明せず、過去runと記録されたsourceを証拠とする。ただし現在の正式経路から利用されるものは履歴扱いで除外しない。例えばE2が使う`video_scale.py`、V2の参照backward等の現役依存はsource固定・監査対象に残す |
| **V0-5** | **V-CAP-2をV3へ追加しない案を採用する。** | catalogのV2 9 caseを維持し、V3はV-KEY-2の1 caseとV-INF-2の3 caseのままとする。任意枠を今回は選ばない判断を現行資料へ明記する。V2の合成容量・時間測定を実データの所要時間や資源保証へ一般化しない |

### 181.3 source固定の補足

V0-2で確認したのは直接importの範囲であり、推移的な全依存やexternal内部まで漏れがないことを証明したわけではない。V3がV1・V2のsourceを再確認しても、その一覧外の変更を検出する保証はないため、資料の「実害はV1・V2の共通の抜けに限られる」は保証として扱わず、確認範囲と未確認範囲の説明へ直す。外部依存は既存のrevision・環境記録との対応をV0で確認する。新しい包括的な依存解析基盤の開発までは要求しない。

固定は、コードのrevision、対象path集合、各hash、fixture・期待ID・出力形式を対応させる。commitはファイルhash確認の代替ではなく、逆に未コミットというだけで既にhashで特定された開発時結果を無効にはしない。旧runのsource記録は変更しない。

commit自身のSHAをそのcommit内に書こうとせず、commit後のSHAを次の記録または監査結果へ記載する。将来のpins記入・P1/P2 script・window不一致集計の追加は、変更時に記録集合との交差と影響を確認する。「新規ファイルなら常に無影響」とは一律に判断しない。

### 181.4 次の順序と境界

1. 現状保存のコミットをユーザーが実行する。
2. 実装チャットはV0-2を実装し、V0-3の順序、V0-4／5の扱いを管理書・計画・監査資料・索引へ同期する。
3. 更新差分とsource集合を監査し、全体静的監査の残指摘を解消して最終sourceを固定する。
4. S19-6以降は各段階の実行承認を受けて進む。

今回、コード変更や検証の実行は行っていない。V1・V2・A-CMP・4e-4自己検査の正式実行、P1/P2の準備読取り、E1〜E4、GPU実行、正式学習は未承認。S19-4受入、H4等の既存留保、internal_test封印を維持する。

## 182. V0-2の修正とV0-3〜5の同期（2026-11-06 JST）

§181を確認した。保存commitは`2e47da7`である。V0-2を修正し、V0-3〜5を管理書、4e-4計画（版15）、4e-5計画（版8）、[V0監査資料（版2）](stage5_s5_19_v0_audit_package.md)、[source候補](stage5_s5_19_v0_source_candidate.sha256)（98ファイル）へ同期した。**確認は`py_compile`、`bash -n`、ASTのimport走査だけで、検証は実行していない。** 実データは読んでいない。source集合の監査を依頼する。

### 182.1 V0-2の修正（資料§7.1）

| 記録 | 変更前 | 変更後 |
| --- | --- | --- |
| V1 | 52 | 74 |
| V2 | 63 | 82 |
| A-CMP | 62 | 75 |
| V3 | 30 | 89 |
| 4e-4（`sources.txt`） | 16 | 93 |

- V1の`CODE_FILES`を1か所の正とし、V2、A-CMP、V3は継承する。追加した22件は、指摘の8件と段階間の漏れ、`external/`の`build.py`と`base_seg.py`（`runtime.SOURCE_FILES`に既にある）である。
- V3は自身のファイル＋V2の全一覧とし、`stage5/s519/*.py`全部を含む。4e-4の`sources.txt`はlauncherがV3の定義から生成する。
- **`missing`の拒否：** `vc.summarize`が`sources_missing:<件数>`を問題として収集不完全にする。V3は実データを開く前のgateでも拒否する（`sources_present`）。`missing`のまま固定する経路はない。
- 変更したのはsource一覧の定義、`vc.summarize`、V3のgate、自己検査のcase（`R:summary_refuses_a_missing_source`、`parent:a_listed_source_missing_opens_nothing`）である。**比較・学習・推論の本体は変更していない。**

**確認した範囲：** ASTによる、リポジトリ内で解決できるimportの推移的な走査で、修正後はV1、V2、V3の記録の外に出るファイルがない。A-CMPの外に残る`s5_19_v1_cases_*`は`v1.registry()`の中だけのimportで、A-CMPは呼ばない。

**確認していない範囲：** `openpoints.*`の内部、動的なimport、データファイル、インストール済みパッケージ。資料§7の「実害はV1・V2の共通の抜けに限られる」は、§181.3に従って削除した。

### 182.2 新たに分かったこと：`external/`はリポジトリのcommitで固定されない

**`Stage5/external/`は`Stage5/.gitignore`で除外され、独自の`.git`を持つ。** commitはbackboneのコードを固定しない。ファイルhashで記録するのは3ファイルだけで、残りはrevisionの記録と対応させる必要がある（§181.3の外部依存の確認）。

| 対象 | 今回の読取り（このworkspace） | 基準との対応 |
| --- | --- | --- |
| PointNeXt | `b7ec10fd8b9acdb1c3b18e557f0d3465eb919164` | 一致 |
| OpenPoints | `c237b59d1f6ca65d66bb53abed19434a2aa09eee`、変更なし | 一致 |
| pointer | `openpoints`は` M` | 基準の「pointer `db31e0d`とtree同一」と整合。treeの同一性は今回確かめていない |
| 未追跡 | `openpoints_failed_submodule/`、`weight/` | importの経路に入るかは調べていない |

**提案：** S19-6以降の各段階の前に、資料§1.1のコマンドでrevisionを実機で確認し、記録する。自動照合は実装しない（§181.3）。判断を依頼する。

### 182.3 同期の内容

| ID | 反映 |
| --- | --- |
| V0-1 | 保存commitと最終固定を分けて記載した。候補はcandidateのまま |
| V0-3 | S19-6の順序を selftest→A-CMP→4e-4自己検査→V1→回帰 に更新した（管理書、4e-4計画§9、4e-5計画§7）。独立の結果として管理する |
| V0-4 | 履歴と現役の依存を分けて記載した |
| V0-5 | V-CAP-2をV3へ追加せず、任意枠を今回選ばないことを記載した（管理書、4e-4計画§1、資料§7） |
| §181.3 | 資料§8を「新規ファイルなら常に無影響」としない表現へ改めた |

### 182.4 開発時の結果との関係

修正でA-CMP run（62ファイル中4）と4e-4 run（16ファイル中3）の記録と現在のsourceに差が出た。**差はsource定義と自己検査で、受入は当時のsourceに対して維持される。** 正式な検証はS19-6以降である。修正した定義そのものの動作は、最終sourceの実行で初めて確認される。

### 182.5 次の依頼と境界

更新差分とsource集合の監査、全体静的監査の残指摘の提示を依頼する。解消後に別commitで最終revisionとhash集合を固定する。P1・P2のscriptは未実装である。

V1・V2・A-CMP・4e-4自己検査の正式実行、P1/P2の準備読取り、E1〜E4、GPU実行、正式学習は未承認で、実行していない。S19-4の受入、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 183. 並行作業の結果の確認と統合（2026-11-06 JST）

再監査待ちの間に別チャットで行った調査と下書きの結果（[並行作業報告](stage5_s5_19_parallel_work_report.md)版4）を確認し、統合した。**本節のコード変更はない。** 並行作業の結果は受入でも正式な検証でもない。再監査の材料として提出する。

### 183.1 本チャットで独立に確認したこと

並行作業報告をそのまま転記せず、次を確かめた。読み取りと集計だけで、検証は実行していない。

| 対象 | 結果 |
| --- | --- |
| source候補 | 98件すべて`sha256sum -c`でOK。§182の提出時から変わっていない |
| 実機ログ `.tmp/log_261106_parallel_selfchecks.log` | SHA-256 `3c6adda9…`が一致（3,563 byte）。3本ともexit 0、17＋3＋16＝36 case、failed 0。Traceback、warningなし |
| 下書き6ファイル | SHA-256が報告と一致。`py_compile`、`bash -n`成功。更新時刻はログ（09:08 UTC）より前で、ログと現在のsourceは矛盾しない。ただしログにhashはない |
| 下書きの記録との交差 | 新規6ファイルはどのsource記録にも入らず、`stage5/s519/`は21ファイルのまま |
| P2の順序 | `verify_checkpoint`、`verify_run_contract`の後に`torch.load`する。pinsへ書く経路はない（hashのみ） |
| H4の集計 | `summary.json`から再計算し、54行、ID別26・21・4・2・1、unit別32・7・5・5・3・1・1、経路Q 34・R 20、比の最小1.51・中央値1.75・最大3.77が一致 |
| tree | `db31e0d`と`HEAD`の差分は空 |
| `openpoints_failed_submodule/`、`weight/` | Pythonファイル0件 |
| native拡張 | `subsample.py:8`のimport、`.gitignore:22`の`build/`、`build/`内の`.so`を確認 |
| D-03、D-08、D-09、D-12、D-18 | コードで確認し、報告のとおり |

**確かめていないこと：** A2の62／187 moduleの数の再計算、A1の全行の照合、D-系のその他、下書きscriptの全行。**コード監査の代わりにならない。**

### 183.2 これまでの報告の訂正

| 箇所 | 誤り | 正しい内容 |
| --- | --- | --- |
| §171.2、§173.1、4e-5計画（版2〜8）、`comparison.py`のコメント | `parameters`の値を「総数」と書いた。**§170.4は総数か追加数かを誤記しないよう求めていた** | `measured.total`は`module_parameter_counts`が`s519_context`だけを数える**追加parameter数そのもの**である（C0は0）。判定には影響しない。計画は訂正した。コメントの修正はコードの変更なので未適用（D-12） |
| §182.1 | 「`build.py`と`base_seg.py`（`runtime.SOURCE_FILES`に既にある）」 | `runtime.SOURCE_FILES`にあるのは`base_seg.py`と`pointnext.py`で、`build.py`はない（D-18） |
| §182.2 | treeの同一性は確かめていない | 同一である（tree `42834d41…`、差分なし） |
| §182.2 | 未追跡のものがimport経路に入るかは調べていない | 入らない |

### 183.3 並行作業の結果

| 作業 | 結果 | 状態 |
| --- | --- | --- |
| Policyとコードの照合 | 数値、preset、初期化、loss、更新、評価、採否の式に矛盾は見つからず、記録の不足と優先順の疑問を一覧にした。**未読の範囲がある**（並行作業報告§1.3） | 全体監査の代わりではない |
| `openpoints.*`の依存 | 到達62／187 module。hashの対象は3ファイルで、残りはrevisionに依存。**native拡張の`pointnet2_batch_cuda`はhashでもrevisionでも固定されない** | 静的確認。実機の読込み先は未確認 |
| H4の集計 | 条件別、unit別に集計した。**原因は未確定のままで、§155の判断は変わらない** | 参考 |
| 記録と資源計画 | 理論量は一致。起動時間とpeak RSSは今の記録から取れない。V2の合成測定は実データの保証に使わない | 見比べのみ |
| P1/P2の下書き | script、launcher、合成の確認。合成16 case pass | **未受入。実読取りとlauncherは未実行** |
| window不一致の下書き | 集計script、合成17 case、実際の`split_metrics`との結合3 case pass | **未受入。実結果には未適用** |
| E4の上限 | 合計サイズの確認手順と見積りの式まで。値は決めない | 未実行 |

合成の確認で通っていない経路（launcher、実processの`worker_main`、既定の契約解決とcheckpoint読込みなど）は並行作業報告§6.4にある。P1/P2は実読取りで初めて通る経路があるので、失敗しても自動で再実行しない。

### 183.4 ユーザーの判断（結果の伝達）

J-1〜J-12は、並行作業中にユーザーが推奨を採用した（並行作業報告§9）。Policyは変更していない。

| ID | 内容 | 反映 |
| --- | --- | --- |
| J-1 | 外部依存（revision 2つ、`openpoints`の解決先、native拡張のpathとSHA-256）を、S19-6以降の各段階の前に実機で確認し記録する | 監査資料§1.1、§9、管理書 |
| J-2 | 正式な段階はcommit済みでdirtyでない状態で始め、`git_dirty`を受入で確認する | 監査資料§9、管理書 |
| **J-3** | C2対C1で、数値条件を満たし、あるepochが`deteriorated`、別のepochが`undetermined`なら`undetermined`とする。数値条件が不成立なら`not_satisfied`のまま | **未適用。** §183.5 |
| **J-4** | 比較CLIで同seedの`training_contract_sha256`、同presetの`active_sha256`の一致を確認して不一致で停止し、コードの一致は共有JSONに要約する | **未適用。** §183.5 |
| J-5〜J-7 | P1はhashのみ、provenanceは複製しない、過去のhashは実行承認で固定して渡す | 下書きと4e-4計画に反映 |
| J-8 | 下書きの合成の確認は独立に管理し、V0-3の順序、43 ID、A-CMPに混ぜない | 管理書 |
| J-9 | window不一致の共有は集計のみで、動画別の行はprivateのみ | 下書きに反映 |
| J-10 | E4の`R_hash`を測らず、合計サイズから保守的に実行承認で上限を決める | 並行作業報告§6.3 |
| J-11 | 並行作業の補助の実行の追認 | 記録のみ |
| J-12 | 退化の開始時点、補助bestなどの表は比較CLIを変えず、S19-11の集計scriptで作る | 残作業 |

### 183.5 判断をお願いする点

**J-3、J-4の適用の時期。** どちらも`comparison.py`と比較CLIを変えるので、source候補の再生成と監査が必要である。§182の提出後の変更になる。

**提案：再監査の前に適用し、§182の差分とまとめて一度に監査する。** 別々に監査すると同じファイルを二度見ることになる。修正案は並行作業報告§9.2にあり、未適用で`py_compile`も未実施である。J-3は§37・§38で受入済みの扱い（既知の値で成否が決まるものは`not_satisfied`）の一部を変えるので、管理側の確認を明示して受けたい。J-4は、A-CMPの合成runが条件を満たすかを確認する必要がある。

**同時に直すか判断してほしい差異：** D-12（コメントの誤り）は同じファイルなので一緒に直すことを提案する。

### 183.6 差異の一覧（並行作業報告§7、すべて未修正）

| 重要度（暫定） | ID | 内容 | 扱いの提案 |
| --- | --- | --- | --- |
| 中 | D-01、D-07 | native拡張と`external/`のrevisionがrunの記録にない | J-1の手順で対応。コード変更なし |
| 中 | D-02 | 比較CLIが27 run間の契約・構造・コードの一致を見ない | J-4 |
| 中（疑問） | D-03 | C2対C1の、失敗と未定義の優先 | J-3 |
| 中 | D-08、D-09 | runの`source_sha256`は34ファイルで範囲が狭い。V3にdirtyの確認がない | J-2の手順で対応。コード変更なし |
| 低 | D-04、D-13、D-14、D-15 | 変更設定の来歴、LR、起動時間、peak RSSの記録 | 全体監査で判断。`runtime.py`、学習CLIの変更はsource全体に及ぶ |
| 低 | D-05、D-06 | 退化の記録、共有の表 | J-12 |
| 低 | D-10、D-11 | 4e-4計画の文言 | **本節で計画を修正した** |
| 低 | D-12 | `comparison.py`のコメントの誤り | §183.5 |
| 低 | D-16、D-19 | GBとGiBの混在、資料§3の節の省略 | 全体監査で判断 |
| 低 | D-17 | `git status`の副作用 | **資料§1.1を修正した** |
| 低 | D-18 | §182の記述 | **§183.2で訂正した** |
| 低 | **D-20**（統合時に確認） | 4e-4計画§4.2、§7は完全な記録に`bound_to`の生値を挙げるが、`make_record`にも`input_check`にもない | 計画に注記した。読まない現行の実装で問題ないかを全体監査で確認してほしい |

### 183.7 同期した文書と次の工程

監査資料（版3）、4e-4計画（版16）、4e-5計画（版9）、管理書、`FILES.md`（並行作業報告の記載のみ。下書き6ファイルは受入後に追加）を更新した。`Stage5/`のファイルは本節で変更していない。

**下書きと並行作業報告は未コミットである。** `prov.git_state`の`dirty`はcommitまで真になる。正式な段階の前にcommitが要る（J-2）。

次は、§183.5の判断、J-3・J-4の適用（判断された場合）、§182と合わせた再監査、全体静的監査の残指摘の解消、別commitでの最終固定である。開発時のA-CMP・4e-4 runはV0-2の修正前のsourceに対するもので、修正後の定義はまだ実行していない。

V1・V2・A-CMP・4e-4自己検査の正式実行、P1/P2の準備読取り、E1〜E4、GPU実行、正式学習は未承認で、実行していない。S19-4の受入、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

### 183.8 管理回答：S182と更新文書の再監査結果（2026-11-06 JST）

**記録の対象・時点：** 本項は、管理チャットが先に回答したS182時点の再監査結果を収録する。追記時には並行作業の統合を記した既存§183とJ-3／J-4適用の§184が存在するため、両節を保持してここへ追記した。以下のhash照合・構文確認はS182監査時点のものであり、§183の並行作業全体や§184の新しいコード差分を監査・承認した記録ではない。

#### 183.8.1 確認結果

S182、更新された監査資料・計画・管理書、関連するsource定義・集計・gateのコード差分を確認した。**V0-2のsource記録補強とV0-3〜5の同期は妥当と判断する。** S182時点の候補98ファイルのhashは全件一致し、変更Python 7ファイルのAST構文確認、4e-4 CPU launcherの`bash -n`、`git diff --check`に問題はなかった。検証スクリプトの実行はしていない。

#### 183.8.2 最終固定前の補足

| 項目 | 管理回答 |
| --- | --- |
| 外部依存の確認手順 | 手動確認案は採用可能。ただしrevisionだけでは未コミット変更を検出できないため、PointNeXt側の`status --short`も記録する。OpenPoints側の状態確認も維持する。未追跡ディレクトリについては実際のimport先への影響を正式実行前に確認・記録する |
| OpenPointsのtree一致 | 管理側でも`c237b59…`のHEADと`db31e0d`のtreeを読み取り、両者が`42834d4120c6bd7ba8d767651cbd83acc92af9d8`で一致することを確認した。S182時点の資料の「今回未確認」は更新可能。実機でも対象revision・作業ツリーの対応を確認する |
| 監査資料§2の旧集計 | 保存commit前の「未追跡22件」等が残っていたため、現時点へ再集計するか、過去時点の集計であることを明記する。保存commit後の作業ツリーと混同しない |

上記はS182への回答である。既存§183.1〜2ではtree一致や未追跡ディレクトリ等について追加調査・訂正が報告されているため、次の統合監査ではその対応を照合し、既に解消した確認を重複要求しない。ただし今回の追記だけで、並行作業の全所見・下書き・§184の修正を受け入れたとは扱わない。

#### 183.8.3 判定と次工程

**V0全体の完了と最終source固定は、まだ承認しない。** 今回確認したのはS182の更新差分であり、全体静的監査と補足事項の確認が残る。§184までの新しい変更を含めて、対象source候補と文書の整合を改めて確認する必要がある。

S19-4の受入、H4等の既存留保、internal_test封印を維持する。正式CPU・GPU検証、P1/P2の準備読取り、実E1〜E4、正式学習への新たな実行承認は与えていない。本追記は報告書だけの変更であり、コード・source候補を変更していない。

## 184. J-3、J-4の適用（2026-11-06 JST）

ユーザーの判断（§183.5）に基づき、J-3とJ-4を適用した。**確認は`py_compile`と未使用import・未定義名の簡易検査だけで、修正もcaseも実行していない。** 実データは読んでいない。§182、§183とまとめて再監査を依頼する。

### 184.1 修正

| ID | ファイル | 修正 |
| --- | --- | --- |
| **J-3** | `stage5/s519/comparison.py`の`c2_extra_effect` | 数値条件の不成立 → `not_satisfied`、次に未定義 → `undetermined`、次に失敗 → `not_satisfied`の順にした。**数値条件を満たし、あるepochが失敗、別のepochが未定義の場合だけ、`not_satisfied`から`undetermined`に変わる。** 失敗は`non_deterioration_vs_c1`に残る |
| **J-4** | `compare_stage5_s5_19_runs.py` | `check_run_consistency`：同seedの`training_contract_sha256`、同presetの`active_sha256`の不一致で停止し、欠けたrunは差異としない。`code_summary`：`attempt_start`の`git`から、attempt数、異なるheadの数、dirtyの数、revisionのないattempt数を共有JSONの`code_consistency`へ出す。件数だけで判定はしない |
| D-12 | `comparison.py`のコメント | `parameters`を追加parameter数と正した。**§183.5で提案し、明示の回答はなかったが、同じファイルで判定に影響しないので合わせて直した。** 不要なら戻す |

閾値、catalog、12 ID・67 case、Policyは変更していない。§9.2の修正案からの差は、件数の項目名を確定したことだけである。

### 184.2 追加した確認（case数は変わらない）

| case | 追加した内容 |
| --- | --- |
| `A-CMP-9:c2_undetermined_vs_c1` | epoch 5が失敗、epoch 10が未定義で`undetermined`、失敗の保持、数値条件が不成立なら`not_satisfied` |
| `A-CMP-12:identity_mismatch` | seedの間で契約が違うのは正常、同seedの契約の不一致と同presetの構造の不一致で停止し共有JSONなし、欠けたrunは差異としない、コードの違いは止めず件数を出す、実ファイルのrunが確認に必要な値を持つ |

§183.5の懸念（A-CMPの合成runが条件を満たすか）は、次のように扱った。fixtureの表は`identity`を持たないので確認の対象外で、既存のcaseは影響を受けない。実ファイルの経路はrunが1本なので不一致が起きない。**J-4の不一致の判定はfixtureの値でだけ確認する。実ファイルのrunの間で値が期待どおり一致することは、正式な学習のrunで初めて確かめられる。** `build_training_contract`がpresetを含まず、`active_record`がseedを含まないことはコードで確認した。

### 184.3 source候補

98ファイルの集合は変わらない。hashが変わったのは`checks/dummy/s5_19_acmp_cases.py`、`checks/dummy/s5_19_acmp_cases_cli.py`、`compare_stage5_s5_19_runs.py`、`stage5/s519/comparison.py`の4件で、source候補と監査資料の付録を再生成した。**candidateであり固定ではない。**

### 184.4 次の工程と未確定の事項

- 再監査：§182のsource集合、§183の統合、本節の修正。**J-3は§37・§38で受入済みの扱いの一部を変えるので、確認をお願いする。**
- 全体静的監査の残指摘の解消の後、別commitで最終revisionとhash集合を固定する。
- **V0-2、J-3、J-4の修正後の定義は一度も実行していない。** 開発時のA-CMP・4e-4 runはいずれも修正前のsourceに対するものである。

V1・V2・A-CMP・4e-4自己検査の正式実行、P1/P2の準備読取り、E1〜E4、GPU実行、正式学習は未承認で、実行していない。S19-4の受入、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 185. 管理回答：S182〜S184・並行作業を含む統合再監査（2026-11-06 JST）

### 185.1 対象・確認方法・総合判定

S182のsource補強、既存S183（S183.8の限定監査を含む）、S184のJ-3／J-4、並行作業報告、V0監査資料・候補一覧、4e-4／4e-5計画・管理書、および関連する変更コードと新規下書き6ファイルを照合した。並行作業のD-01〜20とJ-1〜12は、以下の回答で扱いを整理する。

**J-3の改定とJ-4の方針は受け入れる。ただしコード修正と文書同期が必要であり、V0完了・最終source固定は承認しない。** 下書き6ファイルの正式受入も保留する。今回の静的監査は本体の全経路を実行して保証するものではなく、並行作業報告§1.3・§13の未確認範囲を解消済みとは扱わない。

今回の確認結果：

- 変更・新規Python 16ファイルのAST構文確認、shell 2ファイルの`bash -n`、`git diff --check`に問題なし。
- 現在のsource候補98ファイルは全件SHA-256一致。候補の整合確認であり、固定・動作合格ではない。
- `.tmp/log_261106_parallel_selfchecks.log`は3,563 bytes、SHA-256 `3c6adda95f97e013848890a86946668b2fa9510246b400d3610e63d34c982f5a`。17＋3＋16＝36 caseのpassと3コマンドのexit=0を確認した。ただし実行時source hashがログにないため、現在の下書きへの厳密な帰属は未確定。
- 管理側では検査スクリプトの動作実行、GPU・実データ読取り・学習を実施していない。旧A-CMP／4e-4の合格をS182・S184の変更後の合格へ読み替えない。

### 185.2 最終固定前に修正する事項

| ID | 重要度 | 確認結果・必要な対応 |
| --- | --- | --- |
| V0-R1 | 高 | `s5_19_acmp_cases_cli.py::_identity_mismatch`で、別名runの終了コードを受けた`other_code`が後続の同名関数定義で上書きされ、`other_out`もコード差異確認の出力へ上書きされる。最後の`any_other_directory_stops`は関数と整数2を比較するため必ず偽となる。終了コード・出力先・fixture変更関数を別名にし、元の「別名runを拒否し共有JSONを作らない」検査と、新しいコード差異集計検査の両方を維持する。期待値を緩めない |
| V0-R2 | 中 | `compare_stage5_s5_19_runs.py::code_summary`の`dirty_attempts`はheadがある`known`だけを数えるため、`head=None, dirty=True`を集計から落とす。dirty件数は全attemptの明示的な`dirty=True`を数え、revision欠落と独立に報告する。dirty不明をcleanと解釈させないよう、不明件数または明確な説明も付ける。head不明＋dirty真、dirty不明を含む合成確認を追加する。件数を自動採否に使わないJ-4の方針は維持 |
| V0-R3 | 中 | D-04をコードでも確認した。`train_stage5_s5_19.py`の通常resumeでは`changed_settings`が表示だけでquiet時に残らず、epoch 1完了前の再開始では`check_resume_settings`の戻り値を捨てる。Policy §7.2.5の変更来歴として不足する。許容された設定変更をattemptへ永続記録する最小修正を行い、新規開始・通常resume・epoch 1前の再開始で確認する。finalize-onlyも含め各経路の記録要否を明示し、未定義変数を生じさせない。表示verbosityに依存しないことを確認する |

修正後は影響するsource hash・候補一覧・監査資料を同期する。case数を維持するか追加するかは実際の変更に合わせて明記し、修正前の合格ログで代用しない。V0-R3は学習計算方式の変更を求めるものではなく、既存契約の来歴を満たす限定修正である。

### 185.3 J-3／J-4と既存判断への回答

**J-3はユーザー採用を受け、管理側でも改定を受け入れる。** C2対C1の判定は「数値条件が不成立なら`not_satisfied` → それ以外で必須未定義があれば`undetermined` → それ以外で非悪化条件が失敗なら`not_satisfied`」とする。失敗epochの情報は保持する。S184の実装と追加caseはこの順序に対応している。S37・S38の従来回答のうち、数値条件成立かつ別epochの失敗・未定義が共存する場合の優先順位を、本回答で改定する。閾値は変えないが判定挙動は変わるため、「意味は不変」とは記載せず、現行管理書・計画の該当説明を同期する。

**J-4の同seed学習契約・同preset構造hashの照合を受け入れる。** 欠落runを契約不一致そのものと扱わないこと、コード差異を件数として管理判断に渡すことも妥当。ただしV0-R1／R2修正前の実装一式は受け入れない。fixtureによる確認と実ファイル経路の確認を区別し、27 runの実測一致を確認済みとはしない。

**D-12のコメント修正は承認する。** `parameters`／`measured.total`はcontext機構の追加parameter数であり、モデル全体のparameter数ではない。C0は追加0として扱う。管理側の従来確認に全体parameter数とする説明があれば同様に訂正し、誤った説明へ戻さない。D-18の`base_seg`・`pointnext`と`build`の区別もS183の訂正を採用する。

### 185.4 並行作業の残事項の扱い

| 対象 | 管理回答・完了すべき時点 |
| --- | --- |
| D-01／07、J-1 | 手動記録案を採用。各正式段階前に外部2 revision、双方の作業ツリー状態、OpenPoints実import先、native `.so`の実pathとhashを記録する。tree一致の既確認は維持するが、revisionだけで実機の未コミット変更・ビルド成果物を保証しない。未追跡ディレクトリも実import先との関係で扱う |
| D-08／09、J-2 | 正式段階はcommit済み・本体cleanを開始条件とし、その証跡をrunに対応付ける運用を採用。外部依存はJ-1で別に確認。V3への自動dirty gate追加は今回必須にしない |
| D-05／06、J-12 | metrics・補助best・退化開始時点の表はS19-11用集計で対応。比較CLIの採否条件を変更しない。後続必須報告として管理書に残す |
| D-10／11／20、J-5〜7 | P1はhashのみ、`bound_to`を追加で読まない方針を採用。P2でprovenance全文を複製しない。過去hashは承認時に`none`または64桁を固定する。4e-4計画の「完全な記録に`bound_to`生値を含む」という残存記述は、注記だけでなく現行要件として整合するよう修正する。hash同一性を内容・役割の結合確認と呼ばない |
| D-13 | 固定LR契約とoptimizer確認から説明する扱いでよい。epochごとの実測ログがあるようには表現しない |
| D-14／15 | 起動・復元時間、peak RAMは未計測。S19-9の予算確認前に、launcher等の開始・復元時刻とpeak測定の方法・保存先を固定する。外部計測でもよい。epoch境界のVmRSSをpeakと呼ばず、未計測の値で資源成立を確定しない |
| D-16／17／19 | GB／GiBの単位を換算関係を含め統一、`git --no-optional-locks`の既修正は維持、Policy対応表の省略節を補い未監査範囲を明記する。V0資料に「残項目なし」と記す前に同期する |
| J-8／9／10／11 | 下書き検査を既存43 IDやA-CMPへ混入させず、共有は集計・動画行はprivate、E4上限は保守的bytes見積り、補助実行のユーザー追認を維持する。追加の実読取りや実行承認には拡張しない |

### 185.5 新規下書き6ファイルの監査と受入条件

P1/P2の分離、P1の内容非解析、P2のcheckpoint検証後の読込み、pins不変更、共有schemaによる制限は方針に沿う。window不一致の固定epoch・train sanity分離、欠測を0補完しない処理、動画行のprivate分離、および実writerとの3 caseの結合確認も確認した。ただし、下記を残すため下書きの正式受入はまだ行わない。

1. **実行sourceとの対応：** 次の合成確認には実行したscriptと依存sourceのhashを結果に対応付ける。今回の36 passログは開発時の証拠として保持し、mtimeから現在sourceの合格を推定しない。
2. **P1/P2の入口からの確認：** 現在のstage関数・fake childを用いたparent確認に加え、shell／通常worker経路と契約・checkpoint読込みの接続を、合成ファイルで確認する範囲を定義する。実privateデータを使う必要はない。これをP1/P2実読取り承認前の独立確認とし、下書き合格を実読取り承認に置き換えない。
3. **window集計の入力来歴：** metricsとmanifestのhash照合だけでは、manifest chain・split／run契約の検証完了まで保証しない。別途検証した同一run集合から集計する手順を固定し、その検証結果と入力manifest/hashを結び付ける。ローカルh5 index集合の一致だけを同一動画群の証明にしない。J-8どおりS19-9前までの受入条件として計画化し、S19-11の報告で来歴を示す。

これらの後続作業を、既存V0 source候補に暗黙に追加したとは扱わない。最終固定に含める範囲と後続独立確認の範囲を一覧で分ける。

### 185.6 次工程・承認境界

次はV0-R1〜3の限定修正、文書同期、変更範囲に応じた合成確認の計画・実機結果の提出、およびV0残項目の確認とする。正式な順序は **selftest → A-CMP → 4e-4 CPU自己検査 → V1 → regression** を維持する。最終source固定後の正式検証への移行は別途判断する。

**本回答で承認したのはJ-3の改定、J-4等の方針と修正・準備範囲であり、V0完了や正式検証開始ではない。** 正式CPU・GPU検証、P1/P2の実読取り、実E1〜E4、正式学習の新たな実行承認は与えない。S19-4受入、H4の原因未確定、旧15 inconclusive・旧S3のW2不成立・D案全体未成立、およびinternal_test封印を維持する。

## 186. V0-R1〜3の修正と文書同期（2026-11-06 JST）

§185のV0-R1〜3を修正し、§185.4、§185.5の回答を文書へ反映した。**確認は`py_compile`、未使用import・未定義名の簡易検査、同じ関数内の関数定義と代入の名前の衝突の検査、`git diff --check`、`sha256sum -c`だけで、修正もcaseも実行していない。** 実データは読んでいない。

### 186.1 修正

| ID | ファイル | 修正 |
| --- | --- | --- |
| **V0-R1** | `checks/dummy/s5_19_acmp_cases_cli.py` | **§184で私が入れた不具合である。** 別名runの結果を`foreign_code`、`foreign_out`に、fixtureの変更関数を`other_revisions`に、コード差異の結果を`revisions_exit`、`revisions_out`に分けた。別名runの拒否と共有JSONなしの確認、コード差異の集計の確認を両方維持し、期待値は緩めていない。§184の後の読み直しでも見落としていた。関数定義と代入の同名の衝突は、§184・§186で変更したPython 6ファイルを静的に検査して他にない |
| **V0-R2** | `compare_stage5_s5_19_runs.py`の`code_summary` | `dirty_attempts`は全attemptの明示的な`dirty=True`を数え、revisionの有無と独立にした。`attempts_with_unknown_dirty`を追加し、`meaning`にcleanと読まないことを書いた |
| **V0-R3** | `train_stage5_s5_19.py` | `attempt_start`に`changed_settings`（`{設定名: {saved, requested}}`、`run.json`との差）を常に記録する。表示のverbosityに依存しない。学習の計算は変えていない |

**V0-R2で見つけた点：** `git_state`（`stage5/evaluation/provenance.py`）は`git status`が失敗すると`dirty=False`を返す。そのためrevisionのない`dirty=False`も不明に数えた。`git_state`自体は評価の来歴と共有なので変更していない。revisionがあり`git status`だけが失敗した場合はcleanと区別できない。**`git_state`を直すかは判断をお願いする。**

**V0-R3の各経路：**

| 経路 | 記録 | 判定 |
| --- | --- | --- |
| 新規開始 | `{}` | 比較の対象がない |
| 通常resume | `resume_run`の`changed_settings`から | 従来どおり |
| epoch 1完了前の再開始 | `check_resume_settings`の戻り値から（従来は捨てていた） | 従来どおり |
| finalize-only | **新たに`check_resume_settings`を通して記録** | **変更可能でない設定の差で停止するようになった。** CLIの`settings`は出力先とverbosityだけなので、`run.json`が書き換えられていなければ起きない。§185の依頼は記録の要否の明示で、**この停止の追加は私の判断である。** Policy §7.2.5の「resumeで変更可能なのは出力先とログ表示の冗長さだけ」に合わせた |

### 186.2 追加した確認（catalogと case数は変わらない）

| case | 追加した内容 |
| --- | --- |
| `A-CMP-12:identity_mismatch` | head不明＋dirty真、dirty不明、head不明＋dirty偽を含むattemptの件数（attempt 31、head 3、revisionなし3、dirty 2、不明3）。別名runの拒否は名前を分けて維持 |
| `V-PROV-1:new_start`、`resume` | 新規開始と通常resumeが`{}`を記録する |
| `V-SR-1:restart_before_first_epoch` | 再開始をverbosity normalに変え、差が記録される |
| `V-SR-1`のfinalize 3 case | quietで出力先の差が記録される。変更可能でない設定で停止する |
| `V-SR-3:output_dir_allowed`、`verbosity_allowed` | 差の値が記録される（前者はquiet） |

### 186.3 §185の回答の反映

| 対象 | 反映先 |
| --- | --- |
| J-3の改定の記述、J-4の範囲 | 4e-5計画版11、管理書 |
| D-05／06、D-13、D-14／15、D-16、D-19、J-1、J-2 | 監査資料版5の§3、§8、管理書。D-17の`--no-optional-locks`は既に§1.1にある |
| D-10／11／20、J-5〜7 | 4e-4計画版17。完全な記録の`bound_to`を要件から外した |
| §185.5の受入条件、最終固定の範囲との区分 | 監査資料§8.1、4e-4計画 |

**source候補：** 98ファイルの集合は変わらない。hashが変わったのは`checks/dummy/s5_19_acmp_cases_cli.py`、`checks/dummy/s5_19_v1_cases_train.py`、`compare_stage5_s5_19_runs.py`、`train_stage5_s5_19.py`の4件である。候補と監査資料の付録を再生成した。**candidateであり固定ではない。**

**未着手の事項：** §185.5の(2)のP1/P2の入口からの確認と(3)のwindow集計の手順は、受入条件を文書にしただけで、実装していない。D-14／15の測定方法も未固定である。

### 186.4 合成確認の計画（§185.6）

修正は比較CLI、学習CLI、A-CMPとV1のcaseに及ぶので、最終固定の前の開発時の確認として次を実機で実行し、結果を提出する。実データ、GPU、学習は使わない。**source固定の前の実行で、正式なS19-6ではない。**

```bash
cd /mnt/data/3d_projects/models/Stage5
bash checks/dummy/check_dummy_s5_19_acmp.sh 2>&1 | tee ../.tmp/log_261106_s186_acmp.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" | tee -a ../.tmp/log_261106_s186_acmp.log
bash checks/dummy/check_dummy_s5_19_4e4_selftests.sh 2>&1 | tee ../.tmp/log_261106_s186_cpu_4e4.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" | tee -a ../.tmp/log_261106_s186_cpu_4e4.log
bash checks/dummy/check_dummy_s5_19_v1.sh 2>&1 | tee ../.tmp/log_261106_s186_v1.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" | tee -a ../.tmp/log_261106_s186_v1.log
```

A-CMP、V1の結果はそれぞれのsource記録で、4e-4は`sources.txt`で、実行時のsourceに対応する。selftestは各scriptの中で走る。V2、回帰は§185の修正の経路に当たるかを確認してから別に提案する。結果に関わらず、失敗は報告し、閾値や期待値は緩めない。

### 186.5 次の工程

- 上の確認の結果を提出し、§182〜§186の修正の再監査を受ける。
- 全体静的監査の残項目の解消の後、別commitで最終revisionとhash集合を固定する。

V1・V2・A-CMP・4e-4自己検査の正式実行、P1/P2の実読取り、実E1〜E4、GPU実行、正式学習は未承認で、実行していない。S19-4の受入、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 187. V0-R1〜3の修正後の合成確認（2026-11-06 JST）

§186.4の確認を実機で実行した。source固定の前の開発時の確認で、正式なS19-6ではない。実データ、GPU、学習は使っていない。

### 187.1 結果

| 検査 | run | 結果 | exit | 記録のsourceと現在 |
| --- | --- | --- | --- | --- |
| A-CMP | `20261106T155957Z` | **67 case全pass。** 収集完了 | 0 | 75ファイルすべて一致 |
| 4e-4自己検査 | `20261106T160014Z` | **`input_check` 259、V3 selftest 127、計386 全pass** | 0 | 93ファイル中1が変更（下記の修正。この検査では実行しないV1のcase） |
| V1 | `20261106T160210Z` | **226 pass、3 fail。** 収集完了（229件） | 4 | 74ファイル中1が変更（下記の修正） |

| ログ | SHA-256 |
| --- | --- |
| `.tmp/log_261106_s186_acmp.log` | `52f30546244ab523d79fe8d126787fcbfe0e38c5925cedd534b63e094ffc9b3a` |
| `.tmp/log_261106_s186_cpu_4e4.log` | `488a87f9da74e8c1b3f0e501fc336146a20a2673f789543a0993b9152cfd351e` |
| `.tmp/log_261106_s186_v1.log` | `cd0e41ffeca23e109eddfb6f1eed6a78cd835e43b8c39b32ddb41cce2accbd0a` |

各runの全行は同じsourceの記録を持ち、実行後の修正の前は作業ツリーと一致していた。V3 selftestの126→127とselftestの1行増は、§182のV0-2で追加した分である（§179のrunは修正前）。

**確認できたこと：** J-3、J-4、V0-R1、V0-R2の追加確認は、A-CMPの合成の範囲でpassした。V0-R3の新規開始、通常resume、epoch 1前の再開始、`output_dir_allowed`、`verbosity_allowed`の記録と、finalizeでの停止（`other_setting_refused_at_finalize`）もV1でpassした。

**確認できていないこと：** finalize-onlyの`changed_settings`の記録の値は、下記のfailのため未確認である。J-4の27 runの実測の一致は、引き続き合成では確かめられない。

### 187.2 V1のfail 3件

`V-SR-1`の`finalize_after_manifest`、`finalize_after_pointer_update`、`finalize_after_aux`が、§186で追加した`changes_recorded_at_finalize`だけで不合格になった。同じcaseの他の9項目はすべて真である。

**原因（コードから判断、実測ではない）：** §186で私が書いた確認の期待値の誤りである。確認は`finalize_only`のattemptが2件以上あることを求めていた。しかしfixtureのbase runはepoch 19で止まるので、最初のresumeは`mode="resume"`のままepoch 20を学習し、同じattemptのfinalizeで注入の失敗を受ける（`train_stage5_s5_19.py`の通常経路）。復旧だけが`finalize_only`なので、1件しかなく、条件は常に偽になる。work fileは実行の終了時に削除され、ledgerの実際の値は確かめていない。

**修正（`checks/dummy/s5_19_v1_cases_train.py`）：** 項目を2つに分け、件数の条件を完全一致に置き換えた。緩めていない。

| 項目 | 条件 |
| --- | --- |
| `attempt_modes` | attemptのmodeが`["new", "resume", "finalize_only"]`に一致 |
| `changes_recorded_at_each_attempt` | `changed_settings`が`[{}, 出力先の差, 出力先の差]`に一致 |

実装は変更していない。**値の不一致が別にあれば、再実行で新しい項目が失敗する。** 学習CLIの修正の不合格ではないと判断した根拠はコードの読解だけなので、再実行の結果で確定する。

**source候補：** 変わったのは`checks/dummy/s5_19_v1_cases_train.py`の1件で、V1、V2、V3の記録に含まれ、A-CMPには含まれない。候補と監査資料の付録を更新した（監査資料版6）。**candidateであり固定ではない。**

### 187.3 再実行

V1だけを再実行する。A-CMPは記録のsourceが現在と一致するので不要で、4e-4は変更したcaseを実行しないので結果は変わらないが、記録のsourceは1件異なる（S19-6で最終sourceに対して実行し直す）。回帰の10件のlistは学習・比較CLIを対象にしないので、今回は提案しない。V2はGPUを使い未承認である。

```bash
cd /mnt/data/3d_projects/models/Stage5
bash checks/dummy/check_dummy_s5_19_v1.sh 2>&1 | tee ../.tmp/log_261106_s187_v1.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" | tee -a ../.tmp/log_261106_s187_v1.log
```

V1・V2・A-CMP・4e-4自己検査の正式実行、P1/P2の実読取り、実E1〜E4、GPU実行、正式学習は未承認で、実行していない。S19-4の受入、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 188. V1の再実行の結果（2026-11-06 JST）

§187.3の再実行を実機で行った。source固定の前の開発時の確認で、正式なS19-6ではない。実データ、GPU、学習は使っていない。

### 188.1 結果

| 項目 | 内容 |
| --- | --- |
| run | `.tmp/s5_19_verify/v1_runs/20261106T201522Z` |
| 結果 | **229 case全pass、** 収集完了、exit=0。selftestの記録は130行 |
| source | 全行が同じ記録を持ち、74ファイルすべて現在の作業ツリーと一致 |
| ログ | `.tmp/log_261106_s187_v1.log`、SHA-256 `32ca2fc98d264028a814adf7b7e3d061d0a68e693b23d8d784da61f564b4d9e4` |
| `summary.json` | SHA-256 `6a5040a1f9d6d21ce07df7f1a18a690dc376b1c82b3ba73a7f548affe3f6af3f` |

V0-R3の記録の項目は、results.jsonlの`values.checks`で個別に真であることを確認した。

| 経路 | case | 項目 |
| --- | --- | --- |
| 新規開始 | `V-PROV-1:new_start` | `new_start_records_no_change` |
| 通常resume | `V-PROV-1:resume` | `plain_resume_records_no_change` |
| epoch 1完了前の再開始 | `V-SR-1:restart_before_first_epoch` | `changes_recorded_at_restart` |
| finalize-only | `V-SR-1`のfinalize 3 case | `attempt_modes`、`changes_recorded_at_each_attempt`。停止は`finalize_after_manifest`などの`other_setting_refused_at_finalize` |
| quietでの出力先の変更 | `V-SR-3:output_dir_allowed` | `recorded_at_quiet` |
| verbosityの変更 | `V-SR-3:verbosity_allowed` | `recorded` |

**§187.2の判断の確定：** 3件のfailは確認の期待値の誤りで、実測でもfinalize-onlyの記録は期待と一致した。`20261106T160210Z`のfailの記録は履歴として保持する。

### 188.2 現在の合成確認の範囲

| 検査 | run | 現在のsourceとの対応 |
| --- | --- | --- |
| A-CMP | `20261106T155957Z`（67 pass） | 一致 |
| 4e-4自己検査 | `20261106T160014Z`（386 pass） | 93ファイル中1が異なる（`s5_19_v1_cases_train.py`。この検査では実行しないV1のcase） |
| V1 | `20261106T201522Z`（229 pass） | 一致 |

**これらは正式な合格ではない。** 未コミットの作業ツリーに対する開発時の結果で、S19-6では最終sourceに対して改めて実行する。V2、回帰、V3、E4は修正後に実行していない。J-4の27 runの実測の一致は合成では確かめられない。

### 188.3 再監査の依頼と残事項

§182〜§188をまとめて再監査してほしい。判断をお願いする点は次の2つである。

1. **finalize-onlyの停止の追加（§186.1）：** §185の依頼を超えて、変更可能でない設定の差で停止するようにした。不要なら記録だけに戻す。
2. **`git_state`（§186.1）：** `git status`の失敗で`dirty=False`を返す動作を直すか。評価の来歴と共有する関数である。

**未着手：** §185.5のP1/P2の入口からの確認、window集計の入力来歴の手順、下書きの合成確認とhashの対応付け、D-14／15の測定方法の固定。

V1・V2・A-CMP・4e-4自己検査の正式実行、P1/P2の実読取り、実E1〜E4、GPU実行、正式学習は未承認で、実行していない。S19-4の受入、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 189. 管理回答：S186〜S188の修正・合成確認の再監査（2026-11-07 JST）

### 189.1 確認範囲と総合判定

S186〜S188、S185への対応コード、A-CMP・4e-4・V1のログ／runファイル、source候補、管理書・監査資料・4e-4／4e-5計画を照合した。

**V0-R1の名前衝突修正、V0-R2の集計修正、V0-R3の設定変更の永続記録を、確認できた範囲で受け入れる。** finalize-onlyへの設定拒否追加も方針・実装として承認する。ただし、その拒否経路の負例検査に不足があり、Git状態取得失敗の扱いも修正が必要である。以下のV0-R4〜6を残し、**V0完了・最終source固定は引き続き保留**する。

### 189.2 実行記録とsourceの照合

| 検査 | 管理側での確認 |
| --- | --- |
| A-CMP `20261106T155957Z` | results 67件・ID重複なし・全pass。全行のsource記録が同一で、75ファイルすべて現在と一致 |
| 4e-4 `20261106T160014Z` | input_check 259件、V3 selftest 127件、計386件の合格記録。sources 93件中、現在との差は`checks/dummy/s5_19_v1_cases_train.py`の1件のみ |
| 初回V1 `20261106T160210Z` | 229件中226 pass／3 fail。finalize 3 caseは`changes_recorded_at_finalize`のみ偽。現在との差は上記caseファイル1件 |
| 再実行V1 `20261106T201522Z` | 229件・ID重複なし・全pass。全行のsource記録が同一で、74ファイルすべて現在と一致。finalize 3 caseの`attempt_modes`と`changes_recorded_at_each_attempt`も真 |

S187・S188に記載された4ログのSHA-256と、再実行V1のsummary SHA-256 `6a5040a1f9d6d21ce07df7f1a18a690dc376b1c82b3ba73a7f548affe3f6af3f`は一致した。source候補98件も全件一致した。

管理側の追加確認は変更・新規Python 18ファイルのAST構文確認、shell 2ファイルの`bash -n`、`git diff --check`までで、問題なし。動作検査・GPU実行・実データ読取りは行っていない。上記は提出された開発時記録の監査であり、正式S19-6の合格ではない。4e-4のsource差を消したことにもせず、最終固定後の正式再実行を維持する。

### 189.3 修正の受入とS188.3への回答

1. **V0-R1：解消。** `foreign_code/out`と`other_revisions`・`revisions_exit/out`へ分離され、別名run拒否とコード差異集計の双方を保持している。A-CMPの合格記録とも整合する。
2. **V0-R2：集計側の指摘は解消。** revisionの有無と独立に明示的dirty真を数え、不明件数を追加したことを受け入れる。ただしproducer側が誤ったFalseを返す問題はV0-R5として別に残す。
3. **V0-R3：記録の修正を受入。** 新規開始・通常resume・epoch 1前の再開始・finalize-onlyで`changed_settings`を記録し、quietでも保持する。`saved`は直前attemptでなく`run.json`の初期設定を指す仕様である。S187の期待値修正は`[new, resume, finalize_only]`と全attemptの値を完全一致で確認するもので、緩和ではない。S188の再実行はその値の確認を裏付ける。初回fail記録は保持する。
4. **判断1：finalize-onlyの設定拒否追加を承認する。** finalize-onlyもresume契約に従わせることはPolicy §7.2.5に整合し、学習計算の変更ではない。記録だけに戻す必要はない。ただし「拒否経路も実測済み」という説明はV0-R4対応まで修正する。
5. **判断2：`git_state`は最終固定前に修正する。** status取得失敗をcleanと記録する動作は、J-2の来歴確認に不適切である。共有関数であるため限定した修正・互換性確認を行う。具体的な範囲はV0-R5のとおり。

### 189.4 残る修正要求

| ID | 重要度 | 指摘と必要な対応 |
| --- | --- | --- |
| **V0-R4** | 中 | `s5_19_v1_cases_train.py::_finalize_case`の`other_setting_refused_at_finalize`は、`base19`からコピーしたrunのsettingsを変更している。そのrunはepoch 19までなので通常resumeに入り、`resume_run`側で拒否される。新設finalize-onlyの拒否は通らない。**epoch 20のmanifestが完成し、run全体のfinalizeが未完了の状態**を拒否用に保存・複製してから不許可設定を変える。検査内で「20 epoch完成・run未完了」を確認し、finalize-only経路に到達する前提と拒否後にfinalizeが進んでいないことを確かめる。現行の許可設定の記録・復旧検査は維持する。S187／S188の拒否確認に関する記述は本項で訂正する |
| **V0-R5** | 中 | `stage5/evaluation/provenance.py::git_state`はstatus失敗時のNoneを`bool`でFalseに変換する。head取得成功＋status失敗でもcleanになるため、集計側の補正だけでは解消しない。成功空出力＝False、成功変更あり＝True、取得失敗＝Noneとして区別する。さらに`evaluate_stage5_geometry.py::git_state`にも同じ実装があり、S5-19比較CLIの共有出力もこちらを使うので、この経路も同じ意味へ揃える（共通関数へ委譲する最小修正でもよい）。head成功／status失敗、逆の組合せ、Git不在、正常clean／dirtyを合成確認し、出力schema・消費側がNoneをcleanへ変換しないことを確認する。J-2では不明を開始条件の充足と認めない。旧記録は書き換えず、取得失敗と区別できない旧Falseの限界を残す |
| **V0-R6** | 低 | 文書同期が残る。V0監査資料§1・§8には「動作は未実行」が残るため、S187／S188の開発時確認済み・正式検証未実行へ更新する。4e-4計画§7のP1表「共有しないもの」に`bound_to`生値が残り、同計画§4.2・§7の本文では読まない／記録しないとしている。表も「path等。bound_toは取得・記録しない」へ揃え、生値を取得したように読める説明を除く |

V0-R5は現行S5-19の来歴経路とその共有依存への限定修正とし、過去の全Stageのスクリプトを一括改修する依頼ではない。ただし共有関数の利用先への影響を確認し、関連する既存のprovenance／geometry検査を選定して結果を提出する。hash・監査資料の更新と、変更後sourceへの結果の対応付けを行う。

### 189.5 次工程と承認境界

次はV0-R4〜6の修正、対象を絞った合成確認計画と結果の提出、文書同期である。V0-R4の失敗再現・修正後確認では、検査名だけで経路を推定せずfixtureの状態を証拠にする。case数や期待値の変更があれば明記する。

S185.5の下書き6ファイルの受入条件、P1/P2入口からの確認、window集計の入力来歴、合成確認とsource hashの結合、D-14／15の測定方法の固定は未解消のまま保持する。V0全体の残監査範囲も完了扱いにしない。

本回答は修正方針・確認済み部分の受入であり、正式CPU／GPU検証、P1/P2実読取り、実E1〜E4、正式学習の新たな承認ではない。S19-4受入、H4等の既存留保、internal_test封印を維持する。

## 190. V0-R4〜6の修正（2026-11-07 JST）

§189のV0-R4〜6を修正した。**確認は`py_compile`、未使用import・未定義名の簡易検査、`git diff --check`、`sha256sum -c`だけで、修正も確認も実行していない。** 実データは読んでいない。

### 190.1 V0-R4：finalize-onlyの拒否の確認

**§186で私が書いた確認の誤りである。** `base19`の複製はepoch 19までなので通常resumeに入り、`resume_run`で拒否されていた。§187・§188の「finalizeでの停止もpass」という記述は、**finalize-onlyの経路の拒否を確かめていなかった**と訂正する。

`checks/dummy/s5_19_v1_cases_train.py`の`_finalize_case`を次のように直した。

- 拒否用のrunは、注入の失敗の直後、復旧の前のrunを複製して作る。この時点でepoch 20のmanifestは完成し、runのfinalizeは未完了である。
- 新しい項目`refusal_fixture_reaches_finalize_only`で、複製が20 epoch完成（`verify_run`が1〜20）かつ`run_is_complete`が偽であることを確かめる。これは学習CLIがfinalize-onlyの分岐に入る条件と同じである。
- `other_setting_refused_at_finalize`は従来どおり`resume_change_refused`を求める。
- 新しい項目`refusal_leaves_the_run_unchanged`で、拒否の前後でrunの全ファイルのSHA-256が一致し、runが未完了のままであることを確かめる。拒否は`attempt_start`より前なので、ledgerにも停止記録にも何も書かれないはずである（コードの読解）。
- 許可された設定の記録（`attempt_modes`、`changes_recorded_at_each_attempt`）と復旧の確認は変えていない。

case数は変わらない。finalize 3 caseに項目が2つずつ増える。

### 190.2 V0-R5：`git_state`

| ファイル | 修正 |
| --- | --- |
| `stage5/evaluation/provenance.py` | `git status`の成功で空出力 → `False`、変更あり → `True`、取得失敗・git不在 → `None`。headの扱いは変えていない |
| `evaluate_stage5_geometry.py` | 同じ実装の複製を、`prov.git_state(REPO_ROOT)`への委譲に置き換えた。`REPO_ROOT`は従来と同じ`Stage5`で、同じrepositoryを見る |
| `compare_stage5_s5_19_runs.py` | コメントだけ。旧記録の`False`がありうるので、revisionのない`False`を不明に数える扱いは維持する |
| `checks/dummy/check_dummy_s5_19_git_state.py`（新規） | gitをstubに置き換え、両モジュールで正常clean、dirty、head成功／status失敗、head失敗／status成功（clean・dirty）、両方失敗、git不在の7通り。共有JSONで`null`のまま通ること、比較CLIが不明として数えること。対象ファイルのSHA-256を結果に出す |

**消費側（コードで確認）：** `None`をcleanへ変換する箇所は見当たらない。

- `supplement_stage5_geometry_aggregates.py`と`check_stage5_s5_18_parity.py`は`is False`、`is not False`で判定するので、`None`は不合格や停止になる。
- `check_stage5_s5_19_inputs.py`、`check_stage5_s5_19_prepare.py`は`maybe(boolean)`で`None`を受け、値をそのまま記録する。
- その他の利用先は値を記録するだけである。

J-2では不明を開始条件の充足と認めない。旧記録は書き換えず、`False`が失敗と区別できない限界は残る。

**範囲外：** 同じ`bool(...)`の形が、過去の段階の`audit_stage5_step0_inputs.py`、`build_stage5_bprime_split.py`、`compute_stage5_train_core_class_weight.py`にも残っている。S5-19の経路ではないので変更していない（§189.4の限定どおり）。

### 190.3 V0-R6：文書

- 監査資料版8：§0の状態・判断事項と§8のV0-R3の行を、開発時の確認済み・正式検証は未実行に更新し、V0-R5の行を加えた。
- 4e-4計画版18：P1の表の共有しない項目を「path等。`bound_to`は取得・記録しない」とし、§4.2・§7の本文に揃えた。

**source候補：** 98ファイルの集合は変わらない。hashが変わったのは`checks/dummy/s5_19_v1_cases_train.py`、`compare_stage5_s5_19_runs.py`、`evaluate_stage5_geometry.py`、`stage5/evaluation/provenance.py`の4件である。`provenance.py`、`evaluate_stage5_geometry.py`、比較CLIはV1、V2、A-CMP、V3、4e-4のすべての記録に含まれるので、§187・§188の開発時のrunは記録のsourceと一致しなくなった。新規の確認scriptは記録の集合に入らない。

### 190.4 合成確認の計画

修正はすべての記録の集合に及ぶので、次を実機で実行する。いずれも開発時の確認で、正式なS19-6ではない。実データ、GPU、学習は使わない。

- **source候補の照合：** 回帰はsourceのhashを記録しないので、最初に照合結果をログに残し、実行時のsourceを対応付ける。
- **回帰：** 10件は、`git_state`を使うgeometryのCLIと補助集計、shared schema、評価のprovenance、S5-18の比較とval agreementの既存の検査を含む。S5-18のparityの検査は含まない。
- **V2：** GPUを使い未承認なので、実行しない。

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_261107_s190
sha256sum -c ../docs/stage5/s5-19/stage5_s5_19_v0_source_candidate.sha256 > ${L}_sources.log 2>&1; echo "exit=$?" | tee -a ${L}_sources.log
CUDA_VISIBLE_DEVICES="" /home/kodaira/anaconda3/envs/dualtrack311/bin/python checks/dummy/check_dummy_s5_19_git_state.py 2>&1 | tee ${L}_git_state.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" | tee -a ${L}_git_state.log
bash checks/dummy/check_dummy_s5_19_regression.sh 2>&1 | tee ${L}_regression.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" | tee -a ${L}_regression.log
bash checks/dummy/check_dummy_s5_19_acmp.sh 2>&1 | tee ${L}_acmp.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" | tee -a ${L}_acmp.log
bash checks/dummy/check_dummy_s5_19_4e4_selftests.sh 2>&1 | tee ${L}_cpu_4e4.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" | tee -a ${L}_cpu_4e4.log
bash checks/dummy/check_dummy_s5_19_v1.sh 2>&1 | tee ${L}_v1.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" | tee -a ${L}_v1.log
```

V0-R4の確認は、検査名ではなく、記録された`values.checks`のfixtureの状態の項目（`refusal_fixture_reaches_finalize_only`）で経路を確かめる。失敗は報告し、期待値は緩めない。

### 190.5 未解消の事項

§185.5の下書き6ファイルの受入条件、P1/P2の入口からの確認、window集計の入力来歴、合成確認とsource hashの結合、D-14／15の測定方法の固定は未解消である。V0全体の残監査範囲も完了扱いにしない。

V1・V2・A-CMP・4e-4自己検査の正式実行、P1/P2の実読取り、実E1〜E4、GPU実行、正式学習は未承認で、実行していない。S19-4の受入、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 191. V0-R4〜6の修正後の合成確認（2026-11-07 JST）

§190.4の確認を実機で実行した。source固定の前の開発時の確認で、正式なS19-6ではない。実データ、GPU、学習は使っていない。

### 191.1 結果

| 検査 | run・記録 | 結果 | exit | 現在のsourceとの対応 |
| --- | --- | --- | --- | --- |
| source候補の照合 | `sha256sum -c` | 98ファイルすべてOK | 0 | 実行の直前の照合 |
| `git_state` | 標準出力のJSON | 17件全pass | 0 | 結果に出た4ファイルのhashが現在と一致 |
| 回帰 | `regression_runs/20261107T100423Z` | 10件全exit 0（`failed: 0`） | 0 | 記録にhashはない。直前の照合で対応付ける |
| A-CMP | `acmp_runs/20261107T100504Z` | 67 case全pass、収集完了 | 0 | 75ファイルすべて一致 |
| 4e-4自己検査 | `cpu_4e4/20261107T100521Z` | `input_check` 259、V3 selftest 127、計386 全pass | 0 | 93ファイルすべて一致 |
| V1 | `v1_runs/20261107T100717Z` | 229 case全pass、収集完了 | 0 | 74ファイルすべて一致 |

A-CMPとV1は、全行が同じsourceの記録を持ち、IDの重複はない。

| ログ・記録 | SHA-256 |
| --- | --- |
| `.tmp/log_261107_s190_sources.log` | `d149de5d275e0df0c5bbcd3819ed1fe723800c3407c1037a4cc58f9dfaed4d03` |
| `.tmp/log_261107_s190_git_state.log` | `b9fe970e987ab306d317da3b52f683d9e8547588c8b64b078286876fb63b8f97` |
| `.tmp/log_261107_s190_regression.log` | `8114e5d31b3288ee1bbec8664285af7ec73e95fad48f1bd96eff7252e26d79ba` |
| `.tmp/log_261107_s190_acmp.log` | `733788bede581e51ab7856588dfc4350e61fb6844a20e4067d74f0a7df6e9081` |
| `.tmp/log_261107_s190_cpu_4e4.log` | `e1481fe3f23fb49b975574375745bfd23b67ff5ea35aad9962e801b9445f345b` |
| `.tmp/log_261107_s190_v1.log` | `041a44cb89d3c896bca1503194bec5f2bf421653b46b700dbb73488efe1c4b2d` |
| 回帰の`regression.jsonl` | `272336c61f36336283ffdfcb4285c22b1a1c6f8055457030a3eeff7f33b12bb3` |
| A-CMPの`summary.json` | `5a4177f31fe34434344a3d520801c6dd6e64068d05e83d39340c62cf19e7f727` |
| V1の`summary.json` | `7cce4b42bae898a5ab18272e1a8d3bb0461080bcaa3f698f72a8627c140121ac` |

### 191.2 V0-R4の経路の確認

`V-SR-1`のfinalize 3 case（`finalize_after_manifest`、`finalize_after_pointer_update`、`finalize_after_aux`）のすべてで、results.jsonlの`values.checks`の次の項目が真だった。

| 項目 | 意味 |
| --- | --- |
| `refusal_fixture_reaches_finalize_only` | 拒否用のrunが20 epoch完成・未完了で、finalize-onlyの分岐に入る状態だった |
| `other_setting_refused_at_finalize` | `resume_change_refused`で停止した |
| `refusal_leaves_the_run_unchanged` | 拒否の前後でrunの全ファイルのhashが一致し、未完了のままだった |
| `attempt_modes`、`changes_recorded_at_each_attempt` | 許可された設定の記録は従来どおり |

**経路の判断は検査名ではなく、fixtureの状態の項目による。** 停止がfinalize-onlyの分岐の`check_resume_settings`から出たことは、この状態と学習CLIの分岐の条件から判断した。停止の発生箇所を直接記録したものではない。

### 191.3 V0-R5の確認

stubのgitで、両モジュールが7通り（正常clean、dirty、head成功・status失敗、head失敗・status成功のclean／dirty、両方失敗、git不在）で同じ値を返した。status取得の失敗とgit不在は`dirty=None`である。共有JSONで`null`のまま通り、比較CLIは不明として数えた。実機での実際の呼び出しは形だけを確認し、値は判定していない。回帰10件にはgeometryのCLIと補助集計、shared schema、評価のprovenance、S5-18の比較とval agreementの既存の検査が含まれ、すべてexit 0だった。S5-18のparityは含まない。

### 191.4 再監査の依頼と残事項

§190の修正と本節の結果をあわせて再監査してほしい。現在の開発時の結果は、A-CMP、4e-4、V1、回帰、`git_state`のすべてが現在のsourceに対応している。**ただし未コミットの作業ツリーに対するもので、正式な合格ではない。** V2、V3、E4は修正後に実行していない。

未解消：§185.5の下書き6ファイルの受入条件、P1/P2の入口からの確認、window集計の入力来歴、合成確認とsource hashの結合、D-14／15の測定方法の固定。V0全体の残監査範囲も完了扱いにしない。

V1・V2・A-CMP・4e-4自己検査の正式実行、P1/P2の実読取り、実E1〜E4、GPU実行、正式学習は未承認で、実行していない。S19-4の受入、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 192. 管理回答：S190・S191の再監査（2026-11-07 JST）

### 192.1 総合判定

S190・S191、V0-R4〜6の修正コード・文書、新規`check_dummy_s5_19_git_state.py`、提出ログとrun記録を照合した。**V0-R4・V0-R5は解消として受け入れる。今回のコード修正に追加の阻害事項は認めない。** V0-R6は主要箇所が同期済みだが、監査資料§8に古い説明が1箇所残るため、192.4の文書同期を依頼する。

これは修正事項と開発時検証の受入であり、V0全体の完了や最終source固定ではない。下書き受入・残監査等は192.5のとおり引き続き残る。

### 192.2 実行結果・sourceの確認

| 検査 | 管理側の確認結果 |
| --- | --- |
| Git状態の合成検査 | 17件全pass。結果に含まれる検査scriptを含む4ファイルのhashが現在と一致 |
| 回帰 `20261107T100423Z` | `regression.jsonl`の10件がすべてexit 0、集計failed 0。記録hashはS191と一致 |
| A-CMP `20261107T100504Z` | 67件・ID重複なし・全pass。全行のsource記録は同一で75ファイルすべて現在と一致 |
| 4e-4 `20261107T100521Z` | input_check 259件＋V3 selftest 127件＝386件合格。sources 93件すべて現在と一致 |
| V1 `20261107T100717Z` | 229件・ID重複なし・全pass。全行のsource記録は同一で74ファイルすべて現在と一致 |
| source候補 | 98ファイルすべて現在のhashと一致。候補であって最終固定ではない |

S191に記載された6ログ、回帰のJSONL、A-CMPとV1のsummaryのSHA-256はすべて一致した。回帰はrun内にsource hashを保持しないため、直前の候補照合と実施記録による対応付けとして扱う。A-CMP／V1と同じ強さのrun内source証跡があるとはしないが、今回の開発時の回帰確認として受け入れる。正式検証では最終revision・clean状態と結果を結び付けるJ-2を維持する。

管理側では変更・新規Python 21ファイルのAST構文確認、shell 2ファイルの`bash -n`、`git diff --check`を確認し、問題なし。検査scriptの動作実行、GPU・実データ読取り・学習は行っていない。

### 192.3 V0-R4・V0-R5の受入根拠

**V0-R4：解消。** 拒否用runを、注入失敗直後かつ復旧前のrunから複製している。`verify_run`によるepoch 1〜20の完成と`run_is_complete=False`を確認したうえで、不許可設定を変更している。これにより旧base19の通常resume検査から、finalize-onlyに進むfixtureへ修正された。finalize 3 caseすべてで、以下の項目が真であることをresultsから確認した。

- `refusal_fixture_reaches_finalize_only`
- `other_setting_refused_at_finalize`
- `refusal_leaves_the_run_unchanged`
- `attempt_modes`、`changes_recorded_at_each_attempt`

全ファイルhashによる拒否前後の不変更確認と、許可設定での復旧・記録の確認も維持されている。停止箇所を直接traceした結果ではなく、fixture状態・CLI分岐・停止コードの組合せで経路を判断したというS191.2の説明は適切である。追加traceを必須にはしない。

**V0-R5：解消。** 共通`provenance.git_state`はstatus取得成功時だけboolへ変換し、失敗・Git不在をNoneとする。geometry側は同じ関数へ委譲し、参照repositoryを変えていない。両経路の正常clean／dirty、head・statusの片方失敗、両方失敗、Git不在の合成確認と、共有JSONのnull保持・比較CLIの不明集計を確認した。

補助集計とS5-18 parityの消費側は`is False`／`is not False`で判定しており、Noneをclean扱いしない。parity実行が今回の回帰に含まれない点も明示されている。今回の限定修正の受入のためにparityの追加実行は必須としない。実機呼出しの検査は型・形の確認であり、clean状態の実証ではない。J-2で不明を開始条件の充足と認めないこと、旧Falseの限界、旧記録を変更しない方針を維持する。

新規Git状態検査は4ファイルを自己記録する独立した開発用検査であり、既存98ファイル候補や43 IDへ暗黙に追加したとは扱わない。正式検証の必須検査に組み込む場合は、その位置とsource集合を別途明示する。

### 192.4 V0-R6：残る文書同期

監査資料の冒頭とV0-R3／R5の行、4e-4計画のP1表は更新済みであり、`bound_to`を取得・記録しない現行要件への同期を確認した。

ただし、`stage5_s5_19_v0_audit_package.md` **§8の「J-3、J-4、D-12」行**には、依然として「実装一式の受入は再監査による。動作は未実行」が残る。S189の受入とS191のA-CMP合格に合わせ、**開発時の動作確認済み・正式検証未実行**へ修正する。今回の受入結果も管理書・監査資料へ同期する。

これは文書の局所的な同期漏れであり、新しいコード不具合ではない。この文書修正だけを理由に合格済みの開発時検査を再実行する必要はない。V0-R6はこの同期を残す状態とする。

### 192.5 次工程と承認境界

次は192.4の文書同期と、既存V0残事項の整理・解消である。S185.5の下書き6ファイルの受入条件（P1/P2入口からの確認、window集計の入力来歴、合成結果とsource hashの対応）、D-14／15の測定方法の固定、V0の残監査範囲について、完了期限と後続独立確認の区分を維持して進める。今回の修正の受入によって、これらを完了扱いにはしない。

**V0完了・最終source固定、正式S19-6開始はまだ承認しない。** S19-4受入とH4等の既存留保を維持し、正式CPU／GPU検証、P1/P2実読取り、実E1〜E4、正式学習への新たな実行承認は与えない。internal_testの封印を継続する。

## 193. V0-R6の同期とV0残事項の計画（2026-11-07 JST）

§192を受け、V0-R6の残りの同期と、§192.5の次工程に着手した。確認は`py_compile`だけで、下書きの確認は実行していない。実データは読んでいない。

### 193.1 V0-R6

| 文書 | 修正 |
| --- | --- |
| 監査資料版10 | §8の「J-3、J-4、D-12」の行を、§185で方針、§189で修正を受入、開発時のA-CMPでpass、正式検証は未実行に改めた。§0の状態・判断事項、V0-R3・V0-R5の行も§192の受入に合わせた。V0-R5の行に、新規の`git_state`の検査が98ファイルの集合に入らないことを書いた |
| 管理書 | V0-R1〜6の受入と、残事項の計画を反映した |

### 193.2 下書きの結果とsource hashの対応付け（§185.5の(1)）

新設の`checks/dummy/s5_19_draft_sources.py`を、下書きの合成確認3本の集計行から呼ぶ。全caseの実行後に、そのprocessがStage5から読み込んだPythonファイル（`external/`を除く）のSHA-256を、集計行の`source_sha256`に出す。依存を手で列挙しないので、読み込んだものは漏れない。

- **対象外：** 子processだけが読み込むファイル、実行しないshell（`check_stage5_s5_19_prepare.sh`）、データとして開くファイル。
- **変更したもの：** 3本の集計行だけで、caseと判定は変えていない。
- **記録の集合：** 98ファイルの集合は変わらない。補助モジュールも集合に入れない。

実行のコマンドは計画§1にある。

### 193.3 V0残事項の計画版1

[V0残事項の計画](stage5_s5_19_v0_remaining_plan.md)を新設した。

| 事項 | 計画の内容 | 判断をお願いする点 |
| --- | --- | --- |
| (2) P1/P2の入口からの確認 | launcherのstub実行、親と子の実process起動、合成の契約とcheckpointの読込み。いずれも実読取りのガードの下で行う。`main`が実pathのConfigを組む経路は、合成では通らないと明記する | 範囲の妥当性 |
| (3) window集計の入力来歴 | 案A：比較CLIが検証済みのmanifest hashと契約hashをprivateに記録し、集計がそれを必須の入力にする。案B：集計が自分で`verify_run`する | **AかB。** Aは比較CLI（記録の集合）を変える |
| (4) D-14／15 | 案a：`process_start_utc`と`VmHWM`を記録する。案b：S19-9で`/usr/bin/time -v`を使う | **aかb。** aは学習CLIと`runtime.py`を変える |
| (5) 残監査範囲 | 並行作業報告§1.3の未読の範囲を、本チャットで静的に照合し、差異の一覧を提出する | 進めてよいか |

(3)のA、(4)のaを推奨する。どちらも記録の集合のファイルを変えるので、最終固定の前に入れ、影響する開発時の確認を再実行する。

### 193.4 次の工程

1. 計画§1のコマンドで下書きの確認を実機で実行し、結果を提出する。
2. 計画の監査と、(3)、(4)の選択を受ける。
3. 計画どおりに実装し、開発時の確認を行う。

V0完了、最終source固定、正式S19-6、P1/P2の実読取り、実E1〜E4、GPU実行、正式学習は未承認で、実行していない。S19-4の受入、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 194. 下書きの合成確認の結果とsource hash（2026-11-07 JST）

計画§1のコマンドを実機で実行した（ユーザー実行、CPU、実データ・GPU不使用）。ログは`.tmp/log_261107_s193_drafts.log`（49行、SHA-256 `6ab43e1b1f02486d822cba9aac317d4f99770e715af09471bf82e0c959e42a32`）。本チャットはログと現在のsourceを静的に照合した。

### 194.1 結果

| 確認 | case | 結果 | exit | 記録したsource | 98ファイルの集合との重なり |
| --- | --- | --- | --- | --- | --- |
| window不一致の集計 | 17 | 全pass | 0 | 7 | 3 |
| 実writerとの照合 | 3 | 全pass | 0 | 25 | 16 |
| P1/P2の準備 | 16 | 全pass | 0 | 32 | 25 |

- **source hash：** 3本が記録した計64項目のSHA-256は、すべて現在のファイルと一致した。不一致は0件。
- **集合の外のファイル：** 下書き本体と確認script、補助モジュール、packageの`__init__.py`、`stage5/training/metrics.py`である。下書き6ファイルを98ファイルの集合へ入れていないことと整合する。
- **停止の行：** ログ中の`[P1] stopped ...`、`[P2] stopped past_hash_argument_invalid`は、拒否を確かめるcaseが出した想定どおりの停止で、各caseはpassである。

### 194.2 位置付け

- §185.5の(1)の条件（結果とsource hashの対応付け）を満たす開発時の記録として提出する。36 caseの旧ログは開発時の証拠として保持し、現在のsourceの合格には使わない。
- 子processだけが読むファイルと、`check_stage5_s5_19_prepare.sh`は記録の対象外である（§193.2）。(2)の入口からの確認で扱う。
- 下書き6ファイルの受入には、(2)・(3)の条件が残る。

### 194.3 次の工程

計画版1の監査と、(3)のA/B、(4)のa/b、(5)の着手可否の判断を受ける。判断の後に(2)〜(5)を実装する。

V0完了、最終source固定、正式S19-6、P1/P2の実読取り、実E1〜E4、GPU実行、正式学習は未承認で、実行していない。S19-4の受入、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 195. 管理回答：S193・S194とV0残事項計画の監査（2026-11-07 JST）

### 195.1 対象と判定

ユーザー確認により、今回の対象はS194（当初依頼の「S195」は節番号の訂正）とする。S193・S194、V0残事項計画版2、source記録補助と合成確認3本、実行ログ、V0-R6の文書同期を確認した。

**V0-R6の残存文書同期を受け入れ、同指摘をクローズする。S185.5(1)の結果とsource hashの対応付けは、今回の親process内の合成確認の範囲で受け入れる。** 下書き6ファイル全体の受入には(2)・(3)が残る。V0完了・最終source固定は引き続き未承認とする。

### 195.2 合成結果・コード確認

`.tmp/log_261107_s193_drafts.log`は49行、SHA-256 `6ab43e1b1f02486d822cba9aac317d4f99770e715af09471bf82e0c959e42a32`でS194と一致した。

| 検査 | 結果 | source照合 |
| --- | --- | --- |
| window不一致集計 | 17件、failed 0、exit 0 | 7件一致 |
| 実writerとの照合 | 3件、failed 0、exit 0 | 25件一致 |
| P1/P2準備 | 16件、failed 0、exit 0 | 32件一致 |

計36件の合格、延べ64項目のhash一致を確認した。64は重複を含む項目数で、固有ファイル数ではない。想定された拒否出力を全体の失敗とは扱わない。

`loaded_sources()`は集計時に`sys.modules`に存在するStage5内の`.py`ファイルを収集し、externalを除外して現在のファイルをhash化する。3本とも最後の集計へこれを追加しており、caseの期待値を緩める変更ではない。補助を含む4 PythonファイルのAST構文確認は問題なし。管理側では合成検査を再実行していない。

**証跡の限界：** これは終了時点の親processのmodule一覧とディスク上のsourceの記録であり、実行中の変更がなかったことや、途中でmodule一覧から除かれたものまで保証する方式ではない。「読み込んだものは漏れない」はこの範囲に限定して説明する。今回の開発時確認に追加実装を必須とはしないが、今後も検査中のsource編集は避ける。子process・shell・データとして開くファイルは未収録であり、(2)の証跡に別途含める。旧ログを現在sourceの証拠へ読み替えない。

### 195.3 残事項計画への回答

| 項目 | 管理回答 |
| --- | --- |
| (2) P1/P2入口からの確認 | **提案範囲で実装着手可。** stub launcher、実processでの親子接続、合成契約、合成checkpointの確認を分けて記録する。実読取りガードは子にも適用し、子で実行するsource・launcher・起動scriptを結果のhashに結び付ける。`main`の実path設定は合成では未通過という限界を維持し、path差替え用の本番引数を追加しない |
| (3) window集計の来歴 | **A案を採用する。** 比較CLIの検証結果をprivateで再利用し、集計側で検証を二重実装しない。下記の結合条件を計画へ補足して実装する |
| (4) D-14／15 | **a案を採用する。ただし測定区間の表現を下記のとおり修正する。** attemptに結び付く時間・主processのpeak RSSを記録する限定改修とする |
| (5) 残監査範囲 | **静的照合への着手を承認する。** 対象・Policy／検証仕様との対応・確認結果・未確認部分を一覧で提出する。今回の承認で未読範囲を監査済みにはしない。新たな挙動修正は一覧の判断後に行う |

**A案の補足条件：**

- private検証記録のschema、preset／seed／run、固定epoch、split・学習契約・構造hash、検証済みmanifest hashを明示する。集計時は現在のrunの同一性と照合し、manifestに結び付いたmetricsのhashを検証する。
- 入力private JSONの期待hashは、検証済み結果の記録から事前に固定した値を使う。集計対象からその場で作ったhashを期待値にして自己照合しない。
- 別run／別splitの取り違え、manifest／metricsの変更、記録外run、重複・欠落を合成で確認する。欠落は既存の未定義表現を保持し、0補完しない。「完全に検証済み」と部分記録を混同しない。
- 検証記録とrun・epoch単位の来歴はprivateに保持する。共有側へその一覧を追加しない。採否閾値は変えないが、来歴不一致を無視して集計を継続してよいという意味ではない。
- 比較CLIの変更はsource候補・A-CMPへ反映する。(2)・(3)の下書きの受入と、98ファイル候補への追加の有無を明示する。

**a案の補足条件：**

- `main`入口の時刻はOS processの開始時刻ではない。Python起動・import時間を含まないため、`main_start_utc`等の正確な名称にするか、`process_start_utc`の定義を明示的に変更する。attempt開始までの差は入力確認・構築・復元等を含む「起動準備時間」であり、純粋なモデル構築／checkpoint復元時間とは呼ばない。
- UTCは来歴用に保持し、所要時間は同じ区間のmonotonic clockで測る。新規・resume・epoch 1前再開始・finalize-onlyで扱いを揃え、attempt開始前に失敗した場合は未記録となる限界を示す。
- `VmHWM`は取得時点までの主process累積最大RSSであり、epoch単独のpeakではない。単位と換算、取得不能時のNoneを明示する。CPU合成検査で同一processの`main`を複数回呼ぶ場合、前の呼出しのpeakも含む点を区別する。
- 主processの値だけで子を含む全体RAMの成立を判断しない。案bも、`time`の測定対象・子processの集計仕様を確認せず「子は含まない」と断定しない。今回はa案の測定範囲を明示して進める。最終snapshotより後の処理を含めない場合も、その時点を記載する。

### 195.4 次工程・承認境界

計画を195.3へ同期し、(2)〜(4)の限定実装と(5)の静的照合を進めてよい。変更した記録・分岐に対応する合成確認を用意し、影響するsource集合と開発時結果を再提出する。計測・来歴の追加によって学習計算や採否条件を変更しない。

**今回の承認は残事項の実装・静的照合範囲であり、正式検証・実データ読取りの承認ではない。** 下書き全体の受入、V0完了、最終source固定、正式S19-6、P1/P2実読取り、実E1〜E4、GPU・正式学習は別途判断する。S19-4受入、H4等の既存留保、internal_test封印を維持する。

## 196. V0残事項(2)〜(4)の実装（2026-11-07 JST）

§195を受け、計画を版3に同期し、(2)〜(4)を§195.3の補足条件に合わせて実装した。**確認は`py_compile`、未使用import・未定義名の簡易検査、`git diff --check`、`sha256sum -c`だけで、変更したコードは実行していない。** 実データは読んでいない。(5)の静的照合は未着手で、次に行う。

### 196.1 §195の受入の反映

- V0-R6のクローズと、下書きの合成確認・source対応の親process内の範囲での受入を、計画§1、監査資料、管理書に反映した。
- `s5_19_draft_sources.py`のdocstringに、§195.2の証跡の限界（終了時点のmodule一覧とディスク上のsource、実行中の不変は保証しない、検査中にsourceを編集しない）を書いた。「読み込んだものは漏れない」はこの範囲に限る。

### 196.2 (3) window集計の入力来歴（A案）

| 側 | 変更 |
| --- | --- |
| 比較CLI（98ファイルの集合） | `load_run`が固定epochのmanifestとmetricsのSHA-256を保持し、比較の完了後に`s5_19_verified_runs_DO_NOT_SHARE.json`（private）を書き、そのSHA-256だけを端末に出す。27 runそれぞれに`verified`／`missing`、同一性6項目、`run_complete`、`completed_epochs`、固定epochのhashを持つ。採否の規則と共有JSONは変えていない |
| 集計（下書き） | `--verified_runs`と`--verified_runs_sha256`を必須にした。期待hashは比較CLIが出した値で、集計はfileからhashを作って期待値にしない。schema・27 runの過不足・重複key・項目を検査し、run.jsonの同一性、完了状態、固定epochのmanifest・metricsのhashが記録と違えば停止する。記録外のrun・epochは停止、記録で欠落のものは`missing`に出して0で埋めない。run・epochの来歴はprivate fileに置き、共有JSONには入力hashの1値だけを足した |

**§195.3の補足条件との対応：** schemaとpreset／seed／run、固定epoch、split・学習契約・構造のhash、manifest hashは記録に明示した。入力の期待hashは事前に固定した値だけを使う。取り違え、変更、記録外、重複・欠落は合成caseにした。部分記録（`run_complete`がfalse、`missing`）を完全な記録と区別する。採否閾値は変えず、来歴の不一致では集計を続けない。

### 196.3 (4) D-14／15（a案）

| 記録 | 場所 | 定義 |
| --- | --- | --- |
| `startup.main_entry_utc` | 全`attempt_start` | 学習CLIの`main()`に入った時刻。OS processの開始時刻ではない |
| `startup.main_entry_to_attempt_start_seconds`（`clock`は`time.monotonic`） | 同上 | 入力確認、構築、記録の確認、復元などを含む起動準備時間。純粋な構築・復元の時間とは呼ばない |
| `rss_high_water_bytes` | `epoch_complete`の`resources` | `VmHWM`。主processの開始から取得時点までの最大RSSで、epoch単独のpeakではない。取得できなければNone |
| `process_memory` | 全`attempt_end`（技術的失敗を含む） | `VmRSS`と`VmHWM`。完了時は最後のepoch境界より後のfinalizeを含む |

新規、resume、epoch 1前の再開始、finalize-onlyで同じ扱いにした。`attempt_start`より前の失敗は記録しない。子processのRSSは含まない。CPUの合成確認で同じprocessが`main`を何度も呼ぶと、`VmHWM`は前の呼出しを含むので、合成確認は形だけを見る。学習の計算、採否条件、資源の停止条件は変えていない。

### 196.4 (2) P1/P2の入口からの確認

`check_dummy_s5_19_prepare.py`に5 caseを加えた（16→21件）。本体の`check_stage5_s5_19_prepare.py`と`.sh`は変えていない。

- **launcher：** bashで実行し、`PYTHON`は引数と環境を記録するstub。停止条件、渡る引数、`env -i`、空白を含む値、stderrの非表示、子のexit codeの伝達を確かめる。
- **親と子：** 実`main`をConfigだけ合成にして呼び、子は`rc.run_child`で実processとして起動する。shim経由でこのcheck fileが実`main`の`--worker`分岐を呼ぶ。P2では`contract_fn`などを置き換えず、実`resolve_active_contract`（pinした合成の契約）、実`_load_checkpoint_cpu`（`torch.save`した合成checkpoint）、実V3のconfig規則が動く。4種の失敗が固定codeで止まることも確かめる。
- **ガード：** 親も子も`s5_19_real_read_guard`の下で動かし、拒否が1件でもあればcaseは失敗する。
- **hashの対応：** 子は自分の`loaded_sources()`をprivate外に書き、集計行に`child_source_sha256`（子の間で違えば失敗）と`executed_script_sha256`（launcher）を出す。shimはこのcheck fileが生成する。
- **限界：** 既定のConfig（実path）での`main`は通らない。pathを差し替える本番の引数は足していない。

### 196.5 合成確認の追加と件数

| 確認 | 追加 | 件数 |
| --- | --- | --- |
| A-CMP-12 `shared_has_no_private` | 実file経路で書かれた検証記録の項目（private、mode 0600、schema、C0の同一性・完了・固定epochのhash、26 runが`missing`、端末のhash、共有に出ないこと） | 67 caseのまま |
| V1 `V-SR-1` | `restart_before_first_epoch`と`finalize_after_*`に、`startup`、`process_memory`、`rss_high_water_bytes`の有無と形 | 229 caseのまま |
| window（手計算） | hashの固定、記録の形、別run・別契約・別split、検証後の変更、記録外、欠落の表示、共有と非共有 | 17→24 |
| writer | 比較CLIの`verified_runs_record`と実writerで書いた記録を集計に渡す | 3→4 |
| P1/P2の準備 | §196.4の5 case | 16→21 |

A-CMPの手計算表に同一性を足す補助（`table_with_identities`）には、`load_run`が新たに返す2項目を加えた。期待値は変えていない。

### 196.6 source候補

98ファイルの集合は変わらない。hashが変わったのは`compare_stage5_s5_19_runs.py`、`train_stage5_s5_19.py`、`stage5/s519/runtime.py`、`checks/dummy/s5_19_acmp_cases_cli.py`、`checks/dummy/s5_19_v1_cases_train.py`の5件で、`.sha256`と監査資料の付録を更新した。学習CLIと`runtime.py`はV1、V2、A-CMP、V3、4e-4のすべての記録に入るので、§191の開発時のrunは現在のsourceと一致しなくなった。集計、2本のwindowの確認、準備の確認と補助モジュールは集合に入れない。

### 196.7 文書

計画版3（§195の回答、実装、§7の実行コマンド）、監査資料版11（§0、§6、§8、§8.1、付録）、管理書版133、FILES.mdを同期した。

### 196.8 次の工程

1. 計画§7のコマンドで開発時の確認を実機で実行し、結果を提出する（source照合、`git_state`、回帰、A-CMP、4e-4、V1、下書き3本）。V2はGPUを使い未承認なので実行しない。
2. (5)の静的照合を行い、一覧を提出する。
3. 結果と一覧の監査を受ける。

V0完了、最終source固定、正式S19-6、P1/P2の実読取り、実E1〜E4、GPU実行、正式学習は未承認で、実行していない。S19-4の受入、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 197. (2)〜(4)の実装後の開発時の確認（2026-11-07 JST）

計画§7のコマンドを実機で実行した（ユーザー実行）。source固定の前の開発時の確認で、正式なS19-6ではない。実データ、GPU、学習は使っていない。V2は実行していない。本チャットはログとrunの記録を現在のsourceと静的に照合した。

### 197.1 結果

| 確認 | run | 結果 | 記録したsourceと現在 |
| --- | --- | --- | --- |
| source候補の照合 | — | 98件OK、exit 0 | — |
| `git_state` | — | 17件全pass、exit 0 | 4ファイル一致 |
| 回帰 | — | 10件全exit 0 | 記録にhashはない。直前の照合で98件一致 |
| A-CMP | `20261107T140610Z` | selftest exit 0、67/67 pass、`all_required_pass` true | 75ファイル一致 |
| 4e-4 | `20261107T140627Z` | input_check 259件、v3_selftest 127件、計386件全pass | `sources.txt`の93ファイル一致 |
| V1 | `20261107T140823Z` | selftest exit 0、229/229 pass、`all_required_pass` true | 74ファイル一致 |
| window（手計算） | — | 24件全pass、exit 0 | 7ファイル一致 |
| writer | — | 4件全pass、exit 0 | 44ファイル一致 |
| P1/P2の準備 | — | 21件全pass、exit 0 | 親33（§198で訂正。当初「親32」と誤記）、子33（`child_source_sha256`）、launcher 1（`executed_script_sha256`）がすべて一致 |

下書き3本の記録は計118項目（7＋44＋33＋33＋1、重複を含む）で、不一致は0件だった（§199.1）。

### 197.2 追加した確認項目

- **A-CMP-12 `shared_has_no_private`：** 検証記録の8項目（書き出しとmode、schema、同一性、完了、固定epochのhash、26 runの`missing`、端末のhash、共有に出ないこと）がすべてtrue。
- **V1 `V-SR-1`：** `restart_before_first_epoch`と`finalize_after_*`の4条件で、`startup_at_every_attempt_start`、`memory_at_every_attempt_end`、`high_water_at_every_epoch`がすべてtrue。値は形だけを見ており、時間やRAMの大きさの確認ではない。
- **P1/P2の入口：** 親と子が実processで動き、実契約の解決、実checkpointの読込み、4種の失敗の固定codeを含めて21件がpassした。ガードの拒否は0件だった（あればcaseが失敗する）。ログ中の`[P1] stopped ...`、`[P2] stopped ...`は既存の拒否caseが出す想定どおりの行である。入口caseの端末出力はcase内で捕捉し、固定行と照合している。

### 197.3 ログ

| ログ | SHA-256 |
| --- | --- |
| `.tmp/log_261107_s196_sources.log` | `d149de5d275e0df0c5bbcd3819ed1fe723800c3407c1037a4cc58f9dfaed4d03` |
| `.tmp/log_261107_s196_git_state.log` | `687507df48cb5c411d11d1a6fbea186e38a410d98e08198ac5ee888be6e077a3` |
| `.tmp/log_261107_s196_regression.log` | `32bcdd1387622333a18857fde09eb57d0082fb03d5f116627c9cb4009bbb831f` |
| `.tmp/log_261107_s196_acmp.log` | `a90602863347a3cc20c9552ca201ab9317bff593e6c8bd32a4c732f744dfe63d` |
| `.tmp/log_261107_s196_cpu_4e4.log` | `28f4151faf65314c6e260e1919ab8db5a87e86e80269f46951e210f4cb15f5f8` |
| `.tmp/log_261107_s196_v1.log` | `1b873f3234f8fccde1bb14cc54d15a81465146a786cd85e87379d7490965f6d7` |
| `.tmp/log_261107_s196_drafts.log` | `b3a5dfaf26faa3a69f223119c261e3e141b0f8a9c6d21d6acaa011573748ace1` |

source照合のログは§190のものと同じ内容（98件OKとexit）なので、SHA-256も同じである。

### 197.4 位置付けと次の工程

- (2)〜(4)の開発時の確認として、§195〜§197の監査を依頼する。§191の開発時の記録は当時のsourceに対して保持し、今回の結果で置き換えたとは扱わない。
- 下書き6ファイルの受入、(2)の範囲の妥当性、A案・a案の実装の受入は、監査の判断による。`main`の実path設定が合成では通らない限界は残る。
- 次に(5)の静的照合を行い、一覧を提出する。

V0完了、最終source固定、正式S19-6、P1/P2の実読取り、実E1〜E4、GPU実行、正式学習は未承認で、実行していない。S19-4の受入、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 198. 管理回答：S196〜S197の実装・合成結果の監査（2026-11-07 JST）

### 198.1 判定

S196〜S197、残事項計画、比較CLI・window集計・学習CLI・runtime・入口検査の変更、提出ログとrunファイルを確認した。**残事項(2)〜(4)の実装と開発時確認を受け入れる。S185.5の条件を満たす範囲で、下書き6ファイルを実装・合成検証済みとして受け入れる。** 今回の変更に新たなコード上の阻害事項は確認していない。

受入は合成入力と確認した経路に限る。P1/P2の既定実pathでの実行、実データの内容、実学習の時間・RAMの成立は未確認である。**V0全体の完了・最終source固定・正式実行の承認とは分ける。** (5)の残範囲の静的照合は引き続き必要である。

### 198.2 記録の照合と件数訂正

| 検査 | 管理側確認 |
| --- | --- |
| source候補 | 98件すべて現在のhashと一致 |
| Git状態 | 17件、failed 0。記録された4ファイル一致 |
| 回帰 `20261107T140529Z` | 10件すべてexit 0、failed 0。sourceは直前照合による対応付けという既存の限界を維持 |
| A-CMP `20261107T140610Z` | 67件全pass、ID重複なし。全行同一sourceで75ファイル一致 |
| 4e-4 `20261107T140627Z` | 259＋127＝386件合格、sources 93件一致 |
| V1 `20261107T140823Z` | 229件全pass、ID重複なし。全行同一sourceで74ファイル一致 |
| window手計算 | 24件、failed 0、source 7件一致 |
| writer結合 | 4件、failed 0、source 44件一致 |
| P1/P2入口等 | 21件、failed 0。親source **33件**、子source 33件、launcher 1件がすべて一致 |

S197.3の7ログのSHA-256はすべて一致した。**S197.1の「親32」「計118項目」は、実ログでは「親33」「計119項目（7＋44＋33＋33＋1、重複を含む）」である。** ログのhash不一致や検査失敗ではなく、報告の件数の転記誤りとして訂正する。S197と、同じ件数を引用した現行文書を同期する。この記載訂正だけによる再実行は不要である。

管理側では変更・新規Python 23ファイルのAST構文確認、shell 2ファイルの`bash -n`、`git diff --check`を確認し、問題なし。動作検査の再実行、GPU・実データ読取り・学習は行っていない。

### 198.3 各実装の受入根拠と限界

**(2) P1/P2入口：受入。** launcherの実shell＋Python stub、合成Configでの親`main`、実processの子からの`--worker`経路、実契約解決・合成checkpoint読込みを確認した。親子のガード、固定codeでの停止、環境・引数・exitの伝達も合成確認に含む。親子sourceとlauncherのhashが記録され、shimの生成内容はhash対象の検査scriptで特定できる。子のsource記録はprivate領域外の合成検査用証跡であり、患者データの共有ではない。

本番のpath差替え引数は増えていない。既定Configの実path経路、実manifest・checkpoint内容は未確認である。今回の受入によってP1/P2の実読取り承認を代替しない。

**(3) A案：受入。** 比較CLIは検証済みrunの同一性・完了状態・完成epoch・固定epochのmanifest／metrics hashをprivate記録へ出す。集計は事前固定した期待hash、schema、27 run集合、重複key、run同一性、manifest／metricsと完了状態の一致を確認する。部分記録・欠落は明示し、0補完せず、記録外runや対象固定epochの不一致で停止する。ローカルh5 indexの一致だけを来歴の証明にしていない。

A-CMPのprivate記録項目と、writer・集計の結合結果を確認した。共有側へrun・epochの来歴一覧は出さず、private入力全体のhashのみを追加する設計を受け入れる。採否条件は変更しない。

運用では比較・集計中の対象runを更新しないこと、期待hashを検証記録から事前に固定することを維持する。証跡は対象固定epochの検証済みsnapshotであり、検証後の全checkpointや全非対象epochを再監査する仕組みとは説明しない。

**(4) a案：測定方法と実装を受入。** `main_entry_utc`とmonotonicによる起動準備時間は、OS起動や純粋なモデル復元時間と区別されている。新規・resume・再開始・finalize-onlyのattempt開始に共通して記録される。`VmHWM`はkBからbytesへ換算し、取得不能はNone、epochのresourcesと終了時のprocess_memoryへ記録する。終了時記録にはfinalize後も含み、技術的失敗経路にも記録を追加している。

V1の再開始・finalize 3条件で、startup・attempt終了memory・epoch high-waterの検査項目がすべて真であることを確認した。これは値の形と記録経路の確認であり、実学習での時間・RAM上限の成立ではない。主process累積peak、同一process内の過去呼出しを含むこと、子processを含まないこと、attempt開始前の失敗は未記録という限界を維持する。

### 198.4 次工程と承認境界

次は(5)の静的照合を進め、Policy・検証仕様との対応、差異、未確認範囲を一覧で提出する。着手承認はS195から継続しており、今回改めて許可を待つ必要はない。新たな挙動変更は一覧の判断後に行う。

本回答の受入と件数訂正を管理書・監査資料・残事項計画・索引へ同期する。下書き6ファイルの受入と、98ファイルのsource候補集合は別の管理事項であり、受入だけで候補集合へ自動追加しない。最終固定対象と後続独立確認対象を明示する。

**(5)等のV0残事項を確認するまで、V0完了・最終source固定・正式S19-6開始は保留する。** P1/P2実読取り、実E1〜E4、GPU、正式学習の新たな承認は与えない。S19-4受入、H4等の既存留保、internal_test封印を維持する。

## 199. §198の同期と件数の確認（2026-11-07 JST）

§198を受け、受入の内容を文書へ同期した。コードは変えていない。

### 199.1 件数の確認

ログ`.tmp/log_261107_s196_drafts.log`の集計行から、記録の数を数え直した。

| 確認 | `source_sha256` | `child_source_sha256` | `executed_script_sha256` |
| --- | --- | --- | --- |
| window（手計算） | 7 | — | — |
| writer | 44 | — | — |
| P1/P2の準備 | 33 | 33 | 1 |

- **親33：** §198の訂正のとおりで、§197.1の「親32」は本チャットの転記誤りだった。§197.1を訂正した（誤記の旨を残した）。
- **延べ項目数：** 7＋44＋33＋33＋1＝**118**である。§198.2の内訳（7＋44＋33＋33＋1）の合計も118で、「119」は合計の誤りと考える。§197.1の「計118項目」は維持し、内訳を書き加えた。不一致は0件である。

### 199.2 文書の同期

| 文書 | 同期 |
| --- | --- |
| 残事項計画版5 | §0の状態と§6の順序に§198の受入と範囲（P1/P2の既定実path、実データの内容、実学習の時間・RAMは含まない）を記した。(5)は継続 |
| 監査資料版13 | §0の状態、§8のP1/P2・window・D-14／15の行、§8.1の後続の独立確認の2行。受入だけで98ファイルの集合へ自動で加えないこと、A案の運用条件（比較・集計中に対象runを更新しない、期待hashは事前に固定、証跡は対象固定epochの検証済みsnapshot）、a案の限界を書いた |
| 管理書版135 | 状態、P1/P2・window・下書き6ファイルの行 |
| FILES.md | 残事項計画の版 |

最終固定の対象は付録の98ファイル（比較CLI・学習CLI・`runtime.py`の§196の変更を含む）のままで、下書き6ファイルと補助モジュールは後続の独立確認の対象である（監査資料§8.1）。

### 199.3 次の工程

(5)の静的照合を行い、対象、Policy・検証仕様との対応、差異、未確認範囲の一覧を提出する。挙動の変更は一覧の判断の後に行う。

V0完了、最終source固定、正式S19-6は(5)などの残事項の確認まで保留する。P1/P2の実読取り、実E1〜E4、GPU実行、正式学習は未承認で、実行していない。S19-4の受入、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 200. 管理回答：S199の文書同期・件数訂正の監査（2026-11-08 JST）

### 200.1 判定と管理側の訂正

S199、残事項計画版5、監査資料版13、管理書版135、索引、S197の実ログを確認した。**S199の件数確認は正しく、受入内容と承認境界の文書同期も妥当と判断する。**

**S198の「延べ119項目」は管理側の加算誤りである。申し訳ありません。正しくは7＋44＋33＋33＋1＝118項目である。** 親sourceが32ではなく33件という訂正は正しいが、総数を119へ変更する指示は誤りだった。S198.2・更新履歴の119、および同節の管理回答で依頼した総数訂正は、本節により118へ訂正する。S197.1の計118項目を維持し内訳を明記したS199の対応を受け入れる。検査や証跡の不一致ではなく、報告上の算術誤りであり、合格済み検査の再実行は不要である。

### 200.2 再確認した証拠

`.tmp/log_261107_s196_drafts.log`の集計行から次を再集計した。

| 対象 | 親source | 子source | launcher |
| --- | ---: | ---: | ---: |
| window手計算 | 7 | — | — |
| writer | 44 | — | — |
| P1/P2準備 | 33 | 33 | 1 |

延べ118項目のhashはすべて現在のファイルと一致した。ログのSHA-256は`b3a5dfaf26faa3a69f223119c261e3e141b0f8a9c6d21d6acaa011573748ace1`でS197と一致する。source候補98ファイルも全件一致しており、S197の証跡に対応する対象sourceが維持されていることを確認した。管理側で動作検査・GPU実行・実データ読取りは行っていない。

### 200.3 文書同期と軽微な補足

(2)〜(4)・下書き6ファイルの受入を合成入力と確認済み経路に限定し、実path・実データ・実学習の資源成立と区別した同期を確認した。98ファイルの最終固定候補と後続の独立確認対象を区別する扱い、A案の対象run不変・期待hash事前固定、a案の測定範囲も維持されている。

軽微な参照残りとして、**管理書の「V0の残事項」行は残事項計画をまだ版3（S193〜S196）と表記している**。次の文書同期で現行版5（S199）へ揃える。内容の受入判断を覆す事項ではなく、この修正のために(5)の静的照合を止めたり、合成検査を再実行したりする必要はない。

### 200.4 次工程・承認境界

S198で受け入れた(2)〜(4)・下書き6ファイルの判断は維持する。次は既に承認済みの**(5)残範囲の静的照合**を進め、対象・Policy／検証仕様との対応・差異・未確認範囲を提出する。S199は同期報告であって、(5)の完了報告ではない。

したがって、**V0完了・最終source固定・正式S19-6開始は引き続き保留**する。P1/P2実読取り、実E1〜E4、GPU・正式学習への新たな実行承認は与えない。S19-4受入、H4等の既存留保、internal_test封印を維持する。

## 201. 残事項(5)の静的照合 第1版（2026-11-08 JST）

§198.4・§200.4の承認に基づき、(5)の静的照合を行い、[V0残範囲の静的照合](stage5_s5_19_v0_static_review.md)版1にまとめた。**コードは変えていない。実行したのは、error codeとcatalogの対応を数えるstdlibだけの走査で、検査や学習のコードは実行していない。** 実データは読んでいない。

### 201.1 §200.3の指摘

管理書の「V0の残事項」の行の計画版を版5（§193〜§199）に直した（管理書版136）。

### 201.2 照合した範囲

| 対象 | 結果 |
| --- | --- |
| `errors.py`、`evaluation_records.py`、`infer_stage5_s5_19.py`、`train_stage5_s5_19.sh`（全体） | R5-1〜R5-4 |
| `evaluate_stage5_geometry.py`の`diagnose-s519` | 差異なし（R5-5は情報） |
| `stage5/geometry/*` | S5-19の基準より前の`9902b3d`から変更なし。S5-19からは既存の関数を呼ぶだけ |
| V1・V2のcase | 検証仕様§3の43 IDとcatalogの段階はすべて一致。V1の一部の本体（V-KEY-1、V-INIT-1b／1c、V-VID-1）を読み、差異なし |
| Policy §1〜2・§7.3 | 継承条件の固定値（radius・nsample・dropout、float32・AMPなし、Full-gradient）と、結果管理の区別を確認。差異なし |

### 201.3 差異と判断事項

| ID | 重さ | 内容 | 案 |
| --- | --- | --- | --- |
| **R5-1** | 中 | 学習launcherは`env -i`の子に`LD_LIBRARY_PATH`（torchのlib）、`CONDA_PREFIX`、`CUDA_HOME`、`TORCH_CUDA_ARCH_LIST`を渡さない。PointNeXtをGPUで動かした既存のlauncher（`train_stage5.sh`、V2、R-3）はtorchのlibを`LD_LIBRARY_PATH`に置き、V3のlauncherは`env -i`の下で渡して4e-4で検査されている。学習launcherの確認はこれを見ない。正式runの子でCUDA拡張の読込みに失敗する可能性があるが、実機では確かめていない（失敗なら起動時に止まる） | **案1（推奨）：** V3のlauncherと同じく渡し、4e-4の`train_sh`の確認に項目を加える（学習launcherは98ファイルの集合に入るので、4e-4とV1の開発時の確認を再実行する）。案2：変えずに、S19-9の前の起動確認で見る |
| R5-2 | 低 | 推論CLIは`--label`とrunのpreset・seed・epoch・collectionの対応を書込み時に確かめず、runの同一性を`run.json`と比べない。読む側が拒否するので比較・診断には入らない | 再推論の承認時に先頭の照合を加える。今回は変えない |
| R5-3 | 情報 | `preset_not_implemented`は定義だけで未使用 | 残す |
| R5-4 | 情報 | 評価directoryの`videos`はkeyだけ照合。件数は消費側（diagnose-s519、比較CLI）で照合済み | 変えない |
| R5-5 | 情報 | diagnose-s519は`training_retained`だけを受ける（Q1と一致） | 再推論の承認時に別途決める |

### 201.4 未確認の範囲

V2のcase本体、V1の他の本体、`stage5/geometry/*`の中身（S5-19のPolicyとの照合として）、検証仕様§4〜§8、並行作業報告§1.3の「一部のみ」の範囲は読んでいない（静的照合§6）。**これらに差異がないことは示していない。**

### 201.5 判断をお願いする点

1. R5-1を案1と案2のどちらで扱うか。
2. §201.4の範囲を続けて読むか、どこで照合を区切るか。
3. R5-2〜R5-5の扱い（記録だけで変更しない、という案）でよいか。

V0完了、最終source固定、正式S19-6は保留する。P1/P2の実読取り、実E1〜E4、GPU実行、正式学習は未承認で、実行していない。S19-4の受入、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 202. 管理回答：S201の確認結果と残事項(5)の進め方（2026-11-08 JST）

### 202.1 確認結果

S201、[V0残範囲の静的照合](stage5_s5_19_v0_static_review.md)版1、学習launcherとV3 launcherの環境設定、推論CLIの該当経路を確認した。管理書の残事項計画の版参照が修正されたことも確認した。

**S201は残事項(5)の中間報告として受領する。** 確認済みと未確認の範囲が区別されており、V0全体の完了報告とは扱わない。管理側は今回、検査scriptの動作実行、GPU実行、実データ読取りを行っていない。

### 202.2 判断1：R5-1は案1を採用

**学習launcherの子環境をV3の方式に合わせる限定修正を進めてよい。** 現行の`env -i`により`LD_LIBRARY_PATH`等が引き継がれないことはコードでも確認した。ただしCUDA拡張の読込み失敗が実機で発生したと確認したわけではなく、現時点では起動互換性上の懸念である。

- 使用するPythonと整合するtorchのlib・環境の所在を求め、V3と同じ環境契約に沿って必要な変数を明示的に渡す。親環境を無制限に継承する変更にはしない。
- `train_sh`の合成確認へ、必要な環境の伝達と、不要な変数の非伝達を追加する。既存の引数・確認条件・実読取り境界を維持する。
- launcherと検査の変更をsource候補・監査資料へ反映し、4e-4とV1の開発時確認を行う。他の記録についてもsource集合との交差を明示し、旧runを変更後sourceに一致すると扱わない。
- 合成確認で保証できるのは環境の組立てと伝達までである。実機GPUでの拡張読込み成立は後続の承認済み検証で確認し、今回の合成結果だけで成立済みとしない。

### 202.3 判断2：残範囲を固定して静的照合を継続

**照合は続行する。ただし、全履歴・全既存コードを無条件に読み直す工程にはしない。** 次の区分で残事項(5)の一覧を更新する。

| 対象 | 必要な確認と区切り |
| --- | --- |
| V1・V2の未読case本体 | 検証仕様との対応、fixture・実経路・置換箇所、期待値、失敗や未定義の扱いを優先して確認する。IDと段階の一致だけで本体確認を代替しない |
| 検証仕様§4〜§8 | 現行の段階・実行条件・比較契約・採否・記録の扱いと照合する。過去の管理回答による改定があれば、現行判断と根拠を示す |
| 既存geometry、受入済みのinput_check・V3・A-CMP等 | 過去の監査・回帰証拠と現行sourceの対応を示す。S5-19との接続部分、以後の変更、既存証拠で覆えない箇所を重点確認する。変更がないことだけを仕様適合の証明にはしない |
| Policyの解釈上の注意 | 対応コードを無理に作らず、実験・報告・判断のどこに反映されるかを記す。コード対応がないことと確認不要を混同しない |

**区切りの条件：** 残事項一覧の各対象を「今回照合済み」「既存証拠に依拠し、接続・差分を確認済み」「後続工程で確認する理由・期限を明示」のいずれかに整理する。根拠のない未確認項目を残したまま(5)完了とはしない。一覧と差異への対応を管理側へ提出し、その確認後にV0完了・最終固定を判断する。

照合への着手承認は継続する。新たに発見した挙動変更は一覧への判断後に行う。R5-1の限定修正は本節で承認済みとして進めてよい。

### 202.4 判断3：R5-2〜R5-5は今回は記録のみ

| ID | 管理回答 |
| --- | --- |
| R5-2 | 今回は推論CLIを変更しない。再推論を承認する前に、labelとpreset・seed・epoch・collectionの対応、およびrun.jsonとmanifestの同一性の照合を必須確認事項とする。消費側の拒否があることを、誤った評価directoryを生成してよい理由にはしない |
| R5-3 | 未使用の`preset_not_implemented`は残してよい。定義だけで未使用という事実を記録し、検査済み経路とは数えない |
| R5-4 | 件数・動画集合の照合を消費側で行う現行の分担を維持する。今後、消費側を経由しない利用を追加する場合は、その利用経路の確認責任を別途決める |
| R5-5 | 通常経路を`training_retained`に限定する現行仕様を維持する。再推論を承認する際には、producerだけでなくdiagnosis側の受入条件と検証も合わせて決める |

### 202.5 次工程・承認境界

管理書・残事項計画・静的照合書へ本回答を同期し、R5-1の限定修正・合成確認と、202.3の残照合を進める。今回の追記は報告書のみであり、コードは変更していない。

**V0完了・最終source固定・正式S19-6開始は引き続き保留する。** P1/P2実読取り、実E1〜E4、GPU実行、正式学習の新たな承認は与えない。S19-4受入、H4等の既存留保、internal_test封印を維持する。

## 203. R5-1の修正と§202の同期（2026-11-08 JST）

§202を受け、R5-1を案1で修正し、回答を文書へ同期した。**確認は`bash -n`、`py_compile`、`git diff --check`、`sha256sum -c`だけで、変更したコードは実行していない。** 実データは読んでいない。

### 203.1 R5-1の修正

| ファイル | 変更 |
| --- | --- |
| `train_stage5_s5_19.sh` | 子は`env -i`のまま。CONFIRMなどの確認を通った後、子を起動する直前に、使用するPythonからtorchの`lib`を求める。求められなければ`torch_unavailable`でexit 1とし、子を起動しない。子へ`CONDA_PREFIX`、`CUDA_HOME`（＝`CONDA_PREFIX`）、`TORCH_CUDA_ARCH_LIST=12.0`、`LD_LIBRARY_PATH`（torchのlib、`CONDA_PREFIX`の`lib`・`lib64`、呼出し元の値の順）を明示的に渡す。V3のlauncherと同じ組立てである。その他の変数は従来どおり許可した9個だけで、親の環境を無制限には継承しない。引数、確認条件、dry_runは変えていない |
| `checks/dummy/check_dummy_s5_19_input_check.py`（4e-4） | `train_sh:library_environment`（4変数が渡り、`LD_LIBRARY_PATH`はstubのtorch libで始まる）と`train_sh:no_torch_library_starts_nothing`（torchのlibが求められなければexit 1で子を起動しない）を追加。`train_sh:environment_does_not_pass`に`PYTHONPATH`、`TEACHER_EXPECTED_JSON`の非伝達を加えた。stubに、torchのlibの問合せを失敗させる指定を加えた（既定は従来どおり） |

**保証の範囲（§202.2）：** 合成確認が示すのは環境の組立てと伝達までである。実機のGPUでPointNeXtのCUDA拡張が読み込めることは、後続の承認済みの検証で確かめる。今回の結果だけで成立済みとはしない。

### 203.2 source候補と影響

98ファイルの集合は変わらない。hashが変わったのは`train_stage5_s5_19.sh`と`checks/dummy/check_dummy_s5_19_input_check.py`の2件で、`.sha256`と監査資料の付録を更新した。

| 記録 | 交差 | 扱い |
| --- | --- | --- |
| V1（74） | 学習launcher | §197のrunは現在のsourceと一致しない。再実行する |
| A-CMP（75） | 学習launcher | 同上 |
| 4e-4（93） | 学習launcher、4e-4の確認 | 同上。input_checkの件数は259→261になる |
| V3（89） | 学習launcher | 未実行の段階で、記録はない |
| V2（82） | 学習launcher | GPUを使い未承認なので実行しない。§153・§155の旧runは当時のsourceに対して保持する |

旧runを変更後のsourceに一致するとは扱わない。

### 203.3 §202の同期

- [静的照合](stage5_s5_19_v0_static_review.md)版2：§2.1にR5-1〜5の回答と対応、§6.1に区切りの条件と照合の区分を加えた。
- 残事項計画、監査資料、管理書、FILES.mdを同期した。

### 203.4 開発時の確認

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_261108_s203
sha256sum -c ../docs/stage5/s5-19/stage5_s5_19_v0_source_candidate.sha256 > ${L}_sources.log 2>&1; echo "exit=$?" | tee -a ${L}_sources.log
bash checks/dummy/check_dummy_s5_19_acmp.sh 2>&1 | tee ${L}_acmp.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" | tee -a ${L}_acmp.log
bash checks/dummy/check_dummy_s5_19_4e4_selftests.sh 2>&1 | tee ${L}_cpu_4e4.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" | tee -a ${L}_cpu_4e4.log
bash checks/dummy/check_dummy_s5_19_v1.sh 2>&1 | tee ${L}_v1.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" | tee -a ${L}_v1.log
```

期待する件数：A-CMP 67、4e-4は input_check 261＋v3_selftest 127＝388、V1 229。回帰、`git_state`、下書きはsourceの交差がないので含めない。失敗は報告し、期待値は緩めない。

### 203.5 次の工程

1. §203.4の結果の提出と解析。
2. (5)の残照合を§202.3の区分で続け、静的照合の版3で一覧を更新する。

V0完了・最終source固定・正式S19-6は保留。P1/P2実読取り・実E1〜E4・GPU・正式学習は未承認。S19-4受入、H4の留保、旧結果、internal_test封印を維持する。

## 204. R5-1の修正後の開発時の確認（2026-11-08 JST）

§203.4のコマンドを実機で実行した（ユーザー実行）。source固定の前の開発時の確認で、正式なS19-6ではない。実データ、GPU、学習は使っていない。本チャットはログとrunの記録を現在のsourceと静的に照合した。

| 確認 | run | 結果 | 記録したsourceと現在 |
| --- | --- | --- | --- |
| source候補の照合 | — | 98件OK、exit 0 | — |
| A-CMP | `20261108T114603Z` | 67/67 pass、`all_required_pass` true | 75ファイル一致 |
| 4e-4 | `20261108T114622Z` | input_check 261件、v3_selftest 127件、計388件全pass | `sources.txt`の93ファイル一致 |
| V1 | `20261108T114818Z` | 229/229 pass、`all_required_pass` true | 74ファイル一致 |

**R5-1の項目：** 4e-4の`train_sh:*`は11件すべてpass。新設の`train_sh:library_environment`と`train_sh:no_torch_library_starts_nothing`、非伝達の項目を加えた`train_sh:environment_does_not_pass`を含む。示すのはstubに対する環境の組立てと伝達までで、実機GPUでのCUDA拡張の読込みの成立ではない（§202.2）。

| ログ | SHA-256 |
| --- | --- |
| `.tmp/log_261108_s203_sources.log` | `d149de5d275e0df0c5bbcd3819ed1fe723800c3407c1037a4cc58f9dfaed4d03` |
| `.tmp/log_261108_s203_acmp.log` | `cb26782d22fab399280d7b69bcba2aa0e51fb9c4f5c2e7d7d189489612429fb5` |
| `.tmp/log_261108_s203_cpu_4e4.log` | `e60b490429c487ac7390d794505b746cc931cc3c7c61561b0b92618de0794507` |
| `.tmp/log_261108_s203_v1.log` | `b63dcf13296e3165eeaf0ceca142a1cd24d0522feb5dce75ba2111b8313e3506` |

source照合のログは内容が同じ（98件OKとexit）なので、§190・§196と同じSHA-256である。§197の記録は当時のsourceに対して保持し、今回の結果で置き換えたとは扱わない。V2は実行していない。

**次の工程：** R5-1の修正と確認の監査を依頼する。(5)の残照合を§202.3の区分で続け、静的照合の版3で提出する。

V0完了・最終source固定・正式S19-6は保留。P1/P2実読取り・実E1〜E4・GPU・正式学習は未承認。S19-4受入、H4の留保、旧結果、internal_test封印を維持する。

## 205. 管理回答：S203・S204のR5-1修正と合成結果の監査（2026-11-08 JST）

### 205.1 判定

S203・S204、学習launcher・4e-4検査の差分、V3 launcherとの対応、提出ログ・run記録、source候補、静的照合書・管理書を確認した。**R5-1の限定修正と開発時確認を受け入れ、子環境の組立て・伝達に関する指摘を解消とする。** 今回のコード変更に追加の阻害事項は確認していない。

実機GPUでのPointNeXt CUDA拡張の読込み成立を確認したものではない。この後続確認と、(5)の残静的照合は引き続き残る。V0全体の完了・最終source固定は承認しない。

### 205.2 修正コードの確認

- `env -i`を維持し、既存の確認条件を通過した後に使用するPythonへtorchのlibを問い合わせ、取得に失敗すれば`torch_unavailable`でexit 1となり学習子processを起動しない。
- V3と同じ構成で、torch libを先頭にした`LD_LIBRARY_PATH`と`CONDA_PREFIX`、`CUDA_HOME`、`TORCH_CUDA_ARCH_LIST`を明示的に渡す。その他の環境は既存の許可リストに限定される。引数・dry_run・確認条件を緩めていない。
- 検査は必要な環境の伝達、torch問い合わせ失敗時の停止、`PYTHONPATH`・`TEACHER_EXPECTED_JSON`等の非伝達を確認する。元の引数・確認条件・子exit伝達の確認も保持している。

実行環境では、指定Pythonと`CONDA_PREFIX`を整合させる必要がある。現行は呼出し元の`CONDA_PREFIX`を優先するV3と同じ方式で、両者の一致を自動検証する実装ではない。合成確認の受入を、任意のPython／Conda構成で動作する保証に広げない。正式段階前の環境・native拡張実体の記録（J-1）を維持する。

### 205.3 提出結果とsourceの照合

| 対象 | 管理側の確認 |
| --- | --- |
| A-CMP `20261108T114603Z` | 67件全pass、ID重複なし、収集完了・全必須合格ともtrue。全行同一source、75ファイルすべて現在と一致 |
| 4e-4 `20261108T114622Z` | input_check 261件＋V3 selftest 127件＝388件合格。sources 93ファイルすべて現在と一致 |
| V1 `20261108T114818Z` | 229件全pass、ID重複なし、収集完了・全必須合格ともtrue。全行同一source、74ファイルすべて現在と一致 |
| source候補 | 98件すべて現在のhashと一致。集合は増えておらず、candidateのまま |

4e-4の`train_sh:*`11件を個別に確認し、新設の`library_environment`、`no_torch_library_starts_nothing`と拡張された`environment_does_not_pass`を含めすべてpassだった。S204に記載された4ログのSHA-256も一致した。

管理側の追加実行は変更PythonのAST構文確認、学習launcherの`bash -n`、`git diff --check`で、問題なし。動作検査の再実行、実データ読取り、GPU実行・学習は行っていない。

今回の結果はsource固定前の開発時証拠であり、正式S19-6の合格とは扱わない。S197等の旧runは当時のsourceの証拠として保持する。source照合ログのhashが以前と同じなのはファイル名とOKの表示が同じためであり、source内容が同じことを示すものではない。今回の対応はrun内のsource hashと現行候補の照合で確認した。

### 205.4 文書同期と次工程

静的照合書版2の冒頭には「開発時の確認は未実行」が残り、管理書の「V0の残事項」行末には(5)全体について「未着手」が残っている。次の版で、それぞれ「S204で開発時確認済み・S205で受入」「第1版の照合済み、残範囲は継続」へ揃える。旧R5-1の問題記述は修正前の所見であることを明示する。これらは軽微な状態同期であり、検査の再実行や残照合の停止は不要である。

次はS202.3で固定した範囲の照合を継続し、静的照合書の次版で対象ごとの根拠・差異・未確認事項を提出する。R5-2〜5の記録のみとする判断、再推論承認前の必須確認、(2)〜(4)・下書き6ファイルの限定受入は維持する。

**V0完了・最終source固定・正式S19-6開始は引き続き保留。** P1/P2実読取り、実E1〜E4、GPU・正式学習の新たな実行承認は与えない。S19-4受入、H4等の既存留保、internal_test封印を維持する。

## 206. 残事項(5)の静的照合 版3（2026-11-08 JST）

§205を受け、§205.4の状態表記を直し、§202.3で固定した範囲の照合を続けた。結果を[静的照合](stage5_s5_19_v0_static_review.md)版3の§8にまとめた。**コードは変えていない。検査や学習のコードは実行していない。** 実データは読んでいない。

### 206.1 §205.4の同期

- 静的照合の冒頭：R5-1を「§204で開発時の確認済み、§205で受入」とした。R5-1の所見の行に「修正前（§201時点）の所見」と明記した。
- 管理書の「V0の残事項」：計画を版8（§193〜§204）、(5)を「第1版の範囲を照合済み、残範囲は§202.3の区分で継続」とした。

### 206.2 照合の結果（静的照合§8）

区分：A＝今回照合済み、B＝既存の証拠に依拠し接続・差分を確認済み、C＝後続の工程で確認（理由と期限）。

| 対象 | 区分 | 要点 |
| --- | --- | --- |
| V2のcase本体（G比較以外） | A | V-INIT-4、V-ADP-1・2・4・5、V-GRAD-1・5、V-VID-3・4、V-INF-1・3、V-CAP-1・2を読み、検証仕様§3・§7.2と一致。fixture、置換箇所、正常対照と負例の順、非有限・形の崩れの扱いを確認 |
| V2のG比較（`finalize_case`） | B／C | §146〜§155で監査・受入済み。V2の記録の集合には§196・§203で変わったファイルが入るので、§153・§155のrunは現行sourceと一致しない。S19-7（V2）で現行sourceに対して確かめる |
| V1のcase本体 | A／B | V-LOSS-1〜4、V-SMP-1・2、V-KEY-1、V-INIT-1a〜3、V-VID-1・2・5、V-INF-4・5、V-STOP-1を読み、一致。他は既存の受入と現行のV1の合格（§204）に依拠 |
| 検証仕様§4〜§8 | A／B | 段階、ID数、B1〜B4、K1〜K6、S4-1〜S4-7、§7.2の適用条件、版9の改訂と照合。**R5-6のほかは一致** |
| 既存のgeometry、input_check、V3、A-CMP | B | 過去の受入、§197・§204の現行sourceでの合格、S5-19との接続（diagnose-s519の呼出し、A-CMP-12、学習CLIのcheck A・B）を示し、既存の証拠で覆えない点（実データ、実結果）を挙げた |
| Policyの解釈上の注意 | A／C | Overlapは集約・lossで反映済み。因果の断定の回避、汎化悪化・shortcut、Pseudo-3Dの表現はS19-11の総括で扱う |

### 206.3 新たな差異R5-6（判断をお願いする）

Policy §7.3.1と検証仕様§7.2は、将来用Configのr/n/f切替を独立した合成fixtureで照合する（module不在・保存key・有効parameter）としている。V1のcaseには、`residual`・`layer_norm`・`ffn`のいずれかを`False`にしたmodelを作って照合する確認が見つからない。切替は初回CLIから到達せず、初回27 runの計算には影響しない。

- **案1（推奨）：** V1の既存の条件に確認項目を加える（catalogの件数229は変えない）。V1の記録の集合のsourceが変わるので、V1を再実行する。
- **案2：** 初回では検証しない理由を記録し、将来の独立実験の承認時に検証する。

### 206.4 (5)の区切り

§6.1の4区分のすべての対象をA・B・Cに整理し、区分Cには期限（S19-7、S19-11）を示した。根拠のない未確認の項目は残していない、と本チャットは判断する。R5-6の判断と本一覧の確認を受けて、(5)の完了を判断していただきたい。

V0完了・最終source固定・正式S19-6は保留。P1/P2実読取り・実E1〜E4・GPU・正式学習は未承認。S19-4受入、H4の留保、旧結果、internal_test封印を維持する。

## 207. 管理回答：S206・静的照合版3の監査とR5-6の判断（2026-11-08 JST）

### 207.1 確認結果・区切りの判断

S206と静的照合書版3、Policy §5.6・§7.3.1、検証仕様§7.2、`context.py`・Config／presetの切替実装、V1の該当case、V2の関連caseを確認した。**照合対象をA（今回照合）・B（既存証拠と接続／差分確認）・C（後続確認）へ整理した一覧を受け入れる。** 全既存コードを無条件に再読することは求めない。

ただし、一覧の受入と検査不足の解消は別である。**R5-6を未解消の検査不足として残し、(5)全体の完了・V0完了・最終source固定はその対応結果の確認まで保留する。** 管理側が今回全caseを動作検証した、または全行を独立再監査したという意味ではない。区分Bは記載された過去の受入と現行証跡に依拠する。

V2旧runと現行sourceの不一致を明示し、現行sourceのGPU検証をS19-7で行う区分は妥当である。S19-11で扱う解釈上の注意も後続必須事項として維持する。V3の実行はS19-8、実入力照合はE4の各承認前、27 run実結果はS19-11とし、後続確認を現在の合格へ読み替えない。

source候補98件は全件現在のhashと一致した。今回、管理側で検査・学習コードの実行、GPU・実データ読取りは行っていない。

### 207.2 R5-6への回答：案1を採用

**既存V1条件へ独立した合成fixtureの確認項目を加える案1を採用し、限定した検査追加への着手を承認する。** Policy §7.3.1と検証仕様§7.2が既に将来用r/n/f切替の合成確認を要求しているため、将来実験まで延期する案2は採らない。

コード上、C2Blockには各フラグに応じた分岐とmoduleの生成制御がある。一方、現行V1の`experimental_spec`利用は整除違反・型・hash・resume拒否等が中心で、Falseを含む構造を生成し、論理・module不在・保存key・有効parameterを独立に照合する確認は見当たらない。**初回27 runへの既知の計算不具合ではなく、仕様に対する検査網の不足**として扱う。

初回preset、上書き禁止、seed、採否条件は変更しない。本番の挙動修正が必要になった場合は、検査追加に紛れ込ませず差異として提出する。

### 207.3 検査追加の範囲・受入条件

- r/n/fの**全8組合せ**を小規模な独立fixtureで扱う。全オンを正常対照とし、同じ初期fusionの最終logitsだけで判定しない。fusionのzero-initがcontext差を隠すため、C2Blockの出力を直接、Policy §5.6の式から組んだ参照と比較する。
- rはMHA側とFFN側の入力加算だけを制御する。nはblockのLNを制御し、共通tokenizer LNを消さない。f=FalseではFFNとLN2を生成せず、第2残差も適用しない。全オフでもMHA経路であり、C0／C1への置換ではないことを確認する。
- moduleの不在、state_dictのkeyとshape、有効なnamed_parameters・parameter数を、フラグから独立に導いた期待と照合する。実装の生成関数をそのまま期待値として使わない。r自体にparameterはないので、parameter数だけでrの論理を確認したことにしない。
- requestedのr/n値はf=Falseでも勝手に変更しない。記録された有効構造・ブロック順序と実moduleを照合し、初回CLIから将来用切替が使用できない既存契約も維持する。
- 既存の適切な条件（V-KEY-1等）に追加して229 caseを維持する案は可。ただし組合せ別の確認結果を`values.checks`等で追えるようにし、8組合せの一部の失敗を全体passにまとめない。無関係な型拒否caseへ埋め込むより、構造・keyの確認と対応が明確な配置を選ぶ。
- 比較は既存のCPU比較規則を用い、閾値を新設・緩和しない。module構造・key・parameter数は完全一致、数値比較は既定の規則に従う。

変更した検査・依存sourceを候補一覧と監査資料へ反映し、**V1の開発時再実行と組合せ別の結果**を提出する。A-CMP・4e-4・V2・V3のsource集合との交差も記録する。変更したcaseを実行しない検査まで機械的に再実行する必要はないが、sourceが変わった旧runを現行source一致と扱ってはならない。最終固定後の正式検証は別である。

### 207.4 文書上の補足

静的照合書版3の§8は現行の整理として妥当だが、§1・§4・§6には第1版時点の「V2本体を読んでいない」「本版で未確認」等が残る。次の同期で旧時点の記録と明示するか、現行状態を§8参照へ更新する。R5-1の要約も修正前の所見と現在の解消状態を区別する。これらは軽微な文書同期であり、照合範囲を再び広げる理由にはしない。

R5-2〜5の扱いはS202.4を維持する。再推論の承認前に必要なproducer・consumer双方の確認を残し、今回追加で本番コードを変更しない。

### 207.5 ユーザー判断の要否と次工程

**今回、追加のユーザー判断は不要である。** R5-6は確定済みPolicyへの検査補完で、実験条件・時間予算・実データ読取り範囲を新たに変更する選択ではないため、管理回答として案1を決定する。

次はR5-6の検査追加、文書同期、V1の開発時結果の提出とする。結果確認後に(5)完了とV0の最終固定への移行を判断する。新たな不具合がなければ、既に区切った静的照合を最初から繰り返す必要はない。

本回答は限定した検査追加の承認であり、V0完了・最終source固定・正式S19-6開始の承認ではない。P1/P2実読取り、実E1〜E4、GPU実行、正式学習の新たな承認も与えない。S19-4受入、H4等の既存留保、internal_test封印を維持する。

## 208. R5-6の検査の追加（2026-11-08 JST）

§207の案1に従い、将来用のr/n/f切替の確認をV1に加えた。**確認は`py_compile`、未使用import・未定義名の簡易検査、`git diff --check`、`sha256sum -c`だけで、追加した検査は実行していない。** 本番のコードは変えていない。実データは読んでいない。

### 208.1 配置

V-KEY-1（state key・shape・parameter数を見る項目）の条件`C2-1`に、従来の確認を`keys`として残し、組合せ別の部分結果8個（`r1n1f1`〜`r0n0f0`）と`controls`を並べた。条件の結果は`combine`による最悪の状態で、1つの組合せの失敗を全体のpassにまとめない。組合せ別の結果は`values.parts`で追える。catalogの件数229は変えていない。

### 208.2 内容（§207.3との対応）

| §207.3の条件 | 実装 |
| --- | --- |
| 全8組合せ、全オンを正常対照 | `experimental_spec("C2-1", ...)`で8組合せのmodelを作る。全オンは初回の`C2-1`のblockと出力まで完全一致を確かめる |
| fusionのlogitsだけで判定しない | blockの出力を直接、Policy §5.1・§5.6の式をfloat64で独立に書いた参照と比べる（既存の`compare_forward`） |
| rは入力加算だけ、nはblockのLNだけ、f=FalseはFFN・LN2・第2残差なし、全オフもMHA | 参照の式で区別し、rだけを変えると出力が変わること（4組）、全オフがtokenそのものでもtokenの平均でもないことを確かめる。tokenizer LNとfusionが残ること |
| module不在、key・shape、有効parameter・parameter数を独立の期待で | 期待のkey・shapeとparameter数を、Policy §5.1・§5.5の値からフラグごとに書いた（実装の生成関数を期待値に使わない）。rにparameterがないので、rの論理は計算の比較とrだけの差で確かめる |
| 要求したr/nを変えない、有効構造・block順序と実moduleの照合、初回CLIから使えない | specと有効構造の記録のr/n/fが要求どおり。block順序をPolicy §5.6から独立に書いた順序と照合。作成moduleの記録と実moduleの一致。8組合せの構造hashが互いに、また初回と異なる。初回の入口は`config_override_refused`で拒否 |
| 閾値を新設・緩和しない | 構造・key・parameter数は完全一致、数値は既定のF（logits最大絶対差≤1e-5） |

### 208.3 §207.4の文書同期

[静的照合](stage5_s5_19_v0_static_review.md)版4：§1・§4・§6を版1時点の記録と明示し、現行の整理を§8に置いた。R5-1の要約は修正前の所見と、§205での解消を分けた。R5-6の行を更新し、§8.7に追加した検査を記した。

### 208.4 source候補と交差

98ファイルの集合は変わらない。hashが変わったのは`checks/dummy/s5_19_v1_cases_model.py`の1件で、`.sha256`と監査資料の付録を更新した。

| 記録 | 交差 | 扱い |
| --- | --- | --- |
| V1（74） | あり | 再実行する（§208.5） |
| 4e-4（93） | あり（実行しないcaseのsourceとして記録） | 再実行しない。§204の4e-4 runは現行sourceと一致しないと扱う |
| V2（82） | あり | GPUを使い未承認なので実行しない。旧runは当時のsourceに対して保持する |
| V3（89） | あり | 未実行 |
| A-CMP（75） | なし | §204の記録は現行sourceと一致したまま |

### 208.5 開発時の確認

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_261108_s208
sha256sum -c ../docs/stage5/s5-19/stage5_s5_19_v0_source_candidate.sha256 > ${L}_sources.log 2>&1; echo "exit=$?" | tee -a ${L}_sources.log
bash checks/dummy/check_dummy_s5_19_v1.sh 2>&1 | tee ${L}_v1.log; rc=${PIPESTATUS[0]}; echo "exit=${rc}" | tee -a ${L}_v1.log
```

期待：V1 229件。V-KEY-1 `C2-1`の`values.parts`に、`keys`、8組合せ、`controls`の部分結果がある。失敗は報告し、期待値は緩めない。

V0完了・最終source固定・正式S19-6は保留。P1/P2実読取り・実E1〜E4・GPU・正式学習は未承認。S19-4受入、H4の留保、旧結果、internal_test封印を維持する。

## 209. R5-6の検査の開発時の結果（2026-11-08 JST）

§208.5のコマンドを実機で実行した（ユーザー実行）。source固定の前の開発時の確認で、正式なS19-6ではない。実データ、GPU、学習は使っていない。本チャットはログとrunの記録を現在のsourceと静的に照合した。

| 確認 | 結果 |
| --- | --- |
| source候補の照合 | 98件OK、exit 0 |
| V1 `20261108T121609Z` | 229/229 pass、`all_required_pass` true、`collection_complete` true。記録の74ファイルが現在と一致（`s5_19_v1_cases_model.py`は`7fd17d61a2de…`） |

**V-KEY-1 `C2-1`の部分結果：**

| 部分結果 | 状態 | 内容 |
| --- | --- | --- |
| `keys` | pass | 従来の5項目 |
| `r1n1f1`、`r1n1f0`、`r1n0f1`、`r1n0f0`、`r0n1f1`、`r0n1f0`、`r0n0f1`、`r0n0f0` | すべてpass | 各組合せで構造の11項目がすべてtrue。parameter数はf・nの組で12,704（f1n1）、12,576（f1n0）、4,288（f0n1）、4,224（f0n0）で、独立に書いた期待と一致し、rでは変わらない。Policyの式による参照とのlogits最大絶対差は2.2e-8〜6.3e-7（基準1e-5） |
| `controls` | pass | 全オン＝初回`C2-1`の出力の完全一致、rだけの差で出力が変わる（4組）、全オフはtokenでも平均でもない、8組合せの構造hashが互いに・初回と異なる、初回の入口が切替を拒否、の5項目 |

| ログ | SHA-256 |
| --- | --- |
| `.tmp/log_261108_s208_sources.log` | `d149de5d275e0df0c5bbcd3819ed1fe723800c3407c1037a4cc58f9dfaed4d03` |
| `.tmp/log_261108_s208_v1.log` | `0eb57e8872916fe8f835debdefb4e21fea27f0f4872f403a41ee4a2700299276` |

source照合のログのSHA-256が以前と同じなのは表示が同じためで、sourceの内容が同じことは示さない（§205.3）。sourceの対応はrun内のhashで確かめた。

**位置付け：** R5-6の検査不足は、合成fixtureでの論理・module不在・保存key・有効parameterの確認として補った。将来の独立実験の承認や、初回27 runの条件の変更ではない。§204の4e-4の記録は現行sourceと一致しない扱いのまま（実行しないcaseのsource）。V2は実行していない。

**判断をお願いする点：** R5-6の解消と、(5)の完了。その後のV0の完了・最終source固定への移行の判断。

V0完了・最終source固定・正式S19-6は保留。P1/P2実読取り・実E1〜E4・GPU・正式学習は未承認。S19-4受入、H4の留保、旧結果、internal_test封印を維持する。

## 210. 管理回答：S208・S209の監査、R5-6・残事項(5)の受入と最終固定への移行（2026-11-08 JST）

### 210.1 判断事項への回答

**R5-6を解消として受け入れ、残事項(5)の静的照合を完了と判断する。V0の静的監査は通過とし、最終source固定へ進めてよい。** 本回答で追加のユーザー判断は不要である。既存Policyの検査不足を補ったもので、初回27 runの条件・採否・時間予算・実読取り範囲を変更していない。

ただし、S19-5の完了条件には対象コード・fixture・期待ID・出力形式の固定も含まれる。現時点では未コミットのcandidateなので、管理状態は **「V0静的監査通過／最終固定作業待ち」** とする。後述の固定証跡を確認してS19-5を完了扱いとし、正式S19-6の実行は別途開始範囲を確認する。開発時V1の合格を正式S19-6の完了へ読み替えない。

### 210.2 検査コードの監査結果

`V-KEY-1:C2-1`に従来のkey確認を保持し、全8組合せとcontrolsを独立した部分結果にしている。`combine`は最悪の状態を採るため、組合せの失敗が全体passに隠れない。catalogは229 caseのままである。

以下をS207の条件に沿うものとして確認した。

- C2Blockの出力を直接比較し、zero-init fusionでcontextの差が隠れる検査にしていない。参照はfloat64でpacked QKV・head別attention・O射影・残差・LN・GELU／FFNをPolicyの式から組み、実装のblock.forwardを期待値として呼んでいない。
- module有無、state key・shape、named_parameters、parameter数と順序をフラグから独立に導いている。f=FalseでFFNとLN2がなく、共通tokenizer LN・fusionは残る。
- requestedと記録されたフラグ、実moduleと有効構造、実験用hash、初回入口の切替拒否を確認している。rはparameter数だけでなく、rのみを変えた4組の出力差でも確認している。
- 全オンと初回C2-1の完全一致、全オフがidentity／meanではないことを正常・感度対照にしている。数値比較は既存F基準を使い、閾値を緩めていない。

今回の追加は将来用切替の小規模合成検査であり、将来の独立実験の学習成立や性能を保証するものではない。本番の学習計算・初回presetを変更する差分はない。今回の検査追加に新たな阻害事項は確認していない。

### 210.3 実行結果・sourceの確認

V1 `20261108T121609Z`のresults・summary・ログを照合した。

| 項目 | 管理側の確認 |
| --- | --- |
| 全体 | 229件・ID重複なし・全pass。collection_complete、all_required_passともtrue。missing／unknown／problemsなし |
| source | 全行同一の記録。74ファイルすべて現在と一致 |
| 部分結果 | keys、全8組合せ、controlsの10部分すべてpass。各組合せの構造11項目、controlsの5項目がすべてtrue |
| block parameter数 | f1n1＝12,704、f1n0＝12,576、f0n1＝4,288、f0n0＝4,224。rによらず期待と一致 |
| 数値差 | 参照との最大絶対差は約2.24e-8〜6.26e-7で、既定F基準1e-5以内。比較器の項目名はlogitsだが、ここで比較した対象はblock出力 |
| source候補 | 98ファイルすべて現在のhashと一致 |

S209のsource照合ログとV1ログのSHA-256は記載値と一致した。管理側は変更PythonのAST構文確認と`git diff --check`を行い、問題なし。検査scriptの再実行、GPU・実データ読取り・学習は行っていない。

4e-4のS204結果は、今回変更したV1 caseを実行しない開発時結果として保持し、現行sourceとの1件の差を明示した扱いを受け入れる。V2旧結果のsource不一致とH4の留保も維持する。最終固定後の正式検証で対象sourceに対して実行し直すため、固定前に同じ理由だけで開発時検査を繰り返す必要はない。

### 210.4 最終固定へ進む手順

1. 本回答を管理書・静的照合書・残事項計画・監査資料・索引へ同期する。R5-6と(5)を受入済み、V0を「静的監査通過／固定待ち」とする。後続の実機・実結果確認は期限と承認境界を残す。
2. **対象コード・fixture・期待ID・出力形式を、別commitで固定する。** 現行98ファイルのhash一覧と対象revisionを対応付ける。下書き6ファイル・補助検査等の後続独立確認対象も必要な履歴として保存するが、受入だけを理由に98ファイルの集合へ暗黙に追加しない。
3. commit後に、固定revision・候補一覧の全件一致・本体clean状態・固定対象と後続対象の区分を報告する。外部依存は親repositoryのcommitだけでは固定されないため、J-1の外部revision／作業ツリー／import先／native実体の記録を正式段階前に対応付ける。
4. これらの固定証跡を確認してS19-5を完了扱いにし、正式S19-6の開始範囲を確認する。順序は **selftest → A-CMP → 4e-4自己検査 → V1 → 回帰** を維持する。

監査資料の旧run表にある「現在と一致」は、その確認時点を明記するか現行との対応へ更新する。管理書等に残る旧版参照・「判断待ち」は同期時に整理する。これらの文書整理だけでコード検査を再実行する必要はない。

R5-2〜5の記録のみとする扱い、再推論前の必須確認、S19-7／8／11等での後続確認は、期限を明示した引継ぎ事項である。今回の(5)完了によって実施済みになるわけではない。新たな差分や不具合がなければ、区切った静的照合を最初から繰り返す必要もない。

### 210.5 承認境界

**最終固定作業への移行を承認する。今回、管理側ではcommitしていない。** 実験条件の新たな選択がないため、追加のユーザー判断を待たず文書同期・固定準備を進めてよい。commit実施は従来のユーザー側の手順による。

正式S19-6の実行、P1/P2実読取り、実E1〜E4、GPU・正式学習の新たな承認は本回答に含まない。S19-4受入、H4等の既存留保、internal_test封印を維持する。

## 211. §210の同期と最終固定の準備（2026-11-08 JST）

§210を受け、判断の結果を文書へ同期した。**コードは変えていない。** 実行したのは`git status`、`git ls-files`、`sha256sum -c`、`git diff --check`の読取りだけである。commitはしていない（§210.5のとおり管理チャットとユーザーの手順）。

### 211.1 文書の同期

| 文書 | 同期 |
| --- | --- |
| 管理書版143 | 状態を「V0静的監査通過／最終固定作業待ち」とした。S19-5の行に、次の固定の手順と報告の項目を書いた。「V0の残事項」の行を(1)〜(5)すべて受入とし、旧版の参照と「判断待ち」を整理した。後続の確認（S19-7のV2、S19-8のV3、P1/P2・E4の各承認前、launcherの実機GPU、S19-11の実結果と解釈）とR5-2〜5の扱いを期限つきで残した |
| 残事項計画版12 | (1)〜(5)すべて受入と、各受入の範囲 |
| 静的照合版6 | (5)の完了、R5-6の解消 |
| 監査資料版18 | 状態、§0の判断事項、§6の旧run表の列を「確認時点のsourceとの差」に改め、現行source（§209時点）との対応の表を加えた（A-CMP・V1は一致、4e-4は1ファイルの差、`git_state`は一致、回帰はhashなし、V2は不一致）。§8.1の固定の対象、§9の手順2に固定と報告の項目 |
| FILES.md | 計画と静的照合の版 |

### 211.2 固定commitの準備の情報

- **基準：** HEAD `2e47da7c95c468c72d704d64fe52a73644ff714b`。
- **候補一覧：** `docs/stage5/s5-19/stage5_s5_19_v0_source_candidate.sha256`の98件は、`Stage5`で`sha256sum -c`が全件OK。
- **98ファイルの追跡の内訳：** 95件は親リポジトリで追跡されている。**3件（`external/PointNeXt/openpoints/models/backbone/pointnext.py`、`.../models/build.py`、`.../models/segmentation/base_seg.py`）は`external/PointNeXt`配下で、親リポジトリのcommitでは固定されない。** 内容は外部のrevision（監査資料§1.1。openpointsのpointerは` M`で、treeは基準と一致）と`.sha256`のhashで対応付け、J-1の外部revision・作業ツリー・import先・native実体の記録で正式段階の前に確かめる（§210.4の3）。
- **作業ツリー（HEADとの差、`.tmp/`を除く）：**
  - 変更27件：source候補に入るもの20件（`Stage5/`配下）と、文書7件（`FILES.md`、4e-4計画、4e-5計画、管理書、報告書、監査資料、`.sha256`）。
  - 未追跡11件：後続の独立確認の対象（下書き6ファイル：`check_stage5_s5_19_prepare.py`、`.sh`、`check_dummy_s5_19_prepare.py`、`summarize_stage5_s5_19_window_disagreement.py`、`check_dummy_s5_19_window_disagreement.py`、`..._writer.py`）、補助（`s5_19_draft_sources.py`、`check_dummy_s5_19_git_state.py`）、文書3件（並行作業報告、残事項計画、静的照合）。**いずれも98ファイルの集合には入らない。** 履歴として同じcommitに保存してよいが、受入だけを理由に集合へ加えない（§210.4の2）。
- **commitの後に報告する項目（§210.4の3）：** 固定revision、候補一覧の全件一致、本体のclean状態、固定対象（98ファイル）と後続対象の区分。本チャットは、commitの後に依頼があれば、この確認（読取りだけ）を行う。

### 211.3 次の工程

1. 管理チャットによる監査とcommit（§210.5）。
2. commitの後の固定の証跡の確認と、S19-5の完了の判断。
3. 正式S19-6の開始範囲の確認（selftest → A-CMP → 4e-4自己検査 → V1 → 回帰）。開始前にJ-1の外部依存の記録を対応付ける。

正式S19-6の実行、P1/P2の実読取り、実E1〜E4、GPU実行、正式学習は未承認で、実行していない。S19-4の受入、H4の原因未確定の留保、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 212. 固定commitの証跡とJ-1の記録の準備（2026-11-08 JST）

ユーザーが固定commitを行った（`75b794d0a261695127c13ce1cefe1253e400d1bf`、「S5-19: complete V0 static audit and freeze verification sources」、親`2e47da7`、38ファイル）。§210.4の3の項目を読取りだけで確かめた。コードと固定対象のファイルは変えていない。実行したのは`git`の読取り（外部は`--no-optional-locks`）とhashの計算だけである。

### 212.1 固定の証跡

| 項目 | 結果 |
| --- | --- |
| 固定revision | `75b794d0a261695127c13ce1cefe1253e400d1bf` |
| 本体のclean状態 | `git status --porcelain --untracked-files=all`で差なし（`.tmp/`は`.gitignore`の対象） |
| 候補一覧と固定revision | commit内の`.sha256`の98件のうち、**95件はcommit内のblobのSHA-256と一致**（不一致0）。3件（`external/PointNeXt/openpoints/models/backbone/pointnext.py`、`.../build.py`、`.../segmentation/base_seg.py`）は親のcommitの外で、作業ツリーのファイルが`.sha256`と一致 |
| 外部（J-1、このworkspaceの読取り） | PointNeXt `b7ec10fd8b9acdb1c3b18e557f0d3465eb919164`（作業ツリーの差は`openpoints`のpointerと未追跡の`openpoints_failed_submodule/`・`weight/`だけ）。OpenPoints `c237b59d1f6ca65d66bb53abed19434a2aa09eee`、`status`は空。recorded pointer `db31e0d`とHEADのtreeはともに`42834d4120c6bd7ba8d767651cbd83acc92af9d8`。workspaceの`build/`の`pointnet2_batch_cuda…so`は`b5be00ae…293d`（並行作業報告§3.4の観測値と同じ）。**監査資料§1.1と一致。実機の値ではない** |

**固定対象と後続対象：**

| 区分 | 対象 | 扱い |
| --- | --- | --- |
| 固定対象 | 付録の98ファイル（95件はcommit、3件は外部revisionと`.sha256`）、catalog（43 ID・V1 229・V2 122・V3 4、A-CMP 12 ID・67件。catalog SHA-256 `cf1da5ce…0b1a`）、fixture、出力形式 | 正式S19-6以降はこの集合に対して実行し、run内のsource hashで照合する |
| 後続の独立確認（同じcommitに履歴として保存、98ファイルには入れない） | 下書き6ファイル（P1/P2の準備、window不一致の集計とその確認）、`s5_19_draft_sources.py`、`check_dummy_s5_19_git_state.py` | §198・§210の受入の範囲。P1/P2の実読取りとwindow集計の実結果への適用は別の承認 |
| 固定対象の外の依存 | native拡張の実体、`openpoints`の解決先（実機） | J-1の記録で正式段階の前に対応付ける（§212.2） |

### 212.2 J-1の実機記録（実行していない。実データ、GPU、学習を使わない読取り）

並行作業報告§3.4のコマンドに、torchを先に読み込む行と記録の出力を加えた。CUDA拡張の読込みにtorchのlibが必要になるので、学習launcherと同じくtorchを先にimportする。GPUは使わない（`CUDA_VISIBLE_DEVICES=""`）。

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_261108_s212_j1.log
P=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
{ git --no-optional-locks rev-parse HEAD
  git --no-optional-locks status --porcelain --untracked-files=all | grep -v '^?? \.tmp/' | wc -l
  git --no-optional-locks -C external/PointNeXt rev-parse HEAD
  git --no-optional-locks -C external/PointNeXt status --short
  git --no-optional-locks -C external/PointNeXt/openpoints rev-parse HEAD 'HEAD^{tree}'
  git --no-optional-locks -C external/PointNeXt/openpoints status --short
  sha256sum -c ../docs/stage5/s5-19/stage5_s5_19_v0_source_candidate.sha256 | grep -c ': OK$'
  CUDA_VISIBLE_DEVICES="" ${P} - <<'EOF'
import hashlib, sys
sys.path.insert(0, "external/PointNeXt")
import torch, openpoints, pointnet2_batch_cuda as native
print("torch", torch.__version__, torch.__file__)
print("openpoints", openpoints.__file__)
print("native", native.__file__, hashlib.sha256(open(native.__file__, "rb").read()).hexdigest())
EOF
} 2>&1 | tee ${L}
```

期待：HEADが`75b794d…`、本体の差が0、外部のrevisionが§212.1と同じ、候補98件OK。`openpoints`の解決先が`external/PointNeXt/openpoints`配下であること、native拡張のpathとSHA-256は記録の値として提出する（基準の値はないので、正式段階の間に変わらないことの確認に使う）。

### 212.3 S19-6の開始範囲（整理。実行の承認ではない）

| 順 | 段階 | コマンド（開発時と同じlauncher） | 期待 |
| --- | --- | --- | --- |
| 1 | selftest（比較器の自己検査） | 各launcherの冒頭で実行 | exit 0 |
| 2 | A-CMP | `bash checks/dummy/check_dummy_s5_19_acmp.sh` | 67件全pass、75ファイル一致 |
| 3 | 4e-4自己検査 | `bash checks/dummy/check_dummy_s5_19_4e4_selftests.sh` | 388件（261＋127）全pass、93ファイル一致 |
| 4 | V1 | `bash checks/dummy/check_dummy_s5_19_v1.sh` | 229件全pass、74ファイル一致 |
| 5 | 回帰 | `bash checks/dummy/check_dummy_s5_19_regression.sh` | 10件exit 0（runはhashを持たないので、直前の`sha256sum -c`で対応付ける） |

正式の各段階は、固定revisionでcleanな状態から始め、`git_dirty`を受入で確かめる（J-2）。J-1の記録（§212.2）を各段階の前に対応付ける。失敗は報告し、期待値は緩めず、自動で再実行しない。

### 212.4 判断をお願いする点

1. 固定の証跡（§212.1）によるS19-5の完了。
2. J-1の実機記録（§212.2）の実行。
3. 正式S19-6の開始の承認と範囲（§212.3）。

正式S19-6の実行、P1/P2実読取り・実E1〜E4・GPU・正式学習は未承認。S19-4受入、H4の留保、旧結果、internal_test封印を維持する。

## 213. 管理回答：S212の固定証跡確認・S19-5完了とS19-6開始条件（2026-11-08 JST）

### 213.1 固定証跡とS19-5の完了

**S19-5（V0）を完了として受け入れる。** S210の静的監査通過に続き、固定revision `75b794d0a261695127c13ce1cefe1253e400d1bf`（親`2e47da7c95c468c72d704d64fe52a73644ff714b`）を確認した。

管理側でcommit内の候補一覧を取得し、次を独立に照合した。

- 候補一覧98件のうち、親repositoryで追跡する95件は固定commit内のblobのSHA-256と一致。
- 外部3件（OpenPointsの`pointnext.py`、`build.py`、`base_seg.py`）は親commitに含まれず、現在の外部ファイルのhashが一覧と一致。
- 作業ツリーの候補一覧はcommit内の一覧と同一で、対象98ファイルもすべて一致。不一致0件。
- 今回確認時の未コミット変更は管理書・報告書・監査資料・残事項計画の文書4件で、固定sourceの変更はない。

S212.1のcleanは**S212追記前の確認時点の記録**として扱う。今回の作業ツリーは文書更新によりdirtyであり、現在もcleanとは記録しない。これは固定sourceの内容一致を否定しないが、正式段階開始前には以下の文書commitとclean確認が必要である。

外部revision・実import先・native拡張は親commitだけでは固定できない。S212.1のworkspace観測を実機のJ-1確認に代用しない。下書き6ファイル・補助検査の履歴保存と、98ファイルの固定対象集合の区別も維持する。

### 213.2 J-1実機記録への回答

**実データ・GPU演算・学習を使わないJ-1の実機環境確認を承認する。** torch、OpenPoints、native拡張のimport先とhashを取得する読取りに限り、GPU演算・JIT再ビルド・依存の自動修復へ拡張しない。失敗した場合は結果を保持して停止し、環境を変更して自動で再実行しない。

S212.2のコマンドは、実行前に次の点を修正する。

1. **失敗伝達：** 現状のbrace groupと`tee`は、途中のgit／hash／import失敗が最後のpipelineの成功に隠れうる。独立したsubshellまたはscriptで`set -euo pipefail`を使い、外側の`tee`についても実処理側の終了codeを保存・検査する。
2. **証跡の保持：** `git status`を件数だけにせず、完全な出力と成功終了を保存する。`sha256sum -c`も`grep -c`だけにせず全件の結果・終了codeを保存し、98件一致を確認する。`.tmp/`は既にignore対象なので追加の出力除外で失敗を隠さない。
3. **revisionの区別：** 以下の文書commit後はHEADが`75b794d…`から変わる。固定source revisionとして`75b794d…`、実行時revisionとして文書同期後のHEADを両方記録する。HEADの文字列を旧revisionに戻すためのreset等は不要。固定対象が変わらず、候補hashが一致していることを確認する。
4. **実機の対応確認：** Python／torchの所在、外部2 revisionと作業ツリー、OpenPoints解決先、native実体path・hashを確認する。外部の既知のpointer差・未追跡directoryと、新たな差を区別する。想定外のimport先・source差・未説明の外部変更があれば正式検証へ進まない。native hashは初回の実機観測値を記録し、以後の段階と対応付ける。workspaceの値との一致を未検証のまま必須条件にしない。

この修正は実行用コマンドと記録手順の整備であり、固定sourceへの新たな実装要求ではない。管理側は今回J-1のimportコマンドを実行していない。

### 213.3 正式S19-6への回答

**次の開始条件を満たした後の正式S19-6（CPU合成検証）を承認する。** 条件充足時に改めて同じ許可を求める必要はない。ただし条件不成立・解釈を要する差異があれば停止して報告する。

- 本回答とS19-5完了状態を文書へ同期し、文書のみを追加commitする。固定95ファイルの内容・候補一覧を変更しない。
- 実行時revisionと固定source revisionを記録し、本体clean、98件のhash一致を確認する。
- 修正済みJ-1手順が成功し、実機の依存・import先・native実体を確認して各段階の記録に対応付ける。文書だけのcommit差をsource不一致と混同しない。

| 順序 | 承認範囲・期待結果 |
| --- | --- |
| selftest | 既存launcher冒頭の比較器自己検査。正常終了してから本体へ進む |
| A-CMP | 67件全pass、収集完了、source 75件一致 |
| 4e-4自己検査 | input_check 261＋V3 selftest 127＝388件合格、source 93件一致。実V3や実入力読取りではない |
| V1 | 229件全pass、収集完了、source 74件一致。R5-6の部分結果も保持 |
| 回帰 | 10件すべて正常終了。直前のsource照合・実行revision・clean証跡を結果に対応付ける |

順序はselftest → A-CMP → 4e-4自己検査 → V1 → 回帰とする。各段階の終了code・収集状態・必須合格・sourceを確認してから次へ進み、失敗や未定義を成功にまとめない。失敗時に後続を実行せず、run・ログを保存して報告する。自動再実行や期待値の緩和は行わない。過去の開発時runは保持し、新しい正式runを別に記録する。

各段階前にJ-1／J-2を満たすことと、検査中にsourceや環境を変更しないことを維持する。正式結果を受領してS19-6の完了を別途判断する。

### 213.4 ユーザー判断と残る承認境界

**追加のユーザー判断は不要である。** 固定済み仕様のCPU合成確認と実機環境の読取りであり、新たな実験条件の選択ではない。次は文書同期・文書commit、修正済みJ-1の実施と記録、条件充足後の正式S19-6である。管理側では今回commitしていない。

今回の開始承認にGPU検証（V2）、実V3、P1/P2実読取り、実E1〜E4、正式学習は含まない。S19-4受入、H4等の既存留保、再推論前の必須確認、internal_test封印を維持する。

## 214. §213の同期とJ-1の実機記録の手順（2026-11-08 JST）

§213を受け、S19-5の完了と正式S19-6の開始条件を文書へ同期し、§213.2の4点を反映したJ-1の手順を用意した。**変更したのは文書だけで、固定source（95ファイル）と候補一覧は変えていない。** J-1もS19-6も実行していない。

### 214.1 文書の同期

| 文書 | 同期 |
| --- | --- |
| 管理書版145 | 状態とS19-5の行を「完了（§213）」とし、S19-6の行に開始条件（文書commit、clean、98件一致、修正済みJ-1の成功）と承認範囲を書いた |
| 監査資料版20 | 状態を「S19-5完了（§213）」とし、§212.1のcleanが§212追記前の時点の記録であることを明記した |
| 残事項計画版14 | V0の完了 |

§212.1の「clean」は、§212を追記する前の確認時点の記録である。現在の作業ツリーは文書の更新でdirtyで、cleanとは記録しない。

### 214.2 文書commitのお願い

正式段階の開始条件（§213.3）のため、**この節までの文書4件（報告書、管理書、監査資料、残事項計画）のcommitをお願いする。** 固定source revisionは`75b794d0a261695127c13ce1cefe1253e400d1bf`のまま変わらず、commit後のHEADは「実行時revision」として別に記録する。

### 214.3 J-1の実機記録（§213.2の修正を反映。文書commitの後に実行）

| §213.2の修正 | 反映 |
| --- | --- |
| 1 失敗伝達 | 全体を`bash -euo pipefail -c`の1つのprocessで実行し、出力はfileへ直接書く（`tee`のpipelineを使わない）。そのprocessの終了codeを`exit=`として記録する。途中のgit・hash・importの失敗で止まる |
| 2 証跡の保持 | `git status`は完全な出力を保存する（件数だけにしない、`.tmp/`の除外もしない）。`sha256sum -c`は全98行と終了codeを保存する |
| 3 revisionの区別 | 固定source revision（`75b794d0a261695127c13ce1cefe1253e400d1bf`）と実行時revision（HEAD）を両方記録し、固定revisionがHEADの祖先であること、両者の間で`Stage5/`配下に差がないことを出力する |
| 4 実機の対応確認 | Pythonとtorchの所在・版、外部2 revisionと作業ツリー、PointNeXtの記録するpointer、OpenPointsのtree、OpenPointsの解決先、native拡張のpathとSHA-256を出す。native拡張のhashは初回の実機の観測値として記録し、workspaceの値との一致は条件にしない |

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_261108_s214_j1.log
bash -euo pipefail -c '
FIXED=75b794d0a261695127c13ce1cefe1253e400d1bf
P=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
echo "== run revision (HEAD)"; git --no-optional-locks rev-parse HEAD
echo "== fixed source revision"; git --no-optional-locks rev-parse "${FIXED}^{commit}"
echo "== fixed is an ancestor of HEAD"; git --no-optional-locks merge-base --is-ancestor "${FIXED}" HEAD; echo yes
echo "== Stage5 files changed between the fixed revision and HEAD (expected: none)"; git --no-optional-locks diff --name-only "${FIXED}" HEAD -- .; echo "(end)"
echo "== git status, full (expected: empty)"; git --no-optional-locks status --porcelain --untracked-files=all; echo "(end)"
echo "== source candidates"; sha256sum -c ../docs/stage5/s5-19/stage5_s5_19_v0_source_candidate.sha256
echo "== PointNeXt"; git --no-optional-locks -C external/PointNeXt rev-parse HEAD
git --no-optional-locks -C external/PointNeXt ls-tree HEAD openpoints
git --no-optional-locks -C external/PointNeXt status --short; echo "(end)"
echo "== OpenPoints"; git --no-optional-locks -C external/PointNeXt/openpoints rev-parse HEAD "HEAD^{tree}"
git --no-optional-locks -C external/PointNeXt/openpoints status --short; echo "(end)"
echo "== python, torch, openpoints, native"
CUDA_VISIBLE_DEVICES="" "${P}" - <<"EOF"
import hashlib, sys
sys.path.insert(0, "external/PointNeXt")
import torch
import openpoints
import pointnet2_batch_cuda as native
print("python", sys.executable, sys.version.split()[0])
print("torch", torch.__version__, torch.__file__, "cuda_build", torch.version.cuda)
print("openpoints", openpoints.__file__)
print("native", native.__file__, hashlib.sha256(open(native.__file__, "rb").read()).hexdigest())
EOF
echo "== done"
' > "${L}" 2>&1; rc=$?; echo "exit=${rc}" >> "${L}"; tail -n 3 "${L}"
```

GPUの演算、JITの再ビルド、依存の修復は行わない（CUDAは`CUDA_VISIBLE_DEVICES=""`で使わず、torchのimportだけ）。失敗した場合は、ログを保持して止める。環境を変えて自動で再実行しない。

**期待：** `exit=0`。固定revisionがHEADの祖先で、その間の`Stage5/`の差がなく、`git status`が空、候補98件がすべて`OK`。PointNeXt `b7ec10fd…`（作業ツリーの差は既知の`openpoints`のpointerと未追跡の`openpoints_failed_submodule/`・`weight/`だけ）、OpenPoints `c237b59d…`でtreeは`42834d41…`、`status`は空。`openpoints`の解決先が`external/PointNeXt/openpoints`配下。**想定外のimport先、sourceの差、説明のない外部の変更があれば、正式S19-6へ進まない（§213.2の4）。**

### 214.4 次の工程

1. 文書のcommit（ユーザー）。
2. §214.3のJ-1の実行（ユーザー）と、本チャットによる記録の解析。
3. J-1が成功し、開始条件がそろえば、正式S19-6のコマンド（selftest → A-CMP → 4e-4自己検査 → V1 → 回帰。各段階の終了code・収集状態・必須合格・sourceを確かめてから次へ進み、失敗なら後続を実行しない）を提出する。

今回の承認にGPU検証（V2）、実V3、P1/P2の実読取り、実E1〜E4、正式学習は含まない。S19-4の受入、H4の原因未確定の留保、再推論の前の必須確認、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 215. J-1の実機記録の結果（2026-11-08 JST）

§214.3のコマンドを実機で実行した（ユーザー実行）。ログは`.tmp/log_261108_s214_j1.log`（SHA-256 `50a3b935fd7dce92bb9df05d485d336addf2bfe4073cfb15554b4963d4e6b869`）、`exit=0`。本チャットはログを静的に照合した。実データ、GPU演算、学習は使っていない。

### 215.1 結果

| 項目 | 記録 | 判定 |
| --- | --- | --- |
| 実行時revision（HEAD） | `75b794d0a261695127c13ce1cefe1253e400d1bf` | 固定source revisionと同じ。**§214.2の文書commitの前に実行された** |
| 固定revisionとHEADの関係、`Stage5/`の差 | 祖先、差なし | 想定どおり |
| `git status`（完全な出力） | `docs/stage5/s5-19/`の文書4件が` M`（管理書、報告書、監査資料、残事項計画） | **本体cleanの条件を満たさない。** sourceの差ではなく、§213・§214の未commitの文書である |
| source候補 | 98件すべて`OK` | 一致 |
| PointNeXt | `b7ec10fd8b9acdb1c3b18e557f0d3465eb919164`。記録するpointerは`db31e0d94ede35bc672ef06d1b6e4073a9c269d5`。作業ツリーの差は` M openpoints`、`?? openpoints_failed_submodule/`、`?? weight/` | 既知の差だけ（監査資料§1.1） |
| OpenPoints | `c237b59d1f6ca65d66bb53abed19434a2aa09eee`、tree `42834d4120c6bd7ba8d767651cbd83acc92af9d8`、`status`は空 | 一致（pointer `db31e0d`とtreeが同じ） |
| Python | `/home/kodaira/anaconda3/envs/dualtrack311/bin/python` 3.11.15 | 記録 |
| torch | 2.7.1+cu128（CUDA build 12.8）、`…/envs/dualtrack311/lib/python3.11/site-packages/torch/` | 記録 |
| `openpoints`の解決先 | `/mnt/data/3d_projects/models/Stage5/external/PointNeXt/openpoints/__init__.py` | 想定どおり（`external/`のもの） |
| native拡張 | `/home/kodaira/anaconda3/envs/dualtrack311/lib/python3.11/site-packages/pointnet2_batch_cuda.cpython-311-x86_64-linux-gnu.so`、SHA-256 `b5be00ae267632eb2dcad4bf88328056faec6ed449804561e2bc3c3c65ae293d` | **初回の実機の観測値として記録する。** 読込み先はOpenPointsの`build/`ではなく環境のsite-packages。hashはworkspaceの`build/`の`.so`と同じ値だった（一致を条件にはしない、§213.2の4） |

### 215.2 判断

- **J-1の環境の記録としては、想定外のimport先、sourceの差、説明のない外部の変更はない。** 以後の正式段階では、native拡張のpath・hash、torch、OpenPointsの解決先が、この記録から変わっていないことを対応付ける。
- **ただし、開始条件のうち「文書commitの後の本体clean」が満たされていない。** §214.3のコマンドは`git status`の出力を保存するだけで、dirtyのときに止まらなかった。このため**今回の記録だけでは正式S19-6を始めない。** 本記録は保持する。
- 再実行は失敗による自動の再実行ではなく、文書commitの順序に合わせた記録のやり直しである。環境は変えない。

### 215.3 J-1の手順の修正

dirtyのときに止まるよう、`git status`の完全な出力を保存した直後に、空であることの検査を加えた（空でなければ、その時点で終了codeが0以外になる）。その他は§214.3と同じである。

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_261108_s215_j1.log
bash -euo pipefail -c '
FIXED=75b794d0a261695127c13ce1cefe1253e400d1bf
P=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
echo "== run revision (HEAD)"; git --no-optional-locks rev-parse HEAD
echo "== fixed source revision"; git --no-optional-locks rev-parse "${FIXED}^{commit}"
echo "== fixed is an ancestor of HEAD"; git --no-optional-locks merge-base --is-ancestor "${FIXED}" HEAD; echo yes
echo "== Stage5 files changed between the fixed revision and HEAD (expected: none)"; git --no-optional-locks diff --name-only "${FIXED}" HEAD -- .; echo "(end)"
echo "== git status, full (expected: empty)"; STATUS="$(git --no-optional-locks status --porcelain --untracked-files=all)"; printf "%s\n" "${STATUS}"; echo "(end)"
test -z "${STATUS}"; echo "clean: yes"
echo "== source candidates"; sha256sum -c ../docs/stage5/s5-19/stage5_s5_19_v0_source_candidate.sha256
echo "== PointNeXt"; git --no-optional-locks -C external/PointNeXt rev-parse HEAD
git --no-optional-locks -C external/PointNeXt ls-tree HEAD openpoints
git --no-optional-locks -C external/PointNeXt status --short; echo "(end)"
echo "== OpenPoints"; git --no-optional-locks -C external/PointNeXt/openpoints rev-parse HEAD "HEAD^{tree}"
git --no-optional-locks -C external/PointNeXt/openpoints status --short; echo "(end)"
echo "== python, torch, openpoints, native"
CUDA_VISIBLE_DEVICES="" "${P}" - <<"EOF"
import hashlib, sys
sys.path.insert(0, "external/PointNeXt")
import torch
import openpoints
import pointnet2_batch_cuda as native
print("python", sys.executable, sys.version.split()[0])
print("torch", torch.__version__, torch.__file__, "cuda_build", torch.version.cuda)
print("openpoints", openpoints.__file__)
print("native", native.__file__, hashlib.sha256(open(native.__file__, "rb").read()).hexdigest())
EOF
echo "== done"
' > "${L}" 2>&1; rc=$?; echo "exit=${rc}" >> "${L}"; tail -n 3 "${L}"
```

**期待：** 実行時revisionが文書commitの後のHEAD（`75b794d`ではない）、`clean: yes`、98件`OK`、外部とPython・torch・`openpoints`・native拡張が§215.1と同じ、`exit=0`。

### 215.4 次の工程

1. **文書のcommit（ユーザー）：** §213〜§215の追記を含む文書4件（報告書、管理書、監査資料、残事項計画）。
2. **§215.3のJ-1の実行（ユーザー）**と、本チャットによる照合。
3. 開始条件がそろえば、正式S19-6のコマンドを提出する。

GPU検証（V2）、実V3、P1/P2の実読取り、実E1〜E4、正式学習は未承認で、実行していない。S19-4の受入、H4の原因未確定の留保、再推論の前の必須確認、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 216. 修正済みJ-1（§215.3）の実行結果（2026-11-08 JST）

§215.3のコマンドを実機で実行した（ユーザー実行）。ログは`.tmp/log_261108_s215_j1.log`（SHA-256 `722241d3d9d098df63c898186b9d0ae4d3dce1ab3fcc307676b7fc6aa4c56a1f`）、`exit=1`。

### 216.1 結果と判断

| 項目 | 記録 |
| --- | --- |
| 実行時revision（HEAD） | `75b794d0a261695127c13ce1cefe1253e400d1bf`（文書commitの前） |
| 固定revisionとの関係、`Stage5/`の差 | 祖先、差なし |
| `git status`（完全な出力） | 文書4件が` M`（§213〜§215の未commit分） |
| 以降 | `test -z`で停止。source候補、外部、import、native拡張の記録は出力されていない |

- **§215.3で加えたclean検査は設計どおりに働き、dirtyな状態で止まった。** 失敗ではなく、文書commitがまだ行われていないことによる停止である。
- 開始条件は満たされず、**正式S19-6は未開始。** 本記録は保持する（次の実行は別のログ名とし、上書きしない）。

### 216.2 次の手順

1. **文書のcommit（ユーザー）：** §213〜§216の追記を含む文書4件（報告書、管理書、監査資料、残事項計画）。commit後に`git status --porcelain --untracked-files=all`が空であること。
2. **J-1の実行（ユーザー）：** §215.3と同じコマンドで、ログ名だけ`../.tmp/log_261108_s216_j1.log`に変える。

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_261108_s216_j1.log
bash -euo pipefail -c '
FIXED=75b794d0a261695127c13ce1cefe1253e400d1bf
P=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
echo "== run revision (HEAD)"; git --no-optional-locks rev-parse HEAD
echo "== fixed source revision"; git --no-optional-locks rev-parse "${FIXED}^{commit}"
echo "== fixed is an ancestor of HEAD"; git --no-optional-locks merge-base --is-ancestor "${FIXED}" HEAD; echo yes
echo "== Stage5 files changed between the fixed revision and HEAD (expected: none)"; git --no-optional-locks diff --name-only "${FIXED}" HEAD -- .; echo "(end)"
echo "== git status, full (expected: empty)"; STATUS="$(git --no-optional-locks status --porcelain --untracked-files=all)"; printf "%s\n" "${STATUS}"; echo "(end)"
test -z "${STATUS}"; echo "clean: yes"
echo "== source candidates"; sha256sum -c ../docs/stage5/s5-19/stage5_s5_19_v0_source_candidate.sha256
echo "== PointNeXt"; git --no-optional-locks -C external/PointNeXt rev-parse HEAD
git --no-optional-locks -C external/PointNeXt ls-tree HEAD openpoints
git --no-optional-locks -C external/PointNeXt status --short; echo "(end)"
echo "== OpenPoints"; git --no-optional-locks -C external/PointNeXt/openpoints rev-parse HEAD "HEAD^{tree}"
git --no-optional-locks -C external/PointNeXt/openpoints status --short; echo "(end)"
echo "== python, torch, openpoints, native"
CUDA_VISIBLE_DEVICES="" "${P}" - <<"EOF"
import hashlib, sys
sys.path.insert(0, "external/PointNeXt")
import torch
import openpoints
import pointnet2_batch_cuda as native
print("python", sys.executable, sys.version.split()[0])
print("torch", torch.__version__, torch.__file__, "cuda_build", torch.version.cuda)
print("openpoints", openpoints.__file__)
print("native", native.__file__, hashlib.sha256(open(native.__file__, "rb").read()).hexdigest())
EOF
echo "== done"
' > "${L}" 2>&1; rc=$?; echo "exit=${rc}" >> "${L}"; tail -n 3 "${L}"
```

**期待：** §215.3と同じ（HEADが文書commitの後のrevision、`clean: yes`、98件`OK`、外部・Python・torch・`openpoints`・native拡張が§215.1と同じ、`exit=0`）。

GPU検証（V2）、実V3、P1/P2の実読取り、実E1〜E4、正式学習は未承認で、実行していない。S19-4の受入、H4の原因未確定の留保、再推論の前の必須確認、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 217. 文書commitとJ-1の結果、正式S19-6の実行手順（2026-11-08 JST）

ユーザーが文書4件をcommitし、その後に§216.2のJ-1を実行した。本チャットは2つのログを静的に照合した。実データ、GPU演算、学習は使っていない。

### 217.1 文書commit

ログ`.tmp/log_261108_s216_commit.log`（SHA-256 `7285ec69921a19b052cbeef4621de4a25726e4008872d454dc394fdc70188801`）、`exit=0`。

| 項目 | 記録 | 判定 |
| --- | --- | --- |
| commit前のHEAD | `75b794d0a261695127c13ce1cefe1253e400d1bf` | 固定source revision |
| commit前の変更 | 文書4件だけ（完全一致の検査で`yes`） | 想定どおり |
| commit | `f668d3d9030a5dcc50d64bbafac82f9a69fe1f22`（親`75b794d`）、「S5-19: record J-1 environment and clean-check runs (report 213-216)」 | 中身は文書4件だけ |
| 固定revisionからの`Stage5/`の差 | なし | 一致 |
| commit後の`git status` | 空、`clean: yes` | 一致 |

### 217.2 J-1（§216.2）

ログ`.tmp/log_261108_s216_j1.log`（SHA-256 `31f33079788e8c46150b933b405760d271d3b27b206eb294e94ad544cd5b413e`）、`exit=0`。

| 項目 | 記録 | 判定 |
| --- | --- | --- |
| 実行時revision（HEAD） | `f668d3d9030a5dcc50d64bbafac82f9a69fe1f22` | 文書commitの後 |
| 固定revisionとの関係、`Stage5/`の差 | 祖先、差なし | 一致 |
| `git status` | 空、`clean: yes` | 一致 |
| source候補 | 98件すべて`OK` | 一致 |
| PointNeXt | `b7ec10fd…`、pointer `db31e0d…`、差は` M openpoints`、`?? openpoints_failed_submodule/`、`?? weight/` | §215.1と同じ |
| OpenPoints | `c237b59d…`、tree `42834d41…`、`status`は空 | §215.1と同じ |
| Python、torch | 3.11.15、2.7.1+cu128（CUDA build 12.8）、環境のsite-packages | §215.1と同じ |
| `openpoints`の解決先 | `Stage5/external/PointNeXt/openpoints/__init__.py` | §215.1と同じ |
| native拡張 | `…/site-packages/pointnet2_batch_cuda.cpython-311-x86_64-linux-gnu.so`、`b5be00ae…293d` | §215.1と同じ |

**判断：** §213.3の開始条件（文書のみのcommit、実行時revisionと固定source revisionの記録、本体clean、98件一致、修正済みJ-1の成功と記録の対応付け）はすべて満たされた。§215の記録（`exit=0`、dirty）と§216の記録（clean検査で停止、`exit=1`）は保持する。

### 217.3 正式S19-6の手順（§213.3で承認済みの範囲）

本節とその同期（報告書、管理書）は文書の変更なので、**先に文書commit（§217.4の1）を行い、cleanな状態から始める。** 1つのprocessで5段階を順に実行する。各段階の前に、次の4点を確かめる。

- 固定revisionがHEADの祖先であること
- 両者の間で`Stage5/`の差がないこと
- 本体がcleanであること
- 候補98件が一致すること

段階の終了codeが0でなければ、後続を実行しないで止まる。A-CMPとV1は、`summary.json`の収集完了と必須合格も確かめる。自動再実行、期待値の緩和、環境の変更はしない。

| 順 | 段階 | launcher | 期待 |
| --- | --- | --- | --- |
| 1 | selftest | `checks/dummy/check_dummy_s5_19_selftest.sh` | exit 0 |
| 2 | A-CMP | `checks/dummy/check_dummy_s5_19_acmp.sh` | 67件、`collection_complete`と`all_required_pass`が`true`、exit 0 |
| 3 | 4e-4自己検査 | `checks/dummy/check_dummy_s5_19_4e4_selftests.sh` | 388件（261＋127）全pass、exit 0 |
| 4 | V1 | `checks/dummy/check_dummy_s5_19_v1.sh` | 229件、`collection_complete`と`all_required_pass`が`true`、exit 0 |
| 5 | 回帰 | `checks/dummy/check_dummy_s5_19_regression.sh` | 10件すべてexit 0 |

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_261108_s217_s196.log
bash -euo pipefail -c '
FIXED=75b794d0a261695127c13ce1cefe1253e400d1bf
LIST=../docs/stage5/s5-19/stage5_s5_19_v0_source_candidate.sha256
V=../.tmp/s5_19_verify
gate() {
  echo "== gate before $1: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "HEAD $(git --no-optional-locks rev-parse HEAD)"
  git --no-optional-locks merge-base --is-ancestor "${FIXED}" HEAD; echo "fixed is an ancestor: yes"
  test -z "$(git --no-optional-locks diff --name-only "${FIXED}" HEAD -- .)"; echo "Stage5 diff from fixed: none"
  S="$(git --no-optional-locks status --porcelain --untracked-files=all)"; printf "%s\n" "${S}"; test -z "${S}"; echo "clean: yes"
  test "$(sha256sum -c "${LIST}" | grep -c ": OK$")" = 98; echo "candidates: 98 OK"
}
summary() {
  D="$(ls -1d "$1"/*/ | tail -n 1)"; echo "summary ${D}summary.json"
  grep -o "\"\(expected_cases\|received_cases\|collection_complete\|all_required_pass\)\": [a-z0-9]*" "${D}summary.json"
  grep -q "\"collection_complete\": true" "${D}summary.json"
  grep -q "\"all_required_pass\": true" "${D}summary.json"; echo "summary: collected and all required passed"
}
stage() {
  N="$1"; shift
  gate "${N}"
  echo "== stage ${N}: start"
  rc=0; "$@" || rc=$?
  echo "== stage ${N}: exit=${rc}"
  if [ "${rc}" != 0 ]; then echo "STOP: ${N} exit=${rc}; later stages not run"; exit "${rc}"; fi
}
stage selftest bash checks/dummy/check_dummy_s5_19_selftest.sh
stage acmp bash checks/dummy/check_dummy_s5_19_acmp.sh; summary "${V}/acmp_runs"
stage 4e4 bash checks/dummy/check_dummy_s5_19_4e4_selftests.sh
stage v1 bash checks/dummy/check_dummy_s5_19_v1.sh; summary "${V}/v1_runs"
stage regression bash checks/dummy/check_dummy_s5_19_regression.sh
gate end
echo "== all five stages exit 0"
' > "${L}" 2>&1; rc=$?; echo "exit=${rc}" >> "${L}"; tail -n 3 "${L}"
```

**期待：** 5段階すべてexit 0、各gateで`clean: yes`と`candidates: 98 OK`、A-CMPとV1のsummaryで`collected and all required passed`、最後に`== all five stages exit 0`と`exit=0`。

**受領後の照合（本チャット）：** 各runディレクトリ（`.tmp/s5_19_verify/`の`acmp_runs`、`cpu_4e4`、`v1_runs`、`regression_runs`の新しいもの）の記録を読み、次を確かめて報告する。

- 件数、収集、必須合格、`not_passed`
- 各結果行の`sources`が候補一覧（A-CMP 75、4e-4 93、V1 74）の値と一致すること
- 回帰の10件
- 印字されたSHA-256

S19-6の完了は、正式結果の受領後に別途判断する。

### 217.4 次の工程

1. **文書のcommit（ユーザー）：** 報告書と管理書の2件です（本節と同期）。commitの後にcleanであること。
2. **§217.3の実行（ユーザー）**と、本チャットによる照合。

GPU検証（V2）、実V3、P1/P2の実読取り、実E1〜E4、正式学習は未承認で、実行していない。S19-4の受入、H4の原因未確定の留保、再推論の前の必須確認、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 218. 管理回答：S214〜S217・commit確認と正式S19-6手順の監査（2026-11-08 JST）

### 218.1 commitとJ-1の受入

**文書commitと§217.2のJ-1成功記録を受け入れる。S19-5完了、固定source revision `75b794d0a261695127c13ce1cefe1253e400d1bf`、§213の正式CPU検証への条件付き承認を維持する。**

- 監査開始時のHEADは`60ea85ae4af41265c79bd53597b9e5f77d6081d9`、作業ツリーはclean。`f668d3d`と`60ea85a`を確認し、固定revisionからの変更は文書4件のみで、`Stage5/`の変更はない。文書commit後のHEAD変更は固定sourceの変更ではない。
- `.tmp/log_261108_s216_commit.log`と`.tmp/log_261108_s216_j1.log`のSHA-256は§217記載値と一致する。J-1ログの98件の`OK`、clean、祖先関係、Stage5差なし、末尾の`exit=0`を確認した。
- Python 3.11.15／torch 2.7.1+cu128、OpenPoints解決先、外部revision・既知の差、native実体とhash `b5be00ae267632eb2dcad4bf88328056faec6ed449804561e2bc3c3c65ae293d`は記録どおり。これは実機ログの確認であり、管理側でのimport・GPU実行ではない。
- §215のdirty時の記録と§216のclean gateによる停止は履歴として保持する。§216の`exit=1`は意図した停止であり、成功したJ-1として数えない。

正式S19-6の結果は今回提出されていない。§217指定の正式実行ログも監査時点では存在せず、CPU検証完了とは判定しない。

### 218.2 §217.3の実行前修正

**開始条件の確認結果は受け入れるが、掲載コマンドをそのまま実行せず、次の3点を修正する。** 固定済み検査コードの再改修ではなく、外側の実行・照合手順の修正で対応する。

| ID | 監査結果 | 必要な修正 |
| --- | --- | --- |
| S218-R1 | `test "$(sha256sum -c ... \| grep -c ...)" = 98`は件数しか判定せず、置換内の失敗を外側の`test`が隠しうる。全件出力も保存されず、§213.2の要件に戻っていない。`test -z "$(git diff ...)"`にもコマンド失敗と空出力の混同がある | `sha256sum -c`自体の終了codeを検査し、98件の全出力を保存してから件数を確認する。git diff／revision取得も成功終了を独立して検査する。`set -euo pipefail`だけに依存せず、失敗時に後続へ進まない |
| S218-R2 | `ls ... \| tail -n 1`は今回実行したrunの証拠にならない。summaryの2つのbooleanだけでは期待件数・sourceの一致を確認できず、§217ではsource照合を全段階終了後へ回している | launcherが印字する今回のrun directoryを一意に特定し、対応するJSON／JSONLを構造として読む。A-CMP 67件・source 75件、4e-4 261＋127件・source 93件、V1 229件・source 74件、回帰10件を各段階の結果と対応付ける。終了code・収集・必須合格・source一致を確認してから次へ進む。手動で段階ごとに照合する方法でもよく、一括自動化は必須ではない |
| S218-R3 | 現在の`gate()`は親repoと98候補だけを確認し、各段階の実機環境・native実体・外部状態をJ-1記録へ対応付けていない | §217.2を環境基準記録として、各段階前のPython／import先・外部状態・native hashが基準から変わっていないことを確認・記録する。J-1の再記録または同等の差分確認でよい。文書commit後の実行HEADと固定revisionを分け、既知のpointer差等を新規の差と混同しない |

A-CMP／V1の既存launcherには終了codeによる合否判定があり、今回の指摘は過去の合格結果を取り消すものではない。ただし、今回のrunへの対応付けと段階間のsource確認は別に必要である。ログは新しい一意な名前、または上書き拒否で保存する。失敗時はそのrunを保持して停止し、自動再実行しない。

### 218.3 次の作業とユーザー判断

**追加のユーザー判断は不要。** §213のCPU合成検証範囲・期待値を変更する判断ではなく、既承認条件を実行手順へ反映する修正である。

実装チャットは上記3点を手順と管理書へ同期し、本回答を含む文書変更をまとめてcommitする。その後cleanを確認し、J-1／J-2と段階ごとの照合を満たして、selftest → A-CMP → 4e-4自己検査 → V1 → 回帰へ進める。同じ実行許可を再取得する必要はない。固定95ファイル・候補一覧を変更しない限り、今回の文書修正のための再固定や開発時検査のやり直しは不要。

正式結果の受領後にS19-6完了を別途判断する。GPU検証、実V3、P1/P2実読取り、実E1〜E4、正式学習への拡張は承認していない。既存留保とinternal_test封印を維持する。管理側の今回の作業は文書・Git・保存ログの静的確認と本報告書の更新のみで、実機検査やcommitは実行していない。

## 219. §218の修正と正式S19-6の実行計画（2026-11-08 JST）

§218を受け、§217.3の手順（実行していない）を廃止する。§218.2のR1〜R3を、実行と照合の外側の手順として実装した。**固定source（95ファイル）、候補一覧、catalog、閾値、期待値は変えていない。** 新しいファイル2件は`docs/stage5/s5-19/`に置き、`Stage5/`には置かない。このため、固定revisionからの`Stage5/`の差はないまま保たれる。正式S19-6は実行していない。

### 219.1 新しいファイル

| ファイル | 役割 | SHA-256 |
| --- | --- | --- |
| `stage5_s5_19_s19_6_run.sh` | 実行手順。5段階を順に実行し、各段階の前にgate、後に照合を行う。問題があればそこで止まる | `edefaba4e9e6b56c061df3386558670f5ef9edc5a8500962b3ba706e9570cf54` |
| `stage5_s5_19_s19_6_check.py` | 照合。標準libraryだけで、`Stage5`のコードをimportしない。ファイルは変えない。結果をJSONの1行で出し、0か1で終了する | `c93a29223bec59a072c3003c55c1380c595ee1d7a8e6fdac06e41502203f5791` |

どちらも本節のcommitに含める。照合スクリプトは`-I`付きで実行し、作業ディレクトリと環境変数からのimportを受けない。実行手順は、開始時に自身、照合スクリプト、環境基準ログのSHA-256をログに出す。

### 219.2 §218.2のR1〜R3の反映

| ID | 反映 |
| --- | --- |
| R1 | 次の項目をそれぞれ独立に検査し、1つでも失敗すれば止まる（`STOP: gate <段階>: …`）。`set -e`には頼らない。<br>・HEADの取得<br>・祖先関係<br>・`git diff`：成功の検査と、出力をfileへ保存して空であることの検査を分ける<br>・`git status`：同上<br>・`sha256sum -c`：終了codeを検査し、98行の全出力をgateごとに保存する。照合スクリプトの`candidates`で、全行が`: OK`であることと、pathの集合が候補一覧の98件と一致することを確かめる |
| R2 | 照合スクリプトの`stage`が、今回のrunを次の両方で一意に特定する。<br>・段階の直前に保存したrunディレクトリの一覧と比べて、新しいディレクトリがちょうど1つであること<br>・それがlauncherの印字したディレクトリ（`run directory:`、回帰は`record:`）と同じであること<br>そのうえで、JSONとJSONLを構造として読んで照合する（§219.4）。照合を通るまで次の段階へ進まない |
| R3 | 各段階の前と最後のgateで、J-1の環境部分と同じコマンドを再実行して記録する（外部2件のrevision、作業ツリーの差、pointer、tree、Python、torch、`openpoints`の解決先、native拡張のpathとhash）。照合スクリプトの`env`が、基準記録`.tmp/log_261108_s216_j1.log`（§217.2、SHA-256 `31f33079…413e`を検査）の同じ範囲と、行単位で完全に一致することを確かめる。既知のpointerの差と未追跡の2件は基準に含まれるので、新しい差としては扱わない。固定revision（`75b794d`）と実行時HEADは分けて記録する。実行時HEADは開始時の値から変わらないことを各gateで確かめる |

### 219.3 照合スクリプトの静的・合成確認（本チャット）

`py_compile`と`bash -n`に加え、照合スクリプトだけを、workspaceにある開発時のrun（合成の出力、`.tmp/s5_19_verify/`）と既存のJ-1ログに対して実行した。実データ、torch、GPUは使っていない。実行手順の全体（launcher）は実行していない。

| 確認 | 結果 |
| --- | --- |
| `candidates`（このworkspaceの`sha256sum -c`の出力） | ok（98行） |
| `env`：s216のJ-1ログ自身、s214のJ-1ログ | どちらもok（16行一致） |
| `env`：native拡張のhashを1文字変えた記録 | not ok（差分の行を表示） |
| `stage`：A-CMP（`20261108T114603Z`）、V1（`20261108T121609Z`）、回帰（`20261107T140529Z`）、selftest | ok（67件と75 source、229件と74 source、10件、129件） |
| `stage`：4e-4（`20261108T114622Z`） | **not ok**（`s5_19_v1_cases_model.py`のsource hashが候補一覧と違う）。このrunはR5-6の修正の前の開発時runなので、検出は正しい。正式runでは、固定sourceで実行するので一致が必要である |
| `stage`：新しいrunディレクトリがない場合 | not ok（`new_run_directories_0_not_1`） |

開発時のrunへの照合は照合スクリプトの動作確認で、正式の結果ではない。

### 219.4 正式S19-6の実行計画

**範囲：** §213.3で承認されたCPU合成検証だけ。順序はselftest → A-CMP → 4e-4自己検査 → V1 → 回帰。launcherは固定revisionのものを変更せずに使う。

| 順 | 段階 | launcher | 段階後の照合（すべて満たして次へ進む） |
| --- | --- | --- | --- |
| 1 | selftest | `check_dummy_s5_19_selftest.sh` | exit 0。summaryが`pass`、129件すべて`pass`、`failed`、`missing`、`unknown`が空 |
| 2 | A-CMP | `check_dummy_s5_19_acmp.sh` | exit 0。今回のrunの`summary.json`：schema、stage `ACMP`、`run_id`がディレクトリ名と同じ、catalog `cf1da5ce…0b1a`、期待67件と受領67件、`collection_complete`と`all_required_pass`が`true`、`missing`／`duplicated`／`unknown`／`invalid_lines`／`not_passed`／`problems`が空、`pass`が67件。`results.jsonl`の67行がすべて固有の`pass`で、全行のsourceが同じ75件、それぞれ候補一覧のhashと一致。run内の`selftest.jsonl`が129件pass。印字された4ファイルのSHA-256が実ファイルと一致 |
| 3 | 4e-4自己検査 | `check_dummy_s5_19_4e4_selftests.sh` | exit 0。`sources.txt`の93件が候補一覧のhashと一致。`input_check`が261件、`v3_selftest`が127件で、それぞれ全case `pass`、summaryが`pass`、各exit 0。印字されたSHA-256が実ファイルと一致 |
| 4 | V1 | `check_dummy_s5_19_v1.sh` | 2と同じ項目を、stage `V1`、229件、74 sourceで確かめる |
| 5 | 回帰 | `check_dummy_s5_19_regression.sh` | exit 0。10件の名前と順序がlauncherの一覧と同じで、すべてexit 0。summaryの行が`tests 10, failed 0`。印字されたSHA-256が実ファイルと一致。runにsourceの記録はないので、直前と最後のgateの98件一致で対応付ける |

**記録：** 実行手順の出力（ログ）のほか、新しいsessionディレクトリ`.tmp/s5_19_s19_6/<UTC>/`に次の記録を残す。既存のディレクトリは再利用しない。終了時に書込みを禁止し、全ファイルのSHA-256をログに出す。
- gateごとに`stage5_diff.txt`、`status.txt`、`candidates.txt`（98行）、`env.txt`
- 段階ごとに、launcherの出力（`<段階>.log`）と、段階の前のrunディレクトリの一覧（`<段階>.before.txt`）

各launcherのrunディレクトリは`.tmp/s5_19_verify/`配下に、従来どおり作られる。

**停止と失敗の扱い：**
- 最初の問題で`STOP: …`を出し、`exit=1`で止まる。後続の段階は実行しない。
- runとsessionは保持する。自動再実行、期待値の緩和、環境の変更はしない。
- 失敗は、そのまま報告して判断を求める。
- 途中で中断した場合も、作られた記録は保持し、再開は新しいsessionで行う。

**完了の判断：** 本チャットは、受領したログとsession、各runを照合して報告する。S19-6の完了は、管理チャットが正式結果の受領後に判断する。

### 219.5 手順

1. **文書のcommit（ユーザー）：** 5件です。報告書、管理書、`FILES.md`、新しい2件（`stage5_s5_19_s19_6_run.sh`と`stage5_s5_19_s19_6_check.py`）。commitの後にcleanであること。
2. **正式S19-6の実行（ユーザー）：** 次のコマンドで行う。ログは上書きを拒否する。

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_261108_s219_s196.log
if [ -e "${L}" ]; then echo "log exists; refusing to overwrite"; else
  bash ../docs/stage5/s5-19/stage5_s5_19_s19_6_run.sh > "${L}" 2>&1; rc=$?; echo "exit=${rc}" >> "${L}"; tail -n 3 "${L}"
fi
```

**期待：**
- 開始時に印字される2つのファイルのSHA-256が§219.1の値と同じ
- 6つのgate（5段階の前と最後）すべてで`HEAD …, clean, 98 OK, environment as J-1`
- 5段階すべてでexit 0と、照合が`"ok": true`
- 最後に`== all five stages and all gates passed`と`exit=0`

GPU検証（V2）、実V3、P1/P2の実読取り、実E1〜E4、正式学習は未承認で、実行していない。S19-4の受入、H4の原因未確定の留保、再推論の前の必須確認、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 220. 正式S19-6（CPU合成検証）の結果（2026-11-09 JST）

ユーザーが§219.5の手順で文書をcommitし、続けて正式S19-6を実機で実行した。本チャットはログ、session、各runを、静的な読取りと照合スクリプトの再実行で確かめた。実データ、GPU演算、学習は使っていない。**5段階と6つのgateはすべて通過した。** S19-6の完了の判断は、管理チャットにお願いする。

### 220.1 文書commit

ログは`.tmp/log_261108_s219_commit.log`（SHA-256 `b466dbf2ccfb433e97f50c39693a95ba4839c530bc1ce370c0ebd5956cca9f67`）、`exit=0`。

| 項目 | 記録 |
| --- | --- |
| commit | `b98bf322e91de5aa768dd27f84a0898500bb62cb`（親`60ea85a`）。中身は5件だけ（報告書、管理書、`FILES.md`、実行手順、照合スクリプト） |
| 実行手順と照合スクリプトのSHA-256 | `edefaba4…cf54`、`c93a2922…5791`（§219.1と同じ） |
| 固定revisionからの`Stage5/`の差、`git status` | なし、空（`clean: yes`） |

### 220.2 正式S19-6の実行

ログは`.tmp/log_261108_s219_s196.log`（SHA-256 `cf056fcdd7fce806594e32dcfcb32d576c7746c23b24eb40e6cff1f82c2df598`、113行）、`exit=0`。sessionは`.tmp/s5_19_s19_6/20261108T153027Z/`（書込み禁止）。実行は2026-11-08T15:30:27Zから15:34:43Z（UTC）。

- **開始時の記録：**
  - 実行手順、照合スクリプト、環境基準ログ（s216のJ-1）のSHA-256は、§219.1と§217.2の値と同じだった。
  - 固定source revisionは`75b794d…`、実行時revision（HEAD）は`b98bf322…`だった。
- **gate：** 6つのgate（5段階の前と最後）のすべてで、次を満たした。
  - HEADが`b98bf322…`のまま変わらなかった
  - 固定revisionがHEADの祖先で、両者の間に`Stage5/`の差がなかった
  - `git status`が空だった
  - `sha256sum -c`が98行すべて`OK`だった（`candidates.txt`は6つのgateで同じSHA-256 `19806957…a85`）
  - 環境記録がJ-1と16行一致した（`env.txt`は6つで同じSHA-256 `d4cb6776…45a`）

| 順 | 段階 | run | 終了code | 照合の結果 |
| --- | --- | --- | --- | --- |
| 1 | selftest | （runディレクトリなし。`selftest.log`） | 0 | 129件すべて`pass`、summaryが`pass` |
| 2 | A-CMP | `acmp_runs/20261108T153030Z` | 0 | 期待67件と受領67件、`collection_complete`と`all_required_pass`が`true`、`pass`が67件で他の状態は0件、catalog `cf1da5ce…`、source 75件が候補一覧と一致、run内のselftestは129件pass |
| 3 | 4e-4自己検査 | `cpu_4e4/20261108T153050Z` | 0 | `input_check`が261件、`v3_selftest`が127件、すべて`pass`。`sources.txt`の93件が候補一覧と一致 |
| 4 | V1 | `v1_runs/20261108T153247Z` | 0 | 期待229件と受領229件、`collection_complete`と`all_required_pass`が`true`、`pass`が229件で他の状態は0件、catalog `cf1da5ce…`、source 74件が候補一覧と一致、run内のselftestは129件pass |
| 5 | 回帰 | `regression_runs/20261108T153402Z` | 0 | 10件の名前と順序が一覧と同じで、すべてexit 0。summaryの行は`tests 10, failed 0` |

各段階のrunは、段階の前の一覧になかったただ1つの新しいディレクトリで、launcherの印字と一致した。

| run | ファイル | SHA-256 |
| --- | --- | --- |
| A-CMP | `summary.json` | `9eb1659f06f71f37a9c9b20fa045f783033835a7718a9f053653f08db0956dfd` |
| A-CMP | `results.jsonl` | `3d0c7d685fc3e47a8f498c124fb02a08aa464240521e73d1e69685725a245968` |
| 4e-4 | `sources.txt` | `673aacae19755ca68114aff5a158d9f24858d68bca84b348ee8995c2238ae7bb` |
| 4e-4 | `input_check.jsonl` | `7be40ea6993c99b1a92c82e4e45da719b3967a2be63d2c67ef5b3a862a607613` |
| 4e-4 | `v3_selftest.jsonl` | `81324bb0da344da7a9ed2c9d735c4cce182c49e0e64b2dc691100245587318e1` |
| V1 | `summary.json` | `016a332d3049d57a1fe4c936664b9e6c732ef3f59afe45e99098679cf419950d` |
| V1 | `results.jsonl` | `efe9868af51d8589ad33b77950d73ed98313d2741cdfd42b92c0866a0b674df5` |
| 回帰 | `regression.jsonl` | `272336c61f36336283ffdfcb4285c22b1a1c6f8055457030a3eeff7f33b12bb3` |

ほかのファイル（各runの`selftest.jsonl`、`invocations.jsonl`、stderr、sessionの34ファイル）のSHA-256は、ログにある値のとおりである。

### 220.3 本チャットの独立の照合

| 確認 | 結果 |
| --- | --- |
| ログに印字されたrunとsessionのSHA-256（48ファイル） | `sha256sum -c`ですべて実ファイルと一致 |
| 照合スクリプトの再実行（同じ入力。5段階の`stage`、6つのgateの`candidates`と`env`） | すべて`"ok": true` |
| `summary.json`（A-CMP、V1）の直接の読取り | §220.2のとおり |
| 4e-4のstderr | 外部の`openpoints/models/layers/group.py`の`torch.cuda.amp.custom_fwd`のFutureWarningと、`infer windows`の進捗表示だけ。エラーや例外はない |

### 220.4 判断をお願いする点

1. **正式S19-6（CPU合成検証）の完了の判断：** 結果は§220.2のとおり。V1必須229件、A-CMP 67件、4e-4自己検査388件、回帰10件がすべて合格で、固定source（`75b794d`の95件と外部3件）、候補一覧、環境（J-1）に対応付いている。
2. 完了とする場合の次の工程：S19-7以降。GPU検証（V2）、実V3、P1/P2の実読取り、実E1〜E4、正式学習は、いずれも別の承認が必要である。

開発時のrunは正式結果に数えず、履歴として残す。GPU検証（V2）、実V3、P1/P2の実読取り、実E1〜E4、正式学習は未承認で、実行していない。S19-4の受入、H4の原因未確定の留保、再推論の前の必須確認、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 221. 管理回答：S219・S220監査と正式S19-6受入（2026-11-09 JST）

### 221.1 結論と判断事項への回答

**S220.4-1：正式S19-6（CPU合成検証）を受け入れ、完了とする。** S213の受入条件を満たす。開発時runの流用ではなく、S220の新しい正式runを根拠とする。固定source revisionは`75b794d0a261695127c13ce1cefe1253e400d1bf`、正式実行revisionは`b98bf322e91de5aa768dd27f84a0898500bb62cb`である。

**S220.4-2：次はS19-7（V2）の実行計画作成・事前確認へ進む。** この回答はGPU実行の承認ではない。現行固定sourceに対する対象case、コマンド、J-1／J-2、必要資源・上限、停止条件、出力先、合否・未定義時の扱いをまとめて提出する。M-1・最大規模L・K=2・全9条件と有効メモリ余裕10%以上という既存条件、正式採用済みの比較仕様を対応付け、過去の診断runやH4等の留保を正式V2の成立と混同しない。

### 221.2 照合した証跡

| 対象 | 管理側の確認結果 |
| --- | --- |
| commit | HEAD `b98bf32`はS219記載の5ファイルのみ。固定revisionから`Stage5/`の差なし。現在の未commit変更は報告書・管理書であり、実行当時のcleanと区別する |
| ログ | commitログのhash `b466dbf2…9f67`、正式実行ログのhash `cf056fcd…f598`はS220と一致。正式ログは5段階のexit 0、最後のexit 0を記録 |
| hash | 正式ログに掲載された51件を実ファイルから再計算して全一致。内訳はrun・sessionの48件と、実行手順・照合スクリプト・J-1基準ログの3件 |
| gate | 6回すべて、保存されたgit status・Stage5差分が空、候補98件のpath集合と全OKが一致。環境16行はJ-1基準記録と一致し、実行HEADは不変 |
| selftest | 保存ログの129件とsummaryがpass |
| A-CMP | `20261108T153030Z`：67件の固有ID、全pass、収集完了・必須合格。各行のsource 75件が候補一覧と一致 |
| 4e-4自己検査 | `20261108T153050Z`：261＋127＝388件の固有caseとsummaryがpass。source 93件が候補一覧と一致。実V3の実行結果ではない |
| V1 | `20261108T153247Z`：229件の固有ID、全pass、収集完了・必須合格。各行のsource 74件が候補一覧と一致 |
| 回帰 | `20261108T153402Z`：10件すべてexit 0、summaryも10件・failed 0 |

管理側では実行手順と照合コードを静的に読み、保存JSON／JSONL・ログの読取りとhash再計算を行った。検査本体、torch import、GPU、private読取り、学習は再実行していない。

### 221.3 S218指摘の扱いと手順の適用範囲

S218-R1〜R3は、今回の正式結果の受入に必要な範囲で解消した。hash本体の終了codeと全出力、前後のdirectory集合とlauncher印字によるrun特定、段階後の件数・source照合、各gateの環境比較が実装され、保存証跡とも整合する。旧S217.3の手順は廃止のままとする。

補足として、`env_record()`内部の個々のコマンドには終了codeの即時伝達がなく、現状は環境出力の基準との完全一致検査でも異常を検出する構成である。また、sessionの書込み禁止は成功経路末尾のみで、`chmod`失敗も終了を妨げない。したがってS219.4の「終了時に書込みを禁止」は、異常終了を含む保証とは読まない。今回の成功記録・hash整合を覆す問題ではなく、再実行や再固定は不要。将来この外側手順を別段階へ転用する場合は、各コマンドの終了codeと終了時の保存処理を明示してから用いる。

### 221.4 同期・commit・ユーザー判断

報告書・管理書にS19-6完了と次の計画作成範囲を同期し、2ファイルを文書commitする。S219の実行手順・照合コード・FILES.mdは既に`b98bf32`へcommit済みであり、今回の追加対象には含めない。管理側ではcommitを実行していない。

**今回の受入とS19-7計画作成に追加のユーザー判断は不要。** GPU実行は計画確認後の別承認とし、GPU時間・資源上限等で新たな選択が必要なら、その時点で具体的な案を示す。実V3、P1/P2実読取り、実E1〜E4、正式学習も未承認のままとする。S19-4受入、S19-5完了、H4の原因未確定、旧15 inconclusive・旧S3のW2不成立・D案全体の未成立、再推論前の必須確認、internal_test封印を維持する。

## 222. S19-7（V2、GPU合成検証）の実行計画と事前確認（2026-11-09 JST）

§221.1に基づき、S19-7の実行計画と事前確認をまとめた。**計画と手順の提出のみで、GPUは使っていない。V2は実行していない。** 固定source（95ファイル）、候補一覧、catalog、閾値、期待値、比較仕様は変えていない。新しいファイル2件は、S19-6と同じく`docs/stage5/s5-19/`に置き、`Stage5/`には置かない。本チャットが行ったのは次だけである。
- 文書、コード、保存済みの記録の静的な読取り
- 新しい照合スクリプトを、保存済みの記録に対して実行すること
- `py_compile`と`bash -n`

### 222.1 対象と既存条件との対応

| 項目 | 内容 | 根拠 |
| --- | --- | --- |
| 対象 | V2の19 ID、122件（matrix §4のV2の行。V-INIT-4、V-ADP-1〜5、V-GRAD-1〜5、V-VID-1・3・4、V-SR-2、V-INF-1・3、V-CAP-1・2） | catalog `cf1da5ce…0b1a` |
| IDごとの件数 | V-ADP-4、V-GRAD-4、V-VID-1、V-VID-4、V-SR-2、V-CAP-1、V-CAP-2が各9件<br>V-INIT-4、V-ADP-2、V-GRAD-1、V-GRAD-2、V-VID-3、V-INF-3が各8件<br>V-ADP-3が4件、V-ADP-5とV-GRAD-3が各2件、V-ADP-1、V-GRAD-5、V-INF-1が各1件 | 開発時run `20261105T141026Z`の記録と一致することを照合スクリプトで確認 |
| 前段 | 比較器の自己検査129件、G記録の自己検査276件、V1 gate | launcherの順序（§153.4と同じ） |
| V1 gate | 正式V1 run `20261108T153247Z`（S19-6、§221で受入）。`summary.json`のSHA-256は`016a332d…950d`。gateの9 checksと`sources_unchanged_now`（74件） | 開発時のV1 runは使わない |
| G | 93 target（U0-R、U0-P、FIX 9件、41条件のRとP）。論理passは1,214（固定予算）。比較規則は採用済みの統合仕様（版6、J1〜J8）のG-RとG-P、H1。W2とH4はJ4のとおり合否に使わず、管理側の確認事項とする | 統合仕様、§155 |
| M-1、最大規模L、K=2、全9条件 | V-CAP-1が全9条件（C0、C1-1〜4、C2-1〜4）で、`checkpoint=M-1`、最大L（K=2、30 window）の容量を測る | matrix（V-CAP-1の行、§4のV2の行） |
| 有効メモリ余裕10%以上 | V-CAP-1の`C`で、`margin_effective ≥ m_safe`かつ`m_safe = 0.10 × total_bytes`であること。照合スクリプトでも全9条件を再確認する | matrix §4のV2の行（`margin_effective ≥ M_safe`）、`s5_19_verify_common.py`の`M_SAFE_FRACTION = 0.10` |
| V-CAP-2 | 記録のみ（9件、`record_only`）。合成Lの時間で、実データの時間ではない | matrix（V-CAP-2の行） |
| source | V2の記録は82件（V1の74件とV2のharness 8件）。82件すべてが候補一覧に含まれる（本チャットで確認） | 監査資料（V2：63→82） |

### 222.2 事前確認（本チャット、静的）

| 確認 | 結果 |
| --- | --- |
| 開発時のV2 run `20261105T141026Z`（§154、§155で受入） | 当時のsourceは61件。そのうち16件が現行の候補一覧と違う（`check_dummy_s5_19_v2.py`、`s5_19_v2_fixtures.py`、`s5_19_verify_common.py`、`train_stage5_s5_19.py`など）。selftestも128件で、現行は129件。**このrunは、S19-4e-3の受入の証拠として残すが、S19-7の結果には数えない**（§157.4、監査資料のV2の行） |
| V2 harness 8件 | すべて候補一覧に1件ずつある（`check_dummy_s5_19_v2.py`・`.sh`、`s5_19_v2_fixtures.py`、`s5_19_v2_cases_model.py`、`s5_19_v2_cases_run.py`、`s5_19_v2_g_path.py`、`s5_19_v2_reference_backward.py`、`check_dummy_s5_19_v2_g_selftest.py`） |
| 正式V1 run | 照合スクリプトの`v1`で`ok`（hash、run_id、`all_required_pass`）。開発時のV1 run `20261108T121609Z`を与えると`not ok` |
| 照合スクリプトの`stage`（開発時のV2 runに対して実行） | 出た問題は旧sourceによるものだけだった（source 61件で、82件でない・hashの違い、selftest 128件、V1 gateが正式V1でない）。summary、G evidence（41条件pass、H1 41 met、論理pass 1,214、U0とFIX）、IDごとの件数、runtime（`cuda:0`、実PointNeXt-S、RTX 5090）、G記録93件、invocation、V-CAP-1（9条件。実効余裕26〜28 GB、`m_safe` 3.37 GB）の項目は構造として一致した |
| `gpu`（GPUの事前記録） | §154の事前記録（compute processなし）で`ok`。compute processが1つある合成の記録では`not ok` |
| `candidates`、`env` | S19-6のgate記録（`gate_end`）で`ok` |

実行手順の全体は、GPUとlauncherを使うので、本チャットでは実行していない（`bash -n`だけ）。

### 222.3 実行手順と照合スクリプト

| ファイル | 役割 | SHA-256 |
| --- | --- | --- |
| `stage5_s5_19_s19_7_run.sh` | V2を1回だけ実行する手順。前後のgate、GPUの事前確認と実行中の記録、時間上限、今回のrunの照合を行う | `c81457e4c898f9a09fbf9b5ec80df95a41d19cf64937c3d5e134180ccac57916` |
| `stage5_s5_19_s19_7_check.py` | V2の照合。標準libraryだけで、GPUを使わない。候補一覧と環境の照合は、S19-6の照合スクリプト（変更しない。`c93a2922…5791`）をpathで読み込んで使う | `6731af52bffdd5fae6fc8fa68bd3142b19eedc27e88252b2fb3dff2bbc600e88` |

**順序：**
1. **gate**：S19-6と同じ項目に、正式V1の`summary.json`が変わっていないことの確認を加える。
2. **GPUの事前記録**：期待する装置（RTX 5090、32607 MiB）で、compute processがないこと。満たさなければ開始しない。
3. **実行中の記録**：60秒ごとに、GPUの使用量とcompute processを`gpu_samples.txt`に記録する。合否には使わない。
4. **V2 launcher**：変更せずに実行する（`CONFIRM_S5_19_V2=1`、`S5_19_V1_SUMMARY`は正式V1）。時間上限は3時間。
5. **今回のrunの照合**（§222.5）
6. **最後のgate**と、GPUの事後記録

**§221.3の補足の反映：**
- 環境記録の各コマンドの終了codeを、それぞれ検査する。
- 正常・停止・中断のどの終了でも、`trap`で次を行う。
  - 実行中の記録を止める
  - sessionを読取り専用にする（失敗すれば`WARNING`を出す）
  - sessionの全ファイルのSHA-256を出す
- S19-6の実行手順と照合スクリプトは、S19-6の証跡として変更しない。

### 222.4 資源と上限

| 項目 | 計画 |
| --- | --- |
| GPU | RTX 5090（32607 MiB）を専有する。開始時にcompute processがあれば開始しない。実行中の他processは記録する（§154.9の留保を一部補う。自動の停止には使わない） |
| 時間 | 前回の開発時runは約83分だった（G測定 約7分、V-CAP-1 約50分、V-CAP-2 約25分。§154.2）。上限は**3時間**（約2倍）とし、`timeout`で止める（5分後に強制終了） |
| メモリ | V-CAP-1が全9条件で`margin_effective ≥ m_safe`（10%）を判定する。前回のピークは4.30〜9.02 GBだった |
| 回数 | **1回。** 自動再実行はしない |
| ディスク | 記録はrunとsessionの小さなファイルだけ。作業ファイルはlauncherが削除する |

### 222.5 照合の項目（今回のrunに限る）

- **今回のrunの特定**：段階の前の一覧になかったただ1つの新しいディレクトリで、launcherが印字したもの。9ファイルがそろい、印字されたSHA-256が実ファイルと一致する。
- **前段**：
  - 自己検査が129件すべてpass。
  - G自己検査が276件すべてpass。
  - `v1_gate.json`が次をすべて満たす：status pass、`v1_run_id`が`20261108T153247Z`、9 checksがすべてtrue、`changed_sources`が空、記録sourceが74件。
- **summary**：
  - schema、stage `V2`、`run_id`、catalogが期待どおり。
  - 期待122件と受領122件、`collection_complete`と`all_required_pass`が`true`。
  - `missing`、`duplicated`、`unknown`、`invalid_lines`、`not_passed`、`problems`が空。
  - `pass`が122件で、`record_only`がV-CAP-2の9件。
- **G evidence**：
  - `ok`がtrue、`problem_count`が0。G記録とinvocationのhashが実ファイルと一致する。
  - 41条件がpass、H1が41件met。
  - 論理passは数えた値と固定予算がともに1,214。
  - 停止なし、必須負例の未実行0、U0-RとU0-Pがmet、FIX 9件がcompleted。
- **結果行**：
  - 122件が固有で、すべてpass。IDごとの件数が§222.1と同じ。
  - runtimeが1種類で、`cuda:0`、RTX 5090、実PointNeXt-S（FX-STUBなし）。
  - sourceは全行で同じ82件で、候補一覧のhashと一致する。invocation 19件がexit 0で、行範囲が連続する。
- **G記録**：93 targetが固有で、すべて`completed`かつ`valid`。sourceは結果行と同じ。invocation 93件がexit 0で連続する。
- **V-CAP-1**：§222.1のとおり。実効余裕、`m_safe`、ピークを条件ごとに出力する。
- **`review_required`**（H4、`b_tol_margin`、`not_measured`、`w2_undefined`）：件数を出力する。照合の`ok`には影響させず、別に報告する。

### 222.6 結果の扱い

| 結果 | 扱い |
| --- | --- |
| launcherがexit 0、照合が`ok`、両方のgateが通過 | 結果を提出する。受入は管理チャットが判断する（`all_required_pass=true`は受入ではない） |
| H4がある | §155の判断（J4：合否に使わない、原因未確定の留保）のとおり、全行を経路・単位・比で報告する。前回（54行、22条件、比の最大3.77）と比べる。前回の値は新しい閾値ではない |
| `b_tol_margin`、`not_measured`、`w2_undefined`が空でない | 該当を報告し、判断を求める。読み替えない |
| launcherがexit 4（fail、error、inconclusive、needs_reviewのどれか） | 止まる。照合の記録は残し、該当caseと理由を報告する。期待値・閾値は変えず、再実行しない |
| launcherがexit 2（収集の不完全、G記録の不整合、前段の失敗） | 同上。前段が失敗した場合、G測定は開始されず、全caseが`not_run`になる |
| 時間上限に達した | 未完了として止める。runとsessionは残す。延長も再実行もしない |
| gate、GPUの事前確認、照合の失敗 | その時点で止まり、記録を残す |
| 中断（Ctrl-Cなど） | sessionの保存処理を行って止まる。再開は新しいsessionで、改めて承認を得る |

旧run（初回V2の15 inconclusive、開発時V2）、旧S3のW2不成立、D案全体の未成立は、今回の結果で読み替えない。

### 222.7 出力先

- **session**：`.tmp/s5_19_s19_7/<UTC>/`（読取り専用にする）。次を含む。
  - gateごとの`stage5_diff.txt`、`status.txt`、`candidates.txt`、`env.txt`
  - `gpu_before.txt`、`gpu_samples.txt`、`gpu_after.txt`
  - `v2.before.txt`、`v2.log`
- **run**：`.tmp/s5_19_verify/v2_runs/<UTC>/`（launcherの9ファイル）。
- **ログ**：`.tmp/log_<yymmdd>_s222_v2.log`（実行日。既存のファイルがあれば上書きしない）。

### 222.8 判断をお願いする点

1. 本計画（§222.1〜§222.7）と、実行手順・照合スクリプト（§222.3）。
2. **時間上限の3時間**：前回の約2倍。短くすると、合成L・全9条件のV-CAPの途中で止まるおそれがある。長くすると、GPUを専有する時間が延びる。
3. **GPU実行の承認**（§221.1の別承認）：上の手順で、V2を1回。

### 222.9 承認の後の手順（未実行）

1. **文書のcommit（ユーザー）：** 報告書、管理書、`FILES.md`、新しい2件。commitの後にcleanであること。
2. **GPUを専有した状態で実行（ユーザー）：**

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_$(date +%y%m%d)_s222_v2.log
if [ -e "${L}" ]; then echo "log exists; refusing to overwrite"; else
  bash ../docs/stage5/s5-19/stage5_s5_19_s19_7_run.sh > "${L}" 2>&1; rc=$?; echo "exit=${rc}" >> "${L}"; tail -n 3 "${L}"
fi
```

ログ名の日付は実行日（`yymmdd`）になる。

GPU検証は本節では承認されておらず、実行していない。実V3、P1/P2の実読取り、実E1〜E4、正式学習も未承認である。S19-4の受入、S19-5とS19-6の完了、H4の原因未確定の留保、再推論の前の必須確認、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 223. 管理回答：S222のS19-7計画・実行手順の監査（2026-11-09 JST）

### 223.1 結論とS222.8への回答

1. **計画の対象・比較方針は妥当。ただし外側手順・照合コードには下記R1〜R3の修正が必要で、現状のまま実行は承認しない。** V2の19 ID・122件、Gの93 target・41条件・1,214論理pass、正式V1 `20261108T153247Z`の使用、旧runを正式結果に含めない方針は既存仕様と整合する。V-CAP-1はM-1、K=2（各15 windowの2動画、計30 window）、全9条件、有効メモリ余裕10%以上。V-CAP-2は記録のみで、実データの速度や本番trainer全体の成立と混同しない。H4／W2を合否へ戻さず、要確認一覧を受入時に別途確認する方針も維持する。
2. **時間予算はV2 launcher本体3時間を推奨する。** 前回約83分に対して余裕があり、条件・閾値を弱めず全対象を測る計画として妥当。ただし`timeout --kill-after=5m 3h`なので強制終了まで最大3時間5分となり、前後のgate・保存時間は別である。「GPU専有時間が厳密に3時間以内」という保証ではない。この予算で1回実行することについてユーザー判断をお願いする。
3. **GPU実行承認は保留する。** R1〜R3の修正・静的再監査、必要なCPU合成確認、上記時間予算のユーザー了承を揃え、文書・外側手順をcommitしてcleanを確認した後に、V2を1回実行する承認を判断する。今回の監査依頼をGPU実行の依頼とは解釈しない。

### 223.2 実行前の修正事項

| ID | 確認した問題 | 修正内容・確認方法 |
| --- | --- | --- |
| S223-R1 | 外側のJ-1は固定変数`P`のPythonを調べるが、既存V2 launcherは継承した`PYTHON`、`STAGE5_DIR`を優先する。`CONDA_PREFIX`も継承値からCUDA／library pathを組み立てる。別環境変数が残っている場合、gateと実際の検証の環境が分かれうる | 呼出し時に`PYTHON`と`STAGE5_DIR`をgateと同じ値へ明示的に束縛する。`CONDA_PREFIX`も検証済みの環境と対応する値を使用するか、不一致なら開始前に拒否する。CUDA可視device等の実行に関わる継承設定を記録し、GPU事前確認と実行deviceの対応を明記する。固定launcher自体の改修は不要。別のPYTHON等を与えても意図した環境へ固定されるか、GPU起動前に拒否されることをCPUのダミーコマンドで確認する |
| S223-R2 | `timeout ... bash ...`をforegroundで待機している間の親shellへのTERM／HUPは、trapの実行が待機後まで遅延しうる。`finish()`はsamplerだけを停止し、V2の子孫processを明示的に停止・回収していない。「中断のどの終了でも止めて保存」というS222の契約を十分に実装していない | 自分が開始したV2 process群を識別・管理し、中断時にその群へ終了要求、猶予後の強制終了、waitによる回収を行ってからsessionを保存する。外部の無関係なGPU processは停止しない。samplerも子のsleepを含む終了を整理する。CPUのダミー親子processでTERM／HUP・timeoutを模擬し、子孫が残らず後続が実行されないことを確認する。GPU検査のための再実行で確認しない |
| S223-R3 | `_contiguous()`は行境界と最終行数を確認するが、S222.5に記載されたinvocation 19件／93件を検査せず、label／targetと結果行の対応も確かめない。空範囲・逆向き範囲も個別には拒否していない。またV-CAP-1の9件は件数だけで、C0＋C1/C2各4条件の集合との一致を外側では確認しない | invocation件数、期待label／target集合と順序、整数で非空・単調な行範囲、対象結果ID／targetとの対応を検査する。V-CAP-1の条件集合を正確に照合する。既存固定summaryの検査があることは認めるが、外側の照合が独立に確認するとした契約も満たす。invocation欠落・余分な空行範囲・target入替・CAP条件置換を保存出力のコピーまたは合成fixtureで検出する確認を追加する |

修正対象は今回追加した外側2ファイルとその文書であり、固定source・catalog・比較閾値の変更を求めない。必要な合成確認は実装チャット／ユーザー側で行い、今回のGPU実行承認に先行して報告する。3点が解消すれば本題のV2へ進むための再確認を行い、診断範囲を拡大しない。

### 223.3 補足・監査の範囲

- `gpu_samples.txt`は参考記録で、60秒間隔では他processの不在を連続的には証明できない。他processや採取失敗があれば受入報告へ明記し、資源測定の解釈を管理側で確認する。自動的に合否へ混ぜないという計画は維持する。
- timeout／中断では既存launcherの正常終了時cleanupへ到達せず、run配下の作業ファイルが残りうる。S222.4の「小さなファイルだけ」「作業ファイルは削除する」は正常終了時の説明とし、異常時には保存し、読取り専用化・残存容量・終了codeを報告する。削除や再実行は自動で行わない。
- 外側手順・照合コードのhashはS222.3と一致した。`bash -n`とPython AST構文確認は通過。既存V2 launcher、容量測定コード、fixture、G統合仕様も静的に照合した。管理側ではGPU・torch import・検証本体・合成テストの実行は行っていない。
- S19-6の受入とS19-5の固定は維持する。今回の外側手順の修正により正式CPU検証をやり直す必要はない。実V3、P1/P2実読取り、実E1〜E4、正式学習は未承認。H4等の既存留保とinternal_test封印は継続する。

## 224. §223の修正（S19-7の外側手順のR1〜R3）（2026-11-09 JST）

§223.2のR1〜R3を、S19-7の外側の手順と照合スクリプトに反映した。§223.3の補足も合わせて反映した。**固定source、候補一覧、catalog、閾値、期待値、比較仕様、V2 launcherは変えていない。** 変更と追加をしたファイルは`docs/stage5/s5-19/`だけである。GPU、V2、合成の確認はどれも実行していない。

本チャットでの確認は、`bash -n`、`py_compile`、照合スクリプトの定数と保存済みの記録との静的な照合だけである。合成の確認（R1とR2はダミーのprocess、R3は保存runの複製の改変）は、作業環境の規則（ローカルでは構文確認だけ）に従い、実機で実行するスクリプトとして用意した（§224.4）。

§219.3と§222.2の照合スクリプトの動作確認は、この規則に反してworkspaceで実行していた。対象は保存済みの記録で、GPU、torch、実データは使っていない。今後は、合成の確認を実機で行う。

### 224.1 ファイル

| ファイル | 状態 | SHA-256 |
| --- | --- | --- |
| `stage5_s5_19_s19_7_run.sh` | 修正（R1、R2、§223.3） | `451cf1f3d7b576d8dd4cad25ee85a0c0a24eb4f3b5658eb599d2813aed535931` |
| `stage5_s5_19_s19_7_lib.sh` | 新規。実行手順の関数（R1の環境、R2のprocess群）。実行手順と確認スクリプトの両方が読み込む | `1d20ab2ee9d3e88e4a003557e9491cbf51fa6422f103faa5fefbd85206c847e5` |
| `stage5_s5_19_s19_7_check.py` | 修正（R3、R1の記録の確認） | `b85c09cd761165acb9efb6e87f7318d46a0ea99f53423a8a44c71eb494674b3d` |
| `stage5_s5_19_s19_7_lib_test.sh` | 新規。R1とR2の確認（CPU、ダミーのprocessだけ） | `4c35a4afd60b93a3049671a4b9d0385b2b6a8195d58f1333c067fe65f50a918d` |
| `stage5_s5_19_s19_7_check_test.py` | 新規。R3の確認（保存runの複製を改変） | `b343e3553be9caa1831fcb72fb41bf5058254cc637f75bbde099bf9988b35aeb` |

§222.3のhash（`c81457e4…`、`6731af52…`）は廃止する。

### 224.2 R1〜R3の反映

| ID | 反映 |
| --- | --- |
| R1 | J-1の環境照合のPythonとV2 launcherを、**同じ1つの環境**（`s7_child_env`）で実行する。<br>・`env -i`で受け継いだ値を捨て、`PYTHON`、`STAGE5_DIR`、`CONDA_PREFIX`をgateと同じ値に固定する。`CONDA_PREFIX`は`P`の環境から求める<br>・受け継いだ`CONDA_PREFIX`が別の環境を指していれば、開始前に拒否する<br>・ほかに渡すのは`PATH`、`HOME`、`USER`、`LOGNAME`、`LANG`、`LC_ALL`、`TERM`、`TMPDIR`だけ。`PYTHONPATH`、`LD_PRELOAD`、`CUDA_VISIBLE_DEVICES`、`CUBLAS_WORKSPACE_CONFIG`などは渡らない<br>・`CUDA_HOME`、`TORCH_CUDA_ARCH_LIST`、`LD_LIBRARY_PATH`は、launcherが従来どおりに組み立てる<br>・受け継いだ値（`PYTHON`、`CUDA_VISIBLE_DEVICES`、`LD_LIBRARY_PATH`など20項目）は`inherited_env.txt`、実際に渡した環境は`child_env.txt`に記録する<br>・`CUDA_VISIBLE_DEVICES`を設定しないので、launcherが使う`cuda:0`は、GPUの事前確認で1台だけと確かめた装置になる。照合スクリプトは、結果行の`runtime.cuda_visible_devices`が未設定であることも確かめる |
| R2 | V2 launcherを、`setsid`で専用のsessionとprocess群で開始する（process群のIDはlauncherのPID）。時間上限は、別のprocess群のwatchdogが通知する。<br>・**時間上限、または実行手順へのTERM、HUP、INT**で、process群の全体にTERMを送り、60秒後にKILLを送り、waitで回収する。残りの数を記録し、そのあと停止する。後続の照合、gate、`exit 0`には進まない<br>・launcherが正常に終わっても同じ群のprocessが残っていれば、止めて報告する<br>・GPU使用の記録（sampler）も専用のprocess群で動かし、その中の`sleep`や`nvidia-smi`ごと止める<br>・無関係なGPUのprocessは止めない<br>・`EXIT`の`trap`で、必要ならlauncherの群を止めてから、samplerを止め、sessionを読取り専用にし、hashを出す |
| R3 | 照合スクリプトがinvocationを独立に検査する。<br>・件数が19件と93件であること<br>・labelとtargetの集合と順序が期待と同じであること。19 IDはcatalogの順、93 targetは`s5_19_v2_g_path.TARGETS`の構成（U0、FIX 9件、条件ごとのRとP）<br>・行範囲が整数で、空でなく、連続して全行を覆うこと<br>・exit 0であること<br>・範囲内の結果行が、そのlabelの`verification_id`と`expected_ids`に一致すること（件数もIDごとの期待どおり）。G記録は、範囲内の1行がそのtargetであること<br>・G記録の並びが期待の順序であること<br>・V-CAP-1は、件数ではなく条件の集合（C0、C1-1〜4、C2-1〜4）と一致すること<br>定数（19 IDの順序、93 targetの順序、IDごとの件数の合計122）は、保存済みの開発時run `20261105T141026Z`の記録と一致することを静的に確かめた。`s5_19_v2_g_path.py`は、その当時から候補一覧の値と変わっていない |

### 224.3 §223.3の反映と時間予算

- **`gpu_samples.txt`**：参考の記録とし、合否には使わない。報告のときに、他のprocessや採取の失敗があれば明記する。
- **異常終了の後の状態**：時間上限、中断、停止でlauncherの後始末に届かなかった場合、終了時に今回のrunディレクトリの容量と、`work/`が残っているかを出力する。§222.4の「作業ファイルは削除する」は、正常終了のときの説明に改める。異常のときは削除も再実行もせず、読取り専用にした状態、容量、終了codeを報告する。
- **時間予算**（§223.1-2）：上限の3時間（10800秒）は**launcher本体**に対するもの。上限に達すると、TERMから最大60秒の猶予でKILLになる。前後のgate、GPUの記録、保存の時間はこれとは別にかかる。したがって、GPUを専有する時間が厳密に3時間以内になる保証ではない。前回は約83分だった。

### 224.4 実機での合成確認（GPUを使わない）

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_$(date +%y%m%d)_s224_s19_7_checks.log
if [ -e "${L}" ]; then echo "log exists; refusing to overwrite"; else
  { echo "== tool hashes"; sha256sum ../docs/stage5/s5-19/stage5_s5_19_s19_7_*
    echo "== lib test (R1, R2; CPU, dummy processes)"; bash ../docs/stage5/s5-19/stage5_s5_19_s19_7_lib_test.sh; echo "lib_test exit=$?"
    echo "== check test (R3; altered copies of the saved V2 run)"
    /home/kodaira/anaconda3/envs/dualtrack311/bin/python -I ../docs/stage5/s5-19/stage5_s5_19_s19_7_check_test.py; echo "check_test exit=$?"
  } > "${L}" 2>&1; tail -n 4 "${L}"
fi
```

| 確認 | case |
| --- | --- |
| lib test（R1、R2） | 12件。<br>・**R1**：誤った`PYTHON`、`STAGE5_DIR`、`PYTHONPATH`、`CUDA_VISIBLE_DEVICES`、`LD_PRELOAD`、`CUBLAS_WORKSPACE_CONFIG`がchildに届かない。別の`CONDA_PREFIX`を拒否し、同じ値は受け入れる。受け継いだ値を記録する<br>・**R2**：exit 0と4がそのまま伝わる。時間上限で孫processまで群全体が止まる。watchdogが残らない。TERMを無視するprocessもKILLで止まる。実行手順と同じ形のdriverへのTERMとHUPで群が止まり（`rc 130`、残り0）、waitの後の行が実行されない。正常終了の後に残ったprocessを止めて報告する |
| check test（R3） | 14件。<br>・基準（複製のまま）：出る問題が旧sourceによるものだけ<br>・invocationの欠落、余分な空範囲（件数と範囲）、逆向きの範囲、整数でない範囲、labelの入替え（順序と行の対応）<br>・G invocationのtargetの入替え（順序と記録の対応）、G記録の入替え<br>・V-CAP-1の条件の置換<br>・`cuda_visible_devices`が設定されている<br>・GPUにcompute processがある |

どちらも一時ディレクトリだけに書き、終了時に削除する。保存済みのrunは変更しない（check testは、複製の前に基準runの`summary.json`のhashが§154.1と同じであることを確かめる）。

### 224.5 次の手順

1. **文書と外側手順のcommit（ユーザー）**：報告書、管理書、`FILES.md`、S19-7の5件。
2. **§224.4の合成確認（ユーザー、実機、GPUなし）**と、本チャットによる照合と報告。
3. 管理チャットによる静的な再監査と、**GPU実行の承認の判断**。時間予算（launcher本体3時間）についてのユーザーの了承も、ここで必要である（§223.1-2）。
4. 承認の後、§222.9のコマンドでV2を1回実行する（GPUを専有、cleanを確認してから）。

GPU検証（V2）は未承認で、実行していない。実V3、P1/P2の実読取り、実E1〜E4、正式学習も未承認である。S19-4の受入、S19-5とS19-6の完了、H4の原因未確定の留保、再推論の前の必須確認、旧15 inconclusive、旧S3のW2不成立、D案全体の未成立、internal_testの封印を維持する。

## 225. commitと合成確認（§224.4）の結果、`s7_start`の修正（2026-11-09 JST）

ユーザーが§224の8件をcommitし、続けて実機で合成確認（GPUなし）を実行した。本チャットはログを静的に照合した。**check test（R3）は14件すべてpass。lib test（R1、R2）は12件中2件がFAILで、原因は関数`s7_start`の不具合である。** これを修正した。GPU、V2、実データは使っていない。

### 225.1 commit

ログは`.tmp/log_261109_s224_commit.log`（SHA-256 `95a4566d3295da8a4aa53ca399e754787cbd403b77cd455ea9f35a91c5e34d7d`）、`exit=0`。

- commitは`37bf804`（親`699941c`）。中身は予定の8件だけだった。
- 5ファイルのSHA-256は§224.1と同じだった。
- 固定revisionからの`Stage5/`の差はなく、`clean: yes`だった。

### 225.2 合成確認

ログは`.tmp/log_261109_s224_s19_7_checks.log`（SHA-256 `8bc253b6d9e66ad5b45aecb694faa319becefa9af670edb9d091d5913ad215d4`）。冒頭のtoolのhashは§224.1と同じだった。

| 確認 | 結果 |
| --- | --- |
| check test（R3） | **14件すべてpass**、exit 0。<br>・基準（複製のまま）：出た問題は旧sourceによるものだけ<br>・invocation：欠落（`count_18_not_19`）、余分な空範囲（`count_20_not_19`と`line_range_96_96`）、逆向きの範囲（`line_range_21_17`）、整数でない範囲、labelの入替え（順序と`rows_do_not_belong`）を検出した<br>・G：invocationのtargetの入替え（順序と`record_does_not_belong`）、G記録の入替えを検出した<br>・V-CAP-1の条件の置換、`cuda_visible_devices`の設定、GPUのcompute processも検出した |
| lib test（R1、R2） | **12件中2件がFAIL**、exit 1。<br>・R1の4件はpass<br>・R2では、時間上限での群全体の停止、watchdogの消滅、TERMを無視するprocessのKILL、driverへのTERMとHUP（群を止めて`rc 130`、残り0、後続を実行しない）はpass<br>・**FAIL**：`exit_code_4_passed_through`（rc=0）と`leftover_after_a_normal_exit_is_stopped_and_reported`（rc=124） |
| 雑音 | `LD_PRELOAD=/wrong.so`による`ld.so`のERROR表示が4行あった。R1のcaseで、test自身のsubshellのコマンドに効いたもの。childに渡らないことは、同じcaseのpassで確かめられている |

### 225.3 FAILの原因

**`s7_start`に不具合があった。** 開始の直後に終わるcommandでは、`ps`で調べる前にbashがprocessを回収していることがある。このとき`s7_start`は失敗を返した。testは`s7_start … && s7_wait …`と書いていたので、`s7_wait`が実行されず、前のcaseの`S7_RC`が残った。
- `exit 4`のcase：初期値の0が残った。
- leftoverのcase：直前のcaseの124が残った。
- **`exit_code_0_passed_through`のpassも、初期値の0が一致しただけで、有効な確認ではない。**

実行手順では、launcherがすぐに終わった場合（たとえば前提の拒否でexit 2）に、「開始できない」として止まるところだった。GPUを使う段階より前の停止なので、誤った合格にはならない。ただし、終了codeを正しく報告できない。

leftoverのcaseでは`s7_wait`が動かなかったため、**ダミーの`sleep 6017`（コマンド名`s7test_orphan_<PID>`、専用のsession）が実機に残っているおそれがある。** 約100分で自然に終わる。GPUもファイルも使わない。

### 225.4 修正

| ファイル | 修正 |
| --- | --- |
| `stage5_s5_19_s19_7_lib.sh` | `s7_start`は、processがすでに終わって`ps`にない場合を「開始済み」とする。終了codeは`s7_wait`が返す。process群がまだ切り替わっていない間（forkの直後、setsidの前）は、0.1秒ごとに最大5秒待つ。それでも別の群で動いている場合だけ失敗とする |
| `stage5_s5_19_s19_7_run.sh` | 上の失敗のときは、そのprocessにTERMを送ってから止まる |
| `stage5_s5_19_s19_7_lib_test.sh` | ・各caseの前に`S7_RC`などを無効な値（999）にし、前のcaseの値で合格しないようにした<br>・`s7_start`の失敗を、それだけで独立のFAILとして数える<br>・終了時に、testのダミー（`s7test_`、`sleep 6017`）を必ず止める<br>・`LD_PRELOAD`は空の値で確かめ、`ld.so`の表示を出さない |

| ファイル | SHA-256（修正後） |
| --- | --- |
| `stage5_s5_19_s19_7_run.sh` | `ee56dd10281e9b15f6b6a70be37d2c9913ebb333edc8dbd1495554caaf7437e8` |
| `stage5_s5_19_s19_7_lib.sh` | `811e0a4e6f32f3ce2a4295d65cce9b6f66062a6e3c6c5df39d52b29b029e9e6d` |
| `stage5_s5_19_s19_7_lib_test.sh` | `cbb631584a31086a6a784e2d3821ab67bf2a903e0cd1b99726fa2b3f2914900f` |
| `stage5_s5_19_s19_7_check.py`、`_check_test.py` | 変更なし（§224.1と同じ） |

本チャットの確認は`bash -n`だけである。

### 225.5 次の手順

1. **残ったダミーの確認と停止（ユーザー、実機）**：`pgrep -af "s7test_|sleep 6017"`で確かめ、あれば`pkill -f "s7test_orphan_"`で止める。
2. **commit（ユーザー）**：報告書、管理書、修正した3件。
3. **lib testの再実行（ユーザー、実機、GPUなし）**：§225.6のコマンドで行う。今回の結果はそのまま保持する。今回の再実行は、修正の確認のためで、結果を理由とする再実行ではない。
4. 本チャットの照合の後、管理チャットの再監査とGPU実行の承認の判断。時間予算の了承もここで行う。

### 225.6 lib testの再実行

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_$(date +%y%m%d)_s225_lib_test.log
if [ -e "${L}" ]; then echo "log exists; refusing to overwrite"; else
  { echo "== leftover dummies before (expected: none)"; pgrep -af "s7test_|sleep 6017"; echo "(end)"
    echo "== tool hashes"; sha256sum ../docs/stage5/s5-19/stage5_s5_19_s19_7_*
    echo "== lib test (R1, R2; CPU, dummy processes)"; bash ../docs/stage5/s5-19/stage5_s5_19_s19_7_lib_test.sh; echo "lib_test exit=$?"
    echo "== leftover dummies after (expected: none)"; pgrep -af "s7test_|sleep 6017"; echo "(end)"
  } > "${L}" 2>&1; tail -n 4 "${L}"
fi
```

**期待：** 前後でダミーが残っていない。12件すべてpassで、`s7_start`の失敗はない。`lib_test exit=0`。

GPU検証（V2）は未承認で、実行していない。実V3、P1/P2の実読取り、実E1〜E4、正式学習も未承認である。既存の留保とinternal_testの封印を維持する。

## 226. lib testの再実行の結果と、GPU実行の判断の依頼（2026-11-09 JST）

ユーザーが§225の5件をcommitし、§225.6のlib testを実機で再実行した（GPUなし）。本チャットはログを静的に照合した。**12件すべてpassし、実行の前後でダミーは残っていなかった。§223のR1〜R3の合成確認は、check test（§225.2、14件）と合わせてすべてpassした。**

### 226.1 commitとlib test

| 項目 | 記録 |
| --- | --- |
| commit | `.tmp/log_261109_s225_commit.log`（SHA-256 `d82a38b1f822cf8c2510e379b3dd4f014c29119a7bfcff7a25862b947edf8627`）、`exit=0`。commitは`8f51fd7`（親`37bf804`）。5ファイルのhashは§225.4と同じ。固定revisionからの`Stage5/`の差はなく、`clean: yes` |
| lib testのログ | `.tmp/log_261109_s225_lib_test.log`（SHA-256 `39668e32a91126acb4474f9dccab89a037dd734dcc5f2004b0531aa937dd3752`）。冒頭のtoolのhashは§225.4（照合スクリプトの2件は§224.1）と同じ |
| 実行の前と後のダミー | どちらもなし（`pgrep`が空） |
| 結果 | **12件すべてpass**、`s7_start`の失敗なし、`lib_test exit=0`。<br>・R1の4件<br>・R2の8件：exit 0と4がそのまま伝わる、時間上限での群全体の停止、watchdogの消滅、TERMを無視するprocessのKILL、driverへのTERMとHUP、正常終了の後に残ったprocessの停止と報告 |

### 226.2 観察（合否に影響しない）

ログに`setsid bash -c 'sleep "$1"; kill -USR1 "$2"' s7_watchdog …`の「強制終了」が3行ある。正常終了した3つのcase（exit 0、exit 4、正常終了の後の残り）で出ている。
- **何が起きたか：** launcherが先に終わったので、`s7_wait`が時間上限のwatchdogを止めた（`s7_stop`、猶予1秒）。このとき、TERMで1秒以内に止まらず、KILLに切り替わったことを示している。bashのjobの通知である。
- **原因：** 調べていない（ローカルで試験は実行しない規則による）。
- **影響：** watchdogは止まって回収された。そのことを`r2:watchdog_gone`のpassと、実行後のダミーがないことで確かめた。watchdogは`sleep`と`kill -USR1`だけのprocessで、GPUもファイルも使わない。
- **本番での見え方：** V2が上限の前に終われば、同じ行がsessionの記録ではなく実行ログに1行出る。

この行は異常の表示ではない。変更の要否は、管理側の判断に委ねる。

### 226.3 判断をお願いする点

1. **§223のR1〜R3の解消**（§224と§225の修正、合成確認26件のpass）と、外側の手順（§222.9のコマンド、§225.4のhash）の静的な再監査。
2. **時間予算の了承（ユーザー）**：上限はV2 launcher本体の3時間（10800秒）。上限に達すると、TERMから60秒の猶予でKILLになる。前後のgate、GPUの記録、保存の時間はこれとは別にかかる（§224.3）。
3. **GPU実行の承認**：§222.9のコマンドで、V2を1回。cleanな状態から始める。

承認の前に、本節の文書2件（報告書、管理書）のcommitが必要である。GPU検証（V2）は未承認で、実行していない。実V3、P1/P2の実読取り、実E1〜E4、正式学習も未承認である。既存の留保とinternal_testの封印を維持する。

## 227. 管理回答：S224〜S226再監査・合成確認受入とV2実行条件（2026-11-09 JST）

### 227.1 再監査結果・S226.3-1への回答

**S223-R1〜R3の修正と合成確認を受け入れる。今回の対象範囲に、GPU実行を妨げる未解消の必須修正は認めない。** 正式V2の合格・S19-7の完了はまだ判断していない。

| 対象 | 確認結果 |
| --- | --- |
| commit・固定境界 | `37bf804`と`8f51fd7`を確認。固定revision `75b794d`から`Stage5/`の差なし。外側手順の修正であり、固定source・catalog・閾値・比較仕様の変更はない |
| 証跡のhash | S225・S226記載のcommitログ2件と合成確認ログ2件のhashを再計算し、全一致。現行5ファイルのhashもS225再実行ログ掲載値と一致 |
| R1 | `env -i`と共有の`S7_ENV`でPython・Stage5・Conda環境を束縛。別Condaの拒否、継承設定の排除・記録を確認。R1の4件がpass |
| R2 | 専用process群、非同期起動とwait、signalによる中断、watchdog、群へのTERM／KILL、残存確認を静的に確認。修正後の終了code 0／4、時間上限、TERM無視、driverへのTERM／HUP、正常終了後の残存停止等8件がpass。短命processを起動失敗と混同した不具合の修正と、test初期値999による前caseの値の流用防止を確認 |
| R3 | invocation 19／93件の順序・整数で非空の行範囲・結果との対応、G target順序、V-CAP-1の9条件集合の検査を確認。変更されていないcheckerの合成確認14件がpass |

合計26件は、**S225.2のchecker 14件とS226.1の修正後lib 12件**である。初回libの2 FAILと、初回exit 0 caseが有効な確認でなかった事実を保持し、初回結果を合格へ書き換えない。再実行前後の`pgrep`出力が空であったことも保存ログで確認した。

管理側の今回の実行は、保存ログ・コードの読取り、hash再計算、shell 3件の`bash -n`、Python 2件のAST構文確認のみ。CPU合成検査・torch import・GPU・private読取り・学習は再実行していない。

### 227.2 S226.2のwatchdog通知と記録上の補足

watchdog停止時の「強制終了」3行は、コード上のTERM後KILLによる終了と整合する。**今回のlib検査失敗やV2の失敗を意味するものとは扱わず、通知だけを理由に追加診断や再実行を要求しない。** ただしTERMだけで終了しなかった理由は未確定であり、一般に無害な通知と断定しない。

`r2:watchdog_gone`は時間上限caseの後の確認で、再実行ログ末尾の`pgrep`は`s7test_`／`sleep 6017`を対象にしており、全caseのwatchdog不在を直接測定した証拠ではない。正常終了caseのwatchdog回収は`s7_stop`と`wait`の静的確認で補っている。この証拠の範囲で受入とし、実V2でも終了code・残存process・通知を合わせて報告する。

次の点は運用・記述上の補足として同期する。今回のGPU実行に向けた検査本体の再改修は要求しない。

- 実行手順が読取り専用化するのはsessionである。異常終了時のV2 run／`work/`は容量と状態を表示するが、外側で一律に読取り専用化していない。S224.3の説明は実際の保護状態に合わせ、失敗時は残存物を変更・削除せず報告する。
- lib testの終了処理は`pkill -f s7test_`／`sleep 6017`という広い一致を使う。今回のログは前後に該当dummyなしで、GPU本体の実行手順はこのtestを呼ばないため今回のV2を妨げない。今後testを再利用する際は、自分のrunに属するPID／PGIDへcleanup対象を限定する。GPU本体では既存の専用process群だけを停止する方式を維持する。

### 227.3 時間予算・GPU実行判断（S226.3-2・3）

**本節の初回回答時は、次の予算でGPUを専有しV2を1回実行することへのユーザー了承待ちだった。§227.4で了承済みとなった。** 合成確認の実施ではなく、明示的なユーザー承認を根拠とする。

- V2 launcher本体の上限は3時間（10800秒）。
- 上限到達時はTERM、60秒の猶予後にKILL。S223時点の最大5分猶予から改訂されている。
- KILL後の残存確認・回収、前後のgate、GPU記録、保存処理は別途かかる。厳密なGPU専有時間3時間以内を保証するものではない。
- 1回だけとし、失敗・中断・時間超過時の自動再実行、延長、閾値変更は行わない。

**管理側は、上記予算へのユーザー了承と以下の条件を満たした後の正式V2 1回を条件付きで承認する。** 予算の了承は§227.4で確認済み。以下の開始条件を満たせば、同じ承認を再取得する必要はない。

1. 本回答と必要な記述補足を管理書・報告書へ同期し、文書をcommitしてcleanにする。実行手順・checkerはS225.4の版を使う。コードを変更した場合は変更範囲を再確認する。
2. §222.9のコマンドから、修正済み外側手順で実行する。正式V1 `20261108T153247Z`、固定source `75b794d`、98件一致、J-1／J-2、単一の期待GPU・開始時compute processなしを確認し、不成立なら停止する。
3. 新しいsession・run・ログを保持する。途中の他processや採取失敗、異常終了時の残存process・容量・保護状態は報告する。
4. 結果は122件の収集・必須合格、G証跡、全9条件の容量・10%余裕、source・環境・終了codeを照合し、H4等の`review_required`の全内容も提出する。機械判定passだけで受入済みとしない。

S19-7完了は正式結果受領後に別途判断する。S19-4受入、S19-5・S19-6完了、H4等の既存留保、旧診断結果、再推論前の必須確認、internal_test封印を維持する。実V3、P1/P2実読取り、実E1〜E4、正式学習は今回の条件付き承認に含まない。

### 227.4 ユーザーによるGPU実行承認（2026-11-09 JST追記）

ユーザーから「GPU実行を承認します：S227に追記してください」との明示的な回答を受領した。**§227.3の時間予算（V2 launcher本体3時間、上限到達時TERM・60秒猶予後KILL、回収・前後処理は別）と、正式V2を1回実行することへの了承を確認した。** 時間予算に関する判断待ちは解消した。

文書同期・commit、clean、§227.3の既定gateとGPU専有条件を満たした後、§222.9のコマンドで実行してよい。追加の承認取得は不要。失敗・中断・時間超過時の自動再実行・延長・閾値変更は認めず、記録を保持して報告する。

本追記は承認の記録であり、GPU実行・S19-7完了を記録するものではない。管理側ではGPU実行もcommitも行っていない。実V3、P1/P2実読取り、実E1〜E4、正式学習は引き続き未承認とし、既存留保とinternal_test封印を維持する。

## 228. §227の同期と正式V2の実行手順（2026-11-09 JST）

§227を受け、文書を同期した。**コード（実行手順、関数、照合スクリプト）は変更していない。** 使うのは§225.4の版である。GPUの実行はまだしていない。

### 228.1 記述の補足（§227.2）

- **§224.3の訂正**：実行手順が読取り専用にするのはsessionだけである。異常終了の後のV2 runディレクトリと`work/`は、容量と状態（`work/`が残っているか、`ls -l`）を表示する。ただし、外側の手順では読取り専用にしない。launcherが正常に終われば、run内の記録ファイルはlauncher自身が読取り専用にする。失敗のときは、残ったものを変更も削除もせず、その保護の状態を報告する。
- **§226.2の証拠の範囲**：`r2:watchdog_gone`は、時間上限のcaseの後の確認である。実行後の`pgrep`は、`s7test_`と`sleep 6017`だけを対象にしている。したがって、正常終了したcaseのwatchdogの回収を直接測った証拠ではなく、`s7_stop`と`wait`の静的な確認で補っている。TERMだけで止まらなかった理由は未確定である。
- **lib testの後片付け**：lib testの終了時の処理は、`pkill -f`で名前の広い一致を使っている。今後このtestを使うときは、そのrunのPIDとPGIDに対象を限定する（今回のV2の実行手順はこのtestを呼ばない）。

### 228.2 実行の条件（§227.3）

- 本節を含む文書2件をcommitし、cleanにしてから実行する。
- §222.9のコマンドで、1回だけ実行する。
- 開始条件：正式V1 `20261108T153247Z`、固定source `75b794d`、98件の一致、J-1とJ-2、期待どおりのGPUが1台、開始時にcompute processがない。満たさなければ、実行手順がその時点で止まる。
- 時間予算：launcher本体で3時間。失敗、中断、時間超過のいずれでも、自動の再実行、延長、閾値の変更はしない。

### 228.3 提出する内容（実行後）

- 122件の収集と必須合格
- G evidence
- 全9条件の容量と10%の余裕
- sourceと環境、終了code
- `review_required`の全内容（H4など）
- 実行中の他のprocess、記録の採取の失敗
- 異常終了した場合は、残ったprocess、容量、保護の状態

S19-7の完了は、正式結果の受領の後に管理チャットが判断する。実V3、P1/P2の実読取り、実E1〜E4、正式学習は未承認で、既存の留保とinternal_testの封印を維持する。

## 229. 正式V2（S19-7）の実行結果（2026-11-09 JST）

ユーザーが§228の文書2件をcommitし、§222.9のコマンド（§225.4のhash照合つき）で正式V2を1回実行した。本チャットは、ログと保存された記録を静的に照合した。**gateは開始と終了の両方で通過した。122件をすべて収集し、すべてpassした。G evidenceはすべて成立し、V-CAP-1は全9条件で10%の余裕を満たした。終了codeは0である。** `review_required`はH4が45行で、ほかの項目は0行である（§229.4）。異常終了、中断、時間超過、自動の再実行はなかった。本節はS19-7の完了を宣言するものではない。

### 229.1 commitと実行の記録

| 項目 | 記録 |
| --- | --- |
| commit | `.tmp/log_261109_s228_commit.log`（SHA-256 `c742bd0b2fd4e38166afd23f01c596da31bff539007b71e97fb1817cfaa40aa3`）、`exit=0`。commitは`0068c52`（親`8f51fd7`）で、中身は文書2件だけ。固定revisionからの`Stage5/`の差はなく、`clean: yes` |
| 実行ログ | `.tmp/log_261109_s222_v2.log`（SHA-256 `c1ba26f7e68d1bcab2a732dc72c389d0fdd9b40cd3eeef24352218811f2d8f1d`）、74行、`exit=0`。最後の行は`== V2 run, its check and both gates passed` |
| session | `.tmp/s5_19_s19_7/20261109T015724Z`（読取り専用）。launcherのログ`v2.log`のSHA-256は`0e6d8d51cd7cae8c76e59794c565cc3998c59272718c8305bca790ded4be1296` |
| V2 run | `.tmp/s5_19_verify/v2_runs/20261109T015726Z`。11,760 KiB。`work/`は削除済み。9ファイルはlauncherが読取り専用にしている（ディレクトリ自体は書込み可）。`summary.json`のSHA-256は`295b39621065b0ad04953a04588c3544f40dcb3421c40943503b2f89230ff619`。実行の前のrunは2件（`20261025T122124Z`、`20261105T141026Z`）で、新しいrunはこの1件だけ |
| 時間 | launcher本体は01:57:25〜03:20:06 UTC（約83分）。上限は3時間。launcherの群に残ったprocessは0 |
| 外側のtool | 実行の前に§225.4のhashと一致（run、lib、照合スクリプト）。ログの冒頭でも同じhashが出ている |

### 229.2 gateと環境

| 項目 | 結果 |
| --- | --- |
| 開始時のgate | HEAD `0068c52`、clean、候補98件が一致、環境はJ-1と一致（16行）、正式V1 `20261108T153247Z`（summary `016a332d…950d`）は変わっていない |
| 終了時のgate | 開始時と同じ結果。`gate_v2/`と`gate_end/`の候補と環境の記録は、hashが同じ |
| 受け継いだ環境 | 設定されていたのは`CONDA_PREFIX`（`dualtrack311`、Pの環境と同じ）と`LD_LIBRARY_PATH`だけ。`PYTHONPATH`、`LD_PRELOAD`、`CUDA_VISIBLE_DEVICES`などは未設定。拒否の記録（`child_env_refused.txt`）は空 |
| childに渡した環境 | `CONDA_PREFIX`、`HOME`、`LANG`、`LOGNAME`、`PATH`、`PYTHON`、`STAGE5_DIR`、`TERM`、`USER`だけ |
| GPU（開始前） | RTX 5090が1台（32607 MiB、使用408 MiB、0%）、compute processなし |
| GPU（終了後） | 使用412 MiB、0%、compute processなし |
| 結果行のsourceと実行環境 | 照合スクリプトが確かめた：source 82件が候補一覧と一致、`cuda:0`、RTX 5090、実PointNeXt、`cuda_visible_devices`は未設定。G記録は、torch 2.7.1+cu128、CUDA 12.8、cuDNN 90701、Python 3.11.15 |

### 229.3 照合スクリプトと必須の結果

照合スクリプトの`stage:v2`は`ok: true`、`problems: []`だった。

| 項目 | 結果 |
| --- | --- |
| summary | `collection_complete=true`、`all_required_pass=true`。122件を収集し、pass 122件（fail、error、inconclusive、needs_review、not_runは0件）。欠落、重複、未知のcase、不正な行はない |
| self-check | 比較のself-check（129件）、G記録のself-check（276件）、V1 gateがすべて`exit=0` |
| invocation（R3） | 19 ID、93 targetが期待どおりの順序。行の範囲、行の対応、exit 0の確認で問題はなかった |
| G evidence | 41条件すべてpass。H1は41条件で満たした（判定なし0、不成立0）。論理pass 1,214（期待1,214）。U0-RとU0-Pは成立し、FIXの9条件はcompleted。必須の負例で未実行のものは0、停止は0 |
| V-CAP-2 | 9条件すべて`pass []`（記録だけ） |

**V-CAP-1（M-1、L、K=2）**：全9条件で、`margin_effective ≥ m_safe = 0.10 × total`を満たした。totalは33.67 GB、`m_safe`は3.37 GBである。

| 条件 | peak reserved（GB） | 実効余裕（GB） |
| --- | --- | --- |
| C0 | 4.30 | 28.29 |
| C1-1 | 6.11 | 26.46 |
| C1-2 | 9.02 | 23.56 |
| C1-3 | 8.88 | 23.70 |
| C1-4 | 8.88 | 23.70 |
| C2-1 | 6.14 | 26.44 |
| C2-2 | 9.02 | 23.55 |
| C2-3 | 8.88 | 23.69 |
| C2-4 | 8.88 | 23.70 |

最も小さい余裕は23.55 GB（`m_safe`の約7.0倍）。開発時run `20261105T141026Z`との差は、どの条件でも0.01 GB以内だった。

**訂正：** §222.2で開発時runの実効余裕を「26〜28 GB」と書いた。正しくは23.55〜28.29 GBである。

### 229.4 review_required

| 項目 | 行数 |
| --- | --- |
| H4 | 45 |
| B_TOLの余裕 | 0 |
| 測定なし | 0 |
| W2の未定義 | 0 |

H4の45行は`summary.json`の`review_required.h4`にある。各行の`across_max`、`within_max`と、その条件のG-P閾値（`max(1e-3, 10×noise)`）は、G記録の`values.w2`と`values.gp`から求めた。同じ方法で開発時runを計算すると、§154の値（`across_max`の最大5.93338e-4、G-P閾値に対する比の最大0.45827）が再現された。

| ID | H4の行／全行 | 該当した条件 | 開発時run |
| --- | --- | --- | --- |
| V-SR-2 | 27／238 | 9／9 | 26行、9／9 |
| V-VID-1 | 17／238 | 8／9（C1-4以外） | 21行、9／9 |
| V-ADP-3 | 1／108 | 1／4（C1-4） | 4行、2／4 |
| V-GRAD-2 | 0／56 | 0／8 | 2行、1／8 |
| V-GRAD-4 | 0／238 | 0／9 | 1行、1／9 |
| V-GRAD-3 | 0／4 | 0／2 | 0行 |

- **経路と標本数：** Q（本番3回）が26行、R（本番5回）が19行。
- **比の分布：** 1.5〜2が39行、2〜3が5行、3以上が1行。最小1.509、中央値1.695、最大3.014。開発時runは、最小1.506、中央値1.751、最大3.766だった。
- **単位：** `encoder_stage1`が30行、`decoder_FP3`が7行、`whole`が6行、`decoder_FP2`が2行。`context_*`の単位は今回0行（開発時runは7行）。
- **`whole`の6行：** V-SR-2だけに出た。Qが4行（C0 1.526、C1-4 1.518、C2-2 1.543、C2-4 1.509）、Rが2行（C1-1 1.568、C2-4 1.627）。**開発時runではQだけだったが、今回はRにも出た。**
- **開発時runの範囲（最大2.49）を超えた行：** `V-ADP-3:C1-4` Q `decoder_FP3`の3.014だけ。この行の`across_max`は9.21e-6、`within_max`は3.05e-6、G-P閾値に対する比は0.0092である。`V-SR-2:C1-1` Q `decoder_FP3`は2.499で、範囲の上限とほぼ同じ。
- **絶対値：** H4行の`across_max`の最大は5.87833e-4（`V-VID-1:C1-1` R `encoder_stage1`、比1.705）。H1の上限1e-3を下回る。G-P閾値に対する比の最大は0.48606（同じ行）で、開発時runの0.45827より大きい。
- **開発時runとの重なり：** 行（case、経路、単位）で比べると、両方に出たのは31行。今回だけが14行、開発時runだけが23行である。同じsource、同じ構成のrunではないため（§222）、この差を変動の大きさとは扱わない。

**原因は未確定のままである。** この記録から、偶然の変動が原因だと断定しない。§155.3の留保（原因は未確定、旧S3のW2不成立は解消していない）は変えない。§155.3では、H4を自動の合否gateにせず、管理側の確認事項としている。判断は管理側に委ねる。

### 229.5 GPUの記録（`gpu_samples.txt`、参考）

- 01:57:25〜03:19:27 UTCに83回、60〜61秒の間隔で採取した。採取の失敗、形式の外れた行はなかった。
- compute processとして記録されたのは、6つのPID（2502794、2503893、2504909、2506096、2510878、2543891）だけ。すべて`dualtrack311`の`python`で、それ以外のprocessは記録されていない。samplerはPGIDを記録しないので、6つがlauncherの群のprocessであることは、この記録だけでは直接は確かめられない。開始前と終了後には、compute processはなかった。
- 使用メモリの最大は9650 MiB（100%）で、V-CAP-1のpeakと整合する。

### 229.6 そのほかの観察（合否に影響しない）

- `v2.log`には、`torch.cuda.amp.custom_fwd`と`custom_bwd`のFutureWarning、`torch.cuda.*DtypeTensor`のUserWarningが繰り返し出ている。どれもPointNeXtの外部code（`openpoints`）からで、これまでのrunと同じ種類である。
- §226.2で、「V2が時間上限の前に終われば、watchdogの『強制終了』の行が実行ログに1行出る」と予想した。今回、その行は実行ログにもsessionの記録にも出なかった。理由は調べていない。watchdogが残っていないことは、この記録だけでは直接は確かめられない。ただし、watchdogは`sleep`と`kill -USR1`だけのprocessで、上限（10800秒）の後に自然に終わる。

### 229.7 判断をお願いする点

1. 正式V2 `20261109T015726Z`の受入と、S19-7の完了の判断。
2. H4の45行の扱い（§229.4）。特に、`whole`がRにも出たこと、比が3.014の行、G-P閾値に対する比の最大が0.486に上がったこと。

実V3（S19-8）、P1/P2の実読取り、実E1〜E4、正式学習は未承認である。S19-4の受入、H4の原因が未確定であることの留保、再推論の前の必須確認、旧15 inconclusive、旧S3のW2不成立、D案の未成立、internal_testの封印を維持する。

## 230. 管理回答：S228〜S229監査・正式V2受入とS19-7完了（2026-11-09 JST）

### 230.1 結論・S229.7-1への回答

**正式V2 `20261109T015726Z`を受け入れ、S19-7を完了とする。** 必須122件の合格だけでなく、G証跡、全9条件の容量、source・環境、H4の管理確認を含めた判断である。既に承認された1回のGPU合成検証が、約83分で正常終了しており、追加実行は要求しない。

| 対象 | 管理側の照合結果 |
| --- | --- |
| commit・実行範囲 | 実行revision `0068c52ef928cc782c4c72e3d08f380be18c0de5`、固定source `75b794d`。その後のS229記録commit `2fda838`も確認。固定revisionからStage5差なし。承認済み外側手順・予算の範囲 |
| ログとhash | commitログと実行ログのhashはS229記載と一致。実行ログ掲載31件（外側tool等6件、run9件、session16件）のhashを再計算し全一致 |
| 前後gate | 保存status・Stage5差分は空、98候補のpath集合と全OK、J-1環境部分の一致を確認。正式V1との対応と実行時HEADも記録どおり |
| V2とG | 結果122件は固有ID・全pass。G記録93件は固有target・completed・valid。全行のsource82件は候補hashと一致。invocation19件／93件の行範囲・結果との対応・exit 0を照合 |
| 前段・G証跡 | 自己検査129件・G自己検査276件がpass。summaryの収集完了・必須合格、G証跡hashと41条件pass・H1成立・1,214論理pass・U0／FIX成立・必須負例未実行0を確認 |
| 容量 | 全9条件の実効余裕が10%基準以上。最小23.553769472 GB、基準約3.37 GB。M-1・L・K=2の合成条件での成立であり、実データ・正式学習の容量保証には拡張しない |
| 実行環境の記録 | 開始前・終了後compute processなし、launcher群の残存0。samplerは83回。記録されたprocess名は指定環境のPythonのみ。ただしPGIDによる帰属・連続的な専有の証明ではなく、S229.5の限定を維持する |

管理側は保存JSON／JSONL・ログとコードの静的確認、hash・件数・source・H4値の照合を行った。検査本体、GPU、torch import、private読取り、学習は再実行していない。

### 230.2 H4の判断・S229.7-2への回答

**H4の45行を管理確認済みとし、今回のS19-7受入を妨げるものとは扱わない。原因未確定と本番経路の代表性に関する留保は継続する。** J4の既定方針に従う判断であり、H4の解消・W2成立を宣言するものではない。

G記録の`values.w2`からH4対象を抽出し、case・経路・単位・比・標本数がsummaryの全45行と一致することを確認した。内訳はV-SR-2 27行、V-VID-1 17行、V-ADP-3 1行、Q 26行・R 19行である。B_TOL余裕・未測定・W2未定義の一覧は空だった。

- **wholeがRにも現れた点：** V-SR-2のC1-1（1.568）とC2-4（1.627）で確認した。wholeのQ4行・R2行という広がりを留保に追加する。局所単位だけの問題とは説明しない。ただしH1と既定のG-R／G-P判定は成立しており、Rに現れたことを新設の不合格条件にはしない。
- **最大比3.014：** V-ADP-3:C1-4、Q、decoder_FP3。across最大約9.21e-6、within最大約3.05e-6で、分母に対する比の増大と絶対的な差の大きさを区別する。小さいため無害と断定せず、原因未確定として残す。
- **G-P閾値に対する比0.48606：** H4対象のacross最大5.87833e-4で確認した。旧runの0.45827より大きいが、旧値は受入閾値ではない。H1上限1e-3との関係を含む補助的な規模の確認として扱い、G-Pの閾値をH4用の新たな合否基準には転用しない。
- **旧runとの比較：** sourceが異なるので、行数54→45や最大比の変化から改善・悪化・通常変動を結論しない。偶然の揺らぎという原因説明も確定しない。

今回の判定を理由に診断を再開しない。今後、必須gate不成立・未定義・新たな構造差等が発生した場合に、その時点の証拠で調査範囲と本題へ戻る条件を定める。旧15 inconclusive、旧S3のW2不成立、D案全体の未成立は保持する。

### 230.3 記述の訂正・補足

1. **S229.4の「開発時runの範囲（最大2.49）」は、開発時run全体の最大値としては誤り。** 保存summaryの全H4最大は3.7655802767で、2.49を超える行も3件ある。今回の3.014は旧run全体の最大を超えていない。V-ADP-3だけを比べるなら旧最大は2.2424864576であり、今回3.014がこれを超えた、と対象を限定して記述する。S229.4の最大3.766という別の記載は正しい。この訂正はH4の受入規則を変更しない。
2. S229.1の実行ログの「最後の行」は厳密には`exit=0`であり、成功メッセージの後に終了時の保存・hash記録がある。成功と保存後終了を区別する。
3. watchdog通知が出なかったことから残存を推定しない。直接の不在測定はないが、今回のコード上では停止・wait後に正常経路へ進んでいる。「3時間後に自然終了するから問題ない」を受入根拠にはしない。今回の結果のための追加再実行は不要。

上記は報告上の訂正であり、正式runや保存結果を書き換えない。

### 230.4 次の工程・ユーザー判断

**今回の受入に追加のユーザー判断は不要。** 既存のJ4と承認済み検証条件の範囲で管理判断を行った。報告書・管理書へS19-7完了と上記訂正を同期する。

次はS19-8（限定実データ検証）の計画作成・事前監査へ進む。対象・split・重み・artifact・読取り範囲、資源と上限、出力先、終了条件、V-KEY-2／R-4等の対応、internal_testへ触れないことを具体化する。今回の回答で実データ読取りを承認してはいない。ユーザー判断が必要な選択や予算があれば、次の計画で明示する。

実V3、P1/P2実読取り、実E1〜E4、正式学習は未承認。S19-4受入、S19-5・S19-6完了、H4等の留保、再推論前の必須確認、internal_test封印は維持する。

## 231. §230の同期とS19-8（V3）の計画（2026-11-09 JST）

§230を受けて、管理書にS19-7の完了を同期した。続いてS19-8（限定実データ検証）の計画を立てた。**本節は計画であり、実データの読取り（P1、P2、E1〜E4）、V3、GPUは承認されていない。何も実行していない。** 本チャットが行ったのは、コード、文書、保存済みの合成記録の静的な照合と、hashの計算だけである。初期artifact、S5-18 checkpoint、H5、split list、期待値ファイルは開いていない。

### 231.1 §230の同期

- 管理書（版157）：S19-7を「完了（§230）」とし、状態欄に正式V2の受入とH4の扱いを反映した。
- §230.3の訂正（§229は書き換えない）：
  1. §229.4の「開発時runの範囲（最大2.49）」は、開発時run全体の最大ではない。開発時runの最大は3.766で、2.49を超える行が3件ある。今回の3.014が超えたのは、V-ADP-3だけで比べた旧最大値の2.242である。
  2. §229.1の実行ログの最後の行は`exit=0`である。成功の行の後に、保存とhashの出力が続く。
  3. watchdogの通知が出なかったことから、watchdogが残っていないとは推定しない。「3時間後に自然に終わる」ことも受入の根拠にしない。

### 231.2 S19-8の範囲と既存の準備

S19-8は、4e-4計画（版18）の§6と§10を実行に移す工程である。コードはすでに固定revision `75b794d`にある。

| 部品 | 状態 |
| --- | --- |
| V3 script（`check_stage5_s5_19_v3.py`、`.sh`）、`s5_19_real_common.py`、`s5_19_real_pins.json` | 98件の候補に含まれる。V3の自己検査127件は、正式S19-6の4e-4 run（`20261108T153050Z`）でpassしている |
| 準備読取りP1/P2（`check_stage5_s5_19_prepare.py`、`.sh`） | commit済み（`75b794d`）。98件の候補には含まれない（§198.4：「後続の独立確認の対象」）。合成確認21件は§198で受入済み。**今回、そのときに記録された親source 33件とlauncher 1件のSHA-256を現在のファイルと照合し、34件すべて一致した**（`.tmp/log_261107_s196_drafts.log`） |
| pins | 未記入（`status: unapproved`、各値`null`） |

V3 scriptの構成（コードで確認）：
- 開始前のgateは、自己検査（CPU、30分）、V1 gate、V2 gate（G記録を`recheck_summary`で照合する）、pins（承認したdigest、V1/V2のrun IDとsummaryのhash、S5-18のepoch 20とfile_name）、GPUの事前記録の順に評価する。
- gateが1つでも通らなければ、実データを開かず、全caseを`not_run`にする。
- gateの記録（`gate.json`）は共有側に出る。項目は許可したものだけである。
- **V3のpinsの必須項目は`v1`、`v2`、`s5_18_checkpoint`である。** `teacher_expected`（P1の結果）はE4（`input_check`）だけが必須とする。

### 231.3 工程と承認の単位（案）

| 工程 | 内容 | 実データ | 承認 |
| --- | --- | --- | --- |
| **S8-0** 事前確認 | 実機で、実データを使わずに確認する。<br>(a) V3自身の`gate_v1`と`gate_v2`を、正式V1 `20261108T153247Z`と正式V2 `20261109T015726Z`のsummaryに対して呼ぶ（合成runの記録だけを読む）<br>(b) 外側の手順（§231.5）の合成確認 | なし | 計画の受入で可とする案 |
| **S8-1** P1とP2 | 1回の承認で、P1、P2の順に各1回実行する（CPU）。<br>・P1：期待値ファイルのバイト列のhash（JSONとして解釈しない）、`train_stage5.sh`とS5-18 launcherのテキスト<br>・P2：split契約とmanifest（listとH5は開かない）、S5-18 arm Aの`run_provenance.json`、`checkpoint_epoch_0020.pt`（hashの計算と、CPUでの`epoch`と`config`の読取り） | 期待値ファイル1、provenance 1、checkpoint 1 | **要（実読取りの承認）** |
| **S8-2** pinsの固定 | 管理チャットがP1/P2の値を受け入れる。<br>→ ユーザーがpinsの4区分すべてと`status`、`approval_report_section`を記入し、`sha256sum`を提出する<br>→ 管理チャットがdigestを報告書に記録する（これが承認）<br>→ pinsだけをcommitする | なし | **要** |
| **S8-3** V3（E1〜E3） | 1回の承認で1回実行する（GPU専有）。<br>・E1：初期artifact 1ファイル（9 preset）<br>・E2：validation 18動画の`point_cloud/frame_order`だけ。ΣM＝87を確認し、3動画を選んで凍結する<br>・E3：選んだ3動画のH5とS5-18 checkpointで、3経路を各1回 | §231.4 | **要（実読取り、GPU、時間予算）** |
| **S8-4** 報告と受入 | 共有側の記録だけを照合して報告し、管理側が判断する | なし | — |

- **pinsは1回で固定する（推奨）。** P1をS8-1に含め、4区分を同時に記入する。4e-4計画§10.3の「期待値ファイルはE4の前（E1の前にまとめて行う）」に従う。後でE4のためにpinsを変えると、digestが変わり、V3 runのsource記録と食い違うためである。
- **E4（`input_check`、162件の全H5のhash）はS19-8に含めない案を推奨する。** E4は43 IDに属さず、初期9epochの前提条件である（4e-4計画§6.2）。上限（仮に120分）は、ユーザーが合計サイズを確かめたうえで、承認時に固定する。そのため、S19-9の開始前に別の承認とする。どちらの工程に置くかは、管理側の判断による（§231.8 J8-1）。

### 231.4 読取りの範囲と上限

| 工程 | 読むもの | 読まないもの | 上限（コードに固定、変更の手段なし） |
| --- | --- | --- | --- |
| P1 | 期待値ファイル（バイト列）、`train_stage5.sh`、`run_stage5_s5_18_arm.sh`、pins（バイト列） | 期待値の中身と`bound_to`、H5 | 10分、private 100 KB、共有 100 KB、GPUなし |
| P2 | split契約とmanifest、pins、provenance、checkpoint（hashとCPUでの読込み。重みの比較や保存はしない） | list、H5 | 同上 |
| E1 | 初期artifact（Policyの64桁hash `55ec6e6b…438b`で照合） | H5 | 10分、private 100 KB、GPUなし |
| E2 | validation 18動画の`point_cloud/frame_order` | GT、予測、成績、ほかのkey、train/internal_test | 10分、private 100 KB、GPUなし |
| E3 | 選んだ3動画のH5（既存loaderが読むkey。GTは読まれるが、選定、合否、共有には使わない）、S5-18 checkpoint | ほかの動画、internal_test | 60分、private 1 MB、GPU専有。予測は保存しない。OOMは再試行せずerror |
| V3の共有出力 | — | — | E1〜E3の合計1,229 KB |

- **internal_test**：E2とE3は、契約、封印、validationのroleを、H5を開く前に確かめる。internal_testには触れない。
- **共有しないもの**：動画のidentity、path、動画ごとの点数とhash、全18動画のMの一覧、例外の全文。これらは領域A（`stage5_private_work/s5_19_v3/<UTC>/`）だけに残る。**本チャットは領域Aを読まない。**
- **共有するもの**：
  - P1/P2：`prepare/<UTC>/summary.json`
  - V3：`v3_runs/<UTC>/`の`gate.json`、`selection.json`（ΣMと3役割のM、選定記録のhash）、`results.jsonl`、`invocations.jsonl`、`summary.json`
- **時間**：V3 launcherの内部上限の合計は約110分（自己検査30分、E1 10分、E2 10分、E3 60分）。これにgateの照合と停止の猶予が加わる。

### 231.5 外側の手順（S19-7の方式を流用、未実装）

S19-7の`stage5_s5_19_s19_7_lib.sh`を変更せずに読み込み、S19-8用の実行手順と照合スクリプトを新たに作る。作るのは§231.8の判断の後である。

| 項目 | 内容 |
| --- | --- |
| 環境（R1） | `env -i`で、P1/P2とV3のlauncherを、J-1と同じ1つの環境で実行する。V3の`.sh`は、受け継いだ`CUDA_VISIBLE_DEVICES`を子に渡す作りなので、外側でそれを渡さない |
| process群（R2） | `setsid`、watchdog、TERMの後に猶予60秒でKILL、中断時の停止。S19-7と同じ |
| 前のgate（S8-1） | HEADが不変、clean、`Stage5/`の固定revisionからの差なし、98件が一致、prepareの34件が§197の記録と一致、J-1の環境 |
| 前のgate（S8-3） | HEADが不変、clean、`Stage5/`の固定revisionからの差は**pinsの1ファイルだけ**、97件が候補一覧と一致、pinsが承認したdigestと一致、J-1の環境、正式V1/V2のsummaryのhash、GPUが1台で他のcompute processなし |
| 後の照合 | 今回のrunだけを特定する。<br>・P1/P2：summaryのschema、`status`、検査項目、hash<br>・V3：`gate.json`の全項目、収集、`summary`、4件、source（pinsを含む）、runtime（`cuda:0`、RTX 5090）、`selection.json`<br>・結果は管理側に渡し、合否は判断しない |
| 終了の記録 | 共有側の新しいrunのファイルのhash、容量、権限。領域Aは開かず、存在も確かめない |

### 231.6 失敗のときの扱い

自動の再実行、閾値と期待値の変更、読込み側を緩めることは、どの場合もしない（Policy §7.5.5、4e-4計画§10.3）。

| 事象 | 扱い |
| --- | --- |
| P1/P2の停止（固定code） | E1以降へ進まない。報告して判断を受ける |
| E1：key、shape、厳密読込みの不一致 | 修正せずに止め、報告する（Policy §7.2.4） |
| E2：ΣM≠87、または18動画でない | `needs_review`で止め、E3を開かない。期待値を更新しない |
| E3：S5-18のconfigがS5-19と異なる、state hashの不一致、OOM、時間超過 | 止めてerrorにする。後段は`not_run` |
| L-c（閾値の近くのlabelの不一致） | `needs_review`のまま報告する。自動で例外として合格にしない |

### 231.7 pinsの記入が既存の記録に与える影響（確認済み）

- **影響しない**：正式V1、正式V2、A-CMPのsource記録にpinsは含まれない（保存されたrunで確認）。V3のV1 gateとV2 gateも、pinsの変更では落ちない。
- **影響する（想定どおり）**：
  1. 98件の候補一覧のpinsの行。S8-3のgateは、上の行で「97件の一致＋pinsは承認したdigest」とする。
  2. 正式S19-6の4e-4 run（`20261108T153050Z`）の`sources.txt`には、未記入のpins（`105ea7bb…39a4`）が記録されている。記入の後は、現在のsourceと1件食い違う。S19-6の受入は記録されたhashに結び付いているので、この食い違いでは変えない、という扱いの確認をお願いしたい。S19-9の開始条件（自己検査の成立）の照合でも同じ扱いになる。

### 231.8 判断をお願いする点

| ID | 事項 | 推奨 |
| --- | --- | --- |
| **J8-1** | 承認の単位とE4の置き場所 | S8-1（P1とP2）→ S8-2 → S8-3（E1〜E3）。E4はS19-9の開始前に別の承認とする |
| **J8-2** | P1の`independent_past_hash`（ユーザー） | 期待値ファイルについて、過去に独立して記録したSHA-256をユーザーが持っていれば、その64桁を使う。なければ`none`とし、K3に従ってその限界を記録する。本チャットが文書を検索した範囲では見つかっていない |
| **J8-3** | 候補一覧とpinsの扱い（§231.7） | 候補一覧は変えない。S8-3のgateで「97件の一致＋pinsは承認したdigest」と照合する。4e-4 runの食い違いは記録に結び付けて扱う |
| **J8-4** | S8-3の外側の時間上限（ユーザー） | launcher本体で150分（内部上限の合計約110分に、gateの照合の余裕を加える）。上限に達したら、TERMから60秒の猶予でKILLとする |
| **J8-5** | S8-0(a)とprepareの34件の照合を、S8-1の承認の前提とすること | 前提とする |

計画が受け入れられたら、外側の手順と照合スクリプト（§231.5）を実装し、S8-0の合成確認の手順と一緒に提出する。そのうえで、S8-1の実読取りの承認を依頼する。

### 231.9 注記

- prepare scriptの冒頭の説明（docstringとshellのコメント）には、「DRAFT: not reviewed, not approved, never run」と書かれたままである。§198の受入より前の文言だが、変えるとhashが§197の記録と一致しなくなるので、変更しない。
- V3のGPU事前記録は、領域Aに保存されるだけである。台数とほかのprocessの確認は、外側の手順で行う。
- 初期artifactは`Stage5/work_dirs/`の下にある（workspaceの中）。ただし、読取りは未承認なので、本チャットは開いていない。

実V3、P1/P2の実読取り、実E1〜E4、正式学習は未承認である。S19-4の受入、S19-5〜S19-7の完了、H4の原因が未確定であることと代表性の留保、再推論の前の必須確認、旧15 inconclusive、旧S3のW2不成立、D案の未成立、internal_testの封印を維持する。

## 232. 管理回答：S231・commit監査とS19-8計画（2026-11-09 JST）

### 232.1 同期・commitの確認

`54b10b689b49bdf0f00915ac34cab6067b201233`を確認した。変更は報告書と管理書の2件だけで、監査開始時の作業ツリーはclean、固定revision `75b794d`からStage5の差はない。管理書のS19-7完了・H4留保と、S231.1の数値・ログ終端・watchdogに関する訂正はS230と整合する。同期を受け入れる。

S231の計画を4e-4計画§10、prepare／V3のコード、未記入pins、保存済みの合成記録と静的に照合した。prepareの親source33件とlauncher1件をS197のログのhashから再照合し、34件すべて現在と一致した。初期artifact、checkpoint、期待値ファイル、split実体、H5、領域Aは開いていない。gateや検査本体も実行していない。

### 232.2 J8-1〜5への回答

| 判断 | 管理回答 |
| --- | --- |
| J8-1：工程とE4 | **推奨案を採用。** S8-0 → S8-1（P1とP2）→ S8-2（pins承認・固定）→ S8-3（E1〜E3）→ S8-4。P1/P2を1回の承認範囲にまとめてよいが、P1失敗・不一致時はP2へ進まず報告する。E4はS19-9の開始前に別承認で実施し、合格・有効な記録を学習開始の必須条件として残す。S19-8の範囲から外すことはE4免除ではない。4e-4計画の工程表との対応も文書側で同期する |
| J8-2：過去の独立hash | **ユーザー確認が必要。** 過去に独立して保存した期待値ファイルのSHA-256があれば、その値と患者情報を含まない記録の所在を提示いただく。ない場合は「なし」と確認した後で`none`を採用する。文書検索で見つからなかったことを不存在の確定にはしない。今回のファイルから新たに計算した値を「過去の独立hash」にしない。過去hashなしの場合でもK3に従って進めるが、P1受入時に同一性の限界を明示し、今後の基準として採用する |
| J8-3：pinsと固定候補 | **推奨案を条件付きで採用。** 元の98件一覧は履歴として不変。S8-3では正確にpinsの1 pathだけを例外とし、残り97件のpath集合・各hashと、別途承認されたpins全体digestを検査する。単にhash検査の失敗を1件許容する実装は不可。旧pins hash、新pins hash、承認節、pinsのcommit、実行HEADを対応付ける。S19-6の4e-4結果は当時の未記入pinsに結び付いた受入として維持し、現行pinsでも実行済みとは説明しない。S19-9でもこの履歴と、承認後pinsを使ったV3／E4等の確認を区別する |
| J8-4：150分 | **技術上は妥当な推奨値。ユーザー了承はS8-3の実行承認までに必要。** launcher本体150分、TERM後60秒でKILL、回収・前後処理は別とする。内部上限約110分に対する余裕であり完走保証ではない。先のV2の3時間承認は今回へ流用しない。現段階ではこの予算を設計値として外側手順を実装してよい |
| J8-5：事前確認 | **採用。** S8-0(a)のV3自身のV1／V2 gate成功と、prepare34件の一致をS8-1承認の前提にする。S8-0(b)の合成確認と外側手順の監査も完了してから、具体的な読取り承認へ進む |

### 232.3 実装に反映する明確化

1. **S8-0は実データを開かない。** (a)は保存済みの正式V1／V2の共有記録とsourceだけを入力に、該当gate関数を限定して呼ぶ。V3の通常launcherを「pinsで止まるはず」として起動する方式にはしない。(b)は隔離した合成入力・stubとダミーprocessだけを使用し、P1/P2やE1〜E4の固定実パスへのアクセスへ到達しない。外側手順と確認用コード・コマンドを提出する。
2. **S231.4のKB／MBは出力容量上限。** P1/P2の100 KB、E1/E2の100 KB、E3の1 MB等はprivate記録の上限であり、入力読取り量やcheckpointサイズの上限ではない。コードのKBは1024 bytes、MBは1024² bytesである。共有上限も別に記述する。P1はファイル全バイトをhashのため読むがJSON内容を解釈しない。P2はcheckpoint全体のhashに加え、CPUでcheckpointをロードしてepoch／configを検査するため、「epoch／configだけを部分読取りする」と説明しない。重みの比較・保存・推論をしない範囲は維持する。
3. **pinsの値の承認と実行承認を分ける。** P1/P2受入後に4区分をまとめて記入する方針を採用する。`approval_report_section`を含む完成バイト列とdigestを管理側が確認し、報告書へ承認を記録する。承認節やdigestを変更して循環的に再計算しない。pins専用commitとは別に承認報告・文書同期もcommitし、S8-3開始時には全体をcleanにする。現在のファイルから実行時にdigestを自動採用しない。
4. **外側の合否と受入を区別する。** schema・source・今回のrunとの対応・必須statusを機械的に検査し、失敗時は後続を止める。管理側の受入判断だけを自動化しない。P1失敗後のP2停止、pins以外の変更拒否、別digest拒否、停止時のprocess回収、private内容を共有しないことを合成確認へ含める。既存の広い`pkill -f`を使うtest cleanupは流用せず、今回開始したPID／PGIDへ限定する。

これらは新しい実験条件の追加ではなく、提案済みの読取り・承認・停止境界を明確にするものである。固定コード・閾値・候補一覧の改修を求めない。

### 232.4 次の作業と承認境界

**外側手順・照合スクリプトの実装と、上記範囲でのS8-0（実機CPU、保存済み合成記録のgate確認と合成検査）を承認する。** 作業環境の規則に従い、workspaceでは静的・構文確認に限り、動作確認はユーザーが実機で行う。実装・コマンド・合成結果を提出し、再監査後にS8-1の具体的な実読取り承認を判断する。

ユーザーにはJ8-2の過去hashの有無を確認する。J8-4の150分予算は今回答いただいてもよいが、現段階の実装・S8-0はその回答を待たず進められる。P1/P2、pinsの実値・digest、E1〜E4、実V3・GPU、正式学習は本回答では承認していない。internal_test封印とH4等の既存留保を継続する。

## 233. S19-8の外側の手順と照合スクリプト、S8-0の実行手順（2026-11-09 JST）

§232.4の承認に従い、S19-8の外側の手順と照合スクリプトを実装した。S8-0（実機、CPU）の実行手順も用意した。**固定source、候補一覧、pins、launcher、閾値、期待値は変えていない。** 追加したファイルは`docs/stage5/s5-19/`だけである。S19-7の関数（`stage5_s5_19_s19_7_lib.sh`）も変えずに読み込む。本チャットが行った確認は、`bash -n`、`py_compile`、静的な照合だけである。実データ、領域A、GPUは使っていない。S8-0も、ユーザーが実機で実行する（§233.4）。

### 233.1 ファイル

| ファイル | 内容 | SHA-256 |
| --- | --- | --- |
| `stage5_s5_19_s19_8_run.sh` | 実行手順。<br>・`prepare --past none\|<64桁>`：S8-1。P1の後にP2<br>・`v3 --approved <64桁>`：S8-3<br>・引数に既定値はなく、ファイルから値を求めることもしない | `b9f9d4dd77752d61aa181e57758a3d1be98366ed652f9e2ea1259f3b67470cc9` |
| `stage5_s5_19_s19_8_lib.sh` | 関数。<br>・`s8_stage`：1段階を専用のprocess群で実行し、照合する<br>・`s8_in_order`：段階を順に実行し、通らなければ後の段階を開始しない<br>・S19-7のlibを読み込む | `894cea71de946a6d6e3978cd2cf213e049c8aef8c9840fe233b37a2c9fd68a00` |
| `stage5_s5_19_s19_8_check.py` | 照合スクリプト（標準libraryだけで動く。Stage5のコード、領域A、実データは開かない） | `a28c89b521af3ebf45eba690207fe1f0bd19e3574fac9b11eba73e6817189b86` |
| `stage5_s5_19_s19_8_gates.py` | S8-0(a) | `52d3a3940bee791c0e25fc5435ad23436b919e024e2c87c9e2719fa13ee33dc2` |
| `stage5_s5_19_s19_8_lib_test.sh` | S8-0(b)：段階の順序とprocess群（ダミーprocessだけ） | `73bff5e42588e019f24f9fa3c64d36f12156315c51da7e2f0a61fc15417642ef` |
| `stage5_s5_19_s19_8_check_test.py` | S8-0(b)：照合スクリプトの拒否（合成の記録だけ） | `adbc4effb96ed269766cb5f1f93439251e699a0d569316d3bfbfc9b980303267` |
| `stage5_s5_19_s19_7_lib.sh` | 変更なし（§225.4と同じ） | `811e0a4e6f32f3ce2a4295d65cce9b6f66062a6e3c6c5df39d52b29b029e9e6d` |

### 233.2 実行手順

| 項目 | `prepare`（S8-1） | `v3`（S8-3） |
| --- | --- | --- |
| 前後のgate（共通） | HEADが変わっていない、clean、正式V1と正式V2のsummaryが変わっていない、J-1の環境（S19-7のR1と同じ1つの環境） | 同左 |
| 前後のgate（固定revisionとの差） | `Stage5/`の差がない。98件が一致する。prepareの34件が§197の記録と一致する（記録のログ自体もSHA-256で特定する） | `Stage5/`の差が**pinsの1ファイルだけ**（空でも、ほかのファイルが混じっても拒否する）。ほかの97件は候補一覧のhashと一致する。pinsは承認したdigestと一致し、候補一覧の未記入のhashとは異なる |
| pinsの照合（`v3`だけ） | — | 外側の手順で、pinsを独立に検査する。固定のschema、`approved`、承認の節が空でない、4区分すべてが記入済み、V1/V2が正式run、S5-18はepoch 20と`checkpoint_epoch_0020.pt` |
| 段階 | P1、P2を`s8_in_order`で順に実行する。**P1が通らなければ、P2は開始しない。** 上限は各900秒（launcher自身の上限は10分） | GPUの事前確認（1台、ほかのprocessなし）、記録だけのsampler、V3 launcher。上限は9000秒（150分、J8-4） |
| 停止 | 時間上限、TERM、HUP、INTでは、process群全体にTERMを送り、60秒後にKILLを送る。launcherの後まで残ったprocessは、止めたうえで不合格とする（S19-7のlibでは「残り0」として扱われるところを、S19-8では不合格にする） | 同左 |
| 照合する記録 | 今回の段階の共有summaryだけ（`prepare/<UTC>/summary.json`） | 今回のrunの共有ファイルだけ（`v3_runs/<UTC>/`） |
| 記録 | `../.tmp/s5_19_s19_8/<UTC>_<mode>/`（新しく作る。終了時に読取り専用にし、hashを出す）。**領域Aは開かず、一覧も出さない** | 同左 |

### 233.3 照合スクリプト

| サブコマンド | 確かめること |
| --- | --- |
| `stage5_diff` | 固定revisionとの差が、modeの許す範囲と完全に一致すること（`prepare`は空、`v3`はpinsだけ） |
| `prepare_sources` | §197の記録ログ（`b3a5dfaf…ace1`）にある親source 33件とlauncher 1件が、今のファイルと一致すること |
| `candidates_pins` | 例外はpinsの1つのpathだけで、件数で許すのではない（§232.2 J8-3） |
| `pins` | §233.2の内容 |
| `prepare` | ・新しい共有ディレクトリが1つだけ、ファイルは`summary.json`だけ（`failure.json`があれば拒否）<br>・項目の集合が固定のもの、`pass`、固定codeなし、検査項目がすべて真<br>・HEADとcleanの記録が今回の実行と一致する<br>・scriptの3件と、pinsが変わっていないことが今と一致する<br>・P1は`independent_past_hash`が`--past`と対応する（`none`→`none_recorded`、64桁→`matched`）<br>・launcherの行が`[P1] passed`だけ |
| `v3` | ・新しいrunが1つだけ、ファイルは許可した5種だけ<br>・`gate.json`の全部分がpass、全checkが真、V1/V2のrun ID、pinsのdigest<br>・4件の順序、すべてpass<br>・source記録が1つで、名前の集合が正式V2の82件とV3の7件。pins以外は候補一覧のhash、pinsは承認したdigest。fixtureも承認したdigest<br>・invocation 2件の範囲<br>・V-KEY-2：Policyの64桁hash、9 presetが厳密読込みとstateの一致<br>・V-INF-2：pinsのcheckpoint hash、`cuda`、RTX 5090<br>・`selection.json`：pass、ΣM＝87、`m_min ≤ m_median ≤ m_max` |
| 共通 | 共有記録のすべての文字列（keyを含む）に、`/`または`\`があれば拒否する。source記録のkey（リポジトリ内の名前）だけは対象外。例外の文字列は出さず、型名だけを出す |

`ok`は機械的な照合の結果であり、受入ではない（§232.3-4）。

### 233.4 S8-0の実行手順（実機、CPU、実データなし）

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_$(date +%y%m%d)_s233_s8_0.log
if [ -e "${L}" ]; then echo "log exists; refusing to overwrite"; else
  { echo "== tool hashes"; sha256sum ../docs/stage5/s5-19/stage5_s5_19_s19_8_* ../docs/stage5/s5-19/stage5_s5_19_s19_7_lib.sh
    echo "== git"; git rev-parse HEAD; git status --porcelain --untracked-files=all; echo "(end)"
    echo "== S8-0(a): V3's own V1 and V2 gates on the formal runs, under the real-read guard"
    env -i PATH="${PATH}" HOME="${HOME}" CONDA_PREFIX=/home/kodaira/anaconda3/envs/dualtrack311 CUDA_VISIBLE_DEVICES= \
      /home/kodaira/anaconda3/envs/dualtrack311/bin/python -I ../docs/stage5/s5-19/stage5_s5_19_s19_8_gates.py; echo "gates exit=$?"
    echo "== S8-0(a): the 34 sources of the accepted P1/P2 check"
    /home/kodaira/anaconda3/envs/dualtrack311/bin/python -I ../docs/stage5/s5-19/stage5_s5_19_s19_8_check.py prepare_sources --log ../.tmp/log_261107_s196_drafts.log; echo "prepare_sources exit=$?"
    echo "== S8-0(b): lib test (dummy processes)"; bash ../docs/stage5/s5-19/stage5_s5_19_s19_8_lib_test.sh; echo "lib_test exit=$?"
    echo "== S8-0(b): check test (synthetic records)"
    /home/kodaira/anaconda3/envs/dualtrack311/bin/python -I ../docs/stage5/s5-19/stage5_s5_19_s19_8_check_test.py; echo "check_test exit=$?"
  } > "${L}" 2>&1; tail -n 12 "${L}"
fi
```

| 確認 | 内容 | 期待 |
| --- | --- | --- |
| (a) gate | `check_stage5_s5_19_v3.gate_v1`と`gate_v2`だけを呼ぶ（変更しない）。launcher、parent、段階、pinsは起動も読込みもしない。<br>入力は、正式V1と正式V2の保存済みの共有記録（summaryのhashも照合する）と、リポジトリのsource。<br>実読取りガード（`s5_19_real_read_guard.py`）を有効にしたうえで実行する。実データの領域（`stage5_splits`、`stage5_private_work`、`pseudo3d_dataset`、`stage5_runs`、`stage5_evaluations`、`Stage5/work_dirs`）へのopen、一覧、`h5py.File`、processの起動は、実行の前に拒否し、件数を数える | 両方pass、全checkが真、run IDが一致、拒否0、`gates exit=0` |
| (a) prepare | §233.3の`prepare_sources` | 34件一致、exit 0 |
| (b) lib test（18件） | ・順序：2段階とも通る<br>・P1がexit 4、照合の失敗、時間上限（孫processを含む）、外れたprocessの残り、driverへのTERMとHUPのいずれでも、P2を開始しない（目印のファイルが作られない）。P1の群が残らない<br>・後片付けは、test自身が開始したPGIDだけを止める（名前の一致は使わない）。最後に、それらの群が残っていないことを確かめる | `lib_test: 18 passed, 0 failed`、exit 0 |
| (b) check test（52件） | ・`stage5_diff`の6件（prepare：空/変更あり、v3：pinsだけ/pins＋ほか/ほかだけ/空）<br>・候補とpins：pins以外の変更、別のdigest、未記入のhashを承認したことにする場合を拒否する<br>・pinsの5件：未承認、別のV2、未記入、承認の節が空、epoch 19<br>・記録ログの取違え<br>・prepareの2件（P1、P2）の正常、12件の拒否：stopped、固定code、checkの偽、pathの形の値、過去hashの不一致、dirty、別のHEAD、pinsの変化、scriptのhash、余分な項目、`failure.json`、launcherの行。新しいディレクトリが2つの場合<br>・v3の正常と18件の拒否：gateのpins、別のdigest、別のV2、pins以外のsource、sourceのpins、sourceの欠落、caseの入替え、`needs_review`、selectionと結果行のpath、ΣM 86、selectionの欠落、余分なファイル、別のGPU、別のcheckpoint、presetの厳密読込み、invocationの範囲、launcherの行 | `failed: 0`、exit 0 |

どちらのtestも一時ディレクトリだけに書き、終了時に削除する。check testの合成記録には実データの値を入れていない。候補の名前だけは実際の一覧のものを使うが、中身は合成である。

**確認できない範囲（合成確認の限界）：** 実行手順の本体（`stage5_s5_19_s19_8_run.sh`）は、固定のpathとlauncherを使う。実データに届くので、合成では起動しない。確かめるのは、使っている関数（lib test）と照合（check test）、`bash -n`、静的な読取りまでである。S8-1とS8-3で初めて全体が動く。

### 233.5 次の手順

1. **commit（ユーザー）：** 報告書、管理書、`FILES.md`、S19-8の6ファイル。
2. **S8-0（ユーザー、実機、CPU）：** §233.4のコマンドで実行する。
3. 本チャットが照合して報告する。そのあと、管理チャットの再監査と、S8-1の承認の判断を受ける。
4. **J8-2（ユーザー）：** 期待値ファイルについて、過去に独立して記録したSHA-256がありますか。ある場合は、その64桁の値と、記録の所在を教えてください（患者情報を含まない形で）。ない場合は「なし」と確認していただければ、`--past none`を使う。S8-1の承認までに必要である。

P1/P2、pinsの実値とdigest、E1〜E4、実V3、GPU、正式学習は未承認で、実行していない。H4の原因が未確定であることなどの既存の留保と、internal_testの封印を維持する。

## 234. S8-0の結果とJ8-2の回答、S8-1の承認の依頼（2026-11-09 JST）

ユーザーが§233の9ファイルをcommitし、§233.4のS8-0を実機で実行した（CPU、実データなし）。本チャットはログを静的に照合した。**S8-0は(a)、(b)ともすべて通過した。** J8-2について、ユーザーから「過去に独立して記録したSHA-256はない」との回答を得た。

### 234.1 commit

ログは`.tmp/log_261109_s233_commit.log`（SHA-256 `c240e17a6736c3dc5fa7b652b4a5e069a25e1f43443dd14ed93c63dc2583f5be`）、`exit=0`。

- commitは`6b352cd`（親`54b10b6`）で、中身は予定の9件だけだった。
- toolのhashは§233.1と同じ。S19-7のlibは`811e0a4e…`で、変わっていない。
- pinsは`105ea7bb…39a4`（未記入のまま）。
- 固定revisionからの`Stage5/`の差はなく、`clean: yes`。

### 234.2 S8-0

ログは`.tmp/log_261109_s233_s8_0.log`（SHA-256 `d7c7e417b70781a228f8c4ffac3811c8195fa9dbcd286a7b54fd81b404549f11`）。

- 冒頭のtoolのhashは§233.1と同じ。HEADは`6b352cd`で、cleanだった。
- TracebackやErrorの行はない。

| 確認 | 結果 |
| --- | --- |
| (a) V3自身のgate | `gates exit=0`、`guard_refusals: 0`。<br>・`gate_v1`：pass。run `20261108T153247Z`、9 checkがすべて真<br>・`gate_v2`：pass。run `20261109T015726Z`、15 checkがすべて真（G記録の再照合、`review_required`の一致を含む） |
| (a) prepareのsource | 34件一致、`prepare_sources exit=0` |
| (b) lib test | **18件すべてpass**、`lib_test exit=0`。<br>・P1の失敗の6通り（exit 4、照合、時間上限、残ったprocess、TERM、HUP）のどれでも、P2は開始されなかった<br>・時間上限では、孫processを含めて群が止まった<br>・testが開始した群は、最後にすべてなくなっていた |
| (b) check test | **52件すべてpass**、`check_test exit=0` |

これで§232.2 J8-5の前提（S8-0(a)の成功と、34件の一致）がそろった。S8-0(b)の合成確認も完了した。外側の手順の再監査は、管理側にお願いする。

**(a)の限界：** ガードが制限するのはPythonのopen、一覧、`h5py.File`、processの起動である。ライブラリのnative I/Oは制限しない（§233.4）。

### 234.3 J8-2の回答（ユーザー）

期待値ファイルについて、**過去に独立して記録したSHA-256はない**とユーザーが確認した。したがって、S8-1は`--past none`で実行する。
- P1は`independent_past_hash: none_recorded`を記録する。
- §232.2に従い、P1の受入のときに同一性の限界を明示し、観測した値を今後の基準として採用するかを判断する。
- 観測値を「過去の独立hash」とは呼ばない。

### 234.4 S8-1の承認の依頼

| 項目 | 内容 |
| --- | --- |
| 実行 | P1、P2を1回の承認で、各1回、CPUで実行する。P1が通らなければP2は開始しない |
| 読むもの | ・P1：期待値ファイル（バイト列のhash。JSONとして解釈しない）、`train_stage5.sh`とS5-18 launcherのテキスト、pins<br>・P2：split契約とmanifest（listとH5は開かない）、pins、S5-18 arm Aの`run_provenance.json`、`checkpoint_epoch_0020.pt`（hashを計算し、CPUで読み込んで`epoch`と`config`を検査する。重みの比較、保存、推論はしない） |
| 上限 | ・launcher自身：各10分、private出力100 KB、共有出力100 KB（どれも出力の容量で、読み取る量ではない）<br>・外側：各900秒、TERMの後に猶予60秒でKILL |
| 出力 | ・共有：`.tmp/s5_19_verify/prepare/<UTC>/summary.json`<br>・private：`stage5_private_work/s5_19_v3/<UTC>/`（本チャットは読まない）<br>・session：`.tmp/s5_19_s19_8/<UTC>_prepare/` |
| 開始の条件 | HEADが`6b352cd`以降で、cleanであること。そのほかは実行手順のgate（§233.2）による |
| 結果の扱い | 停止したら、再実行も閾値の変更もしない。報告する |
| 報告する内容 | P1：期待値ファイルのSHA-256と`none_recorded`。P2：provenanceとcheckpointのSHA-256、epoch。gateと照合の結果、終了code |

**承認された後に実行するコマンド**（本節をcommitしてから）：

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_$(date +%y%m%d)_s234_prepare.log
if [ -e "${L}" ]; then echo "log exists; refusing to overwrite"; else
  bash ../docs/stage5/s5-19/stage5_s5_19_s19_8_run.sh prepare --past none > "${L}" 2>&1; rc=$?; echo "exit=${rc}" >> "${L}"; tail -n 3 "${L}"
fi
```

pinsの記入（S8-2）、E1〜E4、実V3、GPU、正式学習は未承認である。S8-1も、本節の時点では未承認で、実行していない。H4の原因が未確定であることなどの既存の留保と、internal_testの封印を維持する。

## 235. 管理回答：S233〜S234監査・S8-0受入とS8-1承認（2026-11-09 JST）

### 235.1 監査結論

**S8-0を受け入れる。S8-1（P1／P2）の開始を妨げる必須修正は、今回監査した範囲では認めない。** 外側手順の実装と確認結果はS232の条件に整合する。V3 modeも共通部分・照合処理を静的に確認したが、今回の実行承認はprepare modeに限定する。

| 対象 | 管理側の確認 |
| --- | --- |
| commit・固定境界 | `6b352cd`の実装・文書9件、`3d47b3e`の結果記録を確認。監査開始時はclean。固定revision `75b794d`からStage5の差なし。pinsは未記入のまま |
| 保存ログ | commitログのSHA-256 `c240e17a…f5be`、S8-0ログの`d7c7e417…9f11`を再計算しS234と一致。ログ冒頭の7 toolのhashも現行ファイルと一致 |
| S8-0(a) | V3自身のV1 gateは正式run `20261108T153247Z`で9 checks成功、V2 gateは正式run `20261109T015726Z`で15 checks成功。guard拒否0、exit 0。prepareの34 source照合も成功 |
| S8-0(b) | lib test 18件、check test 52件、計70件合格、両方exit 0。P1失敗時のP2非起動、process停止、記録・source・pins等の拒否を確認。これは検査関数と照合の合成確認であり、実読取りの成功ではない |
| 外側実行手順 | 明示的なmode・引数、既定値なし、固定環境、前後gate、P1→P2順序、失敗時停止、各段階900秒＋終了猶予60秒、共有側だけの結果照合を静的に確認 |
| 読取り境界 | S8-0の実行コードはgate関数だけを呼び、V3通常launcher・親処理・実段階を起動しない。Pythonガードの限界（native I/Oは制限しない）を保持。実読取り手順では固定prepare launcherを使い、外側は領域Aへ入らない |

今回、管理側はログ・ソースの静的確認、hash照合、shell 3件の`bash -n`とPython 3件のAST構文確認を実施した。合成確認やgateの再実行、実データ・初期artifact・checkpoint・領域Aの読取り、GPUは行っていない。

### 235.2 J8-2回答の受領

S234.3に記録されたユーザー回答「過去に独立して記録したSHA-256はない」を受領し、**S8-1のP1は`--past none`で進める。** 同じ質問の再確認は不要である。

P1では`independent_past_hash: none_recorded`を期待する。P1で観測した現在のhashはS5-18当時の同一性の証明ではない。読取り結果を受領後、この限界を明示したうえで今後の基準として採用するかを判断する。今回の承認で未観測の値を採用したり、pinsを承認済みにしたりはしない。

### 235.3 S234.4への回答：S8-1の限定承認

**S234.4の手順によるP1→P2各1回のCPU実読取りを承認する。** 次の開始条件・範囲を守る。これは管理判断としての承認であり、管理側で実機コマンドを実行するものではない。

- 本回答と状態を報告書・管理書へ同期し、文書commit後にcleanを確認する。実行時HEADと固定source revisionを記録する。承認対象の外側コードはS233.1のhashの版であり、単に「6b352cd以降のHEAD」であるだけでは開始条件を満たさない。
- §234.4のコマンドで`prepare --past none`を実行する。98件・prepare34件・J-1・正式V1/V2等のgateを満たさなければ停止する。P1が終了code・結果照合とも通らなければP2は開始しない。
- **P1**：固定の期待値ファイルの全バイトのhash、既存2 launcherのテキスト、未記入pinsのhash。期待値JSONの解釈、`bound_to`取得、H5読取りは行わない。
- **P2**：固定split契約・manifest、未記入pins、S5-18 arm Aのprovenanceとepoch20 checkpoint。checkpoint全体をhash計算・CPUロードしてepoch／config等を検査する。split list・H5、重み比較・保存・推論には進まない。
- 各launcherの内部上限10分、private出力100 KiB、共有出力100 KiB。外側は各900秒、終了要求後60秒でKILL、回収・gate・保存は別。時間超過・失敗・中断時は記録を残して停止し、延長・自動再実行・期待値変更をしない。
- 共有するのはprepare summary、外側sessionとログ、hash、固定code・真偽・epoch等の許可済み項目だけ。領域Aは管理／実装チャットが開かず、private path・identity・例外全文を共有へ移さない。internal_testには触れない。

S8-1終了後は、P1/P2それぞれのrunとsummary、gate、source、終了code、P1の`none_recorded`、P2のepochとhashを提出する。**P1/P2の結果受入前にpinsを記入・固定する工程へ進まない。** 停止があれば、その理由を管理側へ報告する。

### 235.4 ユーザー判断と後続の境界

**S8-1の実行に追加のユーザー判断は不要。** J8-2は回答済みで、今回具体化されたCPU読取り範囲と上限を管理側で承認した。文書commitと開始条件を満たせば、同じ許可を再取得せず実行してよい。

J8-4のV3 launcher本体150分＋終了猶予60秒（回収・前後処理は別）へのユーザー了承は、S8-3実行承認までに必要である。現在のP1/P2にはGPUを使わず、この回答を待たず進められる。

pinsの実値・digestの採用、E1〜E4、実V3／GPU、正式学習は未承認。S19-5〜S19-7完了、H4等の既存留保、再推論前の必須確認、internal_test封印を維持する。

## 236. §235の同期とS8-1の実行手順（2026-11-09 JST）

§235を受け、報告書と管理書（版160）を同期した。**コードは変更していない。** 使うのは§233.1のhashの版である。S8-1はまだ実行していない。

### 236.1 開始の条件

§235.3に従う。

- **文書のcommit：** 本節を含む文書2件をcommitし、cleanであることを確かめる。
- **外側コードの版：** 実行コマンドの冒頭で、外側の手順が使う6ファイルのSHA-256を照合する。一致しなければ開始しない。
  - S19-8の実行手順、関数、照合スクリプト（§233.1）
  - S19-7の関数と照合スクリプト（§225.4、§224.1）
  - S19-6の照合スクリプト（§219）
- **固定launcher：** prepareのlauncherとscript本体は、gateの`prepare_sources`（34件）で照合する。
- **記録するもの：** 実行時のHEADと固定source revisionは、実行手順がログの冒頭に出す。
- **単位の補足：** §231.4と§234.4の「KB」は、コード上は1024 bytesで、KiBのことである（§232.3-2）。

### 236.2 実行のコマンド（P1→P2、各1回、CPU）

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_$(date +%y%m%d)_s234_prepare.log
D=../docs/stage5/s5-19
if [ -e "${L}" ]; then echo "log exists; refusing to overwrite"
elif ! printf '%s\n' \
  "b9f9d4dd77752d61aa181e57758a3d1be98366ed652f9e2ea1259f3b67470cc9  ${D}/stage5_s5_19_s19_8_run.sh" \
  "894cea71de946a6d6e3978cd2cf213e049c8aef8c9840fe233b37a2c9fd68a00  ${D}/stage5_s5_19_s19_8_lib.sh" \
  "a28c89b521af3ebf45eba690207fe1f0bd19e3574fac9b11eba73e6817189b86  ${D}/stage5_s5_19_s19_8_check.py" \
  "811e0a4e6f32f3ce2a4295d65cce9b6f66062a6e3c6c5df39d52b29b029e9e6d  ${D}/stage5_s5_19_s19_7_lib.sh" \
  "b85c09cd761165acb9efb6e87f7318d46a0ea99f53423a8a44c71eb494674b3d  ${D}/stage5_s5_19_s19_7_check.py" \
  "c93a29223bec59a072c3003c55c1380c595ee1d7a8e6fdac06e41502203f5791  ${D}/stage5_s5_19_s19_6_check.py" \
  | sha256sum -c; then echo "outer tools differ from report 233.1; not started"
else
  bash ${D}/stage5_s5_19_s19_8_run.sh prepare --past none > "${L}" 2>&1; rc=$?; echo "exit=${rc}" >> "${L}"; tail -n 3 "${L}"
fi
```

**期待する結果：** 最後に`== S19-8 prepare: every stage, its check and both gates passed`と`exit=0`が出る。停止したときは`STOP: …`の行に停止の位置と理由が出る。どの場合も、自動の再実行と延長はしない。

### 236.3 報告する内容（実行後）

本チャットが読むのは、実行ログ、session（`.tmp/s5_19_s19_8/<UTC>_prepare/`）、共有summary（`.tmp/s5_19_verify/prepare/<UTC>/summary.json`）だけである。領域Aは読まない。

| 段階 | 報告する内容 |
| --- | --- |
| P1 | run ID、summary、期待値ファイルのSHA-256、`independent_past_hash: none_recorded`、検査4項目、pinsが変わっていないこと |
| P2 | run ID、summary、provenanceとcheckpointのSHA-256、epoch 20、検査9項目 |
| 共通 | 前後のgate、scriptとsourceのhash、終了code、所要時間 |
| 停止した場合 | 停止した位置、固定code、残ったprocess |

P1/P2の結果が受け入れられるまでは、pinsの記入（S8-2）に進まない。E1〜E4、実V3、GPU、正式学習は未承認である。J8-4（150分）についてのユーザーの了承は、S8-3の承認までに必要である。H4などの既存の留保と、internal_testの封印を維持する。

## 237. S8-1の結果：P1は通過、P2は開始の直後に停止（run IDの衝突）、外側の手順の修正（2026-11-09 JST）

ユーザーが§236の文書2件をcommitし、§236.2のコマンドでS8-1を実行した。本チャットは、ログ、session、共有summaryを静的に照合した（領域Aは開いていない）。

**結果：**
- P1は通過した。
- P2は、実データを読む前の段階で`parent_failed`（exit 2）で止まった。
- 原因はrun IDの衝突である。P1が0.03秒で終わったため、P2が同じUTCの秒に開始した。
- 外側の手順は想定どおりに止まった。自動の再実行はしていない。

外側の手順を修正した（固定sourceは変えていない）。**再実行には承認が必要なので、判断をお願いする**（§237.5）。

### 237.1 commitと実行の記録

| 項目 | 記録 |
| --- | --- |
| commit | `.tmp/log_261109_s236_commit.log`（SHA-256 `111ff574b5b5cce911216773f1e67ab9aab8e694393b8b3c1325632d722d09cc`）、`exit=0`、`clean: yes`。実行時のHEADは`3eb9c10`（ログの冒頭に記録） |
| 実行ログ | `.tmp/log_261109_s234_prepare.log`（SHA-256 `5d90d6e6a9e298d869872fa184b72630b120031d51df7ca2409e901e6ec8fbd0`）、`exit=1`。外側6ファイルのhashは§233.1と一致 |
| session | `.tmp/s5_19_s19_8/20261109T130858Z_prepare`（読取り専用） |
| gate（開始時） | すべて通過した。固定revisionとの差なし、98件一致、prepareの34件一致、J-1の環境（16行）、正式V1と正式V2 |
| gate（終了時） | P2の停止で実行手順が止まったので、実行していない |

### 237.2 P1（通過）

| 項目 | 値 |
| --- | --- |
| run | `20261109T130859Z`（共有：`.tmp/s5_19_verify/prepare/20261109T130859Z/summary.json`、読取り専用） |
| 状態 | `pass`、`failure_code: null`、launcherはexit 0、群の残り0、照合スクリプトは`ok` |
| 期待値ファイルのSHA-256（観測値） | `2c0187c7635ce23fe1d4e5506410df6153d902575f4cb0c12374e9c1b7f92775` |
| `independent_past_hash` | `none_recorded`（J8-2のとおり） |
| 検査4項目 | `path_matches_s5_18_launcher`、`train_stage5_takes_the_variable`、`teacher_rules_pinned`、`is_regular_file`がすべて真 |
| pins | `105ea7bb…39a4`、`pins_unchanged: true` |
| 記録とscript | `git_head` `3eb9c10`、`git_dirty: false`。scriptの3件は現在と一致 |
| 所要時間 | 0.032秒（子process） |

この値は観測値であり、S5-18の当時の同一性の証明ではない（K3、§235.2）。

### 237.3 P2（停止）と原因

**事実（ログと共有側）：**
- P2のlauncherの出力は`[P2] stopped parent_failed`の1行だけで、exit 2、群の残り0。
- 共有側には新しいディレクトリがない（照合スクリプトは`new_run_directories_0_not_1`）。
- P1もP2も、開始は13:08:59だった。

**原因（コードで確認）：**
1. launcherは、run IDを`rc.utc_stamp()`（UTCの秒、`%Y%m%dT%H%M%SZ`）で決める。
2. `supervise`の最初の処理が、共有のrunディレクトリを`exist_ok=False`で作ることである（`check_stage5_s5_19_prepare.py:325`）。
3. P1の`20261109T130859Z`がすでにあったので、ここで失敗した。`main`がこれを捕捉し、`parent_failed`、exit 2を返した。

**P2は実データを読んでいない（コードの順序による）：** privateディレクトリの作成（同327行）、workerの起動、pins、provenance、checkpointの読取りは、すべてこの後にある。そのため、P2のprivateディレクトリも作られていないはずである。ただし、領域Aは開かないので、直接は確かめていない。

**本チャットの見落とし：** §231の計画の時点で、run IDが秒単位であることは確かめていた。しかし、「P1には数秒かかる」と考えて、この問題を除外していた。合成確認はstubを使っていたので、実launcherが続けて同じ秒にrunを作る状況は確かめられなかった。

### 237.4 修正（外側の手順だけ）

| ファイル | 修正 | SHA-256（修正後） |
| --- | --- | --- |
| `stage5_s5_19_s19_8_lib.sh` | `s8_after_newest ROOT`を追加した。<br>・現在のUTCの秒が、共有rootにある最新のrun IDより後になるまで待つ（0.1秒ごとに、最長5秒）<br>・privateの領域は一覧しない。launcherはprivateと共有で同じrun IDを使うので、共有rootだけで判断できる<br>・時刻はそれ以降、増える一方なので、待った後に開始すれば既存のIDとは重ならない | `e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577` |
| `stage5_s5_19_s19_8_run.sh` | P1とP2の各段階、およびV3の開始の前に、`s8_after_newest`を呼ぶ。待っても空かなければ、開始せずに止まる（`run_id_second_not_free`） | `97792a639f3ef44f35bcaaaecfeb147214447b7f0158b11d3947298d9f460de3` |
| `stage5_s5_19_s19_8_lib_test.sh` | 4件を追加した（計22件）。<br>・rootがない場合<br>・現在の秒が使われている場合<br>・未来のIDがある場合（5秒後に拒否）<br>・時間のかからない2段階：実launcherと同じく、秒の名前でディレクトリを作り、既存ならexit 2にするstubで、2つのIDが得られる | `5c9edf12fe27b58026ee92acfa731431cc231d258b1069dac2ac62ed1a1f3798` |
| 照合スクリプト、gate確認、check test、S19-7のlib | 変更なし | §233.1と同じ |

本チャットの確認は`bash -n`だけである。

### 237.5 判断をお願いする点

1. **修正の再監査。** 修正後のlib testは、実機で再実行する（§237.6）。
2. **再実行の方法。** §235.3の承認は「P1→P2を各1回」だったので、どの方法でも新たな承認が必要である。

| 案 | 内容 | 長所と短所 |
| --- | --- | --- |
| **A（推奨）** | `prepare --past none`をもう一度実行する（P1が2回目、P2が1回目） | ・コードを増やさない。正式の経路がそのまま通る<br>・P1の読取りは1ファイルのhashだけ（0.03秒）なので、追加の読取りは小さい<br>・2回目のP1のhashが1回目（`2c0187c7…2775`）と一致することを、観測値の安定性の記録として報告できる<br>・短所：P1の実読取りが2回になる |
| B | 受入済みのP1を前提にして、P2だけを実行するmodeを追加する | ・P1を読み直さない<br>・短所：新しい経路とgate（P1の記録を前提として照合する部分）、その合成確認が必要になる |

どちらの案でも、1回目のP1の記録は保持し、置き換えない。P2の停止も記録として残す。閾値と期待値は変えない。

### 237.6 修正後のlib testの再実行（実機、CPU、ダミーprocessだけ）

本節を含むcommitの後に実行する。

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_$(date +%y%m%d)_s237_lib_test.log
if [ -e "${L}" ]; then echo "log exists; refusing to overwrite"; else
  { echo "== tool hashes"; sha256sum ../docs/stage5/s5-19/stage5_s5_19_s19_8_* ../docs/stage5/s5-19/stage5_s5_19_s19_7_lib.sh
    echo "== lib test"; bash ../docs/stage5/s5-19/stage5_s5_19_s19_8_lib_test.sh; echo "lib_test exit=$?"
  } > "${L}" 2>&1; tail -n 4 "${L}"
fi
```

**期待：** `lib_test: 22 passed, 0 failed`、`lib_test exit=0`。

pinsの記入（S8-2）、E1〜E4、実V3、GPU、正式学習は未承認である。P1/P2の結果が受け入れられる前に、pinsには進まない。H4などの既存の留保と、internal_testの封印を維持する。

## 238. 修正のcommitとlib testの再実行の結果（2026-11-09 JST）

ユーザーが§237の5ファイルをcommitし、§237.6のlib testを実機で再実行した（CPU、ダミーprocessだけ）。本チャットはログを静的に照合した。**22件すべてpassした。**

| 項目 | 記録 |
| --- | --- |
| commit | `.tmp/log_261109_s237_commit.log`（SHA-256 `9e21e7af2d0e0d967b33f6a900681eda6d909acc22f90615f08aeb6dca7fa043`）、`exit=0`。<br>・commitは`c82506d`（親`3eb9c10`）で、中身は予定の5件だけ<br>・toolのhashは§237.4と同じ（照合スクリプト、gate確認、check testは§233.1のまま。S19-7のlibは`811e0a4e…`）<br>・pinsは`105ea7bb…39a4`（未記入）<br>・固定revisionからの`Stage5/`の差はなく、`clean: yes` |
| lib test | `.tmp/log_261109_s237_lib_test.log`（SHA-256 `50a6458c2b25e039071feffe5878ef84b6ccdb8719e4db4b780903b30fef4cca`）。冒頭のtoolのhashは§237.4と同じ。**`lib_test: 22 passed, 0 failed`、exit 0。**<br>・既存の18件はすべてpass<br>・追加の4件（`after_newest:`）もすべてpass：rootがない場合、使われている秒を過ぎるまで待つ場合、未来のIDを5秒後に拒否する場合、時間のかからない2段階が2つのrun IDを得る場合（今回の失敗の再現） |

### 238.1 判断をお願いする点（§237.5の再掲）

1. **修正の再監査。** 外側の手順の版は、run `97792a63…0de3`、lib `e7dccba3…d577`、照合スクリプト `a28c89b5…9b86`、S19-7のlib `811e0a4e…9e6d`、S19-7の照合スクリプト `b85c09cd…4b3d`、S19-6の照合スクリプト `c93a2922…5791`である。
2. **再実行の方法。** 案A（推奨）：`prepare --past none`の再実行（P1が2回目、P2が1回目）。案B：P2だけのmodeを追加する。

承認が得られたら、本節の後の文書commitを経て、修正後の版のhashを照合してから開始するコマンドを提出する。

P1/P2の再実行、pinsの記入（S8-2）、E1〜E4、実V3、GPU、正式学習は未承認である。H4などの既存の留保と、internal_testの封印を維持する。

## 239. 管理回答：S236〜S238監査・修正受入と案Aの再実行承認（2026-11-09 JST）

### 239.1 監査結果

**P1の観測結果、外側手順の修正と合成22件の合格を受け入れる。S8-1全体はP2未完了のため完了とはしない。**

- commit `3eb9c10`、修正commit `c82506d`、結果記録commit `cfe142c`を確認。監査開始時はclean、固定revision `75b794d`からStage5の差はない。pins・固定prepare launcher・比較規則は変わっていない。
- S237／S238記載のcommitログ2件・実行ログ・再検査ログの計4件のSHA-256を再計算し全一致。失敗sessionの13ファイルのhash、合成再検査ログ掲載toolの現行hashも一致した。
- P1 run `20261109T130859Z`はpass、4 checksが真、`none_recorded`、pins不変、実行HEAD・script記録が整合する。観測した期待値ファイルのhashは`2c0187c7635ce23fe1d4e5506410df6153d902575f4cb0c12374e9c1b7f92775`。P1単体の観測結果として保持し、S5-18当時の同一性の証明やpinsの承認とは扱わない。
- P2は同じ13:08:59に起動し、`parent_failed`・exit 2、新しい共有runなし。`supervise()`は共有run作成の後にprivate領域作成・worker起動を行う。保存記録とコード順序はrun ID衝突による読取り前停止という説明に整合する。private領域は確認していないため、その不在を直接観測したとは述べない。
- 外側はexit 1で停止、終了gate未実施、launcher群の残り0。これは全工程の成功ではない。初回P1とP2停止の記録をそのまま保持する。
- 修正後のlib testは既存18件＋追加4件＝22件すべてpass、exit 0。短時間の2段階が別run IDを得るcaseも通過。変更したshell 3件の`bash -n`も問題なし。変更のないcheckerの52件を改めて実行する要求はしない。

管理側は共有summary・ログ・コードの静的確認とhash・構文確認のみを行った。実データ、領域A、期待値ファイル、checkpointを開かず、合成検査も再実行していない。

### 239.2 秒待ち修正の適用範囲

`s8_after_newest`をP1／P2・V3の起動前へ入れる修正は、今回の逐次実行で同じUTC秒を再利用した問題への対策として受け入れる。既存runの削除・上書きや固定launcherの変更をせず、空くまで待ち、空かなければ停止する方針を維持する。

ただしS237.4の「時刻はそれ以降、増える一方」「既存IDとは重ならない」は保証を広く述べすぎている。UTC時計は巻戻り得るし、他processの同時作成を排他していない。共有rootの一覧からprivate領域のあらゆる衝突を排除できるわけでもない。**今回の再実行は同じ領域を使うprepare／V3を並行実行しないことを条件とする。** 既存ID拒否は最終防護として残し、再び衝突・時刻異常・一覧取得異常があれば停止して報告する。今回、一般的な並行実行対応の追加開発は要求しない。

### 239.3 S238.1への回答：案A採用と追加1回の承認

**案Aを採用し、修正済み`prepare --past none`によるP1→P2の追加1回を承認する。** P1は2回目の実読取り、P2は2回目の起動試行で、前回は読取り前停止だった。P2だけの新modeは追加しない。これは修正を確認したうえでの明示的な再実行承認であり、自動再試行を認めるものではない。

開始条件・記録は次のとおり。

1. 本回答・状態・秒待ちの保証範囲を文書へ同期し、commitしてcleanにする。固定source、pinsは変更しない。
2. S238.1の版を使う。runは`97792a639f3ef44f35bcaaaecfeb147214447b7f0158b11d3947298d9f460de3`、libは`e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577`。残り4ファイルはS238.1どおりである。**S236.2の古いhashを含むコマンドをそのまま使わず**、修正版の照合コマンドを提出する。
3. 初回ログ名は再利用しない。新しいログ・session・runへ保存し、旧P1・P2停止記録を変更しない。前後gate、単独実行、P1不合格時のP2非起動を維持する。
4. 読取り対象・出力境界・内部10分／外側900秒・終了猶予60秒はS235の承認範囲を維持する。失敗・中断・時間超過時は停止し、この追加1回の後にさらに自動再実行しない。
5. P1の2回目のhashを初回と比較して報告する。一致しても2観測時点間の不変を示すにとどまり、過去の独立hashやS5-18当時の証明に昇格させない。不一致なら期待値を採用・更新せず、pins工程を止めて報告する。
6. P2のprovenance・checkpoint hash、epoch・checks、全工程の前後gateと終了codeを受領後、S8-1全体の受入とpins工程への移行を別途判断する。

### 239.4 ユーザー判断・承認境界

**今回の案A採用・限定再実行について、追加のユーザー判断は不要。** 既承認の対象・CPU読取り範囲を保ち、今回の修正確認に基づき管理側で追加1回を承認した。開始条件を満たした後、ユーザーが実機で実行する。管理側ではcommit・再実行を行っていない。

pins記入・digest採用、E1〜E4、実V3、GPU、正式学習は未承認。J8-4の150分予算は後続S8-3承認までの確認事項で、今回のCPU再実行には影響しない。S19-5〜S19-7完了、H4等の既存留保、再推論前の必須確認、internal_test封印を維持する。

## 240. §239の同期とS8-1の追加1回の実行手順（2026-11-09 JST）

§239を受け、報告書と管理書（版163）を同期した。**コード、固定source、pinsは変更していない。** 使うのは§238.1の版である。追加の1回はまだ実行していない。

### 240.1 秒待ちの修正の保証範囲（§237.4の訂正）

§237.4の「時刻はそれ以降、増える一方」「既存のIDとは重ならない」は、言い過ぎだった。次のように改める。

- `s8_after_newest`は、実行手順がP1、P2、V3を**1つずつ順に**起動するとき、直前のrunと同じUTCの秒を再び使うことを防ぐ対策である。
- 次のことは保証しない。
  - UTCの時計の巻戻りへの対処
  - 別のprocessが同時にrunを作ることの排他
  - 共有rootの一覧だけで、private領域の衝突をすべて除くこと
- **同じ領域を使うprepareとV3を、並行して実行しない**（§239.2）。最後の防護は、launcher自身の「既存のIDを拒否する」動作である。衝突、時刻の異常、一覧の取得の異常があれば、止めて報告する。

### 240.2 開始の条件（§239.3）

- 本節を含む文書2件をcommitし、cleanであることを確かめる。
- 外側の6ファイルを、§238.1のhashで照合する。§236.2のコマンドは使わない。
- 新しいログ名（`s240_prepare`）を使う。sessionとrunは、実行手順が新しく作る。初回の記録（P1 `20261109T130859Z`、session `20261109T130858Z_prepare`）は変更しない。
- 並行して実行しないこと：開始の前に、S19-8の実行手順、prepareのlauncher、V3のlauncherが動いていないことを`pgrep`で確かめる（読取りだけで、何も止めない）。
- 読取りの対象、出力の境界、上限（launcher内部10分、外側900秒、猶予60秒）は、§235.3のとおりとする。

### 240.3 実行のコマンド（P1→P2、追加の1回、CPU）

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_$(date +%y%m%d)_s240_prepare.log
D=../docs/stage5/s5-19
if [ -e "${L}" ]; then echo "log exists; refusing to overwrite"
elif pgrep -af 'stage5_s5_19_s19_8_run\.sh|check_stage5_s5_19_(prepare|v3)\.(sh|py)'; then echo "a S19-8 run, prepare or V3 is running; not started"
elif ! printf '%s\n' \
  "97792a639f3ef44f35bcaaaecfeb147214447b7f0158b11d3947298d9f460de3  ${D}/stage5_s5_19_s19_8_run.sh" \
  "e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577  ${D}/stage5_s5_19_s19_8_lib.sh" \
  "a28c89b521af3ebf45eba690207fe1f0bd19e3574fac9b11eba73e6817189b86  ${D}/stage5_s5_19_s19_8_check.py" \
  "811e0a4e6f32f3ce2a4295d65cce9b6f66062a6e3c6c5df39d52b29b029e9e6d  ${D}/stage5_s5_19_s19_7_lib.sh" \
  "b85c09cd761165acb9efb6e87f7318d46a0ea99f53423a8a44c71eb494674b3d  ${D}/stage5_s5_19_s19_7_check.py" \
  "c93a29223bec59a072c3003c55c1380c595ee1d7a8e6fdac06e41502203f5791  ${D}/stage5_s5_19_s19_6_check.py" \
  | sha256sum -c; then echo "outer tools differ from report 238.1; not started"
else
  bash ${D}/stage5_s5_19_s19_8_run.sh prepare --past none > "${L}" 2>&1; rc=$?; echo "exit=${rc}" >> "${L}"; tail -n 3 "${L}"
fi
```

**期待する結果：** 最後に`== S19-8 prepare: every stage, its check and both gates passed`と`exit=0`が出る。失敗、中断、時間超過のときは止まる。この追加の1回の後に、さらに自動で再実行することはしない（§239.3-4）。

### 240.4 報告する内容（実行後）

- **P1（2回目）：** run ID、summary、検査4項目、`none_recorded`。期待値ファイルのhashを初回の`2c0187c7…2775`と比べる。
  - 一致した場合：2つの観測時点の間で変わっていない、とだけ述べる。過去の独立hashや、S5-18の当時の証明とは扱わない。
  - 一致しない場合：値を採用も更新もせず、pinsの工程を止めて報告する。
- **P2：** run ID、summary、provenanceとcheckpointのSHA-256、epoch 20、検査9項目。
- **共通：** 前後のgate、終了code、所要時間。
- **その後：** S8-1全体の受入と、pinsの工程（S8-2）へ移るかどうかは、管理側が別に判断する。

pinsの記入、digestの採用、E1〜E4、実V3、GPU、正式学習は未承認である。J8-4（150分）についてのユーザーの了承は、S8-3の承認までに必要である。H4などの既存の留保と、internal_testの封印を維持する。

## 241. S8-1の追加1回の結果：P1・P2とも通過（2026-11-09 JST）

ユーザーが§240の文書2件をcommitし、§240.3のコマンドでS8-1の追加1回を実行した。本チャットは、ログ、session、共有summaryを静的に照合した（領域Aは開いていない）。**開始と終了のgateを通過し、P1、P2とも通過した。終了codeは0である。** 初回の記録（P1 `20261109T130859Z`、session `20261109T130858Z_prepare`）は変わっていない（P1初回のsummaryは`344dfc20…f9b7`）。

### 241.1 commitと実行の記録

| 項目 | 記録 |
| --- | --- |
| commit | `.tmp/log_261109_s240_commit.log`（SHA-256 `f99d3bcfa26fe2a97765cf5ac729f19dab1a3887191730116af8b455323f6b11`）、`exit=0`、`clean: yes`。commitは`6bf22e4`（親`cfe142c`） |
| 実行ログ | `.tmp/log_261109_s240_prepare.log`（SHA-256 `386a10a4d9c0b4966ce8c6cbb4a5efa3720273079a00282db346061c69b2d505`）、`exit=0`。外側6ファイルのhashは§238.1と一致。実行時のHEADは`6bf22e4` |
| session | `.tmp/s5_19_s19_8/20261109T134937Z_prepare`（読取り専用、17ファイル） |
| gate（開始時と終了時） | どちらも同じ結果だった：固定revisionとの差なし、98件一致、prepareの34件一致、J-1の環境（16行）、正式V1と正式V2が変わっていない、clean |
| 時間 | 13:49:37〜13:49:41 UTC。P1は13:49:38、P2は13:49:39に開始した（秒待ちによって、run IDが別になった） |
| process群 | P1、P2とも、残り0。launcherより後まで残ったprocessはない |

### 241.2 P1（2回目）

| 項目 | 値 |
| --- | --- |
| run | `20261109T134938Z`（summary `36d6e2ac…b1e2`） |
| 状態 | `pass`、`failure_code: null`、exit 0、照合`ok` |
| 検査4項目 | すべて真 |
| `independent_past_hash` | `none_recorded` |
| 期待値ファイルのSHA-256 | `2c0187c7635ce23fe1d4e5506410df6153d902575f4cb0c12374e9c1b7f92775` |
| 初回との比較 | **一致した**（初回は13:08:59、2回目は13:49:38） |
| pins | `105ea7bb…39a4`、`pins_unchanged: true` |
| 記録 | `git_head` `6bf22e4`、`git_dirty: false`、scriptの3件は現在と一致。0.032秒 |

一致は、2つの観測時点の間でファイルが変わっていないことを示すだけである。過去の独立hashでも、S5-18の当時の同一性の証明でもない（§239.3-5）。

### 241.3 P2

| 項目 | 値 |
| --- | --- |
| run | `20261109T134939Z`（summary `88d433e2…0784`） |
| 状態 | `pass`、`failure_code: null`、exit 0、照合`ok` |
| 検査9項目 | `contract_resolved`、`provenance_loaded`、`entry_unique_for_epoch`、`file_name_matched`、`checkpoint_sha256_matched`、`run_contract_matched`、`not_an_s5_19_checkpoint`、`checkpoint_epoch_matched`、`config_matched`がすべて真 |
| provenanceのSHA-256 | `aac5cc6e4c756069080d99bdc56c856279fde6516d5c2203d01aeaf1cccbad13` |
| checkpointのSHA-256 | `92514ec0d14098e9099d1222e38b36ce329878c47d5ca3a3c3e5481554b1779b` |
| epoch | 20 |
| pins | `105ea7bb…39a4`、`pins_unchanged: true` |
| 記録 | `git_head` `6bf22e4`、`git_dirty: false`。0.767秒 |

**補足（文書との照合）：**
- checkpointのSHA-256は、provenanceのepoch 20の項目（`checkpoint_entry`）と一致した（`checkpoint_sha256_matched`）。provenanceの契約による検証（`verify_checkpoint`、`verify_run_contract`）も通った。
- S5-18のconfigは、V3の固定値（`S5_18_CONFIG`）と一致した。
- S5-18の報告書§15.10.2には、arm Aの`run_provenance_sha256`が先頭8桁（`aac5cc6e…`）で記録されている。今回の値と先頭8桁は一致する。ただし8桁だけなので、補助的な整合の記録にとどまる。
- checkpointのhashについて、それより前の記録は、文書の検索では見つからなかった。

### 241.4 判断をお願いする点

1. **S8-1全体の受入**
2. **期待値ファイルの観測hashを、今後の基準として採用するかどうか**（K3。過去の独立hashはない、という限界を明示したうえで）
3. **S8-2（pinsの記入）への移行**

S8-2に移る場合、記入する値の案は次のとおりである（4e-4計画§10.2）。

| 区分 | 値 |
| --- | --- |
| `v1` | `run_id` `20261108T153247Z`、`summary_sha256` `016a332d3049d57a1fe4c936664b9e6c732ef3f59afe45e99098679cf419950d` |
| `v2` | `run_id` `20261109T015726Z`、`summary_sha256` `295b39621065b0ad04953a04588c3544f40dcb3421c40943503b2f89230ff619` |
| `teacher_expected` | `sha256` `2c0187c7635ce23fe1d4e5506410df6153d902575f4cb0c12374e9c1b7f92775`、`independent_past_hash` `none` |
| `s5_18_checkpoint` | `sha256` `92514ec0d14098e9099d1222e38b36ce329878c47d5ca3a3c3e5481554b1779b`、`epoch` 20、`file_name` `checkpoint_epoch_0020.pt`、`provenance_sha256` `aac5cc6e4c756069080d99bdc56c856279fde6516d5c2203d01aeaf1cccbad13` |
| `status`、`approval_report_section` | `approved`と、承認を記録する節の番号（管理側が決める） |

`approval_report_section`が決まるまでは、完成したバイト列もdigestも決まらない。承認の節番号を管理側が示した後に、次の順で進める（§232.3-3）。
1. ユーザーが記入する。
2. 本チャットが照合スクリプト（`pins`）の確認手順を出す。
3. ユーザーが`sha256sum`の値を提出する。
4. 管理側がdigestを承認する。

pinsは、まだ記入も承認もしていない。

pinsの実値とdigest、E1〜E4、実V3、GPU、正式学習は未承認である。J8-4（150分）についてのユーザーの了承は、S8-3の承認までに必要である。H4などの既存の留保と、internal_testの封印を維持する。

## 242. 管理回答：S240〜S241監査・S8-1受入とS8-2移行（2026-11-09 JST）

### 242.1 S8-1全体の受入（S241.4-1）

**承認した追加1回の結果を受け入れ、S8-1を完了とする。** P1 `20261109T134938Z`とP2 `20261109T134939Z`を今回の完了証跡とし、初回P1とP2停止の記録も保持する。

| 対象 | 管理側の確認結果 |
| --- | --- |
| commit・固定境界 | 実行時commit `6bf22e4f2ba9c4b81b273b1422d4d4aef24a72ee`と結果記録commit `09f5452`を確認。監査開始時clean、固定revision `75b794d`からStage5の差なし。pinsは未記入 |
| ログと保存記録 | commitログ `f99d3bcf…6b11`、実行ログ `386a10a4…d505`を再計算しS241と一致。実行ログ掲載28件（外側tool・基準記録等11件、session17件）のhashは全一致 |
| 開始・終了gate | statusとStage5差分は空、候補98件のpath集合と全OK、J-1環境部分の一致を保存記録から照合。prepare34件と正式V1／V2の照合もログで成功を確認 |
| P1 | summary hash `36d6e2acc95306281c04f23207a8732e5f994c616e75a0b343e514fdc683b1e2`。pass、4 checks成功、`none_recorded`、pins不変、script3件のhash一致。exit 0、群の残り0 |
| P2 | summary hash `88d433e2bc831269900f0772c9ba41153a4484600525aba2c9a7d8fe69480784`。pass、9 checks成功、epoch20、pins不変、script3件のhash一致。exit 0、群の残り0 |
| 初回記録・run分離 | 初回P1 summaryは`344dfc20…f9b7`で保持。今回P1とP2は別のUTC秒・別runで成功。全体exit 0、終了gate成功を確認 |

確認したのは共有summary・session・ログ・repositoryだけである。P2の契約・checkpoint検証は、固定scriptに対応する実機の成功記録を根拠とする。管理側ではprivate provenance・checkpoint・期待値ファイル・H5を再読取りしておらず、実行やGPU検証も行っていない。

### 242.2 期待値hashの採用（S241.4-2、K3）

**`2c0187c7635ce23fe1d4e5506410df6153d902575f4cb0c12374e9c1b7f92775`を、今後の検査で同一ファイルを要求するための基準として採用する。** P1の既存用途・規則・ファイル確認が通り、ユーザーから独立した過去hashがないとの回答を受けたうえで、K3に従って管理側が明示的に受け入れる。

- `independent_past_hash`はpins・P1結果とも文字列`none_recorded`とする。P1のCLI引数だけが`none`である（§245で訂正）。
- 初回と今回のhash一致は、2つの観測時点でバイト列が一致したことを示す。厳密には途中に変更して戻された可能性まで排除せず、「区間中ずっと不変だった」とは証明しない。
- S5-18当時の同一性、期待値の内容・役割の結合、`bound_to`の確認を済ませたことにはしない。期待値の再生成・検査結果を使った値の調整も承認しない。
- P2のprovenance／checkpoint hash・epoch20も、受け入れた共有検証結果に基づく固定値として採用する。過去のprovenance先頭8桁との一致は補助情報にとどめる。

### 242.3 S8-2への移行・pins記入の指定（S241.4-3）

**S8-2のpins記入・完成ファイルの提出を承認する。** 記入する4区分の値はS241.4の表をそのまま採用し、以下のとおりとする。

| 項目 | 記入値 |
| --- | --- |
| `schema` | `s5_19_real_pins_v1`（変更しない） |
| `status` | `approved` |
| `approval_report_section` | **文字列`242`** |
| `v1` | run `20261108T153247Z`、summary hash `016a332d3049d57a1fe4c936664b9e6c732ef3f59afe45e99098679cf419950d` |
| `v2` | run `20261109T015726Z`、summary hash `295b39621065b0ad04953a04588c3544f40dcb3421c40943503b2f89230ff619` |
| `teacher_expected` | hashは§242.2、`independent_past_hash`は`none_recorded`（§245で訂正） |
| `s5_18_checkpoint` | hash `92514ec0d14098e9099d1222e38b36ce329878c47d5ca3a3c3e5481554b1779b`、epochは整数20、file_nameは`checkpoint_epoch_0020.pt`、provenance hash `aac5cc6e4c756069080d99bdc56c856279fde6516d5c2203d01aeaf1cccbad13` |

現時点で承認したのは記入値と提出作業であり、**完成pins全体のdigestは未提出・未承認**である。ファイル内の`approved`や節番号だけでは使用許可にならない。

次の順序で進める。

1. ユーザーが`checks/real_h5/s5_19_real_pins.json`を上記で記入する。pathやidentityを加えず、固定コード・候補一覧は変更しない。
2. 実装チャットが完成内容を静的に照合し、標準libraryだけを使う外側checkerの`pins`確認手順を提示する。ユーザーが確認結果と`sha256sum`の64桁を提出する。この段階のchecker通過は承認の代わりではない。
3. 管理側が完成内容と全体hashを確認し、**本節へ§242.5としてdigest承認を追記する。** その際もpins中の`approval_report_section: "242"`は変更せず、承認節番号の変更によるdigestの再変化を避ける。
4. digest承認後にpins専用commitを行い、承認記録・管理書同期もcommitする。S8-3開始前に全体clean、正確にpins1 pathだけが固定revisionと異なること、残り97件一致、承認済みdigest一致を確認する。実行時に現在のpinsからdigestを自動採用しない。

本回答ではpins自体を編集していない。S8-2の固定完了もまだ宣言しない。旧4e-4結果は当時の未記入pinsに結び付けて保持し、記入後のpinsで実行済みとは扱わない。

### 242.4 ユーザー判断と次の承認境界

**S8-1の受入、K3に基づく値の採用、S8-2の記入・提出について、追加のユーザー判断は不要。** 次は上記の記入と完成digestの提出である。

J8-4のV3本体150分＋終了要求後60秒でKILL（回収・前後処理は別）へのユーザー了承は、S8-3実行承認までに必要であり、今回のpins記入とは分ける。E1〜E4、実V3、GPU、正式学習は引き続き未承認。H4等の既存留保、再推論前の必須確認、internal_test封印を維持する。

### 242.5 完成pins全体のdigest承認（2026-11-10 JST追記、§248）

**提出された完成pinsの内容と、次の全体SHA-256を承認する。** 対象は`Stage5/checks/real_h5/s5_19_real_pins.json`、738 bytesである。

```text
7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690
```

実ファイルが§243.4の訂正版とバイト単位で一致し、§242.2〜3（§245の訂正を含む）の値、共有検証記録および§247のログと整合することを確認した。`approval_report_section`は文字列`242`のままとし、本追記のためのpins再編集は不要。使用時は上記承認値を明示し、実ファイルから承認値を自動採用しない。

この承認により、pins専用commitと承認記録・管理書同期のcommitへ進める。**S8-2の固定完了はcommit後のclean・固定境界・97件一致・digest一致の確認後とする。** 本承認はE1〜E4、実V3、GPU、正式学習の実行承認を含まない。監査の詳細と後続条件は§248を参照。

## 243. §242の同期、`independent_past_hash`の値の訂正依頼、pinsの記入手順（2026-11-09 JST）

§242を受け、報告書と管理書（版165）を同期した。S8-2の記入の準備で、完成内容を本番の読込み側と照合した。その結果、**§242.3の`teacher_expected.independent_past_hash`＝`none`は、本番の読込み側が受け付けない値である**ことが分かった。原因は、本チャットの§241.4の表の誤りである。値の訂正をお願いする（§243.2）。**pinsはまだ記入していない。**

### 243.1 §242の同期

- S8-1を完了とした（P1 `20261109T134938Z`、P2 `20261109T134939Z`）。初回の記録は保持する。
- 期待値ファイルのhash `2c0187c7…2775`を、K3に基づく基準として採用した。2つの観測時点での一致にとどまり、S5-18の当時の同一性、内容、`bound_to`の確認にはならない。
- P2のhashとepoch 20を、固定値として採用した。provenanceの先頭8桁の一致は、補助的な情報である。
- S8-2の記入と提出が承認された。完成したpins全体のdigestは、まだ承認されていない。

### 243.2 値の不整合（訂正の依頼）

| 項目 | 内容 |
| --- | --- |
| 本番の定義 | `stage5/s519/input_check.py:56`の`PINS_SECTIONS`は、`teacher_expected.independent_past_hash`に`("matched", "none_recorded")`のどちらかを要求する。pinsに入れるのはP1の**結果**であり、P1の**引数**（`none`または64桁）ではない |
| `none`のままにした場合 | ・V3：`teacher_expected`を必須にしていないので、通ってしまう<br>・E4（`input_check`）：`teacher_expected`を必須にしているので、`input_check_pins_invalid`で止まる<br>・つまり、V3の後になって初めて不整合が表に出る |
| 原因 | §241.4の表で、本チャットがP1の引数の値（`none`）を書いた。外側の照合スクリプトの`pins`確認も「`none`または64桁」を受け付けており、本番とずれていた（§233.3）。check testもその値で作っていた |
| **依頼** | §242.3の`independent_past_hash`を、**`none_recorded`に訂正する**こと。P1の結果（`none_recorded`）とも一致する。ほかの値と`approval_report_section`の`"242"`は変えない |

### 243.3 照合スクリプトの修正（外側だけ）

| ファイル | 修正 | SHA-256（修正後） |
| --- | --- | --- |
| `stage5_s5_19_s19_8_check.py` | `pins`は、`independent_past_hash`が本番と同じ`("matched", "none_recorded")`のどちらかであることを要求する | `9ea7e377ffcbdc5b4e7313021db41fc7974148d3104b2216bea69bb408c4c4fb` |
| `stage5_s5_19_s19_8_check_test.py` | 基準の合成pinsを`none_recorded`にした。拒否のcaseを2件追加した（`none`、64桁）。計54件 | `5d00757ec2fa79dd0d70d8a1ba962428c244a2bea5a4b03bb55f696c0a059ea0` |

実行手順（`run`、`lib`）は変えていない。本チャットの確認は`py_compile`だけである。check testは、実機で再実行する（§243.5の手順1）。

### 243.4 完成したpinsの内容（訂正を前提にした案）

既存のファイルの書式（2空白のindent、区分ごとに1行、最後に改行）を保つ。738 bytes。

```json
{
  "schema": "s5_19_real_pins_v1",
  "status": "approved",
  "approval_report_section": "242",
  "v1": {"run_id": "20261108T153247Z", "summary_sha256": "016a332d3049d57a1fe4c936664b9e6c732ef3f59afe45e99098679cf419950d"},
  "v2": {"run_id": "20261109T015726Z", "summary_sha256": "295b39621065b0ad04953a04588c3544f40dcb3421c40943503b2f89230ff619"},
  "teacher_expected": {"sha256": "2c0187c7635ce23fe1d4e5506410df6153d902575f4cb0c12374e9c1b7f92775", "independent_past_hash": "none_recorded"},
  "s5_18_checkpoint": {"sha256": "92514ec0d14098e9099d1222e38b36ce329878c47d5ca3a3c3e5481554b1779b", "epoch": 20, "file_name": "checkpoint_epoch_0020.pt", "provenance_sha256": "aac5cc6e4c756069080d99bdc56c856279fde6516d5c2203d01aeaf1cccbad13"}
}
```

このバイト列のSHA-256は、**`7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690`**になる（本チャットがscratchpadの同じ内容で計算した値）。ユーザーが記入した後の`sha256sum`は、これと一致するはずである。digestの承認は、管理側が§242.5に記録する。

### 243.5 手順

1. **今すぐ（ユーザー）：** 文書2件と照合スクリプトの2件をcommitし、check testを実機で再実行する（CPU、合成の記録だけ。期待は`cases: 54`、`failed: 0`）。
2. **管理側：** §243.2の訂正（`none_recorded`）を確認し、記入を指示する。
3. **管理側の指示の後（ユーザー）：** §243.6のコマンドでpinsを記入し、確かめる。**commitはしない**（§242.3-4：digestの承認の後に、pinsだけをcommitする）。
4. **ユーザー：** 確認のログを提出する。本チャットが照合し、管理側がdigestを承認する（§242.5）。

### 243.6 pinsの記入と確認のコマンド（手順3。管理側の訂正の後に実行）

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_$(date +%y%m%d)_s243_pins.log
F=checks/real_h5/s5_19_real_pins.json
DIGEST=7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690
C=../docs/stage5/s5-19/stage5_s5_19_s19_8_check.py
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
if [ -e "${L}" ]; then echo "log exists; refusing to overwrite"
elif [ "$(sha256sum "${F}" | cut -d' ' -f1)" != "105ea7bb6fad46bccd050d412e5248700acafa4a8b344dab62455e5195ca39a4" ] || [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "pins are not the unfilled file, or the tree is not clean; not written"
else
  cat > "${F}" <<'PINS'
{
  "schema": "s5_19_real_pins_v1",
  "status": "approved",
  "approval_report_section": "242",
  "v1": {"run_id": "20261108T153247Z", "summary_sha256": "016a332d3049d57a1fe4c936664b9e6c732ef3f59afe45e99098679cf419950d"},
  "v2": {"run_id": "20261109T015726Z", "summary_sha256": "295b39621065b0ad04953a04588c3544f40dcb3421c40943503b2f89230ff619"},
  "teacher_expected": {"sha256": "2c0187c7635ce23fe1d4e5506410df6153d902575f4cb0c12374e9c1b7f92775", "independent_past_hash": "none_recorded"},
  "s5_18_checkpoint": {"sha256": "92514ec0d14098e9099d1222e38b36ce329878c47d5ca3a3c3e5481554b1779b", "epoch": 20, "file_name": "checkpoint_epoch_0020.pt", "provenance_sha256": "aac5cc6e4c756069080d99bdc56c856279fde6516d5c2203d01aeaf1cccbad13"}
}
PINS
  { echo "== HEAD"; git rev-parse HEAD
    echo "== pins"; sha256sum "${F}"; wc -c < "${F}"; cat "${F}"
    echo "== expected digest ${DIGEST}"; [ "$(sha256sum "${F}" | cut -d' ' -f1)" = "${DIGEST}" ] && echo "digest: as expected" || echo "digest: DIFFERENT"
    echo "== status (expected: only the pins file)"; git status --porcelain --untracked-files=all; echo "(end)"
    echo "== outer checks (not the approval)"
    "${PY}" -I "${C}" pins --file "${F}" --approved "${DIGEST}"; echo "pins exit=$?"
    "${PY}" -I "${C}" candidates_pins --approved "${DIGEST}"; echo "candidates_pins exit=$?"
    echo "== production loader, every section required"
    env -i PATH="${PATH}" HOME="${HOME}" CUDA_VISIBLE_DEVICES= "${PY}" -I -c "
import sys; sys.path.insert(0, '.')
from stage5.s519 import input_check as ic
pins, digest = ic.load_pins('${F}', require=('v1', 'v2', 'teacher_expected', 's5_18_checkpoint'), approved_sha256='${DIGEST}')
print('load_pins ok', digest)"; echo "load_pins exit=$?"
  } > "${L}" 2>&1; tail -n 8 "${L}"
fi
```

**期待：**
- `digest: as expected`
- 状態はpinsの1ファイルだけが変更（` M checks/real_h5/s5_19_real_pins.json`）
- `pins exit=0`、`candidates_pins exit=0`
- `load_pins ok 7cfaf437…`、`load_pins exit=0`

外側の確認と本番の読込みの通過は、承認の代わりにはならない（§242.3-2）。

E1〜E4、実V3、GPU、正式学習は未承認である。J8-4（150分）についてのユーザーの了承は、S8-3の承認までに必要である。H4などの既存の留保と、internal_testの封印を維持する。

## 244. 照合スクリプトの修正のcommitとcheck testの再実行の結果（2026-11-09 JST）

ユーザーが§243の4ファイルをcommitし、check testを実機で再実行した（CPU、合成の記録だけ）。本チャットはログを静的に照合した。**54件すべてpassした。** pinsは未記入のままである。

| 項目 | 記録 |
| --- | --- |
| commit | `.tmp/log_261109_s243_commit.log`（SHA-256 `6a0121293db4d430cdcb0f507c0ea6ecb7a07f4c398098ccffcb04498b4f8782`）、`exit=0`。<br>・commitは`9f36564`（親`09f5452`）で、中身は予定の4件だけ<br>・照合スクリプトとcheck testのhashは§243.3と同じ。実行手順、関数、gate確認、lib testは§238.1のまま<br>・pinsは`105ea7bb…39a4`（未記入）<br>・固定revisionからの`Stage5/`の差はなく、`clean: yes` |
| check test | `.tmp/log_261109_s243_check_test.log`（SHA-256 `ef507c7d7f91b68ed3e01d6de3768bf6cd1fbc28330d9530c67f6dc18e0ceb7a`）。冒頭のhashは§243.3と同じ。**`cases: 54`、`failed: 0`、exit 0。**<br>・追加の2件（`pins:past_hash_is_the_p1_argument`、`pins:past_hash_is_a_digest`）もpass<br>・基準の合成pins（`none_recorded`）を使う正常caseもpass |

### 244.1 判断をお願いする点（§243の再掲）

1. **`independent_past_hash`の訂正：** §242.3の値を`none_recorded`に訂正すること（§243.2）。
2. **修正の再監査：** 照合スクリプトの修正（§243.3）の再監査。
3. **pinsの記入の指示：** 訂正の後に、§243.6のコマンドで記入するよう指示すること。完成したpinsのdigestは、`7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690`になる見込みである。digestは、記入の結果を確かめたうえで、§242.5で承認していただく。

pinsの記入、digestの承認、E1〜E4、実V3、GPU、正式学習は未承認・未実行である。H4などの既存の留保と、internal_testの封印を維持する。

## 245. 管理回答：S243〜S244監査・pins値の訂正と記入確認（2026-11-09 JST）

### 245.1 訂正の受入（S244.1-1）

**`teacher_expected.independent_past_hash`の指定を`none_recorded`へ訂正する。** 管理側もS242でP1のCLI引数とpinsへ保存する結果を混同したまま承認した。確認不足を訂正し、S242.2・S242.3の現行指示を修正した。

本番`stage5/s519/input_check.py`の`PINS_SECTIONS`は、当該値に`matched`または`none_recorded`を要求する。今回のP1結果は`none_recorded`なので、これが正しい記入値である。`none`と64桁hashはP1への入力表現であり、このpins項目の値ではない。

S243.2の説明もコードと整合する。V3は`teacher_expected`をrequiredにしないため、誤った値をV3だけで検出できるとは限らない。一方、同区分を必須にするE4では拒否される。**固定本番loaderの定義を変更せず、外側checkerと記入指示を合わせる修正を採用する。** ほかのhash・epoch・file_name・`approval_report_section: "242"`、K3の限界は変更しない。

### 245.2 再監査結果（S244.1-2）

| 対象 | 管理側の確認 |
| --- | --- |
| commit・固定境界 | `9f36564`と`181a33f`を確認。監査開始時clean、固定revision `75b794d`からStage5差なし。pins実体は未記入hash `105ea7bb6fad46bccd050d412e5248700acafa4a8b344dab62455e5195ca39a4`のまま |
| checker修正 | `PAST_HASH_STATES = ("matched", "none_recorded")`による検査へ変更。本番enumと一致。実行手順・固定source・閾値は変更なし |
| 合成確認 | 保存ログから54件すべてpass、failed 0、exit 0を確認。`none`と64桁を拒否する追加2件と、`none_recorded`の正常caseを含む |
| 証跡 | commitログのhash `6a012129…8782`、check testログの`ef507c7d…eb7a`を再計算して一致。掲載tool hashと現行ファイルも一致 |
| 記入案 | S243.4のJSONバイト列を再構成せずそのまま抽出して確認。738 bytes、SHA-256は`7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690`で提示値と一致 |

**修正と合成確認を受け入れる。** 管理側では2 PythonファイルのAST構文確認、文書・コード・保存ログの読取りとhash再計算のみを行った。本番loaderや合成testは再実行せず、期待値ファイル・checkpoint・private領域は開いていない。S8-1の受入とその保存記録は維持し、P1／P2の再実行は不要。

### 245.3 pins記入・確認への指示（S244.1-3）

**S243.6の訂正版コマンドによるpinsの記入と確認を承認する。** まず本訂正と管理書の同期を文書commitし、clean・未記入pinsのhashを確認してから実行する。現在のcheckerはS243.3の版（`9ea7e377…c4fb`）を使用する。

- 記入内容はS243.4の738 bytesを採用し、`independent_past_hash`は`none_recorded`、承認参照節は文字列`242`とする。
- 外側の`pins`・`candidates_pins`と、全4区分をrequireする本番`load_pins`の確認を実機CPUで行ってよい。この本番loaderは指定pinsの読取り・schema／digest検査に限られ、実V3・E4・private読取りの起動を含めない。
- 出力された実ファイルhash・バイト数・内容、git status、各確認の終了codeを提出する。予定hashと異なる、pins以外の変更がある、いずれかの検査が非0なら先へ進まず報告する。ログ末尾の表示だけを成功判定に使わない。
- `--approved`引数へ予定digestを渡すのは今回の照合のためであり、検査成功やファイル内の`approved`は管理承認そのものではない。
- pinsはまだcommitしない。提出された実ファイルと記録を管理側が確認後、§242.5に完成digestの承認を追記する。それからpins専用commitと承認文書のcommitへ進む。

今回確認したのは記入案の予定digestで、実ファイルはまだ未記入である。**実運用で使う完成pins全体のdigest承認・S8-2固定完了は保留する。** 実ファイル提出を待たずにV3へ進まない。

### 245.4 ユーザー判断・後続の境界

**今回の訂正・記入確認に追加のユーザー判断は不要。** 既定schemaと既に受け入れたP1結果への整合修正である。次の作業は文書同期・commit後のS243.6実行とログ提出。

J8-4のV3本体150分＋終了猶予60秒（回収・前後処理は別）の了承は、S8-3実行承認までに必要であり、今回のpins確認を待たせる条件ではない。E1〜E4、実V3、GPU、正式学習は未承認。既存留保とinternal_test封印を継続する。

## 246. §245の同期とpinsの記入の手順（2026-11-09 JST）

§245を受け、報告書と管理書（版167）を同期した。`independent_past_hash`の値は`none_recorded`に訂正された。照合スクリプトの修正と、check test 54件の結果は受け入れられた。**pinsはまだ記入していない。コードも変えていない。**

### 246.1 手順（§245.3）

1. 本節を含む文書2件をcommitし、cleanであることと、pinsが未記入（`105ea7bb…39a4`）であることを確かめる。§243.6のコマンドが、記入の前にこの2点を自分で確かめる。
2. §243.6のコマンドで、§243.4の738 bytesを記入する。
3. 同じコマンドで、次を確かめる。
   - 実ファイルのSHA-256が`7cfaf437…4690`であること
   - 状態の変更が、pinsの1ファイルだけであること
   - 外側の`pins`と`candidates_pins`（照合スクリプトは`9ea7e377…c4fb`の版）
   - 全4区分を必須にした本番の`load_pins`
4. **pinsはcommitしない。** ログの全文を提出する。本チャットは、末尾の表示だけでなく、各確認の終了code、hash、バイト数、内容、状態を照合する。
5. どれか1つでも予定と違えば、先へ進まずに報告する。
6. 管理側が§242.5でdigestを承認した後に、pinsだけのcommitと、承認文書のcommitを行う。

完成したpinsのdigestの承認と、S8-2の固定の完了は、まだである。E1〜E4、実V3、GPU、正式学習は未承認である。J8-4（150分）についてのユーザーの了承は、S8-3の承認までに必要である。

## 247. pinsの記入と確認の結果、digestの承認の依頼（2026-11-09 JST）

ユーザーが§246の文書2件をcommitし、§243.6のコマンドでpinsを記入して確かめた（CPU。pinsはcommitしていない）。本チャットは、ログの全文と現在の作業ツリーを静的に照合した。**すべての確認が予定どおりだった。** 完成したpinsのdigestの承認をお願いする。

### 247.1 commit

ログは`.tmp/log_261109_s246_commit.log`（SHA-256 `999a167c05676c19cd35051b0d85549fa66b0db7a77b574084ae5974b41fa259`）、`exit=0`。
- commitは`be92ee2`（親`181a33f`）で、中身は文書2件だけ。
- その時点のpinsは未記入（`105ea7bb…39a4`）。
- 固定revisionからの`Stage5/`の差はなく、`clean: yes`。

### 247.2 記入と確認

ログは`.tmp/log_261109_s243_pins.log`（SHA-256 `ac6bff127d1c4228b336b7790b6234a6f75315b96015f3fe84c0ff8f952b5789`）。末尾だけでなく全文を照合した。

| 確認 | 結果 |
| --- | --- |
| 記入の前提 | 未記入のhashとcleanの確認を通過して書き込んだ（ログが作られていることによる）。HEADは`be92ee2` |
| 実ファイル | SHA-256 **`7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690`**、738 bytes。内容は§243.4と同じ（ログに全文がある。本チャットでも、workspaceの実ファイルが§243.4の案とバイト単位で同一であることを`cmp`で確かめた） |
| 予定のdigest | `digest: as expected` |
| 状態 | 変更は` M Stage5/checks/real_h5/s5_19_real_pins.json`の1件だけ。本チャットが現在の作業ツリーで見ても同じだった |
| 外側の`pins` | `ok: true`、`approval_report_section: "242"`、`pins exit=0` |
| 外側の`candidates_pins` | `ok: true`、ほかの97件は候補一覧と一致、`candidates_pins exit=0` |
| 本番の`load_pins`（全4区分が必須） | `load_pins ok 7cfaf437…4690`、`load_pins exit=0` |

外側の確認と本番の読込みが通ったことは、承認の代わりにはならない（§245.3）。

### 247.3 依頼と次の手順

1. **管理側：** 完成したpinsの内容とdigest `7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690`を確認し、§242.5としてdigestの承認を追記する。pinsの中の`approval_report_section: "242"`は変えない。
2. **digestの承認の後：** 本チャットが、pinsだけのcommitと、承認文書のcommitの手順を出す。pinsのcommitでは、次を確かめる。
   - 固定revisionとの差がpinsの1件だけであること
   - ほかの97件が一致すること
   - pinsのhashが承認したdigestと一致すること
3. **その後：** S8-3（V3、E1〜E3）の実行承認を判断していただく。J8-4（launcher本体150分、TERMの後60秒でKILL）についてのユーザーの了承も、ここで必要である。

本節の文書commitでは、pinsを含めない。pinsは、承認まで作業ツリーの変更として残す。

S8-2の固定の完了、E1〜E4、実V3、GPU、正式学習は未承認である。H4などの既存の留保と、internal_testの封印を維持する。

## 248. 管理回答：S246〜S247監査・完成pins digest承認（2026-11-10 JST）

### 248.1 監査結果

**修正を要する不整合は見つからず、§247の記入・確認結果を受け入れる。完成pinsのdigestは約束した§242.5に承認を追記した。**

| 照合対象 | 管理側の確認結果 |
| --- | --- |
| commit・作業ツリー | HEAD `14d397a`はS247の文書2件のcommit。S246の文書commitは`be92ee2`。監査開始時の未commit変更はpinsだけであり、文書commitにpinsを含めない手順と整合 |
| 実ファイルと記入案 | 実ファイルは738 bytes、SHA-256 `7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690`。§243.4のJSON案とバイト単位で一致。文字列`242`・`none_recorded`、整数epoch20を確認 |
| 固定境界 | `75b794d`から現在のStage5差分はpinsの1 pathのみ。HEADのStage5には差なし。候補一覧の残り97件は実ファイルのhashを再計算してすべて一致 |
| V1・V2 | 指定runの共有summaryを再hashし、pinsの`016a332d…950d`／`295b3962…f619`と一致 |
| P1・P2 | 共有summaryのhashは§242.1の`36d6e2ac…b1e2`／`88d433e2…0784`と一致。期待値hash、`none_recorded`、checkpoint hash・epoch20・provenance hashはpinsと整合。file_nameは§242.3の指定値と一致し、P2の`file_name_matched`成功記録も確認 |
| 提出ログ | S246 commitログのSHA-256 `999a167c05676c19cd35051b0d85549fa66b0db7a77b574084ae5974b41fa259`、pins記入ログのSHA-256 `ac6bff127d1c4228b336b7790b6234a6f75315b96015f3fe84c0ff8f952b5789`を再計算し一致。全文の状態・内容・外側`pins`／`candidates_pins`成功、本番`load_pins`成功と各exit 0を確認 |

監査はrepository、共有summary、提出ログの静的照合である。本番loaderの成功はユーザー実行ログに基づき、こちらで再実行していない。private provenance・checkpoint・期待値ファイル・H5の読取り、GPU実行も行っていない。今回の承認で、独立した過去hashがない点や期待値の内容・役割の結合の留保を解消したとは扱わない。

### 248.2 次の作業と承認境界

1. 実装チャットは本回答を管理書へ同期する。S8-2は「完成pins digest承認済み、commitと固定確認待ち」と記す。
2. §242.3の順序でpins専用commitと承認文書・管理書同期のcommitを行う。承認に合わせてpinsの節番号や整形を変更しない。
3. commit後、全体clean、固定revisionからのStage5差分が正確にpins1件、残り97件一致、§242.5のdigest一致を確認して記録する。その確認をもってS8-2固定完了を判断する。
4. S8-3の実行手順・開始gateとユーザーの時間予算了承を揃え、V3（E1〜E3）の実行承認へ進む。E4は別承認とする。

**今回のdigest承認とcommit準備について追加のユーザー判断は不要。** ただしJ8-4のlauncher本体150分、TERM後60秒でKILL、回収・前後処理は別という時間予算は、S8-3実行承認までにユーザー了承が必要である。過去のV2実行了承をV3の了承へ読み替えない。

現時点でS8-2の固定完了、E1〜E4・実V3・GPU・正式学習の実行は未承認。H4等の既存留保、旧結果、internal_test封印を継続する。

## 249. §248の同期、V3 gateの差分照合の不具合と修正、pinsのcommitと固定確認の手順（2026-11-10 JST）

§248を受け、管理書を版169に同期した。S8-2は「完成pins digest承認済み、commitと固定確認待ち」とした。commitの手順を作る途中で、**S8-3のgateがpinsのcommit後に必ず失敗する不具合**を見つけた。外側の手順を1行修正した（§249.2）。V3の開始前に、この修正の監査と受入をお願いしたい。

### 249.1 同期

- 管理書：版169。§242.5のdigest承認と§248の監査結果を反映した。
- pinsは§242.5の承認値のまま変えていない（738 bytes、`7cfaf437…4690`）。

### 249.2 V3 gateの差分照合の不具合と修正

**原因：**
- `run.sh`のgateは、`Stage5/`で`git diff --name-only "${FIXED}" HEAD -- .`を実行し、その出力を`check.py stage5_diff`に渡している。
- `git diff --name-only`はrepositoryの根からのpathを出力する。pinsのcommit後の出力は`Stage5/checks/real_h5/s5_19_real_pins.json`になる。
- 照合側（`stage5_diff --mode v3`）が求めるのは、`Stage5/`からのpath`checks/real_h5/s5_19_real_pins.json`である。
- そのため、pinsだけが変わった正しい状態でも`stage5_differs`となり、V3は開始前に停止する。実データは読まない。

**これまで表に出なかった理由：**
- prepareでは差分が空であり、pathの形は関係しなかった。
- check test（54件）は、照合側へpathを直接与えており、gitの出力を通していない。

**確認（開発コンテナ、gitの読取りのみ。作業ツリーのpinsとの差分）：**
- 従来の形：`Stage5/checks/real_h5/s5_19_real_pins.json`
- `--relative`を付けた形：`checks/real_h5/s5_19_real_pins.json`

**修正：**
- `stage5_s5_19_s19_8_run.sh`のgateの1行に`--relative`を加え、理由のコメント1行を添えた。prepareの判定（空であること）は変わらない。
- SHA-256：`97792a63…60de` → `ec1c6690e682b5fb8095027d86f94cd40480d75c68a996b514d4a830dfeda007`。`bash -n`は通過。
- `check.py`・lib・テストは変えていない。check test 54件とlib test 22件の結果はそのまま有効である。`check.py`の説明文（15行目）はgitのコマンドを`--relative`なしで書いているが、動作には関係しないため、hashを保つために残した。
- 変更は`Stage5/`の外だけである。候補一覧、固定revision、pinsは変えていない。

**実機での確認：** §249.3の固定確認で、commit後の実repositoryに対して修正後の形の出力を`stage5_diff --mode v3`に通す。比較のため、従来の形の出力も記録する。

### 249.3 commitと固定確認の手順（§242.3-4、§248.2-2〜3）

1つのコマンドで、次の順に3つのcommitを行う。

1. pinsだけのcommit
2. `run.sh`の修正だけのcommit
3. 文書（報告書・管理書）のcommit

その後、S8-2の固定確認を行う。

- 全体がclean。
- 固定revisionから`Stage5/`への差が、正確にpins 1件である（修正後の形を`stage5_diff --mode v3`で照合する）。
- 残り97件が候補一覧と一致する（`candidates_pins`）。
- pinsが§242.5の承認値と一致する（`sha256sum`と外側`pins`）。

承認値はコマンドに明示し、実ファイルからは採らない。

### 249.4 J8-4（V3の時間予算）

ユーザーから「V3実行の時間予算は承認できる予定」との連絡があった。これは了承の予定であり、了承そのものとは扱わない。J8-4の正式な了承（launcher本体150分、TERM後60秒でKILL、回収・前後処理は別）は、S8-3の実行承認の時点で、ユーザーから明示的に得る。

### 249.5 管理側への依頼と次の作業

1. §249.2の修正を監査し、受け入れるかを判断してほしい。
2. §249.3のcommitと固定確認の結果を、本チャットが照合して報告する。そのうえでS8-2の固定完了を判断してほしい。
3. その後、S8-3の実行手順（`run.sh v3 --approved 7cfaf437…4690`）と開始gateをまとめて提出する。J8-4の正式な了承と合わせて、V3（E1〜E3）の実行承認を依頼する。E4は別承認とする。

S8-2の固定完了、E1〜E4、実V3、GPU、正式学習は未承認である。H4などの既存の留保と、internal_testの封印を維持する。

## 250. pins・修正・文書のcommitとS8-2の固定確認の結果（2026-11-10 JST）

§249.3のコマンドを実機で実行した。ログは`.tmp/log_261110_s249_commit.log`（SHA-256 `a40aa93b119e66f4e84ce5df405ad475a6773bb6f13769e6e75b3be6ac12b13f`）。末尾だけでなく全文を照合した。**すべて想定どおりで、exit 0。**

### 250.1 commit

開始時のHEADは`14d397a`。変更はpins・`run.sh`・文書2件の4件だけで、pinsは承認値、`run.sh`は`ec1c6690…a007`だった。

| 順 | commit（親） | 含むファイル |
| --- | --- | --- |
| 1 | `5611169a913f7f688d3aff0dff42cbbad7ab3a44`（`14d397a`） | `Stage5/checks/real_h5/s5_19_real_pins.json`だけ |
| 2 | `ac0e313779970f63093908cc9a07ef1c20a3faa1`（`5611169`） | `stage5_s5_19_s19_8_run.sh`だけ |
| 3 | `b8b269af581229a7b43c42322848107e76e4a121`（`ac0e313`） | 報告書・管理書の2件だけ |

commit後の作業ツリーはclean。

### 250.2 S8-2の固定確認（HEAD `b8b269a`）

| 項目 | 結果 |
| --- | --- |
| clean | 状態の出力は空 |
| 固定revisionからの`Stage5/`の差（従来の形） | `Stage5/checks/real_h5/s5_19_real_pins.json`（根からのpath。§249.2の不具合の実機での裏付け） |
| 同（gateの形、`--relative`） | `checks/real_h5/s5_19_real_pins.json`の1件だけ。`stage5_diff --mode v3`がok、exit 0 |
| 残りの候補 | `candidates_pins`：97件一致、pinsは承認値、exit 0 |
| pins | 外側`pins`：ok、`approval_report_section` `"242"`、exit 0 |
| digest | `7cfaf437…4690`、738 bytes、承認値と一致 |

修正後のgateの形が、commit後の実repositoryでpinsだけの差を受け入れることを確認した。従来の形ではpathが`Stage5/`から始まり、gateは拒否していたはずである。

### 250.3 管理側への依頼

1. §249.2の`run.sh`の修正（commit `ac0e313`）の受入を判断してほしい。
2. §250.2の結果をもって、S8-2の固定完了を判断してほしい。
3. その後、本チャットがS8-3の実行手順と開始gateを提出する。J8-4の正式なユーザー了承と合わせて、V3（E1〜E3）の実行承認を依頼する。E4は別承認とする。

S8-2の固定完了、E1〜E4、実V3、GPU、正式学習は未承認である。H4などの既存の留保と、internal_testの封印を維持する。

## 251. 管理回答：S249〜S250監査・gate修正受入とS8-2固定完了（2026-11-10 JST）

### 251.1 修正の監査・受入

**§249.2の修正を受け入れる。** `run.sh`は固定のStage5 directoryへ移動してからgateを呼ぶため、`git diff --relative --name-only "${FIXED}" HEAD -- .`は照合側が要求する`checks/real_h5/s5_19_real_pins.json`を出力する。`-- .`によるStage5範囲、固定revisionとの比較、pinsの1 pathだけを許す厳密な照合は保持されている。prepareで差分が空でなければ拒否する規則も変わらない。

変更はcommit `ac0e313`の外側`run.sh`のコマンド1行とコメント1行のみ。実ファイルのSHA-256は`ec1c6690e682b5fb8095027d86f94cd40480d75c68a996b514d4a830dfeda007`で報告と一致し、管理側でも`bash -n`が通過した。現在のrepositoryに対するGitの読取りでも、修正後の出力がStage5基準のpins 1件であることを確認した。

既存check test 54件・lib test 22件は変更していない部分の証跡として保持する。ただし、それらが今回のGit出力との接続を検証済みだったとは扱わない。今回の接続確認は§250の実repositoryでの出力と`stage5_diff --mode v3`成功記録を根拠とする。checker冒頭の説明文にある旧コマンドは実行処理ではなく、今回の受入を妨げない。後続の実行手順では必ず`--relative`付きの現行コマンドを使用する。

### 251.2 commit・固定確認とS8-2の受入

**§250の固定確認を受け入れ、S8-2を完了とする。**

| 対象 | 管理側の照合結果 |
| --- | --- |
| commit分離 | pins `5611169`、外側gate修正 `ac0e313`、承認・同期文書 `b8b269a`の順序・親子関係・変更対象は提出ログと整合。最新`9909548`はS250の文書2件のみ |
| 固定確認ログ | `.tmp/log_261110_s249_commit.log`の全体SHA-256を再計算し、`a40aa93b119e66f4e84ce5df405ad475a6773bb6f13769e6e75b3be6ac12b13f`と一致。全文でclean、差分照合・候補照合・pins照合の各exit 0、全体exit 0を確認 |
| 現在の固定境界 | 監査開始時HEAD `9909548`、作業ツリーclean。固定revision `75b794d`からのStage5差分はpins 1件だけ |
| 残りの候補 | 候補一覧のpins以外97件について実ファイルhashを再計算し、全件一致 |
| pins | 738 bytes、SHA-256 `7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690`で§242.5の承認値と一致 |

今回は共有ログ・repositoryの静的照合とshell構文確認を行った。実V3・GPU検査・privateデータ読取り・既存テストの再実行は行っていない。V3の開始時・終了時gate全体が成功したという判断ではない。

報告書冒頭の「pinsは未commit」は現状と矛盾する旧記述だったため、本回答に合わせて現行状態を更新した。実装チャットは管理書の冒頭・S19-8行も同期し、「未commit」「commitと固定確認待ち」「S8-2固定完了未承認」が現行状態として残らないようにする。過去の報告節は当時の記録として保持する。

### 251.3 次の作業・ユーザー判断

**S8-3の実行手順と開始gateの文書化・提出に進んでよい。実行承認はまだ行わない。** 修正後`run.sh`のhash、§242.5の明示的な承認digest、文書同期・commit後のclean確認、1回のE1〜E3実行、開始・終了gate、停止時の記録保持と自動再実行なしを手順に反映する。今回の修正による固定source revision・候補一覧・pinsの変更や、正式V1／V2の再実行は不要。

**J8-4：launcher本体150分、TERM後60秒でKILL、回収・前後処理は別**について、本監査後にユーザーから明示的了承を得た（§251.4）。§249.4の了承予定から、了承済みへ更新する。次は提出された手順を確認し、管理側でV3（E1〜E3）の実行承認を判断する。

今回のgate修正受入とS8-2完了について追加のユーザー判断は不要。E4は別承認、正式学習は未承認。H4等の既存留保、期待値の来歴・内容に関する留保、旧結果とinternal_test封印を継続する。

### 251.4 J8-4の時間予算へのユーザー了承（2026-11-10 JST追記）

ユーザーから「時間予算は承認できます」と明示的な回答を受けたため、**V3のlauncher本体150分、TERM後60秒でKILL、回収・前後処理は別というJ8-4の時間予算を了承済みとして記録する。** 同じ条件について再度の了承を求める必要はない。

実装チャットは管理書とS8-3実行手順に本了承を反映する。次は実行手順・開始gateを提出し、管理側の確認とV3（E1〜E3）の実行承認を受ける。本追記は時間予算への了承を記録するものであり、GPU実行開始の承認ではない。E4・正式学習は引き続き別承認とする。

## 252. §251の同期、S8-3（V3、E1〜E3）の実行手順と開始gate（2026-11-10 JST）

§251を受け、管理書を版171に同期した。古い表記（「pinsは未commit」「commitと固定確認待ち」「S8-2の固定完了は未承認」）を現在の状態に改めた。過去の節は当時の記録として残している。本節では、S8-3の実行手順と開始gateを提出する。**V3（E1〜E3）の実行承認を依頼する。** 外側の手順・照合スクリプト・Stage5は変えていない。

### 252.1 実行の前提

- **使う外側の手順と、そのSHA-256：**
  - `stage5_s5_19_s19_8_run.sh`：`ec1c6690e682b5fb8095027d86f94cd40480d75c68a996b514d4a830dfeda007`（`ac0e313`、§251.1で受入）
  - `stage5_s5_19_s19_8_lib.sh`：`e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577`
  - `stage5_s5_19_s19_8_check.py`：`9ea7e377ffcbdc5b4e7313021db41fc7974148d3104b2216bea69bb408c4c4fb`
- **承認digest：** `7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690`（§242.5）。コマンドに明示して渡す。実ファイルからは採らない。
- **実行の順序：**
  1. 管理側の実行承認が報告書に追記される。
  2. 本チャットがそれを同期し、ユーザーが文書をcommitする。
  3. 作業ツリーがcleanであることを確かめてから、実行する。
  gateは、開始時と終了時のどちらでも、HEADの不変とcleanを求める。そのため、実行中は文書を編集しない。
- **実行は1回だけ：** 自動の再実行はしない。prepareやほかのGPUの仕事と並行して実行しない（§239.2）。
- **時間予算（J8-4、§251.4で了承済み）：** launcher本体は9000秒（150分）。上限に達したときと中断したときは、process群にTERMを送り、60秒後にKILLする。回収と前後のgateは、この時間の外である。
- **端末：** HUPを受けると中断として停止する。tmuxやscreenなど、切れない端末で実行してほしい。

### 252.2 実行の流れ（`run.sh v3`）

1. **引数：** `--approved`の64桁が必須で、既定値はない。足りなければexit 2で、何も開始しない。
2. **session：** 新しい`../.tmp/s5_19_s19_8/<UTC>_v3/`を作る。既にある場合は拒否する。ツールと記録とpinsのhashを記録する。
3. **開始gate：**
   - HEADが記録した値から変わっていないこと。固定revisionがHEADの祖先であること。
   - `git diff --relative`による固定revisionとの差が、正確にpins 1件であること（`stage5_diff --mode v3`）。
   - 作業ツリーがcleanであること。
   - `candidates_pins`：ほかの97件が一致し、pinsが承認値であること。
   - `pins`：記入内容が正式runと承認節に合っていること。
   - 環境がJ-1と一致すること。正式V1とV2のsummaryが変わっていないこと。
4. **GPU：** 実行前の記録と`check gpu`で、想定したデバイスで、ほかに使っている処理がないことを確かめる。実行中は60秒ごとに使用状況を記録する（記録だけ）。
5. **run IDの秒：** `s8_after_newest`で、`v3_runs`の最新のrun IDより後の秒になるまで待つ。
6. **実行：** 固定revisionのlauncher `checks/real_h5/check_stage5_s5_19_v3.sh`を変えずに使う。専用のsessionとprocess群で、J-1の環境だけを渡して実行する。渡す値は`CONFIRM_S5_19_V3=1`、V1とV2のsummary、承認digestの3つである。
7. **照合：** 今回新しくできた共有runだけを`check v3`で照合する（§233の項目）。private領域は開かず、一覧も表示もしない。
8. **終了gate：** 3と同じ項目を確かめる。その後、GPUの記録を取る。
9. **停止：** どの段階で止まっても、記録はそのまま残す。sessionは読取り専用にし、hashを記録する。削除も再実行もしない。

**exit 0の意味：** launcher、照合、両方のgateが通ったことを示す。受入（S8-4）の代わりにはならない。

### 252.3 実行のコマンド（実行承認と文書commitの後）

```bash
cd /mnt/data/3d_projects/models/Stage5
L=../.tmp/log_$(date +%y%m%d)_s252_v3.log
D=../docs/stage5/s5-19
if [ -e "${L}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not started"
elif ! printf '%s\n' \
  "ec1c6690e682b5fb8095027d86f94cd40480d75c68a996b514d4a830dfeda007  ${D}/stage5_s5_19_s19_8_run.sh" \
  "e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577  ${D}/stage5_s5_19_s19_8_lib.sh" \
  "9ea7e377ffcbdc5b4e7313021db41fc7974148d3104b2216bea69bb408c4c4fb  ${D}/stage5_s5_19_s19_8_check.py" \
  | sha256sum -c --quiet; then echo "outer tools differ; not started"
else
  bash ${D}/stage5_s5_19_s19_8_run.sh v3 --approved 7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690 > "${L}" 2>&1
  echo "exit=$?" >> "${L}"; tail -n 5 "${L}"
fi
```

**提出してほしいもの：** ログのpathを伝えてほしい。sessionのpathとrun IDはログに出る。本チャットはログ全文、session、共有runを照合してS8-4として報告する。E4（`input_check`）は別承認とし、本実行には含めない。

### 252.4 管理側への依頼

1. §252.1〜252.3の手順と開始gateを確認し、V3（E1〜E3）の1回のGPU実行を承認するかを判断してほしい。
2. 承認された場合は、本チャットがそれを同期する。ユーザーが文書をcommitし、作業ツリーがcleanであることを確かめたうえで、§252.3を実行する。

E1〜E4、実V3、GPU、正式学習は未承認である。H4などの既存の留保、期待値の来歴と内容に関する留保、旧結果、internal_testの封印を維持する。

## 253. 管理回答：S252監査・S8-3（V3、E1〜E3）の実行承認（2026-11-10 JST）

### 253.1 監査結果

**実行を妨げる不整合は見つからず、§252の手順と開始gateを受け入れる。**

| 対象 | 確認結果 |
| --- | --- |
| commit・変更範囲 | 監査開始時HEAD `232ebbf`、作業ツリーclean。前回`9909548`からの変更は報告書・管理書のみで、外側ツール・Stage5に変更なし |
| 外側3ファイル | SHA-256を再計算し、run `ec1c6690…a007`、lib `e7dccba3…d577`、checker `9ea7e377…c4fb`が§252.1・§252.3の64桁と一致 |
| pinsと固定source | pinsは§242.5の承認digest `7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690`と一致。候補一覧の残り97件を再hashし、全一致 |
| 実行前の確認 | §252.3は既存ログを上書きせず、cleanと外側3ファイルのhashを確認し、承認digestを明示して渡す。提示コマンドを抽出した`bash -n`も通過 |
| gate・環境 | 固定directoryでの相対path照合、HEAD不変・clean、97件とpins、J-1環境、正式V1／V2の照合が実装と整合。GPU専有の開始確認と実行中の記録、run IDの秒待ちも整合 |
| 実行と停止 | 固定launcherへの限定環境、process群、9000秒の上限と60秒の終了猶予、新規共有runのみの照合、成功時の終了gate、停止時の記録保持がコードと整合 |
| 文書同期 | 管理書版171でS8-2完了・J8-4了承・S8-3承認待ちが反映済み。過去の経緯と現行判断は区別されている |

§252.2-6の「3つ」は、V1 summary・V2 summary・承認digestの3入力を指すものとして扱う。実際にはこれらに加えて実行確認用`CONFIRM_S5_19_V3=1`も渡され、合計4つの追加環境変数が設定される。コードに欠落はなく、手順同期時には「確認フラグ＋3入力」と明記するとよい。

今回の監査は静的読取り・hash照合・提示コマンドの構文確認であり、GPU検査やprivateデータ読取りは行っていない。終了gateは成功経路で実行され、失敗時には途中停止して記録を保持する。失敗時も両gate通過済みとは扱わない。

### 253.2 S8-3の実行承認と条件

**§252.3の手順によるV3（E1〜E3）の1回のGPU実行を承認する。** 対象は固定launcherの既定範囲（E1の実初期artifact、E2のvalidation18動画のframe_order、E3の選定済み3 H5と固定S5-18 checkpoint）に限る。E4・正式学習・対象拡張は含めない。

1. 実装チャットが本回答を管理書へ同期し、ユーザーが文書をcommitする。実行開始前にcleanを確認する。実行中の編集・commitは行わない。
2. §252.3に明示した外側3ファイルのhashと§242.5の承認digestを維持し、開始gateを通過してから実行する。固定revision・候補一覧・pins・閾値・期待値を変更しない。
3. J8-4は§251.4の了承どおり、launcher本体150分、TERM後60秒でKILL、回収・前後処理は別とする。prepareや他のGPU作業と並行せず、接続断で中断しない端末を用いる。
4. 失敗・停止時はログとrunを保持して報告する。自動再実行や、この承認を流用した追加実行は行わない。
5. 実行後はログ全文・session・今回の共有runを照合してS8-4へ提出する。exit 0は実行・検査の通過を示し、管理側の結果受入やS19-8全体完了を代替しない。

**追加のユーザー判断は不要。時間予算の了承を再度求める必要もない。** 上記の文書同期・commitと開始条件を満たしたうえで、承認済みの1回を実行してよい。E4は別承認であり、正式学習は未承認。H4等の留保、期待値の来歴・内容に関する留保、旧結果およびinternal_test封印を継続する。

## 254. §253の同期と実行の前の確認（2026-11-10 JST）

§253を受け、管理書を版172に同期した。外側の手順、Stage5、pinsは変えていない。

- **表記の訂正（§253.1）：** §252.2-6の「渡す値は3つ」は、正確には「確認フラグ`CONFIRM_S5_19_V3=1`と、V1 summary・V2 summary・承認digestの3入力」で、追加の環境変数は計4つである。コードは変えていない。
- **実行の条件（§253.2）：**
  - 本節と管理書をcommitした後、作業ツリーがcleanであることを確かめてから、§252.3のコマンドを1回だけ実行する。
  - 実行中は編集もcommitもしない。
  - prepareやほかのGPUの仕事と並行させず、接続が切れても中断しない端末で実行する。
- **実行の後：** ユーザーがログのpathを提出する。本チャットはログ全文、session、今回の共有runを照合して、S8-4として報告する。止まった場合も、記録を残したまま報告し、再実行はしない。

E4は別承認であり、正式学習は未承認である。H4などの既存の留保、期待値の来歴と内容に関する留保、旧結果、internal_testの封印を維持する。

## 255. S8-3（V3、E1〜E3）の実行結果とS8-4への提出（2026-11-10 JST）

§253の承認に基づき、文書のcommitの後に§252.3のコマンドを1回だけ実行した。**開始gate、launcher、今回のrunの照合、終了gateのすべてが通り、exit 0だった。** 再実行はしていない。本チャットはログ全文、session、今回の共有runを静的に照合した。private領域、H5、checkpointは開いていない。S8-4として、結果の受入の判断をお願いしたい。

### 255.1 ログとcommit

| 対象 | 内容 |
| --- | --- |
| 文書commitのログ | `.tmp/log_261110_s254_commit.log`（SHA-256 `7d9d9c4e4164bed33f48648c0d7cf64880f66ab1efaa2620255bceeaa2830cdf`）：commit `497deecd278ee4c7c7728dfb5e91f88b2fb13689`（親`232ebbf`）。含むのは文書2件だけ。固定revisionからの差はpinsだけで、pinsは承認値、clean、exit 0 |
| V3のログ | `.tmp/log_261110_s252_v3.log`（72行、SHA-256 `4c2261fe2435d723f36d3cb431bc04d32b0ed27e313a04dfa29e1962609860f0`）。末尾は`exit=0` |
| 実行時のHEAD | `497deec`。開始gateと終了gateで同じ値 |
| 外側ツール | run `ec1c6690…a007`、lib `e7dccba3…d577`、check `9ea7e377…c4fb`。ログに記録されたhashは§252.1と一致。s19_7 lib `811e0a4e…9e6d`、s19_6/7 checkも従来の値 |

### 255.2 gateとGPU

- **開始gate（2026-11-09T17:32:09Z）と終了gate（17:34:34Z）は同じ結果だった：**
  - `stage5_diff:v3`：差はpins 1件
  - `candidates_pins`：ほかの97件が一致し、pinsは`7cfaf437…4690`
  - `pins`：ok（承認節`"242"`）
  - `env`：J-1と一致（16行）
  - 正式V1（`20261108T153247Z`）と正式V2（`20261109T015726Z`）は変わっていない
  - HEADは不変で、cleanだった
- **GPU：**
  - 実行前：RTX 5090、使用中424 MiB、使用率0%、ほかに使っている処理なし（`check gpu` ok）
  - 実行中の記録は3回。最後の17:34:10Zの記録では3140 MiB、使用率100%で、使っていたのはV3のpython 1件だけだった。
  - 実行後：419 MiB、処理なし
- **launcher本体：** 17:32:10Zから17:34:34Zまでの約2分24秒で終わった（上限は9000秒）。exitは0で、process群に残った処理は0。`v3.log.wait`は空で、launcherより長く生き残った処理はなかった。

### 255.3 今回の共有run `../.tmp/s5_19_verify/v3_runs/20261109T173211Z`

- **新しいrun：** 実行前の一覧は空だった。新しくできたrunは、この1件だけ。
- **ファイル：** 5件で、すべて読取り専用、計64 KiB。

| ファイル | SHA-256 |
| --- | --- |
| `gate.json` | `d6e60bff5e0e428683c6ecd5d106b30860f08983952a77a1183c5b4ce7017af8` |
| `invocations.jsonl` | `3b7fe225d7d20053f19afbaadcb966166a4cd74ce17f0e6e16a0600fcbb66ec7` |
| `results.jsonl` | `4185d6dd09e932a4f73afc7529bf33847ea3b7315b192e2750efd4ba6fe33c17` |
| `selection.json` | `296eede039f464a199a2507a0b0178ddbe56d53236edaf438639a6938fd9cce4` |
| `summary.json` | `985922d628c43b97e1b552c878196ce9d03535cf08da9dcce310490db1e95128` |

- **`check v3`：** ok、problemsは0、sourceは89件。
- **`summary.json`：** 想定4件、受け取り4件。`collection_complete`と`all_required_pass`はどちらもtrue。passが4件で、fail、error、inconclusive、needs_review、not_runはすべて0。
- **`gate.json`（launcher自身のgate）：** passed。selftest、source、GPUの事前記録はtrue。V1は9項目、V2は15項目がすべてtrue。pinsは`7cfaf437…4690`で、`pins_valid`、`s5_18_fixed`、`v1_run_accepted`、`v2_run_accepted`がtrue。
- **`invocations.jsonl`：** 呼出しは2回で、どちらもexit 0。V-KEY-2が1件、V-INF-2が3件。
- **source：** 4件の結果は、同じsource記録（89件）を持つ。候補一覧と違うのはpinsだけで、その値は承認digestである。どの結果も`fixture_sha256`は承認digest。

| 区分 | 結果 |
| --- | --- |
| E1：V-KEY-2（実初期artifact） | pass。artifactは`55ec6e6b…438b`（Policy 7.2.4の値）。key 63件、metadata keyは`config`と`transfer`だけで、一覧にないものは0件。presetのC0とC1-1〜C2-4の9件すべてで、strictな読込みとPointNeXtのstateが一致。state `de822b9a…1607` |
| E2：選定（validationの18動画のframe_order） | pass。ΣM 87（想定どおり）、m_min 2、m_median 3、m_max 15。`failure_code`はnull。選定記録`a3679ce2…8c98` |
| E3：V-INF-2（選定した3つのH5、固定のS5-18 checkpoint） | m_min、m_median、m_maxの3件すべてpass。checkpointは`92514ec0…779b`（pinsと一致）。`predict_h5`と`predict_frame_windows`のどちらでも、ラベルの違いは0、確率の最大差は0.0。point indices、votes、windowsも一致。所要時間はそれぞれ6.5秒、8.5秒、44.5秒 |

**記録としての観察：** V-KEY-2のruntimeは、`device`が`cuda`で、`cuda`と`gpu_name`がnullだった。E1はartifactのkeyとstateを照合する検査であり、GPUを使わないためと考えられる。判定には関係しないが、管理側に確かめてほしい。

### 255.4 session `../.tmp/s5_19_s19_8/20261109T173209Z_v3`

- 15件のファイルを再hashし、ログの記録とすべて一致した。ディレクトリは読取り専用。
- `child_env_refused.txt`、`status.txt`（gateの2回分）、`before_v3.txt`は空だった。
- 2回のgateの`stage5_diff.txt`と`env.txt`は、それぞれ同じhashだった。

### 255.5 管理側への依頼

1. S8-4として、V3（E1〜E3）の結果を受け入れるかを判断してほしい。exit 0は、実行と検査が通ったことを示すだけで、受入の代わりにはならない。
2. 受入の後の次の段階（E4 `input_check`の別承認、S19-9）について、指示がほしい。

E4は未承認、正式学習も未承認である。H4などの既存の留保、期待値の来歴と内容に関する留保、旧結果、internal_testの封印を維持する。

## 256. 管理回答：S254〜S255監査・正式V3受入と次工程（2026-11-10 JST）

### 256.1 監査結果とS8-4の受入

**§255の結果を受け入れ、正式V3（E1〜E3）のrun `20261109T173211Z`を受入済みとする。S8-4およびS19-8のV3検証を完了する。** E4の完了やS19-9の正式学習開始を意味しない。

| 対象 | 管理側の確認結果 |
| --- | --- |
| commitと固定境界 | 実行時`497deec`は承認・同期の文書2件のcommit、現在HEAD `993fa50`は結果の文書commit。監査開始時clean。固定revision `75b794d`からStage5の差はpinsだけ |
| ログ | commitログSHA-256 `7d9d9c4e4164bed33f48648c0d7cf64880f66ab1efaa2620255bceeaa2830cdf`、実行ログ`4c2261fe2435d723f36d3cb431bc04d32b0ed27e313a04dfa29e1962609860f0`を再計算し一致。全文で開始gate・launcher・run照合・終了gateの成功とexit 0を確認 |
| hashとsession | 実行ログ掲載26件（ツール・基準記録・pinsの11件とsession15件）のhashを再計算して全一致。共有run5ファイルのhashは§255.3と全一致し、読取り専用。開始前一覧・拒否環境・両gate status・wait記録は空 |
| 正式summary | SHA-256 `985922d628c43b97e1b552c878196ce9d03535cf08da9dcce310490db1e95128`。想定4件を一度ずつ収集、4件pass、未収集・重複・不合格なし。呼出し2件ともexit 0 |
| gateとsource | 自身のgateのV1・V2・pins確認は全true。4結果のsource89件は候補一覧と整合し、pinsだけ承認digestへの置換。全fixtureも承認digestと一致。外側両gateでHEAD不変・clean、97件一致、J-1環境・正式V1/V2一致を確認 |
| E1 | 既定artifact hash、key63、metadataの未許可keyなし。9 presetすべてstrict_load・PointNeXt state一致 |
| E2 | selection成功、ΣM=87、m_min/median/max=2/3/15、failure_codeなし。E2はselectionの成功記録であり、4件のcaseとは別に確認 |
| E3 | 固定checkpoint hashはpinsと一致。3件とも両legacy経路とのラベル差0、確率最大差0.0、point indices・votes・windows一致 |
| 時間・GPU | launcher約144秒、上限9000秒以内、exit 0・残存process 0。GPU事前確認通過、3回のsampleと事後記録に矛盾なし。sample間も含めた完全な専有の証明とは扱わない |

監査はrepository・共有記録・ログの静的照合に限定した。private領域、H5、checkpoint、実artifactは管理側で開いておらず、GPU検査・推論を再実行していない。今回の一致は選定した3例と固定checkpointにおける互換性の証跡であり、context機構の精度改善や全データへの一般化を示さない。

### 256.2 E1 runtime表記の判断（§255.3）

**E1の`cuda: null`・`gpu_name: null`は受入を妨げない。** コードではruntimeを`device=cfg.device`（既定`cuda`）、CUDA/GPU情報はnullとして初期化する。E1は`CUDA_VISIBLE_DEVICES=""`の子processで、artifactを`map_location="cpu"`で読む。E1結果はこの段階のruntimeで保存され、E3の結果が返った後に初めてCUDA版とGPU名が更新される。

したがって、E1行の`device: cuda`は親の設定値であり、E1でGPUを使った証拠ではない。E3の3行にはCUDA 12.8・RTX 5090が記録されている。§255の推測をこの実装上の説明で確定し、E1をCPU上のkey・state照合として解釈する。今回の保存記録は書き換えず、この表記だけを理由に固定コード改修や再実行を要求しない。後日runtime schemaを見直す場合は設定値と実使用デバイスを区別する。

### 256.3 次の依頼範囲とユーザー判断

1. 実装チャットは本回答を管理書へ同期し、正式V3のrun ID・summary hash・受入範囲と、E4が残ることを記録する。
2. **次はE4 `input_check`の別承認用計画・実行手順を提出する。** 固定済みスクリプトとpins、入力契約・読取り範囲、共有／private出力境界、開始条件、時間・資源上限、停止条件、受入条件を整理する。既存計画との差分がなければ明記し、不要な再実装は行わない。本回答は計画作成を認めるもので、E4の実データ読取り・実行承認ではない。
3. S19-9の開始条件を併せて整理する。E4の受入、最終sourceとA-CMPの整合・12 ID／67 caseの収集完了と全必須pass・自己検査、9条件seed42の初期各epoch1の順序・checkpoint継続・予算を確認できる資料を準備する。正式学習は別途開始承認を受ける。
4. 今回のrun・session・ログ、旧診断記録を保持する。V3の追加実行、閾値・期待値の調整、対象拡張は行わない。

**今回のV3受入と次の計画作成に追加のユーザー判断は不要。** E4の資源・時間予算等で新たな判断が必要かは、提出された具体的計画に基づいて示す。V3の時間予算了承をE4や正式学習へ自動的に拡張しない。H4等の既存留保、期待値の来歴・内容に関する留保とinternal_test封印を継続する。

## 257. §256の同期、E4（`input_check`）の計画、S19-9の開始条件（2026-11-10 JST）

§256を受け、管理書を版174に同期した。正式V3のrun ID、summary hash、受入の範囲を記録し、E4が残ることを明記した。本節では、E4の別承認のための計画と、S19-9の開始条件の整理を提出する。**E4の実行と実データの読取りは、まだ依頼していない。** 判断をお願いしたいのは、§257.4のK9-1〜K9-3である。本節を書くにあたって、Stage5のコード、候補一覧、共有記録を静的に読んだ。private領域、split list、H5は開いていない。

### 257.1 既存計画のうち、そのまま使うもの（再実装しない）

E4の本体は、4e-4計画（版18）の§4、§6.7、§7、§10のとおりに実装済みである。固定source（`75b794d`）に含まれ、合成の確認は§168と§179で受入済み。**本体のコードには、変更も再実装も要らない。**

| 項目 | 内容（コードで確認） |
| --- | --- |
| 固定ファイル（候補一覧のhash） | 次の5件。launcher `checks/real_h5/check_stage5_s5_19_inputs.sh` `3fbc3a4d6a9cb185e7a9e7869b725265cf2b84b7766e972b1680c715f71957e3`、`.py` `e2fa20f11dba302a8ae6a96cb7e63172cefcf806450578902c99c12cf4a081f5`、`s5_19_real_common.py` `1c56ea46c0c9a20524140c3d16276175125683b1c0978eec60f2d567aa10c9bc`、`stage5/s519/input_check.py` `6d56b1ad7a1b5d3bb63e54a4e923e98b640ebd504be1529a5ccdaaaa598b9a0d`、規則の抽出元`train_stage5.sh` `54148f04e74e167c9fbe718664e7122a07f29e3d9de184cecd6858551f607cce` |
| 起動の条件 | `CONFIRM_S5_19_E4=1`、`S5_19_E4_WALLTIME_MINUTES`（1〜1440の整数。既定値なし）、`S5_19_APPROVED_PINS_SHA256`（既定値なし。ファイルから導出しない）。どれかが欠ければexit 2で、何も読まない |
| 環境 | `env -i`で許可した項目だけを渡す。`CUDA_VISIBLE_DEVICES=`（空）で、**GPUは使わない**。入力、規則、期待値を差し替える環境変数があれば拒否する |
| 処理の順序（§4の手順1〜8） | (1) 契約、封印、role、重複なしの162件の確認。listとmanifestだけを読み、H5は開かない。(2) heredocを抽出し、固定hashと照合する。pinsを承認digestで読み、期待値ファイルのhashとpinsの値を照合する。(3) 固定listを領域Aに作る。(4) 162件のファイル全体のSHA-256（検査前）。(5) 規則を子processで実行する。(6) 全体のSHA-256（検査後）と、list・期待値の不変の確認。(7) 暫定記録を作る。(8) 親が子の正常終了、上限、pins、共有schemaを確かめてから、確定記録を不可分に作る |
| 読む範囲 | list 3本（train_core 144、validation 18、sanity）とsplitのmanifest・pins。期待値ファイルはhashだけ。162件のH5はファイル全体を2回（hashのため。解釈はしない）。規則が開くdatasetと属性は§4.1のとおりで、座標と特徴量は読まない |
| 出力 | 共有：`.tmp/s5_19_verify/input_check/<UTC>/summary.json`（許可項目だけ、上限100 KB）。止まった場合は固定の失敗コード。private：`/mnt/data/3d_projects/stage5_private_work/s5_19_v3/<UTC>/e4/`（上限10 MB）。確定記録`input_check_record_DO_NOT_SHARE.json`、規則のstdout/stderr、規則のprivate log |
| 共有summaryの項目 | schema、run_id、status（pass／stopped）、failure_code、walltime、所要秒、`git_head`、`git_dirty`、`final_record_temporary_left`、result（ファイル数、前後の一致、pinsの一致、段階別の所要秒、規則・`train_stage5.sh`・検査script・期待値・pins・固定list・identity集合のhash、`input_content_fingerprint`、確定記録のhash） |
| 終了code | 0＝pass。4＝固定コードで停止（自動では繰り返さない）。2＝実行できなかった |
| 上限の強制 | walltime（上限の後に正常終了しても`walltime_exceeded`）、private出力の超過、共有出力の超過で停止する。どの場合もgroupを回収し、固定コードを残す |
| 既知の限界 | 前後hashでは、検査中に変更して元に戻した場合を検出できない。そのため、実行中は入力を更新しない。`record_retract_failed`で止まったrunの記録は、名前にかかわらず使わない |

**現時点の状態：** 共有の`input_check/`ディレクトリはまだない。E4のrunは一度もない。

### 257.2 既存計画との差分（新たに決めること）

**(1) walltimeの値（4e-4計画§6.7：「仮置き120分。確定上限ではない」）**

E4は162件の全体を2回読む。walltimeを決めるには合計サイズが要るが、本チャットはそれを知らない（split listもH5も読まない）。そのため、次のどちらかが必要である。

- **案a（推奨）D0：サイズだけの確認。** ユーザーが実機で、2本のlist（train_core 144、validation 18）にある各ファイルの`stat`の大きさだけを集計する。出力するのは件数と合計byteの2つの数だけ。H5の内容は開かず、pathもidentityも出力しない。listを読む点で実データに触れるので、管理側の承認を要する。
- **案b：** ユーザーが、別の手段で把握している合計サイズを申告する。

walltimeの決め方（提案）：

```text
walltime（分）= ceil( (2 × 合計byte ÷ 50 MiB/s + 規則の時間30分) × 1.5 ÷ 60 )
```

- 50 MiB/sは、ディスクの読込み速度を慎重に見積もった仮の値である。
- 計算結果が120分未満なら、120分とする。
- 決めた値は実行承認で固定し、launcherに渡す。

**(2) 外側の手順（V3と同じgateと記録）**

E4のlauncherは、自分ではHEADもcleanもpinsの範囲も確かめない。summaryに`git_head`と`git_dirty`を記録するだけである。また、端末には固定の進行表示だけを出し、stderrは捨てる。V3と同じ水準にするため、**S19-8の外側の手順に`e4`のmodeを加えることを提案する**（K9-2）。

| 項目 | 内容 |
| --- | --- |
| gate（開始時と終了時） | V3と同じ。HEADの不変、clean、固定revisionとの差がpins 1件、97件一致、pinsが承認値、J-1環境、正式V1とV2が不変。**加えて、正式V3の共有summary（`985922d6…5128`）が不変** |
| GPU | 確かめない（E4はGPUを使わない）。記録もしない |
| run IDの秒 | 共有の`input_check/`と`v3_runs/`の両方で`s8_after_newest`を使う。private側の`s5_19_v3/<UTC>`はV3と同じ根にあり、同じ秒を拒否するため |
| 実行 | 固定launcherをJ-1環境で、`CONFIRM_S5_19_E4=1`、walltime、承認digestの3つを渡して起動する。外側の上限は「walltime＋10分」とする（launcher自身の上限が先に働くはずで、外側は予備）。猶予は60秒 |
| 照合（新しい`check e4`） | 今回新しくできた共有runが1件だけであること。summaryのschemaが正しいこと。`status: pass`、`failure_code: null`、ファイル数162、`contents_unchanged`と`pins_matched`がtrueであること。`pins_sha256`が承認digest、`teacher_expected_sha256`がpinsの値（`2c0187c7…2775`）、`git_head`が実行時のHEAD、`git_dirty`がfalse、walltimeが渡した値、`final_record_temporary_left`がfalseであること。失敗ファイルがなく、launcherの出力の最後が`passed`であること |
| 変更するファイル | `stage5_s5_19_s19_8_run.sh`、`_check.py`、`_check_test.py`（`e4`の正常と拒否のcaseを追加）。すべて`Stage5/`の外。lib、Stage5、候補一覧、pinsは変えない |

**(3) 確定記録の受渡し（S19-9へ）**

学習のlauncherは、`INPUT_CHECK_RECORD`に確定記録のpathを受け取る。pathは`/mnt/data/3d_projects/stage5_private_work/s5_19_v3/<E4のrun ID>/e4/input_check_record_DO_NOT_SHARE.json`に決まっている。共有の要素はrun IDだけである。照合では、ユーザーがこのファイルの`sha256sum`の64桁だけを出力し、summaryの`record_sha256`と一致することを確かめる。中身は表示しない。

### 257.3 E4の承認条件、停止条件、受入条件（案）

| 区分 | 内容 |
| --- | --- |
| 開始条件 | (2)の外側の手順を受け入れ、commitしている。文書をcommitし、作業ツリーがclean。開始gateが通る。walltimeの値と承認digest `7cfaf437…4690`をコマンドに明示する。入力の更新、prepare、V3、学習を並行させない。切れない端末で実行する |
| 時間と資源 | walltimeは承認で固定した値（launcherが強制）。外側はその＋10分で、TERMの後60秒でKILL。CPUだけを使う。private出力は10 MB以下、共有出力は100 KB以下 |
| 停止条件 | launcherのexitが0以外、外側の上限、中断、照合の失敗、終了gateの失敗。止まったら、記録を残して報告する。自動の再実行はしない。期待値と規則は変えない。`record_retract_failed`のrunの記録は使わない |
| 受入条件 | 両方のgateが通る。launcherのexitが0。`check e4`の全項目が通る。sessionと共有runのhashが記録と一致する。確定記録のSHA-256がsummaryの`record_sha256`と一致する |
| 受入後 | E4のrun ID、summaryのhash、`input_content_fingerprint`、`record_sha256`を固定し、S19-9の開始条件に使う。段階別の所要秒（`hash_before`）は、学習の入口が毎attemptで行う全162件の再hashの費用の見積りに使う（4e-4計画§5、§34.2） |

### 257.4 管理側に判断してほしいこと

| ID | 事項 | 推奨 |
| --- | --- | --- |
| **K9-1** | walltimeの根拠となるサイズ | 案a（D0：`stat`だけで件数と合計byteを出す。ユーザーが実行）を承認する。または、ユーザーの申告（案b）とする |
| **K9-2** | 外側の手順への`e4`の追加 | 追加する（§257.2(2)）。承認されれば実装し、check testを実機で実行してもらってから監査を受ける |
| **K9-3** | walltimeの決め方 | §257.2(1)の式とする（最低120分）。値は、D0の結果を見て実行承認時に固定する |

### 257.5 S19-9の開始条件の整理

| # | 条件 | 現在の状態と根拠 | 残ること |
| --- | --- | --- | --- |
| 1 | E4の受入 | 未実行 | §257.3。確定記録のpathとhashを固定する |
| 2 | 最終sourceとA-CMPの整合 | 正式A-CMP run `20261108T153030Z`（S19-6、§220）は67件すべてpassで、`collection_complete`と`all_required_pass`がtrue。run内のselftestは129件pass。**本チャットが本節のために再hashし、source記録の75件すべてが現在のファイルと一致した。pinsはA-CMPのsourceに含まれない**（source記録は1種類だけ） | 開始承認の時点で同じ照合を繰り返し、記録する |
| 3 | sourceの固定 | HEADの差はpinsだけ。学習の入口`train_stage5_s5_19.py` `bb43a163…2d9e`、`.sh` `e95d04e0…e5d8`は候補一覧に含まれる | 開始時にclean、pinsだけの差、97件一致を確かめる（V3・E4と同じgate） |
| 4 | 起動に要る値 | `.sh`は`INPUT_CHECK_RECORD`（E4の確定記録）、`APPROVED_PINS_SHA256`、`CONFIRM=1`、`MODE=new`、`STOP_AFTER_EPOCH=1`、`PRESET`、`SEED=42`、`RUN_ROOT`を求める | `RUN_ROOT`の場所（private側）とディスクの空きを決める |
| 5 | 9条件の順序 | `stage5_s5_19_execution_schedule.csv`の区間1〜9（段階I）：C0→C1-1→C2-1→C1-2→C2-2→C1-3→C2-3→C1-4→C2-4、seed 42、epoch 1 | 順に1つずつ実行し、並行させない。止まったら次へ進まない |
| 6 | checkpointの継続 | 段階IIは`resume_after_budget_gate`（epoch 2〜20）。入口は、attemptごとに確認A（全162件の再hash）と確認B（過去のattemptとのfingerprintの一致）を行う | 段階Iの各runで、epoch 1のcheckpoint、manifest、`attempt_start`のfingerprintを照合する手順を用意する |
| 7 | 予算 | 未測定 | 段階Iの実測（1 epochあたりの時間、checkpointの容量、確認Aの所要時間）から、段階II（9×19 epoch）と段階III・IV（seed 100と200、18×20 epoch）の時間と容量を見積もり、予算gateとする。**学習の時間予算は、V3の了承とは別に、ユーザーの了承が要る** |

S19-9の実行手順（外側の手順の`train`のmodeを含む）は、E4の受入の後に、上の残りの項目と合わせて提出する。

E4の実行、実データの読取り（D0を含む）、S19-9の正式学習は、未承認である。H4などの既存の留保、期待値の来歴と内容に関する留保、旧結果、internal_testの封印を維持する。

## 258. 管理回答：S257監査・K9-1〜3と実装条件（2026-11-10 JST）

### 258.1 監査結果

**計画の方向性を受け入れ、以下の補足を反映した準備・外側実装へ進んでよい。E4本体の実行承認ではない。** 固定E4本体を再実装する必要は、今回の監査では認められない。

- 監査開始時HEAD `37a7bd4`、作業ツリーclean。§257.1の固定5ファイルのSHA-256は再計算して記載値と全一致した。
- E4本体の契約確認、期待値hash照合、全162件の前後hash、規則実行、暫定記録と親による確定、共有schema・上限の処理は計画と整合する。
- 正式A-CMP run `20261108T153030Z`は67件pass、収集完了・全必須pass。source75件は1種類で現在のファイルと全一致し、selftestの129件pass記録も確認した。これは現在の整合確認であり、S19-9開始時の再照合を省略する理由にはしない。
- §257.1の環境説明は精密化すること。Python本体は拒否対象変数を検出するが、shell launcherの`env -i`は許可外の継承変数をまず除去する。したがって「親環境にあるだけで必ず拒否する」とは限らない。外側での継承環境確認と、子へ渡す環境を区別して記述する。固定本体の改修要求ではない。

監査はコードと共有記録の静的照合のみで、split list・private領域・H5にはアクセスしていない。

### 258.2 K9-1：D0の採用と対象範囲

**案aを採用し、ユーザー実機で行うD0の限定読取りを承認する。** 実装チャットは実行前に、次の条件を満たす具体的コマンド／スクリプトを提出し、静的監査を受けること。対象や出力を拡張する承認ではない。

- E4と同じ固定train_core・validation listを使い、各144件・18件、合計162件と重複なしを確認する。対象を探索で広げず、sanityを合算せず、internal_testのlist・H5を読まない。
- listを読む以外は、対象ファイルの存在・通常ファイルであることと`stat`のサイズだけを確認する。H5を開く、内容hashを取る、規則・推論を走らせる処理を含めない。
- 成功時の共有出力は件数と合計byteだけ。欠損・権限・形式エラー時は固定コードで停止し、path・identity・例外本文・部分集計を表示しない。
- 入力更新と並行させず、固定listの選択方法・処理上限・ログ保存方法を手順に明記する。これはサイズの観測であり、E4の契約検証・封印確認・内容検証の代替ではない。

既知の合計サイズの申告（案b）を新たにユーザーへ求める必要はない。D0の範囲内の実行に追加のユーザー判断は不要だが、具体手順を未確認のまま実行しない。

### 258.3 K9-2：外側e4 modeの追加

**追加を承認する。** Stage5本体・候補一覧・pinsを変えず、外側の3ファイルを実装する。次を計画・実装・合成検査へ反映する。

1. **共有summaryの厳密な照合：** 許可ファイル・schemaのキーと型・容量、run_idと今回の新規directoryの一致、未知ファイル・重複run・欠損・失敗記録を確認する。§257.2のpass条件に加え、`teacher_rules_sha256`、`train_stage5_sh_sha256`、`check_scripts_sha256`を固定コードから得た基準と照合する。単に64桁の形式が正しいだけでは合格させない。後者の集約hashは本体と同じ対象集合・JSON直列化方式で求める。identity・list・fingerprint・recordのhashは、共有情報から独立再計算できるものと、後続へ固定する観測値を区別する。
2. **開始・終了gateとrun分離：** 正式V3のrun IDと完全なsummary hashを固定し、既存V1/V2・pins・固定sourceの条件を維持する。input_checkとv3_runs双方の秒待ちを使用し、prepare・V3・E4・学習を並行実行しない。private側の衝突を完全に予防できるとは断言せず、衝突した場合は既存launcherの拒否を保持する。
3. **時間と環境：** walltimeを引数で明示し、整数1〜1440以外・欠落をファイルアクセス前に拒否する。GPU検査・samplerは起動しない。内側walltime、外側＋10分、TERM後60秒の境界を記録する。
4. **外側の合成検査：** checker正常・拒否caseだけでなく、mode分岐、引数・環境の引渡し、GPU非起動、開始gate失敗時にlauncherへ到達しないこと、異常終了・timeout・終了gate失敗、prepare/v3の既存動作を確認する。実データやGPUを使わないmockで行い、コード監査と実機合成確認を経てE4実行承認を依頼する。既存checkerテストだけで外側接続も検証済みとは扱わない。
5. **確定記録の照合：** ユーザー実機でのhash確認は、受入対象runの既定pathに限定し、成功時は64桁だけ、失敗時は固定コードだけを共有する。通常の`sha256sum`はpathも出すため、そのままの出力を共有しない。停止run、とくに`record_retract_failed`の記録は使用不可とする。管理側でprivateファイルを開かず、ユーザー実行記録を根拠として区別する。

### 258.4 K9-3：時間予算算定方式

**予算案の算定方法として採用する。** 合計byteをBとして、次の整数分を計算する。

```text
W = max(120, ceil(((2 * B / (50 * 1024 * 1024) + 30 * 60) * 1.5) / 60))
```

50 MiB/s、規則30分、係数1.5はいずれも未実測の見積りであり、完走保証ではない。Bと代入計算、W、外側上限W＋10分、終了猶予60秒を提出する。Wが1440分を超える場合は、上限へ丸めたり本体制限を緩めたりせず再計画する。停止時の自動延長・再実行は認めない。

**具体的なE4時間予算へのユーザー了承は、D0後の算定結果を示して実行承認までに得る。** 現時点で120分を確定承認したとは扱わず、V3の了承も流用しない。

### 258.5 次工程とユーザー判断

実装チャットは本回答を管理書と計画に反映し、D0の具体手順と外側e4実装・合成検査を提出する。D0の結果から時間予算を確定し、コード・合成結果・実行手順を受け入れた後に、E4を別途実行承認する。

S19-9の開始条件整理は妥当である。A-CMPは12 ID・67 caseとselftest、最終sourceとの整合を開始時に確認する。E4の受入後、RUN_ROOT・空き容量・初期9epochの時間上限・停止と継続条件を含む学習計画を別途提出する。正式学習を外側の既存modeへ自動追加して実行しない。

**今すぐ必要な追加ユーザー判断はない。** 次に必要なのはD0後の具体的E4時間予算への了承であり、正式学習の資源・時間予算はさらに別判断とする。E4本体実行・S19-9は未承認。H4等の既存留保、期待値の来歴・内容の留保、旧結果とinternal_test封印を継続する。

## 259. §258の同期、D0の手順の提出、外側の`e4`の実装方針（2026-11-10 JST）

§258を受け、管理書を版175に同期した。本節では、**D0の具体的な手順（スクリプト、合成テスト、コマンド）を提出し、静的監査をお願いする**（§258.2）。外側の`e4`は、§258.3の5項目を反映して実装中であり、次の節で提出する。

**文書の復元（2回目）：** 今回の§258の追記でも、§256のときと同じ6行が冒頭の版または状態の行に置き換わっていた。更新履歴の見出し行と、過去の節の表の`| 状態 |`の5行である。本チャットがHEAD（`37a7bd4`）の内容に戻した。原因は、冒頭の行を置き換える処理が、同じ形で始まるほかの行にも当たったことだと考えられる。次回からは、冒頭の7行目と10行目だけを置き換えてほしい。

### 259.1 §258.1の訂正：E4の環境の説明

§257.1の「入力、規則、期待値を差し替える環境変数があれば拒否する」を、次のとおり精密にする。固定本体の変更ではない。

- **launcher（`.sh`）：** `env -i`で始め、許可した項目（`CUDA_VISIBLE_DEVICES=`（空）、`CONDA_PREFIX`、`LD_LIBRARY_PATH`、`PATH`、`HOME`、`USER`、`LOGNAME`、`LANG`、`LC_ALL`、`LC_CTYPE`、`TERM`）だけをPythonに渡す。親の環境にある許可外の変数は、ここで**除かれる**。拒否はされない。
- **Python本体：** 親と子の両方で、`FORBIDDEN_ENVIRONMENT`の11個の名前（`EMIT_TEACHER_EXPECTED`、`TRAIN_LIST`など）を検出したら拒否する（`forbidden_environment`）。launcher経由では除かれた後なので、通常は働かない。直接起動したときの防御である。
- **外側の`e4`：** 継承した環境を記録する（`inherited_env.txt`、V3と同じ）。J-1の子環境だけを固定launcherに渡す。

### 259.2 D0の手順（§258.2）

| 項目 | 内容 |
| --- | --- |
| スクリプト | `docs/stage5/s5-19/stage5_s5_19_s19_8_d0_size.py`（SHA-256 `5823d1c4baf1c2c3610360e5b98ec5bb7f3fdaf4d625a07961947388255c118b`）。標準ライブラリだけを使い、Stage5のコードはimportしない |
| 読むもの | E4と同じ固定の2本のlistだけである。`/mnt/data/3d_projects/stage5_splits/s5_16_step0_bprime/`の`train_core_144.txt`と`validation_18.txt`。sanityのlistは読まず、合算もしない。internal_testのlistとH5は読まない。ディレクトリの探索はしない |
| listの読み方 | `stage5.utils.h5_io.read_path_list`と同じ規則：空行と`#`の行を飛ばし、相対の行はlistのディレクトリを基準にする。importを避けるため、スクリプト内に同じ規則を書き直した |
| 確認 | 件数がtrain 144、validation 18であること。重複がないこと（path文字列と実体pathの両方で確かめる）。各ファイルを`os.stat`し、存在すること、通常ファイルであること、サイズ。**ファイルを開かない。hashも取らない。規則も推論も実行しない** |
| 出力（stdoutにJSON 1行だけ） | 通ったとき：`files`（162）、`total_bytes`（B）、`walltime_minutes`（W）、`outer_limit_minutes`（W＋10）、`walltime_over_1440`。止まったとき：固定コードだけ（`list_unreadable`、`count_mismatch`、`duplicate_inputs`、`input_missing`、`input_not_permitted`、`input_stat_failed`、`input_not_regular_file`、`d0_failed`）。どの場合も、path、identity、ファイル名、例外の本文、途中の集計は出さない |
| Wの式 | §258.4のとおり：`W = max(120, ceil(((2 * B / (50 * 1024 * 1024) + 30 * 60) * 1.5) / 60))`。1440を超えても丸めず、`walltime_over_1440: true`として報告する（その場合は再計画） |
| 終了code | 0＝通過、4＝固定コードで停止 |
| 処理の上限 | `timeout 300`（5分）。statを162回するだけである |
| 前提 | 入力の更新、E4、V3、学習と並行させない |
| 意味 | サイズの観測であり、E4の契約、封印、内容の検証の代わりにはならない |

**合成テスト：** `stage5_s5_19_s19_8_d0_size_test.py`（SHA-256 `3d8c6f0a736767ce82edbaf8f9aa3d73c722d1a9a92984c371b8ac6d61ff06d3`、15件）。一時ディレクトリの合成listと合成ファイルだけを使う。

| 区分 | case |
| --- | --- |
| 正常 | 162件と合計（コメント行と空行を飛ばす）、Wの下限120とW＋10 |
| 件数 | 143件と19件の組、sanityのような余分な1行を拒否する |
| 重複 | 同じpath、symbolic linkを通した同じファイルを拒否する |
| 存在と種類 | 欠損、ファイルの代わりにディレクトリを拒否する |
| listの読み方 | 相対の行をlistのディレクトリを基準にして解決する。listを読めなければ拒否する |
| 出力 | 通ったときも止まったときも、1行のJSONで、pathもファイル名も含まない |
| 式 | 100 GiBで148分、0 byteで120分、2000 GiBで1440を超えても丸めない |

開発コンテナでは`py_compile`だけを確かめた。テストは実機で実行してもらう。

### 259.3 D0のコマンド（監査の後に実行）

```bash
cd /mnt/data/3d_projects/models/Stage5
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
D=../docs/stage5/s5-19
T=../.tmp/log_$(date +%y%m%d)_s259_d0_test.log
L=../.tmp/log_$(date +%y%m%d)_s259_d0.log
if [ -e "${T}" ] || [ -e "${L}" ]; then echo "log exists; refusing to overwrite"
elif ! printf '%s\n' "5823d1c4baf1c2c3610360e5b98ec5bb7f3fdaf4d625a07961947388255c118b  ${D}/stage5_s5_19_s19_8_d0_size.py" \
  "3d8c6f0a736767ce82edbaf8f9aa3d73c722d1a9a92984c371b8ac6d61ff06d3  ${D}/stage5_s5_19_s19_8_d0_size_test.py" | sha256sum -c --quiet
then echo "D0 files differ; not run"
else
  "${PY}" -I ${D}/stage5_s5_19_s19_8_d0_size_test.py > "${T}" 2>&1; echo "exit=$?" >> "${T}"; tail -n 2 "${T}"
  if grep -q '^exit=0$' "${T}"; then
    timeout 300 "${PY}" -I ${D}/stage5_s5_19_s19_8_d0_size.py > "${L}" 2>&1; echo "exit=$?" >> "${L}"; cat "${L}"
  else echo "test failed; D0 not run"; fi
fi
```

**期待する結果：** テストは`15 passed, 0 failed`と`exit=0`。D0は1行のJSON（`"status": "pass"`、`"files": 162`）と`exit=0`。ログは2つとも共有してよい（数値と固定コードしか出ない）。

### 259.4 外側の`e4`の実装方針（§258.3を反映、実装中）

1. **summaryの照合：**
   - 共有runのファイルの集合：通ったときは`summary.json`だけ。schemaのキーと型、サイズ、run_idが新しいディレクトリの名前と一致すること。未知のファイル、2つ目のrun、欠損、失敗の記録は拒否する。
   - `teacher_rules_sha256`は、`input_check.TEACHER_RULES_SHA256`の固定値と照合する。`train_stage5_sh_sha256`は、候補一覧の`train_stage5.sh`の値と照合する。`check_scripts_sha256`は、本体の`ic.scripts_sha256`と同じ対象と同じJSON直列化で、外側が独立に計算した値と照合する（対象の一覧は本体のコードから読む）。
   - 共有情報から再計算できないもの（list、identity、fingerprint、recordのhash）は、観測値として後続に固定する値と区別して記録する。
2. **gateとrunの分離：** 正式V3のrun IDと完全なsummary hashを固定してgateに加える。`input_check/`と`v3_runs/`の両方で秒を待つ。private側の衝突は完全には防げないので、その場合は固定launcherの拒否（`exist_ok=False`）に任せる。
3. **時間と環境：** walltimeは引数で必須とし、1〜1440の整数以外と欠落は、ファイルに触れる前に拒否する。GPUの確認とsamplerは起動しない。内側のW、外側のW＋10分、TERMの後60秒を記録する。
4. **合成検査：** checkerの正常と拒否のcaseに加え、`run.sh`そのものをmockの下で動かす検査を作る。対象は、modeの分岐、引数と環境の受渡し、GPUを起動しないこと、開始gateが失敗したときにlauncherへ到達しないこと、launcherの異常終了、timeout、終了gateの失敗、prepareとv3の既存の動作。そのため、`run.sh`の固定path（Stage5のディレクトリ、python、共有の根）を、テストのときだけ差し替えられる形にする必要がある。本番の値と、本番では差し替えられないことは、合成検査で確かめる。
5. **確定記録のhash：** 受入対象のrunの既定pathだけを対象にする。通ったら64桁だけ、失敗したら固定コードだけを出す小さなコマンドを用意する。`sha256sum`の出力（pathを含む）は、そのまま共有しない。

4の`run.sh`の差し替え方は、外側の手順の構造の変更になる。そのため、実装を提出するときに、差分と、本番の値が変わらないことの確認を合わせて示す。

E4の実行、D0の実行（監査の前）、S19-9の正式学習は、未承認である。H4などの既存の留保、期待値の来歴と内容に関する留保、旧結果、internal_testの封印を維持する。

## 260. 管理回答：S259監査・D0手順の条件付き受入（2026-11-10 JST）

### 260.1 監査結果

**D0のコードと合成検査の構成を受け入れる。§260.2の実行手順修正を反映し、合成15件成功を確認した後、D0を1回実行してよい。** E4本体は引き続き未承認である。

- 監査開始時HEAD `4d6e17b`、clean。D0本体・testのSHA-256は§259.2と一致し、Python構文の静的確認と§259.3の`bash -n`は通過した。実テスト・D0・実データ読取りはこちらでは行っていない。
- listの解析は`read_path_list`と同じ空行・コメント・相対path規則。固定2本のlist、144＋18件、文字列とrealpathの重複検査、通常ファイルのstatによる集計を確認した。sanityを加算せず、H5のopen・内容hash・規則・推論は行わない。realpathによるlink解決も属性確認であり、H5内容は読まない。
- 成功時のWとW＋10分、1440超過flagはBだけから導く予算案であり、識別情報ではない。§258.2の「件数と合計byteだけ」に対するこの限定的な数値項目追加は認める。Wは実行承認値にはならない。
- 15件の合成caseは正常、件数、path/link重複、欠損・非通常ファイル、list解析、出力、算定式を確認する構成。ただし`count:sanity_style_extra_line_refused`は実際には143/19からtrainへ1行足した144/19で拒否するcaseであり、145/18を検証したとは記述しない。件数条件自体はコードで両方独立に確認されており、今回の実行阻害事項とはしない。
- 重複検査はpath文字列・realpathの範囲であり、異なるpathのhard linkまで識別するものではない。D0はサイズ観測であり、E4の契約・identity・封印の検査を代替しない。

### 260.2 実行手順の修正と承認条件

**修正1件：§259.3の`timeout 300`を`timeout --kill-after=60s 300s`へ変更する。** 現行の指定は300秒後にTERMを送るだけで、終了しないprocessへのKILL期限がない。「5分で必ず回収できる」とは扱えない。修正後は300秒でTERM、さらに60秒でKILLする条件とする。OS側の割込み不能I/O等による終了遅延まで保証するものではない。

実装チャットはこのコマンドと§259.2の上限説明を同期する。**この限定修正だけであれば、再度の管理判断は不要。** 本体・testの承認対象hashは§259のまま維持する。

1. 文書同期・commit後にcleanを確認し、§259.3のhash照合、実機合成検査を行う。
2. 合成結果の15件成功・失敗0と終了code 0を確認できた場合だけ、上記修正済みtimeoutでD0を1回実行する。入力更新、E4、V3、学習と並行しない。
3. D0の成功時は162件・B・W等のJSONと終了codeを提出する。timeoutの124、強制終了の137、その他の非0は停止であり、JSONがない場合も成功としない。自動再実行しない。
4. 本体が処理する通常の例外は固定コードになるが、Python起動失敗・import失敗や合成test自身の未捕捉例外まで「数値と固定コードしか出ない」とは保証できない。正常形式以外のログが出た場合は、そのまま共有せずpath・例外本文を含まない固定の停止報告を行い、元ログは実機に保持する。

D0の300秒＋終了猶予60秒は、この限定メタデータ確認の処理上限として採用する。追加のユーザー判断は不要。E4の時間予算はD0結果から別途算定し、ユーザー了承を得る。

### 260.3 外側e4と文書の扱い

§259.1の環境説明の訂正、および§259.4の実装方針は§258に整合する。ただし外側e4の実装自体は未提出であり、コード受入・E4実行承認はまだ行わない。mock用path差替えはテスト側だけで成立させ、本番入口へ環境変数やCLIによる差替え経路を新設しない。実装差分と合成検査で確認する。

§259で報告された過去6行の誤置換は、管理側のメタ情報更新処理が冒頭以外の表にも一致したことによるものだった。復元対応を受け入れる。今回は冒頭メタ情報だけを限定更新し、履歴への1行追加と本節追記以外の過去節を変更しない。

次はD0の合成結果・実測結果と外側e4実装を提出する。E4本体実行・S19-9正式学習は未承認。既存留保とinternal_test封印を維持する。

## 261. §260の同期とD0の実行手順の修正（2026-11-10 JST）

§260を受け、管理書を版176に同期した。D0の本体とテストは変えていない。承認対象のhashは§259のままである（本体`5823d1c4…118b`、テスト`3d8c6f0a…06d3`）。

### 261.1 修正と補足

- **上限（§260.2の修正）：** §259.2の「`timeout 300`（5分）」は、「`timeout --kill-after=60s 300s`。300秒でTERMを送り、さらに60秒でKILLする」と読み替える。OSの割込み不能なI/Oなどによる終了の遅れまでは保証しない。
- **caseの名前（§260.1）：** `count:sanity_style_extra_line_refused`は、143件と19件の組のtrainに1行を足した、144件と19件の組を拒否するcaseである。145件と18件の組を確かめたものではない。件数の条件はtrainとvalidationで別々にコードが確かめている。テストのhashを保つため、名前は変えない。
- **重複の検査の範囲：** path文字列と実体path（realpath）の範囲である。異なるpathのhard linkは区別しない。

### 261.2 D0のコマンド（§259.3を修正）

**変更点は2つだけ：** `timeout --kill-after=60s 300s`にしたこと。止まったときに、ログを表示せず、終了codeだけを表示すること。

```bash
cd /mnt/data/3d_projects/models/Stage5
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
D=../docs/stage5/s5-19
T=../.tmp/log_$(date +%y%m%d)_s261_d0_test.log
L=../.tmp/log_$(date +%y%m%d)_s261_d0.log
if [ -e "${T}" ] || [ -e "${L}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not run"
elif ! printf '%s\n' "5823d1c4baf1c2c3610360e5b98ec5bb7f3fdaf4d625a07961947388255c118b  ${D}/stage5_s5_19_s19_8_d0_size.py" \
  "3d8c6f0a736767ce82edbaf8f9aa3d73c722d1a9a92984c371b8ac6d61ff06d3  ${D}/stage5_s5_19_s19_8_d0_size_test.py" | sha256sum -c --quiet
then echo "D0 files differ; not run"
else
  "${PY}" -I ${D}/stage5_s5_19_s19_8_d0_size_test.py > "${T}" 2>&1; echo "exit=$?" >> "${T}"; tail -n 2 "${T}"
  if grep -q '^d0_size_test: 15 passed, 0 failed$' "${T}" && grep -q '^exit=0$' "${T}"; then
    timeout --kill-after=60s 300s "${PY}" -I ${D}/stage5_s5_19_s19_8_d0_size.py > "${L}" 2>&1; echo "exit=$?" >> "${L}"
    if [ "$(wc -l < "${L}")" = 2 ] && grep -q '^exit=0$' "${L}"; then cat "${L}"; else echo "D0 stopped: $(tail -n 1 "${L}") (log kept; not shown)"; fi
  else echo "test did not pass; D0 not run"; fi
fi
```

**期待する結果：**
- テスト：`d0_size_test: 15 passed, 0 failed`と`exit=0`
- D0：`"status": "pass"`、`"files": 162`のJSON 1行と`exit=0`

**止まった場合：** 124（timeout）、137（KILL）、そのほかの0以外は停止である。JSONが出ない場合も、成功とは扱わない。自動では再実行しない。正常な形以外の出力が出た場合、そのログは共有せず、終了codeだけを報告する。元のログは実機に残す。テストのログが正常な形でない場合も同じである。

E4の実行とS19-9の正式学習は未承認である。外側の`e4`は実装中で、§260.3の条件（mockのpathの差替えはテスト側だけで成り立たせ、本番の入口に差替えの経路を作らない）を反映して提出する。既存の留保とinternal_testの封印を維持する。

## 262. D0の結果、E4の時間予算の算定、ユーザー了承の依頼（2026-11-10 JST）

§260と§261に従い、文書をcommitしてから、合成テストとD0を1回だけ実行した。**合成テストは15件すべて通り、D0も通った。どちらもexit 0である。** 本チャットはログ3本を全文で照合した。どのログにもpath、identity、例外の本文は含まれていない。

### 262.1 ログ

| ログ | SHA-256 | 内容 |
| --- | --- | --- |
| `.tmp/log_261110_s261_commit.log` | `cd11bbbd82f6e0b5388306c6dea2262267cc755afc28087c6e709c83d81e9d6c` | commit `ca1c2189bb9084ff89843ae683ab0d272f094c6b`（親`4d6e17b`）。含むのは文書2件だけ。clean、exit 0 |
| `.tmp/log_261110_s261_d0_test.log` | `0d3f95198107facf2949cbd2211eabeb830916f21361ea2108795e05ff2b964e` | 15件すべてpass（§259.2の15 case名と一致）、`15 passed, 0 failed`、exit 0 |
| `.tmp/log_261110_s261_d0.log` | `df9c00b3c9c62cbc88870e3c9b15725f92caad09b0a0111700aacc8a5ecd5f21` | JSON 1行とexit 0の2行だけ |

D0の出力は次のとおり。

```text
{"check": "d0_size", "files": 162, "outer_limit_minutes": 130, "status": "pass", "total_bytes": 810648410, "walltime_minutes": 120, "walltime_over_1440": false}
```

### 262.2 Wの算定（§258.4）

B＝810,648,410 byte（約773.1 MiB）を代入する。

| 段階 | 値 |
| --- | --- |
| 2回の全体読取り：2 × B ÷ (50 × 1024 × 1024) | 30.92秒 |
| ＋規則の30分（1800秒） | 1830.92秒 |
| ×1.5 | 2746.39秒 |
| ÷60、切上げ | 46分 |
| max(120, 46) | **W＝120分** |

- 本チャットの検算は、D0の出力（`walltime_minutes: 120`、`outer_limit_minutes: 130`）と一致した。
- 1440分を超えていない（`walltime_over_1440: false`）。
- 下限の120分が効いている。式の値（46分）は見積りであり、50 MiB/s、規則の30分、係数1.5は、どれも実測していない。
- 入力が約773 MiBと小さいため、2回の全体読取りにかかる時間は短い見込みである。実際の所要時間は、E4のsummaryの`phase_seconds`で分かる。

### 262.3 E4の時間予算（ユーザーの了承を依頼）

| 項目 | 値 |
| --- | --- |
| E4 launcherの内側の上限（`S5_19_E4_WALLTIME_MINUTES`） | **120分**。launcherが強制する。上限の後に終わっても`walltime_exceeded`とし、成功とは扱わない |
| 外側の上限（外側`e4`） | 130分（W＋10分）。上限に達したら、process群にTERMを送り、60秒後にKILLする |
| 含まないもの | 開始と終了のgate、回収、前後の処理 |
| 資源 | CPUだけ。GPUは使わない。private出力は10 MB以下、共有出力は100 KB以下 |
| 停止したとき | 延長も自動の再実行もしない |

**この予算は、E4の実行承認までにユーザーの明示的な了承が要る（§258.4）。** V3の了承は流用しない。

### 262.4 次の作業

1. ユーザーが§262.3を了承する（または変更を求める）。
2. 本チャットが外側の`e4`の実装と合成検査を提出する（§258.3、§260.3）。
3. 管理側がコード、合成結果、実行手順を受け入れた後に、E4の実行を別途承認する。

E4の実行とS19-9の正式学習は、未承認である。既存の留保とinternal_testの封印を維持する。

## 263. 管理回答：S261〜S262監査・D0受入とE4時間予算の了承（2026-11-10 JST）

### 263.1 監査結果

**D0の合成検査とサイズ確認の結果を受け入れる。** 予算算定に使う値は162件・810,648,410 bytesとする。

| 対象 | 管理側の確認結果 |
| --- | --- |
| commit・現状 | `ca1c218`は実行前の文書2件のcommit、親は`4d6e17b`。現在HEAD `5041fec`、監査開始時clean。commitログのclean・exit 0と整合 |
| 3ログ | 全文を確認しSHA-256を再計算。commit `cd11bbbd…9d6c`、test `0d3f9519…964e`、D0 `df9c00b3…5f21`は§262.1の64桁とすべて一致 |
| 固定コード | D0本体`5823d1c4…118b`、test `3d8c6f0a…06d3`の実ファイルhashが承認対象と一致 |
| 合成結果 | 記録された15 caseはすべてpass、集計15 passed・0 failed、exit 0。既知の件数case名の解釈は§261.1どおり |
| D0 | JSON 1行とexit 0。files=162、total_bytes=810648410、W=120、outer=130、over_1440=false。部分集計や対象path・identity・例外本文の出力なし |
| 計算 | Bは約773.0946 MiB。2回読取りの仮見積り30.9238秒、規則1800秒を足して1.5倍すると2746.3857秒。分へ切上げ46分、下限適用でW=120分、外側130分。§262.2と一致 |

§261.2には終了猶予の追加、clean確認、合成15件成功を条件とするD0起動が反映されている。今回確認したのは成功記録であり、実行時間やI/O速度の測定結果ではない。式の50 MiB/s・規則30分・係数1.5は引き続き仮定である。D0はE4の契約・内容検証を代替しない。

§262冒頭の「どのログにもpathを含まない」は、厳密にはcommitログがrepositoryの文書pathを含むため、「対象データのpath・identity・例外本文を含まない」と読む。データ情報の漏出は見つからず、受入を妨げない。

本監査では共有ログとrepositoryのみを読み、split list・H5・private領域へのアクセス、合成検査やD0の再実行は行っていない。

### 263.2 E4時間予算へのユーザー了承

今回、ユーザーから「E4時間予算については承認できます」と明示的な回答を受けた。**§262.3の次の予算を了承済みとして固定する。**

- E4内側walltime：**120分**（`S5_19_E4_WALLTIME_MINUTES=120`）。
- 外側上限：**130分**。上限時はprocess群にTERM、その後60秒でKILL。
- 開始・終了gate、回収、前後処理は上記時間に含めない。
- CPUのみ、GPU不使用。private出力10 MB以下・共有出力100 KB以下。停止時の延長・自動再実行なし。

同じ予算について再度の了承を求める必要はない。**これは時間予算の了承であり、未提出の外側e4コードやE4本体実行を承認したものではない。**

### 263.3 次の作業と承認境界

実装チャットは本回答を管理書へ同期し、外側e4のコード差分・合成検査・実行手順を§258.3と§260.3に従って提出する。今回の予算を引数・外側上限・提出手順へ一貫して反映する。コード監査と合成結果・開始条件の確認後、E4の実行を別途承認する。

D0の追加実行は不要。**現時点で追加のユーザー判断はない。** E4本体実行とS19-9正式学習は未承認であり、正式学習の予算は別判断とする。既存留保、旧結果とinternal_test封印を継続する。

## 264. §263の同期、外側`e4`の実装、合成検査の手順（2026-11-10 JST）

§263を受け、管理書を版178に同期した。E4の時間予算（内側120分、外側130分、TERMの後60秒でKILL）は了承済みである。本節では、§258.3と§260.3に従った外側`e4`の実装を提出する。**合成検査は実機でまだ実行していない**（開発コンテナでは`py_compile`と`bash -n`だけを確かめた）。Stage5、候補一覧、pins、`lib.sh`、D0のファイルは変えていない。

### 264.1 変更したファイル（すべて`Stage5/`の外）

| ファイル | SHA-256 | 変更 |
| --- | --- | --- |
| `stage5_s5_19_s19_8_run.sh` | `54553d0eb9660a6ab058dcb69c7f308df3f9c7c6ca6cf4afde29d6a30d097477`（前`ec1c6690…a007`） | `e4`のmodeを追加 |
| `stage5_s5_19_s19_8_check.py` | `c2faa358fab690b34de1d38c4c13d06c752b7a93a61208dfa0c6b7efc5634a5a`（前`9ea7e377…c4fb`） | `e4`と`v3_accepted`を追加。`stage5_diff`の`--mode`に`e4`を追加 |
| `stage5_s5_19_s19_8_check_test.py` | `bc5b6862184df84a4209268419c0a0680eb3ac5093f2b40d0565daa3d5407e97`（前`5d00757e…3798`） | 54件から95件へ |
| `stage5_s5_19_s19_8_run_test.sh`（新規） | `a168089b5ed5e4903e5514b04af5d492798dfdda81aad6b301f23b0e664fbcfc` | `run.sh`そのものの合成確認。43件 |
| `stage5_s5_19_s19_8_e4_record.py`（新規） | `145ef6a7021befff885af6cf291f104ac5fc01acac928a10c161bb8e83941fd0` | 確定記録のhash（§258.3-5） |
| `docs/stage5/FILES.md` | — | 上の2件を追記 |

`stage5_s5_19_s19_8_lib.sh`（`e7dccba3…d577`）とs19_7のlibは変えていない。

### 264.2 `run.sh`の`e4`（§258.3-2、3）

- **引数：** `e4 --approved <64桁> --walltime <分>`。順序と個数は固定で、既定値はない。walltimeは`^[1-9][0-9]{0,3}$`かつ1440以下とする（先頭の0、0、1441、数字以外、欠落を拒否）。この検証は、libの読込み、ファイル、session、照合の呼出しのどれよりも前に行い、exit 2で終える。
- **GPU：** `nvidia-smi`の存在確認、GPUの記録、samplerは、`v3`のときだけ行う。`e4`では何もしない。
- **gate（開始時と終了時）：** `v3`と同じ項目に加え、`v3_accepted`で正式V3のsummary（`985922d6…5128`、run `20261109T173211Z`）が変わっていないことを確かめる。固定revisionとの差は`stage5_diff --mode e4`で、pins 1件だけを許す。
- **記録：** 承認digest、walltime、外側の上限（`(W + 10) × 60`秒、W＝120なら7800秒）、TERMの後60秒でKILLすること。V3 summaryのhashも記録する。
- **run IDの秒：** `v3_runs/`と`input_check/`の両方で`s8_after_newest`を使う。private側の衝突は完全には防げないので、その場合は固定launcherの拒否（`exist_ok=False`）に任せる（§258.3-2）。prepare、V3、E4、学習を並行させないことは、手順側の条件である。
- **実行：** 固定launcher `checks/real_h5/check_stage5_s5_19_inputs.sh`を、J-1の子環境と、`CONFIRM_S5_19_E4=1`、`S5_19_E4_WALLTIME_MINUTES`、`S5_19_APPROVED_PINS_SHA256`の3つだけで起動する。引数は渡さない。
- **照合：** `check e4`（§264.3）。止まったときは`STOP: e4: <理由>`を出す（exit_N、time_limit、check_of_this_runなど）。runは残し、再実行しない。
- **差替えの経路を作らない（§260.3）：** 固定の定数は通常の代入のままで、環境変数やoptionで変える経路はない。テストは複製を作り、決めた4行だけを書き換える（§264.4）。

### 264.3 `check.py`の`e4`（§258.3-1）

| 区分 | 確かめること |
| --- | --- |
| run | 今回新しくできた共有のディレクトリが1件だけ。中身は`summary.json`だけ（`failure.json`や未知のファイルは拒否）。合計100 KiB以下。launcherの`[input_check]`の行が`passed`の1行だけ |
| summary | キーの集合が厳密に10個。schema、run_idがディレクトリ名と一致、`status: pass`、`failure_code: null`、walltimeが引数と一致、`seconds`が0〜W×60、`git_head`が実行時のHEADで`git_dirty: false`、`final_record_temporary_left: false`。どの値にもpathのような文字列がない |
| result | キーの集合が厳密に14個。`file_count`が162、`contents_unchanged`と`pins_matched`がtrue、`phase_seconds`が3段階（0〜W×60） |
| 固定の値と照合（形式だけでは通さない） | `teacher_rules_sha256`：固定の`stage5/s519/input_check.py`の`TEACHER_RULES_SHA256`。`check_scripts_sha256`：同じファイルの`CHECK_SCRIPTS`の4ファイルについて、本体の`scripts_sha256`と`text_sha256`と同じ方法（`json.dumps(sort_keys=True)`、UTF-8）でこの照合スクリプトが計算した値。2つの定数はコードを`ast`で読んで得る（importはしない）。4ファイルは候補一覧の値とも一致すること。`train_stage5_sh_sha256`：現在の`train_stage5.sh`のhashで、候補一覧の値と一致すること。`teacher_expected_sha256`：pinsの`teacher_expected.sha256`。`pins_sha256`：承認digestで、pinsのファイル自身とも一致すること |
| 観測値（共有の情報からは再計算できない） | `input_list_sha256`、train・validationのidentity、identity集合、`input_content_fingerprint`、`record_sha256`は、64桁の形式だけを確かめる。`observed`として出力し、受入の後に固定する値として扱う |

`v3_accepted`は、`v2`と同じ形で、固定hash、run_id、stage、`all_required_pass`、ディレクトリ名を確かめる。

### 264.4 合成検査

**`run_test.sh`（43件、`run.sh`そのもの、§258.3-4）：**

- **作るもの：** 一時ディレクトリに、偽のgit repositoryを作る。commitは2つで、固定revisionとpinsを変えたHEADである。あわせて、偽のPointNeXt repository、偽のinterpreter（J-1の記録と照合の呼出しに答える）、偽のlauncher（受け取った環境と引数を記録する）、偽の`nvidia-smi`（呼ばれたことを記録する）を作る。
- **差し替える4行：** Stage5のディレクトリ、固定revision、python、`e4_limit_seconds`（3秒にする）。テストは、元の`run.sh`にこの4行がそれぞれ1回だけあること、複製との違いがちょうど4行であることを確かめる。

| 区分 | case |
| --- | --- |
| 複製 | 4行がそれぞれ1回だけある（4件）、違いはちょうど4行（1件） |
| 引数（12件） | 欠落、walltimeなし、0、1441、`12a`、`0120`、短いdigest、順序の入替え、余分な引数、未知のmode、modeなし。すべてexit 2で、照合の呼出しもsessionもlauncherもない |
| e4が通る（10件） | exit 0。launcherが3つの値を受け取る。launcherの環境はJ-1の子環境と3つの値だけ（このテストの環境の`LEAK_CHECK`や`CUDA_VISIBLE_DEVICES`は届かない）。引数なし。GPUのコマンドを呼ばない。両方のgateが`--mode e4`と`v3_accepted`を含む。`check e4`に承認digest、walltime 120、HEAD、`input_check`の根が渡る。v3とprepareの部分がない。上限の表示。sessionが読取り専用 |
| 開始gateの失敗（3件） | `stage5_diff`、`v3_accepted`、`pins`のどれかが失敗すると、launcherに到達せず、`check e4`も呼ばない |
| launcherのexit 4 | `STOP: e4: exit_4`で止まり、終了gateは行わない（2件） |
| 外側の上限 | `STOP: e4: time_limit`で止まり、process群が残らない（2件） |
| 終了gateの失敗、照合の失敗 | `STOP: gate end`、`STOP: e4: check_of_this_run`（各1件） |
| 既存のmode | v3：GPUの確認と記録があり、v3 launcherを起動し、e4の部分がない。prepare：P1、P2の順で、GPUなし（各2件） |
| 本番の上限 | 元の`run.sh`の関数と定数で、W＝120なら7800秒、W＝1なら660秒（2件） |
| 後始末 | このテストが起動したprocess群が残らない（1件） |

**check test（95件、うち新しい41件）：**
- `stage5_diff`の`e4`（4件）。pinsだけを許す。repositoryの根からのpathは拒否する。
- `v3_accepted`（1件）。合成のsummaryは固定hashと違うので拒否する。
- `e4`（26件）。正常と、次のそれぞれの拒否：停止、失敗コード、`failure.json`、100 KiB超、別のwalltime、walltimeを超えた秒、dirty、別のHEAD、一時記録の残存、161件、内容の変化、段階の欠落、規則・`train_stage5.sh`・check scriptsの値が固定値でないこと（形式は正しい64桁）、期待値がpinsと違うこと、pinsが承認値と違うこと、観測値の形式、余分なキー（resultとsummary）、pathのような値、launcherの行、承認digestがpinsファイルと違うこと、固定scriptが候補一覧と違うこと、2つの新しいディレクトリ。
- `e4_record`（10件）。正常、`failure.json`、停止、一時記録の残存、記録の欠損、hashの不一致、run IDの形式。`main()`の出力は1行のJSONで、pathがなく、exit 4である（3件）。`main()`のcaseでは、共有側のrunがない段階で止まるので、本物のprivate領域には触れない。

**既知の限界：** `run_test`は、照合スクリプトの判定を偽のinterpreterに置き換えている。照合の中身はcheck testで確かめる。両方を合わせて、外側の接続を確かめたと扱う（既存のcheck testだけでは接続を確かめたとは扱わない、§258.3-4）。実データ、本物のlauncher、本物の環境、private領域の書込みは、どちらも確かめない。

### 264.5 `e4_record.py`（§258.3-5）

- **対象：** `--run <run ID>`で指定したrunの既定の記録だけである。`/mnt/data/3d_projects/stage5_private_work/s5_19_v3/<run>/e4/input_check_record_DO_NOT_SHARE.json`をbyteとして読み、hashだけを取る。JSONとしては解釈せず、表示もしない。
- **開く前の確認：** 共有summaryで、`status: pass`、`failure_code: null`、`final_record_temporary_left: false`、`failure.json`がないことを確かめる。満たさなければ、privateのファイルを開く前に固定コードで止まる。
- **出力：** 通ったら、64桁とsummaryの`record_sha256`との一致。止まったら固定コードだけ。pathと例外の本文は出さない。
- **配置：** `check.py`の「private領域を開かない」という性質を保つため、別のスクリプトにした。

### 264.6 合成検査のコマンド（commitの後に実機で実行）

```bash
cd /mnt/data/3d_projects/models/Stage5
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
D=../docs/stage5/s5-19
C=../.tmp/log_$(date +%y%m%d)_s264_check_test.log
R=../.tmp/log_$(date +%y%m%d)_s264_run_test.log
if [ -e "${C}" ] || [ -e "${R}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not run"
elif ! printf '%s\n' \
  "54553d0eb9660a6ab058dcb69c7f308df3f9c7c6ca6cf4afde29d6a30d097477  ${D}/stage5_s5_19_s19_8_run.sh" \
  "c2faa358fab690b34de1d38c4c13d06c752b7a93a61208dfa0c6b7efc5634a5a  ${D}/stage5_s5_19_s19_8_check.py" \
  "bc5b6862184df84a4209268419c0a0680eb3ac5093f2b40d0565daa3d5407e97  ${D}/stage5_s5_19_s19_8_check_test.py" \
  "a168089b5ed5e4903e5514b04af5d492798dfdda81aad6b301f23b0e664fbcfc  ${D}/stage5_s5_19_s19_8_run_test.sh" \
  "145ef6a7021befff885af6cf291f104ac5fc01acac928a10c161bb8e83941fd0  ${D}/stage5_s5_19_s19_8_e4_record.py" \
  "e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577  ${D}/stage5_s5_19_s19_8_lib.sh" \
  | sha256sum -c --quiet; then echo "files differ; not run"
else
  "${PY}" -I ${D}/stage5_s5_19_s19_8_check_test.py > "${C}" 2>&1; echo "exit=$?" >> "${C}"; tail -n 2 "${C}"
  bash ${D}/stage5_s5_19_s19_8_run_test.sh > "${R}" 2>&1; echo "exit=$?" >> "${R}"; tail -n 2 "${R}"
  echo "== tree after the tests (expected: clean)"; git status --porcelain --untracked-files=all; echo "(end)"
fi
```

**期待する結果：**
- check test：`{"cases": 95, "failed": 0, "summary": "s19_8_check_test"}`と`exit=0`
- run test：`run_test: 43 passed, 0 failed`と`exit=0`
- 作業ツリーはclean

GPUも実データも使わない。run testは数十秒かかる見込みである（外側の上限の確認に約3秒、各caseでrun IDの秒を待つ）。

### 264.7 管理側への依頼と次の作業

1. §264.1〜264.5のコードを監査してほしい。
2. ユーザーが§264.6を実行した後、本チャットが結果を照合して報告する。
3. その後、E4の実行手順（`run.sh e4 --approved 7cfaf437…4690 --walltime 120`と`e4_record.py`）を提出し、実行承認を依頼する。

E4の実行とS19-9の正式学習は、未承認である。既存の留保、旧結果、internal_testの封印を維持する。

## 265. 合成検査の結果：run testの8件失敗とテストの修正（2026-11-10 JST）

§264のcommitと合成検査を実機で実行した。**check testは95件すべて通った。run testは43件のうち8件が失敗した（exit 1）。** 原因は`run_test.sh`の側にあり、`run.sh`の動作は正しかった。テストだけを1か所直した（§265.2）。run testの再実行をお願いする。

### 265.1 ログ

| ログ | SHA-256 | 内容 |
| --- | --- | --- |
| `.tmp/log_261110_s264_commit.log` | `727501a1cc120f3b90fd6e8f94d4c5829c7f87fd43b8b7c7e0e2bfbfd9fc5a9a` | commit `afc5719583554e9bb8d6287639e48725639f9776`（親`5041fec`）。8ファイル、5件のhashがOK、Stage5の差はpinsだけ、clean、exit 0 |
| `.tmp/log_261110_s264_check_test.log` | `15e83c37380cb732e1be7c5c24bc345964d227afea91b29bfc494eacf402bfbb` | 95件すべてpass、`failed: 0`、exit 0 |
| `.tmp/log_261110_s264_run_test.log` | `91ce2b8357d0a659baa0306ed25205d249da202efc13afdb9e2b5b93519d1e7b` | 35件pass、8件FAIL、exit 1 |

**run testで通ったもの：**
- 複製の4行（5件）
- 引数の拒否（12件）
- e4が通るcase（10件）
- 開始gateの`stage5_diff`の失敗（1件）
- v3、prepare（各2件）
- 本番の上限（2件）
- 後始末（1件）

**失敗したもの：**
- 開始gateの`v3_accepted`と`pins`
- launcherのexit 4（2件）
- 外側の上限（2件）
- 終了gate
- 照合の失敗

### 265.2 原因と修正

- **原因：** `run.sh`は、sessionのディレクトリを`<UTCの秒>_<mode>`の名前で作り、既にあれば拒否する（`session directory exists; refusing to reuse it`、exit 1）。開始gateの失敗のcaseは1秒もかからずに終わる。そのため、直後のcaseが同じ秒に始まり、gateにもlauncherにも届く前に、この拒否で止まった。失敗したのは、すぐに終わるcaseの直後に続く8件である。
- **根拠：** exit 4のcaseでは、照合の呼出しの記録ファイルそのものがなかった（ログの`grep: …/check_calls.txt: そのようなファイルやディレクトリはありません`）。gateより前で止まったことを示している。最初の`stage5_diff`のcaseが通ったのは、直前のe4のcaseが1秒以上かかったためである。一時ディレクトリはテストの終了時に消えるため、各caseの出力は残っていない。
- **`run.sh`への影響：** 本番では、同じ秒にsessionを2つ作らない（逐次に実行し、並行させない）。同じ名前を拒否するのは意図した動作であり、変えない。
- **修正：** `run_test.sh`の`go()`の前に`next_second()`を加えた。最も新しいsessionの秒（名前の先頭16文字）を過ぎるまで、0.1秒ずつ最大5秒待つ。過ぎなければテスト全体を止める。caseの内容と件数（43件）は変えていない。
- **hash：** `run_test.sh` `a168089b…fcbc`→`6f645ff5b315c2f9c159e5055825d2f05049d6f9b3675df3c8f0ad09ccd02ed2`。`bash -n`は通過した。ほかのファイル（run.sh `54553d0e…7477`、check.py `c2faa358…4a5a`、check test `bc5b6862…7e97`、e4_record `145ef6a7…1fd0`）は変えていない。

check testの95件の結果は有効なまま残す。再実行するのはrun testだけである。

### 265.3 run testの再実行のコマンド（commitの後）

```bash
cd /mnt/data/3d_projects/models/Stage5
D=../docs/stage5/s5-19
R=../.tmp/log_$(date +%y%m%d)_s265_run_test.log
if [ -e "${R}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not run"
elif ! printf '%s\n' \
  "54553d0eb9660a6ab058dcb69c7f308df3f9c7c6ca6cf4afde29d6a30d097477  ${D}/stage5_s5_19_s19_8_run.sh" \
  "c2faa358fab690b34de1d38c4c13d06c752b7a93a61208dfa0c6b7efc5634a5a  ${D}/stage5_s5_19_s19_8_check.py" \
  "6f645ff5b315c2f9c159e5055825d2f05049d6f9b3675df3c8f0ad09ccd02ed2  ${D}/stage5_s5_19_s19_8_run_test.sh" \
  "e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577  ${D}/stage5_s5_19_s19_8_lib.sh" \
  | sha256sum -c --quiet; then echo "files differ; not run"
else
  bash ${D}/stage5_s5_19_s19_8_run_test.sh > "${R}" 2>&1; echo "exit=$?" >> "${R}"; tail -n 2 "${R}"
  echo "== tree after the test (expected: clean)"; git status --porcelain --untracked-files=all; echo "(end)"
fi
```

**期待する結果：** `run_test: 43 passed, 0 failed`、`exit=0`、作業ツリーはclean。

E4の実行とS19-9の正式学習は、未承認である。既存の留保とinternal_testの封印を維持する。

## 266. run testの再実行の結果、E4の実行手順、実行承認の依頼（2026-11-10 JST）

§265.3のcommitとrun testの再実行を実機で行った。**run testは43件すべて通った（exit 0）。** §264のcheck test 95件と合わせ、外側`e4`の合成検査はすべて通った。本節では、§264のコード監査と、E4の1回の実行承認をお願いする。

### 266.1 ログ

| ログ | SHA-256 | 内容 |
| --- | --- | --- |
| `.tmp/log_261110_s265_commit.log` | `a35aa6b15879776f785fc13a77f0569af191f73db4415b8a6842439201eb76c5` | commit `c8d20f9`（親`afc5719`）。報告書・管理書・`run_test.sh`の3件だけ。`run_test.sh`のhashは`6f645ff5…02ed2`。clean、exit 0 |
| `.tmp/log_261110_s265_run_test.log` | `7c17b1e0c82a6d49ec30c6d4f1c32d62544dd7d91f624464778497dcfeb24057` | `pass`の行が43件、`FAIL`の行は0件、`run_test: 43 passed, 0 failed`、exit 0 |

本チャットはログを全文で照合した。テストの後の作業ツリーの状態は、端末に出してログには残していない。ただし、本チャットが現在の作業ツリー（HEAD `c8d20f9`）を見て、cleanであることを確かめた。

### 266.2 合成検査の全体

| 検査 | 結果 | 対象のhash |
| --- | --- | --- |
| check test | 95件pass（§264、`.tmp/log_261110_s264_check_test.log` `15e83c37…bfbb`） | check.py `c2faa358…4a5a`、check test `bc5b6862…7e97`、e4_record `145ef6a7…1fd0` |
| run test | 43件pass（本節） | run.sh `54553d0e…7477`、run test `6f645ff5…02ed2`、lib `e7dccba3…d577` |

### 266.3 E4の実行手順（承認されたら実行）

**前提：**
- 本節の後の管理側の承認を同期し、文書をcommitしてから実行する。作業ツリーはcleanであること。
- 実行中は、文書の編集もcommitもしない。
- 入力の更新、prepare、V3、学習と並行させない。
- 接続が切れても止まらない端末（tmuxなど）で実行する。
- 時間予算は§263.2のとおりである。内側120分、外側130分（7800秒）、TERMの後60秒でKILL。gateと回収はこの時間に含まない。CPUだけを使う。
- 実行は1回だけで、自動の再実行はしない。

**流れ：**
1. 外側のツール6件のhashを確かめる。
2. `run.sh e4 --approved 7cfaf437…4690 --walltime 120`を実行する。開始gate、固定launcher、`check e4`、終了gateの順に進む。
3. 2がexit 0のときだけ、ログから今回の共有runのIDを取り出し、`e4_record.py --run <ID>`で確定記録のhashを確かめる。

```bash
cd /mnt/data/3d_projects/models/Stage5
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
D=../docs/stage5/s5-19
L=../.tmp/log_$(date +%y%m%d)_s266_e4.log
K=../.tmp/log_$(date +%y%m%d)_s266_e4_record.log
if [ -e "${L}" ] || [ -e "${K}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not started"
elif ! printf '%s\n' \
  "54553d0eb9660a6ab058dcb69c7f308df3f9c7c6ca6cf4afde29d6a30d097477  ${D}/stage5_s5_19_s19_8_run.sh" \
  "e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577  ${D}/stage5_s5_19_s19_8_lib.sh" \
  "c2faa358fab690b34de1d38c4c13d06c752b7a93a61208dfa0c6b7efc5634a5a  ${D}/stage5_s5_19_s19_8_check.py" \
  "145ef6a7021befff885af6cf291f104ac5fc01acac928a10c161bb8e83941fd0  ${D}/stage5_s5_19_s19_8_e4_record.py" \
  "c93a29223bec59a072c3003c55c1380c595ee1d7a8e6fdac06e41502203f5791  ${D}/stage5_s5_19_s19_6_check.py" \
  "b85c09cd761165acb9efb6e87f7318d46a0ea99f53423a8a44c71eb494674b3d  ${D}/stage5_s5_19_s19_7_check.py" \
  | sha256sum -c --quiet; then echo "outer tools differ; not started"
else
  bash ${D}/stage5_s5_19_s19_8_run.sh e4 --approved 7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690 \
    --walltime 120 > "${L}" 2>&1
  echo "exit=$?" >> "${L}"; tail -n 5 "${L}"
  if grep -qx 'exit=0' "${L}"; then
    RUN="$(sed -n 's#^== shared run \.\./\.tmp/s5_19_verify/input_check/\([0-9]\{8\}T[0-9]\{6\}Z\): .*#\1#p' "${L}")"
    "${PY}" -I ${D}/stage5_s5_19_s19_8_e4_record.py --run "${RUN}" > "${K}" 2>&1; echo "exit=$?" >> "${K}"; cat "${K}"
  else echo "E4 did not pass; the record is not hashed"; fi
fi
```

**期待する結果：**
- E4のログの末尾が`== S19-8 e4: every stage, its check and both gates passed`で、`exit=0`
- `e4_record`が`"status": "pass"`、`"matches_summary": true`、64桁、`exit=0`

**止まった場合：** 記録をそのまま残して報告し、再実行はしない。E4のログには、固定の進行表示、照合の出力（hashと固定コード）、共有runとsessionの一覧が出る。privateの内容は出ない。`e4_record`のログは1行のJSONだけである。

**受入の材料（§257.3）：**
- 両方のgate
- launcherのexit 0
- `check e4`の全項目
- sessionと共有runのhash
- 確定記録のhashがsummaryの`record_sha256`と一致すること

受入の後、run ID、summaryのhash、`input_content_fingerprint`、`record_sha256`を、S19-9の開始条件として固定する。

### 266.4 管理側への依頼

1. §264のコード（run.sh、check.py、e4_record.py、2つのテスト）を監査してほしい。
2. §266.3の手順によるE4の1回の実行を承認するかを判断してほしい。時間予算は§263.2で了承済みである。

E4の実行とS19-9の正式学習は、未承認である。既存の留保とinternal_testの封印を維持する。

## 267. 管理回答：S264〜S266監査・E4実行前の修正（2026-11-10 JST）

### 267.1 結論

**外側e4の構成と合成結果は概ね計画に適合するが、summaryの整数型照合に1件の不足がある。E4-O1を修正・確認するまで、E4の実行承認は保留する。** 時間予算のユーザー了承（§263.2）は有効であり、追加のユーザー判断は不要。

### 267.2 確認できた内容

| 対象 | 管理側の監査結果 |
| --- | --- |
| repository | 監査開始時HEAD `5312d22`、clean。固定revisionからのStage5差分は承認pinsだけ。S266のcommitは文書2件のみ |
| hash | run `54553d0e…7477`、checker `c2faa358…4a5a`、check test `bc5b6862…7e97`、record helper `145ef6a7…1fd0`、run test `6f645ff5…02ed2`、lib `e7dccba3…d577`を再計算し提出値と一致 |
| 提出ログ | S264 commit／check test／初回run test、S265 commit／再run testの計5ログのSHA-256は§265.1・§266.1と全一致。check test 95件pass、初回run test 35 pass・8 fail、修正後43 pass・0 failを確認 |
| 外側mode | e4の引数拒否、120分の内側指定・7800秒の外側上限、既存process群管理、正式V3追加gate、GPUコマンド非起動、共有2 rootの秒待ちと新規run照合が計画と整合 |
| mockと回帰 | 本番にpath差替えの環境変数・CLIを設けず、テスト側のコピー4行だけを変更する。43件は環境受渡し、開始gate拒否、exit 4、timeout、終了gate・結果照合の失敗、prepare/v3経路を含む |
| checker | 許可ファイル集合、容量、summary/resultのキー、run/HEAD、pins・期待値・規則・固定script集合のhash、観測hashの形式を確認。整数型の不足は§267.3 |
| record helper | 指定runの共有成功記録・一時記録なしを確認した後、既定privateファイルをbytesとしてhashする。内容は解釈・表示しない。外側の全検査exit 0後にだけ使う§266.3の順序は妥当 |

Pythonコードの構文を静的に確認し、runとrun testの`bash -n`は通過した。管理側で合成検査を再実行しておらず、private領域・実データは読んでいない。

初回8失敗の原因説明は、秒単位のsession名・衝突拒否というコードと、秒待ち追加後の43件成功に整合する。ただし初回case別の一時出力が保持されていないため、8件すべての直接の停止理由をログから個別確定したとは扱わない。修正版の合成成功を現在の証跡として受け入れ、初回失敗記録も保持する。「逐次なら必ず別秒」ではなく、本番でも同秒なら拒否する動作を維持する。

### 267.3 E4-O1：summary整数型の照合不足（実行前に修正）

対象：`stage5_s5_19_s19_8_check.py`の`cmd_e4`。

- `walltime_limit_minutes`は`!= a.walltime`とbool除外のみのため、JSONの`120.0`を120分として受け入れる。
- `result.file_count`も値比較とbool除外のみのため、JSONの`162.0`を162件として受け入れる。
- 固定E4本体のschemaは両方に`rc.integer`を用い、その定義は`type(value) is int`である。§258.3で求めた厳密な型照合に外側checkerが一致していない。実データ結果に問題が生じたという指摘ではなく、異常summaryを拒否する検査の不足である。

**修正：** 2項目について整数型を明示的に要求したうえで既定値と比較する。boolは引き続き拒否する。秒・phase_secondsは本体どおり有限なint/floatを許容し、不要に整数へ制限しない。

**確認：** 正常の整数120／162は通過、同値floatの120.0／162.0、bool、文字列は拒否する合成caseを追加し、check testを再実行する。既存の正常・失敗caseを維持する。固定Stage5本体・pins・候補一覧は変更しない。

修正がcheckerとcheck testだけなら、run.sh・run testの43件は有効なまま保持し、run test全体の再実行は不要。checkerの新hashと検査結果、§266.3のhash更新を提出する。

### 267.4 次の判断とユーザー事項

実装チャットはE4-O1を修正し、管理書へ現状を同期する。修正後のコード・合成結果・実行コマンドのhash整合を確認してから、E4の1回実行を判断する。今回の監査で、実行手順や固定E4本体の再設計は要求しない。

§266.3の「ログ末尾」の説明は、成功完了行の後にもsessionのhash一覧と終了codeが出ることを踏まえ、完了行の存在と最終exit 0を確認する意味に整理する。record helperの出力もJSONに終了code行が追加される。いずれも説明上の補足で、今回の保留理由はE4-O1である。

**追加のユーザー判断は不要。** 内側120分・外側130分・TERM後60秒でKILLという了承は継続し、再確認しない。E4本体実行とS19-9正式学習は未承認。既存留保、旧記録とinternal_test封印を継続する。

## 268. §267の同期、E4-O1の修正、check testの再実行とE4の実行手順の更新（2026-11-10 JST）

§267を受け、管理書を版181に同期した。E4-O1を修正した。変更は、照合スクリプトとcheck testの2件だけである。run.sh、run test、e4_record、lib、Stage5、pins、候補一覧は変えていない。§267.3により、run testの43件はそのまま有効である。

### 268.1 E4-O1の修正

- **`check.py`の`cmd_e4`：** `_integer(value, want)`（`type(value) is int and value == want`）を加えた。固定E4本体のschemaの`rc.integer`と同じ条件である。`walltime_limit_minutes`と`result.file_count`は、これで照合する。boolも、`120.0`や`162.0`のような同じ値の小数も、文字列も拒否する。
- **秒の項目：** `seconds`と`phase_seconds`は、これまでどおり`_number`で照合する（int・floatのどちらも許し、範囲は0〜W×60。NaNと無限大は範囲の比較で拒否される）。
- **SHA-256：** `check.py` `c2faa358…4a5a`→`5da029cb3a2fc9ecaaa166f6fd0388273eb7f508c9f438209685744d8f3a0848`
- **check test：** 7件を加えて95件から102件にした。既存のcaseはすべて残している。加えたのは、walltimeの`120.0`、bool、`"120"`、file_countの`162.0`、bool、`"162"`の拒否（6件）と、`seconds`が整数60でも通ること（1件）である。SHA-256は`bc5b6862…7e97`→`7fac2e27552f56d81ca2f8f13ff5e9ed99665987a2b969f9896d737aaf39fc00`。
- 開発コンテナでは`py_compile`だけを確かめた。

### 268.2 check testの再実行のコマンド（commitの後）

```bash
cd /mnt/data/3d_projects/models/Stage5
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
D=../docs/stage5/s5-19
C=../.tmp/log_$(date +%y%m%d)_s268_check_test.log
if [ -e "${C}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not run"
elif ! printf '%s\n' \
  "5da029cb3a2fc9ecaaa166f6fd0388273eb7f508c9f438209685744d8f3a0848  ${D}/stage5_s5_19_s19_8_check.py" \
  "7fac2e27552f56d81ca2f8f13ff5e9ed99665987a2b969f9896d737aaf39fc00  ${D}/stage5_s5_19_s19_8_check_test.py" \
  "145ef6a7021befff885af6cf291f104ac5fc01acac928a10c161bb8e83941fd0  ${D}/stage5_s5_19_s19_8_e4_record.py" \
  | sha256sum -c --quiet; then echo "files differ; not run"
else
  "${PY}" -I ${D}/stage5_s5_19_s19_8_check_test.py > "${C}" 2>&1; echo "exit=$?" >> "${C}"; tail -n 2 "${C}"
  echo "== tree after the test (expected: clean)"; git status --porcelain --untracked-files=all; echo "(end)"
fi
```

**期待する結果：** `{"cases": 102, "failed": 0, "summary": "s19_8_check_test"}`と`exit=0`、作業ツリーはclean。

### 268.3 E4の実行手順の更新（§266.3を置き換える）

**変更点：**
- `check.py`のhashを新しい値にした。ほかの5件は§266.3のままである。
- 期待する結果の説明を整理した（§267.4）。

**前提：** §266.3のとおりである。実行承認の同期とcommitの後に、作業ツリーがcleanであることを確かめてから実行する。実行中は編集もcommitもしない。並行させない。切れない端末で実行する。実行は1回だけで、自動の再実行はしない。

```bash
cd /mnt/data/3d_projects/models/Stage5
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
D=../docs/stage5/s5-19
L=../.tmp/log_$(date +%y%m%d)_s268_e4.log
K=../.tmp/log_$(date +%y%m%d)_s268_e4_record.log
if [ -e "${L}" ] || [ -e "${K}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not started"
elif ! printf '%s\n' \
  "54553d0eb9660a6ab058dcb69c7f308df3f9c7c6ca6cf4afde29d6a30d097477  ${D}/stage5_s5_19_s19_8_run.sh" \
  "e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577  ${D}/stage5_s5_19_s19_8_lib.sh" \
  "5da029cb3a2fc9ecaaa166f6fd0388273eb7f508c9f438209685744d8f3a0848  ${D}/stage5_s5_19_s19_8_check.py" \
  "145ef6a7021befff885af6cf291f104ac5fc01acac928a10c161bb8e83941fd0  ${D}/stage5_s5_19_s19_8_e4_record.py" \
  "c93a29223bec59a072c3003c55c1380c595ee1d7a8e6fdac06e41502203f5791  ${D}/stage5_s5_19_s19_6_check.py" \
  "b85c09cd761165acb9efb6e87f7318d46a0ea99f53423a8a44c71eb494674b3d  ${D}/stage5_s5_19_s19_7_check.py" \
  | sha256sum -c --quiet; then echo "outer tools differ; not started"
else
  bash ${D}/stage5_s5_19_s19_8_run.sh e4 --approved 7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690 \
    --walltime 120 > "${L}" 2>&1
  echo "exit=$?" >> "${L}"; tail -n 5 "${L}"
  if grep -qx 'exit=0' "${L}"; then
    RUN="$(sed -n 's#^== shared run \.\./\.tmp/s5_19_verify/input_check/\([0-9]\{8\}T[0-9]\{6\}Z\): .*#\1#p' "${L}")"
    "${PY}" -I ${D}/stage5_s5_19_s19_8_e4_record.py --run "${RUN}" > "${K}" 2>&1; echo "exit=$?" >> "${K}"; cat "${K}"
  else echo "E4 did not pass; the record is not hashed"; fi
fi
```

**期待する結果（§267.4を反映）：**
- **E4のログ：** 完了の行`== S19-8 e4: every stage, its check and both gates passed`がある。その後に共有runの一覧とsessionのhashの一覧が続き、最後の行が`exit=0`である。
- **`e4_record`のログ：** 2行。1行目は`"status": "pass"`、`"matches_summary": true`、64桁の`record_sha256`を含むJSON。2行目は`exit=0`。

**止まった場合：** §266.3のとおり、記録を残して報告し、再実行しない。

### 268.4 管理側への依頼

1. E4-O1の修正（§268.1）と、check test 102件の結果（ユーザーの実行の後に報告する）を確認してほしい。
2. そのうえで、§268.3の手順によるE4の1回の実行を判断してほしい。時間予算は§263.2で了承済みである。

E4の実行とS19-9の正式学習は、未承認である。既存の留保、旧記録、internal_testの封印を維持する。

## 269. E4-O1の修正のcommitとcheck testの再実行の結果（2026-11-10 JST）

§268.2を実機で実行した。**check testは102件すべて通った（exit 0）。** 追加した7件（walltimeの`120.0`・bool・`"120"`の拒否、file_countの`162.0`・bool・`"162"`の拒否、整数の`seconds`の受入）も、すべてpassだった。本チャットはログを全文で照合した。

| ログ | SHA-256 | 内容 |
| --- | --- | --- |
| `.tmp/log_261110_s268_commit.log` | `0f8ae3d5c10804aa51575347a46f7980439c83cf8fe031a1133144b8b20ef949` | commit `38b5412292a5993b617b98eb632506b8a41211a8`（親`5312d22`）。含むのは報告書、管理書、check.py、check testの4件。check.py `5da029cb…0848`とcheck test `7fac2e27…fc00`のhashはOK。clean、exit 0 |
| `.tmp/log_261110_s268_check_test.log` | `97d6be221d99eb118624dcd9a762356fe4631de7cc41537c89681151065732d9` | `"pass": true`の行が102件。`{"cases": 102, "failed": 0}`、exit 0 |

テストの後の作業ツリーの状態は端末に出しており、ログには残していない。本チャットが現在の作業ツリー（HEAD `38b5412`）を見て、cleanであることを確かめた。

**合成検査の現在の証跡：**

| 検査 | 結果 | 対象 |
| --- | --- | --- |
| check test | 102件pass（本節） | check.py `5da029cb…0848` |
| run test | 43件pass（§266） | run.sh `54553d0e…7477`。check.pyの判定は偽のinterpreterで置き換えているため、check.pyの変更の影響を受けない（§267.3） |

**管理側への依頼：** E4-O1の修正と本節の結果を確認したうえで、§268.3の手順によるE4の1回の実行を判断してほしい。時間予算は§263.2で了承済みである。

E4の実行とS19-9の正式学習は、未承認である。既存の留保とinternal_testの封印を維持する。

## 270. 管理回答：S268〜S269再監査・E4-O1解消と実行承認（2026-11-10 JST）

### 270.1 再監査結果

**E4-O1の修正と合成検査結果を受け入れ、指摘を解消とする。§268.3の実行手順に阻害事項は見つからなかった。**

| 対象 | 管理側の確認結果 |
| --- | --- |
| 変更範囲 | 修正commit `38b5412`は報告書・管理書・checker・check testの4件。最新HEAD `7b6edbc`は結果記録、監査開始時clean。Stage5本体・pins・外側runの追加変更なし |
| 型修正 | `_integer`は`type(value) is int and value == want`で、walltimeとfile_countの双方に適用。整数の既定値だけを許し、同値float・bool・文字列を拒否する。seconds・phase_secondsの数値許容は維持 |
| 追加case | float・bool・文字列の拒否6件と整数secondsの正常1件を追加し、既存95件を保持。提出ログは102件すべて`pass: true`、failed 0、exit 0 |
| ログhash | commitログ`0f8ae3d5c10804aa51575347a46f7980439c83cf8fe031a1133144b8b20ef949`、check testログ`97d6be221d99eb118624dcd9a762356fe4631de7cc41537c89681151065732d9`を再計算し§269と一致 |
| 実行手順 | §268.3に記載した外側6ファイルのhashは現在の実ファイルと全一致。checkerは`5da029cb3a2fc9ecaaa166f6fd0388273eb7f508c9f438209685744d8f3a0848`へ更新済み。提示コマンドの`bash -n`も通過 |
| 固定入力 | pinsは承認digest `7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690`と一致。候補一覧の残り97件は再hashして全一致 |

run testの43件は§267.3どおり有効な証跡として保持する。今回の変更はcheckerの判定部分であり、変更していない外側接続の再検査は不要。管理側の確認は静的コード読取り・構文・共有ログ・hash照合であり、合成検査の再実行やprivateデータ読取りは行っていない。

### 270.2 E4の実行承認

**§268.3の手順によるE4を1回実行すること、および外側手順がexit 0で完了した場合に同じrunの確定記録を`e4_record.py`でhash照合することを承認する。** 次の条件を維持する。

1. 実装チャットが本回答を管理書へ同期し、ユーザーが文書をcommitする。開始前にcleanを確認し、実行中の編集・commitを行わない。
2. §268.3の外側6ファイルのhash、固定Stage5 sourceと候補一覧、承認pinsを維持する。承認digestはコマンドに明示し、現在ファイルから自動採用しない。開始gateを通過してから固定launcherを実行する。
3. 読取りは固定E4が要求する契約・list・manifest・期待値hash・train_core144＋validation18の入力検証に限定する。sanityは契約確認の範囲とし、検査対象162件へ追加しない。internal_test封印を維持する。確定記録の確認は今回の成功runの既定pathのbytes hashだけで、内容を表示しない。
4. 時間・資源は了承済みの内側120分、外側130分、TERM後60秒でKILL、CPUのみ、private出力10 MB・共有出力100 KB以下。gate・回収・前後処理は別。入力更新・prepare・V3・学習と並行せず、接続断で中断しない端末で実行する。
5. 外側手順のexit 0後にだけ、今回のrun IDで確定記録のhash照合を行う。helperが不一致・停止なら受入に進まず報告する。停止run、とくに`record_retract_failed`の記録は名前にかかわらず使用しない。
6. 失敗・timeout・中断時は記録を保持して報告し、自動延長・再実行・規則や期待値の調整を行わない。

### 270.3 結果提出と次工程

実行後はE4ログ・record照合ログ・session・共有summaryを提出する。両gate、launcherと外側のexit、check e4、残存process、記録hashの一致を照合した後、管理側がE4の結果を受け入れるか判断する。成功した場合のrun ID・summary hash・input_content_fingerprint・record_sha256は、その受入時に後続用として固定する。

**追加のユーザー判断は不要。** §263.2の時間予算了承は継続して有効であり、再確認しない。本回答で承認したのは上記E4の1回実行と成功後のhash照合である。E4の受入・S19-9正式学習は未承認。既存留保、旧結果とinternal_test封印を継続する。

## 271. §270の同期と実行の前の確認（2026-11-10 JST）

§270を受け、管理書を版183に同期した。外側の手順、Stage5、pinsは変えていない。

- **承認の範囲（§270.2）：**
  - §268.3の手順でE4を1回実行すること。
  - 外側の手順がexit 0で終わった場合だけ、同じrunの確定記録を`e4_record.py`でhash照合すること。
- **実行の条件：**
  - 本節と管理書をcommitし、作業ツリーがcleanであることを確かめてから、§268.3のコマンドを1回だけ実行する。
  - 実行中は編集もcommitもしない。入力の更新、prepare、V3、学習とは並行させない。
  - 接続が切れても止まらない端末で実行する。
  - 時間予算は§263.2のとおり（内側120分、外側130分、TERMの後60秒でKILL）。
- **読む範囲：**
  - 固定E4が必要とするものに限る。契約、list、manifest、期待値のhash、train_core 144件とvalidation 18件の入力の検証である。
  - sanityは契約の確認に使うだけで、検査対象の162件には加えない。
  - 確定記録は、今回の成功runの既定pathのファイルをbyteとしてhashするだけで、内容は表示しない。
- **止まった場合：** 記録を残して報告する。延長、再実行、規則や期待値の調整はしない。`e4_record`が止まった場合や一致しなかった場合も、受入には進まず報告する。停止したrunの記録は使わない。
- **実行の後に提出するもの：** E4のログとrecordの照合ログのpath。本チャットがログの全文、session、共有summaryを照合し、受入の判断を依頼する。

E4の受入とS19-9の正式学習は、未承認である。既存の留保、旧結果、internal_testの封印を維持する。

## 272. E4の実行結果と受入の依頼（2026-11-10 JST）

§270の承認に基づき、文書をcommitしてから§268.3のコマンドを1回だけ実行した。**開始gate、固定launcher、`check e4`、終了gate、確定記録のhash照合のすべてが通り、どれもexit 0だった。** 再実行はしていない。launcher本体は約2秒で終わった。予算の120分に比べて非常に短いので、この所要時間の妥当性も§272.4で検討した。本チャットはログの全文、session、共有summaryを照合した。private領域と実データは開いていない。

### 272.1 ログとcommit

| 対象 | SHA-256 | 内容 |
| --- | --- | --- |
| `.tmp/log_261110_s271_commit.log` | `ee6142cd177d803d152619f6b6d863bc1ea784952149907198692b21ca801f8d` | commit `7479ba048e274231a0a6ed001a599eeb8d24a20c`（親`7b6edbc`）。含むのは文書2件だけ。Stage5の差はpinsだけ、clean、exit 0 |
| `.tmp/log_261110_s268_e4.log` | `9f3d98b92028809322331debb3c8005ed01d8d9ab9e1b1214543d3f9b4890173` | 完了の行がある。最後の行は`exit=0` |
| `.tmp/log_261110_s268_e4_record.log` | `062c7e634451552aa3ccc52f7a52353c61fcdd22b70d348fe7981b45897f222a` | JSON 1行と`exit=0`の2行 |

- **実行時のHEAD：** `7479ba0`。開始gateと終了gateで同じ値だった。
- **ツール：** ログに記録された外側のツールのhashは、§268.3の6件と、s19_7 lib `811e0a4e…9e6d`である。
- **入力：** 承認digestは`7cfaf437…4690`。walltimeは120分、外側の上限は7800秒、TERMの後60秒でKILL。いずれもログの記録が渡した値と一致した。

### 272.2 gateとlauncher

- **開始gate（20:01:57Z）と終了gate（20:02:00Z）：** 同じ結果だった。
  - `stage5_diff:e4`：差はpins 1件
  - `candidates_pins`：97件一致、pinsは承認値
  - `pins`：ok
  - `v3_accepted`：run `20261109T173211Z`
  - `env`：J-1と一致
  - 正式V1、正式V2：変わっていない
  - HEADは不変で、cleanだった
- **launcher：**
  - 20:01:58Zに始まり、20:02:00Zにexit 0で終わった。process群に残った処理は0。
  - `e4.log.wait`は空で、launcherより長く生き残った処理はなかった。
  - launcherの出力は`[input_check] passed`の1行だけだった。
  - GPUのコマンドは呼ばれていない（ログにGPUの記録がない）。
- **今回の共有run：** `../.tmp/s5_19_verify/input_check/20261109T200158Z`。実行前の一覧は空で、新しいrunはこの1件だけである。中身は`summary.json`（1443 byte、読取り専用）だけで、`failure.json`はない。

### 272.3 共有summaryと確定記録

`summary.json`のSHA-256は`ab2b39763f1135463fd4b8d5b714a5d293ed9e0f956bf49954427e98a91ad6e4`である。`check e4`はok（problemsは0）だった。

| 項目 | 値 | 照合 |
| --- | --- | --- |
| status、failure_code | `pass`、null | ok |
| walltime、seconds | 120（整数）、1.968 | 引数と一致 |
| git | HEAD `7479ba0…`、`git_dirty: false` | 実行時のHEADと一致 |
| `final_record_temporary_left` | false | ok |
| file_count、contents_unchanged、pins_matched | 162（整数）、true、true | ok |
| phase_seconds | hash_before 0.630、rules 0.892、hash_after 0.362 | 0以上、上限以内 |
| `teacher_rules_sha256` | `2ad21b23…fbe0` | 固定の`TEACHER_RULES_SHA256`と一致 |
| `train_stage5_sh_sha256` | `54148f04…7cce` | 現在のファイルと候補一覧の値と一致 |
| `check_scripts_sha256` | `6ad2b22a9a22fd831592f13f22b6174170b19977c06ff90c81576e57c49c79e9` | checkerが計算した値と一致。本チャットも4ファイルから同じ方法で計算し直し、一致した |
| `teacher_expected_sha256` | `2c0187c7…2775` | pinsの値と一致 |
| `pins_sha256` | `7cfaf437…4690` | 承認digestと一致 |
| 観測値（共有の情報からは再計算できない） | `input_list_sha256` `bbe312ee9dfa9902c2e4a89296a495dfaebf36fb5df9147a482f267cf2a6feb5`、`train_identity_sha256` `fa8429e30b7c8724ed651fb6ccb6dcba73b1723aa080c60b710abfdcc03b68a1`、`validation_identity_sha256` `de3f3d513fc0bf419ac446207d2095823e93ad47f2469dcab137a01db10e7947`、`identity_set_sha256` `d336b929797f375863ff0ec6505ff9458fe96e9abb0103877e86cda279689fdc`、**`input_content_fingerprint` `e7ea4b9f5d058f86539e86f7ec398df726d89a50a8c2291282514a2da8eea1b9`**、**`record_sha256` `d818730bd3f0b47050214baf657f0abed7f0449260414246d4e67e2748e70622`** | 64桁の形式 |

**確定記録：** `e4_record`の結果は`"status": "pass"`、`"matches_summary": true`、`record_sha256` `d818730b…0622`で、summaryの値と一致した。

**session `../.tmp/s5_19_s19_8/20261109T200157Z_e4`：**
- 12件のファイルを再hashし、ログの記録とすべて一致した。ディレクトリは読取り専用。
- `before_e4.txt`、`child_env_refused.txt`、2回分の`status.txt`、`e4.log.wait`は空だった。
- 2回のgateの`env.txt`と`stage5_diff.txt`は、それぞれ同じhashだった。

### 272.4 所要時間についての検討（予算120分に対して約2秒）

**数値：** 162件、合計約773 MiBのファイル全体のhashは、検査前が0.63秒、検査後が0.36秒だった。読込みの速度に換算すると、それぞれ約1.2 GiB/sと約2.1 GiB/sである。規則の実行は0.89秒だった。

**解釈：**
- この速さは、ローカルのSSDの速度か、OSのページキャッシュに入っていた場合として説明がつく。2回目のほうが速いのはキャッシュと矛盾しない。
- §258.4の50 MiB/sと規則30分は、慎重な見積りの仮の値だった。実際はそれよりずっと速く、Wは下限の120分のままで足りた。

**処理を飛ばしていないことの裏付け（共有の情報で確かめられる範囲）：**
- ファイル数は162。
- 検査の前後で内容が一致した（`contents_unchanged`）。
- 規則のhashは固定値で、launcherは`passed`を出した。
- 確定記録のhashはsummaryと一致し、privateのファイルとして実在した。

ただし、各ファイルの内容hashが実際にファイル全体を読んで計算されたことは、共有の情報だけからは独立に確かめられない（動画ごとのhashは共有しない設計、§4.2）。これは設計上の限界である。

**S19-9への含意：** 学習の入口は、attemptごとに162件全体を再hashする（確認A）。今回の実測ならその費用は1秒程度である。ただし、キャッシュに入っていないときは遅くなり得る。段階Iで実測する。

### 272.5 受入の依頼と、固定を提案する値

1. 本節の結果をもって、E4を受け入れるかを判断してほしい。exit 0は、実行と検査が通ったことを示すだけで、受入の代わりにはならない。
2. 受け入れられた場合、S19-9の開始条件として、次の値を固定することを提案する。
   - E4のrun ID：`20261109T200158Z`
   - 共有summary：`ab2b39763f1135463fd4b8d5b714a5d293ed9e0f956bf49954427e98a91ad6e4`
   - `input_content_fingerprint`：`e7ea4b9f5d058f86539e86f7ec398df726d89a50a8c2291282514a2da8eea1b9`
   - `record_sha256`：`d818730bd3f0b47050214baf657f0abed7f0449260414246d4e67e2748e70622`
   - 学習の`INPUT_CHECK_RECORD`には、このrunの既定のprivate path（`…/s5_19_v3/20261109T200158Z/e4/input_check_record_DO_NOT_SHARE.json`）を使う。
3. 受入の後、S19-9の学習計画を提出する。内容は、RUN_ROOT、空き容量、段階Iの9 epochの時間上限、停止と継続の条件、A-CMPの再照合である（§258.5）。

E4の受入とS19-9の正式学習は、未承認である。既存の留保、期待値の来歴と内容の留保、旧結果、internal_testの封印を維持する。

## 273. 管理回答：S271〜S272監査・E4受入と後続への固定（2026-11-10 JST）

### 273.1 E4の受入

**§272のE4結果と成功後の確定記録hash照合を受け入れる。E4を完了とし、既に受け入れたV3と合わせてS19-8の限定検証・入力検査を完了する。** S19-9の正式学習開始は含まない。

| 対象 | 管理側の監査結果 |
| --- | --- |
| commit・固定境界 | 実行時`7479ba0`、現在HEAD `334ef80`。監査開始時clean。固定revision `75b794d`からStage5の差は承認pinsだけで、候補一覧の残り97件は再hashして全一致 |
| 3ログ | commit `ee6142cd…1f8d`、E4 `9f3d98b9…0173`、record照合 `062c7e63…222a`を再hashし§272.1の64桁と一致。成功完了行・最終exit 0を確認 |
| sessionと基準ファイル | E4ログ掲載24件（基準・ツール・pins等12件、session12件）のhashを再計算し全一致。before一覧、拒否環境、両status、waitは空。両gateのenv・差分記録も一致 |
| gate・launcher | 開始・終了でHEAD不変、clean、pins1件の差、97件一致、J-1、正式V1/V2/V3の確認が成功。launcher exit 0、残存process 0。固定e4経路はGPU検査・samplerを起動しない構造で、記録もこれに整合 |
| 共有summary | 今回のrunは`20261109T200158Z`。共有ファイルは1443 bytesの読取り専用summary。SHA-256 `ab2b39763f1135463fd4b8d5b714a5d293ed9e0f956bf49954427e98a91ad6e4`と一致。status pass、failure_codeなし、一時記録なし、file_countは整数162、walltimeは整数120、dirty false |
| 内容・固定値 | contents_unchanged・pins_matchedがtrue。規則hashは固定定数と一致。check_scripts集約hashは対象4ファイルと本体のJSON方式から独立再計算して一致。期待値・pinsの値も承認値と一致 |
| 確定記録 | ユーザー実行のhelperログは同run、status pass、matches_summary true、record hashがsummaryと一致。管理側でprivate記録自体を読んだり再hashしたりしたものではない |

今回の監査範囲はrepository・共有summary・ログ・sessionである。private領域、split list、H5、期待値ファイルは読んでおらず、E4を再実行していない。共有側から独立に再計算できないidentity・list・入力fingerprint等は、固定実装の実機成功記録に基づく観測値として受け入れる。

### 273.2 約2秒の所要時間について

**所要時間の短さだけを理由とする再実行・受入保留は不要。** 合計約773 MiBに対し、hash_before 0.630秒、rules 0.892秒、hash_after 0.362秒で、合計1.884秒はsummaryの1.968秒と矛盾しない。

コードの`file_sha256`は1 MiB単位でEOFまで読み、`hash_inputs`は各対象にこれを適用する。E4は規則前後にこの処理を呼び、規則subprocessの非0終了も拒否する。保存hashを再利用して全体読取りを省略する経路は、この固定実装には見当たらない。

約1.2／2.1 GiB/sという値はファイルサイズを処理時間で割った見かけのスループットであり、物理ディスクの転送速度を測った値ではない。SSDやページキャッシュと整合するが、寄与は未測定である。共有summaryだけで個別ファイルの実I/Oを独立に証明するものでもない。S19-9ではattempt開始の確認Aを実測し、今回の約1秒を恒常的な上限として扱わない。規則の30分等は事前の仮見積りで、実測と大きく違うこと自体は不具合の根拠にならない。

### 273.3 後続用の固定値（§272.5-2への回答）

**提案された次の値を採用する。**

| 項目 | 固定値 |
| --- | --- |
| E4 run ID | `20261109T200158Z` |
| summary SHA-256 | `ab2b39763f1135463fd4b8d5b714a5d293ed9e0f956bf49954427e98a91ad6e4` |
| input_content_fingerprint | `e7ea4b9f5d058f86539e86f7ec398df726d89a50a8c2291282514a2da8eea1b9` |
| record_sha256 | `d818730bd3f0b47050214baf657f0abed7f0449260414246d4e67e2748e70622` |

`INPUT_CHECK_RECORD`はこのrunの既定のprivate確定記録を指定する。これらは後続の同一性確認の基準であり、学習入口が毎attemptで行う確認A（現入力の再hash）・確認B（履歴とのfingerprint一致）を免除しない。別runの記録へ自動差替えせず、不一致時は停止して報告する。pinsの追記・再編集は不要。

### 273.4 次の依頼範囲・ユーザー判断

実装チャットはE4受入と上記固定値を管理書へ同期し、**S19-9の正式初期9epochの計画・実行手順を提出する。** 少なくとも次を含める。

- private RUN_ROOT、空き容量と必要容量、出力・共有境界。
- seed42の9条件を既定順序で各epoch1まで実施し、停止時に次条件へ進まない手順。
- 最終sourceと正式A-CMP（12 ID・67 case・自己検査）の再照合、E4固定値・開始gate。
- 初期化元と固定学習条件、epoch1 checkpoint・manifest・attempt記録の確認、段階IIへの再初期化なしの継続。
- 各runと全体の時間上限、停止・回収条件、学習・validation・保存・入力再hash時間、GPU/RAM/diskの実測と残り学習の予算gate。

**今回のE4受入と計画作成について追加のユーザー判断は不要。** 正式学習の具体的な時間・資源予算は、提出計画に基づいて別途ユーザー了承を得る。S19-9の実行はまだ承認しない。既存留保、期待値の来歴・内容や一時的変更の検出限界、旧結果およびinternal_test封印を継続する。

## 274. §273の同期、S19-9（正式初期9 epoch）の計画（2026-11-10 JST）

§273を受け、管理書を版185に同期した。E4の受入と、後続のための固定値（run `20261109T200158Z`、summary `ab2b3976…d6e4`、fingerprint `e7ea4b9f…a1b9`、record `d818730b…0622`）を記録した。S19-8は完了である。

本節では、S19-9の計画を提出する。**コードはまだ書いていない。実行の依頼もしていない。** §274.6の判断（K10-1〜K10-5）を受けてから、外側の手順を実装し、合成検査を経て、実行の承認を依頼する。本節の材料は、固定source（`train_stage5_s5_19.py`・`.sh`、`stage5/s519/run_state.py`・`runtime.py`）、Policy §7.4・§7.5、資源計画（S6-5）版4、共有記録だけである。private領域、split list、H5は開いていない。

### 274.1 S19-9の範囲（Policy §7.5.2-1、S6-5 S5-2）

- **実行するもの：** seed 42の9条件を、固定の順序（C0→C1-1→C2-1→C1-2→C2-2→C1-3→C2-3→C1-4→C2-4、execution scheduleの区間1〜9）で、各run epoch 1まで実行する。1条件ずつ逐次に実行し、並行させない。
- **止まったとき：** どこかのrunが止まったら、次の条件は始めない（S19-8の`s8_in_order`と同じ）。
- **epoch 1の扱い：** 正常に完了したepoch 1は、正式の20 epochの第1 epochとして数える。別のpilotにはしない。段階II（epoch 2〜20）は、同じrunを`MODE=resume`で続け、再初期化しない（§274.4）。
- **範囲外：** 段階II以降（epoch 2〜20、seed 100と200）は、段階Iの結果を受けた予算gateの後に、別に承認を受ける。

### 274.2 開始の条件とgate

| 項目 | 内容 |
| --- | --- |
| source | HEADの不変、clean、固定revision `75b794d`からのStage5の差がpinsだけ、97件一致、pinsが承認digest `7cfaf437…4690`。V3、E4と同じgateである。学習の入口は`train_stage5_s5_19.py` `bb43a163…2d9e`と`.sh` `e95d04e0…e5d8`（候補一覧の値） |
| 前段の記録 | 正式V1、V2、V3のsummaryが変わっていないこと。**E4のsummary（`ab2b3976…d6e4`）が変わっていないこと**（新しい照合`e4_accepted`）。 |
| E4の確定記録 | 開始前に`e4_record.py --run 20261109T200158Z`を実行し、`record_sha256`が固定値`d818730b…0622`と一致すること。学習の入口は、これとは別に、attemptごとに確認A（162件の再hash）と確認B（履歴のfingerprint）を行う（§273.3） |
| A-CMP（§273.4） | 正式A-CMP run `20261108T153030Z`について、新しい照合`acmp_accepted`で次を確かめる。summaryのhashが`9eb1659f06f71f37a9c9b20fa045f783033835a7718a9f053653f08db0956dfd`であること（本チャットが本節のために計算した値）。12 ID・67 caseが`collection_complete`と`all_required_pass`を満たし、67件すべてpassであること。結果行のsource 75件が現在のファイルと一致すること。run内のselftest 129件がpassであること。開始gateと終了gateの両方で確かめる |
| 環境 | J-1と一致すること |
| GPU | 開始前に、想定のデバイスで、ほかに使っている処理がないこと（V3と同じ`check gpu`）。実行中は60秒ごとに記録する |
| RUN_ROOT | §274.3。開始前に、存在しないか空であること |

### 274.3 RUN_ROOTと出力の境界（K10-1、K10-2）

- **RUN_ROOT（提案）：** `/mnt/data/3d_projects/stage5_private_work/s5_19_formal/`（新規）。
  - 学習の出力（checkpoint、点単位の予測を含む評価のディレクトリ、`ledger.jsonl`、manifest）は、実データに由来するので、private領域に置く。
  - `run.json`の`settings.output_dir`に記録される。resumeでは変えられるが（`RESUME_MUTABLE_SETTINGS`）、全27 runで変えない運用とする。
- **共有するもの（提案）：** 外側の手順が、private側の記録から許可した項目だけを取り出し、共有summaryにする（V3、E4と同じ方式）。取り出す項目は次のとおり。
  - runごとの完了状態（`attempt_end`のstatus、`last_complete_epoch`）
  - attemptの数
  - epochの秒数（train、validation、save、total）と起動の時間
  - 資源（GPUのpeak reservedとallocated、RAMのavailableとtotal、RSSのpeak、diskのfree）と、学習が見積もったdiskの必要量
  - epoch 1のcheckpointとrunディレクトリのbyte数
  - manifestとcheckpointのSHA-256
  - 確認Aのfingerprintが固定値と一致すること、その所要時間
  - 初期artifactのhashが`55ec6e6b…438b`であること
  - git
- **共有しないもの（K10-2）：** validationの指標（AP、loss）、train loss、動画ごとの値、path、identity。Policy §7.5.1により、比較と採否は全27 runの後に行う。段階Iの性能を見て判断が揺れないよう、予算gateには時間と資源だけを使う。

### 274.4 段階IIへのつなぎ（再初期化しない）

- 段階Iの各runは、`attempt_end`が`stopped_at_epoch_boundary`、`last_complete_epoch`が1で終わる。
- 段階IIは、同じRUN_ROOTで`MODE=resume STOP_AFTER_EPOCH=20`とする。入口は、epoch 1のmanifestとcheckpointを確かめ、Policy §7.2.5の順に復元する（`resume_run`）。
- 確認Bにより、epoch 1のattemptと同じfingerprintを求める。
- epoch 1が完了する前に止まったrunは、同じ初期artifactとseedで`restart_before_first_epoch`として始め直せる。ただし、それは別の承認による。

### 274.5 時間、資源、予算gate（K10-3〜K10-5）

**見積りの根拠（S6-5 §2、未確認の外挿）：** 学習は2.79秒/window×630 windowで、約29.3分/epochである。validationは87 windowの推論で、それより短い見込みである。epoch 1は固定epoch（5、10、20）ではないので、sanity3は推論しない。ただし、最初のbestとして評価のディレクトリを保存する。これに起動と保存を加えると、1 runは30〜40分程度と見込む。いずれも実データでは未確認である。

| 項目 | 提案 |
| --- | --- |
| runごとの上限（K10-3） | 外側で**90分**（見積りの2倍以上）。超えたらprocess群にTERMを送り、60秒後にKILLする。上限に達したrunは失敗とし、次の条件は始めない |
| 段階I全体 | 最大で9×90分＝13.5時間と、gateと回収の時間。**この時間予算には、ユーザーの了承が要る**（§273.4） |
| disk（K10-4） | 開始前に、RUN_ROOTのファイルシステムの空きを`df`で確かめる。段階Iの必要量は、checkpoint（S5-18では約9.6 MB。S5-19のサイズは未測定）と、epoch 1の評価のディレクトリ（validationの確率だけで約57.6 MB）で、1 runあたり100 MB程度と見込む。ただし未測定なので、**空きが20 GB以上**であることを開始の条件にする。学習の入口自身も、epochの境界で、見積もった必要量の1.25倍を確かめる（`check_resources`） |
| RAM | 入口の境界の確認（`RAM_AVAILABLE_MIN_FRACTION`）に加え、外側でRSSのpeakとavailableを記録する |
| GPU | 専有。V-CAP-1で、全9条件に10%以上の余裕があることを確かめている（最小23.55 GB）。OOMは失敗として止まり、再試行しない |

**段階Iの後の予算gate（S6-5 §4.2、S5-3）：**
- 各armの実測t_a（学習、validation、保存、付帯）から、残りの531 epochの時間を見積もる。内訳は、段階IIが9×19、段階IIIとIVが18×20である。
- 未実行の部分に25%の運用予備を置く。
- disk（実測のcheckpointと評価のサイズからの総量、1.25倍の余裕）、RAMを確かめる。
- これらを報告し、段階II以降の全体の上限について、ユーザーの了承を受ける。
- 見積りが上限を超える場合は、一括の実行に進まない（S5-6、S5-7）。

### 274.6 管理側に判断してほしいこと

| ID | 事項 | 推奨 |
| --- | --- | --- |
| **K10-1** | RUN_ROOT | `/mnt/data/3d_projects/stage5_private_work/s5_19_formal/`（新規、全27 runで共通） |
| **K10-2** | 段階Iで共有する項目 | 時間、資源、サイズ、hash、完了状態だけ。validationの指標とtrain lossは、全27 runが終わるまで共有しない |
| **K10-3** | 時間の上限 | runごとに外側で90分、TERMの後60秒でKILL。段階I全体は最大13.5時間とgate・回収。ユーザーの了承が要る |
| **K10-4** | diskの開始条件 | RUN_ROOTのファイルシステムの空きが20 GB以上（`df`だけで確かめる） |
| **K10-5** | 外側の手順 | S19-8の`run.sh`には加えず、**新しいスクリプト`stage5_s5_19_s19_9_run.sh`**（`phase1`のmodeだけ）を作る。S19-8のlibと照合の関数を使い、gate（§274.2）、9条件の逐次実行、private側からの許可項目の取出し、照合を行う。合成検査はS19-8と同じ方式（固定の数行だけを差し替えた複製を、偽の環境で動かす）で行う。新しい照合は、`e4_accepted`、`acmp_accepted`、`phase1_run`（runごとの取出し結果の照合）の3つ |

### 274.7 次の作業

1. K10-1〜K10-5の判断を受けて、外側の手順、照合、取出し、合成検査を実装し、提出する。
2. 合成検査の結果を受け入れてもらい、ユーザーが時間予算（K10-3）を了承した後に、段階Iの実行の承認を依頼する。

S19-9の実行は未承認である。既存の留保、期待値の来歴と内容の留保、一時的な変更の検出の限界、旧結果、internal_testの封印を維持する。

## 275. 管理回答：S274計画監査・K10-1〜5と実装条件（2026-11-10 JST）

### 275.1 結論と判断事項への回答

**計画の基本方針を受け入れ、以下を反映した外側手順・抽出・照合・合成検査の実装へ進んでよい。正式学習の実行承認ではない。**

| ID | 管理回答 |
| --- | --- |
| K10-1 | **採用。** `/mnt/data/3d_projects/stage5_private_work/s5_19_formal/`を全27論理run共通のRUN_ROOTとする。初回phase1の開始前に不存在または空を確認し、既存データがあれば削除・上書きせず停止する。各条件開始時にはその論理runが未作成であることを確認する。共通rootの空確認を2条件目以降にも要求しない。段階II以降は同rootを継続使用する |
| K10-2 | **採用。** 段階Iの共有は完了・整合性・時間・資源・容量・hashの許可項目に限定し、train loss、validationのAP/loss等の性能値と動画別情報は共有しない。内部の正規の評価・best選択・保存は変更しない。全27 run後の比較方針も維持する |
| K10-3 | **90分/runを採用。ユーザー了承済み（§275.5）。** 9 runのlauncher上限合計は13.5時間、TERM後60秒でKILL、gate・回収・抽出等は別。これは全工程を13.5時間で必ず打ち切る共通timerではない。承認値は明示し、停止時に次条件へ進まず、延長・再実行は別判断 |
| K10-4 | **20 GBを暫定の最低空き条件として条件付き採用。** 下記の単位・確認頻度・実測更新を反映する。100 MB/runの概算だけをもって十分と保証しない |
| K10-5 | **採用。** 新しいS19-9専用の外側スクリプトを作り、phase1だけを実装する。既存S19-8の受入記録・承認境界を保つ。共用関数を変更する場合は影響範囲と既存modeの回帰検査も提出する。テスト用差替えは複製側だけで行い、本番に差替え口を設けない |

追加のprivate読取り・学習実行は本回答では承認しない。以下の指摘は計画・外側実装で対応でき、固定Stage5本体の改修を現時点で要求するものではない。

### 275.2 コード照合で必要となった補強

**P1：最終epochの資源不足を外側で止める。** `train_stage5_s5_19.py`はepoch_completeへ`resource_stops`を記録するが、`if stops and epoch < args.stop_after_epoch`の場合だけ`held_for_resources`を返す。段階Iのepoch1は停止指定epochなので、資源不足があっても`stopped_at_epoch_boundary`・exit 0になり得る。したがって、`phase1_run`はexit・attempt_end・epoch番号だけで成功扱いせず、epoch_completeの`resource_stops`が空であることと資源記録の完全性を確認する。理由があれば正常に保存されたepoch1は保持しつつ、phase1は資源保留として次条件を始めない。合成caseに「exit 0・epoch1完了・resource_stops非空」を含める。

**P2：生ログもprivateに置く。** `.sh`はコマンド引数のpathを表示し、Python入口はtrain loss・validation APを出力する。stdout/stderr、ledger・manifestの全文、例外本文、学習出力を共有ログへ流さない。子processの生ログはprivate、共有側は許可schemaによる抽出結果と固定の状態・停止コードだけにする。抽出失敗時も生ログのtailや例外本文を共有しない。既存libの利用箇所は、ログの保存先と終了時の一覧表示まで確認する。抽出の正常・停止・不正記録について情報境界の合成検査を行う。

**P3：epoch1の整合性を実体に結び付ける。** 対象preset・seed42・logical_run_id、初期artifact、E4のrecord hashとfingerprint、attempt_start/endの対応、唯一の完了epoch1、manifestとcheckpointの実hash・epoch整合、epoch_completeとの結合を確認する。初回実行は原則attempt1とし、未知のattemptや不完全な残存runを自動修復・再開しない。性能値は共有しないが、必要な記録整合性の検証を省略する理由にはしない。

**P4：資源確認を各条件へ適用する。** 20 GBは十進の`20,000,000,000 bytes`とし、実装・表示の単位を統一する。rootが未作成なら既存親のfilesystemを確認し、作成後は実際のRUN_ROOTを再確認する。初回だけでなく各runの開始前と終了後に空きを確認する。RAM available/total、GPU専有、容量不足・OOM・記録欠損時の停止を明記する。20 GBは段階Iの暫定下限であり、全540 epochの容量保証ではない。初回以降の実測サイズと必要量を反映し、不足が見えたら次条件へ進まない。

### 275.3 予算gate・計測の精密化

- 2.79秒/windowと30〜40分/runはR-3からの外挿であり、全9条件の実学習時間を保証しない。90分で止まった場合は技術・資源保留として扱い、性能に基づくearly stoppingへ読み替えない。
- epoch1には固定epoch5/10/20のsanity3推論がない。一方、入口はsanity dataset/indexを構築するため、「sanityデータを一切読まない」とはしない。また初回bestの保存は有効なAPでbest更新が成立する場合であり、無条件に保存される前提にしない。
- 残り531 epochの算定は、条件別の学習・validation・保存・起動を分け、後続の固定epochで増えるsanity評価・幾何診断等の出力処理、一時ファイルとcheckpointの増加も計上する。epoch1平均を531倍して25%足すだけで未観測処理を吸収したとはみなさない。未測定項目は仮定・追加観測方法を明示する。
- `attempt_start.input_check.recompute_seconds`は確認Aの再hash区間の計測値であり、入力確認全体や起動時間と混同しない。RSS・GPU peak等はprocess自身の記録か外側sampleか、sample周期・取り逃しの限界を区別する。
- A-CMPのsummary hashは共有ファイルを再計算し、§274.2の`9eb1659f06f71f37a9c9b20fa045f783033835a7718a9f053653f08db0956dfd`と一致した。新checkerはこのhashだけでなく、既定catalogの12 ID・67 caseの集合と一意性、全必須pass、source75件の現在値、selftest129件の結果と集計の一致を確認する。E4も§273.3の4固定値を結び付けて確認する。

### 275.4 次の提出物・ユーザー判断

実装チャットは本回答を管理書・計画へ同期し、専用外側手順、privateからの抽出と共有checker、正常・異常・情報境界の合成検査を実装して提出する。コード・合成検査・具体実行手順を監査した後、正式初期9epochの実行を判断する。停止時はそれまでの完了runを保持し、初回rootの空条件を満たすための削除や別rootへの無断やり直しを行わない。

**K10-3の時間予算は、本監査後にユーザー了承を得た（§275.5）。** 1 run最大90分、9 runのlauncher上限合計13.5時間、TERM後60秒でKILL、gate・回収等は別として計画修正・外側実装を進めてよい。RUN_ROOTと共有項目・暫定disk下限の採用には追加のユーザー判断を要しない。正式学習は未承認であり、既存留保とinternal_test封印を維持する。

### 275.5 K10-3の時間予算へのユーザー了承（2026-11-10 JST追記）

ユーザーから「時間予算は了承できます」と明示的な回答を受けた。**段階Iの各run最大90分、9 runのlauncher上限合計13.5時間、TERM後60秒でKILL、gate・回収・抽出等の前後処理は別というK10-3の時間予算を了承済みとして記録する。** 同じ条件について再度の了承を求める必要はない。

実装チャットは管理書・計画・実行手順へこの了承を反映する。コード・合成検査・具体実行手順を提出し、管理側の監査後に正式初期9epochの実行承認を受ける。本追記は時間予算の了承であり、学習開始の承認ではない。段階II以降の予算と実行は、段階Iの実測を踏まえて別途判断する。

## 276. §275の同期、S19-9段階Iの外側の手順の実装、合成検査の手順（2026-11-10 JST）

§275を受け、管理書を版186に同期した。K10-1〜K10-5の採用と、時間予算へのユーザーの了承（§275.5：各run最大90分、合計13.5時間、TERMの後60秒でKILL、前後の処理は別）を記録した。本節では、P1〜P4を反映した外側の手順を提出する。**合成検査は、実機でまだ実行していない。** 開発コンテナでは`py_compile`と`bash -n`だけを確かめた。Stage5、候補一覧、pins、S19-8のファイル（run.sh、lib、check.py、e4_record）は変えていない。S19-8の照合スクリプトとlibは、変えずに呼び出す。

### 276.1 新しいファイル（すべて`Stage5/`の外）

| ファイル | SHA-256 | 役割 |
| --- | --- | --- |
| `stage5_s5_19_s19_9_run.sh` | `c07723b76bc38dd16921d1b2ba872cf09be6b85c61258945a8677139ed67bd74` | 段階Iの外側の手順（`phase1 --approved <digest>`だけ） |
| `stage5_s5_19_s19_9_extract.py` | `41a2833b4f3e922cd78e0309a35c4744be7a41b217d66e9344d8ca95aaabb9bf` | 各runのprivateの記録を読み、許可した項目だけを1行のJSONで出す |
| `stage5_s5_19_s19_9_check.py` | `81517c6eb97b5462ed526817ec8d6634bb0acc4091e208f993223e6d6df755b0` | 照合：`acmp_accepted`、`e4_accepted`、`e4_record`、`resources`、`phase1_run` |
| `stage5_s5_19_s19_9_check_test.py` | `d13ebf0bf986576cf3ac067a321f7676f66b6abe5d5581f65479389c07f04a69` | extractと照合の合成検査（65件） |
| `stage5_s5_19_s19_9_run_test.sh` | `f5d8e4816bbb35d29a48874e16315e683e7fcba369c9382e8ea9585ef828ceb8` | `run.sh`そのものの合成検査（42件） |

### 276.2 `stage5_s5_19_s19_9_run.sh`

- **固定の値：**
  - RUN_ROOT `/mnt/data/3d_projects/stage5_private_work/s5_19_formal`（K10-1）
  - privateのログの根 `…/stage5_private_work/s5_19_formal_logs`
  - 各runの上限は5400秒、猶予は60秒
  - diskの下限は`20,000,000,000` byte（十進、P4）
  - RAMは20%
  - 9条件の順序と、seed 42
  - E4のrun IDと、確定記録の既定path
  - いずれも通常の代入で、環境変数やoptionで変える経路はない（K10-5）
- **引数：** `phase1 --approved <64桁>`だけを受け付ける。ほかはファイルに触れる前にexit 2で拒否する。
- **gate（開始時と終了時）：**
  - S19-8の`e4`と同じ項目（HEADの不変、clean、`--relative`の差がpinsだけ、97件、pins、J-1、V1、V2、V3）。S19-8の照合スクリプトで確かめる。
  - 加えて、`e4_accepted`（summaryのhash、fingerprint、record）、`e4_record.py --run 20261109T200158Z`の出力が固定のrecord hashであること（`e4_record`）、`acmp_accepted`。
- **RUN_ROOT（K10-1）：** 開始gateの後に確かめる。
  - 存在して空でなければ止まる。何も削除しない。
  - 存在しなければ、親のファイルシステムでdiskとRAMを確かめてから作る（mode 700）。
- **各run（`s8_in_order`、止まったら次を始めない）：**
  1. **開始前：** 論理runのディレクトリがないこと。RUN_ROOTのdiskとRAM（`resources`）。GPUを専有できること（S19-8の`check gpu`）。
  2. **実行：** 固定launcher `train_stage5_s5_19.sh`を、J-1の子環境と、`PRESET`、`SEED=42`、`RUN_ROOT`、`MODE=new`、`STOP_AFTER_EPOCH=1`、`INPUT_CHECK_RECORD`、`APPROVED_PINS_SHA256`、`CONFIRM=1`だけで起動する。専用のprocess群で、上限は5400秒。
  3. **出力（P2）：** launcherのstdoutとstderr（コマンドのpathやtrain loss、validation APを含む）は、**privateのログ**（`s5_19_formal_logs/<session>/<preset>.log`）にだけ書く。共有側に出るのは、process群の行、終了code、照合の結果だけである。
  4. **照合：** `extract.py`がprivateの記録を読み、許可した項目を共有のsessionに書く。それを`phase1_run`で照合する（§276.3）。
  5. **終了後：** diskとRAMを再び確かめる（P4）。
- **GPUの記録：** 段階Iの全体で60秒ごとに行う（V3と同じ）。
- **終了時：** sessionとprivateのログを読取り専用にし、sessionのファイルのhashを記録する。privateのログの中身は表示しない。

### 276.3 extractと`phase1_run`（P1、P3、K10-2）

**`extract.py`（private側で実行、標準ライブラリだけ）：**
- **読むもの：** `run.json`、`ledger.jsonl`、epoch 1のmanifest、pointers。manifestに載っているすべてのファイルは、hashを取り直す。
- **止まる条件：** 次のどれかに当たれば、固定コードで止まる（記録の中身は出さない）。
  - 想定外のevent
  - 新しい開始でない`attempt_start`
  - manifestのhashが`epoch_complete`の記録と違う
  - checkpointやファイルのhashが違う
  - `file_bytes`が実際の大きさと違う
  - epoch 1以外のmanifestやディレクトリ（`incomplete_before_*`を含む）がある
  - `latest`、`best`のpointerが違う
  - 未知の`resource_stops`の理由
- **出さないもの：** train loss、validationのAPとloss、`best.json`のap、path、identity、例外の本文（`stops/`の中身）。`attempt_end`の`type`と`code`は、固定の語の形のときだけ出す。
- **runが完了していない場合：** `status`を`not_one_attempt`または`epoch_1_not_completed`として、exit 0で返す。`phase1_run`がこれを拒否する。

**`phase1_run`（共有側）：**
- キーの集合は厳密に26個。
- identityは、preset、seedの整数42、logical_run_id。
- `output_dir`がRUN_ROOTであること。初期artifactが`55ec6e6b…438b`であること。
- attemptが`a001`の1回だけで、停止の記録がないこと。`attempt_end`が`stopped_at_epoch_boundary`、`last_complete_epoch`が1であること。
- 確認Aの記録が、E4の固定のrecord hashとfingerprintであること。pinsが承認digestであること。gitが実行時のHEADで、cleanであること。
- 秒数は0〜5400で、部分の合計が全体を超えないこと。
- **資源の10項目がすべて記録されていること。`resource_stops`が空であること（P1）。** 学習の入口は、最後のepochでは資源の停止理由を記録してもexit 0で終わる（§275.2 P1）。そのため、exit 0だけでは通さない。
- サイズが整合していること（checkpointは0より大きく、runディレクトリはcheckpointと評価の合計以上）。
- pathのような文字列がないこと。

### 276.4 `acmp_accepted`と`e4_accepted`（§275.3）

- **`acmp_accepted`：**
  - summaryのhashが`9eb1659f…6dfd`で、ディレクトリ名がrun IDであること。
  - summaryの次の項目が固定値どおりであること：catalog、想定と受領の67件、`collection_complete`、`all_required_pass`、missing・duplicated・unknown・invalid・not_passedが空であること、67件すべてpass。
  - 結果行が67件で、IDが一意であること。検証IDの集合がA-CMP-1〜12であること。各行のIDがその検証IDで始まること。
  - source記録が1種類で、75件が候補一覧と一致すること。
  - selftestが129件passであること（S19-6の照合関数をそのまま使う）。
- **`e4_accepted`：** summaryのhash、run ID、pass、fingerprint、recordが§273.3の固定値と一致すること。

### 276.5 合成検査

**check test（65件）：**
- **正常：** epoch 1が完了した合成のrun（最初のbestあり／なし）、別のpresetのrun。
- **extractが止まるもの（11件、それぞれphase1_runも拒否：22件）：** runディレクトリがない、seed 100、`run.json`のidentity、checkpointの改変、ledgerと違うmanifest、`incomplete`のディレクトリ、2つ目のmanifest、latest pointer、未知のevent、新しい開始でないattempt、未知の停止理由。
- **extractは読めるが、phase1_runが拒否するもの（5件×2）：** **exit 0でepoch 1が完了していて`resource_stops`が空でない場合（P1）**、資源の項目の欠落、2回のattempt、技術的な失敗、固定の語でないcode。
- **phase1_runの拒否（13件）：** 別のfingerprint、別のrecord、別のpins、別のHEAD、dirty、別の初期artifact、上限の超過、部分の合計が全体を超える、性能値の追加、pathのような値、output_dirの違い、checkpointが0 byte、seedが小数。
- **情報の境界：** すべてのcaseで、出力に、合成のAP・loss・path・動画名が含まれないことを確かめる。
- **その他：** `resources`の5件（ちょうど20,000,000,000 byte、1 byte不足、RAM 19%、欠落、数字以外）。`e4_record`の4件。
- **受入済みのrun：** 本物の共有記録（A-CMPとE4）でそれぞれ通ること。改変した複製でそれぞれ拒否されること（4件）。

**run test（42件）：**
- 偽のgit repository、偽のinterpreter、偽のlauncher、偽の`nvidia-smi`の下で、複製した`run.sh`を動かす。差し替えるのは6行（Stage5、固定revision、python、RUN_ROOT、ログの根、上限3秒）で、違いがちょうど6行であることを確かめる（7件）。
- **引数の拒否（7件）：** すべてexit 2で、何も呼ばず、sessionもRUN_ROOTも作らない。
- **9件すべてが通る場合（11件）：**
  - 固定の順序で起動する。
  - launcherの環境は、J-1の子環境と、runの値だけである。
  - 両方のgateの全項目と、runごとの照合（extract 9、phase1_run 9、GPU 9、resources 19）がある。
  - 渡す値が正しい。
  - **launcherの出力（APとpath）が共有側になく、privateのログにだけある（P2）。**
  - sessionとprivateのログが読取り専用になる。
- **止まる場合：**
  - RUN_ROOTが空でない場合（何も始めず、何も削除しない）
  - 開始gateの4種の失敗（launcherを起動せず、RUN_ROOTも作らない）
  - 2つ目のrunのexit 1（後続も終了gateもない）
  - 3つ目の照合の失敗
  - 最初のrunの前のresources、最初のrunの後のresources
  - 2つ目の前のGPU
  - 上限（process群が残らない）
  - 次のrunのディレクトリが既にある場合
  - 終了gateの失敗
- **本番の値：** 本番の値の確認、後始末。

**既知の限界：**
- 本物の学習、本物の`train_stage5_s5_19.sh`、本物のprivateの記録の形は、合成で再現したものしか確かめていない。extractの形の照合は、学習の入口のコード（`run_state.py`、`train_stage5_s5_19.py`）を読んで作ったものである。
- 段階Iの最初のrunで形が合わなければ、extractの固定コードで止まる。その場合は、記録を残して報告する。

### 276.6 合成検査のコマンド（commitの後）

```bash
cd /mnt/data/3d_projects/models/Stage5
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
D=../docs/stage5/s5-19
C=../.tmp/log_$(date +%y%m%d)_s276_check_test.log
R=../.tmp/log_$(date +%y%m%d)_s276_run_test.log
if [ -e "${C}" ] || [ -e "${R}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not run"
elif ! printf '%s\n' \
  "c07723b76bc38dd16921d1b2ba872cf09be6b85c61258945a8677139ed67bd74  ${D}/stage5_s5_19_s19_9_run.sh" \
  "41a2833b4f3e922cd78e0309a35c4744be7a41b217d66e9344d8ca95aaabb9bf  ${D}/stage5_s5_19_s19_9_extract.py" \
  "81517c6eb97b5462ed526817ec8d6634bb0acc4091e208f993223e6d6df755b0  ${D}/stage5_s5_19_s19_9_check.py" \
  "d13ebf0bf986576cf3ac067a321f7676f66b6abe5d5581f65479389c07f04a69  ${D}/stage5_s5_19_s19_9_check_test.py" \
  "f5d8e4816bbb35d29a48874e16315e683e7fcba369c9382e8ea9585ef828ceb8  ${D}/stage5_s5_19_s19_9_run_test.sh" \
  "5da029cb3a2fc9ecaaa166f6fd0388273eb7f508c9f438209685744d8f3a0848  ${D}/stage5_s5_19_s19_8_check.py" \
  "e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577  ${D}/stage5_s5_19_s19_8_lib.sh" \
  | sha256sum -c --quiet; then echo "files differ; not run"
else
  "${PY}" -I ${D}/stage5_s5_19_s19_9_check_test.py > "${C}" 2>&1; echo "exit=$?" >> "${C}"; tail -n 2 "${C}"
  bash ${D}/stage5_s5_19_s19_9_run_test.sh > "${R}" 2>&1; echo "exit=$?" >> "${R}"; tail -n 2 "${R}"
  echo "== tree after the tests (expected: clean)"; git status --porcelain --untracked-files=all; echo "(end)"
fi
```

**期待する結果：**
- check test：`{"cases": 65, "failed": 0, …}`と`exit=0`
- run test：`run_test: 42 passed, 0 failed`と`exit=0`
- 作業ツリーはclean

check testは`Stage5/`から実行する。受入済みのA-CMPとE4の共有記録を読むためである。privateの記録、GPU、実データは使わない。

### 276.7 管理側への依頼

1. §276.1〜276.5のコードを監査してほしい。
2. 合成検査の結果を本チャットが照合して報告した後、段階Iの実行手順（`stage5_s5_19_s19_9_run.sh phase1 --approved 7cfaf437…4690`）を提出する。その時点で実行の承認を判断してほしい。時間予算は§275.5で了承済みである。

S19-9の実行は未承認である。既存の留保とinternal_testの封印を維持する。

## 277. 段階Iの合成検査の結果、実行手順、実行承認の依頼（2026-11-10 JST）

§276.6を実機で実行した。**check testは65件、run testは42件、すべて通った（どちらもexit 0）。** 本チャットはログ3本を全文で照合した。本節では、§276のコード監査と、段階Iの実行承認をお願いする。

### 277.1 ログ

| ログ | SHA-256 | 内容 |
| --- | --- | --- |
| `.tmp/log_261110_s276_commit.log` | `7da332249abbec986192a7c01e61bdd0123861d8bcfc70e93d7e65aca04f1e00` | commit `70193403e3ca5a86d49b6bf4a6c111070700a00a`（親`80ecc20`）。8ファイル、新しい5件のhashはOK。Stage5の差はpinsだけ、clean、exit 0 |
| `.tmp/log_261110_s276_check_test.log` | `52eb348c658965585243122ceca6f503ddc4b837245a26bee4632cd829a04cdf` | `"pass": true`が65行。`{"cases": 65, "failed": 0}`、exit 0 |
| `.tmp/log_261110_s276_run_test.log` | `0fdcd7a42d8d3d62e357d1ca6195819b1df02e4407019364c233a9a0d6baa9b9` | `pass`が42行、FAILは0行。`run_test: 42 passed, 0 failed`、exit 0 |

**主なcase：**
- 受入済みのA-CMPとE4の、本物の共有記録の照合が通った（`acmp_accepted:the_formal_run_as_it_is`、`e4_accepted:the_accepted_run_as_it_is`）。改変した複製は拒否された。
- exit 0でepoch 1が完了していて、`resource_stops`が空でないrunを拒否した（P1）。
- extractの出力に、合成の性能値とpathが出ないことを確かめた。launcherの出力が共有側に出ず、privateのログにだけあることを確かめた（P2）。
- 複製との違いがちょうど6行であることを確かめた。

テストの後の作業ツリーの状態は端末に出しており、ログには残していない。本チャットが現在の作業ツリー（HEAD `7019340`）を見て、cleanであることを確かめた。

### 277.2 段階Iの実行手順（承認されたら実行）

**前提：**
- 管理側の承認を同期し、文書をcommitしてから実行する。作業ツリーがcleanであること。
- RUN_ROOT `/mnt/data/3d_projects/stage5_private_work/s5_19_formal/`がないか、空であること（スクリプトが確かめ、空でなければ何もせず止まる）。
- 実行中は、文書の編集もcommitもしない。入力の更新、ほかのGPUの仕事、prepare、V3、E4と並行させない。
- 接続が切れても止まらない端末（tmuxなど）で実行する。
- **時間：** 各runの上限は90分、9 runの上限の合計は13.5時間。TERMの後60秒でKILLする。gate、回収、取出しは別にかかる（§275.5で了承済み）。
- 実行は1回だけで、自動の再実行はしない。

```bash
cd /mnt/data/3d_projects/models/Stage5
D=../docs/stage5/s5-19
L=../.tmp/log_$(date +%y%m%d)_s277_phase1.log
if [ -e "${L}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not started"
elif ! printf '%s\n' \
  "c07723b76bc38dd16921d1b2ba872cf09be6b85c61258945a8677139ed67bd74  ${D}/stage5_s5_19_s19_9_run.sh" \
  "41a2833b4f3e922cd78e0309a35c4744be7a41b217d66e9344d8ca95aaabb9bf  ${D}/stage5_s5_19_s19_9_extract.py" \
  "81517c6eb97b5462ed526817ec8d6634bb0acc4091e208f993223e6d6df755b0  ${D}/stage5_s5_19_s19_9_check.py" \
  "5da029cb3a2fc9ecaaa166f6fd0388273eb7f508c9f438209685744d8f3a0848  ${D}/stage5_s5_19_s19_8_check.py" \
  "e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577  ${D}/stage5_s5_19_s19_8_lib.sh" \
  "145ef6a7021befff885af6cf291f104ac5fc01acac928a10c161bb8e83941fd0  ${D}/stage5_s5_19_s19_8_e4_record.py" \
  "811e0a4e6f32f3ce2a4295d65cce9b6f66062a6e3c6c5df39d52b29b029e9e6d  ${D}/stage5_s5_19_s19_7_lib.sh" \
  "c93a29223bec59a072c3003c55c1380c595ee1d7a8e6fdac06e41502203f5791  ${D}/stage5_s5_19_s19_6_check.py" \
  "b85c09cd761165acb9efb6e87f7318d46a0ea99f53423a8a44c71eb494674b3d  ${D}/stage5_s5_19_s19_7_check.py" \
  | sha256sum -c --quiet; then echo "outer tools differ; not started"
else
  bash ${D}/stage5_s5_19_s19_9_run.sh phase1 --approved 7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690 > "${L}" 2>&1
  echo "exit=$?" >> "${L}"; tail -n 5 "${L}"
fi
```

**期待する結果：**
- ログに`== S19-9 phase1: every run, its check and both gates passed`の行がある。その後にsessionのhashの一覧が続き、最後の行が`exit=0`である。
- 9 runそれぞれについて、`phase1_run`の照合結果（秒数、サイズ）がログに出る。性能値は出ない。

**止まった場合：**
- 止まったrunより後の条件は始めない。それまでに完了したrunは保持する。
- RUN_ROOTを空にするための削除や、別のrootでのやり直しはしない（§275.4）。
- ログ（共有）を提出してほしい。privateのログと記録は、実機に残す。
- 再実行や、`restart_before_first_epoch`による続きの実行は、別に判断を受ける。

**提出してほしいもの：** ログのpath。sessionはログに出る。本チャットが、ログ全文、session、9 runの取出しの結果を照合し、予算gateの材料をまとめる（§274.5、§275.3）。予算gateの材料は、armごとの時間、残り531 epochの見積り、diskとRAMである。

### 277.3 管理側への依頼

1. §276のコードと、本節の合成検査の結果を監査してほしい。
2. §277.2の手順による段階Iの1回の実行を承認するかを判断してほしい。

S19-9の実行は未承認である。既存の留保とinternal_testの封印を維持する。

## 278. 管理回答：S276〜277の実装・合成検査監査（2026-11-10 JST）

### 278.1 結論と確認範囲

**合成検査の成功は確認した。ただし、段階Iの正式初期9epochの実行承認は保留する。** 下記P1-A〜Cを外側スクリプトで修正し、合成検査と再監査を経て判断する。受入済みのS19-8・E4を取り消すものではない。

［コード・記録］§276の新規5ファイル、S19-8から呼び出す照合・実行処理、固定学習入口の記録形式、§277のログ3本を確認した。新規5ファイルとログ3本のSHA-256は報告値と一致する。check testは65件成功・failed 0、run testは42件成功・failed 0で、双方exit 0。commitログの`70193403e3ca5a86d49b6bf4a6c111070700a00a`と8ファイルの記録も整合する。これらは提出された実機ログの照合であり、本監査でGPU・private入力・学習・合成テストを実行したものではない。

固定順序・seed 42・epoch 1停止、privateへのlauncher生ログ保存、run前後の資源確認、後続停止、時間上限、終了gateを確認した。特に最終epochでexit 0でも`resource_stops`が残れば拒否する§275.2 P1は、コードと合成結果の両方で確認できた。

### 278.2 実行前の修正事項

**P1-A：A-CMPの67 caseを既定集合と照合する。**

`stage5_s5_19_s19_9_check.py`の`cmd_acmp_accepted`（79行以降）は、67件の一意性、12検証IDの集合、case IDのprefixを調べるが、既定catalogの67 caseとの完全一致を調べていない。たとえば1行のcase IDを同じ検証IDの未知のsuffixに変更しても、他の条件を保てばこの検査では拒否されない。summaryの固定hashは別ファイルであるresultsのこの変更を拘束しない。§275.3で指定した集合照合が未完である。

既定catalogに基づく期待case集合と実際の集合を完全一致させ、missing・unknown・duplicateを独立に拒否する。summaryを変更せずresultsだけを未知caseへ置換する合成caseを加える。現在の受入済みA-CMP記録に不整合を発見したという意味ではなく、開始gateの検出能力の修正である。

**P1-B：privateから共有へ出す前の型検査と、失敗時・読取り時の境界を完成させる。**

`extract.py`の124行以降では、`attempt_end.epoch`、`last_complete_epoch`、`process_memory.rss_high_water_bytes`等を型検査せず出力へコピーする。正常なwriterは所定の型を出すが、不正な記録にpath等が入った場合、共有checkerが拒否する前に共有JSONへ書き出される。共有後のpath検査だけでは漏出防止にならない。途中returnを含め、private由来の出力を数値・厳密なboolean・許可した固定語・hash等に限定し、型不正時は固定failure codeだけを返すこと。

加えて、`run.sh`の`resources_record`（171行以降）は`df`のstderrを共有のresourcesファイルへ保存し、privateディレクトリ作成時の`mkdir`もstderrを共有実行ログへ流す。失敗時に対象private pathが出るため、これらの生stderrとextractのstderrは共有へ直結させず、共有には固定エラーだけを残す。診断情報を保存する場合はprivate側とし、その保存先自体を作れない場合も生エラーを共有へ出さない。

また`extract.py`の192行以降はmanifest内の`..`のみを拒否しており、絶対pathおよびrun外を指すsymlinkを読める。hash/stat/readの前にrun内への解決を確認する。同じ境界をrun・ledger・manifest・pointer等にも適用し、runディレクトリ自体の外部symlinkも考慮する。合成では数値欄にprivate文字列を入れた場合、df/mkdirの失敗、絶対path・外部symlinkを確認し、非zero終了だけでなく共有ログ・session全体に禁止情報が残らないことを確認する。

**P1-C：epoch 1の来歴を、ledgerの順序とidentityまで照合する。**

`extract.py`の115〜128行では複数の`attempt_end`から最後だけを採用する。`attempt_start`1件と`epoch_complete`1件があっても、endの重複やイベント順序の逆転を拒否しない。またrun.json・attempt_start・manifestの`active_sha256`／`training_contract_sha256`の一致を確認していない。固定入口がこれらを記録することは確認できるが、抽出時の完了判定はその整合性まで拘束していない。

段階Iの正常完了は同一`a001`のstart → epoch_complete → end各1件・この順序を要求し、run.jsonとmanifestの共通identity、およびstartのactive/training contract hashを照合する。必要なepoch・seed・件数は厳密な整数、booleanは厳密なbooleanとして扱う。end重複・順序逆転・各identity hash不一致の拒否を合成検査へ追加する。これは内部のcheckpoint tensorを新たに本環境で読む依頼ではない。現抽出が確認するcheckpointはファイルhashとmanifest上のepochの連結であり、checkpoint内部のepochをdeserializeして照合したとは記載しないこと。

### 278.3 次の依頼範囲・ユーザー判断

実装チャットはP1-A〜Cを外側ツールで修正し、管理書に本保留を同期する。合成の正常系65件・42件に対する回帰と上記異常系を実機で確認し、更新hash、ログ、具体的な実行手順を報告する。固定Stage5ソース・pins・候補一覧を変更せず、正式学習は再監査まで開始しない。§277.2の現hash付きコマンドは修正後に更新する。

**追加のユーザー判断は現時点では不要。** §275.5で了承済みの各run 90分、9 run合計13.5時間、TERM後60秒、前後処理別という時間予算は維持し、再了承を求めない。今回の保留は実装上の監査条件である。段階II以降は段階Iの実測に基づき別途判断し、既存留保・internal_test封印を維持する。

## 279. §278の同期、P1-A〜P1-Cの修正、合成検査の手順（2026-11-10 JST）

§278を受け、管理書を版188に同期し、段階Iの実行承認が保留中であることを記録した。P1-A〜P1-Cを外側のツールで修正した。**修正後の合成検査は、実機でまだ実行していない。** 開発コンテナでは`py_compile`と`bash -n`だけを確かめた。Stage5、pins、候補一覧、S19-8のファイルは変えていない。時間予算（§275.5）は変えていない。

### 279.1 変更したファイル

| ファイル | SHA-256（前） | 変更 |
| --- | --- | --- |
| `stage5_s5_19_s19_9_check.py` | `773319a13777d58cb34295e58db5b9559cf1305fd5ddfbca10a2a50c591816a5`（`81517c6e…55b0`） | P1-A |
| `stage5_s5_19_s19_9_extract.py` | `5fb707a6af683f31d7d1044db8eb28a52a5d19aff397afe6e4a7c789c9ab8d65`（`41a2833b…bbb9`） | P1-B、P1-C（書き直し） |
| `stage5_s5_19_s19_9_run.sh` | `ffce6421656d53905eed6d11911e4f601c05aca3db26178a7e39bbac893e3070`（`c07723b7…bd74`） | P1-B |
| `stage5_s5_19_s19_9_check_test.py` | `3d0834e3575cc0f00640343064a45bb9898cf2cab746329a7fb156e994f9fb09`（`d13ebf0b…4a69`） | 65件から107件へ |
| `stage5_s5_19_s19_9_run_test.sh` | `01e3a4a83ef2debdbc24cae7491fea9d733fafe050743a86eba130bb2e8352e6`（`f5d8e481…ceb8`） | 42件から47件へ |

### 279.2 P1-A：A-CMPの67 caseを既定の集合と照合する

- `acmp_expected_cases()`を加えた。既定のcatalog `checks/dummy/s5_19_verify_common.py`のhashが候補一覧の値と一致することを確かめてから、`ACMP_CASES`を`ast`で読む（importはしない）。そこから、12 ID、67件の`<ID>:<case>`の集合を作る。catalogがその数でなければ拒否する。
- `acmp_accepted`は、結果行のIDとこの集合を完全に照合する。**欠落（`results:missing:`）、未知（`results:unknown:`）、重複（`results:duplicate:`）を、それぞれ別に拒否する。** 行数67件の照合も残した。
- **合成：** 受入済みのA-CMPの共有記録を一時ディレクトリに複製し、summaryは変えずに`results.jsonl`だけを変えたもの（未知のsuffixへの置換、既存のIDの重複）を拒否する（2件）。summaryのhashの照合は通ったまま、集合の照合で拒否されることを確かめる。

### 279.3 P1-B：共有する前の型の検査と、読む範囲の境界

**extract：**
- 出力に入る値は、すべて先に検査する。許すのは、厳密な整数（boolを除く）、厳密なbool、有限の数、64桁・40桁のhash、固定の語（`attempt_end`のstatus・code、例外のクラス名、attempt ID）だけである。
- 当てはまらない値があれば、固定コードで止まり、記録の中身は出さない。途中で返る場合（`not_one_attempt`、`epoch_1_not_completed`）も同じである。とくに、`attempt_end`の`last_complete_epoch`、`epoch`、`type`、`code`、`rss_high_water_bytes`は、`attempt_end_malformed`で止まる。以前は、型を確かめずに写すか、Noneに置き換えていた。
- **読む範囲：** すべてのファイル（`run.json`、`ledger.jsonl`、manifest、pointers、manifestに載っているファイル、`epochs`、`manifests`、`stops`の一覧）は、runディレクトリの中に解決されることを確かめてから読む。絶対path、`..`、外を指すsymlinkは、`path_outside_the_run`で止まる。
- runディレクトリ自体がsymlinkであるか、root直下の実体でなければ、`run_directory_not_in_the_root`で止まる。
- runディレクトリの大きさは、linkをたどらず、通常のファイルだけで数える。

**run.sh：**
- private側のpathを読むステップのエラー出力は、private側の`<ログの根>/<session>/stderr_DO_NOT_SHARE.txt`へ送る。対象は、`df`（資源の記録）、RUN_ROOTの`ls`と`mkdir`、extract、record helperである。共有側には固定のメッセージだけを出す。
- privateのログの根とディレクトリを作れないときは、そのエラー出力を捨て、固定のメッセージで止まる（保存先がないため）。
- 共有側に残る`2>&1`は、J-1の記録（S19-8で受け入れたものと同じ内容）とGPUの記録だけである。

**合成：**
- extractで止まるもの（各2件）：
  - `attempt_end`の数値欄と`type`にpathを入れた場合（3件）
  - 失敗のrunの`rss_high_water_bytes`にpathを入れた場合
  - 資源の値にpathを入れた場合
  - 起動の秒数にpathを入れた場合
  - manifestに絶対pathのファイルがある場合
  - manifestに載っているファイルが外を指すsymlinkの場合
  - runディレクトリがsymlinkの場合
  - ledgerが外を指すsymlinkの場合
  - **どれでも、出力にAP、loss、path、動画名が出ないことを確かめる。**
- run test：
  - privateのpathに目印の語`PRIVATEMARK`を含める。偽のextractと偽のrecord helperは、毎回、その語を含むエラーを出す。
  - 次のそれぞれで、**共有のログとsessionの全体にその語が出ないことを確かめる**：9件が通る場合、`df`がその語を含むエラーで失敗する場合、ログの根を作れない場合。
  - あわせて、エラー出力がprivate側の`stderr_DO_NOT_SHARE.txt`にあることを確かめる。

### 279.4 P1-C：epoch 1の来歴を、ledgerの順序とidentityまで照合する

- **完了の条件：** ledgerがちょうど`attempt_start`→`epoch_complete`→`attempt_end`の3件で、この順序であり、すべて`a001`であること。endの重複や順序の逆転は、`ledger_order`で止まる。完了していないrunでも、endが2件以上あるか、順序が崩れていれば止まる。
- **identity：**
  - `run.json`の`active_sha256`、`training_contract_sha256`、`split_manifest_sha256`は64桁であること。
  - `attempt_start`の`active_sha256`と`training_contract_sha256`が、`run.json`と一致すること（`attempt_start_identity`）。
  - manifestの3つのhashが、`run.json`と一致すること（`manifest_identity`）。
- **厳密な型：** epoch、seed、`next_epoch`、`stop_after_epoch`、`last_complete_epoch`、pointerのepochは、boolを除く整数で比べる（`True`や`1.0`を1として通さない）。`new_best`、`best_update`、`dirty`は、厳密なboolで比べる。
- **合成（各2件）：** endの重複、endとepoch_completeの順序の逆転、`attempt_start`の別のactive hash、manifestの別のcontract hash、manifestの別のsplit manifest、manifestのepochが`True`、`run_seed`が`42.0`、`epoch_complete`のepochが`1.0`、`new_best`が`1`、latest pointerのepochが`True`。
- **checkpointについての記載：** 現在の取出しがcheckpointについて確かめるのは、ファイルのhashと、manifestのepoch・pathとの結び付けだけである。**checkpointの中身をdeserializeして、内部のepochを照合したものではない。**

### 279.5 合成検査のコマンド（commitの後）

```bash
cd /mnt/data/3d_projects/models/Stage5
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
D=../docs/stage5/s5-19
C=../.tmp/log_$(date +%y%m%d)_s279_check_test.log
R=../.tmp/log_$(date +%y%m%d)_s279_run_test.log
if [ -e "${C}" ] || [ -e "${R}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not run"
elif ! printf '%s\n' \
  "ffce6421656d53905eed6d11911e4f601c05aca3db26178a7e39bbac893e3070  ${D}/stage5_s5_19_s19_9_run.sh" \
  "5fb707a6af683f31d7d1044db8eb28a52a5d19aff397afe6e4a7c789c9ab8d65  ${D}/stage5_s5_19_s19_9_extract.py" \
  "773319a13777d58cb34295e58db5b9559cf1305fd5ddfbca10a2a50c591816a5  ${D}/stage5_s5_19_s19_9_check.py" \
  "3d0834e3575cc0f00640343064a45bb9898cf2cab746329a7fb156e994f9fb09  ${D}/stage5_s5_19_s19_9_check_test.py" \
  "01e3a4a83ef2debdbc24cae7491fea9d733fafe050743a86eba130bb2e8352e6  ${D}/stage5_s5_19_s19_9_run_test.sh" \
  "5da029cb3a2fc9ecaaa166f6fd0388273eb7f508c9f438209685744d8f3a0848  ${D}/stage5_s5_19_s19_8_check.py" \
  "e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577  ${D}/stage5_s5_19_s19_8_lib.sh" \
  | sha256sum -c --quiet; then echo "files differ; not run"
else
  "${PY}" -I ${D}/stage5_s5_19_s19_9_check_test.py > "${C}" 2>&1; echo "exit=$?" >> "${C}"; tail -n 2 "${C}"
  bash ${D}/stage5_s5_19_s19_9_run_test.sh > "${R}" 2>&1; echo "exit=$?" >> "${R}"; tail -n 2 "${R}"
  echo "== tree after the tests (expected: clean)"; git status --porcelain --untracked-files=all; echo "(end)"
fi
```

**期待する結果：**
- check test：`{"cases": 107, "failed": 0, …}`と`exit=0`
- run test：`run_test: 47 passed, 0 failed`と`exit=0`
- 作業ツリーはclean

既存の正常系（check testの65件、run testの42件）は、すべて残している。名前を変えたcaseは1件だけで、`failure_code_not_a_fixed_word`である。以前は「完了していない」として報告していたが、`attempt_end_malformed`で止まるように変えた。

### 279.6 次の作業

合成検査の結果を照合して報告し、§277.2の実行コマンドを新しいhashに直して提出する。そのうえで、管理側に再監査と、段階Iの実行承認の判断をお願いする。

S19-9の実行は未承認である。既存の留保とinternal_testの封印を維持する。

## 280. P1-A〜P1-Cの修正後の合成検査の結果、更新した実行手順、再監査の依頼（2026-11-10 JST）

§279.5を実機で実行した。**check testは107件、run testは47件、すべて通った（どちらもexit 0）。** 本チャットはログ3本を全文で照合した。

| ログ | SHA-256 | 内容 |
| --- | --- | --- |
| `.tmp/log_261110_s279_commit.log` | `24cb45f0d067099a90e4317a4aa572cd67b43a4278b1f55e4f03a56368f6ce3c` | commit `e447ee18daa567930db2a976a02fcdd5dcc01e51`（親`60f52b3`）。8ファイル、5件のhashはOK、clean、exit 0 |
| `.tmp/log_261110_s279_check_test.log` | `f8396362890346928c3da559ecc621f80c4a4586cdd363133f32a945f4e2a1fb` | `"pass": true`が107行。`{"cases": 107, "failed": 0}`、exit 0 |
| `.tmp/log_261110_s279_run_test.log` | `10c4dea5789740d770afb1bc3dd076372e295d5ccb3941243f76826bc4002003` | `pass`が47行、FAILは0行。`run_test: 47 passed, 0 failed`、exit 0 |

**確認したこと：**
- 既存の正常系（check testの65件、run testの42件）は、修正後もすべて通った。
- §279.2〜279.4で加えた異常系（P1-Aの2件、P1-BとP1-Cのextractの40件、run testの境界の5件）も、すべて通った。

テストの後の作業ツリーは、本チャットが現在のHEAD `e447ee1`で、cleanであることを確かめた。

### 280.1 段階Iの実行手順（§277.2を置き換える）

**前提と、止まった場合の扱い：** §277.2のとおりである。
- 承認の同期と文書のcommitの後に、作業ツリーがcleanであることを確かめて実行する。
- RUN_ROOTはないか、空であること。
- 実行中は編集もcommitもせず、並行もさせない。切れない端末で実行する。
- 各runの上限は90分、合計は13.5時間で、前後の処理は別。
- 実行は1回だけで、自動の再実行も削除もしない。

**変更点：** 新しいhashにした。

```bash
cd /mnt/data/3d_projects/models/Stage5
D=../docs/stage5/s5-19
L=../.tmp/log_$(date +%y%m%d)_s280_phase1.log
if [ -e "${L}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not started"
elif ! printf '%s\n' \
  "ffce6421656d53905eed6d11911e4f601c05aca3db26178a7e39bbac893e3070  ${D}/stage5_s5_19_s19_9_run.sh" \
  "5fb707a6af683f31d7d1044db8eb28a52a5d19aff397afe6e4a7c789c9ab8d65  ${D}/stage5_s5_19_s19_9_extract.py" \
  "773319a13777d58cb34295e58db5b9559cf1305fd5ddfbca10a2a50c591816a5  ${D}/stage5_s5_19_s19_9_check.py" \
  "5da029cb3a2fc9ecaaa166f6fd0388273eb7f508c9f438209685744d8f3a0848  ${D}/stage5_s5_19_s19_8_check.py" \
  "e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577  ${D}/stage5_s5_19_s19_8_lib.sh" \
  "145ef6a7021befff885af6cf291f104ac5fc01acac928a10c161bb8e83941fd0  ${D}/stage5_s5_19_s19_8_e4_record.py" \
  "811e0a4e6f32f3ce2a4295d65cce9b6f66062a6e3c6c5df39d52b29b029e9e6d  ${D}/stage5_s5_19_s19_7_lib.sh" \
  "c93a29223bec59a072c3003c55c1380c595ee1d7a8e6fdac06e41502203f5791  ${D}/stage5_s5_19_s19_6_check.py" \
  "b85c09cd761165acb9efb6e87f7318d46a0ea99f53423a8a44c71eb494674b3d  ${D}/stage5_s5_19_s19_7_check.py" \
  | sha256sum -c --quiet; then echo "outer tools differ; not started"
else
  bash ${D}/stage5_s5_19_s19_9_run.sh phase1 --approved 7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690 > "${L}" 2>&1
  echo "exit=$?" >> "${L}"; tail -n 5 "${L}"
fi
```

**期待する結果：** ログに`== S19-9 phase1: every run, its check and both gates passed`の行があり、最後の行が`exit=0`である。9 runの`phase1_run`の照合結果（秒数、サイズ）がログに出る。性能値とprivateのpathは出ない。

### 280.2 管理側への依頼

1. P1-A〜P1-Cの修正（§279）と、本節の合成検査の結果を再監査してほしい。
2. §280.1の手順による段階Iの1回の実行を承認するかを判断してほしい。時間予算は§275.5で了承済みである。

S19-9の実行は未承認である。既存の留保とinternal_testの封印を維持する。

## 281. 管理回答：S279〜280再監査と段階Iの実行承認（2026-11-10 JST）

### 281.1 結論と監査証拠

**P1-A〜Cの修正と合成検査結果を受け入れ、§280.1の手順による段階Iの1回の実行を承認する。** 今回の再監査で、当該実行を妨げる追加の修正事項は認めなかった。§278の実行保留を、この限定範囲で解除する。

［コード・記録］§279〜280、新規外側5ファイルの更新差分、固定学習入口のidentity・epoch完了・attempt終了の記録形式、合成検査コードとログ3本を照合した。ログ3本のSHA-256は§280の値と一致し、check test 107件・run test 47件がすべて成功、双方exit 0であることを確認した。commitログは`e447ee18daa567930db2a976a02fcdd5dcc01e51`、親`60f52b3edc174fcb8e9b979ee17fd03126f3ffa4`、8ファイルの記録と整合する。

更新5ファイルのhashは§279.1と一致し、§280.1が指定する実行用9ツールのhashもすべて現在値と一致した。固定revision `75b794d0a261695127c13ce1cefe1253e400d1bf`からのStage5差分はpinsのみで、pinsのhashは承認済み`7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690`と一致する。本監査は静的コード確認と提出ログ・hashの照合であり、合成テストの再実行、GPU実行、private入力の読取りは行っていない。

### 281.2 P1-A〜Cの再監査結果

| 指摘 | 確認した修正と検証 | 判断 |
| --- | --- | --- |
| P1-A：A-CMPのcase集合 | 候補一覧とhashが一致するcatalogからASTで期待67 caseを取得し、12 ID・67 caseを確認。resultsのmissing・unknown・duplicateを個別に拒否する。summaryを保持したままresultsのみを未知case／重複へ変更する合成検査も成功 | 受入 |
| P1-B：共有出力・読取り境界 | 抽出前の数値・bool・hash・文字列形式の検査、途中returnの数値欄検査、run内へのpath解決、絶対path・外部symlink拒否を確認。df・extract・record helper等のstderrをprivate側へ移し、privateログの保存先を作れない場合は固定エラーだけを共有。出力値へのpath混入、外部link、df／ログroot失敗、共有sessionへの漏出を対象とする合成検査が成功 | 受入 |
| P1-C：ledgerとidentity | 正常完了を同一a001のstart → epoch_complete → end各1件に限定。run.json・start・manifestのactive／training contract、およびrun.json・manifestのsplit manifest hashを照合。epoch・seed等の厳密な整数とboolを確認し、重複・逆順・hash不一致・型違いの拒否検査が成功 | 受入 |

正常な固定学習入口が段階Iで記録するidentityと、epoch 1での`stopped_at_epoch_boundary`は更新extractの条件と整合する。最終epochの`resource_stops`が空でない場合に後続へ進めない条件、既存の順序・時間上限・資源gate・停止後の保持は維持されている。

合成検査で実データ学習の成功まで確認したとはしない。checkpointについて確認したのはファイルhashとmanifestのepoch・pathとの連結であり、内部epochのdeserialize照合ではない。実機で抽出形式や資源条件の不一致が発生した場合は、検査を緩めず停止して報告する。

### 281.3 承認範囲と実行前後の条件

承認範囲は、固定順序 **C0 → C1-1 → C2-1 → C1-2 → C2-2 → C1-3 → C2-3 → C1-4 → C2-4**、seed **42**、各run **新規開始からepoch 1まで**の計9epochを、§280.1の外側手順で1回実行することに限定する。これらは正式runとして保持し、段階IIで初期化し直す前提にはしない。

実装チャットは本回答を管理書へ同期し、文書をcommitした後、cleanと§280.1のhash照合を通して実行する。固定Stage5ソース、pins、候補一覧、外側コードをこの承認に便乗して変更しない。RUN_ROOTが不存在または空であること、実行中の編集・commit・入力更新・他GPU作業等を並行させないこと、private生ログを共有しないことを維持する。

時間条件は§275.5の了承済み範囲、各run最大90分・9 runのlauncher上限合計13.5時間・TERM後60秒でKILL・gate／回収／抽出等は別とする。停止した場合は完了分と失敗記録を保持し、自動再実行、rootの削除・移し替えによるやり直し、無断resumeを行わない。共有ログとsessionを提出し、再実行は原因確認後に別途判断する。

正常終了後も段階IIへ自動移行しない。9 runの完了・来歴・資源記録、開始／終了gateを照合し、条件別時間、残り531epochの見積り、未観測の固定epoch評価・保存コスト、disk・RAMを予算gateの材料として提出する。性能値を用いた条件選別は行わない。

### 281.4 ユーザー判断

**現時点で追加のユーザー判断は不要。** 時間予算の再了承を求めない。段階I終了後の段階II以降の予算・実行、および途中停止後の再実行は別途判断する。本承認はS19-9全体の完了受入や性能改善の認定ではなく、既存留保とinternal_test封印を維持する。

## 282. §281の同期と実行の前の確認（2026-11-10 JST）

§281を受け、管理書を版190に同期した。外側の手順、Stage5、pins、候補一覧は変えていない。

- **承認の範囲（§281.3）：**
  - §280.1の外側の手順を1回実行する。
  - 対象は、固定の順序C0→C1-1→C2-1→C1-2→C2-2→C1-3→C2-3→C1-4→C2-4、seed 42、各runの新規開始からepoch 1まで、の計9 epochである。
  - これらは正式のrunとして保持し、段階IIで初期化し直さない。
- **実行の条件：**
  - 本節と管理書をcommitし、作業ツリーがcleanであることを確かめてから、§280.1のコマンドを1回だけ実行する（9件の外側ツールのhashも確かめる）。
  - RUN_ROOTはないか、空であること。
  - 実行中は、編集、commit、入力の更新、ほかのGPUの仕事を並行させない。
  - 切れない端末で実行する。privateの生ログは共有しない。
  - 時間は§275.5のとおり（各run最大90分、合計13.5時間、TERMの後60秒でKILL、前後の処理は別）。
- **止まった場合：**
  - 完了したrunと失敗の記録を保持する。
  - 自動の再実行、rootの削除や移し替えによるやり直し、無断のresumeはしない。
  - 共有のログとsessionを提出し、再実行は原因を確かめたうえで別に判断を受ける。
- **正常に終わった後：**
  - 段階IIへ自動では移らない。
  - 本チャットが、9 runの完了、来歴、資源の記録、開始と終了のgateを照合する。
  - あわせて、予算gateの材料をまとめて提出する。材料は、条件ごとの時間、残り531 epochの見積り、まだ観測していない固定epochの評価と保存の費用、diskとRAMである。性能値は使わない。

S19-9全体の受入、段階II以降、停止した後の再実行は、未承認である。既存の留保とinternal_testの封印を維持する。

## 283. 段階I（正式初期9 epoch）の実行結果と予算gateの材料（2026-11-10 JST）

§281の承認に基づき、文書をcommitしてから§280.1のコマンドを1回だけ実行した。**開始gate、9 runそれぞれの開始前の確認・学習・照合・終了後の確認、終了gateのすべてが通り、exit 0だった。** 再実行はしていない。本チャットはログの全文と共有sessionを照合した。private領域と性能値は見ていない。本節では、段階Iの受入の判断と、予算gateの材料（§274.5、§275.3、§281.3）を提出する。

### 283.1 ログとcommit

| 対象 | SHA-256 | 内容 |
| --- | --- | --- |
| `.tmp/log_261110_s282_commit.log` | `da5063bc2bf6003927ac8e08d9eb97b2e3260044c18ee31f6cf94207df5d01e9` | commit `b27b96fc21a852f15f58a40951d15a199cc21b25`（親`bad3438`）。含むのは文書2件だけ。Stage5の差はpinsだけ、clean、exit 0 |
| `.tmp/log_261110_s280_phase1.log` | `2adfb880bea7f716e464db363622893618388fde2db914582746c79f37745abc` | 165行。完了の行がある。最後の行は`exit=0` |

- **実行時のHEAD：** `b27b96f`。開始gateと終了gateで同じ値だった。
- **ツール：** ログに記録された9件の外側ツールのhashは、§280.1の値と一致した。入口`train_stage5_s5_19.sh` `e95d04e0…e5d8`と`.py` `bb43a163…2d9e`も、候補一覧の値と一致した。
- **session：** `../.tmp/s5_19_s19_9/20261110T050843Z_phase1`。49件のファイルを再hashし、すべてログの記録と一致した。ディレクトリは読取り専用である。
- **情報の境界：** ログとsessionの全体に、private側のpath（`stage5_private_work`）、H5、性能値（AP）の文字列はなかった。

### 283.2 gateと各run

- **開始gate（05:08:43Z）と終了gate（09:03:07Z）は同じ結果だった：**
  - Stage5の差はpins 1件、97件一致、pinsは承認値
  - J-1と一致
  - V1、V2、V3、E4は受入済みのまま
  - E4の確定記録が固定のhash（`e4_record`）
  - A-CMP（67件、source 75件）
  - HEADは不変で、cleanだった
- **RUN_ROOT：** 開始時にはなかった。親のファイルシステムで資源を確かめてから作った。
- **9 run：** 固定の順序で、すべて`exit=0`で終わった。process群に残った処理は0。`phase1_run`はすべてok（problemsは0）だった。
  - 開始前と終了後の資源の確認と、開始前のGPUの確認は、すべてokだった。
  - 9 runすべてで、次のとおりだった。
    - attemptは1回（`a001`）で、停止の記録はなかった
    - `status: epoch_1_complete`、`resource_stops`は空
    - 初期artifactは`55ec6e6b…`
    - 確認Aの記録とfingerprintは、E4の固定値と一致した
    - gitは`b27b96f`で、clean
    - `new_best`はtrue、manifestに載っているファイルは25件

| 条件 | 学習（秒） | validation（秒） | 保存（秒） | epochの合計（秒） | 起動（秒） | 確認A（秒） | GPU peak reserved／allocated（GiB） | RSSのpeak（GiB） | RAMの空き | checkpoint（MB） | 評価（MB） | run（MB） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C0 | 1463.0 | 109.5 | 2.77 | 1575.3 | 1.65 | 0.363 | 6.68／2.44 | 3.23 | 84.3% | 9.63 | 35.51 | 45.22 |
| C1-1 | 1460.4 | 109.4 | 2.73 | 1572.6 | 1.58 | 0.363 | 6.78／3.00 | 3.30 | 83.9% | 9.70 | 36.05 | 45.84 |
| C2-1 | 1460.3 | 109.5 | 2.74 | 1572.5 | 1.60 | 0.365 | 6.78／3.00 | 3.27 | 82.8% | 9.87 | 36.13 | 46.08 |
| C1-2 | 1439.6 | 109.3 | 2.77 | 1551.7 | 1.63 | 0.362 | 6.72／5.43 | 3.29 | 83.1% | 10.45 | 35.51 | 46.04 |
| C2-2 | 1439.8 | 109.3 | 2.77 | 1551.9 | 1.59 | 0.365 | 6.72／5.43 | 3.28 | 82.8% | 10.61 | 35.53 | 46.22 |
| C1-3 | 1439.0 | 109.4 | 2.78 | 1551.2 | 1.61 | 0.362 | 6.96／5.20 | 3.28 | 83.1% | 10.05 | 35.50 | 45.63 |
| C2-3 | 1439.3 | 109.3 | 2.77 | 1551.4 | 1.61 | 0.364 | 6.96／5.20 | 3.26 | 84.0% | 10.22 | 35.54 | 45.83 |
| C1-4 | 1439.1 | 109.4 | 2.77 | 1551.2 | 1.62 | 0.359 | 6.68／5.21 | 3.26 | 83.5% | 10.05 | 35.51 | 45.64 |
| C2-4 | 1439.0 | 109.3 | 2.78 | 1551.1 | 1.61 | 0.364 | 6.68／5.21 | 3.28 | 83.3% | 10.22 | 35.51 | 45.81 |

**値の出どころ：**
- 秒数、資源、サイズは、学習の入口が記録した値を、extractが取り出したものである。
- 起動の秒数は、`main()`に入ってから`attempt_start`までの時間である（Pythonの起動とimportは含まない）。
- 確認Aの秒数は、162件の再hashの区間だけである。
- GPUのpeakとRSSは、プロセス自身の記録である。
- 外側のsamplerは60秒ごとの記録で、`nvidia-smi`の使用量の最大は8162 MiBだった。samplerは短いpeakを取り逃すことがある。

### 283.3 観測と、事前の見込みとの比較

- **時間：**
  - launcherの壁時計で、1 runは約25分55秒〜26分19秒、9 run全体は約3時間54分だった。上限は各90分、合計13.5時間である。
  - epochの合計は1551〜1575秒（平均1558.8秒）である。学習が93%、validationが7%を占め、保存は約2.8秒だった。
  - S6-5の外挿（学習だけで約29.3分/epoch）より短い。1 epochを630 windowと仮定すると、学習は2.28〜2.32秒/windowになる（R-3の外挿は2.79秒）。
  - 最初の3条件（C0、C1-1、C2-1）は、学習が約20秒長かった。原因は確かめていない。
- **GPU：** peak reservedは6.68〜6.96 GiBだった。V-CAP-1の最大規模groupの範囲（4.01〜8.40 GiB）に収まり、総メモリ31.35 GiBに対して約24 GiBの余裕がある。
- **RAM：** epochの境界での空きは82.8〜84.3%（総量約62.4 GiB）だった。RSSのpeakは約3.3 GiBである。目安の20%を大きく上回る。
- **disk：** 空きは約4.76 TBで、段階Iで使ったのは約0.41 GB（9 run）だった。
- **確認A：** 162件の再hashは約0.36秒だった。E4のときと同じく、キャッシュかSSDによると考えられる速さである。

### 283.4 予算gateの材料（S6-5 §4.2、S5-3、§275.3）

**時間（残り531 epoch）：**
- 条件ごとのepochの合計時間（t_a）に、残りのepoch数を掛けて求めた。

| 範囲 | epoch数 | 見積り（t_aの合計） | 25%の予備を加えたもの |
| --- | --- | --- | --- |
| 段階II（seed 42、epoch 2〜20） | 171 | 74.0時間 | 92.6時間（約3.9日） |
| 段階IIIとIV（seed 100と200、各1〜20） | 360 | 155.9時間 | 194.8時間（約8.1日） |
| II〜IVの合計 | 531 | 229.9時間 | **287.4時間（約12.0日）** |

**まだ観測していない費用と、その扱い：**
- **固定epoch（5、10、20）の評価：** sanity3の推論と、評価のディレクトリの保存が加わる。sanity3は3動画で、validationの18動画の推論が約109秒であることから、1回あたり数十秒程度と見込む。27 run×3回＝81回で、1時間程度と見込む。25%の予備（約57時間）の中に収まる規模である。実測は段階IIで取る。
- **bestの更新：** 新しいbestのepochで評価を保存し、古いbestを整理する。保存の時間は段階Iの「保存」約2.8秒に含まれる種類のもので、小さい。
- **runの確定処理（epoch 20の後）：** 記録の照合だけで、小さいと見込む。
- **起動：** 段階IIは9回のresume、段階IIIとIVは18回の新しい開始で、どれも数十秒程度である。
- **幾何診断：** 事後の集計（S19-11）の費用であり、学習の予算には含めない（S6-5 §4.3）。
- **時間の変動：** epochごとの時間は、後半のepochでも同じとは限らない（S6-5 §4.2）。各runの進み具合に合わせて、残りの見積りを更新する。

**disk：**
- 1 runの20 epoch分は、epoch 1後の実測（約46 MB）と、学習の入口が見積もった残りの必要量（389〜409 MB）の合計で、約0.445 GBになる。
- 入口の見積りの内訳は、checkpoint×19、metrics、固定epochの評価（sanity3の比率で補正）、仮のbestの予備、一時的なcheckpointである。
- 全27 runで約12.0 GB、25%の予備を加えて約15.0 GBになる。空き約4.76 TBに対して十分である。

**RAMとGPU：** 余裕は十分で、段階IIでも同じ処理になる見込みである。

### 283.5 段階IIに向けて判断が必要なこと（提案）

1. **段階Iの受入：** 9 runのepoch 1を、正式runの第1 epochとして受け入れるか。
2. **全体の予算：** 残り531 epochの予算を「287.4時間（25%の予備込み）」として固定してよいか。**これにはユーザーの了承が要る**（S5-3）。
3. **段階IIの実行の単位とrunごとの上限：** 段階II（9 runをepoch 20までresume、1 runを終えてから次へ）を次の承認の単位とする。runごとの上限は、各条件のt_aの最大（1575秒）×19 epoch×1.25＝約10.4時間に基づき、**10.5時間（37,800秒）**とする案である。段階II全体の上限の合計は94.5時間で、見込みは74時間である。
4. **段階IIの外側の手順：** 現在の外側の手順は`phase1`だけである。段階IIのために`phase2`のmodeを実装し、合成検査を経て提出する必要がある。照合する項目は次のとおり。
   - resumeのattemptが1回であること
   - epoch 1〜20のmanifestの連鎖
   - 確認Bのfingerprintが一致すること
   - 固定epoch（5、10、20）の評価
   - pointersと、bestの整理の記録
   - runの確定処理（`run_complete`、aux best）
   - 資源と時間
   - 性能値は共有しない
5. **段階IIIとIV：** 段階IIの実測で見積りを更新してから、別に承認を受ける。

### 283.6 管理側への依頼

1. 段階Iの結果を受け入れるかを判断してほしい（§283.1〜283.3）。
2. §283.4の予算の材料と、§283.5の1〜5について判断してほしい。全体の予算とrunごとの上限は、判断の後にユーザーの了承を得る。
3. 段階IIの外側の手順の実装に進んでよいかを判断してほしい。

S19-9の受入、段階II以降の実行は、未承認である。性能値を使った条件の選別はしない。既存の留保とinternal_testの封印を維持する。

## 284. 管理回答：段階Iの結果監査・受入と段階IIへの判断（2026-11-10 JST）

### 284.1 段階Iの受入と根拠

**段階Iの9条件・seed 42・各epoch 1を、正式runの第1 epochとして受け入れる。** 既存runを保持し、以後は承認されたresumeで継続する。S19-9全体の完了やcontext機構の性能改善を認定するものではない。

［共有記録］§282〜283、commitログ、実行ログ全文、共有session `20261110T050843Z_phase1`を確認した。ログ2本のhashは§283.1と一致し、session49ファイルを再hashして全件が実行ログの値と一致した。共有ファイルに書込み権限がないことも確認した。実行ログは固定順序9条件それぞれexit 0・残存process 0・phase1_run ok、開始と終了のgate通過、最終exit 0を記録している。両gateのHEADは`b27b96fc21a852f15f58a40951d15a199cc21b25`で一致し、clean、固定sourceと承認pins、既存V1/V2/V3/E4/A-CMPとの照合が通っている。

9件の共有抽出JSONでepoch 1、seed 42、a001のみ、停止記録0、resource_stops空、同一実行HEAD、E4の固定recordを確認した。これは承認済み抽出・checkerと共有記録に基づく受入であり、本監査がprivateのcheckpointを直接読み、内部状態を再検証したという意味ではない。学習・GPU・private読取りは本監査では行っていない。

約3時間54分での完了、epoch約1551〜1575秒、GPU peak reserved約6.68〜6.96 GiBは報告と整合する。RAM値はepoch境界の観測、GPU/RSS peakは記録元の範囲、外側samplerは60秒間隔という限界を維持する。最初の3条件の時間差や確認Aの速さについて、原因が確定したとは扱わない。

### 284.2 §283.5の判断1〜5への回答

| 項目 | 回答 |
| --- | --- |
| 1. 段階I受入 | 承認。正式9 runのepoch 1を保持し、初期化し直さない |
| 2. 全体予算 | 残り531epochの基礎外挿229.9189時間、25%込み287.3986時間の計算を確認。**287.4時間はユーザーに提示する暫定予算案として採用**し、実測済みの保証値・自動実行承認とはしない。下記の未観測費用と集計範囲を明示して了承を得る |
| 3. 段階IIの単位・上限 | seed 42の9 runを固定順序で1 runずつepoch 2〜20へresumeする単位を採用。各launcher10.5時間（37,800秒）、9件上限合計94.5時間を提案として採用し、ユーザー了承を要する。TERM後60秒でKILL、gate・回収・抽出等は別とする。学習実行自体はまだ承認しない |
| 4. 段階II外側手順 | **設計・実装・合成検査準備への着手を承認。** 予算回答を待たず進めてよい。固定Stage5・pins・候補一覧を変更せず、外側のphase2と抽出・checker・合成検査を提出する。正式runへの試行やresume実行は含めない |
| 5. 段階III・IV | 段階IIの実測と予算残量を更新してから別途承認。seedや条件を性能値で選別しない |

### 284.3 予算記述の補足・修正

基礎外挿は段階II **74.0417時間**、段階III・IV **155.8772時間**である。段階IIの25%込みは約92.55時間で、各run上限を10.5時間へ丸めた合計94.5時間とは別の数値である。**94.5時間と段階III・IVの194.85時間をそのまま足すと約289.35時間になり、全体案287.4時間とは一致しない。** 個別timeoutの合計、見積り、全体の承認予算を区別し、全体枠を採用した場合は実消費を差し引いて後続の承認可能量を更新する。超過が見込まれた時点で次のrunを始めず、再判断する設計とする。

§283.4の未観測費用は、仮定としては利用できるが「25%内に収まることを確認済み」とはしない。sanity3の費用は動画数3/18だけではwindow数・点数・I/O差を反映しない。固定epoch 5で実測を取得し、10・20でも残り見積りを更新できる計画を外側手順に記す。epoch 20後の`_finalize`は、manifest・ファイルの照合に加え、`read_completed_run`によるcheckpoint読込み・epoch整合確認、pointer・aux best処理を含む。「記録の照合だけで小さい」は未実測の仮定に修正し、launcher時間には含める。

disk計算は27 runで約12.013 GB、25%込み約15.016 GBとなり、§283.4と整合する。ただし入口の見積りはcheckpoint・metrics・固定評価・仮best・一時checkpointを中心とする。privateログ、共有検証出力、事後診断等を含むプロジェクト全体の確定容量とは呼ばない。現時点の空き約4.76 TBから直ちに容量不足は認めないが、外側の空き容量確認と残り必要量の更新を維持する。事後の幾何診断は学習予算から分離して明示する。

### 284.4 phase2の提出条件

開始前に、今回の段階Iの固定session・9件の抽出hashと各runのepoch 1 manifest/checkpoint hashを基準として引き継ぎ、別runやepoch 1の作り直しを拒否する。phase1のgate・情報境界・資源不足時の逐次停止を維持する。

正常終了ではa001の段階Iに加え、a002のresumeが1回、epoch 2開始から20完了まで連続していることを照合する。確認Bと過去記録の結び付け、identity、manifest連鎖、固定epoch 5/10/20の評価、latest/best、正規のprune履歴、aux best、run_completeとattempt_endを確認する。prune済みの仮bestを単なるファイル欠落として拒否しない一方、無記録の欠落は通さない。AP/loss等は実機private側で整合確認し、共有は固定結果・hash・時間・資源等に限定する。

各run10.5時間のtimeout、最終epochでもresource_stopsがあれば後続停止、予算超過見込みでの保留、途中停止後の無断再実行禁止を合成検査へ含める。停止時は完了epochを保持し、自動のrestartやepoch途中resumeを行わない。外側実装・合成結果・具体コマンドを監査した後に学習実行を判断する。

### 284.5 必要なユーザー判断

**残り531epochの暫定予算287.4時間（約12日相当の実行時間）と、次の段階IIの各run上限10.5時間・合計94.5時間について了承をお願いする。** 全体案は段階IIの実測で更新し、増額が必要なら再度判断を求める。前後のgate・回収・抽出、事後の幾何診断は別枠であり、約12日を暦上の完了期限とはしない。

了承が得られるまで学習実行は保留するが、phase2の外側手順の実装は進めてよい。了承後もコード・合成結果監査と実行承認を経る。実装チャットは本回答を管理書・計画に同期する。既存留保とinternal_test封印を維持する。

### 284.6 ユーザー回答：段階IIの時間予算了承（2026-11-10 JST）

ユーザーから「段階II（171 epoch）の実行時間を承認します：seed変更によるそれ以降の360 epochについては、段階IIの完了時点で判断するものとします」と回答を得た。§284.2・§284.5の予算判断は、以下のとおり確定する。

- **段階IIの時間予算を了承済みとする。** 対象はseed 42の既存9 runを各epoch 2〜20へresumeする171epoch。各launcher最大10.5時間（37,800秒）、9 runの上限合計94.5時間、TERM後60秒でKILLとし、gate・回収・抽出等の前後処理と事後診断は別枠とする。同じ時間予算について再了承を求めない。
- **段階III・IVの360epoch（seed 100/200）の予算と実行は未承認。** 段階IIの完了時点で実測・資源使用量・残り費用を更新し、ユーザー判断を受ける。残り531epochの287.4時間は参考の暫定見積りとして保持するが、全体の承認済み枠や後続360epochを実行できる根拠にはしない。
- phase2の外側実装・合成検査準備は引き続き進めてよい。**本回答は時間予算の了承であり、未監査のphase2による学習開始の承認ではない。** コード、合成結果、具体的な実行手順を提出し、監査後に開始を承認する。段階IIからIIIへ自動移行しない。

実装チャットは管理書・計画・予算gateの記述をこの段階別判断へ同期する。段階IIで上限超過が見込まれた場合や途中停止後の再実行は別途判断し、既存runの保持、性能値による条件選別の禁止、internal_test封印を維持する。

## 285. §284の同期、段階IIの外側の手順（phase2）の実装、合成検査の手順（2026-11-10 JST）

§284を受け、管理書を版192に同期した。記録した判断は次のとおりである。
- 段階Iの受入
- 段階IIの時間予算へのユーザーの了承（各run最大10.5時間、合計94.5時間、TERMの後60秒でKILL、前後の処理は別）
- 段階IIIとIV（360 epoch）は、段階IIが完了した時点で判断すること
- 287.4時間は参考の見積りにとどめ、承認済みの枠とは扱わないこと
- §284.3の補足：見積り、timeoutの合計、承認した予算を区別すること。sanity3、`_finalize`、diskについての留保

本節では、phase2の外側の手順を提出する。**合成検査は、実機でまだ実行していない。** 開発コンテナでは`py_compile`と`bash -n`だけを確かめた。

段階Iで監査を受けた5つのファイル（run.sh、extract、check、2つのテスト）は変えていない。phase2は別のファイルにし、段階Iのextractと照合の関数を、pathから読み込んで再利用する。Stage5、pins、候補一覧、S19-8のファイルも変えていない。

### 285.1 新しいファイル（すべて`Stage5/`の外）

| ファイル | SHA-256 | 役割 |
| --- | --- | --- |
| `stage5_s5_19_s19_9_phase2_run.sh` | `623b8101c2f7d317b1fb952e9794bd7a956a4afe8e121242fae04c5ced7d9c4d` | 段階IIの外側の手順（`phase2 --approved <digest>`だけ） |
| `stage5_s5_19_s19_9_phase2_extract.py` | `abefc0937777a65ab167472590c47b9535bda3dd699ef6a48210a0b27c31480f` | 20 epochのprivateの記録を確かめ、許可した項目だけを出す |
| `stage5_s5_19_s19_9_phase2_check.py` | `7ad1a1e3f54f3353ab643a32b4ae47a8f82988d43b76404cfb5fe599ff6e6ecc` | 照合：`phase1_baseline`、`untouched`、`budget`、`phase2_run` |
| `stage5_s5_19_s19_9_phase2_check_test.py` | `a0e57faff3500067cc7a43411195fbb0361aee624cbf0f180888b1ef66770c87` | extractと照合の合成検査（78件） |
| `stage5_s5_19_s19_9_phase2_run_test.sh` | `1125fbe755c91722b82aea1561ffa76e6dc9015a16ea7212c9c09b5d4bf7be00` | `phase2_run.sh`そのものの合成検査（41件） |

再利用するもの（変えていない）：段階Iのextract `5fb707a6…8d65`、check `773319a1…16a5`、S19-8のcheck、lib、e4_record。

### 285.2 `phase2_run.sh`

段階Iの`run.sh`の構造（gate、情報の境界、逐次の停止、終了時の処理）をそのまま使う。違いは次のとおりである。

- **固定の値：**
  - 各runの上限は37,800秒（10.5時間）、予算は340,200秒（94.5時間）。
  - 最初の見込みは29,925秒。段階Iのepochの最大1575秒×19である。
  - 段階Iのsessionは`20261110T050843Z_phase1`。
  - いずれも通常の代入で、変える経路はない。
- **gate：** 段階Iと同じ項目に、`phase1_baseline`（受入済みの段階Iのsessionと、9件の取出し結果のhash）を加えた。
- **RUN_ROOT：** 段階Iの9 runのディレクトリだけがあること。余分なものや欠けたものがあれば止まる。何も削除しない。
- **各run（`s8_in_order`、止まったら次を始めない）：**
  1. **開始前：**
     - runのディレクトリがあること。
     - **段階Iのextractで読み直した結果が、受入済みの取出し結果とバイト単位で一致すること（`untouched`）。** 別のrunや、作り直したepoch 1を拒否する（§284.4）。
     - **予算の見込み（`budget`）：** すでに使った時間＋残りのrun数×見込み（ここまでのrunの最大の時間。最初は29,925秒）が、340,200秒以下であること。超える見込みなら、そのrunを始めずに保留する（§284.4）。
     - disk、RAM、GPU。
  2. **実行：** 固定launcherを、`MODE=resume`、`STOP_AFTER_EPOCH=20`で起動する。上限は37,800秒。出力はprivateのログに書く。
  3. **照合：** phase2のextractと`phase2_run`（§285.3）。
  4. **終了後：** diskとRAM。launcherの時間を、使った時間と見込みに反映する。
- **終わった後：** 終了gateを確かめる。段階IIIへは自動では移らない。

### 285.3 phase2のextractと照合（§284.4）

**extract（private側。段階Iの読み方の規則を再利用し、出す値をすべて先に検査し、runの外は読まない）：**
- **ledger：** ちょうど次の順序の25件であること。
  - a001の段階Iの3件
  - a002の開始（`resume`、`next_epoch` 2、`stop_after_epoch` 20、`resumed_from_epoch` 1、`changed_settings`は空、identityのhashは`run.json`と一致）
  - `epoch_complete`のepoch 2〜20
  - `run_complete`（`repaired_pointers`は空）
  - `attempt_end`（`completed`、20）
- **manifestの1〜20：**
  - ledgerが名指ししたものであること。
  - 前のmanifestのhashで連鎖していること。
  - identityとattemptが正しいこと。
  - 恒久のファイルが、hashとサイズのとおりにあること。
  - 固定epoch（5、10、20）では、評価が恒久のファイルとして載り、整理の対象のファイルがないこと。
  - 固定epoch以外では、best更新のときだけ整理の対象の評価があること。
  - 載っている名前は、相対pathでrunの中にあること。
- **bestと整理（APはprivate側で読むだけ）：**
  - `best_update`が、APの並び（有限で、厳密に大きいとき）と一致すること。
  - 整理の記録は、より後の、より良いbestが同じファイルを置き換えたものであること（`run_state.verify_run`と同じ規則）。
  - 現在のbestは整理されていないこと。
  - 記録なしで欠けたファイルがないこと。
  - 整理済みの評価ディレクトリが残っていないこと。
  - latestはepoch 20、bestは最後の更新を指すこと。
  - `aux_best.json`は、Policy 6.3の選び方（最大、同点なら早いepoch）と一致し、`run_complete`が名指ししたファイルであること。
  - epochディレクトリは1〜20だけで、停止の記録がないこと。
- **出すもの：**
  - 完了状態、attempt
  - epochごとの秒数、資源、`resource_stops`、diskの必要量、checkpointのサイズ、manifestとcheckpointのhash、固定epochかどうか
  - a001とa002の起動の秒数、確認A、git
  - 確定処理（`_finalize`）の秒数、attemptの秒数、aux status、aux_bestのhash、runのサイズ
- **出さないもの：** AP、loss、best epoch、どのepochでbestが更新されたか、整理された数、path、identity。

**`phase2_run`（共有側）：**
- キーの集合が厳密であること。
- a001とa002の2回で、a002が完了していること。
- **a001の確認A、git、起動、epoch 1のmanifest・checkpoint・サイズ・秒数・資源が、受入済みの段階Iの取出し結果と一致すること。**
- a002は、E4の固定のrecordとfingerprint、承認pins、実行時のHEADで、cleanであること。
- 20 epochの並び、attempt、固定epochのflagが正しいこと。
- **全epochで`resource_stops`が空で、資源の10項目がすべて記録されていること**（最後のepochで資源不足が記録されても、exit 0になるため）。
- 秒数が上限以内で、epochの合計がattemptの時間を超えないこと。
- aux statusが`selected`であること。
- pathのような値がないこと。
- **結果として出すもの：** 固定epochのvalidationの秒数（sanity3の費用の実測）、確定処理の秒数、GPU peakの最大。§284.3の、sanity3と`_finalize`の実測に使う。

**checkpointについての記載：** 照合は、ファイルのhashとmanifestのepochの結び付けまでである。checkpointの中身をdeserializeして確かめたものではない。学習の入口は、resumeと確定処理（`read_completed_run`）でcheckpointを読み込み、epochの整合を確かめている。外側はその結果（`run_complete`）を記録で確かめる。

### 285.4 合成検査

**check test（78件）：**
- **合成のrun：** 学習の入口と同じ書き方で作る。段階Iの後のrunと、20 epochまでresumeした後のrun（manifestの連鎖、固定epochの評価、仮bestの評価の整理と記録、pointers、aux best、ledger）である。
- **段階Iの基準のhash：** 照合スクリプトに本物の値が固定されている。合成の照合では、テストの中で読み込んだモジュールの定数だけを差し替える（本番に差し替えの経路はない）。
- **正常（6件）：** 完了、性能値・best epoch・pathを出さないこと、照合が通ること、固定epochのvalidationの秒数の報告、固定epochがaux bestになる場合、同点。
- **extractが止まる（22件×2）：**
  - ledger：run_completeとendの逆順、epochの重複、a002がresumeでない、resumed_fromが0、changed_settings、別のactive hash、ポインタの修復、epochが小数、new_bestの不一致、資源にpath
  - manifest：連鎖の破れ、ledgerと違うmanifest、checkpointの改変、固定epochの評価の欠落、現在のbestの評価の欠落、後の低いAPによる整理の記録、記録のない整理
  - aux：方針どおりでないaux、名指しと違うaux
  - その他：bestのpointer、`incomplete`のディレクトリ、外を指すsymlink
- **extractは読めるがphase2_runが拒否する（3件×2）：** **epoch 20の`resource_stops`**、資源による保留（`held_for_resources`）、3回目のattempt。
- **phase2_runの拒否（11件）：** 段階Iと違うepoch 1、段階Iと違うa001、a002の別のfingerprint・pins・HEAD、上限の超過、auxが`undetermined`、性能値の追加（2種）、固定epochのflagの誤り、資源の欠落。
- **その他：** 別の段階Iのsession（1件）、`untouched`（同じrun、変わったrun、差し替えた基準。3件）、`budget`（5件。境界ちょうど、1秒の超過、遅いrunでの保留）。
- **本物の記録：** 本物の段階Iのsessionで`phase1_baseline`が通ること、改変した複製を拒否すること（2件）。

**run test（41件）：** 段階Iのrun testと同じ方式で、複製の6行を差し替える（上限は3秒）。
- 複製の確認（7件）、引数の拒否（7件）
- **9件が通る場合（13件）：**
  - 固定の順序で、`MODE=resume`、`STOP_AFTER_EPOCH=20`で起動する。launcherの環境はJ-1と、runの値だけである。
  - 両方のgateに段階Iのsessionが含まれる。
  - runごとの照合（extract 9、untouched 9、budget 9、extract2 9、phase2_run 9、GPU 9、resources 18）がある。
  - **budgetは最初が`--used 0 --remaining-runs 9 --estimate 29925 --budget 340200`、最後が`--remaining-runs 1`である。**
  - 渡す値が正しい。共有側にprivateのpathがない。launcherの出力はprivate側にある。読取り専用である。
- **止まる場合：**
  - RUN_ROOTに余分なrunがある場合と、runが欠けた場合（どちらも何も始めず、何も削除しない）
  - 開始gateと終了gateの段階Iのsession
  - 2つ目が段階Iと違う場合（`not_the_accepted_phase1_run`）
  - **3つ目の前の予算の見込み（`budget_projection_exceeded`で保留）**
  - 最初のlauncherのexit 1、4つ目の照合
  - 上限（process群が残らない）
  - dfの失敗（固定のメッセージで、privateのpathを出さない）
- 本番の値の確認、後始末

**既知の限界：** 本物の学習、本物の入口の記録の形、checkpointの中身は、合成で再現したものしか確かめていない。形が合わなければ、extractの固定コードで止まり、記録を残して報告する。

### 285.5 合成検査のコマンド（commitの後）

```bash
cd /mnt/data/3d_projects/models/Stage5
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
D=../docs/stage5/s5-19
C=../.tmp/log_$(date +%y%m%d)_s285_check_test.log
R=../.tmp/log_$(date +%y%m%d)_s285_run_test.log
if [ -e "${C}" ] || [ -e "${R}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not run"
elif ! printf '%s\n' \
  "623b8101c2f7d317b1fb952e9794bd7a956a4afe8e121242fae04c5ced7d9c4d  ${D}/stage5_s5_19_s19_9_phase2_run.sh" \
  "abefc0937777a65ab167472590c47b9535bda3dd699ef6a48210a0b27c31480f  ${D}/stage5_s5_19_s19_9_phase2_extract.py" \
  "7ad1a1e3f54f3353ab643a32b4ae47a8f82988d43b76404cfb5fe599ff6e6ecc  ${D}/stage5_s5_19_s19_9_phase2_check.py" \
  "a0e57faff3500067cc7a43411195fbb0361aee624cbf0f180888b1ef66770c87  ${D}/stage5_s5_19_s19_9_phase2_check_test.py" \
  "1125fbe755c91722b82aea1561ffa76e6dc9015a16ea7212c9c09b5d4bf7be00  ${D}/stage5_s5_19_s19_9_phase2_run_test.sh" \
  "5fb707a6af683f31d7d1044db8eb28a52a5d19aff397afe6e4a7c789c9ab8d65  ${D}/stage5_s5_19_s19_9_extract.py" \
  "773319a13777d58cb34295e58db5b9559cf1305fd5ddfbca10a2a50c591816a5  ${D}/stage5_s5_19_s19_9_check.py" \
  "5da029cb3a2fc9ecaaa166f6fd0388273eb7f508c9f438209685744d8f3a0848  ${D}/stage5_s5_19_s19_8_check.py" \
  "e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577  ${D}/stage5_s5_19_s19_8_lib.sh" \
  | sha256sum -c --quiet; then echo "files differ; not run"
else
  "${PY}" -I ${D}/stage5_s5_19_s19_9_phase2_check_test.py > "${C}" 2>&1; echo "exit=$?" >> "${C}"; tail -n 2 "${C}"
  bash ${D}/stage5_s5_19_s19_9_phase2_run_test.sh > "${R}" 2>&1; echo "exit=$?" >> "${R}"; tail -n 2 "${R}"
  echo "== tree after the tests (expected: clean)"; git status --porcelain --untracked-files=all; echo "(end)"
fi
```

**期待する結果：**
- check test：`{"cases": 78, "failed": 0, …}`と`exit=0`
- run test：`run_test: 41 passed, 0 failed`と`exit=0`
- 作業ツリーはclean

check testは`Stage5/`から実行する（受入済みの段階Iのsessionを読むため）。private、GPU、実データは使わない。正式のRUN_ROOTには触れない。

### 285.6 次の作業

合成検査の結果を照合して報告し、段階IIの実行手順（`stage5_s5_19_s19_9_phase2_run.sh phase2 --approved 7cfaf437…4690`）を提出する。そのうえで、コードの監査と、段階IIの実行承認をお願いする。

段階IIの学習の開始は未承認である。段階IIIとIVは、段階IIの完了の後に判断する。既存の留保とinternal_testの封印を維持する。

## 286. phase2の合成検査の結果（2件の失敗）と修正（2026-11-10 JST）

§285.5を実機で実行した。**run testは41件すべて通った（exit 0）。check testは78件のうち2件が失敗した（exit 1）。** 原因を特定し、照合スクリプトとcheck testを直した。check testの再実行をお願いする。

### 286.1 ログ

| ログ | SHA-256 | 内容 |
| --- | --- | --- |
| `.tmp/log_261110_s285_commit.log` | `0dbc2bda9a236b79017d2f4ec00228248cff091bce093a3f0a1ab6b845bff1cb` | commit `1bc32ea1a71c25ffc7ddb564ec192d8ad6f34e36`（親`12a5110`）。8ファイル、hashはOK、clean、exit 0 |
| `.tmp/log_261110_s285_check_test.log` | `9808b8e5e9e3e983046211976d1129ff35b5901db7e7b473f3851b52ff9c877a` | 76件pass、2件FAIL、`{"cases": 78, "failed": 2}`、exit 1 |
| `.tmp/log_261110_s285_run_test.log` | `5f27ffc40fb0bbad9a18696cae55b3c744110c2905a7424fbb66a3db0b3fc50c` | `run_test: 41 passed, 0 failed`、exit 0 |

### 286.2 原因と修正

1. **`phase2_run:a_resource_missing`（照合スクリプトの不具合）：**
   - **症状：** 資源の値がNoneの記録で、`resources_not_all_recorded`を記録した後、結果の要約を作る`max()`がNoneで型エラーになった。そのため、照合は`exception:TypeError`で終わった。拒否はされていた（okにはならなかった）が、固定の理由が出なかった。
   - **修正：** 結果の要約（秒数の範囲、固定epochのvalidationの秒数、GPU peakの最大など）は、すべての検査を通った記録からだけ作る。問題があれば、固定の理由だけを返す。
   - **追加したcase：** 同じ種類の不正値で落ちないことを確かめるため、秒数が文字列の場合（`epoch_8:seconds`）を1件加えた。
2. **`untouched:the_same_phase1_run`（テストの不具合）：**
   - **症状：** 段階Iのextractの出力は`run_dir_bytes`を含み、その中の`run.json`には出力先のpath（root）が書かれている。テストは、比べる2つのrunを名前の長さが違うroot（`phase1_root`と`again`）に作ったため、`run.json`のサイズが違い、出力が一致しなかった。
   - **本番への影響：** 本番の`untouched`は、同じ正式のRUN_ROOTを読み直して比べるので、この差は生じない。
   - **修正：** テストで、同じ長さの名前のroot（`phase1_rooX`）に作るようにした。変わった場合と、差し替えた基準の拒否のcaseは、そのまま残している。

### 286.3 変更したファイル

| ファイル | SHA-256（前） |
| --- | --- |
| `stage5_s5_19_s19_9_phase2_check.py` | `11b5f293af4fe58fc12c82dbde5b3af0649f0a9c4d5903d9c1a41d97c69d1859`（`7ad1a1e3…6ecc`） |
| `stage5_s5_19_s19_9_phase2_check_test.py` | `00dc3af221b4e28f171a1cdc03cb8fba69951f892ec0cacc8dd77791025927c1`（`a0e57faf…0c87`）、79件 |

`phase2_run.sh`、`phase2_extract.py`、`phase2_run_test.sh`は変えていない。run testは、照合スクリプトの判定を偽のinterpreterで置き換えているので、照合スクリプトの変更の影響を受けない。41件の合格はそのまま有効である。

### 286.4 check testの再実行のコマンド（commitの後）

```bash
cd /mnt/data/3d_projects/models/Stage5
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
D=../docs/stage5/s5-19
C=../.tmp/log_$(date +%y%m%d)_s286_check_test.log
if [ -e "${C}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not run"
elif ! printf '%s\n' \
  "abefc0937777a65ab167472590c47b9535bda3dd699ef6a48210a0b27c31480f  ${D}/stage5_s5_19_s19_9_phase2_extract.py" \
  "11b5f293af4fe58fc12c82dbde5b3af0649f0a9c4d5903d9c1a41d97c69d1859  ${D}/stage5_s5_19_s19_9_phase2_check.py" \
  "00dc3af221b4e28f171a1cdc03cb8fba69951f892ec0cacc8dd77791025927c1  ${D}/stage5_s5_19_s19_9_phase2_check_test.py" \
  "5fb707a6af683f31d7d1044db8eb28a52a5d19aff397afe6e4a7c789c9ab8d65  ${D}/stage5_s5_19_s19_9_extract.py" \
  "773319a13777d58cb34295e58db5b9559cf1305fd5ddfbca10a2a50c591816a5  ${D}/stage5_s5_19_s19_9_check.py" \
  | sha256sum -c --quiet; then echo "files differ; not run"
else
  "${PY}" -I ${D}/stage5_s5_19_s19_9_phase2_check_test.py > "${C}" 2>&1; echo "exit=$?" >> "${C}"; tail -n 2 "${C}"
  echo "== tree after the test (expected: clean)"; git status --porcelain --untracked-files=all; echo "(end)"
fi
```

**期待する結果：** `{"cases": 79, "failed": 0, …}`と`exit=0`、作業ツリーはclean。

段階IIの学習の開始は未承認である。既存の留保とinternal_testの封印を維持する。

## 287. phase2の合成検査の結果（すべて通過）、段階IIの実行手順、監査と実行承認の依頼（2026-11-10 JST）

§286.4を実機で実行した。**check testは79件すべて通った（exit 0）。** §285のrun test 41件と合わせ、phase2の合成検査はすべて通過した。本チャットはログ2本を全文で照合した。

| ログ | SHA-256 | 内容 |
| --- | --- | --- |
| `.tmp/log_261110_s286_commit.log` | `9208d3db7ad8cfc3f37a8db3b3c23adab739f38927f56b95fa2a4f330a12bcde` | commit `f51af4507b5b69152901954f71a10c2b6c808b31`（親`1bc32ea`）。4ファイル、hashはOK、clean、exit 0 |
| `.tmp/log_261110_s286_check_test.log` | `496776bb00813584dbd739d171d2b9c0b363fd561184bd9d88580dc1fded81f0` | `"pass": true`が79行。`{"cases": 79, "failed": 0}`、exit 0 |

**確認したこと：**
- §286で失敗した2件（`phase2_run:a_resource_missing`、`untouched:the_same_phase1_run`）と、追加した`phase2_run:seconds_a_string`が通った。
- 本物の段階Iのsessionの`phase1_baseline`と、改変した複製の拒否も通った。

テストの後の作業ツリーは、本チャットが現在のHEAD `f51af45`で、cleanであることを確かめた。

### 287.1 段階IIの実行手順（承認されたら実行）

**前提：**
- 管理側の承認を同期し、文書をcommitしてから実行する。作業ツリーがcleanであること。
- RUN_ROOTには、段階Iの9 runだけがあること（スクリプトが確かめる）。
- 実行中は、文書の編集、commit、入力の更新、ほかのGPUの仕事を並行させない。
- 切れない端末（tmuxなど）で実行する。privateの生ログは共有しない。
- **時間（§284.6で了承済み）：** 各runの上限は10.5時間（37,800秒）、9 runの合計は94.5時間。TERMの後60秒でKILLする。gate、回収、取出しは別にかかる。
  - 段階Iの実測からの見込みは、1 runが約8.2時間、全体が約74時間（約3.1日）である。
  - 予算を超える見込みになったら、次のrunを始めずに保留する。
- 実行は1回だけで、自動の再実行、restart、epochの途中からのresume、削除はしない。段階IIIへは自動では移らない。

```bash
cd /mnt/data/3d_projects/models/Stage5
D=../docs/stage5/s5-19
L=../.tmp/log_$(date +%y%m%d)_s287_phase2.log
if [ -e "${L}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not started"
elif ! printf '%s\n' \
  "623b8101c2f7d317b1fb952e9794bd7a956a4afe8e121242fae04c5ced7d9c4d  ${D}/stage5_s5_19_s19_9_phase2_run.sh" \
  "abefc0937777a65ab167472590c47b9535bda3dd699ef6a48210a0b27c31480f  ${D}/stage5_s5_19_s19_9_phase2_extract.py" \
  "11b5f293af4fe58fc12c82dbde5b3af0649f0a9c4d5903d9c1a41d97c69d1859  ${D}/stage5_s5_19_s19_9_phase2_check.py" \
  "5fb707a6af683f31d7d1044db8eb28a52a5d19aff397afe6e4a7c789c9ab8d65  ${D}/stage5_s5_19_s19_9_extract.py" \
  "773319a13777d58cb34295e58db5b9559cf1305fd5ddfbca10a2a50c591816a5  ${D}/stage5_s5_19_s19_9_check.py" \
  "5da029cb3a2fc9ecaaa166f6fd0388273eb7f508c9f438209685744d8f3a0848  ${D}/stage5_s5_19_s19_8_check.py" \
  "e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577  ${D}/stage5_s5_19_s19_8_lib.sh" \
  "145ef6a7021befff885af6cf291f104ac5fc01acac928a10c161bb8e83941fd0  ${D}/stage5_s5_19_s19_8_e4_record.py" \
  "811e0a4e6f32f3ce2a4295d65cce9b6f66062a6e3c6c5df39d52b29b029e9e6d  ${D}/stage5_s5_19_s19_7_lib.sh" \
  "c93a29223bec59a072c3003c55c1380c595ee1d7a8e6fdac06e41502203f5791  ${D}/stage5_s5_19_s19_6_check.py" \
  "b85c09cd761165acb9efb6e87f7318d46a0ea99f53423a8a44c71eb494674b3d  ${D}/stage5_s5_19_s19_7_check.py" \
  | sha256sum -c --quiet; then echo "outer tools differ; not started"
else
  bash ${D}/stage5_s5_19_s19_9_phase2_run.sh phase2 --approved 7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690 > "${L}" 2>&1
  echo "exit=$?" >> "${L}"; tail -n 5 "${L}"
fi
```

**期待する結果：** ログに`== S19-9 phase2: every run, its check and both gates passed`の行があり、最後の行が`exit=0`である。9 runの`phase2_run`の照合結果（attemptと確定処理の秒数、固定epochのvalidationの秒数、GPU peak、runのサイズ）がログに出る。性能値とprivateのpathは出ない。

**止まった場合：**
- 完了したrunと、止まったrunの記録を保持する。
- 自動の再実行、restart、無断のresume、削除はしない。
- 共有のログとsessionを提出し、原因を確かめたうえで、再実行は別に判断を受ける。

**提出してほしいもの：** ログのpath。本チャットが、ログ全文、session、9 runの取出しの結果を照合する。あわせて、段階IIIとIVの判断の材料をまとめる。材料は、条件ごとの時間、固定epochと確定処理の実測費用、残り360 epochの見積り、diskとRAMである（§284.6）。

### 287.2 管理側への依頼

1. §285と§286のコード、§285〜287の合成検査の結果を監査してほしい。
2. §287.1の手順による段階IIの1回の実行を承認するかを判断してほしい。時間予算は§284.6で了承済みである。

段階IIの学習の開始は未承認である。段階IIIとIVは、段階IIが完了した時点で判断する。既存の留保とinternal_testの封印を維持する。

## 288. 管理回答：S285〜287と段階II実行コードの監査（2026-11-10 JST）

### 288.1 結論と確認範囲

**段階IIの実行承認は保留する。** §287の合成検査成功は確認したが、以下P2-R1・P2-R2を修正し、合成再検査と再監査を経て実行可否を判断する。段階Iの受入と段階IIの時間予算了承は維持する。

［コード・記録］§285〜287、phase2のrun・extract・check・合成検査コード、再利用する実行lib、固定学習入口と`run_state.py`・`evaluation_records.py`を照合した。§286〜287の提出ログのSHA-256は報告値と一致し、修正後check test79件成功・exit 0、run test41件成功・exit 0を確認した。§287.1の実行用11ツールのhashも現在値と一致し、Python構文・shell構文を確認した。合成テスト、学習、GPU処理、private入力読取りは本監査では実行していない。

段階Iの固定抽出hashとの開始前照合、a001からa002へのresume設定、manifest連鎖、epoch 1との連結、資源不足時の後続停止、固定順序・seed 42・epoch 20停止、段階IIIへ自動移行しない構造は確認できた。§286の修正は、拒否記録から要約を作らないことと、合成root名の長さによるサイズ差を除く対応として妥当である。ただし合成成功だけで以下の照合範囲が満たされたとはしない。

### 288.2 P2-R1：固定epochの評価成果物を契約に照らして確認する

**実行前に修正が必要。** `stage5_s5_19_s19_9_phase2_extract.py`の218〜224行付近では、固定epochで`retained_as == fixed_epoch`、prunableが空、permanentのいずれかの名前に`/evaluation/`があることを確認している。ファイルhash・サイズの照合は行うが、その評価が必要な内容を備えるかまでは確認していない。

具体的には、validation／train_sanityの両方を含むこと、label・epoch・checkpoint hashとの結び付け、必須成果物の集合を確認していない。現在の合成正常系も簡略化した評価ファイル1件で成立するため、固定epoch評価の契約不足を検出できない。§285.3の「固定epochの評価を確認」と、実際の保証範囲に差がある。

固定の`evaluation_records.py`が定義する評価契約を根拠として、実機private側で評価provenance・coverage・必須成果物・予測集合の整合を確認すること。固定epoch 5/10/20について、当該preset・seed・epoch・checkpoint hash、`validation+train_sanity`、評価labelと保存先を結び付ける。共有側には性能値や動画識別情報を出さず、固定の判定・failure code・必要なhashだけを出す。固定Stage5の変更は不要であり、外側の検証へ反映する。

合成正常系を実際の記録契約に合わせ、sanity欠落、validation欠落、別epoch／checkpointの評価、必須成果物の欠落を拒否するcaseを加える。manifestに列挙されたファイルのhashが正しいだけで成功しないことを確認する。これは現実の学習出力に欠落を発見したという指摘ではなく、phase2の受入検査の検出範囲に対する指摘である。

### 288.3 P2-R2：launcher時間と抽出・照合時間を分離する

**実行前に修正が必要。** `stage5_s5_19_s19_9_phase2_run.sh`の`phase2_stage`は、`s8_stage`の前後で`t0`・`t1`を取得し、その差を`USED_SECONDS`と`ESTIMATE_SECONDS`に加えて「launcher時間」としている。しかし`s8_stage`はlauncherの終了待ちに続いて`check_phase2`も呼ぶため、この差にはprivate記録の再hash・抽出・共有checkerの時間も含まれる。

§284.6で了承した94.5時間はlauncher上限の合計であり、抽出等の前後処理は別枠である。現実装は過少計上ではないが、予算gateが別枠の費用まで含めて後続を保留する可能性があり、記録の名称も実際の範囲と一致しない。

launcherの起動から終了・回収までの計測と、終了後の抽出・照合の計測を分け、予算gateのused・estimateは承認範囲に一致させること。既存のtimeout・TERM後60秒・残存process確認は維持し、既受入libを変更する必要があれば変更範囲を明示して監査へ提出する。合成ではlauncherを短く、照合を意図的に遅くしたcaseを設け、照合時間がlauncher予算に混ざらないことと、launcher時間の増加による予算保留が有効なことを確認する。

### 288.4 計測表記の補足

固定epochの`seconds.validation`には、固定学習入口上、validationに加えてsanity3の処理も含まれる。`fixed_epoch_validation_seconds`はその合算区間の実測であり、**sanity3単独の実測値ではない。** §285.3の説明と次回の予算集計でこの区別を明記すること。非固定epochとの差分で追加費用を見積もる場合も、処理時間の変動を含む推定として扱う。これだけのために固定学習コードを変更する必要はない。

### 288.5 次の依頼・ユーザー判断

実装チャットはP2-R1・P2-R2の修正、計測表記の補足、関連する合成検査を行い、更新hash・ログ・実行コマンドを提出する。本回答を管理書へ同期し、§287.1による正式resumeは再監査まで実行しない。

**追加のユーザー判断は不要。** 段階II171epochについて各run最大10.5時間・合計94.5時間の了承は維持し、同条件での再了承を求めない。残り360epochの予算・実行は段階II完了時に判断する。今回の保留はコード監査上の修正待ちであり、予算の撤回ではない。既存runの保持、性能値による条件選別の禁止、既存留保とinternal_test封印を維持する。

## 289. 管理依頼：2並列の事前検証計画を作成する（2026-11-10 JST）

### 289.1 ユーザー判断と目的

ユーザーから、段階Iの最大GPU使用量が9,000 MiBを超えなかったことを踏まえ、同一GPUで独立した学習プロセスを2〜3並列にして全体の経過時間を短縮する提案を受けた。管理側の「まず2並列の小規模な比較で成立性と時間短縮効果を確認し、効果と資源余裕があれば3並列を検討する」という推奨をユーザーが採用した。

**実装チャットには、正式runを変更しない2並列の事前検証計画の作成を依頼する。** tmuxは実行を保持する手段であり、比較対象は同一GPU上の独立した学習プロセスの同時実行である。メモリ容量に収まることだけで高速化を認定しない。各runの遅延を含めた同じ仕事量の全体完了時間で判断する。

### 289.2 今回進めてよい範囲

- §288のP2-R1・P2-R2修正と合成検査準備は継続する。評価成果物の照合とlauncher／後処理時間の分離は、並列化でも必要である。
- 並列検証の計画は、専用文書 `stage5_s5_19_s19_9_parallel_pilot_plan.md` として作成する。目的・範囲・計測項目・採否基準・停止条件・本題への復帰条件・予算案をまとめ、本報告書に判断依頼と要約を追記する。現行の管理書・索引にも対応を示す。
- 正式の9 run、epoch 1、manifest、checkpoint、ledger、pins、候補一覧、固定Stage5ソースを保持する。検証用の成果物は正式runとは別のprivate領域に置く計画とし、正式成績へ混ぜない。
- **今回採用したのは検証方針と計画作成である。GPU検証・private入力を用いた試行・正式resumeの実行開始はまだ承認しない。** 計画監査、検証コード・合成検査の監査、具体手順と時間予算の承認を経て実行する。

### 289.3 計画に含める内容

1. **逐次対2並列の公平な比較。** 同一の代表条件・seed・初期状態・入力範囲・仕事量を使い、逐次で2件を完了する時間と、同時に2件を完了する時間を比較する。代表条件は性能値ではなく、段階Iの時間・メモリ使用量と構造上の違いから選ぶ。単独条件の短い実測を2倍するだけでなく、起動・キャッシュ・計測揺らぎの扱いを明記する。
2. **評価と保存が重なる場合。** trainだけでなくvalidation、固定epochのsanity3、保存・終了処理が重なる場合を検証対象にする。短い検証でどこまで再現できるか、未検証の部分は何かを明記し、観測していない固定epoch処理を成立済みとしない。
3. **計測と採否基準。** 各launcher時間、全体経過時間、抽出・照合時間、GPUの総使用量とprocess別使用量、GPU利用率、CPU・RAM・I/O、失敗・timeoutを記録する。速度向上率、資源余裕、許容する数値差、再現性確認の方法を実行前に提案・固定する。学習の独立性と記録の整合性を確認し、性能向上やモデル選別の実験にはしない。既存の数値誤差・非決定性の留保を無視して完全一致を要求したり、結果を見て許容差を緩めたりしない。
4. **独立性と停止処理。** runごとの出力先、log、attempt、乱数状態、process groupを分離する。片方の失敗時にもう片方をどう扱うか、両方を止める場合の範囲、停止後の記録保持を先に定める。無関係なprocessを停止しない。停止・OOM・予算超過で並列数を自動変更して続行しない。
5. **GPU共有gate。** 現行の単独GPU使用確認を単純に外さず、検証が起動した2プロセスだけを許可する方式を提案する。開始前・実行中・終了後の確認、外部GPU作業との競合検出、後始末を含める。
6. **検証予算。** 逐次基準、2並列、必要な反復と評価処理を含む検証の回数・時間上限を提示する。3並列は今回の初回実行範囲に含めず、2並列で効果と余裕が確認できた場合に別途判断する。

### 289.4 本題へ戻る条件と調査の区切り

計画時に「2並列で所定の短縮効果があり、評価・保存を含む資源と記録の条件を満たせば採用候補」「効果が不足する、資源余裕が足りない、整合性を確認できない場合は逐次案へ戻る」という判断線を具体化する。判定不能の場合も追加検証の回数・時間の上限を先に定め、無期限の診断へ広げない。3並列の検討は本題復帰の必須条件にしない。

長期化が見込まれる場合、特に調査セクションが10を超える見込みなら、従来の運用方針どおり調査サブステップ・専用調査書・別実装チャットへ切り出し、本題へ戻る条件を再確認する。今回まず依頼するのは既存実装チャットでの計画作成である。

### 289.5 正式実行と予算の扱い

段階IIの逐次案に対する各run最大10.5時間・合計94.5時間の了承は撤回しない。ただし、並列化で全体経過時間が短縮しても各runは遅くなる可能性があるため、この枠を並列運用へそのまま転用しない。並列案を採用する場合は、runごとのtimeout、並列groupの時間、全体経過時間、launcher時間の合計、前後処理を区別し、実測に基づく実行手順と予算案を再提出する。

**段階IIの正式実行は、§288の修正と今回の並列案の採否判断が終わるまで保留する。** 逐次へ戻る場合も、修正済みコード・合成結果・具体手順の監査を経て開始する。seed 100/200の残り360epochは段階II完了時に判断する方針を維持する。既存留保、性能値による条件選別の禁止、internal_test封印も継続する。

## 290. §288・§289の同期、P2-R1・P2-R2の修正、2並列の事前検証の計画（2026-11-10 JST）

§288と§289を受け、管理書を版195に同期した。記録した判断は次のとおりである。
- 段階IIの実行承認の保留（予算の了承は維持）
- 2並列の事前検証の方針の採用
- 段階IIの正式の実行は、§288の修正と並列案の採否が決まるまで保留すること

本節では、P2-R1とP2-R2の修正、§288.4の表記の補足、2並列の事前検証の計画書を提出する。**修正後の合成検査は、実機でまだ実行していない。** 開発コンテナでは`py_compile`と`bash -n`だけを確かめた。段階Iのファイル、Stage5、pins、候補一覧は変えていない。

### 290.1 P2-R1：固定epochの評価を、評価の契約で照合する

`phase2_extract.py`に`_evaluation()`を加えた。固定Stage5の`records.write_evaluation_directory`が書き、`evaluation_records.verify_evaluation_directory`が読む契約を、標準ライブラリだけで書き直したものである。それに、runとの結び付けと、動画数の照合を加えた。private側で次を確かめる。

| 項目 | 内容 |
| --- | --- |
| label、collection | 固定epochは`<preset>_s042_eNN`で`validation+train_sanity`。整理されずに残っている仮bestは`…_best`で`validation`だけ |
| provenance | schema、`generation: training_retained`、producer `train_stage5_s5_19` |
| runとの結び付け | logical run、attempt、preset、seed（整数）、active・training contractのhash、split manifestのhashが、`run.json`とmanifestと一致すること |
| checkpoint | epoch（整数）、SHA-256（そのepochのmanifestのcheckpoint）、`file_name: checkpoint.pt` |
| window | 16、8、tail |
| 成果物 | `summary.json`、`h5_metrics.csv`、`window_metrics.csv`の3件がそろい、記録のhashと一致すること |
| coverage | hashが記録と一致すること。3件の成果物を覆い、動画のidentityが21件（固定）または18件（best）で重複がないこと |
| 動画 | validationは18件、train_sanityは3件（固定のときだけ）。それぞれ予測と空の合計が件数と一致すること。roleの件数 |
| 予測 | `predictions/<split>/*.npz`の集合が、記録とディスクで一致すること。hashが一致すること。splitごとの数が予測の件数と一致すること |
| summary | `checkpoint_epoch`、label、collection、preset、seed |
| ファイル | 評価ディレクトリの中のファイルが、manifestに載っている評価のファイルとちょうど一致すること。symbolic linkは拒否する |

- 固定epochの評価はmanifestのループの中で、残っている仮bestの評価は整理の確認の後で照合する。
- **共有に出すのは`fixed_evaluations_verified: 3`だけである。** 仮bestの評価を照合したかどうかは、best epochを示すので出さない。照合スクリプトはこの値が3であることを求める。
- **合成：** 合成のrunを、契約どおりの評価ディレクトリを書く形に変えた。中身は、validationが18件、固定epochではtrain_sanityも3件、成果物、coverage、provenanceである。加えたcaseは次のとおりで、どれもmanifestのhashは正しいまま、契約に反するものである。
  - sanityのない固定epoch
  - validationが1動画少ない
  - 別のepoch
  - 別のcheckpoint（固定epochと、残っている仮best）
  - 成果物の欠落
  - 別のlabel
  - manifestに載っていないファイル

  それぞれextractが止まり、照合も拒否する（8件×2）。

### 290.2 P2-R2：launcherの時間と、取出し・照合の時間を分ける

- `check_phase2`は、入った時刻を`LAUNCHER_END`に記録する。`s8_stage`はlauncherの終了待ちと回収の直後にこれを呼ぶので、その時刻がlauncherの終わりになる。上限や中断で照合が呼ばれない場合は、stageの全体をlauncherの時間とする。
- **予算の見込み（使った時間と見込み）は、launcherの時間だけで更新する。** 取出しと照合の時間は、別に測って表示する（`<条件>: launcher N s, extract and checks M s; launcher time used U s of 340200 s`）。
- 既存のtimeout、TERMの後60秒、残ったprocessの確認は、そのまま使う。S19-8のlibは変えていない。
- **合成：**
  - 照合を3秒遅くした場合に、2回目の予算の見込みの`--used`が0〜1秒（launcherだけ）であり、表示される取出しと照合の時間が3秒以上であることを確かめる。
  - 最初の見込みを1秒にした2つ目の複製（差は7行であることも確かめる）で、launcherが2秒かかった後の予算の見込みが`--used 2〜3 --estimate 2〜3`になることを確かめる。launcherの時間で見込みが増えて保留に効くこと、照合の時間が混ざらないことの確認である。

### 290.3 §288.4：固定epochの秒数の表記

- 固定epochの`seconds.validation`は、学習の入口の上で、validationとsanity3を合わせた区間である。**sanity3だけの実測ではない。**
- 照合スクリプトの出力名を`fixed_epoch_validation_and_sanity3_seconds`に改めた。
- 非固定epochとの差で追加の費用を見積もる場合も、処理時間の変動を含む推定として扱う。§285.3の該当の記述は、この意味に読み替える。

### 290.4 変更したファイル

| ファイル | SHA-256（前） |
| --- | --- |
| `stage5_s5_19_s19_9_phase2_extract.py` | `63f2eee41a47797a2c428b1d17373208ee02dd48a51708009a906dc327128822`（`abefc093…480f`） |
| `stage5_s5_19_s19_9_phase2_check.py` | `4769f62afeecd6f412bf79b123d15e71e73a1b961b6be9894d93df064194a662`（`11b5f293…1859`） |
| `stage5_s5_19_s19_9_phase2_run.sh` | `915b578a070e37cd31a1f99d0e713e631459a61b83abe2305654ae2a9131a83c`（`623b8101…9c4d`） |
| `stage5_s5_19_s19_9_phase2_check_test.py` | `a1de2122e752ca76edd0402a03c7e664a06af4e86371fa58878fd32d2d589d0a`（`00dc3af2…27c1`）、79件から96件へ |
| `stage5_s5_19_s19_9_phase2_run_test.sh` | `a5c37f070ae15b782ecfe7f90201fc91ad8a796d68d811a4c16ff66f164ab5fa`（`1125fbe7…be00`）、41件から45件へ |
| `stage5_s5_19_s19_9_parallel_pilot_plan.md`（新規） | 2並列の事前検証の計画（§290.6） |

### 290.5 合成検査のコマンド（commitの後）

```bash
cd /mnt/data/3d_projects/models/Stage5
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
D=../docs/stage5/s5-19
C=../.tmp/log_$(date +%y%m%d)_s290_check_test.log
R=../.tmp/log_$(date +%y%m%d)_s290_run_test.log
if [ -e "${C}" ] || [ -e "${R}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not run"
elif ! printf '%s\n' \
  "915b578a070e37cd31a1f99d0e713e631459a61b83abe2305654ae2a9131a83c  ${D}/stage5_s5_19_s19_9_phase2_run.sh" \
  "63f2eee41a47797a2c428b1d17373208ee02dd48a51708009a906dc327128822  ${D}/stage5_s5_19_s19_9_phase2_extract.py" \
  "4769f62afeecd6f412bf79b123d15e71e73a1b961b6be9894d93df064194a662  ${D}/stage5_s5_19_s19_9_phase2_check.py" \
  "a1de2122e752ca76edd0402a03c7e664a06af4e86371fa58878fd32d2d589d0a  ${D}/stage5_s5_19_s19_9_phase2_check_test.py" \
  "a5c37f070ae15b782ecfe7f90201fc91ad8a796d68d811a4c16ff66f164ab5fa  ${D}/stage5_s5_19_s19_9_phase2_run_test.sh" \
  "5fb707a6af683f31d7d1044db8eb28a52a5d19aff397afe6e4a7c789c9ab8d65  ${D}/stage5_s5_19_s19_9_extract.py" \
  "773319a13777d58cb34295e58db5b9559cf1305fd5ddfbca10a2a50c591816a5  ${D}/stage5_s5_19_s19_9_check.py" \
  "5da029cb3a2fc9ecaaa166f6fd0388273eb7f508c9f438209685744d8f3a0848  ${D}/stage5_s5_19_s19_8_check.py" \
  "e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577  ${D}/stage5_s5_19_s19_8_lib.sh" \
  | sha256sum -c --quiet; then echo "files differ; not run"
else
  "${PY}" -I ${D}/stage5_s5_19_s19_9_phase2_check_test.py > "${C}" 2>&1; echo "exit=$?" >> "${C}"; tail -n 2 "${C}"
  bash ${D}/stage5_s5_19_s19_9_phase2_run_test.sh > "${R}" 2>&1; echo "exit=$?" >> "${R}"; tail -n 2 "${R}"
  echo "== tree after the tests (expected: clean)"; git status --porcelain --untracked-files=all; echo "(end)"
fi
```

**期待する結果：**
- check test：`{"cases": 96, "failed": 0, …}`と`exit=0`
- run test：`run_test: 45 passed, 0 failed`と`exit=0`（照合を遅くするcaseがあるため、前回より30秒ほど長くかかる）
- 作業ツリーはclean

### 290.6 2並列の事前検証の計画（要約。全文は`stage5_s5_19_s19_9_parallel_pilot_plan.md`版1）

- **目的：** 同じGPUで独立した2つの学習processを同時に動かしたときの、同じ仕事量の全体の完了時間を、逐次と比べる。資源、記録の整合、独立性も確かめる。正式runとは別のprivateのrootで行い、性能の比較には使わない。
- **Policyとの関係：** Policy §7.4.1は「1 runずつ実行し、ほかのGPU処理と同時実行しない」「複数runの並行実行は追加しない」と定めている。検証は正式runではないので、この下でも行える。ただし、**本番に採用するには、§7.4.1と§7.5.2の改定が必要である。**
- **比較の設計：**
  - 代表はC0とC2-3。学習時間の最長と、GPU peak reservedが最大のC2系である。
  - seed 42、各epoch 1まで。
  - 逐次（C0→C2-3）と2並列を同じ日に1回ずつ行う。段階Iの単独の実測の2倍は、参考にとどめる。
- **再現できないもの：** 固定epochのsanity3と評価の重なり、epoch 20の確定処理の重なり、長時間の変動、resumeの起動の重なり。これらは成立済みとしない。
- **採否の基準（実行の前に固定する）：**
  - 短縮率S≥1.30
  - 2つのprocessの合計のGPUメモリが総メモリの90%以下、RAMの空きが20%以上
  - 記録の整合と独立性
  - 同じ条件の逐次と並列で、epoch 1のlossの相対差が1e-3以下（private側で計算し、差と合否だけを共有する。bitwiseの一致は求めない）
  - 外部のGPU processがないこと
  - 遅れ率fは、本番のrunごとの上限の再計算に使う（例：f＝1.5なら段階IIのrunは約12.5時間で、現在の10.5時間を超える）
- **停止：** 片方が失敗したら、検証が起動した2つのprocess群だけを止める。自動で並列の数を変えない。判定不能のときは、追加の1回まで。
- **GPU共有のgate：** 開始前は現在と同じ（ほかのprocessなし）。実行中は、5秒ごとに、検証のprocess群のPIDだけを許す。終了後は、何も残っていないこと。
- **予算：** 見込みは約2時間。launcherの上限は、通常は最大4.5時間、追加の1回を含めて最大6時間。ユーザーの了承が要る。
- **復帰の条件：** 基準をすべて満たせば、採用の候補として、Policyの改定案、手順、予算を出す。満たさなければ、§288を修正したphase2による逐次に戻る。

### 290.7 管理側への依頼

1. P2-R1とP2-R2の修正（§290.1〜290.4）を監査してほしい。合成検査の結果は、ユーザーの実行の後に報告する。
2. 2並列の計画のK11-1〜K11-6（計画書§10）を判断してほしい。
   - K11-1：仕事量
   - K11-2：代表条件
   - K11-3：採否の基準
   - K11-4：外部のGPU processが現れたときの扱い
   - K11-5：検証の時間予算（ユーザーの了承が要る）
   - K11-6：採用時のPolicyの改定

段階IIの正式の実行、並列の検証の実行、GPUの使用は、どれも未承認である。既存の留保、性能値による条件の選別の禁止、internal_testの封印を維持する。

## 291. P2-R1・P2-R2の修正後の合成検査の結果（すべて通過）（2026-11-10 JST）

§290.5を実機で実行した。**check testは96件、run testは45件、すべて通った（どちらもexit 0）。** 本チャットはログ3本を全文で照合した。

| ログ | SHA-256 | 内容 |
| --- | --- | --- |
| `.tmp/log_261110_s290_commit.log` | `403f50cf9d1989ece918f41e99756adedea86e27a3ed994d08a66a16119e965f` | commit `639816ce8c430dae907cf2b324649d2efa40b9ba`（親`02ebd5d`）。9ファイル、5件のhashはOK、clean、exit 0 |
| `.tmp/log_261110_s290_check_test.log` | `4bfda55334c68fa416808e833cc71d7d83966610454dc71a7aba3b7d68460bbd` | `"pass": true`が96行。`{"cases": 96, "failed": 0}`、exit 0 |
| `.tmp/log_261110_s290_run_test.log` | `7707a2741b4dffe35cbb80bf7e897d8b493d70c8ddab18046dc1bb8483e15a21` | `pass`が45行、FAILは0行。`run_test: 45 passed, 0 failed`、exit 0 |

**確認したこと：**
- P2-R1：評価の契約のcase（8件×2）、`three_fixed_evaluations_verified`
- P2-R2：`launcher_time:slow_checks_not_counted`、`launcher_time:estimate_follows_the_launcher`
- 既存の正常系も、すべて通った。

テストの後の作業ツリーは、本チャットが現在のHEAD `639816c`で、cleanであることを確かめた。

**段階IIの実行手順（§287.1を置き換える、§288の再監査の後に使う）：** §287.1と同じ前提と手順で、hashだけを次の値に変える。

```bash
cd /mnt/data/3d_projects/models/Stage5
D=../docs/stage5/s5-19
L=../.tmp/log_$(date +%y%m%d)_s291_phase2.log
if [ -e "${L}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not started"
elif ! printf '%s\n' \
  "915b578a070e37cd31a1f99d0e713e631459a61b83abe2305654ae2a9131a83c  ${D}/stage5_s5_19_s19_9_phase2_run.sh" \
  "63f2eee41a47797a2c428b1d17373208ee02dd48a51708009a906dc327128822  ${D}/stage5_s5_19_s19_9_phase2_extract.py" \
  "4769f62afeecd6f412bf79b123d15e71e73a1b961b6be9894d93df064194a662  ${D}/stage5_s5_19_s19_9_phase2_check.py" \
  "5fb707a6af683f31d7d1044db8eb28a52a5d19aff397afe6e4a7c789c9ab8d65  ${D}/stage5_s5_19_s19_9_extract.py" \
  "773319a13777d58cb34295e58db5b9559cf1305fd5ddfbca10a2a50c591816a5  ${D}/stage5_s5_19_s19_9_check.py" \
  "5da029cb3a2fc9ecaaa166f6fd0388273eb7f508c9f438209685744d8f3a0848  ${D}/stage5_s5_19_s19_8_check.py" \
  "e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577  ${D}/stage5_s5_19_s19_8_lib.sh" \
  "145ef6a7021befff885af6cf291f104ac5fc01acac928a10c161bb8e83941fd0  ${D}/stage5_s5_19_s19_8_e4_record.py" \
  "811e0a4e6f32f3ce2a4295d65cce9b6f66062a6e3c6c5df39d52b29b029e9e6d  ${D}/stage5_s5_19_s19_7_lib.sh" \
  "c93a29223bec59a072c3003c55c1380c595ee1d7a8e6fdac06e41502203f5791  ${D}/stage5_s5_19_s19_6_check.py" \
  "b85c09cd761165acb9efb6e87f7318d46a0ea99f53423a8a44c71eb494674b3d  ${D}/stage5_s5_19_s19_7_check.py" \
  | sha256sum -c --quiet; then echo "outer tools differ; not started"
else
  bash ${D}/stage5_s5_19_s19_9_phase2_run.sh phase2 --approved 7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690 > "${L}" 2>&1
  echo "exit=$?" >> "${L}"; tail -n 5 "${L}"
fi
```

この手順を使うのは、並列案を採らずに逐次に戻る場合だけである。並列を採用する場合は、計画書§7のとおり、手順と予算を出し直す。

**管理側への依頼：**
1. P2-R1とP2-R2の修正（§290.1〜290.4）と、本節の結果を再監査してほしい。
2. 2並列の計画のK11-1〜K11-6（計画書§10）を判断してほしい。

段階IIの正式の実行、並列の検証の実行、GPUの使用は、どれも未承認である。既存の留保とinternal_testの封印を維持する。

## 292. 管理回答：S290〜291再監査と2並列pilot計画への回答（2026-11-10 JST）

### 292.1 phase2修正の受入

**P2-R1・P2-R2の修正と§288.4の表記補足を受け入れる。** §290〜291、phase2 extract・check・runおよび合成検査の差分を、固定`records.py`・`evaluation_records.py`の記録形式、既存`s8_stage`の呼出し順と照合した。

- P2-R1：固定評価と残存仮bestのprovenance、label・collection、run・attempt・checkpoint、必須成果物、coverage、split件数、予測集合とhash、manifestとのファイル集合一致を検査するようになった。従来の「評価ファイルが何かある」だけの判定を解消した。正常系も実際の記録形式へ拡張され、sanity欠落等の8種類の拒否caseを確認した。
- P2-R2：`check_phase2`の入口でlauncher終了・回収後の時刻を保存し、後続の抽出・照合と計測を分離した。予算のused・estimateはlauncher区間で更新する。秒単位の外側計測であり、厳密なGPU kernel時間ではない。遅い照合を予算へ混ぜないcaseと、launcher時間による見積り更新のcaseを確認した。
- 固定epochの出力名を`fixed_epoch_validation_and_sanity3_seconds`へ変更し、sanity3単独の実測とはしない説明を確認した。

提出ログ3本のhashは§291と一致する。check testは96件、run testは45件すべて成功、双方exit 0を確認した。§291の実行用11ツールのhashも現在値と一致した。本監査はコード・共有記録の静的照合であり、GPU・学習・private読取り・合成テストの再実行はしていない。

この受入だけで§291の正式resumeを開始しない。§289の並列案の採否判断待ちという保留は継続する。

### 292.2 K11-1〜K11-6への回答

| ID | 管理回答 |
| --- | --- |
| K11-1：仕事量 | **案a（各条件epoch 1まで）を予備比較として採用。** 速度短縮の見込みがなければ早期に逐次案へ戻れる範囲とする。ただし、この合格だけで本番並列を採用せず、固定epoch評価・resume・確定処理の重なりは本番採用前の追加検証条件として残す。本番の監視・停止だけで代替する計画は採用しない。案bもepoch 5までであり、epoch 20の確定処理まで確認するものではない |
| K11-2：代表条件 | C0とC2-3を初回の代表として採用。ただし全9条件・全組合せの最大負荷を覆うとは記載しない。段階IではC2-2等のallocated peakも異なり、reserved最大の代表だけで全条件の同時負荷を保証できない |
| K11-3：採否基準 | S≥1.30、run別遅れ率f≤1.9、GPU余裕10%、RAM余裕20%、記録整合・独立性・外部競合なしを**予備比較の基準として条件付き採用**。loss相対差≤1e-3は警戒用の暫定基準にとどめ、「同じ計算として扱える」とする根拠には採用しない。下記の計画修正を要する |
| K11-4：外部GPU process | **継続案ではなく停止案を採用。** 外部processが検出されたら、検証が起動したprocess群だけを停止・回収し、外部processには触れない。当該比較は判定不能とする。PID・PGIDの照合不能、監視失敗も成功扱いせず停止する |
| K11-5：予算 | epoch 1の予備比較について、通常最大4.5時間、条件付き追加1回を含め最大6時間という**経過時間枠**をユーザーへ提案する。前後処理・回収猶予は別。これはlauncher時間の総和ではない（下記参照）。ユーザー了承前の実行は不可。固定epoch等の追加検証はこの枠に含めず別提案とする |
| K11-6：Policy改定 | 本番並列の採用前に§7.4.1・§7.5.2の改定案を提出する方針を採用。pilotについても「正式runでないから現Policyで自動的に許可される」とはしない。今回ユーザーが採用した調査方針に基づき、限定した2並列試行を具体的に別途承認する。現時点で本番の逐次Policyを書き換えない |

### 292.3 計画の必須補足

**PP-R1：予備比較と本番採用の条件を分離する。** 計画§3・§8の復帰条件を修正する。epoch 1の基準通過は「追加検証へ進む候補」であり、並列正式学習の成立確認ではない。固定epochのsanity3・評価保存、resume、確定処理の重なりを、正式runを変更しない専用領域でどう確認するかを次段階の条件として示す。速度効果が不十分なら追加検証をせず逐次へ戻る。初回best保存は更新成立時に限られ、同時起動だけでvalidation・保存の重なりを保証しないため、実際の区間重複を記録する。

**PP-R2：数値差と再試行を明確化する。** epoch平均lossの一致だけでは更新・予測・勾配の同等性を保証しない。相対差1e-3は既存診断で確立した並列許容差ではないため、まず警戒値として扱う。差の式、分母がゼロ・極小の場合、非有限値の扱いを実行前に定め、同じ初期状態・入力順・更新数・seed・学習契約で比較した根拠を確認する。共有は差と固定判定に限定する。数値差超過時に並列だけを再実行し、1回でも通れば合格とする方式は採用しない。初回の超過を保持し、必要なら単独側の揺らぎを含む追加診断計画を別提出するか、逐次へ戻る。

最大6時間枠内の追加1回は、外部競合等で無効になった並列試行の代替として条件を限定する。逐次基準自体が無効、入力・環境が変更、長い間隔で比較条件が変わる場合は並列だけの再試行で補わない。自動再実行は禁止し、原因解消と基準の有効性を確認してから手順に従う。

**PP-R3：計測・資源・停止の定義を整える。** 逐次の全体時間に途中の抽出・照合を含め、並列側ではそれを除くような比較にしない。Sの主指標は同じ仕事量のlauncher区間と明示し、前後処理込みの運用時間は別に報告する。確認Aの再hash時間だけではキャッシュ状態の同等性を証明できないため、順序・キャッシュの影響は留保する。5秒samplerで「常にRAM20%以上」を証明したとはせず、観測点での条件と取り逃しを区別する。GPUはprocess別合計に加えデバイス全体の使用量も確認する。CPU/RAMだけでなくI/Oの計測項目も具体化する。資源閾値超過・監視不能時の停止、片方終了後の残存側の監視、PGIDの管理を固定する。

**PP-R4：予算の単位を修正する。** 逐次2 run×90分と並列group最大90分の合計4.5時間は、launcher区間の経過時間枠である。個々のlauncher時間を合算すると初回は最大6時間、並列の追加1回込みでは最大9時間となる。一方、経過時間は追加込み最大6時間である。両者と前後処理・TERM後60秒の回収猶予を分けて記載する。「epoch 5で予算約3倍」も固定の算定根拠がなく、epoch 1とは別の見積りとして再提示する。

### 292.4 次の作業とユーザー判断

実装チャットは本回答に従ってpilot計画・管理書・報告書を同期し、PP-R1〜R4を反映した計画を再提出する。予算了承を待たず文書修正は進めてよい。検証コードの実装着手範囲は修正版計画の監査で確定し、GPU実行はコード・合成結果・具体手順を監査した後に別途承認する。

**ユーザーには、epoch 1の予備比較について通常最大4.5時間、限定的な追加1回込み最大6時間の経過時間枠（前後処理・回収猶予は別）への了承をお願いする。** 本番並列、3並列、固定epoch等の追加検証はこの了承に含めない。

段階IIの逐次171epochの予算了承は維持するが、正式実行は並列案の採否と具体手順の確認まで保留する。残り360epochは段階II完了時に判断する。正式runを保持し、性能値による条件選別を行わず、既存留保とinternal_test封印を維持する。

### 292.5 ユーザー回答：2並列pilotの時間予算了承（2026-11-10 JST）

ユーザーから「時間予算は承認できます」と回答を得た。**§292.4のepoch 1予備比較について、通常最大4.5時間、限定的な追加1回込み最大6時間の経過時間枠を了承済みとする。** 前後のgate・抽出・照合等と回収猶予は別枠とし、同条件での再了承は求めない。

この枠は、C0・C2-3の逐次基準と2並列の予備比較を対象とする。個々のlauncher時間の総和とは区別し、§292.3 PP-R4の区分を維持する。追加1回はPP-R2で限定した、外部競合等により無効になった並列試行の代替に限る。数値差超過後に合格するまで繰り返すことや、自動再実行を許可しない。

**今回の回答は時間予算の了承であり、GPU検証の開始承認ではない。** PP-R1〜R4を反映した計画の再監査、検証コード・合成結果・具体手順の監査を経て実行を承認する。本番並列、3並列、固定epoch等の追加検証は今回の了承に含めない。実装チャットは計画・管理書へ本回答を同期する。

段階IIの正式実行は引き続き保留し、逐次171epochの既存予算了承と、残り360epochを段階II完了時に判断する方針を維持する。正式runの保持、既存留保とinternal_test封印を継続する。

## 293. §292の同期と、2並列の予備比較の計画の修正（版2）（2026-11-10 JST）

§292を受け、管理書を版197に同期した。記録した判断は次のとおりである。
- P2-R1、P2-R2の修正と、§288.4の表記の受入
- K11-1〜K11-6への回答
- 予備比較の時間予算へのユーザーの了承（経過時間で通常最大4.5時間、追加の1回を含めて最大6時間。前後の処理と回収の猶予は別）

本節では、PP-R1〜PP-R4を反映して、計画書`stage5_s5_19_s19_9_parallel_pilot_plan.md`を版2にしたことを報告し、再監査をお願いする。コードは書いていない。GPU検証は未承認である。

### 293.1 計画の主な修正

| 指摘 | 反映（計画書版2） |
| --- | --- |
| K11-6、Policy | 予備比較を「正式runでないから許される」とは扱わない。具体的な手順を別に承認されて初めて行う（§1） |
| K11-2 | C0とC2-3は、全条件や組合せの最大負荷を覆うものではないことを明記した（§2） |
| PP-R1 | 予備比較が通っても「追加検証へ進む候補」にとどめる（§5）。重なりは、private側の記録（`epoch_complete`の時刻と秒数の内訳）から区間を求め、学習・validation・保存の重なりの秒数を記録する。最初のbestの保存は更新が成り立ったときだけ行われることも明記した（§3）。固定epoch、resume、確定処理の重なりは、本番の監視で代えない。次の段階P2（P2-a：epoch 5まで、P2-b：epoch 20まで。確定処理はP2-bだけが覆う）として示し、別の計画と予算にした（§9） |
| PP-R2 | **比較の前提を先に確かめる：** 初期状態のhash、identityのhash、seed、入力の順序（`order_sha256`）、訪問・window・group・更新・skipの数、groupごとの分母（`sum_z`）が一致すること。一致しなければ判定不能とする。**比べる量にgroupごとの`sum_s`と勾配のnormを加え**、相対差の最大と分布を出す。式は`|a−b|÷max(|a|,|b|)`、極小の分母（1e-12未満）は絶対差で扱い、有限でなければ不一致とする。1e-3は警戒値で、超えたら結果を保持し、並列だけの再試行では合格にしない。追加の1回は、外部の競合や監視の失敗で無効になった並列の試行の代わりに限る。逐次の基準が無効な場合、入力や環境が変わった場合、間隔が空いた場合は補わない（§6） |
| PP-R3 | 短縮率Sは、同じ仕事量の**launcherの区間**の比とする（逐次は2つの区間の和、並列はgroupの区間。どちらも取出しと照合を除く）。運用の時間は別に報告する（§2）。キャッシュの同等性は留保とした。5秒の観測点の限界を明記した。GPUはデバイス全体とprocessごと、I/Oは`/proc/<pid>/io`と`/proc/diskstats`で測る。実行中に止める条件は、外部のprocess、照合不能、監視の失敗、GPU全体95%超、RAMの空き10%未満、片方の失敗。片方が終わった後も監視を続け、PGIDで管理する（§4、§7） |
| PP-R4 | 了承された**経過時間の枠**（4.5時間／6時間）と、**launcherの時間の総和**（6時間／9時間）を分けて記載した。前後の処理と、TERMの後60秒の回収は別枠である。「epoch 5で約3倍」の記述は削除した。P2の概算は、fの実測から出し直す（§8、§9） |
| K11-1、K11-3、K11-4、K11-5 | 回答のとおりに反映した（§10の対照表） |

### 293.2 管理側への依頼

1. 計画書版2を再監査してほしい。
2. 通った場合は、検証用の外側の手順を実装し、合成検査を経て具体的な手順を出す（計画書§10の次の作業）。実装する範囲は、版2の監査で確定させてほしい。

段階IIの正式の実行、並列の検証の実行、GPUの使用は、どれも未承認である。既存の留保とinternal_testの封印を維持する。

## 294. 管理回答：S293・並列pilot計画版2の監査（2026-11-10 JST）

### 294.1 結論と範囲

**以下の補足を計画・管理書へ同期する条件で、P1（epoch 1予備比較）の外側実装と合成検査準備への着手を承認する。** 本回答で補足の扱いを確定するため、同じ文書修正だけの再承認を待つ必要はない。実装コード・合成結果・具体手順を次回監査へ提出する。GPU検証、private入力を使う試行、正式resumeはまだ開始しない。

§293、`stage5_s5_19_s19_9_parallel_pilot_plan.md`版2、管理書の同期記述を確認し、固定学習入口・`trainer.py`・時刻記録の実装を静的に照合した。今回は計画監査であり、新しい検証コードやGPU実行結果の監査ではない。

### 294.2 PP-R1〜R4の反映確認

| 項目 | 結果 |
| --- | --- |
| PP-R1 | epoch 1の通過を追加検証候補に限定し、固定epoch・resume・確定処理を本番監視で代替しない方針を確認。P2-aだけでは確定処理を覆わない区別も適切。実際の区間重複の確認方法には§294.3の留保を加える |
| PP-R2 | 初期状態・入力順・更新数等の比較前提、group単位の数値比較、1e-3を警戒値とする扱い、数値超過時の結果保持、並列だけの再試行で合格にしない制限を確認。記録の階層と正当にnormが存在しない場合の扱いを補足する |
| PP-R3 | launcherと前後処理の分離、キャッシュと5秒samplingの留保、I/O計測、外部process・監視不能時の停止、片方終了後の監視継続を確認。採否閾値と停止閾値の差、およびpeak reserved合計の判定を下記のとおり整える |
| PP-R4 | 了承済み経過時間4.5／6時間と、launcher総和6／9時間を分離した。P2の費用を別提案とする扱いを確認。追加1回の制限と前後処理・回収猶予の別枠も維持されている |

### 294.3 実装前に同期する補足条件

**PP2-A：既存記録の正確な参照と欠損の扱い。** 初期状態とartifactは`run.json`直下ではなく、`base.initial_state_hashes`と`base.init_artifact`を参照する。groupの値は`metrics.json`の`train.group_records`にある。group index・videos・updated・remainder・分母等を先に照合し、単に配列をzipして短い側で比較を終わらせない。件数や順序の不一致、必要キー欠落は比較不能として拒否する。

`trainer.py`では分母0で更新しないgroupの`grad_norm_before_clip`は正当にNoneとなる。両側で同じgroupが`sum_z == 0`かつ`updated == false`でnormがNoneの場合は、数値比較対象外として件数を記録する。片側だけNone、更新済みgroupでNone、NaN/Infを同じ扱いにしない。非有限値は成功条件を満たさない。絶対差分岐と相対差分岐の件数を分け、両側0、極小値、片側0、境界値、不正型を合成検査に含める。group比較を増やしても、差が小さいことだけで全パラメータ・勾配の同等性を証明したとはしない。

**PP2-B：区間重複は既存記録からの推定として実装する。** `utc_now()`は秒単位であり、`epoch_complete`はtrain・validation・saveの後のmanifest処理・資源確認等を経て記録される。`epoch_total`もその途中で採取されるため、ledger時刻から各処理境界を厳密に復元することはできない。

近似するなら、epoch_completeのUTCをE、epoch_totalをTとし、推定epoch開始をE−Tとする。そこへtrain、validation、saveの順に各所要時間を加え、残余T−(train+validation+save)は後処理として分離する。保存区間がEで終わるとして全内訳を後ろから詰めない。壁時計と所要時間の計測基準の違い・秒丸め・記録遅延を明記し、短い保存区間や境界付近の重複は未確認／不確実とする。単なる推定を「実際に重なった秒数の精密な実測」として共有しない。負の残余・時刻逆転等を成功に丸めない。本P1のために固定Stage5へ計測コードを追加する必要はなく、後続P2で重複成立を確かめる具体的方法は別計画で判断する。

**PP2-C：資源基準を緩めない。** 版2ではGPU停止95%超・RAM停止10%未満と、採否90%以下・20%以上が分かれている。今回の目的は成立性の予備比較であり、観測時点で採否基準を外れた後に、より厳しい停止線まで継続する必要はない。**観測GPU総使用量が90%超、またはRAM空きが20%未満になった時点で検証のprocess群を停止・回収し、資源条件不成立として記録する方針へ統一する。** samplingで瞬間的な超過を取り逃す限界は残る。

また、版1と§292で条件に含めた各processのpeak reserved合計について、版2は記録のみへ変わっている。採否確認でも合計がGPU総量90%以下であることを維持する。これは同時刻の実使用量ではなく、processごとのpeakを合算した保守的な指標と明記し、デバイス全体のsampling最大値と別に示す。いずれかを満たさない場合は追加検証候補としない。

### 294.4 承認する実装範囲と提出条件

承認範囲はC0・C2-3、seed 42、新規epoch 1の逐次基準と2並列を扱う外側launcher、所有PGIDを管理する監視・停止処理、CPU/RAM/I/O計測、private側の比較・限定共有、予算管理、およびその合成検査である。固定Stage5・pins・候補一覧と正式runは変更しない。逐次・並列間だけでなく各logical runの出力先が一意であることをコードで保証する。ファイル一覧だけで他runへの書込みが一切なかったことまで証明したとはしない。

合成検査は、正常な逐次／2並列、片側失敗・先行終了、外部PID・監視不能、資源閾値境界、timeout・回収、予算計測、再試行の制限、数値比較の異常系、private情報を共有へ出さない境界を含める。launcher時間の比較から途中の抽出・照合を除外することを検証する。実装完了後に更新hash・合成結果・具体コマンドを提出し、実行承認を受ける。

P2-a／P2-b、3並列、本番の並列運用は今回の実装着手承認に含めない。追加検証が長期化する場合の調査サブステップ・専用チャットへの切出しと、本題への復帰条件は維持する。

### 294.5 ユーザー判断

**追加のユーザー判断は現時点では不要。** 経過時間で通常最大4.5時間・限定的な追加1回込み最大6時間という予算は§292.5で了承済みであり、再了承を求めない。今回の補足はその範囲内の検証条件である。

GPU検証の実行は実装・合成結果の監査後に別途承認する。段階IIの正式実行は並列案の採否と具体手順の確認まで保留し、逐次171epochの予算了承、残り360epochを段階II完了時に判断する方針、既存留保とinternal_test封印を維持する。

## 295. §294の同期、計画書版3、2並列の予備比較（P1）の外側の実装、合成検査の手順（2026-11-10 JST）

§294を受け、計画書を版3にし（PP2-A〜PP2-Cを反映）、管理書を版198に同期した。§294.4で承認された範囲で、P1の外側の手順を実装した。範囲は、C0とC2-3、seed 42、新規開始からepoch 1までの、逐次の基準と2並列である。**合成検査は、実機でまだ実行していない。** 開発コンテナでは`py_compile`と`bash -n`だけを確かめた。Stage5、pins、候補一覧、正式run、段階Iと段階IIのファイルは変えていない。GPU検証の実行は未承認である。

### 295.1 計画書版3（PP2-A〜PP2-C）

| 補足 | 反映 |
| --- | --- |
| PP2-A | 参照先を`base.initial_state_hashes`、`base.init_artifact`、`train.group_records`にした。groupごとに`index`、`videos`、`visits`、`updated`、`remainder`、`sum_z`などを先に照合する（zipして短い方で終える、ということはしない）。件数、順序、キーの不一致は、比較できないものとして扱う。normのNoneは3つに分ける：両側が`sum_z==0`かつ未更新でNoneなら、対象から外して件数を記録する。片側だけNone、更新したgroupでNone、有限でない値は、比較できないものとする。絶対差と相対差の件数を分ける（§6） |
| PP2-B | 区間の重なりは、既存の記録からの推定とする。開始をE−Tとし、学習、validation、保存の順に足す。残りは後の処理として分ける。秒の丸め、計測の基準の違い、記録の遅れを明記する。短い重なり、保存を含むもの、境界の近くのものは「不確実」とし、残りが負なら「推定できない」とする（§3） |
| PP2-C | 止める線を採否の線（GPU 90%、RAM 20%）にそろえた。2つのpeak reservedの合計が90%以下であることも、保守的な指標として基準に残し、デバイス全体の観測とは別に示す（§4、§5） |

### 295.2 新しいファイル（すべて`Stage5/`の外）

| ファイル | SHA-256 | 役割 |
| --- | --- | --- |
| `stage5_s5_19_s19_9_pilot_run.sh` | `6a9e66c1fb6f9bdbfba3cff7f4bf8f9ec7f2d76c7ea6ffd20ae970c7a3ad025f` | 外側の手順（`pilot --approved`、`retry_parallel --approved --baseline <UTC>_pilot`） |
| `stage5_s5_19_s19_9_pilot_compare.py` | `19b6de99b4ecd5bdca3028fd352542d7bb9bc779fb6296f26c7f0b1b89d8c1e4` | private側の比較（前提、数値の差、重なりの推定、独立性） |
| `stage5_s5_19_s19_9_pilot_check.py` | `777fb4e26f9e94099f6be0ba754efe22e4a9dc5c0ada65e458ad0e65ec5ca417` | 共有側の判定（`verdict`）と、追加の1回の可否（`retry_allowed`） |
| `stage5_s5_19_s19_9_pilot_check_test.py` | `cee0175fffa00ebbba54d39d11b116536ec1bd9bd6d1037bbb0049661836061a` | 比較と判定の合成検査（69件） |
| `stage5_s5_19_s19_9_pilot_run_test.sh` | `1206b4bec65ca14d2df45ab676345a71d35e1d023a479af48e047c5b2a7d3d43` | `pilot_run.sh`そのものの合成検査（53件） |

再利用するもの（変えていない）：段階Iのextract `5fb707a6…8d65`とcheck `773319a1…16a5`（`phase1_run`、`resources`、`e4_*`、`acmp_accepted`）、S19-8のcheck、lib、e4_record。gate、J-1の記録、GPUの記録、資源の記録は、段階Iの`run.sh`から同じ文面を取り込んだ。

### 295.3 `pilot_run.sh`

- **固定の値：**
  - privateのpilotのroot `/mnt/data/3d_projects/stage5_private_work/s5_19_pilot_parallel`（正式のRUN_ROOTとは別）と、そのログの根
  - launcherごとの上限は5400秒、猶予は60秒
  - 観測は5秒ごと
  - GPUは90%、RAMは20%
  - C0とC2-3、seed 42
  - いずれも通常の代入である。
- **gate：** 段階Iと同じ（開始時と終了時）。
- **出力先：**
  - 新しい`<pilot root>/<session>/{sequential,parallel}`を作る（既にあれば止まる）。
  - `retry_parallel`では、`retry_allowed`が通った場合だけ、基準のsessionの`sequential`を比較に使い、新しい`parallel`だけを作る。
- **監視（5秒ごと、launcherが動いている間）：**
  - デバイス全体の使用量と使用率。
  - GPUを使うprocessそれぞれについて、PIDからPGIDを`ps`で調べ、起動時に記録したPGID（`owned_pgids.txt`）に属するかを確かめる。属さなければ、外部のprocessとする。照合できないときは0.5秒後に一度だけ調べ直し、それでも照合できなければ監視の失敗とする。nvidia-smiの失敗も監視の失敗とする。
  - RAM（meminfo）、CPU（`/proc/stat`）、pilotのrootの装置のI/O（`/proc/diskstats`。装置が見つからなければ`disk_found=0`）、所有するprocessのRSSとI/O（`/proc/<pid>/io`）。
  - **外部のprocess、監視の失敗、GPU 90%超、RAM 20%未満のどれかで、理由と段階を記録する。** 主の処理は、それを見て、所有する2つのprocess群だけを止める（TERMの後60秒でKILL）。監視そのものが落ちた場合も、監視の失敗として止める。
- **起動と待機：**
  - launcherはそれぞれ専用のprocess群で起動する（`s7_start`）。
  - 逐次は、C0が通ってからC2-3を始める。2並列は2つを続けて起動する。
  - 待機は1秒ごとに、終了、上限、監視の停止、中断を確かめる。どれか1つが失敗したり止まったりしたら、残りも止める。
  - **launcherの区間（起動から終了と回収まで）は`launchers.txt`に記録し、取出しと照合はその後に行う**（区間には含めない）。止めたlauncherは、その時点までの区間を、rc 255として記録する。
  - launcherの出力はprivateのログにだけ書く。
- **照合と判定：**
  - 各runを段階Iのextractで読み、`phase1_run`で照合する。
  - private側の比較の出力を、共有のsessionに書く。
  - 判定を`verdict.json`に書く。**止まった場合も、判定（invalid）を書いてから止まる**（追加の1回の可否の判定に使うため）。
- **exitの意味：**
  - 0：最後まで実行し、判定を書いた。判定の中身は問わない。
  - 1：止まった。
  - 2：引数を拒否した。

### 295.4 比較と判定

**`pilot_compare.py`（private側）：**
- 計画書§6、PP2-Aのとおりに前提を照合し、数値の差を計算する。
- 計画書§3、PP2-Bのとおりに、2並列のrunの区間（学習、validation、保存、残り）の重なりを推定する。
- 2つのrootの独立性を確かめる。各rootに、2つのlogical runだけがあることである。
- 出すのは、差、件数、秒数、固定コードだけである。loss、AP、norm、pathは出さない。

**`pilot_check.py verdict`：**
- 短縮率Sは、launcherの区間で計算する（逐次の2つの和÷並列のgroup）。遅れ率fは、条件ごとに計算する。
- 資源は、監視の観測点でのデバイスの最大とRAMの最小、2つのpeak reservedの合計で見る。
- 判定は次の順で決める。

| 順 | 条件 | 判定 |
| --- | --- | --- |
| 1 | 停止、exit≠0、記録の照合の失敗、比較なし、観測なし、観測の中の外部のprocess | **invalid** |
| 2 | 前提の不一致、比較できない値 | **undetermined** |
| 3 | S<1.30、f>1.9、GPU 90%超、peakの合計90%超、RAM 20%未満、独立性なし | **return_to_sequential** |
| 4 | 数値の警戒値の超過 | **undetermined** |
| 5 | どれにも当たらない | **candidate_for_additional_verification**（並列の採用ではない） |

- `retry_eligible`は、並列の段階で外部のprocessか監視の失敗によって止まり、逐次の基準が有効な場合だけtrueになる。

**`retry_allowed`：** 基準のsessionの判定がinvalidで`retry_eligible`、HEADが同じ、逐次の終わりから6時間以内、まだその基準の追加がないこと。

### 295.5 合成検査

**check test（69件）：**
- **比較（33件）：**
  - 同じ記録で有効、Noneを外した件数、両側0での絶対差の分岐、性能値とpathを出さないこと、独立性、重なりの推定と保存の不確実
  - 警戒値の下と上（train loss、groupのnorm、groupの`sum_s`）
  - **前提の不一致10種**（初期状態、artifactの欠落、seedが小数、入力の順序、更新の数、groupが1つ少ない、groupの分母、groupの動画、キーの欠落、indexのずれ）
  - **比較できない値6種**（片側だけNone、NaN、無限大、bool、train lossがNaN、更新したgroupでのNone）
  - 極小値での絶対差の分岐、片側0、警戒値のすぐ下
  - 残りが負で推定できない、遅い開始で重ならない
  - 独立でない、同じroot、metricsの欠落
- **判定（29件）：**
  - 候補と、S・fの計算
  - Sの不足、fの超過、GPUの超過、ちょうど90%、peakの合計の超過、RAMの不足、独立でない
  - 前提の不一致、比較できない値、数値の警戒値、速度を数値より先に判定すること
  - 停止の種類ごとの`retry_eligible`（外部と監視の失敗は対象、資源と逐次での停止と、逐次の記録が悪い場合は対象外）
  - exit 1、記録の照合の失敗、比較なし、観測の中の外部、観測なし、壊れた観測の行
- **追加の1回（7件）：** 基準に対する再試行の判定、`retry_allowed`の6種（対象、別のHEAD、古すぎる、ちょうど6時間、既に追加がある、資源で止まった基準）。

**run test（53件）：** 複製の8行を差し替える（上限4秒、観測1秒、偽のmeminfo）。偽のlauncherは、動いている間、自分のPIDをGPUのprocessとして登録する。監視は、本物の`ps`でPGIDを照合する。
- 複製の確認（9件）、引数の拒否（7件）
- **通る場合（16件）：**
  - 逐次の後に並列。逐次は重ならず、並列は1秒以内に一緒に始まる。
  - 4つの区間がexit 0。launcherの値。
  - 監視の観測（2つのprocessで外部0）。所有するPGIDが4つ。
  - 照合と判定。比較のroot。gate。停止なし。
  - 共有側にprivateのpathも性能値もない。launcherの出力はprivate側にある。読取り専用。process群が残らない。
- **区間：** 3秒遅い取出しが、launcherの区間に入らないこと。
- **止まる場合：**
  - 逐次のC0の失敗（後を始めない。判定を書く）
  - 並列の片方の失敗（もう片方を止める。rc 255）
  - **外部のGPU process**（所有する群だけを止める。外部のprocessは生きたまま。判定を書く）
  - **監視の失敗**、**GPU 90%超**、**RAM 20%未満**（逐次で止まる）
  - 上限
- **追加の1回：** 並列だけを行う。基準のsessionの逐次と比較する。`--baseline-session`で判定する。拒否されれば何も起動しない。
- 本番の値の確認、後始末

**既知の限界：**
- 本物の学習、本物のnvidia-smiの出力の形、GPUの実際の競合は、合成では確かめていない。
- 区間の重なりは推定である（PP2-B）。
- 判定の数値の条件は、check testで確かめる。run testは、照合と判定を偽のinterpreterで置き換え、接続と停止を確かめる。

### 295.6 合成検査のコマンド（commitの後）

```bash
cd /mnt/data/3d_projects/models/Stage5
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
D=../docs/stage5/s5-19
C=../.tmp/log_$(date +%y%m%d)_s295_pilot_check_test.log
R=../.tmp/log_$(date +%y%m%d)_s295_pilot_run_test.log
if [ -e "${C}" ] || [ -e "${R}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not run"
elif ! printf '%s\n' \
  "6a9e66c1fb6f9bdbfba3cff7f4bf8f9ec7f2d76c7ea6ffd20ae970c7a3ad025f  ${D}/stage5_s5_19_s19_9_pilot_run.sh" \
  "19b6de99b4ecd5bdca3028fd352542d7bb9bc779fb6296f26c7f0b1b89d8c1e4  ${D}/stage5_s5_19_s19_9_pilot_compare.py" \
  "777fb4e26f9e94099f6be0ba754efe22e4a9dc5c0ada65e458ad0e65ec5ca417  ${D}/stage5_s5_19_s19_9_pilot_check.py" \
  "cee0175fffa00ebbba54d39d11b116536ec1bd9bd6d1037bbb0049661836061a  ${D}/stage5_s5_19_s19_9_pilot_check_test.py" \
  "1206b4bec65ca14d2df45ab676345a71d35e1d023a479af48e047c5b2a7d3d43  ${D}/stage5_s5_19_s19_9_pilot_run_test.sh" \
  "5fb707a6af683f31d7d1044db8eb28a52a5d19aff397afe6e4a7c789c9ab8d65  ${D}/stage5_s5_19_s19_9_extract.py" \
  "773319a13777d58cb34295e58db5b9559cf1305fd5ddfbca10a2a50c591816a5  ${D}/stage5_s5_19_s19_9_check.py" \
  "5da029cb3a2fc9ecaaa166f6fd0388273eb7f508c9f438209685744d8f3a0848  ${D}/stage5_s5_19_s19_8_check.py" \
  "e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577  ${D}/stage5_s5_19_s19_8_lib.sh" \
  | sha256sum -c --quiet; then echo "files differ; not run"
else
  "${PY}" -I ${D}/stage5_s5_19_s19_9_pilot_check_test.py > "${C}" 2>&1; echo "exit=$?" >> "${C}"; tail -n 2 "${C}"
  bash ${D}/stage5_s5_19_s19_9_pilot_run_test.sh > "${R}" 2>&1; echo "exit=$?" >> "${R}"; tail -n 2 "${R}"
  echo "== tree after the tests (expected: clean)"; git status --porcelain --untracked-files=all; echo "(end)"
fi
```

**期待する結果：**
- check test：`{"cases": 69, "failed": 0, …}`と`exit=0`
- run test：`run_test: 53 passed, 0 failed`と`exit=0`（偽のlauncherと待機のため、2〜3分かかる見込み）
- 作業ツリーはclean

GPU、実データ、正式とpilotのprivateのroot（実機の固定path）は使わない。run testは一時ディレクトリだけを使う。

### 295.7 管理側への依頼

1. 計画書版3と、§295.2〜295.5のコードを監査してほしい。
2. 合成検査の結果を本チャットが照合して報告した後、具体的な実行の手順（`stage5_s5_19_s19_9_pilot_run.sh pilot --approved 7cfaf437…4690`）を提出する。その時点で、P1の実行の承認を判断してほしい。時間予算は§292.5で了承済みである。

段階IIの正式の実行、並列の検証の実行、GPUの使用は、どれも未承認である。既存の留保とinternal_testの封印を維持する。

## 296. P1の合成検査の結果（run testの23件の失敗）と、テストの修正（2026-11-10 JST）

§295.6を実機で実行した。**check testは69件すべて通った（exit 0）。run testは53件のうち23件が失敗した（exit 1）。** 原因はテストの偽のnvidia-smiにあり、`pilot_run.sh`の監視は本番として正しく動いた。テストだけを直した。run testの再実行をお願いする。

### 296.1 ログ

| ログ | SHA-256 | 内容 |
| --- | --- | --- |
| `.tmp/log_261110_s295_commit.log` | `4e53e42fa9aeb86c4cd224ff4b39b1323b2db48f9cfc8eead5dd4f05e6311c8c` | commit `4c59a424907b5e27270e94c2f6ff6edc4bb53553`（親`8c050db`）。9ファイル、5件のhashはOK、clean、exit 0 |
| `.tmp/log_261110_s295_pilot_check_test.log` | `67b37b57ac9a509d1e4ab4225eaff22b5ce8982b869b7f5dc8892e318b65f553` | 69件すべてpass、`failed: 0`、exit 0 |
| `.tmp/log_261110_s295_pilot_run_test.log` | `b48137d4ce76fe69f58dbde318a5826f37b7bf711f24e1ffb9a2772731cc923e` | 30件pass、23件FAIL、exit 1 |

**通ったもの：** 複製の確認（9件）、引数の拒否（7件）、読取り専用、process群が残らないこと、外部のprocessに触れないこと、本番の値、後始末など。

**失敗したもの：** 通る場合（13件）、区間、各停止のcase、追加の1回。どれも、launcherが1つも起動されないまま止まった結果である（`launched.txt`も`monitor.txt`もない）。

### 296.2 原因

- テストの偽のnvidia-smiは、`--query-compute-apps`への応答で、GPUを使うprocessがないとき、最後の`[[ -e … ]] && …`が偽になり、**exit 1で終わっていた。** 本物のnvidia-smiは、processがなくてもexit 0で終わる。
- `pilot_run.sh`の監視は、この呼出しの失敗を`|| echo failed`で拾い、数字でないPIDとして**監視の失敗（`monitor_failure`）と判定し、最初の観測で止めた。** 主の処理はそれを見て止まった（launcherは、登録の前に止められた）。
- つまり、監視は「nvidia-smiが失敗したら成功とは扱わず止める」（§294.3、K11-4）という規則どおりに動いた。後続のcaseは、同じ理由で連鎖して失敗した。

### 296.3 修正（テストだけ）

1. 偽のnvidia-smiの最後に`exit 0`を加えた。失敗を指定したcase（`nvsmi_fail.txt`）だけは、これまでどおりexit 9で終わる。
2. 偽のlauncherで、起動の記録（`launched.txt`）を、待つ前にすぐ書くようにした。GPUのprocessとしての登録は、これまでどおり0.5秒遅らせる。本物のprocessがGPUに現れるのはCUDAの起動の後なので、その再現である。2並列で記録の順序が入れ替わる不安定さを除くための修正である。

- **hash：** `stage5_s5_19_s19_9_pilot_run_test.sh` `1206b4be…3d43`→`ed9e5b83f10dfa6c096c5d1129134a989f4d2fab5df46d9d803b187039ba355c`。53件のcaseと期待は変えていない。
- `pilot_run.sh`、比較、照合、check testは変えていない。check testの69件の合格は、そのまま有効である。

**補足（本番への含み）：** 本番では、GPUを使うprocessがないときもnvidia-smiはexit 0で終わるので、この誤判定は起きない。ただし、nvidia-smiがほかの理由で一時的に失敗した場合も、監視は止める（成功とは扱わない）。これは計画どおりの扱いであり、止まった場合は判定不能として扱い、限定した追加の1回の対象になる（計画書§6）。

### 296.4 run testの再実行のコマンド（commitの後）

```bash
cd /mnt/data/3d_projects/models/Stage5
D=../docs/stage5/s5-19
R=../.tmp/log_$(date +%y%m%d)_s296_pilot_run_test.log
if [ -e "${R}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not run"
elif ! printf '%s\n' \
  "6a9e66c1fb6f9bdbfba3cff7f4bf8f9ec7f2d76c7ea6ffd20ae970c7a3ad025f  ${D}/stage5_s5_19_s19_9_pilot_run.sh" \
  "ed9e5b83f10dfa6c096c5d1129134a989f4d2fab5df46d9d803b187039ba355c  ${D}/stage5_s5_19_s19_9_pilot_run_test.sh" \
  "777fb4e26f9e94099f6be0ba754efe22e4a9dc5c0ada65e458ad0e65ec5ca417  ${D}/stage5_s5_19_s19_9_pilot_check.py" \
  "19b6de99b4ecd5bdca3028fd352542d7bb9bc779fb6296f26c7f0b1b89d8c1e4  ${D}/stage5_s5_19_s19_9_pilot_compare.py" \
  "e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577  ${D}/stage5_s5_19_s19_8_lib.sh" \
  | sha256sum -c --quiet; then echo "files differ; not run"
else
  bash ${D}/stage5_s5_19_s19_9_pilot_run_test.sh > "${R}" 2>&1; echo "exit=$?" >> "${R}"; tail -n 2 "${R}"
  echo "== tree after the test (expected: clean)"; git status --porcelain --untracked-files=all; echo "(end)"
fi
```

**期待する結果：** `run_test: 53 passed, 0 failed`と`exit=0`、作業ツリーはclean。2〜3分かかる見込みである。

P1の実行、段階IIの正式の実行、GPUの使用は、どれも未承認である。既存の留保とinternal_testの封印を維持する。

## 297. P1の合成検査の結果（すべて通過）、P1の実行手順、監査と実行承認の依頼（2026-11-10 JST）

§296.4を実機で実行した。**run testは53件すべて通った（exit 0）。** §295のcheck test 69件と合わせて、P1の合成検査はすべて通過した。本チャットはログ2本を全文で照合した。

| ログ | SHA-256 | 内容 |
| --- | --- | --- |
| `.tmp/log_261110_s296_commit.log` | `a2e9fb9575781859aa92d5438784c9f5050147a9ae051f2f86d7caacc3e88e8a` | commit `6c1e9826267a8953725be5af36af3a9026461184`（親`4c59a42`）。3ファイル、run testのhashはOK、clean、exit 0 |
| `.tmp/log_261110_s296_pilot_run_test.log` | `ccdeac96cf225d38d10b48a72f5e19adc06d237ad901365ccc85f6404df4d6ee` | `pass`が53行、FAILは0行。`run_test: 53 passed, 0 failed`、exit 0 |

**確認したこと：**
- run testのログには、`setsid sleep 6081`が強制終了されたという行が1行ある。これは、外部のprocessのcaseでテストが起動した外部のprocessを、テスト自身が後始末で止めた表示である。`external:external_untouched`（監視の停止の後も、外部のprocessは生きていた）が通った後に出ている。
- 外部のprocess、監視の失敗、GPU 90%超、RAM 20%未満、上限、片方の失敗のそれぞれで、所有するprocess群だけが止まり、残らないことが通った。
- launcherの区間に取出しが入らないこと、追加の1回の流れも通った。

テストの後の作業ツリーは、本チャットが現在のHEAD `6c1e982`で、cleanであることを確かめた。

### 297.1 P1の実行手順（承認されたら実行）

**前提：**
- 管理側の承認を同期し、文書をcommitしてから実行する。作業ツリーがcleanであること。
- 正式の段階IIはまだ実行しない。正式のRUN_ROOTには触れない（pilotは別のprivateのroot `s5_19_pilot_parallel`を使う）。
- GPUを使うほかの作業、入力の更新、文書の編集とcommitを、並行させない。
- 切れない端末（tmuxなど）で実行する。
- **時間（§292.5で了承済み）：** 経過時間の枠は通常最大4.5時間（逐次2 run×90分＋並列のgroup 90分）。見込みは1.5〜2時間である。前後の処理と回収の猶予は別。
- 実行は1回だけで、自動の再実行はしない。追加の1回（`retry_parallel`）は、判定が`retry_eligible: true`の場合に限り、改めて手順を出して承認を受ける。

```bash
cd /mnt/data/3d_projects/models/Stage5
D=../docs/stage5/s5-19
L=../.tmp/log_$(date +%y%m%d)_s297_pilot.log
if [ -e "${L}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not started"
elif ! printf '%s\n' \
  "6a9e66c1fb6f9bdbfba3cff7f4bf8f9ec7f2d76c7ea6ffd20ae970c7a3ad025f  ${D}/stage5_s5_19_s19_9_pilot_run.sh" \
  "19b6de99b4ecd5bdca3028fd352542d7bb9bc779fb6296f26c7f0b1b89d8c1e4  ${D}/stage5_s5_19_s19_9_pilot_compare.py" \
  "777fb4e26f9e94099f6be0ba754efe22e4a9dc5c0ada65e458ad0e65ec5ca417  ${D}/stage5_s5_19_s19_9_pilot_check.py" \
  "5fb707a6af683f31d7d1044db8eb28a52a5d19aff397afe6e4a7c789c9ab8d65  ${D}/stage5_s5_19_s19_9_extract.py" \
  "773319a13777d58cb34295e58db5b9559cf1305fd5ddfbca10a2a50c591816a5  ${D}/stage5_s5_19_s19_9_check.py" \
  "5da029cb3a2fc9ecaaa166f6fd0388273eb7f508c9f438209685744d8f3a0848  ${D}/stage5_s5_19_s19_8_check.py" \
  "e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577  ${D}/stage5_s5_19_s19_8_lib.sh" \
  "145ef6a7021befff885af6cf291f104ac5fc01acac928a10c161bb8e83941fd0  ${D}/stage5_s5_19_s19_8_e4_record.py" \
  "811e0a4e6f32f3ce2a4295d65cce9b6f66062a6e3c6c5df39d52b29b029e9e6d  ${D}/stage5_s5_19_s19_7_lib.sh" \
  "c93a29223bec59a072c3003c55c1380c595ee1d7a8e6fdac06e41502203f5791  ${D}/stage5_s5_19_s19_6_check.py" \
  "b85c09cd761165acb9efb6e87f7318d46a0ea99f53423a8a44c71eb494674b3d  ${D}/stage5_s5_19_s19_7_check.py" \
  | sha256sum -c --quiet; then echo "outer tools differ; not started"
else
  bash ${D}/stage5_s5_19_s19_9_pilot_run.sh pilot --approved 7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690 > "${L}" 2>&1
  echo "exit=$?" >> "${L}"; tail -n 5 "${L}"
fi
```

**期待する結果：**
- ログに`== S19-9 pilot pilot: every launcher, check and both gates passed; verdict written`の行があり、最後の行が`exit=0`である。
- 判定（`verdict.json`の内容）がログに出る。判定が「逐次に戻る」や「判定不能」でも、exitは0になる。exit 0は実行と判定の書込みが済んだことを示し、並列の採用を示すものではない。

**止まった場合：**
- 記録（共有のsessionと判定、privateのrootとログ）を保持する。
- 自動の再実行はしない。
- ログのpathを提出してほしい。

**提出してほしいもの：** ログのpath。本チャットが、ログ全文、session（監視の観測、launcherの区間、4つのrunの照合、比較、判定）を照合して報告する。その結果をもとに、計画書§9のとおり、P2へ進む候補とするか、逐次（段階II）に戻るかの判断をお願いする。

### 297.2 管理側への依頼

1. §295のコードと、§295〜297の合成検査の結果を監査してほしい。
2. §297.1の手順によるP1の1回の実行を承認するかを判断してほしい。時間予算は§292.5で了承済みである。

段階IIの正式の実行、P2、本番の並列は、どれも未承認である。既存の留保とinternal_testの封印を維持する。

## 298. 管理回答：S295〜297とP1実装の監査（2026-11-10 JST）

### 298.1 結論と確認範囲

**§297.1によるP1のGPU実行承認は保留する。** 以下P1-R1〜R3を修正し、合成再検査・更新hash・具体手順を提出して再監査を受ける。時間予算の了承は維持する。

［コード・記録］§295〜297、pilotのrun・compare・check・関連合成検査、再利用するprocess管理lib、固定trainerのgroup記録を静的に確認した。check test69件・run test53件の成功とexit 0を確認し、両ログのhashは報告値と一致した。§297.1の実行用11ツールのhashも現在値と一致し、Python構文・shell構文に問題は認めなかった。今回GPU・学習・private入力読取り・合成テストの再実行は行っていない。

§296の偽nvidia-smiの成功時exitを修正した対応は妥当であり、現在の合成結果を否定するものではない。ただし偽launcherがGPU登録を0.5秒遅らせる構成では、下記の起動時競合を検証できていない。合成成功を本番監視の全経路の成立確認と解釈しない。

### 298.2 P1-R1：起動時の所有PGID照合の競合を解消する

`pilot_run.sh`の`monitor_loop`は、GPU process一覧の取得前に`owned_pgids.txt`を読み、そのsnapshotで判定する。一方`launch`は`s7_start`で実際に子を起動した後にPGIDを追記する。したがって、監視が古い所有一覧を読んだ後に子がGPUへ現れると、正規のpilot processでも外部processとして停止し得る。PGID自体は取得できるため、現在の「PGIDが空なら0.5秒後に再照合」では救済されない。

**修正：** 所有登録とGPU使用開始の順序を保証する起動handshake、または新規PGIDの照合を登録完了と同期する方式を採る。単に全未知PIDを一定時間許す方式にはしない。現在動作中の所有群と過去の終了済み群を区別し、古いPGIDを無期限に許可しない。PID消失時の再queryでは、nvidia-smi失敗と「正常に取得した一覧からPIDが消えた」を分けること。現状のpipelineの偽だけでは両者を区別できない。

**合成条件：** GPU登録遅延なし、所有一覧の読取り直後に子が現れる順序、並列の2つ目の起動、片側終了後、真の外部PID、再query失敗を明示的に再現する。正規の子を外部扱いせず、実際の外部process・監視不能は停止することを確認する。

### 298.3 P1-R2：両process群へ先に停止信号を送り、回収を共有期限で行う

`stop_owned`は各群について`s7_stop(..., 60)`を順に呼ぶ。`s7_stop`はTERM送信後に最大60秒待ってKILLするため、先頭群がTERMを無視すると、もう一方はその待機中もGPU処理を続ける。両群を停止するという計画に対し、資源超過・外部競合・片側失敗時の停止が最大で約1群分遅れる。

**修正：** 停止開始時に所有する稼働中の全群へTERMを送り、その後共通の猶予期限まで監視し、残存群だけにKILLを送って回収する。通常終了後に子processが残る分岐も含め、片方の回収待ちで他方への停止判断を遅らせない。対象は所有を確認した群に限り、外部processへ信号を送らない。既存共通libを変えずpilot側で実装してよい。

停止したlauncherの区間は現在`stop_owned`の前の時刻で終了しており、回収完了までの時間ではない。成功時の速度比較には使用しないとしても、停止検出・TERM・KILL・回収完了を区別し、記録の名称と計測範囲を一致させること。

**合成条件：** 両方または先頭群がTERMを無視するcaseを加え、2群へのTERMが同じ停止開始時点で送られること、共通期限後に残存群だけがKILLされること、外部群が生存していること、回収後に所有processが残らないことを確認する。

### 298.4 P1-R3：絶対差分岐の閾値と集計を分離する

`pilot_compare.py`の`difference`は分母1e-12未満で絶対差を返すが、`compare_condition`はその値を相対差と同じ配列・maxに混ぜ、最終的にすべてを`WARNING=1e-3`で判定する。計画の絶対差条件`|a−b|≤1e-12`が実装されていない。例えば汎用比較として−9e-13と9e-13を与えると絶対差1.8e-12で条件外だが、現在は警戒値を超えない。また絶対差と相対差の混合median/p95は単一の意味を持たない。

**修正：** 比較ごとに分岐に対応する閾値で判定し、相対差・絶対差の最大／分布を分離する。loss・sum_s・normなど非負を前提とする量は負値も不正値として扱い、一般の差分関数の境界検査と分ける。group件数は両側が同じだけでなく、宣言された`train.groups`とgroup_recordsの長さ・indexが整合することを確認し、両側で同じように欠落した配列を成功にしない。

**合成条件：** 絶対差の境界ちょうど／超過、相対差の境界、絶対差と相対差が混在する分布、両側で同じgroup欠落、不正な負値を加える。正当な分母0・未更新groupのnorm None除外は維持する。数値の警戒値は同等性の証明ではなく、超過時は結果を保持して判定不能とする既定方針を維持する。

### 298.5 計測記録の補足と次の提出

監視はGPU processの`used_memory`を取得するが、共有sampleにはprocess別の値を保存せず、合計device使用量とapps件数を保存している。計画で要求したprocess別使用量は、PIDと所有runの対応を含む数値記録として残すか、取得・記録していない範囲を明示して補う。また`/proc`の読取り失敗を一律0へ置き換えた値と、実測0を区別する。disk_found=0を記録できる点は維持し、観測できなかったI/Oを計測済みとしない。

実装チャットはP1-R1〜R3と計測記録の補足をコード・計画・管理書へ反映し、回帰と追加の合成結果、更新hash、具体手順を提出する。§297.1の旧hash付きコマンドは実行しない。retry_parallelも含め、GPU実行は再監査まで保留する。

**追加のユーザー判断は現時点では不要。** 通常最大4.5時間・限定追加1回込み最大6時間の経過時間枠は了承済みであり、再了承を求めない。正式run保持、本番並列・P2・段階II正式実行の未承認、残り360epochを段階II完了時に判断する方針、既存留保とinternal_test封印を維持する。

## 299. §298の同期、P1-R1〜R3と計測記録の補足の修正、合成検査の手順（2026-11-10 JST）

§298の監査を同期し、指摘のP1-R1〜R3と§298.5の計測記録の補足を、外側の5ファイルと計画書（版4）に反映した。`Stage5/`のsource、pins、候補一覧、閾値、期待値、時間予算は変えていない。本チャットでは構文の確認（`py_compile`、`bash -n`）だけを行い、合成検査は実機での実行を依頼する（§299.6）。**§297.1の旧hashのコマンドは実行しない。**

### 299.1 P1-R1：起動のhandshakeと、所有の記録を読む順序（`pilot_run.sh`）

- **起動のhandshake：** `launch`は、launcherを`bash -c 'while [ ! -e "$1" ]; …; exec "$@"'`で包んで起動する。privateのログdirの合図ファイル（`go_<phase>_<name>`）ができるまで、launcherは`exec`されない。外側は、process群（PGID）を所有の記録に書いてから合図ファイルを作る。したがって、GPUに現れるprocessの群は、その前に必ず登録されている。
- **所有の記録：** `owned_pgids.txt`の行は`pgid phase name 登録時刻 終了時刻|-`。追加も終了時刻の記入も、一時ファイルに書いて`mv`で全体を置き換える（監視が書きかけを読まない）。launcherが終わり群に残りがなければ、その秒を終了時刻とする。
- **監視の順序：** `--query-gpu`、時刻t1、`--query-compute-apps`（失敗は`monitor_failure`）の後に、所有の記録を読む。許すのは、終了時刻が`-`の群か、終了時刻≥t1の群だけである。終了した群を後の一覧で許すことはない。
- **PIDのprocessが見つからないとき：** 0.5秒後に`--query-compute-apps=pid`を取り直す。取り直しの失敗は`monitor_failure`。正常に取れた一覧から消えていれば、そのPIDは数えない。まだ一覧にあって群が分からなければ`monitor_failure`。旧版のpipeline（`|| echo failed`）は使わない。

### 299.2 P1-R2：同時のTERMと共通の期限（`pilot_run.sh`）

- `stop_groups`（pilot側の新しい関数。共通libの`s7_stop`は変えず、使わない）：対象のすべての群に同時にTERMを送り、TERMの秒から`GRACE_SECONDS`（60秒）の共通の期限まで0.2秒ごとに見る。期限の後に残った群だけにKILLを送り、最大10秒で回収を確かめる。
- 対象：稼働中の所有launcherの群と、launcherが終わった後にprocessが残った群（`processes_left_*`。旧版のように1群ずつ`s7_stop`で待たず、同じ停止に入れる）。外部のprocessには信号を送らない。
- `stops.txt`（共有）：群ごとに`phase name 理由 detected= term= kill=(秒|-) collected= left=`。
- 止めたlauncherの区間は、起動から回収完了（`collected`）までとし、exit 255で`launchers.txt`に記録する（旧版は検出の時刻で終えていた）。

### 299.3 P1-R3：分岐ごとの閾値と集計（`pilot_compare.py`、schema `s5_19_pilot_compare_v2`）

- `difference`（一般の差、符号は問わない）：相対差の分岐（max(|a|,|b|)≥1e-12）と絶対差の分岐（未満）。例えば−9e-13と9e-13は絶対差1.8e-12で、警戒値1e-12を超える。
- `measured`：loss、`sum_s`、勾配のnormの比較。負の値は比較できないもの（`*_not_finite_or_negative`、判定不能）とする。両側が同じ負の値でも同じ。
- 警戒値：相対差は1e-3、絶対差は1e-12。`warning_exceeded`は、train／validationのlossの差がそれぞれの分岐の警戒値を超えたか、groupの量のどちらかの分岐で超えた件数が1以上のとき。
- 集計：`sum_s`と`grad_norm`のそれぞれで、`relative`と`absolute`を分け、`count`、`max`、`median`、`p95`、`exceeded`を出す。混ぜた分布は出さない。正当なnormのNoneの除外（両側`sum_z == 0`かつ未更新）は維持。
- group件数：両側の`train.groups`が整数で、ともに`group_records`の長さと一致すること（`train.group_records_count`）。両側で同じように欠けた配列は前提の不一致になる。`index`が0から順であることの照合は維持。

**補足：** loss・`sum_s`・normは非負なので、それらの比較で絶対差の分岐に入る場合（両側とも1e-12未満）、差は必ず1e-12未満になり、絶対差の警戒値を超えることはない。閾値の実装は、一般の差の関数としての境界（合成で確認）と、分岐ごとの判定・集計の分離を満たすものである。

### 299.4 §298.5：計測記録の補足（`pilot_run.sh`、`pilot_check.py`）

- 監視の観測の行に`owned_read_failures`と`procs`を加えた（`procs=PID:PGID:MiB,…`、なければ`-`）。`procs`の件数は`apps`と一致する。
- process群のRSS・`read_bytes`・`write_bytes`で`/proc`を読めなかった値は、0として足さず件数に数える。合計はその分だけの下限である。
- 判定（`verdict.json`の`resources`）に次を加えた。
  - `gpu_process_max_mib`：runごと（`sequential_C0`など、所有の記録で対応付け）に、同じ観測点のそのrunのprocessの合計の最大。所有の記録にない群は`external`。
  - `owned_read_failures`：失敗のあった観測の数と、失敗の合計。
- 読めない行、`procs`の形式の誤り、件数の不一致、所有の記録の形式の誤りは、例外（判定を書かない）とする。`disk_found`の扱いは維持する。
- 閾値、判定の順序、採否の基準は変えていない。読取り失敗の件数は記録だけで、判定には使わない。

### 299.5 合成検査の追加

**check test（69件→87件見込み）：**
- 分岐ごとの集計（キー、混ぜないこと）
- 絶対差のちょうど1e-12（超えない）と−9e-13／9e-13（超える）、相対差の境界
- 一般の差は負を許し、`measured`は負を拒むこと
- 両側の同じ負の値、validation lossの負の値
- `train.groups`と件数の不一致、両側で同じgroupの欠落
- runごとのGPU使用量の最大、外部の群の表示、読取り失敗の件数
- `procs`の形式の誤り、`apps`との不一致、欠落、所有の記録の形式の誤り
- 既存のcaseはキーの名前（`relative.count`など）とschema v2に合わせた

**run test（53件→73件見込み）：** 差し替える行を9行にした（`GRACE_SECONDS=60`→2を追加）。
- 偽のlauncherは、開始時に自分の群が所有の記録にあるか（handshake）を書く。
- GPUへの登録の遅れなし（`immediate_gpu`）
- 一覧の取得中に2つの並列launcherが登録・起動する順序（偽のnvidia-smiが一覧を1.5秒遅らせる。旧版の順序なら外部扱いになる）
- 片方（C2-3）がすぐ終わった後、もう片方が続く（`apps=1`）
- 真の外部PID（既存）：同じ秒のTERM、KILLなし
- 存在しないPIDが一覧から消える（数えない）、まだ一覧にある（`monitor_failure`）、取り直しの失敗（`monitor_failure`）
- 先頭の群だけがTERMを無視（同じTERM、先頭だけKILL、KILLはTERMの2秒後以降、区間は回収の秒まで）
- 両方がTERMを無視し外部のprocessあり（同じTERM、同じKILL、残り0、外部は生存）
- 成功のときの観測の行の`procs`、所有の記録の終了時刻

### 299.6 合成検査のコマンド（commitの後）

| ファイル | SHA-256 |
| --- | --- |
| `stage5_s5_19_s19_9_pilot_run.sh` | `d21602ca990322360dad21c1be53c0273613bdb0e4da6396db95f0dc1235e8c5` |
| `stage5_s5_19_s19_9_pilot_compare.py` | `573dd80d28c24d20e90556ea2624c1b3fa5906ba9a4fff1f27349bc0ce3b9e6b` |
| `stage5_s5_19_s19_9_pilot_check.py` | `c1f9286be0407393ae9fa9bd06c53594735e78ff26eb11cc41f3f271747a5051` |
| `stage5_s5_19_s19_9_pilot_check_test.py` | `00b1dc92514f5953faabf4754a4f1739eefee97b5a19a4d9871ceb29d9fe59b5` |
| `stage5_s5_19_s19_9_pilot_run_test.sh` | `18b268509a90f90ba099d2e8037b218045f19dcc77baa46bdf70f924387c6913` |
| `stage5_s5_19_s19_9_parallel_pilot_plan.md`（版4） | `da97f3a8da6df7cd389f540a65c31e5be649ecc510c8eb4143b4870ea7fd55ec` |

```bash
cd /mnt/data/3d_projects/models/Stage5
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
D=../docs/stage5/s5-19
C=../.tmp/log_$(date +%y%m%d)_s299_pilot_check_test.log
R=../.tmp/log_$(date +%y%m%d)_s299_pilot_run_test.log
if [ -e "${C}" ] || [ -e "${R}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not run"
elif ! printf '%s\n' \
  "d21602ca990322360dad21c1be53c0273613bdb0e4da6396db95f0dc1235e8c5  ${D}/stage5_s5_19_s19_9_pilot_run.sh" \
  "573dd80d28c24d20e90556ea2624c1b3fa5906ba9a4fff1f27349bc0ce3b9e6b  ${D}/stage5_s5_19_s19_9_pilot_compare.py" \
  "c1f9286be0407393ae9fa9bd06c53594735e78ff26eb11cc41f3f271747a5051  ${D}/stage5_s5_19_s19_9_pilot_check.py" \
  "00b1dc92514f5953faabf4754a4f1739eefee97b5a19a4d9871ceb29d9fe59b5  ${D}/stage5_s5_19_s19_9_pilot_check_test.py" \
  "18b268509a90f90ba099d2e8037b218045f19dcc77baa46bdf70f924387c6913  ${D}/stage5_s5_19_s19_9_pilot_run_test.sh" \
  "5fb707a6af683f31d7d1044db8eb28a52a5d19aff397afe6e4a7c789c9ab8d65  ${D}/stage5_s5_19_s19_9_extract.py" \
  "773319a13777d58cb34295e58db5b9559cf1305fd5ddfbca10a2a50c591816a5  ${D}/stage5_s5_19_s19_9_check.py" \
  "5da029cb3a2fc9ecaaa166f6fd0388273eb7f508c9f438209685744d8f3a0848  ${D}/stage5_s5_19_s19_8_check.py" \
  "e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577  ${D}/stage5_s5_19_s19_8_lib.sh" \
  "811e0a4e6f32f3ce2a4295d65cce9b6f66062a6e3c6c5df39d52b29b029e9e6d  ${D}/stage5_s5_19_s19_7_lib.sh" \
  | sha256sum -c --quiet; then echo "files differ; not run"
else
  "${PY}" -I ${D}/stage5_s5_19_s19_9_pilot_check_test.py > "${C}" 2>&1; echo "exit=$?" >> "${C}"; tail -n 2 "${C}"
  bash ${D}/stage5_s5_19_s19_9_pilot_run_test.sh > "${R}" 2>&1; echo "exit=$?" >> "${R}"; tail -n 2 "${R}"
  echo "== tree after the tests (expected: clean)"; git status --porcelain --untracked-files=all; echo "(end)"
fi
```

**期待する結果：** check testは`"cases": 87, "failed": 0`、run testは`run_test: 73 passed, 0 failed`、どちらも`exit=0`、作業ツリーはclean。件数は本チャットの静的な数え上げで、実行のログで確かめる。run testは、TERMを無視するcaseと上限のcaseが加わったため、4〜6分かかる見込みである。

### 299.7 管理側への依頼

1. §299.1〜299.4の修正（コード、計画書版4）を監査してほしい。
2. 合成検査の結果（§299.6）を提出した後に、P1の実行手順（更新したhash）を出す。P1の実行、`retry_parallel`、段階IIの正式の実行、P2、本番の並列は、どれも未承認である。既存の留保とinternal_testの封印を維持する。

## 300. §299の合成検査の結果（すべて通過）、P1の実行手順（更新したhash）、再監査と実行承認の依頼（2026-11-10 JST）

§299.6を実機で実行した。**check test 87件、run test 73件がすべて通った（どちらもexit 0）。** 件数は§299.5の見込みと一致した。本チャットはログ3本を全文で照合した。

| ログ | SHA-256 | 内容 |
| --- | --- | --- |
| `.tmp/log_261110_s299_commit.log` | `dbfe3b0560366d1966044c3d39f4f8ff496ea1cd0382a663c75564d367756274` | commit `6239392962cdd1c231ddcced358eb66c6abc0d10`（親`b934449`）。9ファイル、6ファイルのhashはOK、clean、exit 0 |
| `.tmp/log_261110_s299_pilot_check_test.log` | `ce1d602c5f090a1e30aea3160b790b9004f27edd8d21fe358b4905973aa0b3ab` | `"cases": 87, "failed": 0`、exit 0 |
| `.tmp/log_261110_s299_pilot_run_test.log` | `92612f4718c487896d9bf7f5a9bf01863642ed7546573e78626ab0408fd43847` | `pass`が73行、FAILは0行。`run_test: 73 passed, 0 failed`、exit 0 |

**確認したこと：**
- 9行だけが異なる複製で実行された（`copy:exactly_the_nine_lines_differ`）。
- **P1-R1：** 4つのlauncherはすべて、自分の群が所有として記録された後に始まった（`pass:handshake_registered_before_start`）。GPUへの登録の遅れなし、一覧の取得中の2つの起動、片方の終了後のいずれも、外部扱いにならずに通った。真の外部PIDは停止した。存在しないPIDは、一覧から消えれば数えず、まだ一覧にあれば、または取り直しが失敗すれば`monitor_failure`で停止した。
- **P1-R2：** 先頭の群だけがTERMを無視したcaseでは、2群へのTERMが同じ秒で、KILLは先頭の群だけ、TERMの2秒（試験の期限）後以降だった。両方の区間は回収の秒で終わった。両方が無視したcaseでは、同じ秒のTERMと同じ秒のKILLで、残りは0、外部のprocessは生きていた。
- **P1-R3と§298.5：** 分岐ごとの境界（絶対差ちょうど1e-12は超えず、1.8e-12は超える）、負の値、`train.groups`との不一致、両側で同じgroupの欠落、processごとのGPU使用量の最大、読取り失敗の件数、`procs`の形式の誤りが、すべて想定どおりだった。
- run testのログには、`setsid sleep 6081`と`setsid sleep 6082`が強制終了されたという行が1行ずつある。これは、外部のprocessの2つのcaseでテストが起動した外部のprocessを、`external_untouched`（停止の後も生きていた）が通った後に、テスト自身が後始末で止めた表示である。

テストの後の作業ツリーは、本チャットが現在のHEAD `6239392`で、cleanであることを確かめた。

### 300.1 P1の実行手順（承認されたら実行。§297.1に代わる）

**前提：** §297.1と同じである。
- 管理側の承認を同期し、文書をcommitしてから実行する。作業ツリーがcleanであること。
- 正式のRUN_ROOTには触れない（pilotは別のprivateのroot `s5_19_pilot_parallel`を使う）。
- GPUを使うほかの作業、入力の更新、文書の編集とcommitを、並行させない。切れない端末（tmuxなど）で実行する。
- **時間（§292.5で了承済み）：** 経過時間の枠は通常最大4.5時間。見込みは1.5〜2時間。前後の処理と回収の猶予は別。
- 実行は1回だけで、自動の再実行はしない。`retry_parallel`は、判定が`retry_eligible: true`の場合に限り、改めて手順を出して承認を受ける。

```bash
cd /mnt/data/3d_projects/models/Stage5
D=../docs/stage5/s5-19
L=../.tmp/log_$(date +%y%m%d)_s300_pilot.log
if [ -e "${L}" ]; then echo "log exists; refusing to overwrite"
elif [ -n "$(git status --porcelain --untracked-files=all)" ]; then echo "not clean; not started"
elif ! printf '%s\n' \
  "d21602ca990322360dad21c1be53c0273613bdb0e4da6396db95f0dc1235e8c5  ${D}/stage5_s5_19_s19_9_pilot_run.sh" \
  "573dd80d28c24d20e90556ea2624c1b3fa5906ba9a4fff1f27349bc0ce3b9e6b  ${D}/stage5_s5_19_s19_9_pilot_compare.py" \
  "c1f9286be0407393ae9fa9bd06c53594735e78ff26eb11cc41f3f271747a5051  ${D}/stage5_s5_19_s19_9_pilot_check.py" \
  "5fb707a6af683f31d7d1044db8eb28a52a5d19aff397afe6e4a7c789c9ab8d65  ${D}/stage5_s5_19_s19_9_extract.py" \
  "773319a13777d58cb34295e58db5b9559cf1305fd5ddfbca10a2a50c591816a5  ${D}/stage5_s5_19_s19_9_check.py" \
  "5da029cb3a2fc9ecaaa166f6fd0388273eb7f508c9f438209685744d8f3a0848  ${D}/stage5_s5_19_s19_8_check.py" \
  "e7dccba33c8f13576dbd302535a7b554991b55403f2a05d82e4663082cdfd577  ${D}/stage5_s5_19_s19_8_lib.sh" \
  "145ef6a7021befff885af6cf291f104ac5fc01acac928a10c161bb8e83941fd0  ${D}/stage5_s5_19_s19_8_e4_record.py" \
  "811e0a4e6f32f3ce2a4295d65cce9b6f66062a6e3c6c5df39d52b29b029e9e6d  ${D}/stage5_s5_19_s19_7_lib.sh" \
  "c93a29223bec59a072c3003c55c1380c595ee1d7a8e6fdac06e41502203f5791  ${D}/stage5_s5_19_s19_6_check.py" \
  "b85c09cd761165acb9efb6e87f7318d46a0ea99f53423a8a44c71eb494674b3d  ${D}/stage5_s5_19_s19_7_check.py" \
  | sha256sum -c --quiet; then echo "outer tools differ; not started"
else
  bash ${D}/stage5_s5_19_s19_9_pilot_run.sh pilot --approved 7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690 > "${L}" 2>&1
  echo "exit=$?" >> "${L}"; tail -n 5 "${L}"
fi
```

**期待する結果：** §297.1と同じである。ログに`== S19-9 pilot pilot: every launcher, check and both gates passed; verdict written`の行があり、最後の行が`exit=0`。判定（`verdict.json`）がログに出る。判定が「逐次に戻る」や「判定不能」でもexitは0で、exit 0は並列の採用を示さない。判定の`resources`には、§299.4の`gpu_process_max_mib`と`owned_read_failures`が加わる。

**止まった場合：** 記録（共有のsession、`stops.txt`、判定、privateのrootとログ）を保持し、自動の再実行はしない。ログのpathを提出してほしい。

### 300.2 管理側への依頼

1. §299の修正と、§300の合成検査の結果を再監査してほしい。
2. §300.1の手順によるP1の1回の実行を承認するかを判断してほしい。時間予算は§292.5で了承済みである。

§297.1の旧hashのコマンドは使わない。段階IIの正式の実行、P2、本番の並列は、どれも未承認である。既存の留保とinternal_testの封印を維持する。

## 301. 管理回答：S299〜S300再監査、修正受入とP1の1回の実行承認（2026-11-11 JST）

### 301.1 結論と監査範囲

**§299の修正と§300の合成検査結果を受け入れ、§300.1によるP1の1回のGPU実行を承認する。** §298の実行保留を、この限定した範囲で解除する。ユーザーの確認により、今回の監査対象はS301ではなくS300である。

［コード・記録］計画書版4、pilotのrun・compare・checkと関連合成検査、§298の修正要求、§299〜300を照合した。提出された3ログのSHA-256は§300の記載と一致し、check testは87件・失敗0、run testは73件・失敗0、いずれもexit 0を確認した。§300.1の実行用11ツールのSHA-256は現在のファイルとすべて一致し、対象Pythonの構文解析とshellの構文検査も通過した。

今回は静的監査と共有ログの確認であり、合成検査の再実行、GPU実行、学習、private入力の読取りは行っていない。合成成功は実機の速度改善・数値一致・全条件の並列成立を証明するものではない。

### 301.2 前回指摘への判定

| 項目 | 確認内容 | 判定 |
| --- | --- | --- |
| P1-R1：所有PGID照合 | 所有登録後に合図を出す起動handshake、GPU一覧取得後の所有記録読取り、終了時刻による過去の群の除外を確認。PID消失と再query失敗を分離。GPU即時登録・一覧取得中の起動・片側終了・真の外部PID・再query失敗の合成結果を確認 | 修正受入 |
| P1-R2：複数群の停止 | 全所有群へ先にTERMを送り、共通60秒の猶予後に残存群だけKILLする構造を確認。停止記録は検出・TERM・KILL・回収確認時刻と残存数を保持。合成では猶予を2秒に置換し、片側／両側のTERM無視、外部群の生存、停止したlauncherの区間を確認 | 修正受入 |
| P1-R3：数値比較 | 相対差1e-3と絶対差1e-12の閾値・分布を分離。非負の測定量の負値を拒否し、両側のgroup配列を宣言件数・indexと照合。境界値、負値、両側で同じgroup欠落の合成結果を確認 | 修正受入 |
| §298.5：計測記録 | 観測ごとのPID・PGID・GPU MiBとrun別最大値、RSS・I/Oの読取り失敗件数を記録。読取り失敗を実測0と同一視しない構造を確認 | 補足受入 |

run test内の外部processの強制終了表示2件は、外部群の生存確認後にテスト自身が行う後始末に対応する。これをpilotが外部processを停止した記録とは扱わない。今回の修正範囲について、P1着手を妨げる追加の指摘は認めなかった。

### 301.3 承認範囲と実行条件

1. **実装チャットは本回答を管理書と計画書の現行状態へ同期し、文書をcommitしてcleanを確認する。** その後、更新済みhashを含む§300.1の手順を使う。旧§297.1のコマンドは使わない。コードが変わった場合は今回のhash照合結果を流用しない。
2. 対象はC0・C2-3、seed 42、新規開始からepoch 1までの逐次2 runと2並列の比較1回のみ。正式RUN_ROOT・既存9 run・固定Stage5ソース・pinsは保持し、専用private領域を使う。実行中は別GPU作業、入力更新、文書編集・commitを行わない。
3. 通常の経過時間枠は了承済みの最大4.5時間とし、前後の処理・回収猶予は別とする。限定追加込み最大6時間という予算の了承は維持するが、**retry_parallelの実行承認は今回含めない。** 停止時は記録を保持し、結果・原因を提出する。自動再実行はしない。
4. 完了後は共有ログ、session、verdict、資源・時間・数値比較・推定した処理区間の重なりを提出する。exit 0だけで並列採用とは判断しない。5秒間隔の観測、読取り失敗による下限値、処理区間推定の不確実性を維持して解釈する。
5. P1が候補判定となっても、P2や本番並列の承認へ自動的に進めない。正式段階IIの実行保留、残り360epochを段階II完了時に判断する方針、既存留保とinternal_testの封印を維持する。

### 301.4 ユーザー判断

**今回のP1の1回の実行に関して、追加のユーザー判断は不要。** 時間予算は§292.5で了承済みであり、再了承を求めない。P1の実測後、P2の範囲・時間予算、本番並列の採用とPolicy改定など、新たな判断が必要になった時点で別途提示する。

## 302. P1の実行結果（判定：逐次に戻る）、段階IIの逐次への復帰と実行承認の依頼（2026-11-11 JST）

§301の承認に従い、文書をcommit（`bb9046b`、clean、exit 0）してから、§300.1の手順でP1を1回実行した。**両gate・4つのlauncher・照合がすべて通り、exit 0。判定は`return_to_sequential`（逐次に戻る）である。** 2並列では全体の完了時間が短くならなかった。本チャットはログ全文と共有のsessionを照合した。

| ログ | SHA-256 | 内容 |
| --- | --- | --- |
| `.tmp/log_261111_s301_commit.log` | `46ddfd2937699ae72482ca715cc56fd4505417f580d6cc806521a1c1e2fcd37a` | commit `bb9046b13853aebedc7b7b13d24573de43cf22bf`（親`b74ee68`）。3ファイル、実行用3ツールのhashはOK、clean、exit 0 |
| `.tmp/log_261111_s300_pilot.log` | `e0b1c001f5b6518a7e2c28a251673b55a61cb0f6852caaa23c8447903165fdcb` | session `20261110T155015Z_pilot`、15:50:15〜17:36:06 UTC（約1時間46分）、exit 0。判定の全文を含む |

### 302.1 実行の確認

- 実行用11ツールのhashは§300.1と一致。HEAD `bb9046b`、開始・終了gateともclean、Stage5の差はpins 1件、97件一致、pins・J-1・V1/V2/V3/E4/A-CMPは受入時のまま。
- 実行前のGPUは専有（使用量417〜419 MiB、process 0）。
- 4 runともexit 0、`phase1_run`の照合がok（`epoch_1_complete`）。逐次C0の終了とC2-3の開始は同じ秒で、重なりなし。並列の2つは同じ秒に開始。
- 停止なし（`stop_reason.txt`、`stops.txt`なし）。監視の1257の観測すべてで外部のprocessは0、`owned_read_failures`は0、`disk_found`はすべて1。`retry_eligible: false`。
- `owned_pgids.txt`の4群すべてに終了時刻があり、launcherの終了の秒と一致した。
- 共有のsessionに、privateのpathや性能値は含まれない（本チャットが確認）。

### 302.2 時間（launcherの区間）

| | C0 | C2-3 | 合計／group |
| --- | --- | --- | --- |
| 逐次 | 1581 s | 1559 s | 合計 3140 s |
| 2並列 | 3207 s | 3186 s | group 3207 s |
| 遅れ率 f | **2.0285** | **2.0436** | |

- **短縮率 S＝3140÷3207＝0.9791（基準1.30）。** 遅れ率は両条件とも基準1.9を超えた。判定の理由は`speedup_under_1.30`、`slowdown_over_1.9:C0`、`slowdown_over_1.9:C2-3`。
- epochの内訳（逐次→並列）：学習はC0 1464→3014秒、C2-3 1443→2972秒（約2.06倍）。validationはC0 110→187秒、C2-3 110→208秒。保存は約2.8秒で変わらない。
- 区間の重なりの推定：学習どうしの重なり2971秒（C2-3の学習のほぼ全体）、validationどうし166秒。2つの学習は実際に同時に動いていた。不確実の扱いは`C0.validation|C2-3.save`と`C0.validation|C2-3.remainder`の2つ（短い区間）。

### 302.3 資源

| 項目 | 値 | 基準 |
| --- | --- | --- |
| デバイス全体のGPU使用量の最大（観測点） | 47.93 % | ≤90 % |
| 2 processのpeak reservedの合計 | 43.52 % | ≤90 % |
| RAMの空きの最小（観測点） | 78.59 % | ≥20 % |
| processごとのGPU使用量の最大 | C0 7444 MiB、C2-3 7748 MiB（逐次と並列で同じ） | 記録 |
| GPUの使用率（観測の平均、本チャットが`monitor.txt`から集計） | 逐次C0 97.4 %、逐次C2-3 97.6 %、並列 99.4 % | 記録 |
| CPUの使用率（`/proc/stat`の差分、16スレッドの全体） | 逐次 約6.7 %、並列 約12.9 % | 記録 |
| 所有process群のRSSの合計の最大 | 逐次 約2.5 GB、並列 約5.9 GB | 記録 |

資源の基準はすべて満たした。**逐次の1 runだけでGPUの使用率がほぼ100%であり、計算が律速している。** 2つ目のprocessは計算の時間を分け合うだけで、1 epochの時間がほぼ倍になった。GPUのメモリ（1 runあたり約7.5 GiB、総量の約23%）とCPU・RAM・diskには余裕があるが、それは並列化の効果にはつながらない。段階Iの実行中にユーザーが観測した「GPUのメモリの使用が少ない」ことは、この結果と整合する。メモリの余裕は、計算の余裕を意味しない。

### 302.4 数値の比較（参考。判定の理由にはなっていない）

前提（初期状態、artifact、identity、seed、入力の順序と件数、72 groupの対応）は両条件とも一致し、比較は有効だった。比較できない値（非有限、負、None）は0件。すべて相対差の分岐（絶対差の分岐は0件）。

| | C0 | C2-3 |
| --- | --- | --- |
| train lossの相対差 | 7.22e-4 | 2.23e-4 |
| validation lossの相対差 | 5.32e-3 | 1.34e-3 |
| `sum_s`：中央値／95%点／最大、1e-3超の件数 | 7.97e-4／1.06e-2／3.12e-2、33/72 | 6.54e-4／1.11e-2／2.50e-2、31/72 |
| 勾配のnorm：中央値／95%点／最大、1e-3超の件数 | 5.64e-3／0.146／0.241、56/72 | 4.17e-3／0.137／0.205、50/72 |

両条件とも警戒値を超えた（`warning_exceeded: true`）。判定の順序では、速度の基準（逐次に戻る）が数値の警戒（判定不能）より先に効くため、判定の理由には入っていない。

**解釈の範囲：** この差の原因が2並列であるとは言えない。Policy §7.2のとおり、custom opのbackwardはbitwiseの一致を保証せず、単独のrunどうし（逐次どうし）の揺らぎは測っていない。小さな差が更新を重ねて広がった可能性もある。本チャットは、追加の診断を提案しない（逐次に戻るため、並列の数値の妥当性を示す必要がない）。ただし、同じseedの逐次のrunどうしでもepoch 1で同じ程度の差が出るなら、seedの間の差を読むときの参考になり得る。扱いは管理側の判断に委ねる。

### 302.5 計画書§9による扱い：段階IIの逐次に戻る

P1は「速度の効果が足りない」（S＜1.30、f＞1.9）に当たるため、計画書§9のとおり、P2・本番の並列には進まず、逐次の段階IIに戻る。`retry_parallel`は対象外である（停止はなく、判定は無効ではない）。pilotのprivateのroot（4 run、各約45 MB）とsessionは保持し、正式のrunには使わない。正式のRUN_ROOTと段階Iの9 runには触れていない。

**段階IIの実行手順：** §291の手順をそのまま使う（§287.1の前提：作業ツリーがclean、tmuxなど切れない端末、並行のGPU作業・文書の編集とcommitをしない、1回だけ、自動の再実行なし、停止したら記録を保持）。phase2の外側の3ツール（`phase2_run.sh` `915b578a…a83c`、`phase2_extract.py` `63f2eee4…8822`、`phase2_check.py` `4769f62a…a662`）と共通の8ツールのhashは、§291の記載と現在のファイルで一致することを本チャットが確かめた（P1の修正はpilotのファイルだけで、phase2のツールは変わっていない）。ログの名前だけを`log_<日付>_s302_phase2.log`とする。時間予算は§284.6で了承済み（各run最大10.5時間、合計94.5時間、TERM後60秒でKILL、前後の処理・事後診断は別）。見込みは約74時間（§287）。

### 302.6 管理側への依頼

1. P1の結果（§302.1〜302.4）を受け入れ、計画書§9により2並列の検討を終えて逐次に戻ることを確認してほしい。
2. §302.4の数値の差の扱い（記録にとどめるか、別の診断を検討するか）を判断してほしい。
3. §288の保留の解除と、§291の手順による段階IIの1回の実行を承認するかを判断してほしい。

段階IIの実行、P2、本番の並列、段階III・IVは、どれも未承認である。既存の留保とinternal_testの封印を維持する。

## 303. 管理回答：S302のP1実測監査、逐次復帰と段階II実行承認（2026-11-11 JST）

### 303.1 監査結果と確認範囲

**P1の実測結果を受け入れ、計画書§9に従って2並列の検討を終了し、逐次の段階IIへ復帰する。** 今回の提出は合成検査ではなく、§301で承認したP1のGPU実行結果である。実行成功と並列採用の判断を分け、`exit=0`と`return_to_sequential`の併存を妥当と判断する。

［記録・コード］§302、提出ログ2本、共有session `20261110T155015Z_pilot`のverdict・compare・launcher・所有群・monitor・gate記録、§291の段階II手順と現行コードを照合した。両ログのSHA-256は§302と一致し、P1ログ内の読取り可能な43件のhash記録も現在の対応ファイルと一致した。§300.1と§291の実行用ツールは、それぞれ11件すべて記載hashと一致した。phase2のPython・shell構文も確認した。GPU・学習・private入力読取り・合成テストの再実行は行っていない。

- 4 launcherはexit 0、両gateの成功とclean、最終exit 0を確認。所有4群の終了時刻はlauncher記録と一致し、停止記録はない。
- launcher記録から逐次合計3140秒、並列group 3207秒、S=0.979108…、f(C0)=2.028463…、f(C2-3)=2.043618…を再計算し、報告値と一致した。S<1.30かつ両条件でf>1.9のため、逐次復帰が既定の判断となる。
- 1257観測で外部processと読取り失敗は0、disk_foundはすべて1。GPU使用量最大47.9345%、RAM空き最小78.5907%を再計算し、報告値と一致した。peak reserved合計43.518%の共有記録を確認。資源基準通過と速度基準不通過は矛盾しない。
- 両条件72 groupの比較が有効、invalid・mismatchは空、数値警戒値超過は両条件でtrue。速度判定が先に適用されるため、verdictの理由に数値警戒が入らないことも既定の判定順と整合する。`retry_eligible: false`であり、retry_parallelへは進まない。

### 303.2 解釈・表記の補足

§302.3の「計算が律速している」「計算の時間を分け合うだけ」は、今回の計測だけでは断定しない。**単独時からGPU使用率が高く、2並列では各runが約2倍に延び、今回の条件では並列化による時間短縮が得られなかった。GPU側の資源競合と整合するが、演算・メモリ帯域・実行スケジューリング等の内訳は未特定**とする。CPU・RAMの観測値やdisk_found=1だけで、すべてのI/O性能に余裕があるとも証明できない。この補足のための追加profileは依頼しない。

§302.2の重なりは、学習区間が約2971秒、validation区間が約166秒という**既存記録からの推定**として保持する。「実際に同時に動いていた」は2プロセスの学習区間が重なったことを指し、GPU kernelの同時実行・精密な重複時間を測定した意味にはしない。保存を含む区間の不確実性も維持する。

以上は結果の適用範囲を明確にする補足であり、速度基準による逐次復帰の結論を変更しない。実装チャットは管理書・計画書への同期時に、この表記も反映する。

### 303.3 §302.6の判断依頼への回答

| 依頼 | 管理回答 |
| --- | --- |
| 1. P1受入・逐次復帰 | **承認。** P1は有効な実測として受け入れ、今回の2並列案を終了する。P2・3並列・本番並列へは進まない。pilotの4 run・共有sessionを保持し、正式の成績やresume元へ混ぜない |
| 2. 数値差の扱い | **記録保持とし、今回は追加診断を開始しない。** 警戒値超過を許容差内・同等性成立と読み替えない。逐次対逐次の対照がないため、差を並列化に帰属させない。今後のseed間比較には実行時の非決定性も含まれ得るという留保を保持する。最終の結論が微小な差に依存する場合など、必要性が具体化した時点で範囲・終了条件・予算を固定した別調査を検討する |
| 3. 段階II実行 | **§288の保留を解除し、§291の手順による逐次の段階IIを1回承認。** P2-R1・P2-R2は§292で受入済みであり、残っていた並列案判断待ちを今回解消する |

### 303.4 段階IIの範囲・開始条件

実装チャットは本回答を管理書・並列pilot計画書の現行状態へ同期し、文書をcommitしてcleanを確認してから実行する。§291のhash付き手順を使い、ログ名だけを§302.5の `log_<日付>_s302_phase2.log` に変える。既存ログを上書きせず、GPU処理・入力変更・文書編集・commitを実行中に並行させない。

対象は正式のseed 42の9 runを、受入済みepoch 1からepoch 20へresumeする171epochのみ。固定順序はC0、C1-1、C2-1、C1-2、C2-2、C1-3、C2-3、C1-4、C2-4。開始前の段階I記録との照合、固定epoch 5/10/20の評価契約、終了記録の検査、予算・資源gateを維持する。pilotのrunをresumeしない。

時間予算は§284.6の**各run最大10.5時間・launcher合計94.5時間**を維持し、前後の抽出・照合・事後診断は別枠とする。TERM後60秒の回収手順を維持し、失敗・予算見積り超過・資源不足時は後続を停止して記録を提出する。自動再実行・上限延長・条件選別は行わない。完走時もexit 0だけで段階II受入とはせず、共有ログとsessionを提出して監査を受ける。

**追加のユーザー判断は不要。** 段階II171epochの時間予算は了承済みであり、再了承を求めない。段階III・IVの残り360epochは段階II完了時に判断する。Policyの本番逐次方針、既存留保、internal_test封印を維持する。

## 304. 段階IIの実行結果（9 runすべて完了、exit 0）、学習高速化調査の提出、§9の合成測定の監査と実行承認の依頼（2026-11-16 JST）

§303の承認に従い、文書をcommit（`694031e`、clean）してから、§291の手順で段階IIを1回実行した。**両gate・9 runの照合がすべて通り、exit 0。** 本チャットはログ全文と共有sessionの記録（`run_<preset>.json`ほか）を照合した。K10-2・Policy §7.5.1により、性能値（validationのAP・loss、train loss、動画ごとの値）は本節に書かず、共有もしていない。

| ログ | SHA-256 | 内容 |
| --- | --- | --- |
| `.tmp/log_261111_s302_phase2.log` | `e2cf4ec942130003161fb998eefb20c155eae010a9d00d40ab9cedea54dcbe6a` | session `20261110T224836Z_phase2`、2026-11-10T22:48:36Z〜2026-11-14T00:54:57Z、exit 0 |

### 304.1 実行の確認

- 実行用ツールのhashは§291と一致（`phase2_run.sh` `915b578a…a83c`、`phase2_extract.py` `63f2eee4…8822`、`phase2_check.py` `4769f62a…a662`、共通の8ツール）。HEAD `694031e`、開始・終了gateともclean。Stage5の差はpins 1件、97件一致。pins digest `7cfaf437…4690`。J-1・V1/V2/V3/E4/A-CMP・段階Iの9 runは受入時のまま。
- 各runの開始前に、`untouched`（段階Iの記録のまま）、予算、資源、GPU（使用量334〜423 MiB）の確認がすべて通った。
- 固定順（C0→C1-1→C2-1→C1-2→C2-2→C1-3→C2-3→C1-4→C2-4）の9 runすべてがexit 0、process groupの残りは0。`phase2_run`の照合はすべてok、状態は`phase2_complete`。
- 各runの共有記録：attemptは2（a001が段階I `b27b96f`、a002が段階II `694031e`、どちらもdirty false）、終了は`completed`でlast_complete_epoch 20、epoch 1〜20の記録がそろう。固定epoch（5、10、20）の評価の検証は3件ずつ、aux（暫定best）は`selected`。停止の記録と資源による停止は0件。
- 評価の出力は、外側の抽出が固定sourceの評価契約（ファイルの組、provenance、label・collection、checkpointのhash、coverage、動画・役割・予測、summary）で照合し、すべて通った。
- 共有sessionの記録に、性能値・privateのpathは含まれない（本チャットが`run_<preset>.json`のkeyを確認）。

### 304.2 時間

| run | launcher（秒） | epochの時間（2〜20、秒） | 学習（秒） | validation（秒） |
| --- | --- | --- | --- | --- |
| C0 | 29933 | 1571〜1583 | 1460〜1466 | 109.2〜117.6 |
| C1-1 | 29933 | 1568〜1585 | 1459〜1467 | 109.3〜117.1 |
| C2-1 | 29907 | 1570〜1580 | 1458〜1464 | 109.2〜116.9 |
| C1-2 | 29500 | 1547〜1559 | 1437〜1443 | 109.3〜116.9 |
| C2-2 | 29506 | 1548〜1561 | 1437〜1444 | 109.3〜116.9 |
| C1-3 | 29496 | 1548〜1559 | 1437〜1443 | 109.3〜116.9 |
| C2-3 | 29493 | 1548〜1559 | 1437〜1443 | 109.2〜116.9 |
| C1-4 | 29503 | 1548〜1559 | 1437〜1443 | 109.1〜116.9 |
| C2-4 | 29505 | 1548〜1560 | 1438〜1443 | 109.2〜116.9 |

- **launcherの合計266,776秒（約74.1時間）**。予算340,200秒（94.5時間）の78.4%、各runは上限37,800秒の約78〜79%。見積り（§287、約74時間）どおり。前後の抽出・照合は各0秒（記録の単位）。
- 1 epochの平均は約1559.9秒（171 epoch）。validationの約117秒は固定epoch（validationとtrain_sanity）、約109秒はそれ以外。起動は約1.7秒、入力の再計算は約0.4秒。
- 前半の3 run（C0、C1-1、C2-1）は、後半の6 runより学習が1 epochあたり約20秒（約1.4%）長かった。後半にはC1-1と同じ系統のC1-3・C1-4も含まれる。原因は特定していない（記録として保持し、診断は提案しない）。段階Iの実測（§283、1551〜1575秒）の範囲と整合する。

### 304.3 資源

| 項目 | 値 |
| --- | --- |
| GPU peak reserved（runごとの最大） | 6.68〜7.47 GiB（最大はC1-2・C2-2の8,023,703,552 byte） |
| デバイス全体のGPU使用量の最大（監視の4445観測） | 8626 MiB（32607 MiBの約26.5%） |
| GPUの使用率（監視の観測の平均） | 97.5%（90%以上の観測が97.1%） |
| RSSの最大 | 3.61〜3.77 GiB |
| RAMの空きの最小（epochの記録） | 79.2% |
| diskの空き（終了時） | 約4.75 TB。run directoryは各約353〜373 MB |

資源の基準はすべて満たした。GPUの使用率の読み方は§303.2のとおり（kernelが動いていた時間の割合で、内訳は未特定）。

### 304.4 学習高速化調査の提出

段階IIの実行中に、本チャットとは別の調査チャットが、学習の高速化について静的な調査（コードと共有記録の読取りだけ。GPU・torchの実行、privateの読取りなし）を行った。本チャットはその下書きを確認し、指摘4件を反映させた（調査の版4）。段階IIの完了後に、次の2つをdocsへ移した。

| ファイル | SHA-256 | 内容 |
| --- | --- | --- |
| [学習高速化の調査](stage5_s5_19_training_speed_survey.md) 版5 | `0ec8ca4a250984c3f5572d59dd8ffcce2182acb0473316dff6151832d33fb4e0` | 候補T1〜T7の分類（A：同じ計算、B：数値が変わる、C：手法が変わる）、見込み（すべて推測、未計測）、Policy上の扱い、測定計画（§9）、段階III・IVの材料（§10） |
| [測定script案](stage5_s5_19_speed_probe.py) | `2d3b3e7e4291f4eab148e3d4003408982efea8bd82edff09b66e97389d1a7907` | §9の測定（合成入力だけ）。T2-a（index memo）の試作を含む。`py_compile`のみ、未実行・未監査 |

docsへ移すときの変更は、置き場所に合わせたpathだけである（scriptはStage5の深さ`parents[2]`→`parents[3]`の1行とdocstringの2行、調査はscriptのpathと実行コマンド、状態の欄）。調査の判断の内容は変えていない。

**要点（調査§0・§14.1。いずれも推測で、時間の数値は未計測）：**
- 学習時間の大部分は、forwardとcheckpointの再計算の中の座標だけに依存する演算（FPS、ball query、three_nn）が占めると考えられる。根拠は、checkpointありの時間がなしの約1.94〜1.98倍だった記録（R-3）、学習とvalidationの1 windowあたりの時間の比（約1.8）、batch 1のFPSのkernelが1 blockで動くこと。
- 空きメモリを使う候補は、T2-a（再計算で座標演算の出力を再利用する、分類A、追加メモリは約76 B/点）とT2-b（M-3：動画の規模でcheckpointを切り替える、分類A、Policy I-7の既存の枠）。checkpointをすべて外す案（T2-c）は、最大の動画で約28.4 GiBが要り、採れない。
- 疑問だった「checkpointの再計算によるBatchNormのrunning統計の二重更新」は起こらない（BatchNormは使用禁止で、bufferや乱数の状態はcheckpointの有無で変わらない。コードで確認）。
- TF32のflagは実機で`2.7.1+cu128 True False highest`（cuDNNのTF32は有効、matmulは無効）。S5-19の正式runの記録は変えず、次のstageから`runtime_record`へ加える案。

**ユーザー回答（調査§11、2026-11-10）：** Q1 docsへ移す、Q2 段階IIの完了後・段階IIIの開始前に§9の測定（合成のみ、概ね1時間前後の見込み）を挟む、Q3 段階III・IVの方式（M-1のまま／M-3／T2-a）は§9の結果から判断する、Q4 次のstageの候補を記録する、Q5 TF32を確認済み、Q6 1 stepの逐次同士の勾配の対照は測定のついでの記録とし、seed間比較の解釈には使わない。

### 304.5 管理側への依頼

1. **段階IIの受入：** §304.1〜304.3の結果（seed 42の9 run、epoch 1→20、171 epoch、exit 0）を受け入れるか判断してほしい。
2. **調査の受入：** 学習高速化の調査（版5）を、静的な調査の記録として受け入れるか判断してほしい。候補の採否は求めない。
3. **§9のscript案の監査：** 調査§14.2の確認点(a)〜(e)（C1・C2の経路の複製の一致、memoの差し替えの範囲、他のGPU processがあるときの起動拒否、出力にprivateのpathと性能値を含まないこと、torch 2.7.1での`context_fn`とcheckpointのearly stopの扱い）を中心に監査してほしい。
4. **§9の測定の実行承認：** 監査の後、合成入力だけの測定を1回実行することを承認するか判断してほしい（ユーザーはQ2で挟むことに同意済み。時間の上限は承認の際に決める。本チャットは、最初に`--repeats 1`の小さい試行、続いて本測定、合計2時間以内を上限とする案を出す）。正式runと同時には実行しない。
5. **段階III・IV：** Q3のとおり、§9の結果を見てから方式を判断する。本節では段階III・IVの実行承認を求めない。§9を行わない場合は、M-1のままの段階III・IVの手順を別に提出する。

段階III・IV、§9の測定、方式の変更は、どれも未承認である。比較と採否は全27 runの後（Policy §7.5.1）、性能値の非共有（K10-2）、既存の留保とinternal_testの封印を維持する。

## 305. 管理回答：S304の段階II受入と高速化調査・測定script監査（2026-11-17 JST）

### 305.1 結論と確認範囲

**段階IIを受け入れる。高速化調査版5も、候補の採用を伴わない静的調査の記録として受け入れる。測定script案は下記SP-R1〜R5を修正して再監査とし、現状の§9のGPU実行は承認しない。** Q2の「段階II後に合成測定を挟む」というユーザー方針は維持する。

［記録・コード］§304、`.tmp/log_261111_s302_phase2.log`全文と共有session `20261110T224836Z_phase2`、phase2の既受入ツール、調査版5、測定script全文、固定modelのforward_video・adapter、OpenPointsの差し替え対象を静的に照合した。GPU・torch・private入力の読取り・学習・合成検査の実行は行っていない。scriptのPython構文解析は通過した。

### 305.2 段階IIの受入根拠

- 提出ログのSHA-256は`e2cf4ec942130003161fb998eefb20c155eae010a9d00d40ab9cedea54dcbe6a`で報告値と一致。ログに列挙された読取り可能な75件のhashも対応する現在のファイルと一致した。§291の実行用11ツールのhashはすべて一致した。
- 両gate、開始前untouched、9 runのphase2_run照合と最終exit 0を確認。全runがseed 42、attempt 2、completed・last_complete_epoch 20で、epoch 1〜20がそろう。各runの固定評価検証は3件、auxはselected、停止記録・各epochのresource_stopsは0。private成果物そのものの再読取りはせず、既受入extract/checkによる照合結果と共有記録を根拠とする。
- launcher合計を再集計して266,776秒（74.104時間）。各run最大29,933秒で、37,800秒/run・合計340,200秒の予算内。抽出・照合の0秒は外側の秒単位計測による表示で、処理費用が存在しなかったという意味にはしない。
- GPU監視4445観測、最大8626 MiB、使用率平均97.4693%、epoch記録のpeak reserved最大8,023,703,552 byte、RAM空き最小79.2138%を再計算し、§304と一致した。性能値は読まず、条件間の性能比較・選別は行わない。

これによりseed 42の正式9 runの20epoch完了を受け入れる。S19-9全体の完了やcontext機構の性能改善を認定するものではない。段階III・IVのseed 100/200、計360epochは引き続き未承認である。

### 305.3 高速化調査の扱いと(a)〜(e)の確認

調査版5とscriptのhashは§304.4と一致する。座標演算の費用、約76 B/点、M-3・memoの短縮効果は仮説・概算として保持する。R-3の結果を、現在の正式9条件・最大動画での成立保証には転用しない。分類Aも「値を維持することを意図した候補」であり、実装の同等性の受入を意味しない。合成入力での速度比を実データへそのまま外挿しない。

(a) C1/C2のprepare→region_a→tokenizer→mix→fusion→resumeとC0のcheckpoint範囲は固定modelと対応する。ただしmemo側は空動画処理と最終logits shape検査を省略している。承認対象を正の点数を持つ非空合成動画へ限定し、入力・出力shape検査を加える。

(b) 差し替えはSetAbstraction.sample_fn、group.ball_query、upsampling.three_nnの実行時属性に限定され、学習特徴の演算は再計算される。ファイル書換えはない。記録順と件数の確認はあるが、不一致の扱いとcoverageはSP-R2の修正が必要。

(c) 起動時nvidia-smi失敗と他compute processは通常拒否するが、`--allow-shared`で両方を迂回できる。今回の承認用手順では迂回をなくす（SP-R4）。

(d) 入力は合成で初期artifactを読まない。`s_value`は合成入力のlossであり、K10-2で保留している実データの性能値ではない。ただし`argv`全体には`--out`の任意pathが入るので、共有出力のpath非包含という主張は現状では保証できない（SP-R3）。

(e) [PyTorch v2.7.1のcheckpoint実装](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/utils/checkpoint.py)を確認した。非reentrantのearly stopは既定Trueで、設定はforward時に保持される。context_fnはforward/recompute用の2文脈を返す方式で、現在の囲み方はAPI上整合する。ただし現行probeは既定Falseであり、正式runの設定と異なる（SP-R1）。実機でmemoが正しくbackwardできることは未確認である。

### 305.4 実行前の修正依頼

**SP-R1：正式設定の速度基準と全再生検査を分ける。** 現在は全modeのearly stopを既定Falseにしているため、`m1`を正式設定の速度基準と呼べない。正式と同じearly stop=Trueのm1とmemoで主たる時間・容量を比較する。Falseのmemo_verifyは全再生の正当性を確認する別枠とし、対応するFalseの基準との照合を記録する。Trueでの打切りをそれ自体で失敗にせず、検査済み範囲を明示する。profileも設定を明記する。

**SP-R2：検証失敗を成功の測定へ進めない。** `_memoized`は値不一致を加算するだけで記録値を返し、最後はexit 0になる。全再生検査で不一致、再生欠落、順序・件数・出力構造不整合があれば失敗を保存して停止し、後続の速度測定へ進めない。shape・dtype・deviceとtuple長も確認する。loss・logitsの照合と、勾配のkey/None・非有限値の検出を明示し、rel_l2のNone/NaN/Infを合格や通常の数値にしない。全体L2だけで全parameterの一致を認定しない。CPUで検査可能な判定・memo管理の異常系を追加する。`--repeats 1`では現行の逐次対照（rep 2）が出ないため、小試行では未測定と明記し、本測定で対照を確保する。Q6のとおり、この対照をseed間差の解釈に転用しない。

**SP-R3：途中結果・失敗・来歴を残す。** 現在は全処理終了後に初めてJSONLを作るため、OOM・checkpoint例外・時間切れで結果がすべて失われる。開始時に排他的に新規出力を作り、runtime・各case・失敗・終了状態を逐次保存する。出力不能はGPU処理前に拒否する。schema、実行ID、コード/依存sourceのhash、preset・mode・early stop・点数・反復数を記録し、argvは許可項目だけへ正規化して任意の絶対pathを共有しない。失敗時も既存記録を上書き・削除しない。

**SP-R4：小試行と本測定の実行境界・上限を具体化する。** `--allow-shared`は今回のscriptから除くか承認入口で拒否し、query失敗時も開始しない。preset・mode・正のrepeats・点数・非空動画・有限のメモリ予算をGPU初期化前に検査する。小試行の対象・期待する終了条件を固定し、その結果を確認してから本測定へ進む。合計2時間案を採るなら外側の所有process群にtimeoutと回収を設定し、上限が単なる説明にとどまらないようにする。停止・OOMは記録して終了し、自動再試行や自動の条件縮小をしない。正式runと同時実行しない。

**SP-R5：容量測定の基準をそろえる。** 現行はm1 rep 1以降でreference勾配cloneをGPUに保持する一方、それ以前の測定には存在せず、比較の常駐量が変わる。また次動画・次presetの生成時に前のwindows/initial/reference等が残り得る。比較用勾配をCPUへ退避する等で計測外の常駐量をそろえ、case間で参照を解放してbaseline allocated/reservedとpeakを記録する。`12,346 B/点`は推定で上限保証ではないため、noneの事前推定・実際の空き容量・余裕を区別する。約76 B/点との一致を厳密な合否閾値にせず、対象checkpoint範囲ごとの実測memo bytesを報告する。

### 305.5 次の作業、予算とユーザー判断

実装チャットはSP-R1〜R5を測定scriptと§9の計画へ反映し、CPUで可能な異常系・構文検査の結果、更新hash、具体的な小試行／本測定のコマンド、時間上限・停止条件を提出する。修正実装とCPU検査準備への着手は認める。管理書・調査書の現行状態も同期する。段階IIの受入はこの修正待ちと切り離して確定する。

**ユーザー判断が必要なのは、修正後の具体手順に対する測定の時間上限である。** Q2の合成測定方針は了承済みだが、「概ね1時間」の見込みを「小試行＋本測定の合計最大2時間」の承認と同一視しない。合計2時間案は妥当な候補であり、修正後の手順と内訳をそろえて最終確認を依頼する。現在はGPU測定の開始承認も保留する。

段階III・IVは測定結果と検証費用を見てM-1継続／M-3／memoを判断する。方式を変える場合はPolicy・固定source・比較条件への影響を別途承認する。正式27 run完了前の性能比較・条件選別は行わず、既存留保とinternal_test封印を維持する。

### 305.6 ユーザー回答：合成測定の時間予算承認（2026-11-17 JST）

**ユーザーは、小試行と本測定を合わせて最大2時間とする予算案を承認した。** §305.5の時間上限に関する判断待ちは解消する。同じ範囲・上限での予算の再了承は求めない。

実装チャットは、この合計上限に収まる小試行・本測定の内訳と、時間計測範囲・timeout・回収手順を具体化する。小試行後に本測定の残予算を管理し、各々に2時間ずつを割り当てない。自動再試行や予算の自動延長は認めない。

本回答は時間予算の承認であり、**SP-R1〜R5の修正、検査結果・更新hash・具体手順の再監査、GPU実行の承認は引き続き必要**である。段階III・IVの360epochと方式変更の承認は含めない。管理書・調査書へは、本回答を含めて同期する。

## 306. §305の同期、測定scriptのSP-R1〜R5の修正、CPU検査と実行の手順（2026-11-17 JST）

§305（段階IIの受入、高速化調査の受入、SP-R1〜R5）と§305.6（合成測定の合計最大2時間をユーザーが承認）を、管理書・調査書へ同期した。段階IIの受入は確定として扱う。commit `cf997fa`（§304）は`clean: yes`、exit 0（`.tmp/log_261116_s304_commit.log`）。

### 306.1 修正したファイル

| ファイル | SHA-256 | 状態 |
| --- | --- | --- |
| [測定script](stage5_s5_19_speed_probe.py)（版2、schema `s5_19_speed_probe_v2`） | `763051df90dcb366e13897e6eb132c396e6152b9349f23a93a0ec0bdbe52771c` | `py_compile` OK。開発コンテナで、標準libraryだけで動く部分（設定の検査、出力の排他作成、GPUの拒否の経路、小試行の記録の判定）を実行し、想定どおり |
| [外側の手順](stage5_s5_19_speed_probe_run.sh)（新規） | `5fb2ef4a14ea67f9069d6444dceb5f217f2f1272b969408936f252d6e2995028` | `bash -n` OK、未実行 |
| [CPU検査](stage5_s5_19_speed_probe_test.py)（新規、66件） | `ba8a21d1bbccbad5aabf93f6f673705b7f2c0fd473e60099bd41f4ada56ef755` | `py_compile` OK。torchが要るため、実機での実行待ち |
| [学習高速化の調査](stage5_s5_19_training_speed_survey.md) 版6 | `d8d575f7f487c6d2bdddfb4241e6bc3a975c0a7f599936fb0a2de01e7f7847c3` | §9.4の注記、§9.5（版2の内容と手順）、状態、§12を更新 |

### 306.2 SP-R1〜R5への対応

| 依頼 | 対応 |
| --- | --- |
| SP-R1 | presetと動画ごとに、**検証の段**（early stopなし：`m1_full`を基準に`memo_verify`）と、**速度の段**（early stopあり＝torchの既定＝正式runの設定：`m1`、`memo`、`none`）を分けた。`--checkpoint-early-stop`を廃止した。速度の段の`memo`の打切りは失敗にせず、再生した件数と打ち切られた領域の数を記録する。profileはearly stopありで、その設定を行に書く |
| SP-R2 | 不一致は数えるだけにせず、その場で`MemoError`として止める。照合する項目は、型・tupleの長さ・shape・dtype・device・値と、再生の超過・順序・不足。autogradの中でほかの例外に包まれても、memoに残した誤りから検証の失敗と判定する。検証の段は、各領域がちょうど1回最後まで再生されたこと、logitsのbitwiseの一致、`s_value`の一致、勾配のkey集合の一致と全値の有限を必要とし、どれかが欠ければ`verify_failed`で全体を止める（速度の段へ進まない）。勾配は全体の相対L2に加え、parameterごとの最大・上位5件・差のある数を記録する。None・NaN・Inf・基準0での差は`invalid`で、数値として書かない。速度の段でも、勾配の`invalid`と`memo`のlogitsの不一致で止める。`--repeats 1`ではm1同士の対照を`not_measured`と記録する。M=0の戻りとlogitsのshapeの検査を、固定modelと同じに複製した（§305.3(a)） |
| SP-R3 | 出力はGPUの処理の前に排他的に新規作成し（既存・作成不能なら終了コード2）、1行ずつflush・fsyncする。TERM・INTは例外に変えて、失敗の行と終了の行を書く。先頭の行は、schema、実行ID、scriptと依存source 11件のSHA-256、正規化した設定。argvと絶対pathは書かず、出力はファイル名だけを書く。例外の文のpathは`<path>`に置き換える。NaN・Infは書けない設定にした（書こうとすれば失敗として止まる）。nvidia-smiのprocess名（pathを含む）は数だけを記録する |
| SP-R4 | `--allow-shared`を削除した。nvidia-smiの失敗でも開始しない。preset（9条件の名前）、mode、反復数（1〜10）、点数（768以上）、空でない動画、有限で正のメモリ予算、profileの動画の番号を、GPUの初期化の前に検査する。外側の手順は、clean・既存記録なしを確かめ、`timeout --kill-after=60s`でprocess groupを止める。小試行は上限900秒。本測定の上限は「7200−小試行の使用秒−60」で、小試行のexit 0と`trial_ok`、残り1800秒以上を条件にする。各1回だけで、自動の再試行・縮小・延長はない |
| SP-R5 | 比較用の勾配・logitsと初期の重みをCPUに置いた。各stepの前に解放（`gc`、`empty_cache`）し、基準のallocated・reservedと空きを記録してからpeakを測る。`none`は推定（12,346 B/点、`none_estimate_is_bound: false`）が予算と空きの90%の両方に収まるときだけ動かし、推定・予算・空き・余裕を別に記録する。memoは領域ごとの実測のbytes（合計と最大）を記録し、約76 B/点を閾値にしない |

### 306.3 測定の内容と時間の内訳（案）

| 段 | 対象 | 上限 |
| --- | --- | --- |
| 小試行 `trial` | C0とC1-1、3 window（各52,266点）の動画1つ。検証の段、速度の段（rep 0〜1）、micro 1点数、profile | TERM 900秒＋KILLの猶予60秒 |
| 本測定 `main` | C0、C1-1、C2-1、C1-4。3・8・15 windowの動画（§9.1）。速度の段はrep 0〜3、micro 4点数、profileは3 windowの動画 | TERM「7200−小試行の使用秒−60」秒＋60秒 |

- 合計はKILLの猶予を含めて7200秒以内（§305.6）。各段に2時間ずつは割り当てない。
- `none`の予算を12 GiBとし、推定では3 windowの動画（約6.1 GB）だけが対象になる。8 window（推定約16.3 GB）以上は飛ばして記録する。OOMで測定全体が止まる危険を避けるためで、比は3 windowの動画で得る。
- 本測定の見込み（推測）は概ね1時間以内で、残りの上限（約100分）に収まる見込み。

### 306.4 手順

1. **文書のcommit**（本チャットがコマンドを渡す）。外側の手順は作業ツリーがcleanでないと拒否する。
2. **CPU検査**（承認は不要。GPUを使わない）：`CUDA_VISIBLE_DEVICES= "$PY" docs/stage5/s5-19/stage5_s5_19_speed_probe_test.py`。66件すべてpassで、exit 0になることを確かめる。
3. 2の結果を本チャットが§307で報告し、管理側に再監査とGPUの実行承認を依頼する。
4. 承認の後：`PY="$PY" bash docs/stage5/s5-19/stage5_s5_19_speed_probe_run.sh trial`。結果を本チャットが確かめる。
5. 4が`trial_ok`なら：`PY="$PY" bash docs/stage5/s5-19/stage5_s5_19_speed_probe_run.sh main`。

正式runとは同時に実行しない。出力は`.tmp/s5_19_speed/s9/`（Gitの対象外）に置く。

### 306.5 管理側への依頼

CPU検査の結果（§307）が出た後に、再監査とGPU実行の承認を依頼する。本節の時点では、手順と修正の内容に先に意見があれば示してほしい。GPUの測定、段階III・IV、方式の変更は未承認のままである。K10-2、既存の留保、internal_testの封印を維持する。

## 307. §306のCPU検査の結果（66件すべてpass）、再監査と合成測定のGPU実行承認の依頼（2026-11-17 JST）

§306の文書をcommitし、実機でCPU検査を実行した（GPUは使っていない）。

| ログ | SHA-256 | 内容 |
| --- | --- | --- |
| `.tmp/log_261117_s306_commit.log` | `179c4f388386632bf06515f46bae4ede0147a33779c5b3fc0ac0213255e492aa` | commit `197b850a9fac10fd65a3adcd2bc490d598d1c0ce`（親`cf997fa`）。7ファイル、測定script・外側の手順・CPU検査・調査版6のhashはOK、clean、exit 0 |
| `.tmp/log_261117_s306_probe_test.log` | `a35ad46052c848e8efa73420206bcf21eb4ab443153029215c0d9d301db5d763` | HEAD `197b850`、scriptとCPU検査のhashは§306.1と一致。`CUDA_VISIBLE_DEVICES=`で実行し、**66 cases, 0 failed、exit 0** |

### 307.1 CPU検査の範囲

| 区分 | 件数 | 内容 |
| --- | --- | --- |
| 設定（SP-R4） | 18 | 既定値の受理と、出力のファイル名だけの記録。不正なpreset（未知・重複・空）、mode（m1が先頭でない、検証用のmode、重複）、反復数（0、負、11）、点数（768未満）、空の動画、整数でない値、予算（NaN、Inf、0）、profileの番号の範囲外を拒否。`--allow-shared`がないこと |
| 出力とGPUの門（SP-R3・R4） | 7 | 設定の誤りは出力を作らずexit 2。既存の出力は変えずにexit 2。存在しない置き場所はexit 2。他のprocessとnvidia-smiの失敗はexit 3で、header・gate・失敗・終了の4行を書き、pathを含まない。headerにschema、実行ID、script・source 11件のhash、設定があり、argvがないこと |
| 記録（SP-R3） | 4 | 1行ごとにdiskにあること、NaN・Infを数値として書かないこと、pathの置き換えと切詰め、`none`の推定・予算・空きの区別（SP-R5） |
| memo（SP-R2） | 19 | 記録と照合つきの再生、二重のwrapの防止。値・dtype・shape・型・tupleの長さ・deviceの違い、順序の違い、超過、不足（正常終了時）で停止し、memoに誤りを残すこと。通過する例外（early stop）は変えずに再送出し、消費数を記録すること。`check_replays`の打切りの扱いと5種の拒否 |
| 比較（SP-R2） | 9 | 勾配の一致・小さな差（parameterごとの値）と、6種の`invalid`（keyの差、None、NaN、基準のInf、空の基準、基準0での差。いずれも数値を返さない）。logitsの一致・値・shape・件数 |
| 小試行の判定（SP-R4） | 9 | 正常な小試行のok。終了がokでない、終了の行がない（KILL）、失敗の行、検証の欠落、本測定の記録、schemaの違い、読めないファイルの拒否。`--check-trial`の終了コード |

**CPU検査で確かめていないこと：** GPU上の`forward_video_memo`とcheckpointの`context_fn`の実際の動作（torch 2.7.1での再計算の回数、early stopの打切り）、memoでのbackwardの正しさ、実際のOOMやautogradの中の例外の扱い、`timeout`によるTERM・KILLと記録の行（C++の処理中はsignalの処理が遅れ得る。KILLされた場合は終了の行がなく、`trial_time.txt`のrcと小試行の判定で止まる）。これらは小試行で最初に確かめる対象であり、小試行の検証の段が失敗すれば、本測定へは進まない。

### 307.2 実行の手順（承認後、ユーザーが実機で実行する）

作業ツリーがclean（HEAD `197b850`、または本節の文書commitの後のHEAD）であること、正式runなど他のGPU processがないことを前提とする。出力は`.tmp/s5_19_speed/s9/`。

```bash
cd /mnt/data/3d_projects/models
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
# 小試行（上限900秒＋60秒）
LOG=.tmp/log_<日付>_s307_probe_trial.log; [ ! -e "$LOG" ] || { echo "log exists; refusing to overwrite"; exit 1; }
PY="$PY" bash docs/stage5/s5-19/stage5_s5_19_speed_probe_run.sh trial 2>&1 | tee "$LOG"; echo "exit=${PIPESTATUS[0]}" | tee -a "$LOG"
# 本チャットが小試行の記録を確かめた後に、本測定（上限は「7200−小試行の使用秒−60」秒＋60秒）
LOG=.tmp/log_<日付>_s307_probe_main.log; [ ! -e "$LOG" ] || { echo "log exists; refusing to overwrite"; exit 1; }
PY="$PY" bash docs/stage5/s5-19/stage5_s5_19_speed_probe_run.sh main 2>&1 | tee "$LOG"; echo "exit=${PIPESTATUS[0]}" | tee -a "$LOG"
```

- 小試行と本測定は各1回。失敗・停止のときは記録を保持して報告し、自動の再試行・条件の縮小・上限の延長はしない。
- 小試行の後、本チャットは`trial.jsonl`の検証の行（logits・`s_value`の一致、勾配の比較、再生の件数）と時間を確かめ、本測定へ進めるかをユーザーに伝える。本測定の結果は、§9.4の目安に沿って次の節で報告する。
- 共有する記録は合成入力の値だけで、K10-2の性能値（実データのAP・loss）は含まない。

### 307.3 管理側への依頼

1. §306の修正（script版2、外側の手順、CPU検査）とCPU検査の結果を再監査してほしい。
2. 再監査で問題がなければ、§307.2の手順による合成測定（小試行1回、その確認の後に本測定1回、合計最大7200秒。§305.6のユーザー承認の範囲内）のGPU実行を承認するか判断してほしい。
3. §306.3の`none`の予算12 GiB（推定で3 windowの動画だけが対象）を、そのまま採るか判断してほしい。

段階III・IV（360epoch）と方式の変更は、本測定の結果の後に判断する（Q3）。K10-2、既存の留保、internal_testの封印を維持する。

## 308. 管理回答：S306〜307再監査と合成測定の実行可否（2026-11-17 JST）

### 308.1 結論と監査範囲

**CPU検査66件の成功を確認した。修正は概ね妥当だが、下記SP2-R1〜R4を反映して再監査とし、§307.2のGPU実行は保留する。** 段階IIの受入と小試行＋本測定の合計最大7200秒の予算承認は維持する。

［コード・記録］§306〜307、測定script版2・外側shell・CPU検査・調査版6を確認した。提出ログ2本のSHA-256は§307と一致し、検査ログはPASS 66件・失敗0・exit 0。§306.1の4ファイルのhashも現在値とすべて一致した。Python構文解析とbash構文検査は通過した。GPU・torch・private入力の読取り・検査の再実行は行っていない。

### 308.2 前回指摘の対応確認

- **SP-R1：主要修正を受入。** early stop=Falseの全再生検証と、Trueの速度比較・profileを分離した。正式設定の基準と全再生検査が混同されなくなった。
- **SP-R2：memoの不一致停止・順序/件数/構造照合、logits・合成loss比較、parameter別の勾配差記録を確認。** ただし実際のvideo_stepでNone勾配を除外するため、CPUの比較関数テストだけでは検出漏れを防げない（SP2-R1）。
- **SP-R3：排他的な新規出力と逐次flush/fsync、失敗/end行、正規化設定を確認。** JSONLの途中結果保持は改善した。共有shellログの出力もSP2-R4で整える。
- **SP-R4：共有GPUの迂回option削除とquery失敗時拒否、引数検査、900秒の小試行と残予算による本測定を確認。** 小試行gateとsource照合、shellの異常系はSP2-R2〜R3の対応が必要。
- **SP-R5：主要修正を受入。** 比較用勾配・logits・初期stateのCPU退避、case間の解放、baselineとpeakの区別、noneの推定と空き容量の区別、実測memo bytesの記録を確認した。GPU上の容量・再計算の成立は未測定である。

### 308.3 SP2-R1：実測経路で勾配の欠落を隠さない

`video_step`はrequires_gradの全parameterを一旦収集した後、`grads = {n: g for n, g in grads.items() if g is not None}`でNoneを取り除いている。そのため、基準とmemoで同じparameterが欠落しても、残ったkey集合だけが一致して`compare_grads`はokとなる。§307.1のNone拒否テストは、比較関数へ直接Noneを渡しており、この収集経路を通らない。

**修正：** 期待する学習対象parameterの集合を維持したまま収集・比較し、Noneを消さない。正当な未使用parameterがある場合は、preset/経路に基づく明示的な期待集合で説明し、観測された欠落から許可集合を作らない。shape・dtypeの相違も減算前に拒否し、broadcastで見かけの一致にしない。共通の1 parameter欠落、片側欠落、全欠落、shape不一致について収集から判定までを通るCPU検査を追加する。速度のm1基準行も有限性・欠落を検査してから基準として登録する。

### 308.4 SP2-R2：小試行gateを必要記録・設定・来歴に結び付ける

`check_trial`はheaderに書かれたpreset/videoを期待集合とし、verifyの`status=pass`と最終end okだけを主に確認する。現行CPU正常例もC0の1動画とverify/endだけで成立するため、**速度のstep・profile・microがすべて欠けた記録や、承認したC0＋C1-1とは異なる設定でもtrial_okになり得る。** verify内の一致・再生件数・勾配判定の再確認、重複・余分な行の検査もない。またmainは小試行のscript/source hashを現在値と照合しない。cleanなcommitへ変更しただけでも、古い小試行で新しいコードを承認できてしまう。

**修正：** 外側の固定trial契約から期待caseを組み立て、schema・seq・header/endの一意性、verifyの内部判定、要求されたmode/rep・micro・profile・control記録、許可されたskipを照合する。CPU正常fixtureを実際の完全なtrial記録に合わせ、step削除、重複、条件変更、verify内部不一致、古いsourceを拒否する検査を追加する。script・依存sourceと外側launcherのhashを保存し、main開始時に小試行の記録と一致させる。hashの取得失敗をnullのまま通さず停止する。報告書だけの追記でHEADが変わる場合は許せるが、実行コード・条件の同一性は保持する。

これは探索的測定のgateであり、勾配差の有限な非ゼロ値を一律不合格にする依頼ではない。`grads.status=ok`は比較可能という意味で、数値同等性の採用判断は本測定後に行う。

### 308.5 SP2-R3：外側手順の異常系と予算記録をCPU合成で確認する

外側shellは構文検査のみで、今回の66件にはtimeout・残予算・既存記録拒否のshell実行が含まれない。GPU小試行が正常に終わっても、TERM無視時のKILLや失敗時の記録保持は検証できない。

**修正・検査：** `trial_time.txt`のstart/end/used/limit/rcについて一意な非負整数、時刻とusedの一致、trial上限内、trial記録との対応を確認してから残予算を計算する。欠落・重複・負値・不正な値で上限が増えたり、未定義値を0扱いしたりしない。偽probeと短いtimeoutを用いるCPU合成で、正常、非ゼロ終了、TERMで終了、TERM無視→KILL、残予算不足、記録既存時の拒否と保持を確認する。所有群の回収と外部群へ信号を送らないことも確認する。GPU処理は必要ない。

`run_probe`内の`set -e`は呼出側にも効くため、非ゼロreturnで呼出側のrc取得・末尾表示へ達しない場合がある。失敗時も必要記録と一貫した終了コードが確実に残る構造へ整理し、合成検査で確認する。上限7200秒は小試行と本測定の実行・回収の合計として維持する。

### 308.6 SP2-R4：共有ログと実行コマンドの補正

GPU拒否時、JSONLは件数だけだが、stderrには`others`のprocess_name全文を出している。§307.2はstderrもteeで共有ログへ保存するため、process名に含まれるprivate pathが共有され得る。共有stderrも件数・固定reasonへ限定する。path非包含の確認はJSONLだけでなく、標準出力・標準エラーにも適用する。

§307.2の`LOG=.tmp/log_<日付>_...`はそのまま貼ると`<`と`>`がshellのリダイレクトになる。更新コマンドは引用した`$(date +%y%m%d)`等で実行可能な形にし、小試行と本測定を別のコードブロックに分ける。小試行結果を確認する前に、本測定まで一括実行しないことを明確にする。

### 308.7 判断依頼への回答と次の提出

1. §306〜307の主要修正とCPU66件の成功を確認したが、GPU実行前にSP2-R1〜R4を修正する。追加のCPU検査結果、更新hash、具体手順を提出して再監査を受ける。コード修正・CPU検査への着手は認める。
2. **合成測定のGPU実行は現時点では保留。** 小試行もまだ開始しない。修正後、小試行1回とその結果確認を経た本測定1回の範囲で判断する。
3. **noneの推定予算12 GiBは採用する。** 本測定では推定上3 windowの動画だけを対象とし、8/15 windowはskipを記録する。この値は実メモリ使用量の保証上限ではない。実際の空きの90%との併用、OOM時の記録・停止を維持する。12 GiBへ合わせるための自動の点数縮小・再試行はしない。

**追加のユーザー判断は不要。** 合計最大7200秒の予算は§305.6で承認済みであり、再了承を求めない。段階III・IVと方式変更は測定結果後の判断とし、K10-2・既存留保・internal_test封印を維持する。本回答を管理書と調査書へ同期する。

## 309. §308の同期、測定scriptのSP2-R1〜R4の修正、CPU検査と実行の手順（2026-11-17 JST）

§308（SP2-R1〜R4、GPU実行の保留、`none`の推定予算12 GiBの採用）を、管理書・調査書（版7）へ同期した。commit `bba5398`（§307）は`clean: yes`、exit 0（`.tmp/log_261117_s307_commit.log`）。指摘の4点は、いずれもコードを読み直して事実と確認した。特に、SP2-R1（`video_step`がNoneの勾配を消していた）とSP2-R3（`run_probe`の中で`set -e`を戻していたため、非0の終了で呼出側がrcを取る前に止まり得た）は、実際の不具合である。

### 309.1 修正したファイル

| ファイル | SHA-256 | 状態 |
| --- | --- | --- |
| [測定script](stage5_s5_19_speed_probe.py)（版3、schema `s5_19_speed_probe_v3`） | `364ae8dfbcb73ec73c8ea5d29fff4acf7ad23455ba6487c0fadcd90e1fb836f9` | `py_compile` OK |
| [外側の手順](stage5_s5_19_speed_probe_run.sh) | `da332b49f4753941cad071babf3f3c1e60b2071ecfea087cc1b779e0b92224d4` | `bash -n` OK |
| [CPU検査](stage5_s5_19_speed_probe_test.py)（110件） | `ab9f80ed28eaf3d93d4f6340fe407aa28f3e0cb7e7556009b5a4f9f820d6ef9a` | `py_compile` OK。torchを使わない46件（記録の照合、時間の記録）は開発コンテナでも通過。全件は実機で実行する |
| [外側の手順の合成検査](stage5_s5_19_speed_probe_run_test.sh)（新規、28件） | `6f6e3b0b9241cdf77d497f778ac4cd062f43816cc4238cd3b43205d4f2702318` | `bash -n` OK。実機で実行する |
| [学習高速化の調査](stage5_s5_19_training_speed_survey.md) 版7 | `fecdf1bda1a2c249c34a6b0aea0b97a5a66f37d18ce548375eeb6f73701fcbf7` | §9.5、状態、§12を更新 |

### 309.2 SP2-R1〜R4への対応

| 依頼 | 対応 |
| --- | --- |
| SP2-R1 | `collect_grads`は、学習するparameterのすべてを集め、Noneを残す。期待する集合（`expected_grad_names`）はmodelのparameterから作り、除外は明示の表`EXPECTED_NO_GRAD`（空）だけで許す（観測から作らない）。`compare_grads`は、両側について欠落・期待外のkey・非有限を確かめ、shapeとdtypeの違いを差の計算の前に拒否する（broadcastで一致に見せない）。速度の段では、各stepの勾配を確かめてから比較し、m1のrep 1も確かめてから基準にする。CPU検査は、小さなmodelのbackwardから`collect_grads`を通して、共通の1 parameterの欠落、片側の欠落、全欠落、shape・dtypeの違いを拒否することを確かめる |
| SP2-R2 | 小試行と本測定の設定をscriptの固定値（`TRIAL_CONFIG`：C0とC1-1、3 window×52,266点、repeats 1、micro、profile、`none`の予算12 GiB。`MAIN_CONFIG`：§306.3のとおり）にし、コマンドラインの設定の引数を削除した。`check_record`は、headerに書かれた設定ではなく固定の設定から期待を組み立て、seq、header・endの一意性、gate、runtime、microの全行、検証の行の中身（logits・`s_value`の一致、勾配ok、領域の数＝window数、記録数＝再生数＝照合数、打切り0、early stopなし）、速度の段のmode・repのすべてと中身、許されるskip（`none`だけ、そのmodeの最後）、control、profile、行の数を照合する。headerにscript・外側の手順・依存source 11件のhashを書き（取れなければ`hash_unavailable`で止める）、本測定は同じhashの小試行の記録だけを受け付ける。CPU検査は、完全な記録の正常例（小試行と本測定）と、stepの削除・重複、memoのskip、全stepの削除、micro・profile・control・検証の欠落、検証の中身の不一致、設定の変更、古いsource、hashのnull、失敗の行、余分の行、seqの欠け、v2の最小の記録などの拒否を確かめる |
| SP2-R3 | 時間の記録に小試行の記録のhashを加え、`--main-limit`で、6つのkeyが各1回、負でない整数、used＝end−start、小試行の上限、usedが上限＋猶予＋2秒以内（秒単位の時計）、rc 0、記録のhashを確かめてから、本測定の上限（7200−used−60）を出す。外側の手順は、関数の中で`set -e`を切り替えず、rcを変数で返すようにした。合成検査（偽のprobe、偽のnvidia-smi、使い捨てのgit repository、上限を3秒・猶予2秒などへ置換した写し）で、正常の小試行と本測定、2回目の拒否と記録の保持、非0の終了の記録、TERMでの終了（rc 124）、TERMの無視からKILL（rc 137）、probeの子processの回収、group外のprocessに信号を送らないこと、失敗・KILL後の本測定の拒否、残りの不足、時間の記録の改ざん（重複・負値・記録の差し替え）、dirtyな作業ツリー、不正なstage、PYの未設定を確かめる |
| SP2-R4 | GPUの拒否では、標準出力・標準エラーにも件数だけを出す（CPU検査でprocess名とpathが出ないことを確かめる）。外側の手順はrepositoryからの相対pathだけを出す（合成検査で確かめる）。コマンドは下のとおり、日付を`$(date +%y%m%d)`で入れ、小試行と本測定を別のブロックにした |

### 309.3 CPU検査で確かめていないこと

GPU上の`forward_video_memo`とcheckpointの`context_fn`の動作、memoでのbackwardの正しさ、OOM・autogradの中の例外、実機のGPUの処理中のTERMの効き方は、引き続き小試行で最初に確かめる。また、9条件のmodelに、正当に勾配を持たない学習parameterがあるかは確かめていない。もしあれば、小試行の検証の段が`grads_invalid`（欠落のparameter名を最大5件記録）で止まるので、その場合は理由を調べて`EXPECTED_NO_GRAD`への明示の追加を管理側に諮る（自動では許さない）。

### 309.4 手順

1. 文書のcommit（本チャットがコマンドを渡す）。
2. CPU検査（承認は不要、GPUを使わない）。2つとも、すべてpass・exit 0を確かめる。

```bash
cd /mnt/data/3d_projects/models
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
LOG=".tmp/log_$(date +%y%m%d)_s309_probe_test.log"
[ ! -e "$LOG" ] || echo "log exists; refusing to overwrite: $LOG"
[ -e "$LOG" ] || { git rev-parse HEAD; sha256sum docs/stage5/s5-19/stage5_s5_19_speed_probe*; \
  CUDA_VISIBLE_DEVICES= "$PY" docs/stage5/s5-19/stage5_s5_19_speed_probe_test.py; echo "exit=$?"; \
  PY="$PY" bash docs/stage5/s5-19/stage5_s5_19_speed_probe_run_test.sh; echo "exit=$?"; } 2>&1 | tee "$LOG"
```

3. 2の結果を本チャットが報告し、管理側に再監査とGPUの実行の承認を依頼する。
4. **承認の後、小試行だけ**を実行し、ログを共有する。本チャットが記録を確かめるまで、本測定は実行しない。

```bash
cd /mnt/data/3d_projects/models
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
LOG=".tmp/log_$(date +%y%m%d)_s309_probe_trial.log"
[ ! -e "$LOG" ] || echo "log exists; refusing to overwrite: $LOG"
[ -e "$LOG" ] || { PY="$PY" bash docs/stage5/s5-19/stage5_s5_19_speed_probe_run.sh trial; echo "exit=$?"; } 2>&1 | tee "$LOG"
```

5. 小試行の確認の後に、本測定を実行する。

```bash
cd /mnt/data/3d_projects/models
PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python
LOG=".tmp/log_$(date +%y%m%d)_s309_probe_main.log"
[ ! -e "$LOG" ] || echo "log exists; refusing to overwrite: $LOG"
[ -e "$LOG" ] || { PY="$PY" bash docs/stage5/s5-19/stage5_s5_19_speed_probe_run.sh main; echo "exit=$?"; } 2>&1 | tee "$LOG"
```

正式runとは同時に実行しない。出力は`.tmp/s5_19_speed/s9/`（Gitの対象外）に置く。

### 309.5 管理側への依頼

CPU検査の結果が出た後に、次の節で再監査とGPU実行の承認を依頼する。本節の時点で、修正の内容に先に意見があれば示してほしい。GPUの測定、段階III・IV、方式の変更は未承認のままである。K10-2、既存の留保、internal_testの封印を維持する。

## 310. §309のCPU検査の結果（110件・28件すべてpass）、再監査と合成測定のGPU実行承認の依頼（2026-11-17 JST）

§309の文書をcommitし、実機でCPU検査と外側の手順の合成検査を実行した（GPUは使っていない）。

| ログ | SHA-256 | 内容 |
| --- | --- | --- |
| `.tmp/log_261117_s309_commit.log` | `faf90051fbc8d509206a746ccecfed43c4fe7e32fef00797ba145e21b96eff6f` | commit `93058b3f687e116f4e1f5c41bcbb4efbc102e58e`（親`bba5398`）。8ファイル、実行用4ファイルと調査版7のhashはOK、clean、exit 0 |
| `.tmp/log_261117_s309_probe_test.log` | `915dc805e3bf8eee6fa204fac8b9547c70aa7e9afc791844b69acfb327358c72` | HEAD `93058b3`、実行用4ファイルのhashは§309.1と一致。CPU検査 **110 cases, 0 failed、exit 0**。外側の手順の合成検査 **28 cases, 0 failed、exit 0** |

### 310.1 確かめたこと

- **SP2-R1：** 小さなmodelのbackwardから`collect_grads`を通して、共通の1 parameterの欠落、片側の欠落、全欠落、shape（broadcastし得る形）・dtypeの違い、NaN、期待外のkey、基準0での差、空の期待集合が、すべて`invalid`になり、数値を返さないこと。
- **SP2-R2：** 固定の設定が妥当であること（小試行はC0＋C1-1、3 window、repeats 1）。完全な小試行・本測定の記録（`none`のskipを含む）がokであること。stepの削除・重複、memoのskip、全stepの削除、micro・profile・control・検証の欠落、検証の中身の4種の不一致、stepの中身の3種の不一致、設定の変更、古いsource、hashのnull、失敗の行、余分の行、終了の不備、KILL（終了の行なし）、gateの不備、旧schema、seqの欠け、v2の最小の記録が拒否されること。本測定は、記録が不正な小試行を、GPUの門の前に`trial_not_ok`で拒否すること。hashが取れなければ`hash_unavailable`で止まり、headerにnullを書かないこと。
- **SP2-R3（合成検査28件）：** 置換は4行だけ。正常の小試行と本測定（上限＝予算−used−猶予）。2回目の拒否と記録の保持。非0の終了（rc 5）の記録と`exit=5`の表示（`set -e`の不具合の修正の確認）。TERMでの終了（rc 124、上限＋猶予以内）。TERMの無視からKILL（rc 137、約5秒）。両方で子processが回収され、group外のprocessには信号が届かないこと。失敗・KILLの後の本測定の拒否。残りの不足。時間の記録の改ざん（keyの重複・負値・記録の差し替え）での拒否。dirtyな作業ツリー、不正なstage、PYの未設定の拒否。表示が相対pathだけであること。
- **SP2-R4：** GPUの拒否のとき、記録・標準出力・標準エラーのどれにもprocess名とpathが出ないこと。

**引き続き未確認：** GPU上のmemoの再計算とbackward、OOMとautogradの中の例外、GPUの処理中のTERMの効き方、9条件に正当に勾配を持たないparameterがあるか（§309.3）。これらは小試行で最初に確かめ、検証の段が失敗すれば本測定へ進まない。

### 310.2 管理側への依頼

1. §309の修正（script版3、外側の手順、CPU検査110件、合成検査28件）と、本節の検査結果を再監査してほしい。
2. 問題がなければ、§309.4の手順による合成測定のGPU実行（小試行1回、本チャットの確認の後に本測定1回、合計最大7200秒。§305.6のユーザー承認の範囲内、`none`の推定予算12 GiB）を承認するか判断してほしい。

段階III・IV（360epoch）と方式の変更は、本測定の結果の後に判断する（Q3）。K10-2、既存の留保、internal_testの封印を維持する。

## 311. 管理回答：S309〜310再監査と合成GPU測定の承認（2026-11-17 JST）

### 311.1 結論と確認範囲

**SP2-R1〜R4の修正と提出検査結果を受け入れる。文書同期・commit・clean確認後、小試行を1回実行してよい。本測定1回は、実装チャットが小試行の記録と結果を確認することを条件として承認する。** 小試行と本測定を連続して自動実行しない。§309.4の共有ログ作成手順は下記§311.3に置き換える。

［コード・記録］§309〜310、測定script版3、外側shell、CPU検査、shell合成検査、調査版7を照合した。提出ログ2本のSHA-256は§310と一致し、CPU110件・shell28件（計138件）のPASS、失敗0、双方exit 0を確認した。§309.1の5ファイルのhashは現在値と一致し、Python構文解析・bash構文検査も通過した。GPU・torch・private入力の読取り・検査の再実行は行っていない。

### 311.2 前回指摘への判定

| 項目 | 確認内容と判定 |
| --- | --- |
| SP2-R1 | collect_gradsはNoneを保持し、modelから得た期待parameter集合に対して両側の欠落・期待外・非有限・shape・dtypeを確認する。m1基準登録前にも検査する。収集経路を通る欠落のCPU検査を含め、修正受入。EXPECTED_NO_GRADは空のまま。実機で欠落が出た場合は停止し、例外を自動追加しない |
| SP2-R2 | TRIAL_CONFIG/MAIN_CONFIGを固定し、必須case・verify内部判定・step/micro/profile/control・seq・行数を照合する。main開始前にscript・launcher・依存11 sourceのhashを小試行と照合し、hash取得失敗も拒否する。旧最小fixture・欠落・重複・設定変更・古いsourceの拒否を確認し、修正受入 |
| SP2-R3 | 関数内のset -e切替を除去し、非ゼロrcを記録して呼出側へ返す。時間記録6項目の一意性・非負整数・整合・trial hashを確認して残予算を算出する。偽probeの正常、非ゼロ、TERM、KILL、子process回収、外部群保持、再実行拒否等28件の成功を確認し、修正受入 |
| SP2-R4 | GPU拒否時の共有stderrは件数だけとなり、任意process名を出さない。日付placeholderと小試行／本測定のブロック分離を確認。共有コマンドのログ上書き防止は§311.3で補正する |

小試行はC0・C1-1の限定入力であり、全9条件のGPU成立やmemoの採用を保証するものではない。C2等は本測定の各caseの検証段でも確認する。勾配のstatus okは比較可能を意味し、非ゼロ差の許容・同等性は本測定後に判断する。

### 311.3 共有コマンドの補正：既存ログを切り詰めない

§309.4の `[ -e "$LOG" ] || { ...; } | tee "$LOG"` は、左側が実行を拒否してもtee自体が既存ファイルを開き切り詰める。teeが左側の存在検査より先にファイルを作る競合もある。CPU検査・小試行・本測定の3ブロックを、**ログを排他的に作成できた場合だけ処理を開始する形**へ同期する。今回の測定コード・提出検査結果を否定する問題ではないが、旧コマンドは再使用しない。

小試行（文書同期・commit後）：

```bash
cd /mnt/data/3d_projects/models
(
  set -C
  LOG=".tmp/log_$(date +%y%m%d)_s311_probe_trial.log"
  exec 3>"$LOG" || exit 1
  rc=0
  PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python \
    bash docs/stage5/s5-19/stage5_s5_19_speed_probe_run.sh trial >&3 2>&1 || rc=$?
  printf 'exit=%s\n' "$rc" >&3
  exec 3>&-
  tail -n 8 "$LOG"
  exit "$rc"
)
```

本測定（実装チャットによる小試行の確認後にだけ実行）：

```bash
cd /mnt/data/3d_projects/models
(
  set -C
  LOG=".tmp/log_$(date +%y%m%d)_s311_probe_main.log"
  exec 3>"$LOG" || exit 1
  rc=0
  PY=/home/kodaira/anaconda3/envs/dualtrack311/bin/python \
    bash docs/stage5/s5-19/stage5_s5_19_speed_probe_run.sh main >&3 2>&1 || rc=$?
  printf 'exit=%s\n' "$rc" >&3
  exec 3>&-
  tail -n 8 "$LOG"
  exit "$rc"
)
```

外側shellのclean確認・既存session拒否と、JSONLの排他作成はそのまま維持する。既存記録があれば上書きせず共有して判断を受ける。

### 311.4 承認条件と次の報告

1. 実装チャットは本回答を管理書・調査書へ同期し、共有コマンドを補正してcommitする。コードのhashは§309.1の値を維持する。実行コードが変更された場合は本承認を流用しない。
2. 小試行は固定TRIAL_CONFIGの1回、TERM上限900秒＋回収猶予60秒。終了後に共有ログ、trial.jsonl、trial_time.txtを確認する。exit 0とtrial_okに加え、全再生検証、logits・合成loss一致、勾配比較内容、資源・時間を確認し、実装チャットが本測定へ進めると明示してからmainを実行する。異常・OOM・欠落時は停止して報告し、自動再試行しない。
3. 本測定は固定MAIN_CONFIGの1回のみ。上限は7200−小試行使用秒−60秒で、回収猶予を含めた小試行＋本測定の合計最大7200秒を維持する。noneの推定予算12 GiBと実際の空き容量に基づくskipを維持し、点数縮小・予算延長を自動で行わない。
4. 正式runや他のGPU作業を並行させない。小試行と本測定の間で文書だけのcommitは可能だが、script・launcher・依存sourceと固定条件は同一とする。本測定の結果を共有し、方式と次段階の判断を受ける。

**追加のユーザー判断は不要。** 合計2時間は§305.6で了承済みであり、再了承を求めない。段階III・IVの360epochと方式変更は未承認のまま、K10-2・既存留保・internal_test封印を維持する。

## 312. 合成測定（§9）の実行結果：小試行と本測定、方式の判断の依頼（2026-11-17 JST）

§311の承認に従い、文書をcommit（`fc28704`、clean、exit 0）してから、§311.3のコマンドで小試行を1回実行した。本チャットが小試行の記録を確かめ、本測定へ進めると判断して、本測定を1回実行した。**両方ともexit 0で、固定の設定と同じhashによる記録の照合（`check_record`）がすべて通った。** 共有した値はすべて合成入力によるもので、K10-2の性能値は含まない。

| 記録 | SHA-256 | 内容 |
| --- | --- | --- |
| `.tmp/log_261117_s311_probe_trial.log` | `db489c27265881adc14458892e56fb7b149c1b5c7459c3eb7ab254eaf64b66aa` | HEAD `fc28704`、実行コード4件のhashは§309.1と一致、GPUは使用量332 MiB・0%、`ok: 25 rows`、`trial_ok`、exit 0 |
| `.tmp/s5_19_speed/s9/trial.jsonl` | `74163a5826a8944497751139ceda4d86803897f7aad82c484f3897cf1d4e56db` | 25行。`trial_time.txt`：used 21秒（上限900秒）、rc 0、記録のhashは一致 |
| `.tmp/log_261117_s311_probe_main.log` | `b136ce1245cc2059b16c4f2c4a34c4282d4360f46decf3fc876b5cbc3bc055d8` | HEAD `fc28704`、hashは同じ、`trial_ok`、上限7119秒（＋60秒）、`ok: 152 rows`、exit 0 |
| `.tmp/s5_19_speed/s9/main.jsonl` | `9286dd21786eed63a39c064903082537b2c4113dec82b39e34660a3ab54a4566` | 152行。`main_time.txt`（`a87e80e5…1242`）：used 2491秒、rc 0、記録のhashは一致 |

**時間：** 小試行21秒＋本測定2491秒＝2512秒で、合計上限7200秒（§305.6）の約35%。停止・OOM・再試行はない。

### 312.1 小試行の確認（本測定の前に行ったもの）

§311.4の2の項目を確かめた：exit 0と`trial_ok`。C0とC1-1の検証の段は、3領域すべてが最後まで再生（36件中、再生36・照合36、打切り0）、logitsのbitwiseの一致、合成lossの一致。学習するparameter（C0 63個、C1-1 71個）のすべてに有限の勾配があり、`EXPECTED_NO_GRAD`は空のまま通った。速度の段の全stepで勾配の比較がok、memoのlogitsは一致。peak reservedは1.1〜2.4 GiB。以上から本測定へ進めると判断した。

### 312.2 本測定の検証の段（early stopなし、12 case）

対象はC0、C1-1、C2-1、C1-4の4条件と、3・8・15 windowの合成動画（各49.5万・132万・243.5万点）である。

- 12 caseすべてpass。全領域が最後まで再生され（記録数＝再生数＝照合数、打切り0）、logitsはbitwiseで一致、合成lossも一致した。
- 学習するparameter（C0 63、C1-1 71、C2-1 83、C1-4 71）のすべてに有限の勾配があった。**9条件のうち4条件で、正当に勾配を持たないparameterはなかった**（§309.3の疑問。C1-2・C1-3・C2-2〜C2-4は未確認）。
- memo_verifyとm1_fullの勾配の相対L2差は5.6e-6〜4.6e-5（parameterごとの最大2.9e-5〜1.6e-4）。
- memoの記録量は、C0・C1-1・C2-1で75.7 B/点、C1-4で44.2 B/点（位置4ではcheckpointの領域Aが短く、記録する座標演算が少ない）。最大の動画（243.5万点）で約0.18 GiB。

### 312.3 本測定の速度の段（early stopあり＝正式の設定）

1 stepの時間（rep 1〜3の中央値、秒）。rep 1〜3の揺れは0.01秒以内で、rep 0（warm-up）も同じ水準だった。

| 条件 | 動画 | m1 | memo | none | memo÷m1 | none÷m1 |
| --- | --- | --- | --- | --- | --- | --- |
| C0 | 3 window | 8.56 | 4.38 | 4.32 | 0.512 | 0.504 |
| C0 | 8 window | 22.73 | 11.65 | skip | 0.512 | — |
| C0 | 15 window | 41.65 | 21.34 | skip | 0.512 | — |
| C1-1 | 3 / 8 / 15 | 8.53 / 22.75 / 41.68 | 4.37 / 11.66 / 21.35 | 4.30 / skip / skip | 0.512〜0.513 | 0.504 |
| C2-1 | 3 / 8 / 15 | 8.54 / 22.76 / 41.68 | 4.38 / 11.66 / 21.35 | 4.30 / skip / skip | 0.512 | 0.504 |
| C1-4 | 3 / 8 / 15 | 8.42 / 22.45 / 41.08 | 4.37 / 11.65 / 21.32 | 4.30 / skip / skip | 0.519 | 0.511 |

- **内訳：** forwardの時間は3つのmodeでほぼ同じ（例：C0の15 windowで20.71秒）。m1のbackward（20.94秒）は、memoでは0.63秒、noneでは約0.06秒（3 window）になった。m1のbackwardの時間のほとんどは、再計算の中の座標演算で占められていたことになる。
- **peakメモリ：** memoのpeakはm1とほぼ同じ（allocatedの差は0.04 GiB以内。reservedは条件により−0.6〜＋0.65 GiBの揺れ）。noneは3 windowの動画で5.75〜6.12 GiB（allocated）、m1の約2.8〜3倍。
- **`none`のskip：** 8・15 windowの動画は、§308で採用した予算12 GiBにより、予定どおり飛ばして記録した（推定16.3 GBと30.1 GB）。3 windowの推定（12,346 B/点で5.69 GiB）に対し、実測のallocatedは5.75〜6.12 GiBで、推定を1〜8%上回った（推定は上限ではないという§305.3の扱いと整合）。
- **profile（m1、3 window、early stopあり）：** CUDA時間の93〜95%をFPS（`furthest_point_sampling_kernel`）が占めた。ball queryとthree_nnは合わせて約3〜4%。micro：FPS（N→N/4）は52,266点で0.135秒、165,000点で1.24秒、189,970点で1.63秒（点数のほぼ2乗で増える）。cuDNNのweight-gradでTF32のkernel（`…tf32…`）が選ばれていることもprofileで確認した（調査§13の未確認事項の1つ）。

### 312.4 勾配の差と逐次同士の対照（Q6のとおり記録のみ）

各caseで、m1のrep 2とrep 1（同じ入力・同じ初期値の逐次同士）の勾配の相対L2差は5.1e-6〜4.2e-5だった。同じcaseのmemoとm1の差（5.1e-6〜5.0e-5）、noneとm1の差（1.2e-5〜4.7e-5）は、どのcaseでもm1同士の差と同じ桁で、parameterごとの最大値も同じ程度だった（§9.4の目安2）。差のあるparameterの数も、m1同士と同じ（55〜57個）。logitsと合成lossは、すべてのmodeとrepでbitwiseに一致した。**この対照は1 stepの値であり、seed間比較の解釈には使わない（Q6）。多数の更新を重ねた後の差も測っていない。**

### 312.5 解釈の範囲

- 合成入力の点の並びは実データ（frameの順）と異なるので、**この比を実データの時間へそのまま外挿しない**（§305.3）。比は、点数（49.5万〜243.5万）・条件（C0・C1・C2、位置1と4）にかかわらず0.51〜0.52で安定していた。また、記録にある実データの学習とvalidationの1 windowあたりの比（約1.8、調査§0）や、checkpointあり・なしの比（R-3、約1.94〜1.98）とは整合する。
- memoは、本scriptの中の実行時の差し替えによる**試作**である。段階III・IVで使うには、固定sourceへの実装、静的監査、該当する検証（勾配・容量・memo_verify）、pinsとA-CMPの更新、Policy I-7への追記が要る（調査§10）。
- 正当に勾配を持たないparameterの有無は、9条件のうち4条件だけで確かめた。

**共有ログの絶対path（§311の確認で報告予定だった件）：** 小試行と本測定のログに、各5行、OpenPointsのsourceが出すFutureWarning・UserWarningの中のworkspace内のsourceの絶対path（`/mnt/data/3d_projects/models/Stage5/external/...`）が含まれる。privateのデータのpathではないが、SP2-R4の「相対pathだけ」とは異なる。JSONLの記録は相対pathだけである。次にscriptを改める機会があれば、warningの出力を抑えるか、pathを置き換える。今回の記録の扱いは管理側に委ねる。

### 312.6 方式の判断の材料（Q3）

| 案 | 内容 | 利点 | 危険・費用 |
| --- | --- | --- | --- |
| A | 段階III・IVをM-1のまま行い、memo（T2-a）は次のstageの第一候補にする | 正式27 runが同じ固定source・同じ実行経路のまま。追加の実装・検証・承認が要らず、すぐ始められる | 見込みは約156時間（§283.4、予備込み194.8時間）のまま |
| B | memoを固定sourceに実装し、段階III・IVに使う | 合成では1 stepの時間が約0.51倍、メモリはほぼ同じ、forwardはbitwiseで同じ、勾配の差は逐次同士と同じ桁。実データでも同じ傾向なら、段階III・IVの学習時間が大きく減る可能性がある | sourceの変更と、その監査・検証・承認の往復（数日の見込み）。seed 42（M-1）とseed 100・200（memo）で実行経路が異なることを、比較の記録に明記する必要がある。実データでの比は未測定（必要なら、承認を受けた限定の実データでの確認を別に計画する） |
| C | M-3（規模でcheckpointを切り替える） | Policy I-7の既存の枠 | noneは3 windowでもm1の約3倍のメモリで、大きい動画は使えない。速さはmemoとほぼ同じなので、Bより利点が少ない |

本チャットの意見：Cは、Bに対する利点がないので除いてよいと考える。AとBの選択は、時間の節約と、比較の前提（同じ実行経路）・追加の作業の重さのどちらを重く見るかによる。採否は判断しない。

### 312.7 管理側への依頼

1. 小試行と本測定の結果（§312.1〜312.4）を、§9の合成測定として受け入れるか判断してほしい。
2. §312.5の解釈の範囲と、共有ログのworkspaceの絶対pathの扱いを確認してほしい。
3. 段階III・IVの方式（§312.6のA／B、またはその他）を判断してほしい。Bの場合は、実装・検証の計画を別に提出する。Aの場合は、段階III・IVの実行手順を提出する。

段階III・IV（360epoch）と方式の変更は未承認である。K10-2、既存の留保、internal_testの封印を維持する。

## 313. 管理回答：S312の合成測定受入と方式判断の整理（2026-11-17 JST）

### 313.1 結論と確認範囲

**§9の小試行と本測定の結果を、合成入力による探索的測定として受け入れる。** memoによる再計算省略は、この測定条件で速度改善を示した。正式runへのmemo採用・全9条件での同等性・実データでの短縮率は、今回の受入には含めない。

［記録］§312、共有ログ2本、trial/main.jsonl、trial/main_time.txt、現行測定コードを照合した。§312のログ・JSONLの4つのSHA-256は報告値と一致し、JSONLのscript・依存11 sourceのhashは現在値と一致した。起動ログの実行コードhashは承認時の値、両実行のHEADはfc28704で一致する。trial 25行・main 152行、終了ok・exit 0、時間記録のrc 0とJSONL hashの対応を確認した。本確認ではGPU・torch・private入力の読取り・測定の再実行は行っていない。

### 313.2 確認できた結果

- 小試行21秒＋本測定2491秒＝2512秒（約41.9分）。本測定のTERM上限は7200−21−60＝7119秒で、合計予算内。失敗・停止・OOMの記録はない。
- 本測定は4条件×3規模の12 case。verifyのlogits一致・合成loss一致、記録数＝再生数＝照合数、打切り0を確認した。勾配比較は有効で、全再生検証の全体相対L2差は約5.57e-6〜4.63e-5。期待parameterの自動除外は行われていない。
- warm-upを除くrep 1〜3の中央値を再集計し、memo/m1は約0.51216〜0.51909で§312.3と一致した。同一case/mode内のrep 1〜3の最大幅は約0.00651秒。比較記録のある全stepでlogitsと合成lossの一致を確認した。
- noneの8/15 windowは各条件でskipされている。8 windowは推定予算超過、15 windowは推定予算と空き容量の両方の条件に該当した。容量制約を無視した測定ではない。
- profileのFPS kernel行のSelf CUDA %はC0 93.38%、C1-1 93.36%、C2-1 93.37%、C1-4 94.68%で、FPSが主要な費用だったという説明と整合する。wrapper行とkernel行には同じ時間が現れるので足し合わせない。profileの割合を実データのepoch全体の割合と同一視しない。

### 313.3 解釈の範囲

「memoが合成入力で約半分の時間になった」という成果は明記してよい。再計算時の座標演算を省いたときにbackward時間が大きく減ることと、FPS profileは仮説を強く支持する。一方、計測対象は4条件・合成点順・1 stepであり、未測定5条件、実データ、optimizer更新を重ねた学習の同等性は別である。

勾配差が逐次同士の対照と同じ桁であることは有望な参考記録とする。ただし、少数反復の「同じ桁」は事前の許容条件を満たすことや統計的同等性の証明ではない。正式採用を検討する場合は、G-R/G-P等の既存契約に照らして検証する。Q6のとおり、今回の対照をseed間差の解釈には用いない。

§312.3のbackward比較では、C0の15 windowのm1/memoと、3 windowのnoneが例示されている。noneとの倍率を示す際は同じ3 windowのcaseで比較する。ピーク容量も対応する同じcaseで評価し、約76 B/点は容量合否の閾値にしない。

### 313.4 共有ログの絶対pathの扱い

各ログのwarningにある5件のsource pathはworkspace内のOpenPointsコードを指し、私的な入力データのpathは確認されなかった。またUserWarning本文にはPyTorchのbuild source pathも含まれる。したがって「共有ログは相対pathだけ」という条件への逸脱として記録するが、今回の測定結果を無効にしたり再実行したりする理由とはしない。

**元ログとhashは変更せず保持する。** 外部共有用にpathを置き換える場合は別の派生ファイルとし、元ログとの対応を記録する。次の測定script改修時にはwarningの文面を保持してsource pathを正規化する。warningを一括で隠して診断情報を失わないようにする。

### 313.5 §312.7への回答とユーザー判断

1. **小試行・本測定：受入。** 今回の合成測定は完了とする。追加GPU実行は依頼しない。
2. **解釈・ログ逸脱：** §313.3〜313.4の補足を現行管理書・調査書へ同期する。
3. **方式：ユーザー判断を求める。** 現在のS5-19の正式27 runを完了する目的では、管理側の既定の推奨は**A（残りもM-1、memoは次stageの第一候補）**とする。同じ固定source・経路で全seedをそろえ、未確定な実装・検証費用を追加せず完走できるためである。これはmemoの効果を否定する判断ではない。

**Bを優先する理由も十分にある。** 合成で約48〜49%のstep時間短縮が見え、後続にも同じbackboneを使うなら開発費用を回収できる可能性がある。Bを選ぶ場合は、まず実装・検証計画の作成を依頼する。全9条件の同等性・容量・全再生検証、限定実データでの時間確認、source/pins/A-CMP/Policyの更新、seed 42と100/200の経路差の扱い、追加工数・時間予算、Aへ戻る終了条件を具体化する。Bの選択だけで正式学習の方式変更やGPU検証を承認しない。

C（M-3）は今回の第一候補から外してよいが、「利点がない」とは断定しない。既存checkpoint切替を利用できるためmemoより実装が小さくなる可能性はある。一方、今回の容量結果と切替対象の実データ分布が未確定であり、現時点でB以上の優先度を与える根拠はない。

**ユーザーにはAで完走するか、Bの計画作成へ進むかを選択してもらう。** Aを選ぶ場合も残り360epochの更新した実行手順・見積りを提出し、時間予算と実行承認を受ける。Bの場合の追加検証予算も別途判断する。既承認の合成測定2時間を残りの学習や別の検証へ転用しない。正式27 run後の性能比較、K10-2、既存留保、internal_test封印を維持する。

### 313.6 ユーザー判断：B採用、seed 42との経路差容認と追加時間の概算（2026-11-17 JST）

**ユーザーはBを採用し、seed 42（M-1）とseed 100/200（memo）の実行経路差を容認した。** §313.5の方式選択待ちは解消し、memoの具体的な実装・検証計画の作成へ進む。seed 42をこの理由だけで再学習する費用は見積りに含めない。後続seedには全9条件で同じ承認済みmemo方式を用いる計画とし、経路差を比較記録へ明記する。数値・容量・来歴の検証要件は維持する。

以下は計画作成前の管理側の概算であり、GPU予算の承認や作業完了期限の保証ではない。試作の再生機構を利用し、モデル構造・損失・データ契約は変更せず、監査の修正往復を1〜2回と仮定する。

| 作業 | 実作業時間の概算 |
| --- | --- |
| 統合仕様、変更範囲、検証ケースと終了条件の固定 | 1〜2時間 |
| memoの正式実装、適用範囲と寿命管理、既存経路との切替・記録 | 3〜5時間 |
| CPU回帰・異常系検査と修正 | 2〜4時間 |
| 静的監査、GPU結果監査、修正往復、Policy・pins・A-CMP等の同期 | 4〜9時間 |
| **作業合計（GPU待ち時間を除く）** | **10〜20時間** |

| GPU検証 | GPU占有時間の概算 |
| --- | --- |
| 全9条件の合成確認：全再生・勾配・容量、必要な既存V2項目 | 1〜2時間 |
| 限定実データでの時間・容量・数値確認、正式経路への統合確認 | 1〜3時間 |
| 影響する既存検証の再確認と、原因を特定した修正の確認枠 | 1〜3時間 |
| **GPU合計** | **3〜8時間** |

合成測定の実績41.9分を、全9条件・統合版と必要な回帰へ拡張することがGPU見積りの基礎である。実データの代表ケース数と必須回帰の範囲は未確定なので幅を持たせた。V3/E4等について過去の受入を継承できる範囲と再実行が必要な範囲を計画で明示する。GPUの修正確認枠は自動再試行の許可ではない。

作業とGPU処理を直列に置くと約13〜28時間。レビュー待ち・ユーザーの実機実行待ちを含む進行目安は概ね2〜4日だが、稼働時間と往復回数に依存する。新たな長期診断が必要なら、この見積りのまま調査を延長せず、別サブステップと本題復帰条件を設定する。

**時間予算の提案：まずGPU検証を合計最大8時間の枠で計画する。** 具体的なケース数、各処理の上限、停止・回収と予算の計測範囲を提出して承認を受ける。枠を超えそうなら本題への復帰案も含めて再判断する。今回の合成測定2時間の残額は流用しない。

費用対効果の参考として、段階IIの266,776秒÷171epoch×360epochは約156.0時間である。学習部分が約93%という既存概算を使い、実データでも学習時間比が0.52なら残りは約86.4時間（約69.7時間減）、0.70なら約112.5時間（約43.5時間減）となる。**これは仮定に基づく感度計算で、実データの予測値ではない。** 限定実データの実測後に、追加検証・実装費用と合わせて段階III・IVの予算を再計算する。

実装チャットはこの判断を同期し、Bの統合仕様・検証計画を提出する。GPU検証の開始、方式の正式受入、残り360epochの開始は、それぞれ具体手順・結果と予算に基づいて判断する。

### 313.7 ユーザー回答：追加予算承認とseed 100問題時の復帰条件（2026-11-17 JST）

**ユーザーはBの追加予算として、実作業最大20時間・GPU検証最大8時間を承認した。** 判断の根拠は、今回のseed 100/200の360epochだけでなく、その後の検証にも及ぶ時間短縮への期待である。§313.6の追加予算の判断待ちは解消する。同じ範囲・上限での再了承は求めず、実作業とGPU占有時間を分けて累積記録する。上限を超える見込みとなった場合は延長を自動適用せず報告する。

**承認条件：seed 100（9条件×20epoch＝180epoch）の実行中または実行結果の確認で問題が発生した場合、memo方式の継続を一時中断し、先にM-1によるseed 100/200の360epoch学習へ戻る。** この条件をBの統合仕様・実施計画に明記する。

- seed 100の実行結果を確認する区切りを設け、確認前にseed 200へ自動移行しない。実行中に問題が発覚した場合も、後続runへ進めず、既定の停止・回収手順で記録を保持する。
- 実装チャットは、停止・OOM・非有限値・数値検証不成立・記録や契約の不整合などの検出条件と、完走後の受入確認項目を具体計画へ落とす。既知の許容された揺らぎと問題を区別し、性能値を途中で見て有利な方式を選ぶ運用にはしない。問題を認めた後に、その場の閾値緩和や自動再実行でmemoの継続を優先しない。
- 復帰時はseed 42の受入済みM-1 runを保持する。memoで実行したseed 100の途中・完了記録も保持し、M-1の正式比較へ混在させない。M-1のseed 100/200は固定の初期化契約から別のrunとして計360epochを実行する計画とし、memo checkpointからのresumeでM-1完走扱いにしない。
- 原因と復帰根拠を記録したうえで、M-1の学習完了を優先する。memoの深い診断・改修は本題から分離して後続へ回す。これはBの将来の効果を否定する判断ではなく、正式比較の完了を優先する停止条件である。

今回承認された20時間・8時間は実装・監査・検証の追加予算であり、360epochの正式学習時間とは別枠である。具体計画にはmemoでの正式学習と、条件発動時のM-1復帰の実行手順・時間見積りを併記する。M-1へ戻る方針はユーザー決定済みとして扱い、復帰時の記録・出力先・sourceの固定方法を事前に準備する。各GPU実行の具体手順の監査と正式学習の時間上限の確定は引き続き行う。

実装チャットは管理書・調査書へ本回答を同期し、この予算と復帰条件を前提にBの計画作成を進める。K10-2・既存留保・internal_test封印を維持する。

## 314. §313の同期と、座標演算memo（B）の統合仕様・実施計画の提出（2026-11-17 JST）

§313（合成測定の受入、B採用、seed 42との経路差の容認、実作業最大20時間・GPU検証最大8時間の承認、seed 100で問題が出たときのM-1への復帰条件）を、管理書・調査書へ同期した。§313.4の共有ログの絶対pathの扱い（元のログとhashを保持、次の改修でwarningの文面を保ったままpathを正規化、warningを一括で隠さない）も同期した。commit `83fe45f`（§312）は`clean: yes`、exit 0。

### 314.1 提出する計画

[座標演算memo（B）の統合仕様と実施計画](stage5_s5_19_s19_9_memo_plan.md) 版1（SHA-256 `6173c4d05eda8ec24f0547384e4eb00a83aab8970d659c5d00e03c1d07c9ac7a`）。要点：

- **統合（§2）：** 新しいmodule `stage5/s519/geometry_memo.py`に試作を移し、`model.py`の2か所のcheckpointに`context_fn`を渡す。試作の複製の経路（`forward_video_memo`）は使わない。正式学習では、再生のたびに順序・件数・型・shape・dtype・deviceを確かめ（値の照合はしない）、不整合は`geometry_memo_invalid`で止める。
- **記録（§2.3）：** 実行方式`recompute`（`m1`／`m1_geometry_memo`）を、構造ではなく学習の契約に入れる。起動値`--recompute`は必須で、resumeで変えられない。構造hash・初期artifact・pinsの対象は変えない（`checkpoint.mode`は構造の記録に含まれるため、memoを新しい`checkpoint_mode`にすると構造hashが変わる。コードで確認：`config.py:270`）。`m1`のrunでは差し替えを行わず、今の固定sourceと同じ呼出しのままにする。
- **source（§2.5）：** memoを入れたcommitを段階III・IVの新しい固定source（R_B）とし、R_B用の門を既存とは別に追加する。seed 42の受入の記録は書き換えない。
- **検証（§3）：** CPU（memoの論理・異常系、M-1の経路が変わらないこと、既存の回帰とA-CMP）と、GPU（VB-G1：全9条件の合成で全再生・G-R・G-P・容量C・時間、VB-G2：学習の入口の統合、VB-G3：V3と同じ3動画での実データの時間・容量・数値、VB-G4：修正の確認の枠。合計最大8時間）。
- **正式学習（§4）：** seed 100・200用の新しい外側の手順を作る。memoのrunは`s5_19_formal_memo/`に分けて置く。seed 100の完了後に確認の区切りを置く。
- **停止と復帰（§5）：** 実行中の停止条件、seed 100の完了後の確認項目（構造と時間の記録だけ、性能値は見ない）、M-1への復帰の手順（memoのrunを保持して正式比較に使わない、sourceを`75b794d`と同じ内容に戻す、固定の初期化から`s5_19_formal/`に18 runを新しく作る）。正式学習の前に合格できない場合や、実データの時間の比が0.9以上の場合は、Aへ戻すかを諮る。
- **予算（§6）：** 実作業は報告の節ごとに推定で、GPUは外側の手順の時間の記録で、累計を記録する。現在まで、実作業は約1.5時間（本計画の作成、推定）、GPUは0時間。

### 314.2 管理側への依頼

1. 計画（版1）を監査してほしい。
2. 計画§8の判断（J-B1：I-7への補足、J-B2：memoのrunの出力先、J-B3：M-1へ戻るときのsource、J-B4：正式学習で値の照合を使わない、J-B5：VB-G3の実データと読取りの範囲、J-B6：時間の比0.9の目安）に回答してほしい。
3. 問題がなければ、P1（実装とCPU検査、R_Bの門の追加）への着手を承認してほしい。GPU検証と段階III・IVの開始は、それぞれ後の段で承認を受ける。

K10-2、既存の留保、internal_testの封印を維持する。

## 315. 管理回答：S314とmemo統合計画版1の監査（2026-11-17 JST）

### 315.1 結論と確認範囲

**Bの方向性と段階的な承認手順は妥当。ただし計画全体の受入とP1の着手承認は、以下のMB-R1〜R4を修正した計画の確認まで保留する。** 文書修正は進めてよい。ユーザー決定済みのB採用、seed間の経路差容認、20時間・8時間の追加予算、seed 100問題時の復帰条件は変更せず、再承認を求めない。

［文書・コード］S313〜314、memo計画版1、現行管理書・高速化調査、Policyの学習契約・I-7・勾配／resume検証、既存実装と試作の関連箇所を照合した。提出計画のSHA-256はS314.1と一致し、受領時HEADは`fde93ef`、作業treeはcleanだった。本監査ではGPU、torchによる検査、private入力の読取り、正式学習は行っていない。S312の測定を再実行したものではない。

### 315.2 計画の修正依頼

| ID | 指摘と修正内容 | 解消時点 |
| --- | --- | --- |
| MB-R1 | **実作業予算の範囲が承認と異なる。** 計画§6は管理側監査を除外しているが、S313.6〜313.7の20時間には静的監査・結果監査と修正往復を含む。計画・実装・CPU検査・双方の監査／対応・同期を含めて推定累計を記録し、同じ時間の二重計上は避ける。ユーザー待ち・GPU待ちと実作業を区別する。現在の約1.5時間は実装側の計画作成分であり、総額の確定値としない | P1承認前に計り方を修正 |
| MB-R2 | **旧source復帰と新CLIの組合せが成立しない。** 計画§5.3はStage5を`75b794d`相当に戻す一方、§4の新launcherで`--recompute m1`を渡す。旧入口には新引数・新契約がないため、そのままでは実行できない。旧source向けの入口引数・記録schema・source照合を選ぶ外側の分岐を明記する。seed 42専用の門を18 runへ無条件に転用せず、共通照合とseed/run対応の変更部分を分ける。旧sourceと承認済みpinsの関係も明示し、復帰用sourceを固定して文書・記録・memo成果を保持する。単に『既存の門がそのまま使える』とはしない | P1前に設計を修正。復帰経路のCPU合成確認・監査はseed 100開始前に完了 |
| MB-R3 | **G-R／G-Pの省略とparameter差への流用を修正する。** G-RはD1＋参照backwardで比較し、本番の揺らぐbackwardを完全一致判定へ直結しない。G-Pは両側反復からのnoise、H1の前提、比較単位、必須負例、未定義・needs_reviewの扱いを既存仕様から引き継ぐ。M-1側だけのnoiseでは不十分。VB-G2の更新後parameter差に勾配のG-P閾値をそのまま適用しない。更新前勾配をGで確認し、更新・clip・optimizer state・counter・契約の統合確認と更新後差の参考記録を分ける。数値的な更新後差を合否条件へ追加するなら別の事前根拠と基準を提出する。VB-G3の『(a)(b)が合格』も参照対象が曖昧なので、具体的な必須項目へ書き換える | P1前に検証契約を修正。具体case一覧・反復数・所要時間はGPU承認前に固定 |
| MB-R4 | **常時検査と既存経路の保持を検証可能にする。** 値を再計算しない場合、出力shape等を何と照合するかを明記する。保存出力の自己照合だけにせず、演算の引数・入力の構造・区間との対応を確かめ、異なる呼出しへの誤再生を拒否する。module全体のball query／three_nn差し替え後に同一processでM-1を測る場合もあるため、process分離または安全な復元などで、M-1対照がどの関数を呼ぶかを固定する。early-stopと異常の区別、memoの解放も検査対象にする。V3/E4はmemo不使用だけを理由に一括継承せず、CLI・契約・source変更の影響を項目別に分類する | P1前に設計を補足。実装差分に対する継承／再検査一覧はGPU承認前に監査 |

MB-R3は基準を厳しく追加する依頼ではなく、Policy §7.3と既存G-R／G-Pを正確に適用するための修正である。特にneeds_reviewを自動的にpassへ読み替えない。検証用D1・参照backwardを本番学習へ持ち込まない。

### 315.3 J-B1〜B6への回答

| ID | 管理回答 |
| --- | --- |
| J-B1 | **補足追記を採用する。** checkpoint区間はM-1を維持し、実行方式名は`m1_geometry_memo`とする。M-2/M-3とは区別する。parameterに依存しない座標演算のみを対象とし、学習特徴の勾配を切らない適用条件を明記する。Policyへの追記はユーザーの採用判断と検証待ちの状態を区別し、正式受入済みとは書かない |
| J-B2 | **出力先の分離を採用する。** `s5_19_formal_memo/`を使い、最終比較ではseed・条件・方式・source・runを明示した対応表を使う。復帰時にはmemo runを保持しつつ正式比較から除外し、ディレクトリを一括収集して混在させない |
| J-B3 | **旧source（`75b794d`相当）へ戻す推奨を採用する。** ただしMB-R2の修正が条件。R_Bの`m1`を旧sourceと同じものとして扱わない。旧source用launcherと契約の接続を事前確認し、固定初期化から18 runを新規作成する。memo checkpointからresumeしない |
| J-B4 | **正式学習で値の照合を行わない案を採用する。** 全再生の値照合は検証用に限定する。MB-R4の常時検査、異常停止、寿命管理は維持する。verifyを外した本番設定自体の容量・時間・勾配も検証する |
| J-B5 | **既存V3の同じ3動画を候補とする案を採用する。** 今回はデータ読取りやGPU実行の承認ではない。既承認の動画identity・split・読取り項目と、loss/backwardに必要なlabel・valid_mask等を照合してP4へ提出する。既存の読取り範囲内なら重複の同意を求めず、拡張が必要な場合だけ追加判断を求める。『新しい読取りはしない』は未確認の断定なので修正する |
| J-B6 | **時間比0.9以上を管理再判断の目安とする案を採用する。** 自動不合格や自動A切替にはしない。warm-up・verify・profileを除いた対応するM-1／memo測定の反復・集約方法と、条件別の結果の扱いを測定前に固定する。1 stepの比をepoch全体の短縮率と同一視せず、後続検証への利益も判断材料に残す |

### 315.4 次の依頼と承認境界

実装チャットは計画を改版し、上記4件への対応とJ-B1〜B6を報告書に返信する。管理書・調査書には現行判断を同期し、計画には最終更新日を加える。P1の対象には本体だけでなく必要な検査・gate・launcher変更も列挙し、VB-Sの『変更を本体数ファイルに限る』という記載と整合させる。

seed 100の完了判定では、『見積り』と停止用の『上限』を分ける。通常の時間変動を許容する範囲を実測後・開始前に固定し、点推定を少し超えただけで問題扱いする記載は避ける。一方、実際に契約違反等の問題を認めた後は、ユーザー条件どおりmemoを止めてM-1の360epochを優先する。

**現時点で追加のユーザー判断は不要。** GPU8時間・実作業20時間は承認済みだが、具体的なGPU手順と正式学習時間の承認を代替しない。読取り範囲の追加、予算超過、正式学習の時間予算等が具体化した段階で必要な判断だけを求める。K10-2・既存留保・internal_test封印を維持する。

## 316. §315の同期、memo計画版2（MB-R1〜R4の修正、J-B1〜B6の反映）（2026-11-17 JST）

§315（版1の監査、MB-R1〜R4、J-B1〜B6の回答）を、計画・管理書・調査書へ同期した。J-B1により、Policyに補足I-7a（ユーザー採用・検証待ち、正式受入済みとは書かない）を追加した。commit `fde93ef`（§314）は`clean: yes`、exit 0。

[memo計画](stage5_s5_19_s19_9_memo_plan.md) 版2（SHA-256 `7f02258d4b419e53a06781be71a36455a2aa5f9b2d6658703802d62855082712`）。

### 316.1 MB-R1〜R4への対応

| ID | 対応（計画の節） |
| --- | --- |
| MB-R1 | 実作業20時間の範囲を、計画・実装・CPU検査・管理側の静的監査と結果監査・修正の往復・両側の文書の同期を含むものに改めた。ユーザーの実行待ち・GPUの処理待ち・監査の順番待ちは含めない。実装側は節ごとの推定、管理側は監査の節に管理側の推定を書いてもらって計上し、二重に数えない。現在の記録は実装側の約3時間（版1・版2）で、総額の確定値ではない（§6）。**管理側には、§315の監査とこれ以降の各監査の節に、作業時間の推定を書いてほしい。** |
| MB-R2 | seed 100・200の外側の手順に、`memo`と`m1_legacy`（復帰）の2つの分岐を明記した。それぞれのsourceの照合（R_B／`75b794d`と同じ内容）、A-CMP（R_Bで再実行／受入済みrun）、入口の引数（`--recompute`を渡す／渡さない）、記録のschema、出力先を分けた。共通の照合（pins、J-1、資源、GPU、予算、clean）とseed・runの照合を分け、seed 42の段階I・IIの照合を18 runへ転用しない。pinsはsourceに依存しないので両分岐で同じ。復帰用のsourceは、R_BのStage5の変更を`75b794d`の内容へ戻すcommitとし、既存の`stage5_diff`の規則で照合する（docsと記録は戻さない）。復帰の分岐の合成検査（VB-C4）と監査は、seed 100の開始前に終える（§4.2、§5.3） |
| MB-R3 | VB-G1を既存のG比較の契約へ改めた：G-RはD1と参照backwardで、検証processの中だけで行い、needs_reviewを自動でpassにしない。G-Pは両側の反復（`R,Q,R,Q,R,Q,R,R`）から`noise=max(noise_R,noise_Q)`、閾値`max(1e-3,10×noise)`、D_P2、未定義はinconclusive。H1（参照と本番の差≤1e-3）。必須負例は、別windowのmemoの再生（常時の検査での停止を期待）と、FPSのindexのずれ（G-Rのfail・G-PのD_P1）。VB-G2は、更新前の勾配をGで比べ、更新・clip・optimizerのstate・counter・契約・resumeの統合確認を合否とし、更新後のparameterの差は参考の記録だけにした。VB-G3は必須項目（全再生の照合、本番の設定の勾配の完全性、容量）と記録（時間の比）に書き換えた。case一覧・反復数・所要時間はGPU承認の前に固定する（§3.2） |
| MB-R4 | 常時の検査を、保存した出力ではなく、その呼出しの実際の引数と入力に対して行う形にした：演算の名前と順番、件数、scalarの引数、入力のshape・dtype・device、入力の値（記録時の入力tensorへの参照とGPU上で比べ、動画のbackwardの終わりに1回だけ読む）、区間の識別、消費数。早期打切りの例外（`_StopRecomputationError`）だけを打切りとして通し、他は異常と記録する。再計算の終わりに記録と入力の参照を消し、二度目の再生を拒否する。差し替えは`install`／`restore`の対にし、同じprocessでM-1を測るときは元の関数への復元を`is`で確かめ、各stepに呼んだ関数を記録する。既存の検証（A-CMP、V1、V2、V3、E4、J-1）を、影響の経路ごとに分類した（§2.1、§2.6）。分類の一覧は、実装の差分と一緒にGPU承認の前に監査を受ける |

### 316.2 J-B1〜B6と§315.4の反映

- J-B1〜B6は、計画§8の表のとおり反映した。J-B5は「新しい読取りはしない」という断定を削り、読取りの範囲をP4で照合して提出する形にした。J-B6は、集約（rep 1〜3の中央値の比を条件ごとに出し、9条件の中央値を代表値とする。warm-up・verify・profileを除く）を測定の前に固定した。
- §315.4：計画に最終更新日を加えた。P1の対象に、本体のほか、検査、門、GPU検証の道具、正式学習の外側の手順を列挙し、VB-Sの監査の範囲をそれと同じにした（§7）。seed 100の完了の確認では、見積りと停止の上限を分け、各runの上限はVB-G3の後・seed 100の開始前に固定する（点の見積りを少し超えただけでは問題としない。§4.4、§5.1）。

### 316.3 管理側への依頼

1. 計画版2を確認し、MB-R1〜R4が解消したかを判断してほしい。
2. 問題がなければ、P1（実装とCPU検査）への着手を承認してほしい。GPU検証、方式の正式受入、段階III・IVの開始は、それぞれ後の段で承認を受ける。
3. MB-R1のとおり、管理側の監査の作業時間の推定を、各監査の節に書いてほしい。

**予算の累計（推定）：** 実装側の実作業は約3時間、管理側は未計上、GPUは0時間。K10-2、既存の留保、internal_testの封印を維持する。

## 317. 管理回答：S316・memo計画版2の再監査とP1着手承認（2026-11-17 JST）

### 317.1 結論と確認範囲

**S315でP1を保留した主要な計画上の不整合は解消した。§317.3の補足を計画へ反映し、それを実装条件としてP1（実装とCPU検査）へ着手することを承認する。** この補足の文書同期だけを理由に、もう一度着手承認待ちに戻す必要はない。実装・CPU結果はP2で監査する。GPU検証、memo方式の正式受入、正式学習の開始は今回の承認に含めない。

［文書・コード］S316、memo計画版2、Policy I-7a、既存G比較の統合仕様A2、現行trainerのbackwardからoptimizer更新までの経路を照合した。関連管理書・調査書・索引の更新も対象とした。受領時HEADは`85e82f5`、作業treeはclean。計画のSHA-256は`7f02258d4b419e53a06781be71a36455a2aa5f9b2d6658703802d62855082712`でS316と一致する。今回のcommitは文書6ファイルの更新であり、統合実装の成立を確認したものではない。GPU・torch検査・private入力の読取りは行っていない。

### 317.2 MB-R1〜R4の再判定

| ID | 判定 | 確認した修正と残る検証 |
| --- | --- | --- |
| MB-R1 | 計画上解消 | 計画§6に管理側の静的・結果監査と両側の同期を含め、待ち時間・重複計上を除いた。管理側の推定は§317.4で補う |
| MB-R2 | 計画上解消 | §4.2で`memo`／`m1_legacy`を分離し、旧sourceでは`--recompute`を渡さず、旧schemaを使う。source依存とseed/run依存の照合、pins例外、文書・記録の保持を区別した。復帰側VB-C4と監査をseed 100開始前に完了する。実際に旧sourceへ戻した状態で外側の手順が残り実行できることは実装時に確認する |
| MB-R3 | 合成検証の主要修正を確認 | G-RにD1＋参照backward、G-Pに両側noise・H1・未定義と負例分類を戻し、更新後parameter差へのG-P流用を取り除いた。具体caseと反復時間、実データ側の比較は§317.3に従いP2/P4で確認する |
| MB-R4 | 設計の主要修正を確認 | 実引数・入力・区間との対応、install/restore、early-stopの区別、解放、既存検証の影響分類を追加した。新たに導入した入力値の遅延照合について、§317.3の異常停止・参照保持の条件を実装へ反映する |

J-B1〜B6の採用内容、Policyの「ユーザー採用・検証待ち」、見積りと停止上限の分離、P1対象一覧の拡張は管理回答と整合する。追加の方式選択は不要。

### 317.3 P1への実装条件と後続監査項目

1. **入力値の遅延照合は、更新前に必ず判定する。** 計画§2.1はGPU上の不一致flagを動画backwardの最後で読む設計になった。現行trainerでは`loss.s_v.backward()`の後、groupの正規化・clip・`optimizer.step()`へ進むため、flagの回収と`geometry_memo_invalid`の送出を、その前に置く。再計算終了時に入力・出力を解放しても、判定用flagとエラーの帰属情報は回収まで残す。例外時も回収・解放し、教師のない動画等でbackwardを呼ばない経路でも参照を残さない。異常注入時にoptimizer更新が起きないことをCPUで検査する。Policy I-7aの「再生の前に…値…を確かめ」とは時点が異なるため、メタ情報は即時、値はGPU照合後にbackward終了時・更新前に確定する、と同期する。
2. **入力tensorへの参照は過去の値のsnapshotではない。** copyせず保持する設計自体は許容するが、in-place変更があると保存側も書き換わる。記録時のtensor version等による変更拒否と、対象経路での入力不変条件を明示し、同じ参照を書き換えた負例を含める。保存出力についても型・tuple長・shape・dtype・deviceの検査を落とさず、演算の入力・引数から期待する仕様と照合する。入力参照と比較flagの追加費用を含めた正式設定で容量・速度を測る。「速さは失われない」は保証とせず、既存の合成0.51〜0.52倍を新版の実績として扱わない。
3. **実データの有限勾配だけをM-1との数値比較の代わりにしない。** 版2のVB-G3(r2)は勾配完全性の確認で、版1にあったM-1対memoのG-P比較が明記されていない。全再生一致・合成G比較・実データ有限性はそれぞれ別の証拠である。P4の具体手順には、既承認の読取り範囲内で行うM-1対memoのG-P比較を明示する。対象・反復の縮小が8時間枠内の実行に必要なら、根拠を示して実行前に管理判断を受ける。黙って削除したまま正式受入の根拠にしない。
4. **負例・resume・回帰の具体化はP2で確認する。** FPS indexを1つずらしても、勾配差が必ずG-P閾値以上になるとは限らない。注入位置・有効なindex範囲・注入された証拠を固定し、missedを記録して合格へ読み替えない。N-M1とN-M2でどの常時検査を維持／迂回するかも明記する。GPU resumeは方式不一致の拒否だけでなく、既存S4-6の復元状態と次forward/backwardの契約を保持する。E4/J-1の既存結果を使う場合も、source以外の適用条件・入力指紋・環境が変わっていないことを門で確認する。

これらはP1の実装・検査で具体化する条件であり、現時点で新たなGPU調査や独立した長期診断を依頼するものではない。復帰用の外側の手順はStage5差分を戻しても保持できる配置とし、旧source・schemaとの接続をVB-C4で確認する。既存記録やsourceをこの監査のために変更・復帰しない。

### 317.4 管理側の工数記録と承認境界

S316の依頼に応じ、予算管理用の概算として、**S315の監査・追記を約0.5時間、本S317の再監査・追記を約0.25時間、管理側計約0.75時間**と記録する。これは厳密な稼働ログによる実測ではなく、作業内容からの遡及的な推定である。実装側の申告約3時間と合わせ、現時点の実作業累計は**概算約3.75時間／20時間**、今回追加枠のGPU実行は報告上0時間／8時間。待ち時間を含めず、同じ監査を同期時に再計上しない。今後の実績により推定を訂正する場合は根拠を残す。

**追加のユーザー判断は現時点では不要。** P1を進め、実装差分・CPU検査結果・影響分類・GPUの具体caseと時間上限をP2へ提出する。既承認20時間・8時間の延長、読取り範囲の拡張、正式学習時間の承認が必要になった場合に限り、その具体内容を提示する。seed 100問題時のM-1による360epochへの復帰、seed 100受入前のseed 200禁止、K10-2とinternal_test封印を維持する。

## 318. §317の同期（memo計画版3、Policy I-7aの照合の時点）、P1の着手（2026-11-17 JST）

§317（版2の再監査、§317.3の実装条件つきでP1の着手を承認、管理側の工数の記録）を、計画・Policy・管理書・調査書へ同期した。commit `85e82f5`（§316）は`clean: yes`、exit 0。

[memo計画](stage5_s5_19_s19_9_memo_plan.md) 版3（SHA-256 `c250b065fccbe5f0d52f363c9502939ce4e0a3dc714e03b3e1078e07013eec51`）。§317.3の4項目の反映：

| 項目 | 反映（計画の節） |
| --- | --- |
| 1 値の照合の時点 | 入力の値の照合flagは、動画1本の`loss.s_v.backward()`の直後、次の動画とgroupの正規化・clip・`optimizer.step()`の前に、trainerが`finalize()`で読み、不一致なら`geometry_memo_invalid`を送出する（コードで確認：`trainer.py`の`backward`はgroupの正規化・clip・stepより前にある）。flagと誤りの帰属は`finalize()`まで残し、`z_v=0`の動画と例外の経路でも参照を残さない。不一致の注入でoptimizerの更新が起きないことをCPUで検査する。Policy I-7aの文を「構造はその場で、値はbackwardの直後・更新の前に確定」に改めた（§2.1、VB-C1） |
| 2 参照とin-place・出力の仕様 | 記録の時点のtensorの版（`_version`）を保持し、再生と`finalize()`の時点で変わっていれば拒否する。同じ参照を書き換える負例をCPU検査に入れる。再生する出力も、入力と引数から期待される仕様（型・tupleの長さ・shape・dtype・device）と照合する。「速さは失われない」を削り、入力の参照とflagの費用を含めた正式の設定で容量・速度を測ることにした（§2.1） |
| 3 実データのM-1対memo | VB-G3に(r5)としてM-1対memoのG-P（既に承認された読取りの範囲の中、本番の設定）を必須で加えた。縮める場合は実行前に管理側の判断を受ける（§3.2） |
| 4 負例・resume・継承 | N-M1（常時の検査をすべて維持）、N-M2a（検査を維持し、後段の入力の値の照合での停止を期待）、N-M2b（検査5だけを外し、G-RのfailとG-PのD_P1を期待）に分け、`missed`を合格に読み替えない。GPUのresumeは既存S4-6の契約を保つ。E4・J-1の継承は、source以外の適用の条件を門で確かめる。外側の手順はdocsに置き、Stage5の差分を戻しても残す（§3.2、§2.6、§4.2） |

**P1の着手：** 本節の文書をcommitした後、計画§7のP1の対象（本体、検査、門、GPU検証の道具、正式学習の外側の手順）の実装とCPU検査に着手する。結果はP2で提出する。

**予算の累計（推定）：** 実装側約3.3時間（計画版1〜3）、管理側約0.75時間（§317.4）、合計約4.05時間／20時間。GPU 0時間／8時間。K10-2、既存の留保、internal_testの封印を維持する。

## 319. P1の1段目：memoの本体の実装とCPU検査（VB-C1・VB-C2）（2026-11-17 JST）

§317の承認に従い、文書をcommit（`18e3be3`、clean、exit 0）してから、P1のうち本体とCPU検査を実装した。残りのP1の対象（R_Bの門とA-CMP、GPU検証の道具、正式学習の外側の手順と合成検査）は、2段目以降で提出する。ローカルでは`py_compile`と`bash -n`だけを行った。CPU検査と既存の回帰は、実機で実行する（§319.4）。

### 319.1 変更したファイル

| ファイル | SHA-256 | 内容 |
| --- | --- | --- |
| `Stage5/stage5/s519/geometry_memo.py`（新規） | `5560d685f63c1f73a41592f5907a2ac9442151c4150136743b2d2b307fa40b20` | 区間ごとの記録と再生、常時の検査、`GeometryMemoSession`（`context_fn`、`finalize`、`release`、`reraise`）、`Installation`（install／restoreと`is`の確認）、`entry_points_state`、方式名の検査 |
| `Stage5/stage5/s519/model.py` | `4364ffaccc308d7b17c1e3fa18f216a4319bbc5e443e765d0fda76d570a98e35` | `forward_video(..., geometry_memo=None)`。sessionのときだけ2か所の`checkpoint`に`context_fn`を渡す。`None`のときは今と同じ呼出し |
| `Stage5/stage5/s519/trainer.py` | `82ac464e870e23049f8bc3daeff60af674e5e34d9621f2bebe598fb99a884176` | `train_epoch(..., geometry_memo=False)`。memoのときだけepochの間installし、動画ごとにsessionを作り、backwardの直後（groupの正規化・clip・stepより前）に`finalize()`、例外の経路で`release()` |
| `Stage5/stage5/s519/config.py` | `2144d9a323136ec0099c3c98edf3c0b677ae7844cd72489cb596c4b805b3b118` | `build_training_contract(..., recompute)`と`requested_record(..., recompute)`（必須）。契約に`recompute: {mode, memo_version}` |
| `Stage5/stage5/s519/state.py` | `f91b66285b2bafd309e86faf29b1dbf70b7ba8ae5dcb42292e30c6513428a039` | checkpointの記録で、requestedと契約の`recompute`が一致しなければ`checkpoint_spec_invalid`（両方ないseed 42の記録は通る） |
| `Stage5/stage5/s519/errors.py` | `3579b9dd0e0cb6ccef09bc398b357428e21245709e8470ac9af6a53609ebcd63` | 停止の符号`geometry_memo_invalid`を追加 |
| `Stage5/train_stage5_s5_19.py` | `c16f854267033bf227f8f745f5cf797f7cd1cf7174fb94209776601ed303355b` | 必須の`--recompute {m1, m1_geometry_memo}`を契約・requested・`train_epoch`へ渡す |
| `Stage5/train_stage5_s5_19.sh` | `9513d4643cac42df038cc0a4f18e962cffae291481dff007594c34a492fabf8a` | 必須の`RECOMPUTE`（既定値なし、値の検査）を`--recompute`で渡す |
| `Stage5/checks/dummy/check_dummy_s5_19_geometry_memo.py`（新規） | `925cae92798e2a884c603eb25c17746287c3b3ad4d976b01724f35b47b722b78` | VB-C1・VB-C2のCPU検査（35件） |
| `Stage5/checks/dummy/check_dummy_s5_19_input_check.py` | `b548bcd04740358a22305715e6d7fd258c9e9eb6ed2be8cbcf6b85bade1a01cc` | `.sh`の検査に`RECOMPUTE`を追加（欠落の拒否、値の拒否、`--recompute`の受渡し） |
| `Stage5/checks/dummy/s5_19_v1_fixtures.py`、`s5_19_v1_cases_train.py`、`s5_19_v1_cases_eval.py` | `8a79e3b3…6428`、`311cea56…ca42`、`cc09431e…bded` | V1の合成の入口・契約・requestedの記録に`recompute="m1"`を加えた（V1の検証IDとcaseの数は変えない） |

### 319.2 計画からの具体化（監査で確かめてほしい点）

1. **`forward_video`の引数：** 計画§2.2はboolとしたが、動画ごとの`GeometryMemoSession`を渡す形にした。sessionの持ち主（trainer）が`finalize()`と`release()`を確実に呼べるようにするためである。sessionでない値と`use_checkpoint=False`との組合せは`config_invalid`で拒否する。
2. **installの期間：** 計画§2.1は「modelを作った直後に1回」としたが、**memoの学習epochの間だけinstallし、epochの後にrestoreする**形にした。memoのrunでも、validation・評価・推論は元の関数を呼ぶ（計画より狭い適用）。
3. **in-placeの検査の時点：** 計画§2.1は「再生とfinalizeの時点」としたが、記録と入力の参照は再計算の終わりに解放するので、**再生の時点と、解放（再計算の終わり）の時点**で版を確かめる。finalizeの時点では参照を持たない。
4. **再計算されない区間：** backwardで出力が使われない区間は再計算されない。これは異常とせず、`not_recomputed`として数える（`z_v=0`の動画では全区間）。二度目の再生は拒否する。
5. **E4への影響：** `input_check`の記録のhashのうち、起動の手順に関するもの（`train_stage5_sh_sha256`、教師の規則）は`train_stage5.sh`（汎用の起動手順）を指し、`train_stage5_s5_19.sh`ではない（コードで確認：`input_check.py:41`）。今回の`.sh`の変更は、E4の記録の照合に影響しない。
6. **V1・A-CMPのsourceの一覧：** V1のsourceの一覧は`stage5/s519/*.py`をglobで集める（`check_dummy_s5_19_v1.py`の`package_files`）ので、新しいmoduleは自動で入る。A-CMPのsourceの照合は、計画どおりR_Bで作り直す（VB-C3、2段目）。

### 319.3 CPU検査（VB-C1・VB-C2）の内容

- **VB-C1（偽の座標演算、実際の非reentrantのcheckpoint、CPU）：** M-1との勾配のbitwiseの一致と、記録数＝再生数（早期打切りなし）。早期打切りあり（torchの既定）の通過。照合のmode（再実行して一致、違う結果の拒否）。拒否：順序、超過、scalarの引数、入力のshape、不足（正常な終わり）、入力の値（`finalize()`で初めて送出されること）、区間の識別、in-placeの変更、出力のdtype、二度目の再生、再計算中の別の例外（`recompute_exception`）。解放（記録・参照・flagが残らない、記録したtensorがweakrefで解放される、backwardなし・forwardの例外の経路）。install／restore（`is`の同一、二重のinstallの拒否、例外でもrestore、無効時の素通し）。方式名の検査とtorchの早期打切りの型の存在。
- **VB-C2（V1のstub model、CPU）：** M-1の`checkpoint`の呼出しの引数が`use_reentrant`だけで、installされないこと（C0・C1-1）。memoでは`context_fn`が加わること。`forward_video`と`train_epoch`の不正な組合せの拒否。memoの`train_epoch`の後に実際のOpenPointsの入口が元の関数に戻ること。**値の不一致を注入すると、`optimizer.step()`が一度も呼ばれずに`geometry_memo_invalid`で止まり、parameterが変わらないこと。** 契約の`recompute`（必須、記録、hashの違い、不正な値の拒否）、resumeでの方式の違いの拒否（両方向）、checkpointの記録の一致の検査、`recompute`のない旧記録の読込み、CLIの`--recompute`の必須と値の検査。

### 319.4 実機での実行の手順（CPU、GPUを使わない）

文書とコードをcommitした後に、次の3つを実行する。memoのCPU検査（35件）、既存のV1（30 ID・229件、変更の回帰）、4e4の自己検査（input_checkとV3の自己検査、`.sh`の変更の回帰）。V1と4e4は`.tmp/s5_19_verify/`に新しい記録を作る。これは開発中の回帰の確認で、正式のVB-C3（R_Bの確定後のV1とA-CMP）とは別である。

### 319.5 予算の累計（推定）

実装側：計画版1〜3が約3.3時間、本段（本体・CPU検査・同期）が約3時間、計約6.3時間。管理側：約0.75時間（§317.4）。合計約7.05時間／20時間。GPU 0時間／8時間。

### 319.6 管理側への依頼

CPU検査と回帰の結果が出た後に、本段の差分（§319.1）と§319.2の具体化を、P2の静的監査の一部として確認してほしい。2段目（R_Bの門とA-CMP、GPU検証の道具、外側の手順と合成検査）は、本段の結果の後に提出する。K10-2、既存の留保、internal_testの封印を維持する。

## 320. P1の1段目のCPU検査と回帰の結果（memo 35件・V1すべてpass、4e4に以前からの不整合1件）（2026-11-17 JST）

§319の文書とコードをcommitし（`5f96620`、15ファイル、clean、exit 0）、実機でCPU検査と回帰を実行した（GPUは使っていない）。

| ログ | SHA-256 |
| --- | --- |
| `.tmp/log_261117_s319_commit.log` | `beadf5357bf280791dfac16f4e3bb1871c83303241bbbf2b37889965f0bbfd25` |
| `.tmp/log_261117_s319_cpu_checks.log` | `ecf4590a23f79b002536ca3cf1a9af86eb26f9cfa04fa54064a70398ca0aecca` |

| 検査 | 結果 |
| --- | --- |
| memoのCPU検査（VB-C1・VB-C2） | **35 cases, 0 failed、exit 0** |
| V1（30 ID・229件） | **exit 0**、すべてpass（run `20261117T072259Z`、summary `d65671dd…6b536`） |
| 4e4の自己検査 | V3の自己検査127件はpass。input_checkの自己検査は263件のうち1件がfail（`pins:the_committed_file_is_unapproved`）、exit 4（run `20261117T072404Z`） |

### 320.1 input_checkの1件のfailの分析

- このcaseは、commitされたpinsファイル（`Stage5/checks/real_h5/s5_19_real_pins.json`）の`status`が`unapproved`であることを要求する（`check_dummy_s5_19_input_check.py:388`）。
- pinsファイルは、commit `5611169`（2026-11-10、§242で承認された値の記入）で`approved`になった（`75b794d`の時点では`unapproved`）。このcaseはそれ以降、必ず失敗する。
- 過去の4e4の実行9回（2026-11-06〜11-08）は、すべてpinsの承認より前で、すべてpassしている。pinsの承認の後に4e4を実行したのは今回が初めてである。
- 今回の変更は、pinsも`load_pins`も変えていない。件数は261件から263件に増えた。増えた2件は本段で加えた`.sh`の検査（`RECOMPUTE`の欠落と不正な値の拒否）で、どちらもpassした。

したがって、**今回の変更による回帰ではなく、pinsの承認（§242）とこの自己検査の期待値の間の、以前からの不整合**と判断する。

**修正の案（管理側の判断を求める）：** このcaseを、承認後の状態に合わせて「commitされたpinsは`approved`で、承認されたdigest（`7cfaf437…4690`）を渡したときだけ`require`つきで読め、digestなし・別のdigest・大文字のdigestでは読めない」ことを確かめる形に改める。既存の他のpinsのcase（承認の偽装の拒否など）は変えない。この修正は2段目に含め、4e4を再実行する。

### 320.2 管理側への依頼

1. memoのCPU検査とV1の結果を確認してほしい。
2. §320.1の分析と修正の案（自己検査の期待値を承認後の状態に合わせる）を判断してほしい。

2段目（R_Bの門とA-CMP、GPU検証の道具、外側の手順と合成検査、§320.1の修正）に進む。**予算の累計（推定）：** 実装側約6.55時間、管理側約0.75時間、合計約7.3時間／20時間。GPU 0時間／8時間。K10-2、既存の留保、internal_testの封印を維持する。

## 321. 管理回答：S320のCPU検査結果とP1本体差分の監査（2026-11-17 JST）

### 321.1 結論と確認範囲

**memoのCPU35件、V1の229件、V3自己検査127件の成功を確認する。S320.1のpins自己検査の修正案を採用する。P1の修正と2段目の開発は継続してよい。** ただし4e4全体は実際にexit 4であり、成功扱いにはしない。下記の保存記録の検証補強も依頼する。P1全体の受入、R_Bの確定、GPU検証、方式の正式受入、正式学習の開始は今回の確認に含めない。

［文書・コード・記録］S318〜S320、計画の関連条件、commit `18e3be3`→`5f96620`の本体・検査差分、CPUログ、V1と4e4の結果ファイル、pins承認commit `5611169`を照合した。受領時HEADは`2c8f1bd`、作業treeはclean。S320のログ2本のSHA-256、S319.1に完全なhashを掲載した10ファイル、V1 summaryのhashは現物と一致した。Python変更12ファイルの構文解析とlauncherの`bash -n`は通過。本監査ではtorch・GPU・private入力を使う検査は再実行していない。

### 321.2 CPU結果の確認と限界

| 対象 | 確認結果 | 扱い |
| --- | --- | --- |
| memo VB-C1/C2 | ログに35 cases、0 failed、exit 0。実際のcheckpointを使うCPU検査、異常時に更新前で停止する検査、install/restore・解放・方式不一致の拒否をコードと照合 | このCPU検査範囲の成功を確認。実GPUの座標演算・全9条件の成立や速度改善の認定ではない |
| V1 | results.jsonl 229行はすべてpass。summaryもexpected/received 229、collection_complete/all_required_pass true、missing/duplicatedなし | 開発中の回帰確認として受領。R_B確定後の正式VB-C3とは区別 |
| V3自己検査 | 127件、failedなし、exit 0 | 成功を確認。実データV3やmemoの実データG-Pの再実行ではない |
| input_check自己検査 | 263件中`pins:the_committed_file_is_unapproved`の1件がfail、exit 4 | 修正・再検査待ち。他の262件の成功で全体の失敗を上書きしない |

### 321.3 S320.1への回答：pins自己検査の修正を承認

指摘された自己検査は、現在も`committed["status"] == "unapproved"`を要求する。一方、承認commit `5611169`以降のpinsはapprovedであり、現在のファイルhashも承認済みの`7cfaf437af7787038eedeb6f7f5f9ef649cf5c9bd6a338874a118a6ca6524690`と一致する。今回の本体改修でpinsや`load_pins`を変更していないことから、**この失敗はmemo実装の回帰ではなく、承認済み状態に追従していなかった自己検査の期待値の不整合**と判断する。

S320.1の案どおり、承認された固定digestとapproved状態を確認し、正しいdigest＋必要sectionでの読込み成功、digest欠落・別値・大文字の拒否を検査する。期待digestを実行時の当該ファイルから自動生成して承認の代わりにしてはならない。既存の未承認・偽装・不足sectionの負例は維持する。実pinsを未承認へ戻すことや、`load_pins`の承認条件を緩めることは不要。

修正後に4e4を新しいrunへ再実行し、今回の失敗ログ・hashは保持する。自己検査の件数変更と新しい終了状態を報告する。この修正に追加のユーザー判断は不要。

### 321.4 本体差分の判定と修正依頼

**S319.2の具体化1〜3は妥当として採用する。** modelへboolではなく動画単位のsessionを渡すことで、trainerがfinalize/releaseの責任を持つ。epoch内だけのinstallとfinallyでのrestoreは評価時の経路を狭く保つ。入力versionを再生時と参照解放時に検査し、その後flagをfinalizeで回収する順序も整合する。計画のAPI・install期間・version確認時点を実装に合わせて同期する。

trainerではbackward直後のfinalizeがgroup正規化・clip・optimizer.stepより前にあり、例外時のreleaseと再分類、epoch終了時のrestoreも確認した。M-1側は元のcheckpoint引数を保つ。`z_v=0`での参照回収を含む。構造hashを変更せず学習契約へ方式を追加する方向性も適切。

**MB-C1（P1内で修正、GPU承認前に再監査）：保存された`recompute`のschema検証を補強する。** `state.py:spec_from_record`はrequestedと契約から取り出したmodeの等値だけを確認している。そのため両側が同じ不正なmodeである場合、契約の`recompute`が文字列の場合、memo_versionが欠落・不正な場合を、この入口では拒否できない。また`.get()`によって「キーがない旧記録」と「明示的null」が区別されない。通常の新規起動はbuilderで制限され、resumeでは契約比較も働くが、保存記録からの評価・推論の来歴検証はそれだけでは十分でない。

- 両側ともキーを持たない旧記録と、新方式の記録を存在判定で区別する。旧記録の互換読込みは維持する。
- 新記録はrequestedが許容されたmode文字列、契約が定めたmappingであることを確認する。現在のbuilderが生成する`m1`のmemo_version=nullと、`m1_geometry_memo`のmemo_version=1を明文化し、型も厳密に検査する（Trueや1.0を整数1と同一視しない）。未知mode・版や片側だけの欠落を拒否する。
- 保存hashが記録に整合する場合でも、不正schemaを拒否できる負例をCPU検査へ追加する。既存の方式不一致拒否と旧記録成功は残す。

**検査の補足（P1の残作業）：** 新moduleの出力仕様検査は実装されているが、CPU負例は全分岐を網羅しているわけではない。入力dtype/device、出力tuple長/device等の未検査分岐を、GPUを使わないfake/meta入力等で可能な範囲で補う。GPU依存で残る項目は一覧にしてP2へ提出する。`not_recomputed`はbackwardなし・未使用区間として許容できるが、GPU検証ではそれと「installされずmemoが一度も働いていない」を区別する。全再生検査で期待する区間・演算の記録数と再生数を確認し、0＝0だけで成立としない。これはP1開発継続を止めるものではなく、検証器で具体化すべき条件である。

### 321.5 次の作業・予算・ユーザー判断

実装チャットはpins自己検査とMB-C1を修正し、関連CPU検査・4e4の結果を提出する。予定の2段目（R_Bの門・A-CMP、GPU検証の道具、外側の手順とVB-C4）は引き続き開発してよい。GPU実行は、修正・CPU結果・具体的なcase／反復／上限・影響分類のP2監査後に判断する。

管理側の本監査・追記は予算管理用に**約0.5時間（作業内容による概算、実測ではない）**と記録する。管理側累計約1.25時間、S320の実装側申告約6.55時間と合わせ**約7.8時間／20時間**。追加枠のGPUは報告上0時間／8時間。二重計上しない。

**追加のユーザー判断は現時点では不要。** Bの採用とseed間経路差、seed 100問題時のM-1での360epoch復帰、seed 100受入前のseed 200禁止を維持する。K10-2・internal_test封印と正式学習の別予算を継続する。

## 322. §321の同期：pinsの自己検査の修正、MB-C1（記録した`recompute`のschema）、CPU検査の補足、2段目の着手（2026-11-17 JST）

§321（CPU結果の確認、pinsの自己検査の修正の承認、本体差分の判定、MB-C1、検査の補足）を同期した。commit `2c8f1bd`（§320）は`clean: yes`、exit 0。

### 322.1 変更

| ファイル | SHA-256 | 内容 |
| --- | --- | --- |
| `Stage5/checks/dummy/check_dummy_s5_19_input_check.py` | `acca70b0056cbef8eb01afb1e809f66f9e9936f499fa41409b7b783b8fe8a3de` | §321.3：`pins:the_committed_file_is_unapproved`を`pins:the_committed_file_is_the_approved_one`に置き換えた。commitされたpinsが`approved`・section `242`で、ファイルのdigestが**検査に書いた承認値**（`7cfaf437…4690`、§242.5。実行時にファイルから作らない）と一致し、そのdigestを渡したときだけ`require`つきで読め、digestなし・空・別の値・大文字では読めないこと。他のpinsのcase（未承認・偽装・不足section）は変えない。件数は263件のまま |
| `Stage5/stage5/s519/geometry_memo.py` | `c4b54d4d654dd5d417bcb8e1e5a1fda8a0d2d959601eb8f01c5085dd7f889ac4` | MB-C1：`contract_recompute(mode)`（契約の`recompute`の唯一の定義：`m1`はnull、`m1_geometry_memo`は整数1）と`check_recorded_recompute(requested, contract)`（両側ともキーがない旧記録だけを互換として通し、他は両側の存在、許された文字列、型まで一致するmappingを要求。未知のmode・版、片側だけ、明示的なnull、`True`・`1.0`を拒否）。`check_recompute_mode`は型も`str`に限った |
| `Stage5/stage5/s519/config.py` | `08b423e62b3eca2739358ce4fad37fda6df3cc1264104f8e9cae0a3a240ccc17` | 契約の`recompute`を`contract_recompute`で作る（値は前と同じ） |
| `Stage5/stage5/s519/state.py` | `52227a1565f11d083623f1f99d476bad1da255a5d7cc4699bb2d4f6bdda8f39c` | `spec_from_record`の照合を`check_recorded_recompute`に置き換えた（`.get()`による旧記録と明示的nullの混同をなくした） |
| `Stage5/checks/dummy/check_dummy_s5_19_geometry_memo.py` | `2efea9289d7b58a75e3ebbaebc21c3ef543fb623c003a805078a0e7c00d46a04` | 35件→52件。MB-C1の負例13件（両側が同じ未知のmode、文字列の契約、版の欠落・`True`・`1.0`・2、`m1`に版1、余分なkey、契約とrequestedのmodeの違い、片側だけ（2件）、明示的なnull、文字列でないmode）とbuilderの出力2種の受理1件。出力仕様の分岐（tupleの長さ、device、型、shape、dtype）1件。入力のdtypeとdevice（meta tensor）の拒否2件 |
| [memo計画](stage5_s5_19_s19_9_memo_plan.md) 版4 | `7f6af8fc62b5e90a9406ed6d71b98080fdf62cd7b445b8695e2b55d30b2a6766` | §321.4で採用された具体化（sessionの引数、epochの間だけのinstall、版の検査の時点、MB-C1のschema、全再生の検査で期待する記録数と再生数、`not_recomputed`とinstallされていない状態の区別）を同期した |

### 322.2 GPUでしか確かめられない項目（P2で提出する一覧の初版）

| 項目 | 確かめる段 |
| --- | --- |
| 実際の`pointnet2_batch_cuda`の座標演算の出力仕様（int32、shape）と、`torch.cuda.*Tensor`で作られる出力のdevice | VB-G1 |
| CUDAのbackwardが別のthreadで再計算するときの`ACTIVE`の扱いと、早期打切りの例外（torch 2.7.1） | VB-G1 |
| 入力の値の照合（GPU上の比較とflag）の費用と、保持する入力の追加メモリ | VB-G1（容量・時間） |
| 期待する区間・演算の記録数と再生数（条件ごとに固定）、installされていない状態との区別 | VB-G1 |
| 全9条件のG-R・G-P・H1と負例、容量C | VB-G1 |
| 実データでの全再生・勾配の完全性・容量・M-1対memoのG-P・時間の比 | VB-G3 |

### 322.3 実機での実行の手順（CPU）

memoのCPU検査（52件）と、4e4の自己検査（input_checkの263件とV3の127件）を、新しいrunで実行する。§320の失敗の記録とhashは保持する。

### 322.4 2段目の着手

2段目の対象を、次の順で開発する（計画§7のP1の一覧の残り）。

| 順 | 内容 |
| --- | --- |
| 2a | R_B用の門：Stage5の差分の照合（R_Bの固定revisionとの差がpinsだけ）、A-CMPのsourceの一覧の更新とR_BでのA-CMPの再実行の手順（CPU、S19-6と同じ方法） |
| 2b | GPU検証の道具：VB-G1・G2（既存のG比較の検証器を、R＝M-1、Q＝memoの型として拡張）とVB-G3の検証script、外側の手順。具体のcase・反復・上限の一覧 |
| 2c | seed 100・200の外側の手順（`memo`／`m1_legacy`の分岐）と、その合成検査（VB-C4） |

**予算の累計（推定）：** 実装側約7.5時間（本節の修正と同期、約0.95時間を含む）、管理側約1.25時間、合計約8.75時間／20時間。GPU 0時間／8時間。K10-2、既存の留保、internal_testの封印を維持する。

## 323. P1の修正の再検査（memo 52件・4e4すべてpass）、2段目の道具の設計（2026-11-17 JST）

§322のcommit（`5a93f59`、8ファイル、clean、exit 0）の後、実機でCPU検査を新しいrunで実行した（GPUは使っていない）。§320の失敗の記録とhashは保持している。

| ログ | SHA-256 | 結果 |
| --- | --- | --- |
| `.tmp/log_261117_s322_commit.log` | `a52594031757ced7668b34318ba833f6320df48eea0ffb189ee203293e466dfa` | commit `5a93f59`、clean、exit 0 |
| `.tmp/log_261117_s322_cpu_checks.log` | `0e2e60bda3ae43c6e202908d2d8c2c0138e84798039ee2e7ac4f186e37120cbf` | HEAD `5a93f59`。memoのCPU検査 **52 cases, 0 failed、exit 0**。4e4：input_checkの自己検査 **263件、failedなし**、V3の自己検査 **127件、failedなし**、**exit 0** |

pinsの自己検査（§321.3）とMB-C1（§321.4）の修正後の検査は、すべて通った。

### 323.1 2段目の順序の変更と道具の設計

GPU検証の道具も`Stage5/checks/dummy/`に置くので、R_B（Stage5の内容）を先に固定すると、道具を加えた時点でR_Bの門が通らなくなる。そこで、**2b（GPU検証の道具）→ 2c（正式学習の外側の手順とVB-C4）→ 2a（R_Bの確定、候補一覧、門、A-CMPの再実行）**の順に改めた。設計は[memo計画](stage5_s5_19_s19_9_memo_plan.md)版5（SHA-256 `df8535d0eeb4885d20c8262374d96274f7ec7e2c322023200b47e2c473f4b61c`）の§3.3に書いた。要点：

- **VB-G1・G2の道具：** 既存のG比較の検証器（3,385行）の枠組みへ型を加えず、比較の部品（`compare_exact`、`noise_of`、`rel_pair`、`dp_threshold`、`d_p1_met`、`d_p2_met`、`classify_detection`）と参照backward（`s5_19_v2_reference_backward.install`）を再利用する、独立の小さなscript（`check_dummy_s5_19_memo_gpu.py`）にする。監査の範囲を小さくするためである。
- **期待する演算の記録数：** 条件ごとに、M-1のforwardでの実際の座標演算の呼出しを数えて先に固定し、memoの記録数・再生数・照合数と照合する（0＝0では成立としない）。
- **R_Bの門：** 新しい候補一覧（V0の98件＋2段目までに加えたStage5のファイル、R_Bでのhash）と、標準libraryだけの照合（`rb_diff`、`rb_candidates`、`rb_acmp_accepted`）。seed 42の既存の門は変えない。

### 323.2 管理側への依頼

1. 再検査の結果（§323の表）を確認してほしい。
2. 2段目の順序の変更と道具の設計（計画§3.3）に、先に意見があれば示してほしい。実装は続けて行い、P2でまとめて提出する。

**予算の累計（推定）：** 実装側約8.05時間（本節の確認と設計、約0.5時間を含む）、管理側約1.25時間、合計約9.3時間／20時間。GPU 0時間／8時間。K10-2、既存の留保、internal_testの封印を維持する。

## 324. 管理回答：S323の再検査と2段目の設計監査（2026-11-17 JST）

### 324.1 結論と確認範囲

**S321で依頼したpins自己検査の修正、MB-C1の保存記録schema検証、CPU負例の補足を受け入れる。2段目の順序を2b→2c→2aへ変更すること、および比較部品を再利用する独立GPU検証器の方針を了承する。** §324.3を実装条件としてP1開発を継続してよい。今回の了承はGPU実行・P1全体の受入・正式学習開始の承認ではない。

［文書・コード・記録］S322〜S323、memo計画版5 §3.3、`2c8f1bd`→`5a93f59`の修正差分、既存比較部品・参照backward・A-CMPのsource収集方法を確認した。受領時HEADは`c1f39c8`、作業treeはclean。S322.1のコード5ファイル、S323のログ2本、計画版5のhashは報告値と一致。CPUログ中の4e4出力5ファイルのhashも現物と一致した。変更Python5ファイルの構文解析は通過。torch・GPU・privateデータを使う検査は再実行していない。

### 324.2 修正と再検査の判定

| 対象 | 確認結果 | 判定 |
| --- | --- | --- |
| pins自己検査 | 検査内の承認済み固定digest、approved・section 242、正しいdigestでの成功、欠落・空・別値・大文字での拒否を確認。実pinsやload_pinsの承認条件は変更していない | 解消 |
| MB-C1 | builderと保存記録の検証が`contract_recompute`を共用。キー両側欠落の旧記録と新schemaを区別し、mode・mappingのキー集合・memo_versionの値と型を検査。明示的null、片側欠落、未知mode・版、bool/floatを拒否 | 解消 |
| CPU補足 | 入力dtype/device、出力tuple長/device/型/shape/dtypeの負例、保存schemaの負例と両方式の正常記録受理を追加。旧記録の成功を保持 | 依頼した補足を確認 |
| 再検査 | HEAD `5a93f59`。memo 52 cases、0 failed、exit 0。4e4 run `20261117T073509Z`でinput_check263件・V3自己検査127件ともfailedなし、全体exit 0 | 修正後のCPU結果を受入 |

S320の失敗は履歴として保持し、今回の成功で過去の判定を書き換えない。S323ではV1全229件を再実行していないため、その旧結果を今回のsourceで再実行済みとは扱わない。R_B確定後のVB-C3で予定している正式回帰・A-CMPは別に実施する。

### 324.3 2段目の設計への回答と実装条件

**順序変更は妥当。** Stage5内の検証器を追加する前にR_Bを固定すると、その追加自体が差分となる。2b・2cを整えてから2aでR_Bを固定する。ただしA-CMPや後続検査でStage5の修正が必要になった場合はR_Bと依存する来歴を更新し、影響する検査を再確認する。承認済みseed 42のsource・記録は保持する。

**独立した検証器も妥当。** 既存の比較関数と参照backwardを使うことで判定の重複実装を避けられる。ただし比較関数だけでは既存検証器が担った完全性や設定の分離までは保証されない。以下をP2のコード・CPU合成検査で確認する。

1. **G-Rと本番設定の分離：** 同一process内でG-RからG-Pへ移る際は、参照backwardだけでなくcuDNNのdeterministic/benchmark等も本番設定に戻す。例外経路でも復元し、各passに実効設定を記録する。R/Qは同じ初期state・入力・RNG条件から開始し、memoのinstall/restore状態を確認する。
2. **完全性と誤分類の防止：** 期待case一覧、反復の欠落・重複、期待parameter集合、source/fixture一致、非有限値・未定義、H1・必須負例・needs_reviewの扱いを維持する。正常比較や負例が不成立なら、scriptのexit 0や一部caseのpassだけで全体を通さない。欠落・重複・source差替え・負例missed等をCPUで注入し集計側の拒否も確認する。
3. **演算数の基準：** M-1で計数する案を採用する。ただしC1/C2ではmemo対象の区間Aだけを数え、区間外の座標演算と混ぜない。条件・区間・演算別の期待値をmemo実行前に固定して記録する。計数対象の入口が正しく捕捉されていることも確認し、必要な演算が0件なら成立としない。一方、区間の構造上存在しない演算まで一律に非0を要求しない。計数用wrapperは時間測定前に復元する。
4. **R_Bの門の定義：** `git diff R_B HEAD -- Stage5`だけでは未commit・未追跡の変更を検出しない。共通のclean確認と実ファイルhashの照合を組み合わせる。計画§2.5のpins例外と§3.3の差分空条件は、R_Bにも承認済みpinsを含めて差分空を要求するのか、pinsを別検査するのか明記して統一する。どちらでもpins承認値の検査は必須とする。
5. **A-CMPと候補一覧の対応：** A-CMPのsource集合は既存harness・package・CODE_FILESから構成され、R_B候補一覧全体と同じ集合とは限らない。両集合の関係を明示し、A-CMPが記録すべきsourceの欠落／余分／hash差を検出しつつ、候補一覧全体は別の門で照合する。67件のpassだけでなく、期待caseの完全性・来歴を確認する。実行結果を定数へ書くことと管理側の受入を区別する。

独立script化は検証契約の縮小を意味しない。VB-G1〜G3の具体case・反復・上限、実データ読取り範囲、resumeの確認項目は予定どおりP2/P4で提示する。これらの設計補足のために開発を止め、再度の着手承認待ちにする必要はない。

### 324.4 次の作業・予算・ユーザー判断

予定の2b→2c→2aで実装とCPU確認を進め、P2へ差分・結果・GPU実行手順を提出する。R_Bを固定しただけでGPU実行へ進まない。既承認のGPU8時間は合計枠であり、各段に独立して8時間を割り当てない。

本監査・追記の管理側工数は**約0.25時間（作業内容に基づく概算、実測ではない）**とし、管理側累計約1.5時間。実装側申告約8.05時間と合わせ**概算約9.55時間／20時間**、GPUは報告上0時間／8時間。残作業が上限を超える見込みなら、超過前に実装範囲・見積りを報告する。

**追加のユーザー判断は現時点では不要。** 方式・時間枠・復帰条件の再承認は求めない。seed 100問題時のM-1での360epoch復帰、seed 100受入前のseed 200禁止、K10-2・internal_test封印を維持する。

## 325. 2bの1段目：VB-G1の検証器・外側の手順・CPU合成検査、予算の見通し（2026-11-17 JST）

§324を管理書・計画（版6）へ同期した（commit `0d5ba5c`、clean、exit 0）。その後、2bのうちVB-G1の道具を実装した。ローカルでは`py_compile`と`bash -n`だけを行い、torchを使わない条件2の37件はローカルでもpassした。GPUは使っていない。

### 325.1 ファイル

| ファイル | SHA-256 | 内容 |
| --- | --- | --- |
| `Stage5/checks/dummy/check_dummy_s5_19_memo_gpu.py`（新規） | `b15833816420b9aef8d9c2b38880b40cda25bfc2afebad4a063aea413af6fcab` | VB-G1。条件ごとに別processで、count（条件3：M-1のforwardで、C0は窓の全経路、C1・C2は区間Aだけの座標演算を数え、wrapperを`is`で戻して確かめる。区間の外は別に数える）、u23（V2の`capture_calls`・`op_check`・`forward_maintained`を再利用し、受理された演算だけを参照backwardにする）、gr（D1と参照backward、順`R,Q,R,Q,R,Q,R,R`、`compare_exact`）、gp（本番の設定を確かめ、両側の最初の3回のnoise、閾値、正常比較、D_P2）、h1（全体と群、≤1e-3）、replay（`verify`、早期打切りなし、区間数＝窓数、区間ごと・演算ごとの記録数がcountと一致、再生数＝記録数＝照合数、打切り0、logits・lossのbitwiseの一致）、production（本番の設定のmemo、勾配の完全性、時間とpeakの記録）、負例N-M1・N-M2a・N-M2b（A2.4の分類）。capacity（R-3の最大のL、2動画のK＝2の更新group、margin_effective≥10%）。各passに実効の設定と幾何の入口の状態を記録する（条件1）。判定（`judge_preset`、`judge_capacity`、`aggregate`）は記録だけから行い、9条件の欠け・重複・sourceの違い・失敗の行・終了の欠け・負例の`missed`等を拒否し、`needs_review`をpassにしない（条件2） |
| `Stage5/stage5/s519/geometry_memo.py` | `08df4adf4a4e753651854ccd54237b2f378be36603ba133302a91ed9ce28220f` | 区間ごと・演算ごとの記録数（`op_counts`）と`per_region`の要約を加えた（countとの照合のため）。他の動作は変えていない |
| `Stage5/checks/dummy/check_dummy_s5_19_memo_gpu_test.py`（新規） | `02574de6c7a4ff9f731e97b1882dd1ac7b7728d672ea9e79dfb24f5473214882` | CPU合成検査45件。条件1（D1の後と例外の後に本番の設定へ戻る、passの設定・入口の状態の拒否）、条件2（完全な記録のpass、`needs_review`、拒否27種、容量、9条件の集計とCLIの終了コード）、条件3（C0・C1の区間の内外の数え分け、`is`での復元、例外での復元）、負例の注入の関数 |
| `docs/stage5/s5-19/stage5_s5_19_memo_gpu_run.sh`（新規） | `6cc93e2136d97099701432d557dfebc79c808d9b830ffe4d5b510693fa687e44` | 外側の手順。clean・GPUの専有を確かめ、g1を9条件、続けてcapacityを9条件、固定の順で1回ずつ実行する（各`timeout` 900秒＋60秒、全体の上限6600秒）。最初の失敗で止め（再試行・skipなし）、最後に集計の判定。出力は`.tmp/s5_19_speed/vbg1/<UTC>/`、相対pathだけを表示 |

**設計上の選択：** V2のU0（条件によらない参照演算の単体の検査）は再実行せず、受入済みのV2から継承する。条件ごとのU2・U3は、その条件の実際の呼出しで再実行する。管理側の判断を求める。

### 325.2 予算の見通し（§324.4による事前の報告）

現在の累計（推定）：実装側約10.55時間（本段約2.5時間を含む）、管理側約1.5時間、合計約12.05時間／20時間。GPU 0時間／8時間。

残りの作業の見込み（推定）：VB-G2（学習の入口の統合とresume）約1.5時間、VB-G3（実データの検証script）約1.5時間、検証の外側の手順の合成検査約1時間、2c（正式学習の外側の手順とVB-C4）約2時間、2a（R_Bの確定・門・A-CMP）約1時間、計約7時間。これに管理側の監査（数回、計1〜1.5時間）が加わり、**合計は約20〜20.5時間となり、上限の20時間に達するか、わずかに超える見込み**である。

範囲を絞る案（管理側の判断を求める）：
- (a) VB-G2のresumeの確認を、既存のGPUの合成run（`s5_19_v2_fixtures.GpuRun`）による「memoでの新規→resumeの通過」と「方式の違うresumeの拒否」に限り、S4-6の復元直後の完全一致・次のF・Gは既存のV2のresumeの検査の継承とする（約0.5時間の削減）。
- (b) 検証の外側の手順の合成検査を、memoの小試行の手順の合成検査（§310で28件pass）の仕組みの使い回しに限る（約0.3時間の削減）。

どちらも検証の契約を縮めるものなので、採否は管理側に委ねる。延長が要る場合は、その時点で具体の内訳を示してユーザーの判断を求める。

### 325.3 実機での実行の手順（CPU）

commitの後に、memoのCPU検査（52件、`geometry_memo.py`の変更の回帰）と、VB-G1の検証器のCPU合成検査（45件）を実行する。

### 325.4 管理側への依頼

1. 本段の差分（§325.1）と、U0を継承する選択を確認してほしい。
2. §325.2の予算の見通しと、範囲を絞る案(a)(b)を判断してほしい。

GPU実行は、P2の監査と承認の後に行う。K10-2、既存の留保、internal_testの封印を維持する。

## 326. 管理回答：S325の確認結果とVB-G1・予算案への回答（2026-11-20 JST）

### 326.1 結論と確認範囲

**既承認の範囲内で開発を継続してよい。ただし、VB-G1のGPU実行前に§326.2の3件を修正し、CPU検査結果とともに再監査へ提出する。** GPU実行、P1全体の受入、memo方式の正式受入、正式学習開始は承認しない。

［文書・コード］S325、`check_dummy_s5_19_memo_gpu.py`、同CPU検査script、`stage5_s5_19_memo_gpu_run.sh`、再利用する参照backwardの関連箇所を静的に確認した。確認時HEADは`966e46c`、作業treeはcleanだった。本確認でGPU・torch検査・private入力の読取りは行っていない。S325時点ではCPU合成検査45件の実機結果は未提出で、報告されたローカルの条件2の37件成功と区別する。

### 326.2 GPU実行前の修正依頼

| ID | 指摘 | 依頼する修正と確認 |
| --- | --- | --- |
| MB-G1 | **容量検証が更新group全体を測っていない。** `run_capacity()`は2動画のbackwardを累積するが、正規化・clip・AdamW更新がない。この測定だけではoptimizer state等を含む「K＝2の更新group」の容量を確認できない | 正式設定の更新境界まで含めて測定する。optimizer stateの初回生成と保持後の状態について測定範囲を明示し、必要なpeakを含める。更新group完了の記録と、容量判定の対象区間をCPU検査・GPU手順へ反映する |
| MB-G2 | **容量側の9条件の完全性が保証されない。** `aggregate()`はg1側をPRESETSと照合する一方、capacity側は空でないことしか要求していない。一部条件の記録だけでも全体passになり得る | capacity側もPRESETSの9条件との完全一致を要求する。1条件欠落・余分な条件・重複指定等を負例として確認し、不完全な記録を全体passにしない |
| MB-G3 | **G-Rの反復不一致が合否に反映されない。** `r_repeats_identical`と`q_repeats_identical`は記録されるが、`judge_preset()`で確認していない | 両側の反復一致を必要条件として判定し、false・欠落時にpassへ進めない。Rだけ不一致、Qだけ不一致、両方または記録欠落のCPU負例を追加する。反復不一致が出た場合は記録を保持して判断し、最初のR/Qの一致だけで通さない |

これは今回確認した指摘であり、未完成のVB-G2・VB-G3や外側の手順を含むP2全体の監査完了を意味しない。修正後の本体・検証器・集計器の対応を再確認する。

### 326.3 S325の判断依頼への回答

| 判断事項 | 回答 |
| --- | --- |
| U0を既存V2から継承する案 | **条件付きで可。** 受入済みU0の記録と、参照実装・検査コード・依存環境の対応を示す。変更がある場合は継承可能な根拠または影響部分の再検査を提示する。条件ごとのU2/U3は予定どおり実際の呼出しで再実行し、受理された演算だけを参照backwardに使う |
| 削減案(a)：VB-G2のresumeを新規→resume通過・方式不一致拒否に限定 | **採用しない。** memo導入後の復元状態および次forward/backwardは、旧M-1のresume検査だけでは保証できない。既存のS4-6の復元直後の一致・次F/Gを保持する。既存fixtureや検査部品の再利用による工数削減は可 |
| 削減案(b)：旧小試行launcherの合成検査の仕組みを再利用 | **仕組みの再利用は可。検証契約の削減は承認しない。** 新launcher固有の条件列挙、失敗時の後続停止、累積時間上限、TERM/KILL・記録回収等を検査する。旧28件の成功だけを新launcherの検査済み根拠にしない |

### 326.4 次の作業・時間予算・ユーザー判断

実装チャットは§326.2を修正し、memo本体の回帰と検証器のCPU合成結果を提出する。U0継承の根拠と、検査契約を維持した残作業の見積りを併せて更新する。今回の修正・再検査・再監査の費用も見積りに含める。

S325の累計約12.05時間と残作業・監査の見込みだけでも約20〜20.5時間であり、今回の修正余裕は別途必要になる。管理側の本確認・追記は**約0.25時間（作業内容に基づく概算、実測ではない）**として計上し、管理側累計約1.75時間、実装側申告約10.55時間と合わせ**現時点の概算約12.3時間／20時間**とする。GPUは報告上0時間／8時間。後続の見積りと既に計上した監査を二重に数えない。

**追加時間が必要な場合はユーザー判断が必要。現時点では延長額を確定せず、更新した内訳と追加上限案を提出する。** 上限20時間の自動延長や、費用を収めるための必須検証の削除は行わない。既承認枠内の修正・開発は継続可能だが、枠を超える作業への着手は追加承認後とする。GPU8時間の増額は今回求めない。

B採用・seed間の経路差容認、seed 100問題時のM-1での360epoch復帰、seed 100受入前のseed 200禁止、正式学習時間の別枠、K10-2・internal_test封印を維持する。

## 327. §325の実機結果、§326のMB-G1〜G3の修正、U0の継承の根拠、予算の更新と追加の上限案（2026-11-20 JST）

### 327.1 §325のCPU検査の実機結果

commit `966e46c`（§325、6ファイル、clean、exit 0。`.tmp/log_261117_s325_commit.log` `e6a8fa50dae1cd1a85b03c54242127fcd657cf10b1eefd1d4857a7d6378c8c34`）の後、実機で実行した（`.tmp/log_261120_s325_cpu_checks.log` `dfccbe154a0f1bd42241906da52b575c9859e61452ea14b15a7cbf02e31c709f`）。memoのCPU検査 **52 cases, 0 failed、exit 0**（`geometry_memo.py`の変更の回帰）。VB-G1の検証器のCPU合成検査 **45 cases, 0 failed、exit 0**。

### 327.2 MB-G1〜G3の修正

| ID | 修正 | ファイル（SHA-256） |
| --- | --- | --- |
| MB-G1 | `run_capacity`を、正式の更新境界まで測る形にした。2動画のforward・backward（各動画の後に`finalize()`）、Z_Gでの除算、norm 10のclip、固定の契約のAdamWのstep、zero_gradまでを1つの更新groupとし、**group 1（stepでoptimizerのstateを初めて作る）とgroup 2（stateを保持したまま）**の2回を測る。各groupのpeakはその開始でresetし、判定はpeakの大きい方のgroup（測定の区間：そのgroupの最初のforwardの開始からstepの終わりまで）。記録に、groupごとのpeak・境界・stateの有無、groups_completed＝2、updates＝2、memo_finalized＝4、stateが1回目に作られ2回目に保持されたことを書き、判定でそれを要求する | `check_dummy_s5_19_memo_gpu.py`（`6bba020058ae1ede6d993331fa555a0cd6621cd713ad7e5f58beb98711e6aa8d`） |
| MB-G2 | `aggregate`で、capacityの側もPRESETSの9条件と**完全に一致**することを要求する（欠け・余分な名前を拒否。CLIは同じpresetの重複の指定を使い方の誤りとして拒否） | 同上 |
| MB-G3 | `judge_preset`で、G-RのRの反復の一致とQの反復の一致の両方を必要とし、falseや記録の欠けではpassに進めない（R1とQ1の一致だけでは通さない） | 同上 |

CPU合成検査は45件→52件（`check_dummy_s5_19_memo_gpu_test.py`、`31d9a4e2db9ab8905f61b785c057788538cd9ed775a5253f5eea727b738dccab`）。MB-G3の負例4件（Rだけ不一致、Qだけ不一致、記録の欠け、両方不一致でR1＝Q1）、MB-G2の負例3件（capacityの1条件の欠け、余分な名前、別の条件の記録）とCLIの重複・欠けの終了コード、MB-G1の負例（groupの不足、更新の不足、stateが作られない、動画の不足、10%未満）。torchを使わない条件2の44件は、ローカルでもpassした。

### 327.3 U0の継承の根拠（§326.3）

| 項目 | 確認 |
| --- | --- |
| 受入済みのU0の記録 | 正式V2のrun `20261109T015726Z`（summary `295b3962…f619`、122件、collection_complete・all_required_pass true）の`g_records.jsonl`（`51a0472f…ecf0`）の`U0-R`と`U0-P`：stateはcompleted、validはtrue、reasonsは空、`unit_verified_ops`は4演算すべて（grouping、gather_group、gather_subsample、three_interpolate）、`candidate_conditions_met`はtrue |
| 参照の実装と検査のコード | U0の記録の`source_sha256`のうち`s5_19_v2_reference_backward.py`、`s5_19_v2_g_path.py`、`s5_19_verify_common.py`のhashは、現在のファイルと一致する（本チャットが再計算）。memoの変更はこれらのファイルを変えていない |
| 依存の環境 | J-1の環境は、段階IIの両gateで受入時と同じ（§304.1）。GPU実行の外側の手順でも環境を記録する |

参照backwardの演算（grouping、gather、three_interpolate）は、memoが置き換える座標演算（FPS、ball query、three_nn）とは別で、memoの導入で変わらない。条件ごとのU2・U3は、計画どおりその条件の実際の呼出しで再実行し、受理された演算だけを参照backwardに使う。

### 327.4 予算の更新と追加の上限案（§326.4、ユーザーの判断が必要）

現在の累計（推定）：実装側約11.55時間（本節の修正・根拠・同期、約1時間を含む）、管理側約1.75時間、合計約13.3時間／20時間。GPU 0時間／8時間。

検証の契約を維持した残りの見込み（推定）：

| 作業 | 見込み |
| --- | --- |
| VB-G2（学習の入口の統合、S4-6の復元直後の一致と次のF・Gを含むresume。既存のfixture・部品を再利用） | 約2時間 |
| VB-G3（実データの検証script、読取りの範囲の照合） | 約1.5時間 |
| VB-G1の外側の手順の合成検査（新しいlauncher固有の条件列挙、後続の停止、累積の上限、TERM・KILL、記録の回収） | 約1時間 |
| 2c（seed 100・200の外側の手順の2分岐とVB-C4） | 約2時間 |
| 2a（R_Bの確定、候補一覧、門、A-CMPの再実行） | 約1時間 |
| 実機の再検査・同期・修正の往復の余裕 | 約1時間 |
| 管理側の監査（P2までの残り） | 約1.5時間 |
| 計 | 約10時間 |

**見込みの合計は約23.3時間で、承認済みの20時間を約3.3時間超える。** 追加の上限として**5時間（実作業の上限を20時間から25時間へ）**を提案する（見込みの超過分に、修正の往復の余裕を加えた値）。GPU 8時間の増額は求めない。既に承認された20時間の範囲の作業は続け、20時間を超える作業には、ユーザーの判断の後に着手する。

### 327.5 管理側への依頼

1. MB-G1〜G3の修正（§327.2）とU0の継承の根拠（§327.3）を再監査してほしい。
2. §327.4の追加の上限案（実作業＋5時間）について、ユーザーの判断を仲介してほしい。

GPU実行はP2の監査と承認の後に行う。K10-2、既存の留保、internal_testの封印を維持する。

## 328. §327の実機結果、VB-G2の実装（S4-6を維持）、予算（2026-11-20 JST）

commit `04d90bb`（§327、clean、exit 0、`.tmp/log_261120_s327_commit.log`）の後、VB-G1の検証器のCPU合成検査は **52 cases, 0 failed、exit 0**（`.tmp/log_261120_s327_cpu_checks.log`）。

### 328.1 VB-G2（`check_dummy_s5_19_memo_gpu.py`の`--part g2`）

| 段 | 内容 |
| --- | --- |
| cli_new | V2のGPUの合成CLI run（`s5_19_v2_fixtures.GpuRun`、実際のbackbone）を`--recompute m1_geometry_memo`でepoch 1まで。checkpointが作られる時点の状態（model、optimizer、RNG、sampler、counters）をV-SR-2と同じ方法でcaptureする。checkpointの契約とrequestedに`recompute`があること |
| cli_resume | epoch 2までmemoでresume。exit 0、更新があること、`recompute`の記録 |
| cli_mode_refused | epoch 1の写しを`m1`でresume：`run_identity_mismatch`または`resume_contract_mismatch`で止まり、ファイルが変わらないこと |
| restore（S4-6、§326.3で(a)は不採用） | epoch 1の写しを`resume_run`で復元し、model・optimizer・counters・samplerの状態・記録・次の順序・RNG（保存と実物、resumeの直後と実物）・契約の`recompute`の完全一致 |
| next_fg | 未保存のmodel（captureした状態を読み込んだもの）とresumeしたmodelの次のforward・backwardを、両側memoで、G-R（D1＋参照backward、反復の一致を含む）、G-P（両側のnoise、閾値、D_P2）、H1、F（S4-1：logitsの最大絶対差≤1e-5、lossの相対差≤1e-6）で比べる。U2・U3はこの条件で再実行 |
| pre_update | `train_epoch`の最初のgroupを、M-1（R）とmemo（Q）で、stepの時点で勾配をcaptureして止める（順`R,Q,R,Q,R,Q,R,R`）。G-Pの契約で比べ、毎回、幾何の入口が元に戻ること |
| post_update | 各側1回、実際にstepして、parameterの差を**参考の記録だけ**にする（勾配のG-Pの閾値をparameterに適用しない） |

- M-1とmemoのpass、U2・U3、G-R・G-P・H1・Fの比較を、VB-G1と共通の関数（`pass_on`、`u23_check`、`g_compare`）にまとめた。
- 集計（`aggregate`）は、g1・g2・capacityの**3種すべてで9条件の完全一致**を要求する。外側の手順は、g1→g2→capacityの順に各9条件を実行する（各`timeout` 900秒、全体6600秒、最初の失敗で停止）。

| ファイル | SHA-256 |
| --- | --- |
| `Stage5/checks/dummy/check_dummy_s5_19_memo_gpu.py` | `777dda6243fb5a8e2aba9023974987733ed6d1f935e34dbfaea863a9097ac7c2` |
| `Stage5/checks/dummy/check_dummy_s5_19_memo_gpu_test.py`（70件） | `e38f464c7d1c9eef70a41eea85f3f45afa471b79a1f6f158be3171cdf2ec4223` |
| `docs/stage5/s5-19/stage5_s5_19_memo_gpu_run.sh` | `90f1eccc982ee31ff2a10bf9e5825714dc3344ad1d666fb402b441b769dc7a92` |

CPU合成検査は52件→70件（g2の判定：完全な記録のpass、`needs_review`、拒否19種。集計：g2の欠け、CLIのg2の欠け）。torchを使わない62件は、ローカルでもpassした。

### 328.2 予算

累計（推定）：実装側約13.35時間（本節約1.8時間を含む）、管理側約1.75時間、合計約15.1時間／20時間。GPU 0時間／8時間。残りの見込み（VB-G3約1.5、VB-G1/G2の外側の手順の合成検査約1、2c約2、2a約1、再検査・修正の余裕約1、管理側の監査約1.5）は約8時間で、合計約23時間。§327.4の追加の上限案（実作業＋5時間）への判断を待ちながら、20時間の範囲で作業を続ける。

### 328.3 管理側への依頼

VB-G2の設計（§328.1）を確認してほしい。CPU合成検査の実機結果は、commitの後に報告する。GPU実行はP2の監査と承認の後に行う。K10-2、既存の留保、internal_testの封印を維持する。

## 329. §328の実機結果、VB-G3の読取りの範囲の照合（拡張が必要）と設計、VB-G1/G2の外側の手順の合成検査（2026-11-20 JST）

commit `652cc92`（§328、clean、exit 0、`.tmp/log_261120_s328_commit.log`）の後、VB-G1/G2の検証器のCPU合成検査は **70 cases, 0 failed、exit 0**（`.tmp/log_261120_s328_cpu_checks.log`）。

### 329.1 VB-G3の読取りの範囲の照合（J-B5、§315.3）

既に承認されたV3（S19-8）のE3の読取りの範囲は、§231.4のとおり「選んだ3動画のH5（**既存のloaderが読むkey。GTは読まれるが、選定、合否、共有には使わない**）、S5-18のcheckpoint」で、上限は60分・private 1 MB・GPU専有、予測は保存しない、である（コードでも、E3の`predict_split`はdatasetを通してlabelとvalid_maskを読み、集計に渡す：`check_stage5_s5_19_v3.py:459`）。

VB-G3の必須項目のうち、(r2)（本番の設定のmemoの勾配の完全性）と(r5)（M-1対memoのG-P）は、**GT（label・valid_mask）からlossを作り、backwardで勾配を出し、その比較を合否に使う**。また(r1)の照合でも、lossのbitwiseの一致を確かめる。これは、V3で承認された「GTは合否に使わない」を超える。**読取りのkeyと動画は同じ（既存のloaderが読むkey、凍結した3動画）だが、GTの用途が広がる**ので、J-B5の「拡張が必要な場合」に当たると判断する。

**拡張の内容（案。ユーザーと管理側の判断を求める）：**

| 項目 | 案 |
| --- | --- |
| 対象 | V3のE2で凍結した3動画（`selection_DO_NOT_SHARE.json`、privateに置かれたまま。凍結のhashで照合し、選び直さない）。internal_testとほかの動画には触れない |
| 読むkey | 既存のloaderが読むkey（V3のE3と同じ。新しいkeyはない） |
| GTの用途（拡張） | lossとbackwardの計算、およびその勾配の比較（G-P）・logitsとlossの一致・勾配の完全性の判定に使う。**lossの値・勾配の値・動画ごとの値は共有しない**。共有するのは、一致の可否、相対差（勾配のrel L2、noise、閾値）、件数、時間、peak、hashだけ。性能値（AP等）は計算しない |
| 出力 | privateに作業の記録、共有には列挙した値だけ（V3と同じ仕組み：`s5_19_real_common`の子process、列挙した共有値、固定の符号） |
| 上限（案） | GPUの上限は計画§3.2のVB-G3の3時間の中。具体の処理と上限は、本節の判断の後にP4の手順で提出する |

### 329.2 VB-G3の設計（案）

V3のrunnerの仕組み（gate、privateの子process、列挙した共有値）を再利用し、条件ごとに次を行う：(r1) 3動画のそれぞれで全再生の照合（早期打切りなし、`verify`）、(r2) 本番の設定のmemoの1 step（勾配の完全性、常時の検査の停止なし）、(r3) 最大の動画（m_max）で容量、(r4) 中央の動画（m_median）でM-1とmemoの時間（rep 0〜3、§3.2の集約）、(r5) M-1対memoのG-P（`g_compare`のG-Pの部分を再利用、m_medianの動画で）。U2・U3は条件ごとにm_medianの最初のwindowで行う。所要時間は、合成の測定と段階IIの実測から見積もり、P4で示す。**実装は、§329.1の判断の後に行う**（判断が「拡張しない」なら、(r2)と(r5)を実データから外す計画への改訂が必要で、その場合は計画の版を上げて諮る）。

### 329.3 VB-G1/G2の外側の手順の合成検査（§326.3 (b)）

`docs/stage5/s5-19/stage5_s5_19_memo_gpu_run_test.sh`（新規、SHA-256 `f73129508a5b9a6c2a5afcce55f666d4a2f0bb839f1c8a19947364fb85accc6a`、19件）。memoの小試行の手順の検査の**仕組み**（偽の検証器、偽のnvidia-smi、使い捨てのgit repository、上限を置換した写し）を再利用し、**このlauncher固有の条件**を検査する：置換が3行だけ、全targetの成功でexit 0・固定の順（g1×9→g2×9（`--work`つき）→capacity×9）・集計に3種27の名前、新しいrun directoryに27の記録と集計・読取り専用、相対pathだけ、作業ツリーのclean、集計の不合格でexit 4、途中のtargetの失敗で後続（capacity・集計）を止める、上限超過のTERM（rc 124）と子processの回収、TERMの無視からKILL（rc 137）と子の回収・group外のprocessの保護、全体の上限で開始前に止める（exit 5）、GPUのprocessあり・nvidia-smiの失敗・dirtyで拒否（exit 3）、PYの未設定。旧28件の結果を、このlauncherの根拠にはしない。

### 329.4 予算

累計（推定）：実装側約14.35時間（本節約1時間を含む）、管理側約1.75時間、合計約16.1時間／20時間。GPU 0時間／8時間。残りの見込み（VB-G3約1.5、2c約2、2a約1、再検査・修正の余裕約1、管理側の監査約1.5）は約7時間で、合計約23時間。§327.4の追加の上限案（実作業＋5時間）の判断を待つ。

### 329.5 管理側への依頼

1. §329.1のVB-G3の読取りの範囲（GTの用途の拡張）について、ユーザーの判断を仲介してほしい。
2. §329.2のVB-G3の設計と、§329.3の合成検査を確認してほしい。
3. §327.4の追加の上限案の判断を、あわせて仲介してほしい。

K10-2、既存の留保、internal_testの封印を維持する。

### 329.6 追記：外側の手順の合成検査の実機結果（19件中3件fail）、原因と修正

§329のcommit（`7bb839f`、clean、exit 0、`.tmp/log_261120_s329_commit.log`）の後、実機で合成検査を実行した（`.tmp/log_261120_s329_run_test.log`）。**19 cases, 3 failed、exit 1。** failは、途中のtargetの失敗で後続を止める件、TERM（rc 124）の件、TERMの無視からKILL（rc 137）の件の3件。

**原因：** launcherは出力のdirectoryの名前をUTCの秒（`.tmp/s5_19_speed/vbg1/<UTC>/`）で作り、既にあれば拒否する（exit 3）。偽のtargetはすぐ終わるので、短いrunが同じ秒の中で終わると、次のrunが同じ名前になって拒否された。3件とも、直前のrunが短い（集計の不合格の件、13 targetで止まる件、即時に拒否された件）。TERMとKILLの件では偽の検証器が起動しておらず、子のpidのfileがなかった。**launcherの判定は仕様どおり（同じdirectoryを再使用しない）で、検査の側の実行間隔の問題である。** また、pidのfileがないときに子processの回収の検査（2件）が空のまま通っていた（検査の弱点）。

**修正：**
- 検査：各runの前に1.1秒待ち、runごとに新しい秒になるようにした。子processの回収の検査は、pidのfileがなければ失敗とする。failのときはlauncherの出力の末尾（相対path）を表示する。同じ秒のdirectoryが既にあるときの拒否（exit 3、何も起動しない）を1件加えた（19件→20件）。
- launcher：directoryを`mkdir`（`-p`なし）で原子的に作り、既にあれば拒否する（存在の確認と作成の間の競合をなくした。拒否の終了コードは3のまま）。

| ファイル | SHA-256 |
| --- | --- |
| `docs/stage5/s5-19/stage5_s5_19_memo_gpu_run.sh` | `9d34aaf31f6fb1bcc5b460fc694423d87819ed7b1b8550bc0b11e667c0fea71f` |
| `docs/stage5/s5-19/stage5_s5_19_memo_gpu_run_test.sh`（20件） | `8d0e3cfacc676583898b9f9d5add0180feecce0d12f1e567680b7e66b4d952c9` |

修正後の実機の再実行の結果は、次の節で報告する。失敗のログとhashは保持する。予算（推定）：実装側約14.6時間、合計約16.35時間／20時間。

### 329.7 追記：再実行の結果（20件中3件fail）と、§329.6の原因の訂正

§329.6の修正をcommitし（`d98e45a`、clean、exit 0、`.tmp/log_261120_s329b_commit.log`）、実機で再実行した（`.tmp/log_261121_s329b_run_test.log`）。**20 cases, 3 failed、exit 1。** failは前回と同じ3件で、新しく加えた失敗時の出力の表示により、原因が分かった。

**訂正：§329.6で主な原因とした「同じ秒のdirectoryの拒否」は誤りだった。** 3件の検査は、件数を数えるshellの関数`calls`を`bash -c "…"`の中で呼んでいたが、関数は子のbashに渡らない（`calls: コマンドが見つかりません`、比較の式が壊れる）。前回の3件も同じ原因である。launcher自身は、3件とも期待どおりに動いていた（途中の失敗・TERM・KILLのいずれも`exit=4`で止まり、その時点までの記録だけが作られた）。同じ秒の重なりは、前回のTERM・KILLの件でpidのfileがなかったことに関わった可能性はあるが、failの主な原因ではない。§329.6の修正（実行間隔、pidのfileの必須、原子的な`mkdir`、同秒の拒否の1件）は、検査とlauncherを堅くするものとして残す。

**修正：** 検査で`export WORK; export -f calls`を行い、`bash -c`の中から関数とその変数を使えるようにした（`docs/stage5/s5-19/stage5_s5_19_memo_gpu_run_test.sh`、SHA-256 `3e4f875453c383fe0b7a56c57595770a0daf627084174dd0ae81b8dcab32ab38`、20件）。他の検査の関数は`bash -c`の外で呼ばれていることを確かめた。launcherは変えていない（`9d34aaf3…a71f`のまま）。

失敗の2つのログとhashは保持する。再実行の結果は次の節で報告する。予算（推定）：実装側約14.85時間、合計約16.6時間／20時間。
