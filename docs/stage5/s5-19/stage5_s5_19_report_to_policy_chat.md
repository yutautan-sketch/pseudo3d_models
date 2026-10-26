# S5-19 報告書（実装チャット → 総括管理チャット）

| 項目 | 内容 |
| --- | --- |
| 作成日 | 2026-10-20 JST |
| 最終更新日 | 2026-10-27 JST |
| 版 | 71（§77：D案計画の監査と条件付き実装承認） |
| 担当 | S5-19実装チャット |
| 対象依頼 | [実装引継ぎv2](stage5_s5_19_implementation_handoff.md) §10のS19-0、および2026-10-20の実装チャット開始依頼 |
| 状態 | **S19-0〜S19-3・S19-4a〜4d・4e-1・4e-2受入済み。4e-3は実装・静的監査の範囲で受入。初回V2は107 pass・15 inconclusiveで全体未合格（§53）。** 診断18対象の有効完了を確認。ユーザー採用によりB案の具体化＋C案の厳密検査維持を進め、識別力不足時はD案を検討する（§63）。§68の計画を監査し、§69の細部修正を反映する条件で設計用測定scriptの実装を承認。§74の再監査で残件解消を確認し、設計用GPU測定を承認・ユーザー実行済み。§75で9設定の有効完了を受け入れたが、4比較型すべてで採用可能な候補はない。§77の条件を反映したD案の参照演算・記録用検証scriptの実装を承認。具体的閾値・改訂仕様・次の追加GPU実行は未承認。V1全229件passは維持。V2全体合格・4e-4移行・実artifact/private読取り・正式学習の追加承認は行わない |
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

§53を確認し、管理書を版35へ同期した。本節は§53.5に沿った**診断の計画**で、まだ実装・実行していない。計画の確認後に実装し、構文確認・静的確認を経てから、GPU実行の承認を求める。

### 54.1 目的と変えないもの

- **目的**：判定不能15件について、勾配比較の前提になるcheckpointなし反復の揺らぎが、どのmodule・どの演算で生じているかを特定する。checkpointや動画分離の正誤は判定しない。
- **変えないもの**：
  - V2の期待case・基準（L-1の式、`noise_total`の上限1e-4、parameter別の1e-3、F・Zの基準）と、初回run `20261025T122124Z`の記録。15件のinconclusiveはそのまま残す。
  - 閾値を緩めること、合格するまで再実行すること、診断の値をV2の合否へ流用することは、いずれも行わない。
- 診断の結果を受けてV2の方法（fixtureの規模、noiseの測り方など）を変える必要が出た場合は、その案と理由を別に提示し、検証仕様の別版として管理判断を受けてから、新しいrunで検証する。

### 54.2 記録から分かっていること

| 対象 | 記録 |
| --- | --- |
| V-VID-1（9条件） | `noise_total`は約1.02e-4〜1.38e-4。同じstate・入力の反復で、forwardのlogitsは一致 |
| V-GRAD-2 C1-2／C2-2 | 全parameterでは判定でき（pass）、context部分だけが約1.88e-4／1.37e-4 |
| V-GRAD-3 C1-4／C2-4 | 反復の組(0,1)の全体差が約2.41e-4／2.57e-4。反復どうしの比較に使った上限（T_MAX＝2e-4）を超えたため「再現しない」として、残り2組を見ずに打ち切った |
| V-GRAD-4 C1-3、V-ADP-3 C2-4 | 約1.01e-4、約1.04e-4。forward・lossの差は0 |
| runtime | RTX 5090、torch 2.7.1+cu128、cuDNN 90701 |

forwardが一致して勾配だけが揺らぐことから、揺らぎはbackwardで生じていると考えられる。候補は、OpenPointsのcustom op（grouping・gather・three_interpolate）のbackwardにある浮動小数の`atomicAdd`による加算順の違い（R-3の時点で挙げた候補）である。ただし、これは**未検証の仮説**で、診断で確かめる。

### 54.3 診断の方法

**専用のscriptを分ける**：`check_dummy_s5_19_v2_noise_diag.py`／`.sh`（新規）。V2のcatalogue・results・summaryには一切書かない。schemaは`s5_19_noise_diag_v1`で、行のstatusは`diagnostic`だけとし、合否は持たない。出力は新しい`../.tmp/s5_19_verify/v2_noise_diag/<UTC>/`。GPUを使うので`CONFIRM_S5_19_V2_DIAG=1`がなければ起動しない。合成データだけを使い、private・実artifact・checkpointは読まない。

**対象と条件**：15件の条件だけを対象にする。fixture（入力seed・大きさ・G fixture・初期state）とsnapshotからの復元は、V2の各caseと同じ関数をそのまま使う。各条件で比較開始stateのhashを記録し、V2初回runの記録値と一致することを確かめる（一致しなければ、その条件の診断は無効と記録する）。

| 診断 | 内容 |
| --- | --- |
| D1：反復の全組 | V2と同じcheckpointなし3回の反復で、打ち切らずに3組すべての差を記録する。補足として追加で5回反復し（計8回・28組）、全体相対差の分布（最小・中央値・最大）を記録する。追加分は補足と明記し、L-1の`noise_total`とは混ぜない |
| D2：module別の内訳 | 各組について、parameterをmodule群（encoderの各stage、decoderのFP1〜FP4、head、`s519_context`のtokenizer・block・fusion）に分け、群ごとの勾配norm、差のnorm、相対差、完全一致したparameterの数を記録する。相対差の大きいparameterの上位10件も記録する |
| D3：forwardとlossの再現 | 反復間のlogits・lossの差（期待は0）を記録し、揺らぎがbackwardだけで生じていることを確かめる |
| D4：custom opの単体反復 | 各条件の入力で、実際に呼ばれるOpenPointsのcustom op（grouping・gather・three_interpolate）のbackwardを、同じ入力・同じ上流勾配で2回ずつ実行し、出力勾配が完全一致するかどうかと差の大きさを記録する。どの演算が非決定的かを直接切り分ける |
| D5：規模による変化（補足） | V-VID-1 C0の1条件に限り、windowの点数を0.5倍・1倍・1.5倍にしたfixtureで、D1の全体相対差を記録する。揺らぎが点数とともにどう変わるかを見る参考で、V2のfixtureの変更を意味しない |

**記録の扱い**：診断の値はすべて記録のみとする。所要時間は、15条件×8反復＋D4・D5で、30分〜1時間程度の見込み。

### 54.4 結果の使い方

診断の結果は、揺らぎの発生箇所の説明と、V2の方法を変えるかどうかを管理側が判断する材料として報告する。考えられる対応の候補は次のとおりである（どれも現時点では提案しない。結果を見てから案と理由を示す）。

- 基準は変えず、揺らぎの小さい条件でfixtureを作り直す。
- noiseの測り方（反復の回数、module別の判定）を見直す。
- 上限1e-4自体を見直す。

いずれも検証仕様の別版として扱い、結果を見て閾値だけを変えて合格にすることはしない。

### 54.5 依頼

§54.3の診断方法で実装へ進めてよいかを確認したい。確認後に診断scriptを実装し、構文確認・静的確認の結果を報告してから、診断のGPU実行の承認を求める。V2全体の合格と4e-4への移行は、引き続き未承認として扱う。


## 55. 第24回管理回答：V2診断計画監査・条件付き実装着手承認（2026-10-26 JST）

### 55.1 判断

§54の診断方針は妥当である。V2の基準・初回結果を保持し、診断結果を合否へ流用しない方針を確認した。**以下の補足を計画へ反映する条件で、診断scriptの実装・構文確認・静的確認へ進んでよい。** 診断GPU実行は、実装後の監査で判断する。

本回答は§54と既存V2実装・初回run記録を照合した計画監査であり、新たな診断やGPU実行を行ったものではない。

### 55.2 計画への補足事項

| ID | 補足・根拠 | 反映内容 |
| --- | --- | --- |
| D-R1 | caseごとに比較対象の勾配が異なる。V-GRAD-3はparameter勾配ではなくSA3特徴tensorに対する勾配を比較しており、D2のmodule別parameter集計だけでは元の判定不能を診断できない | V-GRAD-3はSA3勾配を主対象とし、SA4・skip・token枝を補助記録する。V-GRAD-2は全parameterとcontext部分を別々に記録する。V-VID-1はBを先に処理した後のAだけの損失S_Aの勾配を維持する。診断対象と反復経路をcase別に明記する |
| D-R2 | 初回runとの同一性照合にはcase別の扱いが必要。V-GRAD-3の初回記録には`comparison_start_state`がない | V-GRAD-3は`model_after_g_fixture`との照合を明示する。入力も初回の`gpu_video` hashと照合する。診断で固定するSA3特徴・位置・再開stateには新たにhashを記録するが、初回にそのhashが存在したとは扱わない。D5の規模変更は初回入力と一致しないため、別条件として記録する |
| D-R3 | D4の単体反復で何を固定し、どの呼出しを対象にするかが未具体化。また2回一致は決定性の証明ではない | 入力・index・補間weight・上流勾配を固定し、毎回新しい出力勾配bufferで測定する。通常の反復測定とhook等による値の捕捉を分ける。対象呼出しを選ぶ場合は、選択規則と件数上限を事前に固定する。2回の差はその条件での非決定性の証拠だが、2回一致は決定性の証明ではない。単体演算の揺らぎだけで全体の揺らぎの原因を確定しない |
| D-R4 | `status=diagnostic`だけでは、正常終了・例外・OOM・hash不一致・欠測を区別できない | 合否とは別に`valid`、実施状態、理由、予定／実施反復数を記録する。`None`と0、非有限値、参照norm＝0を区別し、未定義の相対差を0で埋めない。最初の3反復・3組と計8反復・28組の補足統計を明確に分離する |
| D-R5 | §54.2のforward一致の表現が、保存された証拠の範囲より広い。初回V-VID-1のlogits差0は主にB1／B2を先に処理した場合のAの比較であり、noise測定用のcheckpointなし反復すべてのforward一致は現在の結果記録から確認できない | 「backwardだけで揺らぐ」は仮説として保持し、D3で反復ごとのforward・lossを直接比較する。既存の比較結果と新たに確認する事項を区別して§54.2の説明を補正する |

D-R3に関して、関連CUDAソース（OpenPointsのgrouping・gather・three_interpolate）に`atomicAdd`は確認できる。ただし、その存在と今回観測した揺らぎの原因との対応は未確認である。診断はこの仮説を調べるもので、原因を前提として結論を固定しない。

### 55.3 D5の留保と次の手順

D5は補足診断として実装可能である。ただし点数変更は点の配置・密度等も変えるため、観測差を点数だけの因果効果とは解釈しない。V2のfixture変更や、揺らぎの小さい条件を選んで既存検査を合格にする操作とは分ける。

§55.2を計画・管理書へ反映してから診断scriptを実装し、構文確認・静的確認の結果とともに再監査を依頼する。閾値緩和、合格するまでの再実行、診断値のV2合否への流用を行わないという§54の方針は維持する。

**診断GPU実行、V2全体合格、4e-4への移行は引き続き未承認である。** 実artifact/private読取り・正式学習の追加承認はなく、internal_testの封印も継続する。


## 56. V2診断計画への補足の反映と診断scriptの実装（2026-10-26 JST）

§55を確認し、補足D-R1〜D-R5を計画へ反映したうえで、診断scriptを実装した。変更したのは新規2ファイルだけで、本番コード、V1・V2の受入済みファイル、初回V2 runの記録は変更していない（V2のfileを変えると、初回runで照合したsource hashと一致しなくなるため）。**診断は実行していない。**

### 56.1 §54.2の表現の補正（D-R5）

§54.2の「同じstate・入力の反復で、forwardのlogitsは一致」は、保存された証拠の範囲より広かった。初回V2で記録されているlogits差0は、V-VID-1ではB1／B2を先に処理した場合の動画Aどうしの比較、ほかのcaseではcheckpointあり／なしの比較であり、noise測定用のcheckpointなし反復どうしのforward一致は、現在の結果記録からは確認できない。「揺らぎはbackwardだけで生じる」は仮説として保持し、D3で反復ごとのforward・lossを直接比べて確かめる。

### 56.2 補足の反映（計画の確定版）

| ID | 反映内容 |
| --- | --- |
| D-R1 | 比較対象と反復経路をcase別に固定した：V-ADP-3・V-GRAD-4は1動画（S_VIDEO）のparameter勾配、V-GRAD-2は同じ反復を全parameterとcontext部分で別々に記録、V-GRAD-3は**SA3特徴tensorに対する勾配**（全枝）を主対象とし、SA4・skip・tokenの単独枝の勾配を補助記録、V-VID-1は**動画B1を先に処理した後の、動画Aの損失S_Aの勾配**。いずれもcheckpointなしで、V2と同じsnapshotから毎回復元する |
| D-R2 | 初回V2 runの同じtargetの行に記録されたfixture内容と照合する。全targetで入力動画（`gpu_video`）、artifact読込み後のstate、合成artifactを照合し、V-GRAD-3は`model_after_g_fixture`、それ以外は`comparison_start_state`を必須とする（V-GRAD-3の初回記録には`comparison_start_state`がないため）。合成artifactのhashは初回の各processの最初のcaseにだけあるので、同じ検証IDの全行から集める。診断で新しく固定するSA3特徴・位置・再開stateのhashは記録するが、初回に存在したとは扱わない。照合が成り立たないtargetは`valid=false`（`identity_mismatch`）とする。D5は初回入力と一致しない別条件として記録し、照合しない |
| D-R3 | D4は、1回のforward（checkpointなし、backwardなし）で呼ばれた各custom op（grouping・gather・three_interpolate）の**最初の4回**を対象とする（選択規則と上限を事前に固定）。捕捉した入力・index・補間weightを固定し、seedで決めた上流勾配を使って、毎回新しい出力勾配bufferで5回実行する。値の捕捉（patchで入力を写す）と反復測定（その後に単独で実行する）を分ける。2回の差はその条件での非決定性の証拠として記録するが、一致は決定性の証明とは扱わず、単体演算の揺らぎだけで全体の揺らぎの原因を確定しない |
| D-R4 | 各行に`status=diagnostic`のほか、`valid`、実施状態（`completed`・`identity_mismatch`・`exception`・`oom`・`not_standard_json`）、理由、予定／実施の反復数を記録する。値は「定義あり」「None」「非有限」「参照norm 0」（両方0なら`both_zero`、比較側だけ非0なら`reference_norm_zero`）を区別し、未定義の相対差を0で埋めない。最初の3反復・3組（L-1と同じ形で、打ち切らない）と、計8反復・28組の補足統計は別の欄に置く |
| D-R5 | §56.1のとおり補正し、D3で直接確かめる |

D5（V-VID-1 C0、window点数×0.5／×1.0／×1.5）は補足診断として実装した。点数の変更は点の配置・密度も変えるので、観測差を点数だけの因果効果とは解釈しない。V2のfixture変更や、揺らぎの小さい条件を選んで既存検査を合格にする操作とは扱わない。

### 56.3 実装

| ファイル | 内容 |
| --- | --- |
| `Stage5/checks/dummy/check_dummy_s5_19_v2_noise_diag.py` | 診断本体（`targets`・`run --target`・`summarize`）。V2の各caseと同じfixture関数・parameter・seedを使い、反復経路をcase別に明示的に再現する。D1（L-1の3組と補足28組）、D2（module群：encoderの各stage・FP1〜FP4・head・context各部の勾配norm・差・相対差・完全一致数・None、相対差の上位10 parameter）、D3（反復ごとのlogits・lossと反復0の比較）、D4（custom op単体の反復）、D5、初回V2との同一性照合。結果行はschema `s5_19_noise_diag_v1`、標準JSONだけで書く |
| `Stage5/checks/dummy/check_dummy_s5_19_v2_noise_diag.sh` | launcher。`CONFIRM_S5_19_V2_DIAG=1`と`S5_19_V2_RUN_DIR`（照合する初回V2 run）がなければ起動しない。1 targetを1 processで実行し（15 target＋D5の3条件）、新しい`../.tmp/s5_19_verify/v2_noise_diag/<UTC>/`に`records.jsonl`・`invocations.jsonl`・`summary.json`を書いて読取り専用にし、SHA-256を表示する。summaryはtargetの収集と状態だけを示し、合否は持たない |

V2のcatalogue・results・summaryには書き込まない。診断の結果によって、V2の15件のinconclusiveの状態は変わらない。

### 56.4 確認範囲

- `python3 -m py_compile`と`bash -n`は成功し、`git diff --check`も問題なし。
- 診断のGPU実行、実artifact・private・checkpointの読取り、学習は行っていない。所要時間は30分〜1時間程度の見込み。

実行コマンド（再監査とGPU実行の承認の後）：

```bash
CONFIRM_S5_19_V2_DIAG=1 S5_19_V2_RUN_DIR=../.tmp/s5_19_verify/v2_runs/20261025T122124Z \
  bash checks/dummy/check_dummy_s5_19_v2_noise_diag.sh; echo "exit=$?"
```

### 56.5 依頼

診断scriptの再監査と、診断のGPU実行（合成データのみ、記録のみ）の承認の判断をお願いしたい。閾値の緩和、合格するまでの再実行、診断値のV2合否への流用は行わない。V2全体の合格と4e-4への移行は、引き続き未承認として扱う。


## 57. 第25回管理回答：V2診断script静的監査・修正依頼（2026-10-26 JST）

### 57.1 結論と確認範囲

§56と`check_dummy_s5_19_v2_noise_diag.py`／`.sh`、元のV2反復経路を確認した。§55の主要事項は反映されているが、元の検査条件の再現と、診断結果の保存・整合性に修正が必要である。**診断GPU実行は、以下の修正後の再監査まで保留する。**

case別の勾配対象、V-GRAD-3のstate照合、最初の3反復・3組と計8反復・28組の分離、D4の固定上流勾配・回数上限は確認できた。Python・shellの構文検査と`git diff --check`は成功した。今回は実行テスト・GPU実行を行っていない。

### 57.2 修正依頼

以下のIDは§55の計画補足D-R1〜D-R5と区別し、診断script実装への指摘として扱う。

| ID | 指摘・根拠 | 対応内容 |
| --- | --- | --- |
| DIAG-R1 | `_vid1_repeats`は動画Bの`video_loss(...)`の戻り値を保持せず直ちに破棄する。一方、元のV2のV-VID-1は`loss_b`を保持したままAのforward・勾配計算を行う。GPU上のメモリ配置等が変わり得るため、今回の揺らぎ診断ではこの差を残すべきではない | 動画Bの計算グラフ保持と反復終了時の解放を元の経路に合わせる。Aだけの損失S_Aの勾配を測る契約は維持する |
| DIAG-R2 | `diagnose`全体を外側で捕捉する例外処理では、D4で例外・OOMが起きた場合も、成功済みD1〜D3を破棄し、予定／実施反復数を`None`にしてしまう | 反復・診断段階ごとに結果を保存し、失敗した段階、完了回数、取得済みの値を残す。初回runとの同一性も、可能な限り測定前に確認する構成とする。部分的な診断結果と全段階の有効完了を区別する |
| DIAG-R3 | JSON保存失敗時は出力行を`valid=false`へ変更するが、終了codeは変更前の`line["valid"]`から決めるため0になり得る。またsummaryは`invocations.jsonl`を読まず、schema・run ID・状態と`valid`の整合も確認しない | 実際に保存した行から終了codeを決める。summaryで行範囲・target・終了codeをinvocationと照合し、schema・run ID・状態・`valid`の整合を確認する。「全target収集済み」と「診断が有効に完了」を分ける。診断値に合否を付けない方針は維持する |
| DIAG-R4 | 初回結果のsource記録をhash化して載せるだけで、現行ソースとの一致や参照した`results.jsonl`自体のhashを確認・記録していない | 共通の本番・fixtureコードが初回記録と一致すること、参照run ID・対象行の一意性、参照ファイルhashを確認する。診断独自scriptの追加は別記録として扱い、初回V2と共通のコードの変更と区別する |

### 57.3 D4の対象範囲の補足

現在のD4は、各targetの**最初のwindow**を使ってcustom opを捕捉する。この選択を計画と出力に明記する。各opの最初の4呼出しという選択規則と合わせて、対象window・呼出し数・捕捉数を追跡できるようにする。

呼ばれなかったopは「未観測」と明示し、一致・不一致の測定結果とは区別する。全動画・全stageを網羅した診断結果とは扱わない。単体反復で一致しても決定性の証明ではなく、差があってもそれだけで全体の揺らぎの原因を確定しないという§55の留保は維持する。

### 57.4 次の手順と承認境界

修正と文書同期の内容を報告書へ追記し、診断GPU実行前の再監査を依頼する。既存のV1・V2結果と基準は維持し、診断値のV2合否への流用、閾値緩和、合格するまでの再実行は行わない。

診断GPU実行、V2全体合格、4e-4への移行は未承認である。実artifact/private読取り・正式学習の追加承認はなく、internal_testの封印を継続する。


## 58. V2診断scriptの監査（§57）への対応（2026-10-26 JST）

§57を確認し、DIAG-R1〜R4と§57.3を修正した。変更したのは診断script（`check_dummy_s5_19_v2_noise_diag.py`／`.sh`）だけで、本番コード、V1・V2のファイル、初回V2 runの記録は変更していない。**診断は実行していない。**

### 58.1 修正内容

| ID | 修正 |
| --- | --- |
| DIAG-R1 | V-VID-1（とD5）の反復を元のV2経路に合わせた。動画B1の`video_loss`の戻り値（とその計算graph）を保持したまま動画Aをforwardし、S_Aだけを微分し、反復の最後でB1の損失・Aのlogits・損失・勾配を解放する（V2の`visit`と同じ順序）。V2と同じく動画B2も作る（そのhashは初回V2の同一性照合に含まれるため）が、反復には使わない |
| DIAG-R2 | 反復経路を「構築（setup）」と「1回の反復」に分け、診断を段階（`setup`・`repeats`・`D1_D2`・`D3_forward`・`auxiliary_branches`・`D4_custom_ops`）ごとに実行・記録する。各段階は`completed`・`exception`・`oom`・`skipped`と理由を持ち、失敗しても他の段階の結果は残す。反復は1回ずつ保存し、完了回数を記録する。初回V2との同一性は、fixtureを構築した直後、**反復を始める前**に確認し、一致しなければ測定しない（`identity_mismatch`）。行の状態は`completed`（全段階が完了し反復数が予定どおり）、`partial`、`identity_mismatch`、`setup_failed`、`exception`、`not_standard_json`で、`valid`は`completed`の場合だけ真とする |
| DIAG-R3 | 終了codeは、実際に書き込んだ行（JSON保存に失敗して置き換えた行を含む）から決める（`completed`かつ`valid`なら0、それ以外は3）。summaryは`invocations.jsonl`も読み、invocationごとの行範囲（1行・連続・範囲内）、target、終了codeと行の整合を照合する。各行のschema・run ID・`status=diagnostic`・状態の値、`valid`と状態の整合も確認する。「全targetを収集した」（`all_targets_collected`）と「全診断が有効に完了した」（`all_diagnoses_valid_and_complete`）を別の項目にし、合否は持たない。launcherの終了codeは収集の成否だけを表す |
| DIAG-R4 | 同一性の確認に次を加えた。初回V2の対象行が一意であること、results全体が1つのrun IDであること、参照した`results.jsonl`のSHA-256の記録、対象行のsource記録にある全ファイル（初回V2と共通の本番・fixture・caseコード）が現行ファイルと一致すること。不一致や一意でない場合は`valid=false`。診断専用scriptのhashは、初回V2の記録とは別の欄に記録する |
| §57.3 | D4の記録に、対象window（targetの入力の最初のwindow、点数）、選択規則（1回のforwardでの各opの最初の4回）、1回のforwardでの呼出し数、捕捉数、範囲（1 window・最初の呼出しだけで、全動画・全stageの網羅ではない）を明記した。呼ばれなかったopは`not_observed`とし、測定した一致・不一致とは区別する。単体反復の一致は決定性の証明ではなく、差があってもそれだけで全体の揺らぎの原因を確定しない |

### 58.2 確認範囲

- `python3 -m py_compile`と`bash -n`は成功し、`git diff --check`も問題なし。
- 診断のGPU実行、実artifact・private・checkpointの読取り、学習は行っていない。

### 58.3 依頼

診断scriptの再監査と、診断のGPU実行（合成データのみ、記録のみ）の承認の判断をお願いしたい。既存のV1・V2の結果と基準は維持し、閾値の緩和、合格するまでの再実行、診断値のV2合否への流用は行わない。V2全体の合格と4e-4への移行は、引き続き未承認として扱う。


## 59. 第26回管理回答：V2診断script第2回監査・残修正事項（2026-10-26 JST）

### 59.1 結論と確認済みの対応

§58と診断script 2ファイル、元のV2経路を再監査した。主要な修正は確認できたが、以下の残件があるため、**診断GPU実行は修正後の再監査まで保留する。**

| 前回指摘 | 確認内容 |
| --- | --- |
| DIAG-R1 | 動画B1のlossと計算graphを保持したままAのS_Aを微分し、反復末尾で解放する修正を確認。B2入力の保持は§59.2の残件 |
| DIAG-R2 | setup・反復・D1/D2・D3・枝別診断・D4の段階別記録、反復途中の完了回数保持、測定前の同一性確認を確認。最終同期失敗時の結果保持は残件 |
| DIAG-R3 | 実際に保存したJSON行からの終了code決定、invocationとの行範囲・target・終了code照合、収集と有効完了の分離を確認。不正入力への型検査は残件 |
| DIAG-R4 | 初回結果の対象行の一意性、run IDの単一性、参照resultsファイルhash、記録された共通ソースと現行内容の照合を確認 |
| §57.3 | D4の対象が最初のwindowであること、点数・呼出し数・捕捉数、各op最初の4呼出し、未観測op、網羅性の留保を記録する修正を確認 |

初回V2 run `20261025T122124Z`の記録対象ソース58ファイルは現在の内容と一致している。Python診断scriptの構文検査、launcherの`bash -n`、`git diff --check`は成功した。管理側では実行テスト・GPU実行を行っていない。

### 59.2 残修正事項

| ID | 箇所・根拠 | 対応内容 |
| --- | --- | --- |
| DIAG-R1a | `_setup_vid1`はB2を`gx.gpu_video(...)`で生成するが、戻り値を保持していない。元のV2は`variants["B2"]`を反復中も保持している。B1のgraph寿命は修正されたが、B2入力tensorの常駐状態は異なる。hash一致は値の一致であり、保持期間の一致を保証しない | B2もsetupのcontext等に保持し、少なくとも主反復が完了するまで解放しない。D5にも同じ保持規則を適用する。これはGPUメモリ配置を含む測定条件を元の経路に近づけるためであり、B2が揺らぎの原因だと主張するものではない |
| DIAG-R2a | `diagnose`末尾の`torch.cuda.synchronize(device)`は`_stage`の外にある。ここで非同期CUDAエラー等が表面化すると、`mode_run`の外側の例外処理に移り、取得済みD1〜D4をtracebackだけで置き換え、`done_repeats=0`にする経路が残っている | 最終同期も段階として記録し、失敗時は取得済み結果・予定／実施反復数を保持した`partial`等の無効な診断として保存する。同期失敗後に測定を継続する必要はない。エラー処理自体の失敗でも既存結果を不用意に破棄しない構成にする |
| DIAG-R3a | `mode_summarize`はtargetの型を検査せず、`sorted(seen)`・`set(seen)`・targetをkeyとする辞書を作る。target欠落（None）と文字列の混在ではソート、list等ではset／辞書構築が例外となり、summaryを生成できない。また非completed行の`valid`欠落・非boolを明示的に拒否していない | 集約前に各行・invocationのtargetを文字列かつ期待一覧内として検査し、不正値はproblemsへ記録する。`valid`は厳密なboolとして検査する。不正targetをそのままソート・set・辞書keyに使わず、summary生成を継続し、収集完了・全診断有効完了を偽にする |

### 59.3 再監査の範囲

修正と文書同期を報告書に記録し、GPU実行前の再監査を依頼する。今回の残件は診断経路と記録管理に関するものであり、V2初回の15件のinconclusiveや既存の判定基準は変更しない。

診断GPU実行、V2全体合格、4e-4への移行は未承認である。実artifact/private読取り・正式学習の追加承認はなく、internal_testの封印を継続する。


## 60. V2診断scriptの残修正（§59）への対応（2026-10-26 JST）

§59を確認し、DIAG-R1a〜R3aを修正した。変更したのは`check_dummy_s5_19_v2_noise_diag.py`だけで、本番コード、V1・V2のファイル、初回V2 runの記録は変更していない。**診断は実行していない。**

### 60.1 修正内容

| ID | 修正 |
| --- | --- |
| DIAG-R1a | V-VID-1とD5で、動画B2の入力tensorをsetupのcontextに保持し、そのtargetの診断が終わるまで解放しない（V2が反復中も`variants["B2"]`を保持しているのと同じ常駐状態にする）。B2は反復には使わない。これは測定条件を元の経路に近づけるためで、B2が揺らぎの原因だとは主張しない |
| DIAG-R2a | `diagnose`は結果を返すのではなく、出力行そのものへ段階的に書き込む（予定・実施の反復数は反復ごとに更新）。末尾の`torch.cuda.synchronize`を`final_sync`段階として記録し、非同期CUDAエラーがここで表面化した場合は、取得済みのD1〜D4と反復数を保ったまま`partial`（無効）とする。段階の外で例外が起きた場合（GPUなし等）も、行は初期状態（`exception`、無効）から書き込まれているため、それまでに得た値・反復数は残り、tracebackを追記するだけで置き換えない。tracebackの追記自体が失敗しても行は破棄しない |
| DIAG-R3a | summaryは、集約の前に各行とinvocationのtargetが文字列で、かつ期待一覧内にあるかを検査する。不正なtarget（None・list等）はproblemsへ記録し、ソート・set・辞書keyには使わない（集約するのは期待一覧内の文字列targetの行だけ）。`valid`は厳密なboolとして検査し、欠落や非boolはproblemsとする。problemsがあればsummaryは生成したうえで、`all_targets_collected`と`all_diagnoses_valid_and_complete`はどちらも偽になる |

### 60.2 確認範囲

- `python3 -m py_compile`は成功し、`git diff --check`も問題なし（launcherは今回変更していない）。
- 診断のGPU実行、実artifact・private・checkpointの読取り、学習は行っていない。

### 60.3 依頼

診断scriptの再監査と、診断のGPU実行（合成データのみ、記録のみ）の承認の判断をお願いしたい。V2初回の15件のinconclusiveと既存の基準は変更しない。V2全体の合格と4e-4への移行は、引き続き未承認として扱う。


## 61. 第27回管理回答：V2診断script第3回監査・診断GPU実行承認（2026-10-26 JST）

### 61.1 結論

§60と診断scriptを再監査し、§59の残修正3点への対応を確認した。**診断scriptを実装・静的監査の範囲で受け入れ、合成データに限定した、記録のみの診断GPU実行を承認する。** 今回確認した範囲で、実行を妨げる残指摘はない。

### 61.2 残修正への判定

| ID | 判定 | 確認内容 |
| --- | --- | --- |
| DIAG-R1a | **解消** | `_setup_vid1`でB2を`video_b2`に保持し、返却するcontextの`held`に格納する。V-VID-1とD5でtargetの診断終了までB2入力tensorを保持する。B1のloss・graphをAの勾配計算まで保持する修正も維持されている |
| DIAG-R2a | **解消** | `diagnose`が出力行へ段階的に記録し、実施反復数を反復ごとに更新する。最終CUDA同期を`final_sync`段階として捕捉し、失敗時は取得済み結果・反復数を保持した`partial`とする。段階外の例外処理でも行を置き換えず、無効状態とtracebackを追記する |
| DIAG-R3a | **解消** | summaryは行・invocationのtargetが期待一覧内の文字列かを先に検査し、不正値をproblemsへ記録する。集約対象を既知の文字列targetに限定し、不正targetをソート・set・辞書keyへ流さない。`valid`の厳密なbool検査も追加され、problemsがあれば収集完了・全診断有効完了は偽となる |

前回までに確認した、同一性の測定前確認、共通ソース・参照結果hash照合、D4の対象範囲・未観測opの明示、保存行に基づく終了code、invocation照合も維持されている。

### 61.3 確認範囲

- 診断Pythonの`py_compile`、launcherの`bash -n`、`git diff --check`は成功した。
- 初回V2 run `20261025T122124Z`の記録対象ソース58ファイルは、現在の内容と一致している。
- 管理側で診断scriptの実行・GPU実行は行っていない。今回の判断は静的監査による実行承認であり、診断の有効完了や結果を先取りしない。

### 61.4 承認する実行と結果の確認方法

承認範囲は、計画済みの判定不能15対象とD5の3条件（計18 target）を、新しい診断runへ記録する合成GPU診断である。

```bash
cd /mnt/data/3d_projects/models/Stage5

CONFIRM_S5_19_V2_DIAG=1 \
S5_19_V2_RUN_DIR=../.tmp/s5_19_verify/v2_runs/20261025T122124Z \
bash checks/dummy/check_dummy_s5_19_v2_noise_diag.sh
echo "exit=$?"
```

実行後はログと、新runの`records.jsonl`・`invocations.jsonl`・`summary.json`および表示されたSHA-256を共有して結果確認を依頼する。launcherの終了code 0は全targetの収集完了を表す。診断が有効に完了したかは、別途`all_diagnoses_valid_and_complete`、各targetの状態、段階別の欠測・例外・同一性確認を読む。partialやidentity_mismatch等を有効な全診断と扱わない。

診断の値はV2の合否へ流用しない。初回V2の15件のinconclusiveと既存の基準は維持し、閾値の緩和や合格までの再実行を承認しない。**V2全体合格・4e-4への移行は引き続き未承認。** 実artifact/private読取り・正式学習の追加承認はなく、internal_testの封印も継続する。管理書には本節の実行承認範囲と現行状態を同期する。


## 62. V2判定不能15件の診断結果（2026-10-26 JST）

§61の承認に基づき、ユーザーが実機で診断を実行し、`.tmp/log_261025.log`の1849行目以降に結果を示した。本節はそのログと保存JSONを本チャットで読んだ結果である（本チャットはGPUを実行していない）。**診断の値はV2の合否に使わない。初回V2の15件はinconclusiveのままで、基準も変えていない。**

### 62.1 収集と来歴

| 項目 | 結果 |
| --- | --- |
| 診断run | `20261026T105435Z`（参照した初回V2 run：`20261025T122124Z`） |
| 収集 | 18 target（15件＋D5の3条件）すべてを1行ずつ収集。`all_targets_collected=true`、`all_diagnoses_valid_and_complete=true`、problemsなし、launcherの終了code 0 |
| 状態 | 18件すべて`completed`（`partial`・`identity_mismatch`・例外・OOMなし）。反復は予定どおり（15件は8回、D5は3回） |
| 初回V2との同一性 | 15件すべてで成立。入力動画・artifact読込み後のstate・G fixture後または比較開始時のstate・合成artifactのhashが初回V2の記録に含まれ、共通コードの変更なし |
| ファイルのhash | `records.jsonl` `82f46a83…ab49`、`invocations.jsonl` `c1e14fa6…bda27`、`summary.json` `0b7c36c8…7e55`。ログの表示と一致 |

ログの警告は、OpenPoints由来の`torch.cuda.amp.custom_fwd`に関する`FutureWarning`と、`torch.cuda.IntTensor`構築に関する`UserWarning`だけだった。

### 62.2 結果

**D3（forward・lossの再現）**：15件すべてで、checkpointなしの反復どうしのlogits・lossが完全に一致した。§56.1で仮説として残した「揺らぎはbackwardだけで生じる」は、今回の条件では直接確かめられた。

**D1（反復の揺らぎ）**：L-1と同じ最初の3反復・3組の`noise_total`と、補足8反復・28組の全体相対差（最小／中央値／最大）は次のとおり。

| target | L-1の3組 | noise_total | 補足28組 |
| --- | --- | --- | --- |
| V-ADP-3 C2-4 | 9.15e-5／9.95e-5／1.05e-4 | 1.05e-4 | 8.3e-5／9.4e-5／1.1e-4 |
| V-GRAD-2 C1-2（全parameter） | 9.41e-5／8.80e-5／8.41e-5 | 9.41e-5 | 8.1e-5／8.7e-5／9.7e-5 |
| V-GRAD-2 C1-2（context部分） | 1.48e-4／1.22e-4／1.62e-4 | 1.62e-4 | 1.2e-4／1.4e-4／1.7e-4 |
| V-GRAD-2 C2-2（全parameter） | 8.92e-5／8.73e-5／8.37e-5 | 8.92e-5 | 7.9e-5／8.5e-5／9.4e-5 |
| V-GRAD-2 C2-2（context部分） | 1.48e-4／1.38e-4／1.08e-4 | 1.48e-4 | 1.1e-4／1.3e-4／1.5e-4 |
| V-GRAD-3 C1-4（SA3勾配） | 2.45e-4／2.39e-4／2.38e-4 | 2.45e-4 | 2.3e-4／2.5e-4／2.8e-4 |
| V-GRAD-3 C2-4（SA3勾配） | 2.43e-4／2.64e-4／2.50e-4 | 2.64e-4 | 2.0e-4／2.5e-4／2.7e-4 |
| V-GRAD-4 C1-3 | 7.96e-5／9.80e-5／9.40e-5 | 9.80e-5 | 8.0e-5／9.1e-5／1.0e-4 |
| V-VID-1（9条件） | — | 1.04e-4〜1.46e-4 | 最大1.2e-4〜1.5e-4 |
| D5（V-VID-1 C0、×0.5／×1.0／×1.5） | — | 1.37e-4／1.21e-4／1.03e-4 | 中央値1.3e-4／1.1e-4／9.6e-5 |

`noise_total`は上限1e-4の前後に分布し、同じ条件でも反復によって上限をまたぐ。V-GRAD-4 C1-3は初回V2で約1.006e-4（上限超過）、今回は9.80e-5だった。これは**揺らぎが上限付近にあることを示すだけで、合格を意味しない**。V-GRAD-3（SA3勾配）とV-GRAD-2のcontext部分は、いずれの組でも上限を大きく超えた。V-GRAD-3の枝別（補助）のnoise_totalも、SA4枝2.8e-4〜3.3e-4、skip枝1.7e-4〜2.0e-4、token枝1.9e-4〜2.5e-4で、すべて上限を超えた。D5では、点数を増やしても減らしても揺らぎは同じ程度で、規模を変えることで揺らぎが目立って小さくなる様子は見られなかった（§55.3の留保どおり、点数だけの効果とは解釈しない）。

**D2（module別の内訳）**：最初の組で、反復どうしの勾配が**完全に一致**したのは、head（5/5 parameter）とdecoderのFP4（6/6）、および位置1（decoderの最後）のcontext（V-VID-1 C2-1でtokenizer・block・fusionの全parameter）だった。そこから上流へ、FP3（相対差約1e-5）、FP2（約3e-5〜1e-4）、FP1（約1e-4〜3e-4）、encoderの各stage（約2e-4〜5e-4）と差が大きくなる。位置2（SA4）のcontext（V-GRAD-2 C1-2・C2-2）は一致しなかった。完全一致する範囲は、backwardの順序で最初のcustom op（FP4の補間）より前の部分と一致している。

**D4（custom op単体の反復）**：全15件で、targetの入力の最初のwindowについて、1回のforwardでgroupingが8回、three_interpolateが4回呼ばれ、gatherは呼ばれなかった（`not_observed`）。捕捉した各4呼出しを、入力・index・weight・上流勾配を固定して5回ずつ単独で実行すると、**forwardは全呼出しで一致し、backwardは全呼出しで一致しなかった**（最大絶対差：groupingで約5e-6〜3e-5、three_interpolateで約1e-6〜2e-6）。

### 62.3 解釈（留保つき）

- 揺らぎはforwardではなくbackwardで生じている（D3）。
- OpenPointsのgrouping・three_interpolateのbackwardは、同じ入力・上流勾配でも反復ごとに結果が変わる（D4）。これは、管理側がCUDAソースで確認した`atomicAdd`と整合する。
- 勾配が完全に一致する範囲が、backwardで最初のcustom opより前に限られ、上流ほど差が大きい（D2）。これは、custom opのbackwardで生じた揺らぎが上流のparameterへ伝わるという見方と整合する。
- ただし、§55・§57の留保どおり、D4は「1 window・最初の呼出し」に限った観測であり、単体の揺らぎから全体の揺らぎの大きさを定量的に導いたわけではない。原因はこの範囲での強い傍証として扱い、確定とはしない。
- checkpointや動画分離の不具合を示す所見はない（D3の完全一致、およびV2で同じcaseのforward系の検査がpassしていること）。ただし、勾配の一致はこの診断では確認しておらず、V2の15件はinconclusiveのままである。

### 62.4 V2の方法についての判断材料（候補）

診断から、**現在のfixtureでは、GPU上の勾配の揺らぎがL-1の上限1e-4とほぼ同じ大きさで本質的に生じており**、点数を変えても目立って減らないことが分かった。そのため、方法を変えずに再実行しても、同じ15件（特にV-GRAD-3とV-GRAD-2のcontext部分）は判定不能になりやすい。§54.4のとおり、見直しの候補と考えられる利点・欠点を示す。いずれも検証仕様の別版として扱い、採用した場合は新しいrunで、対象となるG比較を全件やり直すことを前提とする。本チャットはどれも採用済みとは扱わない。

| 候補 | 内容 | 利点 | 欠点・注意 |
| --- | --- | --- | --- |
| A：基準を維持 | 15件はinconclusiveのまま、V2全体は不合格として扱う | 基準を一切変えない | V2を通過できず、V3・正式学習へ進めない |
| B：noiseの上限の見直し | 上限1e-4を、今回測った固有の揺らぎの水準を根拠に改める。Tの上限2e-4とG-negの検出基準1e-3の関係も合わせて再検討する | 揺らぎを測って閾値にするL-1の考え方を保てる | 結果を見てから閾値を変えることになるため、根拠の明示と、閾値を固定してからの新しいrunが必須。V-GRAD-3は2e-4も超えるので、Tの上限も問題になる |
| C：比較対象の分割 | 揺らぎの伝わらない部分（custom opより後のparameter・位置1のcontext等）は完全一致で、残りの部分はL-1で比べる、等、module別に判定する | 決定的な部分の検出感度を落とさない | 判定規則が複雑になる。揺らぎが伝わる部分の判定は解決しない |
| D：決定的な参照経路 | 勾配比較のときだけ、custom opのbackwardを決定的に計算する検証専用の参照（例：同じ値を加算順の決まった方法で計算する）を用意する | 揺らぎそのものを除ける | 本番と異なる経路を参照にすることになり、本番のcheckpoint経路の検証としての意味づけを別に示す必要がある。実装の検証も要る |

本チャットの見立てとしては、基準の考え方を保ったまま判定可能性を回復できるのはBかDだが、どちらも基準・参照の変更にあたるため、管理側で判断してほしい。

### 62.5 依頼

診断結果の確認と、§62.4の候補についての判断をお願いしたい。判断が出るまで、V2の15件はinconclusiveとして扱い、閾値の緩和や合格するまでの再実行はしない。V2全体の合格と4e-4への移行は、引き続き未承認として扱う。


## 63. 第28回管理回答：B＋C方針の採用と次の検証計画（2026-10-26 JST）

### 63.1 採用する方針と診断結果の位置づけ

§62と保存JSONを管理側で確認し、診断18対象の有効完了、15対象の初回V2との同一性、結果3ファイルのhashとログの一致を確認した。15対象すべてで反復間のlogits・lossは完全一致し、捕捉したgrouping・three_interpolateはそれぞれ60呼出しすべてでforward一致・backward不一致だった。gatherは未観測である。

ユーザーが管理側の推奨を採用したため、今後の方針を次のように確定する。

- **B案を主軸とする**：本番経路を維持し、観測された揺らぎを踏まえたnoise上限・比較閾値の具体案と、負例による識別力の確認計画を作る。
- **C案を併用する**：決定的と考えられる部分は厳密な検査を維持する。ただし診断で一致した一部の条件だけから、全preset・全fixtureで決定的と一般化しない。対象の分割と対応する根拠を明記する。
- **B＋Cで十分な識別力を確保できなければD案を検討する**：決定的な参照backwardは補助的な切り分け手段として候補に残し、本番custom opを検証済みと置き換えない。

これは**方針の採用**であり、具体的な閾値の引上げや改訂仕様の承認ではない。初回V2の15件はinconclusiveのまま保持する。§62.4のA案にある「不合格」は、現在の状態を表す際には「未合格・判定不能」とする。また「本質的に生じる揺らぎ」は、今回の実装・環境・fixtureで再現する揺らぎと限定する。custom opのbackwardは有力な原因候補だが、全体差への寄与を定量的に確定したとは扱わない。

### 63.2 次に実装チャットで作成する計画

まず、コードや判定値を変える前に、以下の対応表と検証手順を報告書へ提案する。

| 項目 | 計画に必要な内容 |
| --- | --- |
| 比較対象の整理 | V2のG比較を全件列挙し、ID・preset・fixture・比較経路・勾配対象を対応させる。全parameter、context部分、SA3特徴勾配を区別する。対象は初回判定不能15件だけに限定しない |
| B案の数値候補 | noise上限、Tの算出式と上限・下限、parameter別基準、参照norm＝0・None・非有限値の扱いを一体で提示する。各候補の根拠と適用範囲を示し、今回の観測最大値に合わせただけの値としない |
| C案の分割 | 厳密一致を要求するparameter群・条件と、noiseを考慮する群を事前に明示する。全体比較と部分比較の関係、どちらかが不成立なら総合判定をどうするかを定める。全体normによって小さい群の誤りが隠れない設計にする |
| 正常対照 | 同じstate・入力でのcheckpointなし反復と、検証対象経路との比較を分ける。反復数、組合せ、noiseの集約方法、上限超過時の状態、実行回数と停止条件を事前に固定する |
| 負例と識別力 | 既存の誤list再利用・誤source等の負例を維持し、改訂するG基準が見逃し得る誤りも点検する。負例ごとに故障内容、正常対照、期待する検出根拠を明示する。無関係な例外を検出成功にしない |
| 来歴・集計 | 旧仕様・初回V2・今回診断との関係、改訂仕様版、catalog／source／fixture／state hash、新runの記録先、比較対象全件の収集と総合判定方法を示す |

特にSA3勾配の反復差は約2.5e-4で、現行T上限2e-4を超える。noise上限だけの変更では解決しない。負例の勾配差検出基準1e-3との間隔も含めて検討する。ただし1e-3は特定の負例検出条件であり、それ未満の実装誤差がすべて許容されるという意味ではない。既存負例を検出できるだけで十分と決めず、正常差と検出したい誤りを区別できる根拠を示す。

### 63.3 検証を進める順序

1. **計画作成・管理レビュー**：§63.2の具体案と仕様変更範囲を提示する。既存診断は設計材料とし、合否証拠へ転用しない。
2. **必要な追加調査の計画**：現在の記録だけでは候補値・識別力の根拠が不足する場合、追加測定の目的・対象・回数・停止条件を先に示す。設計のための測定と、固定済み仕様による確認実行を分ける。追加GPU実行はその計画の監査・承認後とする。
3. **改訂仕様の固定と実装監査**：採用する数値・分割・正常対照・負例・総合判定規則を承認後、検証仕様の別版として固定する。対応コードと比較器・記録管理を更新し、構文確認・静的監査、変更に応じた自己検査・回帰の範囲を明示する。
4. **新しいrunで確認**：実行承認後、改訂の対象となるG比較を全件再検証する。過去にpassした条件も同じ改訂規則の対象なら含め、成功した回だけの採用は行わない。正常対照と負例の識別力を確認する。改訂の影響を受けない容量・時間等の既存結果を保持する場合は、source差分と非影響の根拠を明示する。
5. **結果を管理側で判断**：判定可能性と識別力の両方を確認してからV2全体の合格を判断する。正常対照が安定しない、または負例との区別が不十分なら、そのまま未解決としてD案の具体化を検討する。結果を見て閾値を順次広げる運用にはしない。

D案を検討する場合も、参照経路の演算の正しさ・適用範囲・本番経路との対応を別途検証する。決定的参照どうしの一致だけで本番CUDA経路の正しさを保証したことにはしない。

### 63.4 今回の依頼範囲

実装チャットには、**B＋Cの具体的な判定規則と、正常対照・負例を含む検証計画の作成**を依頼する。管理書には採用方針・現行状態を同期し、提案や判断の経緯は本報告書へ記録する。

今回承認するのは方針採用と計画作成であり、具体的閾値・改訂仕様・追加GPU実行の一括承認ではない。V2全体合格・4e-4移行・実artifact/private読取り・正式学習は未承認のままとし、internal_testの封印を継続する。


## 64. B＋CのG判定規則と検証計画の提案（2026-10-26 JST）

§63を確認した。本節は§63.2・§63.3に沿った**提案**で、コード・判定値は変えておらず、GPUも実行していない。数値はすべて候補であり、§63.1のとおり、管理判断の前に採用済みとは扱わない。初回V2の15件は「未合格・判定不能」として保持し、揺らぎは「今回の実装・環境（RTX 5090、torch 2.7.1+cu128）・fixtureで再現するもの」に限定して述べる。

### 64.1 V2のG比較の一覧（対象は判定不能15件に限らない）

初回V2（run `20261025T122124Z`）のG比較は41 case・49比較である。noiseはL-1の3組の最大、差は比較対象どうしの全体相対差。

| ID（条件） | fixture | 比べる2経路 | 勾配の対象 | 初回の結果 |
| --- | --- | --- | --- | --- |
| V-ADP-3 正常対照（C1-3・C2-3・C1-4・C2-4） | S_VIDEO（入力+1）、G fixture | checkpoint（区間A）／なし | 全parameter | 3件pass、C2-4はnoise 1.04e-4でinconclusive |
| V-GRAD-2（8 context preset） | S_VIDEO（入力+2）、G fixture | checkpoint（区間A）／なし | 全parameter、context部分（2比較） | 全parameterは8件すべて判定できpass（noise 8.1e-5〜9.5e-5）。context部分は位置1でnoise 0、位置2でnoise 1.37e-4〜1.88e-4（inconclusive 2件）、位置3・4でnoise 5.2e-5〜7.9e-5（pass） |
| V-GRAD-3（C1-4・C2-4） | S_SINGLE（入力+1）、G fixture | 単独枝の和／全枝（どちらもcheckpointなし） | SA3特徴tensor | 2件とも反復の組(0,1)で打ち切り（診断ではnoise 2.45e-4・2.64e-4） |
| V-GRAD-4（9 preset） | S_VIDEO（入力+1）、G fixture | checkpoint（C0全経路、C1/C2区間A）／なし | 全parameter | 8件pass（noise 8.5e-5〜9.9e-5、差8.3e-5〜1.07e-4）、C1-3はnoise 1.006e-4でinconclusive |
| V-VID-1（9 preset） | A（入力+11）、B1（+12）、B2（+13）、G fixture | Bを替えたAのS_A勾配（checkpoint） | 全parameter | 9件すべてinconclusive（noise 1.02e-4〜1.38e-4） |
| V-SR-2（9 preset） | 合成CLI runのepoch1境界、入力+15 | resume後（checkpoint）／保存しなかったmodel（なし） | 全parameter | 9件pass（noise 2.9e-5〜4.0e-5） |

合格した比較でも、checkpointあり／なしの差は反復の揺らぎと同じ程度だった。また、parameter別の相対差は、反復どうし（checkpointなし同士）でも最大約8.1e-4あり（§62の診断）、parameter別の基準1e-3との余裕は約1.2倍しかない。noiseは比較の対象とfixtureで大きく異なる（V-SR-2の小fixtureで約3e-5、全parameterで約9e-5、context部分で0〜1.9e-4、SA3勾配で約2.5e-4）。したがって、全比較に1つの絶対上限を当てる設計そのものが、判定不能の主な理由になっている。

### 64.2 B案の判定規則：揺らぎに対する相対検定

**考え方**：checkpointの有無などで比べる2経路が「非決定性の範囲で一致する」なら、2経路の間の差は、同じ経路の反復どうしの差と同じ分布になる。そこで、絶対値の上限でnoiseの大きさを制限する代わりに、**同じ条件で測った反復間の差を基準にして、経路間の差がそれより有意に大きくないか**を判定する。比較ごとにnoiseの規模が違っても、同じ規則で扱える。

| 要素 | 候補 |
| --- | --- |
| 参照の反復 R | 同じstate・入力で、checkpointなしの経路をn_R＝5回（snapshotから毎回復元） |
| 比較側 Q | 比較する経路（checkpointあり、resume後など）をn_Q＝3回、同じstate・入力で |
| 実行順 | R1, Q1, R2, Q2, R3, Q3, R4, R5 で固定（時間的な偏りを両側に分ける） |
| 反復内の差 w | Rの全組（10組）の相対L2差。参照は組の前側のnorm |
| 経路間の差 c | R×Qの全組（15組）の相対L2差。参照はR側のnorm |
| 判定（全体と各module群で同じ規則） | max(c) ≤ α·max(w) かつ median(c) ≤ β·median(w)。候補はα＝β＝1.5 |
| 感度の下限（絶対） | max(w) ≤ N_abs。N_absは§64.3の導き方で決める。超えれば判定不能（inconclusive） |
| 記録 | w・cの全値、比、N_abs、群ごとの結果。比はTの代わりに「T_equiv＝α·max(w)」としても記録する |

現行のL-1（`T = min(2e-4, max(1e-5, 2·noise))`、noise上限1e-4）は、本案を採用する場合は新しい規則に置き換え、両者は混ぜない。

### 64.3 数値の導き方（観測の最大値に合わせない）

数値は、**検出したい差**と**余裕の倍率**から導く。

1. 検出したい差 D_req：既存の負例の検出基準と同じ1e-3を出発点にする（§63.2のとおり、1e-3未満の誤差を許容するという意味ではない）。
2. 経路間に系統的な差δが加わると、cの大きさは概ね√(w²＋δ²)になる。相対検定がδを検出できるのは、√(w²＋δ²) > α·w、すなわち δ > w·√(α²−1)（α＝1.5なら約1.12·w）のとき。
3. 余裕の倍率をmとして、N_absの側で検出できる最小の差がD_req/m以下になるように、N_abs ≤ D_req / (m·√(α²−1)) とする。

| 余裕m | N_abs（α＝1.5） | 判定可能になる見込み（初回V2と診断の値を当てはめた場合の影響見積もりで、値の根拠ではない） |
| --- | --- | --- |
| 5（現行のT上限2e-4とG-neg 1e-3の関係と同じ） | 約1.8e-4 | 全parameter・V-VID-1・V-SR-2・位置3/4のcontextは判定可能。位置2のcontext（最大1.88e-4）とV-GRAD-3（約2.5e-4〜2.8e-4）は判定不能のまま |
| 3 | 約3.0e-4 | 上記に加え、位置2のcontextとV-GRAD-3も判定可能になる見込み。ただし余裕は現行より小さい |

本チャットの推奨は**m＝5を基本にする**ことである。そのうえで、位置2のcontextとV-GRAD-3は、C案（§64.4）の群別判定と負例による識別力の確認（§64.6）の結果を見てから、m＝3を例外として適用するか、D案に回すかを判断する。余裕の倍率を対象ごとに変える場合は、その対象・理由を固定してから確認実行に入る。

**parameter別の基準**：固定の1e-3は反復どうしの差（最大約8.1e-4）に近すぎるため、本案ではparameter単位ではなく**module群単位で同じ相対検定**を行う（§64.4）。parameter単位では、既存の参照norm＜1e-12の規則（比較側norm＜1e-10）だけを残す。

**参照norm＝0・None・非有限**：現行の順序（key・shape→`None`とtensorの区別→有限性→参照0）をそのまま先に適用する。片側だけ`None`は不一致、非有限はerror。群のw・cがすべて0ならその群は完全一致（§64.4の決定的な群）。wが0でcに0でない値があれば、その群はfail。相対差が定義できない場合は0で埋めず、理由を記録する。

### 64.4 C案：決定的な部分の扱いと群別判定

- **群**：encoderの各stage、decoderのFP1〜FP4、head、`s519_context`のtokenizer・block・fusion（V-GRAD-3はSA3勾配1群）。全体と各群のそれぞれに§64.2の規則を当てる。全体normで小さい群の誤りが隠れないよう、**全群の判定が必要**とする。
- **決定的な群**：診断（§62.2）で反復どうし完全一致したのはhead・FP4・位置1のcontextで、これはbackwardで最初のcustom opより前にある部分と一致する。この静的な理由と診断の観測を合わせ、比較ごとに「決定的と期待する群」を**事前に一覧として固定**する。ただし、それを全preset・全fixtureで決定的と一般化はしない。確認実行では、各比較のRで実際に完全一致した群だけを決定的として扱い、完全一致を要求する（cに0でない値があればfail）。期待した群がRで完全一致しなければ、その群は相対検定へ回し、「期待どおりでない」として記録する（それ自体はfailにしない）。
- **総合判定**：1つでもfailがあればfail。failがなく、判定不能（N_absの超過、期待外れの記録を除く）が1つでもあれば判定不能。全群・全体がpassならpass。

### 64.5 正常対照

- 参照（R）と検証対象（Q）を分け、§64.2の回数・順序で行う。1比較につき1回だけ実行し、判定不能のときに再実行して合格を探すことはしない。
- 正常対照が不成立（N_absの超過、反復どうしの比較がkey・shape・`None`・非有限で不成立）なら、その比較は判定不能かerrorとし、後続の負例判定にも進まない。
- 停止条件：OOM・例外・非有限はその比較のerrorとして記録し、次の比較へ進む。

### 64.6 負例と識別力

| 負例 | 故障の内容 | 正常対照 | 期待する検出の根拠 |
| --- | --- | --- | --- |
| 既存：V-ADP-3（FX-NEG-LIST） | 区間Aが最初のencoder listを再利用し、FP1で書き換える | 正しい区間A（毎回新しいlist）が§64.2で一致 | 全体相対差≥1e-3、logits差>1e-5、またはbackward中の帰属できる`CheckpointError`（現行どおり） |
| 既存：V-ADP-5（FX-NEG-SRC） | 位置4のtokenをFP1から作る | 正常経路どうしのF一致 | logits差>1e-5（F系、現行どおり） |
| 新規：既知の摂動（比較器の感度） | 比較側Qの勾配に、全体の相対で2e-4・5e-4・1e-3の雑音を加える（全体型）。1つの小さい群（例：context tokenizer）だけに、その群の相対で1e-3の雑音を加える（局所型） | 摂動しないQが§64.2でpass | 全体型は1e-3を必ず、局所型は該当群の判定で必ず検出する。2e-4・5e-4は検出率を記録する（m＝5の設計では5e-4以上を検出できる見込み） |
| 新規：再計算の値のずれ | 検証専用の誤った区間Aで、再計算のときだけ入力に相対1e-4〜1e-3の微小な値を加える（shapeや保存tensorの数は変えないので`CheckpointError`は出ない） | 正しい区間A | 相対検定でfailになること。どの大きさまで検出できたかを記録する |

無関係な例外は検出成功にしない（現行どおり）。既存の負例を検出できるだけで十分とはせず、上の新規2種で、正常な差（反復の揺らぎ）と検出したい誤り（系統的な差）を分けられることを確かめる。

### 64.7 進め方（§63.3の順序）

1. **本提案の管理レビュー**：§64.2〜64.6の規則・数値の導き方・負例を確認していただく。
2. **設計のための追加測定（計画の承認後にGPU実行）**：判定規則と同じfixtureで、(a) **偽警報の確認**として、Qも同じcheckpointなしの経路にして相対検定がpassする割合を測る（例：各比較群で5試行）。(b) **検出力の確認**として、§64.6の新規負例の検出率を測る。この測定は合否に使わず、α・β・n_R・n_Q・mの最終決定の材料にする。偽警報が多い、または1e-3の摂動を見逃す場合は、パラメータを変えるか、D案の具体化を検討する。
3. **改訂仕様の固定と実装監査**：採用した規則・数値を検証仕様の別版（版9案）として固定し、比較器（`s5_19_verify_common`）・V2 case・自己検査（比較器の新規則の負例を追加）・記録管理を更新する。harness版を上げる。構文確認・静的監査の後、自己検査とV1・回帰のうち、変更の影響を受けるものを再実行する。
4. **新しいrunで確認**：本チャットの推奨は、G比較だけでなく**V2の122件をすべて新しいrunでやり直す**ことである（比較器とharness版が変わるため、旧runの結果と新runの結果を1つのsummaryに混ぜない）。容量・時間など影響を受けない結果を旧runから流用する場合は、source差分と影響がないことの根拠を別に示す。
5. **結果の判断**：判定可能性と識別力の両方を確認してから、V2全体の合格を判断していただく。正常対照が安定しない、または負例との区別が不十分なら未解決とし、D案を具体化する。結果を見て閾値を順に広げることはしない。

### 64.8 来歴

- 旧規則での初回V2（`20261025T122124Z`）と診断run（`20261026T105435Z`）は、読取り専用のまま保持する。どちらの値も新しい規則での合否には使わない。
- 改訂後は、検証仕様の版、harness版、catalogのSHA-256（case一覧を変えない場合は同じ値）、source・fixture・stateのhashを各行に記録する。新runの保存先は新しい`v2_runs/<UTC>/`とする。
- summaryは、全G比較（49件）と全群の判定を収集し、収集完了と全必須合格を分けて示す。

### 64.9 依頼

§64.2〜64.8の判定規則・数値の導き方・負例・進め方について判断をお願いしたい。特に、(1) 相対検定を軸にすること、(2) 余裕m（基本5、例外の扱い）、(3) 設計のための追加測定（§64.7-2）の実施、(4) 確認実行でV2を全件やり直すこと、の4点を確認したい。V2全体の合格と4e-4への移行は、引き続き未承認として扱う。


## 65. 第29回管理回答：B＋C判定規則・検証計画の監査（2026-10-26 JST）

### 65.1 結論と確認範囲

§64を§63の承認範囲および§62の診断結果と照合した。B＋Cを具体化する方向は妥当だが、**提案された判定規則・数値はそのまま承認せず、以下の修正後に再確認する。** 今回は文書上の計画監査であり、新しい比較器の実装検証や追加GPU測定は行っていない。

### 65.2 修正事項

| ID | 対象・指摘 | 必要な対応 |
| --- | --- | --- |
| BC-R1 | §64.2の最大値・中央値の比は、現時点では経験的な比較規則であり、有意水準を定義した統計的検定ではない。R内10組とR×Qの15組は反復を共有するため独立標本でもない。「有意差がない」ことは経路の同等性の証明ではない | 「相対検定」「有意に大きくない」を、まず「反復差を基準にした比較」と表現する。統計的な主張をする場合は依存関係を含む根拠を示す。Q側の反復内の揺らぎも記録し、RとQで揺らぎの性質が異なる可能性を点検する |
| BC-R2 | §64.3の `c ≈ √(w²＋δ²)` は、ノイズと誤差の交差項を無視できる場合の近似である。方向によって強め合い・相殺があり、標本の最大値・中央値にもそのまま適用できる保証はない | N_absとm＝5／3は設計候補と明記し、検出力の保証として扱わない。「現行と同じ余裕」は、異なる判定方法間で同等の感度を保証しないことを補足する。数値採用は正常対照と負例の追加測定による根拠を得てから判断する |
| BC-R3 | §64.4で決定的と期待した群が不一致だった場合、同じ確認実行中に相対比較へ切り替えてpass可能にすると、C案の厳密検査が弱くなる。またparameter別検査をmodule群だけに置き換えると、群内の小さいparameterの誤りが隠れ得る | 事前に厳密一致を要求した群でRが不一致なら、要確認・判定不能として扱い、その場で自動的に緩和しない。群の分類変更は別途根拠を示して固定する。parameter別の診断記録を残し、群内の小さいparameterに限定した負例等で識別力を確認してから、parameter別の合否基準を置き換える可否を判断する |
| BC-R4 | §64.7の「各比較群で5試行」等が例示にとどまり、追加測定の実行範囲・受入条件が未固定。ランダムな雑音だけでは系統的な経路差への感度を十分に調べられない | 対象ID・preset・fixture・群、試行数と総数、seed、摂動方向・適用位置・大きさ、正常対照の許容結果、停止条件を固定する。各反復へ同じ誤差を加える系統的摂動も含める。再計算入力への摂動量と、実際に生じた勾配誤差を分けて記録する。少数試行の観測検出率を一般的な検出力保証とは扱わない |

BC-R4の計画には、設計候補を比較する範囲と終了条件も示す。設計用の追加測定と仕様固定後の確認実行を分離し、確認結果を見て閾値を順次広げる運用は行わない。正常対照と必要な負例を区別できない場合は、未解決としてD案の具体化を検討する。

### 65.3 §64.9の4項目への回答

| 判断依頼 | 管理回答 |
| --- | --- |
| (1) 相対比較を軸にする | **設計・追加調査の方針として賛成**。BC-R1〜R4への対応を要し、正式な合否規則としての承認は保留する |
| (2) m＝5を基本、m＝3を例外とする | **設計候補として保持する**。数値の採用と対象別の例外適用は未承認。近似計算だけで検出力が確保されたとは判断しない |
| (3) 設計のための追加測定 | **必要性に賛成**。BC-R4を反映した具体的な実行計画を確認してから、追加GPU実行を承認する。現時点では実行承認ではない |
| (4) 確認実行でV2を全件やり直す | **方針に賛成**。新規負例を正式項目に追加する場合、対象数は122件に固定せず、更新後のcatalog全件とする。今回の回答だけで確認実行を開始しない |

### 65.4 データ条件の適用範囲と次の提出

今回のV2・診断は合成点群と合成ラベルを用いており、実データのアノテーションマスク誤差が15件の直接原因であるとは考えられない。固定した入力・index・weight・上流勾配による演算単体でもbackwardの不一致が観測されている。一方、点配置・近傍の重なり・ラベル分布等が数値的な揺らぎの大きさに影響する可能性は残る。**今回の合成fixtureで得たnoise・閾値候補を、別の入力条件や実データへ一般化しない。** この留保を改訂案にも明記する。追加調査のためにprivateデータを読む承認を与えるものではない。

実装チャットはBC-R1〜R4への対応、修正した判定候補、実行範囲・回数・停止条件を固定した設計用測定計画を報告書へ提出し、管理書には現行状態を同期する。旧規則のV2結果と診断記録は保持する。具体的閾値・改訂仕様・追加GPU実行、V2全体合格・4e-4移行・実artifact/private読取り・正式学習は未承認のままとし、internal_testの封印を継続する。


## 66. BC-R1〜R4への対応と設計用測定計画（2026-10-26 JST）

§65を確認した。本節は提案であり、コード・判定値は変えず、GPUも実行していない。§64の記述のうち、本節で改めたものは本節を優先する。

**適用範囲の留保（§65.4）**：初回V2・診断・本計画の値は、合成点群・合成ラベル・今回の実装と環境（RTX 5090、torch 2.7.1+cu128）で得たものである。点配置・近傍の重なり・ラベル分布などは揺らぎの大きさに影響し得るので、ここで得るnoise・閾値候補を、別の入力条件や実データへ一般化しない。改訂仕様案にもこの留保を書く。本計画はprivateデータを読まない。

### 66.1 修正事項への対応

| ID | 対応 |
| --- | --- |
| BC-R1 | 「相対検定」「有意に大きくない」という表現をやめ、**反復差を基準にした比較**と呼ぶ。これは経験的な比較規則であり、有意水準を定めた統計的検定でも、経路の同等性の証明でもない。Rの10組とR×Qの15組は反復を共有するので独立な標本ではなく、本計画では統計的な主張はしない。Q側の反復内の差（3組）も記録し、RとQで揺らぎの大きさ・群ごとの内訳が違わないかを点検する（Qの反復内の差がRより大きい場合は、それ自体を所見として記録する） |
| BC-R2 | §64.3の `c ≈ √(w²＋δ²)` は、揺らぎと誤差の交差項を無視できる場合の目安にすぎず、方向による強め合い・打ち消しや、標本の最大値・中央値への適用を保証しない。N_absとm＝5／3は**設計候補**であり、検出力の保証としては扱わない。「現行と同じ余裕」という表現も、判定方法が違えば同じ感度を意味しないので取り下げる。数値の採用は、§66.3の測定で正常対照と負例を区別できる根拠が得られてから判断する |
| BC-R3 | 事前に「完全一致を要求する」と固定した群で、確認実行のRが完全一致しなかった場合は、その比較を**要確認・判定不能**とし、その場で反復差の比較へ切り替えない。群の分類を変える場合は、根拠を示してから別に固定する。parameter別の検査は、現時点でmodule群の比較に置き換えない。parameter別の差（反復内・経路間）は診断記録として残し、§66.3の「1つの小さいparameterだけに加える摂動」で群の比較がそれを見逃すかを確かめてから、parameter別の合否基準をどうするかを判断する |
| BC-R4 | §66.3で、対象・試行数と総数・seed・摂動の方向・適用位置・大きさ・正常対照の許容結果・停止条件・設計判断の基準を固定した。各反復に同じ誤差を加える**系統的な摂動**を含める。再計算の入力に加えた量と、その結果として勾配に生じた誤差は別々に記録する。少数の試行で観測した検出率は、一般的な検出力の保証とは扱わない |

### 66.2 修正後の判定候補（設計測定で比べる範囲）

| 要素 | 候補（設計測定で比べる範囲） |
| --- | --- |
| R・Q | n_R＝5（checkpointなし）、n_Q＝3（比較する経路）。順序R1,Q1,R2,Q2,R3,Q3,R4,R5で固定 |
| 比較の規則 | max(c) ≤ α·max(w) かつ median(c) ≤ β·median(w)。α＝βとし、1.25・1.5・2.0の3候補を比べる |
| 感度の下限 | max(w) ≤ N_abs。N_absは D_req（1e-3）とm（3・5）から導いた約3.0e-4・約1.8e-4の2候補（α＝1.5のとき） |
| 適用単位 | 全体と各module群。parameter別は記録のみ（BC-R3） |
| 完全一致を要求する群（事前に固定） | head、decoderのFP4（全preset）、位置1（C1-1・C2-1）のcontextのtokenizer・block・fusion。確認実行で不一致なら要確認・判定不能 |
| 参照norm 0・None・非有限 | 現行の順序（key・shape→`None`とtensorの区別→有限性→参照0）を先に適用。未定義の相対差は0で埋めない |

### 66.3 設計用測定の計画（記録のみ、合否に使わない）

**対象（9設定）**：揺らぎの水準の異なる比較の型を、初回V2・診断のfixtureのまま選ぶ。

| 設定 | 比較の型（V2の経路） | preset | 選んだ理由 |
| --- | --- | --- | --- |
| S1〜S3 | 全parameter、checkpointあり／なし（V-GRAD-4の経路） | C0、C1-3、C2-4 | C0は全経路のcheckpoint、C1-3は初回で判定不能、C2-4は位置4のC2 |
| S4・S5 | context部分、区間Aあり／なし（V-GRAD-2の経路） | C1-2、C2-2 | 位置2で揺らぎの大きいcontext部分 |
| S6 | context部分（V-GRAD-2の経路） | C1-4 | 位置4で揺らぎの小さいcontext部分の対照 |
| S7 | SA3特徴勾配（V-GRAD-3の経路） | C1-4 | 揺らぎが最も大きい型 |
| S8・S9 | Bを替えたAのS_A勾配（V-VID-1の経路） | C0、C2-1 | V-VID-1のfixture。C2-1は位置1（contextが決定的と期待する群）を含む |

V-SR-2（resume）は、合成CLI runを要し、揺らぎも約3e-5と小さいので設計測定からは外し、確認実行で同じ規則を当てる。V-ADP-3の正常対照はS1〜S3と同じ型なので含めない。

**1設定あたりの試行（固定）**：

| 試行 | 回数 | 内容 | 正常対照として許容する結果 |
| --- | --- | --- | --- |
| T1：空比較（偽警報の確認） | 5試行 | QもR と同じcheckpointなしの経路にする（1試行＝8回のforward・backward） | 全試行で比較が成立すること。成立しない試行の数を候補（α・N_abs）ごとに記録する |
| T2：実経路の比較 | 3試行 | Qを実際に比べる経路（checkpoint等）にする | 全試行で比較が成立すること。成立しなければ、それ自体を所見として記録する |
| T3：摂動（T2の1試行目の勾配に後から加える。追加のGPU計算なし） | 下記の組合せ | 全体型・局所型・parameter型、それぞれランダムと系統的 | 摂動しない場合が成立し、1e-3以上の系統的摂動が検出されること（下記） |
| T4：再計算の入力のずれ（S1〜S5のみ） | ε＝1e-5・1e-4・1e-3の3試行 | 検証専用の誤った区間A（C0は全経路）で、再計算のときだけ入力featureに相対εの値を加える。forwardは正常、保存tensorの数・shapeは同じ | 検出の有無と、実際に生じた勾配の誤差（同じ入力の正しいcheckpoint実行との差）を分けて記録 |

**T3の摂動（seedは20261027＋設定番号×100＋摂動番号で固定）**：

| 型 | 適用位置 | 大きさ（参照normに対する相対） | 方向 |
| --- | --- | --- | --- |
| 全体・ランダム | 全parameter（S7はSA3勾配） | 2e-4、5e-4、1e-3 | Qの反復ごとに独立なgauss方向 |
| 全体・系統的 | 同上 | 2e-4、5e-4、1e-3 | 3つのQ反復に同じ方向 |
| 局所・系統的 | 各設定で決定的と期待しない群のうち最もnormの小さい群（例：context tokenizer、FP3） | 群のnormに対して1e-3、1e-2 | 3つのQ反復に同じ方向 |
| parameter・系統的 | 上の群の中で最もnormの小さいparameter（参照norm≥1e-12） | parameterのnormに対して1e-3、1e-2 | 同じ方向 |

適用前に、加えた摂動が指定の大きさになっていることを（float64で）確かめ、外れればその摂動は無効と記録する。

**総数と所要時間**：1設定あたりのforward・backwardは、T1が40回、T2が24回、T4が3試行×（再計算あり8回＋正しい実行1回）。9設定で約600回（S8・S9は2動画）。所要時間は1〜1.5時間程度の見込み。

**記録**：各試行で、Rの反復内の差（10組）、Qの反復内の差（3組）、R×Qの差（15組）を、全体・module群・parameter別に記録する（勾配そのものは保存しない）。候補（α×N_abs）ごとの判定は、記録した差から後で計算し、候補ごとの成立・不成立を表にする。

**停止条件**：1設定ごとに別processで実行する。初回V2の記録との同一性（§58と同じ照合）が成立しない設定は測定しない。OOM・例外・非有限が出た設定は、その時点までの記録を残して打ち切り、次の設定へ進む。どの試行も再実行しない。

**設計判断の基準（測定の前に固定する）**：ある比較の型について、候補（α・N_abs）を「使える」とするのは、その型の全設定で次をすべて満たすときに限る。

1. T1の全5試行で比較が成立する（偽警報0）。
2. T2の全3試行で比較が成立する。
3. T3の全体・系統的1e-3、局所・系統的1e-2が、全設定で検出される。
4. N_absを満たす（判定不能にならない）。

全体・ランダムの各大きさ、全体・系統的の2e-4・5e-4、局所・系統的の1e-3、parameter型、T4の結果は、検出の有無を記録し、上の基準を満たす候補の中から選ぶ材料にする（BC-R3のparameter別基準の判断もここで行う）。どの候補も基準を満たさない型は、B＋Cでは未解決とし、D案の具体化を検討する。基準を満たす候補が複数ある場合は、感度の高い（αの小さい・N_absの小さい）ほうを優先する。測定結果を見てから基準を変えることはしない。

### 66.4 実装の範囲と次の手順

1. 本計画の管理レビュー。
2. 承認後、設計用測定のscriptを新しく実装する（V2・診断のfileは変更しない。記録のみ、`status=diagnostic`、§58〜§60と同じ記録管理）。構文確認・静的監査を受けてから、追加GPU実行の承認を求める。
3. 測定結果に基づいて判定規則の案（検証仕様版9案）を示し、承認後に比較器・V2・自己検査を更新して、更新後のcatalog全件を新しいrunで確認する（§65.3(4)）。

### 66.5 依頼

§66.1〜66.3の対応と設計用測定計画の確認をお願いしたい。旧規則のV2結果と診断記録は保持し、具体的閾値・改訂仕様・追加GPU実行、V2全体合格・4e-4移行は未承認として扱う。


## 67. 第30回管理回答：設計用測定計画の再監査（2026-10-27 JST）

### 67.1 結論と確認範囲

§66と管理書、既存のV2・診断コードを照合した。§65の指摘への対応は進んでいるが、**設計用測定計画には以下の残件があるため、計画承認を保留する。**

統計的検定という表現の撤回、N_absの近似としての位置づけ、決定的な群の自動緩和禁止、設計測定と確認実行の分離は適切である。今回の確認は文書・コードの静的確認であり、新規測定スクリプトの実行検証やGPU実行は行っていない。

### 67.2 残修正事項

| ID | 対象・監査結果 | 必要な対応 |
| --- | --- | --- |
| BC-R5 | §66.2の一律の「R＝checkpointなし、Q＝比較経路」では元の検証と一致しない場合がある。既存V-GRAD-3は全枝の勾配と3本の単独枝の勾配の和を比較し、V-VID-1はcheckpointありでのB1後のAとB2後のAを比較する | ノイズ測定経路と実際の比較対象を分け、S1〜S9それぞれのR・Q・T1・T2を明記する。特にS7の枝別計算・加算方法、S8・S9のcheckpoint有無と先行動画を固定し、元の検証目的を維持する |
| BC-R6 | S7の比較対象はSA3特徴勾配であり、module群やmodel parameterではない。§66.3の「最小norm群」「群内の最小parameter」の摂動をそのまま適用できない | S7専用の局所摂動を定義するか、該当項目を適用外として、設計判断の必須条件からも明示的に分ける。適用外を検出成功や検査済みとは数えない |
| BC-R7 | §64では局所摂動1e-3を必須検出としていたが、§66では1e-2へ弱めている。またparameter局所誤差を見逃しても、現在の設計判断条件では候補を「使える」とできる | 局所摂動の必須検出条件を変える理由と承認依頼を明示する。候補を次の検討に進められることと、parameter別検査を置き換えてよいことを区別する。parameter別検査の置換は、局所誤差への識別力を確認してから別途判断する |
| BC-R8 | §66.3の表の算式ではT1・T2は9×(40＋24)＝576回、T4は5×3×(8＋1)＝135回で、合計711回となり「約600回」と合わない。さらにS7の単独枝3本やS8・S9の複数動画処理を考慮する必要がある | 論理上の比較回数と実際のforward・backward回数を区別し、総数と時間見積もりを修正する。試行ごとのstate・RNG復元、摂動番号の割当、局所対象を選ぶ基準となる参照勾配も固定する |
| BC-R9 | 加算前のfloat64での摂動量確認だけでは、実際のdtypeでの丸めによる摂動消失を検出できない。系統的摂動について、方向だけを固定して反復ごとに大きさを変える余地が残る | 実際のdtypeで加算した後の `Q_perturbed − Q` も測定する。実効量が指定値から外れる場合の許容範囲・無効判定を固定する。系統的摂動は固定した参照から作った同一の誤差ベクトルを各Qへ加える形で明記する |

比較経路の照合には、`Stage5/checks/dummy/s5_19_v2_cases_model.py` の `grad_3`・`vid_1` および `check_dummy_s5_19_v2_noise_diag.py` の対応する診断経路を用いた。711回は現行の表をそのまま計算した値であり、経路別の実処理を反映した最終実行量ではない。

### 67.3 候補値と選択規則の補足

αを1.25・1.5・2.0と変えてもN_absを約1.8e-4・約3.0e-4の2値に固定するなら、α＝1.5でのmによる導出をすべての組合せに適用したとは説明せず、**αとN_absを独立した候補として組み合わせて比較する**と明記する。

候補の優先順位も、αとN_absの大小が逆転する場合まで定義する。「αの小さい・N_absの小さいほう」だけでは一意に選べない場合があるため、事前の優先順位または管理判断へ戻す条件を固定する。近似計算だけで検出力を保証しないという§66.1の留保は維持する。

### 67.4 次の手順と承認範囲

実装チャットはBC-R5〜R9と§67.3への対応を報告書へ提示し、管理書を現行状態に同期する。修正後は、まず**設計用測定スクリプトの実装を承認し、コード監査後にGPU実行を別途承認する**順序とする。今回の回答は計画・スクリプト実装・GPU実行の承認ではない。

旧規則のV2結果と診断記録を保持し、具体的閾値・改訂仕様・追加GPU実行、V2全体合格・4e-4移行・実artifact/private読取り・正式学習は未承認のままとする。internal_testの封印と、合成fixtureで得た値を別の入力条件・実データへ一般化しない留保を継続する。


## 68. 設計用測定計画の残修正（§67）への対応（2026-10-27 JST）

§67を確認した。本節は計画の修正で、コード・判定値は変えておらず、GPUも実行していない。§66.2〜66.3のうち、本節で改めたものは本節を優先する。§67.4の順序（計画の承認→測定scriptの実装承認→コード監査→GPU実行の別途承認）に従う。

### 68.1 設定ごとの比較対象（BC-R5）

ノイズを測る経路と、実際に比べる対象を設定ごとに分けて固定する。いずれも初回V2と同じfixture（入力seed・大きさ・G fixture・snapshotからの毎回の復元）を使う。

| 設定 | 元の検証の目的 | R（基準にする反復、n_R＝5） | T2のQ（比べる対象、n_Q＝3） | T1のQ（空比較） |
| --- | --- | --- | --- | --- |
| S1〜S3（V-GRAD-4の経路、C0・C1-3・C2-4） | checkpointの有無で勾配が変わらない | 1動画（S_VIDEO、入力+1）、checkpointなし、全parameter | 同じ入力、checkpointあり（C0は全経路、C1/C2は区間A） | Rと同じ経路 |
| S4〜S6（V-GRAD-2の経路、C1-2・C2-2・C1-4） | W2が非0でもcontext経路の勾配がcheckpointの有無で変わらない | 1動画（S_VIDEO、入力+2）、checkpointなし。比べるのはcontext部分（全parameterも記録） | 同じ入力、checkpointあり（区間A） | Rと同じ経路 |
| S7（V-GRAD-3の経路、C1-4） | SA3から出る3つの枝の勾配の和が全体の勾配と一致する | 全枝の経路でのSA3特徴勾配（checkpointなし） | 単独枝（SA4→skip→tokenの順で1本ずつbackward）の勾配を、float32で`(SA4 + skip) + token`の順に加えたもの。3本を1組として1回と数える | Rと同じ全枝の経路 |
| S8・S9（V-VID-1の経路、C0・C2-1） | 同じgroupの先行動画Bを替えても、動画AのS_Aの勾配が変わらない | 先行動画B1の後の動画A、**checkpointあり**（V2の比較と同じM-1経路）、全parameter | 先行動画B2の後の動画A、checkpointあり | Rと同じ（B1の後のA、checkpointあり） |

S8・S9のRは、V2で比べている経路そのもの（checkpointあり）にした。V2がL-1のnoiseを測った経路（B1の後のA、checkpointなし）も5回記録して（T0、記録のみ）、checkpointの有無による揺らぎの違いを併記する。V2のnoise経路をS8・S9のRにしないのは、そうするとcheckpointの有無の差と、動画Bを替えた差が1つの比較に混ざり、元の目的（動画の分離）が見えなくなるためである。この選び方の承認をお願いしたい。

### 68.2 S7（SA3勾配）の摂動と適用外（BC-R6）

S7の比較対象はSA3特徴tensor（shape `[1, 256, N_s3]`）の勾配で、module群やparameterではない。そのため、S7専用に次を定める。

| 型 | S7での定義 |
| --- | --- |
| 全体・ランダム／系統的 | SA3勾配全体に対して、他の設定と同じ大きさ（2e-4・5e-4・1e-3） |
| 局所・系統的 | 参照勾配でnormが最も小さい**channel**（256のうち1つ、全点）に、そのchannelのnormに対して1e-3・1e-2 |
| parameter型 | **適用外**。検出成功にも検査済みにも数えない |

S7の設計判断では、局所の必須条件をこのchannel局所摂動で判定し、parameter型は判定に含めない（適用外として別に記録する）。

### 68.3 局所摂動の必須条件（BC-R7）

§66で局所摂動の必須検出を1e-3から1e-2に変えたのは理由を示さない変更だったので、**§64と同じ1e-3に戻す**。1e-2は記録用に残す。設計判断（§66.3）の3を次のとおりに改める。

> 3. T3の全体・系統的1e-3と、局所・系統的1e-3（S7はchannel局所）が、その型の全設定で検出される。

あわせて、次の2つを分けて扱う。

- **候補を次の検討（仕様案の作成）へ進められること**：§66.3の1〜4（改めた3を含む）をすべて満たすこと。
- **parameter別の検査を群の比較に置き換えてよいこと**：これは別の判断とする。parameter型の系統的摂動（1e-3・1e-2）が、全設定で群の比較によって検出されることを確かめた場合に限り、置き換えの可否を判断材料として示す。検出されなければ、parameter別の検査は残す（その場合のparameter別の規則は、仕様案で改めて提示する）。

### 68.4 処理回数と時間の見積もり（BC-R8）

**「1回」の定義**：比べる勾配を1つ得る処理を1回と数える（S1〜S6は1動画のforward・backward、S7のRは全枝のbackward1回でQは単独枝3回、S8・S9は先行動画Bのforwardと動画Aのforward・backward）。

| 設定 | T1（5試行×8回） | T2（3試行×8回） | T0 | T4（ε3段階×(R5＋Q3＋正しい実行1)） | 合計 |
| --- | --- | --- | --- | --- | --- |
| S1〜S5（各） | 40 | 24 | — | 27 | 91 |
| S6 | 40 | 24 | — | — | 64 |
| S7 | 40 | 3試行×(R5＋Q3×3本)＝42 | — | — | 82 |
| S8・S9（各） | 40 | 24 | 5 | — | 69 |

合計：S1〜S5 455回、S6 64回、S7 82回、S8・S9 138回で、**739回**（論理上の比較の試行数は、T1 45、T2 27、T4 15、T3は1設定あたり§68.5の組合せ）。§66.3の「約600回」と、§67で示された算式どおりの711回は、どちらもS7の単独枝、S8・S9のT0、T4の正しい実行を正しく数えていなかったので、本表の値に改める。

**時間**：初回V2では1回あたり約0.1〜0.4秒だった（例：V-GRAD-4 C2-4は1 caseで約0.5秒、V-VID-1 C0は約1.6秒）。739回の計算だけなら数分で、model構築・fixture作成・記録を含めて、9設定で**20〜40分程度**と見込む。

**状態とRNGの復元**：各回の前に、snapshotからstateを読み戻してhashを確かめ（§50.2と同じ）、検証用のglobal seed（519）を再設定する。各試行の最初には、fixture内容の記録をやり直す。

**摂動の番号**：設定番号s（1〜9）、型番号k（1：全体・ランダム、2：全体・系統的、3：局所・系統的、4：parameter・系統的）、大きさの番号j（小さい順に1から）として、seed＝20261027＋s×100＋k×10＋jとする。

**局所の対象の選び方**：T2の1試行目のRの1回目（R1）の勾配を参照とし、そこから、決定的と期待する群以外で最もnormの小さい群（S7では最もnormの小さいchannel）と、その群の中で最もnormの小さいparameter（参照norm≥1e-12）を選ぶ。選んだ対象は記録する。

### 68.5 摂動の作り方と実効量の確認（BC-R9）

- **系統的摂動**：上の参照（R1の勾配）とseedから、**1つの誤差ベクトル**eを作る（指定の範囲の参照normに対して、指定の相対量の大きさ）。3つのQ反復のそれぞれに、同じeを加える。反復ごとに大きさや方向を変えない。
- **ランダム摂動**：Qの反復ごとに、別のseed（上のseedに反復番号を足す）で独立に作り、大きさは同じ相対量に合わせる。
- **実効量の確認**：Qの実際のdtype（float32）で加算したあと、`Q_perturbed − Q`をfloat64で計算し、その相対量が指定値の0.9〜1.1倍に入ることを確かめる。外れた場合（丸めによる消失を含む）、その摂動は**無効**と記録し、検出の有無の判定には使わない。必須の摂動（全体・系統的1e-3、局所・系統的1e-3）が無効になった設定は、設計判断で「判定できない」として扱う。

### 68.6 候補の組合せと選び方（§67.3）

- αとN_absは**独立した候補**として組み合わせる（α∈{1.25, 1.5, 2.0} × N_abs∈{約1.8e-4, 約3.0e-4}の6通り）。N_absの2値は、α＝1.5・D_req＝1e-3・m＝5／3から導いた設計候補であり、ほかのαに同じ導出を当てはめたとは扱わない。
- **選び方の優先順位（事前に固定）**：§66.3の設計判断（§68.3で改めた条件）を満たす候補の中で、(1) N_absの小さいほう（感度の下限が厳しいほう）を優先し、(2) N_absが同じならαの小さいほうを優先する。
- 型ごとに選ばれる候補が異なる場合や、上の順序で選んだ候補がほかの型で条件を満たさない場合は、自動では決めずに管理判断へ戻す。
- 近似計算だけで検出力を保証しないという§66.1の留保は維持する。

### 68.7 依頼

§68.1〜68.6を反映した設計用測定計画の確認をお願いしたい。特に、§68.1のS8・S9のR（checkpointありのB1の後のA）の選び方の承認を求める。承認後に測定scriptの実装承認をいただき、実装・構文確認・静的監査を経てから、GPU実行の承認を別に求める。旧規則のV2結果と診断記録は保持し、具体的閾値・改訂仕様・追加GPU実行、V2全体合格・4e-4移行は未承認として扱う。合成fixtureで得た値を、別の入力条件・実データへ一般化しない。


## 69. 第31回管理回答：設計用測定計画の監査と条件付き実装承認（2026-10-27 JST）

### 69.1 結論と受入範囲

§68・管理書・既存V2／診断コードを確認した。**§67の主要な指摘は解消されており、§69.2の細部を計画と実装に反映する条件で、設計用測定スクリプトの実装を承認する。** 細部への対応はGPU実行前のコード監査で確認する。

特に、**S8・S9のRを「checkpointありのB1後のA」とする案を承認する。** QをB2後のAとすることで、動画分離という元の検証目的を維持できる。checkpointなしの経路をT0として別記録する整理も適切である。

以下の改善を確認した。

- S7の全枝／単独枝の和の比較と、parameter型の適用外を明示した。
- 局所摂動の必須検出を1e-3に戻し、parameter別検査の置換判断を分離した。
- 系統的摂動には固定した誤差ベクトルを使い、実dtypeで加算した後の実効量を確認する計画とした。
- α・N_absを独立した候補とし、選択順位を固定した。

今回の確認は文書・既存コードの静的監査であり、新規測定スクリプトの検証やGPU実行は行っていない。

### 69.2 実装に反映する細部修正

| ID | 項目 | 必要な対応 |
| --- | --- | --- |
| BC-R10 | 局所対象のnormが0の場合 | 群・channelにも選択可能なnormの条件を設ける。0の対象では相対摂動を作れないため、同率時の選択順と、有効な対象がない場合の扱いも固定する。有効対象がない場合を検出成功に数えない |
| BC-R11 | ランダム摂動のseed重複 | 現行の「基準seed＋反復番号」では、異なる大きさの組合せでseedが重複する。例えば `j=1,反復2` と `j=2,反復1` が一致する。設定・型・大きさ・反復を区別できる割当へ修正する |
| BC-R12 | N_absの正確な値 | 「約1.8e-4／約3.0e-4」では境界判定が固定されない。丸めた定数を使うか、式から計算するかを確定し、出力にも実際の値を記録する。これは設計用測定の候補値の固定であり、正式な合否閾値の採用ではない |
| BC-R13 | 739回の説明 | 表の合計739は整合するが、§67の711回にはすでにT4の正しい実行が含まれる。差分はS7の単独枝による18回とT0の10回であるため、説明を修正する。739は比較用処理の集計であり、内部のwindow処理やcheckpoint再計算まで数えた総演算回数ではないことを明記する |

S7のchannel局所摂動は、SA3全体の比較では小さく薄まる可能性がある。検出できなかった場合は計画どおり識別力不足として記録し、その場で検出条件を緩めない。設計測定による候補選択と、parameter別検査を置き換える承認は引き続き分離する。

### 69.3 次の提出と承認境界

実装チャットはBC-R10〜R13を計画・測定スクリプトに反映し、対応内容と実装・構文確認結果を報告書へ提出する。管理書には、条件付きの設計用測定script実装承認と、GPU実行が未承認である現行状態を同期する。コード監査後、GPU実行を別途判断する。

**今回承認する範囲は、上記を反映した設計用測定スクリプトの実装に限る。** GPU実行、閾値・改訂仕様の正式採用、V2全体合格、4e-4移行、実artifact/private読取り、正式学習は引き続き未承認とする。旧規則のV2結果と診断記録を保持し、internal_testの封印と、合成fixtureで得た値を別の入力条件・実データへ一般化しない留保を継続する。


## 70. 設計用測定scriptの実装結果（2026-10-27 JST）

§69を確認し、§69.3の承認範囲（BC-R10〜R13を反映した設計用測定scriptの実装）で実装した。変更したのは新規2ファイルだけで、本番コード、V1・V2・診断のファイル、既存のrun記録は変更していない。**GPU実行はしていない（未承認）。**

### 70.1 実装したファイル

| ファイル | 内容 |
| --- | --- |
| `Stage5/checks/dummy/check_dummy_s5_19_v2_design_measure.py` | 本体（`settings`・`run --setting`・`summarize`）。§68.1のS1〜S9の経路（R・Q・T1・T2、S8・S9はT0も）、T3の摂動、T4の再計算のずれ、各試行の差の記録（全体・module群・parameter別）、候補6通り（α×N_abs）の事後判定、summaryでの設計判断。受入済みの診断scriptから、初回V2との同一性照合（`v2_identity`）、module群の分類（`group_of`）、S7の段階計算（`_setup_grad3`）を流用した（診断scriptは変更していない） |
| `Stage5/checks/dummy/check_dummy_s5_19_v2_design_measure.sh` | launcher。`CONFIRM_S5_19_V2_DESIGN=1`と`S5_19_V2_RUN_DIR`がなければ起動しない。1 settingを1 processで実行し、新しい`../.tmp/s5_19_verify/v2_design_measure/<UTC>/`に`records.jsonl`・`invocations.jsonl`・`summary.json`を書いて読取り専用にし、SHA-256を表示する。記録管理は診断scriptと同じ（段階ごとの保存、保存した行からの終了code、invocationとの照合、収集と有効完了の分離） |

### 70.2 §69.2の細部への対応

| ID | 対応 |
| --- | --- |
| BC-R10 | 局所対象は、決定的と期待する群を除き、参照勾配（T2の1試行目のR1）で**normが0より大きい**群（S7ではchannel）だけから選ぶ。最もnormの小さいものを選び、同じnormなら群名の辞書順（channelは番号の小さい順）で決める。parameter型は、選んだ群の中でnorm≥1e-12のparameterから同じ規則で選ぶ。有効な対象がない場合は`no_valid_target`と記録し、検出成功には数えず、必須の摂動なら設計判断でその設定を「判定できない」として扱う。S7のparameter型は`not_applicable` |
| BC-R11 | seedを `20261027 ＋ 設定番号×10,000,000 ＋ 型番号×1,000,000 ＋ 大きさの番号×1,000 ＋ 反復番号` とし、設定（1〜9）・型（1〜5、5はT4）・大きさ・反復が別の桁になるようにした（大きさ・反復は99まで重複しない）。系統的摂動は反復番号0の1本の誤差ベクトルを3つのQに共通に使い、ランダム摂動は反復ごとに別のseedを使う |
| BC-R12 | N_absは丸めた定数ではなく、`D_req / (m·√(α₀²−1))`（D_req＝1e-3、α₀＝1.5、m＝5・3）で計算し、使った値（m＝5で約1.7889e-4、m＝3で約2.9814e-4）をすべての行とsummaryに記録する。これは設計用測定の候補値で、正式な合否閾値の採用ではない |
| BC-R13 | 処理回数の説明を改める。§67の711回は、§66.3の表をそのまま計算した値で、T4の正しい実行をすでに含んでいた。§68の739回との差28回は、S7の単独枝による18回（T2の3試行×Q3回×(3本−1)）と、S8・S9のT0の10回である。739回は「比べる勾配を1つ得る処理」の集計であり、その中のwindowごとの処理やcheckpointの再計算までは数えていない（この注記を各行にも記録する） |

S7のchannel局所摂動は、SA3勾配全体の比較では小さく薄まる可能性がある。検出できなければ、計画どおり識別力不足として記録し、その場で検出条件を緩めない。

### 70.3 判定と設計判断の実装

- **1つの比較の判定**（候補ごと）：全体と各module群（S7はSA3勾配の1単位）について、構造の不一致（片側None・shape）ならfail、未定義の相対差があれば判定不能、事前に完全一致を要求した群（head・FP4、S9ではさらに位置1のcontext）はRが完全一致しなければ判定不能（要確認、その場で緩めない）・cに0でない値があればfail、それ以外は `max(w) > N_abs`で判定不能、`max(c) ≤ α·max(w)`かつ`median(c) ≤ α·median(w)`でpass。1つでもfailならfail、なければ判定不能が1つでもあれば判定不能。
- **摂動の判定**：実際のdtypeで加えたあとの実効量が指定値の0.9〜1.1倍に入る場合だけ有効とし、比較がfailになれば「検出」とする。
- **設計判断**（summary、§66.3・§68.3）：比較の型（全parameterのcheckpoint、context部分、SA3、動画の分離）ごとに、全設定で「T1が5/5 pass、T2が3/3 pass、必須の摂動（全体・系統的1e-3、局所・系統的1e-3）が有効かつ検出」を満たす候補だけを「使える」とする。N_absの小さいほう、次にαの小さいほうの順で選び、型ごとに選ばれる候補が違う、または選べない型がある場合は「管理判断へ戻す」と出力する。parameter別検査の置換の判断材料（parameter型の摂動の検出結果）は別の欄に置く。
- context部分を比べるS4〜S6では、全parameterの判定も記録のみで残す。

### 70.4 確認範囲

- `python3 -m py_compile`と`bash -n`は成功し、`git diff --check`も問題なし。
- GPU実行、実artifact・private・checkpointの読取り、学習は行っていない。

GPU実行の承認後に使うコマンド：

```bash
CONFIRM_S5_19_V2_DESIGN=1 S5_19_V2_RUN_DIR=../.tmp/s5_19_verify/v2_runs/20261025T122124Z \
  bash checks/dummy/check_dummy_s5_19_v2_design_measure.sh; echo "exit=$?"
```

### 70.5 依頼

設計用測定scriptのコード監査と、GPU実行（合成データのみ、記録のみ、20〜40分程度）の承認の判断をお願いしたい。閾値・改訂仕様の正式採用、V2全体合格、4e-4移行は未承認として扱う。合成fixtureで得た値を、別の入力条件・実データへ一般化しない。


## 71. 第32回管理回答：設計用測定scriptの静的監査（2026-10-27 JST）

### 71.1 結論と確認範囲

§70と新規の `Stage5/checks/dummy/check_dummy_s5_19_v2_design_measure.py`／`.sh`、参照する既存V2・診断・fixtureのコードを確認した。§69の細部修正（BC-R10〜R13）は反映されているが、測定結果の信頼性に関わる以下の残件があるため、**GPU実行は修正後の再監査まで保留する。**

Python構文検査（`PYTHONPYCACHEPREFIX=/workspace/.tmp/s519_static_compile python3 -m py_compile`）、shell構文検査（`bash -n`）、`git diff --check`は成功した。これは静的監査・構文確認であり、GPU実行や測定結果の有効性確認ではない。

### 71.2 修正事項

| ID | 対象・確認した問題 | 必要な対応 |
| --- | --- | --- |
| DESIGN-R1 | `distance()`が利用する`diag.relative()`はNaN／Infを未定義値に変換し、`judge()`は判定不能として扱う。測定が継続し、行自体は`valid=true`になる可能性がある | 各反復の勾配等を有限性検査し、非有限値を明示的なエラーとして記録する。その設定の後続測定を停止し、有効完了とは扱わない |
| DESIGN-R2 | `measure()`ではT1が例外になってもT2以降へ進む。また`run_trial()`の試行内の途中反復、T4の完了済みε条件は、後続処理が失敗すると失われる | 計画どおりOOM・例外時はその設定を打ち切る。一方で完了した反復数・試行・ε条件は逐次保持し、失敗箇所と取得済みの記録を残す |
| DESIGN-R3 | `recompute_shift_trial()`はTensorの`id`ごとの呼出し回数で再計算を判定するが、再計算時に摂動が実際に入った回数や入力の実効変化量を記録していない。未注入でも通常の勾配ノイズを「実際に生じた誤差」として記録できてしまう | windowごとに初回／再計算の呼出しと注入回数・実効量を記録し、初回forwardは無変更、対象の再計算では注入済みであることを検証する。未注入を有効な測定に数えない |
| DESIGN-R4 | `perturbation_results()`は摂動後の`unit_stats()`を計算するが、保存するのは候補別判定と実効量のみ。w・q・cが残らず、後から検出理由や判定を検算できない | T3も全体・群別の差と判定根拠を保存する。parameter型では対象parameterの実測差も残し、parameter別検査の置換判断に使える記録とする |

### 71.3 実行コマンドと次の手順

ユーザー提示のコマンドはlauncherの契約に合っている。ただし、**DESIGN-R1〜R4を修正し、再監査で確認するまで実行しない。** コマンドの形式確認はGPU実行の承認を意味しない。

実装チャットは修正内容と構文確認結果を報告書へ提出し、管理書に修正待ち・GPU実行保留の状態を同期する。測定scriptの修正は§69の実装承認範囲で進めてよい。

具体的閾値・改訂仕様の正式採用、追加GPU実行、V2全体合格、4e-4移行、実artifact/private読取り、正式学習は引き続き未承認とする。旧規則のV2結果と診断記録を保持し、internal_testの封印と、合成fixtureで得た値を別の入力条件・実データへ一般化しない留保を継続する。


## 72. 設計用測定scriptの監査（§71）への対応（2026-10-27 JST）

§71を確認し、DESIGN-R1〜R4を修正した。§71.3のとおり§69の実装承認の範囲で、変更したのは`check_dummy_s5_19_v2_design_measure.py`だけである（launcherは変更なし）。本番コード、V1・V2・診断のファイル、既存のrun記録は変更していない。**GPU実行はしていない。**

### 72.1 修正内容

| ID | 修正 |
| --- | --- |
| DESIGN-R1 | 測定するすべての勾配（T1・T2の各反復、T0の各反復、T3で摂動を加えた勾配、T4の各反復と正しいcheckpoint実行）を、得た時点で有限性検査する。NaN・Infがあれば`NonFiniteGradient`として段階の状態を`non_finite`にし、その設定の後続の測定を打ち切る。行は`partial`（無効）となり、有効完了とは扱わない。相対差が未定義になる経路（`diag.relative`）に頼って判定不能として測定を続けることはなくなる |
| DESIGN-R2 | 段階（T1→T2→T0→T3→T4）を順に実行し、最初に`completed`でない段階が出たら、その設定を打ち切り、後続の段階を`not_run`（理由つき）と記録する。取得済みの記録は逐次保持する：完了した試行は試行ごとに`trials`へ、進行中の試行は`progress`（段階・試行番号・済んだR・Qの反復数、T0の反復数、T4のε）へ、T4は各ε条件の結果を得た時点で（状態にかかわらず）`T4`へ追加する |
| DESIGN-R3 | T4の誤ったQの各反復で、入力tensorごと（window単位）に、呼出し回数、初回（forward）の呼出しが入力を変更せずに受け取ったか、注入回数、注入の実効量（`‖y−x‖/‖x‖`）を記録する（`injection_logs`）。window数どおりの記録があり、各windowで「呼出し2回（forwardと再計算）・初回は無変更・注入1回・実効量がεの0.9〜1.1倍」を満たすことを検証し、満たさなければそのε条件を`invalid_not_injected_as_planned`として設定を打ち切る。注入が起きていない、または計画どおりでない反復の勾配差を「実際に生じた誤差」として数えない。完了した条件では、比較の差（w・q・c）も保存する |
| DESIGN-R4 | T3の有効な各摂動について、候補ごとの判定に加え、全体・群別の差（w・q・c）を保存する（`stats`）。parameter型では、対象parameterについて、摂動後と摂動前（同じR・Q）の差（w・q・c）も保存し（`target_parameter`）、parameter別検査の置換の判断材料として後から検算できるようにした |

### 72.2 確認範囲

- `python3 -m py_compile`は成功し、`git diff --check`も問題なし。
- GPU実行、実artifact・private・checkpointの読取り、学習は行っていない。

### 72.3 依頼

修正の再監査と、GPU実行（合成データのみ、記録のみ）の承認の判断をお願いしたい。具体的閾値・改訂仕様の正式採用、V2全体合格、4e-4移行は未承認として扱う。


## 73. 第33回管理回答：設計用測定scriptの再監査（2026-10-27 JST）

### 73.1 結論と確認範囲

§72と修正後の `Stage5/checks/dummy/check_dummy_s5_19_v2_design_measure.py`、launcherを再確認した。主要な修正は確認できたが、**例外時に関数内の記録が外側へ保存されない経路が残るため、GPU実行は修正後の再監査まで保留する。**

以下の改善を確認した。

- 非有限勾配を検出し、その設定の後続測定を停止する。
- 段階失敗後の処理を`not_run`として記録する。
- T4の注入回数・実効量を検証する。
- T3のw・q・cと、対象parameterの比較結果を保存する。

Python構文検査（`PYTHONPYCACHEPREFIX=/workspace/.tmp/s519_static_compile python3 -m py_compile`）、shell構文検査（`bash -n`）、`git diff --check`は成功した。今回も静的監査・構文確認のみであり、GPU実行は行っていない。

### 73.2 DESIGN-R2の残修正事項

| ID | 箇所・確認した問題 | 必要な対応 |
| --- | --- | --- |
| DESIGN-R2a | T4の`recompute_shift_trial()`内の`entry`は、関数が戻った後に`values["T4"]`へ追加される。途中でOOM・非有限値・一般例外が発生すると、進行中のε条件の反復数・注入ログが失われる | ε条件の開始時に保存先へ記録を登録し、処理中はその記録を直接更新する。例外時にも進行中のε条件の状態・完了反復数・取得済みログを保持する |
| DESIGN-R2b | T4のQ注入ログは`faulty_q(log)`の終了後に`entry["injection_logs"]`へ追加される。内部で`CheckpointError`等が発生すると、そのQの注入ログが残らない | `faulty_q()`を呼ぶ前に、そのQのログを保存先へ接続し、呼出し途中に取得した注入記録も保持する |
| DESIGN-R2c | T3は`perturbation_results()`の全処理が終了した後に一括で`values["T3"]`へ保存する。後半の摂動で失敗すると、完了済み摂動の結果も失われる | 保存先の辞書を先に登録し、摂動ごとに直接更新する。後続処理が失敗しても、完了済み摂動の差・実効量・判定を保持する |

いずれもDESIGN-R2の「取得済み記録を保持する」要件の残件である。停止判定自体の改善は確認できており、その実装を維持したまま保存先への登録時点を修正する。

### 73.3 次の手順と承認範囲

実装チャットはDESIGN-R2a〜R2cへの対応と構文確認結果を報告書へ提出し、管理書には途中記録保持の残件とGPU実行保留を同期する。測定scriptの修正は既存の実装承認範囲で進めてよい。提示済みのGPU検証コマンドは、修正後の再監査で承認されるまで実行しない。

具体的閾値・改訂仕様の正式採用、追加GPU実行、V2全体合格、4e-4移行、実artifact/private読取り、正式学習は引き続き未承認とする。旧規則のV2結果と診断記録を保持し、internal_testの封印と、合成fixtureで得た値を別の入力条件・実データへ一般化しない留保を継続する。


## 74. 設計用測定scriptの残修正（§73）への対応（2026-10-27 JST）

§73を確認し、DESIGN-R2a〜R2cを修正した。既存の実装承認の範囲で、変更したのは`check_dummy_s5_19_v2_design_measure.py`だけである。停止判定（最初に失敗した段階で設定を打ち切り、後続を`not_run`と記録する）は変えていない。**GPU実行はしていない。**

### 74.1 修正内容

| ID | 修正 |
| --- | --- |
| DESIGN-R2a | T4の各ε条件の記録を、条件の処理を始める前に`values["T4"]`へ登録し（状態`started`）、`recompute_shift_trial()`はその記録を直接更新する。処理中は、状態、済んだR・Qの反復数、実行中の反復（`pass_in_progress`、正しいcheckpoint実行の段階も含む）、注入ログが逐次書き込まれる。途中で例外が起きた場合は、その種類（`non_finite`・`oom`・`exception`、`CheckpointError`は従来どおり`checkpoint_error`）を状態に書いてから例外を上へ渡すので、進行中のε条件の状態・反復数・取得済みのログが残る |
| DESIGN-R2b | 誤ったQの各反復について、そのQの注入ログ（windowのリスト）を、`faulty_q()`を呼ぶ**前に**ε条件の記録へ接続する。windowの記録は、そのwindowの最初の呼出しの時点でリストに加わり、呼出し・注入のたびに更新される。そのQの中で`CheckpointError`などが起きても、それまでの呼出し・注入の記録が残る |
| DESIGN-R2c | T3の保存先の辞書を、処理を始める前に`values["T3"]`へ登録し、`perturbation_results()`はその辞書へ、対象の選択結果を最初に、各摂動の結果（実効量・差・判定）を摂動が終わるたびに書き込む。実行中の摂動の名前を`in_progress`として記録し、全摂動が終われば`None`にする。後半の摂動で失敗しても、完了した摂動の結果は残る |

### 74.2 確認範囲

- `python3 -m py_compile`は成功し、`git diff --check`も問題なし。
- GPU実行、実artifact・private・checkpointの読取り、学習は行っていない。

### 74.3 依頼

修正の再監査と、GPU実行（合成データのみ、記録のみ）の承認の判断をお願いしたい。提示済みのコマンドは、承認されるまで実行しない。具体的閾値・改訂仕様の正式採用、V2全体合格、4e-4移行は未承認として扱う。


## 75. 第34回管理回答：設計用測定の実行前監査受入と結果確認（2026-10-27 JST）

### 75.1 実行前の再監査と承認の記録

§74と測定scriptを再監査し、DESIGN-R2a〜R2cの解消を確認した。T4のε条件を開始前に登録し、各Qの注入ログを実行前に接続し、T3の保存先を事前登録して完了済み摂動を保持する構造となった。Python・shell構文検査と`git diff --check`は成功した。管理チャットはこの結果に基づき、**合成データのみ・記録のみの設計用GPU測定を実行前に承認した**。ユーザーが提示済みのコマンドを実行した結果を、本節に記録する。管理側でGPU実行は行っていない。

軽微な補足として、T4末尾の正常checkpoint実行で例外が起きた場合、ε条件の状態は`partial`のままだが、段階側に例外種別が記録され、取得済みログは保持される。実行を妨げる問題ではないと判断した。今回のrunではこの例外は発生していない。

### 75.2 証拠・収集・有効性

対象ログは `.tmp/log_261025.log` の2153行目以降。測定runは `.tmp/s5_19_verify/v2_design_measure/20261026T234210Z/`、照合元V2は `20261025T122124Z`。run名はUTCで、開始時刻は2026-10-27 08:42:10 JSTに相当する。

| 確認項目 | 結果 |
| --- | --- |
| launcherと各設定の終了 | 全9設定exit 0、launcher exit 0 |
| 収集と有効完了 | `all_settings_collected=true`、`all_measurements_valid_and_complete=true`、9/9 `completed`・`valid=true`、missing／problemsなし |
| invocation | 9件のtarget・行範囲・終了codeがrecordsと一致 |
| 初回V2との同一性 | 全9設定で`v2_identity.valid=true` |
| source | 全設定の記録対象31ファイルを現在のファイルと照合し、変更なし |
| 保存した差からの検算 | T1・T2・有効なT3・T4の候補別判定を、標準ライブラリによる保存JSON解析で再計算。1,050件すべて保存判定と一致 |
| T1／T2 | T1は45試行、T2は27試行を完了。測定完了と比較判定のpassは区別する |
| T3 | 88摂動が実効量の条件を満たす`valid`。S7のparameter型2件は計画どおり`not_applicable`。無効摂動なし |
| T4 | S1〜S5×ε3段階＝15条件を完了。各条件でR5・Q3を記録し、45回のQ×3 window＝135件の注入ログについて、呼出し2回・初回無変更・注入1回・実効量εの0.9〜1.1倍を確認 |

結果3ファイルのSHA-256はログと一致した。

| ファイル | SHA-256 |
| --- | --- |
| `records.jsonl` | `c9e460ca347105dab5904801f301f339873bfb27af4c834b637a615a13ab3d12` |
| `invocations.jsonl` | `9b5d714e815fa141ab517cd75d4b280940a740f928ea3d94260d424bcc26af15` |
| `summary.json` | `5e86657c464f08099df327b22fa1b306746a9bcd5e2ec788707c664a875ca460` |

以上により、**今回の設計用測定の有効完了を受け入れる。** これは候補判定規則の採用やV2合格を意味しない。

### 75.3 候補の成立状況と原因の整理

6候補（α＝1.25／1.5／2.0、N_abs＝0.00017888543819998318／0.00029814239699997195）について、4比較型すべてで事前条件を満たす候補はなかった。summaryの各型は`selected=null`・`unresolved_consider_D`、全体は`back_to_management=true`である。

以下は、原因を読みやすく示すための**α＝1.5・m3相当N_absでの例示**であり、この候補を採用するものではない。P＝pass、I＝inconclusive、F＝fail。

| 設定 | T1（5試行） | T2（3試行） | 主な所見 |
| --- | --- | --- | --- |
| S1（C0、checkpoint） | I5 | I3 | encoderの群別noiseがN_absを超過 |
| S2（C1-3、checkpoint） | I5 | I3 | encoderの群別noiseがN_absを超過 |
| S3（C2-4、checkpoint） | I5 | I3 | encoderに加えcontext tokenizer・blockも超過 |
| S4（C1-2、context） | I5 | I3 | tokenizer群のnoiseが超過 |
| S5（C2-2、context） | I5 | I3 | tokenizer・block群のnoiseが超過 |
| S6（C1-4、context） | P5 | P3 | 正常比較と全体・局所の必須負例は成立。ただし同じ型のS4・S5が不成立 |
| S7（C1-4、SA3） | P5 | P3 | 全体の系統的1e-3は検出するが、channel局所1e-3はpassとなり見逃す |
| S8（C0、動画分離） | I3・F2 | I2・F1 | encoderのnoise超過に加え、空比較でもFP群の比による判定がfailになる |
| S9（C2-1、動画分離） | I5 | I1・F2 | encoder等のnoise超過。実経路比較ではFP群の比によるfailもある |

全体normだけを見るとnoiseは小さくても、小さい群では大きくなる。例としてS3のT1ではwhole最大約1.11e-4に対し、context tokenizer約4.52e-4、encoder stage1約4.81e-4。S4のtokenizerは約4.95e-4、S9のencoder stage2は約5.63e-4である。群別確認によって、全体比較では見えにくかった制約が明らかになった。

事前に厳密一致を要求したhead・FP4、およびS9の位置1 contextは、T1・T2の該当104群比較すべてでR内・R×Qの差が0だった。したがって今回の未解決を、厳密一致群の不成立に帰することはできない。ただし、この観測を未測定の全条件へ一般化しない。

**判定不能は偽警報と同一ではない。** N_abs超過による判定不能と、正常な空比較で実際にfailとなる例を分けて扱う。特にS8のT1にもfailがあるため、T2のfailだけから本番経路の不具合を断定しない。

### 75.4 負例・T4の解釈

- **全体と局所の識別力は別である。** α＝1.5・m3相当では全9設定で全体の系統的1e-3がfailとなる一方、局所1e-3はS3・S4・S5で判定不能、S7ではpassとなる。正常対照が不成立の設定で負例がfailとなっても、それだけで識別力が十分とは判断しない。
- **parameter別検査を群別検査に置き換える根拠は得られていない。** S6は正常対照が成立するが、最小parameterに対する系統的1e-3は同候補でpassとなる（1e-2はfail）。S7のchannel局所の見逃しと合わせ、局所誤差の希釈を示す具体的な所見である。parameter別検査は維持する。
- **T4は注入成功と勾配差の検出を分ける。** 全15条件の注入は検証できた。同候補でS1〜S3のε3段階はfail、S4・S5は判定不能。正常checkpoint実行に対する勾配相対差は、S1〜S3で約8.72e-3〜5.14e-2、S4・S5のcontext部分では約1.06e-4〜1.63e-4だった。入力εが同じでも勾配への影響は経路・比較対象で異なり、入力の微小変化量をそのまま勾配誤差の大きさとは扱えない。
- T4の「正常checkpointとの差」には通常の反復noiseも含まれる。特にS4・S5の値を、注入による純粋な系統誤差と断定しない。T4の一部が検出できたことも、正常対照と局所負例の不成立を補う根拠にはならない。

### 75.5 管理判断と次の依頼

1. **測定結果は受け入れるが、今回の6候補は正式採用しない。** 事前に定めた4比較型すべての成立条件が満たされていない。初回V2の107 pass・15 inconclusiveは変更しない。
2. **既定方針に従い、D案を具体化する。** 実装チャットには、決定的な参照backwardを用いる切り分け計画を依頼する。対象演算・適用範囲、参照演算自体の正しさを確認する方法、本番CUDA経路との対応、局所／parameter誤差の検出、時間・メモリ見積もり、停止条件を提示する。参照経路だけの一致を本番経路の正しさに置き換えない。
3. 今回の結果を見てN_absを広げ続けたり、検出できない局所負例を除いたりして合格条件を合わせ込まない。S6の部分的成立とC案の厳密一致部分は有用な証拠として保持するが、他条件の代わりにはしない。
4. 今回依頼するのはD案の計画作成と文書同期である。D案の実装・新しいGPU実行、閾値・改訂仕様の正式採用、V2全体合格・4e-4移行・実artifact/private読取り・正式学習は別途判断とする。internal_testの封印と、今回の合成条件から実データへ一般化しない留保を維持する。

実装チャットは、本節の測定受入と候補未成立・D案計画作成の状態を管理書へ同期し、次の提案を報告書へ追記する。


## 76. D案（決定的な参照backward）の切り分け計画（2026-10-27 JST）

§75を確認した。本節は§75.5-2に沿った**計画の提案**で、実装・GPU実行はしていない。数値はすべて候補であり、採用は管理判断による。§75の設計用測定（run `20261026T234210Z`）と初回V2の結果は変えない。値は合成fixture・今回の実装と環境（RTX 5090、torch 2.7.1+cu128）でのもので、別の入力条件・実データへ一般化しない。

### 76.1 ねらいと位置づけ

- これまでの診断から、勾配の反復差は、OpenPointsのgrouping・three_interpolateのbackward（`atomicAdd`による加算順の違い）で生じ、上流のparameterへ伝わる、という見方が有力である（§62、§75）。B＋Cでは、この揺らぎのために、小さいmodule群や局所の誤差を判定できなかった。
- D案では、**検証processの中だけ**で、この2つのcustom opのbackwardを、加算順を固定した決定的な参照実装に置き換える。forwardは本番のCUDA実装のままにする。これにより、checkpointの有無・先行動画・resumeなどの比較を、揺らぎのない勾配で行えるようにする。
- **参照経路での一致だけで、本番CUDA経路の正しさを示したことにはしない**（§63.3、§75.5-2）。本番CUDAのbackwardについては、§76.3のU3（演算単体での数値の正しさ）とW2（model全体で本番の揺らぎの範囲に参照が入ること）を、別の証拠として確かめる。

### 76.2 対象の演算と適用範囲

| 演算 | 本番（CUDA） | 参照（検証processのみ） |
| --- | --- | --- |
| grouping（`GroupingOperation`） | forward：indexで集める。backward：`atomicAdd`で出力勾配を入力位置へ足し込む | forwardは本番のまま。backwardは、index（`idx`）を並べ替えたうえで、同じ入力位置への寄与を**決まった順に**足し込む（float64で累積してfloat32へ戻す）。GPU上で、並べ替え（`torch.sort`、stable）と区間ごとの累積和で実装する |
| three_interpolate（`ThreeInterpolate`） | forward：3近傍の重み付き和。backward：`atomicAdd`で重み付きの勾配を足し込む | forwardは本番のまま。backwardは上と同じ方法で、重みを掛けた寄与を決まった順に足し込む |
| gather（`GatherOperation`） | — | §62・§75では呼ばれなかった（未観測）。呼ばれた場合に備えて同じ方法の参照を用意し、呼出し回数を記録する |
| FPS・ball query・three_nn | 勾配なし | 置き換えない（forwardは§62のD3で反復ごとに一致） |

- 適用範囲は、V2のG比較49件（V-ADP-3の正常対照、V-GRAD-2、V-GRAD-3、V-GRAD-4、V-VID-1、V-SR-2）と、本計画の検証に限る。学習・推論・評価の本番経路、V-CAPの容量・時間の測定には使わない。
- 置き換えは、`torch.autograd.Function`のbackwardを検証processの中でだけ差し替える方法で行い、本番コードは変えない（FX-STUBと同じく、process内のclass単位のpatch）。

### 76.3 参照演算の正しさと本番経路との対応（事前に固定する受入条件）

| 段階 | 確認すること | 受入条件（候補） |
| --- | --- | --- |
| U1：数式の正しさ | 小さい合成入力（float64）で、参照backwardを`torch.autograd.gradcheck`で有限差分と比べる | gradcheckがpass（torchの既定のeps・atol・rtol） |
| U2：参照の丸め | V2のfixtureで実際に呼ばれる呼出し（§62のD4と同じく、最初のwindowの各op最初の4回）について、参照backwardと、CPUのfloat64で同じ入力から厳密に計算した値を比べる | 相対L2差 ≤ 1e-6（float32への丸めの水準） |
| U3：本番CUDAの数値 | 同じ呼出しで、本番CUDAのbackwardを5回実行し、各回をfloat64の厳密値と比べる | 各回の相対L2差 ≤ 1e-5（加算順の違いによるfloat32の誤差の水準）。これを超えれば、加算順以外の誤差の疑いとして停止・報告 |
| W1：参照経路の決定性 | S1〜S9（§68.1と同じfixture・経路）で、参照backwardを使った反復を5回行う | 全体・全module群で、反復どうしの差が**厳密に0**。0でない群があれば、その群に関わる別の非決定的な演算（例：cuDNNのbackward）を記録し、その設定は停止 |
| W2：本番との対応 | 同じ設定で、本番のbackwardの反復を5回行い、参照の勾配がその揺らぎの範囲に入るかを比べる | 全体と各群で、`max_i ‖g_ref − g_prod,i‖/‖g_ref‖ ≤ 1.5 × max(本番の反復どうしの差)`。範囲に入らない群があれば、参照と本番のずれとして停止・報告 |

U1〜U3のどれかが成り立たなければ、参照演算をV2の比較に使わない。W1・W2は設定ごとに判定し、成り立たない設定の比較型には参照経路を使わない（その型はD案でも未解決とする）。

### 76.4 参照経路でのG比較の規則（候補）と識別力

揺らぎがなくなるので、比較の規則は次のように単純にできる見込みである。

| 比較 | 規則（候補） |
| --- | --- |
| checkpointあり／なし（V-ADP-3、V-GRAD-2、V-GRAD-4）、先行動画B1／B2（V-VID-1）、resume後／保存しなかったmodel（V-SR-2） | 全parameter・各module群・各parameterで**厳密に一致**。一致しなければfail。ただし差がすべて相対1e-6以下（float32の丸めの水準）ならneeds_review（自動では合格にしない） |
| 単独枝の和／全枝（V-GRAD-3、SA3勾配） | 加算の順序が違うので厳密一致は期待できない。相対L2差 ≤ 1e-6（float32の丸めの水準）。§76.6の測定で実際の差を確かめてから固定する |

**識別力**：§75と同じT3（全体・局所・parameterの系統的な摂動、1e-3と1e-2）とT4（再計算時の入力のずれ、ε＝1e-5・1e-4・1e-3）を、参照経路の勾配で行い、局所1e-3・parameter 1e-3を含めて**全設定で検出されること**を受入条件とする（揺らぎがなければ、丸めの水準を超える差はすべて検出されるはずであり、それを実際に確かめる）。parameter別の検査は維持する（§75.4）。

### 76.5 停止条件

- 段階ごと（U1→U2→U3→W1→W2→識別力）に進め、成り立たない段階が出たら、その範囲（演算、または設定）で打ち切り、後続を`not_run`と記録する。
- OOM・例外・非有限値・初回V2との同一性の不一致は、§70〜§74と同じ記録管理で扱い、取得済みの記録は保持する。
- どの段階も、結果を見て受入条件を変えたり、再実行で合格を探したりしない。

### 76.6 時間・メモリの見積もり

- **メモリ**：参照backwardは、並べ替えた寄与をfloat64で一時的に持つ。最も大きい呼出し（S_VIDEOの最初のwindow、約20,000点・近傍32・数十channel）で、数千万要素×8 byteの一時領域、すなわち数百MB程度と見込む。GPUの総メモリ（約31 GiB）に対して十分小さい。U2の厳密値はCPUのfloat64で計算し、同程度のCPUメモリを使う。
- **時間**：参照backwardは並べ替えの分だけ本番より遅く、1回のforward・backwardが数倍（0.1〜0.4秒→0.5〜2秒程度）になると見込む。U1〜U3は数分、W1・W2（9設定×参照5回＋本番5回）と識別力（T3は後から計算、T4はS1〜S5×ε3段階）で、全体で30〜60分程度と見込む。
- いずれも、実装後に小さい設定で実測して見積もりを更新し、GPU実行の承認を求める際に示す。

### 76.7 進め方

1. 本計画の管理レビュー（受入条件の候補、適用範囲、停止条件）。
2. 承認後、参照backwardと検証scriptを実装する（本番コード・V1・V2・診断・設計測定のファイルは変えない）。構文確認・静的監査。
3. GPU実行の承認後、U1〜W2と識別力を測る（記録のみ）。
4. 結果を見て、参照経路でのG比較の規則（§76.4）を検証仕様の別版（版9案）として固定し、比較器・V2 case・自己検査を更新して、更新後のcatalog全件を新しいrunで確認する。
5. W1・W2が成り立たない比較型や、識別力の不足が残る場合は、未解決として報告し、規則を合わせ込むことはしない。

### 76.8 依頼

§76.2〜76.7の計画について判断をお願いしたい。特に、(1) 置き換える演算と適用範囲、(2) U1〜U3・W1・W2の受入条件、(3) 参照経路でのG比較の規則の方向（厳密一致、V-GRAD-3は丸めの水準）、(4) 実装へ進むこと、の4点を確認したい。D案の実装・新しいGPU実行、閾値・改訂仕様の正式採用、V2全体合格・4e-4移行・実artifact/private読取り・正式学習は未承認として扱う。


## 77. 第35回管理回答：D案計画の監査と条件付き実装承認（2026-10-27 JST）

### 77.1 結論と確認範囲

§76を§75の測定結果、現行OpenPointsの`GroupingOperation`・`ThreeInterpolate`、対応するCUDA/C++ wrapper、既存V2の比較経路に照らして確認した。**D案の方向を受け入れ、以下の条件を計画とコードへ反映する範囲で、検証専用の参照backwardおよび記録用検証scriptの実装を承認する。** 計画文書の修正と実装を同じ作業で進めてよい。数値基準や測定範囲の確定、GPU実行、V2への正式適用はコード監査後に別途判断する。

grouping・three_interpolateのbackwardに`atomicAdd`があることはソースでも確認できる。ただし、今回の全体差をすべてこの演算に帰する因果関係は未確定であり、D案はその切り分けを行うものとする。

### 77.2 実装と計画に反映する条件

| ID | 監査結果 | 必要な対応 |
| --- | --- | --- |
| D-R1 | 現行forwardはCUDA FloatTensorを生成し、C++ wrapperも`data<float>()`を用いる。これをそのままfloat64入力のgradcheckに使う計画は成立しない | U1は独立した純粋なfloat64参照forwardと、float64を保持する参照backwardを使ってfeaturesについて検査する。idxとweightは固定する。モデルへ接続する経路は本番forwardを維持し、別の検査で参照forwardとの対応を確認する。ThreeInterpolateは本番と同じくfeaturesだけへ勾配を返し、idx・weightへの勾配を追加しない。U1用と本番接続用で共通に検証する加算ロジックとdtype変換の境界を明記する |
| D-R2 | stable sortだけでは、その後の集約の決定性・数値精度までは保証されない。CPU float64も数学的な「厳密値」ではない | 同じ宛先内で元の寄与順序を固定し、batch・channel・indexの分離と重複indexの扱いを明記する。GPUの集約と独立したCPU高精度参照を用い、単に同じアルゴリズムを二重実装する検査にしない。小さい手計算例、重複・未参照index、正負の相殺、大きさの異なる寄与を含める。prefix sumの差を使う場合は他区間の大きな累積値による桁落ちも検証する。gatherも独立した合成例で確認し、未観測を検証済みと扱わない |
| D-R3 | U2の1e-6・U3の1e-5を一律にfloat32の丸め水準と説明する根拠が不足している。特に相殺や寄与数で相対誤差は変わる | 数値は候補として保持し、相対L2だけでなく絶対差、参照norm、寄与数・寄与の絶対値和等を記録する。参照norm＝0・微小、None、構造差、非有限値の扱いを固定する。U3の上限超過は「未解決・要調査」とし、それだけで加算順以外の不具合を断定しない。three_interpolateの積をfloat32で丸めてから累積するか、float64で積から求めるかを明示し、積の丸めと加算順の影響を分ける |
| D-R4 | W2の本番反復差×1.5は経験的な比較であり、参照の正しさや同等性の保証ではない。全本番反復が共有する偏りも検出できるとは限らない | W2を本番と参照の整合性を調べる補助証拠と位置づけ、U1〜U3から独立した証明とは呼ばない。本番内・参照対本番の分母と組合せ、noise＝0の場合を固定する。範囲外なら停止・要調査とし、参照実装の誤りと本番の丸め差を即断しない。W1が不一致でも、cuDNN等を原因と断定せず次の調査対象として記録する |
| D-R5 | W1/W2の「同じ設定」だけではR・Qのどちらを反復するか未固定。S7にはmodel parameterがなく、全体の1e-6基準だけではchannel局所の誤差を引き続き希釈し得る | §68.1の経路ごとに、R・Q双方の参照反復と本番対応を明記する。S7は単独枝3本の和の計算順と各経路の反復も定義する。S7のparameter型は適用外、channel局所を別評価し、S75の見逃しを防ぐ基準を提示する。T4はS1〜S5に限定し、入力εの全段階で勾配差が必ず生じるとは仮定しない。注入成功・実際の勾配変化・検出を分け、前提が満たされない負例を検出成功に数えない。通常の誤list／誤source負例の維持も計画に明記する |
| D-R6 | 最初のwindowの各4呼出しは標本であり、49比較全体やresumeのfixtureを網羅しない。またsort・index・float64寄与・一時bufferの同時生存を含むメモリ上限は未算定 | U1〜U3の対象設定・演算・捕捉数・人工入力・seed・上流勾配、W1/W2と負例の試行数・総数を実行前に固定する。未測定のpreset・resumeへ適用済みとしない。shapeに基づく同時生存bufferの概算とOOM時の停止を示し、「総メモリに対して十分小さい」は未実測の見積もりに限定する。小設定のGPU予備測定もGPU実行であり、計画・コード監査後の個別承認を要する |

process内patchは確実に復元し、参照経路・本番経路のモードと演算呼出し数を記録する。本番forwardを維持したことの照合、source／fixture／state／入力・idx・weight・上流勾配の来歴、途中失敗時の記録保持も設計用測定と同じ水準で実装する。未観測演算や実行されなかった段階をpassと数えない。

### 77.3 §76.8への回答と次の提出

| 判断依頼 | 管理回答 |
| --- | --- |
| (1) 演算と適用範囲 | 検証processに限定したgrouping・three_interpolateの参照backward、およびgatherの補助実装という方向を承認する。本番コード・学習経路・容量／時間の評価は変更しない |
| (2) U1〜U3・W1・W2 | 段階的に検証する構成を承認する。ただしD-R1〜R6を反映し、数値・回数・適用範囲を確定してコード監査へ提出する。現時点で候補値を正式なV2合否基準として承認しない |
| (3) G比較の規則 | 決定的な同一計算経路の厳密一致を目指す方向に賛成。枝の和の丸め差、局所感度、needs_reviewは別扱いとし、1e-6以下を一括して正しいと認定しない |
| (4) 実装着手 | **上記条件を反映した参照演算・記録用検証scriptの実装を承認する。** ユーザーによる今回の変更のコミット後、実装チャットへ本節を伝達して着手してよい |

次の提出は、条件への対応表、修正した測定計画、参照演算・検証script、構文確認結果とする。今回は新規実装を許可する判断であり、新規GPU実行や既存V2／比較器の変更を一括承認するものではない。記録用の実測、仕様固定、正式なV2再検証を分ける。初回V2の107 pass・15 inconclusive、設計用測定の6候補未成立を維持し、V2全体合格・4e-4移行・実artifact/private読取り・正式学習は未承認、internal_testは封印継続とする。
