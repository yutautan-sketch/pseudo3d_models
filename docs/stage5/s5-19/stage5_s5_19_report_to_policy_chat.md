# S5-19 報告書（実装チャット → 総括管理チャット）

| 項目 | 内容 |
| --- | --- |
| 作成日 | 2026-10-20 JST |
| 最終更新日 | 2026-10-28 JST |
| 版 | 110（S54〜S113を調査報告書へ移管、S115：本題への復帰と長期調査の運用） |
| 担当 | S5-19実装チャット |
| 対象依頼 | [実装引継ぎv2](stage5_s5_19_implementation_handoff.md) §10のS19-0、および2026-10-20の実装チャット開始依頼 |
| 状態 | S19-0〜3・S19-4a〜4d・4e-1・4e-2受入済み。4e-3は実装・静的監査の範囲で受入済み。初回V2は107 pass・15 inconclusiveで全体未合格（S53）。S54〜S113はGPU診断調査報告書へ移管。S3限定調査は完了（S114）、既存W2不成立・D案全体未成立を維持し、既存実装チャットでS19-4e-3の比較規則設計へ復帰する（S115）。 |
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
