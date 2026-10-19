# S5-19-0 共有backbone・実装interface静的監査報告書

| メタ情報 | 内容 |
| --- | --- |
| 作成日 | 2026-10-16（JST） |
| 最終更新日 | 2026-10-18（JST） |
| 版 | 34（2026-10-18：原案版2の共有前再監査を§40に追記） |
| 状態 | **共有前再監査完了。K1〜K6の主要補正を確認し、最終要約とS6-2/S6-4原案版2を判断用資料として共有可（§40）**。原案の選択肢は未採用。R-3完了・M-1採用を維持。本番実装・R-4・学習の開始承認ではない |
| 依頼書 | `stage5_s5_19_0_shared_backbone_static_inquiry.md`（現行：版2.2、最終更新2026-10-17。依頼本文は版2（2026-10-15）のままで、冒頭に後続の限定許可（R-1〜R-3）への案内を追記したもの） |
| 準拠した現行仕様 | `stage5_s5_19_policy.md`（現行：最終更新2026-10-18。§7.1と、§1のR-1〜R-3の限定許可を含む）。初回監査（版1）の時点では2026-10-13版 |
| 参照した管理書 | `stage5_s5_19_0_research_management.md`（現行：v1.64）。初回監査（版1）の時点ではv1.39で、冒頭案内、§4.8〜4.13、§8.22、§9.1〜9.10を読んだ |
| 監査対象のコード版 | Stage5 repository HEAD `6cb39dc3ae2dd09818052003ada578c9dae10db5`（Stage5配下の追跡ソースは未変更）／PointNeXt `b7ec10fd8b9acdb1c3b18e557f0d3465eb919164`／OpenPoints `c237b59d1f6ca65d66bb53abed19434a2aa09eee`（作業ツリーclean）。詳細は§1 |
| 担当 | S5-19-0専用静的監査チャット（Claude Code） |
| 本書の位置づけ | 依頼書§6の専用報告書。S5-19-0の最終報告書`stage5_s5_19_0_report_to_policy_chat.md`の代わりではない |

> **読む順序**：本書は、静的監査（§0〜§6）、総括管理側の監査と実装チャットの対応（§7〜§35、時系列）からなる。**現時点の確定事項・実測結果・未確認事項・残課題は、§36（最終要約）にまとめた**。経緯や根拠の詳細が必要な場合は、§36に示した節を参照する。§0〜§6の記述のうち、後の節で補正・採用されたものは、§36の内容を優先する。

**根拠の表記**：【文書確認】文書の記載を読んだもの。【コード確認】今回ローカルのソースを直接読んだもの（`path:行`を付す）。【既存監査】管理書§4.8〜4.13・§9.8〜9.9に記録された過去の監査の引用。今回のコード確認とは区別する。【既存実測】過去の報告書に記録された実測値（出典を付す）。【理論導出】コードの構造からの静的な導出。実測ではない。【提案】interface等の提案。未採用。【未確認】確認できなかった事項。

行番号は、Stage5ソースは`Stage5/`からの相対パス、OpenPointsは`Stage5/external/PointNeXt/openpoints/`からの相対パス（`OP:`と略記）で示す。

---

## 0. 要約

1. **コード版（A）**：Stage5 HEAD・PointNeXt・OpenPointsの3つとも、過去の申告値とローカルのgitメタ情報が一致した。Stage5配下の追跡ソースに未コミットの変更はない。新しい知見として、OpenPoints `c237b59`はsubmodule pointer `db31e0d`の子孫のmerge commitで、**2つのcommitのtreeは同一**（tree `42834d4…`）だった。過去監査の「7ファイルのblob一致」は全ファイルの一致へ強められ、§9.9でdb31e0dについて確認したdataset関連ファイルもローカルcheckoutと同一となる。ただし、実行時にimportされるCUDA拡張`pointnet2_batch_cuda`のbuild版は未確認。
2. **4位置（B）**：4位置とも、既存の`self.pointnext.encoder` / `.decoder.decoder[k][0]` / `.head`を明示的に呼ぶadapterで実現できる。OpenPoints本体の変更は不要で、既存の`pointnext.*` keyも変わらない。ただし`PointNextDecoder.forward`は**呼出し元の特徴リスト`f`を書き換える**（`OP:models/backbone/pointnext.py:492-496`）。FP1の出力はSA3のslot `f[-2]`を上書きし、shapeは同じ`[1,256,N/64]`になる。位置4のSA3 token、位置2〜4の再開、checkpointによる再計算のすべてで、**リストのコピーか段階ごとの明示呼出し**が必須となる。
3. **動画入力（C）**：最小の変更は、既存のDatasetとsample indexを変えずに、新しい「動画単位のbatch sampler」（`h5_index`でwindowをまとめ、動画順だけをshuffleする）と、「window listを返すcollate」を足す構成。B_v=1動画、b_w=1 window（各windowは単独で`pad_point_window_collate`を通るので、paddingは0）、K=2訪問Batchは、それぞれ別の層で扱う。token用の実在maskはwindowの実N（shape）から作る。`valid_mask`は流用しない。 【版4の補足】訪問の母集合は全動画indexとし、M=0の動画も空のwindow listとして訪問枠に残す（§3.2、§7.3 B1）。
4. **Memory／checkpoint（D）**：checkpointを使わないfull-gradientでは、保存activationは概ね**window点数の総和Σ_w N_wに比例して累積**する【理論導出】。係数は概算で約12 KB/点（float32）。過去の実測（最大の学習window 189,970点でpeak約2.24 GiB）と桁は合うが、これは検証ではない。動画ごとのΣ_w N_wの最大値は、許可された文書に記録がなく【未確認】、GB単位の成立性は判断できない。勾配を保つnon-reentrant checkpointは有力な候補だが、①decoderによるリストの書換え（無言の誤再計算の危険）、②custom opがctx属性に保持するtensor、③CUDA専用のop、④BN採用時のrunning stat二重更新が、検証の必須項目になる。
5. **検証計画（E）**：段階を3つに分けて提案する。interface決定前の静的確認、実装後の合成検証（custom opはCUDA専用なので、PointNeXt本体のparityはGPUでの合成検証が必要）、限定した実機確認。必要になる新しい実測（動画ごとのΣ_w N_wとM_vの集計、GPUの合成計測）は、別の依頼候補として示す。

---

## 1. 受領文書・コード版・差分の範囲（依頼書§4 A）

### 1.1 受領文書（初回監査の時点）

この表は版1作成時の受領状態である。現行の版は冒頭のメタ情報を参照する。

| 文書 | 版・日付 | 扱い |
| --- | --- | --- |
| Policy `stage5_s5_19_policy.md` | 最終更新2026-10-13 | 現行仕様の正本として全文を読んだ【文書確認】 |
| 管理書 `stage5_s5_19_0_research_management.md` | v1.39（2026-10-13） | 指定の節を読んだ。過去の「未採用」「未決」の表記はPolicyで上書きされたものとして扱った |
| 依頼書 | 版2（2026-10-15） | §4・§6を作業範囲とした |
| `docs/stage5/stage5_revision_management_record.md` | 最終更新2026-10-07 | 0章のメタ情報、6章のS5-19項（1380〜1388行付近）、D-036〜D-043（1848〜1855行）を確認した。管理書§4.12の記載と矛盾はない |
| `docs/stage5/s5-18/stage5_s5_18_summary_report.md` | — | 11章（S5-19への引継ぎ）を確認した |
| `docs/stage5/s5-18/stage5_s5_18_report_to_policy_chat.md` | — | §14.18（GPU preflight結果）、§15.9.1（runtime）を確認した（§4.6で使う） |
| `docs/stage5/s5-19/stage5_s5_19_0_research_handoff.md` | 2026-10-08 | 未追跡ファイル。依頼書の指示どおり、現行仕様を上書きしない過去の依頼として扱い、検索で該当した行だけを参照した |

### 1.2 コード版の照合結果

| 対象 | 過去の申告値 | 今回確認した値（gitメタ情報の静的読取り） | 判定 |
| --- | --- | --- | --- |
| Stage5 repository HEAD | `6cb39dc3ae2dd09818052003ada578c9dae10db5` | 同じ（`git rev-parse HEAD`）。branchは`main` | **一致**【コード確認】 |
| Stage5作業ツリー | — | `Stage5/`配下の追跡ファイルに変更なし。repository全体では`docs/stage5/README.md`の変更（S5-19依頼書へのリンク4行の追加）と、未追跡の`Stage5.zip`・`docs.zip`・`research.zip`・`docs/stage5/s5-19/`がある。ZIPは開いていない | 監査対象のソースへの影響なし |
| Stage5のコアソースを最後に変えたcommit | — | `88ac4e1`（2026-10-04、`stage5/`・`train_stage5.py`・`infer_stage5.py`・`evaluate_stage5.py`に対する`git log -1`） | HEADの祖先 |
| `Stage5/external/` | — | `Stage5/.gitignore:4`で無視されている。Stage5 repositoryでは**追跡されていない**（`git ls-files`で0件）。`.gitmodules`もない | 外部repositoryは独立したgit作業ツリー |
| PointNeXt HEAD | `b7ec10fd…` | `b7ec10fd8b9acdb1c3b18e557f0d3465eb919164`（branch `master`） | **一致**【コード確認】 |
| PointNeXtの作業ツリー | — | ` M openpoints`（submodule pointerとcheckoutの差）、未追跡の`openpoints_failed_submodule/`（中身は`gitdir: ../.git/modules/openpoints`というgitfileだけ）と`weight/`（中身は読んでいない） | 追跡ソースの変更はpointerの差だけ |
| PointNeXtが記録するopenpoints pointer | `db31e0d…`（管理書§4.8のGitHub確認） | `git ls-tree HEAD openpoints` → `db31e0d94ede35bc672ef06d1b6e4073a9c269d5` | 既存監査と一致 |
| OpenPoints HEAD | `c237b59…` | `c237b59d1f6ca65d66bb53abed19434a2aa09eee`（2026-07-05、merge PR #15 "blackwell-5090-support"） | **一致**【コード確認】 |
| OpenPointsの作業ツリー | — | 追跡ファイルの変更なし。無視されたbuild成果物（`__pycache__`、`cpp/pointnet2_batch/build/…/pointnet2_batch_cuda.cpython-311-x86_64-linux-gnu.so`、egg-info）がある | clean |
| `db31e0d`と`c237b59`の関係 | 過去監査は7ファイルのblob一致まで（§4.8） | `db31e0d`は`c237b59`の祖先。**treeが同一**（`db31e0d^{tree}` = `c237b59^{tree}` = `42834d4120c6bd7ba8d767651cbd83acc92af9d8`）。`git diff db31e0d c237b59`は空 | **全ファイルが同一**【コード確認・新知見】 |

主要7ファイルのblob（今回ローカルで`git rev-parse HEAD:<path>`と`git hash-object`を比べ、すべて一致した）：`models/backbone/pointnext.py` `b936b74…`、`models/segmentation/base_seg.py` `fdcf5c7…`、`models/layers/group.py` `96b13e2…`、`models/layers/subsample.py` `1a10790…`、`models/layers/upsampling.py` `3a2acf0…`、`models/layers/local_aggregation.py` `29f24fe…`、`models/build.py` `8c784cc…`。

### 1.3 実際のimport先（静的追跡）

- 【コード確認】`stage5/models/pointnext_s_segmentor.py:35-45`は、`Stage5/external/PointNeXt`を`sys.path`の先頭へ挿入してから`from openpoints.models import build_model_from_cfg`を実行する（同`:142-150`）。このため、名前空間`openpoints`は`Stage5/external/PointNeXt/openpoints/`（`c237b59`）へ解決されるのが通常である【理論導出】。例外は、同じプロセスで別の`openpoints`が先にimportされていた場合で、その有無は【未確認】。
- 【コード確認】PointNeXt repositoryの中にある`pointnext_official/`（追跡されたpackage）を、Stage5のソースとshellは参照していない（`grep`で0件）。`openpoints_failed_submodule/`もimport経路にない。
- 【コード確認】CUDA拡張は`OP:cpp/pointnet2_batch/__init__.py`で`import pointnet2_batch_cuda`として読まれる。読めない場合は`_MissingCudaExtension`に置き換わり、属性へアクセスした時点でImportErrorになる。`group.py:10`は`openpoints.cpp`経由、`subsample.py:8`と`upsampling.py:7`は`openpoints.cpp.pointnet2_batch`経由で、同じ拡張を使う。**実行環境でimportされる`.so`の場所とbuild元（ローカルbuildディレクトリか、installされたeggか）は【未確認】**。importを禁止しているため調べていない。
- 【文書確認】runtimeとして記録があるもの：torch `2.7.1+cu128`、CUDA 12.8、Python 3.11.15、RTX 5090、driver 580.173.02（`docs/stage5/s5-15/stage5_s5_15_report_to_policy_chat.md:688,1990`）。2026-10-06の評価前の確認で`torch 2.7.1+cu128`と`pointnet2_batch`のimport成功（`s5-18/stage5_s5_18_report_to_policy_chat.md` §15.9.1、3076行付近）。**今回の時点で同じかは未確認**。

### 1.4 既存監査との差

| 既存監査の記録 | 今回のコード確認 | 差 |
| --- | --- | --- |
| §4.8〜4.11の行番号（wrapper `167-205`、decoder patch `28-64`、norm `11-37`、factory `38-48`、dataset `237-259`・`271-302`・`343-400`、collate `26-55`、losses `103-141`、infer `194-251`、evaluate `275-348`、`train_stage5.sh:288-290`） | 今回のファイルでも同じ位置に同じ処理がある（datasetの`__getitem__`は`343-411`、collateは`26-57`まで） | 実質の差なし |
| §9.8の`train_stage5.py:360-364`、`391-399` | `make_dataset` `352-380`（`num_points=None`は`360`）、`make_loader` `383-400` | 一致 |
| §4.11の`train_stage5.py:632-776`、`1385-1418`、`1569-1571` | `run_one_epoch` `632-776`、`set_epoch`は`1571` | 一致（loader生成の行は今回追跡していない） |
| §4.8の「7ファイルのblob一致」 | 2つのcommitのtreeが同一 | **強化**（全ファイル） |
| §9.9の「実機commitのdatasetファイルとの同一性は未確認」 | ローカルcheckoutで`db31e0d`と`c237b59`のtreeが同一 | ローカルのファイル上では解消。依頼書§4 Aの「実機dataset版一致は未確認」は、このworkspaceがhostの`/mnt/data/3d_projects/models/`に対応する前提（CLAUDE.md）で、**ファイルとしては一致**。実行時のimport状態は未確認のまま |

---

## 2. 4位置の取得・保持・処理再開（依頼書§4 B）

### 2.1 PointNeXt-Sの実際の呼出し構造（共通の基礎）

【コード確認】設定は`stage5/models/pointnext_s_segmentor.py:48-110`（blocks `[1,1,1,1,1]`、strides `[1,4,4,4,4]`、`sa_layers`、`sa_use_res`、ballquery、`dp_fj`、max）。S5-18の起動条件は`train_stage5.sh:208,217,225,246-248`（dropout 0.0、nsample 32、norm、16/8/tail）と、`checks/real_h5/run_stage5_s5_18_arm.sh:49,58-61`。

```text
data = {pos:[1,N,3] float32, x:[1,2,N] float32}          wrapper :195-198
p, f = pointnext.encoder.forward_seg_feat(data)           OP:pointnext.py:443-453
  p[0]=pos, f[0]=x                       （f[0]はdecoderで使われない）
  stage0 (is_head) p[1]=p[0] (同じtensor), f[1]=[1, 32, N]     :140-143
  stage1 SA  p[2]=[1,N1,3], f[2]=[1, 64,N1]   N1=N//4          :145-169
  stage2 SA  p[3]=[1,N2,3], f[3]=[1,128,N2]   N2=N1//4
  stage3 SA  p[4]=[1,N3,3], f[4]=[1,256,N3]   N3=N2//4   ← SA3
  stage4 SA  p[5]=[1,N4,3], f[5]=[1,512,N4]   N4=N3//4   ← SA4（bottleneck）
h = pointnext.decoder(p, f)                               OP:pointnext.py:492-496
  i=-1: f[-2] ← FP1(p[-2],f[-2] ; p[-1],f[-1])  [1,256,N3]   ← FP1後（SA3のslotを上書き）
  i=-2: f[-3] ← FP2(p[-3],f[-3] ; p[-2],f[-2])  [1,128,N2]
  i=-3: f[-4] ← FP3(...)                        [1, 64,N1]
  i=-4: f[-5] ← FP4(p[-5],f[-5] ; p[-4],f[-4])  [1, 32,N ]   ← Decoder最終
  return f[-5]
.squeeze(-1)                                              OP:base_seg.py:47
logits = pointnext.head(h)  [1,2,N]                       OP:base_seg.py:48-49,138-149
wrapper: logits.transpose(1,2) → [1,N,2]                  wrapper :200-205
```

- 【コード確認】decoderのモジュール対応：`decoder.decoder`は長さ4の`nn.Sequential`。`decoder.decoder[-1]`（=`[3]`）がFP1（入力768→256）、`[-2]`がFP2（384→128）、`[-3]`がFP3（192→64）、`[-4]`（=`[0]`）がFP4（96→32）。各要素は`nn.Sequential(FeaturePropogation)`の1層だけなので、`decoder[i][1:]`は空のSequential（恒等）になる（`OP:pointnext.py:476-482,484-490`、Stage5のpatch `stage5/models/pointnext_decoder_patch.py:57-61`）。
- 【コード確認】点順：`p[1]`は`p[0]`と同じtensor（is_headはpを返すだけ：`:142-143,169`）。`p[2..5]`は前の段に対するFPSの選択順（`:146-147`）で、元window順ではない。FPSはindex 0から開始し、乱数を使わない（`OP:cpp/pointnet2_batch/src/sampling_gpu.cu:120-122`）。decoderの出力は`p[-5]=p[1]=p[0]`の点順、つまり元windowの点順へ戻る。
- 【コード確認】dtype：custom opの出力は`torch.cuda.FloatTensor`／`IntTensor`で確保され（`group.py:93`、`subsample.py:93-94`、`upsampling.py:29-30,64`）、`GroupingOperation`と`ThreeInterpolate`は`custom_fwd(cast_inputs=torch.float32)`（`group.py:79`、`upsampling.py:46`）。FP32の方針と合う。**これらのopはCUDA専用で、CPUでは動かない**。
- 【コード確認】in-place処理：活性化は`create_act`の既定で`inplace=True`（`OP:models/layers/activation.py:46`）。SAの残差出力`f=self.act(f+identity)`（`:167-168`）、FPのconvblockの最終ReLU、Headの1層目は、どれもReLUのin-place出力になる。ReLUは逆伝播のために出力を保存するので、**取得したtarget特徴へin-placeで加算するとversion counterのエラーになる**【理論導出】。fusionは`F + Δ`のout-of-place実装が必須。`QueryAndGroup`の`grouped_xyz /= self.radius`（`group.py:252-253`）は内部の新しいtensorに対するもので、取得する特徴には影響しない。
- 【コード確認】window内の乱数：SegHeadは`if dropout:`のときだけ`nn.Dropout`を作る（`OP:base_seg.py:132-133`）。dropout 0.0なら作られず、forwardに乱数要素はない。samplerは`fps`（encoderの既定`:359`、`random_sample`は不使用）。ball queryは点indexの順に先頭からnsample個を取る決定的な処理（`ball_query_gpu.cu:34-49`）。
- 【コード確認】可変状態：forward中にmoduleの状態を書き換える処理はない。GNにはrunning statがない。構築時に`group_args`を書き換えるが（`:378-384,409-431`）、forwardには影響しない。forward中の唯一の可変処理は、**decoderによる呼出し元リスト`f`の要素の置換**である。

### 2.2 4位置の一覧

`N`はwindowの実点数`N_w`（paddingなし、b_w=1）。`N1=N//4`、`N2=N//16`、`N3=N//64`、`N4=N//256`（整数除算の連鎖。`floor(floor(N/4)/4)=floor(N/16)`）。

| 項目 | 位置1：Decoder最終→同じ | 位置2：SA4→SA4 | 位置3：FP1後→FP1後 | 位置4：SA3→FP1後 |
| --- | --- | --- | --- | --- |
| Source特徴 | `f[-5]`（decoderの戻り値`h`）`[1,32,N]` | encoder直後の`f[-1]=f[5]` `[1,512,N4]` | FP1の出力（decoderのi=-1後の`f[-2]`）`[1,256,N3]` | **decoder実行前の**`f[-2]=f[4]`（SA3）`[1,256,N3]` |
| Source座標・点順 | `p[0]`、元window順 | `p[5]`、SA4のFPS順 | `p[4]`、SA3のFPS順 | `p[4]`、SA3のFPS順 |
| Target特徴 | sourceと同じ`[1,32,N]` | sourceと同じ`[1,512,N4]` | sourceと同じ`[1,256,N3]` | FP1の出力`[1,256,N3]`（**sourceとは別のtensor**） |
| Target座標 | `p[0]` | `p[5]` | `p[4]` | `p[4]`（SA3と同じ点集合・同じ順序。FP1は`p[-2]`の上に書く：`:494-495`） |
| dtype | float32 | float32 | float32 | float32 |
| 段の実在maskの供給元【提案】 | adapterがtensorのshapeから作る（`ones(1,N)`）。b_w=1でpaddingがないため全点が実在。`valid_mask`・`labels`・`point_indices`は使わない | 同様に`ones(1,N4)` | `ones(1,N3)` | `ones(1,N3)`（source・target共通） |
| 待合せ中に保持する最小state | `h`だけ（Headは`h`だけで動く） | `p[0..5]`と`f[1..4]`（FP1〜4のskip。FP4は`f[1]`、FP3は`f[2]`、FP2は`f[3]`、FP1は`f[4]`をskipに使う）と、targetの`f[5]` | `p[0..4]`、`f[1..3]`（FP2〜4のskip）、targetのFP1出力 | 位置3と同じ。tokenはSA3から作った`t_w`（32次元）だけを保持すればよい（SA3のtensorは、FP1の入力としてgraphが保持する） |
| 融合後の再開点 | `pointnext.head(h̃)` → transpose | FP1→FP2→FP3→FP4（`f[-1]`を融合結果に置き換えたリストのコピーで）→Head | FP2→FP3→FP4（`f[-2]`を融合結果に置き換えたコピーで）→Head | 位置3と同じ |
| 再開の呼出し経路【提案】 | `head`を直接呼ぶ | `decoder.decoder[k][0]`をk=3,2,1,0の順に`(p[k],f[k] ; p[k+1],f[k+1])`で呼ぶ（`i`の記法ではi=-1..-4）。BaseSegの`.squeeze(-1)`と同じ扱いを入れる | k=2,1,0（i=-2..-4） | k=2,1,0 |
| 勾配経路（位置4） | — | — | — | SA3は**3経路**で勾配を受ける：(a) loss→FP2〜4→融合target→FP1→SA4（SA4の入力はSA3）、(b) FP1のskip連結（`cat(f1=SA3, interp(SA4))`：`:222-223`）、(c) token→context→全windowのfusion。どれもdetachしない |
| 既存keyの維持 | 可。新しい呼出しは既存moduleのforwardを呼ぶだけで、新しいparameterやbufferを登録しない | 可 | 可 | 可 |
| 二重登録・可変状態のリスク | adapterが`nn.Module`でbackboneを属性として持つと、`adapter.pointnext.*`のような**重複key**が生じる | 同左。加えて**decoderのリスト書換え**（§2.3） | 同左 | 同左。SA3はdecoder実行前に参照を取る必要がある |
| 明示adapterで実現できる範囲 | 全部（OpenPointsの変更は不要） | 全部（FPを段階ごとに呼ぶadapterが必要） | 全部（同上） | 全部（同上） |
| 追加関数が必要な箇所 | `encode`、`decode_full`、`head_only` | `encode`、`decode_from(level)` | `encode`、`decode_step(FP1)`、`decode_from(level)` | 位置3と同じ。SA3の取得は`encode`の戻り値から |

【理論導出】位置1・2・3ではsourceとtargetが同じtensorで、tokenizer（mean/max）とfusionの両方がそれを入力に使う。位置4では、SA3 → token → context → **全window**のFP1後、という経路が加わる。

### 2.3 Decoderのリスト書換え（今回の主要な新知見）

【コード確認】`PointNextDecoder.forward`は`f[i-1] = ...`の形で、引数として渡されたPythonリストの要素を置き換える（`OP:pointnext.py:493-495`）。`BaseSeg.forward`は、encoderが返したリストをそのまま渡す（`OP:base_seg.py:45-47`）。結果は次のとおり。

| 書換え | 元の中身 | 書換え後 | shape |
| --- | --- | --- | --- |
| `f[-2]` | SA3 `[1,256,N3]` | FP1の出力 | **同じ** |
| `f[-3]` | SA2 `[1,128,N2]` | FP2の出力 | **同じ** |
| `f[-4]` | SA1 `[1,64,N1]` | FP3の出力 | **同じ** |
| `f[-5]` | stem `[1,32,N]` | FP4の出力 | **同じ** |

影響【理論導出】：

1. **位置4**：decoderを先に呼ぶと`f[-2]`は既にFP1の出力になっている。SA3 tokenは`encode`の直後に参照を取るか、リストをコピーしてからdecoderへ渡す必要がある。元のSA3 tensorはFP1の入力としてgraphに残るので、勾配は失われない。
2. **位置2〜4の再開**：同じリストを再利用して2回目のdecoderを呼ぶと、skipの代わりにFP出力が使われる。**shapeが一致するのでエラーにならず、値が無言で変わる**。
3. **checkpoint／recompute**：`decoder(p, f)`をcheckpointの区間に入れると、最初のforwardで引数のリストが書き換わる。backward時の再計算は同じリストのobjectを受け取るので、書換え後の値で再計算される。non-reentrant checkpointの既定の検査は、保存tensorの数・shape・dtypeを比べるが【未確認：runtimeの版の挙動】、shapeが同じなので**検出されない可能性が高い**。対策として、区間の入口でリストを浅くコピーする（`list(f)`）か、FPを段階ごとに明示的に呼び、関数の外のリストを書き換えない実装にする。
4. C0（従来の`self.pointnext(data)`）は、呼ぶたびにencoderが新しいリストを作るので、この問題は起きない。

### 2.4 Module所有とstate_dict key

- 【コード確認】既存のparameterは`PointNeXtSSegmentor.pointnext`（`BaseSeg`）の下に、`pointnext.encoder.*`・`pointnext.decoder.*`・`pointnext.head.*`として並ぶ（`pointnext_s_segmentor.py:165`、`OP:base_seg.py:22,28,40`）。GNのaffineは同じ名前のkeyを保つ（`stage5/models/norm_layers.py:11-37`）。
- 【既存監査】S3DIS→Stage5の転移は`source_key`を`pointnext.{source_key}`へ対応させる（管理書§4.9.2。今回は`checks/transfer/`の中身を再確認していない）。
- 【コード確認】checkpointの読込み：`model_factory.load_stage5_checkpoint`の既定は`strict=False`（`stage5/models/model_factory.py:38-48`）。infer・evaluateは`--strict_checkpoint`の指定でstrictになる（`infer_stage5.py:360,472`、`evaluate_stage5.py:222,682`）。
- 【提案】新しいmoduleは、**`pointnext`と同じ階層（同じ親module）**へ別のprefixで登録する。例：`s519_tokenizer.*`、`s519_context.*`、`s519_fusion.*`（名前は未決）。backboneを包み直す（例：`VideoModel.backbone.pointnext.*`）と、既存keyの前にprefixが付き、転移と既存checkpointの契約が崩れる。adapterは、**`nn.Module`ではない補助object**にするか、backboneへの参照を`nn.Module`の属性として登録しない形にして、二重登録を避ける。
- 【提案】初期化は、既存の`pointnext.*` keyを厳密に照合し（期待するkey・shape・hash）、新しいprefixのkeyだけを「明示的に初期化する対象」として扱う（Policy §3.6）。`strict=False`だけで不一致を隠さない。

### 2.5 Interfaceの提案（実装しない）

backboneに依存しない部分（tokenizer／context／fusion／動画単位の管理／集約）と、PointNeXt固有のadapterを分ける（Policy §7）。

```python
# 【提案・未実装】名前・型・例外は議論用の例
@dataclass(frozen=True)
class WindowInput:               # 非空window 1つ（b_w=1）
    points: Tensor               # [1, N_w, 3] float32（動画単位で正規化済み）
    features: Tensor             # [1, N_w, C] float32（intensity, confidence）
    point_indices: Tensor        # [N_w] int64（元pointへの対応。maskには使わない）
    window_id: int               # generate_frame_order_windowsの元のid（空windowの分だけ番号が飛ぶ）
    ordinal: int                 # 動画内の非空windowの順番（0..M_v-1）
    # labels / valid_mask はloss・評価専用。modelへ渡さない

@dataclass(frozen=True)
class StageFeature:              # adapterが返す、backboneに依存しない形
    feat: Tensor                 # [1, D, N_s]（OpenPointsの[B,C,N]配置）
    exists: Tensor               # [1, N_s] bool（shapeから作る。GT由来ではない）
    site: str                    # "dec_final" | "sa4" | "fp1" | "sa3"

class PointNeXtSFeatureAdapter:  # nn.Moduleにしない（二重登録を避ける）
    def __init__(self, segmentor: PointNeXtSSegmentor): ...
    def run_full(self, w: WindowInput) -> Tensor:           # C0: 既存のsegmentor.forwardと同じ経路
    def run_to_site(self, w, source_site, target_site
                   ) -> tuple[StageFeature, StageFeature, ResumeState]:
    def resume(self, state: ResumeState, fused_target: Tensor) -> Tensor:  # logits [1, N_w, 2]

@dataclass
class ResumeState:               # 中身はadapter固有。共有部からは見えないobject
    p: list[Tensor]              # 座標の参照（コピーしたリスト）
    f: list[Tensor]              # skip特徴の参照（コピーしたリスト）
    level: int                   # 再開するFPの段
    n_points: int                # BaseSegの.squeeze(-1)の再現・検査用
```

```python
# 動画単位の呼出し（C1/C2）【提案】
# 版4：M=0の分岐と、sampling前の点数検査を追加（§7.4-4、§7.3 B2）。完成したinterfaceではない
def forward_video(windows: list[WindowInput]) -> list[Tensor]:   # windowごとのlogits
    if len(windows) == 0:                              # M=0：softmax・stackを実行せずcontext経路をskip
        return []                                      # 予測点0・loss寄与0。訪問の記録は呼出し側（Policy §6.1）
    states, tokens, targets = [], [], []
    for w in windows:                                  # 逐次、b_w=1、graphを保持
        check_stage_sizes(w.points.shape[1])           # N_w//4..//256 ≥ 1 をcustom op呼出し前に検査（I-4）
        src, tgt, st = adapter.run_to_site(w, cfg.source_site, cfg.target_site)
        tokens.append(tokenizer(src))                  # [32]
        targets.append(tgt); states.append(st)
    ctx = context(torch.stack(tokens))                 # [M, 32]。動画内だけ。M=1でも同じ演算
    return [adapter.resume(st, fusion(t.feat, ctx[j]))   # out-of-placeの残差
            for j, (st, t) in enumerate(zip(states, targets))]
```

C0は`forward_video`の中で、各windowに対して`adapter.run_full`（つまり既存の`segmentor.forward`）を呼ぶだけにする。context用のmoduleは作らない。

**追加が必要な関数**（既存moduleの範囲内で済む）：

| 関数 | 中身 | 既存との関係 |
| --- | --- | --- |
| `encode(w)` | `pointnext.encoder.forward_seg_feat({pos,x})` | 既存の公開method |
| `decode_step(p,f,level)` | `pointnext.decoder.decoder[level][0]([p[level-1],f[level-1]],[p[level],f[level]])`（`i`の記法） | 既存moduleの直接呼出し。`decoder.forward`のループを1段だけ分解したもの |
| `decode_from(p,f,start)` | 上を最後の段まで繰り返し、`f[-5]`を返す | `decoder.forward`と同じ順序で、コピーしたリストに対して実行 |
| `head_only(h)` | `pointnext.head(h)`→transpose | 既存 |

`decoder.forward`の分解は`[1:]`が空になる現在の構成（`decoder_layers`の設定で各段がFP 1つ）を前提にしている。adapterは構築時に、各段が`FeaturePropogation`の1要素であることを検査するべき【提案】。

---

## 3. 動画単位入力の接続（依頼書§4 C）

### 3.1 現在のwindow単位の経路【コード確認】

| 処理 | 場所 | 動画単位で使える情報 |
| --- | --- | --- |
| windowの生成 | `stage5/utils/frame_windows.py:15-62`（`frame_order`の最小値から最大値までの数値区間、16/8/tail） | `window_id`は空windowも含めた通し番号 |
| 非空windowの展開 | `pseudo3d_pointcloud_dataset.py:271-302` | `samples`は`h5_index`の昇順、その中で`window_id`の昇順。空windowは除外 |
| windowの取得 | 同`:343-411` | `points`・`features`・`labels`・`valid_mask`・`frame_order`・`point_indices`・`window_start/end`、`meta.h5_index/h5_path/window_id/num_source_points` |
| 座標の正規化 | 同`:369-372`、`feature_normalization.py:28-38` | 呼ぶたびに**動画全体**の点で正規化してからwindowを切り出す。動画内のwindowは同じ座標系 |
| `valid_mask` | 同`:237-259`（label policyで加工されたもの） | **GT由来**。tokenの実在maskにしない |
| collate | `stage5/datasets/collate.py:26-57` | Nmaxまで0 padding。`num_points`は実点数。`window_id`はmetaの中だけに入る |
| loader | `train_stage5.py:383-400` | 通常の`batch_size`/`shuffle`。動画単位のまとまりはない |
| 学習ループ | `train_stage5.py:632-776` | windowごとに`loss_sum.backward()`（normalizerが0ならbackwardしない`:700-701`）。step時に全勾配を`Σ normalizer`で割る（`:712-715`）→clip（`:717`）→step。最後の端数groupもstepする（`:707-710`） |
| CEとnormalizer | `stage5/training/losses.py:103-141` | `loss_sum = mean_CE × Z_w`、`Z_w = Σ α_y` |
| validationの集約 | `stage5/training/val_aggregation.py:54-77` | `h5_index`＋`point_indices`で確率を加算。windowの出力dictをそのまま受け取れる |
| 推論・評価 | `infer_stage5.py:194-271`、`evaluate_stage5.py:275-348` | 動画内のwindowを逐次、独立にforward→確率のmean集約 |

### 3.2 推奨する最小構成【提案】

```text
既存Dataset（変更なし）         samples: [(h5_index, window)...]（非空のみ）、h5_paths（全動画）
  └ 新設 動画単位wrapper（またはsampler）   版4でB1に対応して修正
        - 訪問の母集合は全動画index（h5_paths）。samplesだけをgroup化するとM=0動画が消えるため
        - 1 batch = 1動画（B_v=1）の全非空window。window_idの昇順
        - M=0動画は、動画identityを持つ空のwindow listとして返す（空batchを通常collateに渡さない）
        - 既存Datasetは全sampleが空なら構築時に停止する。全動画空はその停止を診断として記録する
        - 動画の順序だけをepochごとにshuffle（replacementなし）。乱数は専用のtorch.Generator
          （seedとepochから決め、model構築の乱数とは分ける。Policy §3.5）
        - 長い動画のwindowの間引き、陽性によるoversamplingはしない
  └ 新設 video_window_list_collate
        - 各windowを単独で既存のpad_point_window_collate([sample])に通す
          → 1 sampleなのでmax_points=N_wとなり、paddingは0（既存監査§9.8の仮想例のB1と同じ）
        - 戻り値：{video_key:(h5_index,h5_path), windows:[b_w=1のbatch dict…], M_v}
        - 同じ動画のh5_indexがすべて一致し、window_idが昇順で重複しないことを検査
  └ Trainer（新しいループ）
        - K=2訪問Batchで1 group。groupの開始時にzero_grad
        - 各動画：forward_video → windowごとのCE → S_v = Σ loss_sum_w、Z_v = Σ Z_w
          Z_v>0ならS_v.backward()（その動画のgraphはここで解放）
        - group終了時：Z_G = Σ Z_v。Z_G>0なら全勾配を1回Z_Gで割る→clip(10)→step
          Z_G=0ならskipを記録（§3.4の10項目に従う）
```

- 【理論導出】勾配の等価性：`∇(Σ_v S_v / Z_G) = (Σ_v ∇S_v) / Z_G`。Z_Gはparameterに依存しない定数なので、動画ごとにbackwardしてから最後に割る方法は、Policy §3.2のAと勾配が一致する。これは現在のtrainerの「backwardしてから`Σ normalizer`で割る」パターン（`train_stage5.py:700-715`）をwindow単位から動画単位へ移したものにあたる。CPUで分母を先読みする方式（`accumulate_group`の`prefetch_normalizer`、`:824-882`）は、Diceのような非線形項がないCEだけの場合は必須ではない。ただし、浮動小数の加算順序で結果が変わるため、実装時にどちらかへ固定する。
- 【理論導出】K=2の別々の動画はfeatureもcontextも独立なので、1本目の動画のbackwardを終えてgraphを解放してから2本目へ進んでも勾配は等価（管理書§9.6の第一案と同じ）。**動画内のwindowは分割しない**（C1/C2では、どのwindowのlossも全windowのtokenへ依存する）。
- 【提案】識別とmetadata：動画のkeyは`h5_index`＋`h5_path`。windowは元の`window_id`と非空の`ordinal`の両方を持つ。M_vは**非空window数**で数える（既存監査§4.11.3の「Mの数え方を統一する」に対応）。各windowの実N（`num_points`）、`point_indices`、`frame_order`を保持する。
- 【提案】実点の存在とteacherの有効性を分ける：tokenとfusionが使うのはadapterがshapeから作る`exists`だけ。lossはcollateの`labels`と`valid_mask`（`losses.py`の`prepare_segmentation_targets`がignoreへ変換）だけを使う。`valid_mask`を一度もmodelへ渡さない型にする（`WindowInput`にlabelを入れない）。
- 【コード確認】現在の`__getitem__`は呼ぶたびにH5を読み（`cache_data`がFalseの場合）、動画全体を正規化する。動画単位にするとM_v回繰り返すので、**正しさは変わらないが、I/OとCPUの負荷はM_v倍**になる【理論導出】。最適化（動画単位の`__getitem__`）は任意で、最初の基準には含めない。
- 【提案】validation：`ValidationAggregator.update(output, batch)`を、windowごとの出力とb_w=1のbatch dictで呼べば、既存の集約・検査（label/validの一致、index重複）をそのまま使える。
- 【提案】推論・評価：`predict_frame_windows`／`predict_h5`のループ本体を「非空windowのリストを作る→`forward_video`→windowごとのsoftmax→既存の加算」に置き換える。集約部分は変えない。window数の記録は、infer（全window）とevaluate（非空windowだけ）の違い（既存監査§4.11.3）を明示する。

### 3.3 B_v／b_w／Kの区別

| 記号 | 意味 | 実装の層 | 初回の値 |
| --- | --- | --- | --- |
| B_v | 1訪問Batchの動画数 | `VideoWindowBatchSampler` | 1 |
| M_v | 動画vの非空window数 | collate／forward_video | データで決まる。最大値は【未確認】 |
| b_w | backboneの1回の呼出しで処理するwindow数 | adapter（`run_to_site`のループ） | 1（paddingなし、逐次） |
| K | optimizer更新までに蓄積する訪問Batch数 | trainer | 2 |

既存loaderの`batch_size`をB_vと読み替えない。既存collateのNmaxへのpaddingを動画内の全windowに使う案、固定24000点への切り出し・複製、GTによるtokenの選別は、いずれも基準にしない（依頼書§4 C、Policy §3.5）。

---

## 4. Memory・checkpoint／recomputeの静的論点（依頼書§4 D）

### 4.1 既存の文書にある規模・資源の情報

| 情報 | 値 | 出典・版 | 種別 |
| --- | --- | --- | --- |
| GPU | NVIDIA GeForce RTX 5090、報告値32607（MiBと解釈、約32 GB） | `docs/stage5/s5-16/stage5_s5_16_implementation_handoff.md:780` | 【文書確認】 |
| runtime | torch 2.7.1+cu128、CUDA 12.8、cuDNN 90701、Python 3.11.15、driver 580.173.02 | `s5-15/stage5_s5_15_report_to_policy_chat.md:688,1990`。S5-18 §15.9.1（2026-10-06）でtorchの版を再確認 | 【既存実測】現在の環境は未確認 |
| train_core／validationのwindow数 | 630／87（16/8/tail、非空のみ） | S5-18報告書 §14.18（2026-10-04） | 【既存実測】 |
| 動画数・平均window数 | train_core 144動画 → 平均約4.38 window/動画 | Policy §3.5、管理書§4.13.2 | 【文書確認】最大値・分布は不明 |
| 最大window点数 | 学習189,970点、validation177,163点 | S5-18報告書 §14.18 | 【既存実測】 |
| peak VRAM（S5-18、window単位の学習） | 2,410,486,784 B（約2.24 GiB）／2,417,278,976 B（約2.25 GiB、CE+Dice） | 同上（点数最大の16 windowでaccumulation 8、各windowのbackward後にgraphを解放） | 【既存実測】動画単位でgraphを保持する場合の値ではない |
| peak VRAM（最大validation windowの推論） | 1,181,977,600 B（約1.10 GiB） | 同上 | 【既存実測】 |
| 時間 | 1 update（8 window）約14.5 s（上限寄り）。学習1 armの20 epochで約4.6時間 | S5-18報告書 §14.18／summary §11 | 【既存実測】 |
| 動画ごとの点数・動画ごとのΣ_w N_w・最大M_v | 記録なし | `data_construct.md`・`FILES.md`・S5-18文書を検索して該当なし | **【未確認】** |

### 4.2 保存activationの構造（checkpointなし、float32、b_w=1）【理論導出】

autogradが保存するtensorを層ごとに数えた概算（B=1、K=nsample=32、`sa_layers=2`、`sa_use_res=True`）。単位はwindowの点数Nあたりのfloat数で、同じtensorを複数のnodeが保存する場合は1回だけ数えた。

| 部分 | 主な保存tensor | 概算 |
| --- | --- | --- |
| SA1（n=N/4） | `fj [35,n,32]`、conv1の出力（GN入力）`[32,n,32]`、ReLUの出力（conv2入力）`[32,n,32]`、conv2の出力（GN入力）`[64,n,32]` | 約1,304N |
| SA2（n=N/16） | 同じ構成（67/64/64/128 ch） | 約646N |
| SA3（n=N/64） | 同じ構成（131/128/128/256 ch） | 約322N |
| SA4（n=N/256） | 同じ構成（259/256/256/512 ch） | 約160N |
| Stem・残差 | 入力x 2N、skipconvの入力、ReLUの出力 | 数N〜数十N |
| FP1〜FP4 | 連結した入力と、conv・GN・ReLUの出力（`n(in+4·fp)`） | 28N＋56N＋112N＋224N ≈ 420N |
| Head | 32 ch×3 | 約96N |
| 整数のindex | max poolingのindex（int64）約30N個、ball query／three_nnのidx（int32） | 約0.3 KB/点 |
| **合計** | | **約2,950N float ≈ 約11.8 KB/点（＋約0.3 KB/点）** |

- 支配的なのは**SA1のgroup化されたtensor**（`[C, N/4, 32]`。1点あたり8N相当の要素数）で、全体の約45%を占める。
- 参考：N=189,970の場合、この式では約2.1 GiBになる。S5-18のpeak実測約2.24 GiB（parameter・optimizer・一時workspaceを含む）と**桁が合う**が、peakの時点・allocatorの挙動・一時領域を考慮していないので、**この一致を式の検証とはみなさない**。
- 動画単位でgraphを保持する場合（逐次、checkpointなし）の概念式は、管理書§9.6の`P + Σ_w A_w + max_w W_w + C`で、`A_w ≈ c·N_w`、`c ≈ 12 KB/点`とおける。context側の追加は、位置1のfusionが`N_w×約128 float`（約+4%）。位置2〜4のfusionとtokenizerは`N_s`が小さいので、ほぼ無視できる。
- 【コード確認からの導出】16/8/tailのwindowでは、各frameが最大2つのwindowに入る（`frame_windows.py:45-60`。開始位置はstrideごと、長さ16。先頭の8 frameは1回だけ）。したがって`Σ_w N_w ≤ 2·N_video`。**動画単位の保存量はおおよそ`c·Σ_w N_w ≤ 2c·N_video`**で、決め手は動画の総点数（またはΣ_w N_w）の最大値であり、平均window数ではない。
- 【版4の注記】約12 KB/点（checkpointなし）と約0.3 KB/点（checkpoint後の境界）は、実装が保存・保持するstateに依存する理論概算である。R-1で得た点数を掛けただけの値を、実測VRAMのように記載・使用しない。
- 計画用の判別式【理論導出・保証ではない】：checkpointなしで1動画が収まるには、概ね`c·max_v Σ_w N_w + P + W + C < 使えるVRAM`が必要。仮に32 GiBのすべてをactivationへ回せたとしても、`Σ_w N_w`が約280万点を超えると収まらない計算になる。CUDA context、allocatorの断片化、一時workspaceを考えると、実際の限界はこれより低い。**動画ごとのΣ_w N_wが未確認のため、成立性は判断できない**。

### 4.3 境界tensor（checkpointを使っても残るもの）【理論導出】

| 位置 | 待合せ中に保持する境界（1 windowあたり） | 概算 |
| --- | --- | --- |
| 共通の入力 | pos `[N,3]`、x `[2,N]` | 5N float |
| 位置1 | `h [32,N]` | 32N |
| 位置2 | `p[0..5]`（約4N）、`f[1..5]`（32N+16N+8N+4N+2N） | 約66N |
| 位置3・4 | `p[0..4]`、`f[1..3]`、FP1の出力`[256,N3]` | 約64N |
| token・context | `[M,32]` | 無視できる |

windowの区間（入力→取得・融合地点まで）をnon-reentrant checkpointで包む場合、保存量の理論値は約12 KB/点から**約0.3 KB/点（入力＋境界）＋ctx属性の残り（§4.4の2）**へ下がる。backward時は1 windowずつ再計算するので、peakは`P + Σ_w(境界_w) + max_w A_w + W`の形になる。ただし、**再開側（融合地点からHeadまで）も保存activationを持つ**：位置2ではdecoder全体（約516N）、位置1ではHeadだけ。必要なら再開側の区間も別にcheckpointする。

### 4.4 再計算を元のforwardと一致させるための論点

| # | 論点 | 根拠 | 内容・対策の候補 |
| --- | --- | --- | --- |
| 1 | Decoderによるリストの書換え | 【コード確認】`OP:pointnext.py:493-495` | §2.3。区間の入口で`list(f)`のようにコピーするか、段階ごとの明示呼出しにする。shapeが同じなので、metadataの検査では**検出されない**可能性がある |
| 2 | Custom opのctx属性 | 【コード確認】`group.py:97`（`ctx.for_backwards=(idx,N)`）、`upsampling.py:63`（`(idx, weight, m)`） | `save_for_backward`ではなくctx属性なので、saved-tensor hookを通らない（torchの一般的な仕様。runtimeの版の挙動は【未確認】）。non-reentrant checkpointでも**最初のforwardのidx・weightが残る**。正しさの問題ではないが、memoryは減らない（約75 B/点の概算） |
| 3 | CUDA専用・デバイス指定 | 【コード確認】`subsample.py:93-94`（device指定なしの`torch.cuda.IntTensor`）、`upsampling.py:82`（`device='cuda'`） | CPUでの合成検証では、PointNeXt本体を動かせない。現在のdevice以外を使うとずれる。GPU 1基の前提なら実害なし |
| 4 | 決定性 | 【コード確認】FPSはindex 0から開始（`sampling_gpu.cu:120-122`）、ball queryはindex順（`ball_query_gpu.cu:34-49`）、three_nnは逐次比較（`interpolate_gpu.cu:37-56`） | 乱数を使わない。同じ入力なら同じindexになる見込み。ただし、FPSの並列reductionで距離が同値の場合の扱い、cuDNNのalgorithm選択は【未確認】。再計算でindexが変わると、保存tensorの数やshapeは同じまま値だけが変わり得る |
| 5 | 乱数 | 【コード確認】dropout 0.0ならDropoutを作らない（`OP:base_seg.py:132-133`）。samplerはFPS | 乱数要素はない見込み。wrapperの既定dropoutは0.1（`pointnext_s_segmentor.py:54,123`）なので、構成時に`dropout==0`を検査する。checkpointの`preserve_rng_state`の既定に頼らない |
| 6 | 正規化のstate | 【コード確認】GN8（`norm_layers.py:11-37`）。通常のCLIの既定は`batchnorm`（`train_stage5.sh:225`） | GNならrunning statがないので再計算は安全。**BNのまま再計算すると、train modeでrunning statが二重に更新される**【理論導出】。S5-19の経路では`groupnorm`を必須として検査する |
| 7 | In-placeの活性化 | 【コード確認】`activation.py:46` | 区間の内部のin-place処理はnon-reentrantでも通常は問題ない。区間の出力（境界tensor）へin-placeで書き込まない。fusionはout-of-place |
| 8 | AMPのcast | 【コード確認】`custom_fwd(cast_inputs=float32)`（`group.py:79`、`upsampling.py:46`） | 初回はFP32でAMPなし。将来AMPを使う場合は、再計算でautocastの状態を一致させる |
| 9 | 小さいwindow | 【コード確認】`N4=N//256`。FPSは`m<=0`で何もしない（`sampling_gpu.cu:108`）。three_nnは近傍が3点未満だと距離1e40 → 重み0（`interpolate_gpu.cu:37-38`、`upsampling.py:98-100`）。BaseSegの`.squeeze(-1)` | N<256でSA4が0点の空tensorになる。その後FP1のthree_nnは、空の点集合に対してidx 0・距離1e40を返し、three_interpolateが空の特徴を参照する（範囲外の読取り、または重みの分母0によるNaNの可能性。kernelの挙動は未検証）。N<768ではFP1の近傍が3点未満。N=1では`.squeeze(-1)`が点の次元を消す。**Policy §6.1の「内部stageが0点＝処理異常」をadapterで明示的に検出する**。閾値の到達頻度は【未確認】（データ集計が必要） |
| 10 | Non-reentrant checkpointの可用性 | 【文書確認】管理書§9.6（torch公式docs 2.14を参照） | 実際の版はtorch 2.7.1と記録されている（§4.1）。2.7でのnon-reentrantの挙動、`determinism_check`、custom `Function`との組合せは**【未確認】**。利用可能とは断定しない |
| 11 | 同じNのwindowをまとめるbatch | 【コード確認】FPS・ball query・three_nnはbatchのindexごとに独立に計算する。GNはsampleごとの統計 | 理論上はsampleごとに独立。ただしConvのalgorithm選択や加算順で浮動小数の差が出得るので、toleranceを決めた比較の対象にする。初回は採用しない（Policy §3.5） |

### 4.5 概算できる量と実測が必要な量

| 区分 | 量 | 状態 |
| --- | --- | --- |
| 概算できる | 新しいparameter数（Policy §5.5）、境界tensorの量（§4.3）、保存activationの係数c（§4.2、桁のみ）、`Σ_w N_w ≤ 2N_video` | 【理論導出】 |
| 既存の実測で参照できる | 1 windowのpeak（最大window）、window数の合計、平均M | 【既存実測】、動画単位の値ではない |
| 新しい集計が必要 | 動画ごとのM_v・Σ_w N_wの分布と最大、小さいwindow（N<768）の件数 | 【未確認】。承認されたデータ集計が必要 |
| GPUでの実測が必要 | 動画単位のpeak（checkpointあり／なし）、一時workspace、1動画あたりの時間、再計算の時間増加、allocatorの断片化 | 【未確認】。GPUでの合成計測と限定した実機計測が必要 |

---

## 5. 必要なinterface判断・後続の最小検証計画・追加情報（依頼書§4 E）

### 5.1 S5-19-0本チャットで決める必要があるinterfaceの判断（判断の依頼）

> **2026-10-16 採用**：ユーザーが下表の推奨案9項目すべてを採用した（Policy §7.1、管理書v1.40 §9.12・M-066）。採用時に、I-4の`N_w<768`（`N4≥3`）の扱いはR-1の後に決めること、I-6は事後除算方式とすること、I-8の初期tensorの照合方法はS6-2で決めることを明確にした。表は提出時の文面のまま残す。

| # | 判断事項 | 本監査の推奨（提出時） |
| --- | --- | --- |
| I-1 | adapterをdecoderの段階呼出しで実装するか（`decoder.decoder[k][0]`を直接呼ぶ） | 推奨。OpenPointsは変更しない。`decoder.forward`の再利用はC0の`run_full`だけにする |
| I-2 | 新しいmoduleの所有とkeyのprefix | `pointnext`と同じ親moduleに別prefixで置く。adapterは`nn.Module`にしない |
| I-3 | 段の実在maskの形式 | shapeから作るbool `[1,N_s]`。paddingなしなら全てTrue。`valid_mask`・`point_indices`は使わない |
| I-4 | 小さいwindow・内部0点の扱い | adapterで`N_s≥1`（必要なら`N4≥3`）を検査し、違反は例外として停止。閾値の到達頻度を先に集計するかを判断 |
| I-5 | 動画単位の入力経路 | 既存のDatasetを変えずにbatch samplerとcollateを新設（§3.2）。I/Oの最適化は後回し |
| I-6 | 分母の取得 | 動画ごとにbackwardしてからZ_Gで割る方式（既存パターンの延長）か、CPUでの先読みか。どちらかに固定する |
| I-7 | checkpointの採否と区間 | 基準は逐次・checkpointなし。checkpointを有効にするかは、§5.3の計測後に判断。区間の候補は「入力→取得・融合地点」と「融合後→Head」の2つ。decoderのリストのコピーを必須とする |
| I-8 | fusionと線形層の実装形式（Linearか、Conv1d k=1か） | OpenPointsの`[B,C,N]`配置ではConv1d(k=1)が自然。ただし初期tensorのshapeが`[out,in]`と`[out,in,1]`で異なるので、Policy §3.6の「共通初期tensor」の照合方法を決める |
| I-9 | 構成時の検査 | `dropout==0`、`groupnorm`、`decoder_layers`の構造、FP32を構成時にassertする |

### 5.2 Interface決定前に確認すべき静的事項（実行なしで可能）

1. `checks/transfer/`の転移スクリプトと、S5-18の初期artifactのkey一覧（**文書に記録されたもの**）を突き合わせ、新しいprefixと衝突しないことを確認する（checkpoint本体は開かない）。
2. torch 2.7.1の公開ドキュメント・ソースで、non-reentrant checkpointとcustom `Function`（ctx属性の保持）の挙動、`determinism_check`の内容を確認する。
3. Policy §3.6の初期化契約（共通初期tensor、module別の乱数）と、I-8の層形式の対応を文書上で決める。
4. infer・evaluateのwindow数の記録方法（全windowか非空windowか）を統一する仕様を決める。

### 5.3 実装後の合成検証（承認後に実施。今回は実行しない）

custom opがCUDA専用なので、**CPUで検証できるのは、backboneをstubに置き換えた共有部分だけ**になる。PointNeXt本体を含むparityは、GPUでの合成検証が必要。

| 段階 | 項目 | 合格の基準（案） |
| --- | --- | --- |
| CPU合成（stub backbone） | tokenizerのmean/maxがexists maskに従う／token paddingに対して不変／M=0のskip、M=1で通常の演算をする／幅とheadの整除検査／NaN・Infと0点の例外 | indexとshapeは完全一致。浮動小数はdtypeごとに、**実行前に数値を固定した**atol/rtol（実測後に変更しない） |
| CPU合成（動画分離、版4でB4に対応） | 動画Aの入力を固定し、**動画Bだけ**の特徴とwindow数を変えても、Aの出力と、Aのlossに対する勾配が変わらないこと。2動画の入れ替え（順序同変性）だけでは、共同Attentionでも満たし得るため証明にならない | Aの出力・勾配が、固定したtolerance以内で不変 |
| CPU合成（loss・更新、版4でB4に対応） | Z_Gの異なる2動画、教師なしの非空window、Z_v=0の動画、M=0の動画、端数groupを含むfixtureで：`Σ S_v / Σ Z_v`と事後除算の勾配の一致、訪問枠の保持、group途中で更新しないこと、正規化後のclipが1回、Z_G>0でstep・Z_G=0でskip、非有限勾配の検出（I-6、Policy §3.4） | 勾配の相対誤差が固定した値以下。step／skipの回数とcounterが完全一致 |
| CPU合成 | state_dict：既存の`pointnext.*` keyが変わらない／新しいkeyはprefixの下だけ／二重登録がない | keyの集合が完全一致 |
| GPU合成（PointNeXt本体、合成点群） | C0：`run_full`と既存の`segmentor.forward`のlogitの一致 | 同じ経路なのでbitwiseに一致する見込み |
| GPU合成 | 段階呼出しのadapter（fusionなし）と`segmentor.forward`のlogit・probabilityの一致（4位置すべて） | bitwiseに一致するか、事前に固定したtolerance以内。**decoderのリスト書換えの回帰テストを含める** |
| GPU合成（zero-init、版4でB3に対応） | 更新前とW2更新後を分けて検証する。**更新前**：初期fusionがidentity（`W2=b2=0`なので`F+0=F`）→C0とのlogit parity。fusion第1層・tokenizer・Attentionのloss勾配が厳密に0。**W2の更新後**：非対称な入力、有効な教師点、M≥2を指定したfixtureで、context側の勾配を期待値（同じfixtureの参照計算）と比べる。graphの接続、`grad=None`、値0、AdamWのweight decayだけによるparameter変化を区別して記録する | 構造上0になるものは厳密に0。それ以外は「非0」を無条件に要求せず、参照計算との一致で判定する。対称なtoken、loss 0、M=1では0になり得る |
| GPU合成（位置4の経路分解、版4でB3に対応） | 同じforward点で、SA3への3つの枝（SA4経由、FP1のskip、token経由）を1つずつ切り分けて勾配を求め、3つの和が全体の勾配と一致すること | 和と全体の一致を、固定したtolerance以内で確認する。zero-init時にtoken枝は0になるので、3枝すべての非0は要求しない。更新後の非0の確認は、上の行の条件付きfixtureで行う |
| GPU合成 | checkpointの有無で、logit・勾配が一致すること（I-7を採用する場合） | 事前に固定したtolerance以内 |
| GPU合成 | 同じNのwindowをまとめたbatch（b_w>1）とb_w=1の一致（将来の最適化候補） | tolerance以内。初回は採用しない |
| CPU合成（小window、版4でB2に対応） | `N_w<256`（例：255）：SA4が0点になるので、custom opを呼ぶ前に停止すること。点数はN_wから事前に計算できるため、backboneなしで検査できる | 想定した例外で、custom opの呼出し0回 |
| GPU合成（小window、版4でB2に対応） | `256≤N_w<768`（例：256、767。SA4は1〜2点）：内部0点ではない。R-1の後に決める方針（I-4の残り）に従って試験を定める。それまで一律の停止を期待しない。`N_w=768`（SA4=3点）：通常の境界として、C0とのparityを確認する | 方針確定後に基準を定める／768は通常のparity基準 |

### 5.4 限定した実機確認（別途承認。依頼候補）

> **2026-10-16 更新**：R-1はユーザーが先行実行を許可した。集計スクリプト`Stage5/checks/real_h5/check_stage5_s5_19_video_scale.py`（`.sh`付き）を用意した。読むのは`point_cloud/frame_order`だけで、出力は集計値のJSONを標準出力へ出すだけ（名前・パス・動画単位の行は出さない）。手元では構文検査だけを行った。実行と結果は未受領。R-1〜R-4は、実データの処理を実機の中に閉じ、共有を集計値・合否・誤差値に限れば、元フレームを再現できるデータを共有せずに実行できる。R-3は合成点群でも計測できる見込み（未検証）。

| 依頼候補 | 目的 | 対象・規模 | 必要な権限 |
| --- | --- | --- | --- |
| R-1：動画単位の規模の集計 | checkpointの要否と成立性の判断に必要な、動画ごとのM_v・Σ_w N_w・最大window点数・N<768のwindow数 | train_core・validationのH5の`frame_order`だけ（label・特徴は読まない）。集計値だけを共有 | private H5の読取りと新しいデータ集計の承認 |
| R-2：runtimeの記録 | torch・CUDA・`pointnet2_batch_cuda`の読込み元と版 | import確認だけ（forwardなし） | import・環境照会の承認 |
| R-3：動画単位のGPU preflight | peak VRAM・時間、checkpointの効果 | R-1で選んだ小・中央・最大の動画（例：C0とC2-1、checkpointあり／なし）。checkpointは保存しない | GPUの使用・private H5の読取りの承認 |
| R-4：C0の旧推論とのparity | point対応・window構成・最終labelの一致、確率のtolerance | validationの少数動画 | 同上・既存checkpointの読取りの承認 |

### 5.5 追加情報の必要性

- 動画ごとの点数・M_vの分布（R-1）がないと、checkpointの要否・full-gradientの成立性・27 runの時間を見積もれない。
- 実行環境の`pointnet2_batch_cuda`のbuild版（R-2）がないと、ローカルのソースとbinaryの対応を確認できない。
- torch 2.7.1でのnon-reentrant checkpointの挙動（§5.2の2）。

---

## 6. 禁止事項を実施していないことと、報告の適用限界

### 6.1 実施した作業

- Repository内の文書・ソースの静的な読取りと、gitメタ情報の読取り（`git rev-parse`、`ls-tree`、`log`、`diff`、`cat-file`、`merge-base`、`hash-object`、`--no-optional-locks status`、`check-ignore`）。
- 本報告書の新規作成（同じディレクトリに既存の報告書はなかった）。
- 版2（2026-10-16）：ユーザーの採用・許可を受けて、同じディレクトリのPolicy（§7.1新設ほか）と管理書（v1.40）を更新し、R-1の集計スクリプト（`Stage5/checks/real_h5/`に2ファイル）を追加した。スクリプトは構文検査（`py_compile`、`bash -n`）だけを行い、実行していない。
- 版4（2026-10-16）：§7の指摘に対応し、R-1スクリプトを修正し、Policy・管理書（v1.41）・依頼書の案内・本書を更新した（§8）。スクリプトは構文検査だけを行い、実行していない。

### 6.2 実施していないこと

研究コード（model・Dataset・trainer等）の変更は、どの版でも行っていない。版ごとの作業は次のとおり。

- 版1：コードの変更・追加なし。`py_compile`を含む構文検査・テストもなし。
- 版2・版4：R-1集計スクリプト2ファイルを追加・修正し、構文検査（`py_compile`、`bash -n`）だけを実行した。
- 全版共通：Pythonでの対象moduleのimport、テスト、model forward、benchmarkは実施していない。
- GPUの照会、preflight、学習、推論。
- private H5・checkpoint・予測binary・`weight/`・ZIP（`Stage5.zip`・`docs.zip`・`research.zip`）の中身の読取り。H5を読む関数（`_load_frame_order_only`など）はソースを読んだだけで、呼び出していない。
- 新しいデータ集計、internal_testへのアクセス、splitやclass weightの再生成。
- fetch・pull・checkout・依存のinstall・Web取得。
- コミット、他のチャットへの送信。版1の時点ではPolicyと管理書を変更していない（版2の更新はユーザーの採用指示による。§6.1）。

### 6.3 適用の限界

- 監査は、上記のcommitのローカル作業ツリーに対するもの。実行時に読まれるCUDA拡張のbinary、Python環境、別プロセスでの`openpoints`の解決は確認していない。
- §4の保存量は、層の構造から数えた桁の推定で、allocatorのpeak、一時workspace、cuDNNの内部bufferを含まない。**VRAMや時間の保証ではなく、平均規模から最大規模を推定したものでもない**。
- non-reentrant checkpointについては、torch 2.7.1での挙動を確認していない。利用可能とは断定しない。
- 本書の提案のうち、§5.1のI-1〜I-9はユーザーが採用した（Policy §7.1）。§2.5の擬似コード、§3.2の構成図の細部、§5.2〜5.4の検証計画は未採用の提案である。Configキー・APIの名前はS5-19-0本チャットでユーザーが決める。Policyの確定仕様（9条件、27 run、full-gradient、B_v=1/K=2、b_w=1の逐次処理、評価・採否）は変えていない。


---

## 7. 総括管理側 第1監査（2026-10-16、R-1実行前）

### 7.1 対象・方法・結論

| メタ情報 | 内容 |
| --- | --- |
| 監査者 | S5-16〜S5-20総括管理チャット |
| 監査日／最終更新日 | 2026-10-16（JST） |
| 対象 | 本書版2（特に§5）、Policy 2026-10-16版§7.1等、管理書v1.40 §9.11〜9.12、依頼書v2、R-1 Python／shellと参照先ソース |
| コード基準 | HEAD `6cb39dc3ae2dd09818052003ada578c9dae10db5`。R-1の`.py`・`.sh`は未追跡の追加ファイル。以下の行位置は監査時点 |
| 方法・限界 | 【文書確認】【コード確認】【理論導出】のみ。対象moduleのimport、構文検査、合成テスト、R-1、GPU照会、private H5／checkpoint／リスト本文の読取りは実施していない |
| 判定 | **要修正。R-1の先行実行許可自体は維持するが、現行スクリプトのままの実行は修正・再確認まで保留。I-1〜I-9の採用は維持し、下記の境界条件を補う。R-2〜R-4・研究実装・学習の承認は行わない** |

R-1の主計算は既存Datasetと同じ`generate_frame_order_windows`／`point_indices_for_window`を使い、16/8/tail・非空windowの定義を維持している。通常の成功経路で読むH5 datasetは`point_cloud/frame_order`のみで、JSONにはファイル名・パス・点値は出力しない。この方向は妥当である。ただし、固定リストの**内容の許可照合**、異常時の扱い、出力境界に不足がある。

### 7.2 R-1実行前に修正する事項

以下のパスはrepository root相対。指摘は現在のデータが不正だと断定するものではなく、許可済み対象以外を開かず、異常な結果を正常な規模情報として使わないためのコード上の要件である。

| ID・重要度 | 根拠と問題 | 必要な修正・確認 |
| --- | --- | --- |
| A1・高 | 【コード確認】`Stage5/checks/real_h5/check_stage5_s5_19_video_scale.py:92-102`は件数と文字列としての重複だけを検査し、そのままH5を開く。固定ファイル名は中身の固定を保証せず、同件数の置換・別表記の同一identity・封印対象混入を検出できない。S5-18のlauncherと同じパスであることは、そのguardを継承したことにならない | **両リストを読み、全対象の照合が完了してから最初のH5を開く**。既存`resolve_active_contract`によるpin／registry／manifest検証、`assert_paths_allowed`による封印deny、`evaluation/roles.py`の`assert_list_is_role`等によるtrain_core／validationのidentity照合を再利用する。固定pinは`s5_16_bprime`。失敗時は読取り0件で停止し、pin・registry・分割を再生成しない。Metadataによる照合とH5内容の読取りを分離し、R-1のframe_order限定を維持する |
| A2・中 | 【コード確認】同`:93`の`read_path_list`はtry外。リスト不在・権限・decode例外は未処理tracebackにパスを含み得る。H5処理の例外だけを匿名化しても「名前・パスを出さない」という出力契約を満たさない。shellのcd／Python起動失敗にも環境パスが出る | リスト／contract／H5各段の失敗を、固定error code・split・件数等だけで通知し非0終了する。例外本文・chain・identity・パスを共有出力へ出さない。shell起動エラーを含むraw stderrは共有しない運用を明示し、共有可能なJSONと実機内診断を区別する |
| A3・中 | 【コード確認】同`:65-71`はframe_orderの型・整数性を検査せず生成関数に渡す。生成関数はmin/maxをint化するため、非整数float等を正規のframeとして扱い得る。同`:116,131-132`は過去件数不一致・coverage異常を記録するだけで、`:147`まで正常終了する | 1D・許容する整数dtype／値域を明示して検証し、異常値を暗黙変換しない。空配列はM=0として別扱い。coverage欠落／重複上限違反等を異常として識別し、正常結果の扱いにしない。630／87との不一致は「データ不正」と即断せず**比較来歴の確認待ち**として停止または非成功statusにし、後続の資源判断へ流さない。M=0や小window件数そのものは今回の観測対象なので、自動除外・置換しない |
| A4・中 | 【コード確認】JSONにwindow設定はあるが、入力contract照合結果・スクリプト版／依存window関数版・実行日時がなく、未追跡スクリプトの修正前後を識別しにくい。`.sh:9`の`bash ... | tee ...`では呼出し元のpipefailがない場合、Python失敗をteeの成功が隠す | 共有可能な版／hash・日時・contract検証合否・全体statusを記録する（private identityやpathは出さない）。記録場所はJSONまたは付随実行記録とする。提示する実機コマンドでは**pipelineを実行する側**でpipefailを有効にし、非0終了と空／未完了出力を結果として受け入れない |

A1の根拠：`Stage5/train_stage5.py:1361-1382`はDataset生成前にcontractとroleを照合している。`Stage5/stage5/utils/split_contract.py:305-329,362-385`は封印denyとpin解決を実装している。今回の新経路にも、この既存境界を適用する。新しい学習の許可をR-1に要求する趣旨ではない。

`largest_sum_video`のM_v／max_N_wは管理書§9.11で列挙された承認済み出力に含まれる。ただし、厳密には特定の極値動画から選んだ2値なので、「動画単位の行なし」と「全値が複数動画の平均」とを混同しない。動画識別子を付加しない。

### 7.3 §5の検証計画・採用interfaceへの指摘

| ID・重要度／期限 | 所見と必要な補足 |
| --- | --- |
| B1・高／入力interface実装前 | 【コード確認・理論導出】既存Datasetの`_build_sample_index`（`pseudo3d_pointcloud_dataset.py:271-302`）は非空windowだけを登録し、全sampleなしなら例外となる。本書§3.2・Policy I-5の「samplesをh5_indexでgroup化」だけでは**M=0動画が訪問列から消える**。Policy §6.1・§3.4は空動画も訪問枠に残すため、全動画indexを母集合とし、空window列の動画を明示的な訪問として表す経路を定義する。空batchに通常collateを適用するだけでは動画identityも保持できない。既存Datasetを変更しない方針との両立方法、全動画空の診断も具体化する。R-1で0件だったとしても合成境界テストは残す |
| B2・中／合成検証仕様確定前 | 【文書確認】§5.3はN=255/256/767/768で一律に「0点の例外」を期待している。しかしSA4の点数はそれぞれ0/1/2/3で、**256・767・768は内部0点ではない**。N<256は危険なcustom opを呼ぶ前に停止する試験、256〜767はR-1後に決める少近傍方針、768は通常境界の試験へ分ける。採用済みI-4をN<768一律停止へ読み替えない。encoder完了後にだけ検査する構成では遅いので、各sampling前の点数検査を計画する |
| B3・中／合成検証仕様確定前 | 【文書確認・理論導出】§5.3の「その他は非0」「位置4の各経路非0」は無条件の合格基準にはできない。Zero-init時のSA3→token→fusion経路は遮断され、更新後も対称token・loss・M=1等でゼロとなり得る。更新前とW2更新後を分離し、非対称入力・有効教師・M≥2等を指定したfixtureで期待勾配を比較する。graph接続、grad=None、値0、AdamWのweight decayによるparameter変化を区別する。3経路分解は同じforward点で各枝だけを切り分け、和と全勾配を比較する。ゼロ初期時に3枝すべて非0を要求しない |
| B4・中／検証計画承認前 | 【文書確認】動画2本の「入れ替え」だけでは動画間混入防止を証明できない。共同Attentionでも順序同変性は満たし得る。動画Aを固定し動画Bだけの特徴・window数を変更してAの出力／勾配が不変であることを確認する。Z_Gの異なる2動画、教師なし非空window、Z_v=0動画、M=0、端数groupを含め、I-6の正規化・訪問枠・clip1回・step／skipを検証する。浮動小数toleranceは実行前に数値固定し、実測後に都合よく変更しない |

【文書確認・判断】I-1〜I-3、I-6、I-8〜I-9の方向は現行Policyと整合する。I-6の事後除算はparameter非依存のZ_Gに対して等価だが、group途中に更新せず、非有限勾配を検出し、正規化後にclipする条件を維持する。I-7のcheckpointなし基準は採用済みであり、R-1だけでGPU成立性やcheckpoint有効化を確定しない。

R-2〜R-4は引き続き別途承認対象。R-3の合成点群は規模に応じた一次評価に使えるが、shape一致だけで実データのpeak／時間を保証しない。4位置は保持stateと再開区間が異なるため、C0とC2-1だけの結果を全9条件の成立へ一般化しない。R-1の集計値だけでは小・中央値・最大の実動画identityを選定できないので、将来実動画を選ぶ場合の実機内の選定手順はR-3計画で別途定義する。R-1へprivate一覧出力を自動追加しない。

### 7.4 文書同期の修正事項

1. 本書冒頭の準拠Policy日付・管理書版は現在の2026-10-16／v1.40へ同期し、§1.1の旧値を残すなら「初回監査時点」と明記する。§6.3の「§5の提案はすべて未採用」はI-1〜I-9採用後には正しくない。
2. §6.2の「コード変更・py_compileを含むテスト未実施」は版2の§6.1と矛盾する。版1の履歴と版2のR-1追加／構文検査を分離する。管理書冒頭の「テストなし」も構文検査との区別を明示する。
3. Policy §1の全面的なprivate H5読取り禁止と、報告§5.4・管理書§9.11のR-1許可を同期する。許可はtrain_core／validationのframe_order限定集計・その準備に限定し、R-2〜R-4や一般的なモデル実装への解除としない。依頼書は当初範囲の履歴として保持し、後続の限定許可への案内を付す。
4. 本書§2.5の擬似コードは`torch.stack(tokens)`前にM=0分岐がなく、完成したinterface例ではない。B1と合わせて境界を補う。§4.2〜4.3の約12 KB/点・checkpoint後約0.3 KB/点は実装による保存・再開stateに依存する理論概算として維持し、R-1の点数を掛けただけで実測VRAMのように記載しない。

### 7.5 次の進め方

- 実装チャットでA1〜A4とR-1関連の文書同期を修正し、変更箇所と静的確認結果を本書へ返信する。その後、R-1実行準備を再確認する。**ユーザーのR-1実行許可を取り直す必要はない**。
- B1〜B4はR-1集計そのものを妨げないが、対応方針を記録し、interface実装／合成検証開始前に解消する。小windowの最終方針はR-1結果を受けて判断する。
- 今回の監査で変更したのは本報告書のメタ情報と§7のみ。スクリプト・Policy・調査管理書の本文は修正していない。R-1の結果受領や実行成功を意味しない。

---

## 8. 第1監査（§7）への対応（2026-10-16、版4、実装チャット）

### 8.1 対応の概要

| 項目 | 内容 |
| --- | --- |
| 対応者 | S5-19-0専用静的監査チャット（Claude Code） |
| 変更したファイル | `Stage5/checks/real_h5/check_stage5_s5_19_video_scale.py`（全面改訂、script_version "2"）、同`.sh`、Policy（§1、§7.1 I-4・I-5、§8）、調査管理書（v1.41）、依頼書（冒頭の案内のみ）、本書（メタ情報、§0、§1.1、§2.5、§3.2、§4.2、§5.3、§6、本節） |
| 静的確認 | `python3 -m py_compile`と`bash -n`だけを実行し、どちらも通った。importを伴う実行・テスト・R-1は行っていない。行番号は版4の時点 |
| 判定の依頼 | A1〜A4・§7.4の修正を再確認し、R-1の実行準備完了を判断してほしい（ユーザーの許可は維持されているので、取り直しは不要） |

### 8.2 R-1スクリプトの修正（A1〜A4）

| ID | 対応 | 根拠の行（`Stage5/checks/real_h5/check_stage5_s5_19_video_scale.py`） |
| --- | --- | --- |
| A1 | **H5を開く前に2段階で照合する**。第1段（metadataのみ）：既存の`resolve_active_contract(manifest_key="s5_16_bprime")`でpins→registry→manifestを照合する。両リストを読み、件数を確認する。`contract.assert_paths_allowed`で封印をdenyする。`roles.assert_list_is_role`でtrain_core／validationのfull identity SHA-256を照合する。両splitが重ならないことを確認する。第2段は、第1段がすべて通った後にだけ実行する。失敗時は、H5の読取り0件で停止する。pins・registry・splitは再生成しない。identityの照合はファイル名とリストのhashだけで行い（`roles.py`、`split_identity.py`はstdlibのみ）、H5の中身は読まない | `verify_inputs` 113-167（pin 43、契約120-123、リスト126-132、seal 133-138、role 139-143、重なり146-152）。`main` 292-326で、第2段（`split_report`）は`verify_inputs`の後に呼ぶ |
| A2 | **すべての失敗段を固定error codeで報告する**：`contract_unresolved`、`list_unreadable`、`list_count_mismatch`、`sealed_or_unidentified_input`、`role_identity_mismatch`、`splits_overlap`、`h5_unreadable`、`frame_order_missing`、`frame_order_*`、`unexpected_failure`。共有するJSONには`error_code`とsplit名だけを出し、例外本文・chain・パス・identityは出さない（`from None`）。生のtracebackは`S5_19_R1_PRIVATE_DIAGNOSTIC=1`のときだけstderrへ出し、共有しない。`.sh`は、cdの失敗とPythonの不在も、パスを含まない固定コードのJSONで返す | `R1Error` 72-78、`_private_diagnostic` 102-105、各段のexcept、`main`のexcept 317-322。`.sh`の起動チェック |
| A3 | `frame_order`は1次元・整数dtype（`i`／`u`）・非負を検証する。float等は**変換せず**`frame_order_not_integer_dtype`で停止する。空配列はM=0の動画として数え（`videos_empty_frame_order`）、除外も置換もしない。630／87との不一致、1つの点が3つ以上のwindowに入る、どのwindowにも入らない点がある、のいずれかがあれば`status: needs_review`、`usable_for_resource_planning: false`、終了コード3とする。データ不正とは判断せず、比較来歴の確認待ちとして扱う。M=0や小windowの件数は観測値として数えるだけで、除外しない | `read_frame_order` 170-192、`video_stats` 195-227（空の扱い200-204）、`split_report`のflag 252-260、`main` 313-316 |
| A4 | JSONに`provenance`を追加した：script_version、開始・終了時刻（UTC）、Python版、repository相対パスのsource SHA-256（本スクリプト、`frame_windows.py`、`h5_io.py`、`split_contract.py`、`roles.py`、pins JSON）。`contract`には、照合した各項目の合否と、「H5を照合前に開いていない」ことを記録する。全体の`status`は`ok`／`needs_review`／`error`、終了コードは0／3／2。private identityやパスは出さない。提示するコマンドは、**pipelineを実行する側で**pipefailを有効にする | `provenance` 89-99、`HASHED_SOURCES` 61-68、`main`。`.sh`冒頭のコメント |

**実機で実行するコマンド**（R-1の実行準備完了の判断後に使う）：

```bash
cd /mnt/data/3d_projects/models/Stage5
bash -o pipefail -c 'bash checks/real_h5/check_stage5_s5_19_video_scale.sh | tee ../.tmp/log.txt'; echo "exit=$?"
```

`exit=0`かつ`"status": "ok"`の場合だけを、正常な結果として扱う。終了コード2・3、空の出力、途中で切れたJSONは結果として受け入れない。共有するのはstdout（`log.txt`）だけで、端末に出たstderrは共有しない。

**残る留保**：
- `largest_sum_video_single_extreme`は、1本の極値動画から取った2つの値である（§7.2の注記どおり、動画識別子は付けない）。
- 封印・roleの照合関数がメッセージに含める位置番号（`input #i`）は、例外本文と一緒に捨てているので、共有出力には出ない。
- importを伴う動作は、手元では確認できない。

### 8.3 Policy・文書の同期（§7.4）

| # | 対応 |
| --- | --- |
| 1 | 本書冒頭の準拠Policy（2026-10-16）・管理書（v1.41）を現行の値に同期した。§1.1は「初回監査の時点」と明記した。§6.3は「I-1〜I-9は採用済み、その他の擬似コード・構成図の細部・検証計画は未採用」に修正した |
| 2 | §6.1・§6.2を版ごとに分けた（版1：コード変更・構文検査なし。版2・4：R-1スクリプトの追加・修正と構文検査だけ）。管理書の冒頭状態でも、構文検査とテストを区別した |
| 3 | Policy §1に、R-1の限定許可（固定train_core／validationの`frame_order`だけを読む集計値の集計、事前の契約照合、R-2〜R-4・研究実装・学習は解除しない）を追記した。依頼書には、本文を履歴として保持したまま、冒頭に後続の限定許可への案内を付した |
| 4 | §2.5の擬似コードにM=0の分岐とsampling前の点数検査を加え、「完成したinterfaceではない」と明記した。§4.2に、約12 KB/点・約0.3 KB/点はstateに依存する理論概算であり、R-1の点数を掛けただけの値を実測VRAMとして扱わないという注記を加えた |

### 8.4 B1〜B4への対応方針

| ID | 対応 | 反映先 |
| --- | --- | --- |
| B1 | 訪問の母集合を、非空windowの`samples`ではなく**全動画index**（`h5_paths`）とする。既存Datasetを包む動画単位wrapper（またはsampler）が、M=0の動画を、動画identityを持つ空のwindow listとして返す。空batchは通常collateに渡さない。既存Datasetは、全sampleが空なら構築時に停止する（`pseudo3d_pointcloud_dataset.py:300-301`）ので、全動画空はその停止を診断として記録する。R-1で0件でも、M=0の合成境界テストは残す | Policy §7.1 I-5、本書§0・§3.2・§2.5 |
| B2 | `N_w<256`は、N_wから事前に計算した段の点数でcustom opの前に停止する（CPUでもbackboneなしで試験できる）。`256≤N_w<768`は内部0点ではないので、R-1の後に決める方針に従う。`N_w=768`は通常の境界としてparityを確認する。I-4を「N<768は一律停止」と読み替えない | Policy §7.1 I-4・§8、本書§5.3 |
| B3 | 更新前とW2更新後を分けた。更新後は、非対称な入力・有効な教師点・M≥2のfixtureで、参照計算と比べる。graphの接続、`grad=None`、値0、weight decayだけによる変化を区別する。位置4の3つの枝は、同じforward点で1つずつ切り分け、和と全体が一致することを確認する。zero-init時に3枝すべての非0は要求しない | 本書§5.3 |
| B4 | 動画Aを固定し、動画Bだけの特徴・window数を変えても、Aの出力・勾配が不変であることを確認する。loss・更新のfixtureには、Z_Gの異なる2動画、教師なしの非空window、Z_v=0の動画、M=0の動画、端数groupを含める。toleranceは実行前に数値を固定する | 本書§5.3 |

B1〜B4は、interfaceの実装・合成検証を始める前に解消する事項である。R-1の集計そのものは妨げない。合格基準のtoleranceの具体的な数値は、まだ決めていない（S6-4）。


---

## 9. 総括管理側 第2監査（2026-10-16、R-1実行前）

### 9.1 対象・結論

| メタ情報 | 内容 |
| --- | --- |
| 監査者／日付 | S5-16〜S5-20総括管理チャット／2026-10-16（JST） |
| 対象 | 本書版4 §8と更新された§5等、Policy 2026-10-16版、調査管理書v1.41 §9.13、依頼書の後続許可案内、R-1 script_version=2のPython／shell、contract・roles・identity・リスト読取りの依存ソース |
| 方法 | 静的な文書・コード読取りのみ。import、構文検査、合成実行、R-1、privateデータ読取り、GPU照会は行っていない。§8の構文検査成功は実装チャットの報告として扱う |
| 結論 | **主要修正は確認済み。ただし実行前残件2件があるため、R-1実行準備の受け入れは保留する**。ユーザーのR-1許可の再取得は不要。採用済みinterfaceの取消しや新しい実験条件の追加は行わない |

### 9.2 第1監査への対応確認

| 対象 | 第2監査の確認結果 |
| --- | --- |
| A1：H5前の照合 | 両splitの件数・封印deny・role照合・重複identity・split間非重複を確認してから`split_report`を呼ぶ順序を確認した。`roles.list_identities`は同一identityの重複を拒否し、`assert_list_is_role`は順序を含むidentity hashを比較する。標準の対象ではH5内容を読む必要がない。ただし使用するpinsの固定が不完全（C1） |
| A2：失敗出力 | リスト・guard・H5読取り等は固定error codeへ変換され、raw stderrを共有しない手順、任意のprivate診断flag、shellのcd／Python不在の固定応答を確認した。ただしprovenance取得の例外は保護外（C2） |
| A3：入力／整合判定 | 1D・整数dtype・非負の検査、M=0の保持、coverageと630／87不一致の`needs_review`／終了3を確認した。小windowを勝手に除外しない。今回の要請に対する修正は確認済み |
| A4：来歴／終了判定 | script_version・ソースhash・時刻・contract合否、0／2／3の状態と、呼出し側pipefailを確認した。pins実体と記録hashの対応はC1、hash取得時の失敗はC2として残る |
| B1：M=0訪問 | Policy I-5と構成案に全動画indexを母集合とする扱い、空window list、全動画空時の診断が反映された。対応方針として受け入れる。wrapper／samplerの具体的実装とテストは後続 |
| B2：小window | Policy I-4と§5.3で、N<256のcustom op前停止、256〜767の後続判断、768の通常境界を分離した。対応方針として受け入れる |
| B3・B4：勾配／動画分離 | zero-init前後・参照計算・grad=Noneと値0の区別、動画Bだけを変える不変性、loss／更新境界のfixtureを確認した。対応方針として受け入れる。数値tolerance・fixture詳細・実行結果は未確定／未確認 |
| 文書同期 | 現行Policy／管理書版、版ごとの構文検査、R-1限定許可、擬似コードM=0、理論メモリの留保が反映された。依頼書のメタ情報には軽微な更新漏れが残る（§9.4） |

### 9.3 R-1実行前の残件

**C1（高）：実際に使用するpinsとprovenanceのpinsが一致する保証がない。**

【コード確認】R-1 `.py:120`は`resolve_active_contract(manifest_key=SPLIT_MANIFEST_PIN)`とだけ指定する。既存`Stage5/stage5/utils/split_contract.py:107-108`の`Pins.load`は、明示pathがなければ環境変数`STAGE5_SPLIT_CONTRACT_PINS`を優先する。一方、R-1の`HASHED_SOURCES`／`provenance()`が記録するのは常にrepository内の`stage5/config/split_contract_pins.json`であり、`.sh`もこの環境変数を解除していない。

【理論導出】別作業の環境変数が残っていると、同じpin名でも別pinsに従ってregistry／manifestを検証する。固定対象という契約を満たさず、成功時の記録hashも実際の照合根拠を表さない。現在その環境変数が設定されているかは未確認であり、設定済みと断定はしない。

**修正要求**：R-1のPython側でrepository内の固定pins pathを`pins_path=`へ明示的に渡し、hash記録にも同じpathを使用する。shellだけのunsetではPython直接起動を保護できない。pin／registry／manifestそのものを変更・再生成しない。外部pinsを採用する新しい運用は今回追加しない。静的に引数の伝播を確認できればよく、実データで別pinsを試す必要はない。

**C2（中）：provenanceの失敗が固定JSONエラー契約から漏れる。**

【コード確認】R-1 `.py:292-305`では`report`初期化中の`provenance()`（296行）がtry（305行）の外で呼ばれる。`provenance()`（89-99行）の`_sha256()`にはファイルopen/readがある。ファイルが存在しても読取り権限等で失敗すると未処理tracebackとなり、固定error code・終了2のJSONは出ない。また、必須sourceが見つからない場合はhashを`None`にして続行する。

**修正要求**：まずhash取得を含まない最小error reportを用意し、その後try内でprovenanceを取得する。必須sourceの不在・読取り失敗は固定の`provenance_unavailable`等で扱い、H5読取り前に非成功として停止する。raw例外は既存private診断flagのみに限定する。プロセス強制終了やstdout自体の書込み不能まで正常JSONを保証する必要はないが、今回の通常のファイル読取り例外は対象に含める。

C1・C2は既存のA1／A2／A4の取りこぼしであり、追加の研究仕様判断ではない。修正後はこの2経路を中心に確認し、解消済み項目を理由なく再度開かない。

### 9.4 軽微な補足・後続への留保

- 依頼書は2026-10-16の案内を追記した一方、最終更新日が2026-10-15・版2のままである。当初本文の版2を保持したことを明記しつつ、ファイルの最終更新日／改訂番号と本報告の参照表記を同期する。R-1の計算を妨げる指摘ではない。
- source hash一覧に`split_identity.py`と`file_list_mode.py`を加えると、identity解決・role hash算出まで追跡できる。これは来歴の補強推奨であり、C1と異なり現行の読取り境界を直接破る欠陥ではない。
- `h5_io.read_path_list`のimportはh5py／NumPyのimportも伴うが、今回確認した初期化・関数定義はH5を開かない。「metadata照合前のH5読取り0件」と矛盾しない。CPUのみ／frame_orderのみというR-1の範囲を維持する。
- メモリ概算、checkpoint採否、R-2〜R-4、合成検証のtoleranceは今回確定しない。B1〜B4の方針受け入れは実装・テスト合格を意味しない。

### 9.5 次の確認

実装チャットはC1・C2を修正し、該当箇所と版を報告する。その後R-1の実行準備を最終確認する。R-1実行時は§8.2のとおり`exit=0`と`status=ok`を両方確認し、stderrを共有しない。`needs_review`の集計は確認対象として保管し、資源判断には使用しない。

今回変更したのは本報告書のメタ情報と§9だけであり、スクリプト・Policy・管理書を変更したものではない。

---

## 10. 第2監査（§9）への対応（2026-10-16、版6、実装チャット）

| 項目 | 内容 |
| --- | --- |
| 変更したファイル | `Stage5/checks/real_h5/check_stage5_s5_19_video_scale.py`（script_version "3"）、依頼書（メタ情報だけ）、本書（メタ情報と本節）、調査管理書（v1.42）。`.sh`・Policy・pins・registry・manifestは変更していない |
| 静的確認 | `python3 -m py_compile`と`bash -n`だけを実行し、どちらも通った。importを伴う実行・R-1・別pinsでの試行は行っていない。行番号は版6の時点 |

| ID | 対応 | 根拠の行（`.py`） |
| --- | --- | --- |
| C1 | repository内の固定pins（`stage5/config/split_contract_pins.json`）を、定数`PINS_PATH`として`resolve_active_contract(..., pins_path=PINS_PATH)`へ明示的に渡すようにした。既存の`Pins.load`は、明示pathがあれば環境変数`STAGE5_SPLIT_CONTRACT_PINS`を参照しない（`split_contract.py:107-108`）。Pythonを直接起動した場合も同じ。provenanceのhashと`contract`の記録も、同じ定数（`PINS_REL_PATH`）を使う。pins・registry・manifestは変更・再生成していない | 定数44-47、hash一覧66-75、契約の照合130、記録165-166 |
| C2 | `main`は、失敗し得る処理を含まない最小のreport（check名、script_version、status=error、開始時刻、window設定、read_keys）を先に作る。provenanceはtryの中で、契約の照合とH5の読取りより前に取得する。`provenance()`は、必須sourceの不在・読取り失敗を、hash=`None`で続行せずに`provenance_unavailable`（終了コード2、固定JSON）として停止する。生の例外は、既存のprivate診断flagのときだけstderrへ出す | `provenance` 95-109、`main` 303-320付近（`report["provenance"]`は319） |
| §9.4 依頼書 | 版を2.1、最終更新日を2026-10-16とし、依頼本文は版2（2026-10-15）のまま保持したことを明記した。本書冒頭の依頼書表記も同期した | 依頼書のメタ情報 |
| §9.4 hash一覧 | 推奨どおり、`stage5/utils/split_identity.py`と`stage5/utils/file_list_mode.py`をsource hash一覧に加えた | hash一覧66-75 |

**変わらない点**：H5を開く前の照合の順序、固定error code、frame_orderの検証、`needs_review`、終了コード0／2／3、実行コマンド（§8.2）はそのままである。R-1の結果としては、`exit=0`かつ`status=ok`の場合だけを受け入れる。stderrは共有しない。


---

## 11. 総括管理側 第3監査（2026-10-16、R-1実行準備の受け入れ）

### 11.1 対象・方法・判定

| メタ情報 | 内容 |
| --- | --- |
| 監査者／日付 | S5-16〜S5-20総括管理チャット／2026-10-16（JST） |
| 対象 | 本書版6 §10、R-1 script_version=3のPythonとshell、`split_contract.py`の引数伝播、依頼書v2.1、管理書v1.42 §9.14 |
| 方法 | 文書・ソースの静的読取り。第2監査のC1・C2と付随する変更を重点確認。対象moduleのimport、構文検査、R-1、private H5／checkpoint／リスト本文の読取り、GPU照会は行っていない |
| 判定 | **C1・C2は解消。今回確認した範囲で新たな実行阻害事項はなく、R-1の実行準備を受け入れる。既存のユーザー許可に基づき、§8.2の手順でR-1へ進んでよい** |

### 11.2 残件の確認結果

| 項目 | 静的確認結果 | 判定 |
| --- | --- | --- |
| C1：pinsの固定と来歴一致 | 【コード確認】`.py`の`PINS_REL_PATH`から`PINS_PATH`を作り、`verify_inputs()`が`resolve_active_contract(..., pins_path=PINS_PATH)`へ明示する。既存`resolve_active_contract`はその引数を`Pins.load`へ渡し、明示pathがある場合は環境変数を参照しない。`HASHED_SOURCES`とcontract記録も同じ`PINS_REL_PATH`を使う。Python直接起動でも固定される | 解消 |
| C2：provenance例外処理 | 【コード確認】`main()`は最小reportを先に用意し、try内で`provenance()`→`verify_inputs()`→各splitの集計を呼ぶ。必須sourceのopen/read失敗は`R1Error("provenance_unavailable")`となり、`main`で固定JSON・終了2へ到達する。hashをNoneにして続行する処理はなく、H5を開く前に停止する。raw tracebackはprivate診断flag時のみ | 解消 |
| 依頼書メタ情報 | 【文書確認】版2.1・最終更新2026-10-16と当初本文を保持した旨が記録され、本書の参照表記も同期された | 確認済み |
| hash一覧補強 | 【コード確認】`split_identity.py`と`file_list_mode.py`が追加された | 確認済み |
| 既存の読取り・出力境界 | 【コード確認】両splitのcontract／role照合後にだけframe_orderを読む順序、入力の1D・整数・非負検査、M=0保持、coverage／過去件数不一致のneeds_review、終了0／2／3、呼出し側pipefailを維持する | 後退なし |

本監査で確認したのは制御経路・引数・文書の整合である。§10の構文検査成功は実装チャットによる報告として受領し、実行時のimport成功・実データとの適合・集計結果の正しさを今回実測したとは扱わない。

### 11.3 R-1実施・結果受領の条件

- 実行対象は固定train_core／validationの`point_cloud/frame_order`に限る。既存許可の範囲であり、許可の再取得は不要。
- §8.2のpipefail付き手順を使い、完全なJSON、`script_version="3"`、`exit=0`、`status="ok"`、`usable_for_resource_planning=true`とcontract照合結果を確認する。共有はstdoutの集計JSONのみとし、raw stderrは共有しない。
- 終了2・空／途中JSONは失敗、終了3・needs_reviewは来歴／coverageの確認待ちとする。pinや期待件数を自動変更したり、対象を除外・再生成して通過させない。
- R-1結果を受けて動画規模と小window件数を検討する。`status=ok`はGPU成立性やcheckpoint不要を意味しない。`256≤N_w<768`の扱い、checkpoint採否、数値tolerance等の後続判断は残る。
- R-2〜R-4、研究モデル・Dataset・trainerの実装、合成GPU検証、学習は今回の受け入れに含めない。B1〜B4は前回確認した対応方針を維持し、実装・検証完了とは区別する。

今回変更したのは本報告書のメタ情報と§11のみ。R-1スクリプト・Policy・管理書は変更していない。**R-1は未実行・結果未受領のままである。**

---

## 12. R-1結果の受領と解釈（2026-10-16、版7、実装チャット）

### 12.1 受領と受入れ条件の確認

| 項目 | 内容 |
| --- | --- |
| 実行 | ユーザーが実機で実行した（2026-10-16T14:08:32Z）。§8.2の手順で、`exit=0`が報告された。共有されたのはstdoutのJSON（`.tmp/log.txt`、200行）だけ |
| 受入れ条件（§11.3） | 完全なJSON、`script_version="3"`、`status="ok"`、`usable_for_resource_planning=true`、`review_flags=[]`。contractは全項目true（pins・registryの照合、封印deny、train_core／validationのrole identity、split間の非重複）、`h5_opened_before_verification=false`。**すべて満たす** |
| 実行版の照合 | JSONの`source_sha256`（8ファイル）は、このworkspaceのファイルのSHA-256と全件一致した（`sha256sum`で照合）。実行されたのは、第3監査で受け入れたscript_version 3そのものである |
| 共有範囲 | 集計値、分位点、1本の極値動画の2つの値（M_v、max_N_w）だけ。名前・パス・動画単位の行は含まない |

### 12.2 結果【既存実測：R-1、2026-10-16】

| 項目 | train_core | validation |
| --- | --- | --- |
| 動画数／非空window数（S5-18の記録との一致） | 144／630（一致） | 18／87（一致） |
| 空window・M=0の動画・frame_orderが空の動画 | 0・0・0 | 0・0・0 |
| M_v：最小／中央値／p90／最大（平均） | 1／3／8.7／15（4.375） | 2／3.5／8.6／15（4.83） |
| 動画の点数 N_video：中央値／p90／最大 | 311,975／708,200／1,286,011 | 308,867／672,382／1,033,155 |
| **Σ_w N_w（動画ごと）：中央値／p90／最大** | 487,896／1,312,024／**2,465,875** | 503,162／1,246,504／1,978,148 |
| Σ_w N_w ÷ N_video：最小／最大 | 1.0／1.9175 | 1.3821／1.9147 |
| N_w（window）：最小／中央値／最大 | 52,266／152,191／189,970 | 73,335／149,574／177,163 |
| Σ_w N_wが最大の動画（1本の極値） | M_v=15、max_N_w=181,628 | M_v=15、max_N_w=160,580 |
| N_w<256／N_w<768のwindow数 | 0／0 | 0／0 |
| 1点が3つ以上のwindowに入る動画／windowに入らない点がある動画 | 0／0 | 0／0 |

整合：平均M_v（4.375）と最大window点数（189,970／177,163）は、S5-18の記録（§4.1）と一致する。`Σ_w N_w ≤ 2·N_video`（§4.2の理論導出）も全動画で成り立つ（最大1.9175）。

### 12.3 解釈【理論導出・保証ではない】

**(1) full-gradientのmemory（I-7の基準：checkpointなし）**

§4.2の係数（約11.8〜12.1 KB/点、float32、backboneの保存activationだけ）をΣ_w N_wに当てはめると、次のようになる。

| 対象 | Σ_w N_w | 保存activationの理論値 |
| --- | ---: | ---: |
| train_core 中央値 | 487,896 | 約5.4〜5.5 GiB |
| train_core p90 | 1,312,024 | 約14.4〜14.8 GiB |
| validation 最大（※） | 1,978,148 | 約21.7〜22.3 GiB |
| **train_core 最大** | **2,465,875** | **約27.1〜27.8 GiB** |

別の見方として、S5-18で実測した1 windowのpeak（2,410,486,784 B／189,970点 ≈ 12.7 KB/点。parameter・optimizer・一時領域を含む）から線形に外挿すると、最大の動画は約29.1 GiBになる。記録上のGPU容量は約32 GB（報告値32607 MiB、§4.1）である。

※版12の注記（総括管理側§14.6）：表の値は、動画内でgraphを保持する学習時の保存式に、各規模の点数を代入した概算である。validationの行も、validationの点数規模を学習相当の式に入れた値であり、validation時のno_grad推論のpeakではない。S5-18のpeakからの線形外挿には、元のpeakに含まれる固定費・workspaceも含まれるので、純粋なactivationの推計とは区別する。

- どちらの見方でも、**最大の動画は、checkpointなしではGPU容量に近い（余裕は数GiB程度）**。これにはCUDA context、allocatorの断片化、一時workspace、位置1のfusion（約+4%）、C2のtoken blockの分を含めていない。成立するかどうかは、この計算だけでは判断できない。
- 中央値〜p90の動画では、理論上の余裕は大きい。
- 一方、checkpointを入れた場合の境界の保持量は、最大の動画でも約0.7 GiBにとどまる（約0.3 KB/点）。これに、1 window分の再計算（最大window 181,628点では約2 GiB）が加わる。ただし、これは境界と再計算の一部の概算であり、区間Bを使わない場合の再開側のactivation、fusion、custom opのctx属性、固定memory・workspaceを含む全体のpeakではない（§4.3の留保）。
- **含意**：初回の基準（I-7：逐次・checkpointなし）を変えるかどうかは、R-3（最大規模の動画を使ったGPU計測）の結果を見て判断するのが妥当である。R-1の数値だけで、OOMとも成立とも断定しない（Policy §3.5により、OOMを理由にBatch・K・window長・precision・gradientの扱いを黙って変えることもしない）。

**(2) 時間の目安**

1 epochあたりの総window数は630で、S5-18と同じである。backboneのforward・backwardの量はwindow単位のS5-18とほぼ同じ規模と見込まれる。これにcontext・fusion・graph保持・（採用すれば）再計算の分が加わる。実測はしていない。

**(3) 小window（I-4の残り）**

train_core・validationとも、N_w<768のwindowは0件、最小は52,266点である。そのため、`256≤N_w<768`の扱いは、初回の学習・validationの結果には影響しない。ただし、internal_test（封印中）や将来の推論データについては、R-1の範囲外で確認していない。

**(4) M=0**

M=0の動画は0件である。B1の経路（空のwindow listの訪問）は実データでは使われないが、境界条件の合成テストは残す（§8.4、第1監査B1）。

### 12.4 判断が必要な事項（S5-19-0本チャット／ユーザー）

> **2026-10-17 採用**：ユーザーがJ-1〜J-3の推奨をすべて採用した。ただし、R-3の前にR-2を検証・記録する順序とした。Policy §1（R-2・R-3の許可範囲）、§7.1 I-4（J-1）・I-7（J-3）、§8に反映した。R-2の準備は§13。表は提出時の文面のまま残す。

| # | 判断事項 | 実装チャットの推奨（未採用） |
| --- | --- | --- |
| J-1 | `256≤N_w<768`の扱い（I-4の残り） | **N_w<768を明示的に停止（fail-fast）として扱う**。対象データでは0件なので、比較条件に影響しない。停止の理由をそのまま記録し、黙って処理しない。将来の推論データで該当した場合は、その時点で別途判断する |
| J-2 | R-3（動画単位のGPU preflight）を依頼するか | 依頼する。対象は、Σ_w N_wの最大（約247万点、M_v=15）・p90・中央値の規模。checkpointあり／なしの両方で、C0と、保持量が最大になると見込まれる位置（位置1）を含める。まず合成点群で行い、必要なら実機内で選んだ実動画で確認する（実動画の選定手順はR-3計画で定める、§11.3） |
| J-3 | checkpointの区間を、R-3の計測対象として事前に定義するか | 定義する。「入力→取得・融合地点」と「融合後→Head」の2区間。どちらでもdecoderの特徴リストのコピーを必須とする（I-7）。採否はR-3の後に判断する |

R-1の結果は、Policyの確定事項を変えない。J-1〜J-3の採用があれば、その時点でPolicyと管理書へ反映する。


---

## 13. R-2（実行環境の記録）の準備（2026-10-17、版8、実装チャット）

### 13.1 目的と、R-3より先に行う理由

R-3は、GPUの上で実際にPointNeXt-Sのcustom opとtorchのcheckpointを使う。そのため、次の3点を、計測を始める前に記録しておく。

- **どのbinaryとどの版で動くか**：実行時に読まれる`pointnet2_batch_cuda`がrepositoryのbuildと同じものか（§1.3で未確認として残していた点）。torch・CUDAの版が、過去の記録（torch 2.7.1+cu128、§4.1）と同じか。
- **`torch.utils.checkpoint`の引数**：J-3の区間をR-3で使うときの前提として、実際の版で`use_reentrant`・`determinism_check`等の引数がどうなっているか（§5.2の2）。signatureを読むだけで、動作は試さない。
- **GPUの総容量**：R-1の解釈（§12.3）で使った約32 GBは文書の記録値である。実機の値を記録し、R-3の判定の基準にする。

### 13.2 スクリプト

`Stage5/checks/real_h5/check_stage5_s5_19_runtime_record.py`（script_version "1"）と、同`.sh`。

| 項目 | 内容 |
| --- | --- |
| 起動環境 | `.sh`は、`train_stage5.sh`と同じ環境変数（`CUDA_HOME`、`TORCH_CUDA_ARCH_LIST=12.0`、`LD_LIBRARY_PATH`）を設定してから起動する |
| import経路 | model wrapperと同じく、`_ensure_openpoints_importable()`の後に`from openpoints.models import build_model_from_cfg`を実行する。modelは構築しない |
| 記録する項目 | Python・torch・torch CUDA・cuDNN・numpy・h5pyの版、torchのarch list、CUDAが使えるか、device 0の名前・compute capability・総メモリ。`openpoints`と`pointnet2_batch_cuda`の読込み元、拡張binaryのSHA-256と、repository build（`cpp/pointnet2_batch/build/lib*/`）のSHA-256の一致。`torch.utils.checkpoint.checkpoint`の引数と既定値。Stage5・PointNeXt・OpenPointsのHEAD、監査時のcommitが祖先か、実行に関わるコードが監査時のcommitと違うか |
| GPUの使い方 | CUDA contextの初期化とdevice属性の読取りだけ。tensorの確保、kernelの実行、model構築、forwardはしない |
| データ | H5・checkpoint・リスト等のデータファイルは一切開かない |
| パスの扱い | `repo:`（Stage5からの相対）・`env:`（Python環境からの相対）・ファイル名だけ、のいずれかで出す。home directory等の絶対パスは出さない |
| 判定 | `ok`（終了0）／`needs_review`（終了3）／`error`（終了2）。`needs_review`になる条件：CUDAが使えない、`openpoints`がrepositoryのcheckoutから読まれていない、拡張binaryがrepository buildと一致しない、監査時のcommitが祖先でない、実行に関わるコードが監査時のcommitと違う |
| commitの扱い | Stage5では、実行に関わるコード（`stage5/`、`train_stage5.py`・`.sh`、`infer_stage5.py`、`evaluate_stage5.py`）だけを比較する。そのため、文書や新しいcheckスクリプトをコミットしても`needs_review`にはならない。PointNeXtでは、既知のsubmodule pointerのずれ（`openpoints`）を比較から除く |
| 静的確認 | `py_compile`と`bash -n`が通った。git比較のコマンドは、このworkspaceで直接実行し、3つのrepositoryとも監査時のcommitとの差がないことを確認した。importを伴う実行はしていない |

**実機で実行するコマンド**（総括管理側の確認後）：

```bash
cd /mnt/data/3d_projects/models/Stage5
bash -o pipefail -c 'bash checks/real_h5/check_stage5_s5_19_runtime_record.sh | tee ../.tmp/log.txt'; echo "exit=$?"
```

結果として受け入れるのは、`exit=0`かつ`"status": "ok"`の場合だけである。終了3（`needs_review`）や終了2の場合も、JSONをそのまま共有してもらい、原因を確認する。共有するのはstdoutだけで、stderrは共有しない。

### 13.3 R-1スクリプトの状態

R-1の実行後、エディタ上でR-1スクリプトのファイル変更が通知された。SHA-256を確認したところ、R-1の結果に記録された値（`7480dc08…`）と一致しており、内容は変わっていない。R-1の結果はそのまま有効である。

### 13.4 R-3へ進む条件

1. R-2の結果が受け入れられること（`status=ok`）。torch・CUDA・拡張binaryが想定どおりであること、checkpointの引数がJ-3の区間に使えることを確認する。
2. R-3の計測計画（合成点群の構成、条件の組合せ、測る項目、合否の基準、共有する出力）と、計測専用harnessの範囲（どのファイルに作るか、学習経路から分けること）を文書化し、総括管理側の確認を受けること。harnessの実装は、計画が確認されてから行う。


---

## 14. 総括管理側監査：R-1結果とR-2実行前（2026-10-17）

### 14.1 範囲・結論

| 項目 | 内容 |
| --- | --- |
| 監査者／日付 | S5-16〜S5-20総括管理チャット／2026-10-17（JST） |
| 対象 | 本書版8 §12〜13、Policy 2026-10-17版§1・I-4/I-7、管理書v1.45 §9.15〜9.16、R-2 Python script_version=1／shell、import入口と拡張loader、既存train shell、共有済みR-1 JSON `.tmp/log.txt` |
| 方法 | 文書・コードの静的確認と、共有JSONの読取り・8ソースのhash照合。R-1／R-2の実行、torch／OpenPointsのimport、構文検査、GPU照会、private H5／checkpoint読取りは行っていない |
| 結論 | **R-1の共有結果を確認した。R-2の主要処理は限定許可に整合し、§14.3のR-1保全・別ログ保存を条件として実行可。現行§13.2の同じlog.txtへのteeは使わない。** R-2の収集成功と、R-3へ進むための環境受け入れは分ける |

### 14.2 R-1結果の照合

【共有結果確認】`.tmp/log.txt`は完全なJSONで、script_version=3、status=ok、review_flagsなし、usable_for_resource_planning=true、contract照合true、H5事前読取りfalseを確認した。8つのsource SHA-256は現在のworkspaceの対応ファイルとすべて一致する。`exit=0`は§12.1のユーザー実行報告によるもので、JSON単独から独立に確認した値ではない。

- train_core：144動画／630非空window、最大M_v=15、最大Σ_w N_w=2,465,875、最小N_w=52,266。
- validation：18動画／87非空window、最大M_v=15、最大Σ_w N_w=1,978,148、最小N_w=73,335。
- 両splitで空window・M=0・N_w<768・coverage異常は0件。§12.2の主要記載と一致する。分位点には小数があり、表は表示丸めである。
- R-1 JSON原本のSHA-256：`5f73f8c4cd405b11634d1708706d9f655b65b07d7e79b1329132457c3ddbd3d5`。

【判断】J-1のN_w<768停止規則は今回の観測対象を除外しない。未観測のinternal_testや将来入力まで保証するものではない。J-2／J-3の採用記録を確認し、R-2を先行する順序を維持する。

### 14.3 実行前に直す保存手順（D1・中）

【コード・文書確認】§13.2とR-2 `.sh:10`のコマンドは`tee ../.tmp/log.txt`を使う。現在このパスには§12のR-1原本があり、通常のteeは起動時に切り詰めるため、**R-2が失敗した場合もR-1の証拠が失われる**。

**対応**：実装チャットでR-1 JSONを本handoff directory内の`stage5_s5_19_0_r1_video_scale_result.json`等の専用名へ保全し、上記hashと一致することを確認する。既存の同名ファイルは上書きせず、内容を確認する。R-2は別の専用名（例：`stage5_s5_19_0_r2_runtime_record_result.json`）へ保存し、再実行時も既存結果を上書きしない。報告書・shellの提示例・管理書の原本参照を同期する。複数JSONを同一ファイルへ追記する方法も採らない。

この保存手順の修正は実行許可の取り直しを必要としない。R-2 Python本体の動作承認をやり直す事項でもない。pipeline側のpipefailと終了コードの確認は維持する。本監査では原本の移動・複製やスクリプト変更は行っていない。

### 14.4 R-2スクリプトの静的確認

| 項目 | 所見 |
| --- | --- |
| 読取り・GPU境界 | `record_versions`は版・CUDA可用性・device属性を取得する。`record_extensions`はwrapperと同じimport入口と拡張moduleの場所／hashを記録する。コード上、model構築・tensor作成・forward・custom kernel呼出し・データ読取り・自動build/installはない。参照したOpenPoints loaderも既存拡張importであり、欠落時にJIT buildする経路ではない |
| shell環境 | CUDA_HOME、TORCH_CUDA_ARCH_LIST、torch libを先頭にしたLD_LIBRARY_PATHの設定は既存`train_stage5.sh:22-38`と対応する。起動前のtorch importもR-2許可範囲に含む。R-3でも同じ起動条件を使う必要がある |
| エラーと来歴 | 最小reportを先に作り、source hashと収集処理をtry内に置く。失敗時は固定error code、raw例外はprivate診断flag時のみstderr。相対化したmodule位置・binary hash・git結果を記録する。研究データのidentity・パスを集める処理はない |
| 拡張照合 | loaded .soとrepo build候補のbyte一致を判定する。**一致は同じbinaryである証拠で、現在のCUDA/C++ソースからbuildされた証明ではない**。build由来・kernel動作は未確認として残す |
| git確認 | 監査commitからの追跡コード差分を確認し、PointNeXtの既知submodule pointer差は除外する。未追跡ソースは比較対象外であり、「全実行コードの同一性を証明」とは表現しない。チェック用ファイルと文書の追加commitを許容する方針は妥当 |
| checkpoint API | signatureと既定値の収集だけで、checkpoint動作・custom autogradとのparity・memory削減は確認しない。これらはR-3で計画・検証する |

**D2（低、git状態の判定補強）**：`.py:115,117`の`returncode > 1`だけでは、signal終了の負値をunknownに分類できない。diffがsignal終了すると`code_differs_from_audited_commit=false`になり得る。またHEAD取得失敗の`head=None`自体はreview flagにならない。`returncode not in (0,1)`をunknown、HEAD未取得もneeds_reviewとする補強を推奨する。現行の通常成功経路を止める理由ではないが、R-2結果にHEAD欠落やgit異常があれば管理側で受け入れない。

### 14.5 R-2結果の受け入れとR-3への条件

**D3（判定の意味の明確化）**：現在の`status=ok`の条件にはtorch／CUDA版の過去記録との比較とcheckpoint必須引数の確認は含まれない。したがって、`status=ok`は「収集と実装済みの照合が成功」を意味し、環境互換性・checkpoint利用可まで自動合格にしてはならない。§13.4の「signatureが区間に使えること」は、API上の必要引数の存在確認と、実動作の確認へ分ける。

R-2受領時に、管理側は以下を確認する。

1. 完全なJSON・終了コード・source hash・3repositoryの非null HEADと照合状態、拡張の読込み元とbyte一致を確認する。raw stderrは共有しない。
2. torch 2.7.1+cu128／torch CUDA 12.8等の既存記録との差を確認する。差があれば即「不正」とせず、R-3で使う環境として再評価する。必要なら版差をneeds_reviewへ機械分類してもよい。
3. `use_reentrant`・`determinism_check`等、R-3で使う引数がsignatureに存在するか確認する。存在だけでrecomputeの正しさを保証しない。
4. device属性・総容量を受領してから、R-3の計測計画・harness範囲・停止条件・parity基準を確認する。status=okだけでR-3を自動開始しない。

R-2がerror／needs_reviewでも共有可能JSONを受領して原因を調べられる。環境の自動更新・拡張再build・条件変更は行わない。

### 14.6 文書解釈の補足

- §12.3の27.1〜27.8 GiBは動画内graph保持時の理論概算であり、validation時のno_grad推論peakではない。「validation最大」はvalidationの点数規模を学習相当の保存式へ代入した値として表記する。
- checkpoint後の「約0.7 GiB＋約2 GiB」は境界＋再計算の一部の概算であり、区間B未適用時の再開側activation、fusion、custom ctx、固定memory・workspaceを含む全peakではない。§4.3の留保を§12.3にも併記する。S5-18 peakからの線形外挿には元peakの固定費・workspaceも含まれるため、これを純粋なactivation推計と混同しない。
- `.tmp/log.txt`のUTC実行時刻は2026-10-16T14:08:32Z（JST同日23:08:32）。R-1日付の整合に問題はない。
- 依頼書の案内はR-1までの履歴である。今後再利用する場合は、現行PolicyのR-2／R-3限定許可へ案内を同期する。

今回変更したのは本報告書のメタ情報と§14のみ。R-2は未実行であり、R-3の計測計画・harnessを受け入れたものではない。


---

## 14B. R-2の結果の受領と解釈（2026-10-17、版9、実装チャット）

> **版12の注記**：版9〜11では、この節も`## 14`だったため、総括管理側の§14（R-1結果とR-2実行前の監査）と番号が重複していた。本文はそのまま残し、番号だけを§14Bへ改めた（小節も14B.1〜14B.4）。版11以前の文書で「報告書§14.1〜14.4（R-2の結果）」とある参照は、この節を指す。§14.3の解釈のうち、総括管理側の監査（§16.2）で強すぎると指摘された箇所は、§14B.5で訂正した。

### 14B.1 受領と受入れ条件の確認

| 項目 | 内容 |
| --- | --- |
| 実行 | 総括管理側のR-2監査で実行が承認された後、ユーザーが実機で実行した（2026-10-17T05:09:04Z）。共有されたのはstdoutのJSON（`.tmp/log.txt`）だけ |
| 受入れ条件（§13.2） | `script_version="1"`、`status="ok"`、`review_flags=[]`。JSONは欠けなく出力されている。**満たす** |
| 実行版の照合 | JSONの`source_sha256`（R-2スクリプト`9ac45904…`、`pointnext_s_segmentor.py` `65349858…`）は、workspaceのファイルのSHA-256と一致した |
| データ・GPU | `data_read="none"`。GPUはcontextの初期化とdevice属性の読取りだけ（スクリプトの設計どおり） |

### 14B.2 結果【既存実測：R-2、2026-10-17】

| 区分 | 記録された値 | 判定・意味 |
| --- | --- | --- |
| コード版 | Stage5 `6cb39dc`、PointNeXt `b7ec10f`、OpenPoints `c237b59`。どれも監査時のcommitと同一で、実行に関わるコードに差分なし | §1.2の静的照合が、実機の実行環境でも成り立つことを確認した |
| 起動環境 | `CUDA_HOME`と`LD_LIBRARY_PATH`が設定され、`TORCH_CUDA_ARCH_LIST=12.0` | `train_stage5.sh`と同じ |
| 版 | Python 3.11.15、torch 2.7.1+cu128（CUDA 12.8）、cuDNN 90701、numpy 2.2.2、h5py 3.13.0 | §4.1の過去の記録（S5-15・S5-18）と一致する |
| GPU | device 1基、NVIDIA GeForce RTX 5090、compute capability 12.0。torchのarch listに`sm_120`を含む。**総メモリ33,665,581,056 B（31.35 GiB、32,106 MiB）** | 文書の記録値「32607 MiB」とは計測の仕方が異なる。以後のmemoryの判断では、torchが返したこの値を基準にする |
| `openpoints` | `repo:external/PointNeXt/openpoints/__init__.py`から読まれる | §1.3の静的導出（`sys.path`の先頭への挿入）が実行環境でも成り立つ |
| 拡張binary | `pointnet2_batch_cuda`は、Python環境のsite-packages（`env:lib/python3.11/site-packages/…so`）から読まれる。SHA-256 `b5be00ae…`は、repository build（`cpp/pointnet2_batch/build/lib.linux-x86_64-cpython-311/`）の`.so`と**一致**する | §1.3で【未確認】としていた「実行時のbinaryとrepositoryソースの対応」が解消した。install済みのbinaryは、repositoryのbuildと同じものである |
| `torch.utils.checkpoint` | 引数は`function, args, use_reentrant, context_fn, determinism_check, debug, kwargs`。既定値は`use_reentrant=None`、`determinism_check='default'`、`debug=False`。`set_checkpoint_debug_enabled`がある | §5.2の2のうち、引数の存在は確認できた。動作は試していない |

### 14B.3 解釈とR-3への含意【理論導出・保証ではない】

**(1) 最大の動画のmemoryの余裕**

R-1の解釈（§12.3）で使ったGPU容量を、実測の31.35 GiBに置き換える。checkpointなしの理論値は次のとおり。

| 見積りの方法 | 理論値 | 総メモリとの差 |
| --- | ---: | ---: |
| 保存activationの係数から（約11.8〜12.1 KB/点） | 約27.1〜27.8 GiB | 約3.5〜4.2 GiB |
| S5-18の1 windowのpeakから線形に外挿 | 約29.1 GiB | 約2.2 GiB |

この差には、CUDA context、allocatorの断片化、一時workspace、fusion・token blockの分を含めていない。§12.3の結論（checkpointなしでは容量に近く、成立するかはR-3で測る）は変わらない。余裕はむしろ小さく見積もるべきである。

**(2) checkpointの引数（R-3のharnessへの要件）**

- `use_reentrant`の既定値は`None`である。この版で`None`のときにreentrant方式とnon-reentrant方式のどちらが使われるか、警告が出るかどうかは、動作を試していないので【未確認】。そのため、**harnessでは`use_reentrant=False`を明示的に渡し、既定値に頼らない**。
- `determinism_check='default'`が検査するのは、再計算した保存tensorのshape・dtype・device等のmetadataであり、値ではない（torchの公開仕様による。この版での挙動は未確認）。§2.3のdecoderリスト書換えのように、shapeが同じまま値がずれる誤りは、この検査では捕まらない。**そのため、R-3では、checkpointあり／なしの勾配一致を、harnessで別途確認する必要がある**（J-2の計測項目に含め済み）。
- `debug`と`set_checkpoint_debug_enabled`がある。再計算の不一致を調べるときの補助として使える。

**(3) 拡張binary**

実行時のbinaryがrepositoryのbuildと同じなので、§4.4で読んだcustom op（FPS・ball query・grouping・three_nn・three_interpolate）のソースは、R-3で実際に動くkernelに対応する。

### 14B.4 次の作業

§13.4の条件1（R-2の受け入れ）は満たした。次は条件2として、R-3の計測計画と、計測専用harnessの範囲を文書にまとめ、総括管理側の確認を受ける。harnessの実装は、計画が確認されてから行う。計画には、少なくとも次を含める。

- 合成点群の構成（最大：15 window・Σ約247万点、p90、中央値）
- 条件の組合せ（C0・位置1・位置2 × checkpointなし／区間A／区間A＋B）
- 測る項目と記録の形式（peak allocated／reserved、OOM、時間、再計算による時間の増え方、勾配一致）
- `use_reentrant=False`の明示と、decoderリストのコピー
- 停止条件と、共有する出力（数値だけ）


### 14B.5 解釈の訂正（版12、総括管理側の監査§16.2・§14.5を受けて）

| 箇所 | 版9の記述 | 訂正 |
| --- | --- | --- |
| §14B.2「拡張binary」の行 | 「§1.3で【未確認】としていた『実行時のbinaryとrepositoryソースの対応』が解消した」 | byte一致が示すのは、**install済みのbinaryと、repository内のbuild成果物が同じbinaryである**ことまでである。その成果物が現在のCUDA/C++ソースから、どのcompiler設定でbuildされたかという来歴は**未確認のまま**である |
| §14B.3(3) | 「custom opのソースは、R-3で実際に動くkernelに対応する」 | 断定しない。ソースとbinaryの対応は、build来歴が未確認なので推定にとどまる。R-3では、kernelの挙動をparity・勾配検査で確かめる |
| §14B.2「GPU」の行 | 文書の旧値との差は「計測の仕方が異なる」 | 旧値（32607 MiB）とR-2の値（32,106 MiB）の取得条件は照合していないので、差の理由は断定しない。R-2の値を今回の基準とする |
| §14B.2「`torch.utils.checkpoint`」の行 | 「引数の存在は確認できた」 | 確認したのはsignatureに引数が**存在する**ことだけで、checkpointの動作・custom autogradとの整合・memoryの削減は確認していない。これらはR-3で確かめる |
| §14B.1 | 終了コード | `exit=0`は、ユーザーの実行報告による値である。JSONには終了コードが含まれないので、JSON単独からは確認できない |
| R-2の`status=ok`の意味（§14.5のD3） | — | `status=ok`は「収集と、実装済みの照合が成功した」という意味である。torch・CUDAの版の互換性や、checkpointが使えることまでを自動的に合格としたものではない |

---

## 15. R-3計測計画の作成（2026-10-17、版10、実装チャット）

R-3の計測計画を、別文書`stage5_s5_19_0_r3_gpu_measurement_plan.md`（版1、同じディレクトリ）として作成した。harnessは実装しておらず、計測も行っていない。

| 項目 | 計画の内容（詳細は計画書の各節） |
| --- | --- |
| 問い | Q1：最大規模の動画をcheckpointなしで処理できるか。Q2：区間A・A＋Bの効果と時間の増え方。Q3：checkpointで勾配が一致するか。Q4：1動画あたりの時間（計画書§1） |
| harness | `Stage5/checks/dummy/`に計測専用の3ファイルを新設する。`stage5/`パッケージと学習・推論・評価のコードは変更しない。`use_reentrant=False`の明示と特徴リストのコピーを必須とする（§4） |
| 入力 | 合成点群だけ。R-1に合わせた規模L（15 window、Σ 2,465,875）・P90（9 window、Σ 1,312,024）・MED（3 window、Σ 487,896）。較正K0（1 window、189,970点）、勾配検査G（3×20,000点）（§5） |
| 条件 | C0・位置1（C2-1）・位置2（C2-2）×checkpointなし／区間A／区間A＋B の7通り×3規模＝21条件と、較正1件（§6） |
| 正しさの検査 | atomicAddによる揺らぎを基準として測り、checkpointの有無で勾配を比べる。わざと特徴リストをコピーしない対照（G-neg）で、検査が誤りを検出できることを確かめる。許容差は実行前に固定する（§7.2） |
| 出力 | 条件ごとに1行のJSON（数値だけ）と、全体のまとめ行。終了コード0／3／2（§8） |
| 判定の目安 | 安全余裕M_safeを使って、I-7の判断材料を整理する。自動では決めない（§10） |
| 所要時間 | GPU占有で約1時間の見込み（§11） |
| 判断依頼 | K-1：M_safeの値（総メモリの10%を提案）。K-2：C2を代表にし、位置3・4とC1を測らないこと。K-3：G-negを含めること。K-4：harnessの置き場所。K-5：許容差・較正範囲の固定（§12） |

計画作成の過程で、grouping・interpolationのbackwardがfloatの`atomicAdd`を使うことを確認した（`group_points_gpu.cu:30`、`interpolate_gpu.cu:146-148`）。checkpointがなくても勾配はbitwiseに再現しないので、勾配一致は、揺らぎを測った上で許容差で判定する形にした。


---

## 16. 総括管理側監査：R-2結果・R-3計画とK-1〜K-5（2026-10-17）

### 16.1 範囲・判定

対象はR-3計画書版1、本書のR-2結果節（重複している後半の§14）と§15、Policy 2026-10-17、管理書の採用記録、共有R-2 JSON、R-2スクリプトとOpenPointsのdecoder等の関連ソースである。harnessはまだ存在せず、**実装監査ではなく計画監査**である。GPU実行・対象moduleのimport・実データ読取りは行っていない。

**判定：R-2の環境記録はR-3計画を進める根拠として受け入れる。R-3計画は以下の修正が必要で、現時点でharness実装開始・GPU計測開始の最終受け入れは行わない。** K-1〜K-5については推奨と判断材料を示すだけで、ユーザーの採用判断を代行しない。既存のR-3限定許可の取消しや、同じ許可の再取得を求めるものではない。

### 16.2 R-2結果の確認と留保

【共有結果確認】現在の`.tmp/log.txt`はR-2 script_version=1、status=ok、review_flagsなしの完全なJSONである。2件のsource hashは現在のworkspaceと一致した。3repositoryのHEADは監査基準と一致し、祖先判定true・追跡コード差分false。torch 2.7.1+cu128／CUDA 12.8、RTX 5090、総メモリ33,665,581,056 B、repo OpenPointsの読込み、loaded .soとrepo buildのbyte一致、checkpointの`use_reentrant`等の引数を確認した。終了コードそのものはJSONに含まれないため、実行記録へ残す。

R-2 JSONのSHA-256は`59720c03d462f8cab227597a3e8c9db50f77822eb0b3dd1e142c47441e212905`。

**訂正が必要な解釈**：R-2結果節の「実行binaryとrepositoryソースの対応が解消」「読んだソースが実際に動くkernelに対応する」という断定は強すぎる。byte一致が証明するのは**install済みbinaryとrepo内build成果物が同じ**ということまでである。現在のソースからbuildした来歴・compiler設定は未確認。GPU容量の旧値との差も、取得条件が未照合のまま「計測方法の違い」と断定せず、R-2値を今回の基準とする。checkpointの引数存在も実動作の検証ではない。

### 16.3 計画の修正事項

| ID・重要度 | 問題と根拠 | 修正内容 |
| --- | --- | --- |
| E1・高 | 計画§8・§10は`総容量−peak reservedの中央値`を安全余裕としている。中央値では1回の高いpeakを隠し、PyTorch reserved外のCUDA context・他のdevice使用分も残余から引けない | 時間の代表値は中央値でよいが、容量判定は予備実行も含む**観測最大peak**を使う。総容量−reservedは「allocator上の差」と明記する。開始時・同期した測定境界でdevice free/totalも記録し、非allocator使用分と他プロセスの影響を区別する。測定境界のfree値を連続的な真の最小freeと称さない。10%は安全保証ではなく運用上の事前余裕とする |
| E2・高 | §7.1では予備動画のpeakを捨て、resetは入力転送後。zero_grad・graph参照解放の時点、AdamW state生成前後のbaselineが未定義。§4.2は1動画ごとstepで、PolicyのK=2と異なるのに§13ではpeakをそのまま推定している | 各測定のmodel.train、zero_grad(set_to_none等)、前回output/loss/stateの解放、同期・reset・入力転送・stepの順序を固定する。入力転送を含めるならresetを転送前とし、予備時の初回peak／OOMも保存する。初期baselineとoptimizer state生成後baselineを分ける。1動画stepは計測上の近似と明記し、最大規模のK=2確認、または2本目forward開始時に残るgrad buffer等を含む保守的な測定条件を追加する。学習の更新契約自体は変更しない |
| E3・中 | §5.2はNumPy seedだけを固定し、model初期値・torch RNG・G用fusion非zeroの分布が未指定。単に同seedで別構造を構築するとbackboneの対応初期値が変わり得る | ケース番号対応表、NumPy／torch seed、比較間の共通stateコピー／hash、G用最終fusion層の非zero分布・尺度を事前固定する。比較対象を同時にGPUへ置いてmemoryを水増ししない。主計測はzero-init開始＋更新後、Gは感度を確認する専用非zero fixtureと分離する |
| E4・高 | §7.2のG-negは「コピーを省けば必ず全勾配差≥1e-3」と仮定する。decoderがリストを書換えることはコード上確認できるが、closureがどのリストを再利用するか、再計算範囲、metadata検査等により、例外になる／変化しない場合もある | 再計算で使われる外部リストが最初のforwardで確実に書換わるfixtureを明示する。期待するcheckpoint例外も検出成功に含め、無関係な例外は失敗とする。コピー省略版で再現できなければそのfixtureはinconclusiveであり、正常checkpointの不正を意味しない。別に既知の数値摂動を用いて誤差検出器の感度を検査する案を用意する。負例は独立プロセス・明示フラグで隔離する |
| E5・中 | §7.2のG-noiseはarchitecture別か未定義。parameterごとの誤差上限もあるがnoiseには全体上限しかない。grad=Noneや全体参照norm=0、全要素finite、checkpoint比較でのlogits検査が未定義。G-parityはC0だけ | C0／P1／P2それぞれ同条件のnoiseを取り、全体・parameter別・近ゼロ基準と比較する。勾配のkey／shape／Noneと0を照合し、有限性・全体norm=0分岐を定義する。checkpoint比較ではlossだけでなくlogitsも照合する。P1/P2のzero-init adapter対既存経路のparityも先に確認する。Gの非zero fixtureと混同しない |
| E6・中 | §6.3の「C2はC1の上位集合」「位置3/4は位置1/2の間」は実測上限の証明ではない。§6.1はP1のBを省略する一方、Policyの計測枠はA＋Bを含む | C2／P1／P2は**初回スクリーニングの代表**と位置付ける。C2は単純にC1へ層を足した同一計算ではなく、保持state・kernel・autogradにより単調性を保証できない。P1のHeadにも保存activationがあり、P1-Aが10%条件未達ならP1-A＋Bを追加計測する事前分岐を設けるか、最初から含める。現21条件だけでA＋Bも不足・全9条件成立と結論しない。C0の全経路checkpointはC2の区間Aと別定義だと明記する |

追加の計画上の明確化：K0と小規模Gを先行し、異常／inconclusiveなら大規模測定は保留する順序が望ましい。予備中OOM、部分結果、子プロセス異常終了、行欠落、全体status・終了コードの対応を定義する。OOMは条件別に記録して比較を継続できるが、全体okを「すべての条件が成立」と解釈させない。全parameterのgrad保存はCPUへ退避し、検査器そのもののGPU使用量を主計測へ混ぜない。

### 16.4 K-1〜K-5の判断材料（推奨。未採用）

| ID | 管理側の推奨 | 利点・理由 | 採用条件／制約 |
| --- | --- | --- | --- |
| K-1：安全余裕10% | **測り方を修正して採用推奨** | 約3.135 GiBを事前に確保する運用基準で、測定後の閾値選びを防ぐ。今回の境界的な容量では、単にOOMしなかった条件より慎重に選べる | E1の最大peak・device側使用状況を併記する。10%に物理的な保証はなく、過剰なら時間増、過小ならOOMリスクが残る。reserved中央値との差をそのまま安全余裕とはしない |
| K-2：C2・位置1/2へ限定 | **初回の探索として条件付き採用推奨** | 3方式・4位置をすべて測る前に、大きい点数でのfusionと大きい再開区間という主要負荷を少ない条件で調べられる | 全9構成の保証には使わない。P1-A＋Bの不足分岐を追加し、最終実装で位置3/4・C1も必要な成立確認を行う。省略理由は厳密な上限関係ではなく調査効率 |
| K-3：コピーなし負例 | **負例を置く方針は採用推奨、現判定文は修正** | 正常系が一致するだけでなく、意図したバグを検出できることを確認できる | E4の再現条件・期待例外・数値差検出を明示する。負例不成立と正常実装不正を区別する。単なるコピー削除で必ず1e-3差が出るという保証はしない |
| K-4：checks/dummy配置 | **そのまま採用推奨** | 合成データ専用・学習経路から隔離という既存の配置慣習に合う。試作のadapterを本番実装として流用したと誤認しにくい | GPU負荷の大きい手動実行である旨を明記し、通常の全dummy testに自動登録しない。実行フラグ／manifestで条件を明示し、本番packageからimportしない |
| K-5：許容差とK0範囲 | **数値は初回の判定基準として条件付き採用可能。一括無条件採用は非推奨** | loss 1e-6、logit絶対1e-5、全体grad相対1e-5、parameter別1e-3、K0比0.8〜1.25を事前固定することで事後調整を防げる | 原子加算の実際の揺らぎは未測定。E5を補いnoise超過は失敗断定せずinconclusiveとする。K0は合成／実データ、ignore割合、optimizer状態・peak区間が異なるため較正ではなくsanity check。範囲内は正しさの証明でなく、範囲外は調査開始条件。再計画時は別版・理由付きで再判断し、同じ結果を閾値だけ変えて合格にしない |

ユーザーが選びやすい推奨のまとめは、**K-4は採用、K-1〜K-3は上記修正条件付き採用、K-5は数値を初回の保留判定付き基準として採用し、不足する比較規則を先に補う**、である。これは管理側の提案であり、採用済みとしてPolicyを更新しない。

### 16.5 記録・文書の修正

1. 現在、本報告書には`## 14`が2つある（総括監査とR-2結果）。§14.1等の参照が一意でない。履歴本文を残したまま番号を整理し、計画書・管理書・メタ情報の参照も同期する。
2. `.tmp/log.txt`は現在R-2になっている。前回要求したR-1専用原本は本handoff directoryに見当たらず、`.tmp`内の関連名検索でも確認できない。別の保存先があれば記録し、なければ未保全として明記する。表からJSONを再構成して原本と呼ばない。R-1の過去の管理確認記録は残るが、原本を確認できないという来歴上の制約を隠さない。
3. R-3計画§8が再び`.tmp/log.txt`へのteeを指定している。R-2を専用名で保全して上記hashを照合し、R-3はrunごとに新規のJSONLへ保存する。上書き防止・原本への参照をharness実装前に定める。
4. 合成点群で再現するのは規模・主要tensor shapeであり、実データのmemory／時間を保証しない。L以外のMとΣの分位点は同一動画の組合せでなく、Lの各window配分も構成値である。重みの値にmemory／時間が一切依存しない、forwardがあらゆる環境で決定的という断定も避け、固定shape下の概算とruntimeでのparity確認を区別する。
5. K=2の実装確認を含む最終harnessの計測値から27 run全体の時間を見積もる場合も、validation・保存・I/O・起動・再実行の費用を別にする。現「約1時間」は作業予算の概算で、実データ学習時間ではない。

### 16.6 次の順序

K-1〜K-5のユーザー判断とE1〜E6・記録面の修正を計画へ反映する。その計画を確認後、専用harnessを実装し、実装監査を受けてからGPU計測へ進む。今回編集したのは本報告書メタ情報と§16だけであり、計画・Policy・コードを変更したものではない。

---

## 17. 総括管理側監査（§14・§16）への対応（2026-10-17、版12、実装チャット）

### 17.1 R-1・R-2の結果の保全（§14.3 D1、§16.5の2・3）

**経緯**：総括管理側の§14.3（D1）は、R-2を実行する前に、R-1の結果を専用のファイル名で保全し、R-2も別名で保存するよう求めていた。実装チャットは、R-2の実行前にこの指摘を読んでおらず、§13.2のコマンド（`tee ../.tmp/log.txt`）をそのまま案内した。その結果、R-2の実行で`.tmp/log.txt`が上書きされ、R-1のファイルそのものは失われた。

**R-1の復元と照合**：実装チャットは、R-1の受領時（§12）に、`.tmp/log.txt`の全文をセッション内で読んでいた。その読取り内容からファイルを書き戻し、SHA-256を計算したところ、総括管理側が§14.2に記録したR-1原本のhash（`5f73f8c4cd405b11634d1708706d9f655b65b07d7e79b1329132457c3ddbd3d5`）と**完全に一致した**。表から作り直したJSONではなく、hashの一致により、原本とbyte単位で同一であることを確認したファイルである。

| ファイル（本handoffディレクトリ） | SHA-256 | 由来 | 状態 |
| --- | --- | --- | --- |
| `stage5_s5_19_0_r1_video_scale_result.json` | `5f73f8c4cd405b11634d1708706d9f655b65b07d7e79b1329132457c3ddbd3d5` | セッションの読取り内容から書き戻し。§14.2の記録hashと一致 | 読取り専用 |
| `stage5_s5_19_0_r2_runtime_record_result.json` | `59720c03d462f8cab227597a3e8c9db50f77822eb0b3dd1e142c47441e212905` | 現在の`.tmp/log.txt`を複製。§16.2の記録hashと一致 | 読取り専用 |

どちらも、既存の同名ファイルがないことを確かめてから、上書きしない方法で作成した。来歴の制約として、**R-1のファイルは実機から直接保存したものではなく、hashの一致によって同一性を確認したもの**であることを記録しておく。

**今後の保存手順**：R-1・R-2の`.sh`の使い方の説明を、`.tmp/log.txt`へのteeから、「runごとに新しい専用ファイルへ、noclobberで書き、SHA-256を表示する」形に改めた（`.py`は変更していないので、記録済みのsource hashはそのまま有効）。R-3は、runごとの専用ディレクトリのJSONLへ保存する（計画書§9.1）。

### 17.2 R-2の解釈の訂正（§16.2、§14.5のD3）

§14B.5に訂正をまとめた。要点は次のとおり。

- 拡張binaryについて確認できたのは、**install済みのbinaryとrepository内のbuild成果物がbyte一致する**ことまで。現在のソースからbuildされた来歴は未確認。
- GPU容量の旧値との差の理由は断定しない。R-2の値を基準とする。
- checkpointについて確認したのは、signatureに引数が存在することだけ。
- `exit=0`はユーザーの報告による。`status=ok`は収集と実装済みの照合の成功であり、版の互換性やcheckpointが使えることの自動合格ではない。

調査管理書§9.17の同じ記述も、v1.48で訂正した。

### 17.3 R-2スクリプトのgit判定（§14.4のD2）

推奨された補強（`returncode`が0・1以外の場合をunknownとする、HEADを取得できない場合をneeds_reviewとする）は、**R-2スクリプトには適用しない**。R-2は実行済みで、スクリプトを変えると、記録されたsource hash（`9ac45904…`）と一致しなくなるためである。R-2の結果では、3つのrepositoryのHEADがすべて取得でき、照合も正常だったので、この補強がなくても結果の解釈は変わらない。補強はR-3のharnessに最初から入れる（計画書§4.2）。

### 17.4 R-3計画の改訂（§16.3・§16.4）

計画書を版2へ改訂した。版1からの変更点は計画書§15に記録した。

| 指摘 | 計画書での対応 |
| --- | --- |
| E1 | 容量の判定を、予備を含む**観測最大のpeak reserved**と、測定境界のdeviceのfree・totalから求めた`margin_effective`で行う。`total − reserved`は「allocator上の差」と明記。10%は運用上の事前余裕で、安全の保証ではない（§8） |
| E2 | 1回分の測定の順序（train、zero_grad(set_to_none)、参照の削除、同期、境界の記録、reset、入力の転送、処理、同期、記録）を固定。resetは入力の転送より前。`baseline_init`と`baseline_opt`を分け、予備のpeak・OOMも保存。LはK=2の2動画で、2本目のforward時に勾配bufferが残る保守的な条件で測る（§6.1・§7.2） |
| E3 | seed表（backbone・新規module・入力・Gの非0 fixture）、backbone・新規moduleの`state_dict`のhash、同じmodelのインスタンスで初期stateを読み戻して比べる方法、Gの非0 fixtureの分布を固定。主計測（zero-initから開始し、予備のstepで更新後）とGを分けた（§5.2・§7.3） |
| E4 | G-negの再現条件（closureでコピーしないリストを参照し、公式の`decoder.forward`で書き換える）を明示。`CheckpointError`も検出成功に含め、それ以外の例外はharnessの失敗、差も例外もなければinconclusiveとした。比較器の感度は、既知の摂動を使うG-sensで別に確かめる。G-negは独立したプロセスで、明示flag付きで実行（§7.3） |
| E5 | G-noiseをC0・P1・P2のそれぞれで測り、全体・parameterごと・ほぼ0の参照に対して判定。key・shape・`None`と0の区別・有限性・参照normが0の場合の分岐を定義。G-ckptではlogitsも照合。P1・P2のzero-init時のparityを先に確認（§7.3・§7.4） |
| E6 | C2・位置1・位置2を「初回スクリーニングの代表」と位置付け、上限の証明ではないと明記。P1にも区間A＋Bを最初から含め、24条件とした。C0の全経路checkpointはC2の区間Aと別の定義と明記。24条件の結果から、全9条件の成立・不成立を結論しない（§6） |
| 追加の明確化 | K0と勾配検査を先に行い、異常・inconclusiveなら主計測を保留（§7.1）。予備中のOOM、子プロセスの異常終了（`missing_output`）、全体のstatusと終了コードの対応を定義。全体の`ok`が「全条件がmemory上成立」を意味しないことを明記（§9.3）。勾配はCPUへ退避（§7.3） |
| §16.5の4・5 | 合成点群が再現するのは規模と主要tensorのshapeまでと明記。L以外のMとΣの組合せ、Lのwindowの配分は構成値と明記。「重みにmemoryが一切依存しない」「forwardがどの環境でも決定的」という断定を避けた。時間の見積りは作業予算で、27 run全体の見積りではvalidation・保存・I/O・起動・再実行を別にすると明記（§5.3・§11・§12） |

### 17.5 K-1〜K-5

管理側の推奨（§16.4）の条件は、計画書版2にすべて反映した（計画書§13）。**採用の判断はユーザーが行う**ので、Policyへは反映していない。採用が決まれば、Policyと管理書に記録する。

### 17.6 文書の番号と参照（§16.5の1）

- 実装チャットのR-2結果の節を§14Bへ改番した（§14B冒頭の注記）。総括管理側の§14は番号を変えていない。
- 調査管理書（§9.17の「報告書§14.2・§14.4」）と計画書の参照を§14Bへ改めた。§16の本文（総括管理側の記述）は、そのまま残した。
- §12.3に、§14.6で求められた留保（validationの行の意味、checkpoint後の値が全体のpeakでないこと、線形外挿の性質）を追記した。
- 依頼書を版2.2とし、冒頭の案内をR-2・R-3まで同期した。

### 17.7 静的確認

R-1・R-2の`.sh`は`bash -n`が通った。R-1・R-2の`.py`は変更しておらず、SHA-256はそれぞれ記録値（`7480dc08…`、`9ac45904…`）と一致する。harnessは未実装で、R-3は未実行である。


---

## 18. K-1〜K-5の採用（2026-10-17、版13、実装チャット）

ユーザーが、§16.4の管理側の推奨どおり、K-1〜K-5を採用した（「管理側の追記に記述された推奨案を採用します」）。

| ID | 採用内容 | 計画書（版2）の反映先 |
| --- | --- | --- |
| K-1 | 安全余裕は総メモリの10%（約3.135 GiB）。運用上の事前余裕で、安全の保証ではない。判定は、予備を含む観測最大のpeak reservedと、device側の使用分を引いた`margin_effective`で行う | §8 |
| K-2 | C2・位置1・位置2を、初回スクリーニングの代表とする。位置1にも区間A＋Bを含める。全9条件の成立・不成立の結論には使わない | §6 |
| K-3 | 意図的に誤らせる対照（G-neg）を含める。再現条件、`CheckpointError`も検出に含めること、inconclusiveの扱いを明示し、比較器の感度は既知の摂動（G-sens）で別に確かめる | §7.3 |
| K-4 | harnessを`Stage5/checks/dummy/`に置く。手動実行の計測とし、一括のdummy testに登録しない。明示flagがなければ起動しない | §4.1 |
| K-5 | 許容差とK0の範囲を、初回の判定基準として事前に固定する。揺らぎの超過はinconclusiveとし、K0はsanity checkとする。基準の変更は、計画の別版として理由を付けて再判断する | §6.2・§7.4 |

記録先は、Policy §1（R-3の項）、計画書のメタ情報と§13、調査管理書§9.20（M-075）。計画の内容（条件・手順・基準）は版2から変えていない。次は、計画版2の再監査である。harnessの実装は、再監査で計画が確認されてから行う。


---

## 19. 総括管理側：R-3計画版2の再監査（2026-10-17）

### 19.1 対象・結論

対象：計画書版2、報告§17〜18、PolicyのK-1〜K-5採用記録、R-1／R-2保存JSON。文書の静的照合と保存JSONのSHA-256確認のみを実施した。harnessは未実装で、import・合成検証・GPU計測は実施していない。

**結論：主要な修正とユーザー採用を確認した。以下F1〜F3を計画へ補正する条件で、計測専用harnessの実装へ進んでよい。** 採用済みK-1〜K-5を取り消すものでも、許容差を緩めるものでもない。ここで示す補正を反映するためのユーザー再承認は不要。GPU実行は従来どおりharness実装後の監査を待つ。

### 19.2 解消・反映を確認した事項

| 項目 | 確認結果 |
| --- | --- |
| E1／K-1 | 予備を含む最大peak reserved、device free/total、non-allocator使用分を分け、margin_effectiveと総容量10%を使用する。境界サンプリングであり保証ではないと明記された |
| E2 | train・zero_grad・参照解放・同期・reset・入力転送・更新の順序、初期／optimizer生成後baseline、予備peak／OOMが定義された。最大LはK=2の2動画groupとなった |
| E3 | seedとケース番号、CPU初期stateからの復帰・hash照合、G専用非zero fixtureが固定された |
| E4・E5 | arch別noise、logits・loss・勾配の比較、key／shape／None／有限性／ゼロnormの分岐、P1/P2 zero-init parity、負例のclosure・期待例外が追加された。ただしF1〜F3の内部整合を補正する |
| E6／K-2 | P1-A＋Bが追加され、8通り×3規模の24条件。C0全経路とC2区間Aを区別し、全9構成の上限保証とはしない |
| K-4・K-5 | 手動GPU計測・通常dummy一括実行への非登録・起動flag、事前の許容差、noise超過時のinconclusive、K0のsanity checkという位置付けを確認した |
| 文書・保存 | 報告のR-2結果は§14Bに分離され、runtime／binaryの解釈も訂正された。R-3はrun専用directoryへ保存し、log.txtを上書きしない |

【保存物の直接照合】R-1専用JSONのhashは`5f73f8c4cd405b11634d1708706d9f655b65b07d7e79b1329132457c3ddbd3d5`、R-2専用JSONは`59720c03d462f8cab227597a3e8c9db50f77822eb0b3dd1e142c47441e212905`で、過去の管理監査記録と一致する。R-1はセッション読取り内容からの復元という来歴を残しつつ、記録された原本とのbyte同一性を確認できた。前回の原本未確認という留保は、この同一性確認により解消する。

### 19.3 計画へ補正する3点

**F1（中）：G-sens(a)が許容境界上にあり、正常な比較器を不合格にし得る。**

計画§7.3は1つのparameter勾配を`(1+1e-3)`倍し、parameter相対L2基準`≤1e-3`（§7.4）で必ず不一致を期待している。非zeroの参照なら理論的な差はちょうど1e-3で、許容される境界である。丸め次第で合否が変わり、参照勾配0なら摂動も0となる。

補正：許容差は変更せず、**参照norm≥1e-12のparameterを固定順で選び、(1+1e-2)倍**など許容差より明確に大きい摂動とする。該当parameterなしはfixtureのinconclusiveとして扱う。全体雑音(b)も全体参照norm>0を前提とし、固定seedの雑音を規定の相対L2=1e-4へ正規化する。摂動後の実際の差をCPU比較精度で確認してから、比較器がrejectするかを検査する。これは検出器の入力修正で、採用済みK-5の許容差変更ではない。

**F2（中）：G-negの判定が§7.3と§7.4で一致しない。**

§7.3は「勾配またはlogitsが§7.4の基準を超えれば成功」、§7.4は「全体勾配差≥1e-3、またはlogits差>1e-5、またはCheckpointError」としている。通常比較の全体基準1e-5超〜1e-3未満やparameterだけの不一致で、解釈が分かれる。

補正：**G-neg固有の明示基準（全体相対L2≥1e-3／logits最大絶対差>1e-5／意図した再計算不一致のCheckpointError）を両節で統一する**。その他の通常比較だけの不一致は併記し、負例検出成功とは混同しない。例外判定は、正常な対照が先に通っており、負例のrecomputeで発生したことを確認する。無関係なCheckpointErrorを一律成功扱いしない。期待する値差・例外を確認できなければ負例fixtureのinconclusiveとする。

**F3（中）：G-sens／G-neg不成立時の主計測への移行規則が欠けている。**

計画§7.1の停止列挙はG-parity・G-noise・G-ckptだけであり、G-sens・G-negを含まない。一方、§9.3では両者の未通過をneeds_reviewとしているため、最終的には保留でも24条件を先に実行する解釈が残る。

補正：**K0とG-parity／G-noise／G-ckpt／G-sens／G-negの全ゲートが通過した場合だけ主計測へ進む**。感度不足・負例inconclusiveはneeds_review、無関係な例外・非有限値・子プロセス異常はerrorとし、大規模計測前に停止する。停止により未実行の主計測は`not_run`として明示し、起動したのにJSONがない`missing_output`とは区別する。

### 19.4 harness監査で確認する実装上の要点

以下は採用済み方針の実装時の確認事項であり、新たなユーザー判断を求めない。

- 次の測定前に、前回のGPU入力・label参照も解放する。Lの2動画の入力を同時にGPUへ置くか逐次転送するかを明示し、1本目のbackward後にgraph／stateを解放しつつparameterのgrad bufferを保持する。計測範囲と一時的な二重保持を混同しない。
- `non_allocator_used`の「想定を大きく超える」はまだ数値化されていない。harness実行前に判定方法を固定するか、自動の他プロセス認定をせず観測値を管理レビューへ回す。差分値の異常や測定誤差を、黙って大きな正の安全余裕へ変換しない。
- 同一checkpoint比較で新規module初期stateのhashが一致することも検査する。対応しないarch間の全新規state hashに一致を要求しない。
- zero-initの通常fixtureとG非zero fixtureを混ぜない。Gの各比較前のgrad初期化・state復帰と、期待した経路のgraph接続を確認する。
- JSONLの各行と子プロセス終了codeの整合、条件ID・予定行数、途中で壊れたJSON、error優先の全体判定、既存ファイルへの非上書きを実装監査で確認する。

### 19.5 次の作業

実装チャットでF1〜F3を計画へ反映し、その補正を記録したうえで、計画に記載された3ファイルのharness実装へ進んでよい。実装完了後、コードと計画の整合を監査してからR-3を実行する。本番package・学習経路を変更する承認ではない。

今回変更したのは本報告書のメタ情報と§19のみ。計画書・Policy・harnessは編集していない。


---

## 20. 再監査（§19）への対応：F1〜F3の補正（2026-10-17、版14、実装チャット）

R-3計画書を版3へ補正した（変更は計画書§15の版3の行）。許容差（K-5）・採用済みのK-1〜K-5は変えていない。

| 指摘 | 計画書（版3）での補正 |
| --- | --- |
| F1：G-sens(a)が許容の境界上 | (a)は、`named_parameters()`の固定順で最初に現れる`‖g_ref‖ ≥ 1e-12`のparameterを選び、`(1 + 1e-2)`倍する（parameterごとの基準1e-3より明確に大きい）。(b)は、新しいseed `S_sens = 20261020`のgauss雑音を、全体の相対L2が1e-4になるよう正規化して加える（全体の基準1e-5より明確に大きい）。比較器にかける前に、CPUのfloat64で実際の差がそれぞれ`[5e-3, 2e-2]`・`[5e-5, 2e-4]`に入ることを確かめる。該当parameterがない、参照normが0、事前確認で範囲外、のいずれかならfixtureはinconclusive（比較器の不合格とは区別）（§5.2・§7.3） |
| F2：G-negの判定が2節で不一致 | G-neg固有の検出基準を、§7.3と§7.4で同一の文言にした：全体の相対L2差 ≥ 1e-3、logitsの最大絶対差 > 1e-5、意図した再計算の不一致による`CheckpointError`（G-negのbackward中、区間Bの再計算の段階で捕捉したもの）のいずれか。通常の比較の基準だけを超えた場合は検出成功とせず、値を併記してinconclusiveとする。それ以外の`CheckpointError`や例外はharnessの`error`。同じarch・区間の正常な対照（G-ckpt）が先に一致していることを前提とし、そうでなければG-negは`not_run`（§7.3・§7.4） |
| F3：G-sens・G-neg不成立時の主計測への移行 | K0・G-parity・G-noise・G-ckpt・G-sens・G-negの**全ゲートを通過した場合だけ**主計測へ進む。通過しなければ主計測は実行せず、24条件を`not_run`（理由`gate_failed`と、通過しなかったゲート名）として明示する。`missing_output`（起動したのに行が出ない）とは区別する。不一致・inconclusive・感度不足・K0の範囲外は`needs_review`、無関係な例外・非有限値・子プロセスの異常終了・JSON行の破損や欠落は`error`（`error`を優先）（§7.1・§9.3） |

**§19.4（harness監査での確認事項）について**：計画書に§7.3.1として、実装で守ることを書き込んだ（前回の入力・labelの参照の解放、Lの2動画は1本ずつ逐次に転送、新規moduleの初期stateのhash照合は同じ比較の中だけ、zero-initと非0 fixtureの分離、JSONLの行・終了コード・条件IDの照合）。`non_allocator_used`は、§19.4が示した選択肢のうち「自動の他プロセス認定をせず、観測値を管理レビューへ回す」を採り、数値の閾値による自動判定を計画から外した（§8・§9.3）。

次は、計画書§4.1の3ファイルの実装である（§19.5）。実装後、コードと計画の整合の監査を受けてから、R-3を実行する。


---

## 21. R-3計測専用harnessの実装（2026-10-17、版15、実装チャット）

§19.5の結論に従い、計画書（版3）§4.1の3ファイルを実装した。`stage5/`パッケージ、学習・推論・評価のコードは変更していない。学習の経路からharnessをimportする箇所もない。

### 21.1 ファイル

| ファイル | 行数 | SHA-256（先頭16桁） | 役割 |
| --- | ---: | --- | --- |
| `Stage5/checks/dummy/s5_19_r3_harness_modules.py` | 654 | `2cdca0ba3b8b4caa` | backboneの構築と構成時の検査（I-9）、adapter（I-1）、tokenizer・C2 token block・fusion（Policy §5）、1動画の処理（I-6・I-7）、比較器と摂動（計画§7.3・§7.4） |
| `Stage5/checks/dummy/check_dummy_s5_19_r3_video_memory.py` | 700 | `d7f86a877ead24b2` | 1プロセス1条件の実行。mode：`preflight`・`k0`・`grad`・`negative`・`main`・`not-run`・`gate`・`summarize` |
| `Stage5/checks/dummy/check_dummy_s5_19_r3_video_memory.sh` | 145 | `60641963b7de1711` | 全体の順序、ゲート、run専用ディレクトリへの保存、要約 |

### 21.2 計画との対応

| 計画書 | 実装 |
| --- | --- |
| §4.1 手動実行 | `.sh`は`CONFIRM_R3=1`がなければ起動しない。`train_stage5.sh`・R-2と同じ環境変数を設定する |
| §4.2 backbone・構成時の検査 | `build_backbone`：`torch.manual_seed(S_backbone)`の直後に、S5-18と同じ設定で`build_stage5_model`を呼ぶ。`check_construction`：BatchNormなし、非0のdropoutなし、GroupNormはすべて`Stage5GroupNorm`でgroup数8、decoderの各段が単一のFP、float32 |
| §4.2 adapter | `PointNeXtAdapter`（`nn.Module`ではない）。`decode_from`は特徴リストをコピーし、公式の`decoder.forward`と同じ順序で`decoder.decoder[i][0]`を呼ぶ。C0は公式の`BaseSeg.forward`を使う（I-1）。`N_w<768`はcustom opの前に停止 |
| §4.2 context | `Tokenizer`（mean+max、exists maskはshapeから）、`C2TokenBlock`（`nn.MultiheadAttention` 4 head、post-norm、FFN 32→128→32）、`Fusion`（Conv1d(k=1)、最終層を0初期化、out-of-placeの残差）。新規moduleは`torch.random.fork_rng`の中で`S_ctx`から作り、backboneの乱数状態に影響させない |
| §4.2 checkpoint | `checkpoint(..., use_reentrant=False)`だけを使う。区間Aの入力（座標・特徴）は勾配を要求しないが、non-reentrant方式なので、区間内のparameterへ勾配が流れる（reentrant方式では流れない。`False`の明示が必須な理由の1つ） |
| §4.2 git | `returncode`が0・1以外とHEADの取得失敗を`unknown`として、preflightを`needs_review`にする（D2） |
| §5 入力・seed | `CASES`と`make_video`（`S_input + 番号`）。`S_GFIX`、`S_SENS` |
| §6.1 条件 | C0（none／full）、P1・P2（none／A／AB）。Lは2動画を1つの更新groupとして処理 |
| §6.2 K0 | `k0` mode。予備と計測のpeak allocatedの最大を2,410,486,784 Bと比べ、0.8〜1.25の範囲外なら`needs_review` |
| §7.1 順序・ゲート | preflight → K0 → grad（C0・P1・P2）→ ゲート → G-neg → ゲート → 主計測24条件 → 要約。ゲートを通過しなければ`not_run`の行を書く |
| §7.2 1回分の測定 | train → `zero_grad(set_to_none=True)` → `gc.collect` → 同期 → 境界 → peakのreset → 動画ごとの処理（入力はwindowごとに転送） → `finish_group`（`Z_G`で1回除算、clip 10、AdamW 1 step） → 同期 → peak・境界。予備のpeakも保存し、OOM時のpeakは`at_oom`として別に記録する |
| §7.3 G | `GradFixture`：1つのmodelのインスタンスで、毎回CPUの初期stateを読み戻し、hashを照合し、勾配を`None`に戻す。勾配はCPUへ退避。G-parity（zero-init、forwardのみ）、G-noise、G-ckpt、G-sens（(a)(b)と事前確認）、context経路の勾配接続の確認 |
| §7.3 G-neg | 区間Bの関数が、コピーしない特徴リストをclosureで参照し、公式の`decoder.forward`で書き換える。`CheckpointError`は、backward中で、かつ区間Bの関数の呼出し回数がwindow数を超えた（＝再計算が始まった）場合だけ検出成功とする |
| §7.4 比較器 | `compare_records`：keyとshape → `None`と0 → 有限性 → 参照normが0 → 数値基準。比較はCPUのfloat64 |
| §8 容量 | `peak_reserved_max`（予備・計測・OOM時の最大）、`margin_allocator`、`non_allocator_used`（境界での観測値をそのまま記録し、自動判定しない）、`margin_effective`、`m_safe_bytes`（総メモリの10%） |
| §9 出力 | `r3_runs/<UTC>/results.jsonl`（ディレクトリが既にあれば起動しない、noclobberで作成、終了後は読取り専用）。子プロセスの行数が予定と違えば`missing_output`の行を追加。要約は条件IDの過不足・重複、JSONの破損、backboneとsourceのhashの一致を照合し、`error`を優先して判定。stdoutにはJSON行だけを出す（それ以外の出力はstderrへ回す） |

### 21.3 静的確認と、実行前に確認してほしい点

- 3ファイルとも、構文検査（`py_compile`、`bash -n`）が通った。このworkspaceにはtorchがないので、importを伴う実行・合成データでの動作確認はしていない。
- 実装上の判断で、harnessの監査で確認してほしい点：
  - context moduleはsegmentorとは別の`nn.Module`として持ち、optimizerには両方のparameterを渡している（計測専用。本番のmodule所有（I-2）とは別）。
  - fusionは、context vectorを点数分にexpandしてから連結する素朴な実装である（Policy §5.5の「素朴なfusion」）。memoryの値はこの実装に対するものになる。
  - G-negの`CheckpointError`の判定は、区間Bの関数の呼出し回数で「再計算が始まったこと」を確かめている。
  - 勾配検査の比較は、`S_v`の勾配（`Z_v`で割る前）で行う。同じ比較の2回で尺度は同じである。

### 21.4 実行コマンド（harnessの監査後）

```bash
cd /mnt/data/3d_projects/models/Stage5
CONFIRM_R3=1 bash checks/dummy/check_dummy_s5_19_r3_video_memory.sh; echo "exit=$?"
```

結果は`.tmp/s5_19_0_codex_static_handoff_20261013/r3_runs/<UTC>/results.jsonl`に保存され、終了時にそのSHA-256が端末に表示される。共有するのは`results.jsonl`とhashだけで、端末のstderrは共有しない。計測中は、ほかのGPU処理を同時に走らせない。


---

## 22. R-3 harness実行前監査（2026-10-17、総括管理側、版16）

### 22.1 結論・対象・実施範囲

**現状ではR-3実行を保留する。** 前回F1〜F3の計画上の修正と、その主要実装は確認できた。ただし、終了コード・非有限値・負例例外・結果行の検査にG1〜G4の修正が必要である。採用済みK-1〜K-5や許容差の変更は求めない。修正後に再監査し、計測へ進む。

【文書確認】報告書§20〜21、計画書版3、PolicyのR-3許可・固定条件、管理書v1.51の§9.21〜9.22を照合した。【コード確認】新規3ファイル全文と、既存model factory・PointNeXt segmentor・decoder patch・OpenPoints encoder/decoderを照合した。以下の行番号は監査時のもの。

構文検査（Python 2ファイルの`py_compile`、shellの`bash -n`）は成功。GPU・importを伴う実行・合成動作試験・privateデータ読取りは行っていない。以下は静的に確認した分岐上の問題であり、実機で発生したエラーの報告ではない。

| 対象（`Stage5/checks/dummy/`） | SHA-256 |
| --- | --- |
| `s5_19_r3_harness_modules.py` | `2cdca0ba3b8b4caa407f336e15e943a6c4064eda663dac045dfa2ec6a423d57b` |
| `check_dummy_s5_19_r3_video_memory.py` | `d7f86a877ead24b2de15eff027390b8adc9bb7e41c9a4dd9132324f9f8fcf920` |
| `check_dummy_s5_19_r3_video_memory.sh` | `60641963b7de17117ad4bbd16e224b52f52d8d762cc80d078647d1e31ad520ec` |

§21.1のhash先頭値と一致した。以降、Python計測本体を「計測.py」、部品を「modules.py」、shellを「起動.sh」と略す。

### 22.2 実行前に修正する事項

**G1（高）：予定行数を出した子プロセスの異常終了を見落とす。**

根拠：起動.sh:69〜81は、行数が違うときだけ終了コードを結果へ書き、行数が一致すれば`rc`はstderr表示だけで失われる。計測.py:617〜631のgateは対象IDのstatusだけを見るため、JSON出力後に子プロセスが異常終了しても、行が`ok`なら次へ進める。最終summaryもその終了コードを参照できない。さらに、`missing_output`等の追加エラー行があっても、対象ゲートIDが全部`ok`ならgate自体は止まらない。

修正：子プロセスごとの終了コードと出力ID・行数・statusの対応を機械的に保存・検査する。正常0、計画上のneeds_review=3、error=2と出力内容の整合を確認し、signalや想定外コード、行との矛盾をerrorにする。mainの観測OOMは現在の契約どおり0を許容する。記録用の行を追加するなら予定schema・行数・summaryも合わせる。ゲートは、前段の構造異常・子プロセス異常・errorを検知したら後続を止める。最終summaryのerror優先も維持する。

確認例：全予定`ok`行を出してからexit 2／signal相当のコード、予定行に余分な行を加えたケース、正常needs_review=3、観測OOM=0。前2例で大規模計測へ進まないこと。

**G2（高）：非有限値がerrorにならず、G-negで検出成功にもなり得る。**

根拠：modules.py:538以降の比較器は非有限を`mismatch`理由として返す。計測.py:479〜505はこれを`needs_review`へ落とす。G-neg（565〜577）は非有限理由を優先確認せず、logits差がInfなら`>1e-5`により`status=ok`にできる。NaNや非有限勾配だけの場合もerrorではなくinconclusiveになり得る。計画§7.1・§9.2の「非有限はerror」と一致しない。通常計測の`finish_group`による勾配norm検査はあるが、Gはこの関数を通らない。

修正：全G経路でloss・logits・勾配の非有限を、通常不一致・noise判定・感度判定・負例の数値基準より先に`error/non_finite`へ分類する。JSONでnullへ置換する処理は出力整形に限り、異常分類の代わりにしない。有限な参照norm=0と有限な比較勾配から導出される相対差Infは、入力tensorが非有限である場合と区別する。

確認例：参照側／比較側のNaN・Infをloss、logits、勾配へ個別に入れ、G-noise／G-ckpt／G-negがerrorになること。有限値だけの通常不一致、感度用摂動、参照norm=0の分岐も維持する。

**G3（中）：G-negの呼出し回数だけでは、例外発生元を区間Bに限定できない。**

根拠：計測.py:554〜561は動画全体のbackwardで捕捉した`CheckpointError`を、`neg_calls > windows`だけで成功とする。modules.py:400のカウンタは累積であり、区間Bの再計算が一度始まった後は条件が成立し続ける。以後の区間Aなどで発生した無関係な`CheckpointError`も成功扱いされ得る。「区間Bで再計算が始まった」ことと「捕捉した例外がその意図的な不一致に由来する」ことは別である。

修正：正常対照の通過に加え、例外が意図した負例checkpoint frameに由来することを識別する仕組みを設ける。checkpointの整合検査がwrapped関数の外側で例外を出す場合も含めて扱うこと。確実に識別できない例外を成功へ昇格させずerrorとし、必要なら負例fixtureの設計を補正して計画へ記録する。単に「最後に呼ばれた区間」や累積回数だけへ置き換えない。

確認例：意図した区間Bの不一致は検出成功、Bを一度再計算した後に別区間から発生させたCheckpointErrorはerror。実際のfixtureが例外ではなく有限な値差で検出された場合は既定の数値基準でよい。

**G4（中）：JSONとして読めても不正な結果行を検査しきれていない。**

根拠：計測.py:598〜607はJSONの構文だけを検査する。`null`／配列などの行は後段の`.get()`で例外になり、固定errorのsummaryを出せない。634〜670のsummaryは、予定main IDのstatusが欠落または未知の文字列でもerror/reviewに数えず、IDが揃えば`ok`にできる。hashが欠落した行も集合から除くため、一致確認から抜ける。gateもrun_id・必要metadataを検証しない。

修正：読み込んだ値がobjectであること、ID別に許されるstatus、必要なcheck/version/run_id、成功した計測行のsource/backbone等の必須項目を検証する。not_run・setup中のerror/OOMなどは状態別schemaで扱い、存在し得ないhashを要求しない。破損・未知status・欠落・同一run内の不整合は固定errorとしてsummaryに残し、gateも停止させる。JSON非標準のNaN/Infinityも受け入れない。

確認例：`null`、配列、status欠落・未知status、成功行のhash欠落、別run_id、途中の破損JSON。全て、未捕捉例外またはsummary=okではなく明示的errorになること。

### 22.3 確認できた実装・§21.3への回答

- F1：parameterの1%摂動、全体相対L2=1e-4の固定seed雑音、CPU float64による実摂動量の範囲確認を実装済み。許容差は変更されていない。
- F2：G-negの数値条件は統一されている。例外帰属の保証だけはG3の補正が必要。
- F3：K0と全GゲートのID列挙、主計測24条件のnot_runは実装済み。異常結果をgateへ確実に伝える部分はG1・G4が必要。
- adapterのdecoderリストコピー、4 FP段の順序、P2のSA4取得とdecoderへの復帰は既存コードと整合。checkpointの`use_reentrant=False`明示、CPU初期stateの復元/hash、Gの非0 fixtureと通常zero-initの分離を確認した。
- contextをsegmentorとは別moduleとしてoptimizerへ両方渡す構成は、計測専用として許容する。本番I-2の所有関係の確定には使わない。
- expand＋連結の素朴なfusionは計画の計測対象として許容する。測定結果はこの実装に対する値であり、最適化版や全9 architectureの保証にはならない。
- `S_v`の勾配比較は、比較対の入力・重み・尺度が同じなので許容する。実際の更新ではgroupの`Z_G`除算、clip、AdamWを行っている。これはGで更新後parameterまで一致検証したという意味ではない。
- Lの動画を順次処理し各動画でbackwardしてから次へ進むこと、warmupを含む最大peakとOOM時peakの記録、allocator/device側の容量記録を確認した。
- 手動CONFIRM_R3、専用新規出力directory、非上書き、終了後hash表示を確認した。

時間は3回分の配列として保存され、中央値自体はまだ算出していない。後続報告で計画どおり中央値とcheckpointなし比を算出すること。`non_allocator_used`は自動の他プロセス認定には使っていないが、負値など異常な観測から余裕が増えた場合は、その判定boolを採用根拠にせず管理レビューで扱う。

### 22.4 次の作業

G1〜G4をharnessへ反映し、報告書へ対応・確認結果、計画／管理書へ必要な仕様同期を記録する。非GPUの異常系確認を実機で行えるようにし、G3を含むGPU依存部分の確認方法も明示して再監査へ戻す。既定の許容差を緩める必要はない。今回の変更は本報告書のメタ情報と§22のみであり、harnessや計画の実装修正は行っていない。


---

## 23. harness実行前監査（§22）への対応：G1〜G4（2026-10-17、版17、実装チャット）

harnessを修正し、計画書を版4へ更新した（計画書§15の版4の行）。採用済みのK-1〜K-5と許容差は変えていない。

### 23.1 修正後のファイル

| ファイル（`Stage5/checks/dummy/`） | 行数 | SHA-256 |
| --- | ---: | --- |
| `s5_19_r3_harness_modules.py` | 670 | `bdff7f725d8c2fa8187305cb84b4c00b3f0398c8e1554347d1ebb495acb2ea18` |
| `check_dummy_s5_19_r3_video_memory.py` | 1007 | `54894dbda54e329aa87af73c25a9ee50eba561d1cb61af20e91d92e19d882c43` |
| `check_dummy_s5_19_r3_video_memory.sh` | 162 | `a2cdfbd3cf7aa25c44a2c0b331219209e5b2b5aab5761272df42fdf366dc776b` |

静的確認：`py_compile`（Python 2ファイル）と`bash -n`（shell）が通った。importを伴う実行はしていない（workspaceにtorchがない）。行番号は版17の時点。

### 23.2 指摘ごとの対応

| 指摘 | 対応 | 主な箇所 |
| --- | --- | --- |
| G1：子プロセスの異常終了の見落とし | `.sh`の`run_child`は、子プロセスごとに予定ID・書いた行の範囲・終了コードを`invocations.jsonl`へ記録する。結果の行は書き足さない（`missing_output`の行は廃止）。`validate_run`が、行のIDと数が予定どおりか、終了コードが0・2・3のいずれか（signalなどは`unexpected_exit_code`）か、終了コードが行のstatusと整合するか（errorを含めば2、needs_reviewなら3、ok・oom・not_runは0）、どのinvocationにも属さない行がないかを検査する。ゲートは、この検査に1つでも問題があれば`structure_error`で停止する（後続へ進まない）。要約も同じ検査を通し、`error`を優先する | 計測.py `validate_run`（707〜）、`gate_failures`（770〜）、`summarize_run`（788〜）。起動.shの`run_child` |
| G2：非有限値 | `record_non_finite`で、loss・logits・勾配の非有限を検出する。`GradFixture.run_once`がすべての実行の直後に検査し、非有限なら`R3Error("non_finite")`を出す。これはG-noise・G-ckpt・G-sens（参照）・G-negのどの比較よりも前で、該当する行はすべて`error/non_finite`になる。G-parityのlogitsも、比較の前に有限性を検査する。G-negの数値基準には、有限な値だけを使う。参照normが0で比較側が有限な場合の相対差∞は、通常の不一致として残る | modules.py `record_non_finite`（537〜）。計測.py `run_once`（453〜）、`mode_grad`、`mode_negative` |
| G3：G-negの例外の帰属 | fixtureを変更し、**区間Bだけをcheckpointする**（区間Aはcheckpointしない、ckpt `"B"`、G-negとその対照にだけ使う）。graphの中のcheckpoint frameは区間Bだけになるので、backward中の`CheckpointError`は区間Bに由来する。さらに、同じプロセスで、同じfixture・区間Bだけの**正しい**checkpointがcheckpointなしと一致することを先に確かめ、一致しなければ何も結論しない（`needs_review`）。例外は、backward中かつ区間Bの再計算が始まっている（呼出し回数＞window数）場合だけ検出成功とし、それ以外は`checkpoint_error_not_attributable`の`error`とする | modules.py `VideoRunner`（`allowed`、371）。計測.py `mode_negative`（561〜） |
| G4：不正な結果行 | `read_lines`は、NaN・Infinityを拒否する厳密なJSONの読取りを行う。`validate_record`は、objectであること、既知のID、IDの種類ごとに許されたstatus、check・harness_version・run_idの一致、source hash（9ファイル、64桁）、計測が成功・OOM・needs_reviewの行のbackbone hash、preflight成功行のdevice総量、K0・主計測の成功・OOM行の`peak_reserved_max`を検査する。`not_run`や準備中のerrorの行には、存在し得ないhashを要求しない。run内でsource・backbone hashが一致しない場合も不正とする。ゲートも同じ検査を通る | 計測.py `read_lines`・`validate_record`（672〜）・`validate_run` |

### 23.3 §22.3の付記への対応

- 主計測の各行に、計測3回の時間の中央値（total・forward・backward・step）を加えた。要約には、各条件の時間の中央値の、同じcase・archのcheckpointなしに対する比（`time_total_median_ratio_vs_none`）を加えた。
- `non_allocator_used`が負の場合は`non_allocator_used_negative: true`とし、`margin_effective_ge_m_safe`を`null`にする。判定の根拠に使わず、管理レビューに回す（計測.py 366〜）。

### 23.4 実機での確認方法（§22.4）

1. **CPUの自己検査**（GPUを使わない。`CONFIRM_R3`は不要。一時ディレクトリだけに書く）：

   ```bash
   cd /mnt/data/3d_projects/models/Stage5
   R3_SELFTEST=1 bash checks/dummy/check_dummy_s5_19_r3_video_memory.sh; echo "exit=$?"
   ```

   §22.2の確認例（G1：okの行で終了コード2・137、余分な行、needs_review＝3、観測OOM＝0／G4：`null`、配列、status欠落、未知のstatus、成功行のhash欠落、別run_id、壊れたJSON、NaNのliteral／G2：loss・logits・勾配のNaN・Inf、有限な不一致、参照normが0）をそれぞれ1行の`pass`／`FAIL`で出す。すべて`pass`で終了コード0。出力は集計値ではなく合否だけなので、そのまま共有できる。

2. **GPUに依存するG3**は自己検査では確かめられない。R-3の実行時に、`neg:P2:AB`の行で、fixtureが`region_B_only_checkpoint`であること、同じプロセスの正しい対照（`control`）が一致していること、検出の基準（数値1・2、または例外3とその段階・区間Bの呼出し回数）を確認する。

3. 再監査と自己検査の後に、R-3を実行する（§21.4のコマンド。結果ディレクトリには`results.jsonl`と`invocations.jsonl`の2つが作られ、両方のSHA-256が表示される）。


---

## 24. G1〜G4対応後の再監査（2026-10-17 JST、総括管理側、版18）

### 24.1 判定・確認範囲

**GPU計測は引き続き保留。残るH1・H2を修正し、停止経路を含むCPU自己検査の結果を確認してから実行へ進む。** K-1〜K-5や許容差の変更は不要。

【文書確認】§23、計画書版4、管理書v1.52の対応記録を照合。【コード確認】harness 3ファイルの変更後の処理、特に非有限値検査・B-only fixture・invocation照合・schema・自己検査を読んだ。3ファイルのSHA-256は§23.1の全文と一致した。Python 2ファイルの`py_compile`、shellの`bash -n`は成功。workspaceの制約に従い、importを伴う自己検査・GPU実行はしていない。以下は静的監査結果であり実機再現結果ではない。

### 24.2 前回指摘への判定

| 前回 | 判定 |
| --- | --- |
| G1 | invocationへの終了コード保存、予定ID・行範囲・statusとの照合、構造異常でのgate停止を確認。以前の「予定行を出した後の異常終了の見落とし」は解消する構造になった |
| G2 | `GradFixture.run_once`が比較前にloss/logits/勾配を検査し、G-parityもlogitsの有限性を確認する。非有限の通常不一致／負例成功への誤分類を修正済み。CPU自己検査の実行結果は未確認 |
| G3 | 負例と同一プロセスの正常対照をB-onlyへ限定する案を受け入れる。区間Aにはcheckpointを使わず、正常B-only対照が一致した後に負例へ進むため、以前の別区間への例外誤帰属を除ける。主計測24条件と通常G-ckptのA/ABは維持。G-negの実際の検出成功は実機の小規模gateで確認する |
| G4 | object・status・来歴・hash等の検査とsummaryのerror優先を確認。ただし、実際の生成行と検証規則の不一致がH1・H2として残る |

### 24.3 実行前の修正事項

**H1（中）：grad／negのnot_run行が、自分自身のschema検査でerrorになる。**

根拠：`check_dummy_s5_19_r3_video_memory.py:625〜629`の`mode_not_run`は全IDへ`base_record(record_id)`の既定check=`s5_19_0_r3`を使用する。一方、同:640・685〜686ではgrad／negに` s5_19_0_r3_grad`（先頭空白なし）を要求する。このため、preflight保留で全後続をnot_runにする場合や、正常対照不成立でG-negをnot_runにする場合に、計画どおりのneeds_reviewがschema errorへ変わる。

修正：ID種別に応じたcheckでnot_runを生成するか、not_run専用契約を明示して生成側・検証側を一致させる。許容checkを全行で無条件に緩めない。

自己検査には、手製の正常行だけでなく**実際のnot_run生成処理**を通すケースを加える。preflight needs_review→全後続not_run、G-ckpt不一致→G-negとmain not_runの2経路で、構造異常なし・最終needs_review/exit 3になること。先行する本当のerrorがある場合はerror/exit 2を維持する。現行自己検査はneeds_review単体を検査するが、その後に生成されるnot_run一式まで検査していない。

**H2（中）：setup中の観測OOMを、未取得hashの欠落で構造errorへ変える。**

根拠：同:280以降の`measure_condition`は`build_models`が戻った後に`backbone_state_sha256`をrecordへ格納する。GPUへのmodel転送中にOOMが起きると、`status=oom`・`oom_at.measurement=setup`で返せてもhashは未格納である。同:695〜699は全OOM行にbackbone hashを要求するため、この正当な観測結果をerrorにする。§22で求めた状態別schemaと一致しない。

修正：setup／モデル構築完了後を区別する。CPU初期stateのhashをGPU転送前にrecordへ確定させる設計、またはsetup中のOOMに限り未取得項目を許容する明示的schemaとする。warmup／timedでhashが消えた異常まで許容しない。device総量・peak等も、取得済み／未取得を段階別に扱う。

自己検査にsetup OOM（hash未取得）とwarmup OOM（hash取得済み）を追加する。mainの正当なOOMは観測として受け入れ、warmup成功／OOM行の不正なhash欠落はerrorにする。K0 OOMではmainへ進めないことも確認する。

### 24.4 補足・文書同期

次の点はH1・H2と合わせて整える。

- 管理書v1.52の冒頭状態欄に、実装済みの説明と「harnessは未実装」「R-1スクリプトの構文検査以外のテスト・実行・実測なし」が併存する。R-2完了・harness構文検査済み・CPU自己検査未実行・R-3未実行という現状に統一する。
- shell冒頭はplan v3・共有results.jsonlのみという旧説明が残る。版4と、results／invocations両ファイルを共有する説明へ同期する。G-negのIDは依然`neg:P2:AB`だが実際はB-only fixtureなので、IDを互換性のため維持するならその意味を明記する（AB一致そのものは通常G-ckptで確認する）。
- `finish`はsummaryをresults.jsonl末尾へ追加する。完成後のファイルをそのまま再度`summarize`へ渡すと、summary行が未知ID／invocation外としてerrorになる。再検証を対応対象とするならsummaryを別ファイルへ分離するか、末尾summaryを検証して計測行から分離する。現状の一回限りの集計として使うなら、その制約を明記する。
- schema検査はstatusが配列／objectのとき集合のmembershipで例外になり得る。現在はsummaryの外側で固定errorへ落ち、誤ったokにはならないが、先に文字列型を検査すると理由を失わず記録できる。hashも64文字だけでなく16進文字列を確認するのが望ましい。
- 時間の中央値と比は、途中OOMで計測回数が3未満でも算出され得る。完走3回の代表値と区別し、OOM条件の部分計測を通常の速度比較へ混ぜない。

### 24.5 次の手順

H1・H2と必要な文書同期を反映し、自己検査へ停止・setup OOM経路を加える。実機で§23.4のCPU自己検査を実施して結果を記録し、再確認する。ここでの構文検査成功を自己検査合格とは扱わない。その後にR-3実行を判断する。今回の編集は本報告書のメタ情報と§24のみで、harness本体は変更していない。


---

## 25. 再監査（§24）への対応：H1・H2と§24.4（2026-10-17、版19、実装チャット）

計画書を版5へ更新した（計画書§15の版5の行）。K-1〜K-5と許容差は変えていない。

### 25.1 修正後のファイル

| ファイル（`Stage5/checks/dummy/`） | 行数 | SHA-256 | 変更 |
| --- | ---: | --- | --- |
| `s5_19_r3_harness_modules.py` | 670 | `bdff7f725d8c2fa8187305cb84b4c00b3f0398c8e1554347d1ebb495acb2ea18` | なし（§23.1と同一） |
| `check_dummy_s5_19_r3_video_memory.py` | 1111 | `961629ff9ff40c309d97107b1ba9af4caf519c314e1ad445bc75adc580f61088` | H1・H2・§24.4・自己検査 |
| `check_dummy_s5_19_r3_video_memory.sh` | 168 | `7aea2086dcc9c3dc392a38cf58ff88aba38b0d274abea6b5137b25c5025945df` | 冒頭の説明、要約の別ファイル化 |

静的確認：`py_compile`と`bash -n`が通った。自己検査はimportを伴うので、このworkspaceでは実行していない。**構文検査の成功は、自己検査の合格を意味しない**（§24.5）。行番号は版19の時点。

なお、今回の作業の開始時に、harnessとR-1・R-2スクリプトのファイル変更の通知があった。SHA-256を確かめたところ、harnessの3ファイルは§23.1の値、R-1・R-2の`.py`は記録値（`7480dc08…`、`9ac45904…`）と一致しており、内容は変わっていなかった。

### 25.2 指摘ごとの対応

| 指摘 | 対応 | 主な箇所（計測.py） |
| --- | --- | --- |
| H1：grad・negの`not_run`行が自分のschema検査で`error`になる | `not_run_records`が、IDの種類に応じたcheck（grad・negは`s5_19_0_r3_grad`、それ以外は`s5_19_0_r3`）で行を作る。検証側の許容checkは緩めていない。未知のIDが渡されたら`error`。自己検査に、**実際の生成処理**を通す停止経路を加えた：preflightの`needs_review`→後続すべて`not_run`、P2のG-ckptの`needs_review`→G-negと主計測の`not_run`（どちらも構造上の不正なし・`needs_review`・終了コード3）、先行する本当の`error`がある場合（`error`・終了コード2） | `not_run_records`（639〜）、`later_ids`（645〜）、`mode_selftest`（891〜） |
| H2：setup中のOOMで、未取得のhashのため`error`になる | `build_models_cpu`でmodelをCPU上に構築し、backbone・新規moduleのhashを確定してrecordへ入れてから、`move_models`でGPUへ転送する。GPUへの転送以降のOOMには、必ずhashがある。段階のlabelを`device_init`（B0の記録前）→`setup`→`warmup`→`timedN`と分け、schemaは、`device_init`のOOMだけ計測値を要求せず、`setup`以降のOOMにはbackbone hash・device総量・`peak_reserved_max`を要求する。成功行やwarmupのOOMでのhash欠落は`error`のまま。自己検査に、setupのOOM（受け入れ）、device_initのOOM（受け入れ）、warmupのOOMでのhash欠落（`error`）、成功行のhash欠落（`error`）、K0のOOM（主計測へ進まない）を加えた | `build_models_cpu`（213〜）、`measure_condition`（299〜）、`validate_record`（698〜） |

### 25.3 §24.4への対応

| 項目 | 対応 |
| --- | --- |
| 管理書の冒頭状態の不整合 | v1.53で状態欄を書き直し、「R-1・R-2完了、harnessは構文検査済み、CPU自己検査は未実行、R-3は未実行」に統一した |
| shell冒頭の旧説明 | plan版4以降の説明へ更新した。共有するのは`results.jsonl`・`invocations.jsonl`・`summary.json`の3ファイル。G-negのID`neg:P2:AB`は互換のために残すこと、fixtureは区間Bだけのcheckpointであり、A＋Bの一致そのものは通常のG-ckpt（`grad:P2:ckpt:AB`）で確かめることを明記した |
| 要約が`results.jsonl`の末尾に入る | 要約を別ファイル`summary.json`へ書くようにした（noclobber）。`results.jsonl`は、いつでも`summarize`で再検証できる |
| statusが配列・objectのときの例外 | statusが文字列であることを先に検査し、`status_not_a_string`として理由を残す。hashは64桁の16進文字列であることを確かめる（`_is_sha256`、744〜）。自己検査にstatusが配列のケースと、16進でないhashのケースを加えた |
| 途中OOMの時間 | 時間の中央値は、計測3回を完走した`ok`の行だけで求める（385）。要約の「checkpointなしに対する比」も、両方が`ok`の行だけで求める |

### 25.4 実機での確認（次の手順）

```bash
cd /mnt/data/3d_projects/models/Stage5
R3_SELFTEST=1 bash checks/dummy/check_dummy_s5_19_r3_video_memory.sh; echo "exit=$?"
```

GPUを使わず、一時ディレクトリだけに書く。各ケースを`{"id": "selftest:<名前>", "result": "pass" | "FAIL"}`の1行で出し、すべて`pass`なら終了コード0。出力は合否だけなので、そのまま共有できる。結果を受けて再確認し、その後にR-3の実行を判断する。


---

## 26. 実機でのCPU自己検査の結果（2026-10-17、版20、実装チャット）

### 26.1 受領

| 項目 | 内容 |
| --- | --- |
| 実行 | ユーザーが実機で実行した：`R3_SELFTEST=1 bash checks/dummy/check_dummy_s5_19_r3_video_memory.sh; echo "exit=$?"` |
| 結果 | **全33ケース`pass`、`exit=0`** |
| 実行したファイル | 自己検査の出力にはスクリプトのhashが含まれない。受領時にworkspace（実機と同じファイル）のSHA-256を確かめ、§25.1の3ファイルの値（`bdff7f72…`、`961629ff…`、`7aea2086…`）と一致することを確認した |
| 保存 | 貼り付けられた出力を、`stage5_s5_19_0_r3_selftest_result_transcript.txt`（SHA-256 `7ab420b9f1af49e4b34af1a6b015377d7125fde84ec99f09bd262d95fcacf477`、読取り専用）として保存した。**実機で直接保存したファイルではなく、チャットへの貼付けからの転記**であることを、ファイル冒頭に明記した |

### 26.2 ケースの内訳

| 区分 | ケース数 | 確かめたこと |
| --- | ---: | --- |
| 正常 | 2 | 完全なrunがゲート通過・要約`ok`。`later_ids`が予定のIDと一致 |
| G1 | 5 | `ok`の行で終了コード2・137、余分な行は`structure_error`・`error`。`needs_review`と終了コード3は整合。主計測の観測OOMと終了コード0は受け入れ |
| H1 | 3 | 実際の`not_run`生成処理を通した2つの停止経路で、構造上の不正なし・`needs_review`・終了コード3。先行する本当の`error`は`error`・終了コード2 |
| H2 | 5 | setup・device_initのOOMは受け入れ、warmupのOOMや成功行でのhash欠落は`error`、K0のOOMは主計測へ進まない |
| G4 | 10 | `null`、配列、status欠落・配列・未知、hash欠落・16進でない、別run_id、壊れたJSON、NaNのliteralが、すべて`structure_error`・`error`（未捕捉の例外なし） |
| G2 | 8 | loss・logits・勾配のNaN・Infを非有限として検出。有限な不一致、参照normが0の有限な比較は、通常の不一致のまま |

### 26.3 この結果が意味すること・意味しないこと

- 意味すること：harnessの結果管理（invocationの照合、ゲート、要約、行のschema、停止経路の`not_run`）と、非有限値の分類が、計画（版5）どおりにCPUで動くこと。
- 意味しないこと：GPU上の計測（backboneのforward・backward、checkpoint、memoryの値）が正しく動くこと。**G3（G-negの例外の帰属）、G-parity・G-noise・G-ckpt・G-sensの実際の判定、K0の範囲は、R-3の実行時に初めて確かめられる**。K0とGが通らなければ、主計測は実行されず`not_run`になる（計画§7.1）。

### 26.4 次の手順

総括管理側の確認の後、R-3を実行する。

```bash
cd /mnt/data/3d_projects/models/Stage5
CONFIRM_R3=1 bash checks/dummy/check_dummy_s5_19_r3_video_memory.sh; echo "exit=$?"
```

- GPUを占有して約1〜1.5時間。実行中は、ほかのGPU処理を走らせない。
- 結果は`.tmp/s5_19_0_codex_static_handoff_20261013/r3_runs/<UTC>/`の`results.jsonl`・`invocations.jsonl`・`summary.json`の3ファイルに保存され、終了時にそれぞれのSHA-256が表示される。共有するのは3ファイルとhash、`exit=`の値で、端末のstderrは共有しない。


---

## 27. CPU自己検査受け入れ・GPU計測実行前監査（2026-10-17 JST、総括管理側、版21）

### 27.1 判定

**H1・H2の修正とCPU自己検査を受け入れ、計画版5に基づくR-3 GPU計測への着手を承認する。** 今回確認した範囲で実行を阻む指摘は残っていない。ユーザーの既存の限定許可内で、§26.4の起動コマンドへ進んでよい。

これは計測への着手承認であり、GPU動作の合格、checkpointの採用、全9 architectureの成立、R-4・本番実装・学習の承認ではない。GPUで初めて確認するK0・G-parity／noise／ckpt／sens／negが全て通過した場合だけ、主計測24条件を実行する。

### 27.2 監査対象と証拠

【文書確認】報告書§25〜26、計画書版5、管理書v1.54の現行状態とCPU自己検査記録を照合した。【コード確認】harnessのCPU構築とGPU転送、状態別OOM schema、not_run生成とgate、自己検査の停止経路、summary別ファイル化、完走条件での時間集計を確認した。

| 確認物 | 結果 |
| --- | --- |
| `s5_19_r3_harness_modules.py` | SHA-256 `bdff7f725d8c2fa8187305cb84b4c00b3f0398c8e1554347d1ebb495acb2ea18` |
| `check_dummy_s5_19_r3_video_memory.py` | SHA-256 `961629ff9ff40c309d97107b1ba9af4caf519c314e1ad445bc75adc580f61088` |
| `check_dummy_s5_19_r3_video_memory.sh` | SHA-256 `7aea2086dcc9c3dc392a38cf58ff88aba38b0d274abea6b5137b25c5025945df` |
| CPU結果転記 `stage5_s5_19_0_r3_selftest_result_transcript.txt` | SHA-256 `7ab420b9f1af49e4b34af1a6b015377d7125fde84ec99f09bd262d95fcacf477`。33件・ID重複なし・全件pass・末尾exit=0を確認 |
| 構文検査 | Python 2ファイルの`py_compile`とshellの`bash -n`は今回も成功 |

hashは全て§25.1・§26.1と一致した。CPU結果は実機で直接保存されたログではなく、ユーザーが貼り付けた出力の転記である。自己検査出力自体に実行コードhashは含まれないため、実行時コードとの対応はユーザーの実施報告と受領時hash照合による。この来歴の限定を維持して受け入れる。今回こちらで行ったのは構文検査・保存済み転記の読取り／件数確認であり、CPU自己検査の再実行やGPU実行ではない。

### 27.3 修正の受け入れ根拠

- **H1解消**：`not_run_records`がID種別に応じたcheckを生成し、許容checkを緩めずに検証規則と一致させた。自己検査は実際の生成処理を使用し、preflight保留・G-ckpt保留からの停止経路をneeds_review/3、本当の先行errorをerror/2として確認している。
- **H2解消**：CPU構築でbackbone・新規moduleのhashを確定し、recordへ保存してからGPUへ転送する。GPU転送中のOOMでもhashが残る。device_init前とsetup以降のschemaを分け、warmup／成功行のhash欠落は引き続きerror。CPU自己検査のsetup／device_init OOM、欠落検出、K0停止の5ケースを確認した。これらは模擬行による結果管理の試験であり、実際のGPU OOM発生・復旧の試験ではない。
- **G1・G4**：invocationの終了コード・行範囲・予定ID照合、error優先、非object／不正status／hash／run_id／JSONの検査を維持。対応ケースは全件pass。
- **G2**：非有限値検出の8ケースはpass。CPU自己検査は検出関数と比較器の確認であり、GPUの実際の勾配が有限であることの証明ではない。実行経路では前回確認した比較前の検査を維持している。
- **G3**：B-onlyの負例と同一プロセスの正常対照を維持。実際の検出成立はGPUの小規模G検査で確認する。検出できなければinconclusiveとして止まり、基準を緩めて進めない。
- **補足修正**：summaryを別ファイルへ分離、statusの型とhashの16進形式を検査、3回完走したok条件だけで中央値・速度比を算出するよう修正済み。

### 27.4 実行と受領条件

§26.4のコマンドで実行する。CPU自己検査は合格済みなので、コード変更がなければ追加の再実行は要求しない。

```bash
cd /mnt/data/3d_projects/models/Stage5
CONFIRM_R3=1 bash checks/dummy/check_dummy_s5_19_r3_video_memory.sh; echo "exit=$?"
```

- 実行中は他のGPU処理を同時に走らせない。
- gateのneeds_review/errorはそのまま保存して報告する。許容差の変更・gate回避・本番学習への移行は行わない。
- 主計測でのOOMは条件ごとの観測結果であり、summary=okでも全条件がメモリに収まったとは解釈しない。
- 実行後は`results.jsonl`・`invocations.jsonl`・`summary.json`の3ファイル、各SHA-256、終了コードを共有する。stderrは共有対象に含めない。
- 受領後、K0と各Gの結果、24条件の完走／OOM、warmupを含むpeak、device側の余裕、完走条件の時間を監査してI-7の判断材料にする。

今回の編集は本報告書のメタ情報と§27のみ。計画・管理書・harnessは変更していない。


---

## 28. R-3 1回目の実行結果（run `20261017T085413Z`、2026-10-17、版22、実装チャット）

### 28.1 受領と照合

| 項目 | 内容 |
| --- | --- |
| 実行 | ユーザーが実機で実行（`CONFIRM_R3=1`）。報告された終了コードは`exit=3`（needs_review） |
| 保存先 | `.tmp/s5_19_0_codex_static_handoff_20261013/r3_runs/20261017T085413Z/`（3ファイルとも読取り専用） |
| SHA-256 | `results.jsonl` `cff96d1fc7e68e3e0b1f7f8afbb26838568a9b5699820ff4dca7c271fbb2ad94`、`invocations.jsonl` `1801b2edbe9aea7ac8cae4ed5326036732377d07e0d2ca753e26374f1b99739e`、`summary.json` `8a82033634410a9beedb94eced67a453bae0f6eb8e7d26f28b47621a572456a3`。ユーザーの報告と、workspaceのファイルの値が一致した |
| 構造 | 予定の41 IDがすべて1回ずつある。`reasons`（構造上の不正）は空、`error`の行は0、未知のstatusは0。7つのinvocationの終了コードは、それぞれの行のstatusと整合する（gradの3つが3、not_runの2つが0、preflight・K0が0） |
| 要約 | `status: needs_review`（終了コード3）。OOMは0件（主計測は実行されていない） |

### 28.2 結果【既存実測：R-3 1回目】

| ID | 結果 | 主な値 |
| --- | --- | --- |
| preflight | ok | 3つのrepositoryとも監査時のcommit・コードと一致。総メモリ33,665,581,056 B |
| K0 | **ok** | peak allocatedの最大2,403,754,496 B（S5-18の実測2,410,486,784 Bとの比**0.997**、範囲0.8〜1.25の内側）。peak reservedの最大4,179,623,936 B。`non_allocator_used` 1,078,919,168 B。時間の中央値：forward 1.873 s、backward 0.024 s、step 0.001 s |
| G-parity（C0・P1・P2） | **3つともmatch** | logitsの最大絶対差は**0.0**（staged adapterと既存の`segmentor.forward`がbitwiseに一致。P1・P2のzero-init fusionもidentity） |
| G-noise（C0・P1・P2） | **3つともmismatch** | checkpointなしを2回行った勾配の全体相対L2差が**4.94e-5（C0）、5.50e-5（P1）、5.24e-5（P2）**で、基準1e-5を超えた。lossの相対差・logitsの差は**0.0**。parameterごとの最大相対差は2.4e-4〜2.8e-4（基準1e-3の内側）。P1・P2のcontext経路の勾配は接続されている |
| G-ckpt（C0：full、P1：A・AB、P2：A・AB） | **5つともinconclusive**（G-noiseが基準を超えたため、計画§7.4どおり） | 全体相対差5.02e-5〜5.63e-5（同じarchのG-noiseとほぼ同じ大きさ）。lossの相対差・logitsの差は0.0。parameterごとの最大相対差2.3e-4〜3.5e-4 |
| G-sens（C0・P1・P2） | **3つともdetected** | (a) 1つのparameterを1%：parameterごとの基準で検出。(b) 全体相対1e-4の雑音：全体の基準で検出。事前確認の値も範囲内 |
| G-neg | not_run | 理由：正常な対照（`grad:P2:ckpt:AB`）が通過していない |
| 主計測24条件 | not_run | 理由：ゲート（G-noise・G-ckpt・G-neg）が通過していない |

### 28.3 解釈【既存実測と理論導出を区別】

- **forwardは決定的、backwardだけが揺らぐ**【既存実測】：同じ入力・同じ初期stateで、lossとlogitsはbitwiseに一致し、勾配だけが全体で約5e-5ずれた。計画§3で予想していた、grouping・interpolationのbackwardのfloat `atomicAdd`による加算順の揺らぎと矛盾しない【理論導出】。parameterごとに見ると、揺らぎが最も大きいのは入力に近いencoderの層（`encoder.0`・`encoder.1`のconv）で、そこでも2.5e-4〜3.5e-4程度である。
- **checkpointあり／なしの差は、揺らぎと同じ大きさ**【既存実測】：G-ckptの全体相対差（5.0e-5〜5.6e-5）は、同じarchのG-noise（4.9e-5〜5.5e-5）とほぼ同じ大きさで、logitsとlossは完全に一致している。これは「checkpointによる再計算の誤りがあるとしても、揺らぎより小さい」ことと矛盾しないが、**計画の基準のもとでは「一致」とは判定できない**（inconclusive）。この観測を、基準を変えて事後に合格へ読み替えることはしない（計画§7.4、K-5）。
- **事前に固定した全体の基準1e-5は、このruntimeの揺らぎの下限より小さかった**：1e-5では、正しいcheckpointと誤ったcheckpointを区別できない。比較器自体の感度は十分ある（G-sensで1e-4の全体雑音と1%の摂動を検出）。
- **K0**：harnessの測り方は、S5-18の学習時の測定とpeak allocatedでほぼ一致した（比0.997）。一方、peak reservedはpeak allocatedの約1.74倍であった。主計測の容量の判定はreservedで行う（計画§8）ので、この比は判定に効く可能性がある。ただし、1 windowでの観測を、多windowの動画へそのまま当てはめない。
- **時間**：K0の1回分では、forward（約1.87 s）がほとんどを占め、backwardは約0.02 sだった。FPS（最遠点sampling）が入力点数×代表点数の逐次処理である【コード確認：`sampling_gpu.cu`】ことと矛盾しないが、内訳は測っていない。

> **版25の補正（総括管理側§30 J3）**：上の§28.3の表現を、次のように観測の範囲へ限定する。(1)「runtimeの揺らぎの下限より小さかった」は、**今回の各archで1組だけ行った反復比較で観測した差より小さかった**、と読み替える。(2)「forwardは決定的」は、今回の固定入力・初期stateでの比較でloss・logitsの差が0だったという観測に限る。(3) checkpointの差が揺らぎと同じ程度でも、誤りの寄与が揺らぎ以下とは言えない。1回目の時点では、版5の基準で判定不能である。(4) `atomicAdd`は原因の候補で、切り分けた実験はしていない。(5) K0の比0.997はsanity checkが成り立ったということで、計測方法全体の検証の完了ではない。

### 28.4 判断が必要な事項（K-5の再判断）

計画§7.4とK-5の採用条件により、基準を変える場合は「計画の別版として理由を付けて再判断し、新しい実行で判定する」必要がある。選択肢を挙げる（未採用）。

| 案 | 内容 | 利点 | 留意点 |
| --- | --- | --- | --- |
| **L-1（推奨）：揺らぎを基準にした判定へ変更（計画版6）** | G-noiseを、checkpointなしを3回行い、3組の差の最大を「揺らぎの大きさ」とする。G-ckptは、(i) 全体相対差 ≤ 2×揺らぎ、かつ (ii) 全体相対差 ≤ 2e-4（絶対の上限）、かつ (iii) parameterごとの差 ≤ 1e-3（変更なし）、(iv) loss・logitsの基準（変更なし）を満たせば一致とする。揺らぎ自体が1e-4を超えたらinconclusive。G-sens(b)の摂動を1e-3へ上げ、上限2e-4より明確に大きくする。G-negの基準（≥1e-3等）は変えない | checkpointの目的（再計算の誤りの検出）に必要な識別力を保てる。G-negの基準（1e-3）は上限の5倍で、誤った再計算は区別できる。custom opを変えずに済む | 揺らぎの大きさは今回の観測を見て知ったので、上限（2e-4）の選び方は今回の値に影響されている。新しい実行で判定し、今回の結果を合格とは読み替えない |
| L-2：全体の基準をやめ、parameterごとの基準（1e-3）だけにする | 今回の観測では、parameterごとの差はすべて基準内 | 変更が小さい | 全体の小さな誤り（多数のparameterにわたる小さなずれ）を見逃しやすい。今回の結果に合わせた変更に見えやすい |
| L-3：backwardを決定的にして、1e-5を保つ | — | 基準を変えない | custom op（OpenPoints）の変更が必要で、許可範囲（本体を変更しない）の外。採らない |

**推奨はL-1**。どの案を採っても、harnessの修正→監査→R-3の再実行が必要で、今回のrunの結果は「needs_review（基準のもとでは判定不能）」として残す。K0・G-parity・G-sensの結果は、今回のrunの記録として有効である。


---

## 29. L-1の採用と計画版6（2026-10-17、版23、実装チャット）

### 29.1 決定

ユーザーが、§28.4の案のうち**L-1（揺らぎを基準にした判定）**を採用した（「L-1を採用し、文書を更新してください。管理チャット側で再確認した後に実装に着手しましょう。」）。K-5（許容差）の再判断にあたるので、計画書を版6とし、Policy §1のR-3の項に記録した。**harnessの修正には、総括管理側の再確認の後に着手する。**

### 29.2 版6の判定規則（計画書§7.3・§7.4）

| 項目 | 版5 | 版6 |
| --- | --- | --- |
| G-noise | checkpointなし2回、1組 | checkpointなし**3回**（r0・r1・r2）、3組（r0–r1、r0–r2、r1–r2） |
| 揺らぎの大きさ | — | `noise_total`＝3組の全体相対L2差の最大（r0–r1・r0–r2はr0のnorm、r1–r2はr1のnormで割る） |
| G-noiseの判定不能 | 全体の差 > 1e-5 | `noise_total > 1e-4`、または3組のいずれかでloss・logits・parameterごと（1e-3）・照合の手順1〜4を満たさない |
| G-ckptの全体の基準 | 固定値1e-5 | 閾値`T = min(2e-4, max(1e-5, 2 × noise_total))`（archごと） |
| G-ckptのその他の基準 | loss ≤ 1e-6、logits ≤ 1e-5、parameterごと ≤ 1e-3、照合の手順1〜4 | **変更なし** |
| G-sens (a) | 1つのparameterを1% | **変更なし** |
| G-sens (b) | 全体相対1e-4の雑音、全体の基準1e-5で検出 | 全体相対**1e-3**の雑音（事前確認の範囲`[5e-4, 2e-3]`）、そのarchの閾値Tで検出 |
| G-neg | 全体 ≥ 1e-3、logits > 1e-5、意図した`CheckpointError` | **変更なし** |
| K0・主計測・容量の判定 | — | **変更なし** |

**数値の意味**：
- 1回目の観測では、揺らぎは約5e-5だった。同じ程度なら、`2 × noise_total` ≈ 1e-4がそのままTになる。
- Tの上限2e-4は、誤った再計算で想定する差（G-negの基準1e-3）の1/5にあたる。
- Tの下限1e-5は、backwardが決定的な環境でも版5より厳しくしないためのものである。
- 揺らぎが1e-4を超えるようなら、正しい場合と誤った場合の差が詰まりすぎるため、判定不能として止まる。

### 29.3 限界と、1回目の結果の扱い

- 倍率2と上限2e-4は、1回目で観測した揺らぎの大きさを見た後に決めた。**1回目（run `20261017T085413Z`）の結果を、版6の基準で合格とは読み替えない。**1回目はneeds_reviewのまま残し、版6の判定は、修正したharnessによる新しい実行で行う。
- 1回目で確かめられたこと（K0の比0.997、G-parityのbitwise一致、G-sensの検出、forwardの決定性）は、その実行の記録として有効である。
- 誤った再計算が実際に1e-3以上の差を生むかは、新しい実行のG-negで確かめる。G-negが検出に失敗すれば（inconclusive）、主計測へは進まない。

### 29.4 今後の手順

1. 総括管理側が、版6の規則（§29.2）を再確認する。
2. harnessを版6へ修正する。G-noiseの3回化、閾値Tの計算と記録（`noise_pairs`、`noise_total`、`ckpt_total_threshold`）、G-sens(b)の1e-3化。CPU自己検査には、閾値の計算（下限・上限・倍率）と判定不能の条件のケースを追加する。
3. harnessの監査 → 実機でのCPU自己検査 → R-3の再実行（新しいrunディレクトリ）。


---

## 30. 初回R-3結果・L-1計画版6の監査（2026-10-17 JST、総括管理側、版24）

### 30.1 判定

**ユーザーが採用したL-1の方針は妥当であり、下記の補足を計画書へ同期して、計測専用harnessの改修へ進んでよい。** 追加のユーザー判断を要求するものではない。今回の承認は改修への着手であり、現行コードでのGPU再実行承認ではない。改修後のコード監査とCPU自己検査を経て、新しいrunで判定する。

### 30.2 初回runの確認

【保存結果確認】`r3_runs/20261017T085413Z/`のresults・invocations・summaryを読んだ。3ファイルのSHA-256は§28.1と全文一致。41 IDに重複はなく、ok 8件、needs_review 8件、not_run 25件（G-neg 1＋主計測24）。7 invocationの行範囲・予定ID・終了コードは各結果行と整合。source hashのmapは全行同一で、現行harness 3ファイルも§25.1のhashを維持している。

| arch | G-noise全体相対L2 | G-ckpt全体相対L2 |
| --- | ---: | ---: |
| C0 | 4.93586e-5 | full: 5.07184e-5 |
| P1 | 5.50176e-5 | A: 5.39081e-5、AB: 5.63220e-5 |
| P2 | 5.24200e-5 | A: 5.02397e-5、AB: 5.23047e-5 |

全G-noiseとG-ckptのloss・logits差は0。通常比較で超過した理由は全体勾配の`grad_total`のみ。旧基準1e-5ではG-noise不成立→G-ckpt inconclusive→G-neg／main停止という動作が正しい。初回結果の扱いはneeds_reviewを維持する。

【コード確認】pointnet2_batchのgrouping・interpolation・gatherのbackwardに`atomicAdd`があることを確認した。ただし、今回の差の原因をその演算に切り分けた実験ではない。新たなGPU実行・実データ読取りは行っていない。

### 30.3 実装前に補う契約

**J1：G-negの正常なB-only対照にも、P2の新しいTを適用する。**

現行`check_dummy_s5_19_r3_video_memory.py`の`mode_negative`は、同一プロセスの正常B-only対照を`compare_records(ref, control)`で判定する。この比較器の全体閾値は旧固定1e-5である。通常G-ckptだけをTへ変更すると、正常なB-only対照で同じ揺らぎ問題が再発し得る。計画§7.3の「一致」の意味と§29.4の改修範囲に明記する。

採る契約：**同じ新runの、通過済みP2 G-noiseから求めたTを正常B-only対照へ引き継ぐ**。run_id、P2のarch／fixture初期state hash、source hash、noise行の一意性・通過状態を照合し、引き継いだnoise_total・T・参照IDをG-neg行にも記録する。値が欠落・不整合なら停止し、旧固定値や上限へ黙って置き換えない。別runや初回runのnoiseからTを作らない。

G-negの**異常を検出する基準**（全体差≥1e-3等）は変更しない。正常対照の一致判定と、意図した負例の検出判定を分ける。計画§7.3の表に残る「通常の比較の基準（全体1e-5）」も、版6のTへ同期する。

**J2：G-noiseの判定と、G-sens(b)の検出理由を明示する。**

- noiseの3組は全て同じCPU初期stateに復帰して取得し、各組の値を保存する。noise_totalはその最大とする。旧固定1e-5を超えたという理由だけでG-noiseを失敗させない。構造・有限性・loss・logits・parameterごとの条件は維持し、全体はnoise上限1e-4で判定する。
- noise条件不成立時はそのarchのTを有効な合格閾値として使わず、G-ckptをinconclusiveにする。非有限は引き続きerrorを優先する。
- G-sens(b)は**全体勾配の基準で検出したこと**を要求する。1e-3の雑音はparameter単位でも不一致を起こし得るため、「比較結果が何らかの理由でmismatch」だけを合格条件にしない。現行コードの`grad_total`理由を要求する性質を維持する。
- CPU自己検査にはnoise=0、下限切替付近、noise=1e-4ちょうど／超過、全体差=Tちょうど／超過、parameterのみの失敗、非有限・None・zero normの既存条件、G-neg正常対照へのT引継ぎ／欠落／不整合を含める。比較に使ったTを各行へ保存する。

`T = min(2e-4, max(1e-5, 2×noise_total))`の下限は、noise=0で厳密な勾配一致を要求することを避け、旧基準より厳しくしない補足として受け入れる。noise上限とT上限の両方を維持する。

**J3：初回結果の解釈を観測範囲へ限定する。**

§28.3と計画§7.4の説明を次のように補正する。

- 「runtimeの揺らぎの下限より小さかった」ではなく、**今回の各archの1組の反復比較で観測した差より小さかった**とする。3回・3組に増やしても、3組は独立標本ではなく、最大値は統計的な上限や信頼区間ではない。
- 「forwardは決定的」は、今回の固定入力・初期state・比較でloss／logits差0だったという観測へ限定する。別入力・別実行までの決定性の証明とはしない。
- checkpoint差と反復差が同程度でも、誤りの寄与が揺らぎ以下であるとは上限を付けられない。現時点では旧基準で判定不能と記す。
- `atomicAdd`は原因候補であり、確定診断ではない。K0比0.997もsanity checkの成立であって計測方法全体の検証完了ではない。
- G-negの1e-3は検出条件であり、あらゆる再計算誤りが必ずこの差を生む根拠ではない。Tとの5倍の間隔は数値上の設計余裕である。G-negが例外で検出された場合、それはそのfixtureの例外検出確認であり、1e-3の数値差を実測したことにはならない。

L-1は実用的な事前規則として受け入れるが、旧1e-5〜新Tの差を許容する分だけ、全体の小さなずれに対する感度は下がる。この限界を残して新runで評価する。

### 30.4 次の作業

J1〜J3を計画・関連文書へ同期し、harnessを改修する。初回の3結果ファイルは変更しない。改修後はsource hashと計画版を明示し、コード監査→実機CPU自己検査→新runの順に進む。GPUの再検証でG-negまで通らなければ主計測へ進めず、結果に合わせてさらに閾値を自動調整しない。

今回編集したのは報告書のメタ情報と§30のみ。計画書・Policy・harnessは変更していない。


---

## 31. §30（J1〜J3）への対応とharnessの改修（2026-10-17、版25、実装チャット）

§30の承認に従い、計画を版7へ同期し、harnessを改修した。1回目のrun（`20261017T085413Z`）の3ファイルは変更していない（SHA-256は§28.1のまま）。

### 31.1 改修後のファイル

| ファイル（`Stage5/checks/dummy/`） | 行数 | SHA-256 |
| --- | ---: | --- |
| `s5_19_r3_harness_modules.py` | 688 | `be59710848eaf60a53779164ce9e8fcbb581dfbb0009f4027d9def4617351adb` |
| `check_dummy_s5_19_r3_video_memory.py` | 1262 | `51718c1bef79b2a64bfb9be03d31060e37724c050c6e23e3ddd8339cd095f8db` |
| `check_dummy_s5_19_r3_video_memory.sh` | 170 | `1b368b3ff12cfcac5bbeaece5f7323a942127f3bb8dcac08cbe5c8d717286792` |

`harness_version`を`"2"`に上げた（結果の行と要約に記録され、run内での一致が検査される）。静的確認：`py_compile`と`bash -n`が通った。自己検査とGPU計測はしていない。行番号は版25の時点。

### 31.2 L-1（計画版6）の実装

| 項目 | 実装 | 主な箇所 |
| --- | --- | --- |
| 閾値T | `ckpt_total_threshold(noise_total) = min(2e-4, max(1e-5, 2×noise_total))`。`noise_within_limit`は`0 ≤ noise_total ≤ 1e-4` | modules.py 560〜570、定数70〜80付近 |
| 比較器 | `compare_records(..., total_tol=...)`で全体の基準を引数にし、使った値を`grad_total_threshold_used`として返す。既定値は版5の1e-5のまま（G2の自己検査など、閾値を渡さない比較の意味は変えない） | modules.py 571〜 |
| G-noise | checkpointなしを3回（各回`run_once`で同じCPU初期stateへ戻す）。3組（r0–r1、r0–r2、r1–r2）を、全体の基準を1e-4にして比べる（構造・有限性・loss・logits・parameterごとの条件は従来どおり）。各組の値を`noise_pairs`に、最大を`noise_total`に、Tを`ckpt_total_threshold`に記録する。条件を満たさなければTは無効（`null`） | 計測.py `mode_grad`（493〜） |
| G-ckpt | r0とcheckpoint条件を、そのarchのTで比べる。使ったTを`ckpt_total_threshold_used`に記録する。Tが無効ならinconclusiveで、閾値は記録しない | 同上 |
| G-sens | (a)は`grad_param`、(b)は`grad_total`という**理由**での検出を求める。(b)の摂動は1e-3（事前確認の範囲`[5e-4, 2e-3]`）で、そのarchのTで判定する。Tが無効なら(b)は判定不能 | 同上 |

### 31.3 J1〜J3への対応

| 指摘 | 対応 |
| --- | --- |
| J1：G-negの正常な対照にP2のTを | `inherit_threshold`（計測.py 601〜）が、同じrunの`results.jsonl`から`grad:P2:noise`の行を読み、次をすべて確かめてからTを返す：行が1つだけ、status `ok`かつresult `match`、run_idが現在のrun、archがP2、fixtureの初期state hashが現在のプロセスの値、source hashが現在の値、`noise_total`と記録されたTが数値で、`noise_total`が上限内、記録されたTが規則どおり`noise_total`から求まる。どれかが合わなければ`R3Error`で`error`として停止し、固定値や上限に置き換えない。`mode_negative`は、正常なB-only対照をこのTで判定し、引き継いだ`inherited_from_id`・`inherited_noise_total`・`inherited_threshold`と、対照の比較結果を行に記録する。負例の検出基準（全体 ≥ 1e-3、logits > 1e-5、意図した`CheckpointError`）は変えていない。shellは、G-negに`--results`を渡す |
| J2：G-noiseとG-sens(b)の判定の明示 | §31.2のとおり。加えて、行のschemaで、通過したG-noiseの行には`noise_total`と`ckpt_total_threshold`、通過したG-ckptの行には`ckpt_total_threshold_used`、G-negの行（ok・needs_review）には`inherited_threshold`があることを要求する |
| J3：1回目の解釈の限定 | §28.3に補正を付記し、計画書§7.4の「版6での変更の理由と限界」を、観測の範囲に限った表現へ改めた |

### 31.4 CPU自己検査に追加したケース（計22件、合計55件の見込み）

| 区分 | ケース |
| --- | --- |
| J2：T（3件） | noise=0でT=下限1e-5。下限の切替付近（4e-6・5e-6でT=1e-5、6e-6でT=1.2e-5）。上限（noise=1e-4でT=2e-4、9e-5でT=1.8e-4） |
| J2：揺らぎの上限（2件） | noise=1e-4ちょうどは許容、それを1ulp超えると不可 |
| J2：Tちょうど・超過（2件） | 比較器自身が計算した差rに対し、閾値rなら一致、rの1ulp下なら`grad_total`だけの不一致（丸めに依存しない形で、境界を含む判定を確かめる） |
| J2：parameterだけの失敗（1件） | 全体の差はT以内で、1つのparameterだけが1%ずれる場合、理由が`grad_param`だけの不一致になる |
| J2：G-sens(b)（1件） | 1e-3の雑音が、Tの上限2e-4のもとで`grad_total`として検出される |
| J1：引継ぎ（10件） | 正しい行からTを引き継げること。行の欠落、重複、未通過、別run_id、fixtureのhashの違い、source hashの違い、値の欠落、`noise_total`が上限超え、記録されたTの不整合では、すべて停止すること |
| J1・J2：schema（3件） | 通過したG-noiseの行でTの欠落、通過したG-ckptの行で`ckpt_total_threshold_used`の欠落、G-negの行で`inherited_threshold`の欠落が、それぞれ`structure_error`・`error`になること |

既存の33件（G1・H1・H2・G4・G2）は、自己検査が作る行に版7の項目を加えたうえでそのまま残した。非有限値・`None`・参照normが0の扱いは、既存のG2のケースで引き続き確かめる。

> **補正（総括管理側§32.4を受けて）**：上の「`None`の扱いは既存のG2のケースで確かめる」は言い過ぎだった。既存のfixtureには両側が`None`の場合は含まれるが、片側だけ`None`で反対側が0という異常ケースは含まれない。この分岐（`none_zero_mismatch`）は静的に確認したもので、自己検査では確かめていない。自己検査の合格を、すべての構造上の異常の分岐を網羅した証拠とはしない。

### 31.5 次の手順

1. 総括管理側によるコード監査（§30.4）。
2. 実機でのCPU自己検査（`R3_SELFTEST=1 bash checks/dummy/check_dummy_s5_19_r3_video_memory.sh; echo "exit=$?"`）。全55件が`pass`であることを確かめる。
3. 新しいrunでR-3を再実行する（`CONFIRM_R3=1 ...`、新しい`r3_runs/<UTC>/`）。G-negまで通らなければ主計測へは進まず、閾値を自動では調整しない。


---

## 32. L-1 harness改修後のコード監査（2026-10-17 JST、総括管理側、版26）

### 32.1 判定

**計画版7に対する主要改修を確認し、実機CPU自己検査へ進むことを承認する。実行を阻む新たな指摘はない。** 今回は静的監査と構文検査であり、追加された自己検査の合格やGPU動作を確認したものではない。

実機で55件全件pass・exit=0を確認して記録し、監査対象コードに変更がなければ、新しいrunディレクトリでR-3を再実行してよい。再度のユーザー承認取得は不要。自己検査にFAIL・例外・件数不一致があればGPUへ進まず原因を確認する。

### 32.2 対象・検証

【コード確認】計測.pyの`mode_grad`・`inherit_threshold`・`mode_negative`・schema・CPU自己検査、modules.pyのT計算・比較器・摂動、shellのG-neg引数を照合した。【文書確認】§31と計画版7の§7.3〜7.4のJ1〜J3反映を確認した。

3ファイルのSHA-256は§31.1と全文一致：

| ファイル（`Stage5/checks/dummy/`） | SHA-256 |
| --- | --- |
| `s5_19_r3_harness_modules.py` | `be59710848eaf60a53779164ce9e8fcbb581dfbb0009f4027d9def4617351adb` |
| `check_dummy_s5_19_r3_video_memory.py` | `51718c1bef79b2a64bfb9be03d31060e37724c050c6e23e3ddd8339cd095f8db` |
| `check_dummy_s5_19_r3_video_memory.sh` | `1b368b3ff12cfcac5bbeaece5f7323a942127f3bb8dcac08cbe5c8d717286792` |

Python 2ファイルの`py_compile`、shellの`bash -n`は成功。初回runのresults・invocations・summaryのhashも§28.1と一致し、保全されている。今回CPU自己検査・GPU計測は実行していない。

### 32.3 改修の確認結果

- **G-noise**：checkpointなしを3回、それぞれ同じ初期stateへ復帰して実行する。r0–r1、r0–r2、r1–r2の比較で、全体基準はnoise上限1e-4とし、旧1e-5だけを理由に失敗させない。構造・非有限・loss/logits・parameter条件を維持する。3組の最大値と各組の結果を保存する。
- **G-ckpt**：有効なnoiseからarch別Tを算出し、r0との比較へ明示的に渡す。T不成立ならinconclusiveとなり、主計測gateを通過しない。使用したTを結果へ保存する。
- **G-sens**：(b)の摂動1e-3と事前確認範囲を実装し、単なるmismatchではなく`grad_total`理由を要求する。(a)は`grad_param`理由を要求する。T不成立時の(b)はinconclusive。
- **J1の引継ぎ**：同一runの一意なP2 noise行の通過状態・run_id・arch・fixture hash・source hash・noise上限・T計算の一致を検査する。正常B-only対照へそのTを渡し、欠落・不整合時はerrorになる。shellからresultsのパスを渡すことも確認した。
- **負例の判定**：正常対照の一致判定とは別に、負例の全体差≥1e-3／logits差／意図したCheckpointErrorの条件を維持している。Tを負例の検出閾値へ流用していない。
- **記録・来歴**：harness_versionは2。noise・ckpt・negの通過行に必要な閾値項目を要求する。初回runをversion 2の結果として再判定しない。
- **追加自己検査**：Tの下限・切替・上限、noise上限ちょうど／超過、比較器が算出した差の境界、parameterのみの不一致、全体感度、引継ぎ正常／異常、閾値項目欠落の計22件を確認した。既存33件と合わせて55件を実機で確認する。

### 32.4 検査範囲に関する補足

§31.4の「Noneの扱いは既存G2ケースで確かめる」は限定して読む。既存fixtureには両側Noneが含まれるが、片側だけNone・反対側がゼロという専用の異常ケースはない。比較器の`none_zero_mismatch`分岐は静的確認でき、今回変更されていないため着手阻害にはしない。CPU自己検査の合格を、全ての構造異常分岐を網羅した証拠とは表現しない。

noise不成立時のG-ckptは、診断値を得るため内部で旧下限による比較を行ってから、最終判定をinconclusive・有効Tをnullにしている。その行の`reasons`は診断情報であり、新規則による採否の根拠にしない。graph接続不成立の場合もG-noiseがneeds_reviewとなるためmainへは進まない。

### 32.5 次の手順

```bash
cd /mnt/data/3d_projects/models/Stage5
R3_SELFTEST=1 bash checks/dummy/check_dummy_s5_19_r3_video_memory.sh; echo "exit=$?"
```

55件全件pass・exit=0と実行時のコードhashを記録する。その条件を満たしコードが不変なら、`CONFIRM_R3=1`で新runへ進んでよい。K0・全Gゲートを通過した場合だけ主計測24条件を実行し、inconclusiveやerrorで停止した場合に閾値を自動調整しない。完了後は3結果ファイル・各hash・終了コードを共有する。

今回変更したのは本報告書のメタ情報と§32のみ。harness・計画書は編集していない。


---

## 33. CPU自己検査（55件）とR-3の2回目の結果（2026-10-18、版27、実装チャット）

### 33.1 CPU自己検査

| 項目 | 内容 |
| --- | --- |
| 結果 | **全55件`pass`、`exit=0`**（既存33件＋J1・J2の22件） |
| 実行したファイル | 受領時のworkspaceのharness 3ファイルのSHA-256が、§31.1・§32.2の値と一致 |
| 保存 | `stage5_s5_19_0_r3_selftest_v2_result_transcript.txt`（SHA-256 `018f1a267e1be8723edf1cedb9f75ce52a9693a5919e051efd93f7f14037b735`、読取り専用）。チャットへの貼付けからの転記で、実機で直接保存したファイルではない（行末の空白は除いた） |

### 33.2 R-3 2回目の受領と照合

| 項目 | 内容 |
| --- | --- |
| run | `r3_runs/20261017T105121Z/`（harness_version 2、計画版7）。報告された終了コードは`exit=0` |
| SHA-256 | `results.jsonl` `516b0bf3adca3b086102630a4c3b646bca429a2d539d0db1375b676e94bcd379`、`invocations.jsonl` `79ecee04337143d1f07675e29ff0c00e449e2f0baa398e17b47c6f9bf84b63f3`、`summary.json` `4e00a4149d2cda6cca92e47204b4911d5b1c93816d6a6fc9dfeb089a36ed70a9`。ユーザーの報告と一致 |
| 構造 | 41 IDがそろい、構造上の不正・`error`・`not_run`・未知のstatusはなし。30のinvocationはすべて終了コード0で、行と整合 |
| 要約 | `status: ok`。OOMは1件（`main:L:P1:none`）。**`ok`は計測が計画どおり完了したという意味で、全条件がmemoryに収まったという意味ではない** |
| コード | harness 3ファイルは§31.1と同一。R-1・R-2の`.py`も記録値と同一 |

### 33.3 ゲート（K0・G）【既存実測：R-3 2回目】

| 検査 | C0 | P1 | P2 |
| --- | --- | --- | --- |
| K0 | ok：peak allocatedのS5-18比**0.997**（1回目と同じ） | — | — |
| G-parity | match（logitsの差0.0） | match（0.0） | match（0.0） |
| G-noise：3組の全体相対差 | 4.95e-5、4.92e-5、5.07e-5 | 5.41e-5、5.25e-5、5.28e-5 | 5.15e-5、5.83e-5、5.44e-5 |
| `noise_total` → T | 5.07e-5 → **1.015e-4** | 5.41e-5 → **1.082e-4** | 5.83e-5 → **1.166e-4** |
| G-ckpt：全体相対差（T以内か） | full：5.38e-5（match） | A：5.83e-5、AB：5.25e-5（match） | A：5.03e-5、AB：5.03e-5（match） |
| G-ckptのloss・logitsの差 | 0.0 | 0.0 | 0.0 |
| G-ckptのparameterごとの最大差 | 2.97e-4 | 3.54e-4、2.54e-4 | 2.53e-4、2.31e-4 |
| G-sens | (a)(b)とも検出（必要な理由で） | 同左 | 同左 |
| G-neg（P2、区間Bのみ） | — | — | **detected（基準1）**：誤った再計算で勾配の全体相対差**1.81**（引き継いだT 1.166e-4の約1.5万倍）、logitsの差0.0。正常な対照は引き継いだTでmatch（5.47e-5） |

**観測の要点**：
- checkpointあり／なしの勾配の差（5.0e-5〜5.8e-5）は、checkpointなし同士の差（4.9e-5〜5.8e-5）と同じ範囲にあり、すべてT以内だった。loss・logitsは完全に一致した。
- 一方、わざと誤らせた再計算は、全体相対差1.81という、Tより4桁大きい差を生んだ。今回のfixtureでは、正しい再計算と誤った再計算が明確に区別された。
- G-negのlogitsの差は0で、誤りはbackward時の再計算にだけ現れた（意図した故障の形）。
- §30.3の留保は維持する：3組は独立標本ではない。G-negの結果はこのfixtureについての確認で、あらゆる誤りが同じ大きさの差を生むことは保証しない。

### 33.4 主計測24条件【既存実測：R-3 2回目、合成点群】

単位はGiB（2^30 B）。peakは予備と計測3回の最大。`margin_effective`は計画§8の定義（総メモリ31.35 GiBから、peak reservedの最大と、境界で観測したallocator外の使用分を引いた値）。M_safe（K-1）は3.14 GiB。時間は計測3回を完走した条件の、1更新groupあたりの中央値（forward＋backward＋step）。

| 条件 | peak allocated | peak reserved | margin_effective | ≥ M_safe | 時間 [s] | checkpointなしに対する時間の比 |
| --- | ---: | ---: | ---: | :---: | ---: | ---: |
| MED C0 none | 5.65 | 7.05 | 23.31 | ○ | 4.17 | 1.00 |
| MED C0 full | 1.95 | 3.07 | 27.29 | ○ | 8.24 | 1.98 |
| MED P1 none | 6.03 | 7.45 | 22.90 | ○ | 4.17 | 1.00 |
| MED P1 A | 2.06 | 3.39 | 26.95 | ○ | 8.24 | 1.97 |
| MED P1 AB | 2.06 | 3.21 | 27.13 | ○ | 8.24 | 1.97 |
| MED P2 none | 5.68 | 7.38 | 22.97 | ○ | 4.15 | 1.00 |
| MED P2 A | 2.08 | 3.20 | 27.14 | ○ | 8.09 | 1.95 |
| MED P2 AB | 2.08 | 3.22 | 27.12 | ○ | 8.22 | 1.98 |
| P90 C0 none | 15.15 | 16.46 | 13.90 | ○ | 10.12 | 1.00 |
| P90 C0 full | 1.85 | 3.15 | 27.21 | ○ | 20.00 | 1.98 |
| P90 P1 none | 16.12 | 17.45 | 12.89 | ○ | 10.11 | 1.00 |
| P90 P1 A | 2.15 | 3.82 | 26.52 | ○ | 20.00 | 1.98 |
| P90 P1 AB | 2.15 | 3.27 | 27.07 | ○ | 19.99 | 1.98 |
| P90 P2 none | 15.20 | 16.52 | 13.82 | ○ | 10.12 | 1.00 |
| P90 P2 A | 2.89 | 4.91 | 25.43 | ○ | 19.66 | 1.94 |
| P90 P2 AB | 2.54 | 3.90 | 26.44 | ○ | 20.01 | 1.98 |
| **L C0 none** | 28.40 | 30.12 | **0.24** | **×** | 42.20 | 1.00 |
| L C0 full | 2.31 | 3.89 | 26.47 | ○ | 83.75 | 1.98 |
| **L P1 none** | **OOM** | 30.30（OOM時） | 0.04 | **×** | — | — |
| L P1 A | 2.96 | 5.71 | 24.63 | ○ | 83.68 | （基準なし） |
| L P1 AB | 2.73 | 5.16 | 25.18 | ○ | 83.71 | （基準なし） |
| **L P2 none** | 28.46 | 30.25 | **0.09** | **×** | 42.29 | 1.00 |
| L P2 A | 5.39 | 8.12 | 22.23 | ○ | 82.47 | 1.95 |
| L P2 AB | 3.62 | 6.21 | 24.13 | ○ | 83.77 | 1.98 |

- **L P1 none のOOM**：予備の1回はpeak allocated 30.20 GiB（reserved 30.30 GiB）で完了した。予備の後、次の測定の前にはreservedが11.03 GiB残っていた（解放されたblockがallocatorにcacheされている状態）。計測1回目のbackwardでOOMになった。容量の限界付近では、同じ条件でも通る回と通らない回があることを示す。
- allocator外の使用分（`non_allocator_used`）は、全条件で約1.0 GiBだった（負の値はなし）。
- L（K=2、Σ 約247万点×2動画）のcheckpointなしのpeak allocated（28.4 GiB）は、§12.3の理論概算（1動画で約27〜28 GiB）と同じ規模だった。K=2では1本目のgraphを解放してから2本目へ進むので、peakは1動画分で決まる、という想定と矛盾しない。ただし、理論概算の検証とはみなさない。

### 33.5 解釈【既存実測と理論導出を区別】

- **計画§8の目安への当てはめ**：
  - 「L（K=2）のC0・P1・P2がcheckpointなしでOOMなく終わり、余裕がM_safe以上」は**満たされない**（P1はOOM、C0・P2は余裕0.24・0.09 GiB）。
  - 「checkpointなしでOOMまたは余裕不足で、区間A（またはA＋B）で余裕がM_safe以上、かつG-ckptが一致」は**3つのarchすべてで満たされる**（Lで余裕22.2〜26.5 GiB、G-ckptはすべてmatch）。
  - したがって、計画の目安では、**区間A（またはA＋B）を採用する検討材料になる**。
- **区間AとA＋Bの差**：Lでの余裕は、P1でA 24.6・AB 25.2 GiB、P2でA 22.2・AB 24.1 GiB。時間の比は、P2でA 1.95、AB 1.98で、差は小さい。どちらでも余裕は十分に大きい。
- **時間**：checkpointを使うと、時間はほぼ2倍（1.94〜1.98倍）になった。K0でforward 1.87 s・backward 0.02 sだったように、このbackboneではforward（主にFPSと考えられる。内訳は未計測）が時間の大部分を占めるため、区間を再計算するとほぼforward 1回分が加わる【理論導出】。
- **27 runの時間の目安**【理論導出・合成点群の時間による概算、保証ではない】：Lでの1 windowあたりの時間は、checkpointなし約1.41 s、checkpointあり約2.79 s（42.2 s・83.7 s ÷ 30 window）。train_coreの1 epoch（630 window）では、学習だけで約15分（なし）・約29分（あり）になる。27 run×20 epoch＝540 epochでは、学習だけで約5.5日（なし）・約11日（あり）のGPU時間になる。合成点群の時間は実データの時間とみなせない（S5-18の実データでは約1.8 s/windowで、合成より長い）。validation・保存・I/O・起動・再実行は含まない。
- **範囲の限界**：合成点群・計測専用harnessでの値である。位置3・4とC1は測っていない。最終実装では改めて確かめる（計画§14）。

### 33.6 判断が必要な事項（I-7）

| 案 | 内容 | 利点 | 留意点 |
| --- | --- | --- | --- |
| **M-1（推奨）：区間Aを全9条件・全動画に共通で採用** | 初回の基準（I-7）を「checkpointなし」から「区間A」に変える。checkpointは勾配を保つ（full-gradient）ので、Policy §3.1の契約は変わらない | 最大規模でも余裕が大きい（L P2で22.2 GiB）。全条件で同じ実行方式にでき、比較の公平性を保ちやすい。区間Bを加えるより実装が単純 | 時間がほぼ2倍。27 runのGPU時間の計画（S6-5）に反映が必要 |
| M-2：区間A＋Bを共通で採用 | 区間Bも再計算する | Lでの余裕がさらに少し大きい（P2で24.1 GiB） | 時間はAとほぼ同じで、実装の区間が1つ増える。余裕はAで既に十分 |
| M-3：動画の規模に応じてcheckpointを使い分ける | Σ N_wが一定以上の動画だけ区間Aを使う | 時間を節約できる（中央値〜p90の動画はcheckpointなしで余裕が大きい） | 実行方式が動画によって変わる。勾配はT以内で一致するが、閾値の選び方と検証が新たに必要。R-1の分布でどれだけ時間が減るかは未計算。初回の基準としては複雑になる |
| M-4：checkpointなしを維持 | — | — | 最大規模でOOM・余裕不足が観測されたので、採れない |

推奨はM-1。採用する場合は、Policy §7.1のI-7を更新し、S6-5（資源・時間の計画）で27 runの時間を見積もり直す。


---

## 34. 管理返信：M-1の採用とM-3の将来検討（2026-10-18 JST、版28）

### 34.1 ユーザー決定

**初回の実装方針としてM-1を採用する。必要な学習回数が増加し、時間予算への負担が大きくなった場合には、M-3を検討する。** M-3へ今すぐ切り替える決定ではなく、初回基準はM-1で統一する。

R-3の2回目は計測として完了した。K0・全Gゲートが通過し、最大規模LではcheckpointなしのP1がOOM、C0・P2も必要な安全余裕を満たさなかった。一方、checkpoint使用時には大きな余裕が得られた。これをI-7の変更根拠とする。初回runのneeds_reviewという扱いは変更しない。

### 34.2 M-1の確定内容と修正点

§33.6の「区間Aを全9条件に共通で採用」は、以下のように正確に定義する。

| 対象 | 初回に採用するcheckpoint方式 |
| --- | --- |
| **C0** | 各windowの入力からlogitsまでの**全経路**を1区間として再計算する。融合地点がないため、C1・C2の区間Aとは別の定義 |
| **C1・C2の位置1〜4** | 各windowの入力から、その位置のtoken sourceとfusion targetを取得する地点までの**区間A**を再計算する。区間Bは初回基準では追加しない |
| 適用する動画 | 全学習動画に上記の規則を適用し、動画規模による切替は初回基準に入れない |

- full-gradientを維持し、stop-gradientや切り離したcacheへ変更しない。動画単位の損失・正規化・K=2の更新境界も変えない。
- 「共通」とは全armへ事前に定めた方式を一貫して適用する意味であり、全armでcheckpointの境界や再計算量が同一という意味ではない。
- 全9条件への採用は**実装方針の採用**である。R-3で直接測定したのはC0とC2の位置1・2であり、C1と位置3・4の成立を実測済みとはしない。最終実装では全9条件について、勾配・再計算の正しさと最大規模での容量を確認する。
- M-2は今回の共通基準として採用しない。最終実装などでAだけでは余裕が不足する場合には、追加の検証を伴う候補として再検討できる。

### 34.3 M-3を検討する条件と修正点

追加実験・seed・再実行などにより必要な学習回数が増え、S6-5で見積もる総GPU時間が許容時間予算を圧迫する場合に、M-3を検討する。現時点では切替開始の回数や点数閾値を固定せず、実測に基づく時間見積もりと短縮見込みを材料にする。

§33.6のM-3は、次の条件を含む将来案として扱う。

1. **規模に応じた事前固定の切替規則**を定める。総点数Σ N_wだけで十分とは仮定せず、window数・最大window点数・実装構造による容量差も確認する。具体的な閾値は今回未決定。
2. 同じ動画には、比較する全armで同じ切替判断を適用する。checkpointを使う場合の境界はM-1の定義（C0全経路、C1・C2区間A）に従う。方式が動画ごとに異なること自体を、不公平と断定しない。
3. 規則を事前に固定し、適用対象の全9条件で、安全余裕・勾配一致・切替境界付近の動作を確認する。実行中のOOMを契機に黙って方式を切り替える運用にはしない。
4. R-1の動画規模分布と実測時間から短縮効果を見積もり、分岐実装・追加検証に要する費用も含めて採用を判断する。MED・P90の合成結果だけで、実データの全小規模動画が安全とは判断しない。
5. 採用する場合は、適用する実験群とコード／設定の版を記録する。既に進行・完了したM-1の比較へM-3のrunを無記録に混在させず、影響範囲と再検証の要否を確認する。

今回のユーザー決定は、上記条件でM-3を将来検討する方針までである。M-3の実装・採用を自動的に開始するものではない。

### 34.4 時間予算と次の文書同期

§33.5の「27 runで学習だけ約11日」は、合成点群Lのwindowあたり時間を全630 windowへ外挿した暫定概算である。確定スケジュールとはしない。S6-5では、実データの規模分布と、許可された実測で得る学習・validation・保存・I/O・起動・再実行の時間を反映して見積もり直す。必要run数の増加時にも見積もりを更新し、M-3の検討要否を判断する。

実装チャット側で次を同期する。

- Policy §7.1 I-7を、checkpointなしから本節のM-1へ更新する。C0の全経路とC1・C2の区間Aを区別する。
- 調査管理書へユーザー決定・未測定範囲・M-3の再検討条件を記録する。
- S6-5へM-1による時間予算と、学習回数増加時のM-3検討方針を反映する。

§33.6は判断前の提案履歴として残し、現行決定は本節を参照する。今回の編集は報告書のメタ情報と§34のみ。Policy・管理書・コード・実測結果ファイルは変更していない。


---

## 35. M-1の採用の同期（2026-10-18、版29、実装チャット）

§34.4で求められた同期を行った。§33.6は判断前の提案の履歴として残し、現行の決定は§34と以下の文書を参照する。

| 文書 | 更新内容 |
| --- | --- |
| Policy §7.1 I-7 | 「初回は逐次・checkpointなし」から、M-1へ全面的に書き換えた。C0は入力→logitsの全経路、C1・C2の位置1〜4は区間A、区間Bは含めない、全学習動画に適用し規模による切替なし。full-gradient・動画単位のloss・正規化・K=2の更新境界は変えない。「共通」の意味（境界・再計算量はarmで異なり得る）、R-3で直接測った範囲（C0とC2の位置1・2）と最終実装での確認、M-2を初回基準外とすること、M-3を検討する条件（§34.3の1〜5）、実行中のOOMを理由に黙って方式を切り替えないことを記載した |
| Policy §3.5・§8・メタ情報 | §3.5の「具体方式・有効化はStep6の後続判断」を、I-7で確定済みと改めた。§8の未確定事項を、M-3の採否と切替規則、checkpointのConfigキーの具体名、同N window並列などに絞った。方針決定日・最終更新日を2026-10-18とした |
| 調査管理書（v1.61） | §9.30・M-087に、ユーザー決定、M-1の内容、未測定の範囲、M-2・M-3の扱いを記録した。§9.5のS6-5に、M-1による時間予算（約11日は暫定の外挿で、実データと実測で見積もり直すこと、run数が増えたときにM-3の要否を判断すること）を追記した |
| 計画書 | 状態欄に、I-7がM-1で確定したことを記録した（計画の内容は変更なし） |

コード（harness）・R-1〜R-3の結果ファイルは変更していない。


---

## 36. 最終要約：現行の結論（2026-10-18、版30、実装チャット）

この節は、本書の現時点の結論を1か所にまとめたものである。§0〜§35の記述と食い違う場合は、この節を優先する（経緯は各節に残す）。S5-19-0全体の最終報告書（`stage5_s5_19_0_report_to_policy_chat.md`）の代わりではない。

### 36.1 位置づけと対象版

| 項目 | 内容 |
| --- | --- |
| 依頼 | `stage5_s5_19_0_shared_backbone_static_inquiry.md`（依頼本文は版2、現行2.2）§4のA〜E、§6の報告書 |
| 現行の仕様 | `stage5_s5_19_policy.md`（2026-10-18）。調査管理書v1.64。R-3計画書版7 |
| コード版 | Stage5 `6cb39dc`、PointNeXt `b7ec10f`、OpenPoints `c237b59`（submodule pointer `db31e0d`とtreeが同一）。torch 2.7.1+cu128、cuDNN 90701、RTX 5090（torchが返した総メモリ33,665,581,056 B＝31.35 GiB）。R-2で、監査時のcommitと実行に関わるコードの一致、拡張binaryとrepository内のbuild成果物のbyte一致を確認した |
| 作業の範囲 | 静的監査に加え、ユーザーの限定許可（Policy §1）の範囲で、R-1（frame_orderだけの集計値）、R-2（データを読まない環境記録）、R-3（合成点群によるGPU計測、計測専用harness）を実施した。本番のmodel・Dataset・trainerの変更、学習・推論、R-4は行っていない |

### 36.2 確定した事項（ユーザー採用。正本はPolicy）

| 区分 | 内容 | 正本・経緯 |
| --- | --- | --- |
| I-1 特徴取得・再開 | 既存moduleの段階呼出しadapter（OpenPointsは変更しない）。**decoderは呼出し元の特徴リストを同じshapeで書き換える**ので、コピーしたリストで処理し、SA3はFP1の前に参照を取る | Policy §7.1、§2.3 |
| I-2 module所有 | 新規moduleは`pointnext`と同じ親に別prefix。adapterは`nn.Module`にしない。既存keyは厳密に照合 | Policy §7.1 |
| I-3 実在mask | shapeから作るbool。`valid_mask`・labels・`point_indices`は使わない | Policy §7.1 |
| I-4・J-1 小window | 各段の点数を事前に計算し、**`N_w<768`はcustom opの前に停止**（内部0点と少近傍を区別して記録）。train_core・validationでは該当0件 | Policy §7.1、§12・§13 |
| I-5 動画入力 | 既存Datasetは変えず、全動画indexを母集合とする動画単位wrapper（またはsampler）。M=0の動画も空のwindow listとして訪問枠に残す | Policy §7.1、§8 |
| I-6 分母・backward | 動画ごとに`S_v`でbackward、group終了時に`Z_G`で1回除算→clip→step | Policy §7.1 |
| I-7（M-1） checkpoint | **初回は全9条件・全学習動画でcheckpoint**：C0は入力→logitsの全経路、C1・C2の位置1〜4は区間A（取得地点まで）。区間Bは含めない。規模による切替なし。`use_reentrant=False`。M-2は初回基準外、M-3（規模に応じた使い分け）は時間予算を圧迫した場合の将来の検討事項 | Policy §7.1、§33・§34 |
| I-8 fusionの形式 | 点ごとの層はConv1d(k=1)、token側はLinear | Policy §7.1 |
| I-9 構成時の検査 | dropout 0、GN8、decoder各段が単一FP、float32、AMPなし | Policy §7.1 |
| R-3の判定規則（K-1〜K-5、L-1） | 安全余裕は総メモリの10%（観測最大のpeak reservedとallocator外の使用分から判定）。勾配比較の全体の基準は、checkpointなし3回の揺らぎから求める`T = min(2e-4, max(1e-5, 2×noise_total))` | Policy §1、計画書版7 |

### 36.3 実測の結果（既存実測）

| 計測 | 主な結果 | 結果ファイル（SHA-256先頭16桁） |
| --- | --- | --- |
| R-1（2026-10-16） | train_core 144動画／630 window、validation 18／87（S5-18と一致）。M_vは最大15。Σ_w N_wは中央値約49万・p90約131万・**最大約247万点**。N_wの最小52,266（`N_w<768`は0件）。空window・M=0は0件 | `stage5_s5_19_0_r1_video_scale_result.json`（`5f73f8c4…`。上書きの後、セッションの読取り内容から書き戻し、管理側の記録hashとの一致で原本と同一と確認） |
| R-2（2026-10-17） | §36.1のとおり。`torch.utils.checkpoint`に`use_reentrant`（既定値`None`）・`determinism_check`等の引数がある（動作は未確認だったため、harnessでは`False`を明示） | `stage5_s5_19_0_r2_runtime_record_result.json`（`59720c03…`） |
| R-3 1回目（2026-10-17） | **needs_review**：checkpointなし同士の勾配の差（約5e-5）が、当時の固定基準1e-5を超え、checkpointの一致を判定できなかった。K0・G-parity・G-sensは合格。主計測は未実行 | `r3_runs/20261017T085413Z/`（`cff96d1f…`、`1801b2ed…`、`8a820336…`） |
| R-3 2回目（2026-10-17、harness_version 2） | **ok**。K0の比0.997。G-parityはbitwise一致。揺らぎ5.1e-5〜5.8e-5、T 1.0e-4〜1.2e-4。G-ckpt 5条件はT以内で一致（loss・logitsは完全一致）。G-negは誤った再計算で差1.81を検出。主計測：Lのcheckpointなしは**P1がOOM、C0・P2は余裕0.24・0.09 GiB**（M_safe 3.14 GiB未満）。区間A・A＋Bは全条件で余裕22〜27 GiB。checkpointありの時間は、checkpointなしと比べられる完走した条件で約**1.94〜1.98倍**（LのP1はcheckpointなしがOOMのため、この条件の比は実測していない） | `r3_runs/20261017T105121Z/`（`516b0bf3…`、`79ecee04…`、`4e00a414…`）。表は§33.4 |
| CPU自己検査 | 1回目33件・2回目55件とも全件pass | 転記`…_r3_selftest_result_transcript.txt`（`7ab420b9…`）、`…_v2_…`（`018f1a26…`）。どちらもチャットへの貼付けからの転記 |

### 36.4 静的監査の主な所見（現在も有効なもの）

- OpenPointsを変えずに、4位置すべてで特徴の取得と後段の再開ができる（§2）。位置4のSA3は、SA4経由・FP1のskip・token経由の3経路で勾配を受ける。
- decoderの特徴リストの書換えは、shapeが同じなので、コピーを怠るとエラーなしに値が変わる。checkpointの再計算でも同じ危険がある（§2.3）。R-3のG-negで、この誤りが勾配の大きなずれとして現れることを確認した。
- custom op（FPS・ball query・grouping・three_nn・three_interpolate）はCUDA専用。grouping・interpolationのbackwardはfloatの`atomicAdd`を使う（勾配の揺らぎの原因の候補。切り分けた実験はしていない）。
- checkpointなしの保存activationは、window点数の合計Σ_w N_wにほぼ比例する（§4.2の理論概算。R-3のLで同じ規模を観測。理論の検証とはしない）。
- このbackboneでは、時間の大部分をforwardが占める（K0でforward 1.87 s、backward 0.02 s。FPSが主因と考えられるが内訳は未計測）。そのため、checkpointの再計算で時間がほぼ2倍になる。

### 36.5 未確認の事項と、結果の限界

- R-3は**合成点群**と**計測専用harness**での値である。memoryは主要tensorのshapeで決まるので代わりになると見込むが、実データのmemory・時間を保証しない。時間は、S5-18の実データ（約1.8 s/window）と合成点群（約1.4 s/window）で異なった。点の配置・規模・処理条件が異なり、点の密度の寄与は切り分けていないので、差の原因は確定していない。
- R-3で直接測ったのは、C0とC2の位置1・2だけ。**C1と位置3・4の成立は未測定**で、最終実装で確かめる。
- 勾配比較の3組は独立な標本ではなく、揺らぎの最大値は統計的な上限ではない。G-negの結果は、そのfixtureについての確認である。
- K0の比0.997は、sanity checkが成り立ったということであり、計測方法全体の検証の完了ではない。K0ではpeak reservedがallocatedの約1.74倍だった（1 windowでの観測）。
- 拡張binaryの、現在のソースからのbuild来歴は未確認。
- 自己検査は、片側だけ`None`で反対側が0というケースを含まない（§32.4）。
- internal_testや将来の推論データでの小window（`N_w<768`）の有無は未確認（該当すれば停止する規則）。

### 36.6 残っている課題

| 課題 | 内容 | 扱う場所 |
| --- | --- | --- |
| S6-2（Config・初期値・保存） | 新規moduleのkey名・prefix、Conv1dとLinearの間で共通の初期tensorを照合する方法（I-8の残り）、module別の乱数、strict loading、resume | **原案を作成済み：`stage5_s5_19_0_s6_2_config_state_draft.md`（版2、§37・§39）**。共有前監査（§38）を反映済み |
| S6-4（検証の組合せと合格基準） | §5.3とB1〜B4（M=0、小window、勾配の条件、動画の分離）を検証項目の表にする。R-3の観測（揺らぎ、L-1の規則）を基準の材料にする。C1・位置3・4の確認を含める | **原案を作成済み：`stage5_s5_19_0_s6_4_verification_matrix_draft.md`（版2、§37・§39）**。共有前監査（§38）を反映済み |
| R-4（C0の旧推論とのparity） | 新しい動画単位の推論経路ができた後に、実データで既存の推論との一致（点の対応・window構成・最終label・確率）を確かめる。現時点では比較対象の新経路がないため、S6-4の実装後の検証項目に組み込む。checkpointとvalidationのH5の読取り許可が必要 | S6-4原案のV-INF-2（V3段階） |
| S6-5（資源・時間） | M-1による時間予算。約11日（学習のみ）は合成点群からの暫定の外挿で、実データと実測で見積もり直す。run数が増えればM-3の要否を判断する | S5-19-0本チャット |
| S6-6（実施の順序） | adapterとC0 → tokenizer・fusionとC1 → C2・Config → trainer・推論・評価、各段階の検証gate | S5-19-0本チャット |
| 将来の検討 | M-3（規模に応じたcheckpointの使い分け）、同点数windowの並列処理、M-2の再検討 | 必要になった時点で |

### 36.7 引き継ぐファイル

すべて`.tmp/s5_19_0_codex_static_handoff_20261013/`（gitの管理外）にある。本チャットへ持ち帰る場合は、このディレクトリを一式で渡す。

| 種類 | ファイル |
| --- | --- |
| 文書 | 本書（版33）、Policy（2026-10-18）、調査管理書（v1.64）、R-3計画書（版7）、依頼書（版2.2） |
| 原案（未採用） | S6-2原案`stage5_s5_19_0_s6_2_config_state_draft.md`（版2）、S6-4原案`stage5_s5_19_0_s6_4_verification_matrix_draft.md`（版2）（§37・§39） |
| 結果 | R-1・R-2の結果JSON、`r3_runs/`の2つのrun（各3ファイル）、自己検査の転記2つ（ハッシュは§36.3） |

スクリプトは`Stage5/checks/`にある（gitでは未追跡）：R-1 `real_h5/check_stage5_s5_19_video_scale.py`（`7480dc08…`）・`.sh`、R-2 `real_h5/check_stage5_s5_19_runtime_record.py`（`9ac45904…`）・`.sh`、R-3 `dummy/s5_19_r3_harness_modules.py`（`be597108…`）・`dummy/check_dummy_s5_19_r3_video_memory.py`（`51718c1b…`）・`.sh`（`1b368b3f…`）。

### 36.8 作業境界の遵守

このチャットで実行したのは、文書・ソース・gitメタ情報の静的な読取り、文書とスクリプトの作成・更新、構文検査（`py_compile`・`bash -n`）、結果ファイルの読取りとhashの照合である。R-1〜R-3の実行はユーザーが実機で行った。本番のmodel・Dataset・trainer・推論・評価のコードの変更、学習・推論、private H5の本文の読取り（R-1のframe_orderを除く）、checkpointの読取り、internal_testへのアクセス、コミット、他のチャットへの送信は行っていない。


---

## 37. S6-2・S6-4の原案（2026-10-18、版31、実装チャット）

> **版33の注記**：下の表は版1のときの記録である。共有前監査（§38）を反映した現行の版2のファイル・hash・変更点は§39を参照する。

ユーザーの指示により、Step6の残りのうちS6-2とS6-4の原案を、このチャットで作成した。どちらも**未採用の原案**で、総括管理側の監査を経てS5-19-0本チャットへ共有する。採否と数値はユーザーが決める。

| 原案 | ファイル（本ディレクトリ） | 版 | SHA-256 |
| --- | --- | --- | --- |
| S6-2：Config・初期値・保存／読込み・resume | `stage5_s5_19_0_s6_2_config_state_draft.md` | 1 | `67bb95b968ad6b38ac66256be359d00478a7c3e7d1264fbf834f7f0c4f4f7044` |
| S6-4：検証項目の一覧（matrix）と合格基準 | `stage5_s5_19_0_s6_4_verification_matrix_draft.md` | 1 | `fc0b9819420054ab62e50748c25107276b475fef8829adbc4d6164f3a044e149` |

### 37.1 S6-2原案の要点

- 9条件は事前に固定したpreset（`s519.preset`）で指定し、初回の27 runではpresetからの上書きを禁止する。要求Configと有効Config、その hashを記録する。
- 新規moduleは`s519_context.{tokenizer,block,fusion}`の下に置き、無効なmoduleは作らない（保存＝有効parameter）。parameter数をPolicy §5.5の理論値と起動時に照合する。
- 初期artifactは、SHA-256を照合してから`model.pointnext`の部分へ厳密に読み込む（S5-18のようなmodel全体への厳密な読込みは、新規keyがあるため使えない）。model全体への`strict=False`は使わない。
- 新規moduleの乱数は、seed・役割・shape（Ds・Dt）から決まるmodule別の生成器で作る。これで、C1-kとC2-k、位置3と4、C2 blockの4位置の共通初期tensor（Policy §3.6）が自然に一致する。samplerの乱数はmodule構築と独立。
- I-8の残り（Conv1dとLinearの照合）：fusionは全条件でConv1dなので、形式の違う層の間の照合は不要。規範の形は`[out, in, 1]`とし、検証では`[out, in]`のviewで比べる。PyTorchの既定の初期化はどちらも`U(±1/√fan_in)`で同じ分布である。
- 保存にsampler・RNG・counter・有効Config・来歴を加え、resumeは有効Configのhashが一致する場合だけ許す。
- 判断依頼：S2-1（prefix名）〜S2-5（resumeの状態保存）。

### 37.2 S6-4原案の要点

- 検証を、V0（静的）→V1（CPU合成）→V2（GPU合成）→V3（限定した実データ）の4段階に分け、39項目を一覧にした。
- 合格基準：決定的な量は完全一致、forwardはlogits ≤ 1e-5・loss ≤ 1e-6（R-3と同じ値）、勾配はR-3のL-1の規則、zero-init直後のcontext勾配は厳密に0、容量は`margin_effective ≥ M_safe`。
- R-3で測っていないC1と位置3・4を、checkpointの正しさ（V-GRAD-4）・容量（V-CAP-1）・decoderリストのコピーの回帰（V-ADP-3。位置3・4は区間AにFP1が含まれる）の各項目で必ず検証する。
- R-4は、V3のV-INF-2として、本番の動画単位推論ができた後に行う。
- B1〜B4の各課題を、どの項目で確かめるかを対応表にした。
- 判断依頼：S4-1（forwardの許容差）〜S4-5（実データでの時間の計測）。


---

## 38. 最終要約・S6-2/S6-4原案の共有前監査（2026-10-18 JST、総括管理側、版32）

### 38.1 結論・対象

**§36の最終要約は、M-1採用、R-3の成果と未測定範囲を概ね正しく引き継いでいる。S6-2・S6-4原案は、以下K1〜K6を補正してから、判断用原案として共有する。** 原案の採否を今回確定するものではない。R-3完了・M-1採用を再び保留へ戻す指摘でもない。

対象は報告書§35〜37、S6-2原案版1、S6-4原案版1、現行Policyの§3.4〜3.6・§5.4〜5.6・I-7。原案のSHA-256は§37の記録と全文一致（S6-2 `67bb95b9…`、S6-4 `fc0b9819…`）。既存`train_stage5.py`の保存内容、`infer_stage5.py`の最終argmax、R-3の負例コードも照合した。文書・ソースの静的確認だけで、private artifact・H5を読まず、テスト・GPU処理を実行していない。

### 38.2 共有前の修正事項

**K1（高）：resumeの照合が構造hashだけでは不足する。**

対象：S6-2 §2.2・§6〜8、S6-4 V-SR-3。

`s519.active`は主に構造を記録し、seed、データ分割、class weight、loss正規化、K、optimizer設定などを含まない。これだけの一致では、同じpresetで学習契約を変えたresumeを防げない。「既存configを保存する」と「再開時に照合する」は別である。

修正：構造hashとは別にresumeで照合する学習契約を定義する。少なくともseed、split/list等の識別hash、window・特徴前処理、class weight・loss正規化、Batch/K、optimizer・clip・scheduler、初期化仕様を対象にする。再開時の正本が保存configか起動要求かを決め、矛盾を停止させる。出力先等の変更可能項目は区別する。optimizerを読み戻してlr等が要求と食い違うのを黙認しない。V-SR-3へ「構造は同じだが学習契約が違う」ケースを加える。

**K2（中）：resume可能な保存境界と保存対象が曖昧。**

対象：S6-2 §6〜7、S6-4 V-SR-1・2。

epochごとの保存を宣言する一方、epoch内位置からの継続も想定する書き方になっている。group途中の保存なら、model・optimizer・RNGだけでは蓄積勾配や分母Z_Gが失われる。

推奨修正：初回はPolicy §3.4に合わせ、**全groupを更新／skipして残勾配を消したepoch完了境界だけをresume対象**にする。次epoch・次訪問位置、sampler/RNGを保存する時点と復元順序を固定する。epoch内resumeは初回範囲外と明記する。必要なら別途、group境界または蓄積状態を含む契約を定める。既存保存項目`best_score`も維持し、best選択や記録を再開後にリセットしない。

**K3（高）：勾配比較のL-1を、更新後parameterの差へ直接流用している。**

対象：S6-4 V-SR-2、S6-2 S2-5。

L-1は同一初期state・同一fixtureの勾配反復差から定めた規則であり、AdamWで2更新した後のparameter差に対する根拠ではない。勾配の差がoptimizerの状態・eps等を通った後の差を、そのまま同じTで判定できるとは限らない。

修正：まずCPUの決定的なstubで、中断なしと保存復元後のmodel・optimizer・counter・データ順の継続一致を検証する。GPUでは復元直後のstate一致・forward・次のbackwardの勾配比較を分ける。複数更新後parameterの数値比較を合否項目に残すなら、更新差用の尺度・参照反復・許容差を別の判断事項として事前定義する。未定のままG基準へ含めない。

**K4（中）：seedが違えば全初期tensorが異なる、とは要求できない。**

対象：S6-4 V-INIT-1、S6-2 §5.4。

Policy §3.6ではbackboneは全seedで同一、fusion最終層とLN affineも固定値である。V-INIT-1の「seedが違えば異なる」は対象を限定しないと、この契約と衝突する。

修正：異seedでの差の確認は乱数初期化するweight/biasの対象集合に限定する。backbone・ゼロ固定層／bias・LN等はseedによらず一致させる。同seedの対応module間の一致と、異seedの乱数生成部分の差を別検査にする。少数要素の各tensorが必ず異なると一般化せず、固定した3seedの乱数対象集合の比較として定義する。

**K5（中）：最終label例外は、完全一致の達成と区別して扱う。**

対象：S6-4 §2、S4-2、V-INF-1・2。

「完全一致を求める」と「0.5近傍のlabel不一致は不合格にしない」が併記され、合否の意味が曖昧である。例外を認めること自体が未採用の判断事項なので、今回監査で自動採用しない。

推奨修正：確率の許容差内一致、label完全一致、閾値近傍だけのlabel不一致を別々に報告し、最後のケースは暫定needs_reviewにする案を提示する。例外合格を提案として残す場合も、どちらの経路の確率で近傍を定義するか、両側の条件、全点での確率差条件、非有限の扱い、例外件数を明示する。例外合格を「label完全一致」や通常parity達成と呼ばない。厳密な同値のargmax規則と、浮動小数誤差による閾値跨ぎは別に検査する。

**K6（中）：区間Aのコピー省略が、必ず負例になるわけではない。**

対象：S6-4 V-ADP-3。

R-3で検出したのは、checkpointの外に保持した特徴リストをclosureで再使用し、forwardで書き換えたリストがrecomputeへ残る負例だった。区間Aがencoderから再計算して毎回新しいリストを作るなら、コピーを省いたことだけでは同じ故障が生じない。FP1が区間Aに含まれることだけを、誤り検出の十分条件にしない。

修正：リストの所有・寿命・どの値が再計算へ持ち越されるかを定めた負例fixtureを指定する。正常対照が先に通過すること、意図した誤りを検出できなければfixtureはinconclusiveであること、無関係な例外を成功としないことを維持する。位置4については、SA3 sourceをFP1出力へ誤置換する負例なども候補だが、検出対象を明記して設計する。

### 38.3 要約とその他の補足

- §36.2のM-1は、C0全経路とC1・C2の区間Aを区別しており適切。M-3を将来案に留め、未測定のC1・位置3・4を明記している点も適切。
- §36.3のR-3時間比1.94〜1.98は、比較可能な完走条件での値として記す。LのP1 noneはOOMなので、この条件について約2倍を直接実測したとはしない。
- §36.5の「時間は点の密度に依存」は、今回の二つの時間の差だけから原因を確定した表現にしない。点配置・規模・処理条件等が異なり、密度の寄与を切り分けていない、と補足する。
- S6-2のstrict部分読込みは適切だが、artifact全体のkeyを選別する際に、想定外の非`pointnext.*` keyを黙って捨てない。許可するkey集合とshape・dtypeを定義し、余分なkeyも検査する。バイナリ未読の現状ではartifactの実際のkey集合を確認済みと書かない。
- V-INIT-3は値の範囲内であることだけでは分布の正しさを検証できない。固定seedの規範生成器とのtensor一致または初期化実装の照合と区別し、MHA packed QKVのXavierも対象に含める。初期化仕様のseed導出式・tensor生成順序は採用時に固定し版を記録する。
- Z基準はfusion最終層より上流の**loss勾配**に限定する。fusion最終層自身の勾配とAdamW weight decayによるparameter変化は含めない。backboneの非0要求は有効教師・非退化fixtureを前提とし、全parameterに非0を要求しない。
- V-LOSS-1の相対差は参照norm=0の扱いを定義する。V3の読取り許可と封印・出力境界、S6-5/S6-6完了後の学習開始判断は維持する。

### 38.4 次の作業

K1〜K6を原案へ反映し、§37の要点・hash・版と§36の参照先を同期する。原案のS2-1〜5／S4-1〜5は、監査上の補正とユーザーが決める選択肢を分けて共有する。特にresume更新差の数値基準とlabel例外を、採用済みのように扱わない。

今回の編集は報告書のメタ情報と§38のみ。原案・Policy・コードは変更していない。


---

## 39. 共有前監査（§38）への対応：原案の版2（2026-10-18、版33、実装チャット）

§38のK1〜K6と§38.3を反映し、S6-2・S6-4の原案を版2として全文を改めた。どちらも原案の中で、**監査上の補正（反映済み）**と**ユーザーが決める選択肢**を別の節に分けた。resumeの更新後の数値基準と、最終labelの例外は、採用済みとして扱っていない。

### 39.1 現行の原案ファイル

| 原案 | ファイル | 版 | SHA-256 |
| --- | --- | --- | --- |
| S6-2：Config・初期値・保存／読込み・resume | `stage5_s5_19_0_s6_2_config_state_draft.md` | 2 | `456ac686755741dc565eb04802e0d653d2891eb178f6731f93158a49b6be06bc` |
| S6-4：検証項目の一覧と合格基準 | `stage5_s5_19_0_s6_4_verification_matrix_draft.md` | 2 | `92315cae1bb5a8e78ce445f61de0981c7338196fd3f65f3f70c45ec3746c889f` |

### 39.2 指摘ごとの対応

| 指摘 | 対応 | 反映先 |
| --- | --- | --- |
| K1：resumeの照合が構造のhashだけでは不足 | 構造（`s519.active`）とは別に**学習契約**（seed・seedの導出式の版、split pin・identity hash・label policy・特徴・window、loss・class weight・label smoothing・ignore index・正規化A、Batch・K・更新境界の規則の版・clip・scheduler、optimizerの全設定、精度・augmentation・dropout、初期artifactのhash・初期化仕様の版）を定義し、そのhashをresume時に照合する。正本は保存された契約。照合しない項目（出力先・`num_workers`等・ログ）を分けた。読み戻したoptimizerの設定も契約と照合する。V-SR-3に「構造は同じで学習契約が違う」場合を加えた | S6-2 §7.1・§6.3・§8、S6-4 V-SR-3・V-PROV-1。選択肢S2-6 |
| K2：resumeの保存境界と保存対象が曖昧 | **resumeはepoch完了の境界だけ**（全groupを更新／skipし、勾配を消し、validationを終えた時点）。epoch途中のresumeは初回の範囲外。`next_epoch`・履歴・`best_score`を保存し、再開後にリセットしない。復元の順序（照合→model→optimizer→counter・履歴→sampler→RNG）を固定した | S6-2 §6.1〜6.3、S6-4 §1・V-SR-3(d) |
| K3：L-1を更新後のparameter差へ流用している | L-1を「同じ初期state・同じfixtureでの勾配の比較」だけに使うと明記した。V-SR-1を**CPUの決定的なstubでの継続の完全一致**に、V-SR-2を**GPUでの復元直後の状態の一致・forward・次の1回のbackward**に分けた。複数回更新した後のparameter差は合否から外し、加える場合は別の基準を事前に定める選択肢（S4-6）とした | S6-4 §0〜§2・V-SR-1・V-SR-2・§7 |
| K4：seedが違えば全初期tensorが異なる、とは要求できない | 各層について「seedで変わる（乱数）」「固定」を表にした。V-INIT-1を、1a（同じseedの対応module同士の一致）、1b（backbone・0固定の層・bias・LNの、3 seedでの一致）、1c（乱数の部分の集合が、3 seedの間で異なること。各要素が異なることは求めない）に分けた | S6-2 §5.2・§5.4、S6-4 V-INIT-1a〜1c |
| K5：最終labelの例外を完全一致と区別 | L-a（確率の一致）、L-b（labelの完全一致）、L-c（閾値付近だけの不一致：すべての不一致点で両経路の`p_femur`が`[0.5 ± 1e-5]`、L-aが成立、有限、件数）に分けて報告する。L-cは**暫定的にneeds_review**。合格の例外とするかはユーザーの選択（S4-2）で、その場合も「label完全一致」とは呼ばない。厳密な同値の規則は、`p_femur = 0.5`ちょうどの点で別に検査する（V-INF-5） | S6-4 §2.1・V-INF-1・2・5・§7 |
| K6：区間Aのコピー省略が必ず負例になるわけではない | V-ADP-3を、**リストの所有と寿命を定めた負例fixture**（区間Aの関数が最初に作ったリストをwindowのstateに保持し、再計算の時に新しく作らずに再利用して、FP1の段階呼出しで書き換える）とし、正常な対照の先行一致、検出できなければinconclusive、無関係な例外は成功としない、を明記した。位置4のsourceの取り違えの負例を候補（V-ADP-5）として加えた | S6-4 V-ADP-3・V-ADP-5 |
| §38.3：初期artifactのkey | 許可するkey集合（`model.pointnext`のkeyに`pointnext.`を付けたもの）との完全一致、shape・dtype、許可集合にないkeyは捨てずに停止。artifactの実際のkey集合は、バイナリを読んでいないので未確認と明記した | S6-2 §1・§4、S6-4 V-KEY-2 |
| §38.3：V-INIT-3 | 値の範囲の確認だけでは合格としない。テスト側で独立に書いた規範の生成器とのtensorの一致で判定し、MHAのpacked `in_proj_weight`（Xavier）も対象にした。seedの導出式と生成順序は、採用時に固定して版を記録する | S6-4 V-INIT-3、S6-2 §5.1 |
| §38.3：Z基準 | fusion `conv2`より上流のcontext経路のloss勾配に限定し、`conv2`自身の勾配とweight decayによるparameterの変化を含めない。backboneの非0は、有効な教師点を含む非退化のfixtureで全体のnormが0でないこととした | S6-4 §2・V-GRAD-1 |
| §38.3：V-LOSS-1の参照norm | 参照のnormが0なら、比較側も厳密に0のときに一致とした | S6-4 V-LOSS-1 |
| §38.3：§36の表現 | §36.3の時間の比を「比べられる完走した条件で」とし、LのP1（checkpointなしがOOM）の比は実測していないと明記した。§36.5の「時間は点の密度に依存」を、点の配置・規模・処理条件が異なり、密度の寄与は切り分けていない、と改めた。S6-4 V-CAP-2も同じ表現にした | 本書§36.3・§36.5、S6-4 V-CAP-2 |

### 39.3 S5-19-0本チャットへ共有するもの

- S6-2原案（版2）・S6-4原案（版2）：それぞれの「ユーザーが決める選択肢」の節（S6-2 §10のS2-1〜S2-6、S6-4 §7のS4-1〜S4-6）が、判断を求める事項である。
- 本書§36（最終要約）と§37〜§39（原案の経緯）。
- 引き継ぐファイルの一覧は§36.7。


---

## 40. 原案版2の共有前再監査（2026-10-18 JST、総括管理側、版34）

### 40.1 判定

**K1〜K6の主要補正を確認した。§36の最終要約とS6-2・S6-4原案版2は、S5-19-0本チャットへ判断用資料として共有してよい。共有を阻む技術的指摘はない。**

これは未採用原案の共有可否の判断であり、S2-1〜S2-6／S4-1〜S4-6の採用、本番実装、V1〜V3の実行、R-4、学習開始を承認するものではない。R-3完了とM-1採用は維持する。

### 40.2 確認内容

報告書§39の対応表だけでなく、両原案版2の本文・判断事項・検証表、および§36の修正を照合した。SHA-256は§39.1と全文一致した。

| 原案 | SHA-256 |
| --- | --- |
| S6-2版2 | `456ac686755741dc565eb04802e0d653d2891eb178f6731f93158a49b6be06bc` |
| S6-4版2 | `92315cae1bb5a8e78ce445f61de0981c7338196fd3f65f3f70c45ec3746c889f` |

| 指摘 | 再監査結果 |
| --- | --- |
| K1 | 構造とは別の学習契約・hash、保存契約を正本とする照合、optimizer読込み後の照合、構造が同じでも契約が違えば停止する検証を確認 |
| K2 | epoch完了境界への限定、途中resumeの除外、next_epoch・履歴・best_score、復元順序を確認 |
| K3 | CPUでの決定的な継続比較とGPUでの復元直後／次のbackwardの比較を分離。更新後parameter差へのL-1流用を除去し、追加検証をS4-6として未決にしたことを確認 |
| K4 | 同seedの対応module一致、seedによらない固定値一致、乱数部分の集合の異seed差を分離している |
| K5 | 確率・label完全一致・閾値近傍不一致を別報告とし、近傍不一致を暫定needs_reviewにした。例外合格は未採用の選択肢として残している |
| K6 | 特徴リストの保持・再利用・書換えという負例の所有／寿命を具体化。正常対照の先行確認・未検出はinconclusive・無関係な例外を成功にしない規則を確認 |

付記したartifactのkey集合／shape／dtype、規範生成器との初期tensor照合、Z基準のloss勾配への限定、V-LOSS-1の参照norm=0も反映されている。最終要約は時間比の対象と密度の未切分けを明記し、M-1・M-3の扱いと未測定範囲も維持している。

### 40.3 共有時に添える補足（原案採用前に整理する事項）

以下は判断用原案の共有を妨げないが、採用時の確定仕様では曖昧さを残さない。

1. **確定／提案のラベル**：S6-4 §1は「resumeの範囲（S6-2原案）」を【確定】と記すが、epoch完了境界だけをresume対象にする案はS2-5として判断待ちである。共有先では「本原案の前提・S2-5で採否を判断」と読む。監査で補正したこととユーザーが採用したことを区別する。
2. **候補項目と必須gate**：V-ADP-5は候補なのに、§4のV2欄はV-ADP-1〜5を含めて全項目合格を要求する。採用時にV-ADP-5を必須にするか決め、未採用ならgateから除く。候補のまま未実施を不合格にしない。
3. **S2-6の変更可能設定**：`num_workers`等を「性能だけに関わる」として除外するのは、動画順・入力値・更新group・乱数系列を変えないことが前提である。「等」で範囲を広げず、変更可能項目を列挙し、実装で前提を確認する。worker依存の乱数処理や順序変更が入るなら、無条件の除外対象にしない。

負例fixtureは設計上具体化された段階であり、実際に期待した差や例外を出せることは後続の検証で確認する。原案の数値基準を実測済みと扱わない。

### 40.4 共有する資料・次の判断

共有するのは、§36の要約、両原案版2、§39の対応表と本節。共有先ではS6-2 §10のS2-1〜S2-6、S6-4 §7のS4-1〜S4-6を判断する。§40.3の3点も併記して、採用後の文書同期で整える。

今回の作業は文書の再監査・hash照合と、本報告書の版・状態・Policy参照日・§40の更新のみ。原案・Policy・コード・実測結果は変更せず、テスト／GPU実行・他チャットへの送信も行っていない。
