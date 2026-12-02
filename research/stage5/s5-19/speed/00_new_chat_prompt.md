# S5-19 学習の高速化調査（新しいチャットへの最初の依頼）

あなたは「S5-19 学習高速化調査チャット」です。Stage5 S5-19の学習を速くする方法を、**静的な調査（コードと共有記録の読取り）だけで**整理し、調査報告の下書きを作ってください。判断はユーザーと総括管理チャットが行います。結果は、ユーザーを通じて本体の実装チャットが確認し、管理チャットへ渡します。管理チャットや本体の文書に直接書き込むことはしません。

返答は日本語で書いてください。

## 1. 最優先の制約（違反すると実行中の正式runが失敗する）

- **段階II（正式の学習、seed 42の9 run、epoch 1→20、171 epoch）が実機で実行中です。** 開始は2026-11-10T22:48Z、見込みは約74時間（上限94.5時間）です。終了時のgateは、作業ツリーがclean（未追跡ファイルも含めて変更なし）であることを確かめます。
- **リポジトリ内のファイルを、作成・編集・削除・移動しないでください。** `docs/`への新規ファイルも不可です。`git add`、`git commit`、`git stash`など、Gitの状態を変える操作もしないでください。
- **書いてよい場所は`/workspace/.tmp/s5_19_speed/`だけです**（`.tmp/`はGitの対象外）。調査報告の下書きと、補助のscriptはここに置きます。
- **GPUを使わないでください。** torchのimportや実行、学習・推論・プロファイルの実行もしないでください（この環境にはtorchもありません）。ローカルで行ってよいのは次だけです。
  - `python3 -m py_compile`。`PYTHONPYCACHEPREFIX=/workspace/.tmp/s519_static_compile`を付けます。
  - `bash -n`
  - Gitの読取り（`log`、`show`、`diff`、`grep`）と`sha256sum`
  - ファイルの読取りと、stdlibだけの短い集計（共有記録だけが対象）
- **privateのデータを読まないでください。** `stage5_private_work`配下、H5、split list、checkpoint、期待値ファイル、privateの生ログが対象です。
- **性能値（AP、loss、F1など）やprivateのpathを報告に書かないでください。** 時間、メモリ、件数、hash、コードの位置は書いてかまいません。
- `/workspace/CLAUDE.md`に従ってください。`/input`と`/output`にも触れません。
- 実行中の段階IIのログ（`.tmp/log_261111_s302_phase2.log`）と共有session（`.tmp/s5_19_s19_9_phase2/`）は、読取りだけ許します。進み具合を報告に書く必要はありません。

## 2. 目的と範囲

**目的：** 1 epochあたりの学習時間を短くする候補を洗い出し、それぞれの見込みの効果、数値と手法への影響、確かめ方、Policy上の扱いを整理する。

**範囲外：**
- 精度を上げるための手法の変更（それ自体を目的にしたもの）
- 2並列・多並列（§3のP1で棄却済み）
- S5-19の正式runのsource・pins・閾値の変更

**適用先の前提：** S5-19の正式27 run（段階II〜IV）は、同じ固定sourceで回すことが比較の前提です。したがって、候補の適用先は原則として**S5-19の後の段階（次のstage）**とします。数値的に同じ計算といえる候補（下の分類A）に限り、「段階II完了時の判断（段階III・IVの360 epoch、約150時間）の材料として出せるか」も検討してください。採用できるかは判断せず、条件と危険を書いてください。

## 3. 既知の事実（本体チャットの記録から）

固定source revisionは`75b794d0a261695127c13ce1cefe1253e400d1bf`、調査の基点commitは`694031e`です。

**段階Iの実測（報告書§283）：**
- 1 epochは約1551〜1575秒。内訳は、学習が約1443〜1464秒（約93%）、validationが約110秒、保存が約2.8秒、起動が約1.6秒。
- GPU peak reservedは6.68〜6.96 GiB（RTX 5090、32607 MiB）。RAMの空きは約83%。

**2並列の予備比較P1（報告書§302〜§303。判定は逐次に戻る）：**
- 短縮率S＝0.979、遅れ率f＝2.03／2.04。
- 単独のrunでもGPU使用率（nvidia-smi）の平均は約97%。CPU使用率は全体の約7%。所有processのRSSは約2.5 GB。diskの読込みは約0（page cacheに乗っている）。
- processごとのGPU使用量は約7.4〜7.7 GiB。
- §303.2の表記：「単独時からGPU使用率が高く、2並列では各runが約2倍に延びた。GPU側の資源競合と整合するが、演算・メモリ帯域・実行スケジューリング等の内訳は未特定」。**この立場を守ってください。** nvidia-smiの使用率はkernelが動いていた時間の割合で、SMの占有率ではありません。

**数値：**
- P1では、逐次と並列のepoch 1のgroupごとの値が警戒値1e-3を超えて異なりました。勾配normの相対差は最大約0.24です。
- 逐次同士の対照はなく、原因は特定していません。
- Policy §7.2：custom opのbackwardはbitwiseの一致を保証しません。

**コードの構造（本体チャットの読取り。あなたが確かめ直してください）：**
- `Stage5/stage5/s519/trainer.py`の`train_epoch`：
  - K＝2動画ずつの更新group。1動画の全windowを1つのgraphでforwardする。
  - Z_v＞0ならS_v.backward()を呼ぶ。groupの終わりでZ_Gで割り、norm 10でclipし、AdamWで1回step。
  - fp32で、autocastはない。
  - `load_video`はループの中で同期して呼ばれる。
- `Stage5/stage5/s519/model.py`の`forward_video`／`_forward_video_c0`：
  - windowを1つずつ、batch 1（`[1, N, 3]`）でforwardする。
  - 学習時は`use_checkpoint=True`（M-1。C0はwindowの経路全体、C1/C2は領域Aだけ）。
- `Stage5/train_stage5_s5_19.py:396`：学習の`use_checkpoint=True`は固定（M-1）。evaluationは`use_checkpoint=False`。
- **確かめてほしい疑問：** 非reentrantのcheckpointでforwardを再計算するとき、train modeのBatchNorm（がもしあれば）のrunning統計が二重に更新されていないか。もしそうなら、checkpointを外すとrunning統計（＝評価時の挙動）が変わり、「同じ計算」とは言えません。

## 4. 調査項目

各候補について、次を表にまとめてください。
- 見込みの効果と、その根拠
- 分類
  - **A：** 計算の内容が同じ（浮動小数点の順序の違い程度）
  - **B：** 数値が変わる（精度・演算の種類）
  - **C：** 学習の手法が変わる（batch統計、更新の単位など）
- 前提と危険
- 必要な検証
- Policyの該当箇所
- 適用先（次のstage／段階III・IVの材料になり得るか）

| ID | 内容 |
| --- | --- |
| T1 | 時間の内訳の仮説：1 windowのforward／backwardで呼ばれる主な演算（FPS、ball query、grouping、MLP／conv、interpolation）。custom op（`pointnet2_batch_cuda`）と通常の演算の比率。1動画のwindow数と点数（設定から。データを読まずに分かる範囲）。windowごとの小さなkernelの起動が支配的か、を判断する材料 |
| T2 | gradient checkpointing（M-1）：再計算の費用の見込み、外したときのpeakメモリの見込み（最長の動画で決まる）、BatchNormの二重更新の有無（§3の疑問）、Policyでの位置付け（なぜ固定したか） |
| T3 | データの読込み：`load_video`と前処理の費用、次の動画の先読み（thread、DataLoader）の設計と、順序・RNG・記録への影響 |
| T4 | 精度：環境のtorchのversionでのTF32の既定値（matmul、cuDNN）、bf16／fp16のautocastの可否、custom opのdtypeへの対応、loss・clip・normの扱い |
| T5 | windowのbatch化、複数動画の同時処理：BatchNormとcontext（C1／C2の自己windowを含むMean Context）への影響。原則として分類Cになるはず |
| T6 | その他：`cudnn.benchmark`、`torch.compile`、CUDA graph、pinned memory、`non_blocking`、optimizerのfused／foreach、validationの経路（約110秒）の改善 |
| T7 | 測定の計画（段階IIの後に、別の承認で実機で行う前提）：何をどの入力で測るか（合成入力か、承認を受けた限定の実データか）、`torch.profiler`の範囲、比べる指標（epoch時間、peakメモリ、逐次同士の数値差の対照）、所要時間の見込み。script案は`/workspace/.tmp/s5_19_speed/`に置き、`py_compile`まで |

**重点：** T2とT1を最優先にしてください。空きメモリ（約25 GB）を最も直接に使えるのがT2だからです。

## 5. 読む資料

**Policyと記録（`docs/stage5/s5-19/`）：**
- `stage5_s5_19_policy.md`：§3（C0・学習・更新）、§6（window）、§7（実装・決定性・逐次の方針、特に§7.2、§7.4.1、§7.5）
- `stage5_s5_19_4e_3_gpu_diagnostic_report.md`：決定性、checkpointありとなしの反復、層単位の揺らぎの過去の調査
- `stage5_s5_19_0_s6_5_resource_plan.md`：資源計画
- `stage5_s5_19_s19_9_parallel_pilot_plan.md`：P1の計画と結果の要約
- `stage5_s5_19_report_to_policy_chat.md`：§283（段階Iの実測）、§302〜§303（P1）。**全体は約14,000行あるので、`grep`と範囲指定で必要な節だけを読んでください。**

**コード（`Stage5/`）：**
- `train_stage5_s5_19.py`
- `stage5/s519/`の`trainer.py`、`model.py`、`adapter.py`、`context.py`、`loss.py`、`video_data.py`、`config.py`、`presets.py`、`runtime.py`、`evaluation.py`、`state.py`
- 必要に応じて`external/PointNeXt/openpoints`のモデルとcustom op（読むだけ）
- 環境のversion：`.tmp/log_261108_s216_j1.log`（J-1の環境記録）

## 6. 成果物

**下書きの場所：** `/workspace/.tmp/s5_19_speed/stage5_s5_19_training_speed_survey.md`。段階IIの終了後、本体チャットが確認し、`docs/stage5/s5-19/`へ移して管理チャットへ渡します。

**形式：** 既存の`docs/stage5/s5-19/stage5_s5_19_parallel_work_report.md`の書き方に合わせます。
- 冒頭の表：作成日、版、担当、状態、基点のcommit
- 「読み方」：「コードで確認」「記録で確認」「未確認」を区別する
- §0に要約の表（候補、分類、見込み、状態）
- 候補ごとの節、測定の計画、ユーザー・管理側に判断してほしい点の一覧

**書き方：**
- 推測は推測と書いてください。「〜倍速くなる」と断定しないでください。根拠のない数値は書きません。
- コードの位置は`path:line`で示してください。
- 版を上げるときは、冒頭の版の欄に変更点を短く書いてください。

**報告のしかた：** 区切りごとに、ユーザーへ短く報告してください。何を確認し、何が未確認で、下書きのどこを更新したか、です。最初の返答では、上の制約を理解したことと、調査の順序の案を示してから着手してください。
