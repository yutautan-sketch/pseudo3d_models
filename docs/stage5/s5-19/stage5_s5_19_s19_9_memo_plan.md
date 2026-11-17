# S5-19 S19-9 座標演算memo（B）の統合仕様と実施計画

| 項目 | 内容 |
| --- | --- |
| 作成日 | 2026-11-17 JST |
| 版 | 1（報告書§313のB採用・追加予算・seed 100問題時の復帰条件を受けた初版） |
| 担当 | S5-19実装チャット |
| 根拠 | 報告書§312（合成測定）、§313（受入、B採用、seed 42との経路差の容認、実作業最大20時間・GPU検証最大8時間の承認、M-1への復帰条件）、[学習高速化の調査](stage5_s5_19_training_speed_survey.md)版9（§3、§9、§10）、Policy I-7・§7.3.2・§7.4.4・§7.5、[測定script](stage5_s5_19_speed_probe.py)版3（試作） |
| 状態 | **計画案。管理側の監査待ち。** コードの変更、CPU検査、GPU検証、段階III・IVの開始は、どれもまだ承認されていない |
| 基点のcommit | `83fe45f`（§312）。固定source revision `75b794d` |

**読み方：** 「コードで確認」は本チャットが該当行を読んだこと、「記録で確認」は共有の報告書・管理書の記載、「推測」は測っていないこと。性能値（AP、loss）とprivateのpathは書かない。

## 0. 要約

| 項目 | 計画 |
| --- | --- |
| 何を入れるか | 非reentrantのcheckpointの再計算で、座標だけに依存する演算（FPS、ball query、three_nn）の出力を、最初のforwardで記録したものから再生する（memo）。学習する特徴の演算は、これまでどおり再計算する |
| どこに入れるか | 新しいmodule `Stage5/stage5/s519/geometry_memo.py`と、`model.py`のcheckpointの2か所（C0：windowの全経路、C1・C2：区間A）。OpenPointsのファイルは変えない |
| 変えないもの | modelの構造（`active`と構造hash）、初期artifact、loss、更新（K＝2、clip、AdamW）、データ、seed、評価・推論の経路、checkpointの区間（M-1） |
| 記録 | 実行方式`recompute`を、構造ではなく学習の契約（requested・effective・run記録）に`m1`／`m1_geometry_memo`として記録する。resumeで変えられない |
| 適用 | seed 100・200の18 run（各20 epoch、計360 epoch）。seed 42の9 runはM-1のまま |
| 検証 | CPU：memoの論理と異常系、M-1の経路が変わらないこと、A-CMP。GPU（最大8時間）：全9条件の合成検証（全再生、勾配G-R・G-P、容量C、時間）、承認を受けた限定の実データでの時間・容量・数値の確認、影響する既存検証 |
| 停止と復帰 | seed 100で問題があればmemoを中断し、M-1でseed 100・200の360 epochを、固定の初期化から別のrunとして実行する（§313.7）。seed 100の完了後に確認の区切りを置き、確認前にseed 200へ進まない |
| 予算 | 実作業最大20時間、GPU検証最大8時間（§313.7）。正式学習の時間は別枠で、限定の実データの測定の後に見積もる |

## 1. 目的・範囲・前提

- **目的：** 段階III・IV（seed 100・200）の学習時間を短くする。合成測定では、1 stepの時間がM-1の0.51〜0.52倍、peakメモリはほぼ同じだった（§312、合成入力。実データへは外挿しない）。
- **範囲：** memoの正式実装、その検証、seed 100・200の実行手順、停止と復帰。精度の改善は目的にしない。
- **前提（ユーザー決定、§313.6〜313.7）：** Bの採用。seed 42（M-1）とseed 100・200（memo）で実行経路が異なることを容認し、比較の記録に明記する。seed 42を再学習しない。seed 100で問題が出ればM-1へ戻る。
- **Policyとの関係：** I-7は「初回はM-1」「M-3は将来の案」を定める。memoはcheckpointの区間（M-1）を変えず、再計算の中の座標演算だけを記録から再生するので、M-2・M-3のどちらでもない。ただしI-7の「切り離したcacheへは変えない」に照らして、memoが勾配の経路を切らないこと（座標演算の出力は整数のindexと距離で、学習するparameterの勾配の経路にない。§2.4）を、Policyへの追記（I-7の補足）として管理側に諮る（§8のJ-B1）。

## 2. 統合仕様

### 2.1 新しいmodule `stage5/s519/geometry_memo.py`

試作（測定script版3の`GeometryMemo`、`_memoized`、`install_memo`、`memo_contexts`）を、次の変更を加えて移す。

| 項目 | 仕様 |
| --- | --- |
| 記録と再生 | checkpointの区間ごとに1つのmemo。最初のforwardで、座標演算の名前と出力を順に記録し、再計算では同じ順に返す |
| 常時の検査 | 再生のたびに、名前の順序、件数の超過、出力の型・tupleの長さ・shape・dtype・deviceを確かめる（値の比較はしない。費用は小さい）。正常に終わった再計算では、消費数＝記録数を確かめる。早期打切りの例外は、そのまま通す |
| 値の照合（検証用） | `verify=True`のときだけ、再計算で座標演算を再実行し、記録とbitwiseに比べる。正式学習では使わない |
| 異常 | どの不整合も`S519Error("geometry_memo_invalid", …)`で止める（試作の`MemoError`に当たる）。autogradの中で別の例外に包まれても、memoに残した誤りから同じ分類にする |
| 差し替え | `SetAbstraction.sample_fn`（instanceの属性）、`openpoints.models.layers.group.ball_query`、`openpoints.models.layers.upsampling.three_nn`（moduleの属性）。二重に包まない。memoが有効でないときは、元の関数をそのまま呼ぶ |
| 差し替えの時期 | `m1_geometry_memo`のrunで、modelを作った直後に1回だけ行う。`m1`のrunでは差し替えない（M-1の経路は今の固定sourceと同じ関数呼出しのまま） |
| 寿命 | memoはcheckpointの`context_fn`の閉包だけが持ち、そのwindowのgraphと一緒に、backwardの後に解放される。動画・epochをまたいで持たない。量は75.7 B/点（位置4は44.2 B/点、§312.2） |

### 2.2 `model.py`

- `forward_video(windows, *, use_checkpoint, geometry_memo=False)`とする。`geometry_memo`はboolを明示し、`True`は`use_checkpoint=True`のときだけ許す。
- `geometry_memo=True`のときだけ、2か所の`checkpoint(...)`に`context_fn`を渡す。`False`のときは、今と同じ引数で呼ぶ。
- 試作の`forward_video_memo`（複製）は使わない。本番の`_forward_video_c0`と`_forward_video_context`の中で切り替えるので、複製の一致の問題（§305.3(a)）がなくなる。

### 2.3 学習の入口と記録

- `trainer.train_epoch(..., use_checkpoint=True, geometry_memo=...)`：boolを明示する。
- `train_stage5_s5_19.py`：新しい起動値`--recompute {m1, m1_geometry_memo}`を**必須**とする（既定値を置かない）。`train_stage5_s5_19.sh`も同じ値を渡す。
- 記録：`requested`と学習の契約に`recompute: {"mode": ..., "memo_version": 1}`を入れ、契約のhashに含める。resumeでは保存された値と一致しなければ止める（途中で方式を変えない）。
- 構造の記録（`active`、`checkpoint.mode`＝`full`／`A`、構造hash）、初期artifact、pinsの対象は変えない。seed 100・200の初期artifactは、M-1でもmemoでも同じものになる。
- seed 42の既存の記録には`recompute`がない。比較の道具では「`recompute`なし＝`m1`」と明示的に読む。
- 評価・推論は`use_checkpoint=False`なので、memoは使われない（コードで確認：`evaluation.py:155`）。

### 2.4 計算の同一性（主張と根拠）

- forward：記録するのは最初のforwardの出力で、そのまま後段へ渡すので、forwardは今と同じ計算（合成で全case、logitsがbitwiseに一致。§312）。
- 再計算：座標演算の出力（FPSのindex、ball queryのindex、three_nnのdistとindex）は入力のxyzだけで決まり、学習するparameterに依存しない（調査§3、コードで確認）。これらのkernelは決定的と見込まれ（合成の検証の段で全件bitwiseに一致）、再生した値は再計算の値と同じになる。backwardの非決定性（atomicAdd）は今と同じだけ残る。
- 勾配の経路：座標演算はautogradの経路の外（整数のindex、または勾配を持たないdist）で、memoは勾配の経路を切らない。

### 2.5 固定sourceと門の更新

- memoを入れたcommitを、段階III・IVの**新しい固定source revision**（以下R_B）とする。seed 42は`75b794d`のまま。
- 影響する門：`stage5_diff`（固定sourceとの差がpinsだけであること）、候補一覧のpins（97件）、A-CMPのsource 75件、J-1の環境。R_B用の照合を、既存の照合とは別の名前で追加する（seed 42の受入の記録を書き換えない）。
- `runtime.source_hashes()`は`s519/*.py`を自動で含むので、新しいmoduleはrunの来歴に入る（コードで確認：`runtime.py:194`）。

## 3. 検証計画

### 3.1 CPU（GPUを使わない。実作業の予算に含む）

| ID | 内容 | 合格 |
| --- | --- | --- |
| VB-S | 差分の静的監査（管理側）。変更は`geometry_memo.py`（新規）、`model.py`、`trainer.py`、`train_stage5_s5_19.py`、`.sh`、記録の関数に限ること | 指摘の解消 |
| VB-C1 | memoの論理と異常系（試作のCPU検査を移す）：記録と再生、二重wrap、無効時の素通し、順序・超過・不足・型・tuple長・shape・dtype・deviceの拒否、早期打切りの例外の素通し、照合の値の違い | すべてpass |
| VB-C2 | `m1`の経路が変わらないこと：`geometry_memo=False`のとき、checkpointの呼出しの引数が今と同じで、差し替えが行われないこと。`--recompute`の必須、契約のhashへの反映、resumeでの不一致の拒否 | すべてpass |
| VB-C3 | 既存のCPUの回帰（V1の該当項目、selftest）とA-CMP（R_Bのsourceで、S19-6と同じ方法） | 受入済みの結果と同じ |

### 3.2 GPU（合計最大8時間。§313.7）

| ID | 内容 | 上限（案） | 合格 |
| --- | --- | --- | --- |
| VB-G1 | 全9条件の合成：本番の`forward_video`で、(a)全再生の照合（早期打切りなし。記録数＝再生数＝照合数、logits・lossのbitwise一致）、(b)勾配：既存V2の契約に合わせ、G-R（同じ入力でM-1とmemoのbackward。完全一致ならpass、相対差≤1e-6はneeds_review）とG-P（M-1同士の差をnoiseとし、memoとM-1の差が`max(1e-3, 10×noise)`未満）、(c)容量C（最大規模の合成動画、R-3と同じ約247万点・15 window、K＝2の更新groupで、margin_effective≥総メモリの10%）、(d)時間の比の記録 | 2時間 | 全9条件で(a)(b)(c)が合格 |
| VB-G2 | 学習の入口の統合：合成のdatasetで`train_epoch`を1 group（K＝2）、`m1`と`m1_geometry_memo`で実行し、更新後のparameterの差（G-P）と、記録（`recompute`、契約hash）を確かめる | VB-G1に含む | 合格 |
| VB-G3 | 承認を受けた限定の実データ：V3と同じ3動画と読取りの範囲（新しい読取りはしない）で、全9条件について`m1`と`m1_geometry_memo`の1 step（更新なし）を測り、時間の比、peak、logitsのbitwise一致、勾配のG-Pを記録する。性能値（loss）は共有しない | 3時間 | (a)(b)が合格。時間の比は記録（合否なし） |
| VB-G4 | 修正の確認の枠：原因を特定した修正の後に、影響する項目だけを再実行する（自動の再試行ではない） | 3時間 | — |

- 合計の上限はVB-G1〜G4で8時間（KILLの猶予を含む）。各段は1回の実行で、上限・停止・回収は§311の測定と同じ形（外側の手順、`timeout`、排他のログ）にする。
- **既存の受入の継承：** V3（推論の経路）とE4（入力の照合）は、memoが使われない経路なので継承する（R_Bでの再実行は不要と考える）。V2のうちcheckpointと勾配の項目はVB-G1で置き換える。どの項目を継承するかの一覧は、実装の後に提出する。
- **限定の実データの時間の比が悪い場合：** 合否にはしないが、VB-G3の比が0.9以上なら、Bの費用に見合わないとして、Aへ戻すかを管理側に諮る（§5.4）。

## 4. 正式学習（段階III・IV）の実行計画

- 順序はPolicy §7.5.2のとおり：seed 100の9条件（固定のarm順）、各run epoch 1〜20、次にseed 200。
- **確認の区切り：** seed 100の9 runの完了後に止め、§5.2の確認を受けてからseed 200を始める。自動では進まない。
- **外側の手順：** 段階I・IIの道具（`s19_9_run.sh`、`phase2_run.sh`）は、seed 42のepoch 1とresumeに特化している。seed 100・200用に、新しい外側の手順（epoch 1〜20を1 runずつ、`--recompute`を渡す、R_Bの門、予算、停止）を作り、合成の検査と監査を受ける。
- **出力先：** memoのrunは、M-1の正式runと分けて`stage5_private_work/s5_19_formal_memo/`に置く（§8のJ-B2）。M-1へ戻る場合のrunは、既定の`s5_19_formal/`に置く。こうすると、記録が混ざらない。
- **時間の見積り：** M-1なら約156時間（段階IIの実績から、§313.6）。memoの見積りは、VB-G3の実データの比で置き換える。§313.6の感度計算（比0.52なら約86時間、0.70なら約113時間）は仮定で、予測ではない。各runの上限は、VB-G3の後に見積りと一緒に提出する。

## 5. 停止と、M-1への復帰（§313.7）

### 5.1 実行中の停止条件（seed 100・200）

次のどれかが起きたら、そのrunを既定の手順（TERM、60秒後にKILL、記録を保持）で止め、後続のrunへ進まない。自動の再実行・閾値の緩和はしない。

| 種類 | 条件 |
| --- | --- |
| 実行 | 非0の終了、OOM、非有限の値（既存の停止）、`geometry_memo_invalid`、その他の`S519Error` |
| 記録・契約 | 開始・終了の門の不通過、run記録・manifest・評価の契約の照合の失敗、`recompute`の記録が`m1_geometry_memo`でない |
| 資源・時間 | 既存の資源の門の不通過、runの上限時間の超過、予算の見積りの超過 |

**既知の許容される揺らぎ**（問題にしない）：backwardの非決定性による勾配の小さな差、epochの時間の通常の揺れ（段階IIで前半と後半に約1.4%の差があった）。

### 5.2 seed 100の完了後の確認（seed 200の前）

構造と時間の記録だけで確かめる。性能値は見ない（K10-2）。

1. 9 runすべてが完了し、外側の照合と評価の契約の照合が通っている。
2. 全runの`recompute`が`m1_geometry_memo`で、sourceがR_B、`geometry_memo_invalid`が0件。
3. 1 epochの時間・peakメモリ・RAMが、見積りと上限の中にある。
4. 停止・再実行の記録がない。

どれかが満たされなければ、§5.3の復帰を行う。満たされれば、確認の結果を報告して、seed 200の開始の承認を受ける。

### 5.3 復帰の手順（M-1）

1. memoのrun（途中・完了とも）を`s5_19_formal_memo/`にそのまま保持し、正式比較には使わない。memoのcheckpointからresumeしない。
2. sourceを、`75b794d`と同じ内容のStage5（memoの差分を戻したcommit）に固定する。seed 42と同じsourceになり、既存の門（`stage5_diff`、A-CMPなど）がそのまま使える（§8のJ-B3）。
3. seed 100・200の18 runを、固定の初期化から、`s5_19_formal/`に新しく作る（各20 epoch、計360 epoch、M-1で約156時間）。外側の手順は§4のものを`--recompute m1`で使う。
4. 原因と復帰の根拠を記録する。memoの深い診断・改修は本題から分け、後に回す。

### 5.4 Aへ戻す判断（正式学習の前）

VB-G1〜G3で合格できない場合、GPUの8時間または実作業の20時間を超える見込みになった場合、またはVB-G3の時間の比が0.9以上の場合は、延長を自動で適用せず報告し、A（M-1で段階III・IV）へ戻すかの判断を受ける。

## 6. 予算の記録

| 区分 | 上限 | 計り方 |
| --- | --- | --- |
| 実作業 | 20時間 | 本チャットの作業時間を、報告の節ごとに推定で記録する（計画・実装・CPU検査・監査への対応・同期）。管理側の監査とユーザーの実行待ちは含めない |
| GPU検証 | 8時間 | 外側の手順の時間の記録（launcherの開始から終了、KILLの猶予を含む）の合計 |

累計は報告の各節に書く。上限を超える見込みになったら、延長せずに報告する。**現在までの実作業：約1.5時間（本計画の作成、推定）。GPU：0時間。**

## 7. 手順と承認の区切り

| 段 | 内容 | 承認 |
| --- | --- | --- |
| P0 | 本計画の監査 | 管理側 |
| P1 | 実装（§2）とCPU検査（VB-C1〜C3）、R_Bの門の追加 | P0の後、着手の承認 |
| P2 | 静的監査（VB-S）とCPU検査の結果の監査 | 管理側 |
| P3 | VB-G1・G2（GPU、合成） | 実行の承認 |
| P4 | VB-G3（GPU、限定の実データ） | 実行の承認（読取りの範囲を含む） |
| P5 | memo方式の受入、段階III・IVの外側の手順・時間の見積り・各runの上限 | 管理側の受入とユーザーの時間予算 |
| P6 | seed 100の9 run → 確認の区切り（§5.2） → seed 200の9 run | 各段の実行の承認 |

## 8. 判断してほしい点

| ID | 内容 | 本チャットの案 |
| --- | --- | --- |
| J-B1 | memoをI-7の範囲（M-1のまま、勾配の経路を切らない再計算の最適化）と扱い、I-7へ補足を追記するか | 追記する。M-2・M-3とは別の名前（`m1_geometry_memo`）にする |
| J-B2 | memoのrunの出力先を、M-1の正式runと分けるか | 分ける（`s5_19_formal_memo/`）。比較の道具はrunの対応表を明示して読む |
| J-B3 | M-1へ戻るときのsource | `75b794d`と同じ内容のStage5に戻す（seed 42と同じsource、既存の門をそのまま使える）。代わりにR_Bの`--recompute m1`を使う案もあるが、sourceの版がseed 42と異なる |
| J-B4 | 正式学習でmemoの値の照合（`verify`）を使うか | 使わない（再計算を戻すので速さが失われる）。常時の構造の検査だけを行う |
| J-B5 | VB-G3の実データ | V3と同じ3動画を使う。1 stepのlossにはlabelとvalid_maskが要るので、V3の読取りの範囲にそれが含まれるかを本チャットが確かめ、含まれなければ追加の読取りの範囲を明示して承認を求める（P4の手順で提出） |
| J-B6 | VB-G3の時間の比が0.9以上のときにAへ戻すかを諮る、という目安 | この目安で諮る（自動では決めない） |

## 9. 未確認の事項

- 全9条件での成立（合成で確かめたのは4条件。§312）、実データでの時間の比と容量。
- `torch.utils.checkpoint`の`context_fn`と早期打切りの扱いは、torch 2.7.1の実機の合成で動いた（§312）。本番の経路への統合後の動作は、VB-G1で確かめる。
- 座標演算のkernelの決定性は、合成の全caseのbitwiseの一致による。実データでも同じかはVB-G3で確かめる。
