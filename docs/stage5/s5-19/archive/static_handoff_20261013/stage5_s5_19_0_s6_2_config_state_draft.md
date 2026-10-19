# S5-19-0 S6-2 原案：Config・初期値・保存／読込み・resume

| メタ情報 | 内容 |
| --- | --- |
| 作成日 | 2026-10-18（JST） |
| 最終更新日 | 2026-10-18（JST） |
| 版 | 2（総括管理側の共有前監査（報告書§38）のK1・K2・K4と§38.3を反映。変更は§11） |
| 状態 | **原案（未採用）**。S5-19-0本チャットへ共有し、採否をユーザーが決める |
| 作成 | S5-19-0専用静的監査チャット（Claude Code） |
| 根拠 | Policy（2026-10-18）§3.4・§3.5・§3.6・§5.1〜5.6・§7.1（I-1〜I-9、I-7のM-1）。調査管理書§9.5（S6-2の行）。静的監査報告§2・§36〜§38。R-3 harness（`Stage5/checks/dummy/s5_19_r3_harness_modules.py`、`be597108…`） |
| 対象コード | Stage5 `6cb39dc`。既存の保存・読込み：`train_stage5.py:326-349`（`save_checkpoint`。`epoch`・`model`・`optimizer`・`config`・`train_metrics`・`val_metrics`・`best_score`を保存）、`stage5/models/model_factory.py:38-78`（`load_stage5_checkpoint`、既定は`strict=False`）、`train_stage5.sh:212-213,928-937`（S5-18は初期checkpointをmodel全体へ`--strict_checkpoint`で読込み） |

**表記**：【確定】Policyで確定済みの事項（変えない）。【コード確認】既存コードの事実。【提案】本原案の提案。**監査上の補正**（§38で求められ、本版で反映したもの）と、**ユーザーが決める選択肢**（§10）を区別する。

---

## 0. 要約

- **9条件は事前に固定したpresetで指定し**、初回の27 runではpresetからの個別の上書きを受け付けない。presetから求めた有効な構造（active config）を記録する（§2）。
- **新規moduleは`s519_context.*`の下にまとめ**、無効なmoduleは作らない。parameter数はPolicy §5.5の理論値と照合する（§3）。
- **初期artifactは、許可するkey・shape・dtypeを照合してから`pointnext`の部分へ厳密に読み込む**。想定外のkeyは捨てずに停止する（§4）。
- **新規moduleの乱数は、seed・役割・shapeから決まるmodule別の生成器**で作る。samplerの乱数はmodule構築と独立にする（§5）。
- **resumeはepoch完了の境界だけ**から行い、**構造（active config）と学習契約（seed・データ・loss・更新・optimizer・初期化）の両方**を照合する（§6〜§7）。

---

## 1. 前提

| 区分 | 内容 |
| --- | --- |
| 【確定】9条件 | C0、C1-1〜4、C2-1〜4（Policy §4.1・§5.2）。tokenは幅32、C2はMHA 4 head（head幅8）・post-norm・FFN 32→128→32、r・n・fは全オン（§5.1・§5.6） |
| 【確定】初期化 | 共通の初期artifact（文書記録のSHA-256 `55ec6e6b…`）の既存値を保持。新規Linear・fusion第1層・FFNは`U(±1/√fan_in)`、fusion最終層は0、MHAはpacked QKVをXavier uniform・O weightをLinear標準・biasを0、新規LNはγ=1・β=0・eps=1e-5。不一致は停止、`strict=False`で隠さない。backbone・SegHeadの初期値は全seedで同じ（§3.6） |
| 【確定】更新境界 | 全groupを更新またはskipして残勾配を消してから、validationと通常のepoch完了checkpointへ進む。未反映の勾配を次epochへ持ち越さない（Policy §3.4の6） |
| 【確定】Config | r・n・fは全オン。run開始時に構造を固定し、要求Configと有効構造を記録、誤設定を黙って修正しない（§5.6） |
| 【確定】module・形式 | 新規moduleは`pointnext`と同じ親に別prefix、adapterは`nn.Module`にしない（I-2）。fusionの点ごとの層はConv1d(k=1)、token側はLinear（I-8）。checkpointはM-1（I-7） |
| 【コード確認】既存の保存 | `save_checkpoint`は上のメタ情報の7項目を保存する。samplerやRNGの状態は保存しない |
| 【コード確認】既存の読込み | `load_stage5_checkpoint`は既定`strict=False`。S5-18は`STRICT_CHECKPOINT=1`でmodel全体を厳密に読み込んでいた。S5-19では新規keyが加わるので、model全体への厳密な読込みはそのままでは失敗する |
| 【コード確認】初期化の分布 | PyTorchの`Conv1d`・`Linear`の既定の初期化（`kaiming_uniform_(a=√5)`）は、weight・biasとも`U(±1/√fan_in)`になる。Conv1d(k=1)の`fan_in`は入力ch数で、Linearと同じ |
| 【未確認】初期artifactの中身 | このチャットはartifactのバイナリを読んでいない。実際のkey集合は確認しておらず、§4の照合は実装時・検証時（S6-4のV-KEY-2）に初めて行われる |

---

## 2. presetとConfig【提案】

### 2.1 9条件のpreset

| preset | 方式 | source（Ds） | target（Dt） | 新規module | checkpoint（I-7） |
| --- | --- | --- | --- | --- | --- |
| `C0` | なし | — | — | なし | 全経路（入力→logits） |
| `C1-1` | mean | Decoder最終（32） | Decoder最終（32） | tokenizer、fusion | 区間A（入力→Decoder最終） |
| `C1-2` | mean | SA4（512） | SA4（512） | tokenizer、fusion | 区間A（入力→SA4） |
| `C1-3` | mean | FP1後（256） | FP1後（256） | tokenizer、fusion | 区間A（入力→FP1後） |
| `C1-4` | mean | SA3（256） | FP1後（256） | tokenizer、fusion | 区間A（入力→FP1後。SA3も区間内） |
| `C2-1`〜`C2-4` | MHA | C1-kと同じ | C1-kと同じ | tokenizer、token block、fusion | C1-kと同じ |

- Config上は`s519.preset`（例：`"C2-3"`）だけを指定する。presetから、方式・位置・幅・head数・FFN幅・3フラグ・checkpoint方式をすべて導く。
- **初回の27 runでは、presetからの個別の上書きを受け付けない**。上書きの指定があれば、起動時に停止する。
- 起動時の検査：幅がhead数で割り切れる（32/4）、head幅が8、sourceとtargetの位置がpresetの定義どおり、Ds・Dtがbackboneの実際のch数と一致、checkpoint方式がI-7どおり。違反は停止し、補正しない。

### 2.2 構造の記録（active config）

| 記録項目 | 内容 |
| --- | --- |
| `s519.requested` | 起動時に渡されたS5-19のConfigそのもの |
| `s519.active` | presetから導いた有効な構造：方式、位置、Ds・Dt、token幅、head数・head幅、FFN幅、r・n・f、作成したmoduleの一覧、checkpoint方式（区間の定義）、`use_reentrant=False` |
| `s519.active_sha256` | `s519.active`を、keyの順序を固定したJSONにしてからのSHA-256 |
| `s519.parameter_counts` | 新規moduleごとの有効parameter数と合計、理論値（Policy §5.5）との一致の判定 |

`s519.active`は**構造だけ**を表す。学習の条件は、別に§7.1の学習契約として記録・照合する（監査上の補正K1）。

---

## 3. module所有・key・無効module【提案】

### 3.1 keyの構成

| prefix | 内容 | 対象 |
| --- | --- | --- |
| `pointnext.*` | 既存のbackbone・decoder・SegHead。**変更しない** | 全条件 |
| `s519_context.tokenizer.*` | `proj`（Linear 2Ds→32）、`norm`（LN 32） | C1・C2 |
| `s519_context.block.*` | `attn`（MHA）、`norm1`、`ffn`、`norm2` | C2だけ |
| `s519_context.fusion.*` | `conv1`（Conv1d Dt+32→32）、`conv2`（Conv1d 32→Dt） | C1・C2 |

C1のmean contextにはparameterがないので、`block`は作らない。C0では`s519_context`自体を作らない。

### 3.2 無効moduleの扱い

- **無効なmoduleは作らない**。初回はr・n・fが全オンなので、C2では`norm1`・`ffn`・`norm2`をすべて作る。将来、n＝オフならLNを作らず（identity）、f＝オフならFFNと`norm2`を作らない。
- 保存されるparameterは有効なparameterと一致し、optimizerにも作ったparameterだけが登録される（初回は全parameterを1つのgroup、同じlr・weight decay。Policy §3.5）。
- 起動時に、新規moduleの有効parameter数を、Policy §5.5の理論値と照合し、一致しなければ停止する。

| 条件 | 位置1 | 位置2 | 位置3 | 位置4 |
| --- | ---: | ---: | ---: | ---: |
| C1（tokenizer＋fusion） | 5,280 | 67,200 | 34,176 | 34,176 |
| C2（上記＋MHA 4,224＋LN 128＋FFN 8,352） | 17,984 | 79,904 | 46,880 | 46,880 |

---

## 4. 初期artifactの読込み【提案、§38.3を反映】

1. 初期artifactのファイルのSHA-256が、文書記録の`55ec6e6bcb39d58f398719b33826e80715a94bc6e7670d5b88623cd7c668438b`と一致することを確かめる。一致しない、またはファイルがなければ停止する（黙ってrandom初期化へ切り替えない）。
2. artifactのstate dictについて、**許可するkey集合**を、`model.pointnext.state_dict()`のkeyに`pointnext.`を付けたものと定める。artifactのkey集合がこれと完全に一致し、各keyのshape・dtypeも一致することを確かめる。**許可集合にないkey（`s519_context.*`やその他の非`pointnext.*`のkeyを含む）があれば、捨てずに停止する**。足りないkeyがあっても停止する。
3. 照合が通ったら、`pointnext.`を外したkeyで`model.pointnext.load_state_dict(..., strict=True)`を呼ぶ。
4. 読込み後に、`pointnext.*`の全tensorのhashを記録する（全条件・全seedで同じになるはず。Policy §3.6）。
5. `s519_context.*`は、§5の規則で初期化する。
6. model全体への`strict=False`の読込みは使わない。既存の`load_stage5_checkpoint`の既定値（`strict=False`）には頼らず、S5-19の経路では上の手順を明示的に呼ぶ。

---

## 5. 乱数と共通の初期tensor【提案】

### 5.1 module別の生成器

| 用途 | seedの決め方（例） | 内容 |
| --- | --- | --- |
| tokenizer | `derive(seed, "tokenizer", Ds)` | 同じseed・同じDsなら、C1-kとC2-k、位置3と4で同じ初期tensor |
| fusion | `derive(seed, "fusion", Dt)` | 同上（Dtで決まる） |
| C2 block | `derive(seed, "c2_block")` | 同じseedなら、C2の4位置で同じ初期tensor |
| sampler（動画順） | `derive(seed, "sampler", epoch)` | module構築と独立。同じseedなら、全9条件で同じ動画順・更新group |

- `derive`は、たとえば`int.from_bytes(sha256(f"s519|{seed}|{role}|{shape}".encode()).digest()[:8], "big")`のように、Pythonの`hash()`（実行ごとに変わり得る）を使わない固定の関数にする。
- 各moduleは、CPU上で、その生成器を使って明示的に初期化する（既定の初期化とグローバルな乱数の消費順に頼らない）。
- 生成の順序を固定する：各moduleの中で、weight→biasの順、Linear・Conv1dの宣言順。
- **seedの導出式と生成順序は、採用時に固定し、初期化仕様の版として記録する**（§38.3）。式や順序を変えれば、同じseedでも初期値が変わるため。

### 5.2 各層の初期化（Policy §3.6の具体化）

| 層 | 初期化 | seedによる違い |
| --- | --- | --- |
| tokenizer `proj`（Linear） | weight・biasとも`U(±1/√(2Ds))` | 乱数（seedで変わる） |
| tokenizer `norm`（LN） | γ=1、β=0、eps=1e-5 | 固定 |
| fusion `conv1`（Conv1d k=1） | weight（`[32, Dt+32, 1]`）・biasとも`U(±1/√(Dt+32))` | 乱数 |
| fusion `conv2`（Conv1d k=1） | weight・biasとも0 | 固定 |
| C2 `attn`（MHA） | `in_proj_weight`（packed `[96, 32]`）はXavier uniform、`out_proj.weight`は`U(±1/√32)`、`in_proj_bias`・`out_proj.bias`は0 | weightは乱数、biasは固定 |
| C2 `ffn` | Linear 32→128：`U(±1/√32)`、Linear 128→32：`U(±1/√128)`（weight・bias） | 乱数 |
| C2 `norm1`・`norm2`（LN） | γ=1、β=0、eps=1e-5 | 固定 |
| `pointnext.*` | 初期artifactの値 | 固定（全seedで同じ） |

### 5.3 Conv1dとLinearの照合（I-8の残り）

- 本実装では、fusionの点ごとの層は全条件でConv1d(k=1)である。比べる条件（C1-kとC2-k、位置3と4）は同じ形式なので、**形式の違う層の間で初期tensorを照合する必要は生じない**。
- 規範とする形を、Conv1dのweight `[out, in, 1]`とする。検証では`[out, in]`へのviewで比べる。値は同じ生成器・同じ順序で作るので、viewで一致する。

### 5.4 初期stateの記録

起動時に、`pointnext.*`のhash、`s519_context`の各moduleのhash、全体のhashを記録する。照合の対象は、S6-4のV-INIT-1a〜1cで分けて扱う：

- 同じseedの対応するmodule同士（C1-kとC2-kのtokenizer・fusion、位置3と4、C2 blockの4位置）は一致する。
- seedによらず固定の部分（`pointnext.*`、fusion `conv2`、MHAのbias、LNのγ・β）は、全seedで一致する。
- seedが違うときに異なることを確かめるのは、**§5.2で「乱数」とした部分の集合**だけである（監査上の補正K4）。

---

## 6. 保存【提案、K2を反映】

### 6.1 保存とresumeの境界

- **resumeの対象は、epoch完了の境界で保存したcheckpointだけ**とする。epoch完了の境界とは、そのepochの全更新groupを更新またはskipし、勾配と集計状態を消し（Policy §3.4の6）、validationを終えた時点である。
- **epochの途中（group途中を含む）からのresumeは、初回の範囲外**とする。group途中で保存すると、蓄積中の勾配や分母`Z_G`が失われるため。必要になれば、group境界での保存や蓄積状態を含む別の契約を定める。

### 6.2 保存する項目

epoch完了の境界で、既存の7項目（`epoch`・`model`・`optimizer`・`config`・`train_metrics`・`val_metrics`・`best_score`）に加えて次を保存する。

| 項目 | 内容 | 目的 |
| --- | --- | --- |
| `model` | `pointnext.*`と`s519_context.*` | — |
| `s519.requested`・`s519.active`・`s519.active_sha256` | §2.2 | 構造の照合 |
| `s519.training_contract`・その SHA-256 | §7.1 | 学習契約の照合 |
| `next_epoch` | 次に始めるepoch番号 | resume |
| counter | 訪問Batch数、実optimizer更新回数、分母0のskip数、端数group数（Policy §3.4の記録項目）の累計 | resume、集計 |
| sampler | 動画順の生成器の状態（次のepochの順序を作る前の状態） | 同じ動画順を続ける |
| RNG | torch（CPU・CUDA）、numpy、Pythonの状態（境界の時点） | resume |
| 履歴 | epochごとの学習・validationの記録、`best_score`と、補助bestの選択に必要な記録 | 再開後に記録やbestをリセットしない |
| 初期state | §5.4のhash | 来歴 |
| 来歴 | コード版（git）、source hash、初期artifactのhash、runtime版 | 来歴 |

既存の推論・評価のコード（`infer_stage5.py`・`evaluate_stage5.py`）が読む`model`・`config`のkeyは変えない。

### 6.3 復元の順序

1. 保存された構造と学習契約を、起動要求と照合する（§7.1。食い違えば停止）。
2. modelを構築し、`model`を厳密に読み込む。
3. optimizerを構築し、`optimizer`の状態を読み込む。読み込んだ`param_groups`のlr・weight decay・betas・eps・amsgradが、学習契約と一致することを確かめる（食い違いを黙認しない）。
4. counter・履歴・`best_score`を戻す。
5. samplerの生成器の状態を戻す。
6. 最後に、RNG（torch・numpy・Python）の状態を戻し、`next_epoch`から学習を続ける。

---

## 7. resumeの照合と、推論・評価での読込み【提案、K1を反映】

### 7.1 学習契約（resumeで照合する項目）

構造（`s519.active`）とは別に、次の**学習契約**を`s519.training_contract`として記録し、そのSHA-256でresume時に照合する。

| 区分 | 項目 |
| --- | --- |
| seed | run seed（42・100・200のいずれか）、module・samplerのseedの導出式の版（§5.1） |
| データ | split manifestのpin、train_core・validationのidentity hash、label policy、特徴の種類と正規化、window（16/8/tail） |
| loss | loss（weighted CE）、class weight、label smoothing、ignore index、正規化（A：`ΣS/ΣZ`） |
| 更新 | 動画Batch size（1）、K（2）、更新境界の規則の版（Policy §3.4）、gradient clip（10）、scheduler（なし） |
| optimizer | AdamW、lr、weight decay、betas、eps、amsgrad、parameter group（1つ） |
| 精度など | float32、AMPなし、augmentationなし、dropout 0 |
| 初期化 | 初期artifactのSHA-256、初期化仕様の版（§5.1・§5.2） |

- **resume時の正本は、checkpointに保存された契約**とする。起動要求から同じ規則で契約を作り、保存された契約とhashが一致しなければ停止する。
- 照合しない（変更してよい）項目は、出力先、`num_workers`などの性能だけに関わる設定、ログの冗長さ、とする。これらは`s519.training_contract`に含めず、変更した場合は来歴に記録する【判断依頼 S2-6：照合しない項目の範囲】。

### 7.2 場面ごとの規則

| 場面 | 規則 |
| --- | --- |
| resume | epoch完了の境界のcheckpointだけ（§6.1）。`s519.active_sha256`と学習契約のSHA-256の両方が一致する場合だけ許す。§6.3の順序で戻す |
| 構造や学習契約を変える再開 | 認めない。別の条件へ重みを移す場合は、新しいrunとして扱い、不一致と新しい初期化を明示する（Policy §5.6） |
| 推論・評価 | S5-19のcheckpointは、model全体を`strict=True`で読み込む。presetとwindowの設定（16/8/tail）はcheckpointの記録から決め、コマンドラインの指定と食い違えば停止する |
| 初期artifactとの区別 | 初期artifactからの開始（§4）と、学習済みcheckpointからのresumeは、別の入口にする |

---

## 8. 起動時の検査のまとめ【提案】

起動時に、次のどれかに違反したら停止する（黙って補正しない）。

- presetが9条件のどれでもない、または上書きの指定がある（§2.1）
- 幅・head数・Ds・Dt・checkpoint方式がpresetと合わない（§2.1）
- 新規moduleのparameter数が理論値と合わない（§3.2）
- 初期artifactのhash・key集合・shape・dtypeが合わない、または許可集合にないkeyがある（§4）
- I-9の構成時の検査（dropout 0、GN8、decoder各段が単一FP、float32、AMPなし）
- resumeで、構造のhashまたは学習契約のhashが合わない。epoch完了の境界でないcheckpointからのresume。読み戻したoptimizerの設定が学習契約と合わない（§6〜§7）

---

## 9. 監査上の補正（本版で反映済み）

| 指摘（報告書§38） | 反映した箇所 |
| --- | --- |
| K1：resumeの照合が構造のhashだけでは不足 | §7.1（学習契約の定義・照合・正本）、§6.3の3（optimizerの設定の照合）、§8 |
| K2：resumeの保存境界と保存対象が曖昧 | §6.1（epoch完了の境界だけ、epoch途中は範囲外）、§6.2（`next_epoch`・履歴・`best_score`）、§6.3（復元の順序） |
| K4：seedが違えば全初期tensorが異なる、とは要求できない | §5.2（seedで変わる部分・固定の部分）、§5.4 |
| §38.3：想定外のkeyを捨てない、artifactのkey集合は未確認 | §1（未確認）、§4の2 |
| §38.3：seedの導出式・生成順序を採用時に固定 | §5.1 |

---

## 10. ユーザーが決める選択肢

| ID | 事項 | 提案 |
| --- | --- | --- |
| S2-1 | 新規moduleのprefix名 | `s519_context`（§3.1） |
| S2-2 | module別のseedを決める式 | §5.1の`derive`（SHA-256による固定の関数）。採用時に初期化仕様の版として固定 |
| S2-3 | 初回の27 runで、presetからの上書きを禁止すること | 禁止する（§2.1） |
| S2-4 | 無効なmoduleを作らないこと（保存＝有効parameter） | 作らない（§3.2） |
| S2-5 | resumeの範囲と、保存する状態 | epoch完了の境界だけをresumeの対象とし、sampler・RNG・counter・履歴まで保存する（§6）。custom opのbackwardの揺らぎ（R-3で観測）により、中断なしのrunとbitwiseに同じ経過にはならない。何をもって「正しく再開できた」とするかは、S6-4のV-SR-1・2で、状態の復元と次のbackwardまでに限って確かめる |
| S2-6 | 学習契約で照合しない項目の範囲 | 出力先、`num_workers`等の性能だけに関わる設定、ログの冗長さ（§7.1） |

---

## 11. 変更履歴

| 版 | 日付 | 変更 |
| --- | --- | --- |
| 1 | 2026-10-18 | 初版 |
| 2 | 2026-10-18 | 報告書§38を反映：学習契約の照合（K1）、epoch完了の境界でのresume・保存項目・復元の順序（K2）、seedで変わる部分の限定（K4）、許可key集合と想定外keyでの停止・artifactのkey集合が未確認であること（§38.3）、seedの導出式・生成順序の版の固定（§38.3）。監査上の補正（§9）とユーザーが決める選択肢（§10）を分けた。S2-6を追加 |
