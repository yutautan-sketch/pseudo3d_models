# S5-19-0 受領・配置・クローズ記録

| 項目 | 内容 |
| --- | --- |
| 作成日・最終更新日 | 2026-10-19 |
| 状態 | 調査・仕様策定完了／クローズ。総括管理へ受領・反映済み |
| 元資料 | `.tmp/packages/s5_19_0_final_handoff_20261018.zip`（2026-10-18提出版） |
| ZIP SHA256 | `a4d77d71517e984fecdd2859a855c7c2dd3c7bb2c3d8eebb99801f8670c509a9` |
| 完了範囲 | S5-19-0 Step 1〜6の実装前調査・仕様策定 |
| 後続 | S5-19本番の実装・検証・正式学習。未着手 |

## 現在の文書と優先関係

- 仕様の正本：[Policy](stage5_s5_19_policy.md)。調査管理書v1.74、検証仕様版5、資源計画版3、実施計画版4を対応版として使う。
- 結論と未確認事項：[総括報告](stage5_s5_19_0_report_to_policy_chat.md)。実装担当の入口：[実装引継ぎ](stage5_s5_19_implementation_handoff.md)。全体の進捗：[改修管理記録](../stage5_revision_management_record.md) D-044。
- [提出時README](README.md)と同梱文書の「未送信・未受入」は2026-10-18の作成時点の記録。本記録により総括への受領・文書反映を記録する。新しい実装チャットへの引継ぎ・本番作業はこれから。
- `references/`は当時の根拠資料。旧依頼書、返却時点の管理書、旧ZIP・`.tmp/s5_19_0_codex_static_handoff_20261013/`の候補値や未決表記は現行仕様を上書きしない。旧S6-2原案の確定内容はPolicy §7.2を参照する。

## 配置と来歴

ZIPの全28ファイルを本ディレクトリへ展開し、相対構造・内容をそのまま保存した。[SHA256SUMS.txt](SHA256SUMS.txt)は提出時の27ファイルに対する検証用であり、本受領記録と既存の旧調査依頼書は対象外。ZIP CRCと27ファイルのSHA256一致を確認した。

- 直下：現行Policy、調査管理書、総括報告、実装引継ぎ、検証・資源・実施計画、予定CSV、整合監査記録。
- `references/implementation_return/`：返却時点の静的監査報告とR-1/R-2共有結果。
- `references/r3/`：R-3計画、自己検査転記、2回分の実行記録。初回のneeds_reviewも履歴として保持。
- `references/upstream/`、`references/original_request/`：上位文書・旧依頼のスナップショット。これらの相対パスや作業環境表記は当時の記録であり、現行入口には上記の正本文書を使用する。

元ZIPは転送証跡として`.tmp/packages/`に保持し、Gitには展開した文書・共有記録を登録する。提出元環境のsources/outputsやAGENTS.mdに関する説明は提出元での作業履歴である。

## 管理側の引継ぎ事項

初回比較はC0＋C1-1〜4＋C2-1〜4、seed42/100/200、各20epochの27run・540epoch。C1/C2は自己windowを含む。M-1でfull-gradientを維持し、必要な学習回数の増加に伴う時間予算の問題が生じた場合にM-3を別途検討する。

既存R-1〜R-3、理論概算、本番検証は別の根拠として扱う。全9条件の成立・contextによる性能改善は未確認。初期9epochも正式結果であり、予算確認後は同じrunをresumeする。実行予定CSVの36区間は27runで、全行planned。

後続は本番実装とV0静的確認の具体化、V1〜V3の43検証、R-4対象・読取り範囲・上限の固定、実測資源予算の確認、正式学習の順。今回の受領・文書配置・コミットは、本番実装・GPU実行・privateデータ読取り・学習開始の承認を追加しない。internal_testの封印を継続する。

## 同日追記：一時資料の整理

旧`.tmp/`資料を[移動対応表](../maintenance/20261019_tmp_relocation.json)に従って整理した。旧仕様・原案は[履歴案内](archive/static_handoff_20261013/README.md)、最終版と完全一致する複製は`.tmp/archive/duplicates/`、保守履歴は`.tmp/maintenance/`へ移動。提出原文とSHA256SUMSは変更していない。
