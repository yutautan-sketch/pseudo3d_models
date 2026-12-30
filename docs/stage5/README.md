# Stage5 文書案内

現在の判断・優先順位は[改修管理記録](stage5_revision_management_record.md)、数値的根拠は[訓練・評価レポート](stage5_pointnext_s_training_evaluation_report.md)を参照してください。各ステップの依頼・報告には当時の状態も含まれます。

運用は**総括管理チャット1つ＋各ステップの実装チャット**とします（管理記録D-038）。
Step 0の担当開始には[実装依頼書](s5-16/stage5_step0_implementation_handoff.md)、
残務・管理返信・実行結果には[Step 0報告書](s5-16/stage5_step0_report_to_policy_chat.md)を使用します。

## S5-20（調査・議論の開始）

[新チャット開始プロンプト](s5-20/stage5_s5_20_research_chat_prompt.md)。プロジェクト内チャットで公開GitHub資料を読み、20a〜20cの目的・target・座標契約・評価計画を再検討する。実装・GPU・学習・封印解除の実行承認とは区別する。

## S5-19.2（2026-12-30クローズ）

[Policy](s5-19.2/stage5_s5_19_2_investigation_policy.md)／[報告書](s5-19.2/stage5_s5_19_2_report_to_policy_chat.md)／[Webビューア計画](s5-19.2/stage5_s5_19_2_web_viewer_plan.md)／[Macの手順書](s5-19.2/stage5_s5_19_2_web_viewer_guide.md)。中間特徴と保存済み予測を、ユーザーのMacで3D表示する小規模な独立調査。

- **目視調査（受け入れ済み）：** 3動画の中間特徴を見た結果は、報告書§11〜12。
- **自由閲覧のWebビューア：** validation 18動画について、C0・C1-1の保存済み予測18条件と、C0・seed 42・epoch 10の特徴4層を選んで見られる。ほかのモデルの特徴はない。
- **保持：** Macの実データの保持期間は未定で、ユーザーが決める。画面・配列・動画別の値は共有しない。
- S5-19.1のクローズとC0保持を維持する。S5-20の実行開始・production採用・封印解除は別承認。

## S5-19.1（2026-12-29クローズ）

[Policy版11](s5-19.1/stage5_s5_19_1_investigation_policy.md)／[調査報告書](s5-19.1/stage5_s5_19_1_report_to_policy_chat.md)§45・49・50／[診断計画](s5-19.1/stage5_s5_19_1_3_diagnostic_plan.md)。案A採用によりC0を保持してS5-20の計画準備へ復帰。基礎性能の課題とcontext再評価の可能性を引き継ぐ。実行開始・封印解除は別承認。

## 全体管理・共通資料

- [FILES.md](FILES.md)：Stage5 File Layout
- [TRAINING_IMPROVEMENT_PLAN.md](TRAINING_IMPROVEMENT_PLAN.md)：Stage 5 学習改善方針
- [data_construct.md](data_construct.md)：Stage 5評価出力構成
- [stage5_edit_prompt.md](stage5_edit_prompt.md)：stage5_edit_prompt
- [stage5_pointnext_s_training_evaluation_report.md](stage5_pointnext_s_training_evaluation_report.md)：Stage 5 PointNeXt-S学習・評価調査報告
- [stage5_revision_management_record.md](stage5_revision_management_record.md)：Stage 5 全体改修・管理記録

## S5-08-09

- [stage5_overlap_aggregation_handoff_prompt.md](s5-08-09/stage5_overlap_aggregation_handoff_prompt.md)：Stage 5 overlap aggregation検証・実装チャット引継ぎプロンプト
- [stage5_overlap_aggregation_implementation_policy.md](s5-08-09/stage5_overlap_aggregation_implementation_policy.md)：実装事項A: overlap probability / aggregation checker 実装方針記録
- [stage5_report_to_policy_chat.md](s5-08-09/stage5_report_to_policy_chat.md)：Stage5 実装事項A・B 完了報告（2026-09-10）

## S5-10

- [stage5_message_to_implement_chat.md](s5-10/stage5_message_to_implement_chat.md)：Stage 5 S5-10: BatchNorm recalibration診断
- [stage5_s5_10_recovery_handoff_prompt.md](s5-10/stage5_s5_10_recovery_handoff_prompt.md)：Stage 5 S5-10 実装復旧・継続用引き継ぎプロンプト
- [stage5_s5_10_report_to_policy_chat.md](s5-10/stage5_s5_10_report_to_policy_chat.md)：Stage 5 S5-10 完了報告: BatchNorm recalibration診断

## S5-11

- [stage5_s5_11_groupnorm_implementation_handoff_prompt.md](s5-11/stage5_s5_11_groupnorm_implementation_handoff_prompt.md)：Stage 5 S5-11: GroupNorm normalization比較 実装引き継ぎプロンプト
- [stage5_s5_11_report_to_policy_chat.md](s5-11/stage5_s5_11_report_to_policy_chat.md)：Stage 5 S5-11 完了報告: GroupNorm normalization比較

## S5-12

- [stage5_s5_12_label_policy_implementation_handoff_prompt.md](s5-12/stage5_s5_12_label_policy_implementation_handoff_prompt.md)：Stage 5 S5-12: GroupNorm固定Label Policy Ablation 実装引き継ぎプロンプト
- [stage5_s5_12_report_to_policy_chat.md](s5-12/stage5_s5_12_report_to_policy_chat.md)：Stage 5 S5-12 完了報告: GroupNorm固定Label policy ablation

## S5-13

- [stage5_s5_13_class_weight_ablation_implementation_request.md](s5-13/stage5_s5_13_class_weight_ablation_implementation_request.md)：Stage 5 S5-13: GroupNorm固定Class Weight Ablation 実装依頼書
- [stage5_s5_13_report_to_policy_chat.md](s5-13/stage5_s5_13_report_to_policy_chat.md)：Stage 5 S5-13: GroupNorm固定Class Weight Ablation 報告書
- [stage5_s5_13_supplement_implementation_handoff.md](s5-13/stage5_s5_13_supplement_implementation_handoff.md)：Stage 5 S5-13補足: Threshold-free診断と中間Class Weight確認 実装引き継ぎ
- [stage5_s5_13_supplement_report_to_policy_chat.md](s5-13/stage5_s5_13_supplement_report_to_policy_chat.md)：Stage 5 S5-13補足: Threshold-free診断と中間Class Weight確認 報告書

## S5-14

- [stage5_s5_14_report_to_policy_chat.md](s5-14/stage5_s5_14_report_to_policy_chat.md)：Stage 5 S5-14: 座標依存・Frame-level・Overlap Exposure診断 報告書
- [stage5_s5_14_step_h4_parity_boundary_case_decision_request.md](s5-14/stage5_s5_14_step_h4_parity_boundary_case_decision_request.md)：Stage 5 S5-14 Step H4: Parity Gate境界ケースの扱いに関する判断依頼
- [stage5_s5_14_structural_diagnostics_implementation_handoff.md](s5-14/stage5_s5_14_structural_diagnostics_implementation_handoff.md)：Stage 5 S5-14: 座標依存・Frame-level・Overlap Exposure診断 実装依頼書
- [stage5_s5_14_supplement2_report_to_policy_chat.md](s5-14/stage5_s5_14_supplement2_report_to_policy_chat.md)：Stage 5 S5-14補足2: 座標変換診断（prediction equivariance） 報告書
- [stage5_s5_14_supplement_implementation_handoff.md](s5-14/stage5_s5_14_supplement_implementation_handoff.md)：Stage 5 S5-14補足: 点密度補正と動画別・時間別再集計 実装依頼書
- [stage5_s5_14_supplement_report_to_policy_chat.md](s5-14/stage5_s5_14_supplement_report_to_policy_chat.md)：Stage 5 S5-14補足: 点密度補正と動画別・時間別再集計 報告書

## S5-15

- [stage5_prediction_frame_visualization_implementation_handoff.md](s5-15/stage5_prediction_frame_visualization_implementation_handoff.md)：Stage 5: 予測positiveのフレーム画像可視化 実装依頼書
- [stage5_s5_15_report_to_policy_chat.md](s5-15/stage5_s5_15_report_to_policy_chat.md)：Stage 5 S5-15: 回転augmentation短期比較・R0 50 epoch評価 終了報告書
- [stage5_s5_15_rotation_augmentation_implementation_handoff.md](s5-15/stage5_s5_15_rotation_augmentation_implementation_handoff.md)：Stage 5 S5-15: 回転augmentation比較と段階的学習 実装依頼書

## S5-16

- [stage5_s5_16_implementation_handoff.md](s5-16/stage5_s5_16_implementation_handoff.md)：Stage 5 S5-16: 汎化不足への改善方針策定と限定比較 ハンドオフ
- [stage5_s5_16_to_s5_20_policy_chat_transfer.md](s5-16/stage5_s5_16_to_s5_20_policy_chat_transfer.md)：Stage 5: S5-16〜S5-20 総括管理チャットへの引き継ぎ
- [stage5_step0_report_to_policy_chat.md](s5-16/stage5_step0_report_to_policy_chat.md)：S5-16文書同期・Step 0残務と受入記録
- [stage5_step0_implementation_handoff.md](s5-16/stage5_step0_implementation_handoff.md)：Step 0の分割・封印・train_core専用weight・メタ情報確認の実装依頼

- [stage5_s5_16_step0_2b_confirmation_request.md](s5-16/stage5_s5_16_step0_2b_confirmation_request.md)：S5-16 Step 0: 工程2b（分割確定・封印）実施の確認依頼
- [stage5_s5_16_step0_acceptance_request.md](s5-16/stage5_s5_16_step0_acceptance_request.md)：S5-16 Step 0: 完了受入の依頼（S0-7）
- [stage5_s5_16_step0_fl_premise_decision_request.md](s5-16/stage5_s5_16_step0_fl_premise_decision_request.md)：S5-16 Step 0: FL参照値の前提相違と層化変数の判断依頼
- [stage5_s5_16_step0_stratification_spec_proposal.md](s5-16/stage5_s5_16_step0_stratification_spec_proposal.md)：S5-16 Step 0: 層化専用量の仕様（9.2.8への回答、確定版）
- [Step 0前提確認の参照資料](../../research/stage5/s5-16/README.md)：FL値の由来確認に使った原本スクリプト

## S5-17

- [stage5_s5_17_summary_report.md](s5-17/stage5_s5_17_summary_report.md)：S5-17全体報告書。成果・結果・解釈・限界、S5-20で必要となる情報、記録ファイル一覧（クローズ時点のまとめ）。
- [stage5_s5_17_implementation_management.md](s5-17/stage5_s5_17_implementation_management.md)：現行の実装・検証方針、ステップ、実行条件と状態。
- [stage5_s5_17_report_to_policy_chat.md](s5-17/stage5_s5_17_report_to_policy_chat.md)：提案・判断・修正・実行結果・依頼の履歴。

- [stage5_s5_17_implementation_handoff.md](s5-17/stage5_s5_17_implementation_handoff.md)：新規実装チャット向け依頼書。Step 0確定事項、H17-1再設計、封印・入力契約、初回報告と実行条件。

- [S5-17共有JSON](../../research/stage5/s5-17/README.md)：監査・登録・幾何診断・補完集計

## S5-18

2026-10-07クローズ（[管理側の最終受入](s5-18/stage5_s5_18_report_to_policy_chat.md)）。S5-19の現行状況は下記S5-19を参照。

- [stage5_s5_18_summary_report.md](s5-18/stage5_s5_18_summary_report.md)：S5-18全体報告書。結論（CE＋DiceはCEに対して複数の指標を改善したが事前の総合基準に届かず、S5-19の開始時点はCEを維持。機械判定`keep_ce`）、比較条件、paired結果と採否の根拠、限界、実行上の記録、S5-19への引継ぎ。
- [stage5_s5_18_implementation_management.md](s5-18/stage5_s5_18_implementation_management.md)：現行の実装・検証方針、loss仕様、採否規則、実行条件と状態。
- [stage5_s5_18_report_to_policy_chat.md](s5-18/stage5_s5_18_report_to_policy_chat.md)：提案・判断・修正・実行結果・依頼の履歴。

- [stage5_s5_18_implementation_handoff.md](s5-18/stage5_s5_18_implementation_handoff.md)：新規実装チャット向け依頼書。共通評価器の再利用改修、CE対CE＋Diceの監査・仕様提案、固定条件・初回報告・実行承認の境界。

- [S5-18共有JSON](../../research/stage5/s5-18/README.md)：定数照合・parity・T案照合・幾何診断・比較（採否）

## S5-19

最終更新：2026-12-02。**S19-11（27 runの集計・比較判定・必須報告）を受入（本番報告書§369）。結論は今回の条件でC0（Contextなし）を保持。総括・文書整合を最終確認し、S5-19全体を2026-12-02にクローズ（本番報告書§373）。S5-20開始・internal_test封印解除は別判断。**

- [stage5_s5_19_summary_report.md](s5-19/stage5_s5_19_summary_report.md)：S5-19全体報告書。結論（8つのcontext条件はすべて非悪化の不成立で不採用、C0を保持。C1-1は改善条件を満たしたが非悪化で不成立）、比較条件、経過と根拠、seed 42（M-1）とseed 100・200（memo）の経路差と来歴、時間・資源の実績、必須報告、限界、S5-20への引継ぎ。
- [S5-19共有JSON](../../research/stage5/s5-19/README.md)：比較判定・退化と補助bestの表・window不一致・対応表・幾何診断105件（hash付き）。

- [受領・配置記録](s5-19/stage5_s5_19_0_receipt.md)：現行状態、提出時点の記載との区別、来歴と配置。
- [本番実装管理書](s5-19/stage5_s5_19_implementation_management.md)／[本番報告書](s5-19/stage5_s5_19_report_to_policy_chat.md)：S19-0〜11の現行状態と判断・実装履歴。
- [現行Policy](s5-19/stage5_s5_19_policy.md)：S5-19の確定仕様の正本。
- [総括報告](s5-19/stage5_s5_19_0_report_to_policy_chat.md)／[調査管理書v1.74](s5-19/stage5_s5_19_0_research_management.md)：成果・根拠・判断履歴。
- [実装引継ぎ](s5-19/stage5_s5_19_implementation_handoff.md)：新規実装チャットの入口。
- [検証仕様版7](s5-19/stage5_s5_19_0_s6_4_verification_matrix.md)／[資源計画版5](s5-19/stage5_s5_19_0_s6_5_resource_plan.md)／[実施計画版6](s5-19/stage5_s5_19_0_s6_6_execution_plan.md)。
- [提出パッケージ案内](s5-19/README.md)／[R-3記録](s5-19/references/r3/README.md)：既存根拠。全9条件の本番成立や性能改善を証明するものではない。

- [S5-19-0調査依頼書](s5-19/stage5_s5_19_0_research_handoff.md)：調査開始時点の旧依頼。履歴資料として保持。

## 関連資料

- [Stage4 crop品質調査依頼](../stage2to4/stage4/stage5_s5_12_stage4_crop_quality_investigation_request.md)
- [Stage4 crop品質修正報告](../stage2to4/stage4/stage5_s5_12_stage4_crop_quality_correction_report.md)
- [調査成果物一覧](../../research/stage5/README.md)

## 配置・保守履歴

- [一時資料の整理・移動対応表](maintenance/README.md)：2026-10-19。旧パス、現在地、ハッシュ。
- [S5-18作業下書き](s5-18/archive/working_notes_202610/README.md)／[S5-19-0旧調査資料](s5-19/archive/static_handoff_20261013/README.md)：履歴として保存。

### S5-19.1：S5-20前の追加調査

2026-12-02：[調査ポリシー初版](s5-19.1/stage5_s5_19_1_investigation_policy.md)を作成。C0/C1-1の目視・補助幾何解析から、必要に応じて特徴利用の診断・loss再比較計画へ進む。S5-19の既定判定とクローズは維持し、S5-20への復帰条件を固定する。個別の実機実行計画・予算は未設定。
