# S5-18 CE対CE＋Diceの共有結果

[調査一覧](../README.md) / [S5-18全体報告書](../../../docs/stage5/s5-18/stage5_s5_18_summary_report.md) / [詳細報告書](../../../docs/stage5/s5-18/stage5_s5_18_report_to_policy_chat.md)

実機で生成された共有JSONの写しです（S18-6、2026-10-06）。生成側でprivacy検査を通っています。含むのは、集計値・件数・真偽値と、来歴の照合に使うhashです。hashには、checkpoint・run来歴・評価成果物・coverage等の**完全なSHA-256**と、listや役割のidentity hash・git revisionの先頭16桁があります。動画identity、alias、パスは含みません。private記録（動画別の値、alias、パスを含むもの）は、ここに置きません。実機の生成先は変更していません。

幾何診断のJSONは、実機では`shared/<label>.json`という名前です。ここでは、ほかのJSONと区別するため`geometry_<label>.json`に改名しました（内容は変えていません）。

| ファイル | 内容 | 報告書 | SHA-256 |
| --- | --- | --- | --- |
| [verify_constants.json](shared/verify_constants.json) | 幾何診断の定数（P2、K）の照合（S18-4、2-b） | 14.16 | `1a6d4e4ca9bbfcfb249fdfd509191a2018d6f6fe7254ce5a50956371d73094d2` |
| [parity_EX261005.json](shared/parity_EX261005.json) | A/B parity検査（段階3） | 15.8 | `4abb3aa7a1ced30d67e55046f0154b3ae255a2da9a7f9a1a2f5afdbc8d2e2fde` |
| [agreement_EX261005_a.json](shared/agreement_EX261005_a.json) | T案照合、arm A（段階4） | 15.9.3 | `484087183e2786df4bdaac8532c51ffd4a7021e930e86790a08a2e50d3437e38` |
| [agreement_EX261005_b.json](shared/agreement_EX261005_b.json) | T案照合、arm B（段階4） | 15.9.3 | `8db9079abd71e30d645c1e04cb7d22b6476f32a9b81efeb5fa93d78a76bf4e87` |
| [geometry_a_e05.json](shared/geometry_a_e05.json) | 幾何の副次診断、A epoch 5（段階5） | 15.10 | `91ffe41735ff30e7cd3c8aec7ba9cb0c4598c3bb7ae0d80c020d0410283a5aeb` |
| [geometry_a_e10.json](shared/geometry_a_e10.json) | 同、A epoch 10 | 15.10 | `11887eab911f266329de7578ee4ce5a3d9623e35c856769f565e116756c5883f` |
| [geometry_a_e20.json](shared/geometry_a_e20.json) | 同、A epoch 20 | 15.10 | `0f6f9e4fd22c34edac2303269871c963e21dccb1a4013a2b17f69bbf04fca914` |
| [geometry_a_e11_best.json](shared/geometry_a_e11_best.json) | 同、Aの補助best（epoch 11） | 15.10 | `30ef2658204bb55329be3432f9d1a9ad914ea3a5643e3fcc29fd344e1579cb63` |
| [geometry_b_e05.json](shared/geometry_b_e05.json) | 同、B epoch 5 | 15.10 | `18fbd29fb98dacf24d6cda8f0a8c8bbb6fd4780d9cc485a10028f294965486e1` |
| [geometry_b_e10.json](shared/geometry_b_e10.json) | 同、B epoch 10（Bの補助bestも兼ねる） | 15.10 | `0a6b27f30dde5c7e89a3d248d57701c823556eccf409b88b5a360ba1f37062f5` |
| [geometry_b_e20.json](shared/geometry_b_e20.json) | 同、B epoch 20 | 15.10 | `1a4ab1fc4f20601322479d384d33ace02b002c247b43f6d0864b0e7d1d0d962d` |
| [comparison_EX261005.json](shared/comparison_EX261005.json) | 比較CLIによる判定（段階6。機械判定`keep_ce`＝今回の事前固定基準ではCE維持） | 15.12 | `3bf075cb5a04d161abcbb52915a3b2b002c4ceb6fc8677ed110312f23ae61efb` |

学習中の集計値（epochごとのloss、AP、TP0、normalizer）は、本チャットの抽出によるもので、生成側の共有JSONではありません。報告書15.3.2・15.5.2の表に転記しました。

2026-10-19配置追記：[補助記録・失敗試行の履歴](archive/README.md)にチャット抽出JSONと停止したpreflightの空metricsを保存した。上表の生成側共有結果とは区別する。
