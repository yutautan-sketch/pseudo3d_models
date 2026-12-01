# S5-19 Contextの比較（27 run）の共有結果

[調査一覧](../README.md) / [S5-19全体報告書](../../../docs/stage5/s5-19/stage5_s5_19_summary_report.md) / [詳細報告書](../../../docs/stage5/s5-19/stage5_s5_19_report_to_policy_chat.md)

実機で生成された共有JSONの写しです。S19-11の集計（2026-12-01、session `20261201T073720Z`）と、seed 100・200のrun対応表を含みます。生成側でprivacy検査を通っています。

- 含むもの：集計値・件数・真偽値と、来歴の照合に使うhash・run名。
- 含まないもの：実動画・画像・復号可能なデータ、学習済みの重み、動画ごとの記録、動画のidentity・ファイル名・path（報告書§363.3）。
- 写しの作成時に、pathとidentityの印が無いことを確かめました。geometryのJSONにある`e_pseudo3d_reference`は表現の名前で、pathではありません。

幾何診断のJSONは、実機では`geometry/<label>.json`という名前です。ここでは`geometry_<label>.json`に改名しました（内容は変えていません）。対象は、各runの固定epoch 5・10・20（81件）と、固定epochでない補助best（24件、`_best`）です。

| ファイル | 内容 | 報告書 | SHA-256 |
| --- | --- | --- | --- |
| [comparison.json](shared/comparison.json) | 比較判定（Policy 6.3〜6.6）：判定・Q順位・同位置4組・最終選択（`selected: C0`） | §368.3 | `36d97e7dc28659d5ab5b1bf4b44bdb167399323ebf134cdb6ba95b3f0f88e76f` |
| [tables.json](shared/tables.json) | 退化の開始時点・補助best・固定epochのAP（条件×seed、D-05・D-06・J-12） | §368.4 | `897c1ff5c38a46b310f681bac0bc41ecec2759d19724a38e70d4517ed91a6890` |
| [window_disagreement.json](shared/window_disagreement.json) | window不一致の必須報告（条件×epoch×層、同位置4組） | §368.5 | `2aa85f39b10b1826c6eeb122364044ace502c0dec16c47ab6b0a577fe8ba6748` |
| [view_plan.tsv](shared/view_plan.tsv) | 27 runの対応表（run名・run root・seed・条件） | §368.2 | `04ffea2ce25aca6a8f81564fd763de21553a1ba6d6b383b88d4e394666281304` |
| [run_map_memo_seed100.json](shared/run_map_memo_seed100.json) | seed 100（memo）のrun対応表 | §360・§361 | `96e523a549552e2ff78cd3bfbdea23b12a20f4ef45181b12532669d7d8fe48ca` |
| [run_map_memo_seed200.json](shared/run_map_memo_seed200.json) | seed 200（memo）のrun対応表 | §362・§363 | `3c9f051ac93f0eef56c30fdf212d7292ce0db54492f67a40545001665d7a2875` |

## 幾何診断（105件）

| ファイル | SHA-256 |
| --- | --- |
| [geometry_C0_s042_e05.json](shared/geometry/geometry_C0_s042_e05.json) | `0c3d71a79aff037171392b6517f704125ac2a38d3218159bf65eb5cf5ec9e765` |
| [geometry_C0_s042_e10.json](shared/geometry/geometry_C0_s042_e10.json) | `6aee70b45c56e043ca6b352f73e9a6118a0f971442baa2246de1652ef3bbe612` |
| [geometry_C0_s042_e11_best.json](shared/geometry/geometry_C0_s042_e11_best.json) | `6c35c6170ee59410fa15b529493664d55b1db61ccc64a92fc54b4ec4ec6cd137` |
| [geometry_C0_s042_e20.json](shared/geometry/geometry_C0_s042_e20.json) | `77918dee3e8a47e753d3dc07fd6a052d295a24dca163dca770bac4757791a5bb` |
| [geometry_C0_s100_e05.json](shared/geometry/geometry_C0_s100_e05.json) | `2371ca5a3537f69a55e25a30fcc0e7e1bacacd311de1c167eb7bb097af6e09cb` |
| [geometry_C0_s100_e10.json](shared/geometry/geometry_C0_s100_e10.json) | `3e0a63333c49ba2cc8dc0f42924e2eaab0102eec137b28056372f8abac5969ec` |
| [geometry_C0_s100_e16_best.json](shared/geometry/geometry_C0_s100_e16_best.json) | `7b62b605e77148486cb011dae15a6992da84339e72a043e6ef3a4990e9acc44c` |
| [geometry_C0_s100_e20.json](shared/geometry/geometry_C0_s100_e20.json) | `523080790ac489d003a72ceea394645b4a3fdcf0f4465efb5a4ddc9f1d86026e` |
| [geometry_C0_s200_e05.json](shared/geometry/geometry_C0_s200_e05.json) | `470e54a3505d2e7ae70690b7d2a3f3020df643b697d78ee7b05c4930041d8e4d` |
| [geometry_C0_s200_e10.json](shared/geometry/geometry_C0_s200_e10.json) | `cb70c7bde481a1d41da4b8c56e3de5854418a6a552d7ca75e8ea4383e7d95c1a` |
| [geometry_C0_s200_e16_best.json](shared/geometry/geometry_C0_s200_e16_best.json) | `ea76de8884ad25f59939aa9f09f60f527bbcdeaadaa1a7e516144274c7d3254f` |
| [geometry_C0_s200_e20.json](shared/geometry/geometry_C0_s200_e20.json) | `05d4fde9c436a2270e30f7af9213d99d39b52c1fbb709bad91ab8befb969e435` |
| [geometry_C1-1_s042_e05.json](shared/geometry/geometry_C1-1_s042_e05.json) | `c9c48b733cf8a336a66f0a91bc4c8496b49b3935d565941bf31c4f579f7880a2` |
| [geometry_C1-1_s042_e10.json](shared/geometry/geometry_C1-1_s042_e10.json) | `314c8ffd4689d2b3e1e2a9ecbd732d845152aeeed2febb0256f5a78e53fcfd56` |
| [geometry_C1-1_s042_e17_best.json](shared/geometry/geometry_C1-1_s042_e17_best.json) | `180956fac2730a8504e57ea339bf3ba7c43f9f564426235a7adcf7c6021dae23` |
| [geometry_C1-1_s042_e20.json](shared/geometry/geometry_C1-1_s042_e20.json) | `e32ea50538df2dcf54a1d10eff2d8f8a1a9c9b71e0eaf25068a6020183cf16e2` |
| [geometry_C1-1_s100_e05.json](shared/geometry/geometry_C1-1_s100_e05.json) | `399f0168125739a24c3e18f062402d4bf63320156e72ae1954db8e0cad4e9381` |
| [geometry_C1-1_s100_e10.json](shared/geometry/geometry_C1-1_s100_e10.json) | `fcda6d9879fcc0fffe8b9cf63db4b8412e653579a2429279f9a4ad98857e7bcb` |
| [geometry_C1-1_s100_e14_best.json](shared/geometry/geometry_C1-1_s100_e14_best.json) | `346ad7abb9292447a81bd92cdcfae0adce10b5b48b3ae527c0b8bea5a76d2252` |
| [geometry_C1-1_s100_e20.json](shared/geometry/geometry_C1-1_s100_e20.json) | `4515987596bb6c524ac17b1beee24a314b4be4aa869937c61ceb7585e0eaff6c` |
| [geometry_C1-1_s200_e05.json](shared/geometry/geometry_C1-1_s200_e05.json) | `d2fbf00f2aeb6d374c85ea27ae3477779e2f9a75cde53c09fcb303c8dd967f64` |
| [geometry_C1-1_s200_e10.json](shared/geometry/geometry_C1-1_s200_e10.json) | `1734953b17c9d67852e091d07e662c6de9d77283c0045d01d3e6c950a1df8240` |
| [geometry_C1-1_s200_e13_best.json](shared/geometry/geometry_C1-1_s200_e13_best.json) | `242eec8686541130862fcd59df5f086aa3786bbe4ea97e86b1b0d6b394f66fc9` |
| [geometry_C1-1_s200_e20.json](shared/geometry/geometry_C1-1_s200_e20.json) | `60c6d2365f19716b39d067e8ef921fbc2c07206d30cdf3f2255ed43059facad4` |
| [geometry_C1-2_s042_e05.json](shared/geometry/geometry_C1-2_s042_e05.json) | `58fb6a3c689c4db4ee16d3551ce24af7b627c8af9981a3bc7deab4d0a98528cd` |
| [geometry_C1-2_s042_e10.json](shared/geometry/geometry_C1-2_s042_e10.json) | `322c5ef7bce49a68640ce9ffef6c503b2dc8b2a1983cb3cdf856002b018bd67f` |
| [geometry_C1-2_s042_e16_best.json](shared/geometry/geometry_C1-2_s042_e16_best.json) | `9441366480937ca5d239293fe955d721462f2c6c3c30a3a5fcded99341bd9d3f` |
| [geometry_C1-2_s042_e20.json](shared/geometry/geometry_C1-2_s042_e20.json) | `210627fedd453d298c3ac51c79397cc1f5c5fdbe50c257155f59d8c3448f7aa6` |
| [geometry_C1-2_s100_e05.json](shared/geometry/geometry_C1-2_s100_e05.json) | `3022303233bdbaf7c86adcfb5ba836e835fb6ccc08f43daf37a6721f7ce542db` |
| [geometry_C1-2_s100_e10.json](shared/geometry/geometry_C1-2_s100_e10.json) | `ae184f3ead2f4dc3e030e8b58b4873125b28691e703805ef54791363ea2e0f9d` |
| [geometry_C1-2_s100_e14_best.json](shared/geometry/geometry_C1-2_s100_e14_best.json) | `5b632ae21e4d17512246b480bcbd4915f22146dd387842ad0f55615f8a64dd79` |
| [geometry_C1-2_s100_e20.json](shared/geometry/geometry_C1-2_s100_e20.json) | `82448bda458ab954f3c915788a828452cb5c63f9d20444e5155b977673f0008e` |
| [geometry_C1-2_s200_e05.json](shared/geometry/geometry_C1-2_s200_e05.json) | `a76b19c073063514de355018752eedae41073ad0561242d30b463a03059e6541` |
| [geometry_C1-2_s200_e10.json](shared/geometry/geometry_C1-2_s200_e10.json) | `00fb677a3b1e9d1d866462dce02f62d527d444b5e341768116dc40504ef6b7bc` |
| [geometry_C1-2_s200_e13_best.json](shared/geometry/geometry_C1-2_s200_e13_best.json) | `341bf0c411dd0cfe94e84c75ca0af07ee5e5f9561c1fb2191143a5ffc35f4799` |
| [geometry_C1-2_s200_e20.json](shared/geometry/geometry_C1-2_s200_e20.json) | `50be6b59b4edd1ab7317da93b82c230a31fd921dbb51620e3324c844234df251` |
| [geometry_C1-3_s042_e05.json](shared/geometry/geometry_C1-3_s042_e05.json) | `3a978b9f79955a509dc0670a47f57b6f8a1994c7ffb603c550986b86d8538544` |
| [geometry_C1-3_s042_e10.json](shared/geometry/geometry_C1-3_s042_e10.json) | `25a088092bd49904fa19ac15a581d43e3e96085f0fbeff8d2b6e0086791de995` |
| [geometry_C1-3_s042_e11_best.json](shared/geometry/geometry_C1-3_s042_e11_best.json) | `d107c804a1391ecfb849daab948556f14cc9fe7ad85540f8c43821cdd7ef98bd` |
| [geometry_C1-3_s042_e20.json](shared/geometry/geometry_C1-3_s042_e20.json) | `a4f72820dd9db79ce64816cfc272bcc1a1704effe689f40095d796d5972658e7` |
| [geometry_C1-3_s100_e05.json](shared/geometry/geometry_C1-3_s100_e05.json) | `9a420d40987faa3d3a3bc87775bdafbde2e3538687451fedea866377d6d97e9e` |
| [geometry_C1-3_s100_e10.json](shared/geometry/geometry_C1-3_s100_e10.json) | `82193116b8db86d0da03ea84c23bd43bb3747fe89a804b4e6fc62aa599f60255` |
| [geometry_C1-3_s100_e13_best.json](shared/geometry/geometry_C1-3_s100_e13_best.json) | `a0fa356d0e9136c76d1881f8603b631a70e60ff6a87fe3c39edfe3aeda107cd9` |
| [geometry_C1-3_s100_e20.json](shared/geometry/geometry_C1-3_s100_e20.json) | `0f52c64e6ea7263709ff4688dcb117158f7623be4acdcf202362ace938147232` |
| [geometry_C1-3_s200_e05.json](shared/geometry/geometry_C1-3_s200_e05.json) | `638c0756196ced1729e19d078aa419d09fa3c312a1c3fe7220ef6b22396ddf5e` |
| [geometry_C1-3_s200_e10.json](shared/geometry/geometry_C1-3_s200_e10.json) | `0aa6dd35532b0ad9e3e6857e2ecc037633ee4afc081bfbe42d52944009940388` |
| [geometry_C1-3_s200_e16_best.json](shared/geometry/geometry_C1-3_s200_e16_best.json) | `dbd32cc3426802a175dcac94930eac3f8c0dffd7258c8d1c1090fabdf7c597a1` |
| [geometry_C1-3_s200_e20.json](shared/geometry/geometry_C1-3_s200_e20.json) | `7332658580904dba2a925ed3d06dd130dbf9479ba816afcd73ba581130c4a92b` |
| [geometry_C1-4_s042_e05.json](shared/geometry/geometry_C1-4_s042_e05.json) | `ba4b5854cc2561584c92e1ba0b8d0f1cb5ed65a4dcf4586f051881375937b8d6` |
| [geometry_C1-4_s042_e10.json](shared/geometry/geometry_C1-4_s042_e10.json) | `3158860a6c1aaa191b86043a1b822bfb1cbb1c47e33e6fceb90a4716e4740043` |
| [geometry_C1-4_s042_e17_best.json](shared/geometry/geometry_C1-4_s042_e17_best.json) | `b5807c1d00aac00ced6b41cbc538fa804d71c78cc32ba6891e41735ca6d600cb` |
| [geometry_C1-4_s042_e20.json](shared/geometry/geometry_C1-4_s042_e20.json) | `e6d7b64996e36c4cc96e5ccddeb2f4e532d8da411d366847b073dfc4c7bd6a91` |
| [geometry_C1-4_s100_e05.json](shared/geometry/geometry_C1-4_s100_e05.json) | `929afe4591b2380e62c47eda53734745c6e328b5277ef997860e907937aff4e3` |
| [geometry_C1-4_s100_e10.json](shared/geometry/geometry_C1-4_s100_e10.json) | `773e9fc727e949b6508eee57778fe13abb56378e169968b11e4090a7b3d844ea` |
| [geometry_C1-4_s100_e20.json](shared/geometry/geometry_C1-4_s100_e20.json) | `f52301c71107aafd8a8b251839accda18406cf715db83b1dfd8c303229830a58` |
| [geometry_C1-4_s200_e05.json](shared/geometry/geometry_C1-4_s200_e05.json) | `b6cc28e86701713cc1ecf36e4facb1344acd3f224d186447c329cfed970165f8` |
| [geometry_C1-4_s200_e10.json](shared/geometry/geometry_C1-4_s200_e10.json) | `a6fec4745861bc571307faec8771a3afe34bf17eb324e5e26a33ce0a8c92f90d` |
| [geometry_C1-4_s200_e13_best.json](shared/geometry/geometry_C1-4_s200_e13_best.json) | `a2cd60669e5520a16b5ff9585162c79ddce7dd15d22bb69af8ecaa10967b507e` |
| [geometry_C1-4_s200_e20.json](shared/geometry/geometry_C1-4_s200_e20.json) | `be14ae6dd8d7e99ca80cd12167630c9311d6c32285991fb3a3e6f3380c20f920` |
| [geometry_C2-1_s042_e05.json](shared/geometry/geometry_C2-1_s042_e05.json) | `154ebab07e191526c8d14a41b0758cc7b8ece617064a8196a41a6e7313724c3f` |
| [geometry_C2-1_s042_e10.json](shared/geometry/geometry_C2-1_s042_e10.json) | `1b48159334ada9027d761a655771572931805a64c457f9954eb95863ddb8cc2a` |
| [geometry_C2-1_s042_e14_best.json](shared/geometry/geometry_C2-1_s042_e14_best.json) | `fff5de305ece83c73607865338d49c4efc4c878addbf225b0480c3b06a35c495` |
| [geometry_C2-1_s042_e20.json](shared/geometry/geometry_C2-1_s042_e20.json) | `b6acb13d50231a75675149bfd9283fdafe86b84b3487c8da64e12ee223299078` |
| [geometry_C2-1_s100_e05.json](shared/geometry/geometry_C2-1_s100_e05.json) | `e1a3214ee5adf2e53e0bb598766ddc63b826f829ccc572fb58210b7512b76c2f` |
| [geometry_C2-1_s100_e10.json](shared/geometry/geometry_C2-1_s100_e10.json) | `651eb779a22f1ae203dc80e5ccf45716732c33be354d37f44c625d06475ed99f` |
| [geometry_C2-1_s100_e16_best.json](shared/geometry/geometry_C2-1_s100_e16_best.json) | `6824ea4f8bfb1a7c2fc5d8542d347404e983a3e202f756c15969bb84b7f814b3` |
| [geometry_C2-1_s100_e20.json](shared/geometry/geometry_C2-1_s100_e20.json) | `ff419c635138b098b38823fa62ca05c0677cdeb870401feb2b3d7faed13e8882` |
| [geometry_C2-1_s200_e05.json](shared/geometry/geometry_C2-1_s200_e05.json) | `3bd67e22d45e634a4c8cfcd91013890cd553793d7c2073408ccf760fcaedbe76` |
| [geometry_C2-1_s200_e10.json](shared/geometry/geometry_C2-1_s200_e10.json) | `a172615ec77430c7d93f602fd0bc29834725b70addb730a45ee781178ddebf4c` |
| [geometry_C2-1_s200_e18_best.json](shared/geometry/geometry_C2-1_s200_e18_best.json) | `bc948dea345767762fb6d96a7c4e787dce5be80f1cb41e83664fcf9be536d025` |
| [geometry_C2-1_s200_e20.json](shared/geometry/geometry_C2-1_s200_e20.json) | `e28f4a359601bbf6e5b4abc68976d636aa227912ceed710bd26b863e2591e84b` |
| [geometry_C2-2_s042_e05.json](shared/geometry/geometry_C2-2_s042_e05.json) | `7635b6ec1e1584bd9e6b3f1e3193de23180fe898bcac3787607581a8d103253b` |
| [geometry_C2-2_s042_e10.json](shared/geometry/geometry_C2-2_s042_e10.json) | `e1722070e111fff65e5514f6d58dab2c27205503d3f0354738cf9813da557bae` |
| [geometry_C2-2_s042_e17_best.json](shared/geometry/geometry_C2-2_s042_e17_best.json) | `3c710b882d9423ae3fcc2a1c94649dd09b6a7c8f3cc97d7b827add026537deca` |
| [geometry_C2-2_s042_e20.json](shared/geometry/geometry_C2-2_s042_e20.json) | `05bc5bc17567aaa938f0baae094c58d1f8ce92e6c4e1d7a4ee40d5947aaa86b3` |
| [geometry_C2-2_s100_e05.json](shared/geometry/geometry_C2-2_s100_e05.json) | `289d2b52d494aceeb299629f931653a2e99e87bee4cc9dfeaee8a576d43c40bf` |
| [geometry_C2-2_s100_e10.json](shared/geometry/geometry_C2-2_s100_e10.json) | `5b8ead6becfa4bfdfadb76492aa774736d3185a9a64ce4950fed8b39b73b0e25` |
| [geometry_C2-2_s100_e20.json](shared/geometry/geometry_C2-2_s100_e20.json) | `cd5648ac9bf2efd4d8f1cd73069d233b8e3457f6f9df01872ea3079a8623a37e` |
| [geometry_C2-2_s200_e05.json](shared/geometry/geometry_C2-2_s200_e05.json) | `fcab7d696fde2aadaf5b6bbadc6672de78312f78e3e68389f5d4b9b285c3e4e7` |
| [geometry_C2-2_s200_e10.json](shared/geometry/geometry_C2-2_s200_e10.json) | `4b2a5c16bd4e83cd9c6bf69845b556284931b8ae55348c2c6281a1ab60d4ad0e` |
| [geometry_C2-2_s200_e12_best.json](shared/geometry/geometry_C2-2_s200_e12_best.json) | `cfa4cabd27f710568cf577172f5a853dbd805b1977e8f89b4c7545581b2a5f7b` |
| [geometry_C2-2_s200_e20.json](shared/geometry/geometry_C2-2_s200_e20.json) | `f546cd502056ee6dc8b964406e6d6de27a6e2d37d6b68b5638af86deb533a3bb` |
| [geometry_C2-3_s042_e05.json](shared/geometry/geometry_C2-3_s042_e05.json) | `8560f2535184ff1a82e9fe4a7b7741bb893efe1a9f87bedd45e5baa02e375f1d` |
| [geometry_C2-3_s042_e06_best.json](shared/geometry/geometry_C2-3_s042_e06_best.json) | `2f216e39639a2ea65249a7d1ac68e3726aee0b1c616fb287285284cc0a0545ec` |
| [geometry_C2-3_s042_e10.json](shared/geometry/geometry_C2-3_s042_e10.json) | `8254363dc62e0dd1a2fad19b68bdcd1f79a997ae4c7e85cb0e3f6ecc01c53eda` |
| [geometry_C2-3_s042_e20.json](shared/geometry/geometry_C2-3_s042_e20.json) | `ad3146d41d616569c8d53f8e6b4f9d098bae4e49f63b25ab45ede3676d5b60c5` |
| [geometry_C2-3_s100_e05.json](shared/geometry/geometry_C2-3_s100_e05.json) | `3adb7c0e1e1137087b2c3b7ab4229751825b0c827c61da5178addee9c519cffd` |
| [geometry_C2-3_s100_e10.json](shared/geometry/geometry_C2-3_s100_e10.json) | `a3c8e2b0a9b458b391aacce3bb681a99f80fec42707e650777fdfdd19ef3b039` |
| [geometry_C2-3_s100_e20.json](shared/geometry/geometry_C2-3_s100_e20.json) | `66dde700421c89d4c9e7c0cb9fd03387b9d06ad26770ac2b35af7a4ed912ac92` |
| [geometry_C2-3_s200_e05.json](shared/geometry/geometry_C2-3_s200_e05.json) | `467960ef9a855873844dd6a99249065f797280ab16b0a14bcb1e889b98064bc3` |
| [geometry_C2-3_s200_e10.json](shared/geometry/geometry_C2-3_s200_e10.json) | `fde184e7604a3ddb707c2a2907a6d79553841fda8cf615c3e028a1ad88a74c36` |
| [geometry_C2-3_s200_e13_best.json](shared/geometry/geometry_C2-3_s200_e13_best.json) | `c62403ea0c5c905d9ddfc9c9d1c81a46eb4f7059945cb40f663773315531930b` |
| [geometry_C2-3_s200_e20.json](shared/geometry/geometry_C2-3_s200_e20.json) | `b227e902c1680d2ebd8318827a953a37b4b14d5c4fc3865a9501ad42c2f25f95` |
| [geometry_C2-4_s042_e05.json](shared/geometry/geometry_C2-4_s042_e05.json) | `14910df0c7fbaac7d139fc17746daf78b32d31a5beeb9203263860940b5daf46` |
| [geometry_C2-4_s042_e10.json](shared/geometry/geometry_C2-4_s042_e10.json) | `cab4f32a4928693d39fbb9959fa5ab7c8b93a8c0fcc72ca03e7a50983961fccf` |
| [geometry_C2-4_s042_e17_best.json](shared/geometry/geometry_C2-4_s042_e17_best.json) | `7928b63438720654c2fae9435a0c05c3ff4506f11ac5ead3ac2c778cc327dfd0` |
| [geometry_C2-4_s042_e20.json](shared/geometry/geometry_C2-4_s042_e20.json) | `87969cb81ab40813dccdd0feb8197d293aa3b05d1c1ccf9bb19901ff143faab2` |
| [geometry_C2-4_s100_e05.json](shared/geometry/geometry_C2-4_s100_e05.json) | `9ee73b655d4a156416d33860f5733b7e128bd82e0ed84ff9a46244d159cec0ac` |
| [geometry_C2-4_s100_e10.json](shared/geometry/geometry_C2-4_s100_e10.json) | `623a302fd2a3001bfef9a2fb4684e7832853cd638f152a53f5f4013492104ec7` |
| [geometry_C2-4_s100_e14_best.json](shared/geometry/geometry_C2-4_s100_e14_best.json) | `af622b4921c98c092e70941e9139b7a2b265173ee85addbad8c565a6c7974216` |
| [geometry_C2-4_s100_e20.json](shared/geometry/geometry_C2-4_s100_e20.json) | `b1f6e63d2c2f61d2100fb124c0630820f1312cd6f6c185107bf27ac16b98721b` |
| [geometry_C2-4_s200_e05.json](shared/geometry/geometry_C2-4_s200_e05.json) | `80bfa9c4beb54099c59f33610f6bb07a032e35cbf6bcf63f7df348b7d711ca99` |
| [geometry_C2-4_s200_e10.json](shared/geometry/geometry_C2-4_s200_e10.json) | `b07129119f7859b4afb34fc5aaf0f41c2fd4dfc00e3cbbbe97d710d4183e3a7f` |
| [geometry_C2-4_s200_e16_best.json](shared/geometry/geometry_C2-4_s200_e16_best.json) | `0ec4e4824024145cd0b4d7c630d4cbd7cafaf2b1a7fe61516502ed9816dccf4e` |
| [geometry_C2-4_s200_e20.json](shared/geometry/geometry_C2-4_s200_e20.json) | `7a44d61cae18c35b34806dd4bd43a6b469f45d026e01e36c38b895e6bd608328` |
