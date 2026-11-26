---
name: toyota-slip-flag-expansion
description: Toyota 4 車種への slip_warn/ABS/VSC 横展開の検証結果 (2026-09-16 完了) と、車種ごとに異なる点
metadata: 
  node_type: memory
  type: project
  originSessionId: 34e33346-227d-446c-a6a7-3a98c80afe76
  modified: 2026-09-16T00:34:28.241Z
---

2026-09-16、符号補正を有効にした 4 車種 (RAV4 / Corolla / Prius / Highlander TSS2、計 587 h・35,226 セグメント) の再検証が完了。**0x226 (ABSACT/VSCACT) / 0x3B7 (SLIP_WARN) のビット定義は RAV4 から借用してよい**と判断した。判定 28 項目中 27 が○。

- 唯一の× は Highlander の「ABS は制動中に出る」76% (基準 80%)。ビットの意味の問題ではない: n=37 で 95%CI 60〜87%、RAV4 との差も Fisher p=0.29。同種の「ブレーキスイッチなしの ABS」は RAV4 にも 15% ある。基準 80% が n=37 に対して厳しすぎる。
- 符号補正の効果: Highlander の ax vs Δv 相関が補正前ほぼ 0 → 0.792。「ABS は強い減速を伴う」も 40% → 68% で基準を満たした。
- 結果は out/validate_slip_flags_v2/ (report.json と車種別 runs/control/values/sanity)。

**Why:** 借用ビットの妥当性はこの検証でしか担保できない。判定基準 (report_slip_flag_validation.py の CRITERIA) は RAV4 実測に合わせた値で、件数が少ない車種では下振れする。

**How to apply:** 新しい Toyota 系車種を足すときは同じ 2 本 (validate_slip_flags.py → report_slip_flag_validation.py) を回す。n が小さい項目の× は信頼区間を見てから判断する。報告は日本語 [[answer-in-japanese]]。関連: [[toyota-kinematics-startup-rail]]、[[highlander-slip-warn-7]]。
