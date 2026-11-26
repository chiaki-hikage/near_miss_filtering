---
name: comma1m-localizer-columns
description: comma1M の localizer の非公開列の意味をデータで確かめた結果 (姿勢・角速度・加速度)。横風の探索では候補が見つからなかった
metadata:
  type: project
---

2026-11-10 に確認 (out/crosswind/c1m_search/verify_cols.csv、40 セグメント)。

- 3:7 は姿勢の四元数 Hamilton [w,x,y,z]、車体→ECEF (前方軸と速度の向きの cos 1.000)
- 10:13 は車体の角速度 [rad/s] (上下軸の成分と進路の変化率の相関 0.975)
- 19:22 は車体 (前・右・下) の加速度。ただし y = −v·r と相関 −0.999 で、推定値とみられ、独立した観測にはならない
- 絶対時刻・舵角は無い

横風の探索 (橋・海沿い 72 回の通過) では、横風と言える候補は 0 件。上位は落下物の回避 (Gandy Bridge)、車線変更、GPS の遮蔽 (鋼製トラス) だった。

**Why:** docs/comma1M.md は「公開仕様の 2 列しか使わない」としている。それ以外の列はこの検証を根拠に使う。
**How to apply:** comma1M で β を使うときは、旋回の幾何の分 (≈1.87 m·r/v) を引き、鋼製の橋やトンネルの区間を疑う。[[crosswind-candidate-search]]
