---
name: crosswind-candidate-search
description: comma2k19 で横風イベント候補を探した結果 (2026-11-10)。最有力は Civic 07-10 北向き、次点 RAV4 11-11 オフショア風。勾配との切り分け方
metadata:
  type: project
---

out/crosswind/xwind_search/README.md に記録 (Civic + RAV4 の両方)。

- 最有力: Civic 2018-07-10 北向き seg26–32。舵を風上に当て続けた残差が、進行方向の反転で符号も逆転した (差 +0.155 m/s²、強風 7 ドライブで最大)
- 次点: RAV4 2018-11-11 seg17–21。北東のオフショア風 (Camp Fire の時期、OAK 突風 25 kt)。ただしドライブ全体の偏りは、ほかのドライブでも出る程度
- 路面の勾配との切り分け: 勾配なら e_y ≈ −κ e_a (κ = Kus v²/(L+Kus v²))、一定の横風なら e_a ≈ 0。データでも傾きは負だった
- 全地点の傾きは両車種とも横風の向きだが、有意ではない (RAV4 p 0.18)
- SFO の 1 分値は 2018-11-05 まで。それ以降は METAR だけ

**Why:** 突風の瞬間を捉えた決定的な事象はない。証拠の強さは中程度以下。
**How to apply:** 続きをやるなら、連続フレームで木の動きを見る。あるいは、風を受けやすい区間で反転の検定を広げる。[[civic-gyro-bias-drift]]
