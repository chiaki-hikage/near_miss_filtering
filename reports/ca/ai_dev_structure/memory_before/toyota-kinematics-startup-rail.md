---
name: toyota-kinematics-startup-rail
description: "Prius/Corolla の一部で 0x024 が始動直後 0.5 秒だけ飽和値 (ax=-14.67833, ay=+14.67969) を出す"
metadata: 
  node_type: memory
  type: project
  originSessionId: 34e33346-227d-446c-a6a7-3a98c80afe76
  modified: 2026-09-16T00:34:47.148Z
---

commaCarSegments の TOYOTA_PRIUS と TOYOTA_COROLLA_TSS2 の一部車両は、ルート先頭の始動直後 0.5 秒ほど 0x024 KINEMATICS に飽和値を出す。ax = -14.67833、ay = +14.67969、yaw 42〜47 °/s で、複数車両でビット単位まで同一。初期化前の無効値であって物理ではない。

- 出現: Prius ルート先頭 83 回中 68 回 (53 台)、Corolla 73 回中 13 回 (10 台)。RAV4 と Highlander は 0 件。走行中の対照窓 10 万件には 1 件も無い。
- 影響: 滑り検出 (direct slip は slip_warn=4 かつ v>=2 m/s) には出ない。急ブレーキなど加速度を使う特徴量にルート先頭を含めると偽陽性になる。2026-09-16 の検証で Prius の slip_warn=3 の「物理量を伴う 86%」はこれが作った見かけの数字だった。

**Why:** 停車中に 1.5 g の減速と 43 °/s のヨーが出るのはあり得ないのに、値が固定で綺麗なため一見もっともらしく見える。

**How to apply:** 加速度を使う処理では `|ax| > 14.6` を無効値として落とすか、ルート先頭の停車中の 0x024 を対象外にする (2026-09-16 時点で未実装)。関連: [[toyota-slip-flag-expansion]]。
