---
name: civic-gyro-bias-drift
description: comma2k19 Civic の IMU gyro は端末の gyro_bias を引いても数 deg/s ずれが残り、走行中にドリフトする。符号の確認結果も
metadata:
  node_type: memory
  type: project
  originSessionId: 34e33346-227d-446c-a6a7-3a98c80afe76
  modified: 2026-11-05T22:17:26.971Z
---

comma2k19 Civic (99c94dc769b5d96e) の信号確認 (2026-11-06、389 セグメント、out/crosswind/civic_signal_check/)。

- processed_log/IMU/gyro = gyro_uncalibrated − gyro_bias。gyro_bias は停車時にしか更新されず、走行中に残差が増える (2018-07-10 のドライブで 30 分に 0.1→1.66 deg/s)。ドライブ間では −3.6〜+1.1 deg/s。補正なしではヨー残差 (RAV4 で 0.34 deg/s) に使えない
- 補正: 走行中の (gz − global_pose 速度方位の変化率) の中央値が停車中平均と一致 (相関 0.982、差 0.034 deg/s)。方位変化率は真のヨーなので、横風の影響は消さない
- 符号: 傾きを戻したジャイロ z は右回り正 → ヨー(左正) = −gz。舵角は左正。CAN 車速は GNSS より約 1% 大
- 低速・市街地では global_pose の方位のほうが不正確 (舵角との相関で確認)
- Honda の opendbc にヨーレート信号は無い (横加速度 0x94/0x1EA のみ、raw_can に存在)
- 年式は README にも raw_log にも無い。SR·L と SR·Kus の積だけで残差は決まるので L は横風には不要

**Why:** Civic で横風を検出するときの前提 ([[toyota-slip-flag-expansion]] とは別系統)。
**How to apply:** Civic のヨー残差を作るときは必ず時間変化するバイアスを推定して引く。

当てはめ結果 (2026-11-06): configs/crosswind/honda_civic.yaml (configs/vehicles/ の外に置いた。config_hash を変えないため)。SR·L 41.84 m、SR·Kus 0.0238、offset −0.198 deg、残差 σ 0.244 deg/s (CV)、直進 0.180。L=2.70 は opendbc HONDA_CIVIC の仮置き。

手順 5 (2026-11-06, out/crosswind/civic_crosswind_feasibility/): 直進 5 s 窓 1,045 個で、ヨー残差 (横加速度換算) と SFO の横風成分に関係なし。同地点差の傾き −0.0003 (95% CI ±0.003) m/s² per m/s。窓の雑音 0.05 m/s²。同地点の再現性も弱い (split-half 0.14)。突風と窓内の揺れも無関係。

横滑り角 (2026-11-06, out/crosswind/civic_sideslip/): frame_orientations は Hamilton [w,x,y,z]、R(q)=カメラ→ECEF (データで確認)。取付の向きはドライブごとに違う (直進時 β の中央値 −2.0±0.66 deg)。旋回で β ≈ x·r/v (x≈1.9 m) − 0.086 deg/(m/s²)·ay。たわみ項は乗用車の見込みの 1/2〜1/3 で、姿勢推定で弱められている可能性 (未確定)。横風との関係: k = +0.003 deg/(m/s)、場所の固定効果ありで 95% CI −0.010〜+0.012。検出なし。強風の窓はすべて使い切っている。

イベント単位 (2026-11-06, out/crosswind/civic_gust_events*/): 高信頼の強風ヒヤリハット候補は 0 件。拾えた山はカーブの幾何・モデルの過渡・場所の基準の升目切替の段差。直線限定だと強風の走行は 0.24 h しかない。注意: 旧 grid_20hz.csv.gz は %.6g で時刻が 0.1〜10 s に丸められていた (civic_v2/ で全精度に作り直し、統計の結論は不変)。
