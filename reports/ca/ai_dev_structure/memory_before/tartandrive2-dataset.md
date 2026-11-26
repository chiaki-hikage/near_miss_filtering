---
name: tartandrive2-dataset
description: TartanDrive 2.0 の信号の性質 (racepak の時刻の遅れ、前輪ストロークなし、軸、取得の残り予算) と PoC の要点
metadata:
  node_type: memory
  type: project
  originSessionId: 34e33346-227d-446c-a6a7-3a98c80afe76
  modified: 2026-11-17T05:40:51.268Z
---

TartanDrive 2.0 (CMU AirLab、CC BY 4.0) は 2026-11-17 に全 55 走行の KITTI 形式の信号を data/offroad/tartandrive2/ に取得済み (883 MB)。確認用の画像 87 MB を足して計約 970 MB (最初の承認 約 1 GB)。そのあと追加の画像の承認 500 MB のうち累計 約 486 MB を使った (2026-11-17)。bag の範囲取得は data/offroad/tartandrive2/bag_cache/ に残る。

- racepak の信号 (shock_pos・wheel_rpm・controls) のヘッダの時刻は、bag の記録時刻に対して +1.00 s か 0 のどちらかで、走行の中で切り替わる (2026-11-17 に bag で確認)。KITTI の時刻はこのヘッダの時刻。20 s の窓ごとに 2 状態のどちらかを相関で決めて補正できる (scripts/offroad/td2_sync_correct.py、bag との照合 11/11)。補正後の遅れは約 0.59 s + 1.0 m / 速度。補正では状態の継ぎ目の重なりを捨てる (td2_sync_correct.correct_times)。混ぜると 1 s 離れたサンプルが交互に並び、偽の高周波の振れに見える
- racepak の controls は、型の定義の名前 (throttle, brake) と中身が逆。0 列目がブレーキ、1 列目がアクセルの振る舞い (2026-11-18 にデータで確認)。設定 reaction.controls_cols と td2_vibration_poc.pedals で読む。/ros_talon/steering_angle は 0 と ±415 の頭打ちが多く、実際のハンドル角とは言えない (操舵の指令とみられる)
- shock_pos の前の 2 列は全走行で 0。使えるのは後輪だけ。単位の inch は TD1 の README の記載で、TD2 では確かめていない。データからは、値が大きいほど縮みとみられる
- novatel IMU の列は [wx, wy, wz, ax(前), ay(左), az(上、重力を含む)]。データで確かめた。速度は gps_odom の 7〜9 列目のベクトルの大きさ
- 走行中の MTVV_total の中央値は 2.3 m/s² で、comma の 5 倍。comma の閾値はそのままでは使えない
- 画像は KITTI の image_left_color.tar から取るのが安い (PNG 1 枚 約 1.1 MB)。tar は時刻順でないので、先にヘッダを順に読んで位置の一覧を作る (scripts/offroad/td2_tar_index.py、1 走行 10〜40 分、数 MB)。フレームの時刻は tar の中の timestamps.txt。bag からだと 1 枚 約 4.5 MB。分割ファイルは約 120 s ずつで、*_topics.yaml からの見積もりはずれる。カメラのヘッダの時刻は走行により記録時刻より 0.05〜0.29 s 早い

**Why:** 時刻のずれを知らずにストロークや運転操作を IMU に合わせると、反応の順序を誤って読む。
**How to apply:** これ以上取得するときは事前にユーザーに確認する。詳細は docs/offroad_tartandrive2_poc.md を参照。[[dataset-download-legitimacy]]
