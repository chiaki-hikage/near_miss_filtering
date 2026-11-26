---
name: physical-ai-av-dataset
description: NVIDIA PhysicalAI-AV の Ego Motion は anchor frame の推定値で、CAN・IMU・舵角・位置・日付が無い。トークンは名前付き physical_ai_av
metadata:
  node_type: memory
  type: reference
  originSessionId: 34e33346-227d-446c-a6a7-3a98c80afe76
  modified: 2026-11-11T05:41:34.192Z
---

HF `nvidia/PhysicalAI-Autonomous-Vehicles` (2026-11-11 確認、rev 2ac2e9c)。詳細は docs/physical_ai_av.md。

- 認証: `huggingface_hub.utils.get_stored_tokens()["physical_ai_av"]` で取り出す。文字列は表示・保存しない
- Ego Motion: 100 Hz なのは 20 秒の本体 (t=−0.2〜20 s) だけ。20 s 以降 (最大 120 s) は約 7 Hz に間引き (間隔の中央値だけ見ると 100 Hz に見えて誤る)。時刻はクリップ開始からの μs (wiki の「絶対時刻」は誤り)。速度・加速度は **anchor frame (クリップ開始時の rig 座標、x 前 y 左 z 上)** で車体座標ではない (データで確認)。加速度は低い周波数では速度の微分と一致、高い周波数には IMU に近い振動を含む
- 無いもの: CAN、IMU の生値、舵角、操舵トルク、緯度経度、日付 (国・月・時だけ)。OOD 推論ラベルに風の分類も語も無い
- SDK physical_ai_av 0.2.3 は Python ≥ 3.11 (プロジェクトは 3.10)。parquet は `uv run --with pyarrow` で読める
- 全体 133 TB。取得済みはメタデータとチャンク 0 の Ego Motion だけ (data/physical_ai_av/)

- 横風の検証 (2026-11-11、out/physical_ai_av/egomotion_check/): 横滑り角は x·r/v だけで説明でき横すべり成分なし。ヨーレート・横加速度は 0.2〜3 Hz で実センサ並み。7.5/14 Hz の強い振動あり (由来不明)。推奨 B (限定利用)
- 映像確認 (2026-11-11、out/physical_ai_av/video_review/): 車線変更・道路の S 字・路面の補修跡は映像で説明できた。単発のヨーの振れは説明できず (舵角が無く外乱と区別不能)。映像と Ego Motion は同じ時計 (ずれ < 0.1〜0.3 s)。7.5 Hz の横振動は車両寸法 (車両) ごとに違う
- 高速クリップの選び方: メタデータ・SDK では絞れない。offline 版 (4.9 GB 全体) の速度で選べる (100 Hz 版と r=0.993)。高速・直進 10 s 以上は約 22% (out/physical_ai_av/selection/)
- 映像はチャンク zip (約 2 GB) から HfFileSystem の範囲指定でクリップだけ取れる (scripts/physical_ai_av/fetch_clip_members.py)

関連: [[comma1m-localizer-columns]] (同じく推定値で横滑りが抑えられている傾向)、[[crosswind-candidate-search]]
