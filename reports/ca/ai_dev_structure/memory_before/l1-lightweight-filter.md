---
name: l1-lightweight-filter
description: 生 CAN だけの L1 足切りの固定条件と、通過率・保持率の実測 (2026-09-16)
metadata: 
  node_type: memory
  type: project
  originSessionId: 34e33346-227d-446c-a6a7-3a98c80afe76
  modified: 2026-09-17T04:19:36.313Z
---

L1 は生 CAN の 2 秒窓 max/min だけで走行時間を絞る足切り。平滑化・微分・時刻同期・
派生特徴量は使わない。閾値は comma2k19 で固定し、**車種ごとに調整しない**。

固定候補 (いずれも制御フラグ ABS/VSC/PCS/slip_warn=4 は無条件通過)

| 名前 | 条件 | 窓通過率 | segment 率 | 削減 |
|---|---|---|---|---|
| 標準 | v>=5 かつ (ax<=-2.0 or \|ay\|>=2.0) | 7.25% | 51.4% | 48.6% |
| 高圧縮 | v>=5 かつ (ax<=-2.5 or \|ay\|>=2.0) | 5.76% | 45.2% | 54.8% |
| 1段階厳 | v>=5 かつ (ax<=-3.0 or \|ay\|>=2.5) | 3.21% | 32.8% | 67.2% |

- 枝は **ax減速 と ay の 2 本だけでよい**。ax加速・yaw・steer は保持を 1 件も
  増やさず通過率だけ増やす。yaw は**他枝との重複率が両データセットで 100%**。
- **フラグ枝は単独 0.03% しか通さないのに、外すと activation_only 100→51%、
  high_evidence 99→83%。** ほぼ無料で保持を守るので必ず入れる。
- **ay を外すと physics_only が 73→17%。** 制御作動を伴わない滑りは ay 依存。
- **速度ゲート (v>=5) は外すと通過率 +0.7〜3.3pt で physics_only が 6〜7pt 上がる。**
  入れるかどうかは未決 (低速の滑りを取りに行くかの判断)。
- comma2k19 の RAV4 2016 には ABS/VSC/PCS/slip_warn のチャネルが無い。
  **フラグ枝の効きは commaCarSegments でしか測れない。**
- どの条件でも multi/high/activation の保持は 100%/99%/100% (フラグ無条件通過のため)。
  落ちるのは physics_only のみ (73% → 70%)。
- **2026-09-17 に高圧縮を基本候補として固定**（ユーザー指示）。定義は
  `src/near_miss/l1.py` の `BASE` 1 か所。標準/1段階厳は `ALTERNATIVES` に比較用で残す。
- **comma2k19 で L3 まで通した結果**: L3候補141 → severity>0 114 → 優先度32 →
  **L1後19**。human positive 12→9、精度 39%→50%。落ちた3件は全部
  前方接近主体（L1対象外と分類済みの3件と一致）。
- **CCS 4 車種 (各 2,000 セグメント / 計 133.4 時間) の L3 突き合わせも完了**。
  候補 2,558 → severity>0 1,918 → 優先度 830 → **L1 後 494**。
- 種別別の L1 保持率は 2 つにきれいに分かれる。**ほぼ保持** = abs_active 100% /
  lateral_accel 100% / panic_brake 98% / hard_brake 96% / hard_steer 95% /
  weaving 86%。**大きく減る** = closing_fast 8% / cut_in 10% / short_thw 16% /
  lane_change 26% / low_ttc 30%。自車が反応する種別は残り前方接近系は落ちる。
- **フラグ無条件通過が ABS の 24% (19→25件) を救っている。**
  slip_warn_active の脱落 10 件は全部 Highlander の始動時ランプ試験 (値7) で、
  落とすのが正しい。→ [[highlander-slip-warn-7]]
- **Prius だけ L3 の時点で前方接近系 (cut_in/short_thw/low_ttc) が 0 件**。
  レーダ由来の特徴量が取れていないとみているが未確認。最終保持率 95.5% は
  この影響で、他 3 車種 (54〜57%) と同じ意味で比べられない。
- **CCS の L3 スクリーニングは 1 車種 2,000 セグメントで約 12 分**、
  出力は `out/screen_{platform}_2k_v4`。4 車種とも config_hash 9bb78e6b6e で統一済み
  (2026-09-17 に RAV4 を流し直した)。比較の前に必ず hash を揃えること。

**Why:** 正例が 9 件 (人手 risky 12 件のうち自車反応を伴うもの) しかなく、
leave-one-out では 3% で held-out 5〜6/9。閾値の細かい値は不安定で、枝の構成
(ax減速+ay) だけが安定していた。これ以上の再最適化はユーザー指示で行わない。

**How to apply:** 詳細は docs/l1_filter.md。スクリプトは scripts/l1_apply_ccs.py
(commaCarSegments へ適用)、scripts/l1_round_thresholds.py (丸い閾値の総当たり)、
scripts/l1_branch_contrib.py (枝ごとの寄与と ablation)。
Spark では `GROUP BY drive_id, segment, win_id` 1 回だけで実装できる。
関連: [[toyota-slip-flag-expansion]]
