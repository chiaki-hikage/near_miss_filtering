---
name: slip-grading
description: direct slip の等級は「異なる物理メカニズムの裏付けが何系統あるか」で決める (2026-09-16 改訂)
metadata:
  node_type: memory
  type: project
---

2026-09-16、direct slip の等級を A_確定/B_単一/C_候補 から作り直した。

  multi_evidence   異なる物理メカニズムの裏付けが 2 系統以上
  high_evidence    裏付けは取れたが系統は 1 つ
  activation_only  制御は作動したが対応する物理挙動が確認できない
  physics_only     制御作動なし。物理挙動だけ

系統は「輪速 (wheel_spread/wheel_decel)」と「横方向 (lateral/yaw_residual)」の 2 つ。
4 車種 587 時間 187 件で multi は 11 件、すべて「輪速|横方向」。

**Why:** 作動の数で数えると RAV4 で slip_warn と ABS が 90% 同時に立つため上位が
膨らむ (旧 A_確定 69 件のうち 54 件は軽い介入)。作動ごとの裏付けを見ても、
50 件中 48 件が同じ wheel_decel 1 つで 2 作動を裏付けていた。

**How to apply:** ABS の裏付けは輪単体の瞬間減速度 (<= -8 m/s², 対照窓の 2% のみ)
が主。輪速差は 4 輪同期の ABS には出ない。counter_steer は対照窓の 15% で立つので
裏付けに使わない。詳細は docs/sideslip_filter.md §9。関連: [[l1-lightweight-filter]]
