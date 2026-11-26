# 現象カード: スリップ (`slip`)

最終更新: 2026-11-26 / 状況: 結論あり (`docs/roadmap.md` のテーマ D)

## 1. 定義
- ヒヤリハット候補とみなすもの: タイヤの縦・横の滑り (車輪のロック・駆動輪の空転・横滑り)。制御の作動 (ABS・VSC・slip_warn) と物理の挙動の両方で裏付ける
- 対象外: 制御が作動しただけで物理の挙動が無いもの (等級 activation_only として別に持つ)

## 2. 物理の機構
- 輪速の差・車輪の瞬間の減速度 (縦)、横加速度・ヨーレートの車両モデルからの残差、横滑り角 β (二輪モデル)
- 時間のスケール: 数百 ms〜数 s

## 3. 観測量と信号
| 量 | 必須 / 代替 | 求める精度・サンプリング | 備考 |
|---|---|---|---|
| 4 輪の輪速 | 必須 (縦の系統) | | |
| 横加速度・ヨーレート・舵角・車速 | 必須 (横の系統) | | 車両の諸元が要る (RAV4 TSS2 だけ) |
| 制御フラグ (0x226 ABSACT/VSCACT・0x3B7 SLIP_WARN) | あると良い | | ビットの定義は RAV4 から借用し、4 車種で妥当と判断 (28 項目中 27 が○) |

## 4. 原因の識別
| 紛らわしい要因 | 見分け方 | 状況 |
|---|---|---|
| 軽い制御の介入 (RAV4 では slip_warn と ABS が 90% 同時) | 作動の数でなく、物理の系統 (輪速・横方向) の数で数える | 等級の改訂 (2026-09-16) |
| 当て舵 (counter_steer) | 対照の窓の 15% で立つので裏付けに使わない | |

## 5. 評価の 4 軸
| 軸 | この現象での指標 | 根拠・状況 |
|---|---|---|
| 異常度 | 輪単体の瞬間減速度 (≤ −8 m/s²、対照の窓の 2%)・横方向の残差 | `docs/sideslip_filter.md` §9 |
| 原因の確信度 | 等級 multi / high / activation / physics (物理の系統の数) | multi 11 件 (4 車種 587 h、187 件中) |
| 危険度 | 未設定 (等級は確信度であって危険度ではない) | |
| 証拠の質 | 制御フラグ・輪速・横方向の 3 つがそろうか。映像は comma2k19 だけ | |

## 6. データセット
- 使った: commaCarSegments (Toyota 4 車種)、comma2k19、KIT MSDM (横滑りの物理の物差し、閉鎖路の限界走行)
- 足りないもの: 映像付きの、滑りやすい路面の実走行

## 7. 検証の記録
| 日付 | 何を確かめたか | 結果 | 参照 |
|---|---|---|---|
| 2026-09-16 | 借用したビットの妥当性 (4 車種) | 28 項目中 27 が○。× は Highlander の n=37 の項目 (基準が厳しすぎる) | `out/validate_slip_flags_v2/` |
| 2026-09-16 | 符号の補正の効果 (Highlander) | ax と Δv の相関が、補正前のほぼ 0 から 0.792 に。「ABS は強い減速を伴う」は 40% → 68% (memory から移した。2026-11-26) | `out/validate_slip_flags_v2/` |
| 2026-09-16 | 等級の改訂 (v3) | 統一形式の入力 | `docs/sideslip_filter.md` |

## 8. 既知の落とし穴
- Highlander の slip_warn = 7 は故障ではなく、始動時のランプの試験 (車種で意味が違う)
- 輪速の差は、4 輪が同期する ABS には出ない

## 9. 参照先
- 文書: `docs/sideslip_filter.md`、`docs/kit_msdm.md`、`docs/signals_rav4.md`
- 設定: `configs/vehicles/`、`configs/detection.yaml`
- コード: `src/near_miss/sideslip.py`、`src/near_miss/direct_slip.py`、`scripts/detect/screen_sideslip.py`、`scripts/validate/validate_slip_flags.py`
- 結果: `out/sideslip_TOYOTA_*_v3/`
