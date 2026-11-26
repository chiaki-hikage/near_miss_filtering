# 現象カード: CAN による急挙動 (`can_maneuver`)

最終更新: 2026-11-26 / 状況: 進行中 (`docs/roadmap.md` のテーマ A・B・C)

## 1. 定義
- ヒヤリハット候補とみなすもの: 急ブレーキ・急加速・急操舵・急車線変更・蛇行・割り込み・車間の詰まりなど、運転者の操作や車両の挙動が普段から外れた区間 (種別の定義は `docs/near_miss_filters_summary.md`)
- 対象外: 路面・天候・車両の不具合が原因の挙動 (スリップ・振動・横風・フェードのカード)

## 2. 物理の機構
- 運転者の操作 (ペダル・舵) と車両の運動 (縦横の加速度・jerk・ヨーレート)、前方車との関係 (TTC・車間時間)
- 時間のスケール: 数百 ms〜数 s

## 3. 観測量と信号
| 量 | 必須 / 代替 | 求める精度・サンプリング | 備考 |
|---|---|---|---|
| 車速・縦横加速度 | 必須 | 20 Hz 以上 | CAN と IMU。符号の補正が要る車種あり (`src/near_miss/sign_calibration.py`) |
| 舵角・舵角速度・ヨーレート | 必須 (急操舵・蛇行) | 同上 | |
| ブレーキ・アクセル | あると良い | | RAV4 の 0x224 は単位不明の運転者側の量 (`docs/brake_performance_rav4.md`) |
| 前方車 (レーダー) | 割り込み・車間 | | `src/near_miss/io/can_radar.py` |
| 制御フラグ (ABS・VSC・PCS) | L1 の無条件通過 | | commaCarSegments でしか測れない |

## 4. 原因の識別
| 紛らわしい要因 | 見分け方 | 状況 |
|---|---|---|
| 普段の運転 (交差点の減速・計画的な車線変更) | 映像の人の判定 (`labels.csv`) | 人手ラベル 100 件 (chunk1 82・chunk2 18) |
| レーダーの追尾の誤り (low_ttc の誤検出) | 映像 | 確認シートの注記に例がある |

## 5. 評価の 4 軸
| 軸 | この現象での指標 | 根拠・状況 |
|---|---|---|
| 異常度 | L3 の閾値の超過と severity (`configs/detection.yaml`) | 閾値は comma2k19 で決めた |
| 原因の確信度 | 種別の判定根拠 (`feature`・`op`・`threshold`・`rule`) | イベントごとに出力 |
| 危険度 | 人の判定 (`risky`)、VLM の判定 (調査中) | L1 を通した後の精度 50% (comma2k19、19 件) |
| 証拠の質 | 映像の有無 (comma2k19 はあり、commaCarSegments はなし) | |

## 6. データセット
- 使った: comma2k19 (RAV4・Civic、映像あり)、commaCarSegments (Toyota 4 車種、各 2,000 セグメント、映像なし)、comma1M (CAN なし)
- 足りないもの: 映像付きで、人の判定がある量 (100 件)

## 7. 検証の記録
| 日付 | 何を確かめたか | 結果 | 参照 |
|---|---|---|---|
| 2026-09-17 | L1 の固定 (高圧縮) と L3 までの通し | L3 候補 141 → L1 後 19、精度 39% → 50% | `docs/l1_filter.md` |
| 2026-09-03 | VLM の判定 (Phase 1) | 探索的 PoC | `docs/vlm_review_poc.md` |

## 8. 既知の落とし穴
- Prius・Corolla の一部で、ルートの先頭に縦加速度 −14.68 の無効値 (0x024 の始動直後)
- RAV4 2016 (comma2k19) には ABS・VSC・PCS・slip_warn のチャネルが無い

## 9. 参照先
- 文書: `docs/pipeline_overview.md`、`docs/event_detection_spec.md`、`docs/near_miss_filters.md`、`docs/near_miss_filters_summary.md`、`docs/l1_filter.md`、`docs/jerk_feasibility.md`、`docs/vlm_review_poc.md`、`docs/near_miss_canonical_schema.md`、`docs/near_miss_api_data_spec.md`、`docs/near_miss_data_inventory.md`、`docs/label_list_mapping.md`
- 設定: `configs/detection.yaml`、`configs/priority.yaml`、`configs/vehicles/`、`configs/vlm.yaml`
- コード: `src/near_miss/` (L1〜L5)、`scripts/detect/`、`scripts/l1/`、`scripts/vlm/`
- 結果: `out/l1_l3/`、`out/chunk1/labels.csv`、`out/chunk2_final/labels.csv`
