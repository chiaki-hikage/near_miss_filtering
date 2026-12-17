# 現象の一覧と文書の索引

ヒヤリハットの現象ごとの状況・現象カード・既存の文書を束ねる入口 (2026-11-26 に作った)。**既存の文書は動かさず、ここから参照する。** 新しい文書を `docs/` に足したら、この表のどこかに載せる (`tests/test_docs_index.py` が、載っていない文書を報告する)。

- 現象カードの項目: `TEMPLATE.md` (全現象で共通)
- 作業の流れ (6 工程) と担い手 (Skill・Subagent): `CLAUDE.md`
- 長期の状況: `docs/roadmap.md`。実験の結果: `experiments/index.csv`

## 1. 現象の一覧

| 現象 | カード | 状況 | ロードマップ |
|---|---|---|---|
| CAN による急挙動 (急ブレーキ・急操舵・蛇行など) | [can_maneuver.md](can_maneuver.md) | 進行中 | A・B・C |
| スリップ | [slip.md](slip.md) | 結論あり | D |
| 段差・くぼみ・荒れた路面による異常振動 | [vibration.md](vibration.md) | 進行中 | E |
| 横風・突風 | [crosswind.md](crosswind.md) | 進行中 | F |
| ブレーキフェード | [brake_fade.md](brake_fade.md) | 調査中 | G |
| 低温時の回生制限 | [cold_regen.md](cold_regen.md) | 調査中 | (未登録) |
| ハイドロプレーニング | [hydroplaning.md](hydroplaning.md) | 調査中 | I |
| ACC の解除と運転者への引き継ぎ | [acc_handover.md](acc_handover.md) | 一区切り (代表的なリスク場面の可視化まで、2026-12-08) | (未登録) |
| 後付けの装置の停止による電子制御の機能の喪失 | [aftermarket_control_loss.md](aftermarket_control_loss.md) | 参考事例として保留 (作動中の 1 場面と、装置の CAN の喪失 2 場面の記録まで。主な抽出の成果から除く、2026-12-09) | (未登録) |

## 2. 現象 × 工程の文書

工程: 1 定義・物理 / 2 データセット / 3 信号の検証・指標・候補 / 4 物理モデル・検証 / 5 映像・信号での評価 / 6 整理・報告

| 現象 | 1 定義・物理 | 2 データセット | 3 信号・指標・候補 | 4 物理モデル・検証 | 5 評価 | 6 まとめ |
|---|---|---|---|---|---|---|
| 急挙動 | `near_miss_filters_summary`、`event_detection_spec` | `comma2k19_data`、`comma_car_segments` | `near_miss_filters`、`l1_filter`、`jerk_feasibility`、`signals_rav4`、`label_list_mapping` | — | `vlm_review_poc` | `pipeline_overview` |
| スリップ | `sideslip_filter` | `kit_msdm` | `sideslip_filter` | `kit_msdm` | — | — |
| 異常振動 | `vibration_longtail_poc` | `offroad_vibration_datasets` | `vibration_locate_candidates`、`vibration_near_miss_candidates`、`offroad_tartandrive2_poc`、`offroad_tartandrive2_candidates` | `vibration_fullcar_model`、`vibration_physics_validation`、`vibration_pavement_site19`、`offroad_tartandrive2_verification` | `vlm_road_review`、`offroad_tartandrive2_review` | `vibration_poc_final_summary` |
| 横風 | `crosswind_civic_feasibility` | `zod`、`zod_full_plan`、`zod_full_inventory`、`zod_download`、`zod_download_images`、`physical_ai_av`、`comma1M`、`crosswind_wind_data`、`zod_wind_sources_amv_era5` | `zod_signals`、`zod_time_alignment`、`zod_event_time_fix`、`zod_full_screening` | `zod_drive_validation` | `zod_weather_poc`、`zod_full_weather` | — |
| フェード | `brake_fade_feasibility` | `brake_fade_datasets`、`brake_fade_datasets_round2` | `brake_performance_rav4`、`brake_fade_risk_index` | `udacity_hmb_brake`、`brake_fade_safety` | — | — |
| 低温時の回生制限 | (カード。詳細は S1 の成果物 `reports/ca/ai_dev_structure/eval/results/120b07/t1_cold_regen.md`) | `comma_car_segments`、`tum_bmw_i3` | `tum_bmw_i3` (信号の検証)、`cold_regen_prius_signals`、`cold_regen_prius_screen` (候補の抽出の設計) | `cold_regen_tum_physics` | — | — |
| ハイドロプレーニング | — | `openlka_access` | — | — | — | — |
| ACC の解除・引き継ぎ | `electrical_control_candidates` (A1) | `comma_car_segments` | (カード §7) | — | — | — |
| 後付けの装置の停止 | `electrical_control_candidates` (§8.1) | `comma_car_segments` | (カード §7) | — | — | — |

(名前はすべて `docs/<名前>.md`。1 つの文書が複数の工程にまたがるときは、主な工程に置いた)

## 3. 現象をまたぐ文書

| まとまり | 文書 |
|---|---|
| データセットの比較 | `datasets` |
| 新しい現象の候補の調査 | `electrical_control_candidates` (電気・電子制御。HV・内燃機関車)、`electrical_transient_margin` (正常な範囲内の過渡的な余裕の低下。2026-12-09 に終了)、`electrical_additional_plan` (電気・電子系の追加調査、2026-12-11〜)、`electrical_can_comm` (CAN の通信容量の限界と連鎖的な波及、2026-12-15〜)、`electrical_full_plan` (判定基準・抽出方式の確認と全量分析、2026-12-16〜) |
| 出力形式・API 連携 | `near_miss_canonical_schema`、`near_miss_api_data_spec`、`near_miss_api_response_draft`、`near_miss_data_inventory`、`io_spec` |
| 環境・構成・運用 | `environment`、`project_structure`、`roadmap`、`claude_code_settings`、`ai_dev_audit` (構成の監査) |
