# AI 駆動開発の構成の監査の記録

`docs/ai_dev_audit.md` の手順で行った監査の結果と対応を、新しいものを下に 1 件ずつ足す。集計の JSON は `out/ai_dev_audit/<run_id>/` (git 管理外)。

| 日付 | 対象 (作業・会話) | 項目 | 判定 (重大・要改善の数) | 主な指摘 | 対応 |
|---|---|---|---|---|---|
| 2026-11-27 | S1・S2 の評価のセッション (監査の項目を作る元になった分析。ai-dev-auditor の導入の前) | 全項目 | — | `eval/scores_S1_S2.md` §5〜§9 | 評価の仕組みの修正 (30aa433)、Subagent の定義の追記 (77a5f16)、ai-dev-auditor の導入 |
| 2026-11-27 | cold_regen の工程 1・2 (要件 r2、主会話 1 タスク、run `out/ai_dev_audit/20261127_r1_cold_regen_step12`) | A2・A4、B1〜B4、C1〜C3・C5〜C9、D1・D3・D4 (+A6) | 重大 0・要改善 1・要確認 2 | S1・S2 の C2・C7・A4・C6 は解消。要改善: 手元のデータの確認の範囲が Skill に無く、判断に使ったスクリプトを残していなかった。要確認: A6 (`data/tum_bmw_i3` が settings に未反映)、B3 (`signals.csv` を scout が読み直した)。集計のスクリプトの不具合 (VS Code の添付で依頼の区切りが数えられない) を直した | スクリプトと出力を `out/cold_regen/20261127_r1_prius_can_ids/` に残し、カード §7 から参照。カードの出典の書き分けを直した。settings の 2 か所はユーザーが足し、probe の failures 0・`tests/test_claude_settings.py` 8 件通過で A6 は解消 (`out/ai_dev_audit/20261127_r2_tum_protection`)。Skill への 1 行の追記はユーザーの判断待ち |
| 2026-12-02 | hydroplaning の工程 1・2 (要件 r2、主会話 1 タスク、run `out/ai_dev_audit/20261202_r4_hydroplaning_step12`) | A2・A4、B1〜B4、C1〜C3・C5〜C9、D1・D3・D4 (+前回の要改善) | 重大 0・要改善 1・要確認 5 | 要改善 C7: 主会話が手元の opendbc の写しを検索済みなのに、依頼文にパスが無く、scout が同じ DBC を Web から取り直した。要確認: D1 (前の作業から続くセッションで 1 応答 約 127 k)、D3 (web-fetch の PDF を主会話が展開)、D4 (scout の報告 11,003 字)、B3・B4。前回の要改善は主会話の分は解消 (`out/hydroplaning/20261202_r1_sources/`)。カードの修正を Bash の python で行ったので C3 の差分が追いにくい (注記) | 提案 (ユーザーの判断待ち): `.claude/agents/dataset-scout.md` に「手元の写しは絶対パスで受け取り取り直さない」の 1 行。新しい現象の工程 1 は新しいセッションで始める (`run-record` の終わりの手順) |
