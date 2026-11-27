---
name: run-record
description: 解析の結果を out/ に出すとき (新しい run ID・README・summary)、結果を記録するとき (実験の索引・現象カード・引き継ぎ・ロードマップ)、セッションを終えるときの手順 (工程 6)。
---

# 結果の記録とセッションの終わり

## 結果を出すとき
1. **run ID:** `out/<テーマ>/<YYYYMMDD>_r<番号>_<短い名前>/` (例 `out/brake_fade/20261125_r39_ncst_forward_view_dashboard/`)。番号は、そのテーマで次の番号。**既存のフォルダに上書きしない**
2. **中身:** 結果のファイル、`summary.json` (入力のパス・設定・主な数値)、`README.md` (目的・方法・結果・限界、作ったコマンド)
3. **設定:** 閾値・パラメータは `configs/` から読み、使った値を `summary.json` に写す
4. **人が判定を書くファイル** (`review_result.csv` など) が新しくできたら、git の管理と保護の対象に足すことをユーザーに提案する (`docs/claude_code_settings.md` §4.1 と同じ手順)

## 記録するとき
- `out/<テーマ>/README.md` (テーマの一覧) に 1 行を足す
- `uv run python scripts/report/build_experiment_index.py` を流す。手で書く列は根拠と一緒に書き、根拠が無ければ「未確認」「未判断」のまま
- 現象カード (`docs/phenomena/<id>.md`) の §7 (検証の記録) と、変わったら §5・§8
- AI の使い方で分かったこと (うまくいった・止められた・誤った) があれば `reports/ca/cases.md`
- 新しい現象の工程の区切り、または構成 (CLAUDE.md・設定・Skill・Agent) を変えた後は、`docs/ai_dev_audit.md` の手順で監査する (項目は作業に合わせて選ぶ。結果は `reports/ca/ai_dev_structure/audit_log.md`)

## セッションの終わり
1. `git status` で、意図しない変更が無いか確かめる (既存の未コミットの変更を混ぜない)
2. `claude-progress.md` を直す: 次に開いたときにすぐ要ることだけ。終わった項目は消す (履歴は git にある)
3. 状況が変わったテーマは `docs/roadmap.md` の状況と「最終更新」を直す
4. コミットは、ユーザーが頼んだときだけ
