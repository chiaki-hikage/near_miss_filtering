# 作業の引き継ぎ (claude-progress.md)

セッションをまたいで作業を続けるためのメモ。「次に開いたときにすぐ要ること」だけを書き、終わった項目は消す (履歴は git に残る)。長期の状況は `docs/roadmap.md`、現象ごとの状況は `docs/phenomena/README.md`、守ることは `CLAUDE.md`、セッションの終わりの手順は skill `run-record`。

最終更新: 2026-11-27

## 今の状態

- ブランチ: `chore/ai-dev-structure` (main の `a7c023c` から。AI 駆動開発の構成の見直し)。**push・main への統合はユーザーが判断する** (変更内容と評価の結果を見てから)
- 試験: Sandbox 内の `uv run --extra dev pytest` で 2 件が失敗する。どちらも今回の構成変更による回帰ではない (`reports/ca/ai_dev_structure/stage1_evaluation.md` §3)
  - `test_weekly_report.py::test_build_follows_outline`: 試験の期待値が古い (主文の「■」)
  - `test_portability.py::test_parallel_matches_sequential_on_real_data`: Sandbox 内で `ProcessPoolExecutor` が使えない
- Sandbox 内では `ProcessPoolExecutor` を使うスクリプト 11 本が動かない。並列数 1 で流すか、ユーザーの端末で流す (`docs/claude_code_settings.md` §5)

## 進行中

| 項目 | 状態 | 次の一手 | 参照 |
|---|---|---|---|
| AI 駆動開発の構成の見直し | 段階 0〜6 済。S1・S2 を評価し (`eval/scores_S1_S2.md`)、評価の仕組みの修正・Subagent の定義の追記・ai-dev-auditor の導入まで済み。S3〜S5 は保留 (再開の手順は README §3.3) | 実業務 (低温時の回生制限) を通じて、構成と監査の有効性を確かめる。工程の区切りで `docs/ai_dev_audit.md` の手順で監査する | `reports/ca/ai_dev_structure/README.md` §4.11・§5 |
| 低温時の回生制限 (実業務) | 着手前。S1 の成果物 (`reports/ca/ai_dev_structure/eval/results/120b07/t1_cold_regen.md`) が出発点。physics-reviewer の指摘は反映済み、dataset-scout の結果は信号の要件の変更 (ブレーキの圧力・モーター側の電力・補機の電力・前後加速度の取り方) の前のもの | 下の判断待ちを受けて、`phenomenon-define` でカードを確定 → 変わった要件と未確認の項目だけを dataset-scout に頼む → 観測できるかの判断 → 監査 | 評価の README §5 |
| 新しいセッションでの通信の確認 | 未実施 | 新しいセッションで `docs/claude_code_settings.md` §6 の手順を流し、結果を記録する | 同左 |
| 異常振動 (TartanDrive 2.0) の人のレビュー | レビューの準備まで完了。現行は `out/offroad/tartandrive2/20261118_r6`・`r7`・`r8`・`r9`・`r11`・`r13` | ユーザーがレビューして `review_result.csv` を書き出す → `td2_review_evaluate.py --review .../20261118_r7`。書き出したら、git の管理と保護の対象に足す | `docs/offroad_tartandrive2_review.md` |
| 週次報告 | 2026-W46 の原稿・変更点はある。構成案は未作成 | ユーザーが時期を指定するまで PPT は作らない (skill `weekly-slides`) | `reports/weekly/` |

## 判断待ち (ユーザー)

AI 駆動開発の構成の見直し (2026-11-26):
- このブランチの push と main への統合
- memory のファイル 12 件の削除 (Sandbox からは消せない。索引 `MEMORY.md` からは外した)。消すコマンドは `reports/ca/ai_dev_structure/README.md` §4.6
- comma1M の利用条件 (企業内の研究で使えるか) が、どの文書にも記録されていない。カタログでは「要確認」 (commaCarSegments は 2026-11-27 にユーザーが利用可と判断し、カタログに記録した)
- TUM の BMW i3 のデータ (IEEE DataPort、CC BY 4.0、公称 約 36 MB、IEEE のアカウントが要る): 取得する方向。ユーザーが別のターミナルで `data/tum_bmw_i3/` に取得する (手順は 2026-11-27 の会話の回答。取得後に記録と保護)。周期・ブレーキ・前後加速度・「temperature」の意味・冬の走行の本数は、取得後に `signal-verify` で確かめる
- 評価用の作業ツリー 5 つ (`../nmf_eval_S1`〜`S5`、それぞれ .venv あり) と、その memory・`~/.nmf_eval/` を消すか (S3〜S5 を再開するときは作り直す)
- `test_weekly_report.py` の期待値の修正 (小さな修正。構成変更とは別に)
- 全体の設定 (`~/.claude/settings.json`) の見直し (`docs/claude_code_settings.md` §7)
- `evidence-reviewer` が人の判定のファイルを読まないことを、フックで強制するか (今は指示だけ)
- GitHub のリポジトリの公開範囲の確認 (人手のラベルの注記を git に入れたため。push の前に)

ブレーキフェード:
- 実証のデータの確保の方法 (GR Cup の許可の問い合わせ・自前の計測・論文の著者への問い合わせ・CSU の J1939 320 MB の取得)
- PDR の CSV: MIT がデータに及ぶか確認できず、作者への問い合わせ (ユーザーが行う) を待つ
- Udacity の展開した bag (約 6.2 GB、`data/udacity_ch2/extracted/`) を残すか消すか (今は書き込み禁止で保護している)
- NCST の前方視点の CG に、Mapillary の実写を添えるか (CC BY-SA、社内の確認が要る)
- 安全上の影響の評価 (`docs/brake_fade_safety.md`) を、週次スライドに反映するか (未依頼)

異常振動:
- TartanDrive 2.0 の上位 5 件の長めの動画の範囲と組み合わせ。PVS は CC BY-NC-ND の確認まで保留。代わりの候補 A2D2 (CC BY-ND 4.0) を調べるか

横風:
- BDD100K の利用 (非商用ライセンスの範囲に入るか、3.9 GB)。**AI からは取得しない** (ユーザーがログインして得たリンクを渡す)
- `docs/crosswind_wind_data.md` の付録のコードをスクリプトにするか

構成:
- 構成の整理の提案 4・6・7: 保留 (`docs/project_structure.md` §5)
