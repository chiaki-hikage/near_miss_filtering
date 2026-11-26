---
name: project-goals-and-reporting
description: FY26 2H の目標の置き場所と、進捗・週次報告の仕組み (2026-11-11 に整備、ブランチ chore/project-structure)
metadata:
  node_type: memory
  type: project
  originSessionId: 34e33346-227d-446c-a6a7-3a98c80afe76
  modified: 2026-11-11T04:36:51.519Z
---

目標は shared/C&A_FY26_2H.txt (2026-10-26 追加)。このリポジトリは目標 1-(1) ヒヤリハット抽出方式と 1-(2) ロングテール (段差・くぼみの振動、突風、ブレーキフェード) に当たる。2 は生成 AI 活用、3 はフィジカル AI の研究。

2026-11-11 に整備した (ブランチ chore/project-structure、main 未統合): docs/roadmap.md、claude-progress.md (引き継ぎ)、reports/README.md、reports/weekly/YYYY-Www/notes.md (原稿) と changes.md (自動)、reports/ca/ (AI 活用事例)。PPT は scripts/report/build_weekly_pptx.py (python-pptx、extra report) で作り、git 管理外。社内テンプレートは見つからず暫定テンプレート。次の報告の base_commit は 3eedfa4。

**Why:** 報告の材料 (docs/、shared/、experiments/index.csv) が分散しているため。
**How to apply:** 進捗や報告の仕組みを作るときは、既存の docs/project_structure.md と experiments/index.csv (shared_copies 列で報告資料と結果が結び付く) を再利用し、重複する文書を増やさない。shared/ のバイナリの扱い (提案 7) は保留中。関連: [[dataset-download-legitimacy]]
