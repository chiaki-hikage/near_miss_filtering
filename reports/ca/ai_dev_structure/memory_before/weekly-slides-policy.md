---
name: weekly-slides-policy
description: 週次報告スライドは、ユーザーが時期を指定したときだけ作る。構成案に合意してから作る。5〜7 枚、1 枚 = タイトル・主文 1 つ・図か表 + 注釈。体裁 (4:3・Yu Gothic UI・ブルー系) は毎回共通
metadata:
  node_type: memory
  type: feedback
  originSessionId: 34e33346-227d-446c-a6a7-3a98c80afe76
  modified: 2026-11-11T05:24:44.813Z
---

週次報告の PPT は、ユーザーが作る時期を指定したときだけ作る。作る前に構成を吟味して構成案を示し、合意を得てから作る (構成案を示した回答では作らない)。

スライドの決まり: 毎週 5〜7 枚。各スライドはタイトル、主文 1 つ、図か表 1 つ + 注釈。1 スライド 1 メッセージ。手順は skill `.claude/skills/weekly-slides/SKILL.md` にまとめ、使いながら内容を直していく (改訂したら skill の「改訂の記録」に書く)。

**Why:** 2026-11-11 にユーザーが指示。原稿や仕組みを整えたついでに PPT を作ったことへの方針として。
**How to apply:** 原稿 (notes.md) や変更点 (changes.md) を整えても、PPT は作らない。頼まれたら outline.yaml を書いて `build_weekly_pptx.py --check` を通し、表で示して止まる。関連: [[project-goals-and-reporting]]

2026-11-13 追加: 作成方針 (主文は 1 行、図を優先、実データだけ、確かさの区別) と体裁 (4:3、Yu Gothic UI、タイトルの前に太い縦棒・横棒なし、主文は ■、紺・水色のブルー系が基調で強調だけ赤・オレンジ) は毎回共通。中身は skill と `configs/report_weekly.yaml` にある。ユーザーが示した構成案は叩き台で、見せ方・文言は改善してよい。
