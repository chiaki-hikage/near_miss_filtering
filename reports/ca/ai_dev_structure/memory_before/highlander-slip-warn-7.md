---
name: highlander-slip-warn-7
description: Highlander では slip_warn=7 が故障ではなく始動時ランプ試験 (車種ごとに意味が違う)
metadata: 
  node_type: memory
  type: project
  originSessionId: 34e33346-227d-446c-a6a7-3a98c80afe76
  modified: 2026-09-16T00:34:56.712Z
---

TOYOTA_HIGHLANDER_TSS2 の slip_warn=7 は、45 件すべてがルート先頭・停車中・2.4 秒・tc_disabled 80% 同時で、値 3 と同じ始動時ランプ試験。走行中の 7 は 1 件も無い。車両ごとに排他で、22 台が 3 を、33 台が 7 を出し、両方出す車両は 0 台。

RAV4 / Corolla / Prius では 7 は走行中に 31〜60 秒続く「ランプ継続点灯 (故障)」で、意味が違う。

**Why:** 「7 = 故障」と一律に書くと Highlander で誤読する。フィルタ側は slip_warn の上限 4.5 で 7 を除外済みなので動作は正しいが、docs/sideslip_filter.md の記述は車種ごとに書き分ける必要がある (2026-09-16 時点で未修正)。

**How to apply:** 新しい車種で 7 を見たら、持続時間とルート先頭かどうかで「故障」か「ランプ試験」かを分けて判断する。関連: [[toyota-slip-flag-expansion]]。
