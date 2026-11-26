---
name: dataset-download-legitimacy
description: 公開データを取得する前に、正規の配布元・利用条件かを確認する。到達できない配布元に無理にアクセスしない
metadata:
  node_type: memory
  type: feedback
  originSessionId: 34e33346-227d-446c-a6a7-3a98c80afe76
  modified: 2026-11-10T09:20:21.029Z
---

データセットを取得する前に、配布元が公式か、利用条件 (ライセンス・登録・同意) を満たしているかを確認し、ユーザーに報告する。公式の配布元に到達できないときは、第三者の再配布で代用したり、回り込んでアクセスしたりしない。

**Why:** 2026-11-10、BDD100K の公式配布元 (dl.cv.ethz.ch、bdd-data.berkeley.edu、doc.bdd100k.com) が名前解決できず、Zenodo の第三者再配布 (record 7332349、CC BY 3.0 US と表示。公式は BAIR の非商用条件) の索引を読んだところで、ユーザーから「正当にダウンロードしてよいか確認して、無理にアクセスしないで」と指示された。
**How to apply:** 登録・同意が必要なもの (Hugging Face の gated、申請フォーム) はユーザーに手続きを任せる。第三者ミラーはライセンスが公式と一致しなければ使わない。関連: [[crosswind-candidate-search]]
