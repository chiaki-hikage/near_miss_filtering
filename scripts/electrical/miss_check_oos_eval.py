#!/usr/bin/env python3
"""標本の外の見逃しの確認 (miss_check_oos.py) の AI の判定から、見逃し率を推定する。

  uv run python scripts/electrical/miss_check_oos_eval.py --run out/electrical/<miss_check_oos の run> --stage2 out/electrical/<全量の二次>

入力 (run の下): review_key.csv (どちらの母集団から選んだか)、ai_judgments.csv (scene, type, class, ... AI の判定。人の評価ではない)
見逃し率 = 見逃しの有力の推定数 / (拾えた有力の推定数 + 見逃しの有力の推定数)。推定数 = 母数 × 標本の割合。
区間: 各割合の Clopper-Pearson の 95 % 区間から、保守的に (見逃しの上限 / (見逃しの上限 + 拾えたの下限)) 組む
出力: eval_summary.json、eval_by_pool.csv、denom_agreement.csv (二次の区分と AI の区分の対応)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import beta

REPO = Path(__file__).resolve().parents[2]


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--stage2", required=True)
    a = ap.parse_args(); run = REPO / a.run
    K = pd.read_csv(run / "review_key.csv"); J = pd.read_csv(run / "ai_judgments.csv")
    S2 = pd.read_csv(REPO / a.stage2 / "scenes.csv", low_memory=False)[["seg", "t0", "cls"]].rename(columns={"cls": "s2_cls_final"})
    K = K.merge(S2, on=["seg", "t0"], how="left")      # 抽選は前の版の二次から (場面の一覧は同じ)。区分は確定版の二次で数える
    K["s2_cls"] = K.s2_cls_final.where(K["pool"] == "denom", K.s2_cls)
    D = K.merge(J, on="scene", how="left", suffixes=("", "_ai"))
    S = json.load(open(run / "summary.json"))
    N = {"miss": S["miss_scenes"], "denom": S["stage2_scenes_oos"]}
    res = {}; rows = []
    for lvl, ok in (("有力", {"有力"}), ("有力+有力候補", {"有力", "有力候補"})):
        est = {}
        for pool in ("miss", "denom"):
            g = D[D["pool"] == pool]; n = len(g); k = int(g["class"].isin(ok).sum()); lo, hi = cp(k, n)
            est[pool] = dict(n=n, k=k, p=k / n if n else float("nan"), lo=lo, hi=hi, N=N[pool], est=N[pool] * k / n, est_lo=N[pool] * lo, est_hi=N[pool] * hi)
            rows.append(dict(level=lvl, pool=pool, **est[pool]))
        m, d = est["miss"], est["denom"]
        rate = m["est"] / (m["est"] + d["est"]) if (m["est"] + d["est"]) else float("nan")
        hi = m["est_hi"] / (m["est_hi"] + d["est_lo"]) if (m["est_hi"] + d["est_lo"]) else float("nan")
        lo = m["est_lo"] / (m["est_lo"] + d["est_hi"]) if (m["est_lo"] + d["est_hi"]) else float("nan")
        res[lvl] = dict(miss_rate=rate, miss_rate_lo=lo, miss_rate_hi=hi, miss_found=m["k"], denom_found=d["k"],
                        excluded_share=dict(k=m["k"], n=m["n"], p=m["p"], lo=m["lo"], hi=m["hi"]))
    pd.DataFrame(rows).to_csv(run / "eval_by_pool.csv", index=False)
    g = D[D["pool"] == "denom"]
    A = pd.crosstab(g.s2_cls, g["class"]); A.to_csv(run / "denom_agreement.csv")
    out = dict(population=N, levels=res, ai_class_by_pool=D.groupby(["pool", "class"]).size().unstack(fill_value=0).to_dict("index"),
               note="AI の判定 (evidence-reviewer) で、人の評価ではない。見逃しの母数は、同じ系統の一次の項目が無く・電子制御の関与と余裕の低下のある場面だけ (指標で探せない見逃しは数えていない)")
    json.dump(out, open(run / "eval_summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1)); print(A.to_string())


if __name__ == "__main__":
    main()
