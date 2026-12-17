#!/usr/bin/env python3
"""電気・電子系の棚卸し: 既存の一次抽出の出力から、項目ごとの「候補を含む本 / 分析できた本」と、型ごと・全体の重複を除いた和集合を出す。

  uv run python scripts/electrical/inventory_rates.py --config configs/electrical/inventory.yaml --out out/electrical/<run>

再計算はしない (各 run の出力の行を数えるだけ)。分母:
- 標本の項目: 標本 6,066 本のうち、その項目の信号がある本 (denom: TOYOTA・VW・tres・dos、無ければ両方)
- 全量の項目: 全量の本数 (トヨタ 35,227・VW 8,457)。項目の信号が無い本の数は各 run で数えていないので、分母は上限 (率は下限)
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import pandas as pd, yaml

REPO = Path(__file__).resolve().parents[2]


def norm(s):
    s = str(s)
    return s[:-2] if s.endswith("/s") else s


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); cfg = yaml.safe_load(open(REPO / a.config)); out = REPO / a.out
    if out.exists():
        raise SystemExit(f"{out} が既にある")
    out.mkdir(parents=True)
    S = pd.read_csv(REPO / cfg["sample_segments"], low_memory=False)
    S = S[S.status == "ok"] if "status" in S else S
    den = {"TOYOTA": set(S[S.make == "TOYOTA"].seg), "VW": set(S[S.make == "VW"].seg),
           "tres": set(S[(S.panda_type == "tres") | (S.make == "VW")].seg), "dos": set(S[S.panda_type == "dos"].seg)}
    den["all"] = den["TOYOTA"] | den["VW"]
    rows, hits = [], {}
    for it in cfg["items"]:
        d = pd.read_csv(REPO / it["file"], low_memory=False)
        n_rows_all = len(d)
        if it.get("query"):
            d = d.query(it["query"])
        segs = set(d.seg.map(norm))
        if it["pop"] == "sample":
            D = den[it.get("denom", "all")]; segs &= D; n_den = len(D)
        else:
            n_den = cfg["full_counts"][it["denom"]] if it.get("denom") in cfg["full_counts"] else sum(cfg["full_counts"].values())
        hits[it["id"]] = segs
        rows.append(dict(id=it["id"], type=it["type"], pop=it["pop"], stage=it.get("stage", 1), name=it["name"], rows_in_file=n_rows_all, events=len(d),
                         segs_hit=len(segs), segs_den=n_den, seg_rate=len(segs) / n_den if n_den else float("nan")))
    R = pd.DataFrame(rows); R.to_csv(out / "item_rates.csv", index=False)
    U = []
    for pop, n_den in [("sample", len(den["all"])), ("full", sum(cfg["full_counts"].values()))]:
        for types in (["a"], ["b"], ["c"], ["a", "b", "c"]):
            ids = [r["id"] for r in rows if r["pop"] == pop and r["type"] in types and r["stage"] == 1]
            u = set().union(*[hits[i] for i in ids]) if ids else set()
            U.append(dict(pop=pop, types="".join(types), items=",".join(ids), segs_union=len(u), segs_den=n_den, rate=len(u) / n_den))
    # 標本の和集合から、ほぼ全部の本に立つ項目 (txlost・can_loss) を除いた場合
    for drop in (["txlost"], ["txlost", "can_loss", "volt_spike"]):
        ids = [r["id"] for r in rows if r["pop"] == "sample" and r["type"] in "abc" and r["stage"] == 1 and r["id"] not in drop]
        u = set().union(*[hits[i] for i in ids]); U.append(dict(pop="sample", types=f"abc 除く {'+'.join(drop)}", items=",".join(ids),
                                                              segs_union=len(u), segs_den=len(den["all"]), rate=len(u) / len(den["all"])))
    U = pd.DataFrame(U); U.to_csv(out / "union_rates.csv", index=False)
    pd.set_option("display.width", 250); print(R.round(4).to_string()); print(U.drop(columns="items").round(4).to_string())
    if "tighten" in cfg:
        tighten(cfg, S, out)


def tighten(cfg, S, out):
    """一次抽出を絞る案の試算: 印のまま / 印 + 安全の文脈 / 印 + (文脈 または 制御の状態の変化) / 印 + TTC ≤ 3 s"""
    c = cfg["tighten"]; P = REPO / c["p2_dir"]; N = len(S); T = N * 60.0
    sc = pd.read_csv(REPO / c["scenes"]).merge(pd.read_csv(REPO / c["classes"]), on="scene_id")[["scene_id", "seg", "t", "class"]]
    rows = []
    for it in c["items"]:
        d = pd.read_csv(P / it["file"], low_memory=False)
        if it.get("query"):
            d = d.query(it["query"])
        ctx = d["sc_flag_any"].fillna(0) > 0 if "sc_flag_any" in d else pd.Series(False, index=d.index)
        chg = [x for x in d.columns if x.startswith("chg_")]
        cc = d[chg].fillna(0).abs().sum(axis=1) > 0 if chg else pd.Series(False, index=d.index)
        t3 = d["sc_flag_ttc3"].fillna(0) > 0 if "sc_flag_ttc3" in d else pd.Series(False, index=d.index)
        for rule, m in [("印のまま", pd.Series(True, index=d.index)), ("印 + 安全の文脈", ctx), ("印 + (文脈 または 制御の変化)", ctx | cc), ("印 + TTC ≤ 3 s", t3)]:
            x = d[m]; cap = []
            for r in sc.itertuples(index=False):
                y = x[x.seg == r.seg]
                if len(y) and (abs(y.t - r.t) <= c["match_s"]).any():
                    cap.append(f"{r.scene_id}({r._3})")
            rows.append(dict(item=it["id"], rule=rule, events=len(x), segs=x.seg.nunique(), seg_rate=x.seg.nunique() / N,
                             time_rate=len(x) * c["window_s"] / T, captured=" ".join(cap)))
    D = pd.DataFrame(rows); D.to_csv(out / "tighten_trial.csv", index=False); print(D.round(4).to_string())


if __name__ == "__main__":
    main()
