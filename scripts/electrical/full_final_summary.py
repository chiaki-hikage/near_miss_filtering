#!/usr/bin/env python3
"""電気・電子系の全量 (43,684 本) の最終の集計。全量の結果だけを数える (標本の結果を混ぜない)。同じ事象は二次の場面 (6 s 以内の印を 1 つ) で 1 回だけ数える。

  uv run python scripts/electrical/full_final_summary.py --config configs/electrical/full_final.yaml --out out/electrical/<run>

設定: configs/electrical/full_final.yaml (使う run と処理時間の記録)。計画: docs/electrical_full_plan.md §7
出力: analyzable.csv (項目ごとの分析できる本数)、stage1_items.csv、stage1_union.csv、stage2_type_class.csv、stage2_item_class.csv、
      stage2_class_segs.csv、representative.csv、known_capture.csv、timing.csv、summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
ORDER = ["有力", "有力候補", "参考", "潜在的リスク", "判定不能", "該当なし"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); C = yaml.safe_load(open(REPO / a.config)); out = REPO / a.out
    if out.exists():
        raise SystemExit(f"{out} が既にある")
    out.mkdir(parents=True)
    R = {k: REPO / v for k, v in C["runs"].items()}
    P1 = pd.read_csv(R["p1"] / "segments.csv", low_memory=False)
    ok = P1[P1.status.astype(str).str.startswith("ok")]
    n_all = len(ok); hours = float(ok.dur_s.sum() / 3600)
    by_make = ok.groupby("make").agg(segs=("seg", "size"), hours=("dur_s", lambda x: x.sum() / 3600))
    St = pd.read_csv(R["stage1"] / "seg_stats.csv")
    mov_h = St.groupby("make").mov_s.sum() / 3600

    # 1. 項目ごとの分析できる本数 (一次の item_rates の分母) と、一次の件数
    IR = pd.read_csv(R["stage1"] / "item_rates.csv")
    A = IR[["item", "make", "type", "path", "denom"]].rename(columns={"denom": "analyzable_segs"})
    A["analyzable_note"] = A.item.map(C["denom_notes"]).fillna("")
    A.to_csv(out / "analyzable.csv", index=False)
    S1 = IR[["item", "make", "type", "path", "marks", "flagged", "near", "segs", "denom", "seg_rate", "seg_rate_all", "per_moving_h"]]
    S1.to_csv(out / "stage1_items.csv", index=False)
    U = pd.read_csv(R["stage1"] / "union_rates.csv"); U.to_csv(out / "stage1_union.csv", index=False)
    E = pd.read_csv(R["stage1"] / "events_all.csv", low_memory=False)
    f = E[E.flagged & E.type.isin(["a", "b", "c"]) & (E["pop"] == "full")]
    u_no_vw = f[f.item != "vw_acc_decel"].seg.nunique()

    # 2. 二次 (場面 = 同じ事象を 1 回)
    S = pd.read_csv(R["stage2"] / "scenes.csv", low_memory=False)
    S["cls"] = pd.Categorical(S.cls, ORDER, ordered=True)
    TC = S.groupby(["type_main", "cls", "make"], observed=False).size().unstack(fill_value=0)
    TC["計"] = TC.sum(axis=1); TC = TC[TC["計"] > 0]; TC.to_csv(out / "stage2_type_class.csv")
    IC = S.groupby(["item_cls", "cls"], observed=False).size().unstack(fill_value=0); IC.to_csv(out / "stage2_item_class.csv")
    CS = S.groupby("cls", observed=False).agg(scenes=("seg", "size"), segs=("seg", "nunique"))
    CS["scenes_per_100h"] = CS.scenes / hours * 100; CS.to_csv(out / "stage2_class_segs.csv")

    # 3. 代表の場面: 型ごとに有力の場面を、余裕の低下の大きい順 (TTC・車間の短い順、回避の減速・横の大きい順) に
    rep = []
    for ty, g in S[S.cls == "有力"].groupby("type_main"):
        g = g.assign(_k1=g.danger_ttc_persist.fillna(99), _k2=-g.danger_avoid_decel.fillna(0))
        rep.append(g.sort_values(["_k1", "_k2"]).head(C["n_representative"]))
    for ty, g in S[S.cls == "有力候補"].groupby("type_main"):
        if ty not in set(S[S.cls == "有力"].type_main):
            rep.append(g.sort_values("danger_ay_max", ascending=False).head(C["n_representative"]))
    RP = pd.concat(rep)[["seg", "make", "key", "t0", "t1", "type_main", "cls", "item_cls", "phen_desc", "margin_basis", "cause_competing",
                          "danger_spd_kmh", "danger_ttc_persist", "danger_thw_persist", "danger_avoid_decel", "danger_ay_max", "all_item_cls"]]
    RP.to_csv(out / "representative.csv", index=False)

    # 4. 既知の場面の捕捉 (全量の一次)
    K = pd.read_csv(R["stage1"] / "known_capture.csv")
    K = K.merge(S[["seg", "t0", "t1", "cls", "items"]].rename(columns={"items": "s2_items", "cls": "s2_cls"}), on="seg", how="left")
    K = K[K.s2_cls.isna() | ((K.t >= K.t0 - 8) & (K.t <= K.t1 + 8))].drop_duplicates(["scene_id"], keep="first")
    K.to_csv(out / "known_capture.csv", index=False)

    # 5. 処理時間
    T = pd.DataFrame(C["timing"]); T.to_csv(out / "timing.csv", index=False)
    summ = dict(segs_ok=n_all, segs_listed=int(len(P1)), segs_failed=P1[~P1.status.astype(str).str.startswith("ok")].status.value_counts().to_dict(),
                hours=round(hours, 1), by_make=by_make.round(1).to_dict("index"), moving_hours=mov_h.round(1).to_dict(),
                stage1_union=U.set_index("union").segs.to_dict(), stage1_union_rate=U.set_index("union").rate.round(5).to_dict(),
                stage1_abc_without_vw_acc_decel=int(u_no_vw),
                stage2_scenes=int(len(S)), stage2_segs=int(S.seg.nunique()),
                stage2_by_class=S.cls.value_counts().reindex(ORDER).fillna(0).astype(int).to_dict(),
                stage2_by_type_class={f"{t}|{c}": int(n) for (t, c), n in S.groupby(["type_main", "cls"], observed=True).size().items()},
                known_not_captured=K[~K.captured].scene_id.tolist())
    json.dump(summ, open(out / "summary.json", "w"), ensure_ascii=False, indent=1, default=int)
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=int))
    print(TC.to_string()); print(RP[["seg", "type_main", "cls", "item_cls", "danger_ttc_persist", "danger_avoid_decel"]].to_string())


if __name__ == "__main__":
    main()
