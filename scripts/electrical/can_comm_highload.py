#!/usr/bin/env python3
"""CAN の通信の限界の調査: 普段から使用率の高いバス (本の中央値 ≥ hi_util) で、優先度と記録の間隔の散らばりの関係が
他の本と違うかを見る (負荷 → 優先度の低い ID の待ち、の段階の確認)。r60 の bins と r62 の ID ごとの散らばりを使う。

  uv run python scripts/electrical/can_comm_highload.py --config configs/electrical/can_comm_survey.yaml --out out/electrical/<run>

L1 (負荷の印) は車両の普段からの外れで判定するため、普段から高いバスは L1 にならない。その補い。
優先度は調停の順 (can_comm_rta.prio)。散らばり = (q99 − q01) / 周期 (r62)。比べるのは ID ごとの中央値。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from can_comm_rta import prio  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); cfg = yaml.safe_load(open(REPO / a.config)); C = cfg["screen"]; H = cfg["highload"]
    out = REPO / a.out
    if out.exists():
        raise SystemExit(f"{out} が既にある")
    out.mkdir(parents=True)
    B = pd.read_csv(REPO / H["bins"], usecols=["seg", "spd", "make", "dongle", "util0", "util1", "util2", "err0", "err1", "err2", "L2"])
    B = B[B.spd >= C["min_speed_kmh"]]
    J = pd.read_csv(REPO / H["id_spread"]); J["prio"] = prio(J.addr.astype(np.int64).to_numpy())
    G = pd.read_csv(REPO / H["gaps"], usecols=["seg", "src", "addr", "dur", "recorder"])
    rows, segs = [], []
    for (mk, s), _ in J.groupby(["make", "src"]):
        u = f"util{int(s)}"
        m = B[B.make == mk].groupby("seg").agg(u=(u, "median"), u_sd=(u, "std"), dongle=("dongle", "first"), err=(f"err{int(s)}", "sum"), L2=("L2", "mean"))
        m["hi"] = m.u >= H["hi_util"]
        if not m.hi.any():
            continue
        dg = set(m.dongle[m.hi])
        g = G[(G.src == s) & ~G.recorder.astype(bool)].groupby("seg").size()
        for hi, mm in m.groupby("hi"):
            segs.append(dict(make=mk, src=int(s), hi=bool(hi), n_segs=len(mm), vehicles=int(mm.dongle.nunique()), util_p50=round(float(mm.u.median()), 3),
                             util_sd_in_seg_p50=round(float(mm.u_sd.median()), 4), segs_with_err=int((mm.err > 0).sum()),
                             gaps_per_seg=round(float(g.reindex(mm.index).fillna(0).mean()), 3), L2_bin_frac=round(float(mm.L2.mean()), 5)))
        j = J[(J.make == mk) & (J.src == s)]
        for pmin in H["period_min_list"]:
            for grp, sel in [("hi_vehicles", j.dongle.isin(dg)), ("other", ~j.dongle.isin(dg))]:
                x = j[sel & (j.period >= pmin)].groupby("addr").agg(prio=("prio", "first"), spread=("spread", "median"), period=("period", "median")).reset_index()
                if len(x) < H["min_ids"]:
                    rows.append(dict(make=mk, src=int(s), period_min=pmin, group=grp, n_ids=len(x))); continue
                r = spearmanr(x.prio, x.spread); q = np.quantile(x.prio, [0.25, 0.75]); ms = x.spread * x.period * 1e3
                rows.append(dict(make=mk, src=int(s), period_min=pmin, group=grp, n_ids=len(x), spearman_prio_spread=round(float(r.statistic), 3), p=round(float(r.pvalue), 5),
                                 spread_ms_hiprio_q1=round(float(ms[x.prio <= q[0]].median()), 2), spread_ms_loprio_q4=round(float(ms[x.prio >= q[1]].median()), 2),
                                 n_periods_ge_100ms=int((x.period >= 0.1).sum())))
    R = pd.DataFrame(rows); R.to_csv(out / "prio_vs_spread_highload.csv", index=False)
    Sg = pd.DataFrame(segs); Sg.to_csv(out / "highload_segments.csv", index=False)
    json.dump(dict(hi_util=H["hi_util"], groups=Sg.to_dict("records"), prio_vs_spread=R.to_dict("records")), open(out / "summary.json", "w"), ensure_ascii=False, indent=1)
    print(Sg.to_string()); print(R.to_string())


if __name__ == "__main__":
    main()
