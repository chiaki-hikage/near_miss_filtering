#!/usr/bin/env python3
"""CAN の通信の限界の調査: 優先度 (ID の小ささ) と記録の間隔の散らばりの関係を、バスの使用率の高い本と低い本で比べる
(docs/electrical_can_comm.md §2.2 の代替の指標)。記録の時刻は約 10 ms のまとまりなので、散らばりの大半は記録による。

  uv run python scripts/electrical/can_comm_jitter.py --config configs/electrical/can_comm_survey.yaml --out out/electrical/<run>

本 × バス × 周期送信の ID ごとに、散らばり = (間隔の 99% 点 − 1% 点) / 周期。
バスの使用率は r49 の 0.1 s ごとのビット数の下限の本の中央値。車種 × バスごとに、使用率の上位 10% の本と下位 50% の本で、
ID の順位と散らばりの順位相関 (Spearman) と、ID の上位 1/3 と下位 1/3 の散らばりの中央値の差を出す。
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, yaml

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); cfg = yaml.safe_load(open(REPO / a.config)); C = cfg["screen"]; J = cfg["jitter"]
    out = REPO / a.out
    if out.exists():
        raise SystemExit(f"{out} が既にある")
    out.mkdir(parents=True)
    p1 = REPO / cfg["p1_dir"]; p59 = REPO / C["extract_dir"]
    S1 = pd.read_csv(p1 / "segments.csv"); S2 = pd.read_csv(p59 / "segments.csv")
    S = S1[S1.status == "ok"].merge(S2[S2.status.isin(["ok", "ok_prev"])][["seg", "file"]].rename(columns={"file": "file59"}), on="seg")
    rows = []
    for r in S.itertuples(index=False):
        z1 = np.load(p1 / r.file); z2 = np.load(p59 / r.file59)
        pt = z1["p_t"].astype(float); dt = np.diff(pt); nb = len(dt)
        util = {s: float(np.median(z1[f"b_bitmin_{s}"].astype(float)[:nb] / (dt * C["bitrate"]))) for s in (0, 1, 2) if f"b_bitmin_{s}" in z1.files}
        I = pd.DataFrame(z2["ids"].astype(float), columns=z2["ids_cols"])
        I = I[I.src.isin([0, 1, 2]) & (I.band >= C["gap"]["band_min"]) & (I.period >= J["min_period_s"]) & (I.period <= J["max_period_s"])]
        if not len(I):
            continue
        I = I.assign(spread=(I.q99 - I.q01) / I.period, seg=r.seg, dongle=r.dongle, make=r.make, key=r.key)
        I["util"] = I.src.map(util)
        rows.append(I[["seg", "dongle", "make", "key", "src", "addr", "period", "n", "spread", "util"]])
    A = pd.concat(rows, ignore_index=True); A.to_csv(out / "id_spread.csv.gz", index=False)
    res = []
    for (mk, s), x in A.groupby(["make", "src"]):
        segu = x.groupby("seg").util.first()
        hi = segu[segu >= segu.quantile(0.9)].index; lo = segu[segu <= segu.quantile(0.5)].index
        for lab, segs in [("high_util_top10", hi), ("low_util_bottom50", lo)]:
            y = x[x.seg.isin(segs)]
            if y.addr.nunique() < 6:
                continue
            g = y.groupby("addr").agg(spread=("spread", "median"), period=("period", "median"), n=("seg", "size")).reset_index()
            rho = float(g.addr.rank().corr(g.spread.rank()))
            t1, t3 = g.addr.quantile(1 / 3), g.addr.quantile(2 / 3)
            res.append(dict(make=mk, src=int(s), group=lab, n_segs=len(segs), util_median=round(float(segu.loc[segs].median()), 3),
                            n_ids=len(g), spearman_addr_spread=round(rho, 3),
                            spread_highprio=round(float(g[g.addr <= t1].spread.median()), 3), spread_lowprio=round(float(g[g.addr >= t3].spread.median()), 3)))
    R = pd.DataFrame(res); R.to_csv(out / "priority_vs_spread.csv", index=False)
    print(R.to_string())
    json.dump(dict(note="散らばりは記録のまとまり (約 10 ms) を含む。周期 ≥ min_period_s の ID だけ"), open(out / "summary.json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
