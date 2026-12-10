#!/usr/bin/env python3
"""panda の CAN の健全性の事象 (バスオフ・エラー・CAN コアのリセット) が、rlog のどのバス (src) で起き、受信が止まったかを本ごとに確かめる。

panda の canState0〜2 の番号と rlog の src 0〜2 の対応は、本ごとに入れ替わる (ハーネスの向き。2026-12-09 に確認: 0 と 2 が入れ替わる本がある)。
本ごとに、canState の受信の計数の率と、記録の src ごとのフレームの率を比べて対応を決める。

  uv run python scripts/electrical/panda_bus_event_check.py --survey out/electrical/20261209_r27_transient_margin_survey --out out/electrical/<run>
出力: events_mapped.csv (事象ごとの対応した src・前後 1 s の受信の率・openpilot の許可・車速)、segments_mapped.csv
"""
from __future__ import annotations

import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from electrical.transient_margin_survey import read_segment  # noqa: E402
from near_miss.io.rlog import load_schema  # noqa: E402

KINDS = [f"panda_c{k}_{f}" for k in range(3) for f in ("busOffCnt", "totalErrorCnt", "canCoreResetCnt")]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--survey", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    E = pd.read_csv(REPO / a.survey / "events.csv", low_memory=False)
    E = E[E.kind.isin(KINDS) & (E.spd >= 10)]
    out = REPO / a.out; out.mkdir(parents=True, exist_ok=False)
    sch = load_schema(); rows, segrows = [], []
    for seg, g in E.groupby("seg"):
        make = g.make.iloc[0]
        root = "data/comma_car_segments_vw/segments" if make == "VW" else "raw_data/comma_car_segments/segments"
        s = read_segment(REPO / root / seg / "rlog.zst", sch); P = s.panda
        d = s.t.max() - s.t.min(); dp = P.t.iloc[-1] - P.t.iloc[0]
        src_rate = {k: np.sum(s.src == k) / d for k in range(3)}
        cs_rate = {k: (P[f"c{k}_totalRxCnt"].iloc[-1] - P[f"c{k}_totalRxCnt"].iloc[0]) / dp for k in range(3)}
        mp = {k: min(src_rate, key=lambda j: abs(src_rate[j] - cs_rate[k])) for k in range(3)}
        segrows.append(dict(seg=seg, key=g.key.iloc[0], map0=mp[0], map1=mp[1], map2=mp[2], **{f"src{k}_fps": round(src_rate[k]) for k in range(3)}))
        for _, e in g.iterrows():
            k = int(e.kind.split("_")[1][1]); sb = mp[k]; t = e.t
            def rate(t0, t1, src=sb):
                return float(np.sum((s.src == src) & (s.t >= t0) & (s.t < t1)) / (t1 - t0))
            ca = P.controls_allowed[(P.t >= t - 1) & (P.t <= t)]
            rows.append(dict(seg=seg, key=e.key, kind=e.kind, t=t, value=e.value, spd=e.spd, src_mapped=sb,
                             bus_role={0: "車側 (バス 0)", 1: "バス 1", 2: "カメラ側 (バス 2)"}[sb],
                             rx_fps_before=rate(t - 1, t), rx_fps_after=rate(t, t + 1), rx_fps_after_2_3s=rate(t + 2, t + 3),
                             tx_fps_before=rate(t - 1, t, 128 + sb), tx_fps_after=rate(t, t + 1, 128 + sb),
                             op_allowed=float(ca.max()) if len(ca) else np.nan, t_to_seg_end=float(s.t.max() - t)))
    R = pd.DataFrame(rows); R.to_csv(out / "events_mapped.csv", index=False)
    pd.DataFrame(segrows).to_csv(out / "segments_mapped.csv", index=False)
    R["kind2"] = R.kind.str.replace(r"panda_c\d_", "", regex=True)
    R["rx_stopped"] = R.rx_fps_after < 0.5 * R.rx_fps_before
    print(R.groupby(["kind2", "bus_role"]).agg(n=("seg", "size"), segs=("seg", "nunique"), veh=("seg", lambda x: x.str.split("/").str[0].nunique()),
                                               rx_stopped=("rx_stopped", "sum"), op=("op_allowed", "mean")).to_string())


if __name__ == "__main__":
    main()
