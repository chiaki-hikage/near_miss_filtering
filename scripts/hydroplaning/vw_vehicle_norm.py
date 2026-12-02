#!/usr/bin/env python3
"""事象の大きさを、同じ車両 (dongle) の**ほかのセグメント**の定常の巡航の 99.9% 点 (中央値) で割り直す。
vw_screen_report.py の x_vehicle_p999 は同じセグメントの値で割っており、事象そのものが分母に入っていたため (2026-12-02 に気づいた)。

  uv run python scripts/hydroplaning/vw_vehicle_norm.py --run out/hydroplaning/<screen run>
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); a = ap.parse_args(); run = Path(a.run)
S = pd.read_csv(run / "segments.csv"); E = pd.read_csv(run / "dev_events_classified.csv")
S["p999"] = S[["fr_dev_cruise_p999", "w_dev_cruise_p999"]].max(axis=1)
S = S.dropna(subset=["p999"])
def other(dongle, seg):
    x = S[(S.dongle == dongle) & (S.segment != seg)].p999
    return (float(x.median()), int(len(x))) if len(x) >= 5 else (np.nan, int(len(x)))
r = [other(d, s) for d, s in zip(E.dongle, E.segment)]
E["vehicle_ref_p999"] = [x[0] for x in r]; E["vehicle_ref_n"] = [x[1] for x in r]
E["x_vehicle_ref"] = E.peak / E.vehicle_ref_p999
E.to_csv(run / "dev_events_classified.csv", index=False)
c = E[E.unexplained & E.rain].sort_values("x_vehicle_ref", ascending=False)
print(c[["platform", "segment", "t_start", "duration_s", "peak", "wheel", "x_vehicle_ref", "vehicle_ref_n", "v_kmh", "temp", "quattro"]].round(3).to_string())
summ = dict(unexplained=int(E.unexplained.sum()), unexplained_x3=int((E.unexplained & (E.x_vehicle_ref >= 3)).sum()),
            rain_unexplained=int((E.unexplained & E.rain).sum()), rain_unexplained_x3=int((E.unexplained & E.rain & (E.x_vehicle_ref >= 3)).sum()),
            dry_unexplained_x3=int((E.unexplained & ~E.rain & (E.x_vehicle_ref >= 3)).sum()))
(run / "vehicle_norm_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1)); print(summ)
