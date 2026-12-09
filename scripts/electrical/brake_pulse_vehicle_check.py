#!/usr/bin/env python3
"""1 台の全セグメントで、ブレーキの印 (0x226 BRAKE_PRESSED) の立ち上がりを数え、ACC のブレーキ (ACC_BRAKING) の最中か、
続いた長さ (短い = 0.1 s 未満) で分ける。r27 で ACC のブレーキの最中の短い立ち上がりが 2 回とも同じ車両 (Highlander) だったため。

  uv run python scripts/electrical/brake_pulse_vehicle_check.py --dongle 745018f3737d5694 --out out/electrical/<run>
"""
from __future__ import annotations

import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from electrical.transient_margin_survey import read_segment, dec, on_grid  # noqa: E402
from near_miss.io.rlog import load_schema  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dongle", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/electrical/transient_margin_survey.yaml"); ap.add_argument("--short_s", type=float, default=0.1)
    a = ap.parse_args()
    C = yaml.safe_load(open(REPO / a.config))["toyota"]
    accb = {"can_id": 466, "src": [0], "start_bit": 12, "length": 1}
    root = REPO / "raw_data/comma_car_segments/segments" / a.dongle
    out = REPO / a.out; out.mkdir(parents=True, exist_ok=False)
    schema = load_schema(); rows, segs = [], []
    for p in sorted(root.glob("*/*/rlog.zst")):
        seg = str(p.parent.relative_to(root.parent))
        s = read_segment(p, schema)
        tb, vb = dec(s, C["brake_550"]); tc, vc = dec(s, C["cruise_active"]); ta, va = dec(s, accb); ts, sp = dec(s, C["speed_kmh"])
        if tb.size < 3:
            continue
        b = (vb > 0.5).astype(np.int8); ch = np.flatnonzero(np.diff(b) != 0) + 1
        accb_on = on_grid(ta, va, tb, 0.2) > 0.5; cr = on_grid(tc, vc, tb, 0.2) > 0.5; spd = on_grid(ts, sp, tb, 0.2)
        # ACC のブレーキの時間 (走行中、ACC の作動中)
        segs.append(dict(seg=seg, dur_s=float(tb[-1] - tb[0]), accbrake_s=float(np.sum(np.diff(tb)[(accb_on & cr)[:-1] & (spd[:-1] >= 10)]))))
        for k in range(len(ch)):
            i0 = ch[k]
            if b[i0] != 1:
                continue
            i1 = ch[k + 1] if k + 1 < len(ch) else len(tb) - 1
            rows.append(dict(seg=seg, t=tb[i0], dur=float(tb[i1] - tb[i0]), spd=float(spd[i0]), acc_active=int(cr[i0]), acc_braking=int(accb_on[i0]),
                             acc_off_2s=int(cr[i0] and not cr[(tb >= tb[i0]) & (tb <= tb[i0] + 2)].all())))
    R = pd.DataFrame(rows); Sg = pd.DataFrame(segs)
    R.to_csv(out / "brake_onsets.csv", index=False); Sg.to_csv(out / "segments.csv", index=False)
    R["short"] = R.dur < a.short_s
    print(f"本 {len(Sg)}、ACC のブレーキ (走行中) の合計 {Sg.accbrake_s.sum():.0f} s")
    print(R[R.spd >= 10].groupby(["acc_braking", "short"]).agg(n=("seg", "size"), acc_off=("acc_off_2s", "sum")).to_string())


if __name__ == "__main__":
    main()
