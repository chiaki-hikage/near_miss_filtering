#!/usr/bin/env python3
"""VW の雨の候補を、同じ車両の同程度の車速・ギアでの、駆動トルクの変化に対する前後の輪速の比の応答と比べる
(普段の駆動系の応答で説明できるか)。ワイパーが動いていない場面は「ワイパーなし」で、乾いた路面とはみなさない。

  uv run python scripts/hydroplaning/vw_drivetrain_compare.py --screen out/hydroplaning/20261202_r7_vw_screen --out out/hydroplaning/<run>

各車両の全セグメントで、直進 (|ヨー| ≤ 1 deg/s)・ブレーキなし・50 km/h 以上の 1 s ごとの窓について:
  dT  = 窓の中のエンジントルクの最大 − 最小 [Nm]、T = 平均、gear = MO_Gangposition の最頻値、TSK = クルーズの状態
  dfr = 窓の中の前後の比のずれ (セグメントの定常の巡航で較正、0.25 s 平均) の最大 − 最小 [%]
候補の窓 (事象の時刻を含む 1 s) の dfr を、同じ車両・同じギア・車速 ±10 km/h・dT が候補の 0.5〜2 倍の窓の分布と比べる (分位)。
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
import vw_screen as VS  # noqa: E402
VS.KEYS = VS.KEYS + ["GEAR_POS", "GEAR_TARGET", "TSK_STATUS"]

ap = argparse.ArgumentParser(); ap.add_argument("--screen", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
out = Path(a.out)
if out.exists(): raise SystemExit(f"{out} が既にある")
out.mkdir(parents=True)
cfg = yaml.safe_load(open("configs/hydroplaning/vw_screen.yaml")); sig = yaml.safe_load(open(cfg["signals_config"]))["signals"]; hz = cfg["grid_hz"]
E = pd.read_csv(Path(a.screen) / "dev_events_classified.csv")
C = E[E.unexplained & E.rain].copy()
root, rf = Path("data/comma_car_segments_vw/segments"), Path("data/comma_car_segments_vw_refetch/segments")
win_rows = []
for dongle in C.dongle.unique():
    for f in sorted((root / dongle).glob("*/*/rlog.zst")):
        seg = "/".join(f.parts[-4:-1]); g_ = rf / seg / "rlog.zst"; f = g_ if g_.exists() else f
        try:
            can = VS.V.read_rlog(f).can
        except Exception:
            continue
        t0 = float(can.t.min()); g = np.arange(t0, float(can.t.max()), 1 / hz); x = VS.on_grid(can, sig, g)
        W = np.vstack([x["WS_VL"], x["WS_VR"], x["WS_HL"], x["WS_HR"]]); v = np.nanmean(W, 0)
        cm = (v >= 50) & (np.abs(x["YAW"]) <= 1) & (np.abs(x["AX"]) <= 0.5) & (x["DRIVER_BRAKE"] < 0.5)
        if cm.sum() < 5 * hz: continue
        fr = (W[0] + W[1]) / (W[2] + W[3]); dev = VS.roll(fr / np.nanmedian(fr[cm]) - 1, int(0.25 * hz)) * 100
        for s in range(0, len(g) - hz, hz // 2):   # 1 s の窓を 0.5 s ずつ
            sl = slice(s, s + hz)
            if np.nanmin(v[sl]) < 50 or np.nanmax(np.abs(x["YAW"][sl])) > 1 or np.nanmax(x["DRIVER_BRAKE"][sl]) > 0.5: continue
            T = x["ENG_TORQUE"][sl]; gp = x["GEAR_POS"][sl]
            if not np.isfinite(T).any() or not np.isfinite(dev[sl]).any(): continue
            win_rows.append(dict(dongle=dongle, segment=seg, t=float(g[s] - t0), v=float(np.nanmean(v[sl])), T=float(np.nanmean(T)), dT=float(np.nanmax(T) - np.nanmin(T)),
                                 gear=float(pd.Series(gp).mode().iloc[0]) if np.isfinite(gp).any() else np.nan, tsk=float(np.nanmax(x["TSK_STATUS"][sl])),
                                 wiper=bool(np.nanmax(x["WIPER_FRONT"][sl]) > 0.5), dfr=float(np.nanmax(dev[sl]) - np.nanmin(dev[sl])),
                                 dev_abs_max=float(np.nanmax(np.abs(dev[sl])))))
Wn = pd.DataFrame(win_rows); Wn.to_csv(out / "windows.csv", index=False)
res = []
for _, e in C.iterrows():
    w = Wn[(Wn.segment == e.segment) & (Wn.t <= e.t_start) & (Wn.t + 1 >= e.t_start + min(e.duration_s, 1))]
    if w.empty:
        w = Wn[(Wn.segment == e.segment) & ((Wn.t - e.t_start).abs() <= 0.75)]
    if w.empty:
        res.append(dict(segment=e.segment, t_start=e.t_start, note="候補の窓が条件 (直進・ブレーキなし・50 km/h 以上) に入らない")); continue
    c = w.loc[w.dev_abs_max.idxmax()]
    ref = Wn[(Wn.dongle == e.dongle) & (Wn.segment != e.segment) & (Wn.gear == c.gear) & ((Wn.v - c.v).abs() <= 10)
             & (Wn.dT >= 0.5 * max(c.dT, 10)) & (Wn.dT <= 2 * max(c.dT, 10))]
    res.append(dict(segment=e.segment, t_start=e.t_start, platform=e.platform, v=round(c["v"], 1), gear=c["gear"], tsk=c["tsk"], T=round(c["T"]), dT=round(c["dT"]),
                    dfr=round(c["dfr"], 2), dev_abs_max=round(c["dev_abs_max"], 2), n_ref=len(ref), n_ref_wiper=int(ref.wiper.sum()),
                    ref_dfr_p50=round(ref.dfr.median(), 2) if len(ref) else np.nan, ref_dfr_p99=round(ref.dfr.quantile(.99), 2) if len(ref) else np.nan,
                    ref_dfr_max=round(ref.dfr.max(), 2) if len(ref) else np.nan,
                    pct_in_ref=round(float((ref.dfr < c.dfr).mean() * 100), 1) if len(ref) else np.nan,
                    n_ref_ge=int((ref.dfr >= c.dfr).sum()) if len(ref) else 0))
R = pd.DataFrame(res); R.to_csv(out / "candidates_vs_same_vehicle.csv", index=False)
print(R.to_string())
(out / "summary.json").write_text(json.dumps(dict(windows=len(Wn), vehicles=int(Wn.dongle.nunique()), candidates=len(R)), ensure_ascii=False))
