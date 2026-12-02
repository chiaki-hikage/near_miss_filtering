#!/usr/bin/env python3
"""手元の Toyota 4 車種で、定常の巡航の輪速の比のばらつき (雑音の床) を測る (ハイドロプレーニングの閾値の基準)。

  uv run python scripts/hydroplaning/toyota_wheel_baseline.py --config configs/hydroplaning/toyota_wheel_baseline.yaml --out out/hydroplaning/<run>

指標 (セグメントごとに定常の区間の中央値で較正した後のずれ。0.5 s の移動平均):
  fr_dev   = (前輪の平均 / 後輪の平均) / 較正値 − 1        前後の軸の比 (2 輪駆動の代替の指標)
  wheel_dev = max_i |(輪 i / 4 輪の平均) / 較正値_i − 1|  1 輪だけのずれ (片側の spin-down など)
路面の状態は分からないので「普段の分布」であって「乾いた路面の分布」ではない。
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, yaml
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from near_miss.config import find_vehicle_config_for_platform, load_vehicle_configs  # noqa: E402
from near_miss.io import comma_car_segments as ccs  # noqa: E402

# 正規化した信号の名前 (車種の設定の channel)。輪速は m/s、ヨーは deg/s、加速度は m/s²
CH = ["ws_fl_mps", "ws_fr_mps", "ws_rl_mps", "ws_rr_mps", "yaw_rate", "accel_x", "brake_pressed"]


def on_grid(seg, g):
    out = {}
    for k in CH:
        c = seg.channels.get(k)
        if c is None or len(c.t) < 10:
            return None
        out[k] = np.interp(g, c.t, c.v.astype(float))
    return out


def roll(x, n):
    return pd.Series(x).rolling(n, center=True, min_periods=n).mean().to_numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out)
    if out.exists(): raise SystemExit(f"{out} が既にある")
    out.mkdir(parents=True)
    cfg = yaml.safe_load(open(a.config)); c = cfg["cond"]
    vehicles = load_vehicle_configs()
    seg_rows, summ = [], {}
    for plat in cfg["platforms"]:
        veh = find_vehicle_config_for_platform(plat, vehicles)
        refs = ccs.find_segments(platform=plat)[: cfg["n_segments_per_platform"]]
        pool_fr, pool_w = [], []
        for ref in refs:
            try:
                seg = ccs.load_segment(ref, veh, with_radar=False)
            except Exception as ex:
                seg_rows.append(dict(platform=plat, segment=str(ref.path), error=repr(ex)[:80])); continue
            ts = [ch.t for ch in seg.channels.values() if len(ch.t)]
            if not ts: continue
            g = np.arange(max(t.min() for t in ts) + 0.5, min(t.max() for t in ts) - 0.5, 1 / cfg["grid_hz"])
            x = on_grid(seg, g) if len(g) > 100 else None
            if x is None:
                seg_rows.append(dict(platform=plat, segment=str(ref.path), error="missing_channel_or_short")); continue
            W = np.vstack([x[k] for k in CH[:4]]) * 3.6  # km/h
            v = W.mean(0)
            m = (v >= c["min_speed_kmh"]) & (np.abs(x["yaw_rate"]) <= c["max_abs_yaw_dps"]) & (np.abs(x["accel_x"]) <= c["max_abs_ax"])
            if c["brake_off"]: m &= x["brake_pressed"] < 0.5
            if m.sum() < 10 * cfg["grid_hz"]:
                seg_rows.append(dict(platform=plat, segment=str(ref.path), cruise_s=m.sum() / cfg["grid_hz"])); continue
            fr = (W[0] + W[1]) / (W[2] + W[3])
            fr_dev = roll(fr / np.median(fr[m]) - 1, int(cfg["window_s"] * cfg["grid_hz"]))
            rel = W / v
            rel = rel / np.median(rel[:, m], axis=1, keepdims=True) - 1
            w_dev = np.nanmax(np.abs(np.vstack([roll(r, int(cfg["window_s"] * cfg["grid_hz"])) for r in rel])), axis=0)
            fd, wd = np.abs(fr_dev[m]), w_dev[m]
            fd, wd = fd[np.isfinite(fd)], wd[np.isfinite(wd)]
            pool_fr.append(fd); pool_w.append(wd)
            seg_rows.append(dict(platform=plat, segment=str(ref.path), cruise_s=m.sum() / cfg["grid_hz"], fr_cal=float(np.median(fr[m])),
                                 fr_dev_p99=float(np.percentile(fd, 99)), wheel_dev_p99=float(np.percentile(wd, 99)),
                                 fr_dev_max=float(fd.max()), wheel_dev_max=float(wd.max())))
        if not pool_fr: continue
        F, Wd = np.concatenate(pool_fr), np.concatenate(pool_w)
        summ[plat] = dict(segments_with_cruise=len(pool_fr), cruise_h=round(len(F) / cfg["grid_hz"] / 3600, 2),
                          fr_dev_quantiles={q: round(float(np.percentile(F, q)) * 100, 3) for q in (50, 90, 99, 99.9)},
                          wheel_dev_quantiles={q: round(float(np.percentile(Wd, q)) * 100, 3) for q in (50, 90, 99, 99.9)},
                          frac_over={f"{t*100:g}%": dict(fr=round(float((F > t).mean()), 5), wheel=round(float((Wd > t).mean()), 5)) for t in cfg["event_thr"]},
                          unit="% (fr_dev・wheel_dev の絶対値の分位)")
        print(plat, json.dumps(summ[plat], ensure_ascii=False))
    pd.DataFrame(seg_rows).to_csv(out / "segments.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
