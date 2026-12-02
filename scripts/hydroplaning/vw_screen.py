#!/usr/bin/env python3
"""VW MQB 系のハイドロプレーニング・雨天の異常なスリップの候補の抽出と、信号の確かめ (縦加速度・4 輪駆動の印・有効な時間)。

  uv run python scripts/hydroplaning/vw_screen.py --config configs/hydroplaning/vw_screen.yaml --out out/hydroplaning/<run> [--limit N]

1 回の走査で、セグメントごとに:
  - 有効な観測時間 (輪速が届いていた時間) と末尾の欠け、条件 (ワイパー・外気温・高速) の時間
  - 既存のスリップの検出 (near_miss.direct_slip.find_direct_slip) を、VW の信号を同じ列名にそろえて流す
  - ハイドロプレーニング用の相対の輪速のずれ (前後の比・1 輪) の事象 (閾値 1%、0.2 s 以上)。文脈 (加減速・旋回・ブレーキ・ABS/ESC・ワイパー・外気温) を列に残す
  - 縦加速度の確かめ (輪速の微分との傾き・相関・遅れ)、4 輪駆動の印の確かめ (強い加速での前後の比の動き)
原因は確定しない (水の観測はワイパーだけ)。
"""
from __future__ import annotations
import argparse, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import vw_signal_check as V  # noqa: E402  (Intel の復号と、末尾の欠けを捨てる読み出し)
from near_miss.direct_slip import find_direct_slip  # noqa: E402
from near_miss.signals import GriddedSignals  # noqa: E402
from near_miss.detectors import _runs, _merge_runs  # noqa: E402

KEYS = ["WS_VL", "WS_VR", "WS_HL", "WS_HR", "YAW", "AX", "AY", "STEER", "EPS_TORQUE", "BRAKE_P", "DRIVER_BRAKE",
        "ABS_ACTIVE", "ESP_ACTIVE", "ASR_REQ", "ESP_EINGR_VL", "ESP_EINGR_VR", "ESP_EINGR_HL", "ESP_EINGR_HR",
        "WIPER_FRONT", "T_OUT_KBI", "QUATTRO", "ACCEL_PEDAL", "ENG_TORQUE"]


def roll(x, n):
    return pd.Series(x).rolling(max(n, 1), center=True, min_periods=max(n, 1)).mean().to_numpy()


def on_grid(can, sig, g, max_hold=1.5):
    out = {}
    for k in KEYS:
        s = sig[k]; m = (can.address == s["can_id"]) & ((can.src & 0x80) == 0)
        if not m.any():
            out[k] = np.full(len(g), np.nan); continue
        bus = int(np.bincount(can.src[m] & 0x7F).argmax())
        t, v = V.decode(can, s, bus)
        i = np.searchsorted(t, g, side="right") - 1
        ok = (i >= 0) & (g - t[np.clip(i, 0, None)] <= max_hold)
        out[k] = np.where(ok, v[np.clip(i, 0, None)], np.nan)
    return out


def process(f, sig, cfg, det):
    try:
        return _process(f, sig, cfg, det)
    except Exception as e:  # 1 件の失敗で全体を止めない。記録して続ける
        return dict(segment="/".join(f.parts[-4:-1]), dongle=f.parts[-4], error=repr(e)[:150]), [], []


def _process(f, sig, cfg, det):
    name = "/".join(f.parts[-4:-1])
    row = dict(segment=name, dongle=f.parts[-4], refetched="refetch" in str(f))
    try:
        can = V.read_rlog(f).can
    except Exception as e:
        row["error"] = repr(e)[:100]; return row, [], []
    row["tail_dropped_bytes"] = V.TRUNCATED.get(str(f), 0)
    hz = cfg["grid_hz"]
    t0, t1 = float(can.t.min()), float(can.t.max())
    row["can_span_s"] = round(t1 - t0, 2)
    g = np.arange(t0, t1, 1 / hz)
    x = on_grid(can, sig, g)
    W = np.vstack([x["WS_VL"], x["WS_VR"], x["WS_HL"], x["WS_HR"]])  # km/h
    valid = np.isfinite(W).all(0)
    row["valid_s"] = round(valid.sum() / hz, 2)
    if valid.sum() < 5 * hz:
        return row, [], []
    v = np.nanmean(W, 0)
    rc = cfg["rain"]
    wip = x["WIPER_FRONT"] > rc["wiper_on"]; hi = v >= rc["hi_speed_kmh"]
    temp = x["T_OUT_KBI"]
    row.update(moving_s=round((valid & (v > 5)).sum() / hz, 1), hi_s=round((valid & hi).sum() / hz, 1),
               wiper_s=round((valid & wip & (v > 5)).sum() / hz, 1), wiper_hi_s=round((valid & wip & hi).sum() / hz, 1),
               temp_med=float(np.nanmedian(temp)) if np.isfinite(temp).any() else np.nan,
               quattro=float(np.nanmedian(x["QUATTRO"])) if np.isfinite(x["QUATTRO"]).any() else np.nan)
    # --- 既存のスリップの検出 (列名をそろえる) ---
    vms = v / 3.6
    dws = np.gradient(W / 3.6, 1 / hz, axis=1)
    df = pd.DataFrame(dict(t=g, v_mps=vms, abs_active_flag=x["ABS_ACTIVE"], vsc_active_flag=x["ESP_ACTIVE"],
                           ws_spread_mps=(np.nanmax(W, 0) - np.nanmin(W, 0)) / 3.6, wheel_decel_mps2=np.nanmin(dws, 0),
                           ay_kin_mps2=vms * np.radians(x["YAW"]), ax_mps2=x["AX"], yaw_rate_dps=x["YAW"], steer_deg=x["STEER"]))
    gs = GriddedSignals(df=df, rate_hz=hz, segment_id=name, drive_id=name.rsplit("/", 1)[0], vehicle="vw_mqb", raw_can_loaded=True)
    ds_events, _ = find_direct_slip(gs, det)
    ds_rows = [dict(segment=name, **e.as_dict()) for e in ds_events]
    # --- 相対の輪速のずれ ---
    dc = cfg["dev"]; cal = dc["calib"]
    cm = valid & (v >= cal["min_speed_kmh"]) & (np.abs(x["YAW"]) <= cal["max_abs_yaw_dps"]) & (np.abs(x["AX"]) <= cal["max_abs_ax"]) & (x["DRIVER_BRAKE"] < 0.5)
    row["calib_s"] = round(cm.sum() / hz, 1)
    ev_rows = []
    if cm.sum() >= cal["min_samples_s"] * hz:
        n = int(dc["smooth_s"] * hz)
        fr = (W[0] + W[1]) / (W[2] + W[3]); fr_c = np.median(fr[cm])
        rel = W / v; rel_c = np.median(rel[:, cm], axis=1, keepdims=True)
        fr_dev = roll(fr / fr_c - 1, n)
        wdev = np.vstack([roll(r, n) for r in (rel / rel_c - 1)])
        iw = np.argmax(np.nan_to_num(np.abs(wdev), nan=-1.0), axis=0); w_dev = wdev[iw, np.arange(len(g))]
        row.update(fr_cal=float(fr_c), fr_dev_cruise_p999=float(np.nanpercentile(np.abs(fr_dev[cm]), 99.9)),
                   w_dev_cruise_p999=float(np.nanpercentile(np.abs(w_dev[cm]), 99.9)))
        hit = valid & (v >= dc["min_speed_kmh"]) & ((np.abs(fr_dev) >= dc["thr"]) | (np.abs(w_dev) >= dc["thr"]))
        runs = [(a, b) for a, b in _merge_runs(_runs(np.nan_to_num(hit).astype(bool)), g, dc["merge_gap_s"]) if (b - a + 1) >= dc["min_duration_s"] * hz]
        cc = cfg["context"]; pad = int(cc["pad_s"] * hz)
        for a, b in runs:
            sl = slice(a, b + 1); ws = slice(max(0, a - pad), min(len(g), b + pad + 1))
            k = a + int(np.nanargmax(np.abs(np.where(np.isfinite(w_dev[sl]), w_dev[sl], 0)) + np.abs(np.nan_to_num(fr_dev[sl]))))
            esp_w = np.nanmax(np.vstack([x[f"ESP_EINGR_{w}"][ws] for w in ("VL", "VR", "HL", "HR")]))
            ev_rows.append(dict(segment=name, dongle=row["dongle"], t_start=float(g[a] - t0), duration_s=round((b - a + 1) / hz, 2),
                fr_dev_peak=float(fr_dev[k]), w_dev_peak=float(w_dev[k]), wheel=["VL", "VR", "HL", "HR"][int(iw[k])],
                d_dev_dt_max=float(np.nanmax(np.abs(np.gradient(np.nan_to_num(w_dev[ws]), 1 / hz)))),
                v_kmh=float(v[k]), ax=float(x["AX"][k]), ax_abs_max=float(np.nanmax(np.abs(x["AX"][ws]))),
                yaw_abs_max=float(np.nanmax(np.abs(x["YAW"][ws]))), steer=float(x["STEER"][k]),
                brake=bool(np.nanmax(x["DRIVER_BRAKE"][ws]) > 0.5), brake_p_max=float(np.nanmax(x["BRAKE_P"][ws])),
                pedal=float(x["ACCEL_PEDAL"][k]), eng_torque=float(x["ENG_TORQUE"][k]),
                abs=bool(np.nanmax(x["ABS_ACTIVE"][ws]) > 0.5), esp=bool(np.nanmax(x["ESP_ACTIVE"][ws]) > 0.5),
                asr=bool(np.nanmax(x["ASR_REQ"][ws]) > 0.5), esp_wheel=bool(esp_w > 0.5),
                wiper=bool(np.nanmax(x["WIPER_FRONT"][ws]) > 0.5), temp=row["temp_med"], quattro=row["quattro"],
                turning=bool(np.nanmax(np.abs(x["YAW"][ws])) >= cc["turning_yaw_dps"]),
                accel=bool(np.nanmax(np.abs(x["AX"][ws])) >= cc["accel_abs_ax"]),
                vehicle_p999=max(row["fr_dev_cruise_p999"], row["w_dev_cruise_p999"])))
    # --- 縦加速度の確かめ ---
    ac = cfg["ax_check"]; na = int(ac["smooth_s"] * hz)
    dv = roll(np.gradient(vms, 1 / hz), na); axs = roll(x["AX"], na)
    m = valid & np.isfinite(dv) & np.isfinite(axs) & (np.abs(dv) >= ac["min_abs_dvdt"])
    if m.sum() >= 2 * hz:
        p = np.polyfit(dv[m], axs[m], 1); row.update(ax_slope=float(p[0]), ax_offset=float(p[1]), ax_corr=float(np.corrcoef(dv[m], axs[m])[0, 1]), ax_n=int(m.sum()))
        best, lag_best = -2, 0
        for L in range(-int(ac["max_lag_s"] * hz), int(ac["max_lag_s"] * hz) + 1):
            a2 = np.roll(axs, L); mm = m & np.isfinite(a2)
            if mm.sum() > hz:
                c = np.corrcoef(dv[mm], a2[mm])[0, 1]
                if c > best: best, lag_best = c, L
        row.update(ax_best_corr=float(best), ax_lag_s=lag_best / hz)
    # --- 4 輪駆動の印の確かめ ---
    qc = cfg["quattro_check"]
    if "fr_cal" in row:
        mq = valid & (x["AX"] >= qc["min_ax"]) & (v >= qc["min_speed_kmh"]) & (np.abs(x["YAW"]) <= qc["max_abs_yaw_dps"]) & (x["DRIVER_BRAKE"] < 0.5)
        if mq.sum() >= hz:
            fr = (W[0] + W[1]) / (W[2] + W[3])
            row.update(accel_fr_shift=float(np.median(fr[mq]) / row["fr_cal"] - 1), accel_n=int(mq.sum()))
    return row, ev_rows, ds_rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int)
    a = ap.parse_args(); out = Path(a.out)
    if out.exists(): raise SystemExit(f"{out} が既にある")
    out.mkdir(parents=True)
    cfg = yaml.safe_load(open(a.config)); sig = yaml.safe_load(open(cfg["signals_config"]))["signals"]; det = yaml.safe_load(open(cfg["detection_config"]))
    # 試験取得で途中で切れた 79 件は、取り直した分 (data/comma_car_segments_vw_refetch) を使う
    refetch = Path("data/comma_car_segments_vw_refetch/segments")
    files = [refetch / f.relative_to(V.SEG) if (refetch / f.relative_to(V.SEG)).exists() else f
             for f in sorted(V.SEG.glob("*/*/*/rlog.zst"))][: a.limit]
    plat = pd.read_csv("data/comma_car_segments_vw/selection_full.csv"); plat = dict(zip(plat.segment.str.rsplit("/", n=1).str[0], plat.platform))
    rows, evs, dss = [], [], []
    with ThreadPoolExecutor(4) as ex:
        for i, (r, e, d) in enumerate(ex.map(lambda f: process(f, sig, cfg, det), files)):
            r["platform"] = plat.get(r["segment"], "?"); rows.append(r); evs += e; dss += d
            if (i + 1) % 500 == 0: print(f"{i + 1}/{len(files)}  事象 {len(evs)}  direct_slip {len(dss)}", flush=True)
    S = pd.DataFrame(rows); E = pd.DataFrame(evs); D = pd.DataFrame(dss)
    for d_ in (E, D):
        if len(d_): d_["platform"] = d_.segment.map(plat)
    S.to_csv(out / "segments.csv", index=False); E.to_csv(out / "dev_events.csv", index=False); D.to_csv(out / "direct_slip_events.csv", index=False)
    print(f"done {len(S)} segments, dev events {len(E)}, direct_slip {len(D)}")


if __name__ == "__main__":
    main()
