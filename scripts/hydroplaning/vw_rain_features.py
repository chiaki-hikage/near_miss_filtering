#!/usr/bin/env python3
"""VW の雨 (ワイパー作動) の輪速のずれの事象 (r7) を除外せずに、運転操作・車両挙動・介入と、同じ車両の類似の運転操作の窓と比べる特徴量を出す。

  uv run python scripts/hydroplaning/vw_rain_features.py --config configs/hydroplaning/vw_rain_rank.yaml --out out/hydroplaning/<run>

対象の車両 (雨の事象のある車両) の全セグメントを読み、車両ごとに:
  1. 旋回の幾何: lr = ((VL+HL) − (VR+HR)) / (2v) − (定常の巡航の中央値) を k · r/v で当てはめる (|k| はトレッドに近いはず)
  2. 1 s の窓 (0.5 s ずつ、50 km/h 以上) の操作 (車速・|ヨー|・縦横の加速度・ブレーキ・トルクの変化) と指標:
       fr_range  前後の比のずれ (r7 と同じ較正・0.25 s 平均) の最大 − 最小 [%]
       wgeo_max  幾何を引いた 1 輪のずれ (4 輪平均に対して) の |最大| [%]
       ayres_max 横の応答の残差 |ay − v·r| (セグメントの定常の巡航の中央値を引く) の最大 [m/s²]
  3. 事象ごとに、ピークを中心とした 1 s の窓の同じ量と、事象の中の値 (各輪の符号つきのずれ・μ_used・介入) を出す
同じ車両の類似の操作の窓との比較と並べ替え (点) は vw_rain_rank.py。ここでは判定しない。
physics-reviewer (2026-12-03) を受けて: 幾何に ay の項、横の残差は 5 s の中央値を引き v は 4 輪の中央値、前後の比の符号と 0.5 s より速い成分 (振動) を残す。
"""
import argparse, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
import vw_screen as VS  # noqa: E402
VS.KEYS = VS.KEYS + ["GEAR_POS", "TSK_STATUS"]
G = 9.81
WH = ["VL", "VR", "HL", "HR"]


def seg_file(seg):
    rf = Path("data/comma_car_segments_vw_refetch/segments") / seg / "rlog.zst"
    return rf if rf.exists() else Path("data/comma_car_segments_vw/segments") / seg / "rlog.zst"


def load(seg, sig, sc, hz):
    """セグメントを 20 Hz の格子に。r7 と同じ較正 (定常の巡航)。較正できなければ None"""
    try:
        can = VS.V.read_rlog(seg_file(seg)).can
    except Exception:
        return None
    t0 = float(can.t.min()); g = np.arange(t0, float(can.t.max()), 1 / hz); x = VS.on_grid(can, sig, g)
    W = np.vstack([x[f"WS_{w}"] for w in WH]); valid = np.isfinite(W).all(0)
    with np.errstate(all="ignore"):
        v = np.nanmean(W, 0)
    cal = sc["dev"]["calib"]
    cm = valid & (v >= cal["min_speed_kmh"]) & (np.abs(x["YAW"]) <= cal["max_abs_yaw_dps"]) & (np.abs(x["AX"]) <= cal["max_abs_ax"]) & (x["DRIVER_BRAKE"] < 0.5)
    if cm.sum() < cal["min_samples_s"] * hz:
        return None
    n = int(sc["dev"]["smooth_s"] * hz)
    with np.errstate(all="ignore"):
        fr = (W[0] + W[1]) / (W[2] + W[3]); fr_dev = VS.roll(fr / np.median(fr[cm]) - 1, n) * 100
        rel = W / v; rel_c = np.median(rel[:, cm], axis=1, keepdims=True)
        wdev = np.vstack([VS.roll(r_, n) for r_ in (rel / rel_c - 1)]) * 100          # [%]
        lr = ((W[0] + W[2]) - (W[1] + W[3])) / (2 * v); lr = lr - np.median(lr[cm])
        vms = np.nanmedian(W, 0) / 3.6; r = np.radians(x["YAW"]); ay = x["AY"] * G     # v は 4 輪の中央値 (滑った 1 輪に引かれない)
        ayerr = ay - vms * r
        ayerr = ayerr - pd.Series(ayerr).rolling(int(5 * hz), center=True, min_periods=hz).median().to_numpy()   # 片勾配・ロールのゆっくりした成分を引く
        frr = (fr / np.median(fr[cm]) - 1) * 100; osc = frr - VS.roll(frr, int(0.5 * hz))                     # 0.5 s より速い成分 (駆動系の振動の目安)
    return dict(seg=seg, tt=g - t0, x=x, v=v, valid=valid, fr_dev=fr_dev, wdev=wdev, lr=lr, rv=r / vms, ay=ay, ayerr=VS.roll(ayerr, n), osc=osc, fr_raw=frr)


def windows(d, k, wc, hz):
    L, S = int(wc["len_s"] * hz), int(wc["step_s"] * hz); x = d["x"]; rows = []
    geo = np.vstack([s * (k[0] * d["rv"] + k[1] * d["ay"]) * 100 for s in (1, -1, 1, -1)])   # 左 +、右 − [%]
    wgeo = d["wdev"] - geo
    for s in range(0, len(d["tt"]) - L, S):
        sl = slice(s, s + L)
        if not d["valid"][sl].all() or np.nanmin(d["v"][sl]) < wc["min_speed_kmh"]: continue
        rows.append(feat(d, x, wgeo, sl, d["tt"][s]))
    return rows, wgeo


def feat(d, x, wgeo, sl, t):
    T = x["ENG_TORQUE"][sl]; fr = d["fr_dev"][sl]; wg = wgeo[:, sl]
    with np.errstate(all="ignore"):
        return dict(segment=d["seg"], t=float(t), v=float(np.nanmean(d["v"][sl])), yaw_abs=float(np.nanmean(np.abs(x["YAW"][sl]))),
                    ax=float(np.nanmean(x["AX"][sl])), ay_abs_max=float(np.nanmax(np.abs(d["ay"][sl]))),
                    brake=bool(np.nanmax(x["DRIVER_BRAKE"][sl]) > 0.5), brake_p=float(np.nanmax(x["BRAKE_P"][sl])),
                    dT=float(np.nanmax(T) - np.nanmin(T)) if np.isfinite(T).any() else np.nan, T=float(np.nanmean(T)),
                    pedal=float(np.nanmean(x["ACCEL_PEDAL"][sl])), wiper=bool(np.nanmax(x["WIPER_FRONT"][sl]) > 0.5),
                    asr=bool(np.nanmax(x["ASR_REQ"][sl]) > 0.5), esp=bool(np.nanmax(x["ESP_ACTIVE"][sl]) > 0.5), abs=bool(np.nanmax(x["ABS_ACTIVE"][sl]) > 0.5),
                    fr_range=float(np.nanmax(fr) - np.nanmin(fr)) if np.isfinite(fr).any() else np.nan,
                    fr_absmax=float(np.nanmax(np.abs(fr))) if np.isfinite(fr).any() else np.nan,
                    fr_ext=float(fr[np.nanargmax(np.abs(np.nan_to_num(fr)))]) if np.isfinite(fr).any() else np.nan,
                    osc_std=float(np.nanstd(d["osc"][sl])) if np.isfinite(d["osc"][sl]).any() else np.nan,
                    wgeo_max=float(np.nanmax(np.abs(wg))) if np.isfinite(wg).any() else np.nan,
                    wraw_max=float(np.nanmax(np.abs(d["wdev"][:, sl]))) if np.isfinite(d["wdev"][:, sl]).any() else np.nan,
                    ayres_max=float(np.nanmax(np.abs(d["ayerr"][sl]))) if np.isfinite(d["ayerr"][sl]).any() else np.nan)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out)
    if out.exists(): raise SystemExit(f"{out} が既にある")
    out.mkdir(parents=True)
    cfg = yaml.safe_load(open(a.config)); sc = yaml.safe_load(open("configs/hydroplaning/vw_screen.yaml"))
    sig = yaml.safe_load(open(sc["signals_config"]))["signals"]; hz = cfg["grid_hz"]; wc, gc, mc = cfg["window"], cfg["geometry"]["fit"], cfg["match"]
    E = pd.read_csv(Path(cfg["screen_run"]) / "dev_events_classified.csv"); C = E[E.rain].copy()
    S = pd.read_csv(Path(cfg["screen_run"]) / "segments.csv")
    allw, ev_rows, geo_rows = [], [], []
    for di, dongle in enumerate(C.dongle.unique()):
        segs = S[(S.dongle == dongle) & S.error.isna()].segment.tolist() if "error" in S else S[S.dongle == dongle].segment.tolist()
        with ThreadPoolExecutor(4) as ex:
            D = [d for d in ex.map(lambda s: load(s, sig, sc, hz), segs) if d is not None]
        # 1. 幾何の当てはめ (ブレーキなし・定速に近い・旋回中)
        xs, ys, zs = [], [], []
        for d in D:
            x = d["x"]; m = d["valid"] & (d["v"] >= gc["min_speed_kmh"]) & (np.abs(x["AX"]) <= gc["max_abs_ax"]) & (x["DRIVER_BRAKE"] < 0.5) \
                & (np.abs(x["YAW"]) >= gc["min_abs_yaw_dps"]) & (np.abs(x["YAW"]) <= gc["max_abs_yaw_dps"]) & np.isfinite(d["lr"])
            xs.append(d["rv"][m][::5]); ys.append(d["lr"][m][::5]); zs.append(d["ay"][m][::5])
        xs, ys, zs = (np.concatenate(q) if q else np.array([]) for q in (xs, ys, zs))
        ok = np.isfinite(xs) & np.isfinite(ys) & np.isfinite(zs); xs, ys, zs = xs[ok], ys[ok], zs[ok]
        if len(xs) >= 200:      # lr = k1·r/v + k2·ay (k2: 荷重の移動による転がり半径の変化。physics-reviewer #6)
            Xd = np.column_stack([xs, zs]); k = tuple(float(c_) for c_ in np.linalg.lstsq(Xd, ys, rcond=None)[0])
            r2 = float(1 - np.sum((ys - Xd @ np.array(k)) ** 2) / np.sum((ys - ys.mean()) ** 2))
        else:
            k, r2 = (0.0, 0.0), np.nan
        geo_rows.append(dict(dongle=dongle, k1_m=round(k[0], 3), k2_s2pm=k[1], r2=round(r2, 3) if np.isfinite(r2) else np.nan, n=len(xs), segments=len(D)))
        # 2. 窓
        rows, wg = [], {}
        for d in D:
            r_, wg[d["seg"]] = windows(d, k, wc, hz); rows += r_
        R = pd.DataFrame(rows); R["dongle"] = dongle; allw.append(R)
        # 3. 事象
        Dm = {d["seg"]: d for d in D}
        for _, e in C[C.dongle == dongle].iterrows():
            d = Dm.get(e.segment)
            if d is None:
                ev_rows.append(dict(segment=e.segment, t_start=e.t_start, note="較正できず")); continue
            tt = d["tt"]; a0, b0 = np.searchsorted(tt, e.t_start), np.searchsorted(tt, e.t_start + e.duration_s)
            score = np.nan_to_num(np.abs(d["fr_dev"][a0:b0 + 1])) + np.nan_to_num(np.nanmax(np.abs(wg[e.segment][:, a0:b0 + 1]), 0))
            kp = a0 + int(np.argmax(score)); half = int(wc["len_s"] * hz / 2)
            sl = slice(max(0, kp - half), kp + half); x = d["x"]
            c = feat(d, x, wg[e.segment], sl, tt[sl.start])
            ax_, ay_ = x["AX"][kp], d["ay"][kp]
            row = dict(c, dongle=dongle, t_start=e.t_start, duration_s=e.duration_s, t_peak=float(tt[kp]), platform=e.platform, temp=e.temp, quattro=e.quattro,
                       explained_by_r7=e.explained_by, x_vehicle_ref=e.x_vehicle_ref, k1_geo=k[0], k2_geo=k[1],
                       mu_used=float(np.hypot(ax_, ay_) / G), ax_peak=float(ax_), ay_peak=float(ay_), yaw_peak=float(x["YAW"][kp]),
                       fr_peak=float(d["fr_dev"][kp]), **{f"wgeo_{w}": float(wg[e.segment][j, kp]) for j, w in enumerate(WH)},
                       **{f"wraw_{w}": float(d["wdev"][j, kp]) for j, w in enumerate(WH)},
                       steer_rate_max=float(np.nanmax(np.abs(np.gradient(x["STEER"][sl], 1 / hz)))) if np.isfinite(x["STEER"][sl]).any() else np.nan,
                       eps_abs_max=float(np.nanmax(np.abs(x["EPS_TORQUE"][sl]))) if np.isfinite(x["EPS_TORQUE"][sl]).any() else np.nan,
                       tsk=float(np.nanmax(x["TSK_STATUS"][sl])), esp_wheel=bool(np.nanmax(np.vstack([x[f"ESP_EINGR_{w}"][sl] for w in WH])) > 0.5),
                       T_std=float(np.nanstd(x["ENG_TORQUE"][sl])), brake_p_peak=float(x["BRAKE_P"][kp]), driver_brake_peak=bool(x["DRIVER_BRAKE"][kp] > 0.5))
            ev_rows.append(row)
        print(f"{di + 1}/{C.dongle.nunique()} {dongle} segs {len(D)} windows {len(R)} k1 {k[0]:.3f} k2 {k[1]:.5f} (R² {r2:.2f})", flush=True)
    pd.concat(allw).to_csv(out / "windows.csv.gz", index=False)
    F = pd.DataFrame(ev_rows); F.to_csv(out / "rain_event_features.csv", index=False)
    pd.DataFrame(geo_rows).to_csv(out / "geometry_fit.csv", index=False)
    (out / "summary.json").write_text(json.dumps(dict(events=len(F), vehicles=int(C.dongle.nunique()), windows=int(sum(len(w) for w in allw))), ensure_ascii=False))
    print(F[["platform", "v", "fr_range", "fr_ext", "wgeo_max", "osc_std", "mu_used"]].round(2).to_string())


if __name__ == "__main__":
    main()
