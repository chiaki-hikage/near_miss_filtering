#!/usr/bin/env python3
"""ZOD の雨のシーケンスで、縦方向のリスクに関わる操作 (加速・制動) と、観測された加速度から要求される摩擦係数を数える。

  uv run --with h5py python scripts/hydroplaning/zod_long_risk.py --config configs/hydroplaning/zod_long_risk.yaml --out out/hydroplaning/<run>

要求される摩擦係数 μ_req = √(ax² + ay²) / g:
  ax = OXTS の車速の微分 (勾配の重力の成分を含まない運動の加速度)、ay = 車速 × ヨーレート。
  空気抵抗・転がり抵抗を支える分は入らないので、タイヤが実際に使う摩擦の下限の目安。実際の μ・水膜の厚さは分からない。
映像の無いシーケンスも信号だけで数える (映像を取る前の事前の選定)。
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
import zod_rain_review as Z  # noqa: E402

K_PED = "acceleration_pedal/ratio/unitless/value"
K_BRK = "brake_pedal_pressed/is_brake_pedal_pressed/unitless/value"


def runs(mask, t, min_dur):
    """mask が続く区間 [(t0, t1)] (min_dur 以上)"""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]: j += 1
            if t[j] - t[i] >= min_dur: out.append((float(t[i]), float(t[j])))
            i = j + 1
        else:
            i += 1
    return out


def seq_long(root, sid, rv, cfg):
    """カメラの開始を 0 とする時刻と、縦横の量の時系列 (100 Hz、OXTS の時刻)"""
    t, steer, _, v, r, _ = Z.seq_arrays(root, sid, rv)
    vd = Z.S.load_vehicle(root / sid / "vehicle_data.hdf5"); c = vd[Z.S.CTRL]
    info = json.loads((root / sid / "info.json").read_text())["camera_frames"]["front_blur"]
    ft0 = pd.Timestamp(info[0]["time"]).timestamp()
    n = max(1, int(cfg["smooth_s"] * 100))
    vs = Z.S.moving(v, n)
    ax = np.gradient(vs, t); ay = Z.S.moving(v * r, n)
    ped = np.interp(t, c.t, c[K_PED].to_numpy(float)) * cfg["pedal_scale"] if K_PED in c else np.full_like(t, np.nan)   # ratio は 0〜1 (2026-12-04 に確認) → %
    brk = np.interp(t, c.t, c[K_BRK].to_numpy(float)) if K_BRK in c else np.full_like(t, np.nan)
    return dict(t=t - ft0, v=v * 3.6, ax=ax, ay=ay, mu=np.hypot(ax, ay) / cfg["g"], steer=steer, ped=ped, brk=brk, r=np.degrees(r))


def features(d, cfg):
    ev = cfg["events"]; t = d["t"]
    m = (t >= 0) & (t <= 20) if cfg["window"] == "camera" else np.ones_like(t, bool)
    tt = t[m]; g = {k: d[k][m] for k in ("v", "ax", "ay", "mu", "steer", "ped", "brk")}
    hs = g["v"] >= cfg["high_speed_kmh"]
    dped = g["ped"] - np.interp(tt - 2.0, tt, g["ped"]); dst = np.abs(g["steer"] - np.interp(tt - 1.0, tt, g["steer"]))
    acc = runs((g["ax"] >= ev["accel_ms2"]) & hs, tt, ev["min_dur_s"]); dec = runs((g["ax"] <= -ev["decel_ms2"]) & hs, tt, ev["min_dur_s"])
    brk = runs((g["brk"] > 0.5) & hs, tt, 0.2); ped = runs((dped >= ev["accel_pedal_rise"]) & hs, tt, 0.2)
    lat = runs((dst >= ev["steer_change_deg"]) & hs, tt, 0.2)
    k = int(np.nanargmax(np.where(hs, g["mu"], -1))) if hs.any() else 0
    return dict(v_max=float(np.nanmax(g["v"])), v_med=float(np.nanmedian(g["v"])), hs_s=float(hs.sum() / 100),
                ax_max=float(np.nanmax(np.where(hs, g["ax"], np.nan))) if hs.any() else np.nan,
                ax_min=float(np.nanmin(np.where(hs, g["ax"], np.nan))) if hs.any() else np.nan,
                mu_req_max_hs=float(g["mu"][k]) if hs.any() else np.nan, t_mu_max=float(tt[k]), v_at_mu_max=float(g["v"][k]),
                ped_max=float(np.nanmax(g["ped"])), dped2s_max=float(np.nanmax(np.where(hs, dped, np.nan))) if hs.any() else np.nan,
                n_accel=len(acc), n_decel=len(dec), n_brake=len(brk), n_pedal_rise=len(ped), n_steer=len(lat),
                accel_runs=";".join(f"{a:.1f}-{b:.1f}" for a, b in acc), decel_runs=";".join(f"{a:.1f}-{b:.1f}" for a, b in dec),
                brake_runs=";".join(f"{a:.1f}-{b:.1f}" for a, b in brk), pedal_runs=";".join(f"{a:.1f}-{b:.1f}" for a, b in ped),
                steer_runs=";".join(f"{a:.1f}-{b:.1f}" for a, b in lat))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    cfg = yaml.safe_load(open(a.config)); rv = yaml.safe_load(open(cfg["review_config"])); root = Path(rv["seq_root"])
    cand = pd.read_csv(cfg["candidates"], dtype={"id": str}); cand = cand[cand.wet_likely.astype(bool)]
    vis = pd.read_csv(cfg["visual"], dtype={"id": str}).set_index("id")["ai_visual"]
    rows = []
    for s in cand.itertuples():
        try:
            f = features(seq_long(root, s.id, rv, cfg), cfg)
        except Exception as e:   # 欠けは欠けとして残す
            f = {"error": f"{type(e).__name__}: {e}"}
        rows.append({"id": s.id, "car": s.car, "country": s.country, "local_time": s.local_time, "image_local": bool(s.archive_local),
                     "ai_visual": vis.get(s.id, "no_image"), "now_mm_h_max": s.now_mm_h_max, "prior_mm_max": s.prior_mm_max, **f})
    df = pd.DataFrame(rows)
    df["long_events"] = df[["n_accel", "n_decel", "n_brake", "n_pedal_rise"]].sum(1)
    df.sort_values(["long_events", "mu_req_max_hs"], ascending=False).to_csv(out / "long_features.csv", index=False)
    summ = {"n": int(len(df)), "by_visual": df.ai_visual.value_counts().to_dict(),
            "with_long_events": int((df.long_events > 0).sum()),
            "with_long_events_no_image": int(((df.long_events > 0) & (df.ai_visual == "no_image")).sum()),
            "config": cfg}
    json.dump(summ, open(out / "summary.json", "w"), ensure_ascii=False, indent=1, default=str)
    cols = ["id", "car", "ai_visual", "now_mm_h_max", "v_max", "hs_s", "ax_max", "ax_min", "mu_req_max_hs", "n_accel", "n_decel", "n_brake", "n_pedal_rise", "n_steer"]
    print(json.dumps({k: v for k, v in summ.items() if k != "config"}, ensure_ascii=False))
    print(df.sort_values(["long_events", "mu_req_max_hs"], ascending=False)[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
