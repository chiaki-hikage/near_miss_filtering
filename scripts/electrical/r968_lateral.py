#!/usr/bin/env python3
"""R968 の割り込みの物体 (跳びの後の先行車のトラック) の、跳びの後の横の距離と相対の量 (physics-reviewer 2026-12-16 #2)。

隣の車線の車を先行車として拾っただけではないかを、跳び (46.6 s) から運転者のブレーキ (49.8 s) までの横の距離で確かめる。
rlog から レーダーの全トラックを読む (r70 と同じ additional_lead_lat.tracks)。横の距離は進路の座標 y ∓ d²·r/(2v) に直し、符号の向きが未確認なので両方を出す。
  uv run python scripts/electrical/r968_lateral.py --config configs/electrical/additional_survey.yaml --out out/electrical/<run>
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from electrical import additional_extract as AX  # noqa: E402
from electrical.additional_lead_lat import tracks  # noqa: E402
from electrical.additional_screen import Seg, hold  # noqa: E402
from near_miss.io.rlog import load_schema  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); cfg = yaml.safe_load(open(REPO / a.config)); out = REPO / a.out
    if out.exists():
        raise SystemExit(f"{out} が既にある")
    K = cfg["r968_lateral"]; lead_cfg = yaml.safe_load(open(REPO / cfg["lead_config"]))["lead"]; survey = yaml.safe_load(open(REPO / cfg["survey_config"]))
    r8 = pd.read_csv(REPO / K["r8_scenes"], low_memory=False); r8 = r8.rename(columns={r8.columns[0]: "scene"}).set_index("scene")
    row = r8.loc[K["scene"]]; seg = row.seg.removesuffix("/s"); key = row.key
    s = AX.read(REPO / survey["sample"]["toyota_root"] / seg / "rlog.zst", load_schema()); t0 = float(min(s.t[0], s.P[0, 0] if len(s.P) else s.t[0]))
    T = tracks(s, lead_cfg["radar"][key], lead_cfg["track_fields"]); T["t"] = T.t - t0; T = T[T.valid > 0]
    Z = Seg(REPO / K["npz"]); g = np.round(np.arange(K["t_from"], K["t_to"], 0.05), 3)
    v = hold(*Z.sig("speed_kmh"), g, 0.3) / 3.6; yaw = np.deg2rad(hold(*Z.sig("yaw"), g, 0.3))
    lt = float(Z.d["lead_t0"]) + np.arange(Z.d["lead_stk_d"].size) * float(Z.d["lead_dt"])
    D = hold(lt, Z.d["lead_stk_d"].astype(float), g, 0.1)
    rows = []
    for i, t in enumerate(g):                       # 各時刻で、先行車の距離に最も近いトラックを先行車の物体とする
        w = T[(T.t > t - 0.06) & (T.t <= t)]
        if not np.isfinite(D[i]) or w.empty:
            continue
        x = w.iloc[(w.d - D[i]).abs().values.argmin()]
        c = x.d ** 2 * yaw[i] / (2 * max(v[i], 0.1))
        rows.append(dict(t=t, lead_d=D[i], trk=int(x.trk), d=x.d, lat=x.lat, vrel=x.vrel, y_path_p=x.lat + c, y_path_m=x.lat - c, v_kmh=v[i] * 3.6))
    R = pd.DataFrame(rows); out.mkdir(parents=True); R.to_csv(out / "lead_track_lateral.csv", index=False)
    seg_ = R[(R.t >= K["t_cut"]) & (R.t < K["t_brake"])]
    summ = {"seg": seg, "key": key, "t_cut": K["t_cut"], "t_brake": K["t_brake"], "n": len(seg_),
            "lat_abs_med": float(seg_.lat.abs().median()), "lat_abs_max": float(seg_.lat.abs().max()),
            "y_path_abs_max_both": float(np.maximum(seg_.y_path_p.abs(), seg_.y_path_m.abs()).max()),
            "frac_within_half_lane": float((np.maximum(seg_.y_path_p.abs(), seg_.y_path_m.abs()) <= K["lane_half_m"]).mean()),
            "first_within_half_lane_t": float(seg_.t[np.maximum(seg_.y_path_p.abs(), seg_.y_path_m.abs()) <= K["lane_half_m"]].min()) if len(seg_) else None}
    json.dump(summ, open(out / "summary.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(summ, ensure_ascii=False, indent=1))
    print(R.iloc[::6].round(2).to_string())


if __name__ == "__main__":
    main()
