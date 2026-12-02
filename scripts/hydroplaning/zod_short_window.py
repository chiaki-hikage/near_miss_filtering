#!/usr/bin/env python3
"""ZOD: 0.2〜1.0 s の複数の時間幅で、短時間の車両挙動の異常を、同じ車の濡れていない高速のシーケンスの同じ時間幅の基準と比べる。

  uv run --extra viz --with "zod==0.8.0" --with "dataclass-wizard==0.39.1" python scripts/hydroplaning/zod_short_window.py \\
      --config configs/hydroplaning/zod_rain_review.yaml --windows 0.2 0.4 0.6 1.0 --out out/hydroplaning/<run>

量 (OXTS 100 Hz・舵角 約 98 Hz。舵角とヨーは 0.2 s で均す → 0.2 s の幅はフィルタの限界に近い):
  yaw_res  ヨーの残差 (zod_rain_review.py と同じモデル) の、時間幅 w の移動平均の |最大|
  dbeta    横滑り角の w の間の変化 |β(t) − β(t−w)| の最大 (横滑りの立ち上がり)
  dsteer   舵角の w の間の変化の最大 (修正操舵の速さ)
  ay_res   横加速度の残差 |a_y − v·r| の w の移動平均の最大 (OXTS の加速度とヨー×車速。横の傾きを含む)
各シーケンスの値は、50 km/h 以上の区間の最大と、その時刻 (カメラの 20 s の中か)。基準の分布での分位を出す。
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
import zod_rain_review as Z  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--windows", nargs="+", type=float, default=[0.2, 0.4, 0.6, 1.0]); a = ap.parse_args()
out = Path(a.out)
if out.exists(): raise SystemExit(f"{out} が既にある")
out.mkdir(parents=True)
cfg = yaml.safe_load(open(a.config)); root = Path(cfg["seq_root"])
inv = pd.read_csv(cfg["inventory"], dtype={"id": str})
hi = inv[(inv.oxts_speed_kmh_p50 >= cfg["high_speed_kmh"]) & inv.excited.astype(bool) & (inv.yaw_fit_R2 > 0.9)]
coef = hi.groupby("car")[["model_a", "model_b"]].median()
vis = pd.read_csv(cfg["visual"], dtype={"id": str}); wet = set(vis[vis.ai_visual == "wet_visible"].id)
base = inv[(inv.oxts_speed_kmh_p50 >= cfg["high_speed_kmh"]) & inv.car.isin(coef.index)]
rows = []
for _, s in base.iterrows():
    try:
        t, steer, torque, v, r, beta = Z.seq_arrays(root, s.id, cfg)
        ox = Z.S.load_oxts(root / s.id / "oxts.hdf5")
    except Exception:
        continue
    c = s.model_c_deg if np.isfinite(s.model_c_deg) else 0.0
    with np.errstate(all="ignore"):
        rss = v * np.radians(steer - c) / (coef.loc[s.car, "model_a"] + coef.loc[s.car, "model_b"] * v ** 2)
    res = np.degrees(r - Z.D.first_order(np.nan_to_num(rss), cfg["yaw_tau_s"], 0.01))
    ay = -Z.S.moving(ox.accelerationY.to_numpy(float), 20)          # 左が正にそろえる (向きは未確認の仮定。絶対値で見る)
    ayres = np.abs(np.abs(ay) - np.abs(v * r))
    m = v * 3.6 >= cfg["min_speed_kmh"]
    cam0 = pd.Timestamp(s.cam_start_utc).timestamp(); incam = (t >= cam0) & (t <= cam0 + 20)
    row = dict(id=s.id, car=s.car, wet=s.id in wet)
    for w in a.windows:
        n = int(w * 100)
        for name, x in (("yaw_res", np.abs(pd.Series(res).rolling(n, center=True).mean().to_numpy())),
                        ("dbeta", np.abs(beta - np.roll(beta, n))),
                        ("dsteer", np.abs(steer - np.roll(steer, n))),
                        ("ay_res", pd.Series(ayres).rolling(n, center=True).mean().to_numpy())):
            x = np.where(m & (np.arange(len(x)) >= n), x, np.nan)
            if not np.isfinite(x).any(): continue
            k = int(np.nanargmax(x))
            row[f"{name}_{w}"] = float(x[k]); row[f"{name}_{w}_t_cam"] = float(t[k] - cam0); row[f"{name}_{w}_in_cam"] = bool(incam[k])
    rows.append(row)
M = pd.DataFrame(rows); M.to_csv(out / "short_window_all.csv", index=False)
cols = [c for c in M.columns if c.count("_") >= 1 and not c.endswith(("_t_cam", "_in_cam")) and c not in ("id", "car", "wet")]
W = M[M.wet].copy()
for c in cols:
    W[c + "_pct"] = [float((M[(~M.wet) & (M.car == car)][c] < val).mean() * 100) for car, val in zip(W.car, W[c])]
    W[c + "_ref_p99"] = W.car.map(M[~M.wet].groupby("car")[c].quantile(.99))
W.to_csv(out / "short_window_rain17.csv", index=False)
flags = {c: int((W[c] > W[c + "_ref_p99"]).sum()) for c in cols}
n_ref = M[~M.wet].groupby("car").size().to_dict()
exp = round(len(W) * len(cols) * 0.01, 2)
summ = dict(windows_s=a.windows, n_ref_by_car=n_ref, flags_over_p99=flags, total_flags=int(sum(flags.values())), expected_under_null=exp,
            max_pct_by_seq=W.set_index("id")[[c + "_pct" for c in cols]].max(axis=1).round(1).to_dict())
(out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1)); print(json.dumps(summ, ensure_ascii=False, indent=1))
